# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device FP64 log-domain Hedge multiplicative weights updates (MV29)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def _check_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


@torch.no_grad()
def hedge_update_log_weights_v80(
    log_w: Tensor,
    domain_losses: Tensor,
    eta: float | Tensor,
    *,
    loss_cap: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Numerically stable log-domain Hedge update ``log_w_{t+1} = log_softmax(log_w_t + eta * L_t)``.

    Supports either a Python float ``eta`` or a pure-device FP64 scalar tensor ``eta`` with
    zero host syncs (``#666`` pure).
    """
    if log_w.ndim != 1 or domain_losses.ndim != 1 or log_w.shape != domain_losses.shape or log_w.numel() == 0:
        raise ValueError(
            f"log_w and domain_losses must be non-empty 1D tensors of equal length, "
            f"got {tuple(log_w.shape)} and {tuple(domain_losses.shape)}"
        )
    lw64 = log_w.to(dtype=torch.float64)
    l64 = domain_losses.to(device=lw64.device, dtype=torch.float64)
    if isinstance(eta, Tensor):
        eta_t = eta.to(device=lw64.device, dtype=torch.float64)
        eta_ok = torch.isfinite(eta_t).all() & (eta_t > 0.0).all()
    else:
        eta_f = _check_positive_float(eta, "eta")
        eta_t = torch.full((), eta_f, device=lw64.device, dtype=torch.float64)
        eta_ok = torch.ones((), device=lw64.device, dtype=torch.bool)

    ok = eta_ok & torch.isfinite(lw64).all() & torch.isfinite(l64).all()
    l_safe = torch.where(torch.isfinite(l64), l64, torch.zeros_like(l64))
    if loss_cap is not None:
        cap_f = _check_positive_float(loss_cap, "loss_cap")
        l_safe = l_safe.clamp(-cap_f, cap_f)
    eta_safe = torch.where(eta_ok, eta_t, torch.ones_like(eta_t))
    nxt = F.log_softmax(lw64 + eta_safe * l_safe, dim=0)
    ok = ok & torch.isfinite(nxt).all()
    return torch.where(ok, nxt, lw64), ok


@torch.no_grad()
def hedge_weights_from_log_v80(log_w: Tensor) -> Tensor:
    """Convert log-weights to normalized FP64 simplex probabilities on-device."""
    if log_w.ndim != 1 or log_w.numel() == 0:
        raise ValueError(f"log_w must be a non-empty 1D tensor, got shape {tuple(log_w.shape)}")
    return torch.softmax(log_w.to(dtype=torch.float64), dim=0)


@torch.no_grad()
def hedge_hoeffding_regret_bound_v80(
    num_domains: int,
    rounds: int,
    eta: float | Tensor,
    loss_range: float | Tensor,
    *,
    device: torch.device | None = None,
) -> Tensor:
    """Exact Hoeffding-Hedge regret bound ``ln(K) / (eta * T) + (eta / 8) * R^2`` on-device."""
    if isinstance(num_domains, bool) or not isinstance(num_domains, int) or num_domains < 1:
        raise ValueError(f"num_domains must be int >= 1, got {num_domains!r}")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError(f"rounds must be int >= 1, got {rounds!r}")
    dev = device
    if dev is None:
        if isinstance(eta, Tensor):
            dev = eta.device
        elif isinstance(loss_range, Tensor):
            dev = loss_range.device
        else:
            dev = torch.device("cpu")
    eta_t = (
        eta.to(device=dev, dtype=torch.float64)
        if isinstance(eta, Tensor)
        else torch.full((), _check_positive_float(eta, "eta"), device=dev, dtype=torch.float64)
    )
    range_t = (
        loss_range.to(device=dev, dtype=torch.float64)
        if isinstance(loss_range, Tensor)
        else torch.full((), float(loss_range), device=dev, dtype=torch.float64)
    )
    ln_k = math.log(float(num_domains))
    eta_safe = eta_t.clamp_min(1e-300)
    return (ln_k / (eta_safe * float(rounds))) + (eta_safe * (range_t * range_t) / 8.0)
