# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Self-contained exact McNemar & GPU paired bootstrap statistics (zero skill_porting imports)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor


def _exact_binomial_tail_half_v80(k: int, m: int, *, two_sided: bool = False) -> float:
    """Exact ``Pr(Bin(m, 0.5) <= k)`` using integer ``math.comb`` with subnormal-safe scaling."""
    if m < 0:
        raise ValueError(f"m must be >= 0, got {m}")
    if k < 0:
        return 0.0
    if k >= m:
        return 1.0
    num = sum(math.comb(m, j) for j in range(k + 1))
    exp_shift = (1 - m) if two_sided else (-m)
    if num.bit_length() < 1020:
        val = math.ldexp(float(num), exp_shift)
    else:
        log_val = math.log(num) + float(exp_shift) * math.log(2.0)
        val = 0.0 if log_val < -745.2 else math.exp(log_val)
    return min(1.0, val)


def exact_mcnemar_test_pure_v80(
    outcomes_a: Sequence[bool | int],
    outcomes_b: Sequence[bool | int],
) -> dict[str, Any]:
    """Exact conditional paired McNemar contingency counts and p-values (arm A vs arm B)."""
    n = len(outcomes_a)
    if n == 0 or len(outcomes_b) != n:
        raise ValueError(f"outcomes_a ({n}) and outcomes_b ({len(outcomes_b)}) must be non-empty and equal length")
    n11 = 0
    n10 = 0
    n01 = 0
    n00 = 0
    for a_v, b_v in zip(outcomes_a, outcomes_b, strict=True):
        ba, bb = bool(a_v), bool(b_v)
        if ba and bb:
            n11 += 1
        elif ba and not bb:
            n10 += 1
        elif not ba and bb:
            n01 += 1
        else:
            n00 += 1
    m = n10 + n01
    if m == 0:
        p_two = 1.0
        p_gt = 1.0
    else:
        p_two = _exact_binomial_tail_half_v80(min(n10, n01), m, two_sided=True)
        p_gt = _exact_binomial_tail_half_v80(n01, m, two_sided=False)
    rate_a = 100.0 * float(n11 + n10) / float(n)
    rate_b = 100.0 * float(n11 + n01) / float(n)
    return {
        "num_tasks": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "rate_a_pct": rate_a,
        "rate_b_pct": rate_b,
        "delta_pp": rate_a - rate_b,
        "exact_p_two_sided": float(p_two),
        "exact_p_greater": float(p_gt),
    }


@torch.no_grad()
def paired_bootstrap_ci_tensor_pure_v80(
    diff_per_task: Tensor,
    *,
    n_bootstrap: int = 2000,
    seed: int = 20260901,
    chunk_size: int = 1024,
    alpha: float = 0.05,
    scale_factor: float = 100.0,
) -> dict[str, Tensor]:
    """Pure-device GPU paired bootstrap percentile CI in percentage points (FakeCUDA-pure)."""
    if diff_per_task.ndim != 1 or int(diff_per_task.shape[0]) < 1:
        raise ValueError(f"diff_per_task must be 1D with N >= 1, got {tuple(diff_per_task.shape)}")
    if n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")

    from torch._subclasses.fake_tensor import FakeTensor

    dev = diff_per_task.device
    d64 = diff_per_task.to(dtype=torch.float64) * float(scale_factor)
    n = int(d64.shape[0])
    gen: torch.Generator | None = None
    if not isinstance(d64, FakeTensor):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

    boot_means: list[Tensor] = []
    done = 0
    while done < n_bootstrap:
        cur = min(int(chunk_size), int(n_bootstrap) - done)
        idx = torch.randint(0, n, (cur, n), generator=gen, device=dev, dtype=torch.int64)
        boot_means.append(d64[idx].mean(dim=1))
        done += cur
    all_means = torch.cat(boot_means, dim=0)
    sorted_m, _ = torch.sort(all_means)
    lo_idx = max(0, min(n_bootstrap - 1, int(math.floor((alpha / 2.0) * (n_bootstrap - 1)))))
    hi_idx = max(0, min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_bootstrap - 1)))))
    return {
        "mean_pp": d64.mean(),
        "ci_lo_pp": sorted_m[lo_idx],
        "ci_hi_pp": sorted_m[hi_idx],
    }


def paired_bootstrap_ci_pure_v80(
    diff_per_task: Tensor,
    *,
    n_bootstrap: int = 2000,
    seed: int = 20260901,
    alpha: float = 0.05,
    scale_factor: float = 100.0,
) -> dict[str, float]:
    """Serialize pure-device paired bootstrap percentile CI to strict JSON floats (pp units)."""
    res = paired_bootstrap_ci_tensor_pure_v80(
        diff_per_task,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        scale_factor=scale_factor,
    )
    return {
        "mean_pp": float(res["mean_pp"].item()),
        "ci_lo_pp": float(res["ci_lo_pp"].item()),
        "ci_hi_pp": float(res["ci_hi_pp"].item()),
        "alpha": float(alpha),
        "n_bootstrap": int(n_bootstrap),
    }


@torch.no_grad()
def compute_seven_arm_contrasts_tensor_v80(
    arm_outcomes_mat: Tensor,
    *,
    n_bootstrap: int = 2000,
    seed: int = 20260901,
) -> dict[str, dict[str, Tensor]]:
    """Pure on-device FakeCUDA-safe 7-arm paired bootstrap contrasts (rows = R,T,N,G,C,W,J, B22)."""
    if arm_outcomes_mat.ndim != 2 or int(arm_outcomes_mat.shape[0]) != 7:
        raise ValueError(f"Expected [7, N] tensor, got {tuple(arm_outcomes_mat.shape)}")
    mat = arm_outcomes_mat.to(dtype=torch.float64)
    pairs = (
        ("T_minus_R_zero_grad_utility", 1, 0, seed + 1),
        ("T_minus_N_zero_grad_direction", 1, 2, seed + 2),
        ("C_minus_G_donor_behavioral_info", 4, 3, seed + 3),
        ("W_minus_C_warm_start_benefit", 5, 4, seed + 4),
        ("W_minus_J_transported_direction_headline", 5, 6, seed + 5),
    )
    return {
        name: paired_bootstrap_ci_tensor_pure_v80(
            mat[ia] - mat[ib], n_bootstrap=n_bootstrap, seed=s_i, scale_factor=100.0
        )
        for name, ia, ib, s_i in pairs
    }
