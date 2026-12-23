# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 12 exact-rational & mutation-closure regressions for ``solve_gram_omission_bounds_v80``."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from chord_v80.swiglu_subcircuit.moe_oracle_and_partition import solve_gram_omission_bounds_v80


def _exact_min_residual_q(res: torch.Tensor, k_active: int) -> Fraction:
    """Exact-rational ``min_{|S|=N-k} ||sum_{i in S} r_i||_2^2`` for small ``N``."""
    n_exp = int(res.shape[0])
    h_omit = n_exp - int(k_active)
    rows = [[Fraction(float(x)) for x in res[i].tolist()] for i in range(n_exp)]
    best: Fraction | None = None

    def _dfs(idx: int, chosen: list[int]) -> None:
        nonlocal best
        if len(chosen) == h_omit:
            tot = Fraction(0)
            for d_idx in range(len(rows[0])):
                s = sum((rows[i][d_idx] for i in chosen), Fraction(0))
                tot += s * s
            if best is None or tot < best:
                best = tot
            return
        if idx >= n_exp or len(chosen) + (n_exp - idx) < h_omit:
            return
        chosen.append(idx)
        _dfs(idx + 1, chosen)
        chosen.pop()
        _dfs(idx + 1, chosen)

    _dfs(0, [])
    assert best is not None
    return best


def test_r12_unchecked_mixed_scale_gram_witness_v80() -> None:
    """P2-R11-01 (kills M19): mixed-scale Gram witnesses hold under BOTH validate_psd=True and False."""
    exact_opt = Fraction(1, 2**54)
    g_diag = torch.diag(torch.tensor([2.0**1022, 2.0**-54], dtype=torch.float64)).unsqueeze(0)
    v_mix = torch.tensor([[2.0**511, 2.0**-26, -1.5 * 2.0**-26]], dtype=torch.float64)
    g_rank1 = v_mix.unsqueeze(2) * v_mix.unsqueeze(1)
    for g_case in (g_diag, g_rank1):
        for val_psd in (True, False):
            out = solve_gram_omission_bounds_v80(g_case, k_active=1, validate_psd=val_psd)
            q_lo = float(out["q_lower"][0].item())
            q_hi = float(out["q_upper"][0].item())
            assert bool(out["psd_valid"][0].item()) is True
            assert math.isfinite(q_lo) and math.isfinite(q_hi) and q_hi >= 0.0
            assert Fraction(q_lo) <= exact_opt <= Fraction(q_hi)


def test_r12_rounded_caller_gram_residual_opt_v80() -> None:
    """P2-R11-02 (kills M11): residual-derived gn_opt beats rounded BF16/FP16/FP32 caller Grams."""
    cases = [
        torch.tensor([[[1.0], [1.01]]], dtype=torch.float64),
        torch.tensor([[[1.0, 0.3], [1.3, -0.2]]], dtype=torch.float64),
        torch.tensor([[[1.0, 0.2, 0.0], [1.7, -0.3, 0.2], [2.3, 0.1, -0.4]]], dtype=torch.float64),
    ]
    for r64 in cases:
        g_exact = r64 @ r64.transpose(1, 2)
        for k_act in range(1, int(r64.shape[1])):
            exact_opt = _exact_min_residual_q(r64[0], k_act)
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                g_round = g_exact.to(dt)
                for val_psd in (True, False):
                    out = solve_gram_omission_bounds_v80(g_round, k_active=k_act, residuals=r64, validate_psd=val_psd)
                    q_lo = float(out["q_lower"][0].item())
                    q_hi = float(out["q_upper"][0].item())
                    assert bool(out["psd_valid"][0].item()) is True
                    assert Fraction(q_lo) <= exact_opt <= Fraction(q_hi)


def test_r12_mixed_scale_residual_witness_v80() -> None:
    """P2-R11-03 (kills M33): mixed-scale diagonal residual witness uses selected-subset scale."""
    exact_opt = Fraction(1, 2**54)
    r_diag = torch.diag(torch.tensor([2.0**511, 2.0**-27], dtype=torch.float64)).unsqueeze(0)
    g_diag = r_diag @ r_diag.transpose(1, 2)
    for val_psd in (True, False):
        out = solve_gram_omission_bounds_v80(g_diag, k_active=1, residuals=r_diag, validate_psd=val_psd)
        q_lo = float(out["q_lower"][0].item())
        q_hi = float(out["q_upper"][0].item())
        assert bool(out["psd_valid"][0].item()) is True
        assert math.isfinite(q_lo) and math.isfinite(q_hi) and q_hi >= 0.0
        assert Fraction(q_lo) <= exact_opt <= Fraction(q_hi)


def test_r12_unchecked_mixed_batch_validity_and_bonus_guards_v80() -> None:
    """P2-R11-04 (kills M30) + bonus guards for non-finite Gram, wide residual witness & Gram dual slack."""
    # P2-R11-04 (kills M30): 2-row mixed batch (ordinary row + overflowing cancellation row), validate_psd=False.
    r_mix = torch.tensor(
        [
            [[2.0, 0.0], [2.0, 0.0]],
            [[2.0**511, 2.0**511], [-(2.0**511), 2.0**511]],
        ],
        dtype=torch.float64,
    )
    g_mix = torch.tensor(
        [
            [[4.0, 4.0], [4.0, 4.0]],
            [[2.0**1023, 0.0], [0.0, 2.0**1023]],
        ],
        dtype=torch.float64,
    )
    out_u = solve_gram_omission_bounds_v80(g_mix, k_active=0, residuals=r_mix, validate_psd=False)
    assert out_u["psd_valid"].tolist() == [True, False]
    assert math.isfinite(float(out_u["q_upper"][0].item()))
    assert not math.isfinite(float(out_u["q_upper"][1].item()))
    with pytest.raises(ValueError, match="overflowed"):
        solve_gram_omission_bounds_v80(g_mix, k_active=0, residuals=r_mix, validate_psd=True)

    # Bonus M31: non-finite Gram rejected under validate_psd=True and marked invalid under validate_psd=False.
    for bad_val in (float("nan"), float("inf"), -float("inf")):
        g_bad = torch.tensor([[[bad_val, 0.0], [0.0, 1.0]]], dtype=torch.float64)
        with pytest.raises(ValueError, match="must be finite and positive semidefinite"):
            solve_gram_omission_bounds_v80(g_bad, k_active=1, validate_psd=True)
        out_bad = solve_gram_omission_bounds_v80(g_bad, k_active=1, validate_psd=False)
        assert out_bad["psd_valid"].tolist() == [False]

    # Bonus M37: wide d_res=256 residual witness slack must reflect dimension scaling.
    d_wide = 256
    r_wide = torch.full((1, 2, d_wide), 1.0 / 3.0, dtype=torch.float64)
    g_wide = r_wide @ r_wide.transpose(1, 2)
    out_w = solve_gram_omission_bounds_v80(g_wide, k_active=1, residuals=r_wide, validate_psd=True)
    exact_w = _exact_min_residual_q(r_wide[0], 1)
    q_hi_w = float(out_w["q_upper"][0].item())
    assert Fraction(float(out_w["q_lower"][0].item())) <= exact_w <= Fraction(q_hi_w)
    assert (q_hi_w - float(exact_w)) > 200.0 * (2.0**-52) * float(exact_w)

    # Bonus M38: Gram-only dual floating-point slack on tight rank-1 non-dyadic 1.1*[[1,2],[2,4]] Gram.
    g_nd = 1.1 * torch.tensor([[[1.0, 2.0], [2.0, 4.0]]], dtype=torch.float64)
    out_nd = solve_gram_omission_bounds_v80(g_nd, k_active=1, validate_psd=False)
    q_lo_nd = float(out_nd["q_lower"][0].item())
    q_hi_nd = float(out_nd["q_upper"][0].item())
    assert Fraction(q_lo_nd) <= Fraction(1.1) <= Fraction(q_hi_nd)
    assert (1.1 - q_lo_nd) > 40.0 * (2.0**-52) * 4.4
