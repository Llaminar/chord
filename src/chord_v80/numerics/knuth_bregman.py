# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device FP64 Knuth error-free transformations, compensated excess NLL, and partition KL chain."""

from __future__ import annotations

import torch
from torch import Tensor


def two_sum_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth 6-op TwoSum error-free transformation: ``a + b == s + e`` identically in real arithmetic."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_diff_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth 6-op TwoDiff error-free transformation: ``a - b == s + e`` identically in real arithmetic."""
    s = a - b
    v = s - a
    e = (a - (s - v)) - (b + v)
    return s, e


def expm1_minus_x_f64(x: Tensor) -> Tensor:
    """Exact non-negative zero-cancellation Bregman residual ``e^x - 1 - x >= 0`` in FP64."""
    xc = x.clamp(max=500.0)
    small = xc.abs() <= 1e-3
    taylor = (xc * xc) * (0.5 + xc * (1.0 / 6.0 + xc * (1.0 / 24.0 + xc * (1.0 / 120.0 + xc / 720.0))))
    exact = (torch.expm1(xc) - xc).clamp_min(0.0)
    return torch.where(small, taylor, exact)


def paired_du_f64(zt: Tensor, zs: Tensor, max_t: Tensor, max_s: Tensor) -> Tensor:
    """Error-free shift-invariant paired difference ``(zs - max_s) - (zt - max_t)`` in FP64."""
    mt = max_t.unsqueeze(-1)
    ms = max_s.unsqueeze(-1)
    r_hi, r_lo = two_diff_f64(zs, zt)
    dm_hi, dm_lo = two_diff_f64(ms, mt)
    p_hi, p_lo = two_diff_f64(r_hi, dm_hi)
    paired = p_hi + (p_lo + (r_lo - dm_lo))

    bs_hi, bs_lo = two_diff_f64(zs, ms)
    az_hi, az_lo = two_diff_f64(zt, mt)
    s_hi, s_lo = two_diff_f64(bs_hi, az_hi)
    separated = s_hi + (s_lo + (bs_lo - az_lo))

    use_paired = (
        torch.isfinite(r_hi)
        & torch.isfinite(r_lo)
        & torch.isfinite(dm_hi)
        & torch.isfinite(dm_lo)
        & torch.isfinite(paired)
        & ((r_hi.abs() + dm_hi.abs()) < (az_hi.abs() + bs_hi.abs()))
    )
    return torch.where(use_paired, paired, separated)


def compensated_excess_nll_f64(
    t_target_logit: Tensor,
    s_target_logit: Tensor,
    t_max: Tensor,
    s_max: Tensor,
    t_log_sum_exp_shifted: Tensor,
    s_log_sum_exp_shifted: Tensor,
) -> Tensor:
    """4-term Knuth error-free excess NLL ``NLL(s, y) - NLL(t, y)`` immune to huge shifts up to ``±1e308``.

    Evaluates ``(t_y - s_y + m_s - m_t) + (lse_s - lse_t)`` via Knuth TwoDiff/TwoSum with exact
    opposite-sign Pairing A fallback when ``t_y - s_y`` overflows ``DBL_MAX``.
    """
    # Pairing B (cancel constant shifts between teacher & student): (t_y - s_y) + (m_s - m_t)
    d_y_hi, d_y_lo = two_diff_f64(t_target_logit, s_target_logit)
    d_m_hi, d_m_lo = two_diff_f64(s_max, t_max)
    b_hi, b_lo = two_sum_f64(d_y_hi, d_m_hi)
    pair_b = b_hi + (b_lo + (d_y_lo + d_m_lo))

    # Pairing A (within-model shift subtraction): (m_s - s_y) - (m_t - t_y)
    ms_sy_hi, ms_sy_lo = two_diff_f64(s_max, s_target_logit)
    mt_ty_hi, mt_ty_lo = two_diff_f64(t_max, t_target_logit)
    a_hi, a_lo = two_diff_f64(ms_sy_hi, mt_ty_hi)
    pair_a = a_hi + (a_lo + (ms_sy_lo - mt_ty_lo))

    b_fin = (
        torch.isfinite(d_y_hi)
        & torch.isfinite(d_y_lo)
        & torch.isfinite(d_m_hi)
        & torch.isfinite(d_m_lo)
        & torch.isfinite(pair_b)
    )
    a_fin = (
        torch.isfinite(ms_sy_hi)
        & torch.isfinite(ms_sy_lo)
        & torch.isfinite(mt_ty_hi)
        & torch.isfinite(mt_ty_lo)
        & torch.isfinite(pair_a)
    )
    use_b = b_fin & (~a_fin | ((d_y_hi.abs() + d_m_hi.abs()) <= (ms_sy_hi.abs() + mt_ty_hi.abs())))
    logit_term = torch.where(use_b, pair_b, pair_a)
    return logit_term + (s_log_sum_exp_shifted - t_log_sum_exp_shifted)


@torch.no_grad()
def partition_kl_chain_f64(
    teacher_logits: Tensor,
    student_logits: Tensor,
    group_ids: Tensor,
    num_groups: int,
) -> dict[str, Tensor]:
    """Exact ``UR12`` / ``MV49`` partition KL chain rule ``KL(p||q) = KL_macro + KL_cond`` on device."""
    if teacher_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError("teacher_logits and student_logits must be 2D [M, V] with identical shapes")
    if group_ids.ndim != 1 or group_ids.shape[0] != teacher_logits.shape[1]:
        raise ValueError(f"group_ids must be 1D [{teacher_logits.shape[1]}], got {tuple(group_ids.shape)}")
    if isinstance(num_groups, bool) or not isinstance(num_groups, int) or num_groups < 1:
        raise ValueError(f"num_groups must be int >= 1, got {num_groups!r}")

    zt = teacher_logits.to(torch.float64)
    zs = student_logits.to(torch.float64)
    dev = zt.device
    m_ctx = int(zt.shape[0])
    g_ids = group_ids.to(device=dev, dtype=torch.long)

    in_ok = (
        torch.isfinite(zt).all()
        & torch.isfinite(zs).all()
        & (g_ids >= 0).all()
        & (g_ids < num_groups).all()
    )
    g_safe = g_ids.clamp(0, num_groups - 1)
    log_pt = torch.log_softmax(zt, dim=-1)
    log_ps = torch.log_softmax(zs, dim=-1)
    pt = torch.exp(log_pt)
    ps = torch.exp(log_ps)

    kl_total = (pt * (log_pt - log_ps)).sum(dim=-1).mean()

    idx = g_safe.unsqueeze(0).expand(m_ctx, -1)
    p_macro = torch.zeros((m_ctx, num_groups), dtype=torch.float64, device=dev)
    q_macro = torch.zeros((m_ctx, num_groups), dtype=torch.float64, device=dev)
    p_macro.scatter_add_(1, idx, pt)
    q_macro.scatter_add_(1, idx, ps)

    has_p = p_macro > 0.0
    p_safe = torch.where(has_p, p_macro, torch.ones_like(p_macro))
    q_safe = torch.where(q_macro > 0.0, q_macro, torch.ones_like(q_macro))
    kl_macro_rows = torch.where(
        has_p,
        p_macro * (torch.log(p_safe) - torch.log(q_safe)),
        torch.zeros_like(p_macro),
    ).sum(dim=-1)
    kl_macro = kl_macro_rows.mean()

    p_g_tok = p_safe.gather(1, idx)
    q_g_tok = q_safe.gather(1, idx)
    tok_has_p = pt > 0.0
    log_p_cond = log_pt - torch.log(p_g_tok)
    log_q_cond = log_ps - torch.log(q_g_tok)
    kl_cond = torch.where(tok_has_p, pt * (log_p_cond - log_q_cond), torch.zeros_like(pt)).sum(dim=-1).mean()

    chain_err = torch.abs(kl_total - (kl_macro + kl_cond))
    ok = in_ok & torch.isfinite(kl_total) & torch.isfinite(kl_macro) & torch.isfinite(kl_cond) & (chain_err <= 1e-11)
    return {
        "kl_total": kl_total,
        "kl_macro": kl_macro,
        "kl_cond": kl_cond,
        "chain_err": chain_err,
        "ok": ok,
    }
