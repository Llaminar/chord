# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Low-level FP64 KL, compensated TwoSum/TwoDiff, Bregman & mantissa-exponent primitives (R10-01/R10-02!)."""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "_EPS_F64",
    "_LN2_F64",
    "_LN2_HI_F64",
    "_LN2_LO_F64",
    "_MAX_LOG_F64",
    "_SUBNORM_F64",
    "_SUB_FLOOR_F64",
    "_all_finite",
    "_bregman_kl_term_f64",
    "_bregman_psi_term_f64",
    "_centered_prob_diff_f64",
    "_exp_mant_exp_f64",
    "_kl_pen_bounds_v80",
    "_mul_me_f64",
    "_norm_me_f64",
    "_normalize_weights_f64",
    "_reduce_me_vec_f64",
    "_same_lse_pairs_f64",
    "_shift_log_prob_f64",
    "_sum_3tier_f64",
    "_two_diff_f64",
    "_twosum_f64",
    "_twosum_pair_kl_f64",
    "_twosum_shifted_diff_f64",
    "phi_stable_f64_v80",
]

_EPS_F64: float = 2.220446049250313e-16
_SUBNORM_F64: float = 5e-324
_SUB_FLOOR_F64: float = 1e-300
_MAX_LOG_F64: float = 709.7827128933839
_LN2_F64: float = 0.6931471805599453
_LN2_HI_F64: float = 0.693147175014019
_LN2_LO_F64: float = 5.5459262969660605e-09


def _all_finite(*tensors: Tensor) -> Tensor:
    acc = torch.isfinite(tensors[0]).all()
    for t in tensors[1:]:
        acc = acc & torch.isfinite(t).all()
    return acc


def _twosum_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth error-free transformation: exact ``a + b == s + e`` in binary64 (106-bit exact)."""
    s = a + b
    bb = s - a
    e_raw = (a - (s - bb)) + (b - bb)
    e = torch.where(torch.isfinite(s) & torch.isfinite(e_raw), e_raw, torch.zeros_like(s))
    return s, e


def _sum_3tier_f64(x: Tensor, *, keepdim: bool = False) -> Tensor:
    """3-tier magnitude-separated Knuth-TwoSum reduction along ``dim=-1`` (zero tail swallowing at V=65536+)."""
    xa = x.abs()
    x_max = xa.amax(dim=-1, keepdim=True)
    fin_row = torch.isfinite(x).all(dim=-1, keepdim=True)
    has_m = fin_row & (x_max > 0.0)
    safe_m = torch.where(has_m, x_max, torch.ones_like(x_max))
    # Thresholds at 2^-24 and 2^-48 relative to row max separate head mass from large counts of 1e-16 tails!
    t1 = safe_m * (2.0**-24)
    t2 = safe_m * (2.0**-48)
    xf = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    s_hi = torch.where(xa >= t1, xf, torch.zeros_like(xf)).sum(dim=-1, keepdim=True)
    s_mid = torch.where((xa >= t2) & (xa < t1), xf, torch.zeros_like(xf)).sum(dim=-1, keepdim=True)
    s_lo = torch.where(xa < t2, xf, torch.zeros_like(xf)).sum(dim=-1, keepdim=True)
    s1, c1 = _twosum_f64(s_hi, s_mid)
    s2, c2 = _twosum_f64(s1, s_lo)
    bad = torch.where(torch.isfinite(x), torch.zeros_like(x), x).sum(dim=-1, keepdim=True)
    out = torch.where(fin_row, s2 + (c1 + c2), bad)
    return out if keepdim else out.squeeze(-1)


def _normalize_weights_f64(weights: Tensor | None, n_rows: int, device: torch.device) -> tuple[Tensor, Tensor]:
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    if weights is None:
        return torch.full((n_rows,), 1.0 / float(n_rows), device=device, dtype=torch.float64), torch.ones(
            (), device=device, dtype=torch.bool
        )
    w = weights.detach().to(device=device, dtype=torch.float64).reshape(-1)
    if int(w.numel()) != n_rows:
        raise ValueError(f"weights length {int(w.numel())} != n_rows {n_rows}")
    w_clean = torch.where(torch.isfinite(w), w.clamp_min(0.0), torch.zeros_like(w))
    w_sum = w_clean.sum()
    safe_sum = torch.where(torch.isfinite(w_sum) & (w_sum > 0.0), w_sum, torch.ones_like(w_sum))
    w_raw = w_clean / safe_sum
    no_w_drop = (~((w_clean > 0.0) & (w_raw < _SUB_FLOOR_F64))).all()
    w_ok = torch.isfinite(w).all() & (w >= 0.0).all() & torch.isfinite(w_sum) & (w_sum > 0.0) & no_w_drop
    return torch.where(w_ok, w_raw, torch.full_like(w_clean, float("nan"))), w_ok


def phi_stable_f64_v80(s: Tensor) -> Tensor:
    """Stable full-precision FP64 evaluation of ``phi(s) = (exp(s) - 1 - s) / s^2`` with ``phi(0) = 1/2``."""
    s64 = s.to(dtype=torch.float64)
    is_fin = torch.isfinite(s64)
    small, neg_large, pos_large = is_fin & (s64.abs() < 1e-2), is_fin & (s64 <= -700.0), is_fin & (s64 >= 50.0)
    s_mid = torch.where(small | neg_large | pos_large | (~is_fin), torch.ones_like(s64), s64)
    s_sm = torch.where(small, s64, torch.zeros_like(s64))
    taylor = 0.5 + s_sm * (
        1.0 / 6.0 + s_sm * (1.0 / 24.0 + s_sm * (1.0 / 120.0 + s_sm * (1.0 / 720.0 + s_sm / 5040.0)))
    )
    exact = (torch.expm1(s_mid) - s_mid) / (s_mid * s_mid)
    s_neg = torch.where(neg_large, s64, -torch.ones_like(s64))
    neg_asym = (-1.0 / s_neg - 1.0) / s_neg
    s_pos = torch.where(pos_large, s64, torch.full_like(s64, 50.0))
    log_pos = s_pos - 2.0 * torch.log(s_pos)
    pos_asym = torch.where(
        log_pos > _MAX_LOG_F64, torch.full_like(s64, float("inf")), torch.exp(log_pos.clamp_max(_MAX_LOG_F64))
    )
    out = torch.where(pos_large, pos_asym, torch.where(neg_large, neg_asym, torch.where(small, taylor, exact)))
    out = torch.where(torch.isposinf(s64), torch.full_like(s64, float("inf")), out)
    out = torch.where(torch.isneginf(s64), torch.zeros_like(s64), out)
    return torch.where(torch.isnan(s64), s64, out)


def _bregman_kl_term_f64(p: Tensor, log_p: Tensor, log_q: Tensor) -> Tensor:
    """Term-by-term nonnegative Bregman KL summand ``q - p - p*(log q - log p)``."""
    u = log_q - log_p
    small = u.abs() < 1e-2
    u_small = torch.where(small, u, torch.zeros_like(u))
    q_exp = torch.exp(log_q)
    p_times_u = torch.where(p > 0.0, p * u, torch.zeros_like(u))
    large_term = (q_exp - p) - p_times_u
    small_term = p * (u_small * u_small) * phi_stable_f64_v80(u_small)
    return torch.where(small, small_term, large_term)


def _two_diff_f64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth error-free transformation: exact ``a - b == s + e`` in binary64 (106-bit exact)."""
    s = a - b
    bb = s - a
    e_raw = (a - (s - bb)) - (b + bb)
    e = torch.where(torch.isfinite(s) & torch.isfinite(e_raw), e_raw, torch.zeros_like(s))
    return s, e


def _shift_log_prob_f64(z: Tensor, dev: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Shift logits via Knuth TwoDiff & compute 3-tier TwoSum compensated ``log_softmax`` (R10-01!)."""
    z64 = z.detach().to(device=dev, dtype=torch.float64)
    zs, e = _two_diff_f64(z64, z64.amax(dim=-1, keepdim=True))
    se = _sum_3tier_f64(torch.exp(zs), keepdim=True)
    fin_z = torch.isfinite(z64).all(dim=-1, keepdim=True)
    lse = torch.where(fin_z, torch.log(se.clamp_min(1.0)), torch.full_like(se, float("nan")))
    lp = zs - lse
    return z64, zs, e, lp, torch.exp(lp)


def _twosum_shifted_diff_f64(sb: Tensor, eb: Tensor, sa: Tensor, ea: Tensor) -> tuple[Tensor, Tensor]:
    """Exact 4-term double-double shift-invariant diff ``(z_b - m_b) - (z_a - m_a)`` + FP64 error (R12-02!)."""
    d_hi, d_lo = _two_diff_f64(sb, sa)
    e_hi, e_lo = _two_diff_f64(eb, ea)
    t_hi, t_lo = _twosum_f64(d_hi, e_hi)
    u_hi, u_lo = _twosum_f64(d_lo, e_lo)
    v_hi, v_lo = _twosum_f64(t_lo, u_hi)
    w_hi, w_lo = _twosum_f64(t_hi, v_hi)
    shifted = w_hi + (w_lo + (v_lo + u_lo))
    err = 4.0 * _EPS_F64 * shifted.abs() + 16.0 * (_EPS_F64 * _EPS_F64) * (d_lo.abs() + eb.abs() + ea.abs())
    return shifted, err


def _bregman_psi_term_f64(a_prob: Tensor, log_a: Tensor, tilde_ba: Tensor, lpt_exact: Tensor) -> Tensor:
    """Per-coordinate nonnegative Bregman summand ``a_v*(exp(t_v)-1-t_v)`` using cancellation-free ``lpt_exact``."""
    small = tilde_ba.abs() < 1.0
    neg_big = tilde_ba <= -1.0
    normal_a = log_a >= -700.0
    t_sm = torch.where(small, tilde_ba, torch.zeros_like(tilde_ba))
    term_sm = a_prob * (t_sm * t_sm) * phi_stable_f64_v80(t_sm)
    t_neg = torch.where(neg_big, tilde_ba, -torch.ones_like(tilde_ba))
    neg_f = (-1.0 - t_neg) + torch.exp(t_neg.clamp_min(-745.0))
    term_neg = torch.where(normal_a, a_prob * neg_f, torch.exp((log_a + torch.log(neg_f)).clamp_max(50.0)))
    t_pos = torch.where(tilde_ba >= 1.0, tilde_ba, torch.ones_like(tilde_ba))
    t_mid = torch.where(t_pos <= 500.0, t_pos, torch.ones_like(t_pos))
    term_pos_norm = a_prob * (torch.expm1(t_mid) - t_mid)
    t_ps = torch.where(t_pos <= 50.0, t_pos, torch.ones_like(t_pos))
    log_em1 = torch.log((torch.expm1(t_ps) - t_ps).clamp_min(1e-300))
    p_lin = torch.where(a_prob > 0.0, a_prob * (1.0 + t_pos), torch.zeros_like(a_prob))
    term_pos_log = torch.where(
        t_pos <= 50.0,
        torch.exp((log_a + log_em1).clamp_max(50.0)),
        (torch.exp(lpt_exact.clamp_max(50.0)) - p_lin).clamp_min(0.0),
    )
    term_pos = torch.where(normal_a & (t_pos <= 500.0), term_pos_norm, term_pos_log)
    return torch.where(small, term_sm, torch.where(neg_big, term_neg, term_pos)).clamp_min(0.0)


def _twosum_pair_kl_f64(
    a: Tensor, log_a: Tensor, log_b: Tensor, sa: Tensor, ea: Tensor, sb: Tensor, eb: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute ``(D(a || b), dz_ba, tilde_ba, err_ba)`` via compensated TwoDiff Bregman (R7-01/R10-01)."""
    dz_ba, err_ba = _twosum_shifted_diff_f64(sb, eb, sa, ea)
    sub_large = (log_a < -700.0) & (dz_ba.abs() > 1e10)
    a_dz_log = torch.sign(dz_ba) * torch.exp((log_a + torch.log(dz_ba.abs().clamp_min(1e-300))).clamp_max(700.0))
    mean_ba = _sum_3tier_f64(torch.where(sub_large, a_dz_log, torch.where(a > 0.0, a * dz_ba, torch.zeros_like(dz_ba))))
    tilde_ba = dz_ba - mean_ba.unsqueeze(1)
    lse_a = -log_a.amax(dim=-1)
    lpt_exact = (sb + eb) - (lse_a + mean_ba).unsqueeze(1)
    max_lpt = lpt_exact.amax(dim=-1)
    psi_sum = _sum_3tier_f64(_bregman_psi_term_f64(a, log_a, tilde_ba, lpt_exact))
    kl_gen = _sum_3tier_f64(_bregman_kl_term_f64(a, log_a, log_b))
    kl = torch.where(max_lpt <= 50.0, torch.log1p(psi_sum.clamp_min(0.0)), kl_gen)
    err_lpt = 4.0 * _EPS_F64 * (sb.abs() + eb.abs() + lse_a.abs().unsqueeze(1) + mean_ba.abs().unsqueeze(1))
    err_eff = torch.where((a == 0.0) & (tilde_ba > 50.0), err_lpt, err_ba)
    return kl, dz_ba, tilde_ba, err_eff


def _exp_mant_exp_f64(
    log_a: Tensor,
    *,
    z_s: Tensor,
    e_z: Tensor,
    lse: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact 106-bit TwoDiff Cody-Waite ``exp(log_a) = m * 2^k`` (``m in [1, 2)``, 0 loss at -512, R11-02!)."""
    in_rng = torch.isfinite(log_a) & (log_a >= -3000.0)
    zs_c = torch.where(in_rng, z_s, torch.zeros_like(z_s))
    ez_c = torch.where(in_rng, e_z, torch.zeros_like(e_z))
    lse_c = torch.where(in_rng, lse, torch.zeros_like(lse))
    la_hi, la_lo = _two_diff_f64(zs_c, lse_c)
    la_lo = la_lo + ez_c
    la_hi = la_hi.clamp_max(0.0)
    la_lo = torch.where(la_hi == 0.0, la_lo.clamp_max(0.0), la_lo)
    k = torch.floor((la_hi + la_lo) / _LN2_F64)
    rem = ((la_hi - k * _LN2_HI_F64) - k * _LN2_LO_F64) + la_lo
    m = torch.exp(rem)
    return torch.where(in_rng, m, torch.zeros_like(m)), torch.where(in_rng, k, torch.full_like(k, -4500.0))


def _centered_prob_diff_f64(
    sa: Tensor,
    ea: Tensor,
    sb: Tensor,
    eb: Tensor,
    log_a: Tensor,
    log_b: Tensor,
    a_prob: Tensor,
    b_prob: Tensor,
    *,
    anchor_idx: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``(a_prob - b_prob, dz_ab, err_ab, err_dp)`` with anchor conservation & independent err_dp (R6-03)."""
    kl_ab, dz_ba, tilde_ba, err_ab = _twosum_pair_kl_f64(a_prob, log_a, log_b, sa, ea, sb, eb)
    lse_a, lse_b = -log_a.amax(dim=-1), -log_b.amax(dim=-1)
    small_kl = (kl_ab <= 0.1).unsqueeze(1)
    log_ratio_ba = torch.where(small_kl, tilde_ba - kl_ab.unsqueeze(1), dz_ba - (lse_b - lse_a).unsqueeze(1))
    use_expm1 = (a_prob > 0.0) & (log_ratio_ba <= 50.0) & ((log_a >= -700.0) | (log_ratio_ba <= 1.0))
    expm1_diff = -a_prob * torch.expm1(torch.where(use_expm1, log_ratio_ba, torch.zeros_like(log_ratio_ba)))
    raw_diff = torch.where(use_expm1, expm1_diff, a_prob - b_prob)
    p_max = torch.maximum(a_prob, b_prob)
    argmax_idx = torch.argmax(p_max, dim=-1, keepdim=True) if anchor_idx is None else anchor_idx
    is_argmax = torch.zeros_like(a_prob, dtype=torch.bool).scatter_(1, argmax_idx, True)
    non_max_sum = _sum_3tier_f64(torch.where(is_argmax, torch.zeros_like(raw_diff), raw_diff), keepdim=True)
    diff = torch.where(is_argmax, -non_max_sum, raw_diff)

    osc_ab = (dz_ba.amax(dim=-1, keepdim=True) - dz_ba.amin(dim=-1, keepdim=True)).clamp_min(0.0)
    abs_mean = _sum_3tier_f64(torch.where(a_prob > 0.0, a_prob * dz_ba.abs(), torch.zeros_like(dz_ba)), keepdim=True)
    err_lr = err_ab + torch.where(
        small_kl,
        8.0 * _EPS_F64 * abs_mean + 16.0 * _EPS_F64 * kl_ab.unsqueeze(1),
        16.0 * _EPS_F64 * (lse_a + lse_b).unsqueeze(1),
    )
    log_pm = torch.maximum(log_a, log_b).clamp_max(0.0)
    pmax_sub = torch.exp(log_pm.clamp_min(-745.0)) + torch.where(
        log_pm < -745.0, torch.full_like(p_max, _SUBNORM_F64), torch.zeros_like(p_max)
    )
    sub_tail = (osc_ab > 0.0) & ((log_a < -700.0) | (log_b < -700.0)) & (p_max < _SUB_FLOOR_F64)
    err_non = torch.where(
        use_expm1,
        16.0 * _EPS_F64 * raw_diff.abs() + b_prob * err_lr,
        16.0 * _EPS_F64 * (a_prob + b_prob) + a_prob * ea.abs() + b_prob * eb.abs(),
    )
    err_non = torch.where(sub_tail, torch.maximum(err_non, 2.0 * pmax_sub), err_non)
    err_arg = _sum_3tier_f64(torch.where(is_argmax, torch.zeros_like(err_non), err_non), keepdim=True)
    err_dp = torch.where(is_argmax, err_arg + 16.0 * _EPS_F64 * diff.abs(), err_non)
    return diff, -dz_ba, err_ab, err_dp


def _kl_pen_bounds_v80(
    var_q: Tensor, osc: Tensor, *, var_q_hi: Tensor | None = None, v_sz: int = 1
) -> tuple[Tensor, Tensor]:
    """Strict outward-rounded finite lower ``B^-`` and upper ``B^+`` bounds on ``D(q || q_u)`` (§5, R10-01!)."""
    v_lo = var_q.clamp_min(0.0)
    v_hi = v_lo if var_q_hi is None else var_q_hi.clamp_min(0.0)
    m = osc.clamp_min(0.0)
    cubic = (m * m * m) / 24.0
    b_minus = torch.maximum(torch.zeros_like(v_lo), torch.maximum(phi_stable_f64_v80(-m) * v_lo, 0.5 * v_lo - cubic))

    hi_hoeff = (m * m) / 8.0
    hi_cub = 0.5 * v_hi + cubic
    m_small = (m <= 400.0) & ((v_hi >= _SUB_FLOOR_F64) | (m <= 1.0))
    phi_pos = phi_stable_f64_v80(torch.where(m_small, m, torch.zeros_like(m))) * v_hi
    hi_phi = torch.where(m_small, phi_pos, hi_hoeff)
    hi_log = torch.where(m_small, torch.log1p(phi_pos.clamp_min(0.0)), hi_hoeff)
    b_plus = torch.minimum(torch.minimum(hi_phi, hi_log), torch.minimum(hi_cub, hi_hoeff))
    sub_f, zeros = torch.full_like(b_plus, _SUB_FLOOR_F64), torch.zeros_like(b_minus)
    pad = max(1024.0, 4.0 * float(v_sz)) * _EPS_F64
    b_minus = torch.where(b_minus >= _SUB_FLOOR_F64, (b_minus * (1.0 - pad)).clamp_min(0.0), zeros)
    bp_hi = b_plus * (1.0 + pad)
    b_plus = torch.where(m > 0.0, torch.where(bp_hi >= _SUB_FLOOR_F64, bp_hi, sub_f), zeros)
    return b_minus, b_plus


def _same_lse_pairs_f64(za_s: Tensor, ea: Tensor, zb_s: Tensor, eb: Tensor) -> tuple[Tensor, Tensor]:
    """Exact collision-free lexicographic ``(z_s, e)`` pair multiset & coord equality (R14-01!)."""
    za_c = torch.where(za_s == 0.0, torch.zeros_like(za_s), za_s)
    ea_c = torch.where(ea == 0.0, torch.zeros_like(ea), ea)
    zb_c = torch.where(zb_s == 0.0, torch.zeros_like(zb_s), zb_s)
    eb_c = torch.where(eb == 0.0, torch.zeros_like(eb), eb)
    pa1 = torch.argsort(ea_c, dim=-1, stable=True)
    za1, ea1 = za_c.gather(1, pa1), ea_c.gather(1, pa1)
    pa2 = torch.argsort(za1, dim=-1, stable=True)
    za_o, ea_o = za1.gather(1, pa2), ea1.gather(1, pa2)
    pb1 = torch.argsort(eb_c, dim=-1, stable=True)
    zb1, eb1 = zb_c.gather(1, pb1), eb_c.gather(1, pb1)
    pb2 = torch.argsort(zb1, dim=-1, stable=True)
    zb_o, eb_o = zb1.gather(1, pb2), eb1.gather(1, pb2)
    same_lse = (za_o == zb_o).all(dim=-1, keepdim=True) & (ea_o == eb_o).all(dim=-1, keepdim=True)
    exact_zero_pq = same_lse & (za_c == zb_c) & (ea_c == eb_c)
    return same_lse, exact_zero_pq


def _norm_me_f64(x: Tensor, nz: Tensor) -> tuple[Tensor, Tensor]:
    xa = torch.where(nz, x.abs().clamp_min(_SUBNORM_F64), torch.ones_like(x))
    ex = torch.where(nz, torch.floor(torch.log2(xa)), torch.zeros_like(xa))
    e1 = torch.trunc(0.5 * ex)
    return (torch.where(nz, x, torch.zeros_like(x)) * torch.exp2(-e1)) * torch.exp2(e1 - ex), ex


def _mul_me_f64(w: Tensor, dm: Tensor, de: Tensor, a_s: Tensor, a_exp: Tensor, r: Tensor) -> Tensor:
    """Exponent-safe 4-factor product ``w * (dm * 2^de) * (a_s * 2^a_exp) * r`` (0 subnormal loss, R9-03!)."""
    nz = (w != 0.0) & (dm != 0.0) & (a_s != 0.0) & (r != 0.0)
    wm, ew = _norm_me_f64(w, nz)
    dmm, ed_extra = _norm_me_f64(dm, nz)
    am, ea = _norm_me_f64(a_s, nz)
    rm, er = _norm_me_f64(r, nz)
    et = (ew + (de + ed_extra) + (ea + a_exp) + er).clamp(-1200.0, 1100.0)
    e1 = torch.trunc(0.5 * et)
    out = (((wm * dmm) * (am * rm)) * torch.exp2(e1)) * torch.exp2(et - e1)
    return torch.where(nz, out, torch.zeros_like(out))


def _reduce_me_vec_f64(
    w: Tensor,
    dm: Tensor,
    de: Tensor,
    a_s: Tensor,
    a_exp: Tensor,
    r: Tensor,
    *,
    abs_scale: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Overflow-safe, order-invariant per-coord exponent-shifted reduction of ``w*(dm*2^de)*(a_s*2^a_exp)*r``."""
    nz = (w != 0.0) & (dm != 0.0) & (a_s != 0.0) & (r != 0.0)
    wm, ew = _norm_me_f64(w, nz)
    dmm, ed = _norm_me_f64(dm, nz)
    am, ea = _norm_me_f64(a_s, nz)
    rm, er = _norm_me_f64(r, nz)
    et = ew + (de + ed) + (ea + a_exp) + er
    m_prod = torch.where(nz, (wm * dmm) * (am * rm), torch.zeros_like(et))
    has_p = nz.any(dim=(0, 1))
    e_ref = torch.where(nz, et, torch.full_like(et, -1e9)).amax(dim=(0, 1))
    e_ref = torch.where(has_p, e_ref, torch.zeros_like(e_ref))
    sc = torch.where(nz, m_prod * torch.exp2((et - e_ref.view(1, 1, -1)).clamp_min(-1075.0)), torch.zeros_like(et))
    p_dim = int(sc.shape[-1])
    s_sum = _sum_3tier_f64(sc.reshape(-1, p_dim).transpose(0, 1))
    a_sum = _sum_3tier_f64(sc.abs().reshape(-1, p_dim).transpose(0, 1)) * float(abs_scale)

    def _sc3(val: Tensor, exp_t: Tensor) -> Tensor:
        ec = exp_t.clamp(-2500.0, 2500.0)
        e1 = torch.trunc(ec / 3.0)
        e2 = torch.trunc(0.5 * (ec - e1))
        return ((val * torch.exp2(e1)) * torch.exp2(e2)) * torch.exp2(ec - e1 - e2)

    vec = torch.where(has_p, _sc3(s_sum, e_ref), torch.zeros_like(s_sum))
    abs_vec = torch.where(has_p, _sc3(a_sum, e_ref), torch.zeros_like(a_sum))
    return vec, abs_vec
