# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Phase A SwiGLU sparsity ceiling, Gram dual omission bounds & gauge-invariant expert partitioning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.swiglu_subcircuit.spectral_diagnostics import extract_bool_v80, extract_scalars_f64_v80

__all__ = [
    "DEFAULT_SPARSITY_RHOS_V80",
    "PARTITION_STRATEGIES_V80",
    "build_balanced_expert_partition_v80",
    "coarsen_nested_partition_v80",
    "compute_gauge_invariant_neuron_features_v80",
    "evaluate_phase_a_sparsity_ceiling_v80",
    "serialize_phase_a_sparsity_ceiling_v80",
    "solve_gram_omission_bounds_v80",
]

DEFAULT_SPARSITY_RHOS_V80: tuple[float, ...] = (0.10, 0.20, 0.30, 0.35, 0.40, 0.50)
PARTITION_STRATEGIES_V80: tuple[str, ...] = (
    "random",
    "gate_cosine",
    "activation_cooccurrence",
    "residual_energy_cooccurrence",
    "signed_contribution_similarity",
)


@torch.no_grad()
def _project_capped_simplex_v80(u: Tensor, target_sum: int, *, n_bisect: int = 20) -> Tensor:
    """Pure-device projection onto ``{z in [0, 1]^N : sum_i z_i = target_sum}`` via bisection."""
    lo = u.amin(dim=-1, keepdim=True) - 1.0
    hi = u.amax(dim=-1, keepdim=True)
    h_f = float(target_sum)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        s = (u - mid).clamp(0.0, 1.0).sum(dim=-1, keepdim=True)
        lo = torch.where(s > h_f, mid, lo)
        hi = torch.where(s > h_f, hi, mid)
    return (u - 0.5 * (lo + hi)).clamp(0.0, 1.0)


@torch.no_grad()
def _batched_psd_check_f64(gn: Tensor) -> tuple[Tensor, Tensor]:
    """Complete-diagonal-pivoting batched Cholesky PSD check + certified Gershgorin eigenvalue slack."""
    m_tok, n_exp = int(gn.shape[0]), int(gn.shape[1])
    dev = gn.device
    rem = gn.clone()
    used = torch.zeros((m_tok, n_exp), device=dev, dtype=torch.bool)
    finite_ok = torch.isfinite(gn).all(dim=(1, 2))
    worst_neg = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
    neg_inf = torch.full((m_tok, n_exp), -float("inf"), device=dev, dtype=torch.float64)
    pos_inf = torch.full((m_tok, n_exp), float("inf"), device=dev, dtype=torch.float64)
    ar_n = torch.arange(n_exp, device=dev, dtype=torch.int64).unsqueeze(0)
    for _ in range(n_exp):
        diag_r = torch.diagonal(rem, dim1=1, dim2=2)
        d_min = torch.where(used, pos_inf, diag_r).amin(dim=-1)
        worst_neg = torch.maximum(worst_neg, (-d_min).clamp_min(0.0))
        piv = torch.where(used, neg_inf, diag_r).argmax(dim=-1)
        d_max = diag_r.gather(1, piv.unsqueeze(1)).squeeze(1)
        do_piv = d_max > 1.0e-13
        col = rem.gather(2, piv.view(m_tok, 1, 1).expand(m_tok, n_exp, 1)).squeeze(2)
        scale = torch.where(do_piv, 1.0 / d_max.clamp_min(1.0e-30), torch.zeros_like(d_max))
        rem = rem - (col.unsqueeze(2) * col.unsqueeze(1)) * scale.view(m_tok, 1, 1)
        rem = 0.5 * (rem + rem.transpose(1, 2))
        used = used | ((piv.unsqueeze(1) == ar_n) & do_piv.unsqueeze(1))
        keep_rc = (~used).to(torch.float64)
        rem = rem * (keep_rc.unsqueeze(2) * keep_rc.unsqueeze(1))
    rem_max = rem.abs().amax(dim=(1, 2))
    psd_tol = 1.0e-11 * float(n_exp)
    psd_valid = finite_ok & (worst_neg <= psd_tol) & (rem_max <= psd_tol)
    cert_eps = float(n_exp) * torch.maximum(worst_neg, rem_max) + float(n_exp) * 1.0e-12
    return psd_valid, cert_eps


@torch.no_grad()
def _refine_mask_1swap_v80(
    gn: Tensor,
    diag_g: Tensor,
    mask_init: Tensor,
    *,
    n_exchange_steps: int,
) -> tuple[Tensor, Tensor]:
    """Exact monotone 1-swap refinement using ``q(m') - q(m) = G_ii + G_jj + 2((Gm)_j - (Gm)_i) - 2 G_ij``."""
    m_tok, n_exp = int(gn.shape[0]), int(gn.shape[1])
    ar_n = torch.arange(n_exp, device=gn.device, dtype=torch.int64).unsqueeze(0)
    mask_f = mask_init.clone()
    gm = torch.bmm(gn, mask_f.unsqueeze(-1)).squeeze(-1)
    best_q = (mask_f * gm).sum(dim=-1)
    for _ in range(max(0, int(n_exchange_steps))):
        in_m = mask_f > 0.5
        d_swap = (diag_g.unsqueeze(2) + diag_g.unsqueeze(1)) + 2.0 * (gm.unsqueeze(1) - gm.unsqueeze(2)) - 2.0 * gn
        d_masked = torch.where(in_m.unsqueeze(2) & (~in_m).unsqueeze(1), d_swap, torch.zeros_like(d_swap))
        flat_best = d_masked.reshape(m_tok, n_exp * n_exp).argmin(dim=-1)
        best_val = d_masked.reshape(m_tok, n_exp * n_exp).gather(1, flat_best.unsqueeze(-1)).squeeze(-1)
        out_i, in_j = flat_best // n_exp, flat_best % n_exp
        cand_m = mask_f + (
            (in_j.unsqueeze(1) == ar_n).to(torch.float64) - (out_i.unsqueeze(1) == ar_n).to(torch.float64)
        )
        cand_gm = torch.bmm(gn, cand_m.unsqueeze(-1)).squeeze(-1)
        cand_q = (cand_m * cand_gm).sum(dim=-1)
        accept = (best_val < -1.0e-11) & (cand_q < best_q - 1.0e-12)
        mask_f = torch.where(accept.unsqueeze(-1), cand_m, mask_f)
        gm = torch.where(accept.unsqueeze(-1), cand_gm, gm)
        best_q = torch.where(accept, cand_q, best_q)
    return mask_f, best_q


@torch.no_grad()
def solve_gram_omission_bounds_v80(
    gram_g: Tensor,
    k_active: int,
    *,
    n_pgd_steps: int = 24,
    n_exchange_steps: int = 4,
    residuals: Tensor | None = None,
    validate_psd: bool = True,
) -> dict[str, Tensor]:
    """Compute feasible upper bound & exact convex-relaxation dual lower bound on ``min_{|m|=h} m^T G m``."""
    if gram_g.ndim != 3 or int(gram_g.shape[1]) != int(gram_g.shape[2]):
        raise ValueError(f"gram_g must be 3D [M, N, N], got {tuple(gram_g.shape)}")
    m_tok, n_exp = int(gram_g.shape[0]), int(gram_g.shape[1])
    k_act = int(k_active)
    if k_act < 0 or k_act > n_exp:
        raise ValueError(f"k_active must satisfy 0 <= k <= {n_exp}, got {k_act}")
    if residuals is not None and (residuals.ndim != 3 or tuple(residuals.shape[:2]) != (m_tok, n_exp)):
        raise ValueError(f"residuals must be 3D [M={m_tok}, N={n_exp}, d], got {tuple(residuals.shape)}")
    dev = gram_g.device
    g_raw = gram_g.to(torch.float64)
    # Overflow-proof max-abs scaling BEFORE symmetrization & squaring (handles 2**511 Grams cleanly!)
    g_abs_max = g_raw.abs().amax(dim=(1, 2))
    safe_gmax = torch.where(g_abs_max > 0.0, g_abs_max, torch.ones_like(g_abs_max))
    g_scaled = g_raw / safe_gmax.view(m_tok, 1, 1)
    g_unit = 0.5 * g_scaled + 0.5 * g_scaled.transpose(1, 2)
    gn_frob = torch.sqrt(g_unit.square().sum(dim=(1, 2)).clamp_min(0.0)).clamp_min(1.0e-30)
    gn = g_unit / gn_frob.view(m_tok, 1, 1)
    r64 = residuals.to(device=dev, dtype=torch.float64) if residuals is not None else None
    if validate_psd:
        psd_valid, cert_eps = _batched_psd_check_f64(gn)
        g_fin = torch.isfinite(g_raw).all(dim=(1, 2))
        r_fin = (
            torch.ones((m_tok,), device=dev, dtype=torch.bool) if r64 is None else torch.isfinite(r64).all(dim=(1, 2))
        )
        psd_valid = psd_valid & g_fin & r_fin
        if not extract_bool_v80(psd_valid.all()):
            raise ValueError("gram_g and residuals must be finite and positive semidefinite for Gram omission bounds")
    else:
        psd_valid = torch.ones((m_tok,), device=dev, dtype=torch.bool)
        cert_eps = torch.full((m_tok,), float(n_exp) * 1.0e-12, device=dev, dtype=torch.float64)

    if r64 is not None:
        d_res = int(r64.shape[-1])
        sc_all = r64.abs().amax(dim=(1, 2))
        r_all_n = r64 / torch.where(sc_all > 0.0, sc_all, torch.ones_like(sc_all)).view(m_tok, 1, 1)
        g_r = torch.einsum("mnd,mpd->mnp", r_all_n, r_all_n)
        g_r = 0.5 * g_r + 0.5 * g_r.transpose(1, 2)
        gr_frob = torch.sqrt(g_r.square().sum(dim=(1, 2)).clamp_min(0.0)).clamp_min(1.0e-30)
        gn_opt = g_r / gr_frob.view(m_tok, 1, 1)
        cert_opt = torch.full(
            (m_tok,), float(n_exp) * float(2 * d_res + 16) * (2.0**-52), device=dev, dtype=torch.float64
        )
    else:
        d_res, sc_all, r_all_n, gr_frob, gn_opt, cert_opt = 0, g_abs_max, g_unit, gn_frob, gn, cert_eps

    pos_inf = torch.full((m_tok,), float("inf"), device=dev, dtype=torch.float64)
    neg_inf = torch.full((m_tok,), -float("inf"), device=dev, dtype=torch.float64)

    def _step_out(val: Tensor, mask_step: Tensor, target: Tensor) -> Tensor:
        out = val
        for _ in range(4):
            out = torch.where(mask_step, torch.nextafter(out, target), out)
        return out

    def _finalize(omit_m: Tensor, q_lo: Tensor, q_hi: Tensor) -> dict[str, Tensor]:
        out_fin = torch.isfinite(q_lo) & torch.isfinite(q_hi)
        valid_out = psd_valid & out_fin
        if validate_psd and not extract_bool_v80(out_fin.all()):
            raise ValueError("Gram omission bounds overflowed finite FP64 range; cannot certify finite bounds")
        return {
            "omission_mask": omit_m,
            "active_mask": ~omit_m,
            "q_upper": q_hi,
            "q_lower": q_lo,
            "psd_valid": valid_out,
        }

    def _witness_q_bounds(mask_f: Tensor) -> tuple[Tensor, Tensor]:
        if r64 is not None:
            r_m = r64 * mask_f.unsqueeze(-1)
            sc_r = r_m.abs().amax(dim=(1, 2))
            has_nz = sc_r > 0.0
            r_n = r_m / torch.where(has_nz, sc_r, torch.ones_like(sc_r)).view(m_tok, 1, 1)
            s_n = r_n.sum(dim=1)
            q_n = s_n.square().sum(dim=-1)
            e_n = (r_n.abs() * (float(h_omit + 4) * (2.0**-52))).sum(dim=1)
            err_n = (2.0 * s_n.abs() * e_n + e_n.square()).sum(dim=-1) + (float(2 * d_res + 24) * (2.0**-52)) * q_n
            q_hi_n, q_lo_n = q_n + err_n, (q_n - err_n).clamp_min(0.0)
            q_hi = _step_out((q_hi_n * sc_r) * sc_r, has_nz & (q_hi_n > 0.0), pos_inf)
            q_lo = _step_out((q_lo_n * sc_r) * sc_r, q_lo_n > 0.0, neg_inf).clamp_min(0.0)
            return q_lo, q_hi
        g_sub = g_raw * (mask_f.unsqueeze(2) * mask_f.unsqueeze(1))
        sub_max = g_sub.abs().amax(dim=(1, 2))
        has_sub = sub_max > 0.0
        g_sub_s = g_sub / torch.where(has_sub, sub_max, torch.ones_like(sub_max)).view(m_tok, 1, 1)
        g_sub_u = 0.5 * g_sub_s + 0.5 * g_sub_s.transpose(1, 2)
        q_u = g_sub_u.sum(dim=(1, 2))
        err_u = float(4 * n_exp + 24) * (2.0**-52) * g_sub_s.abs().sum(dim=(1, 2))
        return _step_out((q_u - err_u) * sub_max, has_sub, neg_inf), _step_out(
            (q_u + err_u) * sub_max, has_sub, pos_inf
        )

    fp_eps = float(4 * n_exp * n_exp + 32) * (2.0**-52)
    h_omit = n_exp - k_act
    if h_omit == 0:
        z_m = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
        return _finalize(torch.zeros((m_tok, n_exp), device=dev, dtype=torch.bool), z_m.clone(), z_m)
    if h_omit == n_exp:
        m_all = torch.ones((m_tok, n_exp), device=dev, dtype=torch.bool)
        q_lo_all, q_hi_all = _witness_q_bounds(m_all.to(torch.float64))
        if r64 is None:
            q_u_all = (m_all.to(torch.float64) * g_unit.sum(dim=-1)).sum(dim=-1)
            q_lo_all = torch.minimum(
                q_lo_all,
                _step_out(
                    (q_u_all - fp_eps * torch.maximum(q_u_all.abs(), gn_frob)) * g_abs_max, g_abs_max > 0.0, neg_inf
                ),
            )
        return _finalize(m_all, q_lo_all, q_hi_all)

    diag_g = torch.diagonal(gn_opt, dim1=1, dim2=2)
    inf_row = torch.full((m_tok, n_exp), float("inf"), device=dev, dtype=torch.float64)
    ar_n = torch.arange(n_exp, device=dev, dtype=torch.int64).unsqueeze(0)
    m_a = torch.zeros((m_tok, n_exp), device=dev, dtype=torch.float64)
    gm_a = torch.zeros((m_tok, n_exp), device=dev, dtype=torch.float64)
    for _ in range(h_omit):
        pick = torch.where(m_a > 0.5, inf_row, diag_g + 2.0 * gm_a).argmin(dim=-1)
        oh = (pick.unsqueeze(1) == ar_n).to(torch.float64)
        m_a, gm_a = m_a + oh, gm_a + torch.bmm(gn_opt, oh.unsqueeze(-1)).squeeze(-1)
    m_a, _ = _refine_mask_1swap_v80(gn_opt, diag_g, m_a, n_exchange_steps=n_exchange_steps)

    m_b = torch.ones((m_tok, n_exp), device=dev, dtype=torch.float64)
    gm_b = gn_opt.sum(dim=-1)
    for _ in range(k_act):
        pick = torch.where(m_b < 0.5, inf_row, diag_g - 2.0 * gm_b).argmin(dim=-1)
        oh = (pick.unsqueeze(1) == ar_n).to(torch.float64)
        m_b, gm_b = m_b - oh, gm_b - torch.bmm(gn_opt, oh.unsqueeze(-1)).squeeze(-1)
    m_b, _ = _refine_mask_1swap_v80(gn_opt, diag_g, m_b, n_exchange_steps=n_exchange_steps)

    _, q_ua = _witness_q_bounds(m_a)
    _, q_ub = _witness_q_bounds(m_b)
    pick_b = q_ub < q_ua
    mask_f = torch.where(pick_b.unsqueeze(-1), m_b, m_a)
    q_upper = torch.where(pick_b, q_ub, q_ua)

    eye_n = torch.eye(n_exp, device=dev, dtype=torch.float64).unsqueeze(0)
    gn_psd = gn_opt + cert_opt.view(m_tok, 1, 1) * eye_n

    def _dual_at_n(z_t: Tensor) -> Tensor:
        gz = torch.bmm(gn_psd, z_t.unsqueeze(-1)).squeeze(-1)
        smallest_h, _ = torch.topk(2.0 * gz, k=h_omit, dim=-1, largest=False)
        return -(z_t * gz).sum(dim=-1) + smallest_h.sum(dim=-1)

    z_cur = torch.full((m_tok, n_exp), float(h_omit) / float(n_exp), device=dev, dtype=torch.float64)
    q_low_n = torch.maximum(_dual_at_n(z_cur), _dual_at_n(mask_f))
    step_sz = torch.full((m_tok, 1), 0.5, device=dev, dtype=torch.float64)
    for _ in range(max(0, int(n_pgd_steps))):
        z_cur = _project_capped_simplex_v80(
            z_cur - step_sz * (2.0 * torch.bmm(gn_psd, z_cur.unsqueeze(-1)).squeeze(-1)), h_omit
        )
        q_low_n = torch.maximum(q_low_n, _dual_at_n(z_cur))

    if r64 is not None:
        g_abs_n = r_all_n.abs().sum(dim=1).square().sum(dim=-1)
        err_r_u = float(h_omit) * cert_opt * gr_frob + (fp_eps + float(2 * d_res + 24) * (2.0**-52)) * torch.maximum(
            g_abs_n, gr_frob
        )
        q_low_u = (q_low_n * gr_frob - err_r_u).clamp_min(0.0)
        q_low_adj = _step_out((q_low_u * sc_all) * sc_all, q_low_u > 0.0, neg_inf).clamp_min(0.0)
    else:
        q_low_u = (q_low_n - float(h_omit) * cert_eps) * gn_frob
        slack_u = fp_eps * torch.maximum(q_low_u.abs(), gn_frob)
        q_low_adj = _step_out((q_low_u - slack_u) * g_abs_max, g_abs_max > 0.0, neg_inf)
    return _finalize(mask_f > 0.5, torch.minimum(q_low_adj, q_upper), q_upper)


@torch.no_grad()
def evaluate_phase_a_sparsity_ceiling_v80(
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    x_tok: Tensor,
    *,
    x_cal: Tensor | None = None,
    rhos: Sequence[float] = DEFAULT_SPARSITY_RHOS_V80,
    shared_frac: float = 0.10,
) -> dict[str, Any]:
    """Pure-device Phase A sparsity ceiling curves (zero leakage when ``x_cal`` supplied, FakeCUDA safe!)."""
    if x_tok.ndim != 2:
        raise ValueError(f"x_tok must be 2D [M, d], got {tuple(x_tok.shape)}")
    if x_cal is not None and (x_cal.ndim != 2 or int(x_cal.shape[1]) != int(x_tok.shape[1])):
        raise ValueError(f"x_cal must be 2D [M_cal, d={x_tok.shape[1]}], got {tuple(x_cal.shape)}")
    dev = x_tok.device
    wg64, wu64, wd64 = (t.detach().to(device=dev, dtype=torch.float64) for t in (w_gate, w_up, w_down))
    x_ev = x_tok.detach().to(device=dev, dtype=torch.float64)
    x_fit = x_ev if x_cal is None else x_cal.detach().to(device=dev, dtype=torch.float64)
    m_ev, d_ff, m_fit = int(x_ev.shape[0]), int(wg64.shape[0]), int(x_fit.shape[0])
    d_norms = torch.sqrt(wd64.square().sum(dim=0).clamp_min(0.0))
    a_fit = F.silu(x_fit @ wg64.transpose(0, 1)) * (x_fit @ wu64.transpose(0, 1))
    y_fit = a_fit @ wd64.transpose(0, 1)
    contrib_fit = a_fit.abs() * d_norms.unsqueeze(0)
    global_en_fit = contrib_fit.square().mean(dim=0)

    a_ev = F.silu(x_ev @ wg64.transpose(0, 1)) * (x_ev @ wu64.transpose(0, 1))
    y_ev = a_ev @ wd64.transpose(0, 1)
    y_norm2 = y_ev.square().sum(dim=-1).clamp_min(1.0e-30)
    contrib_ev = a_ev.abs() * d_norms.unsqueeze(0)

    # Non-tautological all-on check via genuine AdditiveResidualMoELayerV80.from_dense_mlp + deployed forward!
    from chord_v80.swiglu_subcircuit.residual_moe import AdditiveResidualMoELayerV80

    n_blk = 4 if d_ff >= 4 else 1
    blk_sz = d_ff // n_blk
    rem_sh = d_ff - n_blk * blk_sz
    d_in = int(x_ev.shape[1])
    gp_tmp = torch.nn.Linear(d_in, d_ff, bias=False, device=dev, dtype=torch.float64)
    up_tmp = torch.nn.Linear(d_in, d_ff, bias=False, device=dev, dtype=torch.float64)
    dp_tmp = torch.nn.Linear(d_ff, d_in, bias=False, device=dev, dtype=torch.float64)
    for lin_m, w_m in ((gp_tmp, wg64), (up_tmp, wu64), (dp_tmp, wd64)):
        lin_m.weight.copy_(w_m)
    moe_check = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp_tmp,
        up_tmp,
        dp_tmp,
        torch.arange(rem_sh, device=dev, dtype=torch.int64),
        torch.arange(rem_sh, d_ff, device=dev, dtype=torch.int64).reshape(n_blk, blk_sz),
        k_active=n_blk,
    )
    all_on_max_err = (moe_check(x_ev) - y_ev).abs().amax()

    curves: dict[str, dict[str, Tensor]] = {}
    for rho in rhos:
        rf = float(rho)
        if rf <= 0.0 or rf > 1.0:
            raise ValueError(f"rho must be in (0, 1], got {rf}")
        w_keep = min(d_ff, max(1, int(round(rf * d_ff))))
        _, st_idx = torch.topk(global_en_fit, k=w_keep, dim=0)
        y_st = a_ev.index_select(1, st_idx) @ wd64.index_select(1, st_idx).transpose(0, 1)
        rel_st = torch.sqrt((y_ev - y_st).square().sum(dim=-1) / y_norm2).mean()
        _, en_idx = torch.topk(contrib_ev, k=w_keep, dim=-1)
        keep_mask = torch.zeros((m_ev, d_ff), device=dev, dtype=torch.bool).scatter_(1, en_idx, True)
        err_en = y_ev - torch.where(keep_mask, a_ev, torch.zeros_like(a_ev)) @ wd64.transpose(0, 1)
        rel_en = torch.sqrt(err_en.square().sum(dim=-1) / y_norm2).mean()
        omit_e_sum = torch.where(~keep_mask, contrib_ev.square(), torch.zeros_like(contrib_ev)).sum(dim=-1)
        cancel_ratio = ((err_en.square().sum(dim=-1) - omit_e_sum) / omit_e_sum.clamp_min(1.0e-30)).mean()
        _, fit_en_idx = torch.topk(contrib_fit, k=w_keep, dim=-1)
        fit_mask = torch.zeros((m_fit, d_ff), device=dev, dtype=torch.bool).scatter_(1, fit_en_idx, True)
        mean_bias = (y_fit - torch.where(fit_mask, a_fit, torch.zeros_like(a_fit)) @ wd64.transpose(0, 1)).mean(
            dim=0, keepdim=True
        )
        rel_mean = torch.sqrt((err_en - mean_bias).square().sum(dim=-1) / y_norm2).mean()
        w_sh = min(w_keep, max(0, int(round(float(shared_frac) * d_ff))))
        w_rem = w_keep - w_sh
        sh_mask = torch.zeros((1, d_ff), device=dev, dtype=torch.bool)
        if w_sh > 0:
            _, sh_idx = torch.topk(global_en_fit, k=w_sh, dim=0)
            sh_mask.scatter_(1, sh_idx.unsqueeze(0), True)
        if w_rem > 0:
            _, rem_idx = torch.topk(
                torch.where(sh_mask, torch.full_like(contrib_ev, -1.0), contrib_ev), k=w_rem, dim=-1
            )
            sp_mask = sh_mask.expand(m_ev, d_ff).clone().scatter_(1, rem_idx, True)
        else:
            sp_mask = sh_mask.expand(m_ev, d_ff)
        y_sp = torch.where(sp_mask, a_ev, torch.zeros_like(a_ev)) @ wd64.transpose(0, 1)
        rel_sp = torch.sqrt((y_ev - y_sp).square().sum(dim=-1) / y_norm2).mean()
        curves[f"{rf:.2f}"] = {
            "active_width": torch.full((), float(w_keep), device=dev, dtype=torch.float64),
            "static_pruning_rel_l2": rel_st,
            "raw_energy_oracle_rel_l2": rel_en,
            "shared_peeled_energy_rel_l2": rel_sp,
            "mean_compensated_energy_rel_l2": rel_mean,
            "omitted_signed_cancellation_ratio": cancel_ratio,
        }

    return {
        "d_ff": d_ff,
        "calibration_split_separated": x_cal is not None,
        "all_on_identity_max_err": all_on_max_err,
        "curves": curves,
    }


def serialize_phase_a_sparsity_ceiling_v80(res: Mapping[str, Any]) -> dict[str, Any]:
    """Convert pure-device Phase A sparsity ceiling tensors via ONE batched transfer."""
    rho_keys = list(res["curves"].keys())
    m_keys = (
        "active_width",
        "static_pruning_rel_l2",
        "raw_energy_oracle_rel_l2",
        "shared_peeled_energy_rel_l2",
        "mean_compensated_energy_rel_l2",
        "omitted_signed_cancellation_ratio",
    )
    vals = extract_scalars_f64_v80(
        [res["all_on_identity_max_err"], *(res["curves"][rk][mk] for rk in rho_keys for mk in m_keys)]
    )
    return {
        "d_ff": int(res["d_ff"]),
        "calibration_split_separated": bool(res["calibration_split_separated"]),
        "all_on_identity_max_err": vals[0],
        "curves": {
            rk: {mk: vals[1 + i * len(m_keys) + j] for j, mk in enumerate(m_keys)} for i, rk in enumerate(rho_keys)
        },
    }


@torch.no_grad()
def compute_gauge_invariant_neuron_features_v80(
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    *,
    signed_sketch: Tensor | None = None,
    neuron_energy_by_tier: Mapping[str, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Compute monomial-gauge-invariant neuron features (invariant under ``u_j -> c_j u_j, d_j -> d_j/c_j``)."""
    wg = w_gate.detach().to(torch.float64)
    wu = w_up.detach().to(torch.float64)
    wd = w_down.detach().to(torch.float64)
    dev, d_ff = wg.device, int(wg.shape[0])
    gate_dir = wg / torch.sqrt(wg.square().sum(dim=1, keepdim=True).clamp_min(1.0e-30))
    un = torch.sqrt(wu.square().sum(dim=1).clamp_min(1.0e-30))
    dn = torch.sqrt(wd.square().sum(dim=0).clamp_min(1.0e-30))
    ud_prod_norm = un * dn
    if signed_sketch is not None:
        sk = signed_sketch.detach().to(device=dev, dtype=torch.float64)
    else:
        u_piv_val = wu.gather(1, wu.abs().argmax(dim=1, keepdim=True))
        u_sign = torch.where(u_piv_val >= 0.0, torch.ones_like(u_piv_val), -torch.ones_like(u_piv_val))
        sk = u_sign * (wd.transpose(0, 1) / dn.unsqueeze(1)) * ud_prod_norm.unsqueeze(1)
    signed_dir = sk / torch.sqrt(sk.square().sum(dim=1, keepdim=True).clamp_min(1.0e-30))
    if neuron_energy_by_tier:
        tier_mat = torch.stack(
            [en.detach().to(device=dev, dtype=torch.float64) for en in neuron_energy_by_tier.values()], dim=1
        )
        tier_profile = tier_mat / tier_mat.sum(dim=1, keepdim=True).clamp_min(1.0e-30)
    else:
        tier_profile = torch.ones((d_ff, 1), device=dev, dtype=torch.float64)
    return {"gate_dir": gate_dir, "ud_prod_norm": ud_prod_norm, "signed_dir": signed_dir, "tier_profile": tier_profile}


@torch.no_grad()
def _dominant_direction_power_iter_v80(sub_c: Tensor, *, n_iters: int = 8) -> Tensor:
    """Pure-device dominant right singular direction initialized from max-norm row (avoids symmetric cancellation)."""
    row_n2 = sub_c.square().sum(dim=1)
    v = sub_c.index_select(0, row_n2.argmax().unsqueeze(0)).squeeze(0)
    vn = torch.sqrt(v.square().sum().clamp_min(1.0e-30))
    v = torch.where(vn > 1.0e-12, v / vn, torch.ones_like(v) / (float(v.numel()) ** 0.5))
    for _ in range(n_iters):
        v_new = sub_c.transpose(0, 1) @ (sub_c @ v)
        vn2 = torch.sqrt(v_new.square().sum().clamp_min(1.0e-30))
        v = torch.where(vn2 > 1.0e-12, v_new / vn2, v)
    return v


@torch.no_grad()
def _balanced_recursive_bisection_v80(features: Tensor, n_groups: int) -> Tensor:
    """Deterministic balanced recursive spectral bisection into power-of-2 equal-sized nested groups."""
    m = int(features.shape[0])
    dev = features.device
    if n_groups < 1 or (n_groups & (n_groups - 1)) != 0:
        raise ValueError(f"n_groups must be a positive power of 2, got {n_groups}")
    if m % n_groups != 0:
        raise ValueError(f"Routed neuron count {m} must be divisible by n_groups={n_groups}")
    f64 = features.to(torch.float64)
    groups: list[Tensor] = [torch.arange(m, device=dev, dtype=torch.int64)]
    while len(groups) < n_groups:
        next_groups: list[Tensor] = []
        for g_idx in groups:
            sub = f64.index_select(0, g_idx)
            sub_c = sub - sub.mean(dim=0, keepdim=True)
            v = _dominant_direction_power_iter_v80(sub_c)
            _, loc = torch.sort(sub_c @ v)
            sorted_g = g_idx.index_select(0, loc)
            half = int(sorted_g.numel()) // 2
            next_groups.append(sorted_g[:half])
            next_groups.append(sorted_g[half:])
        groups = next_groups
    return torch.cat(groups, dim=0)


@torch.no_grad()
def build_balanced_expert_partition_v80(
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    *,
    w_shared: int,
    n_experts: int,
    strategy: str = "signed_contribution_similarity",
    signed_sketch: Tensor | None = None,
    neuron_energy_by_tier: Mapping[str, Tensor] | None = None,
    x_cal: Tensor | None = None,
    seed: int = 20260852,
) -> dict[str, Tensor]:
    """Select ``w_shared`` shared neurons and partition remaining neurons into ``n_experts`` balanced experts."""
    if strategy not in PARTITION_STRATEGIES_V80:
        raise ValueError(f"Unsupported partition strategy={strategy!r}; expected one of {PARTITION_STRATEGIES_V80}")
    d_ff, w_sh, n_exp, dev = int(w_gate.shape[0]), int(w_shared), int(n_experts), w_gate.device
    if w_sh < 0 or w_sh >= d_ff or n_exp < 1:
        raise ValueError(f"Invalid partition params: d_ff={d_ff}, w_shared={w_sh}, n_experts={n_exp}")
    rem = d_ff - w_sh
    if rem % n_exp != 0:
        raise ValueError(f"d_ff - w_shared = {rem} must be divisible by n_experts={n_exp}")
    feats = compute_gauge_invariant_neuron_features_v80(
        w_gate, w_up, w_down, signed_sketch=signed_sketch, neuron_energy_by_tier=neuron_energy_by_tier
    )
    if neuron_energy_by_tier:
        shared_score = torch.stack(
            [en.to(device=dev, dtype=torch.float64) for en in neuron_energy_by_tier.values()]
        ).sum(0)
    else:
        shared_score = feats["ud_prod_norm"]
    if w_sh > 0:
        shared_idx, _ = torch.sort(torch.topk(shared_score, k=w_sh, dim=0, largest=True, sorted=False).indices)
        is_sh = torch.zeros((d_ff,), device=dev, dtype=torch.bool).scatter_(0, shared_idx, True)
        ar = torch.arange(d_ff, device=dev, dtype=torch.int64)
        routed_pool = ar.index_select(0, torch.argsort(is_sh.to(torch.int64) * d_ff + ar)[:rem])
    else:
        shared_idx = torch.empty((0,), device=dev, dtype=torch.int64)
        routed_pool = torch.arange(d_ff, device=dev, dtype=torch.int64)

    if strategy == "random":
        if is_fake(w_gate):
            perm = torch.randperm(rem, device=dev)
        else:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed))
            perm = torch.randperm(rem, generator=gen, device=dev)
        ordered = routed_pool.index_select(0, perm)
    else:
        if strategy == "gate_cosine":
            feat_mat = feats["gate_dir"].index_select(0, routed_pool)
        elif strategy == "signed_contribution_similarity":
            feat_mat = feats["signed_dir"].index_select(0, routed_pool)
        elif strategy in ("activation_cooccurrence", "residual_energy_cooccurrence"):
            if x_cal is not None:
                x64 = x_cal.to(device=dev, dtype=torch.float64)
                wg_r = w_gate.detach().to(device=dev, dtype=torch.float64).index_select(0, routed_pool)
                wu_r = w_up.detach().to(device=dev, dtype=torch.float64).index_select(0, routed_pool)
                wd_r = w_down.detach().to(device=dev, dtype=torch.float64).index_select(1, routed_pool)
                dn_r = torch.sqrt(wd_r.square().sum(dim=0).clamp_min(1.0e-30))
                a_r = F.silu(x64 @ wg_r.transpose(0, 1)) * (x64 @ wu_r.transpose(0, 1))
                sig = (a_r.abs() * dn_r.unsqueeze(0)).transpose(0, 1)
                if strategy == "residual_energy_cooccurrence":
                    sig = sig.square()
                feat_mat = sig / torch.sqrt(sig.square().sum(dim=1, keepdim=True).clamp_min(1.0e-30))
            else:
                feat_mat = torch.cat(
                    (
                        feats["tier_profile"].index_select(0, routed_pool),
                        feats["signed_dir"].index_select(0, routed_pool),
                    ),
                    dim=1,
                )
        else:
            raise ValueError(f"Unexpected strategy={strategy!r}")
        if (n_exp & (n_exp - 1)) == 0:
            local_perm = _balanced_recursive_bisection_v80(feat_mat, n_exp)
        else:
            sub_c = feat_mat - feat_mat.mean(dim=0, keepdim=True)
            _, local_perm = torch.sort(sub_c @ _dominant_direction_power_iter_v80(sub_c))
        ordered = routed_pool.index_select(0, local_perm)

    return {"shared_indices": shared_idx, "expert_groups": ordered.reshape(n_exp, rem // n_exp)}


@torch.no_grad()
def coarsen_nested_partition_v80(expert_groups: Tensor, target_n_experts: int) -> Tensor:
    """Merge adjacent fine expert groups into ``target_n_experts`` nested coarse groups."""
    if expert_groups.ndim != 2:
        raise ValueError(f"expert_groups must be 2D [N_fine, w_fine], got {tuple(expert_groups.shape)}")
    n_fine, w_fine = int(expert_groups.shape[0]), int(expert_groups.shape[1])
    t_n = int(target_n_experts)
    if t_n < 1 or n_fine % t_n != 0:
        raise ValueError(f"n_fine={n_fine} must be divisible by target_n_experts={t_n}")
    return expert_groups.reshape(t_n, (n_fine // t_n) * w_fine).contiguous()
