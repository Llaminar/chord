# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Separate donor/recipient Fisher-norm tangent observatory, chord barrier, dose calibration & sign agreement."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.stage1b.tiled_token_kd import _tile_bounds, _tile_logits_f64


@torch.no_grad()
def compute_output_fisher_norm_v80(
    h_ref: Tensor,
    delta_h: Tensor,
    lm_weight: Tensor,
    *,
    lm_bias: Tensor | None = None,
    row_mask: Tensor | None = None,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
) -> Tensor:
    """Exact zero-[N,V] output Fisher norm ``sqrt(E_i[Var_{p0}(W delta_h_i)])`` in FP64 (Astra §5.2)."""
    if h_ref.ndim != 2 or delta_h.shape != h_ref.shape:
        raise ValueError(f"Expected matching 2D h_ref and delta_h, got {tuple(h_ref.shape)} vs {tuple(delta_h.shape)}")
    n_rows, v_size = int(h_ref.shape[0]), int(lm_weight.shape[0])
    dev = h_ref.device
    r_ch, v_ch = _tile_bounds(n_rows, v_size, row_tile_size, vocab_tile_size)
    m64 = (
        torch.ones((n_rows,), dtype=torch.float64, device=dev)
        if row_mask is None
        else row_mask.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    )
    row_var = torch.zeros((n_rows,), dtype=torch.float64, device=dev)

    for r0 in range(0, n_rows, r_ch):
        r1 = min(n_rows, r0 + r_ch)
        hr = h_ref[r0:r1]
        dr = delta_h[r0:r1]
        # Pass 1: stable log-partition under pristine h_ref
        mz = torch.full((r1 - r0,), float("-inf"), dtype=torch.float64, device=dev)
        ez = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        for v0 in range(0, v_size, v_ch):
            v1 = min(v_size, v0 + v_ch)
            z0 = _tile_logits_f64(hr, lm_weight[v0:v1], None if lm_bias is None else lm_bias[v0:v1])
            nm = torch.maximum(mz, z0.amax(dim=-1))
            ez = ez * torch.exp(mz - nm) + torch.exp(z0 - nm.unsqueeze(-1)).sum(dim=-1)
            mz = nm
        lse0 = (mz + torch.log(ez.clamp_min(1e-300))).unsqueeze(-1)

        # Pass 2: exact p0-mean of delta_z (eliminates constant-shift cancellation!)
        mean_dz = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        for v0 in range(0, v_size, v_ch):
            v1 = min(v_size, v0 + v_ch)
            w_v = lm_weight[v0:v1]
            z0 = _tile_logits_f64(hr, w_v, None if lm_bias is None else lm_bias[v0:v1])
            dz = torch.matmul(dr.to(dtype=torch.float64), w_v.to(dtype=torch.float64).transpose(0, 1))
            mean_dz = mean_dz + (torch.exp(z0 - lse0) * dz).sum(dim=-1)

        # Pass 3: exact centered Fisher variance sum_v p0_v (dz_v - mean_dz)^2
        var_acc = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
        mdz_u = mean_dz.unsqueeze(-1)
        for v0 in range(0, v_size, v_ch):
            v1 = min(v_size, v0 + v_ch)
            w_v = lm_weight[v0:v1]
            z0 = _tile_logits_f64(hr, w_v, None if lm_bias is None else lm_bias[v0:v1])
            dz = torch.matmul(dr.to(dtype=torch.float64), w_v.to(dtype=torch.float64).transpose(0, 1))
            var_acc = var_acc + (torch.exp(z0 - lse0) * ((dz - mdz_u) ** 2)).sum(dim=-1)
        row_var[r0:r1] = var_acc.clamp_min(0.0)

    m_sum = m64.sum()
    denom = torch.where(m_sum > 0.0, m_sum, torch.ones_like(m_sum))
    mean_var = torch.where(m_sum > 0.0, (row_var * m64).sum() / denom, torch.zeros_like(m_sum))
    return torch.sqrt(mean_var.clamp_min(0.0))


@torch.no_grad()
def measure_fisher_tangent_and_barrier_v80(
    eval_hidden_and_loss_fn: Callable[[], tuple[Tensor, Tensor]],
    adapters: Sequence[Any],
    lm_weight: Tensor,
    *,
    lm_bias: Tensor | None = None,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    h_step: float = 0.02,
    row_mask: Tensor | None = None,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
    max_deriv_disagree: float = 0.05,
    precision_floor: float = 1e-6,
    return_tensors: bool = False,
) -> dict[str, Any]:
    """Measure chord barrier & symmetric step-halving Fisher-norm tangent error (ZERO mid-loop ``.item()``!)."""
    if not adapters:
        raise ValueError("adapters must be non-empty")
    if float(h_step) <= 0.0:
        raise ValueError(f"h_step must be > 0, got {h_step}")
    orig_alphas = [float(getattr(ad, "alpha", 1.0)) for ad in adapters]
    try:
        def _eval_at(a_val: float) -> tuple[Tensor, Tensor]:
            for ad, orig in zip(adapters, orig_alphas, strict=True):
                ad.alpha = float(a_val) * orig
            h_cur, loss_cur = eval_hidden_and_loss_fn()
            h_flat = h_cur.detach().reshape(-1, int(h_cur.shape[-1])).to(torch.float64)
            return h_flat, loss_cur.detach().to(device=h_flat.device, dtype=torch.float64)

        h0, l0 = _eval_at(0.0)
        h1, l1 = _eval_at(1.0)
        dev = h0.device
        # Symmetric step-halving derivative check in FP64 (Astra §5.2)
        h_p1, _ = _eval_at(float(h_step))
        h_m1, _ = _eval_at(-float(h_step))
        d_h1 = (h_p1 - h_m1) / (2.0 * float(h_step))

        half = 0.5 * float(h_step)
        h_p2, _ = _eval_at(half)
        h_m2, _ = _eval_at(-half)
        d_h2 = (h_p2 - h_m2) / (2.0 * half)

        norm_d = compute_output_fisher_norm_v80(
            h0, d_h2, lm_weight, lm_bias=lm_bias, row_mask=row_mask,
            row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
        )
        norm_diff = compute_output_fisher_norm_v80(
            h0, d_h1 - d_h2, lm_weight, lm_bias=lm_bias, row_mask=row_mask,
            row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
        )
        deriv_rel_disagree = norm_diff / (norm_d + 1e-12)
        deriv_converged = deriv_rel_disagree <= float(max_deriv_disagree)

        pt_tensors: list[dict[str, Any]] = []
        max_barrier = torch.zeros((), dtype=torch.float64, device=dev)
        max_tan_err = torch.zeros((), dtype=torch.float64, device=dev)
        max_disp = torch.zeros((), dtype=torch.float64, device=dev)
        for a_val in sorted(set(float(a) for a in alphas)):
            if a_val == 0.0:
                ha, la = h0, l0
            elif a_val == 1.0:
                ha, la = h1, l1
            else:
                ha, la = _eval_at(a_val)
            chord = (1.0 - a_val) * l0 + a_val * l1
            bar = (la - chord).clamp_min(0.0)
            max_barrier = torch.maximum(max_barrier, bar)
            disp_vec = ha - h0
            disp_norm = compute_output_fisher_norm_v80(
                h0, disp_vec, lm_weight, lm_bias=lm_bias, row_mask=row_mask,
                row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
            )
            max_disp = torch.maximum(max_disp, disp_norm)
            if a_val == 0.0:
                e_tan = torch.zeros((), dtype=torch.float64, device=dev)
            else:
                rem_norm = compute_output_fisher_norm_v80(
                    h0, disp_vec - a_val * d_h2, lm_weight, lm_bias=lm_bias, row_mask=row_mask,
                    row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
                )
                e_tan = rem_norm / (disp_norm + 1e-12)
                max_tan_err = torch.maximum(max_tan_err, e_tan)
            pt_tensors.append(
                {
                    "alpha": float(a_val),
                    "loss": la,
                    "barrier_at_alpha": bar,
                    "fisher_disp_norm": disp_norm,
                    "e_tangent_fisher": e_tan,
                }
            )

        unresolved = (norm_d < float(precision_floor)) | (max_disp < float(precision_floor))
        conv_ok = deriv_converged & (~unresolved)
        if return_tensors:
            return {
                "loss_at_0": l0,
                "loss_at_1": l1,
                "interpolation_barrier": max_barrier,
                "max_tangent_error_fisher": max_tan_err,
                "fisher_deriv_norm": norm_d,
                "deriv_rel_disagreement": deriv_rel_disagree,
                "deriv_converged": conv_ok,
                "unresolved": unresolved,
                "h_step_used": float(h_step),
                "points": pt_tensors,
            }
        # Single boundary serialization after all device ops finish
        return {
            "loss_at_0": float(l0.item()),
            "loss_at_1": float(l1.item()),
            "interpolation_barrier": float(max_barrier.item()),
            "max_tangent_error_fisher": float(max_tan_err.item()),
            "fisher_deriv_norm": float(norm_d.item()),
            "deriv_rel_disagreement": float(deriv_rel_disagree.item()),
            "deriv_converged": bool(conv_ok.item()),
            "unresolved": bool(unresolved.item()),
            "h_step_used": float(h_step),
            "points": [
                {
                    "alpha": float(p["alpha"]),
                    "loss": float(p["loss"].item()),
                    "barrier_at_alpha": float(p["barrier_at_alpha"].item()),
                    "fisher_disp_norm": float(p["fisher_disp_norm"].item()),
                    "e_tangent_fisher": float(p["e_tangent_fisher"].item()),
                }
                for p in pt_tensors
            ],
        }
    finally:
        for ad, orig in zip(adapters, orig_alphas, strict=True):
            ad.alpha = orig


@torch.no_grad()
def measure_signed_logprob_agreement_v80(
    s_donor: Tensor,
    s_recip: Tensor,
    *,
    weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """Weighted cosine, sign agreement & regression slope between donor ``s_D`` and recipient ``s_R`` (Astra §10)."""
    sd64 = s_donor.reshape(-1).to(torch.float64)
    sr64 = s_recip.reshape(-1).to(device=sd64.device, dtype=torch.float64)
    if sd64.shape != sr64.shape or sd64.numel() == 0:
        raise ValueError(f"Expected matching non-empty 1D tensors, got {tuple(sd64.shape)} vs {tuple(sr64.shape)}")
    w64 = (
        torch.ones_like(sd64)
        if weights is None
        else weights.reshape(-1).to(device=sd64.device, dtype=torch.float64).clamp_min(0.0)
    )
    w_sum = w64.sum()
    denom_w = torch.where(w_sum > 0.0, w_sum, torch.ones_like(w_sum))
    dot = (w64 * sd64 * sr64).sum()
    nd_sq = (w64 * sd64 * sd64).sum()
    nr_sq = (w64 * sr64 * sr64).sum()
    denom_c = torch.sqrt((nd_sq * nr_sq).clamp_min(0.0))
    safe_c = torch.where(denom_c > 0.0, denom_c, torch.ones_like(denom_c))
    cos_sim = torch.where(denom_c > 0.0, (dot / safe_c).clamp(-1.0, 1.0), torch.zeros_like(dot))
    safe_nd = torch.where(nd_sq > 0.0, nd_sq, torch.ones_like(nd_sq))
    slope = torch.where(nd_sq > 0.0, dot / safe_nd, torch.zeros_like(dot))
    nz_sign = (sd64.abs() > 1e-12) & (sr64.abs() > 1e-12) & (w64 > 0.0)
    w_nz = torch.where(nz_sign, w64, torch.zeros_like(w64))
    w_nz_sum = w_nz.sum()
    safe_nz = torch.where(w_nz_sum > 0.0, w_nz_sum, torch.ones_like(w_nz_sum))
    same_sign = ((sd64 * sr64) > 0.0).to(torch.float64)
    sign_agree = torch.where(w_nz_sum > 0.0, (w_nz * same_sign).sum() / safe_nz, torch.zeros_like(w_nz_sum))
    return {
        "weighted_cosine": cos_sim,
        "sign_agreement": sign_agree,
        "regression_slope": slope,
        "weight_sum": w_sum,
        "mean_donor_delta": torch.where(w_sum > 0.0, (w64 * sd64).sum() / denom_w, torch.zeros_like(w_sum)),
        "mean_recip_delta": torch.where(w_sum > 0.0, (w64 * sr64).sum() / denom_w, torch.zeros_like(w_sum)),
    }


@torch.no_grad()
def calibrate_relative_branch_rms_dose_v80(
    y_base: Tensor,
    delta_y: Tensor,
    *,
    target_dose: float,
    row_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute relative branch-output RMS ``d = RMS(delta_y) / RMS(y_base)`` and linear scale to ``target_dose``."""
    if y_base.shape != delta_y.shape or y_base.ndim < 2:
        raise ValueError(f"Expected matching >=2D tensors, got {tuple(y_base.shape)} vs {tuple(delta_y.shape)}")
    if not math.isfinite(float(target_dose)) or float(target_dose) <= 0.0:
        raise ValueError(f"target_dose must be finite > 0, got {target_dose}")
    yb = y_base.reshape(-1, int(y_base.shape[-1])).to(torch.float64)
    dy = delta_y.reshape(-1, int(delta_y.shape[-1])).to(device=yb.device, dtype=torch.float64)
    m64 = (
        torch.ones((int(yb.shape[0]),), dtype=torch.float64, device=yb.device)
        if row_mask is None
        else row_mask.reshape(-1).to(device=yb.device, dtype=torch.float64).clamp_min(0.0)
    )
    denom = m64.sum() * float(yb.shape[-1])
    safe_d = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    m_col = m64.unsqueeze(-1)
    ms_base = torch.where(denom > 0.0, ((yb * yb) * m_col).sum() / safe_d, torch.zeros_like(denom))
    ms_delta = torch.where(denom > 0.0, ((dy * dy) * m_col).sum() / safe_d, torch.zeros_like(denom))
    rms_base = torch.sqrt(ms_base.clamp_min(0.0))
    rms_delta = torch.sqrt(ms_delta.clamp_min(0.0))
    safe_b = torch.where(rms_base > 0.0, rms_base, torch.ones_like(rms_base))
    cur_dose = torch.where(rms_base > 0.0, rms_delta / safe_b, torch.zeros_like(rms_delta))
    safe_c = torch.where(cur_dose > 0.0, cur_dose, torch.ones_like(cur_dose))
    scale = torch.where(cur_dose > 0.0, float(target_dose) / safe_c, torch.zeros_like(cur_dose))
    return {
        "rms_base": rms_base,
        "rms_delta": rms_delta,
        "current_dose": cur_dose,
        "scale_to_target": scale,
    }
