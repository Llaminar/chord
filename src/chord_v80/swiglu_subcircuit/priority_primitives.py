# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""FP64 SwiGLU compression primitives (re-exporting packed modules & exact byte ledgers).

Implements all 8 Astra 6.3 (`xhigh`) Layer-27 matched-size compression primitives purely on-device
in FP64 (zero ``torch.linalg``, zero ``[d_ff, d_ff]`` Grams, zero full-matrix masking).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.numerics.cholesky_woodbury import spd_cholesky_solve_f64
from chord_v80.numerics.jacobi import jacobi_eigh_f64, jacobi_svd_f64
from chord_v80.swiglu_subcircuit.packed_modules import (
    QWEN25_7B_BF16_CHECKPOINT_BYTES,
    QWEN25_7B_D_FF,
    QWEN25_7B_D_MODEL,
    QWEN25_7B_LAYER27_DENSE_BYTES,
    QWEN25_7B_LAYER27_MATCHED_BYTES,
    QWEN25_7B_N_LAYERS,
    QWEN25_7B_SWIGLU_BYTES,
    QWEN25_7B_WHOLE_MODEL_BUDGETS,
    PackedLowRankAllSwiGLUV80,
    PackedLowRankDownSwiGLUV80,
    PackedWidthSwiGLUV80,
    build_packed_width_swiglu_v80,
    compute_exact_whole_model_width_plan_v80,
    compute_matched_width_and_down_rank_v80,
)
from chord_v80.swiglu_subcircuit.spectral_diagnostics import extract_bool_v80

__all__ = [
    "QWEN25_7B_BF16_CHECKPOINT_BYTES",
    "QWEN25_7B_D_FF",
    "QWEN25_7B_D_MODEL",
    "QWEN25_7B_LAYER27_DENSE_BYTES",
    "QWEN25_7B_LAYER27_MATCHED_BYTES",
    "QWEN25_7B_N_LAYERS",
    "QWEN25_7B_SWIGLU_BYTES",
    "QWEN25_7B_WHOLE_MODEL_BUDGETS",
    "PackedLowRankAllSwiGLUV80",
    "PackedLowRankDownSwiGLUV80",
    "PackedWidthSwiGLUV80",
    "build_packed_width_swiglu_v80",
    "compute_exact_whole_model_width_plan_v80",
    "compute_matched_width_and_down_rank_v80",
    "fit_dual_ridge_down_compensation_v80",
    "primitive_onesided_asvd_v80",
    "primitive_ordinary_svd_v80",
    "primitive_output_gram_fisher_svd_v80",
    "primitive_protected_span_low_rank_v80",
    "select_width_channels_v80",
]


@torch.no_grad()
def _spd_sqrt_and_inv_sqrt_f64(
    mat: Tensor, *, floor_rel: float = 1.0e-8
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pure-device FP64 SPD square root, inverse square root, solver ok, condition number & clamp flag."""
    m64 = mat.to(torch.float64)
    m_sym = 0.5 * (m64 + m64.transpose(0, 1))
    evals, evecs, ok, _, _ = jacobi_eigh_f64(m_sym)
    e_max = evals[:1].clamp_min(1.0e-30)
    floor_v = e_max * float(floor_rel)
    clamped = (evals < floor_v).any()
    cond_est = e_max.squeeze(0) / evals[-1].clamp_min(1.0e-30)
    e_clamped = evals.clamp_min(floor_v)
    b_sqrt = (evecs * torch.sqrt(e_clamped).unsqueeze(0)) @ evecs.transpose(0, 1)
    b_isqrt = (evecs * torch.rsqrt(e_clamped).unsqueeze(0)) @ evecs.transpose(0, 1)
    return (
        0.5 * (b_sqrt + b_sqrt.transpose(0, 1)),
        0.5 * (b_isqrt + b_isqrt.transpose(0, 1)),
        ok,
        cond_est,
        clamped,
    )


@torch.no_grad()
def _pivoted_mgs2_rank_qr_f64(mat: Tensor, *, tol_rel: float = 1.0e-10) -> tuple[Tensor, Tensor]:
    """Direct pivoted two-pass Modified Gram-Schmidt on ``[d, n]`` (NO Gram squaring!).

    Returns ``(q_all [d, k_max], active_mask [k_max])`` purely on-device with zero host syncs.
    """
    d_out, n_cols = int(mat.shape[0]), int(mat.shape[1])
    k_max = min(d_out, n_cols)
    dev = mat.device
    if k_max == 0:
        return torch.empty((d_out, 0), device=dev, dtype=torch.float64), torch.empty((0,), device=dev, dtype=torch.bool)
    res = mat.to(torch.float64).clone()
    init_max = torch.sqrt(res.square().sum(dim=0).clamp_min(0.0)).amax().clamp_min(1.0e-30)
    tol = init_max * float(tol_rel)
    q_list: list[Tensor] = []
    act_list: list[Tensor] = []
    for _ in range(k_max):
        col_norms = torch.sqrt(res.square().sum(dim=0).clamp_min(0.0))
        piv = col_norms.argmax().unsqueeze(0)
        v = res.index_select(1, piv).squeeze(1)
        for _ in range(2):
            for prev in q_list:
                v = v - (prev * v).sum() * prev
        nrm = torch.sqrt(v.square().sum().clamp_min(0.0))
        is_act = nrm > tol
        q_v = torch.where(is_act, v / nrm.clamp_min(1.0e-30), torch.zeros_like(v))
        for _ in range(2):
            res = res - q_v.unsqueeze(1) @ (q_v.unsqueeze(0) @ res)
        q_list.append(q_v)
        act_list.append(is_act)
    return torch.stack(q_list, dim=1), torch.stack(act_list, dim=0)


@torch.no_grad()
def _householder_complement_basis_f64(q_p: Tensor) -> Tensor:
    """Build exact orthonormal basis ``Q_perp`` (``[d, d - k]``) for ``span(Q_P)^perp`` in O(k) GPU ops."""
    d_out, k_cols = int(q_p.shape[0]), int(q_p.shape[1])
    dev = q_p.device
    if k_cols == 0:
        return torch.eye(d_out, device=dev, dtype=torch.float64)
    if k_cols >= d_out:
        return torch.empty((d_out, 0), device=dev, dtype=torch.float64)
    a_work = q_p.to(torch.float64).clone()
    hh_list: list[tuple[Tensor, Tensor]] = []
    for j in range(k_cols):
        x = a_work[j:, j]
        nrm = torch.sqrt(x.square().sum().clamp_min(0.0))
        sign = torch.where(x[:1] >= 0.0, torch.ones_like(x[:1]), -torch.ones_like(x[:1]))
        e0 = torch.zeros_like(x)
        e0[:1].fill_(1.0)
        v = x + (sign * nrm) * e0
        v_sq = v.square().sum()
        beta = torch.where(v_sq > 1.0e-30, 2.0 / v_sq.clamp_min(1.0e-30), torch.zeros_like(v_sq))
        sub_a = a_work[j:, j:]
        a_work[j:, j:] = sub_a - beta * (v.unsqueeze(1) @ (v.unsqueeze(0) @ sub_a))
        hh_list.append((v, beta))
    q_perp = torch.eye(d_out, device=dev, dtype=torch.float64)[:, k_cols:].contiguous()
    for j in range(k_cols - 1, -1, -1):
        v, beta = hh_list[j]
        sub_q = q_perp[j:, :]
        q_perp[j:, :] = sub_q - beta * (v.unsqueeze(1) @ (v.unsqueeze(0) @ sub_q))
    return q_perp


@torch.no_grad()
def primitive_ordinary_svd_v80(w_mat: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Primitive 1: Ordinary Frobenius-optimal rank-``r`` SVD ``W_hat = U_fac @ V_fac`` (fail-closed)."""
    r = int(rank)
    u, s, v, ok = jacobi_svd_f64(w_mat.to(torch.float64), rank=r)
    if not extract_bool_v80(ok):
        raise RuntimeError("primitive_ordinary_svd_v80: jacobi_svd_f64 failed to converge (fail-closed)")
    return u * s.unsqueeze(0), v.transpose(0, 1)


@torch.no_grad()
def primitive_onesided_asvd_v80(w_mat: Tensor, m_out: Tensor, rank: int) -> tuple[Tensor, Tensor, Tensor]:
    """Primitive 2: One-sided activation-optimal rank-``r`` via ``[d, d]`` output Gram ``M = W C_X W^T``."""
    w64 = w_mat.to(torch.float64)
    m_t = m_out.to(device=w64.device, dtype=torch.float64)
    m64 = 0.5 * (m_t + m_t.transpose(0, 1))
    d_out = int(w64.shape[0])
    r = int(rank)
    if r < 1 or r > d_out:
        raise ValueError(f"rank must satisfy 1 <= r <= {d_out}, got {r}")
    evals, evecs, ok, _, _ = jacobi_eigh_f64(m64)
    if not extract_bool_v80(ok):
        raise RuntimeError("primitive_onesided_asvd_v80: jacobi_eigh_f64 failed to converge (fail-closed)")
    u_r = evecs[:, :r]
    v_fac = u_r.transpose(0, 1) @ w64
    tail = evals[r:].clamp_min(0.0).sum()
    return u_r, v_fac, tail


@torch.no_grad()
def primitive_output_gram_fisher_svd_v80(
    w_mat: Tensor,
    m_out: Tensor,
    b_metric: Tensor,
    rank: int,
    *,
    metric_floor_rel: float = 1.0e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Primitive 3: Output-Gram Fisher SVD ``W_hat = B^{-1/2} U_r U_r^T B^{1/2} W`` (zero ``[d_ff, d_ff]``!)."""
    w64 = w_mat.to(torch.float64)
    dev = w64.device
    m64 = m_out.to(device=dev, dtype=torch.float64)
    d_out = int(w64.shape[0])
    r = int(rank)
    if r < 1 or r > d_out:
        raise ValueError(f"rank must satisfy 1 <= r <= {d_out}, got {r}")
    b_sqrt, b_isqrt, ok_b, _, _ = _spd_sqrt_and_inv_sqrt_f64(b_metric.to(device=dev), floor_rel=metric_floor_rel)
    if not extract_bool_v80(ok_b):
        raise RuntimeError("primitive_output_gram_fisher_svd_v80: B-metric eigensolve failed (fail-closed)")
    wh_m = b_sqrt @ m64 @ b_sqrt
    evals, evecs, ok_m, _, _ = jacobi_eigh_f64(0.5 * (wh_m + wh_m.transpose(0, 1)))
    if not extract_bool_v80(ok_m):
        raise RuntimeError("primitive_output_gram_fisher_svd_v80: whitened Gram eigensolve failed (fail-closed)")
    u_r = evecs[:, :r]
    u_fac = b_isqrt @ u_r
    v_fac = u_r.transpose(0, 1) @ (b_sqrt @ w64)
    tail = evals[r:].clamp_min(0.0).sum()
    return u_fac, v_fac, tail


@torch.no_grad()
def primitive_protected_span_low_rank_v80(
    w_mat: Tensor,
    m_out: Tensor,
    b_metric: Tensor,
    y_protected: Tensor,
    rank: int,
    *,
    metric_floor_rel: float = 1.0e-6,
    span_tol_rel: float = 1.0e-10,
) -> dict[str, Any]:
    """Primitive 4: Astra's Protected-Span Low-Rank ``W_hat = B^{-1/2}(P + V V^T)B^{1/2}W``.

    Uses direct pivoted MGS2 QR on ``B^{1/2} Y_P`` (no Gram squaring!) and Householder orthogonal
    complement ``Q_perp`` so ``Q_P^T V = 0`` and full requested ``rank`` hold even when ``M = 0``.
    Pure-device FakeCUDA safe (raises ``ValueError`` on infeasible ``rank < k`` under real tensors).
    """
    w64 = w_mat.to(torch.float64)
    dev = w64.device
    d_out = int(w64.shape[0])
    r = int(rank)
    if r < 1 or r > d_out:
        raise ValueError(f"rank must satisfy 1 <= r <= {d_out}, got {r}")
    if y_protected.ndim != 2 or int(y_protected.shape[0]) != d_out:
        raise ValueError(f"y_protected must be 2D [d={d_out}, n_prot], got {tuple(y_protected.shape)}")
    b_sqrt, b_isqrt, ok_b, cond_b, clamped_b = _spd_sqrt_and_inv_sqrt_f64(
        b_metric.to(device=dev), floor_rel=metric_floor_rel
    )
    if not extract_bool_v80(ok_b):
        raise RuntimeError("primitive_protected_span_low_rank_v80: B-metric eigensolve failed (fail-closed)")
    yp64 = y_protected.to(device=dev, dtype=torch.float64)
    by_p = b_sqrt @ yp64
    m64 = m_out.to(device=dev, dtype=torch.float64)
    wh_m = 0.5 * (b_sqrt @ m64 @ b_sqrt + (b_sqrt @ m64 @ b_sqrt).transpose(0, 1))

    q_all, act_mask = _pivoted_mgs2_rank_qr_f64(by_p, tol_rel=span_tol_rel)
    k_prot_t = act_mask.to(torch.int64).sum()
    feasible_t = k_prot_t <= r
    if is_fake(by_p):
        k_prot = min(r, int(q_all.shape[1]))
    else:
        k_prot = int(k_prot_t.reshape((1,)).detach().to(device="cpu").tolist()[0])
        if r < k_prot:
            raise ValueError(f"Infeasible protected-span constraint: rank={r} < protected_rank={k_prot}")

    q_p = q_all[:, :k_prot]
    r_comp = r - k_prot
    ok_c = torch.ones((), device=dev, dtype=torch.bool)
    if r_comp > 0:
        q_perp = _householder_complement_basis_f64(q_p)
        c_red = q_perp.transpose(0, 1) @ wh_m @ q_perp
        evals_c, evecs_c, ok_c, _, _ = jacobi_eigh_f64(0.5 * (c_red + c_red.transpose(0, 1)))
        if not extract_bool_v80(ok_c):
            raise RuntimeError("primitive_protected_span_low_rank_v80: complement eigensolve failed (fail-closed)")
        v_u = q_perp @ evecs_c[:, :r_comp]
        basis_r = torch.cat((q_p, v_u), dim=1) if k_prot > 0 else v_u
        tail = evals_c[r_comp:].clamp_min(0.0).sum()
    else:
        basis_r = q_p
        tail = (torch.diagonal(wh_m).sum() - torch.diagonal(q_p.transpose(0, 1) @ wh_m @ q_p).sum()).clamp_min(0.0)

    u_fac = b_isqrt @ basis_r
    v_fac = basis_r.transpose(0, 1) @ (b_sqrt @ w64)
    prot_proj_y = b_isqrt @ (basis_r @ (basis_r.transpose(0, 1) @ by_p))
    prot_res = torch.sqrt((prot_proj_y - yp64).square().sum().clamp_min(0.0))
    eye_d = torch.eye(d_out, device=dev, dtype=torch.float64)
    p_orig = eye_d - u_fac @ (basis_r.transpose(0, 1) @ b_sqrt)
    orig_err = ((b_metric.to(device=dev, dtype=torch.float64) @ p_orig @ m64) * p_orig).sum().clamp_min(0.0)
    return {
        "u_fac": u_fac,
        "v_fac": v_fac,
        "protected_rank": k_prot,
        "protected_rank_tensor": k_prot_t,
        "complement_rank": r_comp,
        "feasible": feasible_t,
        "tail_energy": tail,
        "protected_residual": prot_res,
        "original_metric_obj": orig_err,
        "metric_cond": cond_b,
        "metric_clamped": clamped_b,
        "solver_ok": ok_b & ok_c,
    }


@torch.no_grad()
def select_width_channels_v80(
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    keep_width: int,
    *,
    mode: str,
    neuron_energy_by_tier: Mapping[str, Tensor] | None = None,
    tier_weights: Mapping[str, float] | None = None,
) -> tuple[Tensor, Tensor]:
    """Select ``keep_width`` SwiGLU channels (`magnitude_width`, `unweighted_activation_width`, `priority_width`)."""
    d_ff = int(w_gate.shape[0])
    k_w = int(keep_width)
    if k_w < 1 or k_w > d_ff:
        raise ValueError(f"keep_width must satisfy 1 <= k <= {d_ff}, got {k_w}")
    dev = w_gate.device
    if mode == "magnitude_width":
        gn = torch.sqrt(w_gate.to(torch.float64).square().sum(dim=1).clamp_min(0.0))
        un = torch.sqrt(w_up.to(torch.float64).square().sum(dim=1).clamp_min(0.0))
        dn = torch.sqrt(w_down.to(torch.float64).square().sum(dim=0).clamp_min(0.0))
        scores = gn * un * dn
    elif mode == "unweighted_activation_width":
        if not neuron_energy_by_tier:
            raise ValueError("unweighted_activation_width requires neuron_energy_by_tier")
        scores = torch.zeros((d_ff,), device=dev, dtype=torch.float64)
        for en in neuron_energy_by_tier.values():
            scores = scores + en.to(device=dev, dtype=torch.float64)
        scores = scores / float(len(neuron_energy_by_tier))
    elif mode == "priority_width":
        if not neuron_energy_by_tier or not tier_weights:
            raise ValueError("priority_width requires both neuron_energy_by_tier and tier_weights")
        scores = torch.zeros((d_ff,), device=dev, dtype=torch.float64)
        for t_name, en in neuron_energy_by_tier.items():
            w_t = float(tier_weights.get(t_name, 0.0))
            if w_t < 0.0:
                raise ValueError(
                    f"Tier preservation weights must be >= 0 (never reward destruction!); got {t_name}={w_t}"
                )
            scores = scores + w_t * en.to(device=dev, dtype=torch.float64)
    else:
        raise ValueError(f"Unsupported width selection mode={mode!r}")

    _, top_idx = torch.topk(scores, k=k_w, dim=0, largest=True, sorted=False)
    kept_sorted, _ = torch.sort(top_idx)
    return kept_sorted, scores


@torch.no_grad()
def fit_dual_ridge_down_compensation_v80(
    a_kept: Tensor,
    residual_r: Tensor,
    *,
    ridge_mu: float = 1.0e-3,
    sample_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Primitive 8: Closed-form Dual Ridge ``Delta D^T = A^T (A A^T + mu I)^{-1} R`` (``N << m``)."""
    if a_kept.ndim != 2 or residual_r.ndim != 2 or int(a_kept.shape[0]) != int(residual_r.shape[0]):
        raise ValueError("a_kept [N, m] and residual_r [N, d] must be 2D with matching N")
    if ridge_mu <= 0.0:
        raise ValueError(f"ridge_mu must be > 0, got {ridge_mu}")
    a64 = a_kept.to(torch.float64)
    r64 = residual_r.to(device=a64.device, dtype=torch.float64)
    n_tok = int(a64.shape[0])
    dev = a64.device
    if sample_weights is not None:
        sw = torch.sqrt(sample_weights.to(device=dev, dtype=torch.float64).clamp_min(0.0)).unsqueeze(1)
        a64 = a64 * sw
        r64 = r64 * sw
    gram_n = a64 @ a64.transpose(0, 1)
    gram_reg = 0.5 * (gram_n + gram_n.transpose(0, 1)) + float(ridge_mu) * torch.eye(
        n_tok, device=dev, dtype=torch.float64
    )
    dual_sol, ok = spd_cholesky_solve_f64(gram_reg, r64)
    delta_dt = a64.transpose(0, 1) @ dual_sol
    return delta_dt.transpose(0, 1), ok
