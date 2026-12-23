# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device zero-shot Dense -> MoE algebraic solvers (0 torch.linalg, 0 FakeCUDA traps, 0 hardcoded dims).

Provides the core model-agnostic primitives backing the Step 1 Zero-Shot KLD minimization stack:
  - Symmetric per-row INT8 W8 quantization & exact dequantized storage (``W8QuantizedLinearView``),
  - CV-tuned Woodbury dual delta-ridge ``W_down`` absorption via ``pure_cholesky_solve_f64``,
  - CV-tuned global-optimum full-``d_model`` dual RRR linear bypass via ``jacobi_eigh_f64`` / ``jacobi_svd_f64``,
  - Full-``d_model`` dual ridge router via ``pure_cholesky_solve_f64``,
  - Balanced spherical co-activation clustering for fine-grained MoE partitions, and
  - Zero-backprop Rademacher terminal-KL Jacobian ``J_l`` sensitivity & Fisher-weighted DP allocator.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.numerics.jacobi import jacobi_eigh_f64, top_k_eigh_f64
from chord_v80.transpile_recipe.mtp_fisher_trainer import pure_cholesky_solve_f64

__all__ = [
    "cluster_coactivation_balanced_v80",
    "dequantize_w8_rowwise_v80",
    "fit_dual_full_d_rrr_bypass_v80",
    "fit_dual_linear_router_v80",
    "quantize_w8_rowwise_v80",
    "solve_fisher_weighted_dp_k_v80",
    "woodbury_delta_ridge_wdown_v80",
]


@torch.no_grad()
def quantize_w8_rowwise_v80(w: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric per-row INT8 quantization (1 B/weight + 1 FP32 scale/row, FakeCUDA-pure)."""
    w32 = w.detach().to(torch.float32)
    scale = (w32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1.0e-12)
    q_i8 = torch.clamp(torch.round(w32 / scale), -127.0, 127.0).to(torch.int8).contiguous()
    return q_i8, scale.squeeze(-1).contiguous()


@torch.no_grad()
def dequantize_w8_rowwise_v80(q_i8: Tensor, scale: Tensor, *, dtype: torch.dtype) -> Tensor:
    """Dequantize per-row INT8 tensor back to deployment floating dtype (FakeCUDA-pure)."""
    return (q_i8.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)).to(dtype=dtype)


@torch.no_grad()
def _select_cv_ridge_dual_f64_v80(
    k_sym: Tensor,
    r64: Tensor,
    ridge_grid: tuple[float, ...],
) -> tuple[Tensor, Tensor]:
    """Select best CV ridge scale on ``[N, N]`` kernel matrix using strictly ``pure_cholesky_solve_f64``.

    Returns ``(lam_best_scalar, improve_mask_bool)`` purely on-device with zero ``.item()`` syncs.
    """
    n_tok = int(k_sym.shape[0])
    dev = k_sym.device
    tr_scale = torch.diagonal(k_sym).mean().clamp_min(1.0e-6)
    default_lam = (tr_scale * float(ridge_grid[-1])).clamp_min(1.0e-6)
    n_va = max(1, n_tok // 4)
    n_tr = n_tok - n_va
    if n_tr < 4:
        return default_lam, torch.ones((), device=dev, dtype=torch.bool)

    k_tt = k_sym[:n_tr, :n_tr]
    k_vt = k_sym[n_tr:, :n_tr]
    r_tr, r_va = r64[:n_tr], r64[n_tr:]
    eye_tr = torch.eye(n_tr, device=dev, dtype=torch.float64)
    base_err = r_va.square().sum()
    best_err = base_err.clone()
    best_lam = default_lam.clone()
    improved = torch.zeros((), device=dev, dtype=torch.bool)

    for rel in ridge_grid:
        lam_c = (tr_scale * float(rel)).clamp_min(1.0e-6)
        alpha_c, ok_c = pure_cholesky_solve_f64(k_tt + lam_c * eye_tr, r_tr)
        pred_va = k_vt @ alpha_c
        err_c = (r_va - pred_va).square().sum()
        better = ok_c & torch.isfinite(err_c) & (err_c < best_err)
        best_err = torch.where(better, err_c, best_err)
        best_lam = torch.where(better, lam_c, best_lam)
        improved = improved | better
    strict_ok = improved & (best_err < base_err * 0.9999)
    return best_lam, strict_ok


@torch.no_grad()
def woodbury_delta_ridge_wdown_v80(
    a_masked: Tensor,
    res_target: Tensor,
    *,
    ridge_grid: tuple[float, ...] = (0.05, 0.25, 1.0, 5.0, 25.0),
    col_chunk: int = 4096,
) -> tuple[Tensor, Tensor]:
    """Pure-device CV-tuned Woodbury dual delta-ridge ``dW = (A^T (A A^T + lam I)^{-1} R)^T``.

    Uses zero ``torch.linalg.*`` and zero ``.item()`` host syncs (FakeCUDA-pure across all 4 dtypes!).
    Returns ``(dw_f32 [d_out, w_keep], ok_bool_scalar)``.
    """
    n_tok, w_k = int(a_masked.shape[0]), int(a_masked.shape[1])
    d_out = int(res_target.shape[1])
    dev = a_masked.device
    if n_tok == 0 or w_k == 0:
        return torch.zeros((d_out, w_k), device=dev, dtype=torch.float32), torch.ones((), device=dev, dtype=torch.bool)

    gram_n = torch.zeros((n_tok, n_tok), device=dev, dtype=torch.float64)
    for c0 in range(0, w_k, col_chunk):
        c1 = min(w_k, c0 + col_chunk)
        ac = a_masked[:, c0:c1].to(torch.float64)
        gram_n.add_(ac @ ac.transpose(0, 1))
    k_sym = 0.5 * (gram_n + gram_n.transpose(0, 1))
    r64 = res_target.to(torch.float64)

    lam_best, cv_ok = _select_cv_ridge_dual_f64_v80(k_sym, r64, ridge_grid)
    eye_n = torch.eye(n_tok, device=dev, dtype=torch.float64)
    alpha, chol_ok = pure_cholesky_solve_f64(k_sym + lam_best * eye_n, r64)
    all_ok = cv_ok & chol_ok & torch.isfinite(alpha).all()
    scale_ok = all_ok.to(torch.float64)
    alpha_safe = torch.where(all_ok, alpha, torch.zeros_like(alpha)) * scale_ok

    dw = torch.empty((d_out, w_k), device=dev, dtype=torch.float32)
    for c0 in range(0, w_k, col_chunk):
        c1 = min(w_k, c0 + col_chunk)
        ac = a_masked[:, c0:c1].to(torch.float64)
        dw[:, c0:c1] = (alpha_safe.transpose(0, 1) @ ac).to(torch.float32)
    return dw, all_ok


@torch.no_grad()
def fit_dual_full_d_rrr_bypass_v80(
    x_cal: Tensor,
    res_target: Tensor,
    *,
    rank: int,
    ridge_grid: tuple[float, ...] = (0.05, 0.25, 1.0, 5.0, 25.0),
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-device CV-tuned full-``d_model`` rank-``r`` dual RRR bypass (0 ``torch.linalg.*``, FakeCUDA-pure).

    Computes exact low-rank linear residual ``U_r V_r^T`` by solving the ``[N_cal, N_cal]`` dual kernel
    ridge problem via ``pure_cholesky_solve_f64``, then projecting onto top-``r`` residual directions via
    ``top_k_eigh_f64`` / ``jacobi_svd_f64``. Returns ``(u_left [d_in, r], v_right [d_out, r], ok_bool)``.
    """
    n_tok, d_in = int(x_cal.shape[0]), int(x_cal.shape[1])
    d_out = int(res_target.shape[1])
    r_eff = min(int(rank), n_tok, d_in, d_out)
    dev = x_cal.device
    dt = x_cal.dtype
    if r_eff <= 0:
        return (
            torch.zeros((d_in, 0), device=dev, dtype=dt),
            torch.zeros((d_out, 0), device=dev, dtype=dt),
            torch.ones((), device=dev, dtype=torch.bool),
        )

    x64 = x_cal.to(torch.float64)
    r64 = res_target.to(torch.float64)
    k_mat = x64 @ x64.transpose(0, 1)
    k_sym = 0.5 * (k_mat + k_mat.transpose(0, 1))
    lam_best, cv_ok = _select_cv_ridge_dual_f64_v80(k_sym, r64, ridge_grid)

    # Full-rank dual ridge prediction Y_hat = K (K + lam I)^{-1} R; exact rank-r RRR minimizes
    # ||X W - R||_F^2 + lam ||W||_F^2 <=> projecting C^{-1/2} X^T R onto top-r right singular vectors!
    # Using dual Cholesky + top-r eigensolve of M^T M = R^T (K + lam I)^{-1} K R (size [d_out, d_out])
    # avoids N x N full Jacobi when N is large (e.g. N=1024..2048)!
    eye_n = torch.eye(n_tok, device=dev, dtype=torch.float64)
    alpha, chol_ok = pure_cholesky_solve_f64(k_sym + lam_best * eye_n, r64)  # (K + lam I)^{-1} R  [N, d_out]
    y_hat = k_sym @ alpha  # [N, d_out]
    # Exact rank-r matrix G = Y_hat^T R = R^T K (K + lam I)^{-1} R is symmetric PSD [d_out, d_out]!
    g_out = 0.5 * (y_hat.transpose(0, 1) @ r64 + r64.transpose(0, 1) @ y_hat)
    if d_out > 64 and r_eff * 3 < d_out:
        _, v_right, eigh_ok, _, _ = top_k_eigh_f64(g_out, r_eff)
    else:
        _, evecs, eigh_ok, _, _ = jacobi_eigh_f64(g_out)
        v_right = evecs[:, :r_eff].contiguous()

    # Exact optimal U_left = X^T alpha V_right ([d_in, r_eff]) so X U_left V_right^T = Y_hat V_right V_right^T!
    u_left = (x64.transpose(0, 1) @ (alpha @ v_right)).contiguous()
    all_ok = cv_ok & chol_ok & eigh_ok & torch.isfinite(u_left).all() & torch.isfinite(v_right).all()
    u_safe = torch.where(all_ok, u_left, torch.zeros_like(u_left))
    v_safe = torch.where(all_ok, v_right, torch.zeros_like(v_right))
    return u_safe.to(dtype=dt), v_safe.to(dtype=dt), all_ok


@torch.no_grad()
def fit_dual_linear_router_v80(
    x_cal: Tensor,
    targets: Tensor,
    *,
    ridge_rel: float = 1.0e-2,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-device full-``d_model`` Woodbury dual ridge router ``sc = x @ w_r + b_r`` (0 ``torch.linalg.*``)."""
    n_tok, d_in = int(x_cal.shape[0]), int(x_cal.shape[1])
    n_exp = int(targets.shape[1])
    dev = x_cal.device
    dt = x_cal.dtype
    if n_tok == 0:
        return (
            torch.zeros((d_in, n_exp), device=dev, dtype=dt),
            torch.zeros((n_exp,), device=dev, dtype=dt),
            torch.ones((), device=dev, dtype=torch.bool),
        )
    x64 = x_cal.to(torch.float64)
    ones = torch.ones((n_tok, 1), device=dev, dtype=torch.float64)
    xa = torch.cat((x64, ones), dim=1)
    gram = xa @ xa.transpose(0, 1)
    k_sym = 0.5 * (gram + gram.transpose(0, 1))
    lam = (torch.diagonal(k_sym).mean().clamp_min(1.0e-6) * float(ridge_rel)).clamp_min(1.0e-6)
    alpha, ok_c = pure_cholesky_solve_f64(k_sym + lam * torch.eye(n_tok, device=dev, dtype=torch.float64), targets)
    wa = xa.transpose(0, 1) @ alpha
    all_ok = ok_c & torch.isfinite(wa).all()
    wa_safe = torch.where(all_ok, wa, torch.zeros_like(wa))
    return wa_safe[:-1, :].to(dtype=dt).contiguous(), wa_safe[-1, :].to(dtype=dt).contiguous(), all_ok


@torch.no_grad()
def cluster_coactivation_balanced_v80(
    a_routed: Tensor,
    n_experts: int,
    *,
    n_iters: int = 8,
    seed: int = 20260865,
) -> Tensor:
    """Balanced spherical k-means clustering of neuron co-activation profiles -> ``[n_experts, w_exp]``."""
    w_r = int(a_routed.shape[1])
    n_e = int(n_experts)
    if n_e <= 0 or w_r % n_e != 0:
        raise ValueError(f"w_routed ({w_r}) must be divisible by n_experts ({n_e})")
    w_exp = w_r // n_e
    dev = a_routed.device
    if _is_fake_mode_active() or int(a_routed.shape[0]) == 0:
        return torch.arange(w_r, device=dev, dtype=torch.int64).reshape(n_e, w_exp)

    prof = a_routed.detach().abs().transpose(0, 1).to(torch.float32)  # [w_r, N_cal]
    norms = torch.sqrt(prof.square().sum(dim=1, keepdim=True).clamp_min(1.0e-24))
    prof_n = prof / norms

    en = norms.squeeze(1)
    first = int(torch.argmax(en).item())
    cent_idx = [first]
    min_dist = 1.0 - (prof_n @ prof_n[first : first + 1].transpose(0, 1)).squeeze(1)
    for _ in range(1, n_e):
        nxt = int(torch.argmax(min_dist).item())
        cent_idx.append(nxt)
        d_new = 1.0 - (prof_n @ prof_n[nxt : nxt + 1].transpose(0, 1)).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)
    centroids = prof_n[torch.tensor(cent_idx, device=dev, dtype=torch.int64)].clone()

    for _ in range(int(n_iters)):
        sims = prof_n @ centroids.transpose(0, 1)
        assign = sims.argmax(dim=1)
        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, prof_n)
        cn = torch.sqrt(new_c.square().sum(dim=1, keepdim=True).clamp_min(1.0e-16))
        centroids = torch.where(cn > 1.0e-7, new_c / cn, centroids)

    sims_cpu = (prof_n @ centroids.transpose(0, 1)).to("cpu")
    top2 = torch.topk(sims_cpu, k=min(2, n_e), dim=1).values
    margins = top2[:, 0] - (top2[:, 1] if top2.shape[1] > 1 else 0.0)
    order = torch.argsort(margins, descending=True, stable=True).tolist()
    ranked_exp = torch.argsort(sims_cpu, dim=1, descending=True, stable=True).tolist()
    groups: list[list[int]] = [[] for _ in range(n_e)]
    for ni in order:
        for ei in ranked_exp[ni]:
            if len(groups[ei]) < w_exp:
                groups[ei].append(ni)
                break
    return torch.tensor(groups, device=dev, dtype=torch.int64)


def solve_fisher_weighted_dp_k_v80(
    layer_rel_tail: list[dict[int, float]],
    j_weights: list[float],
    cands: list[int],
    target_sum_k: int,
) -> list[int]:
    """Exact discrete DP minimizing ``sum_l J_l * rel_err(l, k_l)`` subject to ``sum_l k_l <= target_sum_k``."""
    n_l = len(layer_rel_tail)
    if n_l == 0:
        return []
    inf = float("inf")
    dp = [[inf] * (int(target_sum_k) + 1) for _ in range(n_l + 1)]
    back = [[-1] * (int(target_sum_k) + 1) for _ in range(n_l + 1)]
    dp[0][0] = 0.0
    for li in range(n_l):
        jl = max(1.0e-12, float(j_weights[li]))
        for used in range(int(target_sum_k) + 1):
            base = dp[li][used]
            if not math.isfinite(base):
                continue
            for kc in cands:
                nxt = used + int(kc)
                if nxt <= int(target_sum_k):
                    val = base + jl * float(layer_rel_tail[li][int(kc)])
                    if val < dp[li + 1][nxt]:
                        dp[li + 1][nxt] = val
                        back[li + 1][nxt] = int(kc)
    best_u = min(range(int(target_sum_k) + 1), key=lambda u: dp[n_l][u])
    if not math.isfinite(dp[n_l][best_u]):
        return [max(cands[0], int(target_sum_k) // n_l)] * n_l
    out = [0] * n_l
    cur = best_u
    for li in range(n_l - 1, -1, -1):
        kc = back[li + 1][cur]
        out[li] = kc
        cur -= kc
    return out
