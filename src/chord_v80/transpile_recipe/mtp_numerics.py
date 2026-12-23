# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device FP64 MTP numerics: Lean tailFactor, streamed active support, pure Cholesky, & centered KL."""

from __future__ import annotations

import torch
from torch import Tensor

from chord_v80.hub.citations import lean_theorem

__all__ = [
    "compute_active_fisher_factor_v80",
    "kl_ridge_curvature_v80",
    "kl_ridge_obj_and_grad_v80",
    "pure_cholesky_solve_f64",
    "select_active_vocab_support_v80",
    "solve_mtp_fisher_ridge_v80",
    "stream_active_vocab_support_v80",
    "tail_factor_v80",
]


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.activeFisherSharp")
@torch.no_grad()
def tail_factor_v80(eta: Tensor) -> Tensor:
    """Exact Module #51 ``tailFactor(η) = (1 - η) b² + η (1 - b)²`` with ``b = min(η, 1/2)`` (L362–364)."""
    e = eta.to(torch.float64).clamp(0.0, 1.0)
    half = torch.full_like(e, 0.5)
    b = torch.minimum(e, half)
    return (1.0 - e) * (b * b) + e * ((1.0 - b) * (1.0 - b))


@torch.no_grad()
def pure_cholesky_solve_f64(
    mat: Tensor,
    rhs: Tensor,
    *,
    min_pivot: float = 1e-7,
    rel_tol: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Pure-device FP64 SPD Cholesky solver with ZERO ``torch.linalg.*`` ops and ZERO host syncs."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"mat must be square 2D [n, n], got {tuple(mat.shape)}")
    if rhs.ndim != 2 or rhs.shape[0] != mat.shape[0]:
        raise ValueError(f"rhs must be 2D [{mat.shape[0]}, k], got {tuple(rhs.shape)}")

    m64 = mat.to(torch.float64)
    b64 = rhs.to(torch.float64)
    n, k = int(m64.shape[0]), int(b64.shape[1])
    dev = m64.device
    if n == 0:
        return torch.zeros_like(b64), torch.ones((), dtype=torch.bool, device=dev)

    in_fin = torch.isfinite(m64).all() & torch.isfinite(b64).all()
    m_clean = torch.where(in_fin, m64, torch.zeros_like(m64))
    b_clean = torch.where(in_fin, b64, torch.zeros_like(b64))
    one_s = torch.ones((), dtype=torch.float64, device=dev)

    # Direct Jacobi diagonal equilibration D = diag(A)^{-1/2} (avoids global safe_bs/safe_ms underflow on 1e200/1e-100!)
    m_sym = 0.5 * (m_clean + m_clean.transpose(0, 1))
    m_scale = m_clean.abs().amax()
    m_nz = m_scale > 0.0
    safe_ms = torch.where(m_nz, m_scale, one_s)
    asym_err = ((m_clean - m_clean.transpose(0, 1)) / safe_ms).abs().amax()
    diag_raw = torch.diagonal(m_sym)
    diag_pos = (diag_raw > 0.0).all()
    safe_diag = torch.where(diag_raw > 0.0, diag_raw, one_s)
    inv_sqrt_d = torch.rsqrt(safe_diag)
    m_eq = m_sym * inv_sqrt_d.unsqueeze(1) * inv_sqrt_d.unsqueeze(0)
    m_eq = 0.5 * (m_eq + m_eq.transpose(0, 1))
    b_eq_raw = inv_sqrt_d.unsqueeze(1) * b_clean
    b_eq_scale = b_eq_raw.abs().amax(dim=0)
    b_eq_nz = b_eq_scale > 0.0
    safe_beq = torch.where(b_eq_nz, b_eq_scale, one_s)
    b_eq = torch.where(b_eq_nz.unsqueeze(0), b_eq_raw / safe_beq.unsqueeze(0), torch.zeros_like(b_eq_raw))
    sym_ok = in_fin & m_nz & (asym_err <= 1e-8) & diag_pos & torch.isfinite(m_eq).all() & torch.isfinite(b_eq).all()

    eye = torch.eye(n, dtype=torch.float64, device=dev)
    a_work = torch.where(sym_ok, m_eq, eye)
    l_mat = torch.zeros((n, n), dtype=torch.float64, device=dev)
    piv_ok = sym_ok
    min_piv_sq = float(min_pivot) * float(min_pivot)

    for i in range(n):
        row_prev = l_mat[i, :i]
        diag_val = a_work[i, i] - (row_prev * row_prev).sum() if i > 0 else a_work[i, i]
        ok_i = diag_val > min_piv_sq
        piv_ok = piv_ok & ok_i
        l_ii = torch.sqrt(torch.where(ok_i, diag_val, one_s))
        l_mat[i : i + 1, i : i + 1].copy_(l_ii.view(1, 1))
        if i + 1 < n:
            col_prev = (
                l_mat[i + 1 :, :i] @ row_prev
                if i > 0
                else torch.zeros((n - i - 1,), dtype=torch.float64, device=dev)
            )
            col_val = (a_work[i + 1 :, i] - col_prev) / l_ii
            l_mat[i + 1 :, i].copy_(col_val)

    # Forward substitution L y = b_eq
    y_mat = torch.zeros((n, k), dtype=torch.float64, device=dev)
    for i in range(n):
        rhs_i = b_eq[i] - (l_mat[i, :i] @ y_mat[:i]) if i > 0 else b_eq[i]
        y_mat[i : i + 1].copy_((rhs_i / l_mat[i, i]).unsqueeze(0))

    # Backward substitution L^T z_unit = y_mat, then reconstruct x = D * (safe_beq * z_unit)
    z_unit = torch.zeros((n, k), dtype=torch.float64, device=dev)
    for i in range(n - 1, -1, -1):
        rhs_i = y_mat[i] - (l_mat[i + 1 :, i] @ z_unit[i + 1 :]) if i + 1 < n else y_mat[i]
        z_unit[i : i + 1].copy_((rhs_i / l_mat[i, i]).unsqueeze(0))
    x_raw = inv_sqrt_d.unsqueeze(1) * (z_unit * safe_beq.unsqueeze(0))
    x = torch.where(b_eq_nz.unsqueeze(0), x_raw, torch.zeros_like(b64))

    # Certify EVERY RHS column independently (guarantees per-column ||A x_j - b_j||_2 <= rel_tol * ||b_j||_2
    # and therefore also aggregate Frobenius accuracy), with FTZ-aware Higham/Skeel cancellation + underflow bounds!
    res_eq = m_eq @ z_unit - b_eq
    res_eq_norm = torch.sqrt((res_eq * res_eq).sum(dim=0))
    b_eq_norm = torch.sqrt((b_eq * b_eq).sum(dim=0))
    eq_ok = (
        torch.isfinite(res_eq_norm)
        & torch.isfinite(b_eq_norm)
        & torch.where(b_eq_nz, res_eq_norm <= float(rel_tol) * b_eq_norm, res_eq_norm == 0.0)
    ).all()
    b_scale = b_clean.abs().amax(dim=0)
    b_nz = b_scale > 0.0
    safe_bs = torch.where(b_nz, b_scale, one_s)
    ax_orig = m_clean @ x
    abs_ax_orig = m_clean.abs() @ x.abs()
    orig_res_s = (ax_orig - b_clean) / safe_bs.unsqueeze(0)
    orig_b_s = b_clean / safe_bs.unsqueeze(0)
    # Detect denormal-flushing (FTZ/DAZ) purely on device: under FTZ/DAZ, 0.5*2^-1022 flushes to 0 and subnormal
    # inputs become indistinguishable from zero -> fail closed when gradual-underflow semantics are unavailable!
    min_norm_s = torch.full((), 2.0**-1022, dtype=torch.float64, device=dev)
    ftz_active = (min_norm_s * 0.5) == 0.0
    eta_s = torch.full((), 2.0**-1074, dtype=torch.float64, device=dev)
    # Evaluate (n * eta_s) / safe_bs BEFORE division & floor at eta_s so componentwise enclosure holds universally!
    uf_col = torch.where(
        b_nz,
        torch.maximum((float(n) * eta_s) / safe_bs, eta_s),
        torch.zeros((), dtype=torch.float64, device=dev),
    )
    cancel_bound_s = (
        float(n + 1) * (2.0**-52) * (abs_ax_orig / safe_bs.unsqueeze(0) + orig_b_s.abs()) + uf_col.unsqueeze(0)
    )
    cert_res_s = orig_res_s.abs() + cancel_bound_s
    cert_res_norm = torch.sqrt((cert_res_s * cert_res_s).sum(dim=0))
    orig_b_norm = torch.sqrt((orig_b_s * orig_b_s).sum(dim=0))
    orig_ok = (
        torch.isfinite(ax_orig).all()
        & torch.isfinite(abs_ax_orig).all()
        & (
            torch.isfinite(cert_res_norm)
            & torch.isfinite(orig_b_norm)
            & torch.where(b_nz, cert_res_norm <= float(rel_tol) * orig_b_norm, cert_res_norm == 0.0)
        ).all()
    )
    ok = piv_ok & (~ftz_active) & torch.isfinite(x).all() & eq_ok & orig_ok
    return torch.where(ok, x, torch.zeros_like(b64)), ok


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.activeFactorEnergy")
@torch.no_grad()
def select_active_vocab_support_v80(
    logits: Tensor,
    active_m: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Centered top-``m`` active vocab support selection (immune to ``+1e18`` shift; no ``[V, V]`` matrix)."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [N, V], got {tuple(logits.shape)}")
    v_size = int(logits.shape[1])
    m = min(int(active_m), v_size)
    if m < 1:
        raise ValueError(f"active_m must be >= 1, got {active_m}")
    z64 = logits.to(torch.float64)
    z_shift = z64 - z64.amax(dim=-1, keepdim=True)
    lse_shift = torch.logsumexp(z_shift, dim=-1, keepdim=True)
    top_vals, top_idx = torch.topk(z_shift, k=m, dim=-1, largest=True, sorted=True)
    p_act = torch.exp(top_vals - lse_shift)
    active_mass = p_act.sum(dim=-1).clamp(0.0, 1.0)
    eta = (1.0 - active_mass).clamp(0.0, 1.0)
    return top_idx, p_act, eta, tail_factor_v80(eta)


@torch.no_grad()
def stream_active_vocab_support_v80(
    h_chunk: Tensor,
    w64: Tensor,
    b_lm64: Tensor | None,
    active_m: int,
    *,
    vocab_chunk_size: int = 4096,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Streamed top-``m`` active vocab selection over vocab chunks (ZERO ``[N, V]`` full-vocab allocation!).

    Returns ``(top_idx [N, m], p_act [N, m], eta [N], tail_factor [N], top_z_raw [N, m])``.
    """
    n_rows = int(h_chunk.shape[0])
    v_size = int(w64.shape[0])
    m = min(int(active_m), v_size)
    v_blk = max(m, int(vocab_chunk_size))
    dev = h_chunk.device

    run_max = torch.full((n_rows, 1), float("-inf"), device=dev, dtype=torch.float64)
    run_sum = torch.zeros((n_rows, 1), device=dev, dtype=torch.float64)
    best_vals: Tensor | None = None
    best_idx: Tensor | None = None

    for v0 in range(0, v_size, v_blk):
        v1 = min(v_size, v0 + v_blk)
        z_blk = h_chunk @ w64[v0:v1].transpose(0, 1)
        if b_lm64 is not None:
            z_blk = z_blk + b_lm64[v0:v1]
        blk_max = z_blk.amax(dim=-1, keepdim=True)
        new_max = torch.maximum(run_max, blk_max)
        old_scale = torch.where(torch.isfinite(run_max), torch.exp(run_max - new_max), torch.zeros_like(run_max))
        run_sum = run_sum * old_scale + torch.exp(z_blk - new_max).sum(dim=-1, keepdim=True)
        run_max = new_max

        k_blk = min(m, v1 - v0)
        tv_blk, ti_blk = torch.topk(z_blk, k=k_blk, dim=-1, largest=True, sorted=True)
        ti_blk = ti_blk + v0
        if best_vals is None or best_idx is None:
            best_vals = tv_blk
            best_idx = ti_blk
        else:
            cat_vals = torch.cat((best_vals, tv_blk), dim=-1)
            cat_idx = torch.cat((best_idx, ti_blk), dim=-1)
            k_keep = min(m, int(cat_vals.shape[1]))
            best_vals, pos = torch.topk(cat_vals, k=k_keep, dim=-1, largest=True, sorted=True)
            best_idx = cat_idx.gather(1, pos)

    if best_vals is None or best_idx is None:
        raise ValueError("Vocabulary must be non-empty")
    # Center top logits against run_max before subtracting log(run_sum) so +1e18 shifts remain exact!
    log_sum = torch.log(run_sum.clamp_min(1e-300))
    p_act = torch.exp((best_vals - run_max) - log_sum)
    active_mass = p_act.sum(dim=-1).clamp(0.0, 1.0)
    eta = (1.0 - active_mass).clamp(0.0, 1.0)
    return best_idx, p_act, eta, tail_factor_v80(eta), best_vals


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.activeFisherRank")
@torch.no_grad()
def compute_active_fisher_factor_v80(p_act: Tensor, w_act: Tensor) -> Tensor:
    """Construct Module #51 ``activeFactor`` ``B_S(i, j) = sqrt(p_{e_i}) * (W_{e_i, j} - mu_{S, j})``."""
    if p_act.ndim != 2 or w_act.ndim != 3 or p_act.shape != w_act.shape[:2]:
        raise ValueError(f"Shape mismatch: p_act={tuple(p_act.shape)}, w_act={tuple(w_act.shape)}")
    p64 = p_act.to(torch.float64).clamp_min(0.0)
    w64 = w_act.to(torch.float64)
    mass = p64.sum(dim=1, keepdim=True).clamp_min(1e-300)
    mu_s = (p64.unsqueeze(-1) * w64).sum(dim=1, keepdim=True) / mass.unsqueeze(-1)
    return torch.sqrt(p64).unsqueeze(-1) * (w64 - mu_s)


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.stationaryOptimal")
@torch.no_grad()
def kl_ridge_obj_and_grad_v80(
    b_mat: Tensor,
    u_basis: Tensor,
    h_base: Tensor,
    feat: Tensor,
    p_target_act: Tensor,
    w_act: Tensor,
    b_act: Tensor | None,
    *,
    ridge_lambda: float,
    compute_hessian: bool = True,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Centered active-support ``klRidgeObj``, analytical gradient, and Fisher Hessian (zero backprop!)."""
    b64 = b_mat.to(torch.float64)
    u64 = u_basis.to(torch.float64)
    h64 = h_base.to(torch.float64)
    x64 = feat.to(torch.float64)
    p64 = p_target_act.to(torch.float64)
    w64 = w_act.to(torch.float64)
    n_rows = int(h64.shape[0])
    r_dim, n_dim = int(b64.shape[0]), int(b64.shape[1])

    mass = p64.sum(dim=1, keepdim=True).clamp_min(1e-300)
    p_cond = p64 / mass
    log_p = torch.log(p_cond.clamp_min(1e-300))

    delta_h = (x64 @ b64.transpose(0, 1)) @ u64.transpose(0, 1)
    h_pred = h64 + delta_h
    z_pred = torch.einsum("cd,cmd->cm", h_pred, w64)
    if b_act is not None:
        z_pred = z_pred + b_act.to(torch.float64)
    # Centered log_softmax eliminates catastrophic cancellation at huge common logit shifts (+1e18)!
    z_centered = z_pred - z_pred.amax(dim=1, keepdim=True)
    log_q = z_centered - torch.logsumexp(z_centered, dim=1, keepdim=True)
    q_cond = torch.exp(log_q)

    kl_rows = torch.where(p_cond > 0.0, p_cond * (log_p - log_q), torch.zeros_like(p_cond)).sum(dim=1)
    inv_n = 1.0 / float(max(1, n_rows))
    obj = kl_rows.sum() * inv_n + 0.5 * float(ridge_lambda) * (b64 * b64).sum()

    diff = q_cond - p_cond
    wu = torch.einsum("cmd,dr->cmr", w64, u64)
    g_r = torch.einsum("cm,cmr->cr", diff, wu)
    grad = torch.einsum("cr,cn->rn", g_r, x64) * inv_n + float(ridge_lambda) * b64

    if not compute_hessian:
        return obj, grad, None

    mu_wu = (q_cond.unsqueeze(-1) * wu).sum(dim=1, keepdim=True)
    centered_wu = torch.sqrt(q_cond.clamp_min(0.0)).unsqueeze(-1) * (wu - mu_wu)
    m_rr = torch.einsum("cmr,cms->crs", centered_wu, centered_wu)
    h_4d = torch.einsum("crs,ci,cj->risj", m_rr, x64, x64) * inv_n
    p_dim = r_dim * n_dim
    hess = h_4d.reshape(p_dim, p_dim) + float(ridge_lambda) * torch.eye(p_dim, device=b64.device, dtype=torch.float64)
    return obj, grad, hess


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.dampedDecrease")
@torch.no_grad()
def kl_ridge_curvature_v80(
    dir_mat: Tensor,
    u_basis: Tensor,
    feat: Tensor,
    w_act: Tensor,
) -> Tensor:
    """Exact Module #51 ``dampedDecrease`` logit-oscillation curvature ``(1/4N) sum_i osc(A_i dir)^2``."""
    d64 = dir_mat.to(torch.float64)
    u64 = u_basis.to(torch.float64)
    x64 = feat.to(torch.float64)
    w64 = w_act.to(torch.float64)
    step_r = x64 @ d64.transpose(0, 1)  # [c, r]
    step_h = step_r @ u64.transpose(0, 1)  # [c, d]
    dz = torch.einsum("cd,cmd->cm", step_h, w64)
    osc = dz.amax(dim=1) - dz.amin(dim=1)
    return 0.25 * (osc * osc).mean()


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.mtpCompressedFit")
@torch.no_grad()
def solve_mtp_fisher_ridge_v80(
    u64: Tensor,
    h_base: Tensor,
    h_tgt: Tensor,
    feat: Tensor,
    idx_all: Tensor,
    p_all: Tensor,
    w64: Tensor,
    *,
    ridge_lambda: float,
    micro_batch_size: int = 32,
) -> tuple[Tensor, Tensor]:
    """Exact Module #51 ``mtpCompressedFit`` / ``mtpMultiFit`` target-weighted quadratic Fisher ridge solver.

    Minimizes ``(1/N) sum_i activeEnergy(p_i, W_{S_i} U B x_i - y_i, S_i) + mu * ||B||_F^2``
    with ``y_i = W_{S_i} (h_tgt_i - h_base_i)`` in closed form via ``pure_cholesky_solve_f64`` (zero backprop!).
    """
    n_k = int(h_base.shape[0])
    d_model, rank_r = int(u64.shape[0]), int(u64.shape[1])
    feat_n = int(feat.shape[1])
    m_act = int(idx_all.shape[1])
    p_dim = rank_r * feat_n
    dev = u64.device
    inv_n = 1.0 / float(max(1, n_k))

    h_mat = torch.zeros((p_dim, p_dim), device=dev, dtype=torch.float64)
    rhs = torch.zeros((rank_r, feat_n), device=dev, dtype=torch.float64)
    for c0 in range(0, n_k, micro_batch_size):
        c1 = min(n_k, c0 + micro_batch_size)
        idx_c = idx_all[c0:c1]
        p_c = p_all[c0:c1]
        x_c = feat[c0:c1]
        w_act_c = w64.index_select(0, idx_c.reshape(-1)).reshape(c1 - c0, m_act, d_model)
        b_fac = compute_active_fisher_factor_v80(p_c, w_act_c)
        q_c = torch.einsum("cmd,dr->cmr", b_fac, u64)
        dh_c = h_tgt[c0:c1] - h_base[c0:c1]
        y_c = torch.einsum("cmd,cd->cm", w_act_c, dh_c)
        mass_c = p_c.sum(dim=1, keepdim=True).clamp_min(1e-300)
        mu_y = (p_c * y_c).sum(dim=1, keepdim=True) / mass_c
        r_c = torch.sqrt(p_c.clamp_min(0.0)) * (y_c - mu_y)

        m_rr = torch.einsum("cmr,cms->crs", q_c, q_c)
        h_4d = torch.einsum("crs,ci,cj->risj", m_rr, x_c, x_c) * inv_n
        h_mat = h_mat + h_4d.reshape(p_dim, p_dim)
        q_r = torch.einsum("cmr,cm->cr", q_c, r_c)
        rhs = rhs + torch.einsum("cr,cn->rn", q_r, x_c) * inv_n

    eye_p = torch.eye(p_dim, device=dev, dtype=torch.float64)
    h_mat = 0.5 * (h_mat + h_mat.transpose(0, 1)) + float(ridge_lambda) * eye_p
    sol, ok = pure_cholesky_solve_f64(h_mat, rhs.reshape(p_dim, 1))
    return sol.reshape(rank_r, feat_n), ok
