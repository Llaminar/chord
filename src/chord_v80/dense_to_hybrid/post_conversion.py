# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Post-conversion pure-GPU solvers: suffix-Fisher FFN, protected ridge, rollback gate, Newton-CG."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.kl_interactions import streamed_terminal_kl_from_hidden_v80
from chord_v80.dense_to_hybrid.solvers import (
    _pure_spd_cg_solve_device_f64,
    _pure_spd_cholesky_solve_device_f64,
)
from chord_v80.dense_to_hybrid.validators import (
    _DEFAULT_ETA_GRID,
    _DEFAULT_MU_GRID,
    _no_autocast_ctx,
    _validate_float_strict,
    _validate_int_strict,
)


def scale_preserving_suffix_ffn_scores_v80(
    local_ffn_energy: Tensor,
    suffix_jacobian_sq: Tensor,
    *,
    protected_answer_energy: Tensor | None = None,
    answer_weight: float = 0.0,
) -> Tensor:
    """Scale-preserving suffix-Fisher FFN removal distortion score (§1.14, ``F4`` fix, ``#666`` pure)."""
    if local_ffn_energy.ndim != 2 or suffix_jacobian_sq.ndim != 1:
        raise ValueError("Expected local_ffn_energy [L, K] and suffix_jacobian_sq [L]")
    if int(local_ffn_energy.size(0)) != int(suffix_jacobian_sq.size(0)):
        raise ValueError("Layer count mismatch between local_ffn_energy and suffix_jacobian_sq")
    aw = _validate_float_strict(answer_weight, "answer_weight", min_val=0.0)
    with _no_autocast_ctx(local_ffn_energy.device):
        e_loc = local_ffn_energy.to(dtype=torch.float64).clamp_min(0.0)
        c2 = suffix_jacobian_sq.to(device=local_ffn_energy.device, dtype=torch.float64).clamp_min(0.0).unsqueeze(1)
        score = c2 * e_loc
        if protected_answer_energy is not None and aw > 0.0:
            if tuple(protected_answer_energy.shape) != tuple(local_ffn_energy.shape):
                raise ValueError("protected_answer_energy shape mismatch")
            score = score + aw * c2 * protected_answer_energy.to(
                device=local_ffn_energy.device, dtype=torch.float64
            ).clamp_min(0.0)
        return score


def sequential_eta_adaptive_protected_ridge_v80(
    x_act: Tensor,
    w_orig: Tensor,
    e_local_err: Tensor,
    d_incoming_drift: Tensor,
    *,
    eta_grid: Sequence[float] = _DEFAULT_ETA_GRID,
    mu_grid: Sequence[float] = _DEFAULT_MU_GRID,
    protected_b: Tensor | None = None,
    protected_nu: float = 1e-6,
    protected_leak_tol: float = 1e-6,
    use_dual: bool | None = None,
    x_val: Tensor | None = None,
    e_val: Tensor | None = None,
    d_val: Tensor | None = None,
    protected_x_val: Tensor | None = None,
    protected_e_val: Tensor | None = None,
    protected_d_val: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pure-GPU sequential ``eta``-adaptive drift-absorbing ridge with scale-invariant protected projection.

    Supports both primal and Woodbury dual solves (ZERO ``linalg_*``), 2-pass MGS orthonormal protected
    nullspace projection (``B08``), held-out validation selection (``B15``), and actual deployment-dtype
    replay before acceptance (``B09``).
    """
    if x_act.ndim != 2 or w_orig.ndim != 2 or e_local_err.ndim != 2 or d_incoming_drift.ndim != 2:
        raise ValueError("Expected 2D matrices for ridge solve")
    n_tok, a_dim = int(x_act.size(0)), int(x_act.size(1))
    d_out = int(w_orig.size(0))
    if (
        int(w_orig.size(1)) != a_dim
        or tuple(e_local_err.shape) != (n_tok, d_out)
        or tuple(d_incoming_drift.shape) != (n_tok, d_out)
    ):
        raise ValueError("Incompatible shapes for sequential_eta_adaptive_protected_ridge_v80")
    if (x_val is None) != (e_val is None) or (x_val is None) != (d_val is None):
        raise ValueError("x_val, e_val, d_val must either all be provided or all be None")
    if (protected_x_val is None) != (protected_e_val is None) or (protected_x_val is None) != (
        protected_d_val is None
    ):
        raise ValueError("protected_x_val, protected_e_val, protected_d_val must either all be provided or all be None")
    dev = x_act.device
    orig_dt = w_orig.dtype
    etas = tuple(_validate_float_strict(e, "eta") for e in eta_grid)
    mus = tuple(_validate_float_strict(m, "mu", min_val=1e-12) for m in mu_grid)
    _validate_float_strict(protected_nu, "protected_nu", min_val=0.0)
    prot_leak_tol = _validate_float_strict(protected_leak_tol, "protected_leak_tol", min_val=0.0)
    if not etas or not mus:
        raise ValueError("eta_grid and mu_grid must be nonempty")

    dual_mode = (a_dim > n_tok) if use_dual is None else bool(use_dual)

    with _no_autocast_ctx(dev):
        x_w = x_act.to(dtype=torch.float64)
        w_w = w_orig.to(dtype=torch.float64)
        e_w = e_local_err.to(dtype=torch.float64)
        d_w = d_incoming_drift.to(dtype=torch.float64)

        if x_val is not None and e_val is not None and d_val is not None:
            xv_w = x_val.to(device=dev, dtype=torch.float64)
            ev_w = e_val.to(device=dev, dtype=torch.float64)
            dv_w = d_val.to(device=dev, dtype=torch.float64)
            if (
                xv_w.ndim != 2
                or int(xv_w.size(1)) != a_dim
                or tuple(ev_w.shape) != (int(xv_w.size(0)), d_out)
                or tuple(dv_w.shape) != (int(xv_w.size(0)), d_out)
            ):
                raise ValueError("Incompatible held-out validation shapes")
        else:
            xv_w, ev_w, dv_w = x_w, e_w, d_w

        has_prot_val = protected_x_val is not None and protected_e_val is not None and protected_d_val is not None
        if has_prot_val:
            px_w = protected_x_val.to(device=dev, dtype=torch.float64)  # type: ignore[union-attr]
            pe_w = protected_e_val.to(device=dev, dtype=torch.float64)  # type: ignore[union-attr]
            pd_w = protected_d_val.to(device=dev, dtype=torch.float64)  # type: ignore[union-attr]
            if (
                px_w.ndim != 2
                or int(px_w.size(1)) != a_dim
                or tuple(pe_w.shape) != (int(px_w.size(0)), d_out)
                or tuple(pd_w.shape) != (int(px_w.size(0)), d_out)
            ):
                raise ValueError("Incompatible protected validation shapes")
            prot_val_tgt = pe_w + pd_w
            prot_val_before = (prot_val_tgt * prot_val_tgt).sum()
        else:
            px_w = x_w
            prot_val_tgt = e_w
            prot_val_before = torch.zeros((), device=dev, dtype=torch.float64)

        proj_p: Tensor | None = None
        q_prot_mat: Tensor | None = None
        proj_ok = torch.ones((), device=dev, dtype=torch.bool)
        if protected_b is not None and int(protected_b.size(0)) > 0:
            if protected_b.ndim != 2 or int(protected_b.size(1)) != d_out:
                raise ValueError(f"protected_b must have shape [K, {d_out}], got {tuple(protected_b.shape)}")
            b_m = protected_b.to(device=dev, dtype=torch.float64)
            b_fin = torch.isfinite(b_m).all()
            b_safe = torch.where(torch.isfinite(b_m), b_m, torch.zeros_like(b_m))
            k_p = int(b_safe.size(0))
            eye_d = torch.eye(d_out, device=dev, dtype=torch.float64)
            q_rows: list[Tensor] = []
            for ri in range(k_p):
                v_row = b_safe[ri]
                r_scale = v_row.abs().amax()
                v_sc = torch.where(r_scale > 0.0, v_row / r_scale.clamp_min(1e-300), torch.zeros_like(v_row))
                r_norm0 = torch.sqrt((v_sc * v_sc).sum())
                v_unit = torch.where(r_norm0 > 0.0, v_sc / r_norm0.clamp_min(1e-300), torch.zeros_like(v_sc))
                for _ in range(2):
                    for q_prev in q_rows:
                        v_unit = v_unit - (v_unit * q_prev).sum() * q_prev
                nv = torch.sqrt((v_unit * v_unit).sum())
                q_cur = torch.where(nv > 1e-12, v_unit / nv.clamp_min(1e-300), torch.zeros_like(v_unit))
                q_rows.append(q_cur)
            q_prot_mat = torch.stack(q_rows, dim=0)
            proj_p = eye_d - q_prot_mat.t() @ q_prot_mat
            proj_ok = b_fin & torch.isfinite(proj_p).all()

        inputs_ok = (
            torch.isfinite(x_w).all()
            & torch.isfinite(w_w).all()
            & torch.isfinite(e_w).all()
            & torch.isfinite(d_w).all()
        )
        if dual_mode:
            gram = x_w @ x_w.t()
            eye_g = torch.eye(n_tok, device=dev, dtype=torch.float64)
        else:
            gram = x_w.t() @ x_w
            eye_g = torch.eye(a_dim, device=dev, dtype=torch.float64)
            xte = x_w.t() @ e_w
            xtd = x_w.t() @ d_w

        val_tgt = ev_w + dv_w
        before_sq = (val_tgt * val_tgt).sum()
        best_loss = before_sq
        w_best_deploy = w_orig.detach().clone()
        best_eta = torch.zeros((), device=dev, dtype=torch.float64)
        best_mu = torch.full((), mus[0], device=dev, dtype=torch.float64)

        # Solve ALL mu_grid systems simultaneously in ONE batched blocked Cholesky call (`#1288`, ZERO lift_fresh!).
        rhs_ed = torch.cat((e_w, d_w), dim=1) if dual_mode else torch.cat((xte, xtd), dim=1)
        a_batch = torch.stack([gram + mu_val * eye_g for mu_val in mus], dim=0)
        rhs_batch = rhs_ed.unsqueeze(0).expand(len(mus), -1, -1).contiguous()
        sol_batch, ok_batch = _pure_spd_cholesky_solve_device_f64(a_batch, rhs_batch)

        for mu_idx, mu_val in enumerate(mus):
            sol_ed = sol_batch[mu_idx]
            ok_s = ok_batch[mu_idx]
            if dual_mode:
                dw_e_t = x_w.t() @ sol_ed[:, :d_out]
                dw_d_t = x_w.t() @ sol_ed[:, d_out:]
            else:
                dw_e_t = sol_ed[:, :d_out]
                dw_d_t = sol_ed[:, d_out:]

            for eta_val in etas:
                dw_cand = (dw_e_t + eta_val * dw_d_t).t()
                if proj_p is not None:
                    dw_cand = proj_p @ dw_cand
                w_cand_deploy = (w_w + dw_cand).to(dtype=orig_dt)
                dw_deploy_f64 = w_cand_deploy.to(dtype=torch.float64) - w_w
                if q_prot_mat is not None:
                    leak_deploy = (q_prot_mat @ dw_deploy_f64).abs().amax()
                    b_leak_ok = torch.isfinite(leak_deploy) & (leak_deploy <= prot_leak_tol)
                else:
                    b_leak_ok = torch.ones((), device=dev, dtype=torch.bool)
                res_val = val_tgt - xv_w @ dw_deploy_f64.t()
                cand_loss = (res_val * res_val).sum()
                if has_prot_val:
                    res_p = prot_val_tgt - px_w @ dw_deploy_f64.t()
                    p_loss = (res_p * res_p).sum()
                    p_ok = torch.isfinite(p_loss) & (p_loss <= prot_val_before)
                else:
                    p_ok = torch.ones((), device=dev, dtype=torch.bool)
                better = (
                    inputs_ok
                    & ok_s
                    & proj_ok
                    & b_leak_ok
                    & p_ok
                    & torch.isfinite(cand_loss)
                    & (cand_loss < best_loss)
                )
                best_loss = torch.where(better, cand_loss, best_loss)
                w_best_deploy = torch.where(better, w_cand_deploy, w_best_deploy)
                best_eta = torch.where(better, torch.full((), eta_val, device=dev, dtype=torch.float64), best_eta)
                best_mu = torch.where(better, torch.full((), mu_val, device=dev, dtype=torch.float64), best_mu)

        return w_best_deploy, best_eta, best_mu, before_sq, best_loss


def coupled_protected_rollback_gate_v80(
    kl_old: float,
    kl_new: float,
    protected_old: float,
    protected_new: float,
    *,
    protected_tol: float = 0.0,
) -> tuple[bool, float, float]:
    """Strict coupled rollback gate (``FT36``/``FT65``): accept iff ``kl_new < kl_old`` & protected non-regressing."""
    ko = _validate_float_strict(kl_old, "kl_old")
    kn = _validate_float_strict(kl_new, "kl_new")
    po = _validate_float_strict(protected_old, "protected_old")
    pn = _validate_float_strict(protected_new, "protected_new")
    pt = _validate_float_strict(protected_tol, "protected_tol", min_val=0.0)
    accept = (kn < ko) and (pn <= po + pt)
    return (accept, kn if accept else ko, pn if accept else po)


def streamed_terminal_rmsnorm_newton_cg_v80(
    teacher_hidden_normed: Tensor,
    student_hidden_pre: Tensor,
    gamma_init: Tensor,
    teacher_head_w: Tensor,
    student_head_w: Tensor | None = None,
    *,
    rmsnorm_eps: float = 1e-6,
    mu: float = 1e-2,
    newton_steps: int = 3,
    cg_iters: int = 16,
    vocab_chunk_size: int = 8192,
    protected_token_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-GPU streamed terminal RMSNorm Newton-CG optimizer (§2.11, ZERO ``[N, V]`` alloc, ZERO ``linalg_*``)."""
    n_tok = int(student_hidden_pre.size(0))
    dev = student_hidden_pre.device
    orig_dt = gamma_init.dtype
    s_head = teacher_head_w if student_head_w is None else student_head_w
    v_size = int(teacher_head_w.size(0))
    v_chk_raw = _validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    v_chk = min(v_chk_raw, max(1, v_size - 1)) if v_size > 1 else 1
    n_steps = _validate_int_strict(newton_steps, "newton_steps", min_val=1, max_val=32)
    c_iters = _validate_int_strict(cg_iters, "cg_iters", min_val=1, max_val=64)
    mu_f = _validate_float_strict(mu, "mu", min_val=1e-12)

    with _no_autocast_ctx(dev):
        th = teacher_hidden_normed.to(dtype=torch.float64)
        sh_pre = student_hidden_pre.to(dtype=torch.float64)
        rms = torch.sqrt((sh_pre * sh_pre).mean(dim=-1, keepdim=True) + rmsnorm_eps)
        u_mat = sh_pre / rms
        g_best_deploy = gamma_init.detach().clone()
        g0 = g_best_deploy.to(dtype=torch.float64)
        g_cur = g0.clone()

        kl_before, kl_tok_0 = streamed_terminal_kl_from_hidden_v80(
            th, u_mat * g_cur.unsqueeze(0), teacher_head_w, s_head, vocab_chunk_size=v_chk
        )
        if protected_token_mask is not None:
            pm = protected_token_mask.to(device=dev, dtype=torch.float64).clamp_min(0.0)
            pm_sum = pm.sum().clamp_min(1e-30)
            prot_best = (kl_tok_0 * pm).sum() / pm_sum
        else:
            pm = None
            pm_sum = torch.ones((), device=dev, dtype=torch.float64)
            prot_best = torch.zeros((), device=dev, dtype=torch.float64)

        kl_best = kl_before
        accepted_any = torch.zeros((), device=dev, dtype=torch.bool)

        mt = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
        zt = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_size, v_chk):
            v1 = min(v_size, v0 + v_chk)
            zt_b = th @ teacher_head_w[v0:v1].to(dtype=torch.float64).t()
            mb = zt_b.amax(dim=-1)
            mn = torch.maximum(mt, mb)
            zt = zt * torch.where(zt > 0.0, torch.exp(mt - mn), torch.zeros_like(mn)) + torch.exp(
                zt_b - mn.unsqueeze(-1)
            ).sum(dim=-1)
            mt = mn
        lse_t = mt + torch.log(zt.clamp_min(1e-300))

        inv_n = 1.0 / float(max(1, n_tok))
        for _ in range(n_steps):
            h_cur = u_mat * g_cur.unsqueeze(0)
            ms = torch.full((n_tok,), float("-inf"), device=dev, dtype=torch.float64)
            zs = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
            for v0 in range(0, v_size, v_chk):
                v1 = min(v_size, v0 + v_chk)
                zs_b = h_cur @ s_head[v0:v1].to(dtype=torch.float64).t()
                mb = zs_b.amax(dim=-1)
                mn = torch.maximum(ms, mb)
                zs = zs * torch.where(zs > 0.0, torch.exp(ms - mn), torch.zeros_like(mn)) + torch.exp(
                    zs_b - mn.unsqueeze(-1)
                ).sum(dim=-1)
                ms = mn
            lse_s = ms + torch.log(zs.clamp_min(1e-300))

            grad = mu_f * (g_cur - g0)
            for v0 in range(0, v_size, v_chk):
                v1 = min(v_size, v0 + v_chk)
                wt = teacher_head_w[v0:v1].to(dtype=torch.float64)
                ws = s_head[v0:v1].to(dtype=torch.float64)
                pt = torch.exp(th @ wt.t() - lse_t.unsqueeze(-1))
                qt = torch.exp(h_cur @ ws.t() - lse_s.unsqueeze(-1))
                diff_h = (qt - pt) @ ws
                grad = grad + inv_n * (u_mat * diff_h).sum(dim=0)

            def _hvp(v_col: Tensor, _h_cur: Tensor = h_cur, _lse_s: Tensor = lse_s) -> Tensor:
                v_vec = v_col.squeeze(-1)
                uv = u_mat * v_vec.unsqueeze(0)
                ea = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
                for v0 in range(0, v_size, v_chk):
                    v1 = min(v_size, v0 + v_chk)
                    ws = s_head[v0:v1].to(dtype=torch.float64)
                    qt = torch.exp(_h_cur @ ws.t() - _lse_s.unsqueeze(-1))
                    a_blk = uv @ ws.t()
                    ea = ea + (qt * a_blk).sum(dim=-1)
                out_v = mu_f * v_vec
                for v0 in range(0, v_size, v_chk):
                    v1 = min(v_size, v0 + v_chk)
                    ws = s_head[v0:v1].to(dtype=torch.float64)
                    qt = torch.exp(_h_cur @ ws.t() - _lse_s.unsqueeze(-1))
                    a_blk = uv @ ws.t()
                    q_cent = qt * (a_blk - ea.unsqueeze(-1))
                    out_v = out_v + inv_n * (u_mat * (q_cent @ ws)).sum(dim=0)
                return out_v.unsqueeze(-1)

            step_col, cg_ok = _pure_spd_cg_solve_device_f64(_hvp, (-grad).unsqueeze(-1), max_iters=c_iters, tol=1e-8)
            step_vec = step_col.squeeze(-1)

            for alpha_ls in (1.0, 0.5, 0.25):
                g_try_deploy = (g_cur + alpha_ls * step_vec).to(dtype=orig_dt)
                g_try_f64 = g_try_deploy.to(dtype=torch.float64)
                kl_try, kl_tok_try = streamed_terminal_kl_from_hidden_v80(
                    th, u_mat * g_try_f64.unsqueeze(0), teacher_head_w, s_head, vocab_chunk_size=v_chk
                )
                if pm is not None:
                    prot_try = (kl_tok_try * pm).sum() / pm_sum
                    prot_ok = torch.isfinite(prot_try) & (prot_try <= prot_best)
                else:
                    prot_try = prot_best
                    prot_ok = torch.ones((), device=dev, dtype=torch.bool)
                ok_try = cg_ok.squeeze() & torch.isfinite(kl_try) & (kl_try < kl_best) & prot_ok
                kl_best = torch.where(ok_try, kl_try, kl_best)
                prot_best = torch.where(ok_try, prot_try, prot_best)
                g_best_deploy = torch.where(ok_try, g_try_deploy, g_best_deploy)
                accepted_any = accepted_any | ok_try
            g_cur = g_best_deploy.to(dtype=torch.float64)

        return g_best_deploy, kl_before, kl_best, accepted_any
