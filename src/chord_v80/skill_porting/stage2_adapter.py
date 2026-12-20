# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 2 — Large-K (1,024..4,096) shared-code-vocab protected adapter solver and exporter."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.skill_porting.config import RealCodePortConfigV73, load_v73_transport_deps
from chord_v80.skill_porting.subspace import _device_top_r_right_directions


@torch.no_grad()
def fit_large_k_shared_code_adapter_v73(
    x_source_fit: torch.Tensor,
    x_target_fit: torch.Tensor,
    t_logits_fit: torch.Tensor,
    s_logits_fit: torch.Tensor,
    n_skill_fit: int,
    x_target_val: torch.Tensor,
    t_logits_val: torch.Tensor,
    s_logits_val: torch.Tensor,
    n_skill_val: int,
    x_target_test: torch.Tensor,
    t_logits_test: torch.Tensor,
    s_logits_test: torch.Tensor,
    n_skill_test: int,
    target_event_ids: torch.Tensor,
    target_vocab_size: int,
    cfg: RealCodePortConfigV73,
) -> dict[str, Any]:
    """Stage 2 — Large-``K`` (``K = 1,024..4,096``) zero-backprop shared-code-vocab adapter fitter
    operating purely on device (ZERO ``[r*K, r*K]`` or ``[M, V]`` allocs, ZERO ``svd``/``qr``/``eigh``!)."""
    usp73, _ = load_v73_transport_deps()
    dev = x_target_fit.device
    dep_dt = x_target_fit.dtype
    d_b = int(x_target_fit.shape[1])
    k_all = int(t_logits_fit.shape[1])
    k_ev = k_all - 1
    if (
        x_source_fit.ndim != 2
        or int(x_source_fit.shape[0]) != int(x_target_fit.shape[0])
        or x_source_fit.device != dev
    ):
        raise ValueError(
            f"x_source_fit must be 2D matching x_target_fit rows ({int(x_target_fit.shape[0])}) and device ({dev})"
        )
    cfg.validate(target_vocab_size=target_vocab_size, target_hidden_size=d_b)
    if k_ev != cfg.k_shared_code_tokens:
        raise ValueError(f"Event width - 1 ({k_ev}) != cfg.k_shared_code_tokens ({cfg.k_shared_code_tokens})")

    usp73._validate_split_tensors(
        "fit",
        x_target_fit,
        t_logits_fit,
        s_logits_fit,
        n_skill_fit,
        expected_d_b=d_b,
        expected_k_all=k_all,
        expected_dev=dev,
        expected_dtype=dep_dt,
    )
    usp73._validate_split_tensors(
        "val",
        x_target_val,
        t_logits_val,
        s_logits_val,
        n_skill_val,
        expected_d_b=d_b,
        expected_k_all=k_all,
        expected_dev=dev,
        expected_dtype=dep_dt,
    )
    usp73._validate_split_tensors(
        "test",
        x_target_test,
        t_logits_test,
        s_logits_test,
        n_skill_test,
        expected_d_b=d_b,
        expected_k_all=k_all,
        expected_dev=dev,
        expected_dtype=dep_dt,
    )
    _, ev_ids_ok = usp73._validate_event_ids_device(
        target_event_ids.to(device=dev), vocab_size=target_vocab_size, require_strictly_lt_v_minus_1=True
    )
    if int(target_event_ids.shape[0]) != k_ev:
        raise ValueError(f"target_event_ids length ({int(target_event_ids.shape[0])}) != k_ev ({k_ev})")

    r = cfg.adapter_rank
    xa64 = x_source_fit.to(torch.float64)
    xb64 = x_target_fit.to(torch.float64)
    t_sk = t_logits_fit[:n_skill_fit].to(torch.float64)
    s_sk = s_logits_fit[:n_skill_fit].to(torch.float64)
    s_ba = s_logits_fit[n_skill_fit:].to(torch.float64)

    # Shift-invariant relative target shifts `Y_rel [n_skill_fit, k_ev]`
    y_rel = (t_sk[:, :-1] - t_sk[:, -1:]) - (s_sk[:, :-1] - s_sk[:, -1:])

    # Step 2A: Carrier projection `U [d_B, r]` via ridge pullback + block-power `V_Y [K, r]`
    v_y, ok_vy = _device_top_r_right_directions(
        y_rel, r, power_iters=cfg.power_iters, jacobi_sweeps=cfg.jacobi_sweeps, eig_tol=cfg.eig_tol
    )
    y_proj = y_rel @ v_y  # [n_skill_fit, r]
    w_map, ok_w, res_w = usp73._device_ridge_solve(xa64, xb64, cfg.adapter_ridge_rho, tol=cfg.solve_tol)
    d_src, ok_d, res_d = usp73._device_ridge_solve(
        xa64[:n_skill_fit], y_proj, cfg.adapter_ridge_rho, tol=cfg.solve_tol
    )
    u64 = w_map.transpose(0, 1) @ d_src
    u_proj = u64.to(dep_dt)
    ok_align = ok_vy & ok_w & ok_d & torch.isfinite(u_proj).all()
    u_proj = torch.where(ok_align, u_proj, torch.zeros_like(u_proj))

    # Carrier features `H_fit = X_target @ U` in deployed dtype, promoted to FP64 for normal eqs
    h_fit_dep = x_target_fit @ u_proj
    h_s64 = h_fit_dep[:n_skill_fit].to(torch.float64)
    h_b64 = h_fit_dep[n_skill_fit:].to(torch.float64)
    n_s = float(n_skill_fit)
    n_b = float(int(x_target_fit.shape[0]) - n_skill_fit)

    # Exact per-class Fisher curvatures `p_k (1 - p_k)` on skill & base splits
    p_s = F.softmax(t_sk - t_sk.amax(dim=-1, keepdim=True), dim=-1)[:, :-1]  # [n_skill, K]
    q_b = F.softmax(s_ba - s_ba.amax(dim=-1, keepdim=True), dim=-1)[:, :-1]  # [n_base, K]
    w_s = (p_s * (1.0 - p_s) + 1e-6) / n_s
    w_b = (q_b * (1.0 - q_b) + 1e-6) / n_b

    # Carrier `ker(B)` projector `P_null [r, r]` via shared pure-device `r x r` Jacobi
    hb_gram = (h_b64.transpose(0, 1) @ h_b64) / max(1.0, n_b)
    d_hb, q_hb, ok_hb, _, _ = jacobi_eigh_f64(
        hb_gram, n_sweeps=cfg.jacobi_sweeps, residual_tol=cfg.eig_tol, orth_tol=cfg.eig_tol
    )
    null_mask = (d_hb <= float(cfg.adapter_nullspace_tol)).to(torch.float64)
    p_null = (q_hb * null_mask.unsqueeze(0)) @ q_hb.transpose(0, 1)  # [r, r]
    eye_r = torch.eye(r, device=dev, dtype=torch.float64)
    # B16: Bound per-block FP64 Fisher Gram allocation `[k_blk, r, r]` strictly <= 64 MiB!
    max_k_for_vram = max(1, (64 * 1024 * 1024) // max(1, 8 * r * r))
    k_blk = min(cfg.adapter_k_block_size, k_ev, max_k_for_vram)

    def _solve_chunked_candidates(
        lam_val: float | None,
        use_null: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_blocks: list[torch.Tensor] = []
        ok_all = ok_align & (ok_hb if use_null else torch.ones((), device=dev, dtype=torch.bool))
        max_res = torch.zeros((), device=dev, dtype=torch.float64)
        for k0 in range(0, k_ev, k_blk):
            k1 = min(k0 + k_blk, k_ev)
            ws_b = w_s[:, k0:k1]  # [n_s, blk]
            wb_b = w_b[:, k0:k1]  # [n_b, blk]
            y_b = y_rel[:, k0:k1]  # [n_s, blk]
            gs = torch.einsum("ni,nk,nj->kij", h_s64, ws_b, h_s64)
            rhs = torch.einsum("ni,nk->ki", h_s64, ws_b * y_b).unsqueeze(-1)  # [blk, r, 1]
            if use_null:
                pn = p_null.unsqueeze(0)
                lhs = pn @ gs @ pn + (eye_r - p_null).unsqueeze(0) + float(cfg.adapter_solve_reg) * pn
                rhs_eff = pn @ rhs
            else:
                gb = torch.einsum("ni,nk,nj->kij", h_b64, wb_b, h_b64)
                lhs = gs + float(lam_val or 0.0) * gb + float(cfg.adapter_solve_reg) * eye_r.unsqueeze(0)
                rhs_eff = rhs

            sol, info = torch.linalg.solve_ex(lhs, rhs_eff, check_errors=False)
            sol_fin = torch.isfinite(sol).all()
            sol_clean = torch.where(sol_fin, sol, torch.zeros_like(sol))
            # B04 & R2-02: Coordinate-independent SPD + spectral condition check via `cholesky_ex` +
            # `solve_triangular(L, I)` (`tr(A) * ||L^{-1}||_F^2 = tr(A) * tr(A^{-1}) >= kappa_2(A)`!)
            lhs_sym = 0.5 * (lhs + lhs.transpose(-1, -2))
            sym_err = (lhs - lhs.transpose(-1, -2)).abs().amax(dim=(1, 2))
            lhs_sc = lhs.abs().amax(dim=(1, 2)).clamp_min(1e-300)
            l_fac, chol_info = torch.linalg.cholesky_ex(lhs_sym, check_errors=False)
            l_diag = torch.diagonal(l_fac, dim1=-2, dim2=-1)
            chol_basic_ok = (
                (chol_info == 0).all()
                & torch.isfinite(l_fac).all()
                & (sym_err <= 1e-8 * lhs_sc).all()
                & (l_diag.amin() > 0.0)
            )
            eye_blk = eye_r.unsqueeze(0).expand_as(l_fac)
            l_safe = torch.where(chol_basic_ok, l_fac, eye_blk)
            l_inv = torch.linalg.solve_triangular(l_safe, eye_blk, upper=False)
            tr_a = torch.diagonal(lhs_sym, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
            tr_ainv = l_inv.square().sum(dim=(1, 2))
            cond_ok = (
                torch.isfinite(l_inv).all()
                & torch.isfinite(tr_ainv).all()
                & (tr_a * tr_ainv <= 1e10 * float(r * r)).all()
            )
            spd_ok = chol_basic_ok & cond_ok
            res_k = (lhs @ sol_clean - rhs_eff).abs().amax(dim=(1, 2))
            rhs_k = rhs_eff.abs().amax(dim=(1, 2))
            lhs_k = lhs.abs().amax(dim=(1, 2))
            sol_k = sol_clean.abs().amax(dim=(1, 2))
            tol_ok = torch.where(
                rhs_k == 0.0,
                (res_k <= 1e-12) & (sol_k == 0.0),
                (res_k <= float(cfg.solve_tol) * rhs_k.clamp_min(1e-300))
                & ((lhs_k * sol_k) <= 1e12 * rhs_k.clamp_min(1e-300)),
            ).all()
            blk_ok = spd_ok & (info == 0).all() & sol_fin & tol_ok
            ok_all = ok_all & blk_ok
            max_res = torch.maximum(
                max_res,
                torch.where(sol_fin, res_k.amax(), torch.full((), torch.inf, device=dev, dtype=torch.float64)),
            )
            c_blk = (p_null.unsqueeze(0) @ sol_clean if use_null else sol_clean).squeeze(-1).transpose(0, 1)
            c_blocks.append(c_blk)

        c64 = torch.cat(c_blocks, dim=1)  # [r, K]
        c_dep = c64.to(dep_dt)
        ok_all = ok_all & torch.isfinite(c_dep).all()
        return torch.where(ok_all, c_dep, torch.zeros_like(c_dep)), ok_all, max_res

    sorted_lambdas = tuple(sorted(float(x) for x in cfg.adapter_lambda_grid))
    candidates: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    max_solve_res = torch.maximum(res_w, res_d)

    c_null, ok_null, res_null = _solve_chunked_candidates(None, use_null=True)
    base_null_delta = (h_fit_dep[n_skill_fit:] @ c_null).abs().amax()
    ker_b_strict_ok = (
        ok_null & (base_null_delta == 0.0) & (cfg.adapter_nullspace_tol == 0.0) & (cfg.adapter_solve_reg == 0.0)
    )
    candidates.append(("approx_ker_B_protected", c_null, ok_null & ev_ids_ok))
    max_solve_res = torch.maximum(max_solve_res, res_null)

    pareto_all_ok = torch.ones((), device=dev, dtype=torch.bool)
    for lam in sorted_lambdas:
        c_l, ok_l, res_l = _solve_chunked_candidates(lam, use_null=False)
        pareto_all_ok = pareto_all_ok & ok_l
        candidates.append((f"pareto_lam_{lam:g}", c_l, ok_l & ev_ids_ok))
        max_solve_res = torch.maximum(max_solve_res, res_l)

    # Deployed-precision validation selection with atomic zero rollback (pure device!)
    inc_val_sk = usp73.score_event_logits_f64(t_logits_val[:n_skill_val], s_logits_val[:n_skill_val])
    adapter = usp73.SkillPortAdapterV73(
        d_b, r, target_event_ids.to(device=dev), vocab_size=target_vocab_size, device=dev, dtype=dep_dt
    )
    adapter.u_proj.copy_(u_proj)

    sk_list: list[torch.Tensor] = []
    bk_list: list[torch.Tensor] = []
    sh_list: list[torch.Tensor] = []
    fl_list: list[torch.Tensor] = []
    c_stack: list[torch.Tensor] = []
    for _, c_mat, c_ok in candidates:
        adapter.c_head.copy_(c_mat)
        cand_val = adapter.apply_to_event_logits(x_target_val, s_logits_val)
        sc_s = usp73.score_event_logits_f64(t_logits_val[:n_skill_val], cand_val[:n_skill_val])
        sc_b = usp73.score_event_logits_f64(s_logits_val[n_skill_val:], cand_val[n_skill_val:])
        fin_ok = (
            torch.isfinite(sc_s["kl"])
            & torch.isfinite(sc_s["lower"])
            & torch.isfinite(sc_s["upper"])
            & torch.isfinite(sc_b["kl"])
            & torch.isfinite(sc_b["lower"])
            & torch.isfinite(sc_b["upper"])
        )
        sw_ok = (
            (sc_s["lower"] <= sc_s["kl"])
            & (sc_s["kl"] <= sc_s["upper"])
            & (sc_b["lower"] <= sc_b["kl"])
            & (sc_b["kl"] <= sc_b["upper"])
        )
        sk_list.append(sc_s["kl"])
        bk_list.append(sc_b["kl"])
        sh_list.append(sc_b["shift_equivalent"])
        fl_list.append(c_ok & fin_ok & sw_ok)
        c_stack.append(c_mat)

    sk_t = torch.stack(sk_list)
    bk_t = torch.stack(bk_list)
    sh_t = torch.stack(sh_list)
    fl_t = torch.stack(fl_list)
    all_c = torch.stack(c_stack)

    achieved_drop = inc_val_sk["kl"] - sk_t
    if cfg.adapter_min_skill_kl_drop > 0.0:
        skill_ok = (
            torch.isfinite(achieved_drop)
            & (achieved_drop >= float(cfg.adapter_min_skill_kl_drop))
            & (sk_t < inc_val_sk["kl"])
        )
    else:
        skill_ok = torch.isfinite(achieved_drop) & (achieved_drop >= 0.0)
    if cfg.adapter_max_base_kl_budget == 0.0:
        base_ok = (bk_t == 0.0) & (sh_t >= 0.5)
    else:
        base_ok = bk_t <= float(cfg.adapter_max_base_kl_budget)

    # R3-01: Gate acceptance on ALL certification flags so an uncertified adapter can NEVER be committed!
    acc_mask = (
        fl_t
        & skill_ok
        & base_ok
        & ev_ids_ok
        & ok_align
        & ok_hb
        & ok_null
        & pareto_all_ok
        & torch.isfinite(max_solve_res)
    )
    cost = torch.where(acc_mask, sk_t, torch.full_like(sk_t, torch.inf))
    best_idx = cost.argmin().reshape(1)
    any_acc = acc_mask.any()

    u_commit = torch.where(any_acc, u_proj, torch.zeros_like(u_proj))
    c_commit = torch.where(any_acc, all_c.index_select(0, best_idx)[0], torch.zeros_like(all_c[0]))
    adapter.u_proj.copy_(u_commit)
    adapter.c_head.copy_(c_commit)

    # Committed evaluation on val & held-out test splits
    val_post = adapter.apply_to_event_logits(x_target_val, s_logits_val)
    val_sk_post = usp73.score_event_logits_f64(t_logits_val[:n_skill_val], val_post[:n_skill_val])
    val_ba_post = usp73.score_event_logits_f64(s_logits_val[n_skill_val:], val_post[n_skill_val:])

    tst_sk_pre = usp73.score_event_logits_f64(t_logits_test[:n_skill_test], s_logits_test[:n_skill_test])
    tst_post = adapter.apply_to_event_logits(x_target_test, s_logits_test)
    tst_sk_post = usp73.score_event_logits_f64(t_logits_test[:n_skill_test], tst_post[:n_skill_test])
    tst_ba_post = usp73.score_event_logits_f64(s_logits_test[n_skill_test:], tst_post[n_skill_test:])

    summary_keys = (
        "accepted",
        "selected_candidate_idx",
        "event_ids_valid",
        "align_ok",
        "nullspace_ok",
        "pareto_all_ok",
        "ker_b_strict_verified",
        "solver_residual",
        "val_skill_kl_pre",
        "val_skill_kl_post",
        "val_skill_lower",
        "val_skill_upper",
        "val_base_kl_post",
        "val_base_lower",
        "val_base_upper",
        "val_base_shift_equivalent",
        "test_skill_kl_pre",
        "test_skill_kl_post",
        "test_skill_lower",
        "test_skill_upper",
        "test_base_kl_post",
        "test_base_lower",
        "test_base_upper",
    )
    device_summary = torch.stack(
        [
            any_acc.to(torch.float64),
            best_idx[0].to(torch.float64),
            ev_ids_ok.to(torch.float64),
            ok_align.to(torch.float64),
            ok_null.to(torch.float64),
            pareto_all_ok.to(torch.float64),
            ker_b_strict_ok.to(torch.float64),
            max_solve_res,
            inc_val_sk["kl"],
            val_sk_post["kl"],
            val_sk_post["lower"],
            val_sk_post["upper"],
            val_ba_post["kl"],
            val_ba_post["lower"],
            val_ba_post["upper"],
            val_ba_post["shift_equivalent"],
            tst_sk_pre["kl"],
            tst_sk_post["kl"],
            tst_sk_post["lower"],
            tst_sk_post["upper"],
            tst_ba_post["kl"],
            tst_ba_post["lower"],
            tst_ba_post["upper"],
        ]
    )
    return {
        "adapter": adapter,
        "device_summary": device_summary,
        "summary_keys": summary_keys,
        "candidate_names": tuple(name for name, _, _ in candidates),
        "adapter_params": int(adapter.u_proj.numel() + adapter.c_head.numel()),
        "deployed_dtype": str(adapter.u_proj.dtype),
    }


def export_large_k_adapter_metrics_v73(
    raw_res: Mapping[str, Any],
    cfg: RealCodePortConfigV73,
) -> dict[str, Any]:
    """Single post-pipeline host readout for ``fit_large_k_shared_code_adapter_v73``."""
    vals = [float(x) for x in raw_res["device_summary"].detach().to("cpu").tolist()]
    keys = raw_res["summary_keys"]
    m: dict[str, Any] = {}
    all_fin = True
    for k, v in zip(keys, vals, strict=True):
        if not math.isfinite(v):
            all_fin = False
            m[k] = None
        else:
            m[k] = v

    accepted = bool(m["accepted"] is not None and m["accepted"] >= 0.5)
    cand_names = raw_res["candidate_names"]
    if accepted and m["selected_candidate_idx"] is not None:
        idx = int(round(m["selected_candidate_idx"]))
        if idx == 0:
            strict = bool(
                m["ker_b_strict_verified"] is not None
                and m["ker_b_strict_verified"] >= 0.5
                and m["val_base_kl_post"] == 0.0
                and m["val_base_shift_equivalent"] is not None
                and m["val_base_shift_equivalent"] >= 0.5
                and cfg.adapter_nullspace_tol == 0.0
                and cfg.adapter_solve_reg == 0.0
            )
            m["selected_candidate_name"] = "ker_B_protected" if strict else "approx_ker_B_protected"
        elif 0 <= idx < len(cand_names):
            m["selected_candidate_name"] = cand_names[idx]
        else:
            m["selected_candidate_name"] = "unknown"
    else:
        m["selected_candidate_name"] = "incumbent_zero_rollback"

    sw_ok = bool(
        all_fin
        and m["val_skill_lower"] <= m["val_skill_kl_post"] <= m["val_skill_upper"]
        and m["val_base_lower"] <= m["val_base_kl_post"] <= m["val_base_upper"]
        and m["test_skill_lower"] <= m["test_skill_kl_post"] <= m["test_skill_upper"]
        and m["test_base_lower"] <= m["test_base_kl_post"] <= m["test_base_upper"]
    )
    num_ok = bool(
        all_fin
        and m["event_ids_valid"] >= 0.5
        and m["align_ok"] >= 0.5
        and m["nullspace_ok"] >= 0.5
        and m["pareto_all_ok"] >= 0.5
    )
    if accepted and all_fin:
        drop_ok = bool((m["val_skill_kl_pre"] - m["val_skill_kl_post"]) >= cfg.adapter_min_skill_kl_drop)
        budget_ok = bool(
            (m["val_base_kl_post"] == 0.0 and m["val_base_shift_equivalent"] >= 0.5)
            if cfg.adapter_max_base_kl_budget == 0.0
            else (m["val_base_kl_post"] <= cfg.adapter_max_base_kl_budget)
        )
    else:
        drop_ok = not accepted
        budget_ok = bool(all_fin and m["val_base_kl_post"] == 0.0)

    m["all_metrics_finite"] = all_fin
    m["adapter_params"] = int(raw_res["adapter_params"])
    m["deployed_dtype"] = str(raw_res["deployed_dtype"])
    m["certificate_valid"] = bool(num_ok and sw_ok and drop_ok and budget_ok)
    return m
