# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU local execution envelope and terminal KL certificate (`hubTransfer`)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import benchmarks.v7_0_transport.oneshot_kld_tuner_v73 as ok73
import torch
from torch import Tensor

from chord_v80.calibration.constants import (
    _gram_invariants_gpu_v80,
    _strict_bool_scalar_tensor_v80,
    _symmetrize_safe_v80,
)
from chord_v80.calibration.types import StageCoverageV80, UniversalCalibrationConfigV80


@torch.no_grad()
def evaluate_local_execution_certificate_v80(
    local_witnesses: Mapping[str, Any],
    stage_reports: Sequence[StageCoverageV80],
    *,
    vocab_cal_mass: Tensor,
    vocab_ratio: Tensor,
    behavior_cal_mass: Tensor,
    behavior_ratio: Tensor,
    cfg: UniversalCalibrationConfigV80,
    coverage_ok: Tensor,
    vocab_target_mass: Tensor | None = None,
    behavior_target_mass: Tensor | None = None,
    expected_cal_grams: Mapping[int, Tensor] | None = None,
    expected_target_grams: Mapping[int, Tensor] | None = None,
    prechecked_witness_gram_ok: Tensor | None = None,
    precomputed_audited_energy_cal: Mapping[int, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Pure-GPU verification of `localOfFeatures`, `sourceBudget`, `sdSum`, `sdEnergy`, and
    `hubTransfer` (`§4.13`, `B01`, `B02`: `Run.loss <= psi(R) * (ops_length + 2) * Design.budget`).

    Strictly requires on every stage `0..ops_length`:
      - Explicit verified conservative `kappa_upper >= kappa_est - 1e-12`, `dom_verified == True`,
        `numerical_ok == True`, `coverage_ok == True`, finite `additive_allowance >= 0`, and
        finite `spectral_slack_allowance >= 0` (`B02`, ZERO fallback to `kappa_est`!),
      - Exact audited-Gram binding of BOTH `stage_cal_grams[sid]` AND weighted target feature Gram
        `gram(weights, stage_features[sid])` (eq. 1.56) with pure-relative tolerance (NO `1.0`
        absolute floor!) and direct energy evaluation on the audited Gram plus conservative
        Gram-error allowance `d * ||P_wit - P_aud||_inf * ||D||_F^2` (`B01`: never certifies
        general Gram equality from compact projections alone!),
      - Eq. (1.55)/(1.59)/(1.60) `terminal_extra_sd_sq` variance envelope and `observed_perturbation_diameters <= R`,
      - Strict 0-D bool `transport_verified`, normalized probability `weights`, and symmetric PSD Grams.
    """
    dev = vocab_cal_mass.device
    weights = local_witnesses["weights"].to(device=dev, dtype=torch.float64).reshape(-1)
    m_obs = int(weights.shape[0])
    w_ok_t = (
        torch.full((), m_obs > 0, device=dev, dtype=torch.bool)
        & torch.isfinite(weights).all()
        & (weights >= 0.0).all()
        & ((weights.sum() - 1.0).abs() <= 1e-6)
    )
    f_vec = local_witnesses["f"].to(device=dev, dtype=torch.float64).reshape(-1)
    g_vec = local_witnesses["g"].to(device=dev, dtype=torch.float64).reshape(-1)
    r_val = local_witnesses["R"]
    if isinstance(r_val, Tensor):
        r_t = r_val.to(device=dev, dtype=torch.float64).reshape(())
    elif isinstance(r_val, (int, float)) and not isinstance(r_val, bool):
        r_t = torch.full((), float(r_val), device=dev, dtype=torch.float64)
    else:
        r_t = torch.full((), float("nan"), device=dev, dtype=torch.float64)

    # Strict 0-D bool check for `transport_verified` (`B01` / `B08`)
    tv_val, tv_type_ok = _strict_bool_scalar_tensor_v80(local_witnesses.get("transport_verified", False), dev)
    transport_ok = tv_val & tv_type_ok

    fg_ok = (
        torch.isfinite(f_vec).all()
        & (f_vec >= 0.0).all()
        & torch.isfinite(g_vec).all()
        & (g_vec >= 0.0).all()
        & (int(f_vec.numel()) == int(vocab_cal_mass.numel()))
        & (int(g_vec.numel()) == int(behavior_cal_mass.numel()))
    )

    # Diameter verification (`B01`): require actual observed oscillation witness `<= R`!
    diameter_ok = torch.isfinite(r_t) & (r_t >= 0.0)
    obs_diam_raw = (
        local_witnesses.get("observed_perturbation_diameters")
        if "observed_perturbation_diameters" in local_witnesses
        else (
            local_witnesses.get("perturbation_diameter")
            if "perturbation_diameter" in local_witnesses
            else local_witnesses.get("terminal_oscillation")
        )
    )
    if obs_diam_raw is None:
        diameter_ok = torch.zeros((), device=dev, dtype=torch.bool)
    else:
        obs_diam = obs_diam_raw.to(device=dev, dtype=torch.float64).reshape(-1)
        diam_len_ok = torch.full((), int(obs_diam.numel()) == m_obs and m_obs > 0, device=dev, dtype=torch.bool)
        if int(obs_diam.numel()) > 0:
            diam_bound_ok = (
                torch.isfinite(obs_diam).all()
                & (obs_diam >= 0.0).all()
                & (obs_diam.amax() <= r_t + 1e-9 * torch.maximum(torch.ones_like(r_t), r_t))
            )
        else:
            diam_bound_ok = torch.zeros((), device=dev, dtype=torch.bool)
        diameter_ok = diameter_ok & diam_len_ok & diam_bound_ok

    psi_r = ok73.psi_kernel_f64(torch.where(diameter_ok, r_t, torch.zeros_like(r_t)))
    diameter_ok = diameter_ok & torch.isfinite(psi_r)

    stage_feats = local_witnesses["stage_features"]
    stage_probes = local_witnesses["stage_probes"]
    stage_obs_sd_sq = local_witnesses["stage_source_sd_sq"]
    stage_cal_grams = local_witnesses["stage_cal_grams"]
    rem_spec = local_witnesses["rem"]

    # `hubTransfer` mathematically requires ALL `ops_length + 1` stages `{0..ops_length}` unconditionally (`B01`)!
    present_stage_ids = [int(s.stage_id) for s in stage_reports]
    all_stages_present = (
        len(stage_reports) == cfg.ops_length + 1
        and len(set(present_stage_ids)) == cfg.ops_length + 1
        and set(present_stage_ids) == set(range(cfg.ops_length + 1))
    )
    local_ok = w_ok_t & fg_ok & transport_ok & torch.full((), all_stages_present, device=dev, dtype=torch.bool)
    if prechecked_witness_gram_ok is not None:
        local_ok = local_ok & prechecked_witness_gram_ok.to(device=dev, dtype=torch.bool).reshape(())

    # Eq. (1.55) / (1.59) / (1.60) terminal-extra variance-envelope verification (`B01`)!
    n_cl = int(vocab_cal_mass.numel())
    n_beh = int(behavior_cal_mass.numel())
    term_sd_raw = local_witnesses.get("terminal_extra_sd_sq")
    if term_sd_raw is None:
        local_ok = torch.zeros((), device=dev, dtype=torch.bool)
    else:
        term_sd = term_sd_raw.to(device=dev, dtype=torch.float64).reshape(-1)
        if int(term_sd.numel()) != m_obs or m_obs == 0:
            local_ok = torch.zeros((), device=dev, dtype=torch.bool)
        else:
            term_fin = torch.isfinite(term_sd).all() & (term_sd >= 0.0).all()
            w_term_sd = torch.dot(weights, torch.where(term_fin, term_sd, torch.zeros_like(term_sd)))

            v_lbl_raw = local_witnesses.get("vocab_labels")
            b_lbl_raw = local_witnesses.get("behavior_labels")
            if v_lbl_raw is not None and b_lbl_raw is not None:
                v_lbl = v_lbl_raw.to(device=dev, dtype=torch.int64).reshape(-1)
                b_lbl = b_lbl_raw.to(device=dev, dtype=torch.int64).reshape(-1)
                lbl_ok = (
                    torch.full(
                        (), int(v_lbl.numel()) == m_obs and int(b_lbl.numel()) == m_obs, device=dev, dtype=torch.bool
                    )
                    & (v_lbl >= 0).all()
                    & (v_lbl < n_cl).all()
                    & (b_lbl >= 0).all()
                    & (b_lbl < n_beh).all()
                )
                v_safe = v_lbl.clamp(0, n_cl - 1)
                b_safe = b_lbl.clamp(0, n_beh - 1)
                w_ind = torch.zeros((n_cl,), device=dev, dtype=torch.float64)
                q_ind = torch.zeros((n_beh,), device=dev, dtype=torch.float64)
                w_ind.scatter_add_(0, v_safe, weights)
                q_ind.scatter_add_(0, b_safe, weights)
                if vocab_target_mass is not None:
                    lbl_ok = lbl_ok & (
                        (w_ind - vocab_target_mass.to(device=dev, dtype=torch.float64)).abs().amax() <= 1e-5
                    )
                if behavior_target_mass is not None:
                    lbl_ok = lbl_ok & (
                        (q_ind - behavior_target_mass.to(device=dev, dtype=torch.float64)).abs().amax() <= 1e-5
                    )
                obs_cap = f_vec.index_select(0, v_safe) + g_vec.index_select(0, b_safe)
                obs_tol = 1e-10 * torch.maximum(torch.ones_like(obs_cap), obs_cap)
                pay_cap = torch.dot(w_ind, f_vec) + torch.dot(q_ind, g_vec)
                pay_tol = 1e-10 * torch.maximum(torch.ones_like(pay_cap), pay_cap)
                term_ok = term_fin & lbl_ok & (term_sd <= obs_cap + obs_tol).all() & (w_term_sd <= pay_cap + pay_tol)
            elif vocab_target_mass is not None and behavior_target_mass is not None:
                pay_cap = torch.dot(vocab_target_mass.to(device=dev, dtype=torch.float64), f_vec) + torch.dot(
                    behavior_target_mass.to(device=dev, dtype=torch.float64), g_vec
                )
                pay_tol = 1e-10 * torch.maximum(torch.ones_like(pay_cap), pay_cap)
                term_ok = term_fin & (w_term_sd <= pay_cap + pay_tol)
            else:
                v_ref = vocab_cal_mass * torch.where(
                    torch.isfinite(vocab_ratio), vocab_ratio, torch.zeros_like(vocab_ratio)
                )
                b_ref = behavior_cal_mass * torch.where(
                    torch.isfinite(behavior_ratio), behavior_ratio, torch.zeros_like(behavior_ratio)
                )
                pay_cap = torch.dot(v_ref, f_vec) + torch.dot(b_ref, g_vec)
                pay_tol = 1e-10 * torch.maximum(torch.ones_like(pay_cap), pay_cap)
                term_ok = term_fin & (w_term_sd <= pay_cap + pay_tol)
            local_ok = local_ok & term_ok

    stage_budget_sum = torch.zeros((), device=dev, dtype=torch.float64)
    eye_d = torch.eye(cfg.hidden_size, device=dev, dtype=torch.float64)

    for st_rep in stage_reports:
        sid = st_rep.stage_id
        if (
            sid not in stage_feats
            or sid not in stage_probes
            or sid not in stage_obs_sd_sq
            or sid not in stage_cal_grams
        ):
            raise ValueError(f"local_witnesses missing required stage {sid} entries")
        feats = stage_feats[sid].to(device=dev, dtype=torch.float64)  # [M, d]
        d_mat = stage_probes[sid].to(device=dev, dtype=torch.float64)  # [p, d]
        obs_sd = stage_obs_sd_sq[sid].to(device=dev, dtype=torch.float64)  # [M]
        p_cal = stage_cal_grams[sid].to(device=dev, dtype=torch.float64)  # [d, d]
        if int(feats.shape[0]) != m_obs or int(obs_sd.numel()) != m_obs:
            raise ValueError(f"Stage {sid} witness row count mismatch vs weights ({m_obs})")
        if p_cal.ndim != 2 or tuple(int(s) for s in p_cal.shape) != (cfg.hidden_size, cfg.hidden_size):
            raise ValueError(f"Stage {sid} stage_cal_grams must be [{cfg.hidden_size}, {cfg.hidden_size}]")
        rem_j_raw = rem_spec[sid]
        rem_j = (
            rem_j_raw.to(device=dev, dtype=torch.float64).reshape(())
            if isinstance(rem_j_raw, Tensor)
            else torch.full((), float(rem_j_raw), device=dev, dtype=torch.float64)
        )

        # B02: STRICTLY require verified conservative stage evidence (NO fallback to kappa_est!)
        st_num_v, st_num_tok = _strict_bool_scalar_tensor_v80(st_rep.numerical_ok, dev)
        st_cov_v, st_cov_tok = _strict_bool_scalar_tensor_v80(st_rep.coverage_ok, dev)
        dom_v, dom_tok = _strict_bool_scalar_tensor_v80(st_rep.dom_verified, dev)
        has_cons_ev = (
            (st_rep.kappa_upper is not None)
            and (st_rep.spectral_slack_allowance is not None)
            and (st_rep.dom_verified is not None)
        )
        if has_cons_ev:
            k_up = st_rep.kappa_upper.to(device=dev, dtype=torch.float64).reshape(())  # type: ignore[union-attr]
            k_est_t = st_rep.kappa_est.to(device=dev, dtype=torch.float64).reshape(())
            add_al = st_rep.additive_allowance.to(device=dev, dtype=torch.float64).reshape(())
            slk_al = st_rep.spectral_slack_allowance.to(device=dev, dtype=torch.float64).reshape(())  # type: ignore[union-attr]
            cons_ev_ok = (
                st_num_v
                & st_num_tok
                & st_cov_v
                & st_cov_tok
                & dom_v
                & dom_tok
                & torch.isfinite(k_up)
                & (k_up >= 0.0)
                & torch.isfinite(k_est_t)
                & (k_up >= k_est_t - 1e-12)
                & torch.isfinite(add_al)
                & (add_al >= 0.0)
                & torch.isfinite(slk_al)
                & (slk_al >= 0.0)
            )
        else:
            k_up = torch.full((), torch.inf, device=dev, dtype=torch.float64)
            add_al = torch.full((), torch.inf, device=dev, dtype=torch.float64)
            cons_ev_ok = torch.zeros((), device=dev, dtype=torch.bool)

        # Symmetric PSD verification of `stage_cal_grams[sid]` (`B01`)
        p_fin = torch.isfinite(p_cal).all()
        p_safe = torch.where(p_fin, p_cal, torch.zeros_like(p_cal))
        p_scale = p_safe.abs().amax()
        p_scale_safe = torch.where(p_scale > 0.0, p_scale, torch.ones_like(p_scale))
        p_asym = torch.linalg.vector_norm(p_safe - p_safe.transpose(0, 1)) / p_scale_safe
        p_sym_ok = p_fin & (p_asym <= 1e-6 * math.sqrt(float(cfg.hidden_size)))
        p_sym = _symmetrize_safe_v80(p_safe)
        p_diag_ok = (torch.diagonal(p_sym) >= -1e-12 * p_scale_safe).all()
        p_shifted = (p_sym / p_scale_safe) + 1e-11 * eye_d
        _, p_info = torch.linalg.cholesky_ex(torch.where(p_sym_ok, p_shifted, eye_d), check_errors=False)
        p_psd_ok = p_sym_ok & p_diag_ok & (p_info == 0)

        # B01: Bind BOTH `p_sym` AND weighted target Gram `Q_witness = sum_i w_i x_i x_i^T` (eq. 1.56)
        # strictly to the ACTUAL audited Grams with pure-relative tolerance (NO `1.0` floor, NO 4-proj-only
        # standalone certification!) and evaluate execution energy on the audited Gram + conservative allowance!
        feats_fin = torch.isfinite(feats).all()
        feats_safe = torch.where(feats_fin, feats, torch.zeros_like(feats))
        w_safe = torch.where(w_ok_t, weights, torch.zeros_like(weights))
        q_witness = _symmetrize_safe_v80((feats_safe * w_safe.unsqueeze(-1)).transpose(0, 1) @ feats_safe)
        frob_sq = d_mat.square().sum()
        geom_bound_ok = torch.ones((), device=dev, dtype=torch.bool)
        if (
            prechecked_witness_gram_ok is not None
            and precomputed_audited_energy_cal is not None
            and sid in precomputed_audited_energy_cal
        ):
            # Live 1-stage-at-a-time audited check & exact audited-Gram energy computed inside `_audit_parts_v80`
            geom_bound_ok = geom_bound_ok & prechecked_witness_gram_ok.to(device=dev, dtype=torch.bool)
            energy_cal = precomputed_audited_energy_cal[sid].to(device=dev, dtype=torch.float64)
        elif (
            expected_cal_grams is not None
            and sid in expected_cal_grams
            and expected_target_grams is not None
            and sid in expected_target_grams
        ):
            exp_p = expected_cal_grams[sid].to(device=dev, dtype=torch.float64)
            exp_q = expected_target_grams[sid].to(device=dev, dtype=torch.float64)
            exp_shape_ok = (exp_p.shape == (cfg.hidden_size, cfg.hidden_size)) and (
                exp_q.shape == (cfg.hidden_size, cfg.hidden_size)
            )
            exp_fin_t = (
                (torch.isfinite(exp_p).all() & torch.isfinite(exp_q).all())
                if exp_shape_ok
                else torch.zeros((), device=dev, dtype=torch.bool)
            )
            exp_p_safe = _symmetrize_safe_v80(
                torch.where(
                    exp_fin_t, exp_p, torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64)
                )
                if exp_p.shape == (cfg.hidden_size, cfg.hidden_size)
                else torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64)
            )
            exp_q_safe = _symmetrize_safe_v80(
                torch.where(
                    exp_fin_t, exp_q, torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64)
                )
                if exp_q.shape == (cfg.hidden_size, cfg.hidden_size)
                else torch.zeros((cfg.hidden_size, cfg.hidden_size), device=dev, dtype=torch.float64)
            )
            p_err = (p_sym - exp_p_safe).abs().amax()
            q_err = (q_witness - exp_q_safe).abs().amax()
            p_tol = 1e-9 * exp_p_safe.abs().amax() + 1e-30
            q_tol = 1e-9 * exp_q_safe.abs().amax() + 1e-30
            geom_bound_ok = geom_bound_ok & exp_fin_t & (p_err <= p_tol) & (q_err <= q_tol)
            # Cross-check `exp_p_safe` / `exp_q_safe` against `st_rep`'s audited invariants (no 1.0 floor!)
            if (
                st_rep.audited_cal_gram_trace is not None
                and st_rep.audited_cal_gram_frob_sq is not None
                and st_rep.audited_cal_gram_proj is not None
            ):
                p_tr_w, p_fr_w, p_pr_w = _gram_invariants_gpu_v80(exp_p_safe)
                tr_ref = st_rep.audited_cal_gram_trace.to(device=dev, dtype=torch.float64)
                fr_ref = st_rep.audited_cal_gram_frob_sq.to(device=dev, dtype=torch.float64)
                pr_ref = st_rep.audited_cal_gram_proj.to(device=dev, dtype=torch.float64)
                geom_bound_ok = (
                    geom_bound_ok
                    & ((p_tr_w - tr_ref).abs() <= 1e-7 * tr_ref.abs() + 1e-30)
                    & ((p_fr_w - fr_ref).abs() <= 1e-7 * fr_ref.abs() + 1e-30)
                    & (
                        (p_pr_w - pr_ref).abs().amax()
                        <= 1e-7 * torch.maximum(tr_ref.abs(), pr_ref.abs().amax()) + 1e-30
                    )
                )
            if st_rep.audited_target_gram_frob_sq is not None and st_rep.audited_target_gram_proj is not None:
                q_tr_w, q_fr_w, q_pr_w = _gram_invariants_gpu_v80(exp_q_safe)
                qtr_ref = st_rep.trace_total.to(device=dev, dtype=torch.float64)
                qfr_ref = st_rep.audited_target_gram_frob_sq.to(device=dev, dtype=torch.float64)
                qpr_ref = st_rep.audited_target_gram_proj.to(device=dev, dtype=torch.float64)
                geom_bound_ok = (
                    geom_bound_ok
                    & ((q_tr_w - qtr_ref).abs() <= 1e-7 * qtr_ref.abs() + 1e-30)
                    & ((q_fr_w - qfr_ref).abs() <= 1e-7 * qfr_ref.abs() + 1e-30)
                    & (
                        (q_pr_w - qpr_ref).abs().amax()
                        <= 1e-7 * torch.maximum(qtr_ref.abs(), qpr_ref.abs().amax()) + 1e-30
                    )
                )
            # Evaluate calibration energy directly on the audited Gram + conservative Gram-mismatch upper allowance!
            energy_cal = ((d_mat @ exp_p_safe) * d_mat).sum() + float(cfg.hidden_size) * p_err * frob_sq
        else:
            # Fail closed: NEVER certify general Gram equality from compact projections alone (`B01`)!
            geom_bound_ok = torch.zeros((), device=dev, dtype=torch.bool)
            energy_cal = torch.full((), torch.inf, device=dev, dtype=torch.float64)

        # localOfFeatures: check `sum_i w_i * max(0, obs_sd_i - ||D x_i||^2) <= rem_j`
        pred = (feats_safe @ d_mat.transpose(0, 1)).square().sum(dim=-1)
        rem_needed = (obs_sd - pred).clamp_min(0.0)
        w_rem = torch.dot(w_safe, rem_needed)
        st_local_ok = (
            cons_ev_ok
            & p_psd_ok
            & geom_bound_ok
            & feats_fin
            & torch.isfinite(d_mat).all()
            & torch.isfinite(obs_sd).all()
            & (obs_sd >= 0.0).all()
            & torch.isfinite(rem_j)
            & (rem_j >= 0.0)
            & torch.isfinite(energy_cal)
            & (energy_cal >= -1e-12 * torch.maximum(torch.ones_like(energy_cal), frob_sq * p_scale_safe))
            & (w_rem <= rem_j + 1e-10 * torch.maximum(torch.ones_like(rem_j), rem_j))
        )
        local_ok = local_ok & st_local_ok

        st_bud = k_up * energy_cal.clamp_min(0.0) + add_al * frob_sq + rem_j
        stage_budget_sum = stage_budget_sum + st_bud

    vocab_mult = vocab_ratio.amax()
    behav_mult = behavior_ratio.amax()
    vocab_term = torch.where(
        torch.isfinite(vocab_mult),
        vocab_mult * torch.dot(vocab_cal_mass, f_vec),
        torch.full((), torch.inf, device=dev, dtype=torch.float64),
    )
    behav_term = torch.where(
        torch.isfinite(behav_mult),
        behav_mult * torch.dot(behavior_cal_mass, g_vec),
        torch.full((), torch.inf, device=dev, dtype=torch.float64),
    )
    source_budget_raw = stage_budget_sum + vocab_term + behav_term
    source_budget = torch.where(local_ok, source_budget_raw, torch.full_like(source_budget_raw, torch.inf))
    terminal_kl_upper = torch.where(
        local_ok & diameter_ok,
        psi_r * float(cfg.ops_length + 2) * source_budget,
        torch.full_like(source_budget, torch.inf),
    )

    cov_v, cov_tok = _strict_bool_scalar_tensor_v80(coverage_ok, dev)
    exec_ok = (
        cov_v
        & cov_tok
        & local_ok
        & diameter_ok
        & torch.isfinite(source_budget)
        & (source_budget >= 0.0)
        & torch.isfinite(terminal_kl_upper)
        & (terminal_kl_upper >= 0.0)
    )
    if "observed_terminal_kl" in local_witnesses and local_witnesses["observed_terminal_kl"] is not None:
        obs_kl = local_witnesses["observed_terminal_kl"].to(device=dev, dtype=torch.float64).reshape(())
        exec_ok = (
            exec_ok
            & torch.isfinite(obs_kl)
            & (obs_kl >= 0.0)
            & (
                obs_kl
                <= terminal_kl_upper + 1e-9 * torch.maximum(torch.ones_like(terminal_kl_upper), terminal_kl_upper)
            )
        )

    return {
        "local_ok": local_ok,
        "diameter_ok": diameter_ok,
        "source_budget": source_budget,
        "terminal_kl_upper": terminal_kl_upper,
        "execution_certificate_ok": exec_ok,
    }
