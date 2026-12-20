# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device stratified vocabulary compiler from a fixed ``StratifiedVocabPlanV80``."""

from __future__ import annotations

from typing import Any

import torch

from chord_v80.minimax_vocab.config import MinimaxVocabConfigV80
from chord_v80.minimax_vocab.dp_hedge import (
    _check_deployed_tail_embed_finite_v80,
    _normalize_domain_weights_f64,
)
from chord_v80.minimax_vocab.ledger import StratifiedVocabPlanV80
from chord_v80.minimax_vocab.stats_svd import (
    StreamedMultiDomainStatsV80,
    device_spd_metric_factors_f64,
    fit_cluster_semitied_residuals_v80,
    fit_cluster_weighted_svd_v80,
)
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80
from chord_v80.minimax_vocab.vocab_module import StratifiedMultiSubspaceVocabV80


@torch.no_grad()
def _fit_tail_scale_c(
    e_tail_raw: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    ra_d: torch.Tensor,
    rd_d: torch.Tensor,
    *,
    plan: StratifiedVocabPlanV80,
    cfg: MinimaxVocabConfigV80,
    mu_f64: torch.Tensor,
    r_mat: torch.Tensor,
    dev: torch.device,
    dep_dt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit optional per-tail-token norm-preserving readout scale factor in tiles."""
    t_rows = int(e_tail_raw.shape[0])
    if not plan.tail_scale or t_rows == 0:
        return torch.ones((0,), device=dev, dtype=dep_dt), torch.ones((), device=dev, dtype=torch.bool)
    scales_blocks: list[torch.Tensor] = []
    tile_s = max(1, int(cfg.vocab_chunk_size))
    bt64 = b_d.to(dtype=torch.float64).transpose(0, 1)
    rd64 = rd_d.to(dtype=torch.float64).transpose(0, 1)
    for lo in range(0, t_rows, tile_s):
        hi = min(lo + tile_s, t_rows)
        et = e_tail_raw[lo:hi].to(dtype=torch.float64)
        if plan.input_mean:
            et = et - mu_f64.unsqueeze(0)
        ehat = (u_d[lo:hi].to(dtype=torch.float64) @ bt64) if int(u_d.shape[1]) > 0 else torch.zeros_like(et)
        if int(ra_d.shape[1]) > 0:
            ehat = ehat + (ra_d[lo:hi].to(dtype=torch.float64) @ rd64)
        nt = (et @ r_mat).square().sum(dim=-1)
        nh = (ehat @ r_mat).square().sum(dim=-1)
        ratio = torch.where(nh > 1e-24, torch.sqrt((nt / nh.clamp_min(1e-24)).clamp_min(0.0)), torch.ones_like(nt))
        scales_blocks.append(ratio.clamp(0.5, 2.0))
    ts_dep = torch.cat(scales_blocks, dim=0).to(dtype=dep_dt)
    return ts_dep, torch.isfinite(ts_dep).all()


@torch.no_grad()
def compile_stratified_vocab_from_plan_v80(
    teacher_weight: torch.Tensor,
    taxonomy: VocabTaxonomyV80,
    stats: StreamedMultiDomainStatsV80,
    plan: StratifiedVocabPlanV80,
    cfg: MinimaxVocabConfigV80,
    *,
    domain_weights: torch.Tensor | None = None,
    deploy_dtype: torch.dtype | None = None,
    preserve_cluster_order: bool = False,
) -> dict[str, Any]:
    """Compile a concrete ``StratifiedVocabPlanV80`` purely on GPU with deployed-dtype finiteness verification."""
    plan.validate()
    taxonomy.validate_dtypes()
    cfg.validate(vocab_size=plan.vocab_size)
    dev = teacher_weight.device
    dep_dt = teacher_weight.dtype if deploy_dtype is None else deploy_dtype
    d_cnt = stats.n_domains
    c_cnt = len(plan.cluster_sizes)
    if c_cnt != taxonomy.n_clusters or plan.cluster_sizes != taxonomy.cluster_sizes:
        raise ValueError(
            f"plan.cluster_sizes {plan.cluster_sizes} must match taxonomy.cluster_sizes {taxonomy.cluster_sizes}"
        )

    w_dom, w_dom_ok = _normalize_domain_weights_f64(domain_weights, d_cnt, dev)

    rw = stats.domain_row_weights_f64(
        lambda_out=cfg.lambda_out,
        lambda_in=cfg.lambda_in,
        lambda_prior=cfg.lambda_prior,
        output_fisher_mode=cfg.output_fisher_mode,
    )
    a_dv = rw["row_weights"]
    a_mix = (w_dom.unsqueeze(0) @ a_dv).squeeze(0)
    f_out_all = rw["f_upper"] if cfg.output_fisher_mode == "upper" else rw["f_diag"]
    out_prior = torch.full((1, plan.vocab_size), 1.0 / float(plan.vocab_size), device=dev, dtype=torch.float64)
    a_out_mix = (
        w_dom.unsqueeze(0) @ (float(cfg.lambda_out) * f_out_all + float(cfg.lambda_prior) * out_prior)
    ).squeeze(0)

    h_grams = stats.domain_hidden_second_moments_f64()
    h_mix = torch.einsum("d,dij->ij", w_dom, h_grams)
    r_mat, r_inv, ok_r = device_spd_metric_factors_f64(
        h_mix,
        reg=cfg.hidden_metric_reg,
        n_sweeps=cfg.jacobi_sweeps,
        residual_tol=cfg.eig_residual_tol,
        orth_tol=cfg.eig_orth_tol,
    )

    head_ids_list: list[torch.Tensor] = []
    tail_ids_list: list[torch.Tensor] = []
    head_w_list: list[torch.Tensor] = []
    u_list: list[torch.Tensor] = []
    b_list: list[torch.Tensor] = []
    res_a_list: list[torch.Tensor] = []
    res_d_list: list[torch.Tensor] = []
    ts_list: list[torch.Tensor] = []
    q_bases: list[torch.Tensor] = []
    evals_list: list[torch.Tensor] = []
    all_ok = rw["ok"] & ok_r & w_dom_ok

    mu_f64 = torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64)
    mu_dep: torch.Tensor | None = None
    if plan.input_mean:
        w_num = torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64)
        w_den = torch.zeros((), device=dev, dtype=torch.float64)
        tile_m = max(1, int(cfg.vocab_chunk_size))
        for lo in range(0, plan.vocab_size, tile_m):
            hi = min(lo + tile_m, plan.vocab_size)
            wm = a_mix[lo:hi]
            em = teacher_weight[lo:hi].to(dtype=torch.float64)
            w_num = w_num + (wm.unsqueeze(-1) * em).sum(dim=0)
            w_den = w_den + wm.sum()
        mu_f64 = torch.where(w_den > 0.0, w_num / w_den.clamp_min(1e-300), mu_f64)
        mu_dep = mu_f64.to(dtype=dep_dt)
        all_ok = all_ok & torch.isfinite(mu_dep).all()
        mu_f64 = mu_dep.to(dtype=torch.float64)

    for c in range(c_cnt):
        c_ids = taxonomy.cluster_token_ids[c].to(device=dev, dtype=torch.int64)
        n_c = plan.cluster_sizes[c]
        h_c = plan.head_sizes[c]
        if n_c > 0 and not preserve_cluster_order:
            scores_c = a_mix.index_select(0, c_ids)
            order_c = torch.argsort(scores_c, descending=True, stable=True)
            sorted_ids = c_ids.index_select(0, order_c)
        else:
            sorted_ids = c_ids
        h_ids = sorted_ids[:h_c]
        t_ids = sorted_ids[h_c:]
        head_ids_list.append(h_ids)
        tail_ids_list.append(t_ids)
        if h_c > 0:
            hw_raw = teacher_weight.index_select(0, h_ids)
            hw_dep = (
                (hw_raw.to(dtype=torch.float64) - mu_f64.unsqueeze(0)).to(dtype=dep_dt)
                if plan.input_mean
                else hw_raw.to(dtype=dep_dt)
            )
        else:
            hw_dep = torch.zeros((0, plan.hidden_size), device=dev, dtype=dep_dt)
        all_ok = all_ok & torch.isfinite(hw_dep).all()
        head_w_list.append(hw_dep)

    nonempty_tails = [t_ids for t_ids in tail_ids_list if int(t_ids.numel()) > 0]
    shared_b_dep: torch.Tensor | None = None
    if plan.shared_tail_basis:
        r_max = plan.shared_basis_rank
        if nonempty_tails and r_max > 0:
            all_t_ids = torch.cat(nonempty_tails, dim=0)
            e_all_centered = teacher_weight.index_select(0, all_t_ids).to(dtype=torch.float64)
            if plan.input_mean:
                e_all_centered = e_all_centered - mu_f64.unsqueeze(0)
            w_all_t = a_mix.index_select(0, all_t_ids)
            svd_sh = fit_cluster_weighted_svd_v80(
                e_all_centered,
                w_all_t,
                r_mat,
                r_inv,
                r_max,
                row_tile_size=cfg.vocab_chunk_size,
                n_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol,
                orth_tol=cfg.eig_orth_tol,
            )
            shared_b_dep = svd_sh["b"].to(dtype=dep_dt)
            u_all_dep = svd_sh["u"].to(dtype=dep_dt)
            all_ok = all_ok & svd_sh["ok"] & torch.isfinite(shared_b_dep).all() & torch.isfinite(u_all_dep).all()
            sh_q = svd_sh["q_full"]
            sh_ev = svd_sh["evals"]
        else:
            shared_b_dep = torch.zeros((plan.hidden_size, r_max), device=dev, dtype=dep_dt)
            u_all_dep = torch.zeros((0, r_max), device=dev, dtype=dep_dt)
            sh_q = torch.eye(plan.hidden_size, device=dev, dtype=torch.float64)
            sh_ev = torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64)

        offset = 0
        for c in range(c_cnt):
            t_c = plan.tail_sizes[c]
            r_c = plan.tied_ranks[c]
            u_c = plan.residual_ranks[c]
            t_ids = tail_ids_list[c]
            if t_c > 0:
                u_dep = (
                    u_all_dep[offset : offset + t_c, :r_c].contiguous()
                    if r_c > 0
                    else torch.zeros((t_c, 0), device=dev, dtype=dep_dt)
                )
                offset += t_c
                b_c_view = shared_b_dep[:, :r_c]
                e_tail = teacher_weight.index_select(0, t_ids)
                if u_c > 0:
                    w_out_tail = a_out_mix.index_select(0, t_ids)
                    e_tail_for_res = (
                        (e_tail.to(dtype=torch.float64) - mu_f64.unsqueeze(0)) if plan.input_mean else e_tail
                    )
                    res_c = fit_cluster_semitied_residuals_v80(
                        e_tail_for_res,
                        u_dep,
                        b_c_view,
                        w_out_tail,
                        r_mat,
                        r_inv,
                        u_c,
                        row_tile_size=cfg.vocab_chunk_size,
                        n_sweeps=cfg.jacobi_sweeps,
                        residual_tol=cfg.eig_residual_tol,
                        orth_tol=cfg.eig_orth_tol,
                    )
                    ra_dep = res_c["a"].to(dtype=dep_dt)
                    rd_dep = res_c["d"].to(dtype=dep_dt)
                    all_ok = all_ok & res_c["ok"] & torch.isfinite(ra_dep).all() & torch.isfinite(rd_dep).all()
                else:
                    ra_dep = torch.zeros((t_c, 0), device=dev, dtype=dep_dt)
                    rd_dep = torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt)
                ts_dep, ts_ok = _fit_tail_scale_c(
                    e_tail, u_dep, b_c_view, ra_dep, rd_dep,
                    plan=plan, cfg=cfg, mu_f64=mu_f64, r_mat=r_mat, dev=dev, dep_dt=dep_dt,
                )
                all_ok = all_ok & ts_ok
                u_list.append(u_dep)
                b_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                res_a_list.append(ra_dep)
                res_d_list.append(rd_dep)
                ts_list.append(ts_dep)
                q_bases.append(sh_q)
                evals_list.append(sh_ev)
            else:
                u_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                b_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                res_a_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                res_d_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                ts_list.append(torch.ones((0,), device=dev, dtype=dep_dt))
                q_bases.append(torch.eye(plan.hidden_size, device=dev, dtype=torch.float64))
                evals_list.append(torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64))
    else:
        for c in range(c_cnt):
            t_c = plan.tail_sizes[c]
            r_c = plan.tied_ranks[c]
            u_c = plan.residual_ranks[c]
            t_ids = tail_ids_list[c]
            if t_c > 0:
                e_tail = teacher_weight.index_select(0, t_ids)
                e_tail_c = (e_tail.to(dtype=torch.float64) - mu_f64.unsqueeze(0)) if plan.input_mean else e_tail
                w_tail = a_mix.index_select(0, t_ids)
                svd_c = fit_cluster_weighted_svd_v80(
                    e_tail_c,
                    w_tail,
                    r_mat,
                    r_inv,
                    r_c,
                    row_tile_size=cfg.vocab_chunk_size,
                    n_sweeps=cfg.jacobi_sweeps,
                    residual_tol=cfg.eig_residual_tol,
                    orth_tol=cfg.eig_orth_tol,
                )
                u_dep = svd_c["u"].to(dtype=dep_dt)
                b_dep = svd_c["b"].to(dtype=dep_dt)
                emb_fin = _check_deployed_tail_embed_finite_v80(u_dep, b_dep, cfg.vocab_chunk_size)
                all_ok = all_ok & svd_c["ok"] & emb_fin
                u_list.append(u_dep)
                b_list.append(b_dep)
                q_bases.append(svd_c["q_full"])
                evals_list.append(svd_c["evals"])

                if u_c > 0:
                    w_out_tail = a_out_mix.index_select(0, t_ids)
                    res_c = fit_cluster_semitied_residuals_v80(
                        e_tail_c,
                        u_dep,
                        b_dep,
                        w_out_tail,
                        r_mat,
                        r_inv,
                        u_c,
                        row_tile_size=cfg.vocab_chunk_size,
                        n_sweeps=cfg.jacobi_sweeps,
                        residual_tol=cfg.eig_residual_tol,
                        orth_tol=cfg.eig_orth_tol,
                    )
                    ra_dep = res_c["a"].to(dtype=dep_dt)
                    rd_dep = res_c["d"].to(dtype=dep_dt)
                    all_ok = all_ok & res_c["ok"] & torch.isfinite(ra_dep).all() & torch.isfinite(rd_dep).all()
                else:
                    ra_dep = torch.zeros((t_c, 0), device=dev, dtype=dep_dt)
                    rd_dep = torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt)
                ts_dep, ts_ok = _fit_tail_scale_c(
                    e_tail, u_dep, b_dep, ra_dep, rd_dep,
                    plan=plan, cfg=cfg, mu_f64=mu_f64, r_mat=r_mat, dev=dev, dep_dt=dep_dt,
                )
                all_ok = all_ok & ts_ok
                res_a_list.append(ra_dep)
                res_d_list.append(rd_dep)
                ts_list.append(ts_dep)
            else:
                u_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                b_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                res_a_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                res_d_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                ts_list.append(torch.ones((0,), device=dev, dtype=dep_dt))
                q_bases.append(torch.eye(plan.hidden_size, device=dev, dtype=torch.float64))
                evals_list.append(torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64))

    vocab_mod = StratifiedMultiSubspaceVocabV80(plan, head_ids_list, tail_ids_list, device=dev, dtype=dep_dt)
    if vocab_mod.shared_tail_b is not None and shared_b_dep is not None:
        vocab_mod.shared_tail_b.copy_(shared_b_dep)
    if vocab_mod.input_mean_vec is not None and mu_dep is not None:
        vocab_mod.input_mean_vec.copy_(mu_dep)
    for c in range(c_cnt):
        vocab_mod.head_weights[c].copy_(head_w_list[c])
        vocab_mod.tail_u[c].copy_(u_list[c])
        vocab_mod.tail_b[c].copy_(b_list[c])
        vocab_mod.res_a[c].copy_(res_a_list[c])
        vocab_mod.res_d[c].copy_(res_d_list[c])
        if int(vocab_mod.tail_scale[c].numel()) > 0:
            vocab_mod.tail_scale[c].copy_(ts_list[c])

    all_ok = all_ok & vocab_mod.verify_deployed_parameters_finite_device(cfg.vocab_chunk_size)
    if vocab_mod.shared_tail_b is not None:
        vocab_mod.shared_tail_b.copy_(
            torch.where(all_ok, vocab_mod.shared_tail_b.detach(), torch.zeros_like(vocab_mod.shared_tail_b))
        )
    if vocab_mod.input_mean_vec is not None:
        vocab_mod.input_mean_vec.copy_(
            torch.where(all_ok, vocab_mod.input_mean_vec.detach(), torch.zeros_like(vocab_mod.input_mean_vec))
        )
    for c in range(c_cnt):
        vocab_mod.head_weights[c].copy_(
            torch.where(all_ok, vocab_mod.head_weights[c].detach(), torch.zeros_like(vocab_mod.head_weights[c]))
        )
        vocab_mod.tail_u[c].copy_(
            torch.where(all_ok, vocab_mod.tail_u[c].detach(), torch.zeros_like(vocab_mod.tail_u[c]))
        )
        vocab_mod.tail_b[c].copy_(
            torch.where(all_ok, vocab_mod.tail_b[c].detach(), torch.zeros_like(vocab_mod.tail_b[c]))
        )
        vocab_mod.res_a[c].copy_(
            torch.where(all_ok, vocab_mod.res_a[c].detach(), torch.zeros_like(vocab_mod.res_a[c]))
        )
        vocab_mod.res_d[c].copy_(
            torch.where(all_ok, vocab_mod.res_d[c].detach(), torch.zeros_like(vocab_mod.res_d[c]))
        )
        if int(vocab_mod.tail_scale[c].numel()) > 0:
            vocab_mod.tail_scale[c].copy_(
                torch.where(all_ok, vocab_mod.tail_scale[c].detach(), torch.ones_like(vocab_mod.tail_scale[c]))
            )

    if vocab_mod.parameter_count() != plan.vocab_params:
        raise RuntimeError(
            f"Deployed parameter count {vocab_mod.parameter_count()} != plan.vocab_params {plan.vocab_params}"
        )
    return {
        "vocab": vocab_mod,
        "plan": plan,
        "cluster_q_bases": q_bases,
        "cluster_evals": evals_list,
        "domain_weights": w_dom,
        "ok": all_ok,
    }
