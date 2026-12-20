# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""End-to-end HF Dense-to-Hybrid diagnostic + split + pairwise DP + protected EM + Newton-CG pipeline."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn

from chord_v80.dense_to_hybrid.bellman import gpu_pairwise_interaction_bellman_dp_v80
from chord_v80.dense_to_hybrid.design_d_cal import select_design_d_params_for_grid_v80
from chord_v80.dense_to_hybrid.diagnostics import (
    run_frozen_mixer_counterfactuals_v80,
    run_three_probe_diagnostic_suite_v80,
)
from chord_v80.dense_to_hybrid.hf_wrapper import (
    _extract_model_pre_and_post_norm_hidden_v80,
    _resolve_hf_layers_v80,
    patch_hf_model_dense_to_hybrid_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
)
from chord_v80.dense_to_hybrid.kl_interactions import streamed_terminal_kl_from_hidden_v80
from chord_v80.dense_to_hybrid.ledgers import (
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    exact_streaming_cache_ledger_v80,
    qwen25_0p5b_parameter_ledger_v80,
)
from chord_v80.dense_to_hybrid.post_conversion import streamed_terminal_rmsnorm_newton_cg_v80
from chord_v80.dense_to_hybrid.retrieval_eval import (
    build_multi_depth_retrieval_probe_batch_v80,
    evaluate_protected_retrieval_em_v80,
)
from chord_v80.dense_to_hybrid.split_planner import build_matched_byte_split_plan_v80
from chord_v80.dense_to_hybrid.validators import (
    DeploymentRegimeV80,
    GroupOperatorModeV80,
    _import_sibling_module,
    _validate_seed_strict,
    assert_strict_rfc8259_json_v80,
)


@torch.no_grad()
def _run_hf_dense_to_hybrid_pipeline_v80(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_name: str,
    dev: torch.device,
    run_dtype: torch.dtype,
    gpu_name: str,
    cc_str: str,
    deployment_regime: DeploymentRegimeV80 = "static_frontier",
    n_retained_groups: int = 12,
    seqlen_diag: int = 512,
    target_cache_seqlen: int = 8192,
    seed: int = 20261219,
    synthetic_verification_only: bool = False,
) -> dict[str, Any]:
    """Full end-to-end Dense-to-Hybrid diagnostic + calibrated split + pairwise DP + protected EM + Newton-CG."""
    eval73 = _import_sibling_module("eval_suite_v73")
    seed_i = _validate_seed_strict(seed, "seed")
    cfg = DenseToHybridRecipeConfigV80(deployment_regime=deployment_regime, seed=seed_i)

    probe_batch = build_multi_depth_retrieval_probe_batch_v80(
        tokenizer, seqlen_diag=seqlen_diag, seed=seed_i, device=dev
    )
    val_ids = probe_batch["input_ids"]
    ans_src_m = probe_batch["answer_source_mask"]
    dist_m = probe_batch["distractor_mask"]
    ind_m = probe_batch["induction_mask"]
    ind_ctrl_m = probe_batch["induction_control_mask"]
    prot_m = probe_batch["protected_token_mask"]
    prot_pred_m = probe_batch["protected_pred_mask"]

    diag = run_three_probe_diagnostic_suite_v80(
        model,
        val_ids,
        cfg,
        answer_source_mask=ans_src_m,
        distractor_mask=dist_m,
        induction_mask=ind_m,
        induction_control_mask=ind_ctrl_m,
        protected_token_mask=prot_m,
        probe_w26=True,
        calibrate_design_d=True,
    )
    dev_bundle = diag["_device_bundle"]
    actual_head_dim = int(diag["head_dim"])
    n_layers_m = int(diag["n_layers_probed"])
    n_kv_m = int(diag["n_kv_heads"])
    n_sites_m = n_layers_m * n_kv_m
    n_ret_eff = min(n_retained_groups, n_sites_m)
    n_w26_eff = min(6, max(0, n_sites_m - n_ret_eff))

    retained_mode: GroupOperatorModeV80 = (
        "static_dyadic"
        if deployment_regime == "static_frontier"
        else ("adaptive_full" if deployment_regime == "adaptive_full" else "adaptive_bounded")
    )
    split = build_matched_byte_split_plan_v80(
        dev_bundle["single_group_kl_t"],
        dev_bundle["single_group_prot_kl_t"],
        single_group_kl_w26=dev_bundle["single_group_kl_w26_t"],
        single_group_ret_w26=dev_bundle["single_group_prot_kl_w26_t"],
        n_retained_groups=n_ret_eff,
        retained_mode=retained_mode,
        seqlen=target_cache_seqlen,
        converted_window=32,
        n_w26_groups=n_w26_eff,
        head_dim=actual_head_dim,
        cfg=cfg,
        device=dev,
    )
    if not split["bellman_feasible"] or split["routing_grid"] is None:
        raise RuntimeError("Certified equal-byte split plan was infeasible — failing closed before patching (`B07`).")

    risk_sites = diag["probe3_top_risk_sites"]
    w_pi = min(8, len(risk_sites))
    risk_idx_tup = tuple(int(r["site_index"]) for r in risk_sites[:w_pi])
    i_mat_sub = dev_bundle["i_mat_t"][:w_pi, :w_pi]
    pi_site_cost = (
        cfg.price_kl * dev_bundle["single_group_kl_t"].reshape(n_sites_m)
        + cfg.price_retrieval * dev_bundle["single_group_prot_kl_t"].reshape(n_sites_m)
    )
    pi_cost_t = torch.stack((pi_site_cost, torch.zeros((n_sites_m,), device=dev, dtype=torch.float64)), dim=1)
    pi_bins_t = torch.stack(
        (
            torch.zeros((n_sites_m,), device=dev, dtype=torch.int64),
            torch.ones((n_sites_m,), device=dev, dtype=torch.int64),
        ),
        dim=1,
    )
    pi_feas, pi_acts, pi_opt = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost_t,
        pi_bins_t,
        torch.ones((n_sites_m, 2), dtype=torch.bool, device=dev),
        n_ret_eff,
        risk_idx_tup,
        i_mat_sub,
        exact_budget_bin=True,
    )

    h_teacher = dev_bundle["h_teacher"]
    lm_head_w = model.get_output_embeddings().weight.detach()
    exact_grid_all = [
        [
            GroupRoutingSpecV80(
                op_mode="exact",
                window_size=cfg.adaptive_window,
                sink_tokens=cfg.sink_tokens,
                page_size=cfg.page_size,
                rotary_dim=actual_head_dim,
            )
            for _ in range(n_kv_m)
        ]
        for _ in range(n_layers_m)
    ]
    patch_hf_model_dense_to_hybrid_v80(model, exact_grid_all, query_tile=cfg.query_tile)
    try:
        teacher_em = evaluate_protected_retrieval_em_v80(
            model, val_ids, prot_m, h_teacher=h_teacher, vocab_chunk_size=cfg.vocab_chunk_size
        )
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)

    cal_by_win = diag.get("calibrated_design_d_params_by_window")
    cal_for_split = select_design_d_params_for_grid_v80(split["routing_grid"], cal_by_win)
    patch_hf_model_dense_to_hybrid_v80(
        model, split["routing_grid"], layer_design_d_params=cal_for_split, query_tile=cfg.query_tile
    )
    try:
        h_pre_split, h_split = _extract_model_pre_and_post_norm_hidden_v80(model, val_ids)
        kl_split, _ = streamed_terminal_kl_from_hidden_v80(
            h_teacher, h_split, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
        )
        split_kl_val = float(kl_split.item())
        split_em = evaluate_protected_retrieval_em_v80(
            model, val_ids, prot_m, h_teacher=h_teacher, vocab_chunk_size=cfg.vocab_chunk_size
        )

        text_mod, _ = _resolve_hf_layers_v80(model)
        norm_mod = getattr(text_mod, "norm", None)
        newton_summary: dict[str, Any] = {"executed": False}
        if norm_mod is not None and hasattr(norm_mod, "weight"):
            g_orig = norm_mod.weight.detach().clone()
            pred_w_flat = prot_pred_m.reshape(-1).to(device=dev, dtype=torch.float64)
            g_opt, _, _, acc_solver = streamed_terminal_rmsnorm_newton_cg_v80(
                h_teacher,
                h_pre_split,
                g_orig,
                lm_head_w,
                rmsnorm_eps=float(getattr(norm_mod, "variance_epsilon", 1e-6)),
                newton_steps=2,
                cg_iters=8,
                vocab_chunk_size=cfg.vocab_chunk_size,
                protected_token_mask=pred_w_flat,
            )
            h_dep_before = norm_mod(
                h_pre_split.view(int(val_ids.size(0)), int(val_ids.size(1)), -1)
            ).reshape(-1, int(h_pre_split.size(-1)))
            kl_dep_b, klt_dep_b = streamed_terminal_kl_from_hidden_v80(
                h_teacher, h_dep_before, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
            )
            prot_dep_b = float(((klt_dep_b * pred_w_flat).sum() / pred_w_flat.sum().clamp_min(1e-30)).item())
            try:
                norm_mod.weight.data.copy_(g_opt)
                h_dep_after = norm_mod(
                    h_pre_split.view(int(val_ids.size(0)), int(val_ids.size(1)), -1)
                ).reshape(-1, int(h_pre_split.size(-1)))
                kl_dep_a, klt_dep_a = streamed_terminal_kl_from_hidden_v80(
                    h_teacher, h_dep_after, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
                )
                prot_dep_a = float(((klt_dep_a * pred_w_flat).sum() / pred_w_flat.sum().clamp_min(1e-30)).item())
            finally:
                norm_mod.weight.data.copy_(g_orig)
            kl_b_f, kl_a_f = float(kl_dep_b.item()), float(kl_dep_a.item())
            dep_accepted = (
                bool(acc_solver.item())
                and math.isfinite(kl_a_f)
                and (kl_a_f < kl_b_f)
                and math.isfinite(prot_dep_a)
                and (prot_dep_a <= prot_dep_b)
            )
            newton_summary = {
                "executed": True,
                "kl_before": kl_b_f,
                "kl_after": kl_a_f if dep_accepted else kl_b_f,
                "protected_kl_before": prot_dep_b,
                "protected_kl_after": prot_dep_a if dep_accepted else prot_dep_b,
                "accepted": dep_accepted,
            }
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)

    cf_arms = run_frozen_mixer_counterfactuals_v80(
        model,
        val_ids,
        split["retained_mask"],
        cfg,
        base_routing_grid=split["routing_grid"],
        layer_design_d_params=cal_for_split,
        h_teacher=h_teacher,
        head_dim=actual_head_dim,
        target_cache_seqlen=target_cache_seqlen,
    )

    prov = eval73.build_provenance_metadata(
        device=str(dev),
        datasets=[
            {
                "name": "multi_depth_niah_distractor_induction_probe",
                "split": "eval",
                "domain": "retrieval",
                "token_count": int(val_ids.numel()),
                "n_docs": int(val_ids.size(0)),
            }
        ],
        teacher_config={"model_name": model_name, "dtype": str(run_dtype)},
        student_config={
            "deployment_regime": deployment_regime,
            "n_retained_groups": n_ret_eff,
            "config_hash": cfg.config_hash(),
        },
        seeds={"main": seed_i},
        notes={"live_gpu_run": not synthetic_verification_only, "gpu_name": gpu_name, "compute_capability": cc_str},
    )
    diag_export = {
        k: v for k, v in diag.items() if k not in ("calibrated_design_d_params_by_window", "_device_bundle")
    }
    pi_feas_b = bool(pi_feas.item())
    pi_opt_f = float(pi_opt.item())
    report = {
        "schema_version": "chord_v80_dense_to_hybrid_live_v1",
        "synthetic_verification_only": synthetic_verification_only,
        "provenance": prov,
        "config": asdict(cfg),
        "diagnostics": diag_export,
        "equal_byte_split": {
            "retained_mode": retained_mode,
            "retained_mask": split["retained_mask"],
            "n_retained_groups": split["n_retained_groups"],
            "n_mixed_layers": split["n_mixed_layers"],
            "total_exact_bytes": split["total_exact_bytes"],
            "bellman_selected_bytes": split["bellman_selected_bytes"],
            "materialized_split_kl": split_kl_val,
            "bellman_feasible": split["bellman_feasible"],
            "bellman_certified_gap": split["bellman_certified_gap"],
        },
        "pairwise_interaction_dp": {
            "feasible": pi_feas_b,
            "optimal_scalar_cost": pi_opt_f if pi_feas_b and math.isfinite(pi_opt_f) else None,
            "n_retained_groups": int(pi_acts.sum().item()) if pi_feas_b else 0,
            "risk_sites_count": w_pi,
        },
        "protected_retrieval_eval": {
            "teacher": teacher_em,
            "equal_byte_split": split_em,
        },
        "post_conversion_rmsnorm_newton_cg": newton_summary,
        "frozen_mixer_counterfactuals": cf_arms,
        "parameter_ledger": qwen25_0p5b_parameter_ledger_v80(),
        "cache_ledger": exact_streaming_cache_ledger_v80(target_cache_seqlen),
    }
    assert_strict_rfc8259_json_v80(report)
    eval73.assert_strict_rfc8259_json(report)
    return report
