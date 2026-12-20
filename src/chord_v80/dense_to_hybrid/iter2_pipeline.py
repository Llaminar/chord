# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""End-to-end Iteration-2 Dense-to-Hybrid pipeline (diverse cal + cumulant + het DP + 2-stage ridge)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from chord_v80.dense_to_hybrid.design_d_cal import (
    ITER2_BETA0_GRID,
    ITER2_DECAY_GRID,
    ITER2_GAMMA_EXTRA_GRID,
    select_design_d_params_for_grid_v80,
)
from chord_v80.dense_to_hybrid.het_window_dp import build_iter2_track_routing_plan_v80
from chord_v80.dense_to_hybrid.hf_wrapper import (
    _extract_model_final_hidden_v80,
    _extract_model_pre_and_post_norm_hidden_v80,
    _resolve_hf_layers_v80,
    patch_hf_model_dense_to_hybrid_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
)
from chord_v80.dense_to_hybrid.iter2_cal_bank import (
    build_diverse_disjoint_calibration_batches_v80,
    calibrate_iter2_design_d_bank_v80,
    verify_batch_disjointness_v80,
)
from chord_v80.dense_to_hybrid.iter2_ledgers import (
    ITER2_CANDIDATE_WINDOWS,
    Iter2TrackSpecV80,
    build_iter2_preregistered_tracks_v80,
    iter2_exact_streaming_cache_ledger_v80,
)
from chord_v80.dense_to_hybrid.kl_interactions import streamed_terminal_kl_from_hidden_v80
from chord_v80.dense_to_hybrid.ledgers import DenseToHybridRecipeConfigV80, GroupRoutingSpecV80
from chord_v80.dense_to_hybrid.post_conversion import streamed_terminal_rmsnorm_newton_cg_v80
from chord_v80.dense_to_hybrid.retrieval_eval import (
    build_multi_depth_retrieval_probe_batch_v80,
    evaluate_protected_em_gpu_v80,
    evaluate_protected_retrieval_em_v80,
)
from chord_v80.dense_to_hybrid.seq_ridge import (
    capture_teacher_layer_targets_v80,
    restore_two_stage_ridge_weights_v80,
    run_sequential_two_stage_protected_ridge_v80,
    snapshot_two_stage_ridge_weights_v80,
)
from chord_v80.dense_to_hybrid.validators import (
    _import_sibling_module,
    _validate_int_strict,
    _validate_seed_strict,
    assert_strict_rfc8259_json_v80,
)


@torch.no_grad()
def run_iter2_dense_to_hybrid_pipeline_v80(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_name: str,
    dev: torch.device,
    run_dtype: torch.dtype,
    gpu_name: str,
    cc_str: str,
    seqlen_cal: int = 256,
    seqlen_eval: int = 512,
    target_cache_seqlen: int = 8192,
    candidate_windows: Sequence[int] = ITER2_CANDIDATE_WINDOWS,
    write_rank: int = 3,
    decay_grid: Sequence[float] = ITER2_DECAY_GRID,
    beta0_grid: Sequence[float] = ITER2_BETA0_GRID,
    gamma_extra_grid: Sequence[float] = ITER2_GAMMA_EXTRA_GRID,
    cal_train_texts: Sequence[str] | None = None,
    cal_val_texts: Sequence[str] | None = None,
    tracks: Sequence[Iter2TrackSpecV80] | None = None,
    apply_sequential_ridge: bool = True,
    apply_rmsnorm_newton: bool = True,
    seed: int = 20261219,
    synthetic_verification_only: bool = False,
) -> dict[str, Any]:
    """Complete Iteration-2 Dense-to-Hybrid pipeline across all 5 preregistered ``O(1)`` tracks."""
    eval73 = _import_sibling_module("eval_suite_v73")
    seed_i = _validate_seed_strict(seed, "seed")
    cfg = DenseToHybridRecipeConfigV80(deployment_regime="adaptive_bounded", seed=seed_i)
    cand_w = tuple(_validate_int_strict(w, "candidate_window", min_val=0) for w in candidate_windows)

    eval_batch = build_multi_depth_retrieval_probe_batch_v80(
        tokenizer, seqlen_diag=seqlen_eval, seed=seed_i + 101, device=dev
    )
    eval_ids = eval_batch["input_ids"]
    eval_prot_mask = eval_batch["protected_token_mask"]

    cal_batches = build_diverse_disjoint_calibration_batches_v80(
        tokenizer,
        seqlen_cal=seqlen_cal,
        cal_train_texts=cal_train_texts,
        cal_val_texts=cal_val_texts,
        forbidden_eval_ids=(eval_ids,),
        seed=seed_i,
        device=dev,
    )
    cal_train_ids = cal_batches["cal_train_ids"]
    cal_val_ids = cal_batches["cal_val_ids"]
    prot_val_ids = cal_batches["prot_val_ids"]
    prot_pred_mask = cal_batches["prot_pred_mask"]
    verify_batch_disjointness_v80(
        {"cal_train": cal_train_ids, "cal_val": cal_val_ids, "prot_val": prot_val_ids, "eval": eval_ids}
    )

    text_mod, layers = _resolve_hf_layers_v80(model)
    n_layers = len(layers)
    a0 = getattr(layers[0].self_attn, "orig_attn", layers[0].self_attn)
    head_dim = int(getattr(a0, "head_dim", int(a0.q_proj.out_features) // int(getattr(a0, "num_heads", 1))))
    n_kv_heads = int(a0.k_proj.out_features) // head_dim
    lm_head_w = model.get_output_embeddings().weight.detach()
    norm_mod = getattr(text_mod, "norm", None)

    # Tiled exact teacher captures (`B12`: ZERO [B,H,T,T] allocation).
    t_train_targets, h_teacher_train = capture_teacher_layer_targets_v80(
        model, cal_train_ids, query_tile=cfg.query_tile
    )
    t_val_targets, h_teacher_val = capture_teacher_layer_targets_v80(
        model, cal_val_ids, query_tile=cfg.query_tile
    )
    t_prot_targets, h_teacher_prot = capture_teacher_layer_targets_v80(
        model, prot_val_ids, token_mask=prot_pred_mask, query_tile=cfg.query_tile
    )
    ex_spec = GroupRoutingSpecV80(
        op_mode="exact",
        window_size=cfg.adaptive_window,
        sink_tokens=cfg.sink_tokens,
        page_size=cfg.page_size,
        rotary_dim=head_dim,
    )
    patch_hf_model_dense_to_hybrid_v80(
        model, [[ex_spec for _ in range(n_kv_heads)] for _ in range(n_layers)], query_tile=cfg.query_tile
    )
    try:
        h_teacher_eval = _extract_model_final_hidden_v80(model, eval_ids)
        teacher_eval_em = evaluate_protected_retrieval_em_v80(
            model, eval_ids, eval_prot_mask, h_teacher=h_teacher_eval, vocab_chunk_size=cfg.vocab_chunk_size
        )
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)

    track_specs = (
        tuple(tracks)
        if tracks is not None
        else build_iter2_preregistered_tracks_v80(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            candidate_windows=cand_w,
            write_rank=write_rank,
            include_trace_cumulant=True,
        )
    )

    # Calibrate banks strictly matching each track's include_trace_cumulant flag (`B03`).
    banks_by_tau: dict[bool, dict[str, Any]] = {}
    for inc_tau in sorted({bool(tr.include_trace_cumulant) for tr in track_specs}):
        banks_by_tau[inc_tau] = calibrate_iter2_design_d_bank_v80(
            model,
            cal_train_ids,
            cal_val_ids,
            cfg,
            prot_val_ids=prot_val_ids,
            prot_pred_mask=prot_pred_mask,
            candidate_windows=cand_w,
            write_rank=write_rank,
            decay_grid=decay_grid,
            beta0_grid=beta0_grid,
            gamma_extra_grid=gamma_extra_grid,
            rho_weighted=True,
            include_trace_cumulant=inc_tau,
        )
    primary_bank = banks_by_tau[True] if True in banks_by_tau else next(iter(banks_by_tau.values()))

    track_results: list[dict[str, Any]] = []
    base_weights = snapshot_two_stage_ridge_weights_v80(model)
    base_norm_w = norm_mod.weight.detach().clone() if (norm_mod is not None and hasattr(norm_mod, "weight")) else None

    for tr in track_specs:
        bank = banks_by_tau[bool(tr.include_trace_cumulant)]
        plan = build_iter2_track_routing_plan_v80(
            bank["window_kl_table"],
            bank["window_ret_table"],
            cand_w,
            tr,
            risk_site_indices=bank["risk_site_indices"],
            interaction_matrix=bank["interaction_matrix"],
            head_dim=head_dim,
            seqlen_ref=target_cache_seqlen,
            cfg=cfg,
            exact_window_sum=True,
        )
        if not plan["feasible"] or plan["routing_grid"] is None:
            track_results.append({"track_name": tr.name, "feasible": False, "reason": plan.get("reason", "infeasible")})
            continue

        grid = plan["routing_grid"]
        cal_for_grid = select_design_d_params_for_grid_v80(grid, bank["calibrated_by_window"])
        patch_hf_model_dense_to_hybrid_v80(model, grid, layer_design_d_params=cal_for_grid, query_tile=cfg.query_tile)
        try:
            h_eval_s1 = _extract_model_final_hidden_v80(model, eval_ids)
            kl_eval_s1_t, _ = streamed_terminal_kl_from_hidden_v80(
                h_teacher_eval, h_eval_s1, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
            )
            em_eval_s1 = evaluate_protected_retrieval_em_v80(
                model, eval_ids, eval_prot_mask, h_teacher=h_teacher_eval, vocab_chunk_size=cfg.vocab_chunk_size
            )
            step1_rec = {"eval_kl": float(kl_eval_s1_t.item()), "eval_retrieval": em_eval_s1}

            ridge_rec: dict[str, Any] = {"executed": False}
            if apply_sequential_ridge:
                ridge_rec = run_sequential_two_stage_protected_ridge_v80(
                    model,
                    cal_train_ids,
                    cal_val_ids,
                    teacher_train_targets=t_train_targets,
                    teacher_val_targets=t_val_targets,
                    h_teacher_val=h_teacher_val,
                    prot_val_ids=prot_val_ids,
                    prot_pred_mask=prot_pred_mask,
                    teacher_prot_targets=t_prot_targets,
                    h_teacher_prot=h_teacher_prot,
                    vocab_chunk_size=cfg.vocab_chunk_size,
                )

            # Disjoint terminal Newton-CG: fit on cal_train, gate on disjoint cal_val + prot_val (`B06`+`B09`).
            newton_rec: dict[str, Any] = {"executed": False}
            if apply_rmsnorm_newton and norm_mod is not None and hasattr(norm_mod, "weight"):
                g_before = norm_mod.weight.detach().clone()
                h_pre_tr, _ = _extract_model_pre_and_post_norm_hidden_v80(model, cal_train_ids)
                h_val_nb = _extract_model_final_hidden_v80(model, cal_val_ids)
                kl_nb_t, _ = streamed_terminal_kl_from_hidden_v80(
                    h_teacher_val, h_val_nb, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
                )
                ptok_b, pspan_b, pkl_b = evaluate_protected_em_gpu_v80(
                    model, prot_val_ids, prot_pred_mask, h_teacher=h_teacher_prot, vocab_chunk_size=cfg.vocab_chunk_size
                )
                g_opt, _, _, acc_n = streamed_terminal_rmsnorm_newton_cg_v80(
                    h_teacher_train,
                    h_pre_tr,
                    g_before,
                    lm_head_w,
                    rmsnorm_eps=float(getattr(norm_mod, "variance_epsilon", 1e-6)),
                    newton_steps=2,
                    cg_iters=8,
                    vocab_chunk_size=cfg.vocab_chunk_size,
                )
                norm_mod.weight.data.copy_(g_opt)
                h_val_na = _extract_model_final_hidden_v80(model, cal_val_ids)
                kl_na_t, _ = streamed_terminal_kl_from_hidden_v80(
                    h_teacher_val, h_val_na, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
                )
                ptok_a, pspan_a, pkl_a = evaluate_protected_em_gpu_v80(
                    model, prot_val_ids, prot_pred_mask, h_teacher=h_teacher_prot, vocab_chunk_size=cfg.vocab_chunk_size
                )
                kl_nb_f, kl_na_f = float(kl_nb_t.item()), float(kl_na_t.item())
                pkl_b_f, pkl_a_f = float(pkl_b.item()), float(pkl_a.item())
                n_acc = (
                    bool(acc_n.item())
                    and math.isfinite(kl_na_f)
                    and (kl_na_f < kl_nb_f)
                    and math.isfinite(pkl_a_f)
                    and (pkl_a_f <= pkl_b_f)
                    and (float(pspan_a.item()) >= float(pspan_b.item()))
                    and (float(ptok_a.item()) >= float(ptok_b.item()))
                )
                norm_mod.weight.data.copy_(g_opt if n_acc else g_before)
                newton_rec = {
                    "executed": True,
                    "accepted": n_acc,
                    "cal_val_kl_before": kl_nb_f,
                    "cal_val_kl_after": kl_na_f if n_acc else kl_nb_f,
                    "protected_kl_before": pkl_b_f,
                    "protected_kl_after": pkl_a_f if n_acc else pkl_b_f,
                    "protected_span_em_before": float(pspan_b.item()),
                    "protected_span_em_after": float(pspan_a.item()) if n_acc else float(pspan_b.item()),
                }

            h_eval_s2 = _extract_model_final_hidden_v80(model, eval_ids)
            kl_eval_s2_t, _ = streamed_terminal_kl_from_hidden_v80(
                h_teacher_eval, h_eval_s2, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
            )
            em_eval_s2 = evaluate_protected_retrieval_em_v80(
                model, eval_ids, eval_prot_mask, h_teacher=h_teacher_eval, vocab_chunk_size=cfg.vocab_chunk_size
            )
            step2_rec = {
                "eval_kl": float(kl_eval_s2_t.item()),
                "eval_retrieval": em_eval_s2,
                "sequential_two_stage_ridge": ridge_rec,
                "terminal_rmsnorm_newton_cg": newton_rec,
            }

            plan_export = {k: v for k, v in plan.items() if k != "routing_grid"}
            track_results.append(
                {
                    "track_name": tr.name,
                    "feasible": True,
                    "plan": plan_export,
                    "ablation_step1_no_ridge": step1_rec,
                    "ablation_step2_ridge_plus_newton": step2_rec,
                }
            )
        finally:
            restore_two_stage_ridge_weights_v80(model, base_weights)
            if norm_mod is not None and base_norm_w is not None:
                norm_mod.weight.data.copy_(base_norm_w)
            unpatch_hf_model_dense_to_hybrid_v80(model)

    prov = eval73.build_provenance_metadata(
        device=str(dev),
        datasets=[
            {
                "name": f"iter2_diverse_disjoint_cal_{cal_batches['prose_source']}",
                "split": "train_val",
                "domain": "prose_plus_retrieval",
                "token_count": int(cal_train_ids.numel() + cal_val_ids.numel()),
                "n_docs": int(cal_train_ids.size(0) + cal_val_ids.size(0)),
            },
            {
                "name": "multi_depth_niah_distractor_induction_eval",
                "split": "eval",
                "domain": "retrieval",
                "token_count": int(eval_ids.numel()),
                "n_docs": int(eval_ids.size(0)),
            },
        ],
        teacher_config={"model_name": model_name, "dtype": str(run_dtype)},
        student_config={
            "iteration": 2,
            "write_rank": write_rank,
            "candidate_windows": list(cand_w),
            "include_trace_cumulant": True,
            "rho_weighted_ols": True,
            "config_hash": cfg.config_hash(),
        },
        seeds={"main": seed_i},
        notes={"live_gpu_run": not synthetic_verification_only, "gpu_name": gpu_name, "compute_capability": cc_str},
    )
    report: dict[str, Any] = {
        "schema_version": "chord_v80_dense_to_hybrid_iter2_v1",
        "synthetic_verification_only": synthetic_verification_only,
        "provenance": prov,
        "model_geometry": {"n_layers": n_layers, "n_kv_heads": n_kv_heads, "head_dim": head_dim},
        "teacher_eval_retrieval": teacher_eval_em,
        "risk_sites": primary_bank["risk_site_coords"],
        "tracks": track_results,
        "iter2_cache_ledger": iter2_exact_streaming_cache_ledger_v80(
            target_cache_seqlen,
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            include_trace_cumulant=True,
        ),
    }
    assert_strict_rfc8259_json_v80(report)
    eval73.assert_strict_rfc8259_json(report)
    return report
