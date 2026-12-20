# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fail-closed staged-residency GPU-exclusive live HF discovery runner (zero functional_test access)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.skill_discovery.byte_align import align_packed_histories_v80, extract_token_raw_bytes_v80
from chord_v80.skill_discovery.config import (
    DEFAULT_NULL_SEEDS_V80,
    PRIMARY_DISCOVERY_ARMS_V80,
    DiscoveryConfigV80,
    select_priority_shedding_plan_v80,
    verify_ozaki_fp64_env_v80,
)
from chord_v80.skill_discovery.dev_manifest import ALLOWED_SPLIT_KEYS_V80, load_verified_dev_manifest_v80
from chord_v80.skill_discovery.discovery_pipeline import (
    classify_discovery_outcome_v80,
    compute_seven_arm_contrasts_v80,
    evaluate_preservation_gates_v80,
)
from chord_v80.skill_discovery.functional_transport import (
    build_donor_independent_zero_init_v80,
    build_matched_orthogonal_null_v80,
    cross_lora_subspace_baseline_v80,
    evaluate_alignment_heldout_v80,
    fit_rank_r_protected_projection_v80,
    fit_uncontaminated_alignment_v80,
)
from chord_v80.skill_discovery.hf_hooks import (
    capture_layer_site_io_v80,
    evaluate_dev_functional_tasks_v80,
    extract_hf_backbone_hidden_v80,
    forward_with_residual_injections_v80,
)
from chord_v80.skill_discovery.live_helpers import (
    build_aligned_gkd_batches_v80,
    build_flat_alignment_indices_v80,
    check_monitor_and_vram_budget_v80,
    compute_measured_layer_sim_v80,
    default_hf_model_loader_v80,
    eval_completion_nll_per_byte_v80,
    extract_completion_body_for_prompt_v80,
    gather_verified_byte_aligned_rows_tensor_v80,
    make_completion_training_batches_v80,
    pack_completion_masked_ids_v80,
    resolve_immutable_hf_revision_v80,
    summarize_gpu_monitor_samples_v80,
    task_to_prompt_completion_v80,
)
from chord_v80.skill_discovery.live_source_stage import (
    assemble_live_discovery_report_v80,
    eval_lean_bridge_observables_v80,
    run_source_stage_v80,
)
from chord_v80.skill_discovery.specialization import (
    compute_monotone_layer_map_v80,
    match_layers_monotone_dp_tensor_v80,
)
from chord_v80.skill_discovery.static_graph_engine import (
    chunked_completion_ce_loss_v80,
    train_skillpack_static_steps_v80,
)
from chord_v80.skill_discovery.synthetic_models import (
    attach_site_adapters_v80,
    detach_site_adapters_v80,
    discover_decoder_projections_v80,
    select_stratified_recipient_layers_v80,
)
from chord_v80.skill_discovery.triton_byte_gkd import (
    aggregate_chunked_byte_probs_v80,
    build_token_byte_bucket_map_v80,
    compute_byte_level_divergences_v80,
    compute_tiled_hidden_kl_v80,
)


def run_live_hf_discovery_v80(
    *,
    dev_manifest_path: str | Path,
    base_hf: str,
    coder_hf: str,
    recipient_hf: str,
    cfg: DiscoveryConfigV80,
    output_json: str | Path | None = None,
    expected_manifest_sha256: str | None = None,
    expected_content_hashes: Mapping[str, str] | None = None,
    model_loader: Callable[..., tuple[nn.Module, Any]] | None = None,
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None = None,
    model_revisions: Mapping[str, str] | None = None,
    allow_cpu_for_unit_test: bool = False,
    max_seq_len: int = 128,
    max_census_gram_dim: int = 2048,
    n_selected_sites: int = 4,
) -> dict[str, Any]:
    """Fail-closed staged-residency live NVIDIA L4 discovery runner (zero functional_test access)."""
    cfg.validate()
    if allow_cpu_for_unit_test and (model_loader is None or model_loader is default_hf_model_loader_v80):
        raise RuntimeError(
            "allow_cpu_for_unit_test=True requires an explicit synthetic model_loader "
            "(not default_hf_model_loader_v80, B26)"
        )
    if (not allow_cpu_for_unit_test) and (not torch.cuda.is_available()):
        raise RuntimeError(
            "Live HF skill discovery requires a CUDA GPU (AGENTS.md Rule 1: CPU live execution is prohibited)."
        )
    if not allow_cpu_for_unit_test:
        if not cfg.strict_dev_hash_check:
            raise ValueError("Live discovery requires strict_dev_hash_check=True (B02)")
        has_full_content = (
            expected_content_hashes is not None
            and set(expected_content_hashes.keys()) == ALLOWED_SPLIT_KEYS_V80
        )
        if expected_manifest_sha256 is None and not has_full_content:
            raise ValueError(
                "Live discovery requires independent expected_manifest_sha256 or COMPLETE "
                f"expected_content_hashes covering {sorted(ALLOWED_SPLIT_KEYS_V80)} (B01/B02)"
            )

    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    ozaki = verify_ozaki_fp64_env_v80(strict_import_order=True)
    if dev.type == "cuda" and not ozaki["ok"]:
        raise RuntimeError(f"Rule 5 Ozaki FP64 environment/ordering invalid on CUDA: {ozaki}")

    manifest = load_verified_dev_manifest_v80(
        dev_manifest_path,
        strict_archived_hashes=cfg.strict_dev_hash_check,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_content_hashes=expected_content_hashes,
    )
    if (not allow_cpu_for_unit_test) and (not bool(manifest["independently_authenticated"])):
        raise ValueError("Live discovery manifest failed independent authentication (B01/B02)")
    splits = manifest["splits"]
    revs: dict[str, str] = {}
    for k, mid in (("base", base_hf), ("coder", coder_hf), ("recipient", recipient_hf)):
        exp_r = model_revisions.get(k) if model_revisions is not None else None
        if model_loader is not None and exp_r is None:
            revs[k] = "0" * 40
        else:
            revs[k] = resolve_immutable_hf_revision_v80(mid, explicit_revision=exp_r)

    from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

    load_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    loader = model_loader if model_loader is not None else default_hf_model_loader_v80
    v_chunk = cfg.vocab_chunk_size
    t0 = time.perf_counter()

    with GPUMonitorThreadV80(
        interval_s=30.0, low_gpu_util_threshold_pct=cfg.low_gpu_util_threshold_pct, strict_stop_and_fix=True
    ) as monitor:
        def _poll_stop(step_i: int) -> None:
            if getattr(monitor, "stop_and_fix_triggered", False):
                raise RuntimeError(f"Rule 3 stop-and-fix triggered during inner loop (iter={step_i})")
            if float(time.perf_counter() - t0) > float(cfg.max_wall_sec):
                raise RuntimeError(f"Wall-clock budget {cfg.max_wall_sec}s exceeded during inner loop (iter={step_i})")

        src = run_source_stage_v80(
            loader=loader, base_hf=base_hf, coder_hf=coder_hf, revs=revs, splits=splits, cfg=cfg,
            dev=dev, load_dt=load_dt, max_seq_len=max_seq_len, max_census_gram_dim=max_census_gram_dim,
            monitor=monitor, sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=_poll_stop,
        )

        # Stage 2 residency: load Recipient ONLY (Base & Coder already unloaded!)
        t_rec_l = time.perf_counter()
        mod_recip, tok_rec = loader(recipient_hf, device=dev, dtype=load_dt, revision=revs["recipient"])
        mod_recip.eval()
        load_sec = src["load_src_sec"] + float(time.perf_counter() - t_rec_l)
        recip_info = discover_decoder_projections_v80(mod_recip)
        rec_lm_w, rec_lm_b = recip_info["lm_head"].weight, getattr(recip_info["lm_head"], "bias", None)
        n_rec_layers = int(recip_info["num_layers"])
        rec_layer_idxs = select_stratified_recipient_layers_v80(recip_info["sites"], n_selected_sites)
        layer_map = compute_monotone_layer_map_v80(src["n_src_layers"], n_rec_layers)
        raw_bytes_rec = extract_token_raw_bytes_v80(tok_rec, int(rec_lm_w.shape[0]))
        bkt_rec = build_token_byte_bucket_map_v80(tok_rec, int(rec_lm_w.shape[0]), device=dev)

        cal_rec_pk = pack_completion_masked_ids_v80(
            [task_to_prompt_completion_v80(r) for r in src["cal_tasks"]], tok_rec,
            max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_rec,
        )
        sel_rec_pk = pack_completion_masked_ids_v80(
            [task_to_prompt_completion_v80(r) for r in src["sel_tasks"]], tok_rec,
            max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_rec,
        )
        diag_rec_pk = pack_completion_masked_ids_v80(
            [task_to_prompt_completion_v80(r) for r in src["diag_tasks"]], tok_rec,
            max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_rec,
        )
        prose_tr_pk = pack_completion_masked_ids_v80(
            [("", s) for s in splits["wt2_train"][:8]], tok_rec,
            max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_rec,
        )
        prose_va_pk = pack_completion_masked_ids_v80(
            [("", s) for s in splits["wt2_val"][:8]], tok_rec,
            max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_rec,
        )

        # Stage B: Authoritative packed-history alignment + prebuilt flat indices (B05/B22)
        t_sb = time.perf_counter()
        hr_cal_seq, cap_rec_code = capture_layer_site_io_v80(
            mod_recip, cal_rec_pk["input_ids"], rec_layer_idxs, attention_mask=cal_rec_pk["attention_mask"]
        )
        _, cap_rec_prose = capture_layer_site_io_v80(
            mod_recip, prose_tr_pk["input_ids"], rec_layer_idxs, attention_mask=prose_tr_pk["attention_mask"]
        )

        cal_pairs = align_packed_histories_v80(src["cal_src_prefix_bytes"], cal_rec_pk["prefix_bytes"])
        sel_pairs = align_packed_histories_v80(src["sel_src_prefix_bytes"], sel_rec_pk["prefix_bytes"])
        diag_pairs = align_packed_histories_v80(src["diag_src_prefix_bytes"], diag_rec_pk["prefix_bytes"])
        cal_s_idx, cal_r_idx = build_flat_alignment_indices_v80(
            cal_pairs, b_src=int(src["hb_cal_seq"].shape[0]), t_src=int(src["hb_cal_seq"].shape[1]),
            b_rec=int(hr_cal_seq.shape[0]), t_rec=int(hr_cal_seq.shape[1]), device=dev,
        )
        sel_s_idx, sel_r_idx = build_flat_alignment_indices_v80(
            sel_pairs, b_src=int(src["d_local_sel_top"].shape[0]), t_src=int(src["d_local_sel_top"].shape[1]),
            b_rec=int(sel_rec_pk["input_ids"].shape[0]), t_rec=int(sel_rec_pk["input_ids"].shape[1]), device=dev,
        )
        diag_base_m = eval_completion_nll_per_byte_v80(mod_recip, diag_rec_pk, rec_lm_w, rec_lm_b, chunk_size=v_chunk)
        hr_diag_seq = diag_base_m["hidden_seq"]
        diag_s_idx, diag_r_idx = build_flat_alignment_indices_v80(
            diag_pairs, b_src=int(src["hb_diag_seq"].shape[0]), t_src=int(src["hb_diag_seq"].shape[1]),
            b_rec=int(hr_diag_seq.shape[0]), t_rec=int(hr_diag_seq.shape[1]), device=dev,
        )

        hb_al, hr_al = gather_verified_byte_aligned_rows_tensor_v80(src["hb_cal_seq"], hr_cal_seq, cal_s_idx, cal_r_idx)
        al_proc = fit_uncontaminated_alignment_v80(hb_al, hr_al, method="procrustes")
        al_ridge = fit_uncontaminated_alignment_v80(hb_al, hr_al, method="ridge")
        al_cca = fit_uncontaminated_alignment_v80(hb_al, hr_al, method="cca_svd", cca_rank=min(16, int(hr_al.shape[1])))
        if not (bool(al_proc["ok"].item()) and bool(al_ridge["ok"].item()) and bool(al_cca["ok"].item())):
            raise RuntimeError("Stage B alignment solver failed numerical certificate (B06/B08)")

        hb_da, hr_da = gather_verified_byte_aligned_rows_tensor_v80(
            src["hb_diag_seq"], hr_diag_seq, diag_s_idx, diag_r_idx
        )
        al_val = evaluate_alignment_heldout_v80(al_proc, hb_da, hr_da)
        al_val_ridge = evaluate_alignment_heldout_v80(al_ridge, hb_da, hr_da)
        if not (bool(al_val["ok"].item()) and bool(al_val_ridge["ok"].item())):
            raise RuntimeError("Stage B held-out alignment evaluation failed certificate (B08)")

        sim_mat = compute_measured_layer_sim_v80(
            src["d_local_cal"], cap_rec_code, rec_layer_idxs, src["n_src_layers"],
            al_proc["q_mat"], cal_s_idx, cal_r_idx, dev,
        )
        max_disp = max(2, abs(src["n_src_layers"] - len(rec_layer_idxs)))
        dp_path = match_layers_monotone_dp_tensor_v80(sim_mat, max_displacement=max_disp)

        # Live Cross-LoRA baseline check on top selected FFN site (B11)
        rec_top_site = recip_info["sites"][rec_layer_idxs[-1]]
        rec_top_ffn_w = getattr(rec_top_site["ffn_parent"], rec_top_site["ffn_attr"]).weight.detach()
        cl_rep = cross_lora_subspace_baseline_v80(
            src["w_src_base_ffn"], src["w_src_delta_ffn"], rec_top_ffn_w, rank=cfg.rank
        )

        # Pure on-device direct residual injection on internal_val_sel using prebuilt flat indices (B05/B22)
        sel_base_m = eval_completion_nll_per_byte_v80(mod_recip, sel_rec_pk, rec_lm_w, rec_lm_b, chunk_size=v_chunk)
        sel_ids = sel_rec_pk["input_ids"]
        d_rec_dim = int(al_proc["q_mat"].shape[1])
        n_sel_flat = int(sel_ids.shape[0]) * int(sel_ids.shape[1])
        y_inj_flat = torch.zeros((n_sel_flat, d_rec_dim), dtype=torch.float64, device=dev)
        d_sel_al = src["d_local_sel_top"].reshape(-1, int(src["d_local_sel_top"].shape[-1])).index_select(0, sel_s_idx)
        y_inj_flat.index_copy_(0, sel_r_idx, d_sel_al.to(torch.float64) @ al_proc["q_mat"])
        y_inj_sel = y_inj_flat.view(int(sel_ids.shape[0]), int(sel_ids.shape[1]), d_rec_dim)

        inj_losses: dict[str, float] = {}
        sc_t, sc_b = max(1, sel_rec_pk["scored_tokens"]), max(1, sel_rec_pk["scored_bytes"])
        for a_inj in cfg.injection_alphas:
            h_inj = forward_with_residual_injections_v80(
                mod_recip, sel_ids, {(rec_layer_idxs[-1], "ffn"): float(a_inj) * y_inj_sel},
                attention_mask=sel_rec_pk["attention_mask"],
            )
            inj_ce = float(
                chunked_completion_ce_loss_v80(
                    h_inj[:, :-1, :].reshape(-1, int(h_inj.shape[-1])),
                    sel_ids[:, 1:].reshape(-1), sel_rec_pk["completion_mask"][:, 1:].reshape(-1),
                    rec_lm_w, lm_bias=rec_lm_b, vocab_chunk_size=v_chunk,
                ).item()
            )
            inj_losses[f"alpha_{a_inj}"] = inj_ce * (float(sc_t) / float(sc_b))

        # Exact G-metric protected projection (with masked prose weights — ZERO aten.nonzero!) + 3-seed nulls
        spec_t: dict[tuple[int, str], tuple[Tensor, Tensor, Tensor]] = {}
        spec_n_by_seed: dict[int, dict[tuple[int, str], tuple[Tensor, Tensor, Tensor]]] = {
            s: {} for s in DEFAULT_NULL_SEEDS_V80
        }
        spec_zero_indep: dict[tuple[int, str], tuple[Tensor, Tensor, Tensor]] = {}
        e_access_vals: list[float] = []
        e_rank_vals: list[float] = []
        null_overlaps: list[float] = []
        max_b_norm = 0.0
        prose_tr_w = prose_tr_pk["attention_mask"].reshape(-1).to(torch.float64)

        for r_idx in rec_layer_idxs:
            s_group = layer_map[r_idx]
            for br_i, branch in enumerate(("mixer", "ffn")):
                d_src = src["d_local_cal"][(s_group[0], branch)]
                for s_i in s_group[1:]:
                    d_src = d_src + src["d_local_cal"][(s_i, branch)]
                d_al, x_al = gather_verified_byte_aligned_rows_tensor_v80(
                    d_src, cap_rec_code[(r_idx, branch)]["x"], cal_s_idx, cal_r_idx
                )
                x_rp_all = cap_rec_prose[(r_idx, branch)]["x"].reshape(-1, int(x_al.shape[-1]))
                y_tgt = d_al.to(torch.float64) @ al_proc["q_mat"]
                fit_s = fit_rank_r_protected_projection_v80(
                    x_al, y_tgt, x_rp_all, rank=cfg.rank, input_subspace_dim=cfg.input_subspace_dim,
                    lambda_prose=cfg.ridge_lambda_prose, rho=cfg.ridge_rho,
                    prose_row_weights=prose_tr_w, obstruction_ranks=cfg.obstruction_ranks,
                )
                if not bool(fit_s["ok"].item()):
                    raise RuntimeError(f"Protected projection solver failed certificate at ({r_idx}, {branch}) (B08)")
                max_b_norm = max(max_b_norm, float(fit_s["factor_b"].norm().item()))
                rk_eff = int(fit_s["fitted_rank"])
                e_access_vals.append(float(fit_s["obstruction_projected"]["e_access"].item()))
                e_rank_vals.append(float(fit_s["obstruction_projected"]["e_rank"][rk_eff].item()))
                spec_t[(r_idx, branch)] = (fit_s["u_sub"], fit_s["factor_a"], fit_s["factor_b"])

                fa_indep, fb_indep = build_donor_independent_zero_init_v80(
                    int(fit_s["u_sub"].shape[1]), int(fit_s["factor_b"].shape[0]), rk_eff,
                    seed=cfg.seed + r_idx * 31 + br_i + 7, device=dev,
                )
                spec_zero_indep[(r_idx, branch)] = (fit_s["u_sub"], fa_indep, fb_indep)

                for s_off in DEFAULT_NULL_SEEDS_V80:
                    nl_s = build_matched_orthogonal_null_v80(
                        fit_s["factor_a"], fit_s["factor_b"], u_sub=fit_s["u_sub"], x_cal=x_al,
                        seed=cfg.seed + s_off + r_idx * 17 + br_i, rms_tol=cfg.null_rms_tol,
                    )
                    if not (bool(nl_s["ok"].item()) and bool(nl_s["rms_matched"].item())):
                        raise RuntimeError(f"Matched orthogonal null failed at ({r_idx}, {branch}) (B08/B09)")
                    null_overlaps.append(float(nl_s["directional_overlap_cos"].item()))
                    spec_n_by_seed[s_off][(r_idx, branch)] = (fit_s["u_sub"], nl_s["factor_a"], nl_s["factor_b"])

        if max_b_norm <= 1e-12:
            raise RuntimeError("Degenerate zero-norm transported factors detected across all sites (B08)")

        transport_build_sec = float(time.perf_counter() - t_sb)
        monitor.record_step("stage_b_transport_build", transport_build_sec)
        check_monitor_and_vram_budget_v80(
            monitor, stage_name="stage_b", max_vram_gib=cfg.max_vram_gib,
            low_gpu_util_threshold_pct=cfg.low_gpu_util_threshold_pct, device=dev,
        )

        # Pre-Stage-C admission: MUST include projected remaining 7-arm core cost (B23)!
        elapsed_pre_c = float(time.perf_counter() - t0)
        min_core_floor = 0.5 if allow_cpu_for_unit_test else 60.0
        projected_stage_c_sec = max(min_core_floor, 3.5 * float(src["s0_eval_sec"]))
        admission = select_priority_shedding_plan_v80(
            elapsed_pre_c + projected_stage_c_sec,
            projected_gkd_sec=60.0 if cfg.enable_gkd_extension else 0.0,
            projected_dense_sec=60.0 if cfg.enable_dense_control else 0.0,
            projected_exploratory_sec=30.0,
            max_wall_sec=cfg.max_wall_sec,
        )
        if not bool(admission["admitted"]):
            raise RuntimeError(
                f"Pre-Stage-C admission rejected: elapsed={elapsed_pre_c:.2f}s + "
                f"projected_core={projected_stage_c_sec:.2f}s > max_wall_sec={cfg.max_wall_sec} (B23)"
            )

        # Matched panels with IDENTICAL non-duplicated completion bodies for G vs C/W/J (B04/B16)
        verified_recs = src["donor_traj_records"]
        if not verified_recs:
            raise RuntimeError(
                "Zero verified Coder donor trajectories passed sandbox; refusing silent reference substitution (B16)"
            )
        gt_batches = make_completion_training_batches_v80(
            [task_to_prompt_completion_v80(rec["ref_task"]) for rec in verified_recs],
            tok_rec, batch_size=cfg.train_batch_size, max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_rec,
        )
        don_pairs = [
            (rec["prompt_header"], extract_completion_body_for_prompt_v80(rec["prompt_header"], rec["full_code"]))
            for rec in verified_recs
        ]
        donor_batches = make_completion_training_batches_v80(
            don_pairs, tok_rec, batch_size=cfg.train_batch_size, max_len=max_seq_len,
            device=dev, raw_bytes_map=raw_bytes_rec,
        )

        with torch.no_grad():
            p_ref_tr_seq = extract_hf_backbone_hidden_v80(
                mod_recip, prose_tr_pk["input_ids"], attention_mask=prose_tr_pk["attention_mask"]
            )
            prose_base_m = eval_completion_nll_per_byte_v80(
                mod_recip, prose_va_pk, rec_lm_w, rec_lm_b, chunk_size=v_chunk
            )
            p_ref_va_flat = prose_base_m["hidden_seq"].reshape(-1, int(prose_base_m["hidden_seq"].shape[-1]))
            c_ref_da_flat = hr_diag_seq.reshape(-1, int(hr_diag_seq.shape[-1]))
            p_va_mask = prose_va_pk["attention_mask"].reshape(-1)
            c_da_mask = diag_rec_pk["attention_mask"].reshape(-1)

            p_rec_b, _ = aggregate_chunked_byte_probs_v80(
                hr_cal_seq.reshape(-1, int(hr_cal_seq.shape[-1])), rec_lm_w, bkt_rec,
                lm_bias=rec_lm_b, vocab_chunk_size=v_chunk,
            )
            p_rec_seq = p_rec_b.reshape(int(hr_cal_seq.shape[0]), int(hr_cal_seq.shape[1]), -1)
            pd_al, pr_al = gather_verified_byte_aligned_rows_tensor_v80(
                src["p_don_seq"], p_rec_seq, cal_s_idx, cal_r_idx
            )
            byte_div_base = compute_byte_level_divergences_v80(pd_al, pr_al, beta=cfg.gkd_beta)

        prose_batches = [(prose_tr_pk["input_ids"], p_ref_tr_seq, prose_tr_pk["attention_mask"].to(torch.float32))]
        val_tasks = list(splits["functional_val"])
        arm_outcomes: dict[str, list[bool]] = {}
        arm_gates: dict[str, dict[str, Any]] = {}
        arm_wall: dict[str, float] = {}
        arm_train_logs: dict[str, Any] = {}
        null_seed_outcomes: dict[str, dict[str, Any]] = {}
        tangent_rep: dict[str, Any] = {}
        chain_rep: dict[str, Any] = {}
        margin_rep: dict[str, Any] = {}
        before_passes = 0
        before_syn: list[bool] = []

        def _fwd_recip(inp: Tensor, attn: Tensor | None = None) -> Tensor:
            return extract_hf_backbone_hidden_v80(mod_recip, inp, attention_mask=attn)

        def _eval_candidate(
            arm_tag: str, init_spec: Mapping[tuple[int, str], tuple[Tensor, Tensor, Tensor]], do_train: bool,
            train_batches: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None, collect_bridge: bool = False,
        ) -> tuple[list[bool], dict[str, Any], dict[str, Any] | None]:
            nonlocal tangent_rep, chain_rep, margin_rep
            adapters, rollback = attach_site_adapters_v80(mod_recip, init_spec)
            t_log: dict[str, Any] | None = None
            try:
                if do_train and train_batches is not None:
                    t_log = train_skillpack_static_steps_v80(
                        _fwd_recip, adapters, rec_lm_w, code_batches=train_batches, prose_batches=prose_batches,
                        n_steps=cfg.n_train_steps, eval_checkpoints=cfg.eval_checkpoints,
                        lr=cfg.learning_rate, prose_weight=cfg.ridge_lambda_prose, objective="native_ce",
                        lm_bias=rec_lm_b, vocab_chunk_size=v_chunk, owner_model=mod_recip, poll_stop_fn=_poll_stop,
                    )
                p_cur_m = eval_completion_nll_per_byte_v80(
                    mod_recip, prose_va_pk, rec_lm_w, rec_lm_b, chunk_size=v_chunk
                )
                c_cur_m = eval_completion_nll_per_byte_v80(
                    mod_recip, diag_rec_pk, rec_lm_w, rec_lm_b, chunk_size=v_chunk
                )
                p_cur_flat = p_cur_m["hidden_seq"].reshape(-1, int(p_cur_m["hidden_seq"].shape[-1]))
                c_cur_flat = c_cur_m["hidden_seq"].reshape(-1, int(c_cur_m["hidden_seq"].shape[-1]))
                kl_cert = compute_tiled_hidden_kl_v80(
                    p_ref_va_flat, p_cur_flat, rec_lm_w, rec_lm_w,
                    lm_bias_before=rec_lm_b, lm_bias_after=rec_lm_b, row_mask=p_va_mask, vocab_chunk_size=v_chunk,
                )
                kl_ok = bool(kl_cert["all_finite"].item()) and bool(kl_cert["ts_sandwich_ok"].item())
                prose_kl = float(kl_cert["kl_ts"].item())
                p_ratio = math.exp(max(-50.0, min(50.0, p_cur_m["nll_per_token"] - prose_base_m["nll_per_token"])))
                c_ratio = math.exp(max(-50.0, min(50.0, c_cur_m["nll_per_token"] - diag_base_m["nll_per_token"])))
                if collect_bridge:
                    tangent_rep, chain_rep, margin_rep = eval_lean_bridge_observables_v80(
                        mod_recip=mod_recip, adapters=adapters, diag_rec_pk=diag_rec_pk,
                        c_ref_da_flat=c_ref_da_flat, c_cur_flat=c_cur_flat, c_da_mask=c_da_mask,
                        rec_lm_w=rec_lm_w, rec_lm_b=rec_lm_b, bkt_rec=bkt_rec,
                        tangent_alphas=cfg.tangent_alphas, v_chunk=v_chunk, dev=dev,
                    )
                passed, syn_ok, _ = evaluate_dev_functional_tasks_v80(
                    mod_recip, tok_rec, val_tasks, max_new_tokens=cfg.max_new_tokens,
                    vocab_chunk_size=v_chunk, device=dev, sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=_poll_stop,
                )
                newly_inv = sum(1 for b_s, c_s in zip(before_syn, syn_ok, strict=True) if b_s and not c_s)
                gate = evaluate_preservation_gates_v80(
                    before_passed=before_passes, candidate_passed=sum(1 for x in passed if x),
                    newly_invalid_syntax=newly_inv, prose_kl=prose_kl, prose_ppl_ratio=p_ratio,
                    code_ppl_ratio=c_ratio, kl_verified=kl_ok, cfg=cfg,
                )
                return list(passed), gate, t_log
            finally:
                detach_site_adapters_v80(rollback)

        for arm in PRIMARY_DISCOVERY_ARMS_V80:
            t_arm = time.perf_counter()
            if arm == "R":
                passed, syn_ok, _ = evaluate_dev_functional_tasks_v80(
                    mod_recip, tok_rec, val_tasks, max_new_tokens=cfg.max_new_tokens,
                    vocab_chunk_size=v_chunk, device=dev, sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=_poll_stop,
                )
                before_passes = sum(1 for x in passed if x)
                before_syn = list(syn_ok)
                arm_outcomes[arm] = list(passed)
                arm_gates[arm] = evaluate_preservation_gates_v80(
                    before_passed=before_passes, candidate_passed=before_passes, newly_invalid_syntax=0,
                    prose_kl=0.0, prose_ppl_ratio=1.0, code_ppl_ratio=1.0, kl_verified=True, cfg=cfg,
                )
            elif arm in ("N", "J"):
                # B18: Evaluate ALL 3 preregistered null seeds & use conservative highest-passing seed!
                seed_res: dict[str, Any] = {}
                best_p, best_g, best_log = None, None, None
                best_cnt = -1
                for s_off in DEFAULT_NULL_SEEDS_V80:
                    p_s, g_s, l_s = _eval_candidate(
                        f"{arm}_s{s_off}", spec_n_by_seed[s_off], do_train=(arm == "J"),
                        train_batches=(donor_batches if arm == "J" else None),
                    )
                    cnt_s = sum(1 for x in p_s if x)
                    seed_res[str(cfg.seed + s_off)] = {"passed": cnt_s, "outcomes": p_s, "gate": g_s}
                    if cnt_s > best_cnt:
                        best_cnt, best_p, best_g, best_log = cnt_s, p_s, g_s, l_s
                null_seed_outcomes[arm] = seed_res
                arm_outcomes[arm] = best_p if best_p is not None else []
                arm_gates[arm] = best_g if best_g is not None else {}
                if best_log is not None:
                    arm_train_logs[arm] = best_log
            else:
                init_spec = spec_t if arm in ("T", "W") else spec_zero_indep
                b_tr = gt_batches if arm == "G" else (donor_batches if arm in ("C", "W") else None)
                p_a, g_a, l_a = _eval_candidate(
                    arm, init_spec, do_train=(arm in ("G", "C", "W")), train_batches=b_tr, collect_bridge=(arm == "T")
                )
                arm_outcomes[arm], arm_gates[arm] = p_a, g_a
                if l_a is not None:
                    arm_train_logs[arm] = l_a

            arm_wall[arm] = float(time.perf_counter() - t_arm)
            monitor.record_step(f"stage_c_arm_{arm}", arm_wall[arm])
            check_monitor_and_vram_budget_v80(
                monitor, stage_name=f"arm_{arm}", max_vram_gib=cfg.max_vram_gib,
                low_gpu_util_threshold_pct=cfg.low_gpu_util_threshold_pct, device=dev,
            )

        gkd_ext_rep: dict[str, Any] | None = None
        if cfg.enable_gkd_extension and bool(admission["run_gkd_extension"]):
            gkd_c_b, gkd_p_b = build_aligned_gkd_batches_v80(
                cal_rec_pk, src["p_don_seq"], cal_pairs, batch_size=cfg.train_batch_size,
                flat_indices=(cal_s_idx, cal_r_idx),
            )
            adapters_gkd, rollback_gkd = attach_site_adapters_v80(mod_recip, spec_t)
            try:
                t_gkd = time.perf_counter()
                gkd_log = train_skillpack_static_steps_v80(
                    _fwd_recip, adapters_gkd, rec_lm_w, code_batches=gkd_c_b, prose_batches=prose_batches,
                    n_steps=cfg.gkd_steps, eval_checkpoints=(0, cfg.gkd_steps), lr=cfg.learning_rate,
                    prose_weight=cfg.ridge_lambda_prose, objective="byte_jsd", bucket_map=bkt_rec,
                    donor_byte_probs_batches=gkd_p_b, gkd_beta=cfg.gkd_beta, lm_bias=rec_lm_b,
                    vocab_chunk_size=v_chunk, owner_model=mod_recip, poll_stop_fn=_poll_stop,
                )
                gkd_passed, _, _ = evaluate_dev_functional_tasks_v80(
                    mod_recip, tok_rec, val_tasks, max_new_tokens=cfg.max_new_tokens,
                    vocab_chunk_size=v_chunk, device=dev, sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=_poll_stop,
                )
                gkd_ext_rep = {
                    "objective": "byte_jsd", "passed": sum(1 for x in gkd_passed if x),
                    "total": len(gkd_passed), "train_log": gkd_log, "wall_sec": float(time.perf_counter() - t_gkd),
                }
                monitor.record_step("stage_c_gkd_extension", gkd_ext_rep["wall_sec"])
            finally:
                detach_site_adapters_v80(rollback_gkd)

        total_wall = float(time.perf_counter() - t0)

    gpu_telem = summarize_gpu_monitor_samples_v80(
        monitor.samples, low_gpu_util_threshold_pct=cfg.low_gpu_util_threshold_pct,
        explicit_alert=bool(getattr(monitor, "stop_and_fix_triggered", False)),
    )
    contrasts = compute_seven_arm_contrasts_v80(
        arm_outcomes, arm_wall_sec=arm_wall, transport_build_sec=transport_build_sec,
        n_bootstrap=1000, seed=cfg.seed, device=dev,
    )
    mean_e_acc = sum(e_access_vals) / float(len(e_access_vals))
    mean_e_rk = sum(e_rank_vals) / float(len(e_rank_vals))
    diagnosis = classify_discovery_outcome_v80(
        source_established=bool(src["stage0"]["source_specialization_established"]),
        injection_helped=min(inj_losses.values()) < sel_base_m["nll_per_byte"],
        mean_e_access=mean_e_acc, mean_e_rank=mean_e_rk,
        arm_gates=arm_gates, contrasts=contrasts, min_gain=cfg.min_discovery_pass_gain,
        synthetic_verification_only=bool(allow_cpu_for_unit_test),
    )
    rep = assemble_live_discovery_report_v80(
        manifest=manifest, base_hf=base_hf, coder_hf=coder_hf, recipient_hf=recipient_hf, revs=revs,
        cfg=cfg, allow_cpu_for_unit_test=allow_cpu_for_unit_test, max_seq_len=max_seq_len,
        max_census_gram_dim=max_census_gram_dim, n_selected_sites=n_selected_sites, src=src,
        recip_info=recip_info, rec_layer_idxs=rec_layer_idxs, layer_map=layer_map, dp_path=dp_path,
        al_proc=al_proc, al_val=al_val, al_val_ridge=al_val_ridge, al_cca=al_cca, cl_rep=cl_rep,
        sel_base_nll_per_byte=sel_base_m["nll_per_byte"], inj_losses=inj_losses, mean_e_acc=mean_e_acc,
        mean_e_rk=mean_e_rk, null_overlaps=null_overlaps, byte_div_base=byte_div_base,
        transport_build_sec=transport_build_sec, val_tasks=val_tasks, arm_outcomes=arm_outcomes,
        arm_gates=arm_gates, arm_wall=arm_wall, null_seed_outcomes=null_seed_outcomes,
        arm_train_logs=arm_train_logs, contrasts=contrasts, gkd_ext_rep=gkd_ext_rep,
        tangent_rep=tangent_rep, chain_rep=chain_rep, margin_rep=margin_rep, diagnosis=diagnosis,
        admission=admission, load_sec=load_sec, total_wall=total_wall, gpu_telem=gpu_telem,
    )
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(rep, indent=2) + "\n")
    return rep
