# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 residency source-side capture (frozen no-grad Base+Coder ONLY, unloaded before Recipient, B15)."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.skill_discovery.byte_align import extract_token_raw_bytes_v80
from chord_v80.skill_discovery.config import (
    DEFAULT_NULL_SEEDS_V80,
    SKILL_DISCOVERY_SCHEMA_V80,
    DiscoveryConfigV80,
)
from chord_v80.skill_discovery.hf_hooks import (
    build_verified_donor_trajectories_v80,
    capture_counterfactual_branch_replay_v80,
    evaluate_dev_functional_tasks_v80,
    evaluate_pathway_swap_nll_v80,
    extract_hf_backbone_hidden_v80,
)
from chord_v80.skill_discovery.live_helpers import (
    check_monitor_and_vram_budget_v80,
    eval_completion_nll_per_byte_v80,
    pack_completion_masked_ids_v80,
    task_to_prompt_completion_v80,
    verify_source_tokenizers_equivalent_v80,
)
from chord_v80.skill_discovery.sandbox_eval import SANDBOX_TRUST_BOUNDARY_V80
from chord_v80.skill_discovery.specialization import (
    compute_module_displacement_census_v80,
    compute_pathway_interaction_v80,
    decompose_local_vs_drift_response_v80,
    evaluate_source_eligibility_v80,
)
from chord_v80.skill_discovery.static_graph_engine import measure_tangent_linearity_and_barrier_v80
from chord_v80.skill_discovery.synthetic_models import (
    discover_decoder_projections_v80,
    freeze_model_backbone_v80,
)
from chord_v80.skill_discovery.triton_byte_gkd import (
    aggregate_chunked_byte_probs_v80,
    build_token_byte_bucket_map_v80,
    compute_chunked_greedy_margin_stability_v80,
    compute_streamed_partition_chain_rule_v80,
)
from chord_v80.skill_discovery.vocab_graph_cache import clear_vocab_cuda_graph_cache_v80


def _detect_tied_vocab_v80(base_info: Mapping[str, Any], coder_info: Mapping[str, Any]) -> bool:
    """Check whether both source models tie input embeddings to lm_head (fixes B10 reporting)."""
    b_emb = getattr(base_info["backbone"], "embed_tokens", None)
    c_emb = getattr(coder_info["backbone"], "embed_tokens", None)
    if b_emb is None or c_emb is None:
        return False
    return bool(
        int(b_emb.weight.data_ptr()) == int(base_info["lm_head"].weight.data_ptr())
        and int(c_emb.weight.data_ptr()) == int(coder_info["lm_head"].weight.data_ptr())
    )


@torch.no_grad()
def run_source_stage_v80(
    *,
    loader: Callable[..., tuple[nn.Module, Any]],
    base_hf: str,
    coder_hf: str,
    revs: Mapping[str, str],
    splits: Mapping[str, Any],
    cfg: DiscoveryConfigV80,
    dev: torch.device,
    load_dt: torch.dtype,
    max_seq_len: int,
    max_census_gram_dim: int,
    monitor: Any,
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None,
    poll_stop_fn: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Load frozen Base+Coder ONLY under ``torch.no_grad()``, capture branch-isolated stats, then unload (B15)."""
    v_chunk = cfg.vocab_chunk_size
    t_load = time.perf_counter()
    mod_base, tok_src = loader(base_hf, device=dev, dtype=load_dt, revision=revs["base"])
    mod_coder, tok_coder = loader(coder_hf, device=dev, dtype=load_dt, revision=revs["coder"])
    # B15: immediately freeze source checkpoints so ZERO autograd graphs can ever be allocated!
    mod_base.eval()
    mod_coder.eval()
    freeze_model_backbone_v80(mod_base)
    freeze_model_backbone_v80(mod_coder)
    verify_source_tokenizers_equivalent_v80(tok_src, tok_coder)
    load_src_sec = float(time.perf_counter() - t_load)

    base_info = discover_decoder_projections_v80(mod_base)
    coder_info = discover_decoder_projections_v80(mod_coder)
    n_src_layers = int(base_info["num_layers"])
    if n_src_layers != int(coder_info["num_layers"]):
        raise ValueError(f"Matched base/coder layer mismatch: {n_src_layers} != {coder_info['num_layers']}")

    b_lm_w, b_lm_b = base_info["lm_head"].weight, getattr(base_info["lm_head"], "bias", None)
    c_lm_w, c_lm_b = coder_info["lm_head"].weight, getattr(coder_info["lm_head"], "bias", None)
    raw_bytes_src = extract_token_raw_bytes_v80(tok_src, int(c_lm_w.shape[0]))

    cal_tasks = list(splits["cal_train"][:16])
    sel_tasks = list(splits["internal_val_sel"][:8])
    diag_tasks = list(splits["internal_val_diag"][:8])
    prose_va_pairs = [("", s) for s in splits["wt2_val"][:8]]

    cal_pairs_txt = [task_to_prompt_completion_v80(r) for r in cal_tasks]
    sel_pairs_txt = [task_to_prompt_completion_v80(r) for r in sel_tasks]
    diag_pairs_txt = [task_to_prompt_completion_v80(r) for r in diag_tasks]

    cal_src_pk = pack_completion_masked_ids_v80(
        cal_pairs_txt, tok_src, max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_src
    )
    sel_src_pk = pack_completion_masked_ids_v80(
        sel_pairs_txt, tok_src, max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_src
    )
    diag_src_pk = pack_completion_masked_ids_v80(
        diag_pairs_txt, tok_src, max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_src
    )
    prose_src_pk = pack_completion_masked_ids_v80(
        prose_va_pairs, tok_src, max_len=max_seq_len, device=dev, raw_bytes_map=raw_bytes_src
    )

    # Stage 0: Source eligibility with exact completion-only NLL per raw UTF-8 byte (B04)
    t_s0 = time.perf_counter()
    donor_tasks = list(splits["donor_screen_val"])
    base_don_pass, _, _ = evaluate_dev_functional_tasks_v80(
        mod_base, tok_src, donor_tasks, max_new_tokens=cfg.max_new_tokens,
        vocab_chunk_size=v_chunk, device=dev, sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=poll_stop_fn,
    )
    coder_don_pass, _, _ = evaluate_dev_functional_tasks_v80(
        mod_coder, tok_src, donor_tasks, max_new_tokens=cfg.max_new_tokens,
        vocab_chunk_size=v_chunk, device=dev, sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=poll_stop_fn,
    )
    s0_eval_sec = float(time.perf_counter() - t_s0)
    b_code_m = eval_completion_nll_per_byte_v80(mod_base, sel_src_pk, b_lm_w, b_lm_b, chunk_size=v_chunk)
    c_code_m = eval_completion_nll_per_byte_v80(mod_coder, sel_src_pk, c_lm_w, c_lm_b, chunk_size=v_chunk)
    b_prose_m = eval_completion_nll_per_byte_v80(mod_base, prose_src_pk, b_lm_w, b_lm_b, chunk_size=v_chunk)
    c_prose_m = eval_completion_nll_per_byte_v80(mod_coder, prose_src_pk, c_lm_w, c_lm_b, chunk_size=v_chunk)
    stage0 = evaluate_source_eligibility_v80(
        base_outcomes=base_don_pass,
        coder_outcomes=coder_don_pass,
        base_code_nll_per_byte=b_code_m["nll_per_byte"],
        coder_code_nll_per_byte=c_code_m["nll_per_byte"],
        base_prose_nll_per_byte=b_prose_m["nll_per_byte"],
        coder_prose_nll_per_byte=c_prose_m["nll_per_byte"],
        scored_code_tokens=b_code_m["scored_tokens"],
        scored_code_bytes=b_code_m["scored_bytes"],
        scored_prose_tokens=b_prose_m["scored_tokens"],
        scored_prose_bytes=b_prose_m["scored_bytes"],
    )
    monitor.record_step("stage0_source_eligibility", float(time.perf_counter() - t_s0))
    check_monitor_and_vram_budget_v80(
        monitor, stage_name="stage0", max_vram_gib=cfg.max_vram_gib,
        low_gpu_util_threshold_pct=cfg.low_gpu_util_threshold_pct, device=dev,
    )

    # Stage A: Streamed spectral census + branch-isolated counterfactual replay + complete sub-block swaps (B03/B10/B15)
    t_sa = time.perf_counter()
    census = compute_module_displacement_census_v80(
        dict(mod_base.named_parameters()), dict(mod_coder.named_parameters()),
        tied_vocab=True, model_tied_vocab=_detect_tied_vocab_v80(base_info, coder_info),
        max_gram_dim=max_census_gram_dim,
    )
    if not bool(census["all_eig_ok"]):
        raise RuntimeError("Stage A parameter displacement census failed eigensolver certificate (B08/B10)")
    if float(census["total_displacement_frob_sq"]) <= 1e-18:
        raise RuntimeError("Degenerate zero source displacement detected (Base == Coder); refusing trivial run (B08)")

    all_src_idxs = list(range(n_src_layers))
    l_probe = all_src_idxs[-1]
    cf_cal = capture_counterfactual_branch_replay_v80(
        mod_base, mod_coder, cal_src_pk["input_ids"], all_src_idxs,
        attention_mask=cal_src_pk["attention_mask"], natural_layers=[l_probe],
    )
    ld_rep = decompose_local_vs_drift_response_v80(
        cf_cal["base_io"][(l_probe, "ffn")]["y"],
        cf_cal["coder_on_hb"][(l_probe, "ffn")]["y"],
        cf_cal["coder_on_hc"][(l_probe, "ffn")]["y"],
        row_mask=cal_src_pk["attention_mask"],
    )
    hb_cal_seq = cf_cal["hb_seq"].detach()
    d_local_cal: dict[tuple[int, str], Tensor] = {
        (l_i, br): (cf_cal["coder_on_hb"][(l_i, br)]["y"] - cf_cal["base_io"][(l_i, br)]["y"]).detach()
        for l_i in all_src_idxs
        for br in ("mixer", "ffn")
    }
    # B15: release calibration counterfactual captures BEFORE sel/diag/donor passes!
    del cf_cal

    cf_sel = capture_counterfactual_branch_replay_v80(
        mod_base, mod_coder, sel_src_pk["input_ids"], [l_probe],
        attention_mask=sel_src_pk["attention_mask"], natural_layers=[],
    )
    d_local_sel_top = (
        cf_sel["coder_on_hb"][(l_probe, "ffn")]["y"] - cf_sel["base_io"][(l_probe, "ffn")]["y"]
    ).detach()
    del cf_sel

    hb_diag_seq = extract_hf_backbone_hidden_v80(
        mod_base, diag_src_pk["input_ids"], attention_mask=diag_src_pk["attention_mask"]
    ).detach()

    swap_scores = evaluate_pathway_swap_nll_v80(
        mod_base, mod_coder, sel_src_pk["input_ids"], sel_src_pk["completion_mask"],
        attention_mask=sel_src_pk["attention_mask"], vocab_chunk_size=v_chunk,
        scored_bytes=float(sel_src_pk["scored_bytes"]),
    )
    pathway = compute_pathway_interaction_v80(
        swap_scores["base"], swap_scores["mixer"], swap_scores["ffn"], swap_scores["both"]
    )

    # Capture compact Cross-LoRA reference weights on probe layer BEFORE unloading Base & Coder (B11)
    b_top = base_info["sites"][l_probe]
    c_top = coder_info["sites"][l_probe]
    w_src_base_ffn = getattr(b_top["ffn_parent"], b_top["ffn_attr"]).weight.detach().clone()
    w_src_delta_ffn = (getattr(c_top["ffn_parent"], c_top["ffn_attr"]).weight.detach() - w_src_base_ffn).clone()

    # Verified donor trajectories on cal_train (NO silent fallback!) + Coder byte probs
    donor_traj_records, donor_traj_meta = build_verified_donor_trajectories_v80(
        mod_coder, tok_src, splits["cal_train"], max_tasks=cfg.n_donor_traj_tasks,
        max_new_tokens=cfg.max_new_tokens, vocab_chunk_size=v_chunk, device=dev,
        sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=poll_stop_fn,
    )
    bkt_src = build_token_byte_bucket_map_v80(tok_src, int(c_lm_w.shape[0]), device=dev)
    hc_cal_seq = extract_hf_backbone_hidden_v80(
        mod_coder, cal_src_pk["input_ids"], attention_mask=cal_src_pk["attention_mask"]
    )
    p_don_b, _ = aggregate_chunked_byte_probs_v80(
        hc_cal_seq.reshape(-1, int(hc_cal_seq.shape[-1])), c_lm_w, bkt_src,
        lm_bias=c_lm_b, vocab_chunk_size=v_chunk,
    )
    p_don_seq = p_don_b.reshape(int(hc_cal_seq.shape[0]), int(hc_cal_seq.shape[1]), -1).detach()
    del hc_cal_seq, p_don_b

    monitor.record_step("stage_a_source_capture", float(time.perf_counter() - t_sa))

    out = {
        "n_src_layers": n_src_layers,
        "load_src_sec": load_src_sec,
        "s0_eval_sec": s0_eval_sec,
        "tok_src": tok_src,
        "raw_bytes_src": raw_bytes_src,
        "stage0": stage0,
        "census": census,
        "ld_rep": {
            "local_norm_sq": float(ld_rep["local_norm_sq"].item()),
            "drift_norm_sq": float(ld_rep["drift_norm_sq"].item()),
            "cross_term": float(ld_rep["cross_term"].item()),
            "identity_err": float(ld_rep["identity_err"].item()),
        },
        "pathway": pathway,
        "hb_cal_seq": hb_cal_seq,
        "hb_diag_seq": hb_diag_seq,
        "d_local_cal": d_local_cal,
        "d_local_sel_top": d_local_sel_top,
        "p_don_seq": p_don_seq,
        "w_src_base_ffn": w_src_base_ffn,
        "w_src_delta_ffn": w_src_delta_ffn,
        "cal_tasks": cal_tasks,
        "sel_tasks": sel_tasks,
        "diag_tasks": diag_tasks,
        "cal_src_prefix_bytes": cal_src_pk["prefix_bytes"],
        "sel_src_prefix_bytes": sel_src_pk["prefix_bytes"],
        "diag_src_prefix_bytes": diag_src_pk["prefix_bytes"],
        "donor_traj_records": donor_traj_records,
        "donor_traj_meta": donor_traj_meta,
    }
    # Drop ALL strong references + source vocab CUDAGraph workspaces BEFORE returning (B15/B24)
    del mod_base, mod_coder, base_info, coder_info, b_lm_w, b_lm_b, c_lm_w, c_lm_b, b_top, c_top, bkt_src
    clear_vocab_cuda_graph_cache_v80()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def eval_lean_bridge_observables_v80(
    *,
    mod_recip: nn.Module,
    adapters: list[nn.Module],
    diag_rec_pk: Mapping[str, Any],
    c_ref_da_flat: Tensor,
    c_cur_flat: Tensor,
    c_da_mask: Tensor,
    rec_lm_w: Tensor,
    rec_lm_b: Tensor | None,
    bkt_rec: Tensor,
    tangent_alphas: tuple[float, ...],
    v_chunk: int,
    dev: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate tangent-linearity, multi-partition KL chain rule, and greedy margin stability."""
    diag_m3 = diag_rec_pk["attention_mask"].to(dtype=torch.float32).unsqueeze(-1)

    def _tan_eval() -> tuple[Tensor, Tensor]:
        m_e = eval_completion_nll_per_byte_v80(mod_recip, diag_rec_pk, rec_lm_w, rec_lm_b, chunk_size=v_chunk)
        h_masked = m_e["hidden_seq"] * diag_m3.to(dtype=m_e["hidden_seq"].dtype)
        return h_masked, m_e["nll_per_token_tensor"]

    tangent_rep = measure_tangent_linearity_and_barrier_v80(_tan_eval, adapters, alphas=tangent_alphas)
    v_sz_rec = int(rec_lm_w.shape[0])
    chain_raw = compute_streamed_partition_chain_rule_v80(
        c_ref_da_flat,
        c_cur_flat,
        rec_lm_w,
        {"part_64": (torch.arange(v_sz_rec, device=dev).clamp_max(64), 65), "byte_259": (bkt_rec, 259)},
        lm_bias=rec_lm_b,
        row_mask=c_da_mask,
        vocab_chunk_size=v_chunk,
    )
    chain_rep = {k: {mk: float(mv.item()) for mk, mv in v.items()} for k, v in chain_raw.items()}
    m_stab = compute_chunked_greedy_margin_stability_v80(
        c_ref_da_flat,
        c_cur_flat,
        rec_lm_w,
        rec_lm_w,
        lm_bias_before=rec_lm_b,
        lm_bias_after=rec_lm_b,
        row_mask=c_da_mask,
        vocab_chunk_size=v_chunk,
    )
    margin_rep = {
        "flip_rate": float(m_stab["flip_rate"].item()),
        "min_baseline_margin": float(m_stab["baseline_margin"].amin().item()),
        "min_remaining_margin": float(m_stab["remaining_margin"].amin().item()),
        "preserved_cert_ok": bool(m_stab["preserved_cert_ok"].item()),
    }
    return tangent_rep, chain_rep, margin_rep


def assemble_live_discovery_report_v80(
    *,
    manifest: Mapping[str, Any],
    base_hf: str,
    coder_hf: str,
    recipient_hf: str,
    revs: Mapping[str, str],
    cfg: DiscoveryConfigV80,
    allow_cpu_for_unit_test: bool,
    max_seq_len: int,
    max_census_gram_dim: int,
    n_selected_sites: int,
    src: Mapping[str, Any],
    recip_info: Mapping[str, Any],
    rec_layer_idxs: list[int],
    layer_map: list[list[int]],
    dp_path: Any,
    al_proc: Mapping[str, Any],
    al_val: Mapping[str, Any],
    al_val_ridge: Mapping[str, Any],
    al_cca: Mapping[str, Any],
    cl_rep: Mapping[str, Any],
    sel_base_nll_per_byte: float,
    inj_losses: Mapping[str, float],
    mean_e_acc: float,
    mean_e_rk: float,
    null_overlaps: list[float],
    byte_div_base: Mapping[str, Any],
    transport_build_sec: float,
    val_tasks: list[Mapping[str, Any]],
    arm_outcomes: Mapping[str, list[bool]],
    arm_gates: Mapping[str, Any],
    arm_wall: Mapping[str, float],
    null_seed_outcomes: Mapping[str, Any],
    arm_train_logs: Mapping[str, Any],
    contrasts: Mapping[str, Any],
    gkd_ext_rep: dict[str, Any] | None,
    tangent_rep: Mapping[str, Any],
    chain_rep: Mapping[str, Any],
    margin_rep: Mapping[str, Any],
    diagnosis: Mapping[str, Any],
    admission: Mapping[str, Any],
    load_sec: float,
    total_wall: float,
    gpu_telem: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble strict-schema live discovery report with full provenance & control scope."""
    recip_kinds = [s["mixer_kind"] for s in recip_info["sites"]]
    cfg_full = {
        **cfg.to_dict(),
        "max_seq_len": int(max_seq_len),
        "max_census_gram_dim": int(max_census_gram_dim),
        "n_selected_sites": int(n_selected_sites),
    }
    return {
        "schema_version": SKILL_DISCOVERY_SCHEMA_V80,
        "synthetic_verification_only": bool(allow_cpu_for_unit_test),
        "functional_test_locked": bool(manifest["functional_test_locked"]),
        "manifest_sha256": str(manifest["manifest_sha256"]),
        "manifest_independently_authenticated": bool(manifest["independently_authenticated"]),
        "functional_test_touched": False,
        "prompt_policy": "example_conditioned_first_assert",
        "sandbox_trust_boundary": SANDBOX_TRUST_BOUNDARY_V80,
        "mechanistic_control_scope": {
            "executed_controls": [
                "monotone_layer_map",
                "measured_ffn_dp_path",
                "procrustes_ridge_cca_alignments",
                "cross_lora_subspace_baseline",
                "multi_seed_haar_nulls_3seeds",
                "gkd_byte_jsd_extension" if gkd_ext_rep is not None else "native_ce_seven_arms_only",
            ],
            "deferred_optional_controls": [
                "dense_recipient_checkpoint_control",
                "recurrent_history_twins_probe",
                "full_3x3_rollout_factorial",
            ],
        },
        "base_hf": str(base_hf),
        "coder_hf": str(coder_hf),
        "recipient_hf": str(recipient_hf),
        "config": cfg_full,
        "topology": {
            "base_layers": src["n_src_layers"],
            "coder_layers": src["n_src_layers"],
            "recipient_layers": int(recip_info["num_layers"]),
            "recipient_gdn_layers": sum(1 for k in recip_kinds if k == "gdn"),
            "recipient_full_attn_layers": sum(1 for k in recip_kinds if k == "full_attn"),
            "selected_recipient_layers": rec_layer_idxs,
            "selected_recipient_mixer_kinds": [recip_kinds[i] for i in rec_layer_idxs],
        },
        "dev_counts": dict(manifest["counts"]),
        "consumed_task_ids": {
            "cal_train": [r["task_id"] for r in src["cal_tasks"]],
            "internal_val_sel": [r["task_id"] for r in src["sel_tasks"]],
            "internal_val_diag": [r["task_id"] for r in src["diag_tasks"]],
            "functional_val": [r["task_id"] for r in val_tasks],
        },
        "stage0_source_eligibility": src["stage0"],
        "stage_a_specialization": {
            "parameter_census": src["census"],
            "local_vs_drift": src["ld_rep"],
            "pathway_interaction": src["pathway"],
        },
        "stage_b_functional_transport": {
            "layer_map_monotone": [list(g) for g in layer_map],
            "monotone_dp_path": (
                [int(x) for x in dp_path.tolist()] if isinstance(dp_path, Tensor) else list(dp_path)
            ),
            "alignment_procrustes_orth_err": float(al_proc["orth_err"].item()),
            "alignment_heldout_procrustes_err": float(al_val["heldout_recon_rel_err"].item()),
            "alignment_heldout_ridge_err": float(al_val_ridge["heldout_recon_rel_err"].item()),
            "alignment_cca_recon_err": float(al_cca["recon_rel_err"].item()),
            "cross_lora_baseline_ok": bool(cl_rep["ok"].item()),
            "direct_residual_injection": {
                "base_sel_nll_per_byte": float(sel_base_nll_per_byte),
                "by_alpha": dict(inj_losses),
            },
            "mean_e_access": float(mean_e_acc),
            "mean_e_rank": float(mean_e_rk),
            "null_seeds": [cfg.seed + s for s in DEFAULT_NULL_SEEDS_V80],
            "null_mean_directional_overlap_cos": sum(null_overlaps) / float(len(null_overlaps)),
            "null_rms_all_matched": True,
            "donor_trajectories": src["donor_traj_meta"],
            "baseline_byte_jsd": float(byte_div_base["jsd_mean"].item()),
            "baseline_byte_entropy_donor": float(byte_div_base["entropy_donor_mean"].item()),
            "transport_build_sec": float(transport_build_sec),
        },
        "stage_c_seven_arm_matrix": {
            "arm_outcomes": dict(arm_outcomes),
            "arm_gates": dict(arm_gates),
            "arm_wall_sec": dict(arm_wall),
            "null_seed_outcomes": dict(null_seed_outcomes),
            "train_logs": dict(arm_train_logs),
            "contrasts": dict(contrasts),
            "gkd_extension": gkd_ext_rep,
        },
        "lean_bridge_observables": {
            "tangent_linearity_and_barrier": dict(tangent_rep),
            "multi_partition_chain_rule": dict(chain_rep),
            "greedy_syntax_margin_stability": dict(margin_rep),
        },
        "diagnosis": dict(diagnosis),
        "admission_plan": dict(admission),
        "load_sec": float(load_sec),
        "total_wall_sec": float(total_wall),
        "gpu_telemetry": dict(gpu_telem),
        "provenance": build_run_provenance_v80(
            entrypoint="chord_v80.skill_discovery.live_runner:run_live_hf_discovery_v80",
            source_paths=[
                "src/chord_v80/skill_discovery",
                "benchmarks/v7_0_transport/skill_transfer_discovery_v80.py",
                "src/chord_v80/numerics/jacobi.py",
                "src/chord_v80/numerics/cholesky_woodbury.py",
                "src/chord_v80/numerics/triton_eigh.py",
                "src/chord_v80/numerics/chunked_kl.py",
            ],
            model_id=f"{base_hf}->{coder_hf}->{recipient_hf}",
            model_revisions=dict(revs),
            dataset_splits=manifest["splits"],
            seeds={"main": cfg.seed, **{f"null_{i}": cfg.seed + s for i, s in enumerate(DEFAULT_NULL_SEEDS_V80)}},
            extra={
                "functional_test_locked": bool(manifest["functional_test_locked"]),
                "manifest_sha256": str(manifest["manifest_sha256"]),
                "manifest_independently_authenticated": bool(manifest["independently_authenticated"]),
                "synthetic_verification_only": bool(allow_cpu_for_unit_test),
                "max_seq_len": int(max_seq_len),
                "max_census_gram_dim": int(max_census_gram_dim),
                "n_selected_sites": int(n_selected_sites),
            },
        ),
    }
