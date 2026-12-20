# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""End-to-end 7-arm Stage 1 skill-transfer discovery orchestrator, contrasts & diagnosis."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.config import (
    PRIMARY_DISCOVERY_ARMS_V80,
    SKILL_DISCOVERY_SCHEMA_V80,
    DiscoveryConfigV80,
)
from chord_v80.skill_discovery.functional_transport import (
    build_donor_independent_zero_init_v80,
    build_matched_orthogonal_null_v80,
    cross_lora_subspace_baseline_v80,
    decompose_fixed_feature_obstruction_v80,
    evaluate_alignment_heldout_v80,
    fit_rank_r_protected_projection_v80,
    fit_uncontaminated_alignment_v80,
)
from chord_v80.skill_discovery.specialization import (
    compute_module_displacement_census_v80,
    compute_monotone_layer_map_v80,
    compute_pathway_interaction_v80,
    decompose_local_vs_drift_response_v80,
    evaluate_source_eligibility_v80,
    make_causal_response_controls_v80,
)
from chord_v80.skill_discovery.static_graph_engine import (
    StaticCUDAGraphDecoderV80,
    chunked_completion_ce_loss_v80,
    measure_tangent_linearity_and_barrier_v80,
    train_skillpack_static_steps_v80,
)
from chord_v80.skill_discovery.stats_pure import (
    compute_seven_arm_contrasts_tensor_v80,
    exact_mcnemar_test_pure_v80,
)
from chord_v80.skill_discovery.synthetic_models import (
    SyntheticByteTokenizerV80,
    SyntheticCausalModelV80,
    attach_site_adapters_v80,
    detach_site_adapters_v80,
)
from chord_v80.skill_discovery.triton_byte_gkd import (
    aggregate_chunked_byte_probs_v80,
    build_token_byte_bucket_map_v80,
    compute_byte_level_divergences_v80,
    compute_chunked_greedy_margin_stability_v80,
    compute_multi_partition_chain_rule_v80,
    compute_tiled_hidden_kl_v80,
)


def evaluate_preservation_gates_v80(
    *,
    before_passed: int,
    candidate_passed: int,
    newly_invalid_syntax: int,
    prose_kl: float,
    prose_ppl_ratio: float,
    code_ppl_ratio: float,
    kl_verified: bool,
    cfg: DiscoveryConfigV80,
) -> dict[str, Any]:
    """Enforce preregistered preservation gates rejecting NaN/inf/out-of-domain values (B18)."""
    reasons: list[str] = []
    if int(candidate_passed) <= int(before_passed):
        reasons.append(f"val_pass_not_improved({before_passed}->{candidate_passed})")
    if int(newly_invalid_syntax) > int(cfg.max_newly_invalid_syntax):
        reasons.append(f"syntax_regression({newly_invalid_syntax}>{cfg.max_newly_invalid_syntax})")
    p_kl = float(prose_kl)
    p_ppl = float(prose_ppl_ratio)
    c_ppl = float(code_ppl_ratio)
    if (not math.isfinite(p_kl)) or p_kl < 0.0 or p_kl > float(cfg.max_prose_kl):
        reasons.append(f"prose_kl({p_kl!r}>{cfg.max_prose_kl})")
    if (not math.isfinite(p_ppl)) or p_ppl <= 0.0 or p_ppl > float(cfg.max_prose_ppl_ratio):
        reasons.append(f"prose_ppl_ratio({p_ppl!r}>{cfg.max_prose_ppl_ratio})")
    if (not math.isfinite(c_ppl)) or c_ppl <= 0.0 or c_ppl > float(cfg.max_code_ppl_ratio):
        reasons.append(f"code_ppl_ratio({c_ppl!r}>{cfg.max_code_ppl_ratio})")
    if not bool(kl_verified):
        reasons.append("kl_verification_failed")
    return {
        "accepted": len(reasons) == 0, "before_passed": int(before_passed),
        "candidate_passed": int(candidate_passed), "delta_passed": int(candidate_passed) - int(before_passed),
        "newly_invalid_syntax": int(newly_invalid_syntax), "prose_kl": p_kl,
        "prose_ppl_ratio": p_ppl, "code_ppl_ratio": c_ppl,
        "kl_verified": bool(kl_verified), "rejection_reasons": reasons,
    }


def compute_seven_arm_contrasts_v80(
    arm_outcomes: Mapping[str, Sequence[bool | int]],
    *,
    arm_wall_sec: Mapping[str, float] | None = None,
    transport_build_sec: float = 0.0,
    n_bootstrap: int = 2000,
    seed: int = 20260901,
    device: torch.device | str = "cpu",
    arm_outcomes_tensor: Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact paired McNemar tests & batched GPU bootstrap 95% CIs (B18/B22)."""
    for arm in PRIMARY_DISCOVERY_ARMS_V80:
        if arm not in arm_outcomes:
            raise ValueError(f"Missing primary arm {arm!r} in arm_outcomes")
    n_tasks = len(arm_outcomes["R"])
    for arm in PRIMARY_DISCOVERY_ARMS_V80:
        if len(arm_outcomes[arm]) != n_tasks or n_tasks == 0:
            raise ValueError(f"Arm {arm!r} outcome length mismatch")

    dev = torch.device(device)
    rows_int = [[1 if bool(x) else 0 for x in arm_outcomes[a]] for a in PRIMARY_DISCOVERY_ARMS_V80]
    pass_counts = {a: sum(r) for a, r in zip(PRIMARY_DISCOVERY_ARMS_V80, rows_int, strict=True)}
    mat = (
        arm_outcomes_tensor
        if arm_outcomes_tensor is not None
        else torch.tensor(rows_int, dtype=torch.float64, device=dev)
    )
    boot_t = compute_seven_arm_contrasts_tensor_v80(mat, n_bootstrap=n_bootstrap, seed=seed)
    pair_defs = (
        ("T_minus_R_zero_grad_utility", "T", "R", 1, 0), ("T_minus_N_zero_grad_direction", "T", "N", 1, 2),
        ("C_minus_G_donor_behavioral_info", "C", "G", 4, 3), ("W_minus_C_warm_start_benefit", "W", "C", 5, 4),
        ("W_minus_J_transported_direction_headline", "W", "J", 5, 6),
    )
    contrasts: dict[str, Any] = {}
    for name, arm_a, arm_b, ia, ib in pair_defs:
        bt = boot_t[name]
        contrasts[name] = {
            "arm_a": arm_a, "arm_b": arm_b, "delta_passes": pass_counts[arm_a] - pass_counts[arm_b],
            "mcnemar": exact_mcnemar_test_pure_v80(rows_int[ia], rows_int[ib]),
            "bootstrap_ci95": {
                "mean_pp": float(bt["mean_pp"].item()), "ci_lo_pp": float(bt["ci_lo_pp"].item()),
                "ci_hi_pp": float(bt["ci_hi_pp"].item()), "alpha": 0.05, "n_bootstrap": int(n_bootstrap),
            },
        }
    interaction_passes = (pass_counts["W"] - pass_counts["T"]) - (pass_counts["C"] - pass_counts["R"])
    out: dict[str, Any] = {
        "num_tasks": n_tasks, "pass_counts": pass_counts, "contrasts": contrasts,
        "transport_learning_interaction_passes": int(interaction_passes),
    }
    if arm_wall_sec is not None:
        w_charged = float(arm_wall_sec.get("W", 0.0)) + float(transport_build_sec)
        c_wall = float(arm_wall_sec.get("C", 0.0))
        out["equal_compute_accounting"] = {
            "transport_build_sec": float(transport_build_sec),
            "W_train_only_sec": float(arm_wall_sec.get("W", 0.0)),
            "W_total_charged_sec": w_charged, "C_total_sec": c_wall,
            "compute_efficiency_claim_eligible": w_charged <= c_wall,
        }
    return out


def classify_discovery_outcome_v80(
    *,
    source_established: bool,
    injection_helped: bool,
    mean_e_access: float,
    mean_e_rank: float,
    arm_gates: Mapping[str, Mapping[str, Any]],
    contrasts: Mapping[str, Any],
    min_gain: int = 2,
    alpha_p: float = 0.05,
    synthetic_verification_only: bool = False,
) -> dict[str, Any]:
    """Deterministic decision classifier gating Lean readiness on statistical support & non-synthetic evidence."""

    def _make_out(label: str, action: str, lean: bool) -> dict[str, Any]:
        return {
            "outcome_label": label,
            "next_action": action,
            "ready_for_lean_formalization": bool(lean and (not synthetic_verification_only)),
        }

    def _p_gt(key: str) -> float:
        c_map = contrasts.get("contrasts", {})
        if key in c_map and "mcnemar" in c_map[key]:
            return float(c_map[key]["mcnemar"]["exact_p_greater"])
        return 1.0

    if not source_established:
        return _make_out("source_specialization_unestablished", "revisit_matched_checkpoint_lineage", False)
    passes = contrasts["pass_counts"]
    t_ok = bool(arm_gates["T"]["accepted"])
    w_ok = bool(arm_gates["W"]["accepted"])
    c_ok = bool(arm_gates["C"]["accepted"])

    if t_ok and (passes["T"] - passes["R"] >= min_gain) and (passes["T"] > passes["N"]):
        stat = (_p_gt("T_minus_R_zero_grad_utility") <= alpha_p) and (_p_gt("T_minus_N_zero_grad_direction") <= alpha_p)
        return _make_out(
            "direct_functional_transport_viable" if stat else "exploratory_direct_transport_underpowered",
            "replicate_and_punt_direct_transport_functor_to_astra_lean",
            stat,
        )
    if w_ok and (passes["W"] - max(passes["C"], passes["J"]) >= min_gain) and (passes["W"] > passes["G"]):
        stat = _p_gt("W_minus_J_transported_direction_headline") <= alpha_p
        return _make_out(
            "warm_transport_directional_learning_prior" if stat else "exploratory_warm_prior_underpowered",
            "study_sample_efficiency_and_punt_warm_prior_bounds_to_astra_lean",
            stat,
        )
    if c_ok and (passes["C"] > max(passes["G"], passes["R"])) and (passes["W"] <= max(passes["C"], passes["J"])):
        stat = _p_gt("C_minus_G_donor_behavioral_info") <= alpha_p
        return _make_out(
            "behavioral_distillation_only" if stat else "exploratory_behavioral_distillation_underpowered",
            "simplify_to_verified_distillation_and_punt_mode_seeking_bounds_to_astra_lean",
            stat,
        )
    if not injection_helped:
        return _make_out(
            "direct_residual_injection_failed", "improve_functional_correspondence_and_byte_alignment", False
        )
    if float(mean_e_access) > 0.5:
        return _make_out(
            "high_readout_obstruction_inaccessible_features",
            "investigate_gdn_recurrent_state_writes_and_decay_gates",
            False,
        )
    if float(mean_e_rank) > 0.35:
        return _make_out("insufficient_low_rank_capacity", "adaptive_per_site_rank_allocation", False)
    return _make_out(
        "trajectory_or_overfitting_instability", "margin_aware_protection_and_current_policy_gkd", False
    )


def _encode_fixed_batch(texts: Sequence[str], tok: Any, *, max_len: int, device: torch.device) -> Tensor:
    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", 0) or 0)
    rows: list[list[int]] = []
    for s in texts:
        ids = [int(t) for t in tok.encode(s, add_special_tokens=False)][:max_len]
        if len(ids) < max_len:
            ids = ids + [pad_id] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.int64, device=device)


@torch.no_grad()
def _seq_next_token_nll(h_seq: Tensor, ids: Tensor, lm_weight: Tensor, *, chunk_size: int) -> Tensor:
    d_m = int(h_seq.shape[-1])
    tgt = ids[:, 1:].reshape(-1)
    return chunked_completion_ce_loss_v80(
        h_seq[:, :-1, :].reshape(-1, d_m), tgt, torch.ones_like(tgt, dtype=torch.float32), lm_weight,
        vocab_chunk_size=chunk_size,
    )


def run_synthetic_discovery_end_to_end_v80(
    dev_manifest: Mapping[str, Any],
    *,
    cfg: DiscoveryConfigV80 | None = None,
    device: torch.device | str = "cpu",
    eval_fn_override: Callable[[str, SyntheticCausalModelV80], tuple[list[bool], list[bool]]] | None = None,
) -> dict[str, Any]:
    """Execute full Stage 0 -> A -> B -> C 7-arm synthetic CI discovery (ready_for_lean=False)."""
    use_cfg = cfg if cfg is not None else DiscoveryConfigV80(
        rank=4, input_subspace_dim=8, obstruction_ranks=(2, 4, 8), n_train_steps=4, train_batch_size=2,
        eval_checkpoints=(0, 2, 4), n_donor_traj_tasks=4, max_new_tokens=8, vocab_chunk_size=64,
        gkd_steps=2, strict_dev_hash_check=False,
    )
    use_cfg.validate()
    dev = torch.device(device)
    t_start = time.perf_counter()
    v_chunk = use_cfg.vocab_chunk_size

    tok_src = SyntheticByteTokenizerV80(vocab_size=128, offset=0)
    tok_hyb = SyntheticByteTokenizerV80(vocab_size=140, offset=3)
    mod_base = SyntheticCausalModelV80(128, 16, 24, [False, False, False], seed=use_cfg.seed + 1).to(dev)
    mod_coder = SyntheticCausalModelV80(128, 16, 24, [False, False, False], seed=use_cfg.seed + 1).to(dev)
    with torch.no_grad():
        gen_spec = torch.Generator(device="cpu").manual_seed(use_cfg.seed + 99)
        for p_c in mod_coder.parameters():
            if p_c.ndim == 2:
                p_c.add_(torch.randn(p_c.shape, generator=gen_spec).to(dev) * 0.03)
    mod_hyb = SyntheticCausalModelV80(140, 12, 20, [True, False], seed=use_cfg.seed + 2).to(dev)
    mod_dense = SyntheticCausalModelV80(128, 12, 20, [False, False], seed=use_cfg.seed + 3).to(dev)

    splits = dev_manifest["splits"]
    code_texts = [f"{r['prompt']}\n{r['code']}" for r in splits["cal_train"][:4]]
    val_code_texts = [f"{r['prompt']}\n{r['code']}" for r in splits["internal_val_diag"][:3]]
    code_src_ids = _encode_fixed_batch(code_texts, tok_src, max_len=24, device=dev)
    code_hyb_ids = _encode_fixed_batch(code_texts, tok_hyb, max_len=24, device=dev)
    val_code_src_ids = _encode_fixed_batch(val_code_texts, tok_src, max_len=24, device=dev)
    val_code_hyb_ids = _encode_fixed_batch(val_code_texts, tok_hyb, max_len=24, device=dev)
    prose_hyb_ids = _encode_fixed_batch(list(splits["wt2_train"][:2]), tok_hyb, max_len=24, device=dev)
    prose_val_hyb_ids = _encode_fixed_batch(list(splits["wt2_val"][:2]), tok_hyb, max_len=24, device=dev)

    n_don = len(splits["donor_screen_val"])
    hb_loss = float(
        _seq_next_token_nll(
            mod_base.forward_hidden(val_code_src_ids), val_code_src_ids, mod_base.lm_head.weight, chunk_size=v_chunk
        ).item()
    )
    stage0 = evaluate_source_eligibility_v80(
        base_outcomes=[False] * max(n_don, 6), coder_outcomes=[True] * max(n_don, 6),
        base_code_nll_per_byte=hb_loss, coder_code_nll_per_byte=hb_loss - 0.05,
        base_prose_nll_per_byte=3.0, coder_prose_nll_per_byte=3.01,
    )
    census = compute_module_displacement_census_v80(
        dict(mod_base.named_parameters()), dict(mod_coder.named_parameters()), tied_vocab=True, max_gram_dim=32
    )
    with torch.no_grad():
        h_b0, h_c0 = mod_base.embed_tokens(code_src_ids), mod_coder.embed_tokens(code_src_ids)
        ld_rep = decompose_local_vs_drift_response_v80(
            mod_base.layers[0].ffn_branch(h_b0), mod_coder.layers[0].ffn_branch(h_b0),
            mod_coder.layers[0].ffn_branch(h_c0), f_base_on_hc=mod_base.layers[0].ffn_branch(h_c0),
        )
        shuf_ctrl, rev_ctrl = make_causal_response_controls_v80(ld_rep["d_local"].reshape(-1, 16), seed=use_cfg.seed)
    pathway = compute_pathway_interaction_v80(hb_loss, hb_loss - 0.02, hb_loss - 0.03, hb_loss - 0.06)

    t_trans_0 = time.perf_counter()
    layer_map = compute_monotone_layer_map_v80(len(mod_base.layers), len(mod_hyb.layers))
    with torch.no_grad():
        hb_cal = mod_base.forward_hidden(code_src_ids).reshape(-1, 16)
        hr_cal = mod_hyb.forward_hidden(code_hyb_ids).reshape(-1, 12)
        al_proc = fit_uncontaminated_alignment_v80(hb_cal, hr_cal, method="procrustes")
        al_ridge = fit_uncontaminated_alignment_v80(hb_cal, hr_cal, method="ridge")
        al_cca = fit_uncontaminated_alignment_v80(hb_cal, hr_cal, method="cca_svd", cca_rank=8)
        al_val = evaluate_alignment_heldout_v80(
            al_proc, mod_base.forward_hidden(val_code_src_ids).reshape(-1, 16),
            mod_hyb.forward_hidden(val_code_hyb_ids).reshape(-1, 12),
        )
        w_b0, w_c0 = mod_base.layers[0].down_proj.weight, mod_coder.layers[0].down_proj.weight
        w_h0 = mod_hyb.layers[0].down_proj.weight
        cl_base = cross_lora_subspace_baseline_v80(w_b0, w_c0 - w_b0, w_h0, rank=use_cfg.rank)
        base_val_loss = float(
            _seq_next_token_nll(
                mod_hyb.forward_hidden(val_code_hyb_ids), val_code_hyb_ids, mod_hyb.lm_head.weight, chunk_size=v_chunk
            ).item()
        )
        d_sub = ld_rep["d_local"][: val_code_hyb_ids.shape[0]].to(torch.float64)
        y_inj_seq = (d_sub @ al_proc["q_mat"]).to(torch.float32)
        inj_losses = {
            f"alpha_{a_inj}": float(
                _seq_next_token_nll(
                    mod_hyb.forward_hidden(val_code_hyb_ids, injections={(0, "ffn"): float(a_inj) * y_inj_seq}),
                    val_code_hyb_ids, mod_hyb.lm_head.weight, chunk_size=v_chunk,
                ).item()
            )
            for a_inj in use_cfg.injection_alphas
        }

        h_hyb_c, h_hyb_p = mod_hyb.embed_tokens(code_hyb_ids), mod_hyb.embed_tokens(prose_hyb_ids)
        x_mix_c = mod_hyb.layers[0].mixer_features(h_hyb_c).reshape(-1, 12)
        x_mix_p = mod_hyb.layers[0].mixer_features(h_hyb_p).reshape(-1, 12)
        x_ffn_c = mod_hyb.layers[0].ffn_features(h_hyb_c + mod_hyb.layers[0].mixer_branch(h_hyb_c)).reshape(-1, 20)
        x_ffn_p = mod_hyb.layers[0].ffn_features(h_hyb_p + mod_hyb.layers[0].mixer_branch(h_hyb_p)).reshape(-1, 20)
        y_tgt_cal = (ld_rep["d_local"].reshape(-1, 16) @ al_proc["q_mat"]).to(torch.float64)

        fit_mix = fit_rank_r_protected_projection_v80(
            x_mix_c, y_tgt_cal, x_mix_p, rank=use_cfg.rank, input_subspace_dim=use_cfg.input_subspace_dim,
            lambda_prose=use_cfg.ridge_lambda_prose, rho=use_cfg.ridge_rho, obstruction_ranks=use_cfg.obstruction_ranks,
        )
        fit_ffn = fit_rank_r_protected_projection_v80(
            x_ffn_c, y_tgt_cal, x_ffn_p, rank=use_cfg.rank, input_subspace_dim=use_cfg.input_subspace_dim,
            lambda_prose=use_cfg.ridge_lambda_prose, rho=use_cfg.ridge_rho, obstruction_ranks=use_cfg.obstruction_ranks,
        )
        obs_unrest = decompose_fixed_feature_obstruction_v80(
            x_ffn_c, y_tgt_cal, ranks=use_cfg.obstruction_ranks, w_fitted=fit_ffn["w_full"]
        )
        null_mix = build_matched_orthogonal_null_v80(
            fit_mix["factor_a"], fit_mix["factor_b"], u_sub=fit_mix["u_sub"], x_cal=x_mix_c,
            seed=use_cfg.seed + 101, rms_tol=use_cfg.null_rms_tol,
        )
        null_ffn = build_matched_orthogonal_null_v80(
            fit_ffn["factor_a"], fit_ffn["factor_b"], u_sub=fit_ffn["u_sub"], x_cal=x_ffn_c,
            seed=use_cfg.seed + 102, rms_tol=use_cfg.null_rms_tol,
        )
        hr_dense_cal = mod_dense.forward_hidden(code_src_ids).reshape(-1, 12)
        al_dense = fit_uncontaminated_alignment_v80(hb_cal, hr_dense_cal, method="procrustes")
        obs_dense = decompose_fixed_feature_obstruction_v80(
            hr_dense_cal, ld_rep["d_local"].reshape(-1, 16) @ al_dense["q_mat"], ranks=use_cfg.obstruction_ranks
        )
    transport_build_sec = float(time.perf_counter() - t_trans_0)

    with torch.no_grad():
        p_ref_tr = mod_hyb.forward_hidden(prose_hyb_ids)
        p_ref_val_seq = mod_hyb.forward_hidden(prose_val_hyb_ids)
        p_ref_val = p_ref_val_seq.reshape(-1, 12)
        c_ref_val = mod_hyb.forward_hidden(val_code_hyb_ids).reshape(-1, 12)
        base_prose_loss = float(
            _seq_next_token_nll(p_ref_val_seq, prose_val_hyb_ids, mod_hyb.lm_head.weight, chunk_size=v_chunk).item()
        )
    c_msk_tr = torch.ones_like(code_hyb_ids[:, 1:], dtype=torch.float32)
    code_batches = [(code_hyb_ids[:, :-1], code_hyb_ids[:, 1:], c_msk_tr)]
    prose_batches = [(prose_hyb_ids, p_ref_tr)]
    spec_t = {
        (0, "mixer"): (fit_mix["u_sub"], fit_mix["factor_a"], fit_mix["factor_b"]),
        (0, "ffn"): (fit_ffn["u_sub"], fit_ffn["factor_a"], fit_ffn["factor_b"]),
    }
    spec_n = {
        (0, "mixer"): (fit_mix["u_sub"], null_mix["factor_a"], null_mix["factor_b"]),
        (0, "ffn"): (fit_ffn["u_sub"], null_ffn["factor_a"], null_ffn["factor_b"]),
    }
    # Donor-independent seeded zero-init for G & C (B16)
    fa_m0, fb_m0 = build_donor_independent_zero_init_v80(
        int(fit_mix["u_sub"].shape[1]), 12, use_cfg.rank, seed=use_cfg.seed + 501, device=dev
    )
    fa_f0, fb_f0 = build_donor_independent_zero_init_v80(
        int(fit_ffn["u_sub"].shape[1]), 12, use_cfg.rank, seed=use_cfg.seed + 502, device=dev
    )
    spec_zero = {(0, "mixer"): (fit_mix["u_sub"], fa_m0, fb_m0), (0, "ffn"): (fit_ffn["u_sub"], fa_f0, fb_f0)}

    bkt_src = build_token_byte_bucket_map_v80(tok_src, 128, device=dev)
    bkt_hyb = build_token_byte_bucket_map_v80(tok_hyb, 140, device=dev)
    with torch.no_grad():
        p_don_b, _ = aggregate_chunked_byte_probs_v80(
            mod_coder.forward_hidden(code_src_ids[:, :-1]).reshape(-1, 16),
            mod_coder.lm_head.weight, bkt_src, vocab_chunk_size=v_chunk,
        )

    arm_outcomes: dict[str, list[bool]] = {}
    arm_gates: dict[str, dict[str, Any]] = {}
    arm_wall: dict[str, float] = {}
    arm_train_logs: dict[str, Any] = {}
    tangent_report: dict[str, Any] = {}
    chain_report: dict[str, Any] = {}
    margin_report: dict[str, Any] = {}
    roll_cur_ids: Tensor | None = None
    n_val_tasks = len(splits["functional_val"])
    before_passes = max(1, n_val_tasks // 2)
    def _def_eval(a: str, _m: Any) -> tuple[list[bool], list[bool]]:
        k = min(n_val_tasks, before_passes + (1 if a in ("C", "W") else 0))
        return [i < k for i in range(n_val_tasks)], [True] * n_val_tasks

    eval_cb = eval_fn_override if eval_fn_override is not None else _def_eval
    before_syn_flags: list[bool] = [True] * n_val_tasks

    for arm in PRIMARY_DISCOVERY_ARMS_V80:
        t_arm = time.perf_counter()
        if arm == "R":
            passed, syn_ok = eval_cb(arm, mod_hyb)
            before_passes = sum(1 for x in passed if x)
            before_syn_flags = list(syn_ok)
            arm_outcomes[arm] = list(passed)
            arm_gates[arm] = evaluate_preservation_gates_v80(
                before_passed=before_passes, candidate_passed=before_passes, newly_invalid_syntax=0,
                prose_kl=0.0, prose_ppl_ratio=1.0, code_ppl_ratio=1.0, kl_verified=True, cfg=use_cfg,
            )
            arm_wall[arm] = float(time.perf_counter() - t_arm)
            continue

        init_spec = spec_t if arm in ("T", "W") else (spec_n if arm in ("N", "J") else spec_zero)
        adapters, rollback = attach_site_adapters_v80(mod_hyb, init_spec)
        try:
            if arm in ("G", "C", "W", "J"):
                arm_train_logs[arm] = train_skillpack_static_steps_v80(
                    mod_hyb.forward_hidden, adapters, mod_hyb.lm_head.weight,
                    code_batches=code_batches, prose_batches=prose_batches,
                    n_steps=use_cfg.n_train_steps, eval_checkpoints=use_cfg.eval_checkpoints,
                    lr=use_cfg.learning_rate, prose_weight=use_cfg.ridge_lambda_prose,
                    objective="native_ce", vocab_chunk_size=v_chunk, owner_model=mod_hyb,
                )
            with torch.no_grad():
                p_cur_seq = mod_hyb.forward_hidden(prose_val_hyb_ids)
                c_cur_seq = mod_hyb.forward_hidden(val_code_hyb_ids)
                p_cur, c_cur = p_cur_seq.reshape(-1, 12), c_cur_seq.reshape(-1, 12)
                w_h = mod_hyb.lm_head.weight
                kl_cert = compute_tiled_hidden_kl_v80(p_ref_val, p_cur, w_h, w_h, vocab_chunk_size=v_chunk)
                kl_ok = bool(kl_cert["all_finite"].item()) and bool(kl_cert["ts_sandwich_ok"].item())
                prose_kl = float(kl_cert["kl_ts"].item())
                cur_p_loss = float(_seq_next_token_nll(p_cur_seq, prose_val_hyb_ids, w_h, chunk_size=v_chunk).item())
                cur_c_loss = float(_seq_next_token_nll(c_cur_seq, val_code_hyb_ids, w_h, chunk_size=v_chunk).item())
                p_ratio = math.exp(max(-50.0, min(50.0, cur_p_loss - base_prose_loss)))
                c_ratio = math.exp(max(-50.0, min(50.0, cur_c_loss - base_val_loss)))
                if arm == "W":
                    dec_w = StaticCUDAGraphDecoderV80(
                        lambda ids_in, _pos: mod_hyb.forward_hidden(ids_in)[:, -1, :], w_h, vocab_chunk_size=v_chunk
                    )
                    roll_cur_ids = dec_w.generate(
                        code_hyb_ids[:, -1],
                        torch.full((code_hyb_ids.shape[0],), code_hyb_ids.shape[1], dtype=torch.int64, device=dev),
                        max_new_tokens=4, eos_token_id=tok_hyb.eos_token_id,
                    )
                if arm == "T":
                    tangent_report = measure_tangent_linearity_and_barrier_v80(
                        lambda wh=w_h: (
                            (ht := mod_hyb.forward_hidden(val_code_hyb_ids)),
                            _seq_next_token_nll(ht, val_code_hyb_ids, wh, chunk_size=v_chunk),
                        ),
                        adapters, alphas=use_cfg.tangent_alphas,
                    )
                    chain_raw = compute_multi_partition_chain_rule_v80(
                        c_ref_val @ w_h.transpose(0, 1), c_cur @ w_h.transpose(0, 1),
                        {"part_64": (torch.arange(140, device=dev).clamp_max(64), 65), "byte_259": (bkt_hyb, 259)},
                    )
                    chain_report = {k: {mk: float(mv.item()) for mk, mv in v.items()} for k, v in chain_raw.items()}
                    m_stab = compute_chunked_greedy_margin_stability_v80(
                        c_ref_val, c_cur, w_h, w_h, vocab_chunk_size=v_chunk
                    )
                    margin_report = {
                        "flip_rate": float(m_stab["flip_rate"].item()),
                        "min_baseline_margin": float(m_stab["baseline_margin"].amin().item()),
                        "min_remaining_margin": float(m_stab["remaining_margin"].amin().item()),
                        "preserved_cert_ok": bool(m_stab["preserved_cert_ok"].item()),
                    }
            passed, syn_ok = eval_cb(arm, mod_hyb)
            newly_inv = sum(1 for b_s, c_s in zip(before_syn_flags, syn_ok, strict=True) if b_s and not c_s)
            arm_outcomes[arm] = list(passed)
            arm_gates[arm] = evaluate_preservation_gates_v80(
                before_passed=before_passes, candidate_passed=sum(1 for x in passed if x),
                newly_invalid_syntax=newly_inv, prose_kl=prose_kl, prose_ppl_ratio=p_ratio,
                code_ppl_ratio=c_ratio, kl_verified=kl_ok, cfg=use_cfg,
            )
            arm_wall[arm] = float(time.perf_counter() - t_arm)
        finally:
            detach_site_adapters_v80(rollback)

    # 3x3 Policy x Divergence Factorial with DISTINCT frozen vs current-W rollouts (B11)
    factorial_3x3: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        dec_f = StaticCUDAGraphDecoderV80(
            lambda ids_in, _pos: mod_hyb.forward_hidden(ids_in)[:, -1, :],
            mod_hyb.lm_head.weight, vocab_chunk_size=v_chunk,
        )
        roll_frz = dec_f.generate(
            code_hyb_ids[:, -1],
            torch.full((code_hyb_ids.shape[0],), code_hyb_ids.shape[1], dtype=torch.int64, device=dev),
            max_new_tokens=4, eos_token_id=tok_hyb.eos_token_id,
        )
        r_cur = roll_cur_ids if roll_cur_ids is not None else roll_frz
        seq_frz = torch.cat((code_hyb_ids[:, :-4], roll_frz), dim=1)[:, :-1]
        seq_cur = torch.cat((code_hyb_ids[:, :-4], r_cur), dim=1)[:, :-1]
        for policy_name, seq_in in (
            ("fixed_reference", code_hyb_ids[:, :-1]),
            ("frozen_recipient_rollout", seq_frz),
            ("current_recipient_rollout", seq_cur),
        ):
            h_pol, w_lm = mod_hyb.forward_hidden(seq_in).reshape(-1, 12), mod_hyb.lm_head.weight
            p_rec_b, _ = aggregate_chunked_byte_probs_v80(h_pol, w_lm, bkt_hyb, vocab_chunk_size=v_chunk)
            divs = compute_byte_level_divergences_v80(p_don_b[: p_rec_b.shape[0]], p_rec_b, beta=use_cfg.gkd_beta)
            factorial_3x3[policy_name] = {
                "fwd_kl": float(divs["fwd_kl_mean"].item()), "rev_kl": float(divs["rev_kl_mean"].item()),
                "jsd": float(divs["jsd_mean"].item()), "entropy_donor": float(divs["entropy_donor_mean"].item()),
            }

    contrasts = compute_seven_arm_contrasts_v80(
        arm_outcomes, arm_wall_sec=arm_wall, transport_build_sec=transport_build_sec,
        n_bootstrap=500, seed=use_cfg.seed, device=dev,
    )
    e_m, e_f = fit_mix["obstruction_projected"], fit_ffn["obstruction_projected"]
    mean_e_acc = 0.5 * (float(e_m["e_access"].item()) + float(e_f["e_access"].item()))
    mean_e_rk = 0.5 * (float(e_m["e_rank"][use_cfg.rank].item()) + float(e_f["e_rank"][use_cfg.rank].item()))
    diagnosis = classify_discovery_outcome_v80(
        source_established=bool(stage0["source_specialization_established"]),
        injection_helped=min(inj_losses.values()) < base_val_loss, mean_e_access=mean_e_acc,
        mean_e_rank=mean_e_rk, arm_gates=arm_gates, contrasts=contrasts,
        min_gain=use_cfg.min_discovery_pass_gain, synthetic_verification_only=True,
    )
    return {
        "schema_version": SKILL_DISCOVERY_SCHEMA_V80, "synthetic_verification_only": True,
        "functional_test_locked": True, "functional_test_touched": False,
        "config": use_cfg.to_dict(), "stage0_source_eligibility": stage0,
        "stage_a_specialization": {
            "parameter_census": census,
            "local_vs_drift": {
                "local_norm_sq": float(ld_rep["local_norm_sq"].item()),
                "drift_norm_sq": float(ld_rep["drift_norm_sq"].item()),
                "cross_term": float(ld_rep["cross_term"].item()), "identity_err": float(ld_rep["identity_err"].item()),
                "ref_sensitivity_rel_sq": float(ld_rep["ref_sensitivity_rel_sq"].item()),
                "control_norm_match": bool(abs(float(shuf_ctrl.norm().item()) - float(rev_ctrl.norm().item())) < 1e-5),
            },
            "pathway_interaction": pathway,
        },
        "stage_b_functional_transport": {
            "layer_map_monotone": layer_map, "alignment_procrustes_orth_err": float(al_proc["orth_err"].item()),
            "alignment_heldout_recon_rel_err": float(al_val["heldout_recon_rel_err"].item()),
            "alignment_ridge_recon_rel_err": float(al_ridge["recon_rel_err"].item()),
            "alignment_cca_recon_rel_err": float(al_cca["recon_rel_err"].item()),
            "cross_lora_baseline_ok": bool(cl_base["ok"].item()),
            "direct_residual_injection": {"base_val_loss": base_val_loss, "by_alpha": inj_losses},
            "obstruction_mixer_e_access": float(fit_mix["obstruction_projected"]["e_access"].item()),
            "obstruction_ffn_e_access": float(fit_ffn["obstruction_projected"]["e_access"].item()),
            "obstruction_ffn_unrestricted_e_access": float(obs_unrest["e_access"].item()),
            "obstruction_dense_control_e_access": float(obs_dense["e_access"].item()),
            "null_mixer_rms_matched": bool(null_mix["rms_matched"].item()),
            "null_ffn_rms_matched": bool(null_ffn["rms_matched"].item()),
            "transport_build_sec": transport_build_sec,
        },
        "stage_c_seven_arm_matrix": {
            "arm_gates": arm_gates, "arm_wall_sec": arm_wall, "train_logs": arm_train_logs,
            "contrasts": contrasts, "factorial_3x3_byte_gkd": factorial_3x3,
        },
        "lean_bridge_observables": {
            "tangent_linearity_and_barrier": tangent_report, "multi_partition_chain_rule": chain_report,
            "greedy_syntax_margin_stability": margin_report,
        },
        "diagnosis": diagnosis, "total_wall_sec": float(time.perf_counter() - t_start),
    }
