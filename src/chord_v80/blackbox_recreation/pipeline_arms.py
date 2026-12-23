# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Individual experimental arm runners (A0..A9) with zero-[M, V] tiled rollouts & post-freeze scoring."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from chord_v80.blackbox_recreation.estimators_and_gates import cluster_bootstrap_ci_v80
from chord_v80.blackbox_recreation.fact_retrieval import (
    ChordDyadicFactMemoryV80,
    run_a7_fair_fact_comparison_arm_v80,
)
from chord_v80.blackbox_recreation.fcd_and_gkd import (
    apply_on_policy_gkd_step_v80,
    causal_answer_positions_v80,
    locate_blackbox_fcd_v80,
)
from chord_v80.blackbox_recreation.numerics import (
    extract_bool_v80,
    extract_float_v80,
    safe_norm_f64_v80,
    solve_spd_f64_v80,
)
from chord_v80.blackbox_recreation.oracle import OracleBudgetV80
from chord_v80.blackbox_recreation.pullback_and_frozen95 import (
    compute_behavioral_fisher_pullback_v80,
    detect_frozen95_feasibility_v80,
    fit_protected_blackbox_ridge_v80,
)
from chord_v80.blackbox_recreation.synthetic_models import (
    MiniCausalLMV80,
    SyntheticProbeSuiteV80,
    _retrieval_bias_for_hidden_v80,
    _student_seq_logp_tiled_v80,
    clone_student_from_suite_v80,
    student_tiled_rollout_v80,
)
from chord_v80.blackbox_recreation.tiled_vocab import tiled_topk_and_tail_logp_v80

__all__ = [
    "run_a3_protected_closed_form_arm_v80",
    "run_a6_verified_self_play_arm_v80",
    "run_a7_fair_fact_comparison_arm_v80",
    "run_a8_combined_arm_v80",
    "run_a9_matched_random_control_v80",
    "run_g3_bit_controlled_comparison_v80",
    "score_arm_post_freeze_v80",
    "student_tiled_rollout_v80",
]


def _step_ok(st: dict[str, Any]) -> bool:
    return bool(st["ok"]) and bool(st.get("deployed_matches_proposed", True))


def _safe_student_context_ids(common_gen: Tensor, suite: SyntheticProbeSuiteV80) -> Tensor:
    """Map common-event generated tokens onto valid student input IDs without colliding OTHER with pad_token_id."""
    v_sh = suite.vocab_map.shared_vocab_size
    fallback_priv = v_sh if suite.vocab_map.student_vocab_size > v_sh else suite.vocab_map.pad_token_id
    return torch.where(
        suite.vocab_map.is_shared_event(common_gen), common_gen, torch.full_like(common_gen, fallback_priv)
    )


@torch.no_grad()
def score_arm_post_freeze_v80(
    student: MiniCausalLMV80,
    suite: SyntheticProbeSuiteV80,
    teacher_eval_seqs: Tensor,
    teacher_prot_seqs: Tensor,
    *,
    prompt_len: int,
    gen_tokens: int,
    tile_v: int = 16,
    retrieval_memory: ChordDyadicFactMemoryV80 | None = None,
    retrieval_alpha: float = 0.5,
) -> dict[str, Any]:
    """Post-freeze paired evaluation using exact marginalized common-event trajectories & cluster-bootstrap UCBs."""
    v_sh = suite.vocab_map.shared_vocab_size
    stu_eval_gen = student_tiled_rollout_v80(
        student,
        suite.eval_prompts,
        max_new_tokens=gen_tokens,
        greedy=False,
        tile_v=tile_v,
        retrieval_memory=retrieval_memory,
        retrieval_shared_vocab=v_sh,
        retrieval_alpha=retrieval_alpha,
    )
    stu_prot_gen = student_tiled_rollout_v80(
        student,
        suite.protected_eval_prompts,
        max_new_tokens=gen_tokens,
        greedy=False,
        tile_v=tile_v,
        retrieval_memory=retrieval_memory,
        retrieval_shared_vocab=v_sh,
        retrieval_alpha=retrieval_alpha,
    )
    stu_eval_seqs = torch.cat([suite.eval_prompts, stu_eval_gen], dim=1)
    stu_prot_seqs = torch.cat([suite.protected_eval_prompts, stu_prot_gen], dim=1)

    if retrieval_memory is not None:
        sb_fn = lambda h2d: _retrieval_bias_for_hidden_v80(h2d, retrieval_memory, v_sh, retrieval_alpha)  # noqa: E731
    else:
        sb_fn = None
    st_head: dict[str, Any] = {
        "forward_hidden": student.forward_hidden,
        "lm_weight": student.lm_head.weight,
        "lm_bias": student.lm_head.bias,
        "tile_v": tile_v,
        "sparse_bias_fn": sb_fn,
    }
    div_eval = suite.evaluator.evaluate_sequence_divergence(
        None, teacher_eval_seqs, prompt_len=prompt_len, student_sequences=stu_eval_seqs, student_tiled_head=st_head
    )
    div_prot = suite.evaluator.evaluate_sequence_divergence(
        None, teacher_prot_seqs, prompt_len=prompt_len, student_sequences=stu_prot_seqs, student_tiled_head=st_head
    )

    fwd_per_seq = div_eval["per_seq_kl_forward"]
    if extract_bool_v80(torch.isfinite(fwd_per_seq).all(), fake_default=True):
        kl_boot = cluster_bootstrap_ci_v80(fwd_per_seq, suite.eval_cluster_ids, n_resamples=100, alpha=0.05, seed=2026)
        seq_kl_ucb: float | None = float(kl_boot["ucb"])
        seq_kl_clusters = int(kl_boot["num_clusters"])
    else:
        seq_kl_ucb = None
        seq_kl_clusters = len(set(suite.eval_cluster_ids.detach().to("cpu").tolist()))

    tv_boot = cluster_bootstrap_ci_v80(
        div_eval["per_seq_mc_tv"], suite.eval_cluster_ids, n_resamples=100, alpha=0.05, seed=2026
    )
    acc_boot = cluster_bootstrap_ci_v80(
        div_eval["per_seq_token_agreement"], suite.eval_cluster_ids, n_resamples=100, alpha=0.05, seed=2026
    )

    def _json_safe_div(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
            for k, v in d.items()
            if not isinstance(v, Tensor)
        }

    div_eval_summary = _json_safe_div(div_eval)
    div_prot_summary = _json_safe_div(div_prot)
    return {
        "eval_divergence": div_eval_summary,
        "protected_divergence": div_prot_summary,
        "seq_kl_forward_ucb": seq_kl_ucb,
        "seq_kl_ci_n_clusters": seq_kl_clusters,
        "mc_seq_tv_ucb": float(tv_boot["ucb"]),
        "mc_seq_tv_ci": [float(tv_boot["ci_low"]), float(tv_boot["ci_high"])],
        "token_agreement_mean": float(acc_boot["mean"]),
        "token_agreement_ci": [float(acc_boot["ci_low"]), float(acc_boot["ci_high"])],
        "retention_score": max(0.0, min(1.0, 1.0 - float(div_eval_summary["mean_step_tv"]))),
        "protected_retention_score": max(0.0, min(1.0, 1.0 - float(div_prot_summary["mean_step_tv"]))),
    }


@torch.no_grad()
def run_a3_protected_closed_form_arm_v80(
    suite: SyntheticProbeSuiteV80,
    h_acq: Tensor,
    k_ids: Tensor,
    k_logp: Tensor,
    teacher_eval_seqs: Tensor,
    teacher_prot_seqs: Tensor,
    *,
    prompt_len: int,
    gen_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    tile_v: int = 16,
) -> dict[str, Any]:
    """A3: Fit protected ridge directly for active vocab rows & deploy exact fitted matrix (1-to-1 aligned!)."""
    stu = clone_student_from_suite_v80(suite, device=device, dtype=dtype)
    fisher_info = compute_behavioral_fisher_pullback_v80(h_acq, stu.lm_head.weight.detach(), k_ids, tile_v=tile_v)

    o_pt = suite.make_sealed_oracle(channel="O1", budget=OracleBudgetV80(max_calls=2))
    pt_gen = o_pt.query(suite.protected_train_prompts, max_new_tokens=gen_tokens, greedy=True).generated_ids
    pt_seqs = torch.cat([suite.protected_train_prompts, _safe_student_context_ids(pt_gen, suite)], dim=1)
    st_p, en_p = causal_answer_positions_v80(prompt_len, gen_tokens)
    h_prot_train = stu.forward_hidden(pt_seqs)[:, st_p:en_p, :].reshape(-1, stu.d_model)

    # Align ridge target columns 1-to-1 with unique active vocabulary rows!
    active_ids = torch.sort(
        torch.tensor(sorted(set(k_ids.detach().to("cpu").reshape(-1).tolist())), device=device, dtype=torch.int64)
    )[0]
    m_rows, n_active = int(h_acq.shape[0]), int(active_ids.shape[0])
    active_grid = active_ids.unsqueeze(0).expand(m_rows, n_active)
    cur_tiled = tiled_topk_and_tail_logp_v80(h_acq, stu.lm_head.weight.detach(), active_grid, tile_v=tile_v)
    cur_lp_c = cur_tiled["topk_logp"]
    k_lp_fin = torch.where(
        torch.isfinite(k_logp.to(device=device, dtype=torch.float64)),
        k_logp.to(device=device, dtype=torch.float64),
        torch.full_like(k_logp, -20.0, device=device, dtype=torch.float64),
    )
    match = active_ids.view(1, n_active, 1) == k_ids.to(device=device, dtype=torch.int64).unsqueeze(1)
    has_match = match.any(dim=-1)
    t_lp_c = (match.to(torch.float64) * k_lp_fin.unsqueeze(1)).sum(dim=-1)
    y_target = torch.where(has_match, t_lp_c - cur_lp_c, torch.zeros_like(cur_lp_c))

    frozen95_info = detect_frozen95_feasibility_v80(h_acq, y_target)
    ridge_out = fit_protected_blackbox_ridge_v80(
        h_acq, y_target, h_prot=h_prot_train, lambda_prot=1.0, lambda_ridge=0.05
    )

    fitted_l2, applied_l2, round_err_l2, dep_rel_fit = 0.0, 0.0, 0.0, 1.0
    commit_finite, deployed_matches_fitted = False, False
    if bool(ridge_out["ok"]):
        orig_w = stu.lm_head.weight.detach().clone()
        dw_rows = ridge_out["delta_w"].transpose(0, 1)  # [C, d_model] -> 1-to-1 match with active_ids
        fitted_l2 = extract_float_v80(safe_norm_f64_v80(dw_rows), fake_default=0.01)
        cand_w64 = orig_w.to(dtype=torch.float64, copy=True)
        cand_w64.index_add_(0, active_ids, dw_rows)
        cand_w = cand_w64.to(dtype=orig_w.dtype)
        if bool(torch.isfinite(cand_w).all().item()):
            stu.lm_head.weight.copy_(cand_w)
            commit_finite = True
            actual_delta = stu.lm_head.weight.detach().to(torch.float64).index_select(0, active_ids) - orig_w.to(
                torch.float64
            ).index_select(0, active_ids)
            applied_l2 = extract_float_v80(safe_norm_f64_v80(actual_delta), fake_default=0.01)
            round_err_l2 = extract_float_v80(safe_norm_f64_v80(actual_delta - dw_rows), fake_default=0.0)
            deployed_matches_fitted = (
                (applied_l2 == 0.0) if fitted_l2 == 0.0 else (applied_l2 > 0.0 and round_err_l2 <= 0.05 * fitted_l2)
            )
            y_norm_t = safe_norm_f64_v80(y_target)
            dep_res_t = safe_norm_f64_v80(h_acq.to(torch.float64) @ actual_delta.transpose(0, 1) - y_target)
            y_safe = torch.where(y_norm_t > 0.0, y_norm_t, torch.ones_like(y_norm_t))
            dep_rel_fit = extract_float_v80(
                torch.where(y_norm_t > 0.0, dep_res_t / y_safe, dep_res_t),
                fake_default=float(ridge_out["rel_fit_error"]),
            )

    eval_res = score_arm_post_freeze_v80(
        stu, suite, teacher_eval_seqs, teacher_prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    del stu
    return {
        "fisher_pullback_summary": {
            k: fisher_info[k] for k in ("trace", "d_eff_fisher", "min_eig", "max_eig", "psd_valid")
        },
        "frozen95": frozen95_info,
        "protected_ridge": {
            "ok": bool(ridge_out["ok"]) and commit_finite,
            "deployed_matches_fitted": deployed_matches_fitted,
            "num_active_vocab_rows": n_active,
            "fitted_update_l2": fitted_l2,
            "applied_update_l2": applied_l2,
            "deployment_rounding_error_l2": round_err_l2,
            "rel_fit_error": ridge_out["rel_fit_error"],
            "rel_fit_energy_error": ridge_out["rel_fit_energy_error"],
            "deployed_rel_fit_error": dep_rel_fit,
            "deployed_rel_fit_energy_error": dep_rel_fit * dep_rel_fit,
            "protected_drift_ratio": ridge_out["protected_drift_ratio"],
            "solver_rel_residual": ridge_out["solver_rel_residual"],
        },
        "eval": eval_res,
    }


@torch.no_grad()
def run_a6_verified_self_play_arm_v80(
    student_a5: MiniCausalLMV80,
    suite: SyntheticProbeSuiteV80,
    teacher_eval_seqs: Tensor,
    *,
    prompt_len: int,
    gen_tokens: int,
    n_candidates: int = 3,
    tile_v: int = 16,
) -> dict[str, Any]:
    """A6: Non-oracle self-consistency + log-likelihood verifier selection (ZERO held-out label leakage!)."""
    bsz = int(suite.eval_prompts.shape[0])
    dev = suite.eval_prompts.device
    cands_common: list[Tensor] = []
    cand_logps: list[Tensor] = []
    for k_idx in range(n_candidates):
        cand_raw = student_tiled_rollout_v80(
            student_a5, suite.eval_prompts, max_new_tokens=gen_tokens, greedy=(k_idx == 0), tile_v=tile_v
        )
        cands_common.append(suite.vocab_map.map_student_ids_to_common(cand_raw))
        cand_logps.append(_student_seq_logp_tiled_v80(student_a5, suite.eval_prompts, cand_raw, tile_v=tile_v))

    # Purely non-oracle verifier score: pairwise self-consistency agreement + scaled student sequence log-prob.
    stacked_c = torch.stack(cands_common, dim=0)  # [K, B, L]
    stacked_lp = torch.stack(cand_logps, dim=0)  # [K, B]
    scores = torch.zeros((n_candidates, bsz), device=dev, dtype=torch.float64)
    for i in range(n_candidates):
        agree_sum = torch.zeros((bsz,), device=dev, dtype=torch.float64)
        for j in range(n_candidates):
            agree_sum = agree_sum + (stacked_c[i] == stacked_c[j]).to(torch.float64).mean(dim=-1)
        scores[i] = agree_sum / float(max(1, n_candidates)) + 1.0e-3 * stacked_lp[i]

    best_k = scores.argmax(dim=0)  # [B] — selected strictly WITHOUT seeing teacher_eval_seqs!
    selected_c = torch.stack([stacked_c[int(best_k[b].item()), b] for b in range(bsz)], dim=0)

    # Post-hoc evaluation ONLY against held-out common-event targets.
    raw_tgt = teacher_eval_seqs[:, prompt_len : prompt_len + gen_tokens].to(device=dev, dtype=torch.int64)
    gold_eval = torch.where(
        raw_tgt < suite.vocab_map.shared_vocab_size, raw_tgt, torch.full_like(raw_tgt, suite.vocab_map.other_bucket_id)
    )
    first_acc = (stacked_c[0] == gold_eval).to(torch.float64).mean(dim=-1)
    sel_acc = (selected_c == gold_eval).to(torch.float64).mean(dim=-1)
    return {
        "verifier_type": "non_oracle_self_consistency_logp",
        "uses_heldout_labels_for_selection": False,
        "n_candidates": n_candidates,
        "selected_candidate_indices": [int(x) for x in best_k.detach().to("cpu").tolist()],
        "base_pass1_agreement": extract_float_v80(first_acc.mean(), fake_default=0.2),
        "verified_best_of_k_agreement": extract_float_v80(sel_acc.mean(), fake_default=0.2),
        "verification_gain": extract_float_v80((sel_acc - first_acc).mean(), fake_default=0.0),
    }


@torch.no_grad()
def run_a8_combined_arm_v80(
    suite: SyntheticProbeSuiteV80,
    teacher_eval_seqs: Tensor,
    teacher_prot_seqs: Tensor,
    *,
    prompt_len: int,
    gen_tokens: int,
    top_k: int,
    quant_bits: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    tile_v: int = 16,
    fact_memory: ChordDyadicFactMemoryV80 | None = None,
    retrieval_alpha: float = 0.5,
) -> dict[str, Any]:
    """A8: 3-component composition (regularized protected-gradient attenuation + O3+ FCD GKD + Chord retrieval)."""
    stu = clone_student_from_suite_v80(suite, device=device, dtype=dtype)
    n_tr = int(suite.train_prompts.shape[0])
    pt_roll = student_tiled_rollout_v80(
        stu, suite.protected_train_prompts, max_new_tokens=gen_tokens, greedy=True, tile_v=tile_v
    )
    st_p, en_p = causal_answer_positions_v80(prompt_len, gen_tokens)
    h_prot = stu.forward_hidden(torch.cat([suite.protected_train_prompts, pt_roll], dim=1))[:, st_p:en_p, :]
    hp_flat = h_prot.reshape(-1, stu.d_model).to(torch.float64)
    eye_d = torch.eye(stu.d_model, device=device, dtype=torch.float64)
    g_prot = eye_d + 2.0 * ((hp_flat.transpose(0, 1) @ hp_flat) / float(max(1, int(hp_flat.shape[0]))))
    proj_sol = solve_spd_f64_v80(g_prot, eye_d)
    p_prot = proj_sol["solution"]

    o8 = suite.make_sealed_oracle(
        channel="O3+",
        top_k=top_k,
        quant_bits=quant_bits,
        budget=OracleBudgetV80(max_calls=gen_tokens + n_tr + 4),
    )
    stu_roll = student_tiled_rollout_v80(
        stu, suite.train_prompts, max_new_tokens=gen_tokens, greedy=True, tile_v=tile_v
    )
    fcd8 = locate_blackbox_fcd_v80(o8, suite.train_prompts, stu_roll, counterfactual_window=2, include_rationale=True)
    ok_all = bool(proj_sol["ok"])
    steps_applied = 0
    for item in fcd8["counterfactual_responses"]:
        p_idx, div_pos, cf_r = int(item["problem_idx"]), int(item["div_pos"]), item["response"]
        seq = torch.cat(
            [
                suite.train_prompts[p_idx : p_idx + 1],
                stu_roll[p_idx : p_idx + 1, :div_pos],
                _safe_student_context_ids(cf_r.generated_ids, suite),
            ],
            dim=1,
        )
        st_c, en_c = causal_answer_positions_v80(prompt_len + div_pos, int(cf_r.generated_ids.shape[1]))
        h_c = stu.forward_hidden(seq)[:, st_c:en_c, :].reshape(-1, stu.d_model)
        k_lp_c = cf_r.topk_logp_q.reshape(-1, top_k)  # type: ignore[union-attr]
        t_m_c = cf_r.tail_mass.reshape(-1)  # type: ignore[union-attr]
        g_mode = (
            "reverse_kl"
            if (bool(torch.isfinite(k_lp_c).all().item()) and bool((t_m_c > 0.0).all().item()))
            else "forward_kl"
        )
        step_r = apply_on_policy_gkd_step_v80(
            h_c,
            stu.lm_head,
            topk_common_ids=cf_r.topk_common_ids.reshape(-1, top_k),  # type: ignore[union-attr]
            topk_logp_q=k_lp_c,
            tail_mass=t_m_c,
            lr=lr,
            mode=g_mode,
            tile_v=tile_v,
            grad_projector=p_prot,
        )
        ok_all = ok_all and _step_ok(step_r)
        steps_applied += 1

    # Component 3: Causal Chord dyadic retrieval wired directly into evaluated student inference!
    fc = suite.fact_corpus
    mem = (
        fact_memory
        if fact_memory is not None
        else ChordDyadicFactMemoryV80(fc.train_keys, fc.train_answers, block_size=4)
    )
    ret_q = mem.query(fc.train_keys, initial_blocks=2, exact_branch_and_bound=True)
    ret_acc = extract_float_v80(
        (ret_q["hit_mask"] & (ret_q["pred_answers"] == fc.train_answers)).to(torch.float64).mean()
    )

    eval_res = score_arm_post_freeze_v80(
        stu,
        suite,
        teacher_eval_seqs,
        teacher_prot_seqs,
        prompt_len=prompt_len,
        gen_tokens=gen_tokens,
        tile_v=tile_v,
        retrieval_memory=mem,
        retrieval_alpha=retrieval_alpha,
    )
    del stu
    return {
        "oracle_meter": o8.meter.snapshot(),
        "protected_projection_applied": True,
        "protected_attenuation_operator": "regularized_spd_inverse",
        "protected_projector_ok": bool(proj_sol["ok"]),
        "steps_applied": steps_applied,
        "retrieval_attached": True,
        "retrieval_causally_wired": True,
        "retrieval_alpha": float(retrieval_alpha),
        "retrieval_stored_accuracy": ret_acc,
        "retrieval_memory_payload_bytes": mem.memory_payload_bytes,
        "ok": ok_all,
        "eval": eval_res,
    }


@torch.no_grad()
def run_a9_matched_random_control_v80(
    suite: SyntheticProbeSuiteV80,
    teacher_eval_seqs: Tensor,
    teacher_prot_seqs: Tensor,
    *,
    prompt_len: int,
    gen_tokens: int,
    top_k: int,
    quant_bits: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    tile_v: int = 16,
    target_call_schedule: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """A9: Passive random O2 control matching A5 calls, output tokens & wire bits (prompt/step deltas disclosed)."""
    stu = clone_student_from_suite_v80(suite, device=device, dtype=dtype)
    n_tr = int(suite.train_prompts.shape[0])
    schedule = target_call_schedule if target_call_schedule else [(max(2, n_tr // 2), gen_tokens)]
    o9 = suite.make_sealed_oracle(
        channel="O2",
        top_k=top_k,
        quant_bits=quant_bits,
        budget=OracleBudgetV80(max_calls=len(schedule) + 2),
    )
    gen_cpu = torch.Generator(device="cpu").manual_seed(suite.seed + 999)
    ok_all = True
    last_step: dict[str, Any] = {"ok": True, "loss": 0.0, "weight_update_l2": 0.0}
    sampled_indices: list[list[int]] = []

    for call_bsz, call_toks in schedule:
        k_draw = min(call_bsz, n_tr)
        perm = torch.randperm(n_tr, generator=gen_cpu)[:k_draw]
        if call_bsz > n_tr:
            extra = torch.randint(0, n_tr, (call_bsz - n_tr,), generator=gen_cpu)
            idx_cpu = torch.cat([perm, extra], dim=0)
        else:
            idx_cpu = perm
        sampled_indices.append([int(x) for x in idx_cpu.tolist()])
        sub_prompts = suite.train_prompts.index_select(0, idx_cpu.to(device=device, dtype=torch.int64))
        # Consistently use greedy=False to disable greedy caching so every scheduled call charges exact wire bits.
        r9 = o9.query(sub_prompts, max_new_tokens=call_toks, query_kind="passive", greedy=False)
        g_ctx = _safe_student_context_ids(r9.generated_ids, suite)
        seq9 = torch.cat([sub_prompts, g_ctx], dim=1)
        st_p, en_p = causal_answer_positions_v80(prompt_len, call_toks)
        h9 = stu.forward_hidden(seq9)[:, st_p:en_p, :].reshape(-1, stu.d_model)
        k_lp9 = r9.topk_logp_q.reshape(-1, top_k)  # type: ignore[union-attr]
        t_m9 = r9.tail_mass.reshape(-1)  # type: ignore[union-attr]
        g_mode = (
            "reverse_kl"
            if (bool(torch.isfinite(k_lp9).all().item()) and bool((t_m9 > 0.0).all().item()))
            else "forward_kl"
        )
        last_step = apply_on_policy_gkd_step_v80(
            h9,
            stu.lm_head,
            topk_common_ids=r9.topk_common_ids.reshape(-1, top_k),  # type: ignore[union-attr]
            topk_logp_q=k_lp9,
            tail_mass=t_m9,
            lr=lr,
            mode=g_mode,
            tile_v=tile_v,
        )
        ok_all = ok_all and _step_ok(last_step)

    eval_res = score_arm_post_freeze_v80(
        stu, suite, teacher_eval_seqs, teacher_prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    del stu
    return {
        "oracle_meter": o9.meter.snapshot(),
        "sampled_call_count": len(schedule),
        "optimizer_steps_applied": len(schedule),
        "sampled_prompt_indices": sampled_indices,
        "step": {**last_step, "ok": ok_all},
        "eval": eval_res,
    }


@torch.no_grad()
def run_g3_bit_controlled_comparison_v80(
    suite: SyntheticProbeSuiteV80,
    teacher_eval_seqs: Tensor,
    teacher_prot_seqs: Tensor,
    *,
    prompt_len: int,
    gen_tokens: int,
    top_k: int,
    quant_bits: int,
    lr: float,
    device: torch.device,
    dtype: torch.dtype,
    tile_v: int = 16,
) -> dict[str, Any]:
    """Genuine wire-bit-controlled O1 vs O2 experiment where ``wire_bits(O2) <= wire_bits(O1)``."""
    id_bits = math.ceil(math.log2(suite.vocab_map.shared_vocab_size + 1))
    # O2 queries 1 prompt x 2 tokens; O1 queries ceil(o2_bits / id_bits) tokens across train prompts!
    stu_o2 = clone_student_from_suite_v80(suite, device=device, dtype=dtype)
    o2_bc = suite.make_sealed_oracle(
        channel="O2", top_k=top_k, quant_bits=quant_bits, budget=OracleBudgetV80(max_calls=2)
    )
    r2_bc = o2_bc.query(suite.train_prompts[:1], max_new_tokens=2, query_kind="passive", greedy=True)
    seq2 = torch.cat([suite.train_prompts[:1], _safe_student_context_ids(r2_bc.generated_ids, suite)], dim=1)
    st2, en2 = causal_answer_positions_v80(prompt_len, 2)
    h2 = stu_o2.forward_hidden(seq2)[:, st2:en2, :].reshape(-1, stu_o2.d_model)
    s2 = apply_on_policy_gkd_step_v80(
        h2,
        stu_o2.lm_head,
        topk_common_ids=r2_bc.topk_common_ids.reshape(-1, top_k),  # type: ignore[union-attr]
        topk_logp_q=r2_bc.topk_logp_q.reshape(-1, top_k),  # type: ignore[union-attr]
        tail_mass=r2_bc.tail_mass.reshape(-1),  # type: ignore[union-attr]
        lr=lr,
        mode="forward_kl",
        tile_v=tile_v,
    )
    ev2 = score_arm_post_freeze_v80(
        stu_o2, suite, teacher_eval_seqs, teacher_prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    del stu_o2

    n_tr = int(suite.train_prompts.shape[0])
    o1_len = max(1, math.ceil(max(1, math.ceil(int(o2_bc.meter.wire_bits) / max(1, id_bits))) / max(1, n_tr)))
    stu_o1 = clone_student_from_suite_v80(suite, device=device, dtype=dtype)
    o1_bc = suite.make_sealed_oracle(
        channel="O1", top_k=top_k, quant_bits=quant_bits, budget=OracleBudgetV80(max_calls=2)
    )
    r1_bc = o1_bc.query(suite.train_prompts, max_new_tokens=o1_len, query_kind="passive", greedy=True)
    seq1 = torch.cat([suite.train_prompts, _safe_student_context_ids(r1_bc.generated_ids, suite)], dim=1)
    st1, en1 = causal_answer_positions_v80(prompt_len, o1_len)
    h1 = stu_o1.forward_hidden(seq1)[:, st1:en1, :].reshape(-1, stu_o1.d_model)
    tgt1 = r1_bc.generated_ids.reshape(-1)
    sh1 = suite.vocab_map.is_shared_event(tgt1)
    s1 = (
        apply_on_policy_gkd_step_v80(h1[sh1], stu_o1.lm_head, target_ids=tgt1[sh1], lr=lr, mode="sft", tile_v=tile_v)
        if bool(sh1.any().item())
        else {"ok": True, "loss": 0.0, "weight_update_l2": 0.0}
    )
    ev1 = score_arm_post_freeze_v80(
        stu_o1, suite, teacher_eval_seqs, teacher_prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    del stu_o1

    bits_ok = int(o2_bc.meter.wire_bits) <= int(o1_bc.meter.wire_bits)
    kl_o1 = float(ev1["eval_divergence"]["mean_step_kl_forward"])
    kl_o2 = float(ev2["eval_divergence"]["mean_step_kl_forward"])
    ex_all = all(
        bool(e[k]["exact_marginalized"]) for e in (ev1, ev2) for k in ("eval_divergence", "protected_divergence")
    )
    return {
        "o1_meter": o1_bc.meter.snapshot(),
        "o2_meter": o2_bc.meter.snapshot(),
        "bit_budget_satisfied": bits_ok,
        "o1_mean_step_kl_forward": kl_o1,
        "o2_mean_step_kl_forward": kl_o2,
        "o2_kl_gain_under_bit_control": kl_o1 - kl_o2,
        "o2_holds_under_bit_control": bits_ok and (kl_o2 <= kl_o1),
        "exact_marginalized": ex_all,
        "ok": _step_ok(s1) and _step_ok(s2),
    }
