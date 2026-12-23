# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 sealed-oracle black-box recreation probe orchestrator (complete arms A0..A9)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from chord_v80.blackbox_recreation.estimators_and_gates import (
    estimate_recreation_observables_v80,
    evaluate_blackbox_recreation_gates_v80,
)
from chord_v80.blackbox_recreation.fcd_and_gkd import (
    apply_on_policy_gkd_step_v80,
    causal_answer_positions_v80,
    locate_blackbox_fcd_v80,
)
from chord_v80.blackbox_recreation.ledgers import (
    check_l4_memory_admission_v80,
    compute_50_80_95_knee_ledger_v80,
    measure_instantiated_model_ledger_v80,
    qwen25_reference_pair_ledger_v80,
)
from chord_v80.blackbox_recreation.numerics import (
    coarsened_topk_kl_tv_f64_v80,
    extract_bool_v80,
    extract_float_v80,
)
from chord_v80.blackbox_recreation.oracle import OracleBudgetV80
from chord_v80.blackbox_recreation.pipeline_arms import (
    _safe_student_context_ids,
    _step_ok,
    run_a3_protected_closed_form_arm_v80,
    run_a6_verified_self_play_arm_v80,
    run_a7_fair_fact_comparison_arm_v80,
    run_a8_combined_arm_v80,
    run_a9_matched_random_control_v80,
    run_g3_bit_controlled_comparison_v80,
    score_arm_post_freeze_v80,
    student_tiled_rollout_v80,
)
from chord_v80.blackbox_recreation.synthetic_models import (
    SyntheticProbeSuiteV80,
    build_synthetic_probe_suite_v80,
    clone_student_from_suite_v80,
    verify_probe_suite_integrity_v80,
)
from chord_v80.blackbox_recreation.tiled_vocab import tiled_topk_and_tail_logp_v80
from chord_v80.hub.run_provenance import build_run_provenance_v80, validate_run_provenance_v80

__all__ = ["REQUIRED_PROTECTED_TIERS_V80", "run_blackbox_recreation_probe_v80"]

REQUIRED_PROTECTED_TIERS_V80: tuple[str, ...] = ("A2_protected", "A3_protected", "A5_protected", "A8_protected")


def _package_source_paths_v80() -> list[Path]:
    return sorted(Path(__file__).resolve().parent.glob("*.py"))


@torch.no_grad()
def run_blackbox_recreation_probe_v80(
    *,
    seed: int = 2026,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    gen_tokens: int = 4,
    top_k: int = 8,
    quant_bits: int = 8,
    lr: float = 0.08,
    evaluation_mode: str = "synthetic_smoke",
    suite: SyntheticProbeSuiteV80 | None = None,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Run the bounded-memory Stage 1 sealed-oracle probe across ALL arms A0..A9."""
    if evaluation_mode != "synthetic_smoke":
        raise ValueError(
            f"run_blackbox_recreation_probe_v80 only supports evaluation_mode='synthetic_smoke' "
            f"(got {evaluation_mode!r}); live certification requires real capability panels."
        )
    if isinstance(gen_tokens, bool) or not isinstance(gen_tokens, int) or gen_tokens < 2:
        raise ValueError(f"gen_tokens must be int >= 2, got {gen_tokens!r}")

    dev = torch.device(device)
    probe = suite if suite is not None else build_synthetic_probe_suite_v80(seed=seed, device=dev, dtype=dtype)
    integrity = verify_probe_suite_integrity_v80(probe)
    if not bool(integrity["integrity_ok"]) or not probe.splits_disjoint:
        raise ValueError(f"Refusing to run probe on tampered or overlapping splits: {integrity}")

    actual_seed, prompt_len = int(probe.seed), int(probe.train_prompts.shape[1])
    start_pos, end_pos = causal_answer_positions_v80(prompt_len, gen_tokens)
    tile_v = min(16, max(1, probe.vocab_map.student_vocab_size - 1))

    # Generate teacher-sampled held-out common-event trajectories ONCE (ZERO OTHER->PAD substitution!).
    torch.manual_seed(actual_seed + 101)
    eval_oracle = probe.make_sealed_oracle(
        channel="O1", top_k=top_k, quant_bits=quant_bits, budget=OracleBudgetV80(max_calls=8)
    )
    eval_gen = eval_oracle.query(probe.eval_prompts, max_new_tokens=gen_tokens, greedy=False).generated_ids
    prot_gen = eval_oracle.query(probe.protected_eval_prompts, max_new_tokens=gen_tokens, greedy=False).generated_ids
    eval_seqs = torch.cat([probe.eval_prompts, eval_gen], dim=1)
    prot_seqs = torch.cat([probe.protected_eval_prompts, prot_gen], dim=1)

    all_solvers_ok = True
    all_certs_valid = True
    arms_out: dict[str, Any] = {}
    n_tr = int(probe.train_prompts.shape[0])
    half_n = max(1, n_tr // 2)

    # --- A0: Frozen baseline student ---
    stu_a0 = clone_student_from_suite_v80(probe, device=dev, dtype=dtype)
    student_ledger = measure_instantiated_model_ledger_v80(stu_a0)
    a0_score = score_arm_post_freeze_v80(
        stu_a0, probe, eval_seqs, prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    arms_out["A0_frozen"] = {"oracle_meter": None, "eval": a0_score, "solver_ok": True}
    base_prot_ret = float(a0_score["protected_retention_score"])
    del stu_a0

    # --- A1: Passive O1 text-only SFT (2-call split MATCHED to A2 calls & output tokens; masks OTHER targets!) ---
    stu_a1 = clone_student_from_suite_v80(probe, device=dev, dtype=dtype)
    o1 = probe.make_sealed_oracle(channel="O1", top_k=top_k, quant_bits=quant_bits, budget=OracleBudgetV80(max_calls=4))
    a1_ok = True
    s1_step: dict[str, Any] = {"ok": True, "loss": 0.0, "weight_update_l2": 0.0}
    for sl_prompts in (probe.train_prompts[:half_n], probe.train_prompts[half_n:]):
        r1 = o1.query(sl_prompts, max_new_tokens=gen_tokens, query_kind="passive", greedy=True)
        seq1 = torch.cat([sl_prompts, _safe_student_context_ids(r1.generated_ids, probe)], dim=1)
        h1_all = stu_a1.forward_hidden(seq1)[:, start_pos:end_pos, :].reshape(-1, stu_a1.d_model)
        tgt1_all = r1.generated_ids.reshape(-1)
        shared_m = probe.vocab_map.is_shared_event(tgt1_all)
        if bool(shared_m.any().item()):
            s1_step = apply_on_policy_gkd_step_v80(
                h1_all[shared_m], stu_a1.lm_head, target_ids=tgt1_all[shared_m], lr=lr, mode="sft", tile_v=tile_v
            )
            a1_ok = a1_ok and _step_ok(s1_step)
    all_solvers_ok = all_solvers_ok and a1_ok
    a1_score = score_arm_post_freeze_v80(
        stu_a1, probe, eval_seqs, prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    arms_out["A1_passive_O1_sft"] = {
        "oracle_meter": o1.meter.snapshot(),
        "step": {**s1_step, "ok": a1_ok},
        "eval": a1_score,
    }
    del stu_a1

    # --- A2: Passive O2 coarsened forward KL (single-algorithm 2-point ladder matched in calls/tokens to A1!) ---
    stu_a2 = clone_student_from_suite_v80(probe, device=dev, dtype=dtype)
    o2 = probe.make_sealed_oracle(channel="O2", top_k=top_k, quant_bits=quant_bits, budget=OracleBudgetV80(max_calls=4))
    r2_half = o2.query(probe.train_prompts[:half_n], max_new_tokens=gen_tokens, query_kind="passive", greedy=True)
    seq2h = torch.cat([probe.train_prompts[:half_n], _safe_student_context_ids(r2_half.generated_ids, probe)], dim=1)
    h2h = stu_a2.forward_hidden(seq2h)[:, start_pos:end_pos, :].reshape(-1, stu_a2.d_model)
    k_ids2h = r2_half.topk_common_ids.reshape(-1, top_k)  # type: ignore[union-attr]
    k_lp2h = r2_half.topk_logp_q.reshape(-1, top_k)  # type: ignore[union-attr]
    tail2h = r2_half.tail_mass.reshape(-1)  # type: ignore[union-attr]

    tiled_pre = tiled_topk_and_tail_logp_v80(h2h, stu_a2.lm_head.weight, k_ids2h, tile_v=tile_v)
    kl_pre_o2 = coarsened_topk_kl_tv_f64_v80(
        k_lp2h,
        tail2h,
        tiled_pre["topk_logits"],
        tiled_pre["logz"],
        student_topk_logp=tiled_pre["topk_logp"],
        student_tail_logp=tiled_pre["tail_logp"],
        topk_ids=k_ids2h,
    )
    kl_pre_valid = extract_bool_v80(kl_pre_o2["valid"].all(), fake_default=True)
    all_certs_valid = all_certs_valid and kl_pre_valid

    s2h_step = apply_on_policy_gkd_step_v80(
        h2h,
        stu_a2.lm_head,
        topk_common_ids=k_ids2h,
        topk_logp_q=k_lp2h,
        tail_mass=tail2h,
        lr=lr,
        mode="forward_kl",
        tile_v=tile_v,
    )
    a2_half_score = score_arm_post_freeze_v80(
        stu_a2, probe, eval_seqs, prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    o2_half_toks, o2_half_bits = int(o2.meter.output_tokens), int(o2.meter.wire_bits)

    r2_rest = o2.query(probe.train_prompts[half_n:], max_new_tokens=gen_tokens, query_kind="passive", greedy=True)
    seq2r = torch.cat([probe.train_prompts[half_n:], _safe_student_context_ids(r2_rest.generated_ids, probe)], dim=1)
    h2r = stu_a2.forward_hidden(seq2r)[:, start_pos:end_pos, :].reshape(-1, stu_a2.d_model)
    k_ids2r = r2_rest.topk_common_ids.reshape(-1, top_k)  # type: ignore[union-attr]
    k_lp2r = r2_rest.topk_logp_q.reshape(-1, top_k)  # type: ignore[union-attr]
    tail2r = r2_rest.tail_mass.reshape(-1)  # type: ignore[union-attr]
    s2r_step = apply_on_policy_gkd_step_v80(
        h2r,
        stu_a2.lm_head,
        topk_common_ids=k_ids2r,
        topk_logp_q=k_lp2r,
        tail_mass=tail2r,
        lr=lr,
        mode="forward_kl",
        tile_v=tile_v,
    )
    g3_bit_ctrl = run_g3_bit_controlled_comparison_v80(
        probe,
        eval_seqs,
        prot_seqs,
        prompt_len=prompt_len,
        gen_tokens=gen_tokens,
        top_k=top_k,
        quant_bits=quant_bits,
        lr=lr,
        device=dev,
        dtype=dtype,
        tile_v=tile_v,
    )
    all_solvers_ok = all_solvers_ok and _step_ok(s2h_step) and _step_ok(s2r_step) and bool(g3_bit_ctrl["ok"])
    a2_score = score_arm_post_freeze_v80(
        stu_a2, probe, eval_seqs, prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    arms_out["A2_passive_O2_topk"] = {
        "oracle_meter": o2.meter.snapshot(),
        "coarsened_pre_kl": extract_float_v80(kl_pre_o2["kl_forward"].mean(), fake_default=0.5),
        "coarsened_pre_kl_valid": kl_pre_valid,
        "bit_controlled_comparison": g3_bit_ctrl,
        "step": s2r_step,
        "eval": a2_score,
    }
    del stu_a2

    # --- A3: Protected Closed-Form Ridge (applied & evaluated post-intervention on train protected prompts!) ---
    a3_res = run_a3_protected_closed_form_arm_v80(
        probe,
        torch.cat([h2h, h2r], dim=0),
        torch.cat([k_ids2h, k_ids2r], dim=0),
        torch.cat([k_lp2h, k_lp2r], dim=0),
        eval_seqs,
        prot_seqs,
        prompt_len=prompt_len,
        gen_tokens=gen_tokens,
        device=dev,
        dtype=dtype,
        tile_v=tile_v,
    )
    all_solvers_ok = all_solvers_ok and bool(a3_res["protected_ridge"]["ok"])
    all_certs_valid = (
        all_certs_valid
        and bool(a3_res["fisher_pullback_summary"]["psd_valid"])
        and bool(a3_res["frozen95"]["cert_valid"])
        and bool(a3_res["protected_ridge"]["deployed_matches_fitted"])
        and bool(a3_res["eval"]["eval_divergence"]["distribution_valid"])
    )
    arms_out["A3_protected_closed_form"] = a3_res

    # --- A4: Active O3 Exact FCD Localization + Per-Problem Counterfactual SFT ---
    stu_a4 = clone_student_from_suite_v80(probe, device=dev, dtype=dtype)
    o3 = probe.make_sealed_oracle(
        channel="O3", top_k=top_k, quant_bits=quant_bits, budget=OracleBudgetV80(max_calls=gen_tokens + n_tr + 4)
    )
    stu_roll4 = student_tiled_rollout_v80(
        stu_a4, probe.train_prompts, max_new_tokens=gen_tokens, greedy=True, tile_v=tile_v
    )
    fcd4 = locate_blackbox_fcd_v80(o3, probe.train_prompts, stu_roll4, counterfactual_window=2, include_rationale=True)
    a4_ok = True
    for item in fcd4["counterfactual_responses"]:
        p_idx, div_pos, cf_r = int(item["problem_idx"]), int(item["div_pos"]), item["response"]
        seq = torch.cat(
            [
                probe.train_prompts[p_idx : p_idx + 1],
                stu_roll4[p_idx : p_idx + 1, :div_pos],
                _safe_student_context_ids(cf_r.generated_ids, probe),
            ],
            dim=1,
        )
        st_c, en_c = causal_answer_positions_v80(prompt_len + div_pos, int(cf_r.generated_ids.shape[1]))
        h_c = stu_a4.forward_hidden(seq)[:, st_c:en_c, :].reshape(-1, stu_a4.d_model)
        tgt_c = cf_r.generated_ids.reshape(-1)
        sh_m = probe.vocab_map.is_shared_event(tgt_c)
        if bool(sh_m.any().item()):
            st4 = apply_on_policy_gkd_step_v80(
                h_c[sh_m], stu_a4.lm_head, target_ids=tgt_c[sh_m], lr=lr, mode="sft", tile_v=tile_v
            )
            a4_ok = a4_ok and _step_ok(st4)
    all_solvers_ok = all_solvers_ok and a4_ok
    a4_score = score_arm_post_freeze_v80(
        stu_a4, probe, eval_seqs, prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    arms_out["A4_active_O3_fcd"] = {
        "oracle_meter": o3.meter.snapshot(),
        "fcd": {
            "min_div_pos": fcd4["min_div_pos"],
            "divergence_rate": fcd4["divergence_rate"],
            "charged_calls": fcd4["charged_calls"],
            "num_counterfactuals": len(fcd4["counterfactual_responses"]),
            "off_policy_h2_bound": fcd4["off_policy_h2_bound"],
            "on_policy_h1_bound": fcd4["on_policy_h1_bound"],
            "horizon_compression_ratio": fcd4["horizon_compression_ratio"],
        },
        "ok": a4_ok,
        "eval": a4_score,
    }
    del stu_a4

    # --- A5: Active O3+ Exact FCD + Exact Coarsened Reverse-KL GKD ---
    stu_a5 = clone_student_from_suite_v80(probe, device=dev, dtype=dtype)
    o3p = probe.make_sealed_oracle(
        channel="O3+", top_k=top_k, quant_bits=quant_bits, budget=OracleBudgetV80(max_calls=gen_tokens + n_tr + 4)
    )
    stu_roll5 = student_tiled_rollout_v80(
        stu_a5, probe.train_prompts, max_new_tokens=gen_tokens, greedy=True, tile_v=tile_v
    )
    fcd5 = locate_blackbox_fcd_v80(o3p, probe.train_prompts, stu_roll5, counterfactual_window=2, include_rationale=True)
    a5_ok = True
    a5_call_schedule: list[tuple[int, int]] = [(n_tr, 1) for _ in range(gen_tokens)]
    for item in fcd5["counterfactual_responses"]:
        p_idx, div_pos, cf_r = int(item["problem_idx"]), int(item["div_pos"]), item["response"]
        a5_call_schedule.append((1, int(cf_r.generated_ids.shape[1])))
        seq = torch.cat(
            [
                probe.train_prompts[p_idx : p_idx + 1],
                stu_roll5[p_idx : p_idx + 1, :div_pos],
                _safe_student_context_ids(cf_r.generated_ids, probe),
            ],
            dim=1,
        )
        st_c, en_c = causal_answer_positions_v80(prompt_len + div_pos, int(cf_r.generated_ids.shape[1]))
        h_c = stu_a5.forward_hidden(seq)[:, st_c:en_c, :].reshape(-1, stu_a5.d_model)
        # Ensure finite reverse-KL supervision only where quantized top-K has positive support (else forward_kl).
        k_lp_c = cf_r.topk_logp_q.reshape(-1, top_k)  # type: ignore[union-attr]
        t_m_c = cf_r.tail_mass.reshape(-1)  # type: ignore[union-attr]
        gkd_mode = (
            "reverse_kl"
            if (bool(torch.isfinite(k_lp_c).all().item()) and bool((t_m_c > 0.0).all().item()))
            else "forward_kl"
        )
        st5 = apply_on_policy_gkd_step_v80(
            h_c,
            stu_a5.lm_head,
            topk_common_ids=cf_r.topk_common_ids.reshape(-1, top_k),  # type: ignore[union-attr]
            topk_logp_q=k_lp_c,
            tail_mass=t_m_c,
            lr=lr,
            mode=gkd_mode,
            tile_v=tile_v,
        )
        a5_ok = a5_ok and _step_ok(st5)
    all_solvers_ok = all_solvers_ok and a5_ok
    a5_score = score_arm_post_freeze_v80(
        stu_a5, probe, eval_seqs, prot_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, tile_v=tile_v
    )
    all_certs_valid = all_certs_valid and bool(a5_score["eval_divergence"]["distribution_valid"])
    arms_out["A5_active_O3plus_gkd"] = {
        "oracle_meter": o3p.meter.snapshot(),
        "optimizer_steps_applied": len(fcd5["counterfactual_responses"]),
        "ok": a5_ok,
        "eval": a5_score,
    }

    # --- A6: Verified Self-Play Amplification on A5 ---
    arms_out["A6_verified_self_play"] = run_a6_verified_self_play_arm_v80(
        stu_a5, probe, eval_seqs, prompt_len=prompt_len, gen_tokens=gen_tokens, n_candidates=3, tile_v=tile_v
    )
    del stu_a5

    # --- A7: Fair Comparative Independent-Fact Study (acquired train facts -> parametric vs Chord retrieval) ---
    a7_res = run_a7_fair_fact_comparison_arm_v80(probe)
    all_solvers_ok = all_solvers_ok and bool(a7_res["parametric_solver_ok"])
    arms_out["A7_chord_dyadic_retrieval"] = a7_res

    # --- A8: Combined Arm ---
    a8_res = run_a8_combined_arm_v80(
        probe,
        eval_seqs,
        prot_seqs,
        prompt_len=prompt_len,
        gen_tokens=gen_tokens,
        top_k=top_k,
        quant_bits=quant_bits,
        lr=lr,
        device=dev,
        dtype=dtype,
        tile_v=tile_v,
    )
    all_solvers_ok = all_solvers_ok and bool(a8_res["ok"])
    arms_out["A8_combined"] = a8_res

    # --- A9: Passive Random Control (matches A5 calls, output tokens & wire bits; prompt/step deltas disclosed) ---
    a9_res = run_a9_matched_random_control_v80(
        probe,
        eval_seqs,
        prot_seqs,
        prompt_len=prompt_len,
        gen_tokens=gen_tokens,
        top_k=top_k,
        quant_bits=quant_bits,
        lr=lr,
        device=dev,
        dtype=dtype,
        tile_v=tile_v,
        target_call_schedule=a5_call_schedule,
    )
    a9_m, a5_m = a9_res["oracle_meter"], arms_out["A5_active_O3plus_gkd"]["oracle_meter"]
    calls_eq, toks_eq = (
        int(a9_m["calls"]) == int(a5_m["calls"]),
        int(a9_m["output_tokens"]) == int(a5_m["output_tokens"]),
    )
    bits_eq = int(a9_m["wire_bits"]) == int(a5_m["wire_bits"])
    a5_steps, a9_steps = (
        int(arms_out["A5_active_O3plus_gkd"]["optimizer_steps_applied"]),
        int(a9_res["optimizer_steps_applied"]),
    )
    a9_res["budget_matched_to_a5"] = calls_eq and toks_eq and bits_eq
    a9_res["g5_budget_matching_ledger"] = {
        "calls_matched": calls_eq,
        "output_tokens_matched": toks_eq,
        "wire_bits_matched": bits_eq,
        "a5_prompt_tokens": int(a5_m["prompt_tokens"]),
        "a9_prompt_tokens": int(a9_m["prompt_tokens"]),
        "prompt_tokens_delta": int(a5_m["prompt_tokens"]) - int(a9_m["prompt_tokens"]),
        "a5_optimizer_steps": a5_steps,
        "a9_optimizer_steps": a9_steps,
        "optimizer_steps_delta": a9_steps - a5_steps,
    }
    all_solvers_ok = all_solvers_ok and _step_ok(a9_res["step"])
    arms_out["A9_matched_random_control"] = a9_res

    # Exclude ANY truncated marginalization from certified exactness (R4-P0-02)!
    scored_evals = (
        a0_score,
        a1_score,
        a2_half_score,
        a2_score,
        a3_res["eval"],
        a4_score,
        a5_score,
        a8_res["eval"],
        a9_res["eval"],
    )
    all_exact_marginalized = bool(g3_bit_ctrl["exact_marginalized"]) and all(
        bool(sc["eval_divergence"]["exact_marginalized"]) and bool(sc["protected_divergence"]["exact_marginalized"])
        for sc in scored_evals
    )
    all_certs_valid = all_certs_valid and all_exact_marginalized

    # --- Single-Algorithm Monotone Acquisition Ladder (A0 -> A2_half -> A2_full) ---
    ladder_pts = [
        {"tokens": 0, "wire_bits": 0, "score": float(a0_score["retention_score"])},
        {"tokens": o2_half_toks, "wire_bits": o2_half_bits, "score": float(a2_half_score["retention_score"])},
        {
            "tokens": int(o2.meter.output_tokens),
            "wire_bits": int(o2.meter.wire_bits),
            "score": float(a2_score["retention_score"]),
        },
    ]
    observables = estimate_recreation_observables_v80(
        ladder_pts,
        d_eff_fisher=float(a3_res["fisher_pullback_summary"]["d_eff_fisher"]),
        rho_zb=float(a3_res["frozen95"]["rho_zb"]),
        fcd_divergence_rate=float(fcd4["divergence_rate"]),
        horizon_len=gen_tokens,
        acquisition_mode="passive",
    )

    ref_ledger = qwen25_reference_pair_ledger_v80()
    t_b, s_b = ref_ledger["teacher_bf16_bytes"], ref_ledger["student_bf16_bytes"]
    l4_admission = {
        "phase_separated": check_l4_memory_admission_v80(
            teacher_bytes=t_b,
            student_bytes=s_b,
            workspace_bytes=1_073_741_824,
            mode="phase_separated",
            optimizer_state_multiplier=4,
        ),
        "coresident_inference": check_l4_memory_admission_v80(
            teacher_bytes=t_b,
            student_bytes=s_b,
            workspace_bytes=1_073_741_824,
            mode="coresident_inference",
            optimizer_state_multiplier=0,
        ),
        "coresident_dense_optimizer": check_l4_memory_admission_v80(
            teacher_bytes=ref_ledger["teacher_bf16_bytes"],
            student_bytes=ref_ledger["student_bf16_bytes"],
            workspace_bytes=1_073_741_824,
            mode="coresident_dense_optimizer",
            optimizer_state_multiplier=6,
        ),
    }

    provenance = build_run_provenance_v80(
        source_paths=_package_source_paths_v80(),
        model_id="synthetic_asymmetric_qwen25_probe",
        dataset_splits=integrity["recomputed_hashes"],
        argv=argv,
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"suite_seed": actual_seed},
        extra={
            "evaluation_mode": evaluation_mode,
            "synthetic_verification_only": True,
            "splits_disjoint": True,
            "integrity_verified": True,
        },
        probe_packages=False,
    )
    validate_run_provenance_v80(provenance)

    # Strictly comparable metrics for 10-gate evaluator (synthetic_smoke NEVER emits PASS!).
    beta_val = observables["beta_zipf"]
    zipf_err = abs(float(beta_val) - 2.0) / 2.0 if beta_val is not None else None
    g3_calls_matched = (int(o1.meter.calls) == int(o2.meter.calls)) and (
        int(o1.meter.output_tokens) == int(o2.meter.output_tokens)
    )
    a5_ret = float(a5_score["retention_score"])
    sp_ratio = float(o1.meter.output_tokens) / max(1.0, float(o3p.meter.output_tokens))
    gate_evidence = {
        "evaluation_mode": evaluation_mode,
        "synthetic_verification_only": True,
        "required_protected_tiers": list(REQUIRED_PROTECTED_TIERS_V80),
        "run_provenance": provenance,
        "all_solvers_ok": all_solvers_ok,
        "all_certificates_valid": all_certs_valid,
        "active_token_speedup_80": sp_ratio if a5_ret >= 0.80 else 0.0,
        "active_token_speedup_95": sp_ratio if a5_ret >= 0.95 else 0.0,
        "o2_kl_improvement_matched_calls": (
            float(a1_score["eval_divergence"]["mean_step_kl_forward"])
            - float(a2_score["eval_divergence"]["mean_step_kl_forward"])
        )
        if g3_calls_matched
        else 0.0,
        "o2_holds_under_bit_control": bool(g3_bit_ctrl["o2_holds_under_bit_control"]),
        "zipf_slope_identifiable": bool(observables["slope_identifiable"]),
        "zipf_slope_rel_err": zipf_err,
        "fcd_beats_matched_random": bool(a9_res["budget_matched_to_a5"])
        and (a5_ret > float(a9_res["eval"]["retention_score"])),
        "zb_ceiling_pred_abs_err": abs(
            float(a3_res["frozen95"]["orth_energy_frac"])
            - float(a3_res["protected_ridge"]["deployed_rel_fit_energy_error"])
        ),
        "parametric_respects_fano": bool(a7_res["disjoint_transfer"]["parametric_respects_fano"]),
        "retrieval_fact_retention": float(a7_res["stored_recall"]["retrieval_accuracy"]),
        "protected_tier_regressions": {
            "A2_protected": max(0.0, base_prot_ret - float(a2_score["protected_retention_score"])),
            "A3_protected": max(0.0, base_prot_ret - float(a3_res["eval"]["protected_retention_score"])),
            "A5_protected": max(0.0, base_prot_ret - float(a5_score["protected_retention_score"])),
            "A8_protected": max(0.0, base_prot_ret - float(a8_res["eval"]["protected_retention_score"])),
        },
        "full_seq_kl_forward_ucb": float(a5_score["seq_kl_forward_ucb"])
        if a5_score["seq_kl_forward_ucb"] is not None
        else 1.0e9,
        "full_seq_kl_measured": (a5_score["seq_kl_forward_ucb"] is not None)
        and (not bool(a5_score["eval_divergence"]["support_mismatch"]))
        and bool(a5_score["eval_divergence"]["exact_marginalized"]),
        "num_eval_sequences": int(eval_seqs.shape[0]),
        "seq_kl_ci_n_clusters": int(a5_score["seq_kl_ci_n_clusters"]),
    }
    gates_res = evaluate_blackbox_recreation_gates_v80(
        gate_evidence,
        required_protected_tiers=REQUIRED_PROTECTED_TIERS_V80,
        evaluation_mode=evaluation_mode,
    )

    # Use EXACT fitted beta_zipf (NEVER silently substitute 2.0!) and explicit zero-floor assumption.
    if beta_val is not None:
        knee_ledger: dict[str, Any] = {
            "beta_source": "fitted_empirical",
            "is_fitted_forecast": True,
            "d_inf_assumption": "zero_floor_unidentified_asymptote",
            "empirical_min_error": float(observables["d_inf_floor"]),
            **compute_50_80_95_knee_ledger_v80(zipf_beta=float(beta_val), d_inf_floor=0.0),
        }
    else:
        knee_ledger = {
            "beta_source": "unidentifiable_no_forecast",
            "is_fitted_forecast": False,
            "zipf_beta": None,
            "d_inf_assumption": "zero_floor_unidentified_asymptote",
            "empirical_min_error": float(observables["d_inf_floor"]),
        }

    return {
        "schema_version": "chord.v8_0.blackbox_recreation_probe.v1",
        "status": "completed",
        "ok": all_solvers_ok and all_certs_valid and bool(integrity["integrity_ok"]),
        "evaluation_mode": evaluation_mode,
        "synthetic_schedule_semantics": {
            "a1_a2_matched_single_pass_for_g3": True,
            "g1_g2_live_only_untested_in_single_pass_smoke": True,
        },
        "instantiated_ledgers": {"teacher": probe.teacher_ledger, "student": student_ledger},
        "qwen25_reference_ledger": ref_ledger,
        "l4_memory_admission": l4_admission,
        "observables": observables,
        "knee_50_80_95_ledger": knee_ledger,
        "arms": arms_out,
        "gates": gates_res,
        "run_provenance": provenance,
    }
