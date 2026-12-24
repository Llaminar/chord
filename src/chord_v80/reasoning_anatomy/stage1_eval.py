# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 batched generation, dual-prefix scoring, EOS-safe parsing & benign-vs-FCD evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.reasoning_anatomy.census_recensus import summarize_arm_records_v80
from chord_v80.reasoning_anatomy.fcd_locator import (
    first_raw_divergence_index_v80,
    locate_fcd_pivots_batched_v80,
    score_dual_prefix_v80,
)
from chord_v80.reasoning_anatomy.gsm8k_parser import (
    EosTokenSpecV80,
    classify_token_roles_v80,
    extract_gsm8k_answer_v80,
    infer_numeric_flags_from_tokens_v80,
    normalize_eos_token_ids_v80,
    resolve_prob_initial_think_depth_v80,
    strip_terminal_eos_ids_v80,
    summarize_role_stratified_metrics_v80,
    truncate_at_first_eos_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.types import CANONICAL_TOKEN_ROLES_V80, ReasoningObservatoryConfigV80


def decode_piece_fn_v80(tokenizer: Any) -> Any:
    def _dec(ids: Sequence[int]) -> str:
        return str(tokenizer.decode([int(x) for x in ids]))

    return _dec


def decode_token_pieces_v80(tokenizer: Any, ids: Sequence[int]) -> list[str]:
    return [str(tokenizer.decode([int(tok)])) for tok in ids]


def batched_generate_all_v80(
    decoder: StatefulHybridDecoderV80,
    prompts: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    eos_token_id: EosTokenSpecV80,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    early_stop_check_every: int = 0,
) -> list[list[int]]:
    out: list[list[int]] = []
    for b0 in range(0, len(prompts), max(1, int(batch_size))):
        out.extend(
            decoder.generate_batched(
                prompts[b0 : b0 + batch_size],
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                device=device,
                dtype=dtype,
                early_stop_check_every=early_stop_check_every,
            )
        )
    return out


def _validate_unique_problem_ids_v80(problems: Sequence[Mapping[str, Any]]) -> None:
    """Reject duplicate ``problem_id`` entries upfront so metadata & recensus never conflict."""
    seen: set[str] = set()
    for prob in problems:
        pid = str(prob["problem_id"])
        if pid in seen:
            raise ValueError(f"Duplicate problem_id in problems: {pid!r}")
        seen.add(pid)


def evaluate_arm_traces_v80(
    traces: Sequence[Sequence[int]],
    problems: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    budget: int,
    eos_token_id: EosTokenSpecV80 = None,
) -> dict[str, Any]:
    _validate_unique_problem_ids_v80(problems)
    records: list[dict[str, Any]] = []
    eos_ids = normalize_eos_token_ids_v80(eos_token_id)
    eos_set = set(eos_ids)
    for gen, prob in zip(traces, problems, strict=True):
        gen_c = truncate_at_first_eos_v80(gen, eos_ids)
        parse_ids = strip_terminal_eos_ids_v80(gen_c, eos_ids)
        txt = str(tokenizer.decode(parse_ids))
        tok_texts, parse_is_num = infer_numeric_flags_from_tokens_v80(tokenizer, parse_ids)
        gen_is_num = list(parse_is_num) + [False] * (len(gen_c) - len(parse_is_num))
        ended_with_eos = bool(eos_set and gen_c and gen_c[-1] in eos_set)
        init_depth = resolve_prob_initial_think_depth_v80(prob)
        parsed = extract_gsm8k_answer_v80(
            txt,
            gold_answer=str(prob["gold_answer"]),
            token_ids=parse_ids,
            token_is_numeric=parse_is_num,
            token_texts=tok_texts,
            hit_max_tokens=(len(gen_c) >= budget) and not ended_with_eos,
            initial_think_depth=init_depth,
        )
        records.append(
            {
                "problem_id": str(prob["problem_id"]),
                "gold_answer": str(prob["gold_answer"]),
                "gen_ids": gen_c,
                "gen_is_numeric": gen_is_num,
                "gen_len": len(gen_c),
                "prompt_initial_think_depth": int(init_depth),
                "hit_max_tokens": bool(parsed["hit_max_tokens"]),
                "correct_strict": bool(parsed["correct_strict"]),
                "correct_fallback": bool(parsed["correct_fallback"]),
                "gold_in_trace": bool(parsed["gold_in_trace"]),
                "closed_think": bool(parsed["closed_think"]),
                "max_ngram_repeat": int(parsed["max_ngram_repeat"]),
                "is_repetition_loop": bool(parsed["is_repetition_loop"]),
                "loop_trigger": str(parsed["loop_trigger"]),
                "tail_window_len": int(parsed["tail_window_len"]),
                "tail_repeat_coverage": float(parsed["tail_repeat_coverage"]),
                "tail_unique_ngram_ratio": float(parsed["tail_unique_ngram_ratio"]),
                "tail_max_ngram_repeat": int(parsed["tail_max_ngram_repeat"]),
                "tail_nonrepeat_numeric_tokens": int(parsed["tail_nonrepeat_numeric_tokens"]),
                "terminal_periodic_span": int(parsed["terminal_periodic_span"]),
                "terminal_periodic_period": int(parsed["terminal_periodic_period"]),
                "terminal_periodic_copies": int(parsed["terminal_periodic_copies"]),
                "numeric_signal_source": str(parsed["numeric_signal_source"]),
                "strict_outcome": str(parsed["strict_outcome"]),
                "failure_mode": str(parsed["failure_mode"]),
                "strict_pred": parsed["strict_pred"],
                "fallback_pred": parsed["fallback_pred"],
            }
        )
    return summarize_arm_records_v80(records)


def summarize_group_stats_v80(vals: Sequence[dict[str, Any]]) -> dict[str, Any]:
    cnt = len(vals)
    role_counts = {r: 0 for r in CANONICAL_TOKEN_ROLES_V80}
    if cnt == 0:
        return {
            "count": 0,
            "mean_kl_fwd": None,
            "mean_kl_rev": None,
            "mean_gamma_t": None,
            "mean_gamma_s": None,
            "mean_top2_mass_t": None,
            "mean_entropy_t": None,
            "mean_student_rank_t1": None,
            "role_counts": role_counts,
            "role_fractions": {r: 0.0 for r in CANONICAL_TOKEN_ROLES_V80},
        }
    for v in vals:
        r_nm = str(v["role"])
        if r_nm in role_counts:
            role_counts[r_nm] += 1
    return {
        "count": cnt,
        "mean_kl_fwd": float(sum(v["kl_fwd"] for v in vals) / cnt),
        "mean_kl_rev": float(sum(v["kl_rev"] for v in vals) / cnt),
        "mean_gamma_t": float(sum(v["gamma_t"] for v in vals) / cnt),
        "mean_gamma_s": float(sum(v["gamma_s"] for v in vals) / cnt),
        "mean_top2_mass_t": float(sum(v["top2_mass_t"] for v in vals) / cnt),
        "mean_entropy_t": float(sum(v["entropy_t"] for v in vals) / cnt),
        "mean_student_rank_t1": float(sum(v["s_rank_t1"] for v in vals) / cnt),
        "role_counts": role_counts,
        "role_fractions": {r: float(c / cnt) for r, c in role_counts.items()},
    }


@torch.no_grad()
def batched_score_prefixes_gpu_v80(
    t_dec: StatefulHybridDecoderV80,
    s_dec: StatefulHybridDecoderV80,
    seq_batches: Sequence[tuple[Tensor, Tensor | None]],
    *,
    vocab_chunk_size: int,
) -> list[dict[str, Tensor]]:
    """Pure-GPU multi-batch dual-prefix scoring (ZERO transfer, ZERO ``lift_fresh``, 4-dtype FakeCUDA pure, `B17`)."""
    return [
        score_dual_prefix_v80(t_dec, s_dec, seq_t, attention_mask=mask_t, vocab_chunk_size=vocab_chunk_size)
        for seq_t, mask_t in seq_batches
    ]


def batched_score_prefixes_v80(
    t_dec: StatefulHybridDecoderV80,
    s_dec: StatefulHybridDecoderV80,
    prompts: Sequence[Sequence[int]],
    gens: Sequence[Sequence[int]],
    *,
    batch_size: int,
    vocab_chunk_size: int,
    eos_id: EosTokenSpecV80,
    device: torch.device,
) -> list[dict[str, Any] | None]:
    """Batched GPU dual-prefix scoring with deferred single-pass host readout AFTER all GPU batches complete (`B17`)."""
    n_tot = len(prompts)
    out: list[dict[str, Any] | None] = [None] * n_tot
    eos_ids = normalize_eos_token_ids_v80(eos_id)
    gens_c = [truncate_at_first_eos_v80(g, eos_ids) for g in gens]
    valid_idxs = [i for i in range(n_tot) if len(gens_c[i]) > 0]
    v_cap = getattr(t_dec, "vocab_size", None)
    pad_id = next((e for e in eos_ids if v_cap is None or e < int(v_cap)), 0)
    bsz_step = max(1, int(batch_size))

    batch_meta: list[tuple[list[int], list[int]]] = []
    seq_batches: list[tuple[Tensor, Tensor | None]] = []
    for b0 in range(0, len(valid_idxs), bsz_step):
        chunk = valid_idxs[b0 : b0 + bsz_step]
        seqs = [list(prompts[i]) + list(gens_c[i]) for i in chunk]
        max_l = max(len(s) for s in seqs)
        p_rows: list[list[int]] = []
        m_rows: list[list[bool]] = []
        pads: list[int] = []
        all_eq = True
        for s in seqs:
            pad_n = max_l - len(s)
            if pad_n > 0:
                all_eq = False
            pads.append(pad_n)
            p_rows.append([pad_id] * pad_n + s)
            m_rows.append([False] * pad_n + [True] * len(s))
        seq_t = torch.tensor(p_rows, dtype=torch.int64).to(device=device)
        mask_t = None if all_eq else torch.tensor(m_rows, dtype=torch.bool).to(device=device)
        batch_meta.append((chunk, pads))
        seq_batches.append((seq_t, mask_t))

    # Execute ALL GPU scoring batches before ANY device-to-host transfer!
    gpu_scores = batched_score_prefixes_gpu_v80(t_dec, s_dec, seq_batches, vocab_chunk_size=vocab_chunk_size)

    # Single deferred host readout AFTER all batches have finished on GPU!
    for (chunk, pads), sc in zip(batch_meta, gpu_scores, strict=True):
        stacked_f64 = (
            torch.stack(
                (
                    sc["kl_forward"],
                    sc["kl_reverse"],
                    sc["gamma_teacher"],
                    sc["gamma_student"],
                    sc["top2_mass_teacher"],
                    sc["entropy_teacher"],
                    sc["student_rank_of_teacher_top1"].to(dtype=torch.float64),
                    sc["top1_disagree"].to(dtype=torch.float64),
                ),
                dim=0,
            )
            .detach()
            .to("cpu")
            .tolist()
        )
        kl_f_b, kl_r_b, gt_b, gs_b, t2m_b, ent_b, rk_b, dis_b = stacked_f64
        for r_i, idx in enumerate(chunk):
            pad_n = pads[r_i]
            st = pad_n + len(prompts[idx]) - 1
            end = st + len(gens_c[idx])
            out[idx] = {
                "kl_forward": [float(x) for x in kl_f_b[r_i][st:end]],
                "kl_reverse": [float(x) for x in kl_r_b[r_i][st:end]],
                "gamma_teacher": [float(x) for x in gt_b[r_i][st:end]],
                "gamma_student": [float(x) for x in gs_b[r_i][st:end]],
                "top2_mass_teacher": [float(x) for x in t2m_b[r_i][st:end]],
                "entropy_teacher": [float(x) for x in ent_b[r_i][st:end]],
                "student_rank_of_teacher_top1": [int(round(x)) for x in rk_b[r_i][st:end]],
                "top1_disagree": [bool(x > 0.5) for x in dis_b[r_i][st:end]],
                "teacher_top1_id": sc["teacher_top1_id"][r_i : r_i + 1, pad_n:],
                "teacher_runnerup_id": sc["teacher_runnerup_id"][r_i : r_i + 1, pad_n:],
            }
    return out


def collect_stage1_for_budget_v80(
    t_dec: StatefulHybridDecoderV80,
    s_dec: StatefulHybridDecoderV80,
    problems: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    budget: int,
    cfg: ReasoningObservatoryConfigV80,
    device: torch.device,
    dtype: torch.dtype,
    eos_id: EosTokenSpecV80,
    teacher_gens_precomputed: Sequence[Sequence[int]] | None = None,
    student_gens_precomputed: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Run Stage 1 batched generation, dual-prefix scoring, FCD localization & benign-vs-FCD comparison."""
    _validate_unique_problem_ids_v80(problems)
    prompts = [[int(x) for x in p["prompt_ids"]] for p in problems]
    t_gens_raw = (
        [[int(x) for x in g] for g in teacher_gens_precomputed]
        if teacher_gens_precomputed is not None
        else batched_generate_all_v80(
            t_dec,
            prompts,
            max_new_tokens=budget,
            eos_token_id=eos_id,
            batch_size=cfg.batch_size,
            device=device,
            dtype=dtype,
            early_stop_check_every=cfg.early_stop_check_every,
        )
    )
    s_gens_raw = (
        [[int(x) for x in g] for g in student_gens_precomputed]
        if student_gens_precomputed is not None
        else batched_generate_all_v80(
            s_dec,
            prompts,
            max_new_tokens=budget,
            eos_token_id=eos_id,
            batch_size=cfg.batch_size,
            device=device,
            dtype=dtype,
            early_stop_check_every=cfg.early_stop_check_every,
        )
    )
    t_gens = [truncate_at_first_eos_v80(g, eos_id) for g in t_gens_raw]
    s_gens = [truncate_at_first_eos_v80(g, eos_id) for g in s_gens_raw]
    t_eval = evaluate_arm_traces_v80(t_gens, problems, tokenizer, budget=budget, eos_token_id=eos_id)
    s_eval = evaluate_arm_traces_v80(s_gens, problems, tokenizer, budget=budget, eos_token_id=eos_id)

    sc_t_all = batched_score_prefixes_v80(
        t_dec, s_dec, prompts, t_gens, batch_size=cfg.batch_size, vocab_chunk_size=cfg.vocab_chunk_size,
        eos_id=eos_id, device=device,
    )
    sc_s_all = batched_score_prefixes_v80(
        t_dec, s_dec, prompts, s_gens, batch_size=cfg.batch_size, vocab_chunk_size=cfg.vocab_chunk_size,
        eos_id=eos_id, device=device,
    )

    def _new_bucket() -> dict[str, list[Any]]:
        return {k: [] for k in ("roles", "kl_f", "kl_r", "gam_t", "gam_s", "t2m", "ent", "rank", "flip")}

    pt_b, ps_b = _new_bucket(), _new_bucket()
    t_right_s_wrong: list[dict[str, Any]] = []
    n_diverged_total = 0
    n_diverged_recovered = 0
    trace_bundle: list[dict[str, Any]] = []
    per_problem_token_scores: list[dict[str, Any]] = []

    for idx, prob in enumerate(problems):
        p_ids = prompts[idx]
        tg, sg = t_gens[idx], s_gens[idx]
        t0 = first_raw_divergence_index_v80(tg, sg)
        s_strict = bool(s_eval["records"][idx]["correct_strict"])
        t_strict = bool(t_eval["records"][idx]["correct_strict"])
        if t0 is not None:
            n_diverged_total += 1
            if s_strict:
                n_diverged_recovered += 1
        p_pieces = decode_token_pieces_v80(tokenizer, p_ids)

        roles_t: list[str] = []
        pieces_t: list[str] = []
        st_rec = sc_t_all[idx]
        if st_rec is not None:
            pieces_t = decode_token_pieces_v80(tokenizer, tg)
            roles_t = classify_token_roles_v80(tg, pieces_t, prompt_texts=p_pieces)
            pt_b["roles"].extend(roles_t)
            pt_b["kl_f"].extend(st_rec["kl_forward"])
            pt_b["kl_r"].extend(st_rec["kl_reverse"])
            pt_b["gam_t"].extend(st_rec["gamma_teacher"])
            pt_b["gam_s"].extend(st_rec["gamma_student"])
            pt_b["t2m"].extend(st_rec["top2_mass_teacher"])
            pt_b["ent"].extend(st_rec["entropy_teacher"])
            pt_b["rank"].extend(st_rec["student_rank_of_teacher_top1"])
            pt_b["flip"].extend(st_rec["top1_disagree"])

        roles_s: list[str] = []
        ss_rec = sc_s_all[idx]
        sc_s_gpu: dict[str, Tensor] | None = None
        if ss_rec is not None:
            pieces_s = decode_token_pieces_v80(tokenizer, sg)
            roles_s = classify_token_roles_v80(sg, pieces_s, prompt_texts=p_pieces)
            ps_b["roles"].extend(roles_s)
            ps_b["kl_f"].extend(ss_rec["kl_forward"])
            ps_b["kl_r"].extend(ss_rec["kl_reverse"])
            ps_b["gam_t"].extend(ss_rec["gamma_teacher"])
            ps_b["gam_s"].extend(ss_rec["gamma_student"])
            ps_b["t2m"].extend(ss_rec["top2_mass_teacher"])
            ps_b["ent"].extend(ss_rec["entropy_teacher"])
            ps_b["rank"].extend(ss_rec["student_rank_of_teacher_top1"])
            ps_b["flip"].extend(ss_rec["top1_disagree"])
            sc_s_gpu = {
                "teacher_top1_id": ss_rec["teacher_top1_id"],
                "teacher_runnerup_id": ss_rec["teacher_runnerup_id"],
            }

        def _compact_scores(sc_d: dict[str, Any] | None, r_list: list[str]) -> dict[str, Any] | None:
            if sc_d is None:
                return None
            return {
                "roles": r_list,
                "kl_forward": sc_d["kl_forward"],
                "kl_reverse": sc_d["kl_reverse"],
                "gamma_teacher": sc_d["gamma_teacher"],
                "gamma_student": sc_d["gamma_student"],
                "top2_mass_teacher": sc_d["top2_mass_teacher"],
                "entropy_teacher": sc_d["entropy_teacher"],
                "student_rank_of_teacher_top1": sc_d["student_rank_of_teacher_top1"],
                "top1_disagree": sc_d["top1_disagree"],
            }

        per_problem_token_scores.append(
            {
                "problem_id": str(prob["problem_id"]),
                "t0_raw_divergence": t0,
                "teacher_prefix": _compact_scores(st_rec, roles_t),
                "student_prefix": _compact_scores(ss_rec, roles_s),
            }
        )

        init_d = resolve_prob_initial_think_depth_v80(prob)
        rec = {
            "problem_id": str(prob["problem_id"]),
            "prompt_ids": p_ids,
            "prompt_pieces": p_pieces,
            "teacher_gen_ids": tg,
            "teacher_pieces": pieces_t,
            "roles_t": roles_t,
            "student_gen_ids": sg,
            "roles_s": roles_s,
            "gold_answer": str(prob["gold_answer"]),
            "prompt_initial_think_depth": init_d,
            "prompt_opens_think": init_d > 0,
            "t0_raw_divergence": t0,
            "student_correct_strict": s_strict,
            "score_s": sc_s_gpu,
            "ss_rec": ss_rec,
        }
        trace_bundle.append(rec)
        if t_strict and not s_strict:
            t_right_s_wrong.append(rec)

    fcd_pivots = locate_fcd_pivots_batched_v80(
        t_dec,
        s_dec,
        t_right_s_wrong,
        decode_tokens_fn=decode_piece_fn_v80(tokenizer),
        max_new_tokens=budget,
        eos_token_id=eos_id,
        device=device,
        dtype=dtype,
        batch_size=cfg.batch_size,
    )
    piv_by_id = {str(p["problem_id"]): p for p in fcd_pivots}
    fcd_vals: list[dict[str, Any]] = []
    fcd_cert_vals: list[dict[str, Any]] = []
    benign_vals: list[dict[str, Any]] = []
    unrec_vals: list[dict[str, Any]] = []
    nonflip_vals: list[dict[str, Any]] = []
    for rec in trace_bundle:
        ss = rec["ss_rec"]
        if ss is None:
            continue
        pid = str(rec["problem_id"])
        p_obj = piv_by_id.get(pid)
        p_tstar = None if (p_obj is None or p_obj.get("t_star_fcd") is None) else int(p_obj["t_star_fcd"])
        p_cert = bool(p_obj["earliest_certified"]) if p_tstar is not None and p_obj is not None else False
        s_ok = bool(rec["student_correct_strict"])
        roles_s_r = rec["roles_s"]
        for i_t in range(len(ss["kl_forward"])):
            row = {
                "kl_fwd": ss["kl_forward"][i_t],
                "kl_rev": ss["kl_reverse"][i_t],
                "gamma_t": ss["gamma_teacher"][i_t],
                "gamma_s": ss["gamma_student"][i_t],
                "top2_mass_t": ss["top2_mass_teacher"][i_t],
                "entropy_t": ss["entropy_teacher"][i_t],
                "s_rank_t1": ss["student_rank_of_teacher_top1"][i_t],
                "role": roles_s_r[i_t],
            }
            if p_tstar is not None and i_t == p_tstar:
                fcd_vals.append(row)
                if p_cert:
                    fcd_cert_vals.append(row)
            elif ss["top1_disagree"][i_t]:
                if s_ok:
                    benign_vals.append(row)
                else:
                    unrec_vals.append(row)
            else:
                nonflip_vals.append(row)

    valid_pivs = [x for x in fcd_pivots if x.get("t_star_fcd") is not None]
    n_bver = sum(1 for x in valid_pivs if x.get("bracket_verified", True))
    n_ecert = sum(1 for x in valid_pivs if x.get("earliest_certified", False))
    rescue_rate = (
        float(sum(1 for x in valid_pivs if x["single_token_swap_rescued"]) / len(valid_pivs)) if valid_pivs else None
    )
    return {
        "budget": int(budget),
        "resolved_eos_token_ids": list(normalize_eos_token_ids_v80(eos_id)),
        "problem_gold_answers": {str(p["problem_id"]): str(p["gold_answer"]) for p in problems},
        "teacher": t_eval,
        "student": s_eval,
        "n_diverged": n_diverged_total,
        "post_divergence_recovery_rate": (
            float(n_diverged_recovered / n_diverged_total) if n_diverged_total > 0 else None
        ),
        "n_teacher_right_student_wrong": len(t_right_s_wrong),
        "n_fcd_pivots_bracket_verified": n_bver,
        "n_fcd_pivots_earliest_certified": n_ecert,
        "fcd_pivots": fcd_pivots,
        "single_token_swap_rescue_rate": rescue_rate,
        "fcd_vs_benign_comparison": {
            "fcd_pivots": summarize_group_stats_v80(fcd_vals),
            "fcd_pivots_earliest_certified": summarize_group_stats_v80(fcd_cert_vals),
            "benign_flips": summarize_group_stats_v80(benign_vals),
            "unrecovered_other_flips": summarize_group_stats_v80(unrec_vals),
            "non_flips": summarize_group_stats_v80(nonflip_vals),
        },
        "per_problem_token_scores": per_problem_token_scores,
        "role_metrics_teacher_prefix": summarize_role_stratified_metrics_v80(
            pt_b["roles"], pt_b["kl_f"], pt_b["gam_t"], pt_b["ent"], pt_b["flip"],
            kl_rev=pt_b["kl_r"], gamma_s=pt_b["gam_s"], top2_mass_t=pt_b["t2m"], s_rank_t1=pt_b["rank"],
        ),
        "role_metrics_student_prefix": summarize_role_stratified_metrics_v80(
            ps_b["roles"], ps_b["kl_f"], ps_b["gam_t"], ps_b["ent"], ps_b["flip"],
            kl_rev=ps_b["kl_r"], gamma_s=ps_b["gam_s"], top2_mass_t=ps_b["t2m"], s_rank_t1=ps_b["rank"],
        ),
        "_trace_bundle": trace_bundle,
    }
