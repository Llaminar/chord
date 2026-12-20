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

from chord_v80.reasoning_anatomy.fcd_locator import (
    first_raw_divergence_index_v80,
    locate_fcd_pivots_batched_v80,
    score_dual_prefix_v80,
)
from chord_v80.reasoning_anatomy.gsm8k_parser import (
    classify_token_roles_v80,
    extract_gsm8k_answer_v80,
    strip_terminal_eos_ids_v80,
    summarize_role_stratified_metrics_v80,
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
    eos_token_id: int | None,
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


def evaluate_arm_traces_v80(
    traces: Sequence[Sequence[int]],
    problems: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    budget: int,
    eos_token_id: int | None = None,
) -> dict[str, Any]:
    strict_ok = 0
    fallback_ok = 0
    closed_cnt = 0
    failure_census: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    for gen, prob in zip(traces, problems, strict=True):
        parse_ids = strip_terminal_eos_ids_v80(gen, eos_token_id)
        txt = str(tokenizer.decode(parse_ids))
        parsed = extract_gsm8k_answer_v80(
            txt, gold_answer=str(prob["gold_answer"]), token_ids=gen, hit_max_tokens=len(gen) >= budget
        )
        strict_ok += int(parsed["correct_strict"])
        fallback_ok += int(parsed["correct_fallback"])
        closed_cnt += int(parsed["closed_think"])
        fm = str(parsed["failure_mode"])
        failure_census[fm] = failure_census.get(fm, 0) + 1
        records.append(
            {
                "problem_id": str(prob["problem_id"]),
                "gen_ids": [int(x) for x in gen],
                "gen_len": len(gen),
                "hit_max_tokens": bool(parsed["hit_max_tokens"]),
                "correct_strict": bool(parsed["correct_strict"]),
                "correct_fallback": bool(parsed["correct_fallback"]),
                "closed_think": bool(parsed["closed_think"]),
                "max_ngram_repeat": int(parsed["max_ngram_repeat"]),
                "failure_mode": fm,
                "strict_pred": parsed["strict_pred"],
                "fallback_pred": parsed["fallback_pred"],
            }
        )
    n = max(1, len(problems))
    return {
        "n_problems": len(problems),
        "strict_accuracy": float(strict_ok / n),
        "fallback_accuracy": float(fallback_ok / n),
        "thinking_closure_rate": float(closed_cnt / n),
        "failure_mode_census": failure_census,
        "records": records,
    }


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
    eos_id: int | None,
    device: torch.device,
) -> list[dict[str, Any] | None]:
    """Batched GPU dual-prefix scoring with deferred single-pass host readout AFTER all GPU batches complete (`B17`)."""
    n_tot = len(prompts)
    out: list[dict[str, Any] | None] = [None] * n_tot
    valid_idxs = [i for i in range(n_tot) if len(gens[i]) > 0]
    pad_id = 0 if eos_id is None else int(eos_id)
    bsz_step = max(1, int(batch_size))

    batch_meta: list[tuple[list[int], list[int]]] = []
    seq_batches: list[tuple[Tensor, Tensor | None]] = []
    for b0 in range(0, len(valid_idxs), bsz_step):
        chunk = valid_idxs[b0 : b0 + bsz_step]
        seqs = [list(prompts[i]) + list(gens[i]) for i in chunk]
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
            end = st + len(gens[idx])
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
    eos_id: int | None,
) -> dict[str, Any]:
    """Run Stage 1 batched generation, dual-prefix scoring, FCD localization & benign-vs-FCD comparison."""
    prompts = [[int(x) for x in p["prompt_ids"]] for p in problems]
    t_gens = batched_generate_all_v80(
        t_dec,
        prompts,
        max_new_tokens=budget,
        eos_token_id=eos_id,
        batch_size=cfg.batch_size,
        device=device,
        dtype=dtype,
        early_stop_check_every=cfg.early_stop_check_every,
    )
    s_gens = batched_generate_all_v80(
        s_dec,
        prompts,
        max_new_tokens=budget,
        eos_token_id=eos_id,
        batch_size=cfg.batch_size,
        device=device,
        dtype=dtype,
        early_stop_check_every=cfg.early_stop_check_every,
    )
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
        p_tstar = None if p_obj is None else int(p_obj["t_star_fcd"])
        p_cert = bool(p_obj["earliest_certified"]) if p_obj is not None else False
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

    n_bver = sum(1 for x in fcd_pivots if x.get("bracket_verified", True))
    n_ecert = sum(1 for x in fcd_pivots if x.get("earliest_certified", False))
    rescue_rate = (
        float(sum(1 for x in fcd_pivots if x["single_token_swap_rescued"]) / len(fcd_pivots)) if fcd_pivots else None
    )
    return {
        "budget": int(budget),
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
