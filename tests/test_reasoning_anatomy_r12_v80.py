# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 12 regression suite closing Astra R11-01..R11-09 (gold conflicts, Holdout, O(N) parser, mutations)."""

from __future__ import annotations

import copy
import itertools
import math
import time
from typing import Any

import pytest
import torch

from chord_v80.reasoning_anatomy.causal_analysis import run_multi_pivot_causal_suite_v80
from chord_v80.reasoning_anatomy.census_recensus import recensus_arm_records_v80, recensus_report_v80
from chord_v80.reasoning_anatomy.dyadic_ops import run_dyadic_step_v80
from chord_v80.reasoning_anatomy.fcd_locator import score_dual_prefix_v80
from chord_v80.reasoning_anatomy.gsm8k_parser import extract_gsm8k_answer_v80
from chord_v80.reasoning_anatomy.live_loader import build_live_observatory_config_v80
from chord_v80.reasoning_anatomy.mixer_ops import step_full_attn_mixer_v80
from chord_v80.reasoning_anatomy.numeric_scanner import (
    _extract_fallback_numbers_v80,
    _needs_rhs_consume_v80,
    normalize_numeric_answer_v80,
)
from chord_v80.reasoning_anatomy.pipeline import run_observatory_pipeline_v80
from chord_v80.reasoning_anatomy.pivot_diagnostics import analyze_gdn_and_attn_at_pivots_v80
from chord_v80.reasoning_anatomy.recensus_sync import _validate_score_elements_v80
from chord_v80.reasoning_anatomy.stage1_eval import collect_stage1_for_budget_v80, evaluate_arm_traces_v80
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.subspace_batch import compute_batched_grassmann_angles_f64
from chord_v80.reasoning_anatomy.subspace_geometry import (
    compute_gram_rank_metrics_f64,
    compute_grassmann_angles_f64,
)
from chord_v80.reasoning_anatomy.synthetic_model import (
    TinyObservatoryTokenizerV80,
    build_synthetic_teacher_student_pair_v80,
)
from chord_v80.reasoning_anatomy.types import ReasoningObservatoryConfigV80

_CORE = ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")


def _rec(pid: str, gids: list[int], ok: bool, *, gold: str | None = None, depth: int = 0) -> dict[str, Any]:
    r: dict[str, Any] = {
        "problem_id": pid,
        "gen_ids": list(gids),
        "hit_max_tokens": False,
        "correct_strict": ok,
        "correct_fallback": ok,
        "closed_think": True,
        "prompt_initial_think_depth": depth,
        "failure_mode": "correct" if ok else "math_semantic_error",
    }
    if gold is not None:
        r["gold_answer"] = gold
    return r


def _mk_rep(
    bk: str,
    t_recs: list[dict[str, Any]] | None,
    s_recs: list[dict[str, Any]] | None,
    arms: dict[str, Any],
    *,
    top_eos: list[int] | None = None,
    s1_eos: list[int] | None = None,
    s3_eos: list[int] | None = None,
    inter: Any = None,
    patches: Any = None,
    pg: dict[str, str] | None = None,
    prov_golds: dict[str, str] | None = None,
    s2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    s1_b: dict[str, Any] = {"budget": 16, "fcd_pivots": [{"problem_id": "p0", "t_fcd": 0}]}
    if t_recs is not None:
        s1_b["teacher"] = {"records": copy.deepcopy(t_recs)}
    if s_recs is not None:
        s1_b["student"] = {"records": copy.deepcopy(s_recs)}
    if s1_eos is not None:
        s1_b["resolved_eos_token_ids"] = list(s1_eos)
    if pg is not None:
        s1_b["problem_gold_answers"] = dict(pg)
    s3_b: dict[str, Any] = {"macro_swap_arms": copy.deepcopy(arms), "macro_swap_interaction": copy.deepcopy(inter)}
    if patches is not None:
        s3_b["surgical_patches"] = copy.deepcopy(patches)
    if s3_eos is not None:
        s3_b["resolved_eos_token_ids"] = list(s3_eos)
    rep: dict[str, Any] = {"stage1_dual_prefix_and_fcd": {"16": s1_b}, "stage3_causal_localization": {bk: s3_b}}
    if top_eos is not None:
        rep["resolved_eos_token_ids"] = list(top_eos)
    if prov_golds is not None:
        rep["run_provenance"] = {
            "dataset_splits": {"gsm8k_eval_content": [{"id": k, "gold": v} for k, v in prov_golds.items()]}
        }
    if s2 is not None:
        rep["stage2_subspace_and_state_geometry"] = copy.deepcopy(s2)
    return rep


def test_r11_01_gold_conflicts_never_manufacture_interaction_v80() -> None:
    """R11-01: Original gold conflicts (records, problem_gold_answers, provenance) fail closed on Pass 1 & Pass 2."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])
    g42, g9 = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id]

    for ts_recs, prior_i, use_prov in itertools.product(
        (True, False), (None, {"reasoning_interaction_residual": 0.0}), (False, True)
    ):
        t_r = [_rec("p0", g42, True, gold=None if use_prov else "42")]
        s_r = [_rec("p0", g42, True, gold=None if use_prov else "42")]
        ts_arm = {"strict_accuracy": 1.0, **({"records": copy.deepcopy(t_r)} if ts_recs else {})}
        arms = {
            "T": copy.deepcopy(ts_arm),
            "S": copy.deepcopy(ts_arm),
            "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]},
            "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]},
        }
        rep = _mk_rep(
            "16", t_r, s_r, arms, top_eos=[eos_id], inter=prior_i, patches={"l0": 0.3},
            prov_golds={"p0": "42"} if use_prov else None,
        )
        o1 = recensus_report_v80(rep, tokenizer=tok)
        s3_1 = o1["stage3_causal_localization"]["16"]
        assert s3_1["macro_swap_interaction"] is None and s3_1["surgical_patches"] is None
        assert s3_1["macro_swap_arms"]["Swap_VocabOnly"]["records"][0]["gold_answer"] == "9"
        o2 = recensus_report_v80(o1, tokenizer=tok)
        assert o2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        for g_exp, want_res in (("42", 2.0), ("9", -2.0)):
            o_ex = recensus_report_v80(rep, tokenizer=tok, gold_answers={"p0": g_exp})
            assert o_ex["stage3_causal_localization"]["16"]["macro_swap_interaction"][
                "reasoning_interaction_residual"
            ] == want_res
            o_ex2 = recensus_report_v80(o_ex, tokenizer=tok)
            assert o_ex2["stage3_causal_localization"]["16"]["macro_swap_interaction"][
                "reasoning_interaction_residual"
            ] == want_res

    # Stage 1 internal conflicts (student vs teacher, and records vs problem_gold_answers) fail closed on Pass 1 & 2.
    for s_gold, pg_gold in (("9", "42"), ("42", "9")):
        rep_s1c = _mk_rep(
            "16",
            [_rec("p0", g42, True, gold="42")],
            [_rec("p0", g9 if s_gold == "9" else g42, True, gold=s_gold)],
            {
                "T": {"strict_accuracy": 1.0},
                "S": {"strict_accuracy": 1.0},
                "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
                "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
            },
            top_eos=[eos_id],
            pg={"p0": pg_gold},
            inter={"reasoning_interaction_residual": 0.0},
        )
        o_c1 = recensus_report_v80(rep_s1c, tokenizer=tok)
        assert o_c1["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        assert o_c1["stage1_dual_prefix_and_fcd"]["16"]["problem_gold_answers"]["p0"] == pg_gold
        o_c2 = recensus_report_v80(o_c1, tokenizer=tok)
        assert o_c2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    # Stage 1 ("42") vs all-4 record-bearing Stage 3 arms ("9") conflict fails closed on Pass 1 & Pass 2!
    arms_s3_9 = {k: {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]} for k in _CORE}
    rep_s13c = _mk_rep(
        "16", [_rec("p0", g42, True, gold="42")], [_rec("p0", g42, True, gold="42")], arms_s3_9,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0},
    )
    o_13c = recensus_report_v80(rep_s13c, tokenizer=tok)
    assert o_13c["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
    o_13c2 = recensus_report_v80(o_13c, tokenizer=tok)
    assert o_13c2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    # Unmatched missing-gold T/S vs V/B "9" with contradictory provenance default "42" fails closed on Pass 1 & 2.
    arms_unm = {
        "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True)]},
        "S": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True)]},
        "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g42, False, gold="9")]},
        "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g42, False, gold="9")]},
    }
    rep_unm = _mk_rep(
        "123", [_rec("p0", g42, True)], [_rec("p0", g42, True)], arms_unm,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 2.0}, prov_golds={"p0": "42"},
    )
    ou1 = recensus_report_v80(rep_unm, tokenizer=tok)
    assert ou1["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    ou2 = recensus_report_v80(ou1, tokenizer=tok)
    assert ou2["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    ou_fix = recensus_report_v80(rep_unm, tokenizer=tok, gold_answers={"p0": "9"})
    s3_fix = ou_fix["stage3_causal_localization"]["123"]
    assert s3_fix["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0
    assert recensus_report_v80(ou_fix, tokenizer=tok)["stage3_causal_localization"]["123"]["macro_swap_interaction"][
        "reasoning_interaction_residual"
    ] == 0.0

    # Positive control (R10-02): 2-problem matched & unmatched without contradictory defaults harmonizes cleanly 2/2.
    for bk in ("16", "123"):
        tr2 = [_rec("p0", g42, True), _rec("p1", g42, True)]
        vb2 = [_rec("p0", g42, False, gold="9"), _rec("p1", g42, False, gold="9")]
        arms_pos = {
            "T": {"strict_accuracy": 1.0, "records": copy.deepcopy(tr2)},
            "S": {"strict_accuracy": 1.0, "records": copy.deepcopy(tr2)},
            "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(vb2)},
            "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(vb2)},
        }
        o_pos = recensus_report_v80(
            _mk_rep(bk, tr2, tr2, arms_pos, top_eos=[eos_id], inter={"reasoning_interaction_residual": 2.0}),
            tokenizer=tok,
        )
        s3_pos = o_pos["stage3_causal_localization"][bk]
        assert s3_pos["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0
        assert all(s3_pos["macro_swap_arms"][k]["recensus_diff"]["used_gold_reparse_count"] == 2 for k in _CORE)


def test_r11_02_unmatched_summary_participants_and_incomplete_gold_v80() -> None:
    """R11-02: Unmatched summary-only participants & 1/2 incomplete reparsing NEVER certify interactions."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])
    g42, g9 = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id]

    # All 24 permutations × 4 (tokenizer, default_gold) combos × Pass 1 & Pass 2.
    for perm in itertools.permutations(_CORE):
        for use_tok, use_def in itertools.product((False, True), (False, True)):
            raw_arms = {
                k: (
                    {"strict_accuracy": 1.0}
                    if k in ("T", "S")
                    else {"strict_accuracy": 0.0, "records": [_rec("p0", g42, False, gold="9")]}
                )
                for k in perm
            }
            rep = _mk_rep(
                "123", [_rec("p0", g42, True)], [_rec("p0", g42, True)], raw_arms,
                top_eos=[eos_id], inter={"reasoning_interaction_residual": 2.0},
                prov_golds={"p0": "42"} if use_def else None,
            )
            o1 = recensus_report_v80(rep, tokenizer=tok if use_tok else None)
            assert o1["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
            o2 = recensus_report_v80(o1, tokenizer=tok if use_tok else None)
            assert o2["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None

    # All 14 mixed summary/record core subsets + optional Swap_FFNOnly summary mixed with record core.
    for bits in itertools.product((False, True), repeat=4):
        if all(bits) or not any(bits):
            continue
        arms_m = {
            k: (
                {
                    "strict_accuracy": 1.0 if k in ("T", "S") else 0.0,
                    "records": [_rec("p0", g42, k in ("T", "S"), gold="42" if k in ("T", "S") else "9")],
                }
                if b
                else {"strict_accuracy": 1.0 if k in ("T", "S") else 0.0}
            )
            for k, b in zip(_CORE, bits, strict=True)
        }
        om = recensus_report_v80(
            _mk_rep("123", [_rec("p0", g42, True)], [_rec("p0", g42, True)], arms_m, top_eos=[eos_id],
                    inter={"reasoning_interaction_residual": 2.0}),
            tokenizer=tok,
        )
        assert om["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    arms_opt = {
        **{k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]} for k in _CORE},
        "Swap_FFNOnly": {"strict_accuracy": 0.5},
    }
    o_opt = recensus_report_v80(
        _mk_rep("123", [_rec("p0", g42, True)], [_rec("p0", g42, True)], arms_opt, top_eos=[eos_id],
                inter={"reasoning_interaction_residual": 0.0}),
        tokenizer=tok,
    )
    assert o_opt["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None

    # Incomplete 1/2 gold reparsing (swap accuracy flip AND Stage 1 accuracy flip with 2nd record lacking gold).
    for bk in ("16", "123"):
        tr_inc = [_rec("p0", g42, True, gold="9"), _rec("p1", g42, True)]
        vb_inc = [_rec("p0", g42, True, gold="9"), _rec("p1", g42, False)]
        arms_inc = {
            "T": {"strict_accuracy": 1.0, "records": copy.deepcopy(tr_inc)},
            "S": {"strict_accuracy": 1.0, "records": copy.deepcopy(tr_inc)},
            "Swap_VocabOnly": {"strict_accuracy": 0.5, "records": copy.deepcopy(vb_inc)},
            "Swap_BackboneOnly": {"strict_accuracy": 0.5, "records": copy.deepcopy(vb_inc)},
        }
        o_inc = recensus_report_v80(
            _mk_rep(bk, tr_inc, tr_inc, arms_inc, top_eos=[eos_id], inter={"reasoning_interaction_residual": 1.0}),
            tokenizer=tok,
        )
        assert o_inc["stage3_causal_localization"][bk]["macro_swap_interaction"] is None
    # Matched Stage 1 ts_ok_chg on p0 while p1 has no gold (swaps unchanged) must also fail closed!
    s1_t_flip = [_rec("p0", g9, True, gold="42"), _rec("p1", g42, True)]
    s1_s_ok = [_rec("p0", g42, True, gold="42"), _rec("p1", g42, True)]
    sw_ok = [_rec("p0", g42, True, gold="42"), _rec("p1", g42, True)]
    arms_s1f = {
        "T": {"strict_accuracy": 1.0},
        "S": {"strict_accuracy": 1.0},
        "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": copy.deepcopy(sw_ok)},
        "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": copy.deepcopy(sw_ok)},
    }
    o_s1f = recensus_report_v80(
        _mk_rep("16", s1_t_flip, s1_s_ok, arms_s1f, top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}),
        tokenizer=tok,
    )
    assert o_s1f["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None


def test_r11_03_holdout_576_matrix_and_cross_budget_isolation_v80() -> None:
    """R11-03: 576-config Holdout isolation matrix + cross-budget/summary Holdout2 checks (0 failures)."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])
    g42, g9 = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id]

    count = 0
    for bk, core_mode, prior_i, meta_cfg, h_cfg, ov_cfg in itertools.product(
        ("16", "123"),
        ("all_recs", "sum_backbone", "all_sum"),
        (None, {"reasoning_interaction_residual": 1.0}),
        ("none", "pg_h", "prov_h", "both_h"),
        ("h_ok", "h_dup", "h_with_h2"),
        ("none", "gold_h_9", "depth_h_1", "gold_h_42"),
    ):
        t_r = [_rec("p0", g42, True, gold="42")]
        s_r = [_rec("p0", g9, False, gold="42")]
        if core_mode == "all_recs":
            arms = {
                "T": {"strict_accuracy": 1.0, "records": copy.deepcopy(t_r)},
                "S": {"strict_accuracy": 0.0, "records": copy.deepcopy(s_r)},
                "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(s_r)},
                "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(s_r)},
            }
        elif core_mode == "sum_backbone":
            arms = {
                "T": {"strict_accuracy": 1.0, "records": copy.deepcopy(t_r)},
                "S": {"strict_accuracy": 0.0, "records": copy.deepcopy(s_r)},
                "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(s_r)},
                "Swap_BackboneOnly": {"strict_accuracy": 0.0},
            }
        else:
            arms = {k: {"strict_accuracy": 1.0 if k == "T" else 0.0} for k in _CORE}
        h_rec = _rec("h", [w_hs, w_42, eos_id, eos_id] if h_cfg == "h_dup" else g42, True, gold="42")
        arms["Holdout"] = {"strict_accuracy": 1.0, "records": [h_rec]}
        if h_cfg == "h_with_h2":
            arms["Holdout2"] = {"strict_accuracy": 0.5}
        pg = {"p0": "42", "h": "42"} if meta_cfg in ("pg_h", "both_h") else None
        prov = {"p0": "42", "h": "42"} if meta_cfg in ("prov_h", "both_h") else None
        rep = _mk_rep(
            bk, t_r, s_r, arms, top_eos=[eos_id], inter=prior_i, patches={"l0": 0.3},
            pg=pg, prov_golds=prov, s2={bk: {"layer_geometry": {"l0": 0.7}}},
        )
        kw: dict[str, Any] = {"tokenizer": tok}
        if ov_cfg == "gold_h_9":
            kw["gold_answers"] = {"h": "9"}
        elif ov_cfg == "gold_h_42":
            kw["gold_answers"] = {"h": "42"}
        elif ov_cfg == "depth_h_1":
            kw["initial_think_depths"] = {"h": 1}
        out = recensus_report_v80(rep, **kw)
        s3 = out["stage3_causal_localization"][bk]
        assert s3["surgical_patches"] == {"l0": 0.3}
        assert out["stage2_subspace_and_state_geometry"][bk]["layer_geometry"] == {"l0": 0.7}
        assert out["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == [{"problem_id": "p0", "t_fcd": 0}]
        want_none = (prior_i is None) or (bk == "123" and core_mode == "sum_backbone")
        if want_none:
            assert s3["macro_swap_interaction"] is None
        else:
            assert s3["macro_swap_interaction"]["reasoning_interaction_residual"] == 1.0
        if h_cfg == "h_with_h2":
            h_changed = (h_cfg == "h_dup") or ov_cfg in ("gold_h_9", "depth_h_1")
            assert (s3["macro_swap_arms"]["Holdout2"]["strict_accuracy"] is None) if h_changed else (
                s3["macro_swap_arms"]["Holdout2"]["strict_accuracy"] == 0.5
            )
        count += 1
    assert count == 576

    # Matched summary-only Holdout2 (no record-bearing Holdout) invalidated by Holdout-only gold/depth; core preserved!
    t_r, s_r = [_rec("p0", g42, True, gold="42")], [_rec("p0", g9, False, gold="42")]
    arms_h2 = {
        "T": {"strict_accuracy": 1.0, "records": copy.deepcopy(t_r)},
        "S": {"strict_accuracy": 0.0, "records": copy.deepcopy(s_r)},
        "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(s_r)},
        "Swap_BackboneOnly": {"strict_accuracy": 0.0},
        "Holdout2": {"strict_accuracy": 0.5},
    }
    rep_h2 = _mk_rep(
        "16", t_r, s_r, arms_h2, top_eos=[eos_id], inter={"reasoning_interaction_residual": 1.0},
        patches={"l0": 0.3}, prov_golds={"p0": "42", "h": "42"},
    )
    for kw_h2 in ({"gold_answers": {"h": "9"}}, {"initial_think_depths": {"h": 1}}):
        oh2 = recensus_report_v80(rep_h2, tokenizer=tok, **kw_h2)
        s3h2 = oh2["stage3_causal_localization"]["16"]
        assert s3h2["macro_swap_interaction"]["reasoning_interaction_residual"] == 1.0
        assert s3h2["macro_swap_arms"]["Swap_BackboneOnly"]["strict_accuracy"] == 0.0
        assert s3h2["macro_swap_arms"]["Holdout2"]["strict_accuracy"] is None
    # Cross-budget: Holdout record in matched "16", summary-only Holdout2 in unmatched "123".
    rep_xb = _mk_rep(
        "16", t_r, s_r, {**arms_h2, "Holdout": {"strict_accuracy": 1.0, "records": [_rec("h", g42, True, gold="42")]}},
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 1.0}, patches={"l0": 0.3},
    )
    rep_xb["stage3_causal_localization"]["123"] = {
        "macro_swap_arms": {
            **{k: {"strict_accuracy": 1.0 if k == "T" else 0.0} for k in _CORE},
            "Holdout2": {"strict_accuracy": 0.5},
        },
        "macro_swap_interaction": {"reasoning_interaction_residual": 1.0},
        "surgical_patches": {"l0": 0.4},
    }
    o_xb = recensus_report_v80(rep_xb, tokenizer=tok, gold_answers={"h": "9"})
    s3_xb = o_xb["stage3_causal_localization"]["123"]
    assert s3_xb["macro_swap_interaction"]["reasoning_interaction_residual"] == 1.0
    assert s3_xb["surgical_patches"] == {"l0": 0.4}
    assert s3_xb["macro_swap_arms"]["Holdout2"]["strict_accuracy"] is None


def test_r11_04_06_07_parser_grouped_denom_unicode_think_and_linear_v80() -> None:
    """R11-04, R11-06, R11-07: Malformed grouped/denom/Unicode/empty-frac, thinking-span boundaries, and O(N)."""
    assert _needs_rhs_consume_v80("") is False
    bad_exprs = (
        # R11-04 named witnesses
        "10+ -(3/0)", "10+ -([3/0])", "10+ -[3..5]", "10+ -{3,42}", "10 + -()", "10+ -(3]", "10+ -(3kg)",
        "10 + -3/ (0)",
        # R11-06 named witnesses
        "10 + -３", "10 + -..", "10 + -3 / -$ 5", "10+ -3/ +$ 5", r"10 + -\frac{3}{}",
        # Extended grouped, delimiter, denominator, Unicode, decimal, and incomplete \frac witnesses
        "10 + (3/0)", "10+ (3/0)", "10 + ([3/0])", "10 + [3..5]", "10 + {3,42}", "10 + {3, 42}",
        "10 + ()", "10+ ()", "10 + (3]", "10 + (3kg)", "10+ -(3 + )", "10+ -(3 + - 5)",
        "10+ -(- 3)", "10+ -((- 3))", "10+ -((3 + ) + 5)", "10+ -(3 + () + 5)",
        "10+ -(3 + (4/0))", "10+ -(3 + 5", "10+ -((3 + 5)", "10+ -(-(3/0))", "10+ -(3 + (4])",
        "10+ -(3; 5)", "10+ -(3 + 5\n)",
        "10 + -3/ -(0)", "10 + -3 / -$ (5)", "10 + -3 / $ 5", "10 + -3 / € 5", "10 + -3 / £ 5",
        "10 + -3 / .. 5", "10 + -3 / - 5", "10 + -3 / + 5", "10 + -3 / -- 5", "10 + -3 / - $ 5",
        "10 + -３/ (0)", "10 + -３ / -$ 5", "10 + ３", "10 + -٣", "10 + -३", "10 + -³", "10 + -½",
        "10 + ..", "10 + -...", "10 + -.", "10 + +.", "10 + -.. 5",
        r"10 + \frac{}{3}", r"10 + \frac{ }{ }", r"10 + -\frac{3}{", r"10 + -\frac{3}", r"10 + -\frac{3}{4",
        r"10 + -\frac{3}{0}", r"10 + -\frac{3}{-$ 5}", r"10+ -\frac{3}{}",
        "10 + 3 + -(3/0)", "10 + 3 + (3/0)", "10+ 3 + - (3 + 5)",
        "10 + --(3)", "10 + +-(3)", "10 + -$ (5)", "10+ -$ (5)",
    )
    for expr in bad_exprs:
        assert [v for _, v in _extract_fallback_numbers_v80(expr)] == [], expr
    for trace, g_ans in (("<think>10+ -([3/0])", "10"), ("<think>10 + -3 / -$ 5", "5"), ("<think>10 + -3/ (0)", "0")):
        res_tr = extract_gsm8k_answer_v80(trace, gold_answer=g_ans, hit_max_tokens=True)
        assert res_tr["fallback_pred"] is None and not res_tr["gold_in_trace"]
        assert res_tr["failure_mode"] == "reverify_truncation"

    valid_controls = (
        ("10+ -(3)", ["10", "3"]), ("10 + -(3)", ["10", "3"]), ("10+ -(3 + 5)", ["10", "3", "5"]),
        ("10+ -([3 + 5])", ["10", "3", "5"]), ("10+ ((3 * 5))", ["10", "3", "5"]),
        ("10 + (3 + -5)", ["10", "3", "-5"]), ("10 + (3 + -(5))", ["10", "3", "5"]),
        ("10+ -(-(3))", ["10", "3"]), ("10 + -(3/2)", ["10", "3/2"]),
        (r"10 + -(\frac{3}{4})", ["10", "3/4"]), (r"10 + -\frac{ 3 }{ 4 }", ["10", "-3/4"]),
        ("10+ -(3/0), 42", ["42"]), ("10+ -(3] 42", ["42"]), ("10 + -3/ (0), 42", ["42"]),
        ("10 + -3 / -$ 5, 42", ["42"]), (r"10 + -\frac{3}{}, 42", ["42"]),
        ("10 + -() 42", ["42"]), ("10 -- () 42", ["42"]), ("10 + -3 /\n42", ["42"]),
        ("10 / (2 + 3) = 2", ["2"]), ("10 + x2 = 15", ["10", "15"]), ("Wait -- 42", ["42"]),
        ("10. -- 42", ["10", "42"]), ("10 -- Answer 42", ["10", "42"]), ("10 --\n42", ["10", "42"]),
        ("10 --word 42", ["10", "42"]), ("10 - apples = 5", ["10", "5"]), ("10 + -3", ["10", "-3"]),
        (r"10 + \fraction 5", ["10", "5"]), ("10-- ([3 + 5) 42", ["42"]), ("10-- (3 + 5),42", ["42"]),
    )
    for txt, want in valid_controls:
        assert [v for _, v in _extract_fallback_numbers_v80(txt)] == want, txt

    # O(N) linear scaling on deep nested delimiters & chained signed groups.
    for mk_pat in (
        lambda n: "10+ -(" + "(" * n + "3/0" + ")" * n + ")",
        lambda n: "10 + " * n + "-(3/0)",
    ):
        t0 = time.perf_counter()
        assert _extract_fallback_numbers_v80(mk_pat(4000)) == []
        assert (time.perf_counter() - t0) < 3.0

    # R11-07: Strict thinking-span removal MUST NOT synthesize answers across <think> or </think>.
    for bad_th in (
        "#### 4<think>99</think>2", "#### 4</think>2", "#### 4/<think>99</think>2",
        "#### 4 <think>99</think>/ 2", r"#### \frac{4}<think>99</think>{2}",
        r"#### \frac<think>99</think>{4}{2}", r"\boxed{4<think>99</think>2}",
        "##<think>99</think>## 42", r"\box<think>99</think>ed{42}",
        "#### -<think>99</think>42", "#### $<think>99</think>42",
    ):
        r_th = extract_gsm8k_answer_v80(bad_th, gold_answer="42")
        assert r_th["strict_pred"] is None and not r_th["correct_strict"], bad_th
    for ok_th, d0 in (
        ("<think>99</think>#### 42", 0), ("<think>99</think>\n#### 42", 0),
        ("First <think>99</think> #### 42", 0), ("#### 42<think>99</think>", 0),
        ("#### 42<think>99</think> ", 0), ("#### 42<think>99</think>\t", 0),
        ("#### 42<think>99</think>\n", 0), ("#### 42\n<think>99</think>more", 0),
        ("99</think>#### 42", 1),
    ):
        r_ok = extract_gsm8k_answer_v80(ok_th, gold_answer="42", initial_think_depth=d0)
        assert r_ok["strict_pred"] == "42" and r_ok["correct_strict"], ok_th


def test_r11_05_partial_stage1_and_r11_08_fp64_top2_and_r11_09_mutations_v80() -> None:
    """R11-05 (96 partial Stage 1 cases), R11-08 (4,000 FP64 vectors), and R11-09 (kill M14, M24, M25)."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])
    g42, g9 = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id]

    # 1. R11-05: 96-case partial Stage 1 matrix (0 KeyError + missing-counterpart EOS invalidation).
    p_cnt = 0
    for present_s1, ts_cfg, eos_cfg, ov_cfg, prior_i in itertools.product(
        ("teacher", "student"),
        (("sum", "sum"), ("rec", "sum"), ("sum", "rec"), ("rec", "rec")),
        ("same", "diff", "none_vs_empty"),
        ("none", "exp_eos"),
        (None, {"reasoning_interaction_residual": 0.0}),
    ):
        t_r = [_rec("p0", g42, True, gold="42")] if present_s1 == "teacher" else None
        s_r = [_rec("p0", g42, True, gold="42")] if present_s1 == "student" else None
        r42 = [_rec("p0", g42, True, gold="42")]
        arms = {
            "T": {"strict_accuracy": 1.0, **({"records": copy.deepcopy(r42)} if ts_cfg[0] == "rec" else {})},
            "S": {"strict_accuracy": 1.0, **({"records": copy.deepcopy(r42)} if ts_cfg[1] == "rec" else {})},
            "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": copy.deepcopy(r42)},
            "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": copy.deepcopy(r42)},
        }
        s1_e = [eos_id] if eos_cfg != "none_vs_empty" else None
        s3_e = [eos_id] if eos_cfg == "same" else ([777] if eos_cfg == "diff" else [])
        rep = _mk_rep("16", t_r, s_r, arms, s1_eos=s1_e, s3_eos=s3_e, inter=prior_i, patches={"l0": 0.2})
        out = recensus_report_v80(rep, tokenizer=tok, **({"eos_token_ids": [eos_id]} if ov_cfg == "exp_eos" else {}))
        s3 = out["stage3_causal_localization"]["16"]
        assert s3["macro_swap_interaction"] is None
        if ov_cfg == "none" and eos_cfg in ("diff", "none_vs_empty"):
            for mk_i, mk_n in enumerate(("T", "S")):
                if ts_cfg[mk_i] == "sum":
                    assert s3["macro_swap_arms"][mk_n]["strict_accuracy"] is None
        p_cnt += 1
    assert p_cnt == 96

    # 2. R11-08: FP64 top2_mass_teacher <= 1.0 on exact witness + 4,000 saturated logit vectors + NaN preservation.
    class _IdModel(torch.nn.Module):
        def __init__(self, logits_seq: torch.Tensor) -> None:
            super().__init__()
            v = int(logits_seq.shape[-1])
            self.lm_head = torch.nn.Linear(v, v, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.eye(v, dtype=torch.float64))
            self._logits = logits_seq

    class _IdDec:
        def __init__(self, logits_seq: torch.Tensor) -> None:
            self.model = _IdModel(logits_seq)
            self.lm_head = self.model.lm_head
            self.vocab_size = self.hidden_size = int(logits_seq.shape[-1])

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, seq_ids: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return self.model._logits

    w_vec = torch.tensor([[[0.0, -1.52, -100.0, -101.0]]], dtype=torch.float64)
    sc_w = score_dual_prefix_v80(
        _IdDec(w_vec), _IdDec(w_vec), torch.tensor([[0, 0]], dtype=torch.int64), vocab_chunk_size=2
    )
    t2_w = float(sc_w["top2_mass_teacher"][0, 0].item())
    assert 0.0 <= t2_w <= 1.0
    _validate_score_elements_v80("top2_mass_teacher", [t2_w], "p.teacher_prefix.top2_mass_teacher")

    gen = torch.Generator().manual_seed(2026)
    batch_l = torch.cat(
        [
            torch.zeros((4000, 1), dtype=torch.float64),
            -torch.rand((4000, 1), generator=gen, dtype=torch.float64) * 5.0,
            -50.0 - torch.rand((4000, 2), generator=gen, dtype=torch.float64) * 100.0,
        ],
        dim=-1,
    ).unsqueeze(0)
    sc_4k = score_dual_prefix_v80(
        _IdDec(batch_l), _IdDec(batch_l), torch.zeros((1, 4001), dtype=torch.int64), vocab_chunk_size=2
    )
    t2_4k = sc_4k["top2_mass_teacher"][0].tolist()
    assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in t2_4k)
    _validate_score_elements_v80("top2_mass_teacher", t2_4k, "sweep.top2_mass_teacher")
    nan_vec = torch.tensor([[[float("nan"), float("nan"), float("nan"), float("nan")]]], dtype=torch.float64)
    sc_nan = score_dual_prefix_v80(
        _IdDec(nan_vec), _IdDec(nan_vec), torch.tensor([[0, 0]], dtype=torch.int64), vocab_chunk_size=2
    )
    assert math.isnan(float(sc_nan["top2_mass_teacher"][0, 0].item()))

    # 3. R11-09: Permanent mutation killers for M14, M24, and M25!
    #    M14 (recensus_sync.py): Unknown None Stage 1 EOS vs known empty [] Stage 3 EOS on summary-only T/S!
    rep_m14 = _mk_rep(
        "16",
        [_rec("p0", g42, True, gold="42")],
        [_rec("p0", g42, True, gold="42")],
        {
            "T": {"strict_accuracy": 1.0},
            "S": {"strict_accuracy": 1.0},
            "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
            "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
        },
        s1_eos=None,
        s3_eos=[],
        inter={"reasoning_interaction_residual": 0.0},
        patches={"l0": 0.5},
    )
    s3_m14 = recensus_report_v80(rep_m14, tokenizer=tok)["stage3_causal_localization"]["16"]
    assert s3_m14["macro_swap_interaction"] is None and s3_m14["surgical_patches"] is None
    assert s3_m14["macro_swap_arms"]["T"]["strict_accuracy"] is None
    assert s3_m14["macro_swap_arms"]["S"]["strict_accuracy"] is None

    #    M24 (recensus_sync.py): Holdout arm sharing PID "p0" with different gold ("42" vs "9") keeps accuracy 1.0!
    for bk_m24 in ("123", "16"):
        arms_m24 = {
            **{k: {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]} for k in _CORE},
            "Holdout": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
        }
        rep_m24 = _mk_rep(
            bk_m24, [_rec("p0", g9, True, gold="9")], [_rec("p0", g9, True, gold="9")], arms_m24,
            top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0},
        )
        s3_m24 = recensus_report_v80(rep_m24, tokenizer=tok)["stage3_causal_localization"][bk_m24]
        assert s3_m24["macro_swap_arms"]["Holdout"]["strict_accuracy"] == 1.0
        assert s3_m24["macro_swap_arms"]["Holdout"]["records"][0]["gold_answer"] == "42"

    #    M25 (numeric_scanner.py): Propagated malformed jump rejects "10+ 3 + - (3 + 5)" without leaking 3 or 5!
    for g_m25 in ("10", "3", "5"):
        res_m25 = extract_gsm8k_answer_v80("<think>10+ 3 + - (3 + 5)", gold_answer=g_m25, hit_max_tokens=True)
        assert res_m25["fallback_pred"] is None and not res_m25["gold_in_trace"]
        assert res_m25["failure_mode"] == "reverify_truncation"


def test_r12_01_02_03_04_05_gold_integrity_and_holdout_v80() -> None:
    """R12-01..R12-05: Asymmetric missing gold, duplicate provenance (G6), invalid golds, partial reparse, no leak."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])
    g42, g9 = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id]

    # 1. R12-01: Exact Astra minimal witness + full 602-config matched & 50-config unmatched conflict matrix + FFN.
    for prior_i in (None, {"reasoning_interaction_residual": 0.0}):
        arms_w = {
            "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 1.0},
            "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]},
            "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]},
        }
        rep_w = _mk_rep(
            "16", [_rec("p0", g42, True, gold=None)], [_rec("p0", g9, True, gold="9")], arms_w,
            top_eos=[eos_id], inter=prior_i, prov_golds={"p0": "42"},
        )
        p1 = recensus_report_v80(rep_w, tokenizer=tok)
        p2 = recensus_report_v80(p1, tokenizer=tok)
        for out in (p1, p2):
            assert out["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
            assert "gold_answer" not in out["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"][0]
        r_42 = recensus_report_v80(rep_w, tokenizer=tok, gold_answers={"p0": "42"})
        r_9 = recensus_report_v80(rep_w, tokenizer=tok, gold_answers={"p0": "9"})
        assert r_42["stage3_causal_localization"]["16"]["macro_swap_interaction"][
            "reasoning_interaction_residual"
        ] == 1.0
        assert r_9["stage3_causal_localization"]["16"]["macro_swap_interaction"][
            "reasoning_interaction_residual"
        ] == -1.0

        # Optional Swap_FFNOnly missing gold against saved "9" + provenance "42" fails closed on Pass 1 & Pass 2.
        arms_ffn = {
            **{k: {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]} for k in _CORE},
            "Swap_FFNOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
        }
        rep_ffn = _mk_rep(
            "16", [_rec("p0", g9, True, gold="9")], [_rec("p0", g9, True, gold="9")], arms_ffn,
            top_eos=[eos_id], inter=prior_i, prov_golds={"p0": "42"},
        )
        f1 = recensus_report_v80(rep_ffn, tokenizer=tok)
        assert f1["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        f2 = recensus_report_v80(f1, tokenizer=tok)
        assert f2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    # Enumerate full 1,012 matched configs + 50 unmatched configs containing both missing gold and "9" (prov="42").
    m_cnt = 0
    for s1_t, s1_s, s3_t, s3_s, s3_v, s3_b in itertools.product(
        (None, "9", "42"), (None, "9", "42"), ("sum", None, "9", "42"), ("sum", None, "9", "42"),
        (None, "9", "42"), (None, "9", "42"),
    ):
        vals = [x for x in (s1_t, s1_s, s3_t, s3_s, s3_v, s3_b) if x != "sum"]
        if None not in vals or "9" not in vals:
            continue
        m_cnt += 1
        t_rec = [_rec("p0", g42 if s1_t != "9" else g9, True, gold=s1_t)]
        s_rec = [_rec("p0", g42 if s1_s != "9" else g9, True, gold=s1_s)]
        arms_m: dict[str, Any] = {
            "T": {"strict_accuracy": 1.0} if s3_t == "sum" else {
                "strict_accuracy": 1.0, "records": [_rec("p0", g42 if s3_t != "9" else g9, True, gold=s3_t)]
            },
            "S": {"strict_accuracy": 1.0} if s3_s == "sum" else {
                "strict_accuracy": 1.0, "records": [_rec("p0", g42 if s3_s != "9" else g9, True, gold=s3_s)]
            },
            "Swap_VocabOnly": {
                "strict_accuracy": 1.0, "records": [_rec("p0", g42 if s3_v != "9" else g9, True, gold=s3_v)]
            },
            "Swap_BackboneOnly": {
                "strict_accuracy": 1.0, "records": [_rec("p0", g42 if s3_b != "9" else g9, True, gold=s3_b)]
            },
        }
        rep_m = _mk_rep(
            "16", t_rec, s_rec, arms_m, top_eos=[eos_id],
            inter={"reasoning_interaction_residual": 0.0}, prov_golds={"p0": "42"},
        )
        m1 = recensus_report_v80(rep_m, tokenizer=tok)
        assert m1["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        m2 = recensus_report_v80(m1, tokenizer=tok)
        assert m2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
    assert m_cnt == 1012

    u_cnt = 0
    for u_t, u_s, u_v, u_b in itertools.product((None, "9", "42"), repeat=4):
        if None not in (u_t, u_s, u_v, u_b) or "9" not in (u_t, u_s, u_v, u_b):
            continue
        u_cnt += 1
        arms_u = {
            k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42 if gv != "9" else g9, True, gold=gv)]}
            for k, gv in zip(_CORE, (u_t, u_s, u_v, u_b), strict=True)
        }
        rep_u = _mk_rep(
            "123", [_rec("p0", g42, True, gold="42")], [_rec("p0", g42, True, gold="42")], arms_u,
            top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, prov_golds={"p0": "42"},
        )
        u1 = recensus_report_v80(rep_u, tokenizer=tok)
        assert u1["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
        u2 = recensus_report_v80(u1, tokenizer=tok)
        assert u2["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    assert u_cnt == 50

    # 2. R12-02: Duplicate contradictory provenance is order-independent -> None on matched & unmatched (kills G6!).
    for bk_p in ("16", "123"):
        for prov_rows in (
            [{"id": "p0", "gold": "42"}, {"id": "p0", "gold": "9"}],
            [{"id": "p0", "gold": "9"}, {"id": "p0", "gold": "42"}],
        ):
            arms_p = {
                "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
                "S": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold=None)]},
                "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold=None)]},
                "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold=None)]},
            }
            rep_p = _mk_rep(
                bk_p, [_rec("p0", g42, True, gold=None)], [_rec("p0", g9, True, gold=None)], arms_p,
                top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0},
            )
            rep_p["run_provenance"] = {"dataset_splits": {"gsm8k_eval_content": prov_rows}}
            o1 = recensus_report_v80(rep_p, tokenizer=tok)
            assert o1["stage3_causal_localization"][bk_p]["macro_swap_interaction"] is None
            assert recensus_report_v80(o1, tokenizer=tok)["stage3_causal_localization"][bk_p][
                "macro_swap_interaction"
            ] is None
        # Identical duplicate provenance deduplicates cleanly and certifies +1.0!
        arms_dup = {
            "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
            "S": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
            "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
            "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
        }
        rep_dup = _mk_rep(
            bk_p, [_rec("p0", g42, True, gold=None)], [_rec("p0", g9, False, gold=None)], arms_dup,
            top_eos=[eos_id], inter={"reasoning_interaction_residual": 1.0},
        )
        rep_dup["run_provenance"] = {
            "dataset_splits": {"gsm8k_eval_content": [{"id": "p0", "gold": "42"}, {"id": "p0", "gold": "42"}]}
        }
        o_dup = recensus_report_v80(rep_dup, tokenizer=tok)
        assert o_dup["stage3_causal_localization"][bk_p]["macro_swap_interaction"][
            "reasoning_interaction_residual"
        ] == 1.0

    # 3. R12-03: Empty & invalid explicit gold overrides rejected with ValueError; saved invalid golds fail closed!
    for bad_g in ("", "  ", "non-numeric", "3/0"):
        arm_obj = {"records": [_rec("p0", g42, True, gold="42")]}
        with pytest.raises(ValueError, match="valid numeric answer"):
            recensus_arm_records_v80(arm_obj, arm_name="T", tokenizer=tok, gold_answers={"p0": bad_g})
        for bk_b in ("16", "123"):
            arms_b = {k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]} for k in _CORE}
            rep_b = _mk_rep(
                bk_b, [_rec("p0", g42, True, gold="42")], [_rec("p0", g42, True, gold="9")], arms_b,
                top_eos=[eos_id], inter=None,
            )
            with pytest.raises(ValueError, match="valid numeric answer"):
                recensus_report_v80(rep_b, tokenizer=tok, gold_answers={"p0": bad_g})
            with pytest.raises(ValueError, match="valid numeric answer"):
                recensus_report_v80(rep_b, tokenizer=None, gold_answers={"other_pid": bad_g})
            # Saved invalid record gold does NOT count as a valid reparse and fails closed to None!
            arms_sv = {k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=bad_g)]} for k in _CORE}
            rep_sv = _mk_rep(
                bk_b, [_rec("p0", g42, True, gold=bad_g)], [_rec("p0", g42, True, gold=bad_g)], arms_sv,
                top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0},
            )
            sv1 = recensus_report_v80(rep_sv, tokenizer=tok)
            assert sv1["stage3_causal_localization"][bk_b]["macro_swap_arms"]["T"]["recensus_diff"][
                "used_gold_reparse_count"
            ] == 0
            assert sv1["stage3_causal_localization"][bk_b]["macro_swap_interaction"] is None
            assert recensus_report_v80(sv1, tokenizer=tok)["stage3_causal_localization"][bk_b][
                "macro_swap_interaction"
            ] is None

    # 4. R12-04: Incomplete 1/2 reparsing fails closed across ALL 5 Astra scenarios on matched & unmatched (Pass 1 & 2).
    w_x = tok.encode_words(["extra"])[0]
    g42_trunc = [w_hs, w_42, eos_id, w_x]
    for bk_4 in ("16", "123"):
        for scen in ("unchanged", "eos_chg", "eos_trunc", "ok_flip", "exp_gold"):
            r_t = [
                _rec("p0", g42_trunc if scen == "eos_trunc" else g42, scen != "ok_flip", gold="42"),
                _rec("p1", [w_hs, w_42], True, gold=None),
            ]
            r_s = [
                _rec("p0", g42_trunc if scen == "eos_trunc" else g9, False, gold="42"),
                _rec("p1", [w_hs, w_9], False, gold=None),
            ]
            arms_4 = {
                "T": {"strict_accuracy": 1.0, "records": copy.deepcopy(r_t)},
                "S": {"strict_accuracy": 0.0, "records": copy.deepcopy(r_s)},
                "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(r_s)},
                "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": copy.deepcopy(r_s)},
            }
            rep_4 = _mk_rep(
                bk_4, r_t, r_s, arms_4,
                top_eos=[eos_id] if scen != "eos_chg" else [777],
                inter={"reasoning_interaction_residual": 1.0},
            )
            kw_4: dict[str, Any] = {"tokenizer": tok}
            if scen == "eos_chg":
                kw_4["eos_token_ids"] = [eos_id]
            elif scen == "exp_gold":
                kw_4["gold_answers"] = {"p0": "9"}
            o4_1 = recensus_report_v80(rep_4, **kw_4)
            assert o4_1["stage3_causal_localization"][bk_4]["macro_swap_arms"]["T"]["recensus_diff"][
                "used_gold_reparse_count"
            ] == 1
            assert o4_1["stage3_causal_localization"][bk_4]["macro_swap_interaction"] is None
            o4_2 = recensus_report_v80(o4_1, tokenizer=tok)
            assert o4_2["stage3_causal_localization"][bk_4]["macro_swap_interaction"] is None

    # 5. R12-05: Holdout-only explicit gold NEVER leaks into Stage 1 problem_gold_answers (matched & unmatched).
    for bk_5 in ("16", "123"):
        arms_5 = {
            **{k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]} for k in _CORE},
            "Holdout": {"strict_accuracy": 0.0, "records": [_rec("h", g9, False, gold="42")]},
        }
        rep_5 = _mk_rep(
            bk_5, [_rec("p0", g42, True, gold="42")], [_rec("p0", g42, True, gold="42")], arms_5,
            top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, pg={"p0": "42"},
        )
        o5_1 = recensus_report_v80(rep_5, tokenizer=tok, gold_answers={"h": "9"})
        o5_2 = recensus_report_v80(o5_1, tokenizer=tok)
        for o5 in (o5_1, o5_2):
            assert o5["stage1_dual_prefix_and_fcd"]["16"]["problem_gold_answers"] == {"p0": "42"}
            assert o5["stage3_causal_localization"][bk_5]["macro_swap_arms"]["Holdout"]["strict_accuracy"] == 1.0
            assert o5["stage3_causal_localization"][bk_5]["macro_swap_interaction"][
                "reasoning_interaction_residual"
            ] == 0.0


def test_r12_06_07_08_09_10_scanner_think_and_nonfinite_v80() -> None:
    """R12-06..R12-10: Group arithmetic, nested fracs/Unicode seps, 128 multiline think cases, isolated non-finite."""
    # 1. R12-06: All 7 named incomplete-arithmetic / unbalanced-delimiter witnesses + extended cases -> [].
    r12_06_bad = (
        "10+ -(3 * )", "10+ -(3 ^)", "10+ -(3 ÷)", "10+ -(3 * * 5)", "10+ -(3 × × 5)",
        "10+ -(3))", "10+ -((3] + 5)", "10+ -(* 5)", "10+ -(3 + * 5)", "10+ -(3 * + 5)",
        "10+ -(3 + )", "10+ -(3 + + 5)", "10+ -((3) * )", "10+ -((3) + 5])", "10+ -(3)))",
        "10+ -(3 5)", "10+ -((3) 5)",
    )
    for txt in r12_06_bad:
        assert _extract_fallback_numbers_v80(txt) == [], txt
        r_tr = extract_gsm8k_answer_v80(f"<think>{txt}", gold_answer="3", hit_max_tokens=True)
        assert r_tr["fallback_pred"] is None and not r_tr["gold_in_trace"]
        assert r_tr["failure_mode"] == "reverify_truncation"

    # R12-06 valid controls & recovery + O(N) deep mismatched delimiter scaling.
    for txt, want in (
        ("(10 + -(3))", ["10", "3"]), ("10+ -((3))", ["10", "3"]), ("10+ -(3 * 5)", ["10", "3", "5"]),
        ("10+ -(3 * (5 + 2))", ["10", "3", "5", "2"]), ("10+ -(3)), 42", ["42"]),
        ("10+ -((3] + 5), 42", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(txt)] == want, txt
    t0 = time.perf_counter()
    assert _extract_fallback_numbers_v80("10+ -(" + "(" * 4000 + "]" * 4000 + ")") == []
    assert (time.perf_counter() - t0) < 3.0

    # 2. R12-07: All 9 named nested-frac / malformed-denom / Unicode-separator witnesses + extended cases -> [].
    r12_07_bad = (
        r"10 + -\frac{}{{3}}", r"10 + -\frac{{}}{4}", r"10 + -\frac{3}{4 5}", r"10 + -\frac{3 5}{2}",
        r"10 + -\dfrac{}{ {5}}", r"10 + -\tfrac{\frac{}{{3}}}{2}", "10 + -3 / -% 5",
        "10 + -3\uff0c42", "10 + -3\u066b42", r"10 + -\frac{1}{\frac{2}{3}}", r"10 + -\frac{{3}}{4}",
        r"10 + -\frac{3}{4", r"10 + -\frac{3}{4/5}", r"10 + -\frac{3}{4}cm", "10 + -3 / % 5",
        "10 + -3 / -% (5)", "10 + -3\uff0e42", "10 + -3\u066c42", "10 + -3\u300142", "10 + -3\u300242",
        "10 + -3\u202442", "10 + -% 5", "10 + % 5",
    )
    for txt in r12_07_bad:
        assert _extract_fallback_numbers_v80(txt) == [], txt
    for txt, want in (
        (r"10 + -\frac{ 3 }{ 4 }", ["10", "-3/4"]), (r"10 + -\frac{3}{4}%", ["10", "-3/4"]),
        (r"10 + -\frac{3}{4}, 42", ["10", "-3/4", "42"]), ("10 + -3 / -5%", ["10", "3/5"]),
        (r"10 + -\frac{}{{3}}, 42", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(txt)] == want, txt

    # 3. R12-08 & R12-10: Full 128-config multiline thinking-span matrix (128/128 None) + valid controls (kills T2!).
    m_th_cnt = 0
    for fam, nl, th, place in itertools.product(
        ("hash", "boxed_num", "boxed_div", "boxed_frac"),
        ("\n", "\r\n", "\r", "\n\n"),
        ("<think>99</think>", "<think>a<think>b</think>c</think>", "</think>", "<THINK>99</THINK>"),
        ("before_nl", "after_nl"),
    ):
        sep = f"{th}{nl}" if place == "before_nl" else f"{nl}{th}"
        if fam == "hash":
            cand = f"####{sep}42"
        elif fam == "boxed_num":
            cand = f"\\boxed{{{sep}42}}"
        elif fam == "boxed_div":
            cand = f"\\boxed{{4/{sep}2}}"
        else:
            cand = f"\\boxed{{\\frac{{4}}{sep}{{2}}}}"
        r_m = extract_gsm8k_answer_v80(cand, gold_answer="42")
        assert r_m["strict_pred"] is None and not r_m["correct_strict"], cand
        m_th_cnt += 1
    assert m_th_cnt == 128
    for ok_t2 in (
        "#### 42<think>99</think> ", "#### 42<think>99</think>\t", "#### 42<think>99</think>\n",
        "#### 42<think>99</think>\r\n", "#### 42\n<think>99</think>\nmore", r"\boxed{42}<think>99</think>" + "\nmore",
    ):
        r_ok2 = extract_gsm8k_answer_v80(ok_t2, gold_answer="42")
        assert r_ok2["strict_pred"] == "42" and r_ok2["correct_strict"], ok_t2

    # 4. R12-09: Isolated non-finite teacher logits (NaN, +inf, -inf) via zero hidden + affine bias across chunk sizes.
    class _BiasModel(torch.nn.Module):
        def __init__(self, bias_vec: torch.Tensor) -> None:
            super().__init__()
            v = int(bias_vec.numel())
            self.lm_head = torch.nn.Linear(v, v, bias=True, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.bias.copy_(bias_vec)

    class _BiasDec:
        def __init__(self, bias_vec: torch.Tensor, hidden: torch.Tensor) -> None:
            self.model = _BiasModel(bias_vec)
            self.lm_head = self.model.lm_head
            self.vocab_size = self.hidden_size = int(bias_vec.numel())
            self._h = hidden

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, seq_ids: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return self._h

    fin_b = torch.tensor([0.0, -1.0, -2.0, -3.0], dtype=torch.float64)
    z_h = torch.zeros((1, 1, 4), dtype=torch.float64)
    for bad_bias in (
        torch.tensor([0.0, -1.0, float("nan"), -3.0], dtype=torch.float64),
        torch.tensor([0.0, -1.0, float("inf"), -3.0], dtype=torch.float64),
        torch.tensor([0.0, -1.0, float("-inf"), -3.0], dtype=torch.float64),
    ):
        for c_sz in (1, 2, 3, 4):
            sc_nf = score_dual_prefix_v80(
                _BiasDec(bad_bias, z_h), _BiasDec(fin_b, z_h), torch.zeros((1, 2), dtype=torch.int64),
                vocab_chunk_size=c_sz,
            )
            assert math.isnan(float(sc_nf["top2_mass_teacher"][0, 0].item())), (bad_bias, c_sz)
    # Mixed batch: row 0 finite, row 1 has isolated NaN -> row 0 exact finite in [0, 1], row 1 NaN!
    mix_h = torch.tensor([[[0.0, -1.0, -2.0, -3.0], [0.0, -1.0, float("nan"), -3.0]]], dtype=torch.float64)

    class _DiagModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.eye(4, dtype=torch.float64))

    class _DiagDec:
        def __init__(self, h_seq: torch.Tensor) -> None:
            self.model = _DiagModel()
            self.lm_head = self.model.lm_head
            self.vocab_size = self.hidden_size = 4
            self._h = h_seq

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, seq_ids: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return self._h

    sc_mix = score_dual_prefix_v80(
        _DiagDec(mix_h), _DiagDec(torch.zeros((1, 2, 4), dtype=torch.float64)),
        torch.zeros((1, 3), dtype=torch.int64), vocab_chunk_size=2,
    )
    t2_r0, t2_r1 = float(sc_mix["top2_mass_teacher"][0, 0].item()), float(sc_mix["top2_mass_teacher"][0, 1].item())
    assert math.isfinite(t2_r0) and 0.0 <= t2_r0 <= 1.0 and math.isnan(t2_r1)


def test_r13_01_through_07_closures_and_mutation_killers_v80() -> None:
    """R13-01..R13-07: Invalid metadata, cross-stage non-population, scanner, dup PIDs, extreme KL, budgets, mut."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])
    g42, g9 = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id]

    # 1. R13-01: Invalid sole provenance / problem_gold_answers metadata ("3/0", "", "bad") NEVER certifies residual!
    for bad_meta in ("3/0", "", "non-numeric"):
        for bk in ("16", "123"):
            arms_inv = {
                "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
                "S": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
                "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
                "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
            }
            rep_prov = _mk_rep(
                bk, [_rec("p0", g42, True, gold=None)], [_rec("p0", g9, False, gold=None)], arms_inv,
                top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, prov_golds={"p0": bad_meta},
            )
            o1 = recensus_report_v80(rep_prov, tokenizer=tok)
            o2 = recensus_report_v80(o1, tokenizer=tok)
            for ox in (o1, o2):
                assert ox["stage3_causal_localization"][bk]["macro_swap_interaction"] is None
                assert ox["stage3_causal_localization"][bk]["macro_swap_arms"]["T"]["recensus_diff"][
                    "used_gold_reparse_count"
                ] == 0
            # Explicit valid override cleanly resolves to +1.0!
            o_res = recensus_report_v80(rep_prov, tokenizer=tok, gold_answers={"p0": "42"})
            assert o_res["stage3_causal_localization"][bk]["macro_swap_interaction"][
                "reasoning_interaction_residual"
            ] == 1.0

        # Invalid Stage 1 problem_gold_answers (matched) also fails closed on Pass 1 & Pass 2!
        arms_pg = {
            "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 0.0},
            "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
            "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
        }
        rep_pg = _mk_rep(
            "16", [_rec("p0", g42, True, gold=None)], [_rec("p0", g9, False, gold=None)], arms_pg,
            top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, pg={"p0": bad_meta},
        )
        p_pg1 = recensus_report_v80(rep_pg, tokenizer=tok)
        p_pg2 = recensus_report_v80(p_pg1, tokenizer=tok)
        assert p_pg1["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        assert p_pg2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        p_pg_ok = recensus_report_v80(rep_pg, tokenizer=tok, gold_answers={"p0": "42"})
        assert p_pg_ok["stage3_causal_localization"]["16"]["macro_swap_interaction"][
            "reasoning_interaction_residual"
        ] == 1.0
        assert p_pg_ok["stage1_dual_prefix_and_fcd"]["16"]["problem_gold_answers"] == {"p0": "42"}

    # R12-01 cross-stage qualification: locally consistent Stage 1 MUST NOT populate absent gold on Stage 3 conflict!
    arms_cs = {
        "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 1.0},
        "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]},
        "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]},
    }
    rep_cs = _mk_rep(
        "16", [_rec("p0", g42, True, gold=None)], [_rec("p0", g42, True, gold="42")], arms_cs,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0},
    )
    cs1 = recensus_report_v80(rep_cs, tokenizer=tok)
    cs2 = recensus_report_v80(cs1, tokenizer=tok)
    for cs in (cs1, cs2):
        assert cs["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        assert "gold_answer" not in cs["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"][0]
        assert cs["stage1_dual_prefix_and_fcd"]["16"]["student"]["records"][0]["gold_answer"] == "42"

    # 2. R13-02 & R13-03: Unbalanced closer recovery, comma after op, unmatched trailing } & third { group after \frac.
    for bad_s in (
        "10+ -(3] + 5)", "10+ -((3] + 5) + 6)", "10+ -(3] + (4) + 5)",
        "10+ -(3 * ,(5))", "10+ -(3 * ,5)", "10+ -(,3)", "10+ -(3, 5)", "10+ -(3 * , 5)",
        r"10 + -\frac{3}{4}}", r"10 + -\frac{3}{4}}}", r"10 + -\frac{3}{4}{5",
        r"10 + -\frac{3}{4}{5}", r"10 + -\frac{3}{4}{5}{6", r"10 + -\frac{}{}{5", r"10 + -{\frac{3}{4}}}",
    ):
        assert _extract_fallback_numbers_v80(bad_s) == [], bad_s
        r_tr = extract_gsm8k_answer_v80(f"<think>{bad_s}", gold_answer="5", hit_max_tokens=True)
        assert r_tr["fallback_pred"] is None and not r_tr["gold_in_trace"]
        assert r_tr["failure_mode"] == "reverify_truncation"
    assert normalize_numeric_answer_v80(r"\frac{3}{4}}") is None
    assert normalize_numeric_answer_v80(r"\frac{3}{4}{5") is None
    for ok_s, want in (
        ("10+ -(3] + 5), 42", ["42"]), ("10+ -((3] + 5) + 6), 42", ["42"]),
        ("10-- (3 + 5] 42", ["42"]), ("10-- (3 + 5] 42 (6)", ["42", "6"]),
        ("10+ -(1,000 + 5)", ["10", "1000", "5"]), ("10+ -(3 * (5))", ["10", "3", "5"]),
        (r"10 + -{\frac{3}{4}}", ["10", "3/4"]), (r"\boxed{\frac{3}{4}}", ["3/4"]),
        (r"10 + -\frac{3}{4}}, 42", ["42"]), (r"10 + -\frac{3}{4}{5}, 42", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_s)] == want, ok_s
    t0 = time.perf_counter()
    assert _extract_fallback_numbers_v80("10+ -(" + "]" * 4000 + ")") == []
    assert (time.perf_counter() - t0) < 3.0

    # 3. R13-04: Duplicate problem_id entries raise ValueError upfront in Stage 1 & full pipeline!
    dup_probs = [
        {"problem_id": "dup_0", "prompt_ids": [1, 2], "gold_answer": "42"},
        {"problem_id": "dup_0", "prompt_ids": [1, 3], "gold_answer": "9"},
    ]
    with pytest.raises(ValueError, match="Duplicate problem_id"):
        evaluate_arm_traces_v80([g42, g9], dup_probs, tok, budget=8, eos_token_id=eos_id)
    with pytest.raises(ValueError, match="Duplicate problem_id"):
        collect_stage1_for_budget_v80(
            None, None, dup_probs, tok, budget=8,  # type: ignore[arg-type]
            cfg=ReasoningObservatoryConfigV80(max_new_tokens_short=4, max_new_tokens_long=4),
            device=torch.device("cpu"), dtype=torch.float32, eos_id=eos_id,
        )
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, dtype=torch.float32, device=torch.device("cpu"), seed=7
    )
    with pytest.raises(ValueError, match="Duplicate problem_id"):
        run_observatory_pipeline_v80(
            t_mod, s_mod, dup_probs, [[1, 2, 3, 4]], tok,
            ReasoningObservatoryConfigV80(
                max_new_tokens_short=4, max_new_tokens_long=4, batch_size=2, max_seq_len=32,
                vocab_chunk_size=16, grassmann_ks=(2,), use_cuda_graph=False,
            ),
            device=torch.device("cpu"), dtype=torch.float32, synthetic_verification_only=True,
        )

    # 4. R13-05: Extreme finite FP64 logits [1e308, -1e308, 0, -1] yield exact 0.0 KL/entropy (zero NaN)!
    class _ExtModel(torch.nn.Module):
        def __init__(self, bias_vec: torch.Tensor) -> None:
            super().__init__()
            v = int(bias_vec.numel())
            self.lm_head = torch.nn.Linear(v, v, bias=True, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.bias.copy_(bias_vec)

    class _ExtDec:
        def __init__(self, bias_vec: torch.Tensor) -> None:
            self.model = _ExtModel(bias_vec)
            self.lm_head = self.model.lm_head
            self.vocab_size = self.hidden_size = int(bias_vec.numel())

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, seq_ids: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return torch.zeros((1, 1, self.vocab_size), dtype=torch.float64)

    ext_b = torch.tensor([1e308, -1e308, 0.0, -1.0], dtype=torch.float64)
    unif_b = torch.zeros((4,), dtype=torch.float64)
    nan_b = torch.tensor([0.0, -1.0, float("nan"), -3.0], dtype=torch.float64)
    for c_sz in (1, 2, 3, 4):
        sc_eq = score_dual_prefix_v80(
            _ExtDec(ext_b), _ExtDec(ext_b), torch.zeros((1, 2), dtype=torch.int64), vocab_chunk_size=c_sz
        )
        assert float(sc_eq["kl_forward"][0, 0].item()) == 0.0
        assert float(sc_eq["kl_reverse"][0, 0].item()) == 0.0
        assert float(sc_eq["entropy_teacher"][0, 0].item()) == 0.0
        assert float(sc_eq["top2_mass_teacher"][0, 0].item()) == 1.0
        sc_div = score_dual_prefix_v80(
            _ExtDec(ext_b), _ExtDec(unif_b), torch.zeros((1, 2), dtype=torch.int64), vocab_chunk_size=c_sz
        )
        assert abs(float(sc_div["kl_forward"][0, 0].item()) - math.log(4.0)) < 1e-14
        assert float(sc_div["entropy_teacher"][0, 0].item()) == 0.0
        sc_snf = score_dual_prefix_v80(
            _ExtDec(unif_b), _ExtDec(nan_b), torch.zeros((1, 2), dtype=torch.int64), vocab_chunk_size=c_sz
        )
        assert math.isnan(float(sc_snf["kl_forward"][0, 0].item()))
        assert math.isnan(float(sc_snf["kl_reverse"][0, 0].item()))
        assert math.isfinite(float(sc_snf["entropy_teacher"][0, 0].item()))
        assert math.isfinite(float(sc_snf["top2_mass_teacher"][0, 0].item()))

    # 5. R13-06: CLI multi-budget config construction preserves ALL supplied budgets (e.g., [32, 64, 128])!
    cfg_3 = build_live_observatory_config_v80([128, 32, 64, 64], batch_size=2, max_seq_len=64, vocab_chunk_size=16)
    assert cfg_3.budgets == (32, 64, 128)
    assert cfg_3.to_dict()["explicit_budgets"] == [32, 64, 128]
    cfg_2 = build_live_observatory_config_v80([32, 128], batch_size=2, max_seq_len=64, vocab_chunk_size=16)
    assert cfg_2.explicit_budgets is None and cfg_2.budgets == (32, 128)
    assert "explicit_budgets" not in cfg_2.to_dict()
    for bad_bs in ([], [0, 32], [-1, 64], [True, 32]):
        with pytest.raises(ValueError, match="budgets"):
            build_live_observatory_config_v80(bad_bs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="explicit_budgets"):
        ReasoningObservatoryConfigV80(explicit_budgets=()).validate()
    rep_3b = run_observatory_pipeline_v80(
        t_mod, s_mod,
        [{"problem_id": "b3_0", "prompt_ids": tok.encode("2 + 2 = ?"), "gold_answer": "4"}],
        [tok.encode("wikitext calibration prose tokens here")], tok,
        ReasoningObservatoryConfigV80(
            max_new_tokens_short=4, max_new_tokens_long=8, explicit_budgets=(4, 6, 8),
            batch_size=1, max_seq_len=32, vocab_chunk_size=16, grassmann_ks=(2,), use_cuda_graph=False,
        ),
        device=torch.device("cpu"), dtype=torch.float32, provenance_kwargs={"probe_packages": False},
        synthetic_verification_only=True,
    )
    assert set(rep_3b["stage1_dual_prefix_and_fcd"].keys()) == {"4", "6", "8"}

    # 6. R13-07: Holdout-only explicit override with INITIALLY ABSENT Stage 1 gold map MUST NOT create it!
    for bk_7 in ("16", "123"):
        arms_7 = {
            **{k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]} for k in _CORE},
            "Holdout": {"strict_accuracy": 0.0, "records": [_rec("h", g9, False, gold="42")]},
        }
        rep_7 = _mk_rep(
            bk_7, [_rec("p0", g42, True, gold="42")], [_rec("p0", g42, True, gold="42")], arms_7,
            top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, pg=None,
        )
        o7_1 = recensus_report_v80(rep_7, tokenizer=tok, gold_answers={"h": "9"})
        o7_2 = recensus_report_v80(o7_1, tokenizer=tok)
        for o7 in (o7_1, o7_2):
            assert "problem_gold_answers" not in o7["stage1_dual_prefix_and_fcd"]["16"]
            assert o7["stage3_causal_localization"][bk_7]["macro_swap_arms"]["Holdout"]["strict_accuracy"] == 1.0
            assert o7["stage3_causal_localization"][bk_7]["macro_swap_interaction"][
                "reasoning_interaction_residual"
            ] == 0.0


def test_r14_01_through_06_closures_and_8_mutation_killers_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """R14-01..R14-06: Unmatched invalid S1 gold, mixed delims/wrapped fracs, dyadic weights, own roles, revKL, 8mut."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9, w_ap = tok.encode_words(["####", "42", "9", "apples"])
    g42, g9 = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id]

    # 1. R14-01: Unmatched Stage 3 ("123") with absent record golds & invalid Stage 1 problem_gold_answers -> None!
    for bad_g in ("3/0", "", "non-numeric"):
        for use_tok in (tok, None):
            arms_u = {
                "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
                "S": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
                "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
                "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold=None)]},
            }
            rep_u = _mk_rep(
                "123", [_rec("p0", g42, True, gold=None)], [_rec("p0", g9, False, gold=None)], arms_u,
                top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, pg={"p0": bad_g},
            )
            u1 = recensus_report_v80(rep_u, tokenizer=use_tok)
            u2 = recensus_report_v80(u1, tokenizer=use_tok)
            for ux in (u1, u2):
                assert ux["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
                assert ux["stage3_causal_localization"]["123"]["macro_swap_arms"]["T"]["recensus_diff"][
                    "used_gold_reparse_count"
                ] == 0
        # Explicit valid override cleanly resolves to +1.0!
        u_ok = recensus_report_v80(rep_u, tokenizer=tok, gold_answers={"p0": "42"})
        assert u_ok["stage3_causal_localization"]["123"]["macro_swap_interaction"][
            "reasoning_interaction_residual"
        ] == 1.0

    # 2. R14-02: All 6 ordered mixed-delimiter pairs, wrapped malformed fracs, & unterminated third-group comma recov.
    mixed_6 = (
        "10+ -([3) + 5])", "10+ -({3) + 5})", "10+ -[(3] + 5)]",
        "10+ -[{3] + 5}]", "10+ -{(3} + 5)}", "10+ -{[3} + 5]}",
        r"10 + -{\frac{3}{4}}{5", r"10 + -{\frac{3}{4}}{5}", r"10 + -\frac{3}{4}{5,42",
    )
    for bad_m in mixed_6:
        assert _extract_fallback_numbers_v80(bad_m) == [], bad_m
        r_m = extract_gsm8k_answer_v80(f"<think>{bad_m}", gold_answer="5", hit_max_tokens=True)
        assert r_m["fallback_pred"] is None and not r_m["gold_in_trace"]
        assert r_m["failure_mode"] == "reverify_truncation"
    for rec_s, want in (
        ("10+ -([3) + 5]), 42", ["42"]), (r"10 + -\frac{3}{4}{5, 42", ["42"]),
        (r"10 + -{\frac{3}{4}}{5, 42", ["42"]), (r"10 + -{\frac{3}{4}}{5}, 42", ["42"]),
        (r"10 + -\frac{3}{4}{5, 42" + "\n99", ["42", "99"]), ("10-- ([3 + 5) 42", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(rec_s)] == want, rec_s

    # 3. R14-03: Dyadic attention diagnostics report EXACT normalized dyadic weights (static & beam), NOT dense!
    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70
    from benchmarks.v7_0_transport import oneshot_kld_tuner_v73 as okt
    from benchmarks.v7_0_transport import subquadratic_grouped_paged_v73 as sgp

    torch.manual_seed(42)
    cfg_q = mb70.QwenHybridTeacherConfig(
        vocab_size=32, hidden_size=16, ffn_size=24, n_macro_blocks=1, delta_per_macro=1,
        attn_num_q_heads=2, attn_num_kv_heads=1, attn_head_dim=8, partial_rotary_factor=0.5,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8, conv_kernel_size=4,
    )
    t_q = mb70.QwenHybridTeacher(cfg_q).to(dtype=torch.float64).eval()
    dy_cfg = sgp.SubquadraticDyadicConfig(
        window_size=256, page_size=16, sink_tokens=4, query_chunk_size=32, rotary_dim=4
    )
    s_q = okt.TunedQwen35LiveStudentV73(t_q, dy_cfg).eval()
    dy_mod = s_q.macro_blocks[0].attn.mixer.dyadic_attn
    ids_321 = torch.randint(0, 32, (1, 321), dtype=torch.int64)
    op_m_321 = torch.zeros((1, 321), dtype=torch.float64)
    op_m_321[0, 300] = 1.0
    t_dec_d = StatefulHybridDecoderV80(t_q, max_seq_len=384, vocab_chunk_size=16, use_cuda_graph=False)
    s_dec_d = StatefulHybridDecoderV80(s_q, max_seq_len=384, vocab_chunk_size=16, use_cuda_graph=False)

    masses_by_bias: list[float] = []
    for b_val in (0.85, 1.60):
        with torch.no_grad():
            dy_mod.dyadic_beta.fill_(1.35)
            dy_mod.dyadic_bias.fill_(b_val)
        diag_d = analyze_gdn_and_attn_at_pivots_v80(
            t_dec_d, s_dec_d, ids_321[:, :-1], ids_321[:, -1], operand_mask=op_m_321,
            device=torch.device("cpu"), dtype=torch.float64,
        )
        a_l = next(iter(diag_d["attn_layers"].values()))
        assert a_l["mean_attn_tv_distance"] > 1e-4
        assert abs(a_l["student_operand_mass"] - a_l["teacher_operand_mass"]) > 1e-5
        masses_by_bias.append(a_l["student_operand_mass"])
    assert masses_by_bias[1] < masses_by_bias[0] - 1e-4

    # Direct exact identity check (sum(attn_w)==1 and attn_w @ V == out_h < 1e-13) on static AND beam_dyadic!
    for r_mode, bw in (("static_dyadic", 0), ("beam_dyadic", 1)):
        dy_c2 = sgp.SubquadraticDyadicConfig(
            window_size=8, page_size=4, sink_tokens=2, query_chunk_size=8, rotary_dim=4,
            num_dir_inv=1, num_dir_full=0, use_centered_outlier=True, routing_mode=r_mode, beam_width=bw,
        )
        s_q2 = okt.TunedQwen35LiveStudentV73(t_q, dy_c2).eval()
        dy_m2 = s_q2.macro_blocks[0].attn.mixer.dyadic_attn
        with torch.no_grad():
            dy_m2.dyadic_beta.fill_(1.2)
            dy_m2.dyadic_bias.fill_(0.7)
        q_st = torch.randn((1, 1, 2, 8), dtype=torch.float64)
        k_ca = torch.randn((1, 1, 48, 8), dtype=torch.float64)
        v_ca = torch.randn((1, 1, 48, 8), dtype=torch.float64)
        pos_47 = torch.tensor([47], dtype=torch.int64)
        out_dy, aw_dy = run_dyadic_step_v80(dy_m2, q_st, k_ca, v_ca, pos_47, return_attn_weights=True)
        assert aw_dy.shape == (1, 2, 48)
        assert float((aw_dy.sum(dim=-1) - 1.0).abs().max().item()) < 1e-13
        v_full = v_ca.repeat_interleave(2, dim=1)
        out_rec = torch.matmul(aw_dy.unsqueeze(2), v_full).permute(0, 2, 1, 3)
        assert float((out_rec - out_dy).abs().max().item()) < 1e-13

    # 4. R14-04: Own-prefix teacher operand mass uses teacher roles (roles_t), NOT student roles (roles_s)!
    t_m4, s_m4 = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, dtype=torch.float64, device=torch.device("cpu"), seed=11
    )
    t_dec4 = StatefulHybridDecoderV80(t_m4, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    s_dec4 = StatefulHybridDecoderV80(s_m4, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    p_toks = tok.encode_words(["the", "sum"])
    bundle_div = [{
        "problem_id": "div0",
        "prompt_ids": p_toks,
        "prompt_pieces": ["the", "sum"],
        "teacher_gen_ids": [w_42, w_hs],
        "roles_t": ["digit_number", "think_delimiter_format"],
        "student_gen_ids": [w_ap, w_hs],
        "roles_s": ["prose_other", "think_delimiter_format"],
        "score_s": None,
    }]
    piv_div = [{"problem_id": "div0", "t_star_fcd": 1, "teacher_token_at_t_star": w_hs}]
    cfg_div = ReasoningObservatoryConfigV80(
        max_new_tokens_short=4, max_new_tokens_long=4, batch_size=1, max_seq_len=32,
        vocab_chunk_size=16, grassmann_ks=(2,), use_cuda_graph=False,
    )
    cs_res = run_multi_pivot_causal_suite_v80(
        t_m4, s_m4, t_dec4, s_dec4, bundle_div, piv_div, cfg_div, device=torch.device("cpu"), dtype=torch.float64
    )
    own_a = next(iter(cs_res["gdn_and_full_attn_at_pivots"]["own_prefix_trajectory_drift"]["attn_layers"].values()))
    assert own_a["teacher_operand_mass"] > 0.05
    assert own_a["student_operand_mass"] == 0.0

    # 5. R14-05 & R14-06(4): Representable reverse KL (~1e308) & symmetric forward KL without spurious overflow!
    class _BiasM(torch.nn.Module):
        def __init__(self, bvec: torch.Tensor) -> None:
            super().__init__()
            v = int(bvec.numel())
            self.lm_head = torch.nn.Linear(v, v, bias=True, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.bias.copy_(bvec)

    class _BiasD:
        def __init__(self, bvec: torch.Tensor) -> None:
            self.model = _BiasM(bvec)
            self.lm_head = self.model.lm_head
            self.vocab_size = self.hidden_size = int(bvec.numel())

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, seq_ids: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return torch.zeros((1, 1, self.vocab_size), dtype=torch.float64)

    ext_b = torch.tensor([1e308, -1e308, 0.0, -1.0], dtype=torch.float64)
    unif_b = torch.zeros((4,), dtype=torch.float64)
    for c_sz in (1, 2, 3, 4):
        sc_tu = score_dual_prefix_v80(
            _BiasD(ext_b), _BiasD(unif_b), torch.zeros((1, 2), dtype=torch.int64), vocab_chunk_size=c_sz
        )
        kr_tu = float(sc_tu["kl_reverse"][0, 0].item())
        assert math.isfinite(kr_tu) and abs(kr_tu - 1.0e308) / 1.0e308 < 1e-12
        # Symmetric uniform teacher vs extreme student: finite forward KL (~1e308) & exact reverse KL ln(4) (kills #4)!
        sc_ut = score_dual_prefix_v80(
            _BiasD(unif_b), _BiasD(ext_b), torch.zeros((1, 2), dtype=torch.int64), vocab_chunk_size=c_sz
        )
        kf_ut, kr_ut = float(sc_ut["kl_forward"][0, 0].item()), float(sc_ut["kl_reverse"][0, 0].item())
        assert math.isfinite(kf_ut) and abs(kf_ut - 1.0e308) / 1.0e308 < 1e-12
        assert abs(kr_ut - math.log(4.0)) < 1e-14

    # 6. R14-06: Kill ALL remaining 7 surviving mutations from Astra R14!
    #    (1) recensus_validate.py:303: cross-stage missing-gold provenance prevents populating Stage 1 gold map!
    arms_m1 = {
        "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 1.0},
        "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold=None)]},
        "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g9, True, gold="9")]},
    }
    rep_m1 = _mk_rep(
        "16", [_rec("p0", g9, True, gold="9")], [_rec("p0", g9, True, gold="9")], arms_m1,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, pg={}, prov_golds={"p0": "42"},
    )
    o_m1 = recensus_report_v80(rep_m1, tokenizer=tok)
    assert o_m1["stage1_dual_prefix_and_fcd"]["16"]["problem_gold_answers"] == {}
    assert o_m1["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    #    (2) recensus_sync.py:222: invalid singleton participating Stage 3 gold invalidates surgical_patches!
    arms_m2 = {k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="3/0")]} for k in _CORE}
    rep_m2 = _mk_rep(
        "16", [_rec("p0", g42, True, gold=None)], [_rec("p0", g42, True, gold=None)], arms_m2,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, patches={"l0": 0.5},
    )
    o_m2 = recensus_report_v80(rep_m2, tokenizer=tok)
    assert o_m2["stage3_causal_localization"]["16"]["surgical_patches"] is None
    assert o_m2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    #    (3) pipeline.py:70: duplicate problem_id fails BEFORE building swap models!
    def _boom_swaps(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("duplicate problem_id check must run BEFORE building swap models")

    monkeypatch.setattr("chord_v80.reasoning_anatomy.pipeline.build_pointer_shared_swap_models_v80", _boom_swaps)
    with pytest.raises(ValueError, match="Duplicate problem_id"):
        run_observatory_pipeline_v80(
            t_m4, s_m4,
            [
                {"problem_id": "d0", "prompt_ids": [1, 2], "gold_answer": "42"},
                {"problem_id": "d0", "prompt_ids": [1, 3], "gold_answer": "9"},
            ],
            [[1, 2, 3, 4]], tok, cfg_div, device=torch.device("cpu"), dtype=torch.float64,
            synthetic_verification_only=True,
        )

    #    (5) live_loader.py:456: duplicate 2-distinct-budget list [32, 32, 128] keeps explicit_budgets=None!
    cfg_dup2 = build_live_observatory_config_v80([32, 32, 128], batch_size=2, max_seq_len=64, vocab_chunk_size=16)
    assert cfg_dup2.explicit_budgets is None and cfg_dup2.budgets == (32, 128)
    assert "explicit_budgets" not in cfg_dup2.to_dict()

    #    (6)-(8) types.py:66 & types.py:81: reject bool/zero explicit_budgets & sort/dedup in .budgets!
    with pytest.raises(ValueError, match="explicit_budgets"):
        ReasoningObservatoryConfigV80(explicit_budgets=(True, 32)).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="explicit_budgets"):
        ReasoningObservatoryConfigV80(explicit_budgets=(0, 32)).validate()
    cfg_uns = ReasoningObservatoryConfigV80(
        max_new_tokens_short=4, max_new_tokens_long=8, explicit_budgets=(8, 4, 6, 6)
    )
    assert cfg_uns.budgets == (4, 6, 8)


def test_r15_01_through_07_closures_and_mutation_killers_v80() -> None:
    """Round 16 regression suite closing Astra R15-01..R15-07 and killing all 10 R15 mutation survivors."""
    from benchmarks.v7_0_transport.subquadratic_grouped_paged_v73 import (
        SubquadraticDyadicConfig,
        SubquadraticDyadicGroupedPagedAttention,
    )

    tok = TinyObservatoryTokenizerV80()
    eos_id = tok.eos_token_id
    g42 = tok.encode("#### 42") + [eos_id]
    g9 = tok.encode("#### 9") + [eos_id]

    # 1. R15-01: Nested malformed fractions inside parens/brackets/braces MUST NOT manufacture fallback gold!
    for bad_nested in (
        r"10 + -({\frac{3}{4}}{5})",
        r"10 + -[{\frac{3}{4}}{5}]",
        r"10 + -((({\frac{3}{4}}{5})))",
        r"10 + -({\frac{3}{4}} {5})",
        r"10 + -{{\frac{3}{4}}{5}}",
    ):
        assert _extract_fallback_numbers_v80(bad_nested) == [], bad_nested
        r_ex = extract_gsm8k_answer_v80("<think>" + bad_nested, gold_answer="10")
        assert not r_ex["correct_strict"] and not r_ex["correct_fallback"] and not r_ex["gold_in_trace"]
    assert [v for _, v in _extract_fallback_numbers_v80(r"10 + -({\frac{3}{4}})")] == ["10", "3/4"]
    assert [v for _, v in _extract_fallback_numbers_v80(r"10 + -({\frac{3}{4}} + {5})")] == ["10", "3/4", "5"]
    assert [v for _, v in _extract_fallback_numbers_v80(r"10 + -({\frac{3}{4}}{5}), 42")] == ["42"]

    # 2. R15-02: True worst-case O(N) scaling under repeated unterminated operands + R15-07 scanner mutation killers!
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -\\frac{3}{4}{5, 42\n99")] == ["42", "99"]
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -\\frac{3}{4}{5\n99")] == ["99"]
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -{\\frac{3}{4}}{5, 42\n99")] == ["42", "99"]
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -{\\frac{3}{4}}{5\n99")] == ["99"]
    assert [v for _, v in _extract_fallback_numbers_v80(r"\frac{1 {a, b} 2, 42")] == ["42"]
    assert _extract_fallback_numbers_v80(r"\frac{1 {2, 42") == []
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -(3] {5}")] == ["5"]
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -(3]{5}")] == ["5"]
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -(3, 4] 99")] == ["4", "99"]
    assert _extract_fallback_numbers_v80("10 + -((3, 4) + 5)") == []
    for gen_s in (
        lambda n: r"\frac{1, " * n,
        lambda n: "10+ -(3, " * n,
        lambda n: "10+ -(3, " * n + ")",
        lambda n: "10+ -(3, " * (n // 2) + "] " + "10+ -(3, " * (n // 2) + "[)",
    ):
        t_4k = time.process_time()
        _extract_fallback_numbers_v80(gen_s(4000))
        dt_4k = time.process_time() - t_4k
        t_16k = time.process_time()
        _extract_fallback_numbers_v80(gen_s(16000))
        dt_16k = time.process_time() - t_16k
        assert dt_16k < 6.0 and dt_16k <= max(0.8, 10.0 * dt_4k), (dt_4k, dt_16k)

    # 3. R15-03 + R15-07 dyadic diagnostics: non-negative, strictly causal, zero-cancellation + 3 mutation killers!
    for mode in ("static_dyadic", "beam_dyadic"):
        for t_len, dt in ((8192, torch.float64), (2048, torch.float32)):
            cfg0 = SubquadraticDyadicConfig(
                page_size=2, window_size=8, sink_tokens=0,
                num_dir_inv=0, num_dir_full=0, use_centered_outlier=False,
                routing_mode=mode, beam_width=(2 if mode == "beam_dyadic" else 0),
            )
            torch.manual_seed(7)
            dy0 = SubquadraticDyadicGroupedPagedAttention(
                num_q_heads=2, num_kv_heads=2, head_dim=8, cfg=cfg0
            ).to(dtype=dt)
            q0 = torch.randn(2, 1, 2, 8, dtype=dt)
            k0 = torch.randn(2, 2, t_len, 8, dtype=dt)
            v0 = torch.randn(2, 2, t_len, 8, dtype=dt)
            out0, aw0 = run_dyadic_step_v80(
                dy0, q0, k0, v0, torch.tensor([11, t_len - 1], dtype=torch.long), return_attn_weights=True
            )
            assert float(aw0.min()) >= 0.0
            assert float(aw0[0, :, 12:].abs().max()) == 0.0
            assert float((aw0.sum(dim=-1) - 1.0).abs().max()) < (1e-13 if dt == torch.float64 else 1e-5)
            rec0 = torch.einsum("bht,bhtd->bhd", aw0.to(dt), v0).unsqueeze(1)
            assert float((rec0 - out0).abs().max()) < (1e-12 if dt == torch.float64 else 1e-5)
            v_fut = torch.zeros_like(v0)
            v_fut[0, :, 12:, :] = 1e6
            assert float(torch.einsum("bht,bhtd->bhd", aw0.to(dt), v_fut)[0].abs().max()) == 0.0

        # Shifted-padding killer (t_lim=24 < t_max=32) + grouped-head promotion killer (H_kv=2, H_q=4, k_tot=2)!
        cfg_g = SubquadraticDyadicConfig(
            page_size=4, window_size=4, sink_tokens=2,
            num_dir_inv=1, num_dir_full=0, use_centered_outlier=True,
            rotary_dim=4, routing_mode=mode, beam_width=(2 if mode == "beam_dyadic" else 0),
        )
        torch.manual_seed(13)
        dy_g = SubquadraticDyadicGroupedPagedAttention(
            num_q_heads=4, num_kv_heads=2, head_dim=8, cfg=cfg_g
        ).to(dtype=torch.float64)
        q_g = torch.randn(1, 1, 4, 8, dtype=torch.float64)
        k_g = torch.randn(1, 2, 32, 8, dtype=torch.float64)
        v_g = torch.randn(1, 2, 32, 8, dtype=torch.float64)
        # Distinct KV heads so cyclic vs grouped repeat_interleave picks wrong promoted positions!
        k_g[:, 0, :, :] *= 3.0
        k_g[:, 1, :, :] = torch.roll(k_g[:, 0, :, :], shifts=5, dims=1) * -2.0
        v_g[:, 1, :, :] += 10.0
        out_unp, aw_unp = run_dyadic_step_v80(
            dy_g, q_g, k_g[:, :, :24, :], v_g[:, :, :24, :], torch.tensor([23]), return_attn_weights=True
        )
        out_pad, aw_pad = run_dyadic_step_v80(
            dy_g, q_g, k_g, v_g, torch.tensor([23]), t_lim=24, return_attn_weights=True
        )
        assert aw_pad.shape == (1, 4, 32) and float(aw_pad.min()) >= 0.0
        assert float(aw_pad[:, :, 24:].abs().max()) == 0.0
        assert float((aw_pad[:, :, :24] - aw_unp).abs().max()) < 1e-14
        assert float((aw_pad.sum(dim=-1) - 1.0).abs().max()) < 1e-13
        v_rep = v_g.repeat_interleave(2, dim=1)
        rec_g = torch.einsum("bht,bhtd->bhd", aw_pad, v_rep).unsqueeze(1)
        assert float((rec_g - out_pad).abs().max()) < 1e-13
        assert float((out_pad - out_unp).abs().max()) < 1e-14

    # 4. R15-04: Inactive dyadic rows attend strictly to valid slots (matching dense, both return_attn_weights T/F)!
    m_t, m_s = build_synthetic_teacher_student_pair_v80(seed=11)
    m_t, m_s = m_t.to(torch.float64), m_s.to(torch.float64)
    td_ref = StatefulHybridDecoderV80(m_t, max_seq_len=32)
    full_mx = td_ref.layers[3].mixer
    n_q, n_kv, d_h = int(full_mx.num_q_heads), int(full_mx.num_kv_heads), int(full_mx.head_dim)
    dy_mx_cfg = SubquadraticDyadicConfig(
        page_size=2, window_size=4, sink_tokens=2, num_dir_inv=1, num_dir_full=0,
        use_centered_outlier=False, rotary_dim=int(full_mx.rotary_dim),
    )
    dy_mx_att = SubquadraticDyadicGroupedPagedAttention(
        num_q_heads=n_q, num_kv_heads=n_kv, head_dim=d_h, cfg=dy_mx_cfg
    ).to(torch.float64)

    class _DyWrap(torch.nn.Module):
        def __init__(self, base: Any, dy_m: Any) -> None:
            super().__init__()
            self.base_mixer = base
            self.dyadic_attn = dy_m

    dy_wrap = _DyWrap(full_mx, dy_mx_att)
    torch.manual_seed(17)
    k_c = torch.randn(2, n_kv, 20, d_h, dtype=torch.float64)
    v_c = torch.randn(2, n_kv, 20, d_h, dtype=torch.float64)
    k_c[0, :, 3, :], v_c[0, :, 3, :] = 1e4, 1e6
    k_c[0, :, 12, :], v_c[0, :, 12, :] = 1e4, 1e6
    x_st = torch.randn(2, 1, int(td_ref.hidden_size), dtype=torch.float64)
    act_m = torch.tensor([False, True], dtype=torch.bool)
    kv_v3 = torch.zeros(2, 20, dtype=torch.bool)
    kv_v3[:, :3] = True
    pos3 = torch.tensor([3, 3])
    out_dy3, aw_dy3 = step_full_attn_mixer_v80(
        dy_wrap, x_st, k_c.clone(), v_c.clone(), pos3, kv_v3, active_mask=act_m, return_attn_weights=True
    )
    out_dn3, aw_dn3 = step_full_attn_mixer_v80(
        full_mx, x_st, k_c.clone(), v_c.clone(), pos3, kv_v3, active_mask=act_m, return_attn_weights=True
    )
    out_dy3_nw = step_full_attn_mixer_v80(
        dy_wrap, x_st, k_c.clone(), v_c.clone(), pos3, kv_v3, active_mask=act_m, return_attn_weights=False
    )
    assert float(aw_dy3[0, :, 3:].abs().max()) == 0.0
    assert float((aw_dy3[0].sum(dim=-1) - 1.0).abs().max()) < 1e-13
    assert float((aw_dy3[0] - aw_dn3[0]).abs().max()) < 1e-13
    assert float((out_dy3[0] - out_dn3[0]).abs().max()) < 1e-13
    assert float((out_dy3_nw - out_dy3).abs().max()) < 1e-13
    assert float(aw_dy3[1, :, 3].abs().max()) > 0.0 and float(aw_dy3[1, :, 4:].abs().max()) == 0.0
    # Longer prefix with active dyadic nodes (12 valid tokens, inactive row at pos 12) + empty inactive row!
    kv_v12 = torch.zeros(2, 20, dtype=torch.bool)
    kv_v12[:, :12] = True
    out_dy12, aw_dy12 = step_full_attn_mixer_v80(
        dy_wrap, x_st, k_c.clone(), v_c.clone(), torch.tensor([12, 12]), kv_v12,
        active_mask=act_m, return_attn_weights=True,
    )
    assert float(aw_dy12[0, :, 12:].abs().max()) == 0.0
    assert float((aw_dy12[0].sum(dim=-1) - 1.0).abs().max()) < 1e-13
    assert float(aw_dy12[1, :, 12].abs().max()) > 0.0 and float(aw_dy12[1, :, 13:].abs().max()) == 0.0
    out_z, aw_z = step_full_attn_mixer_v80(
        dy_wrap, x_st, k_c.clone(), v_c.clone(), torch.tensor([0, 0]), torch.zeros(2, 20, dtype=torch.bool),
        active_mask=act_m, return_attn_weights=True,
    )
    assert float(aw_z[0].abs().max()) == 0.0 and float(out_z[0].abs().max()) == 0.0

    # 5. R15-05: Chunk-invariant representable extreme KL (M=finfo.max) & exact log-domain subnormal KL!
    class _LogitDec:
        def __init__(self, logits_1d: torch.Tensor) -> None:
            self.vocab_size = int(logits_1d.numel())
            self.hidden_size = 1
            self.lm_head = torch.nn.Linear(1, self.vocab_size, bias=False).to(torch.float64)
            with torch.no_grad():
                self.lm_head.weight.copy_(logits_1d.reshape(-1, 1).to(torch.float64))
            self.model = self.lm_head

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, x: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return torch.ones((int(x.shape[0]), int(x.shape[1]), 1), dtype=torch.float64)

    f_max = float(torch.finfo(torch.float64).max)
    d_unif5 = _LogitDec(torch.zeros(5, dtype=torch.float64))
    d_ext5 = _LogitDec(torch.tensor([f_max, -f_max, 0.0, 0.0, 0.0], dtype=torch.float64))
    s_pair = torch.tensor([[0, 1]], dtype=torch.int64)
    for c_sz in (1, 2, 3, 4, 5):
        rf = score_dual_prefix_v80(d_unif5, d_ext5, s_pair, vocab_chunk_size=c_sz)
        rr = score_dual_prefix_v80(d_ext5, d_unif5, s_pair, vocab_chunk_size=c_sz)
        kf_v, kr_v = float(rf["kl_forward"].item()), float(rf["kl_reverse"].item())
        kf_r, kr_r = float(rr["kl_forward"].item()), float(rr["kl_reverse"].item())
        assert math.isfinite(kf_v) and abs(kf_v - f_max) / f_max < 1e-14
        assert abs(kr_v - math.log(5.0)) < 1e-14
        assert abs(kf_r - math.log(5.0)) < 1e-14
        assert math.isfinite(kr_r) and abs(kr_r - f_max) / f_max < 1e-14
    d_sub_s = _LogitDec(torch.tensor([0.0, -1e308], dtype=torch.float64))
    for lp_v in (-708.0, -720.0, -745.0, -746.0):
        d_sub_t = _LogitDec(torch.tensor([0.0, lp_v], dtype=torch.float64))
        ref_sub = math.exp(lp_v + math.log(1e308))
        for c_sz in (1, 2):
            rs_f = score_dual_prefix_v80(d_sub_t, d_sub_s, s_pair, vocab_chunk_size=c_sz)
            rs_r = score_dual_prefix_v80(d_sub_s, d_sub_t, s_pair, vocab_chunk_size=c_sz)
            assert abs(float(rs_f["kl_forward"].item()) - ref_sub) / ref_sub < 1e-12
            assert abs(float(rs_r["kl_reverse"].item()) - ref_sub) / ref_sub < 1e-12

    # 6. R15-06 + R15-07 operand-mask killers (unequal max_seq_len, fallback, right-pad alignment, missing roles_t)!
    pref5 = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    piv1 = torch.tensor([6], dtype=torch.int64)
    op_left5 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    op_left32 = torch.nn.functional.pad(op_left5, (0, 27))
    op_right_t = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]], dtype=torch.float64)
    for t_cap, s_cap in ((32, 16), (16, 32)):
        td_u = StatefulHybridDecoderV80(m_t, max_seq_len=t_cap)
        sd_u = StatefulHybridDecoderV80(m_s, max_seq_len=s_cap)
        r_un = analyze_gdn_and_attn_at_pivots_v80(
            td_u, sd_u, pref5, piv1, operand_mask=op_left5, teacher_operand_mask=op_right_t,
            device=torch.device("cpu"), dtype=torch.float64,
        )
        # Fallback teacher_operand_mask=None + right-pad alignment equality vs pre-padded 32-col mask!
        r_fb = analyze_gdn_and_attn_at_pivots_v80(
            td_u, sd_u, pref5, piv1, operand_mask=op_left5, teacher_operand_mask=None,
            device=torch.device("cpu"), dtype=torch.float64,
        )
        r_pre = analyze_gdn_and_attn_at_pivots_v80(
            td_u, sd_u, pref5, piv1, operand_mask=op_left32, teacher_operand_mask=op_left32,
            device=torch.device("cpu"), dtype=torch.float64,
        )
        al_un, al_fb, al_pre = r_un["attn_layers"]["3"], r_fb["attn_layers"]["3"], r_pre["attn_layers"]["3"]
        assert al_un["teacher_operand_mass"] > 0.0 and al_un["student_operand_mass"] > 0.0
        assert al_fb["teacher_operand_mass"] > 0.0
        assert abs(al_fb["teacher_operand_mass"] - al_pre["teacher_operand_mass"]) < 1e-14
        assert abs(al_fb["student_operand_mass"] - al_pre["student_operand_mass"]) < 1e-14
        assert al_un["mean_attn_tv_distance"] >= 0.0
    # Equal-model teacher_operand_mask=None identity + causal_analysis missing roles_t fallback killer!
    td_eq = StatefulHybridDecoderV80(m_t, max_seq_len=16)
    sd_eq = StatefulHybridDecoderV80(m_s, max_seq_len=16)
    r_eq = analyze_gdn_and_attn_at_pivots_v80(
        td_eq, td_eq, pref5, piv1, operand_mask=op_left5, teacher_operand_mask=None,
        device=torch.device("cpu"), dtype=torch.float64,
    )
    assert r_eq["attn_layers"]["3"]["teacher_operand_mass"] > 0.0
    assert abs(r_eq["attn_layers"]["3"]["operand_mass_shift"]) < 1e-14
    tb_no_rt = [{
        "problem_id": "p_fb",
        "prompt_ids": [1, 2],
        "prompt_pieces": ["the", "sum"],
        "teacher_gen_ids": [4, 5, 6],
        "student_gen_ids": [7, 8, 9],
        "roles_s": ["digit_number", "prose_other", "digit_number"],
        "score_s": None,
    }]
    piv_no_rt = [{"problem_id": "p_fb", "t_star_fcd": 2, "teacher_token_at_t_star": 5, "bracket_verified": True}]
    cfg_fb = ReasoningObservatoryConfigV80(
        max_new_tokens_short=4, max_new_tokens_long=4, batch_size=1, max_seq_len=16,
        vocab_chunk_size=16, grassmann_ks=(2,), use_cuda_graph=False,
    )
    cs_fb = run_multi_pivot_causal_suite_v80(
        m_t, m_s, td_eq, sd_eq, tb_no_rt, piv_no_rt, cfg_fb, device=torch.device("cpu"), dtype=torch.float64
    )
    own_l3 = cs_fb["gdn_and_full_attn_at_pivots"]["own_prefix_trajectory_drift"]["attn_layers"]["3"]
    assert own_l3["teacher_operand_mass"] > 0.05

    # 7. R15-07 gold-resolution killers + literal recensus_sync.py:222 (s1_miss_g) killer!
    #    (a) Literal recensus_sync.py:222: s1_miss_g invalidates stale surgical_patches when T/S are summary-only!
    arms_222 = {
        "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 1.0},
        "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
        "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
    }
    rep_222_miss = _mk_rep(
        "16", [_rec("p0", g42, True, gold=None)], [_rec("p0", g42, True, gold=None)], arms_222,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, patches={"l0": 0.5},
    )
    o_222_miss = recensus_report_v80(rep_222_miss, tokenizer=None)
    assert o_222_miss["stage3_causal_localization"]["16"]["surgical_patches"] is None
    # Inverse direction: when Stage 1 T/S DO have matching gold="42", s1_miss_g is empty and patches stay preserved!
    rep_222_ok = _mk_rep(
        "16", [_rec("p0", g42, True, gold="42")], [_rec("p0", g42, True, gold="42")], arms_222,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0}, patches={"l0": 0.5},
    )
    o_222_ok = recensus_report_v80(rep_222_ok, tokenizer=None)
    assert o_222_ok["stage3_causal_localization"]["16"]["surgical_patches"] == {"l0": 0.5}

    #    (b) Orphan invalid pg_golds (census_recensus.py:385-387) poisons unmatched Stage 3 participating PID!
    rep_orp = _mk_rep(
        "16", [_rec("p_s1", g9, True, gold="9")], [_rec("p_s1", g9, True, gold="9")], None,
        top_eos=[eos_id], pg={"p_unm": "3/0"},
    )
    rep_orp["stage3_causal_localization"]["123"] = {
        "resolved_eos_token_ids": [eos_id],
        "macro_swap_arms": {
            k: {"strict_accuracy": 1.0, "records": [_rec("p_unm", g42, True, gold=None)]} for k in _CORE
        },
        "macro_swap_interaction": {"reasoning_interaction_residual": 0.0},
        "surgical_patches": {"l0": 0.5},
    }
    o_orp = recensus_report_v80(rep_orp, tokenizer=tok)
    assert o_orp["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    assert o_orp["stage3_causal_localization"]["123"]["surgical_patches"] is None

    #    (c) Unmatched Holdout check_partial=False isolation + valid known_orig non-leakage (_is_bad_gold_set_v80)!
    rep_hi = _mk_rep(
        "16", [_rec("p0", g9, True, gold="9")], [_rec("p0", g9, True, gold="9")], None,
        top_eos=[eos_id], pg={"p_bad": "3/0"},
    )
    rep_hi["stage3_causal_localization"]["123"] = {
        "resolved_eos_token_ids": [eos_id],
        "macro_swap_arms": {
            "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
            "S": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
            "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
            "Swap_BackboneOnly": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold=None)]},
            "Holdout_A": {"strict_accuracy": 1.0, "records": [_rec("p_bad", g42, True, gold=None)]},
            "Holdout_Sum": {"strict_accuracy": 1.0},
        },
        "macro_swap_interaction": {"reasoning_interaction_residual": 0.0},
    }
    o_hi = recensus_report_v80(rep_hi, tokenizer=tok)
    s3_hi = o_hi["stage3_causal_localization"]["123"]
    # Valid Stage 1 p0="9" MUST NOT leak into unmatched core arms (g42 stays ok=True!), AND Holdout_Sum stays 1.0!
    assert s3_hi["macro_swap_arms"]["T"]["records"][0]["correct_strict"] is True
    assert s3_hi["macro_swap_arms"]["Holdout_Sum"]["strict_accuracy"] == 1.0
    assert s3_hi["macro_swap_interaction"] is not None
    assert s3_hi["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0

    #    (d) Matched Stage 3 Holdout filters invalid pg_golds & invalid default_gold_sets (recensus_sync.py:245,250)!
    arms_hf = {
        **{k: {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]} for k in _CORE},
        "Holdout_Pg": {"strict_accuracy": 1.0, "records": [_rec("p_h1", g42, True, gold=None)]},
        "Holdout_Prov": {"strict_accuracy": 1.0, "records": [_rec("p_h2", g42, True, gold=None)]},
    }
    rep_hf = _mk_rep(
        "16", [_rec("p0", g42, True, gold="42")], [_rec("p0", g42, True, gold="42")], arms_hf,
        top_eos=[eos_id], inter={"reasoning_interaction_residual": 0.0},
        pg={"p_h1": "3/0"}, prov_golds={"p_h2": "3/0"},
    )
    o_hf = recensus_report_v80(rep_hf, tokenizer=tok)
    hf_arms = o_hf["stage3_causal_localization"]["16"]["macro_swap_arms"]
    assert hf_arms["Holdout_Pg"]["records"][0]["correct_strict"] is True
    assert hf_arms["Holdout_Prov"]["records"][0]["correct_strict"] is True
    assert hf_arms["Holdout_Pg"]["recensus_diff"]["used_gold_reparse_count"] == 0
    assert hf_arms["Holdout_Prov"]["recensus_diff"]["used_gold_reparse_count"] == 0


def test_r16_01_through_08_closures_and_mutation_killers_v80() -> None:
    """Round 17 regression suite closing Astra R16-01..R16-08 and killing all 6 R16-06 + new R17 mutants."""
    from decimal import Decimal, getcontext

    from benchmarks.v7_0_transport.subquadratic_grouped_paged_v73 import (
        SubquadraticDyadicConfig,
        SubquadraticDyadicGroupedPagedAttention,
    )

    # 1. R16-01: Whitespace-separated malformed fractions MUST NOT manufacture fallback gold!
    for bad_ws in (
        r"10 + -({\frac{3}{4} {5}})",
        r"10 + -(\frac{3}{4} {5})",
        r"10 + -{\frac{3}{4}} {5}",
        r"10 + -[{\frac{3}{4}} {5}]",
        r"10 + -{{\frac{3}{4}} {5}}",
        r"10 + -(\frac{3}{4}   {5}   {6})",
        r"10 + -\frac{3}{4} }",
    ):
        assert _extract_fallback_numbers_v80(bad_ws) == [], bad_ws
        r_ex = extract_gsm8k_answer_v80("<think>" + bad_ws, gold_answer="5")
        assert not r_ex["correct_strict"] and not r_ex["correct_fallback"] and not r_ex["gold_in_trace"]
    assert [v for _, v in _extract_fallback_numbers_v80(r"10 + -{\frac{3}{4}} + {5}")] == ["10", "3/4", "5"]
    assert [v for _, v in _extract_fallback_numbers_v80(r"10 + -{\frac{3}{4}} {5}, 42")] == ["42"]
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -{\\frac{3}{4}}\n{5}")] == ["10", "3/4", "5"]

    # 2. R16-02 + R16-06(numeric_scanner:340): True worst-case O(N) on repeated mismatched closers + cache recovery!
    #    Kills discarding cached comma recovery on BOTH EOF stack cache AND mismatched-closer else-pop cache!
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(3, 42 10+ -(5, 77")] == ["42", "77"]
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(3, 42 10+ -(5, 77]")] == ["42", "77"]
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(3, 42 10+ -(5] 77")] == ["42", "77"]
    for gen_s in (
        lambda n: "10+ -(3, " * n + "]" * n,
        lambda n: ("10+ -(3, " * 3 + "] ") * (n // 3) + ")" * (n // 3),
        lambda n: ("10+ -(3, " * 2 + "]") * (n // 2) + ")" * (n // 2),
        lambda n: "10+ -(3, " * (n // 2) + "10+ -[4, " * (n // 2) + ")" * (n // 2),
    ):
        t_2k = time.process_time()
        _extract_fallback_numbers_v80(gen_s(2000))
        dt_2k = time.process_time() - t_2k
        t_8k = time.process_time()
        _extract_fallback_numbers_v80(gen_s(8000))
        dt_8k = time.process_time() - t_8k
        assert dt_8k < 4.5 and dt_8k <= max(0.8, 10.0 * dt_2k), (dt_2k, dt_8k)

    # 3. R16-03 + R16-06(dyadic_ops:133,172): Interior invalid remote slots, invalid sink slots, & causal vis gate!
    for mode in ("static_dyadic", "beam_dyadic"):
        for prom in (False, True):
            cfg_h = SubquadraticDyadicConfig(
                page_size=4, window_size=4, sink_tokens=2,
                num_dir_inv=(1 if prom else 0), num_dir_full=0, use_centered_outlier=prom,
                rotary_dim=4, routing_mode=mode, beam_width=(2 if mode == "beam_dyadic" else 0),
            )
            dy_h = SubquadraticDyadicGroupedPagedAttention(
                num_q_heads=4, num_kv_heads=2, head_dim=8, cfg=cfg_h
            ).to(torch.float64)
            q_z = torch.zeros(1, 1, 4, 8, dtype=torch.float64)
            k_z = torch.zeros(1, 2, 24, 8, dtype=torch.float64)
            v_p4 = torch.zeros(1, 2, 24, 8, dtype=torch.float64)
            v_p4[:, :, 4, :] = 1.0
            vis_p4 = torch.ones(1, 24, dtype=torch.bool)
            vis_p4[:, 4] = False
            pos23 = torch.tensor([23], dtype=torch.long)
            out_w, aw_h = run_dyadic_step_v80(dy_h, q_z, k_z, v_p4, pos23, kv_vis=vis_p4, return_attn_weights=True)
            out_nw = run_dyadic_step_v80(dy_h, q_z, k_z, v_p4, pos23, kv_vis=vis_p4, return_attn_weights=False)
            assert float(aw_h[:, :, 4].abs().max()) == 0.0
            assert float(out_w.abs().max()) == 0.0 and float(out_nw.abs().max()) == 0.0
            assert float((aw_h.sum(dim=-1) - 1.0).abs().max()) < 1e-14
            # Invalid sink slot pos=0 + non-zero random V -> exact 0.0 sink weight & exact reconstruction!
            vis_s0 = torch.ones(1, 24, dtype=torch.bool)
            vis_s0[:, 0] = False
            torch.manual_seed(9)
            qr = torch.randn(1, 1, 4, 8, dtype=torch.float64)
            kr = torch.randn(1, 2, 24, 8, dtype=torch.float64)
            vr = torch.randn(1, 2, 24, 8, dtype=torch.float64)
            vr[:, :, 0, :] = 1e6
            o0, aw0 = run_dyadic_step_v80(dy_h, qr, kr, vr, pos23, kv_vis=vis_s0, return_attn_weights=True)
            assert float(aw0[:, :, 0].abs().max()) == 0.0
            assert float((aw0.sum(dim=-1) - 1.0).abs().max()) < 1e-14
            rec0 = torch.einsum("bht,bhtd->bhd", aw0, vr.repeat_interleave(2, dim=1)).unsqueeze(1)
            assert float((rec0 - o0).abs().max()) < 1e-13
            # Causal intersection killer (dyadic_ops:133): kv_vis=True beyond pos_safe=2 MUST NOT leak!
            vis_all = torch.ones(1, 24, dtype=torch.bool)
            kr_c, vr_c = kr.clone(), vr.clone()
            vr_c[:, :, 0, :] = 1.0
            kr_c[:, :, 5, :], vr_c[:, :, 5, :] = 1e3, 1e6
            oc, awc = run_dyadic_step_v80(
                dy_h, qr, kr_c, vr_c, torch.tensor([2], dtype=torch.long), kv_vis=vis_all, return_attn_weights=True
            )
            assert float(awc[:, :, 3:].abs().max()) == 0.0
            assert float((awc.sum(dim=-1) - 1.0).abs().max()) < 1e-14
            recc = torch.einsum("bht,bhtd->bhd", awc, vr_c.repeat_interleave(2, dim=1)).unsqueeze(1)
            assert float((recc - oc).abs().max()) < 1e-13

    # 4. R16-04 & R16-05: Extreme KL chunk invariance, shift invariance/nonnegativity, & 425-digit subnormal KL!
    class _LogitDec17:
        def __init__(self, logits_1d: torch.Tensor) -> None:
            self.vocab_size = int(logits_1d.numel())
            self.hidden_size = 1
            self.lm_head = torch.nn.Linear(1, self.vocab_size, bias=False).to(torch.float64)
            with torch.no_grad():
                self.lm_head.weight.copy_(logits_1d.reshape(-1, 1).to(torch.float64))
            self.model = self.lm_head

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, x: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return torch.ones((int(x.shape[0]), int(x.shape[1]), 1), dtype=torch.float64)

    f_max = float(torch.finfo(torch.float64).max)
    u_max = math.ulp(f_max)
    s_pair = torch.tensor([[0, 1]], dtype=torch.int64)
    for n_z in (3, 4, 5):
        d_u = _LogitDec17(torch.zeros(n_z + 2, dtype=torch.float64))
        d_e = _LogitDec17(torch.tensor([f_max, -f_max] + [0.0] * n_z, dtype=torch.float64))
        for c_sz in range(1, n_z + 3):
            rf = score_dual_prefix_v80(d_u, d_e, s_pair, vocab_chunk_size=c_sz)
            rr = score_dual_prefix_v80(d_e, d_u, s_pair, vocab_chunk_size=c_sz)
            kf, kr = float(rf["kl_forward"].item()), float(rr["kl_reverse"].item())
            assert math.isfinite(kf) and abs(kf - f_max) / f_max <= 2e-15, (n_z, c_sz, kf)
            assert math.isfinite(kr) and abs(kr - f_max) / f_max <= 2e-15, (n_z, c_sz, kr)
    # Shift-invariance & nonnegativity: [0, -u, -u] == [M, M - u, M - u] == (2/3)*u!
    d_u3 = _LogitDec17(torch.zeros(3, dtype=torch.float64))
    d_sh0 = _LogitDec17(torch.tensor([0.0, -u_max, -u_max], dtype=torch.float64))
    d_shm = _LogitDec17(torch.tensor([f_max, f_max - u_max, f_max - u_max], dtype=torch.float64))
    ref_u = (2.0 / 3.0) * u_max
    for c_sz in (1, 2, 3):
        k0 = float(score_dual_prefix_v80(d_u3, d_sh0, s_pair, vocab_chunk_size=c_sz)["kl_forward"].item())
        km = float(score_dual_prefix_v80(d_u3, d_shm, s_pair, vocab_chunk_size=c_sz)["kl_forward"].item())
        assert k0 == km and km > 0.0 and abs(km - ref_u) / ref_u < 1e-14
        kr0 = float(score_dual_prefix_v80(d_sh0, d_u3, s_pair, vocab_chunk_size=c_sz)["kl_reverse"].item())
        krm = float(score_dual_prefix_v80(d_shm, d_u3, s_pair, vocab_chunk_size=c_sz)["kl_reverse"].item())
        assert kr0 == krm and abs(krm - ref_u) / ref_u < 1e-14

    getcontext().prec = 425

    def _dec_kl2(lt2: float, ls2: float) -> float:
        dt = [Decimal(0), Decimal.from_float(lt2)]
        ds = [Decimal(0), Decimal.from_float(ls2)]
        et, es = [x.exp() for x in dt], [x.exp() for x in ds]
        zt_d, zs_d = sum(et), sum(es)
        lt, ls = [x - zt_d.ln() for x in dt], [x - zs_d.ln() for x in ds]
        return float(sum((e / zt_d) * (a - b) for e, a, b in zip(et, lt, ls, strict=True)))

    for lt2, ls2, tol in (
        (-710.0, -727.0, 1e-12), (-708.0, -728.0, 1e-12), (-746.0, -730.0, 1e-12), (-746.0, -1e308, 1e-12),
        (-710.0, -760.0, 1e-12), (-708.0, -708.0 + 1e-7, 1e-2), (-708.0, -708.0 - 1e-7, 1e-2),
        (-746.0, -700.0, 1e-12), (-720.0, -10.0, 1e-12), (0.0, 1e-10, 1e-5),
    ):
        ref_s = _dec_kl2(lt2, ls2)
        dt_d = _LogitDec17(torch.tensor([0.0, lt2], dtype=torch.float64))
        ds_d = _LogitDec17(torch.tensor([0.0, ls2], dtype=torch.float64))
        for c_sz in (1, 2):
            gf = float(score_dual_prefix_v80(dt_d, ds_d, s_pair, vocab_chunk_size=c_sz)["kl_forward"].item())
            gr = float(score_dual_prefix_v80(ds_d, dt_d, s_pair, vocab_chunk_size=c_sz)["kl_reverse"].item())
            assert abs(gf - ref_s) / ref_s < tol, (lt2, ls2, c_sz, gf, ref_s)
            assert abs(gr - ref_s) / ref_s < tol, (lt2, ls2, c_sz, gr, ref_s)

    # 5. R16-06(pivot_diagnostics:253,254,255): Exact TV identity on equal-model unequal-cap & long-teacher prefix!
    m_t, m_s = build_synthetic_teacher_student_pair_v80(seed=11)
    m_t, m_s = m_t.to(torch.float64), m_s.to(torch.float64)
    pref5 = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    piv1 = torch.tensor([6], dtype=torch.int64)
    # Identical model on (32,16) and (16,32) MUST yield exact TV == 0.0 (kills left-pad lines 254 & 255!)
    for t_cap, s_cap in ((32, 16), (16, 32)):
        r_same = analyze_gdn_and_attn_at_pivots_v80(
            StatefulHybridDecoderV80(m_t, max_seq_len=t_cap),
            StatefulHybridDecoderV80(m_t, max_seq_len=s_cap),
            pref5, piv1, device=torch.device("cpu"), dtype=torch.float64,
        )
        assert abs(r_same["attn_layers"]["3"]["mean_attn_tv_distance"]) < 1e-13
    # Teacher prefix len 20 > s_max=16: kills min() common-capacity truncation at pivot_diagnostics.py:253!
    pref20 = torch.tensor([[((i % 15) + 1) for i in range(20)]], dtype=torch.int64)
    td32 = StatefulHybridDecoderV80(m_t, max_seq_len=32)
    sd16 = StatefulHybridDecoderV80(m_s, max_seq_len=16)
    r_long = analyze_gdn_and_attn_at_pivots_v80(
        td32, sd16, pref5, piv1, teacher_prefix_ids=pref20, teacher_pivot_token_id=piv1,
        device=torch.device("cpu"), dtype=torch.float64,
    )
    tc_m, sc_m = td32.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64), sd16.allocate_cache(
        1, device=torch.device("cpu"), dtype=torch.float64
    )
    td32.prefill(pref20, tc_m)
    sd16.prefill(pref5, sc_m)
    wt_ref_d: dict[int, torch.Tensor] = {}
    ws_ref_d: dict[int, torch.Tensor] = {}
    td32.step_hidden(piv1, tc_m, return_attn_weights=wt_ref_d)
    sd16.step_hidden(piv1, sc_m, return_attn_weights=ws_ref_d)
    wt32, ws32 = wt_ref_d[3].to(torch.float64), torch.nn.functional.pad(ws_ref_d[3].to(torch.float64), (0, 16))
    tv_ref = float((0.5 * (wt32 - ws32).abs().sum(dim=-1)).mean().item())
    assert float(wt32[:, :, 16:].sum().item()) > 0.05
    assert abs(r_long["attn_layers"]["3"]["mean_attn_tv_distance"] - tv_ref) < 1e-13

    # 6. R16-07: Scale-invariant Gram diagnostics across 610 orders of magnitude (1e-320..1e307)!
    gm_tiny = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1e-305, 0.0], dtype=torch.float64)))
    assert bool(gm_tiny["ok"].item()) and abs(float(gm_tiny["top1_energy_frac"].item()) - 1.0) < 1e-14
    assert int(gm_tiny["rank90"].item()) == 1 and int(gm_tiny["positive_rank"].item()) == 1
    assert abs(float(gm_tiny["leading_singular_decay"][0].item()) - 1.0) < 1e-14
    assert float(gm_tiny["leading_singular_decay"][1].item()) == 0.0
    gm_sub = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1e-320, 1e-320], dtype=torch.float64)))
    assert abs(float(gm_sub["top1_energy_frac"].item()) - 0.5) < 1e-14
    assert abs(float(gm_sub["spectral_entropy_rank"].item()) - 2.0) < 1e-14
    gm_big = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1e307, 1e307, 1e307, 1e307], dtype=torch.float64)))
    assert abs(float(gm_big["top1_energy_frac"].item()) - 0.25) < 1e-14 and int(gm_big["rank99"].item()) == 4

    # 7. R16-08: Empty-basis tensor-rank Grassmann (scalar & batched) returns exact zero angles without crashing!
    u_emp = torch.empty((4, 0), dtype=torch.float64)
    g_sc = compute_grassmann_angles_f64(u_emp, u_emp, k=2, rank_a=torch.tensor(0), rank_b=torch.tensor(0))
    assert int(g_sc["k"].item()) == 0 and bool(g_sc["ok"].item())
    assert float(g_sc["mean_cos_sq_overlap"].item()) == 0.0 and float(g_sc["median_angle_deg"].item()) == 0.0
    assert float(g_sc["min_angle_deg"].item()) == 0.0 and float(g_sc["max_angle_deg"].item()) == 0.0
    u_emp_b = torch.empty((2, 4, 0), dtype=torch.float64)
    g_bt = compute_batched_grassmann_angles_f64(u_emp_b, u_emp_b, 2, torch.tensor([0, 0]), torch.tensor([0, 0]))
    assert g_bt["k"].tolist() == [0, 0] and g_bt["ok"].tolist() == [True, True]
    assert g_bt["median_angle_deg"].tolist() == [0.0, 0.0] and g_bt["max_angle_deg"].tolist() == [0.0, 0.0]


def test_r17_01_through_07_closures_and_final_4_mutation_killers_v80() -> None:
    """Round 18 regression suite closing Astra R17-01..R17-07 and killing all 4 final + new R18 mutants."""
    from decimal import Decimal, getcontext

    from benchmarks.v7_0_transport.subquadratic_grouped_paged_v73 import (
        SubquadraticDyadicConfig,
        SubquadraticDyadicGroupedPagedAttention,
    )

    # 1. R17-01: Standalone, wrapped, and binary-op malformed fractions MUST NOT manufacture fallback gold!
    for bad_w in (
        r"{\frac{3}{4}} {5}", r"({\frac{3}{4}} {5})", r"[{\frac{3}{4}} {5}]", r"{{\frac{3}{4}} {5}}",
        r"10 * {\frac{3}{4}} {5}", r"10 * ({\frac{3}{4}} {5})", r"10 * \frac{3}{4} {5}", r"10 * (\frac{3}{4} {5})",
        r"10 * -{\frac{3}{4}} {5}", r"10 × {\frac{3}{4}} {5}", r"10 ÷ {\frac{3}{4}} {5}", r"10 ^ {\frac{3}{4}} {5}",
        r"10 / {\frac{3}{4}} {5}", r"10 + {\frac{3}{4}} {5}", r"{\frac{3}{4}} {5} {6}", r"{\frac{3}{4}} }",
        r"({\frac{3}{4}} })", r"10 * {\frac{3}{4}} }", r"{\frac{3}{4}} {5", r"({\frac{3}{4}} {5",
        r"10 * {\frac{3}{4}} {5", r"{} {5}", r"{} {5", r"10* {\frac{3}{4}} {5}", r"10 * 3 * (5 + )",
    ):
        assert _extract_fallback_numbers_v80(bad_w) == [], bad_w
        r_ex = extract_gsm8k_answer_v80("<think>" + bad_w, gold_answer="5", hit_max_tokens=True)
        assert not r_ex["correct_strict"] and not r_ex["correct_fallback"] and not r_ex["gold_in_trace"]
        assert r_ex["failure_mode"] != "pure_truncation"
    for good_w, exp_w in (
        (r"{\frac{3}{4}} {5}, 42", ["42"]), (r"({\frac{3}{4}} {5}), 42", ["42"]),
        (r"10 * {\frac{3}{4}} {5}, 42", ["42"]), (r"{\frac{3}{4}} {5, 42", ["42"]),
        ("{\\frac{3}{4}}\n{5}", ["3/4", "5"]), (r"{\frac{3}{4}} + {5}", ["3/4", "5"]),
        (r"10 * {\frac{3}{4}} + {5}", ["10", "3/4", "5"]), (r"10 * {\frac{3}{4}}", ["10", "3/4"]),
        (r"10 * (3/4)", ["10", "3/4"]), (r"10 * {3/4}", ["10", "3/4"]), (r"10 * apples", ["10"]),
        (r"{} {} 42", ["42"]), (r"{} {, 42", ["42"]), (r"{{\frac{3}{4}}}", ["3/4"]),
        (r"7, {\frac{3}{4}} {5}", ["7"]), (r"{\frac{3}{4}} }, 42", ["42"]), ("{42} + } {5}", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(good_w)] == exp_w, good_w

    # 2. R17-02 + R17-07(numeric_scanner:318,335) + esc_mask bisimulation witnesses!
    #    Kills post-walk `{` continuation (line 335) and nested mismatched-closer pop (line 318):
    assert _extract_fallback_numbers_v80("10+ -([3) {5}") == []
    assert _extract_fallback_numbers_v80("10+ -((3] 5") == []
    #    Kills dropping esc_mask conflict guard & propagation on direct/nested/unwound spans:
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(2, [10+ -{3 (4 ] [10+ -(5} 77 ] 42")] == ["77", "42"]
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(2, [10+ -{3 (4 ] [ [10+ -(5} ] 77 ] 42")] == ["77", "42"]
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(2, [10+ -{3 (4 ] [ ( [10+ -(5} ] 77 ] 42")] == [
        "77", "42",
    ]
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(2, [10+ -{3 (4 ] [ [10+ -(5} (6 ] 77 ] 42")] == [
        "6", "77", "42",
    ]
    #    Kills dropping nxt_com comma-before-sig check when rem_bad_close[top_w] > 0!
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -[1, 2 [3 (4 ] 42")] == ["2", "3", "4", "42"]
    #    True worst-case O(N) linear scaling on R17-02 counterexamples + 3-delim & esc_bomb families:
    for gen_lin in (
        lambda n: "[1+(2, " * n + "]" * n,
        lambda n: "{1+[2, " * n + "}" * n,
        lambda n: "[1+(2, 1+(3, " * n + "]" * (2 * n),
        lambda n: "{1+[2, 1+(3, " * n + "}" * n + "[1+(9, ]",
        lambda n: "1+{2, [1+(3, } " * n + "]" * n + "}" * n,
        lambda n: "{1+(2, } " * n,
    ):
        t_sm = time.process_time()
        _extract_fallback_numbers_v80(gen_lin(400))
        dt_sm = time.process_time() - t_sm
        t_lg = time.process_time()
        _extract_fallback_numbers_v80(gen_lin(3200))
        dt_lg = time.process_time() - t_lg
        assert dt_lg < 2.0 and dt_lg <= max(0.5, 16.0 * dt_sm), (dt_sm, dt_lg)

    # 3. R17-03 & R17-04: Nonuniform extreme KL near M, aggregate subnormal underflow, and tiny-x cancellation!
    class _LogitDec18:
        def __init__(self, vals: list[float]) -> None:
            self.vocab_size, self.hidden_size = len(vals), 1
            self.lm_head = torch.nn.Linear(1, len(vals), bias=False).to(torch.float64)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.tensor(vals, dtype=torch.float64).reshape(-1, 1))
            self.model = self.lm_head

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, x: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return torch.ones((int(x.shape[0]), int(x.shape[1]), 1), dtype=torch.float64)

    getcontext().prec = 425

    def _dec_kl_vec(zt_l: list[float], zs_l: list[float]) -> float:
        dt = [Decimal.from_float(x) for x in zt_l]
        ds = [Decimal.from_float(x) for x in zs_l]
        mt, ms = max(dt), max(ds)
        et = [(x - mt).exp() for x in dt]
        es = [(x - ms).exp() for x in ds]
        zt_d, zs_d = sum(et), sum(es)
        return float(
            sum(
                (e / zt_d) * ((a - mt - zt_d.ln()) - (b - ms - zs_d.ln()))
                for e, a, b in zip(et, dt, ds, strict=True)
            )
        )

    f_max = float(torch.finfo(torch.float64).max)
    sp = torch.tensor([[0, 1]], dtype=torch.int64)
    #    R17-03: All permutations & chunks of [0, 0, -10] vs [M, -M, 0] + near-M boundary & true-overflow checks!
    for zt_e, zs_e in (
        ([0.0, 0.0, -10.0], [f_max, -f_max, 0.0]),
        ([-10.0, 0.0, 0.0], [0.0, f_max, -f_max]),
        ([0.0, -10.0, 0.0], [-f_max, 0.0, f_max]),
        ([0.0, 0.0, -10.0], [f_max, -f_max, 1e297]),
        ([0.0, 0.0, -10.0], [f_max, -f_max, -1e297]),
        ([0.0, 0.0, -10.0], [f_max, -f_max, 0.5 * f_max]),
        ([0.0, 1e-10, 0.0], [f_max, -f_max, 0.0]),
        ([1e-10, 0.0, 0.0], [f_max, -f_max, 0.0]),
    ):
        ref_e = _dec_kl_vec(zt_e, zs_e)
        d_te, d_se = _LogitDec18(zt_e), _LogitDec18(zs_e)
        for c_sz in (1, 2, 3):
            kf = float(score_dual_prefix_v80(d_te, d_se, sp, vocab_chunk_size=c_sz)["kl_forward"].item())
            kr = float(score_dual_prefix_v80(d_se, d_te, sp, vocab_chunk_size=c_sz)["kl_reverse"].item())
            if math.isinf(ref_e):
                assert math.isinf(kf) and kf > 0.0 and math.isinf(kr) and kr > 0.0
            else:
                assert math.isfinite(kf) and abs(kf - ref_e) / ref_e <= 2e-15, (zt_e, zs_e, c_sz, kf, ref_e)
                assert math.isfinite(kr) and abs(kr - ref_e) / ref_e <= 2e-15, (zt_e, zs_e, c_sz, kr, ref_e)

    #    R17-04: Aggregate subnormal underflow (64 terms) + s_hi subnormal + tiny-x [0,0] vs [0,1e-16] & [0,1e-100]!
    for zt_s, zs_s, chunks in (
        ([0.0] + [-746.0] * 64, [0.0] + [-747.0] * 64, (1, 7, 32, 65)),
        ([0.0] + [-800.0] * 64, [0.0] + [-746.0] * 64, (1, 16, 65)),
        ([0.0, 0.0], [0.0, 1e-16], (1, 2)),
        ([0.0, 0.0], [0.0, 1e-100], (1, 2)),
        ([0.0, -10.0], [0.0, -10.0 + 1e-14], (1, 2)),
    ):
        ref_f, ref_r = _dec_kl_vec(zt_s, zs_s), _dec_kl_vec(zs_s, zt_s)
        d_ts, d_ss = _LogitDec18(zt_s), _LogitDec18(zs_s)
        for c_sz in chunks:
            res_s = score_dual_prefix_v80(d_ts, d_ss, sp, vocab_chunk_size=c_sz)
            gf, gr = float(res_s["kl_forward"].item()), float(res_s["kl_reverse"].item())
            assert abs(gf - ref_f) / ref_f < 1e-11, (c_sz, gf, ref_f)
            assert abs(gr - ref_r) / ref_r < 1e-11, (c_sz, gr, ref_r)

    # 4. R17-05, R17-06, & R17-07(subspace_geometry:113): Exact threshold ranks, 5e-324..M Gram prescaling, & sqrt sv!
    for ev_in, exp_t1, exp_r90, exp_r95, exp_r99 in (
        ([9.0, 1.0], 0.9, 1, 2, 2),
        ([19.0, 1.0], 0.95, 1, 1, 2),
        ([99.0, 1.0], 0.99, 1, 1, 1),
        ([9.0 / 16.0, 1.0 / 16.0], 0.9, 1, 2, 2),
        ([19.0 / 32.0, 1.0 / 32.0], 0.95, 1, 1, 2),
        ([99.0 / 128.0, 1.0 / 128.0], 0.99, 1, 1, 1),
        ([0.9, 0.1], 0.9, 2, 2, 2),
        ([0.95, 0.05], 0.95, 1, 2, 2),
        ([0.99, 0.01], 0.99, 1, 1, 2),
        ([9e-320, 1e-320], 0.9, 1, 2, 2),
        ([9.0 * (2.0**1000), 1.0 * (2.0**1000)], 0.9, 1, 2, 2),
        ([9e306, 1e306], 0.9, 2, 2, 2),
        ([1.0] * 10, 0.1, 9, 10, 10),
        ([1.0] * 20, 0.05, 18, 19, 20),
        ([1e308, 0.0], 1.0, 1, 1, 1),
        ([f_max, 0.0], 1.0, 1, 1, 1),
        ([5e-324, 0.0], 1.0, 1, 1, 1),
    ):
        gm = compute_gram_rank_metrics_f64(torch.diag(torch.tensor(ev_in, dtype=torch.float64)))
        assert bool(gm["ok"].item()), ev_in
        assert abs(float(gm["top1_energy_frac"].item()) - exp_t1) < 1e-15, (ev_in, gm["top1_energy_frac"])
        assert (int(gm["rank90"].item()), int(gm["rank95"].item()), int(gm["rank99"].item())) == (
            exp_r90, exp_r95, exp_r99,
        ), ev_in
    gm_dense_big = compute_gram_rank_metrics_f64(
        torch.tensor([[0.5 * f_max, 0.5 * f_max], [0.5 * f_max, 0.5 * f_max]], dtype=torch.float64)
    )
    assert bool(gm_dense_big["ok"].item()) and float(gm_dense_big["top1_energy_frac"].item()) == 1.0
    assert int(gm_dense_big["rank90"].item()) == 1
    gm_inf = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([float("inf"), 0.0], dtype=torch.float64)))
    assert not bool(gm_inf["ok"].item())
    #    R17-07(subspace_geometry:113): kills mutating sqrt -> square or identity on leading_singular_decay!
    gm_sv = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1.0, 0.25], dtype=torch.float64)))
    assert abs(float(gm_sv["leading_singular_decay"][0].item()) - 1.0) < 1e-14
    assert abs(float(gm_sv["leading_singular_decay"][1].item()) - 0.5) < 1e-14

    # 5. R17-07(dyadic_ops:123): Key-compaction killer — poisoned invalid-slot K MUST NOT shift onto valid slot!
    for mode in ("static_dyadic", "beam_dyadic"):
        cfg_k = SubquadraticDyadicConfig(
            page_size=4, window_size=4, sink_tokens=2,
            num_dir_inv=0, num_dir_full=0, use_centered_outlier=False,
            rotary_dim=4, routing_mode=mode, beam_width=(2 if mode == "beam_dyadic" else 0),
        )
        dy_k = SubquadraticDyadicGroupedPagedAttention(num_q_heads=4, num_kv_heads=2, head_dim=8, cfg=cfg_k).to(
            torch.float64
        )
        q_k = torch.ones(1, 1, 4, 8, dtype=torch.float64)
        k_k = torch.zeros(1, 2, 24, 8, dtype=torch.float64)
        v_k = torch.zeros(1, 2, 24, 8, dtype=torch.float64)
        k_k[:, :, 4, :] = 100.0  # poisoned key in INVALID slot 4!
        v_k[:, :, 5, :] = 1.0    # valid slot 5 shifts into compacted slot 4; must keep its OWN k=0.0, NOT k=100!
        vis_k = torch.ones(1, 24, dtype=torch.bool)
        vis_k[:, 4] = False
        pos23 = torch.tensor([23], dtype=torch.long)
        for ret_w in (True, False):
            res_k = run_dyadic_step_v80(dy_k, q_k, k_k, v_k, pos23, kv_vis=vis_k, return_attn_weights=ret_w)
            out_k = res_k[0] if ret_w else res_k
            assert abs(float(out_k.mean().item()) - (1.0 / 23.0)) < 1e-12, (mode, ret_w, out_k)
            if ret_w:
                aw_k = res_k[1]
                assert float(aw_k[:, :, 4].abs().max()) == 0.0
                assert abs(float(aw_k[:, :, 5].mean().item()) - (1.0 / 23.0)) < 1e-12


def test_r18_01_through_10_closures_and_mutation_killers_v80() -> None:
    """Round 19 regression suite closing Astra R18-01..R18-10 and killing all 6 R18-10 + new R19 mutants."""
    import random
    from decimal import Decimal, getcontext
    from fractions import Fraction

    from chord_v80.reasoning_anatomy.numeric_scanner import (
        _CLOSE_DELIMS_V80,
        _LINE_BREAKS_V80,
        _OPEN_TO_CLOSE_V80,
        _build_delim_tables_v80,
        _consume_malformed_operand_v80,
        _is_horiz_space_v80,
        _needs_rhs_consume_v80,
        _scan_slash_tokens_v80,
    )

    # 1. R18-01: Brace juxtaposition after ANY closing delimiter )]} MUST poison both spans!
    for bad_jux in (
        r"({\frac{3}{4}}) {5}", r"[{\frac{3}{4}}] {5}", "(4) {5}", "[4] {5}", "(4) {5} {6}", "(4) {5",
        "(4) }", "() {5}", "(4) {}", "10 * (4) {5}", "10 + (4) {5}", "10 * (4) }", "{4}} {5}",
        "(4) {5} * (6 + )", "10 * (4) {5} * (6 + )", "((4) {5}) * (6 + )", "10+ -(3 + ) {5}",
    ):
        assert _extract_fallback_numbers_v80(bad_jux) == [], bad_jux
        r_ex = extract_gsm8k_answer_v80("<think>" + bad_jux, gold_answer="5", hit_max_tokens=True)
        assert not r_ex["correct_strict"] and not r_ex["correct_fallback"] and not r_ex["gold_in_trace"]
        assert r_ex["failure_mode"] != "pure_truncation"
    assert [v for _, v in _extract_fallback_numbers_v80(r"({\frac{3}{4}}) {5}, 42")] == ["42"]
    assert [v for _, v in _extract_fallback_numbers_v80("10+ -(3 + ) {5}, 42")] == ["42"]
    assert [v for _, v in _extract_fallback_numbers_v80(r"({\frac{3}{4}}) + {5}")] == ["3/4", "5"]
    assert [v for _, v in _extract_fallback_numbers_v80("({\\frac{3}{4}})\n{5}")] == ["3/4", "5"]
    assert [v for _, v in _extract_fallback_numbers_v80("(4) (5)")] == ["4", "5"]
    assert [v for _, v in _extract_fallback_numbers_v80("10 + -(3] {5}")] == ["5"]
    assert [v for _, v in _extract_fallback_numbers_v80("(4)] {5}")] == ["4", "5"]

    # 2. R18-02: Right-hand malformed operand propagation across grouped LHS for ALL binary operators!
    for bad_grp in (
        "(4) * (5 + )", "10 * (4) * (5 + )", "(4) × (5 + )", "(4) ÷ (5 + )", "(4) ^ (5 + )", "(4) / (5 + )",
        "(4) + (5 + )", "(4) - (5 + )", "10 + (4) + (5 + )", "(4) / -$ 5", "(4) / 5+", "(4) / 5 + (6 + )",
        "(4) / / 5", "(4) / 5/0", "10 * (4) / 5/0", r"(4) / \frac{3}{}", r"(4) / \frac{3}{4} {5}",
        "(4) * 5 * (6 + )", "(4) + 5 + (6 + )", "(4) * (5) * (6 + )", "10 + (4) * (5) * (6 + )",
        "(1 + 2) * (5 + )", "10 + (1 + 2) * (5 + )", "10 * ((2) * (5 + ))", "(-(4)) * (5 + )",
        "(a + 4) * (5 + )", "(4) + -- 5", "(4) + --5", "(4) * - 5", "(4) * -(5 + )",
    ):
        assert _extract_fallback_numbers_v80(bad_grp) == [], bad_grp
        for g_s in ("4", "10"):
            r_g = extract_gsm8k_answer_v80("<think>" + bad_grp, gold_answer=g_s, hit_max_tokens=True)
            assert not r_g["correct_fallback"] and not r_g["gold_in_trace"], (bad_grp, g_s)
    assert [v for _, v in _extract_fallback_numbers_v80("(4) * (5 + ), 42")] == ["42"]
    for good_g, exp_g in (
        ("(4) / 5", ["4", "5"]), ("(4)/5", ["4", "5"]), ("(4) / (5)", ["4", "5"]),
        ("((4) + 2) / 5", ["4", "2", "5"]), ("10 * (4) / 5", ["10", "4", "5"]),
        ("10 + -(1 + (4) / 5)", ["10", "1", "4", "5"]), (r"(4) / \frac{3}{4}", ["4", "3/4"]),
        ("(4) - -5", ["4", "-5"]), ("(4) - -(5)", ["4", "5"]), ("(4) + 5", ["4", "5"]),
        ("(4) - 5", ["4", "5"]), ("(4) * (5)", ["4", "5"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(good_g)] == exp_g, good_g

    # 3. R18-03: Worst-case O(N) scaling on alternating mismatched closers + EOF boundary + oracle bisimulation!
    assert _extract_fallback_numbers_v80("10+ -( [ } 10+ -( [ }") == []
    assert _extract_fallback_numbers_v80("10+ -(10+ -((1)") == []
    for gen_r18 in (
        lambda n: "{-(, " * n + "}(" * n,
        lambda n: "{-(, " * n + "}(" * n + "(" * n,
        lambda n: "{-[, -(, " * n + "}(" * n + "](" * n,
        lambda n: "{-[, " * n + "(}) " * n + "]",
    ):
        t_sm = time.process_time()
        _extract_fallback_numbers_v80(gen_r18(500))
        dt_sm = time.process_time() - t_sm
        t_lg = time.process_time()
        _extract_fallback_numbers_v80(gen_r18(4000))
        dt_lg = time.process_time() - t_lg
        assert dt_lg < 2.0 and dt_lg <= max(0.5, 20.0 * dt_sm), (dt_sm, dt_lg)

    def _oracle_consume(
        norm_txt: str, tokens: list[tuple[int, str, bool, int, str]], idx: int, cur_pos: int,
        rem_bad_close: dict[str, list[int]], pos_to_tok: list[int],
    ) -> int:
        n_toks, n_txt = len(tokens), len(norm_txt)
        while idx < n_toks:
            while cur_pos < n_txt and _is_horiz_space_v80(norm_txt[cur_pos]):
                cur_pos += 1
            if cur_pos < n_txt and norm_txt[cur_pos] in _OPEN_TO_CLOSE_V80:
                want = _OPEN_TO_CLOSE_V80[norm_txt[cur_pos]]
                st_o: list[list[Any]] = [[cur_pos, want, -1]]
                cnt_o = {")": 0, "]": 0, "}": 0}
                cnt_o[want], cur_pos = 1, cur_pos + 1
                while cur_pos < n_txt and st_o:
                    gc = norm_txt[cur_pos]
                    if gc in _LINE_BREAKS_V80:
                        break
                    if (
                        gc == "," and st_o[-1][2] < 0 and cur_pos + 1 < n_txt
                        and _is_horiz_space_v80(norm_txt[cur_pos + 1])
                    ):
                        st_o[-1][2] = cur_pos
                    if gc in _OPEN_TO_CLOSE_V80:
                        nw = _OPEN_TO_CLOSE_V80[gc]
                        cnt_o[nw] += 1
                        st_o.append([cur_pos, nw, -1])
                    elif gc in _CLOSE_DELIMS_V80:
                        tw = str(st_o[-1][1])
                        if gc == tw:
                            st_o.pop()
                            cnt_o[tw] -= 1
                        elif rem_bad_close[tw][cur_pos] == 0:
                            if cnt_o[gc] > 0:
                                while st_o[-1][1] != gc:
                                    cnt_o[str(st_o.pop()[1])] -= 1
                                cnt_o[str(st_o.pop()[1])] -= 1
                            elif len(st_o) == 1:
                                cur_pos += 1
                                break
                            else:
                                cnt_o[str(st_o.pop()[1])] -= 1
                    cur_pos += 1
                if st_o:
                    cur_pos = int(st_o[0][2]) if int(st_o[0][2]) >= 0 else cur_pos
                idx = max(idx, pos_to_tok[min(cur_pos, n_txt)])
                if not st_o:
                    sp_c = cur_pos
                    while sp_c < n_txt and _is_horiz_space_v80(norm_txt[sp_c]):
                        sp_c += 1
                    if sp_c < n_txt and norm_txt[sp_c] == "{":
                        cur_pos = sp_c
                        continue
                break
            if tokens[idx][0] != cur_pos:
                break
            _, sk_tok, _, cur_pos, _ = tokens[idx]
            idx += 1
            if not _needs_rhs_consume_v80(sk_tok):
                break
        return idx

    rng_f = random.Random(20261223)
    alph_f = ["(", ")", "[", "]", "{", "}", ", ", " ", "1", "2", "+", "-", "\n", "{-(, ", "}(", "](", "{-[, "]
    edge_samples = [
        "([ , ][[2}, 2, 2{- ){]\n3-, (}{, 3{, \n",
        "{-(, {-(, }({-(, }(",
        "{-[, -(, " * 6 + "}(" * 6 + "](" * 6,
    ]
    for t_i in range(200):
        s_f = edge_samples[t_i] if t_i < len(edge_samples) else "".join(rng_f.choices(alph_f, k=rng_f.randint(8, 28)))
        toks_f = _scan_slash_tokens_v80(s_f)
        if not toks_f:
            continue
        mc_f, _, _, _, p2t_f, _, rbc_f, nsig_f, nany_f, ncom_f, _ = _build_delim_tables_v80(s_f, toks_f)
        se_f = {op: cl + 1 for op, cl in mc_f.items()}
        isp_f = {op: (cl + 1, 0) for op, cl in mc_f.items()}
        sk_f: list[dict[int, tuple[int, int, int]]] = [{} for _ in range(24)]
        ef_f: dict[int, tuple[int, int]] = {}
        uc_f: dict[int, int] = {}
        for pos_f, ch_f in enumerate(s_f):
            if ch_f in _OPEN_TO_CLOSE_V80:
                i0_f = p2t_f[pos_f + 1]
                got_f = _consume_malformed_operand_v80(
                    s_f, toks_f, i0_f, pos_f, rbc_f, p2t_f, se_f, isp_f, sk_f, ef_f, uc_f, nsig_f, nany_f, ncom_f
                )
                exp_f = _oracle_consume(s_f, toks_f, i0_f, pos_f, rbc_f, p2t_f)
                assert got_f == exp_f, (t_i, pos_f, s_f, got_f, exp_f)

    # 4. R18-04..R18-07 & R18-10(fcd_locator:92): Near-M overflow split, tiny-dz, subnormal Bregman, 0.05 Horner!
    class _LogitDec19:
        def __init__(self, vals: list[float]) -> None:
            self.vocab_size, self.hidden_size = len(vals), 1
            self.lm_head = torch.nn.Linear(1, len(vals), bias=False).to(torch.float64)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.tensor(vals, dtype=torch.float64).reshape(-1, 1))
            self.model = self.lm_head

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, x: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return torch.ones((int(x.shape[0]), int(x.shape[1]), 1), dtype=torch.float64)

    getcontext().prec = 425

    def _dec_kl19(zt_l: list[float], zs_l: list[float]) -> float:
        dt = [Decimal.from_float(x) for x in zt_l]
        ds = [Decimal.from_float(x) for x in zs_l]
        mt, ms = max(dt), max(ds)
        et, es = [(x - mt).exp() for x in dt], [(x - ms).exp() for x in ds]
        zt_d, zs_d = sum(et), sum(es)
        return float(
            sum(
                (e / zt_d) * ((a - mt - zt_d.ln()) - (b - ms - zs_d.ln()))
                for e, a, b in zip(et, dt, ds, strict=True)
            )
        )

    f_max = float(torch.finfo(torch.float64).max)
    sp = torch.tensor([[0, 1]], dtype=torch.int64)
    for zt_m, zs_m, chunks_m in (
        ([0.0] * 4, [-f_max, -1e292, -1e292, f_max], (1, 2, 3, 4)),
        ([0.0] * 4, [-f_max, -2e292, -2e292, f_max], (1, 2, 3, 4)),
        ([0.0, 1e-16], [f_max, -f_max], (1, 2)),
        ([0.0, 1.2e-16], [f_max, -f_max], (1, 2)),
        ([0.0] * 4, [0.5 * f_max, -0.5 * f_max - math.ulp(f_max), f_max, -f_max], (1, 2, 4)),
        ([0.0] * 4, [0.5 * f_max, -0.5 * f_max - 2e292, -0.5 * f_max - 2e292, f_max], (1, 2, 4)),
        ([0.0] * 8, [-0.5 * f_max, -1.5e292, -1.5e292, -1.5e292, -1.5e292, 0.5 * f_max, -f_max, f_max], (1, 2, 4, 8)),
        ([0.0] * 26, [-0.5 * f_max] * 4 + [-1.9e292] * 16 + [0.5 * f_max] * 4 + [-f_max, f_max], (1, 2, 4, 8)),
        ([0.0] * 4, [-0.01 * f_max, -f_max, -f_max, -f_max], (1, 2, 4)),
        ([0.0, 0.0], [-0.8 * f_max, -f_max], (1, 2)),
        ([0.0, 0.0], [0.6 * f_max, -f_max], (1, 2)),
        ([0.0, 0.0], [0.5 * f_max, -f_max], (1, 2)),
    ):
        ref_m = _dec_kl19(zt_m, zs_m)
        d_tm, d_sm = _LogitDec19(zt_m), _LogitDec19(zs_m)
        for c_sz in chunks_m:
            kf = float(score_dual_prefix_v80(d_tm, d_sm, sp, vocab_chunk_size=c_sz)["kl_forward"].item())
            kr = float(score_dual_prefix_v80(d_sm, d_tm, sp, vocab_chunk_size=c_sz)["kl_reverse"].item())
            if math.isinf(ref_m):
                assert math.isinf(kf) and kf > 0.0 and math.isinf(kr) and kr > 0.0, (zt_m, zs_m, c_sz, kf, kr)
            else:
                assert math.isfinite(kf) and abs(kf - ref_m) / ref_m <= 2e-15, (zt_m, zs_m, c_sz, kf, ref_m)
                assert math.isfinite(kr) and abs(kr - ref_m) / ref_m <= 2e-15, (zt_m, zs_m, c_sz, kr, ref_m)

    # R18-05 & R18-07: Tiny logit deltas + Bregman 0.05 Horner accuracy + shift-invariance control!
    for zt_s, zs_s, chunks_s in (
        ([1.0, 0.0], [1.0, 1e-17], (1, 2)),
        ([1.0, 0.0, 0.0], [1.0, 1e-17, -1e-17], (1, 2, 3)),
        ([1.0, 0.0], [1.0 + 1e-16, 1e-17], (1, 2)),
        ([0.0, 0.0], [0.0, 1.9999999e-7], (1, 2)),
        ([0.0, 0.0], [0.0, 2.0000001e-7], (1, 2)),
        ([0.0, 0.0], [0.0, 0.049], (1, 2)),
        ([0.0, 0.0], [0.0, 0.051], (1, 2)),
    ):
        ref_f, ref_r = _dec_kl19(zt_s, zs_s), _dec_kl19(zs_s, zt_s)
        d_ts, d_ss = _LogitDec19(zt_s), _LogitDec19(zs_s)
        for c_sz in chunks_s:
            rs = score_dual_prefix_v80(d_ts, d_ss, sp, vocab_chunk_size=c_sz)
            gf, gr = float(rs["kl_forward"].item()), float(rs["kl_reverse"].item())
            assert abs(gf - ref_f) / ref_f < 1e-12, (zt_s, zs_s, c_sz, gf, ref_f)
            assert abs(gr - ref_r) / ref_r < 1e-12, (zt_s, zs_s, c_sz, gr, ref_r)
    rs_sh = score_dual_prefix_v80(_LogitDec19([1e10, 0.0]), _LogitDec19([0.0, -1e10]), sp, vocab_chunk_size=1)
    assert float(rs_sh["kl_forward"].item()) == 0.0 and float(rs_sh["kl_reverse"].item()) == 0.0

    # R18-06: Tiny Bregman 2^600 subnormal aggregation!
    for zt_u, zs_u, chunks_u in (
        ([0.0] * 8, [0.0] * 4 + [1e-161] * 4, (1, 2, 4, 8)),
        ([0.0, 0.0], [0.0, 5e-162], (1, 2)),
    ):
        ref_uf = _dec_kl19(zt_u, zs_u)
        d_tu, d_su = _LogitDec19(zt_u), _LogitDec19(zs_u)
        seen_uf: list[float] = []
        for c_sz in chunks_u:
            ru = score_dual_prefix_v80(d_tu, d_su, sp, vocab_chunk_size=c_sz)
            gf, gr = float(ru["kl_forward"].item()), float(ru["kl_reverse"].item())
            assert gf > 0.0 and gr > 0.0 and abs(gf - ref_uf) <= 5e-324 and abs(gr - ref_uf) <= 5e-324
            seen_uf.append(gf)
        assert all(v == seen_uf[0] for v in seen_uf), seen_uf

    # 5. R18-08, R18-09, & R18-10(subspace_geometry:93,95,96,130): 106-bit ranks, pre-scale sym, & 4 killers!
    for ev_r in (
        [50.0, 40.0, 5.0, 4.0, math.nextafter(1.0, math.inf)],
        [9.0, math.nextafter(1.0, math.inf)],
        [math.nextafter(15.0, math.inf), (10.0 * math.nextafter(15.0, math.inf)) / 90.0],
        [9.0, 1.0],
        [math.nextafter(90.0, -math.inf)] + [1.0] * 10,
        [90.0] + [1.0] * 9 + [math.nextafter(1.0, math.inf)],
        [90.0, 10.0] + [1e-16] * 10,
        [23.25, 0.5, 0.5, math.nextafter(0.5, -math.inf), 0.25],
        [0.9, 0.1],
        [0.95, 0.05],
        [0.99, 0.01],
    ):
        fr = [Fraction(x) for x in sorted(ev_r, reverse=True)]
        tot_f = sum(fr)
        exp_rks = tuple(
            next(k for k in range(1, len(fr) + 1) if 100 * sum(fr[:k]) >= pct * tot_f) for pct in (90, 95, 99)
        )
        gm_r = compute_gram_rank_metrics_f64(torch.diag(torch.tensor(ev_r, dtype=torch.float64)))
        assert (int(gm_r["rank90"].item()), int(gm_r["rank95"].item()), int(gm_r["rank99"].item())) == exp_rks, ev_r
    gm_0 = compute_gram_rank_metrics_f64(torch.zeros((0, 0), dtype=torch.float64))
    assert (int(gm_0["positive_rank"].item()), int(gm_0["rank90"].item())) == (0, 0)

    # R18-09: Huge antisymmetric off-diagonals + huge same-sign + extreme dynamic range [1.0, 5e-324]!
    gm_asym = compute_gram_rank_metrics_f64(torch.tensor([[1e-100, f_max], [-f_max, 1e-100]], dtype=torch.float64))
    assert bool(gm_asym["ok"].item()) and int(gm_asym["positive_rank"].item()) == 2
    assert all(abs(float(e) - 1e-100) / 1e-100 < 1e-12 for e in gm_asym["evals"])
    gm_ss = compute_gram_rank_metrics_f64(torch.tensor([[1.0, -f_max], [-f_max, 1.0]], dtype=torch.float64))
    assert bool(gm_ss["ok"].item()) and abs(float(gm_ss["evals"][0].item()) - f_max) / f_max < 1e-14
    gm_sub = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1.0, 5e-324], dtype=torch.float64)))
    assert float(gm_sub["evals"][0].item()) == 1.0 and float(gm_sub["evals"][1].item()) == 5e-324
    assert abs(float(gm_sub["leading_singular_decay"][1].item()) - math.sqrt(5e-324)) / math.sqrt(5e-324) < 1e-14

    # R18-10(subspace_geometry:93,95,96,130): Exact eigenvalue scale, restore, clamp_min(0), & top16_energy_frac!
    gm_91 = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([9.0, 1.0], dtype=torch.float64)))
    assert [float(e) for e in gm_91["evals"]] == [9.0, 1.0]
    assert abs(float(gm_91["top16_energy_frac"].item()) - 1.0) < 1e-15
    gm_big = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1e308, 0.0], dtype=torch.float64)))
    assert abs(float(gm_big["evals"][0].item()) - 1e308) / 1e308 < 1e-14 and float(gm_big["evals"][1].item()) == 0.0
    gm_tiny = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([9e-320, 1e-320], dtype=torch.float64)))
    assert abs(float(gm_tiny["evals"][0].item()) - 9e-320) / 9e-320 < 1e-12
    assert abs(float(gm_tiny["evals"][1].item()) - 1e-320) / 1e-320 < 1e-12
    gm_neg = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64)))
    assert int(gm_neg["positive_rank"].item()) == 1 and int(gm_neg["rank90"].item()) == 1
    assert float(gm_neg["top1_energy_frac"].item()) == 1.0 and [float(e) for e in gm_neg["evals"]] == [1.0, -1.0]
    gm_3 = compute_gram_rank_metrics_f64(torch.diag(torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)))
    assert abs(float(gm_3["top16_energy_frac"].item()) - 1.0) < 1e-14


def test_r19_01_through_07_closures_and_mutation_killers_v80() -> None:
    """Round 20 regression suite closing Astra R19-01..R19-07 and killing all new R20 & real-domain mutants."""
    from decimal import Decimal, getcontext

    from benchmarks.v7_0_transport.subquadratic_grouped_paged_v73 import (
        SubquadraticDyadicConfig,
        SubquadraticDyadicGroupedPagedAttention,
    )

    # 1. R19-01 & R19-06: Attached-sign malformed operands, dangling group binary ops, & R19-06 mutation killer!
    for bad_s in (
        "(4) +5/0", r"(4) +\frac{3}{}", "(4) / / (5)", "(4) *", "(4) *)", "(4) /", "(4) + 5/0",
        r"(4) + \frac{3}{}", "(4) -5/0", r"(4) -\frac{3}{}", "(4) +5 * (6 + )", "(4) * * (5)",
        "(4) +", "(4) -", "10 * (4) +5/0", "10 * (4) *", "10 * (4) /", "10 +5/0",
        r"10 +\frac{3}{}", "10 * ((4) + (5) / - 6)",
    ):
        assert _extract_fallback_numbers_v80(bad_s) == [], bad_s
    r_p1 = extract_gsm8k_answer_v80("<think>(4) +5/0", gold_answer="4", hit_max_tokens=True)
    assert not r_p1["correct_fallback"] and not r_p1["gold_in_trace"] and r_p1["failure_mode"] != "pure_truncation"
    r_p6 = extract_gsm8k_answer_v80("<think>10 * ((4) + (5) / - 6)", gold_answer="10", hit_max_tokens=True)
    assert not r_p6["correct_fallback"] and not r_p6["gold_in_trace"] and r_p6["failure_mode"] != "pure_truncation"
    for rec_s, exp_r in (
        ("(4) *, 42", ["42"]), ("(4) /, 42", ["42"]), ("(4) *\n42", ["42"]), ("(4) +, 42", ["42"]),
        ("(4) - next", ["4"]), ("(4) +5", ["4", "5"]), ("10 +5", ["10", "5"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(rec_s)] == exp_r, rec_s

    # 2. R19-02: Valid whitespace-variant arithmetic & paired LaTeX $...$ / $$...$$ math (incl. archived gsm8k_test_22)!
    for ok_s, exp_ok in (
        ("10 + (4 +5)", ["10", "4", "5"]), ("10 + (4+5)", ["10", "4", "5"]), ("10 + (4 + 5)", ["10", "4", "5"]),
        (r"10 + (4 +\frac{3}{4})", ["10", "4", "3/4"]), ("10 + ((4) +5)", ["10", "4", "5"]),
        ("10 + (4% -2)", ["10", "4", "-2"]), ("$3 + 4 = 7$", ["3", "4", "7"]), (r"$\frac{3}{4}$", ["3/4"]),
        (r"$$\frac{3}{4}$$", ["3/4"]), ("$$3 + 4 = 7$$", ["3", "4", "7"]),
        ("Does the math hold? $3 + 4 = 7$. Yes.", ["3", "4", "7"]), ("$5 and $10", ["5", "10"]),
        (r"$5 and $\frac{3}{4}$", ["5", "3/4"]), ("$5$ and $10$", ["5", "10"]),
        (r"\$5 and $3 + 4 = 7$", ["5", "3", "4", "7"]), (r"$3 + \$ + 4$", ["3", "4"]),
        ("$5\n$10$", ["5", "10"]), ("$5\n1$", ["5"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_s)] == exp_ok, ok_s
    r_arch = extract_gsm8k_answer_v80(
        "<think>   Does the math hold? $3 + 4 = 7$. Yes.\n    *   Is it concise? Yes.",
        gold_answer="7", hit_max_tokens=True,
    )
    assert r_arch["fallback_pred"] == "7" and r_arch["correct_fallback"] and r_arch["gold_in_trace"]
    assert r_arch["failure_mode"] == "pure_truncation"
    assert normalize_numeric_answer_v80(r"$\frac{3}{4}$") == "3/4" and normalize_numeric_answer_v80("$7$") == "7"
    assert normalize_numeric_answer_v80("$$5") is None and normalize_numeric_answer_v80("1$") is None
    for bad_cur in (
        "1$", "1$2", "$$5", "$$50", "$-$50", "1$- 2", "10+ $$3", "10 + -3 / -$ 5",
        r"10 + -\frac{3}{4}$", r"$\frac{3}{4}5$", "10 + (4 5)", "10 + (4 +5/0)", "$$$", "$$$5$",
    ):
        assert _extract_fallback_numbers_v80(bad_cur) == [], bad_cur

    # 3. R19-03 & R19-07: Exact integer SPD Gram ranks across 4 dtypes + 4x4/5x5 + non-tie control + eye(20) top-16!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for mat, exp_rk in (
            ([[82.0, 24.0], [24.0, 18.0]], (1, 2, 2)),
            ([[86.0, 27.0], [27.0, 14.0]], (1, 1, 2)),
            ([[50.0, 49.0], [49.0, 50.0]], (1, 1, 1)),
        ):
            gm = compute_gram_rank_metrics_f64(torch.tensor(mat, dtype=dt))
            got_rk = (int(gm["rank90"].item()), int(gm["rank95"].item()), int(gm["rank99"].item()))
            assert got_rk == exp_rk and bool(gm["ok"].item()), (dt, mat, got_rk, exp_rk)
    u5 = torch.ones(5, dtype=torch.float64) / math.sqrt(5.0)
    h5 = torch.eye(5, dtype=torch.float64) - 2.0 * torch.outer(u5, u5)
    g5 = torch.round(h5 @ torch.diag(torch.tensor([50.0, 40.0, 5.0, 4.0, 1.0], dtype=torch.float64) * 25.0) @ h5)
    gm5 = compute_gram_rank_metrics_f64(g5)
    assert (int(gm5["rank90"].item()), int(gm5["rank95"].item()), int(gm5["rank99"].item())) == (2, 3, 4)
    h4 = 0.5 * torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float64)
    gm4 = compute_gram_rank_metrics_f64(h4 @ torch.diag(torch.tensor([90.0, 5.0, 4.0, 1.0], dtype=torch.float64)) @ h4)
    assert (int(gm4["rank90"].item()), int(gm4["rank95"].item()), int(gm4["rank99"].item())) == (1, 2, 3)
    q2 = torch.tensor([[0.6, 0.8], [0.8, -0.6]], dtype=torch.float64)
    g2_nt = q2 @ torch.diag(torch.tensor([90.0, 10.0 + 1e-9], dtype=torch.float64)) @ q2.t()
    assert int(compute_gram_rank_metrics_f64(g2_nt)["rank90"].item()) == 2
    gm20 = compute_gram_rank_metrics_f64(torch.eye(20, dtype=torch.float64))
    assert abs(float(gm20["top16_energy_frac"].item()) - 0.80) < 1e-14
    assert int(gm20["leading_singular_decay"].numel()) == 16

    # 4. R19-04: Future nonfinite K/V isolation in run_dyadic_step_v80 when kv_vis=None (4 dtypes x 2 modes x 2 rw)!
    for mode in ("static_dyadic", "beam_dyadic"):
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            cfg_d = SubquadraticDyadicConfig(
                page_size=4, window_size=4, sink_tokens=2, num_dir_inv=0, num_dir_full=0,
                use_centered_outlier=False, rotary_dim=4, routing_mode=mode,
                beam_width=(2 if mode == "beam_dyadic" else 0),
            )
            dy_d = SubquadraticDyadicGroupedPagedAttention(num_q_heads=4, num_kv_heads=2, head_dim=8, cfg=cfg_d).to(dt)
            q_d = torch.ones(1, 1, 4, 8, dtype=dt)
            k_d = torch.zeros(1, 2, 24, 8, dtype=dt)
            v_d = torch.ones(1, 2, 24, 8, dtype=dt)
            v_d[:, :, 23, :] = float("nan")
            k_d[:, :, 23, :] = float("nan")
            pos15 = torch.tensor([15], dtype=torch.long)
            for rw in (False, True):
                res_d = run_dyadic_step_v80(dy_d, q_d, k_d, v_d, pos15, kv_vis=None, return_attn_weights=rw)
                out_d = res_d[0] if rw else res_d
                assert torch.isfinite(out_d).all(), (mode, dt, rw, out_d)
                assert float((out_d.to(torch.float64) - 1.0).abs().max()) < 1e-2, (mode, dt, rw, out_d)
                if rw:
                    assert float(res_d[1][:, :, 16:].abs().max()) == 0.0

    # 5. R19-05: Shift-invariant normal-range KL via Knuth TwoDiff (2-tok & 4-tok, chunks 1..4)!
    class _LogitDec20:
        def __init__(self, vals: list[float]) -> None:
            self.vocab_size, self.hidden_size = len(vals), 1
            self.lm_head = torch.nn.Linear(1, len(vals), bias=False).to(torch.float64)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.tensor(vals, dtype=torch.float64).reshape(-1, 1))
            self.model = self.lm_head

        def allocate_cache(self, bsz: int, *, device: torch.device, dtype: torch.dtype) -> None:
            return None

        def prefill(self, x: torch.Tensor, cache: Any, *, attention_mask: Any = None) -> torch.Tensor:
            return torch.ones((int(x.shape[0]), int(x.shape[1]), 1), dtype=torch.float64)

    getcontext().prec = 100

    def _dec_kl20(zt_l: list[float], zs_l: list[float]) -> float:
        dt = [Decimal.from_float(x) for x in zt_l]
        ds = [Decimal.from_float(x) for x in zs_l]
        mt, ms = max(dt), max(ds)
        et, es = [(x - mt).exp() for x in dt], [(x - ms).exp() for x in ds]
        ztd, zsd = sum(et), sum(es)
        return float(
            sum((e / ztd) * ((a - mt - ztd.ln()) - (b - ms - zsd.ln())) for e, a, b in zip(et, dt, ds, strict=True))
        )

    sp = torch.tensor([[0, 1]], dtype=torch.int64)
    for eps_d in (2e-12, 1e-9, 1e-7, 1e-5):
        zt_2 = [5.0, eps_d]
        ref_2f, ref_2r = _dec_kl20(zt_2, [5.0, 0.0]), _dec_kl20([5.0, 0.0], zt_2)
        r_b = score_dual_prefix_v80(_LogitDec20(zt_2), _LogitDec20([5.0, 0.0]), sp, vocab_chunk_size=1)
        base_f, base_r = float(r_b["kl_forward"].item()), float(r_b["kl_reverse"].item())
        for sh in (0.0, 5.0, 100.0, -100.0):
            zs_2 = [5.0 + sh, sh]
            for c_sz in (1, 2):
                rs = score_dual_prefix_v80(_LogitDec20(zt_2), _LogitDec20(zs_2), sp, vocab_chunk_size=c_sz)
                kf, kr = float(rs["kl_forward"].item()), float(rs["kl_reverse"].item())
                assert abs(kf - ref_2f) / ref_2f < 1e-11 and abs(kr - ref_2r) / ref_2r < 1e-11
                assert kf == base_f and kr == base_r, (eps_d, sh, c_sz, kf, base_f, kr, base_r)
    zt_4 = [5.0, 2e-12, 1.0, 0.0]
    ref_4f, ref_4r = _dec_kl20(zt_4, [5.0, 0.0, 1.0, 0.0]), _dec_kl20([5.0, 0.0, 1.0, 0.0], zt_4)
    for c_sz in (1, 2, 3, 4):
        r4_0 = score_dual_prefix_v80(_LogitDec20(zt_4), _LogitDec20([5.0, 0.0, 1.0, 0.0]), sp, vocab_chunk_size=c_sz)
        r4_5 = score_dual_prefix_v80(_LogitDec20(zt_4), _LogitDec20([10.0, 5.0, 6.0, 5.0]), sp, vocab_chunk_size=c_sz)
        kf4, kr4 = float(r4_5["kl_forward"].item()), float(r4_5["kl_reverse"].item())
        assert kf4 == float(r4_0["kl_forward"].item()) and kr4 == float(r4_0["kl_reverse"].item())
        assert abs(kf4 - ref_4f) / ref_4f < 1e-11 and abs(kr4 - ref_4r) / ref_4r < 1e-11


def test_r20_01_through_04_closures_and_mutation_killers_v80() -> None:
    """Close R20-01..04: ungrouped dangling ops & zero denoms, LaTeX spacing/\\$, eig_res Gram tol, & V[16] killer."""
    from benchmarks.v7_0_transport.subquadratic_grouped_paged_v73 import (
        SubquadraticDyadicConfig,
        SubquadraticDyadicGroupedPagedAttention,
    )

    from chord_v80.reasoning_anatomy.dyadic_ops import run_dyadic_step_v80

    # 1. R20-01: Ungrouped dangling binary ops & separated zero denominators (plus recovery & valid controls).
    for bad_s in (
        "4 *", "4 ×", "4 +", "4 -", "4 ÷", "4 ^", "(4) +5 *", "4 * 5 *", "4 + 5 +", "4 + 5 *", "4 * 5 +",
        "4 +5 *", "4+5 *", "4 *)", "4 / 5 *", "4 / 5 +",
        "(4) / 0", "(4)/0", "(4) / 0.0", "(4) / -0", "(4) / +0", "(4) / (0)", "(4) / ((0))", "(4) / -(0)",
        "(4) / (0/5)", "(4) / 0+5", "10 * (4) / 0", "10 + (4) / 0",
        "(4) ÷ 0", "4 ÷ 0", "4 ÷ (0)", "4 ÷ -(0)", "10 * 4 ÷ 0",
    ):
        assert _extract_fallback_numbers_v80(bad_s) == [], bad_s
    for tr_s, g_ans in (
        ("<think>4 *", "4"), ("<think>(4) +5 *", "5"), ("<think>(4) / 0", "0"), ("<think>4 ÷ 0", "0"),
    ):
        rb = extract_gsm8k_answer_v80(tr_s, gold_answer=g_ans, hit_max_tokens=True)
        assert not rb["correct_fallback"] and not rb["gold_in_trace"] and rb["failure_mode"] != "pure_truncation"
    for ok_s, exp_v in (
        ("4 ×, 42", ["42"]), ("4 *, 42", ["42"]), ("4 +, 42", ["42"]), ("4 -, 42", ["42"]),
        ("4 + , 42", ["42"]), ("4 *\n42", ["42"]), ("4 +\n42", ["42"]),
        ("(4) / 0, 42", ["42"]), ("(4) / (0), 42", ["42"]), ("(4) / -(0), 42", ["42"]), ("4 ÷ 0, 42", ["42"]),
        ("(4) * 0", ["4", "0"]), ("4 * 0", ["4", "0"]), ("(4) / 5", ["4", "5"]), ("(4) / 0.5", ["4", "1/2"]),
        ("(4) / (0+5)", ["4", "0", "5"]), ("(4) / (0 + 5)", ["4", "0", "5"]),
        ("10 * apples", ["10"]), ("4 - next", ["4"]), ("{42} + } {5}", ["42"]),
        ("4 + 5, 42", ["4", "5", "42"]), ("4 * 5, 42", ["4", "5", "42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_s)] == exp_v, ok_s

    # 2. R20-02 & R20-04: Valid inner LaTeX whitespace, escaped \$ currency, & all delimiter-guard mutation killers.
    for strict_txt, exp_s in (
        (r"#### $$\frac{3}{4}$$", "3/4"),
        (r"#### $$ \frac{3}{4} $$", "3/4"),
        (r"#### $ \frac{3}{4} $", "3/4"),
        (r"#### \$42", "42"),
        (r"#### $\frac{\$3}{\$4}$", "3/4"),
        ("#### $ 5 $", "5"),
    ):
        rs = extract_gsm8k_answer_v80(strict_txt, gold_answer=exp_s, hit_max_tokens=False)
        assert rs["correct_strict"] and rs["strict_pred"] == exp_s, (strict_txt, rs)
    for bad_st in ("$ 5", "$ $ 5", "1$5$", "$$$5$$", "$$5$$$", "$5$2"):
        assert normalize_numeric_answer_v80(bad_st) is None, bad_st
    for ok_ltx, exp_l in (
        ("$ 3 + 2 = 5$", ["3", "2", "5"]),
        ("$$ 3 + 2 = 5$$", ["3", "2", "5"]),
        ("$ 3 + 2 = 5 $", ["3", "2", "5"]),
        ("$$ 3 + 2 = 5 $$", ["3", "2", "5"]),
        ("$3 + 2 = 5 $", ["3", "2", "5"]),
        ("$ 5$", ["5"]),
        ("$ 5 $", ["5"]),
        (r"The answer is $ \frac{3}{4} $. Done.", ["3/4"]),
        (r"The answer is $ \frac{3}{4} $ and more", ["3/4"]),
        ("10 + $ 3 + 2 = 5 $. Done.", ["10", "3", "2", "5"]),
        ("10 + $ 3 + 2 = 5 $ and more", ["10", "3", "2", "5"]),
        ("$5 and $$3 and 4$", ["5"]),
        (r"$\$3+\$2=\$5$", ["3", "2", "5"]),
        (r"$\$+3+\$.5=\$3.5$", ["3", "1/2", "7/2"]),
        (r"$\frac{\$3}{\$4}$", ["3/4"]),
        ("$5 and $10", ["5", "10"]),
        (r"$5 and $\frac{3}{4}$", ["5", "3/4"]),
        ("$5 and $x = 3$", ["5", "3"]),
        ("$5 and $ 3 + 2 = 5$", ["5", "3", "2", "5"]),
        ("$5 and $ 3 + 2 = 5 $", ["5", "3", "2", "5"]),
        (r"$3 + \$ + 4$", ["3", "4"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_ltx)] == exp_l, ok_ltx
    for bad_ltx in (
        "1$5$", "$$$5$$", "$$$5$", "$$5$$$", "$5$2", "10 + $ $ 5", "10 + $$ $$ 5",
        "10 + -3 / -$ 5", "10 + -3 / $ 5", r"\$\$5", r"1\$2",
    ):
        assert _extract_fallback_numbers_v80(bad_ltx) == [], bad_ltx

    # 3. R20-03: Dimension-independent eig_res-calibrated Gram rank tolerance + all rk_tol mutation killers.
    for eps_nt, exp_r90 in ((0.0, 1), (2.0**-30, 2), (1e-9, 2), (1e-11, 2)):
        diag64 = torch.tensor([9000.0, 938.0 + eps_nt] + [1.0] * 62, dtype=torch.float64)
        g_diag = torch.diag(diag64)
        assert int(compute_gram_rank_metrics_f64(g_diag)["rank90"].item()) == exp_r90
        g_rot = g_diag.clone()
        g_rot[0, 0] = g_rot[1, 1] = 0.5 * (diag64[0] + diag64[1])
        g_rot[0, 1] = g_rot[1, 0] = 0.5 * (diag64[0] - diag64[1])
        gm_r = compute_gram_rank_metrics_f64(g_rot)
        assert int(gm_r["rank90"].item()) == exp_r90 and bool(gm_r["ok"].item()), (eps_nt, gm_r["rank90"].item())
    # Exact diagonal non-tie below eig_res scale (kills removing is_nondiag branch).
    g_diag_tiny = torch.diag(torch.tensor([9000.0, 938.0 + 1e-13] + [1.0] * 62, dtype=torch.float64))
    assert int(compute_gram_rank_metrics_f64(g_diag_tiny)["rank90"].item()) == 2
    # Exact integer 2x2 (7,24,25) 95/5 tie where gap > 100*tot*eig_res (kills removing +eps floor).
    gm_724 = compute_gram_rank_metrics_f64(torch.tensor([[7535.0, 15120.0], [15120.0, 54965.0]], dtype=torch.float64))
    assert int(gm_724["rank95"].item()) == 1 and bool(gm_724["ok"].item())
    # Exact dyadic 32x32 Householder 90/10 tie where gap > 100*tot*eps (kills removing eig_res).
    h32 = torch.eye(32, dtype=torch.float64) - (1.0 / 16.0) * torch.ones((32, 32), dtype=torch.float64)
    g_h32 = h32 @ torch.diag(torch.tensor([90.0, 10.0] + [0.0] * 30, dtype=torch.float64)) @ h32.t()
    gm_h32 = compute_gram_rank_metrics_f64(g_h32)
    assert int(gm_h32["rank90"].item()) == 1 and bool(gm_h32["ok"].item())
    # 64x64 exact dyadic Walsh-Hadamard tie vs 2^-30 non-tie.
    w32 = torch.tensor([[1.0]], dtype=torch.float64)
    while w32.shape[0] < 32:
        w32 = torch.cat([torch.cat([w32, w32], dim=1), torch.cat([w32, -w32], dim=1)], dim=0)
    h64 = torch.cat([torch.cat([w32, w32], dim=1), torch.cat([w32, -w32], dim=1)], dim=0) / 8.0
    for eps_h, exp_h in ((0.0, 1), (2.0**-30, 2)):
        gh = h64 @ torch.diag(torch.tensor([9000.0, 938.0 + eps_h] + [1.0] * 62, dtype=torch.float64)) @ h64.t()
        assert int(compute_gram_rank_metrics_f64(gh)["rank90"].item()) == exp_h

    # 4. R20-04: Immediate-next future slot V[16] & K[16] isolation at q_pos=15, kv_vis=None (kills < doc_len -> <=)!
    pos15 = torch.tensor([15], dtype=torch.long)
    for mode in ("static_dyadic", "beam_dyadic"):
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            cfg_d = SubquadraticDyadicConfig(
                page_size=4, window_size=4, sink_tokens=2, num_dir_inv=0, num_dir_full=0,
                use_centered_outlier=False, rotary_dim=4, routing_mode=mode,
                beam_width=(2 if mode == "beam_dyadic" else 0),
            )
            dy_d = SubquadraticDyadicGroupedPagedAttention(num_q_heads=4, num_kv_heads=2, head_dim=8, cfg=cfg_d).to(dt)
            q_d = torch.ones(1, 1, 4, 8, dtype=dt)
            k_v16 = torch.zeros(1, 2, 24, 8, dtype=dt)
            v_v16 = torch.ones(1, 2, 24, 8, dtype=dt)
            v_v16[:, :, 16, :] = float("nan")
            k_k16 = torch.zeros(1, 2, 24, 8, dtype=dt)
            k_k16[:, :, 16, :] = float("nan")
            v_k16 = torch.ones(1, 2, 24, 8, dtype=dt)
            v_k16[:, :, 15, :] = 3.0
            for rw in (False, True):
                res_v = run_dyadic_step_v80(dy_d, q_d, k_v16, v_v16, pos15, kv_vis=None, return_attn_weights=rw)
                out_v = res_v[0] if rw else res_v
                assert torch.isfinite(out_v).all(), (mode, dt, rw, out_v)
                assert float((out_v.to(torch.float64) - 1.0).abs().max()) < 1e-2, (mode, dt, rw, out_v)
                if rw:
                    assert float(res_v[1][:, :, 16:].abs().max()) == 0.0
                    assert float(res_v[1][:, :, 15].min()) > 0.0
                res_k = run_dyadic_step_v80(dy_d, q_d, k_k16, v_k16, pos15, kv_vis=None, return_attn_weights=rw)
                out_k = res_k[0] if rw else res_k
                assert torch.isfinite(out_k).all() and float(out_k.to(torch.float64).min()) > 1.05


def test_r21_01_through_10_closures_and_mutation_killers_v80() -> None:
    """Close R21-01..10: nested signed zero denoms, chain consumption, LaTeX/\\$/Markdown, & trace-gap Gram tol."""
    # 1. R21-01 & R21-07: Nested signed zero denominators + unary '+' killer (4 ÷ +(0)).
    for bad_z in (
        "(4) / -(0)", "(4) / +(0)", "4 ÷ +(0)", "(4) / (-(0))", "4 ÷ [+(0.00)]",
        "4 ÷ (-(0/5))", "(4) / (+(-(0)))", "(4) / (-(-(0)))", "(4) / ( -(0) )",
    ):
        assert _extract_fallback_numbers_v80(bad_z) == [], bad_z
    for ok_z, exp_z in (
        ("(4) / (-(0)), 42", ["42"]), ("4 ÷ [+(0.00)], 42", ["42"]),
        ("(4) / (-(0) + 5)", ["4", "0", "5"]), ("(4) / ((0) + 5)", ["4", "0", "5"]),
        ("(4) / (0 + 5)", ["4", "0", "5"]), ("(4) / (0+5)", ["4", "0", "5"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_z)] == exp_z, ok_z
    r01 = extract_gsm8k_answer_v80("<think>(4) / (-(0))", gold_answer="0", hit_max_tokens=True)
    assert not r01["correct_fallback"] and not r01["gold_in_trace"] and r01["failure_mode"] != "pure_truncation"

    # 2. R21-02: Separated arithmetic-chain continuations after zero denominators & recovery boundaries.
    for bad_c in (
        "(4) / 0+5", "(4) / 0 +5", "(4) / 0 + 5", "4 ÷ 0 * 5", "(4) / (0) + 5", "(4) / (0) * 5",
        "(4) / (0) / 5", "(4) / (-(0)) * 5", "(4) / 0 + 5 * 6", "4 / 0 + 5", "4 / 0 +5", "4 / 0 * 5",
        "10 + 4 / 0 + 5", "(4) / 5 / 0 + 7", "4 ÷ 5 ÷ 0 + 7", "4 * 5 * * (6)",
    ):
        assert _extract_fallback_numbers_v80(bad_c) == [], bad_c
    for ok_c, exp_c in (
        ("(4) / 0+5, 42", ["42"]), ("(4) / 0 + 5, 42", ["42"]), ("(4) / 0 +5, 42", ["42"]),
        ("(4) / 0 + 5 * 6, 42", ["42"]), ("(4) / (0) + 5, 42", ["42"]), ("4 ÷ 0 * 5, 42", ["42"]),
        ("4 / 0 + 5, 42", ["42"]), ("(4) / 0. + 5", ["5"]), ("(4) / 0 + 5. Next 42", ["42"]),
        ("(4) / 0 {42}", ["42"]), ("1$2 42", ["42"]), ("(4) / 0 +, 42", ["42"]), ("(4) / 0 * , 42", ["42"]),
        ("(4) / 0, +42", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_c)] == exp_c, ok_c
    r02 = extract_gsm8k_answer_v80("<think>(4) / 0 + 5", gold_answer="5", hit_max_tokens=True)
    assert not r02["correct_fallback"] and not r02["gold_in_trace"] and r02["failure_mode"] != "pure_truncation"

    # 3. R21-03, R21-04, R21-08, R21-09, R21-10: Asymmetric LaTeX whitespace, escaped signed dot currency, & reset.
    for st_s, exp_s in (
        (r"#### $-.50", "-1/2"), (r"#### \$-0.50", "-1/2"), (r"#### \$-.50", "-1/2"),
        (r"#### $\$+.50$", "1/2"), (r"#### $\frac{\$-.5}{\$2}$", "-1/4"),
        (r"#### \$-3", "-3"), (r"#### \$+3", "3"), (r"#### \$.50", "1/2"),
        (r"#### $$\frac{3}{4} $$", "3/4"), ("#### **42**", "42"), (r"#### **$\frac{3}{4}$**", "3/4"),
    ):
        rs = extract_gsm8k_answer_v80(st_s, gold_answer=exp_s, hit_max_tokens=False)
        assert rs["correct_strict"] and rs["strict_pred"] == exp_s, (st_s, rs)
    for ok_l, exp_l in (
        (r"There is $$\frac{3}{4}$$ left.", ["3/4"]), (r"There is $$ \frac{3}{4} $$ left.", ["3/4"]),
        (r"There is $$\frac{3}{4} $$ left.", ["3/4"]), (r"There is $\$42 $ left.", ["42"]),
        (r"There is $$\frac{3}{4} $$ and $$\frac{1}{2} $$ left.", ["3/4", "1/2"]),
        (r"$\frac{3}{4} $ and $5", ["3/4", "5"]), ("10 + $ 3 + 2 = 5 $ and $ 6 $ done", ["10", "3", "2", "5", "6"]),
        ("10 + $ 3 + 2 = 5 $ and $5", ["10", "3", "2", "5", "5"]),
        ("10 + $ 3 + 2 = 5 $ done\n$5$", ["10", "3", "2", "5", "5"]),
        ("$5 and $ 3 + 2 = 5$", ["5", "3", "2", "5"]), ("$5 and $ 3 + 2 = 5 $ done", ["5", "3", "2", "5"]),
        ("$3$ + 4 = 7$", ["3", "4"]), ("$$3$$ + 4 = 7$$", ["3", "4"]),
        ("$5 and $$3 and 4$", ["5"]), (r"$\$-.50+\$+.50=\$0$", ["-1/2", "1/2", "0"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_l)] == exp_l, ok_l

    # 4. R21-05: Markdown bold/italic emphasis without breaking dangling multiplication.
    r05 = extract_gsm8k_answer_v80("<think>6 × 7 = **42**.", gold_answer="42", hit_max_tokens=True)
    assert r05["fallback_pred"] == "42" and r05["correct_fallback"] and r05["gold_in_trace"]
    assert r05["failure_mode"] == "pure_truncation"
    for ok_m, exp_m in (
        ("**42**", ["42"]), ("**$42**", ["42"]), ("**$42$**", ["42"]), (r"**$\frac{3}{4}$**", ["3/4"]),
        ("***42***", ["42"]), ("*42*", ["42"]), ("*42*.", ["42"]), ("*$42$*", ["42"]), ("(**42**)", ["42"]),
        ("**42%**", ["42"]), ("**6 * 7 = 42**", ["6", "7", "42"]), ("**42** * 2", ["42", "2"]),
        ("* The answer is **42**.", ["42"]), ("**3** + 4 = 7**", ["3", "4"]), ("**42\n5**", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_m)] == exp_m, ok_m
    for bad_m in (
        "**42** *", "**4 +**", "**42 **", "**42**5", "****42****", "4*5*", "(4)*5*", "50%*2*",
        "4 * 5*", "10 + *5*(6)", "10 + ** 42 **", "4 *", "4 * 5 *", "(4) * * (5)",
    ):
        assert _extract_fallback_numbers_v80(bad_m) == [], bad_m

    # 5. R21-06: Exact 128x128 Householder witness (3,161-ULP genuine rank95 transition + exact tie).
    id128 = torch.eye(128, dtype=torch.float64)
    h128 = id128 - torch.ones_like(id128) / 64.0
    v128 = torch.tensor([9500.0, 374.0] + [1.0] * 126, dtype=torch.float64)
    for e_nt, exp_95 in ((0.0, 1), (2.0**-35, 2), (2.0**-38, 2)):
        g_d = torch.diag(v128 + e_nt)
        g_r = h128 @ torch.diag(v128) @ h128.t() + e_nt * id128
        assert int(compute_gram_rank_metrics_f64(g_d)["rank95"].item()) == exp_95
        gm_r = compute_gram_rank_metrics_f64(g_r)
        assert int(gm_r["rank95"].item()) == exp_95 and bool(gm_r["ok"].item()), (e_nt, gm_r["rank95"].item())


def test_r22_01_through_08_closures_and_mutation_killers_v80() -> None:
    """Round 23 regression suite closing Astra R22-01..R22-08 and killing all new R23 & real-domain mutants."""
    # 1. R22-01, R22-07, R22-08: Malformed grouped-LHS continuations & minus-chain mutation killers.
    for bad_g in (
        "(4 / 0) + 5", "(4 / 0) - 5", "(4 / 0)+5", "(4 / 0)-5", "(4 / 0) +5", "(4 / 0) -5",
        "(4 / 0)+(5)", "(4 / 0)-(5)", "(4 / 0)*5", "(4 / 0)/5", "(4 / 0) / 5", "(4 / 0) * (5 + 6)",
        "[4 ÷ 0] × 5", "{4 / 0} ^ 5", "((4 / 0)) + 5", "(1 + 4 / 0) + 5", "(1 + (4 / 0)) + 5",
        "(4 + ) + 5", "(4 - ) + 5", "(4 * ) + 5", "(4 / ) + 5", "(4 + (5 + )) + 6", "(4) + (5 / 0) + 6",
        "10 + (4 / 0) + 5", "10 * (4 / 0) + 5", "(4 / 0) * 5 + 6", "((4 / 0) + 5) * 6",
        "(4) / 0 - 5", "4 / 0 - 5", "(4) ÷ 0 - 5", "4 ÷ 0 - 5", "-(4 / 0) + 5", "(4 / 0) + -5",
        r"(\frac{4}{0}) + 5", r"(\frac{4}{0}) - 5", r"(\frac{4}{0}) * 5", r"(\frac{3}{}) + 5",
    ):
        assert _extract_fallback_numbers_v80(bad_g) == [], bad_g
    r01 = extract_gsm8k_answer_v80("<think>(4 / 0) + 5", gold_answer="5", hit_max_tokens=True)
    assert not r01["correct_fallback"] and not r01["gold_in_trace"] and r01["failure_mode"] != "pure_truncation"
    for ok_g, exp_g in (
        ("(4 / 0) + 5, 42", ["42"]), ("(4 / 0) - 5, 42", ["42"]), ("(4 / 0), 42", ["42"]), ("(4 / 0) = 42", ["42"]),
        ("(a + 4) + 5", ["4", "5"]), ("(a = 4) + 5", ["4", "5"]), ("(4 + a) + 5", ["4", "5"]),
        ("(foo, 4) + 5", ["4", "5"]), ("(1 + 2) + 5", ["1", "2", "5"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_g)] == exp_g, ok_g

    # 2. R22-02: Malformed \frac (FRACBAD) continuation propagation across all binary operators.
    for bad_f in (
        r"\frac{4}{0} + 5", r"\frac{4}{0}+5", r"\frac{4}{0} - 5", r"\frac{4}{0}-5", r"\frac{4}{0} +5",
        r"\frac{4}{0} -5", r"\frac{4}{0}+(5)", r"\frac{4}{0}-(5)", r"\frac{4}{0} +(5)", r"\frac{4}{0}*5",
        r"\frac{4}{0}*(5)", r"\frac{4}{0} × 5", r"\frac{4}{0} ÷ 5", r"\frac{4}{0} ^ 5", r"\frac{4}{0} / 5",
        r"\frac{4}{0} / (5)", r"\frac{4}{0} / 5 + 6", r"\frac{4}{0} + (2 + 3)", r"10 + \frac{4}{0} + 5",
        r"(4) + \frac{4}{0} + 5", r"10 * \frac{4}{0} + 5", r"-\frac{4}{0} + 5", r"$\frac{4}{0} + 5$",
        r"\frac{3}{} + 5", r"\frac{}{4} + 5", r"\frac{3}{4} {5} + 6",
    ):
        assert _extract_fallback_numbers_v80(bad_f) == [], bad_f
    r02 = extract_gsm8k_answer_v80(r"<think>$\frac{4}{0} + 5$", gold_answer="5", hit_max_tokens=True)
    assert not r02["correct_fallback"] and not r02["gold_in_trace"] and r02["failure_mode"] != "pure_truncation"
    for ok_f, exp_f in ((r"\frac{4}{0} + 5, 42", ["42"]), (r"\frac{4}{0}, +5", ["5"]), (r"\frac{4}{0}. 5", ["5"])):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_f)] == exp_f, ok_f

    # 3. R22-03 & R22-04: Exact right-to-left stack delimiter matcher, deferred \$ unescaping, & open-prefix guard.
    for ok_d, exp_d in (
        (r"$\$42 $ and $5$.", ["42", "5"]), (r"There is $\$42 $ left and $5$ due.", ["42", "5"]),
        (r"$$\frac{3}{4} $$ and $$5$$", ["3/4", "5"]), (r"**$\$42 $** and $5$", ["42", "5"]),
        (r"I paid $5 and $\$42$ today.", ["5", "42"]), (r"I paid $5 and $\$42 $ today.", ["5", "42"]),
        (r"I paid $5 and -$\$42$ today.", ["5", "-42"]), (r"I paid $5 and -$\frac{3}{4}$ today.", ["5", "-3/4"]),
        (r"I paid $5 and -$\$42 $ and $10$ today.", ["5", "-42", "10"]),
        (r"I paid $5 and -$ 42 $ and $10$ today.", ["5", "-42", "10"]),
        (r"I paid $5 and ($\frac{3}{4}$) today.", ["5", "3/4"]), (r"I paid $5 and ($ 42$) today.", ["5", "42"]),
        (r"I paid $5 and [$ 42$] today.", ["5", "42"]), (r"I paid $5 and {$ 42$} today.", ["5", "42"]),
        (r"I paid $5 and +$ 42$ today.", ["5", "42"]), (r"I paid $5 and x=$ 42$ today.", ["5", "42"]),
        (r"I paid $5 and x=$\frac{3}{4}$ today.", ["5", "3/4"]),
        ("I paid $5 and \"$\\frac{3}{4}$\" today.", ["5", "3/4"]),
        ("$\\$42 $ done\n1$", ["42"]), (r"$\$42 $.", ["42"]),
        (r"I paid $5 and -**$\$42$** today.", ["5", "-42"]), (r"I paid $5 and -**$42** today.", ["5", "-42"]),
        (r"I paid $5 and -$42 and $ 3 + 4 = 7 $ today.", ["5", "-42", "3", "4", "7"]),
        (r"I paid $5 and $ 3 + 4 = 7 $ and $10$ today.", ["5", "3", "4", "7", "10"]),
        (r"I paid $5 and $3 + 4 = 7$ and $10.", ["5", "3", "4", "7", "10"]),
        ("$5 and $ 3 + 2 = 5 $ and $10", ["5", "3", "2", "5", "10"]), ("foo.**42**", ["42"]), ("foo.$42$", ["42"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_d)] == exp_d, ok_d
    assert [v for _, v in _extract_fallback_numbers_v80("$5 and $4 +$")] == ["5"]

    # 4. R22-05: Signed Markdown & LaTeX final answers (strict + fallback) & double-sign/control guards.
    for st_s, exp_s in (
        ("#### -**42**", "-42"), ("#### -$42$", "-42"), ("#### -**$42**", "-42"), ("#### -**$42$**", "-42"),
        (r"#### -$\frac{3}{4}$", "-3/4"), (r"#### -$$\frac{3}{4}$$", "-3/4"), (r"#### -**$\frac{3}{4}$**", "-3/4"),
        ("#### -*42*", "-42"), ("#### -***42***", "-42"), ("#### +**42**", "42"), ("#### +$42$", "42"),
        ("#### -$ 42 $", "-42"), (r"#### -$$ \frac{3}{4} $$", "-3/4"), ("#### -$**42**$", "-42"),
        (r"#### -$\$42$", "-42"), (r"#### -$ \$42 $", "-42"), ("#### -**$ 42 $**", "-42"),
    ):
        rs = extract_gsm8k_answer_v80(st_s, gold_answer=exp_s, hit_max_tokens=False)
        assert rs["correct_strict"] and rs["strict_pred"] == exp_s and rs["fallback_pred"] == exp_s, (st_s, rs)
    for ok_sg, exp_sg in (
        ("10 -**42**", ["10", "-42"]), ("10 - **42**", ["10", "42"]), ("10 - $42$", ["10", "42"]),
        ("10 + -$ 5$", ["10", "-5"]), ("4-**2**", ["4", "2"]), ("4-$2$", ["4", "2"]),
    ):
        assert [v for _, v in _extract_fallback_numbers_v80(ok_sg)] == exp_sg, ok_sg
    for bad_sg in ("-$ -42 $", "-**-42**", "-**+42**", "+$ +42$", "10 +-**42**", "-$42$/0", "-**42**/0", "foo-**42**"):
        assert _extract_fallback_numbers_v80(bad_sg) == [], bad_sg

    # 5. R22-06: Positive-subspace Rayleigh trace gap for indefinite matrices + tie/sensitivity killers.
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64) / (2.0**0.5)
    h8 = torch.eye(8, dtype=torch.float64) - torch.ones((8, 8), dtype=torch.float64) / 4.0
    neg_blk = -h8 @ torch.diag(torch.arange(1.0, 9.0, dtype=torch.float64)) @ h8.t() * (2.0**17)
    p71 = h2 @ torch.diag(torch.tensor([7.0, 1.0], dtype=torch.float64)) @ h2.t() * (2.0**-16)
    m_r22 = compute_gram_rank_metrics_f64(torch.block_diag(p71, neg_blk))
    assert bool(m_r22["ok"].item()) and int(m_r22["positive_rank"].item()) == 2
    assert int(m_r22["rank90"].item()) == 2 and int(m_r22["rank95"].item()) == 2 and int(m_r22["rank99"].item()) == 2
    assert abs(float(m_r22["top1_energy_frac"].item()) - 0.875) < 1e-12
    p91 = h2 @ torch.diag(torch.tensor([9.0, 1.0], dtype=torch.float64)) @ h2.t() * (2.0**-16)
    m_ti = compute_gram_rank_metrics_f64(torch.block_diag(p91, neg_blk))
    assert bool(m_ti["ok"].item()) and int(m_ti["rank90"].item()) == 1 and int(m_ti["rank95"].item()) == 2
    h10 = torch.eye(10, dtype=torch.float64) - torch.ones((10, 10), dtype=torch.float64) / 5.0
    g_mix = h10 @ torch.diag(torch.tensor([7.0, 1.0] + [-1e4 * i for i in range(1, 9)], dtype=torch.float64)) @ h10.t()
    m_mix = compute_gram_rank_metrics_f64(g_mix)
    assert bool(m_mix["ok"].item()) and int(m_mix["positive_rank"].item()) == 2 and int(m_mix["rank90"].item()) == 2
    g_mt = h10 @ torch.diag(torch.tensor([9.0, 1.0] + [-1e4 * i for i in range(1, 9)], dtype=torch.float64)) @ h10.t()
    assert int(compute_gram_rank_metrics_f64(g_mt)["rank90"].item()) == 1
    h32 = torch.eye(32, dtype=torch.float64) - torch.ones((32, 32), dtype=torch.float64) / 16.0
    g_t32 = h32 @ torch.diag(torch.tensor([90.0] + [10.0 / 31.0] * 31, dtype=torch.float64)) @ h32.t()
    assert int(compute_gram_rank_metrics_f64(g_t32)["rank90"].item()) == 1
    q2 = torch.tensor([[3.0, -4.0], [4.0, 3.0]], dtype=torch.float64) / 5.0
    g_q2 = q2 @ torch.diag(torch.tensor([90.0, 10.0], dtype=torch.float64)) @ q2.t()
    assert int(compute_gram_rank_metrics_f64(g_q2)["rank90"].item()) == 1


