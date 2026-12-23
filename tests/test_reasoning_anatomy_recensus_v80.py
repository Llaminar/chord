# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, mutation-killing & idempotence tests for tail-loop classification & post-hoc re-census."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
import torch

from chord_v80.hub.json_strict import dumps_strict_rfc8259, loads_strict_rfc8259
from chord_v80.reasoning_anatomy import (
    ReasoningObservatoryConfigV80,
    TinyObservatoryTokenizerV80,
    analyze_tail_repetition_v80,
    build_synthetic_teacher_student_pair_v80,
    classify_failure_mode_v80,
    extract_gsm8k_answer_v80,
    infer_numeric_flags_from_tokens_v80,
    main,
    max_ngram_repeat_v80,
    recensus_arm_records_v80,
    recensus_report_file_v80,
    recensus_report_v80,
    run_observatory_pipeline_v80,
    summarize_arm_records_v80,
)
from chord_v80.reasoning_anatomy.stage1_eval import evaluate_arm_traces_v80


def test_tail_classifier_periodic_blocks_composite_numerals_and_all_boundary_mutants() -> None:
    """Verify long-period blocks, composite BPE numerals, severe single-digit loops, and kill boundary mutants."""
    # Parameter & type validation (fail-closed on bool, out-of-range, NaN/Inf, length/type mismatch).
    for bad_kw in (
        {"tail_window": 0}, {"tail_window": True}, {"n": 0}, {"min_repeat": 1}, {"min_window_tokens": 0},
        {"terminal_block_min_copies": 1}, {"min_tail_coverage": 0.0}, {"min_tail_coverage": 1.5},
        {"min_tail_coverage": float("nan")}, {"min_tail_coverage": True}, {"max_unique_ratio": 0.0},
        {"max_unique_ratio": float("inf")}, {"severe_coverage": 0.0}, {"severe_max_unique": 1.5},
    ):
        with pytest.raises(ValueError):
            analyze_tail_repetition_v80([1, 2, 3, 4] * 6, **bad_kw)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="token_ids"):
        analyze_tail_repetition_v80([True, 1, 2, 3] * 5)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="token_is_numeric"):
        analyze_tail_repetition_v80([1, 2, 3, 4] * 5, token_is_numeric=[False])
    with pytest.raises(ValueError, match="bool"):
        analyze_tail_repetition_v80([1, 2, 3, 4] * 5, token_is_numeric=[0] * 20)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="token_texts"):
        analyze_tail_repetition_v80([1, 2, 3, 4] * 5, token_texts=["a", "b"])
    with pytest.raises(ValueError, match="token_roles"):
        analyze_tail_repetition_v80([1, 2, 3, 4] * 5, token_roles=["prose_other"])
    with pytest.raises(ValueError, match="str/bytes"):
        analyze_tail_repetition_v80([1, 2, 3, 4] * 5, token_roles="x" * 20)

    # None & 15-token (< 16) vs exact 16-token minimum (kills Mutant #4: excluding exact 16-token minimum!).
    assert analyze_tail_repetition_v80(None)["is_repetition_loop"] is False
    assert analyze_tail_repetition_v80([1, 2, 3, 4] * 3 + [1, 2, 3])["is_repetition_loop"] is False
    r_16 = analyze_tail_repetition_v80([1, 2, 3, 4] * 4)
    assert r_16["is_repetition_loop"] is True and r_16["tail_window_len"] == 16

    # Long-period exact terminal blocks (P=70 x 5, P=178 x 4, P=252 x 3) — real Student P0 regression witnesses!
    for period, copies, extra in ((70, 5, 9), (178, 4, 51), (252, 3, 6)):
        blk = list(range(1000, 1000 + period))
        seq = [50, 51, 52, 53, 54] + blk * copies + blk[:extra]
        res_pb = analyze_tail_repetition_v80(seq)
        assert res_pb["is_repetition_loop"] is True and res_pb["loop_trigger"] == "terminal_periodic_block"
        assert res_pb["terminal_periodic_period"] == period and res_pb["terminal_periodic_copies"] == copies
        assert res_pb["terminal_periodic_span"] == period * copies + extra
    # Only 2 consecutive copies of a long block must NOT trigger terminal periodic block!
    blk2 = list(range(2000, 2070))
    assert analyze_tail_repetition_v80(blk2 * 2)["is_repetition_loop"] is False

    # Kills Mutant #1 (removing min_tail_coverage check): cov == 0.0 < 0.50 while uniq <= 0.55 & nonrep == 0!
    m1_seq = list(range(100, 120)) * 2
    r_m1 = analyze_tail_repetition_v80(m1_seq)
    assert r_m1["tail_repeat_coverage"] == 0.0 and r_m1["tail_unique_ngram_ratio"] <= 0.55
    assert r_m1["is_repetition_loop"] is False

    # Kills Mutant #2 (coverage >= -> >): exact cov == 0.50, uniq <= 0.55, nonrep == 0, non-periodic!
    m2_seq = [1, 2, 3, 4] * 4 + list(range(10, 18)) * 2
    r_m2 = analyze_tail_repetition_v80(m2_seq)
    assert r_m2["tail_repeat_coverage"] == 0.50 and r_m2["tail_unique_ngram_ratio"] <= 0.55
    assert r_m2["terminal_periodic_span"] == 0 and r_m2["is_repetition_loop"] is True
    assert r_m2["loop_trigger"] == "tail_ngram"

    # Kills Mutant #3 (unique ratio <= -> <): exact uniq == 11/20 == 0.55, cov >= 0.50, nonrep == 0, non-periodic!
    m3_seq = [1, 2, 3, 4] * 4 + [5, 6, 7, 8, 9, 10, 11]
    r_m3 = analyze_tail_repetition_v80(m3_seq)
    assert r_m3["tail_window_len"] == 23 and r_m3["tail_unique_ngram_ratio"] == 0.55
    assert r_m3["tail_repeat_coverage"] >= 0.50 and r_m3["terminal_periodic_span"] == 0
    assert r_m3["is_repetition_loop"] is True

    # Kills Mutant #5 (window 128 -> 127) & Mutant #6 (permitting <= 1 uncovered numeric token at cov < 0.90)!
    # Index 0 of the 128-token tail holds the sole uncovered digit; rest has cov ~ 0.65, uniq ~ 0.44, non-periodic.
    m56_tail = [999] + [1, 2, 3, 4] * 16 + list(range(300, 331)) + list(range(300, 331)) + [401]
    assert len(m56_tail) == 128
    m56_num = [True] + [False] * 127
    r_m56 = analyze_tail_repetition_v80(m56_tail, token_is_numeric=m56_num)
    assert 0.50 <= r_m56["tail_repeat_coverage"] < 0.90 and r_m56["tail_unique_ngram_ratio"] <= 0.55
    assert r_m56["tail_nonrepeat_numeric_tokens"] == 1 and r_m56["is_repetition_loop"] is False
    # If window were shrunk to 127, index 0 drops and nonrep becomes 0 -> would flip to True!
    r_m56_127 = analyze_tail_repetition_v80(m56_tail, token_is_numeric=m56_num, tail_window=127)
    assert r_m56_127["tail_nonrepeat_numeric_tokens"] == 0 and r_m56_127["is_repetition_loop"] is True

    # Composite single-digit BPE ledger (11, 12, 13, 21, 22, 23, 31, 32, 33): cov == 1.0, uniq <= 0.55, NOT a loop!
    ledger_ids: list[int] = []
    ledger_num: list[bool] = []
    for tens in (1, 2, 3):
        for ones in (1, 2, 3):
            ledger_ids.extend([50, 51, 52, 55, 56, tens, ones, 53, 54])
            ledger_num.extend([False, False, False, False, False, True, True, False, False])
    ledger_ids.extend([50, 51, 52])
    ledger_num.extend([False, False, False])
    r_led = analyze_tail_repetition_v80(ledger_ids, token_is_numeric=ledger_num)
    assert r_led["tail_repeat_coverage"] == 1.0 and r_led["tail_unique_ngram_ratio"] <= 0.55
    assert r_led["tail_nonrepeat_numeric_tokens"] == 9 and r_led["is_repetition_loop"] is False

    # Overwhelming repetition + 1 stray digit ([1]*127 + [dig], cov=0.992, uniq=0.016, unrep=1) -> severe loop!
    sev_ids = [7] * 127 + [999]
    sev_num = [False] * 127 + [True]
    r_sev = analyze_tail_repetition_v80(sev_ids, token_is_numeric=sev_num)
    assert r_sev["is_repetition_loop"] is True and r_sev["loop_trigger"] == "severe_tail_ngram"

    # Coherent bullet-list CoT (20 repeats of 4-token scaffold + advancing numbers) -> False across all signal paths!
    bullet_ids: list[int] = []
    bullet_texts: list[str] = []
    bullet_roles: list[str] = []
    nid = 100
    for step in range(20):
        bullet_ids.extend([10, 11, 12, 13])
        bullet_texts.extend(["*", "Task", ":", " "])
        bullet_roles.extend(["prose_other"] * 4)
        for k in range(12):
            bullet_ids.append(nid)
            bullet_texts.append(str(100 + step * 7) if k == 5 else f"w{nid}")
            bullet_roles.append("digit_number" if k == 5 else "prose_other")
            nid += 1
    assert max_ngram_repeat_v80(bullet_ids, n=4) == 20
    assert analyze_tail_repetition_v80(bullet_ids, token_texts=bullet_texts)["is_repetition_loop"] is False
    assert analyze_tail_repetition_v80(bullet_ids, token_roles=bullet_roles)["is_repetition_loop"] is False

    # Exact numeric loop ("So x = 42. " * 26, even with 2-token BPE digits '4','2') -> True!
    num_loop_ids = [20, 21, 22, 4, 2, 24] * 26
    num_loop_texts = ["So", "x", "=", "4", "2", "."] * 26
    num_loop_roles = ["prose_other", "prose_other", "math_op_sign", "digit_number", "digit_number", "prose_other"] * 26
    assert analyze_tail_repetition_v80(num_loop_ids, token_texts=num_loop_texts)["is_repetition_loop"] is True
    assert analyze_tail_repetition_v80(num_loop_ids, token_roles=num_loop_roles)["is_repetition_loop"] is True
    assert analyze_tail_repetition_v80(num_loop_ids, text="So x = 42. " * 26)["is_repetition_loop"] is True

    # Split multi-byte UTF-8 full-width digit '３' handled by infer_numeric_flags_from_tokens_v80!
    class _SplitUtf8Tok:
        _b = {1: b"a", 10: b"\xef", 11: b"\xbc", 12: b"\x93", 20: b"\xc3", 21: b"\xa9"}

        def decode(self, ids: list[int]) -> str:
            return b"".join(self._b[i] for i in ids).decode("utf-8", errors="replace")

    _, flags_u = infer_numeric_flags_from_tokens_v80(_SplitUtf8Tok(), [1, 10, 11, 12, 20, 21, 1])
    assert flags_u == [False, True, True, True, False, False, False]

    # Text fallback lexical boundaries: tok87/<|tool3|> ignored; "1/0" skipped; multi-digit no-chop; short multi-num.
    assert analyze_tail_repetition_v80([1, 2, 3, 4] * 6, text="tok87 <|tool3|> err 1/0")["is_repetition_loop"] is True
    assert analyze_tail_repetition_v80([1, 2, 3, 4] * 6, text="wrong 99")["is_repetition_loop"] is True
    assert analyze_tail_repetition_v80([1, 2, 3, 4] * 20, text="12345 " * 20)["is_repetition_loop"] is True
    # Non-periodic high-cov tail with fresh numbers in text_fallback -> False!
    tab_ids: list[int] = []
    tab_txts: list[str] = []
    for i in range(10):
        tab_ids.extend([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 500 + i])
        tab_txts.extend(["step", ":", "the", "next", "running", "value", "now", "is", "=", " ", str(10 + i)])
    assert analyze_tail_repetition_v80(tab_ids, text=" ".join(tab_txts))["is_repetition_loop"] is False
    assert analyze_tail_repetition_v80(m2_seq, text="x 10 20 30")["is_repetition_loop"] is False
    # Lone fresh terminal numeral in non-periodic repetitive trace (text-only fallback) -> False; repeated -> True!
    assert analyze_tail_repetition_v80(m2_seq, text="wait check " * 20 + " 999")["is_repetition_loop"] is False
    assert analyze_tail_repetition_v80(m2_seq, text="wait check 999 " * 6)["is_repetition_loop"] is True
    # R4: two non-adjacent fresh runs in severe tail (end OR start of tail) -> 2 runs (no loop), matching flags!
    r_two_txt = analyze_tail_repetition_v80([1] * 125 + [999, 1, 999], text="foo " * 125 + "999 foo 999")
    assert r_two_txt["tail_nonrepeat_numeric_tokens"] == 2 and r_two_txt["is_repetition_loop"] is False
    r_two_st = analyze_tail_repetition_v80([999, 1, 999] + [1] * 124 + [2], text="999 foo 999 " + "foo " * 124 + "bar")
    assert r_two_st["tail_nonrepeat_numeric_tokens"] == 2 and r_two_st["is_repetition_loop"] is False
    # R4: caller min_repeat=4 respected by text-only fallback (3 repeats -> 3 runs -> no loop; min_repeat=3 -> loop)!
    seq_mr4 = [1] * 122 + [999, 1, 999, 1, 999, 1]
    txt_mr4 = "foo " * 122 + "999 foo 999 foo 999 foo"
    r_mr4 = analyze_tail_repetition_v80(seq_mr4, text=txt_mr4, min_repeat=4)
    assert r_mr4["tail_nonrepeat_numeric_tokens"] == 3 and r_mr4["is_repetition_loop"] is False
    assert analyze_tail_repetition_v80(seq_mr4, text=txt_mr4, min_repeat=3)["is_repetition_loop"] is True


def test_rational_boundaries_truncation_scoring_and_early_eos_loop_mutants() -> None:
    """Verify all Astra rational lexical boundaries, unclosed <think> truncation, and kill Mutants #7 & #8."""
    # All Astra §5 rational lexical boundary & pathological-input traps:
    for txt, gold, exp_git in (
        ("1e18", "18", False),
        ("18e-3", "18", False),
        ("18e-3", "9/500", True),
        ("18/1.5", "18", False),
        ("18/1.5", "12", True),
        ("18/1,000", "18", False),
        ("18/1,000", "9/500", True),
        ("-$5", "-5", True),
        ("-$5", "5", False),
        ("#### -$5", "-5", True),
        ("9" * 4400, "1", False),
        ("1e1000", "1", False),
        ("1e300/1e-300", "1", False),
        ("tok87 <|tool3|>", "87", False),
        ("18/0", "18", False),
        ("1.2.3", "1.2", False),
        ("<think>We have 20 apples and 12 pears", "2", False),
        ("18e-3/1", "9/500", True),
        ("18e-3/1", "3", False),
        ("1e1/2", "5", True),
        ("1e-999/2", "999/2", False),
        ("#### 12,34", "1234", False),
        ("#### 1,2,3", "123", False),
        ("18 / 1,00", "18", False),
        ("18 / $-5", "-18/5", True),
        ("12,34e-3", "3", False),
        ("18 / 1,00e-3", "3", False),
        ("1,00e-3/1", "3", False),
        ("1,00e-3 / 1", "1", False),
        ("1.2.3e-4", "4", False),
        ("12,34 / 1", "1", False),
        ("1 / 2 / 3", "2/3", False),
        ("1..2e3", "1", False),
        ("1e--3", "3", False),
        ("1e++3", "3", False),
        ("1e+-3", "3", False),
        ("1e-+3", "3", False),
        ("1,,200", "200", False),
        ("1 / / 2", "2", False),
        ("--3", "3", False),
        ("10--3", "3", False),
        ("tok12e-3", "3", False),
        ("1$2", "12", False),
        ("1%2", "12", False),
        ("1$2", "1", False),
        ("1%2", "2", False),
        ("$$5", "5", False),
        ("50%%", "50", False),
        ("50%%2", "50", False),
        ("50%", "50", True),
        ("50%.", "50", True),
        ("2+3=5", "3", True),
        ("10-3=7", "3", True),
    ):
        r = extract_gsm8k_answer_v80(txt, gold_answer=gold)
        assert r["gold_in_trace"] is exp_git, (txt, gold, r)
    assert extract_gsm8k_answer_v80("#### -$5", gold_answer="-5")["correct_strict"] is True
    for bad_strict in ("12,34", "1,2,3", "1$2", "1%2", "$$5", "50%%", "--3", "1..2e3", "1e--3"):
        assert extract_gsm8k_answer_v80(f"#### {bad_strict}", gold_answer="12")["strict_pred"] is None
    for mal_txt in (
        "1e-999/2", "18 / 1,00", "12,34e-3", "18 / 1,00e-3", "1,00e-3/1", "1.2.3e-4",
        "1..2e3", "1e--3", "1e++3", "1e+-3", "1e-+3", "1,,200", "1 / / 2", "--3", "tok12e-3", "1$2", "1%2", "50%%",
    ):
        assert extract_gsm8k_answer_v80(mal_txt, gold_answer="3")["fallback_pred"] is None
    for sci_bad, g_sb in (
        ("<think>18e-3/1", "3"), ("<think>12,34e-3", "3"), ("<think>18 / 1,00e-3", "3"),
        ("<think>1,00e-3/1", "3"), ("<think>1..2e3", "1"), ("<think>1e--3", "3"),
    ):
        r_sb = extract_gsm8k_answer_v80(sci_bad, gold_answer=g_sb, hit_max_tokens=True)
        assert r_sb["gold_in_trace"] is False and r_sb["failure_mode"] == "reverify_truncation"

    # Kills Mutant #7 (gold_in_trace derived from correct_fallback alone): gold=42 appears BEFORE final 99!
    p_m7 = extract_gsm8k_answer_v80("<think>got 42 then checked 99", gold_answer="42", hit_max_tokens=True)
    assert p_m7["correct_fallback"] is False and p_m7["gold_in_trace"] is True
    assert p_m7["failure_mode"] == "pure_truncation" and p_m7["strict_outcome"] == "truncated"

    # Kills Mutant #8 (misclassifying early-EOS unclosed loops as unclosed_think_truncation):
    p_m8 = extract_gsm8k_answer_v80(
        "<think>wait check " * 10, gold_answer="42", token_ids=[3, 4, 5, 6] * 10, hit_max_tokens=False
    )
    assert p_m8["closed_think"] is False and p_m8["hit_max_tokens"] is False
    assert p_m8["failure_mode"] == "repetition_loop" and p_m8["strict_outcome"] == "wrong"

    # All 7 failure modes -> exact 3-way partition:
    assert extract_gsm8k_answer_v80("<think>work 7", gold_answer="42", hit_max_tokens=False)["failure_mode"] == (
        "unclosed_think_truncation"
    )
    assert extract_gsm8k_answer_v80("<think>work 7", gold_answer="42", hit_max_tokens=False)["strict_outcome"] == (
        "truncated"
    )
    assert extract_gsm8k_answer_v80("<think>work 7", gold_answer="42", hit_max_tokens=True)["failure_mode"] == (
        "reverify_truncation"
    )
    p_at = extract_gsm8k_answer_v80("<think>done</think>The total is 19", gold_answer="42", hit_max_tokens=True)
    assert p_at["failure_mode"] == "answer_truncation" and p_at["strict_outcome"] == "truncated"
    p_wm = extract_gsm8k_answer_v80("<think>42 no 11</think>#### 11\nextra", gold_answer="42", hit_max_tokens=True)
    assert p_wm["failure_mode"] == "math_semantic_error" and p_wm["strict_outcome"] == "wrong"
    p_ok = extract_gsm8k_answer_v80(
        "<think>ok</think>#### 42", gold_answer="42", token_ids=[1, 2, 3, 4] * 10, hit_max_tokens=True
    )
    assert p_ok["failure_mode"] == "correct" and p_ok["strict_outcome"] == "correct"
    assert classify_failure_mode_v80(
        correct_strict=False, is_repetition_loop=False, closed_think=True, hit_max_tokens=False,
        strict_pred=None, gold_in_trace=True,
    ) == ("math_semantic_error", "wrong")


def test_recensus_online_offline_idempotence_derived_metrics_and_strict_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full/partial pipeline online==offline idempotence, derived Stage 1/3 sync, path guard & strict schema."""
    # 1. Pipeline online == offline full report == offline partial report == double re-census idempotence!
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, dtype=torch.float32
    )
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_cl, w_hs, w_42, w_9, w_w = tok.encode_words(["</think>", "####", "42", "9", "wait"])
    # Problem 0: 15 identical tokens + EOS (online: unclosed_think_truncation, NOT 16-token loop!)
    # Problem 1: globally repeated digit '9' at uncovered tail position inside non-severe scaffold (online == offline!)
    # Problem 2: genuine 24-token loop!
    # Problem 3: correct strict answer!
    script_t = [
        [w_w] * 15 + [eos_id],
        [w_w, 12, 13, 14] * 3 + [w_9] + [w_w, 12, 13, 14] * 4 + [15, 16, 17, 18, 19, 20],
        [w_w, 21, 22, 23] * 8,
        [w_cl, w_hs, w_42, eos_id],
    ]
    script_s = [
        [w_w, 21, 22, 23] * 8,
        [w_cl, w_hs, w_42, eos_id],
        [w_w] * 15 + [eos_id],
        [w_w] * 24,
    ]
    call_idx = {"n": 0}

    def _scripted_gen(
        _dec: Any, prompts: Any, *, max_new_tokens: int, eos_token_id: Any = None, **_kw: Any
    ) -> list[list[int]]:
        i = call_idx["n"]
        call_idx["n"] += 1
        src = script_t if i == 0 else script_s
        return [seq[:max_new_tokens] for seq in src[: len(prompts)]]

    probs_pipe = [
        {"problem_id": f"id_{i}", "prompt_ids": [1, 2, 3], "gold_answer": "42", "prompt_initial_think_depth": 1}
        for i in range(4)
    ]
    out_pipe = tmp_path / "pipe_full.json"
    cfg_p = ReasoningObservatoryConfigV80(
        max_new_tokens_short=32, max_new_tokens_long=32, batch_size=4, max_seq_len=64,
        vocab_chunk_size=16, grassmann_ks=(4,), use_cuda_graph=False,
    )
    with monkeypatch.context() as mp:
        mp.setattr("chord_v80.reasoning_anatomy.stage1_eval.batched_generate_all_v80", _scripted_gen)
        mp.setattr("chord_v80.reasoning_anatomy.pipeline.batched_generate_all_v80", _scripted_gen)
        rep_full = run_observatory_pipeline_v80(
            t_mod, s_mod, probs_pipe, [[1, 2, 3, 4]], tok, cfg_p,
            device=torch.device("cpu"), dtype=torch.float32, output_json=out_pipe,
            provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True, eos_token_ids=(eos_id,),
        )
    part_file = Path(f"{out_pipe}.partial.json")
    assert out_pipe.is_file() and part_file.is_file()
    # Assert BOTH top-level & per-budget resolved_eos_token_ids on full & partial checkpoints (kills R2 EOS mutants!).
    for ckpt_p in (out_pipe, part_file):
        ckpt_d = loads_strict_rfc8259(ckpt_p.read_text(encoding="utf-8"))
        assert ckpt_d["resolved_eos_token_ids"] == [eos_id]
        assert ckpt_d["stage1_dual_prefix_and_fcd"]["32"]["resolved_eos_token_ids"] == [eos_id]
    re_full = recensus_report_file_v80(out_pipe)
    re_part = recensus_report_file_v80(part_file)
    re_twice = recensus_report_v80(re_full)
    # Normal non-changing re-census MUST preserve Stage 1/2/3 causal evidence intact!
    assert re_full["stage1_dual_prefix_and_fcd"]["32"]["fcd_vs_benign_comparison"] is not None
    assert "causal_evidence_invalidated_by_recensus" not in re_full["stage1_dual_prefix_and_fcd"]["32"]
    for arm in ("teacher", "student"):
        on_arm = rep_full["stage1_dual_prefix_and_fcd"]["32"][arm]
        for off_rep in (re_full, re_part, re_twice):
            off_arm = off_rep["stage1_dual_prefix_and_fcd"]["32"][arm]
            assert off_arm["failure_mode_census"] == on_arm["failure_mode_census"]
            assert off_arm["strict_outcome_counts"] == on_arm["strict_outcome_counts"]
            assert off_arm["strict_accuracy_excluding_truncated"] == on_arm["strict_accuracy_excluding_truncated"]

    # 2. Legacy report without gen_is_numeric: role-reconstructed numeric IDs, duplicate-EOS role/score truncation,
    #    legacy gold_in_trace = correct_fallback or correct_strict, Stage 3 sync (kills Mutant #9!) & derived recompute!
    legacy_ids_t0 = [30, 31, 32, eos_id, eos_id]
    legacy_roles_t0 = ["prose_other", "think_delimiter_format", "digit_number", "prose_other", "prose_other"]
    # p1: globally repeated digit token 55 hidden as repeat_loop_token in tail, recovered from p0/student digit_number!
    legacy_ids_t1 = [55] + [1, 2, 3, 4] * 16 + list(range(200, 231)) + list(range(200, 231)) + [299]
    legacy_roles_t1 = ["repeat_loop_token"] * len(legacy_ids_t1)
    legacy_ids_s0 = [55] + [7, 8, 9, 10] * 10
    legacy_roles_s0 = ["digit_number"] + ["repeat_loop_token"] * 40

    legacy_rep: dict[str, Any] = {
        "schema_version": "chord.v8_0.reasoning_anatomy.v1",
        "stage1_dual_prefix_and_fcd": {
            "128": {
                "budget": 128,
                "n_diverged": 2,
                "n_teacher_right_student_wrong": 0,
                "post_divergence_recovery_rate": 0.0,
                "teacher": {
                    "n_problems": 2, "strict_accuracy": 0.5, "fallback_accuracy": 0.0,
                    "thinking_closure_rate": 0.5, "failure_mode_census": {"correct": 1, "repetition_loop": 1},
                    "records": [
                        {
                            "problem_id": "p0", "gen_ids": legacy_ids_t0, "gen_len": 5, "hit_max_tokens": False,
                            "correct_strict": True, "correct_fallback": False, "closed_think": True,
                            "max_ngram_repeat": 1, "failure_mode": "correct", "strict_pred": "42", "fallback_pred": "9",
                        },
                        {
                            "problem_id": "p1", "gen_ids": legacy_ids_t1, "gen_len": 128, "hit_max_tokens": True,
                            "correct_strict": False, "correct_fallback": False, "closed_think": False,
                            "max_ngram_repeat": 16, "failure_mode": "repetition_loop", "strict_pred": None,
                            "fallback_pred": None,
                        },
                    ],
                },
                "student": {
                    "n_problems": 2, "strict_accuracy": 0.0, "fallback_accuracy": 0.0,
                    "thinking_closure_rate": 1.0, "failure_mode_census": {"repetition_loop": 2},
                    "records": [
                        {
                            "problem_id": "p0", "gen_ids": legacy_ids_s0, "gen_len": 41, "hit_max_tokens": True,
                            "correct_strict": False, "correct_fallback": False, "closed_think": True,
                            "max_ngram_repeat": 10, "failure_mode": "repetition_loop", "strict_pred": None,
                            "fallback_pred": None,
                        },
                        {
                            "problem_id": "p1", "gen_ids": [w_cl, w_hs, w_42, eos_id], "gen_len": 4,
                            "hit_max_tokens": False, "correct_strict": False, "correct_fallback": False,
                            "closed_think": True, "max_ngram_repeat": 1, "failure_mode": "repetition_loop",
                            "strict_pred": None, "fallback_pred": None,
                        },
                    ],
                },
                "per_problem_token_scores": [
                    {
                        "problem_id": "p0", "t0_raw_divergence": 0,
                        "teacher_prefix": {"roles": legacy_roles_t0, "kl_forward": [0.1] * 5},
                        "student_prefix": {"roles": legacy_roles_s0},
                    },
                    {
                        "problem_id": "p1", "t0_raw_divergence": 0,
                        "teacher_prefix": {"roles": legacy_roles_t1},
                        "student_prefix": None,
                    },
                ],
            }
        },
        "stage3_causal_localization": {
            "128": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 0.5, "failure_mode_census": {"correct": 1, "repetition_loop": 1}},
                    "S": {"strict_accuracy": 0.0, "failure_mode_census": {"repetition_loop": 2}},
                    "Swap_VocabOnly": {"strict_accuracy": 0.0, "failure_mode_census": {"repetition_loop": 2}},
                    "Swap_BackboneOnly": {
                        "strict_accuracy": 0.0,
                        "records": [
                            {
                                "problem_id": "p0", "gen_ids": [], "hit_max_tokens": False,
                                "correct_strict": False, "correct_fallback": False, "closed_think": False,
                                "failure_mode": "repetition_loop",
                            }
                        ],
                    },
                },
                "macro_swap_interaction": {"delta_acc_full_S": 0.0},
            }
        },
        "run_provenance": {
            "extra": {"resolved_eos_token_ids": [eos_id]},
            "dataset_splits": {"gsm8k_eval_content": [{"id": "p0", "gold": "42"}, {"id": "p1", "gold": "42"}]},
        },
    }
    snap = copy.deepcopy(legacy_rep)
    re_leg = recensus_report_v80(legacy_rep)
    assert legacy_rep == snap
    # Internal EOS truncated p0 roles 5 -> 4 so second recensus is strictly idempotent!
    p0_roles = re_leg["stage1_dual_prefix_and_fcd"]["128"]["per_problem_token_scores"][0]["teacher_prefix"]["roles"]
    assert len(p0_roles) == 4
    re_leg_2 = recensus_report_v80(re_leg)
    assert re_leg_2["stage1_dual_prefix_and_fcd"]["128"]["teacher"]["failure_mode_census"] == (
        re_leg["stage1_dual_prefix_and_fcd"]["128"]["teacher"]["failure_mode_census"]
    )
    t_leg = re_leg["stage1_dual_prefix_and_fcd"]["128"]["teacher"]
    # p0 has correct_strict=True, correct_fallback=False -> gold_in_trace MUST be True!
    assert t_leg["records"][0]["gold_in_trace"] is True
    # p1 recovered digit token 55 from student roles -> reclassified repetition_loop -> reverify_truncation!
    assert t_leg["records"][1]["numeric_signal_source"] == "roles_reconstructed_numeric"
    assert t_leg["failure_mode_census"] == {"correct": 1, "reverify_truncation": 1}
    # Kills Mutant #9 (corrupting Stage 3 strict_truncated_rate sync) & checks non-T/S arm with saved records!
    m_arms = re_leg["stage3_causal_localization"]["128"]["macro_swap_arms"]
    assert m_arms["T"]["strict_truncated_rate"] == 0.5 and m_arms["T"]["strict_wrong_rate"] == 0.0
    assert m_arms["T"]["strict_accuracy_excluding_truncated"] == 1.0
    assert m_arms["Swap_BackboneOnly"]["failure_mode_census"] == {"unclosed_think_truncation": 1}
    assert re_leg["posthoc_recensus"]["non_ts_macro_arms_without_saved_records"] == ["128:Swap_VocabOnly"]

    # 3. Tokenizer+gold re-parse updates student p1 (0 -> 1); summary-only Swap_VocabOnly invalidates interaction!
    re_tok = recensus_report_v80(
        legacy_rep, tokenizer=tok, gold_answers={"p0": "42", "p1": "42"}, initial_think_depths={"p1": 1}
    )
    s1_tok = re_tok["stage1_dual_prefix_and_fcd"]["128"]
    assert s1_tok["student"]["strict_accuracy"] == 0.5
    assert s1_tok["student"]["records"][1]["prompt_initial_think_depth"] == 1
    assert s1_tok["post_divergence_recovery_rate"] == 0.5
    assert s1_tok["n_teacher_right_student_wrong"] == 0
    s3_tok = re_tok["stage3_causal_localization"]["128"]
    assert s3_tok["macro_swap_interaction"] is None
    assert s3_tok["causal_evidence_invalidated_by_recensus"] is True
    assert s3_tok["macro_swap_arms"]["Swap_VocabOnly"]["strict_accuracy"] is None

    # 4. Path collision guard (same path AND symlink alias) + CLI round-trip!
    in_f = tmp_path / "saved_leg.json"
    out_f = tmp_path / "out_leg.json"
    sym_f = tmp_path / "alias_leg.json"
    in_txt = dumps_strict_rfc8259(legacy_rep, indent=2) + "\n"
    in_f.write_text(in_txt, encoding="utf-8")
    sym_f.symlink_to(in_f)
    with pytest.raises(ValueError, match="overwrite"):
        recensus_report_file_v80(in_f, output_json=in_f)
    with pytest.raises(ValueError, match="overwrite"):
        recensus_report_file_v80(in_f, output_json=sym_f)
    assert main(["--recensus-json", str(in_f), "--output-json", str(in_f)]) == 1
    assert main(["--recensus-json", str(in_f), "--output-json", str(sym_f)]) == 1
    assert in_f.read_text(encoding="utf-8") == in_txt
    assert main(["--recensus-json", str(in_f), "--output-json", str(out_f)]) == 0
    out_d = loads_strict_rfc8259(out_f.read_text(encoding="utf-8"))
    assert out_d["posthoc_recensus"]["source_report_sha256"] == hashlib.sha256(in_txt.encode("utf-8")).hexdigest()

    # 5. Strict schema validation across summarize_arm_records_v80, recensus_arm_records_v80 & recensus_report_v80!
    assert summarize_arm_records_v80([])["strict_accuracy_excluding_truncated"] is None
    base_ok = {"hit_max_tokens": False, "correct_strict": False, "correct_fallback": False, "closed_think": True}
    for bad_sum in (
        ["not_a_dict"],
        [{**base_ok, "correct_strict": "false", "failure_mode": "correct"}],
        [base_ok],
        [{**base_ok, "correct_strict": True, "failure_mode": "correct", "strict_outcome": "truncated"}],
        [{**base_ok, "failure_mode": "math_semantic_error", "strict_outcome": "correct"}],
        [{**base_ok, "failure_mode": "math_semantic_error", "strict_outcome": "bogus"}],
        [{**base_ok, "failure_mode": "math_semantic_error", "strict_outcome": 123}],
    ):
        with pytest.raises(ValueError):
            summarize_arm_records_v80(bad_sum)  # type: ignore[arg-type]

    no_hit = {"correct_strict": False, "correct_fallback": False, "closed_think": True}
    for bad_arm in (
        "not_a_dict",
        {},
        {"records": ["bad"]},
        {"records": [{}]},
        {"records": [{"problem_id": "p", **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": [False], **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": [-1], **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": [1.5], **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": "12", **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], "gen_is_numeric": ["x"], **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], "gen_is_numeric": [True, False], **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok, "correct_strict": "false"}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], **no_hit}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok, "hit_max_tokens": "false"}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok}, {"problem_id": "p", "gen_ids": [2], **base_ok}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok, "prompt_initial_think_depth": {}}]},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok}], "failure_mode_census": "bad"},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok}], "failure_mode_census": {"correct": "1"}},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok}], "failure_mode_census": {"correct": True}},
        {"records": [{"problem_id": "p", "gen_ids": [1], **base_ok}], "failure_mode_census": {1: 2}},
    ):
        with pytest.raises(ValueError):
            recensus_arm_records_v80(bad_arm)  # type: ignore[arg-type]

    valid_arm = {"records": [{"problem_id": "p", "gen_ids": [1, 2], **base_ok}]}
    with pytest.raises(ValueError, match="tokenizer"):
        recensus_arm_records_v80(valid_arm, gold_answers={"p": "9"})
    with pytest.raises(ValueError, match="initial_think_depths"):
        recensus_arm_records_v80(valid_arm, initial_think_depths=["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="initial_think_depths"):
        recensus_arm_records_v80(valid_arm, initial_think_depths={"p": {}})  # type: ignore[dict-item]
    for bad_pp in (
        "bad",
        [123],
        [{"problem_id": "p", "teacher_prefix": "bad"}],
        [{"problem_id": "p", "teacher_prefix": {"roles": "ab"}}],
        [{"problem_id": "p", "teacher_prefix": {"roles": [1, 2]}}],
        [{"problem_id": "p", "teacher_prefix": {"roles": ["a"]}}],
        [{"problem_id": "p", "t0_raw_divergence": "false"}],
        [{"problem_id": "p", "t0_raw_divergence": True}],
        [{"problem_id": "p", "teacher_prefix": None}, {"problem_id": "p", "teacher_prefix": None}],
        [{"problem_id": "p", "teacher_prefix": {"kl_forward": [0.1, 0.2, 0.3]}}],
        [{"problem_id": "p", "teacher_prefix": {"kl_forward": "bad"}}],
        [{"problem_id": "p", "teacher_prefix": {"top1_disagree": [False, False, True]}}],
        [{"problem_id": "p", "teacher_prefix": {"custom_scores": [1, 2, 3]}}],
        # R5 (R4-05): correct-length score arrays with malformed element types / non-finite / huge-int / out-of-range!
        [{"problem_id": "p", "teacher_prefix": {"kl_forward": [0.1, "bad"]}}],
        [{"problem_id": "p", "teacher_prefix": {"kl_forward": [True, False]}}],
        [{"problem_id": "p", "teacher_prefix": {"kl_forward": [0.1, 10**400]}}],
        [{"problem_id": "p", "teacher_prefix": {"kl_forward": [0.1, float("nan")]}}],
        [{"problem_id": "p", "teacher_prefix": {"kl_forward": [0.1, float("inf")]}}],
        [{"problem_id": "p", "teacher_prefix": {"top2_mass_teacher": [0.5, 2.0]}}],
        [{"problem_id": "p", "teacher_prefix": {"student_rank_of_teacher_top1": [-1, 0]}}],
        [{"problem_id": "p", "teacher_prefix": {"student_rank_of_teacher_top1": [True, 0]}}],
        [{"problem_id": "p", "teacher_prefix": {"student_rank_of_teacher_top1": [0.5, 0]}}],
        [{"problem_id": "p", "teacher_prefix": {"top1_disagree": [1, 0]}}],
        [{"problem_id": "p", "teacher_prefix": {"top1_disagree": ["true", False]}}],
    ):
        with pytest.raises(ValueError):
            recensus_arm_records_v80(valid_arm, per_problem_token_scores=bad_pp)  # type: ignore[arg-type]

    for bad_rep in (
        {},
        {"stage1_dual_prefix_and_fcd": {"768": "bad"}},
        {"stage1_dual_prefix_and_fcd": {"768": {}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": "bad"}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "per_problem_token_scores": "bad"}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "budget": "bad"}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "budget": 0}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "problem_gold_answers": "bad"}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "problem_gold_answers": {"p": 42}}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}, "resolved_eos_token_ids": "0"},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}, "resolved_eos_token_ids": 1.5},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}, "resolved_eos_token_ids": {0: "x"}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "resolved_eos_token_ids": "0"}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "student": valid_arm, "n_diverged": "false"}}},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}, "stage2_subspace_and_state_geometry": "bad"},
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage2_subspace_and_state_geometry": {"768": "bad"},
        },
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}, "stage3_causal_localization": "bad"},
        {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}, "stage3_causal_localization": {"768": "bad"}},
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {"768": {"macro_swap_arms": "bad"}},
        },
        # R4: unconditional macro validation (no interaction key, incomplete core arms, out-of-range, 10**400 int)!
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {"768": {"macro_swap_arms": {"Swap_FFNOnly": {}}}},
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {
                "768": {"macro_swap_arms": {"Swap_BackboneOnly": {"records": "bad", "strict_accuracy": 0.5}}}
            },
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {
                "768": {"macro_swap_arms": {"T": {"strict_accuracy": 0.0}, "Swap_FFNOnly": {}}}
            },
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {"768": {"macro_swap_arms": {"Swap_VocabOnly": {"strict_accuracy": 2.0}}}},
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {
                "768": {"macro_swap_arms": {"Swap_VocabOnly": {"strict_accuracy": -0.1}}}
            },
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {
                "768": {"macro_swap_arms": {"Swap_VocabOnly": {"strict_accuracy": 10**400}}}
            },
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}},
            "stage3_causal_localization": {
                "768": {"macro_swap_arms": {"Swap_VocabOnly": {"strict_accuracy": float("nan")}}}
            },
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "student": valid_arm}},
            "stage3_causal_localization": {
                "768": {
                    "macro_swap_arms": {
                        "T": {"strict_accuracy": 0.0},
                        "S": {"strict_accuracy": 0.0},
                        "Swap_VocabOnly": {"strict_accuracy": 0.0},
                        "Swap_BackboneOnly": {"strict_accuracy": 0.0},
                        "Swap_FFNOnly": {},
                    },
                    "macro_swap_interaction": {},
                }
            },
        },
        {
            "stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm, "student": valid_arm}},
            "stage3_causal_localization": {
                "768": {
                    "macro_swap_arms": {
                        "T": {"strict_accuracy": 0.0},
                        "S": {"strict_accuracy": 0.0},
                        "Swap_VocabOnly": {"strict_accuracy": 0.0},
                        "Swap_BackboneOnly": {"strict_accuracy": 0.0},
                        "Swap_AttnOnly": {"strict_accuracy": "bad"},
                    },
                    "macro_swap_interaction": {},
                }
            },
        },
    ):
        with pytest.raises(ValueError):
            recensus_report_v80(bad_rep)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tokenizer"):
        recensus_report_v80({"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}}, gold_answers={"p": "9"})
    # Verify CLI rejects malformed schema probes with RC=1 (string EOS & role-less KL length mismatch)!
    bad_schema_f = tmp_path / "bad_schema.json"
    bad_schema_f.write_text(
        dumps_strict_rfc8259(
            {"stage1_dual_prefix_and_fcd": {"768": {"teacher": valid_arm}}, "resolved_eos_token_ids": "0"}
        ),
        encoding="utf-8",
    )
    assert main(["--recensus-json", str(bad_schema_f)]) == 1
    bad_kl_f = tmp_path / "bad_kl.json"
    bad_kl_f.write_text(
        dumps_strict_rfc8259(
            {
                "stage1_dual_prefix_and_fcd": {
                    "768": {
                        "teacher": valid_arm,
                        "per_problem_token_scores": [
                            {"problem_id": "p", "teacher_prefix": {"kl_forward": [0.1, 0.2, 0.3]}}
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert main(["--recensus-json", str(bad_kl_f)]) == 1

    bad_list_f = tmp_path / "list.json"
    bad_list_f.write_text("[1, 2]\n", encoding="utf-8")
    assert main(["--recensus-json", str(tmp_path / "missing.json")]) == 1
    assert main(["--recensus-json", str(bad_list_f)]) == 1
    ev_direct = evaluate_arm_traces_v80(
        [[w_cl, w_hs, w_42, eos_id], [w_hs, w_42, eos_id]], probs_pipe[:2], tok, budget=8, eos_token_id=eos_id
    )
    re_direct = recensus_arm_records_v80(ev_direct, budget=8, eos_token_ids=eos_id, prior_eos_token_ids=eos_id)
    assert re_direct["failure_mode_census"] == ev_direct["failure_mode_census"]
    assert re_direct["strict_outcome_counts"] == ev_direct["strict_outcome_counts"]

    # Minimal partial report without provenance/Stage3/scores/EOS + non-digit budget key + Stage 3 partial arms!
    min_rec = {
        "problem_id": "m0", "gen_ids": [1, 2, 3], "hit_max_tokens": False,
        "correct_strict": False, "correct_fallback": False, "closed_think": True, "failure_mode": "math_semantic_error",
    }
    min_rep: dict[str, Any] = {
        "stage1_dual_prefix_and_fcd": {
            "custom": {"teacher": {"records": [min_rec], "failure_mode_census": {"math_semantic_error": 1}}},
            "8": {
                "teacher": {"records": [min_rec]},
                "student": {"records": [min_rec]},
                "per_problem_token_scores": [{"problem_id": "extra_unmatched", "teacher_prefix": None}],
            },
        },
        "stage3_causal_localization": {
            "custom": {},
            "8": {"macro_swap_arms": {"T": {"strict_accuracy": 0.0}}, "macro_swap_interaction": {}},
        },
    }
    re_min = recensus_report_v80(min_rep)
    assert set(re_min["posthoc_recensus"]["budgets_recensused"]) == {"custom", "8"}
    re_min_eos = recensus_report_v80(min_rep, eos_token_ids=(eos_id,))
    assert re_min_eos["resolved_eos_token_ids"] == [eos_id]


def test_recensus_gold_override_idempotence_causal_invalidation_and_roleless_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify R3: 4-step gold-override idempotence, Stage 1/2/3 & divergence sync/invalidation, roleless legacy."""
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, dtype=torch.float32
    )
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_cl, w_hs, w_42, w_9, w_w = tok.encode_words(["</think>", "####", "42", "9", "wait"])

    # 1. Two-problem pipeline report: g0 (T=wrong, S=wrong), g1 (T=42 right, S=9 wrong -> FCD pivot + patches!).
    script_t = [[w_w, 12, 13, eos_id], [w_cl, w_hs, w_42, eos_id]]
    script_s = [[w_w, 14, 15, eos_id], [w_cl, w_hs, w_9, eos_id]]
    call_idx = {"n": 0}

    def _gen_g(
        _dec: Any, prompts: Any, *, max_new_tokens: int, eos_token_id: Any = None, **_kw: Any
    ) -> list[list[int]]:
        i = call_idx["n"]
        call_idx["n"] += 1
        src = script_t if i == 0 else script_s
        return [seq[:max_new_tokens] for seq in src[: len(prompts)]]

    probs_g = [
        {"problem_id": "g0", "prompt_ids": [1, 2, 3], "gold_answer": "42", "prompt_initial_think_depth": 1},
        {"problem_id": "g1", "prompt_ids": [1, 2, 4], "gold_answer": "42", "prompt_initial_think_depth": 1},
    ]
    cfg_g = ReasoningObservatoryConfigV80(
        max_new_tokens_short=16, max_new_tokens_long=16, batch_size=2, max_seq_len=64,
        vocab_chunk_size=16, grassmann_ks=(4,), use_cuda_graph=False,
    )
    with monkeypatch.context() as mp:
        mp.setattr("chord_v80.reasoning_anatomy.stage1_eval.batched_generate_all_v80", _gen_g)
        mp.setattr("chord_v80.reasoning_anatomy.pipeline.batched_generate_all_v80", _gen_g)
        rep_g = run_observatory_pipeline_v80(
            t_mod, s_mod, probs_g, [[1, 2, 3, 4]], tok, cfg_g,
            device=torch.device("cpu"), dtype=torch.float32, output_json=tmp_path / "gold_pipe.json",
            provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True, eos_token_ids=(eos_id,),
        )
    s1_orig = rep_g["stage1_dual_prefix_and_fcd"]["16"]
    assert s1_orig["student"]["strict_accuracy"] == 0.0 and s1_orig["n_teacher_right_student_wrong"] == 1
    assert len(s1_orig["fcd_pivots"]) == 1

    # Step 1: Gold override {"g1": "9"} with tokenizer -> Student acc 50%, T right S wrong 0, Stage 1/2/3 invalidated!
    re_g1 = recensus_report_v80(rep_g, tokenizer=tok, gold_answers={"g1": "9"})
    # Step 2: 2nd re-census WITHOUT tokenizer -> stays 9 / 9 / 50%!
    re_g2 = recensus_report_v80(re_g1)
    # Step 3: 2nd re-census WITH tokenizer & NO explicit gold_answers (from BOTH re_g1 & re_g2) -> stays 9 / 9 / 50%!
    re_g3 = recensus_report_v80(re_g1, tokenizer=tok)
    re_g4 = recensus_report_v80(re_g2, tokenizer=tok)
    for rep_step in (re_g1, re_g2, re_g3, re_g4):
        s1_st = rep_step["stage1_dual_prefix_and_fcd"]["16"]
        s2_st = rep_step["stage2_subspace_and_state_geometry"]["16"]
        s3_st = rep_step["stage3_causal_localization"]["16"]
        assert s1_st["problem_gold_answers"]["g1"] == "9"
        assert s1_st["teacher"]["records"][1]["gold_answer"] == "9"
        assert s1_st["student"]["records"][1]["gold_answer"] == "9"
        assert s1_st["student"]["strict_accuracy"] == 0.5
        assert s1_st["teacher"]["strict_accuracy"] == 0.0
        assert s1_st["n_teacher_right_student_wrong"] == 0
        assert s1_st["post_divergence_recovery_rate"] == 0.5
        assert s1_st["fcd_pivots"] == [] and s1_st["n_fcd_pivots_bracket_verified"] == 0
        assert s1_st["n_fcd_pivots_earliest_certified"] == 0 and s1_st["single_token_swap_rescue_rate"] is None
        assert s1_st["fcd_vs_benign_comparison"] is None and s1_st["causal_evidence_invalidated_by_recensus"] is True
        assert s2_st["gdn_and_full_attn_at_pivots"] is None and s2_st["logit_flip_attribution"] is None
        assert s2_st["layer_geometry"] is None and s2_st["causal_evidence_invalidated_by_recensus"] is True
        assert s3_st["surgical_patches"] is None and s3_st["single_layer_causal_sweep"] is None
        assert s3_st["causal_evidence_invalidated_by_recensus"] is True
        # R4 P0: summary-only Stage 3 swap arms & macro_swap_interaction MUST be invalidated under changed gold!
        assert s3_st["macro_swap_interaction"] is None
        assert s3_st["macro_swap_arms"]["Swap_VocabOnly"]["strict_accuracy"] is None
        assert s3_st["macro_swap_arms"]["Swap_VocabOnly"]["causal_evidence_invalidated_by_recensus"] is True
        assert "stage3.macro_swap_interaction" in s1_st["invalidated_causal_fields"]

    # R4 P0 Witness 1B: gold changes while T/S accuracy unchanged -> summary-only macro interaction STILL invalidates!
    re_unch = recensus_report_v80(rep_g, tokenizer=tok, gold_answers={"g0": "9"})
    assert re_unch["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
    assert re_unch["stage3_causal_localization"]["16"]["causal_evidence_invalidated_by_recensus"] is True
    assert re_unch["stage1_dual_prefix_and_fcd"]["16"]["causal_evidence_invalidated_by_recensus"] is True

    # R4 P0 Witness 1C: when all 4 swap arms carry saved records, gold override recomputes EXACT -0.5 residual!
    rep_g_recs = copy.deepcopy(rep_g)
    s_recs_copy = copy.deepcopy(rep_g_recs["stage1_dual_prefix_and_fcd"]["16"]["student"]["records"])
    for mk in ("Swap_VocabOnly", "Swap_BackboneOnly", "Swap_FFNOnly", "Swap_AttnOnly"):
        rep_g_recs["stage3_causal_localization"]["16"]["macro_swap_arms"][mk]["records"] = copy.deepcopy(s_recs_copy)
    re_g_exact = recensus_report_v80(rep_g_recs, tokenizer=tok, gold_answers={"g1": "9"})
    inter_ex = re_g_exact["stage3_causal_localization"]["16"]["macro_swap_interaction"]
    assert inter_ex is not None
    assert abs(inter_ex["delta_acc_full_S"] - 0.5) < 1e-12
    assert abs(inter_ex["delta_acc_vocab_only"] - 0.5) < 1e-12
    assert abs(inter_ex["delta_acc_backbone_only"] - 0.5) < 1e-12
    assert abs(inter_ex["delta_acc_ffn_only"] - 0.5) < 1e-12
    assert abs(inter_ex["delta_acc_attn_only"] - 0.5) < 1e-12
    assert re_g_exact["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_AttnOnly"]["strict_accuracy"] == 0.5
    assert abs(inter_ex["reasoning_interaction_residual"] - (-0.5)) < 1e-12

    # Flipping Student back True -> False via gold override invalidates benign-flip summary cleanly!
    rep_benign = copy.deepcopy(rep_g)
    rep_benign["stage1_dual_prefix_and_fcd"]["16"]["fcd_vs_benign_comparison"] = {"benign_flips": {"count": 1}}
    rep_benign["stage1_dual_prefix_and_fcd"]["16"]["student"]["records"][1]["correct_strict"] = True
    re_ben = recensus_report_v80(rep_benign, tokenizer=tok, gold_answers={"g1": "42"})
    assert re_ben["stage1_dual_prefix_and_fcd"]["16"]["fcd_vs_benign_comparison"] is None

    # 2. R4 P0: internal EOS discarding non-EOS tokens ("wait <eos> #### 42") FAILS CLOSED without tokenizer,
    #    and re-parses cleanly WITH tokenizer (strict_pred=None, correct_strict=False, T-right/S-wrong=1, recovery=0)!
    base_f = {
        "hit_max_tokens": False, "correct_fallback": False, "closed_think": True, "failure_mode": "math_semantic_error"
    }
    post_eos_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "budget": 16, "n_diverged": 1, "n_teacher_right_student_wrong": 0,
                "post_divergence_recovery_rate": 1.0,
                "problem_gold_answers": {"e0": "42"},
                "teacher": {
                    "records": [
                        {
                            "problem_id": "e0", "gen_ids": [w_cl, w_hs, w_42, eos_id],
                            "hit_max_tokens": False, "correct_strict": True, "correct_fallback": True,
                            "closed_think": True, "strict_pred": "42", "failure_mode": "correct",
                            "prompt_initial_think_depth": 1,
                        }
                    ]
                },
                "student": {
                    "records": [
                        {
                            "problem_id": "e0", "gen_ids": [w_w, eos_id, w_hs, w_42],
                            "hit_max_tokens": False, "correct_strict": True, "correct_fallback": True,
                            "closed_think": True, "strict_pred": "42", "failure_mode": "correct",
                            "prompt_initial_think_depth": 0,
                        }
                    ]
                },
                "per_problem_token_scores": [
                    {
                        "problem_id": "e0", "t0_raw_divergence": 0,
                        "teacher_prefix": {"kl_forward": [0.1, 0.2, 0.3, 0.4]},
                        "student_prefix": {
                            "kl_forward": [0.1, 0.2, 0.3, 0.4], "top1_disagree": [True, False, False, False]
                        },
                    }
                ],
            }
        },
    }
    with pytest.raises(ValueError, match="internal EOS truncated non-EOS"):
        recensus_report_v80(post_eos_rep)
    re_pe = recensus_report_v80(post_eos_rep, tokenizer=tok)
    s1_pe = re_pe["stage1_dual_prefix_and_fcd"]["16"]
    assert s1_pe["student"]["records"][0]["gen_ids"] == [w_w, eos_id]
    assert s1_pe["student"]["records"][0]["strict_pred"] is None
    assert s1_pe["student"]["records"][0]["correct_strict"] is False
    assert s1_pe["n_teacher_right_student_wrong"] == 1 and s1_pe["post_divergence_recovery_rate"] == 0.0
    # Role-less score arrays truncated 4 -> 2 cleanly even when roles absent!
    assert len(s1_pe["per_problem_token_scores"][0]["student_prefix"]["kl_forward"]) == 2
    assert len(s1_pe["per_problem_token_scores"][0]["student_prefix"]["top1_disagree"]) == 2

    # Internal EOS truncation eliminates false divergence on d0 ([w_cl,w_hs,w_42,eos,7] vs [...,eos,8] with tok),
    # recomputes t0_raw_divergence=None, n_diverged 3->2, recovery 2/3->1/2, invalidates stale role metrics,
    # AND duplicate-EOS truncation without tokenizer truncates role-less KL arrays & recomputes n_diverged=99!
    div_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "budget": 16,
                "n_diverged": 3,
                "post_divergence_recovery_rate": 2.0 / 3.0,
                "fcd_pivots": [{"problem_id": "d0", "t_star_fcd": 3}],
                "role_metrics_teacher_prefix": {"prose_other": {"count": 4}},
                "role_metrics_student_prefix": {"prose_other": {"count": 4}},
                "teacher": {
                    "records": [
                        {"problem_id": "d0", "gen_ids": [1, 2, eos_id, eos_id], "correct_strict": True, **base_f},
                        {"problem_id": "d1", "gen_ids": [1, 3, eos_id], "correct_strict": True, **base_f},
                        {"problem_id": "d2", "gen_ids": [1, 4, eos_id], "correct_strict": True, **base_f},
                    ]
                },
                "student": {
                    "records": [
                        {"problem_id": "d0", "gen_ids": [1, 2, eos_id], "correct_strict": True, **base_f},
                        {"problem_id": "d1", "gen_ids": [1, 5, eos_id], "correct_strict": True, **base_f},
                        {"problem_id": "d2", "gen_ids": [1, 6, eos_id], "correct_strict": False, **base_f},
                    ]
                },
                "per_problem_token_scores": [
                    {
                        "problem_id": "d0", "t0_raw_divergence": 3,
                        "teacher_prefix": {
                            "kl_forward": [0.1, 0.2, 0.3, 0.4], "top1_disagree": [False, False, False, True]
                        },
                        "student_prefix": {"roles": ["prose_other"] * 3},
                    },
                    {"problem_id": "d1", "t0_raw_divergence": 1, "teacher_prefix": None, "student_prefix": None},
                    {"problem_id": "d2", "t0_raw_divergence": 1, "teacher_prefix": None, "student_prefix": None},
                ],
            }
        },
    }
    re_div = recensus_report_v80(div_rep)
    s1_d = re_div["stage1_dual_prefix_and_fcd"]["16"]
    assert s1_d["per_problem_token_scores"][0]["t0_raw_divergence"] is None
    assert len(s1_d["per_problem_token_scores"][0]["teacher_prefix"]["kl_forward"]) == 3
    assert len(s1_d["per_problem_token_scores"][0]["teacher_prefix"]["top1_disagree"]) == 3
    assert s1_d["n_diverged"] == 2 and s1_d["post_divergence_recovery_rate"] == 0.5
    assert s1_d["role_metrics_teacher_prefix"] is None
    assert s1_d["fcd_pivots"] == [] and s1_d["causal_evidence_invalidated_by_recensus"] is True

    # Stale n_diverged=99 without post_divergence_recovery_rate key MUST still be recomputed!
    nd_rep = copy.deepcopy(div_rep)
    del nd_rep["stage1_dual_prefix_and_fcd"]["16"]["post_divergence_recovery_rate"]
    nd_rep["stage1_dual_prefix_and_fcd"]["16"]["n_diverged"] = 99
    re_nd = recensus_report_v80(nd_rep)
    assert re_nd["stage1_dual_prefix_and_fcd"]["16"]["n_diverged"] == 2

    # 3. Unconditional legacy_numeric_ids without local saved roles (Teacher record AND saved Stage 3 non-T/S arm)!
    ledger_ids: list[int] = []
    for tens in (1, 2, 3):
        for ones in (1, 2, 3):
            ledger_ids.extend([50, 51, 52, 55, 56, tens, ones, 53, 54])
    ledger_ids.extend([50, 51, 52])
    roleless_rep: dict[str, Any] = {
        "stage1_dual_prefix_and_fcd": {
            "128": {
                "budget": 128,
                "teacher": {
                    "records": [
                        {
                            "problem_id": "led0", "gen_ids": ledger_ids, "hit_max_tokens": True,
                            "correct_strict": False, "correct_fallback": False, "closed_think": False,
                            "failure_mode": "repetition_loop",
                        }
                    ]
                },
                "student": {
                    "records": [
                        {
                            "problem_id": "led0", "gen_ids": [1, 2, 3, 50], "hit_max_tokens": False,
                            "correct_strict": False, "correct_fallback": False, "closed_think": True,
                            "failure_mode": "math_semantic_error",
                        }
                    ]
                },
                "per_problem_token_scores": [
                    {
                        "problem_id": "led0",
                        "teacher_prefix": None,
                        "student_prefix": {"roles": ["digit_number", "digit_number", "digit_number", "prose_other"]},
                    }
                ],
            }
        },
        "stage3_causal_localization": {
            "128": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 0.0},
                    "S": {"strict_accuracy": 0.0},
                    "Swap_BackboneOnly": {
                        "records": [
                            {
                                "problem_id": "led0", "gen_ids": ledger_ids, "hit_max_tokens": True,
                                "correct_strict": False, "correct_fallback": False, "closed_think": False,
                                "failure_mode": "repetition_loop",
                            }
                        ]
                    },
                }
            }
        },
    }
    re_rl = recensus_report_v80(roleless_rep)
    t_rl = re_rl["stage1_dual_prefix_and_fcd"]["128"]["teacher"]["records"][0]
    m_rl = re_rl["stage3_causal_localization"]["128"]["macro_swap_arms"]["Swap_BackboneOnly"]["records"][0]
    assert t_rl["is_repetition_loop"] is False and t_rl["numeric_signal_source"] == "roles_reconstructed_numeric"
    assert m_rl["is_repetition_loop"] is False and m_rl["numeric_signal_source"] == "roles_reconstructed_numeric"


def test_recensus_r5_stage3_population_gold_eos_unmatched_and_mutants(tmp_path: Path) -> None:
    """Verify R5 fixes: R4-01..R4-08 (core/partial arms, rec-gold, T/S records, Holdout, unmatched S3, null prov)."""
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_cl, w_hs, w_42, w_9, w_w = tok.encode_words(["</think>", "####", "42", "9", "wait"])

    def _rec(pid: str, gids: list[int], ok: bool, gold: str | None = None, depth: int = 1) -> dict[str, Any]:
        d: dict[str, Any] = {
            "problem_id": pid, "gen_ids": list(gids), "hit_max_tokens": False,
            "correct_strict": ok, "correct_fallback": ok, "closed_think": True,
            "strict_pred": "42" if ok else "9", "fallback_pred": "42" if ok else "9",
            "failure_mode": "correct" if ok else "math_semantic_error", "prompt_initial_think_depth": depth,
        }
        if gold is not None:
            d["gold_answer"] = gold
        return d

    # Base 2-problem report with 4 complete swap arms (records only on swaps; gold ONLY on T/S records for R4-02!).
    g42, g9 = [w_cl, w_hs, w_42, eos_id], [w_cl, w_hs, w_9, eos_id]
    t_recs = [_rec("p0", g42, True, gold="42"), _rec("p1", g9, False, gold="42")]
    s_recs = [_rec("p0", g42, True, gold="42"), _rec("p1", g9, False, gold="42")]
    sw_recs = [_rec("p0", g42, True, depth=0), _rec("p1", g9, False, depth=0)]
    base_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {"budget": 16, "teacher": {"records": t_recs}, "student": {"records": s_recs}},
        },
        "stage3_causal_localization": {
            "16": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 0.5},
                    "S": {"strict_accuracy": 0.5},
                    "Swap_VocabOnly": {"strict_accuracy": 0.5, "records": copy.deepcopy(sw_recs)},
                    "Swap_BackboneOnly": {"strict_accuracy": 0.5, "records": copy.deepcopy(sw_recs)},
                    "Swap_FFNOnly": {"strict_accuracy": 0.5, "records": copy.deepcopy(sw_recs)},
                    "Swap_AttnOnly": {"strict_accuracy": 0.5, "records": copy.deepcopy(sw_recs)},
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 0.5},
            }
        },
    }

    # 1. R4-01: missing Swap_VocabOnly, empty records=[], only T/S, empty macro_swap_arms, missing macro_swap_arms,
    #    and partial problem subset MUST ALL invalidate macro_swap_interaction -> None (never keep stale +0.5!).
    bad_s3_variants: list[dict[str, Any]] = []
    v_miss = copy.deepcopy(base_rep)
    del v_miss["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_VocabOnly"]
    bad_s3_variants.append(v_miss)
    v_empty_r = copy.deepcopy(base_rep)
    v_empty_r["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_VocabOnly"]["records"] = []
    bad_s3_variants.append(v_empty_r)
    v_ts_only = copy.deepcopy(base_rep)
    v_ts_only["stage3_causal_localization"]["16"]["macro_swap_arms"] = {
        "T": {"strict_accuracy": 0.5}, "S": {"strict_accuracy": 0.5}
    }
    bad_s3_variants.append(v_ts_only)
    v_empty_m = copy.deepcopy(base_rep)
    v_empty_m["stage3_causal_localization"]["16"]["macro_swap_arms"] = {}
    bad_s3_variants.append(v_empty_m)
    v_no_arms = copy.deepcopy(base_rep)
    del v_no_arms["stage3_causal_localization"]["16"]["macro_swap_arms"]
    bad_s3_variants.append(v_no_arms)
    v_partial = copy.deepcopy(base_rep)
    v_partial["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_VocabOnly"]["records"] = [
        copy.deepcopy(sw_recs[0])
    ]
    bad_s3_variants.append(v_partial)
    for var in bad_s3_variants:
        r1 = recensus_report_v80(var, tokenizer=tok, gold_answers={"p0": "9", "p1": "9"})
        r2 = recensus_report_v80(r1)
        assert r1["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        assert r1["stage3_causal_localization"]["16"]["causal_evidence_invalidated_by_recensus"] is True
        assert r2["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    # 2. R4-02: record-level gold from Stage 1 T/S propagates to Stage 3 swap arms (8/8 re-parses under depth change!),
    #    and changing initial_think_depths WITHOUT tokenizer OR without gold FAILS CLOSED with ValueError!
    r_depth = recensus_report_v80(base_rep, tokenizer=tok, initial_think_depths={"p0": 1, "p1": 1})
    for mk in ("Swap_VocabOnly", "Swap_BackboneOnly", "Swap_FFNOnly", "Swap_AttnOnly"):
        arm_d = r_depth["stage3_causal_localization"]["16"]["macro_swap_arms"][mk]
        assert arm_d["recensus_diff"]["used_gold_reparse_count"] == 2
        assert arm_d["strict_accuracy"] == 0.5
    inter_d = r_depth["stage3_causal_localization"]["16"]["macro_swap_interaction"]
    assert inter_d["reasoning_interaction_residual"] == 0.0
    with pytest.raises(ValueError, match="prompt_initial_think_depth"):
        recensus_report_v80(base_rep, initial_think_depths={"p0": 0})
    no_gold_rep = copy.deepcopy(base_rep)
    for arm in ("teacher", "student"):
        for r_item in no_gold_rep["stage1_dual_prefix_and_fcd"]["16"][arm]["records"]:
            r_item.pop("gold_answer", None)
    with pytest.raises(ValueError, match="prompt_initial_think_depth"):
        recensus_report_v80(no_gold_rep, tokenizer=tok, initial_think_depths={"p0": 0})
    bad_gold_rec = copy.deepcopy(base_rep)
    bad_gold_rec["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"][0]["gold_answer"] = 42
    with pytest.raises(ValueError, match="gold_answer"):
        recensus_report_v80(bad_gold_rec)

    # 3. R4-03: stored Stage 3 T.records / S.records enforce internal-EOS protection & record validation!
    for ts_key in ("T", "S"):
        ts_eos_rep = copy.deepcopy(base_rep)
        ts_eos_rep["stage3_causal_localization"]["16"]["macro_swap_arms"][ts_key]["records"] = [
            _rec("p0", [w_w, eos_id, w_hs, w_42], True, gold="42", depth=0),
            _rec("p1", [w_cl, w_hs, w_9, eos_id], False, gold="42", depth=1),
        ]
        with pytest.raises(ValueError, match="internal EOS truncated non-EOS"):
            recensus_report_v80(ts_eos_rep)
        ts_eos_f = tmp_path / f"ts_eos_{ts_key}.json"
        ts_eos_f.write_text(dumps_strict_rfc8259(ts_eos_rep), encoding="utf-8")
        assert main(["--recensus-json", str(ts_eos_f)]) == 1
        re_ts_tok = recensus_report_v80(ts_eos_rep, tokenizer=tok)
        rec0 = re_ts_tok["stage3_causal_localization"]["16"]["macro_swap_arms"][ts_key]["records"][0]
        assert rec0["gen_ids"] == [w_w, eos_id] and rec0["strict_pred"] is None and rec0["correct_strict"] is False
    bad_ts_rec = copy.deepcopy(base_rep)
    bad_ts_rec["stage3_causal_localization"]["16"]["macro_swap_arms"]["T"]["records"] = [123]
    with pytest.raises(ValueError):
        recensus_report_v80(bad_ts_rec)

    # 4. R4-04: extra summary-only Holdout arm alongside 4 complete swap arms does NOT invalidate/resurrect interaction!
    hold_rep = copy.deepcopy(base_rep)
    for sw_k in ("Swap_VocabOnly", "Swap_BackboneOnly", "Swap_FFNOnly", "Swap_AttnOnly"):
        for r_sw in hold_rep["stage3_causal_localization"]["16"]["macro_swap_arms"][sw_k]["records"]:
            r_sw["prompt_initial_think_depth"] = 1
    hold_rep["stage3_causal_localization"]["16"]["macro_swap_arms"]["Holdout"] = {"strict_accuracy": 0.5}
    h1 = recensus_report_v80(hold_rep, tokenizer=tok, gold_answers={"p0": "42", "p1": "9"})
    h2 = recensus_report_v80(h1)
    h3 = recensus_report_v80(h2)
    h4 = recensus_report_v80(h3, tokenizer=tok)
    for hp in (h1, h2, h3, h4):
        s3_h = hp["stage3_causal_localization"]["16"]
        assert s3_h["macro_swap_arms"]["Holdout"]["strict_accuracy"] is None
        assert s3_h["macro_swap_arms"]["Holdout"]["causal_evidence_invalidated_by_recensus"] is True
        assert s3_h["macro_swap_interaction"] is not None
        assert abs(s3_h["macro_swap_interaction"]["reasoning_interaction_residual"] - 0.0) < 1e-12

    # 5. R4-07: unmatched Stage 3 budget "123" unconditionally validated AND invalidated under global basis change!
    for bad_unm in (
        {"macro_swap_arms": {"Swap_FFNOnly": {}}},
        {"macro_swap_arms": {"Swap_VocabOnly": {"strict_accuracy": 10**400}}},
        {"macro_swap_arms": {"Swap_VocabOnly": {"strict_accuracy": True}}},
        {"macro_swap_arms": {"Swap_VocabOnly": {"records": "bad"}}},
        {"macro_swap_arms": "bad"},
        {"macro_swap_arms": {"Swap_VocabOnly": {"records": [123]}}},
    ):
        u_rep = copy.deepcopy(base_rep)
        u_rep["stage3_causal_localization"]["123"] = bad_unm
        with pytest.raises(ValueError):
            recensus_report_v80(u_rep)
    u_valid = copy.deepcopy(base_rep)
    u_valid["stage3_causal_localization"]["123"] = {
        "macro_swap_arms": {
            "T": {"strict_accuracy": 0.5},
            "S": {"strict_accuracy": 0.5, "records": copy.deepcopy(sw_recs)},
        },
        "macro_swap_interaction": {"reasoning_interaction_residual": 0.5},
    }
    u_re = recensus_report_v80(u_valid, tokenizer=tok, gold_answers={"p0": "9", "p1": "9"})
    assert u_re["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    assert u_re["stage3_causal_localization"]["123"]["macro_swap_arms"]["T"]["strict_accuracy"] is None
    assert u_re["stage3_causal_localization"]["123"]["causal_evidence_invalidated_by_recensus"] is True
    assert "unmatched_stage3_invalidated_fields" in u_re["posthoc_recensus"]

    # 6. R4-08 & R4-11 Mutant #2: internal EOS with tokenizer + missing gold (or null provenance gold) FAILS CLOSED!
    eos_nogold: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {"teacher": {"records": [_rec("e0", [w_w, eos_id, w_hs, w_42], True, depth=0)]}}
        },
    }
    with pytest.raises(ValueError, match="internal EOS truncated non-EOS"):
        recensus_report_v80(eos_nogold, tokenizer=tok)
    eos_null_prov = copy.deepcopy(eos_nogold)
    eos_null_prov["run_provenance"] = {"dataset_splits": {"gsm8k_eval_content": [{"id": "e0", "gold": None}]}}
    with pytest.raises(ValueError, match="internal EOS truncated non-EOS"):
        recensus_report_v80(eos_null_prov, tokenizer=tok)
    for bad_prov in (
        {"dataset_splits": {"gsm8k_eval_content": ["not_a_dict"]}},
        {"dataset_splits": {"gsm8k_eval_content": [{"id": 123, "gold": "42"}]}},
        {"dataset_splits": {"gsm8k_eval_content": [{"id": "e0", "gold": True}]}},
        {"dataset_splits": {"gsm8k_eval_content": [{"id": "e0", "gold": 42}]}},
    ):
        bp_rep = copy.deepcopy(base_rep)
        bp_rep["run_provenance"] = bad_prov
        with pytest.raises(ValueError):
            recensus_report_v80(bp_rep)


def test_r6_causal_integrity_parser_and_mutation_killers_v80(tmp_path: Path) -> None:
    """Round 6 closure: R5-01..R5-10 causal integrity, O(N) parser, exact probability/orphan checks, mutants."""
    import time

    from chord_v80.reasoning_anatomy.cli import main

    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_w, w_hs, w_42, w_9, w_cl = tok.encode_words(["wait", "####", "42", "9", "</think>"])

    def _rec(pid: str, gids: list[int], ok: bool, *, gold: str | None = None, depth: int = 0) -> dict[str, Any]:
        r: dict[str, Any] = {
            "problem_id": pid, "gen_ids": list(gids), "gen_len": len(gids), "gen_is_numeric": [False] * len(gids),
            "hit_max_tokens": False, "correct_strict": ok, "correct_fallback": ok, "gold_in_trace": ok,
            "closed_think": True, "strict_pred": "42" if ok else "9", "fallback_pred": "42" if ok else "9",
            "failure_mode": "correct" if ok else "math_semantic_error", "prompt_initial_think_depth": depth,
        }
        if gold is not None:
            r["gold_answer"] = gold
        return r

    # 1. R5-01: absent or None macro_swap_arms MUST invalidate stale interaction under UNCHANGED scoring (4 passes)!
    for arms_mode in ("absent", "none"):
        s3_16: dict[str, Any] = {"macro_swap_interaction": {"reasoning_interaction_residual": 0.5}}
        s3_123: dict[str, Any] = {
            "macro_swap_interaction": {"reasoning_interaction_residual": 0.5},
            "surgical_patches": {"l0": 0.25},
        }
        if arms_mode == "none":
            s3_16["macro_swap_arms"] = None
            s3_123["macro_swap_arms"] = None
        r501_rep: dict[str, Any] = {
            "resolved_eos_token_ids": [eos_id],
            "stage1_dual_prefix_and_fcd": {
                "16": {
                    "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                    "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
                }
            },
            "stage3_causal_localization": {"16": s3_16, "123": s3_123},
        }
        cur = r501_rep
        for p_idx in range(4):
            cur = recensus_report_v80(cur, tokenizer=tok if p_idx == 3 else None)
            for bk in ("16", "123"):
                assert cur["stage3_causal_localization"][bk]["macro_swap_interaction"] is None
                assert cur["stage3_causal_localization"][bk]["causal_evidence_invalidated_by_recensus"] is True
        # Under global basis change, surgical_patches on arms-absent unmatched budget is also invalidated.
        cur_g = recensus_report_v80(r501_rep, tokenizer=tok, gold_answers={"p0": "9"})
        assert cur_g["stage3_causal_localization"]["123"]["surgical_patches"] is None

    # 2. R5-02: changed initial_think_depths invalidates rescue/FCD/Stage2/Stage3 even when T=1.0 & S=0.0 unchanged!
    r502_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_cl, w_hs, w_42, eos_id], True, gold="42", depth=0)]},
                "student": {"records": [_rec("p0", [w_cl, w_hs, w_9, eos_id], False, gold="42", depth=0)]},
                "fcd_pivots": [{"problem_id": "p0", "t_fcd": 0}],
                "single_token_swap_rescue_rate": 1.0,
                "fcd_vs_benign_comparison": {"delta": 1.0},
            }
        },
        "stage2_subspace_and_state_geometry": {"16": {"layer_geometry": {"l0": 1.0}}},
        "stage3_causal_localization": {"16": {"surgical_patches": {"l0": 1.0}}},
    }
    r502_out = recensus_report_v80(r502_rep, tokenizer=tok, initial_think_depths={"p0": 1})
    s1_502 = r502_out["stage1_dual_prefix_and_fcd"]["16"]
    assert s1_502["teacher"]["strict_accuracy"] == 1.0 and s1_502["student"]["strict_accuracy"] == 0.0
    assert s1_502["fcd_pivots"] == [] and s1_502["single_token_swap_rescue_rate"] is None
    assert s1_502["fcd_vs_benign_comparison"] is None and s1_502["causal_evidence_invalidated_by_recensus"] is True
    assert r502_out["stage2_subspace_and_state_geometry"]["16"]["layer_geometry"] is None
    assert r502_out["stage3_causal_localization"]["16"]["surgical_patches"] is None

    # 3. R5-03: unmatched Stage 3 budget "123" whose stored records change via internal EOS (no global override!)
    #    (a) 4 record-bearing core arms recompute exact residual 0.0 (not stale +0.5);
    #    (b) summary-only peer arms are invalidated + interaction set to None.
    r503_recs: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {"teacher": {"records": [_rec("s0", [w_hs, w_42, eos_id], True, gold="42")]}}
        },
        "stage3_causal_localization": {
            "123": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_w, eos_id, w_hs, w_42], True, gold="42")]},
                    "S": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                    "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                    "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 0.5},
                "surgical_patches": {"l0": 0.3},
            }
        },
    }
    r503_a1 = recensus_report_v80(r503_recs, tokenizer=tok)
    r503_a2 = recensus_report_v80(r503_a1)
    for rp in (r503_a1, r503_a2):
        s3_123 = rp["stage3_causal_localization"]["123"]
        assert s3_123["macro_swap_arms"]["T"]["strict_accuracy"] == 0.0
        assert s3_123["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0
        assert s3_123["surgical_patches"] is None
    r503_sum = copy.deepcopy(r503_recs)
    for mk in ("S", "Swap_VocabOnly", "Swap_BackboneOnly"):
        r503_sum["stage3_causal_localization"]["123"]["macro_swap_arms"][mk] = {"strict_accuracy": 0.0}
    r503_b1 = recensus_report_v80(r503_sum, tokenizer=tok)
    r503_b2 = recensus_report_v80(r503_b1)
    for rp in (r503_b1, r503_b2):
        s3_b = rp["stage3_causal_localization"]["123"]
        assert s3_b["macro_swap_interaction"] is None
        assert s3_b["macro_swap_arms"]["S"]["strict_accuracy"] is None
        assert s3_b["causal_evidence_invalidated_by_recensus"] is True

    # 4. R5-04 & R5-09: malformed expression non-leakage (all 10 R5 witnesses + slash/dot/currency) + O(N) timing!
    res_10m3 = extract_gsm8k_answer_v80("<think>10--3", gold_answer="10", hit_max_tokens=True)
    assert res_10m3["strict_pred"] is None and res_10m3["fallback_pred"] is None
    assert res_10m3["gold_in_trace"] is False and res_10m3["failure_mode"] == "reverify_truncation"
    for raw_bad, bad_golds in (
        ("10--3", ("10", "3")), ("10++3", ("10", "3")), ("10+-3", ("10", "3")), ("10-+3", ("10", "3")),
        ("1e+ / 2", ("1", "2")), ("1$-2", ("1", "2")), ("1%+2", ("1", "2")), ("%50", ("50",)), ("1$", ("1",)),
        ("1 / / 2", ("1", "2")), ("/ 2", ("2",)), ("12.,", ("12",)), ("$$50", ("50",)), ("$-$50", ("50",)),
        ("1$2", ("1", "2")), ("1%2", ("1", "2")), ("50%%", ("50",)), ("10-", ("10",)), ("10+1,00", ("10", "1")),
        (r"\frac{1}{2}/3", ("1/2", "3")), (r"\frac{1}{2}e+", ("1/2",)),
    ):
        for ctx_s in (raw_bad, f"<think>{raw_bad}", f"#### {raw_bad}", f"\\boxed{{{raw_bad}}}"):
            for bg in bad_golds:
                out_b = extract_gsm8k_answer_v80(ctx_s, gold_answer=bg, hit_max_tokens=True)
                assert out_b["strict_pred"] is None and out_b["fallback_pred"] is None and not out_b["gold_in_trace"]
    assert extract_gsm8k_answer_v80(r"#### \frac{3}{4}!", gold_answer="3/4")["correct_strict"] is True
    assert extract_gsm8k_answer_v80("10+1e-3 and -10+3 and Wait... 42...", gold_answer="1/1000")["gold_in_trace"]
    t0 = time.perf_counter()
    res_long = extract_gsm8k_answer_v80("1,234," * 2000 + "a", gold_answer="1234")
    assert (time.perf_counter() - t0) < 3.0
    assert res_long["fallback_pred"] is None and res_long["gold_in_trace"] is False

    # 5. R5-05: exact [0.0, 1.0] top2_mass_teacher boundaries (0 slack) + orphaned problem_id / absent arm arrays!
    base_prob_rep: dict[str, Any] = {
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_hs, w_42], True)]},
                "per_problem_token_scores": [
                    {"problem_id": "p0", "teacher_prefix": {"top2_mass_teacher": [0.0, 1.0], "kl_forward": [0.1, 0.2]}}
                ],
            }
        }
    }
    assert recensus_report_v80(base_prob_rep)["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["n_problems"] == 1
    for bad_p in (-5e-324, -1e-7, -1e-6, 1.0000000000000002, 1.0000001, 1.000001):
        bp_rep = copy.deepcopy(base_prob_rep)
        bp_rep["stage1_dual_prefix_and_fcd"]["16"]["per_problem_token_scores"][0]["teacher_prefix"][
            "top2_mass_teacher"
        ] = [0.5, bad_p]
        with pytest.raises(ValueError, match="out of"):
            recensus_report_v80(bp_rep)
        bp_f = tmp_path / f"bad_prob_{abs(hash(bad_p))}.json"
        bp_f.write_text(dumps_strict_rfc8259(bp_rep), encoding="utf-8")
        assert main(["--recensus-json", str(bp_f)]) == 1
    # Orphaned unmatched problem_id & absent student arm score arrays MUST also be validated!
    orphan_pid_rep = copy.deepcopy(base_prob_rep)
    orphan_pid_rep["stage1_dual_prefix_and_fcd"]["16"]["per_problem_token_scores"].append(
        {"problem_id": "ghost_pid", "teacher_prefix": {"top2_mass_teacher": [1.0000001]}}
    )
    with pytest.raises(ValueError, match="out of"):
        recensus_report_v80(orphan_pid_rep)
    absent_arm_rep = copy.deepcopy(base_prob_rep)
    absent_arm_rep["stage1_dual_prefix_and_fcd"]["16"]["per_problem_token_scores"][0]["student_prefix"] = {
        "kl_forward": ["bad_str"]
    }
    with pytest.raises(ValueError, match="finite real"):
        recensus_report_v80(absent_arm_rep)

    # 6. R5-06: strictly paired n_teacher_right_student_wrong (missing Student record is NOT counted as Student-wrong!)
    r506_rep: dict[str, Any] = {
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_hs, w_42], True), _rec("p1", [w_hs, w_42], True)]},
                "student": {"records": [_rec("p0", [w_hs, w_42], True)]},
                "n_teacher_right_student_wrong": 1,
            }
        }
    }
    assert recensus_report_v80(r506_rep)["stage1_dual_prefix_and_fcd"]["16"]["n_teacher_right_student_wrong"] == 0

    # 7. R5-07 + R8-04: explicit eos_token_ids=[] persists [] across top-level, per-budget, and run_provenance.extra!
    r507_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "run_provenance": {"extra": {"resolved_eos_token_ids": [eos_id]}},
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "resolved_eos_token_ids": [eos_id],
                "teacher": {"records": [_rec("p0", [w_w, eos_id, w_hs, w_42], True, gold="42")]},
                "fcd_pivots": [{"problem_id": "p0", "t_fcd": 0}],
            }
        },
    }
    # Removing an earlier EOS alters parse span -> fails closed without tokenizer; succeeds with tokenizer+gold!
    with pytest.raises(ValueError, match="removed former terminal EOS"):
        recensus_report_v80(r507_rep, eos_token_ids=[])
    r507_p1 = recensus_report_v80(r507_rep, eos_token_ids=[], tokenizer=tok)
    assert r507_p1["resolved_eos_token_ids"] == []
    assert r507_p1["run_provenance"]["extra"]["resolved_eos_token_ids"] == []
    assert r507_p1["stage1_dual_prefix_and_fcd"]["16"]["resolved_eos_token_ids"] == []
    assert r507_p1["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == []
    r507_p2 = recensus_report_v80(r507_p1)
    assert r507_p2["resolved_eos_token_ids"] == []
    assert r507_p2["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"][0]["gen_ids"] == [w_w, eos_id, w_hs, w_42]
    # When prior EOS does not occur in gen_ids, eos_token_ids=[] persists cleanly without tokenizer too.
    r507_no_eos = copy.deepcopy(r507_rep)
    r507_no_eos["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"] = [_rec("p0", [w_w, w_hs, w_42], True)]
    r507_ne_p1 = recensus_report_v80(r507_no_eos, eos_token_ids=[])
    assert r507_ne_p1["resolved_eos_token_ids"] == []
    assert r507_ne_p1["stage1_dual_prefix_and_fcd"]["16"]["resolved_eos_token_ids"] == []

    # 8. R5-08: incomplete malformed provenance rows MUST raise ValueError!
    for partial_row in ({"id": True}, {"id": 123}, {"gold": 77}, {"gold": True}):
        p_rep = copy.deepcopy(base_prob_rep)
        p_rep["run_provenance"] = {"dataset_splits": {"gsm8k_eval_content": [partial_row]}}
        with pytest.raises(ValueError):
            recensus_report_v80(p_rep)

    # 9. R5-10 Mutation Killers (#1..#6, #10, #11):
    #    (a) Equal-cardinality, DIFFERENT-ID swap population {p0,p1} vs {p0,p2} (kills Mutants #1, #2, #5!)
    r_p0 = _rec("p0", [w_hs, w_42, eos_id], True, gold="42")
    r_p1 = _rec("p1", [w_hs, w_9, eos_id], False, gold="42")
    r_p2 = _rec("p2", [w_hs, w_42, eos_id], True, gold="42")
    eq_card_swap: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [copy.deepcopy(r_p0), copy.deepcopy(r_p1)]},
                "student": {"records": [copy.deepcopy(r_p0), copy.deepcopy(r_p1)]},
            }
        },
        "stage3_causal_localization": {
            "16": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 0.5},
                    "S": {"strict_accuracy": 0.5},
                    "Swap_VocabOnly": {"strict_accuracy": 1.0, "records": [copy.deepcopy(r_p0), copy.deepcopy(r_p2)]},
                    "Swap_BackboneOnly": {
                        "strict_accuracy": 0.5, "records": [copy.deepcopy(r_p0), copy.deepcopy(r_p1)]
                    },
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 0.0},
            }
        },
    }
    assert recensus_report_v80(eq_card_swap)["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
    eq_gold = recensus_report_v80(eq_card_swap, tokenizer=tok, gold_answers={"p0": "9", "p1": "9", "p2": "9"})
    assert eq_gold["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    #    (b) Equal-cardinality, DIFFERENT-ID Stage 1 T/S {p0,p1} vs {p0,p2} (kills Mutant #3!)
    eq_card_ts = copy.deepcopy(eq_card_swap)
    eq_card_ts["stage1_dual_prefix_and_fcd"]["16"]["student"]["records"] = [copy.deepcopy(r_p0), copy.deepcopy(r_p2)]
    eq_card_ts["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_VocabOnly"] = {"strict_accuracy": 0.5}
    eq_card_ts["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_BackboneOnly"] = {"strict_accuracy": 0.5}
    assert recensus_report_v80(eq_card_ts)["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    #    (c) Previously-invalidated None interaction stays None on unchanged basis (kills Mutant #4!)
    prev_none = copy.deepcopy(eq_card_swap)
    for mk in ("Swap_VocabOnly", "Swap_BackboneOnly"):
        prev_none["stage3_causal_localization"]["16"]["macro_swap_arms"][mk] = {"strict_accuracy": 0.5}
    prev_none["stage3_causal_localization"]["16"]["macro_swap_interaction"] = None
    assert recensus_report_v80(prev_none)["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    #    (d) Full-reparse-count & changed-basis swap re-parsing requirement (kills Mutants #6 & #10!)
    r_p0_ng = _rec("p0", [w_hs, w_42, eos_id], True)
    r_p1_ng = _rec("p1", [w_hs, w_9, eos_id], False)
    part_reparse: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [copy.deepcopy(r_p0_ng), copy.deepcopy(r_p1_ng)]},
                "student": {"records": [copy.deepcopy(r_p0_ng), copy.deepcopy(r_p1_ng)]},
            }
        },
        "stage3_causal_localization": {
            "16": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 0.5},
                    "S": {"strict_accuracy": 0.5},
                    "Swap_VocabOnly": {
                        "strict_accuracy": 0.5, "records": [copy.deepcopy(r_p0_ng), copy.deepcopy(r_p1_ng)]
                    },
                    "Swap_BackboneOnly": {
                        "strict_accuracy": 0.5, "records": [copy.deepcopy(r_p0_ng), copy.deepcopy(r_p1_ng)]
                    },
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 0.0},
            }
        },
    }
    pr_out = recensus_report_v80(part_reparse, tokenizer=tok, gold_answers={"p0": "9"})
    assert pr_out["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_VocabOnly"]["recensus_diff"][
        "used_gold_reparse_count"
    ] == 1
    assert pr_out["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None

    #    (e) Numeric-run n-gram coverage enforcement: 3x repeated numeral in uncovered context -> NOT loop (Mutant #11!)
    scaff = [10, 11, 12, 13, 14, 15, 16, 17]
    tail_ids: list[int] = []
    tail_is_num: list[bool] = []
    for rep_i in range(3):
        tail_ids.extend(scaff * 4)
        tail_is_num.extend([False] * 32)
        base_u = 100 + rep_i * 10
        tail_ids.extend([base_u, base_u + 1, base_u + 2, 999, base_u + 3, base_u + 4, base_u + 5])
        tail_is_num.extend([False, False, False, True, False, False, False])
    tail_ids.extend([500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510])
    tail_is_num.extend([False] * 11)
    assert len(tail_ids) == 128
    cov_res = analyze_tail_repetition_v80(tail_ids, token_is_numeric=tail_is_num)
    assert cov_res["tail_repeat_coverage"] >= 0.50 and cov_res["tail_unique_ngram_ratio"] <= 0.55
    assert cov_res["tail_nonrepeat_numeric_tokens"] == 3 and cov_res["is_repetition_loop"] is False


def test_r7_depth_gold_eos_unmatched_and_parser_closure_v80(tmp_path: Path) -> None:
    """Round 7 closure: R6-01..R6-11 (per-arm depth, unmatched gold/no-op/S2/S3, empty/term EOS, O(N) parser)."""
    import time

    from chord_v80.reasoning_anatomy.cli import main
    from chord_v80.reasoning_anatomy.gsm8k_parser import _tail_text_new_numeric_count_v80

    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_w, w_hs, w_42, w_9, w_cl = tok.encode_words(["wait", "####", "42", "9", "</think>"])

    def _rec(
        pid: str, gids: list[int], ok: bool, *, gold: str | None = None, depth: int = 0, hit: bool = False
    ) -> dict[str, Any]:
        r: dict[str, Any] = {
            "problem_id": pid, "gen_ids": list(gids), "gen_len": len(gids), "gen_is_numeric": [False] * len(gids),
            "hit_max_tokens": hit, "correct_strict": ok, "correct_fallback": ok, "gold_in_trace": ok,
            "closed_think": True, "strict_pred": "42" if ok else "9", "fallback_pred": "42" if ok else "9",
            "failure_mode": "correct" if ok else "math_semantic_error", "prompt_initial_think_depth": depth,
        }
        if gold is not None:
            r["gold_answer"] = gold
        return r

    # 1. R6-01: Student-only depth change (Teacher depth=1->1, Student depth=0->1) MUST invalidate causal evidence!
    r601_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_cl, w_hs, w_42, eos_id], True, gold="42", depth=1)]},
                "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42", depth=0)]},
                "fcd_pivots": [{"problem_id": "p0", "t_fcd": 0}],
                "single_token_swap_rescue_rate": 1.0,
                "fcd_vs_benign_comparison": {"delta": 1.0},
            }
        },
        "stage2_subspace_and_state_geometry": {"16": {"layer_geometry": {"l0": 1.0}}},
        "stage3_causal_localization": {"16": {"surgical_patches": {"l0": 1.0}}},
    }
    r601_out = recensus_report_v80(r601_rep, tokenizer=tok, initial_think_depths={"p0": 1})
    s1_601 = r601_out["stage1_dual_prefix_and_fcd"]["16"]
    assert s1_601["teacher"]["strict_accuracy"] == 1.0 and s1_601["student"]["strict_accuracy"] == 0.0
    assert s1_601["student"]["records"][0]["failure_mode"] == "unclosed_think_truncation"
    assert s1_601["fcd_pivots"] == [] and s1_601["single_token_swap_rescue_rate"] is None
    assert s1_601["fcd_vs_benign_comparison"] is None and s1_601["causal_evidence_invalidated_by_recensus"] is True
    assert r601_out["stage2_subspace_and_state_geometry"]["16"]["layer_geometry"] is None
    assert r601_out["stage3_causal_localization"]["16"]["surgical_patches"] is None

    # 2. R6-02: Unmatched Stage 3 gold precedence (explicit override > persisted record gold > provenance gold)!
    r602_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "run_provenance": {"dataset_splits": {"gsm8k_eval_content": [{"id": "p0", "gold": "42"}]}},
        "stage1_dual_prefix_and_fcd": {
            "16": {"teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]}}
        },
        "stage3_causal_localization": {
            "123": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_hs, w_42, eos_id], True)]},
                    "S": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                    "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                    "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 1.0},
            }
        },
    }
    p1 = recensus_report_v80(r602_rep, tokenizer=tok, gold_answers={"p0": "9"})
    p2 = recensus_report_v80(p1, tokenizer=tok)
    p3 = recensus_report_v80(p2)
    p4 = recensus_report_v80(p3, tokenizer=tok)
    for rp in (p1, p2, p3, p4):
        s3_u = rp["stage3_causal_localization"]["123"]
        assert s3_u["macro_swap_arms"]["T"]["records"][0]["gold_answer"] == "9"
        assert s3_u["macro_swap_interaction"]["reasoning_interaction_residual"] == -1.0

    # 3. R6-03: No-op overrides NEVER resurrect None AND NEVER falsely invalidate summary-only unmatched interactions!
    r603_none = copy.deepcopy(r602_rep)
    r603_none["stage3_causal_localization"]["123"]["macro_swap_interaction"] = None
    for kw in (
        {}, {"eos_token_ids": [eos_id]}, {"initial_think_depths": {}},
        {"tokenizer": tok, "gold_answers": {}}, {"tokenizer": tok, "gold_answers": {"p0": "42"}},
    ):
        rp_n = recensus_report_v80(r603_none, **kw)
        assert rp_n["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    # Real gold change with full reparse across all 4 core arms cleanly recomputes fresh residual!
    r603_re = recensus_report_v80(r603_none, tokenizer=tok, gold_answers={"p0": "9"})
    inter_re = r603_re["stage3_causal_localization"]["123"]["macro_swap_interaction"]
    assert inter_re["reasoning_interaction_residual"] == -1.0
    # Valid summary-only unmatched Stage 3 stays valid under no-op overrides!
    r603_sum = copy.deepcopy(r602_rep)
    r603_sum["stage3_causal_localization"]["123"]["macro_swap_arms"] = {
        "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 0.0},
        "Swap_VocabOnly": {"strict_accuracy": 0.0}, "Swap_BackboneOnly": {"strict_accuracy": 0.0},
    }
    for kw in ({"eos_token_ids": [eos_id]}, {"initial_think_depths": {}}, {"tokenizer": tok, "gold_answers": {}}):
        rp_s = recensus_report_v80(r603_sum, **kw)
        inter_s = rp_s["stage3_causal_localization"]["123"]["macro_swap_interaction"]
        assert inter_s["reasoning_interaction_residual"] == 1.0

    # 4. R6-04: Unified matched & unmatched interaction rules:
    #    (a) Matched budget: internal EOS changes Swap_VocabOnly while Stage 1 unchanged & peer summary-only
    r604_m: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
            }
        },
        "stage3_causal_localization": {
            "16": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 0.0},
                    "Swap_VocabOnly": {
                        "strict_accuracy": 1.0, "records": [_rec("p0", [w_w, eos_id, w_hs, w_42], True, gold="42")]
                    },
                    "Swap_BackboneOnly": {"strict_accuracy": 1.0},
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": -1.0},
                "surgical_patches": {"l0": 0.5},
            }
        },
    }
    r604_m_out = recensus_report_v80(r604_m, tokenizer=tok)
    s3_604m = r604_m_out["stage3_causal_localization"]["16"]
    assert s3_604m["macro_swap_arms"]["Swap_BackboneOnly"]["strict_accuracy"] is None
    assert s3_604m["macro_swap_interaction"] is None and s3_604m["surgical_patches"] is None
    #    (b) Unmatched budget: changed gold with only 1/2 records reparsed per arm -> interaction is None!
    r_p0_ng = _rec("p0", [w_hs, w_42, eos_id], True)
    r_p1_ng = _rec("p1", [w_hs, w_9, eos_id], False)
    r604_u: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {"16": {"teacher": {"records": [copy.deepcopy(r_p0_ng)]}}},
        "stage3_causal_localization": {
            "123": {
                "macro_swap_arms": {
                    k: {"strict_accuracy": 0.5, "records": [copy.deepcopy(r_p0_ng), copy.deepcopy(r_p1_ng)]}
                    for k in ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 0.0},
            }
        },
    }
    r604_u_out = recensus_report_v80(r604_u, tokenizer=tok, gold_answers={"p0": "9"})
    assert r604_u_out["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None

    # 5. R6-05: Unmatched Stage 2 geometry/pivots/attribution invalidated on effective basis change (kept on no-op)!
    r605_rep = copy.deepcopy(r602_rep)
    r605_rep["stage2_subspace_and_state_geometry"] = {
        "123": {"layer_geometry": {"l0": 1.0}, "gdn_and_full_attn_at_pivots": {"l0": 2.0}, "logit_flip_attribution": {}}
    }
    assert recensus_report_v80(r605_rep, initial_think_depths={})["stage2_subspace_and_state_geometry"]["123"][
        "layer_geometry"
    ] == {"l0": 1.0}
    r605_inv = recensus_report_v80(r605_rep, tokenizer=tok, gold_answers={"p0": "9"})
    s2_u = r605_inv["stage2_subspace_and_state_geometry"]["123"]
    assert s2_u["layer_geometry"] is None and s2_u["gdn_and_full_attn_at_pivots"] is None
    assert s2_u["logit_flip_attribution"] is None and s2_u["causal_evidence_invalidated_by_recensus"] is True
    assert "123:stage2.layer_geometry" in r605_inv["posthoc_recensus"]["unmatched_stage2_invalidated_fields"]

    # 6. R6-06: Empty-EOS hit_max_tokens=True (Pass 1 & persisted Pass 2) + terminal-stop answer change guard!
    r_trunc_cand = _rec("p0", [w_w, w_9, eos_id], False, gold="42", hit=False)
    r_trunc_cand["strict_pred"] = None
    r606_empty: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "3": {"budget": 3, "resolved_eos_token_ids": [eos_id], "teacher": {"records": [r_trunc_cand]}}
        },
    }
    with pytest.raises(ValueError, match="removed former terminal EOS"):
        recensus_report_v80(r606_empty, eos_token_ids=[])
    e_tok = recensus_report_v80(r606_empty, tokenizer=tok, eos_token_ids=[])
    e_p2 = recensus_report_v80(e_tok)
    r_non_eos_end = _rec("p0", [w_w, w_9, w_w], False, gold="42", hit=False)
    r_non_eos_end["strict_pred"] = None
    e_notok = recensus_report_v80(
        {
            "resolved_eos_token_ids": [eos_id],
            "stage1_dual_prefix_and_fcd": {
                "3": {"budget": 3, "resolved_eos_token_ids": [eos_id], "teacher": {"records": [r_non_eos_end]}}
            },
        },
        eos_token_ids=[],
    )
    for ep in (e_tok, e_p2, e_notok):
        rec_e = ep["stage1_dual_prefix_and_fcd"]["3"]["teacher"]["records"][0]
        assert rec_e["hit_max_tokens"] is True and rec_e["strict_outcome"] == "truncated"
    r606_term: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {"teacher": {"records": [_rec("p0", [w_hs, w_42], True, gold="42", hit=False)]}}
        },
    }
    with pytest.raises(ValueError, match="terminal token"):
        recensus_report_v80(r606_term, eos_token_ids=[w_42])
    term_tok = recensus_report_v80(r606_term, tokenizer=tok, eos_token_ids=[w_42])
    assert term_tok["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["strict_accuracy"] == 0.0
    with pytest.raises(ValueError, match="terminal token"):
        recensus_arm_records_v80(
            {"records": [_rec("p0", [w_hs, w_42], True, gold="42", hit=True)]}, budget=16, eos_token_ids=[w_42]
        )

    # 7. R6-07: Mutually inconsistent orphaned/absent-arm score array lengths rejected (API + CLI RC=1)!
    bad_pref = {"roles": ["digit_number", "digit_number"], "kl_forward": [0.1], "top2_mass_teacher": [0.1, 0.2, 0.3]}
    for idx_b, scores_case in enumerate(
        (
            [{"problem_id": "ghost_t", "teacher_prefix": bad_pref}],
            [{"problem_id": "p0", "student_prefix": bad_pref}],
            [{"problem_id": "ghost_s", "student_prefix": bad_pref}],
        )
    ):
        b_rep = {
            "stage1_dual_prefix_and_fcd": {
                "16": {
                    "teacher": {"records": [_rec("p0", [w_hs, w_42], True)]},
                    "per_problem_token_scores": scores_case,
                }
            }
        }
        with pytest.raises(ValueError, match="expected token length"):
            recensus_report_v80(b_rep)
        bf = tmp_path / f"r607_{idx_b}.json"
        bf.write_text(dumps_strict_rfc8259(b_rep), encoding="utf-8")
        assert main(["--recensus-json", str(bf)]) == 1

    # 8. R6-08, R6-09, R6-10: Bounded LaTeX, Unicode digits, whitespace binary arithmetic, and O(N) scaling!
    for txt_b, b_golds in (
        (r"#### \frac{1}{2}3", ("1/23", "1/2", "3")), (r"#### 2\frac{1}{2}", ("21/2", "1/2", "2")),
        (r"#### \frac{1}{2}e+3", ("1/2000", "1/2", "3")), (r"#### \frac{1}{2}.5", ("2/5", "1/2", "5")),
        (r"#### \frac{1}{2}\frac{3}{4}", ("1/2", "3/4")), (r"#### 1/\frac{2}{3}", ("1", "2/3")),
    ):
        for bg in b_golds:
            out_f = extract_gsm8k_answer_v80(txt_b, gold_answer=bg)
            assert out_f["strict_pred"] is None and out_f["fallback_pred"] is None and not out_f["gold_in_trace"]
    for u_txt in ("#### １2３", "<think>１2３"):
        out_u = extract_gsm8k_answer_v80(u_txt, gold_answer="2", hit_max_tokens=True)
        assert out_u["strict_pred"] is None and out_u["fallback_pred"] is None and not out_u["gold_in_trace"]
    assert extract_gsm8k_answer_v80("<think>１2３", gold_answer="2", hit_max_tokens=True)["failure_mode"] == (
        "reverify_truncation"
    )
    for ok_arith in ("<think>10+ 5", "<think>10+5", "<think>10 + 5", "<think>10- 5", "<think>10+(5)"):
        assert extract_gsm8k_answer_v80(ok_arith, gold_answer="10")["gold_in_trace"] is True
    for bad_arith in ("<think>10+", "<think>10-", "<think>10+ a", "<think>10+ / 2", "<think>1e+ 2", "<think>10-- 3"):
        assert extract_gsm8k_answer_v80(bad_arith, gold_answer="10")["gold_in_trace"] is False
    t0 = time.perf_counter()
    assert extract_gsm8k_answer_v80(" " * 4000 + "a", gold_answer="1")["fallback_pred"] is None
    assert _tail_text_new_numeric_count_v80(" ".join(str(i) for i in range(4000)), 4000, 4000, 3) == 4000
    assert (time.perf_counter() - t0) < 3.0

    # 9. R6-11: Kill BOTH behavior-changing unmatched-budget mutation survivors!
    #    (a) Unmatched previous-None protection on 4 valid summary-only arms under unchanged basis!
    u_prev_none = copy.deepcopy(r603_sum)
    u_prev_none["stage3_causal_localization"]["123"]["macro_swap_interaction"] = None
    assert recensus_report_v80(u_prev_none)["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    #    (b) Unmatched equal-cardinality, DIFFERENT-ID population {p0,p1} vs {p0,p2}!
    r_p2_ng = _rec("p2", [w_hs, w_42, eos_id], True)
    u_eq_card = copy.deepcopy(r604_u)
    u_eq_card["stage3_causal_localization"]["123"]["macro_swap_arms"]["Swap_VocabOnly"]["records"] = [
        copy.deepcopy(r_p0_ng), copy.deepcopy(r_p2_ng)
    ]
    assert recensus_report_v80(u_eq_card)["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None


def test_r8_eos_set_s3_symmetry_terminal_eos_and_mutation_killers_v80() -> None:
    """Round 8 closure: R7-01..R7-09 (frozenset EOS, R7-02 poison, S3 depth/S2 prop, Z-algo, 6 mutants)."""
    import time

    from chord_v80.reasoning_anatomy.gsm8k_parser import _strip_eos_markers_v80, _tail_text_new_numeric_count_v80
    from chord_v80.reasoning_anatomy.tail_loop_ops import _detect_terminal_periodic_block_v80

    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_w, w_hs, w_42, w_9, w_cl = tok.encode_words(["wait", "####", "42", "9", "</think>"])

    def _rec(
        pid: str, gids: list[int], ok: bool, *, gold: str | None = None, depth: int = 0, hit: bool | None = False
    ) -> dict[str, Any]:
        r: dict[str, Any] = {
            "problem_id": pid, "gen_ids": list(gids), "gen_len": len(gids), "gen_is_numeric": [False] * len(gids),
            "correct_strict": ok, "correct_fallback": ok, "gold_in_trace": ok, "closed_think": True,
            "strict_pred": "42" if ok else "9", "fallback_pred": "42" if ok else "9",
            "failure_mode": "correct" if ok else "math_semantic_error", "prompt_initial_think_depth": depth,
        }
        if hit is not None:
            r["hit_max_tokens"] = hit
        if gold is not None:
            r["gold_answer"] = gold
        return r

    # 1. R7-01 & R7-06: frozenset EOS comparison, omitted hit_max_tokens metadata completion, unchanged record gold, {}!
    base_u: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id, 777],
        "stage1_dual_prefix_and_fcd": {
            "16": {"teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]}}
        },
        "stage2_subspace_and_state_geometry": {"123": {"layer_geometry": {"l0": 1.0}}},
        "stage3_causal_localization": {
            "123": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                    "S": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
                    "Swap_VocabOnly": {
                        "strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]
                    },
                    "Swap_BackboneOnly": {
                        "strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]
                    },
                },
                "macro_swap_interaction": None,
            }
        },
    }
    # Reordered identical EOS [777, eos_id] MUST NOT resurrect None AND MUST preserve Stage 2!
    r_reord = recensus_report_v80(base_u, tokenizer=tok, eos_token_ids=[777, eos_id])
    assert r_reord["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    assert r_reord["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] == {"l0": 1.0}
    # Omitted archived hit_max_tokens (metadata completion) MUST NOT resurrect None!
    omit_hit = copy.deepcopy(base_u)
    for arm_d in omit_hit["stage3_causal_localization"]["123"]["macro_swap_arms"].values():
        arm_d["records"][0].pop("hit_max_tokens", None)
    assert recensus_report_v80(omit_hit, tokenizer=tok)["stage3_causal_localization"]["123"][
        "macro_swap_interaction"
    ] is None
    # Summary-only unmatched Stage 3 preserved under reordered EOS & unchanged record gold without provenance & {}!
    sum_u = copy.deepcopy(base_u)
    sum_u["stage3_causal_localization"]["123"] = {
        "macro_swap_arms": {
            "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 0.0},
            "Swap_VocabOnly": {"strict_accuracy": 0.0}, "Swap_BackboneOnly": {"strict_accuracy": 0.0},
        },
        "macro_swap_interaction": {"reasoning_interaction_residual": 1.0},
    }
    for kw in (
        {"eos_token_ids": [777, eos_id]}, {"gold_answers": {}}, {"tokenizer": tok, "gold_answers": {"p0": "42"}},
    ):
        ru = recensus_report_v80(sum_u, **kw)
        inter_u = ru["stage3_causal_localization"]["123"]["macro_swap_interaction"]
        assert inter_u["reasoning_interaction_residual"] == 1.0
        assert ru["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] == {"l0": 1.0}
    # Direct arm API also accepts empty gold_answers={} without tokenizer (R7-06) while rejecting malformed gold!
    assert recensus_arm_records_v80(
        {"records": [_rec("p0", [w_hs, w_42], True)]}, gold_answers={}
    )["n_problems"] == 1
    with pytest.raises(ValueError, match="str->str"):
        recensus_report_v80(sum_u, gold_answers={"p0": 42})  # type: ignore[dict-item]

    # 2. R7-02: Whitespace-separated malformed operators reject BOTH left AND right operands!
    for bad_ws, b_golds in (
        ("<think>1e+ 2", ("1", "2")), ("<think>1e- 2", ("1", "2")), ("<think>10-- 3", ("10", "3")),
        ("<think>10++ 3", ("10", "3")), ("<think>10+- 3", ("10", "3")), ("<think>10-+ 3", ("10", "3")),
        ("<think>1$- 2", ("1", "2")), ("<think>1%+ 2", ("1", "2")), ("<think>10-- 3++ 4", ("10", "3", "4")),
    ):
        for bg in b_golds:
            out_w = extract_gsm8k_answer_v80(bad_ws, gold_answer=bg, hit_max_tokens=True)
            assert out_w["strict_pred"] is None and out_w["fallback_pred"] is None and not out_w["gold_in_trace"]
            assert out_w["failure_mode"] == "reverify_truncation"
    assert extract_gsm8k_answer_v80("<think>10+ 5", gold_answer="5")["gold_in_trace"] is True
    assert extract_gsm8k_answer_v80("<think>Answer -- 42", gold_answer="42")["gold_in_trace"] is True

    # 3. R7-03: Stage 3-only depth change on matched budget (Stage 1 depth=1, Stage 3 depth=0, apply depth=1)!
    r703_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {
                    "records": [
                        _rec("p0", [w_cl, w_hs, w_42, eos_id], True, gold="42", depth=1),
                        _rec("p1", [w_cl, w_hs, w_9, eos_id], False, depth=1),
                    ]
                },
                "student": {
                    "records": [
                        _rec("p0", [w_cl, w_hs, w_9, eos_id], False, gold="42", depth=1),
                        _rec("p1", [w_cl, w_hs, w_9, eos_id], False, depth=1),
                    ]
                },
            }
        },
        "stage3_causal_localization": {
            "16": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 0.5}, "S": {"strict_accuracy": 0.0},
                    "Swap_VocabOnly": {
                        "strict_accuracy": 0.5,
                        "records": [
                            _rec("p0", [w_hs, w_42, eos_id], True, depth=0),
                            _rec("p1", [w_hs, w_9, eos_id], False, depth=0),
                        ],
                    },
                    "Swap_BackboneOnly": {
                        "strict_accuracy": 0.0,
                        "records": [
                            _rec("p0", [w_hs, w_9, eos_id], False, depth=0),
                            _rec("p1", [w_hs, w_9, eos_id], False, depth=0),
                        ],
                    },
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": -1.0},
                "surgical_patches": {"l0": 0.5},
            }
        },
    }
    r703_out = recensus_report_v80(r703_rep, tokenizer=tok, initial_think_depths={"p0": 1})
    assert r703_out["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
    assert r703_out["stage3_causal_localization"]["16"]["surgical_patches"] is None
    r703_sum = copy.deepcopy(r703_rep)
    r703_sum["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_BackboneOnly"] = {"strict_accuracy": 0.0}
    r703_sum_out = recensus_report_v80(r703_sum, tokenizer=tok, initial_think_depths={"p0": 1})
    assert r703_sum_out["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
    assert r703_sum_out["stage3_causal_localization"]["16"]["macro_swap_arms"]["Swap_BackboneOnly"][
        "strict_accuracy"
    ] is None

    # 4. R7-04: Unmatched Stage 3-local depth change propagates to unmatched Stage 2!
    r704_rep = copy.deepcopy(base_u)
    r704_rep["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"] = [
        _rec("p0", [w_cl, w_hs, w_42, eos_id], True, gold="42", depth=1)
    ]
    r704_out = recensus_report_v80(r704_rep, tokenizer=tok, initial_think_depths={"p0": 1})
    assert r704_out["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] is None
    assert r704_out["stage2_subspace_and_state_geometry"]["123"]["causal_evidence_invalidated_by_recensus"] is True

    # 5. R7-05: Removing terminal EOS on `#### 42 <eos>` + direct arm API omitted prior_eos with hit_max_tokens=False!
    r705_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "3": {
                "budget": 3, "resolved_eos_token_ids": [eos_id],
                "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42", hit=False)]},
            }
        },
    }
    with pytest.raises(ValueError, match="removed former terminal EOS"):
        recensus_report_v80(r705_rep, eos_token_ids=[])
    r705_tok = recensus_report_v80(r705_rep, tokenizer=tok, eos_token_ids=[])
    r705_p2 = recensus_report_v80(r705_tok)
    for rp in (r705_tok, r705_p2):
        rec_t = rp["stage1_dual_prefix_and_fcd"]["3"]["teacher"]["records"][0]
        assert rec_t["correct_strict"] is False and rec_t["hit_max_tokens"] is True
        assert rec_t["strict_outcome"] == "truncated"
    with pytest.raises(ValueError, match="terminal token"):
        recensus_arm_records_v80(
            {"records": [_rec("p0", [w_hs, w_42], True, gold="42", hit=False)]}, budget=16, eos_token_ids=[w_42]
        )

    # 6. R7-07 & R7-09: High-signal O(N) checks for Z-algo, EOS cursor, whitespace scanner, and Counter!
    t0 = time.perf_counter()
    assert _detect_terminal_periodic_block_v80([7] * 8000) == (8000, 1, 8000)
    assert _strip_eos_markers_v80("<|im_end|>" * 32000) == ""
    assert extract_gsm8k_answer_v80(" " * 16000 + "a", gold_answer="1")["fallback_pred"] is None
    assert _tail_text_new_numeric_count_v80(" ".join(str(i) for i in range(8000)), 8000, 8000, 3) == 8000
    assert (time.perf_counter() - t0) < 4.0

    # 7. R7-08: Kill ALL 6 behavior-changing mutation survivors!
    #    (a) Matched partial reparse (1/2) with stored T.records & S.records in Stage 3 (kills arm_reparsed > 0!)
    r_a0, r_a1 = _rec("p0", [w_hs, w_42, eos_id], True), _rec("p1", [w_hs, w_9, eos_id], False)
    m_part_stored: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [copy.deepcopy(r_a0), copy.deepcopy(r_a1)]},
                "student": {"records": [copy.deepcopy(r_a0), copy.deepcopy(r_a1)]},
            }
        },
        "stage3_causal_localization": {
            "16": {
                "macro_swap_arms": {
                    k: {"strict_accuracy": 0.5, "records": [copy.deepcopy(r_a0), copy.deepcopy(r_a1)]}
                    for k in ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 0.0},
            }
        },
    }
    assert recensus_report_v80(m_part_stored, tokenizer=tok, gold_answers={"p0": "9"})[
        "stage3_causal_localization"
    ]["16"]["macro_swap_interaction"] is None

    #    (b) Unmatched depth partial reparse (1/2, unm_gold_chg=False, unm_depth_chg=True -> None!)
    r_d0 = _rec("p0", [w_hs, w_42, eos_id], True, gold="42", depth=0)
    r_d1 = _rec("p1", [w_hs, w_9, eos_id], False, depth=0)
    u_depth_part: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {"16": {"teacher": {"records": [copy.deepcopy(r_d0)]}}},
        "stage3_causal_localization": {
            "123": {
                "macro_swap_arms": {
                    k: {"strict_accuracy": 0.5, "records": [copy.deepcopy(r_d0), copy.deepcopy(r_d1)]}
                    for k in ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 0.0},
            }
        },
    }
    assert recensus_report_v80(u_depth_part, tokenizer=tok, initial_think_depths={"p0": 1})[
        "stage3_causal_localization"
    ]["123"]["macro_swap_interaction"] is None

    #    (c) & (d) Unmatched Stage 2 EOS-only & depth-only invalidation!
    assert recensus_report_v80(sum_u, eos_token_ids=[eos_id, 777, 999])[
        "stage2_subspace_and_state_geometry"
    ]["123"]["layer_geometry"] is None
    assert recensus_report_v80(sum_u, initial_think_depths={"p_unseen": 1})[
        "stage2_subspace_and_state_geometry"
    ]["123"]["layer_geometry"] is None

    #    (e) Teacher-only depth change (T 0->1, S 1->1) invalidates FCD pivots!
    t_only_d: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_cl, w_hs, w_42, eos_id], True, gold="42", depth=0)]},
                "student": {"records": [_rec("p0", [w_cl, w_hs, w_9, eos_id], False, gold="42", depth=1)]},
                "fcd_pivots": [{"problem_id": "p0", "t_fcd": 0}],
                "single_token_swap_rescue_rate": 1.0,
            }
        },
    }
    t_d_out = recensus_report_v80(t_only_d, tokenizer=tok, initial_think_depths={"p0": 1})
    assert t_d_out["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == []
    assert t_d_out["stage1_dual_prefix_and_fcd"]["16"]["single_token_swap_rescue_rate"] is None

    #    (f) Persisted resolved_eos_token_ids=[] with archived hit_max_tokens=False flips to Truncated on Pass 2!
    r_pers_empty = _rec("p0", [w_w, w_9, w_w], False, gold="42", hit=False)
    r_pers_empty["strict_pred"] = None
    pers_empty_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [],
        "stage1_dual_prefix_and_fcd": {"3": {"budget": 3, "teacher": {"records": [r_pers_empty]}}},
    }
    pe_out = recensus_report_v80(pers_empty_rep)
    rec_pe = pe_out["stage1_dual_prefix_and_fcd"]["3"]["teacher"]["records"][0]
    assert rec_pe["hit_max_tokens"] is True and rec_pe["strict_outcome"] == "truncated"


def test_r9_eos_spans_key_order_unicode_and_mutation_killers_v80() -> None:
    """Round 9 closure: R8-01..R8-10 EOS spans, 24-perm gold order, Unicode parser, O(N) & 12 mutant killers."""
    import itertools
    import tracemalloc

    from chord_v80.hub.json_strict import dumps_strict_rfc8259, loads_strict_rfc8259
    from chord_v80.reasoning_anatomy.gsm8k_parser import (
        _strip_eos_markers_v80,
        infer_numeric_flags_from_tokens_v80,
    )
    from chord_v80.reasoning_anatomy.recensus_sync import _validate_score_elements_v80
    from chord_v80.reasoning_anatomy.tail_loop_ops import _detect_terminal_periodic_block_v80

    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_w, w_first, w_next, w_so = tok.encode_words(["Wait", "First", "Next", "So"])
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])

    def _rec(
        pid: str, gids: list[int], ok: bool, *, gold: str | None = None, depth: int = 0,
        is_num: list[bool] | None = None, omit_ok: bool = False,
    ) -> dict[str, Any]:
        r: dict[str, Any] = {
            "problem_id": pid, "gen_ids": list(gids), "gen_len": len(gids),
            "gen_is_numeric": [False] * len(gids) if is_num is None else list(is_num),
            "hit_max_tokens": False, "correct_fallback": ok, "gold_in_trace": ok, "closed_think": True,
            "strict_pred": "42" if ok else "9", "fallback_pred": "42" if ok else "9",
            "failure_mode": "correct" if ok else "math_semantic_error", "prompt_initial_think_depth": depth,
        }
        if not omit_ok:
            r["correct_strict"] = ok
        if gold is not None:
            r["gold_answer"] = gold
        return r

    # 1. R8-01: Budget-local identical EOS sets (with NO report-level default EOS) MUST preserve valid evidence!
    r801_rep: dict[str, Any] = {
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "resolved_eos_token_ids": [eos_id, 777],
                "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
                "fcd_pivots": [{"problem_id": "p0", "t_fcd": 1}],
            }
        },
        "stage2_subspace_and_state_geometry": {
            "123": {"layer_geometry": {"l0": 0.7}},
            "456": {"resolved_eos_token_ids": [eos_id, 777], "layer_geometry": {"l0": 0.9}},
            "789": {"layer_geometry": {"l0": 0.5}},
        },
        "stage3_causal_localization": {
            "123": {
                "resolved_eos_token_ids": [eos_id, 777],
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 1.0}, "S": {"strict_accuracy": 0.0},
                    "Swap_VocabOnly": {"strict_accuracy": 0.0}, "Swap_BackboneOnly": {"strict_accuracy": 0.0},
                },
                "macro_swap_interaction": {"reasoning_interaction_residual": 1.0},
                "surgical_patches": {"l0": 0.4},
            }
        },
    }
    for eos_ov in (None, [eos_id, 777], [777, eos_id], [eos_id, 777, eos_id]):
        o1 = recensus_report_v80(r801_rep, eos_token_ids=eos_ov)
        s3_123 = o1["stage3_causal_localization"]["123"]
        assert s3_123["macro_swap_interaction"]["reasoning_interaction_residual"] == 1.0
        assert s3_123["surgical_patches"] == {"l0": 0.4}
        assert o1["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] == {"l0": 0.7}
        assert o1["stage2_subspace_and_state_geometry"]["456"]["layer_geometry"] == {"l0": 0.9}
        # Budget 789 has NO prior EOS anywhere -> non-empty explicit override DOES invalidate 789!
        if eos_ov is None:
            assert o1["stage2_subspace_and_state_geometry"]["789"]["layer_geometry"] == {"l0": 0.5}
        else:
            assert o1["stage2_subspace_and_state_geometry"]["789"]["layer_geometry"] is None
    # Real EOS change invalidates 123 & 456!
    o1_chg = recensus_report_v80(r801_rep, eos_token_ids=[eos_id, 777, 999])
    assert o1_chg["stage3_causal_localization"]["123"]["macro_swap_interaction"] is None
    assert o1_chg["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] is None
    assert o1_chg["stage2_subspace_and_state_geometry"]["456"]["layer_geometry"] is None
    # Stage 1 budget EOS change does NOT falsely wipe unmatched 123 whose own EOS already matches!
    r801_split = copy.deepcopy(r801_rep)
    r801_split["stage1_dual_prefix_and_fcd"]["16"]["resolved_eos_token_ids"] = [eos_id]
    o1_split = recensus_report_v80(r801_split, eos_token_ids=[eos_id, 777])
    assert o1_split["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == []
    assert o1_split["stage3_causal_localization"]["123"]["macro_swap_interaction"][
        "reasoning_interaction_residual"
    ] == 1.0
    assert o1_split["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] == {"l0": 0.7}
    # Arms-absent unmatched Stage 3 updates resolved_eos_token_ids cleanly when explicit_eos matches!
    r801_noarms = copy.deepcopy(r801_rep)
    r801_noarms["stage3_causal_localization"]["123"].pop("macro_swap_arms")
    r801_noarms["stage3_causal_localization"]["123"]["macro_swap_interaction"] = None
    o1_na = recensus_report_v80(r801_noarms, eos_token_ids=[777, eos_id])
    assert o1_na["stage3_causal_localization"]["123"]["resolved_eos_token_ids"] == [777, eos_id]
    assert o1_na["stage3_causal_localization"]["123"]["surgical_patches"] == {"l0": 0.4}
    # Stage 1 conflicting arm golds (teacher="42" vs student="9") triggers gold_chg cleanly!
    r802_s1c = copy.deepcopy(r801_rep)
    r802_s1c["stage1_dual_prefix_and_fcd"]["16"]["student"]["records"][0]["gold_answer"] = "9"
    o802_s1c = recensus_report_v80(r802_s1c)
    assert o802_s1c["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == []

    # 2. R8-02: Stage 3 gold handling is 100% invariant across all 24 arm key permutations + RFC-8259 round-trip!
    core_names = ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")

    def _build_perm_report(order: tuple[str, ...], *, matched: bool, p1_gold: str | None = None) -> dict[str, Any]:
        arms: dict[str, Any] = {}
        for nm in order:
            g0 = "9" if nm == "Swap_VocabOnly" else "42"
            ok0 = nm == "T"
            r0 = _rec("p0", [w_hs, w_42 if ok0 else w_9, eos_id], ok0, gold=g0)
            r1 = _rec("p1", [w_hs, w_42 if ok0 else w_9, eos_id], ok0, gold=p1_gold)
            arms[nm] = {"strict_accuracy": 1.0 if ok0 else 0.0, "records": [r0, r1]}
        arms["Holdout"] = {"strict_accuracy": 0.5}
        b_key = "16" if matched else "123"
        rep: dict[str, Any] = {
            "resolved_eos_token_ids": [eos_id],
            "stage1_dual_prefix_and_fcd": {
                "16": {
                    "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42"),
                                            _rec("p1", [w_hs, w_42, eos_id], True, gold=p1_gold)]},
                    "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42"),
                                            _rec("p1", [w_hs, w_9, eos_id], False, gold=p1_gold)]},
                }
            },
            "stage2_subspace_and_state_geometry": {b_key: {"layer_geometry": {"l0": 0.5}}},
            "stage3_causal_localization": {
                b_key: {
                    "macro_swap_arms": arms,
                    "macro_swap_interaction": {"reasoning_interaction_residual": 1.0},
                    "surgical_patches": {"l0": 0.3},
                }
            },
        }
        return rep

    for matched_flag in (True, False):
        bk = "16" if matched_flag else "123"
        for perm in itertools.permutations(core_names):
            rep_p = _build_perm_report(perm, matched=matched_flag, p1_gold=None)
            out_p = recensus_report_v80(rep_p, tokenizer=tok, gold_answers={"p0": "42"})
            s3_p = out_p["stage3_causal_localization"][bk]
            assert s3_p["macro_swap_interaction"] is None
            assert s3_p["surgical_patches"] is None
            assert s3_p["macro_swap_arms"]["Holdout"]["strict_accuracy"] is None
            if not matched_flag:
                assert out_p["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] is None
            # Full reparse (both p0 & p1 reparsed) succeeds identically across all 24 permutations!
            rep_full = _build_perm_report(perm, matched=matched_flag, p1_gold="42")
            out_full = recensus_report_v80(rep_full, tokenizer=tok, gold_answers={"p0": "42"})
            assert out_full["stage3_causal_localization"][bk]["macro_swap_interaction"][
                "reasoning_interaction_residual"
            ] == 1.0
        # RFC-8259 sorted-key serialization round-trip preserves exact result!
        raw_rep = _build_perm_report(("T", "S", "Swap_BackboneOnly", "Swap_VocabOnly"), matched=matched_flag)
        rt_rep = loads_strict_rfc8259(dumps_strict_rfc8259(raw_rep, indent=2))
        assert (
            recensus_report_v80(raw_rep, tokenizer=tok, gold_answers={"p0": "42"})["stage3_causal_localization"][bk][
                "macro_swap_interaction"
            ]
            == recensus_report_v80(rt_rep, tokenizer=tok, gold_answers={"p0": "42"})["stage3_causal_localization"][bk][
                "macro_swap_interaction"
            ]
            is None
        )
        # Unresolved conflict without explicit_golds (p0 has "42" vs "9" across arms, no unified gold) -> None!
        unres_rep = _build_perm_report(core_names, matched=matched_flag, p1_gold="42")
        for s1a in ("teacher", "student"):
            unres_rep["stage1_dual_prefix_and_fcd"]["16"][s1a]["records"][0].pop("gold_answer", None)
        assert recensus_report_v80(unres_rep, tokenizer=tok)["stage3_causal_localization"][bk][
            "macro_swap_interaction"
        ] is None

    # Matched Stage 3 implicit gold replacement from Stage 1 (no explicit gold_answers!) with partial 1/2 reparse!
    imp_rep = _build_perm_report(core_names, matched=True, p1_gold=None)
    for nm in core_names:
        imp_rep["stage3_causal_localization"]["16"]["macro_swap_arms"][nm]["records"][0]["gold_answer"] = "42"
    for s1a in ("teacher", "student"):
        imp_rep["stage1_dual_prefix_and_fcd"]["16"][s1a]["records"][0]["gold_answer"] = "9"
    assert recensus_report_v80(imp_rep, tokenizer=tok)["stage3_causal_localization"]["16"][
        "macro_swap_interaction"
    ] is None

    # 3. R8-03: Unicode horizontal spaces + grouped/spaced-sign malformed operand poisoning (zero leakage)!
    for hsp in (" ", "\t", "\u00a0", "\u202f", "\u2009", "\u2000", "\u3000"):
        for bad_op in ("10--", "10++", "10+-", "10-+", "1e+", "1e-"):
            for rhs in ("3", "-3", "+3", "$3", "(3)", "[3]", "{3}", "- 3", "+ 3", "(- 3)", "- (3)", r"\frac{3}{1}"):
                res_bad = extract_gsm8k_answer_v80(f"<think>{bad_op}{hsp}{rhs}", gold_answer="3")
                assert res_bad["gold_in_trace"] is False and res_bad["fallback_pred"] is None, (bad_op, repr(hsp), rhs)
    for direct_bad in (
        "<think>10--(3)", "<think>10--[3]", "<think>10--{3}", "<think>1e+(3)", "<think>10+ - 3",
        "<think>10-- -3", "<think>10-- +3", "<think>10-- $3", "<think>10--3+5", "<think>10+3..5", "<think>10+3,,000",
    ):
        rb = extract_gsm8k_answer_v80(direct_bad, gold_answer="3")
        assert rb["gold_in_trace"] is False and rb["fallback_pred"] is None, direct_bad
    # Valid arithmetic, Unicode NBSP valid ops, and newline/sentence boundaries MUST still extract cleanly!
    for valid_txt, want in (
        ("<think>10+\u00a03", "3"), ("<think>10+ (3)", "3"), ("<think>10+(3)", "3"), ("<think>10+ [3]", "3"),
        ("<think>10+ {3}", "3"), ("<think>10 + -3", "-3"), ("<think>10/ \u00a03", "10/3"),
        ("<think>10--\n42", "42"), ("<think>10--  \r\n  42", "42"), ("<think>10--\u202842", "42"),
        ("<think>10--, 42", "42"), ("<think>10-- Answer 42", "42"),
    ):
        rv = extract_gsm8k_answer_v80(valid_txt, gold_answer=want)
        assert rv["gold_in_trace"] is True and rv["fallback_pred"] == want, (valid_txt, rv)

    # 4. R8-04: Removing an earlier EOS (when final token remains EOS) MUST fail closed without tokenizer!
    r804_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [w_9, eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_hs, w_42, w_9, eos_id], True, gold="42")]},
                "fcd_pivots": [{"problem_id": "p0", "t_fcd": 0}],
            }
        },
    }
    with pytest.raises(ValueError, match="removed former terminal EOS"):
        recensus_report_v80(r804_rep, eos_token_ids=[eos_id])
    o804 = recensus_report_v80(r804_rep, eos_token_ids=[eos_id], tokenizer=tok)
    r804_rec = o804["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"][0]
    assert o804["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["strict_accuracy"] == 0.0
    assert r804_rec["strict_pred"] is None and o804["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == []

    # 5. R8-05: Restoring a numeric EOS reconstructs & persists gen_is_numeric to match online classification!
    loop_ids = [w_w] * 16 + [w_first, w_next, w_so, w_9]
    online_805 = extract_gsm8k_answer_v80(
        tok.decode(loop_ids), gold_answer="42", token_ids=loop_ids,
        token_is_numeric=infer_numeric_flags_from_tokens_v80(tok, loop_ids)[1], hit_max_tokens=True,
    )
    assert online_805["failure_mode"] == "answer_truncation" and online_805["strict_outcome"] == "truncated"
    r805_rec = _rec("p0", loop_ids, False, gold="42", is_num=[False] * len(loop_ids))
    r805_rec["hit_max_tokens"], r805_rec["strict_pred"], r805_rec["fallback_pred"] = True, None, None
    r805_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [w_9],
        "stage1_dual_prefix_and_fcd": {"20": {"budget": 20, "teacher": {"records": [r805_rec]}}},
    }
    o805_p1 = recensus_report_v80(r805_rep, eos_token_ids=[], tokenizer=tok)
    o805_p2 = recensus_report_v80(o805_p1)
    for o805 in (o805_p1, o805_p2):
        rec_x = o805["stage1_dual_prefix_and_fcd"]["20"]["teacher"]["records"][0]
        assert rec_x["gen_is_numeric"][-1] is True
        assert rec_x["tail_nonrepeat_numeric_tokens"] == 1
        assert rec_x["loop_trigger"] == "none"
        assert rec_x["failure_mode"] == "answer_truncation" and rec_x["strict_outcome"] == "truncated"
    # Restored intermediate numeric EOS before remaining terminal EOS preserves False padding on terminal EOS!
    r805_mid = copy.deepcopy(r805_rep)
    r805_mid["resolved_eos_token_ids"] = [w_9, eos_id]
    r805_mid["stage1_dual_prefix_and_fcd"]["20"]["teacher"]["records"][0]["gen_ids"] = loop_ids + [eos_id]
    r805_mid["stage1_dual_prefix_and_fcd"]["20"]["teacher"]["records"][0]["gen_is_numeric"] = [False] * (
        len(loop_ids) + 1
    )
    o805_mid = recensus_report_v80(r805_mid, eos_token_ids=[eos_id], tokenizer=tok)
    mid_num = o805_mid["stage1_dual_prefix_and_fcd"]["20"]["teacher"]["records"][0]["gen_is_numeric"]
    assert mid_num[-2:] == [True, False]

    # 6. R8-06 & R9-08: Report-level correctness comparison is strictly O(N) via deterministic hash-visit counter!
    class _HashCountingPid(str):
        hashes: int = 0

        def __hash__(self) -> int:
            type(self).hashes += 1
            return super().__hash__()

    _HashCountingPid.hashes = 0
    rep_250: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {
                    "records": [_rec(_HashCountingPid(f"p{i}"), [w_hs, w_42, eos_id], True) for i in range(250)]
                }
            }
        },
    }
    recensus_report_v80(rep_250)
    assert 0 < _HashCountingPid.hashes <= 30 * 250

    # 7. R8-07: Bounded O(N) unresolved UTF-8 recovery + valid 3/4-byte split UTF-8 digits & non-digits!
    class _CountingUtf8Tok:
        def __init__(self) -> None:
            self.visits = 0
            self.raw: dict[int, bytes] = {
                1: b"\x80",  # stray invalid continuation byte -> \ufffd
                2: b"\xef", 3: b"\xbc", 4: b"\x90",  # 3-byte fullwidth digit '0' (U+FF10)
                5: b"\xf0", 6: b"\x9d", 7: b"\x9f", 8: b"\x8e",  # 4-byte math bold digit '0' (U+1D7CE)
                9: b"\xc3", 10: b"\xa9",  # 2-byte non-digit 'é'
            }

        def decode(self, ids: list[int]) -> str:
            self.visits += len(ids)
            return b"".join(self.raw[i] for i in ids).decode("utf-8", errors="replace")

    utok = _CountingUtf8Tok()
    _, uflags = infer_numeric_flags_from_tokens_v80(utok, [1] * 2000)
    assert uflags == [False] * 2000 and utok.visits <= 12 * 2000
    utok2 = _CountingUtf8Tok()
    _, f_split = infer_numeric_flags_from_tokens_v80(utok2, [1, 2, 3, 4, 1, 5, 6, 7, 8, 9, 10])
    assert f_split == [False, True, True, True, False, True, True, True, True, False, False]

    # 8. R8-10: Empty gold_answers={} does NOT inject problem_gold_answers metadata when absent!
    r810_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {"teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]}}
        },
    }
    o810 = recensus_report_v80(r810_rep, gold_answers={})
    assert "problem_gold_answers" not in o810["stage1_dual_prefix_and_fcd"]["16"]

    # 9. R8-08 & R8-09: Kill ALL remaining behavior-changing mutation survivors + quadratic EOS slicing!
    #    (a) Closed-thinking strict requirement (visible #### BEFORE unclosed <think>!) & last-hash selection!
    uncl = extract_gsm8k_answer_v80("#### 42\n<think>unclosed", gold_answer="42")
    assert uncl["closed_think"] is False and uncl["strict_pred"] is None and uncl["correct_strict"] is False
    assert uncl["fallback_pred"] == "42" and uncl["correct_fallback"] is True
    mult = extract_gsm8k_answer_v80("#### 1\nActually #### 42", gold_answer="42")
    assert mult["strict_pred"] == "42" and mult["correct_strict"] is True

    #    (b) Direct private _validate_score_elements_v80 role validation!
    _validate_score_elements_v80("roles", ["ok"], "ctx")
    with pytest.raises(ValueError, match="str"):
        _validate_score_elements_v80("roles", [123], "ctx")

    #    (c) Missing Stage 1 / Stage 3 correct_strict metadata completion MUST NOT resurrect None -> +1.0!
    for omit_stage in ("stage1", "stage3"):
        om_rep: dict[str, Any] = {
            "resolved_eos_token_ids": [eos_id],
            "stage1_dual_prefix_and_fcd": {
                "16": {
                    "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42",
                                                 omit_ok=(omit_stage == "stage1"))]},
                    "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
                    "fcd_pivots": [{"problem_id": "p0", "t_fcd": 1}],
                }
            },
            "stage3_causal_localization": {
                "16": {
                    "macro_swap_arms": {
                        "T": {"strict_accuracy": 1.0,
                              "records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42",
                                               omit_ok=(omit_stage == "stage3"))]},
                        "S": {"strict_accuracy": 0.0,
                              "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
                        "Swap_VocabOnly": {"strict_accuracy": 0.0,
                                           "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
                        "Swap_BackboneOnly": {"strict_accuracy": 0.0,
                                              "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
                        "Holdout": {"strict_accuracy": 0.5},
                    },
                    "macro_swap_interaction": None,
                    "surgical_patches": {"l0": 0.3},
                }
            },
        }
        om_out = recensus_report_v80(om_rep, tokenizer=tok)
        assert om_out["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        assert om_out["stage3_causal_localization"]["16"]["surgical_patches"] == {"l0": 0.3}
        assert om_out["stage3_causal_localization"]["16"]["macro_swap_arms"]["Holdout"]["strict_accuracy"] == 0.5
        assert om_out["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == [{"problem_id": "p0", "t_fcd": 1}]

    #    (d) Z-box reuse killers (both sides of min(r_b - i, z[i - l_b])) + exact-boundary & max_p periodicity!
    assert _detect_terminal_periodic_block_v80([2] * 20 + [1] * 16) == (16, 1, 16)
    assert _detect_terminal_periodic_block_v80([9, 9, 2] + [2, 1] * 8) == (16, 2, 8)
    assert _detect_terminal_periodic_block_v80([1, 2, 3, 4, 5, 6] * 3) == (18, 6, 3)
    assert _detect_terminal_periodic_block_v80([1, 2] * 8) == (16, 2, 8)

    #    (e) Trailing whitespace before EOS stripping + R8-09 deterministic & multi-size quadratic EOS killer!
    assert _strip_eos_markers_v80("#### 42   <|im_end|>") == "#### 42"
    assert _strip_eos_markers_v80("#### 42\t<|im_end|>\n</s>") == "#### 42"
    assert _strip_eos_markers_v80("#### 42  ") == "#### 42  "

    class _CountingStr(str):
        slices: int = 0

        def __getitem__(self, key: Any) -> str:
            if isinstance(key, slice):
                type(self).slices += 1
                return _CountingStr(super().__getitem__(key))
            return super().__getitem__(key)

        def rstrip(self, chars: str | None = None) -> str:
            type(self).slices += 1
            return _CountingStr(super().rstrip(chars))

        def removesuffix(self, suffix: str) -> str:
            type(self).slices += 1
            return _CountingStr(super().removesuffix(suffix))

    _CountingStr.slices = 0
    cs_res = _strip_eos_markers_v80(_CountingStr("#### 42" + "<|im_end|>" * 500))
    assert cs_res == "#### 42" and _CountingStr.slices <= 1
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        s8k = "#### 42" + "<|im_end|>" * 8000
        cur_b, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        res_8k = _strip_eos_markers_v80(s8k)
        _, peak_b = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert res_8k == "#### 42" and (peak_b - cur_b) < 16_384


def test_r10_gold_eos_compound_utf8_and_determinism_v80() -> None:
    """Round 10 closure: R9-01..R9-09 (S1 conflicts, S3 EOS, compound operands, R9-04/05/06/07/08/09)."""
    import itertools

    from chord_v80.reasoning_anatomy.gsm8k_parser import infer_numeric_flags_from_tokens_v80

    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_w, w_first, w_next, w_so = tok.encode_words(["Wait", "First", "Next", "So"])
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])

    def _rec(
        pid: str, gids: list[int], ok: bool, *, gold: str | None = None, hit: bool = False,
        is_num: list[bool] | None = None,
    ) -> dict[str, Any]:
        r: dict[str, Any] = {
            "problem_id": pid, "gen_ids": list(gids), "gen_len": len(gids),
            "gen_is_numeric": [False] * len(gids) if is_num is None else list(is_num),
            "hit_max_tokens": hit, "correct_strict": ok, "correct_fallback": ok, "gold_in_trace": ok,
            "closed_think": True, "strict_pred": "42" if ok else "9", "fallback_pred": "42" if ok else "9",
            "failure_mode": "correct" if ok else "math_semantic_error", "prompt_initial_think_depth": 0,
        }
        if gold is not None:
            r["gold_answer"] = gold
        return r

    # 1. R9-01: Unresolved Stage 1 gold conflict MUST NEVER publish +2.0 interaction across all 24 permutations!
    core_arms = ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")
    for prior_inter in (None, {"reasoning_interaction_residual": 1.0}):
        for perm in itertools.permutations(core_arms):
            arms_map: dict[str, Any] = {}
            for nm in perm:
                if nm == "T":
                    arms_map[nm] = {"strict_accuracy": 1.0}
                elif nm == "S":
                    arms_map[nm] = {"strict_accuracy": 1.0}
                else:
                    arms_map[nm] = {
                        "strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]
                    }
            r901_rep: dict[str, Any] = {
                "resolved_eos_token_ids": [eos_id],
                "run_provenance": {"dataset_splits": {"gsm8k_eval_content": [{"id": "p0", "gold": "42"}]}},
                "stage1_dual_prefix_and_fcd": {
                    "16": {
                        "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                        "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], True, gold="9")]},
                    }
                },
                "stage3_causal_localization": {
                    "16": {"macro_swap_arms": arms_map, "macro_swap_interaction": copy.deepcopy(prior_inter)}
                },
            }
            out_unres = recensus_report_v80(r901_rep, tokenizer=tok)
            assert out_unres["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
    # Authoritative explicit gold resolves the Stage 1 conflict cleanly (+1.0 for "42", -1.0 for "9")!
    out_42 = recensus_report_v80(r901_rep, tokenizer=tok, gold_answers={"p0": "42"})
    assert out_42["stage3_causal_localization"]["16"]["macro_swap_interaction"]["reasoning_interaction_residual"] == 1.0
    out_9 = recensus_report_v80(r901_rep, tokenizer=tok, gold_answers={"p0": "9"})
    assert out_9["stage3_causal_localization"]["16"]["macro_swap_interaction"]["reasoning_interaction_residual"] == -1.0
    # Unmatched Stage 3 conflict with provenance default "42" also stays None without explicit override!
    r901_unm = copy.deepcopy(r901_rep)
    r901_unm["stage1_dual_prefix_and_fcd"]["16"]["student"]["records"][0]["gold_answer"] = "42"
    r901_unm["stage3_causal_localization"] = {
        "123": {
            "macro_swap_arms": {
                "T": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                "S": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_hs, w_9, eos_id], True, gold="9")]},
                "Swap_VocabOnly": {
                    "strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]
                },
                "Swap_BackboneOnly": {
                    "strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]
                },
            },
            "macro_swap_interaction": {"reasoning_interaction_residual": 1.0},
        }
    }
    assert recensus_report_v80(r901_unm, tokenizer=tok)["stage3_causal_localization"]["123"][
        "macro_swap_interaction"
    ] is None

    # 2. R9-02: Matched Stage 3 uses its OWN prior EOS basis & Stages 1-3 persist updated EOS metadata!
    for s1_eos_cfg, eos_ov in (([777], [777]), (None, [])):
        s1_block: dict[str, Any] = {
            "teacher": {"records": [_rec("p0", [w_hs, w_42, 777], True, gold="42")]},
            "student": {"records": [_rec("p0", [w_hs, w_9, 777], False, gold="42")]},
        }
        if s1_eos_cfg is not None:
            s1_block["resolved_eos_token_ids"] = list(s1_eos_cfg)
        r902_rep: dict[str, Any] = {
            "stage1_dual_prefix_and_fcd": {"16": s1_block},
            "stage3_causal_localization": {
                "16": {
                    "resolved_eos_token_ids": [w_9, 777],
                    "macro_swap_arms": {
                        "T": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_hs, w_42, w_9, 777], True, gold="42")]},
                        "S": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, 777], False, gold="42")]},
                        "Swap_VocabOnly": {
                            "strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, 777], False, gold="42")]
                        },
                        "Swap_BackboneOnly": {
                            "strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, 777], False, gold="42")]
                        },
                    },
                    "macro_swap_interaction": {"reasoning_interaction_residual": 1.0},
                }
            },
        }
        with pytest.raises(ValueError, match="removed former terminal EOS"):
            recensus_report_v80(r902_rep, eos_token_ids=eos_ov)
        if s1_eos_cfg is not None:
            o902 = recensus_report_v80(r902_rep, eos_token_ids=eos_ov, tokenizer=tok)
            s3_o = o902["stage3_causal_localization"]["16"]
            assert s3_o["macro_swap_arms"]["T"]["strict_accuracy"] == 0.0
            assert s3_o["macro_swap_arms"]["T"]["records"][0]["strict_pred"] is None
            assert s3_o["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0
            assert s3_o["resolved_eos_token_ids"] == [777]
    # Matched Stage 2 & Stage 3 persist updated resolved_eos_token_ids AND Stage 2 detects its own EOS mismatch!
    r902_meta: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id, 777],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "resolved_eos_token_ids": [eos_id, 777],
                "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
            }
        },
        "stage2_subspace_and_state_geometry": {
            "16": {"resolved_eos_token_ids": [eos_id, 777], "layer_geometry": {"l0": 0.5}}
        },
        "stage3_causal_localization": {
            "16": {"resolved_eos_token_ids": [eos_id, 777], "surgical_patches": {"l0": 0.4}}
        },
    }
    o902_m = recensus_report_v80(r902_meta, eos_token_ids=[eos_id])
    assert o902_m["resolved_eos_token_ids"] == [eos_id]
    assert o902_m["stage1_dual_prefix_and_fcd"]["16"]["resolved_eos_token_ids"] == [eos_id]
    assert o902_m["stage2_subspace_and_state_geometry"]["16"]["resolved_eos_token_ids"] == [eos_id]
    assert o902_m["stage3_causal_localization"]["16"]["resolved_eos_token_ids"] == [eos_id]
    # Matched Stage 2 & arms-absent Stage 3 with prior [eos_id, 777] when Stage 1 already has [eos_id]!
    r902_s23 = copy.deepcopy(r902_meta)
    r902_s23.pop("resolved_eos_token_ids")
    r902_s23["stage1_dual_prefix_and_fcd"]["16"]["resolved_eos_token_ids"] = [eos_id]
    o902_s23 = recensus_report_v80(r902_s23, eos_token_ids=[eos_id])
    assert o902_s23["stage2_subspace_and_state_geometry"]["16"]["layer_geometry"] is None
    assert o902_s23["stage2_subspace_and_state_geometry"]["16"]["resolved_eos_token_ids"] == [eos_id]
    assert o902_s23["stage3_causal_localization"]["16"]["surgical_patches"] is None
    assert o902_s23["stage3_causal_localization"]["16"]["resolved_eos_token_ids"] == [eos_id]

    # 3. R9-03 & R9-07: Compound malformed grouped operands (120+ cases, 0 leaks) + valid signed arithmetic!
    for hsp in (" ", "\t", "\u00a0", "\u202f", "\u2009"):
        for bad_op in ("10--", "10++", "10+-", "10-+", "1e+", "1e-"):
            for grp in ("(3 + 5)", "([3 + 5])", "((3 + 5))", "(3 * 5)", "- (3 + 5)"):
                rc = extract_gsm8k_answer_v80(f"<think>{bad_op}{hsp}{grp}", gold_answer="5", hit_max_tokens=True)
                assert rc["fallback_pred"] is None and not rc["gold_in_trace"]
                assert rc["failure_mode"] == "reverify_truncation"
    assert extract_gsm8k_answer_v80("<think>10--(3 + 5)", gold_answer="5")["fallback_pred"] is None
    for bnd_txt in (
        "<think>10-- (3 + 5)\n42", "<think>10-- (3 + 5), 42", "<think>10-- (3 + 5\n42", "<think>10-- (3 + 5] 42",
    ):
        rbnd = extract_gsm8k_answer_v80(bnd_txt, gold_answer="42")
        assert rbnd["fallback_pred"] == "42" and rbnd["gold_in_trace"] is True
    for ok_grp in ("<think>10+ (3 + 5)", "<think>10- ([3 + 5])", "<think>10+ ((3 * 5))"):
        assert extract_gsm8k_answer_v80(ok_grp, gold_answer="5")["gold_in_trace"] is True
    for ok_signed, want_l, want_r in (
        ("<think>10+ -3", "10", "-3"), ("<think>10- -3", "10", "-3"), ("<think>10+ +3", "10", "3"),
        ("<think>10+\u00a0-3", "10", "-3"), ("<think>10- -$3", "10", "-3"),
        ("<think>10+ -.5", "10", "-1/2"), ("<think>10+ -(3)", "10", "3"),
    ):
        assert extract_gsm8k_answer_v80(ok_signed, gold_answer=want_l)["gold_in_trace"] is True
        rs_ok = extract_gsm8k_answer_v80(ok_signed, gold_answer=want_r)
        assert rs_ok["gold_in_trace"] is True and rs_ok["fallback_pred"] == want_r
    for still_bad in ("<think>10+ --3", "<think>10-- -3", "<think>10+ - 3"):
        assert extract_gsm8k_answer_v80(still_bad, gold_answer="3")["fallback_pred"] is None

    # 4. R9-04: Identical explicit gold override on Stage 3 records omitting gold_answer MUST NOT alter evidence!
    r904_base: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id], True, gold="42")]},
                "student": {"records": [_rec("p0", [w_hs, w_9, eos_id], False, gold="42")]},
            }
        },
        "stage3_causal_localization": {
            "16": {
                "macro_swap_arms": {
                    "T": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_hs, w_42, eos_id], True)]},
                    "S": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                    "Swap_VocabOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                    "Swap_BackboneOnly": {"strict_accuracy": 0.0, "records": [_rec("p0", [w_hs, w_9, eos_id], False)]},
                },
                "macro_swap_interaction": None,
                "surgical_patches": {"l0": 0.3},
            }
        },
    }
    for g_ov in (None, {}, {"p0": "42"}):
        o904 = recensus_report_v80(r904_base, tokenizer=tok, gold_answers=g_ov)
        assert o904["stage3_causal_localization"]["16"]["macro_swap_interaction"] is None
        assert o904["stage3_causal_localization"]["16"]["surgical_patches"] == {"l0": 0.3}
    o904_chg = recensus_report_v80(r904_base, tokenizer=tok, gold_answers={"p0": "9"})
    assert o904_chg["stage3_causal_localization"]["16"]["macro_swap_interaction"][
        "reasoning_interaction_residual"
    ] == -1.0
    assert o904_chg["stage3_causal_localization"]["16"]["surgical_patches"] is None
    # Converse: valid +1.0 + summary-only Holdout peer preserved under identical override!
    r904_conv = copy.deepcopy(r904_base)
    r904_conv["stage3_causal_localization"]["16"]["macro_swap_arms"]["Holdout"] = {"strict_accuracy": 0.5}
    r904_conv["stage3_causal_localization"]["16"]["macro_swap_interaction"] = {"reasoning_interaction_residual": 1.0}
    o904_c = recensus_report_v80(r904_conv, tokenizer=tok, gold_answers={"p0": "42"})
    assert o904_c["stage3_causal_localization"]["16"]["macro_swap_interaction"]["reasoning_interaction_residual"] == 1.0
    assert o904_c["stage3_causal_localization"]["16"]["macro_swap_arms"]["Holdout"]["strict_accuracy"] == 0.5

    # 5. R9-05: Unknown prior EOS (None) vs explicit empty [] flips Wrong->Truncated & invalidates causal evidence!
    r905_rec = _rec("p0", list(range(30, 46)), False, gold="42", hit=False)
    r905_rec["strict_pred"], r905_rec["fallback_pred"] = None, None
    r905_rep: dict[str, Any] = {
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "budget": 16,
                "teacher": {"records": [r905_rec]},
                "fcd_pivots": [{"problem_id": "p0", "t_fcd": 1}],
            }
        },
        "stage2_subspace_and_state_geometry": {"123": {"layer_geometry": {"l0": 0.7}}},
        "stage3_causal_localization": {"123": {"surgical_patches": {"l0": 0.4}}},
    }
    o905_none = recensus_report_v80(r905_rep)
    assert o905_none["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"][0]["strict_outcome"] == "wrong"
    assert o905_none["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == [{"problem_id": "p0", "t_fcd": 1}]
    assert o905_none["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] == {"l0": 0.7}
    o905_empty = recensus_report_v80(r905_rep, eos_token_ids=[])
    assert o905_empty["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["records"][0]["strict_outcome"] == "truncated"
    assert o905_empty["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == []
    assert o905_empty["stage2_subspace_and_state_geometry"]["123"]["layer_geometry"] is None
    assert o905_empty["stage3_causal_localization"]["123"]["surgical_patches"] is None
    # Pass 2 with persisted [] and explicit [] is idempotent (known empty == known empty)!
    o905_p2_in = copy.deepcopy(o905_empty)
    o905_p2_in["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] = [{"problem_id": "p0", "t_fcd": 1}]
    assert recensus_report_v80(o905_p2_in, eos_token_ids=[])["stage1_dual_prefix_and_fcd"]["16"]["fcd_pivots"] == [
        {"problem_id": "p0", "t_fcd": 1}
    ]

    # 6. R9-06: Exact O(N) cross-character UTF-8 digit flags across ALL 64/64 partitions of "é０é"!
    utf_bytes = "é０é".encode()  # 7 bytes: é=[0,2), ０=[2,5), é=[5,7)
    for mask in range(64):
        cuts = [0] + [i + 1 for i in range(6) if (mask >> i) & 1] + [7]
        chunks = [utf_bytes[cuts[j] : cuts[j + 1]] for j in range(len(cuts) - 1)]
        want_flags = [cuts[j] < 5 and cuts[j + 1] > 2 for j in range(len(chunks))]

        class _PartTok:
            def __init__(self, chs: list[bytes]) -> None:
                self.chs = chs

            def decode(self, ids: list[int]) -> str:
                return b"".join(self.chs[i] for i in ids).decode("utf-8", errors="replace")

        _, got_flags = infer_numeric_flags_from_tokens_v80(_PartTok(chunks), list(range(len(chunks))))
        assert got_flags == want_flags, (chunks, got_flags, want_flags)
    # Deterministic O(N) decode visits on 2,000 unresolved tokens WITH embedded 3-byte digit!
    class _EmbTok:
        def __init__(self) -> None:
            self.visits = 0
            self.m = {1: b"\x80", 2: b"\xef", 3: b"\xbc", 4: b"\x90"}

        def decode(self, ids: list[int]) -> str:
            self.visits += len(ids)
            return b"".join(self.m[i] for i in ids).decode("utf-8", errors="replace")

    et = _EmbTok()
    _, ef = infer_numeric_flags_from_tokens_v80(et, [1] * 1000 + [2, 3, 4] + [1] * 997)
    assert sum(ef) == 3 and ef[1000:1003] == [True, True, True] and et.visits <= 16 * 2000
    # Astra exact 5-token witness appended to 16 Wait tokens -> answer_truncation/truncated (NOT repetition_loop)!
    class _WaitUtfTok:
        m = {w_w: b"Wait ", 101: b"\xc3", 102: b"\xa9\xef", 103: b"\xbc", 104: b"\x90\xc3", 105: b"\xa9"}

        def decode(self, ids: list[int]) -> str:
            return b"".join(self.m[i] for i in ids).decode("utf-8", errors="replace")

    wut = _WaitUtfTok()
    w_seq = [w_w] * 16 + [101, 102, 103, 104, 105]
    _, w_flags = infer_numeric_flags_from_tokens_v80(wut, w_seq)
    assert w_flags[-5:] == [False, True, True, True, False]
    w_res = extract_gsm8k_answer_v80(
        wut.decode(w_seq), gold_answer="42", token_ids=w_seq, token_is_numeric=w_flags, hit_max_tokens=True
    )
    assert w_res["failure_mode"] == "answer_truncation" and w_res["strict_outcome"] == "truncated"

    # 7. R9-09: Private _any_truncated MUST NEVER leak into recensus_diff when cut_s is True!
    r909_rep: dict[str, Any] = {
        "resolved_eos_token_ids": [eos_id],
        "stage1_dual_prefix_and_fcd": {
            "16": {
                "teacher": {"records": [_rec("p0", [w_hs, w_42, eos_id, eos_id], True, gold="42")]},
                "per_problem_token_scores": [
                    {"problem_id": "p0", "teacher_prefix": {"kl_forward": [0.1, 0.2, 0.0, 0.0]}}
                ],
            }
        },
    }
    o909 = recensus_report_v80(r909_rep)
    rd909 = o909["stage1_dual_prefix_and_fcd"]["16"]["teacher"]["recensus_diff"]
    assert not any(k.startswith("_") for k in rd909), rd909
    kl_p0 = o909["stage1_dual_prefix_and_fcd"]["16"]["per_problem_token_scores"][0]["teacher_prefix"]["kl_forward"]
    assert len(kl_p0) == 3


def test_r11_interaction_consistency_holdout_and_signed_parser_v80() -> None:
    """Verify ALL 7 R10 findings (R10-01..R10-07): EOS/gold/depth consistency, Holdout, signed/sep ops, 6 mutants."""
    import itertools

    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id
    w_hs, w_42, w_9 = tok.encode_words(["####", "42", "9"])
    g42, g9, core_arms = [w_hs, w_42, eos_id], [w_hs, w_9, eos_id], ("T", "S", "Swap_VocabOnly", "Swap_BackboneOnly")

    def _rec(pid: str, gids: list[int], ok: bool, *, gold: str | None = None, depth: int = 0) -> dict[str, Any]:
        r: dict[str, Any] = {
            "problem_id": pid, "gen_ids": list(gids), "gen_len": len(gids), "gen_is_numeric": [False] * len(gids),
            "hit_max_tokens": False, "correct_strict": ok, "correct_fallback": ok, "gold_in_trace": ok,
            "closed_think": True, "strict_pred": "42" if ok else "9", "fallback_pred": "42" if ok else "9",
            "failure_mode": "correct" if ok else "math_semantic_error", "prompt_initial_think_depth": depth,
        }
        return {**r, "gold_answer": gold} if gold is not None else r

    def _mk_rep(
        bk: str, s1_t: dict[str, Any], s1_s: dict[str, Any], s3_arms: dict[str, Any], *,
        top_eos: list[int] | None = None, s1_eos: list[int] | None = None, s3_eos: list[int] | None = None,
        inter: Any = None, patches: Any = None, s1_key: str = "16", s2: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        s1_b: dict[str, Any] = {
            "teacher": {"records": [s1_t]}, "student": {"records": [s1_s]},
            **({"budget": 3} if s1_key == "3" else {}), **({"resolved_eos_token_ids": list(s1_eos)} if s1_eos else {}),
        }
        s3_b: dict[str, Any] = {
            "macro_swap_arms": s3_arms, "macro_swap_interaction": copy.deepcopy(inter),
            **({"resolved_eos_token_ids": list(s3_eos)} if s3_eos else {}),
            **({"surgical_patches": copy.deepcopy(patches)} if patches is not None else {}),
        }
        return {
            "stage1_dual_prefix_and_fcd": {s1_key: s1_b}, "stage3_causal_localization": {bk: s3_b},
            **({"resolved_eos_token_ids": list(top_eos)} if top_eos else {}),
            **({"stage2_subspace_and_state_geometry": s2} if s2 is not None else {}),
        }

    def _s3(rep: dict[str, Any], bk: str, **kw: Any) -> dict[str, Any]:
        return recensus_report_v80(rep, **kw)["stage3_causal_localization"][bk]
    r_id = {"reasoning_interaction_residual": 0.0}
    r_p1 = {"reasoning_interaction_residual": 1.0}

    # 1. R10-01: Mixed Stage 1 / Stage 3 EOS policies MUST NEVER manufacture spurious interactions!
    for sum_cfg in (("T", "S"), ("T",), ("S",), core_arms, ()):
        s3_e = {
            nm: {"strict_accuracy": 0.0, **({} if nm in sum_cfg else {"records": [_rec("p0", g42, False, gold="42")]})}
            for nm in core_arms
        }
        r1001 = _mk_rep(
            "3", _rec("p0", g42, True, gold="42"), _rec("p0", g42, True, gold="42"), s3_e,
            s1_eos=[eos_id], s3_eos=[777], inter=r_id, patches={"l0": 0.4}, s1_key="3",
        )
        o_mix = recensus_report_v80(r1001, tokenizer=tok)
        s3_mix = o_mix["stage3_causal_localization"]["3"]
        if any(k in sum_cfg for k in ("T", "S")):
            assert s3_mix["macro_swap_interaction"] is None and s3_mix["surgical_patches"] is None
            assert s3_mix["causal_evidence_invalidated_by_recensus"] is True
            assert all(s3_mix["macro_swap_arms"][k]["strict_accuracy"] is None for k in ("T", "S") if k in sum_cfg)
            assert _s3(o_mix, "3", tokenizer=tok)["macro_swap_interaction"] is None
        else:
            assert s3_mix["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0
        if sum_cfg == ("T", "S"):
            for ceos, want_acc in (([eos_id], 1.0), ([777], 0.0)):
                s3_c = _s3(r1001, "3", tokenizer=tok, eos_token_ids=ceos)
                assert s3_c["macro_swap_arms"]["T"]["strict_accuracy"] == want_acc
                assert s3_c["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0

    # 2. R10-02: Partial gold metadata (T/S omit gold, V/B carry "9") NEVER permits incompatible +2.0 residual!
    for matched_f, ts_recs_f in ((True, False), (True, True), (False, True)):
        bk = "16" if matched_f else "123"
        ts_e = {"strict_accuracy": 1.0, **({"records": [_rec("p0", g42, True)]} if ts_recs_f else {})}
        arms_g = {
            **{k: copy.deepcopy(ts_e) for k in ("T", "S")},
            **{k: {"strict_accuracy": 0.0, "records": [_rec("p0", g42, False, gold="9")]} for k in core_arms[2:]},
        }
        r1002 = _mk_rep(bk, _rec("p0", g42, True), _rec("p0", g42, True), arms_g, top_eos=[eos_id], inter=r_id)
        assert _s3(r1002, bk)["macro_swap_interaction"] is None
        s3_2 = _s3(r1002, bk, tokenizer=tok)
        if ts_recs_f:
            assert all(s3_2["macro_swap_arms"][k]["recensus_diff"]["used_gold_reparse_count"] == 1 for k in ("T", "S"))
            assert s3_2["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0
        else:
            assert s3_2["macro_swap_interaction"] is None
        for g_ov in ("42", "9"):
            s3_ov = _s3(r1002, bk, tokenizer=tok, gold_answers={"p0": g_ov})
            assert s3_ov["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0

    # 3. R10-03: Unrelated Holdout records NEVER resurrect None, suppress valid +1.0, or shield summary-only core!
    def _mk_h(bk_h: str, prior_inter: Any, b_sum: bool, h_rec: dict[str, Any] | None) -> dict[str, Any]:
        b_arm = {"strict_accuracy": 0.0, **({} if b_sum else {"records": [_rec("p0", g9, False, gold="42")]})}
        h_ext = {"Holdout": {"strict_accuracy": 1.0, "records": [h_rec]}, "Holdout2": {"strict_accuracy": 0.5}}
        ah: dict[str, Any] = {
            "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
            **{k: {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold="42")]} for k in core_arms[1:3]},
            "Swap_BackboneOnly": b_arm, **(h_ext if h_rec else {}),
        }
        return _mk_rep(
            bk_h, _rec("p0", g42, True, gold="42"), _rec("p0", g9, False, gold="42"), ah,
            top_eos=[eos_id], inter=prior_inter, patches={"l0": 0.3},
        )
    h_dup, h_ok = _rec("h", [w_hs, w_42, eos_id, eos_id], True, gold="42"), _rec("h", g42, True, gold="42")
    for bk in ("16", "123"):
        for h_rec, g_ov in ((None, None), (h_ok, None), (h_dup, None), (h_ok, {"h": "9"})):
            s3_r = _s3(_mk_h(bk, None, False, h_rec), bk, tokenizer=tok, gold_answers=g_ov)
            assert s3_r["macro_swap_interaction"] is None and s3_r["surgical_patches"] == {"l0": 0.3}
        for h_rec, g_ov in ((h_dup, None), (h_ok, {"h": "9"})):
            s3_s = _s3(_mk_h(bk, r_p1, True, h_rec), bk, tokenizer=tok, gold_answers=g_ov)
            si_s = s3_s["macro_swap_interaction"]
            assert (si_s["reasoning_interaction_residual"] == 1.0) if bk == "16" else (si_s is None)
            assert s3_s["macro_swap_arms"]["Swap_BackboneOnly"]["strict_accuracy"] == 0.0
            assert s3_s["macro_swap_arms"]["Holdout2"]["strict_accuracy"] is None
    unm_sh = _mk_rep(
        "123", _rec("p0", g42, True, gold="42"), _rec("p0", g9, False, gold="42"),
        {
            **{k: {"strict_accuracy": 1.0 if k == "T" else 0.0} for k in core_arms},
            "Holdout": {"strict_accuracy": 1.0, "records": [h_ok]},
        },
        top_eos=[eos_id], inter=r_p1, patches={"l0": 0.4},
    )
    for kw in ({"gold_answers": {"p0": "9"}}, {"initial_think_depths": {"p0": 1}}):
        s3_sh = _s3(unm_sh, "123", tokenizer=tok, **kw)
        assert s3_sh["macro_swap_interaction"] is None and s3_sh["surgical_patches"] is None
        assert all(s3_sh["macro_swap_arms"][k]["strict_accuracy"] is None for k in core_arms)

    # 4. R10-05: Cross-arm initial thinking depth mismatch (0 vs 1) MUST invalidate interaction until harmonized!
    for bk in ("16", "123"):
        d0_a = {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42", depth=0)]}
        d1_a = {"strict_accuracy": 0.0, "records": [_rec("p0", g42, False, gold="42", depth=1)]}
        r1005 = _mk_rep(
            bk, _rec("p0", g42, True, gold="42", depth=0), _rec("p0", g42, True, gold="42", depth=0),
            {**{k: copy.deepcopy(d0_a) for k in ("T", "S")}, **{k: copy.deepcopy(d1_a) for k in core_arms[2:]}},
            top_eos=[eos_id], inter={"reasoning_interaction_residual": 2.0},
        )
        assert _s3(r1005, bk, tokenizer=tok)["macro_swap_interaction"] is None
        for d_h in (0, 1):
            s3_h = _s3(r1005, bk, tokenizer=tok, initial_think_depths={"p0": d_h})
            assert s3_h["macro_swap_interaction"]["reasoning_interaction_residual"] == 0.0

    # 5. R10-04 & R10-06: Malformed signed/unsigned/separated ops (120+ cases), comma boundaries & prose controls!
    for hsp, bop, uop, brhs in itertools.product(
        (" ", "\t", "\u00a0", "\u202f", "\u2009"), ("+", "-"), ("+", "-"), ("3/0", "1e+", "3..5", "3,,000", "$-3", ".")
    ):
        rm = extract_gsm8k_answer_v80(f"<think>10{bop}{hsp}{uop}{brhs}", gold_answer="10", hit_max_tokens=True)
        assert rm["fallback_pred"] is None and not rm["gold_in_trace"] and rm["failure_mode"] == "reverify_truncation"
    for bad_sep in (
        "<think>10+ 3/0", "<think>10+ 1e+", "<think>10+ 3..5", "<think>10+ 3,,000", "<think>10+ $$3", "<think>10+ .",
        "<think>10+ 3+ -3/0", "<think>10 + - 3", "<think>10 - - 3", "<think>10 + + 3", "<think>10 -- (3 + 5)",
        "<think>10 ++ (3 + 5)", "<think>10 +- (3 + 5)", "<think>10 -+ (3 + 5)", "<think>10 --(3 + 5)",
        "<think>10 -- 3", "<think>10 --3", "<think>10 + - (3 + 5)", "<think>10 + -3/0", "<think>10 + 3/0",
        "<think>10 + 3 -- (5)", "<think>10 + -1e+ 5", "<think>10+ -3,42", "<think>10 + 3,42",
    ):
        rs = extract_gsm8k_answer_v80(bad_sep, gold_answer="10", hit_max_tokens=True)
        assert rs["fallback_pred"] is None and not rs["gold_in_trace"] and rs["failure_mode"] == "reverify_truncation"
    coks = ("<think>10-- (3 + 5),42", "<think>10-- (3 + 5), 42", "<think>10 -- (3 + 5),42", "<think>10 + - (3 + 5),42")
    for cok in coks:
        rc = extract_gsm8k_answer_v80(cok, gold_answer="42")
        assert rc["fallback_pred"] == "42" and rc["gold_in_trace"] is True
        assert extract_gsm8k_answer_v80(cok, gold_answer="10")["gold_in_trace"] is False
    for prose_ok, want_p in (
        ("<think>Wait -- 42", "42"), ("<think>10. -- 42", "42"), ("<think>10, -- 42", "42"),
        ("<think>10 -- Answer 42", "42"), ("<think>10 --\n42", "42"), ("<think>10 --word 42", "42"),
        ("<think>10 - apples = 5", "5"), ("<think>10 + -(3)", "3"), ("<think>10 + -3", "-3"),
        ("<think>10 + (3 + 5)", "5"), ("<think>10 + 3 + 5", "5"), ("<think>10+ 3+ 5", "5"),
    ):
        rp = extract_gsm8k_answer_v80(prose_ok, gold_answer=want_p)
        assert rp["fallback_pred"] == want_p and rp["gold_in_trace"] is True
    assert extract_gsm8k_answer_v80("<think>" + "10 + " * 1000 + "-3/0", gold_answer="10")["fallback_pred"] is None

    # 6. R10-07: Kill ALL 6 surviving mutations from R10 audit!
    g9_7 = [w_hs, w_9, 777]
    r_m1 = _mk_rep(
        "16", _rec("p0", [w_hs, w_42, w_9], True, gold="42"), _rec("p0", [w_hs, w_9], False, gold="42"),
        {
            "T": {"strict_accuracy": 1.0, "records": [_rec("p0", [w_hs, w_42, w_9, 777], True, gold="42")]},
            **{k: {"strict_accuracy": 0.0, "records": [_rec("p0", g9_7, False, gold="42")]} for k in core_arms[1:]},
        },
        s1_eos=[w_9], s3_eos=[777], inter=r_p1,
    )
    t_m1 = _s3(r_m1, "16", tokenizer=tok)["macro_swap_arms"]["T"]
    assert t_m1["strict_accuracy"] == 0.0 and t_m1["records"][0]["strict_pred"] is None
    r_m23 = _mk_rep(
        "123", _rec("p0", g42, True, gold="42"), _rec("p0", g9, False, gold="42"),
        {
            "T": {"strict_accuracy": 1.0, "records": [_rec("p0", g42, True, gold="42")]},
            **{k: {"strict_accuracy": 0.0, "records": [_rec("p0", g9, False, gold="42")]} for k in core_arms[1:]},
        },
        top_eos=[eos_id, 777], s1_eos=[eos_id, 777], s3_eos=[eos_id, 777], inter=r_p1,
        s2={"123": {"resolved_eos_token_ids": [eos_id, 777], "layer_geometry": {"l0": 0.5}}},
    )
    o_m23 = recensus_report_v80(r_m23, tokenizer=tok, eos_token_ids=[eos_id])
    s2_m23 = o_m23["stage2_subspace_and_state_geometry"]["123"]
    assert s2_m23["resolved_eos_token_ids"] == [eos_id] and s2_m23["layer_geometry"] is None
    assert o_m23["stage3_causal_localization"]["123"]["resolved_eos_token_ids"] == [eos_id]
    r_m4 = extract_gsm8k_answer_v80("<think>10-- ([3] + 5)", gold_answer="5", hit_max_tokens=True)
    assert r_m4["fallback_pred"] is None and not r_m4["gold_in_trace"] and r_m4["failure_mode"] == "reverify_truncation"
    assert extract_gsm8k_answer_v80("<think>10-- ([3 + 5) 42", gold_answer="42")["fallback_pred"] == "42"
    class _AdjDigTok:
        chs = [b"\xef", b"\xbc", b"\x90\xef", b"\xbc", b"\x91"]
        def decode(self, ids: list[int]) -> str:
            return b"".join(self.chs[i] for i in ids).decode("utf-8", errors="replace")
    assert infer_numeric_flags_from_tokens_v80(_AdjDigTok(), [0, 1, 2, 3, 4])[1] == [True] * 5
