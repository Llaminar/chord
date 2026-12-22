# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive zero-transformers & genuine-Qwen2 test suite for ``chord_v80.competency_eval``."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import subprocess
import sys
import types
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.competency_eval import (
    COMPETENCY_EVAL_SCHEMA_V80,
    IFEVAL_VERIFIER_REGISTRY_V80,
    MMLU_SUBJECT_TO_CATEGORY_V80,
    CompetencyBridgeConfigV80,
    CompetencyDatasetsV80,
    CompetencySuiteConfigV80,
    DecodeBackendV80,
    HumanEvalProblemV80,
    IFEvalPromptV80,
    MiniPureLinearLmV80,
    MultiDocQaSourceV80,
    SyntheticByteTokenizerV80,
    assert_generation_identity_v80,
    build_gate11_free_generation_evidence_v80,
    build_long_context_suite_for_length_v80,
    chunked_argmax_from_hidden_v80,
    chunked_token_logprobs_v80,
    compute_calibration_table_sha256_v80,
    compute_paired_binary_summary_v80,
    compute_paired_continuous_summary_v80,
    compute_qa_em_f1_v80,
    compute_retention_ratio_v80,
    decode_generated_until_eos_v80,
    estimate_dense_kv_state_vram_gib_v80,
    evaluate_gsm8k_v80,
    evaluate_humaneval_v80,
    evaluate_ifeval_v80,
    evaluate_long_context_length_v80,
    evaluate_math500_v80,
    evaluate_multiple_choice_v80,
    exact_binomial_tail_half_ieee_v80,
    exact_mcnemar_test_ieee_v80,
    extract_finite_timing_ms_v80,
    extract_gsm8k_answer_v80,
    extract_humaneval_completion_v80,
    extract_last_boxed_v80,
    extract_math500_answer_v80,
    format_arc_item_v80,
    format_mmlu_item_v80,
    generate_batched_fallback_v80,
    gsm8k_answers_equal_v80,
    left_pad_token_batches_v80,
    load_arc_challenge_dataset_v80,
    load_bucket_calibration_table_v80,
    load_gsm8k_dataset_v80,
    load_hf_model_and_tokenizer_v80,
    load_humaneval_dataset_v80,
    load_ifeval_dataset_v80,
    load_math500_dataset_v80,
    load_mmlu_dataset_v80,
    load_multidoc_qa_dataset_v80,
    main,
    math500_answers_equal_v80,
    normalize_qa_answer_v80,
    prepare_calibration_table_for_model_v80,
    profile_context_efficiency_v80,
    resolve_dataset_revision_v80,
    resolve_decode_backend_v80,
    resolve_eos_token_ids_v80,
    run_live_hf_competency_v80,
    run_paired_competency_suite_v80,
    run_self_test_v80,
    run_smoke_v80,
    run_strict_fakecuda_audit_v80,
    score_choices_fallback_v80,
    score_long_context_prediction_v80,
    stratify_mmlu_items_v80,
    validate_gate11_binding_v80,
    verify_humaneval_candidate_v80,
    verify_ifeval_instruction_v80,
    verify_ifeval_response_v80,
    verify_transpiled_wrapper_config_v80,
)
from chord_v80.competency_eval.backend_fallback import transpile_synthetic_fallback_v80
from chord_v80.competency_eval.cli import _fakecuda_competency_probe_v80, _parse_dataset_revisions_v80
from chord_v80.competency_eval.hf_loaders import resolve_torch_dtype_v80
from chord_v80.competency_eval.humaneval_eval import (
    format_humaneval_prompt_v80,
    make_smoke_humaneval_problems_v80,
)
from chord_v80.competency_eval.long_context_tasks import (
    build_distractor_pool_v80,
    build_freq_aggregation_items_v80,
    build_multidoc_qa_items_v80,
    build_niah_multikey_items_v80,
    build_variable_tracking_items_v80,
    default_multidoc_qa_sources_v80,
)
from chord_v80.competency_eval.math_eval import (
    format_gsm8k_prompt_v80,
    format_math500_prompt_v80,
    make_smoke_math_problems_v80,
    normalize_math_expr_v80,
    try_eval_math_float_v80,
    try_parse_exact_rational_v80,
)
from chord_v80.competency_eval.mc_eval import make_smoke_mc_items_v80, mmlu_category_for_subject_v80
from chord_v80.competency_eval.runner import (
    _compute_pillar_seq_cap_v80,
    _evaluate_single_pillar_v80,
    _resolve_pad_token_id_v80,
    _safe_ratio_v80,
)
from chord_v80.dense_bridge.diagnostics import evaluate_stage4_acceptance_gates_v80
from chord_v80.hub.json_strict import loads_strict_rfc8259

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "src" / "chord_v80" / "competency_eval"
BENCH_CLI = REPO_ROOT / "benchmarks" / "v7_0_transport" / "transpiled_competency_bench_v80.py"
PINNED_DS_SHA = "c" * 40
PINNED_MODEL_SHA = "a" * 40


def _make_scripted_generate_fn(tok: SyntheticByteTokenizerV80, reply_fn: Any) -> Any:
    def _gen(
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        max_new_tokens: int,
        cache_factory: Any = None,
        eos_token_id: Any = None,
        pad_token_id: int = 0,
        vocab_chunk_size: int = 4096,
        early_stop_check_every: int = 8,
    ) -> dict[str, Any]:
        del cache_factory, eos_token_id, vocab_chunk_size, early_stop_check_every
        is_chord = getattr(model, "_chord_bridge_wrapper", None) is not None
        arm_cfg = getattr(getattr(model, "_chord_bridge_wrapper", None), "config", None)
        arm_name = getattr(arm_cfg, "arm", "dense") if is_chord else "dense"
        rows = input_ids.detach().to("cpu").tolist()
        masks = (
            attention_mask.detach().to("cpu").tolist() if attention_mask is not None else [[1] * len(r) for r in rows]
        )
        encoded: list[list[int]] = []
        lengths: list[int] = []
        for r, m in zip(rows, masks, strict=True):
            real_ids = [tid for tid, mv in zip(r, m, strict=True) if mv]
            prompt_txt = tok.decode(real_ids, skip_special_tokens=True)
            ans_txt = str(reply_fn(prompt_txt, arm_name))
            ids = tok.encode(ans_txt)[: max(1, int(max_new_tokens))]
            if not ids:
                ids = [tok.eos_token_id]
            encoded.append(ids)
            lengths.append(len(ids))
        max_l = max(len(x) for x in encoded)
        padded = [x + [int(pad_token_id)] * (max_l - len(x)) for x in encoded]
        gen_t = torch.tensor(padded, dtype=torch.int64, device=input_ids.device)
        len_t = torch.tensor(lengths, dtype=torch.int64, device=input_ids.device)
        return {
            "generated_ids": gen_t,
            "full_ids": torch.cat([input_ids, gen_t], dim=1),
            "gen_lengths": len_t,
            "prefill_ms": 2.0 if is_chord else 4.0,
            "decode_ms": 1.0 if is_chord else 2.0,
            "decode_tok_per_s": 100.0 if is_chord else 50.0,
            "peak_vram_gib": 1.0 if is_chord else 2.5,
            "state_vram_gib": 0.25 if is_chord else 0.0,
            "is_transpiled_chord": is_chord,
        }

    return _gen


def test_stats_exact_mcnemar_and_gate11_binding_v80() -> None:
    # P2.4: HotpotQA special-answer F1 == 0.0 on mismatch (`yes no` vs `yes`)
    assert normalize_qa_answer_v80("The quick, Brown! A dog.") == "quick brown dog"
    assert compute_qa_em_f1_v80("yes no", ["yes"])["f1"] == 0.0
    assert compute_qa_em_f1_v80("yes", ["yes"])["exact_match"] is True
    assert compute_qa_em_f1_v80("the Norway!", ["Norway", "Kingdom of Norway"])["exact_match"] is True
    assert 0.6 < compute_qa_em_f1_v80("northern Norway", ["Norway"])["f1"] < 0.7
    assert compute_qa_em_f1_v80("Sweden", ["Norway"])["f1"] == 0.0
    assert compute_qa_em_f1_v80("!!!", ["Norway"])["f1"] == 0.0
    assert compute_qa_em_f1_v80("!!!", ["???"])["exact_match"] is True
    with pytest.raises(ValueError):
        compute_qa_em_f1_v80("x", ["", "   "])

    # P1.8: Exact <= 0.5-ULP McNemar precision at b=1024, c=1000 & finite retention ratio
    for b_cnt, c_cnt in ((0, 0), (5, 0), (550, 520), (1024, 1000), (1024, 1024)):
        m_tot = b_cnt + c_cnt
        if m_tot == 0:
            truth = 1.0
        else:
            k_min = min(b_cnt, c_cnt)
            truth = min(1.0, float(Fraction(sum(math.comb(m_tot, j) for j in range(k_min + 1)), 1 << (m_tot - 1))))
        a_out = [True] * b_cnt + [False] * c_cnt + [True]
        b_out = [False] * b_cnt + [True] * c_cnt + [True]
        got = exact_mcnemar_test_ieee_v80(a_out, b_out)["exact_p_two_sided"]
        assert abs(got - truth) <= 1.0e-15
    assert exact_binomial_tail_half_ieee_v80(-1, 5) == 0.0
    assert exact_binomial_tail_half_ieee_v80(5, 5) == 1.0
    assert exact_binomial_tail_half_ieee_v80(0, 1, two_sided=True) == 1.0
    with pytest.raises(ValueError):
        exact_binomial_tail_half_ieee_v80(0, -1)
    with pytest.raises(ValueError):
        exact_mcnemar_test_ieee_v80([], [])

    assert compute_retention_ratio_v80(0.8, 0.8) == pytest.approx(1.0)
    assert compute_retention_ratio_v80(0.5, 0.0) is None
    assert compute_retention_ratio_v80(1.0, 5.0e-324) is None
    with pytest.raises(ValueError):
        compute_retention_ratio_v80(float("nan"), 0.5)

    paired = compute_paired_binary_summary_v80([True, True, False, False], [True, False, True, False], n_bootstrap=100)
    assert paired["mcnemar"]["n10_chord_only"] == 1 and paired["mcnemar"]["n01_dense_only"] == 1
    with pytest.raises(ValueError):
        compute_paired_binary_summary_v80([], [])
    with pytest.raises(ValueError):
        compute_paired_binary_summary_v80([True], [True, False])

    cont = compute_paired_continuous_summary_v80([0.5, 1.0], [0.75, 1.0], n_bootstrap=100)
    assert cont["delta"] == pytest.approx(0.125)
    with pytest.raises(ValueError):
        compute_paired_continuous_summary_v80([float("inf")], [1.0])
    with pytest.raises(ValueError):
        compute_paired_continuous_summary_v80([], [])

    # P0.3: Per-benchmark regression guard + strict arm & min_cross_level validation
    cfg = {
        "evaluated_arm": "A8",
        "seq_len": 4096,
        "sink_len": 4,
        "local_window": 64,
        "page_size": 16,
        "middle_b_open": 32,
        "anchor_b_open": 64,
        "min_cross_level": 4,
    }
    ev_pass = build_gate11_free_generation_evidence_v80(
        dense_outcomes=[True, False, True, True],
        chord_outcomes=[True, True, True, True],
        per_benchmark_rates={"humaneval": {"num_prompts": 4, "dense_rate": 0.75, "bridge_rate": 1.0}},
        calib_table_sha256="d" * 64,
        n_bootstrap=100,
        **cfg,
    )
    assert ev_pass["no_regression"] is True and ev_pass["a8_calibrated"] is True
    assert validate_gate11_binding_v80(ev_pass, cfg, require_a8=True) is True

    # Pooled `[1, 0]` vs `[0, 1]` MUST FAIL no_regression because bench_a regressed `1.0 -> 0.0`!
    ev_cancel = build_gate11_free_generation_evidence_v80(
        dense_outcomes=[True, False],
        chord_outcomes=[False, True],
        per_benchmark_rates={
            "bench_a": {"num_prompts": 1, "dense_rate": 1.0, "bridge_rate": 0.0},
            "bench_b": {"num_prompts": 1, "dense_rate": 0.0, "bridge_rate": 1.0},
        },
        calib_table_sha256="d" * 64,
        n_bootstrap=100,
        **cfg,
    )
    assert ev_cancel["aggregate_no_regression"] is True
    assert ev_cancel["per_benchmark_no_regression"] is False
    assert ev_cancel["no_regression"] is False
    assert ev_cancel["regressed_benchmarks"] == ["bench_a"]

    diag_base = {
        "config": cfg,
        "calibration_disjoint_ok": True,
        "calibration": {"fitted": True},
        "arms": {
            "A3": {"mean_terminal_kl": 0.04},
            "A4": {"mean_terminal_kl": 0.04},
            "A8": {"mean_terminal_kl": 0.03, "worst_domain_terminal_kl": 0.06},
        },
        "diagnostics": {"evaluated_arm": "A8", "closed_cells_mean": 4.0},
        "exact_cell_parity_ok": True,
        "free_generation_evidence": ev_pass,
    }
    gates_pass = evaluate_stage4_acceptance_gates_v80(diag_base)
    assert gates_pass["protected_free_generation_no_regression"]["pass"] is True
    gates_fail = evaluate_stage4_acceptance_gates_v80({**diag_base, "free_generation_evidence": ev_cancel})
    assert gates_fail["protected_free_generation_no_regression"]["pass"] is False

    # Reject unknown arm, non-bool verified_transpiled, bool int, bad min_cross_level, bad rates
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True], chord_outcomes=[True], n_bootstrap=100, **{**cfg, "evaluated_arm": "A99"}
        )
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True],
            chord_outcomes=[True],
            verified_transpiled=1,
            n_bootstrap=100,
            **cfg,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        bad_cfg: dict[str, Any] = {**cfg, "seq_len": True}
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True], chord_outcomes=[True], n_bootstrap=100, **bad_cfg
        )
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True], chord_outcomes=[True], n_bootstrap=100, **{**cfg, "seq_len": 0}
        )
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True], chord_outcomes=[True], tolerance=-1.0, n_bootstrap=100, **cfg
        )

    assert validate_gate11_binding_v80({**ev_pass, "evaluated_arm": "A99"}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "evaluated_arm": "A7"}, cfg) is False
    assert (
        validate_gate11_binding_v80({**ev_pass, "evaluated_arm": "A7"}, {**cfg, "evaluated_arm": "A7"}, require_a8=True)
        is False
    )
    assert validate_gate11_binding_v80({**ev_pass, "verified_transpiled": False}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "min_cross_level": 55}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "seq_len": True}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "num_prompts": 0}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "dense_pass_rate": "bad"}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "dense_pass_rate": True}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "bridge_pass_rate": 1.5}, cfg) is False
    # Round 3 P0.3D: reject uncalibrated A8, malformed SHA, missing/empty/mismatched per_benchmark_rates
    assert validate_gate11_binding_v80({**ev_pass, "a8_calibrated": False}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "calib_table_sha256": None}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "calib_table_sha256": "short"}, cfg) is False
    assert validate_gate11_binding_v80({k: v for k, v in ev_pass.items() if k != "per_benchmark_rates"}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "per_benchmark_rates": {}}, cfg) is False
    assert validate_gate11_binding_v80({**ev_pass, "per_benchmark_rates": {"h": "bad"}}, cfg) is False
    assert validate_gate11_binding_v80(
        {**ev_pass, "per_benchmark_rates": {"h": {"num_prompts": 0, "dense_rate": 0.5, "bridge_rate": 0.5}}}, cfg
    ) is False
    assert validate_gate11_binding_v80(
        {**ev_pass, "per_benchmark_rates": {"h": {"num_prompts": 4, "dense_rate": True, "bridge_rate": 0.5}}}, cfg
    ) is False
    assert validate_gate11_binding_v80(
        {**ev_pass, "per_benchmark_rates": {"h": {"num_prompts": 4, "dense_rate": "bad", "bridge_rate": 0.5}}}, cfg
    ) is False
    assert validate_gate11_binding_v80(
        {**ev_pass, "per_benchmark_rates": {"h": {"num_prompts": 4, "dense_rate": 1.5, "bridge_rate": 0.5}}}, cfg
    ) is False
    assert validate_gate11_binding_v80(
        {**ev_pass, "per_benchmark_rates": {"h": {"num_prompts": 4, "dense_rate": 0.8, "bridge_rate": 0.2}}}, cfg
    ) is False
    assert validate_gate11_binding_v80(
        {**ev_pass, "per_benchmark_rates": {"h": {"num_prompts": 2, "dense_rate": 0.5, "bridge_rate": 0.5}}}, cfg
    ) is False
    assert validate_gate11_binding_v80({**ev_pass, "per_benchmark_no_regression": False}, cfg) is False
    # Round 4 P0.3: weighted per-benchmark vs aggregate mismatch & expected_calib_sha256 check
    assert (
        validate_gate11_binding_v80(
            {
                **ev_pass,
                "dense_pass_rate": 0.0,
                "bridge_pass_rate": 0.0,
                "per_benchmark_rates": {"humaneval": {"num_prompts": 4, "dense_rate": 1.0, "bridge_rate": 1.0}},
            },
            cfg,
        )
        is False
    )
    assert validate_gate11_binding_v80(ev_pass, cfg, require_a8=True, expected_calib_sha256="d" * 64) is True
    assert validate_gate11_binding_v80(ev_pass, cfg, require_a8=True, expected_calib_sha256="f" * 64) is False
    assert (
        validate_gate11_binding_v80(ev_pass, {**cfg, "calib_table_sha256": "f" * 64}, require_a8=True) is False
    )
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True], chord_outcomes=[True], calib_table_sha256="not_hex64", n_bootstrap=100, **cfg
        )
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True],
            chord_outcomes=[True],
            per_benchmark_rates={"h": {"num_prompts": 1, "dense_rate": 1.5, "bridge_rate": 1.0}},
            n_bootstrap=100,
            **cfg,
        )
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[True, False],
            chord_outcomes=[True, True],
            per_benchmark_rates={"h": {"num_prompts": 1, "dense_rate": 0.5, "bridge_rate": 1.0}},
            n_bootstrap=100,
            **cfg,
        )
    with pytest.raises(ValueError):
        build_gate11_free_generation_evidence_v80(
            dense_outcomes=[False, False],
            chord_outcomes=[False, False],
            per_benchmark_rates={"h": {"num_prompts": 2, "dense_rate": 1.0, "bridge_rate": 1.0}},
            n_bootstrap=100,
            **cfg,
        )


def test_backend_fakecuda_fp64_argmax_eos_and_calib_loader_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = run_strict_fakecuda_audit_v80(_fakecuda_competency_probe_v80, mv_elem_cap=2 * 32 * 64, quad_seq_len=32)
    assert report.passed is True
    assert all(len(v) == 0 for v in report.violations.values())
    assert all(report.positive_controls.values())

    # P2.2: FP64 precision preserved in chunked_argmax_from_hidden_v80 (`[1.0, 1.0000000001] -> 1`)
    h64 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    w64 = torch.tensor([[1.0, 0.0], [1.0000000001, 0.0]], dtype=torch.float64)
    assert chunked_argmax_from_hidden_v80(h64, w64, vocab_chunk_size=1).tolist() == [1]

    torch.manual_seed(123)
    h = torch.randn((3, 12), dtype=torch.float32)
    w = torch.randn((23, 12), dtype=torch.float32)
    targets = torch.tensor([0, 11, 22], dtype=torch.int64)
    ref_lp = (
        F.log_softmax(F.linear(h, w).to(torch.float64), dim=-1).gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    )
    assert torch.allclose(chunked_token_logprobs_v80(h, w, targets, vocab_chunk_size=7), ref_lp, atol=1e-12)
    with pytest.raises(ValueError):
        chunked_argmax_from_hidden_v80(h, w, vocab_chunk_size=0)
    with pytest.raises(ValueError):
        chunked_token_logprobs_v80(h, w, targets, vocab_chunk_size=0)

    # P1.5: Multi-EOS stopping (`[151645, 151643]` stops at FIRST EOS ID `[5, 151643, 6, 151645] -> [5]`)
    class _QwenLikeTok:
        eos_token_id = 151645
        all_special_ids = [151645, 151643, 999]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return ",".join(str(x) for x in ids)

    q_mod = types.SimpleNamespace(
        generation_config=types.SimpleNamespace(eos_token_id=[151645, 151643]),
        config=types.SimpleNamespace(eos_token_id=151645),
    )
    eos_ids = resolve_eos_token_ids_v80(q_mod, _QwenLikeTok())
    assert eos_ids == (151645, 151643)
    assert decode_generated_until_eos_v80(_QwenLikeTok(), [5, 999, 151643, 6, 151645, 7], eos_token_ids=eos_ids) == "5"
    assert decode_generated_until_eos_v80(_QwenLikeTok(), [151643, 6], eos_token_ids=eos_ids) == ""

    # P0.3: Calibration JSON loader + validation guards
    cal_ok = tmp_path / "calib_ok.json"
    cal_ok.write_text(
        json.dumps(
            {
                "calibration": {
                    "fitted": True,
                    "total_count": 16.0,
                    "bucket_edges": [0.25, 1.0],
                    "eta": 2.0,
                    "c_table": {"0": [[0.1, -0.2, 0.3]]},
                }
            }
        ),
        encoding="utf-8",
    )
    tbl, sha = load_bucket_calibration_table_v80(cal_ok)
    assert len(sha) == 64 and 0 in tbl.c_table and tuple(tbl.c_table[0].shape) == (1, 3) and tbl.total_count == 16.0

    for bad_idx, bad_payload in enumerate(
        (
            "[]",
            json.dumps({"calibration": "not_dict"}),
            json.dumps({"fitted": False, "total_count": 1.0, "bucket_edges": [1.0], "c_table": {"0": [[0.0, 0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [], "c_table": {"0": [[0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [True], "c_table": {"0": [[0.0, 0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "c_table": {}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [2.0, 1.0], "c_table": {"0": [[0.0, 0.0, 0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "eta": True, "c_table": {"0": [[0.0, 0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "eta": 0.0, "c_table": {"0": [[0.0, 0.0]]}}),
            json.dumps({"bucket_edges": [1.0], "c_table": {"0": [[0.0, 0.0]]}}),
            json.dumps({"total_count": 0.0, "bucket_edges": [1.0], "c_table": {"0": [[0.0, 0.0]]}}),
            json.dumps({"total_count": True, "bucket_edges": [1.0], "c_table": {"0": [[0.0, 0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "c_table": {"-1": [[0.0, 0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "c_table": {"0": "bad"}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "c_table": {"0": [[0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "c_table": {"0": [[True, 0.0]]}}),
            json.dumps({"total_count": 1.0, "bucket_edges": [1.0], "c_table": {"0": [[float("nan"), 0.0]]}}),
        )
    ):
        bp = tmp_path / f"bad_cal_{bad_idx}.json"
        bp.write_text(bad_payload, encoding="utf-8")
        with pytest.raises(ValueError):
            load_bucket_calibration_table_v80(bp)

    assert_generation_identity_v80({"is_transpiled_chord": True}, expect_transpiled=True)
    assert_generation_identity_v80({}, expect_transpiled=None)
    with pytest.raises(RuntimeError):
        assert_generation_identity_v80({}, expect_transpiled=True)
    with pytest.raises(RuntimeError):
        assert_generation_identity_v80({"is_transpiled_chord": False}, expect_transpiled=True)

    # Fallback generation, scoring, left-pad, and backend resolver
    ids, mask = left_pad_token_batches_v80([[5, 6], [7, 8, 9]], pad_token_id=0, device="cpu")
    assert ids.tolist() == [[0, 5, 6], [7, 8, 9]] and mask.tolist() == [[0, 1, 1], [1, 1, 1]]
    with pytest.raises(ValueError):
        left_pad_token_batches_v80([], pad_token_id=0, device="cpu")
    with pytest.raises(ValueError):
        left_pad_token_batches_v80([[]], pad_token_id=0, device="cpu")

    lm = MiniPureLinearLmV80(vocab_size=32, d_model=8).eval()

    class _LogitsOnlyLm(nn.Module):
        def __init__(self, inner: MiniPureLinearLmV80) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
            return types.SimpleNamespace(logits=self.inner(input_ids, attention_mask=attention_mask))

    class _EosLm(nn.Module):
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            del attention_mask
            b, t = input_ids.shape
            out = torch.full((b, t, 8), -10.0, dtype=torch.float32)
            out[:, :, 1] = 10.0
            return out

    logits_lm = _LogitsOnlyLm(lm).eval()
    g1 = generate_batched_fallback_v80(
        lm, ids, mask, max_new_tokens=4, eos_token_id=[1, 2], vocab_chunk_size=8, early_stop_check_every=1
    )
    g2 = generate_batched_fallback_v80(logits_lm, ids, None, max_new_tokens=4, eos_token_id=1, early_stop_check_every=1)
    g_eos = generate_batched_fallback_v80(
        _EosLm(), ids, None, max_new_tokens=6, eos_token_id=1, early_stop_check_every=1
    )
    assert (
        g1["generated_ids"].shape[0] == 2
        and g2["generated_ids"].shape[0] == 2
        and int(g_eos["generated_ids"].shape[1]) == 1
    )
    with pytest.raises(ValueError):
        generate_batched_fallback_v80(lm, ids, mask, max_new_tokens=0)

    c1 = [[[4], [5], [6]], [[7], [8], [9]]]
    assert torch.allclose(
        score_choices_fallback_v80(lm, ids, c1, attention_mask=mask, vocab_chunk_size=8),
        score_choices_fallback_v80(logits_lm, ids, c1, attention_mask=mask),
        atol=1e-6,
    )
    assert score_choices_fallback_v80(logits_lm, ids, c1, attention_mask=None).shape == (2, 3)
    multi = [[[4, 5], [6, 7, 8]], [[9, 10, 11], [12]]]
    assert torch.allclose(
        score_choices_fallback_v80(lm, ids, multi, attention_mask=mask, vocab_chunk_size=8, length_normalize=True),
        score_choices_fallback_v80(logits_lm, ids, multi, attention_mask=mask, length_normalize=True),
        atol=1e-6,
    )
    assert score_choices_fallback_v80(lm, ids, [[[4, 5], [6, 7]], [[8, 9], [10, 11]]], attention_mask=mask).shape == (
        2,
        2,
    )
    with pytest.raises(ValueError):
        score_choices_fallback_v80(lm, ids, [[[4]]])
    with pytest.raises(ValueError):
        score_choices_fallback_v80(lm, ids, [[[4], [5]], [[6]]])
    with pytest.raises(ValueError):
        score_choices_fallback_v80(lm, ids, [[[]], [[4]]])

    bcfg = CompetencyBridgeConfigV80(arm="A7", max_seq_len=4096)
    bcfg_a8 = bcfg.with_arm("A8", max_seq_len=1024)
    assert bcfg_a8.to_gate11_binding(1024)["evaluated_arm"] == "A8"
    assert bcfg_a8.to_decode_config(CompetencyBridgeConfigV80) == bcfg_a8
    with transpile_synthetic_fallback_v80(lm, config=bcfg) as w1:
        assert w1.state_memory_bytes(2) > 0
        with transpile_synthetic_fallback_v80(lm, config=bcfg_a8):
            assert lm._chord_bridge_wrapper.config.arm == "A8"
        assert lm._chord_bridge_wrapper.config.arm == "A7"
    assert getattr(lm, "_chord_bridge_wrapper", None) is None

    monkeypatch.setitem(sys.modules, "chord_v80.dense_bridge_decode", None)
    assert resolve_decode_backend_v80(require_live=False).is_live_bridge_decode is False
    with pytest.raises(RuntimeError):
        resolve_decode_backend_v80(require_live=True)

    tok = SyntheticByteTokenizerV80()
    enc_sp = tok.encode("Hi", add_special_tokens=True)
    assert enc_sp[0] == tok.bos_token_id and tok.decode(enc_sp, skip_special_tokens=True) == "Hi"
    assert tok.decode([0, 4 + 65], skip_special_tokens=False) == "A"


def test_humaneval_extractor_p23_sandbox_and_eval_v80() -> None:
    probs = make_smoke_humaneval_problems_v80()
    p0 = probs[0]
    assert "Complete the following" in format_humaneval_prompt_v80(p0, instruct_prefix=True)
    assert format_humaneval_prompt_v80(p0, instruct_prefix=False) == p0.prompt

    # P2.3: prose before fenced python, trailing prose after function body, helper def before entry_point
    c_prose_fence = extract_humaneval_completion_v80(
        p0.prompt,
        "Here is the solution:\n```python\n    return [x + 1 for x in nums]\n```\nHope this helps!",
        p0.entry_point,
    )
    assert verify_humaneval_candidate_v80(c_prose_fence, p0)["category"] == "passed"

    c_trailing_prose = extract_humaneval_completion_v80(
        p0.prompt,
        "    return [x + 1 for x in nums]\nThis function adds one to every element.\n",
        p0.entry_point,
    )
    assert verify_humaneval_candidate_v80(c_trailing_prose, p0)["category"] == "passed"

    c_helper_before = extract_humaneval_completion_v80(
        p0.prompt,
        "Explanation line\ndef _inc(v):\n    return v + 1\n\n"
        "def add_one_all(nums):\n    return [_inc(x) for x in nums]\n\nDone!\n",
        p0.entry_point,
    )
    assert verify_humaneval_candidate_v80(c_helper_before, p0)["category"] == "passed"

    c_unclosed_fence = extract_humaneval_completion_v80(
        p0.prompt, "```python\n    return [x + 1 for x in nums]\n", p0.entry_point
    )
    assert verify_humaneval_candidate_v80(c_unclosed_fence, p0)["category"] == "passed"
    c_trail_fence = extract_humaneval_completion_v80(
        p0.prompt, "    return [x + 1 for x in nums]\nif __name__ == '__main__':\n    pass\n```", p0.entry_point
    )
    assert verify_humaneval_candidate_v80(c_trail_fence, p0)["category"] == "passed"

    assert verify_humaneval_candidate_v80("def bad(:\n", p0)["category"] == "syntax"
    assert verify_humaneval_candidate_v80(p0.prompt + "    return []\n", p0)["category"] == "assertion"
    assert verify_humaneval_candidate_v80(p0.prompt + "    return 1 / 0\n", p0)["category"] == "runtime"
    assert (
        verify_humaneval_candidate_v80(p0.prompt + "    while True:\n        pass\n", p0, timeout_sec=0.2)["category"]
        == "timeout"
    )

    with pytest.raises(ValueError):
        verify_humaneval_candidate_v80("pass", HumanEvalProblemV80("x", "", "def check(c): pass", "bad;id"))
    with pytest.raises(ValueError):
        verify_humaneval_candidate_v80("pass", HumanEvalProblemV80("x", "", "   ", "good_id"))

    tok = SyntheticByteTokenizerV80()
    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    gen_fn = _make_scripted_generate_fn(
        tok, lambda pr, _arm: "    return [x + 1 for x in nums]\n" if "add_one_all" in pr else "    return False\n"
    )
    res = evaluate_humaneval_v80(
        lm, tok, probs, generate_fn=gen_fn, batch_size=2, max_new_tokens=64, expect_transpiled=False
    )
    assert res["pass_at_1"] == pytest.approx(0.5) and res["failure_breakdown"]["assertion"] == 1
    with pytest.raises(ValueError):
        evaluate_humaneval_v80(lm, tok, [], generate_fn=gen_fn)
    with pytest.raises(ValueError):
        evaluate_humaneval_v80(lm, tok, probs, generate_fn=gen_fn, batch_size=0)
    with pytest.raises(ValueError):
        evaluate_humaneval_v80(lm, tok, [p0, p0], generate_fn=gen_fn)


def test_math_p17_all_19_witnesses_and_eval_v80() -> None:
    assert "#### <number>" in format_gsm8k_prompt_v80("2 + 2?")
    assert "\\boxed{...}" in format_math500_prompt_v80("2 + 2?")

    # All P1.7 GSM8K extraction witnesses
    assert extract_gsm8k_answer_v80("#### −7") == "-7"
    assert extract_gsm8k_answer_v80("#### .25") == ".25"
    assert extract_gsm8k_answer_v80("#### 2 1/2") == "2 1/2"
    assert extract_gsm8k_answer_v80("The answer is 12.50.") == "12.50"
    assert extract_gsm8k_answer_v80("Answer: 1,234.") == "1,234"
    assert extract_gsm8k_answer_v80("Total is #### $1,234.50") == "1,234.50"
    assert extract_gsm8k_answer_v80(r"Thus \boxed{99}") == "99"
    assert extract_gsm8k_answer_v80("We get 12 and finally 42") == "42"
    assert extract_gsm8k_answer_v80("The answer is unknown.") is None

    assert extract_last_boxed_v80(r"Wait \boxedfoo{1} then \boxed{\frac{\sqrt{2}}{2}}") == r"\frac{\sqrt{2}}{2}"
    assert extract_last_boxed_v80(r"First \boxed{1}, second \fbox{42}") == "42"
    assert extract_last_boxed_v80(r"Answer: \boxed 7.") == "7"
    assert extract_last_boxed_v80(r"Set \boxed{\{1, 2\}}") == r"\{1, 2\}"
    assert extract_last_boxed_v80(r"Unclosed \boxed{1 + 2") is None
    assert extract_last_boxed_v80(r"Trailing \boxed   ") is None

    assert extract_math500_answer_v80(r"Therefore \boxed{3/4}") == "3/4"
    assert extract_math500_answer_v80("Result #### 5.") == "5"
    assert extract_math500_answer_v80("The answer is 2*pi.") == "2*pi"
    assert extract_math500_answer_v80("Nothing here") is None

    # All P1.7 equivalence & no-crash witnesses
    assert math500_answers_equal_v80("2 1/2", "21/2") is False
    assert math500_answers_equal_v80(r"2\frac{1}{2}", "10.5") is False
    assert math500_answers_equal_v80(r"2\frac{1}{2}", "2.5") is True
    assert math500_answers_equal_v80("(1,234)", "1234") is False
    assert math500_answers_equal_v80("[1/2, 2)", "[0.5, 2)") is True
    assert math500_answers_equal_v80("[1/2, 2)", "(0.5, 2)") is False
    assert math500_answers_equal_v80("{1, 2}", "{2, 1}") is True
    assert math500_answers_equal_v80("{1, 2}", "{1, 3}") is False
    assert math500_answers_equal_v80("x + x", "2x") is True
    assert math500_answers_equal_v80("X", "x") is False
    assert math500_answers_equal_v80("Yes", "yes") is True
    assert math500_answers_equal_v80("1/2)", "0.5") is False
    assert math500_answers_equal_v80("1/0", "1/0") is False
    assert math500_answers_equal_v80("NaN", "nan") is False
    assert math500_answers_equal_v80("1/1e309", "0") is False
    assert try_eval_math_float_v80("(-1)**0.5") is None
    assert try_eval_math_float_v80(r"\sqrt[3]{-8}") == pytest.approx(-2.0)
    assert try_eval_math_float_v80("(-2)^3") == pytest.approx(-8.0)

    assert normalize_math_expr_v80(r"\left(\dfrac12 + \sqrt2^\circ\right).") == r"\frac{1}{2} + \sqrt{2}"
    assert normalize_math_expr_v80(r"(1)+(2)") == "(1)+(2)"
    assert try_parse_exact_rational_v80(r"-2\frac{1}{2}") == Fraction(-5, 2)
    assert try_parse_exact_rational_v80("-2 1/2") == Fraction(-5, 2)
    assert try_parse_exact_rational_v80("2 1/0") is None
    assert try_parse_exact_rational_v80(r"2\frac{1}{0}") is None
    assert try_parse_exact_rational_v80("1/0") is None
    assert try_parse_exact_rational_v80("NaN") is None
    assert try_eval_math_float_v80(r"+5 - 2 * 3 / 2") == pytest.approx(2.0)
    assert try_eval_math_float_v80("50%") == pytest.approx(50.0)
    assert try_eval_math_float_v80("") is None
    assert try_eval_math_float_v80("2^100") is None
    assert try_eval_math_float_v80("~1") is None
    assert try_eval_math_float_v80("1 // 2") is None
    assert try_eval_math_float_v80("sqrt(1, 2)") is None
    assert try_eval_math_float_v80("+".join(["1"] * 30)) is None
    assert gsm8k_answers_equal_v80("1,250.5", "2501/2") is True
    assert gsm8k_answers_equal_v80("sqrt(4)", "2") is True
    assert gsm8k_answers_equal_v80(None, "2") is False
    assert gsm8k_answers_equal_v80("abc", "2") is False
    assert math500_answers_equal_v80(r"(\frac{1}{2}, \frac{3}{2})", "0.5, 1.5") is True
    assert math500_answers_equal_v80("1/2, 3/2", "0.5, 1.5") is True
    assert math500_answers_equal_v80("{1, 2}", "{1}") is False
    assert math500_answers_equal_v80("(1, 2)", "1") is False
    assert math500_answers_equal_v80("x + 1", "x + 2") is False
    assert math500_answers_equal_v80("x + 1", "y + 1") is False
    assert math500_answers_equal_v80("x + 1", "2x +") is False
    assert math500_answers_equal_v80(r"\frac{1}{x - 1.37}", r"(x - 1.37)^{-1}") is True
    assert math500_answers_equal_v80(r"(\{1\})", r"\{1\}") is True
    assert math500_answers_equal_v80(None, "1") is False
    assert try_eval_math_float_v80(r"\fracfoo{1}{2}") is None
    assert try_eval_math_float_v80(r"\frac{1}") is None
    assert try_eval_math_float_v80(r"\sqrtfoo{4}") is None
    assert try_eval_math_float_v80(r"\sqrt[3]4") is None
    assert try_eval_math_float_v80("1e308 * 10") is None
    assert try_eval_math_float_v80("1e309") is None
    assert try_eval_math_float_v80("(-2)**0.25") is None
    assert try_eval_math_float_v80("1e200 ** 2") is None
    assert try_eval_math_float_v80("sqrt(-1)") is None

    tok = SyntheticByteTokenizerV80()
    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    gsm_probs, m500_probs = make_smoke_math_problems_v80()
    gen_fn = _make_scripted_generate_fn(
        tok, lambda pr, _arm: "#### 10" if "apples" in pr else (r"\boxed{3/4}" if "2}{4}" in pr else "none")
    )
    assert (
        evaluate_gsm8k_v80(lm, tok, gsm_probs, generate_fn=gen_fn, batch_size=2, max_new_tokens=32)["accuracy"] == 0.5
    )
    r_m500 = evaluate_math500_v80(lm, tok, m500_probs, generate_fn=gen_fn, batch_size=2, max_new_tokens=32)
    assert r_m500["accuracy"] == 0.5 and "Algebra" in r_m500["by_subject"]
    with pytest.raises(ValueError):
        evaluate_gsm8k_v80(lm, tok, [], generate_fn=gen_fn)
    with pytest.raises(ValueError):
        evaluate_gsm8k_v80(lm, tok, [gsm_probs[0], gsm_probs[0]], generate_fn=gen_fn)
    with pytest.raises(ValueError):
        evaluate_math500_v80(lm, tok, m500_probs, generate_fn=gen_fn, batch_size=0)


def test_mc_mmlu_p21_anatomy_and_p22_nan_guard_v80() -> None:
    # P2.1: Official MMLU supercategory counts (18 STEM, 13 Humanities, 12 Social Sciences, 14 Other; anatomy -> Other)
    assert mmlu_category_for_subject_v80("anatomy") == "Other"
    counts = {
        c: sum(1 for v in MMLU_SUBJECT_TO_CATEGORY_V80.values() if v == c)
        for c in set(MMLU_SUBJECT_TO_CATEGORY_V80.values())
    }
    assert counts == {"STEM": 18, "Humanities": 13, "Social Sciences": 12, "Other": 14}
    assert mmlu_category_for_subject_v80("unknown_topic") == "Other"

    with pytest.raises(ValueError):
        format_mmlu_item_v80("bad", "Q", ["only_one"], 0)
    with pytest.raises(ValueError):
        format_mmlu_item_v80("bad", "Q", ["a", "b"], 2)
    with pytest.raises(ValueError):
        format_arc_item_v80("bad", "Q", ["A"], ["x"], "A")
    with pytest.raises(ValueError):
        format_arc_item_v80("bad", "Q", ["A", "B"], ["x", "y"], "Z")

    mmlu_items, arc_items = make_smoke_mc_items_v80()
    assert len(stratify_mmlu_items_v80(mmlu_items, None)) == 4
    strat2 = stratify_mmlu_items_v80(mmlu_items, 2)
    assert len(strat2) == 2 and len({x.category for x in strat2}) == 2
    assert len(stratify_mmlu_items_v80([mmlu_items[0], mmlu_items[0], mmlu_items[1]], 2)) == 2
    with pytest.raises(ValueError):
        stratify_mmlu_items_v80(mmlu_items, 0)

    class _SpaceStripTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [4 + b for b in text.encode("utf-8")] if text.strip() == text else []

    class _EmptyTok:
        def encode(self, text: str) -> list[int]:
            del text
            return []

    def _zero_sc(*_a: Any, **_kw: Any) -> torch.Tensor:
        return torch.zeros((1, 4), dtype=torch.float64)

    assert (
        evaluate_multiple_choice_v80(
            None, _SpaceStripTok(), [mmlu_items[0]], benchmark_name="mmlu", score_choices_fn=_zero_sc
        )["num_items"]
        == 1
    )
    with pytest.raises(ValueError):
        evaluate_multiple_choice_v80(
            None, _EmptyTok(), [mmlu_items[0]], benchmark_name="mmlu", score_choices_fn=_zero_sc
        )

    def _nan_score(*_a: Any, **_kw: Any) -> torch.Tensor:
        return torch.tensor([[float("nan"), 0.0, 0.0, 0.0]], dtype=torch.float64)

    # P2.2: Non-finite scores MUST fail closed instead of awarding credit via argmax!
    with pytest.raises(ValueError):
        evaluate_multiple_choice_v80(
            None, SyntheticByteTokenizerV80(), [mmlu_items[0]], benchmark_name="mmlu", score_choices_fn=_nan_score
        )

    def _mock_score(_m: Any, prompt_ids: torch.Tensor, choice_ids_list: Any, **_kw: Any) -> torch.Tensor:
        out = torch.zeros((int(prompt_ids.shape[0]), len(choice_ids_list[0])), dtype=torch.float64)
        out[:, 0] = 1.0
        return out

    class _NoKwTok:
        def encode(self, text: str) -> list[int]:
            return [4 + b for b in text.encode("utf-8")]

    res_arc = evaluate_multiple_choice_v80(
        None,
        _NoKwTok(),
        arc_items,
        benchmark_name="arc_challenge",
        score_choices_fn=_mock_score,
        batch_size=2,
        length_normalize=True,
    )
    assert res_arc["outcomes"] == [False, True]
    with pytest.raises(ValueError):
        evaluate_multiple_choice_v80(None, _NoKwTok(), [], benchmark_name="arc", score_choices_fn=_mock_score)
    with pytest.raises(ValueError):
        evaluate_multiple_choice_v80(
            None, _NoKwTok(), arc_items, benchmark_name="arc", score_choices_fn=_mock_score, batch_size=0
        )


def test_ifeval_p16_strict_empty_zero_thresholds_and_verifiers_v80() -> None:
    assert len(IFEVAL_VERIFIER_REGISTRY_V80) == 25
    v_fn = verify_ifeval_instruction_v80

    # P1.6: Empty/whitespace response MUST yield 0.0 strict credit across ALL constraints
    assert v_fn("punctuation:no_comma", "", {}) == (False, True)
    assert v_fn("keywords:forbidden_words", "   ", {"forbidden_words": ["banana"]}) == (False, True)

    # P1.6: Explicit 0 thresholds preserved (NOT replaced by 1!)
    assert v_fn("keywords:frequency", "clean text", {"keyword": "banana", "frequency": 0, "relation": "at least"}) == (
        True,
        True,
    )
    assert v_fn(
        "keywords:letter_frequency", "cat", {"letter": "z", "let_frequency": 0, "let_relation": "at least"}
    ) == (True, True)

    # P1.6: Official verifier edge cases
    assert v_fn("length_constraints:number_paragraphs", "A ***   *** B", {"num_paragraphs": 2}) == (False, True)
    assert v_fn("length_constraints:number_paragraphs", "*** A *** B ***", {"num_paragraphs": 2}) == (True, True)
    assert v_fn("combination:two_responses", "A ******   ****** B", {}) == (False, True)
    assert v_fn("combination:two_responses", "****** A ****** B ******", {}) == (True, True)
    assert v_fn("combination:two_responses", "Hello ****** hello", {}) == (True, True)
    assert v_fn("detectable_content:number_placeholders", "Hi [ name ]!", {"num_placeholders": 1}) == (True, True)
    assert v_fn("detectable_content:postscript", "Body\nP.P.S. Extra", {"postscript_marker": "P.P.S"}) == (True, True)
    assert v_fn("detectable_content:postscript", "Hi", {"postscript_marker": "   "}) == (False, True)
    assert v_fn("detectable_format:number_bullet_lists", "-item1\n*item2", {"num_bullets": 2}) == (True, True)
    assert v_fn("detectable_format:constrained_response", "My answer is no.", {}) == (True, True)
    assert v_fn("detectable_format:constrained_response", "my answer is no.", {}) == (False, True)
    assert v_fn("detectable_format:number_highlighted_sections", "*   * **  **", {"num_highlights": 1}) == (False, True)
    assert v_fn(
        "detectable_format:multiple_sections",
        "Section 1 A\nSection 2 B",
        {"section_spliter": "Section", "num_sections": 2},
    ) == (True, True)
    assert v_fn("detectable_format:multiple_sections", "Hi", {"section_spliter": "   ", "num_sections": 1}) == (
        False,
        True,
    )
    assert v_fn("detectable_format:json_format", '```json\n{"a": 1}\n```', {}) == (True, True)
    assert v_fn("detectable_format:json_format", '```python\n{"a": 1}\n```', {}) == (False, True)
    assert v_fn("detectable_format:json_format", "```json unclosed", {}) == (False, True)
    assert v_fn("detectable_format:json_format", "``````", {}) == (False, True)
    assert v_fn("detectable_format:title", "<<   >>", {}) == (False, True)
    assert v_fn("change_case:english_capital", "ПРИВЕТ МИР", {}) == (False, True)
    assert v_fn("change_case:english_lowercase", "le renard est dans la foret avec le vent", {}) == (False, True)
    assert v_fn(
        "change_case:capital_word_frequency",
        "WELL-KNOWN FACTS",
        {"capital_frequency": 2, "capital_relation": "at least"},
    ) == (True, True)
    assert v_fn("language:response_language", "こんにちは世界です", {"language": "ja"}) == (True, True)
    assert v_fn("language:response_language", "Привет мир и друзья", {"language": "ru"}) == (True, True)
    assert v_fn("language:response_language", "Bonjour le monde et la vie", {"language": "fr"}) == (True, True)
    assert v_fn("language:response_language", "12345", {"language": "ru"}) == (False, True)
    assert v_fn("language:response_language", "!!!", {"language": "en"}) == (False, True)
    assert v_fn("language:response_language", "hello", {"language": "zz"}) == (False, True)
    assert v_fn("keywords:frequency", "one", {"keyword": "", "frequency": 1}) == (False, True)
    assert v_fn("keywords:letter_frequency", "cat", {"letter": "ab", "let_frequency": 1}) == (False, True)
    assert v_fn(
        "length_constraints:number_sentences", "Dr. Smith paid 3.14.", {"num_sentences": 2, "relation": "less than"}
    ) == (True, True)
    assert v_fn(
        "length_constraints:nth_paragraph_first_word",
        "Only one",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "x"},
    ) == (False, True)
    assert v_fn("unknown:future_constraint", "anything", {}) == (False, False)

    # Empty EOS-only responses -> 0.0 prompt & 0.0 instruction accuracy
    tok = SyntheticByteTokenizerV80()
    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    empty_gen = _make_scripted_generate_fn(tok, lambda _pr, _arm: "")
    p_empty = [
        IFEvalPromptV80(
            "e0", "p0", ("punctuation:no_comma", "keywords:forbidden_words"), ({}, {"forbidden_words": ["x"]})
        ),
    ]
    r_empty = evaluate_ifeval_v80(lm, tok, p_empty, generate_fn=empty_gen, batch_size=1, max_new_tokens=8)
    assert r_empty["prompt_level_strict_acc"] == 0.0 and r_empty["instruction_level_strict_acc"] == 0.0

    # Fail-closed on unsupported instruction IDs by default
    p_unsup = [IFEvalPromptV80("u0", "p0", ("unknown:id",), ({},))]
    with pytest.raises(ValueError):
        evaluate_ifeval_v80(lm, tok, p_unsup, generate_fn=empty_gen, batch_size=1, max_new_tokens=8)
    r_allow = evaluate_ifeval_v80(
        lm, tok, p_unsup, generate_fn=empty_gen, batch_size=1, max_new_tokens=8, fail_on_unsupported=False
    )
    assert r_allow["unsupported_instruction_ids"] == ["unknown:id"]

    with pytest.raises(ValueError):
        verify_ifeval_response_v80(IFEvalPromptV80("k", "p", ("punctuation:no_comma",), ({}, {})), "hi")
    with pytest.raises(ValueError):
        verify_ifeval_response_v80(IFEvalPromptV80("k", "p", (), ()), "hi")
    with pytest.raises(ValueError):
        evaluate_ifeval_v80(lm, tok, [], generate_fn=empty_gen)
    with pytest.raises(ValueError):
        evaluate_ifeval_v80(lm, tok, p_empty, generate_fn=empty_gen, batch_size=0)
    with pytest.raises(ValueError):
        evaluate_ifeval_v80(lm, tok, [p_empty[0], p_empty[0]], generate_fn=empty_gen)


def test_long_context_p13_exact_budget_p14_state_vram_p24_scoring_v80() -> None:
    tok = SyntheticByteTokenizerV80()
    # P1.3: Distractor pool excludes QA gold answer `"Coastal tides"` cleanly
    pool = build_distractor_pool_v80(tok, seed=42, excluded_substrings=["Coastal tides"])
    assert all("coastal tides" not in sent.lower() for sent, _ in pool)
    with pytest.raises(ValueError):
        build_distractor_pool_v80(tok, seed=42, excluded_substrings=["a", "e", "i", "o", "u"])

    # P1.3: Exact token budget `len(prompt_token_ids) == context_len` + all 5 NIAH depths (incl. 90%!)
    niah = build_niah_multikey_items_v80(tok, pool, context_len=512, n_items=5, seed=42)
    assert len({it.depth for it in niah}) == 5 and 0.90 in {it.depth for it in niah}
    for it in niah:
        assert len(it.prompt_token_ids) == 512 and it.expected_answer in it.prompt
        assert score_long_context_prediction_v80(it, it.expected_answer)["exact_match"] is True
        # P2.4: Reject signed negative and contradictory `<exp> or <decoy>`!
        assert score_long_context_prediction_v80(it, f"-{it.expected_answer}")["exact_match"] is False
        assert (
            score_long_context_prediction_v80(it, f"{it.expected_answer} or {it.decoy_answers[0]}")["exact_match"]
            is False
        )

    # P1.3: Fail-closed when mandatory inserts exceed `context_len`
    with pytest.raises(ValueError):
        build_niah_multikey_items_v80(tok, pool, context_len=64, n_items=1, seed=42)

    # P1.3: True 4-hop chain has VAR_0..VAR_4
    vt = build_variable_tracking_items_v80(tok, pool, context_len=512, n_items=2, num_hops=4, seed=42)
    assert len(vt[0].prompt_token_ids) == 512 and "VAR_4 = VAR_3" in vt[0].prompt

    fa = build_freq_aggregation_items_v80(tok, pool, context_len=896, n_items=2, seed=42)
    assert len(fa[0].prompt_token_ids) == 896
    assert (
        score_long_context_prediction_v80(fa[0], f"{fa[0].expected_answer} or {fa[0].decoy_answers[0]}")["exact_match"]
        is False
    )

    # MultiDocQA gold-exclusion witness (gold = "Coastal tides" never appears in distractors)
    md_src = [MultiDocQaSourceV80("m_ct", "What shapes basins?", ("Coastal tides",), ("Doc: Coastal tides act.",))]
    md_items = build_multidoc_qa_items_v80(
        tok, build_distractor_pool_v80(tok, seed=7), md_src, context_len=512, n_items=1
    )
    assert len(md_items[0].prompt_token_ids) == 512 and md_items[0].prompt.lower().count("coastal tides") == 1
    with pytest.raises(ValueError):
        build_multidoc_qa_items_v80(tok, pool, [], context_len=512)

    # P1.4: Analytical Dense KV state VRAM > 0 & fail-closed on missing/wrong timing fields
    cfg_model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            num_hidden_layers=28, num_key_value_heads=4, num_attention_heads=28, hidden_size=3584
        ),
        parameters=lambda: iter([torch.zeros((1,), dtype=torch.bfloat16)]),
    )
    assert estimate_dense_kv_state_vram_gib_v80(cfg_model, batch_size=1, total_seq_len=32768) == pytest.approx(
        (28 * 2 * 1 * 4 * 32768 * 128 * 2) / float(1024**3)
    )
    layer_model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            layers=[types.SimpleNamespace(self_attn=types.SimpleNamespace(num_key_value_heads=2, head_dim=16))]
        ),
        parameters=lambda: iter([torch.zeros((1,), dtype=torch.float32)]),
    )
    assert estimate_dense_kv_state_vram_gib_v80(layer_model, batch_size=1, total_seq_len=64) > 0.0
    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    assert (
        profile_context_efficiency_v80(
            lm,
            context_len=16,
            decode_tokens=2,
            generate_fn=generate_batched_fallback_v80,
            device="cpu",
            warmup_runs=0,
            sample_prompt_ids=None,
        )["context_len"]
        == 16
    )
    assert (
        profile_context_efficiency_v80(
            lm,
            context_len=16,
            decode_tokens=2,
            generate_fn=generate_batched_fallback_v80,
            device="cpu",
            warmup_runs=0,
            sample_prompt_ids=[5, 6, 7],
        )["context_len"]
        == 16
    )
    bad_gen = lambda *_a, **_kw: {"is_transpiled_chord": False, "prefill_ms": 1.0}  # noqa: E731
    with pytest.raises(KeyError):
        profile_context_efficiency_v80(
            lm, context_len=32, decode_tokens=2, generate_fn=bad_gen, device="cpu", warmup_runs=0
        )
    bool_gen = lambda *_a, **_kw: {  # noqa: E731
        "is_transpiled_chord": False,
        "prefill_ms": True,
        "decode_ms": 1.0,
        "decode_tok_per_s": 1.0,
        "peak_vram_gib": 0.0,
        "state_vram_gib": 0.0,
    }
    with pytest.raises(ValueError):
        profile_context_efficiency_v80(
            lm, context_len=32, decode_tokens=2, generate_fn=bool_gen, device="cpu", warmup_runs=0
        )
    nan_gen = lambda *_a, **_kw: {  # noqa: E731
        "is_transpiled_chord": False,
        "prefill_ms": float("nan"),
        "decode_ms": 1.0,
        "decode_tok_per_s": 1.0,
        "peak_vram_gib": 0.0,
        "state_vram_gib": 0.0,
    }
    with pytest.raises(ValueError):
        profile_context_efficiency_v80(
            lm, context_len=32, decode_tokens=2, generate_fn=nan_gen, device="cpu", warmup_runs=0
        )
    with pytest.raises(RuntimeError):
        profile_context_efficiency_v80(
            lm,
            context_len=32,
            decode_tokens=2,
            generate_fn=generate_batched_fallback_v80,
            device="cpu",
            warmup_runs=0,
            expect_transpiled=True,
        )

    suite = build_long_context_suite_for_length_v80(tok, context_len=896, n_per_task=2, seed=42)
    ans_map = {it.prompt: it.expected_answer for items in suite.values() for it in items}
    gen_fn = _make_scripted_generate_fn(tok, lambda pr, _arm: ans_map.get(pr, "unknown"))
    ev = evaluate_long_context_length_v80(
        lm, tok, suite, context_len=896, generate_fn=gen_fn, batch_size=2, max_new_tokens=16, profile_decode_tokens=4
    )
    assert ev["overall_exact_match"] == pytest.approx(1.0) and "by_depth" in ev["tasks"]["niah_multikey"]


def test_hf_loaders_p11_pinned_dataset_and_model_revisions_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_revs_ds: dict[str, str | None] = {}

    def _fake_load_dataset(
        path: str, *args: Any, split: str = "test", revision: str | None = None
    ) -> list[dict[str, Any]]:
        del args, split
        seen_revs_ds[path] = revision
        if path == "openai/openai_humaneval":
            return [{"task_id": "HE/0", "prompt": "def f():\n", "test": "def check(c): pass", "entry_point": "f"}]
        if path == "openai/gsm8k":
            return [{"question": "1+1?", "answer": "1+1=2\n#### 2"}]
        if path == "HuggingFaceH4/MATH-500":
            return [{"unique_id": "M/0", "problem": "1+1", "answer": "2", "level": "1", "subject": "Algebra"}]
        if path == "cais/mmlu":
            return [
                {"question": "Q1", "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "astronomy"},
                {"question": "Q2", "choices": ["a", "b", "c", "d"], "answer": 1, "subject": "philosophy"},
            ]
        if path == "allenai/ai2_arc":
            return [
                {"id": "A/0", "question": "Q", "choices": {"label": ["A", "B"], "text": ["x", "y"]}, "answerKey": "B"}
            ]
        if path == "google/IFEval":
            return [{"key": 1, "prompt": "Say hi", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}]
        if path == "hotpotqa/hotpot_qa":
            return [
                {
                    "id": "H/0",
                    "question": "Who?",
                    "answer": "Alice",
                    "context": {"title": ["T1", "T2"], "sentences": [["Alice."], ["Other."]]},
                    "supporting_facts": {"title": ["T1"]},
                },
                {
                    "id": "H/1",
                    "question": "Fb?",
                    "answer": "Bob",
                    "context": {"title": ["Only"], "sentences": [["Bob."]]},
                    "supporting_facts": {"title": ["Missing"]},
                },
            ]
        raise AssertionError(f"Unexpected dataset {path}")

    revs_out: dict[str, str] = {}
    assert (
        len(
            load_humaneval_dataset_v80(
                revision=PINNED_DS_SHA, load_dataset_fn=_fake_load_dataset, revisions_out=revs_out
            )
        )
        == 1
    )
    assert (
        load_gsm8k_dataset_v80(
            max_problems=1, revision=PINNED_DS_SHA, load_dataset_fn=_fake_load_dataset, revisions_out=revs_out
        )[0].gold_answer
        == "2"
    )
    assert (
        load_math500_dataset_v80(
            max_problems=1, revision=PINNED_DS_SHA, load_dataset_fn=_fake_load_dataset, revisions_out=revs_out
        )[0].subject
        == "Algebra"
    )
    assert (
        len(
            load_mmlu_dataset_v80(
                max_items=2, revision=PINNED_DS_SHA, load_dataset_fn=_fake_load_dataset, revisions_out=revs_out
            )
        )
        == 2
    )
    assert (
        load_arc_challenge_dataset_v80(
            revision=PINNED_DS_SHA, load_dataset_fn=_fake_load_dataset, revisions_out=revs_out
        )[0].gold_index
        == 1
    )
    assert (
        load_ifeval_dataset_v80(revision=PINNED_DS_SHA, load_dataset_fn=_fake_load_dataset, revisions_out=revs_out)[
            0
        ].key
        == "1"
    )
    assert (
        len(
            load_multidoc_qa_dataset_v80(
                max_items=2, revision=PINNED_DS_SHA, load_dataset_fn=_fake_load_dataset, revisions_out=revs_out
            )
        )
        == 2
    )
    assert len(seen_revs_ds) == 7 and all(v == PINNED_DS_SHA for v in seen_revs_ds.values())
    assert len(revs_out) == 7

    # P1.1: Mutable dataset revision MUST fail closed; hub resolution & fallback tested cleanly
    with pytest.raises(RuntimeError):
        resolve_dataset_revision_v80("openai/gsm8k", "main")

    class _OkHubApi:
        def dataset_info(self, _did: str) -> Any:
            return types.SimpleNamespace(sha=PINNED_DS_SHA)

    class _ErrHubApi:
        def dataset_info(self, _did: str) -> Any:
            raise OSError("offline")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_OkHubApi))
    assert resolve_dataset_revision_v80("openai/gsm8k", None) == PINNED_DS_SHA
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_ErrHubApi))
    with pytest.raises(RuntimeError):
        resolve_dataset_revision_v80("openai/gsm8k", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(RuntimeError):
        resolve_dataset_revision_v80("openai/gsm8k", None)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_fake_load_dataset))
    assert len(load_humaneval_dataset_v80(revision=PINNED_DS_SHA)) == 1
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError):
        load_humaneval_dataset_v80(revision=PINNED_DS_SHA)

    assert resolve_torch_dtype_v80("bf16") is torch.bfloat16
    with pytest.raises(ValueError):
        resolve_torch_dtype_v80("int4")

    # P1.1: Post-load model `_commit_hash` mismatch MUST fail closed!
    class _FakeTok:
        @staticmethod
        def from_pretrained(_mid: str, **_kw: Any) -> Any:
            t = SyntheticByteTokenizerV80()
            t.pad_token_id = None  # type: ignore[assignment]
            return t

    class _MatchModel:
        @staticmethod
        def from_pretrained(_mid: str, **_kw: Any) -> Any:
            m = MiniPureLinearLmV80(vocab_size=260, d_model=8)
            m.config = types.SimpleNamespace(_commit_hash=PINNED_MODEL_SHA)
            return m

    class _MismatchModel:
        @staticmethod
        def from_pretrained(_mid: str, **_kw: Any) -> Any:
            m = MiniPureLinearLmV80(vocab_size=260, d_model=8)
            m.config = types.SimpleNamespace(_commit_hash="f" * 40)
            return m

    mod, tok, rev = load_hf_model_and_tokenizer_v80(
        "Qwen/Qwen2.5-7B-Instruct",
        model_revision=PINNED_MODEL_SHA,
        device="cpu",
        dtype_str="float32",
        auto_model_cls=_MatchModel,
        auto_tokenizer_cls=_FakeTok,
    )
    assert rev == PINNED_MODEL_SHA and tok.pad_token_id == tok.eos_token_id and isinstance(mod, MiniPureLinearLmV80)

    # Also test lazy transformers import + local dir (rev_arg=None) + preset pad_token_id
    class _PresetTok:
        @staticmethod
        def from_pretrained(_mid: str, **_kw: Any) -> Any:
            t = SyntheticByteTokenizerV80()
            t.pad_token_id = 0
            return t

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModelForCausalLM=_MatchModel, AutoTokenizer=_PresetTok),
    )
    mod_loc, tok_loc, rev_loc = load_hf_model_and_tokenizer_v80(str(PKG_DIR), device="cpu", dtype_str="float32")
    assert isinstance(mod_loc, MiniPureLinearLmV80) and tok_loc.pad_token_id == 0 and len(rev_loc) > 0

    with pytest.raises(RuntimeError):
        load_hf_model_and_tokenizer_v80(
            "Qwen/Qwen2.5-7B-Instruct",
            model_revision=PINNED_MODEL_SHA,
            device="cpu",
            dtype_str="float32",
            auto_model_cls=_MismatchModel,
            auto_tokenizer_cls=_FakeTok,
        )
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError):
        load_hf_model_and_tokenizer_v80(
            "Qwen/Qwen2.5-7B-Instruct", model_revision=PINNED_MODEL_SHA, device="cpu", dtype_str="float32"
        )


def test_runner_p01_real_monitor_p03_identity_and_cli_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = SyntheticByteTokenizerV80()
    # P1.3: pad_token_id == 0 MUST NOT be treated as falsy and overwritten by eos_token_id == 1!
    assert _resolve_pad_token_id_v80(tok) == 0
    assert _resolve_pad_token_id_v80(types.SimpleNamespace(pad_token_id=None, eos_token_id=7)) == 7
    assert _resolve_pad_token_id_v80(types.SimpleNamespace(pad_token_id=None, eos_token_id=None)) == 0

    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    gsm, m500 = make_smoke_math_problems_v80()
    mmlu, arc = make_smoke_mc_items_v80()
    ds = CompetencyDatasetsV80(
        humaneval=make_smoke_humaneval_problems_v80(),
        gsm8k=gsm,
        math500=m500,
        mmlu=mmlu,
        arc_challenge=arc,
        ifeval=[IFEvalPromptV80("if0", "JSON_PROMPT", ("detectable_format:json_format",), ({},))],
        multidoc_qa_sources=default_multidoc_qa_sources_v80()[:1],
    )
    gen_fn = _make_scripted_generate_fn(
        tok,
        lambda pr, _arm: (
            "    return [x + 1 for x in nums]\n"
            if "add_one_all" in pr
            else (
                "#### 10"
                if "apples" in pr
                else (r"\boxed{3/4}" if "2}{4}" in pr else ('{"ok":1}' if "JSON_PROMPT" in pr else "Norway"))
            )
        ),
    )
    backend = DecodeBackendV80(
        name="test_scripted_backend",
        is_live_bridge_decode=False,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=transpile_synthetic_fallback_v80,
        generate_fn=gen_fn,
        score_choices_fn=score_choices_fallback_v80,
    )

    # P0.3: Defective transpiler that never sets _chord_bridge_wrapper MUST fail closed!
    class _NoOpCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    bad_backend = DecodeBackendV80(
        name="bad_backend",
        is_live_bridge_decode=True,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=lambda *_a, **_kw: _NoOpCtx(),
        generate_fn=gen_fn,
        score_choices_fn=score_choices_fallback_v80,
    )
    with pytest.raises(RuntimeError):
        run_paired_competency_suite_v80(
            lm,
            tok,
            ds,
            config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), n_bootstrap=100),
            backend=bad_backend,
        )

    # P0.3: Duplicate pillars, duplicate arms, unsupported arms, uncalibrated A8 ALL fail closed!
    for bad_cfg in (
        CompetencySuiteConfigV80(arms=()),
        CompetencySuiteConfigV80(arms=("A7", "A7")),
        CompetencySuiteConfigV80(arms=("A99",)),
        CompetencySuiteConfigV80(pillars=("gsm8k", "gsm8k")),
        CompetencySuiteConfigV80(pillars=("bogus",)),
        CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A8",), require_calibrated_a8=True),
    ):
        with pytest.raises(ValueError):
            run_paired_competency_suite_v80(lm, tok, ds, config=bad_cfg, backend=backend)

    # P0.3: GSM8K-only binds actual evaluated seq_len & empty-dataset split descriptors + real monitor step recording
    from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.sample_nvidia_smi_v80",
        lambda stage, **_kw: {"stage": stage, "available": True, "gpu_util_pct": 95.0, "vram_used_mib": 12000.0},
    )
    with GPUMonitorThreadV80(interval_s=0.5, strict_stop_and_fix=True) as real_mon:
        mc_only = run_paired_competency_suite_v80(
            lm,
            tok,
            CompetencyDatasetsV80(mmlu=mmlu[:1]),
            config=CompetencySuiteConfigV80(pillars=("mmlu",), arms=("A7",), n_bootstrap=100, output_path=None),
            backend=backend,
            gpu_monitor=real_mon,
        )
        gsm_lc = run_paired_competency_suite_v80(
            lm,
            tok,
            CompetencyDatasetsV80(gsm8k=gsm[:1], multidoc_qa_sources=default_multidoc_qa_sources_v80()[:1]),
            config=CompetencySuiteConfigV80(
                pillars=("gsm8k", "long_context"),
                arms=("A7",),
                context_lengths=(896,),
                long_context_n_per_task=1,
                max_new_tokens_long_context=4,
                profile_decode_tokens=4,
                n_bootstrap=100,
                output_path=None,
            ),
            backend=backend,
            gpu_monitor=real_mon,
        )
    assert mc_only["free_generation_evidence"] is None and len(gsm_lc["gpu_monitor"]["step_timings"]) == 3
    gsm_only = run_paired_competency_suite_v80(
        lm,
        tok,
        CompetencyDatasetsV80(gsm8k=gsm),
        config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), n_bootstrap=100, output_path=None),
        backend=backend,
    )
    assert gsm_only["bridge_config"]["seq_len"] < 1000
    assert gsm_only["bridge_config"]["evaluated_arm"] == "A7"
    assert gsm_only["free_generation_evidence"]["seq_len"] == gsm_only["bridge_config"]["seq_len"]

    # Dense guard when wrapper is already attached
    with transpile_synthetic_fallback_v80(lm, config=CompetencyBridgeConfigV80()):
        with pytest.raises(RuntimeError):
            run_paired_competency_suite_v80(
                lm,
                tok,
                CompetencyDatasetsV80(gsm8k=gsm[:1]),
                config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), n_bootstrap=100),
                backend=backend,
            )

    # P1.3: Context length > model.config.max_position_embeddings fails closed!
    lm.config = types.SimpleNamespace(max_position_embeddings=256)
    with pytest.raises(ValueError):
        run_paired_competency_suite_v80(
            lm,
            tok,
            ds,
            config=CompetencySuiteConfigV80(
                pillars=("long_context",), arms=("A7",), context_lengths=(512,), n_bootstrap=100
            ),
            backend=backend,
        )
    delattr(lm, "config")
    with pytest.raises(ValueError):
        run_paired_competency_suite_v80(
            lm,
            tok,
            ds,
            config=CompetencySuiteConfigV80(
                pillars=("long_context",), arms=("A7",), context_lengths=(40,), n_bootstrap=100
            ),
            backend=backend,
        )

    assert _safe_ratio_v80(1.0, 0.0) is None
    with pytest.raises(ValueError):
        _evaluate_single_pillar_v80(
            "bogus", lm, tok, ds, backend, CompetencySuiteConfigV80(), torch.device("cpu"), 0, expect_transpiled=False
        )
    with pytest.raises(ValueError):
        _compute_pillar_seq_cap_v80("bogus", tok, ds, CompetencySuiteConfigV80())

    # P0.1: Test live runner with REAL production `GPUMonitorThreadV80` (no fake .start()/.stop() mock!)
    with pytest.raises(RuntimeError):
        run_live_hf_competency_v80(device="cpu")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError):
        run_live_hf_competency_v80(device="cuda", backend=backend)

    cal_p = tmp_path / "live_cal.json"
    cal_p.write_text(
        json.dumps(
            {
                "fitted": True,
                "total_count": 16.0,
                "bucket_edges": [0.5, 2.0],
                "eta": 2.0,
                "c_table": {"0": [[0.0, 0.0, 0.0]]},
            }
        ),
        encoding="utf-8",
    )
    live_backend = DecodeBackendV80(
        name="mock_live_bridge",
        is_live_bridge_decode=True,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=transpile_synthetic_fallback_v80,
        generate_fn=gen_fn,
        score_choices_fn=score_choices_fallback_v80,
    )
    monkeypatch.setattr(
        "chord_v80.competency_eval.live_runner.load_hf_model_and_tokenizer_v80",
        lambda *a, **kw: (lm, tok, PINNED_MODEL_SHA),
    )
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.sample_nvidia_smi_v80",
        lambda stage, **_kw: {"stage": stage, "available": True, "gpu_util_pct": 95.0, "vram_used_mib": 12000.0},
    )
    monkeypatch.setattr(
        "chord_v80.competency_eval.live_runner.run_paired_competency_suite_v80",
        lambda *a, **kw: (
            kw["gpu_monitor"].record_step("benchmark:gsm8k", 0.1),
            {
                "schema_version": COMPETENCY_EVAL_SCHEMA_V80,
                "model_id": kw["model_id"],
                "model_revision": kw["model_revision"],
                "arms": list(kw["config"].arms),
                "completed_steps": ["benchmark:gsm8k"],
                "free_generation_evidence": None,
            },
        )[1],
    )
    live_out = tmp_path / "live_real_mon.json"
    live_res = run_live_hf_competency_v80(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        model_revision=PINNED_MODEL_SHA,
        device="cuda",
        dtype_str="float32",
        config=CompetencySuiteConfigV80(
            pillars=("gsm8k",), arms=("A8",), output_path=live_out, monitor_interval_s=0.05
        ),
        calib_table_path=cal_p,
        dataset_revisions={"openai/gsm8k": PINNED_DS_SHA},
        gsm8k_n=1,
        load_dataset_fn=lambda *a, **kw: [{"question": "1+1?", "answer": "#### 2"}],
        backend=live_backend,
    )
    assert live_res["gpu_monitor"]["samples_count"] >= 3
    assert len(live_res["gpu_monitor"]["step_timings"]) == 1
    assert live_out.is_file() and (tmp_path / "live_real_mon.partial.json").is_file()
    partial_loaded = loads_strict_rfc8259((tmp_path / "live_real_mon.partial.json").read_text(encoding="utf-8"))
    assert "gpu_monitor" in partial_loaded

    assert _parse_dataset_revisions_v80([f"openai/gsm8k={PINNED_DS_SHA}"]) == {"openai/gsm8k": PINNED_DS_SHA}
    with pytest.raises(ValueError):
        _parse_dataset_revisions_v80(["missing_equals"])

    monkeypatch.setattr(
        "chord_v80.competency_eval.cli.run_live_hf_competency_v80",
        lambda **kw: {
            "schema_version": COMPETENCY_EVAL_SCHEMA_V80,
            "model_id": kw["model_id"],
            "model_revision": PINNED_MODEL_SHA,
            "arms": ["A7"],
            "completed_steps": ["benchmark:gsm8k"],
            "free_generation_evidence": None,
        },
    )
    assert main(["--live-hf", "--device", "cuda", "--pillars", "gsm8k", "--output", str(live_out)]) == 0


def test_cli_self_test_smoke_and_p25_ozaki_override_v80(tmp_path: Path) -> None:
    st = run_self_test_v80(device="cpu")
    assert st["self_test_passed"] is True
    assert main(["--self-test"]) == 0
    smoke_out = tmp_path / "cli_smoke.json"
    sm = run_smoke_v80(device="cpu", output_path=smoke_out)
    assert sm["smoke_passed"] is True and smoke_out.is_file()
    saved_smoke = loads_strict_rfc8259(smoke_out.read_text(encoding="utf-8"))
    assert saved_smoke["synthetic_verification_only"] is True
    assert saved_smoke["free_generation_evidence"]["a8_calibrated"] is True
    assert main(["--smoke", "--output", str(tmp_path / "cli_smoke2.json")]) == 0
    assert main(["--live-hf", "--device", "cpu"]) == 1

    # P2.5: Facade MUST override conflicting inherited Ozaki env vars BEFORE importing torch!
    bad_env = {**os.environ, "CUBLAS_EMULATE_DOUBLE_PRECISION": "0", "CUBLAS_EMULATION_STRATEGY": "invalid"}
    check_code = (
        f"import importlib.util, os; "
        f"spec = importlib.util.spec_from_file_location('b', {str(BENCH_CLI)!r}); "
        f"mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        f"print(os.environ['CUBLAS_EMULATE_DOUBLE_PRECISION'], os.environ['CUBLAS_EMULATION_STRATEGY'])"
    )
    proc_oz = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", "-c", check_code],
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_oz.returncode == 0 and proc_oz.stdout.strip() == "1 performant"

    proc_cpu = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(BENCH_CLI), "--live-hf", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cpu.returncode == 1
    assert json.loads(proc_cpu.stderr.strip())["ok"] is False


def test_competency_eval_ast_and_file_hygiene_v80() -> None:
    py_files = sorted(PKG_DIR.glob("*.py"))
    assert len(py_files) >= 14
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= 600, f"{fp.name} exceeds 600 lines ({len(lines)})"
        assert "pragma: no cover" not in src, f"{fp.name} contains pragma: no cover"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), f"{fp.name} contains bare assert"
            if isinstance(node, ast.keyword) and node.arg == "preexec_fn":
                raise AssertionError(f"{fp.name} passes forbidden preexec_fn kwarg")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "numpy" and not alias.name.startswith("numpy.")
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "numpy" and not node.module.startswith("numpy.")
            if isinstance(node, ast.Attribute) and node.attr == "linalg":
                raise AssertionError(f"{fp.name} references .linalg")
        for top in tree.body:
            if isinstance(top, ast.Import):
                for alias in top.names:
                    assert alias.name not in ("transformers", "datasets")
            if isinstance(top, ast.ImportFrom) and top.module:
                assert top.module.split(".")[0] not in ("transformers", "datasets")


def test_round3_astra_closure_witnesses_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 3 closure witnesses for ALL Astra R2 findings (`P0.1`, `P0.3`, `P1.1`-`P1.7`, `P2.2`-`P2.4`)."""
    from chord_v80.dense_bridge.arms import BucketCalibrationTableV80
    from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

    tok = SyntheticByteTokenizerV80()
    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    gsm, _ = make_smoke_math_problems_v80()
    mmlu, arc = make_smoke_mc_items_v80()
    gen_fn = _make_scripted_generate_fn(tok, lambda _p, _a: "#### 10")
    backend = DecodeBackendV80(
        name="r3_backend",
        is_live_bridge_decode=False,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=transpile_synthetic_fallback_v80,
        generate_fn=gen_fn,
        score_choices_fn=score_choices_fallback_v80,
    )

    # 1. P0.1: Reject strict_stop_and_fix=False on live runner AND catch late alert during final write / exit
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(ValueError):
        run_live_hf_competency_v80(
            device="cuda",
            config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), strict_stop_and_fix=False),
            backend=backend,
        )
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.sample_nvidia_smi_v80",
        lambda stage, **_kw: {"stage": stage, "available": True, "gpu_util_pct": 95.0, "vram_used_mib": 10000.0},
    )
    late_out = tmp_path / "late_abort.json"
    with GPUMonitorThreadV80(interval_s=0.5, strict_stop_and_fix=True) as mon:
        orig_atomic = __import__("chord_v80.competency_eval.runner", fromlist=["atomic_write_text"]).atomic_write_text
        triggered_once = {"done": False}

        def _inject_late_alert(p: Path, text: str) -> None:
            orig_atomic(p, text)
            if p == late_out and not triggered_once["done"]:
                triggered_once["done"] = True
                mon.stop_and_fix_triggered = True
                mon.stop_and_fix_alerts.append("late_low_util")

        monkeypatch.setattr("chord_v80.competency_eval.runner.atomic_write_text", _inject_late_alert)
        with pytest.raises(RuntimeError):
            run_paired_competency_suite_v80(
                lm,
                tok,
                CompetencyDatasetsV80(gsm8k=gsm[:1]),
                config=CompetencySuiteConfigV80(
                    pillars=("gsm8k",), arms=("A7",), n_bootstrap=100, output_path=late_out
                ),
                backend=backend,
                gpu_monitor=mon,
            )
    assert loads_strict_rfc8259(late_out.read_text(encoding="utf-8"))["status"] == "aborted_stop_and_fix"
    assert loads_strict_rfc8259(late_out.read_text(encoding="utf-8"))["free_generation_evidence"] is None
    assert loads_strict_rfc8259((tmp_path / "late_abort.partial.json").read_text(encoding="utf-8"))["status"] == (
        "aborted_stop_and_fix"
    )

    # Round 4 P0.1: Intra-stage immediate stop-and-fix BEFORE batch 2 (both generate_fn and score_choices_fn!)
    four_gsm = [type(gsm[0])(f"r4_gsm/{i}", "gsm8k", f"What is {i} + 1?", str(i + 1)) for i in range(4)]
    gen_calls = {"n": 0}
    with GPUMonitorThreadV80(interval_s=0.5, strict_stop_and_fix=True) as mon_intra:
        def _intra_gen(*a: Any, **kw: Any) -> dict[str, Any]:
            gen_calls["n"] += 1
            out = gen_fn(*a, **kw)
            mon_intra.stop_and_fix_triggered = True
            mon_intra.stop_and_fix_alerts.append("batch1_low_util")
            return out

        intra_be = DecodeBackendV80(
            name="intra_gen_be", is_live_bridge_decode=False, config_cls=CompetencyBridgeConfigV80,
            transpile_fn=transpile_synthetic_fallback_v80, generate_fn=_intra_gen,
            score_choices_fn=score_choices_fallback_v80,
        )
        with pytest.raises(RuntimeError):
            run_paired_competency_suite_v80(
                lm, tok, CompetencyDatasetsV80(gsm8k=four_gsm),
                config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), batch_size=1, n_bootstrap=100),
                backend=intra_be, gpu_monitor=mon_intra,
            )
    assert gen_calls["n"] == 1

    score_calls = {"n": 0}
    with GPUMonitorThreadV80(interval_s=0.5, strict_stop_and_fix=True) as mon_mc:
        def _intra_score(*a: Any, **kw: Any) -> torch.Tensor:
            score_calls["n"] += 1
            out = score_choices_fallback_v80(*a, **kw)
            mon_mc.stop_and_fix_triggered = True
            mon_mc.stop_and_fix_alerts.append("mc_batch1_low_util")
            return out

        intra_mc_be = DecodeBackendV80(
            name="intra_mc_be", is_live_bridge_decode=False, config_cls=CompetencyBridgeConfigV80,
            transpile_fn=transpile_synthetic_fallback_v80, generate_fn=gen_fn, score_choices_fn=_intra_score,
        )
        with pytest.raises(RuntimeError):
            run_paired_competency_suite_v80(
                lm, tok, CompetencyDatasetsV80(mmlu=mmlu[:4]),
                config=CompetencySuiteConfigV80(pillars=("mmlu",), arms=("A7",), batch_size=1, n_bootstrap=100),
                backend=intra_mc_be, gpu_monitor=mon_mc,
            )
    assert score_calls["n"] == 1

    # Round 5/6 P0.1: Alert on FINAL long-context batch MUST abort immediately (0 profiler entries!)
    # AND atomically persist aborted status on BOTH fresh AND reused-completed output paths!
    prof_entered = {"called": False}
    orig_prof = __import__(
        "chord_v80.competency_eval.long_context_eval", fromlist=["profile_context_efficiency_v80"]
    ).profile_context_efficiency_v80

    def _spy_prof(*a: Any, **kw: Any) -> dict[str, Any]:
        prof_entered["called"] = True
        return orig_prof(*a, **kw)

    monkeypatch.setattr("chord_v80.competency_eval.long_context_eval.profile_context_efficiency_v80", _spy_prof)
    for case_name, preseed in (("fresh", False), ("reused", True)):
        prof_entered["called"] = False
        lc_out = tmp_path / f"lc_abort_{case_name}.json"
        lc_partial = tmp_path / f"lc_abort_{case_name}.partial.json"
        if preseed:
            stale = json.dumps({"status": "completed", "free_generation_evidence": {"no_regression": True}}) + "\n"
            lc_out.write_text(stale, encoding="utf-8")
            lc_partial.write_text(stale, encoding="utf-8")
        lc_calls = {"n": 0}
        with GPUMonitorThreadV80(interval_s=0.5, strict_stop_and_fix=True) as mon_lc:
            def _lc_final_batch_gen(*a: Any, _mon: Any = mon_lc, _calls: Any = lc_calls, **kw: Any) -> dict[str, Any]:
                _calls["n"] += 1
                out = gen_fn(*a, **kw)
                if _calls["n"] == 4:
                    _mon.stop_and_fix_triggered = True
                    _mon.stop_and_fix_alerts.append("final_lc_batch_low_util")
                return out

            lc_abort_be = DecodeBackendV80(
                name="lc_abort_be", is_live_bridge_decode=False, config_cls=CompetencyBridgeConfigV80,
                transpile_fn=transpile_synthetic_fallback_v80, generate_fn=_lc_final_batch_gen,
                score_choices_fn=score_choices_fallback_v80,
            )
            with pytest.raises(RuntimeError):
                run_paired_competency_suite_v80(
                    lm, tok, CompetencyDatasetsV80(multidoc_qa_sources=default_multidoc_qa_sources_v80()[:1]),
                    config=CompetencySuiteConfigV80(
                        pillars=("long_context",), arms=("A7",), context_lengths=(896,),
                        long_context_batch_size=1, long_context_n_per_task=1, max_new_tokens_long_context=4,
                        profile_decode_tokens=4, n_bootstrap=100, output_path=lc_out,
                    ),
                    backend=lc_abort_be, gpu_monitor=mon_lc,
                )
        assert lc_calls["n"] == 4 and prof_entered["called"] is False
        raw_final, raw_partial = lc_out.read_text(encoding="utf-8"), lc_partial.read_text(encoding="utf-8")
        assert raw_final == raw_partial
        parsed_ab = loads_strict_rfc8259(raw_final)
        assert parsed_ab["status"] == "aborted_stop_and_fix"
        assert parsed_ab["free_generation_evidence"] is None
        assert parsed_ab["free_generation_evidence_by_arm"] == {}
        assert parsed_ab["gpu_monitor"]["stop_and_fix_triggered"] is True
    monkeypatch.setattr("chord_v80.competency_eval.long_context_eval.profile_context_efficiency_v80", orig_prof)

    # Also cover `record_step` triggering stop-and-fix directly -> persists aborted_stop_and_fix cleanly
    rec_out = tmp_path / "rec_step_abort.json"
    with GPUMonitorThreadV80(interval_s=0.5, strict_stop_and_fix=True) as mon_rec:
        monkeypatch.setattr(
            mon_rec,
            "record_step",
            lambda *_a, **_kw: (
                setattr(mon_rec, "stop_and_fix_triggered", True),
                mon_rec.stop_and_fix_alerts.append("record_step_low_util"),
                (_ for _ in ()).throw(RuntimeError("record_step_abort")),
            ),
        )
        with pytest.raises(RuntimeError):
            run_paired_competency_suite_v80(
                lm, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
                config=CompetencySuiteConfigV80(
                    pillars=("gsm8k",), arms=("A7",), n_bootstrap=100, output_path=rec_out
                ),
                backend=backend, gpu_monitor=mon_rec,
            )
    rec_ab = loads_strict_rfc8259(rec_out.read_text(encoding="utf-8"))
    assert rec_ab["status"] == "aborted_stop_and_fix" and rec_ab["free_generation_evidence"] is None

    # Also test post-exit monitor alert inside run_live_hf_competency_v80
    live_abort_out = tmp_path / "live_abort.json"
    live_be = DecodeBackendV80(
        name="live_r3",
        is_live_bridge_decode=True,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=transpile_synthetic_fallback_v80,
        generate_fn=gen_fn,
        score_choices_fn=score_choices_fallback_v80,
    )
    monkeypatch.setattr(
        "chord_v80.competency_eval.live_runner.load_hf_model_and_tokenizer_v80",
        lambda *a, **kw: (lm, tok, PINNED_MODEL_SHA),
    )

    def _trigger_on_suite(*_a: Any, **kw: Any) -> dict[str, Any]:
        kw["gpu_monitor"].stop_and_fix_triggered = True
        kw["gpu_monitor"].stop_and_fix_alerts.append("exit_low_util")
        return {"status": "completed", "arms": ["A7"]}

    monkeypatch.setattr("chord_v80.competency_eval.live_runner.run_paired_competency_suite_v80", _trigger_on_suite)
    with pytest.raises(RuntimeError):
        run_live_hf_competency_v80(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            model_revision=PINNED_MODEL_SHA,
            device="cuda",
            dtype_str="float32",
            config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), output_path=live_abort_out),
            dataset_revisions={"openai/gsm8k": PINNED_DS_SHA},
            gsm8k_n=1,
            load_dataset_fn=lambda *a, **kw: [{"question": "1+1?", "answer": "#### 2"}],
            backend=live_be,
        )
    assert loads_strict_rfc8259(live_abort_out.read_text(encoding="utf-8"))["status"] == "aborted_stop_and_fix"

    # 2. P0.3: Calibration layer/H_kv/total_count validation + installed wrapper arm/config verification
    fake_2l = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2))
    fake_gqa_only = types.SimpleNamespace(
        model=types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=types.SimpleNamespace(num_key_value_heads=2))])
    )
    good_cal = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0),
        eta=2.0,
        c_table={0: torch.zeros((2, 3), dtype=torch.float64), 1: torch.zeros((2, 3), dtype=torch.float64)},
        total_count=10.0,
    )
    moved_cal = prepare_calibration_table_for_model_v80(good_cal, fake_2l, "cpu")
    assert set(moved_cal.c_table) == {0, 1}
    assert 0 in prepare_calibration_table_for_model_v80(good_cal, fake_gqa_only, "cpu").c_table
    for bad_cal in (
        "not_a_table",
        BucketCalibrationTableV80(bucket_edges=(0.5,), eta=2.0, c_table={0: torch.zeros((2, 2))}, total_count=0.0),
        BucketCalibrationTableV80(bucket_edges=(), eta=2.0, c_table={0: torch.zeros((2, 1))}, total_count=1.0),
        BucketCalibrationTableV80(bucket_edges=(0.5,), eta=2.0, c_table={999: torch.zeros((2, 2))}, total_count=10.0),
        BucketCalibrationTableV80(
            bucket_edges=(0.5,), eta=2.0, c_table={0: torch.zeros((2, 9)), 1: torch.zeros((2, 2))}, total_count=10.0
        ),
        BucketCalibrationTableV80(
            bucket_edges=(0.5,), eta=2.0, c_table={0: torch.zeros((4, 2)), 1: torch.zeros((2, 2))}, total_count=10.0
        ),
        BucketCalibrationTableV80(
            bucket_edges=(0.5,),
            eta=2.0,
            c_table={0: torch.tensor([[float("nan"), 0.0], [0.0, 0.0]]), 1: torch.zeros((2, 2))},
            total_count=10.0,
        ),
    ):
        with pytest.raises(ValueError):
            prepare_calibration_table_for_model_v80(bad_cal, fake_2l, "cpu")  # type: ignore[arg-type]

    # Wrong-arm wrapper (requested A8, installed A7) & config mismatch MUST raise RuntimeError
    exp_cfg = CompetencyBridgeConfigV80(arm="A8", max_seq_len=128, calib_table=good_cal)
    with pytest.raises(RuntimeError):
        verify_transpiled_wrapper_config_v80(lm, "A8", exp_cfg, device="cpu")
    lm._chord_bridge_wrapper = types.SimpleNamespace(config=None)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        verify_transpiled_wrapper_config_v80(lm, "A8", exp_cfg, device="cpu")
    lm._chord_bridge_wrapper = types.SimpleNamespace(config=exp_cfg.with_arm("A7"))  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        verify_transpiled_wrapper_config_v80(lm, "A8", exp_cfg, device="cpu")
    lm._chord_bridge_wrapper = types.SimpleNamespace(  # type: ignore[attr-defined]
        config=CompetencyBridgeConfigV80(arm="A8", max_seq_len=999, calib_table=good_cal)
    )
    with pytest.raises(RuntimeError):
        verify_transpiled_wrapper_config_v80(lm, "A8", exp_cfg, device="cpu")
    lm._chord_bridge_wrapper = types.SimpleNamespace(  # type: ignore[attr-defined]
        config=CompetencyBridgeConfigV80(arm="A8", max_seq_len=128, calib_table=None)
    )
    with pytest.raises(RuntimeError):
        verify_transpiled_wrapper_config_v80(lm, "A8", exp_cfg, device="cpu", require_calibrated_a8=True)
    lm._chord_bridge_wrapper = types.SimpleNamespace(config=exp_cfg)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        verify_transpiled_wrapper_config_v80(lm, "A8", exp_cfg, device="meta", require_calibrated_a8=True)
    # Round 4 P0.3: +0.25 vs -0.25 table substitution MUST fail closed!
    neg_cal = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0),
        eta=2.0,
        c_table={0: torch.full((2, 3), -0.25, dtype=torch.float64), 1: torch.full((2, 3), -0.25, dtype=torch.float64)},
        total_count=10.0,
    )
    pos_cal = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0),
        eta=2.0,
        c_table={0: torch.full((2, 3), 0.25, dtype=torch.float64), 1: torch.full((2, 3), 0.25, dtype=torch.float64)},
        total_count=10.0,
    )
    assert compute_calibration_table_sha256_v80(pos_cal) != compute_calibration_table_sha256_v80(neg_cal)
    lm._chord_bridge_wrapper = types.SimpleNamespace(  # type: ignore[attr-defined]
        config=CompetencyBridgeConfigV80(arm="A8", max_seq_len=128, calib_table=neg_cal)
    )
    with pytest.raises(RuntimeError):
        verify_transpiled_wrapper_config_v80(
            lm, "A8", CompetencyBridgeConfigV80(arm="A8", max_seq_len=128, calib_table=pos_cal), device="cpu"
        )
    # Also verify FakeTensor substitution guard (zero host copy / zero scalar traps!)
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(allow_non_fake_inputs=False):
        ft_a = BucketCalibrationTableV80(
            bucket_edges=(0.25, 1.0), eta=2.0, c_table={0: torch.zeros((2, 3), dtype=torch.float64)}, total_count=10.0
        )
        ft_b = BucketCalibrationTableV80(
            bucket_edges=(0.25, 1.0), eta=2.0, c_table={0: torch.zeros((2, 3), dtype=torch.float64)}, total_count=10.0
        )
        lm._chord_bridge_wrapper = types.SimpleNamespace(  # type: ignore[attr-defined]
            config=CompetencyBridgeConfigV80(arm="A8", max_seq_len=128, calib_table=ft_a)
        )
        verify_transpiled_wrapper_config_v80(
            lm, "A8", CompetencyBridgeConfigV80(arm="A8", max_seq_len=128, calib_table=ft_a), device="cpu"
        )
        with pytest.raises(RuntimeError):
            verify_transpiled_wrapper_config_v80(
                lm, "A8", CompetencyBridgeConfigV80(arm="A8", max_seq_len=128, calib_table=ft_b), device="cpu"
            )
    delattr(lm, "_chord_bridge_wrapper")

    # Round 5 P0.3: In-place `config.calib_table.c_table.update(...)` mutation MUST fail closed!
    def _mutating_transpile(m: nn.Module, *, config: Any) -> Any:
        config.calib_table.c_table.update(neg_cal.c_table)
        return transpile_synthetic_fallback_v80(m, config=config)

    mut_be = DecodeBackendV80(
        name="mut_cal_be", is_live_bridge_decode=False, config_cls=CompetencyBridgeConfigV80,
        transpile_fn=_mutating_transpile, generate_fn=gen_fn, score_choices_fn=score_choices_fallback_v80,
    )
    pos_cal_copy = BucketCalibrationTableV80(
        bucket_edges=pos_cal.bucket_edges,
        eta=pos_cal.eta,
        c_table={k: v.clone() for k, v in pos_cal.c_table.items()},
        total_count=pos_cal.total_count,
    )
    with pytest.raises(RuntimeError):
        run_paired_competency_suite_v80(
            lm, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
            config=CompetencySuiteConfigV80(
                pillars=("gsm8k",), arms=("A8",),
                bridge_config=CompetencyBridgeConfigV80(arm="A8", calib_table=pos_cal_copy),
                require_calibrated_a8=True, n_bootstrap=100,
            ),
            backend=mut_be,
        )

    # Round 4 P0.3: Stale SHA, SHA without table, and auto-derived canonical SHA binding in runner
    with pytest.raises(ValueError):
        run_paired_competency_suite_v80(
            lm, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
            config=CompetencySuiteConfigV80(
                pillars=("gsm8k",), arms=("A8",), calib_table_sha256="a" * 64, n_bootstrap=100
            ),
            backend=backend,
        )
    with pytest.raises(ValueError):
        run_paired_competency_suite_v80(
            lm, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
            config=CompetencySuiteConfigV80(
                pillars=("gsm8k",), arms=("A8",),
                bridge_config=CompetencyBridgeConfigV80(arm="A8", calib_table=pos_cal),
                calib_table_sha256="a" * 64, n_bootstrap=100,
            ),
            backend=backend,
        )
    auto_a8 = run_paired_competency_suite_v80(
        lm, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
        config=CompetencySuiteConfigV80(
            pillars=("gsm8k",), arms=("A8",),
            bridge_config=CompetencyBridgeConfigV80(arm="A8", calib_table=pos_cal),
            calib_table_sha256=None, n_bootstrap=100,
        ),
        backend=backend,
    )
    pos_sha = compute_calibration_table_sha256_v80(pos_cal)
    assert auto_a8["free_generation_evidence"]["calib_table_sha256"] == pos_sha
    assert auto_a8["bridge_config"]["calib_table_sha256"] == pos_sha
    assert validate_gate11_binding_v80(auto_a8["free_generation_evidence"], auto_a8["bridge_config"], require_a8=True)
    assert not validate_gate11_binding_v80(
        {**auto_a8["free_generation_evidence"], "calib_table_sha256": "b" * 64},
        auto_a8["bridge_config"],
        require_a8=True,
    )

    # Duplicate MMLU/ARC IDs, duplicate context_lengths, empty context_lengths, and free-gen-only seq_len binding
    with pytest.raises(ValueError):
        evaluate_multiple_choice_v80(
            lm, tok, [mmlu[0], mmlu[0]], benchmark_name="mmlu", score_choices_fn=score_choices_fallback_v80
        )
    with pytest.raises(ValueError):
        evaluate_multiple_choice_v80(
            lm, tok, [arc[0], arc[0]], benchmark_name="arc_challenge", score_choices_fn=score_choices_fallback_v80
        )
    for bad_lc_cfg in (
        CompetencySuiteConfigV80(pillars=("long_context",), context_lengths=(2048, 2048)),
        CompetencySuiteConfigV80(pillars=("long_context",), context_lengths=()),
    ):
        with pytest.raises(ValueError):
            run_paired_competency_suite_v80(lm, tok, CompetencyDatasetsV80(), config=bad_lc_cfg, backend=backend)

    huge_mmlu = format_mmlu_item_v80("BigMMLU/0", "word " * 400, ("a", "b", "c", "d"), 0)
    mixed_res = run_paired_competency_suite_v80(
        lm,
        tok,
        CompetencyDatasetsV80(gsm8k=gsm[:1], mmlu=[huge_mmlu]),
        config=CompetencySuiteConfigV80(
            pillars=("gsm8k", "mmlu"), arms=("A7",), max_new_tokens_math=8, n_bootstrap=100
        ),
        backend=backend,
    )
    expected_gsm_cap = len(tok.encode(format_gsm8k_prompt_v80(gsm[0].question))) + 8 + 32
    assert mixed_res["free_generation_evidence"]["seq_len"] == expected_gsm_cap
    assert mixed_res["free_generation_evidence"]["seq_len"] < len(tok.encode(huge_mmlu.prompt))

    # 3. P1.1: model._commit_hash mismatch, 39-char commit hash, conflicting hashes, torch_dtype fallback & content hash
    class _Tok1:
        @staticmethod
        def from_pretrained(_mid: str, **_kw: Any) -> Any:
            return SyntheticByteTokenizerV80()

    class _BadModelAttr:
        @staticmethod
        def from_pretrained(_mid: str, **_kw: Any) -> Any:
            m = MiniPureLinearLmV80(vocab_size=260, d_model=8)
            m._commit_hash = "f" * 40  # type: ignore[attr-defined]
            return m

    class _ShortCommitModel:
        @staticmethod
        def from_pretrained(_mid: str, **_kw: Any) -> Any:
            m = MiniPureLinearLmV80(vocab_size=260, d_model=8)
            m.config = types.SimpleNamespace(_commit_hash="a" * 39)
            return m

    class _LegacyTorchDtypeModel:
        @staticmethod
        def from_pretrained(_mid: str, *, torch_dtype: Any, revision: str | None = None) -> Any:
            del torch_dtype, revision
            m = MiniPureLinearLmV80(vocab_size=260, d_model=8)
            m.config = types.SimpleNamespace(_commit_hash=PINNED_MODEL_SHA)
            return m

    for bad_cls in (_BadModelAttr, _ShortCommitModel):
        with pytest.raises(RuntimeError):
            load_hf_model_and_tokenizer_v80(
                "Qwen/Qwen2.5-7B-Instruct",
                model_revision=PINNED_MODEL_SHA,
                device="cpu",
                dtype_str="float32",
                auto_model_cls=bad_cls,
                auto_tokenizer_cls=_Tok1,
            )
    m_leg, _, rev_leg = load_hf_model_and_tokenizer_v80(
        "Qwen/Qwen2.5-7B-Instruct",
        model_revision=PINNED_MODEL_SHA,
        device="cpu",
        dtype_str="float32",
        auto_model_cls=_LegacyTorchDtypeModel,
        auto_tokenizer_cls=_Tok1,
    )
    assert isinstance(m_leg, MiniPureLinearLmV80) and rev_leg == PINNED_MODEL_SHA
    gsm_alt = [type(gsm[0])(gsm[0].problem_id, "gsm8k", "Changed question text?", gsm[0].gold_answer)]
    r_a = run_paired_competency_suite_v80(
        lm, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
        config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), max_new_tokens_math=4, n_bootstrap=100),
        backend=backend,
    )
    r_b = run_paired_competency_suite_v80(
        lm, tok, CompetencyDatasetsV80(gsm8k=gsm_alt),
        config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), max_new_tokens_math=4, n_bootstrap=100),
        backend=backend,
    )
    assert r_a["provenance"]["dataset_splits"]["gsm8k"] != r_b["provenance"]["dataset_splits"]["gsm8k"]

    # 4. P1.3 & P1.4: Short-context max_position_embeddings, supplied QA distractor filtering, zero-timing rejection
    lm.config = types.SimpleNamespace(max_position_embeddings=64)  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        run_paired_competency_suite_v80(
            lm, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
            config=CompetencySuiteConfigV80(pillars=("gsm8k",), arms=("A7",), max_new_tokens_math=64, n_bootstrap=100),
            backend=backend,
        )
    lm.config = types.SimpleNamespace(max_position_embeddings=1024)  # type: ignore[attr-defined]
    gsm_cap = _compute_pillar_seq_cap_v80(
        "gsm8k", tok, CompetencyDatasetsV80(gsm8k=gsm[:1]), CompetencySuiteConfigV80(max_new_tokens_math=8), model=lm
    )
    assert gsm_cap <= 1024
    delattr(lm, "config")

    leak_src = MultiDocQaSourceV80(
        qa_id="leak_0",
        question="Where is the station?",
        gold_answers=("Norway",),
        supporting_docs=("Document A: The station stands in Norway.",),
        distractor_docs=("Document B: Another irrelevant note mentioning Norway.",),
    )
    pool = build_distractor_pool_v80(tok, seed=11, excluded_substrings=("Norway",))
    qa_items = build_multidoc_qa_items_v80(tok, pool, [leak_src], context_len=256, n_items=1, seed=11)
    assert qa_items[0].prompt.lower().count("norway") == 1

    zero_eff_gen = lambda *_a, **_kw: {  # noqa: E731
        "is_transpiled_chord": True,
        "prefill_ms": 0.0,
        "decode_ms": 0.0,
        "decode_tok_per_s": 0.0,
        "peak_vram_gib": 0.0,
        "state_vram_gib": 0.0,
    }
    with pytest.raises(ValueError):
        profile_context_efficiency_v80(
            lm, context_len=32, decode_tokens=2, generate_fn=zero_eff_gen, device="cpu", warmup_runs=0, timed_runs=1
        )
    zero_state_gen = lambda *_a, **_kw: {  # noqa: E731
        "is_transpiled_chord": True,
        "prefill_ms": 1.0,
        "decode_ms": 1.0,
        "decode_tok_per_s": 100.0,
        "peak_vram_gib": 0.1,
        "state_vram_gib": 0.0,
    }
    with pytest.raises(ValueError):
        profile_context_efficiency_v80(
            lm, context_len=32, decode_tokens=2, generate_fn=zero_state_gen, device="cpu", warmup_runs=0, timed_runs=1
        )
    assert extract_finite_timing_ms_v80({"prefill_ms": 1.25}, "prefill_ms") == pytest.approx(1.25)
    with pytest.raises(KeyError):
        extract_finite_timing_ms_v80({}, "prefill_ms")
    for bad_t in (True, "bad", -1.0, float("nan")):
        with pytest.raises(ValueError):
            extract_finite_timing_ms_v80({"prefill_ms": bad_t}, "prefill_ms")

    # 5. P1.7: All newly reproduced math witnesses + adversarial polynomial soundness
    assert math500_answers_equal_v80("(1)+(2)", "3") is True
    assert math500_answers_equal_v80("(1)+(2)", "(1)+(2)") is True
    assert math500_answers_equal_v80("(2)*(3)", "6") is True
    assert math500_answers_equal_v80("1e-3", "0.001") is True
    assert math500_answers_equal_v80("1e-3", "e-3") is False
    assert math500_answers_equal_v80("2e", "2*e") is True
    assert math500_answers_equal_v80("1/(1-1)", "1/(1-1)") is False
    assert math500_answers_equal_v80("sqrt(-1)", "sqrt(-1)") is False
    assert extract_gsm8k_answer_v80("#### 1e3") == "1e3"
    assert gsm8k_answers_equal_v80("1e3", "1000") is True
    huge_denom = "1 1/" + ("9" * 5000)
    assert try_parse_exact_rational_v80(huge_denom) is None
    assert math500_answers_equal_v80(huge_denom, "1") is False
    adv_poly = "x + (x - 1.37)*(x + 2.19)*(x - 3.71)*(x - 0.43)*(x - 5.13)"
    assert math500_answers_equal_v80(adv_poly, "x") is False
    assert math500_answers_equal_v80("(x + 1)^2", "x^2 + 2x + 1") is True
    assert math500_answers_equal_v80("-(+x - 1) / 2", "(1 - x) / 2") is True
    assert math500_answers_equal_v80("x^0 + x", "1 + x") is True
    assert math500_answers_equal_v80("(x + 1)^13", "(x + 1)*(x + 1)^12") is True
    assert math500_answers_equal_v80("sin(x) + sin(x)", "2*sin(x)") is True
    assert try_parse_exact_rational_v80("1e200") is None
    assert try_parse_exact_rational_v80("1" + "0" * 1005) is None

    # 6. P1.6: All newly reproduced IFEval witnesses
    vi = verify_ifeval_instruction_v80
    assert vi("keywords:existence", "cat", {"keywords": ["c.t"]}) == (True, True)
    assert vi("keywords:existence", "[foo", {"keywords": ["[foo"]}) == (True, True)
    assert vi("keywords:forbidden_words", "cat", {"forbidden_words": ["c.t"]}) == (False, True)
    sec_kw = {"section_spliter": "Section", "num_sections": 1}
    assert vi("detectable_format:multiple_sections", "Section1 body", sec_kw) == (True, True)
    assert vi("detectable_format:multiple_sections", "Section  1 body", sec_kw) == (False, True)
    assert vi("detectable_content:number_placeholders", "Empty [] here", {"num_placeholders": 1}) == (True, True)
    assert vi("detectable_content:postscript", "bodyP.S. Hi", {"postscript_marker": "P.S."}) == (True, True)
    assert vi("startend:end_checker", '"done "', {"end_phrase": "done"}) == (False, True)
    assert vi("detectable_format:json_format", "```true```", {}) == (True, True)
    assert vi("change_case:english_capital", "BONJOUR LE MONDE", {}) == (False, True)
    assert vi("change_case:english_lowercase", "hola mundo", {}) == (False, True)
    ru_txt = "Привет, мир! Это ответ на русском языке."
    uk_txt = "Привіт, світ! Це відповідь українською мовою."
    assert vi("language:response_language", ru_txt, {"language": "uk"}) == (False, True)
    assert vi("language:response_language", ru_txt, {"language": "ru"}) == (True, True)
    assert vi("language:response_language", uk_txt, {"language": "uk"}) == (True, True)
    assert vi("language:response_language", uk_txt, {"language": "ru"}) == (False, True)

    # 7. P2.2 (BPE boundary), P2.3 (HumanEval patterns), P2.4 (RULER Unicode minus, decimal & multi-number)
    class _MergeBpeTok:
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if text == "P":
                return [1]
            if text == " C":
                return [2]
            if text == "P C":
                return [4]
            return [3]

    bpe_item = format_arc_item_v80("bpe/0", "Q", ("A", "B"), ("C", "D"), "A")
    bpe_item = type(bpe_item)("bpe/0", "arc_challenge", "P", (" C", " D"), 0)
    with pytest.raises(ValueError):
        evaluate_multiple_choice_v80(
            lm, _MergeBpeTok(), [bpe_item], benchmark_name="arc", score_choices_fn=score_choices_fallback_v80
        )

    he_prob = make_smoke_humaneval_problems_v80()[0]
    for cand_text in (
        "    return [_inc(x) for x in nums]\n\ndef _inc(v):\n    return v + 1\n",
        "def add_one_all(nums):\n    return [_inc(x) for x in nums]\n\ndef _inc(v):\n    return v + 1\n",
        "DELTA = 1\ndef add_one_all(nums):\n    return [x + DELTA for x in nums]\n",
        "def add_one_all(nums): return [x + 1 for x in nums]\nHere is how the function works.\n",
    ):
        extracted = extract_humaneval_completion_v80(he_prob.prompt, cand_text, he_prob.entry_point)
        assert verify_humaneval_candidate_v80(extracted, he_prob)["passed"] is True

    lc_item = build_long_context_suite_for_length_v80(tok, context_len=896, n_per_task=1, seed=9)["niah_multikey"][0]
    exp_num = lc_item.expected_answer
    assert score_long_context_prediction_v80(lc_item, exp_num)["exact_match"] is True
    assert score_long_context_prediction_v80(lc_item, f"−{exp_num}")["exact_match"] is False
    assert score_long_context_prediction_v80(lc_item, f"{exp_num}.5")["exact_match"] is False
    assert score_long_context_prediction_v80(lc_item, f"{exp_num} or 000000")["exact_match"] is False
    freq_item = build_long_context_suite_for_length_v80(tok, context_len=896, n_per_task=1, seed=9)[
        "freq_aggregation"
    ][0]
    assert (
        score_long_context_prediction_v80(freq_item, f"{freq_item.expected_answer} or TAG_UNKNOWN")["exact_match"]
        is False
    )


def test_genuine_transformers_qwen2_p02_integration_under_werror_v80(tmp_path: Path) -> None:
    """P0.2: End-to-end genuine ``transformers.Qwen2ForCausalLM`` Dense vs A7 vs calibrated A8 under ``-Werror``."""
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers not installed (Gate 5 zero-transformers env)")
    backend = resolve_decode_backend_v80(require_live=False)
    if not backend.is_live_bridge_decode:
        pytest.skip("chord_v80.dense_bridge_decode not installed")

    from transformers import Qwen2Config, Qwen2ForCausalLM  # type: ignore[import-not-found]

    from chord_v80.dense_bridge.arms import BucketCalibrationTableV80

    torch.manual_seed(20260901)
    qcfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )
    q_model = Qwen2ForCausalLM(qcfg).to(dtype=torch.float32).eval()

    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 1
        all_special_ids = [0, 1]

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            words = str(text).split()
            return [2 + (sum(ord(c) for c in w) % 58) for w in words] or [2]

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return " ".join(str(int(x)) for x in ids)

    tok = _MiniTok()
    cal_tbl = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0, 4.0),
        eta=2.0,
        c_table={0: torch.full((2, 4), 0.25, dtype=torch.float64), 1: torch.full((2, 4), -0.25, dtype=torch.float64)},
        total_count=64.0,
    )
    gsm, _ = make_smoke_math_problems_v80()
    mmlu, arc = make_smoke_mc_items_v80()
    ds = CompetencyDatasetsV80(
        gsm8k=gsm[:1],
        mmlu=mmlu[:2],
        arc_challenge=arc[:2],
        multidoc_qa_sources=default_multidoc_qa_sources_v80()[:1],
    )
    cfg = CompetencySuiteConfigV80(
        pillars=("gsm8k", "mmlu", "arc_challenge", "long_context"),
        arms=("A7", "A8"),
        context_lengths=(256,),
        batch_size=2,
        long_context_batch_size=1,
        max_new_tokens_math=3,
        max_new_tokens_long_context=2,
        profile_decode_tokens=2,
        long_context_n_per_task=1,
        vocab_chunk_size=32,
        n_bootstrap=100,
        bridge_config=CompetencyBridgeConfigV80(
            arm="A8",
            max_seq_len=256,
            sink_len=4,
            local_window=16,
            page_size=8,
            min_cross_level=2,
            middle_b_open=4,
            anchor_b_open=8,
            calib_table=cal_tbl,
            use_cuda_graph=False,
        ),
        calib_table_sha256=compute_calibration_table_sha256_v80(cal_tbl),
        require_calibrated_a8=True,
        output_path=tmp_path / "qwen2_real_int.json",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = run_paired_competency_suite_v80(q_model, tok, ds, config=cfg, backend=backend, device="cpu")
    assert res["status"] == "completed"
    lc_eff = res["long_context"]["by_length"]["256"]["arms"]["A8"]["efficiency_vs_dense"]
    assert lc_eff["dense"]["is_transpiled_chord"] is False and lc_eff["dense"]["state_vram_gib"] > 0.0
    assert lc_eff["chord"]["is_transpiled_chord"] is True and lc_eff["chord"]["state_vram_gib"] > 0.0
    assert res["free_generation_evidence"]["a8_calibrated"] is True
    assert validate_gate11_binding_v80(res["free_generation_evidence"], res["bridge_config"], require_a8=True)
    # Round 4 P0.3: Genuine Qwen2 transpiler substituting -0.25 table when +0.25 requested MUST fail closed!
    sub_cal = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0, 4.0),
        eta=2.0,
        c_table={0: torch.full((2, 4), -0.25, dtype=torch.float64), 1: torch.full((2, 4), 0.25, dtype=torch.float64)},
        total_count=64.0,
    )
    sub_be = DecodeBackendV80(
        name="sub_cal_be",
        is_live_bridge_decode=True,
        config_cls=backend.config_cls,
        transpile_fn=lambda m, config: backend.transpile_fn(
            m,
            config=cfg.bridge_config.with_arm("A8", max_seq_len=config.max_seq_len)
            .to_decode_config(backend.config_cls)
            .__class__(**{**config.__dict__, "calib_table": sub_cal}),
        ),
        generate_fn=backend.generate_fn,
        score_choices_fn=backend.score_choices_fn,
    )
    with pytest.raises(RuntimeError):
        run_paired_competency_suite_v80(
            q_model, tok, CompetencyDatasetsV80(gsm8k=gsm[:1]),
            config=CompetencySuiteConfigV80(
                pillars=("gsm8k",), arms=("A8",), max_new_tokens_math=2, n_bootstrap=100,
                bridge_config=cfg.bridge_config, require_calibrated_a8=True,
            ),
            backend=sub_be, device="cpu",
        )
    # Verify calibrated A8 actually differs from A7 and exception inside transpile restores cleanly
    p_test = torch.randint(2, 50, (1, 48), dtype=torch.int64)
    a7_cfg = cfg.bridge_config.with_arm("A7").to_decode_config(backend.config_cls)
    a8_cfg = cfg.bridge_config.with_arm("A8").to_decode_config(backend.config_cls)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with backend.transpile_fn(q_model, config=a7_cfg):
            sc_a7 = backend.score_choices_fn(q_model, p_test, [[[4], [5], [6], [7]]], vocab_chunk_size=32)
        with backend.transpile_fn(q_model, config=a8_cfg):
            sc_a8 = backend.score_choices_fn(q_model, p_test, [[[4], [5], [6], [7]]], vocab_chunk_size=32)
        with pytest.raises(RuntimeError):
            with backend.transpile_fn(q_model, config=a7_cfg):
                raise RuntimeError("injected error for restore test")
    assert not torch.allclose(sc_a7, sc_a8, atol=1e-7)
    assert getattr(q_model, "_chord_bridge_wrapper", None) is None

    # Round 3 P0.3A: Unusable `{"999": ..., "total_count": 0}` calibration MUST fail closed on genuine Qwen2!
    bad_cal_p = tmp_path / "bad_999.json"
    bad_cal_p.write_text(
        json.dumps(
            {"fitted": True, "total_count": 0, "bucket_edges": [0.25, 1.0, 4.0], "c_table": {"999": [[0.25] * 4] * 2}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_bucket_calibration_table_v80(bad_cal_p)
    bad_layer_cal = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0, 4.0),
        eta=2.0,
        c_table={999: torch.full((2, 4), 0.25, dtype=torch.float64)},
        total_count=8.0,
    )
    with pytest.raises(ValueError):
        prepare_calibration_table_for_model_v80(bad_layer_cal, q_model, "cpu")

    # Round 3 P2.2: Genuine Qwen2 FP64 greedy argmax preserves [1.0, 1.0000000001] -> token 1!
    q64 = Qwen2ForCausalLM(qcfg).to(dtype=torch.float64).eval()
    with torch.no_grad():
        q64.lm_head.weight.zero_()
        h_probe = q64.model(input_ids=torch.tensor([[2, 3]], dtype=torch.int64)).last_hidden_state[:, -1, :]
        h_norm2 = float((h_probe * h_probe).sum().item())
        q64.lm_head.weight[0] = h_probe[0] / h_norm2
        q64.lm_head.weight[1] = (1.0 + 1.0e-10) * h_probe[0] / h_norm2
    gen64 = backend.generate_fn(
        q64, torch.tensor([[2, 3]], dtype=torch.int64), max_new_tokens=1, vocab_chunk_size=16
    )
    assert int(gen64["generated_ids"][0, 0].item()) == 1
