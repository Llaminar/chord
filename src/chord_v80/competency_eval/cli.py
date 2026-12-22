# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI, 4-dtype FakeCUDA ``--self-test``, synthetic 5-pillar ``--smoke``, and ``--live-hf``."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from chord_v80.competency_eval.backend import (
    CompetencyBridgeConfigV80,
    DecodeBackendV80,
    MiniPureLinearLmV80,
    SyntheticByteTokenizerV80,
    generate_batched_fallback_v80,
    load_bucket_calibration_table_v80,
    prepare_calibration_table_for_model_v80,
    run_strict_fakecuda_audit_v80,
    score_choices_fallback_v80,
    transpile_synthetic_fallback_v80,
)
from chord_v80.competency_eval.humaneval_eval import (
    make_smoke_humaneval_problems_v80,
    verify_humaneval_candidate_v80,
)
from chord_v80.competency_eval.ifeval_eval import (
    IFEVAL_VERIFIER_REGISTRY_V80,
    make_smoke_ifeval_prompts_v80,
    verify_ifeval_instruction_v80,
)
from chord_v80.competency_eval.live_runner import run_live_hf_competency_v80
from chord_v80.competency_eval.long_context_eval import (
    DEFAULT_CONTEXT_LENGTHS_V80,
    build_distractor_pool_v80,
    build_niah_multikey_items_v80,
    default_multidoc_qa_sources_v80,
    profile_context_efficiency_v80,
)
from chord_v80.competency_eval.math_eval import (
    extract_gsm8k_answer_v80,
    extract_math500_answer_v80,
    gsm8k_answers_equal_v80,
    make_smoke_math_problems_v80,
    math500_answers_equal_v80,
)
from chord_v80.competency_eval.mc_eval import make_smoke_mc_items_v80, stratify_mmlu_items_v80
from chord_v80.competency_eval.runner import (
    CANONICAL_PILLARS_V80,
    COMPETENCY_EVAL_SCHEMA_V80,
    CompetencyDatasetsV80,
    CompetencySuiteConfigV80,
    run_paired_competency_suite_v80,
)
from chord_v80.competency_eval.stats_and_gates import (
    build_gate11_free_generation_evidence_v80,
    compute_qa_em_f1_v80,
    compute_retention_ratio_v80,
    validate_gate11_binding_v80,
)
from chord_v80.dense_bridge.arms import BucketCalibrationTableV80
from chord_v80.dense_bridge.diagnostics import evaluate_stage4_acceptance_gates_v80
from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.skill_discovery.stats_pure import paired_bootstrap_ci_tensor_pure_v80


def _fakecuda_competency_probe_v80(dev: torch.device, dt: torch.dtype) -> None:
    """Pure-GPU 4-dtype FakeCUDA probe with ``mv_elem_cap`` & ``quad_seq_len`` enforcement (`P1.2`)."""
    model = MiniPureLinearLmV80(vocab_size=64, d_model=16, device=dev, dtype=dt).eval()
    prompt_ids = torch.zeros((2, 32), dtype=torch.int64, device=dev)
    attn_mask = torch.ones((2, 32), dtype=torch.int64, device=dev)
    _ = generate_batched_fallback_v80(
        model,
        prompt_ids,
        attn_mask,
        max_new_tokens=3,
        eos_token_id=1,
        pad_token_id=0,
        vocab_chunk_size=16,
    )
    one_tok_choices = [
        [torch.full((1,), k + 4, dtype=torch.int64, device=dev) for k in range(4)]
        for _ in range(2)
    ]
    _ = score_choices_fallback_v80(
        model, prompt_ids, one_tok_choices, attention_mask=attn_mask, vocab_chunk_size=16
    )
    multi_tok_choices = [
        [torch.full((2 + (k % 2),), k + 8, dtype=torch.int64, device=dev) for k in range(3)]
        for _ in range(2)
    ]
    _ = score_choices_fallback_v80(
        model,
        prompt_ids,
        multi_tok_choices,
        attention_mask=attn_mask,
        vocab_chunk_size=16,
        length_normalize=True,
    )
    _ = profile_context_efficiency_v80(
        model,
        context_len=32,
        decode_tokens=2,
        generate_fn=generate_batched_fallback_v80,
        device=dev,
        vocab_chunk_size=16,
        warmup_runs=0,
        timed_runs=1,
        sample_prompt_ids=torch.arange(16, dtype=torch.int64, device=dev) + 4,
    )
    cal_tbl = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0),
        eta=2.0,
        c_table={0: torch.zeros((2, 3), dtype=torch.float64, device=dev)},
        total_count=16.0,
    )
    _ = prepare_calibration_table_for_model_v80(cal_tbl, model, dev)
    diff = torch.zeros((8,), dtype=torch.float64, device=dev)
    _ = paired_bootstrap_ci_tensor_pure_v80(diff, n_bootstrap=100, chunk_size=50)


def _check_ifeval_registry_v80() -> bool:
    """Verify every one of the 25 official IFEval instruction IDs passes positive & rejects negative cases."""
    cases: list[tuple[str, dict[str, Any], str, str]] = [
        ("keywords:existence", {"keywords": ["chord", "bridge"]}, "The chord bridge works.", "Only bridge here."),
        ("keywords:frequency", {"keyword": "star", "frequency": 2, "relation": "at least"}, "star and star", "star"),
        ("keywords:forbidden_words", {"forbidden_words": ["banana"]}, "fresh apple", "fresh banana"),
        ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "at least"}, "jazz", "cat"),
        (
            "language:response_language",
            {"language": "en"},
            "The quick brown fox is in the forest.",
            "Le renard est dans la foret.",
        ),
        ("length_constraints:number_words", {"num_words": 4, "relation": "at least"}, "one two three four", "one two"),
        (
            "length_constraints:number_sentences",
            {"num_sentences": 2, "relation": "at least"},
            "First one. Second one!",
            "Only one.",
        ),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "Para one *** Para two", "Only one para"),
        (
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"},
            "First para.\n\nSecond para.",
            "First para.\n\nWrong para.",
        ),
        (
            "detectable_content:number_placeholders",
            {"num_placeholders": 2},
            "Hello [ name ] at [place].",
            "Hello [name].",
        ),
        (
            "detectable_content:postscript",
            {"postscript_marker": "P.S."},
            "Main text.\nP.S. Note here.",
            "Main text only.",
        ),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* first\n-second", "* only one"),
        ("detectable_format:constrained_response", {}, "My answer is yes.", "my answer is yes."),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and **two**", "*   * **  **"),
        (
            "detectable_format:multiple_sections",
            {"section_spliter": "Section", "num_sections": 2},
            "Section 1 A\nSection 2 B",
            "section 1 A\nsection 2 B",
        ),
        ("detectable_format:json_format", {}, '{"ok": true}', '```python\n{"ok": true}\n```'),
        ("detectable_format:title", {}, "<<Chord Report>>\nBody", "<<   >>"),
        ("combination:two_responses", {}, "First view ****** Second view", "Same ****** Same"),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Say hello"}, "Say hello world", "Goodbye world"),
        ("startend:end_checker", {"end_phrase": "All done."}, "Work finished. All done.", "Work finished."),
        ("startend:quotation", {}, '"Quoted reply."', "Unquoted reply."),
        ("change_case:english_capital", {}, "ALL CAPS TEXT!", "Mixed Caps"),
        ("change_case:english_lowercase", {}, "all lower text.", "Has Upper"),
        (
            "change_case:capital_word_frequency",
            {"capital_frequency": 2, "capital_relation": "at least"},
            "THIS IS fine",
            "only ONE",
        ),
        ("punctuation:no_comma", {}, "Clean sentence without pause.", "One, two."),
    ]
    return len(cases) == len(IFEVAL_VERIFIER_REGISTRY_V80) and all(
        (verify_ifeval_instruction_v80(inst_id, good, kw) == (True, True))
        and (verify_ifeval_instruction_v80(inst_id, bad, kw) == (False, True))
        and (verify_ifeval_instruction_v80(inst_id, "", kw) == (False, True))
        for inst_id, kw, good, bad in cases
    )


def run_self_test_v80(device: str = "cpu") -> dict[str, Any]:
    """Run 4-dtype FakeCUDA audit (0 traps / 0 lift_fresh / mv_cap / quad_len) + all verifier checks."""
    del device
    purity = run_strict_fakecuda_audit_v80(
        _fakecuda_competency_probe_v80,
        mv_elem_cap=2 * 32 * 64,
        quad_seq_len=32,
    )

    he_prob = make_smoke_humaneval_problems_v80()[0]
    he_pass = verify_humaneval_candidate_v80(he_prob.prompt + he_prob.canonical_solution, he_prob)
    he_syn = verify_humaneval_candidate_v80("def broken(:\n", he_prob)
    he_ass = verify_humaneval_candidate_v80(he_prob.prompt + "    return []\n", he_prob)
    he_to = verify_humaneval_candidate_v80(he_prob.prompt + "    while True:\n        pass\n", he_prob, timeout_sec=0.2)
    humaneval_ok = (
        he_pass["category"] == "passed"
        and he_syn["category"] == "syntax"
        and he_ass["category"] == "assertion"
        and he_to["category"] == "timeout"
    )

    math_ok = (
        gsm8k_answers_equal_v80(extract_gsm8k_answer_v80("Steps... #### −7"), "-7")
        and gsm8k_answers_equal_v80(extract_gsm8k_answer_v80("Steps... #### 1e3"), "1000")
        and math500_answers_equal_v80(extract_math500_answer_v80(r"Hence \boxed{\frac{\sqrt{2}}{2}}."), r"1/\sqrt{2}")
        and math500_answers_equal_v80(r"2\frac{1}{2}", "2.5")
        and not math500_answers_equal_v80(r"2\frac{1}{2}", "10.5")
        and math500_answers_equal_v80("(1)+(2)", "3")
        and math500_answers_equal_v80("1e-3", "0.001")
        and not math500_answers_equal_v80("1e-3", "e-3")
        and not math500_answers_equal_v80("1/(1-1)", "1/(1-1)")
        and math500_answers_equal_v80("[1/2, 2)", "[0.5, 2)")
        and math500_answers_equal_v80("{1, 2}", "{2, 1}")
        and math500_answers_equal_v80("x + x", "2x")
        and not math500_answers_equal_v80("X", "x")
    )

    mmlu_smoke, _ = make_smoke_mc_items_v80()
    mc_ok = len({it.category for it in stratify_mmlu_items_v80(mmlu_smoke, 4)}) == 4
    ifeval_ok = _check_ifeval_registry_v80()

    tok = SyntheticByteTokenizerV80()
    pool = build_distractor_pool_v80(tok, seed=7)
    niah = build_niah_multikey_items_v80(tok, pool, context_len=512, n_items=5, seed=7)
    qa_sc = compute_qa_em_f1_v80("The Norway", ["Norway"])
    long_ctx_ok = (
        len({it.depth for it in niah}) == 5
        and all(len(it.prompt_token_ids) == 512 and it.expected_answer in it.prompt for it in niah)
        and qa_sc["exact_match"] is True
        and compute_retention_ratio_v80(1.0, 5.0e-324) is None
    )

    cfg_bind = {
        "evaluated_arm": "A8",
        "seq_len": 4096,
        "sink_len": 4,
        "local_window": 64,
        "page_size": 16,
        "middle_b_open": 32,
        "anchor_b_open": 64,
        "min_cross_level": 4,
    }
    fg_ev = build_gate11_free_generation_evidence_v80(
        dense_outcomes=[True, True, False, True],
        chord_outcomes=[True, True, False, True],
        per_benchmark_rates={"gsm8k": {"num_prompts": 4, "dense_rate": 0.75, "bridge_rate": 0.75}},
        calib_table_sha256="a" * 64,
        n_bootstrap=100,
        **cfg_bind,
    )
    diag_summary = {
        "config": cfg_bind,
        "calibration_disjoint_ok": True,
        "calibration": {"fitted": True},
        "arms": {
            "A3": {"mean_terminal_kl": 0.05},
            "A4": {"mean_terminal_kl": 0.05},
            "A8": {"mean_terminal_kl": 0.04, "worst_domain_terminal_kl": 0.08},
        },
        "diagnostics": {"evaluated_arm": "A8", "closed_cells_mean": 4.0},
        "exact_cell_parity_ok": True,
        "free_generation_evidence": fg_ev,
    }
    gates = evaluate_stage4_acceptance_gates_v80(diag_summary)
    g11 = gates["protected_free_generation_no_regression"]
    gate11_ok = (
        validate_gate11_binding_v80(fg_ev, cfg_bind, require_a8=True)
        and (g11["evaluated"] is True)
        and (g11["pass"] is True)
    )

    checks = {
        "fakecuda_4dtype_zero_traps_zero_lift_fresh": bool(purity.passed),
        "humaneval_sandbox": humaneval_ok,
        "math_gsm8k_math500_verifiers": math_ok,
        "mmlu_4category_stratification": mc_ok,
        "ifeval_all_25_verifiers": ifeval_ok,
        "long_context_ruler_and_qa": long_ctx_ok,
        "gate11_diagnostics_binding": gate11_ok,
    }
    return {
        "schema_version": COMPETENCY_EVAL_SCHEMA_V80,
        "synthetic_verification_only": True,
        "self_test_passed": all(checks.values()),
        "checks": checks,
        "fakecuda_op_counts": purity.op_counts,
        "fakecuda_violations": purity.violations,
        "fakecuda_positive_controls": purity.positive_controls,
    }


def run_smoke_v80(device: str = "cpu", output_path: Path | None = None) -> dict[str, Any]:
    """Run miniature end-to-end paired Dense vs. Chord smoke across all 5 pillars + mini ladder."""
    torch.manual_seed(20260901)
    tok = SyntheticByteTokenizerV80()
    model = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=24).to(device=torch.device(device)).eval()
    gsm, m500 = make_smoke_math_problems_v80()
    mmlu, arc = make_smoke_mc_items_v80()
    datasets = CompetencyDatasetsV80(
        humaneval=make_smoke_humaneval_problems_v80(),
        gsm8k=gsm,
        math500=m500,
        mmlu=mmlu,
        arc_challenge=arc,
        ifeval=make_smoke_ifeval_prompts_v80(),
        multidoc_qa_sources=default_multidoc_qa_sources_v80()[:2],
    )
    backend = DecodeBackendV80(
        name="synthetic_smoke_backend",
        is_live_bridge_decode=False,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=transpile_synthetic_fallback_v80,
        generate_fn=generate_batched_fallback_v80,
        score_choices_fn=score_choices_fallback_v80,
    )
    with tempfile.TemporaryDirectory(prefix="chord_comp_smoke_") as td:
        cal_p = Path(td) / "smoke_calib.json"
        cal_p.write_text(
            json.dumps(
                {
                    "bucket_edges": [0.25, 1.0, 4.0],
                    "eta": 2.0,
                    "c_table": {"0": [[0.01, -0.02, 0.03, 0.0]]},
                    "total_count": 32.0,
                }
            ),
            encoding="utf-8",
        )
        cal_tbl, cal_sha = load_bucket_calibration_table_v80(cal_p)
        out_p = output_path if output_path is not None else (Path(td) / "smoke_result.json")
        partial_p = out_p.parent / f"{out_p.stem}.partial.json"
        cfg = CompetencySuiteConfigV80(
            pillars=CANONICAL_PILLARS_V80,
            arms=("A7", "A8"),
            context_lengths=(896, 1024),
            batch_size=2,
            long_context_batch_size=2,
            max_new_tokens_code=8,
            max_new_tokens_math=8,
            max_new_tokens_ifeval=8,
            max_new_tokens_long_context=4,
            profile_decode_tokens=4,
            long_context_n_per_task=1,
            vocab_chunk_size=64,
            n_bootstrap=100,
            bridge_config=CompetencyBridgeConfigV80(arm="A8", max_seq_len=1024, calib_table=cal_tbl),
            calib_table_sha256=cal_sha,
            require_calibrated_a8=True,
            output_path=out_p,
        )
        res = run_paired_competency_suite_v80(
            model,
            tok,
            datasets,
            config=cfg,
            backend=backend,
            device=device,
            model_id="synthetic-smoke-lm",
            model_revision="0" * 40,
            dtype_str="float32",
            synthetic_verification_only=True,
        )
        partial_exists = partial_p.is_file()
        final_exists = out_p.is_file()
    g11 = res.get("free_generation_evidence")
    smoke_ok = (
        res.get("status") == "completed"
        and res.get("synthetic_verification_only") is True
        and len(res.get("benchmarks", {})) == 6
        and res.get("long_context", {}).get("context_lengths") == [896, 1024]
        and isinstance(g11, dict)
        and validate_gate11_binding_v80(g11, res["bridge_config"], require_a8=True)
        and partial_exists
        and final_exists
    )
    return {
        "schema_version": COMPETENCY_EVAL_SCHEMA_V80,
        "synthetic_verification_only": True,
        "smoke_passed": bool(smoke_ok),
        "completed_steps": res["completed_steps"],
        "arms": res["arms"],
        "partial_checkpoint_written": partial_exists,
        "final_output_written": final_exists,
        "free_generation_evidence": g11,
    }


def _parse_dataset_revisions_v80(items: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"--dataset-revisions entry must have format DATASET_ID=40HEX_SHA, got {raw!r}")
        ds_id, sha = raw.split("=", 1)
        out[ds_id.strip()] = sha.strip()
    return out


def build_arg_parser_v80() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``transpiled_competency_bench_v80.py``."""
    p = argparse.ArgumentParser(
        description="Chord v8.0 Independent 5-Pillar & 2K->32K Context-Scaling Competency Benchmark"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run 4-dtype FakeCUDA audit & verifier checks")
    mode.add_argument("--smoke", action="store_true", help="Run synthetic 5-pillar + mini context ladder smoke")
    mode.add_argument("--live-hf", action="store_true", help="Run live CUDA Dense vs. Transpiled Chord evaluation")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--model-revision", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--pillars", type=str, nargs="+", default=list(CANONICAL_PILLARS_V80))
    p.add_argument("--arms", type=str, nargs="+", default=["A7"])
    p.add_argument("--calib-table", type=Path, default=None)
    p.add_argument("--dataset-revisions", type=str, nargs="*", default=None)
    p.add_argument("--context-lengths", type=int, nargs="+", default=list(DEFAULT_CONTEXT_LENGTHS_V80))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--long-context-batch-size", type=int, default=1)
    p.add_argument("--humaneval-n", type=int, default=None)
    p.add_argument("--gsm8k-n", type=int, default=200)
    p.add_argument("--math-n", type=int, default=200)
    p.add_argument("--mmlu-n", type=int, default=400)
    p.add_argument("--arc-n", type=int, default=None)
    p.add_argument("--ifeval-n", type=int, default=None)
    p.add_argument("--multidoc-n", type=int, default=16)
    p.add_argument("--long-context-n-per-task", type=int, default=5)
    p.add_argument("--profile-decode-tokens", type=int, default=32)
    p.add_argument("--sink-len", type=int, default=4)
    p.add_argument("--local-window", type=int, default=64)
    p.add_argument("--page-size", type=int, default=16)
    p.add_argument("--min-cross-level", type=int, default=4)
    p.add_argument("--middle-b-open", type=int, default=32)
    p.add_argument("--anchor-b-open", type=int, default=64)
    p.add_argument("--vocab-chunk-size", type=int, default=4096)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--monitor-interval-s", type=float, default=10.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning ``0`` on success and ``1`` on any fail-closed error."""
    args = build_arg_parser_v80().parse_args(argv)
    try:
        if args.self_test:
            res = run_self_test_v80(device=args.device or "cpu")
            print(dumps_strict_rfc8259(res))
            return 0 if res.get("self_test_passed") else 1
        if args.smoke:
            res = run_smoke_v80(device=args.device or "cpu", output_path=args.output)
            print(dumps_strict_rfc8259(res))
            return 0 if res.get("smoke_passed") else 1
        live_device = args.device or "cuda"
        d_revs = _parse_dataset_revisions_v80(args.dataset_revisions)
        bridge_cfg = CompetencyBridgeConfigV80(
            arm=str(args.arms[0]),
            max_seq_len=max(int(x) for x in args.context_lengths),
            sink_len=int(args.sink_len),
            local_window=int(args.local_window),
            page_size=int(args.page_size),
            min_cross_level=int(args.min_cross_level),
            middle_b_open=int(args.middle_b_open),
            anchor_b_open=int(args.anchor_b_open),
        )
        suite_cfg = CompetencySuiteConfigV80(
            pillars=tuple(args.pillars),
            arms=tuple(args.arms),
            context_lengths=tuple(int(x) for x in args.context_lengths),
            batch_size=int(args.batch_size),
            long_context_batch_size=int(args.long_context_batch_size),
            profile_decode_tokens=int(args.profile_decode_tokens),
            long_context_n_per_task=int(args.long_context_n_per_task),
            vocab_chunk_size=int(args.vocab_chunk_size),
            bridge_config=bridge_cfg,
            output_path=args.output,
            monitor_interval_s=float(args.monitor_interval_s),
        )
        res = run_live_hf_competency_v80(
            model_id=args.model_id,
            model_revision=args.model_revision,
            device=live_device,
            dtype_str=args.dtype,
            config=suite_cfg,
            calib_table_path=args.calib_table,
            dataset_revisions=d_revs,
            humaneval_n=args.humaneval_n,
            gsm8k_n=args.gsm8k_n,
            math_n=args.math_n,
            mmlu_n=args.mmlu_n,
            arc_n=args.arc_n,
            ifeval_n=args.ifeval_n,
            multidoc_n=args.multidoc_n,
        )
        print(
            dumps_strict_rfc8259(
                {
                    "ok": True,
                    "schema_version": res["schema_version"],
                    "model_id": res["model_id"],
                    "model_revision": res["model_revision"],
                    "arms": res["arms"],
                    "completed_steps": res["completed_steps"],
                    "free_generation_evidence": res["free_generation_evidence"],
                    "output": (
                        str(suite_cfg.output_path)
                        if suite_cfg.output_path is not None
                        else "transpiled_competency_live_result.json"
                    ),
                }
            )
        )
        return 0
    except Exception as exc:
        print(dumps_strict_rfc8259({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
