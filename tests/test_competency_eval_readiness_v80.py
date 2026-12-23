# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Priority #1 GSM8K & HotpotQA pre-monitor readiness, batching, caching, and dynamic EOS tests."""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

import pytest
import torch

from chord_v80.competency_eval.backend import (
    CompetencyBridgeConfigV80,
    DecodeBackendV80,
    MiniPureLinearLmV80,
    SyntheticByteTokenizerV80,
    generate_batched_fallback_v80,
    resolve_eos_token_ids_v80,
    score_choices_fallback_v80,
    transpile_synthetic_fallback_v80,
)
from chord_v80.competency_eval.live_runner import _warmup_freegen_triton_kernels_v80
from chord_v80.competency_eval.long_context_eval import (
    build_long_context_suite_for_length_v80,
    clear_prebuilt_long_context_cache_v80,
    evaluate_long_context_length_v80,
    prebuild_long_context_suite_v80,
)
from chord_v80.competency_eval.math_eval import (
    MathProblemV80,
    clear_pretokenized_math_cache_v80,
    evaluate_gsm8k_v80,
    format_gsm8k_prompt_v80,
    pretokenize_math_problems_v80,
)
from chord_v80.competency_eval.runner import CompetencyDatasetsV80, CompetencySuiteConfigV80


def _scripted_gen(
    tok: SyntheticByteTokenizerV80, responder: Callable[[str], str]
) -> Callable[..., dict[str, Any]]:
    def _gen(
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        max_new_tokens: int = 32,
        pad_token_id: int = 0,
        **_kw: Any,
    ) -> dict[str, Any]:
        del model
        bsz = int(input_ids.size(0))
        mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        rows: list[list[int]] = []
        lens: list[int] = []
        for i in range(bsz):
            p_ids = [int(t) for t, m in zip(input_ids[i].tolist(), mask[i].tolist(), strict=True) if m > 0]
            out_ids = tok.encode(responder(tok.decode(p_ids)), add_special_tokens=False)[: max(1, int(max_new_tokens))]
            if not out_ids:
                out_ids = [int(pad_token_id)]
            rows.append(out_ids)
            lens.append(len(out_ids))
        max_l = max(lens)
        gen_t = torch.tensor([r + [int(pad_token_id)] * (max_l - len(r)) for r in rows], dtype=torch.int64)
        return {
            "generated_ids": gen_t,
            "gen_lengths": torch.tensor(lens, dtype=torch.int64),
            "prefill_ms": 1.0,
            "decode_ms": 2.0,
            "decode_tok_per_s": 50.0,
            "peak_vram_gib": 0.1,
            "state_vram_gib": 0.05,
            "is_transpiled_chord": False,
        }

    return _gen


def test_gsm8k_and_hotpotqa_premonitor_readiness_v80() -> None:
    """Verify #2583 GSM8K & HotpotQA readiness: dynamic EOS, caches, batching & pre-monitor warmup."""
    # 1. Model-agnostic dynamic multi-EOS (#2510: Gemma/Phi/DeepSeek special tokens resolved via vocab)
    tok_m = types.SimpleNamespace(
        eos_token_id=1,
        unk_token_id=0,
        added_tokens_encoder={"<end_of_turn>": 107, "<|end|>": 32007, "<｜end▁of▁sentence｜>": 100001},
    )
    assert resolve_eos_token_ids_v80(types.SimpleNamespace(), tok_m) == (1, 32007, 107, 100001)

    class _CountingTok(SyntheticByteTokenizerV80):
        def __init__(self) -> None:
            super().__init__()
            self.n_enc = 0

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            self.n_enc += 1
            return super().encode(text, add_special_tokens=add_special_tokens)

    tok = _CountingTok()
    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    probs = [
        MathProblemV80("g0", "gsm8k", "Longer question text A?", "10"),
        MathProblemV80("g1", "gsm8k", "Short B?", "20"),
        MathProblemV80("g2", "gsm8k", "Short C?", "30"),
        MathProblemV80("g3", "gsm8k", "Medium question D?", "40"),
        MathProblemV80("g4", "gsm8k", "Short E?", "50"),
    ]
    seen_b: list[int] = []
    seen_uniform: list[bool] = []
    ans_tok = SyntheticByteTokenizerV80()
    base_g = _scripted_gen(ans_tok, lambda pr: "#### 10" if "A?" in pr else "#### 30")

    def _spy_math(m: Any, inp: torch.Tensor, mask: torch.Tensor, **kw: Any) -> dict[str, Any]:
        seen_b.append(int(inp.size(0)))
        seen_uniform.append(bool((mask == 1).all().item()))
        return base_g(m, inp, mask, **kw)

    try:
        # 2. GSM8K upfront pre-tokenization cache hit (0 mid-eval encodes) + exact-length grouping + order preserved
        pretokenize_math_problems_v80(tok, probs, benchmark_name="gsm8k", prompt_fn=format_gsm8k_prompt_v80)
        e0 = tok.n_enc
        rep_g = evaluate_gsm8k_v80(lm, tok, probs, generate_fn=_spy_math, batch_size=2, max_new_tokens=16)
        assert tok.n_enc == e0
        assert seen_b == [2, 2, 1]
        assert seen_uniform[0] is True  # exact-length pair ("Short B?", "Short C?") packs uniformly!
        assert rep_g["outcomes"] == [True, False, True, False, False]

        # 3. HotpotQA/long_context prebuild cache hit + cross-task full-B pooling (no B=2/B=1 thrash!)
        lc_pre = prebuild_long_context_suite_v80(tok, context_len=896, n_per_task=3, seed=11)
        e1 = tok.n_enc
        lc_cached = build_long_context_suite_for_length_v80(tok, context_len=896, n_per_task=3, seed=11)
        assert tok.n_enc == e1
        assert len(lc_cached["multidoc_qa"]) == 3 and lc_cached["multidoc_qa"] == lc_pre["multidoc_qa"]
        lc_b: list[int] = []
        ans_map = {it.prompt: it.expected_answer for items in lc_cached.values() for it in items}
        lc_gen = _scripted_gen(ans_tok, lambda pr: ans_map.get(pr, "unknown"))

        def _spy_lc(m: Any, inp: torch.Tensor, mask: torch.Tensor, **kw: Any) -> dict[str, Any]:
            lc_b.append(int(inp.size(0)))
            return lc_gen(m, inp, mask, **kw)

        rep_lc = evaluate_long_context_length_v80(
            lm, tok, lc_cached, context_len=896, generate_fn=_spy_lc, batch_size=2, max_new_tokens=16,
            profile_decode_tokens=4,
        )
        # 4 tasks * 3 items = 12 items -> 6 uniform B=2 batches + 2 B=1 efficiency profile calls (0 B-thrash!)
        assert lc_b == [2, 2, 2, 2, 2, 2, 1, 1]
        assert rep_lc["overall_exact_match"] == pytest.approx(1.0)
        assert rep_lc["tasks"]["multidoc_qa"]["exact_match"] == pytest.approx(1.0)
        assert "by_depth" in rep_lc["tasks"]["niah_multikey"]

        # 4. Pre-monitor free-gen & long_context Triton warmup covers GSM8K (full+tail, uni+het) & HotpotQA lengths
        warm_calls: list[tuple[int, int, bool, int]] = []

        def _spy_warm(m: Any, inp: torch.Tensor, mask: torch.Tensor, **kw: Any) -> dict[str, Any]:
            warm_calls.append(
                (int(inp.size(0)), int(inp.size(1)), bool((mask == 0).any().item()), int(kw["max_new_tokens"]))
            )
            return generate_batched_fallback_v80(m, inp, mask, **kw)

        be_live = DecodeBackendV80(
            name="live_fg_mock",
            is_live_bridge_decode=True,
            config_cls=CompetencyBridgeConfigV80,
            transpile_fn=transpile_synthetic_fallback_v80,
            generate_fn=_spy_warm,
            score_choices_fn=score_choices_fallback_v80,
        )
        cfg_w = CompetencySuiteConfigV80(
            pillars=("gsm8k", "long_context"),
            arms=("A7",),
            context_lengths=(512, 1024),
            batch_size=4,
            long_context_batch_size=2,
            max_new_tokens_math=256,
            long_context_n_per_task=2,
        )
        n_w = _warmup_freegen_triton_kernels_v80(
            lm, tok, CompetencyDatasetsV80(gsm8k=probs), cfg_w, be_live, torch.device("cpu")
        )
        assert n_w == len(warm_calls) and getattr(lm, "_chord_bridge_wrapper", None) is None
        assert any(b == 4 and het and st >= 4 for b, _l, het, st in warm_calls)  # GSM8K full B=4 het + 3-row leaf step
        assert any(b == 1 and not het for b, _l, het, _st in warm_calls)  # GSM8K tail B=1 & LC profile B=1
        assert any(b == 2 and not het for b, _l, het, _st in warm_calls)  # HotpotQA/LC B=2 across 512/1024
    finally:
        clear_pretokenized_math_cache_v80()
        clear_prebuilt_long_context_cache_v80()


def test_live_runner_warmup_and_prebuild_coverage_v80(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Exercise all MC/free-gen/long-context warmup, A8 calib, dedup & prebuild branches in live_runner.py."""
    from chord_v80.competency_eval.live_runner import (
        _collect_mc_warmup_lengths_v80,
        _warmup_freegen_triton_kernels_v80,
        _warmup_mc_triton_kernels_v80,
        run_live_hf_competency_v80,
    )
    from chord_v80.competency_eval.mc_eval import format_arc_item_v80, format_mmlu_item_v80, pretokenize_mc_items_v80
    from chord_v80.dense_bridge.arms import BucketCalibrationTableV80

    # 1. _collect_mc_warmup_lengths_v80: B>=9 duplicate q_chunk + s_len == exact_local_cap + 1 boundary
    uni, het = _collect_mc_warmup_lengths_v80(
        [40, 85, 130], sink_len=4, local_window=64, page_size=16, prefill_q_chunk=128, batch_size=10, pillar_cap=256
    )
    assert uni and het and all(ln >= 85 for _, ln in uni)

    tok = SyntheticByteTokenizerV80()
    lm = MiniPureLinearLmV80(vocab_size=tok.vocab_size, d_model=8).eval()
    be_live = DecodeBackendV80(
        name="live_cov",
        is_live_bridge_decode=True,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=transpile_synthetic_fallback_v80,
        generate_fn=generate_batched_fallback_v80,
        score_choices_fn=score_choices_fallback_v80,
    )
    be_off = DecodeBackendV80(
        name="off_cov",
        is_live_bridge_decode=False,
        config_cls=CompetencyBridgeConfigV80,
        transpile_fn=transpile_synthetic_fallback_v80,
        generate_fn=generate_batched_fallback_v80,
        score_choices_fn=score_choices_fallback_v80,
    )
    cal = BucketCalibrationTableV80(
        bucket_edges=(0.25, 1.0), eta=2.0, c_table={0: torch.zeros((2, 3), dtype=torch.float64)}, total_count=8.0
    )

    # 2. _warmup_mc_triton_kernels_v80: cuda guard, empty/short skips, A8 calib, B=1 (no het), & dedup across pillars
    mmlu_long = [format_mmlu_item_v80(f"m{i}", "Q" * 70, ("a", "b"), 0) for i in range(3)]
    arc_long = [format_arc_item_v80(f"a{i}", "Q" * 100, ("A", "B"), ("x", "y"), "A") for i in range(3)]
    mmlu_short = [format_mmlu_item_v80("ms0", "Q", ("a", "b"), 0)]
    pre_m = pretokenize_mc_items_v80(tok, mmlu_long, store_cache=False)
    pre_s = ([[1, 2, 3]], [[[4], [5]]])

    cfg_mc_a8 = CompetencySuiteConfigV80(
        pillars=("mmlu", "arc_challenge"),
        arms=("A8",),
        batch_size=3,
        bridge_config=CompetencyBridgeConfigV80(arm="A8", calib_table=cal),
    )
    assert _warmup_mc_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(mmlu=mmlu_long), cfg_mc_a8, be_live, torch.device("cuda"), {"mmlu": pre_m}
    ) == 0
    assert _warmup_mc_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(mmlu=mmlu_short), cfg_mc_a8, be_live, torch.device("cpu"),
        {"mmlu": ([], []), "arc_challenge": pre_s},
    ) == 0
    # Same pillar_cap across mmlu & arc_challenge with identical lengths exercises warmed_uni & warmed_het dedup!
    n_mc_a8 = _warmup_mc_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(mmlu=mmlu_long, arc_challenge=arc_long),
        cfg_mc_a8, be_live, torch.device("cpu"), {"mmlu": pre_m, "arc_challenge": pre_m},
    )
    assert n_mc_a8 >= 2
    # batch_size=1 skips h_bsz >= 2 branch cleanly
    cfg_mc_b1 = CompetencySuiteConfigV80(pillars=("mmlu",), arms=("A7",), batch_size=1)
    assert _warmup_mc_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(mmlu=mmlu_long), cfg_mc_b1, be_live, torch.device("cpu"), {"mmlu": pre_m}
    ) >= 1

    # 3. _warmup_freegen_triton_kernels_v80: offline, empty, non-fg, bad ctx, small cap, A8 & dedup
    assert _warmup_freegen_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(), CompetencySuiteConfigV80(pillars=("gsm8k",)), be_off, torch.device("cpu")
    ) == 0
    assert _warmup_freegen_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(),
        CompetencySuiteConfigV80(pillars=("humaneval", "mmlu", "long_context"), context_lengths=(16,)),
        be_live, torch.device("cpu"),
    ) == 0
    p_tiny = [MathProblemV80("t0", "gsm8k", "Q", "1")]
    # Tiny cap (<= exact_local_cap + 4) skips cleanly; cap = exact_local_cap + 5 hits w_div16 > max_w clamp
    assert _warmup_freegen_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(gsm8k=p_tiny),
        CompetencySuiteConfigV80(
            pillars=("gsm8k",), arms=("A7",), batch_size=1, max_new_tokens_math=4,
            bridge_config=CompetencyBridgeConfigV80(arm="A7", sink_len=4, local_window=256, page_size=16),
        ),
        be_live, torch.device("cpu"),
    ) == 0
    p_same = [MathProblemV80(f"p{i}", "gsm8k", "Question?", "2") for i in range(5)]
    m_same = [MathProblemV80(f"m{i}", "math500", "Question?", "2") for i in range(5)]
    # Identical cap on gsm8k & math500 + A8 calib + non-div16 long_context budget hits ALL dedup & non16 branches!
    cfg_fg_dedup = CompetencySuiteConfigV80(
        pillars=("gsm8k", "math500", "long_context"),
        arms=("A8",),
        context_lengths=(900, 16),
        batch_size=4,
        long_context_batch_size=2,
        max_new_tokens_math=256,
        max_new_tokens_long_context=20,
        profile_decode_tokens=20,
        long_context_n_per_task=2,
        bridge_config=CompetencyBridgeConfigV80(arm="A8", calib_table=cal),
    )
    assert _warmup_freegen_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(gsm8k=p_same, math500=m_same), cfg_fg_dedup, be_live, torch.device("cpu")
    ) >= 4
    # Direct cap == exact_local_cap + 5 case (max_w = exact_local_cap -> w_div16 = max_w)
    cfg_clamp = CompetencySuiteConfigV80(
        pillars=("long_context",), arms=("A7",), context_lengths=(89,),
        long_context_batch_size=1, max_new_tokens_long_context=4, profile_decode_tokens=4,
        bridge_config=CompetencyBridgeConfigV80(arm="A7", sink_len=4, local_window=64, page_size=16),
    )
    assert _warmup_freegen_triton_kernels_v80(
        lm, tok, CompetencyDatasetsV80(), cfg_clamp, be_live, torch.device("cpu")
    ) >= 1

    # 4. run_live_hf_competency_v80: pre-tokenizes mmlu/arc/gsm8k/math500 & prebuilds valid long_context (skipping bad)
    pin_sha = "a" * 40
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(
        "chord_v80.competency_eval.live_runner.load_hf_model_and_tokenizer_v80",
        lambda *_a, **_kw: (lm, tok, pin_sha),
    )
    monkeypatch.setattr(
        "chord_v80.competency_eval.live_runner.run_paired_competency_suite_v80",
        lambda *_a, **_kw: {"status": "completed", "arms": ["A7"]},
    )

    def _fake_ld(path: str, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        if path == "cais/mmlu":
            return [{"question": "Q", "choices": ["a", "b"], "answer": 0, "subject": "astronomy"}]
        if path == "allenai/ai2_arc":
            return [{
                "id": "a0", "question": "Q",
                "choices": {"label": ["A", "B"], "text": ["x", "y"]}, "answerKey": "A",
            }]
        if path == "openai/gsm8k":
            return [{"question": "1+1?", "answer": "#### 2"}]
        if path == "HuggingFaceH4/MATH-500":
            return [{"unique_id": "m0", "problem": "1+1", "answer": "2", "level": "1", "subject": "Algebra"}]
        return [{
            "id": "hp0", "question": "Where?", "answer": "Norway",
            "context": {"title": ["T1"], "sentences": [["In Norway."]]},
            "supporting_facts": {"title": ["T1"]},
        }]

    ds_revs = {
        "cais/mmlu": pin_sha,
        "allenai/ai2_arc": pin_sha,
        "openai/gsm8k": pin_sha,
        "HuggingFaceH4/MATH-500": pin_sha,
        "hotpotqa/hotpot_qa": pin_sha,
    }
    out_p = tmp_path / "live_prebuild_cov.json"
    res = run_live_hf_competency_v80(
        model_id="mock/model",
        model_revision=pin_sha,
        device="cuda",
        dtype_str="float32",
        config=CompetencySuiteConfigV80(
            pillars=("mmlu", "arc_challenge", "gsm8k", "math500", "long_context"),
            arms=("A7",),
            context_lengths=(928, 16),
            long_context_n_per_task=1,
            max_new_tokens_long_context=16,
            profile_decode_tokens=16,
            output_path=out_p,
        ),
        dataset_revisions=ds_revs,
        load_dataset_fn=_fake_ld,
        backend=be_live,
    )
    assert res["status"] == "completed" and out_p.is_file()
