# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive zero-TF CPU verification suite for the 3-tier Retrieval Observatory & White-Box Diagnostics (#2749)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from chord_v80.competency_eval import (
    OBSERVATORY_REGIMES_V80,
    RETRIEVAL_DIAGNOSTICS_SCHEMA_V80,
    RETRIEVAL_OBSERVATORY_SCHEMA_V80,
    LayerHeadDiagnosticProbeV80,
    MultiDocQaSourceV80,
    ObservatoryProbeItemV80,
    SyntheticByteTokenizerV80,
    TreeLevelEnvelopeV80,
    aggregate_retrieval_diagnostics_v80,
    build_observatory_suite_v80,
    build_token_span_mask_v80,
    compute_envelope_slack_for_level_v80,
    compute_exact_attention_reference_v80,
    compute_next_token_logit_kl_v80,
    diagnose_layer_head_retrieval_v80,
    load_high_entropy_haystack_corpus_v80,
    run_retrieval_observatory_v80,
    run_strict_fakecuda_audit_v80,
    score_observatory_prediction_v80,
)
from chord_v80.competency_eval.retrieval_diagnostics import _quantile_sorted_v80
from chord_v80.competency_eval.retrieval_observatory_tasks import (
    _build_closed_cell_agg_items_v80,
    _tokenize_haystack_pool_v80,
)
from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.hub.run_provenance import validate_run_provenance_v80


class _SimpleDecodeTokenizer(SyntheticByteTokenizerV80):
    """Tokenizer whose decode() rejects skip_special_tokens to cover fallback branch."""

    def decode(self, ids: Any) -> str:  # type: ignore[override]
        return super().decode(ids, skip_special_tokens=False)


def test_high_entropy_corpus_loaders_and_filters_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify high-entropy multi-domain corpus generation, caller corpus, lazy HF loader, and filters."""
    segs, src = load_high_entropy_haystack_corpus_v80(min_segments=64, seed=11)
    assert src == "deterministic_high_entropy_multidomain_v80"
    assert len(segs) == 256
    assert len(set(segs)) == 256
    assert all("quick brown fox" not in s.lower() for s in segs)
    assert any("def " in s for s in segs)
    assert any("svc=" in s for s in segs)
    assert any("Archival memo" in s for s in segs)

    c_segs, c_src = load_high_entropy_haystack_corpus_v80(texts=["  First passage. ", "", "Second passage."])
    assert c_src == "caller_supplied_corpus" and c_segs == ["First passage.", "Second passage."]
    with pytest.raises(ValueError, match="non-empty string"):
        load_high_entropy_haystack_corpus_v80(texts=["", "   "])

    # Lazy HF dataset loader branches (with config, without config, empty fallback)
    def _fake_load(name: str, cfg: str | None = None, *, split: str = "validation") -> list[Any]:
        del split
        if name == "empty_ds":
            return [{"text": "short"}, "not_a_mapping"]
        return [
            "ignored_non_mapping",
            {"text": "too short"},
            {"content": "Long valid technical article discussing distributed Raft consensus and quorum state " * 2},
        ] * 300

    fake_mod: Any = types.ModuleType("datasets")
    fake_mod.load_dataset = _fake_load
    monkeypatch.setitem(sys.modules, "datasets", fake_mod)

    hf_s1, hf_tag1 = load_high_entropy_haystack_corpus_v80(hf_dataset="demo/prose", hf_config="v1", min_segments=10)
    assert hf_tag1 == "hf:demo/prose/v1:validation" and len(hf_s1) == 256
    hf_s2, hf_tag2 = load_high_entropy_haystack_corpus_v80(hf_dataset="demo/prose", hf_config=None, min_segments=10)
    assert hf_tag2 == "hf:demo/prose/default:validation" and len(hf_s2) == 256
    fb_s, fb_tag = load_high_entropy_haystack_corpus_v80(hf_dataset="empty_ds")
    assert fb_tag == "deterministic_high_entropy_multidomain_v80" and len(fb_s) == 256

    tok = SyntheticByteTokenizerV80()
    with pytest.raises(ValueError, match="filtered out"):
        _tokenize_haystack_pool_v80(tok, ["forbidden alpha"], excluded_substrings=["alpha"])


def test_five_regime_suite_exact_packing_spans_and_128k_scaling_v80() -> None:
    """Verify all 5 regimes pack to exact token counts with exact needle/decoy spans up to 128K."""
    tok = SyntheticByteTokenizerV80()
    suite, src = build_observatory_suite_v80(
        tok,
        context_len=2048,
        regimes=OBSERVATORY_REGIMES_V80,
        n_per_regime=3,
        mk_num_needles=6,
        decoy_count=9,
        vt_num_hops=4,
        seed=2026,
    )
    assert src == "deterministic_high_entropy_multidomain_v80"
    assert tuple(suite.keys()) == OBSERVATORY_REGIMES_V80

    for reg, items in suite.items():
        assert len(items) == 3
        for it in items:
            assert it.regime == reg
            assert len(it.prompt_token_ids) == 2048
            assert it.needle_token_spans
            for s, e in it.needle_token_spans:
                assert 0 <= s < e <= 2048
                seg_txt = tok.decode(list(it.prompt_token_ids[s:e]))
                assert seg_txt.strip()
            for s, e in it.decoy_token_spans:
                assert 0 <= s < e <= 2048

    # Check specific regime properties
    assert len(suite["mk_niah"][0].expected_answers) == 6
    assert len(suite["mk_niah"][0].needle_token_spans) == 6
    assert len(suite["decoy_niah"][0].decoy_answers) == 9
    assert len(suite["decoy_niah"][0].decoy_token_spans) == 9
    assert len(suite["multi_hop_vt"][0].needle_token_spans) == 5  # NODE_0..NODE_4
    assert suite["closed_cell_agg"][0].sub_task == "fwe"
    assert suite["closed_cell_agg"][1].sub_task == "multidoc_qa"

    # 128K exact packing scaling check (fast O(N) list slicing!)
    suite_128k, _ = build_observatory_suite_v80(tok, context_len=131072, regimes=("s_niah",), n_per_regime=1, seed=7)
    it128 = suite_128k["s_niah"][0]
    assert len(it128.prompt_token_ids) == 131072
    s0, e0 = it128.needle_token_spans[0]
    assert it128.expected_answers[0] in tok.decode(list(it128.prompt_token_ids[s0:e0]))

    # Simple decode fallback + single supporting doc QA + fail-closed checks
    simple_tok = _SimpleDecodeTokenizer()
    one_doc = MultiDocQaSourceV80(
        qa_id="q0", question="Where is X?", gold_answers=("Oslo",),
        supporting_docs=("X is in Oslo.",), distractor_docs=("Y is in Bern.",),
    )
    s_one, src_ov = build_observatory_suite_v80(
        simple_tok, context_len=1024, regimes=("closed_cell_agg",), n_per_regime=2,
        corpus_source="custom_tag", multidoc_sources=[one_doc],
    )
    assert src_ov == "custom_tag" and len(s_one["closed_cell_agg"]) == 2

    with pytest.raises(ValueError, match="Unsupported observatory regimes"):
        build_observatory_suite_v80(tok, context_len=1024, regimes=("bad_regime",))
    with pytest.raises(ValueError, match="Mandatory prompt tokens"):
        build_observatory_suite_v80(tok, context_len=32, regimes=("s_niah",), n_per_regime=1)
    with pytest.raises(ValueError, match="multidoc_sources must be non-empty"):
        build_observatory_suite_v80(tok, context_len=1024, regimes=("closed_cell_agg",), multidoc_sources=[])
    with pytest.raises(ValueError, match="disjoint from QA gold"):
        _build_closed_cell_agg_items_v80(
            tok,
            [("only text mentioning Oslo here", [65, 66, 67])],
            [one_doc],
            context_len=1024,
            n_items=2,
            seed=1,
        )


def test_strict_graders_all_five_regimes_v80() -> None:
    """Verify strict EM, multi-needle recall/F1, hard-negative decoy rejection, and QA scoring."""
    it_s = ObservatoryProbeItemV80("s0", "s_niah", "s_niah", 128, "", (), ("412345",), ("999999",))
    assert score_observatory_prediction_v80(it_s, "412345")["exact_match"] is True
    assert score_observatory_prediction_v80(it_s, "412345 and 999999")["decoy_leak"] is True
    assert score_observatory_prediction_v80(it_s, "412345 and 999999")["exact_match"] is False

    it_mk = ObservatoryProbeItemV80(
        "m0", "mk_niah", "mk_niah_4", 128, "", (), ("111111", "222222", "333333", "444444"), ("555555",)
    )
    sc_full = score_observatory_prediction_v80(it_mk, "444444, 111111, 333333, 222222")
    assert sc_full["exact_match"] is True and sc_full["recall"] == 1.0 and sc_full["f1"] == 1.0
    sc_part = score_observatory_prediction_v80(it_mk, "111111, 222222")
    assert sc_part["exact_match"] is False and sc_part["recall"] == 0.5 and sc_part["f1"] == pytest.approx(2.0 / 3.0)
    sc_zero = score_observatory_prediction_v80(it_mk, "no numbers")
    assert sc_zero["f1"] == 0.0 and sc_zero["recall"] == 0.0
    sc_leak = score_observatory_prediction_v80(it_mk, "111111 222222 333333 444444 555555")
    assert sc_leak["exact_match"] is False and sc_leak["decoy_leak"] is True

    it_fwe = ObservatoryProbeItemV80("f0", "closed_cell_agg", "fwe", 128, "", (), ("CODE_QUARTZ",), ("CODE_BASALT",))
    assert score_observatory_prediction_v80(it_fwe, "CODE_QUARTZ")["exact_match"] is True
    sc_fwe_bad = score_observatory_prediction_v80(it_fwe, "CODE_QUARTZ CODE_BASALT")
    assert sc_fwe_bad["exact_match"] is False and sc_fwe_bad["decoy_leak"] is True

    it_qa = ObservatoryProbeItemV80("q0", "closed_cell_agg", "multidoc_qa", 128, "", (), ("Norway",))
    assert score_observatory_prediction_v80(it_qa, "Norway\nextra line")["exact_match"] is True
    assert score_observatory_prediction_v80(it_qa, "")["exact_match"] is False


def test_run_retrieval_observatory_multi_arm_deltas_and_provenance_v80(tmp_path: Path) -> None:
    """Verify multi-arm observatory orchestration, reference deltas, diagnostics hook, and strict RFC-8259 JSON."""
    tok = SyntheticByteTokenizerV80()

    def _make_oracle_arm(*, drop_mk: bool = False, include_lengths: bool = True) -> Any:
        def _run(
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            *,
            max_new_tokens: int,
            eos_token_id: Any = None,
            pad_token_id: int = 0,
        ) -> dict[str, Any]:
            del attention_mask, eos_token_id, pad_token_id
            bsz = int(input_ids.size(0))
            rows: list[list[int]] = []
            lens: list[int] = []
            for r in range(bsz):
                txt = tok.decode(input_ids[r].tolist())
                if "CODE_*" in txt:
                    ans = "CODE_QUARTZ"
                elif "Give a concise factual answer." in txt:
                    ans = "Norway"
                elif "List the exact 6-digit passcodes" in txt:
                    ans = "000000" if drop_mk else "123456"
                else:
                    ans = "123456"
                ids = tok.encode(ans)[:max_new_tokens]
                lens.append(len(ids))
                rows.append(ids + [0] * (max_new_tokens - len(ids)))
            out: dict[str, Any] = {
                "generated_ids": torch.tensor(rows, dtype=torch.int64),
                "prefill_ms": 12.5,
                "decode_ms": 4.0,
                "decode_tok_per_s": 80.0,
                "peak_vram_gib": 14.2,
                "state_vram_gib": 0.4,
                "launches_per_layer": 2,
                "total_graph_nodes": 56,
            }
            if include_lengths:
                out["gen_lengths"] = torch.tensor(lens, dtype=torch.int64)
            return out

        return _run

    diag_seen: list[str] = []

    def _diag_cb(it: ObservatoryProbeItemV80) -> dict[str, Any]:
        diag_seen.append(it.item_id)
        return {"schema_version": RETRIEVAL_DIAGNOSTICS_SCHEMA_V80, "item_id": it.item_id}

    out_p = tmp_path / "retrieval_obs.json"
    rep = run_retrieval_observatory_v80(
        {
            "exact_bf16": _make_oracle_arm(drop_mk=False, include_lengths=True),
            "exact_int8_kv": _make_oracle_arm(drop_mk=False, include_lengths=False),
            "chord_phase2b": _make_oracle_arm(drop_mk=True, include_lengths=True),
        },
        tok,
        context_lengths=(1536,),
        regimes=OBSERVATORY_REGIMES_V80,
        n_per_regime=2,
        batch_size=2,
        max_new_tokens=24,
        eos_token_id=2,
        diagnostic_fn=_diag_cb,
        diagnostic_max_probes_per_regime=1,
        record_predictions=True,
        output_json=out_p,
        provenance_kwargs={"probe_packages": False},
        synthetic_verification_only=True,
        seed=99,
    )
    assert rep["schema_version"] == RETRIEVAL_OBSERVATORY_SCHEMA_V80
    assert out_p.is_file()
    loaded = loads_strict_rfc8259(out_p.read_text(encoding="utf-8"))
    validate_run_provenance_v80(loaded["run_provenance"])
    assert loaded["status"] == "completed" and loaded["completed_context_lengths"] == [1536]
    assert "vs_exact_bf16" in loaded["results_by_length"]["1536"]["deltas"]
    assert "vs_exact_int8_kv" in loaded["results_by_length"]["1536"]["deltas"]
    assert loaded["results_by_length"]["1536"]["arms"]["chord_phase2b"]["efficiency"]["launches_per_layer"] == 2
    assert len(diag_seen) == 5

    # Also cover tuple eos_token_id, bare minimal arm (no optional efficiency fields), and fail-closed validation
    def _bare_arm(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: Any = None,
        pad_token_id: int = 0,
    ) -> dict[str, Any]:
        del attention_mask, eos_token_id, pad_token_id
        return {"generated_ids": torch.full((int(input_ids.size(0)), max_new_tokens), 48, dtype=torch.int64)}

    rep_tup = run_retrieval_observatory_v80(
        {"bare_arm": _bare_arm},
        tok,
        context_lengths=(1024,),
        regimes=("s_niah",),
        n_per_regime=1,
        eos_token_id=(2, 3),
        provenance_kwargs={"probe_packages": False},
        synthetic_verification_only=True,
    )
    assert rep_tup["retrieval_diagnostics"] == {}
    assert rep_tup["results_by_length"]["1024"]["arms"]["bare_arm"]["efficiency"] == {}

    # Incremental atomic per-length checkpoint flush survives a later-length OOM cleanly
    def _oom_on_second(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: Any = None,
        pad_token_id: int = 0,
    ) -> dict[str, Any]:
        if int(input_ids.size(1)) > 1200:
            raise RuntimeError("Simulated OOM at 1536")
        return _bare_arm(
            input_ids, attention_mask, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id, pad_token_id=pad_token_id,
        )

    out_inc = tmp_path / "retrieval_obs_inc.json"
    with pytest.raises(RuntimeError, match="Simulated OOM at 1536"):
        run_retrieval_observatory_v80(
            {"bare_arm": _oom_on_second},
            tok,
            context_lengths=(1024, 1536),
            regimes=("s_niah",),
            n_per_regime=1,
            output_json=out_inc,
            provenance_kwargs={"probe_packages": False},
            synthetic_verification_only=True,
        )
    inc_loaded = loads_strict_rfc8259(out_inc.read_text(encoding="utf-8"))
    validate_run_provenance_v80(inc_loaded["run_provenance"])
    assert inc_loaded["status"] == "in_progress"
    assert inc_loaded["completed_context_lengths"] == [1024]
    assert "1024" in inc_loaded["results_by_length"] and "1536" not in inc_loaded["results_by_length"]

    with pytest.raises(ValueError, match="arm_runners"):
        run_retrieval_observatory_v80({}, tok, context_lengths=(1024,))
    with pytest.raises(ValueError, match="context_lengths"):
        run_retrieval_observatory_v80({"a": _make_oracle_arm()}, tok, context_lengths=(32,))


def test_whitebox_retrieval_diagnostics_bf16_int8_slack_kl_and_fakecuda_v80() -> None:
    """Verify Needle Mass Recall, Envelope Tightness Slack, Per-Head KL/Rel-L2, & 4-dtype FakeCUDA purity."""
    torch.manual_seed(2026)
    h_q, h_kv, t_len, d_h = 4, 2, 32, 8

    # 1. Exact GQA reference parity vs repeat_interleave baseline + shape checks
    q = torch.randn(h_q, d_h, dtype=torch.float64) * 0.5
    k_bf16 = torch.randn(h_kv, t_len, d_h, dtype=torch.float64) * 0.4
    v_bf16 = torch.randn(h_kv, t_len, d_h, dtype=torch.float64) * 0.5
    # Plant sharp needle keys at tokens [8, 10) aligned with head 0 and head 1
    k_bf16[0, 8:10] = q[0] * 12.0
    q[1] = q[0].clone()
    # Make head 2 attend strongly to non-needle token 25 (zero needle mass!)
    k_bf16[1, 25] = q[2] * 18.0
    k_bf16[1, 8:10] = -q[2] * 12.0

    logits_ref, probs_ref, out_ref = compute_exact_attention_reference_v80(q, k_bf16, v_bf16)
    k_exp = k_bf16.repeat_interleave(2, dim=0)
    v_exp = v_bf16.repeat_interleave(2, dim=0)
    l_naive = torch.einsum("hd,htd->ht", q, k_exp)
    p_naive = torch.softmax(l_naive, dim=-1)
    o_naive = torch.einsum("ht,htd->hd", p_naive, v_exp)
    assert float((logits_ref - l_naive).abs().max().item()) < 1e-13
    assert float((out_ref - o_naive).abs().max().item()) < 1e-13

    with pytest.raises(ValueError, match="Expected q"):
        compute_exact_attention_reference_v80(q.unsqueeze(0), k_bf16, v_bf16)
    with pytest.raises(ValueError, match="Incompatible GQA"):
        compute_exact_attention_reference_v80(q[:3], k_bf16, v_bf16)

    # 2. Span mask + INT8 perturbed KV + Chord probe (Head 0 opens needle, Head 1 misses needle!)
    needle_m = build_token_span_mask_v80(t_len, [(8, 10), (50, 60)])
    decoy_m = build_token_span_mask_v80(t_len, [(20, 22)])
    assert int(needle_m.sum().item()) == 2 and int(decoy_m.sum().item()) == 2

    k_i8 = k_bf16 + 0.02 * torch.randn_like(k_bf16)
    v_i8 = v_bf16 + 0.02 * torch.randn_like(v_bf16)
    opened = torch.zeros((h_q, t_len), dtype=torch.bool)
    opened[:, 24:] = True      # local window
    opened[0, 8:12] = True     # head 0 opens needle leaf!
    opened[1, 8:12] = False    # head 1 leaves needle CLOSED!
    opened[3, 8:12] = True

    chord_out = out_ref.clone()
    chord_out[1] = out_ref[1] + 0.75  # closed needle error on head 1
    chord_logits = logits_ref.clone()
    chord_logits[1, 8:10] = -10.0

    # Level 0 (8 leaves of width 4) sound; Level 1 (2 nodes of width 16) with 1 deliberate violation
    l0_s = torch.arange(0, 32, 4, dtype=torch.int64)
    l0_e = l0_s + 4
    l0_max = torch.stack([logits_ref[:, int(s) : int(e)].amax(dim=-1) for s, e in zip(l0_s, l0_e, strict=True)], dim=1)
    l0_open = torch.zeros((h_q, 8), dtype=torch.bool)
    l0_open[0, 2] = True
    env0 = TreeLevelEnvelopeV80(0, l0_s, l0_e, l0_max + 0.25, node_opened_mask=l0_open)

    l1_s = torch.tensor([0, 16], dtype=torch.int64)
    l1_e = torch.tensor([16, 32], dtype=torch.int64)
    l1_max = torch.stack([logits_ref[:, 0:16].amax(dim=-1), logits_ref[:, 16:32].amax(dim=-1)], dim=1)
    l1_u = l1_max + 0.8
    l1_u[1, 0] = l1_max[1, 0] - 0.1  # deliberate soundness violation!
    env1 = TreeLevelEnvelopeV80(1, l1_s, l1_e, l1_u)

    probe_full = LayerHeadDiagnosticProbeV80(
        layer_idx=0, q_scaled=q, k_bf16=k_bf16, v_bf16=v_bf16, chord_attn_out=chord_out,
        opened_token_mask=opened, needle_token_mask=needle_m, k_int8_deq=k_i8, v_int8_deq=v_i8,
        chord_logits=chord_logits, decoy_token_mask=decoy_m, tree_nodes=(env0, env1),
    )
    rep0 = diagnose_layer_head_retrieval_v80(probe_full)
    assert rep0["per_head"][0]["needle_mass_recall_bf16"] == pytest.approx(1.0)
    assert rep0["per_head"][1]["needle_mass_recall_bf16"] == pytest.approx(0.0)
    assert rep0["per_head"][2]["needle_mass_total_bf16"] < 1e-6
    assert rep0["per_head"][2]["needle_mass_recall_bf16"] == pytest.approx(1.0)
    assert rep0["tree_levels_vs_bf16"][0]["soundness_violation_count"] == 0
    assert rep0["tree_levels_vs_bf16"][0]["needle_node_mean_slack"] == pytest.approx(0.25)
    assert rep0["tree_levels_vs_bf16"][0]["needle_node_open_rate"] == pytest.approx(0.25)
    assert rep0["tree_levels_vs_bf16"][1]["soundness_violation_count"] == 1

    # Also test minimal probe using chord_attn_probs directly, plain probe (no logits/probs, no INT8), & INT8-no-logits
    probe_min = LayerHeadDiagnosticProbeV80(
        layer_idx=1, q_scaled=q.float(), k_bf16=k_bf16.float(), v_bf16=v_bf16.float(),
        chord_attn_out=out_ref.float(), opened_token_mask=opened, needle_token_mask=needle_m,
        chord_attn_probs=probs_ref.float(),
    )
    rep1 = diagnose_layer_head_retrieval_v80(probe_min)
    assert rep1["has_int8_kv_control"] is False and rep1["mean_attn_kl_vs_bf16"] < 1e-10

    probe_plain = LayerHeadDiagnosticProbeV80(
        layer_idx=2, q_scaled=q, k_bf16=k_bf16, v_bf16=v_bf16,
        chord_attn_out=out_ref, opened_token_mask=opened, needle_token_mask=needle_m,
    )
    rep_plain = diagnose_layer_head_retrieval_v80(probe_plain)
    assert "mean_attn_kl_vs_bf16" not in rep_plain
    agg_plain = aggregate_retrieval_diagnostics_v80([rep_plain])
    assert "error_decomposition" not in agg_plain and "mean_attn_kl_vs_bf16" not in agg_plain

    probe_i8_no_kl = LayerHeadDiagnosticProbeV80(
        layer_idx=3, q_scaled=q, k_bf16=k_bf16, v_bf16=v_bf16,
        chord_attn_out=out_ref, opened_token_mask=opened, needle_token_mask=needle_m,
        k_int8_deq=k_i8, v_int8_deq=v_i8,
    )
    rep_i8_no_kl = diagnose_layer_head_retrieval_v80(probe_i8_no_kl)
    assert rep_i8_no_kl["has_int8_kv_control"] is True and "mean_attn_kl_vs_int8_kv" not in rep_i8_no_kl

    assert _quantile_sorted_v80([], 0.5) == 0.0
    assert _quantile_sorted_v80([1.0, 2.0, 3.0], 0.5) == 2.0
    no_n_slack = compute_envelope_slack_for_level_v80(logits_ref, env0, needle_token_mask=None)
    assert no_n_slack["needle_node_open_rate"] is None

    # Next-token logit KL & Aggregation
    nt_ref = torch.tensor([5.0, 2.0, 1.0, -1.0], dtype=torch.float64)
    nt_same = compute_next_token_logit_kl_v80(nt_ref, nt_ref)
    assert nt_same["kl_forward"] == pytest.approx(0.0) and nt_same["top1_match"] == 1.0
    nt_flip = compute_next_token_logit_kl_v80(nt_ref.unsqueeze(0), torch.tensor([[1.0, 6.0, 0.0, -1.0]]))
    assert nt_flip["top1_match"] == 0.0 and nt_flip["cand_rank_of_ref_top1"] == 1.0
    assert compute_next_token_logit_kl_v80(torch.tensor([1.0]), torch.tensor([1.0]))["top1_margin_ref"] == 0.0

    agg = aggregate_retrieval_diagnostics_v80(
        [rep0, rep1],
        top_k_retrieval_heads=4,
        next_token_kl_vs_bf16=nt_flip,
        next_token_kl_vs_int8_kv=nt_same,
        metadata={"regime": "s_niah"},
    )
    assert agg["schema_version"] == RETRIEVAL_DIAGNOSTICS_SCHEMA_V80
    assert agg["total_envelope_soundness_violations"] == 1
    assert agg["worst_recall_retrieval_heads"][0]["head_idx"] == 1
    assert "error_decomposition" in agg and agg["metadata"]["regime"] == "s_niah"

    # Edge cases & error validation
    empty_env = TreeLevelEnvelopeV80(
        0, torch.empty((0,), dtype=torch.int64), torch.empty((0,), dtype=torch.int64), torch.empty((h_q, 0))
    )
    assert compute_envelope_slack_for_level_v80(logits_ref, empty_env)["num_nodes"] == 0
    single_env = TreeLevelEnvelopeV80(
        0, torch.tensor([0]), torch.tensor([4]), logits_ref[:, :4].amax(dim=-1, keepdim=True)
    )
    assert compute_envelope_slack_for_level_v80(logits_ref, single_env)["p95_slack"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="TreeLevelEnvelopeV80 shape mismatch"):
        compute_envelope_slack_for_level_v80(logits_ref, TreeLevelEnvelopeV80(0, l1_s, l1_e, l0_max))
    with pytest.raises(ValueError, match="Empty or out-of-bounds"):
        compute_envelope_slack_for_level_v80(
            logits_ref, TreeLevelEnvelopeV80(0, torch.tensor([10]), torch.tensor([10]), logits_ref[:, :1])
        )
    with pytest.raises(ValueError, match="node_opened_mask shape"):
        compute_envelope_slack_for_level_v80(
            logits_ref, TreeLevelEnvelopeV80(0, l1_s, l1_e, l1_max, node_opened_mask=l0_open)
        )
    with pytest.raises(ValueError, match="Expected matching 1D/2D"):
        compute_next_token_logit_kl_v80(nt_ref, nt_ref[:2])
    with pytest.raises(ValueError, match="opened_token_mask shape"):
        diagnose_layer_head_retrieval_v80(
            LayerHeadDiagnosticProbeV80(0, q, k_bf16, v_bf16, out_ref, opened[:2], needle_m)
        )
    with pytest.raises(ValueError, match="needle_token_mask shape"):
        diagnose_layer_head_retrieval_v80(
            LayerHeadDiagnosticProbeV80(0, q, k_bf16, v_bf16, out_ref, opened, needle_m[:4])
        )

    # 3. 4-Dtype FakeCUDA Purity Check on compute_exact_attention_reference_v80
    def _fakecuda_ref(dev: torch.device, dt: torch.dtype) -> None:
        qf = torch.randn(4, 8, device=dev, dtype=dt)
        kf = torch.randn(2, 16, 8, device=dev, dtype=dt)
        vf = torch.randn(2, 16, 8, device=dev, dtype=dt)
        _ = compute_exact_attention_reference_v80(qf, kf, vf)

    purity = run_strict_fakecuda_audit_v80(_fakecuda_ref)
    assert purity.passed, f"FakeCUDA purity violations: {purity}"
