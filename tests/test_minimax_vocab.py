# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit test suite for ``src/chord_v80/minimax_vocab/`` (>= 90% line & branch coverage)."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from tests._minimax_vocab_selftest import (
    _build_synthetic_multiscript_tokens_v80,
    _MiniTiedTransformerV80,
)

from chord_v80.minimax_vocab import (
    CANONICAL_CLUSTERS_V80,
    CANONICAL_DOMAINS_V80,
    CANONICAL_SCRIPTS_V80,
    QWEN35_0P8B_CAND_A_CORE_PARAMS,
    QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
    QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
    QWEN35_0P8B_HIDDEN_SIZE,
    QWEN35_0P8B_VOCAB_SIZE,
    MinimaxVocabConfigV80,
    StratifiedMultiSubspaceVocabV80,
    StratifiedVocabPlanV80,
    StreamedMultiDomainStatsV80,
    VocabTaxonomyV80,
    _assert_strict_rfc8259_json,
    _audit_deployed_model_params_v80,
    _build_live_dataset_provenance_v80,
    _build_m3_discrete_catalog_v80,
    _check_bool,
    _check_deployed_tail_embed_finite_v80,
    _check_float,
    _check_int,
    _classify_codepoint_script_v80,
    _compute_taxonomy_sha256_v80,
    _count_scored_tokens_v80,
    _effective_vocab_chunk,
    _forward_final_hidden_v80,
    _get_embed_and_head_refs_v80,
    _is_code_math_json_token_v80,
    _is_four_arm_valid_v80,
    _iter_dense_or_stratified_tiles,
    _measure_model_param_breakdown_v80,
    _normalize_domain_weights_f64,
    _pack_domain_token_streams_v80,
    _pack_domain_token_streams_with_doc_count_v80,
    _parse_downstream_callback_v80,
    _save_json_atomic,
    _select_live_cuda_dtype,
    _split_train_cal_val_docs_v80,
    _unwrap_lm_backbone_v80,
    _verified_jacobi_eigh_f64,
    build_dynamic_cluster_plan_v80,
    build_four_tier_pooled_plan_and_taxonomy_v80,
    build_qwen35_0p8b_reference_ledgers_v80,
    build_vocab_taxonomy_v80,
    check_gap1_acceptance_gates_v80,
    classify_token_string_v80,
    cluster_storage_params_v80,
    compile_stratified_vocab_from_plan_v80,
    compute_spectral_heterogeneity_diagnostics_v80,
    device_spd_metric_factors_f64,
    evaluate_four_arm_vocab_swap_v80,
    evaluate_streamed_bregman_decomposition_v80,
    fit_cluster_semitied_residuals_v80,
    fit_cluster_weighted_svd_v80,
    fit_tail_marginal_bias_minimax_v80,
    hedge_update_log_weights_v80,
    pooled_vs_multi_subspace_param_gap_v80,
    reduce_exact_integer_budget_v80,
    run_live_hf_minimax_vocab_benchmark_v80,
    run_minimax_hedge_compiler_v80,
    solve_exact_bellman_dp_device_v80,
)
from chord_v80.numerics.purity_spy import HardenedFakeCudaSpyV80


def _make_small_setup(v_size: int = 48, d_hid: int = 8) -> tuple[Any, ...]:
    torch.manual_seed(1234)
    toks = _build_synthetic_multiscript_tokens_v80(v_size)
    tax = build_vocab_taxonomy_v80(v_size, token_strings=toks, device="cpu")
    w = torch.randn((v_size, d_hid), dtype=torch.float64) * 0.5
    stats = StreamedMultiDomainStatsV80(2, v_size, d_hid, domain_names=("d0", "d1"), device="cpu")
    for di in range(2):
        h = torch.randn((12, d_hid), dtype=torch.float64)
        y = torch.randint(0, v_size, (12,), dtype=torch.int64)
        stats.update_domain_batch(di, h, y, w, input_ids=y, vocab_chunk_size=12, context_chunk_size=6)
    cfg = MinimaxVocabConfigV80(vocab_chunk_size=12, context_chunk_size=6, hedge_rounds=3, jacobi_sweeps=6)
    return toks, tax, w, stats, cfg


# =============================================================================
# 1. config.py
# =============================================================================


def test_config_validators_and_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _check_int(5, "x", min_val=0, max_val=10) == 5
    with pytest.raises(ValueError):
        _check_int(True, "x")
    with pytest.raises(ValueError):
        _check_int(-1, "x", min_val=0)
    with pytest.raises(ValueError):
        _check_int(11, "x", max_val=10)

    assert _check_float(2, "f", min_val=0.0, max_val=5.0) == 2.0
    assert _check_float(0.5, "f", min_val=0.0, strict_min=True) == 0.5
    with pytest.raises(ValueError):
        _check_float(False, "f")
    with pytest.raises(ValueError):
        _check_float(float("nan"), "f")
    with pytest.raises(ValueError):
        _check_float(0.0, "f", min_val=0.0, strict_min=True)
    with pytest.raises(ValueError):
        _check_float(-0.1, "f", min_val=0.0, strict_min=False)
    with pytest.raises(ValueError):
        _check_float(6.0, "f", max_val=5.0)

    assert _check_bool(True, "b") is True
    with pytest.raises(ValueError):
        _check_bool(1, "b")

    assert _effective_vocab_chunk(10, 1) == 1
    assert _effective_vocab_chunk(10, 8) == 7
    assert _effective_vocab_chunk(4, 8) == 4

    assert _assert_strict_rfc8259_json({"a": 1}) == '{"a": 1}'
    with pytest.raises(ValueError):
        _assert_strict_rfc8259_json({"a": float("nan")})
    out_p = tmp_path / "sub" / "test.json"
    _save_json_atomic(out_p, {"ok": True})
    assert json.loads(out_p.read_text(encoding="utf-8")) == {"ok": True}

    # _select_live_cuda_dtype branches (B1: CPU fails closed!)
    with pytest.raises(RuntimeError):
        _select_live_cuda_dtype(torch.device("cpu"))
    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", None)
    assert _select_live_cuda_dtype(cuda_dev) == torch.float16

    def _boom(_dev: Any) -> tuple[int, int]:
        raise RuntimeError("no cuda")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _boom)
    assert _select_live_cuda_dtype(cuda_dev) == torch.float16

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 5))
    assert _select_live_cuda_dtype(cuda_dev) == torch.float16

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
    assert _select_live_cuda_dtype(cuda_dev) == torch.bfloat16

    def _no_kw_bf16() -> bool:
        return True

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _no_kw_bf16)
    assert _select_live_cuda_dtype(cuda_dev) == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: False)
    assert _select_live_cuda_dtype(cuda_dev) == torch.float16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", None)
    assert _select_live_cuda_dtype(cuda_dev) == torch.float16

    cfg = MinimaxVocabConfigV80(jacobi_sweeps=8, hedge_eta=0.2, output_fisher_mode="diag")
    cfg.validate(vocab_size=16)
    with pytest.raises(ValueError):
        MinimaxVocabConfigV80(output_fisher_mode="invalid").validate()


# =============================================================================
# 2. ledger.py
# =============================================================================


def test_ledger_plans_and_catalog() -> None:
    assert cluster_storage_params_v80(10, 10, 4, 0, input_mean=True) == 44
    assert cluster_storage_params_v80(10, 10, 4, 0, input_mean=False) == 40
    with pytest.raises(ValueError):
        cluster_storage_params_v80(10, 10, 4, 1)
    with pytest.raises(ValueError):
        cluster_storage_params_v80(10, 2, 4, 5)
    with pytest.raises(ValueError):
        cluster_storage_params_v80(10, 2, 4, 2, residual_rank=5)
    assert (
        cluster_storage_params_v80(
            10, 2, 4, 2, residual_rank=1, tail_bias=True, tail_scale=True, input_mean=True
        )
        > 0
    )
    assert (
        cluster_storage_params_v80(
            10, 2, 4, 0, residual_rank=0, tail_bias=False, tail_scale=False, input_mean=False
        )
        == 8
    )
    assert pooled_vs_multi_subspace_param_gap_v80(6, 100, 16) == 6 * 5 * 100 * 16

    ledgers = build_qwen35_0p8b_reference_ledgers_v80()
    assert ledgers["M1"].to_architecture_dict()["total_params"] == 601_662_784
    assert ledgers["M2"].residual_params == 3_547_136

    # Shared-tail-basis plan properties
    sh_plan = StratifiedVocabPlanV80(
        name="sh", vocab_size=12, hidden_size=4, cluster_names=("h", "t1", "t2"),
        cluster_sizes=(4, 4, 4), head_sizes=(4, 0, 0), tied_ranks=(0, 3, 2), residual_ranks=(0, 1, 0),
        tail_bias=True, tail_scale=True, input_mean=True, shared_tail_basis=True,
    )
    sh_plan.validate()
    assert sh_plan.shared_basis_rank == 3
    assert sh_plan.to_architecture_dict()["shared_basis_rank"] == 3
    assert sh_plan.vocab_params > 0

    sh_no_opt = StratifiedVocabPlanV80(
        name="sh0", vocab_size=8, hidden_size=4, cluster_names=("t1",),
        cluster_sizes=(8,), head_sizes=(0,), tied_ranks=(2,), residual_ranks=(0,),
        tail_bias=False, tail_scale=False, input_mean=False, shared_tail_basis=True,
    )
    sh_no_opt.validate()
    assert sh_no_opt.vocab_params == 8 * 2 + 4 * 2

    # Plan validation errors
    with pytest.raises(ValueError):
        StratifiedVocabPlanV80("e", 4, 2, (), (), (), (), ()).validate()
    with pytest.raises(ValueError):
        StratifiedVocabPlanV80("e", 4, 2, ("a",), (4,), (1, 1), (0,), (0,)).validate()
    with pytest.raises(ValueError):
        StratifiedVocabPlanV80("e", 5, 2, ("a",), (4,), (1,), (0,), (0,)).validate()
    with pytest.raises(ValueError):
        StratifiedVocabPlanV80("e", 4, 8, ("a",), (4,), (0,), (4,), (0,)).validate()
    with pytest.raises(ValueError):
        StratifiedVocabPlanV80(
            "e", 4, 4, ("a",), (4,), (4,), (0,), (0,), fixed_core_params=10, max_total_params=20
        ).validate()

    # Dynamic cluster plan branches
    with pytest.raises(ValueError):
        build_dynamic_cluster_plan_v80(
            name="x", cluster_sizes=(8, 8), hidden_size=4, max_vocab_params=100,
            cluster_names=("a", "b"), fixed_core_params=50, max_total_params=50,
        )
    with pytest.raises(ValueError):
        build_dynamic_cluster_plan_v80(
            name="x", cluster_sizes=(8,), hidden_size=4, max_vocab_params=100, cluster_names=("a", "b")
        )
    with pytest.raises(ValueError):
        build_dynamic_cluster_plan_v80(
            name="x", cluster_sizes=(0, 0), hidden_size=4, max_vocab_params=100, cluster_names=("a", "b")
        )
    with pytest.raises(ValueError):
        build_dynamic_cluster_plan_v80(
            name="x", cluster_sizes=(10, 10), hidden_size=8, max_vocab_params=10,
            cluster_names=("a", "b"), min_head_floor_frac=0.2,
        )

    # Surplus scaling + residual shrink + empty tail cluster
    p_tight = build_dynamic_cluster_plan_v80(
        name="tight", cluster_sizes=(20, 20, 0), hidden_size=4, max_vocab_params=70,
        cluster_names=("a", "b", "c"), head_frac=0.5, min_head_floor_frac=0.1, residual_rank_per_cluster=4, rank_step=2,
    )
    assert p_tight.vocab_params <= 70

    # d % 64 == 0 alignment branch + M3 catalog (align64 True & False)
    p64 = build_dynamic_cluster_plan_v80(
        name="p64", cluster_sizes=(2000, 130, 64), hidden_size=64, max_vocab_params=250_000,
        cluster_names=("a", "b", "c"), head_frac=0.3, min_head_floor_frac=0.05, rank_step=16,
    )
    cat64 = _build_m3_discrete_catalog_v80(p64, allow_residual_rank=8, rank_delta=16, vary_heads=True)
    assert len(cat64) == 3

    # Non-align64 catalog with vary_heads True/False, t_c==0 cluster, floor checks, allow_residual_rank=0
    p_small = StratifiedVocabPlanV80(
        name="ps", vocab_size=24, hidden_size=8, cluster_names=("a", "b", "c"),
        cluster_sizes=(8, 8, 8), head_sizes=(8, 4, 2), tied_ranks=(0, 2, 4), residual_ranks=(0, 0, 0),
    )
    cat_s = _build_m3_discrete_catalog_v80(
        p_small, allow_residual_rank=2, rank_delta=2, min_head_floors=(4, 2, 1), vary_heads=True
    )
    assert cat_s[0] == [(8, 0, 0)]
    cat_no_u = _build_m3_discrete_catalog_v80(p_small, allow_residual_rank=0, rank_delta=2, vary_heads=False)
    assert all(u == 0 for row in cat_no_u for _, _, u in row)
    with pytest.raises(ValueError):
        _build_m3_discrete_catalog_v80(p_small, min_head_floors=(1,))
    with pytest.raises(ValueError):
        _build_m3_discrete_catalog_v80(p_small, min_head_floors=(8, 5, 1))
    # Trigger tc_i == 0 inside h_cands loop (n_c=6, h_c=5 -> h_step=1 -> h_c+h_step == n_c!)
    p_edge = StratifiedVocabPlanV80(
        name="pe", vocab_size=6, hidden_size=4, cluster_names=("a",),
        cluster_sizes=(6,), head_sizes=(5,), tied_ranks=(1,), residual_ranks=(0,),
    )
    cat_edge = _build_m3_discrete_catalog_v80(p_edge, allow_residual_rank=1, rank_delta=1, vary_heads=True)
    assert (6, 0, 0) in cat_edge[0]
    # Trigger align64 with (tc_i + d) % 64 != 0
    p_unaligned64 = StratifiedVocabPlanV80(
        name="pu64", vocab_size=200, hidden_size=64, cluster_names=("a", "b"),
        cluster_sizes=(100, 100), head_sizes=(10, 10), tied_ranks=(16, 16), residual_ranks=(0, 0),
    )
    cat_u64 = _build_m3_discrete_catalog_v80(p_unaligned64, allow_residual_rank=0, rank_delta=16, vary_heads=False)
    assert len(cat_u64) == 2


# =============================================================================
# 3. taxonomy.py
# =============================================================================


def test_taxonomy_classifier_and_builder() -> None:
    assert _classify_codepoint_script_v80(0x0010) == "neutral"
    assert _classify_codepoint_script_v80(ord("A")) == "latin_ascii"
    assert _classify_codepoint_script_v80(ord("é")) == "latin_ext"
    assert _classify_codepoint_script_v80(ord("α")) == "greek"
    assert _classify_codepoint_script_v80(ord("Д")) == "cyrillic"
    assert _classify_codepoint_script_v80(ord("ا")) == "arabic"
    assert _classify_codepoint_script_v80(ord("א")) == "hebrew"
    assert _classify_codepoint_script_v80(ord("अ")) == "devanagari"
    assert _classify_codepoint_script_v80(ord("অ")) == "indic_other"
    assert _classify_codepoint_script_v80(0x4E00) == "cjk"

    assert _is_code_math_json_token_v80("") is False
    assert _is_code_math_json_token_v80(" ") is False
    assert _is_code_math_json_token_v80("  ") is True
    assert _is_code_math_json_token_v80("\n") is True
    assert _is_code_math_json_token_v80("café") is False
    assert _is_code_math_json_token_v80("def") is True
    assert _is_code_math_json_token_v80("a+b") is True
    assert _is_code_math_json_token_v80("12345") is True
    assert _is_code_math_json_token_v80("foo_bar") is True
    assert _is_code_math_json_token_v80("camelCase") is True
    assert _is_code_math_json_token_v80("hello") is False

    assert classify_token_string_v80("hello") == (0, 0, False)
    assert classify_token_string_v80("def") == (1, 0, False)
    assert classify_token_string_v80("+++") == (1, 5, False)
    assert classify_token_string_v80(" ") == (5, 5, False)
    assert classify_token_string_v80("中文") == (2, 1, False)
    assert classify_token_string_v80("Привет") == (3, 2, False)
    assert classify_token_string_v80("αβ") == (3, 5, False)
    assert classify_token_string_v80("مرحبا") == (4, 3, False)
    assert classify_token_string_v80("नमस्ते") == (4, 4, False)
    assert classify_token_string_v80("a中") == (2, 0, True)
    assert classify_token_string_v80("x", is_special=True) == (5, 5, False)
    assert classify_token_string_v80("a\ufffd") == (5, 5, False)

    # Validation errors on build_vocab_taxonomy_v80
    with pytest.raises(ValueError):
        build_vocab_taxonomy_v80(4)
    with pytest.raises(ValueError):
        build_vocab_taxonomy_v80(4, token_strings=["a", "b"])
    with pytest.raises(ValueError):
        build_vocab_taxonomy_v80(4, token_strings=["a", "b", "c", "d"], reference_counts=[1.0, 2.0])
    with pytest.raises(ValueError):
        build_vocab_taxonomy_v80(4, token_strings=["a", "b", "c", "d"], reference_counts=[1.0, -1.0, 1.0, 1.0])

    # Tokenizer decode branches (normal, TypeError fallback, general Exception fallback, all_special_ids)
    class _TokA:
        all_special_ids = [0, 99]

        def decode(
            self, ids: list[int], skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False
        ) -> str:
            i = ids[0]
            if i == 1:
                raise RuntimeError("decode fail")
            return ["<bos>", "", "<0x0A>", "<0xZZ>", "hello", "中"][i]

    class _TokB:
        all_special_ids = ()

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return ["hello", "world"][ids[0]]

    t_a = build_vocab_taxonomy_v80(6, tokenizer=_TokA(), reference_counts=[6, 5, 4, 3, 2, 1])
    t_a.validate_dtypes()
    assert bool(t_a.is_special[0].item()) is True
    assert bool(t_a.is_byte_fallback[1].item()) is True
    assert bool(t_a.is_byte_fallback[2].item()) is True
    assert bool(t_a.is_byte_fallback[3].item()) is False
    assert t_a.to("cpu").vocab_size == 6
    assert len(_compute_taxonomy_sha256_v80(6, t_a.cluster_names, t_a.cluster_token_ids)) == 64

    t_b = build_vocab_taxonomy_v80(2, tokenizer=_TokB())
    assert t_b.vocab_size == 2

    # validate_dtypes error branches
    bad_t = VocabTaxonomyV80(**{**t_b.__dict__, "script_id": t_b.script_id.float()})
    with pytest.raises(ValueError):
        bad_t.validate_dtypes()
    bad_t2 = VocabTaxonomyV80(**{**t_b.__dict__, "is_special": t_b.is_special.long()})
    with pytest.raises(ValueError):
        bad_t2.validate_dtypes()
    bad_t3 = VocabTaxonomyV80(**{**t_b.__dict__, "cluster_token_ids": tuple(x.float() for x in t_b.cluster_token_ids)})
    with pytest.raises(ValueError):
        bad_t3.validate_dtypes()


# =============================================================================
# 4. vocab_module.py
# =============================================================================


def test_vocab_module_paths_and_errors() -> None:
    plan = StratifiedVocabPlanV80(
        name="vm", vocab_size=10, hidden_size=4, cluster_names=("c0", "c1", "c2"),
        cluster_sizes=(4, 4, 2), head_sizes=(2, 0, 2), tied_ranks=(2, 0, 0), residual_ranks=(1, 1, 0),
        tail_bias=True, tail_scale=True, input_mean=True, shared_tail_basis=False,
    )
    h_ids = [torch.tensor([0, 1]), torch.empty(0, dtype=torch.int64), torch.tensor([8, 9])]
    t_ids = [torch.tensor([2, 3]), torch.tensor([4, 5, 6, 7]), torch.empty(0, dtype=torch.int64)]
    voc = StratifiedMultiSubspaceVocabV80(plan, h_ids, t_ids, dtype=torch.float64)
    assert voc.parameter_count() == plan.vocab_params
    assert bool(voc.verify_deployed_parameters_finite_device(row_tile_size=1).item()) is True

    # Construction validation errors
    with pytest.raises(ValueError):
        StratifiedMultiSubspaceVocabV80(plan, h_ids[:1], t_ids)
    with pytest.raises(ValueError):
        StratifiedMultiSubspaceVocabV80(plan, [x.float() for x in h_ids], t_ids)
    with pytest.raises(ValueError):
        StratifiedMultiSubspaceVocabV80(plan, [torch.tensor([0]), h_ids[1], h_ids[2]], t_ids)

    # Wrappers
    ew = voc.as_input_embedding_wrapper()
    out_e = ew(torch.tensor([[0, 2, 4, 8]]))
    assert out_e.shape == (1, 4, 4)
    assert voc.forward_embed(torch.empty((0,), dtype=torch.int64)).shape == (0, 4)
    with pytest.raises(ValueError):
        voc.forward_embed(torch.tensor([0.0]))
    with pytest.raises(IndexError):
        voc.forward_embed(torch.tensor([99]))

    hw = voc.as_lm_head_wrapper(vocab_chunk_size=3)
    with pytest.raises(RuntimeError):
        hw(torch.zeros((2, 4), dtype=torch.float64))
    tiles = list(hw.iter_output_logit_tiles(torch.randn((2, 4), dtype=torch.float64)))
    assert sum(int(ids.numel()) for ids, _ in tiles) == 10
    tiles2 = list(hw.iter_output_logit_tiles(torch.randn((2, 4), dtype=torch.float64), vocab_chunk_size=4))
    assert sum(int(ids.numel()) for ids, _ in tiles2) == 10
    with pytest.raises(ValueError):
        list(voc.iter_output_logit_tiles(torch.zeros((2, 3), dtype=torch.float64)))

    # Dense vs stratified tile iterator
    w_d = torch.randn((10, 4), dtype=torch.float64)
    b_d = torch.randn((10,), dtype=torch.float64)
    d_tiles = list(
        _iter_dense_or_stratified_tiles(
            w_d, torch.randn((2, 4), dtype=torch.float64), vocab_size=10, vocab_chunk_size=3, bias=b_d
        )
    )
    assert sum(int(ids.numel()) for ids, _ in d_tiles) == 10
    s_tiles = list(
        _iter_dense_or_stratified_tiles(
            voc, torch.randn((2, 4), dtype=torch.float64), vocab_size=10, vocab_chunk_size=3
        )
    )
    assert sum(int(ids.numel()) for ids, _ in s_tiles) == 10

    # Mutated head_ids length breaks verify_live_routing_bijective_device
    voc.head_ids_0 = torch.tensor([0], dtype=torch.int64)
    assert bool(voc.verify_live_routing_bijective_device().item()) is False


# =============================================================================
# 5. stats_svd.py & dp_hedge.py
# =============================================================================


def test_stats_svd_and_dp_hedge() -> None:
    st = StreamedMultiDomainStatsV80(2, 8, 4)
    assert st.domain_names == ("domain_0", "domain_1")
    with pytest.raises(ValueError):
        StreamedMultiDomainStatsV80(2, 8, 4, domain_names=("only_one",))

    w = torch.randn((8, 4), dtype=torch.float64)
    b = torch.randn((8,), dtype=torch.float64)
    h = torch.randn((6, 4), dtype=torch.float64)
    y = torch.randint(0, 8, (6,), dtype=torch.int64)
    vm = torch.tensor([True, True, False, True, True, False])
    st.update_domain_batch(0, h, y, w, lm_head_bias=b, valid_mask=vm, vocab_chunk_size=3, context_chunk_size=4)
    rw_diag = st.domain_row_weights_f64(output_fisher_mode="diag")
    assert bool(rw_diag["ok"].item()) is False  # domain 1 has 0 tokens
    st.update_domain_batch(1, h, y, w, input_ids=y, vocab_chunk_size=3, context_chunk_size=4)
    assert bool(st.domain_row_weights_f64(output_fisher_mode="upper")["ok"].item()) is True
    assert st.domain_hidden_second_moments_f64().shape == (2, 4, 4)

    # Validation errors on update_domain_batch
    with pytest.raises(ValueError):
        st.update_domain_batch(0, torch.zeros((6, 3)), y, w)
    with pytest.raises(ValueError):
        st.update_domain_batch(0, h, y.float(), w)
    with pytest.raises(ValueError):
        st.update_domain_batch(0, h, y, w, input_ids=y.float())
    with pytest.raises(ValueError):
        st.update_domain_batch(0, h, y, torch.zeros((7, 4)))
    with pytest.raises(ValueError):
        st.update_domain_batch(0, h, y, w, lm_head_bias=torch.zeros((7,)))
    with pytest.raises(ValueError):
        st.update_domain_batch(0, h, y, w, valid_mask=torch.ones((5,), dtype=torch.bool))

    # SPD metric & SVD & residuals & spectral diagnostics
    r0, ri0, ok0 = device_spd_metric_factors_f64(torch.zeros((0, 0), dtype=torch.float64))
    assert bool(ok0.item()) and r0.shape == (0, 0) and ri0.shape == (0, 0)
    r4, ri4, ok4 = device_spd_metric_factors_f64(torch.eye(4, dtype=torch.float64), reg=1e-4, n_sweeps=6)
    assert bool(ok4.item())
    svd_empty = fit_cluster_weighted_svd_v80(torch.zeros((0, 4), dtype=torch.float64), torch.zeros((0,)), r4, ri4, 2)
    assert bool(svd_empty["ok"].item()) and svd_empty["u"].shape == (0, 2)
    res_zero = fit_cluster_semitied_residuals_v80(
        torch.randn((6, 4), dtype=torch.float64), torch.zeros((6, 2)), torch.zeros((4, 2)),
        torch.ones((6,)), r4, ri4, 0,
    )
    assert bool(res_zero["ok"].item())
    res_nz = fit_cluster_semitied_residuals_v80(
        torch.randn((6, 4), dtype=torch.float64), torch.randn((6, 2), dtype=torch.float64),
        torch.randn((4, 2), dtype=torch.float64), torch.ones((6,), dtype=torch.float64), r4, ri4, 2, row_tile_size=3,
    )
    assert bool(res_nz["ok"].item())
    spec_single = compute_spectral_heterogeneity_diagnostics_v80(
        [torch.eye(4, dtype=torch.float64)], [torch.ones(4)], 2
    )
    assert spec_single["mean_off_diagonal_overlap"] == 1.0
    spec_two = compute_spectral_heterogeneity_diagnostics_v80(
        [torch.eye(4, dtype=torch.float64), torch.eye(4, dtype=torch.float64)], [torch.ones(4), torch.ones(4)], 2
    )
    assert abs(spec_two["mean_off_diagonal_overlap"] - 1.0) < 1e-12

    # dp_hedge.py
    red_rag = reduce_exact_integer_budget_v80([[10, 20], [10]], [[True, False], [True]], 20)
    assert red_rag.gcd_quantum == 1 and red_rag.cap_bins == 0
    for bad_fn in (
        lambda: reduce_exact_integer_budget_v80([], [], 10),
        lambda: reduce_exact_integer_budget_v80([[]], [[]], 10),
        lambda: reduce_exact_integer_budget_v80([[10]], [[True, False]], 10),
        lambda: reduce_exact_integer_budget_v80([[10]], [[False]], 10),
        lambda: reduce_exact_integer_budget_v80([[10], [10]], [[True], [True]], 15),
        lambda: reduce_exact_integer_budget_v80([[0, 1], [0, 1]], [[True, True], [True, True]], 50, max_bins=5),
    ):
        with pytest.raises(ValueError):
            bad_fn()

    dp_out = solve_exact_bellman_dp_device_v80(
        torch.tensor([[1.0, 0.5]]), torch.tensor([[0, 1]]), torch.tensor([[True, True]]), 1
    )
    assert bool(dp_out["ok"].item())
    lw_nxt, ok_h = hedge_update_log_weights_v80(torch.zeros((2,)), torch.tensor([1.0, 2.0]), 0.1)
    assert bool(ok_h.item()) and lw_nxt.shape == (2,)
    ev_j, _, ok_j, _, _ = _verified_jacobi_eigh_f64(torch.eye(3, dtype=torch.float64))
    assert bool(ok_j.item()) and ev_j.shape == (3,)

    # _normalize_domain_weights_f64 & _check_deployed_tail_embed_finite_v80
    w_n, ok_n = _normalize_domain_weights_f64(None, 3, torch.device("cpu"))
    assert bool(ok_n.item()) and abs(float(w_n.sum().item()) - 1.0) < 1e-12
    with pytest.raises(ValueError):
        _normalize_domain_weights_f64(torch.ones(2), 3, torch.device("cpu"))
    _, ok_zero = _normalize_domain_weights_f64(torch.zeros(2), 2, torch.device("cpu"))
    assert bool(ok_zero.item()) is False
    assert bool(_check_deployed_tail_embed_finite_v80(torch.zeros((0, 2)), torch.zeros((4, 2)), 2).item()) is True
    assert bool(_check_deployed_tail_embed_finite_v80(torch.zeros((4, 0)), torch.zeros((4, 0)), 2).item()) is True


# =============================================================================
# 6. compiler.py, minimax_hedge.py & tail_bias.py
# =============================================================================


def test_compiler_minimax_hedge_and_tail_bias() -> None:
    _, tax, w, stats, cfg = _make_small_setup(v_size=48, d_hid=8)

    # 1. Shared tail basis WITH residual, tail_scale, input_mean, empty tail cluster, and r_c=0 cluster!
    plan_sh = StratifiedVocabPlanV80(
        name="sh_full", vocab_size=48, hidden_size=8, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=tax.cluster_sizes, head_sizes=(8, 0, 2, 0, 0, 0),
        tied_ranks=(0, 4, 2, 0, 2, 2), residual_ranks=(0, 1, 0, 1, 0, 0),
        tail_bias=True, tail_scale=True, input_mean=True, shared_tail_basis=True,
    )
    comp_sh = compile_stratified_vocab_from_plan_v80(
        w, tax, stats, plan_sh,
        MinimaxVocabConfigV80(vocab_chunk_size=12, context_chunk_size=6, output_fisher_mode="diag"),
        deploy_dtype=torch.float64, preserve_cluster_order=True,
    )
    assert bool(comp_sh["ok"].item())

    # Shared tail basis with r_max == 0 (all heads or all rank 0)
    plan_sh0 = StratifiedVocabPlanV80(
        name="sh_r0", vocab_size=48, hidden_size=8, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=tax.cluster_sizes, head_sizes=tax.cluster_sizes,
        tied_ranks=(0, 0, 0, 0, 0, 0), residual_ranks=(0, 0, 0, 0, 0, 0),
        tail_bias=False, tail_scale=False, input_mean=False, shared_tail_basis=True,
    )
    comp_sh0 = compile_stratified_vocab_from_plan_v80(w, tax, stats, plan_sh0, cfg, deploy_dtype=torch.float64)
    assert bool(comp_sh0["ok"].item())

    # Independent bases with residual, tail_scale, input_mean, empty tail, empty head
    plan_ind = StratifiedVocabPlanV80(
        name="ind_full", vocab_size=48, hidden_size=8, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=tax.cluster_sizes, head_sizes=(8, 0, 2, 2, 2, 2),
        tied_ranks=(0, 3, 2, 2, 2, 2), residual_ranks=(0, 1, 0, 1, 0, 0),
        tail_bias=True, tail_scale=True, input_mean=True, shared_tail_basis=False,
    )
    comp_ind = compile_stratified_vocab_from_plan_v80(w, tax, stats, plan_ind, cfg, deploy_dtype=torch.float64)
    assert bool(comp_ind["ok"].item())

    # Mismatched cluster sizes raises
    bad_plan = StratifiedVocabPlanV80(
        name="bad", vocab_size=48, hidden_size=8, cluster_names=("all",),
        cluster_sizes=(48,), head_sizes=(8,), tied_ranks=(2,), residual_ranks=(0,),
    )
    with pytest.raises(ValueError):
        compile_stratified_vocab_from_plan_v80(w, tax, stats, bad_plan, cfg)

    # 2. Minimax Hedge compiler: explicit eta, diag fisher, floor/rank filtering, t_c==0 & r_c==0 & u_c>0, empty cluster
    cat_mix = [
        [(8, 0, 0), (2, 0, 0), (2, 2, 0), (2, 2, 1), (0, 2, 0), (2, 99, 0)],
        [(2, 2, 0), (2, 2, 1)],
        [(2, 2, 0), (2, 3, 0)],
        [(2, 2, 0), (2, 3, 0)],
        [(2, 2, 0), (2, 3, 0)],
        [(2, 2, 0), (2, 3, 0)],
    ]
    cfg_eta = MinimaxVocabConfigV80(
        vocab_chunk_size=12, context_chunk_size=6, hedge_rounds=3, hedge_eta=0.5,
        output_fisher_mode="diag", jacobi_sweeps=6,
    )
    mh_res = run_minimax_hedge_compiler_v80(
        w, tax, stats, cat_mix, 400, cfg_eta,
        min_head_floors=(1, 1, 1, 1, 1, 1), fixed_core_params=10, max_total_params=500, deploy_dtype=torch.float64,
    )
    assert bool(mh_res["ok"].item())

    # Validation errors on run_minimax_hedge_compiler_v80
    with pytest.raises(ValueError):
        run_minimax_hedge_compiler_v80(w, tax, stats, cat_mix[:2], 400, cfg)
    with pytest.raises(ValueError):
        run_minimax_hedge_compiler_v80(w, tax, stats, cat_mix, 400, cfg, fixed_core_params=500, max_total_params=500)
    with pytest.raises(ValueError):
        run_minimax_hedge_compiler_v80(w, tax, stats, cat_mix, 400, cfg, min_head_floors=(1,))

    # Fail-closed NaN teacher_weight -> final_ok_b == False & opt_report returns None fields
    w_nan = w.clone()
    w_nan[0, 0] = float("nan")
    mh_fail = run_minimax_hedge_compiler_v80(w_nan, tax, stats, cat_mix, 400, cfg, deploy_dtype=torch.float64)
    assert bool(mh_fail["ok"].item()) is False and mh_fail["optimization"]["eta"] is None

    # Empty cluster (n_c == 0) in taxonomy
    tax_empty = build_vocab_taxonomy_v80(12, token_strings=[f"word{i}" for i in range(12)], device="cpu")
    w12 = torch.randn((12, 4), dtype=torch.float64)
    st12 = StreamedMultiDomainStatsV80(2, 12, 4, device="cpu")
    for di in range(2):
        st12.update_domain_batch(
            di, torch.randn((6, 4), dtype=torch.float64), torch.arange(6), w12,
            vocab_chunk_size=4, context_chunk_size=4,
        )
    cat12 = [[(0, 2, 0), (2, 1, 0)]] + [[(0, 0, 0)] for _ in range(5)]
    mh12 = run_minimax_hedge_compiler_v80(
        w12, tax_empty, st12, cat12, 200,
        MinimaxVocabConfigV80(vocab_chunk_size=4, context_chunk_size=4, hedge_rounds=2),
        deploy_dtype=torch.float64, sync_report=False,
    )
    assert bool(mh12["device_summary"]["ok"].item())

    # 3. tail_bias.py branches
    voc = comp_ind["vocab"]
    hs = [[torch.randn((6, 8), dtype=torch.float64)] for _ in range(2)]
    tb_b = torch.randn((48,), dtype=torch.float64) * 0.1
    with pytest.raises(ValueError):
        fit_tail_marginal_bias_minimax_v80(voc, w, [], cfg)
    r_tb = fit_tail_marginal_bias_minimax_v80(voc, w, hs, cfg, teacher_bias=tb_b, gate_on_worst_domain=False)
    assert bool(r_tb["ok"].item()) and bool(r_tb["accepted"].item())
    # Empty domain batch -> n_d == 0 -> ok == False
    r_empty = fit_tail_marginal_bias_minimax_v80(voc, w, [[], hs[1]], cfg)
    assert bool(r_empty["ok"].item()) is False
    # tail_bias=False early exit
    r_nob = fit_tail_marginal_bias_minimax_v80(comp_sh0["vocab"], w, hs, cfg)
    assert bool(r_nob["accepted"].item()) is False
    # Exception during eval AND during final commit restores backups
    orig_copy = torch.Tensor.copy_
    c1_ptr = voc.tail_bias[1].data_ptr()
    orig_b1 = voc.tail_bias[1].clone()
    calls = {"n": 0}

    def _fault_restore(self_t: torch.Tensor, src_t: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
        if self_t.data_ptr() == c1_ptr:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected_restore_fault")
        return orig_copy(self_t, src_t, non_blocking=non_blocking)

    torch.Tensor.copy_ = _fault_restore  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="injected_restore_fault"):
            fit_tail_marginal_bias_minimax_v80(voc, w, hs, cfg)
    finally:
        torch.Tensor.copy_ = orig_copy  # type: ignore[method-assign]
    assert torch.equal(voc.tail_bias[1], orig_b1)

    calls["n"] = 0

    def _fault_commit(self_t: torch.Tensor, src_t: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
        if self_t.data_ptr() == c1_ptr:
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("injected_commit_fault")
        return orig_copy(self_t, src_t, non_blocking=non_blocking)

    torch.Tensor.copy_ = _fault_commit  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="injected_commit_fault"):
            fit_tail_marginal_bias_minimax_v80(voc, w, hs, cfg)
    finally:
        torch.Tensor.copy_ = orig_copy  # type: ignore[method-assign]
    assert torch.equal(voc.tail_bias[1], orig_b1)


# =============================================================================
# 7. bregman_eval.py & four_arm_gates.py
# =============================================================================


def test_bregman_eval_and_four_arm_gates() -> None:
    _, tax, w, _, cfg = _make_small_setup(v_size=48, d_hid=8)
    h = torch.randn((8, 8), dtype=torch.float64)
    y = torch.randint(0, 48, (8,), dtype=torch.int64)
    vm = torch.tensor([True, True, True, False, True, True, True, True])
    res = evaluate_streamed_bregman_decomposition_v80(
        w, w, [h], [h], [y], tax, cfg,
        teacher_bias=torch.zeros(48, dtype=torch.float64),
        student_bias=torch.zeros(48, dtype=torch.float64),
        valid_mask_batches=[vm],
        sync_report=True,
    )
    assert res["decomposition_verified"] is True and res["scored_tokens"] == 7

    # Validation errors on evaluate_streamed_bregman_decomposition_v80
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(w, w, [], [], [], tax, cfg)
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(w, w, [h], [h], [y], tax, cfg, valid_mask_batches=[])
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(w[:40], w, [h], [h], [y], tax, cfg)
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(w, w[:40], [h], [h], [y], tax, cfg)
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(w, w, [h], [h], [y.float()], tax, cfg)
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(w, w, [h], [h[:4]], [y], tax, cfg)

    # Mismatched StratifiedMultiSubspaceVocabV80 vocab_size
    small_pl = StratifiedVocabPlanV80("s", 6, 8, ("c0",), (6,), (6,), (0,), (0,))
    small_voc = StratifiedMultiSubspaceVocabV80(
        small_pl, [torch.arange(6)], [torch.empty(0, dtype=torch.int64)], dtype=torch.float64
    )
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(w, small_voc, [h], [h], [y], tax, cfg)

    # Malformed taxonomy map size -> maps_sized=False -> decomposition_verified=False
    bad_tax = VocabTaxonomyV80(**{**tax.__dict__, "script_id": tax.script_id[:4]})
    res_bad_map = evaluate_streamed_bregman_decomposition_v80(w, w, [h], [h], [y], bad_tax, cfg, sync_report=False)
    assert bool(res_bad_map["decomposition_verified"].item()) is False

    # Backbone unwrapping & embed/head ref variants
    class _VlmLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)

        def forward(
            self, input_ids: torch.Tensor, use_cache: bool = False, return_dict: bool = True
        ) -> tuple[torch.Tensor]:
            return (self.embed_tokens(input_ids),)

    class _VlmInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _VlmLM()

    class _VlmWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _VlmInner()
            self.lm_head = nn.Linear(4, 8, bias=False)

    class _CausalInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, return_dict: bool = True) -> Any:
            return types.SimpleNamespace(last_hidden_state=self.embed_tokens(input_ids))

    class _CausalWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _CausalInner()
            self.lm_head = nn.Linear(4, 8, bias=False)

    class _TokEmbWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(8, 4)
            self.lm_head = nn.Linear(4, 8, bias=False)

    class _NoEmbed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 8)

    class _NoHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)

    vlm = _VlmWrap()
    assert _unwrap_lm_backbone_v80(vlm) is vlm.model.language_model
    assert _forward_final_hidden_v80(vlm, torch.tensor([[0, 1]])).shape == (1, 2, 4)
    cw = _CausalWrap()
    assert _unwrap_lm_backbone_v80(cw) is cw.model
    assert _forward_final_hidden_v80(cw, torch.tensor([[0, 1]])).shape == (1, 2, 4)
    assert _get_embed_and_head_refs_v80(_TokEmbWrap())[1] == "tok_emb"
    with pytest.raises(AttributeError):
        _get_embed_and_head_refs_v80(_NoEmbed())
    with pytest.raises(AttributeError):
        _get_embed_and_head_refs_v80(_NoHead())

    # 4-arm error paths
    t_mod = _MiniTiedTransformerV80(48, 8, device=torch.device("cpu"), dtype=torch.float64)
    pl48 = StratifiedVocabPlanV80("p48", 48, 8, CANONICAL_CLUSTERS_V80, tax.cluster_sizes, (2,) * 6, (2,) * 6, (0,) * 6)
    voc48 = StratifiedMultiSubspaceVocabV80(
        pl48,
        [ids[:2] for ids in tax.cluster_token_ids],
        [ids[2:] for ids in tax.cluster_token_ids],
        dtype=torch.float64,
    )
    with pytest.raises(ValueError):
        evaluate_four_arm_vocab_swap_v80(t_mod, t_mod, voc48, {"prose": [torch.zeros((1, 4))]}, tax, cfg)
    with pytest.raises(ValueError):
        evaluate_four_arm_vocab_swap_v80(
            t_mod, t_mod, voc48, {"prose": [torch.zeros((1, 1), dtype=torch.int64)]}, tax, cfg
        )

    # Gap #1 acceptance gates: all edge & error branches
    dom_ok = {
        d: {
            "excess_nll": 0.01, "forward_kl": 0.01, "teacher_nll": 2.0,
            "student_nll": 2.01, "scored_tokens": 10, "decomposition_verified": True,
        }
        for d in CANONICAL_DOMAINS_V80
    }
    g_prov = check_gap1_acceptance_gates_v80(
        total_params=100, max_total_params=100, vocab_params=50, max_vocab_params=50, domain_reports=dom_ok,
    )
    assert g_prov["overall_pass"] is None and g_prov["downstream_certification_level"] == "not_supplied"
    g_full = check_gap1_acceptance_gates_v80(
        total_params=100, max_total_params=100, domain_reports=dom_ok,
        four_arm_verified=True, downstream_teacher_acc=0.80, downstream_student_acc=0.795,
        downstream_protocol_verified=True, gpu_purity_verified=True,
    )
    assert g_full["overall_pass"] is True and g_full["full_experimental_protocol_certified"] is True
    g_bad_map = check_gap1_acceptance_gates_v80(
        total_params=100, max_total_params=100,
        domain_reports={"prose": "not_a_mapping"},  # type: ignore[dict-item]
    )
    assert g_bad_map["overall_pass"] is False
    dom_bad_tok = {d: dict(v) for d, v in dom_ok.items()}
    dom_bad_tok["prose"]["scored_tokens"] = 0
    dom_bad_tok["math"]["forward_kl"] = float("nan")
    dom_bad_tok["code"]["decomposition_verified"] = False
    assert check_gap1_acceptance_gates_v80(
        total_params=100, max_total_params=100, domain_reports=dom_bad_tok, four_arm_verified=False
    )["overall_pass"] is False
    for bad_kw in (
        {"compilation_verified": "yes"},
        {"four_arm_verified": 1},
        {"downstream_protocol_verified": "no"},
        {"gpu_purity_verified": 0},
        {"vocab_params": 10},
        {"downstream_teacher_correct": 1},
        {"downstream_teacher_acc": 0.5},
    ):
        with pytest.raises(ValueError):
            check_gap1_acceptance_gates_v80(total_params=100, max_total_params=100, domain_reports=dom_ok, **bad_kw)  # type: ignore[arg-type]


# =============================================================================
# 8. benchmark_utils.py, exp_arms.py & live_benchmark.py
# =============================================================================


def test_benchmark_utils_and_four_tier_plans() -> None:
    class _TokSimple:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) % 24 for ch in txt]

    batches, docs = _pack_domain_token_streams_with_doc_count_v80(
        _TokSimple(), ["", "   ", "abcdef", "ghijkl"], seq_len=4, target_scored_tokens=7
    )
    assert docs == 2 and _count_scored_tokens_v80(batches) == 7
    assert len(_pack_domain_token_streams_v80(_TokSimple(), ["abcdef"], seq_len=4, target_scored_tokens=3)) == 1
    assert _count_scored_tokens_v80([torch.zeros((4,), dtype=torch.int64)]) == 0

    m = _MiniTiedTransformerV80(24, 4, device=torch.device("cpu"), dtype=torch.float64)
    tot, vp, cp, tied = _measure_model_param_breakdown_v80(m)
    assert tied is True and tot == vp + cp

    # Audit with non-finite core tensor
    pl24 = StratifiedVocabPlanV80("p24", 24, 4, ("c0",), (24,), (4,), (2,), (0,))
    voc24 = StratifiedMultiSubspaceVocabV80(pl24, [torch.arange(4)], [torch.arange(4, 24)], dtype=torch.float64)
    with torch.no_grad():
        m.proj.weight[0, 0] = float("nan")
    aud = _audit_deployed_model_params_v80(m, voc24)
    assert aud["core_parameters_finite"] is False and aud["deployed_parameters_finite"] is False

    # 4-tier pooled plan branches: proportional, ultra-tight, rem_tail < 4, exact Qwen3.5-0.8B branch, errors
    tax24 = build_vocab_taxonomy_v80(24, token_strings=[f"w{i}" for i in range(24)])
    p4, t4 = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="p4", vocab_size=24, hidden_size=4, global_freq_order=list(range(24)),
        max_vocab_params=120, fixed_core_params=10, max_total_params=200,
        base_taxonomy=tax24, device=torch.device("cpu"),
    )
    assert p4.vocab_params <= 120 and t4.vocab_size == 24
    # Ultra-tight degrading t_mean, t_scale, t_bias
    p_ut, _ = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="ut", vocab_size=8, hidden_size=4, global_freq_order=list(range(8)),
        max_vocab_params=1, fixed_core_params=0, max_total_params=10,
        base_taxonomy=build_vocab_taxonomy_v80(8, token_strings=[f"w{i}" for i in range(8)]),
        device=torch.device("cpu"),
    )
    assert p_ut.tail_bias is False and p_ut.tail_scale is False and p_ut.input_mean is False
    # rem_tail < 4 branch (v=4, h0=1 -> rem_tail=3)
    p_sm, _ = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="sm", vocab_size=4, hidden_size=4, global_freq_order=[0, 1, 2, 3],
        max_vocab_params=50, fixed_core_params=0, max_total_params=50,
        base_taxonomy=build_vocab_taxonomy_v80(4, token_strings=["a", "b", "c", "d"]), device=torch.device("cpu"),
    )
    assert p_sm.shared_tail_basis is False
    # Exact Qwen3.5-0.8B 4-tier branch (lightweight dummy base_taxonomy)
    z1 = torch.zeros((1,), dtype=torch.int64)
    zb = torch.zeros((1,), dtype=torch.bool)
    q_tax_stub = VocabTaxonomyV80(
        vocab_size=QWEN35_0P8B_VOCAB_SIZE, n_clusters=1, cluster_names=("c0",), script_names=CANONICAL_SCRIPTS_V80,
        cluster_sizes=(QWEN35_0P8B_VOCAB_SIZE,), cluster_id=z1, script_id=z1, frequency_bin=z1, joint_group_id=z1,
        is_special=zb, is_byte_fallback=zb, is_mixed_script=zb, cluster_token_ids=(z1,), taxonomy_sha256="qstub",
    )
    p_q, _ = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="q35", vocab_size=QWEN35_0P8B_VOCAB_SIZE, hidden_size=QWEN35_0P8B_HIDDEN_SIZE,
        global_freq_order=list(range(QWEN35_0P8B_VOCAB_SIZE)),
        max_vocab_params=QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
        fixed_core_params=QWEN35_0P8B_CAND_A_CORE_PARAMS,
        max_total_params=QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
        base_taxonomy=q_tax_stub, device=torch.device("cpu"),
    )
    assert p_q.vocab_params == QWEN35_0P8B_CAND_A_VOCAB_PARAMS
    with pytest.raises(ValueError):
        build_four_tier_pooled_plan_and_taxonomy_v80(
            name="bad", vocab_size=4, hidden_size=4, global_freq_order=[0, 1, 2, 3],
            max_vocab_params=50, fixed_core_params=50, max_total_params=50,
            base_taxonomy=build_vocab_taxonomy_v80(4, token_strings=["a", "b", "c", "d"]), device=torch.device("cpu"),
        )
    with pytest.raises(ValueError):
        build_four_tier_pooled_plan_and_taxonomy_v80(
            name="bad", vocab_size=4, hidden_size=4, global_freq_order=[0, 0, 2, 3],
            max_vocab_params=50, fixed_core_params=0, max_total_params=50,
            base_taxonomy=build_vocab_taxonomy_v80(4, token_strings=["a", "b", "c", "d"]), device=torch.device("cpu"),
        )

    assert len(_build_live_dataset_provenance_v80({"prose": 10}, {"prose": 2})) == 5
    cal_d, val_d = _split_train_cal_val_docs_v80(["a", "b", "c", "d"], "prose")
    assert len(cal_d) == 3 and len(val_d) == 1
    with pytest.raises(ValueError):
        _split_train_cal_val_docs_v80(["only_one"], "prose")

    good_arm = {
        "decomposition_verified": True, "excess_nll": 0.0, "forward_kl": 0.0,
        "teacher_nll": 1.0, "student_nll": 1.0,
    }
    ev_good = {d: {a: dict(good_arm) for a in ("TT", "TS", "ST", "SS")} for d in CANONICAL_DOMAINS_V80}
    assert _is_four_arm_valid_v80(ev_good) is True
    ev_bad1 = {d: {a: dict(good_arm) for a in ("TT", "TS", "ST", "SS")} for d in CANONICAL_DOMAINS_V80}
    ev_bad1["prose"]["TS"]["decomposition_verified"] = False
    assert _is_four_arm_valid_v80(ev_bad1) is False
    ev_bad2 = {d: {a: dict(good_arm) for a in ("TT", "TS", "ST", "SS")} for d in CANONICAL_DOMAINS_V80}
    ev_bad2["prose"]["SS"]["excess_nll"] = float("nan")
    assert _is_four_arm_valid_v80(ev_bad2) is False

    assert _parse_downstream_callback_v80(
        {"teacher_correct": 8, "student_correct": 8, "total_examples": 10}
    ) == (None, None, 8, 8, 10, None)
    assert _parse_downstream_callback_v80(
        {"teacher_acc": 0.8, "student_acc": 0.8, "downstream_protocol_verified": True}
    ) == (0.8, 0.8, None, None, None, True)
    assert _parse_downstream_callback_v80({}) == (None, None, None, None, None, None)
    for bad_ds in (
        {"downstream_protocol_verified": "true"},
        {"teacher_correct": 5},
        {"teacher_acc": 0.5},
    ):
        with pytest.raises(ValueError):
            _parse_downstream_callback_v80(bad_ds)


def test_live_hf_benchmark_end_to_end_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v_size, d_hid = 48, 8
    toks = _build_synthetic_multiscript_tokens_v80(v_size)

    class _FakeTok:
        all_special_ids = [47]

        def decode(
            self, ids: list[int], skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False
        ) -> str:
            return toks[ids[0]]

        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [(i + ord(ch)) % v_size for i, ch in enumerate(txt[:40])]

    def _fake_load_dataset(name: str, subset: str, split: str = "train") -> list[dict[str, str]]:
        n = 40 if split == "train" else 20
        if "wikitext" in name:
            return [{"text": ("The quick brown fox jumps over the lazy dog " + str(i)) * 3} for i in range(n)]
        if "gsm8k" in name:
            return [{"question": f"Compute 2 + {i} = ?", "answer": f"The answer is {2 + i}."} for i in range(n)]
        return [{"code": f"def fn_{i}(x):\n    return x + {i}\n"} for i in range(n)]

    def _make_model() -> _MiniTiedTransformerV80:
        torch.manual_seed(77)
        return _MiniTiedTransformerV80(v_size, d_hid, device=torch.device("cpu"), dtype=torch.float32)

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = _fake_load_dataset  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTok())  # type: ignore[attr-defined]
    fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _make_model())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    cfg = MinimaxVocabConfigV80(vocab_chunk_size=12, context_chunk_size=8, hedge_rounds=2, jacobi_sweeps=6)

    # Early validation errors + B1 CPU fail-closed!
    with pytest.raises(ValueError):
        run_live_hf_minimax_vocab_benchmark_v80("", cfg=cfg)
    with pytest.raises(ValueError):
        run_live_hf_minimax_vocab_benchmark_v80("fake/model", cfg=cfg, n_cal_tokens=11)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        run_live_hf_minimax_vocab_benchmark_v80("fake/model", cfg=cfg, n_cal_tokens=50)

    # Mock CUDA runtime on CPU host so live_benchmark end-to-end runs under pytest!
    import chord_v80.minimax_vocab.live_benchmark as lb_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d=None: 1024)
    monkeypatch.setattr(lb_mod, "_select_live_cuda_dtype", lambda _d: torch.float32)
    orig_device = torch.device
    monkeypatch.setattr(lb_mod.torch, "device", lambda s: orig_device("cpu") if s == "cuda" else orig_device(s))

    # Run 1: default zero-step + output_json
    out_json = tmp_path / "live_rep.json"
    rep1 = run_live_hf_minimax_vocab_benchmark_v80(
        "fake/model", cfg=cfg, n_cal_tokens=50, n_eval_tokens_per_domain=16, seq_len=8, output_json=str(out_json),
    )
    assert rep1["mode"] == "live_hf_minimax_vocab_coverage"
    assert rep1["repair"]["mode"] == "zero_step"
    assert out_json.is_file()

    # Run 2: distinct student_backbone + 3-tuple o6_repair_fn + downstream_eval_fn (counts)
    sb = _make_model()
    _, _, core_p, _ = _measure_model_param_breakdown_v80(sb)
    rep2 = run_live_hf_minimax_vocab_benchmark_v80(
        "fake/model", cfg=cfg, max_vocab_params=260, fixed_core_params=core_p, max_total_params=core_p + 260,
        n_cal_tokens=50, n_eval_tokens_per_domain=16, n_val_tokens_per_domain=10, seq_len=8,
        student_backbone_model=sb,
        o6_repair_fn=lambda voc, _ctx: (
            voc, 2, {"repair_tokens": 100, "optimizer_state": "adamw_vocab", "selection_procedure": "val_only"}
        ),
        downstream_eval_fn=lambda _t, _s, _v: {
            "teacher_correct": 95, "student_correct": 95,
            "total_examples": 100, "downstream_protocol_verified": True,
        },
    )
    assert rep2["primary_eval_arm"] == "SS"
    assert rep2["repair"]["mode"] == "o6_repaired" and rep2["repair"]["repair_metadata_complete"] is True

    # Run 3: 2-tuple o6_repair_fn + no downstream + fit_tail_bias=False & generous vocab cap
    cfg_nobias = MinimaxVocabConfigV80(
        vocab_chunk_size=12, context_chunk_size=8, hedge_rounds=2, jacobi_sweeps=6, fit_tail_bias=False
    )
    rep3 = run_live_hf_minimax_vocab_benchmark_v80(
        "fake/model", cfg=cfg_nobias, max_vocab_params=10000, n_cal_tokens=50, n_eval_tokens_per_domain=16, seq_len=8,
        o6_repair_fn=lambda voc, _ctx: (voc, 1),
    )
    assert rep3["repair"]["repair_metadata_complete"] is False

    # Fail-closed live compilation & live validation errors (live_benchmark.py lines 326, 348)
    orig_arms_fn = lb_mod.build_exp_b_comparator_arms_v80
    orig_4arm_fn = lb_mod.evaluate_four_arm_vocab_swap_v80
    monkeypatch.setattr(lb_mod, "build_exp_b_comparator_arms_v80", lambda **_kw: [{"name": "X", "compile_ok": False}])
    with pytest.raises(RuntimeError, match="zero candidate arms passed numerical verification"):
        run_live_hf_minimax_vocab_benchmark_v80(
            "fake/model", cfg=cfg, n_cal_tokens=50, n_eval_tokens_per_domain=16, seq_len=8,
        )
    monkeypatch.setattr(lb_mod, "build_exp_b_comparator_arms_v80", orig_arms_fn)
    monkeypatch.setattr(
        lb_mod,
        "evaluate_four_arm_vocab_swap_v80",
        lambda *_a, **_kw: {
            d: {ak: {"excess_nll": float("nan"), "decomposition_verified": False} for ak in ("TT", "TS", "ST", "SS")}
            for d in CANONICAL_DOMAINS_V80
        },
    )
    with pytest.raises(RuntimeError, match="zero candidate arms passed 4-arm validation"):
        run_live_hf_minimax_vocab_benchmark_v80(
            "fake/model", cfg=cfg, n_cal_tokens=50, n_eval_tokens_per_domain=16, seq_len=8,
        )
    monkeypatch.setattr(lb_mod, "evaluate_four_arm_vocab_swap_v80", orig_4arm_fn)

    # Error branches: fixed_core_params mismatch, core_p >= max_tp, corpus shortfall
    with pytest.raises(ValueError, match="fixed_core_params"):
        run_live_hf_minimax_vocab_benchmark_v80(
            "fake/model", cfg=cfg, fixed_core_params=core_p + 1,
            n_cal_tokens=50, n_eval_tokens_per_domain=16, seq_len=8,
        )
    with pytest.raises(ValueError, match="max_total_params"):
        run_live_hf_minimax_vocab_benchmark_v80(
            "fake/model", cfg=cfg, max_total_params=core_p,
            n_cal_tokens=50, n_eval_tokens_per_domain=16, seq_len=8,
        )
    with pytest.raises(ValueError, match="shortfall"):
        run_live_hf_minimax_vocab_benchmark_v80(
            "fake/model", cfg=cfg, n_cal_tokens=50000, n_eval_tokens_per_domain=16, seq_len=8,
        )


# =============================================================================
# 9. Extreme numerics, compact FakeCUDA purity, smoke & thin facade CLI
# =============================================================================


def test_extreme_bregman_compact_fakecuda_smoke_and_facade_cli(tmp_path: Path) -> None:
    from benchmarks.v7_0_transport import minimax_vocab_coverage_v80 as facade
    from torch._subclasses.fake_tensor import FakeTensorMode

    # B23 conditional KL + Knuth EFT excess NLL + R2-09 NLL=709.5 overflow handling
    tax_b23 = build_vocab_taxonomy_v80(3, token_strings=["aa", "bb", "中"])
    dec_b23 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), dtype=torch.float64),
        torch.zeros((3, 1), dtype=torch.float64),
        [torch.zeros((1, 1), dtype=torch.float64)],
        [torch.zeros((1, 1), dtype=torch.float64)],
        [torch.tensor([2], dtype=torch.int64)],
        tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
        teacher_bias=torch.tensor([0.0, 0.0, -100.0], dtype=torch.float64),
        student_bias=torch.tensor([-1e16, -1e16 + 2.0, 0.0], dtype=torch.float64),
    )
    assert dec_b23["decomposition_verified"] is True
    assert abs(dec_b23["within_script_kl"] - (1.0 - math.log(2.0) + math.log(1.0 + math.exp(-2.0)))) < 1e-11

    dec_r401 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), dtype=torch.float64),
        torch.zeros((3, 1), dtype=torch.float64),
        [torch.zeros((1, 1), dtype=torch.float64)],
        [torch.zeros((1, 1), dtype=torch.float64)],
        [torch.tensor([1], dtype=torch.int64)],
        tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
        teacher_bias=torch.tensor([0.0, -1e20, -1e20], dtype=torch.float64),
        student_bias=torch.tensor([1e20, -0.05, 0.0], dtype=torch.float64),
    )
    assert abs(dec_r401["excess_nll"] - 0.05) < 1e-12

    # Compact 4-dtype FakeTensorMode purity verification (fast under coverage!)
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda:0")
        v_fk, d_fk, m_fk = 12, 4, 8
        fk_tax = VocabTaxonomyV80(
            vocab_size=v_fk, n_clusters=2, cluster_names=("c0", "c1"), script_names=CANONICAL_SCRIPTS_V80,
            cluster_sizes=(6, 6),
            cluster_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) // 6,
            script_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6,
            frequency_bin=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10,
            joint_group_id=(torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6) * 10
            + (torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10),
            is_special=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_byte_fallback=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_mixed_script=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            cluster_token_ids=(
                torch.arange(0, 6, device=fk_dev, dtype=torch.int64),
                torch.arange(6, 12, device=fk_dev, dtype=torch.int64),
            ),
            taxonomy_sha256="fk",
        )
        fk_pl = StratifiedVocabPlanV80(
            "fk", v_fk, d_fk, ("c0", "c1"), (6, 6), (2, 2), (2, 2), (1, 1), tail_bias=True,
        )
        fk_cfg = MinimaxVocabConfigV80(vocab_chunk_size=4, context_chunk_size=2, hedge_rounds=1, jacobi_sweeps=2)
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            spy = HardenedFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=m_fk * v_fk)
            with spy:
                fw = torch.randn((v_fk, d_fk), device=fk_dev, dtype=dt)
                fh = torch.randn((m_fk, d_fk), device=fk_dev, dtype=dt)
                fy = torch.randint(0, v_fk, (m_fk,), device=fk_dev, dtype=torch.int64)
                fst = StreamedMultiDomainStatsV80(2, v_fk, d_fk, device=fk_dev)
                fst.update_domain_batch(0, fh, fy, fw, input_ids=fy, vocab_chunk_size=4, context_chunk_size=2)
                fst.update_domain_batch(1, fh, fy, fw, input_ids=fy, vocab_chunk_size=4, context_chunk_size=2)
                fc = compile_stratified_vocab_from_plan_v80(fw, fk_tax, fst, fk_pl, fk_cfg, deploy_dtype=dt)
                _ = fc["vocab"].forward_embed(fy)
                _ = evaluate_streamed_bregman_decomposition_v80(
                    fw, fc["vocab"], [fh], [fh], [fy], fk_tax, fk_cfg, sync_report=False
                )
            assert len(spy.violations) == 0, f"FakeCUDA traps ({dt}): {spy.violations[:3]}"

    smoke_p = tmp_path / "smoke.json"
    assert facade.main([]) == 0
    assert facade.main(["--smoke", "--output-json", str(smoke_p)]) == 0
    assert smoke_p.is_file()
    with pytest.raises(SystemExit):
        facade.main(["--self-test", "--smoke"])
    with pytest.raises(SystemExit):
        facade.main(["--hedge-rounds", "4"])
    with pytest.raises(SystemExit):
        facade.main(["--hf-model", "   "])


def test_minimax_vocab_remaining_branches() -> None:
    from chord_v80.minimax_vocab.four_arm_gates import check_gap1_acceptance_gates_v80
    from chord_v80.minimax_vocab.ledger import _build_m3_discrete_catalog_v80, build_dynamic_cluster_plan_v80

    # four_arm_gates.py: missing keys, NaN excess_nll, negative KL/NLL, inconsistent NLL, expm1 overflow
    base_dom = {
        "excess_nll": 0.01,
        "forward_kl": 0.01,
        "teacher_nll": 2.0,
        "student_nll": 2.01,
        "scored_tokens": 10,
        "decomposition_verified": True,
    }
    for bad_dom in [
        {k: v for k, v in base_dom.items() if k != "forward_kl"},
        {**base_dom, "excess_nll": float("nan")},
        {**base_dom, "forward_kl": -0.5},
        {**base_dom, "teacher_nll": -0.5},
        {**base_dom, "student_nll": 2.5},
        {**base_dom, "excess_nll": 1000.0, "student_nll": 1002.0},
    ]:
        reps = {d: (bad_dom if d == "code" else dict(base_dom)) for d in CANONICAL_DOMAINS_V80}
        g = check_gap1_acceptance_gates_v80(
            total_params=100, max_total_params=200, domain_reports=reps
        )
        assert g["overall_pass"] is False

    # ledger.py: d=64 alignment skip branches (rem64==0 & over-budget), head-surplus scaling,
    # and _build_m3_discrete_catalog_v80 with t_c==1 hitting tc_i==0
    pl_d64_skip = build_dynamic_cluster_plan_v80(
        name="d64_skip",
        cluster_names=("c0", "c1"),
        cluster_sizes=(128, 70),
        hidden_size=64,
        max_vocab_params=300,
        head_frac=0.0,
        min_head_floor_frac=0.0,
        tail_bias=True,
    )
    assert pl_d64_skip.vocab_params <= 300
    pl_tight = build_dynamic_cluster_plan_v80(
        name="tight_red",
        cluster_names=("c0", "c1"),
        cluster_sizes=(20, 20),
        hidden_size=4,
        max_vocab_params=56,
        head_frac=0.9,
        min_head_floor_frac=0.1,
        tail_bias=True,
    )
    assert pl_tight.vocab_params <= 56
    pl_tc1 = StratifiedVocabPlanV80(
        name="tc1",
        vocab_size=10,
        hidden_size=4,
        cluster_names=("c0", "c1"),
        cluster_sizes=(5, 5),
        head_sizes=(4, 5),
        tied_ranks=(1, 0),
        residual_ranks=(0, 0),
        tail_bias=True,
    )
    cat_tc1 = _build_m3_discrete_catalog_v80(pl_tc1, vary_heads=True)
    assert any(opt[1] == 0 and opt[0] == 5 for opt in cat_tc1[0])


def test_r2_audit_fixes_b3_b4_bregman_validation() -> None:
    from chord_v80.minimax_vocab.triton_bregman import (
        triton_bregman_pass1_tile_f64,
        triton_bregman_pass2_tile_f64,
    )

    # B3: malformed 2D teacher_bias / student_bias [12, 1] rejected upfront in Bregman eval
    tax = build_vocab_taxonomy_v80(12, token_strings=[f"w{i}" for i in range(12)], device="cpu")
    w = torch.randn(12, 4, dtype=torch.float64)
    h = torch.randn(2, 4, dtype=torch.float64)
    y = torch.tensor([0, 1], dtype=torch.int64)
    cfg = MinimaxVocabConfigV80(vocab_chunk_size=6, context_chunk_size=2)
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(
            w, w, [h], [h], [y], tax, cfg, student_bias=torch.zeros((12, 1), dtype=torch.float64)
        )
    with pytest.raises(ValueError):
        evaluate_streamed_bregman_decomposition_v80(
            w, w, [h], [h], [y], tax, cfg, teacher_bias=torch.zeros((12, 1), dtype=torch.float64)
        )

    # B3: malformed shapes/dtypes/buffers rejected upfront in triton_bregman_pass1/pass2
    t2 = torch.zeros((2, 4), dtype=torch.float64)
    ids4 = torch.arange(4, dtype=torch.int64)
    sc4 = torch.zeros((4,), dtype=torch.int64)
    p1_st = {
        "zt_max": torch.zeros((2,), dtype=torch.float64), "zt_sum": torch.zeros((2,), dtype=torch.float64),
        "zs_max": torch.zeros((2,), dtype=torch.float64), "zs_sum": torch.zeros((2,), dtype=torch.float64),
        "max_t": torch.zeros((2,), dtype=torch.float64), "arg_t": torch.zeros((2,), dtype=torch.int64),
        "max_s": torch.zeros((2,), dtype=torch.float64), "arg_s": torch.zeros((2,), dtype=torch.int64),
        "t_sc_max": torch.zeros((2, 6), dtype=torch.float64), "t_sc_sum": torch.zeros((2, 6), dtype=torch.float64),
        "s_sc_max": torch.zeros((2, 6), dtype=torch.float64), "s_sc_sum": torch.zeros((2, 6), dtype=torch.float64),
        "row_ok": torch.ones((2,), dtype=torch.int32),
    }
    with pytest.raises(ValueError):
        triton_bregman_pass1_tile_f64(t2[0], t2, ids4, sc4, p1_st, v_size=12, use_interpreter=True)
    with pytest.raises(ValueError):
        triton_bregman_pass1_tile_f64(t2.float(), t2, ids4, sc4, p1_st, v_size=12, use_interpreter=True)
    with pytest.raises(ValueError):
        triton_bregman_pass1_tile_f64(t2, t2, ids4[:3], sc4, p1_st, v_size=12, use_interpreter=True)
    bad_st = dict(p1_st)
    bad_st["zt_max"] = torch.zeros((3,), dtype=torch.float64)
    with pytest.raises(ValueError):
        triton_bregman_pass1_tile_f64(t2, t2, ids4, sc4, bad_st, v_size=12, use_interpreter=True)

    acc_ok = {
        "kl_row": torch.zeros((2,), dtype=torch.float64), "nll_t_row": torch.zeros((2,), dtype=torch.float64),
        "nll_s_row": torch.zeros((2,), dtype=torch.float64), "dnll_row": torch.zeros((2,), dtype=torch.float64),
        "hm_row": torch.zeros((2,), dtype=torch.float64), "wkl_row": torch.zeros((2,), dtype=torch.float64),
        "min_breg_row": torch.zeros((2,), dtype=torch.float64),
        "joint_kl_row": torch.zeros((2, 60), dtype=torch.float64),
        "joint_dnll_row": torch.zeros((2, 60), dtype=torch.float64),
    }
    with pytest.raises(ValueError):
        triton_bregman_pass2_tile_f64(
            t2, t2, ids4, sc4, sc4[:3], torch.ones((4,), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int64), torch.ones((2,), dtype=torch.float64),
            tuple(torch.zeros((2,), dtype=torch.float64) for _ in range(9)),
            acc_ok, v_size=12, use_interpreter=True,
        )

