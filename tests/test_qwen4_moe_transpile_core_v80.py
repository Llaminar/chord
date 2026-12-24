# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Core unit, Lean #60 parity, Rule 6 #61, and 4-dtype FakeCUDA tests for Qwen4-35B -> 12B Option C."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.qwen4_moe_transpile.config_and_ledger import (
    LEAN_M60_THEOREM_REFS_V80,
    PLE_PRIME_OFFSETS_V80,
    HeadBudgetScheduleV80,
    Qwen4OptionCConfigV80,
    build_option_c_slot_schedule_v80,
    check_qwen4_admission_v80,
    classify_qwen4_tensor_name_v80,
    compute_qwen4_option_c_ledger_v80,
    summarize_qwen4_safetensors_index_v80,
    validate_head_budget_manifest_v80,
    verify_lean_m60_ledger_parity_v80,
    verify_qwen4_option_c_ledgers_v80,
)
from chord_v80.qwen4_moe_transpile.gdn_and_hc import (
    GDNRecurrentLayerV80,
    HyperConnectionRailV80,
    Qwen4TerminalHCMixerV80,
    RollbackHistoryBufferV80,
    gdn_single_step_f32_v80,
    verify_gdn_gauge_and_contraction_v80,
    verify_gdn_two_to_one_fiber_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import (
    MixedW8RoutedMoELayerV80,
    absorb_shared_down_residual_v80,
    certify_coactivation_variance_v80,
    certify_router_margin_stability_v80,
    closed_form_down_proj_ridge_v80,
    dequantize_w8_per_row_v80,
    merge_logical_experts_coactivation_v80,
    merge_moe_layer_coactivation_v80,
    quantize_w8_per_row_v80,
    solve_lagrange_dual_allocation_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_solvers import (
    batched_pcg_spd_solve_f64_v80,
    batched_slot_ridge_f64_v80,
    batched_spd_solve_f64_v80,
)
from chord_v80.qwen4_moe_transpile.qsa_dyadic_box import (
    QSADyadicIndexerV80,
    build_qsa_dyadic_box_tree_v80,
    calibrate_qsa_head_budget_schedule_v80,
    calibrate_qsa_head_budgets_v80,
    compress_qsa_index_keys_v80,
    compute_qsa_rope_cos_sin_v80,
    qsa_box_upper_bound_v80,
    qsa_indexer_score_v80,
    select_qsa_topk_groups_exact_v80,
)
from chord_v80.qwen4_moe_transpile.tiered_ple import (
    PLEAddressingBuffersV80,
    Qwen4PLEInjectionV80,
    TieredLosslessPLETableV80,
    TieredPLETableV80,
    certify_ple_j1_prefetch_v80,
    compute_ple_ngram_row_ids_v80,
    quantize_ple_rows_int8_v80,
    verify_ple_prime_sieve_v80,
)


def _mini_ple_buffers(cfg: Qwen4OptionCConfigV80, *, eos_token_id: int | None = None) -> PLEAddressingBuffersV80:
    sieve = verify_ple_prime_sieve_v80(
        base=cfg.ngram_vocab_size_base,
        num_heads=cfg.num_ple_heads,
        alignment=cfg.ple_alignment,
        num_shards=cfg.split_ngram_parts,
    )
    primes = sieve["primes"]
    offsets: list[int] = []
    acc = 0
    for p in primes:
        offsets.append(acc)
        acc += p
    return PLEAddressingBuffersV80(
        layer_multipliers=torch.tensor([1_000_003, 9_876_543_210_987_654_31, 4_294_967_291], dtype=torch.int64),
        ngram_heads_offsets=torch.tensor(offsets, dtype=torch.int64),
        ngram_heads_vocab_sizes=torch.tensor(primes, dtype=torch.int64),
        shard_rows=int(sieve["shard_rows"]),
        total_rows=int(sieve["aligned_rows"]),
        eos_token_id=eos_token_id,
    )


def _householder_orthogonal(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    u = torch.randn(dim, generator=gen, dtype=torch.float64)
    u = u / u.norm()
    return torch.eye(dim, dtype=torch.float64) - 2.0 * torch.outer(u, u)


def test_lean_m60_25_of_25_ledger_parity_and_admissions(tmp_path: Path) -> None:
    rep = verify_qwen4_option_c_ledgers_v80()
    assert rep["parity_exact"] is True
    assert rep["checked_keys"] == 25
    assert rep["offsets_exact"] is True
    assert rep["mismatches"] == {}
    assert verify_lean_m60_ledger_parity_v80()["parity_exact"] is True
    ledger = rep["ledger"]
    assert tuple(ledger["ple_prime_offsets"]) == PLE_PRIME_OFFSETS_V80
    assert len(ledger["lean_theorems"]) == len(LEAN_M60_THEOREM_REFS_V80)
    assert ledger["student_core_params"] == 11_988_699_008
    # Exact Lean #60 12B expert breakpoint: 2899 <= 12B < 2900.
    fixed = ledger["student_core_params"] - ledger["option_c_slots"] * ledger["expert_params"]
    assert fixed + 2899 * ledger["expert_params"] <= 12_000_000_000
    assert fixed + 2900 * ledger["expert_params"] > 12_000_000_000

    for mode in ("infer", "construct", "heal_o6", "heal_o6_rollback", "host_ple", "a100_infer", "a100_heal"):
        adm = check_qwen4_admission_v80(mode)
        assert adm["admitted"] is True
        assert adm["headroom_bytes"] >= 0
        assert adm["within_12b_cap"] is True
    with pytest.raises(ValueError, match="Unknown admission mode"):
        check_qwen4_admission_v80("invalid_mode")

    # Inline HF config.json roundtrip matching real Qwen/Qwen4-35B-A3B text_config.
    hf_raw = {
        "text_config": {
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "full_attention_interval": 4,
            "mtp_num_hidden_layers": 1,
            "hc_count": 4,
            "hc_lowrank": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ple_layer_ids": [2],
        }
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(hf_raw), encoding="utf-8")
    cfg_loaded = Qwen4OptionCConfigV80.from_hf_config_json(cfg_path)
    assert verify_qwen4_option_c_ledgers_v80(cfg_loaded)["parity_exact"] is True
    assert cfg_loaded.num_gdn_layers == 30
    assert cfg_loaded.num_qsa_main_layers == 10
    assert cfg_loaded.num_qsa_total_layers == 11
    assert cfg_loaded.ple_inject_layer == 1


def test_config_validation_slot_schedule_classifier_and_rule6_schema(tmp_path: Path) -> None:
    mini = Qwen4OptionCConfigV80.mini_smoke_v80()
    assert mini.num_gdn_layers == 3 and mini.num_qsa_main_layers == 1 and mini.num_ple_heads == 4
    mini_ledger = compute_qwen4_option_c_ledger_v80(mini)
    assert mini_ledger["option_c_slots"] == 3 * 8 + 6 + 6

    # Marginal-gain slot scheduling picks lowest-gain layers for small_slots.
    sched = build_option_c_slot_schedule_v80(mini, marginal_gains=[10.0, 1.0, 8.0, 5.0])
    assert sched["small_layer_indices"] == [1]
    assert sched["main_layer_slots"] == [8, 6, 8, 8]
    with pytest.raises(ValueError, match="finite floats"):
        build_option_c_slot_schedule_v80(mini, marginal_gains=[1.0, 2.0])
    with pytest.raises(ValueError, match="finite floats"):
        build_option_c_slot_schedule_v80(mini, marginal_gains=[1.0, float("nan"), 2.0, 3.0])

    # Config error guards + P1-04 `indexed_attention` support.
    with pytest.raises(ValueError, match="must be positive"):
        Qwen4OptionCConfigV80(hidden_size=0)
    with pytest.raises(ValueError, match="full_attention_interval"):
        Qwen4OptionCConfigV80(full_attention_interval=0)
    with pytest.raises(ValueError, match="2:1 V:K"):
        Qwen4OptionCConfigV80(linear_num_key_heads=4, linear_num_value_heads=4)
    with pytest.raises(ValueError, match="output_gate_type"):
        Qwen4OptionCConfigV80(output_gate_type="gelu")
    with pytest.raises(ValueError, match="rope_theta"):
        Qwen4OptionCConfigV80(rope_theta=0.0)
    with pytest.raises(ValueError, match="num_logical_experts"):
        Qwen4OptionCConfigV80(num_logical_experts=4, num_experts_per_tok=8)
    with pytest.raises(ValueError, match="Physical expert slot counts"):
        Qwen4OptionCConfigV80(option_c_small_slots=4)
    with pytest.raises(ValueError, match="option_c_num_small_layers"):
        Qwen4OptionCConfigV80(option_c_num_small_layers=99)
    with pytest.raises(ValueError, match="HC and PLE"):
        Qwen4OptionCConfigV80(hc_count=0)
    with pytest.raises(ValueError, match="len\\(layer_types\\)"):
        Qwen4OptionCConfigV80(num_hidden_layers=4, option_c_num_small_layers=1, layer_types=("linear_attention",))
    with pytest.raises(ValueError, match="Unsupported layer_types"):
        Qwen4OptionCConfigV80(num_hidden_layers=4, option_c_num_small_layers=1, layer_types=("bogus",) * 4)
    idx_lt = tuple("indexed_attention" if (i % 4 == 3) else "linear_attention" for i in range(40))
    cfg_indexed = Qwen4OptionCConfigV80.from_hf_config_dict({"layer_types": list(idx_lt), "eos_token_id": [248044]})
    assert cfg_indexed.num_qsa_main_layers == 10 and verify_qwen4_option_c_ledgers_v80(cfg_indexed)["parity_exact"]
    with pytest.raises(ValueError, match="divisible by num_ple_heads"):
        _ = Qwen4OptionCConfigV80(ple_embed_dim=17).ple_head_dim
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        Qwen4OptionCConfigV80.from_hf_config_json(bad_json)
    with pytest.raises(ValueError, match="text_config must be"):
        Qwen4OptionCConfigV80.from_hf_config_dict({"text_config": 42})

    # Tensor classifier covering all 13 buckets + P1-04 fail-closed index completeness checks.
    samples = {
        "model.visual.blocks.0.attn.weight": "vision_excluded",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "ple_table_shard",
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": "ple_i64_addressing",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": "ple_i64_addressing",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": "ple_i64_addressing",
        "model.language_model.layers.1.ple.key_proj.weight": "ple_injection_bf16",
        "mtp.layers.0.mlp.experts.gate_up_proj": "mtp_routed_experts_w8",
        "mtp.layers.0.self_attn.q_proj.weight": "mtp_fixed_core",
        "model.language_model.layers.0.mlp.experts.down_proj": "main_routed_experts_w8",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "gdn_untouched_bf16",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight": "qsa_indexer_bf16",
        "model.language_model.layers.3.self_attn.q_proj.weight": "qsa_proj_w8_or_norm",
        "model.language_model.layers.0.mlp.gate.weight": "moe_router_and_shared_bf16",
        "model.language_model.embed_tokens.weight": "vocab_untied_w8",
        "model.language_model.layers.0.hc_norm.weight": "hc_or_norm_core",
    }
    for k, expected in samples.items():
        assert classify_qwen4_tensor_name_v80(k) == expected
    with pytest.raises(ValueError, match="non-empty string"):
        classify_qwen4_tensor_name_v80("")
    idx_path = tmp_path / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in samples}}), encoding="utf-8"
    )
    summary = summarize_qwen4_safetensors_index_v80(idx_path)
    assert (
        summary["num_tensors"] == len(samples)
        and summary["num_shards"] == 1
        and summary["ple_partition_count"] == 1
        and summary["is_complete"] is True
    )
    # R2-P1-01: missing PLE partition 0, internal partition gap, and expected_ple_shards mismatch MUST fail closed!
    ple_base = {
        k: "model-00001-of-00001.safetensors"
        for k in (
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        )
    }
    ple_p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    miss_p0 = tmp_path / "miss_ple_shard0.json"
    miss_p0.write_text(
        json.dumps(
            {
                "weight_map": {
                    **ple_base,
                    f"{ple_p}1.weight": "model-00001-of-00001.safetensors",
                    f"{ple_p}2.weight": "model-00001-of-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing_ple_partitions"):
        summarize_qwen4_safetensors_index_v80(miss_p0)
    assert summarize_qwen4_safetensors_index_v80(miss_p0, require_complete=False)["is_complete"] is False
    gap_p1 = tmp_path / "gap_ple_shard1.json"
    gap_p1.write_text(
        json.dumps(
            {
                "weight_map": {
                    **ple_base,
                    f"{ple_p}0.weight": "model-00001-of-00001.safetensors",
                    f"{ple_p}2.weight": "model-00001-of-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing_ple_partitions"):
        summarize_qwen4_safetensors_index_v80(gap_p1)
    ok_ple3 = tmp_path / "ok_ple3.json"
    ok_ple3.write_text(
        json.dumps(
            {"weight_map": {**ple_base, **{f"{ple_p}{i}.weight": "model-00001-of-00001.safetensors" for i in range(3)}}}
        ),
        encoding="utf-8",
    )
    assert summarize_qwen4_safetensors_index_v80(ok_ple3, expected_ple_shards=3)["ple_partition_count"] == 3
    with pytest.raises(ValueError, match="missing_ple_partitions"):
        summarize_qwen4_safetensors_index_v80(ok_ple3, expected_ple_shards=4)
    with pytest.raises(ValueError, match="unexpected_ple_partitions"):
        summarize_qwen4_safetensors_index_v80(ok_ple3, expected_ple_shards=2)
    no_ple = tmp_path / "no_ple.json"
    no_ple.write_text(
        json.dumps({"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing_ple_partitions"):
        summarize_qwen4_safetensors_index_v80(no_ple, expected_ple_shards=4)
    # Missing shard 1 out of 2 -> fail closed!
    miss_shard = tmp_path / "miss_shard.json"
    miss_shard.write_text(
        json.dumps({"weight_map": {"lm_head.weight": "model-00002-of-00002.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing_shards"):
        summarize_qwen4_safetensors_index_v80(miss_shard)
    assert summarize_qwen4_safetensors_index_v80(miss_shard, require_complete=False)["is_complete"] is False
    # Inconsistent shard totals -> fail closed!
    inc_shard = tmp_path / "inc_shard.json"
    inc_shard.write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00001-of-00003.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="inconsistent_shard_totals"):
        summarize_qwen4_safetensors_index_v80(inc_shard)
    # Missing PLE addressing buffers when PLE shards exist -> fail closed!
    miss_ple = tmp_path / "miss_ple.json"
    miss_ple.write_text(
        json.dumps(
            {
                "weight_map": {
                    "m.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001-of-00001.safetensors"
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing_ple_addressing"):
        summarize_qwen4_safetensors_index_v80(miss_ple)
    bad_idx = tmp_path / "bad_idx.json"
    bad_idx.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing non-empty weight_map"):
        summarize_qwen4_safetensors_index_v80(bad_idx)

    # Rule 6 HeadBudgetScheduleV80 + P1-05 calibration provenance validation.
    sched_obj = HeadBudgetScheduleV80(
        head_budget_schedule=torch.tensor([[8, 4, 2, 2]], dtype=torch.int32),
        budget_policy="lean_m61_sensitivity_optimal",
        decay_exponent_p=1.5,
        total_budget=16,
        min_head_budget=2,
        optimal_proxy_error=0.5,
        uniform_proxy_error=1.0,
        strictly_beats_uniform=True,
        j_summary={"min": 1.0, "max": 10.0, "mean": 4.0},
        c_summary={"min": 1.0, "max": 2.0, "mean": 1.5},
    )
    assert sched_obj.layer_budgets(0).tolist() == [8, 4, 2, 2]
    man = sched_obj.to_manifest_dict()
    val = validate_head_budget_manifest_v80(man, num_qsa_layers=1, num_heads=4, require_calibrated=True)
    assert val["production_certified"] is True and val["total_budget"] == 16
    # P1-05: bare calibrated label WITHOUT (J, C, p) provenance MUST fail closed!
    with pytest.raises(ValueError, match="requires finite numeric"):
        validate_head_budget_manifest_v80(
            {"budget_policy": "lean_m61_sensitivity_optimal", "head_budget_schedule": [[4, 4, 4, 4]]},
            num_qsa_layers=1,
            num_heads=4,
        )
    with pytest.raises(ValueError, match="optimal <= uniform"):
        validate_head_budget_manifest_v80(dict(man, optimal_proxy_error=2.0), num_qsa_layers=1, num_heads=4)
    with pytest.raises(ValueError, match="j_summary with finite"):
        validate_head_budget_manifest_v80(dict(man, j_summary={"min": 1.0}), num_qsa_layers=1, num_heads=4)
    with pytest.raises(ValueError, match="nonnegative stats with max > 0"):
        validate_head_budget_manifest_v80(
            dict(man, c_summary={"min": 0.0, "max": 0.0, "mean": 0.0}), num_qsa_layers=1, num_heads=4
        )

    fallback_man = dict(man, budget_policy="uniform_uncalibrated_fallback")
    with pytest.raises(ValueError, match="Rule 6 production gate"):
        validate_head_budget_manifest_v80(fallback_man, num_qsa_layers=1, num_heads=4, require_calibrated=True)
    val_fb = validate_head_budget_manifest_v80(fallback_man, num_qsa_layers=1, num_heads=4, require_calibrated=False)
    assert val_fb["production_certified"] is False
    with pytest.raises(ValueError, match="2D int32"):
        HeadBudgetScheduleV80(
            head_budget_schedule=torch.ones(4, dtype=torch.int32),
            budget_policy="lean_m61_sensitivity_optimal",
            decay_exponent_p=1.5,
            total_budget=4,
            min_head_budget=1,
            optimal_proxy_error=1.0,
            uniform_proxy_error=1.0,
            strictly_beats_uniform=False,
            j_summary={},
            c_summary={},
        )
    with pytest.raises(ValueError, match="Unknown Rule 6"):
        HeadBudgetScheduleV80(
            head_budget_schedule=torch.ones((1, 4), dtype=torch.int32),
            budget_policy="bogus",
            decay_exponent_p=1.5,
            total_budget=4,
            min_head_budget=1,
            optimal_proxy_error=1.0,
            uniform_proxy_error=1.0,
            strictly_beats_uniform=False,
            j_summary={},
            c_summary={},
        )
    with pytest.raises(ValueError, match="layer rows"):
        validate_head_budget_manifest_v80(
            {"budget_policy": "lean_m61_sensitivity_optimal", "head_budget_schedule": []}, num_qsa_layers=1, num_heads=4
        )
    with pytest.raises(ValueError, match="head budgets"):
        validate_head_budget_manifest_v80(
            {"budget_policy": "lean_m61_sensitivity_optimal", "head_budget_schedule": [[1, 2]]},
            num_qsa_layers=1,
            num_heads=4,
        )
    with pytest.raises(ValueError, match="positive ints"):
        validate_head_budget_manifest_v80(
            {"budget_policy": "lean_m61_sensitivity_optimal", "head_budget_schedule": [[1, 0, 2, 2]]},
            num_qsa_layers=1,
            num_heads=4,
        )
    with pytest.raises(ValueError, match="Unknown Rule 6"):
        validate_head_budget_manifest_v80(
            {"budget_policy": "unknown", "head_budget_schedule": [[1, 2, 2, 2]]},
            num_qsa_layers=1,
            num_heads=4,
            require_calibrated=False,
        )


def test_tiered_ple_sieve_hashing_lossless_parity_and_injection() -> None:
    # Exact Lean #60 16-prime sieve verification.
    full_sieve = verify_ple_prime_sieve_v80()
    assert full_sieve["matches_lean_m60_offsets"] is True
    assert full_sieve["aligned_rows"] == 160_003_584
    assert full_sieve["divisible_by_shards"] is True and full_sieve["shard_rows"] == 1_250_028
    with pytest.raises(ValueError, match="base >= 2"):
        verify_ple_prime_sieve_v80(base=1)

    cfg = Qwen4OptionCConfigV80.mini_smoke_v80()
    bufs = _mini_ple_buffers(cfg, eos_token_id=99)
    # Roundtrip from_checkpoint_state_dict.
    sd = {
        "model.layers.1.ple.layer_multipliers": bufs.layer_multipliers,
        "model.layers.1.ple.ngram_heads_offsets": bufs.ngram_heads_offsets,
        "model.layers.1.ple.ngram_heads_vocab_sizes": bufs.ngram_heads_vocab_sizes,
    }
    bufs_ckpt = PLEAddressingBuffersV80.from_checkpoint_state_dict(
        sd, shard_rows=bufs.shard_rows, total_rows=bufs.total_rows, eos_token_id=99
    )
    assert bufs_ckpt.ngram_size == 3 and bufs_ckpt.num_heads == 4

    # EOS isolation: tokens after EOS=99 must produce identical row IDs regardless of prefix before EOS!
    toks_a = torch.tensor([[11, 22, 99, 7, 13, 19]], dtype=torch.int64)
    toks_b = torch.tensor([[55, 66, 99, 7, 13, 19]], dtype=torch.int64)
    addr_a = compute_ple_ngram_row_ids_v80(toks_a, bufs_ckpt)
    addr_b = compute_ple_ngram_row_ids_v80(toks_b, bufs_ckpt)
    assert torch.equal(addr_a["row_ids"][:, 3:, :], addr_b["row_ids"][:, 3:, :])
    assert int(addr_a["row_ids"].amin().item()) >= 0
    assert int(addr_a["row_ids"].amax().item()) < bufs_ckpt.total_rows
    # P1-01: incremental 1-token-at-a-time decode with prev_token_ids matches full prefill bit-for-bit!
    ctx: torch.Tensor | None = None
    step_rows = []
    for t_i in range(toks_a.shape[1]):
        st = compute_ple_ngram_row_ids_v80(toks_a[:, t_i : t_i + 1], bufs_ckpt, prev_token_ids=ctx)
        step_rows.append(st["row_ids"])
        ctx = st["next_token_context"]
    assert torch.equal(torch.cat(step_rows, dim=1), addr_a["row_ids"])
    st_short = compute_ple_ngram_row_ids_v80(toks_a[:, 1:2], bufs_ckpt, prev_token_ids=toks_a[:, :1])
    assert torch.equal(st_short["row_ids"], addr_a["row_ids"][:, 1:2, :])
    with pytest.raises(ValueError, match="prev_token_ids must be 2D"):
        compute_ple_ngram_row_ids_v80(toks_a, bufs_ckpt, prev_token_ids=torch.zeros(2, dtype=torch.int64))
    addr_short = compute_ple_ngram_row_ids_v80(torch.tensor([[5]], dtype=torch.int64), _mini_ple_buffers(cfg))
    assert addr_short["row_ids"].shape == (1, 1, cfg.num_ple_heads)

    # Bit-identical pleLossless across all-hot, mixed, and all-cold tables + P0-01 non-buffer backing check!
    gen = torch.Generator().manual_seed(17)
    backing = torch.randn((bufs.total_rows, cfg.ple_head_dim), generator=gen, dtype=torch.bfloat16)
    flat_ref = backing.index_select(0, addr_a["row_ids"].reshape(-1)).reshape(1, 6, cfg.ple_embed_dim)
    for hot_ids in (
        torch.arange(bufs.total_rows, dtype=torch.int64),  # all-hot
        torch.arange(0, bufs.total_rows, 2, dtype=torch.int64),  # mixed hot/cold
        torch.empty((0,), dtype=torch.int64),  # all-cold
    ):
        ple_mod = TieredPLETableV80(cfg, bufs_ckpt, backing, hot_ids)
        assert "backing_table" not in dict(ple_mod.table.named_buffers())
        emb = ple_mod.lookup(toks_a)
        assert torch.equal(emb, flat_ref)
        stats = ple_mod.hot_hit_stats()
        assert stats["total"] == 6 * cfg.num_ple_heads
        assert stats["hits"] + stats["misses"] == stats["total"]
        ple_mod.reset_hit_stats()
        assert ple_mod.hot_hit_stats()["total"] == 0

    # Prefetch overlap certificate & INT8 PLE fallback error bounds.
    ple_mod = TieredPLETableV80(cfg, bufs_ckpt, backing, torch.arange(16, dtype=torch.int64))
    p_fit = ple_mod.verify_ple_prefetch_cert(
        num_cold_rows=4, fixed_overhead_us=5.0, queue_width=4, wave_latency_us=10.0, layer0_exec_us=30.0
    )
    assert p_fit["fits"] is True and p_fit["cap_equivalent"] is True and p_fit["stall_us"] == 0.0
    p_miss = certify_ple_j1_prefetch_v80(
        num_cold_rows=16, fixed_overhead_us=50.0, queue_width=2, wave_latency_us=5.0, layer0_exec_us=20.0
    )
    assert p_miss["fits"] is False and p_miss["cap_equivalent"] is True and p_miss["stall_us"] > 0.0

    for q_dt in (torch.bfloat16, torch.float16, torch.float32):
        q_in = torch.randn((128, cfg.ple_head_dim), generator=gen, dtype=torch.float32).to(q_dt)
        q_rep = quantize_ple_rows_int8_v80(q_in)
        assert bool((q_rep["max_abs_err"] <= q_rep["linf_bound"]).all().item())
        l2_err = (q_rep["dequant"].to(torch.float32) - q_in.to(torch.float32)).norm(dim=-1)
        assert bool((l2_err <= q_rep["l2_bound"]).all().item())

    # Layer-1 PLE injection streaming vs full-sequence exact parity (history_len = 9).
    rails = torch.randn((2, 12, cfg.hc_count, cfg.hidden_size), generator=gen, dtype=torch.float32)
    ple_emb = torch.randn((2, 12, cfg.ple_embed_dim), generator=gen, dtype=torch.float32)
    inj = Qwen4PLEInjectionV80(cfg, dtype=torch.float32)
    full_out, full_hist = inj(rails, ple_emb)
    out_p1, h1 = inj(rails[:, :5], ple_emb[:, :5])
    out_p2, h2 = inj(rails[:, 5:], ple_emb[:, 5:], conv_history=h1)
    assert torch.allclose(torch.cat([out_p1, out_p2], dim=1), full_out, atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(h2, full_hist, atol=1.0e-5, rtol=1.0e-5)
    # Also exercise TieredPLETableV80.ple_injection wrapper.
    inj_out, _ = ple_mod.ple_injection(rails.to(torch.bfloat16), ple_emb.to(torch.bfloat16))
    assert inj_out.shape == rails.shape

    # Error guards in tiered_ple.
    with pytest.raises(ValueError, match="1D int64"):
        PLEAddressingBuffersV80(
            torch.ones(3, dtype=torch.int32), bufs.ngram_heads_offsets, bufs.ngram_heads_vocab_sizes, 4, 16
        )
    with pytest.raises(ValueError, match="at least 2"):
        PLEAddressingBuffersV80(
            torch.ones(1, dtype=torch.int64), bufs.ngram_heads_offsets, bufs.ngram_heads_vocab_sizes, 4, 16
        )
    with pytest.raises(ValueError, match="matching positive length"):
        PLEAddressingBuffersV80(
            bufs.layer_multipliers, torch.ones(2, dtype=torch.int64), torch.ones(3, dtype=torch.int64), 4, 16
        )
    with pytest.raises(ValueError, match="positive multiple"):
        PLEAddressingBuffersV80(bufs.layer_multipliers, bufs.ngram_heads_offsets, bufs.ngram_heads_vocab_sizes, 5, 16)
    with pytest.raises(ValueError, match="Expected exactly 1"):
        PLEAddressingBuffersV80.from_checkpoint_state_dict({}, shard_rows=4, total_rows=16)
    with pytest.raises(ValueError, match="2D int32/int64"):
        compute_ple_ngram_row_ids_v80(torch.ones((2, 3), dtype=torch.float32), bufs)
    with pytest.raises(ValueError, match="non-empty"):
        compute_ple_ngram_row_ids_v80(torch.empty((2, 0), dtype=torch.int64), bufs)
    with pytest.raises(ValueError, match="Invalid negative"):
        certify_ple_j1_prefetch_v80(
            num_cold_rows=-1, fixed_overhead_us=1.0, queue_width=1, wave_latency_us=1.0, layer0_exec_us=1.0
        )
    with pytest.raises(ValueError, match="non-empty 2D"):
        quantize_ple_rows_int8_v80(torch.zeros((0, 8)))
    with pytest.raises(ValueError, match="exceeds backing"):
        TieredLosslessPLETableV80(backing[:4], torch.arange(8, dtype=torch.int64))
    with pytest.raises(ValueError, match="conv_history must have shape"):
        inj(rails, ple_emb, conv_history=torch.zeros((2, 1, cfg.hc_count * cfg.hidden_size)))


def test_gdn_gauge_contraction_streaming_hc_and_rollback_buffer() -> None:
    fib = verify_gdn_two_to_one_fiber_v80(16, 32)
    assert fib["exact_two_to_one"] is True
    with pytest.raises(ValueError, match="Expected V == 2\\*K"):
        verify_gdn_two_to_one_fiber_v80(16, 16)

    # Exact 16x16 gauge covariance + Householder contraction + multi-step unroll budget (Lean #60).
    gen = torch.Generator().manual_seed(23)
    d = 16
    s = torch.randn((d, d), generator=gen, dtype=torch.float64)
    u = torch.randn((d, d), generator=gen, dtype=torch.float64)
    v_orth = _householder_orthogonal(d, seed=29)
    q = torch.randn(d, generator=gen, dtype=torch.float64)
    k = torch.randn(d, generator=gen, dtype=torch.float64)
    k = k / k.norm()  # ||k||_2 = 1 => 0 <= beta * ||k||^2 <= 2 for beta in [0, 2]
    val = torch.randn(d, generator=gen, dtype=torch.float64)
    cert = verify_gdn_gauge_and_contraction_v80(
        s, u, v_orth, q, k, val, alpha=0.92, beta=1.4, unroll_alphas=[0.9, 0.8], unroll_defects=[0.1, 0.05], e0=0.2
    )
    assert cert["v_orthogonality_err"] < 1.0e-13
    assert cert["state_gauge_err"] < 1.0e-12
    assert cert["readout_gauge_err"] < 1.0e-12
    assert cert["contractive_hypothesis_holds"] is True
    assert cert["householder_op_norm"] == 1.0
    assert math.isclose(cert["unroll_budget"], 0.8 * (0.9 * 0.2 + 0.1) + 0.05, rel_tol=1.0e-12)

    cert_bad = verify_gdn_gauge_and_contraction_v80(s, u, v_orth, q, k, val, alpha=0.9, beta=2.5)
    assert cert_bad["contractive_hypothesis_holds"] is False and cert_bad["householder_op_norm"] > 1.0

    # Exact parameter count + streaming vs full-sequence GDN parity + HC rails.
    cfg = Qwen4OptionCConfigV80.mini_smoke_v80()
    ledger = compute_qwen4_option_c_ledger_v80(cfg)
    gdn = GDNRecurrentLayerV80(cfg, dtype=torch.float32)
    assert gdn.exact_param_count() == ledger["gdn_layer_params"]
    x = torch.randn((2, 6, cfg.hidden_size), generator=gen, dtype=torch.float32)
    y_full, s_full, c_full = gdn(x)
    y_p1, s_1, c_1 = gdn(x[:, :3])
    y_p2, s_2, c_2 = gdn(x[:, 3:], state=s_1, conv_state=c_1)
    assert torch.allclose(torch.cat([y_p1, y_p2], dim=1), y_full, atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(s_2, s_full, atol=1.0e-5, rtol=1.0e-5)
    assert torch.allclose(c_2, c_full, atol=1.0e-5, rtol=1.0e-5)

    # Direct single-step helper check.
    ns, out_s = gdn_single_step_f32_v80(
        torch.zeros((2, 4, 8, 8)),
        torch.randn((2, 4, 8)),
        torch.randn((2, 4, 8)),
        torch.randn((2, 4, 8)),
        torch.full((2, 4), 0.9),
        torch.full((2, 4), 0.5),
    )
    assert ns.shape == (2, 4, 8, 8) and out_s.shape == (2, 4, 8)

    hc = HyperConnectionRailV80(cfg, dtype=torch.float32)
    term_hc = Qwen4TerminalHCMixerV80(cfg, dtype=torch.float32)
    assert hc.exact_param_count() == ledger["hc_group_params"]
    assert term_hc.exact_param_count() == ledger["hc_group_params"] - cfg.hc_count * (cfg.hc_count * cfg.hidden_size)
    rails = torch.randn((2, 6, cfg.hc_count, cfg.hidden_size), generator=gen, dtype=torch.float32)
    x_read, x_bar = hc.read(rails)
    rails_next = hc.inject(rails, x_bar, y_full)
    assert rails_next.shape == rails.shape and term_hc(rails_next).shape == (2, 6, cfg.hidden_size)

    # 6-version RollbackHistoryBufferV80 eviction & isolation.
    rb = RollbackHistoryBufferV80(max_versions=6)
    assert rb.latest_version() is None and len(rb) == 0
    for step in range(8):
        rb.snapshot(step, {"gdn_s": torch.full((2, 4), float(step)), "ple_h": torch.full((1, 4), float(step * 10))})
    assert len(rb) == 6 and rb.retained_versions() == [2, 3, 4, 5, 6, 7] and rb.latest_version() == 7
    assert rb.total_bytes() == 6 * (2 * 4 + 1 * 4) * 4
    restored = rb.restore(4)
    assert float(restored["gdn_s"][0, 0].item()) == 4.0
    restored["gdn_s"].zero_()
    assert float(rb.restore(4)["gdn_s"][0, 0].item()) == 4.0  # Stored snapshot unaffected!
    rb.snapshot(4, {"gdn_s": torch.full((2, 4), 44.0)})  # Move-to-end overwrite path
    assert rb.latest_version() == 4
    with pytest.raises(KeyError):
        rb.restore(0)
    rb.clear()
    assert len(rb) == 0
    with pytest.raises(ValueError, match="max_versions"):
        RollbackHistoryBufferV80(max_versions=0)
    with pytest.raises(ValueError, match="non-empty dict"):
        rb.snapshot(1, {})
    with pytest.raises(ValueError, match="must be a Tensor"):
        rb.snapshot(1, {"bad": "not_a_tensor"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="2D square"):
        verify_gdn_gauge_and_contraction_v80(torch.zeros(4), u, v_orth, q, k, val, 0.9, 0.5)
    with pytest.raises(ValueError, match="equal length"):
        verify_gdn_gauge_and_contraction_v80(s, u, v_orth, q, k, val, 0.9, 0.5, unroll_alphas=[0.9], unroll_defects=[])
    with pytest.raises(ValueError, match="nonnegative"):
        verify_gdn_gauge_and_contraction_v80(
            s, u, v_orth, q, k, val, 0.9, 0.5, unroll_alphas=[-0.1], unroll_defects=[0.1]
        )
    with pytest.raises(ValueError, match="Expected x"):
        gdn(torch.zeros((2, 4, cfg.hidden_size + 1)))
    with pytest.raises(ValueError, match="state must have shape"):
        gdn(x, state=torch.zeros((1, 1, 1, 1)))
    with pytest.raises(ValueError, match="conv_state must have shape"):
        gdn(x, conv_state=torch.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match="Expected rails"):
        hc.read(torch.zeros((2, 6, 1, cfg.hidden_size)))
    with pytest.raises(ValueError, match="Expected sublayer_out"):
        hc.inject(rails, x_bar, torch.zeros((2, 6, 1)))


def test_qsa_dyadic_box_soundness_exact_pruning_and_rule6_allocator() -> None:
    # Exact 32K Lean #60 11.52 MB box tree node count check (8192 groups / 16 = 512 leaves -> 1023 nodes).
    gen = torch.Generator().manual_seed(41)
    k_32k_groups = torch.randn((1, 8192, 4), generator=gen, dtype=torch.float32)
    tree_32k = build_qsa_dyadic_box_tree_v80(k_32k_groups, leaf_size=16)
    assert int(tree_32k["num_leaves"].item()) == 512
    assert int(tree_32k["num_nodes"].item()) == 1023
    assert 11 * 1023 * 256 * 4 == 11_523_072

    # Soundness of qsa_box_upper_bound_v80 across random + adversarial keys (Lean #60 `qsaBoxSound`).
    q_idx = torch.randn((2, 12, 4, 8), generator=gen, dtype=torch.float32) * 3.0
    k_raw = torch.randn((2, 130, 8), generator=gen, dtype=torch.float32) * 2.5
    comp = compress_qsa_index_keys_v80(k_raw, compress_ratio=4)
    assert int(comp["tail_len"].item()) == 2 and comp["compressed_keys"].shape == (2, 32, 8)
    tree = build_qsa_dyadic_box_tree_v80(comp["compressed_keys"], leaf_size=4, group_valid=comp["group_valid"])
    exact_scores = qsa_indexer_score_v80(q_idx, comp["compressed_keys"])  # [2, 12, 32]
    leaf_ub = qsa_box_upper_bound_v80(q_idx, tree["leaf_lo"], tree["leaf_hi"], include_fp_enclosure=True)  # [2, 12, 8]
    leaf_max_exact = exact_scores.reshape(2, 12, 8, 4).amax(dim=-1)
    assert bool((leaf_ub >= leaf_max_exact).all().item())

    # Exact Delta_QSA,index == 0 parity against flat stable sort + P2-01 deterministic tie-breaking!
    q_pos_1d = torch.linspace(20, 127, steps=12, dtype=torch.int64)
    sel = select_qsa_topk_groups_exact_v80(
        q_idx,
        comp["compressed_keys"],
        tree,
        topk_groups=4,
        query_positions=q_pos_1d,
        compress_ratio=4,
        q_chunk_size=5,
        leaf_block_size=2,
    )
    g_end = (torch.arange(32, dtype=torch.int64) + 1) * 4 - 1
    causal = g_end.view(1, 1, 32) <= q_pos_1d.view(1, 12, 1)
    flat_masked = torch.where(causal, exact_scores, torch.full_like(exact_scores, -float("inf")))
    flat_s, flat_i = flat_masked.sort(dim=-1, descending=True, stable=True)
    assert torch.allclose(sel["selected_scores"], flat_s[:, :, :4], atol=1.0e-5, rtol=1.0e-5)
    assert torch.equal(sel["selected_groups"], flat_i[:, :, :4])
    assert float(sel["pruned_fraction"].item()) >= 0.0

    # P2-01 exact Astra tie-breaking reproducers: tied positive scores & all-negative dots!
    q_tie = torch.ones((1, 1, 4, 16), dtype=torch.float32)
    k_tie = (
        torch.tensor([0.25, 0.25, 1.0, 1.0, 1.0, 0.25], dtype=torch.float32).view(1, 6, 1).expand(1, 6, 16).contiguous()
    )
    t_tie = build_qsa_dyadic_box_tree_v80(k_tie, leaf_size=2)
    s_tie = select_qsa_topk_groups_exact_v80(q_tie, k_tie, t_tie, topk_groups=2, leaf_block_size=1)
    assert s_tie["selected_groups"].tolist() == [[[2, 3]]]
    k_neg = -torch.ones((1, 8, 16), dtype=torch.float32)
    t_neg = build_qsa_dyadic_box_tree_v80(k_neg, leaf_size=2)
    s_neg = select_qsa_topk_groups_exact_v80(q_tie, k_neg, t_neg, topk_groups=3, leaf_block_size=1)
    assert s_neg["selected_groups"].tolist() == [[[0, 1, 2]]]

    # Temporally clustered keys (realistic KV locality) yield substantial sound pruning (>35%) with exact top-k parity!
    leaf_centers = torch.randn((2, 8, 1, 8), generator=gen, dtype=torch.float32) * 4.0
    k_clustered = (leaf_centers + 0.05 * torch.randn((2, 8, 4, 8), generator=gen, dtype=torch.float32)).reshape(
        2, 32, 8
    )
    tree_cl = build_qsa_dyadic_box_tree_v80(k_clustered, leaf_size=4)
    sel_cl = select_qsa_topk_groups_exact_v80(
        q_idx, k_clustered, tree_cl, topk_groups=4, compress_ratio=4, leaf_block_size=2
    )
    flat_cls, flat_cli = qsa_indexer_score_v80(q_idx, k_clustered).sort(dim=-1, descending=True, stable=True)
    assert torch.allclose(sel_cl["selected_scores"], flat_cls[:, :, :4], atol=1.0e-5, rtol=1.0e-5)
    assert torch.equal(sel_cl["selected_groups"], flat_cli[:, :, :4])
    assert float(sel_cl["pruned_fraction"].item()) > 0.35

    # P1-05 exact convex global optimality witness (Astra reproducer + production 11x16 KKT optimality check!).
    j_w = torch.tensor([[1.0, 1.0, 20.0, 100.0]], dtype=torch.float32)
    c_w = torch.ones_like(j_w)
    hb_w = calibrate_qsa_head_budgets_v80(
        j_w, c_w, total_budget=16, decay_exponent_p=1.5, min_head_budget=1, max_head_budget=8
    )
    assert sorted(hb_w.head_budget_schedule[0].tolist()) == [1, 2, 5, 8]
    assert hb_w.optimal_proxy_error < 7.56183
    j_prod = torch.linspace(0.5, 50.0, 11 * 16, dtype=torch.float32).reshape(11, 16)
    c_prod = torch.ones_like(j_prod)
    hb_prod = calibrate_qsa_head_budgets_v80(
        j_prod, c_prod, total_budget=90_112, decay_exponent_p=1.5, min_head_budget=16, max_head_budget=2048
    )
    b_p = hb_prod.head_budget_schedule.reshape(-1).to(torch.float64)
    w_p = (j_prod * c_prod).reshape(-1).to(torch.float64)
    can_inc, can_dec = b_p < 2048, b_p > 16
    max_inc = float((w_p[can_inc] * (b_p[can_inc] ** -1.5 - (b_p[can_inc] + 1) ** -1.5)).max().item())
    min_dec = float((w_p[can_dec] * ((b_p[can_dec] - 1) ** -1.5 - b_p[can_dec] ** -1.5)).min().item())
    assert max_inc <= min_dec + 1.0e-12
    hb_cap = calibrate_qsa_head_budgets_v80(j_w, c_w, total_budget=32, min_head_budget=1, max_head_budget=8)
    assert hb_cap.head_budget_schedule.tolist() == [[8, 8, 8, 8]]

    # Empty groups & short < compress_ratio edge cases.
    comp_short = compress_qsa_index_keys_v80(k_raw[:, :2, :], compress_ratio=4)
    assert comp_short["compressed_keys"].shape == (2, 0, 8)
    empty_sel = select_qsa_topk_groups_exact_v80(q_idx, comp_short["compressed_keys"], tree, topk_groups=4)
    assert empty_sel["selected_groups"].shape == (2, 12, 0)

    # Rule 6 Module #61 per-head adaptive allocator strictly beats uniform on heterogeneous J, C!
    j_het = torch.tensor([[10.0, 2.0, 0.5, 0.1], [8.0, 4.0, 0.4, 0.2]], dtype=torch.float32)
    c_het = torch.tensor([[5.0, 1.5, 0.8, 0.3], [3.0, 2.0, 0.5, 0.2]], dtype=torch.float32)
    hb_sched = calibrate_qsa_head_budgets_v80(
        j_het, c_het, total_budget=64, decay_exponent_p=1.5, min_head_budget=2, max_head_budget=20
    )
    assert hb_sched.budget_policy == "lean_m61_sensitivity_optimal"
    assert hb_sched.strictly_beats_uniform is True
    assert hb_sched.optimal_proxy_error < hb_sched.uniform_proxy_error
    assert int(hb_sched.head_budget_schedule.sum().item()) == 64
    assert int(hb_sched.head_budget_schedule.amin().item()) >= 2
    assert int(hb_sched.head_budget_schedule.amax().item()) <= 20
    assert (
        validate_head_budget_manifest_v80(
            hb_sched.to_manifest_dict(), num_qsa_layers=2, num_heads=4, require_calibrated=True
        )["production_certified"]
        is True
    )
    # Zero-remainder edge case (`total_budget == L*H*min_head_budget`).
    hb_min = calibrate_qsa_head_budgets_v80(j_het, c_het, total_budget=16, min_head_budget=2)
    assert int(hb_min.head_budget_schedule.sum().item()) == 16

    # QSADyadicIndexerV80 wrapper with HeadBudgetScheduleV80, raw Tensor, and fallback.
    cfg = Qwen4OptionCConfigV80.mini_smoke_v80()
    idx_mod = QSADyadicIndexerV80(cfg, head_budget_schedule=hb_sched, layer_idx=0, dtype=torch.float32)
    assert idx_mod.budget_policy == "lean_m61_sensitivity_optimal"
    assert torch.equal(idx_mod.head_budgets, hb_sched.layer_budgets(0))
    x_seq = torch.randn((2, 32, cfg.hidden_size), generator=gen, dtype=torch.float32)
    fwd = idx_mod(x_seq)
    assert fwd["selected_groups"].shape == (2, 32, 4)
    q_p, k_p = idx_mod.project_qk(x_seq)
    assert idx_mod.score(q_p, k_p).shape == (2, 32, 32)
    idx_tensor = QSADyadicIndexerV80(
        cfg, head_budget_schedule=torch.tensor([4, 4, 4, 4], dtype=torch.int32), dtype=torch.float32
    )
    assert idx_tensor.budget_policy == "lean_m61_sensitivity_optimal"
    idx_fb = QSADyadicIndexerV80(cfg, dtype=torch.float32)
    assert idx_fb.budget_policy == "uniform_uncalibrated_fallback"

    # Error checks in qsa_dyadic_box.
    with pytest.raises(ValueError, match="Expected q_idx"):
        qsa_indexer_score_v80(torch.zeros((2, 4, 8)), k_raw)
    with pytest.raises(ValueError, match="Batch or indexer_head_dim"):
        qsa_indexer_score_v80(q_idx, torch.zeros((1, 4, 8)))
    with pytest.raises(ValueError, match="matching box_lo"):
        qsa_box_upper_bound_v80(q_idx, tree["leaf_lo"], tree["leaf_lo"][:, :2, :])
    with pytest.raises(ValueError, match="non-empty 3D"):
        compress_qsa_index_keys_v80(torch.zeros((2, 0, 8)))
    with pytest.raises(ValueError, match="compress_ratio"):
        compress_qsa_index_keys_v80(k_raw, compress_ratio=0)
    with pytest.raises(ValueError, match="leaf_size"):
        build_qsa_dyadic_box_tree_v80(comp["compressed_keys"], leaf_size=0)
    with pytest.raises(ValueError, match="topk_groups"):
        select_qsa_topk_groups_exact_v80(q_idx, comp["compressed_keys"], tree, topk_groups=0)
    with pytest.raises(ValueError, match="total_budget"):
        calibrate_qsa_head_budgets_v80(j_het, c_het, total_budget=4, min_head_budget=2)
    with pytest.raises(ValueError, match="max_head_budget"):
        calibrate_qsa_head_budgets_v80(j_het, c_het, total_budget=100, min_head_budget=2, max_head_budget=4)


def test_moe_coactivation_merge_ridge_w8_and_lagrange_dual() -> None:
    gen = torch.Generator().manual_seed(53)
    e_log, e_phys, d_model, f_dim, top_k, n_tok = 16, 6, 24, 12, 4, 48
    # Construct clustered teacher experts (6 clusters with slight perturbations) so merging is well-conditioned.
    base_gu = torch.randn((e_phys, 2 * f_dim, d_model), generator=gen, dtype=torch.float32) * 0.25
    base_dn = torch.randn((e_phys, d_model, f_dim), generator=gen, dtype=torch.float32) * 0.25
    gu_list, dn_list = [], []
    for i in range(e_log):
        c = i % e_phys
        gu_list.append(base_gu[c] + 0.02 * torch.randn((2 * f_dim, d_model), generator=gen))
        dn_list.append(base_dn[c] + 0.02 * torch.randn((d_model, f_dim), generator=gen))
    gate_up = torch.stack(gu_list, dim=0)
    down = torch.stack(dn_list, dim=0)
    router_w = torch.randn((e_log, d_model), generator=gen, dtype=torch.float32) * 0.5
    sh_gate_w = torch.randn((1, d_model), generator=gen, dtype=torch.float32) * 0.2
    sh_gu_w = torch.randn((2 * f_dim, d_model), generator=gen, dtype=torch.float32) * 0.2
    sh_dn_w = torch.randn((d_model, f_dim), generator=gen, dtype=torch.float32) * 0.2
    calib_x = torch.randn((n_tok, d_model), generator=gen, dtype=torch.float32)

    # Full merge via router_weight -> returns ready MixedW8RoutedMoELayerV80 + exact Lean #60 certs!
    merged = merge_moe_layer_coactivation_v80(
        gate_up,
        down,
        calib_x,
        num_physical=e_phys,
        router_weight=router_w,
        top_k=top_k,
        shared_gate_weight=sh_gate_w,
        shared_gate_up_weight=sh_gu_w,
        shared_down_weight=sh_dn_w,
        dtype=torch.float32,
    )
    layer: MixedW8RoutedMoELayerV80 = merged["layer"]
    # P1-08: alias_map stored as 1-byte uint8 matching Lean #60 `41 * 256 B`!
    assert merged["alias_map"].dtype == torch.uint8 and merged["alias_map"].element_size() == 1
    assert merged["alias_map"].shape == (e_log,)
    assert merged["merge_report"]["rel_routed_l2_error"] < 0.15
    assert merged["merge_report"]["max_physical_active"] <= top_k
    coact = merged["coactivation_cert"]
    assert coact["decomposition_max_gap"] < 1.0e-11
    assert coact["jensen_min_margin"] >= -1.0e-11
    assert coact["mass_conservation_gap"] < 1.0e-12
    assert coact["max_physical_active"] <= top_k
    assert merged["router_margin_cert"]["certified_implies_match"] is True
    assert merged["router_margin_cert"]["exact_support_match_fraction"] == 1.0

    # Forward pass preserves logical-256 mass conservation and <= top_k active physical slots.
    y_moe, top_ids_out, beta_out = layer(calib_x.reshape(4, 12, d_model))
    assert y_moe.shape == (4, 12, d_model) and top_ids_out.shape == (4, 12, top_k)
    assert torch.allclose(beta_out.sum(dim=-1), torch.ones((4, 12)), atol=1.0e-5)
    assert int((beta_out > 0.0).sum(dim=-1).amax().item()) <= top_k

    # P2-03: trace-only merge WITHOUT router_weight fails closed; providing router_weight + explicit traces works!
    w_ex = torch.full((n_tok, top_k), 1.0 / float(top_k))
    ids_ex = torch.arange(top_k, dtype=torch.int64).unsqueeze(0).expand(n_tok, top_k)
    with pytest.raises(ValueError, match="router_weight is required"):
        merge_moe_layer_coactivation_v80(
            gate_up, down, calib_x, num_physical=e_phys, topk_ids=ids_ex, topk_weights=w_ex
        )
    merged_tr = merge_moe_layer_coactivation_v80(
        gate_up,
        down,
        calib_x,
        num_physical=e_phys,
        router_weight=router_w,
        topk_ids=ids_ex,
        topk_weights=w_ex,
        dtype=torch.float32,
    )
    assert merged_tr["router_margin_cert"]["exact_support_match_fraction"] == 1.0
    raw_no_w8 = merge_logical_experts_coactivation_v80(
        gate_up, down, calib_x, ids_ex, w_ex, num_physical=e_phys, quantize_w8=False
    )
    assert raw_no_w8["gate_up_w8"] is None and raw_no_w8["down_w8"] is None

    # Closed-form ridge tests BOTH dual (N <= F) and primal (N > F) branches + token_weights!
    for n_r, f_r in ((10, 20), (30, 8)):
        xf = torch.randn((n_r, f_r), generator=gen, dtype=torch.float32)
        d_true = torch.randn((f_r, 6), generator=gen, dtype=torch.float32)
        d0 = torch.zeros_like(d_true)
        yt = xf @ d_true
        tw = torch.rand(n_r, generator=gen, dtype=torch.float32) + 0.5
        d_star = closed_form_down_proj_ridge_v80(xf, yt, d0, ridge_lambda=1.0e-6, token_weights=tw)
        err_before = float((yt - xf @ d0).norm().item())
        err_after = float((yt - xf @ d_star).norm().item())
        assert err_after < 1.0e-3 * err_before

    # W8 roundtrip accuracy check.
    w_test = torch.randn((8, 16), generator=gen, dtype=torch.float32)
    qc, qs = quantize_w8_per_row_v80(w_test)
    w_deq = dequantize_w8_per_row_v80(qc, qs, dtype=torch.float32)
    assert float((w_deq - w_test).abs().amax().item()) < 0.05

    # Lagrange dual exact Option C 40-layer allocation (34*72 + 6*64 = 2832 slots!) + P2-02 Astra witness!
    curves = [{64: 1.0 + 0.05 * i, 72: 1.0 + 0.05 * i - (0.01 * (i + 1))} for i in range(40)]
    dual_res = solve_lagrange_dual_allocation_v80(curves, total_slot_budget=34 * 72 + 6 * 64, min_slots_per_layer=64)
    assert dual_res["used_slots"] == 2832 and dual_res["exact_budget_met"] is True
    assert dual_res["slot_allocation"].count(72) == 34
    assert dual_res["slot_allocation"].count(64) == 6
    assert dual_res["dual_certified"] is True
    p = float(dual_res["dual_price"])
    for i, curve in enumerate(curves):
        xi = dual_res["slot_allocation"][i]
        for ej, lj in curve.items():
            assert curve[xi] + p * xi <= lj + p * ej + 1.0e-9

    # P2-02 witness: curves with negative marginal benefit for first 10 layers!
    c_p2 = [{64: 0.5, 72: 0.5 - 0.001 * (i - 9)} for i in range(40)]
    d_exact = solve_lagrange_dual_allocation_v80(
        c_p2, total_slot_budget=2832, min_slots_per_layer=64, exact_budget=True
    )
    assert d_exact["used_slots"] == 2832 and d_exact["exact_budget_met"] is True and d_exact["dual_certified"] is True
    d_ineq = solve_lagrange_dual_allocation_v80(
        c_p2, total_slot_budget=2832, min_slots_per_layer=64, exact_budget=False
    )
    assert d_ineq["used_slots"] == 2800 and d_ineq["dual_price"] == 0.0 and d_ineq["dual_certified"] is True
    with pytest.raises(ValueError, match="No exact-budget allocation"):
        solve_lagrange_dual_allocation_v80(
            [{64: 1.0}, {64: 1.0}], total_slot_budget=130, min_slots_per_layer=64, exact_budget=True
        )

    # Error guards in moe_merge_and_dual.
    with pytest.raises(ValueError, match="ndim >= 2"):
        quantize_w8_per_row_v80(torch.zeros(4))
    with pytest.raises(ValueError, match="Expected int8"):
        dequantize_w8_per_row_v80(torch.zeros((4, 4), dtype=torch.float32), torch.ones(4))
    with pytest.raises(ValueError, match="matching 2D"):
        certify_coactivation_variance_v80(
            torch.zeros(4),
            torch.zeros(4),
            torch.zeros(4),
            torch.zeros((4, 1, 2)),
            torch.zeros((4, 2, 2)),
            num_physical=2,
        )
    with pytest.raises(ValueError, match="E_logical must exceed"):
        certify_router_margin_stability_v80(torch.zeros((4, 4)), torch.zeros((4, 4)), top_k=4)
    with pytest.raises(ValueError, match="ridge_lambda"):
        closed_form_down_proj_ridge_v80(torch.zeros((4, 4)), torch.zeros((4, 2)), torch.zeros((4, 2)), ridge_lambda=0.0)
    with pytest.raises(ValueError, match="router_weight is required"):
        merge_moe_layer_coactivation_v80(gate_up, down, calib_x, num_physical=e_phys)
    with pytest.raises(ValueError, match="Invalid layer_losses"):
        solve_lagrange_dual_allocation_v80([], total_slot_budget=10)
    with pytest.raises(ValueError, match="no feasible slot choices"):
        solve_lagrange_dual_allocation_v80([{4: 1.0}], total_slot_budget=64, min_slots_per_layer=8)
    with pytest.raises(ValueError, match="No feasible allocation"):
        solve_lagrange_dual_allocation_v80([{64: 1.0}, {64: 1.0}], total_slot_budget=80, min_slots_per_layer=8)
    with pytest.raises(ValueError, match="Invalid MoE"):
        MixedW8RoutedMoELayerV80(16, 4, 2, 8, top_k=8)
    with pytest.raises(ValueError, match="Expected non-empty x"):
        layer(torch.zeros((2, 3, d_model + 1)))
    with pytest.raises(ValueError, match="token_chunk_size"):
        layer(torch.zeros((1, 2, d_model)), token_chunk_size=0)
    # R2-P0-01 + exact FP32 cached parity: chunked & token-by-token MoE match full prefill!
    x_par = torch.randn((1, 5, d_model), generator=gen, dtype=torch.float32)
    y_full, _, _ = layer(x_par, token_chunk_size=64)
    y_chk, _, _ = layer(x_par, token_chunk_size=2)
    y_step = torch.cat([layer(x_par[:, t : t + 1, :])[0] for t in range(5)], dim=1)
    assert float((y_full - y_chk).abs().max().item()) < 1.0e-5
    assert float((y_full - y_step).abs().max().item()) < 1.0e-5
    # Verify FP32 cached-vs-prefill parity on mini_smoke d=32, T=3 witness
    # (unscaled int8 weights yield O(1e6) activations where CPU GEMM vs GEMV differs by a few FP32 ULPs).
    m_32 = MixedW8RoutedMoELayerV80(32, 16, 8, 16, top_k=4, dtype=torch.float32)
    m_32.gate_up_w8.random_(-50, 50)
    m_32.down_w8.random_(-50, 50)
    x_3 = torch.randn((1, 3, 32), generator=gen, dtype=torch.float32)
    torch.testing.assert_close(
        m_32(x_3)[0],
        torch.cat([m_32(x_3[:, t : t + 1, :])[0] for t in range(3)], dim=1),
        rtol=1.0e-5,
        atol=1.0e-5,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_four_dtype_fakecuda_purity_all_five_core_modules(dtype: torch.dtype) -> None:
    """Verify ZERO CPU traps, ZERO lift_fresh H2D ops, and ZERO host syncs across all 4 dtypes on FakeCUDA."""
    cfg = Qwen4OptionCConfigV80.mini_smoke_v80()
    violations: list[str] = []

    class _StrictCudaTrap(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            op_name = str(func)
            if "lift_fresh" in op_name or "local_scalar_dense" in op_name:
                violations.append(op_name)
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and not out.is_cuda:
                violations.append(f"non_cuda:{op_name}")
            return out

    with FakeTensorMode(), torch.device("cuda"):
        dev = torch.device("cuda")
        # 1. Tiered PLE lookup + Layer-1 PLE injection
        sieve = verify_ple_prime_sieve_v80(
            base=cfg.ngram_vocab_size_base,
            num_heads=cfg.num_ple_heads,
            alignment=cfg.ple_alignment,
            num_shards=cfg.split_ngram_parts,
        )
        primes = sieve["primes"]
        offs, acc = [], 0
        for p in primes:
            offs.append(acc)
            acc += p
        bufs = PLEAddressingBuffersV80(
            layer_multipliers=torch.tensor([1000003, 987654321, 4294967291], device=dev, dtype=torch.int64),
            ngram_heads_offsets=torch.tensor(offs, device=dev, dtype=torch.int64),
            ngram_heads_vocab_sizes=torch.tensor(primes, device=dev, dtype=torch.int64),
            shard_rows=int(sieve["shard_rows"]),
            total_rows=int(sieve["aligned_rows"]),
            eos_token_id=99,
        )
        backing = torch.randn((bufs.total_rows, cfg.ple_head_dim), device=dev, dtype=dtype)
        hot_ids = torch.arange(min(16, bufs.total_rows), device=dev, dtype=torch.int64)
        ple = TieredPLETableV80(cfg, bufs, backing, hot_ids, hot_device=dev, dtype=dtype)
        hc = HyperConnectionRailV80(cfg, dtype=dtype)
        gdn = GDNRecurrentLayerV80(cfg, dtype=dtype)
        sched = torch.full((cfg.num_attention_heads,), 4, device=dev, dtype=torch.int32)
        qsa = QSADyadicIndexerV80(cfg, head_budget_schedule=sched, dtype=dtype)
        moe = MixedW8RoutedMoELayerV80(
            cfg.hidden_size,
            cfg.num_logical_experts,
            cfg.option_c_large_slots,
            cfg.moe_intermediate_size,
            top_k=cfg.num_experts_per_tok,
            dtype=dtype,
        )
        toks = torch.randint(0, cfg.vocab_size, (2, 16), device=dev, dtype=torch.int64)
        rails = torch.randn((2, 16, cfg.hc_count, cfg.hidden_size), device=dev, dtype=dtype)
        q_pos = torch.arange(16, device=dev, dtype=torch.int64)
        j_cal = torch.rand((2, cfg.num_attention_heads), device=dev, dtype=dtype) + 0.1
        c_cal = torch.rand((2, cfg.num_attention_heads), device=dev, dtype=dtype) + 0.1
        gu_m = torch.randn(
            (cfg.num_logical_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), device=dev, dtype=dtype
        )
        dn_m = torch.randn(
            (cfg.num_logical_experts, cfg.hidden_size, cfg.moe_intermediate_size), device=dev, dtype=dtype
        )
        cx_m = torch.randn((8, cfg.hidden_size), device=dev, dtype=dtype)
        tk_ids = torch.randint(0, cfg.num_logical_experts, (8, cfg.num_experts_per_tok), device=dev, dtype=torch.int64)
        tk_w = torch.full((8, cfg.num_experts_per_tok), 1.0 / float(cfg.num_experts_per_tok), device=dev, dtype=dtype)

        with _StrictCudaTrap():
            ple_emb = ple.lookup(toks)
            rails, _ = ple.ple_injection(rails, ple_emb)
            x_read, x_bar = hc.read(rails)
            gdn_out, gdn_s, gdn_c = gdn(x_read)
            rails = hc.inject(rails, x_bar, gdn_out)
            qsa_out = qsa(x_read, query_positions=q_pos, topk_groups=2)
            moe_out, top_ids, beta = moe(x_read)
            # P1-06: Rule 6 calibration AND coactivation expert merging are 100% FakeCUDA pure!
            hb_fake = calibrate_qsa_head_budget_schedule_v80(j_cal, c_cal, total_budget=32, min_head_budget=2)
            mg_fake = merge_logical_experts_coactivation_v80(
                gu_m, dn_m, cx_m, tk_ids, tk_w, num_physical=cfg.option_c_small_slots
            )

        assert violations == []
        assert rails.is_cuda and rails.dtype == dtype
        assert gdn_out.is_cuda and gdn_out.dtype == dtype and gdn_s.is_cuda and gdn_c.is_cuda
        assert qsa_out["selected_groups"].is_cuda and qsa_out["selected_groups"].shape == (2, 16, 2)
        assert moe_out.is_cuda and moe_out.dtype == dtype and top_ids.is_cuda and beta.is_cuda
        assert hb_fake["head_budget_schedule_tensor"].is_cuda and mg_fake["alias_map"].is_cuda

        # P0-01 + R3-P1-01: CPU-backed production PLE NEVER moves to CUDA & uses real static-shape async host prefetch!
        cpu_back = torch.empty((160_003_584, 128), device="cpu", dtype=dtype)
        hot_24 = torch.arange(1 << 24, device=dev, dtype=torch.int64)
        tiered_prod = TieredLosslessPLETableV80(cpu_back, hot_24, hot_device=dev)
        tiered_prod.to("cuda:0")
        assert tiered_prod.backing_table.device.type == "cpu"
        assert tiered_prod.hot_rows.is_cuda and tiered_prod.directory.is_cuda
        prod_row_ids_cpu = torch.randint(0, 160_003_584, (2, 16, 16), device="cpu", dtype=torch.int64)
        staged_cold = tiered_prod.prefetch_cold_rows_cpu(prod_row_ids_cpu, target_device=dev)
        prod_row_ids = prod_row_ids_cpu.to(device=dev)
        with _StrictCudaTrap():
            prod_out = tiered_prod.lookup(prod_row_ids, prefetched_cold_rows=staged_cold)
        assert violations == []
        assert prod_out["embeddings"].is_cuda and prod_out["embeddings"].dtype == dtype
        assert prod_out["embeddings"].shape == (2, 16, 16, 128) and prod_out["is_hit"].is_cuda

    # Also test concrete CPU backing + real host prefetch in FakeTensorMode(allow_non_fake_inputs=True) across 4 dtypes!
    concrete_cpu = torch.zeros((64, 16), device="cpu", dtype=dtype)
    with FakeTensorMode(allow_non_fake_inputs=True), torch.device("cuda"):
        t_host = TieredLosslessPLETableV80(
            concrete_cpu, torch.arange(16, device="cpu", dtype=torch.int64), hot_device="cuda"
        )
        assert t_host.backing_table.device.type == "cpu"
        rids_cpu = torch.arange(8, device="cpu", dtype=torch.int64).reshape(2, 4)
        staged_h = t_host.prefetch_cold_rows_cpu(rids_cpu, target_device="cuda")
        rids_gpu = rids_cpu.to(device="cuda")
        with _StrictCudaTrap():
            host_out = t_host.lookup(rids_gpu, prefetched_cold_rows=staged_h)
        assert violations == [] and host_out["embeddings"].is_cuda and host_out["embeddings"].dtype == dtype


def test_student_moe_32k_bounded_memory_fakecuda_v80() -> None:
    """R3-P0-01 & R3-P0-02: verify 32K MoE/HC, O6 saved_tensors (<20 MB vs 3.23 GB), W8 quant, & 256->72 merge peaks."""
    max_single = [0]

    class _MaxAllocMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            out = func(*args, **(kwargs or {}))
            if "view" in str(func) or "reshape" in str(func) or "alias" in str(func):
                return out
            items = out if isinstance(out, (tuple, list)) else (out,)
            for t in items:
                if isinstance(t, torch.Tensor):
                    nb = t.numel() * t.element_size()
                    if nb > max_single[0]:
                        max_single[0] = nb
            return out

    # 1. Exact FP64 analytical backward check for _W8AliasedRoutedBankFnV80 vs eager autograd!
    gen = torch.Generator().manual_seed(17)
    m_bwd = MixedW8RoutedMoELayerV80(16, 8, 4, 8, top_k=3, dtype=torch.float64, token_chunk_size=2)
    m_bwd.gate_up_w8.random_(-40, 40)
    m_bwd.down_w8.random_(-40, 40)
    xa = torch.randn((2, 5, 16), generator=gen, dtype=torch.float64, requires_grad=True)
    xb = xa.detach().clone().requires_grad_(True)
    gw = torch.randn((2, 5, 16), generator=gen, dtype=torch.float64)
    ya, _, _ = m_bwd(xa)
    (ya * gw).sum().backward()
    gxa, gra = xa.grad.clone(), m_bwd.router.weight.grad.clone()  # type: ignore[union-attr]
    m_bwd.zero_grad()
    x2d = xb.reshape(10, 16)
    tw, ti = torch.topk(torch.softmax(m_bwd.router(x2d).to(torch.float32), dim=-1), k=3, dim=-1, sorted=True)
    tw = (tw / tw.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)).to(torch.float64)
    pi = m_bwd.alias_map.to(torch.int64).index_select(0, ti.reshape(-1)).reshape(10, 3)
    gu_w = dequantize_w8_per_row_v80(m_bwd.gate_up_w8, m_bwd.gate_up_scales, dtype=torch.float64)
    dn_w = dequantize_w8_per_row_v80(m_bwd.down_w8, m_bwd.down_scales, dtype=torch.float64)
    rc = torch.zeros_like(x2d)
    for ki in range(3):
        gi, ui = (
            torch.bmm(x2d.unsqueeze(1), gu_w.index_select(0, pi[:, ki]).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        )
        oi = torch.bmm(
            (torch.nn.functional.silu(gi) * ui).unsqueeze(1), dn_w.index_select(0, pi[:, ki]).transpose(1, 2)
        ).squeeze(1)
        rc = rc + tw[:, ki : ki + 1] * oi
    sg, su = m_bwd.shared_gate_up(x2d).chunk(2, dim=-1)
    s_g = torch.sigmoid(m_bwd.shared_gate(x2d).to(torch.float32)).to(torch.float64)
    ((rc + s_g * m_bwd.shared_down(torch.nn.functional.silu(sg) * su)).reshape(2, 5, 16) * gw).sum().backward()
    assert float((gxa - xb.grad).abs().max().item()) / float(gxa.abs().max().item()) < 1.0e-12  # type: ignore[operator]
    assert float((gra - m_bwd.router.weight.grad).abs().max().item()) < 1.0e-12  # type: ignore[operator]

    # 2. Concrete chunked GDN + HC + PLE injection (no_grad & enable_grad) + compact history + R4-P1-05/P1-06!
    mini = Qwen4OptionCConfigV80.mini_smoke_v80()
    gdn_m = GDNRecurrentLayerV80(mini, dtype=torch.float32).eval()
    hc_m = HyperConnectionRailV80(mini, dtype=torch.float32).eval()
    xg = torch.randn((2, 19, mini.hidden_size), generator=gen, dtype=torch.float32)
    rl = torch.randn((2, 19, mini.hc_count, mini.hidden_size), generator=gen, dtype=torch.float32)
    pe = torch.randn((2, 19, mini.ple_embed_dim), generator=gen, dtype=torch.float32)
    bufs = _mini_ple_buffers(mini)
    back = torch.randn((bufs.total_rows, mini.ple_head_dim), generator=gen, dtype=torch.float32)
    ple_t = TieredPLETableV80(mini, bufs, back, torch.arange(8, dtype=torch.int64), dtype=torch.float32)
    with torch.no_grad():
        y_g1, s_g1, c_g1 = gdn_m(xg, token_chunk_size=1024)
        y_g2, s_g2, c_g2 = gdn_m(xg, token_chunk_size=5)
        assert float((y_g1 - y_g2).abs().max().item()) == 0.0
        assert float((s_g1 - s_g2).abs().max().item()) == 0.0 and float((c_g1 - c_g2).abs().max().item()) == 0.0
        assert c_g2.untyped_storage().nbytes() == c_g2.numel() * c_g2.element_size()
        xr1, xb1 = hc_m.read(rl, token_chunk_size=1024)
        xr2, xb2 = hc_m.read(rl, token_chunk_size=5)
        assert float((xr1 - xr2).abs().max().item()) == 0.0 and float((xb1 - xb2).abs().max().item()) == 0.0
        assert (
            float(
                (hc_m.inject(rl, xb1, xr1, token_chunk_size=1024) - hc_m.inject(rl, xb2, xr2, token_chunk_size=5))
                .abs()
                .max()
                .item()
            )
            == 0.0
        )
        pr1, ph1 = ple_t.ple_injection(rl, pe, token_chunk_size=1024)
        pr2, ph2 = ple_t.ple_injection(rl, pe, token_chunk_size=5)
        assert float((pr1 - pr2).abs().max().item()) == 0.0 and float((ph1 - ph2).abs().max().item()) == 0.0
        assert ph2.untyped_storage().nbytes() == ph2.numel() * ph2.element_size()
        w_q = torch.randn((100, 32), generator=gen, dtype=torch.float32)
        q1, s1 = quantize_w8_per_row_v80(w_q, row_chunk_size=1000)
        q2, s2 = quantize_w8_per_row_v80(w_q, row_chunk_size=13)
        assert torch.equal(q1, q2) and torch.equal(s1, s2)
        # Concrete TieredPLETableV80 async host prefetch bit-exact parity + R4-P1-05 strict dtype guard.
        toks_p = torch.randint(0, mini.vocab_size, (2, 7), generator=gen, dtype=torch.int64)
        staged = ple_t.prefetch_cold_rows_cpu(toks_p)
        assert torch.equal(ple_t.lookup(toks_p, prefetched_cold_rows=staged), ple_t.lookup(toks_p))
        with pytest.raises(ValueError, match="int32/int64"):
            ple_t.table.prefetch_cold_rows_cpu(torch.zeros((2, 2), dtype=torch.float32))
        with pytest.raises(ValueError, match="prefetched_cold_rows shape"):
            ple_t.table.lookup(
                torch.zeros((2, 2), dtype=torch.int64), prefetched_cold_rows=torch.zeros((2, 3, mini.ple_head_dim))
            )
        with pytest.raises(ValueError, match="prefetched_cold_rows dtype"):
            ple_t.table.lookup(
                torch.zeros((2, 2), dtype=torch.int64),
                prefetched_cold_rows=torch.zeros((2, 2, mini.ple_head_dim), dtype=torch.int8),
            )
        with pytest.raises(ValueError, match="prefetched_cold_rows dtype"):
            ple_t.table.lookup(
                torch.zeros((2, 2), dtype=torch.int64),
                prefetched_cold_rows=torch.zeros((2, 2, mini.ple_head_dim), dtype=torch.bfloat16),
            )
        with pytest.raises(ValueError, match="token_chunk_size"):
            ple_t.ple_injection(rl, pe, token_chunk_size=0)
        with pytest.raises(ValueError, match="token_chunk_size"):
            gdn_m(xg, token_chunk_size=0)
        with pytest.raises(ValueError, match="token_chunk_size"):
            hc_m.read(rl, token_chunk_size=0)
        with pytest.raises(ValueError, match="token_chunk_size"):
            hc_m.inject(rl, xb1, xr1, token_chunk_size=0)
        with pytest.raises(ValueError, match="row_chunk_size"):
            quantize_w8_per_row_v80(w_q, row_chunk_size=0)
    # Differentiable (enable_grad) chunked GDN (w/ checkpointing!), HC read/inject, and PLE injection!
    xg_g = xg.detach().clone().requires_grad_(True)
    rl_g = rl.detach().clone().requires_grad_(True)
    pe_g = pe.detach().clone().requires_grad_(True)
    y_gg, _, _ = gdn_m(xg_g, token_chunk_size=7)
    xr_g, xb_g = hc_m.read(rl_g, token_chunk_size=7)
    ri_g = hc_m.inject(rl_g, xb_g, xr_g, token_chunk_size=7)
    pr_g, _ = ple_t.ple_injection(ri_g, pe_g, token_chunk_size=7)
    (y_gg.sum() + pr_g.sum()).backward()
    assert xg_g.grad is not None and rl_g.grad is not None and pe_g.grad is not None
    # R4-P0-03(b) dtype-aware admission + R4-P1-06 QSA reload max_head_budget & manifest budget consistency!
    assert check_qwen4_admission_v80("construct", dtype=torch.bfloat16)["admitted"] is True
    assert check_qwen4_admission_v80("construct", dtype=torch.float32)["admitted"] is False
    assert check_qwen4_admission_v80("infer", dtype=torch.float32)["admitted"] is False
    assert check_qwen4_admission_v80("host_ple", dtype=torch.float32)["admitted"] is False
    assert check_qwen4_admission_v80("construct", mini, dtype=torch.float32)["admitted"] is True
    with pytest.raises(ValueError, match="Unsupported execution dtype"):
        check_qwen4_admission_v80("infer", dtype="int8")
    qsa_a = QSADyadicIndexerV80(mini, head_budget_schedule=torch.tensor([1, 1, 7, 6], dtype=torch.int32))
    qsa_b = QSADyadicIndexerV80(mini)
    assert qsa_a.max_head_budget == 7 and qsa_b.max_head_budget == 4
    qsa_b.load_state_dict(qsa_a.state_dict(), strict=True)
    assert qsa_b.max_head_budget == 7
    bad_m = {
        "budget_policy": "lean_m61_sensitivity_optimal",
        "head_budget_schedule": [[8, 8, 8, 8]],
        "total_budget": 16,
        "min_head_budget": 4,
        "decay_exponent_p": 1.0,
        "optimal_proxy_error": 1.0,
        "uniform_proxy_error": 2.0,
        "j_summary": {"min": 1.0, "max": 2.0, "mean": 1.5},
        "c_summary": {"min": 1.0, "max": 2.0, "mean": 1.5},
    }
    with pytest.raises(ValueError, match="total_budget"):
        validate_head_budget_manifest_v80(bad_m, num_qsa_layers=1, num_heads=4)
    with pytest.raises(ValueError, match="min_head_budget"):
        validate_head_budget_manifest_v80(
            {**bad_m, "total_budget": 32, "min_head_budget": 12}, num_qsa_layers=1, num_heads=4
        )
    with pytest.raises(ValueError, match="max_head_budget"):
        validate_head_budget_manifest_v80(
            {**bad_m, "total_budget": 32, "max_head_budget": 4}, num_qsa_layers=1, num_heads=4
        )

    # 3. Production FakeCUDA simultaneous-storage & O6 saved_tensors_hooks proofs!
    import weakref as _weakref

    class _LiveUniqueStorage(TorchDispatchMode):
        def __init__(self, exclude_ids: set[int]) -> None:
            self.exclude = exclude_ids
            self.live: dict[int, tuple[object, int]] = {}
            self.cur = 0
            self.peak = 0

        def _track(self, obj: object) -> None:
            if isinstance(obj, torch.Tensor):
                st = obj.untyped_storage()
                sid = id(st)
                nb = st.nbytes()
                if sid in self.exclude or sid in self.live or nb == 0:
                    return
                self.cur += nb
                if self.cur > self.peak:
                    self.peak = self.cur

                def _fin(_r: object, _sid: int = sid, _nb: int = nb) -> None:
                    if _sid in self.live:
                        self.live.pop(_sid, None)
                        self.cur -= _nb

                self.live[sid] = (_weakref.ref(st, _fin), nb)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    self._track(item)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            out = func(*args, **(kwargs or {}))
            self._track(out)
            return out

    prod_cfg = Qwen4OptionCConfigV80()
    with FakeTensorMode(allow_non_fake_inputs=True), torch.device("cuda:0"):
        # 3a. O6 healing saved_tensors on production 64-slot MoE & 64-tok GDN!
        saved_bytes = [0]

        def _pack_hook(t: torch.Tensor) -> torch.Tensor:
            saved_bytes[0] += t.numel() * t.element_size()
            return t

        m64 = MixedW8RoutedMoELayerV80(2048, 256, 64, 512, top_k=8, dtype=torch.bfloat16)
        x64 = torch.empty((1, 64, 2048), device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
            y64, _, _ = m64(x64)
        assert y64.shape == (1, 64, 2048) and saved_bytes[0] < 20_000_000
        gdn_prod = GDNRecurrentLayerV80(prod_cfg, dtype=torch.bfloat16)
        gdn_p_ids = {id(p.untyped_storage()) for p in gdn_prod.parameters()}
        gdn_saved: dict[int, int] = {}

        def _gdn_pack(t: torch.Tensor) -> torch.Tensor:
            st = t.untyped_storage()
            if id(st) not in gdn_p_ids:
                gdn_saved[id(st)] = st.nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(_gdn_pack, lambda t: t):
            yg64, _, _ = gdn_prod(x64)
        assert yg64.shape == (1, 64, 2048) and sum(gdn_saved.values()) < 40_000_000

        # 3b. Production 32K HC read+inject & Layer-1 PLE simultaneous unique storage (was 24.085 GB!).
        hc_prod = HyperConnectionRailV80(prod_cfg, dtype=torch.bfloat16)
        ple_prod = Qwen4PLEInjectionV80(prod_cfg, dtype=torch.bfloat16)
        rails_32k = torch.empty((1, 32768, 4, 2048), device="cuda:0", dtype=torch.bfloat16)
        ple_32k = torch.empty((1, 32768, 2048), device="cuda:0", dtype=torch.bfloat16)
        with torch.no_grad():
            ex_hc = {id(t.untyped_storage()) for t in list(hc_prod.parameters()) + [rails_32k]}
            with _LiveUniqueStorage(ex_hc) as tr_hc:
                xr_p, xb_p = hc_prod.read(rails_32k)
                ri_p = hc_prod.inject(rails_32k, xb_p, xr_p)
            assert ri_p.shape == (1, 32768, 4, 2048) and tr_hc.peak < 1_500_000_000
            ex_ple = {id(t.untyped_storage()) for t in list(ple_prod.parameters()) + [rails_32k, ple_32k]}
            with _LiveUniqueStorage(ex_ple) as tr_ple:
                out_ple, nh_ple = ple_prod(rails_32k, ple_32k)
            assert out_ple.shape == (1, 32768, 4, 2048) and tr_ple.peak < 1_000_000_000
            assert nh_ple.untyped_storage().nbytes() == nh_ple.numel() * nh_ple.element_size()

        # 3c. Production 248320x2048 W8 quant peak (was 6.105 GB!).
        lm_w = torch.empty((248320, 2048), device="cuda:0", dtype=torch.bfloat16)
        max_single[0] = 0
        with _MaxAllocMode():
            qc_lm, qs_lm = quantize_w8_per_row_v80(lm_w)
        assert qc_lm.shape == (248320, 2048) and qs_lm.shape == (248320,) and max_single[0] <= 600_000_000

        # 3d. Production 256->72 BF16 MoE merge simultaneous unique storage MUST be < 2.0 GB (was 4.204 GB!).
        gu256 = torch.empty((256, 1024, 2048), device="cuda:0", dtype=torch.bfloat16)
        dn256 = torch.empty((256, 2048, 512), device="cuda:0", dtype=torch.bfloat16)
        cx_p = torch.empty((64, 2048), device="cuda:0", dtype=torch.bfloat16)
        tids_p = torch.zeros((64, 8), device="cuda:0", dtype=torch.int64)
        tws_p = torch.full((64, 8), 0.125, device="cuda:0", dtype=torch.bfloat16)
        ex_mg = {id(t.untyped_storage()) for t in (gu256, dn256, cx_p, tids_p, tws_p)}
        with _LiveUniqueStorage(ex_mg) as tr_mg:
            _ = merge_logical_experts_coactivation_v80(gu256, dn256, cx_p, tids_p, tws_p, num_physical=72)
        assert tr_mg.peak < 2_000_000_000

        # 3e. Production 32K 72-slot W8 MoE forward peak (was 4.83 GB!).
        moe_72 = MixedW8RoutedMoELayerV80(2048, 256, 72, 512, top_k=8, dtype=torch.bfloat16)
        x_32k = torch.empty((1, 32768, 2048), device="cuda:0", dtype=torch.bfloat16)
        max_single[0] = 0
        with _MaxAllocMode():
            out_32k, top_32k, beta_32k = moe_72(x_32k, token_chunk_size=128)
        assert out_32k.shape == (1, 32768, 2048) and top_32k.shape == (1, 32768, 8) and beta_32k.shape == (1, 32768, 72)
        assert max_single[0] <= 650_000_000


def test_core_module_edge_and_error_branches_v80() -> None:
    """Exercise remaining real boundary & validation branches across all 5 core modules."""
    # config_and_ledger: prime alignment rounding where aligned rows need split_ngram_parts rounding.
    cfg_align = Qwen4OptionCConfigV80(
        hidden_size=32,
        vocab_size=64,
        num_hidden_layers=4,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        indexer_head_dim=8,
        indexer_budget=16,
        qsa_box_leaf_size=4,
        max_resident_context=64,
        num_logical_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        option_c_large_slots=8,
        option_c_small_slots=6,
        option_c_num_small_layers=1,
        mtp_physical_slots=6,
        heads_per_ngram=1,
        ngram_vocab_size_base=2,
        ple_alignment=4,
        split_ngram_parts=6,
        ple_embed_dim=32,
        hot_ple_rows=4,
        vision_params=0,
    )
    led_a = compute_qwen4_option_c_ledger_v80(cfg_align)
    assert led_a["ple_total_rows"] == 12 and led_a["ple_prime_vocabs"] == [3, 5]

    # tiered_ple: remaining buffer/table/injection shape & dtype guards.
    cfg = Qwen4OptionCConfigV80.mini_smoke_v80()
    bufs = _mini_ple_buffers(cfg)
    with pytest.raises(ValueError, match="ngram_heads_offsets must be 1D int64"):
        PLEAddressingBuffersV80(
            bufs.layer_multipliers, torch.ones(4, dtype=torch.int32), bufs.ngram_heads_vocab_sizes, 4, 16
        )
    with pytest.raises(ValueError, match="ngram_heads_vocab_sizes must be 1D int64"):
        PLEAddressingBuffersV80(
            bufs.layer_multipliers, bufs.ngram_heads_offsets, torch.ones(4, dtype=torch.int32), 4, 16
        )
    bad_bufs = PLEAddressingBuffersV80(
        torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        bufs.ngram_heads_offsets,
        bufs.ngram_heads_vocab_sizes,
        bufs.shard_rows,
        bufs.total_rows,
    )
    with pytest.raises(ValueError, match="divisible by ngram_size - 1"):
        compute_ple_ngram_row_ids_v80(torch.tensor([[1, 2]], dtype=torch.int64), bad_bufs)
    with pytest.raises(ValueError, match="non-empty 2D"):
        TieredLosslessPLETableV80(torch.zeros((0, 4)), torch.empty(0, dtype=torch.int64))
    with pytest.raises(ValueError, match="1D int32/int64"):
        TieredLosslessPLETableV80(torch.zeros((8, 4)), torch.zeros((2, 2), dtype=torch.int64))
    tbl = TieredLosslessPLETableV80(torch.zeros((8, 4)), torch.arange(4, dtype=torch.int64))
    with pytest.raises(ValueError, match="int32/int64"):
        tbl.lookup(torch.zeros((2, 2), dtype=torch.float32))
    inj = Qwen4PLEInjectionV80(cfg, dtype=torch.float32)
    with pytest.raises(ValueError, match="Expected rails"):
        inj(torch.zeros((2, 4, 32)), torch.zeros((2, 4, 32)))
    with pytest.raises(ValueError, match="Incompatible rails/ple_embed"):
        inj(torch.zeros((2, 4, 4, 32)), torch.zeros((2, 4, 16)))
    with pytest.raises(ValueError, match="buffers.num_heads"):
        TieredPLETableV80(
            cfg,
            PLEAddressingBuffersV80(
                bufs.layer_multipliers, torch.zeros(2, dtype=torch.int64), torch.full((2,), 7, dtype=torch.int64), 4, 16
            ),
            torch.zeros((16, cfg.ple_head_dim)),
            torch.arange(4, dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="backing_table head dim"):
        TieredPLETableV80(cfg, bufs, torch.zeros((bufs.total_rows, 3)), torch.arange(4, dtype=torch.int64))

    # gdn_and_hc: incompatible gauge matrix shapes.
    with pytest.raises(ValueError, match="Incompatible gauge"):
        verify_gdn_gauge_and_contraction_v80(
            torch.zeros((4, 4)),
            torch.zeros((3, 3)),
            torch.zeros((4, 4)),
            torch.zeros(4),
            torch.zeros(4),
            torch.zeros(4),
            0.9,
            0.5,
        )

    # qsa_dyadic_box: non-power-of-two padding, include_fp_enclosure=False, 2D query_positions, validation guards.
    q_idx = torch.randn((2, 5, 4, 8), dtype=torch.float32)
    k_odd = torch.randn((2, 11, 8), dtype=torch.float32)  # 11 groups -> pads to 16 (4 leaves * 4)
    tree_odd = build_qsa_dyadic_box_tree_v80(k_odd, leaf_size=4)
    assert int(tree_odd["num_leaves"].item()) == 4 and int(tree_odd["padded_keys"].shape[1]) == 16
    ub_no_enc = qsa_box_upper_bound_v80(q_idx, tree_odd["leaf_lo"], tree_odd["leaf_hi"], include_fp_enclosure=False)
    assert ub_no_enc.shape == (2, 5, 4)
    q_pos_2d = torch.tensor([[12, 16, 20, 24, 40], [16, 20, 24, 32, 44]], dtype=torch.int64)
    sel_2d = select_qsa_topk_groups_exact_v80(
        q_idx, k_odd, tree_odd, topk_groups=3, query_positions=q_pos_2d, compress_ratio=4
    )
    assert sel_2d["selected_groups"].shape == (2, 5, 3)
    with pytest.raises(ValueError, match="Batch or indexer_head_dim"):
        qsa_box_upper_bound_v80(q_idx, torch.zeros((1, 4, 8)), torch.zeros((1, 4, 8)))
    with pytest.raises(ValueError, match="non-empty 3D"):
        build_qsa_dyadic_box_tree_v80(torch.zeros((0, 4, 8)))
    with pytest.raises(ValueError, match="matching 2D"):
        calibrate_qsa_head_budgets_v80(torch.ones(4), torch.ones(4), total_budget=16)
    with pytest.raises(ValueError, match="decay_exponent_p > 0"):
        calibrate_qsa_head_budgets_v80(torch.ones((1, 4)), torch.ones((1, 4)), total_budget=16, decay_exponent_p=0.0)

    # moe_merge_and_dual: norm_topk_prob=False, edge dual price, and remaining shape guards.
    moe_unnorm = MixedW8RoutedMoELayerV80(16, 8, 4, 8, top_k=2, norm_topk_prob=False, dtype=torch.float32)
    y_u, _, b_u = moe_unnorm(torch.randn((1, 3, 16)))
    assert y_u.shape == (1, 3, 16) and float(b_u.sum(dim=-1).amax().item()) <= 1.0 + 1.0e-5
    merge_moe_layer_coactivation_v80(
        torch.randn((8, 16, 16)),
        torch.randn((8, 16, 8)),
        torch.randn((6, 16)),
        num_physical=4,
        router_weight=torch.randn((8, 16)),
        top_k=2,
        norm_topk_prob=False,
        dtype=torch.float32,
    )
    # Dual allocation when all layers sit at max choice (p_hi finite, p_lo=0.0).
    dual_max = solve_lagrange_dual_allocation_v80(
        [{8: 2.0, 16: 1.0}, {8: 3.0, 16: 1.5}], total_slot_budget=32, min_slots_per_layer=8
    )
    assert dual_max["slot_allocation"] == [16, 16] and dual_max["dual_certified"] is True
    with pytest.raises(ValueError, match="Incompatible logical_outputs"):
        certify_coactivation_variance_v80(
            torch.zeros((2, 2), dtype=torch.int64),
            torch.ones((2, 2)),
            torch.zeros(4, dtype=torch.int64),
            torch.zeros((2, 3, 4)),
            torch.zeros((2, 2, 4)),
            num_physical=2,
        )
    with pytest.raises(ValueError, match="matching 2D"):
        certify_router_margin_stability_v80(torch.zeros((2, 4)), torch.zeros((2, 3)), top_k=2)
    with pytest.raises(ValueError, match="must be 2D"):
        closed_form_down_proj_ridge_v80(torch.zeros(4), torch.zeros((4, 2)), torch.zeros((4, 2)))
    with pytest.raises(ValueError, match="Incompatible shapes"):
        closed_form_down_proj_ridge_v80(torch.zeros((4, 3)), torch.zeros((4, 2)), torch.zeros((5, 2)))
    with pytest.raises(ValueError, match="Expected gate_up_proj"):
        merge_logical_experts_coactivation_v80(
            torch.zeros((4, 4)),
            torch.zeros((4, 4, 2)),
            torch.zeros((2, 4)),
            torch.zeros((2, 2), dtype=torch.int64),
            torch.ones((2, 2)),
            num_physical=2,
        )
    with pytest.raises(ValueError, match="Incompatible expert"):
        merge_logical_experts_coactivation_v80(
            torch.zeros((4, 5, 4)),
            torch.zeros((4, 4, 2)),
            torch.zeros((2, 4)),
            torch.zeros((2, 2), dtype=torch.int64),
            torch.ones((2, 2)),
            num_physical=2,
        )
    with pytest.raises(ValueError, match="must lie in"):
        merge_logical_experts_coactivation_v80(
            torch.zeros((4, 4, 4)),
            torch.zeros((4, 4, 2)),
            torch.zeros((2, 4)),
            torch.zeros((2, 2), dtype=torch.int64),
            torch.ones((2, 2)),
            num_physical=0,
        )
    with pytest.raises(ValueError, match="Incompatible calib_x"):
        merge_logical_experts_coactivation_v80(
            torch.zeros((4, 4, 4)),
            torch.zeros((4, 4, 2)),
            torch.zeros((2, 5)),
            torch.zeros((2, 2), dtype=torch.int64),
            torch.ones((2, 2)),
            num_physical=2,
        )
    # RoPE error & 1D position broadcast + GDN silu output gate + dual edge branches.
    with pytest.raises(ValueError, match="positive even int"):
        compute_qsa_rope_cos_sin_v80(torch.arange(4), 3)
    c_1d, s_1d = compute_qsa_rope_cos_sin_v80(torch.arange(8), 4)
    comp_b = compress_qsa_index_keys_v80(torch.randn(2, 8, 8), compress_ratio=4, cos=c_1d, sin=s_1d)
    assert comp_b["compressed_keys"].shape == (2, 2, 8)
    cfg_silu = Qwen4OptionCConfigV80.mini_smoke_v80()
    cfg_silu = Qwen4OptionCConfigV80(**{**cfg_silu.__dict__, "output_gate_type": "silu"})
    gdn_silu = GDNRecurrentLayerV80(cfg_silu, dtype=torch.float32)
    y_silu, _, _ = gdn_silu(torch.randn(1, 3, cfg_silu.hidden_size))
    assert y_silu.shape == (1, 3, cfg_silu.hidden_size)
    # Exact-budget dual when p_lo is -inf and p_hi is finite or both infinite (single choice per layer).
    d_single = solve_lagrange_dual_allocation_v80([{8: 1.0}, {8: 2.0}], total_slot_budget=16, min_slots_per_layer=8)
    assert d_single["dual_certified"] is True and d_single["dual_price"] == 0.0
    d_min_only = solve_lagrange_dual_allocation_v80(
        [{8: 1.0, 16: 2.0}, {8: 1.0, 16: 2.0}], total_slot_budget=16, min_slots_per_layer=8
    )
    assert d_min_only["dual_certified"] is True


def test_genuine_transformers_qwen4_operator_parity_v80() -> None:
    """Direct weight-transfer parity against genuine installed transformers 5.27.1 Qwen4Moe operators."""
    pytest.importorskip("transformers")
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextGatedDeltaNet,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextPLELayer,
        Qwen4MoeTextQSAIndexer,
        Qwen4MoeTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    torch.manual_seed(42)
    hf_cfg = Qwen4MoeTextConfig(
        hidden_size=32,
        vocab_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        eos_token_id=127,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
        },
    )
    our_cfg = Qwen4OptionCConfigV80.from_hf_config_dict(hf_cfg.to_dict())
    assert our_cfg.num_qsa_main_layers == 1 and our_cfg.output_gate_type == "sigmoid"

    with torch.no_grad():
        x = torch.randn(2, 8, 32)
        rails = torch.randn(2, 8, 4, 32)
        # 1. GDN
        hf_gdn = Qwen4MoeTextGatedDeltaNet(hf_cfg, layer_idx=0).eval()
        our_gdn = GDNRecurrentLayerV80(our_cfg, dtype=torch.float32).eval()
        for nm in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "conv1d"):
            getattr(our_gdn, nm).weight.copy_(getattr(hf_gdn, nm).weight)
        our_gdn.A_log.copy_(hf_gdn.A_log)
        our_gdn.dt_bias.copy_(hf_gdn.dt_bias)
        our_gdn.norm_weight.copy_(hf_gdn.norm.weight)
        assert float((hf_gdn(x) - our_gdn(x)[0]).abs().max().item()) < 1.0e-5

        # 2. HC read + inject
        hf_hc = Qwen4MoeTextGatedResidual(hf_cfg, use_combine=True).eval()
        our_hc = HyperConnectionRailV80(our_cfg, dtype=torch.float32).eval()
        our_hc.norm_weight.copy_(hf_hc.hc_norm.weight)
        our_hc.mix_down.weight.copy_(hf_hc.input_mix_weight_down.weight)
        our_hc.mix_up.weight.copy_(hf_hc.input_mix_weight_up.weight)
        our_hc.inject_proj.weight.copy_(hf_hc.block_inject_weight.weight)
        hf_mix, _, hf_inj = hf_hc(rails.reshape(2, 8, 128))
        our_mix, our_bar = our_hc.read(rails)
        sub = torch.randn(2, 8, 32)
        assert float((hf_mix - our_mix).abs().max().item()) < 1.0e-6
        assert (
            float(
                ((rails + hf_inj.unsqueeze(-1) * sub.unsqueeze(2)) - our_hc.inject(rails, our_bar, sub))
                .abs()
                .max()
                .item()
            )
            < 1.0e-6
        )

        # 3. PLE addressing + PLE injection
        hf_ple = Qwen4MoeTextPLELayer(hf_cfg, layer_idx=1, ple_layer_index=0).eval()
        our_ple = Qwen4PLEInjectionV80(our_cfg, dtype=torch.float32).eval()
        our_ple.key_proj.weight.copy_(hf_ple.key_proj.weight)
        our_ple.value_proj.weight.copy_(hf_ple.value_proj.weight)
        our_ple.conv1d.weight.copy_(hf_ple.conv1d.weight)
        our_ple.q_norm.copy_(hf_ple.norm_query.weight)
        our_ple.k_norm.copy_(hf_ple.norm_key.weight)
        our_ple.out_norm.copy_(hf_ple.norm_conv.weight)
        toks = torch.tensor([[5, 12, 127, 9, 15, 42, 7, 3], [127, 4, 8, 16, 32, 127, 2, 6]], dtype=torch.long)
        tot_r = int(hf_ple.ple_embedding.ngram_embedding.weight.shape[0])
        bufs = PLEAddressingBuffersV80(
            layer_multipliers=hf_ple.ple_embedding.layer_multipliers,
            ngram_heads_offsets=hf_ple.ple_embedding.ngram_heads_offsets,
            ngram_heads_vocab_sizes=hf_ple.ple_embedding.ngram_heads_vocab_sizes,
            shard_rows=tot_r // 4,
            total_rows=tot_r,
            eos_token_id=127,
        )
        addr = compute_ple_ngram_row_ids_v80(toks, bufs)
        our_emb = hf_ple.ple_embedding.ngram_embedding(addr["row_ids"]).flatten(-2)
        assert float((hf_ple.ple_embedding(toks, cache=None) - our_emb).abs().max().item()) == 0.0
        hf_delta = hf_ple(rails.reshape(2, 8, 128), toks, cache=None).reshape(2, 8, 4, 32)
        assert float((hf_delta - (our_ple(rails, our_emb)[0] - rails)).abs().max().item()) < 1.0e-5

        # 4. QSA Indexer + grouped RoPE
        hf_idx = Qwen4MoeTextQSAIndexer(hf_cfg, layer_idx=3).eval()
        our_idx = QSADyadicIndexerV80(our_cfg, dtype=torch.float32).eval()
        our_idx.index_qk_proj.weight.copy_(hf_idx.index_qk_proj.weight)
        our_idx.q_layernorm.copy_(hf_idx.q_layernorm.weight)
        our_idx.k_layernorm.copy_(hf_idx.k_layernorm.weight)
        pos = torch.arange(8).unsqueeze(0).expand(2, -1)
        cos_hf, sin_hf = Qwen4MoeTextRotaryEmbedding(hf_cfg)(x, pos)
        cos_o, sin_o = compute_qsa_rope_cos_sin_v80(pos, our_cfg.rotary_dim, rope_theta=our_cfg.rope_theta)
        assert float((cos_hf - cos_o).abs().max().item()) < 1.0e-6
        q_o, k_raw = our_idx.project_qk(x, cos=cos_o, sin=sin_o)
        k_c = our_idx.compress_keys(k_raw, cos=cos_o, sin=sin_o)["compressed_keys"]
        qh, kh = torch.split(hf_idx.index_qk_proj(x), [32, 8], dim=-1)
        qh = apply_rotary_pos_emb(hf_idx.q_layernorm(qh.reshape(2, 8, 4, 8)), cos=cos_hf, sin=sin_hf, unsqueeze_dim=2)
        kh_rot = apply_rotary_pos_emb(
            hf_idx.k_layernorm(kh.reshape(2, 2, 4, 8).float().mean(dim=2)).unsqueeze(2),
            cos=cos_hf[:, 0::4],
            sin=sin_hf[:, 0::4],
            unsqueeze_dim=2,
        ).squeeze(2)
        sc_hf = torch.matmul(qh.float(), kh_rot.transpose(-1, -2).float().unsqueeze(1)).relu().sum(dim=-2) / math.sqrt(
            8
        )
        assert float((sc_hf - qsa_indexer_score_v80(q_o, k_c)).abs().max().item()) < 1.0e-5


def test_lever1_per_slot_cv_sinkhorn_and_shared_absorption_v80() -> None:
    """Verify Lever 1: spherical Lloyd + Sinkhorn align + per-slot CV ridge + fail-closed shared_down absorption."""
    gen = torch.Generator(device="cpu").manual_seed(202661)
    e_log, e_phys, top_k, d_m, f_dim = 16, 4, 2, 16, 12
    topic_gu = torch.randn((e_phys, 2 * f_dim, d_m), generator=gen, dtype=torch.float32) * 0.25
    topic_dn = torch.randn((e_phys, d_m, f_dim), generator=gen, dtype=torch.float32) * 0.25
    gu_l, dn_l = [], []
    for e in range(e_log):
        c = e % e_phys
        ge = topic_gu[c] + 0.04 * torch.randn((2 * f_dim, d_m), generator=gen)
        de = topic_dn[c] + 0.04 * torch.randn((d_m, f_dim), generator=gen)
        if e >= e_phys:
            perm = torch.randperm(f_dim, generator=gen)
            gg, uu = ge.chunk(2, dim=0)
            ge = torch.cat([gg[perm], uu[perm]], dim=0)
            de = de[:, perm]
        gu_l.append(ge)
        dn_l.append(de)
    gu, dn = torch.stack(gu_l, dim=0), torch.stack(dn_l, dim=0)
    router_w = torch.randn((e_log, d_m), generator=gen, dtype=torch.float32) * 0.4
    sh_g = torch.randn((1, d_m), generator=gen, dtype=torch.float32) * 0.2
    sh_gu = torch.randn((2 * f_dim, d_m), generator=gen, dtype=torch.float32) * 0.2
    sh_dn = torch.randn((d_m, f_dim), generator=gen, dtype=torch.float32) * 0.2
    x_cal = torch.randn((64, d_m), generator=gen, dtype=torch.float32)
    x_ev = torch.randn((32, d_m), generator=gen, dtype=torch.float32)

    # 1. Batched PCG vs exact batched Cholesky & primal (N > f) vs dual (N <= f) ridge branches.
    xm = torch.randn((3, 10, 10), generator=gen, dtype=torch.float64)
    a_spd = torch.bmm(xm, xm.transpose(1, 2)) + 2.0 * torch.eye(10, dtype=torch.float64).unsqueeze(0)
    rhs = torch.randn((3, 10, 4), generator=gen, dtype=torch.float64)
    sol_chol = batched_spd_solve_f64_v80(a_spd, rhs)
    sol_pcg = batched_pcg_spd_solve_f64_v80(a_spd, rhs, steps=24)
    assert float((sol_chol - sol_pcg).abs().max().item()) < 1.0e-10
    phi_p = torch.randn((2, 24, 6), generator=gen, dtype=torch.float32)
    d_true = torch.randn((2, 6, 4), generator=gen, dtype=torch.float32)
    d_primal = batched_slot_ridge_f64_v80(
        phi_p, torch.bmm(phi_p, d_true), torch.zeros_like(d_true), torch.full((2,), 1.0e-3)
    )
    assert float((d_primal.to(torch.float32) - d_true).abs().max().item()) < 5.0e-3

    # 2. Full Lever 1 merge on permuted clusters + held-out val_rel_routed_l2_error + fail-closed shared absorption.
    res = merge_moe_layer_coactivation_v80(
        gu,
        dn,
        x_cal,
        num_physical=e_phys,
        router_weight=router_w,
        top_k=top_k,
        shared_gate_weight=sh_g,
        shared_gate_up_weight=sh_gu,
        shared_down_weight=sh_dn,
        absorb_shared_residual=True,
        dtype=torch.float32,
    )
    rep = res["merge_report"]
    assert "val_rel_routed_l2_error" in rep and rep["val_rel_routed_l2_error"] < 0.35
    assert res["shared_absorption"] is not None
    assert res["shared_absorption"]["val_err_after"] <= res["shared_absorption"]["val_err_before"] + 1.0e-12

    # Verify held-out eval accuracy of merged student against teacher routed output.
    w_ev, ids_ev = torch.topk(torch.softmax(x_ev @ router_w.T, dim=-1), k=top_k, dim=-1, sorted=True)
    w_ev = w_ev / w_ev.sum(dim=-1, keepdim=True)
    yt_ev = torch.zeros_like(x_ev)
    for ki in range(top_k):
        ei = ids_ev[:, ki]
        gi, ui = torch.bmm(x_ev.unsqueeze(1), gu[ei].transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        yt_ev += w_ev[:, ki : ki + 1] * torch.bmm(
            (torch.nn.functional.silu(gi) * ui).unsqueeze(1), dn[ei].transpose(1, 2)
        ).squeeze(1)
    y_st, _, _ = res["layer"](x_ev.unsqueeze(0))
    sg_e, su_e = torch.nn.functional.linear(x_ev, sh_gu).chunk(2, dim=-1)
    y_sh_e = torch.sigmoid(torch.nn.functional.linear(x_ev, sh_g)) * torch.nn.functional.linear(
        torch.nn.functional.silu(sg_e) * su_e, res["layer"].shared_down.weight
    )
    assert float(((y_st.squeeze(0) - y_sh_e) - yt_ev).norm().item() / yt_ev.norm().item()) < 0.35

    # 3. Edge/error branches: small N_tok < 8 (no CV split), invalid ridge_lambda, invalid shared absorption shape.
    w_s, ids_s = w_ev[:4], ids_ev[:4]
    rep_sm = merge_logical_experts_coactivation_v80(
        gu, dn, x_ev[:4], ids_s, w_s, num_physical=e_phys, quantize_w8=False
    )
    assert rep_sm["val_rel_routed_l2_error"] == rep_sm["rel_routed_l2_error"]
    abs_sm = absorb_shared_down_residual_v80(x_ev[:4], torch.randn((4, d_m), generator=gen), sh_g, sh_gu, sh_dn)
    assert abs_sm["val_err_after"] <= abs_sm["val_err_before"] + 1.0e-12
    with pytest.raises(ValueError, match="ridge_lambda"):
        merge_logical_experts_coactivation_v80(gu, dn, x_ev[:4], ids_s, w_s, num_physical=e_phys, ridge_lambda=0.0)
    with pytest.raises(ValueError, match="matching 2D"):
        absorb_shared_down_residual_v80(x_ev[:4], torch.zeros((3, d_m)), sh_g, sh_gu, sh_dn)

    # 4. FakeCUDA purity of absorb_shared_down_residual_v80 (0 lift_fresh / host sync traps).
    violations: list[str] = []

    class _Trap(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            nm = str(func)
            if "local_scalar_dense" in nm or "lift_fresh" in nm or "nonzero" in nm:
                violations.append(nm)
            return func(*args, **(kwargs or {}))

    with FakeTensorMode(), torch.device("cuda:0"):
        xf = torch.empty((16, d_m), dtype=torch.bfloat16)
        rf = torch.empty((16, d_m), dtype=torch.bfloat16)
        with _Trap():
            af = absorb_shared_down_residual_v80(
                xf,
                rf,
                torch.empty((1, d_m), dtype=torch.bfloat16),
                torch.empty((2 * f_dim, d_m), dtype=torch.bfloat16),
                torch.empty((d_m, f_dim), dtype=torch.bfloat16),
            )
    assert violations == [] and af["shared_down_weight"].is_cuda


def test_lever1_fp32_cv_and_single_ozaki_fp64_refit_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FP32 warm-started inner CV grid + deferred single exact Ozaki FP64 refit per chunk (16x fewer FP64)."""
    import chord_v80.qwen4_moe_transpile.moe_merge_solvers as solvers_mod
    from chord_v80.qwen4_moe_transpile.moe_merge_solvers import (
        absorb_shared_down_residual_v80,
        batched_pcg_spd_solve_v80,
        batched_spd_solve_f64_v80,
        merge_logical_experts_coactivation_v80,
    )

    gen = torch.Generator(device="cpu").manual_seed(202693)
    xm = torch.randn((3, 12, 12), generator=gen, dtype=torch.float64)
    a_spd = torch.bmm(xm, xm.transpose(1, 2)) + 1.5 * torch.eye(12, dtype=torch.float64).unsqueeze(0)
    rhs = torch.randn((3, 12, 5), generator=gen, dtype=torch.float64)
    sol_chol = batched_spd_solve_f64_v80(a_spd, rhs)
    sol_f32 = batched_pcg_spd_solve_v80(a_spd.to(torch.float32), rhs.to(torch.float32), steps=20, dtype=torch.float32)
    sol_ws = batched_pcg_spd_solve_v80(
        a_spd.to(torch.float32), rhs.to(torch.float32), steps=8, dtype=torch.float32, x_init=sol_f32
    )
    assert float((sol_chol - sol_f32.to(torch.float64)).abs().max().item()) < 5.0e-5
    assert float((sol_chol - sol_ws.to(torch.float64)).abs().max().item()) < 1.0e-5

    # Spy batched_slot_ridge_f64_v80: must be called ONCE per 8-slot chunk (not 16x!) and ONCE in shared absorb.
    f64_calls: list[tuple[int, int, int]] = []
    orig_f64 = solvers_mod.batched_slot_ridge_f64_v80

    def _spy_f64(phi_c: torch.Tensor, y_c: torch.Tensor, d0_c: torch.Tensor, lam_c: torch.Tensor) -> torch.Tensor:
        f64_calls.append((int(phi_c.shape[0]), int(phi_c.shape[1]), int(phi_c.shape[2])))
        return orig_f64(phi_c, y_c, d0_c, lam_c)

    monkeypatch.setattr(solvers_mod, "batched_slot_ridge_f64_v80", _spy_f64)
    e_log, e_phys, f_dim, d_m, top_k = 16, 10, 8, 12, 4
    gu = torch.randn((e_log, 2 * f_dim, d_m), generator=gen, dtype=torch.float32) * 0.25
    dn = torch.randn((e_log, d_m, f_dim), generator=gen, dtype=torch.float32) * 0.25
    # Test BOTH dual (N_tr = 6 <= f=8) and primal (N_tr = 24 > f=8) CV paths.
    for n_tok in (8, 32):
        f64_calls.clear()
        x_cal = torch.randn((n_tok, d_m), generator=gen, dtype=torch.float32)
        logits = torch.randn((n_tok, e_log), generator=gen, dtype=torch.float32)
        w_t, ids_t = torch.topk(torch.softmax(logits, dim=-1), k=top_k, dim=-1, sorted=True)
        w_t = w_t / w_t.sum(dim=-1, keepdim=True)
        rep = merge_logical_experts_coactivation_v80(gu, dn, x_cal, ids_t, w_t, num_physical=e_phys)
        assert f64_calls == [(8, n_tok, f_dim), (2, n_tok, f_dim)]
        assert rep["val_rel_routed_l2_error"] >= 0.0

        f64_calls.clear()
        sh_g = torch.randn((1, d_m), generator=gen, dtype=torch.float32) * 0.2
        sh_gu = torch.randn((2 * f_dim, d_m), generator=gen, dtype=torch.float32) * 0.2
        sh_dn = torch.randn((d_m, f_dim), generator=gen, dtype=torch.float32) * 0.2
        res_abs = absorb_shared_down_residual_v80(
            x_cal, torch.randn((n_tok, d_m), generator=gen, dtype=torch.float32), sh_g, sh_gu, sh_dn
        )
        assert f64_calls == [(1, n_tok, f_dim)]
        assert res_abs["val_err_after"] <= res_abs["val_err_before"] + 1.0e-12


def test_student_checkpoint_save_load_and_cli_roundtrip_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bit-exact pre-/post-O6 student .pt persistence, external HF PLE reload, error paths & CLI flags."""
    import json

    import chord_v80.qwen4_moe_transpile.cli as cli_mod
    import chord_v80.qwen4_moe_transpile.student_checkpoint as ckpt_mod
    from chord_v80.qwen4_moe_transpile import (
        STUDENT_CHECKPOINT_FORMAT_V80,
        AdaptedLogicalMoEV80,
        FastQwen4DecodeEngineV80,
        build_mini_qwen4_config_v80,
        build_mini_qwen4_teacher_v80,
        build_option_c_student_streaming_v80,
        load_qwen4_student_checkpoint_v80,
        main_qwen4_moe_transpile_v80,
        run_loaded_student_checkpoint_v80,
        run_safetensors_dir_transpile_v80,
        run_selective_o6_healing_v80,
        save_qwen4_student_checkpoint_v80,
        write_safetensors_file_v80,
    )

    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=202694, device="cpu", dtype=torch.bfloat16)
    gen = torch.Generator(device="cpu").manual_seed(202695)
    cal_ids = torch.randint(0, cfg.vocab_size, (2, 12), generator=gen, dtype=torch.int64)
    ev_ids = torch.randint(0, cfg.vocab_size, (2, 12), generator=gen, dtype=torch.int64)
    built = build_option_c_student_streaming_v80(teacher, cal_ids, quantize_w8=True, enforce_admission=True)
    student = built["student"]

    # 1. Pre-O6 inline roundtrip: bit-exact logits, hidden & MTP draft logits.
    pre_pt = tmp_path / "student_pre.pt"
    sv_pre = save_qwen4_student_checkpoint_v80(student, pre_pt, metadata={"stage": "pre_o6"})
    assert sv_pre["format_version"] == STUDENT_CHECKPOINT_FORMAT_V80 and sv_pre["ple_backing_inline"] is True
    assert sv_pre["adapted_layer_count"] == 0 and sv_pre["size_bytes"] > 0
    re_pre, info_pre = load_qwen4_student_checkpoint_v80(pre_pt, device="cpu")
    assert info_pre["metadata"]["stage"] == "pre_o6" and info_pre["adapted_layer_count"] == 0
    with torch.no_grad():
        o0, o1 = student(ev_ids), re_pre(ev_ids)
        assert float((o0["logits"].float() - o1["logits"].float()).abs().max().item()) == 0.0
        assert float((o0["hidden"].float() - o1["hidden"].float()).abs().max().item()) == 0.0
        m0 = student.draft_mtp(o0["hidden"][:, :-1, :], ev_ids[:, 1:])
        m1 = re_pre.draft_mtp(o1["hidden"][:, :-1, :], ev_ids[:, 1:])
        assert float((m0["draft_logits"].float() - m1["draft_logits"].float()).abs().max().item()) == 0.0

    # 2. Post-O6 (with main + MTP AdaptedLogicalMoEV80) roundtrip + FastQwen4DecodeEngineV80 exact parity.
    run_selective_o6_healing_v80(student, teacher, cal_ids, ev_ids, steps=1, lr=1.0e-3, rollback_safe=False)
    assert student.mtp_block is not None
    student.mtp_block.moe_block = AdaptedLogicalMoEV80(student.mtp_block.moe_block, rank=2, num_adapted_slots=2)
    post_pt = tmp_path / "student_post_o6.pt"
    sv_post = save_qwen4_student_checkpoint_v80(student, post_pt)
    assert sv_post["adapted_layer_count"] == cfg.num_hidden_layers
    re_post, info_post = load_qwen4_student_checkpoint_v80(post_pt, device="cpu")
    assert info_post["adapted_layer_count"] == cfg.num_hidden_layers
    assert isinstance(re_post.mtp_block.moe_block, AdaptedLogicalMoEV80)
    with torch.no_grad():
        p0, p1 = student(ev_ids), re_post(ev_ids)
        assert float((p0["logits"].float() - p1["logits"].float()).abs().max().item()) == 0.0
        eng0 = FastQwen4DecodeEngineV80(student, batch_size=1, max_ctx=32, enable_cuda_graph=False)
        eng1 = FastQwen4DecodeEngineV80(re_post, batch_size=1, max_ctx=32, enable_cuda_graph=False)
        g0 = eng0.generate_greedy_tokens(ev_ids[:1, :6], eos_ids=set(), max_new_tokens=4)
        g1 = eng1.generate_greedy_tokens(ev_ids[:1, :6], eos_ids=set(), max_new_tokens=4)
        assert g0["generated_token_ids"] == g1["generated_token_ids"]

    # 3. External HF safetensors PLE reference (save_ple_backing=False -> zero 41GB duplication!).
    hf_ple_dir = tmp_path / "hf_ple_src"
    hf_ple_dir.mkdir()
    write_safetensors_file_v80(
        hf_ple_dir / "model.safetensors",
        {
            "model.layers.1.ple.ple_embedding.layer_multipliers": student.ple_layer_multipliers,
            "model.layers.1.ple.ple_embedding.ngram_heads_offsets": student.ple_ngram_heads_offsets,
            "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": student.ple_ngram_heads_vocab_sizes,
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight": student.ple_table.backing_table,
        },
    )
    ext_pt = tmp_path / "student_ext_ple.pt"
    orig_hot = student.ple_table.hot_rows.clone()
    orig_logits_ext = student(ev_ids)["logits"].float().clone()
    sv_ext = save_qwen4_student_checkpoint_v80(
        student, ext_pt, source_checkpoint_dir=hf_ple_dir, save_ple_backing=False, release_student=True
    )
    assert sv_ext["ple_backing_inline"] is False and sv_ext["hot_rows_omitted"] is True
    assert int(student.ple_table.backing_table.shape[0]) == 0
    raw_ext_check = torch.load(ext_pt, map_location="cpu", weights_only=True)
    assert "ple_table.hot_rows" not in raw_ext_check["state_dict"]
    re_ext, info_ext = load_qwen4_student_checkpoint_v80(ext_pt, device="cpu")
    assert info_ext["ple_backing_inline"] is False and info_ext["hot_rows_omitted"] is True
    assert float((re_ext.ple_table.hot_rows.float() - orig_hot.float()).abs().max().item()) == 0.0
    with torch.no_grad():
        assert float((orig_logits_ext - re_ext(ev_ids)["logits"].float()).abs().max().item()) == 0.0
    # Empty hot-row reconstruction branch & fail-closed state_dict mismatch branch.
    ckpt_mod._reconstruct_hot_ple_rows_v80(
        re_ext.ple_table.backing_table,
        torch.full((int(re_ext.ple_table.backing_table.shape[0]),), -1, dtype=torch.int32),
        torch.empty((0, int(re_ext.ple_table.backing_table.shape[1])), dtype=re_ext.ple_table.hot_rows.dtype),
    )
    bad_sd = tmp_path / "bad_sd.pt"
    raw_sd = torch.load(pre_pt, map_location="cpu", weights_only=True)
    raw_sd["state_dict"]["unexpected_key"] = torch.zeros(1)
    torch.save(raw_sd, bad_sd)
    with pytest.raises(RuntimeError, match="State dict mismatch"):
        load_qwen4_student_checkpoint_v80(bad_sd)

    # 4. Fail-closed error branches & helper edge cases.
    with pytest.raises(TypeError, match="Qwen4OptionCModelV80"):
        save_qwen4_student_checkpoint_v80(object(), tmp_path / "bad.pt")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match="not found"):
        load_qwen4_student_checkpoint_v80(tmp_path / "missing.pt")
    bad_fmt = tmp_path / "bad_fmt.pt"
    torch.save({"format_version": "wrong"}, bad_fmt)
    with pytest.raises(ValueError, match="Unsupported"):
        load_qwen4_student_checkpoint_v80(bad_fmt)
    bad_inline = tmp_path / "bad_inline.pt"
    raw_in = torch.load(pre_pt, map_location="cpu", weights_only=True)
    raw_in["ple_backing_table"] = None
    torch.save(raw_in, bad_inline)
    with pytest.raises(ValueError, match="missing ple_backing_table"):
        load_qwen4_student_checkpoint_v80(bad_inline)
    bad_ext = tmp_path / "bad_ext.pt"
    raw_ex = torch.load(ext_pt, map_location="cpu", weights_only=True)
    raw_ex["ple_meta"]["source_checkpoint_dir"] = None
    torch.save(raw_ex, bad_ext)
    with pytest.raises(ValueError, match="External PLE backing"):
        load_qwen4_student_checkpoint_v80(bad_ext)
    bad_shape = tmp_path / "bad_shape.pt"
    raw_sh = torch.load(pre_pt, map_location="cpu", weights_only=True)
    raw_sh["ple_meta"]["backing_shape"] = [1, 1]
    torch.save(raw_sh, bad_shape)
    with pytest.raises(ValueError, match="PLE backing mismatch"):
        load_qwen4_student_checkpoint_v80(bad_shape)
    no_qsa = type("_NoQSA", (), {"layers": []})()
    assert ckpt_mod._extract_max_head_budget_v80(no_qsa) is None  # type: ignore[arg-type]

    # 5. CLI --smoke --save-student-pt -> --load-student-pt (--bench-decode + --real-text-eval + mocked CUDA stats).
    cli_pt, j_sm, j_ld = tmp_path / "cli_smoke.pt", tmp_path / "sm.json", tmp_path / "ld.json"
    assert (
        main_qwen4_moe_transpile_v80(
            ["--smoke", "--heal-steps", "1", "--save-student-pt", str(cli_pt), "--output-json", str(j_sm)]
        )
        == 0
    )
    assert json.loads(j_sm.read_text(encoding="utf-8"))["saved_student_pt"]["path"] == str(cli_pt)
    assert (
        main_qwen4_moe_transpile_v80(
            ["--load-student-pt", str(cli_pt), "--device", "cpu", "--bench-decode", "--output-json", str(j_ld)]
        )
        == 0
    )
    ld_rep = json.loads(j_ld.read_text(encoding="utf-8"))
    assert ld_rep["ok"] is True and ld_rep["fast_decode_benchmark"] is not None

    class _MiniTok:
        eos_token_id = cfg.eos_token_id

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(c) + i) % cfg.vocab_size) for i, c in enumerate(text[:8])] or [1]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(str(x) for x in ids)

    rep_rt = run_loaded_student_checkpoint_v80(
        cli_pt,
        model_id="synthetic://mini",
        device="cpu",
        real_text_eval=True,
        gen_max_new_tokens=3,
        use_fast_decode=True,
        bench_decode=False,
        load_tokenizer_fn=lambda _p, _m: _MiniTok(),
        resolve_eos_fn=cli_mod._resolve_dynamic_eos_ids_v80,
        generate_samples_fn=cli_mod.generate_greedy_samples_v80,
    )
    assert rep_rt["ok"] is True and rep_rt["greedy_samples"] is not None and len(rep_rt["greedy_samples"]) >= 1

    # Mock CUDA peak-memory path in run_loaded_student_checkpoint_v80 + CLI --live-hf --save-student-pt plumbing.
    cuda_resets: list[object] = []
    with monkeypatch.context() as mp:
        mp.setattr(ckpt_mod.torch.cuda, "reset_peak_memory_stats", cuda_resets.append)
        mp.setattr(ckpt_mod.torch.cuda, "max_memory_allocated", lambda _d: 8192)
        mp.setattr(
            ckpt_mod,
            "load_qwen4_student_checkpoint_v80",
            lambda p, **_k: (re_pre, {"path": str(p), "metadata": {"synthetic_verification_only": True}}),
        )
        rep_cu = run_loaded_student_checkpoint_v80(
            cli_pt,
            model_id="synthetic://mini",
            device="cuda",
            tokenizer=_MiniTok(),
            real_text_eval=True,
            gen_max_new_tokens=2,
            load_tokenizer_fn=lambda _p, _m: _MiniTok(),
            resolve_eos_fn=cli_mod._resolve_dynamic_eos_ids_v80,
            generate_samples_fn=lambda *_a, **_k: [{"generated_tokens": 2}],
        )
        assert rep_cu["peak_vram_bytes"] == 8192 and len(cuda_resets) == 1

        cap_live: list[dict[str, object]] = []
        mp.setattr(cli_mod, "run_live_hf_qwen4_transpile_v80", lambda **kw: cap_live.append(kw) or {"ok": True})
        assert main_qwen4_moe_transpile_v80(["--live-hf", "--save-student-pt", str(cli_pt)]) == 0
        assert cap_live[-1]["save_student_pt"] == str(cli_pt)
        mp.setattr(cli_mod, "run_loaded_student_checkpoint_v80", lambda *_a, **_k: {"ok": False})
        assert main_qwen4_moe_transpile_v80(["--load-student-pt", str(cli_pt)]) == 1

        # Verify run_safetensors_dir_transpile_v80 save_student_pt forwarding.
        mp.setattr(cli_mod.Qwen4OptionCConfigV80, "from_hf_config_json", classmethod(lambda _c, _p: cfg))
        mp.setattr(
            cli_mod,
            "stream_transpile_hf_safetensors_v80",
            lambda *_a, **_k: {
                "ok": True,
                "student": re_pre,
                "slot_allocation": {"slot_allocation": list(re_pre.main_slot_schedule)},
                "head_budget_manifest": {},
                "ple_prefetch_cert": {},
                "mtp_transpiled": True,
                "mtp_tensors_supplied": 0,
                "mtp_tensors_consumed": 0,
                "post_build_kl": 0.1,
                "post_build_greedy_agreement": 0.9,
                "cascade_pass4": True,
                "shared_absorbed_layers": 0,
                "selective_o6_healing": None,
            },
        )
        sf_pt, sf_json = tmp_path / "sf_saved.pt", tmp_path / "sf_saved.json"
        pre_written: list[bool] = []
        orig_save = cli_mod.save_qwen4_student_checkpoint_v80

        def _spy_save(*a: object, **kw: object) -> dict[str, object]:
            pre_written.append(sf_json.is_file() and json.loads(sf_json.read_text(encoding="utf-8"))["ok"] is True)
            return orig_save(*a, **kw)  # type: ignore[arg-type]

        mp.setattr(cli_mod, "save_qwen4_student_checkpoint_v80", _spy_save)
        rep_sf = run_safetensors_dir_transpile_v80(tmp_path, device="cpu", output_json=sf_json, save_student_pt=sf_pt)
        assert pre_written == [True]
        assert rep_sf["saved_student_pt"]["path"] == str(sf_pt) and sf_pt.is_file()
        assert json.loads(sf_json.read_text(encoding="utf-8"))["saved_student_pt"]["path"] == str(sf_pt)
