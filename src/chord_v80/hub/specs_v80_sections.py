# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict schema validators for Chord v8.0 Lean-certified ledger sections (Modules #45–#51)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from chord_v80.hub.json_strict import (
    validate_bool,
    validate_int,
    validate_int_list,
    validate_mapping,
    validate_nonempty_str,
)

SEVEN_ARCH_NAMES: tuple[str, ...] = (
    "hubQwen3508B",
    "hubQwen354B",
    "hubQwen2505B",
    "hubNemoChonk95B",
    "hubDeepSeekV41",
    "hubQwen38Flash180B",
    "v80ParetoHubCanonical",
)
DERIVED_LEDGER_INT_KEYS: tuple[str, ...] = (
    "lexicon_params",
    "backbone_params",
    "trainable_params",
    "external_table_bytes",
    "resident_table_bytes",
    "pinned_ram_bytes",
    "resident_weight_bytes",
    "active_weight_bytes",
    "optimizer_state_bytes",
    "recurrent_state_bytes",
    "kv_cache_bytes",
    "decode_kv_read_bytes",
    "decode_traffic_bytes",
    "prefill_ops",
    "decode_ops",
    "inference_mem_bytes",
    "train_mem_bytes",
    "roofline_ns",
)


def validate_exact_keys_int(mapping: Any, name: str, required_keys: Sequence[str], *, min_val: int = 0) -> None:
    """Validate that ``mapping`` contains every key in ``required_keys`` and all values are ints ``>= min_val``."""
    m = validate_mapping(mapping, name, non_empty=True)
    missing = [k for k in required_keys if k not in m]
    if missing:
        raise ValueError(f"{name} missing required keys: {missing}")
    for k, v in m.items():
        validate_int(v, f"{name}.{k}", min_val=min_val)


def _validate_keyed_table(
    mapping: Any,
    name: str,
    required_rows: Sequence[str],
    row_keys: Sequence[str],
) -> None:
    tbl = validate_mapping(mapping, name, non_empty=True)
    missing = [k for k in required_rows if k not in tbl]
    if missing:
        raise ValueError(f"{name} missing entries: {missing}")
    for rname in required_rows:
        validate_exact_keys_int(tbl.get(rname), f"{name}.{rname}", row_keys)


def _validate_true_flags(mapping: Mapping[str, Any], name: str, keys: Sequence[str]) -> None:
    for bk in keys:
        if not validate_bool(mapping.get(bk), f"{name}.{bk}"):
            raise ValueError(f"{name}.{bk} must be True")


def _validate_exact_keys(mapping: Mapping[str, Any], name: str, expected: set[str]) -> None:
    keys = set(mapping.keys())
    if keys != expected:
        raise ValueError(f"{name} key mismatch (missing={sorted(expected - keys)}, extra={sorted(keys - expected)})")


def _validate_exact_strs(mapping: Mapping[str, Any], name: str, expected: Mapping[str, str]) -> None:
    for sk, exp in expected.items():
        val = validate_nonempty_str(mapping.get(sk), f"{name}.{sk}")
        if val != exp:
            raise ValueError(f"{name}.{sk} expected {exp!r}, got {val!r}")


def _validate_seven_arch_list(archs: Any, name: str) -> None:
    if (
        not isinstance(archs, list)
        or len(archs) != 7
        or not all(isinstance(x, str) and x for x in archs)
        or len(set(archs)) != 7
    ):
        raise ValueError(f"{name} must be 7 unique non-empty strings")


def validate_d2h_iter2_section(dhi2: Mapping[str, Any]) -> None:
    validate_exact_keys_int(
        dhi2.get("iter2_cache8_dhi16"),
        "dense_to_hybrid_iter2_ledgers.iter2_cache8_dhi16",
        (
            "affine_window_sum_44_w64",
            "bounded4_het_bytes",
            "adaptive_slots_4_512",
            "adaptive_512_4_1_bytes",
            "bounded6_mixed_cap_bytes",
            "bounded4_d18_beat_bytes",
            "d18_hybrid_cache_8192_bytes",
            "dense_8192_bytes",
            "bounded6_full_cap_bytes",
            "split12_ab1024_bytes",
            "split12_v2_het_bytes",
        ),
    )
    validate_exact_keys_int(
        dhi2.get("iter2_cache128_dhi17"),
        "dense_to_hybrid_iter2_ledgers.iter2_cache128_dhi17",
        (
            "dense_131072_bytes",
            "bounded4_d18_beat_min_ratio",
            "bounded6_mixed_cap_min_ratio",
            "bounded4_het_min_ratio",
            "bounded6_full_cap_min_ratio",
            "split12_v2_het_min_ratio",
        ),
    )
    bundle = validate_mapping(
        dhi2.get("seven_arch_bundle_dhi14"),
        "dense_to_hybrid_iter2_ledgers.seven_arch_bundle_dhi14",
        non_empty=True,
    )
    validate_nonempty_str(bundle.get("bundle_predicate"), "seven_arch_bundle_dhi14.bundle_predicate")
    _validate_true_flags(bundle, "seven_arch_bundle_dhi14", ("all_ready_verified", "qwen25_bridge_verified"))
    _validate_seven_arch_list(bundle.get("seven_architectures"), "seven_arch_bundle_dhi14.seven_architectures")


def validate_vas_section(vas: Mapping[str, Any]) -> None:
    validate_exact_keys_int(
        vas.get("qwen35_0p8b_vas09"),
        "vocab_allocation_sparse_ledgers.qwen35_0p8b_vas09",
        (
            "vocab_size", "hidden_size", "dense_total_params", "tied_vocab_params",
            "core_params", "ffn_group_params", "matched_budget_total_params",
            "arm_a_core_params", "arm_a_vocab_params", "arm_b_core_params", "arm_b_vocab_params",
            "arm_c_core_params", "arm_c_vocab_params", "arm_d_core_params", "arm_d_vocab_params",
            "lrs_csr_r384_bytes", "lrs_csr_r640_bytes",
            "lrs_hybrid_h32k_r256_bytes", "lrs_hybrid_h64k_r512_bytes",
        ),
    )
    validate_exact_keys_int(
        vas.get("qwen35_4b_vas10"),
        "vocab_allocation_sparse_ledgers.qwen35_4b_vas10",
        (
            "vocab_size", "hidden_size", "dense_total_params", "iter5_q4a_total_params",
            "iter5_four_tier_vocab_params", "tied_vocab_params", "core_params",
            "ffn_group_params", "balanced_core_params", "balanced_vocab_params",
            "balanced_total_params", "full_vocab_core_params", "full_vocab_total_params",
            "lrs_csr_r1920_bytes",
        ),
    )
    bundle = validate_mapping(
        vas.get("seven_arch_bundle_vas07"),
        "vocab_allocation_sparse_ledgers.seven_arch_bundle_vas07",
        non_empty=True,
    )
    validate_nonempty_str(bundle.get("bundle_predicate"), "seven_arch_bundle_vas07.bundle_predicate")
    _validate_true_flags(bundle, "seven_arch_bundle_vas07", ("all_ready_verified", "qwen35_bridge_verified"))
    _validate_seven_arch_list(bundle.get("seven_architectures"), "seven_arch_bundle_vas07.seven_architectures")


def validate_derived_ledger_executable_hub_section(dlex: Mapping[str, Any]) -> None:
    _validate_keyed_table(
        dlex.get("dl01_seven_spec_ledgers"),
        "derived_ledger_executable_hub_ledgers.dl01_seven_spec_ledgers",
        (
            "v80ParetoHubCanonical", "ablateDenseAttn", "ablateDenseFFN",
            "ablateAdamW", "ablateRank1", "ablateNoRetrieval", "ablateTiedVocab",
        ),
        ("lexicon_params", "core_params", "projection_base", "nt", "full_reads", "tree_banks", "fixed_ops"),
    )
    iso = validate_mapping(
        dlex.get("iso_storage_reinvestment"),
        "derived_ledger_executable_hub_ledgers.iso_storage_reinvestment",
        non_empty=True,
    )
    for fk in (
        "canonical_lexicon_params", "core_param_gain", "dense_ffn_param_delta_dl06",
        "invest_c_960_lexicon_params", "lexicon_param_gain", "reinvested_core_params",
        "reinvested_lexicon_params", "reinvested_nt",
    ):
        validate_int(iso.get(fk), f"iso_storage_reinvestment.{fk}", min_val=0)
    _validate_true_flags(iso, "iso_storage_reinvestment", ("invest_c_960_ready", "reinvested_ready", "reinvested_tied"))
    rtails = iso.get("reinvested_tails")
    if not isinstance(rtails, list) or len(rtails) != 4:
        raise ValueError("iso_storage_reinvestment.reinvested_tails must be a 4-element list")
    for idx, pair in enumerate(rtails):
        validate_int_list(pair, f"iso_storage_reinvestment.reinvested_tails[{idx}]", min_val=0, exact_len=2)

    wit = validate_mapping(
        dlex.get("executable_hub_witnesses"),
        "derived_ledger_executable_hub_ledgers.executable_hub_witnesses",
        non_empty=True,
    )
    _validate_true_flags(wit, "executable_hub_witnesses", ("core_theorems_verified", "all_59_theorems_verified"))
    validate_exact_keys_int(
        wit.get("ex12_complete_cancellation"),
        "executable_hub_witnesses.ex12_complete_cancellation",
        ("a_num", "a_den", "b_neg", "var_a", "var_b", "cov_neg", "joint_kl"),
    )
    validate_exact_keys_int(
        wit.get("partial_cancellation"),
        "executable_hub_witnesses.partial_cancellation",
        (
            "a_num", "a_den", "b_neg_num", "b_neg_den", "var_a",
            "var_b_num", "var_b_den", "cov_neg_num", "cov_neg_den", "var_joint_num", "var_joint_den",
        ),
    )
    validate_exact_keys_int(
        wit.get("provenance_strength_loss"),
        "executable_hub_witnesses.provenance_strength_loss",
        ("proved", "measured_hw", "sampled_eval", "analytical_estimate", "unavailable"),
    )
    tiny = validate_mapping(wit.get("tiny_spec"), "executable_hub_witnesses.tiny_spec", non_empty=True)
    for fk in ("d", "vocab", "banks", "draft", "ops_length"):
        validate_int(tiny.get(fk), f"executable_hub_witnesses.tiny_spec.{fk}", min_val=0)
    _validate_true_flags(tiny, "executable_hub_witnesses.tiny_spec", ("ready",))

    kref = validate_mapping(
        dlex.get("derived_ledger_kernel_reference"),
        "derived_ledger_executable_hub_ledgers.derived_ledger_kernel_reference",
        non_empty=True,
    )
    validate_exact_keys_int(
        kref.get("canonical_t324_m2_resident_draft"),
        "derived_ledger_kernel_reference.canonical_t324_m2_resident_draft",
        DERIVED_LEDGER_INT_KEYS,
    )
    for grp in ("probe_main_seven_arch", "probe_mtp_seven_arch"):
        _validate_keyed_table(
            kref.get(grp), f"derived_ledger_kernel_reference.{grp}", SEVEN_ARCH_NAMES, DERIVED_LEDGER_INT_KEYS
        )


def validate_dense_attention_bridge_section(dab: Mapping[str, Any]) -> None:
    _validate_keyed_table(
        dab.get("accounting_seven_arch_table"),
        "dense_attention_bridge_ledgers.accounting_seven_arch_table",
        SEVEN_ARCH_NAMES,
        ("nt", "banks", "d", "node_bytes_d"),
    )
    _validate_keyed_table(
        dab.get("family_axes_seven_arch_table"),
        "dense_attention_bridge_ledgers.family_axes_seven_arch_table",
        SEVEN_ARCH_NAMES,
        ("rails", "nt", "banks", "tables_count", "tied_flag", "head", "tail_tiers", "draft"),
    )
    validate_exact_keys_int(
        dab.get("node_bytes_reference"),
        "dense_attention_bridge_ledgers.node_bytes_reference",
        ("d_0", "d_1", "d_64", "d_128", "d_256"),
    )
    bc = validate_mapping(
        dab.get("bridge_exact_constants"),
        "dense_attention_bridge_ledgers.bridge_exact_constants",
        non_empty=True,
    )
    for fk in (
        "rank_floor_num", "rank_floor_den", "gap_bound_denom", "minimax_half_denom",
        "fit_quad_denom", "certify_kl_gap_scale", "certify_kl_quad_denom", "wake_top_k_cap",
    ):
        validate_int(bc.get(fk), f"bridge_exact_constants.{fk}", min_val=1)
    _validate_true_flags(
        bc,
        "bridge_exact_constants",
        (
            "all_81_theorems_verified",
            "all_ready_verified",
            "seven_hub_models_nonempty_verified",
            "shared_schedules_verified",
        ),
    )
    _validate_seven_arch_list(bc.get("seven_architectures"), "bridge_exact_constants.seven_architectures")


def validate_bridge_tail_tightening_section(btt: Mapping[str, Any]) -> None:
    _validate_keyed_table(
        btt.get("seven_arch_tail_bytes_table"),
        "bridge_tail_tightening_ledgers.seven_arch_tail_bytes_table",
        SEVEN_ARCH_NAMES,
        (
            "banks", "d", "per_bank_base_fp32_4096", "per_bank_tight_fp16_4096_l2_m16",
            "base_fp32_bytes_4096", "tight_fp16_bytes_4096_l2_m16",
        ),
    )
    validate_exact_keys_int(
        btt.get("tail_state_bytes_reference"),
        "bridge_tail_tightening_ledgers.tail_state_bytes_reference",
        (
            "cross_slots_4096_p16_l0", "cross_slots_4096_p16_l1", "cross_slots_4096_p16_l2",
            "d64_base_fp32_4096", "d64_tight_fp16_4096_l2_m16",
            "d128_base_fp32_4096", "d128_tight_fp16_4096_l2_m16",
        ),
    )
    tc = validate_mapping(
        btt.get("tail_exact_constants"),
        "bridge_tail_tightening_ledgers.tail_exact_constants",
        non_empty=True,
    )
    for fk in (
        "spike_numerator", "spike_head_dim", "spike_bound", "fp16_max",
        "rare_excess_half_lb", "rare_width", "rare_weighted_ub_ppb",
        "cross_ce_raw_peak", "cross_ce_h4_peak",
    ):
        validate_int(tc.get(fk), f"tail_exact_constants.{fk}", min_val=1)
    _validate_true_flags(tc, "tail_exact_constants", ("all_54_theorems_verified",))
    _validate_seven_arch_list(tc.get("seven_architectures"), "tail_exact_constants.seven_architectures")


def validate_decode_regime_optimization_section(dro: Mapping[str, Any]) -> None:
    _validate_keyed_table(
        dro.get("seven_arch_decode_table"),
        "decode_regime_optimization_ledgers.seven_arch_decode_table",
        SEVEN_ARCH_NAMES,
        ("d", "draft", "min_proj_saving_ns", "node_record_bytes_r1_b1"),
    )
    validate_exact_keys_int(
        dro.get("qwen25_7b_l4_ledgers"),
        "decode_regime_optimization_ledgers.qwen25_7b_l4_ledgers",
        (
            "params_7b", "resident_weight_bytes", "unused_embed_bytes", "active_weight_bytes",
            "dense_kv_32k_bytes", "dense_active_total_bytes", "dense_floor_ns",
            "node_record_bytes_int4", "node_record_bytes_r4_b2", "resident_tree_bytes_int4",
            "smooth_slots_4_128", "consistent_attn_bytes_272", "consistent_attn_floor_ns_272",
            "consistent_attn_bytes_276", "consistent_attn_floor_ns_276", "full_head_draft_bytes",
            "qwen_gqa_blocks", "batch5_active_weight_bytes",
            "full_head_cycle_cap_bytes", "quarter_cycle_cap_bytes",
        ),
    )
    dc = validate_mapping(
        dro.get("decode_exact_constants"),
        "decode_regime_optimization_ledgers.decode_exact_constants",
        non_empty=True,
    )
    for fk in ("emission90_num", "emission90_den"):
        validate_int(dc.get(fk), f"decode_exact_constants.{fk}", min_val=1)
    _validate_true_flags(
        dc,
        "decode_exact_constants",
        (
            "all_149_theorems_verified",
            "h128_orth_and_spike_verified",
            "read_floors_verified",
            "seven_decode_bridge_verified",
        ),
    )
    _validate_seven_arch_list(dc.get("seven_architectures"), "decode_exact_constants.seven_architectures")


def validate_prompt_subcircuit_mtp_section(psm: Mapping[str, Any]) -> None:
    validate_exact_keys_int(
        psm.get("qwen_counts"),
        "prompt_subcircuit_mtp_ledgers.qwen_counts",
        (
            "draft_seven", "draft_four_phys", "draft_four_hub",
            "seven_verify_backbone", "seven_verify_input", "seven_verify_output",
            "four_phys_verify_backbone", "four_phys_verify_input", "four_phys_verify_output",
        ),
        min_val=1,
    )
    _validate_keyed_table(
        psm.get("six_tariff_thresholds_and_speeds"),
        "prompt_subcircuit_mtp_ledgers.six_tariff_thresholds_and_speeds",
        ("seven_dense", "seven_split", "four_phys_dense", "four_phys_split", "four_hub_dense", "four_hub_split"),
        (
            "baseline_bytes", "primary_cycle_bytes",
            "aux_cap_3p4x", "aux_cap_2p7x", "aux_cap_1p0x", "speed_512mib_scaled_1e6",
        ),
    )
    ec = validate_mapping(
        psm.get("prompt_subcircuit_exact_constants"),
        "prompt_subcircuit_mtp_ledgers.prompt_subcircuit_exact_constants",
        non_empty=True,
    )
    for fk in ("matched_p25_bytes", "matched_p4phys_bytes"):
        validate_int(ec.get(fk), f"prompt_subcircuit_exact_constants.{fk}", min_val=1)
    _validate_true_flags(
        ec,
        "prompt_subcircuit_exact_constants",
        (
            "all_95_theorems_verified",
            "feasible_decode_witness_verified",
            "matched_crossovers_verified",
            "qwen_counts_verified",
            "qwen_speed_budgets_verified",
            "qwen_thresholds_verified",
            "qwen_valid_traces_verified",
            "seven_prompt_subcircuit_bridge_verified",
        ),
    )


def validate_native_mtp_kernel_section(nmk: Mapping[str, Any]) -> None:
    validate_exact_keys_int(
        nmk.get("boundary_witnesses"),
        "native_mtp_kernel_ledgers.boundary_witnesses",
        (
            "bf16_left_units",
            "bf16_split_units",
            "clear_bytes_15_to_16",
            "leaves_259",
            "leaves_260",
            "remote_n_83",
            "remote_n_84",
        ),
        min_val=0,
    )
    validate_exact_keys_int(
        nmk.get("native_mtp_tariffs"),
        "native_mtp_kernel_ledgers.native_mtp_tariffs",
        (
            "qwen25_7b_naive_bytes",
            "qwen25_7b_native_bytes",
            "qwen25_7b_shared_bytes",
            "qwen35_4b_gdn_state_read_bytes",
            "qwen35_4b_gdn_state_write_bytes",
            "qwen35_4b_naive_bytes",
            "qwen35_4b_native_bytes",
            "qwen35_4b_shared_bytes",
        ),
        min_val=1,
    )
    ec = validate_mapping(
        nmk.get("native_mtp_exact_constants"),
        "native_mtp_kernel_ledgers.native_mtp_exact_constants",
        non_empty=True,
    )
    _validate_true_flags(
        ec,
        "native_mtp_exact_constants",
        (
            "all_75_theorems_verified",
            "batch_drift_spec_bound_verified",
            "batch_invariant_spec_exact_verified",
            "boundary_witnesses_verified",
            "physical_tariffs_verified",
            "seven_native_verified",
        ),
    )


def validate_attention_accuracy_scaling_law_section(aasl: Mapping[str, Any]) -> None:
    """Validate Modules #61/#63/#64 attention ledgers, Rule 6 head-budget, wide-cell, and RoPE tilt specs."""
    _validate_exact_keys(
        aasl,
        "attention_accuracy_scaling_law_ledgers",
        {
            "adaptive_work_ledger", "work_targets", "rule6_optimal_head_budget_spec",
            "wide_cell_variance_cert_m63_spec", "rope_envelope_tilt_m64_spec",
        },
    )
    rows = aasl.get("adaptive_work_ledger")
    if not isinstance(rows, list) or len(rows) != 5:
        raise ValueError("attention_accuracy_scaling_law_ledgers.adaptive_work_ledger must be a 5-element list")
    for idx, row in enumerate(rows):
        validate_exact_keys_int(
            row,
            f"attention_accuracy_scaling_law_ledgers.adaptive_work_ledger[{idx}]",
            ("context_len", "g_units", "split_cap_b1", "row_units_b1", "split_cap_b3", "row_units_b3"),
            min_val=1,
        )
    validate_exact_keys_int(
        aasl.get("work_targets"),
        "attention_accuracy_scaling_law_ledgers.work_targets",
        ("t_128_1_1", "t_128_2_2", "t_128_3_3", "t_28_28", "t_10_16"),
        min_val=1,
    )
    r6 = validate_mapping(
        aasl.get("rule6_optimal_head_budget_spec"),
        "attention_accuracy_scaling_law_ledgers.rule6_optimal_head_budget_spec",
        non_empty=True,
    )
    r6_exact_strs = {
        "allocation_law": "B_i = (B_total / sum_j (J_j * C_j)^(1/(p+1))) * (J_i * C_i)^(1/(p+1))",
        "budget_policy_certified": "lean_m61_sensitivity_optimal",
        "budget_policy_fallback": "uniform_uncalibrated_fallback",
        "optimal_head_budget_theorem": "Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget",
        "stochastic_allocation_theorem": "Chord.V80.AttentionAccuracyAndScalingLaw.chordOptimalAllocationStochastic",
        "power_budget_iff_theorem": "Chord.V80.AttentionAccuracyAndScalingLaw.powerBudgetIff",
    }
    r6_int_keys = (
        "canonical_exponent_p_num", "canonical_exponent_p_den", "min_open_floor", "max_open_cap",
        "canonical_reference_total_budget", "canonical_witness_opt_cost_num", "canonical_witness_opt_cost_den",
        "canonical_witness_uniform_cost_num", "canonical_witness_uniform_cost_den",
    )
    r6_list_keys = (
        "canonical_witness_sensitivities", "canonical_witness_optimal_budgets", "canonical_witness_uniform_budgets",
    )
    r6_bool_keys = (
        "all_m61_core_theorems_verified", "fleet_53_to_62_master_theorems_verified",
        "fleet_53_to_63_master_theorems_verified", "fleet_53_to_64_master_theorems_verified",
        "strict_optimality_verified",
    )
    _validate_exact_keys(
        r6,
        "rule6_optimal_head_budget_spec",
        set(r6_exact_strs) | set(r6_int_keys) | set(r6_list_keys) | set(r6_bool_keys),
    )
    _validate_exact_strs(r6, "rule6_optimal_head_budget_spec", r6_exact_strs)
    for ik in r6_int_keys:
        validate_int(r6.get(ik), f"rule6_optimal_head_budget_spec.{ik}", min_val=1)
    for lk in r6_list_keys:
        validate_int_list(r6.get(lk), f"rule6_optimal_head_budget_spec.{lk}", min_val=1, exact_len=4)
    _validate_true_flags(r6, "rule6_optimal_head_budget_spec", r6_bool_keys)
    m63 = validate_mapping(
        aasl.get("wide_cell_variance_cert_m63_spec"),
        "attention_accuracy_scaling_law_ledgers.wide_cell_variance_cert_m63_spec",
        non_empty=True,
    )
    m63_exact_strs = {
        "master_theorem": "Chord.V80.WideCellVarianceCert.sevenWideCellVarianceBridge",
        "zero_slack_theorem": "Chord.V80.WideCellVarianceCert.massScoreZeroSlack",
        "policy_coupling_theorem": "Chord.V80.WideCellVarianceCert.policyCertCoupling",
    }
    m63_int_keys = (
        "default_beam_floor", "guard_32_2_4_lvl0", "guard_32_2_4_lvl5", "quota_1_4_lvl0",
        "quota_32_2_lvl4", "quota_32_2_lvl5", "tilt_min_weight_num", "tilt_min_weight_den",
        "wide_cell_w700_drift_lb_num", "wide_cell_w700_drift_lb_den",
    )
    _validate_exact_keys(
        m63,
        "wide_cell_variance_cert_m63_spec",
        set(m63_exact_strs) | set(m63_int_keys) | {
            "wide_cell_constant_slack_cap", "k1_capacity_ledger_b4", "all_m63_core_theorems_verified"
        },
    )
    _validate_exact_strs(m63, "wide_cell_variance_cert_m63_spec", m63_exact_strs)
    for ik in m63_int_keys:
        validate_int(m63.get(ik), f"wide_cell_variance_cert_m63_spec.{ik}", min_val=1)
    validate_int(
        m63.get("wide_cell_constant_slack_cap"),
        "wide_cell_variance_cert_m63_spec.wide_cell_constant_slack_cap",
        min_val=0,
    )
    k1_rows = m63.get("k1_capacity_ledger_b4")
    if not isinstance(k1_rows, list) or len(k1_rows) != 5:
        raise ValueError("wide_cell_variance_cert_m63_spec.k1_capacity_ledger_b4 must be a 5-element list")
    for idx, row in enumerate(k1_rows):
        validate_exact_keys_int(
            row,
            f"wide_cell_variance_cert_m63_spec.k1_capacity_ledger_b4[{idx}]",
            ("lvl_top", "k1_closed_max_b4_b1", "k1_cand_max_b4_b64"),
            min_val=1,
        )
    _validate_true_flags(m63, "wide_cell_variance_cert_m63_spec", ("all_m63_core_theorems_verified",))
    m64 = validate_mapping(
        aasl.get("rope_envelope_tilt_m64_spec"),
        "attention_accuracy_scaling_law_ledgers.rope_envelope_tilt_m64_spec",
        non_empty=True,
    )
    m64_exact_strs = {
        "master_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.sevenRoPEEnvelopeAndTiltBridge",
        "policy_coupling_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.policyCertCoupling64",
        "protected_slot_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.protected64",
        "spread_tightening_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.spread64",
        "hybrid_envelope_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.hybrid64",
        "leaf_spin_cutoff_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.leafSpinCutoffWitness",
        "one_million_unspun_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.oneMillionUnspunCutoffWitness",
        "uniform_zero_to_1m_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.uniformZeroTo1MTiltSafety",
        "spectrum_universal_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.spectrumSlowBandUniversal",
        "multi_regime_spectrum_theorem": "Chord.V80.RoPEEnvelopeAndTiltCert.multiRegimeSpectrumWitnesses",
    }
    m64_int_keys = (
        "tilt_floor_num", "tilt_floor_den", "tilt_unit_slope_max_num",
        "tilt_gain_ratio_vs_m63_num", "tilt_gain_ratio_vs_m63_den", "slow_band_protected_slots",
    )
    _validate_exact_keys(
        m64,
        "rope_envelope_tilt_m64_spec",
        set(m64_exact_strs) | set(m64_int_keys) | {"wide_cell_constant_slack_cap", "all_m64_core_theorems_verified"},
    )
    _validate_exact_strs(m64, "rope_envelope_tilt_m64_spec", m64_exact_strs)
    for ik in m64_int_keys:
        validate_int(m64.get(ik), f"rope_envelope_tilt_m64_spec.{ik}", min_val=1)
    validate_int(
        m64.get("wide_cell_constant_slack_cap"),
        "rope_envelope_tilt_m64_spec.wide_cell_constant_slack_cap",
        min_val=0,
    )
    _validate_true_flags(m64, "rope_envelope_tilt_m64_spec", ("all_m64_core_theorems_verified",))
