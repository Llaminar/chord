# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Gate 2 mechanical bridge auditors for Chord v8.0 extended modules (#61, #63–#70+).

Extracted from ``scripts/check_lean_python_bridge.py`` so every script in ``scripts/`` stays
well below the hard 3,000-line ceiling while preserving strict fail-closed verification.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from chord_v80.hub.specs_schema import (
    FLEET_53_TO_62_REQUIRED_THEOREMS,
    M64_CANONICAL_POLICY_INTS,
    M64_REQUIRED_THEOREMS,
    M65_CANONICAL_POLICY_INTS,
    M65_REQUIRED_THEOREMS,
    M66_CANONICAL_POLICY_INTS,
    M66_REQUIRED_THEOREMS,
    M67_CANONICAL_POLICY_INTS,
    M67_REQUIRED_THEOREMS,
    M68_CANONICAL_POLICY_INTS,
    M68_REQUIRED_THEOREMS,
    M69_CANONICAL_POLICY_INTS,
    M69_REQUIRED_THEOREMS,
    M70_CANONICAL_POLICY_INTS,
    M70_REQUIRED_THEOREMS,
    M71_CANONICAL_POLICY_INTS,
    M71_REQUIRED_THEOREMS,
    M72_CANONICAL_POLICY_INTS,
    M72_REQUIRED_THEOREMS,
)


def audit_v80_extended_ledgers(
    specs: Mapping[str, Any],
    *,
    chk: Callable[[str, Any, Any], None],
    check_fn: Callable[[bool, str], None],
) -> None:
    """Audit Modules #61, #63–#72 exported kernel ledgers and theorem sets."""
    decl_set_g2 = frozenset(specs["declared_theorems"])
    def_set_g2 = frozenset(specs["declared_definitions"])
    mod_set_g2 = frozenset(specs["chord_modules"])
    hashes_g2 = specs["chord_file_sha256"]
    expected_hash_keys = {"Chord.lean"} | {f"Chord/{m.removeprefix('Chord.')}.lean" for m in specs["chord_modules"]}
    check_fn(
        all(isinstance(m, str) and m.startswith("Chord.") and "." not in m[6:] for m in specs["chord_modules"])
        and len(mod_set_g2) == len(specs["chord_modules"])
        and list(specs["chord_modules"]) == sorted(specs["chord_modules"])
        and set(hashes_g2.keys()) == expected_hash_keys,
        "Gate 2 chord_modules must match canonical chord_file_sha256 Chord/*.lean keys exactly",
    )

    # --- 2L. Module #61 Attention Accuracy, Work Ledger & Rule 6 Optimal Per-Head Budgeting ---
    aasl = specs["attention_accuracy_scaling_law_ledgers"]
    aasl_rows = aasl["adaptive_work_ledger"]
    expected_m61_rows = (
        (2048, 515, 6, 331, 7, 364),
        (8192, 575, 8, 349, 9, 382),
        (32768, 635, 10, 367, 11, 400),
        (131072, 695, 12, 385, 13, 418),
        (1048576, 785, 15, 412, 16, 445),
    )
    chk("m61.adaptive_work_ledger.len", len(expected_m61_rows), len(aasl_rows))
    for idx, (exp_t, exp_g, exp_sc1, exp_ru1, exp_sc3, exp_ru3) in enumerate(expected_m61_rows):
        row = aasl_rows[idx]
        chk(f"m61.ledger[{idx}].context_len", exp_t, row["context_len"])
        chk(f"m61.ledger[{idx}].g_units", exp_g, row["g_units"])
        chk(f"m61.ledger[{idx}].split_cap_b1", exp_sc1, row["split_cap_b1"])
        chk(f"m61.ledger[{idx}].row_units_b1", exp_ru1, row["row_units_b1"])
        chk(f"m61.ledger[{idx}].split_cap_b3", exp_sc3, row["split_cap_b3"])
        chk(f"m61.ledger[{idx}].row_units_b3", exp_ru3, row["row_units_b3"])
    wt = aasl["work_targets"]
    chk("m61.targets.t_128_1_1", 128, wt["t_128_1_1"])
    chk("m61.targets.t_128_2_2", 512, wt["t_128_2_2"])
    chk("m61.targets.t_128_3_3", 1152, wt["t_128_3_3"])
    chk("m61.targets.t_28_28", 784, wt["t_28_28"])
    chk("m61.targets.t_10_16", 160, wt["t_10_16"])

    r6 = aasl["rule6_optimal_head_budget_spec"]
    chk(
        "m61.rule6.allocation_law",
        "B_i = (B_total / sum_j (J_j * C_j)^(1/(p+1))) * (J_i * C_i)^(1/(p+1))",
        r6["allocation_law"],
    )
    chk("m61.rule6.budget_policy_certified", "lean_m61_sensitivity_optimal", r6["budget_policy_certified"])
    chk("m61.rule6.budget_policy_fallback", "uniform_uncalibrated_fallback", r6["budget_policy_fallback"])
    chk("m61.rule6.p_num", 2, r6["canonical_exponent_p_num"])
    chk("m61.rule6.p_den", 1, r6["canonical_exponent_p_den"])
    chk("m61.rule6.min_open_floor", 1, r6["min_open_floor"])
    chk("m61.rule6.max_open_cap", 16, r6["max_open_cap"])
    chk("m61.rule6.total_budget", 16, r6["canonical_reference_total_budget"])
    chk("m61.rule6.witness_sensitivities", [1, 1, 8, 64], r6["canonical_witness_sensitivities"])
    chk("m61.rule6.witness_optimal_budgets", [2, 2, 4, 8], r6["canonical_witness_optimal_budgets"])
    chk("m61.rule6.witness_uniform_budgets", [4, 4, 4, 4], r6["canonical_witness_uniform_budgets"])
    chk("m61.rule6.opt_cost_num", 2, r6["canonical_witness_opt_cost_num"])
    chk("m61.rule6.opt_cost_den", 1, r6["canonical_witness_opt_cost_den"])
    chk("m61.rule6.uniform_cost_num", 37, r6["canonical_witness_uniform_cost_num"])
    chk("m61.rule6.uniform_cost_den", 8, r6["canonical_witness_uniform_cost_den"])
    check_fn(
        r6["canonical_witness_opt_cost_num"] * r6["canonical_witness_uniform_cost_den"]
        < r6["canonical_witness_uniform_cost_num"] * r6["canonical_witness_opt_cost_den"],
        "Rule 6 witness failed strict optimality E(a_opt) < E(b_uniform)",
    )
    for bk in (
        "all_m61_core_theorems_verified",
        "fleet_53_to_62_master_theorems_verified",
        "fleet_53_to_63_master_theorems_verified",
        "fleet_53_to_64_master_theorems_verified",
        "fleet_53_to_65_master_theorems_verified",
        "fleet_53_to_66_master_theorems_verified",
        "fleet_53_to_67_master_theorems_verified",
        "fleet_53_to_68_master_theorems_verified",
        "fleet_53_to_69_master_theorems_verified",
        "fleet_53_to_70_master_theorems_verified",
        "fleet_53_to_71_master_theorems_verified",
        "fleet_53_to_72_master_theorems_verified",
        "strict_optimality_verified",
    ):
        chk(f"m61.rule6.{bk}", True, r6[bk])
    for tk, exp_name in (
        ("optimal_head_budget_theorem", "Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget"),
        ("stochastic_allocation_theorem", "Chord.V80.AttentionAccuracyAndScalingLaw.chordOptimalAllocationStochastic"),
        ("power_budget_iff_theorem", "Chord.V80.AttentionAccuracyAndScalingLaw.powerBudgetIff"),
    ):
        chk(f"m61.rule6.{tk}", exp_name, r6[tk])
        check_fn(r6[tk] in decl_set_g2, f"Rule 6 theorem missing from declared_theorems: {r6[tk]}")
    for _fleet_thm in FLEET_53_TO_62_REQUIRED_THEOREMS:
        check_fn(
            _fleet_thm in decl_set_g2,
            f"Fleet #53-#62 required theorem missing from declared_theorems: {_fleet_thm}",
        )

    # --- 2M. Module #63 Wide-Cell Minimax Breakdown, K1 Capacity & Variance/Tilt Certs ---
    m63 = aasl["wide_cell_variance_cert_m63_spec"]
    chk("m63.all_core_verified", True, m63["all_m63_core_theorems_verified"])
    chk("m63.w700_drift_lb_num", 307, m63["wide_cell_w700_drift_lb_num"])
    chk("m63.w700_drift_lb_den", 100, m63["wide_cell_w700_drift_lb_den"])
    chk("m63.default_beam_floor", 4, m63["default_beam_floor"])
    chk("m63.tilt_min_weight_num", 1, m63["tilt_min_weight_num"])
    chk("m63.tilt_min_weight_den", 2, m63["tilt_min_weight_den"])
    chk("m63.wide_cell_constant_slack_cap", 0, m63["wide_cell_constant_slack_cap"])
    chk("m63.quota_1_4_lvl0", 1, m63["quota_1_4_lvl0"])
    chk("m63.quota_32_2_lvl4", 3, m63["quota_32_2_lvl4"])
    chk("m63.quota_32_2_lvl5", 2, m63["quota_32_2_lvl5"])
    chk("m63.guard_32_2_4_lvl5", 4, m63["guard_32_2_4_lvl5"])
    chk("m63.guard_32_2_4_lvl0", 32, m63["guard_32_2_4_lvl0"])
    k1_rows = m63["k1_capacity_ledger_b4"]
    chk("m63.k1_rows.len", 5, len(k1_rows))
    for idx, lvls in enumerate((13, 14, 15, 16, 17)):
        row = k1_rows[idx]
        chk(f"m63.k1[{idx}].lvl_top", lvls, row["lvl_top"])
        chk(f"m63.k1[{idx}].closed_max", 5 * lvls - 9, row["k1_closed_max_b4_b1"])
        chk(f"m63.k1[{idx}].cand_max", 71, row["k1_cand_max_b4_b64"])
    for tk, exp_name in (
        ("master_theorem", "Chord.V80.WideCellVarianceCert.sevenWideCellVarianceBridge"),
        ("zero_slack_theorem", "Chord.V80.WideCellVarianceCert.massScoreZeroSlack"),
        ("policy_coupling_theorem", "Chord.V80.WideCellVarianceCert.policyCertCoupling"),
    ):
        chk(f"m63.{tk}", exp_name, m63[tk])
        check_fn(m63[tk] in decl_set_g2, f"Module #63 theorem missing from declared_theorems: {m63[tk]}")

    # --- 2N. Module #64 RoPE Band-Spinning Envelope, Slow-Band Protection & Sharp Tilt Certs ---
    m64 = aasl["rope_envelope_tilt_m64_spec"]
    chk("m64.all_core_verified", True, m64["all_m64_core_theorems_verified"])
    for pk, exp_val in M64_CANONICAL_POLICY_INTS.items():
        chk(f"m64.{pk}", exp_val, m64[pk])
    check_fn(
        m64["tilt_unit_slope_max_num"] == m64["tilt_floor_den"] - m64["tilt_floor_num"],
        "Module #64 tilt_unit_slope_max_num != tilt_floor_den - tilt_floor_num",
    )
    check_fn(
        2 * m64["tilt_gain_ratio_vs_m63_den"] == m64["tilt_floor_den"],
        "Module #64 gain denominator != tilt_floor_den / 2",
    )
    m64_expected_thms = {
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
    _m64_keys = frozenset(m64_expected_thms) | frozenset(M64_CANONICAL_POLICY_INTS) | {"all_m64_core_theorems_verified"}
    check_fn(frozenset(m64.keys()) == _m64_keys, f"Module #64 key mismatch: {sorted(m64.keys())}")
    for tk, exp_name in m64_expected_thms.items():
        chk(f"m64.{tk}", exp_name, m64[tk])
        check_fn(m64[tk] in decl_set_g2, f"Module #64 theorem missing from declared_theorems: {m64[tk]}")
    check_fn(
        "Chord.RoPEEnvelopeAndTiltGainCertV80" in mod_set_g2,
        "Module #64 missing from chord_modules: Chord.RoPEEnvelopeAndTiltGainCertV80",
    )
    check_fn(
        "Chord.V80.RoPEEnvelopeAndTiltCert.policyTuple64" in def_set_g2,
        "Module #64 policyTuple64 missing from declared_definitions",
    )
    for _full in M64_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #64 required theorem missing from declared_theorems: {_full}")

    # --- 2O. Module #65 Zero-Shot Dense-to-MoE Surrogate, Dynamic Selection & Bit-Plane Certs ---
    m65 = aasl["zero_shot_dense_to_moe_m65_spec"]
    chk("m65.all_core_verified", True, m65["all_m65_core_theorems_verified"])
    for pk, exp_val in M65_CANONICAL_POLICY_INTS.items():
        chk(f"m65.{pk}", exp_val, m65[pk])
    # Exact cross-multiplied strict Pareto ordering: bit-plane (25/7) > separate INT4 (300/101) > dense W8 (2)
    check_fn(
        m65["bitplane_p34_speedup_num"] * m65["sep_int4_p34_speedup_den"]
        > m65["sep_int4_p34_speedup_num"] * m65["bitplane_p34_speedup_den"],
        "Module #65 bitplane p=0.34 speedup failed strict dominance over separate INT4",
    )
    check_fn(
        m65["sep_int4_p34_speedup_num"] > 2 * m65["sep_int4_p34_speedup_den"],
        "Module #65 separate INT4 p=0.34 speedup failed strict dominance over dense W8 (2x)",
    )
    check_fn(
        m65["offset_mid_num"] == m65["bitplane_radix"] - 1 and m65["offset_mid_den"] == 2,
        "Module #65 offset midpoint != (bitplane_radix - 1) / 2",
    )
    m65_expected_thms = {
        "master_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.sevenZeroShotMoEBridge",
        "surrogate_decoding_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.surrogateToDecoding",
        "seven_gate_first_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.sevenGateFirst",
        "seven_bitplane_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.sevenBitPlaneCertified",
        "dual_rrr_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.dualRRR",
        "cluster_gap_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.clusterGapWitness",
        "affine_oblivion_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.affineRouterSwiGLUOblivion",
        "bitplane_full_int8_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneSplitFullInt8",
        "bitplane_row_bridge_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneFullInt8RowBridge",
        "bitplane_certified_cover_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneCertifiedCover",
        "bitplane_traffic_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneStorageAndTraffic",
        "policy_coupling_theorem": "Chord.V80.ZeroShotDenseToMoEKLD.policyCertCoupling65",
    }
    _m65_keys = frozenset(m65_expected_thms) | frozenset(M65_CANONICAL_POLICY_INTS) | {"all_m65_core_theorems_verified"}
    check_fn(frozenset(m65.keys()) == _m65_keys, f"Module #65 key mismatch: {sorted(m65.keys())}")
    for tk, exp_name in m65_expected_thms.items():
        chk(f"m65.{tk}", exp_name, m65[tk])
        check_fn(m65[tk] in decl_set_g2, f"Module #65 theorem missing from declared_theorems: {m65[tk]}")
    check_fn(
        "Chord.ZeroShotDenseToMoEKLDV80" in mod_set_g2,
        "Module #65 missing from chord_modules: Chord.ZeroShotDenseToMoEKLDV80",
    )
    check_fn(
        "Chord.V80.ZeroShotDenseToMoEKLD.policyTuple65" in def_set_g2,
        "Module #65 policyTuple65 missing from declared_definitions",
    )
    for _full in M65_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #65 required theorem missing from declared_theorems: {_full}")

    # --- 2P. Module #66 Universal 0 -> 1M+ Horizon Parity, Coupled Envelope & Global Best-First Certs ---
    m66 = aasl["horizon_parity_m66_spec"]
    chk("m66.all_core_verified", True, m66["all_m66_core_theorems_verified"])
    for pk, exp_val in M66_CANONICAL_POLICY_INTS.items():
        chk(f"m66.{pk}", exp_val, m66[pk])
    check_fn(
        m66["frontier_1m_slots"] == m66["frontier_1m_max_global_splits"] + m66["roots_1m_bound"],
        "Module #66 frontier_1m_slots != frontier_1m_max_global_splits + roots_1m_bound",
    )
    check_fn(
        m66["additive_beam6_closed_max_16"] == 6 * m66["roots_1m_bound"] + 1,
        "Module #66 additive_beam6_closed_max_16 != 6 * roots_1m_bound + 1",
    )
    check_fn(
        m66["tilt_floor_den"] == m64["tilt_floor_den"] and m66["wide_cell_constant_slack_cap"] == 0,
        "Module #66 tilt_floor_den / wide_cell_constant_slack_cap diverged from Module #64",
    )
    m66_expected_thms = {
        "master_theorem": "Chord.V80.HorizonParity.sevenHorizonParityBridge",
        "policy_coupling_theorem": "Chord.V80.HorizonParity.policyCertCoupling66",
        "clipped_minimax_theorem": "Chord.V80.HorizonParity.clippedMinimax66",
        "quota_additive_theorem": "Chord.V80.HorizonParity.quota66",
        "additive_capacity_theorem": "Chord.V80.HorizonParity.additiveCapacity66",
        "witness_ledger_theorem": "Chord.V80.HorizonParity.witnessLedger66",
        "split_bound_theorem": "Chord.V80.HorizonParity.splitBound66",
        "coupled_envelope_theorem": "Chord.V80.HorizonParity.coupled66",
        "strict_joint_envelope_theorem": "Chord.V80.HorizonParity.strictJoint66",
        "one_million_frontier_theorem": "Chord.V80.HorizonParity.oneMillion66",
        "seven_search_theorem": "Chord.V80.HorizonParity.sevenSearch66",
    }
    _m66_keys = frozenset(m66_expected_thms) | frozenset(M66_CANONICAL_POLICY_INTS) | {"all_m66_core_theorems_verified"}
    check_fn(frozenset(m66.keys()) == _m66_keys, f"Module #66 key mismatch: {sorted(m66.keys())}")
    for tk, exp_name in m66_expected_thms.items():
        chk(f"m66.{tk}", exp_name, m66[tk])
        check_fn(m66[tk] in decl_set_g2, f"Module #66 theorem missing from declared_theorems: {m66[tk]}")
    check_fn(
        "Chord.HorizonParityAndEnvelopeCertV80" in mod_set_g2,
        "Module #66 missing from chord_modules: Chord.HorizonParityAndEnvelopeCertV80",
    )
    check_fn(
        "Chord.V80.HorizonParity.policyTuple66" in def_set_g2,
        "Module #66 policyTuple66 missing from declared_definitions",
    )
    for _full in M66_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #66 required theorem missing from declared_theorems: {_full}")

    # --- 2Q. Module #67 Frequency-Decoupled Phase-Invariant RoPE Retrieval Certs ---
    m67 = aasl["rope_phase_invariant_m67_spec"]
    chk("m67.all_core_verified", True, m67["all_m67_core_theorems_verified"])
    for pk, exp_val in M67_CANONICAL_POLICY_INTS.items():
        chk(f"m67.{pk}", exp_val, m67[pk])
    check_fn(
        m67["fixed_anchor_half_turn_infl"] == 1 + m67["pair_width_and_chord_coeff"],
        "Module #67 fixed_anchor_half_turn_infl != 1 + pair_width_and_chord_coeff",
    )
    check_fn(
        m67["mean_centered_peak_den"] == 2 * m67["pair_width_and_chord_coeff"],
        "Module #67 mean_centered_peak_den != 2 * pair_width_and_chord_coeff",
    )
    check_fn(
        m67["wide_cell_constant_slack_cap"] == m66["wide_cell_constant_slack_cap"] == 0,
        "Module #67 wide_cell_constant_slack_cap diverged from Module #66 zero slack",
    )
    m67_expected_thms = {
        "master_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.sevenRoPEPhaseInvariantBridge",
        "policy_coupling_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.policyCertCoupling67",
        "sector_max_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.sector_max67",
        "spectrum_witnesses_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.spectrumWitnesses67",
        "u67_sound_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.U67_sound",
        "separation_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.separation67",
        "trace_witness_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.traceWitness67",
        "bridge_witness_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.bridgeWitness67",
    }
    _m67_keys = frozenset(m67_expected_thms) | frozenset(M67_CANONICAL_POLICY_INTS) | {"all_m67_core_theorems_verified"}
    check_fn(frozenset(m67.keys()) == _m67_keys, f"Module #67 key mismatch: {sorted(m67.keys())}")
    for tk, exp_name in m67_expected_thms.items():
        chk(f"m67.{tk}", exp_name, m67[tk])
        check_fn(m67[tk] in decl_set_g2, f"Module #67 theorem missing from declared_theorems: {m67[tk]}")
    check_fn(
        "Chord.RoPEPhaseInvariantRetrievalV80" in mod_set_g2,
        "Module #67 missing from chord_modules: Chord.RoPEPhaseInvariantRetrievalV80",
    )
    check_fn(
        "Chord.V80.RoPEPhaseInvariantRetrieval.policyTuple67" in def_set_g2,
        "Module #67 policyTuple67 missing from declared_definitions",
    )
    for _full in M67_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #67 required theorem missing from declared_theorems: {_full}")

    # --- 2R. Module #68 Retrieval Budget Reallocation, Certified Tail Stopping & Clipped Moment Certs ---
    m68 = aasl["retrieval_budget_tail_m68_spec"]
    chk("m68.all_core_verified", True, m68["all_m68_core_theorems_verified"])
    for pk, exp_val in M68_CANONICAL_POLICY_INTS.items():
        chk(f"m68.{pk}", exp_val, m68[pk])
    check_fn(
        m68["sharp_b_64"] + m68["smooth_b_4"] == 2 * m68["unif_b_34"],
        "Module #68 sharp_b_64 + smooth_b_4 != 2 * unif_b_34",
    )
    check_fn(
        m68["sharp_b_128_and_1m_cap"] == m66["frontier_1m_slots"],
        "Module #68 sharp_b_128_and_1m_cap diverged from Module #66 frontier_1m_slots",
    )
    check_fn(
        m68["prec_hi_bits"] + 2 * m68["prec_lo_bits"] == 3 * m68["prec_mid_bits"],
        "Module #68 prec_hi_bits + 2 * prec_lo_bits != 3 * prec_mid_bits",
    )
    check_fn(
        m68["wide_cell_constant_slack_cap"] == m67["wide_cell_constant_slack_cap"] == 0,
        "Module #68 wide_cell_constant_slack_cap diverged from zero slack",
    )
    m68_expected_thms = {
        "master_theorem": "Chord.V80.RetrievalBudgetAndTailCert.sevenRetrievalBudgetAndTailBridge",
        "policy_coupling_theorem": "Chord.V80.RetrievalBudgetAndTailCert.policyCertCoupling68",
        "integer_kkt_theorem": "Chord.V80.RetrievalBudgetAndTailCert.integerKKT",
        "clamped_kkt_theorem": "Chord.V80.RetrievalBudgetAndTailCert.clampedKKT",
        "iso_slots_theorem": "Chord.V80.RetrievalBudgetAndTailCert.isoSlots",
        "surrogate_tv_theorem": "Chord.V80.RetrievalBudgetAndTailCert.Fits.tvExact",
        "multi_needle_theorem": "Chord.V80.RetrievalBudgetAndTailCert.singletons",
        "termination_theorem": "Chord.V80.RetrievalBudgetAndTailCert.termination",
        "moment_sandwich_theorem": "Chord.V80.RetrievalBudgetAndTailCert.momentSandwich68",
        "joint_quant_tail_tv_theorem": "Chord.V80.RetrievalBudgetAndTailCert.jointQuantTailTV68",
        "selective_prec_theorem": "Chord.V80.RetrievalBudgetAndTailCert.selectivePrecDominance68",
    }
    _m68_keys = frozenset(m68_expected_thms) | frozenset(M68_CANONICAL_POLICY_INTS) | {"all_m68_core_theorems_verified"}
    check_fn(frozenset(m68.keys()) == _m68_keys, f"Module #68 key mismatch: {sorted(m68.keys())}")
    for tk, exp_name in m68_expected_thms.items():
        chk(f"m68.{tk}", exp_name, m68[tk])
        check_fn(m68[tk] in decl_set_g2, f"Module #68 theorem missing from declared_theorems: {m68[tk]}")
    check_fn(
        "Chord.RetrievalBudgetAndTailCertV80" in mod_set_g2,
        "Module #68 missing from chord_modules: Chord.RetrievalBudgetAndTailCertV80",
    )
    check_fn(
        "Chord.V80.RetrievalBudgetAndTailCert.policyTuple68" in def_set_g2,
        "Module #68 policyTuple68 missing from declared_definitions",
    )
    for _full in M68_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #68 required theorem missing from declared_theorems: {_full}")

    # --- 2S. Module #69 Universal Hub Per-Model Calibration Theory & 8-Arch Executable Bridge ---
    m69 = aasl["universal_hub_calibration_m69_spec"]
    chk("m69.all_core_verified", True, m69["all_m69_core_theorems_verified"])
    for pk, exp_val in M69_CANONICAL_POLICY_INTS.items():
        chk(f"m69.{pk}", exp_val, m69[pk])
    check_fn(
        m69["certified_family_count"] == 8 and m69["hoeffding_mgf_denom"] == 4 * m69["hoeffding_two_sided_factor"],
        "Module #69 certified_family_count / hoeffding_mgf_denom invariant mismatch",
    )
    check_fn(
        m69["hoeffding_exp_rate_and_regret_factor"] == m69["hoeffding_two_sided_factor"] == 2,
        "Module #69 hoeffding_exp_rate_and_regret_factor diverged from 2",
    )
    check_fn(
        m69["prec_hi_bits"] == m68["prec_hi_bits"]
        and m69["prec_mid_bits"] == m68["prec_mid_bits"]
        and m69["prec_lo_bits"] == m68["prec_lo_bits"]
        and m69["prec_hi_bits"] + 2 * m69["prec_lo_bits"] == 3 * m69["prec_mid_bits"],
        "Module #69 precision widths diverged from Module #68 iso-payload identity",
    )
    check_fn(
        m69["wide_cell_constant_slack_cap"] == m68["wide_cell_constant_slack_cap"] == 0,
        "Module #69 wide_cell_constant_slack_cap diverged from zero slack",
    )
    m69_expected_thms = {
        "master_theorem": "Chord.V80.UniversalHubCalibration.eightCalibrationBridge",
        "universal_bridge_theorem": "Chord.V80.UniversalHubCalibration.universalCalibrationBridge69",
        "universal_budget_law_theorem": "Chord.V80.UniversalHubCalibration.universalBudgetLaw68",
        "policy_coupling_theorem": "Chord.V80.UniversalHubCalibration.policyCertCoupling69",
        "hoeffding_theorem": "Chord.V80.UniversalHubCalibration.hoeffding",
        "ucb_kkt_regret_theorem": "Chord.V80.UniversalHubCalibration.ucbKKTRegret69",
        "zero_starvation_power_theorem": "Chord.V80.UniversalHubCalibration.zeroStarvationPower69",
        "calibrated_quant_tail_tv_theorem": "Chord.V80.UniversalHubCalibration.calibratedQuantTailTV69",
        "coupled_osc_theorem": "Chord.V80.UniversalHubCalibration.coupledOsc69",
        "eight_operational_witness_theorem": "Chord.V80.UniversalHubCalibration.eightOperationalWitness69",
        "eight_mixed_witness_theorem": "Chord.V80.UniversalHubCalibration.eightMixedWitness69",
    }
    _m69_keys = frozenset(m69_expected_thms) | frozenset(M69_CANONICAL_POLICY_INTS) | {"all_m69_core_theorems_verified"}
    check_fn(frozenset(m69.keys()) == _m69_keys, f"Module #69 key mismatch: {sorted(m69.keys())}")
    for tk, exp_name in m69_expected_thms.items():
        chk(f"m69.{tk}", exp_name, m69[tk])
        check_fn(m69[tk] in decl_set_g2, f"Module #69 theorem missing from declared_theorems: {m69[tk]}")
    check_fn(
        "Chord.UniversalHubCalibrationV80" in mod_set_g2,
        "Module #69 missing from chord_modules: Chord.UniversalHubCalibrationV80",
    )
    check_fn(
        "Chord.V80.UniversalHubCalibration.policyTuple69" in def_set_g2,
        "Module #69 policyTuple69 missing from declared_definitions",
    )
    for _full in M69_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #69 required theorem missing from declared_theorems: {_full}")

    # --- 2T. Module #70 Autoregressive Termination Stability & Role-Weighted KLD ---
    m70 = aasl["autoregressive_termination_m70_spec"]
    chk("m70.all_core_verified", True, m70["all_m70_core_theorems_verified"])
    for pk, exp_val in M70_CANONICAL_POLICY_INTS.items():
        chk(f"m70.{pk}", exp_val, m70[pk])
    check_fn(
        m70["certified_family_count"] == m69["certified_family_count"] == 8
        and m70["linf_margin_factor"] == m70["pinsker_den"] == m70["swap_obstruction_min_flips"] == 2,
        "Module #70 certified_family_count / margin / pinsker / swap factor invariant mismatch",
    )
    check_fn(
        m70["crit_role_inv_frac"] == 50
        and m70["crit_margin_ref"] == 1
        and m70["bulk_margin_ref"] == 6
        and m70["crit_margin_ref"] < m70["bulk_margin_ref"],
        "Module #70 critical/bulk role margin reference invariant mismatch",
    )
    check_fn(
        m70["wide_cell_constant_slack_cap"] == m69["wide_cell_constant_slack_cap"] == 0,
        "Module #70 wide_cell_constant_slack_cap diverged from zero slack",
    )
    m70_expected_thms = {
        "master_theorem": "Chord.V80.AutoregressiveTerminationStability.eightTerminationStabilityBridge",
        "policy_coupling_theorem": "Chord.V80.AutoregressiveTerminationStability.policyCertCoupling70",
        "causal_logits_theorem": "Chord.V80.AutoregressiveTerminationStability.causalLogits70",
        "delimiter_theorem": "Chord.V80.AutoregressiveTerminationStability.delimiter70",
        "cycle_lock_theorem": "Chord.V80.AutoregressiveTerminationStability.cycleLock70",
        "cycle_linf_theorem": "Chord.V80.AutoregressiveTerminationStability.cycleLinf70",
        "swap_law_theorem": "Chord.V80.AutoregressiveTerminationStability.swapLaw70",
        "horizon_theorem": "Chord.V80.AutoregressiveTerminationStability.horizon70",
        "head_effort_theorem": "Chord.V80.AutoregressiveTerminationStability.headEffort70",
        "split_theorem": "Chord.V80.AutoregressiveTerminationStability.split70",
        "operational_witness_theorem": (
            "Chord.V80.AutoregressiveTerminationStability.eightOperationalTerminationWitness70"
        ),
        "qwen4_pair_theorem": "Chord.V80.AutoregressiveTerminationStability.qwen4PairTerminationBridge70",
    }
    _m70_keys = frozenset(m70_expected_thms) | frozenset(M70_CANONICAL_POLICY_INTS) | {"all_m70_core_theorems_verified"}
    check_fn(frozenset(m70.keys()) == _m70_keys, f"Module #70 key mismatch: {sorted(m70.keys())}")
    for tk, exp_name in m70_expected_thms.items():
        chk(f"m70.{tk}", exp_name, m70[tk])
        check_fn(m70[tk] in decl_set_g2, f"Module #70 theorem missing from declared_theorems: {m70[tk]}")
    check_fn(
        "Chord.AutoregressiveTerminationStabilityV80" in mod_set_g2,
        "Module #70 missing from chord_modules: Chord.AutoregressiveTerminationStabilityV80",
    )
    check_fn(
        "Chord.V80.AutoregressiveTerminationStability.policyTuple70" in def_set_g2,
        "Module #70 policyTuple70 missing from declared_definitions",
    )
    for _full in M70_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #70 required theorem missing from declared_theorems: {_full}")

    # --- 2U. Module #71 Anisotropic Outlier-Channel Envelope & Calibration Split ---
    m71 = aasl["anisotropic_outlier_envelope_m71_spec"]
    chk("m71.all_core_verified", True, m71["all_m71_core_theorems_verified"])
    for pk, exp_val in M71_CANONICAL_POLICY_INTS.items():
        chk(f"m71.{pk}", exp_val, m71[pk])
    check_fn(
        m71["certified_family_count"] == m69["certified_family_count"] == 8
        and m71["sqrt_64_inflation"] * m71["sqrt_64_inflation"] == m71["ref_planes"] == 64,
        "Module #71 certified_family_count / sqrt_64_inflation / ref_planes invariant mismatch",
    )
    check_fn(
        m71["rescue_divisor"] == m71["ucb_factor"] == 2
        and m71["bernstein_var_scale"] == 4
        and m71["bernstein_lin_den"] == 3,
        "Module #71 rescue_divisor / ucb_factor / bernstein constants invariant mismatch",
    )
    check_fn(
        m71["wide_cell_constant_slack_cap"] == m70["wide_cell_constant_slack_cap"] == 0,
        "Module #71 wide_cell_constant_slack_cap diverged from zero slack",
    )
    m71_expected_thms = {
        "master_theorem": "Chord.V80.AnisotropicOutlierEnvelope.eightAnisotropicOutlierBridge",
        "universal_bridge_theorem": "Chord.V80.AnisotropicOutlierEnvelope.universalAnisotropicBridge71",
        "policy_coupling_theorem": "Chord.V80.AnisotropicOutlierEnvelope.policyCertCoupling71",
        "anchor_elim_theorem": "Chord.V80.AnisotropicOutlierEnvelope.anchorElim71",
        "anchor_inversion_theorem": "Chord.V80.AnisotropicOutlierEnvelope.anchorInversionWitness71",
        "aligned_collapse_theorem": "Chord.V80.AnisotropicOutlierEnvelope.alignedCollapse71",
        "sharp_u67_cell_theorem": "Chord.V80.AnisotropicOutlierEnvelope.sharpU67Cell71",
        "barx_failure_theorem": "Chord.V80.AnisotropicOutlierEnvelope.barXFailureNecessity71",
        "calibrated_rescue_theorem": "Chord.V80.AnisotropicOutlierEnvelope.calibratedRescueThreshold71",
        "bernstein_sampling_theorem": "Chord.V80.AnisotropicOutlierEnvelope.bernsteinSampling71",
        "calibration_split_theorem": "Chord.V80.AnisotropicOutlierEnvelope.calibrationRegimeSplit71",
        "operational_witness_theorem": "Chord.V80.AnisotropicOutlierEnvelope.operationalWitness71",
    }
    _m71_keys = frozenset(m71_expected_thms) | frozenset(M71_CANONICAL_POLICY_INTS) | {"all_m71_core_theorems_verified"}
    check_fn(frozenset(m71.keys()) == _m71_keys, f"Module #71 key mismatch: {sorted(m71.keys())}")
    for tk, exp_name in m71_expected_thms.items():
        chk(f"m71.{tk}", exp_name, m71[tk])
        check_fn(m71[tk] in decl_set_g2, f"Module #71 theorem missing from declared_theorems: {m71[tk]}")
    check_fn(
        "Chord.AnisotropicOutlierEnvelopeV80" in mod_set_g2,
        "Module #71 missing from chord_modules: Chord.AnisotropicOutlierEnvelopeV80",
    )
    check_fn(
        "Chord.V80.AnisotropicOutlierEnvelope.policyTuple71" in def_set_g2,
        "Module #71 policyTuple71 missing from declared_definitions",
    )
    for _full in M71_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #71 required theorem missing from declared_theorems: {_full}")

    # --- 2V. Module #72 Layer Sensitivity & Full-Support Bit-Plane Protection ---
    m72 = aasl["layer_sensitivity_protection_m72_spec"]
    chk("m72.all_core_verified", True, m72["all_m72_core_theorems_verified"])
    for pk, exp_val in M72_CANONICAL_POLICY_INTS.items():
        chk(f"m72.{pk}", exp_val, m72[pk])
    check_fn(
        m72["certified_family_count"] == m71["certified_family_count"] == 8
        and m72["bitplane_radix"] == 16
        and m72["nibble_max"] == m72["bitplane_radix"] - 1 == 15
        and m72["w8_code_limit"] == 127,
        "Module #72 family / bitplane radix / nibble / W8 code limit invariant mismatch",
    )
    check_fn(
        m72["shared_divisor"] == m70["pinsker_den"] == 2
        and m72["silu_lip_num"] == 11
        and m72["silu_lip_den"] == 10
        and m72["wide_cell_constant_slack_cap"] == m71["wide_cell_constant_slack_cap"] == 0,
        "Module #72 shared divisor / SiLU Lipschitz / zero-slack invariant mismatch",
    )
    m72_expected_thms = {
        "master_theorem": "Chord.V80.LayerSensitivityProtection.eightLayerProtectionBridge72",
        "universal_bridge_theorem": "Chord.V80.LayerSensitivityProtection.universalHubLayerProtectionBridge72",
        "policy_coupling_theorem": "Chord.V80.LayerSensitivityProtection.policyCertCoupling72",
        "kkt_layer_allocation_theorem": "Chord.V80.LayerSensitivityProtection.kktLayerAllocation72",
        "cauchy_schwarz_gain_theorem": "Chord.V80.LayerSensitivityProtection.cauchySchwarzGain72",
        "perm_equivariant_theorem": "Chord.V80.LayerSensitivityProtection.permEquivariant72",
        "fixed_band_blindness_theorem": "Chord.V80.LayerSensitivityProtection.fixedBandBlindness72",
        "fixed_band_vs_kkt_theorem": "Chord.V80.LayerSensitivityProtection.fixedBandVsKKT72",
        "orthogonal_pruning_lb_theorem": "Chord.V80.LayerSensitivityProtection.orthogonalPruningLowerBound72",
        "swiglu_pruning_blindness_theorem": "Chord.V80.LayerSensitivityProtection.swigluPruningBlindness72",
        "bitplane_orthogonal_invariance_theorem": (
            "Chord.V80.LayerSensitivityProtection.bitPlaneOrthogonalInvariance72"
        ),
        "bitplane_dominates_pruning_theorem": "Chord.V80.LayerSensitivityProtection.bitPlaneDominatesPruning72",
        "stage_feature_propagation_theorem": "Chord.V80.LayerSensitivityProtection.stageFeaturePropagation72",
        "real_feature_separation_theorem": "Chord.V80.LayerSensitivityProtection.realFeatureSeparation72",
        "eight_real_feature_witness_theorem": "Chord.V80.LayerSensitivityProtection.eightRealFeatureWitness72",
        "diverse_depth_bridge_theorem": "Chord.V80.LayerSensitivityProtection.diverseDepthShiftedBridge72",
    }
    _m72_keys = frozenset(m72_expected_thms) | frozenset(M72_CANONICAL_POLICY_INTS) | {"all_m72_core_theorems_verified"}
    check_fn(frozenset(m72.keys()) == _m72_keys, f"Module #72 key mismatch: {sorted(m72.keys())}")
    for tk, exp_name in m72_expected_thms.items():
        chk(f"m72.{tk}", exp_name, m72[tk])
        check_fn(m72[tk] in decl_set_g2, f"Module #72 theorem missing from declared_theorems: {m72[tk]}")
    check_fn(
        "Chord.LayerSensitivityProtectionV80" in mod_set_g2,
        "Module #72 missing from chord_modules: Chord.LayerSensitivityProtectionV80",
    )
    check_fn(
        "Chord.V80.LayerSensitivityProtection.policyTuple72" in def_set_g2,
        "Module #72 policyTuple72 missing from declared_definitions",
    )
    for _full in M72_REQUIRED_THEOREMS:
        check_fn(_full in decl_set_g2, f"Module #72 required theorem missing from declared_theorems: {_full}")
