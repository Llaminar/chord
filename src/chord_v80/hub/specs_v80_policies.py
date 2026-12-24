# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict schema validators and registries for Chord v8.0 extended policy sections (Modules #53–#70+)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from chord_v80.hub.json_strict import (
    validate_int,
    validate_int_list,
    validate_mapping,
)
from chord_v80.hub.specs_v80_policies_ext import (
    M70_CANONICAL_POLICY_INTS as M70_CANONICAL_POLICY_INTS,
)
from chord_v80.hub.specs_v80_policies_ext import (
    M70_REQUIRED_THEOREMS as M70_REQUIRED_THEOREMS,
)
from chord_v80.hub.specs_v80_policies_ext import (
    M71_CANONICAL_POLICY_INTS as M71_CANONICAL_POLICY_INTS,
)
from chord_v80.hub.specs_v80_policies_ext import (
    M71_REQUIRED_THEOREMS as M71_REQUIRED_THEOREMS,
)
from chord_v80.hub.specs_v80_policies_ext import (
    M72_CANONICAL_POLICY_INTS as M72_CANONICAL_POLICY_INTS,
)
from chord_v80.hub.specs_v80_policies_ext import (
    M72_REQUIRED_THEOREMS as M72_REQUIRED_THEOREMS,
)
from chord_v80.hub.specs_v80_policies_ext import validate_m70_plus_policy_specs
from chord_v80.hub.specs_v80_sections import (
    validate_exact_keys,
    validate_exact_keys_int,
    validate_exact_strs,
    validate_true_flags,
)

FLEET_53_TO_62_REQUIRED_THEOREMS: tuple[str, ...] = (
    "Chord.V80.HadamardQuantAndResidentMegakernel.hubLowered53",
    "Chord.V80.HadamardQuantAndResidentMegakernel.sevenHadamardMegakernel",
    "Chord.V80.HadamardQuantAndResidentMegakernel.closedTariffFits32k53_iff",
    "Chord.V80.HadamardQuantAndResidentMegakernel.closedSummary_lossless_codec53",
    "Chord.V80.HadamardQuantAndResidentMegakernel.recurrentStateCodec53_witnesses",
    "Chord.V80.HadamardQuantAndResidentMegakernel.directedOverflowReject53",
    "Chord.V80.NeuralUpscalingBounds.sevenUpscalingBridge",
    "Chord.V80.NeuralUpscalingBounds.qwenKvDependenceAndDraftRejection54",
    "Chord.V80.BlackBoxSkillRecreation.sevenChordDistillAdvantage",
    "Chord.V80.LoopedUniversalHub.sevenLoopedHubBridge",
    "Chord.V80.KolmogorovUniversalHubBridge.sevenDatasetMDL",
    "Chord.V80.DLSSDistillation.optimalSwitchBothEndpoints",
    "Chord.V80.NGramMoEResident.sevenNGramMoEResidentHubBridge",
    "Chord.V80.NGramMoEResident.sevenUnifiedNGramHealBridge",
    "Chord.V80.NGramMoEResident.realizedKLNonRegression",
    "Chord.V80.Qwen4MoE35BTo12BTransport.expandedFamilyDistinct",
    "Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget",
    "Chord.V80.AttentionAccuracyAndScalingLaw.chordOptimalAllocationStochastic",
    "Chord.V80.AttentionAccuracyAndScalingLaw.sevenStochasticAttentionBridge",
    "Chord.V80.Clos3BB.sevenClos3Bridge",
)

M64_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.RoPEEnvelopeAndTiltCert.{nm}"
    for nm in (
        "rotNormSq", "rotRelative", "rotateHalfNormSq", "rotateHalfDot", "planeBoxSharp", "planeBoxSharpWitness",
        "coupledArcGap", "pairNormOn_nonneg", "pairNormOn_sound", "pairNormMerge", "hybrid64", "hybridPointExact",
        "multiBandBlindnessAndRescueWitness", "slowPlanesAntitone", "slowPlanesPartialRoPE",
        "lowSlotsMaskBudgetPartition", "rankSubset64", "protected64", "lowSlotsBudgetPartition",
        "slowPlanesMonotoneCutoff", "leafSpinCutoffWitness", "oneMillionUnspunCutoffWitness",
        "multiRegimeSpectrumWitnesses", "reservedSurvivalPath", "policyLedger64", "betaDeltaGreatest",
        "betaDeltaMono", "tiltGainRecovery", "tiltKLUpperBound", "tiltNaiveKLCounterexample",
        "policyCertCoupling64", "spread64", "tiltFloor64", "tiltConvexHullNormBound", "tiltPhase2BRadialCompat",
        "uniformZeroTo1MTiltSafety", "tiltMoment64", "emittedMass64", "emittedNumerator64", "fold64", "driftEq64",
        "liftWide64", "spectrumSlowBandUniversal", "sevenRoPEEnvelopeAndTiltBridge", "ropeStochasticHorizon",
        "row64TighteningWitness", "row64Wide700Witness",
    )
)
M64_CANONICAL_POLICY_INTS: dict[str, int] = {
    "tilt_floor_num": 1,
    "tilt_floor_den": 64,
    "tilt_unit_slope_max_num": 63,
    "tilt_gain_ratio_vs_m63_num": 63,
    "tilt_gain_ratio_vs_m63_den": 32,
    "slow_band_protected_slots": 1,
    "wide_cell_constant_slack_cap": 0,
}
M65_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.ZeroShotDenseToMoEKLD.{nm}"
    for nm in (
        "floorSplit", "dualFit", "absorb", "halfStep", "quantWins", "w8PayloadDominance",
        "refineOracle", "excess", "recover", "refinementReversalWitness",
        "clusterGapBound", "clusterGapWitness", "unitRealized", "affineRouterSwiGLUOblivion",
        "routedFit", "dualGram", "complete", "sameGram", "topModes", "dualRRR", "jointSchurWitness",
        "gateFirstSkipBound", "sketchResidual", "sketchScoreBand", "candidateCover",
        "softGateDistortion", "gateFirstBandwidthSpeedup", "bilinearBandwidthLedger",
        "bitPlaneSplitSigned", "bitPlaneSplit16", "bitPlaneSplitOffset", "bitPlaneSplitFullInt8",
        "bitPlaneDotExactAndError", "bitPlaneFullInt8RowBridge", "bitPlaneCertifiedCover",
        "bitPlaneStorageAndTraffic", "cascadeBound", "cancel", "targetGain", "fisherDP",
        "starvation", "sourceCap", "sevenZeroShotMoEBridge", "surrogateToDecoding",
        "sevenGateFirst", "sevenBitPlaneCertified", "policyLedger65", "policyCertCoupling65",
    )
)
M65_CANONICAL_POLICY_INTS: dict[str, int] = {
    "w8_qmax": 127,
    "bitplane_radix": 16,
    "offset_mid_num": 15,
    "offset_mid_den": 2,
    "silu_lip_num": 11,
    "silu_lip_den": 10,
    "sep_int4_p34_speedup_num": 300,
    "sep_int4_p34_speedup_den": 101,
    "bitplane_p34_speedup_num": 25,
    "bitplane_p34_speedup_den": 7,
}
M66_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.HorizonParity.{nm}"
    for nm in (
        "slopeDifference66", "slotCost66", "twinSign66", "quota66", "ratioPeak66",
        "ratioOrder66", "ratioMinimax66", "clippedMinimax66", "affineTilt66", "closedMass66",
        "additiveCapacity66", "coordSpread66", "boxDual66", "signedInteraction66", "signThreshold66",
        "admissibleFloor66", "certifiedUpdate66", "spreadCell66", "pathSurvival66", "quotaSurvival66",
        "rowEnclosure66", "tvWorse66", "witnessLedger66", "projCap66", "merge66",
        "project66", "reduction66", "splitBound66", "frames66", "dual66",
        "gap66", "axes66", "allAxes66", "grow66", "residualEnergy66",
        "sharpConstant66", "bits66", "expose66", "moving66", "splitVsBall66",
        "sketch66", "finiteFrames66", "splitProducts66", "joint66", "coupled66",
        "strictJoint66", "capacity66", "tighten66", "forest66", "persist66",
        "budget66", "reach66", "separate66", "leaf66", "backtrack66",
        "oneStep66", "covered66", "forced66", "forcedMono66", "rootsBound66",
        "slots66", "oneMillion66", "beam66", "collapse66", "example66",
        "sevenParityCore66", "sevenSearch66", "sevenHorizonParityBridge", "policyLedger66",
        "policyCertCoupling66",
    )
)
M66_CANONICAL_POLICY_INTS: dict[str, int] = {
    "frontier_1m_slots": 128,
    "frontier_1m_max_global_splits": 112,
    "roots_1m_bound": 16,
    "additive_beam6_closed_max_16": 97,
    "tilt_floor_den": 64,
    "wide_cell_constant_slack_cap": 0,
}
M67_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.RoPEPhaseInvariantRetrieval.{nm}"
    for nm in (
        "n2_rot", "n2_nonneg", "n2_sq", "lagrange67", "dot_abs_le67", "dot_le",
        "chord_sq67", "chord_nonneg67", "displacement67", "chordDot", "chordNorm",
        "displacement_le67", "arc67", "sharp67", "chord_values67", "crossover67",
        "arc_relative67", "sector_eval67", "sector_max67", "sector_edge67",
        "bandPartition67", "bandOrigin67", "bandMigration67", "geomSpectrum67",
        "bandOrder67", "occupied67", "spectrumWitnesses67", "plane_ext", "plane_rot",
        "sum_dot", "rephase", "rot_zero", "anchor67", "pairInvariant", "halfSpanMerge67",
        "merge67", "horizon67", "dyadic67", "local_sound", "U67_upper", "U67_sound",
        "fastOnly67", "noop67", "fixedAnchorRadius67", "fixedAnchorDominance67",
        "meanCenteredDominance67", "pairedCS67", "global67", "disjointPlanes67",
        "separation67", "join_inner67", "Head67.dims", "Head67.meet_le", "Head67.meet_sound",
        "search67", "sevenRoPEPhaseInvariantBridge", "traceWitness67", "bridgeWitness67",
        "policyLedger67", "policyCertCoupling67",
    )
)
M67_CANONICAL_POLICY_INTS: dict[str, int] = {
    "pair_width_and_chord_coeff": 2,
    "chord_crossover_den": 3,
    "mean_centered_peak_den": 4,
    "fixed_anchor_half_turn_infl": 3,
    "wide_cell_constant_slack_cap": 0,
}
M68_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.RetrievalBudgetAndTailCert.{nm}"
    for nm in (
        "priceSum", "integerKKT", "swapStrict", "tangent", "powerDiscrete",
        "clampedKKT", "isoSlots", "powerGain", "pairWitness", "Stop.exactFit",
        "Stop.truncFit", "Stop.eps", "tauBounds", "Fits.total", "Fits.prob",
        "Fits.bounds", "tailMass", "Fits.tvExact", "Fits.tvBound", "Fits.output",
        "truncTV", "reverseKL", "Fits.forwardKL", "Fits.positiveKL", "needles",
        "singletons", "combined", "starvation", "hops", "trajectory",
        "uniformTrajectory", "decision", "frontSound", "runCover", "runStop",
        "refineStep", "monotoneRun68", "finish", "termination", "sevenBudgetTail",
        "phi68_pos", "phi68_secant", "phi68_strictMono", "phi68_mono", "phi68_exact",
        "exp_le_bennett68", "bennett_le_exp68", "phi68_deriv_zero", "var68_nonneg", "varMerge68",
        "momentSandwich68", "clippedForms68", "logMomentSandwich68", "jensenGapRecovery68",
        "strictUpperTighten68", "aggReadoutError68", "aggStrict68", "aggValue68", "aggRate68",
        "clipNecessaryWitness68", "gaussianUnsoundWitness68", "quantScorePerturb68",
        "quantEnvelopeSound68", "keyMarginSurvive68", "keyMarginFlipWitness68", "quantLogZ68",
        "quantWeightRatio68", "quantKLBound68", "quantTVBound68", "jointQuantTailTV68",
        "selectivePrecDominance68", "selectivePrecWitness68", "rowMoment68", "rowTail68",
        "sevenQuantTail68", "sevenRetrievalBudgetAndTailBridge", "policyLedger68",
        "policyCertCoupling68", "HeadIdx.nonempty", "HeadIdx.card_eq",
        "AttentionHubProfile.qProjDim_pos", "familyProfileExists68",
        "HeadRow68.certify", "decode68",
        "hubBudgetEvalLogits68", "hubBudgetEvalLogitsWitness68",
    )
)
M68_CANONICAL_POLICY_INTS: dict[str, int] = {
    "sharp_b_64": 64,
    "smooth_b_4": 4,
    "unif_b_34": 34,
    "sharp_b_128_and_1m_cap": 128,
    "prec_hi_bits": 16,
    "prec_mid_bits": 8,
    "prec_lo_bits": 4,
    "wide_cell_constant_slack_cap": 0,
}
M69_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.UniversalHubCalibration.{nm}"
    for nm in (
        "universalHubCert69", "denseFullAttnHub_nt", "denseFullAttnHub_ready", "hubQwen2505B_eq",
        "hubQwen257B1M_mem", "hubQwen257B1M_ready", "family8_accounting", "family8_ready",
        "family8_big", "profile8_rotary_fit_hub", "profile8_shapes", "profile8_counts",
        "qwen257B1M_counts", "qwen257B1MRoPESpectrum69", "empSens_range", "empSens_stability",
        "weightedVariance", "hoeffding", "iidTotal", "iidTail", "multiHeadTail",
        "ucbSensBounds69", "powerDiminishing69", "affineKKT69", "calibratedKKTAdditive69",
        "ucbKKTRegret69", "calibratedKKTMult69", "calibratedBeatsUniform69",
        "calibratedMultBeatsUniform69", "zeroStarvationRanking69", "zeroStarvationPower69",
        "calibratedUniformWitness69", "calibratedTopKRegret69", "calibratedTopKExact69",
        "isoPayloadCalibrated69", "calibratedQuantTailTV69", "perturbBiasLogits", "vocabPos69",
        "terminal69", "coupledOsc69", "mixedCoupledOsc69", "universalBudgetLaw68",
        "profileBand69", "scheduleBand69", "evalLogitsCalibrated69", "sampling69",
        "universalCalibrationBridge69", "eightCalibrationBridge", "rowFacts69", "sharpMixed69",
        "biasWitness69", "strictUniformFailure69", "eightOperationalWitness69", "eightMixedWitness69",
        "qwen257B1MOperationalBridge69", "policyLedger69", "policyCertCoupling69",
    )
)
M69_CANONICAL_POLICY_INTS: dict[str, int] = {
    "certified_family_count": 8,
    "hoeffding_two_sided_factor": 2,
    "hoeffding_mgf_denom": 8,
    "hoeffding_exp_rate_and_regret_factor": 2,
    "prec_hi_bits": 16,
    "prec_mid_bits": 8,
    "prec_lo_bits": 4,
    "wide_cell_constant_slack_cap": 0,
}


def validate_cert_policy_spec(
    raw: Any,
    name: str,
    exact_strs: Mapping[str, str],
    pos_int_keys: Sequence[str],
    *,
    nonneg_int_keys: Sequence[str] = (),
    true_flags: Sequence[str] = (),
) -> None:
    """Validate a certified module policy mapping with exact keys, strings, ints, and true flags."""
    sec = validate_mapping(raw, name, non_empty=True)
    validate_exact_keys(
        sec,
        name,
        set(exact_strs) | set(pos_int_keys) | set(nonneg_int_keys) | set(true_flags),
    )
    validate_exact_strs(sec, name, exact_strs)
    for ik in pos_int_keys:
        validate_int(sec.get(ik), f"{name}.{ik}", min_val=1)
    for nk in nonneg_int_keys:
        validate_int(sec.get(nk), f"{name}.{nk}", min_val=0)
    validate_true_flags(sec, name, true_flags)


def validate_attention_accuracy_scaling_law_section(aasl: Mapping[str, Any]) -> None:
    """Validate Modules #61/#63–#72 ledgers and certified policy specs."""
    validate_exact_keys(
        aasl,
        "attention_accuracy_scaling_law_ledgers",
        {
            "adaptive_work_ledger",
            "anisotropic_outlier_envelope_m71_spec",
            "autoregressive_termination_m70_spec",
            "layer_sensitivity_protection_m72_spec",
            "work_targets",
            "rule6_optimal_head_budget_spec",
            "wide_cell_variance_cert_m63_spec",
            "rope_envelope_tilt_m64_spec",
            "zero_shot_dense_to_moe_m65_spec",
            "horizon_parity_m66_spec",
            "rope_phase_invariant_m67_spec",
            "retrieval_budget_tail_m68_spec",
            "universal_hub_calibration_m69_spec",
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
        "canonical_exponent_p_num",
        "canonical_exponent_p_den",
        "min_open_floor",
        "max_open_cap",
        "canonical_reference_total_budget",
        "canonical_witness_opt_cost_num",
        "canonical_witness_opt_cost_den",
        "canonical_witness_uniform_cost_num",
        "canonical_witness_uniform_cost_den",
    )
    r6_list_keys = (
        "canonical_witness_sensitivities",
        "canonical_witness_optimal_budgets",
        "canonical_witness_uniform_budgets",
    )
    r6_bool_keys = (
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
    )
    validate_exact_keys(
        r6,
        "rule6_optimal_head_budget_spec",
        set(r6_exact_strs) | set(r6_int_keys) | set(r6_list_keys) | set(r6_bool_keys),
    )
    validate_exact_strs(r6, "rule6_optimal_head_budget_spec", r6_exact_strs)
    for ik in r6_int_keys:
        validate_int(r6.get(ik), f"rule6_optimal_head_budget_spec.{ik}", min_val=1)
    for lk in r6_list_keys:
        validate_int_list(r6.get(lk), f"rule6_optimal_head_budget_spec.{lk}", min_val=1, exact_len=4)
    validate_true_flags(r6, "rule6_optimal_head_budget_spec", r6_bool_keys)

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
        "default_beam_floor",
        "guard_32_2_4_lvl0",
        "guard_32_2_4_lvl5",
        "quota_1_4_lvl0",
        "quota_32_2_lvl4",
        "quota_32_2_lvl5",
        "tilt_min_weight_num",
        "tilt_min_weight_den",
        "wide_cell_w700_drift_lb_num",
        "wide_cell_w700_drift_lb_den",
    )
    validate_exact_keys(
        m63,
        "wide_cell_variance_cert_m63_spec",
        set(m63_exact_strs)
        | set(m63_int_keys)
        | {"wide_cell_constant_slack_cap", "k1_capacity_ledger_b4", "all_m63_core_theorems_verified"},
    )
    validate_exact_strs(m63, "wide_cell_variance_cert_m63_spec", m63_exact_strs)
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
    validate_true_flags(m63, "wide_cell_variance_cert_m63_spec", ("all_m63_core_theorems_verified",))

    validate_cert_policy_spec(
        aasl.get("rope_envelope_tilt_m64_spec"),
        "rope_envelope_tilt_m64_spec",
        {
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
        },
        (
            "tilt_floor_num",
            "tilt_floor_den",
            "tilt_unit_slope_max_num",
            "tilt_gain_ratio_vs_m63_num",
            "tilt_gain_ratio_vs_m63_den",
            "slow_band_protected_slots",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m64_core_theorems_verified",),
    )
    validate_cert_policy_spec(
        aasl.get("zero_shot_dense_to_moe_m65_spec"),
        "zero_shot_dense_to_moe_m65_spec",
        {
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
        },
        (
            "w8_qmax",
            "bitplane_radix",
            "offset_mid_num",
            "offset_mid_den",
            "silu_lip_num",
            "silu_lip_den",
            "sep_int4_p34_speedup_num",
            "sep_int4_p34_speedup_den",
            "bitplane_p34_speedup_num",
            "bitplane_p34_speedup_den",
        ),
        true_flags=("all_m65_core_theorems_verified",),
    )
    validate_cert_policy_spec(
        aasl.get("horizon_parity_m66_spec"),
        "horizon_parity_m66_spec",
        {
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
        },
        (
            "frontier_1m_slots",
            "frontier_1m_max_global_splits",
            "roots_1m_bound",
            "additive_beam6_closed_max_16",
            "tilt_floor_den",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m66_core_theorems_verified",),
    )
    validate_cert_policy_spec(
        aasl.get("rope_phase_invariant_m67_spec"),
        "rope_phase_invariant_m67_spec",
        {
            "master_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.sevenRoPEPhaseInvariantBridge",
            "policy_coupling_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.policyCertCoupling67",
            "sector_max_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.sector_max67",
            "spectrum_witnesses_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.spectrumWitnesses67",
            "u67_sound_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.U67_sound",
            "separation_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.separation67",
            "trace_witness_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.traceWitness67",
            "bridge_witness_theorem": "Chord.V80.RoPEPhaseInvariantRetrieval.bridgeWitness67",
        },
        (
            "pair_width_and_chord_coeff",
            "chord_crossover_den",
            "mean_centered_peak_den",
            "fixed_anchor_half_turn_infl",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m67_core_theorems_verified",),
    )
    validate_cert_policy_spec(
        aasl.get("retrieval_budget_tail_m68_spec"),
        "retrieval_budget_tail_m68_spec",
        {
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
        },
        (
            "sharp_b_64",
            "smooth_b_4",
            "unif_b_34",
            "sharp_b_128_and_1m_cap",
            "prec_hi_bits",
            "prec_mid_bits",
            "prec_lo_bits",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m68_core_theorems_verified",),
    )
    validate_cert_policy_spec(
        aasl.get("universal_hub_calibration_m69_spec"),
        "universal_hub_calibration_m69_spec",
        {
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
        },
        (
            "certified_family_count",
            "hoeffding_two_sided_factor",
            "hoeffding_mgf_denom",
            "hoeffding_exp_rate_and_regret_factor",
            "prec_hi_bits",
            "prec_mid_bits",
            "prec_lo_bits",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m69_core_theorems_verified",),
    )
    validate_m70_plus_policy_specs(aasl, validate_cert_policy_spec)
