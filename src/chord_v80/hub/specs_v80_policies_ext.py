# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict schema registries and validators for Chord v8.0 extended policy sections (Modules #70+)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

M70_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.AutoregressiveTerminationStability.{nm}"
    for nm in (
        "marginSurvival70", "linfSurvival70", "pathOsc70", "stepOsc70", "delimiter70",
        "erosionCutoff70", "attainedCutoff70", "causalLogits70", "prefix70", "cycleLock70",
        "cycleLinf70", "uniformStop70", "stopLinf70", "swapObstruction70", "strictKernel70",
        "trajectory70", "pinskerTighter70", "safeIff70", "phaseTransition70", "pathKL70",
        "horizon70", "roleEffort70", "headEffort70", "twoRole70", "roleWitness70",
        "biasPath70", "fixedLogits70", "sharpFlip70", "uniformUnsafe70", "split70",
        "canonicalSpike70", "loopWitness70", "swapLaw70", "universalTerminationBridge70",
        "eightTerminationStabilityBridge", "eightOperationalTerminationWitness70",
        "qwen4PairTerminationBridge70", "policyLedger70", "policyCertCoupling70",
    )
)
M70_CANONICAL_POLICY_INTS: dict[str, int] = {
    "certified_family_count": 8,
    "linf_margin_factor": 2,
    "pinsker_den": 2,
    "swap_obstruction_min_flips": 2,
    "crit_role_inv_frac": 50,
    "crit_margin_ref": 1,
    "bulk_margin_ref": 6,
    "wide_cell_constant_slack_cap": 0,
}
M71_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.AnisotropicOutlierEnvelope.{nm}"
    for nm in (
        "alignedCollapse71", "anchorElim71", "anchorInversionWitness71", "anchorRms71",
        "anchorVarianceBound71", "barXFailureNecessity71", "bernsteinMGF71", "bernsteinSampleRatio71",
        "bernsteinSampling71", "bernsteinSpeedup71", "bernsteinTail71", "boolBernstein71",
        "calibratedRescueThreshold71", "calibrationRegimeSplit71", "cellTail71", "closedMeet71",
        "constantAnchor71", "coupledTighten71", "decoupledBarXSufficiency71",
        "eightAnisotropicOutlierBridge", "envSound71", "feeMono71", "feeTighten71", "meanDilution71",
        "meanKey71", "multiHeadBernstein71", "operationalWitness71", "perturbation71", "phi68_zero",
        "plane64Witness71", "planeAxes71", "planeCell71", "planeInflation71", "planeInflationSharp71",
        "planeL171", "planeWin71", "policyCertCoupling71", "policyLedger71", "projectedError71",
        "residualGap71", "sharedAnchorLog71", "sharpU67Cell71", "spectralGapBound71",
        "tailSpectralBound71", "ucbFlatnessWitness71", "ucbSampleIff71", "unalignedBlowup71",
        "unanchoredInflation71", "universalAnisotropicBridge71", "zeroCenter71",
    )
)
M71_CANONICAL_POLICY_INTS: dict[str, int] = {
    "certified_family_count": 8,
    "ref_planes": 64,
    "sqrt_64_inflation": 8,
    "rescue_divisor": 2,
    "ucb_factor": 2,
    "bernstein_var_scale": 4,
    "bernstein_lin_den": 3,
    "wide_cell_constant_slack_cap": 0,
}
M72_REQUIRED_THEOREMS: tuple[str, ...] = tuple(
    f"Chord.V80.LayerSensitivityProtection.{nm}"
    for nm in (
        "bitPlaneDominatesPruning72", "bitPlaneOrthogonalInvariance72", "cauchySchwarzGain72",
        "clampedReLUSq16_le_sq72", "clampedReLUSq16_lipschitz72", "denseDepth32Hub_ready",
        "diverseDepthShiftedBridge72", "eightLayerProtectionBridge72", "eightRealFeatureWitness72",
        "expertErrorL1_72", "fixedBandBlindness72", "fixedBandVsKKT72", "kktLayerAllocation72",
        "orthogonalPruningLowerBound72", "pathIncrement72", "payloadLaw72", "permEquivariant72",
        "planeBoundL1_le_L2_72", "planeError72", "planeErrorL1_72", "policyCertCoupling72",
        "policyLedger72", "quantMem72", "quantTag72", "realFeatureSeparation72", "routeGate72",
        "rowL172", "splitIncrement72", "stageError72", "stageFeaturePropagation72", "stageTag72",
        "swigluPruningBlindness72", "unitActBounds72", "universalHubLayerProtectionBridge72",
        "weight72",
    )
)
M72_CANONICAL_POLICY_INTS: dict[str, int] = {
    "certified_family_count": 8,
    "bitplane_radix": 16,
    "w8_code_limit": 127,
    "nibble_max": 15,
    "shared_divisor": 2,
    "silu_lip_num": 11,
    "silu_lip_den": 10,
    "wide_cell_constant_slack_cap": 0,
}


def validate_m70_plus_policy_specs(
    aasl: Mapping[str, Any],
    validate_cert_policy_fn: Callable[..., None],
) -> None:
    """Validate Modules #70+ certified policy sections inside ``attention_accuracy_scaling_law_ledgers``."""
    validate_cert_policy_fn(
        aasl.get("autoregressive_termination_m70_spec"),
        "autoregressive_termination_m70_spec",
        {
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
        },
        (
            "certified_family_count",
            "linf_margin_factor",
            "pinsker_den",
            "swap_obstruction_min_flips",
            "crit_role_inv_frac",
            "crit_margin_ref",
            "bulk_margin_ref",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m70_core_theorems_verified",),
    )
    validate_cert_policy_fn(
        aasl.get("anisotropic_outlier_envelope_m71_spec"),
        "anisotropic_outlier_envelope_m71_spec",
        {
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
        },
        (
            "certified_family_count",
            "ref_planes",
            "sqrt_64_inflation",
            "rescue_divisor",
            "ucb_factor",
            "bernstein_var_scale",
            "bernstein_lin_den",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m71_core_theorems_verified",),
    )
    validate_cert_policy_fn(
        aasl.get("layer_sensitivity_protection_m72_spec"),
        "layer_sensitivity_protection_m72_spec",
        {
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
        },
        (
            "certified_family_count",
            "bitplane_radix",
            "w8_code_limit",
            "nibble_max",
            "shared_divisor",
            "silu_lip_num",
            "silu_lip_den",
        ),
        nonneg_int_keys=("wide_cell_constant_slack_cap",),
        true_flags=("all_m72_core_theorems_verified",),
    )
