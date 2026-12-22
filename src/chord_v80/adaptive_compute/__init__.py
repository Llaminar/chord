# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v8.0 Stage 1 Empirical Width-vs-Compute Rate-Distortion & Global Adaptive Allocation Observatory."""

from __future__ import annotations

from chord_v80.adaptive_compute.basis_probes import (
    FP16_MAX_V80,
    basis_box_width_probe_tensors_v80,
    basis_box_width_probe_v80,
    fwht_last_dim_v80,
    power_iteration_pca_basis_v80,
    symmetric_jacobi_eigh_v80,
    value_hadamard_probe_tensors_v80,
    value_hadamard_probe_v80,
)
from chord_v80.adaptive_compute.cli import (
    ADAPTIVE_COMPUTE_SCHEMA_V80,
    main,
    run_fakecuda_4dtype_adaptive_audit_v80,
    run_live_hf_adaptive_compute_v80,
    run_self_test_v80,
    run_smoke_v80,
)
from chord_v80.adaptive_compute.global_allocator import (
    GlobalAllocationPlanV80,
    calibrate_dual_threshold_mu_v80,
    calibrate_dual_threshold_v80,
    eval_piecewise_curve_v80,
    select_dual_threshold_frontier_v80,
    select_per_head_budget_frontier_v80,
    solve_head_layer_allocation_v80,
)
from chord_v80.adaptive_compute.observatory import (
    ALLOC_STRATEGIES_V80,
    DEFAULT_ALLOC_AVG_BUDGETS_V80,
    DEFAULT_M_OUT_SWEEP_V80,
    estimate_head_sensitivities_v80,
    run_adaptive_compute_observatory_v80,
)
from chord_v80.adaptive_compute.peel_and_priority import (
    PRIORITY_MODES_V80,
    PeeledDyadicTreeV80,
    PriorityFrontierV80,
    build_peeled_cover_v80,
    build_peeled_dyadic_tree_v80,
    compute_peeled_enclosures_v80,
    eval_peeled_bridge_attention_v80,
    select_priority_frontier_v80,
)
from chord_v80.adaptive_compute.rate_distortion import (
    DEFAULT_RD_BUDGETS_V80,
    compute_gpu_correlations_v80,
    compute_head_geometry_drivers_v80,
    fit_rate_distortion_laws_v80,
    sweep_layer_rate_distortion_v80,
)

__all__ = [
    "ADAPTIVE_COMPUTE_SCHEMA_V80",
    "ALLOC_STRATEGIES_V80",
    "DEFAULT_ALLOC_AVG_BUDGETS_V80",
    "DEFAULT_M_OUT_SWEEP_V80",
    "DEFAULT_RD_BUDGETS_V80",
    "FP16_MAX_V80",
    "PRIORITY_MODES_V80",
    "GlobalAllocationPlanV80",
    "PeeledDyadicTreeV80",
    "PriorityFrontierV80",
    "basis_box_width_probe_tensors_v80",
    "basis_box_width_probe_v80",
    "build_peeled_cover_v80",
    "build_peeled_dyadic_tree_v80",
    "calibrate_dual_threshold_mu_v80",
    "calibrate_dual_threshold_v80",
    "compute_gpu_correlations_v80",
    "compute_head_geometry_drivers_v80",
    "compute_peeled_enclosures_v80",
    "estimate_head_sensitivities_v80",
    "eval_peeled_bridge_attention_v80",
    "eval_piecewise_curve_v80",
    "fit_rate_distortion_laws_v80",
    "fwht_last_dim_v80",
    "main",
    "power_iteration_pca_basis_v80",
    "run_adaptive_compute_observatory_v80",
    "run_fakecuda_4dtype_adaptive_audit_v80",
    "run_live_hf_adaptive_compute_v80",
    "run_self_test_v80",
    "run_smoke_v80",
    "select_dual_threshold_frontier_v80",
    "select_per_head_budget_frontier_v80",
    "select_priority_frontier_v80",
    "solve_head_layer_allocation_v80",
    "sweep_layer_rate_distortion_v80",
    "symmetric_jacobi_eigh_v80",
    "value_hadamard_probe_tensors_v80",
    "value_hadamard_probe_v80",
]
