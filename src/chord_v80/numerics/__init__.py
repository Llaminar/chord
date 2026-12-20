# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Shared pure-device GPU numerics kernels for Chord v8.0."""

from __future__ import annotations

from chord_v80.numerics.bellman_dp import solve_exact_bellman_dp_device_v80
from chord_v80.numerics.cholesky_woodbury import (
    spd_cholesky_solve_f64,
    tiled_dual_ridge_and_woodbury_obs_v80,
)
from chord_v80.numerics.chunked_kl import (
    exact_vocab_tiled_kl_and_ooc29_cert_v80,
    h_cap_ooc29_f64,
    phi_ooc29_f64,
)
from chord_v80.numerics.hedge import (
    hedge_hoeffding_regret_bound_v80,
    hedge_update_log_weights_v80,
    hedge_weights_from_log_v80,
)
from chord_v80.numerics.jacobi import (
    jacobi_eigh_f64,
    jacobi_svd_f64,
    lanczos_lam_max_f64,
    top_k_eigh_f64,
)
from chord_v80.numerics.knuth_bregman import (
    compensated_excess_nll_f64,
    expm1_minus_x_f64,
    paired_du_f64,
    partition_kl_chain_f64,
    two_diff_f64,
    two_sum_f64,
)
from chord_v80.numerics.purity_spy import (
    FOUR_DTYPES_V80,
    FakeCudaPurityReport,
    HardenedFakeCudaSpyV80,
    run_fakecuda_purity_audit_v80,
)
from chord_v80.numerics.triton_eigh import (
    can_use_cuda_triton,
    clear_eigh_graph_cache,
    replay_or_capture_cuda_graph,
    triton_householder_eigh_unit_f64,
)

__all__ = [
    "FOUR_DTYPES_V80",
    "FakeCudaPurityReport",
    "HardenedFakeCudaSpyV80",
    "can_use_cuda_triton",
    "clear_eigh_graph_cache",
    "compensated_excess_nll_f64",
    "exact_vocab_tiled_kl_and_ooc29_cert_v80",
    "expm1_minus_x_f64",
    "h_cap_ooc29_f64",
    "hedge_hoeffding_regret_bound_v80",
    "hedge_update_log_weights_v80",
    "hedge_weights_from_log_v80",
    "jacobi_eigh_f64",
    "jacobi_svd_f64",
    "lanczos_lam_max_f64",
    "paired_du_f64",
    "partition_kl_chain_f64",
    "phi_ooc29_f64",
    "replay_or_capture_cuda_graph",
    "run_fakecuda_purity_audit_v80",
    "solve_exact_bellman_dp_device_v80",
    "spd_cholesky_solve_f64",
    "tiled_dual_ridge_and_woodbury_obs_v80",
    "top_k_eigh_f64",
    "triton_householder_eigh_unit_f64",
    "two_diff_f64",
    "two_sum_f64",
]
