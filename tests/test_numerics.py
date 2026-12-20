# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit and 4-dtype FakeCUDA purity tests for ``chord_v80.numerics``."""

from __future__ import annotations

import math

import pytest
import torch

from chord_v80.numerics import (
    compensated_excess_nll_f64,
    exact_vocab_tiled_kl_and_ooc29_cert_v80,
    expm1_minus_x_f64,
    h_cap_ooc29_f64,
    hedge_hoeffding_regret_bound_v80,
    hedge_update_log_weights_v80,
    hedge_weights_from_log_v80,
    jacobi_eigh_f64,
    jacobi_svd_f64,
    paired_du_f64,
    partition_kl_chain_f64,
    phi_ooc29_f64,
    run_fakecuda_purity_audit_v80,
    solve_exact_bellman_dp_device_v80,
    spd_cholesky_solve_f64,
    tiled_dual_ridge_and_woodbury_obs_v80,
    two_diff_f64,
    two_sum_f64,
)


def test_jacobi_eigh_and_svd_edges_and_accuracy() -> None:
    # n = 0, n = 1, and n = 2 closed-form edge cases
    ev0, q0, ok0, _, _ = jacobi_eigh_f64(torch.empty((0, 0), dtype=torch.float64))
    assert ev0.shape == (0,) and q0.shape == (0, 0) and bool(ok0)
    ev1, q1, ok1, _, _ = jacobi_eigh_f64(torch.tensor([[3.5]], dtype=torch.float64))
    assert torch.allclose(ev1, torch.tensor([3.5], dtype=torch.float64)) and bool(ok1)
    assert torch.allclose(q1, torch.tensor([[1.0]], dtype=torch.float64))

    m2 = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
    ev2, q2, ok2, _, _ = jacobi_eigh_f64(m2)
    assert bool(ok2) and torch.allclose(q2 @ torch.diag(ev2) @ q2.T, m2, atol=1e-11)
    # 2x2 diagonal (zero off-diagonal) path
    ev2d, q2d, ok2d, _, _ = jacobi_eigh_f64(torch.tensor([[1.0, 0.0], [0.0, 5.0]], dtype=torch.float64))
    assert bool(ok2d) and torch.allclose(ev2d, torch.tensor([5.0, 1.0], dtype=torch.float64))

    # Zero matrix (max_abs == 0 scale path)
    evz, qz, okz, _, _ = jacobi_eigh_f64(torch.zeros((4, 4), dtype=torch.float64))
    assert torch.allclose(evz, torch.zeros((4,), dtype=torch.float64)) and bool(okz)
    assert torch.allclose(qz, torch.eye(4, dtype=torch.float64))

    # Even (6x6) and odd (5x5) symmetric matrices with custom n_sweeps
    g = torch.Generator().manual_seed(7)
    for n in (5, 6):
        raw = torch.randn((n, n), generator=g, dtype=torch.float64)
        sym = raw + raw.T
        evals, evecs, ok, _, _ = jacobi_eigh_f64(sym, n_sweeps=14)
        assert bool(ok)
        assert torch.all(evals[:-1] >= evals[1:])
        recon = evecs @ torch.diag(evals) @ evecs.T
        assert torch.allclose(recon, sym, atol=1e-11, rtol=1e-11)
        assert torch.allclose(evecs.T @ evecs, torch.eye(n, dtype=torch.float64), atol=1e-11)

    # Non-finite input fails closed
    bad = torch.eye(3, dtype=torch.float64)
    bad[0, 1] = float("nan")
    _, _, ok_bad, _, _ = jacobi_eigh_f64(bad)
    assert not bool(ok_bad)

    # Validation errors
    with pytest.raises(ValueError):
        jacobi_eigh_f64(torch.zeros((2, 3), dtype=torch.float64))
    with pytest.raises(ValueError):
        jacobi_eigh_f64(torch.eye(3, dtype=torch.float64), n_sweeps=0)

    # SVD: empty, rank=0, tall (m > n), wide (m < n), truncated rank, zero matrix, non-finite
    u0, s0, v0, sok0 = jacobi_svd_f64(torch.empty((0, 3), dtype=torch.float64))
    assert u0.shape == (0, 0) and s0.shape == (0,) and v0.shape == (3, 0) and bool(sok0)

    for shape in ((6, 4), (4, 6), (4, 4)):
        mat = torch.randn(shape, generator=g, dtype=torch.float64)
        u, s, v, ok = jacobi_svd_f64(mat, n_sweeps=14)
        assert bool(ok)
        assert torch.allclose(u @ torch.diag(s) @ v.T, mat, atol=1e-10, rtol=1e-10)
        assert torch.allclose(u.T @ u, torch.eye(min(shape), dtype=torch.float64), atol=1e-10)
        assert torch.allclose(v.T @ v, torch.eye(min(shape), dtype=torch.float64), atol=1e-10)

    # Rank-1 matrix triggers zero-singular-value masking path
    r1 = torch.outer(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), torch.tensor([4.0, -1.0], dtype=torch.float64))
    ur1, sr1, vr1, okr1 = jacobi_svd_f64(r1)
    assert bool(okr1)
    assert torch.allclose(ur1 @ torch.diag(sr1) @ vr1.T, r1, atol=1e-10)

    # Truncated rank
    ut, st, vt, okt = jacobi_svd_f64(torch.randn((5, 4), generator=g, dtype=torch.float64), rank=2)
    assert bool(okt) and ut.shape == (5, 2) and st.shape == (2,) and vt.shape == (4, 2)

    bad_mat = torch.ones((3, 2), dtype=torch.float64)
    bad_mat[0, 0] = float("inf")
    _, _, _, ok_b = jacobi_svd_f64(bad_mat)
    assert not bool(ok_b)

    with pytest.raises(ValueError):
        jacobi_svd_f64(torch.zeros((2, 2, 2), dtype=torch.float64))
    with pytest.raises(ValueError):
        jacobi_svd_f64(torch.zeros((3, 2), dtype=torch.float64), rank=5)


def test_cholesky_woodbury_and_validation() -> None:
    g = torch.Generator().manual_seed(11)
    a_raw = torch.randn((5, 5), generator=g, dtype=torch.float64)
    spd = a_raw.T @ a_raw + 0.5 * torch.eye(5, dtype=torch.float64)
    rhs = torch.randn((5, 3), generator=g, dtype=torch.float64)
    x, ok = spd_cholesky_solve_f64(spd, rhs)
    assert bool(ok) and torch.allclose(spd @ x, rhs, atol=1e-11)

    # Empty n=0 matrix
    x0, ok0 = spd_cholesky_solve_f64(torch.empty((0, 0), dtype=torch.float64), torch.empty((0, 2), dtype=torch.float64))
    assert x0.shape == (0, 2) and bool(ok0)

    # Non-SPD fails closed cleanly
    non_spd = -torch.eye(3, dtype=torch.float64)
    _, ok_fail = spd_cholesky_solve_f64(non_spd, torch.ones((3, 1), dtype=torch.float64))
    assert not bool(ok_fail)

    with pytest.raises(ValueError):
        spd_cholesky_solve_f64(torch.zeros((2, 3), dtype=torch.float64), torch.zeros((2, 1), dtype=torch.float64))
    with pytest.raises(ValueError):
        spd_cholesky_solve_f64(torch.eye(3, dtype=torch.float64), torch.zeros((2, 1), dtype=torch.float64))
    with pytest.raises(ValueError):
        spd_cholesky_solve_f64(torch.eye(3, dtype=torch.float64), torch.zeros((3,), dtype=torch.float64))

    # Tiled dual ridge & Woodbury OBS vs exact dense reference
    n_tok, f_dim, d_out = 10, 14, 6
    a_mat = torch.randn((n_tok, f_dim), generator=g, dtype=torch.float64)
    y_mat = torch.randn((n_tok, d_out), generator=g, dtype=torch.float64)
    w_down = torch.randn((d_out, f_dim), generator=g, dtype=torch.float64)
    fw = torch.rand((d_out,), generator=g, dtype=torch.float64) + 0.5
    mu = 0.25
    a_tiles = [a_mat[:, 0:4], a_mat[:, 4:9], a_mat[:, 9:14]]
    w_tiles = [w_down[:, 0:4], w_down[:, 4:9], w_down[:, 9:14]]
    res = tiled_dual_ridge_and_woodbury_obs_v80(
        a_tiles, y_mat, ridge_mu=mu, w_down_tiles=w_tiles, fisher_diag=fw
    )
    assert bool(res["ok"])

    # Exact dense check: H = A^T A + mu I, W_ridge = Y^T A H^{-1}
    h_dense = a_mat.T @ a_mat + mu * torch.eye(f_dim, dtype=torch.float64)
    h_inv = torch.linalg.inv(h_dense)
    expected_inv_diag = torch.diag(h_inv)
    got_inv_diag = torch.cat(res["h_inv_diag_tiles"], dim=0)
    assert torch.allclose(got_inv_diag, expected_inv_diag, atol=1e-10, rtol=1e-10)
    expected_w_ridge = y_mat.T @ a_mat @ h_inv
    got_w_ridge = torch.cat(res["w_ridge_tiles"], dim=1)
    assert torch.allclose(got_w_ridge, expected_w_ridge, atol=1e-10, rtol=1e-10)
    w_norm_sq = (w_down.pow(2) * fw.unsqueeze(1)).sum(dim=0)
    got_sal = torch.cat(res["salience_tiles"], dim=0)
    assert torch.allclose(got_sal, w_norm_sq / expected_inv_diag, atol=1e-10, rtol=1e-10)

    # compute_w_ridge=False + w_down_norm_sq_tiles path
    norm_sq_tiles = [(wt.pow(2)).sum(dim=0) for wt in w_tiles]
    res_nsq = tiled_dual_ridge_and_woodbury_obs_v80(
        a_tiles, y_mat, ridge_mu=mu, w_down_norm_sq_tiles=norm_sq_tiles, compute_w_ridge=False
    )
    assert bool(res_nsq["ok"]) and res_nsq["w_ridge_tiles"] is None and res_nsq["salience_tiles"] is not None

    # Non-finite input fails closed
    a_bad = a_mat.clone()
    a_bad[0, 0] = float("nan")
    res_bad = tiled_dual_ridge_and_woodbury_obs_v80([a_bad], y_mat, ridge_mu=mu)
    assert not bool(res_bad["ok"])

    # Validation errors
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80([], y_mat, ridge_mu=mu)
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_mat, ridge_mu=0.0)
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_mat, ridge_mu=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_mat[:, 0], ridge_mu=mu)
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_mat, ridge_mu=mu, w_down_tiles=w_tiles[:1])
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_mat, ridge_mu=mu, w_down_norm_sq_tiles=norm_sq_tiles[:1])
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80([a_mat[:2, :]], y_mat, ridge_mu=mu)
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_mat, ridge_mu=mu, fisher_diag=fw[:2])
    with pytest.raises(ValueError):
        tiled_dual_ridge_and_woodbury_obs_v80(
            a_tiles, y_mat, ridge_mu=mu, w_down_tiles=[w_down[:, :2], w_tiles[1], w_tiles[2]]
        )


def test_knuth_bregman_and_partition_kl_chain() -> None:
    a = torch.tensor([1e16, 1.0], dtype=torch.float64)
    b = torch.tensor([1.0, 1e-16], dtype=torch.float64)
    s, e = two_sum_f64(a, b)
    assert torch.allclose(s + e, a + b)
    sd, ed = two_diff_f64(a, b)
    assert torch.allclose(sd + ed, a - b)

    xs = torch.tensor([-10.0, -1e-6, 0.0, 1e-6, 2.0, 600.0], dtype=torch.float64)
    breg = expm1_minus_x_f64(xs)
    assert torch.all(breg >= 0.0) and torch.all(torch.isfinite(breg))
    assert float(breg[2]) == 0.0

    zt = torch.tensor([[1.0, 2.0**-55, 0.0]], dtype=torch.float64)
    zs = torch.tensor([[2.0, 1.0, 1.0 + 2.0**-52]], dtype=torch.float64)
    du = paired_du_f64(zt, zs, zt.amax(dim=-1), zs.amax(dim=-1))
    assert abs(float(du[0, 0])) == 0.0
    assert abs(float(du[0, 1]) + 2.0**-55) < 1e-20
    assert abs(float(du[0, 2]) - 2.0**-52) < 1e-20

    # Compensated excess NLL: exact dyadic recovery with ±1e14 shift AND overflow immunity at ±1e308!
    shift_exact = torch.tensor([1e14, -1e14], dtype=torch.float64)
    t_y = shift_exact + torch.tensor([0.0, -1.0], dtype=torch.float64)
    s_y = -shift_exact + torch.tensor([-0.5, -0.25], dtype=torch.float64)
    t_lse = torch.tensor([0.7, 0.8], dtype=torch.float64)
    s_lse = torch.tensor([0.9, 0.6], dtype=torch.float64)
    exc = compensated_excess_nll_f64(t_y, s_y, shift_exact, -shift_exact, t_lse, s_lse)
    expected = torch.tensor([(0.5 - 0.0) + (0.9 - 0.7), (0.25 - 1.0) + (0.6 - 0.8)], dtype=torch.float64)
    assert torch.allclose(exc, expected, atol=1e-12)

    # Opposite-sign ±1e308 shift triggers Pairing A fallback (no Inf/NaN!)
    huge = torch.tensor([1e308, -1e308], dtype=torch.float64)
    exc_huge = compensated_excess_nll_f64(huge, -huge, huge, -huge, t_lse, s_lse)
    assert torch.isfinite(exc_huge).all()
    assert torch.allclose(exc_huge, s_lse - t_lse, atol=1e-12)

    # Partition KL chain rule
    g = torch.Generator().manual_seed(19)
    lt = torch.randn((4, 12), generator=g, dtype=torch.float64)
    ls = torch.randn((4, 12), generator=g, dtype=torch.float64)
    gids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.long)
    out = partition_kl_chain_f64(lt, ls, gids, num_groups=4)
    assert bool(out["ok"]) and float(out["chain_err"]) <= 1e-12

    with pytest.raises(ValueError):
        partition_kl_chain_f64(lt, ls[:, :4], gids, num_groups=4)
    with pytest.raises(ValueError):
        partition_kl_chain_f64(lt, ls, gids[:4], num_groups=4)
    with pytest.raises(ValueError):
        partition_kl_chain_f64(lt, ls, gids, num_groups=0)


def test_bellman_dp_optimal_infeasible_and_errors() -> None:
    losses = torch.tensor(
        [
            [5.0, 2.0, 0.5],
            [4.0, 1.5, 0.2],
            [3.0, 1.0, 0.1],
        ],
        dtype=torch.float64,
    )
    costs = torch.tensor([[1, 2, 4], [1, 2, 3], [1, 3, 4]], dtype=torch.long)
    valid = torch.ones_like(costs, dtype=torch.bool)
    res = solve_exact_bellman_dp_device_v80(losses, costs, valid, cap_bins=6)
    assert bool(res["ok"])
    assert int(res["chosen_bin_cost"]) <= 6
    assert abs(float(res["bellman_slack"])) <= 1e-12

    best = float("inf")
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if int(costs[0, i] + costs[1, j] + costs[2, k]) <= 6:
                    best = min(best, float(losses[0, i] + losses[1, j] + losses[2, k]))
    assert abs(float(res["opt_loss"]) - best) <= 1e-12

    # Negative losses are supported cleanly
    neg_losses = losses - 3.0
    res_neg = solve_exact_bellman_dp_device_v80(neg_losses, costs, valid, cap_bins=6)
    assert bool(res_neg["ok"]) and abs(float(res_neg["opt_loss"]) - (best - 9.0)) <= 1e-12

    # Infeasible budget fails closed
    res_inf = solve_exact_bellman_dp_device_v80(losses, costs, valid, cap_bins=2)
    assert not bool(res_inf["ok"])

    # Non-finite loss fails closed
    bad_l = losses.clone()
    bad_l[0, 0] = float("nan")
    assert not bool(solve_exact_bellman_dp_device_v80(bad_l, costs, valid, cap_bins=6)["ok"])

    # Negative cost fails closed
    bad_c = costs.clone()
    bad_c[0, 0] = -1
    assert not bool(solve_exact_bellman_dp_device_v80(losses, bad_c, valid, cap_bins=6)["ok"])

    # Empty C=0 and K=0 edge cases
    res_e = solve_exact_bellman_dp_device_v80(
        torch.empty((0, 2), dtype=torch.float64),
        torch.empty((0, 2), dtype=torch.long),
        torch.empty((0, 2), dtype=torch.bool),
        cap_bins=4,
    )
    assert bool(res_e["ok"]) and float(res_e["opt_loss"]) == 0.0
    res_k0 = solve_exact_bellman_dp_device_v80(
        torch.empty((2, 0), dtype=torch.float64),
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((2, 0), dtype=torch.bool),
        cap_bins=4,
    )
    assert not bool(res_k0["ok"])

    # Validation errors
    with pytest.raises(ValueError):
        solve_exact_bellman_dp_device_v80(losses, costs[:, :2], valid, cap_bins=6)
    with pytest.raises(ValueError):
        solve_exact_bellman_dp_device_v80(losses, costs.to(torch.float32), valid, cap_bins=6)
    with pytest.raises(ValueError):
        solve_exact_bellman_dp_device_v80(losses, costs, valid.to(torch.long), cap_bins=6)
    with pytest.raises(ValueError):
        solve_exact_bellman_dp_device_v80(losses, costs, valid, cap_bins=-1)


def test_hedge_updates_weights_and_regret_bound() -> None:
    log_w = torch.log(torch.full((4,), 0.25, dtype=torch.float64))
    losses = torch.tensor([0.1, 0.5, 0.2, 0.8], dtype=torch.float64)

    nxt1, ok1 = hedge_update_log_weights_v80(log_w, losses, eta=0.5)
    assert bool(ok1)
    w1 = hedge_weights_from_log_v80(nxt1)
    assert abs(float(w1.sum()) - 1.0) < 1e-12 and int(torch.argmax(w1)) == 3

    nxt2, ok2 = hedge_update_log_weights_v80(
        log_w, losses, eta=torch.tensor(0.5, dtype=torch.float64), loss_cap=0.4
    )
    assert bool(ok2) and not torch.allclose(nxt1, nxt2)

    nxt_bad, ok_bad = hedge_update_log_weights_v80(log_w, losses, eta=torch.tensor(-1.0, dtype=torch.float64))
    assert not bool(ok_bad) and torch.allclose(nxt_bad, log_w)

    b_float = hedge_hoeffding_regret_bound_v80(4, 16, 0.25, 2.0)
    expected = math.log(4.0) / (0.25 * 16.0) + 0.25 * 4.0 / 8.0
    assert abs(float(b_float) - expected) < 1e-12
    b_t = hedge_hoeffding_regret_bound_v80(4, 16, torch.tensor(0.25), torch.tensor(2.0))
    assert abs(float(b_t) - expected) < 1e-12
    b_r = hedge_hoeffding_regret_bound_v80(4, 16, 0.25, torch.tensor(2.0))
    assert abs(float(b_r) - expected) < 1e-12

    with pytest.raises(ValueError):
        hedge_update_log_weights_v80(log_w[:2], losses, eta=0.5)
    with pytest.raises(ValueError):
        hedge_update_log_weights_v80(log_w, losses, eta=-0.1)
    with pytest.raises(ValueError):
        hedge_update_log_weights_v80(log_w, losses, eta=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hedge_weights_from_log_v80(torch.empty((0,), dtype=torch.float64))
    with pytest.raises(ValueError):
        hedge_hoeffding_regret_bound_v80(0, 10, 0.1, 1.0)
    with pytest.raises(ValueError):
        hedge_hoeffding_regret_bound_v80(4, 0, 0.1, 1.0)


def test_chunked_kl_ooc29_and_edge_regimes() -> None:
    r = torch.tensor([-600.0, -2.0, -1e-5, 0.0, 1e-5, 0.05, 3.0, 600.0], dtype=torch.float64)
    phi = phi_ooc29_f64(r)
    assert torch.isfinite(phi[:-1]).all() and bool(torch.isinf(phi[-1]))
    h_cap = h_cap_ooc29_f64(r)
    assert torch.isfinite(h_cap).all() and torch.all(h_cap >= 0.0)

    zt = torch.tensor(
        [
            [1.0, 0.0, -0.5, 0.2, -0.1, 0.3],
            [0.0, -3.0, -2.0, 1.5, -1.0, 0.5],
        ],
        dtype=torch.float64,
    )
    zs = torch.tensor(
        [
            [1.0, 1e-9, -0.5, 0.2, -0.1, 0.3],
            [-2.0, -3.0, 0.0, 1.5, -1.0, 0.5],
        ],
        dtype=torch.float64,
    )
    zst = torch.tensor(
        [
            [1.0, 0.0, -0.5, 0.2, -0.1, 0.3],
            [-2.0, -3.0 + 1e-6, 0.0, 1.5, -1.0, 0.5],
        ],
        dtype=torch.float64,
    )

    out_no_stream = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (zt[:, v0:v1], zs[:, v0:v1], None),
        num_tokens=2,
        vocab_size=6,
        chunk_v=2,
        device=torch.device("cpu"),
    )
    assert bool(out_no_stream["ts_sandwich_ok"]) and bool(out_no_stream["ooc29_sandwich_ok"])
    assert float(out_no_stream["delta_kl"]) == 0.0

    out_stream = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (zt[:, v0:v1], zs[:, v0:v1], zst[:, v0:v1]),
        num_tokens=2,
        vocab_size=6,
        chunk_v=2,
        device=torch.device("cpu"),
    )
    assert bool(out_stream["ts_sandwich_ok"]) and bool(out_stream["ooc29_sandwich_ok"])
    assert float(out_stream["ooc29_lb"]) <= float(out_stream["delta_kl"]) <= float(out_stream["ooc29_ub"])

    calls = {"n": 0}

    def _flaky_tile(v0: int, v1: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        calls["n"] += 1
        if calls["n"] > 6:
            return zt[:, v0:v1], zs[:, v0:v1], None
        return zt[:, v0:v1], zs[:, v0:v1], zst[:, v0:v1]

    with pytest.raises(ValueError):
        exact_vocab_tiled_kl_and_ooc29_cert_v80(
            _flaky_tile, num_tokens=2, vocab_size=6, chunk_v=2, device=torch.device("cpu")
        )

    with pytest.raises(ValueError):
        exact_vocab_tiled_kl_and_ooc29_cert_v80(
            lambda v0, v1: (zt[:, v0:v1], zs[:, v0:v1], None),
            num_tokens=2,
            vocab_size=6,
            chunk_v=6,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError):
        exact_vocab_tiled_kl_and_ooc29_cert_v80(
            lambda v0, v1: (zt[:, v0:v1], zs[:, v0:v1], None),
            num_tokens=True,  # type: ignore[arg-type]
            vocab_size=6,
            chunk_v=2,
            device=torch.device("cpu"),
        )


def test_fakecuda_4dtype_purity_audit_all_numerics() -> None:
    def _kernel_workload(dev: torch.device, dt: torch.dtype) -> None:
        raw = torch.randn((4, 4), device=dev, dtype=dt)
        sym = raw + raw.T
        _ = jacobi_eigh_f64(sym, n_sweeps=3)
        _ = jacobi_svd_f64(torch.randn((4, 3), device=dev, dtype=dt), n_sweeps=3)
        spd = raw.to(torch.float64).T @ raw.to(torch.float64) + torch.eye(4, device=dev, dtype=torch.float64)
        _ = spd_cholesky_solve_f64(spd, torch.ones((4, 2), device=dev, dtype=dt))
        a_tile = torch.randn((4, 3), device=dev, dtype=dt)
        _ = tiled_dual_ridge_and_woodbury_obs_v80(
            [a_tile, a_tile],
            torch.randn((4, 3), device=dev, dtype=dt),
            ridge_mu=0.5,
            w_down_tiles=[torch.randn((3, 3), device=dev, dtype=dt), torch.randn((3, 3), device=dev, dtype=dt)],
        )
        losses = torch.rand((2, 3), device=dev, dtype=dt)
        costs = torch.arange(1, 4, device=dev, dtype=torch.long).unsqueeze(0).expand(2, 3).contiguous()
        valid = torch.ones((2, 3), device=dev, dtype=torch.bool)
        _ = solve_exact_bellman_dp_device_v80(losses, costs, valid, cap_bins=4)
        lw = torch.zeros((4,), device=dev, dtype=dt)
        _ = hedge_update_log_weights_v80(lw, torch.ones((4,), device=dev, dtype=dt), eta=0.25)
        zt = torch.randn((2, 6), device=dev, dtype=dt)
        zs = torch.randn((2, 6), device=dev, dtype=dt)
        zst = torch.randn((2, 6), device=dev, dtype=dt)
        _ = exact_vocab_tiled_kl_and_ooc29_cert_v80(
            lambda v0, v1: (zt[:, v0:v1], zs[:, v0:v1], zst[:, v0:v1]),
            num_tokens=2,
            vocab_size=6,
            chunk_v=2,
            device=dev,
        )

    report = run_fakecuda_purity_audit_v80(_kernel_workload, mv_elem_cap=100, forbidden_sq_dims=(6,))
    assert report.passed, f"Purity audit failed: {report}"
    assert all(report.positive_controls.values())
    assert set(report.op_counts.keys()) == {"bf16", "fp16", "fp32", "fp64"}


def test_r2_audit_fixes_b4_b5_b6(monkeypatch: pytest.MonkeyPatch) -> None:
    from chord_v80.numerics.jacobi import top_k_eigh_f64
    from chord_v80.numerics.triton_eigh import (
        replay_or_capture_cuda_graph,
        triton_householder_eigh_unit_f64,
    )

    # B6: Invariant subspace breakdown on I_80 (k=1) and rank-1 projector must return exact 1.0!
    ev_id, vec_id, ok_id, res_id, orth_id = top_k_eigh_f64(torch.eye(80, dtype=torch.float64), k=1)
    assert bool(ok_id.item()) and abs(float(ev_id[0].item()) - 1.0) < 1e-12
    assert float(res_id.item()) < 1e-12 and float(orth_id.item()) < 1e-12 and vec_id.shape == (80, 1)

    p1 = torch.zeros((80, 80), dtype=torch.float64)
    p1[0, 0] = 1.0
    ev_p1, _, ok_p1, _, _ = top_k_eigh_f64(p1, k=1)
    assert bool(ok_p1.item()) and abs(float(ev_p1[0].item()) - 1.0) < 1e-12

    # B5: triton_householder_eigh_unit_f64 returns ok=False on Inf/NaN and rejects non-square inputs
    with pytest.raises(ValueError):
        triton_householder_eigh_unit_f64(torch.zeros((3, 4), dtype=torch.float64), use_interpreter=True)
    inf_mat = torch.eye(32, dtype=torch.float64)
    inf_mat[0, 0] = float("inf")
    _, _, ok_inf = triton_householder_eigh_unit_f64(inf_mat, use_interpreter=True)
    assert not bool(ok_inf.item())
    nan_1 = torch.tensor([[float("nan")]], dtype=torch.float64)
    _, _, ok_nan = triton_householder_eigh_unit_f64(nan_1, use_interpreter=True)
    assert not bool(ok_nan.item())

    # B4: replay_or_capture_cuda_graph bounded LRU (<=32) & strict shape/dtype/device validation
    class _StubGraph:
        def replay(self) -> None:
            return None

    class _StubCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: object) -> None:
            return None

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _StubGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda _g: _StubCtx())

    gcache: dict[object, dict[str, object]] = {}
    x0 = torch.ones((4,), dtype=torch.float64)
    for k_i in range(40):
        replay_or_capture_cuda_graph(gcache, k_i, lambda a: (a.clone(),), (x0,))
    assert len(gcache) == 32
    # Cache hit moves to MRU and validates count & shape/dtype/device
    replay_or_capture_cuda_graph(gcache, 39, lambda a: (a.clone(),), (x0,))
    with pytest.raises(ValueError):
        replay_or_capture_cuda_graph(gcache, 39, lambda a: (a.clone(),), (x0, x0))
    with pytest.raises(ValueError):
        replay_or_capture_cuda_graph(gcache, 39, lambda a: (a.clone(),), (torch.ones((), dtype=torch.float64),))
    with pytest.raises(ValueError):
        replay_or_capture_cuda_graph(gcache, 39, lambda a: (a.clone(),), (torch.ones((4,), dtype=torch.float32),))


def test_triton_eigh_anorm_deflation_and_multistream_graph_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression witnesses for #1565: scale-invariant anorm deflation & multi-stream isolated CUDAGraph pools."""
    from chord_v80.numerics.triton_eigh import (
        replay_or_capture_cuda_graph,
        triton_householder_eigh_unit_f64,
    )

    # 1. Rank-deficient n=128 (rank=8), full-rank n=32, zero n=16, and scalar n=1 via Triton interpreter
    g = torch.Generator().manual_seed(42)
    x_r8 = torch.randn((8, 128), generator=g, dtype=torch.float64)
    gram_r8 = x_r8.T @ x_r8
    gram_r8_u = gram_r8 / gram_r8.abs().amax()
    ev_r8, vc_r8, ok_r8 = triton_householder_eigh_unit_f64(gram_r8_u, use_interpreter=True)
    res_r8 = float((gram_r8_u @ vc_r8 - vc_r8 * ev_r8.unsqueeze(0)).norm().item() / gram_r8_u.norm().item())
    orth_r8 = float((vc_r8.T @ vc_r8 - torch.eye(128, dtype=torch.float64)).norm().item())
    assert bool(ok_r8.item()) and res_r8 < 1e-13 and orth_r8 < 1e-13
    assert float(ev_r8[7].item()) > 0.1 and abs(float(ev_r8[8].item())) < 1e-12

    a_32 = torch.randn((32, 32), generator=g, dtype=torch.float64)
    s_32 = 0.5 * (a_32 + a_32.T)
    s_32_u = s_32 / s_32.abs().amax()
    ev_32, vc_32, ok_32 = triton_householder_eigh_unit_f64(s_32_u, use_interpreter=True)
    res_32 = float((s_32_u @ vc_32 - vc_32 * ev_32.unsqueeze(0)).norm().item() / s_32_u.norm().item())
    orth_32 = float((vc_32.T @ vc_32 - torch.eye(32, dtype=torch.float64)).norm().item())
    assert bool(ok_32.item()) and res_32 < 1e-13 and orth_32 < 1e-13

    z16 = torch.zeros((16, 16), dtype=torch.float64)
    ev_z, vc_z, ok_z = triton_householder_eigh_unit_f64(z16, use_interpreter=True)
    assert bool(ok_z.item()) and float(ev_z.abs().max().item()) == 0.0
    assert float((vc_z.T @ vc_z - torch.eye(16, dtype=torch.float64)).norm().item()) < 1e-14

    m1 = torch.tensor([[0.75]], dtype=torch.float64)
    ev_1, vc_1, ok_1 = triton_householder_eigh_unit_f64(m1, use_interpreter=True)
    assert bool(ok_1.item()) and abs(float(ev_1[0].item()) - 0.75) < 1e-14 and float(vc_1[0, 0].item()) == 1.0

    # 2. Multi-stream replay_or_capture_cuda_graph must capture with explicit pool=graph_pool_handle() & stream=cur_s
    class _FakeCUDAInput:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.shape = t.shape
            self.dtype = t.dtype
            self.device = torch.device("cuda:0")

        def copy_(self, other: _FakeCUDAInput) -> None:
            self._t.copy_(other._t)

        def clone(self) -> _FakeCUDAInput:
            return _FakeCUDAInput(self._t.clone())

    class _StubStream:
        def __init__(self, sid: int) -> None:
            self.cuda_stream = sid

    class _StubGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    class _StubGraphCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: object) -> None:
            return None

    pools_created: list[tuple[str, int]] = []
    graph_calls: list[tuple[object, object]] = []
    s_def, s0, s1 = _StubStream(0), _StubStream(101), _StubStream(202)
    cur_s = {"s": s_def}

    def _fake_pool() -> tuple[str, int]:
        tok = ("pool", len(pools_created) + 1)
        pools_created.append(tok)
        return tok

    def _fake_graph_ctx(_g: object, *, pool: object = None, stream: object = None) -> _StubGraphCtx:
        if stream is not None and getattr(stream, "cuda_stream", None) == 0:
            raise RuntimeError("CUDA forbids CUDAGraph capture on the default stream (cuda_stream == 0)")
        graph_calls.append((pool, stream))
        return _StubGraphCtx()

    orig_empty_like = torch.empty_like
    monkeypatch.setattr(torch, "empty_like", lambda x: _FakeCUDAInput(orig_empty_like(x._t)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: cur_s["s"])
    monkeypatch.setattr(torch.cuda, "default_stream", lambda _d=None: s_def)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _StubGraph)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _fake_pool)
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)

    gcache: dict[object, dict[str, object]] = {}
    inp = _FakeCUDAInput(torch.ones((4,), dtype=torch.float64))
    # Default stream (stream_id == 0): MUST pass stream=None + private pool (never stream=s_def!)
    _ = replay_or_capture_cuda_graph(gcache, "k", lambda a: (a.clone(),), (inp,))  # type: ignore[arg-type]
    # Non-default worker streams s0, s1: MUST pass stream=s0/s1 + distinct private pools!
    cur_s["s"] = s0
    _ = replay_or_capture_cuda_graph(gcache, "k", lambda a: (a.clone(),), (inp,))  # type: ignore[arg-type]
    cur_s["s"] = s1
    _ = replay_or_capture_cuda_graph(gcache, "k", lambda a: (a.clone(),), (inp,))  # type: ignore[arg-type]
    cur_s["s"] = s0
    _ = replay_or_capture_cuda_graph(gcache, "k", lambda a: (a.clone(),), (inp,))  # type: ignore[arg-type]

    assert pools_created == [("pool", 1), ("pool", 2), ("pool", 3)]
    assert graph_calls == [(("pool", 1), None), (("pool", 2), s0), (("pool", 3), s1)]
    assert gcache[("k", 0)]["pool"] == ("pool", 1)
    assert gcache[("k", 101)]["pool"] == ("pool", 2) and gcache[("k", 202)]["pool"] == ("pool", 3)
    assert gcache[("k", 0)]["graph"].replays == 1  # type: ignore[attr-defined]
    assert gcache[("k", 101)]["graph"].replays == 2 and gcache[("k", 202)]["graph"].replays == 1  # type: ignore[attr-defined]

