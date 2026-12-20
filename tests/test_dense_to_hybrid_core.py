# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for validators, ledgers, solvers, kl_interactions, bellman, and post_conversion."""

from __future__ import annotations

import itertools
import math

import pytest
import torch
import torch.nn.functional as F

from chord_v80.dense_to_hybrid import (
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    _assert_json_str_keys_v80,
    _import_sibling_module,
    _is_fake_mode_active,
    _no_autocast_ctx,
    _pure_spd_cg_solve_device_f64,
    _pure_spd_cholesky_solve_device_f64,
    _validate_bool_strict,
    _validate_float_strict,
    _validate_int_strict,
    _validate_seed_strict,
    adaptive_bounded_group_bytes_v80,
    adaptive_full_bytes_v80,
    adaptive_tree_levels_v80,
    adaptive_tree_slots_v80,
    assert_strict_rfc8259_json_v80,
    compute_control_a_four_arm_shapley_v80,
    compute_doc_starts_device_v80,
    compute_exact_gcd_byte_bins_v80,
    compute_group_storage_bytes_v80,
    compute_signed_pairwise_interaction_matrix_v80,
    coupled_protected_rollback_gate_v80,
    design_d_group_bytes_v80,
    dyadic_frontier_live_nodes_v80,
    exact_streaming_cache_ledger_v80,
    gpu_joint_bellman_dp_certified_v80,
    gpu_pairwise_interaction_bellman_dp_v80,
    plan_out_of_core_14b_residency_v80,
    qwen25_0p5b_parameter_ledger_v80,
    qwen25_dense_params_exact_v80,
    qwen25_four_tier_vocab_params_exact_v80,
    scale_preserving_suffix_ffn_scores_v80,
    sequential_eta_adaptive_protected_ridge_v80,
    static_dyadic_group_bytes_v80,
    streamed_terminal_kl_from_hidden_v80,
    streamed_terminal_rmsnorm_newton_cg_v80,
)


def test_validators_and_json_strict() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert not _is_fake_mode_active()
    with FakeTensorMode():
        assert _is_fake_mode_active()

    with _no_autocast_ctx(torch.device("cpu")):
        pass
    with _no_autocast_ctx(torch.device("meta")):
        pass

    assert _validate_int_strict(5, "x", min_val=0, max_val=10) == 5
    with pytest.raises(ValueError):
        _validate_int_strict(True, "x")
    with pytest.raises(ValueError):
        _validate_int_strict(-1, "x", min_val=0)

    assert _validate_float_strict(1.5, "f", min_val=0.0, max_val=2.0) == 1.5
    with pytest.raises(ValueError):
        _validate_float_strict(True, "f")
    with pytest.raises(ValueError):
        _validate_float_strict("1.0", "f")
    with pytest.raises(ValueError):
        _validate_float_strict(float("nan"), "f")
    with pytest.raises(ValueError):
        _validate_float_strict(-1.0, "f", min_val=0.0)
    with pytest.raises(ValueError):
        _validate_float_strict(3.0, "f", max_val=2.0)

    assert _validate_bool_strict(False, "b") is False
    with pytest.raises(ValueError):
        _validate_bool_strict(1, "b")
    assert _validate_seed_strict(42) == 42

    _assert_json_str_keys_v80({"a": [1, {"b": 2}]})
    with pytest.raises(TypeError):
        _assert_json_str_keys_v80({1: "bad"})
    with pytest.raises(TypeError):
        _assert_json_str_keys_v80([{"ok": [{2: "bad"}]}])
    assert '"x": 1' in assert_strict_rfc8259_json_v80({"x": 1})
    with pytest.raises(ValueError):
        assert_strict_rfc8259_json_v80({"x": float("nan")})

    mod = _import_sibling_module("eval_suite_v73")
    assert hasattr(mod, "assert_strict_rfc8259_json")
    with pytest.raises(ImportError):
        _import_sibling_module("nonexistent_module_xyz_v80")


def test_import_sibling_module_fallback_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    real_import = importlib.import_module

    def _fail_pkg_only(name: str, package: str | None = None):
        if name.startswith("benchmarks.v7_0_transport."):
            raise ImportError("forced pkg fail")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fail_pkg_only)
    m1 = _import_sibling_module("eval_suite_v73")
    assert hasattr(m1, "assert_strict_rfc8259_json")

    def _fail_all(name: str, package: str | None = None):
        raise ImportError("forced all import fail")

    monkeypatch.setattr(importlib, "import_module", _fail_all)
    m2 = _import_sibling_module("eval_suite_v73")
    assert hasattr(m2, "assert_strict_rfc8259_json")


def test_compute_doc_starts_device_all_branches() -> None:
    dev = torch.device("cpu")
    assert compute_doc_starts_device_v80(2, 0, dev).shape == (2, 0)
    assert torch.equal(compute_doc_starts_device_v80(2, 4, dev), torch.zeros((2, 4), dtype=torch.int64))
    assert torch.equal(
        compute_doc_starts_device_v80(2, 1, dev, torch.zeros((2, 1), dtype=torch.int64)),
        torch.zeros((2, 1), dtype=torch.int64),
    )
    docs = torch.tensor([[0, 0, 1, 1, 2], [5, 6, 6, 6, 7]], dtype=torch.int32)
    starts = compute_doc_starts_device_v80(2, 5, dev, docs)
    assert starts.tolist() == [[0, 0, 2, 2, 4], [0, 1, 1, 1, 4]]

    with pytest.raises(ValueError, match="shape"):
        compute_doc_starts_device_v80(2, 4, dev, torch.zeros((2, 3), dtype=torch.int64))
    with pytest.raises(ValueError, match="device"):
        compute_doc_starts_device_v80(2, 4, torch.device("meta"), torch.zeros((2, 4), dtype=torch.int64))
    with pytest.raises(ValueError, match="integer tensor"):
        compute_doc_starts_device_v80(2, 4, dev, torch.zeros((2, 4), dtype=torch.float32))


def test_ledgers_configs_and_routing_specs() -> None:
    p_led = qwen25_0p5b_parameter_ledger_v80()
    assert p_led["dense_total_params"] == 494_032_768
    assert p_led["four_tier_vocab_params"] == 73_170_944
    assert p_led["student_105_params"] == 394_942_336

    with pytest.raises(ValueError, match="divisible"):
        qwen25_dense_params_exact_v80(d_model=10, n_q_heads=3)
    with pytest.raises(ValueError, match="identical nonempty"):
        qwen25_four_tier_vocab_params_exact_v80(tier_counts=(10, 20), tier_ranks=(4,))  # type: ignore[arg-type]

    assert dyadic_frontier_live_nodes_v80(8192) == 19
    assert dyadic_frontier_live_nodes_v80(131072) == 31
    assert adaptive_tree_slots_v80(8192, 8) == 1020
    assert adaptive_tree_levels_v80(8192, window_size=32) == 8
    assert design_d_group_bytes_v80(32) == 26_376
    assert static_dyadic_group_bytes_v80(8192) == 136_472
    assert adaptive_full_bytes_v80(8192, 1) == adaptive_full_bytes_v80(8192, 1, n_levels=8)
    assert adaptive_bounded_group_bytes_v80(1024) == adaptive_bounded_group_bytes_v80(1024, n_levels=5)

    c8 = exact_streaming_cache_ledger_v80(8192)
    assert c8["d18_bytes"] == 2_577_984
    assert compute_group_storage_bytes_v80("exact", 10, head_dim=8) == 320
    assert compute_group_storage_bytes_v80("static_dyadic", 8192, window_size=16, sink_tokens=2, head_dim=8) == 17_088
    assert compute_group_storage_bytes_v80("adaptive_full", 96, window_size=16, sink_tokens=2, head_dim=8) == 5_338
    assert compute_group_storage_bytes_v80(
        "adaptive_bounded", 8192, archive_capacity=96, window_size=16, sink_tokens=2, head_dim=8
    ) == 5_338
    assert compute_group_storage_bytes_v80("design_d", 8192, window_size=32) == 26_376
    with pytest.raises(ValueError, match="Unknown group operator"):
        compute_group_storage_bytes_v80("bogus", 100)  # type: ignore[arg-type]

    ooc = plan_out_of_core_14b_residency_v80()
    assert ooc["fits_2slot_out_of_core"] and ooc["total_weight_bytes"] == 29_540_067_328

    cfg = DenseToHybridRecipeConfigV80()
    assert len(cfg.config_hash()) == 64
    with pytest.raises(ValueError, match="deployment_regime"):
        DenseToHybridRecipeConfigV80(deployment_regime="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="anatomy_windows"):
        DenseToHybridRecipeConfigV80(anatomy_windows=())
    with pytest.raises(ValueError, match="candidate_windows"):
        DenseToHybridRecipeConfigV80(candidate_windows=())
    with pytest.raises(ValueError, match="candidate_ranks"):
        DenseToHybridRecipeConfigV80(candidate_ranks=())

    spec = GroupRoutingSpecV80(op_mode="static_dyadic", page_size=16)
    assert spec.op_mode == "static_dyadic"
    with pytest.raises(ValueError, match="Invalid op_mode"):
        GroupRoutingSpecV80(op_mode="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="page_size >= 10"):
        GroupRoutingSpecV80(op_mode="static_dyadic", page_size=8)


def test_pure_spd_cholesky_and_cg_solvers() -> None:
    torch.manual_seed(7)
    for dt in (torch.float64, torch.float32):
        r = torch.randn((2, 5, 5), dtype=dt)
        a = r @ r.transpose(-1, -2) + 2.0 * torch.eye(5, dtype=dt)
        b = torch.randn((2, 5, 3), dtype=dt)
        x, ok = _pure_spd_cholesky_solve_device_f64(a, b)
        assert bool(ok.all().item())
        assert float((a @ x - b).abs().amax().item()) < (1e-11 if dt == torch.float64 else 1e-4)

        x_cg, ok_cg = _pure_spd_cg_solve_device_f64(lambda v, _a=a: _a @ v, b, max_iters=32, tol=1e-11)
        assert bool(ok_cg.all().item())
        assert float((a @ x_cg - b).abs().amax().item()) < (1e-8 if dt == torch.float64 else 1e-4)

        diag_p = a.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
        x_pcg, ok_pcg = _pure_spd_cg_solve_device_f64(
            lambda v, _a=a: _a @ v, b, diag_precond=diag_p, max_iters=32, tol=1e-11
        )
        assert bool(ok_pcg.all().item())
        assert float((a @ x_pcg - b).abs().amax().item()) < (1e-8 if dt == torch.float64 else 1e-4)

    # Edge cases: n=0, n=1, non-SPD, NaN, incompatible shapes
    x0, ok0 = _pure_spd_cholesky_solve_device_f64(
        torch.empty((0, 0), dtype=torch.float64), torch.empty((0, 2), dtype=torch.float64)
    )
    assert x0.shape == (0, 2) and bool(ok0.item())
    x1, ok1 = _pure_spd_cholesky_solve_device_f64(
        torch.tensor([[4.0]], dtype=torch.float64), torch.tensor([[8.0]], dtype=torch.float64)
    )
    assert bool(ok1.item()) and abs(float(x1.item()) - 2.0) < 1e-12
    x_bad, ok_bad = _pure_spd_cholesky_solve_device_f64(
        torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        torch.ones((2, 1), dtype=torch.float64),
    )
    assert not bool(ok_bad.item()) and float(x_bad.abs().amax().item()) == 0.0
    with pytest.raises(ValueError, match="Incompatible shapes"):
        _pure_spd_cholesky_solve_device_f64(torch.eye(3), torch.ones((2, 1)))


def test_kl_and_interactions_all_branches() -> None:
    torch.manual_seed(11)
    ht = torch.randn((10, 8), dtype=torch.float64)
    hs = ht + 0.1 * torch.randn((10, 8), dtype=torch.float64)
    wt = torch.randn((20, 8), dtype=torch.float64)
    ws = torch.randn((20, 8), dtype=torch.float64)
    bt = torch.randn((20,), dtype=torch.float64)
    bs = torch.randn((20,), dtype=torch.float64)
    tw = torch.ones((10,), dtype=torch.float64)
    tw[:5] = 0.0

    m_kl, tok_kl = streamed_terminal_kl_from_hidden_v80(
        ht, hs, wt, ws, teacher_bias=bt, student_bias=bs, vocab_chunk_size=6, token_weights=tw
    )
    lt = ht @ wt.t() + bt
    ls = hs @ ws.t() + bs
    ref_tok = (F.softmax(lt, dim=-1) * (F.log_softmax(lt, dim=-1) - F.log_softmax(ls, dim=-1))).sum(dim=-1)
    assert float((tok_kl - ref_tok).abs().amax().item()) < 1e-12
    assert abs(float(m_kl.item()) - float(ref_tok[5:].mean().item())) < 1e-12

    z0, empty_t = streamed_terminal_kl_from_hidden_v80(
        torch.empty((0, 8), dtype=torch.float64), torch.empty((0, 8), dtype=torch.float64), wt
    )
    assert float(z0.item()) == 0.0 and empty_t.numel() == 0
    m1, _ = streamed_terminal_kl_from_hidden_v80(ht, hs, wt[:1], vocab_chunk_size=1)
    assert float(m1.item()) == 0.0

    with pytest.raises(ValueError, match="2D"):
        streamed_terminal_kl_from_hidden_v80(ht.unsqueeze(0), hs, wt)
    with pytest.raises(ValueError, match="shape mismatch"):
        streamed_terminal_kl_from_hidden_v80(ht, hs[:5], wt)
    with pytest.raises(ValueError, match="hidden dim"):
        streamed_terminal_kl_from_hidden_v80(ht, hs, torch.randn((20, 4), dtype=torch.float64))
    with pytest.raises(ValueError, match="student_head_w"):
        streamed_terminal_kl_from_hidden_v80(ht, hs, wt, torch.randn((19, 8), dtype=torch.float64))

    inter = compute_signed_pairwise_interaction_matrix_v80(
        torch.tensor(0.1, dtype=torch.float64),
        torch.tensor([0.2, 0.3], dtype=torch.float64),
        torch.tensor([[0.9, 0.5], [0.5, 0.9]], dtype=torch.float64),
    )
    assert abs(float(inter[0, 0].item())) == 0.0 and abs(float(inter[0, 1].item()) - 0.1) < 1e-12
    with pytest.raises(ValueError, match="Expected k_pair"):
        compute_signed_pairwise_interaction_matrix_v80(torch.tensor(0.0), torch.zeros(2), torch.zeros((3, 3)))

    shap = compute_control_a_four_arm_shapley_v80(0.0, 0.1, 0.2, 0.35)
    assert shap["identity_residual"] <= 1e-14


def test_bellman_dp_and_pairwise_dp_all_branches() -> None:
    # GCD bins: error branches, infeasible, exact, outward-rounded conservative
    with pytest.raises(ValueError, match="nonempty"):
        compute_exact_gcd_byte_bins_v80([], 100)
    with pytest.raises(ValueError, match="equal action"):
        compute_exact_gcd_byte_bins_v80([[10, 20], [10]], 100)
    bins_inf, b_inf, u_inf, ex_inf, r_inf = compute_exact_gcd_byte_bins_v80([[100, 200], [100, 200]], 150)
    assert b_inf == 0 and u_inf == 1 and ex_inf and r_inf == 0 and bins_inf == [[1, 1], [1, 1]]
    bins_approx, b_ap, step_ap, ex_ap, r_ap = compute_exact_gcd_byte_bins_v80(
        [[0, 1000], [0, 1001]], 2000, max_dp_bins=5
    )
    assert not ex_ap and step_ap > 1 and r_ap == step_ap - 1 and b_ap <= 5 and len(bins_approx) == 2

    # Bellman DP validation errors
    z2 = torch.zeros((2, 2), dtype=torch.float64)
    i2 = torch.zeros((2, 2), dtype=torch.int64)
    b2 = torch.ones((2, 2), dtype=torch.bool)
    with pytest.raises(ValueError, match="2D"):
        gpu_joint_bellman_dp_certified_v80(z2.unsqueeze(0), z2, i2, i2, b2, 2)
    with pytest.raises(ValueError, match="Shape mismatch"):
        gpu_joint_bellman_dp_certified_v80(z2, torch.zeros((2, 3)), i2, i2, b2, 2)
    with pytest.raises(ValueError, match="N_stages >= 1"):
        gpu_joint_bellman_dp_certified_v80(
            torch.empty((0, 2)),
            torch.empty((0, 2)),
            torch.empty((0, 2), dtype=torch.int64),
            torch.empty((0, 2), dtype=torch.int64),
            torch.empty((0, 2), dtype=torch.bool),
            0,
        )

    # Single-stage + exact_budget_bin + infeasible
    c_infeas = gpu_joint_bellman_dp_certified_v80(z2, z2, i2, torch.ones((2, 2), dtype=torch.int64), b2, 1)
    assert not bool(c_infeas.feasible.item())
    c_exact = gpu_joint_bellman_dp_certified_v80(
        torch.tensor([[0.2, 0.1], [0.3, 0.05]], dtype=torch.float64),
        torch.zeros((2, 2), dtype=torch.float64),
        torch.tensor([[10, 20], [10, 20]], dtype=torch.int64),
        torch.tensor([[0, 1], [0, 1]], dtype=torch.int64),
        b2,
        1,
        exact_budget_bin=True,
    )
    assert bool(c_exact.feasible.item()) and int(c_exact.selected_actions.sum().item()) == 1

    # Pairwise DP: validation errors + w=0 + w=3 brute-force check
    with pytest.raises(ValueError, match="shape"):
        gpu_pairwise_interaction_bellman_dp_v80(torch.zeros((2, 3)), i2, b2, 1, (), torch.zeros((0, 0)))
    with pytest.raises(ValueError, match="w <= 8"):
        gpu_pairwise_interaction_bellman_dp_v80(
            torch.zeros((10, 2)),
            torch.zeros((10, 2), dtype=torch.int64),
            torch.ones((10, 2), dtype=torch.bool),
            2,
            list(range(9)),
            torch.zeros((9, 9)),
        )
    with pytest.raises(ValueError, match="distinct"):
        gpu_pairwise_interaction_bellman_dp_v80(z2, i2, b2, 1, (0, 0), torch.zeros((2, 2)))
    with pytest.raises(ValueError, match="interaction_matrix"):
        gpu_pairwise_interaction_bellman_dp_v80(z2, i2, b2, 1, (0,), torch.zeros((2, 2)))

    f0, a0, o0 = gpu_pairwise_interaction_bellman_dp_v80(
        torch.tensor([[0.4, 0.1], [0.2, 0.5]], dtype=torch.float64),
        torch.tensor([[0, 1], [0, 1]], dtype=torch.int64),
        b2,
        1,
        (),
        torch.zeros((0, 0), dtype=torch.float64),
        exact_budget_bin=False,
    )
    assert bool(f0.item()) and a0.tolist() == [1, 0] and abs(float(o0.item()) - 0.3) < 1e-12

    torch.manual_seed(13)
    pc = torch.rand((5, 2), dtype=torch.float64)
    pb = torch.tensor([[0, 1] for _ in range(5)], dtype=torch.int64)
    im = torch.tensor([[0.0, 0.2, -0.1], [0.2, 0.0, 0.15], [-0.1, 0.15, 0.0]], dtype=torch.float64)
    feas, _, opt = gpu_pairwise_interaction_bellman_dp_v80(
        pc, pb, torch.ones((5, 2), dtype=torch.bool), 2, (0, 2, 4), im, exact_budget_bin=True
    )
    best = min(
        sum(float(pc[i, c[i]]) for i in range(5))
        + sum(
            float(im[ra, rb])
            for ra in range(3)
            for rb in range(ra + 1, 3)
            if c[(0, 2, 4)[ra]] == 0 and c[(0, 2, 4)[rb]] == 0
        )
        for c in itertools.product((0, 1), repeat=5)
        if sum(c) == 2
    )
    assert bool(feas.item()) and abs(float(opt.item()) - best) < 1e-12


def test_post_conversion_solvers_all_branches() -> None:
    torch.manual_seed(19)
    e_loc = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    c2 = torch.tensor([2.0, 5.0], dtype=torch.float64)
    p_ans = torch.tensor([[0.5, 0.1], [0.2, 0.3]], dtype=torch.float64)
    sc = scale_preserving_suffix_ffn_scores_v80(e_loc, c2, protected_answer_energy=p_ans, answer_weight=2.0)
    assert torch.allclose(sc, c2.unsqueeze(1) * (e_loc + 2.0 * p_ans))
    with pytest.raises(ValueError, match="Expected local_ffn_energy"):
        scale_preserving_suffix_ffn_scores_v80(e_loc.unsqueeze(0), c2)
    with pytest.raises(ValueError, match="Layer count"):
        scale_preserving_suffix_ffn_scores_v80(e_loc, torch.ones(3))
    with pytest.raises(ValueError, match="protected_answer_energy"):
        scale_preserving_suffix_ffn_scores_v80(
            e_loc, c2, protected_answer_energy=torch.ones((2, 3)), answer_weight=1.0
        )

    # Protected ridge: held-out validation, protected validation, auto dual, error checks
    x_tr = torch.randn((16, 6), dtype=torch.float64)
    w0 = torch.randn((4, 6), dtype=torch.float64)
    e_tr = torch.randn((16, 4), dtype=torch.float64) * 0.2
    d_tr = torch.randn((16, 4), dtype=torch.float64) * 0.1
    x_v = torch.randn((8, 6), dtype=torch.float64)
    e_v = torch.randn((8, 4), dtype=torch.float64) * 0.2
    d_v = torch.randn((8, 4), dtype=torch.float64) * 0.1
    w_out, _, _, b_sq, a_sq = sequential_eta_adaptive_protected_ridge_v80(
        x_tr,
        w0,
        e_tr,
        d_tr,
        x_val=x_v,
        e_val=e_v,
        d_val=d_v,
        protected_x_val=x_v[:4],
        protected_e_val=e_v[:4],
        protected_d_val=d_v[:4],
        protected_b=torch.randn((2, 4), dtype=torch.float64),
    )
    assert float(a_sq.item()) <= float(b_sq.item()) + 1e-12 and w_out.shape == w0.shape
    # Auto dual when A > N
    w_auto_dual, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        x_tr[:3], w0, e_tr[:3], d_tr[:3], eta_grid=(0.5,), mu_grid=(1e-2,)
    )
    assert w_auto_dual.shape == w0.shape

    with pytest.raises(ValueError, match="2D"):
        sequential_eta_adaptive_protected_ridge_v80(x_tr.unsqueeze(0), w0, e_tr, d_tr)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        sequential_eta_adaptive_protected_ridge_v80(x_tr, w0[:, :4], e_tr, d_tr)
    with pytest.raises(ValueError, match="x_val"):
        sequential_eta_adaptive_protected_ridge_v80(x_tr, w0, e_tr, d_tr, x_val=x_v)
    with pytest.raises(ValueError, match="protected_x_val"):
        sequential_eta_adaptive_protected_ridge_v80(x_tr, w0, e_tr, d_tr, protected_x_val=x_v)
    with pytest.raises(ValueError, match="nonempty"):
        sequential_eta_adaptive_protected_ridge_v80(x_tr, w0, e_tr, d_tr, eta_grid=())
    with pytest.raises(ValueError, match="held-out"):
        sequential_eta_adaptive_protected_ridge_v80(x_tr, w0, e_tr, d_tr, x_val=x_v[:, :3], e_val=e_v, d_val=d_v)
    with pytest.raises(ValueError, match="protected validation"):
        sequential_eta_adaptive_protected_ridge_v80(
            x_tr, w0, e_tr, d_tr, protected_x_val=x_v[:, :3], protected_e_val=e_v, protected_d_val=d_v
        )
    with pytest.raises(ValueError, match="protected_b"):
        sequential_eta_adaptive_protected_ridge_v80(x_tr, w0, e_tr, d_tr, protected_b=torch.ones((1, 5)))

    assert coupled_protected_rollback_gate_v80(0.5, 0.4, 0.2, 0.2)[0] is True
    assert coupled_protected_rollback_gate_v80(0.5, 0.4, 0.2, 0.3) == (False, 0.5, 0.2)

    # Streamed terminal RMSNorm Newton-CG with custom student_head_w and protected_token_mask
    ht = torch.randn((12, 8), dtype=torch.float64)
    hs = ht + 0.1 * torch.randn((12, 8), dtype=torch.float64)
    wh = torch.randn((32, 8), dtype=torch.float64)
    pm = torch.zeros((12,), dtype=torch.bool)
    pm[:4] = True
    g_opt, k0, k1, acc = streamed_terminal_rmsnorm_newton_cg_v80(
        ht, hs, torch.ones((8,), dtype=torch.float64), wh, wh, newton_steps=2, cg_iters=6, vocab_chunk_size=10,
        protected_token_mask=pm,
    )
    assert g_opt.shape == (8,) and float(k1.item()) <= float(k0.item()) + 1e-12 and math.isfinite(float(k1.item()))
    assert isinstance(bool(acc.item()), bool)
    # V=1 edge case without protected mask
    _, k0_1, k1_1, _ = streamed_terminal_rmsnorm_newton_cg_v80(
        ht, hs, torch.ones((8,), dtype=torch.float64), wh[:1], newton_steps=1, cg_iters=2, vocab_chunk_size=1
    )
    assert float(k0_1.item()) == 0.0 and float(k1_1.item()) == 0.0
