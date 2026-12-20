# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Standalone self-test, synthetic smoke test, and 4-dtype FakeCUDA audit for dense_to_hybrid (NO pytest dep)."""

from __future__ import annotations

import itertools as _it
import platform
import time
from collections.abc import Callable
from dataclasses import replace as _dc_replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_to_hybrid import (
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    Iter2TrackSpecV80,
    _extract_model_final_hidden_v80,
    _import_sibling_module,
    _run_hf_dense_to_hybrid_pipeline_v80,
    adaptive_bounded_archive_attention_v80,
    assert_strict_rfc8259_json_v80,
    build_iter2_preregistered_tracks_v80,
    build_matched_byte_split_plan_gpu_v80,
    build_matched_byte_split_plan_v80,
    build_protected_subspace_b_gpu_v80,
    calibrate_design_d_rank_p_group_v80,
    compute_control_a_four_arm_shapley_v80,
    compute_exact_gcd_byte_bins_v80,
    compute_group_storage_bytes_v80,
    compute_signed_pairwise_interaction_matrix_v80,
    coupled_protected_rollback_gate_v80,
    design_d_rank_p_attention_v80,
    exact_streaming_cache_ledger_v80,
    gpu_attention_anatomy_probe_v80,
    gpu_joint_bellman_dp_certified_v80,
    gpu_pairwise_interaction_bellman_dp_v80,
    intra_layer_group_split_attention_v80,
    iter2_exact_streaming_cache_ledger_v80,
    make_default_design_d_params_v80,
    patch_hf_model_dense_to_hybrid_v80,
    plan_iter2_track_gpu_v80,
    plan_out_of_core_14b_residency_v80,
    qwen25_0p5b_parameter_ledger_v80,
    run_frozen_mixer_counterfactuals_v80,
    run_three_probe_diagnostic_gpu_v80,
    run_three_probe_diagnostic_suite_v80,
    scale_preserving_suffix_ffn_scores_v80,
    sequential_eta_adaptive_protected_ridge_v80,
    solve_heterogeneous_window_dp_gpu_v80,
    solve_wired_pairwise_retained_selection_gpu_v80,
    streamed_terminal_kl_from_hidden_v80,
    streamed_terminal_rmsnorm_newton_cg_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
    verify_affine_window_conservation_v80,
    wy_fused_physical_delta_step_v80,
)
from chord_v80.numerics.purity_spy import FOUR_DTYPES_V80


def _require_v80(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _run_hardened_fake_cuda_purity_audit_v80() -> dict[str, Any]:
    """Hardened 4-dtype (``BF16``/``FP16``/``FP32``/``FP64``) FakeCUDA dispatch spy with 8/8 positive controls."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    forbidden_substrings = (
        "_local_scalar_dense",
        "lift_fresh",
        "nonzero",
        "bincount",
        "aten.equal",
        "linalg_",
    )

    class _HardenedPuritySpy(TorchDispatchMode):
        def __init__(self, quad_t: int, quad_v: int) -> None:
            self.ops = 0
            self.quad_t = quad_t
            self.quad_v = quad_v
            self.violations: list[str] = []

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            self.ops += 1
            name = str(func)
            for bad in forbidden_substrings:
                if bad in name:
                    self.violations.append(f"forbidden_op:{name}")
            if "aten.index.Tensor" in name:
                for a in args:
                    if isinstance(a, (list, tuple)):
                        for sub in a:
                            if isinstance(sub, Tensor) and sub.dtype == torch.bool:
                                self.violations.append(f"bool_index:{name}")
            out = func(*args, **kwargs)
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for t in outs:
                if isinstance(t, Tensor):
                    if t.device.type != "cuda":
                        self.violations.append(f"non_cuda:{name}:{t.device}")
                    if t.ndim >= 2 and self.quad_t > 1 and t.shape[-1] == self.quad_t and t.shape[-2] == self.quad_t:
                        self.violations.append(f"quad_attn:{name}:{tuple(t.shape)}")
                    if t.ndim == 2 and self.quad_v > 1 and t.shape[-1] == self.quad_v and t.shape[0] > 1:
                        self.violations.append(f"full_vocab_logits:{name}:{tuple(t.shape)}")
            return out

    pos_controls: dict[str, bool] = {}
    with FakeTensorMode():
        x_c = torch.zeros((4, 4), device="cuda", dtype=torch.float32)

        def _check_trap(label: str, fn: Callable[[], Any]) -> None:
            with _HardenedPuritySpy(64, 256) as sp:
                try:
                    fn()
                except Exception:
                    pass
            pos_controls[label] = len(sp.violations) > 0

        _check_trap("cpu_factory_trapped", lambda: torch.zeros((2,), device="cpu"))
        _check_trap("lift_fresh_trapped", lambda: torch.tensor([1, 2], device="cuda"))
        _check_trap("nonzero_trapped", lambda: (x_c > 0).nonzero())
        _check_trap("bincount_trapped", lambda: torch.bincount(torch.zeros((4,), device="cuda", dtype=torch.int64)))
        _check_trap("bool_index_trapped", lambda: x_c[x_c > 0])
        _check_trap(
            "linalg_trapped",
            lambda: torch.linalg.solve_triangular(torch.eye(4, device="cuda"), x_c, upper=False),
        )
        _check_trap("quad_attn_trapped", lambda: torch.zeros((1, 2, 64, 64), device="cuda"))
        _check_trap("full_vocab_trapped", lambda: torch.zeros((32, 256), device="cuda"))

    if not all(pos_controls.values()):
        raise AssertionError(f"FakeCUDA positive control failed: {pos_controls}")

    per_dtype_ops: dict[str, int] = {}
    total_traps = 0
    for dt_name, dt in FOUR_DTYPES_V80:
        with FakeTensorMode():
            dev = torch.device("cuda:0")
            bsz, t_l, h_q, h_kv, d_k = 1, 96, 4, 2, 16
            q = torch.zeros((bsz, t_l, h_q, d_k), device=dev, dtype=dt)
            k = torch.zeros((bsz, t_l, h_kv, d_k), device=dev, dtype=dt)
            v = torch.zeros((bsz, t_l, h_kv, d_k), device=dev, dtype=dt)
            ans_m = torch.zeros((bsz, t_l), device=dev, dtype=torch.bool)
            h_t = torch.zeros((32, 16), device=dev, dtype=dt)
            h_s = torch.zeros((32, 16), device=dev, dtype=dt)
            w_lm = torch.zeros((256, 16), device=dev, dtype=dt)
            g_rms = torch.ones((16,), device=dev, dtype=dt)

            with _HardenedPuritySpy(t_l, 256) as sp:
                _ = gpu_attention_anatomy_probe_v80(
                    q, k, windows=(16, 32), sink_tokens=4, answer_source_mask=ans_m, query_tile=32, key_tile=32
                )
                p3 = make_default_design_d_params_v80(
                    h_kv, h_q // h_kv, window_size=16, sink_tokens=4, write_rank=3, device=dev, dtype=dt
                )
                _ = design_d_rank_p_attention_v80(q, k, v, p3, query_tile=32)
                p0 = make_default_design_d_params_v80(
                    h_kv, h_q // h_kv, window_size=0, sink_tokens=0, write_rank=1, device=dev, dtype=dt
                )
                _ = design_d_rank_p_attention_v80(q, k, v, p0, query_tile=32)
                _ = calibrate_design_d_rank_p_group_v80(
                    q[:, :24],
                    k[:, :24],
                    v[:, :24],
                    window_size=8,
                    sink_tokens=2,
                    write_rank=2,
                    decay_grid=(0.0, 1e-2),
                    beta0_grid=(0.0, 0.25),
                    gamma_extra_grid=(0.0, 0.25),
                    query_tile=12,
                    key_tile=12,
                )
                _ = adaptive_bounded_archive_attention_v80(
                    q, k, v, archive_capacity=64, window_size=16, sink_tokens=4, query_tile=32
                )
                _ = intra_layer_group_split_attention_v80(
                    q,
                    k,
                    v,
                    [
                        GroupRoutingSpecV80(
                            op_mode="adaptive_bounded", window_size=16, sink_tokens=4, archive_capacity=64, rotary_dim=8
                        ),
                        GroupRoutingSpecV80(
                            op_mode="design_d", window_size=16, sink_tokens=4, write_rank=2, rotary_dim=8
                        ),
                    ],
                    query_tile=32,
                )
                _ = streamed_terminal_kl_from_hidden_v80(h_t, h_s, w_lm, vocab_chunk_size=64)
                _ = compute_signed_pairwise_interaction_matrix_v80(
                    torch.zeros((), device=dev, dtype=torch.float64),
                    torch.zeros((4,), device=dev, dtype=torch.float64),
                    torch.zeros((4, 4), device=dev, dtype=torch.float64),
                )
                _ = gpu_joint_bellman_dp_certified_v80(
                    torch.zeros((6, 2), device=dev, dtype=torch.float64),
                    torch.zeros((6, 2), device=dev, dtype=torch.float64),
                    torch.ones((6, 2), device=dev, dtype=torch.int64),
                    torch.zeros((6, 2), device=dev, dtype=torch.int64),
                    torch.ones((6, 2), device=dev, dtype=torch.bool),
                    4,
                )
                _ = gpu_pairwise_interaction_bellman_dp_v80(
                    torch.zeros((6, 2), device=dev, dtype=torch.float64),
                    torch.ones((6, 2), device=dev, dtype=torch.int64),
                    torch.ones((6, 2), device=dev, dtype=torch.bool),
                    6,
                    (0, 2, 4),
                    torch.zeros((3, 3), device=dev, dtype=torch.float64),
                )
                _ = build_matched_byte_split_plan_gpu_v80(
                    torch.zeros((4, 2), device=dev, dtype=torch.float64),
                    torch.zeros((4, 2), device=dev, dtype=torch.float64),
                    n_retained_groups=2,
                    retained_mode="static_dyadic",
                    seqlen=8192,
                    converted_window=32,
                    n_w26_groups=2,
                    head_dim=8,
                )
                _ = scale_preserving_suffix_ffn_scores_v80(
                    torch.ones((4, 4), device=dev, dtype=dt),
                    torch.ones((4,), device=dev, dtype=dt),
                )
                _ = sequential_eta_adaptive_protected_ridge_v80(
                    torch.zeros((16, 8), device=dev, dtype=dt),
                    torch.zeros((8, 8), device=dev, dtype=dt),
                    torch.zeros((16, 8), device=dev, dtype=dt),
                    torch.zeros((16, 8), device=dev, dtype=dt),
                    eta_grid=(0.0, 0.5),
                    mu_grid=(1e-2,),
                    protected_b=torch.ones((2, 8), device=dev, dtype=dt),
                    use_dual=False,
                )
                _ = sequential_eta_adaptive_protected_ridge_v80(
                    torch.zeros((8, 16), device=dev, dtype=dt),
                    torch.zeros((8, 16), device=dev, dtype=dt),
                    torch.zeros((8, 8), device=dev, dtype=dt),
                    torch.zeros((8, 8), device=dev, dtype=dt),
                    eta_grid=(0.0, 1.0),
                    mu_grid=(1e-2,),
                    use_dual=True,
                )
                p3_tau = make_default_design_d_params_v80(
                    h_kv,
                    h_q // h_kv,
                    window_size=16,
                    sink_tokens=4,
                    write_rank=3,
                    device=dev,
                    dtype=dt,
                    include_trace_cumulant=True,
                )
                _ = design_d_rank_p_attention_v80(q, k, v, p3_tau, query_tile=32)
                _ = calibrate_design_d_rank_p_group_v80(
                    q[:, :24],
                    k[:, :24],
                    v[:, :24],
                    window_size=8,
                    sink_tokens=2,
                    write_rank=3,
                    decay_grid=(0.0, 1e-2),
                    beta0_grid=(0.0, 0.25),
                    gamma_extra_grid=(0.0, 0.15),
                    query_tile=12,
                    key_tile=12,
                    rho_weighted=True,
                    include_trace_cumulant=True,
                )
                _ = solve_wired_pairwise_retained_selection_gpu_v80(
                    torch.zeros((4, 2), device=dev, dtype=dt),
                    torch.zeros((4, 2), device=dev, dtype=dt),
                    (0, 2, 5),
                    torch.zeros((3, 3), device=dev, dtype=dt),
                    n_retained_groups=2,
                )
                _ = solve_heterogeneous_window_dp_gpu_v80(
                    torch.zeros((6, 5), device=dev, dtype=dt),
                    torch.zeros((6, 5), device=dev, dtype=dt),
                    (16, 32, 64, 128, 256),
                    256,
                    head_dim=16,
                    include_trace_cumulant=True,
                )
                _ = plan_iter2_track_gpu_v80(
                    torch.zeros((4, 2, 3), device=dev, dtype=dt),
                    torch.zeros((4, 2, 3), device=dev, dtype=dt),
                    (16, 32, 64),
                    Iter2TrackSpecV80(
                        name="FakeAudit", n_ab1024=1, n_ab512=1, window_sum_budget=160, candidate_windows=(16, 32, 64)
                    ),
                    risk_site_indices=(0, 2, 5),
                    interaction_matrix=torch.zeros((3, 3), device=dev, dtype=dt),
                    head_dim=16,
                )
                _ = build_protected_subspace_b_gpu_v80(
                    torch.zeros((2, 16), device=dev, dtype=torch.int64),
                    torch.ones((2, 16), device=dev, dtype=torch.bool),
                    w_lm,
                )
                _ = streamed_terminal_rmsnorm_newton_cg_v80(h_t, h_s, g_rms, w_lm, newton_steps=1, cg_iters=4)
            per_dtype_ops[dt_name] = sp.ops
            total_traps += len(sp.violations)
            if sp.violations:
                raise AssertionError(f"FakeCUDA purity violation in {dt_name}: {sp.violations[:10]}")

            with _HardenedPuritySpy(64, 257) as sp_b16a:
                _ = gpu_attention_anatomy_probe_v80(
                    torch.zeros((1, 64, 4, 16), device=dev, dtype=dt),
                    torch.zeros((1, 64, 2, 16), device=dev, dtype=dt),
                    windows=(16, 32),
                    sink_tokens=4,
                )
                _ = streamed_terminal_kl_from_hidden_v80(
                    torch.zeros((33, 16), device=dev, dtype=dt),
                    torch.zeros((33, 16), device=dev, dtype=dt),
                    torch.zeros((257, 16), device=dev, dtype=dt),
                )
            if sp_b16a.violations:
                raise AssertionError(f"B16 default-tile violation (64/257) in {dt_name}: {sp_b16a.violations[:10]}")
            with _HardenedPuritySpy(11, 103) as sp_b16b:
                _ = calibrate_design_d_rank_p_group_v80(
                    torch.zeros((1, 11, 4, 8), device=dev, dtype=dt),
                    torch.zeros((1, 11, 2, 8), device=dev, dtype=dt),
                    torch.zeros((1, 11, 2, 8), device=dev, dtype=dt),
                    window_size=4,
                    sink_tokens=2,
                    write_rank=1,
                    decay_grid=(0.0,),
                    beta0_grid=(0.0,),
                )
                _ = streamed_terminal_rmsnorm_newton_cg_v80(
                    torch.zeros((11, 8), device=dev, dtype=dt),
                    torch.zeros((11, 8), device=dev, dtype=dt),
                    torch.ones((8,), device=dev, dtype=dt),
                    torch.zeros((103, 8), device=dev, dtype=dt),
                    newton_steps=1,
                    cg_iters=2,
                )
            if sp_b16b.violations:
                raise AssertionError(f"B16 default-tile violation (11/103) in {dt_name}: {sp_b16b.violations[:10]}")
            with _HardenedPuritySpy(32, 257) as sp_b16c:
                p_w32 = make_default_design_d_params_v80(
                    2, 2, window_size=32, sink_tokens=4, write_rank=1, device=dev, dtype=dt
                )
                _ = design_d_rank_p_attention_v80(
                    torch.zeros((1, 32, 4, 8), device=dev, dtype=dt),
                    torch.zeros((1, 32, 2, 8), device=dev, dtype=dt),
                    torch.zeros((1, 32, 2, 8), device=dev, dtype=dt),
                    p_w32,
                )
            if sp_b16c.violations:
                raise AssertionError(f"B16 direct Design-D T=W=32 violation in {dt_name}: {sp_b16c.violations[:10]}")
            per_dtype_ops[dt_name] += sp_b16a.ops + sp_b16b.ops + sp_b16c.ops

    from transformers import Qwen2Config, Qwen2ForCausalLM

    qcfg_fk = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        with torch.device(dev):
            m_fk = Qwen2ForCausalLM(qcfg_fk).eval()
        split_fk = [
            [
                GroupRoutingSpecV80(
                    op_mode="adaptive_bounded", window_size=16, sink_tokens=4, archive_capacity=48, rotary_dim=8
                ),
                GroupRoutingSpecV80(op_mode="design_d", window_size=16, sink_tokens=4, write_rank=2, rotary_dim=8),
            ]
            for _ in range(2)
        ]
        patch_hf_model_dense_to_hybrid_v80(m_fk, split_fk, query_tile=32)
        ids_fk = torch.zeros((1, 96), device=dev, dtype=torch.int64)
        mask_fk = torch.ones((1, 96), device=dev, dtype=torch.int64)
        with _HardenedPuritySpy(96, 256) as sp_hf:
            _ = _extract_model_final_hidden_v80(m_fk, ids_fk, attention_mask=mask_fk)
        unpatch_hf_model_dense_to_hybrid_v80(m_fk)
        if sp_hf.violations:
            raise AssertionError(f"Full-model Qwen2 FakeCUDA masked prefill violation: {sp_hf.violations[:10]}")
        exact_fk = [
            [
                GroupRoutingSpecV80(op_mode="exact", window_size=16, sink_tokens=4, page_size=16, rotary_dim=8)
                for _ in range(2)
            ]
            for _ in range(2)
        ]
        patch_hf_model_dense_to_hybrid_v80(m_fk, exact_fk)
        with _HardenedPuritySpy(37, 256) as sp_hf37:
            _ = _extract_model_final_hidden_v80(m_fk, torch.zeros((1, 37), device=dev, dtype=torch.int64))
        unpatch_hf_model_dense_to_hybrid_v80(m_fk)
        if sp_hf37.violations:
            raise AssertionError(f"B16 Qwen2 T=37 default-tile violation: {sp_hf37.violations[:10]}")
        cfg_fk_diag = DenseToHybridRecipeConfigV80(
            anatomy_windows=(8, 16),
            sink_tokens=2,
            page_size=16,
            adaptive_window=16,
            query_tile=16,
            key_tile=16,
            vocab_chunk_size=64,
            top_risk_sites=4,
        )
        with _HardenedPuritySpy(37, 256) as sp_diag37:
            _ = run_three_probe_diagnostic_gpu_v80(
                m_fk,
                torch.zeros((1, 37), device=dev, dtype=torch.int64),
                cfg_fk_diag,
                probe_w26=False,
                calibrate_design_d=False,
            )
        if sp_diag37.violations:
            raise AssertionError(f"B16/B17 unmodified FakeCUDA diagnostic violation: {sp_diag37.violations[:10]}")
        hf_fake_ops = sp_hf.ops + sp_hf37.ops + sp_diag37.ops

    return {
        "positive_controls": pos_controls,
        "positive_controls_passed": f"{sum(pos_controls.values())}/{len(pos_controls)}",
        "per_dtype_ops": per_dtype_ops,
        "full_model_qwen2_masked_ops": hf_fake_ops,
        "total_ops": sum(per_dtype_ops.values()) + hf_fake_ops,
        "fake_cuda_purity_traps": total_traps,
    }


def run_self_test_v80() -> dict[str, Any]:
    """Comprehensive synthetic verification suite covering all Lean #44 ledgers, operators, DP, & 4-dtype FakeCUDA."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    torch.manual_seed(20261219)

    p_led = qwen25_0p5b_parameter_ledger_v80()
    _require_v80(p_led["dense_total_params"] == 494_032_768, "dense_total_params mismatch")
    _require_v80(p_led["four_tier_vocab_params"] == 73_170_944, "four_tier_vocab_params mismatch")
    _require_v80(p_led["vocab_saving_params"] == 62_963_712, "vocab_saving_params mismatch")
    _require_v80(p_led["vocab_saving_in_ffn_groups"] == 183, "vocab_saving_in_ffn_groups mismatch")
    _require_v80(p_led["student_57_params"] == 411_457_408, "student_57_params mismatch")
    _require_v80(p_led["student_104_params"] == 395_286_400, "student_104_params mismatch")
    _require_v80(p_led["student_105_params"] == 394_942_336, "student_105_params mismatch")
    _require_v80(
        5 * p_led["student_105_params"] <= 4 * p_led["dense_total_params"] < 5 * p_led["student_104_params"],
        "20% threshold witness mismatch",
    )

    c8 = exact_streaming_cache_ledger_v80(8192)
    c128 = exact_streaming_cache_ledger_v80(131072)
    _require_v80(c8["dense_bytes"] == 100_663_296 and c8["static_dyadic_nodes"] == 19, "8K dense/dyadic mismatch")
    _require_v80(
        c8["design_d_layer_bytes"]
        == {"16": 44_560, "26": 49_680, "32": 52_752, "64": 69_136, "128": 101_904, "256": 167_440},
        "design_d_layer_bytes mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80("static_dyadic", 8192, window_size=16, sink_tokens=2, head_dim=8) == 17_088,
        "B01 noncanonical static_dyadic storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80(
            "adaptive_full", 96, window_size=16, sink_tokens=2, page_size=16, head_dim=8
        )
        == 5_338,
        "B01 adaptive_full T=96,d=8,W=16,S=2 storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80(
            "adaptive_full", 128, window_size=256, sink_tokens=4, page_size=16, head_dim=64
        )
        == 34_008,
        "B01 adaptive_full T=128,d=64,W=256,S=4 storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80(
            "adaptive_full", 512, window_size=256, sink_tokens=4, page_size=16, head_dim=64
        )
        == 187_848,
        "B01 adaptive_full T=512,d=64,W=256,S=4 storage mismatch",
    )
    _require_v80(
        compute_group_storage_bytes_v80(
            "adaptive_bounded", 8192, archive_capacity=96, window_size=16, sink_tokens=2, page_size=16, head_dim=8
        )
        == 5_338,
        "B01 adaptive_bounded geometry forwarding mismatch",
    )
    eval73_st = _import_sibling_module("eval_suite_v73")
    eval73_st.assert_strict_rfc8259_json(c8)
    eval73_st.assert_strict_rfc8259_json(c128)
    _require_v80(
        c8["d18_bytes"] == 2_577_984 and c8["d16_bytes"] == 3_018_368 and c8["d12_bytes"] == 3_899_136,
        "8K D18/D16/D12 bytes mismatch",
    )
    _require_v80(c8["d18_split_equal_bytes"] == 2_577_984, "D18 equal-byte split mismatch")
    _require_v80(
        c8["adaptive_slots"] == 1020
        and c8["adaptive_1group_bytes"] == 3_119_568
        and c8["adaptive_2group_bytes"] == 6_135_740,
        "8K adaptive_full ledger mismatch",
    )
    _require_v80(c8["r2_unrestricted_adaptive_12g_36w64_bytes"] == 38_679_264, "R2 unrestricted adaptive mismatch")
    _require_v80(
        c8["bounded_cap1024_1group_bytes"] == 386_768 and c8["bounded_4g_44w64_bytes"] == 3_068_064,
        "8K bounded archive ledger mismatch",
    )
    _require_v80(c128["dense_bytes"] == 1_610_612_736 and c128["static_dyadic_nodes"] == 31, "128K dense/dyadic")
    _require_v80(
        c128["d18_bytes"] == 3_076_800 and c128["d16_bytes"] == 3_683_456 and c128["d12_bytes"] == 4_896_768,
        "128K D18/D16/D12 mismatch",
    )
    _require_v80(
        c128["adaptive_slots"] == 16_380 and c128["adaptive_2group_bytes"] == 98_280_380,
        "128K adaptive_full mismatch",
    )
    ooc14 = plan_out_of_core_14b_residency_v80()
    _require_v80(
        ooc14["total_weight_bytes"] == 29_540_067_328
        and ooc14["frame_bytes"] == 41_943_040
        and ooc14["fits_2slot_out_of_core"],
        "14B OOC residency ledger mismatch",
    )

    max_wy_err = 0.0
    for case_name, init_nonzero, zero_beta, collinear in (
        ("zero_state", False, False, False),
        ("nonzero_state", True, False, False),
        ("zero_beta_identity", True, True, False),
        ("near_collinear_keys", True, False, True),
    ):
        x_s = (
            torch.randn((2, 2, 9, 8), dtype=torch.float64, device=dev)
            if init_nonzero
            else torch.zeros((2, 2, 9, 8), dtype=torch.float64, device=dev)
        )
        ks = torch.randn((2, 2, 3, 8), dtype=torch.float64, device=dev)
        if collinear:
            ks[:, :, 1, :] = ks[:, :, 0, :] + 1e-6 * torch.randn_like(ks[:, :, 0, :])
            ks[:, :, 2, :] = ks[:, :, 0, :] - 1e-6 * torch.randn_like(ks[:, :, 0, :])
        ks = ks / ks.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        vs = torch.randn((2, 2, 3, 9), dtype=torch.float64, device=dev)
        bs = (
            torch.zeros((2, 2, 3), dtype=torch.float64, device=dev)
            if zero_beta
            else torch.tensor([[[0.3, 0.7, 0.5]]], dtype=torch.float64, device=dev).expand(2, 2, 3)
        )
        s_wy = wy_fused_physical_delta_step_v80(x_s, ks, vs, bs)
        s_seq = x_s.clone()
        for pi in range(3):
            kp = ks[..., pi, :]
            vp = vs[..., pi, :]
            bp = bs[..., pi : pi + 1]
            err_v = vp - torch.einsum("...md,...d->...m", s_seq, kp)
            s_seq = s_seq + torch.einsum("...m,...d->...md", bp * err_v, kp)
        err = float((s_wy - s_seq).abs().amax().item())
        max_wy_err = max(max_wy_err, err)
        if err > 1e-13:
            raise AssertionError(f"WY fusion parity failed on {case_name}: err={err}")
        if zero_beta and float((s_wy - x_s).abs().amax().item()) > 0.0:
            raise AssertionError("Theorem 8 violation: beta=0 write was not exact identity!")

    q_d = torch.randn((2, 28, 4, 8), dtype=torch.float64, device=dev)
    k_d = torch.randn((2, 28, 2, 8), dtype=torch.float64, device=dev)
    v_d = torch.randn((2, 28, 2, 8), dtype=torch.float64, device=dev)
    docs_d = torch.cat(
        [torch.zeros((2, 14), dtype=torch.int64, device=dev), torch.ones((2, 14), dtype=torch.int64, device=dev)],
        dim=1,
    )
    p1_d = make_default_design_d_params_v80(
        2, 2, window_size=4, sink_tokens=2, write_rank=1, device=dev, dtype=torch.float64
    )
    p3_pad = _dc_replace(p1_d, write_rank=3)
    o_r1, _ = design_d_rank_p_attention_v80(q_d, k_d, v_d, p1_d, doc_ids=docs_d)
    o_r3, _ = design_d_rank_p_attention_v80(q_d, k_d, v_d, p3_pad, doc_ids=docs_d)
    pad_err = float((o_r1 - o_r3).abs().amax().item())
    if pad_err > 1e-14:
        raise AssertionError(f"Theorem 8 rank-padding inclusion failed: pad_err={pad_err}")

    p0_d = make_default_design_d_params_v80(
        2, 2, window_size=0, sink_tokens=0, write_rank=1, device=dev, dtype=torch.float64
    )
    o_pure, _ = design_d_rank_p_attention_v80(q_d, k_d, v_d, p0_d, doc_ids=docs_d)
    if not bool(torch.isfinite(o_pure).all().item()):
        raise AssertionError("W=0 pure_delta ablation produced non-finite outputs!")
    k_nan_dd = k_d.clone()
    k_nan_dd[:, -1, :, :] = float("nan")
    o_r1_nan, _ = design_d_rank_p_attention_v80(q_d, k_nan_dd, v_d, p1_d, doc_ids=docs_d)
    if float((o_r1[:, :-1] - o_r1_nan[:, :-1]).abs().amax().item()) > 1e-14:
        raise AssertionError("Design-D future-NaN isolation violated!")

    p_cal1, loss_cal1 = calibrate_design_d_rank_p_group_v80(
        q_d,
        k_d,
        v_d,
        window_size=4,
        sink_tokens=2,
        write_rank=1,
        decay_grid=(0.0, 1e-2),
        beta0_grid=(0.0, 0.25),
        doc_ids=docs_d,
        query_tile=14,
        key_tile=14,
    )
    p_cal2, loss_cal2 = calibrate_design_d_rank_p_group_v80(
        q_d,
        k_d,
        v_d,
        window_size=4,
        sink_tokens=2,
        write_rank=2,
        decay_grid=(0.0, 1e-2),
        beta0_grid=(0.0, 0.25),
        gamma_extra_grid=(0.0, 0.25),
        doc_ids=docs_d,
        query_tile=14,
        key_tile=14,
    )
    _require_v80(p_cal1.key_norm_eps == 1e-6 and p_cal2.key_norm_eps == 1e-6, "B02 key_norm_eps mismatch")
    if float((loss_cal2 - loss_cal1).amax().item()) > 1e-12:
        raise AssertionError(f"Theorem 8 monotone calibration violated: rank2={loss_cal2} > rank1={loss_cal1}")
    p_bf1, l_bf1 = calibrate_design_d_rank_p_group_v80(
        q_d.to(dtype=torch.bfloat16),
        k_d.to(dtype=torch.bfloat16),
        v_d.to(dtype=torch.bfloat16),
        window_size=4,
        sink_tokens=2,
        write_rank=1,
        decay_grid=(0.0, 1e-2),
        beta0_grid=(0.0, 0.25),
    )
    p_bf2, l_bf2 = calibrate_design_d_rank_p_group_v80(
        q_d.to(dtype=torch.bfloat16),
        k_d.to(dtype=torch.bfloat16),
        v_d.to(dtype=torch.bfloat16),
        window_size=4,
        sink_tokens=2,
        write_rank=2,
        decay_grid=(0.0, 1e-2),
        beta0_grid=(0.0, 0.25),
        gamma_extra_grid=(0.0, 0.25),
    )
    _require_v80(p_bf1.s_y.dtype == torch.float32 and p_bf2.s_y.dtype == torch.float32, "B02 BF16 cal must stay FP32")
    _require_v80(float((l_bf2 - l_bf1).amax().item()) <= 1e-12, "B02 BF16 calibration Rank-2 > Rank-1")
    _, loss_all_nan = calibrate_design_d_rank_p_group_v80(
        q_d,
        torch.full_like(k_d, float("nan")),
        v_d,
        window_size=4,
        sink_tokens=2,
        write_rank=1,
        decay_grid=(0.0,),
        beta0_grid=(0.0,),
    )
    _require_v80(bool(torch.isnan(loss_all_nan).all().item()), "B02 all-NaN calibration keys must return NaN loss")

    o_bnd_clean = adaptive_bounded_archive_attention_v80(
        q_d, k_d, v_d, archive_capacity=10, window_size=4, sink_tokens=2, doc_ids=docs_d
    )
    k_fut_mut = k_d.clone()
    k_fut_mut[:, -1, :, :] = 1e6
    o_bnd_mut = adaptive_bounded_archive_attention_v80(
        q_d, k_fut_mut, v_d, archive_capacity=10, window_size=4, sink_tokens=2, doc_ids=docs_d
    )
    bnd_causality_err = float((o_bnd_clean[:, :-1] - o_bnd_mut[:, :-1]).abs().amax().item())
    if bnd_causality_err > 0.0:
        raise AssertionError(f"adaptive_bounded causality leak detected: err={bnd_causality_err}")
    o_bnd_nan = adaptive_bounded_archive_attention_v80(
        q_d, k_nan_dd, v_d, archive_capacity=10, window_size=4, sink_tokens=2, doc_ids=docs_d
    )
    if float((o_bnd_clean[:, :-1] - o_bnd_nan[:, :-1]).abs().amax().item()) > 1e-14:
        raise AssertionError("adaptive_bounded future-NaN isolation violated!")

    k_nan = k_d.clone()
    k_nan[:, -1, :, :] = float("nan")
    q_m = torch.ones((2, 28), dtype=torch.bool, device=dev)
    q_m[:, -1] = False
    rep_clean = gpu_attention_anatomy_probe_v80(
        q_d, k_d, windows=(4, 8), sink_tokens=2, doc_ids=docs_d, query_mask=q_m, query_tile=8, key_tile=8
    )
    rep_nan = gpu_attention_anatomy_probe_v80(
        q_d, k_nan, windows=(4, 8), sink_tokens=2, doc_ids=docs_d, query_mask=q_m, query_tile=8, key_tile=8
    )
    if float((rep_clean.local_mass - rep_nan.local_mass).abs().amax().item()) > 1e-14:
        raise AssertionError("Probe 1 future-NaN isolation violated!")
    mass_sum = rep_clean.local_mass + rep_clean.sink_mass + rep_clean.remote_mass
    if float((mass_sum - 1.0).abs().amax().item()) > 1e-12:
        raise AssertionError(f"Probe 1 mass partition violated: {mass_sum}")
    q_u6 = torch.zeros((1, 6, 2, 4), dtype=torch.float64, device=dev)
    k_u6 = torch.zeros((1, 6, 1, 4), dtype=torch.float64, device=dev)
    ans_u6 = torch.tensor([[False, False, True, False, False, False]], device=dev)
    ans_snk6 = torch.tensor([[True, False, False, False, False, False]], device=dev)
    ind_u6 = torch.tensor([[False, False, True, False, False, False]], device=dev)
    ind_c6 = torch.tensor([[False, False, False, True, False, False]], device=dev)
    qm_u6 = torch.tensor([[False, False, False, False, False, True]], device=dev)
    rep_u6 = gpu_attention_anatomy_probe_v80(
        q_u6,
        k_u6,
        windows=(2, 4),
        sink_tokens=1,
        answer_source_mask=ans_u6,
        induction_mask=ind_u6,
        induction_control_mask=ind_c6,
        query_mask=qm_u6,
    )
    rep_snk6 = gpu_attention_anatomy_probe_v80(
        q_u6, k_u6, windows=(2, 4), sink_tokens=1, answer_source_mask=ans_snk6, query_mask=qm_u6
    )
    _require_v80(float(rep_u6.remote_copy_score.abs().amax().item()) <= 1e-14, "B03 uniform remote_copy_score != 0")
    _require_v80(float(rep_u6.induction_score.abs().amax().item()) <= 1e-14, "B03 uniform induction_score != 0")
    _require_v80(float(rep_snk6.remote_copy_mass.abs().amax().item()) <= 1e-14, "B03 sink leaked to remote_copy_mass")

    n_st, n_ac = 6, 3
    kl_dp = torch.rand((n_st, n_ac), dtype=torch.float64, device=dev) * 0.5
    ret_dp = torch.rand((n_st, n_ac), dtype=torch.float64, device=dev) * 0.2
    byt_list = [[26376, 34568, 136472] for _ in range(n_st)]
    max_b_dp = 2 * 136472 + 4 * 34568
    bins_list, b_bins, u_b, is_ex, r_b = compute_exact_gcd_byte_bins_v80(byt_list, max_b_dp)
    _require_v80(is_ex and r_b == 0, "Expected exact GCD discretization for test 4")
    cert_dp = gpu_joint_bellman_dp_certified_v80(
        kl_dp,
        ret_dp,
        torch.tensor(byt_list, dtype=torch.int64, device=dev),
        torch.tensor(bins_list, dtype=torch.int64, device=dev),
        torch.ones((n_st, n_ac), dtype=torch.bool, device=dev),
        b_bins,
        price_kl=1.0,
        price_ret=4.0,
        price_bytes=1e-9,
        unit_bytes=u_b,
        discretization_exact=is_ex,
        max_bin_rounding_bytes=r_b,
    )
    _require_v80(bool(cert_dp.feasible.item()), "Bellman DP test 4 unexpectedly infeasible")
    best_bf = float("inf")
    for combo in _it.product(range(n_ac), repeat=n_st):
        tb = sum(byt_list[i][combo[i]] for i in range(n_st))
        if tb <= max_b_dp:
            sc = sum(
                1.0 * float(kl_dp[i, combo[i]]) + 4.0 * float(ret_dp[i, combo[i]]) + 1e-9 * byt_list[i][combo[i]]
                for i in range(n_st)
            )
            if sc < best_bf:
                best_bf = sc
    dp_cost = float(cert_dp.selected_scalar_cost.item())
    dp_gap = float(cert_dp.certified_gap.item())
    if abs(dp_cost - best_bf) > 1e-12 or dp_gap > 1e-10:
        raise AssertionError(f"Bellman DP optimality mismatch: dp={dp_cost}, bf={best_bf}, gap={dp_gap}")

    pi_cost = torch.rand((8, 2), dtype=torch.float64, device=dev) * 0.5
    pi_bins = torch.tensor([[0, 1] for _ in range(8)], dtype=torch.int64, device=dev)
    pi_risk = (0, 2, 4, 6)
    i_raw = (torch.rand((4, 4), dtype=torch.float64, device=dev) - 0.5) * 0.4
    i_sym = 0.5 * (i_raw + i_raw.t())
    i_sym.fill_diagonal_(0.0)
    pi_feas, _, pi_opt = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost, pi_bins, torch.ones((8, 2), dtype=torch.bool, device=dev), 3, pi_risk, i_sym, exact_budget_bin=True
    )
    _require_v80(bool(pi_feas.item()), "Pairwise-interaction DP unexpectedly infeasible")
    best_pi_bf = float("inf")
    for combo in _it.product((0, 1), repeat=8):
        if sum(combo) == 3:
            c_tot = sum(float(pi_cost[i, combo[i]]) for i in range(8))
            for ra in range(4):
                for rb in range(ra + 1, 4):
                    if combo[pi_risk[ra]] == 0 and combo[pi_risk[rb]] == 0:
                        c_tot += float(i_sym[ra, rb])
            if c_tot < best_pi_bf:
                best_pi_bf = c_tot
    if abs(float(pi_opt.item()) - best_pi_bf) > 1e-12:
        raise AssertionError(f"Pairwise-interaction DP mismatch: dp={pi_opt.item()}, bf={best_pi_bf}")

    b05_byt = torch.tensor([[24840, 26376]], dtype=torch.int64, device=dev)
    b05_ret = -b05_byt.to(dtype=torch.float64) * 1e-9 / 4.0
    cert_b05 = gpu_joint_bellman_dp_certified_v80(
        torch.zeros((1, 2), dtype=torch.float64, device=dev),
        b05_ret,
        b05_byt,
        torch.zeros((1, 2), dtype=torch.int64, device=dev),
        torch.ones((1, 2), dtype=torch.bool, device=dev),
        0,
    )
    _require_v80(
        float(cert_b05.certified_gap.item()) > 1e-21,
        f"B05 false zero scalarization cert: {cert_b05.certified_gap.item()}",
    )

    inf_plan = build_matched_byte_split_plan_v80(
        [[float("nan"), float("nan")]], [[0.0, 0.0]], n_retained_groups=0, n_w26_groups=0
    )
    _require_v80(
        (not inf_plan["bellman_feasible"])
        and inf_plan["routing_grid"] is None
        and inf_plan["bellman_certified_gap"] is None,
        "B07 infeasible split plan did not fail closed",
    )
    assert_strict_rfc8259_json_v80(inf_plan)
    i_nan = i_sym.clone()
    i_nan[0, 1] = float("nan")
    pi_feas_nan, _, _ = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost, pi_bins, torch.ones((8, 2), dtype=torch.bool, device=dev), 3, pi_risk, i_nan
    )
    _require_v80(not bool(pi_feas_nan.item()), "B07 pairwise DP accepted NaN interaction matrix")
    neg_bins = pi_bins.clone()
    neg_bins[0, 0] = -1
    pi_feas_neg, _, _ = gpu_pairwise_interaction_bellman_dp_v80(
        pi_cost, neg_bins, torch.ones((8, 2), dtype=torch.bool, device=dev), 3, pi_risk, i_sym
    )
    _require_v80(not bool(pi_feas_neg.item()), "B07 pairwise DP accepted negative resource bins")

    sg_kl = [[0.10, 0.001] if i < 12 else [0.001, 0.001] for i in range(24)]
    sg_ret = [[0.05, 0.0] if i < 12 else [0.0, 0.0] for i in range(24)]
    split_plan = build_matched_byte_split_plan_v80(
        sg_kl, sg_ret, n_retained_groups=12, retained_mode="static_dyadic", seqlen=8192
    )
    _require_v80(split_plan["total_exact_bytes"] == 2_577_984, "Equal-byte split total bytes != 2,577,984")
    _require_v80(split_plan["bellman_selected_bytes"] == 2_577_984, "B06 certified bytes != materialized bytes")
    _require_v80(split_plan["n_retained_groups"] == 12, "Equal-byte split retained groups != 12")
    _require_v80(split_plan["n_mixed_layers"] == 12, "Equal-byte split mixed layers != 12")

    e_loc = torch.tensor([[1.0, 2.0], [1.0, 2.0]], dtype=torch.float64)
    c2_a = torch.tensor([1.0, 1.0], dtype=torch.float64)
    c2_b = torch.tensor([100.0, 1.0], dtype=torch.float64)
    s_a = scale_preserving_suffix_ffn_scores_v80(e_loc, c2_a)
    s_b = scale_preserving_suffix_ffn_scores_v80(e_loc, c2_b)
    if abs(float((s_b[0] / s_a[0]).mean().item()) - 100.0) > 1e-12:
        raise AssertionError("F4 regression: scale-preserving FFN score failed 100x scaling!")

    x_r = torch.randn((32, 12), dtype=torch.float64, device=dev)
    w_r = torch.randn((8, 12), dtype=torch.float64, device=dev)
    e_r = torch.randn((32, 8), dtype=torch.float64, device=dev) * 0.3
    d_r = torch.randn((32, 8), dtype=torch.float64, device=dev) * 0.2
    b_prot = torch.randn((2, 8), dtype=torch.float64, device=dev)
    w_new, _, _, sq_bef, sq_aft = sequential_eta_adaptive_protected_ridge_v80(
        x_r, w_r, e_r, d_r, protected_b=b_prot, protected_nu=1e-12, use_dual=False
    )
    prot_leak = float((b_prot @ (w_new - w_r)).abs().amax().item())
    if float(sq_aft.item()) >= float(sq_bef.item()) or prot_leak > 1e-12:
        raise AssertionError(f"Protected ridge failed: bef={sq_bef.item()}, aft={sq_aft.item()}, leak={prot_leak}")
    b_scaled = b_prot * 1e-3
    b_dup = torch.cat((b_prot[0:1], b_prot[0:1]), dim=0)
    w_sc, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        x_r, w_r, e_r, d_r, protected_b=b_scaled, use_dual=False
    )
    w_dp, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        x_r, w_r, e_r, d_r, protected_b=b_dup, use_dual=False
    )
    _require_v80(float((b_prot @ (w_sc - w_r)).abs().amax().item()) <= 1e-12, "B08 scaled constraint leaked")
    _require_v80(float((b_prot[0:1] @ (w_dp - w_r)).abs().amax().item()) <= 1e-12, "B08 duplicate constraint leaked")
    b_nan = b_prot.clone()
    b_nan[0, 0] = float("nan")
    w_bnan, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        x_r, w_r, e_r, d_r, protected_b=b_nan, use_dual=False
    )
    _require_v80(float((w_bnan - w_r).abs().amax().item()) == 0.0, "B08 NaN protected matrix did not fail closed")
    w_bf_b08 = torch.tensor([[1.0], [4.0]], dtype=torch.bfloat16, device=dev)
    w_bf_out, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        torch.tensor([[1.0]], dtype=torch.bfloat16, device=dev),
        w_bf_b08,
        torch.tensor([[0.005, -0.005]], dtype=torch.bfloat16, device=dev),
        torch.zeros((1, 2), dtype=torch.bfloat16, device=dev),
        eta_grid=(0.0,),
        mu_grid=(1e-5,),
        protected_b=torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16, device=dev),
        use_dual=False,
    )
    b08_bf_leak = float(
        (torch.tensor([[1.0, 1.0]], dtype=torch.float64) @ (w_bf_out.to(torch.float64) - w_bf_b08.to(torch.float64)))
        .abs()
        .amax()
        .item()
    )
    _require_v80(b08_bf_leak <= 1e-6, f"B08 BF16 post-cast protected nullspace leaked: {b08_bf_leak}")
    w_pr, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        x_r[:6], w_r, e_r[:6], d_r[:6], eta_grid=(1.0,), mu_grid=(1e-2,), use_dual=False
    )
    w_du, _, _, _, _ = sequential_eta_adaptive_protected_ridge_v80(
        x_r[:6], w_r, e_r[:6], d_r[:6], eta_grid=(1.0,), mu_grid=(1e-2,), use_dual=True
    )
    if float((w_pr - w_du).abs().amax().item()) > 1e-10:
        raise AssertionError("Primal vs Dual ridge mismatch!")
    _require_v80(
        not coupled_protected_rollback_gate_v80(0.30, 0.25, 0.10, 0.12)[0],
        "Rollback gate failed to reject protected regression",
    )
    _require_v80(
        coupled_protected_rollback_gate_v80(0.30, 0.25, 0.10, 0.09)[0],
        "Rollback gate rejected valid improvement",
    )

    ht_k = torch.randn((24, 16), dtype=torch.float64, device=dev)
    hs_k = ht_k + 0.15 * torch.randn((24, 16), dtype=torch.float64, device=dev)
    wh_k = torch.randn((128, 16), dtype=torch.float64, device=dev)
    kl_str, _ = streamed_terminal_kl_from_hidden_v80(ht_k, hs_k, wh_k, vocab_chunk_size=32)
    pt_ref = F.softmax(ht_k @ wh_k.t(), dim=-1)
    kl_ref = (pt_ref * (F.log_softmax(ht_k @ wh_k.t(), dim=-1) - F.log_softmax(hs_k @ wh_k.t(), dim=-1))).sum(
        dim=-1
    ).mean()
    if abs(float(kl_str.item()) - float(kl_ref.item())) > 1e-12:
        raise AssertionError(f"Streamed KL mismatch: {kl_str.item()} vs {kl_ref.item()}")
    big_bias = torch.full((128,), 1e6, dtype=torch.float64, device=dev)
    kl_shift, _ = streamed_terminal_kl_from_hidden_v80(
        ht_k, hs_k, wh_k, teacher_bias=big_bias, student_bias=big_bias, vocab_chunk_size=32
    )
    if abs(float(kl_shift.item()) - float(kl_ref.item())) > 1e-9:
        raise AssertionError(f"Streamed KL shift-invariance failed: {kl_shift.item()} vs {kl_ref.item()}")
    hs_nan = hs_k.clone()
    hs_nan[0, 0] = float("nan")
    kl_nan_m, kl_nan_t = streamed_terminal_kl_from_hidden_v80(ht_k, hs_nan, wh_k, vocab_chunk_size=32)
    if not bool(torch.isnan(kl_nan_t[0]).item()) or not bool(torch.isnan(kl_nan_m).item()):
        raise AssertionError("Streamed KL silently hid NaN input instead of propagating NaN fail-closed!")
    _, kl_n0, kl_n1, acc_n = streamed_terminal_rmsnorm_newton_cg_v80(
        ht_k,
        hs_k,
        torch.ones((16,), dtype=torch.float64, device=dev),
        wh_k,
        vocab_chunk_size=32,
        newton_steps=2,
        cg_iters=8,
    )
    if float(kl_n1.item()) > float(kl_n0.item()) + 1e-12:
        raise AssertionError(f"Newton-CG regressed KL: {kl_n0.item()} -> {kl_n1.item()}")
    pm_bf = torch.zeros((24,), dtype=torch.bool, device=dev)
    pm_bf[:4] = True
    for bf_trial in range(16):
        hs_bf_t = (ht_k + 0.002 * torch.randn_like(ht_k)).to(dtype=torch.bfloat16)
        g0_bf = torch.ones((16,), dtype=torch.bfloat16, device=dev)
        ht_bf = ht_k.to(dtype=torch.bfloat16)
        wh_bf = wh_k.to(dtype=torch.bfloat16)
        g_bf, _, _, acc_bf = streamed_terminal_rmsnorm_newton_cg_v80(
            ht_bf,
            hs_bf_t,
            g0_bf,
            wh_bf,
            vocab_chunk_size=32,
            newton_steps=2,
            cg_iters=8,
            protected_token_mask=pm_bf,
        )
        sh_f64 = hs_bf_t.to(dtype=torch.float64)
        u_bf = sh_f64 / torch.sqrt((sh_f64 * sh_f64).mean(dim=-1, keepdim=True) + 1e-6)
        kl_chk0, klt_chk0 = streamed_terminal_kl_from_hidden_v80(
            ht_bf.to(dtype=torch.float64), u_bf * g0_bf.to(dtype=torch.float64), wh_bf, vocab_chunk_size=32
        )
        kl_chk1, klt_chk1 = streamed_terminal_kl_from_hidden_v80(
            ht_bf.to(dtype=torch.float64), u_bf * g_bf.to(dtype=torch.float64), wh_bf, vocab_chunk_size=32
        )
        prot0 = float(klt_chk0[pm_bf].mean().item())
        prot1 = float(klt_chk1[pm_bf].mean().item())
        if bool(acc_bf.item()):
            _require_v80(
                float(kl_chk1.item()) < float(kl_chk0.item()),
                f"B09 BF16 trial {bf_trial} regressed overall KL after cast",
            )
            _require_v80(
                prot1 <= prot0 + 1e-15,
                f"B09 BF16 trial {bf_trial} regressed protected KL after cast: {prot0} -> {prot1}",
            )

    shap = compute_control_a_four_arm_shapley_v80(0.0, 0.10414, 0.160, 0.26410)
    _require_v80(shap["identity_residual"] <= 1e-14, f"Shapley residual too large: {shap['identity_residual']}")

    from transformers import Qwen2Config, Qwen2ForCausalLM

    m_t = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
        )
    ).eval()
    ex_t = [
        [GroupRoutingSpecV80(op_mode="exact", window_size=8, sink_tokens=2, page_size=16, rotary_dim=8)]
        for _ in range(2)
    ]
    w_init = patch_hf_model_dense_to_hybrid_v80(m_t, ex_t)
    repatch_failed = False
    try:
        patch_hf_model_dense_to_hybrid_v80(m_t, [ex_t[0], [ex_t[0][0], ex_t[0][0]]])
    except ValueError:
        repatch_failed = True
    _require_v80(repatch_failed, "B10 invalid repatch did not raise ValueError")
    _require_v80(
        m_t.model.layers[0].self_attn is w_init[0] and m_t.model.layers[1].self_attn is w_init[1],
        "B10 repatch rollback lost prior wrappers",
    )
    _require_v80(
        getattr(m_t.model, "_chord_d2h_v80_mask_hook", None) is not None,
        "B10 repatch rollback lost compact-mask hook",
    )
    uc_failed = False
    try:
        m_t.model.layers[0].self_attn(torch.zeros((1, 4, 16)), use_cache=True)
    except ValueError:
        uc_failed = True
    _require_v80(uc_failed, "B11 direct wrapper accepted use_cache=True")
    unpatch_hf_model_dense_to_hybrid_v80(m_t)
    m_sw = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
            use_sliding_window=True,
            sliding_window=8,
            max_window_layers=1,
        )
    ).eval()
    sw_failed = False
    try:
        patch_hf_model_dense_to_hybrid_v80(m_sw, ex_t)
    except ValueError:
        sw_failed = True
    _require_v80(sw_failed, "B11 sliding-window Qwen2 was not rejected upfront")

    dd26_spec_t = [
        [
            GroupRoutingSpecV80(
                op_mode="design_d", window_size=26, sink_tokens=2, write_rank=1, page_size=16, rotary_dim=8
            )
        ]
        for _ in range(2)
    ]
    p32_bad = [
        [make_default_design_d_params_v80(1, 2, window_size=32, sink_tokens=2, write_rank=1, device=dev)]
        for _ in range(2)
    ]
    b06_rejected = False
    try:
        patch_hf_model_dense_to_hybrid_v80(m_t, dd26_spec_t, layer_design_d_params=p32_bad)
    except ValueError:
        b06_rejected = True
    _require_v80(b06_rejected, "B06 mismatched W32 params for W26 spec were not rejected upfront")

    # Test 8b: Iteration-2 DHI01-DHI17 Lean ledger & affine conservation witnesses.
    l2_raw = iter2_exact_streaming_cache_ledger_v80(8192, include_trace_cumulant=False)
    l2_tau = iter2_exact_streaming_cache_ledger_v80(8192, include_trace_cumulant=True)
    _require_v80(l2_raw["bounded_cap512_1group_bytes"] == 191_568, "DHI16 AB(512) byte mismatch")
    _require_v80(
        l2_raw["tracks"]["Iter2_Bounded4_Het_32p8x"]["raw_affine_bytes"] == 3_068_064,
        "DHI16 Bounded4_Het raw byte mismatch",
    )
    _require_v80(
        l2_tau["tracks"]["Iter2_Bounded4_Het_32p8x"]["deployed_total_bytes"] == 3_068_240,
        "DHI16 Bounded4_Het trace-adjusted byte mismatch (+176 B)",
    )
    _require_v80(
        l2_raw["tracks"]["Iter2_Bounded6_MixedCap_33p3x"]["raw_affine_bytes"] == 3_021_616,
        "DHI16 Bounded6_MixedCap byte mismatch",
    )
    _require_v80(
        l2_raw["tracks"]["Iter2_Bounded4_D18Beat_39p1x"]["raw_affine_bytes"] == 2_576_544,
        "DHI16 Bounded4_D18Beat byte mismatch",
    )
    _require_v80(
        l2_raw["tracks"]["Iter2_Bounded6_FullCap_30p0x"]["raw_affine_bytes"] == 3_354_672,
        "DHI16 Bounded6_FullCap byte mismatch",
    )
    _require_v80(
        l2_raw["tracks"]["Iter2_Split12_v2_Het_18p1x"]["raw_affine_bytes"] == 5_574_368,
        "DHI16 Split12_v2_Het byte mismatch",
    )
    aff_chk = verify_affine_window_conservation_v80(
        [64] * 44,
        [256] * 4 + [128] * 4 + [64] * 10 + [32] * 14 + [16] * 12,
        include_trace_cumulant=True,
    )
    _require_v80(aff_chk["conserved_equal_bytes"], "DHI01 affine window conservation failed")
    _require_v80(len(build_iter2_preregistered_tracks_v80(n_layers=28, n_kv_heads=2)) == 5, "1.5B track scaling failed")

    purity = _run_hardened_fake_cuda_purity_audit_v80()

    res = {
        "schema_version": "chord_v80_dense_to_hybrid_selftest_v1",
        "synthetic_verification_only": True,
        "all_passed": True,
        "wall_s": round(time.perf_counter() - t0, 3),
        "test1_ledgers_exact": True,
        "test2_wy_fusion_max_err": max_wy_err,
        "test2_rank_padding_err": pad_err,
        "test2_bounded_causality_err": bnd_causality_err,
        "test3_anatomy_future_nan_isolated": True,
        "test4_bellman_dp_gap": dp_gap,
        "test4_pairwise_dp_exact": True,
        "test5_equal_byte_split_bytes": split_plan["total_exact_bytes"],
        "test5_equal_byte_mixed_layers": split_plan["n_mixed_layers"],
        "test6_protected_ridge_leak": prot_leak,
        "test6_newton_cg_accepted": bool(acc_n.item()),
        "test7_shapley_identity_residual": shap["identity_residual"],
        "test8b_iter2_dhi16_ledgers_exact": True,
        "test8_fake_cuda_purity": purity,
    }
    assert_strict_rfc8259_json_v80(res)
    return res


def run_synthetic_smoke_v80() -> dict[str, Any]:
    """Miniature synthetic offline Qwen2 3-probe + equal-byte split smoke test (explicitly labeled synthetic)."""
    t0 = time.perf_counter()
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    qcfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(qcfg).eval()
    val_ids = torch.randint(0, 256, (1, 48))
    cfg = DenseToHybridRecipeConfigV80(
        anatomy_windows=(8, 16),
        sink_tokens=2,
        page_size=16,
        adaptive_window=16,
        query_tile=16,
        key_tile=16,
        vocab_chunk_size=64,
        top_risk_sites=4,
    )
    diag = run_three_probe_diagnostic_suite_v80(model, val_ids, cfg)
    split = build_matched_byte_split_plan_v80(
        diag["probe2_single_group_kl"],
        diag["probe2_single_group_protected_kl"],
        single_group_kl_w26=diag["probe2_single_group_kl_w26"],
        single_group_ret_w26=diag["probe2_single_group_protected_kl_w26"],
        n_retained_groups=2,
        retained_mode="static_dyadic",
        seqlen=8192,
        converted_window=32,
        n_w26_groups=2,
        head_dim=diag["head_dim"],
        cfg=cfg,
    )
    h_ref = _extract_model_final_hidden_v80(model, val_ids)
    exact_grid = [
        [
            GroupRoutingSpecV80(op_mode="exact", window_size=16, sink_tokens=2, page_size=16, rotary_dim=8)
            for _ in range(2)
        ]
        for _ in range(4)
    ]
    patch_hf_model_dense_to_hybrid_v80(model, exact_grid, query_tile=16)
    try:
        h_ex = _extract_model_final_hidden_v80(model, val_ids)
        exact_err = float((h_ref - h_ex).abs().amax().item())
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)
    if exact_err > 1e-5:
        raise AssertionError(f"Smoke exact-grid parity failed: err={exact_err}")
    if split["n_retained_groups"] != 2:
        raise AssertionError(f"Smoke equal-byte split failed exact count: {split['n_retained_groups']} != 2")
    cf_arms = run_frozen_mixer_counterfactuals_v80(
        model,
        val_ids,
        split["retained_mask"],
        cfg,
        base_routing_grid=split["routing_grid"],
        h_teacher=h_ref,
        converted_window=32,
        head_dim=diag["head_dim"],
        target_cache_seqlen=8192,
    )
    if cf_arms["static_dyadic"]["total_exact_bytes"] != split["total_exact_bytes"]:
        raise AssertionError(
            f"B06 byte mismatch: static counterfactual {cf_arms['static_dyadic']['total_exact_bytes']} "
            f"!= split {split['total_exact_bytes']}"
        )

    class _MiniByteTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [(b % 250) + 1 for b in text.encode("utf-8")]

    m_pipe = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
    ).eval()
    pipe_rep = _run_hf_dense_to_hybrid_pipeline_v80(
        m_pipe,
        _MiniByteTok(),
        model_name="synthetic/mini-qwen2",
        dev=torch.device("cpu"),
        run_dtype=torch.float32,
        gpu_name="cpu-synthetic-smoke",
        cc_str="0.0",
        deployment_regime="static_frontier",
        n_retained_groups=2,
        seqlen_diag=64,
        target_cache_seqlen=8192,
        seed=42,
        synthetic_verification_only=True,
    )
    _require_v80(pipe_rep["equal_byte_split"]["bellman_feasible"], "Smoke full pipeline plan infeasible")
    _require_v80(
        pipe_rep["equal_byte_split"]["total_exact_bytes"]
        == pipe_rep["frozen_mixer_counterfactuals"]["static_dyadic"]["total_exact_bytes"],
        "Smoke full pipeline B06 byte parity mismatch",
    )

    res = {
        "schema_version": "chord_v80_dense_to_hybrid_smoke_v1",
        "synthetic_verification_only": True,
        "all_passed": True,
        "wall_s": round(time.perf_counter() - t0, 3),
        "exact_grid_max_hidden_err": exact_err,
        "full_live_pipeline_report_verified": True,
        "full_live_pipeline_protected_em": pipe_rep["protected_retrieval_eval"],
        "full_live_pipeline_pairwise_dp": pipe_rep["pairwise_interaction_dp"],
        "full_live_pipeline_newton_cg": pipe_rep["post_conversion_rmsnorm_newton_cg"],
        "frozen_mixer_counterfactuals": cf_arms,
        "probe_summary": {
            "n_layers_probed": diag["n_layers_probed"],
            "n_kv_heads": diag["n_kv_heads"],
            "single_layer_kl": diag["probe2_single_layer_kl"],
            "top_risk_sites": diag["probe3_top_risk_sites"],
        },
        "equal_byte_split": {
            "n_retained_groups": split["n_retained_groups"],
            "n_mixed_layers": split["n_mixed_layers"],
            "total_exact_bytes": split["total_exact_bytes"],
            "bellman_feasible": split["bellman_feasible"],
            "bellman_certified_gap": split["bellman_certified_gap"],
        },
        "qwen25_0p5b_parameter_ledger": qwen25_0p5b_parameter_ledger_v80(),
        "qwen25_0p5b_cache_8k": exact_streaming_cache_ledger_v80(8192),
        "qwen25_14b_ooc_plan": plan_out_of_core_14b_residency_v80(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }
    assert_strict_rfc8259_json_v80(res)
    return res
