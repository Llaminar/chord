# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Mathematical identity self-test & extended 4-dtype FakeCUDA purity audit for ``swiglu_subcircuit``."""

from __future__ import annotations

import importlib
import itertools
from typing import Any

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.numerics.purity_spy import FOUR_DTYPES_V80, HardenedFakeCudaSpyV80
from chord_v80.swiglu_subcircuit.corpus_and_controls import (
    build_random_matched_span_v80,
    compute_problem_normalized_weights_v80,
)
from chord_v80.swiglu_subcircuit.moe_oracle_and_partition import (
    build_balanced_expert_partition_v80,
    compute_gauge_invariant_neuron_features_v80,
    evaluate_phase_a_sparsity_ceiling_v80,
    solve_gram_omission_bounds_v80,
)
from chord_v80.swiglu_subcircuit.priority_primitives import (
    QWEN25_7B_BF16_CHECKPOINT_BYTES,
    QWEN25_7B_D_FF,
    QWEN25_7B_D_MODEL,
    QWEN25_7B_LAYER27_DENSE_BYTES,
    QWEN25_7B_LAYER27_MATCHED_BYTES,
    QWEN25_7B_N_LAYERS,
    QWEN25_7B_SWIGLU_BYTES,
    QWEN25_7B_WHOLE_MODEL_BUDGETS,
    PackedLowRankDownSwiGLUV80,
    PackedWidthSwiGLUV80,
    compute_exact_whole_model_width_plan_v80,
    compute_matched_width_and_down_rank_v80,
    fit_dual_ridge_down_compensation_v80,
    primitive_output_gram_fisher_svd_v80,
    primitive_protected_span_low_rank_v80,
)
from chord_v80.swiglu_subcircuit.residual_moe import (
    QWEN25_7B_MOE_6400_MLP_BYTES,
    QWEN25_7B_MOE_AUX_BYTES,
    AdditiveResidualMoELayerV80,
    build_background_features_v80,
    compute_mask_consistent_router_targets_v80,
    compute_moe_bandwidth_ledger_v80,
    fit_mask_conditioned_background_rrr_v80,
    fit_mixed_signed_ridge_router_v80,
    solve_moe_layer_budget_dp_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import (
    compute_passive_spectral_observables_v80,
    compute_signed_bridge_interaction_v80,
    estimate_terminal_fisher_zero_backprop_v80,
    exact_terminal_fisher_matrix_v80,
)

__all__ = [
    "SWIGLU_SUBCIRCUIT_SCHEMA_V80",
    "run_fakecuda_4dtype_swiglu_audit_v80",
    "run_self_test_v80",
]

SWIGLU_SUBCIRCUIT_SCHEMA_V80 = "chord.v8_0.swiglu_subcircuit_observatory.v1"


class _StrictLiftFreshFakeSpyV80(HardenedFakeCudaSpyV80):
    """Extends HardenedFakeCudaSpyV80 with explicit ``lift_fresh`` trap for Colab torch 2.14.1+cu130."""

    FORBIDDEN_OP_SUBSTRS: tuple[str, ...] = (
        *HardenedFakeCudaSpyV80.FORBIDDEN_OP_SUBSTRS,
        "lift_fresh",
    )


@torch.no_grad()
def run_fakecuda_4dtype_swiglu_audit_v80() -> dict[str, Any]:
    """Run hardened 4-dtype (bf16/fp16/fp32/fp64) FakeCUDA purity audit covering ALL device primitives."""
    controls: dict[str, bool] = {}
    linalg_mod = importlib.import_module("torch.linalg")
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        a_c = torch.empty((4, 4), device=dev, dtype=torch.float32)
        for c_name, spy_kw, c_fn in (
            ("nonzero", {}, lambda: torch.nonzero(a_c > 0)),
            ("linalg_eigh", {}, lambda: linalg_mod.eigh(a_c)),
            ("forbidden_dff_sq", {"forbidden_sq_dims": (24,)}, lambda: torch.empty((24, 24), device=dev) + 1.0),
            ("mv_elem_cap", {"mv_elem_cap": 512}, lambda: torch.empty((8, 64), device=dev) + 1.0),
            ("cpu_device", {}, lambda: torch.empty((4, 4), device=torch.device("cpu")) + 1.0),
            ("lift_fresh", {}, lambda: torch.ops.aten.lift_fresh.default(a_c)),
        ):
            with _StrictLiftFreshFakeSpyV80(expected_device="cuda:0", **spy_kw) as sp_c:
                try:
                    c_fn()
                except Exception:
                    pass
            controls[c_name] = len(sp_c.violations) >= 1

    op_counts: dict[str, int] = {}
    violations: dict[str, list[str]] = {}
    d_m, d_ff, v_sz, m_tok, n_exp = 8, 24, 128, 16, 4
    for dt_name, dt in FOUR_DTYPES_V80:
        with FakeTensorMode():
            dev = torch.device("cuda:0")
            ht = torch.zeros((m_tok, d_m), device=dev, dtype=dt)
            ha = torch.zeros((m_tok, d_m), device=dev, dtype=dt)
            hc = torch.zeros((m_tok, d_m), device=dev, dtype=dt)
            w_lm = torch.zeros((v_sz, d_m), device=dev, dtype=dt)
            rms_w = torch.ones((d_m,), device=dev, dtype=dt)
            wd = torch.zeros((d_m, d_ff), device=dev, dtype=dt)
            wg = torch.zeros((d_ff, d_m), device=dev, dtype=dt)
            wu = torch.zeros((d_ff, d_m), device=dev, dtype=dt)
            m_out = torch.eye(d_m, device=dev, dtype=torch.float64)
            b_met = torch.eye(d_m, device=dev, dtype=torch.float64)
            y_prot = torch.zeros((d_m, 2), device=dev, dtype=torch.float64)
            a_dr = torch.zeros((m_tok, 12), device=dev, dtype=dt)
            g_loc = torch.eye(n_exp, device=dev, dtype=torch.float64).unsqueeze(0).expand(m_tok, n_exp, n_exp).clone()
            r_exp = torch.zeros((m_tok, n_exp, d_m), device=dev, dtype=torch.float64)
            p_bg = torch.zeros((2, d_m), device=dev, dtype=dt)
            pids = torch.arange(m_tok, device=dev, dtype=torch.int64) // 4
            sc_m = torch.ones((m_tok,), device=dev, dtype=torch.bool)
            dp_l = torch.zeros((2, 3), device=dev, dtype=torch.float64)
            dp_b = (torch.arange(1, 4, device=dev, dtype=torch.int64) * 4).unsqueeze(0).expand(2, 3).clone()
            with _StrictLiftFreshFakeSpyV80(
                expected_device="cuda:0", mv_elem_cap=m_tok * v_sz, forbidden_sq_dims=(d_ff,)
            ) as spy:
                w_p = compute_problem_normalized_weights_v80(pids, sc_m)
                _ = compute_signed_bridge_interaction_v80(
                    ht, ha, hc, w_lm, chunk_v=32, token_weights=w_p, problem_ids=pids
                )
                _ = estimate_terminal_fisher_zero_backprop_v80(ht, rms_w, w_lm, chunk_v=32, n_draws=2)
                _ = compute_passive_spectral_observables_v80({"reasoning": m_out, "world": m_out}, top_r=4)
                _ = primitive_output_gram_fisher_svd_v80(wd, m_out, b_met, rank=4)
                _ = primitive_protected_span_low_rank_v80(wd, m_out, b_met, y_prot, rank=4)
                _ = build_random_matched_span_v80(y_prot)
                _ = fit_dual_ridge_down_compensation_v80(a_dr, ht, ridge_mu=1.0e-2)
                _ = evaluate_phase_a_sparsity_ceiling_v80(wg, wu, wd, ht, x_cal=ha, rhos=(0.25, 0.5))
                part = build_balanced_expert_partition_v80(
                    wg, wu, wd, w_shared=8, n_experts=n_exp, strategy="gate_cosine"
                )
                b_res = solve_gram_omission_bounds_v80(
                    g_loc, k_active=2, n_pgd_steps=2, n_exchange_steps=1, residuals=r_exp, validate_psd=True
                )
                phi = build_background_features_v80(ht, p_bg)
                rrr = fit_mask_conditioned_background_rrr_v80(ht, b_res["omission_mask"], phi, rank=2)
                t_rt = compute_mask_consistent_router_targets_v80(r_exp, b_res["omission_mask"])
                rt, _ = fit_mixed_signed_ridge_router_v80(ht, t_rt, mode="mixed_signed", proj_dim=4, n_cross_pairs=4)
                sh_i, eg_i = part["shared_indices"], part["expert_groups"]
                ed_blk = wd.index_select(1, eg_i.reshape(-1)).transpose(0, 1).reshape(n_exp, 4, d_m).transpose(1, 2)
                moe = AdditiveResidualMoELayerV80(
                    shared_gate=wg.index_select(0, sh_i),
                    shared_up=wu.index_select(0, sh_i),
                    shared_down=wd.index_select(1, sh_i),
                    exp_gate=wg.index_select(0, eg_i.reshape(-1)).reshape(n_exp, 4, d_m),
                    exp_up=wu.index_select(0, eg_i.reshape(-1)).reshape(n_exp, 4, d_m),
                    exp_down=ed_blk,
                    k_active=2,
                    u_bg=rrr["u_bg"],
                    c_experts=rrr["c_experts"],
                    proj_bg=p_bg,
                    router=rt,
                )
                _ = moe(ht)
                _ = solve_moe_layer_budget_dp_v80(dp_l, dp_b, byte_budget=16, bin_bytes=4)
            op_counts[dt_name] = spy.op_count
            violations[dt_name] = list(spy.violations)

    passed = (
        all(controls.values())
        and all(len(v) == 0 for v in violations.values())
        and all(c > 0 for c in op_counts.values())
    )
    return {
        "passed": passed,
        "positive_controls": controls,
        "op_counts": op_counts,
        "violations": violations,
    }


@torch.no_grad()
def run_self_test_v80() -> dict[str, Any]:
    """Run all 10 mathematical identity checks + extended 4-dtype FakeCUDA purity audit."""
    g = torch.Generator(device="cpu").manual_seed(20260852)

    # 1. Exact Signed A7 Bridge Interaction Identity (positive & negative cross terms!)
    ht = torch.randn((16, 12), generator=g, dtype=torch.float64)
    ha = ht + 0.35 * torch.randn((16, 12), generator=g, dtype=torch.float64)
    hc = ha + 0.25 * torch.randn((16, 12), generator=g, dtype=torch.float64)
    w_lm = torch.randn((48, 12), generator=g, dtype=torch.float64)
    sb = compute_signed_bridge_interaction_v80(ht, ha, hc, w_lm, chunk_v=11)
    signed_id_res = float(sb["identity_max_residual"].item())
    hc_heal = 0.5 * (ha + ht)
    sb_heal = compute_signed_bridge_interaction_v80(ht, ha, hc_heal, w_lm, chunk_v=11)
    signed_cross_heal = float(sb_heal["bridge_signed_cross"].item())
    signed_a7_identity_ok = (signed_id_res <= 1.0e-13) and (signed_cross_heal < 0.0)

    # 2. Protected-Span Exact Preservation, Rank-Deficient [y, 2y, 3y], Zero-M & Infeasibility Guard
    w_d = torch.randn((12, 32), generator=g, dtype=torch.float64)
    x_cal = torch.randn((40, 32), generator=g, dtype=torch.float64)
    y_cal = x_cal @ w_d.transpose(0, 1)
    m_out = (y_cal.transpose(0, 1) @ y_cal) / 40.0
    b_fac = torch.randn((12, 12), generator=g, dtype=torch.float64)
    b_met = b_fac @ b_fac.transpose(0, 1) + 0.5 * torch.eye(12, dtype=torch.float64)
    x_p = torch.randn((32, 3), generator=g, dtype=torch.float64)
    y_p = w_d @ x_p
    ps = primitive_protected_span_low_rank_v80(w_d, m_out, b_met, y_p, rank=6)
    prot_err = float((ps["u_fac"] @ ps["v_fac"] @ x_p - y_p).square().sum().sqrt().item())
    # Rank-deficient [y, 2y, 3y] -> exact protected_rank == 1, feasible at rank == 1!
    y1 = y_p[:, :1]
    y_rd = torch.cat((y1, 2.0 * y1, 3.0 * y1), dim=1)
    ps_rd = primitive_protected_span_low_rank_v80(w_d, m_out, b_met, y_rd, rank=1)
    infeas_caught = False
    try:
        primitive_protected_span_low_rank_v80(w_d, m_out, b_met, y_p, rank=2)
    except ValueError:
        infeas_caught = True
    protected_span_ok = (
        (prot_err <= 1.0e-11)
        and (ps["protected_rank"] == 3)
        and (ps_rd["protected_rank"] == 1)
        and bool(ps["solver_ok"].item())
        and infeas_caught
    )

    # 3. Zero-Backprop Layer-27 Unbiased Fisher Estimator vs Exact Tiled Fisher
    u_f = torch.randn((8, 10), generator=g, dtype=torch.float64)
    rw_f = torch.ones((10,), dtype=torch.float64) + 0.1 * torch.randn((10,), generator=g, dtype=torch.float64)
    wlm_f = torch.randn((24, 10), generator=g, dtype=torch.float64) * 0.5
    f_exact = exact_terminal_fisher_matrix_v80(u_f, rw_f, wlm_f, chunk_v=7)
    f_mc = estimate_terminal_fisher_zero_backprop_v80(u_f, rw_f, wlm_f, chunk_v=7, n_draws=256, seed=777)[
        "fisher_matrix"
    ]
    fisher_rel_err = float(
        ((f_mc - f_exact).square().sum().sqrt() / f_exact.square().sum().sqrt().clamp_min(1e-12)).item()
    )
    zero_backprop_fisher_ok = fisher_rel_err < 0.15

    # 4. Monomial Gauge Invariance under BOTH +c_j AND -c_j (u_j -> c_j u_j, d_j -> d_j / c_j)
    wg_g = torch.randn((24, 8), generator=g, dtype=torch.float64)
    wu_g = torch.randn((24, 8), generator=g, dtype=torch.float64)
    wd_g = torch.randn((8, 24), generator=g, dtype=torch.float64)
    signs_g = torch.where((torch.arange(24) % 2) == 0, 1.0, -1.0).to(torch.float64)
    c_scale = signs_g * torch.exp(torch.randn((24,), generator=g, dtype=torch.float64))
    f_orig = compute_gauge_invariant_neuron_features_v80(wg_g, wu_g, wd_g)
    f_resc = compute_gauge_invariant_neuron_features_v80(wg_g, wu_g * c_scale.unsqueeze(1), wd_g / c_scale.unsqueeze(0))
    gauge_err = max(
        float((f_orig[k] - f_resc[k]).abs().amax().item()) for k in ("gate_dir", "ud_prod_norm", "signed_dir")
    )
    monomial_gauge_invariance_ok = gauge_err <= 1.0e-13

    # 5. Additive Residual MoE All-On Identity, Exact Residual Identity & Sparse Execution (< N experts!)
    x_m = torch.randn((12, 8), generator=g, dtype=torch.float64)
    y_dense_m = (F.silu(x_m @ wg_g.transpose(0, 1)) * (x_m @ wu_g.transpose(0, 1))) @ wd_g.transpose(0, 1)
    part_m = build_balanced_expert_partition_v80(wg_g, wu_g, wd_g, w_shared=4, n_experts=5, strategy="gate_cosine")
    u_bg_t = torch.randn((8, 2), generator=g, dtype=torch.float64) * 0.2
    c_exp_t = torch.randn((5, 2, 3), generator=g, dtype=torch.float64) * 0.2
    p_bg_t = torch.randn((2, 8), generator=g, dtype=torch.float64) * 0.2
    gp_lin = torch.nn.Linear(8, 24, bias=False, dtype=torch.float64)
    up_lin = torch.nn.Linear(8, 24, bias=False, dtype=torch.float64)
    dp_lin = torch.nn.Linear(24, 8, bias=False, dtype=torch.float64)
    gp_lin.weight.copy_(wg_g)
    up_lin.weight.copy_(wu_g)
    dp_lin.weight.copy_(wd_g)
    moe_all = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp_lin,
        up_lin,
        dp_lin,
        part_m["shared_indices"],
        part_m["expert_groups"],
        k_active=5,
        u_bg=u_bg_t,
        c_experts=c_exp_t,
        proj_bg=p_bg_t,
    )
    all_on_out = moe_all(x_m, active_mask=torch.ones((12, 5), dtype=torch.bool))
    all_on_err = float((all_on_out - y_dense_m).abs().amax().item())
    moe_t = AdditiveResidualMoELayerV80.from_dense_mlp(
        gp_lin,
        up_lin,
        dp_lin,
        part_m["shared_indices"],
        part_m["expert_groups"],
        k_active=2,
        u_bg=u_bg_t,
        c_experts=c_exp_t,
        proj_bg=p_bg_t,
    )
    am_sub = torch.zeros((12, 5), dtype=torch.bool)
    am_sub[:, :2].fill_(True)
    sub_out = moe_t(x_m, active_mask=am_sub)
    sparse_exec_ok = moe_t.last_forward_experts_per_token == 2
    over_budget_rejected = False
    try:
        moe_t(x_m, active_mask=torch.ones((12, 5), dtype=torch.bool))
    except ValueError:
        over_budget_rejected = True
    _, f_e_all, b_e_all = moe_t.compute_all_expert_outputs_and_backgrounds(x_m)
    rhs_res = ((f_e_all - b_e_all) * (~am_sub).to(torch.float64).unsqueeze(-1)).sum(dim=1)
    res_id_err = float(((y_dense_m - sub_out) - rhs_res).abs().amax().item())
    additive_moe_ok = (all_on_err <= 1.0e-13) and (res_id_err <= 1.0e-13) and sparse_exec_ok and over_budget_rejected

    # 6. Gram Omission Dual Lower Bound + 1-Swap Monotonicity + Cancellation [10,-10,1] + Mask-Consistent Targets
    r_bf = torch.randn((8, 6, 10), generator=g, dtype=torch.float64)
    g_bf = torch.einsum("mnd,mpd->mnp", r_bf, r_bf)
    gb = solve_gram_omission_bounds_v80(g_bf, k_active=3, n_pgd_steps=32, n_exchange_steps=4, residuals=r_bf)
    exact_mins = torch.full((8,), float("inf"), dtype=torch.float64)
    for comb in itertools.combinations(range(6), 3):
        mv = torch.zeros((6,), dtype=torch.float64)
        for ci in comb:
            mv[ci : ci + 1].fill_(1.0)
        q_c = torch.einsum("i,mij,j->m", mv, g_bf, mv)
        exact_mins = torch.minimum(exact_mins, q_c)
    dual_viol = float((gb["q_lower"] - exact_mins).clamp_min(0.0).amax().item())
    upper_viol = float((exact_mins - gb["q_upper"]).clamp_min(0.0).amax().item())
    # Cancellation witness R=[10,-10,1], k_active=1 -> exact 0.0; diag(1,2), k=1 -> exact 1.0
    r_can = torch.tensor([[[10.0], [-10.0], [1.0]]], dtype=torch.float64)
    g_can = torch.einsum("mnd,mpd->mnp", r_can, r_can)
    q_can = float(solve_gram_omission_bounds_v80(g_can, k_active=1, residuals=r_can)["q_upper"].item())
    g_d12 = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]], dtype=torch.float64)
    q_d12 = float(solve_gram_omission_bounds_v80(g_d12, k_active=1, n_exchange_steps=4)["q_upper"].item())
    # Mask-consistent router target check: R=[10, 1], active=0, omit=1 -> [+120, +1]
    r_mc = torch.tensor([[[10.0], [1.0]]], dtype=torch.float64)
    om_mc = torch.tensor([[False, True]], dtype=torch.bool)
    tgt_mc = compute_mask_consistent_router_targets_v80(r_mc, om_mc)
    mc_ok = (abs(float(tgt_mc[0, 0].item()) - 120.0) <= 1e-12) and (abs(float(tgt_mc[0, 1].item()) - 1.0) <= 1e-12)
    gram_dual_ok = (
        (dual_viol <= 1.0e-10)
        and (upper_viol <= 1.0e-10)
        and (q_can <= 1.0e-12)
        and (abs(q_d12 - 1.0) <= 1.0e-12)
        and mc_ok
    )

    # 7. Whitened-SVD Reduced-Rank Regression Monotone Improvement & Exact Analytical Gain
    phi_r = build_background_features_v80(x_m, p_bg_t)
    om_r = ~am_sub
    y_om_r = (f_e_all * om_r.to(torch.float64).unsqueeze(-1)).sum(dim=1)
    gains: list[float] = []
    gain_diffs: list[float] = []
    rrr_solvers_ok = True
    for rk in (0, 2, 4, 8):
        rr = fit_mask_conditioned_background_rrr_v80(y_om_r, om_r, phi_r, rank=rk, ridge_lambda=1.0e-2)
        ag, mg = float(rr["analytical_obj_gain"].item()), float(rr["measured_obj_gain"].item())
        gains.append(ag)
        gain_diffs.append(abs(ag - mg))
        rrr_solvers_ok = rrr_solvers_ok and bool(rr["solver_ok"].item())
    rrr_ok = (
        rrr_solvers_ok
        and (max(gain_diffs) <= 1.0e-10)
        and all(gains[i] <= gains[i + 1] + 1.0e-12 for i in range(len(gains) - 1))
    )

    # 8. Exact Qwen2.5-7B Integer Byte Ledgers, Exact Width Plans (5/15/30/45%) & S_BW > 1 <=> A < (1 - rho) M
    l27_m = compute_matched_width_and_down_rank_v80(3584, 18944, 17792, bytes_per_elem=2)
    bw_good = compute_moe_bandwidth_ledger_v80()
    bw_bad = compute_moe_bandwidth_ledger_v80(aux_bytes=QWEN25_7B_SWIGLU_BYTES)
    plan_ok = True
    for key, cut_f in (("5pct", 0.05), ("15pct", 0.15), ("30pct", 0.30), ("45pct", 0.45)):
        pl = compute_exact_whole_model_width_plan_v80(
            QWEN25_7B_N_LAYERS, QWEN25_7B_D_MODEL, QWEN25_7B_D_FF, QWEN25_7B_BF16_CHECKPOINT_BYTES, cut_f
        )
        exp = QWEN25_7B_WHOLE_MODEL_BUDGETS[key]
        plan_ok = plan_ok and (
            pl["width_sum"] == exp["width_sum_28"]
            and pl["rank_sum_per_family"] == exp["rank_sum_per_family_28"]
            and pl["exact_total_bytes"] == exp["exact_bf16_bytes"]
        )
    ledgers_ok = (
        plan_ok
        and QWEN25_7B_BF16_CHECKPOINT_BYTES == 15_231_233_024
        and QWEN25_7B_SWIGLU_BYTES == 11_406_409_728
        and QWEN25_7B_LAYER27_DENSE_BYTES == 407_371_776
        and QWEN25_7B_LAYER27_MATCHED_BYTES == 382_599_168
        and l27_m["width_bytes"] == 382_599_168
        and l27_m["rank_down"] == 2464
        and l27_m["rank_bytes"] == 382_599_168
        and l27_m["rank_feasible"]
        and l27_m["exact_byte_match"]
        and QWEN25_7B_MOE_6400_MLP_BYTES == 3_853_516_800
        and QWEN25_7B_MOE_AUX_BYTES == 17_034_752
        and bw_good["strict_speedup"]
        and bw_good["theorem_criterion_matches"]
        and (not bw_bad["strict_speedup"])
        and bw_bad["theorem_criterion_matches"]
    )

    # 9. Physically Packed BF16 Bytes Verification (charging kept_indices in serialized_payload_bytes!)
    pw = PackedWidthSwiGLUV80(
        wg_g[:16].to(torch.bfloat16), wu_g[:16].to(torch.bfloat16), wd_g[:, :16].to(torch.bfloat16), torch.arange(16)
    )
    plr = PackedLowRankDownSwiGLUV80(
        wg_g.to(torch.bfloat16),
        wu_g.to(torch.bfloat16),
        torch.zeros((8, 2), dtype=torch.bfloat16),
        torch.zeros((2, 24), dtype=torch.bfloat16),
    )
    dense_b = 3 * 8 * 24 * 2
    packed_bytes_ok = (
        pw.matrix_payload_bytes() == 3 * 8 * 16 * 2
        and pw.serialized_payload_bytes() == 3 * 8 * 16 * 2 + 16 * 8
        and pw.serialized_payload_bytes() < dense_b
        and plr.serialized_payload_bytes() == (2 * 8 * 24 + (8 + 24) * 2) * 2
        and plr.serialized_payload_bytes() < dense_b
    )

    # 10. Extended 4-Dtype FakeCUDA Purity Audit
    fc_audit = run_fakecuda_4dtype_swiglu_audit_v80()
    checks = {
        "signed_a7_identity_ok": signed_a7_identity_ok,
        "protected_span_ok": protected_span_ok,
        "zero_backprop_fisher_ok": zero_backprop_fisher_ok,
        "monomial_gauge_invariance_ok": monomial_gauge_invariance_ok,
        "additive_moe_all_on_and_residual_ok": additive_moe_ok,
        "gram_dual_lower_bound_ok": gram_dual_ok,
        "rrr_monotone_and_gain_ok": rrr_ok,
        "qwen25_7b_byte_ledgers_and_sbw_ok": ledgers_ok,
        "packed_bf16_bytes_ok": packed_bytes_ok,
        "fakecuda_4dtype_ok": bool(fc_audit["passed"]),
    }
    return {
        "schema_version": SWIGLU_SUBCIRCUIT_SCHEMA_V80,
        "synthetic_verification_only": True,
        "self_test_passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "signed_a7_identity_max_residual": signed_id_res,
            "signed_a7_healing_cross": signed_cross_heal,
            "protected_span_err": prot_err,
            "zero_backprop_fisher_rel_err": fisher_rel_err,
            "monomial_gauge_max_err": gauge_err,
            "moe_all_on_max_err": all_on_err,
            "moe_residual_id_max_err": res_id_err,
            "gram_dual_max_viol": dual_viol,
            "gram_upper_max_viol": upper_viol,
            "rrr_max_gain_diff": max(gain_diffs),
            "qwen25_7b_s_bw": bw_good["bandwidth_speedup_s_bw"],
        },
        "fakecuda_audit": fc_audit,
    }
