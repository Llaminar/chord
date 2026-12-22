# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean #49 Theorem-Parity Self-Test & Extended 4-Dtype FakeCUDA Dispatch Audit."""

from __future__ import annotations

import importlib
import math
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.adaptive_compute.basis_probes import (
    FP16_MAX_V80,
    basis_box_width_probe_tensors_v80,
    fwht_last_dim_v80,
    power_iteration_pca_basis_v80,
    value_hadamard_probe_tensors_v80,
)
from chord_v80.adaptive_compute.global_allocator import (
    _lower_convex_envelope_slopes,
    calibrate_dual_threshold_v80,
    select_dual_threshold_frontier_v80,
    select_per_head_budget_frontier_v80,
    solve_head_layer_allocation_v80,
)
from chord_v80.adaptive_compute.peel_and_priority import (
    build_peeled_cover_v80,
    build_peeled_dyadic_tree_v80,
    compute_peeled_enclosures_v80,
    eval_peeled_bridge_attention_v80,
    select_priority_frontier_v80,
)
from chord_v80.adaptive_compute.rate_distortion import (
    compute_gpu_correlations_v80,
    compute_head_geometry_drivers_v80,
    fit_rate_distortion_laws_v80,
    sweep_layer_rate_distortion_v80,
)
from chord_v80.adaptive_compute.strategy_eval import (
    ALLOC_STRATEGIES_V80,
    _eval_chunked_layer_strategy_v80,
)

__all__ = [
    "ADAPTIVE_COMPUTE_SCHEMA_V80",
    "run_fakecuda_4dtype_adaptive_audit_v80",
    "run_self_test_v80",
]

ADAPTIVE_COMPUTE_SCHEMA_V80: str = "chord.v8_0.adaptive_compute_observatory.v1"


def run_fakecuda_4dtype_adaptive_audit_v80() -> dict[str, Any]:
    """Strict 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA audit covering ALL 5 strategies & short-T sweep (`F13`)."""
    forbidden = ("linalg", "aten.nonzero", "aten.bincount", "aten.lift_fresh", "aten._local_scalar_dense")

    class _Guard(TorchDispatchMode):
        def __init__(self, check_t: int | None = None) -> None:
            self.check_t = check_t
            self.op_count = 0
            self.violations: list[str] = []

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            name = str(func)
            self.op_count += 1
            for bad in forbidden:
                if bad in name:
                    self.violations.append(f"forbidden_op:{name}")
            if "aten._to_copy" in name and kwargs.get("device") is not None and str(kwargs["device"]) == "cpu":
                self.violations.append(f"cpu_transfer:{name}")
            out = func(*args, **(kwargs or {}))
            if self.check_t is not None:
                outs = out if isinstance(out, (tuple, list)) else (out,)
                for o in outs:
                    if (
                        isinstance(o, torch.Tensor)
                        and o.ndim == 4
                        and int(o.shape[-2]) == self.check_t
                        and int(o.shape[-1]) == self.check_t
                    ):
                        self.violations.append(f"quad_shape:{name}:{tuple(o.shape)}")
            return out

    controls_ok: dict[str, bool] = {}
    linalg_mod = importlib.import_module("torch.linalg")
    with FakeTensorMode():
        a_f = torch.empty((4, 4), device="cuda", dtype=torch.float32)
        for c_name, c_fn in (
            ("eigh", lambda: linalg_mod.eigh(a_f)),
            ("nonzero", lambda: torch.nonzero(a_f > 0)),
            ("bincount", lambda: torch.bincount(torch.zeros((4,), device="cuda", dtype=torch.int64))),
            ("item_sync", lambda: a_f[0, 0].item()),
            ("cpu_copy", lambda: a_f.to("cpu")),
            ("cholesky", lambda: linalg_mod.cholesky(a_f)),
        ):
            with _Guard() as gd_c:
                try:
                    c_fn()
                except Exception:
                    pass
            controls_ok[c_name] = len(gd_c.violations) >= 1

    violations_by_dt: dict[str, list[str]] = {}
    ops_by_dt: dict[str, int] = {}
    for dt_name, dt in (
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
        ("fp64", torch.float64),
    ):
        viols: list[str] = []
        tot_ops = 0
        t_s, t_short, d_h = 48, 17, 8
        with FakeTensorMode(), torch.device("cuda"):
            dev = torch.device("cuda")
            qf = torch.empty((1, 2, t_s, d_h), device=dev, dtype=dt)
            kf = torch.empty((1, 1, t_s, d_h), device=dev, dtype=dt)
            vf = torch.empty((1, 1, t_s, d_h), device=dev, dtype=dt)
            wof = torch.empty((16, 16), device=dev, dtype=dt)
            b_ph = torch.ones((2,), device=dev, dtype=torch.int64)
            lam_h = torch.ones((2,), device=dev, dtype=torch.float64)
            w_c = torch.ones((2, 2, 4), device=dev, dtype=torch.float64)
            lam_lh = torch.ones((2, 2), device=dev, dtype=torch.float64)
            with _Guard(check_t=t_s) as gd:
                tr = build_peeled_dyadic_tree_v80(kf, vf, sink_len=4, page_size=8, m_out=4)
                cov = build_peeled_cover_v80(q_start=32, q_end=48, local_window=8, tree=tr, device=dev)
                q_sl = qf[:, :, 32:48, :]
                q_sc = q_sl.to(torch.float64) * (1.0 / math.sqrt(float(d_h)))
                for mode in ("P0", "P1", "P2"):
                    fr = select_priority_frontier_v80(q_sc, kf, tr, cov, b_open=2, priority_mode=mode)
                    _ = eval_peeled_bridge_attention_v80(q_sl, kf, vf, tr, cov, fr)
                _ = fwht_last_dim_v80(vf)
                _ = value_hadamard_probe_tensors_v80(qf, kf, vf, w_o=wof, sink_len=4, page_size=8, sample_q=8)
                _ = basis_box_width_probe_tensors_v80(qf, kf, sink_len=4, page_size=8, sample_q=8, n_sweeps=2)
                _ = compute_head_geometry_drivers_v80(kf, sink_len=4, page_size=8, n_sweeps=2)
                _ = fit_rate_distortion_laws_v80((1, 2, 4, 8), w_c)
                _ = compute_gpu_correlations_v80(lam_lh, lam_lh)
                _ = solve_head_layer_allocation_v80(w_c, lam_lh, (1, 2, 4, 8), target_avg_b=3.0)
                mu_f, tf_f = calibrate_dual_threshold_v80(w_c, target_avg_b=2.0, max_per_row=2)
                _ = select_per_head_budget_frontier_v80(q_sc, kf, tr, cov, b_open_per_head=b_ph, b_cap=2)
                _ = select_dual_threshold_frontier_v80(
                    q_sc, kf, tr, cov, lambda_h=lam_h, mu_threshold=mu_f, b_cap=2, tie_keep_frac=tf_f
                )
                # Audit ALL 5 chunked layer strategies (ZERO host syncs!)
                for strat in ALLOC_STRATEGIES_V80:
                    _ = _eval_chunked_layer_strategy_v80(
                        qf, kf, vf, strategy=strat, b_bar=2, m_out_p2=2, sink_len=4, local_window=8,
                        page_size=8, q_chunk=16, b_per_head=b_ph, b_cap_hl=2,
                        lambda_h=lam_h, mu_threshold=mu_f, tie_keep_frac=tf_f, hlt_b_cap=4,
                    )
            viols.extend(gd.violations)
            tot_ops += gd.op_count

            # Audit short-context T=17 (W=1, P=16 -> W+P==T!) sweep & chunked strategy (NEVER [B, H, 17, 17]!)
            qf_s = torch.empty((1, 2, t_short, d_h), device=dev, dtype=dt)
            kf_s = torch.empty((1, 1, t_short, d_h), device=dev, dtype=dt)
            vf_s = torch.empty((1, 1, t_short, d_h), device=dev, dtype=dt)
            with _Guard(check_t=t_short) as gd_s:
                _ = sweep_layer_rate_distortion_v80(
                    qf_s, kf_s, vf_s, budgets=(0, 1), priority_mode="P2", m_out=2,
                    sink_len=2, page_size=4, local_window=4, sample_q=64,
                )
                _ = _eval_chunked_layer_strategy_v80(
                    qf_s, kf_s, vf_s, strategy="uniform_P1", b_bar=1, m_out_p2=0,
                    sink_len=0, local_window=1, page_size=16, q_chunk=128,
                )
            viols.extend(gd_s.violations)
            tot_ops += gd_s.op_count

        violations_by_dt[dt_name] = viols
        ops_by_dt[dt_name] = tot_ops

    passed = all(controls_ok.values()) and all(len(v) == 0 for v in violations_by_dt.values())
    return {
        "passed": passed,
        "positive_controls": controls_ok,
        "violations": violations_by_dt,
        "op_counts": ops_by_dt,
    }


@torch.no_grad()
def run_self_test_v80(device: str = "cpu") -> dict[str, Any]:
    """FP64 Lean #49 theorem-parity self-test + causality/F02/F04/F05/F07/F08 witnesses + FakeCUDA audit."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(20260849)

    # 1. Lean #49 `widthMono` & `outlierPeel` (strictly causal z_ref + held-out tau)
    k_peel = torch.zeros((1, 1, 36, 8), dtype=torch.float64, device=dev)
    k_peel[0, 0, 10, 0] = 100.0
    v_peel = torch.ones((1, 1, 36, 8), dtype=torch.float64, device=dev)
    q_peel = torch.zeros((1, 1, 1, 8), dtype=torch.float64, device=dev)
    q_peel[0, 0, 0, 0] = 1.0
    z_zero = torch.zeros((1, 1, 8), dtype=torch.float64, device=dev)
    tau_1 = torch.ones((1,), dtype=torch.float64, device=dev)
    tr_raw = build_peeled_dyadic_tree_v80(k_peel, v_peel, sink_len=4, page_size=16, m_out=0, z_ref=z_zero)
    tr_pld = build_peeled_dyadic_tree_v80(
        k_peel, v_peel, sink_len=4, page_size=16, m_out=1, z_ref=z_zero, outlier_tau=tau_1
    )
    nid0 = torch.zeros((1, 1, 1, 1), device=dev, dtype=torch.int64)
    _, _, w_raw, _ = compute_peeled_enclosures_v80(q_peel, tr_raw, nid0)
    _, _, w_pld, _ = compute_peeled_enclosures_v80(q_peel, tr_pld, nid0)
    width_mono_ok = bool(float(w_pld.item()) <= float(w_raw.item()) + 1.0e-12)
    outlier_peel_ok = bool(float(w_raw.item()) >= 99.0 and float(w_pld.item()) <= 1.0e-12)

    # 2. Strictly-causal prefix invariance (F01): mutating future keys [16:] cannot change outputs at t < 16!
    q_c = torch.randn((1, 2, 32, 8), generator=g, dtype=torch.float64).to(dev)
    k_c1 = torch.randn((1, 1, 32, 8), generator=g, dtype=torch.float64).to(dev)
    v_c1 = torch.randn((1, 1, 32, 8), generator=g, dtype=torch.float64).to(dev)
    k_c2 = k_c1.clone()
    v_c2 = v_c1.clone()
    k_c2[:, :, 16:, :] = k_c2[:, :, 16:, :] + 50.0
    v_c2[:, :, 16:, :] = v_c2[:, :, 16:, :] - 25.0
    causal_ok = True
    for mode in ("P0", "P1", "P2"):
        mo = 2 if mode == "P2" else 0
        tr1 = build_peeled_dyadic_tree_v80(k_c1, v_c1, sink_len=2, page_size=4, m_out=mo)
        tr2 = build_peeled_dyadic_tree_v80(k_c2, v_c2, sink_len=2, page_size=4, m_out=mo)
        cov1 = build_peeled_cover_v80(q_start=0, q_end=16, local_window=4, tree=tr1, device=dev)
        cov2 = build_peeled_cover_v80(q_start=0, q_end=16, local_window=4, tree=tr2, device=dev)
        qs_c = q_c[:, :, :16, :] * (1.0 / math.sqrt(8.0))
        fr1 = select_priority_frontier_v80(qs_c, k_c1, tr1, cov1, b_open=1, priority_mode=mode)
        fr2 = select_priority_frontier_v80(qs_c, k_c2, tr2, cov2, b_open=1, priority_mode=mode)
        o1 = eval_peeled_bridge_attention_v80(q_c[:, :, :16, :], k_c1, v_c1, tr1, cov1, fr1)["o_out"]
        o2 = eval_peeled_bridge_attention_v80(q_c[:, :, :16, :], k_c2, v_c2, tr2, cov2, fr2)["o_out"]
        causal_ok = causal_ok and bool((o1 - o2).abs().amax().item() == 0.0)  # type: ignore[union-attr]

    # 3. Lean #49 `rowLaw` + F02 shared-P/Q mass bound witness
    q_rl = (torch.randn((1, 2, 68, 8), generator=g, dtype=torch.float64) * 0.4).to(dev)
    k_rl = (torch.randn((1, 1, 68, 8), generator=g, dtype=torch.float64) * 0.4).to(dev)
    v_rl = torch.randn((1, 1, 68, 8), generator=g, dtype=torch.float64).to(dev)
    sw_rl = sweep_layer_rate_distortion_v80(
        q_rl, k_rl, v_rl, budgets=(0, 1, 2), priority_mode="P1", m_out=0,
        sink_len=4, page_size=16, local_window=16, sample_q=16,
    )
    # Adversarial 3-page F02 witness: [4.0, 0^127, 0^63, 0.01]
    k_adv = torch.zeros((1, 1, 196, 8), dtype=torch.float64, device=dev)
    k_adv[0, 0, 4, 0] = 4.0
    k_adv[0, 0, 195, 0] = 0.01
    v_adv = torch.randn((1, 1, 196, 8), generator=g, dtype=torch.float64).to(dev)
    q_adv = torch.zeros((1, 1, 196, 8), dtype=torch.float64, device=dev)
    q_adv[0, 0, :, 0] = math.sqrt(8.0)
    sw_adv = sweep_layer_rate_distortion_v80(
        q_adv, k_adv, v_adv, budgets=(0,), priority_mode="P1", m_out=0,
        sink_len=4, page_size=64, local_window=0, sample_q=1,
    )
    row_law_ok = bool(
        (sw_rl["lse_err"] <= sw_rl["certified_w"] + 1.0e-10).all().item()
        and (sw_rl["kl_head"] <= 2.0 * sw_rl["certified_w"] + 1.0e-10).all().item()
        and (sw_rl["tv_head"] <= sw_rl["certified_w"] + 1.0e-10).all().item()
        and float(sw_adv["kl_head"].item()) <= 2.0 * float(sw_adv["certified_w"].item()) + 1.0e-10
    )

    # 4. Non-vacuous Lean #49 `topOptimal` / `budgetOne` separation at final query T-1 (F04 fix!)
    # Page 0: wide spike [4] = 11.0, rest = -9.0 (D=20, high KL if closed); Page 1: narrow high [20:36] in [10.0, 11.8]
    k_b1 = torch.zeros((1, 1, 52, 8), dtype=torch.float64, device=dev)
    k_b1[0, 0, 4:20, 0] = -9.0
    k_b1[0, 0, 4, 0] = 11.0
    k_b1[0, 0, 20:36, 0] = 10.0
    k_b1[0, 0, 20, 0] = 11.8
    v_b1 = torch.randn((1, 1, 52, 8), generator=g, dtype=torch.float64).to(dev)
    q_b1 = torch.zeros((1, 1, 52, 8), dtype=torch.float64, device=dev)
    q_b1[0, 0, :, 0] = math.sqrt(8.0)
    nd_b1 = torch.tensor([4], device=dev, dtype=torch.int64)
    sw_p0 = sweep_layer_rate_distortion_v80(
        q_b1, k_b1, v_b1, budgets=(1,), priority_mode="P0", m_out=0,
        sink_len=4, page_size=16, local_window=16, sample_q=1, needle_positions=nd_b1,
    )
    sw_p1 = sweep_layer_rate_distortion_v80(
        q_b1, k_b1, v_b1, budgets=(1,), priority_mode="P1", m_out=0,
        sink_len=4, page_size=16, local_window=16, sample_q=1, needle_positions=nd_b1,
    )
    kl_p0_v = float(sw_p0["kl_head"].item())
    kl_p1_v = float(sw_p1["kl_head"].item())
    nd_p0_v = float(sw_p0["needle_retention"].item())
    nd_p1_v = float(sw_p1["needle_retention"].item())
    top_opt_ok = bool(kl_p0_v > 0.1 and kl_p1_v < 0.05 and kl_p1_v < kl_p0_v and nd_p1_v >= 0.99 and nd_p0_v < 0.5)

    # 5. Lean #49 `offlineReadout`, `spikePeak`, & FP16 FWHT no-overflow (F05)
    wo_t = torch.randn((16, 16), generator=g, dtype=torch.float64).to(dev)
    vh_t = value_hadamard_probe_tensors_v80(q_rl, k_rl, v_rl, w_o=wo_t, sink_len=4, page_size=16, sample_q=16)
    offline_readout_ok = bool(
        float(vh_t["readout_invariance_err"].item()) < 1.0e-12
        and float(vh_t["fused_wo_invariance_err"].item()) < 1.0e-12
    )
    v_sp = torch.zeros((1, 128), device=dev, dtype=torch.float64)
    v_sp[0, 0] = 46375.0
    spike_after = float(fwht_last_dim_v80(v_sp).abs().amax().item())
    x_fp16 = torch.full((1, 128), 1000.0, device=dev, dtype=torch.float16)
    y_fp16 = fwht_last_dim_v80(x_fp16)
    spike_peak_ok = bool(
        spike_after < 4100.0 and spike_after < FP16_MAX_V80 and bool(torch.isfinite(y_fp16).all().item())
    )

    # 6. Lean #49 Pillar 3: PCA collapses rank-2 subspace Box width to ~0 while original/Hadamard inflate
    d_p = 8
    u_orth = fwht_last_dim_v80(torch.eye(d_p, device=dev, dtype=torch.float64))
    coeffs = torch.randn((1, 1, 52, 2), generator=g, dtype=torch.float64).to(dev) * 3.0
    k_sub = torch.matmul(coeffs, u_orth[:2, :])
    q_orth = u_orth[2:3, :].reshape(1, 1, 1, d_p).expand(1, 1, 52, d_p).contiguous()
    _, u_pca = power_iteration_pca_basis_v80(k_sub, sink_len=4)
    bp = basis_box_width_probe_tensors_v80(q_orth, k_sub, sink_len=4, page_size=16, sample_q=8, pca_basis=u_pca)
    eye_p = torch.eye(d_p, device=dev, dtype=torch.float64)
    pca_orth_err = float((torch.matmul(u_pca[0].T, u_pca[0]) - eye_p).abs().amax().item())
    pca_vs_had_ok = bool(
        pca_orth_err < 1.0e-11
        and float(bp["pca_box_mean"].mean().item()) < 1.0e-9
        and float(bp["orig_box_mean"].mean().item()) > 1.0
        and float(bp["ball_invariance_err"].item()) < 1.0e-11
    )

    # 7. Exact lower convex envelope + HL DP + true continuous KKT mu + HLT tie calibration (F07, F08)
    sl_pav = _lower_convex_envelope_slopes(
        torch.tensor([0.0, 1.0, 2.0, 3.0], device=dev, dtype=torch.float64),
        torch.tensor([[3.0, 3.0, 3.0, 0.0]], device=dev, dtype=torch.float64),
    )
    b_g = (1, 2, 4, 8, 16, 32)
    bt = torch.tensor(b_g, device=dev, dtype=torch.float64)
    w_rows = (10.0 * bt.pow(-0.8), 0.1 * bt.pow(-0.8), 5.0 * bt.pow(-0.6), 0.05 * bt.pow(-0.8))
    w_het = torch.stack(w_rows, dim=0).reshape(2, 2, 6)
    lam_het = torch.tensor([[2.0, 0.2], [1.5, 0.1]], device=dev, dtype=torch.float64)
    plan = solve_head_layer_allocation_v80(w_het, lam_het, b_g, target_avg_b=8.0)
    # Exact analytical KKT check: W(B) = 1/B, lam = 1, B_bar = 3 -> mu* = 1/9
    plan_1b = solve_head_layer_allocation_v80(
        (1.0 / bt).reshape(1, 1, 6), torch.ones((1, 1), device=dev, dtype=torch.float64), b_g, target_avg_b=3.0
    )
    kkt_ok = bool(
        float((sl_pav - 1.0).abs().amax().item()) < 1.0e-12
        and abs(float(plan_1b.kkt_mu.item()) - (1.0 / 9.0)) < 1.0e-6
        and int(plan.total_budget.item()) <= 32
        and float(plan.expected_weighted_w.item()) < float(plan.uniform_weighted_w.item())
        and float(plan.gain_ratio.item()) > 1.2
    )

    fc_audit = run_fakecuda_4dtype_adaptive_audit_v80()
    checks = {
        "width_mono_ok": width_mono_ok,
        "outlier_peel_ok": outlier_peel_ok,
        "causal_prefix_invariance_ok": causal_ok,
        "row_law_ok": row_law_ok,
        "top_optimal_ok": top_opt_ok,
        "offline_readout_ok": offline_readout_ok,
        "spike_peak_ok": spike_peak_ok,
        "pca_vs_hadamard_ok": pca_vs_had_ok,
        "waterfilling_kkt_ok": kkt_ok,
        "fakecuda_4dtype_ok": bool(fc_audit["passed"]),
    }
    return {
        "schema_version": ADAPTIVE_COMPUTE_SCHEMA_V80,
        "synthetic_verification_only": True,
        "self_test_passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "raw_outlier_width": float(w_raw.item()),
            "peeled_outlier_width": float(w_pld.item()),
            "budget1_kl_p0": kl_p0_v,
            "budget1_kl_p1": kl_p1_v,
            "budget1_needle_p0": nd_p0_v,
            "budget1_needle_p1": nd_p1_v,
            "readout_invariance_err": float(vh_t["readout_invariance_err"].item()),
            "spike_46375_after_fwht": spike_after,
            "pca_orthogonality_err": pca_orth_err,
            "pca_box_mean_orth_q": float(bp["pca_box_mean"].mean().item()),
            "orig_box_mean_orth_q": float(bp["orig_box_mean"].mean().item()),
            "hl_gain_ratio": float(plan.gain_ratio.item()),
            "kkt_mu_1_over_b": float(plan_1b.kkt_mu.item()),
        },
        "fakecuda_audit": fc_audit,
    }
