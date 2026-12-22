# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 Empirical Width-vs-Compute Rate-Distortion & Global Adaptive Allocation Observatory.

Closes F01/F05/F08/F09/F10/F11:
- Fail-closed held-out ``cal_batches`` (raises ``ValueError`` if empty or missing).
- Calibrates per-layer ``(z_ref_cal, outlier_tau_cal, pca_basis_cal)`` strictly on ``cal_batches`` so
  eval sequences experience ZERO future or in-sample parameter leakage.
- Matches ``UnifiedHub-HLT`` ``(mu, tie_keep_frac)`` on full-sequence calibration queries with
  ``max_per_row=hlt_cap`` against ``uniform_P2``'s realized calibration opening rate.
- Reports full compute ledger (open pages + peeled-outlier register reads + effective remote tokens) and
  evaluates retrieval / 2-hop needle retention ONLY on retrieval probes against TRUE dense ``(dq, dk)``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.adaptive_compute.basis_probes import (
    _format_basis_box_width_v80,
    _format_value_hadamard_v80,
    basis_box_width_probe_tensors_v80,
    value_hadamard_probe_tensors_v80,
)
from chord_v80.adaptive_compute.global_allocator import (
    calibrate_dual_threshold_exact_v80,
    select_dual_threshold_frontier_v80,
    solve_head_layer_allocation_v80,
)
from chord_v80.adaptive_compute.peel_and_priority import (
    build_peeled_dyadic_tree_v80,
    select_priority_frontier_v80,
)
from chord_v80.adaptive_compute.rate_distortion import (
    DEFAULT_RD_BUDGETS_V80,
    _build_sampled_cover_v80,
    _exact_prefix_bounds_for_indices_v80,
    compute_gpu_correlations_v80,
    fit_rate_distortion_laws_v80,
    sweep_layer_rate_distortion_v80,
)
from chord_v80.adaptive_compute.strategy_eval import (
    ALLOC_STRATEGIES_V80,
    _annotate_stage1d_ratios_v80,
    _calibrate_heldout_layer_priors_v80,
    _check_monitor_v80,
    _compute_needle_mass_ratio_v80,
    _compute_sampled_routing_tv_v80,
    _eval_chunked_layer_strategy_v80,
    _extract_needle_mask_v80,
    _pad_and_stack_hlt_pool,
    estimate_head_sensitivities_v80,
)
from chord_v80.attention_anatomy.bridge_error import compute_streamed_terminal_kl_v80
from chord_v80.attention_anatomy.operator_decomp import (
    GqaAttnLayerRefV80,
    discover_gqa_attention_layers_v80,
)
from chord_v80.dense_bridge.diagnostics import (
    _forward_with_direct_attn_replacement_v80,
    _scalar_f64,
)

__all__ = [
    "ALLOC_STRATEGIES_V80",
    "DEFAULT_ALLOC_AVG_BUDGETS_V80",
    "DEFAULT_M_OUT_SWEEP_V80",
    "estimate_head_sensitivities_v80",
    "run_adaptive_compute_observatory_v80",
]

DEFAULT_ALLOC_AVG_BUDGETS_V80: tuple[int, ...] = (8, 16, 32, 64)
DEFAULT_M_OUT_SWEEP_V80: tuple[int, ...] = (0, 4, 8, 16)


@torch.no_grad()
def run_adaptive_compute_observatory_v80(
    model: nn.Module,
    eval_batches: Mapping[str, Tensor],
    *,
    cal_batches: Mapping[str, Tensor] | None = None,
    retrieval_meta: Mapping[str, Any] | None = None,
    two_hop_batch: Tensor | None = None,
    two_hop_meta: Mapping[str, Any] | None = None,
    budgets: Sequence[int] = DEFAULT_RD_BUDGETS_V80,
    alloc_avg_budgets: Sequence[int] = DEFAULT_ALLOC_AVG_BUDGETS_V80,
    m_out_sweep: Sequence[int] = DEFAULT_M_OUT_SWEEP_V80,
    m_out_p2: int = 8,
    sink_len: int = 4,
    local_window: int = 64,
    page_size: int = 16,
    sample_q: int = 64,
    q_chunk: int = 128,
    chunk_v: int = 4096,
    token_chunk: int = 512,
    monitor: Any = None,
    partial_cb: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run all 4 Stage 1 empirical width-vs-compute & UnifiedHub global allocation stages (fail-closed)."""
    t0 = time.perf_counter()
    if cal_batches is None or len(cal_batches) == 0:
        raise ValueError("cal_batches must be non-empty (F11: held-out calibration required)")
    if not eval_batches:
        raise ValueError("eval_batches must be non-empty")
    if int(local_window) < 0:
        raise ValueError(f"local_window must be >= 0 (strict causality); got {local_window}")

    layer_refs = discover_gqa_attention_layers_v80(model)
    n_l = len(layer_refs)
    h_q = int(layer_refs[0].num_q_heads)
    h_kv = int(layer_refs[0].num_kv_heads)
    g_rep = h_q // h_kv
    dev = next(model.parameters()).device
    b_list = sorted({max(1, int(b)) for b in budgets})
    k_b = len(b_list)
    if k_b < 2:
        raise ValueError(f"Need >= 2 distinct positive budgets; got {budgets}")

    # Fail-closed retrieval / two-hop metadata extraction upfront (F10)
    md_needle_mask: Tensor | None = None
    if "multi_decoy_retrieval" in eval_batches:
        md_ids = eval_batches["multi_decoy_retrieval"]
        md_needle_mask = _extract_needle_mask_v80(
            retrieval_meta, int(md_ids.size(0)), int(md_ids.size(1)), dev, require_present=True
        )
    th_needle_mask: Tensor | None = None
    if two_hop_batch is not None:
        th_needle_mask = _extract_needle_mask_v80(
            two_hop_meta, int(two_hop_batch.size(0)), int(two_hop_batch.size(1)), dev,
            require_present=True, require_hop2=True,
        )

    # Calibrate held-out priors (z_ref, outlier_tau, pca_basis) & geometry drivers strictly on cal_batches
    _check_monitor_v80(monitor, "stage1b_priors_start")
    lambdas = estimate_head_sensitivities_v80(model, layer_refs, cal_batches)
    z_cal, tau_cal, pca_cal, geom_kv = _calibrate_heldout_layer_priors_v80(
        model, layer_refs, cal_batches, sink_len=sink_len, page_size=page_size
    )
    geom_q = {k_g: (t.repeat_interleave(g_rep, dim=1) if g_rep > 1 else t) for k_g, t in geom_kv.items()}
    stage1b = {
        "lambda_sens_mean": _scalar_f64(lambdas.mean()),
        "lambda_sens_min": _scalar_f64(lambdas.min()),
        "lambda_sens_max": _scalar_f64(lambdas.max()),
        "geometry_means": {k_g: _scalar_f64(t.mean()) for k_g, t in geom_kv.items()},
        "per_layer_lambda": [[float(x) for x in row] for row in lambdas.tolist()],
    }

    # Stage 1A: Strictly-Causal Out-of-Sample Orthogonal Basis Probes (ZERO host syncs inside forward hooks; F13!)
    _check_monitor_v80(monitor, "stage1a_start")
    eval_first_ids = next(iter(eval_batches.values()))
    vh_tensors: dict[str, dict[str, Tensor]] = {}
    basis_tensors: dict[str, dict[str, Tensor]] = {}

    def _make_1a_cb(li: int, ref: GqaAttnLayerRefV80) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
        def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
            vh_tensors[f"L{li}"] = value_hadamard_probe_tensors_v80(
                q_t, k_t, v_t, w_o=ref.o_proj.weight.detach(),
                sink_len=sink_len, page_size=page_size, sample_q=min(32, int(sample_q)),
            )
            basis_tensors[f"L{li}"] = basis_box_width_probe_tensors_v80(
                q_t, k_t, sink_len=sink_len, page_size=page_size, local_window=local_window,
                sample_q=min(32, int(sample_q)), pca_basis=pca_cal[li], z_ref=z_cal[li],
            )
            return None
        return _cb

    _ = _forward_with_direct_attn_replacement_v80(
        model, eval_first_ids, layer_refs, {ref.layer_idx: _make_1a_cb(i, ref) for i, ref in enumerate(layer_refs)}
    )
    vh_layers: dict[str, Any] = {k_l: _format_value_hadamard_v80(v_t) for k_l, v_t in vh_tensors.items()}
    basis_layers: dict[str, Any] = {k_l: _format_basis_box_width_v80(v_t) for k_l, v_t in basis_tensors.items()}
    had_ratios = [float(v["hadamard_over_orig_box_ratio"]) for v in basis_layers.values()]
    pca_ratios = [float(v["pca_over_orig_box_ratio"]) for v in basis_layers.values()]
    stage1a = {
        "value_hadamard_by_layer": vh_layers,
        "basis_box_width_by_layer": basis_layers,
        "summary": {
            "max_orig_c_all": max(float(v["orig_c_max_all"]) for v in vh_layers.values()),
            "max_rot_c_all": max(float(v["rot_c_max_all"]) for v in vh_layers.values()),
            "all_rot_c_fit_fp16": all(bool(v["rot_c_fits_fp16"]) for v in vh_layers.values()),
            "mean_hadamard_over_orig_box": sum(had_ratios) / float(n_l),
            "mean_pca_over_orig_box": sum(pca_ratios) / float(n_l),
            "max_readout_invariance_err": max(float(v["fused_wo_invariance_err"]) for v in vh_layers.values()),
            "max_ball_invariance_err": max(float(v["ball_invariance_err"]) for v in basis_layers.values()),
        },
    }
    if partial_cb is not None:
        partial_cb("stage1a_basis_probes", {"stage1a_basis_probes": stage1a})
        partial_cb("stage1b_geometry", {"stage1a_basis_probes": stage1a, "stage1b_geometry": stage1b})

    # Stage 1C: Rate-Distortion Sweep & Held-Out Calibration of HL / HLT Allocators
    _check_monitor_v80(monitor, "stage1c_start")
    rd_keys = ("d_max", "d_mean", "certified_w", "kl_head", "tv_head", "o_err", "cert_tightness")
    rd_curves: dict[str, dict[str, Tensor]] = {
        mode: {k_m: torch.zeros((n_l, h_q, k_b), device=dev, dtype=torch.float64) for k_m in rd_keys}
        for mode in ("P0", "P1", "P2")
    }
    rd_needle: dict[str, Tensor] = {
        mode: torch.zeros((n_l, h_q, k_b), device=dev, dtype=torch.float64) for mode in ("P0", "P1", "P2")
    }
    cal_w_p2 = torch.zeros((n_l, h_q, k_b), device=dev, dtype=torch.float64)
    alloc_b_unique = sorted({max(1, int(x)) for x in alloc_avg_budgets})
    hlt_caps = sorted({min(b_list[-1], max(b_u * 4, 32)) for b_u in alloc_b_unique})
    hlt_score_pools: dict[int, list[Tensor]] = {hc: [] for hc in hlt_caps}
    cal_p2_opens: dict[int, list[Tensor]] = {b_u: [] for b_u in alloc_b_unique}
    zero_mu = torch.zeros((), device=dev, dtype=torch.float64)

    def _make_cal_rd_cb(li: int) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
        def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
            sw = sweep_layer_rate_distortion_v80(
                q_t, k_t, v_t, budgets=b_list, priority_mode="P2", m_out=m_out_p2,
                sink_len=sink_len, page_size=page_size, local_window=local_window, sample_q=sample_q,
                z_ref=z_cal[li], outlier_tau=tau_cal[li],
            )
            cal_w_p2[li] = cal_w_p2[li] + sw["certified_w"]
            # Calibrate HLT over FULL [0, T-1] query distribution with EXACT realized P2 targets (F08)!
            t_cur, d_cur = int(q_t.size(2)), int(q_t.size(3))
            q_s = min(max(1, int(sample_q)), max(1, t_cur - 1)) if t_cur > 1 else 1
            q_idx = (
                torch.full((1,), max(0, t_cur - 1), device=dev, dtype=torch.int64)
                if q_s == 1
                else torch.linspace(0, max(0, t_cur - 1), steps=q_s, device=dev).round().to(torch.int64)
            )
            tr_c = build_peeled_dyadic_tree_v80(
                k_t, v_t, sink_len=sink_len, page_size=page_size, m_out=m_out_p2,
                z_ref=z_cal[li], outlier_tau=tau_cal[li],
            )
            cov_c = _build_sampled_cover_v80(q_idx, local_window=local_window, tree=tr_c)
            q_sc_c = q_t.index_select(2, q_idx).to(torch.float64) * (1.0 / math.sqrt(float(d_cur)))
            ex_c = _exact_prefix_bounds_for_indices_v80(q_sc_c, k_t, q_idx, cov_c)
            for hc in hlt_caps:
                _, _, leaf_sc = select_dual_threshold_frontier_v80(
                    q_sc_c, k_t, tr_c, cov_c, lambda_h=lambdas[li], mu_threshold=zero_mu,
                    b_cap=hc, priority_mode="P2", q_positions=q_idx, exact_prefix_bounds=ex_c,
                )
                hlt_score_pools[hc].append(leaf_sc.reshape(-1, int(leaf_sc.size(-1))))
            for b_u in alloc_b_unique:
                fr_u = select_priority_frontier_v80(
                    q_sc_c, k_t, tr_c, cov_c, b_open=b_u, priority_mode="P2",
                    q_positions=q_idx, exact_prefix_bounds=ex_c,
                )
                cal_p2_opens[b_u].append(fr_u.open_valid.to(torch.float64).sum(dim=-1).reshape(-1))
            return None
        return _cb

    n_cal_rd = 0
    for ids in cal_batches.values():
        _ = _forward_with_direct_attn_replacement_v80(
            model, ids, layer_refs, {ref.layer_idx: _make_cal_rd_cb(i) for i, ref in enumerate(layer_refs)}
        )
        n_cal_rd += 1
    cal_w_p2 = cal_w_p2 / float(max(1, n_cal_rd))
    hlt_pools_stacked = {hc: _pad_and_stack_hlt_pool(pl, dev) for hc, pl in hlt_score_pools.items()}
    cal_p2_realized = {b_u: _scalar_f64(torch.cat(pl, dim=0).mean()) for b_u, pl in cal_p2_opens.items()}

    b_peel_ref = min(32, b_list[-1])
    peel_ablation: dict[str, dict[str, float]] = {}
    n_eval_doms = 0
    n_ret_doms = 0
    for dom_name, ids in eval_batches.items():
        is_ret = dom_name == "multi_decoy_retrieval" and md_needle_mask is not None
        nd_mask = md_needle_mask if is_ret else None

        def _make_eval_rd_cb(
            li: int, _nm: Tensor | None = nd_mask, _ir: bool = is_ret
        ) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
            def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
                for mode in ("P0", "P1", "P2"):
                    mo = m_out_p2 if mode == "P2" else 0
                    sw = sweep_layer_rate_distortion_v80(
                        q_t, k_t, v_t, budgets=b_list, priority_mode=mode, m_out=mo,
                        sink_len=sink_len, page_size=page_size, local_window=local_window,
                        sample_q=sample_q, needle_mask=_nm, z_ref=z_cal[li], outlier_tau=tau_cal[li],
                    )
                    for k_m in rd_keys:
                        rd_curves[mode][k_m][li] = rd_curves[mode][k_m][li] + sw[k_m]
                    if _ir:
                        rd_needle[mode][li] = rd_needle[mode][li] + sw["needle_retention"]
                return None
            return _cb

        _ = _forward_with_direct_attn_replacement_v80(
            model, ids, layer_refs, {ref.layer_idx: _make_eval_rd_cb(i) for i, ref in enumerate(layer_refs)}
        )
        n_eval_doms += 1
        if is_ret:
            n_ret_doms += 1

    for mode in ("P0", "P1", "P2"):
        for k_m in rd_keys:
            rd_curves[mode][k_m] = rd_curves[mode][k_m] / float(max(1, n_eval_doms))
        if n_ret_doms > 0:
            rd_needle[mode] = rd_needle[mode] / float(n_ret_doms)

    for mo_val in m_out_sweep:
        mo_i = max(0, int(mo_val))
        acc_m = {
            k_a: torch.zeros((), device=dev, dtype=torch.float64)
            for k_a in ("d_max", "d_mean", "certified_w", "kl_head", "tv_head")
        }

        def _make_mo_cb(
            li: int, _mo: int = mo_i, _acc: dict[str, Tensor] = acc_m
        ) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
            def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
                sw = sweep_layer_rate_distortion_v80(
                    q_t, k_t, v_t, budgets=(b_peel_ref,), priority_mode="P2" if _mo > 0 else "P1", m_out=_mo,
                    sink_len=sink_len, page_size=page_size, local_window=local_window, sample_q=min(32, sample_q),
                    z_ref=z_cal[li], outlier_tau=tau_cal[li],
                )
                for k_a in _acc:
                    _acc[k_a] = _acc[k_a] + sw[k_a].mean()
                return None
            return _cb

        _ = _forward_with_direct_attn_replacement_v80(
            model, eval_first_ids, layer_refs, {ref.layer_idx: _make_mo_cb(i) for i, ref in enumerate(layer_refs)}
        )
        peel_ablation[f"M{mo_i}"] = {k_a: _scalar_f64(val) / float(n_l) for k_a, val in acc_m.items()}

    laws_w = fit_rate_distortion_laws_v80(b_list, rd_curves["P2"]["certified_w"])
    laws_d = fit_rate_distortion_laws_v80(b_list, rd_curves["P2"]["d_max"])
    corr_report: dict[str, dict[str, dict[str, float]]] = {}
    drivers_all = {**geom_q, "lambda_sens": lambdas}
    targets_all = {
        "alpha_w": laws_w["single_alpha"],
        "c_w": laws_w["single_c"],
        "alpha_d": laws_d["single_alpha"],
        "m_spike_w": laws_w["two_phase_m"],
    }
    for d_name, d_ten in drivers_all.items():
        corr_report[d_name] = {}
        for t_name, t_ten in targets_all.items():
            c_res = compute_gpu_correlations_v80(d_ten, t_ten)
            corr_report[d_name][t_name] = {
                "pearson": _scalar_f64(c_res["pearson"]),
                "spearman": _scalar_f64(c_res["spearman"]),
            }

    curves_mean: dict[str, dict[str, list[float]]] = {}
    for mode in ("P0", "P1", "P2"):
        curves_mean[mode] = {
            k_m: [float(x) for x in rd_curves[mode][k_m].mean(dim=(0, 1)).tolist()] for k_m in rd_keys
        }
        if n_ret_doms > 0:
            curves_mean[mode]["needle_retention"] = [
                float(x) for x in rd_needle[mode].mean(dim=(0, 1)).tolist()
            ]

    stage1c = {
        "budgets": b_list,
        "curves_mean": curves_mean,
        "peeling_ablation_b_ref": b_peel_ref,
        "peeling_ablation": peel_ablation,
        "law_fits_p2_w": {k_f: _scalar_f64(v.mean()) for k_f, v in laws_w.items()},
        "law_fits_p2_dmax": {k_f: _scalar_f64(v.mean()) for k_f, v in laws_d.items()},
        "geometry_correlations": corr_report,
    }
    if partial_cb is not None:
        partial_cb(
            "stage1c_rate_distortion",
            {"stage1a_basis_probes": stage1a, "stage1b_geometry": stage1b, "stage1c_rate_distortion": stage1c},
        )

    # Stage 1D: Equal-Budget End-to-End 5-Strategy Head-to-Head
    _check_monitor_v80(monitor, "stage1d_start")
    ds_layer_idx = layer_refs[max(0, n_l - 1)].layer_idx
    dense_hidden: dict[str, Tensor] = {}
    dense_ds_qkv: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    for dom_name, ids in eval_batches.items():
        h_d, cap_d = _forward_with_direct_attn_replacement_v80(
            model, ids, layer_refs, {}, capture_qkv_layers=(ds_layer_idx,)
        )
        dense_hidden[dom_name] = h_d.detach()
        if ds_layer_idx in cap_d:
            dense_ds_qkv[dom_name] = cap_d[ds_layer_idx]

    dense_th_qkv: tuple[Tensor, Tensor, Tensor] | None = None
    if two_hop_batch is not None:
        _, cap_th = _forward_with_direct_attn_replacement_v80(
            model, two_hop_batch, layer_refs, {}, capture_qkv_layers=(ds_layer_idx,)
        )
        dense_th_qkv = cap_th.get(ds_layer_idx)

    stage1d: dict[str, Any] = {}
    for b_bar_raw in alloc_avg_budgets:
        b_bar = max(1, int(b_bar_raw))
        _check_monitor_v80(monitor, f"stage1d_B{b_bar}")
        plan_hl = solve_head_layer_allocation_v80(
            cal_w_p2, lambdas, b_list, target_avg_b=float(b_bar), min_b=b_list[0], max_b=b_list[-1]
        )
        b_cap_hl_layers = [int(x) for x in plan_hl.budgets_lh.max(dim=1).values.tolist()]
        hlt_cap = min(b_list[-1], max(b_bar * 4, 32))
        realized_unif_cal = cal_p2_realized[b_bar]
        hlt_sc_cur, hlt_vm_cur = hlt_pools_stacked[hlt_cap]
        mu_hlt, tie_hlt, tie_num_hlt, tie_den_hlt = calibrate_dual_threshold_exact_v80(
            hlt_sc_cur, target_avg_b=realized_unif_cal, valid_mask=hlt_vm_cur, max_per_row=hlt_cap
        )
        tie_ratio_hlt = (tie_num_hlt, tie_den_hlt)

        strat_results: dict[str, Any] = {}
        for strat in ALLOC_STRATEGIES_V80:
            per_dom_kl: dict[str, float] = {}
            tv_vals: list[float] = []
            tot_open_t = torch.zeros((), device=dev, dtype=torch.float64)
            tot_reg_t = torch.zeros((), device=dev, dtype=torch.float64)
            tot_rows_cnt = 0
            th_open_t = torch.zeros((), device=dev, dtype=torch.float64)
            th_reg_t = torch.zeros((), device=dev, dtype=torch.float64)
            th_rows_cnt = 0
            md_nd_ret: float | None = None
            th_nd_ret: float | None = None
            m_cap_s = 0 if strat in ("uniform_P0", "uniform_P1") else max(0, int(m_out_p2))

            for dom_name, ids in eval_batches.items():
                ds_bridge_qkv: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
                ds_tie_offs: list[Tensor] = []

                def _make_st_cb(
                    li: int, _st: str = strat, _dn: str = dom_name, _bb: int = b_bar, _phl: Any = plan_hl,
                    _bcl: list[int] = b_cap_hl_layers, _mu: Tensor = mu_hlt, _tf: Tensor = tie_hlt,
                    _tr: tuple[Tensor, Tensor] = tie_ratio_hlt, _hc: int = hlt_cap,
                    _dqkv: dict[str, tuple[Tensor, Tensor, Tensor]] = ds_bridge_qkv,
                    _toffs: list[Tensor] = ds_tie_offs,
                ) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
                    def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
                        nonlocal tot_open_t, tot_reg_t, tot_rows_cnt
                        is_ds = layer_refs[li].layer_idx == ds_layer_idx
                        o_l, op_t, reg_t, n_r = _eval_chunked_layer_strategy_v80(
                            q_t, k_t, v_t, strategy=_st, b_bar=_bb, m_out_p2=m_out_p2,
                            sink_len=sink_len, local_window=local_window, page_size=page_size, q_chunk=q_chunk,
                            b_per_head=_phl.budgets_lh[li] if _st == "unified_hub_hl" else None,
                            b_cap_hl=_bcl[li] if _st == "unified_hub_hl" else None,
                            lambda_h=lambdas[li] if _st == "unified_hub_hlt" else None,
                            mu_threshold=_mu if _st == "unified_hub_hlt" else None,
                            tie_keep_frac=_tf if _st == "unified_hub_hlt" else 0.0,
                            tie_ratio=_tr if _st == "unified_hub_hlt" else None,
                            tie_offsets_out=_toffs if is_ds else None,
                            hlt_b_cap=_hc, z_ref=z_cal[li], outlier_tau=tau_cal[li],
                        )
                        tot_open_t, tot_reg_t, tot_rows_cnt = tot_open_t + op_t, tot_reg_t + reg_t, tot_rows_cnt + n_r
                        if is_ds:
                            _dqkv[_dn] = (q_t.detach(), k_t.detach(), v_t.detach())
                        return o_l
                    return _cb

                h_br, _ = _forward_with_direct_attn_replacement_v80(
                    model, ids, layer_refs, {ref.layer_idx: _make_st_cb(i) for i, ref in enumerate(layer_refs)}
                )
                kl_dom = compute_streamed_terminal_kl_v80(
                    dense_hidden[dom_name], h_br, model.lm_head, chunk_v=chunk_v, token_chunk=token_chunk  # type: ignore[arg-type]
                )
                per_dom_kl[dom_name] = _scalar_f64(kl_dom["kl_mean"])
                if dom_name in dense_ds_qkv and dom_name in ds_bridge_qkv:
                    dq, dk, _ = dense_ds_qkv[dom_name]
                    bq, bk, bv = ds_bridge_qkv[dom_name]
                    ds_off_t = ds_tie_offs[0] if ds_tie_offs else None
                    tv_v = _compute_sampled_routing_tv_v80(
                        dq, dk, bq, bk, bv, strategy=strat, b_bar=b_bar, m_out_p2=m_out_p2,
                        sink_len=sink_len, local_window=local_window, page_size=page_size,
                        sample_q=min(32, sample_q),
                        b_per_head=plan_hl.budgets_lh[-1] if strat == "unified_hub_hl" else None,
                        b_cap_hl=b_cap_hl_layers[-1] if strat == "unified_hub_hl" else None,
                        lambda_h=lambdas[-1] if strat == "unified_hub_hlt" else None,
                        mu_threshold=mu_hlt if strat == "unified_hub_hlt" else None,
                        tie_keep_frac=tie_hlt if strat == "unified_hub_hlt" else 0.0,
                        tie_ratio=tie_ratio_hlt if strat == "unified_hub_hlt" else None,
                        hlt_tie_offsets=ds_off_t, hlt_b_cap=hlt_cap, z_ref=z_cal[-1], outlier_tau=tau_cal[-1],
                    )
                    tv_vals.append(float(tv_v))
                    if dom_name == "multi_decoy_retrieval" and md_needle_mask is not None:
                        md_nd_ret = _compute_needle_mass_ratio_v80(
                            bq, bk, bv, md_needle_mask, strategy=strat, b_bar=b_bar, m_out_p2=m_out_p2,
                            sink_len=sink_len, local_window=local_window, page_size=page_size, dq=dq, dk=dk,
                            b_per_head=plan_hl.budgets_lh[-1] if strat == "unified_hub_hl" else None,
                            b_cap_hl=b_cap_hl_layers[-1] if strat == "unified_hub_hl" else None,
                            lambda_h=lambdas[-1] if strat == "unified_hub_hlt" else None,
                            mu_threshold=mu_hlt if strat == "unified_hub_hlt" else None,
                            tie_keep_frac=tie_hlt if strat == "unified_hub_hlt" else 0.0,
                            tie_ratio=tie_ratio_hlt if strat == "unified_hub_hlt" else None,
                            hlt_tie_offsets=ds_off_t, hlt_b_cap=hlt_cap, z_ref=z_cal[-1], outlier_tau=tau_cal[-1],
                        )

            if two_hop_batch is not None and th_needle_mask is not None:
                th_cap: list[tuple[Tensor, Tensor, Tensor]] = []
                th_tie_offs: list[Tensor] = []

                def _make_th_cb(
                    li: int, _st: str = strat, _bb: int = b_bar, _phl: Any = plan_hl,
                    _bcl: list[int] = b_cap_hl_layers, _mu: Tensor = mu_hlt, _tf: Tensor = tie_hlt,
                    _tr: tuple[Tensor, Tensor] = tie_ratio_hlt, _hc: int = hlt_cap,
                    _tcap: list[tuple[Tensor, Tensor, Tensor]] = th_cap, _toffs: list[Tensor] = th_tie_offs,
                ) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
                    def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
                        nonlocal th_open_t, th_reg_t, th_rows_cnt
                        is_ds = layer_refs[li].layer_idx == ds_layer_idx
                        if is_ds:
                            _tcap.append((q_t.detach(), k_t.detach(), v_t.detach()))
                        o_l, op_th, reg_th, n_th = _eval_chunked_layer_strategy_v80(
                            q_t, k_t, v_t, strategy=_st, b_bar=_bb, m_out_p2=m_out_p2,
                            sink_len=sink_len, local_window=local_window, page_size=page_size, q_chunk=q_chunk,
                            b_per_head=_phl.budgets_lh[li] if _st == "unified_hub_hl" else None,
                            b_cap_hl=_bcl[li] if _st == "unified_hub_hl" else None,
                            lambda_h=lambdas[li] if _st == "unified_hub_hlt" else None,
                            mu_threshold=_mu if _st == "unified_hub_hlt" else None,
                            tie_keep_frac=_tf if _st == "unified_hub_hlt" else 0.0,
                            tie_ratio=_tr if _st == "unified_hub_hlt" else None,
                            tie_offsets_out=_toffs if is_ds else None,
                            hlt_b_cap=_hc, z_ref=z_cal[li], outlier_tau=tau_cal[li],
                        )
                        th_open_t, th_reg_t, th_rows_cnt = th_open_t + op_th, th_reg_t + reg_th, th_rows_cnt + n_th
                        return o_l
                    return _cb

                th_specs = {ref.layer_idx: _make_th_cb(i) for i, ref in enumerate(layer_refs)}
                _, _ = _forward_with_direct_attn_replacement_v80(model, two_hop_batch, layer_refs, th_specs)
                if th_cap:
                    tq, tk, tv_t = th_cap[0]
                    th_dq, th_dk = (dense_th_qkv[0], dense_th_qkv[1]) if dense_th_qkv is not None else (None, None)
                    th_nd_ret = _compute_needle_mass_ratio_v80(
                        tq, tk, tv_t, th_needle_mask, strategy=strat, b_bar=b_bar, m_out_p2=m_out_p2,
                        sink_len=sink_len, local_window=local_window, page_size=page_size, dq=th_dq, dk=th_dk,
                        b_per_head=plan_hl.budgets_lh[-1] if strat == "unified_hub_hl" else None,
                        b_cap_hl=b_cap_hl_layers[-1] if strat == "unified_hub_hl" else None,
                        lambda_h=lambdas[-1] if strat == "unified_hub_hlt" else None,
                        mu_threshold=mu_hlt if strat == "unified_hub_hlt" else None,
                        tie_keep_frac=tie_hlt if strat == "unified_hub_hlt" else 0.0,
                        tie_ratio=tie_ratio_hlt if strat == "unified_hub_hlt" else None,
                        hlt_tie_offsets=th_tie_offs[0] if th_tie_offs else None,
                        hlt_b_cap=hlt_cap, z_ref=z_cal[-1], outlier_tau=tau_cal[-1],
                    )

            kl_list = list(per_dom_kl.values())
            tot_open_sum, tot_reg_sum = _scalar_f64(tot_open_t), _scalar_f64(tot_reg_t)
            th_open_sum, th_reg_sum = _scalar_f64(th_open_t), _scalar_f64(th_reg_t)
            avg_open = tot_open_sum / float(max(1, tot_rows_cnt))
            avg_reg = tot_reg_sum / float(max(1, tot_rows_cnt))
            strat_results[strat] = {
                "per_domain_terminal_kl": per_dom_kl,
                "mean_terminal_kl": sum(kl_list) / float(max(1, len(kl_list))),
                "worst_domain_terminal_kl": max(kl_list) if kl_list else 0.0,
                "mean_downstream_routing_tv": sum(tv_vals) / float(max(1, len(tv_vals))),
                "multidecoy_needle_retention": md_nd_ret, "two_hop_needle_retention": th_nd_ret,
                "realized_avg_b": avg_open, "total_open_page_splits": tot_open_sum,
                "realized_avg_register_reads": avg_reg, "total_register_reads": tot_reg_sum,
                "two_hop_open_page_splits": th_open_sum, "two_hop_register_reads": th_reg_sum,
                "two_hop_realized_avg_b": th_open_sum / float(max(1, th_rows_cnt)) if th_rows_cnt > 0 else 0.0,
                "grand_total_open_page_splits": tot_open_sum + th_open_sum,
                "grand_total_register_reads": tot_reg_sum + th_reg_sum,
                "m_out_register_cap": m_cap_s,
                "effective_remote_tokens_per_row": avg_open * float(page_size) + avg_reg,
            }

        _annotate_stage1d_ratios_v80(strat_results, has_two_hop=(two_hop_batch is not None))

        stage1d[f"B{b_bar}"] = {
            "target_avg_b": b_bar, "cal_realized_uniform_b": realized_unif_cal,
            "hl_plan": {
                "avg_budget": _scalar_f64(plan_hl.avg_budget), "kkt_mu": _scalar_f64(plan_hl.kkt_mu),
                "discrete_dual_mu": _scalar_f64(plan_hl.discrete_dual_mu), "exact_dp_used": bool(plan_hl.exact_dp_used),
                "expected_weighted_w": _scalar_f64(plan_hl.expected_weighted_w),
                "uniform_weighted_w": _scalar_f64(plan_hl.uniform_weighted_w),
                "gain_ratio": _scalar_f64(plan_hl.gain_ratio),
                "budgets_lh": [[int(x) for x in row] for row in plan_hl.budgets_lh.tolist()],
            },
            "hlt_mu": _scalar_f64(mu_hlt), "hlt_tie_keep_frac": _scalar_f64(tie_hlt), "strategies": strat_results,
        }
        if partial_cb is not None:
            partial_cb(
                f"stage1d_B{b_bar}",
                {
                    "stage1a_basis_probes": stage1a, "stage1b_geometry": stage1b,
                    "stage1c_rate_distortion": stage1c, "stage1d_global_allocation": stage1d,
                },
            )

    return {
        "n_layers": n_l, "num_heads": h_q, "num_kv_heads": h_kv,
        "stage1a_basis_probes": stage1a, "stage1b_geometry": stage1b,
        "stage1c_rate_distortion": stage1c, "stage1d_global_allocation": stage1d,
        "observatory_elapsed_s": time.perf_counter() - t0,
    }
