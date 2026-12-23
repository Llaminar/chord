# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Layer-27 8-primitive matched-size shootout & Track 1 compression re-exports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.swiglu_subcircuit.priority_primitives import (
    PackedLowRankDownSwiGLUV80,
    build_packed_width_swiglu_v80,
    compute_matched_width_and_down_rank_v80,
    fit_dual_ridge_down_compensation_v80,
    primitive_onesided_asvd_v80,
    primitive_ordinary_svd_v80,
    primitive_output_gram_fisher_svd_v80,
    primitive_protected_span_low_rank_v80,
    select_width_channels_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import (
    LayerSwiGLUStatsV80,
    compute_signed_bridge_interaction_v80,
    extract_swiglu_layers_v80,
)
from chord_v80.swiglu_subcircuit.spectral_diagnostics import extract_bool_v80, extract_scalars_f64_v80
from chord_v80.swiglu_subcircuit.whole_model_compression import (
    evaluate_whole_model_packed_swiglu_v80,
    run_2x2_bridge_compression_crossing_v80,
    sample_weights_from_cached_tiers_v80,
    solve_epsilon_robust_frontier_v80,
)

__all__ = [
    "LAYER27_PRIMITIVE_NAMES_V80",
    "evaluate_whole_model_packed_swiglu_v80",
    "run_2x2_bridge_compression_crossing_v80",
    "run_layer27_matched_size_shootout_v80",
    "solve_epsilon_robust_frontier_v80",
]

LAYER27_PRIMITIVE_NAMES_V80: tuple[str, ...] = (
    "ordinary_svd",
    "onesided_asvd",
    "output_gram_fisher_svd",
    "protected_span_low_rank",
    "magnitude_width",
    "unweighted_activation_width",
    "priority_width",
    "priority_width_dual_ridge",
)


def _apply_final_norm_v80(final_norm: nn.Module, u_pre: Tensor) -> Tensor:
    fn_dt = next(final_norm.parameters()).dtype
    return final_norm(u_pre.to(dtype=fn_dt))


def _eval_suffix_alphas_v80(
    u_base: Tensor,
    y_dense: Tensor,
    y_cand: Tensor,
    h_teacher: Tensor,
    h_bridge: Tensor,
    final_norm: nn.Module,
    w_lm: Tensor,
    b_metric: Tensor,
    *,
    u_pre_mlp: Tensor | None,
    alphas: Sequence[float],
    chunk_v: int,
    scored_mask: Tensor | None = None,
    problem_ids: Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate finite terminal KL, signed A7 interaction, and local quadratic damage over ``alphas``.

    At ``alpha == 1.0`` with ``u_pre_mlp`` supplied, replays exact deployment-dtype
    ``final_norm(u_pre_mlp + y_cand)`` so BF16/FP16 rounding matches full model execution identically.
    """
    dy = y_cand.to(torch.float64) - y_dense.to(torch.float64)
    bm64 = b_metric.to(device=dy.device, dtype=torch.float64)
    if scored_mask is not None:
        w_sc = scored_mask.reshape(-1).to(device=dy.device, dtype=torch.float64)
        w_sum = w_sc.sum().clamp_min(1.0)
        quad_t = 0.5 * (((dy @ bm64) * dy).sum(dim=-1) * w_sc).sum() / w_sum
        rel_t = torch.sqrt(
            (dy.square().sum(dim=-1) * w_sc).sum()
            / (y_dense.to(torch.float64).square().sum(dim=-1) * w_sc).sum().clamp_min(1.0e-30)
        )
    else:
        quad_t = 0.5 * ((dy @ bm64) * dy).sum(dim=-1).mean()
        rel_t = torch.sqrt(dy.square().sum() / y_dense.to(torch.float64).square().sum().clamp_min(1.0e-30))
    dt = y_cand.dtype
    kl_keys = (
        "kl_p_qp",
        "kl_p_q",
        "bridge_signed_cross",
        "kl_q_qp",
        "reverse_kl_qp_p",
        "identity_max_residual",
        "margin_loss_mean",
        "top1_disagreement",
        "worst_decile_kl",
    )
    alpha_list = [float(a_f) for a_f in alphas]
    flat_t: list[Tensor] = [quad_t, rel_t]
    for af in alpha_list:
        if u_pre_mlp is not None and abs(af - 1.0) <= 1.0e-12:
            u_new = u_pre_mlp.to(dtype=dt) + y_cand.to(dtype=dt)
        elif u_pre_mlp is not None:
            u_new = (
                u_pre_mlp.to(torch.float64) + (1.0 - af) * y_dense.to(torch.float64) + af * y_cand.to(torch.float64)
            ).to(dtype=dt)
        else:
            u_new = (u_base.to(torch.float64) + af * dy).to(dtype=dt)
        h_new = _apply_final_norm_v80(final_norm, u_new)
        kl_res = compute_signed_bridge_interaction_v80(
            h_teacher,
            h_bridge,
            h_new,
            w_lm,
            chunk_v=chunk_v,
            scored_mask=scored_mask,
            problem_ids=problem_ids,
        )
        for kk in kl_keys:
            flat_t.append(kl_res[kk])
    vals = extract_scalars_f64_v80(flat_t)
    quad_local, rel_l2 = vals[0], vals[1]
    per_alpha: dict[str, dict[str, float]] = {}
    pos = 2
    for af in alpha_list:
        row_a = {kk: vals[pos + idx] for idx, kk in enumerate(kl_keys)}
        row_a["predicted_local_quad"] = (af * af) * quad_local
        per_alpha[f"{af:.2f}"] = row_a
        pos += len(kl_keys)
    return {
        "predicted_local_quad_full": quad_local,
        "local_output_rel_l2": rel_l2,
        "per_alpha": per_alpha,
    }


@torch.no_grad()
def run_layer27_matched_size_shootout_v80(
    model: nn.Module,
    layer_stats: LayerSwiGLUStatsV80,
    b_metric: Tensor,
    *,
    u_pre_eval: Tensor,
    x_mlp_eval: Tensor,
    h_teacher_eval: Tensor,
    u_pre_mlp_eval: Tensor | None = None,
    h_bridge_eval: Tensor | None = None,
    eval_scored_mask: Tensor | None = None,
    eval_problem_ids: Tensor | None = None,
    keep_width: int,
    tier_weights: Mapping[str, float],
    tier_names: Sequence[str] | None = None,
    protected_tiers: Sequence[str] = ("reasoning", "code", "scaffold"),
    protected_outputs: Tensor | None = None,
    alphas: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    ridge_mu: float = 1.0e-2,
    chunk_v: int = 1024,
) -> dict[str, Any]:
    """Run Astra's exact matched-size Layer-27 shootout comparing ALL 8 primitives at identical bytes."""
    bb, refs = extract_swiglu_layers_v80(model)
    ref = refs[layer_stats.layer_idx]
    dev = ref.down_proj.weight.device
    dt = ref.down_proj.weight.dtype
    w_lm = bb.lm_head.weight.detach().to(device=dev)
    bpe = int(ref.down_proj.weight.element_size())
    size_info = compute_matched_width_and_down_rank_v80(ref.d_model, ref.d_ff, keep_width, bytes_per_elem=bpe)
    r_down = int(size_info["rank_down"])

    t_list = list(tier_names) if tier_names is not None else list(layer_stats.neuron_energy_by_tier.keys())
    m_mix = torch.zeros((ref.d_model, ref.d_model), device=dev, dtype=torch.float64)
    w_sum = 0.0
    eff_tw: dict[str, float] = {}
    for t_name, m_t in layer_stats.output_cov_by_tier.items():
        wt = max(0.0, float(tier_weights.get(t_name, 0.0)))
        if wt > 0.0:
            m_mix = m_mix + wt * m_t.to(device=dev, dtype=torch.float64)
            eff_tw[t_name] = wt
            w_sum += wt
    if w_sum <= 0.0:
        for t_name, m_t in layer_stats.output_cov_by_tier.items():
            m_mix = m_mix + m_t.to(device=dev, dtype=torch.float64)
            eff_tw[t_name] = 1.0
        w_sum = float(max(1, len(layer_stats.output_cov_by_tier)))
    m_mix = m_mix / w_sum

    x_ev = x_mlp_eval.to(device=dev, dtype=dt)
    u_ev = u_pre_eval.to(device=dev, dtype=dt)
    u_pre_mlp_ev = None if u_pre_mlp_eval is None else u_pre_mlp_eval.to(device=dev, dtype=dt)
    ht_ev = h_teacher_eval.to(device=dev, dtype=dt)
    ha_ev = ht_ev if h_bridge_eval is None else h_bridge_eval.to(device=dev, dtype=dt)
    y_dense = ref.mlp_module(x_ev)

    wg = ref.gate_proj.weight.detach()
    wu = ref.up_proj.weight.detach()
    wd = ref.down_proj.weight.detach()
    results: dict[str, Any] = {}

    if size_info["rank_feasible"] and r_down >= 1:
        u1, v1 = primitive_ordinary_svd_v80(wd, r_down)
        u2, v2, _ = primitive_onesided_asvd_v80(wd, m_mix, r_down)
        u3, v3, _ = primitive_output_gram_fisher_svd_v80(wd, m_mix, b_metric, r_down)
        lr_cands: list[tuple[str, Tensor, Tensor]] = [
            ("ordinary_svd", u1, v1),
            ("onesided_asvd", u2, v2),
            ("output_gram_fisher_svd", u3, v3),
        ]
        # Primitive 4: pure-device protected span (zero host sync, zero nonzero compaction, never world!)
        if protected_outputs is None:
            prot_set = set(protected_tiers)
            prot_tidxs = [i for i, tn in enumerate(t_list) if tn in prot_set]
            if prot_tidxs:
                pmask = torch.zeros_like(layer_stats.cached_tier_idx, dtype=torch.bool)
                for ti in prot_tidxs:
                    pmask = pmask | (layer_stats.cached_tier_idx == ti)
                if layer_stats.cached_scored_mask is not None:
                    pmask = pmask & layer_stats.cached_scored_mask.to(device=dev, dtype=torch.bool)
                n_all = int(pmask.numel())
                k_prot_cols = min(max(1, r_down // 4), n_all)
                rank_k = (~pmask).to(torch.int64) * n_all + torch.arange(n_all, device=dev, dtype=torch.int64)
                prot_order = torch.argsort(rank_k)[:k_prot_cols]
                sel_valid = pmask.index_select(0, prot_order).to(torch.float64).unsqueeze(1)
                y_prot = (
                    layer_stats.cached_y.index_select(0, prot_order).to(device=dev, dtype=torch.float64) * sel_valid
                ).transpose(0, 1)
            else:
                y_prot = torch.empty((ref.d_model, 0), device=dev, dtype=torch.float64)
        else:
            y_prot = protected_outputs.to(device=dev, dtype=torch.float64)
        p4 = primitive_protected_span_low_rank_v80(wd, m_mix, b_metric, y_prot, r_down)
        lr_cands.append(("protected_span_low_rank", p4["u_fac"], p4["v_fac"]))

        for name, u_f, v_f in lr_cands:
            mod_lr = PackedLowRankDownSwiGLUV80(wg, wu, u_f.to(dtype=dt), v_f.to(dtype=dt))
            y_c = mod_lr(x_ev)
            ev = _eval_suffix_alphas_v80(
                u_ev,
                y_dense,
                y_c,
                ht_ev,
                ha_ev,
                bb.final_norm,
                w_lm,
                b_metric,
                u_pre_mlp=u_pre_mlp_ev,
                alphas=alphas,
                chunk_v=chunk_v,
                scored_mask=eval_scored_mask,
                problem_ids=eval_problem_ids,
            )
            ev["serialized_payload_bytes"] = mod_lr.serialized_payload_bytes()
            ev["rank_down"] = r_down
            if name == "protected_span_low_rank":
                ev["protected_rank"] = int(p4["protected_rank"])
                ev["complement_rank"] = int(p4["complement_rank"])
                ev["protected_residual"] = extract_scalars_f64_v80((p4["protected_residual"],))[0]
                ev["solver_ok"] = True
            results[name] = ev
    else:
        for name in ("ordinary_svd", "onesided_asvd", "output_gram_fisher_svd", "protected_span_low_rank"):
            results[name] = {"feasible": False, "reason": "matched_down_rank_infeasible"}

    cal_sw = sample_weights_from_cached_tiers_v80(layer_stats.cached_tier_idx, t_list, eff_tw)
    if layer_stats.cached_scored_mask is not None:
        cal_sw = cal_sw * layer_stats.cached_scored_mask.to(device=dev, dtype=torch.float64)
    for w_mode in ("magnitude_width", "unweighted_activation_width", "priority_width"):
        kept_idx, _ = select_width_channels_v80(
            wg,
            wu,
            wd,
            keep_width,
            mode=w_mode,
            neuron_energy_by_tier=layer_stats.neuron_energy_by_tier,
            tier_weights=eff_tw,
        )
        mod_w = build_packed_width_swiglu_v80(ref.gate_proj, ref.up_proj, ref.down_proj, kept_idx)
        y_c = mod_w(x_ev)
        ev = _eval_suffix_alphas_v80(
            u_ev,
            y_dense,
            y_c,
            ht_ev,
            ha_ev,
            bb.final_norm,
            w_lm,
            b_metric,
            u_pre_mlp=u_pre_mlp_ev,
            alphas=alphas,
            chunk_v=chunk_v,
            scored_mask=eval_scored_mask,
            problem_ids=eval_problem_ids,
        )
        ev["matrix_payload_bytes"] = mod_w.matrix_payload_bytes()
        ev["serialized_payload_bytes"] = mod_w.serialized_payload_bytes()
        ev["keep_width"] = int(keep_width)
        results[w_mode] = ev

        if w_mode == "priority_width":
            x_cal = layer_stats.cached_x.to(device=dev, dtype=dt)
            y_cal = layer_stats.cached_y.to(device=dev, dtype=dt)
            a_kept_cal = F.silu(mod_w.gate_proj(x_cal)) * mod_w.up_proj(x_cal)
            res_cal = y_cal.to(torch.float64) - mod_w.down_proj(a_kept_cal).to(torch.float64)
            delta_d, solve_ok = fit_dual_ridge_down_compensation_v80(
                a_kept_cal, res_cal, ridge_mu=ridge_mu, sample_weights=cal_sw
            )
            ok_flag = extract_bool_v80(solve_ok)
            mod_wr = build_packed_width_swiglu_v80(
                ref.gate_proj,
                ref.up_proj,
                ref.down_proj,
                kept_idx,
                delta_down=delta_d if ok_flag else None,
            )
            y_cr = mod_wr(x_ev)
            ev_r = _eval_suffix_alphas_v80(
                u_ev,
                y_dense,
                y_cr,
                ht_ev,
                ha_ev,
                bb.final_norm,
                w_lm,
                b_metric,
                u_pre_mlp=u_pre_mlp_ev,
                alphas=alphas,
                chunk_v=chunk_v,
                scored_mask=eval_scored_mask,
                problem_ids=eval_problem_ids,
            )
            ev_r["matrix_payload_bytes"] = mod_wr.matrix_payload_bytes()
            ev_r["serialized_payload_bytes"] = mod_wr.serialized_payload_bytes()
            ev_r["keep_width"] = int(keep_width)
            ev_r["dual_ridge_solve_ok"] = ok_flag
            ev_r["dual_ridge_applied"] = ok_flag
            results["priority_width_dual_ridge"] = ev_r

    return {
        "layer_idx": layer_stats.layer_idx,
        "matched_size_ledger": size_info,
        "primitives": results,
    }
