# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unified Stage 1 SwiGLU Observatory orchestrator sharing ONE GPU collector across Track 1 & Track 2."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from decimal import Decimal
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.swiglu_subcircuit.corpus_and_controls import (
    compute_problem_normalized_weights_v80,
    swap_reasoning_world_priority_v80,
)
from chord_v80.swiglu_subcircuit.observatory_moe import run_track2_residual_moe_v80
from chord_v80.swiglu_subcircuit.priority_compression import (
    evaluate_whole_model_packed_swiglu_v80,
    run_2x2_bridge_compression_crossing_v80,
    run_layer27_matched_size_shootout_v80,
    solve_epsilon_robust_frontier_v80,
)
from chord_v80.swiglu_subcircuit.priority_primitives import compute_exact_whole_model_width_plan_v80
from chord_v80.swiglu_subcircuit.shared_collector import (
    collect_shared_swiglu_stats_v80,
    compute_passive_spectral_observables_v80,
    estimate_terminal_fisher_zero_backprop_v80,
    extract_swiglu_layers_v80,
    forward_text_backbone_hidden_v80,
    serialize_passive_spectral_observables_v80,
)
from chord_v80.swiglu_subcircuit.spectral_diagnostics import (
    estimate_compression_arm_peak_vram_v80,
    extract_bool_v80,
    extract_scalars_f64_v80,
    gather_aligned_tier_rows_v80,
    max_microbatch_tokens_v80,
)
from chord_v80.swiglu_subcircuit.whole_model_compression import evaluate_paired_world_controls_v80

__all__ = [
    "DEFAULT_TIER_WEIGHTS_V80",
    "OBSERVATORY_MODES_V80",
    "run_swiglu_subcircuit_observatory_v80",
]

OBSERVATORY_MODES_V80: tuple[str, ...] = ("both", "compression", "moe")
DEFAULT_TIER_WEIGHTS_V80: dict[str, float] = {
    "reasoning": 4.0,
    "code": 3.0,
    "scaffold": 2.0,
    "world": 0.25,
}


def _align_width_v80(raw_w: int, d_ff: int, align: int = 16) -> int:
    a = align if d_ff >= align else 1
    return min(d_ff, max(1, max(a, min(d_ff, (int(raw_w) // a) * a))))


def _format_cut_label_v80(cut_fraction: float) -> str:
    """Lossless injective cut-fraction label preventing precision collisions (e.g. 0.1500001 vs 0.1500002)."""
    d = Decimal(repr(float(cut_fraction))) * Decimal(100)
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return f"{s}pct"


def _plan_cut_widths_v80(
    refs: Sequence[Any],
    dense_total_bytes: int,
    dense_swiglu_bytes: int,
    cut_fraction: float,
) -> dict[int, int]:
    """Compute exact whole-model checkpoint-byte width plan (strictly rejecting impossible cuts!)."""
    cf = float(cut_fraction)
    max_possible = float(dense_swiglu_bytes) / float(max(1, dense_total_bytes))
    if cf >= max_possible:
        raise ValueError(f"Infeasible whole-model cut_fraction={cf:.4f} >= SwiGLU capacity fraction {max_possible:.4f}")
    n_l = len(refs)
    d_m, d_f = refs[0].d_model, refs[0].d_ff
    bpe = int(refs[0].gate_proj.weight.element_size())
    align = 16 if d_f >= 64 else 1
    plan = compute_exact_whole_model_width_plan_v80(
        n_l, d_m, d_f, dense_total_bytes, cf, align=align, bytes_per_elem=bpe
    )
    return dict(plan["widths_by_layer"])


@torch.no_grad()
def run_swiglu_subcircuit_observatory_v80(
    model: nn.Module,
    cal_batches: Mapping[str, Tensor],
    eval_batches: Mapping[str, Tensor],
    *,
    val_batches: Mapping[str, Tensor] | None = None,
    cal_scored_masks: Mapping[str, Tensor] | None = None,
    eval_scored_masks: Mapping[str, Tensor] | None = None,
    val_scored_masks: Mapping[str, Tensor] | None = None,
    cal_problem_ids: Mapping[str, Tensor] | None = None,
    val_problem_ids: Mapping[str, Tensor] | None = None,
    eval_problem_ids: Mapping[str, Tensor] | None = None,
    paired_world_batches: Mapping[str, Tensor] | None = None,
    paired_world_scored_masks: Mapping[str, Tensor] | None = None,
    mode: str = "both",
    tier_weights: Mapping[str, float] | None = None,
    cut_fractions: Sequence[float] = (0.05, 0.15),
    eps_protected: Mapping[str, float] | None = None,
    max_vram_bytes: int | None = None,
    min_task_lcb: Mapping[str, float] | None = None,
    candidate_task_lcbs: Mapping[str, Mapping[str, float]] | None = None,
    layer27_keep_width: int | None = None,
    chunk_v: int = 1024,
    fisher_draws: int = 16,
    max_cached_tokens_per_tier: int = 64,
    max_collector_bytes: int | None = None,
    moe_w_shared: int | None = None,
    moe_n_experts: int | None = None,
    moe_k_active: int | None = None,
    moe_bg_ranks: Sequence[int] = (0, 8, 16),
    bridge_context_factory: Callable[[], AbstractContextManager[Any]] | None = None,
    on_stage_complete: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run unified Stage 1 SwiGLU Observatory sharing ONE VRAM-safe GPU collector across Track 1 & Track 2."""
    if mode not in OBSERVATORY_MODES_V80:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {OBSERVATORY_MODES_V80}")
    if mode in ("both", "compression") and not cut_fractions:
        raise ValueError("cut_fractions must be non-empty when running compression track")
    seen_cut_labels: set[str] = set()
    for cut in cut_fractions:
        cf_v = float(cut)
        if not math.isfinite(cf_v) or not (0.0 < cf_v < 1.0):
            raise ValueError(f"Each cut_fraction must be finite and strictly in (0, 1); got {cut!r}")
        lbl = _format_cut_label_v80(cf_v)
        if lbl in seen_cut_labels:
            raise ValueError(f"Duplicate cut_fraction label {lbl!r} in cut_fractions={tuple(cut_fractions)!r}")
        seen_cut_labels.add(lbl)
    if min_task_lcb is not None and candidate_task_lcbs is None:
        raise ValueError("min_task_lcb requires candidate_task_lcbs mapping per candidate arm")
    if mode in ("both", "moe") and not moe_bg_ranks:
        raise ValueError("moe_bg_ranks must be non-empty when running MoE track")

    bb, refs = extract_swiglu_layers_v80(model)
    n_layers = len(refs)
    last_li = n_layers - 1
    d_model, d_ff = refs[last_li].d_model, refs[last_li].d_ff
    dev = next(model.parameters()).device
    tw = dict(DEFAULT_TIER_WEIGHTS_V80) if tier_weights is None else {str(k): float(v) for k, v in tier_weights.items()}
    dense_total_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
    dense_swiglu_bytes = sum(
        sum(int(p.numel()) * int(p.element_size()) for p in r.mlp_module.parameters()) for r in refs
    )

    # Stage 0: VRAM-safe single-pass collector — full streams ONLY on cal (freed after Fisher), ZERO on val/eval!
    cal_stats = collect_shared_swiglu_stats_v80(
        model,
        cal_batches,
        scored_masks=cal_scored_masks,
        problem_ids=cal_problem_ids,
        sketch_dim=min(16, d_model),
        max_cached_tokens_per_tier=max_cached_tokens_per_tier,
        cov_layer_indices=(last_li,),
        collect_input_cov=False,
        collect_output_cov=True,
        keep_full_final_streams=True,
        max_collector_bytes=max_collector_bytes,
    )
    eval_stats = collect_shared_swiglu_stats_v80(
        model,
        eval_batches,
        scored_masks=eval_scored_masks,
        problem_ids=eval_problem_ids,
        sketch_dim=min(16, d_model),
        max_cached_tokens_per_tier=max_cached_tokens_per_tier,
        layer_indices=(last_li,),
        cov_layer_indices=(),
        keep_full_final_streams=False,
        max_collector_bytes=max_collector_bytes,
    )
    val_stats = (
        collect_shared_swiglu_stats_v80(
            model,
            val_batches,
            scored_masks=val_scored_masks,
            problem_ids=val_problem_ids,
            sketch_dim=min(16, d_model),
            max_cached_tokens_per_tier=max_cached_tokens_per_tier,
            layer_indices=(last_li,),
            cov_layer_indices=(),
            keep_full_final_streams=False,
            max_collector_bytes=max_collector_bytes,
        )
        if val_batches is not None
        else None
    )
    sel_batches = val_batches if val_batches is not None else eval_batches
    sel_stats = val_stats if val_stats is not None else eval_stats

    last_cal = cal_stats["layer_stats"][last_li]
    last_eval = eval_stats["layer_stats"][last_li]

    passive_last = serialize_passive_spectral_observables_v80(
        compute_passive_spectral_observables_v80(last_cal.output_cov_by_tier, top_r=min(8, d_model))
    )
    if not passive_last["solver_ok"]:
        raise RuntimeError("Stage 0 passive spectral eigensolver failed to converge (fail-closed)")

    u_pre_chunks: list[Tensor] = []
    fisher_sw_chunks: list[Tensor] = []
    use_cal_weights = cal_scored_masks is not None or cal_problem_ids is not None
    for t in cal_stats["tier_names"]:
        u_t = cal_stats["final_u_pre"][t]
        u_pre_chunks.append(u_t)
        if use_cal_weights:
            m_t = int(u_t.shape[0])
            sc_t = (
                cal_scored_masks[t].reshape(-1).to(device=dev, dtype=torch.bool)
                if (cal_scored_masks is not None and t in cal_scored_masks)
                else torch.ones((m_t,), device=dev, dtype=torch.bool)
            )
            pid_t = (
                cal_problem_ids[t].reshape(-1).to(device=dev, dtype=torch.int64)
                if (cal_problem_ids is not None and t in cal_problem_ids)
                else torch.zeros((m_t,), device=dev, dtype=torch.int64)
            )
            fisher_sw_chunks.append(compute_problem_normalized_weights_v80(pid_t, sc_t))
    u_pre_cat = torch.cat(u_pre_chunks, dim=0)
    fisher_sw = torch.cat(fisher_sw_chunks, dim=0) if use_cal_weights else None
    rms_w = getattr(bb.final_norm, "weight", torch.ones(d_model, device=dev))
    rms_eps = float(getattr(bb.final_norm, "variance_epsilon", getattr(bb.final_norm, "eps", 1.0e-6)))
    w_lm = bb.lm_head.weight.detach().to(device=dev)
    fisher_res = estimate_terminal_fisher_zero_backprop_v80(
        u_pre_cat, rms_w, w_lm, eps=rms_eps, chunk_v=chunk_v, n_draws=fisher_draws, sample_weights=fisher_sw
    )
    b_metric = fisher_res["fisher_matrix"]
    if not extract_bool_v80(torch.isfinite(b_metric).all()):
        raise RuntimeError("Stage 0 terminal Fisher matrix contains non-finite values (fail-closed)")
    # Immediately release full calibration terminal streams & loop locals before Track 1 & Track 2!
    del u_pre_cat, u_pre_chunks, fisher_sw_chunks, fisher_sw
    u_t = None
    cal_stats["final_u_pre"].clear()
    cal_stats["final_h_norm"].clear()

    scored_summary: dict[str, dict[str, int]] = {}
    sc_keys: list[tuple[str, str]] = []
    sc_ts: list[Tensor] = [fisher_res["fisher_diag"].sum()]
    del fisher_res, u_t
    for split_k, mask_map in (("cal", cal_scored_masks), ("val", val_scored_masks), ("eval", eval_scored_masks)):
        if mask_map is not None:
            scored_summary[split_k] = {}
            for t, m in mask_map.items():
                sc_keys.append((split_k, str(t)))
                sc_ts.append(m.to(torch.int64).sum())
    sc_vals = extract_scalars_f64_v80(sc_ts)
    fisher_trace = sc_vals[0]
    for idx_s, (split_k, t_s) in enumerate(sc_keys):
        scored_summary[split_k][t_s] = int(round(sc_vals[idx_s + 1]))

    stage0_summary = {
        "stat_regime": "strict_zero_backprop_forward",
        "validation_split_separated": val_batches is not None,
        "n_layers": n_layers,
        "d_model": d_model,
        "d_ff": d_ff,
        "last_layer_idx": last_li,
        "cal_collector_estimated_bytes": int(cal_stats["estimated_collector_bytes"]),
        "eval_collector_estimated_bytes": int(eval_stats["estimated_collector_bytes"]),
        "scored_token_counts": scored_summary,
        "problem_ids_propagated": cal_problem_ids is not None or eval_problem_ids is not None,
        "passive_last_layer": passive_last,
        "terminal_fisher_trace": fisher_trace,
    }
    report: dict[str, Any] = {"mode": mode, "stage0_shared_collector": stage0_summary}
    if paired_world_batches:
        report["paired_world_controls_eval"] = evaluate_paired_world_controls_v80(
            model,
            w_lm,
            paired_world_batches,
            paired_world_scored_masks=paired_world_scored_masks,
            chunk_v=chunk_v,
        )
    if on_stage_complete is not None:
        on_stage_complete("stage0_shared_collector", stage0_summary)

    # Track 1: Capability-Prioritized Weight Compression
    if mode in ("both", "compression"):
        cached_bridge_h_eval: Tensor | None = None
        if bridge_context_factory is not None:
            h_br_chunks: list[Tensor] = []
            ev_src_map = eval_stats["cached_source_flat_idx_by_tier"]
            with bridge_context_factory():
                for t_name in eval_stats["tier_names"]:
                    ids_d = eval_batches[t_name].to(device=dev)
                    src_t = ev_src_map[t_name]
                    k_s = int(src_t.numel())
                    b_rows = int(ids_d.shape[0]) if ids_d.ndim >= 2 else 1
                    seq_l = int(ids_d.shape[1]) if ids_d.ndim >= 2 else int(ids_d.numel())
                    b_step = max(1, 2048 // max(1, seq_l)) if ids_d.ndim >= 2 else 1
                    t_buf: Tensor | None = None
                    for b0 in range(0, b_rows, b_step):
                        sub_b = ids_d[b0 : min(b_rows, b0 + b_step)] if ids_d.ndim >= 2 else ids_d
                        # forward_text_backbone_hidden_v80 already returns post-final_norm hidden states!
                        h_br = forward_text_backbone_hidden_v80(model, sub_b, max_batch_tokens=2048).reshape(
                            -1, d_model
                        )
                        if t_buf is None:
                            t_buf = torch.zeros((k_s, d_model), device=dev, dtype=h_br.dtype)
                        lo = b0 * seq_l if ids_d.ndim >= 2 else 0
                        t_buf = gather_aligned_tier_rows_v80(h_br, src_t, lo, lo + int(sub_b.numel()), t_buf)
                        del h_br
                    if t_buf is not None:
                        h_br_chunks.append(t_buf.detach())
                    del t_buf, ids_d
            cached_bridge_h_eval = torch.cat(h_br_chunks, dim=0)
            del h_br_chunks

        kw_l27 = (
            int(layer27_keep_width)
            if layer27_keep_width is not None
            else (17_792 if d_ff == 18_944 else _align_width_v80(int(round(0.90 * d_ff)), d_ff, align=4))
        )
        l27_shootout = run_layer27_matched_size_shootout_v80(
            model,
            last_cal,
            b_metric,
            u_pre_eval=eval_stats["cached_final_u_pre"],
            x_mlp_eval=last_eval.cached_x,
            h_teacher_eval=eval_stats["cached_final_h_norm"],
            h_bridge_eval=cached_bridge_h_eval,
            u_pre_mlp_eval=last_eval.cached_u_pre_mlp,
            eval_scored_mask=eval_stats["cached_final_scored_mask"],
            eval_problem_ids=eval_stats["cached_final_problem_ids"],
            keep_width=kw_l27,
            tier_weights=tw,
            tier_names=cal_stats["tier_names"],
            chunk_v=chunk_v,
        )
        del cached_bridge_h_eval
        whole_model_arms: dict[str, Any] = {}
        frontiers_by_cut: dict[str, Any] = {}
        swapped_tw = swap_reasoning_world_priority_v80(tw) if ("reasoning" in tw and "world" in tw) else tw
        eff_eps_map = (
            {str(k): float(v) for k, v in eps_protected.items()}
            if eps_protected is not None
            else {k: 0.15 for k in ("reasoning", "code", "scaffold") if k in sel_batches}
        )
        col_live_b = (
            int(cal_stats["estimated_collector_bytes"])
            + int(eval_stats["estimated_collector_bytes"])
            + (int(val_stats["estimated_collector_bytes"]) if val_stats is not None else 0)
        )
        bpe_m = int(refs[0].gate_proj.weight.element_size())
        v_tot = int(w_lm.shape[0])
        eval_mb_toks = max(max_microbatch_tokens_v80(eval_batches), max_microbatch_tokens_v80(sel_batches))
        max_tier_ev_toks = max(
            max((int(b.numel()) for b in eval_batches.values()), default=1),
            max((int(b.numel()) for b in sel_batches.values()), default=1),
        )
        cal_mb_toks = max_microbatch_tokens_v80(cal_batches)
        n_cal_tot = sum(min(int(b.numel()), max(1, int(max_cached_tokens_per_tier))) for b in cal_batches.values())
        for cut in cut_fractions:
            cf = float(cut)
            cut_label = _format_cut_label_v80(cf)
            kw_map = _plan_cut_widths_v80(refs, dense_total_bytes, dense_swiglu_bytes, cf)
            max_kw = max(kw_map.values())
            plan_comp_sw_b = sum(3 * d_model * kw * bpe_m for kw in kw_map.values())
            plan_comp_tot_b = dense_total_bytes - dense_swiglu_bytes + plan_comp_sw_b
            cut_cands: list[dict[str, Any]] = []
            arm_specs = (
                (f"unweighted_{cut_label}", "unweighted_activation_width", None, False, False),
                (f"priority_{cut_label}", "priority_width", tw, False, False),
                (f"priority_ridge_{cut_label}", "priority_width", tw, True, False),
                (f"neg_swapped_{cut_label}", "priority_width", swapped_tw, False, True),
            )
            for arm_name, w_mode, w_tw, use_dr, is_neg in arm_specs:
                peak_vram = estimate_compression_arm_peak_vram_v80(
                    dense_total_bytes=dense_total_bytes,
                    compressed_swiglu_bytes=plan_comp_sw_b,
                    collector_live_bytes=col_live_b,
                    d_model=d_model,
                    d_ff=d_ff,
                    max_keep_width=max_kw,
                    vocab_size=v_tot,
                    elem_bytes=bpe_m,
                    eval_mb_tokens=eval_mb_toks,
                    cal_mb_tokens=cal_mb_toks,
                    n_cal_tokens_total=n_cal_tot,
                    chunk_v=chunk_v,
                    use_dual_ridge=use_dr,
                    max_tier_eval_tokens=max_tier_ev_toks,
                )
                if max_vram_bytes is not None and peak_vram > int(max_vram_bytes):
                    whole_model_arms[arm_name] = {
                        "skipped_over_vram_budget": True,
                        "estimated_peak_vram_bytes": peak_vram,
                        "max_vram_bytes": int(max_vram_bytes),
                        "compressed_swiglu_bytes": plan_comp_sw_b,
                        "compressed_total_bytes": plan_comp_tot_b,
                    }
                    cand_entry: dict[str, Any] = {
                        "name": arm_name,
                        "bytes": plan_comp_tot_b,
                        "peak_vram_bytes": peak_vram,
                        "distortion_u": {t: 0.0 for t in sel_batches},
                        "is_negative_control": is_neg,
                    }
                else:
                    res_a = evaluate_whole_model_packed_swiglu_v80(
                        model,
                        cal_stats["layer_stats"],
                        eval_batches,
                        keep_widths_by_layer=kw_map,
                        mode=w_mode,
                        tier_weights=w_tw,
                        use_dual_ridge=use_dr,
                        cal_batches=cal_batches if use_dr else None,
                        cal_scored_masks=cal_scored_masks if use_dr else None,
                        eval_scored_masks=eval_scored_masks,
                        eval_problem_ids=eval_problem_ids,
                        max_cal_tokens_per_tier=max_cached_tokens_per_tier,
                        tier_names=cal_stats["tier_names"],
                        chunk_v=chunk_v,
                    )
                    res_a["estimated_peak_vram_bytes"] = peak_vram
                    whole_model_arms[arm_name] = res_a
                    sel_res = (
                        evaluate_whole_model_packed_swiglu_v80(
                            model,
                            cal_stats["layer_stats"],
                            val_batches,
                            keep_widths_by_layer=kw_map,
                            mode=w_mode,
                            tier_weights=w_tw,
                            use_dual_ridge=use_dr,
                            cal_batches=cal_batches if use_dr else None,
                            cal_scored_masks=cal_scored_masks if use_dr else None,
                            eval_scored_masks=val_scored_masks,
                            eval_problem_ids=val_problem_ids,
                            max_cal_tokens_per_tier=max_cached_tokens_per_tier,
                            tier_names=cal_stats["tier_names"],
                            chunk_v=chunk_v,
                        )
                        if val_batches is not None
                        else res_a
                    )
                    cand_entry = {
                        "name": arm_name,
                        "bytes": int(sel_res["compressed_total_bytes"]),
                        "peak_vram_bytes": peak_vram,
                        "distortion_u": {t: sel_res["per_tier"][t]["kl_p_qp"] for t in sel_res["per_tier"]},
                        "is_negative_control": is_neg,
                    }
                if candidate_task_lcbs is not None and arm_name in candidate_task_lcbs:
                    cand_entry["task_lcb"] = dict(candidate_task_lcbs[arm_name])
                cut_cands.append(cand_entry)
            non_neg_b = [int(c["bytes"]) for c in cut_cands if not c["is_negative_control"]]
            cut_budget = max(non_neg_b) if non_neg_b else 0
            f_cut = (
                solve_epsilon_robust_frontier_v80(
                    cut_cands,
                    byte_budget=cut_budget,
                    eps_protected=eff_eps_map,
                    max_vram_bytes=max_vram_bytes,
                    min_task_lcb=min_task_lcb,
                )
                if eff_eps_map
                else {"feasible": False, "reason": "no_protected_tiers_in_eval"}
            )
            f_cut["cut_fraction"] = cf
            f_cut["frontier_fit_split"] = "validation" if val_batches is not None else "evaluation_fallback"
            frontiers_by_cut[cut_label] = f_cut

        c0_map = _plan_cut_widths_v80(refs, dense_total_bytes, dense_swiglu_bytes, float(cut_fractions[0]))
        c0_sw_b = sum(3 * d_model * kw * bpe_m for kw in c0_map.values())
        c0_ridge_peak = estimate_compression_arm_peak_vram_v80(
            dense_total_bytes=dense_total_bytes,
            compressed_swiglu_bytes=c0_sw_b,
            collector_live_bytes=col_live_b,
            d_model=d_model,
            d_ff=d_ff,
            max_keep_width=max(c0_map.values()),
            vocab_size=v_tot,
            elem_bytes=bpe_m,
            eval_mb_tokens=eval_mb_toks,
            cal_mb_tokens=cal_mb_toks,
            n_cal_tokens_total=n_cal_tot,
            chunk_v=chunk_v,
            use_dual_ridge=True,
            max_tier_eval_tokens=max_tier_ev_toks,
            include_bridge_stream=bridge_context_factory is not None,
        )
        if max_vram_bytes is not None and c0_ridge_peak > int(max_vram_bytes):
            crossing: dict[str, Any] = {
                "bridge_evaluated": False,
                "status": "skipped_over_vram_budget",
                "estimated_peak_vram_bytes": c0_ridge_peak,
                "max_vram_bytes": int(max_vram_bytes),
            }
        else:
            crossing = run_2x2_bridge_compression_crossing_v80(
                model,
                cal_stats["layer_stats"],
                eval_batches,
                keep_widths_by_layer=c0_map,
                mode="priority_width",
                tier_weights=tw,
                use_dual_ridge=True,
                cal_batches=cal_batches,
                cal_scored_masks=cal_scored_masks,
                eval_scored_masks=eval_scored_masks,
                eval_problem_ids=eval_problem_ids,
                max_cal_tokens_per_tier=max_cached_tokens_per_tier,
                bridge_context_factory=bridge_context_factory,
                chunk_v=chunk_v,
            )
        first_cut_key = _format_cut_label_v80(float(cut_fractions[0]))
        track1 = {
            "layer27_matched_size_shootout": l27_shootout,
            "whole_model_packed_arms": whole_model_arms,
            "bridge_2x2_crossing": crossing,
            "epsilon_robust_frontier": frontiers_by_cut[first_cut_key],
            "frontiers_by_cut": frontiers_by_cut,
        }
        report["track1_priority_compression"] = track1
        if on_stage_complete is not None:
            on_stage_complete("track1_priority_compression", track1)

    # Track 2: Dense -> Chord Residual MoE
    if mode in ("both", "moe"):
        track2 = run_track2_residual_moe_v80(
            model,
            refs,
            cal_stats,
            sel_stats,
            eval_stats,
            eval_batches,
            val_separated=val_batches is not None,
            dense_total_bytes=dense_total_bytes,
            dense_swiglu_bytes=dense_swiglu_bytes,
            moe_w_shared=moe_w_shared,
            moe_n_experts=moe_n_experts,
            moe_k_active=moe_k_active,
            moe_bg_ranks=moe_bg_ranks,
            eval_scored_masks=eval_scored_masks,
            eval_problem_ids=eval_problem_ids,
            bridge_context_factory=bridge_context_factory,
            chunk_v=chunk_v,
        )
        report["track2_residual_moe"] = track2
        if on_stage_complete is not None:
            on_stage_complete("track2_residual_moe", track2)

    return report
