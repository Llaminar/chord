# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Whole-model packed SwiGLU evaluation, 2x2 bridge crossing & ε-robust discrete frontier."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.swiglu_subcircuit.packed_modules import solve_epsilon_robust_frontier_v80
from chord_v80.swiglu_subcircuit.priority_primitives import (
    build_packed_width_swiglu_v80,
    fit_dual_ridge_down_compensation_v80,
    select_width_channels_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import (
    LayerSwiGLUStatsV80,
    SwiGLULayerRefV80,
    aggregate_kl_token_metrics_v80,
    compute_signed_bridge_interaction_v80,
    compute_signed_bridge_token_metrics_v80,
    extract_swiglu_layers_v80,
    forward_text_backbone_hidden_v80,
)
from chord_v80.swiglu_subcircuit.spectral_diagnostics import (
    extract_bool_v80,
    extract_bools_v80,
    extract_scalars_f64_v80,
    gather_aligned_tier_rows_v80,
    select_tier_source_indices_v80,
)

__all__ = [
    "evaluate_whole_model_packed_swiglu_v80",
    "run_2x2_bridge_compression_crossing_v80",
    "solve_epsilon_robust_frontier_v80",
]


class _EarlyLayerInputCapture(Exception):
    """Control-flow sentinel to stop backbone forward immediately after target MLP pre-hook."""


@torch.no_grad()
def _capture_teacher_mlp_outputs_v80(
    bb: Any,
    refs: Sequence[SwiGLULayerRefV80],
    cal_batches: Mapping[str, Tensor],
    *,
    src_idx_by_tier: Mapping[str, Tensor],
    max_batch_tokens: int,
    device: torch.device,
) -> dict[int, Tensor]:
    """Capture true unmodified dense teacher MLP outputs aligned 1-to-1 with ``src_idx_by_tier``."""
    bufs: dict[int, list[Tensor]] = {r.layer_idx: [] for r in refs}
    t_bufs: dict[int, Tensor | None] = {r.layer_idx: None for r in refs}
    cur_src: list[Tensor] = []
    cur_span: list[tuple[int, int]] = [(0, 0)]
    hooks: list[Any] = []

    def _make_hook(li: int, d_m: int) -> Any:
        def _hk(_mod: nn.Module, _inp: tuple[Tensor, ...], out: Tensor) -> None:
            flat = out.detach().reshape(-1, d_m)
            lo, hi = cur_span[0]
            if t_bufs[li] is None:
                t_bufs[li] = torch.zeros((int(cur_src[0].numel()), d_m), device=device, dtype=flat.dtype)
            t_bufs[li] = gather_aligned_tier_rows_v80(flat, cur_src[0], lo, hi, t_bufs[li])

        return _hk

    try:
        for r in refs:
            hooks.append(r.mlp_module.register_forward_hook(_make_hook(r.layer_idx, r.d_model)))
        for t_name, ids in cal_batches.items():
            ids_d = ids.to(device=device)
            cur_src[:] = [src_idx_by_tier[t_name]]
            for r in refs:
                t_bufs[r.layer_idx] = None
            b_rows = int(ids_d.shape[0]) if ids_d.ndim >= 2 else 1
            seq_l = int(ids_d.shape[1]) if ids_d.ndim >= 2 else int(ids_d.numel())
            b_step = max(1, int(max_batch_tokens) // max(1, seq_l)) if ids_d.ndim >= 2 else 1
            for b0 in range(0, b_rows, b_step):
                sub_b = ids_d[b0 : min(b_rows, b0 + b_step)] if ids_d.ndim >= 2 else ids_d
                lo = b0 * seq_l if ids_d.ndim >= 2 else 0
                cur_span[0] = (lo, lo + int(sub_b.numel()))
                _ = forward_text_backbone_hidden_v80(bb, sub_b, max_batch_tokens=max_batch_tokens)
            for r in refs:
                tb = t_bufs[r.layer_idx]
                if tb is not None:
                    bufs[r.layer_idx].append(tb)
                t_bufs[r.layer_idx] = None
    finally:
        for h in hooks:
            h.remove()
    return {li: torch.cat(chunks, dim=0) for li, chunks in bufs.items()}


@torch.no_grad()
def _capture_student_mlp_inputs_v80(
    bb: Any,
    ref: SwiGLULayerRefV80,
    cal_batches: Mapping[str, Tensor],
    *,
    src_idx_by_tier: Mapping[str, Tensor],
    sc_sel_by_tier: Mapping[str, Tensor | None],
    tier_weights: Mapping[str, float] | None,
    max_batch_tokens: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Capture actual student MLP inputs aligned 1-to-1 with ``src_idx_by_tier`` (micro-batched!)."""
    xs: list[Tensor] = []
    ws: list[Tensor] = []
    captured: list[Tensor] = []

    def _pre_hook(_mod: nn.Module, inp: tuple[Tensor, ...]) -> None:
        captured.append(inp[0].detach().reshape(-1, ref.d_model))
        raise _EarlyLayerInputCapture

    hook = ref.mlp_module.register_forward_pre_hook(_pre_hook)
    try:
        for t_name, ids in cal_batches.items():
            ids_d = ids.to(device=device)
            src_t = src_idx_by_tier[t_name]
            k_s = int(src_t.numel())
            t_buf: Tensor | None = None
            b_rows = int(ids_d.shape[0]) if ids_d.ndim >= 2 else 1
            seq_l = int(ids_d.shape[1]) if ids_d.ndim >= 2 else int(ids_d.numel())
            b_step = max(1, int(max_batch_tokens) // max(1, seq_l)) if ids_d.ndim >= 2 else 1
            for b0 in range(0, b_rows, b_step):
                sub_b = ids_d[b0 : min(b_rows, b0 + b_step)] if ids_d.ndim >= 2 else ids_d
                lo = b0 * seq_l if ids_d.ndim >= 2 else 0
                captured.clear()
                try:
                    _ = forward_text_backbone_hidden_v80(bb, sub_b, max_batch_tokens=max_batch_tokens)
                except _EarlyLayerInputCapture:
                    pass
                if not captured:
                    raise RuntimeError(f"Failed to capture student MLP input at layer {ref.layer_idx} for {t_name!r}")
                if t_buf is None:
                    t_buf = torch.zeros((k_s, ref.d_model), device=device, dtype=captured[0].dtype)
                t_buf = gather_aligned_tier_rows_v80(captured[0], src_t, lo, lo + int(sub_b.numel()), t_buf)
            if t_buf is not None:
                xs.append(t_buf)
            wt = max(0.0, float(tier_weights.get(t_name, 1.0))) if tier_weights is not None else 1.0
            w_t = torch.full((k_s,), wt, device=device, dtype=torch.float64)
            sc_sel = sc_sel_by_tier.get(t_name)
            if sc_sel is not None:
                w_t = w_t * sc_sel.to(torch.float64)
            ws.append(w_t)
    finally:
        hook.remove()
    return torch.cat(xs, dim=0), torch.cat(ws, dim=0)


def sample_weights_from_cached_tiers_v80(
    cached_tier_idx: Tensor,
    tier_names: Sequence[str],
    tier_weights: Mapping[str, float] | None,
) -> Tensor:
    """Build per-token FP64 sample weights aligned to ``cached_tier_idx``."""
    dev = cached_tier_idx.device
    w_vec = torch.ones((int(cached_tier_idx.shape[0]),), device=dev, dtype=torch.float64)
    if tier_weights is None or not tier_names:
        return w_vec
    for idx, t_name in enumerate(tier_names):
        wt = max(0.0, float(tier_weights.get(t_name, 1.0)))
        w_vec = torch.where(cached_tier_idx == idx, torch.full_like(w_vec, wt), w_vec)
    return w_vec


_KL_REPORT_KEYS_V80: tuple[str, ...] = (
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


@torch.no_grad()
def evaluate_whole_model_packed_swiglu_v80(
    model: nn.Module,
    layer_stats_map: Mapping[int, LayerSwiGLUStatsV80],
    eval_batches: Mapping[str, Tensor],
    *,
    keep_widths_by_layer: Mapping[int, int],
    mode: str = "priority_width",
    tier_weights: Mapping[str, float] | None = None,
    use_dual_ridge: bool = False,
    ridge_mu: float = 1.0e-2,
    cal_batches: Mapping[str, Tensor] | None = None,
    cal_scored_masks: Mapping[str, Tensor] | None = None,
    eval_scored_masks: Mapping[str, Tensor] | None = None,
    eval_problem_ids: Mapping[str, Tensor] | None = None,
    max_cal_tokens_per_tier: int = 64,
    max_batch_tokens: int = 2048,
    tier_names: Sequence[str] | None = None,
    chunk_v: int = 1024,
    teacher_hidden_by_tier: Mapping[str, Tensor] | None = None,
    bridge_hidden_by_tier: Mapping[str, Tensor] | None = None,
    bridge_context_factory: Callable[[], AbstractContextManager[Any]] | None = None,
) -> dict[str, Any]:
    """Physically pack smaller SwiGLU modules across all layers, stream-evaluate & restore cleanly.

    Never materializes full-dataset teacher/student hidden streams simultaneously (bounded 7B VRAM)
    and always fits sequential Dual Ridge against genuine unmodified teacher-state outputs.
    """
    bb, refs = extract_swiglu_layers_v80(model)
    dev = next(model.parameters()).device
    w_lm = bb.lm_head.weight.detach().to(device=dev)
    d_m = refs[0].d_model
    dense_total_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
    dense_swiglu_bytes = sum(
        sum(int(p.numel()) * int(p.element_size()) for p in r.mlp_module.parameters()) for r in refs
    )

    # Align exact source-row indices across cached teacher outputs and student sequential capture!
    teacher_cal_y: dict[int, Tensor] | None = None
    src_idx_by_tier: dict[str, Tensor] = {}
    sc_sel_by_tier: dict[str, Tensor | None] = {}
    if use_dual_ridge and cal_batches is not None:
        for t_name, ids in cal_batches.items():
            sc_m = cal_scored_masks[t_name] if (cal_scored_masks is not None and t_name in cal_scored_masks) else None
            src_t, sc_t = select_tier_source_indices_v80(ids, sc_m, max_cal_tokens_per_tier, dev)
            src_idx_by_tier[t_name] = src_t
            sc_sel_by_tier[t_name] = sc_t
        cal_keys = list(cal_batches.keys())
        comp_refs = [r for r in refs if int(keep_widths_by_layer.get(r.layer_idx, r.d_ff)) < r.d_ff]
        eq_flags: list[Tensor] = []
        shape_ok = bool(comp_refs)
        for r in comp_refs:
            st_src = layer_stats_map[r.layer_idx].cached_source_flat_idx_by_tier
            if list(st_src.keys()) != cal_keys or any(st_src[t].shape != src_idx_by_tier[t].shape for t in cal_keys):
                shape_ok = False
                break
            for t in cal_keys:
                eq_flags.append((st_src[t].to(device=dev) == src_idx_by_tier[t]).all())
        aligned = shape_ok and (not eq_flags or extract_bool_v80(torch.stack(eq_flags).all()))
        if not aligned:
            teacher_cal_y = _capture_teacher_mlp_outputs_v80(
                bb,
                refs,
                cal_batches,
                src_idx_by_tier=src_idx_by_tier,
                max_batch_tokens=max_batch_tokens,
                device=dev,
            )

    orig_mlps: dict[int, nn.Module] = {}
    packed_mlps: dict[int, nn.Module] = {}
    packed_swiglu_matrix_bytes = 0
    packed_swiglu_serialized_bytes = 0
    ridge_checks: list[tuple[int, Tensor]] = []
    dual_ridge_mode = "disabled"
    if use_dual_ridge:
        dual_ridge_mode = "sequential_student_state" if cal_batches is not None else "teacher_cached_fallback"

    try:
        for ref in refs:
            li = ref.layer_idx
            kw = int(keep_widths_by_layer.get(li, ref.d_ff))
            if kw < ref.d_ff:
                st = layer_stats_map[li]
                kept_idx, _ = select_width_channels_v80(
                    ref.gate_proj.weight.detach(),
                    ref.up_proj.weight.detach(),
                    ref.down_proj.weight.detach(),
                    kw,
                    mode=mode,
                    neuron_energy_by_tier=st.neuron_energy_by_tier,
                    tier_weights=tier_weights,
                )
                delta_d = None
                if use_dual_ridge:
                    dt_l = ref.gate_proj.weight.dtype
                    if cal_batches is not None:
                        x_c, sw_c = _capture_student_mlp_inputs_v80(
                            bb,
                            ref,
                            cal_batches,
                            src_idx_by_tier=src_idx_by_tier,
                            sc_sel_by_tier=sc_sel_by_tier,
                            tier_weights=tier_weights,
                            max_batch_tokens=max_batch_tokens,
                            device=dev,
                        )
                        x_c = x_c.to(device=dev, dtype=dt_l)
                        y_src = teacher_cal_y.pop(li) if teacher_cal_y is not None else st.cached_y
                        y_c = y_src.to(device=dev, dtype=dt_l)
                    else:
                        x_c = st.cached_x.to(device=dev, dtype=dt_l)
                        y_c = st.cached_y.to(device=dev, dtype=dt_l)
                        t_list = list(tier_names) if tier_names is not None else list(st.neuron_energy_by_tier.keys())
                        sw_c = sample_weights_from_cached_tiers_v80(st.cached_tier_idx, t_list, tier_weights)
                        if st.cached_scored_mask is not None:
                            sw_c = sw_c * st.cached_scored_mask.to(device=dev, dtype=torch.float64)
                    mod_tmp = build_packed_width_swiglu_v80(ref.gate_proj, ref.up_proj, ref.down_proj, kept_idx)
                    a_k = F.silu(mod_tmp.gate_proj(x_c)) * mod_tmp.up_proj(x_c)
                    cand_delta, solve_ok = fit_dual_ridge_down_compensation_v80(
                        a_k,
                        y_c.to(torch.float64) - mod_tmp.down_proj(a_k).to(torch.float64),
                        ridge_mu=ridge_mu,
                        sample_weights=sw_c,
                    )
                    del mod_tmp, a_k, x_c, y_c
                    delta_d = torch.where(solve_ok, cand_delta, torch.zeros_like(cand_delta))
                    del cand_delta
                    ridge_checks.append((li, solve_ok))
                packed = build_packed_width_swiglu_v80(
                    ref.gate_proj, ref.up_proj, ref.down_proj, kept_idx, delta_down=delta_d
                )
                del delta_d
                orig_mlps[li] = ref.mlp_module
                packed_mlps[li] = packed
                ref.layer_module.mlp = packed
                packed_swiglu_matrix_bytes += packed.matrix_payload_bytes()
                packed_swiglu_serialized_bytes += packed.serialized_payload_bytes()
            else:
                l_b = sum(int(p.numel()) * int(p.element_size()) for p in ref.mlp_module.parameters())
                packed_swiglu_matrix_bytes += l_b
                packed_swiglu_serialized_bytes += l_b

        def _swap(mods: Mapping[int, nn.Module]) -> None:
            for m_li, m_mod in mods.items():
                refs[m_li].layer_module.mlp = m_mod

        compressed_total_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
        tier_order = list(eval_batches.keys())
        kl_ts_all: list[Tensor] = []
        for t_name in tier_order:
            ids_dev = eval_batches[t_name].to(device=dev)
            b_rows = int(ids_dev.shape[0]) if ids_dev.ndim >= 2 else 1
            seq_l = int(ids_dev.shape[1]) if ids_dev.ndim >= 2 else int(ids_dev.numel())
            b_step = max(1, int(max_batch_tokens) // max(1, seq_l)) if ids_dev.ndim >= 2 else 1
            parts: list[list[Tensor]] = [[] for _ in range(8)]
            tok_off = 0
            for b0 in range(0, b_rows, b_step):
                sub_ids = ids_dev[b0 : min(b_rows, b0 + b_step)] if ids_dev.ndim >= 2 else ids_dev
                n_sub = int(sub_ids.numel())
                if teacher_hidden_by_tier is not None:
                    h_tf = teacher_hidden_by_tier[t_name][tok_off : tok_off + n_sub].to(device=dev)
                else:
                    _swap(orig_mlps)
                    h_tf = forward_text_backbone_hidden_v80(bb, sub_ids, max_batch_tokens=max_batch_tokens).reshape(
                        -1, d_m
                    )
                    _swap(packed_mlps)
                if bridge_hidden_by_tier is not None:
                    h_af = bridge_hidden_by_tier[t_name][tok_off : tok_off + n_sub].to(device=dev)
                elif bridge_context_factory is not None:
                    _swap(orig_mlps)
                    with bridge_context_factory():
                        h_af = forward_text_backbone_hidden_v80(bb, sub_ids, max_batch_tokens=max_batch_tokens).reshape(
                            -1, d_m
                        )
                    _swap(packed_mlps)
                else:
                    h_af = h_tf
                with bridge_context_factory() if bridge_context_factory is not None else nullcontext():
                    h_cf = forward_text_backbone_hidden_v80(bb, sub_ids, max_batch_tokens=max_batch_tokens).reshape(
                        -1, d_m
                    )
                blk = compute_signed_bridge_token_metrics_v80(h_tf, h_af, h_cf, w_lm, chunk_v=chunk_v)
                for pi in range(8):
                    parts[pi].append(blk[pi])
                tok_off += n_sub
                del h_tf, h_af, h_cf

            sc_t = (
                eval_scored_masks[t_name].reshape(-1).to(device=dev, dtype=torch.bool)
                if (eval_scored_masks is not None and t_name in eval_scored_masks)
                else None
            )
            pid_t = (
                eval_problem_ids[t_name].reshape(-1).to(device=dev, dtype=torch.int64)
                if (eval_problem_ids is not None and t_name in eval_problem_ids)
                else None
            )
            cat_p = tuple(torch.cat(p, dim=0) for p in parts)
            del parts
            kl_m = aggregate_kl_token_metrics_v80(
                (cat_p[0], cat_p[1], cat_p[2], cat_p[3], cat_p[4], cat_p[5], cat_p[6], cat_p[7]),
                scored_mask=sc_t,
                problem_ids=pid_t,
            )
            del cat_p, sc_t, pid_t
            for k in _KL_REPORT_KEYS_V80:
                kl_ts_all.append(kl_m[k])
            del kl_m
        all_vals = extract_scalars_f64_v80(kl_ts_all)
        n_k = len(_KL_REPORT_KEYS_V80)
        per_tier: dict[str, dict[str, float]] = {
            t_name: {k: all_vals[ti * n_k + ki] for ki, k in enumerate(_KL_REPORT_KEYS_V80)}
            for ti, t_name in enumerate(tier_order)
        }
        ridge_oks = extract_bools_v80([ok_t for _, ok_t in ridge_checks])
        failed_ridge_layers = [li for (li, _), ok_b in zip(ridge_checks, ridge_oks, strict=True) if not ok_b]
    finally:
        for li, orig in orig_mlps.items():
            refs[li].layer_module.mlp = orig

    return {
        "mode": mode,
        "use_dual_ridge": bool(use_dual_ridge),
        "dual_ridge_mode": dual_ridge_mode,
        "dual_ridge_failed_layers": failed_ridge_layers,
        "dense_total_bytes": dense_total_bytes,
        "compressed_total_bytes": compressed_total_bytes,
        "dense_swiglu_bytes": dense_swiglu_bytes,
        "compressed_swiglu_bytes": packed_swiglu_matrix_bytes,
        "compressed_swiglu_serialized_bytes": packed_swiglu_serialized_bytes,
        "total_byte_reduction_frac": float(dense_total_bytes - compressed_total_bytes)
        / float(max(1, dense_total_bytes)),
        "per_tier": per_tier,
    }


@torch.no_grad()
def run_2x2_bridge_compression_crossing_v80(
    model: nn.Module,
    layer_stats_map: Mapping[int, LayerSwiGLUStatsV80],
    eval_batches: Mapping[str, Tensor],
    *,
    keep_widths_by_layer: Mapping[int, int],
    mode: str = "priority_width",
    tier_weights: Mapping[str, float] | None = None,
    use_dual_ridge: bool = False,
    cal_batches: Mapping[str, Tensor] | None = None,
    cal_scored_masks: Mapping[str, Tensor] | None = None,
    eval_scored_masks: Mapping[str, Tensor] | None = None,
    eval_problem_ids: Mapping[str, Tensor] | None = None,
    max_cal_tokens_per_tier: int = 64,
    bridge_context_factory: Callable[[], AbstractContextManager[Any]] | None = None,
    chunk_v: int = 1024,
    max_batch_tokens: int = 2048,
) -> dict[str, Any]:
    """Run mandatory ``2x2`` `(Dense vs A7) x (Uncompressed vs Compressed)` crossing (`T, T_c, A, A_c`).

    Streams all 4 arms micro-batch by micro-batch without holding full-dataset hidden streams in VRAM.
    """
    arm_tc = evaluate_whole_model_packed_swiglu_v80(
        model,
        layer_stats_map,
        eval_batches,
        keep_widths_by_layer=keep_widths_by_layer,
        mode=mode,
        tier_weights=tier_weights,
        use_dual_ridge=use_dual_ridge,
        cal_batches=cal_batches,
        cal_scored_masks=cal_scored_masks,
        eval_scored_masks=eval_scored_masks,
        eval_problem_ids=eval_problem_ids,
        max_cal_tokens_per_tier=max_cal_tokens_per_tier,
        max_batch_tokens=max_batch_tokens,
        chunk_v=chunk_v,
    )
    if bridge_context_factory is None:
        return {
            "bridge_evaluated": False,
            "status": "not_evaluated_no_bridge_context",
            "arm_A_kl": None,
            "arm_Tc": arm_tc,
            "arm_Ac": None,
            "bridge_interaction_I": None,
        }

    arm_ac = evaluate_whole_model_packed_swiglu_v80(
        model,
        layer_stats_map,
        eval_batches,
        keep_widths_by_layer=keep_widths_by_layer,
        mode=mode,
        tier_weights=tier_weights,
        use_dual_ridge=use_dual_ridge,
        cal_batches=cal_batches,
        cal_scored_masks=cal_scored_masks,
        eval_scored_masks=eval_scored_masks,
        eval_problem_ids=eval_problem_ids,
        max_cal_tokens_per_tier=max_cal_tokens_per_tier,
        max_batch_tokens=max_batch_tokens,
        chunk_v=chunk_v,
        bridge_context_factory=bridge_context_factory,
    )
    arm_a_kl = {t_name: arm_ac["per_tier"][t_name]["kl_p_q"] for t_name in eval_batches}
    interaction_by_tier = {
        t_name: (arm_ac["per_tier"][t_name]["kl_p_qp"] - arm_a_kl[t_name]) - arm_tc["per_tier"][t_name]["kl_p_qp"]
        for t_name in eval_batches
    }
    return {
        "bridge_evaluated": True,
        "status": "evaluated",
        "arm_A_kl": arm_a_kl,
        "arm_Tc": arm_tc,
        "arm_Ac": arm_ac,
        "bridge_interaction_I": interaction_by_tier,
    }


@torch.no_grad()
def evaluate_paired_world_controls_v80(
    model: nn.Module,
    w_lm: Tensor,
    paired_world_batches: Mapping[str, Tensor],
    *,
    paired_world_scored_masks: Mapping[str, Tensor] | None = None,
    chunk_v: int = 1024,
) -> dict[str, Any]:
    """Evaluate all 4 paired world-knowledge control arms with scored masks & ZERO duplicate norm."""
    d_model = int(w_lm.shape[1])
    h_by_arm: dict[str, Tensor] = {}
    arm_names = list(paired_world_batches.keys())
    norm_ts: list[Tensor] = []
    scored_ts: list[Tensor] = []
    m_tots: list[int] = []
    for arm_name in arm_names:
        ids = paired_world_batches[arm_name]
        h = forward_text_backbone_hidden_v80(model, ids).reshape(-1, d_model)
        h_by_arm[str(arm_name)] = h
        m_tot = int(h.shape[0])
        m_tots.append(m_tot)
        if paired_world_scored_masks is not None and arm_name in paired_world_scored_masks:
            sc = paired_world_scored_masks[arm_name].reshape(-1).to(device=h.device, dtype=torch.float64)
            n_sc = sc.sum()
            scored_ts.append(n_sc)
            norm_ts.append((h.to(torch.float64).norm(dim=-1) * sc).sum() / n_sc.clamp_min(1.0))
        else:
            scored_ts.append(torch.full((), float(m_tot), device=h.device, dtype=torch.float64))
            norm_ts.append(h.to(torch.float64).norm(dim=-1).mean())
    kl_arm_names: list[str] = []
    kl_ts: list[Tensor] = []
    if "closed_book" in h_by_arm:
        h_cb = h_by_arm["closed_book"]
        sc_cb = (
            paired_world_scored_masks["closed_book"].reshape(-1).to(device=h_cb.device, dtype=torch.bool)
            if (paired_world_scored_masks is not None and "closed_book" in paired_world_scored_masks)
            else None
        )
        for arm_name in arm_names:
            if arm_name == "closed_book":
                continue
            h_arm = h_by_arm[str(arm_name)]
            m_use = min(int(h_cb.shape[0]), int(h_arm.shape[0]))
            if m_use >= 1:
                sc_arm = (
                    paired_world_scored_masks[arm_name].reshape(-1).to(device=h_arm.device, dtype=torch.bool)
                    if (paired_world_scored_masks is not None and arm_name in paired_world_scored_masks)
                    else None
                )
                sc_pair: Tensor | None = (
                    (sc_cb[:m_use] & sc_arm[:m_use])
                    if (sc_cb is not None and sc_arm is not None)
                    else (sc_cb[:m_use] if sc_cb is not None else (sc_arm[:m_use] if sc_arm is not None else None))
                )
                kl_d = compute_signed_bridge_interaction_v80(
                    h_cb[:m_use], h_cb[:m_use], h_arm[:m_use], w_lm, chunk_v=chunk_v, scored_mask=sc_pair
                )
                kl_arm_names.append(str(arm_name))
                kl_ts.append(kl_d["kl_p_qp"])
    all_vals = extract_scalars_f64_v80((*scored_ts, *norm_ts, *kl_ts))
    n_a = len(arm_names)
    arm_summary = {
        str(arm_names[i]): {
            "n_tokens": m_tots[i],
            "n_scored_tokens": int(round(all_vals[i])),
            "mean_hidden_l2": all_vals[n_a + i],
        }
        for i in range(n_a)
    }
    kl_vs_closed_book = {kl_arm_names[i]: all_vals[2 * n_a + i] for i in range(len(kl_arm_names))}
    return {"evaluated": bool(arm_summary), "arms": arm_summary, "kl_closed_book_to_arm": kl_vs_closed_book}
