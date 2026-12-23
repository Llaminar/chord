# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""L4-safe bounded-lifetime streaming fit for M_80, Widen-A, T2_direct, T2_C5, C1 & C2.

Enforces strict single-arm / single-layer object lifetimes (NO persistent ``base_mlps`` copy
alongside widened, direct, or C5 arms; at most 1 full model + <= 2 single-layer staging slots alive
at any moment), snapshots & restores ALL mutable model buffers in ``finally``, isolates packed
documents via 4D causal attention masks, checks every solver's ``ok & isfinite`` before installing,
and deploys & prices the exact fitted C2 joint intervention.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
from chord_v80.neural_upscaling.modules import (
    CanonicalPackedSwiGLUV80,
    SharedOutputDictionaryV80,
    TemporalLagUpscalerV80,
    build_canonical_packed_from_mlp_v80,
    build_paired_from_mlp_v80,
    widen_swiglu_exact_v80,
)
from chord_v80.neural_upscaling.solvers import (
    fit_push_through_down_ridge_v80,
    fit_shared_dictionary_c1_v80,
    fit_temporal_lag_c2_v80,
)
from chord_v80.neural_upscaling.streaming_helpers import (
    STEP_FRACTIONS_V80,
    VALID_STAGES_V80,
    _advance_layers_v80,
    _capture_single_layer_mlp_in_v80,
    _derive_feature_terminal_atoms_v80,
    _expand_per_seq_to_scored_rows,
    _extract_backbone_hidden_v80,
    _extract_rms_params_v80,
    _greedy_agreement_tiled_v80,
    _LayerResidualWrapperV80,
    _rank_swiglu_channels_v80,
    _select_best_step_fraction_v80,
    _validate_or_build_scored_indices_v80,
    _validate_step_fractions_v80,
    collect_scored_hidden_states_v80,
    resolve_stage_layers_v80,
)
from chord_v80.neural_upscaling.terminal_fisher import fit_terminal_fisher_32atoms_v80

__all__ = [
    "STEP_FRACTIONS_V80",
    "VALID_STAGES_V80",
    "collect_scored_hidden_states_v80",
    "resolve_stage_layers_v80",
    "stream_fit_stage_arms_v80",
]

# Re-exported internal helpers for direct test imports
_REEXPORTED_HELPERS = (
    _expand_per_seq_to_scored_rows,
    _extract_backbone_hidden_v80,
    _validate_step_fractions_v80,
)


@torch.no_grad()
def stream_fit_stage_arms_v80(
    model: nn.Module,
    batches: Mapping[str, Mapping[str, Tensor]],
    *,
    stage: str = "layer27",
    layer_base_widths: Mapping[int, int],
    layer_inc_widths: Mapping[int, int],
    lambda_scale: float = 1e-3,
    vocab_tile: int = 1024,
    c1_rank: int = 8,
    c2_lag_width: int = 8,
    n_terminal_atoms: int = 32,
    use_cuda_graph: bool = True,
    monitor: Any | None = None,
) -> dict[str, Any]:
    """Stream 1 arm at a time with bounded lifetimes to fit M_80, Widen-A, T2_direct, T2_C5, C1 & C2.

    Guarantees:
    - Original dense MLPs + ALL mutable buffers are restored bit-for-bit in ``try/finally``.
    - No persistent ``base_mlps`` copy coexists with widened, ``T2_direct``, or ``T2_C5`` arms.
    - Failed or non-finite fits (direct, C5, C1, C2, terminal Fisher) are rejected before installation.
    """
    uw = unwrap_text_backbone_v80(model)
    n_layers = len(uw.decoder_layers)
    target_layers = resolve_stage_layers_v80(stage, n_layers)
    lm_head_w = uw.lm_head.weight.detach()
    rms_w, rms_eps = _extract_rms_params_v80(uw.final_norm)
    d_model = int(lm_head_w.shape[1])
    v_sz = int(lm_head_w.shape[0])
    eff_v_tile = min(int(vocab_tile), max(1, v_sz - 1)) if v_sz > 1 else 1
    model_dev = lm_head_w.device

    # Validate explicit per-layer base & incremental widths BEFORE touching any module!
    orig_mlps: dict[int, nn.Module] = {}
    orig_d_ffs: dict[int, int] = {}
    for l_idx in target_layers:
        mlp = uw.decoder_layers[l_idx].mlp
        d_ff_l = int(mlp.gate_proj.weight.shape[0])
        b_w = layer_base_widths[l_idx]
        i_w = layer_inc_widths[l_idx]
        if isinstance(b_w, bool) or not isinstance(b_w, int) or b_w <= 0:
            raise ValueError(f"layer_base_widths[{l_idx}] must be a positive int, got {b_w!r}")
        if isinstance(i_w, bool) or not isinstance(i_w, int) or i_w < 0 or (i_w % 2 != 0):
            raise ValueError(f"layer_inc_widths[{l_idx}] must be a nonnegative even int, got {i_w!r}")
        if b_w + i_w > d_ff_l:
            raise ValueError(f"Layer {l_idx} width {b_w}+{i_w} exceeds d_ff={d_ff_l}")
        orig_mlps[l_idx] = mlp
        orig_d_ffs[l_idx] = d_ff_l

    # Snapshot ALL registered buffer bindings AND tensor values for exact rollback (including reassignment — F22!)
    buf_snapshots: list[tuple[nn.Module, str, Tensor, Tensor]] = [
        (mod, b_name, buf, buf.detach().clone())
        for _, mod in model.named_modules()
        for b_name, buf in mod._buffers.items()
        if isinstance(buf, Tensor)
    ]
    cal_batch = _validate_or_build_scored_indices_v80(batches["calibration"])
    val_batch = _validate_or_build_scored_indices_v80(batches["validation"])
    eval_batch = _validate_or_build_scored_indices_v80(batches["evaluation"])
    offload_orig_to_cpu = model_dev.type == "cuda"
    mlp_dtype = orig_mlps[target_layers[0]].down_proj.weight.dtype
    mlp_elem_bytes = orig_mlps[target_layers[0]].down_proj.weight.element_size()

    def _stage_orig_on_dev(l_idx: int) -> nn.Module:
        m = orig_mlps[l_idx]
        return m.to(model_dev) if offload_orig_to_cpu else m

    def _release_orig_from_dev(l_idx: int) -> None:
        if offload_orig_to_cpu:
            orig_mlps[l_idx].to("cpu")

    layer_rankings: dict[int, Tensor] = {}

    def _build_base_layer(l_idx: int) -> CanonicalPackedSwiGLUV80:
        src = _stage_orig_on_dev(l_idx)
        mod = build_canonical_packed_from_mlp_v80(src, layer_rankings[l_idx][: layer_base_widths[l_idx]])
        _release_orig_from_dev(l_idx)
        return mod

    def _install_base_mlps() -> None:
        for l_idx in target_layers:
            uw.decoder_layers[l_idx].mlp = _build_base_layer(l_idx)

    try:
        # Step 1: Collect teacher compact states & all target-layer MLP I/O in 3 forwards total!
        t_s = time.perf_counter()
        t_cal = collect_scored_hidden_states_v80(
            uw, cal_batch, capture_layer_indices=target_layers, capture_pre_norm=True
        )
        t_val = collect_scored_hidden_states_v80(uw, val_batch)
        t_eval = collect_scored_hidden_states_v80(uw, eval_batch)
        if monitor is not None:
            monitor.record_step("stage_teacher_states", time.perf_counter() - t_s)

        # Rank channels & install M_80 base MLPs one layer at a time (NO persistent base_mlps copy!)
        for l_idx in target_layers:
            order = _rank_swiglu_channels_v80(orig_mlps[l_idx], t_cal["mlp_in_rows"][l_idx], t_cal["row_weights"])
            layer_rankings[l_idx] = order
            uw.decoder_layers[l_idx].mlp = build_canonical_packed_from_mlp_v80(
                orig_mlps[l_idx], order[: layer_base_widths[l_idx]]
            )
            _release_orig_from_dev(l_idx)

        # Step 2: Collect M_80 compact scored states + compact C2 lag rows (0 [B,T,d] bank!) + per-layer kwargs!
        first_target = target_layers[0]
        c1_feat_width = min(d_model, max(4, int(c1_rank) * 2))
        c2_lag_eff = min(d_model, max(2, int(c2_lag_width)))
        q_cal = collect_scored_hidden_states_v80(
            uw,
            cal_batch,
            capture_layer_indices=target_layers,
            capture_pre_norm=True,
            capture_entry_layer=first_target,
            capture_c2_lag_width=c2_lag_eff,
        )
        q_val = collect_scored_hidden_states_v80(uw, val_batch, capture_entry_layer=first_target)
        q_eval_h = collect_scored_hidden_states_v80(uw, eval_batch, compute_weights=False)["norm_h_rows"]
        cal_entry_base = q_cal["layer_entry"]
        val_entry_base = q_val["layer_entry"]
        w_cal_base = q_cal["row_weights"]

        c1_feats_cal: list[Tensor] = []
        c1_resids_cal: list[Tensor] = []
        c2_fits: dict[int, dict[str, Tensor]] = {}
        c2_solver_ok = True
        for l_idx in target_layers:
            x_in = q_cal["mlp_in_rows"][l_idx]
            y_t = t_cal["mlp_out_rows"][l_idx]
            y_b = q_cal["mlp_out_rows"][l_idx]
            resid_b = y_t - y_b
            c1_feats_cal.append(x_in[:, :c1_feat_width].detach().clone())
            c1_resids_cal.append(resid_b.detach())
            lag_rows = q_cal["c2_lag_rows"][l_idx]
            c2_f = fit_temporal_lag_c2_v80(
                x_in[:, :c2_lag_eff], lag_rows, resid_b, lambda_scale=lambda_scale, use_cuda_graph=use_cuda_graph
            )
            wx_cast = c2_f["w_x"].to(dtype=mlp_dtype)
            wz_cast = c2_f["w_z"].to(dtype=mlp_dtype)
            c2_ok_l = bool(
                c2_f["ok"].item()
                and torch.isfinite(c2_f["w_x"]).all().item()
                and torch.isfinite(c2_f["w_z"]).all().item()
                and torch.isfinite(wx_cast).all().item()
                and torch.isfinite(wz_cast).all().item()
            )
            c2_solver_ok = c2_solver_ok and c2_ok_l
            # Retain ONLY deployment-dtype (w_x, w_z) + scalar diagnostic — drop FP64 copies & w_x_only (R3-03!)
            c2_fits[l_idx] = {
                "w_x_cast": wx_cast.detach(),
                "w_z_cast": wz_cast.detach(),
                "innovation_frac": float(c2_f["innovation_frac"].item()),
            }
            del c2_f, wx_cast, wz_cast

        # Step 3: Regime A widening (replaces M_80 in-place -> evaluates -> replaces back with M_80!)
        for l_idx in target_layers:
            base_l = uw.decoder_layers[l_idx].mlp
            uw.decoder_layers[l_idx].mlp = widen_swiglu_exact_v80(base_l, orig_d_ffs[l_idx])
            del base_l
        widened_eval_h = collect_scored_hidden_states_v80(uw, eval_batch, compute_weights=False)["norm_h_rows"]
        widened_max_diff = float((widened_eval_h - q_eval_h).abs().max().item())
        widened_greedy_agree = _greedy_agreement_tiled_v80(widened_eval_h, q_eval_h, lm_head_w, eff_v_tile)
        _install_base_mlps()

        # Step 4: Arm T2_direct (true sequential prefix reuse: 0 full backbone forwards inside layer loop!)
        t_d0 = time.perf_counter()
        direct_steps: dict[int, float] = {}
        direct_solver_ok = True
        direct_mlp_bytes = 0
        direct_meta_bytes = 0
        cur_cal_h = cal_entry_base["hidden"]
        cur_val_h = val_entry_base["hidden"]
        prev_l = first_target
        for l_idx in target_layers:
            if l_idx > prev_l:
                cur_cal_h = _advance_layers_v80(
                    uw,
                    cur_cal_h,
                    prev_l,
                    l_idx,
                    cal_entry_base["layer_extra_args"],
                    cal_entry_base["layer_kwargs"],
                )
                cur_val_h = _advance_layers_v80(
                    uw,
                    cur_val_h,
                    prev_l,
                    l_idx,
                    val_entry_base["layer_extra_args"],
                    val_entry_base["layer_kwargs"],
                )
            if l_idx == first_target:
                x_in = q_cal["mlp_in_rows"][l_idx]
            else:
                x_in = _capture_single_layer_mlp_in_v80(
                    uw,
                    l_idx,
                    cur_cal_h,
                    cal_entry_base["layer_extra_args"],
                    cal_entry_base["layer_kwargs"],
                    cal_batch["answer_mask"],
                    scored_indices=cal_batch.get("scored_indices"),
                )
            y_t = t_cal["mlp_out_rows"][l_idx]
            d_base, inc_w = layer_base_widths[l_idx], layer_inc_widths[l_idx]
            src_orig = _stage_orig_on_dev(l_idx)
            d_mod = build_canonical_packed_from_mlp_v80(src_orig, layer_rankings[l_idx][: d_base + inc_w])
            _release_orig_from_dev(l_idx)
            fit_d = fit_push_through_down_ridge_v80(
                d_mod.activations(x_in),
                y_t - d_mod(x_in),
                row_weights=w_cal_base,
                lambda_scale=lambda_scale,
                use_cuda_graph=use_cuda_graph,
            )
            d_ok = bool(fit_d["ok"].item() and torch.isfinite(fit_d["delta_down"]).all().item())
            if d_ok:
                step_d_t, _, step_ok_t = _select_best_step_fraction_v80(
                    uw,
                    l_idx,
                    d_mod,
                    fit_d["delta_down"],
                    val_batch,
                    t_val["norm_h_rows"],
                    q_val["norm_h_rows"],
                    t_val["row_weights"],
                    lm_head_w,
                    vocab_tile=eff_v_tile,
                    val_entry={
                        "hidden": cur_val_h,
                        "layer_extra_args": val_entry_base["layer_extra_args"],
                        "layer_kwargs": val_entry_base["layer_kwargs"],
                    },
                )
                step_d, d_ok = float(step_d_t.item()), bool(d_ok and step_ok_t.item())
            else:
                step_d = 0.0
            direct_solver_ok = direct_solver_ok and d_ok
            direct_steps[l_idx] = step_d
            direct_mlp_bytes += d_mod.exact_resident_bytes()
            direct_meta_bytes += d_mod.exact_metadata_bytes()
            uw.decoder_layers[l_idx].mlp = d_mod
            del d_mod
            prev_l = l_idx
        d_eval_h = collect_scored_hidden_states_v80(uw, eval_batch, compute_weights=False)["norm_h_rows"]
        if monitor is not None:
            monitor.record_step("stage_t2_direct", time.perf_counter() - t_d0)
        _install_base_mlps()

        # Step 5: Arm T2_C5 (true sequential prefix reuse: 0 full backbone forwards inside layer loop!)
        t_c50 = time.perf_counter()
        c5_steps: dict[int, float] = {}
        c5_solver_ok = True
        c5_mlp_bytes = 0
        c5_meta_bytes = 0
        cur_cal_h = cal_entry_base["hidden"]
        cur_val_h = val_entry_base["hidden"]
        prev_l = first_target
        for l_idx in target_layers:
            if l_idx > prev_l:
                cur_cal_h = _advance_layers_v80(
                    uw,
                    cur_cal_h,
                    prev_l,
                    l_idx,
                    cal_entry_base["layer_extra_args"],
                    cal_entry_base["layer_kwargs"],
                )
                cur_val_h = _advance_layers_v80(
                    uw,
                    cur_val_h,
                    prev_l,
                    l_idx,
                    val_entry_base["layer_extra_args"],
                    val_entry_base["layer_kwargs"],
                )
            if l_idx == first_target:
                x_in = q_cal["mlp_in_rows"][l_idx]
            else:
                x_in = _capture_single_layer_mlp_in_v80(
                    uw,
                    l_idx,
                    cur_cal_h,
                    cal_entry_base["layer_extra_args"],
                    cal_entry_base["layer_kwargs"],
                    cal_batch["answer_mask"],
                    scored_indices=cal_batch.get("scored_indices"),
                )
            y_t = t_cal["mlp_out_rows"][l_idx]
            d_base, inc_w = layer_base_widths[l_idx], layer_inc_widths[l_idx]
            order = layer_rankings[l_idx]
            src_orig = _stage_orig_on_dev(l_idx)
            c5_mod = build_paired_from_mlp_v80(
                src_orig, order[:d_base], order[d_base : d_base + inc_w], pair_mode="paired"
            )
            _release_orig_from_dev(l_idx)
            fit_c5 = fit_push_through_down_ridge_v80(
                c5_mod.activations(x_in),
                y_t - c5_mod(x_in),
                row_weights=w_cal_base,
                lambda_scale=lambda_scale,
                use_cuda_graph=use_cuda_graph,
            )
            c5_ok = bool(fit_c5["ok"].item() and torch.isfinite(fit_c5["delta_down"]).all().item())
            if c5_ok:
                step_c5_t, _, step_ok_t = _select_best_step_fraction_v80(
                    uw,
                    l_idx,
                    c5_mod,
                    fit_c5["delta_down"],
                    val_batch,
                    t_val["norm_h_rows"],
                    q_val["norm_h_rows"],
                    t_val["row_weights"],
                    lm_head_w,
                    vocab_tile=eff_v_tile,
                    val_entry={
                        "hidden": cur_val_h,
                        "layer_extra_args": val_entry_base["layer_extra_args"],
                        "layer_kwargs": val_entry_base["layer_kwargs"],
                    },
                )
                step_c5, c5_ok = float(step_c5_t.item()), bool(c5_ok and step_ok_t.item())
            else:
                step_c5 = 0.0
            c5_solver_ok = c5_solver_ok and c5_ok
            c5_steps[l_idx] = step_c5
            c5_mlp_bytes += c5_mod.exact_resident_bytes()
            c5_meta_bytes += c5_mod.exact_metadata_bytes()
            uw.decoder_layers[l_idx].mlp = c5_mod
            del c5_mod
            prev_l = l_idx
        c5_eval_h = collect_scored_hidden_states_v80(uw, eval_batch, compute_weights=False)["norm_h_rows"]
        if monitor is not None:
            monitor.record_step("stage_t2_c5", time.perf_counter() - t_c50)
        _install_base_mlps()
        del cal_entry_base, val_entry_base, cur_cal_h, cur_val_h, t_val, q_val
        t_cal["mlp_in_rows"].clear()
        t_cal["mlp_out_rows"].clear()
        q_cal["mlp_in_rows"].clear()
        q_cal["mlp_out_rows"].clear()
        q_cal["c2_lag_rows"].clear()

        # Step 6: Arm C1 shared dictionary (install ONLY if solver ok & finite!)
        c1_rank_eff = min(d_model, max(1, int(c1_rank)))
        priv_ranks = [max(1, c1_rank_eff // max(1, len(target_layers)))] * len(target_layers)
        c1_fit = fit_shared_dictionary_c1_v80(
            c1_feats_cal,
            c1_resids_cal,
            rank=c1_rank_eff,
            private_ranks=priv_ranks,
            lambda_scale=lambda_scale,
            use_cuda_graph=use_cuda_graph,
        )
        c1_u_cast = c1_fit["u_global"].to(dtype=mlp_dtype)
        c1_b_casts = [b_l.to(dtype=mlp_dtype) for b_l in c1_fit["layer_maps"]]
        c1_feats_cal.clear()
        c1_resids_cal.clear()
        c1_ok = bool(
            c1_fit["ok"].item()
            and torch.isfinite(c1_fit["u_global"]).all().item()
            and torch.isfinite(c1_u_cast).all().item()
            and all(torch.isfinite(b_l).all().item() for b_l in c1_fit["layer_maps"])
            and all(torch.isfinite(bc).all().item() for bc in c1_b_casts)
        )
        c1_dict = SharedOutputDictionaryV80(
            d_model, c1_rank_eff, len(target_layers), c1_feat_width, device=model_dev, dtype=mlp_dtype
        )
        if c1_ok:
            c1_dict.u_global.copy_(c1_u_cast)
            for pos_i, bc in enumerate(c1_b_casts):
                c1_dict.layer_maps[pos_i].copy_(bc)
            for pos_i, l_idx in enumerate(target_layers):
                uw.decoder_layers[l_idx].mlp = _LayerResidualWrapperV80(
                    uw.decoder_layers[l_idx].mlp,
                    lambda x, pi=pos_i, d=c1_dict: d.predict_layer(pi, x[..., :c1_feat_width]),
                )
        c1_eval_h = collect_scored_hidden_states_v80(uw, eval_batch, compute_weights=False)["norm_h_rows"]
        c1_res_bytes = c1_dict.exact_resident_bytes()
        c1_stream_bytes = c1_dict.sequential_stream_bytes()
        for l_idx in target_layers:
            cur_w = uw.decoder_layers[l_idx].mlp
            if isinstance(cur_w, _LayerResidualWrapperV80):
                uw.decoder_layers[l_idx].mlp = cur_w.base_mlp
        del c1_dict

        # Step 7: Arm C2 joint causal lag (deploy BOTH fitted w_x & w_z ONLY if c2_solver_ok!)
        eval_doc_starts = eval_batch["doc_starts"]
        c2_state_bytes = 0
        c2_innovations: list[float] = []
        if c2_solver_ok:
            for l_idx in target_layers:
                # Pop & release retained cast immediately upon copying into deployed module (<= L+1 live, R4-04!)
                c2_f = c2_fits.pop(l_idx)
                c2_mod = TemporalLagUpscalerV80(
                    d_model, c2_lag_eff, current_width=c2_lag_eff, device=model_dev, dtype=mlp_dtype
                )
                c2_mod.lag_proj.weight.copy_(c2_f["w_z_cast"].transpose(0, 1))
                if c2_mod.cur_proj is not None:
                    c2_mod.cur_proj.weight.copy_(c2_f["w_x_cast"].transpose(0, 1))
                c2_state_bytes += c2_mod.state_bytes_per_seq(1)
                c2_innovations.append(float(c2_f["innovation_frac"]))
                del c2_f
                uw.decoder_layers[l_idx].mlp = _LayerResidualWrapperV80(
                    uw.decoder_layers[l_idx].mlp, lambda x, m=c2_mod, ds=eval_doc_starts: m(x, doc_starts=ds)
                )
        else:
            c2_state_bytes = len(target_layers) * c2_lag_eff * mlp_elem_bytes
        c2_eval_h = collect_scored_hidden_states_v80(uw, eval_batch, compute_weights=False)["norm_h_rows"]
        for l_idx in target_layers:
            cur_w = uw.decoder_layers[l_idx].mlp
            if isinstance(cur_w, _LayerResidualWrapperV80):
                uw.decoder_layers[l_idx].mlp = cur_w.base_mlp

        # Step 8: Terminal Fisher fit on feature-derived pre-RMS residual atoms
        atom_dirs, atom_amps = _derive_feature_terminal_atoms_v80(
            q_cal["pre_norm_rows"], t_cal["pre_norm_rows"], n_terminal_atoms
        )
        term_fisher = fit_terminal_fisher_32atoms_v80(
            q_cal["pre_norm_rows"],
            t_cal["pre_norm_rows"],
            atom_amps,
            atom_dirs,
            rms_w,
            lm_head_w,
            row_weights=t_cal["row_weights"],
            rms_eps=rms_eps,
            vocab_tile=eff_v_tile,
            use_cuda_graph=use_cuda_graph,
        )
        tf_ok = bool(term_fisher["ok"].item() and torch.isfinite(term_fisher["theta"]).all().item())

        return {
            "stage": stage,
            "target_layers": list(target_layers),
            "eval_states": {
                "teacher": t_eval["norm_h_rows"],
                "base_m80": q_eval_h,
                "widen_regime_a": widened_eval_h,
                "direct_t2": d_eval_h,
                "c5_t2": c5_eval_h,
                "c1_shared": c1_eval_h,
                "c2_lag": c2_eval_h,
                "weights": t_eval["row_weights"],
                "strata": t_eval["row_strata"],
                "problems": t_eval["row_problems"],
            },
            "lm_head_weight": lm_head_w,
            "fit_diagnostics": {
                "full_backbone_forwards": 11,
                "widened_vs_m80_max_hidden_diff": widened_max_diff,
                "widened_vs_m80_greedy_agreement": widened_greedy_agree,
                "direct_solver_ok": direct_solver_ok,
                "c5_solver_ok": c5_solver_ok,
                "c1_solver_ok": c1_ok,
                "c2_solver_ok": c2_solver_ok,
                "terminal_fisher_ok": tf_ok,
                "direct_step_fractions": {str(k): v for k, v in direct_steps.items()},
                "c5_step_fractions": {str(k): v for k, v in c5_steps.items()},
                "direct_mlp_resident_bytes": int(direct_mlp_bytes),
                "c5_mlp_resident_bytes": int(c5_mlp_bytes),
                "direct_metadata_bytes": int(direct_meta_bytes),
                "c5_metadata_bytes": int(c5_meta_bytes),
                "c1_resident_bytes": int(c1_res_bytes),
                "c1_sequential_stream_bytes": int(c1_stream_bytes),
                "c1_spectral_advantage": float(c1_fit["spectral_advantage"].item()) if c1_ok else None,
                "c2_mean_innovation_frac": (
                    float(sum(c2_innovations) / len(c2_innovations)) if c2_innovations else None
                ),
                "c2_deployed_joint_current_width": int(c2_lag_eff),
                "c2_state_bytes_per_seq": int(c2_state_bytes),
                "terminal_fisher_atoms": int(atom_dirs.shape[1]),
                "terminal_fisher_rho_f": float(term_fisher["rho_f"].item()) if tf_ok else None,
                "terminal_fisher_base_kl": float(term_fisher["base_kl"].item()) if tf_ok else None,
            },
        }
    finally:
        # Strict transactional restoration: original dense MLPs AND all buffer bindings + values bit-for-bit!
        for l_idx, orig_mlp in orig_mlps.items():
            if offload_orig_to_cpu:
                orig_mlp.to(model_dev)
            uw.decoder_layers[l_idx].mlp = orig_mlp
        for mod, b_name, orig_buf, snap in buf_snapshots:
            mod._buffers[b_name] = orig_buf
            orig_buf.copy_(snap)
