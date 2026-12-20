# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""3-Probe pure-GPU diagnostic suite (Probes 1–3) and R1 frozen-mixer counterfactuals."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.anatomy import AttentionAnatomyReportV80, gpu_attention_anatomy_probe_v80
from chord_v80.dense_to_hybrid.design_d import DesignDRankPParamsV80
from chord_v80.dense_to_hybrid.design_d_cal import (
    calibrate_design_d_rank_p_group_v80,
    select_design_d_params_for_grid_v80,
)
from chord_v80.dense_to_hybrid.hf_wrapper import (
    IntraLayerSplitHFAttentionWrapperV80,
    _extract_model_final_hidden_v80,
    _resolve_hf_layers_v80,
    _shift_target_mask_to_pred_positions_v80,
    patch_hf_model_dense_to_hybrid_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
)
from chord_v80.dense_to_hybrid.kl_interactions import (
    compute_signed_pairwise_interaction_matrix_v80,
    streamed_terminal_kl_from_hidden_v80,
)
from chord_v80.dense_to_hybrid.ledgers import (
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    compute_group_storage_bytes_v80,
)
from chord_v80.dense_to_hybrid.validators import GroupOperatorModeV80, _validate_int_strict


@torch.no_grad()
def run_three_probe_diagnostic_gpu_v80(
    model: nn.Module,
    val_ids: Tensor,
    cfg: DenseToHybridRecipeConfigV80,
    *,
    answer_source_mask: Tensor | None = None,
    distractor_mask: Tensor | None = None,
    induction_mask: Tensor | None = None,
    induction_control_mask: Tensor | None = None,
    protected_token_mask: Tensor | None = None,
    max_probe_layers: int | None = None,
    probe_w26: bool = True,
    calibrate_design_d: bool = False,
    pair_sites: Sequence[tuple[int, int]] | None = None,
    h_teacher_override: Tensor | None = None,
) -> dict[str, Any]:
    """100% pure-device Probes 1, 2, and 3 (``B04``/``B06``/``B14``/``B16``/``B17``)."""
    _, layers = _resolve_hf_layers_v80(model)
    n_layers = len(layers)
    n_probe = (
        n_layers
        if max_probe_layers is None
        else min(n_layers, _validate_int_strict(max_probe_layers, "max_probe_layers", min_val=1))
    )
    lm_head_w = model.get_output_embeddings().weight.detach()
    dev = val_ids.device

    a0 = layers[0].self_attn
    if isinstance(a0, IntraLayerSplitHFAttentionWrapperV80):
        a0 = a0.orig_attn
    head_dim = int(getattr(a0, "head_dim", int(a0.q_proj.out_features) // int(getattr(a0, "num_heads", 1))))
    n_q_heads = int(a0.q_proj.out_features) // head_dim
    n_kv_heads = int(a0.k_proj.out_features) // head_dim
    rot_dim = head_dim

    exact_spec = GroupRoutingSpecV80(
        op_mode="exact",
        window_size=cfg.adaptive_window,
        sink_tokens=cfg.sink_tokens,
        page_size=cfg.page_size,
        rotary_dim=rot_dim,
    )
    dd32_spec = GroupRoutingSpecV80(
        op_mode="design_d",
        window_size=32,
        sink_tokens=cfg.sink_tokens,
        write_rank=1,
        page_size=cfg.page_size,
        rotary_dim=rot_dim,
    )
    dd26_spec = GroupRoutingSpecV80(
        op_mode="design_d",
        window_size=26,
        sink_tokens=cfg.sink_tokens,
        write_rank=1,
        page_size=cfg.page_size,
        rotary_dim=rot_dim,
    )
    base_all_exact = [[exact_spec for _ in range(n_kv_heads)] for _ in range(n_layers)]

    pred_prot_mask = (
        _shift_target_mask_to_pred_positions_v80(protected_token_mask) if protected_token_mask is not None else None
    )
    pm_flat = pred_prot_mask.reshape(-1).to(device=dev, dtype=torch.float64) if pred_prot_mask is not None else None
    pm_sum = pm_flat.sum().clamp_min(1e-30) if pm_flat is not None else torch.ones((), device=dev, dtype=torch.float64)

    anatomy_reps: list[AttentionAnatomyReportV80] = []
    cal_w32: list[list[DesignDRankPParamsV80 | None]] = [[None for _ in range(n_kv_heads)] for _ in range(n_layers)]
    cal_w26: list[list[DesignDRankPParamsV80 | None]] = [[None for _ in range(n_kv_heads)] for _ in range(n_layers)]
    captured_qkv: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    hooks: list[Any] = []

    def _make_qkv_hook(l_idx: int) -> Callable[..., Any]:
        def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if not isinstance(hs, Tensor):
                return
            orig_m = mod.orig_attn if isinstance(mod, IntraLayerSplitHFAttentionWrapperV80) else mod
            bsz_l, t_l, _ = hs.shape
            q_l = orig_m.q_proj(hs).view(bsz_l, t_l, n_q_heads, head_dim)
            k_l = orig_m.k_proj(hs).view(bsz_l, t_l, n_kv_heads, head_dim)
            v_l = orig_m.v_proj(hs).view(bsz_l, t_l, n_kv_heads, head_dim)
            if pos_emb is not None:
                cos_l, sin_l = pos_emb
                qb, kb = IntraLayerSplitHFAttentionWrapperV80._apply_rotary_pos_emb(
                    q_l.transpose(1, 2), k_l.transpose(1, 2), cos_l, sin_l
                )
                q_l = qb.transpose(1, 2).contiguous()
                k_l = kb.transpose(1, 2).contiguous()
            captured_qkv[l_idx] = (q_l.detach(), k_l.detach(), v_l.detach())

        return _hook

    patch_hf_model_dense_to_hybrid_v80(model, base_all_exact, query_tile=cfg.query_tile)
    try:
        for l_idx in range(n_probe):
            hooks.append(layers[l_idx].self_attn.register_forward_pre_hook(_make_qkv_hook(l_idx), with_kwargs=True))
        try:
            h_base_exact = _extract_model_final_hidden_v80(model, val_ids)
        finally:
            for h in hooks:
                h.remove()
    finally:
        unpatch_hf_model_dense_to_hybrid_v80(model)

    h_teacher = h_base_exact if h_teacher_override is None else h_teacher_override
    k_base_t, _ = streamed_terminal_kl_from_hidden_v80(
        h_teacher, h_base_exact, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
    )

    for l_idx in range(n_probe):
        q_l, k_l, v_l = captured_qkv[l_idx]
        rep = gpu_attention_anatomy_probe_v80(
            q_l,
            k_l,
            windows=cfg.anatomy_windows,
            sink_tokens=cfg.sink_tokens,
            answer_source_mask=answer_source_mask,
            distractor_mask=distractor_mask,
            induction_mask=induction_mask,
            induction_control_mask=induction_control_mask,
            query_mask=pred_prot_mask,
            query_tile=cfg.query_tile,
            key_tile=cfg.key_tile,
        )
        anatomy_reps.append(rep)
        if calibrate_design_d:
            g_rep_l = n_q_heads // n_kv_heads
            for g_idx in range(n_kv_heads):
                qg = q_l[:, :, g_idx * g_rep_l : (g_idx + 1) * g_rep_l, :].contiguous()
                kg = k_l[:, :, g_idx : g_idx + 1, :].contiguous()
                vg = v_l[:, :, g_idx : g_idx + 1, :].contiguous()
                p32, _ = calibrate_design_d_rank_p_group_v80(
                    qg,
                    kg,
                    vg,
                    window_size=32,
                    sink_tokens=cfg.sink_tokens,
                    write_rank=1,
                    decay_grid=(0.0, 1e-2),
                    beta0_grid=(0.0, 0.25),
                    query_tile=cfg.query_tile,
                    key_tile=cfg.key_tile,
                )
                cal_w32[l_idx][g_idx] = p32
                if probe_w26:
                    p26, _ = calibrate_design_d_rank_p_group_v80(
                        qg,
                        kg,
                        vg,
                        window_size=26,
                        sink_tokens=cfg.sink_tokens,
                        write_rank=1,
                        decay_grid=(0.0, 1e-2),
                        beta0_grid=(0.0, 0.25),
                        query_tile=cfg.query_tile,
                        key_tile=cfg.key_tile,
                    )
                    cal_w26[l_idx][g_idx] = p26
    captured_qkv.clear()
    cal_by_win: dict[int, list[list[DesignDRankPParamsV80 | None]]] | None = (
        {32: cal_w32, 26: cal_w26} if calibrate_design_d else None
    )

    single_layer_kl_t = torch.zeros((n_probe,), device=dev, dtype=torch.float64)
    single_group_kl_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)
    single_group_prot_kl_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)
    single_group_kl_w26_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)
    single_group_prot_kl_w26_t = torch.zeros((n_probe, n_kv_heads), device=dev, dtype=torch.float64)

    for l_idx in range(n_probe):
        specs_l = [list(r) for r in base_all_exact]
        specs_l[l_idx] = [dd32_spec for _ in range(n_kv_heads)]
        patch_hf_model_dense_to_hybrid_v80(
            model,
            specs_l,
            layer_design_d_params=select_design_d_params_for_grid_v80(specs_l, cal_by_win),
            query_tile=cfg.query_tile,
        )
        try:
            h_s = _extract_model_final_hidden_v80(model, val_ids)
            kl_l, _ = streamed_terminal_kl_from_hidden_v80(
                h_teacher, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
            )
            single_layer_kl_t[l_idx] = kl_l
        finally:
            unpatch_hf_model_dense_to_hybrid_v80(model)

        for g_idx in range(n_kv_heads):
            specs_g = [list(r) for r in base_all_exact]
            specs_g[l_idx][g_idx] = dd32_spec
            patch_hf_model_dense_to_hybrid_v80(
                model,
                specs_g,
                layer_design_d_params=select_design_d_params_for_grid_v80(specs_g, cal_by_win),
                query_tile=cfg.query_tile,
            )
            try:
                h_s = _extract_model_final_hidden_v80(model, val_ids)
                kl_g, kl_tok = streamed_terminal_kl_from_hidden_v80(
                    h_teacher, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
                )
                single_group_kl_t[l_idx, g_idx] = kl_g
                single_group_prot_kl_t[l_idx, g_idx] = (
                    ((kl_tok * pm_flat).sum() / pm_sum) if pm_flat is not None else kl_g
                )
            finally:
                unpatch_hf_model_dense_to_hybrid_v80(model)

            if probe_w26:
                specs_g26 = [list(r) for r in base_all_exact]
                specs_g26[l_idx][g_idx] = dd26_spec
                patch_hf_model_dense_to_hybrid_v80(
                    model,
                    specs_g26,
                    layer_design_d_params=select_design_d_params_for_grid_v80(specs_g26, cal_by_win),
                    query_tile=cfg.query_tile,
                )
                try:
                    h_s26 = _extract_model_final_hidden_v80(model, val_ids)
                    kl_g26, kl_tok26 = streamed_terminal_kl_from_hidden_v80(
                        h_teacher, h_s26, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
                    )
                    single_group_kl_w26_t[l_idx, g_idx] = kl_g26
                    single_group_prot_kl_w26_t[l_idx, g_idx] = (
                        ((kl_tok26 * pm_flat).sum() / pm_sum) if pm_flat is not None else kl_g26
                    )
                finally:
                    unpatch_hf_model_dense_to_hybrid_v80(model)
            else:
                single_group_kl_w26_t[l_idx, g_idx] = single_group_kl_t[l_idx, g_idx]
                single_group_prot_kl_w26_t[l_idx, g_idx] = single_group_prot_kl_t[l_idx, g_idx]

    flat_kl = single_group_kl_t.reshape(-1)
    n_sites = int(flat_kl.numel())
    r_top = min(cfg.top_risk_sites, n_sites)

    def _eval_pair_kl(li: int, gi: int, lj: int, gj: int) -> Tensor:
        specs_p = [list(r) for r in base_all_exact]
        specs_p[li][gi] = dd32_spec
        specs_p[lj][gj] = dd32_spec
        patch_hf_model_dense_to_hybrid_v80(
            model,
            specs_p,
            layer_design_d_params=select_design_d_params_for_grid_v80(specs_p, cal_by_win),
            query_tile=cfg.query_tile,
        )
        try:
            h_s = _extract_model_final_hidden_v80(model, val_ids)
            kl_p, _ = streamed_terminal_kl_from_hidden_v80(
                h_teacher, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
            )
            return kl_p
        finally:
            unpatch_hf_model_dense_to_hybrid_v80(model)

    static_risk_coords: list[tuple[int, int]] | None = None
    if pair_sites is not None:
        static_risk_coords = [(int(l_i), int(g_i)) for l_i, g_i in pair_sites]
        r_eff = len(static_risk_coords)
        k_single_sel = torch.stack([single_group_kl_t[li, gi] for li, gi in static_risk_coords], dim=0)
        k_pair_t = torch.zeros((r_eff, r_eff), device=dev, dtype=torch.float64)
        for ri in range(r_eff):
            li, gi = static_risk_coords[ri]
            for rj in range(ri + 1, r_eff):
                lj, gj = static_risk_coords[rj]
                kl_p = _eval_pair_kl(li, gi, lj, gj)
                k_pair_t[ri, rj] = kl_p
                k_pair_t[rj, ri] = kl_p
        i_mat = compute_signed_pairwise_interaction_matrix_v80(k_base_t, k_single_sel, k_pair_t)
        top_vals = k_single_sel
        top_idx = torch.cat(
            [torch.full((1,), li * n_kv_heads + gi, device=dev, dtype=torch.int64) for li, gi in static_risk_coords],
            dim=0,
        )
    elif n_sites <= max(8, cfg.top_risk_sites):
        k_pair_all = torch.zeros((n_sites, n_sites), device=dev, dtype=torch.float64)
        for si in range(n_sites):
            li, gi = si // n_kv_heads, si % n_kv_heads
            for sj in range(si + 1, n_sites):
                lj, gj = sj // n_kv_heads, sj % n_kv_heads
                kl_p = _eval_pair_kl(li, gi, lj, gj)
                k_pair_all[si, sj] = kl_p
                k_pair_all[sj, si] = kl_p
        i_all = compute_signed_pairwise_interaction_matrix_v80(k_base_t, flat_kl, k_pair_all)
        top_vals, top_idx = torch.topk(flat_kl, k=r_top, largest=True, sorted=True)
        i_mat = i_all.index_select(0, top_idx).index_select(1, top_idx)
    else:
        top_vals, top_idx = torch.topk(flat_kl, k=r_top, largest=True, sorted=True)
        top_idx_list = [int(x) for x in top_idx.detach().cpu().tolist()]
        static_risk_coords = [(idx // n_kv_heads, idx % n_kv_heads) for idx in top_idx_list]
        k_pair_t = torch.zeros((r_top, r_top), device=dev, dtype=torch.float64)
        for ri in range(r_top):
            li, gi = static_risk_coords[ri]
            for rj in range(ri + 1, r_top):
                lj, gj = static_risk_coords[rj]
                kl_p = _eval_pair_kl(li, gi, lj, gj)
                k_pair_t[ri, rj] = kl_p
                k_pair_t[rj, ri] = kl_p
        i_mat = compute_signed_pairwise_interaction_matrix_v80(k_base_t, top_vals, k_pair_t)

    return {
        "n_layers_probed": n_probe,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "h_teacher": h_teacher,
        "k_base_t": k_base_t,
        "anatomy_reps": anatomy_reps,
        "single_layer_kl_t": single_layer_kl_t,
        "single_group_kl_t": single_group_kl_t,
        "single_group_prot_kl_t": single_group_prot_kl_t,
        "single_group_kl_w26_t": single_group_kl_w26_t,
        "single_group_prot_kl_w26_t": single_group_prot_kl_w26_t,
        "top_vals_t": top_vals,
        "top_idx_t": top_idx,
        "static_risk_coords": static_risk_coords,
        "i_mat_t": i_mat,
        "calibrated_design_d_params_by_window": cal_by_win,
    }


@torch.no_grad()
def run_three_probe_diagnostic_suite_v80(
    model: nn.Module,
    val_ids: Tensor,
    cfg: DenseToHybridRecipeConfigV80,
    *,
    answer_source_mask: Tensor | None = None,
    distractor_mask: Tensor | None = None,
    induction_mask: Tensor | None = None,
    induction_control_mask: Tensor | None = None,
    protected_token_mask: Tensor | None = None,
    max_probe_layers: int | None = None,
    probe_w26: bool = True,
    calibrate_design_d: bool = False,
    pair_sites: Sequence[tuple[int, int]] | None = None,
    h_teacher_override: Tensor | None = None,
) -> dict[str, Any]:
    """Run pure-GPU Probes 1, 2, 3 via ``run_three_probe_diagnostic_gpu_v80`` and export a host report."""
    t0 = time.perf_counter()
    g = run_three_probe_diagnostic_gpu_v80(
        model,
        val_ids,
        cfg,
        answer_source_mask=answer_source_mask,
        distractor_mask=distractor_mask,
        induction_mask=induction_mask,
        induction_control_mask=induction_control_mask,
        protected_token_mask=protected_token_mask,
        max_probe_layers=max_probe_layers,
        probe_w26=probe_w26,
        calibrate_design_d=calibrate_design_d,
        pair_sites=pair_sites,
        h_teacher_override=h_teacher_override,
    )
    n_kv_heads = int(g["n_kv_heads"])
    anatomy_rows: list[dict[str, Any]] = []
    for l_idx, rep in enumerate(g["anatomy_reps"]):
        anatomy_rows.append(
            {
                "layer_idx": l_idx,
                "layer_max_remote_copy": float(rep.layer_max_remote_copy.item()),
                "group_max_remote_copy": [float(x) for x in rep.group_max_remote_copy.detach().cpu().tolist()],
                "group_max_remote_mass": [
                    [float(y) for y in row] for row in rep.group_max_remote_mass.detach().cpu().tolist()
                ],
                "mean_entropy": float(rep.entropy.mean().item()),
                "mean_normalized_entropy": float(rep.normalized_entropy.mean().item()),
                "max_induction_score": float(rep.induction_score.amax().item()),
            }
        )
    top_vals_list = [float(x) for x in g["top_vals_t"].detach().cpu().tolist()]
    if g["static_risk_coords"] is not None:
        risk_coords = g["static_risk_coords"]
    else:
        top_idx_list = [int(x) for x in g["top_idx_t"].detach().cpu().tolist()]
        risk_coords = [(idx // n_kv_heads, idx % n_kv_heads) for idx in top_idx_list]

    return {
        "n_layers_probed": int(g["n_layers_probed"]),
        "n_kv_heads": n_kv_heads,
        "head_dim": int(g["head_dim"]),
        "probe2_base_exact_kl": float(g["k_base_t"].item()),
        "probe1_anatomy": anatomy_rows,
        "probe2_single_layer_kl": [float(x) for x in g["single_layer_kl_t"].detach().cpu().tolist()],
        "probe2_single_group_kl": [[float(x) for x in row] for row in g["single_group_kl_t"].detach().cpu().tolist()],
        "probe2_single_group_protected_kl": [
            [float(x) for x in row] for row in g["single_group_prot_kl_t"].detach().cpu().tolist()
        ],
        "probe2_single_group_kl_w26": [
            [float(x) for x in row] for row in g["single_group_kl_w26_t"].detach().cpu().tolist()
        ],
        "probe2_single_group_protected_kl_w26": [
            [float(x) for x in row] for row in g["single_group_prot_kl_w26_t"].detach().cpu().tolist()
        ],
        "probe3_top_risk_sites": [
            {"layer": li, "group": gi, "site_index": li * n_kv_heads + gi, "single_kl": kl}
            for (li, gi), kl in zip(risk_coords, top_vals_list, strict=True)
        ],
        "probe3_signed_interaction_matrix": [[float(x) for x in row] for row in g["i_mat_t"].detach().cpu().tolist()],
        "calibrated_design_d_params_by_window": g["calibrated_design_d_params_by_window"],
        "_device_bundle": g,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def run_frozen_mixer_counterfactuals_v80(
    model: nn.Module,
    val_ids: Tensor,
    retained_mask: Sequence[Sequence[bool]],
    cfg: DenseToHybridRecipeConfigV80,
    *,
    base_routing_grid: Sequence[Sequence[GroupRoutingSpecV80]] | None = None,
    layer_design_d_params: Sequence[Sequence[DesignDRankPParamsV80 | None] | None] | None = None,
    h_teacher: Tensor | None = None,
    converted_window: int = 32,
    head_dim: int | None = None,
    target_cache_seqlen: int = 8192,
) -> dict[str, dict[str, Any]]:
    """Run exact §2.13 ``R1`` frozen-mixer counterfactuals across all 4 retained policies (``B01``/``B06``/``B17``)."""
    _, layers = _resolve_hf_layers_v80(model)
    a0 = layers[0].self_attn
    if isinstance(a0, IntraLayerSplitHFAttentionWrapperV80):
        a0 = a0.orig_attn
    hd = (
        int(getattr(a0, "head_dim", int(a0.q_proj.out_features) // int(getattr(a0, "num_heads", 1))))
        if head_dim is None
        else _validate_int_strict(head_dim, "head_dim", min_val=2)
    )
    h_t = _extract_model_final_hidden_v80(model, val_ids) if h_teacher is None else h_teacher
    lm_head_w = model.get_output_embeddings().weight.detach()
    dev = val_ids.device

    arm_modes: tuple[GroupOperatorModeV80, ...] = ("exact", "static_dyadic", "adaptive_full", "adaptive_bounded")
    arm_kls_t = torch.zeros((len(arm_modes),), device=dev, dtype=torch.float64)
    arm_bytes: list[int] = []

    for ai, arm_mode in enumerate(arm_modes):
        grid: list[list[GroupRoutingSpecV80]] = []
        tot_bytes = 0
        for l_idx, row in enumerate(retained_mask):
            r_specs: list[GroupRoutingSpecV80] = []
            for g_idx, keep in enumerate(row):
                if keep:
                    spec_r = GroupRoutingSpecV80(
                        op_mode=arm_mode,
                        window_size=cfg.adaptive_window,
                        sink_tokens=cfg.sink_tokens,
                        page_size=cfg.page_size,
                        extra_page_budget=cfg.adaptive_extra_page_budget,
                        archive_capacity=cfg.bounded_archive_capacity,
                        rotary_dim=hd,
                    )
                    r_specs.append(spec_r)
                    tot_bytes += compute_group_storage_bytes_v80(
                        arm_mode,
                        target_cache_seqlen,
                        window_size=spec_r.window_size,
                        sink_tokens=spec_r.sink_tokens,
                        page_size=spec_r.page_size,
                        head_dim=hd,
                        archive_capacity=spec_r.archive_capacity,
                    )
                else:
                    if base_routing_grid is not None:
                        spec_c = base_routing_grid[l_idx][g_idx]
                    else:
                        spec_c = GroupRoutingSpecV80(
                            op_mode="design_d",
                            window_size=converted_window,
                            sink_tokens=cfg.sink_tokens,
                            write_rank=1,
                            page_size=cfg.page_size,
                            rotary_dim=hd,
                        )
                    r_specs.append(spec_c)
                    tot_bytes += compute_group_storage_bytes_v80(
                        spec_c.op_mode,
                        target_cache_seqlen,
                        window_size=spec_c.window_size,
                        sink_tokens=spec_c.sink_tokens,
                        page_size=spec_c.page_size,
                        head_dim=hd,
                        archive_capacity=spec_c.archive_capacity,
                    )
            grid.append(r_specs)
        arm_bytes.append(tot_bytes)
        patch_hf_model_dense_to_hybrid_v80(
            model, grid, layer_design_d_params=layer_design_d_params, query_tile=cfg.query_tile
        )
        try:
            h_s = _extract_model_final_hidden_v80(model, val_ids)
            kl_s, _ = streamed_terminal_kl_from_hidden_v80(
                h_t, h_s, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
            )
            arm_kls_t[ai] = kl_s
        finally:
            unpatch_hf_model_dense_to_hybrid_v80(model)

    arm_kls_list = [float(x) for x in arm_kls_t.detach().cpu().tolist()]
    return {
        arm_mode: {
            "streamed_kl": arm_kls_list[ai],
            "total_exact_bytes": arm_bytes[ai],
        }
        for ai, arm_mode in enumerate(arm_modes)
    }
