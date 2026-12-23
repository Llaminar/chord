# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Helper primitives for bounded-lifetime streaming Neural Upscaling."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80
from chord_v80.neural_upscaling.certificates import _EPS_F64
from chord_v80.neural_upscaling.corpus import compute_equal_problem_stratum_weights_v80
from chord_v80.neural_upscaling.eigh_f64 import full_eigh_f64_v80
from chord_v80.neural_upscaling.modules import TemporalLagUpscalerV80, build_document_causal_mask_v80
from chord_v80.neural_upscaling.tiled_kl import DEFAULT_KL_ROW_CHUNK_V80, tiled_kl_and_certs_from_hidden_v80

__all__ = [
    "STEP_FRACTIONS_V80",
    "VALID_STAGES_V80",
    "collect_scored_hidden_states_v80",
    "resolve_stage_layers_v80",
]

VALID_STAGES_V80: tuple[str, ...] = ("layer27", "five-layer", "full-t2")
STEP_FRACTIONS_V80: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
_INT_DTYPES_SH: tuple[torch.dtype, ...] = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def resolve_stage_layers_v80(stage: str, n_layers: int) -> tuple[int, ...]:
    """Map staged experiment name to exact deterministic decoder layer indices."""
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers <= 0:
        raise ValueError(f"n_layers must be a positive int, got {n_layers!r}")
    if stage == "layer27":
        return (n_layers - 1,)
    if stage == "five-layer":
        if n_layers == 28:
            return (0, 7, 14, 21, 27)
        if n_layers <= 5:
            return tuple(range(n_layers))
        raw = [round(i * (n_layers - 1) / 4.0) for i in range(5)]
        return tuple(sorted(set(raw)))
    if stage == "full-t2":
        return tuple(range(n_layers))
    raise ValueError(f"Unsupported stage={stage!r}; expected one of {VALID_STAGES_V80}")


def _validate_step_fractions_v80(steps: Sequence[float]) -> tuple[float, ...]:
    if not steps:
        raise ValueError("step_fractions must be non-empty")
    out: list[float] = []
    for s in steps:
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(float(s)):
            raise ValueError(f"Step fraction must be a finite real in [0, 1], got {s!r}")
        sf = float(s)
        if sf < 0.0 or sf > 1.0:
            raise ValueError(f"Step fraction {sf} outside allowed trust interval [0.0, 1.0]")
        out.append(sf)
    return tuple(out)


def _extract_backbone_hidden_v80(
    text_backbone: nn.Module,
    input_ids: Tensor,
    *,
    doc_starts: Tensor | None = None,
) -> Tensor:
    """Invoke HF or synthetic backbone with ``use_cache=False`` and document mask (FakeCUDA-pure, R6-07)."""
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False, "return_dict": True}
    if doc_starts is not None and int(doc_starts.shape[1]) > 1:
        bool_mask = build_document_causal_mask_v80(doc_starts)
        first_p = next(text_backbone.parameters(), None)
        m_dtype = first_p.dtype if first_p is not None else torch.float32
        z_mask = torch.zeros(bool_mask.shape, device=bool_mask.device, dtype=m_dtype)
        n_mask = torch.full(bool_mask.shape, torch.finfo(m_dtype).min, device=bool_mask.device, dtype=m_dtype)
        add_mask = torch.where(bool_mask, z_mask, n_mask)
        # Preserve HF sliding-window attention semantics inside packed documents (R3-05!)
        cfg = getattr(text_backbone, "config", None)
        slide_w = getattr(cfg, "sliding_window", None) if cfg is not None else None
        layer_types = getattr(cfg, "layer_types", None) if cfg is not None else None
        has_sliding = (
            isinstance(slide_w, int)
            and not isinstance(slide_w, bool)
            and slide_w > 0
            and (
                (isinstance(layer_types, (list, tuple)) and "sliding_attention" in layer_types)
                or bool(getattr(cfg, "use_sliding_window", False))
            )
        )
        if has_sliding:
            t_len = int(doc_starts.shape[1])
            pos = torch.arange(t_len, device=bool_mask.device, dtype=torch.long)
            win_mask = (pos.unsqueeze(1) - pos.unsqueeze(0)) < int(slide_w)
            slide_bool = bool_mask & win_mask.view(1, 1, t_len, t_len)
            slide_add = torch.where(slide_bool, z_mask, n_mask)
            kwargs["attention_mask"] = {"full_attention": add_mask, "sliding_attention": slide_add}
        else:
            kwargs["attention_mask"] = add_mask
    out = text_backbone(**kwargs)
    if isinstance(out, Tensor):
        return out
    hidden = getattr(out, "last_hidden_state", None)
    if isinstance(hidden, Tensor):
        return hidden
    raise TypeError(f"Backbone output {type(out).__name__} lacks last_hidden_state Tensor")


def _extract_rms_params_v80(final_norm: nn.Module) -> tuple[Tensor, float]:
    w = getattr(final_norm, "weight", None)
    if not isinstance(w, Tensor):
        raise ValueError(f"final_norm {type(final_norm).__name__} lacks Tensor weight")
    eps = float(getattr(final_norm, "variance_epsilon", getattr(final_norm, "eps", 1e-6)))
    return w.detach(), eps


def _scored_indices_valid_tensor_v80(answer_mask: Tensor, scored_indices: Tensor) -> Tensor:
    """Pure-device static-shape verification that ``scored_indices`` exactly matches ``answer_mask`` (R7-07)."""
    if scored_indices.ndim != 1 or scored_indices.dtype not in _INT_DTYPES_SH or int(scored_indices.numel()) == 0:
        raise ValueError("scored_indices must be a non-empty 1D integer tensor")
    dev = scored_indices.device
    flat_m = answer_mask.reshape(-1).to(device=dev, dtype=torch.bool)
    n_flat = int(flat_m.numel())
    if n_flat == 0:
        raise ValueError("answer_mask must be non-empty")
    k_idx = int(scored_indices.numel())
    idx = scored_indices.to(dtype=torch.long)
    in_bounds = (idx >= 0).all() & (idx < n_flat).all()
    strict_inc = (idx[1:] > idx[:-1]).all() if k_idx > 1 else torch.ones((), device=dev, dtype=torch.bool)
    cnt_match = flat_m.to(dtype=torch.long).sum() == k_idx
    all_marked = flat_m.index_select(0, idx.clamp(0, max(0, n_flat - 1))).all()
    return in_bounds & strict_inc & cnt_match & all_marked


def _validate_or_build_scored_indices_v80(split_batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Validate caller-supplied ``scored_indices`` fail-closed or compute once at split ingress (R7-07)."""
    mask = split_batch["answer_mask"]
    sc = split_batch.get("scored_indices")
    if sc is not None:
        if not bool(_scored_indices_valid_tensor_v80(mask, sc).item()):
            raise ValueError("scored_indices does not match answer_mask")
        return dict(split_batch)
    idx = torch.nonzero(mask.reshape(-1).to(dtype=torch.bool), as_tuple=False).reshape(-1)
    if int(idx.numel()) == 0:
        raise ValueError("answer_mask must contain at least one scored token")
    return {**split_batch, "scored_indices": idx}


def _select_scored_flat_rows(
    seq_tensor: Tensor, answer_mask: Tensor, *, scored_indices: Tensor | None = None
) -> Tensor:
    """Extract scored ``[N_scored, d]`` rows from ``[B, T, d]`` with static-shape index guard (R5-06/R7-07)."""
    flat_h = seq_tensor.reshape(-1, int(seq_tensor.shape[-1]))
    if scored_indices is not None:
        valid_t = _scored_indices_valid_tensor_v80(answer_mask, scored_indices).to(device=flat_h.device)
        safe_idx = scored_indices.to(device=flat_h.device, dtype=torch.long).clamp(0, max(0, int(flat_h.shape[0]) - 1))
        sel = flat_h.index_select(0, safe_idx)
        return torch.where(valid_t, sel, torch.full_like(sel, float("nan")))
    flat_m = answer_mask.reshape(-1).to(device=flat_h.device, dtype=torch.bool)
    idx = torch.nonzero(flat_m, as_tuple=False).reshape(-1)
    if int(idx.numel()) == 0:
        raise ValueError("answer_mask must contain at least one scored token")
    return flat_h.index_select(0, idx)


def _expand_per_seq_to_scored_rows(
    per_seq: Tensor, answer_mask: Tensor, *, scored_indices: Tensor | None = None
) -> Tensor:
    """Broadcast per-sequence ``[B]`` IDs onto scored ``[N_scored]`` rows (static via ``scored_indices``)."""
    b_sz, t_len = int(answer_mask.shape[0]), int(answer_mask.shape[1])
    grid = per_seq.reshape(b_sz, 1).expand(b_sz, t_len).reshape(-1)
    if scored_indices is not None:
        valid_t = _scored_indices_valid_tensor_v80(answer_mask, scored_indices).to(device=grid.device)
        safe_idx = scored_indices.to(device=grid.device, dtype=torch.long).clamp(0, max(0, int(grid.numel()) - 1))
        sel = grid.index_select(0, safe_idx)
        return torch.where(valid_t, sel, torch.full_like(sel, -1))
    flat_m = answer_mask.reshape(-1).to(device=grid.device, dtype=torch.bool)
    idx = torch.nonzero(flat_m, as_tuple=False).reshape(-1)
    if int(idx.numel()) == 0:
        raise ValueError("answer_mask must contain at least one scored token")
    return grid.index_select(0, idx)


@torch.no_grad()
def collect_scored_hidden_states_v80(
    uw: UnwrappedBackboneV80,
    split_batch: Mapping[str, Tensor],
    *,
    capture_layer_indices: Sequence[int] = (),
    capture_pre_norm: bool = False,
    capture_entry_layer: int | None = None,
    capture_c2_lag_width: int = 0,
    compute_weights: bool = True,
) -> dict[str, Any]:
    """Single-pass forward retaining compact scored ``[N_scored, d]`` rows & per-layer kwargs (0 ``[B,T,d]`` bank)."""
    input_ids = split_batch["input_ids"]
    answer_mask = split_batch["answer_mask"]
    scored_idx = split_batch.get("scored_indices")
    if scored_idx is not None and not bool(_scored_indices_valid_tensor_v80(answer_mask, scored_idx).item()):
        raise ValueError("scored_indices does not match answer_mask")
    strata_ids = split_batch["strata_ids"]
    doc_starts = split_batch["doc_starts"]
    prob_ids = split_batch.get(
        "problem_ids", torch.arange(int(input_ids.shape[0]), device=strata_ids.device, dtype=torch.long)
    )

    # Compact scored-only hook stores (NEVER retain full [B, T, d] tensors across layers — closes P0-03!)
    layer_in_rows: dict[int, Tensor] = {}
    layer_out_rows: dict[int, Tensor] = {}
    layer_c2_lag_rows: dict[int, Tensor] = {}
    pre_norm_box: list[Tensor] = []
    entry_hidden_box: list[Tensor] = []
    layer_extra_args: dict[int, tuple[Any, ...]] = {}
    layer_kwargs: dict[int, dict[str, Any]] = {}
    handles: list[Any] = []
    try:
        for l_idx in capture_layer_indices:
            layer_mlp = uw.decoder_layers[l_idx].mlp

            def _make_mlp_hook(idx_cap: int) -> Any:
                def _mlp_hook(_mod: nn.Module, inp: tuple[Tensor, ...], out: Tensor) -> None:
                    x_full = inp[0].detach()
                    layer_in_rows[idx_cap] = _select_scored_flat_rows(x_full, answer_mask, scored_indices=scored_idx)
                    layer_out_rows[idx_cap] = _select_scored_flat_rows(
                        out.detach(), answer_mask, scored_indices=scored_idx
                    )
                    if capture_c2_lag_width > 0:
                        lag_seq = TemporalLagUpscalerV80.build_causal_lag_features(
                            x_full, capture_c2_lag_width, doc_starts=doc_starts
                        )
                        layer_c2_lag_rows[idx_cap] = _select_scored_flat_rows(
                            lag_seq, answer_mask, scored_indices=scored_idx
                        )

                return _mlp_hook

            handles.append(layer_mlp.register_forward_hook(_make_mlp_hook(l_idx)))

        if capture_entry_layer is not None:
            # Capture per-layer kwargs/masks for EVERY suffix layer (fixes mixed full/sliding attention F21!)
            for k_idx in range(capture_entry_layer, len(uw.decoder_layers)):

                def _make_entry_hook(k_cap: int, is_first: bool) -> Any:
                    def _entry_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                        if is_first:
                            entry_hidden_box.append(args[0].detach())
                        layer_extra_args[k_cap] = args[1:]
                        layer_kwargs[k_cap] = dict(kwargs)

                    return _entry_pre_hook

                handles.append(
                    uw.decoder_layers[k_idx].register_forward_pre_hook(
                        _make_entry_hook(k_idx, k_idx == capture_entry_layer), with_kwargs=True
                    )
                )

        if capture_pre_norm:

            def _norm_pre_hook(_mod: nn.Module, inp: tuple[Tensor, ...]) -> None:
                pre_norm_box.append(_select_scored_flat_rows(inp[0].detach(), answer_mask, scored_indices=scored_idx))

            handles.append(uw.final_norm.register_forward_pre_hook(_norm_pre_hook))

        norm_h_seq = _extract_backbone_hidden_v80(uw.text_backbone, input_ids, doc_starts=doc_starts).detach()
    finally:
        for h in handles:
            h.remove()

    scored_rows = _select_scored_flat_rows(norm_h_seq, answer_mask, scored_indices=scored_idx)
    out: dict[str, Any] = {"norm_h_rows": scored_rows, "doc_starts": doc_starts}
    if compute_weights:
        row_strata = _expand_per_seq_to_scored_rows(strata_ids, answer_mask, scored_indices=scored_idx)
        row_problems = _expand_per_seq_to_scored_rows(prob_ids, answer_mask, scored_indices=scored_idx)
        out["row_strata"] = row_strata
        out["row_problems"] = row_problems
        out["row_weights"] = compute_equal_problem_stratum_weights_v80(row_strata, row_problems)
    if entry_hidden_box:
        out["layer_entry"] = {
            "hidden": entry_hidden_box[-1],
            "layer_extra_args": layer_extra_args,
            "layer_kwargs": layer_kwargs,
        }
    if capture_pre_norm and pre_norm_box:
        out["pre_norm_rows"] = pre_norm_box[-1]
    if capture_layer_indices:
        out["mlp_in_rows"] = layer_in_rows
        out["mlp_out_rows"] = layer_out_rows
        if capture_c2_lag_width > 0:
            out["c2_lag_rows"] = layer_c2_lag_rows
    return out


@torch.no_grad()
def _advance_layers_v80(
    uw: UnwrappedBackboneV80,
    hidden: Tensor,
    start_layer: int,
    end_layer: int,
    layer_extra_args: Mapping[int, tuple[Any, ...]],
    layer_kwargs: Mapping[int, Mapping[str, Any]],
) -> Tensor:
    """Propagate cached prefix hidden states through ``[start_layer, end_layer)`` using per-layer masks/kwargs."""
    h = hidden
    for k in range(start_layer, end_layer):
        out_k = uw.decoder_layers[k](h, *layer_extra_args[k], **layer_kwargs[k])
        h = out_k[0] if isinstance(out_k, tuple) else out_k
    return h


@torch.no_grad()
def _capture_single_layer_mlp_in_v80(
    uw: UnwrappedBackboneV80,
    layer_idx: int,
    hidden_in: Tensor,
    layer_extra_args: Mapping[int, tuple[Any, ...]],
    layer_kwargs: Mapping[int, Mapping[str, Any]],
    answer_mask: Tensor,
    *,
    scored_indices: Tensor | None = None,
) -> Tensor:
    """Capture scored MLP input rows by running ONLY ``decoder_layers[layer_idx]`` on cached ``hidden_in``."""
    box: list[Tensor] = []

    def _pre(_mod: nn.Module, inp: tuple[Tensor, ...]) -> None:
        box.append(_select_scored_flat_rows(inp[0].detach(), answer_mask, scored_indices=scored_indices))

    handle = uw.decoder_layers[layer_idx].mlp.register_forward_pre_hook(_pre)
    try:
        _ = uw.decoder_layers[layer_idx](hidden_in, *layer_extra_args[layer_idx], **layer_kwargs[layer_idx])
    finally:
        handle.remove()
    return box[-1]


@torch.no_grad()
def _eval_suffix_norm_rows_v80(
    uw: UnwrappedBackboneV80,
    hidden_in: Tensor,
    start_layer: int,
    layer_extra_args: Mapping[int, tuple[Any, ...]],
    layer_kwargs: Mapping[int, Mapping[str, Any]],
    answer_mask: Tensor,
    *,
    scored_indices: Tensor | None = None,
) -> Tensor:
    """Replay ONLY suffix ``decoder_layers[start_layer:]`` + ``final_norm`` using per-layer kwargs/masks."""
    h = _advance_layers_v80(uw, hidden_in, start_layer, len(uw.decoder_layers), layer_extra_args, layer_kwargs)
    return _select_scored_flat_rows(uw.final_norm(h).detach(), answer_mask, scored_indices=scored_indices)


@torch.no_grad()
def _rank_swiglu_channels_v80(mlp: nn.Module, mlp_in_rows: Tensor, row_weights: Tensor) -> Tensor:
    """Rank channels descending by weighted activation-times-down-column energy (zero ``[f, f]`` Gram)."""
    gp = mlp.gate_proj
    up = mlp.up_proj
    dp = mlp.down_proj
    act = torch.nn.functional.silu(gp(mlp_in_rows)) * up(mlp_in_rows)
    a64 = act.detach().to(dtype=torch.float64)
    col_norm_sq = dp.weight.detach().to(dtype=torch.float64).square().sum(dim=0)
    w = row_weights.detach().to(device=a64.device, dtype=torch.float64).unsqueeze(1)
    energy = (w * a64.square()).sum(dim=0) * col_norm_sq
    return torch.argsort(energy, descending=True, stable=True)


@torch.no_grad()
def _select_best_step_fraction_v80(
    uw: UnwrappedBackboneV80,
    layer_idx: int,
    mod: nn.Module,
    delta_down_f64: Tensor,
    val_batch: Mapping[str, Tensor],
    val_teacher_norm_h: Tensor,
    val_base_norm_h: Tensor,
    val_weights: Tensor,
    lm_head_w: Tensor,
    *,
    vocab_tile: int,
    step_fractions: Sequence[float] = STEP_FRACTIONS_V80,
    val_entry: Mapping[str, Any] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-device zero-sync step-fraction replay using cached prefix states (FakeCUDA-pure, R7-06)."""
    valid_steps = _validate_step_fractions_v80(step_fractions)
    orig_down = mod.down_proj.weight.detach().clone()
    dt, dev = orig_down.dtype, orig_down.device
    delta_cast = delta_down_f64.to(device=dev, dtype=dt)
    delta_ok = torch.isfinite(delta_down_f64).all().to(device=dev) & torch.isfinite(delta_cast).all()
    safe_delta = torch.where(delta_ok, delta_cast, torch.zeros_like(delta_cast))

    best_step = torch.zeros((), device=dev, dtype=torch.float64)
    best_kl = torch.full((), float("inf"), device=dev, dtype=torch.float64)
    found_finite = torch.zeros((), device=dev, dtype=torch.bool)
    best_w = orig_down.clone()

    for step in valid_steps:
        if step == 0.0:
            cand_w, fold_ok = orig_down, delta_ok
        else:
            raw_w = orig_down + step * safe_delta
            fold_ok = delta_ok & torch.isfinite(raw_w).all()
            cand_w = torch.where(fold_ok, raw_w, orig_down)
        mod.down_proj.weight.copy_(cand_w)
        uw.decoder_layers[layer_idx].mlp = mod
        if val_entry is not None:
            cand_norm_h = _eval_suffix_norm_rows_v80(
                uw,
                val_entry["hidden"],
                layer_idx,
                val_entry["layer_extra_args"],
                val_entry["layer_kwargs"],
                val_batch["answer_mask"],
                scored_indices=val_batch.get("scored_indices"),
            )
        else:
            # R8-10: Pure-device zero-sync uncached forward (FakeCUDA-pure when scored_indices is supplied!)
            full_h = _extract_backbone_hidden_v80(
                uw.text_backbone, val_batch["input_ids"], doc_starts=val_batch["doc_starts"]
            ).detach()
            cand_norm_h = _select_scored_flat_rows(
                full_h, val_batch["answer_mask"], scored_indices=val_batch.get("scored_indices")
            )
        cert = tiled_kl_and_certs_from_hidden_v80(
            val_teacher_norm_h, val_base_norm_h, cand_norm_h, lm_head_w, weights=val_weights, vocab_tile=vocab_tile
        )
        kl_cur = cert["kl_cand"]
        step_valid = fold_ok & torch.isfinite(kl_cur) & cert["bounds_valid"]
        better = step_valid & ((~found_finite) | (kl_cur < best_kl - 1e-12))
        found_finite = found_finite | step_valid
        best_kl = torch.where(better, kl_cur, best_kl)
        best_step = torch.where(better, torch.full_like(best_step, step), best_step)
        best_w = torch.where(better, cand_w, best_w)

    mod.down_proj.weight.copy_(torch.where(found_finite & (best_step > 0.0), best_w, orig_down))
    out_step = torch.where(found_finite, best_step, torch.zeros_like(best_step))
    out_kl = torch.where(found_finite, best_kl, torch.full_like(best_kl, float("nan")))
    return out_step, out_kl, found_finite


@torch.no_grad()
def _greedy_agreement_tiled_tensor_v80(
    h_a: Tensor, h_b: Tensor, lm_head_w: Tensor, vocab_tile: int, *, row_chunk: int = DEFAULT_KL_ROW_CHUNK_V80
) -> Tensor:
    """Pure-device zero-sync greedy argmax agreement with Higham cancellation-tie guard (R5-05/R5-06)."""
    m_rows, d_model = int(h_a.shape[0]), int(h_a.shape[1])
    v_sz = int(lm_head_w.shape[0])
    dev = h_a.device
    gamma_d = float(d_model) * _EPS_F64
    r_step = min(m_rows, max(1, int(row_chunk)))
    matches = torch.zeros((), device=dev, dtype=torch.long)
    all_unambig = torch.ones((), device=dev, dtype=torch.bool)
    all_fin = torch.ones((), device=dev, dtype=torch.bool)
    neg_inf = -float("inf")
    for r0 in range(0, m_rows, r_step):
        r1 = min(m_rows, r0 + r_step)
        rc = r1 - r0
        ha = h_a[r0:r1].detach().to(dtype=torch.float64)
        hb = h_b[r0:r1].detach().to(device=dev, dtype=torch.float64)
        all_fin = all_fin & torch.isfinite(ha).all() & torch.isfinite(hb).all()
        max_a = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        max_b = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        win_lo_a = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        win_lo_b = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        win_hi_a = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        win_hi_b = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        run_hi_a = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        run_hi_b = torch.full((rc,), neg_inf, device=dev, dtype=torch.float64)
        win_err_a = torch.zeros((rc,), device=dev, dtype=torch.float64)
        win_err_b = torch.zeros((rc,), device=dev, dtype=torch.float64)
        max_err_a = torch.zeros((rc,), device=dev, dtype=torch.float64)
        max_err_b = torch.zeros((rc,), device=dev, dtype=torch.float64)
        arg_a = torch.zeros((rc,), device=dev, dtype=torch.long)
        arg_b = torch.zeros((rc,), device=dev, dtype=torch.long)
        for v0 in range(0, v_sz, vocab_tile):
            v1 = min(v_sz, v0 + vocab_tile)
            wt = lm_head_w[v0:v1].detach().to(device=dev, dtype=torch.float64).transpose(0, 1)
            wt_abs = wt.abs()
            za, zb = ha @ wt, hb @ wt
            ea, eb = gamma_d * (ha.abs() @ wt_abs), gamma_d * (hb.abs() @ wt_abs)
            all_fin = (
                all_fin
                & torch.isfinite(wt).all()
                & torch.isfinite(za).all()
                & torch.isfinite(zb).all()
                & torch.isfinite(ea).all()
                & torch.isfinite(eb).all()
            )
            max_err_a = torch.maximum(max_err_a, ea.amax(dim=-1))
            max_err_b = torch.maximum(max_err_b, eb.amax(dim=-1))
            hi_a, hi_b = za + ea, zb + eb
            va, ia = za.max(dim=-1)
            vb, ib = zb.max(dim=-1)
            t_idx = torch.arange(v1 - v0, device=dev, dtype=torch.long).unsqueeze(0)
            ea_top = ea.gather(1, ia.unsqueeze(1)).squeeze(1)
            eb_top = eb.gather(1, ib.unsqueeze(1)).squeeze(1)
            oth_hi_a = hi_a.masked_fill(t_idx == ia.unsqueeze(1), neg_inf).amax(dim=-1)
            oth_hi_b = hi_b.masked_fill(t_idx == ib.unsqueeze(1), neg_inf).amax(dim=-1)
            ba, bb = va > max_a, vb > max_b
            run_hi_a = torch.where(
                ba,
                torch.maximum(run_hi_a, torch.maximum(win_hi_a, oth_hi_a)),
                torch.maximum(run_hi_a, hi_a.amax(dim=-1)),
            )
            run_hi_b = torch.where(
                bb,
                torch.maximum(run_hi_b, torch.maximum(win_hi_b, oth_hi_b)),
                torch.maximum(run_hi_b, hi_b.amax(dim=-1)),
            )
            max_a, max_b = torch.where(ba, va, max_a), torch.where(bb, vb, max_b)
            win_lo_a, win_lo_b = torch.where(ba, va - ea_top, win_lo_a), torch.where(bb, vb - eb_top, win_lo_b)
            win_hi_a, win_hi_b = torch.where(ba, va + ea_top, win_hi_a), torch.where(bb, vb + eb_top, win_hi_b)
            win_err_a, win_err_b = torch.where(ba, ea_top, win_err_a), torch.where(bb, eb_top, win_err_b)
            arg_a, arg_b = torch.where(ba, ia + v0, arg_a), torch.where(bb, ib + v0, arg_b)
        win_fin_a = torch.isfinite(win_lo_a) & torch.isfinite(win_hi_a) & (~torch.isnan(run_hi_a))
        win_fin_b = torch.isfinite(win_lo_b) & torch.isfinite(win_hi_b) & (~torch.isnan(run_hi_b))
        ambig_a = (~win_fin_a) | (((win_err_a > 0.0) | (max_err_a > 0.0)) & (win_lo_a <= run_hi_a))
        ambig_b = (~win_fin_b) | (((win_err_b > 0.0) | (max_err_b > 0.0)) & (win_lo_b <= run_hi_b))
        all_unambig = all_unambig & all_fin & (~(ambig_a | ambig_b)).all()
        matches = matches + (arg_a == arg_b).to(dtype=torch.long).sum()
    agree = matches.to(dtype=torch.float64) / float(m_rows)
    return torch.where(all_unambig, agree, torch.full_like(agree, float("nan")))


@torch.no_grad()
def _greedy_agreement_tiled_v80(
    h_a: Tensor, h_b: Tensor, lm_head_w: Tensor, vocab_tile: int, *, row_chunk: int = DEFAULT_KL_ROW_CHUNK_V80
) -> float:
    """Compute exact greedy argmax agreement fraction between two hidden batches without ``[M, V]``."""
    return float(_greedy_agreement_tiled_tensor_v80(h_a, h_b, lm_head_w, vocab_tile, row_chunk=row_chunk).item())


class _LayerResidualWrapperV80(nn.Module):
    """Lightweight inference wrapper adding a C1 or C2 residual branch to a packed SwiGLU MLP."""

    def __init__(self, base_mlp: nn.Module, residual_fn: Any) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        self._residual_fn = residual_fn

    def forward(self, x: Tensor) -> Tensor:
        return self.base_mlp(x) + self._residual_fn(x)


def _derive_feature_terminal_atoms_v80(
    pre_rms_base: Tensor, pre_rms_teacher: Tensor, n_atoms: int
) -> tuple[Tensor, Tensor]:
    """Derive ``p`` orthonormal pre-RMS atom directions & non-constant base-feature projections."""
    dev = pre_rms_base.device
    hb64 = pre_rms_base.detach().to(device=dev, dtype=torch.float64)
    ht64 = pre_rms_teacher.detach().to(device=dev, dtype=torch.float64)
    diff = ht64 - hb64
    d_model = int(diff.shape[1])
    p_at = min(d_model, max(2, int(n_atoms)))
    cov = diff.transpose(0, 1) @ diff
    _, vecs, eig_ok, _, _ = full_eigh_f64_v80(cov)
    eye_d = torch.eye(d_model, device=dev, dtype=torch.float64)
    dirs = torch.where(eig_ok, vecs[:, :p_at], eye_d[:, :p_at])
    # Feature-derived per-row amplitudes (strictly from base pre-RMS features, foldable offline!)
    hb_rms = torch.sqrt(hb64.square().mean(dim=-1, keepdim=True) + 1e-6)
    amps = (hb64 / hb_rms) @ dirs
    return dirs, amps
