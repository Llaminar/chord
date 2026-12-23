# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Single-pass GPU SwiGLU instrumentation collector & passive spectral diagnostics.

Strictly separates ``strict_zero_backprop_forward`` statistics from optional frozen-weight probes,
never invokes ``lm_head`` or KV caches during hidden-state collection, bounds `[d, d]` covariance
allocations to requested layers with pre-allocation byte-admission gating, and never allocates
``[d_ff, d_ff]`` Grams or ``[M, V]`` logit matrices.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80, get_text_config_v80, unwrap_text_backbone_v80
from chord_v80.swiglu_subcircuit.spectral_diagnostics import (
    build_token_modulation_basis_v80,
    compute_kronecker_separability_gap_v80,
    compute_passive_spectral_observables_v80,
    estimate_collector_bytes_v80,
    gather_aligned_tier_rows_v80,
    select_tier_source_indices_v80,
    serialize_passive_spectral_observables_v80,
)
from chord_v80.swiglu_subcircuit.terminal_fisher_and_kl import (
    aggregate_kl_token_metrics_v80,
    compute_signed_bridge_interaction_v80,
    compute_signed_bridge_token_metrics_v80,
    estimate_terminal_fisher_zero_backprop_v80,
    exact_terminal_fisher_matrix_v80,
    rmsnorm_jacobian_apply_t_v80,
)

__all__ = [
    "LayerSwiGLUStatsV80",
    "SwiGLULayerRefV80",
    "aggregate_kl_token_metrics_v80",
    "collect_shared_swiglu_stats_v80",
    "compute_kronecker_separability_gap_v80",
    "compute_passive_spectral_observables_v80",
    "compute_signed_bridge_interaction_v80",
    "compute_signed_bridge_token_metrics_v80",
    "estimate_collector_bytes_v80",
    "estimate_terminal_fisher_zero_backprop_v80",
    "exact_terminal_fisher_matrix_v80",
    "extract_swiglu_layers_v80",
    "forward_text_backbone_hidden_v80",
    "rmsnorm_jacobian_apply_t_v80",
    "serialize_passive_spectral_observables_v80",
]


@dataclass(frozen=True)
class SwiGLULayerRefV80:
    """Handle to a decoder layer's SwiGLU MLP and pre-MLP layernorm."""

    layer_idx: int
    layer_module: nn.Module
    mlp_module: nn.Module
    post_attn_norm: nn.Module | None
    gate_proj: nn.Linear
    up_proj: nn.Linear
    down_proj: nn.Linear
    d_model: int
    d_ff: int


@dataclass
class LayerSwiGLUStatsV80:
    """Streaming GPU sufficient statistics for one SwiGLU layer (zero ``[d_ff, d_ff]`` Grams)."""

    layer_idx: int
    d_model: int
    d_ff: int
    stat_regime: str
    down_col_norms: Tensor
    tier_token_counts: dict[str, int]
    input_cov_by_tier: dict[str, Tensor]
    output_cov_by_tier: dict[str, Tensor]
    neuron_energy_by_tier: dict[str, Tensor]
    firing_prob_by_tier: dict[str, Tensor]
    signed_sketch: Tensor
    cached_x: Tensor
    cached_y: Tensor
    cached_u_pre_mlp: Tensor | None
    cached_tier_idx: Tensor
    cached_prompt_idx: Tensor
    cached_scored_mask: Tensor | None = None
    cached_source_flat_idx_by_tier: dict[str, Tensor] = field(default_factory=dict)


def _unwrap_backbone_safe_v80(model: nn.Module) -> UnwrappedBackboneV80:
    """Unwrap text backbone safely under BOTH real tensors and ``FakeTensorMode`` (no ``data_ptr`` warnings)."""
    first_p = next(model.parameters(), None) if hasattr(model, "parameters") else None
    if first_p is not None and is_fake(first_p):
        inner = getattr(model, "model", model)
        is_vlm = hasattr(inner, "language_model")
        lm = inner.language_model if is_vlm else inner
        backbone = getattr(lm, "model", lm)
        layers = getattr(backbone, "layers", None)
        final_norm = getattr(backbone, "norm", None)
        embed = getattr(backbone, "embed_tokens", None)
        lm_head = getattr(model, "lm_head", None)
        if (
            not isinstance(layers, nn.ModuleList)
            or len(layers) == 0
            or final_norm is None
            or embed is None
            or lm_head is None
        ):
            raise ValueError(f"Incomplete FakeTensor backbone attributes on {type(model).__name__}")
        return UnwrappedBackboneV80(
            root_model=model,
            text_backbone=backbone,
            decoder_layers=layers,
            final_norm=final_norm,
            embed_tokens=embed,
            lm_head=lm_head,
            text_config=get_text_config_v80(model),
            is_vlm_wrapped=is_vlm,
            is_tied_embeddings=getattr(embed, "weight", None) is getattr(lm_head, "weight", None),
        )
    return unwrap_text_backbone_v80(model)


def extract_swiglu_layers_v80(model: nn.Module) -> tuple[UnwrappedBackboneV80, list[SwiGLULayerRefV80]]:
    """Unwrap text backbone and resolve all SwiGLU (`gate_proj`, `up_proj`, `down_proj`) decoder layers."""
    bb = _unwrap_backbone_safe_v80(model)
    refs: list[SwiGLULayerRefV80] = []
    for li, layer in enumerate(bb.decoder_layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            raise ValueError(f"Decoder layer {li} is missing `.mlp` module")
        gp = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        dp = getattr(mlp, "down_proj", None)
        if not (isinstance(gp, nn.Linear) and isinstance(up, nn.Linear) and isinstance(dp, nn.Linear)):
            raise ValueError(f"Layer {li} MLP must expose Linear gate_proj/up_proj/down_proj")
        d_ff, d_model = int(gp.weight.shape[0]), int(gp.weight.shape[1])
        if tuple(up.weight.shape) != (d_ff, d_model) or tuple(dp.weight.shape) != (d_model, d_ff):
            raise ValueError(
                f"Layer {li} SwiGLU shape mismatch: gate={tuple(gp.weight.shape)}, "
                f"up={tuple(up.weight.shape)}, down={tuple(dp.weight.shape)}"
            )
        post_attn_norm = getattr(layer, "post_attention_layernorm", None)
        refs.append(
            SwiGLULayerRefV80(
                layer_idx=li,
                layer_module=layer,
                mlp_module=mlp,
                post_attn_norm=post_attn_norm if isinstance(post_attn_norm, nn.Module) else None,
                gate_proj=gp,
                up_proj=up,
                down_proj=dp,
                d_model=d_model,
                d_ff=d_ff,
            )
        )
    return bb, refs


@torch.no_grad()
def forward_text_backbone_hidden_v80(
    model_or_bb: nn.Module | UnwrappedBackboneV80,
    input_ids: Tensor,
    *,
    max_batch_tokens: int = 2048,
) -> Tensor:
    """Run ONLY the text backbone with ``use_cache=False`` and return ``last_hidden_state`` ``[B, T, d]``.

    Inspects signature BEFORE invoking (never swallows internal ``TypeError``s) and streams prompt
    micro-batches when ``B * T > max_batch_tokens`` so 7B dense activation peaks stay strictly bounded.
    """
    bb = model_or_bb if isinstance(model_or_bb, UnwrappedBackboneV80) else _unwrap_backbone_safe_v80(model_or_bb)
    fn = bb.text_backbone.forward if isinstance(bb.text_backbone, nn.Module) else bb.text_backbone
    sig = inspect.signature(fn)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    call_kw: dict[str, Any] = {}
    if has_varkw or "use_cache" in params:
        call_kw["use_cache"] = False
    if has_varkw or "return_dict" in params:
        call_kw["return_dict"] = True

    def _run_one(ids_blk: Tensor) -> Tensor:
        out = (
            bb.text_backbone(input_ids=ids_blk, **call_kw)
            if ("input_ids" in params or has_varkw)
            else bb.text_backbone(ids_blk, **call_kw)
        )
        if isinstance(out, Tensor):
            h = out
        elif hasattr(out, "last_hidden_state"):
            h = out.last_hidden_state
        elif isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], Tensor):
            h = out[0]
        else:
            raise TypeError(f"Unsupported text_backbone output type: {type(out).__name__}")
        if not isinstance(h, Tensor) or h.ndim != 3:
            raise ValueError(f"Expected 3D [B, T, d] hidden state from text_backbone, got {type(h).__name__}")
        return h.detach()

    if input_ids.ndim == 2 and int(input_ids.shape[0]) > 1:
        b_tot, s_len = int(input_ids.shape[0]), max(1, int(input_ids.shape[1]))
        if b_tot * s_len > int(max_batch_tokens):
            b_step = max(1, int(max_batch_tokens) // s_len)
            return torch.cat([_run_one(input_ids[b0 : b0 + b_step]) for b0 in range(0, b_tot, b_step)], dim=0)
    return _run_one(input_ids)


@torch.no_grad()
def collect_shared_swiglu_stats_v80(
    model: nn.Module,
    tier_batches: Mapping[str, Tensor],
    *,
    scored_masks: Mapping[str, Tensor] | None = None,
    problem_ids: Mapping[str, Tensor] | None = None,
    sketch_dim: int = 16,
    max_cached_tokens_per_tier: int = 64,
    max_batch_tokens: int = 2048,
    eps_fire: float = 1.0e-3,
    layer_indices: Sequence[int] | None = None,
    cov_layer_indices: Sequence[int] | None = None,
    collect_input_cov: bool = True,
    collect_output_cov: bool = True,
    keep_full_final_streams: bool = True,
    max_collector_bytes: int | None = None,
    seed: int = 20260852,
) -> dict[str, Any]:
    """ONE single-pass streaming GPU forward instrumentation collector for BOTH compression & MoE tracks.

    - Executes ONLY ``text_backbone`` with ``use_cache=False`` (never invokes ``lm_head`` or KV caches).
    - Captures post-SwiGLU activations directly via ``down_proj`` pre-hook (zero MLP recomputation).
    - Allocates FP64 ``[d, d]`` covariances ONLY for ``cov_layer_indices`` (default ``(last_layer,)``),
      normalizes them in-place, and enforces optional ``max_collector_bytes`` pre-allocation gating.
    - Keeps ALL cached token tensors (`cached_x`, `cached_y`, `cached_u_pre_mlp`, `cached_final_u_pre`,
      `cached_final_h_norm`) strictly aligned on identical per-tier `[:k_keep]` slices.
    """
    bb, refs = extract_swiglu_layers_v80(model)
    selected = list(range(len(refs))) if layer_indices is None else [int(i) for i in layer_indices]
    if not selected:
        raise ValueError("layer_indices must be non-empty")
    tier_names = list(tier_batches.keys())
    if not tier_names:
        raise ValueError("tier_batches must be non-empty")

    cov_layers = {selected[-1]} if cov_layer_indices is None else {int(i) for i in cov_layer_indices}
    first_p = next(model.parameters())
    dev = first_p.device
    d_model, d_ff = refs[selected[0]].d_model, refs[selected[0]].d_ff
    r_sk = min(max(1, int(sketch_dim)), d_model)
    tot_batch_toks = sum(int(b.numel()) for b in tier_batches.values())
    est_bytes = estimate_collector_bytes_v80(
        n_selected_layers=len(selected),
        n_cov_layers=len(cov_layers.intersection(selected)),
        n_tiers=len(tier_names),
        d_model=d_model,
        d_ff=d_ff,
        sketch_dim=r_sk,
        max_cached_tokens_per_tier=max(1, int(max_cached_tokens_per_tier)),
        collect_input_cov=collect_input_cov,
        collect_output_cov=collect_output_cov,
        total_tokens=tot_batch_toks,
        hidden_elem_bytes=int(first_p.element_size()),
        keep_full_final_streams=keep_full_final_streams,
    )
    if max_collector_bytes is not None and est_bytes > int(max_collector_bytes):
        raise MemoryError(
            f"Collector byte admission failed: est {est_bytes:,} B > max_collector_bytes={int(max_collector_bytes):,} B"
        )

    inv_sr = 1.0 / math.sqrt(float(r_sk))
    if is_fake(first_p):
        q_sketch = torch.randn((d_model, r_sk), device=dev, dtype=torch.float64) * inv_sr
    else:
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        q_sketch = torch.randn((d_model, r_sk), generator=gen, device=dev, dtype=torch.float64) * inv_sr

    layer_acc: dict[int, dict[str, Any]] = {}
    for li in selected:
        ref = refs[li]
        wd64 = ref.down_proj.weight.detach().to(torch.float64)
        do_cov = li in cov_layers
        dm = ref.d_model
        layer_acc[li] = {
            "ref": ref,
            "down_norms": torch.sqrt(wd64.square().sum(dim=0).clamp_min(0.0)),
            "down_sk": wd64.transpose(0, 1) @ q_sketch,
            "do_cov": do_cov,
            "counts": {t: 0 for t in tier_names},
            "cx": {t: torch.zeros((dm, dm), device=dev, dtype=torch.float64) for t in tier_names}
            if (do_cov and collect_input_cov)
            else {},
            "my": {t: torch.zeros((dm, dm), device=dev, dtype=torch.float64) for t in tier_names}
            if (do_cov and collect_output_cov)
            else {},
            "energy": {t: torch.zeros((ref.d_ff,), device=dev, dtype=torch.float64) for t in tier_names},
            "fire": {t: torch.zeros((ref.d_ff,), device=dev, dtype=torch.float64) for t in tier_names},
            "signed_sk": torch.zeros((ref.d_ff, r_sk), device=dev, dtype=torch.float64),
            "tot_tok": 0,
            "buf_x": [],
            "buf_y": [],
            "buf_u_pre": [],
            "buf_t": [],
            "buf_p": [],
        }

    final_u_pre: dict[str, Tensor] = {}
    final_h_norm: dict[str, Tensor] = {}
    cached_final_u_list: list[Tensor] = []
    cached_final_h_list: list[Tensor] = []
    cached_final_t_list: list[Tensor] = []
    cached_final_s_list: list[Tensor] = []
    cached_final_p_list: list[Tensor] = []
    final_u_chunks: dict[str, list[Tensor]] = {t: [] for t in tier_names}
    final_h_chunks: dict[str, list[Tensor]] = {t: [] for t in tier_names}
    cur_tier_box: list[str] = [""]
    cur_tidx_box: list[int] = [0]
    cur_mask_box: list[Tensor | None] = [None]
    cur_pid_box: list[Tensor | None] = [None]
    cur_src_box: list[Tensor] = []
    cur_span_box: list[tuple[int, int]] = [(0, 0)]
    cur_seq_len_box: list[int] = [1]
    cur_prompt_base_box: list[int] = [0]
    tier_src_flat_by_tier: dict[str, Tensor] = {}
    hooks: list[Any] = []

    def _make_pre_mlp_norm_hook(li: int) -> Any:
        acc = layer_acc[li]
        ref: SwiGLULayerRefV80 = acc["ref"]

        def _pre_hook(_mod: nn.Module, inp: tuple[Tensor, ...]) -> None:
            flat = inp[0].detach().reshape(-1, ref.d_model)
            lo, hi = cur_span_box[0]
            if acc["tu"] is None:
                acc["tu"] = torch.zeros((int(cur_src_box[0].numel()), ref.d_model), device=dev, dtype=flat.dtype)
            acc["tu"] = gather_aligned_tier_rows_v80(flat, cur_src_box[0], lo, hi, acc["tu"])

        return _pre_hook

    def _make_down_pre_hook(li: int) -> Any:
        acc = layer_acc[li]
        ref: SwiGLULayerRefV80 = acc["ref"]

        def _pre_hook(_mod: nn.Module, inp: tuple[Tensor, ...]) -> None:
            t_name = cur_tier_box[0]
            a_flat = inp[0].detach().reshape(-1, ref.d_ff)
            n_t = int(a_flat.shape[0])
            sc_m = cur_mask_box[0]
            dn2 = acc["down_norms"].square()
            e_acc, f_acc = acc["energy"][t_name], acc["fire"][t_name]
            tok_step = max(1, min(n_t, 64))
            pos_base = acc["tot_tok"]
            mod_sum = torch.zeros((r_sk, ref.d_ff), device=dev, dtype=torch.float64)
            for s0 in range(0, n_t, tok_step):
                s1 = min(n_t, s0 + tok_step)
                a_s = a_flat[s0:s1].to(torch.float64)
                if sc_m is not None:
                    w_s = sc_m[s0:s1].to(torch.float64).unsqueeze(1)
                    a_s = a_s * w_s
                    f_blk = ((a_s.abs() > float(eps_fire)).to(torch.float64) * w_s).sum(dim=0)
                else:
                    f_blk = (a_s.abs() > float(eps_fire)).to(torch.float64).sum(dim=0)
                e_acc.add_(a_s.square().sum(dim=0) * dn2)
                f_acc.add_(f_blk)
                phi_b = build_token_modulation_basis_v80(pos_base + s0, s1 - s0, r_sk, dev)
                mod_sum.add_(phi_b.transpose(0, 1) @ a_s)
            acc["signed_sk"].add_(mod_sum.transpose(0, 1) * acc["down_sk"])

        return _pre_hook

    def _make_mlp_hook(li: int) -> Any:
        acc = layer_acc[li]
        ref: SwiGLULayerRefV80 = acc["ref"]

        def _hook(_mod: nn.Module, inp: tuple[Tensor, ...], out: Tensor) -> None:
            t_name = cur_tier_box[0]
            x_flat = inp[0].detach().reshape(-1, ref.d_model)
            y_flat = out.detach().reshape(-1, ref.d_model)
            n_t = int(x_flat.shape[0])
            sc_m = cur_mask_box[0]
            acc["counts"][t_name] += n_t
            acc["tot_tok"] += n_t
            cnt_add = sc_m.to(torch.float64).sum() if sc_m is not None else float(n_t)
            acc["eff_counts"][t_name].add_(cnt_add)
            acc["eff_tot"].add_(cnt_add)
            if acc["do_cov"]:
                w_cov = sc_m.to(torch.float64).unsqueeze(1) if sc_m is not None else None
                if collect_input_cov:
                    x64 = x_flat.to(torch.float64) * w_cov if w_cov is not None else x_flat.to(torch.float64)
                    acc["cx"][t_name].add_(x64.transpose(0, 1) @ x64)
                if collect_output_cov:
                    y64 = y_flat.to(torch.float64) * w_cov if w_cov is not None else y_flat.to(torch.float64)
                    acc["my"][t_name].add_(y64.transpose(0, 1) @ y64)
            lo, hi = cur_span_box[0]
            src_t = cur_src_box[0]
            if acc["tx"] is None:
                k_s = int(src_t.numel())
                acc["tx"] = torch.zeros((k_s, ref.d_model), device=dev, dtype=x_flat.dtype)
                acc["ty"] = torch.zeros((k_s, ref.d_model), device=dev, dtype=y_flat.dtype)
                acc["tp"] = torch.zeros((k_s,), device=dev, dtype=torch.int64)
                acc["ts"] = torch.ones((k_s,), device=dev, dtype=torch.bool)
            acc["tx"] = gather_aligned_tier_rows_v80(x_flat, src_t, lo, hi, acc["tx"])
            acc["ty"] = gather_aligned_tier_rows_v80(y_flat, src_t, lo, hi, acc["ty"])
            pid_c = cur_pid_box[0]
            p_blk = (
                pid_c
                if pid_c is not None
                else (torch.arange(n_t, device=dev, dtype=torch.int64) // max(1, cur_seq_len_box[0]))
                + cur_prompt_base_box[0]
            )
            acc["tp"] = gather_aligned_tier_rows_v80(p_blk, src_t, lo, hi, acc["tp"])
            if sc_m is not None:
                acc["ts"] = gather_aligned_tier_rows_v80(sc_m, src_t, lo, hi, acc["ts"])

        return _hook

    final_tier_bufs: dict[str, Any] = {"fu": None, "fh": None, "fp": None, "fs": None}

    def _final_norm_hook(_mod: nn.Module, inp: tuple[Tensor, ...], out: Tensor) -> None:
        t_name = cur_tier_box[0]
        u_flat = inp[0].detach().reshape(-1, d_model)
        h_flat = out.detach().reshape(-1, d_model)
        if keep_full_final_streams:
            final_u_chunks[t_name].append(u_flat)
            final_h_chunks[t_name].append(h_flat)
        lo, hi = cur_span_box[0]
        src_t = cur_src_box[0]
        if final_tier_bufs["fu"] is None:
            k_s = int(src_t.numel())
            final_tier_bufs["fu"] = torch.zeros((k_s, d_model), device=dev, dtype=u_flat.dtype)
            final_tier_bufs["fh"] = torch.zeros((k_s, d_model), device=dev, dtype=h_flat.dtype)
            final_tier_bufs["fp"] = torch.zeros((k_s,), device=dev, dtype=torch.int64)
            final_tier_bufs["fs"] = torch.ones((k_s,), device=dev, dtype=torch.bool)
        final_tier_bufs["fu"] = gather_aligned_tier_rows_v80(u_flat, src_t, lo, hi, final_tier_bufs["fu"])
        final_tier_bufs["fh"] = gather_aligned_tier_rows_v80(h_flat, src_t, lo, hi, final_tier_bufs["fh"])
        pid_c, sc_m = cur_pid_box[0], cur_mask_box[0]
        p_blk = (
            pid_c
            if pid_c is not None
            else (torch.arange(int(u_flat.shape[0]), device=dev, dtype=torch.int64) // max(1, cur_seq_len_box[0]))
            + cur_prompt_base_box[0]
        )
        final_tier_bufs["fp"] = gather_aligned_tier_rows_v80(p_blk, src_t, lo, hi, final_tier_bufs["fp"])
        if sc_m is not None:
            final_tier_bufs["fs"] = gather_aligned_tier_rows_v80(sc_m, src_t, lo, hi, final_tier_bufs["fs"])

    for li in selected:
        layer_acc[li]["eff_counts"] = {t: torch.zeros((), device=dev, dtype=torch.float64) for t in tier_names}
        layer_acc[li]["eff_tot"] = torch.zeros((), device=dev, dtype=torch.float64)
        layer_acc[li]["buf_s"] = []
        layer_acc[li]["tx"] = layer_acc[li]["ty"] = layer_acc[li]["tu"] = None
        layer_acc[li]["tp"] = layer_acc[li]["ts"] = None

    try:
        for li in selected:
            ref = refs[li]
            if ref.post_attn_norm is not None:
                hooks.append(ref.post_attn_norm.register_forward_pre_hook(_make_pre_mlp_norm_hook(li)))
            hooks.append(ref.down_proj.register_forward_pre_hook(_make_down_pre_hook(li)))
            hooks.append(ref.mlp_module.register_forward_hook(_make_mlp_hook(li)))
        hooks.append(bb.final_norm.register_forward_hook(_final_norm_hook))
        prompt_offset = 0
        cap_tier = max(1, int(max_cached_tokens_per_tier))
        for t_idx, t_name in enumerate(tier_names):
            cur_tier_box[0], cur_tidx_box[0] = t_name, t_idx
            batch = tier_batches[t_name].to(device=dev)
            sc_full = (
                scored_masks[t_name].to(device=dev, dtype=torch.bool)
                if (scored_masks is not None and t_name in scored_masks)
                else None
            )
            pid_full = (
                problem_ids[t_name].to(device=dev, dtype=torch.int64)
                if (problem_ids is not None and t_name in problem_ids)
                else None
            )
            src_t, _ = select_tier_source_indices_v80(batch, sc_full, cap_tier, dev)
            tier_src_flat_by_tier[t_name] = src_t
            cur_src_box[:] = [src_t]
            final_tier_bufs["fu"] = final_tier_bufs["fh"] = final_tier_bufs["fp"] = final_tier_bufs["fs"] = None
            for li in selected:
                layer_acc[li]["tx"] = layer_acc[li]["ty"] = layer_acc[li]["tu"] = None
                layer_acc[li]["tp"] = layer_acc[li]["ts"] = None
            b_rows = int(batch.shape[0]) if batch.ndim >= 2 else 1
            seq_l = int(batch.shape[1]) if batch.ndim >= 2 else int(batch.numel())
            cur_seq_len_box[0] = seq_l
            b_step = max(1, int(max_batch_tokens) // max(1, seq_l)) if batch.ndim >= 2 else 1
            for b0 in range(0, b_rows, b_step):
                b1 = min(b_rows, b0 + b_step)
                sub_b = batch[b0:b1] if batch.ndim >= 2 else batch
                n_sub = int(sub_b.numel())
                sc_sub = sc_full[b0:b1] if (sc_full is not None and batch.ndim >= 2) else sc_full
                pid_sub = pid_full[b0:b1] if (pid_full is not None and batch.ndim >= 2) else pid_full
                cur_mask_box[0] = sc_sub.reshape(-1) if sc_sub is not None else None
                cur_prompt_base_box[0] = prompt_offset + b0
                cur_pid_box[0] = (pid_sub.reshape(-1) + prompt_offset) if pid_sub is not None else None
                lo = b0 * seq_l if batch.ndim >= 2 else 0
                cur_span_box[0] = (lo, lo + n_sub)
                _ = forward_text_backbone_hidden_v80(bb, sub_b, max_batch_tokens=max_batch_tokens)
            k_s = int(src_t.numel())
            t_vec = torch.full((k_s,), t_idx, device=dev, dtype=torch.int64)
            for li in selected:
                acc = layer_acc[li]
                acc["buf_x"].append(acc["tx"])
                acc["buf_y"].append(acc["ty"])
                if acc["tu"] is not None:
                    acc["buf_u_pre"].append(acc["tu"])
                acc["buf_t"].append(t_vec)
                acc["buf_p"].append(acc["tp"])
                acc["buf_s"].append(acc["ts"])
                acc["tx"] = acc["ty"] = acc["tu"] = acc["tp"] = acc["ts"] = None
            cached_final_u_list.append(final_tier_bufs["fu"])
            cached_final_h_list.append(final_tier_bufs["fh"])
            cached_final_t_list.append(t_vec)
            cached_final_p_list.append(final_tier_bufs["fp"])
            cached_final_s_list.append(final_tier_bufs["fs"])
            final_tier_bufs["fu"] = final_tier_bufs["fh"] = final_tier_bufs["fp"] = final_tier_bufs["fs"] = None
            prompt_offset += b_rows
            if keep_full_final_streams:
                final_u_pre[t_name] = torch.cat(final_u_chunks[t_name], dim=0)
                final_h_norm[t_name] = torch.cat(final_h_chunks[t_name], dim=0)
                final_u_chunks[t_name].clear()
                final_h_chunks[t_name].clear()
    finally:
        for h in hooks:
            h.remove()

    layer_stats: dict[int, LayerSwiGLUStatsV80] = {}
    for li in selected:
        acc, ref = layer_acc[li], layer_acc[li]["ref"]
        for t_name in tier_names:
            cnt_t = acc["eff_counts"][t_name].clamp_min(1.0)
            if t_name in acc["cx"]:
                acc["cx"][t_name].div_(cnt_t)
            if t_name in acc["my"]:
                acc["my"][t_name].div_(cnt_t)
            acc["energy"][t_name].div_(cnt_t)
            acc["fire"][t_name].div_(cnt_t)
        acc["signed_sk"].div_(acc["eff_tot"].clamp_min(1.0))
        cached_u_pre = torch.cat(acc["buf_u_pre"], dim=0) if acc["buf_u_pre"] else None
        layer_stats[li] = LayerSwiGLUStatsV80(
            layer_idx=li,
            d_model=ref.d_model,
            d_ff=ref.d_ff,
            stat_regime="strict_zero_backprop_forward",
            down_col_norms=acc["down_norms"],
            tier_token_counts=dict(acc["counts"]),
            input_cov_by_tier=acc["cx"],
            output_cov_by_tier=acc["my"],
            neuron_energy_by_tier=acc["energy"],
            firing_prob_by_tier=acc["fire"],
            signed_sketch=acc["signed_sk"],
            cached_x=torch.cat(acc["buf_x"], dim=0),
            cached_y=torch.cat(acc["buf_y"], dim=0),
            cached_u_pre_mlp=cached_u_pre,
            cached_tier_idx=torch.cat(acc["buf_t"], dim=0),
            cached_prompt_idx=torch.cat(acc["buf_p"], dim=0),
            cached_scored_mask=torch.cat(acc["buf_s"], dim=0),
            cached_source_flat_idx_by_tier=dict(tier_src_flat_by_tier),
        )
    return {
        "stat_regime": "strict_zero_backprop_forward",
        "tier_names": tier_names,
        "estimated_collector_bytes": est_bytes,
        "layer_stats": layer_stats,
        "final_u_pre": final_u_pre,
        "final_h_norm": final_h_norm,
        "cached_final_u_pre": torch.cat(cached_final_u_list, dim=0),
        "cached_final_h_norm": torch.cat(cached_final_h_list, dim=0),
        "cached_final_tier_idx": torch.cat(cached_final_t_list, dim=0),
        "cached_final_scored_mask": torch.cat(cached_final_s_list, dim=0),
        "cached_final_problem_ids": torch.cat(cached_final_p_list, dim=0),
        "cached_source_flat_idx_by_tier": dict(tier_src_flat_by_tier),
    }
