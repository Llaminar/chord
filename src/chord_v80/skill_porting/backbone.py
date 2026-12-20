# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unified model introspection (Qwen2 / Qwen3.5 LM & VLM / miniature) and endpoint capture."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn

from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
from chord_v80.skill_porting.config import load_v73_transport_deps


def unwrap_causal_backbone_v73(model: nn.Module) -> nn.Module:
    """Unwrap text backbone from ``Qwen2ForCausalLM``, ``Qwen3_5ForCausalLM``,
    ``Qwen3_5ForConditionalGeneration`` (``.model.language_model``), or Chord miniature models."""
    from torch._subclasses.fake_tensor import FakeTensor

    first_p = next(model.parameters(), None)
    if not isinstance(first_p, FakeTensor):
        try:
            return unwrap_text_backbone_v80(model).text_backbone
        except ValueError:
            pass
    m_inner = getattr(model, "model", None)
    if m_inner is not None:
        lm_inner = getattr(m_inner, "language_model", None)
        if lm_inner is not None and (hasattr(lm_inner, "layers") or hasattr(lm_inner, "embed_tokens")):
            return lm_inner
        if hasattr(m_inner, "layers") or hasattr(m_inner, "embed_tokens"):
            return m_inner
    lm_direct = getattr(model, "language_model", None)
    if lm_direct is not None and (hasattr(lm_direct, "layers") or hasattr(lm_direct, "embed_tokens")):
        return lm_direct
    tr = getattr(model, "transformer", None)
    if tr is not None:
        return tr
    if hasattr(model, "forward_hidden") and (hasattr(model, "layers") or hasattr(model, "ffns")):
        return model
    raise RuntimeError(
        f"Unsupported model type {type(model).__name__}: cannot locate text backbone "
        "(.model.language_model, .model, .transformer, or .forward_hidden)"
    )


def get_decoder_layers_v73(model: nn.Module) -> nn.ModuleList:
    """Return the ``nn.ModuleList`` of decoder layers (or FFN blocks for miniature models)."""
    bb = unwrap_causal_backbone_v73(model)
    for attr in ("layers", "h", "blocks", "ffns"):
        layers = getattr(bb, attr, None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return layers
    raise RuntimeError(f"Backbone {type(bb).__name__} does not expose a non-empty nn.ModuleList of layers")


def get_ffn_down_proj_v73(layer: nn.Module) -> nn.Linear:
    """Return the FFN output/down-projection ``nn.Linear`` of a decoder layer or FFN block."""
    direct = getattr(layer, "down_proj", None)
    if isinstance(direct, nn.Linear):
        return direct
    for mlp_attr in ("mlp", "feed_forward", "ffn"):
        mlp = getattr(layer, mlp_attr, None)
        if mlp is None:
            continue
        for proj_attr in ("down_proj", "w2", "c_proj", "fc2"):
            proj = getattr(mlp, proj_attr, None)
            if isinstance(proj, nn.Linear):
                return proj
    raise RuntimeError(f"Layer {type(layer).__name__} does not expose an nn.Linear FFN down-projection")


def get_lm_head_weights_v73(model: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(lm_head.weight, lm_head.bias)`` from HF or miniature models."""
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        head = get_out()
        if head is not None and hasattr(head, "weight"):
            return head.weight, getattr(head, "bias", None)
    head = getattr(model, "lm_head", None)
    if head is not None and hasattr(head, "weight"):
        return head.weight, getattr(head, "bias", None)
    raise RuntimeError(f"Model {type(model).__name__} does not expose lm_head / output embeddings")


@torch.no_grad()
def forward_backbone_hidden_v73(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run hidden-only forward pass ``[B, T, d]`` WITHOUT invoking ``lm_head`` on ``[B, T, V]``!"""
    bb = unwrap_causal_backbone_v73(model)
    if hasattr(bb, "forward_hidden"):
        return bb.forward_hidden(input_ids)
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False, "return_dict": True}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    out = bb(**kwargs)
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return out[0]
    raise RuntimeError(f"Unexpected backbone output type: {type(out).__name__}")


def match_relative_layer_indices_v73(
    num_layers_source: int,
    num_layers_target: int,
    num_graft_layers: int,
) -> list[tuple[int, int]]:
    """Map the top ``num_graft_layers`` target layers ``l_B`` to matched relative-depth source layers
    ``l_A = round(l_B * (L_A - 1) / (L_B - 1))`` (returns list of ``(l_B, l_A)`` pairs)."""
    usp73, _ = load_v73_transport_deps()
    usp73._check_int(num_layers_source, "num_layers_source", min_val=1)
    usp73._check_int(num_layers_target, "num_layers_target", min_val=1)
    usp73._check_int(num_graft_layers, "num_graft_layers", min_val=0, max_val=num_layers_target)
    if num_graft_layers == 0:
        return []
    pairs: list[tuple[int, int]] = []
    start_b = num_layers_target - num_graft_layers
    for l_b in range(start_b, num_layers_target):
        if num_layers_target == 1 or num_layers_source == 1:
            l_a = 0
        else:
            l_a = int(round(float(l_b) * float(num_layers_source - 1) / float(num_layers_target - 1)))
            l_a = max(0, min(num_layers_source - 1, l_a))
        pairs.append((l_b, l_a))
    return pairs


@torch.no_grad()
def _select_endpoint_index_device(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-device last-active-token index handling BOTH left- and right-padding (ZERO ``.item()``!)."""
    dev = input_ids.device
    bsz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if attention_mask is None:
        return (
            torch.full((bsz,), t_len - 1, device=dev, dtype=torch.int64),
            torch.ones((bsz,), device=dev, dtype=torch.bool),
        )
    active = attention_mask > 0
    has_active = active.any(dim=1)
    pos = torch.arange(t_len, device=dev, dtype=torch.int64).unsqueeze(0)
    last_idx = (active.to(torch.int64) * pos).amax(dim=1)
    return last_idx, has_active


@torch.no_grad()
def capture_endpoint_layer_and_event_tensors_v73(
    model: nn.Module,
    tokenized_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    event_token_ids: torch.Tensor,
    layer_indices: Sequence[int],
    *,
    capture_ffn_inputs: bool = False,
    vocab_chunk_size: int = 4096,
) -> dict[str, Any]:
    """Single-pass endpoint feature, layer residual, FFN down-proj I/O, and ``#786`` chunked ``< V``
    event-logit collector for any HF or miniature model (handles left/right padding cleanly,
    frees full ``[B, T, d]`` buffers immediately, and removes all forward hooks in ``finally:``)."""
    usp73, _ = load_v73_transport_deps()
    if len(tokenized_prompts) == 0:
        raise ValueError("tokenized_prompts must be non-empty")
    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    layers = get_decoder_layers_v73(model)
    unique_layers = sorted({int(i) for i in layer_indices})

    layer_res_buf: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in unique_layers}
    ffn_in_buf: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in unique_layers}
    ffn_out_buf: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in unique_layers}
    final_h_list: list[torch.Tensor] = []
    event_z_list: list[torch.Tensor] = []

    cur_last_idx: list[torch.Tensor] = []
    cur_batch_ar: list[torch.Tensor] = []
    cur_has_act: list[torch.Tensor] = []
    handles: list[Any] = []

    def _make_layer_hook(l_idx: int, is_direct_ffn: bool) -> Callable[..., None]:
        def _hook(_mod: nn.Module, inp: Any, out: Any) -> None:
            out_t = out[0] if isinstance(out, (tuple, list)) else out
            h_t = (inp[0] + out_t) if is_direct_ffn else out_t
            sel = h_t[cur_batch_ar[0], cur_last_idx[0], :].detach().clone()
            layer_res_buf[l_idx].append(
                torch.where(cur_has_act[0].unsqueeze(-1), sel, torch.full_like(sel, float("nan")))
            )

        return _hook

    def _make_down_hook(l_idx: int) -> Callable[..., None]:
        def _hook(_mod: nn.Module, inp: Any, out: Any) -> None:
            x_in = inp[0] if isinstance(inp, (tuple, list)) else inp
            y_out = out[0] if isinstance(out, (tuple, list)) else out
            if capture_ffn_inputs:
                sel_in = x_in[cur_batch_ar[0], cur_last_idx[0], :].detach().clone()
                ffn_in_buf[l_idx].append(
                    torch.where(cur_has_act[0].unsqueeze(-1), sel_in, torch.full_like(sel_in, float("nan")))
                )
            sel_out = y_out[cur_batch_ar[0], cur_last_idx[0], :].detach().clone()
            ffn_out_buf[l_idx].append(
                torch.where(cur_has_act[0].unsqueeze(-1), sel_out, torch.full_like(sel_out, float("nan")))
            )

        return _hook

    try:
        for l_idx in unique_layers:
            is_direct = isinstance(getattr(layers[l_idx], "down_proj", None), nn.Linear)
            handles.append(layers[l_idx].register_forward_hook(_make_layer_hook(l_idx, is_direct)))
            handles.append(get_ffn_down_proj_v73(layers[l_idx]).register_forward_hook(_make_down_hook(l_idx)))

        ev_dev = event_token_ids.to(device=dev, dtype=torch.int64)
        for inp_raw, mask_raw in tokenized_prompts:
            if (
                mask_raw is not None
                and isinstance(mask_raw, torch.Tensor)
                and mask_raw.device.type == "cpu"
                and not torch._subclasses.fake_tensor.is_fake(mask_raw)
                and bool(((mask_raw > 0).sum(dim=1) < 1).any())
            ):
                raise ValueError("Prompt batch has zero active attention_mask tokens")
            inp = inp_raw.to(device=dev, dtype=torch.int64)
            mask = None if mask_raw is None else mask_raw.to(device=dev)
            last_idx, has_act = _select_endpoint_index_device(inp, mask)
            batch_ar = torch.arange(int(inp.shape[0]), device=dev, dtype=torch.int64)
            cur_last_idx[:] = [last_idx]
            cur_batch_ar[:] = [batch_ar]
            cur_has_act[:] = [has_act]

            h_full = forward_backbone_hidden_v73(model, inp, attention_mask=mask)
            h_sel = h_full[batch_ar, last_idx, :].detach().clone()
            h_last = torch.where(has_act.unsqueeze(-1), h_sel, torch.full_like(h_sel, float("nan")))
            del h_full
            z_ev = usp73.extract_chunked_event_logits_v73(
                h_last, w_head, ev_dev, lm_head_bias=b_head, vocab_chunk_size=vocab_chunk_size
            )
            final_h_list.append(h_last)
            event_z_list.append(z_ev)
    finally:
        for h_ref in handles:
            h_ref.remove()

    return {
        "final_hidden": torch.cat(final_h_list, dim=0),
        "event_logits": torch.cat(event_z_list, dim=0),
        "layer_residuals": {l_idx: torch.cat(layer_res_buf[l_idx], dim=0) for l_idx in unique_layers},
        "ffn_inputs": (
            {l_idx: torch.cat(ffn_in_buf[l_idx], dim=0) for l_idx in unique_layers}
            if capture_ffn_inputs
            else {}
        ),
        "ffn_outputs": {l_idx: torch.cat(ffn_out_buf[l_idx], dim=0) for l_idx in unique_layers},
    }
