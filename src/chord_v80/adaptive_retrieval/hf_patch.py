# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Transactional HuggingFace model patching and unpatching for adaptive dyadic retrieval."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torch import Tensor

from chord_v80.adaptive_retrieval.config import AdaptiveDyadicConfigV80
from chord_v80.adaptive_retrieval.hf_utils import (
    _chord_v80_compact_mask_pre_hook,
    _get_hf_text_model,
    _Qwen35PureLinearAttnWrapperV80,
    _remove_compact_mask_hook,
)
from chord_v80.adaptive_retrieval.hf_wrapper import AdaptiveDyadicHFAttentionWrapperV80


def patch_hf_model_adaptive_dyadic_v80(
    model: nn.Module,
    cfg: AdaptiveDyadicConfigV80,
    *,
    max_seqlen: int,
) -> list[AdaptiveDyadicHFAttentionWrapperV80]:
    """Transactionally patch full-attention layers, compact 2D mask bypass, and pure linear-attn wrapper."""
    text_model = _get_hf_text_model(model)
    layers = text_model.layers
    installed: list[tuple[nn.Module, nn.Module]] = []
    installed_linear: list[tuple[nn.Module, nn.Module]] = []
    wrappers: list[AdaptiveDyadicHFAttentionWrapperV80] = []
    hook_installed = False
    try:
        for idx, layer in enumerate(layers):
            if hasattr(layer, "self_attn") and isinstance(layer.self_attn, nn.Module):
                orig = layer.self_attn
                if isinstance(orig, AdaptiveDyadicHFAttentionWrapperV80):
                    orig = orig.orig_attn
                w = AdaptiveDyadicHFAttentionWrapperV80(orig, idx, cfg, max_seqlen)
                layer.self_attn = w
                installed.append((layer, orig))
                wrappers.append(w)
            if hasattr(layer, "linear_attn") and isinstance(layer.linear_attn, nn.Module):
                orig_lin = layer.linear_attn
                if isinstance(orig_lin, _Qwen35PureLinearAttnWrapperV80):
                    orig_lin = orig_lin.orig_linear_attn
                if type(orig_lin).__name__ == "Qwen3_5GatedDeltaNet":
                    layer.linear_attn = _Qwen35PureLinearAttnWrapperV80(orig_lin)
                    installed_linear.append((layer, orig_lin))
        if not wrappers:
            raise ValueError("No `self_attn` full-attention modules found to patch!")
        _remove_compact_mask_hook(text_model)
        if getattr(getattr(text_model, "config", None), "layer_types", None):
            text_model._chord_v80_mask_hook_handle = text_model.register_forward_pre_hook(
                _chord_v80_compact_mask_pre_hook, with_kwargs=True
            )
            hook_installed = True
        elif hasattr(text_model, "_update_causal_mask"):
            text_model._chord_v80_orig_update_causal_mask = text_model._update_causal_mask

            def _compact_update_causal_mask(attention_mask: Tensor | None, *a: Any, **kw: Any) -> Tensor | None:
                if attention_mask is not None and (not isinstance(attention_mask, Tensor) or attention_mask.ndim != 2):
                    raise ValueError(
                        "Unsupported non-2D attention_mask: only None or compact 2D [B, K] masks "
                        "are supported (`R3-05`, `R3-08`)."
                    )
                return attention_mask

            text_model._update_causal_mask = _compact_update_causal_mask
            hook_installed = True
        return wrappers
    except Exception:
        if hook_installed:
            _remove_compact_mask_hook(text_model)
        for layer, orig in installed:
            layer.self_attn = orig
        for layer, orig_lin in installed_linear:
            layer.linear_attn = orig_lin
        raise


def unpatch_hf_model_v80(model: nn.Module) -> None:
    """Restore original `self_attn`/`linear_attn` modules and remove compact-mask hooks cleanly."""
    text_model = _get_hf_text_model(model)
    _remove_compact_mask_hook(text_model)
    for layer in text_model.layers:
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, AdaptiveDyadicHFAttentionWrapperV80):
            layer.self_attn = layer.self_attn.orig_attn
        if hasattr(layer, "linear_attn") and isinstance(layer.linear_attn, _Qwen35PureLinearAttnWrapperV80):
            layer.linear_attn = layer.linear_attn.orig_linear_attn
