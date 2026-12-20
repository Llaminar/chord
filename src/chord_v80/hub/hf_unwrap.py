# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unified HuggingFace text-backbone unwrapper (Qwen2 / Qwen3.5 LM / Qwen3.5 VLM) & dtype selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class UnwrappedBackboneV80:
    """Resolved text-backbone handles for CausalLM or ConditionalGeneration (VLM) wrappers."""

    root_model: nn.Module
    text_backbone: nn.Module
    decoder_layers: nn.ModuleList
    final_norm: nn.Module
    embed_tokens: nn.Module
    lm_head: nn.Module
    text_config: Any
    is_vlm_wrapped: bool
    is_tied_embeddings: bool


def get_text_config_v80(model_or_config: Any) -> Any:
    """Extract the text sub-config from either a VLM composite config or a plain CausalLM config."""
    cfg = getattr(model_or_config, "config", model_or_config)
    text_cfg = getattr(cfg, "text_config", None)
    return text_cfg if text_cfg is not None else cfg


def unwrap_text_backbone_v80(model: nn.Module) -> UnwrappedBackboneV80:
    """Unwrap ``Qwen2ForCausalLM``, ``Qwen3_5ForCausalLM``, or ``Qwen3_5ForConditionalGeneration``.

    Supports:
      - Standard CausalLM: ``model.model.{layers, norm, embed_tokens}`` + ``model.lm_head``
      - VLM ConditionalGeneration: ``model.model.language_model.{layers, norm, embed_tokens}``
        (or ``model.language_model.model.{...}``) + ``model.lm_head``
    """
    inner = getattr(model, "model", None)
    is_vlm = False
    backbone: nn.Module | None = None

    if inner is not None and hasattr(inner, "language_model"):
        lm = inner.language_model
        backbone = getattr(lm, "model", lm)
        is_vlm = True
    elif hasattr(model, "language_model"):
        lm = model.language_model
        backbone = getattr(lm, "model", lm)
        is_vlm = True
    elif inner is not None and hasattr(inner, "layers"):
        backbone = inner
    elif hasattr(model, "layers"):
        backbone = model

    if backbone is None or not hasattr(backbone, "layers"):
        raise ValueError(f"Unsupported model structure for backbone unwrapping: {type(model).__name__}")

    layers = backbone.layers
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        raise ValueError(f"Expected non-empty nn.ModuleList for decoder layers, got {type(layers).__name__}")

    final_norm = getattr(backbone, "norm", None)
    if final_norm is None:
        raise ValueError(f"Backbone {type(backbone).__name__} is missing final `.norm` module")

    embed = getattr(backbone, "embed_tokens", None)
    if embed is None and hasattr(model, "get_input_embeddings"):
        embed = model.get_input_embeddings()
    if embed is None:
        raise ValueError(f"Model {type(model).__name__} is missing input embeddings")

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise ValueError(f"Model {type(model).__name__} is missing output lm_head")

    w_in = getattr(embed, "weight", None)
    w_out = getattr(lm_head, "weight", None)
    tied = isinstance(w_in, torch.Tensor) and isinstance(w_out, torch.Tensor) and (w_in.data_ptr() == w_out.data_ptr())

    return UnwrappedBackboneV80(
        root_model=model,
        text_backbone=backbone,
        decoder_layers=layers,
        final_norm=final_norm,
        embed_tokens=embed,
        lm_head=lm_head,
        text_config=get_text_config_v80(model),
        is_vlm_wrapped=is_vlm,
        is_tied_embeddings=tied,
    )


def select_runtime_dtype_v80(
    device: torch.device | str,
    *,
    requested: str = "auto",
    compute_capability: tuple[int, int] | None = None,
) -> torch.dtype:
    """Select native hardware dtype: FP16 on Turing (sm_75 / Tesla T4), BF16 on Ampere/Ada+ (L4/A100)."""
    req = requested.strip().lower()
    if req in ("bf16", "bfloat16"):
        return torch.bfloat16
    if req in ("fp16", "float16"):
        return torch.float16
    if req in ("fp32", "float32"):
        return torch.float32
    if req in ("fp64", "float64"):
        return torch.float64
    if req != "auto":
        raise ValueError(f"Unsupported dtype request {requested!r}; expected auto|bf16|fp16|fp32|fp64")

    dev = torch.device(device)
    if dev.type != "cuda":
        return torch.float32
    if compute_capability is not None:
        major = int(compute_capability[0])
    elif torch.cuda.is_available():
        major = int(torch.cuda.get_device_capability(dev)[0])
    else:
        return torch.float16
    return torch.bfloat16 if major >= 8 else torch.float16
