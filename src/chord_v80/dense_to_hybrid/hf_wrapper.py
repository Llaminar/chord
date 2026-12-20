# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Non-invasive HF Intra-Layer KV-Group Split wrapper, transactional patching, and hidden capture."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.archive_split import intra_layer_group_split_attention_v80
from chord_v80.dense_to_hybrid.design_d import DesignDRankPParamsV80
from chord_v80.dense_to_hybrid.ledgers import GroupRoutingSpecV80
from chord_v80.dense_to_hybrid.validators import _validate_int_strict
from chord_v80.hub.hf_unwrap import get_text_config_v80


def _extract_key_valid_mask_2d_v80(attention_mask: Any, bsz: int, q_len: int) -> Tensor | None:
    """Validate and convert compact 2D ``[B, K]`` HF ``attention_mask`` into bool ``[B, K]`` (fail-closed on 4D)."""
    if attention_mask is None:
        return None
    if not isinstance(attention_mask, Tensor):
        raise ValueError(f"attention_mask must be None or a 2D Tensor, got {type(attention_mask).__name__}")
    if attention_mask.ndim != 2:
        raise ValueError(
            f"Unsupported {attention_mask.ndim}D attention_mask (shape {tuple(attention_mask.shape)}): "
            "only None or compact 2D [B, K] masks are supported (quadratic [B, 1, T, T] masks rejected fail-closed)."
        )
    if tuple(attention_mask.shape) != (bsz, q_len):
        raise ValueError(f"2D attention_mask shape {tuple(attention_mask.shape)} != expected ({bsz}, {q_len})")
    return attention_mask if attention_mask.dtype == torch.bool else (attention_mask != 0)


def _compact_mask_pre_hook_v80(
    mod: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Bypass HF's quadratic ``[B, 1, T, T]`` ``create_causal_mask`` by forwarding compact 2D masks in a dict."""
    cfg = get_text_config_v80(mod)
    layer_types = getattr(cfg, "layer_types", None)
    if not layer_types:
        return None
    new_kwargs = dict(kwargs)
    has_kw_am = "attention_mask" in new_kwargs
    am = new_kwargs["attention_mask"] if has_kw_am else (args[1] if len(args) >= 2 else None)
    if isinstance(am, dict):
        return None
    if am is not None and (not isinstance(am, Tensor) or am.ndim != 2):
        raise ValueError(
            f"Unsupported attention_mask ({type(am).__name__}, ndim={getattr(am, 'ndim', None)}): "
            "only None or compact 2D [B, K] masks are supported."
        )
    mapping = {lt: am for lt in set(layer_types)}
    if has_kw_am or len(args) < 2:
        new_kwargs["attention_mask"] = mapping
        return args, new_kwargs
    return args[:1] + (mapping,) + args[2:], new_kwargs


def _remove_compact_mask_hook_v80(text_mod: nn.Module) -> None:
    handle = getattr(text_mod, "_chord_d2h_v80_mask_hook", None)
    if handle is not None:
        handle.remove()
        delattr(text_mod, "_chord_d2h_v80_mask_hook")


def _validate_hf_full_attn_layer_v80(
    text_mod: nn.Module,
    layer: nn.Module,
    layer_idx: int,
    group_specs: Sequence[GroupRoutingSpecV80],
) -> tuple[nn.Module, int, int, int]:
    """Validate exact ungated full-attention geometry BEFORE installing wrapper (``B11`` fail-closed)."""
    cfg = get_text_config_v80(text_mod)
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is not None and layer_idx < len(layer_types):
        lt = str(layer_types[layer_idx])
        if lt != "full_attention":
            raise ValueError(
                f"Layer {layer_idx}: unsupported attention layer_type={lt!r} "
                "(only standard ungated 'full_attention' layers are supported; sliding/linear rejected fail-closed)"
            )
    layer_attn_type = getattr(layer, "attention_type", None)
    if layer_attn_type is not None and str(layer_attn_type) != "full_attention":
        raise ValueError(f"Layer {layer_idx}: unsupported layer.attention_type={layer_attn_type!r}")
    if not hasattr(layer, "self_attn") or layer.self_attn is None:
        raise ValueError(f"Layer {layer_idx}: missing self_attn module (hybrid/linear layer unsupported)")
    orig = layer.self_attn
    if isinstance(orig, IntraLayerSplitHFAttentionWrapperV80):
        orig = orig.orig_attn
    if getattr(orig, "sliding_window", None) is not None:
        raise ValueError(f"Layer {layer_idx}: sliding_window attention ({orig.sliding_window}) is unsupported")
    for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if not hasattr(orig, proj_name) or getattr(orig, proj_name) is None:
            raise ValueError(f"Layer {layer_idx}: self_attn missing required projection {proj_name!r}")
    q_out = int(orig.q_proj.out_features)
    k_out = int(orig.k_proj.out_features)
    v_out = int(orig.v_proj.out_features)
    o_in = int(orig.o_proj.in_features)
    if q_out != o_in:
        raise ValueError(
            f"Layer {layer_idx}: gated/mismatched q_proj.out_features ({q_out}) != o_proj.in_features ({o_in}) "
            "(gated full-attention architectures like Qwen3.5 full-attn require dedicated gated wrapper)"
        )
    if k_out != v_out:
        raise ValueError(f"Layer {layer_idx}: k_proj.out_features ({k_out}) != v_proj.out_features ({v_out})")
    head_dim = int(getattr(orig, "head_dim", 0))
    if head_dim <= 0:
        n_h_attr = int(getattr(orig, "num_heads", getattr(cfg, "num_attention_heads", 0)))
        if n_h_attr <= 0 or q_out % n_h_attr != 0:
            raise ValueError(
                f"Layer {layer_idx}: cannot determine valid head_dim (q_out={q_out}, num_heads={n_h_attr})"
            )
        head_dim = q_out // n_h_attr
    if q_out % head_dim != 0 or k_out % head_dim != 0:
        raise ValueError(f"Layer {layer_idx}: projection dims ({q_out}, {k_out}) not divisible by head_dim={head_dim}")
    num_heads = q_out // head_dim
    num_kv_heads = k_out // head_dim
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(f"Layer {layer_idx}: invalid GQA ratio num_heads={num_heads}, num_kv_heads={num_kv_heads}")
    if len(group_specs) != num_kv_heads:
        raise ValueError(f"Layer {layer_idx}: expected {num_kv_heads} group_specs, got {len(group_specs)}")
    orig_scaling = getattr(orig, "scaling", None)
    if orig_scaling is not None and abs(float(orig_scaling) - (1.0 / math.sqrt(float(head_dim)))) > 1e-6:
        raise ValueError(
            f"Layer {layer_idx}: unsupported attention scaling={orig_scaling} (expected 1/sqrt({head_dim}))"
        )
    return orig, head_dim, num_heads, num_kv_heads


class IntraLayerSplitHFAttentionWrapperV80(nn.Module):
    """Non-invasive HF self-attention wrapper applying exact per-KV-group routing specs (``F2``)."""

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_idx: int,
        group_specs: Sequence[GroupRoutingSpecV80],
        *,
        design_d_params: Sequence[DesignDRankPParamsV80 | None] | None = None,
        query_tile: int = 64,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = layer_idx
        self.group_specs = tuple(group_specs)
        self.design_d_params = None if design_d_params is None else tuple(design_d_params)
        self.query_tile = _validate_int_strict(query_tile, "query_tile", min_val=1)
        if self.design_d_params is not None:
            if len(self.design_d_params) != len(self.group_specs):
                raise ValueError(
                    f"Layer {layer_idx}: design_d_params len ({len(self.design_d_params)}) "
                    f"!= group_specs len ({len(self.group_specs)})"
                )
            for g_i, (spec, p_g) in enumerate(zip(self.group_specs, self.design_d_params, strict=True)):
                if spec.op_mode == "design_d" and p_g is not None:
                    if (
                        p_g.window_size != spec.window_size
                        or p_g.sink_tokens != spec.sink_tokens
                        or p_g.write_rank != spec.write_rank
                    ):
                        raise ValueError(
                            f"Layer {layer_idx} group {g_i}: Design-D param mismatch vs routing spec (`B06`): "
                            f"params(W={p_g.window_size}, S={p_g.sink_tokens}, P={p_g.write_rank}) != "
                            f"spec(W={spec.window_size}, S={spec.sink_tokens}, P={spec.write_rank})"
                        )

    @staticmethod
    def _apply_rotary_pos_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
        rot_dim = int(cos.size(-1))
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

        def _rot_half(x: Tensor) -> Tensor:
            h = x.size(-1) // 2
            return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

        c = cos.unsqueeze(1) if cos.ndim == 3 else cos
        s = sin.unsqueeze(1) if sin.ndim == 3 else sin
        q_rot = (q_rot * c) + (_rot_half(q_rot) * s)
        k_rot = (k_rot * c) + (_rot_half(k_rot) * s)
        return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        past_key_value: Any = None,
        cache: Any = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        del kwargs
        orig = self.orig_attn
        bsz, q_len, _ = hidden_states.shape
        head_dim = int(getattr(orig, "head_dim", int(orig.q_proj.out_features) // int(getattr(orig, "num_heads", 1))))
        num_heads = int(orig.q_proj.out_features) // head_dim
        num_kv_heads = int(orig.k_proj.out_features) // head_dim
        if len(self.group_specs) != num_kv_heads:
            raise ValueError(
                f"Layer {self.layer_idx}: expected {num_kv_heads} group_specs, got {len(self.group_specs)}"
            )
        orig_scaling = getattr(orig, "scaling", None)
        if orig_scaling is not None and abs(float(orig_scaling) - (1.0 / math.sqrt(float(head_dim)))) > 1e-6:
            raise ValueError(f"Unsupported attention scaling={orig_scaling} (expected 1/sqrt({head_dim}))")
        hf_cache = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
        if hf_cache is not None or bool(use_cache):
            raise ValueError(
                "IntraLayerSplitHFAttentionWrapperV80 requires use_cache=False and cache=None (prefill/diagnostic path)"
            )
        kv_mask = _extract_key_valid_mask_2d_v80(attention_mask, bsz, q_len)

        q = orig.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim)
        k = orig.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
        v = orig.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
        if hasattr(orig, "q_norm") and orig.q_norm is not None:
            q = orig.q_norm(q)
        if hasattr(orig, "k_norm") and orig.k_norm is not None:
            k = orig.k_norm(k)

        q_bhtd = q.transpose(1, 2)
        k_bhtd = k.transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q_bhtd, k_bhtd = self._apply_rotary_pos_emb(q_bhtd, k_bhtd, cos, sin)

        q_in = q_bhtd.transpose(1, 2).contiguous()
        k_in = k_bhtd.transpose(1, 2).contiguous()
        v_in = v.contiguous()

        attn_out = intra_layer_group_split_attention_v80(
            q_in,
            k_in,
            v_in,
            self.group_specs,
            design_d_params_per_group=self.design_d_params,
            key_valid_mask=kv_mask,
            query_tile=self.query_tile,
        )
        proj = orig.o_proj(attn_out.reshape(bsz, q_len, num_heads * head_dim))
        return proj, None


def _resolve_hf_layers_v80(model: nn.Module) -> tuple[nn.Module, nn.ModuleList]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model, model.model.layers
    if hasattr(model, "layers"):
        return model, model.layers
    raise ValueError(f"Unsupported HF model structure: {type(model).__name__}")


def patch_hf_model_dense_to_hybrid_v80(
    model: nn.Module,
    layer_group_specs: Sequence[Sequence[GroupRoutingSpecV80]],
    *,
    layer_design_d_params: Sequence[Sequence[DesignDRankPParamsV80 | None] | None] | None = None,
    query_tile: int = 64,
) -> list[IntraLayerSplitHFAttentionWrapperV80]:
    """Transactionally validate & install per-KV-group split wrappers + compact 2D mask hook (``B10``/``B11``)."""
    text_mod, layers = _resolve_hf_layers_v80(model)
    if len(layer_group_specs) != len(layers):
        raise ValueError(f"Expected {len(layers)} layer_group_specs, got {len(layer_group_specs)}")
    if layer_design_d_params is not None and len(layer_design_d_params) != len(layers):
        raise ValueError(f"Expected {len(layers)} layer_design_d_params, got {len(layer_design_d_params)}")

    prev_attns: list[tuple[nn.Module, Any]] = [(layer, getattr(layer, "self_attn", None)) for layer in layers]
    had_prev_hook = getattr(text_mod, "_chord_d2h_v80_mask_hook", None) is not None

    wrappers: list[IntraLayerSplitHFAttentionWrapperV80] = []
    for idx, layer in enumerate(layers):
        orig, _, _, _ = _validate_hf_full_attn_layer_v80(text_mod, layer, idx, layer_group_specs[idx])
        dd_p = None if layer_design_d_params is None else layer_design_d_params[idx]
        wrappers.append(
            IntraLayerSplitHFAttentionWrapperV80(
                orig, idx, layer_group_specs[idx], design_d_params=dd_p, query_tile=query_tile
            )
        )

    hook_swapped = False
    try:
        for layer, w in zip(layers, wrappers, strict=True):
            layer.self_attn = w
        if not had_prev_hook:
            text_mod._chord_d2h_v80_mask_hook = text_mod.register_forward_pre_hook(
                _compact_mask_pre_hook_v80, with_kwargs=True
            )
            hook_swapped = True
        return wrappers
    except Exception:
        for layer, prev_a in prev_attns:
            if prev_a is not None:
                layer.self_attn = prev_a
        if hook_swapped:
            _remove_compact_mask_hook_v80(text_mod)
        raise


def unpatch_hf_model_dense_to_hybrid_v80(model: nn.Module) -> None:
    """Restore original HF ``self_attn`` layers and remove compact-mask pre-hook cleanly."""
    text_mod, layers = _resolve_hf_layers_v80(model)
    _remove_compact_mask_hook_v80(text_mod)
    for layer in layers:
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, IntraLayerSplitHFAttentionWrapperV80):
            layer.self_attn = layer.self_attn.orig_attn


def _shift_target_mask_to_pred_positions_v80(target_mask: Tensor) -> Tensor:
    """Shift target-token mask ``[B, T]`` (position ``t``) to causal prediction positions ``t - 1`` (``B14``)."""
    if target_mask.ndim != 2:
        raise ValueError(f"Expected 2D [B, T] target_mask, got {tuple(target_mask.shape)}")
    t_len = int(target_mask.size(1))
    pred = torch.zeros_like(target_mask, dtype=torch.bool)
    if t_len > 1:
        pred[:, :-1] = target_mask[:, 1:].to(dtype=torch.bool)
    return pred


@torch.no_grad()
def _extract_model_final_hidden_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Run inner text model returning final normalized hidden states ``[B*T, D]`` without ``[N, V]`` logits alloc."""
    text_mod, _ = _resolve_hf_layers_v80(model)
    out = text_mod(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state
    return h.reshape(-1, int(h.size(-1))).contiguous()


@torch.no_grad()
def _extract_model_pre_and_post_norm_hidden_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Capture TRUE pre-final-RMSNorm residual ``[B*T, D]`` alongside post-norm ``[B*T, D]`` (``B15``)."""
    text_mod, _ = _resolve_hf_layers_v80(model)
    norm_mod = getattr(text_mod, "norm", None)
    if norm_mod is None:
        raise ValueError(
            f"Model text backbone {type(text_mod).__name__} has no `.norm` module for pre-RMSNorm capture"
        )
    captured: list[Tensor] = []

    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        if args and isinstance(args[0], Tensor):
            captured.append(args[0].detach())

    handle = norm_mod.register_forward_pre_hook(_pre_hook)
    try:
        out = text_mod(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Failed to capture pre-final-RMSNorm hidden states from `model.model.norm`")
    h_pre = captured[-1].reshape(-1, int(captured[-1].size(-1))).contiguous()
    h_post = out.last_hidden_state.reshape(-1, int(out.last_hidden_state.size(-1))).contiguous()
    return h_pre, h_post
