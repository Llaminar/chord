# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Minimal zero-transformers synthetic Qwen2-compatible GQA causal LM with incremental KV cache + crop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.attention_anatomy.operator_decomp import apply_rotary_half_v80
from chord_v80.dense_bridge_decode.hf_transpiler import _broadcast_rope_v80, _rope_from_positions_v80

__all__ = [
    "MiniKVCacheV80",
    "MiniQwen2ConfigV80",
    "MiniQwen2ForCausalLMV80",
    "build_mini_qwen2_v80",
]


class MiniKVCacheV80:
    """Minimal HF ``DynamicCache``-compatible incremental KV cache supporting ``get_seq_length()`` & ``crop()``."""

    def __init__(self, n_layers: int) -> None:
        self.n_layers = int(n_layers)
        self.keys: list[Tensor | None] = [None] * self.n_layers
        self.values: list[Tensor | None] = [None] * self.n_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        k = self.keys[layer_idx]
        return 0 if k is None else int(k.shape[2])

    def update(self, key_states: Tensor, value_states: Tensor, layer_idx: int) -> tuple[Tensor, Tensor]:
        prev_k = self.keys[layer_idx]
        prev_v = self.values[layer_idx]
        if prev_k is None or prev_v is None:
            new_k, new_v = key_states, value_states
        else:
            new_k = torch.cat((prev_k, key_states), dim=2)
            new_v = torch.cat((prev_v, value_states), dim=2)
        self.keys[layer_idx] = new_k
        self.values[layer_idx] = new_v
        return new_k, new_v

    def crop(self, max_length: int) -> None:
        """Truncate cached KV states to ``max_length`` (speculative rejection rollback)."""
        keep = max(0, int(max_length))
        for i in range(self.n_layers):
            k_i = self.keys[i]
            v_i = self.values[i]
            if k_i is not None and v_i is not None:
                self.keys[i] = k_i[:, :, :keep, :] if keep > 0 else None
                self.values[i] = v_i[:, :, :keep, :] if keep > 0 else None


@dataclass
class _MiniBackboneOut:
    last_hidden_state: Tensor
    past_key_values: Any = None


@dataclass
class _MiniCausalOut:
    logits: Tensor
    past_key_values: Any = None
    hidden_states: tuple[Tensor, ...] | None = None


@dataclass(frozen=True)
class MiniQwen2ConfigV80:
    """Configuration for the zero-transformers mini-Qwen2 causal LM."""

    vocab_size: int = 64
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 8
    rope_theta: float = 10000.0
    use_sliding_window: bool = False


class _MiniGqaAttention(nn.Module):
    def __init__(self, cfg: MiniQwen2ConfigV80, layer_idx: int, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.rope_theta = cfg.rope_theta
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=True, dtype=dtype)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_key_value_heads * self.head_dim, bias=True, dtype=dtype)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_key_value_heads * self.head_dim, bias=True, dtype=dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False, dtype=dtype)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, None]:
        del attention_mask
        b_sz, t_len, _ = hidden_states.shape
        dev = hidden_states.device
        q = self.q_proj(hidden_states).view(b_sz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b_sz, t_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b_sz, t_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = _broadcast_rope_v80(position_embeddings[0], position_embeddings[1], q.dtype)
        else:
            p_ids = (
                position_ids
                if position_ids is not None
                else torch.arange(t_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(b_sz, t_len)
            )
            cos, sin = _rope_from_positions_v80(p_ids, self.head_dim, rope_theta=self.rope_theta, dtype=q.dtype)
        q = apply_rotary_half_v80(q, cos, sin)
        k = apply_rotary_half_v80(k, cos, sin)

        past_len = 0
        if use_cache and isinstance(past_key_values, MiniKVCacheV80):
            past_len = past_key_values.get_seq_length(self.layer_idx)
            k, v = past_key_values.update(k, v, self.layer_idx)

        g_rep = self.num_heads // self.num_key_value_heads
        if g_rep > 1:
            k = k.repeat_interleave(g_rep, dim=1)
            v = v.repeat_interleave(g_rep, dim=1)

        total_kv = int(k.shape[2])
        if past_len == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=(t_len > 1))
        elif t_len == 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            # Explicit causal mask for incremental multi-token verification [t_len, past_len + t_len]
            q_pos = torch.arange(past_len, past_len + t_len, device=dev, dtype=torch.int64).unsqueeze(1)
            k_pos = torch.arange(total_kv, device=dev, dtype=torch.int64).unsqueeze(0)
            causal_mask = k_pos <= q_pos
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)
        out = out.transpose(1, 2).contiguous().view(b_sz, t_len, self.num_heads * self.head_dim)
        return self.o_proj(out), None


class _MiniSwiGLUMLP(nn.Module):
    def __init__(self, cfg: MiniQwen2ConfigV80, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        x32 = x.to(torch.float32)
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, cfg: MiniQwen2ConfigV80, layer_idx: int, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.input_layernorm = _MiniRMSNorm(cfg.hidden_size, dtype=dtype)
        self.self_attn = _MiniGqaAttention(cfg, layer_idx, dtype=dtype)
        self.post_attention_layernorm = _MiniRMSNorm(cfg.hidden_size, dtype=dtype)
        self.mlp = _MiniSwiGLUMLP(cfg, dtype=dtype)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
    ) -> Tensor:
        attn_out, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=use_cache,
        )
        h = hidden_states + attn_out
        return h + self.mlp(self.post_attention_layernorm(h))


class _MiniQwen2Model(nn.Module):
    def __init__(self, cfg: MiniQwen2ConfigV80, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList([_MiniDecoderLayer(cfg, i, dtype=dtype) for i in range(cfg.num_hidden_layers)])
        self.norm = _MiniRMSNorm(cfg.hidden_size, dtype=dtype)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> _MiniBackboneOut:
        b_sz, t_len = input_ids.shape
        dev = input_ids.device
        cache = past_key_values
        if use_cache and cache is None:
            cache = MiniKVCacheV80(len(self.layers))
        past_len = (
            cache.get_seq_length(0) if (use_cache and cache is not None and hasattr(cache, "get_seq_length")) else 0
        )
        h = self.embed_tokens(input_ids)
        p_ids = (
            position_ids
            if position_ids is not None
            else torch.arange(past_len, past_len + t_len, device=dev, dtype=torch.int64)
            .unsqueeze(0)
            .expand(b_sz, t_len)
        )
        cos, sin = _rope_from_positions_v80(
            p_ids, self.config.head_dim, rope_theta=self.config.rope_theta, dtype=h.dtype
        )
        pos_emb = (cos.squeeze(1), sin.squeeze(1))
        for layer in self.layers:
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=attention_mask,
                past_key_values=cache,
                position_ids=p_ids,
                use_cache=use_cache,
            )
        return _MiniBackboneOut(last_hidden_state=self.norm(h), past_key_values=cache if use_cache else None)


class MiniQwen2ForCausalLMV80(nn.Module):
    """Minimal zero-transformers ``Qwen2ForCausalLM`` matching HF ``.model`` + ``.lm_head`` + ``use_cache``."""

    def __init__(self, cfg: MiniQwen2ConfigV80, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.config = cfg
        self.model = _MiniQwen2Model(cfg, dtype=dtype)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=dtype)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> _MiniCausalOut:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(out.last_hidden_state)
        hs = (out.last_hidden_state,) if output_hidden_states else None
        return _MiniCausalOut(logits=logits, past_key_values=out.past_key_values, hidden_states=hs)


def build_mini_qwen2_v80(
    cfg: MiniQwen2ConfigV80 | None = None,
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> MiniQwen2ForCausalLMV80:
    """Construct a deterministic synthetic mini-Qwen2 causal LM on ``device`` and ``dtype``."""
    use_cfg = MiniQwen2ConfigV80() if cfg is None else cfg
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    model = MiniQwen2ForCausalLMV80(use_cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                vals = torch.randn(p.shape, generator=gen, dtype=torch.float32) * (0.2 / float(p.shape[-1]) ** 0.5)
                p.copy_(vals)
            else:
                p.fill_(1.0 if p.shape[0] == use_cfg.hidden_size else 0.0)
    return model.to(device=torch.device(device), dtype=dtype).eval()
