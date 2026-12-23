# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Synthetic Qwen2-compatible SwiGLU GQA CausalLM strictly for tests & smoke verification."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.attention_anatomy.operator_decomp import apply_rotary_half_v80, build_rope_cos_sin_v80

__all__ = ["MiniSwiGLUGqaModelV80"]


class _MiniRMSNormV80(nn.Module):
    """Qwen2-compatible RMSNorm for synthetic verification models."""

    def __init__(self, hidden_size: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.to(torch.float32)
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv_rms).to(x.dtype) * self.weight


class _MiniSwiGLUMlpV80(nn.Module):
    """Qwen2-compatible SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`, bias=False)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniSwiGLUGqaAttnV80(nn.Module):
    """Minimal dense GQA + half-split RoPE attention matching Qwen2 layout."""

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b_sz, t_len, _ = x.shape
        q = self.q_proj(x).reshape(b_sz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(b_sz, t_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(b_sz, t_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        cos, sin = build_rope_cos_sin_v80(
            t_len, self.head_dim, device=x.device, dtype=q.dtype, rope_theta=self.rope_theta
        )
        q, k = apply_rotary_half_v80(q, cos, sin), apply_rotary_half_v80(k, cos, sin)
        g_rep = self.num_heads // self.num_key_value_heads
        k_e = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
        v_e = v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v
        out = F.scaled_dot_product_attention(q, k_e, v_e, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b_sz, t_len, self.num_heads * self.head_dim))


class _MiniSwiGLUDecoderLayerV80(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.input_layernorm = _MiniRMSNormV80(d_model)
        self.self_attn = _MiniSwiGLUGqaAttnV80(d_model, num_heads, num_kv_heads)
        self.post_attention_layernorm = _MiniRMSNormV80(d_model)
        self.mlp = _MiniSwiGLUMlpV80(d_model, d_ff)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class _MiniSwiGLUBackboneV80(nn.Module):
    def __init__(
        self, vocab_size: int, d_model: int, d_ff: int, n_layers: int, num_heads: int, num_kv_heads: int
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_MiniSwiGLUDecoderLayerV80(d_model, d_ff, num_heads, num_kv_heads) for _ in range(n_layers)]
        )
        self.norm = _MiniRMSNormV80(d_model)

    def forward(
        self,
        input_ids: Tensor,
        *,
        use_cache: bool = False,
        return_dict: bool = False,
    ) -> Any:
        _ = use_cache
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        out = self.norm(h)
        if return_dict:
            return SimpleNamespace(last_hidden_state=out)
        return out


class MiniSwiGLUGqaModelV80(nn.Module):
    """Qwen2-compatible synthetic SwiGLU CausalLM strictly for `synthetic_verification_only` tests & smoke."""

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 32,
        d_ff: int = 96,
        n_layers: int = 2,
        num_heads: int = 4,
        num_kv_heads: int = 2,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=d_model,
            intermediate_size=d_ff,
            num_hidden_layers=n_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=d_model // num_heads,
            rms_norm_eps=1.0e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            model_type="qwen2",
        )
        self.model = _MiniSwiGLUBackboneV80(vocab_size, d_model, d_ff, n_layers, num_heads, num_kv_heads)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: Tensor, *, use_cache: bool = False, return_dict: bool = True) -> Any:
        _ = return_dict
        h = self.model(input_ids, use_cache=use_cache, return_dict=False)
        return SimpleNamespace(logits=self.lm_head(h), last_hidden_state=h)
