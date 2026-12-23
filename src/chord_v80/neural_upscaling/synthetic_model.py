# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Deterministic miniature Qwen2-like SwiGLU transformer compatible with ``unwrap_text_backbone_v80``."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "MiniQwen2SwiGLUV80",
    "MiniRMSNormV80",
    "MiniSwiGLUMLPV80",
    "_build_ac_v80",
    "_kmp_match_starts_v80",
    "_scan_ac_v80",
    "build_mini_qwen2_swiglu_v80",
    "build_synthetic_upscaling_batches_v80",
]


class MiniRMSNormV80(nn.Module):
    """Exact Qwen2-style RMSNorm with ``weight`` and ``variance_epsilon``."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-6,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.variance_epsilon = float(eps)
        self.weight = nn.Parameter(torch.ones((d_model,), device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        x64 = x.to(dtype=torch.float32)
        rms = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x64 * rms).to(dtype=x.dtype) * self.weight


class MiniSwiGLUMLPV80(nn.Module):
    """Bias-free Qwen2 SwiGLU block (``gate_proj``, ``up_proj``, ``down_proj``)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniCausalAttnV80(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = int(n_heads)
        self.head_dim = int(d_model // n_heads)
        self.q_proj = nn.Linear(d_model, d_model, bias=True, device=device, dtype=dtype)
        self.k_proj = nn.Linear(d_model, d_model, bias=True, device=device, dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model, bias=True, device=device, dtype=dtype)
        self.o_proj = nn.Linear(d_model, d_model, bias=False, device=device, dtype=dtype)

    def forward(self, x: Tensor, *, attention_mask: Tensor | None = None) -> Tensor:
        b_sz, t_len, d_m = x.shape
        q = self.q_proj(x).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b_sz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        if attention_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b_sz, t_len, d_m))


class _MiniDecoderLayerV80(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = MiniRMSNormV80(d_model, device=device, dtype=dtype)
        self.self_attn = _MiniCausalAttnV80(d_model, n_heads, device=device, dtype=dtype)
        self.post_attention_layernorm = MiniRMSNormV80(d_model, device=device, dtype=dtype)
        self.mlp: nn.Module = MiniSwiGLUMLPV80(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor, *, attention_mask: Tensor | None = None) -> Tensor:
        h = x + self.self_attn(self.input_layernorm(x), attention_mask=attention_mask)
        return h + self.mlp(self.post_attention_layernorm(h))


class _MiniBackboneV80(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_ff: int,
        n_layers: int,
        n_heads: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [_MiniDecoderLayerV80(d_model, d_ff, n_heads, device=device, dtype=dtype) for _ in range(n_layers)]
        )
        self.norm = MiniRMSNormV80(d_model, device=device, dtype=dtype)

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
        **_kwargs: Any,
    ) -> Any:
        _ = use_cache
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        h_out = self.norm(h)
        if return_dict:
            return SimpleNamespace(last_hidden_state=h_out)
        return h_out


class MiniQwen2SwiGLUV80(nn.Module):
    """Miniature Qwen2-architecture CausalLM with untied embeddings for deterministic verification."""

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        d_model: int = 32,
        d_ff: int = 96,
        n_layers: int = 4,
        n_heads: int = 4,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(d_model),
            intermediate_size=int(d_ff),
            num_hidden_layers=int(n_layers),
            num_attention_heads=int(n_heads),
            num_key_value_heads=int(n_heads),
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
        )
        self.model = _MiniBackboneV80(vocab_size, d_model, d_ff, n_layers, n_heads, device=device, dtype=dtype)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> Any:
        out = self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache, return_dict=True)
        logits = self.lm_head(out.last_hidden_state)
        if return_dict:
            return SimpleNamespace(logits=logits, last_hidden_state=out.last_hidden_state)
        return logits


@torch.no_grad()
def build_mini_qwen2_swiglu_v80(
    *,
    vocab_size: int = 128,
    d_model: int = 32,
    d_ff: int = 96,
    n_layers: int = 4,
    n_heads: int = 4,
    seed: int = 202654,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> MiniQwen2SwiGLUV80:
    """Deterministically initialize ``MiniQwen2SwiGLUV80`` with varied channel magnitudes."""
    dev = torch.device(device)
    model = MiniQwen2SwiGLUV80(
        vocab_size=vocab_size,
        d_model=d_model,
        d_ff=d_ff,
        n_layers=n_layers,
        n_heads=n_heads,
        device=dev,
        dtype=dtype,
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    scale = 1.0 / math.sqrt(float(d_model))
    for name, p in model.named_parameters():
        if "norm" in name:
            p.fill_(1.0)
        elif name.endswith("bias"):
            p.zero_()
        else:
            w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale
            # Give MLP channels decaying importance so structured pruning has realistic sensitivity
            if ".mlp.down_proj.weight" in name:
                decay = torch.linspace(1.5, 0.25, p.shape[1], dtype=torch.float32).unsqueeze(0)
                w = w * decay
            p.copy_(w.to(device=dev, dtype=dtype))
    return model


@torch.no_grad()
def build_synthetic_upscaling_batches_v80(
    *,
    vocab_size: int,
    seq_len: int = 16,
    n_cal_seqs: int = 16,
    n_val_seqs: int = 8,
    n_eval_seqs: int = 16,
    seed: int = 202654,
    device: torch.device | str = "cpu",
) -> dict[str, dict[str, Tensor]]:
    """Build strictly disjoint deterministic multi-stratum token batches with explicit problem IDs."""
    if vocab_size < 16 or seq_len < 4:
        raise ValueError(f"Need vocab_size >= 16 and seq_len >= 4, got V={vocab_size}, T={seq_len}")
    dev, gen = torch.device(device), torch.Generator(device="cpu").manual_seed(int(seed))

    def _make_split(n_seqs: int, split_tag: int) -> dict[str, Tensor]:
        if n_seqs < 4:
            raise ValueError(f"Need at least 4 sequences (1 per stratum), got {n_seqs}")
        strata, problem_ids = torch.arange(n_seqs, dtype=torch.long) % 4, torch.arange(n_seqs, dtype=torch.long)
        ids = torch.empty((n_seqs, seq_len), dtype=torch.long)
        doc_starts = torch.zeros((n_seqs, seq_len), dtype=torch.bool)
        doc_starts[:, 0].fill_(True)
        quarter = max(4, (vocab_size - 3) // 4)
        for i in range(n_seqs):
            lo = 3 + ((int(strata[i].item()) * quarter) % max(1, vocab_size - 3 - quarter))
            ids[i] = torch.randint(lo, min(vocab_size, lo + quarter), (seq_len,), generator=gen, dtype=torch.long)
            ids[i, 0] = split_tag
        answer_mask = torch.zeros((n_seqs, seq_len), dtype=torch.bool)
        answer_mask[:, max(0, seq_len // 2 - 1) : seq_len - 1].fill_(True)
        scored_idx = torch.nonzero(answer_mask.reshape(-1), as_tuple=False).reshape(-1)
        keys = ("input_ids", "strata_ids", "problem_ids", "doc_starts", "answer_mask", "scored_indices")
        vals = (ids, strata, problem_ids, doc_starts, answer_mask, scored_idx)
        return {k: v.to(dev) for k, v in zip(keys, vals, strict=True)}

    specs = (("calibration", n_cal_seqs), ("validation", n_val_seqs), ("evaluation", n_eval_seqs))
    return {k: _make_split(n, i) for i, (k, n) in enumerate(specs)}


def _kmp_match_starts_v80(toks: Sequence[str], pat: Sequence[str]) -> list[int]:
    """Return sorted start indices where ``toks[p : p + len(pat)] == pat`` in strict O(N + M) time (R14-09!)."""
    m = len(pat)
    if m == 0 or m > len(toks):
        return []
    lps, k = [0] * m, 0
    for i in range(1, m):
        while k > 0 and pat[k] != pat[i]:
            k = lps[k - 1]
        if pat[k] == pat[i]:
            k += 1
            lps[i] = k
    starts, j = [], 0
    for i, tok in enumerate(toks):
        while j > 0 and pat[j] != tok:
            j = lps[j - 1]
        if pat[j] == tok:
            j += 1
            if j == m:
                starts.append(i - m + 1)
                j = lps[j - 1]
    return starts


def _build_ac_v80(patterns: set[str]) -> tuple[list[dict[str, int]], list[int], list[int], list[int]]:
    """Build character-level Aho-Corasick automaton with O(sum |p|) dictionary suffix links (R17-05!)."""
    nxt: list[dict[str, int]] = [{}]
    fail, dlink, plen = [0], [0], [0]
    for pat in patterns:
        u = 0
        for ch in pat:
            if (v := nxt[u].get(ch)) is None:
                v = len(nxt)
                nxt[u][ch] = v
                nxt.append({})
                fail.append(0)
                dlink.append(0)
                plen.append(0)
            u = v
        plen[u] = len(pat)
    q: deque[int] = deque(nxt[0].values())
    while q:
        u = q.popleft()
        fu = fail[u]
        dlink[u] = fu if plen[fu] else dlink[fu]
        for ch, v in nxt[u].items():
            f = fu
            while f and ch not in nxt[f]:
                f = fail[f]
            fail[v] = nxt[f].get(ch, 0)
            q.append(v)
    return nxt, fail, dlink, plen


def _scan_ac_v80(
    ac: tuple[list[dict[str, int]], list[int], list[int], list[int]], text: str, ends: set[int], cf_s: set[int]
) -> bool:
    """Scan ``text`` against Aho-Corasick automaton in strict O(|text| + matches) time (R17-05!)."""
    nxt, fail, dlink, plen = ac
    u = 0
    for idx, ch in enumerate(text):
        while u and ch not in nxt[u]:
            u = fail[u]
        u = nxt[u].get(ch, 0)
        e_off = idx + 1
        if e_off in ends:
            w = u if plen[u] else dlink[u]
            while w:
                s_off = e_off - plen[w]
                if s_off == 0 or text[s_off - 1] == " " or s_off in cf_s:
                    return True
                w = dlink[w]
    return False
