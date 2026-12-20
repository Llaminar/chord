# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Miniature 3:1 GDN+Full-Attn hybrid model & deterministic tokenizer for self-test, smoke, and FakeCUDA."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class _MiniRMSNormV80(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        xw = x.to(dtype=work_dt)
        rms = torch.rsqrt(xw.square().mean(dim=-1, keepdim=True) + self.eps)
        w = 1.0 + self.weight.to(device=x.device, dtype=work_dt)
        return (xw * rms * w).to(dtype=x.dtype)


class _MiniGatedRMSNormV80(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: Tensor, z: Tensor) -> Tensor:
        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        xw = x.to(dtype=work_dt)
        zw = z.to(dtype=work_dt)
        rms = torch.rsqrt(xw.square().mean(dim=-1, keepdim=True) + self.eps)
        w = self.weight.to(device=x.device, dtype=work_dt)
        return (xw * rms * w * F.silu(zw)).to(dtype=x.dtype)


class _MiniSwiGLUV80(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, ffn_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_size, bias=False)
        self.down_proj = nn.Linear(ffn_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniGDNMixerV80(nn.Module):
    """Exact attribute-compatible miniature ``QwenGatedDeltaNetMixer`` for synthetic testing."""

    def __init__(
        self,
        hidden_size: int,
        num_k_heads: int = 2,
        num_v_heads: int = 4,
        head_k_dim: int = 8,
        head_v_dim: int = 8,
        conv_kernel_size: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.qkv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = int(conv_kernel_size)

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.qkv_dim, self.qkv_dim, kernel_size=self.conv_kernel_size, groups=self.qkv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = _MiniGatedRMSNormV80(self.head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)


class _MiniFullAttnMixerV80(nn.Module):
    """Exact attribute-compatible miniature ``PositiveNullAnchorPagedAttentionV70``."""

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        partial_rotary_factor: float = 0.5,
        rope_theta: float = 1e6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        self.rope_theta = float(rope_theta)
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.q_norm = _MiniRMSNormV80(head_dim)
        self.k_norm = _MiniRMSNormV80(head_dim)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)


class _MiniLayerV80(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.input_norm = _MiniRMSNormV80(hidden_size)
        self.mixer: nn.Module = _MiniGDNMixerV80(hidden_size) if kind == "gdn" else _MiniFullAttnMixerV80(hidden_size)
        self.post_attn_norm = _MiniRMSNormV80(hidden_size)
        self.mlp = _MiniSwiGLUV80(hidden_size, ffn_size)


class _MiniMacroBlockV80(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int, delta_per_macro: int = 3) -> None:
        super().__init__()
        self.deltas = nn.ModuleList([_MiniLayerV80(hidden_size, ffn_size, "gdn") for _ in range(delta_per_macro)])
        self.attn = _MiniLayerV80(hidden_size, ffn_size, "attn")


class MiniHybridObservatoryModelV80(nn.Module):
    """Deterministic 3:1 GDN+Full-Attn hybrid miniature model matching Qwen3.5-4B topology."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        hidden_size: int = 16,
        ffn_size: int = 32,
        n_macro_blocks: int = 2,
        delta_per_macro: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.macro_blocks = nn.ModuleList(
            [_MiniMacroBlockV80(hidden_size, ffn_size, delta_per_macro) for _ in range(n_macro_blocks)]
        )
        self.final_norm = _MiniRMSNormV80(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight


def build_synthetic_teacher_student_pair_v80(
    *,
    vocab_size: int = 64,
    hidden_size: int = 16,
    ffn_size: int = 32,
    n_macro_blocks: int = 2,
    seed: int = 20260801,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[MiniHybridObservatoryModelV80, MiniHybridObservatoryModelV80]:
    """Build a miniature 3:1 hybrid Teacher and pointer-shared compressed Student (shared GDN weights!)."""
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(int(seed))
    teacher = (
        MiniHybridObservatoryModelV80(
            vocab_size=vocab_size, hidden_size=hidden_size, ffn_size=ffn_size, n_macro_blocks=n_macro_blocks
        )
        .to(device=dev, dtype=dtype)
        .eval()
    )
    with torch.no_grad():
        for p in teacher.parameters():
            if p.ndim >= 2:
                p.mul_(0.25)

    student = copy.deepcopy(teacher).eval()
    with torch.no_grad():
        # Pointer-share exact unmodified GDN mixers (just like Iter-5 4B!)
        for t_blk, s_blk in zip(teacher.macro_blocks, student.macro_blocks, strict=True):
            for t_d, s_d in zip(t_blk.deltas, s_blk.deltas, strict=True):
                s_d.input_norm = t_d.input_norm
                s_d.mixer = t_d.mixer
                # Perturb FFN down_proj to simulate pruned FFN groups
                s_d.mlp.down_proj.weight.add_(0.08 * torch.randn_like(s_d.mlp.down_proj.weight))
            s_blk.attn.mlp.down_proj.weight.add_(0.08 * torch.randn_like(s_blk.attn.mlp.down_proj.weight))
            s_blk.attn.mixer.o_proj.weight.add_(0.05 * torch.randn_like(s_blk.attn.mixer.o_proj.weight))
        # Perturb tied vocab weight to simulate 4-tier vocab compression
        student.embed_tokens.weight.add_(0.06 * torch.randn_like(student.embed_tokens.weight))
        student.lm_head.weight = student.embed_tokens.weight
    return teacher, student


class TinyObservatoryTokenizerV80:
    """Deterministic small-vocab tokenizer for self-test / smoke verification (0 external downloads)."""

    def __init__(self, vocab_size: int = 64) -> None:
        base = [
            "<eos>",
            "<think>",
            "</think>",
            "####",
            " ",
            "+",
            "-",
            "*",
            "/",
            "=",
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "12",
            "15",
            "20",
            "25",
            "30",
            "42",
            "73",
            "100",
            "Wait",
            "First",
            "Next",
            "So",
            "Then",
            "Step",
            "Check",
            "apples",
            "muffins",
            "trays",
            "total",
            "sold",
            "left",
            "answer",
            "is",
            "the",
            "a",
        ]
        while len(base) < vocab_size:
            base.append(f"tok{len(base)}")
        self.tokens = tuple(base[:vocab_size])
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.eos_token_id = 0

    def encode_words(self, words: Sequence[str]) -> list[int]:
        return [self.tok2id.get(w, len(self.tokens) - 1) for w in words]

    def encode(self, text: str) -> list[int]:
        return self.encode_words(text.split())

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.tokens[int(i) % len(self.tokens)] for i in ids)

    def token_texts(self, ids: Sequence[int]) -> list[str]:
        return [self.tokens[int(i) % len(self.tokens)] for i in ids]
