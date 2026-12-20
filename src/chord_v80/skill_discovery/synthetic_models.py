# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Generic Dense/Hybrid decoder projection discovery, backbone freeze & synthetic models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.skill_discovery.static_graph_engine import SkillPackSiteAdapterV80


class SyntheticByteTokenizerV80:
    """Deterministic single-byte + special tokenizer for CI/self-test cross-tokenizer checks."""

    def __init__(self, *, vocab_size: int = 128, offset: int = 0) -> None:
        self.vocab_size = int(vocab_size)
        self.offset = int(offset)
        self.eos_token_id = 0
        self.pad_token_id = 1
        self.all_special_ids = [0, 1]

    def raw_bytes_for_id(self, tid: int) -> bytes | None:
        t = int(tid)
        if t < 2 or t >= self.vocab_size:
            return None
        mod = self.vocab_size - 2
        b = (t - 2 - self.offset) % mod
        return bytes([b]) if 0 <= b < 256 else None

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8", errors="ignore")
        ids = [2 + ((b + self.offset) % (self.vocab_size - 2)) for b in raw]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        out = bytearray()
        mod = self.vocab_size - 2
        for tid in ids:
            t = int(tid)
            if t < 2:
                if skip_special_tokens:
                    continue
                continue
            b = (t - 2 - self.offset) % mod
            if b < 256:
                out.append(b)
        return bytes(out).decode("utf-8", errors="ignore")


class SyntheticHybridBlockV80(nn.Module):
    """Lightweight causal Dense-Attention or GDN-Recurrent + SwiGLU block."""

    def __init__(self, d_model: int, d_ff: int, *, is_gdn: bool = False) -> None:
        super().__init__()
        self.is_gdn = bool(is_gdn)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model, bias=False)
        if self.is_gdn:
            self.decay_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_proj: nn.Module = nn.Linear(d_model, d_model, bias=False)
        else:
            self.o_proj: nn.Module = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj: nn.Module = nn.Linear(d_ff, d_model, bias=False)

    def mixer_features(self, h_in: Tensor) -> Tensor:
        x = self.norm1(h_in)
        u = self.in_proj(x)
        if self.is_gdn:
            g = torch.sigmoid(self.decay_proj(x))
            state = torch.zeros_like(u[:, 0, :])
            outs = []
            for t in range(int(u.shape[1])):
                state = g[:, t, :] * state + (1.0 - g[:, t, :]) * u[:, t, :]
                outs.append(state)
            return torch.stack(outs, dim=1)
        scale = float(u.shape[-1]) ** -0.5
        scores = torch.matmul(u, u.transpose(-1, -2)) * scale
        t_len = int(u.shape[1])
        causal = torch.triu(torch.ones((t_len, t_len), dtype=torch.bool, device=u.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1.0e9)
        return torch.matmul(torch.softmax(scores, dim=-1), u)

    def mixer_branch(self, h_in: Tensor) -> Tensor:
        feat = self.mixer_features(h_in)
        return self.out_proj(feat) if self.is_gdn else self.o_proj(feat)

    def ffn_features(self, h_mid: Tensor) -> Tensor:
        x = self.norm2(h_mid)
        return torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)

    def ffn_branch(self, h_mid: Tensor) -> Tensor:
        return self.down_proj(self.ffn_features(h_mid))

    def forward(self, h_in: Tensor) -> Tensor:
        h_mid = h_in + self.mixer_branch(h_in)
        return h_mid + self.ffn_branch(h_mid)


class SyntheticCausalModelV80(nn.Module):
    """Lightweight tied-vocab causal model supporting Dense and Hybrid (GDN+Attn) topologies."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_ff: int,
        layer_is_gdn: Sequence[bool],
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([SyntheticHybridBlockV80(d_model, d_ff, is_gdn=g) for g in layer_is_gdn])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim >= 2:
                    p.copy_(torch.randn(p.shape, generator=gen) * (0.08 / math.sqrt(max(1, int(p.shape[-1])))))

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        injections: Mapping[tuple[int, str], Tensor] | None = None,
    ) -> Tensor:
        h = self.embed_tokens(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
        for idx, layer in enumerate(self.layers):
            m_out = layer.mixer_branch(h)
            if injections is not None and (idx, "mixer") in injections:
                m_out = m_out + injections[(idx, "mixer")].to(device=m_out.device, dtype=m_out.dtype)
            h_mid = h + m_out
            f_out = layer.ffn_branch(h_mid)
            if injections is not None and (idx, "ffn") in injections:
                f_out = f_out + injections[(idx, "ffn")].to(device=f_out.device, dtype=f_out.dtype)
            h = h_mid + f_out
        return self.final_norm(h)


def discover_decoder_projections_v80(model: nn.Module) -> dict[str, Any]:
    """Discover native mixer (``o_proj``/``out_proj``) & FFN (``down_proj``) projections uniformly."""
    backbone = getattr(model, "model", model)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model
    layers = getattr(backbone, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("Model does not expose a non-empty decoder layers list")

    sites: list[dict[str, Any]] = []
    for idx, layer in enumerate(layers):
        mixer_parent: nn.Module = layer
        mixer_attr = ""
        mixer_kind = ""
        mixer_block_attr: str | None = None
        if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "out_proj"):
            mixer_parent, mixer_attr, mixer_kind, mixer_block_attr = layer.linear_attn, "out_proj", "gdn", "linear_attn"
        elif hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
            mixer_parent, mixer_attr, mixer_kind, mixer_block_attr = layer.self_attn, "o_proj", "full_attn", "self_attn"
        elif hasattr(layer, "out_proj"):
            mixer_parent, mixer_attr, mixer_kind = layer, "out_proj", "gdn"
        elif hasattr(layer, "o_proj"):
            mixer_parent, mixer_attr, mixer_kind = layer, "o_proj", "full_attn"
        else:
            raise ValueError(f"Layer {idx} missing supported mixer output projection (o_proj/out_proj)")

        ffn_block_attr: str | None = None
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
            ffn_parent: nn.Module = layer.mlp
            ffn_attr = "down_proj"
            ffn_block_attr = "mlp"
        elif hasattr(layer, "down_proj"):
            ffn_parent = layer
            ffn_attr = "down_proj"
        else:
            raise ValueError(f"Layer {idx} missing supported FFN down_proj")

        mixer_norm_attr = (
            "input_layernorm"
            if hasattr(layer, "input_layernorm")
            else ("norm1" if hasattr(layer, "norm1") else None)
        )
        ffn_norm_attr = (
            "post_attention_layernorm"
            if hasattr(layer, "post_attention_layernorm")
            else ("norm2" if hasattr(layer, "norm2") else None)
        )

        sites.append(
            {
                "layer_idx": idx,
                "layer_module": layer,
                "mixer_kind": mixer_kind,
                "mixer_parent": mixer_parent,
                "mixer_attr": mixer_attr,
                "mixer_block_attr": mixer_block_attr,
                "mixer_norm_attr": mixer_norm_attr,
                "ffn_parent": ffn_parent,
                "ffn_attr": ffn_attr,
                "ffn_block_attr": ffn_block_attr,
                "ffn_norm_attr": ffn_norm_attr,
            }
        )

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ValueError("Model missing lm_head.weight")
    return {"backbone": backbone, "layers": layers, "num_layers": len(layers), "sites": sites, "lm_head": lm_head}


def select_stratified_recipient_layers_v80(
    sites: Sequence[Mapping[str, Any]],
    n_selected: int,
) -> list[int]:
    """Stratify selected recipient layers across EVERY present mixer kind (GDN & Full-Attn, B11)."""
    if not sites or n_selected < 1:
        raise ValueError("sites must be non-empty and n_selected >= 1")
    n_tot = len(sites)
    k_target = min(int(n_selected), n_tot)
    by_kind: dict[str, list[int]] = {}
    for s in sites:
        by_kind.setdefault(str(s["mixer_kind"]), []).append(int(s["layer_idx"]))
    kinds = sorted(by_kind.keys())
    if len(kinds) == 1:
        idxs = by_kind[kinds[0]]
        if k_target == 1:
            return [idxs[len(idxs) // 2]]
        return sorted({idxs[round(i * (len(idxs) - 1) / (k_target - 1))] for i in range(k_target)})

    # Distribute budget proportionally across mixer types, guaranteeing >= 1 per present mixer kind
    chosen: set[int] = set()
    per_kind_base = max(1, k_target // len(kinds))
    for k_name in kinds:
        pool = by_kind[k_name]
        take = min(len(pool), per_kind_base)
        if take == 1:
            chosen.add(pool[len(pool) // 2])
        else:
            for i in range(take):
                chosen.add(pool[round(i * (len(pool) - 1) / (take - 1))])
    for s in sites:
        if len(chosen) >= k_target:
            break
        chosen.add(int(s["layer_idx"]))
    return sorted(chosen)[:k_target]


def freeze_model_backbone_v80(model: nn.Module) -> dict[int, bool]:
    """Freeze EVERY parameter in ``model`` and clear stale gradients before adapter attachment (B14)."""
    prev_flags: dict[int, bool] = {}
    for p in model.parameters():
        prev_flags[id(p)] = bool(p.requires_grad)
        p.requires_grad_(False)
        p.grad = None
    return prev_flags


def assert_only_adapters_trainable_v80(model: nn.Module, adapters: Sequence[SkillPackSiteAdapterV80]) -> None:
    """Fail closed if ANY non-adapter parameter has ``requires_grad=True`` or accumulated ``.grad``."""
    allowed = {id(p) for ad in adapters for p in (ad.factor_a, ad.factor_b)}
    leaked_req = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in allowed]
    leaked_grad = [n for n, p in model.named_parameters() if (p.grad is not None) and id(p) not in allowed]
    if leaked_req or leaked_grad:
        raise RuntimeError(
            f"Backbone gradient leakage detected (B14): trainable={leaked_req[:4]}, grads={leaked_grad[:4]}"
        )


def attach_site_adapters_v80(
    model: nn.Module,
    site_specs: Mapping[tuple[int, str], tuple[Tensor, Tensor, Tensor]],
) -> tuple[list[SkillPackSiteAdapterV80], dict[str, Any]]:
    """Freeze entire backbone, attach SkillPack adapters, verify trainable set, return rollback table."""
    prev_flags = freeze_model_backbone_v80(model)
    info = discover_decoder_projections_v80(model)
    sites = info["sites"]
    adapters: list[SkillPackSiteAdapterV80] = []
    replaced: dict[tuple[int, str], tuple[nn.Module, str, nn.Module]] = {}
    for (layer_idx, branch), (u_sub, fa, fb) in sorted(site_specs.items()):
        meta = sites[layer_idx]
        parent = meta["mixer_parent"] if branch == "mixer" else meta["ffn_parent"]
        attr = meta["mixer_attr"] if branch == "mixer" else meta["ffn_attr"]
        orig = getattr(parent, attr)
        replaced[(layer_idx, branch)] = (parent, attr, orig)
        ad = SkillPackSiteAdapterV80(orig, u_sub, fa, fb)
        setattr(parent, attr, ad)
        adapters.append(ad)
    assert_only_adapters_trainable_v80(model, adapters)
    return adapters, {"replaced": replaced, "prev_flags": prev_flags, "model": model}


def detach_site_adapters_v80(rollback: Mapping[str, Any]) -> None:
    """Losslessly restore original base projections and original ``requires_grad`` flags."""
    replaced = rollback["replaced"] if "replaced" in rollback else rollback
    for parent, attr, orig in replaced.values():
        setattr(parent, attr, orig)
    if "model" in rollback and "prev_flags" in rollback:
        prev_flags = rollback["prev_flags"]
        for p in rollback["model"].parameters():
            if id(p) in prev_flags:
                p.requires_grad_(bool(prev_flags[id(p)]))
            p.grad = None
