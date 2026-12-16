# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Matched Dense Multimodal Transformer Baseline (`StdDenseMM`) for Chord v6.6 Benchmarks.

Provides a fair, head-to-head Dense Multimodal Transformer baseline sharing the exact same
`BidirectionalVisionStemV66` vision encoder and SwiGLU/RoPE/RMSNorm backbone style as
`StdDense` in `models_dense.py`:
  - `mode="fine_patches"` (standard LLaVA/VLM style): projects ALL high-resolution visual
    patches (`H_p * W_p` tokens) directly into the dense `O((N_text + N_patches)^2)` causal/
    event-masked Transformer backbone (`SDPA` with completed-event visibility mask!).
  - `mode="summary_only"`: feeds ONLY the compressed `n_summary` visual summary tokens into
    the dense backbone (to isolate the benefit of Chord v6.6's external `FineEvidenceMemory`!).
  - Also acts as a drop-in pure-text `StdDense` model via `forward(ids, doc_id=...)` with
    exact document-boundary masking.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V66_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V66_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v66 as v66  # noqa: E402
import models_dense as md  # noqa: E402


class DenseMMBlock(nn.Module):
    """Standard pre-norm Dense Transformer block with RoPE, SwiGLU, and event-visibility mask."""

    def __init__(self, dim: int, heads: int, max_len: int, hidden: int):
        super().__init__()
        if dim % (2 * heads):
            raise ValueError("dim must be divisible by 2 * heads")
        self.heads = int(heads)
        self.d_head = dim // heads
        self.norm1 = md.RMSNorm(dim)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = md.RMSNorm(dim)
        self.ffn = md.SwiGLUFFN(dim, hidden)
        freq = 10000.0 ** (-torch.arange(0, self.d_head, 2, dtype=torch.float64) / self.d_head)
        angles = torch.outer(torch.arange(max_len, dtype=torch.float64), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        q, k, v = self.wqkv(h).chunk(3, dim=-1)
        q = q.view(b, n, self.heads, self.d_head).transpose(1, 2)
        k = k.view(b, n, self.heads, self.d_head).transpose(1, 2)
        v = v.view(b, n, self.heads, self.d_head).transpose(1, 2)
        q = md.apply_rope(q, self.cos, self.sin).to(v.dtype)
        k = md.apply_rope(k, self.cos, self.sin).to(v.dtype)
        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        x = x + self.wo(out.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.norm2(x))


class StdDenseMM(nn.Module):
    """Matched Dense Multimodal Transformer baseline (LLaVA-style fine patches or summary-only)."""

    def __init__(
        self,
        vocab: int,
        dim: int,
        depth: int,
        n_heads: int,
        max_len: int,
        tie_embeddings: bool = True,
        hidden_dim: int | None = None,
        enable_vision: bool = True,
        img_channels: int = 3,
        patch_size: int = 4,
        vis_dim: int = 128,
        vis_depth: int = 2,
        vis_heads: int = 4,
        n_summary_tokens: int = 16,
        use_fine_patches: bool = True,
    ):
        super().__init__()
        self.vocab = int(vocab)
        self.dim = int(dim)
        self.depth = int(depth)
        self.n_heads = int(n_heads)
        self.max_len = int(max_len)
        self.use_fine_patches = bool(use_fine_patches)

        self.emb = nn.Embedding(vocab, dim)
        self.vision_stem = (
            v66.BidirectionalVisionStemV66(
                in_channels=img_channels,
                patch_size=patch_size,
                vis_dim=vis_dim,
                vis_depth=vis_depth,
                vis_heads=vis_heads,
                rail_dim=dim,
                fine_dim=vis_dim,
                n_summary=n_summary_tokens,
                rail_rms_scale=0.02,
            )
            if enable_vision
            else None
        )
        self.fine_to_model = (
            nn.Linear(vis_dim, dim, bias=False) if (enable_vision and use_fine_patches) else None
        )
        self.blocks = nn.ModuleList(
            DenseMMBlock(dim, n_heads, max_len, hidden=hidden_dim or 3 * dim)
            for _ in range(depth)
        )
        self.norm_f = md.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        if tie_embeddings:
            self.head.weight = self.emb.weight

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=0.02)
            if not tie_embeddings:
                nn.init.normal_(self.head.weight, std=0.02)
            if self.fine_to_model is not None:
                nn.init.normal_(self.fine_to_model.weight, std=0.02)
            for blk in self.blocks:
                nn.init.normal_(blk.wqkv.weight, std=0.02)
                nn.init.normal_(blk.wo.weight, std=0.02 / math.sqrt(2 * depth))
                nn.init.normal_(blk.ffn.gate.weight, std=0.02)
                nn.init.normal_(blk.ffn.up.weight, std=0.02)
                nn.init.normal_(blk.ffn.down.weight, std=0.02 / math.sqrt(2 * depth))

    def _build_event_mask(
        self, doc_id: torch.Tensor, event_id: torch.Tensor
    ) -> torch.Tensor:
        """Boolean `[B, 1, N, N]` completed-event visibility mask matching Lean `Permits`."""
        permits = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1)) & (
            event_id.unsqueeze(1) <= event_id.unsqueeze(2)
        )
        return permits.unsqueeze(1)  # [B, 1, Q, K]

    def forward(
        self,
        ids: torch.Tensor,
        positions=None,
        doc_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n = ids.shape
        x = self.emb(ids)
        attn_mask = None
        if doc_id is not None and n > 1 and bool((doc_id[:, 1:] != doc_id[:, :-1]).any().item()):
            ev = torch.arange(n, device=ids.device, dtype=torch.int64).unsqueeze(0).expand(b, n)
            attn_mask = self._build_event_mask(doc_id.to(torch.int64), ev)
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        return self.head(self.norm_f(v66._select_v66(x, positions)))

    def forward_multimodal(
        self,
        prefix_ids: torch.Tensor | None,
        images: torch.Tensor,
        suffix_ids: torch.Tensor,
        positions=None,
    ) -> tuple[torch.Tensor, int]:
        """Forward `[prefix_ids | image_tokens | suffix_ids]` -> `(logits, n_img_tokens)`."""
        if self.vision_stem is None:
            raise RuntimeError("enable_vision=False")
        b = images.size(0)
        device = images.device
        summaries, fine_feats, _ = self.vision_stem(images)
        if self.use_fine_patches:
            img_toks = self.fine_to_model(fine_feats)
        else:
            img_toks = summaries
        n_img = img_toks.size(1)

        parts_x, parts_ev = [], []
        cur_ev = 0
        if prefix_ids is not None and prefix_ids.size(1) > 0:
            n_pre = prefix_ids.size(1)
            parts_x.append(self.emb(prefix_ids))
            parts_ev.append(torch.arange(n_pre, device=device, dtype=torch.int64).unsqueeze(0).expand(b, n_pre))
            cur_ev = n_pre

        parts_x.append(img_toks)
        parts_ev.append(torch.full((b, n_img), cur_ev, device=device, dtype=torch.int64))
        cur_ev += 1

        if suffix_ids.size(1) > 0:
            n_suf = suffix_ids.size(1)
            parts_x.append(self.emb(suffix_ids))
            parts_ev.append(
                torch.arange(cur_ev, cur_ev + n_suf, device=device, dtype=torch.int64)
                .unsqueeze(0)
                .expand(b, n_suf)
            )

        x = torch.cat(parts_x, dim=1)
        ev = torch.cat(parts_ev, dim=1)
        doc = torch.zeros_like(ev)
        attn_mask = self._build_event_mask(doc, ev)
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        logits = self.head(self.norm_f(v66._select_v66(x, positions)))
        return logits, n_img


def _self_test() -> dict:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StdDenseMM(
        vocab=128, dim=64, depth=4, n_heads=4, max_len=256,
        enable_vision=True, img_channels=3, patch_size=4, vis_dim=64, vis_depth=1, vis_heads=4,
        n_summary_tokens=8, use_fine_patches=True,
    ).to(device)
    pre = torch.randint(0, 128, (2, 10), device=device)
    imgs = torch.randn(2, 3, 16, 16, device=device)  # 16 fine patches
    suf = torch.randint(0, 128, (2, 14), device=device)
    logits, n_img = model.forward_multimodal(pre, imgs, suf)
    assert n_img == 16 and logits.shape == (2, 10 + 16 + 14, 128)
    # Verify exact prefix causality under future suffix perturbation
    with torch.no_grad():
        suf2 = suf.clone()
        suf2[:, 6:] = (suf2[:, 6:] + 7) % 128
        la, _ = model.forward_multimodal(pre, imgs, suf)
        lb, _ = model.forward_multimodal(pre, imgs, suf2)
        diff = float((la[:, :10 + 16 + 6] - lb[:, :10 + 16 + 6]).abs().max().item())
        assert diff < 1e-6, diff
    return {
        "device": str(device),
        "n_img_fine_patches": n_img,
        "logits_shape": list(logits.shape),
        "prefix_causality_max_diff": diff,
        "params": md.count_params(model),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
