#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Shared validation, memory-bounded backbone execution, dataset, and provenance helpers.

Used exclusively by the thin CLI reproduction runners under ``scripts/reproduce/``.
Delegates all mathematical compilation, sketching, evaluation, and strict RFC-8259
provenance logic to the cleared library modules in ``benchmarks/v7_0_transport/``.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import random
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V70_DIR = REPO_ROOT / "benchmarks" / "v7_0_transport"
if str(V70_DIR) not in sys.path:
    sys.path.insert(0, str(V70_DIR))

import chord_v70_macroblock as mb70  # noqa: E402
import pilot_qwen35_0p8b_v70 as pilot  # noqa: E402

PATH_LABEL_CHOICES: tuple[str, str] = ("fast", "certified")
_CUDA_DEV_RE = re.compile(r"^cuda(?::([0-9]+))?$")


def resolve_device(req: str) -> torch.device:
    """Strictly validate ``--device`` (only ``cpu``, ``cuda``, or ``cuda:<idx>`` allowed)."""
    if not isinstance(req, str) or not req.strip():
        raise ValueError(f"--device must be 'cpu' or 'cuda[:<index>]', got {req!r}")
    s = req.strip()
    if s == "cpu":
        return torch.device("cpu")
    m = _CUDA_DEV_RE.match(s)
    if m is None:
        raise ValueError(
            f"Unsupported --device {req!r}; only 'cpu', 'cuda', or 'cuda:<non-negative int>' are permitted"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(f"Requested --device {req!r} but CUDA is not available on this host")
    if m.group(1) is not None:
        idx = int(m.group(1))
        n_dev = int(torch.cuda.device_count())
        if idx < 0 or idx >= n_dev:
            raise ValueError(f"Requested --device {req!r} out of range for {n_dev} CUDA device(s)")
        return torch.device("cuda", idx)
    return torch.device("cuda")


def validate_nonneg_seed(seed: int, name: str = "--seed") -> int:
    """Validate that a CLI seed is a non-negative integer (rejecting bool and negatives)."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {seed!r}")
    return int(seed)


def parse_csv_ints(
    raw: str,
    name: str,
    *,
    min_val: int = 1,
    max_val: int | None = None,
    unique: bool = False,
) -> tuple[int, ...]:
    """Strictly parse a comma-separated list of integers, rejecting any empty slot."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty comma-separated integer list, got {raw!r}")
    pieces = raw.split(",")
    vals: list[int] = []
    for piece in pieces:
        tok = piece.strip()
        if not tok:
            raise ValueError(f"{name} contains an empty CSV entry in {raw!r}")
        try:
            v = int(tok)
        except ValueError as exc:
            raise ValueError(f"{name} contains non-integer entry {tok!r} in {raw!r}") from exc
        if v < min_val:
            raise ValueError(f"{name} entries must be >= {min_val}, got {v} in {raw!r}")
        if max_val is not None and v > max_val:
            raise ValueError(f"{name} entries must be <= {max_val}, got {v} in {raw!r}")
        vals.append(v)
    if unique and len(set(vals)) != len(vals):
        raise ValueError(f"{name} contains duplicate entries: {tuple(vals)}")
    return tuple(vals)


def parse_csv_floats(
    raw: str,
    name: str,
    *,
    low: float = 0.0,
    high: float = 1.0,
    strict_bounds: bool = True,
) -> tuple[float, ...]:
    """Strictly parse a comma-separated list of finite floats, rejecting empty slots."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty comma-separated float list, got {raw!r}")
    pieces = raw.split(",")
    vals: list[float] = []
    for piece in pieces:
        tok = piece.strip()
        if not tok:
            raise ValueError(f"{name} contains an empty CSV entry in {raw!r}")
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(f"{name} contains non-float entry {tok!r} in {raw!r}") from exc
        if not math.isfinite(v):
            raise ValueError(f"{name} contains non-finite value {v!r} in {raw!r}")
        if strict_bounds:
            if not (low < v < high):
                raise ValueError(f"{name} entries must be strictly in ({low}, {high}), got {v}")
        else:
            if not (low <= v <= high):
                raise ValueError(f"{name} entries must be in [{low}, {high}], got {v}")
        vals.append(v)
    return tuple(vals)


def parse_csv_strings(raw: str, name: str, *, unique: bool = False) -> tuple[str, ...]:
    """Strictly parse a comma-separated list of non-empty strings, rejecting empty slots."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty comma-separated list, got {raw!r}")
    pieces = raw.split(",")
    vals: list[str] = []
    for piece in pieces:
        tok = piece.strip()
        if not tok:
            raise ValueError(f"{name} contains an empty CSV entry in {raw!r}")
        vals.append(tok)
    if unique and len(set(vals)) != len(vals):
        raise ValueError(f"{name} contains duplicate entries: {tuple(vals)}")
    return tuple(vals)


def mean_std(vals: Sequence[float]) -> dict[str, float]:
    """Overflow-safe population mean and std via scaled ``math.fsum``."""
    if not vals:
        raise ValueError("mean_std requires a non-empty sequence")
    fvals = [float(v) for v in vals]
    if not all(math.isfinite(v) for v in fvals):
        raise ValueError(f"Non-finite values in mean_std: {fvals}")
    scale = max(abs(v) for v in fvals)
    if scale == 0.0:
        return {"mean": 0.0, "std": 0.0}
    n = float(len(fvals))
    mean_s = math.fsum(v / scale for v in fvals) / n
    var_s = math.fsum(((v / scale) - mean_s) ** 2 for v in fvals) / n
    return {"mean": float(mean_s * scale), "std": float(math.sqrt(max(0.0, var_s)) * scale)}


def _average_ranks(xs: Sequence[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * float(i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Exact tie-aware Spearman rank correlation with constant-vector guard."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError(f"spearman_rank_corr requires equal-length sequences of len >= 2, got {len(xs)} and {len(ys)}")
    fx = [float(v) for v in xs]
    fy = [float(v) for v in ys]
    rx = _average_ranks(fx)
    ry = _average_ranks(fy)
    mx = math.fsum(rx) / float(len(rx))
    my = math.fsum(ry) / float(len(ry))
    dx = [r - mx for r in rx]
    dy = [r - my for r in ry]
    vx = math.fsum(a * a for a in dx)
    vy = math.fsum(b * b for b in dy)
    if vx <= 0.0 or vy <= 0.0:
        return None
    cov = math.fsum(a * b for a, b in zip(dx, dy, strict=True))
    rho = cov / math.sqrt(vx * vy)
    return float(max(-1.0, min(1.0, rho)))


def count_same_doc_transitions(batches: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> int:
    """Count exact shifted same-doc next-token targets across ``(input_ids, doc_ids)`` batches."""
    total = 0
    for _x, d in batches:
        if d.ndim == 2 and int(d.shape[1]) > 1:
            total += int(d[:, 1:].eq(d[:, :-1]).sum().item())
    return total


def module_structural_summary(mod: nn.Module) -> dict[str, Any]:
    """Build a pure-metadata structural summary (0 weight transfers) for config fingerprinting."""
    attrs: dict[str, Any] = {}
    for attr in (
        "vocab_size",
        "d_model",
        "v_head",
        "v_mid",
        "v_far",
        "r_mid",
        "r_far",
        "in_features",
        "out_features",
    ):
        if hasattr(mod, attr):
            val = getattr(mod, attr)
            if isinstance(val, (int, float, str, bool)) or val is None:
                attrs[attr] = val
    return {
        "class": type(mod).__name__,
        "attrs": attrs,
        "params": {
            k: {"shape": [int(s) for s in p.shape], "dtype": str(p.dtype)}
            for k, p in mod.named_parameters()
        },
        "buffers": {
            k: {"shape": [int(s) for s in b.shape], "dtype": str(b.dtype)}
            for k, b in mod.named_buffers()
        },
    }


def stamp_extra_dependencies(provenance: dict[str, Any], extra_files: Sequence[Path]) -> None:
    """Insert exact SHA-256 hashes of ``extra_files`` into ``provenance['dependency_sha256']``."""
    dep_map = dict(provenance.get("dependency_sha256", {}))
    for fp in extra_files:
        p = Path(fp).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Dependency file does not exist: {p}")
        dep_map[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    provenance["dependency_sha256"] = {k: dep_map[k] for k in sorted(dep_map.keys())}


# ============================================================================
# Memory-Bounded Fast SDPA & Certified Backbone Forward Helpers (B8, B9)
# ============================================================================


def _sdpa_gqa(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float,
) -> torch.Tensor:
    """Call PyTorch SDPA with native GQA support (zero ``[B, H, T, T]`` FP64 allocation)."""
    h_q = int(qh.shape[1])
    h_kv = int(kh.shape[1])
    if h_q != h_kv:
        try:
            return F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=attn_mask, is_causal=is_causal, scale=scale, enable_gqa=True
            )
        except TypeError:
            rep = h_q // h_kv
            kh = kh.repeat_interleave(rep, dim=1)
            vh = vh.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask, is_causal=is_causal, scale=scale)


@torch.no_grad()
def _fast_sdpa_attn_sublayer(
    attn_sublayer: Any,
    h: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    q_chunk_size: int = 512,
) -> torch.Tensor:
    """Memory-bounded exact-math SDPA execution for ``QwenAttnSubLayer`` / ``ChordV70AttnSubLayer``.

    Eliminates the ``O(B * H * T^2)`` FP64 ``_exact_attn_fp_bound`` tensors (which exceed 32 GiB
    at ``B=2, H=8, T=8192``) and emits 0 host scalar syncs (``#666``). Preserves exact GQA,
    partial RoPE, QK RMSNorm, sigmoid output gating, doc-segment causal isolation, and optional
    reversible rail FFN.
    """
    bsz, seqlen, _ = h.shape
    xn = attn_sublayer.input_norm(h)
    mixer = attn_sublayer.mixer

    qg = mixer.q_proj(xn).view(bsz, seqlen, mixer.num_q_heads, mixer.head_dim * 2)
    q_raw, gate = torch.chunk(qg, 2, dim=-1)
    k_raw = mixer.k_proj(xn).view(bsz, seqlen, mixer.num_kv_heads, mixer.head_dim)
    v_raw = mixer.v_proj(xn).view(bsz, seqlen, mixer.num_kv_heads, mixer.head_dim)

    q = mixer.q_norm(q_raw)
    k = mixer.k_norm(k_raw)
    q = mb70.apply_partial_rope(q, mixer.rotary_dim, rope_theta=mixer.rope_theta, positions=positions)
    k = mb70.apply_partial_rope(k, mixer.rotary_dim, rope_theta=mixer.rope_theta, positions=positions)

    qh = q.permute(0, 2, 1, 3)  # [B, H_q, T, D]
    kh = k.permute(0, 2, 1, 3)  # [B, H_kv, T, D]
    vh = v_raw.permute(0, 2, 1, 3)  # [B, H_kv, T, D]
    scale = 1.0 / math.sqrt(float(mixer.head_dim))

    if doc_ids is None:
        out_h = _sdpa_gqa(qh, kh, vh, is_causal=True, scale=scale)
    else:
        seg_ids = mb70._compute_doc_segment_ids(doc_ids.to(device=h.device), (bsz, seqlen))
        q_blk = max(1, int(q_chunk_size))
        if seqlen <= q_blk:
            t_idx = torch.arange(seqlen, device=h.device, dtype=torch.long)
            causal_m = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)  # [T, T]
            doc_m = seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)  # [B, T, T]
            valid_m = (causal_m.unsqueeze(0) & doc_m).unsqueeze(1)  # [B, 1, T, T]
            out_h = _sdpa_gqa(qh, kh, vh, attn_mask=valid_m, is_causal=False, scale=scale)
        else:
            out_chunks: list[torch.Tensor] = []
            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                q_c = qh[:, :, t0:t1, :]
                k_c = kh[:, :, :t1, :]
                v_c = vh[:, :, :t1, :]
                q_pos = torch.arange(t0, t1, device=h.device, dtype=torch.long).unsqueeze(1)
                k_pos = torch.arange(0, t1, device=h.device, dtype=torch.long).unsqueeze(0)
                causal_c = k_pos <= q_pos  # [Q_c, t1]
                doc_c = seg_ids[:, t0:t1].unsqueeze(2) == seg_ids[:, :t1].unsqueeze(1)  # [B, Q_c, t1]
                valid_c = (causal_c.unsqueeze(0) & doc_c).unsqueeze(1)  # [B, 1, Q_c, t1]
                out_chunks.append(_sdpa_gqa(q_c, k_c, v_c, attn_mask=valid_c, is_causal=False, scale=scale))
            out_h = torch.cat(out_chunks, dim=2)

    attn_out = out_h.permute(0, 2, 1, 3).to(dtype=q.dtype)
    gated = attn_out * torch.sigmoid(gate)
    m_out = mixer.o_proj(gated.reshape(bsz, seqlen, mixer.num_q_heads * mixer.head_dim))

    h_mid = h + m_out
    fn = attn_sublayer.post_attn_norm(h_mid)
    f_out = attn_sublayer.mlp(fn, return_trace=False)
    h_out = h_mid + f_out

    if getattr(attn_sublayer, "use_reversible_rails", False) and getattr(attn_sublayer, "rail_ffn", None) is not None:
        u_r, v_r = attn_sublayer.rail_ffn.forward_rails(h_out, h_out)
        work_dtype = torch.float64 if h_out.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
            h_out = (0.5 * u_r.to(dtype=work_dtype) + 0.5 * v_r.to(dtype=work_dtype)).to(dtype=h_out.dtype)
    return h_out


@torch.no_grad()
def forward_backbone_with_macros(
    model: Any,
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    *,
    embed_override: Callable[[torch.Tensor], torch.Tensor] | None = None,
    path_label: str = "fast",
    attn_mode: str | None = None,
    need_macro_outs: bool = True,
    sdpa_q_chunk_size: int = 512,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute ``(h_post, macro_outs, h_embed, h_pre)`` honoring ``path_label`` (`B8`, `B9`).

    - ``path_label == 'certified'``: executes the exact FP64-checked certified attention path
      (matching ``forward_with_traces`` bit-for-bit on ``ChordV70Model`` ``grouped_paged`` and
      ``paged_secant`` while keeping ``return_trace=False`` on Delta banks).
    - ``path_label == 'fast'``: executes memory-bounded SDPA for dense ``exact`` / ``anchor_exact``
      attention (eliminating 32 GiB FP64 ``[B, H, T, T]`` allocations and ``#666`` certificate
      scalar syncs at ``T=8192``) and non-certified deployed fast paths (``_need_cert=False``) for
      ``grouped_paged`` / ``paged_secant``.
    """
    if path_label not in PATH_LABEL_CHOICES:
        raise ValueError(f"path_label must be one of {PATH_LABEL_CHOICES}, got {path_label!r}")

    h = embed_override(input_ids) if embed_override is not None else model.embed_tokens(input_ids)
    h_embed = h
    if len(model.macro_blocks) > 0:
        is_ac = bool(torch.is_autocast_enabled(h.device.type)) if hasattr(torch, "is_autocast_enabled") else False
        if not is_ac and len(model.macro_blocks[0].deltas) > 0:
            core_dt = model.macro_blocks[0].deltas[0].mixer.in_proj_qkv.weight.dtype
            if h.dtype != core_dt:
                h = h.to(dtype=core_dt)

    macro_outs: list[torch.Tensor] = []
    is_student = isinstance(model, mb70.ChordV70Model)
    for blk in model.macro_blocks:
        if is_student:
            eff_mode = str(attn_mode) if attn_mode is not None else str(blk.attn.mixer.default_mode)
            if path_label == "certified":
                for d_layer in blk.deltas:
                    h = d_layer(h, doc_ids=doc_ids, return_trace=False)
                h, a_tr = blk.attn(h, doc_ids=doc_ids, attn_mode=attn_mode, return_trace=True)
                del a_tr
            elif eff_mode in ("exact", "anchor_exact"):
                for d_layer in blk.deltas:
                    h = d_layer(h, doc_ids=doc_ids, return_trace=False)
                h = _fast_sdpa_attn_sublayer(blk.attn, h, doc_ids=doc_ids, q_chunk_size=sdpa_q_chunk_size)
            else:
                h = blk(h, doc_ids=doc_ids, attn_mode=attn_mode, return_trace=False)
        else:
            if path_label == "certified":
                h = blk(h, doc_ids=doc_ids, return_trace=False)
            else:
                for d_layer in blk.deltas:
                    h = d_layer(h, doc_ids=doc_ids, return_trace=False)
                h = _fast_sdpa_attn_sublayer(blk.attn, h, doc_ids=doc_ids, q_chunk_size=sdpa_q_chunk_size)
        if need_macro_outs:
            macro_outs.append(h)

    h_pre = h
    return model.final_norm(h), macro_outs, h_embed, h_pre


@torch.no_grad()
def forward_backbone_h_post(
    model: Any,
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    *,
    embed_override: Callable[[torch.Tensor], torch.Tensor] | None = None,
    path_label: str = "fast",
    attn_mode: str | None = None,
    sdpa_q_chunk_size: int = 512,
) -> torch.Tensor:
    """Compute ``h_final_post_norm`` with ZERO ``[B, T, V]`` logit allocation, honoring ``path_label``."""
    h_post, _macros, _h_emb, _h_pre = forward_backbone_with_macros(
        model,
        input_ids,
        doc_ids=doc_ids,
        embed_override=embed_override,
        path_label=path_label,
        attn_mode=attn_mode,
        need_macro_outs=False,
        sdpa_q_chunk_size=sdpa_q_chunk_size,
    )
    return h_post


@contextlib.contextmanager
def fast_sdpa_eval_context(
    pilot_mod: Any,
    *,
    enabled: bool,
    sdpa_q_chunk_size: int = 512,
) -> Iterator[None]:
    """Route ``pilot_mod.evaluate_model_vs_teacher`` through shared fast SDPA when ``enabled=True`` (`B8`)."""
    if not enabled:
        yield
        return

    orig_fn = pilot_mod._forward_hidden_and_macro_outs

    @torch.no_grad()
    def _fast_forward_hidden_and_macro_outs(
        model: Any,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attn_mode: str | None = None,
        need_macro_outs: bool = True,
        certified_attn_trace: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        return forward_backbone_with_macros(
            model,
            input_ids,
            doc_ids=doc_ids,
            path_label="certified" if certified_attn_trace else "fast",
            attn_mode=attn_mode,
            need_macro_outs=need_macro_outs,
            sdpa_q_chunk_size=sdpa_q_chunk_size,
        )

    pilot_mod._forward_hidden_and_macro_outs = _fast_forward_hidden_and_macro_outs
    try:
        yield
    finally:
        pilot_mod._forward_hidden_and_macro_outs = orig_fn


def make_model_hidden_fn(
    model: Any,
    device: torch.device,
    *,
    embed_override: Callable[[torch.Tensor], torch.Tensor] | None = None,
    path_label: str = "fast",
    attn_mode: str | None = None,
    sdpa_q_chunk_size: int = 512,
) -> Callable[..., torch.Tensor]:
    """Wrap a backbone as a zero-OOM ``(input_ids, doc_ids=..., attention_mask=...) -> h_post`` callback."""
    if path_label not in PATH_LABEL_CHOICES:
        raise ValueError(f"path_label must be one of {PATH_LABEL_CHOICES}, got {path_label!r}")

    @torch.no_grad()
    def _hidden_fn(
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_d = input_ids.to(device=device)
        d_d = None if doc_ids is None else doc_ids.to(device=device)
        h_post = forward_backbone_h_post(
            model,
            x_d,
            d_d,
            embed_override=embed_override,
            path_label=path_label,
            attn_mode=attn_mode,
            sdpa_q_chunk_size=sdpa_q_chunk_size,
        ).detach()
        if attention_mask is not None:
            am = attention_mask.to(device=device, dtype=torch.bool).unsqueeze(-1)
            h_post = torch.where(am, h_post, torch.zeros_like(h_post))
        return h_post

    return _hidden_fn


# ============================================================================
# Shared WikiText-103 / WikiText-2 + std / div16 Split Loaders (B1, B2, B4, N3)
# ============================================================================


def _pack_articles_contiguous(
    articles: Sequence[str],
    tokenizer: Any,
    *,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    start_doc_id: int = 0,
    track_bytes: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int | None]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    stride = int(batch_size) * int(seq_len)
    needed_tokens = int(max_batches) * stride
    tok_buf: list[int] = []
    doc_buf: list[int] = []
    byte_buf: list[int] | None = [] if track_bytes else None
    doc_idx = int(start_doc_id)
    used_articles = 0
    for art in articles:
        ids, spans = pilot._tokenize_with_exact_utf8_byte_spans(tokenizer, art, eos_id=eos_id)
        used_articles += 1
        if not ids:
            continue
        tok_buf.extend(ids)
        doc_buf.extend([doc_idx] * len(ids))
        if byte_buf is not None:
            if spans is None or len(spans) != len(ids):
                byte_buf = None
            else:
                byte_buf.extend(spans)
        doc_idx += 1
        if len(tok_buf) >= needed_tokens:
            break

    usable = min(int(max_batches), len(tok_buf) // stride)
    if usable <= 0:
        raise RuntimeError(f"Corpus split yielded only {len(tok_buf)} tokens (< batch_size*seq_len={stride})")
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    scored_bytes: int | None = 0 if byte_buf is not None else None
    for bi in range(usable):
        s = bi * stride
        e = s + stride
        t_ten = torch.tensor(tok_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
        d_ten = torch.tensor(doc_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
        batches.append((t_ten, d_ten))
        if byte_buf is not None and scored_bytes is not None:
            b_ten = torch.tensor(byte_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
            same_doc = d_ten[:, 1:].eq(d_ten[:, :-1])
            scored_bytes += int(b_ten[:, 1:][same_doc].sum().item())
    return batches, used_articles, scored_bytes


def pack_diverse_articles(
    articles: Sequence[str],
    tokenizer: Any,
    *,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    target_articles: int = 32,
    seed: int | None = None,
    track_bytes: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int, int | None]:
    """Pack balanced batches across evenly-spaced or seed-addressed articles (pure function of ``seed``)."""
    n_art = len(articles)
    if n_art <= 0:
        raise RuntimeError("No articles available to pack")
    eos_id = getattr(tokenizer, "eos_token_id", None)
    stride = int(batch_size) * int(seq_len)
    needed_tokens = int(max_batches) * stride
    min_tok_per_art = min(64, max(16, int(seq_len)))
    max_diverse = max(1, needed_tokens // min_tok_per_art)
    eff_target = min(int(target_articles), max_diverse, n_art)

    if seed is None:
        if eff_target == 1:
            selected_indices = [0]
        else:
            selected_indices = [(i * (n_art - 1)) // (eff_target - 1) for i in range(eff_target)]
    else:
        rng = random.Random(validate_nonneg_seed(int(seed), "pack_diverse_articles.seed"))
        all_indices = list(range(n_art))
        rng.shuffle(all_indices)
        selected_indices = all_indices[:eff_target]

    chosen_set: set[int] = set()
    tokenized_pool: list[tuple[int, list[int], list[int] | None]] = []
    avail_tokens = 0
    for idx in selected_indices:
        if idx in chosen_set:
            continue
        chosen_set.add(idx)
        ids, spans = pilot._tokenize_with_exact_utf8_byte_spans(tokenizer, articles[idx], eos_id=eos_id)
        if ids:
            tokenized_pool.append((idx, ids, spans if track_bytes else None))
            avail_tokens += len(ids)

    if avail_tokens < needed_tokens:
        fallback_order = list(range(n_art))
        if seed is not None:
            rng_fb = random.Random(int(seed) ^ 0x9E3779B9)
            rng_fb.shuffle(fallback_order)
        for idx in fallback_order:
            if idx in chosen_set:
                continue
            chosen_set.add(idx)
            ids, spans = pilot._tokenize_with_exact_utf8_byte_spans(tokenizer, articles[idx], eos_id=eos_id)
            if ids:
                tokenized_pool.append((idx, ids, spans if track_bytes else None))
                avail_tokens += len(ids)
                if avail_tokens >= needed_tokens:
                    break

    if seed is None:
        tokenized_pool.sort(key=lambda item: item[0])
    quotas = pilot._allocate_balanced_article_quotas([len(ids) for _, ids, _ in tokenized_pool], needed_tokens)

    tok_buf: list[int] = []
    doc_buf: list[int] = []
    byte_buf: list[int] | None = [] if track_bytes else None
    doc_idx = 0
    for (_art_idx, ids, spans), q_i in zip(tokenized_pool, quotas, strict=True):
        if q_i <= 0:
            continue
        tok_buf.extend(ids[:q_i])
        doc_buf.extend([doc_idx] * q_i)
        if byte_buf is not None:
            if spans is None or len(spans) != len(ids):
                byte_buf = None
            else:
                byte_buf.extend(spans[:q_i])
        doc_idx += 1

    usable = min(int(max_batches), len(tok_buf) // stride)
    if usable <= 0:
        raise RuntimeError(f"Diverse split yielded only {len(tok_buf)} tokens (< batch_size*seq_len={stride})")
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    scored_bytes: int | None = 0 if byte_buf is not None else None
    for bi in range(usable):
        s = bi * stride
        e = s + stride
        t_ten = torch.tensor(tok_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
        d_ten = torch.tensor(doc_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
        batches.append((t_ten, d_ten))
        if byte_buf is not None and scored_bytes is not None:
            b_ten = torch.tensor(byte_buf[s:e], dtype=torch.long).view(batch_size, seq_len)
            same_doc = d_ten[:, 1:].eq(d_ten[:, :-1])
            scored_bytes += int(b_ten[:, 1:][same_doc].sum().item())
    return batches, doc_idx, scored_bytes


def load_wikitext_articles(
    *,
    calib_corpus: str = "wikitext103",
    cache_dir: str | None = None,
) -> tuple[list[str], list[str], str]:
    """Load WikiText-103 or WikiText-2 train articles + WikiText-2 validation articles."""
    if calib_corpus not in ("wikitext103", "wikitext2"):
        raise ValueError(f"calib_corpus must be 'wikitext103' or 'wikitext2', got {calib_corpus!r}")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Full mode requires `datasets` installed for WikiText; refusing synthetic fallback") from exc

    ds_kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        ds_kwargs["cache_dir"] = cache_dir
    train_cfg = "wikitext-103-raw-v1" if calib_corpus == "wikitext103" else "wikitext-2-raw-v1"
    ds_train = load_dataset("Salesforce/wikitext", train_cfg, split="train", **ds_kwargs)
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", **ds_kwargs)
    train_articles = pilot._reconstruct_wikitext_articles(ds_train)
    val_articles = pilot._reconstruct_wikitext_articles(ds_val)
    return train_articles, val_articles, f"Salesforce/wikitext:{train_cfg}"


def load_wikitext_std_and_div16_val(
    val_articles: Sequence[str],
    tokenizer: Any,
    *,
    seq_len: int = 512,
    batch_size: int = 1,
    val_std_batches_n: int = 4,
    val_div16_batches_n: int = 16,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
    dict[str, Any],
]:
    """Build BOTH ``std`` (default 2,048 tok) AND ``div16`` (default 8,192 tok) validation splits."""
    val_std, std_arts, std_bytes = _pack_articles_contiguous(
        val_articles,
        tokenizer,
        seq_len=seq_len,
        batch_size=batch_size,
        max_batches=val_std_batches_n,
        start_doc_id=0,
        track_bytes=True,
    )
    val_div16, div16_arts, div16_bytes = pack_diverse_articles(
        val_articles,
        tokenizer,
        seq_len=seq_len,
        batch_size=batch_size,
        max_batches=val_div16_batches_n,
        target_articles=16,
        seed=None,
        track_bytes=True,
    )
    meta: dict[str, Any] = {
        "val_std_batches": len(val_std),
        "val_std_articles": int(std_arts),
        "val_std_tokens": int(sum(int(x.numel()) for x, _ in val_std)),
        "val_std_same_doc_transitions": count_same_doc_transitions(val_std),
        "val_std_scored_utf8_bytes": std_bytes,
        "val_div16_batches": len(val_div16),
        "val_div16_articles": int(div16_arts),
        "val_div16_tokens": int(sum(int(x.numel()) for x, _ in val_div16)),
        "val_div16_same_doc_transitions": count_same_doc_transitions(val_div16),
        "val_div16_scored_utf8_bytes": div16_bytes,
    }
    return val_std, val_div16, meta
