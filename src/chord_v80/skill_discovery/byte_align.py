# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lossless single-pass raw-byte token decoding & exact packed prefix byte-boundary alignment (B05)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_SP_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _build_gpt2_unicode_to_byte() -> dict[str, int]:
    """Invert the standard GPT-2 / Qwen2 / Qwen3.5 byte-level BPE unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


_GPT2_U2B: dict[str, int] = _build_gpt2_unicode_to_byte()


def extract_token_raw_bytes_v80(tokenizer: Any, vocab_size: int) -> list[bytes | None]:
    """Recover lossless raw emitted bytes per token ID in one O(V) pass (fixes U+FFFD -> 239 bug)."""
    v_sz = int(vocab_size)
    if v_sz < 1:
        raise ValueError(f"vocab_size must be >= 1, got {v_sz}")

    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = int(eos_raw) if eos_raw is not None else None
    special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None}

    if hasattr(tokenizer, "raw_bytes_for_id"):
        return [
            None if (tid == eos_id or tid in special_ids) else tokenizer.raw_bytes_for_id(tid)
            for tid in range(v_sz)
        ]

    pieces: list[str | None] | None = None
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            raw_pieces = tokenizer.convert_ids_to_tokens(list(range(v_sz)))
            if isinstance(raw_pieces, list) and len(raw_pieces) == v_sz:
                pieces = raw_pieces
        except Exception:
            pieces = None

    out: list[bytes | None] = [None] * v_sz
    for tid in range(v_sz):
        if (eos_id is not None and tid == eos_id) or tid in special_ids:
            continue
        tok_str = pieces[tid] if pieces is not None else None
        if isinstance(tok_str, str) and tok_str:
            if "\ufffd" in tok_str:
                continue
            m_hex = _SP_BYTE_TOKEN_RE.match(tok_str)
            if m_hex is not None:
                out[tid] = bytes([int(m_hex.group(1), 16)])
                continue
            if all(ch in _GPT2_U2B for ch in tok_str):
                out[tid] = bytes(_GPT2_U2B[ch] for ch in tok_str)
                continue
        if hasattr(tokenizer, "decode"):
            decoded = str(tokenizer.decode([tid]))
            if decoded and "\ufffd" not in decoded:
                out[tid] = decoded.encode("utf-8")
    return out


def compute_packed_prefix_bytes_v80(
    token_ids: Sequence[int],
    raw_bytes_map: Sequence[bytes | None],
    *,
    n_valid: int | None = None,
) -> list[bytes | None]:
    """Compute exact cumulative raw byte prefixes for a packed token sequence (None on unmappable/pad)."""
    limit = len(token_ids) if n_valid is None else min(len(token_ids), max(0, int(n_valid)))
    acc = bytearray()
    prefs: list[bytes | None] = []
    broken = False
    for idx in range(len(token_ids)):
        if idx >= limit or broken:
            prefs.append(None)
            continue
        tid = int(token_ids[idx])
        piece = raw_bytes_map[tid] if 0 <= tid < len(raw_bytes_map) else None
        if piece is None or len(piece) == 0:
            broken = True
            prefs.append(None)
            continue
        acc.extend(piece)
        prefs.append(bytes(acc))
    return prefs


def align_packed_histories_v80(
    prefix_bytes_a: Sequence[Sequence[bytes | None]],
    prefix_bytes_b: Sequence[Sequence[bytes | None]],
) -> list[tuple[list[int], list[int]]]:
    """Align ACTUAL packed sequences strictly where full causal prefix bytes are IDENTICAL (B05)."""
    aligned: list[tuple[list[int], list[int]]] = []
    for pa, pb in zip(prefix_bytes_a, prefix_bytes_b, strict=True):
        prefix_to_idx_a: dict[bytes, int] = {}
        for idx, p_bytes in enumerate(pa):
            if p_bytes is not None and len(p_bytes) > 0 and p_bytes not in prefix_to_idx_a:
                prefix_to_idx_a[p_bytes] = idx
        pos_a: list[int] = []
        pos_b: list[int] = []
        seen_b: set[bytes] = set()
        for idx, p_bytes in enumerate(pb):
            if p_bytes is not None and len(p_bytes) > 0 and p_bytes not in seen_b and p_bytes in prefix_to_idx_a:
                seen_b.add(p_bytes)
                pos_a.append(prefix_to_idx_a[p_bytes])
                pos_b.append(idx)
        aligned.append((pos_a, pos_b))
    return aligned


def align_byte_boundary_rows_v80(
    texts: Sequence[str],
    tok_a: Any,
    tok_b: Any,
    *,
    raw_bytes_a: Sequence[bytes | None] | None = None,
    raw_bytes_b: Sequence[bytes | None] | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Find exact causally aligned token index pairs verifying EQUAL original UTF-8 byte prefixes."""
    va = int(getattr(tok_a, "vocab_size", 0) or len(raw_bytes_a or ()))
    vb = int(getattr(tok_b, "vocab_size", 0) or len(raw_bytes_b or ()))
    bytes_map_a = raw_bytes_a if raw_bytes_a is not None else (extract_token_raw_bytes_v80(tok_a, va) if va > 0 else ())
    bytes_map_b = raw_bytes_b if raw_bytes_b is not None else (extract_token_raw_bytes_v80(tok_b, vb) if vb > 0 else ())

    prefs_a_all = [
        compute_packed_prefix_bytes_v80([int(t) for t in tok_a.encode(text, add_special_tokens=False)], bytes_map_a)
        for text in texts
    ]
    prefs_b_all = [
        compute_packed_prefix_bytes_v80([int(t) for t in tok_b.encode(text, add_special_tokens=False)], bytes_map_b)
        for text in texts
    ]
    return align_packed_histories_v80(prefs_a_all, prefs_b_all)
