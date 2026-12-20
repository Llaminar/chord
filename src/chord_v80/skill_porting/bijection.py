# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact 1-to-1 UTF-8 byte-identical shared BPE token bijection for cross-vocabulary porting."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from typing import Any

import torch

from chord_v80.skill_porting.config import _PYTHON_PRIORITY_STRINGS, load_v73_transport_deps


def _extract_unique_decoded_utf8_map(
    tokenizer: Any,
    vocab_size: int,
) -> dict[bytes, int]:
    """Build a unique map ``utf8_bytes -> token_id`` for non-special single tokens in
    ``[0, min(len(tokenizer), vocab_size))`` without replacement chars (``\\ufffd``)."""
    usp73, _ = load_v73_transport_deps()
    usp73._check_int(vocab_size, "vocab_size", min_val=3)
    special_ids: set[int] = set()
    raw_special = getattr(tokenizer, "all_special_ids", None)
    if raw_special is not None:
        special_ids = {int(x) for x in raw_special}

    try:
        tok_len = len(tokenizer)
    except TypeError:
        tok_len = vocab_size
    limit = min(int(tok_len), int(vocab_size))

    by_bytes: dict[bytes, list[int]] = {}
    for tid in range(limit):
        if tid in special_ids:
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except Exception:
            continue
        if not isinstance(s, str) or len(s) == 0 or "\ufffd" in s:
            continue
        by_bytes.setdefault(s.encode("utf-8"), []).append(tid)

    return {b: tids[0] for b, tids in by_bytes.items() if len(tids) == 1}


def build_shared_vocab_bijection_v73(
    tok_source: Any,
    tok_target: Any,
    *,
    source_vocab_size: int,
    target_vocab_size: int,
    k_events: int = 1024,
    code_corpus_texts: Sequence[str] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute an exact 1-to-1 UTF-8 byte-identical shared BPE token bijection between ANY two
    tokenizers (``source_ids``, ``target_ids``), selecting the top-``k_events`` Python code tokens
    (strictly ``1 <= k_events <= min(n_shared_total, V_A - 2, V_B - 2)``) for exact ``UR12``
    ``partitionKLChain`` cross-vocabulary alignment."""
    usp73, _ = load_v73_transport_deps()
    usp73._check_int(source_vocab_size, "source_vocab_size", min_val=3)
    usp73._check_int(target_vocab_size, "target_vocab_size", min_val=3)
    usp73._check_int(k_events, "k_events", min_val=1)
    max_v_k = min(source_vocab_size - 2, target_vocab_size - 2)
    if k_events > max_v_k:
        raise ValueError(
            f"k_events ({k_events}) must satisfy 1 <= k_events <= min(V_A - 2, V_B - 2) = {max_v_k}"
        )

    raw_a = _extract_unique_decoded_utf8_map(tok_source, source_vocab_size)
    raw_b = _extract_unique_decoded_utf8_map(tok_target, target_vocab_size)
    cand_bytes = sorted(set(raw_a.keys()) & set(raw_b.keys()))
    # Verify exact single-token encode round-trip on BOTH tokenizers for every intersected candidate!
    map_a: dict[bytes, int] = {}
    map_b: dict[bytes, int] = {}
    shared_bytes: list[bytes] = []
    for b in cand_bytes:
        s = b.decode("utf-8")
        sid, tid = raw_a[b], raw_b[b]
        try:
            rt_a = tok_source.encode(s, add_special_tokens=False)
            rt_b = tok_target.encode(s, add_special_tokens=False)
        except Exception:
            continue
        if len(rt_a) == 1 and int(rt_a[0]) == sid and len(rt_b) == 1 and int(rt_b[0]) == tid:
            map_a[b] = sid
            map_b[b] = tid
            shared_bytes.append(b)
    n_shared = len(shared_bytes)
    if n_shared < k_events:
        raise ValueError(
            f"Only {n_shared} exact 1-to-1 shared UTF-8 tokens found, fewer than requested k_events={k_events}"
        )

    # Count empirical Python code frequencies on target tokenizer (if corpus provided)
    tgt_id_counts: Counter[int] = Counter()
    if code_corpus_texts is not None:
        for text in code_corpus_texts:
            if not text:
                continue
            for tid in tok_target.encode(text, add_special_tokens=False):
                tgt_id_counts[int(tid)] += 1

    priority_set = {
        s.encode("utf-8"): (len(_PYTHON_PRIORITY_STRINGS) - idx)
        for idx, s in enumerate(_PYTHON_PRIORITY_STRINGS)
    }

    def _code_priority_score(b: bytes) -> tuple[int, int, int, int, bytes]:
        tb = map_b[b]
        freq = tgt_id_counts.get(tb, 0)
        prio = priority_set.get(b, 0)
        s = b.decode("utf-8")
        is_ascii_code = 1 if all((32 <= ord(ch) <= 126) or ch in ("\n", "\t") for ch in s) else 0
        has_py_char = 1 if any(ch in "_()[]{}:.,=+-*/<>!%\"' \n\t" or ch.isalnum() for ch in s) else 0
        return (freq, prio, is_ascii_code, has_py_char, b)

    ranked = sorted(shared_bytes, key=_code_priority_score, reverse=True)
    selected = ranked[:k_events]

    src_list = [map_a[b] for b in selected]
    tgt_list = [map_b[b] for b in selected]

    # Strict 1-to-1 bijection & bounds verification
    if len(set(src_list)) != k_events or len(set(tgt_list)) != k_events:
        raise RuntimeError("Shared vocabulary bijection failed 1-to-1 distinctness invariant")
    if any(i < 0 or i >= source_vocab_size for i in src_list) or any(
        i < 0 or i >= target_vocab_size for i in tgt_list
    ):
        raise RuntimeError("Shared token ID out of bounds")

    h = hashlib.sha256()
    for b, sid, tid in zip(selected, src_list, tgt_list, strict=True):
        h.update(int(sid).to_bytes(8, "little"))
        h.update(int(tid).to_bytes(8, "little"))
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)

    dev = torch.device("cpu") if device is None else device
    return {
        "source_event_ids": torch.tensor(src_list, device=dev, dtype=torch.int64),
        "target_event_ids": torch.tensor(tgt_list, device=dev, dtype=torch.int64),
        "source_event_id_list": src_list,
        "target_event_id_list": tgt_list,
        "n_shared_total": n_shared,
        "n_selected": k_events,
        "bijection_sha256": h.hexdigest(),
        "bijection_verified_exact": True,
        "sample_tokens": [b.decode("utf-8") for b in selected[:24]],
        "corpus_covered_tokens": sum(1 for tid in tgt_list if tgt_id_counts.get(tid, 0) > 0),
    }
