# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict tokenization, context-preserving batch packing, unpadded doc blocks, and feature alignment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.calibration.catalogue import CalibrationRecordV80
from chord_v80.calibration.constants import (
    CANONICAL_BEHAVIOR_STATES_V80,
    _canonicalize_device_v80,
    _check_int,
    _is_fake_tensor_v80,
    _symmetrize_safe_v80,
)
from chord_v80.calibration.types import CalibrationTokenBatchV80, StageFeatureProviderV80


def _tokenize_text_strict_v80(tokenizer: Any, text: str, *, vocab_size: int, max_len: int) -> list[int]:
    """Encode text via tokenizer and strictly validate every returned token ID (`B15`).
    NEVER appends synthetic EOS tokens to single-token records (fail-closed on 0 tokens)."""
    encode_fn = getattr(tokenizer, "encode", None)
    if not callable(encode_fn):
        raise ValueError(f"tokenizer must provide callable encode(), got {type(tokenizer).__name__}")
    try:
        raw = encode_fn(text, add_special_tokens=False)
    except TypeError:
        raw = encode_fn(text)
    if not isinstance(raw, (list, tuple)):
        raw = list(raw)
    ids = [_check_int(t, "tokenizer.encode token", min_val=0, max_val=vocab_size - 1) for t in raw[:max_len]]
    if len(ids) < 1:
        raise ValueError(f"Tokenizer produced 0 valid tokens for non-empty text {text[:64]!r}")
    return ids


def _pack_records_to_batch_v80(
    records: Sequence[CalibrationRecordV80],
    token_seqs: Mapping[str, Sequence[int]],
    *,
    max_seq_len: int,
    device: torch.device,
    pad_token_id: int = 0,
    behavior_to_idx: Mapping[str, int] | None = None,
) -> CalibrationTokenBatchV80:
    """Pack a sequence of records into one context-preserving `CalibrationTokenBatchV80` (`§4.3.1`).
    Each record occupies its own row (or padded rectangle) with unique positive `doc_id` so
    `score_mask` NEVER crosses document boundaries or padding positions!"""
    if not records:
        raise ValueError("_pack_records_to_batch_v80 requires at least 1 record")
    dev = _canonicalize_device_v80(device)
    b_map = behavior_to_idx or {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}
    seqs = [list(token_seqs[r.record_id])[:max_seq_len] for r in records]
    t_len = max(2, max(len(s) for s in seqs))

    in_rows: list[list[int]] = []
    doc_rows: list[list[int]] = []
    att_rows: list[list[bool]] = []
    cell_rows: list[list[int]] = []
    beh_rows: list[list[int]] = []
    for row_i, (rec, s) in enumerate(zip(records, seqs, strict=True)):
        n_tok = len(s)
        pad_n = t_len - n_tok
        in_rows.append(s + [pad_token_id] * pad_n)
        doc_rows.append([row_i + 1] * n_tok + [0] * pad_n)
        att_rows.append([True] * n_tok + [False] * pad_n)
        cell_rows.append([int(rec.cell_id)] * t_len)
        # Map record's behavior_labels deterministically across tokens in the row
        if rec.behavior_labels:
            b_ids = [b_map.get(lbl, 0) for lbl in rec.behavior_labels]
            row_b = [b_ids[(pos * len(b_ids)) // max(1, n_tok)] for pos in range(n_tok)] + [0] * pad_n
        else:
            row_b = [b_map.get("prompt", 0)] + [b_map.get("answer", 3)] * (n_tok - 1) + [0] * pad_n
        beh_rows.append(row_b)

    input_ids = torch.tensor(in_rows, device=dev, dtype=torch.int64)
    doc_ids = torch.tensor(doc_rows, device=dev, dtype=torch.int64)
    attention_mask = torch.tensor(att_rows, device=dev, dtype=torch.bool)
    score_mask = attention_mask[:, :-1] & attention_mask[:, 1:] & (doc_ids[:, :-1] == doc_ids[:, 1:])
    cell_ids = torch.tensor(cell_rows, device=dev, dtype=torch.int64)
    behavior_ids = torch.tensor(beh_rows, device=dev, dtype=torch.int64)
    any_padding = any(len(s) < t_len for s in seqs)
    return CalibrationTokenBatchV80(
        input_ids=input_ids,
        doc_ids=doc_ids,
        attention_mask=attention_mask,
        score_mask=score_mask,
        cell_ids=cell_ids,
        behavior_ids=behavior_ids,
        record_ids=tuple(r.record_id for r in records),
        has_padding=any_padding,
        valid_token_count=int(sum(len(s) for s in seqs)),
    )


def _pack_unpadded_doc_blocks_v80(
    records: Sequence[CalibrationRecordV80],
    token_seqs: Mapping[str, Sequence[int]],
    *,
    max_seq_len: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Pack variable-length records into rectangular `[B, T]` `(input_ids, doc_ids)` with
    STRICTLY ZERO padding tokens AND ZERO dropped tokens (`B15`: uses exact divisor `<= max_seq_len`
    when available, else exact lossless `[1, N]` doc-delimited stream with `doc_ids >= 1`!)."""
    if not records:
        raise ValueError("_pack_unpadded_doc_blocks_v80 requires at least 1 record")
    dev = _canonicalize_device_v80(device)
    tok_stream: list[int] = []
    doc_stream: list[int] = []
    for doc_idx, rec in enumerate(records, start=1):
        s = list(token_seqs[rec.record_id])[:max_seq_len]
        tok_stream.extend(s)
        doc_stream.extend([doc_idx] * len(s))
    n_tot = len(tok_stream)
    if n_tot < 2:
        raise ValueError(f"Unpadded stream requires >= 2 real tokens (refusing synthetic EOS padding), got {n_tot}")

    if n_tot <= max_seq_len:
        bsz, seqlen = 1, n_tot
    else:
        # Prefer an exact divisor `2 <= T <= max_seq_len` (0 padding AND 0 dropped tokens!)
        chosen_t = 0
        for cand_t in range(min(max_seq_len, n_tot), 1, -1):
            if n_tot % cand_t == 0:
                chosen_t = cand_t
                break
        if chosen_t >= 2:
            seqlen = chosen_t
            bsz = n_tot // chosen_t
        else:
            # Prime / indivisible total length: preserve ALL valid tokens losslessly in `[1, N]`!
            bsz, seqlen = 1, n_tot

    in_rows = [tok_stream[i * seqlen : (i + 1) * seqlen] for i in range(bsz)]
    doc_rows = [doc_stream[i * seqlen : (i + 1) * seqlen] for i in range(bsz)]
    return (
        torch.tensor(in_rows, device=dev, dtype=torch.int64),
        torch.tensor(doc_rows, device=dev, dtype=torch.int64),
    )


def _extract_feature_rows_v80(
    raw_feat: Tensor,
    batch: CalibrationTokenBatchV80,
    hidden_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Normalize `[B, T, d]`, flattened `[B*T, d]`, or compact `[N_valid, d]` stage features to
    `(rows [B*T, d], valid_mask [B*T])` on `device` (`B15`: ZERO padded positions selectable!)."""
    dev = _canonicalize_device_v80(device)
    if _canonicalize_device_v80(raw_feat.device) != dev:
        raise ValueError(f"Feature provider returned tensor on {raw_feat.device}, expected {dev}")
    if not raw_feat.is_floating_point():
        raise ValueError(f"Feature provider must return floating tensor, got {raw_feat.dtype}")
    bsz_b, seqlen_b = int(batch.input_ids.shape[0]), int(batch.input_ids.shape[1])
    flat_mask = batch.attention_mask.to(device=dev, dtype=torch.bool).reshape(-1)
    n_total = bsz_b * seqlen_b
    if raw_feat.ndim == 3:
        bsz, seqlen, d = int(raw_feat.shape[0]), int(raw_feat.shape[1]), int(raw_feat.shape[2])
        if (bsz, seqlen) != (bsz_b, seqlen_b) or d != hidden_size:
            raise ValueError(
                f"Expected feature shape ({bsz_b}, {seqlen_b}, {hidden_size}), got {tuple(raw_feat.shape)}"
            )
        return raw_feat.reshape(-1, hidden_size), flat_mask
    if raw_feat.ndim == 2 and int(raw_feat.shape[1]) == hidden_size:
        n_rows = int(raw_feat.shape[0])
        if n_rows == n_total:
            # Always align flattened `[B*T, d]` features with `batch.attention_mask` (never select padding!)
            return raw_feat, flat_mask
        if n_rows < n_total:
            if batch.valid_token_count is not None:
                if n_rows != int(batch.valid_token_count):
                    raise ValueError(
                        f"Compact 2D feature row count ({n_rows}) must match valid token count "
                        f"({int(batch.valid_token_count)}) or padded grid size ({n_total})"
                    )
            elif flat_mask.device.type == "cpu" and not _is_fake_tensor_v80(flat_mask):
                n_valid_actual = int(flat_mask.to(dtype=torch.int64).sum().item())
                if n_rows != n_valid_actual:
                    raise ValueError(
                        f"Compact 2D feature row count ({n_rows}) must match valid token count "
                        f"({n_valid_actual}) or padded grid size ({n_total})"
                    )
            if n_rows == 0:
                return torch.zeros((n_total, hidden_size), device=dev, dtype=raw_feat.dtype), flat_mask
            # Pure-GPU scatter of compact `[N_valid, d]` rows into exact valid positions (0 nonzero / 0 bool-index!)
            pos_in_compact = (flat_mask.to(dtype=torch.int64).cumsum(dim=0) - 1).clamp(0, n_rows - 1)
            expanded = raw_feat.index_select(0, pos_in_compact)
            expanded = torch.where(flat_mask.unsqueeze(-1), expanded, torch.zeros_like(expanded))
            return expanded, flat_mask
        raise ValueError(f"2D feature row count ({n_rows}) exceeds batch position count ({n_total})")
    raise ValueError(f"Unsupported feature shape {tuple(raw_feat.shape)} for hidden_size={hidden_size}")


@torch.no_grad()
def _accumulate_normalized_gram_gpu_v80(
    batches: Sequence[CalibrationTokenBatchV80],
    stage_id: int,
    feature_provider: StageFeatureProviderV80,
    *,
    hidden_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU normalized feature second-moment Gram `Q = (1/N) sum_{valid} x x^T` (`[d, d]`, FP64)."""
    dev = _canonicalize_device_v80(device)
    gram = torch.zeros((hidden_size, hidden_size), device=dev, dtype=torch.float64)
    count = torch.zeros((), device=dev, dtype=torch.float64)
    ok = torch.ones((), device=dev, dtype=torch.bool)
    for b in batches:
        rows, vmask = _extract_feature_rows_v80(feature_provider(stage_id, b), b, hidden_size, dev)
        r64 = rows.to(dtype=torch.float64)
        ok = ok & ((~vmask.unsqueeze(-1)) | torch.isfinite(r64)).all()
        r_masked = torch.where(vmask.unsqueeze(-1) & torch.isfinite(r64), r64, torch.zeros_like(r64))
        gram = gram + (r_masked.transpose(0, 1) @ r_masked)
        count = count + vmask.to(dtype=torch.float64).sum()
    has_cnt = count > 0.0
    gram_norm = torch.where(has_cnt, gram / count.clamp_min(1.0), torch.zeros_like(gram))
    gram_norm = _symmetrize_safe_v80(gram_norm)
    ok = ok & has_cnt & torch.isfinite(gram_norm).all()
    return gram_norm, count, ok
