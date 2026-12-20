# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Authoritative packed histories, raw-byte accounting, strict alignment & HF provenance."""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.skill_discovery.byte_align import (
    compute_packed_prefix_bytes_v80,
    extract_token_raw_bytes_v80,
)
from chord_v80.skill_discovery.dev_manifest import format_dev_task_prompt_v80
from chord_v80.skill_discovery.hf_hooks import extract_hf_backbone_hidden_v80
from chord_v80.skill_discovery.static_graph_engine import chunked_completion_ce_loss_v80
from chord_v80.skill_discovery.triton_byte_gkd import NUM_BYTE_BUCKETS_V80

_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_TOKENIZER_EQUIV_PROBES_V80: tuple[str, ...] = (
    "def add(x: int, y: int) -> int:\n    return x + y\n",
    "for i in range(10):\n\tif i % 2 == 0: pass\n",
    "price = '€12.50' # naïve café — Δ=1e-6\n",
    "arr = [0, 1, 2, 42, 999999]; d = {'k': (True, False, None)}\n",
    "class Node:\n    def __init__(self, v=None): self.v = v\n",
)


def resolve_immutable_hf_revision_v80(model_id: str, *, explicit_revision: str | None = None) -> str:
    """Resolve an immutable 40-hex HF commit SHA BEFORE loading tokenizer/model (B25)."""
    if explicit_revision is not None:
        rev = str(explicit_revision).strip()
        if not _SHA40_RE.fullmatch(rev):
            raise ValueError(f"Explicit revision for {model_id!r} must be 40-hex commit SHA, got {rev!r}")
        return rev.lower()
    from huggingface_hub import model_info  # type: ignore[import-untyped]

    info = model_info(model_id)
    sha = str(getattr(info, "sha", "") or "").strip()
    if not _SHA40_RE.fullmatch(sha):
        raise RuntimeError(f"Failed to resolve immutable 40-hex HF commit SHA for {model_id!r}, got {sha!r}")
    return sha.lower()


def default_hf_model_loader_v80(
    model_id: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    revision: str,
) -> tuple[nn.Module, Any]:
    """Load pinned HF tokenizer & model with ``dtype=`` (Transformers 5.27.1 clean, B12/B25)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    mod = (
        AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype, trust_remote_code=False)
        .to(device)
        .eval()
    )
    return mod, tok


def verify_source_tokenizers_equivalent_v80(tok_base: Any, tok_coder: Any) -> None:
    """Verify Base & Coder tokenizers share identical vocab, specials, full vocab map & probes (B25)."""
    vb = int(getattr(tok_base, "vocab_size", -1))
    vc = int(getattr(tok_coder, "vocab_size", -1))
    if vb != vc or vb < 1:
        raise ValueError(f"Base/Coder tokenizer vocab_size mismatch: {vb} != {vc}")
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        if getattr(tok_base, attr, None) != getattr(tok_coder, attr, None):
            raise ValueError(f"Base/Coder tokenizer {attr} mismatch")
    sp_b = [int(x) for x in getattr(tok_base, "all_special_ids", []) if x is not None]
    sp_c = [int(x) for x in getattr(tok_coder, "all_special_ids", []) if x is not None]
    if sp_b != sp_c:
        raise ValueError("Base/Coder tokenizer all_special_ids mismatch")
    if hasattr(tok_base, "get_vocab") and hasattr(tok_coder, "get_vocab"):
        if tok_base.get_vocab() != tok_coder.get_vocab():
            raise ValueError("Base/Coder tokenizer full vocabulary mapping mismatch")
    for probe in _TOKENIZER_EQUIV_PROBES_V80:
        enc_b = list(tok_base.encode(probe, add_special_tokens=False))
        enc_c = list(tok_coder.encode(probe, add_special_tokens=False))
        if enc_b != enc_c:
            raise ValueError(f"Base/Coder tokenizers produced differing encodings on probe {probe[:24]!r}")


def summarize_gpu_monitor_samples_v80(
    samples: Sequence[Mapping[str, Any]],
    *,
    low_gpu_util_threshold_pct: float = 20.0,
    explicit_alert: bool = False,
) -> dict[str, Any]:
    """Summarize ``GPUMonitorThreadV80`` telemetry and compute Rule 3 stop-and-fix flag."""
    avail = [s for s in samples if s.get("available")]
    low_streak = 0
    max_low_streak = 0
    alert = bool(explicit_alert)
    for s in avail:
        if bool(s.get("stop_and_fix_triggered", False)):
            alert = True
        if str(s.get("stage", "")) in ("monitor_start", "monitor_stop"):
            continue
        if float(s.get("gpu_util_pct", 100.0)) < float(low_gpu_util_threshold_pct):
            low_streak += 1
            max_low_streak = max(max_low_streak, low_streak)
        else:
            low_streak = 0
    stop_and_fix = alert or (max_low_streak >= 3)
    return {
        "n_samples": len(samples),
        "n_available_samples": len(avail),
        "peak_vram_mib": max((float(s["vram_used_mib"]) for s in avail), default=0.0),
        "mean_gpu_util_pct": (sum(float(s["gpu_util_pct"]) for s in avail) / float(len(avail))) if avail else 0.0,
        "max_consecutive_low_util_samples": int(max_low_streak),
        "stop_and_fix_triggered": bool(stop_and_fix),
    }


def check_monitor_and_vram_budget_v80(
    monitor: Any,
    *,
    stage_name: str,
    max_vram_gib: float,
    low_gpu_util_threshold_pct: float,
    device: torch.device,
) -> dict[str, Any]:
    """Fail closed immediately on Rule 3 stop-and-fix or VRAM ceiling breach."""
    explicit = bool(getattr(monitor, "stop_and_fix_triggered", False))
    telem = summarize_gpu_monitor_samples_v80(
        getattr(monitor, "samples", ()),
        low_gpu_util_threshold_pct=low_gpu_util_threshold_pct,
        explicit_alert=explicit,
    )
    if telem["stop_and_fix_triggered"]:
        raise RuntimeError(
            f"Rule 3 GPU utilization stop-and-fix triggered at {stage_name!r} "
            f"(max_low_streak={telem.get('max_consecutive_low_util_samples', 0)})"
        )
    peak_gib = telem["peak_vram_mib"] / 1024.0
    if device.type == "cuda" and torch.cuda.is_available():
        peak_gib = max(peak_gib, float(torch.cuda.max_memory_allocated(device)) / float(1024**3))
    if peak_gib > float(max_vram_gib):
        raise RuntimeError(
            f"Peak VRAM {peak_gib:.2f} GiB exceeded configured max_vram_gib={max_vram_gib} at {stage_name!r}"
        )
    return telem


def _locate_def_colon_tokenize_v80(code_norm: str, target_fn: str) -> tuple[int, int, bool] | None:
    """Locate exact ``(end_row_1idx, end_col, has_inline_suite)`` of ``def target_fn(...):`` (B04/B16)."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code_norm).readline))
    except (tokenize.TokenError, IndentationError):
        return None
    n_toks = len(toks)
    for i in range(n_toks - 2):
        if toks[i].type == tokenize.NAME and toks[i].string == "def":
            if toks[i + 1].type == tokenize.NAME and toks[i + 1].string == target_fn and toks[i + 2].string == "(":
                depth = 0
                j = i + 2
                seen_close = False
                while j < n_toks:
                    s = toks[j].string
                    if toks[j].type == tokenize.OP:
                        if s in ("(", "[", "{"):
                            depth += 1
                        elif s in (")", "]", "}"):
                            depth -= 1
                            if depth == 0:
                                seen_close = True
                        elif s == ":" and depth == 0 and seen_close:
                            end_row, end_col = toks[j].end
                            # Check if any non-comment code token follows ':' on the SAME line!
                            has_inline = False
                            k = j + 1
                            while k < n_toks and toks[k].start[0] == end_row:
                                if toks[k].type not in (
                                    tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER
                                ):
                                    has_inline = True
                                    break
                                k += 1
                            return end_row, end_col, has_inline
                    j += 1
                break
    return None


def extract_completion_body_for_prompt_v80(prompt_header: str, full_code: str) -> str:
    """Extract post-signature completion body so ``prompt_header + body`` NEVER duplicates ``def`` (B04/B16)."""
    code_norm = str(full_code).replace("\r\n", "\n").replace("\r", "\n")
    hdr_norm = str(prompt_header).replace("\r\n", "\n").replace("\r", "\n")
    if code_norm.startswith(hdr_norm):
        return code_norm[len(hdr_norm) :]

    target_fn: str | None = None
    for ln in reversed(hdr_norm.splitlines()):
        m_fn = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ln)
        if m_fn is not None:
            target_fn = m_fn.group(1)
            break

    lines = code_norm.splitlines(keepends=True)
    if target_fn is not None:
        loc = _locate_def_colon_tokenize_v80(code_norm, target_fn)
        if loc is not None:
            end_row, end_col, has_inline = loc
            if has_inline:
                inline_suite = lines[end_row - 1][end_col:].strip()
                tail = "".join(lines[end_row:])
                return f"    {inline_suite}\n" + tail
            body = "".join(lines[end_row:])
            if body.strip():
                return body
    return code_norm


def task_to_prompt_completion_v80(task: Mapping[str, Any]) -> tuple[str, str]:
    """Split a dev task into its exact prompt header + non-duplicated completion body (B04/B16)."""
    header, _ = format_dev_task_prompt_v80(task)
    body = extract_completion_body_for_prompt_v80(header, str(task["code"]))
    return header, body


def pack_completion_masked_ids_v80(
    prompt_completion_pairs: Sequence[tuple[str, str]],
    tok: Any,
    *,
    max_len: int,
    device: torch.device,
    raw_bytes_map: Sequence[bytes | None] | None = None,
) -> dict[str, Any]:
    """Authoritative host-boundary packer with exact raw-byte accounting & causal prefix bytes (B04/B05/B17)."""
    if not prompt_completion_pairs:
        raise ValueError("prompt_completion_pairs must be non-empty")
    pad_raw = getattr(tok, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tok, "eos_token_id", 0)
    pad_id = 0 if pad_raw is None else int(pad_raw)

    if raw_bytes_map is None:
        v_sz = int(getattr(tok, "vocab_size", 0) or 0)
        bmap: Sequence[bytes | None] = extract_token_raw_bytes_v80(tok, v_sz) if v_sz > 0 else ()
    else:
        bmap = raw_bytes_map

    id_rows: list[list[int]] = []
    attn_rows: list[list[int]] = []
    comp_rows: list[list[float]] = []
    prefix_bytes_rows: list[list[bytes | None]] = []
    scored_tokens = 0
    scored_bytes = 0

    for prompt, completion in prompt_completion_pairs:
        p_ids = [int(t) for t in tok.encode(prompt, add_special_tokens=False)]
        c_ids = [int(t) for t in tok.encode(completion, add_special_tokens=False)]
        if not c_ids:
            c_ids = [pad_id]
        max_c = max(1, min(len(c_ids), max_len - 1))
        c_kept = c_ids[:max_c]
        max_p = max(1, max_len - len(c_kept))
        p_kept = p_ids[-max_p:] if p_ids else [pad_id]
        full = (p_kept + c_kept)[:max_len]
        p_len = min(len(p_kept), len(full))
        n_valid = len(full)
        pad_n = max_len - n_valid

        padded_ids = full + [pad_id] * pad_n
        id_rows.append(padded_ids)
        attn_rows.append([1] * n_valid + [0] * pad_n)
        c_mask = [0.0] * p_len + [1.0] * (n_valid - p_len) + [0.0] * pad_n
        comp_rows.append(c_mask)
        prefix_bytes_rows.append(compute_packed_prefix_bytes_v80(padded_ids, bmap, n_valid=n_valid))

        # Exact raw byte count over strictly SCORED completion target tokens (pos >= 1, c_mask[pos] > 0)
        for pos in range(1, n_valid):
            if c_mask[pos] > 0.0:
                scored_tokens += 1
                tid = full[pos]
                piece = bmap[tid] if 0 <= tid < len(bmap) else None
                if piece is not None:
                    scored_bytes += len(piece)
                elif hasattr(tok, "decode"):
                    dec = str(tok.decode([tid]))
                    scored_bytes += max(1, len(dec.encode("utf-8"))) if (dec and "\ufffd" not in dec) else 1
                else:
                    scored_bytes += 1

    return {
        "input_ids": torch.tensor(id_rows, dtype=torch.int64, device=device),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.int64, device=device),
        "completion_mask": torch.tensor(comp_rows, dtype=torch.float32, device=device),
        "prefix_bytes": prefix_bytes_rows,
        "scored_tokens": int(scored_tokens),
        "scored_bytes": int(scored_bytes),
    }


def slice_completion_batches_tensor_v80(
    packed: Mapping[str, Any],
    *,
    batch_size: int,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Pure on-device FakeCUDA-safe static batch slicing (zero Python-list CPU lift_fresh, B22)."""
    ids_all, comp_all, attn_all = packed["input_ids"], packed["completion_mask"], packed["attention_mask"]
    n_rows = int(ids_all.shape[0])
    bsz = max(1, min(int(batch_size), n_rows))
    dev = ids_all.device
    batches: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    for start in range(0, n_rows, bsz):
        end = start + bsz
        if end > n_rows:
            idx_t = torch.arange(start, end, dtype=torch.int64, device=dev) % n_rows
            b_ids = ids_all.index_select(0, idx_t)
            b_cm = comp_all.index_select(0, idx_t)
            b_at = attn_all.index_select(0, idx_t)
        else:
            b_ids, b_cm, b_at = ids_all[start:end], comp_all[start:end], attn_all[start:end]
        batches.append(
            (b_ids[:, :-1].contiguous(), b_ids[:, 1:].contiguous(), b_cm[:, 1:].contiguous(), b_at[:, :-1].contiguous())
        )
    return batches


def make_completion_training_batches_v80(
    prompt_completion_pairs: Sequence[tuple[str, str]],
    tok: Any,
    *,
    batch_size: int,
    max_len: int,
    device: torch.device,
    raw_bytes_map: Sequence[bytes | None] | None = None,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Build fixed-shape static training batches with completion masks AND attention masks (B17)."""
    packed = pack_completion_masked_ids_v80(
        prompt_completion_pairs, tok, max_len=max_len, device=device, raw_bytes_map=raw_bytes_map
    )
    return slice_completion_batches_tensor_v80(packed, batch_size=batch_size)


@torch.no_grad()
def eval_completion_nll_per_byte_v80(
    model: nn.Module,
    packed: Mapping[str, Any],
    lm_w: Tensor,
    lm_b: Tensor | None,
    *,
    chunk_size: int,
) -> dict[str, Any]:
    """Evaluate exact completion-only NLL per token AND per raw UTF-8 byte with explicit attention_mask."""
    ids = packed["input_ids"]
    attn = packed["attention_mask"]
    cmask = packed["completion_mask"]
    h_seq = extract_hf_backbone_hidden_v80(model, ids, attention_mask=attn)
    d_m = int(h_seq.shape[-1])
    nll_tok_t = chunked_completion_ce_loss_v80(
        h_seq[:, :-1, :].reshape(-1, d_m),
        ids[:, 1:].reshape(-1),
        cmask[:, 1:].reshape(-1),
        lm_w,
        lm_bias=lm_b,
        vocab_chunk_size=chunk_size,
    )
    nll_tok = float(nll_tok_t.item())
    sc_tok = max(1, int(packed["scored_tokens"]))
    sc_byt = max(1, int(packed["scored_bytes"]))
    return {
        "hidden_seq": h_seq,
        "nll_per_token_tensor": nll_tok_t,
        "nll_per_token": nll_tok,
        "nll_per_byte": nll_tok * (float(sc_tok) / float(sc_byt)),
        "scored_tokens": int(packed["scored_tokens"]),
        "scored_bytes": int(packed["scored_bytes"]),
    }


def build_flat_alignment_indices_v80(
    pairs: Sequence[tuple[list[int], list[int]]],
    *,
    b_src: int,
    t_src: int,
    b_rec: int,
    t_rec: int,
    device: torch.device,
    min_aligned_rows: int = 2,
) -> tuple[Tensor, Tensor]:
    """Precompute flat on-device aligned indices ONCE at host boundary (zero repeated CPU allocs, B05/B22)."""
    flat_s: list[int] = []
    flat_r: list[int] = []
    for b_idx, (pa, pb) in enumerate(pairs):
        if b_idx >= int(b_src) or b_idx >= int(b_rec):
            break
        for i_s, j_r in zip(pa, pb, strict=True):
            if 0 <= i_s < int(t_src) and 0 <= j_r < int(t_rec):
                flat_s.append(b_idx * int(t_src) + int(i_s))
                flat_r.append(b_idx * int(t_rec) + int(j_r))
    if not flat_s:
        raise RuntimeError("Cross-tokenizer byte alignment yielded 0 verified aligned positions (B05)")
    if len(flat_s) < int(min_aligned_rows):
        raise RuntimeError(
            f"Insufficient byte-aligned rows ({len(flat_s)} < min_aligned_rows={min_aligned_rows})"
        )
    return (
        torch.tensor(flat_s, dtype=torch.int64, device=device),
        torch.tensor(flat_r, dtype=torch.int64, device=device),
    )


@torch.no_grad()
def gather_verified_byte_aligned_rows_tensor_v80(
    h_src: Tensor,
    h_rec: Tensor,
    flat_src_idx: Tensor,
    flat_rec_idx: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pure on-device FakeCUDA-safe aligned row gather using prebuilt flat indices (B22)."""
    s_flat = h_src.reshape(-1, int(h_src.shape[-1]))
    r_flat = h_rec.reshape(-1, int(h_rec.shape[-1]))
    return s_flat.index_select(0, flat_src_idx), r_flat.index_select(0, flat_rec_idx)


def gather_verified_byte_aligned_rows_v80(
    h_src: Tensor,
    h_rec: Tensor,
    pairs: Sequence[tuple[list[int], list[int]]],
    *,
    min_aligned_rows: int = 2,
) -> tuple[Tensor, Tensor]:
    """Gather strictly byte-verified aligned rows (ZERO positional fallback, fails closed if empty, B05)."""
    idx_s, idx_r = build_flat_alignment_indices_v80(
        pairs,
        b_src=int(h_src.shape[0]),
        t_src=int(h_src.shape[1]),
        b_rec=int(h_rec.shape[0]),
        t_rec=int(h_rec.shape[1]),
        device=h_src.device,
        min_aligned_rows=min_aligned_rows,
    )
    return gather_verified_byte_aligned_rows_tensor_v80(h_src, h_rec, idx_s, idx_r)


@torch.no_grad()
def compute_measured_layer_sim_v80(
    d_local_cal: Mapping[tuple[int, str], Tensor],
    cap_rec_code: Mapping[tuple[int, str], Mapping[str, Tensor]],
    rec_layer_idxs: Sequence[int],
    n_src_layers: int,
    q_mat: Tensor,
    flat_src_idx: Tensor,
    flat_rec_idx: Tensor,
    device: torch.device,
) -> Tensor:
    """Pure on-device measured aligned cosine similarity between recipient FFN & source displacements (B11/B22)."""
    sim = torch.zeros((len(rec_layer_idxs), n_src_layers), dtype=torch.float64, device=device)
    for ri, r_idx in enumerate(rec_layer_idxs):
        y_rec = cap_rec_code[(r_idx, "ffn")]["y"]
        for s_i in range(n_src_layers):
            d_al, y_al = gather_verified_byte_aligned_rows_tensor_v80(
                d_local_cal[(s_i, "ffn")], y_rec, flat_src_idx, flat_rec_idx
            )
            proj = d_al.to(torch.float64) @ q_mat
            y64 = y_al.to(torch.float64)
            num = (proj * y64).sum()
            den = torch.sqrt((proj * proj).sum().clamp_min(1e-24) * (y64 * y64).sum().clamp_min(1e-24))
            sim[ri, s_i] = num / den
    return sim


@torch.no_grad()
def scatter_aligned_gkd_targets_tensor_v80(
    p_don_seq: Tensor,
    rec_completion_mask: Tensor,
    rec_attention_mask: Tensor,
    flat_src_idx: Tensor,
    flat_rec_idx: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pure on-device aligned GKD target & shifted completion-mask builder (B17/B22).

    Position ``j`` predicts next token ``j + 1``, so ``gkd_mask[b, j] == 1`` iff ``j`` is a
    verified byte-aligned prefix AND next token ``j + 1`` is a valid non-pad completion token!
    """
    n_rows, t_len = int(rec_completion_mask.shape[0]), int(rec_completion_mask.shape[1])
    dev = p_don_seq.device
    p_flat_out = torch.full(
        (n_rows * t_len, NUM_BYTE_BUCKETS_V80),
        1.0 / float(NUM_BYTE_BUCKETS_V80),
        dtype=torch.float64,
        device=dev,
    )
    aligned_flat = torch.zeros((n_rows * t_len,), dtype=torch.float32, device=dev)
    p_don_src = p_don_seq.reshape(-1, NUM_BYTE_BUCKETS_V80).to(torch.float64).index_select(0, flat_src_idx)
    p_flat_out.index_copy_(0, flat_rec_idx, p_don_src)
    aligned_flat.index_fill_(0, flat_rec_idx, 1.0)

    p_al = p_flat_out.view(n_rows, t_len, NUM_BYTE_BUCKETS_V80)
    aligned_2d = aligned_flat.view(n_rows, t_len)
    # Shift target completion & attention masks left by 1: position j predicts token j + 1!
    valid_next = (rec_completion_mask[:, 1:] > 0.0) & (rec_attention_mask[:, 1:] > 0)
    gkd_mask = (aligned_2d[:, :-1] > 0.0) & valid_next
    return p_al[:, :-1, :].contiguous(), gkd_mask.to(dtype=torch.float32).contiguous()


def build_aligned_gkd_batches_v80(
    cal_rec_pk: Mapping[str, Any],
    p_don_seq: Tensor,
    cal_pairs: Sequence[tuple[list[int], list[int]]],
    *,
    batch_size: int,
    flat_indices: tuple[Tensor, Tensor] | None = None,
) -> tuple[list[tuple[Tensor, Tensor, Tensor, Tensor]], list[Tensor]]:
    """Construct verified completion-masked byte-GKD batches using exact shifted next-token mask (B17)."""
    ids = cal_rec_pk["input_ids"]
    attn = cal_rec_pk["attention_mask"]
    cmask = cal_rec_pk["completion_mask"]
    n_rows, t_len = int(ids.shape[0]), int(ids.shape[1])
    if flat_indices is None:
        idx_s, idx_r = build_flat_alignment_indices_v80(
            cal_pairs,
            b_src=int(p_don_seq.shape[0]),
            t_src=int(p_don_seq.shape[1]),
            b_rec=n_rows,
            t_rec=t_len,
            device=ids.device,
            min_aligned_rows=1,
        )
    else:
        idx_s, idx_r = flat_indices
    p_shift, m_shift = scatter_aligned_gkd_targets_tensor_v80(p_don_seq, cmask, attn, idx_s, idx_r)

    bsz = max(1, min(int(batch_size), n_rows))
    dev = ids.device
    c_batches: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    p_batches: list[Tensor] = []
    for start in range(0, n_rows, bsz):
        end = start + bsz
        if end > n_rows:
            idx_t = torch.arange(start, end, dtype=torch.int64, device=dev) % n_rows
            b_ids = ids.index_select(0, idx_t)
            b_at = attn.index_select(0, idx_t)
            b_m = m_shift.index_select(0, idx_t).contiguous()
            b_p = p_shift.index_select(0, idx_t).reshape(-1, NUM_BYTE_BUCKETS_V80).contiguous()
        else:
            b_ids, b_at = ids[start:end], attn[start:end]
            b_m = m_shift[start:end].contiguous()
            b_p = p_shift[start:end].reshape(-1, NUM_BYTE_BUCKETS_V80).contiguous()
        c_batches.append((b_ids[:, :-1].contiguous(), b_ids[:, 1:].contiguous(), b_m, b_at[:, :-1].contiguous()))
        p_batches.append(b_p)
    return c_batches, p_batches
