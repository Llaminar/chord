# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pillar 5: Long-context scoring, analytical Dense KV state accounting, & efficiency profiling."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.competency_eval.backend import (
    assert_generation_identity_v80,
    decode_generated_until_eos_v80,
    left_pad_token_batches_v80,
    resolve_eos_token_ids_v80,
)
from chord_v80.competency_eval.long_context_tasks import (
    DEFAULT_CONTEXT_LENGTHS_V80,
    NIAH_DEPTH_GRID_V80,
    LongContextItemV80,
    MultiDocQaSourceV80,
    build_distractor_pool_v80,
    build_freq_aggregation_items_v80,
    build_multidoc_qa_items_v80,
    build_niah_multikey_items_v80,
    build_variable_tracking_items_v80,
    default_multidoc_qa_sources_v80,
)
from chord_v80.competency_eval.stats_and_gates import compute_qa_em_f1_v80

__all__ = [
    "DEFAULT_CONTEXT_LENGTHS_V80",
    "NIAH_DEPTH_GRID_V80",
    "LongContextItemV80",
    "MultiDocQaSourceV80",
    "build_distractor_pool_v80",
    "build_freq_aggregation_items_v80",
    "build_long_context_suite_for_length_v80",
    "build_multidoc_qa_items_v80",
    "build_niah_multikey_items_v80",
    "build_variable_tracking_items_v80",
    "clear_prebuilt_long_context_cache_v80",
    "default_multidoc_qa_sources_v80",
    "estimate_dense_kv_state_vram_gib_v80",
    "evaluate_long_context_length_v80",
    "prebuild_long_context_suite_v80",
    "profile_context_efficiency_v80",
    "score_long_context_prediction_v80",
]

_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)")
_TAG_RE = re.compile(r"\bTAG_[A-Z]+\b")
_REQUIRED_EFF_FLOAT_KEYS: tuple[str, ...] = (
    "prefill_ms",
    "decode_ms",
    "decode_tok_per_s",
    "peak_vram_gib",
    "state_vram_gib",
)


def score_long_context_prediction_v80(item: LongContextItemV80, prediction: str) -> dict[str, Any]:
    """Score a long-context prediction (rejecting signed/decoy contradictions on RULER, `P2.4`)."""
    pred_clean = str(prediction).strip()
    if item.task == "multidoc_qa":
        first_line = pred_clean.splitlines()[0].strip() if pred_clean else ""
        qa = compute_qa_em_f1_v80(first_line, item.gold_answers)
        return {"exact_match": bool(qa["exact_match"]), "f1": float(qa["f1"])}

    exp = str(item.expected_answer).strip()
    if item.task in ("niah_multikey", "variable_tracking"):
        pred_norm = pred_clean.replace("−", "-").replace("–", "-").replace("—", "-")
        nums = _NUMERIC_TOKEN_RE.findall(pred_norm)
        decoy_set = {str(d).strip() for d in item.decoy_answers}
        has_decoy = any(n.lstrip("+") in decoy_set for n in nums)
        em = bool(nums) and (nums[0] == exp) and (set(nums) == {exp}) and (not has_decoy)
        return {"exact_match": em, "f1": 1.0 if em else 0.0}

    tags_found = _TAG_RE.findall(pred_clean.upper())
    decoy_tags = {str(d).strip().upper() for d in item.decoy_answers}
    has_decoy_tag = any(t in decoy_tags for t in tags_found)
    em = (
        bool(tags_found)
        and (tags_found[0] == exp.upper())
        and (set(tags_found) == {exp.upper()})
        and (not has_decoy_tag)
    )
    return {"exact_match": em, "f1": 1.0 if em else 0.0}


def estimate_dense_kv_state_vram_gib_v80(
    model: Any,
    *,
    batch_size: int,
    total_seq_len: int,
) -> float:
    """Estimate exact analytical Dense KV cache state VRAM (GiB) from HF/GQA model metadata (`P1.4`)."""
    cfg = getattr(model, "config", None)
    n_layers = getattr(cfg, "num_hidden_layers", None)
    n_kv = getattr(cfg, "num_key_value_heads", None)
    n_heads = getattr(cfg, "num_attention_heads", None)
    d_model = getattr(cfg, "hidden_size", None)
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None and n_heads and d_model:
        head_dim = int(d_model) // int(n_heads)

    # Fallback: inspect `model.model.layers[i].self_attn` for zero-transformers GQA fixtures
    if not (n_layers and n_kv and head_dim):
        backbone = getattr(model, "model", None)
        layers = getattr(backbone, "layers", None)
        if layers is not None and len(layers) > 0:
            attn0 = getattr(layers[0], "self_attn", None)
            if attn0 is not None and hasattr(attn0, "num_key_value_heads") and hasattr(attn0, "head_dim"):
                n_layers = len(layers)
                n_kv = int(attn0.num_key_value_heads)
                head_dim = int(attn0.head_dim)
    if not (n_layers and n_kv and head_dim):
        return 0.0
    first_param = next(model.parameters(), None) if hasattr(model, "parameters") else None
    el_bytes = int(first_param.element_size()) if first_param is not None else 2
    total_bytes = int(n_layers) * 2 * int(batch_size) * int(n_kv) * int(total_seq_len) * int(head_dim) * el_bytes
    return float(total_bytes) / float(1024**3)


def _require_finite_eff_field_v80(out: dict[str, Any], key: str) -> float:
    if key not in out:
        raise KeyError(f"generate_fn output missing mandatory timing/VRAM field {key!r} (`P1.4`)")
    raw = out[key]
    if type(raw) is bool or not isinstance(raw, (int, float)):
        raise ValueError(f"generate_fn field {key!r} must be numeric, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"generate_fn field {key!r} must be finite >= 0, got {val!r}")
    return val


@torch.no_grad()
def profile_context_efficiency_v80(
    model: Any,
    *,
    context_len: int,
    decode_tokens: int,
    generate_fn: Callable[..., dict[str, Any]],
    device: str | torch.device,
    pad_token_id: int = 0,
    eos_token_id: int | None = None,
    vocab_chunk_size: int = 4096,
    warmup_runs: int = 1,
    timed_runs: int = 1,
    sample_token_id: int = 65,
    sample_prompt_ids: Sequence[int] | Tensor | None = None,
    expect_transpiled: bool | None = None,
) -> dict[str, Any]:
    """Measure warmup + CUDA-event-timed prefill ms, decode tok/s, peak & state VRAM (`P1.4`)."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    c_len = int(context_len)
    if isinstance(sample_prompt_ids, Tensor) and sample_prompt_ids.numel() > 0:
        flat_base = sample_prompt_ids.reshape(-1).to(device=dev, dtype=torch.int64)
        idx_t = torch.arange(c_len, dtype=torch.int64, device=dev) % int(flat_base.numel())
        input_ids = flat_base[idx_t].unsqueeze(0)
    elif sample_prompt_ids:
        base = [int(t) for t in sample_prompt_ids]
        tiled = [base[i % len(base)] for i in range(c_len)]
        input_ids = torch.tensor([tiled], dtype=torch.int64).to(device=dev)
    else:
        input_ids = (int(sample_token_id) + (torch.arange(c_len, dtype=torch.int64, device=dev) % 61)).unsqueeze(0)
    attn_mask = torch.ones((1, c_len), dtype=torch.int64, device=dev)

    for _ in range(max(0, int(warmup_runs))):
        w_out = generate_fn(
            model,
            input_ids,
            attn_mask,
            max_new_tokens=max(1, min(4, int(decode_tokens))),
            eos_token_id=eos_token_id,
            pad_token_id=int(pad_token_id),
            vocab_chunk_size=int(vocab_chunk_size),
        )
        assert_generation_identity_v80(w_out, expect_transpiled=expect_transpiled)
        if is_cuda:
            torch.cuda.synchronize(dev)

    prefill_list: list[float] = []
    decode_list: list[float] = []
    tps_list: list[float] = []
    peak_vram_gib = 0.0
    state_vram_gib = 0.0
    is_transpiled = False

    n_runs = max(1, int(timed_runs))
    from torch._subclasses.fake_tensor import FakeTensor

    is_fake = isinstance(input_ids, FakeTensor)
    for _ in range(n_runs):
        if is_cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        out = generate_fn(
            model,
            input_ids,
            attn_mask,
            max_new_tokens=int(decode_tokens),
            eos_token_id=eos_token_id,
            pad_token_id=int(pad_token_id),
            vocab_chunk_size=int(vocab_chunk_size),
        )
        assert_generation_identity_v80(out, expect_transpiled=expect_transpiled)
        vals = {k: _require_finite_eff_field_v80(out, k) for k in _REQUIRED_EFF_FLOAT_KEYS}
        is_transpiled = bool(out["is_transpiled_chord"])
        if not is_fake:
            if vals["prefill_ms"] <= 0.0 or vals["decode_ms"] <= 0.0 or vals["decode_tok_per_s"] <= 0.0:
                raise ValueError(
                    "Efficiency record requires positive prefill_ms, decode_ms, and decode_tok_per_s (`P1.4`)"
                )
            if is_transpiled and vals["state_vram_gib"] <= 0.0:
                raise ValueError("Transpiled Chord efficiency record must report state_vram_gib > 0 (`P1.4`)")
        if is_cuda:
            torch.cuda.synchronize(dev)
            meas_peak = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
            peak_vram_gib = max(peak_vram_gib, meas_peak, vals["peak_vram_gib"])
        else:
            peak_vram_gib = max(peak_vram_gib, vals["peak_vram_gib"])
        prefill_list.append(vals["prefill_ms"])
        decode_list.append(vals["decode_ms"])
        tps_list.append(vals["decode_tok_per_s"])
        state_vram_gib = max(state_vram_gib, vals["state_vram_gib"])

    if (not is_transpiled) and state_vram_gib == 0.0:
        state_vram_gib = estimate_dense_kv_state_vram_gib_v80(
            model, batch_size=1, total_seq_len=c_len + int(decode_tokens)
        )

    return {
        "context_len": c_len,
        "decode_tokens": int(decode_tokens),
        "total_tokens": c_len + int(decode_tokens),
        "prefill_ms": sum(prefill_list) / float(n_runs),
        "decode_ms": sum(decode_list) / float(n_runs),
        "decode_tok_per_s": sum(tps_list) / float(n_runs),
        "peak_vram_gib": peak_vram_gib,
        "state_vram_gib": state_vram_gib,
        "is_transpiled_chord": is_transpiled,
    }


_PREBUILT_LONG_CONTEXT_CACHE_V80: dict[tuple[Any, ...], dict[str, tuple[LongContextItemV80, ...]]] = {}


def _long_context_cache_key_v80(
    tokenizer: Any,
    context_len: int,
    n_per_task: int,
    multidoc_sources: Sequence[MultiDocQaSourceV80] | None,
    seed: int,
) -> tuple[Any, ...]:
    src_sig = (
        tuple(
            (s.qa_id, s.question, s.gold_answers, s.supporting_docs, s.distractor_docs)
            for s in multidoc_sources
        )
        if multidoc_sources is not None
        else None
    )
    return (id(tokenizer), int(context_len), max(1, int(n_per_task)), int(seed), src_sig)


def clear_prebuilt_long_context_cache_v80() -> None:
    """Release any pre-assembled long-context prompt suites cached prior to GPU monitoring."""
    _PREBUILT_LONG_CONTEXT_CACHE_V80.clear()


def build_long_context_suite_for_length_v80(
    tokenizer: Any,
    *,
    context_len: int,
    n_per_task: int = 5,
    multidoc_sources: Sequence[MultiDocQaSourceV80] | None = None,
    seed: int = 20260901,
) -> dict[str, list[LongContextItemV80]]:
    """Build all 4 long-context task suites packed to exact ``context_len`` tokens (reusing pre-built cache)."""
    key = _long_context_cache_key_v80(tokenizer, context_len, n_per_task, multidoc_sources, seed)
    cached = _PREBUILT_LONG_CONTEXT_CACHE_V80.get(key)
    if cached is not None:
        return {t_name: list(items) for t_name, items in cached.items()}
    sources = list(multidoc_sources) if multidoc_sources is not None else default_multidoc_qa_sources_v80()
    all_golds = [g for s in sources for g in s.gold_answers]
    pool = build_distractor_pool_v80(tokenizer, seed=seed, excluded_substrings=all_golds)
    n_t = max(1, int(n_per_task))
    kw: dict[str, Any] = {"context_len": context_len, "n_items": n_t, "seed": seed}
    return {
        "niah_multikey": build_niah_multikey_items_v80(tokenizer, pool, **kw),
        "variable_tracking": build_variable_tracking_items_v80(tokenizer, pool, **kw),
        "freq_aggregation": build_freq_aggregation_items_v80(tokenizer, pool, **kw),
        "multidoc_qa": build_multidoc_qa_items_v80(tokenizer, pool, sources, **kw),
    }


def prebuild_long_context_suite_v80(
    tokenizer: Any,
    *,
    context_len: int,
    n_per_task: int = 5,
    multidoc_sources: Sequence[MultiDocQaSourceV80] | None = None,
    seed: int = 20260901,
    store_cache: bool = True,
) -> dict[str, list[LongContextItemV80]]:
    """Assemble and cache long-context prompts on CPU BEFORE ``GPUMonitorThreadV80`` arms."""
    suite = build_long_context_suite_for_length_v80(
        tokenizer, context_len=context_len, n_per_task=n_per_task, multidoc_sources=multidoc_sources, seed=seed
    )
    if store_cache:
        key = _long_context_cache_key_v80(tokenizer, context_len, n_per_task, multidoc_sources, seed)
        if len(_PREBUILT_LONG_CONTEXT_CACHE_V80) >= 16:
            _PREBUILT_LONG_CONTEXT_CACHE_V80.clear()
        _PREBUILT_LONG_CONTEXT_CACHE_V80[key] = {k: tuple(v) for k, v in suite.items()}
    return suite


def evaluate_long_context_length_v80(
    model: Any,
    tokenizer: Any,
    task_items: dict[str, list[LongContextItemV80]],
    *,
    context_len: int,
    generate_fn: Callable[..., dict[str, Any]],
    batch_size: int = 2,
    max_new_tokens: int = 32,
    profile_decode_tokens: int = 32,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    vocab_chunk_size: int = 4096,
    expect_transpiled: bool | None = None,
    target_total_len: int | None = None,
) -> dict[str, Any]:
    """Evaluate all 4 tasks AND honest efficiency/VRAM curve at ``context_len``."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    eos_ids = resolve_eos_token_ids_v80(model, tokenizer, eos_token_id)
    bsz = max(1, int(batch_size))

    # Pool all exact-length task items into contiguous full-B chunks (<=1 tail batch; avoids B-thrash across 4 tasks!)
    flat_entries: list[tuple[str, int, LongContextItemV80]] = [
        (t_name, idx, it) for t_name, items in task_items.items() for idx, it in enumerate(items)
    ]
    task_em: dict[str, list[bool]] = {t_name: [False] * len(items) for t_name, items in task_items.items()}
    task_f1: dict[str, list[float]] = {t_name: [0.0] * len(items) for t_name, items in task_items.items()}

    for start in range(0, len(flat_entries), bsz):
        chunk = flat_entries[start : start + bsz]
        tok_seqs = [
            list(it.prompt_token_ids) if it.prompt_token_ids else tokenizer.encode(it.prompt)
            for _tn, _idx, it in chunk
        ]
        input_ids, attn_mask = left_pad_token_batches_v80(tok_seqs, pad_token_id=pad_token_id, device=dev)
        gen_out = generate_fn(
            model,
            input_ids,
            attn_mask,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_ids if eos_ids else None,
            pad_token_id=int(pad_token_id),
            vocab_chunk_size=int(vocab_chunk_size),
        )
        assert_generation_identity_v80(gen_out, expect_transpiled=expect_transpiled)
        gen_ids = gen_out["generated_ids"].detach().to("cpu").tolist()
        gen_lens = gen_out["gen_lengths"].detach().to("cpu").tolist()
        for (t_name, item_idx, it), raw_ids, g_len in zip(chunk, gen_ids, gen_lens, strict=True):
            pred = decode_generated_until_eos_v80(tokenizer, raw_ids[: int(g_len)], eos_token_ids=eos_ids)
            sc = score_long_context_prediction_v80(it, pred)
            task_em[t_name][item_idx] = bool(sc["exact_match"])
            task_f1[t_name][item_idx] = float(sc["f1"])

    task_reports: dict[str, Any] = {}
    all_em_outcomes: list[bool] = []
    all_f1_scores: list[float] = []
    for task_name, items in task_items.items():
        em_outcomes = task_em[task_name]
        f1_scores = task_f1[task_name]
        by_depth: dict[str, dict[str, int]] = {}
        for it, ok in zip(items, em_outcomes, strict=True):
            if it.depth is not None:
                d_key = f"{int(round(it.depth * 100))}%"
                slot = by_depth.setdefault(d_key, {"correct": 0, "total": 0})
                slot["total"] += 1
                slot["correct"] += int(ok)
        n_t = len(em_outcomes)
        rec: dict[str, Any] = {
            "num_items": n_t,
            "exact_match": float(sum(em_outcomes)) / float(max(1, n_t)),
            "f1": float(sum(f1_scores)) / float(max(1, n_t)),
            "outcomes": em_outcomes,
            "f1_scores": f1_scores,
        }
        if by_depth:
            rec["depth_definition"] = "filler_relative_fraction"
            rec["by_depth"] = {
                k: {**v, "exact_match": float(v["correct"]) / float(v["total"])} for k, v in sorted(by_depth.items())
            }
        task_reports[task_name] = rec
        all_em_outcomes.extend(em_outcomes)
        all_f1_scores.extend(f1_scores)

    first_item = next((it for items in task_items.values() for it in items), None)
    raw_sample = (
        list(first_item.prompt_token_ids)
        if (first_item is not None and first_item.prompt_token_ids)
        else (tokenizer.encode(first_item.prompt) if first_item is not None else None)
    )
    sample_tensor = torch.tensor(raw_sample, dtype=torch.int64).to(device=dev) if raw_sample else None
    eff = profile_context_efficiency_v80(
        model,
        context_len=context_len,
        decode_tokens=profile_decode_tokens,
        generate_fn=generate_fn,
        device=dev,
        pad_token_id=pad_token_id,
        eos_token_id=None,
        vocab_chunk_size=vocab_chunk_size,
        sample_prompt_ids=sample_tensor,
        expect_transpiled=expect_transpiled,
    )
    return {
        "target_context_len": int(target_total_len) if target_total_len is not None else int(context_len),
        "prompt_tokens": int(context_len),
        "tasks": task_reports,
        "overall_exact_match": float(sum(all_em_outcomes)) / float(max(1, len(all_em_outcomes))),
        "overall_f1": float(sum(all_f1_scores)) / float(max(1, len(all_f1_scores))),
        "outcomes": all_em_outcomes,
        "f1_scores": all_f1_scores,
        "efficiency": eff,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
