# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Batched pure-GPU greedy decoding & choice log-likelihood scoring (ZERO ``[B*T, V]`` allocs, Dense & Chord)."""

from __future__ import annotations

import contextlib
import inspect
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_bridge_decode.cache import IncrementalDyadicBridgeCacheV80
from chord_v80.dense_bridge_decode.hf_transpiler import (
    _chunk_host_counts_v80,
    _gather_last_valid_v80,
    _prepare_prompt_mask_v80,
    _resolve_prefill_chunk_size_v80,
)
from chord_v80.dense_bridge_decode.triton_decode_kernels import clear_decode_cuda_graph_cache_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "generate_batched_v80",
    "score_choices_batched_v80",
]


def _extract_backbone_and_head_v80(model: nn.Module) -> tuple[nn.Module | None, nn.Linear | None]:
    backbone, lm_head = getattr(model, "model", None), getattr(model, "lm_head", None)
    return (backbone, lm_head) if (isinstance(backbone, nn.Module) and isinstance(lm_head, nn.Linear)) else (None, None)


def _cache_kwarg_name_v80(mod: nn.Module) -> str:
    """Return ``'cache'`` on Transformers 5.27+ models (zero ``FutureWarning``) else ``'past_key_values'``."""
    try:
        params = inspect.signature(mod.forward).parameters
    except (TypeError, ValueError):
        return "past_key_values"
    return "cache" if "cache" in params else "past_key_values"


def _sum_nested_tensor_nbytes_v80(obj: Any) -> int:
    if isinstance(obj, Tensor):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, dict):
        return sum(_sum_nested_tensor_nbytes_v80(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_sum_nested_tensor_nbytes_v80(x) for x in obj)
    return 0


def _dense_cache_nbytes_v80(cache: Any) -> int:
    """Compute exact persistent KV tensor bytes for HF 5.x/4.x DynamicCache, tuple, or dict caches."""
    if cache is None:
        return 0
    if isinstance(cache, IncrementalDyadicBridgeCacheV80):
        return cache.nbytes()
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)):
        return sum(
            _sum_nested_tensor_nbytes_v80((getattr(lay, "keys", None), getattr(lay, "values", None))) for lay in layers
        )
    kc, vc = getattr(cache, "key_cache", None), getattr(cache, "value_cache", None)
    if isinstance(kc, (list, tuple)) or isinstance(vc, (list, tuple)):
        return _sum_nested_tensor_nbytes_v80((kc, vc))
    return _sum_nested_tensor_nbytes_v80(cache)


def _extract_tensor_and_cache_v80(out: Any, attr: str, label: str) -> tuple[Tensor, Any]:
    if isinstance(out, Tensor):
        return out, None
    val = getattr(out, attr, None)
    if val is not None:
        return val, (out.cache if hasattr(out, "cache") else getattr(out, "past_key_values", None))
    if isinstance(out, tuple) and len(out) >= 1 and isinstance(out[0], Tensor):
        return out[0], (out[1] if len(out) > 1 else None)
    raise RuntimeError(f"{label} forward did not return {attr} Tensor")


def _extract_hidden_and_cache_v80(out: Any) -> tuple[Tensor, Any]:
    return _extract_tensor_and_cache_v80(out, "last_hidden_state", "Backbone")


def _extract_logits_and_cache_v80(out: Any) -> tuple[Tensor, Any]:
    return _extract_tensor_and_cache_v80(out, "logits", "Model")


@torch.no_grad()
def _chunked_vocab_argmax_v80(
    h_last: Tensor,
    lm_head: nn.Linear,
    *,
    vocab_chunk_size: int = 4096,
) -> Tensor:
    """Exact smallest-ID-tie-broken argmax over ``h_last @ W_lm^T + b`` without materializing ``[B, V]``."""
    b_sz, dev = int(h_last.size(0)), h_last.device
    w_lm, b_lm = lm_head.weight, lm_head.bias
    vocab_sz, chunk = int(w_lm.size(0)), max(1, int(vocab_chunk_size))
    h_cast = h_last.to(w_lm.dtype)
    acc_dt = torch.float64 if (w_lm.dtype == torch.float64 or h_last.dtype == torch.float64) else torch.float32
    best_val = torch.full((b_sz,), -float("inf"), device=dev, dtype=acc_dt)
    best_id = torch.zeros((b_sz,), device=dev, dtype=torch.int64)
    for v0 in range(0, vocab_sz, chunk):
        v1 = min(vocab_sz, v0 + chunk)
        c_val, c_idx = F.linear(h_cast, w_lm[v0:v1], None if b_lm is None else b_lm[v0:v1]).to(acc_dt).max(dim=-1)
        better = c_val > best_val
        best_val = torch.where(better, c_val, best_val)
        best_id = torch.where(better, c_idx.to(torch.int64) + v0, best_id)
    return best_id


@torch.no_grad()
def _chunked_vocab_token_logprobs_v80(
    hidden: Tensor,
    lm_head: nn.Linear,
    targets: Tensor,
    *,
    vocab_chunk_size: int = 4096,
) -> Tensor:
    """Exact FP64 ``log_softmax(h @ W_lm^T + b)[target]`` streamed in vocab chunks (ZERO ``[N, V]`` alloc!)."""
    orig_shape, dev = targets.shape, hidden.device
    h_flat = hidden.reshape(-1, int(hidden.size(-1)))
    t_flat = targets.reshape(-1).to(dtype=torch.int64)
    n_pos = int(t_flat.size(0))
    w_lm, b_lm = lm_head.weight, lm_head.bias
    vocab_sz, chunk = int(w_lm.size(0)), max(1, int(vocab_chunk_size))
    h_cast = h_flat.to(w_lm.dtype)
    m_acc = torch.full((n_pos,), -float("inf"), device=dev, dtype=torch.float64)
    l_acc = torch.zeros((n_pos,), device=dev, dtype=torch.float64)
    t_logit = torch.zeros((n_pos,), device=dev, dtype=torch.float64)
    for v0 in range(0, vocab_sz, chunk):
        v1 = min(vocab_sz, v0 + chunk)
        log_c = F.linear(h_cast, w_lm[v0:v1], None if b_lm is None else b_lm[v0:v1]).to(torch.float64)
        new_m = torch.maximum(m_acc, log_c.amax(dim=-1))
        sc_old = torch.where(torch.isfinite(m_acc), torch.exp((m_acc - new_m).clamp_max(0.0)), 0.0)
        l_acc = l_acc * sc_old + torch.exp((log_c - new_m.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        m_acc = new_m
        loc_idx = (t_flat - v0).clamp(0, v1 - v0 - 1)
        picked = log_c.gather(1, loc_idx.unsqueeze(1)).squeeze(1)
        t_logit = torch.where((t_flat >= v0) & (t_flat < v1), picked, t_logit)
    return ((t_logit - m_acc) - torch.log(l_acc.clamp_min(1.0e-300))).reshape(orig_shape)


def _forward_step_v80(
    model: nn.Module,
    backbone: nn.Module | None,
    lm_head: nn.Linear | None,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None,
    position_ids: Tensor | None,
    past_key_values: Any,
    use_cache: bool,
    is_chord_cache: bool,
    valid_mask_for_chord: Tensor | None,
    host_valid_counts: list[int] | None,
    verify_host_counts: bool = True,
) -> tuple[Tensor | None, Tensor | None, Any]:
    """Run one forward step returning ``(hidden_or_None, logits_or_None, new_cache)`` with zero 4D mask on Chord."""
    if is_chord_cache and isinstance(past_key_values, IncrementalDyadicBridgeCacheV80):
        past_key_values.active_valid_mask = valid_mask_for_chord
        past_key_values.active_host_valid_counts = host_valid_counts
        past_key_values.active_verify_host_counts = bool(verify_host_counts)
        fwd_mask = None
    else:
        fwd_mask = attention_mask

    target_mod = backbone if (backbone is not None and lm_head is not None) else model
    kw: dict[str, Any] = {"use_cache": bool(use_cache)}
    if fwd_mask is not None:
        kw["attention_mask"] = fwd_mask
    if position_ids is not None:
        kw["position_ids"] = position_ids
    if past_key_values is not None:
        kw[_cache_kwarg_name_v80(target_mod)] = past_key_values

    try:
        if backbone is not None and lm_head is not None:
            out = backbone(input_ids=input_ids, **kw)
            hidden, new_pkv = _extract_hidden_and_cache_v80(out)
            return hidden, None, (past_key_values if is_chord_cache else new_pkv)
        out = model(input_ids=input_ids, **kw)
        logits, new_pkv = _extract_logits_and_cache_v80(out)
        return None, logits, (past_key_values if is_chord_cache else new_pkv)
    finally:
        if is_chord_cache and isinstance(past_key_values, IncrementalDyadicBridgeCacheV80):
            past_key_values.active_valid_mask = None
            past_key_values.active_host_valid_counts = None
            past_key_values.active_verify_host_counts = True


def _prefill_chunked_v80(
    model: nn.Module,
    backbone: nn.Module | None,
    lm_head: nn.Linear | None,
    input_ids: Tensor,
    *,
    attention_mask: Tensor,
    position_ids: Tensor,
    past_key_values: Any,
    use_cache: bool,
    is_chord_cache: bool,
    valid_mask_for_chord: Tensor | None,
    chunk_size: int,
    last_valid_idx: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Any]:
    """Single-sync chunked prefill bounding peak forward width & MLP activations to ``chunk_size``."""
    b_sz, t_in = int(input_ids.size(0)), int(input_ids.size(1))
    if (t_in <= chunk_size) or (not use_cache):
        cnts_all = (
            _chunk_host_counts_v80(valid_mask_for_chord, b_sz, t_in, max(1, t_in))[0] if is_chord_cache else None
        )
        if cnts_all is not None and (not _is_fake_mode_active()) and any(c <= 0 for c in cnts_all):
            raise ValueError("attention_mask row has zero valid tokens")
        h_out, l_out, cache = _forward_step_v80(
            model, backbone, lm_head, input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache, is_chord_cache=is_chord_cache,
            valid_mask_for_chord=valid_mask_for_chord, host_valid_counts=cnts_all, verify_host_counts=False,
        )
        if last_valid_idx is not None:
            return (
                _gather_last_valid_v80(h_out, None, last_valid_idx, 0, t_in),
                _gather_last_valid_v80(l_out, None, last_valid_idx, 0, t_in),
                cache,
            )
        return h_out, l_out, cache

    chunk_counts = _chunk_host_counts_v80(valid_mask_for_chord, b_sz, t_in, chunk_size) if is_chord_cache else None
    if (
        chunk_counts is not None
        and (not _is_fake_mode_active())
        and any(sum(c[b] for c in chunk_counts) <= 0 for b in range(b_sz))
    ):
        raise ValueError("attention_mask row has zero valid tokens")
    hidden: Tensor | None = None
    logits: Tensor | None = None
    h_last: Tensor | None = None
    l_last: Tensor | None = None
    cache = past_key_values
    for ci, c0 in enumerate(range(0, t_in, chunk_size)):
        c1 = min(t_in, c0 + chunk_size)
        is_last = c1 >= t_in
        vm_c = None if valid_mask_for_chord is None else valid_mask_for_chord[:, c0:c1]
        cnts_c = None if chunk_counts is None else chunk_counts[ci]
        has_prev_last = (last_valid_idx is not None) and ((h_last is not None) or (l_last is not None))
        if is_chord_cache and (not is_last or has_prev_last) and (cnts_c is not None and sum(cnts_c) == 0):
            continue
        hidden, logits, cache = _forward_step_v80(
            model, backbone, lm_head, input_ids[:, c0:c1],
            attention_mask=None if is_chord_cache else attention_mask[:, :c1],
            position_ids=position_ids[:, c0:c1], past_key_values=cache, use_cache=True,
            is_chord_cache=is_chord_cache, valid_mask_for_chord=vm_c, host_valid_counts=cnts_c,
            verify_host_counts=False,
        )
        if last_valid_idx is not None:
            h_last = _gather_last_valid_v80(hidden, h_last, last_valid_idx, c0, c1)
            l_last = _gather_last_valid_v80(logits, l_last, last_valid_idx, c0, c1)
        if not is_last:
            hidden = None
            logits = None
    if last_valid_idx is not None:
        return h_last, l_last, cache
    return hidden, logits, cache


@torch.no_grad()
def generate_batched_v80(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    max_new_tokens: int = 64,
    cache_factory: Callable[[int, torch.device, torch.dtype], Any] | None = None,
    eos_token_id: int | Sequence[int] | None = None,
    pad_token_id: int = 0,
    vocab_chunk_size: int = 4096,
    early_stop_check_every: int = 8,
    prefill_chunk_size: int | None = None,
) -> dict[str, Any]:
    """Batched greedy autoregressive generation on BOTH unmodified Dense AND Transpiled Chord (ZERO ``[B*T, V]``)."""
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    b_sz, t_in = int(input_ids.size(0)), int(input_ids.size(1))
    dev = input_ids.device
    is_fake = _is_fake_mode_active()
    wrapper = getattr(model, "_chord_bridge_wrapper", None)
    is_chord = wrapper is not None
    backbone, lm_head = _extract_backbone_and_head_v80(model)

    first_param = next(model.parameters(), None)
    model_dt = first_param.dtype if first_param is not None else torch.float32

    with contextlib.ExitStack() as stack:
        reused_wrapper_cache = False
        if cache_factory is not None:
            if is_chord:
                stack.enter_context(wrapper.reserve_external_cache_slot_v80())
            cache = cache_factory(b_sz, dev, model_dt)
        elif is_chord:
            cache = stack.enter_context(wrapper.borrow_reusable_cache_v80(batch_size=b_sz, device=dev, dtype=model_dt))
            reused_wrapper_cache = True
        else:
            cache = None
        is_chord_cache = isinstance(cache, IncrementalDyadicBridgeCacheV80)
        if is_chord_cache and (not reused_wrapper_cache) and (not is_fake):
            stack.callback(clear_decode_cuda_graph_cache_v80)

        cur_mask, prefill_pos, cur_pos, prefill_vm, last_idx = _prepare_prompt_mask_v80(
            attention_mask, b_sz, t_in, dev, validate_nonzero=not is_chord_cache
        )
        if eos_token_id is None:
            eos_ids: tuple[int, ...] = ()
        elif isinstance(eos_token_id, int):
            eos_ids = (int(eos_token_id),)
        else:
            eos_ids = tuple(int(x) for x in eos_token_id)

        use_cuda_events = (not is_fake) and (dev.type == "cuda") and torch.cuda.is_available()
        if use_cuda_events:
            torch.cuda.reset_peak_memory_stats(dev)
            ev_p0, ev_p1, ev_d1 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            ev_p0.record()
        t_p0 = time.perf_counter()

        eff_chunk = _resolve_prefill_chunk_size_v80(prefill_chunk_size, wrapper, t_in)
        hidden, logits, cache = _prefill_chunked_v80(
            model, backbone, lm_head, input_ids, attention_mask=cur_mask, position_ids=prefill_pos,
            past_key_values=cache, use_cache=True, is_chord_cache=is_chord_cache,
            valid_mask_for_chord=prefill_vm, chunk_size=eff_chunk, last_valid_idx=last_idx,
        )

        def _pick_next(h_t: Tensor | None, l_t: Tensor | None, tag: str) -> Tensor:
            if h_t is not None and lm_head is not None:
                return _chunked_vocab_argmax_v80(h_t[:, -1, :], lm_head, vocab_chunk_size=vocab_chunk_size)
            if l_t is None:
                raise RuntimeError(f"{tag} returned neither hidden states nor logits")
            return l_t[:, -1, :].argmax(dim=-1).to(torch.int64)

        next_tok = _pick_next(hidden, logits, "Prefill")
        if use_cuda_events:
            ev_p1.record()
        t_p1 = time.perf_counter()

        finished = torch.zeros((b_sz,), device=dev, dtype=torch.bool)
        gen_lengths = torch.zeros((b_sz,), device=dev, dtype=torch.int64)
        pad_vec = torch.full((b_sz,), int(pad_token_id), device=dev, dtype=torch.int64)
        one_mask = torch.ones((b_sz, 1), device=dev, dtype=torch.int64)

        def _mark_eos(tok: Tensor, fin: Tensor) -> Tensor:
            for eid in eos_ids:
                fin = fin | (tok == eid)
            return fin

        emitted = torch.where(finished, pad_vec, next_tok)
        gen_steps: list[Tensor] = [emitted.unsqueeze(1)]
        gen_lengths = gen_lengths + (~finished).to(torch.int64)
        finished = _mark_eos(emitted, finished)

        check_every = max(1, int(early_stop_check_every))
        for step in range(1, int(max_new_tokens)):
            at_cap = (
                is_chord_cache
                and isinstance(cache, IncrementalDyadicBridgeCacheV80)
                and cache.get_seq_length() >= cache.get_max_cache_shape()
            )
            step_vm: Tensor | None = None
            step_cnts: list[int] = [1] * b_sz
            if (not is_fake) and eos_ids and at_cap:
                fin_list = [bool(x) for x in finished.detach().to("cpu").tolist()]
                if all(fin_list):
                    break
                if any(fin_list):
                    step_vm = (~finished).unsqueeze(1)
                    step_cnts = [0 if f else 1 for f in fin_list]
            elif (not is_fake) and eos_ids and (step % check_every == 0) and bool(finished.all().item()):
                break
            if not is_chord_cache:
                cur_mask = torch.cat((cur_mask, one_mask), dim=1)
            step_ids, step_pos = emitted.unsqueeze(1), cur_pos.unsqueeze(1)
            cur_pos = cur_pos + (1 if step_vm is None else (~finished).to(torch.int64))

            hidden, logits, cache = _forward_step_v80(
                model, backbone, lm_head, step_ids,
                attention_mask=None if is_chord_cache else cur_mask, position_ids=step_pos,
                past_key_values=cache, use_cache=True, is_chord_cache=is_chord_cache,
                valid_mask_for_chord=step_vm, host_valid_counts=step_cnts, verify_host_counts=False,
            )
            emitted = torch.where(finished, pad_vec, _pick_next(hidden, logits, "Decode step"))
            gen_steps.append(emitted.unsqueeze(1))
            gen_lengths = gen_lengths + (~finished).to(torch.int64)
            finished = _mark_eos(emitted, finished)
        state_vram_gib = float(_dense_cache_nbytes_v80(cache)) / float(1024**3)
        cache = None

    if use_cuda_events:
        ev_d1.record()
        torch.cuda.synchronize(dev)
        prefill_ms = float(ev_p0.elapsed_time(ev_p1))
        decode_ms = max(1.0e-6, float(ev_p1.elapsed_time(ev_d1)))
        peak_vram_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
    else:
        t_d1 = time.perf_counter()
        prefill_ms = max(1.0e-6, (t_p1 - t_p0) * 1000.0)
        decode_ms, peak_vram_gib = max(1.0e-6, (t_d1 - t_p1) * 1000.0), 0.0

    generated_ids = torch.cat(gen_steps, dim=1)
    decode_toks = (
        max(0, int(generated_ids.size(1)) - 1) * b_sz if is_fake else int((gen_lengths - 1).clamp_min(0).sum().item())
    )
    return {
        "generated_ids": generated_ids, "full_ids": torch.cat((input_ids, generated_ids), dim=1),
        "gen_lengths": gen_lengths, "prefill_ms": prefill_ms, "decode_ms": decode_ms,
        "decode_tok_per_s": float(decode_toks) / (decode_ms / 1000.0), "peak_vram_gib": peak_vram_gib,
        "state_vram_gib": state_vram_gib, "is_transpiled_chord": is_chord,
    }


@torch.no_grad()
def score_choices_batched_v80(
    model: nn.Module,
    prompt_ids: Tensor,
    choice_ids_list: Sequence[Sequence[Tensor | Sequence[int]]],
    *,
    attention_mask: Tensor | None = None,
    pad_token_id: int = 0,
    vocab_chunk_size: int = 4096,
    length_normalize: bool = False,
    prefill_chunk_size: int | None = None,
) -> Tensor:
    """Exact FP64 batched completion log-likelihoods ``[B, K]`` (prefix-shared on Chord, ZERO ``[B*T, V]`` allocs)."""
    b_sz, t_in = int(prompt_ids.size(0)), int(prompt_ids.size(1))
    if len(choice_ids_list) != b_sz or b_sz < 1:
        raise ValueError(f"choice_ids_list length {len(choice_ids_list)} != batch size {b_sz}")
    num_choices = len(choice_ids_list[0])
    if num_choices < 1 or any(len(row) != num_choices for row in choice_ids_list):
        raise ValueError("All batch prompts must share the same non-zero number of choices K")

    dev = prompt_ids.device
    wrapper = getattr(model, "_chord_bridge_wrapper", None)
    backbone, lm_head = _extract_backbone_and_head_v80(model)
    first_param = next(model.parameters(), None)
    model_dt = first_param.dtype if first_param is not None else torch.float32

    norm_choices: list[list[Tensor]] = []
    max_choice_len = 0
    for row in choice_ids_list:
        row_t: list[Tensor] = []
        for ch in row:
            ch_t = (
                ch.to(device=dev, dtype=torch.int64)
                if isinstance(ch, Tensor)
                else torch.tensor([int(x) for x in ch], dtype=torch.int64).to(device=dev)
            )
            if ch_t.ndim != 1 or int(ch_t.size(0)) < 1:
                raise ValueError("Each choice sequence must be 1D and non-empty")
            max_choice_len = max(max_choice_len, int(ch_t.size(0)))
            row_t.append(ch_t)
        norm_choices.append(row_t)

    p_mask, p_pos, p_cur_pos, p_vm, p_last_idx = _prepare_prompt_mask_v80(
        attention_mask, b_sz, t_in, dev, validate_nonzero=wrapper is None
    )
    eff_chunk = _resolve_prefill_chunk_size_v80(prefill_chunk_size, wrapper, t_in + max_choice_len)

    with contextlib.ExitStack() as stack:
        if max_choice_len == 1:
            cache = (
                stack.enter_context(wrapper.borrow_reusable_cache_v80(batch_size=b_sz, device=dev, dtype=model_dt))
                if wrapper is not None
                else None
            )
            hidden, logits, _ret_c = _prefill_chunked_v80(
                model, backbone, lm_head, prompt_ids, attention_mask=p_mask, position_ids=p_pos,
                past_key_values=cache, use_cache=(cache is not None) or (t_in > eff_chunk),
                is_chord_cache=isinstance(cache, IncrementalDyadicBridgeCacheV80),
                valid_mask_for_chord=p_vm, chunk_size=eff_chunk, last_valid_idx=p_last_idx,
            )
            cache = _ret_c = None
            target_mat = torch.stack([torch.cat(row, dim=0) for row in norm_choices], dim=0)
            if hidden is not None and lm_head is not None:
                h_exp = hidden[:, -1:, :].expand(b_sz, num_choices, int(hidden.size(-1)))
                return _chunked_vocab_token_logprobs_v80(h_exp, lm_head, target_mat, vocab_chunk_size=vocab_chunk_size)
            if logits is None:
                raise RuntimeError("Model forward returned neither hidden states nor logits")
            return F.log_softmax(logits[:, -1, :].to(torch.float64), dim=-1).gather(-1, target_mat)

        use_chord_prefix = wrapper is not None
        chord_cache: IncrementalDyadicBridgeCacheV80 | None = None
        h_prompt_last: Tensor | None = None
        l_prompt_last: Tensor | None = None
        snap: list[dict[str, Any]] | None = None
        _ret_c: Any = None
        if use_chord_prefix:
            chord_cache = stack.enter_context(
                wrapper.borrow_reusable_cache_v80(batch_size=b_sz, device=dev, dtype=model_dt)
            )
            h_p, l_p, _ret_c = _prefill_chunked_v80(
                model, backbone, lm_head, prompt_ids, attention_mask=p_mask, position_ids=p_pos,
                past_key_values=chord_cache, use_cache=True, is_chord_cache=True,
                valid_mask_for_chord=p_vm, chunk_size=eff_chunk, last_valid_idx=p_last_idx,
            )
            h_prompt_last = None if h_p is None else h_p[:, -1:, :]
            l_prompt_last = None if l_p is None else l_p[:, -1:, :]
            snap = chord_cache.snapshot()

        scores_cols: list[Tensor] = []
        for k_idx in range(num_choices):
            c_lens = [int(norm_choices[b][k_idx].size(0)) for b in range(b_sz)]
            max_k, c_rows, m_rows = max(c_lens), [], []
            for b in range(b_sz):
                ch_t = norm_choices[b][k_idx]
                pad_n = max_k - int(ch_t.size(0))
                if pad_n > 0:
                    c_rows.append(
                        torch.cat((ch_t, torch.full((pad_n,), int(pad_token_id), device=dev, dtype=torch.int64)))
                    )
                    ones_m = torch.ones((int(ch_t.size(0)),), device=dev, dtype=torch.int64)
                    m_rows.append(torch.cat((ones_m, torch.zeros((pad_n,), device=dev, dtype=torch.int64))))
                else:
                    c_rows.append(ch_t)
                    m_rows.append(torch.ones((max_k,), device=dev, dtype=torch.int64))
            c_mat, cm_mat = torch.stack(c_rows, dim=0), torch.stack(m_rows, dim=0)

            if use_chord_prefix and chord_cache is not None and snap is not None:
                if max_k > 1:
                    c_in = c_mat[:, :-1]
                    c_pos = p_cur_pos.unsqueeze(1) + torch.arange(max_k - 1, device=dev, dtype=torch.int64).unsqueeze(0)
                    c_cnts = [max(0, cl - 1) for cl in c_lens]
                    c_vm = torch.stack(
                        [torch.arange(max_k - 1, device=dev, dtype=torch.int64) < cnt for cnt in c_cnts], dim=0
                    )
                    try:
                        h_c, l_c, _ret_c = _forward_step_v80(
                            model, backbone, lm_head, c_in, attention_mask=None, position_ids=c_pos,
                            past_key_values=chord_cache, use_cache=True, is_chord_cache=True,
                            valid_mask_for_chord=c_vm, host_valid_counts=c_cnts, verify_host_counts=False,
                        )
                    finally:
                        chord_cache.restore(snap)
                    h_all = None if (h_prompt_last is None or h_c is None) else torch.cat((h_prompt_last, h_c), dim=1)
                    l_all = None if (l_prompt_last is None or l_c is None) else torch.cat((l_prompt_last, l_c), dim=1)
                else:
                    h_all, l_all = h_prompt_last, l_prompt_last
            else:
                h_p0, l_p0, d_cache = _prefill_chunked_v80(
                    model, backbone, lm_head, prompt_ids, attention_mask=p_mask, position_ids=p_pos,
                    past_key_values=None, use_cache=True, is_chord_cache=False,
                    valid_mask_for_chord=None, chunk_size=eff_chunk, last_valid_idx=p_last_idx,
                )
                h_p0 = None if h_p0 is None else h_p0[:, -1:, :]
                l_p0 = None if l_p0 is None else l_p0[:, -1:, :]
                if max_k > 1:
                    c_pos_d = p_cur_pos.unsqueeze(1) + torch.arange(max_k - 1, device=dev, dtype=torch.int64)[None, :]
                    h_c_l: list[Tensor] = [] if h_p0 is None else [h_p0]
                    l_c_l: list[Tensor] = [] if l_p0 is None else [l_p0]
                    for j0 in range(0, max_k - 1, eff_chunk):
                        j1 = min(max_k - 1, j0 + eff_chunk)
                        h_j, l_j, d_cache = _forward_step_v80(
                            model, backbone, lm_head, c_mat[:, j0:j1],
                            attention_mask=torch.cat((p_mask, cm_mat[:, :j1]), dim=1),
                            position_ids=c_pos_d[:, j0:j1], past_key_values=d_cache, use_cache=True,
                            is_chord_cache=False, valid_mask_for_chord=None, host_valid_counts=None,
                        )
                        if h_j is not None:
                            h_c_l.append(h_j)
                        if l_j is not None:
                            l_c_l.append(l_j)
                    h_all = torch.cat(h_c_l, dim=1) if h_p0 is not None else None
                    l_all = torch.cat(l_c_l, dim=1) if l_p0 is not None else None
                else:
                    h_all, l_all = h_p0, l_p0

            if h_all is not None and lm_head is not None:
                tok_lp = _chunked_vocab_token_logprobs_v80(h_all, lm_head, c_mat, vocab_chunk_size=vocab_chunk_size)
            else:
                if l_all is None:
                    raise RuntimeError("Choice forward returned neither hidden states nor logits")
                tok_lp = F.log_softmax(l_all.to(torch.float64), dim=-1).gather(-1, c_mat.unsqueeze(-1)).squeeze(-1)

            cm_f = cm_mat.to(torch.float64)
            total_lp = (tok_lp * cm_f).sum(dim=1)
            if length_normalize:
                total_lp = total_lp / cm_f.sum(dim=1).clamp_min(1.0)
            scores_cols.append(total_lp)

        chord_cache = _ret_c = snap = None
        return torch.stack(scores_cols, dim=1)
