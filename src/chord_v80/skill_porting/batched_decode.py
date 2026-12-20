# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Batched left-padded KV-cached CUDAGraph decoding, exact UR12 single-read argmax, and fast PPL."""

from __future__ import annotations

import inspect
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.skill_porting.backbone import (
    capture_endpoint_layer_and_event_tensors_v73,
    get_lm_head_weights_v73,
    unwrap_causal_backbone_v73,
)
from chord_v80.skill_porting.chunked_eval import evaluate_full_vocab_ppl_fast_v80  # noqa: F401
from chord_v80.skill_porting.config import load_v73_transport_deps


def _backbone_cache_kwarg_name(bb: nn.Module) -> str:
    """Detect warning-free cache parameter name (``cache`` on Transformers 5.27+, else ``past_key_values``)."""
    try:
        params = inspect.signature(bb.forward).parameters
    except (TypeError, ValueError):
        return "past_key_values"
    return "cache" if ("cache" in params and "past_key_values" not in params) else "past_key_values"


def _forward_backbone_cached_step_v80(
    bb: nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor | None,
    past_cache: Any,
    cache_kwarg: str,
) -> tuple[torch.Tensor, Any]:
    """Warning-free cached forward step supporting Transformers 5.27+ (``cache``) & legacy backbones."""
    fwd_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": True,
        "return_dict": True,
    }
    if past_cache is not None:
        fwd_kwargs[cache_kwarg] = past_cache
    if position_ids is not None:
        try:
            out = bb(**fwd_kwargs, position_ids=position_ids)
        except TypeError:
            out = bb(**fwd_kwargs)
    else:
        out = bb(**fwd_kwargs)
    h_last = out.last_hidden_state[:, -1, :]
    next_cache = out["cache"] if (isinstance(out, dict) and "cache" in out) else getattr(out, "cache", None)
    if next_cache is None:
        next_cache = getattr(out, "past_key_values", None)
    return h_last, next_cache


@torch.no_grad()
def prepare_event_argmax_lookup_v80(
    adapter: Any | None,
    *,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Prevalidate ``adapter.event_token_ids`` once and build device-resident ``is_event [V]`` mask."""
    if adapter is None:
        return None, None, torch.ones((), device=device, dtype=torch.bool)
    usp73, _ = load_v73_transport_deps()
    ev_ids, ids_ok = usp73._validate_event_ids_device(
        adapter.event_token_ids.to(device=device),
        vocab_size=vocab_size,
        require_strictly_lt_v_minus_1=True,
    )
    all_ok = ids_ok & adapter.event_ids_valid.to(device=device)
    is_event = torch.zeros((vocab_size,), device=device, dtype=torch.bool)
    safe_ids = ev_ids.clamp(0, vocab_size - 1)
    is_event.scatter_(0, safe_ids, torch.ones_like(safe_ids, dtype=torch.bool))
    is_event = torch.where(all_ok, is_event, torch.zeros_like(is_event))
    return ev_ids, is_event, all_ok


@torch.no_grad()
def single_read_chunked_argmax_v80(
    h_last: torch.Tensor,
    w_head: torch.Tensor,
    *,
    b_head: torch.Tensor | None = None,
    adapter: Any | None = None,
    vocab_chunk_size: int = 16384,
    prevalidated: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-read tiled Tensor-Core greedy argmax (ZERO ``[B, V]`` allocs, exact UR12 shifted-logit
    smallest-ID tie-breaking across ALL cross-tile and in-tile rounding ties, N01 strict validation)."""
    usp73, _ = load_v73_transport_deps()
    if (
        h_last.ndim != 2
        or not h_last.is_floating_point()
        or w_head.ndim != 2
        or not w_head.is_floating_point()
        or int(h_last.shape[1]) != int(w_head.shape[1])
    ):
        raise ValueError(
            f"h_last [B, D] and w_head [V, D] must be matching floating-point 2D tensors, "
            f"got h_last={tuple(h_last.shape)}({h_last.dtype}), w_head={tuple(w_head.shape)}({w_head.dtype})"
        )
    if h_last.device != w_head.device:
        raise ValueError(f"h_last ({h_last.device}) and w_head ({w_head.device}) must be on the same device")
    dev = h_last.device
    bsz, v_sz = int(h_last.shape[0]), int(w_head.shape[0])
    if b_head is not None and (
        b_head.ndim != 1 or int(b_head.shape[0]) != v_sz or not b_head.is_floating_point() or b_head.device != dev
    ):
        raise ValueError(f"b_head must be floating-point 1D [{v_sz}] on {dev}")

    eff_c = usp73._effective_vocab_chunk(v_sz, vocab_chunk_size)
    h_w = h_last.to(w_head.dtype)
    row_ok = torch.isfinite(h_last).all(dim=-1) & torch.isfinite(h_w).all(dim=-1)

    if prevalidated is None:
        ev_ids, is_event, ev_ok = prepare_event_argmax_lookup_v80(adapter, vocab_size=v_sz, device=dev)
    else:
        ev_ids, is_event, ev_ok = prevalidated
        if adapter is not None:
            if (
                ev_ids is None
                or is_event is None
                or ev_ids.device != dev
                or is_event.device != dev
                or ev_ids.ndim != 1
                or is_event.ndim != 1
                or is_event.dtype != torch.bool
                or int(is_event.shape[0]) != v_sz
                or int(ev_ids.shape[0]) != int(adapter.num_events)
            ):
                raise ValueError("prevalidated lookup tensors do not match adapter/vocab/device")
            # N01: Validate content consistency of prevalidated lookup tensors (eager non-capture only)
            is_fake_v = torch._subclasses.fake_tensor.is_fake(h_last)
            is_cap_v = dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            if (not is_fake_v) and (not is_cap_v):
                ad_ev = adapter.event_token_ids.to(device=dev, dtype=torch.int64)
                exp_mask = torch.zeros((v_sz,), device=dev, dtype=torch.bool)
                if int(ad_ev.numel()) > 0 and bool(((ad_ev >= 0) & (ad_ev < v_sz)).all().item()):
                    exp_mask.scatter_(0, ad_ev, True)
                if (not torch.equal(ev_ids, ad_ev)) or (not torch.equal(is_event, exp_mask)):
                    raise ValueError("prevalidated lookup tensors are inconsistent with adapter.event_token_ids")

    delta_ev: torch.Tensor | None = None
    if adapter is not None and ev_ids is not None:
        raw_delta = adapter.delta_event_logits(h_last).to(torch.float64)
        ad_ok = ev_ok & torch.isfinite(raw_delta).all(dim=-1)
        row_ok = row_ok & ad_ok
        delta_ev = torch.where(ad_ok.unsqueeze(-1), raw_delta, torch.zeros_like(raw_delta))

    if ev_ids is None or is_event is None or delta_ev is None:
        best_val = torch.full((bsz,), -torch.inf, device=dev, dtype=torch.float64)
        best_id = torch.zeros((bsz,), device=dev, dtype=torch.int64)
        for lo in range(0, v_sz, eff_c):
            hi = min(lo + eff_c, v_sz)
            bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
            zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
            row_ok = row_ok & torch.isfinite(zt).all(dim=-1)
            tile_val, tile_loc = zt.max(dim=-1)
            better = tile_val > best_val
            best_val = torch.where(better, tile_val, best_val)
            best_id = torch.where(better, tile_loc + lo, best_id)
        row_ok = row_ok & torch.isfinite(best_val)
        return torch.where(row_ok, best_id, torch.full_like(best_id, -1)), row_ok

    # B08a + B11: Exact single-read O(B) argmax (ZERO [B, V] / [B, n_tiles] allocs, ZERO .item(),
    # 100% capture-safe exact shifted-logit tie-breaking!). Pre-evaluating K<=256 event rows gives
    # ev_base_max BEFORE the single full-vocab read so Case B (ev_base_max > non_ev_max) shifts on-the-fly!
    k_ev = int(ev_ids.shape[0])
    safe_ev = ev_ids.clamp(0, v_sz - 1)
    w_ev = w_head.index_select(0, safe_ev)
    b_ev = None if b_head is None else b_head.index_select(0, safe_ev).to(w_head.dtype)
    ev_pre = F.linear(h_w, w_ev, b_ev).to(torch.float64)
    row_ok = row_ok & torch.isfinite(ev_pre).all(dim=-1)
    ev_base_max = ev_pre.amax(dim=-1)

    ev_logits = torch.zeros((bsz, k_ev), device=dev, dtype=torch.float64)
    neg_inf_s = torch.full((), -torch.inf, device=dev, dtype=torch.float64)
    raw_ne_max = torch.full((bsz,), -torch.inf, device=dev, dtype=torch.float64)
    raw_ne_id = torch.full((bsz,), v_sz + 1, device=dev, dtype=torch.int64)
    evs_ne_max = torch.full((bsz,), -torch.inf, device=dev, dtype=torch.float64)
    evs_ne_id = torch.full((bsz,), v_sz + 1, device=dev, dtype=torch.int64)

    for lo in range(0, v_sz, eff_c):
        hi = min(lo + eff_c, v_sz)
        n_c = hi - lo
        bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
        zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
        row_ok = row_ok & torch.isfinite(zt).all(dim=-1)

        tile_mask = is_event[lo:hi].unsqueeze(0)
        zt_non = torch.where(tile_mask, neg_inf_s, zt)
        tv, tloc = zt_non.max(dim=-1)
        better_raw = tv > raw_ne_max
        raw_ne_max = torch.where(better_raw, tv, raw_ne_max)
        raw_ne_id = torch.where(better_raw, tloc + lo, raw_ne_id)

        # Case B: exact IEEE-754 shifted logits against ev_base_max (smallest-ID via strict `>`)
        zt_non_s = torch.where(tile_mask, neg_inf_s, zt - ev_base_max.unsqueeze(-1))
        sv, sloc = zt_non_s.max(dim=-1)
        better_evs = sv > evs_ne_max
        evs_ne_max = torch.where(better_evs, sv, evs_ne_max)
        evs_ne_id = torch.where(better_evs, sloc + lo, evs_ne_id)

        j = ev_ids - lo
        hit = (j >= 0) & (j < n_c)
        g_ev = zt.gather(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(bsz, -1))
        ev_logits = torch.where(hit.unsqueeze(0), g_ev, ev_logits)

    ev_base_max_exact = ev_logits.amax(dim=-1)
    use_ev_shift = ev_base_max_exact > raw_ne_max
    base_max = torch.where(use_ev_shift, ev_base_max_exact, raw_ne_max)
    non_ev_shifted = torch.where(use_ev_shift, evs_ne_max, raw_ne_max - base_max)
    non_ev_id = torch.where(use_ev_shift, evs_ne_id, raw_ne_id)

    ev_shifted = (ev_logits - base_max.unsqueeze(-1)) + delta_ev
    row_ok = row_ok & torch.isfinite(ev_shifted).all(dim=-1)

    ev_max_val = ev_shifted.amax(dim=-1, keepdim=True)
    is_tied_max = ev_shifted == ev_max_val
    ev_ids_exp = ev_ids.unsqueeze(0).expand(bsz, -1)
    v_sentinel = torch.full((bsz, k_ev), v_sz + 1, device=dev, dtype=torch.int64)
    ev_win_id = torch.where(is_tied_max, ev_ids_exp, v_sentinel).amin(dim=-1)
    ev_win_val = ev_max_val.squeeze(-1)

    choose_ev = (ev_win_val > non_ev_shifted) | ((ev_win_val == non_ev_shifted) & (ev_win_id < non_ev_id))
    best_val = torch.where(choose_ev, ev_win_val, non_ev_shifted)
    best_id = torch.where(choose_ev, ev_win_id, non_ev_id)
    row_ok = row_ok & torch.isfinite(best_val) & (best_id >= 0) & (best_id < v_sz)
    return torch.where(row_ok, best_id, torch.full_like(best_id, -1)), row_ok


class _CUDAGraphArgmaxRunner:
    """Bounded LRU ``torch.cuda.CUDAGraph`` cache with full stride/device/lookup identity keying (N01)."""

    def __init__(self, max_entries: int = 8) -> None:
        self._max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

    def clear(self) -> None:
        self._cache.clear()

    @torch.no_grad()
    def run(
        self,
        h_last: torch.Tensor,
        w_head: torch.Tensor,
        *,
        b_head: torch.Tensor | None,
        adapter: Any | None,
        vocab_chunk_size: int,
        prevalidated: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor],
        use_cuda_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = h_last.device
        can_graph = (
            use_cuda_graph
            and dev.type == "cuda"
            and torch.cuda.is_available()
            and not torch._subclasses.fake_tensor.is_fake(h_last)
            and not torch.cuda.is_current_stream_capturing()
        )
        if not can_graph:
            return single_read_chunked_argmax_v80(
                h_last, w_head, b_head=b_head, adapter=adapter,
                vocab_chunk_size=vocab_chunk_size, prevalidated=prevalidated,
            )

        ev_ids, is_event, ev_ok = prevalidated
        stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
        ad_ptrs = (
            (int(adapter.u_proj.data_ptr()), int(adapter.c_head.data_ptr()), int(adapter.event_token_ids.data_ptr()))
            if adapter is not None
            else (0, 0, 0)
        )
        lookup_ptrs = (
            0 if ev_ids is None else int(ev_ids.data_ptr()),
            0 if is_event is None else int(is_event.data_ptr()),
            int(ev_ok.data_ptr()),
        )
        key = (
            str(dev),
            tuple(h_last.shape),
            tuple(h_last.stride()),
            tuple(w_head.shape),
            tuple(w_head.stride()),
            str(h_last.dtype),
            str(w_head.dtype),
            int(w_head.data_ptr()),
            0 if b_head is None else int(b_head.data_ptr()),
            () if b_head is None else tuple(b_head.stride()),
            ad_ptrs,
            lookup_ptrs,
            int(vocab_chunk_size),
            stream_id,
        )
        entry = self._cache.get(key)
        if entry is None:
            static_h = h_last.detach().clone()
            _ = single_read_chunked_argmax_v80(
                static_h, w_head, b_head=b_head, adapter=adapter,
                vocab_chunk_size=vocab_chunk_size, prevalidated=prevalidated,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_tok, static_ok = single_read_chunked_argmax_v80(
                    static_h, w_head, b_head=b_head, adapter=adapter,
                    vocab_chunk_size=vocab_chunk_size, prevalidated=prevalidated,
                )
            entry = {"graph": graph, "h": static_h, "tok": static_tok, "ok": static_ok}
            self._cache[key] = entry
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)

        entry["h"].copy_(h_last)
        entry["graph"].replay()
        return entry["tok"].clone(), entry["ok"].clone()


def reconstruct_mbpp_stop_ids_v80(tokenizer: Any, emitted_ids: Sequence[int]) -> list[int]:
    """Deterministically reconstruct the exact ``_should_stop_mbpp_generation`` boundary."""
    clean = [int(t) for t in emitted_ids if int(t) >= 0]
    if len(clean) < 8:
        return clean
    for end_idx in range(8, len(clean) + 1):
        prefix = clean[:end_idx]
        full_text = tokenizer.decode(prefix, skip_special_tokens=False)
        tail = full_text[-96:]
        if ("\nassert " in tail) or ("\nif __name__" in tail):
            return prefix
        fence_count = full_text.count("```")
        if fence_count >= 2:
            return prefix
        if fence_count == 1 and len(full_text.split("```", 1)[0].strip()) > 0:
            return prefix
    return clean


@torch.no_grad()
def batched_greedy_decode_v80(
    model: nn.Module,
    prompt_id_list: Sequence[torch.Tensor],
    *,
    max_new_tokens: int = 256,
    batch_size: int = 32,
    adapter: Any | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    vocab_chunk_size: int = 16384,
    sync_check_interval: int = 16,
    use_cuda_graph: bool = True,
) -> list[dict[str, Any]]:
    """Batched left-padded KV-cached greedy decoder with static preallocated token/mask buffers (B12),
    warning-free Transformers 5.27+ cache API (B10), per-step validity tracking (B09), and single-read
    ``CUDAGraph`` LM-head argmax."""
    usp73, _ = load_v73_transport_deps()
    usp73._check_int(max_new_tokens, "max_new_tokens", min_val=1, max_val=4096)
    usp73._check_int(batch_size, "batch_size", min_val=1, max_val=256)
    if len(prompt_id_list) == 0:
        return []
    if eos_token_id is not None:
        usp73._check_int(eos_token_id, "eos_token_id", min_val=0)

    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    v_sz = int(w_head.shape[0])
    bb = unwrap_causal_backbone_v73(model)
    is_mini = hasattr(bb, "forward_hidden")
    cache_kwarg = _backbone_cache_kwarg_name(bb)
    pad_fill = int(pad_token_id) if pad_token_id is not None else (int(eos_token_id) if eos_token_id is not None else 0)
    preval = prepare_event_argmax_lookup_v80(adapter, vocab_size=v_sz, device=dev)
    graph_runner = _CUDAGraphArgmaxRunner(max_entries=8)

    indexed: list[tuple[int, torch.Tensor]] = []
    for orig_idx, p_t in enumerate(prompt_id_list):
        if p_t.ndim != 2 or int(p_t.shape[0]) != 1 or int(p_t.shape[1]) < 1:
            raise ValueError(f"prompt_id_list[{orig_idx}] must be [1, T>=1], got {tuple(p_t.shape)}")
        indexed.append((orig_idx, p_t))
    indexed.sort(key=lambda pair: int(pair[1].shape[1]))

    results_ordered: list[dict[str, Any] | None] = [None] * len(prompt_id_list)
    try:
        for b_lo in range(0, len(indexed), batch_size):
            chunk = indexed[b_lo : b_lo + batch_size]
            bsz = len(chunk)
            max_p = max(int(p.shape[1]) for _, p in chunk)
            total_cap = max_p + max_new_tokens

            # B12: Preallocate static decode buffers (zero per-step torch.cat allocations!)
            buf_ids = torch.full((bsz, total_cap), pad_fill, device=dev, dtype=torch.int64)
            buf_mask = torch.zeros((bsz, total_cap), device=dev, dtype=torch.int64)
            gen_buf = torch.full((bsz, max_new_tokens), -1, device=dev, dtype=torch.int64)
            step_valid_buf = torch.ones((bsz, max_new_tokens), device=dev, dtype=torch.bool)
            for row_i, (_, p_t) in enumerate(chunk):
                plen = int(p_t.shape[1])
                buf_ids[row_i, max_p - plen : max_p] = p_t[0].to(device=dev, dtype=torch.int64)
                buf_mask[row_i, max_p - plen : max_p] = 1

            finished = torch.zeros((bsz,), device=dev, dtype=torch.bool)
            seq_valid = torch.ones((bsz,), device=dev, dtype=torch.bool)
            gen_lengths = torch.zeros((bsz,), device=dev, dtype=torch.int64)
            neg1_t = torch.full((bsz,), -1, device=dev, dtype=torch.int64)
            safe_feed_pad = torch.full((bsz,), pad_fill, device=dev, dtype=torch.int64)
            past_cache: Any = None
            is_fake = torch._subclasses.fake_tensor.is_fake(w_head)
            steps_run = 0

            for step in range(max_new_tokens):
                cur_len = max_p + step
                if is_mini:
                    if bsz == 1 or (bool((buf_mask[:, 0] == 1).all()) if not is_fake else True):
                        h_last = bb.forward_hidden(buf_ids[:, :cur_len])[:, -1, :]
                    else:
                        h_rows = []
                        for r_i in range(bsz):
                            plen_r = int(chunk[r_i][1].shape[1])
                            h_rows.append(bb.forward_hidden(buf_ids[r_i : r_i + 1, max_p - plen_r : cur_len])[:, -1, :])
                        h_last = torch.cat(h_rows, dim=0)
                else:
                    mask_view = buf_mask[:, :cur_len]
                    step_in = buf_ids[:, :cur_len] if past_cache is None else buf_ids[:, cur_len - 1 : cur_len]
                    pos_full = (mask_view.cumsum(dim=-1) - 1).clamp_min(0)
                    step_pos = pos_full if past_cache is None else pos_full[:, -1:]
                    h_last, past_cache = _forward_backbone_cached_step_v80(
                        bb, input_ids=step_in, attention_mask=mask_view,
                        position_ids=step_pos, past_cache=past_cache, cache_kwarg=cache_kwarg,
                    )

                next_tok, step_ok = graph_runner.run(
                    h_last, w_head, b_head=b_head, adapter=adapter,
                    vocab_chunk_size=vocab_chunk_size, prevalidated=preval, use_cuda_graph=use_cuda_graph,
                )
                step_valid_buf[:, step] = finished | step_ok
                seq_valid = seq_valid & (finished | step_ok)
                emit_tok = torch.where(~seq_valid, neg1_t, torch.where(finished, neg1_t, next_tok))
                gen_buf[:, step] = emit_tok
                gen_lengths = gen_lengths + ((~finished) & seq_valid).to(torch.int64)
                if eos_token_id is not None:
                    finished = finished | (next_tok == int(eos_token_id)) | (~seq_valid)
                else:
                    finished = finished | (~seq_valid)

                feed_tok = torch.where((emit_tok >= 0) & seq_valid, emit_tok, safe_feed_pad)
                buf_ids[:, cur_len] = feed_tok
                buf_mask[:, cur_len] = (~finished).to(torch.int64)
                steps_run = step + 1

                if (
                    sync_check_interval > 0
                    and not is_fake
                    and (steps_run % sync_check_interval == 0)
                    and bool(finished.all().item())
                ):
                    break

            for row_i, (orig_idx, _) in enumerate(chunk):
                results_ordered[orig_idx] = {
                    "tokens": gen_buf[row_i : row_i + 1, :steps_run],
                    "step_valid": step_valid_buf[row_i, :steps_run],
                    "length": gen_lengths[row_i],
                    "valid": seq_valid[row_i],
                    "finished": finished[row_i],
                }
    finally:
        graph_runner.clear()

    return [r for r in results_ordered if r is not None]


@torch.no_grad()
def capture_endpoint_batched_v80(
    model: nn.Module,
    tokenized_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    event_token_ids: torch.Tensor,
    layer_indices: Sequence[int],
    *,
    capture_ffn_inputs: bool = False,
    vocab_chunk_size: int = 16384,
    batch_size: int = 32,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Batched endpoint/layer/FFN/event-logit capture allocating batch buffers directly on device (B11)."""
    if len(tokenized_prompts) == 0:
        raise ValueError("tokenized_prompts must be non-empty")
    bb = unwrap_causal_backbone_v73(model)
    if batch_size <= 1 or hasattr(bb, "forward_hidden"):
        return capture_endpoint_layer_and_event_tensors_v73(
            model, tokenized_prompts, event_token_ids, layer_indices,
            capture_ffn_inputs=capture_ffn_inputs, vocab_chunk_size=vocab_chunk_size,
        )

    w_head, _ = get_lm_head_weights_v73(model)
    dev = w_head.device
    flat: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    idx_counter = 0
    for inp, mask in tokenized_prompts:
        for r in range(int(inp.shape[0])):
            row_id = inp[r : r + 1]
            row_m = torch.ones_like(row_id) if mask is None else mask[r : r + 1]
            flat.append((idx_counter, row_id, row_m))
            idx_counter += 1

    flat.sort(key=lambda item: int(item[1].shape[1]))
    batched_inputs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    sorted_order: list[int] = []
    for b0 in range(0, len(flat), batch_size):
        grp = flat[b0 : b0 + batch_size]
        max_l = max(int(x[1].shape[1]) for x in grp)
        b_ids = torch.full((len(grp), max_l), int(pad_token_id), device=dev, dtype=torch.int64)
        b_msk = torch.zeros((len(grp), max_l), device=dev, dtype=torch.int64)
        for j, (orig_i, r_id, r_m) in enumerate(grp):
            ln = int(r_id.shape[1])
            b_ids[j, max_l - ln :] = r_id[0].to(device=dev, dtype=torch.int64)
            b_msk[j, max_l - ln :] = r_m[0].to(device=dev, dtype=torch.int64)
            sorted_order.append(orig_i)
        batched_inputs.append((b_ids, b_msk))

    cap = capture_endpoint_layer_and_event_tensors_v73(
        model, batched_inputs, event_token_ids, layer_indices,
        capture_ffn_inputs=capture_ffn_inputs, vocab_chunk_size=vocab_chunk_size,
    )
    inv_perm = [0] * len(sorted_order)
    for new_pos, orig_pos in enumerate(sorted_order):
        inv_perm[orig_pos] = new_pos
    inv_t = torch.cat([torch.full((1,), p, device=dev, dtype=torch.int64) for p in inv_perm], dim=0)

    return {
        "final_hidden": cap["final_hidden"].index_select(0, inv_t),
        "event_logits": cap["event_logits"].index_select(0, inv_t),
        "layer_residuals": {k: v.index_select(0, inv_t) for k, v in cap["layer_residuals"].items()},
        "ffn_inputs": {k: v.index_select(0, inv_t) for k, v in cap["ffn_inputs"].items()},
        "ffn_outputs": {k: v.index_select(0, inv_t) for k, v in cap["ffn_outputs"].items()},
    }
