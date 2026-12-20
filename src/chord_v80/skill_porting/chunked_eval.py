# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device chunked ``< V`` full-vocab PPL and deterministic greedy decoding."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.skill_porting.backbone import (
    forward_backbone_hidden_v73,
    get_lm_head_weights_v73,
    unwrap_causal_backbone_v73,
)
from chord_v80.skill_porting.config import _MAX_VALID_SEED, load_v73_transport_deps


@torch.no_grad()
def evaluate_full_vocab_ppl_v73(
    model: nn.Module,
    token_id_batches: Sequence[torch.Tensor],
    *,
    adapter: Any | None = None,
    vocab_chunk_size: int = 4096,
    context_chunk_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Compute exact full-vocabulary next-token cross-entropy NLL and PPL strictly in chunks
    ``eff_c < V`` (ZERO ``[M, V]`` allocation!), optionally applying an active ``SkillPortAdapterV73``
    under the exact ``UR12`` shifted-logit contract ``(z_base - base_max) + delta_ev``!"""
    usp73, _ = load_v73_transport_deps()
    usp73._check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
    usp73._check_int(context_chunk_size, "context_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
    if len(token_id_batches) == 0:
        raise ValueError("token_id_batches must be non-empty")

    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    v_sz = int(w_head.shape[0])
    d_model = int(w_head.shape[1])
    eff_c = usp73._effective_vocab_chunk(v_sz, vocab_chunk_size)

    ev_ids: torch.Tensor | None = None
    ids_ok = torch.ones((), device=dev, dtype=torch.bool)
    if adapter is not None:
        if int(adapter.target_hidden_size) != d_model:
            raise ValueError(
                f"adapter.target_hidden_size ({adapter.target_hidden_size}) != lm_head hidden size ({d_model})"
            )
        ev_ids, ids_ok = usp73._validate_event_ids_device(
            adapter.event_token_ids.to(device=dev),
            vocab_size=v_sz,
            require_strictly_lt_v_minus_1=True,
        )
        ids_ok = ids_ok & adapter.event_ids_valid.to(device=dev)

    total_tokens = 0
    for seq in token_id_batches:
        if seq.ndim != 2 or int(seq.shape[0]) < 1 or int(seq.shape[1]) < 2 or seq.dtype not in usp73._INT_DTYPES:
            raise ValueError(
                f"Each token batch must be integer 2D [B>=1, T>=2], got shape={tuple(seq.shape)}, dtype={seq.dtype}"
            )
        total_tokens += int(seq.shape[0]) * (int(seq.shape[1]) - 1)
    inv_total = 1.0 / float(total_tokens)

    mean_nll = torch.zeros((), device=dev, dtype=torch.float64)
    all_fin = ids_ok

    for seq in token_id_batches:
        seq_d = seq.to(device=dev, dtype=torch.int64)
        inp = seq_d[:, :-1]
        tgt = seq_d[:, 1:].reshape(-1)
        h_all = forward_backbone_hidden_v73(model, inp).reshape(-1, d_model)
        n_pos = int(h_all.shape[0])
        tgt_ok = ((tgt >= 0) & (tgt < v_sz)).all()
        safe_tgt = torch.where((tgt >= 0) & (tgt < v_sz), tgt, torch.zeros_like(tgt))
        all_fin = all_fin & tgt_ok & torch.isfinite(h_all).all()

        for m_lo in range(0, n_pos, context_chunk_size):
            m_hi = min(m_lo + context_chunk_size, n_pos)
            h_chunk = h_all[m_lo:m_hi]
            h_w = h_chunk.to(w_head.dtype)
            y_chunk = safe_tgt[m_lo:m_hi]
            rows = m_hi - m_lo

            delta_ev = (
                adapter.delta_event_logits(h_chunk).to(torch.float64)
                if (adapter is not None and ev_ids is not None)
                else None
            )
            if delta_ev is not None:
                all_fin = all_fin & torch.isfinite(delta_ev).all()

            # Pass 1: per-row base max `base_max`
            base_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
                zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
                all_fin = all_fin & torch.isfinite(zt).all()
                base_max = torch.maximum(base_max, zt.amax(dim=-1))

            # Pass 2: shifted max `eff_max` (including adapter delta) & target logit `z_tgt`
            eff_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            z_tgt = torch.zeros((rows,), device=dev, dtype=torch.float64)
            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                n_c = hi - lo
                bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
                zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64) - base_max.unsqueeze(-1)
                if ev_ids is not None and delta_ev is not None:
                    j = ev_ids - lo
                    hit = (j >= 0) & (j < n_c)
                    add_v = torch.where(hit.unsqueeze(0), delta_ev, torch.zeros_like(delta_ev))
                    zt = zt.clone()
                    zt.scatter_add_(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(rows, -1), add_v)
                eff_max = torch.maximum(eff_max, zt.amax(dim=-1))
                t_loc = y_chunk - lo
                t_hit = (t_loc >= 0) & (t_loc < n_c)
                picked = zt.gather(1, t_loc.clamp(0, n_c - 1).unsqueeze(1)).squeeze(1)
                z_tgt = torch.where(t_hit, picked, z_tgt)

            # Pass 3: max-shifted normalizer `sum_exp` -> exact `nll = (eff_max - z_tgt) + log(sum_exp)`
            sum_exp = torch.zeros((rows,), device=dev, dtype=torch.float64)
            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                n_c = hi - lo
                bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
                zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64) - base_max.unsqueeze(-1)
                if ev_ids is not None and delta_ev is not None:
                    j = ev_ids - lo
                    hit = (j >= 0) & (j < n_c)
                    add_v = torch.where(hit.unsqueeze(0), delta_ev, torch.zeros_like(delta_ev))
                    zt = zt.clone()
                    zt.scatter_add_(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(rows, -1), add_v)
                sum_exp = sum_exp + torch.exp(zt - eff_max.unsqueeze(-1)).sum(dim=-1)

            # B06: Subtract `z_tgt` from `eff_max` BEFORE adding `log(sum_exp)` so `1e16 + log(2) - 1e16` never cancels!
            row_nll = (eff_max - z_tgt) + torch.log(sum_exp.clamp_min(1e-300))
            all_fin = all_fin & torch.isfinite(row_nll).all()
            mean_nll = mean_nll + (row_nll * inv_total).sum()

    # Fail closed if `mean_nll > 709.0` (exp overflow) instead of silently clamping PPL downward!
    ppl_ok = all_fin & torch.isfinite(mean_nll) & (mean_nll <= 709.0)
    ppl = torch.exp(mean_nll.clamp_max(709.0))
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    return {
        "nll": torch.where(all_fin, mean_nll, nan_s),
        "ppl": torch.where(ppl_ok, ppl, nan_s),
        "num_tokens": torch.full((), float(total_tokens), device=dev, dtype=torch.float64),
        "ok": ppl_ok,
    }


@torch.no_grad()
def chunked_greedy_next_token_v73(
    h_last: torch.Tensor,
    w_head: torch.Tensor,
    *,
    b_head: torch.Tensor | None = None,
    adapter: Any | None = None,
    vocab_chunk_size: int = 4096,
    return_valid: bool = False,
) -> Any:
    """Compute exact greedy next-token ID ``[B]`` strictly in vocabulary chunks ``eff_c < V``
    (ZERO ``[B, V]`` allocation!), applying ``adapter`` under exact ``UR12`` shifted-logit arithmetic.
    B07: Tracks device-resident per-row finiteness validity and fails closed (``-1`` sentinel,
    ``valid=False``) on ANY nonfinite hidden state, adapter delta, or vocabulary logit tile!"""
    usp73, _ = load_v73_transport_deps()
    if h_last.ndim != 2 or int(h_last.shape[1]) != int(w_head.shape[1]):
        raise ValueError(f"h_last must be 2D [B, {int(w_head.shape[1])}], got {tuple(h_last.shape)}")
    dev = h_last.device
    bsz = int(h_last.shape[0])
    v_sz = int(w_head.shape[0])
    eff_c = usp73._effective_vocab_chunk(v_sz, vocab_chunk_size)
    h_w = h_last.to(w_head.dtype)

    row_ok = torch.isfinite(h_last).all(dim=-1) & torch.isfinite(h_w).all(dim=-1)
    ev_ids: torch.Tensor | None = None
    delta_ev: torch.Tensor | None = None
    if adapter is not None:
        ev_ids, ids_ok = usp73._validate_event_ids_device(
            adapter.event_token_ids.to(device=dev),
            vocab_size=v_sz,
            require_strictly_lt_v_minus_1=True,
        )
        raw_delta = adapter.delta_event_logits(h_last).to(torch.float64)
        ad_ok = ids_ok & adapter.event_ids_valid.to(device=dev) & torch.isfinite(raw_delta).all(dim=-1)
        row_ok = row_ok & ad_ok
        delta_ev = torch.where(ad_ok.unsqueeze(-1), raw_delta, torch.zeros_like(raw_delta))

    # Pass 1: base max so adapter addition uses exact UR12 shifted-logit order
    base_max = torch.full((bsz,), -torch.inf, device=dev, dtype=torch.float64)
    if ev_ids is not None:
        for lo in range(0, v_sz, eff_c):
            hi = min(lo + eff_c, v_sz)
            bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
            zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
            row_ok = row_ok & torch.isfinite(zt).all(dim=-1)
            base_max = torch.maximum(base_max, zt.amax(dim=-1))
    else:
        base_max.zero_()

    # Pass 2: running chunked argmax with strict nonfinite detection
    best_val = torch.full((bsz,), -torch.inf, device=dev, dtype=torch.float64)
    best_id = torch.zeros((bsz,), device=dev, dtype=torch.int64)
    for lo in range(0, v_sz, eff_c):
        hi = min(lo + eff_c, v_sz)
        n_c = hi - lo
        bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
        zt_raw = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
        row_ok = row_ok & torch.isfinite(zt_raw).all(dim=-1)
        zt = zt_raw - base_max.unsqueeze(-1)
        if ev_ids is not None and delta_ev is not None:
            j = ev_ids - lo
            hit = (j >= 0) & (j < n_c)
            add_v = torch.where(hit.unsqueeze(0), delta_ev, torch.zeros_like(delta_ev))
            zt = zt.clone()
            zt.scatter_add_(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(bsz, -1), add_v)
        row_ok = row_ok & torch.isfinite(zt).all(dim=-1)
        tile_val, tile_loc = zt.max(dim=-1)
        better = tile_val > best_val
        best_val = torch.where(better, tile_val, best_val)
        best_id = torch.where(better, tile_loc + lo, best_id)

    row_ok = row_ok & torch.isfinite(best_val)
    safe_id = torch.where(row_ok, best_id, torch.full_like(best_id, -1))
    if return_valid:
        return safe_id, row_ok
    return safe_id


@torch.no_grad()
def greedy_decode_chunked_v73(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    adapter: Any | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int = -1,
    stop_fn: Callable[[list[int]], bool] | None = None,
    sync_early_stop: bool = False,
    return_details: bool = False,
    vocab_chunk_size: int = 4096,
) -> Any:
    """Deterministic greedy autoregressive decoding (``0`` ``[B, V]`` allocs, active FFN grafts +
    active ``SkillPortAdapterV73`` at EVERY step!)."""
    usp73, _ = load_v73_transport_deps()
    usp73._check_int(max_new_tokens, "max_new_tokens", min_val=1, max_val=4096)
    if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) < 1 or int(prompt_ids.shape[1]) < 1:
        raise ValueError(f"prompt_ids must be 2D [B>=1, T>=1], got {tuple(prompt_ids.shape)}")
    if eos_token_id is not None:
        usp73._check_int(eos_token_id, "eos_token_id", min_val=0)
    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    bb = unwrap_causal_backbone_v73(model)
    is_mini = hasattr(bb, "forward_hidden")

    cur_ids = prompt_ids.to(device=dev, dtype=torch.int64)
    bsz = int(cur_ids.shape[0])
    finished = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    seq_valid = torch.ones((bsz,), device=dev, dtype=torch.bool)
    gen_lengths = torch.zeros((bsz,), device=dev, dtype=torch.int64)
    pad_t = torch.full((bsz,), int(pad_token_id), device=dev, dtype=torch.int64)
    neg1_t = torch.full((bsz,), -1, device=dev, dtype=torch.int64)
    safe_feed_pad = torch.full(
        (bsz,),
        int(eos_token_id) if eos_token_id is not None else 0,
        device=dev,
        dtype=torch.int64,
    )

    gen_tokens: list[torch.Tensor] = []
    gen_host_ids: list[int] = []
    past_kv: Any = None
    from chord_v80.skill_porting.batched_decode import _backbone_cache_kwarg_name, _forward_backbone_cached_step_v80

    cache_kwarg = _backbone_cache_kwarg_name(bb)

    for _ in range(max_new_tokens):
        if is_mini:
            h_seq = bb.forward_hidden(cur_ids)
            h_last = h_seq[:, -1, :]
        else:
            step_in = cur_ids if past_kv is None else cur_ids[:, -1:]
            step_mask = torch.ones_like(cur_ids)
            h_last, past_kv = _forward_backbone_cached_step_v80(
                bb, input_ids=step_in, attention_mask=step_mask,
                position_ids=None, past_cache=past_kv, cache_kwarg=cache_kwarg,
            )

        next_tok, step_ok = chunked_greedy_next_token_v73(
            h_last,
            w_head,
            b_head=b_head,
            adapter=adapter,
            vocab_chunk_size=vocab_chunk_size,
            return_valid=True,
        )
        # Only active (not-yet-finished) sequences can become invalid at this step
        seq_valid = seq_valid & (finished | step_ok)
        emit_tok = torch.where(~seq_valid, neg1_t, torch.where(finished, pad_t, next_tok))
        gen_lengths = gen_lengths + ((~finished) & seq_valid).to(torch.int64)

        if eos_token_id is not None:
            finished = finished | (next_tok == int(eos_token_id)) | (~seq_valid)
        else:
            finished = finished | (~seq_valid)

        gen_tokens.append(emit_tok.unsqueeze(1))
        feed_tok = torch.where((emit_tok >= 0) & seq_valid, emit_tok, safe_feed_pad)
        cur_ids = torch.cat((cur_ids, feed_tok.unsqueeze(1)), dim=1)

        if sync_early_stop or stop_fn is not None:
            if bool(finished.all().item()):
                break
            if stop_fn is not None and bsz == 1:
                gen_host_ids.append(int(emit_tok[0].item()))
                if stop_fn(gen_host_ids):
                    break

    tokens_out = torch.cat(gen_tokens, dim=1)
    if return_details:
        return {
            "tokens": tokens_out,
            "lengths": gen_lengths,
            "finished": finished,
            "valid": seq_valid,
        }
    return tokens_out


@torch.no_grad()
def evaluate_full_vocab_ppl_fast_v80(
    model: nn.Module,
    token_id_batches: Sequence[torch.Tensor],
    *,
    adapter: Any | None = None,
    vocab_chunk_size: int = 16384,
    context_chunk_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Single-read exact centered online log-sum-exp full-vocab NLL & PPL (B08b: applies exact UR12
    ``(z_ev - base_max) + delta_ev`` AFTER centering so large offsets like ``2^54`` never absorb shifts!)."""
    from chord_v80.skill_porting.batched_decode import prepare_event_argmax_lookup_v80

    usp73, _ = load_v73_transport_deps()
    usp73._check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
    usp73._check_int(context_chunk_size, "context_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
    if len(token_id_batches) == 0:
        raise ValueError("token_id_batches must be non-empty")

    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    v_sz, d_model = int(w_head.shape[0]), int(w_head.shape[1])
    eff_c = usp73._effective_vocab_chunk(v_sz, vocab_chunk_size)

    ev_ids, is_event, ids_ok = prepare_event_argmax_lookup_v80(adapter, vocab_size=v_sz, device=dev)
    if adapter is not None and int(adapter.target_hidden_size) != d_model:
        raise ValueError(f"adapter.target_hidden_size ({adapter.target_hidden_size}) != {d_model}")

    total_tokens = 0
    for seq in token_id_batches:
        if seq.ndim != 2 or int(seq.shape[0]) < 1 or int(seq.shape[1]) < 2 or seq.dtype not in usp73._INT_DTYPES:
            raise ValueError(f"Each token batch must be integer 2D [B>=1, T>=2], got {tuple(seq.shape)}")
        total_tokens += int(seq.shape[0]) * (int(seq.shape[1]) - 1)
    inv_total = 1.0 / float(total_tokens)

    mean_nll = torch.zeros((), device=dev, dtype=torch.float64)
    all_fin = ids_ok
    neg_inf_s = torch.full((), -torch.inf, device=dev, dtype=torch.float64)

    # Batch consecutive equal-length sequences (up to 16) for Tensor-Core saturation (Rule 2, #1424)
    packed_batches: list[torch.Tensor] = []
    grp: list[torch.Tensor] = []
    grp_t = -1
    grp_b = 0
    for seq in token_id_batches:
        seq_b, seq_t = int(seq.shape[0]), int(seq.shape[1])
        if grp and (seq_t != grp_t or grp_b + seq_b > 16):
            packed_batches.append(grp[0] if len(grp) == 1 else torch.cat(grp, dim=0))
            grp, grp_b = [], 0
        grp.append(seq)
        grp_t = seq_t
        grp_b += seq_b
    if grp:
        packed_batches.append(grp[0] if len(grp) == 1 else torch.cat(grp, dim=0))

    for seq in packed_batches:
        seq_d = seq.to(device=dev, dtype=torch.int64)
        h_all = forward_backbone_hidden_v73(model, seq_d[:, :-1]).reshape(-1, d_model)
        tgt = seq_d[:, 1:].reshape(-1)
        n_pos = int(h_all.shape[0])
        tgt_ok = ((tgt >= 0) & (tgt < v_sz)).all()
        safe_tgt = torch.where((tgt >= 0) & (tgt < v_sz), tgt, torch.zeros_like(tgt))
        all_fin = all_fin & tgt_ok & torch.isfinite(h_all).all()

        for m_lo in range(0, n_pos, context_chunk_size):
            m_hi = min(m_lo + context_chunk_size, n_pos)
            h_chunk = h_all[m_lo:m_hi]
            h_w = h_chunk.to(w_head.dtype)
            y_chunk = safe_tgt[m_lo:m_hi]
            rows = m_hi - m_lo

            delta_ev = (
                adapter.delta_event_logits(h_chunk).to(torch.float64)
                if (adapter is not None and ev_ids is not None)
                else None
            )
            if delta_ev is not None:
                all_fin = all_fin & torch.isfinite(delta_ev).all()

            # B08b: Pre-evaluate K<=256 event rows to obtain ev_base_max BEFORE the single vocab loop
            # so BOTH Case A (non_max >= ev_base_max) and Case B (ev_base_max > non_max) are bit-exact!
            ev_base: torch.Tensor | None = None
            ev_base_max: torch.Tensor | None = None
            if ev_ids is not None and delta_ev is not None:
                safe_ev = ev_ids.clamp(0, v_sz - 1)
                w_ev = w_head.index_select(0, safe_ev)
                b_ev = None if b_head is None else b_head.index_select(0, safe_ev).to(w_head.dtype)
                ev_pre = F.linear(h_w, w_ev, b_ev).to(torch.float64)
                all_fin = all_fin & torch.isfinite(ev_pre).all()
                ev_base_max = ev_pre.amax(dim=-1)
                ev_base = torch.zeros((rows, int(ev_ids.shape[0])), device=dev, dtype=torch.float64)

            non_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            non_sum = torch.zeros((rows,), device=dev, dtype=torch.float64)
            evs_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            evs_sum = torch.zeros((rows,), device=dev, dtype=torch.float64)
            z_tgt_base = torch.zeros((rows,), device=dev, dtype=torch.float64)

            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                n_c = hi - lo
                bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
                zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
                all_fin = all_fin & torch.isfinite(zt).all()

                zt_non = torch.where(is_event[lo:hi].unsqueeze(0), neg_inf_s, zt) if is_event is not None else zt
                t_max = zt_non.amax(dim=-1)
                new_m = torch.maximum(non_max, t_max)
                sc_old = torch.where(
                    torch.isfinite(non_max) & torch.isfinite(new_m),
                    torch.exp(non_max - new_m),
                    torch.zeros_like(non_max),
                )
                add_s = torch.where(
                    torch.isfinite(zt_non),
                    torch.exp(zt_non - new_m.unsqueeze(-1)),
                    torch.zeros_like(zt_non),
                ).sum(dim=-1)
                non_sum = non_sum * sc_old + add_s
                non_max = new_m

                if ev_base_max is not None and ev_ids is not None and ev_base is not None:
                    zt_s = torch.where(
                        is_event[lo:hi].unsqueeze(0), neg_inf_s, zt - ev_base_max.unsqueeze(-1)
                    )
                    ts_max = zt_s.amax(dim=-1)
                    new_sm = torch.maximum(evs_max, ts_max)
                    scs_old = torch.where(
                        torch.isfinite(evs_max) & torch.isfinite(new_sm),
                        torch.exp(evs_max - new_sm),
                        torch.zeros_like(evs_max),
                    )
                    adds_s = torch.where(
                        torch.isfinite(zt_s),
                        torch.exp(zt_s - new_sm.unsqueeze(-1)),
                        torch.zeros_like(zt_s),
                    ).sum(dim=-1)
                    evs_sum = evs_sum * scs_old + adds_s
                    evs_max = new_sm
                    j = ev_ids - lo
                    hit = (j >= 0) & (j < n_c)
                    g_ev = zt.gather(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(rows, -1))
                    ev_base = torch.where(hit.unsqueeze(0), g_ev, ev_base)

                t_loc = y_chunk - lo
                t_hit = (t_loc >= 0) & (t_loc < n_c)
                picked = zt.gather(1, t_loc.clamp(0, n_c - 1).unsqueeze(1)).squeeze(1)
                z_tgt_base = torch.where(t_hit, picked, z_tgt_base)

            if ev_ids is not None and delta_ev is not None and ev_base is not None and ev_base_max is not None:
                ev_base_max_ex = ev_base.amax(dim=-1)
                use_ev_shift = ev_base_max_ex > non_max
                base_max = torch.where(use_ev_shift, ev_base_max_ex, non_max)
                non_max_s = torch.where(use_ev_shift, evs_max, non_max - base_max)
                non_sum_s = torch.where(use_ev_shift, evs_sum, non_sum)
                ev_shifted = (ev_base - base_max.unsqueeze(-1)) + delta_ev
                eff_max = torch.maximum(non_max_s, ev_shifted.amax(dim=-1))
                non_contrib = torch.where(
                    torch.isfinite(non_max_s),
                    non_sum_s * torch.exp(non_max_s - eff_max),
                    torch.zeros_like(non_sum_s),
                )
                sum_exp = non_contrib + torch.exp(ev_shifted - eff_max.unsqueeze(-1)).sum(dim=-1)
                tgt_match = y_chunk.unsqueeze(1) == ev_ids.unsqueeze(0)
                tgt_delta = torch.where(tgt_match, delta_ev, torch.zeros_like(delta_ev)).sum(dim=-1)
                z_tgt_s = (z_tgt_base - base_max) + tgt_delta
                row_nll = (eff_max - z_tgt_s) + torch.log(sum_exp.clamp_min(1e-300))
            else:
                row_nll = (non_max - z_tgt_base) + torch.log(non_sum.clamp_min(1e-300))

            all_fin = all_fin & torch.isfinite(row_nll).all()
            mean_nll = mean_nll + (row_nll * inv_total).sum()

    ppl_ok = all_fin & torch.isfinite(mean_nll) & (mean_nll <= 709.0)
    ppl = torch.exp(mean_nll.clamp_max(709.0))
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    return {
        "nll": torch.where(all_fin, mean_nll, nan_s),
        "ppl": torch.where(ppl_ok, ppl, nan_s),
        "num_tokens": torch.full((), float(total_tokens), device=dev, dtype=torch.float64),
        "ok": ppl_ok,
    }
