# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Batched stateful KV+GDN cache decode with cache-owned CUDAGraph capture & zero-[B,V] chunked argmax."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.numerics.triton_eigh import can_use_cuda_triton
from chord_v80.reasoning_anatomy.gsm8k_parser import (
    EosTokenSpecV80,
    normalize_eos_token_ids_v80,
    resolve_eos_token_ids_v80,  # noqa: F401
    truncate_at_first_eos_v80,
)
from chord_v80.reasoning_anatomy.mixer_ops import (
    prefill_full_attn_mixer_v80,
    prefill_gdn_mixer_v80,
    step_full_attn_mixer_v80,
    step_gdn_mixer_v80,
)
from chord_v80.reasoning_anatomy.types import (
    StatefulHybridCacheV80,
    extract_hybrid_layers_v80,
    iter_vocab_logit_chunks_v80,
    resolve_decode_logit_dtype_v80,
    resolve_vocab_components_v80,
)

_MAX_GRAPH_CACHE_ENTRIES = 16
_DECODER_UID_COUNTER = itertools.count(1)


@torch.no_grad()
def chunked_greedy_argmax_v80(
    head: Any,
    h_flat: Tensor,
    *,
    vocab_size: int,
    vocab_chunk_size: int = 16384,
    compute_dtype: torch.dtype | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Deterministic smallest-ID chunked greedy argmax (strict ``C < V``, ZERO ``[B, V]`` alloc, NaN-safe)."""
    bsz = int(h_flat.shape[0])
    dev = h_flat.device
    eff_dt = (
        (torch.float64 if h_flat.dtype == torch.float64 else torch.float32)
        if compute_dtype is None
        else resolve_decode_logit_dtype_v80(compute_dtype)
    )
    best_val = torch.full((bsz,), -torch.inf, device=dev, dtype=eff_dt)
    best_id = torch.full((bsz,), int(vocab_size), device=dev, dtype=torch.int64)
    has_fin = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    for ids_c, z_c in iter_vocab_logit_chunks_v80(
        head, h_flat, vocab_size=vocab_size, vocab_chunk_size=vocab_chunk_size, compute_dtype=eff_dt
    ):
        fin_c = torch.isfinite(z_c)
        z_safe = torch.where(fin_c, z_c, torch.full_like(z_c, -torch.inf))
        cm = z_safe.amax(dim=-1)
        c_has = fin_c.any(dim=-1)
        cid = torch.where(
            fin_c & (z_safe == cm.unsqueeze(-1)),
            ids_c.unsqueeze(0),
            torch.full_like(ids_c, int(vocab_size)).unsqueeze(0),
        ).amin(dim=-1)
        bet = c_has & ((~has_fin) | (cm > best_val) | ((cm == best_val) & (cid < best_id)))
        best_val = torch.where(bet, cm, best_val)
        best_id = torch.where(bet, cid, best_id)
        has_fin = has_fin | c_has
    return torch.where(has_fin, best_id, torch.zeros_like(best_id)), best_val


class StatefulHybridDecoderV80:
    """Batched stateful KV+GDN decoder with cache-owned ``torch.cuda.CUDAGraph`` 1-replay step."""

    def __init__(
        self,
        model: nn.Module,
        *,
        max_seq_len: int = 2048,
        vocab_chunk_size: int = 16384,
        use_cuda_graph: bool = True,
        decode_logit_dtype: torch.dtype | str = torch.float32,
    ) -> None:
        self.model = model
        self.layers = extract_hybrid_layers_v80(model)
        self.embed_tokens, self.final_norm, self.lm_head, self.vocab_size, self.hidden_size = (
            resolve_vocab_components_v80(model)
        )
        self.max_seq_len = int(max_seq_len)
        self.vocab_chunk_size = int(vocab_chunk_size)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.decode_logit_dtype: torch.dtype = resolve_decode_logit_dtype_v80(decode_logit_dtype)
        self._decoder_uid: int = next(_DECODER_UID_COUNTER)

    def _effective_decode_logit_dtype(self, h_post: Tensor) -> torch.dtype:
        return torch.float64 if h_post.dtype == torch.float64 else self.decode_logit_dtype

    def allocate_cache(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> StatefulHybridCacheV80:
        state_dt = torch.float64 if dtype == torch.float64 else torch.float32
        return StatefulHybridCacheV80(
            self.layers,
            batch_size=batch_size,
            max_seq_len=self.max_seq_len,
            device=device,
            kv_dtype=dtype,
            state_dtype=state_dt,
        )

    @torch.no_grad()
    def step_hidden(
        self,
        token_ids: Tensor,
        cache: StatefulHybridCacheV80,
        *,
        active_mask: Tensor | None = None,
        layer_patch: dict[int, Tensor] | None = None,
        mixer_patch: dict[int, Tensor] | None = None,
        ffn_patch: dict[int, Tensor] | None = None,
        layer_hook: Callable[[int, str, Tensor], None] | None = None,
        return_attn_weights: dict[int, Tensor] | None = None,
        check_capacity: bool = True,
    ) -> Tensor:
        """Advance ``cache`` by 1 token per batch item and return post-``final_norm`` hidden state ``[B, d]``."""
        if check_capacity and cache._host_max_pos >= cache.max_seq_len:
            raise ValueError(
                f"KV cache capacity exceeded: host_max_pos ({cache._host_max_pos}) >= max_seq_len ({cache.max_seq_len})"
            )
        bsz = int(token_ids.shape[0])
        dev = token_ids.device
        act = (
            torch.ones((bsz,), device=dev, dtype=torch.bool)
            if active_mask is None
            else active_mask.to(device=dev, dtype=torch.bool).reshape(bsz)
        )
        h = self.embed_tokens(token_ids.reshape(bsz, 1))
        for lay in self.layers:
            if layer_hook is not None:
                layer_hook(lay.layer_idx, "h_in", h.squeeze(1))
            xn = lay.input_norm(h)
            if lay.kind == "gdn":
                m_out = step_gdn_mixer_v80(
                    lay.mixer, xn, cache.gdn_states[lay.layer_idx], cache.conv_states[lay.layer_idx], active_mask=act
                )
            else:
                want_w = return_attn_weights is not None
                res = step_full_attn_mixer_v80(
                    lay.mixer,
                    xn,
                    cache.k_caches[lay.layer_idx],
                    cache.v_caches[lay.layer_idx],
                    cache.seq_pos,
                    cache.kv_valid,
                    active_mask=act,
                    return_attn_weights=want_w,
                    t_lim=None if not check_capacity else (cache._host_max_pos + 1),
                )
                if return_attn_weights is not None:
                    m_out, aw = res  # type: ignore[misc]
                    return_attn_weights[lay.layer_idx] = aw
                else:
                    m_out = res  # type: ignore[assignment]
            if mixer_patch is not None and lay.layer_idx in mixer_patch:
                m_out = mixer_patch[lay.layer_idx].to(device=dev, dtype=m_out.dtype).reshape_as(m_out)
            if layer_hook is not None:
                layer_hook(lay.layer_idx, "mixer_out", m_out.squeeze(1))
            h_mid = h + m_out
            f_out = lay.mlp(lay.post_attn_norm(h_mid))
            if isinstance(f_out, tuple):
                f_out = f_out[0]
            if ffn_patch is not None and lay.layer_idx in ffn_patch:
                f_out = ffn_patch[lay.layer_idx].to(device=dev, dtype=f_out.dtype).reshape_as(f_out)
            if layer_hook is not None:
                layer_hook(lay.layer_idx, "ffn_out", f_out.squeeze(1))
            h_next = h_mid + f_out
            if layer_patch is not None and lay.layer_idx in layer_patch:
                h_next = layer_patch[lay.layer_idx].to(device=dev, dtype=h_next.dtype).reshape_as(h_next)
            h = h_next

        pos_safe = cache.seq_pos.clamp(0, cache.max_seq_len - 1).view(bsz, 1)
        prev_v = cache.kv_valid.gather(1, pos_safe)
        cache.kv_valid.scatter_(1, pos_safe, prev_v | act.view(bsz, 1))
        cache.seq_pos.add_(act.to(dtype=torch.int64))
        cache._host_max_pos += 1
        h_post = self.final_norm(h).squeeze(1)
        if layer_hook is not None:
            layer_hook(-1, "h_post", h_post)
        return h_post

    @torch.no_grad()
    def decode_step_graphed(
        self,
        token_ids: Tensor,
        cache: StatefulHybridCacheV80,
        *,
        active_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run 1 decode step + chunked argmax in 1 cache-owned ``CUDAGraph`` replay on real CUDA."""
        if cache._host_max_pos >= cache.max_seq_len:
            raise ValueError(
                f"KV cache capacity exceeded: host_max_pos ({cache._host_max_pos}) >= max_seq_len ({cache.max_seq_len})"
            )
        bsz = int(token_ids.shape[0])
        dev = token_ids.device

        def _body(tok_in: Tensor, act_in: Tensor) -> tuple[Tensor, Tensor]:
            h_post = self.step_hidden(tok_in, cache, active_mask=act_in, check_capacity=False)
            return chunked_greedy_argmax_v80(
                self.lm_head,
                h_post,
                vocab_size=self.vocab_size,
                vocab_chunk_size=self.vocab_chunk_size,
                compute_dtype=self._effective_decode_logit_dtype(h_post),
            )

        if self.use_cuda_graph and can_use_cuda_triton(cache.seq_pos) and not torch.cuda.is_current_stream_capturing():
            stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
            key = (
                self._decoder_uid,
                bsz,
                tuple(token_ids.shape),
                str(token_ids.dtype),
                tuple(active_mask.shape),
                str(active_mask.dtype),
                self.max_seq_len,
                self.vocab_chunk_size,
                self.vocab_size,
                str(self.decode_logit_dtype),
                str(dev),
                stream_id,
            )
            gcache = cache._graph_cache
            entry = gcache.get(key)
            if entry is None:
                while len(gcache) >= _MAX_GRAPH_CACHE_ENTRIES:
                    gcache.popitem(last=False)
                snap = cache.snapshot()
                s_tok = token_ids.detach().clone()
                s_act = active_mask.detach().clone()
                _ = _body(s_tok, s_act)
                torch.cuda.synchronize(dev)
                cache.restore(snap)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    s_next, s_val = _body(s_tok, s_act)
                cache.restore(snap)
                entry = {"graph": graph, "tok": s_tok, "act": s_act, "next": s_next, "val": s_val}
                gcache[key] = entry
            else:
                gcache.move_to_end(key)
            if (
                entry["tok"].shape != token_ids.shape
                or entry["tok"].dtype != token_ids.dtype
                or entry["act"].shape != active_mask.shape
                or entry["act"].dtype != active_mask.dtype
            ):
                raise ValueError("CUDAGraph static buffer shape/dtype mismatch")
            entry["tok"].copy_(token_ids)
            entry["act"].copy_(active_mask)
            entry["graph"].replay()
            cache._host_max_pos += 1
            return entry["next"].clone(), entry["val"].clone()

        return _body(token_ids, active_mask)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: Tensor,
        cache: StatefulHybridCacheV80,
        *,
        attention_mask: Tensor | None = None,
        layer_hook: Callable[[int, str, Tensor], None] | None = None,
    ) -> Tensor:
        """Batched Tensor-Core prefill of ``input_ids [B, T]`` into ``cache`` (returns ``[B, T, d]``)."""
        bsz, seqlen = int(input_ids.shape[0]), int(input_ids.shape[1])
        if cache._host_max_pos + seqlen > cache.max_seq_len:
            raise ValueError(
                f"Prefill exceeds cache max_seq_len: {cache._host_max_pos} + {seqlen} > {cache.max_seq_len}"
            )
        dev = input_ids.device
        mask = None if attention_mask is None else attention_mask.to(device=dev, dtype=torch.bool)
        h = self.embed_tokens(input_ids)
        for lay in self.layers:
            if layer_hook is not None:
                layer_hook(lay.layer_idx, "h_in", h)
            xn = lay.input_norm(h)
            if lay.kind == "gdn":
                m_out = prefill_gdn_mixer_v80(
                    lay.mixer, xn, cache.gdn_states[lay.layer_idx], cache.conv_states[lay.layer_idx], mask
                )
            else:
                m_out = prefill_full_attn_mixer_v80(
                    lay.mixer,
                    xn,
                    cache.k_caches[lay.layer_idx],
                    cache.v_caches[lay.layer_idx],
                    cache.seq_pos,
                    cache.kv_valid,
                    mask,
                    host_max_pos=cache._host_max_pos,
                )
            if layer_hook is not None:
                layer_hook(lay.layer_idx, "mixer_out", m_out)
            h_mid = h + m_out
            f_out = lay.mlp(lay.post_attn_norm(h_mid))
            if isinstance(f_out, tuple):
                f_out = f_out[0]
            if layer_hook is not None:
                layer_hook(lay.layer_idx, "ffn_out", f_out)
            h = h_mid + f_out

        n_act = (
            torch.full((bsz,), seqlen, device=dev, dtype=torch.int64)
            if mask is None
            else mask.to(dtype=torch.int64).sum(dim=1)
        )
        new_pos = cache.seq_pos + n_act
        pos_ar = cache.pos_arange.unsqueeze(0)
        cache.kv_valid.logical_or_((pos_ar >= cache.seq_pos.unsqueeze(1)) & (pos_ar < new_pos.unsqueeze(1)))
        cache.seq_pos.copy_(new_pos)
        cache._host_max_pos += seqlen
        h_post = self.final_norm(h)
        if layer_hook is not None:
            layer_hook(-1, "h_post", h_post)
        return h_post

    @torch.no_grad()
    def generate_batched_gpu(
        self,
        p_mat: Tensor,
        p_mask: Tensor | None,
        *,
        max_new_tokens: int,
        eos_token_id: EosTokenSpecV80 = None,
        dtype: torch.dtype,
        early_stop_check_every: int = 0,
    ) -> Tensor:
        """Pure-GPU batched greedy generation (ZERO ``lift_fresh``; ZERO host sync if ``early_stop_check_every==0``)."""
        bsz, max_p = int(p_mat.shape[0]), int(p_mat.shape[1])
        dev = p_mat.device
        if max_p < 1 or max_p + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"Invalid prompt ({max_p}) + max_new_tokens ({max_new_tokens}) vs max_seq_len ({self.max_seq_len})"
            )
        eos_ids = normalize_eos_token_ids_v80(eos_token_id)
        pad_id = next((e for e in eos_ids if e < self.vocab_size), 0)
        cache = self.allocate_cache(bsz, device=dev, dtype=dtype)
        h_pref = self.prefill(p_mat, cache, attention_mask=p_mask)
        h_last = h_pref[:, -1, :]
        next_tok, _ = chunked_greedy_argmax_v80(
            self.lm_head,
            h_last,
            vocab_size=self.vocab_size,
            vocab_chunk_size=self.vocab_chunk_size,
            compute_dtype=self._effective_decode_logit_dtype(h_last),
        )

        gen_buf = torch.full((bsz, max_new_tokens), pad_id, device=dev, dtype=torch.int64)
        finished = torch.zeros((bsz,), device=dev, dtype=torch.bool)
        pad_t = torch.full((bsz,), pad_id, device=dev, dtype=torch.int64) if eos_ids else None
        steps_done = 0
        for step in range(max_new_tokens):
            cur_tok = torch.where(finished, pad_t, next_tok) if pad_t is not None else next_tok
            gen_buf[:, step] = cur_tok
            steps_done = step + 1
            if eos_ids:
                hit_eos = cur_tok == eos_ids[0]
                for eid in eos_ids[1:]:
                    hit_eos = hit_eos | (cur_tok == eid)
                finished = finished | hit_eos
            if step + 1 >= max_new_tokens:
                break
            if (
                eos_ids
                and early_stop_check_every > 0
                and ((step + 1) % early_stop_check_every == 0)
                and type(finished) is torch.Tensor
                and bool(finished.all().item())
            ):
                break
            next_tok, _ = self.decode_step_graphed(cur_tok, cache, active_mask=~finished)
        return gen_buf[:, :steps_done]

    @torch.no_grad()
    def generate_batched(
        self,
        prompt_seqs: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        eos_token_id: EosTokenSpecV80 = None,
        device: torch.device,
        dtype: torch.dtype,
        early_stop_check_every: int = 0,
    ) -> list[list[int]]:
        """Host-list wrapper over ``generate_batched_gpu`` for variable-length tokenized prompts."""
        bsz = len(prompt_seqs)
        if bsz == 0:
            return []
        if max_new_tokens < 1:
            return [[] for _ in range(bsz)]
        max_p = max(len(p) for p in prompt_seqs)
        if max_p < 1:
            raise ValueError("All prompts must be non-empty")
        if max_p + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"Prompt ({max_p}) + max_new_tokens ({max_new_tokens}) exceeds max_seq_len ({self.max_seq_len})"
            )

        eos_ids = normalize_eos_token_ids_v80(eos_token_id)
        pad_id = next((e for e in eos_ids if e < self.vocab_size), 0)
        p_rows: list[list[int]] = []
        m_rows: list[list[bool]] = []
        all_equal = True
        for seq in prompt_seqs:
            l_i = len(seq)
            pad_n = max_p - l_i
            if pad_n > 0:
                all_equal = False
            p_rows.append([pad_id] * pad_n + [int(x) for x in seq])
            m_rows.append([False] * pad_n + [True] * l_i)
        p_mat = torch.tensor(p_rows, device=device, dtype=torch.int64)
        p_mask = None if all_equal else torch.tensor(m_rows, device=device, dtype=torch.bool)
        gen_t = self.generate_batched_gpu(
            p_mat,
            p_mask,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_ids if eos_ids else None,
            dtype=dtype,
            early_stop_check_every=early_stop_check_every,
        )
        rows_cpu = gen_t.detach().to("cpu").tolist()
        return [truncate_at_first_eos_v80(row, eos_ids) for row in rows_cpu]
