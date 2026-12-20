# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Persistent static-bucket batched CUDAGraph rollout & greedy evaluation decoder (Astra §12.2)."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.skill_discovery.dev_manifest import format_dev_task_prompt_v80
from chord_v80.skill_discovery.hf_hooks import (
    _default_sandbox_eval_v80,
    _extract_hidden_and_cache,
    _make_cache_snapshot_restore_v80,
    greedy_decode_zero_mv_v80,
)
from chord_v80.skill_discovery.live_helpers import extract_completion_body_for_prompt_v80
from chord_v80.skill_discovery.sandbox_eval import strip_eos_and_decode_v80
from chord_v80.skill_discovery.static_graph_engine import chunked_greedy_argmax_step_v80
from chord_v80.skill_discovery.synthetic_models import discover_decoder_projections_v80


def _call_backbone_pos_v80(
    backbone: nn.Module,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
    position_ids: Tensor | None = None,
    cache_obj: Any = None,
    cache_position: Tensor | None = None,
    use_cache: bool = False,
) -> Any:
    """Invoke HF backbone cleanly with explicit ``attention_mask`` & ``position_ids`` (Transformers 5.27.1)."""
    params = inspect.signature(backbone.forward).parameters
    kw: dict[str, Any] = {"input_ids": input_ids}
    if "use_cache" in params:
        kw["use_cache"] = bool(use_cache)
    if "return_dict" in params:
        kw["return_dict"] = True
    if attention_mask is not None and "attention_mask" in params:
        kw["attention_mask"] = attention_mask
    if position_ids is not None and "position_ids" in params:
        kw["position_ids"] = position_ids
    if cache_position is not None and "cache_position" in params:
        kw["cache_position"] = cache_position
    if cache_obj is not None:
        if "cache" in params:
            kw["cache"] = cache_obj
        elif "past_key_values" in params:
            kw["past_key_values"] = cache_obj
    return backbone(**kw)


def _choose_bucket_len(max_len: int, buckets: Sequence[int]) -> int:
    for b in sorted(int(x) for x in buckets):
        if max_len <= b:
            return b
    return max(1, int(max_len))


def _is_fake_tensor(t: Tensor) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor

    return isinstance(t, FakeTensor)


def _read_static_cache_seq_len_v80(cache_obj: Any, *, allow_tensor_sync: bool) -> int | None:
    """Read StaticCache sequence length without GPU->CPU sync under FakeTensorMode (B10)."""
    cum = getattr(cache_obj, "cumulative_length", None)
    if isinstance(cum, int):
        return cum
    if (not allow_tensor_sync) or (not hasattr(cache_obj, "get_seq_length")):
        return None
    raw = cache_obj.get_seq_length()
    return int(raw.item()) if isinstance(raw, Tensor) else int(raw)


class BatchedStaticRolloutDecoderV80:
    """Zero-mid-loop-sync static-bucket batched greedy decoder with CUDAGraph decode replay (Astra §12.2)."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        device: torch.device,
        vocab_tile_size: int = 4096,
        max_prompt_tokens: int = 384,
        prompt_buckets: Sequence[int] = (64, 128, 256, 384),
        use_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.vocab_tile_size = int(vocab_tile_size)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.prompt_buckets = tuple(sorted(int(x) for x in prompt_buckets))
        self.use_cuda_graph = bool(use_cuda_graph)
        info = discover_decoder_projections_v80(model)
        self.backbone = info["backbone"]
        self.lm_weight = info["lm_head"].weight
        self.lm_bias = getattr(info["lm_head"], "bias", None)
        eos_raw = getattr(tokenizer, "eos_token_id", None)
        pad_raw = getattr(tokenizer, "pad_token_id", None)
        self.eos_id: int | None = int(eos_raw) if eos_raw is not None else None
        self.pad_id: int = int(pad_raw) if pad_raw is not None else (self.eos_id if self.eos_id is not None else 0)
        self.graph_captures: int = 0
        self.graph_replays: int = 0
        self._graph_cache: dict[tuple[int, int, int, int], dict[str, Any]] = {}

    def clear_graph_cache(self) -> None:
        """Release all cached CUDAGraph entries and bound StaticCache buffers."""
        self._graph_cache.clear()

    def _encode_prompts(self, prompts: Sequence[str]) -> list[list[int]]:
        out: list[list[int]] = []
        for p in prompts:
            ids = [int(t) for t in self.tokenizer.encode(p, add_special_tokens=False)]
            if not ids:
                ids = [self.pad_id]
            out.append(ids[-self.max_prompt_tokens :])
        return out

    def _left_pad_bucket(self, seqs: Sequence[Sequence[int]]) -> tuple[Tensor, Tensor, int]:
        p_buck = _choose_bucket_len(max(len(s) for s in seqs), self.prompt_buckets)
        id_rows: list[list[int]] = []
        attn_rows: list[list[int]] = []
        for seq in seqs:
            l_i = len(seq)
            pad_n = p_buck - l_i
            id_rows.append([self.pad_id] * pad_n + [int(t) for t in seq])
            attn_rows.append([0] * pad_n + [1] * l_i)
        return (
            torch.tensor(id_rows, dtype=torch.int64, device=self.device),
            torch.tensor(attn_rows, dtype=torch.int64, device=self.device),
            p_buck,
        )

    def _can_capture(self) -> bool:
        return (
            self.use_cuda_graph
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and (not _is_fake_tensor(self.lm_weight))
            and (not torch.cuda.is_current_stream_capturing())
        )

    @torch.no_grad()
    def _generate_chunk_ids(
        self,
        prompt_ids: Tensor,
        prompt_attn: Tensor,
        *,
        max_new_tokens: int,
    ) -> Tensor:
        bsz, p_len = int(prompt_ids.shape[0]), int(prompt_ids.shape[1])
        n_new = int(max_new_tokens)
        if n_new < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {n_new}")
        eos_val = self.eos_id if self.eos_id is not None else -1
        use_eos = self.eos_id is not None
        eos_t = torch.full((bsz,), eos_val, dtype=torch.int64, device=self.device)

        # Synthetic forward_hidden path (exact batched loop with ZERO mid-loop .item())
        if hasattr(self.model, "forward_hidden"):
            full_ids = torch.full((bsz, p_len + n_new), self.pad_id, dtype=torch.int64, device=self.device)
            full_attn = torch.zeros((bsz, p_len + n_new), dtype=torch.int64, device=self.device)
            full_ids[:, :p_len] = prompt_ids
            full_attn[:, :p_len] = prompt_attn
            fill_v = eos_val if use_eos else self.pad_id
            gen_buf = torch.full((bsz, n_new), fill_v, dtype=torch.int64, device=self.device)
            fin = torch.zeros((bsz,), dtype=torch.bool, device=self.device)
            for step in range(n_new):
                cur_len = p_len + step
                h_cur = self.model.forward_hidden(full_ids[:, :cur_len], attention_mask=full_attn[:, :cur_len])
                nid = chunked_greedy_argmax_step_v80(
                    h_cur[:, -1, :], self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_tile_size
                )
                if use_eos:
                    nid = torch.where(fin, eos_t, nid)
                    fin = fin | (nid == eos_t)
                gen_buf[:, step] = nid
                full_ids[:, cur_len] = nid
                full_attn[:, cur_len] = 1
            return gen_buf

        # HF backbone path: persistent StaticCache prefill + cached stream-safe CUDAGraph decode block!
        total_cap = p_len + n_new + 1
        pre_pos = torch.arange(p_len, dtype=torch.int64, device=self.device)
        pre_pos_ids = (prompt_attn.cumsum(dim=1) - 1).clamp_min(0)
        fill_v = eos_val if use_eos else self.pad_id
        s_pos_ids_init = prompt_attn.sum(dim=1, keepdim=True).to(dtype=torch.int64, device=self.device)
        step_attn_init = torch.cat(
            [prompt_attn, torch.zeros((bsz, n_new), dtype=torch.int64, device=self.device)], dim=1
        )

        # Fast path: reuse already-captured CUDAGraph & bound StaticCache for identical (bsz, p_len, n_new, stream)
        can_cap = self._can_capture()
        stream_id = 0
        cap_stream: Any = None
        if can_cap:
            cur_s = torch.cuda.current_stream(self.device)
            stream_id = int(getattr(cur_s, "cuda_stream", 0))
            is_def = (stream_id == 0) or (cur_s == torch.cuda.default_stream(self.device))
            cap_stream = None if is_def else cur_s
        g_key = (bsz, p_len, n_new, stream_id)
        if can_cap and n_new > 1 and g_key in self._graph_cache:
            ent = self._graph_cache[g_key]
            sc = ent["static_cache"]
            # Reset StaticCache in-place (zeros buffers + cumulative_length=0) preserving CUDAGraph addresses (B09)
            if hasattr(sc, "reset"):
                sc.reset()
            pre_out = _call_backbone_pos_v80(
                self.backbone, prompt_ids, attention_mask=prompt_attn, position_ids=pre_pos_ids,
                cache_obj=sc, cache_position=pre_pos, use_cache=True,
            )
            h_pre = pre_out.last_hidden_state if hasattr(pre_out, "last_hidden_state") else pre_out[0]
            tok0 = chunked_greedy_argmax_step_v80(
                h_pre[:, -1, :], self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_tile_size
            )
            fin = (tok0 == eos_t) if use_eos else torch.zeros((bsz,), dtype=torch.bool, device=self.device)
            ent["s_out"].fill_(fill_v)
            ent["s_out"][:, 0].copy_(tok0)
            ent["s_ids"].copy_(tok0.unsqueeze(1))
            ent["s_pos"].fill_(p_len)
            ent["s_pos_ids"].copy_(s_pos_ids_init)
            ent["step_attn"].copy_(step_attn_init)
            ent["s_fin"].copy_(fin)
            ent["s_slot"].fill_(1)
            for _ in range(n_new - 1):
                ent["graph"].replay()
                self.graph_replays += 1
            return ent["s_out"].clone()

        def _dynamic_prefill_and_decode() -> Tensor:
            p_out = _call_backbone_pos_v80(
                self.backbone, prompt_ids, attention_mask=prompt_attn, position_ids=pre_pos_ids, use_cache=True
            )
            h_p, c_dyn = _extract_hidden_and_cache(p_out)
            if c_dyn is None:
                raise RuntimeError("HF backbone batched prefill with use_cache=True returned empty cache")
            t0 = chunked_greedy_argmax_step_v80(
                h_p[:, -1, :], self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_tile_size
            )
            g_buf = torch.full((bsz, n_new), fill_v, dtype=torch.int64, device=self.device)
            g_buf[:, 0] = t0
            if n_new == 1:
                return g_buf
            d_fin = (t0 == eos_t) if use_eos else torch.zeros((bsz,), dtype=torch.bool, device=self.device)
            d_ids = t0.unsqueeze(1)
            d_pos = torch.full((1,), p_len, dtype=torch.int64, device=self.device)
            d_pos_ids = s_pos_ids_init.clone()
            d_attn = step_attn_init.clone()
            d_ones = torch.ones((bsz, 1), dtype=torch.int64, device=self.device)
            for step_i in range(n_new - 1):
                d_attn.scatter_(1, d_pos.view(1, 1).expand(bsz, 1), d_ones)
                out_d = _call_backbone_pos_v80(
                    self.backbone, d_ids, attention_mask=d_attn[:, : p_len + step_i + 1],
                    position_ids=d_pos_ids, cache_obj=c_dyn, cache_position=d_pos, use_cache=True,
                )
                h_d, next_c = _extract_hidden_and_cache(out_d)
                if next_c is not None:
                    c_dyn = next_c
                nid = chunked_greedy_argmax_step_v80(
                    h_d[:, -1, :], self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_tile_size
                )
                if use_eos:
                    nid = torch.where(d_fin, eos_t, nid)
                    d_fin = d_fin | (nid == eos_t)
                g_buf[:, step_i + 1] = nid
                d_ids = nid.unsqueeze(1)
                d_pos = d_pos + 1
                d_pos_ids = d_pos_ids + 1
            return g_buf

        static_cache: Any = None
        if hasattr(self.model, "config"):
            try:
                if hasattr(self.model, "make_static_cache"):
                    static_cache = self.model.make_static_cache(max_cache_len=total_cap)
                else:
                    from transformers import StaticCache  # type: ignore[import-untyped]

                    static_cache = StaticCache(config=self.model.config, max_cache_len=total_cap)
            except Exception:
                static_cache = None
        if static_cache is None:
            return _dynamic_prefill_and_decode()

        allow_sync = not _is_fake_tensor(self.lm_weight)
        try:
            pre_out = _call_backbone_pos_v80(
                self.backbone, prompt_ids, attention_mask=prompt_attn, position_ids=pre_pos_ids,
                cache_obj=static_cache, cache_position=pre_pos, use_cache=True,
            )
            h_pre = pre_out.last_hidden_state if hasattr(pre_out, "last_hidden_state") else pre_out[0]
            # Detect backbones that silently ignore StaticCache (returned foreign cache or seq_len==0, B09/B10)
            ret_c = getattr(pre_out, "cache", getattr(pre_out, "past_key_values", None))
            if ret_c is not None and ret_c is not static_cache:
                raise RuntimeError("Backbone ignored StaticCache and returned a separate cache object")
            pre_seq = _read_static_cache_seq_len_v80(static_cache, allow_tensor_sync=allow_sync)
            if pre_seq is not None and pre_seq == 0:
                raise RuntimeError("Backbone left StaticCache unpopulated after prefill")
        except Exception:
            return _dynamic_prefill_and_decode()

        tok0 = chunked_greedy_argmax_step_v80(
            h_pre[:, -1, :], self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_tile_size
        )
        gen_buf = torch.full((bsz, n_new), fill_v, dtype=torch.int64, device=self.device)
        gen_buf[:, 0] = tok0
        if n_new == 1:
            return gen_buf

        state: dict[str, Any] = {"cache": static_cache}
        snap_fn, rest_fn = _make_cache_snapshot_restore_v80(state)
        fin = (tok0 == eos_t) if use_eos else torch.zeros((bsz,), dtype=torch.bool, device=self.device)
        s_ids = tok0.unsqueeze(1).clone()
        s_pos = torch.full((1,), p_len, dtype=torch.int64, device=self.device)
        s_pos_ids = s_pos_ids_init.clone()
        s_fin = fin.clone()
        s_slot = torch.ones((1,), dtype=torch.int64, device=self.device)
        s_out = gen_buf.clone()
        s_ones = torch.ones((bsz, 1), dtype=torch.int64, device=self.device)
        step_attn = step_attn_init.clone()

        def _decode_step_inplace(verify_cache: bool = False) -> None:
            prev_seq: int | None = None
            if verify_cache:
                prev_seq = _read_static_cache_seq_len_v80(state["cache"], allow_tensor_sync=allow_sync)
            step_attn.scatter_(1, s_pos.view(1, 1).expand(bsz, 1), s_ones)
            out = _call_backbone_pos_v80(
                self.backbone, s_ids, attention_mask=step_attn, position_ids=s_pos_ids,
                cache_obj=state["cache"], cache_position=s_pos, use_cache=True,
            )
            if verify_cache:
                ret_dc = getattr(out, "cache", getattr(out, "past_key_values", None))
                if ret_dc is not None and ret_dc is not state["cache"]:
                    raise RuntimeError("Backbone ignored StaticCache and returned a foreign cache during decode")
                cur_seq = _read_static_cache_seq_len_v80(state["cache"], allow_tensor_sync=allow_sync)
                if prev_seq is not None and cur_seq is not None and cur_seq <= prev_seq:
                    raise RuntimeError("Backbone failed to advance StaticCache sequence length during decode")
            h_s = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            nid = chunked_greedy_argmax_step_v80(
                h_s[:, -1, :], self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_tile_size
            )
            if use_eos:
                nid = torch.where(s_fin, eos_t, nid)
                s_fin.copy_(s_fin | (nid == eos_t))
            s_out.scatter_(1, s_slot.view(1, 1).expand(bsz, 1).clamp(0, n_new - 1), nid.unsqueeze(1))
            s_ids.copy_(nid.unsqueeze(1))
            s_pos.add_(1)
            s_pos_ids.add_(1)
            s_slot.add_(1)

        try:
            if can_cap:
                snap = snap_fn()
                _decode_step_inplace(verify_cache=True)
                s_ids.copy_(tok0.unsqueeze(1))
                s_pos.fill_(p_len)
                s_pos_ids.copy_(s_pos_ids_init)
                step_attn.copy_(step_attn_init)
                s_fin.copy_(fin)
                s_slot.fill_(1)
                s_out.copy_(gen_buf)
                rest_fn(snap)
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                pool = torch.cuda.graph_pool_handle()
                with torch.cuda.graph(graph, pool=pool, stream=cap_stream):
                    _decode_step_inplace(verify_cache=False)
                self.graph_captures += 1
                self._graph_cache[g_key] = {
                    "graph": graph, "pool": pool, "static_cache": static_cache,
                    "s_ids": s_ids, "s_pos": s_pos, "s_pos_ids": s_pos_ids,
                    "s_fin": s_fin, "s_slot": s_slot, "s_out": s_out, "step_attn": step_attn,
                }
                s_ids.copy_(tok0.unsqueeze(1))
                s_pos.fill_(p_len)
                s_pos_ids.copy_(s_pos_ids_init)
                step_attn.copy_(step_attn_init)
                s_fin.copy_(fin)
                s_slot.fill_(1)
                s_out.copy_(gen_buf)
                rest_fn(snap)
                for _ in range(n_new - 1):
                    graph.replay()
                    self.graph_replays += 1
                return s_out.clone()

            for step_i in range(n_new - 1):
                _decode_step_inplace(verify_cache=(step_i == 0))
            return s_out
        except Exception:
            # Decode-time StaticCache failure falls back cleanly to non-StaticCache dynamic path (B09)
            return _dynamic_prefill_and_decode()

    @torch.no_grad()
    def generate_batch_tensors(
        self,
        prompt_ids: Tensor,
        prompt_attn: Tensor,
        *,
        max_new_tokens: int,
    ) -> dict[str, Tensor]:
        """Pure-device batched rollout generation returning GPU tensors only (zero CPU staging/sync, B10)."""
        gen_ids = self._generate_chunk_ids(prompt_ids, prompt_attn, max_new_tokens=max_new_tokens)
        if self.eos_id is not None:
            is_eos = gen_ids == int(self.eos_id)
            prior_eos = torch.cumsum(is_eos.to(torch.int64), dim=1) - is_eos.to(torch.int64)
            comp_mask = (prior_eos == 0).to(torch.float32)
        else:
            comp_mask = torch.ones_like(gen_ids, dtype=torch.float32)
        bsz, p_len = int(prompt_ids.shape[0]), int(prompt_ids.shape[1])
        full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
        full_attn = torch.cat([prompt_attn, (comp_mask > 0.0).to(torch.int64)], dim=1)
        full_comp = torch.cat(
            [torch.zeros((bsz, p_len), dtype=torch.float32, device=prompt_ids.device), comp_mask], dim=1
        )
        return {
            "generated_ids": gen_ids,
            "input_ids": full_ids[:, :-1].contiguous(),
            "target_ids": full_ids[:, 1:].contiguous(),
            "completion_mask": full_comp[:, 1:].contiguous(),
            "attention_mask": full_attn[:, :-1].contiguous(),
        }

    @torch.no_grad()
    def generate_batch_rollouts(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        batch_size: int = 8,
        preserve_order: bool = False,
        merge_single_batch: bool = False,
        decode_texts: bool = True,
    ) -> dict[str, Any]:
        """Generate batched greedy rollouts returning prompt+completion tensors & decoded texts."""
        if not prompts:
            raise ValueError("prompts must be non-empty")
        enc = self._encode_prompts(prompts)
        bsz = max(1, int(batch_size))
        n_tot = len(enc)
        gen_lists: list[list[int]] = [[] for _ in range(n_tot)]
        decoded: list[str] = ["" for _ in range(n_tot)]
        rollout_batches: list[dict[str, Tensor]] = []
        chunk_orig_idxs: list[list[int]] = []
        chunks: list[list[int]] = []
        if hasattr(self.model, "forward_hidden"):
            by_len: dict[int, list[int]] = {}
            for i, s in enumerate(enc):
                by_len.setdefault(len(s), []).append(i)
            for l_key in sorted(by_len):
                grp = by_len[l_key]
                for st in range(0, len(grp), bsz):
                    chunks.append(grp[st : min(len(grp), st + bsz)])
        else:
            order = list(range(n_tot)) if preserve_order else sorted(range(n_tot), key=lambda i: len(enc[i]))
            for st in range(0, n_tot, bsz):
                chunks.append(order[st : min(n_tot, st + bsz)])

        for idxs in chunks:
            sub_seqs = [enc[i] for i in idxs]
            if hasattr(self.model, "forward_hidden"):
                p_len = len(sub_seqs[0])
                p_ids = torch.tensor(sub_seqs, dtype=torch.int64, device=self.device)
                p_attn = torch.ones((len(idxs), p_len), dtype=torch.int64, device=self.device)
            else:
                p_ids, p_attn, p_len = self._left_pad_bucket(sub_seqs)
            tb = self.generate_batch_tensors(p_ids, p_attn, max_new_tokens=max_new_tokens)
            chunk_orig_idxs.append(list(idxs))
            rollout_batches.append(
                {
                    "input_ids": tb["input_ids"],
                    "target_ids": tb["target_ids"],
                    "completion_mask": tb["completion_mask"],
                    "attention_mask": tb["attention_mask"],
                }
            )
            if decode_texts:
                rows_host = tb["generated_ids"].detach().cpu().tolist()
                for row_j, orig_idx in enumerate(idxs):
                    gen_lists[orig_idx] = [int(t) for t in rows_host[row_j]]
                    decoded[orig_idx] = strip_eos_and_decode_v80(self.tokenizer, gen_lists[orig_idx])

        if merge_single_batch and len(rollout_batches) > 1:
            max_t = max(int(b["input_ids"].shape[1]) for b in rollout_batches)
            m_in = torch.full((n_tot, max_t), self.pad_id, dtype=torch.int64, device=self.device)
            m_tg = torch.full((n_tot, max_t), self.pad_id, dtype=torch.int64, device=self.device)
            m_cm = torch.zeros((n_tot, max_t), dtype=torch.float32, device=self.device)
            m_at = torch.zeros((n_tot, max_t), dtype=torch.int64, device=self.device)
            for idxs, b in zip(chunk_orig_idxs, rollout_batches, strict=True):
                t_c = int(b["input_ids"].shape[1])
                idx_t = torch.tensor(idxs, dtype=torch.int64, device=self.device)
                m_in[idx_t, :t_c] = b["input_ids"]
                m_tg[idx_t, :t_c] = b["target_ids"]
                m_cm[idx_t, :t_c] = b["completion_mask"]
                m_at[idx_t, :t_c] = b["attention_mask"]
            rollout_batches = [
                {"input_ids": m_in, "target_ids": m_tg, "completion_mask": m_cm, "attention_mask": m_at}
            ]

        return {
            "generated_ids": gen_lists,
            "decoded_texts": decoded,
            "rollout_batches": rollout_batches,
            "graph_captures": int(self.graph_captures),
            "graph_replays": int(self.graph_replays),
        }


@torch.no_grad()
def verify_batched_vs_scalar_greedy_parity_v80(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 8,
    vocab_tile_size: int = 4096,
    device: torch.device,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Certify exact parity between batched static-bucket decode and scalar greedy decode (Astra §12.2)."""
    dec = BatchedStaticRolloutDecoderV80(
        model, tokenizer, device=device, vocab_tile_size=vocab_tile_size, use_cuda_graph=False
    )
    batched = dec.generate_batch_rollouts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    scalar = [
        greedy_decode_zero_mv_v80(
            model, tokenizer, p, max_new_tokens=max_new_tokens, vocab_chunk_size=vocab_tile_size, device=device
        )
        for p in prompts
    ]
    mismatches = sum(1 for a, b in zip(batched["decoded_texts"], scalar, strict=True) if a != b)
    return {
        "exact_match": mismatches == 0,
        "n_prompts": len(prompts),
        "n_mismatches": int(mismatches),
    }


def eval_tasks_batched_stage1b_v80(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int,
    vocab_tile_size: int,
    device: torch.device,
    batch_size: int = 8,
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None = None,
) -> tuple[list[bool], list[bool], list[str], list[dict[str, Any]]]:
    """Batched static-bucket greedy decode + isolated sandbox verification on dev tasks."""
    eval_fn = sandbox_eval_fn if sandbox_eval_fn is not None else _default_sandbox_eval_v80
    prompts = [format_dev_task_prompt_v80(t)[0] for t in tasks]
    dec = BatchedStaticRolloutDecoderV80(model, tokenizer, device=device, vocab_tile_size=vocab_tile_size)
    gen = dec.generate_batch_rollouts(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    passed: list[bool] = []
    syn_ok: list[bool] = []
    texts: list[str] = list(gen["decoded_texts"])
    verified_recs: list[dict[str, Any]] = []
    for task, hdr, txt in zip(tasks, prompts, texts, strict=True):
        ok_p, ok_s, full_code = eval_fn(hdr, txt, task)
        passed.append(bool(ok_p))
        syn_ok.append(bool(ok_s))
        if ok_p:
            body = extract_completion_body_for_prompt_v80(hdr, full_code)
            verified_recs.append({"ref_task": dict(task), "prompt_header": hdr, "body": body, "full_code": full_code})
    return passed, syn_ok, texts, verified_recs
