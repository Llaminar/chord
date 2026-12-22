# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Offline FakeCUDA-pure PyTorch fallback decode, scoring, and synthetic fixtures."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@torch.no_grad()
def chunked_argmax_from_hidden_v80(
    hidden: Tensor,
    lm_head_weight: Tensor,
    *,
    vocab_chunk_size: int = 4096,
) -> Tensor:
    """Pure-GPU chunked greedy argmax preserving FP64 precision when inputs are FP64 (`P2.2`)."""
    if vocab_chunk_size < 1:
        raise ValueError(f"vocab_chunk_size must be >= 1, got {vocab_chunk_size}")
    v_size = int(lm_head_weight.shape[0])
    b_size = int(hidden.shape[0])
    dev = hidden.device
    is_f64 = (hidden.dtype == torch.float64) or (lm_head_weight.dtype == torch.float64)
    acc_dt = torch.float64 if is_f64 else torch.float32
    h_f = hidden.to(dtype=lm_head_weight.dtype)
    best_vals = torch.full((b_size,), float("-inf"), dtype=acc_dt, device=dev)
    best_ids = torch.zeros((b_size,), dtype=torch.int64, device=dev)
    for start in range(0, v_size, int(vocab_chunk_size)):
        end = min(v_size, start + int(vocab_chunk_size))
        logits_c = F.linear(h_f, lm_head_weight[start:end]).to(dtype=acc_dt)
        chunk_vals, chunk_rel = logits_c.max(dim=-1)
        better = chunk_vals > best_vals
        best_vals = torch.where(better, chunk_vals, best_vals)
        best_ids = torch.where(better, chunk_rel.to(dtype=torch.int64) + int(start), best_ids)
    return best_ids


@torch.no_grad()
def chunked_token_logprobs_v80(
    hidden: Tensor,
    lm_head_weight: Tensor,
    target_ids: Tensor,
    *,
    vocab_chunk_size: int = 4096,
) -> Tensor:
    """Pure-GPU exact FP64 target log-probabilities ``log softmax(h @ W^T)[target]`` via online LSE."""
    if vocab_chunk_size < 1:
        raise ValueError(f"vocab_chunk_size must be >= 1, got {vocab_chunk_size}")
    v_size = int(lm_head_weight.shape[0])
    lead_shape = hidden.shape[:-1]
    h_flat = hidden.reshape(-1, int(hidden.shape[-1])).to(dtype=lm_head_weight.dtype)
    t_flat = target_ids.reshape(-1).to(dtype=torch.int64)
    n_tok = int(h_flat.shape[0])
    dev = hidden.device

    max_l = torch.full((n_tok,), float("-inf"), dtype=torch.float64, device=dev)
    sum_exp = torch.zeros((n_tok,), dtype=torch.float64, device=dev)
    target_logit = torch.zeros((n_tok,), dtype=torch.float64, device=dev)

    for start in range(0, v_size, int(vocab_chunk_size)):
        end = min(v_size, start + int(vocab_chunk_size))
        logits_c = F.linear(h_flat, lm_head_weight[start:end]).to(dtype=torch.float64)
        c_max = logits_c.max(dim=-1).values
        new_max = torch.maximum(max_l, c_max)
        sum_exp = sum_exp * torch.exp(max_l - new_max) + torch.exp(logits_c - new_max.unsqueeze(-1)).sum(dim=-1)
        max_l = new_max
        in_chunk = (t_flat >= int(start)) & (t_flat < int(end))
        rel_idx = torch.clamp(t_flat - int(start), min=0, max=end - start - 1)
        gathered = logits_c.gather(dim=-1, index=rel_idx.unsqueeze(-1)).squeeze(-1)
        target_logit = torch.where(in_chunk, gathered, target_logit)

    lse = max_l + torch.log(sum_exp)
    return (target_logit - lse).reshape(lead_shape)


def _model_hidden_and_head_v80(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if hasattr(model, "forward_hidden") and hasattr(model, "lm_head"):
        return model.forward_hidden(input_ids, attention_mask=attention_mask), model.lm_head.weight, None
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    return None, None, (out.logits if hasattr(out, "logits") else out)


@torch.no_grad()
def generate_batched_fallback_v80(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    max_new_tokens: int,
    cache_factory: Callable[[int, torch.device, torch.dtype], Any] | None = None,
    eos_token_id: int | Sequence[int] | None = None,
    pad_token_id: int = 0,
    vocab_chunk_size: int = 4096,
    early_stop_check_every: int = 8,
) -> dict[str, Any]:
    """Pure-PyTorch offline fallback matching ``dense_bridge_decode.generate_batched_v80`` (#1709)."""
    del cache_factory
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    b_size = int(input_ids.shape[0])
    dev = input_ids.device
    cur_ids = input_ids
    cur_mask = (
        attention_mask.to(dtype=torch.int64, device=dev)
        if attention_mask is not None
        else torch.ones_like(input_ids, dtype=torch.int64)
    )
    eos_ids: tuple[int, ...]
    if eos_token_id is None:
        eos_ids = ()
    elif isinstance(eos_token_id, int):
        eos_ids = (int(eos_token_id),)
    else:
        eos_ids = tuple(int(x) for x in eos_token_id)

    finished = torch.zeros((b_size,), dtype=torch.bool, device=dev)
    gen_lengths = torch.zeros((b_size,), dtype=torch.int64, device=dev)
    pad_vec = torch.full((b_size,), int(pad_token_id), dtype=torch.int64, device=dev)
    one_mask = torch.ones((b_size, 1), dtype=torch.int64, device=dev)
    gen_steps: list[Tensor] = []

    t_prefill0 = time.perf_counter()
    prefill_ms = 0.0
    t_decode0 = t_prefill0
    from torch._subclasses.fake_tensor import FakeTensor

    is_fake = isinstance(input_ids, FakeTensor)
    for step in range(int(max_new_tokens)):
        hidden, head_w, logits = _model_hidden_and_head_v80(model, cur_ids, cur_mask)
        if hidden is not None and head_w is not None:
            next_tok = chunked_argmax_from_hidden_v80(hidden[:, -1, :], head_w, vocab_chunk_size=vocab_chunk_size)
        else:
            if logits is None:
                raise RuntimeError("Model forward returned neither hidden states nor logits")
            next_tok = logits[:, -1, :].argmax(dim=-1).to(dtype=torch.int64)
        if step == 0:
            t_decode0 = time.perf_counter()
            prefill_ms = max(1.0e-6, (t_decode0 - t_prefill0) * 1000.0)
        emitted = torch.where(finished, pad_vec, next_tok)
        gen_steps.append(emitted.unsqueeze(1))
        gen_lengths = gen_lengths + (~finished).to(dtype=torch.int64)
        if eos_ids:
            hit_eos = torch.zeros((b_size,), dtype=torch.bool, device=dev)
            for eid in eos_ids:
                hit_eos = hit_eos | (emitted == int(eid))
            finished = finished | hit_eos
        cur_ids = torch.cat([cur_ids, emitted.unsqueeze(1)], dim=1)
        cur_mask = torch.cat([cur_mask, one_mask], dim=1)
        if (not is_fake) and eos_ids and ((step + 1) % max(1, int(early_stop_check_every)) == 0):
            if bool(finished.all().item()):
                break

    decode_ms = max(1.0e-6, (time.perf_counter() - t_decode0) * 1000.0)
    generated_ids = torch.cat(gen_steps, dim=1)
    peak_vram = (
        float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
        if (not is_fake and dev.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )
    wrapper = getattr(model, "_chord_bridge_wrapper", None)
    state_vram_gib = 0.0
    if wrapper is not None and hasattr(wrapper, "state_memory_bytes"):
        raw_mem = wrapper.state_memory_bytes(b_size)
        mem_b = int(raw_mem["total_bytes"]) if isinstance(raw_mem, dict) else int(raw_mem)
        state_vram_gib = float(mem_b) / float(1024**3)
    return {
        "generated_ids": generated_ids,
        "full_ids": cur_ids,
        "gen_lengths": gen_lengths,
        "prefill_ms": float(prefill_ms),
        "decode_ms": float(decode_ms),
        "decode_tok_per_s": float(int(generated_ids.numel())) / (decode_ms / 1000.0),
        "peak_vram_gib": peak_vram,
        "state_vram_gib": state_vram_gib,
        "is_transpiled_chord": bool(wrapper is not None),
    }


@torch.no_grad()
def score_choices_fallback_v80(
    model: nn.Module,
    prompt_ids: Tensor,
    choice_ids_list: Sequence[Sequence[Tensor | Sequence[int]]],
    *,
    attention_mask: Tensor | None = None,
    pad_token_id: int = 0,
    vocab_chunk_size: int = 4096,
    length_normalize: bool = False,
) -> Tensor:
    """Pure-GPU offline fallback matching ``dense_bridge_decode.score_choices_batched_v80`` (#1709)."""
    b_size = int(prompt_ids.shape[0])
    if len(choice_ids_list) != b_size or b_size < 1:
        raise ValueError(f"choice_ids_list length {len(choice_ids_list)} != batch size {b_size}")
    num_choices = len(choice_ids_list[0])
    if num_choices < 1 or any(len(row) != num_choices for row in choice_ids_list):
        raise ValueError("All prompts in a batch must have the same non-zero number of choices K")

    dev = prompt_ids.device
    p_mask = (
        attention_mask.to(dtype=torch.int64, device=dev)
        if attention_mask is not None
        else torch.ones_like(prompt_ids, dtype=torch.int64)
    )
    norm_choices: list[list[Tensor]] = []
    max_choice_len = 0
    for row in choice_ids_list:
        row_t: list[Tensor] = []
        for ch in row:
            ch_t = (
                ch.to(dtype=torch.int64, device=dev)
                if isinstance(ch, Tensor)
                else torch.tensor([int(x) for x in ch], dtype=torch.int64).to(device=dev)
            )
            if ch_t.ndim != 1 or int(ch_t.shape[0]) < 1:
                raise ValueError("Each choice token sequence must be 1D and non-empty")
            max_choice_len = max(max_choice_len, int(ch_t.shape[0]))
            row_t.append(ch_t)
        norm_choices.append(row_t)

    if max_choice_len == 1:
        hidden, head_w, logits = _model_hidden_and_head_v80(model, prompt_ids, p_mask)
        target_mat = torch.stack([torch.cat(row, dim=0) for row in norm_choices], dim=0)
        if hidden is not None and head_w is not None:
            h_exp = hidden[:, -1:, :].expand(b_size, num_choices, int(hidden.shape[-1]))
            return chunked_token_logprobs_v80(h_exp, head_w, target_mat, vocab_chunk_size=vocab_chunk_size)
        if logits is None:
            raise RuntimeError("Model forward returned neither hidden states nor logits")
        return F.log_softmax(logits[:, -1, :].to(dtype=torch.float64), dim=-1).gather(dim=-1, index=target_mat)

    t_in = int(prompt_ids.shape[1])
    scores_cols: list[Tensor] = []
    for k_idx in range(num_choices):
        max_k = max(int(norm_choices[b][k_idx].shape[0]) for b in range(b_size))
        c_rows, m_rows = [], []
        for b in range(b_size):
            ch_t = norm_choices[b][k_idx]
            pad_n = max_k - int(ch_t.shape[0])
            if pad_n > 0:
                pad_tok = torch.full((pad_n,), int(pad_token_id), dtype=torch.int64, device=dev)
                ones_m = torch.ones((int(ch_t.shape[0]),), dtype=torch.int64, device=dev)
                zeros_m = torch.zeros((pad_n,), dtype=torch.int64, device=dev)
                c_rows.append(torch.cat([ch_t, pad_tok]))
                m_rows.append(torch.cat([ones_m, zeros_m]))
            else:
                c_rows.append(ch_t)
                m_rows.append(torch.ones((max_k,), dtype=torch.int64, device=dev))
        c_mat, cm_mat = torch.stack(c_rows, dim=0), torch.stack(m_rows, dim=0)
        hidden, head_w, logits = _model_hidden_and_head_v80(
            model, torch.cat([prompt_ids, c_mat], dim=1), torch.cat([p_mask, cm_mat], dim=1)
        )
        if hidden is not None and head_w is not None:
            tok_lp = chunked_token_logprobs_v80(
                hidden[:, t_in - 1 : t_in - 1 + max_k, :], head_w, c_mat, vocab_chunk_size=vocab_chunk_size
            )
        else:
            if logits is None:
                raise RuntimeError("Model forward returned neither hidden states nor logits")
            step_lp = F.log_softmax(logits[:, t_in - 1 : t_in - 1 + max_k, :].to(dtype=torch.float64), dim=-1)
            tok_lp = step_lp.gather(dim=-1, index=c_mat.unsqueeze(-1)).squeeze(-1)
        valid_f = cm_mat.to(dtype=torch.float64)
        sum_lp = (tok_lp * valid_f).sum(dim=-1)
        scores_cols.append(sum_lp / valid_f.sum(dim=-1).clamp(min=1.0) if length_normalize else sum_lp)
    return torch.stack(scores_cols, dim=-1)


class _SyntheticTranspileWrapperV80:
    """Context manager tagging a synthetic model with active bridge arm config for offline smoke tests."""

    def __init__(self, model: nn.Module, *, config: Any) -> None:
        self.model = model
        self.config = config
        self._prev_wrapper: Any = None
        self._active = False

    def __enter__(self) -> _SyntheticTranspileWrapperV80:
        self._prev_wrapper = getattr(self.model, "_chord_bridge_wrapper", None)
        self.model._chord_bridge_wrapper = self
        self._active = True
        return self

    def restore(self) -> None:
        if self._active:
            if self._prev_wrapper is None:
                if hasattr(self.model, "_chord_bridge_wrapper"):
                    delattr(self.model, "_chord_bridge_wrapper")
            else:
                self.model._chord_bridge_wrapper = self._prev_wrapper
            self._active = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()

    def state_memory_bytes(self, batch_size: int = 1) -> int:
        return int(batch_size) * int(self.config.local_window + self.config.sink_len) * 64


def transpile_synthetic_fallback_v80(
    model: nn.Module,
    *,
    config: Any,
) -> _SyntheticTranspileWrapperV80:
    """Offline synthetic transpile context manager (NEVER permitted on ``--live-hf``)."""
    return _SyntheticTranspileWrapperV80(model, config=config)


class SyntheticByteTokenizerV80:
    """Deterministic UTF-8 byte tokenizer (260 tokens: 0=PAD, 1=EOS, 2=BOS, 3=UNK, 4..259=bytes)."""

    pad_token_id: int = 0
    eos_token_id: int = 1
    bos_token_id: int = 2
    unk_token_id: int = 3
    vocab_size: int = 260

    def __init__(self) -> None:
        self.all_special_ids: list[int] = [0, 1, 2, 3]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [4 + b for b in str(text).encode("utf-8")]
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if skip_special_tokens and tid < 4:
                continue
            if 4 <= tid <= 259:
                raw.append(tid - 4)
        return raw.decode("utf-8", errors="replace")


class MiniPureLinearLmV80(nn.Module):
    """Minimal FakeCUDA-pure LM (embedding + single linear layer + lm_head) for 4-dtype audits & tests."""

    def __init__(
        self,
        vocab_size: int = 260,
        d_model: int = 32,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        kw: dict[str, Any] = {}
        if device is not None:
            kw["device"] = device
        if dtype is not None:
            kw["dtype"] = dtype
        self.embed = nn.Embedding(self.vocab_size, self.d_model, **kw)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False, **kw)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False, **kw)

    def forward_hidden(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        x = self.embed(input_ids)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        return F.silu(self.proj(x))

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        return self.lm_head(self.forward_hidden(input_ids, attention_mask=attention_mask))
