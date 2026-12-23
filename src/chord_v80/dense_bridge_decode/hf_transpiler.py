# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Direct ``Qwen2Attention.forward`` transpiler replacing dense softmax with incremental Minimax Dyadic Bridge."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import threading
import types
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.attention_anatomy.operator_decomp import (
    GqaAttnLayerRefV80,
    discover_gqa_attention_layers_v80,
)
from chord_v80.dense_bridge_decode.cache import IncrementalDyadicBridgeCacheV80
from chord_v80.dense_bridge_decode.config import (
    BridgeDecodeConfigV80,
    estimate_state_memory_bytes_v80,
    resolve_default_cross_dtype_v80,
)
from chord_v80.dense_bridge_decode.frontier_ops import run_incremental_bridge_attn_v80
from chord_v80.dense_bridge_decode.triton_decode_kernels import clear_decode_cuda_graph_cache_v80
from chord_v80.dense_bridge_decode.triton_rope_append_ops import (
    apply_rotary_half_fp32_v80,
    triton_fused_rope_append_kv_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "TranspiledQwen2ChordWrapperV80",
    "transpile_qwen2_to_chord_bridge_v80",
]


def _broadcast_rope_v80(cos: Tensor, sin: Tensor, target_dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Normalize HF 2D/3D/4D RoPE ``(cos, sin)`` to 4D ``[B|1, 1, T, D]`` matching ``[B, H, T, D]``."""
    if cos.ndim == 2:
        cos_4d, sin_4d = cos[None, None, :, :], sin[None, None, :, :]
    elif cos.ndim == 3:
        cos_4d, sin_4d = cos[:, None, :, :], sin[:, None, :, :]
    else:
        cos_4d, sin_4d = cos, sin
    return cos_4d.to(target_dtype), sin_4d.to(target_dtype)


def _rope_from_positions_v80(
    pos_ids: Tensor,
    head_dim: int,
    *,
    rope_theta: float,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Compute exact Neox/Qwen2.5 half-split RoPE ``(cos, sin)`` for arbitrary 2D ``[B, T]`` ``pos_ids``."""
    dev = pos_ids.device
    half = head_dim // 2
    idx = torch.arange(0, half, device=dev, dtype=torch.float32)
    inv_freq = 1.0 / (float(rope_theta) ** (2.0 * idx / float(head_dim)))
    freqs = pos_ids.to(torch.float32).unsqueeze(-1) * inv_freq.reshape(1, 1, half)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[:, None, :, :].to(dtype), emb.sin()[:, None, :, :].to(dtype)


def _normalize_device_key_v80(dev: torch.device) -> tuple[str, int]:
    """Normalize implicit ``cuda`` to ``('cuda', current_device)`` so ``cuda`` and ``cuda:0`` share 1 cache key."""
    if dev.type == "cuda":
        idx = (
            int(dev.index)
            if dev.index is not None
            else (
                int(torch.cuda.current_device())
                if (not _is_fake_mode_active() and torch.cuda.is_available())
                else 0
            )
        )
        return ("cuda", idx)
    return (dev.type, -1 if dev.index is None else int(dev.index))


def _chunk_host_counts_v80(mask: Tensor | None, batch_size: int, seq_len: int, chunk_size: int) -> list[list[int]]:
    """Compute per-chunk valid counts ``[n_chunks, B]`` using at most ONE single GPU->CPU ``.tolist()`` sync!"""
    ranges = [(c0, min(seq_len, c0 + chunk_size)) for c0 in range(0, seq_len, chunk_size)]
    if mask is None or _is_fake_mode_active():
        return [[c1 - c0] * batch_size for c0, c1 in ranges]
    m_i64 = mask.to(torch.int64)
    c_mat = torch.stack([m_i64[:, c0:c1].sum(dim=1) for c0, c1 in ranges], dim=0)
    return [[int(v) for v in row] for row in c_mat.detach().to("cpu").tolist()]


def _prepare_prompt_mask_v80(
    attention_mask: Tensor | None, b_sz: int, t_in: int, dev: torch.device, *, validate_nonzero: bool = True
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    if attention_mask is not None:
        m = attention_mask.to(device=dev, dtype=torch.int64)
        row_sums = m.sum(dim=1)
        if validate_nonzero and (not _is_fake_mode_active()) and bool((row_sums <= 0).any().item()):
            raise ValueError("attention_mask row has zero valid tokens")
        ar = torch.arange(t_in, device=dev, dtype=torch.int64).unsqueeze(0)
        last_idx = torch.where(m > 0, ar, torch.full_like(ar, -1)).amax(dim=1).clamp_min(0)
        return m, (m.cumsum(dim=1) - 1).clamp_min(0), row_sums, m.to(torch.bool), last_idx
    m = torch.ones((b_sz, t_in), device=dev, dtype=torch.int64)
    pos = torch.arange(t_in, device=dev, dtype=torch.int64).unsqueeze(0).expand(b_sz, t_in)
    return m, pos, torch.full((b_sz,), t_in, device=dev, dtype=torch.int64), None, None


def _gather_last_valid_v80(
    cur: Tensor | None, acc: Tensor | None, last_idx: Tensor, c0: int, c1: int
) -> Tensor | None:
    if cur is None:
        return acc
    b_sz, d_out = int(cur.size(0)), int(cur.size(-1))
    in_c = (last_idx >= c0) & (last_idx < c1)
    loc = (last_idx - c0).clamp(0, max(0, c1 - c0 - 1)).view(b_sz, 1, 1).expand(b_sz, 1, d_out)
    picked = cur.gather(1, loc)
    if acc is None:
        return torch.where(in_c.view(b_sz, 1, 1), picked, torch.zeros_like(picked))
    return torch.where(in_c.view(b_sz, 1, 1), picked, acc)


def _resolve_prefill_chunk_size_v80(prefill_chunk_size: int | None, wrapper: Any, default_len: int) -> int:
    """Resolve effective prefill chunk size (defaults to ``wrapper.config.prefill_chunk_size`` on Chord)."""
    if prefill_chunk_size is not None:
        cs = int(prefill_chunk_size)
        if cs < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")
        return cs
    if wrapper is not None:
        return max(1, int(wrapper.config.prefill_chunk_size))
    return max(1, int(default_len))


class TranspiledQwen2ChordWrapperV80:
    """In-place attention transpiler replacing every ``self_attn.forward`` with ``O(log T)`` Minimax Dyadic Bridge.

    Dense softmax NEVER executes while transpiled. Supports context-manager scoping and exact ``restore()``.
    """

    def __init__(self, model: nn.Module, config: BridgeDecodeConfigV80) -> None:
        config.validate()
        if getattr(model, "_chord_bridge_wrapper", None) is not None:
            raise ValueError("Model is already transpiled with TranspiledQwen2ChordWrapperV80")
        inner = getattr(model, "model", model)
        inner_cfg = getattr(inner, "config", getattr(model, "config", None))
        raw_layer_types = getattr(inner_cfg, "layer_types", None)
        use_sw = bool(getattr(inner_cfg, "use_sliding_window", False))
        has_sw = isinstance(raw_layer_types, (list, tuple)) and any(
            str(lt) == "sliding_attention" for lt in raw_layer_types
        )
        if use_sw or has_sw:
            raise ValueError("Transpiled Chord bridge does not support sliding_window attention layers")
        self.model = model
        self.config = config
        self.layer_refs: list[GqaAttnLayerRefV80] = discover_gqa_attention_layers_v80(model)
        self.n_layers = len(self.layer_refs)
        self.num_q_heads = self.layer_refs[0].num_q_heads
        self.num_kv_heads = self.layer_refs[0].num_kv_heads
        self.head_dim = self.layer_refs[0].head_dim
        rot_emb = getattr(inner, "rotary_emb", None)
        raw_inv = getattr(rot_emb, "inv_freq", None)
        self.rope_inv_freq: Tensor | None = raw_inv if isinstance(raw_inv, Tensor) else None
        raw_prf = getattr(inner_cfg, "partial_rotary_factor", None)
        self.partial_rotary_factor: float | None = float(raw_prf) if raw_prf is not None else None
        self._orig_forwards: list[Any] = []
        self._orig_backbone_forward: Any | None = None
        self._ephemeral_valid_mask: Tensor | None = None
        self._reusable_lock = threading.Lock()
        self._reusable_cache: IncrementalDyadicBridgeCacheV80 | None = None
        self._reusable_cache_key: tuple[int, int, tuple[str, int], torch.dtype] | None = None
        self._reusable_in_use: bool = False
        self._reusable_last_stream_id: int | None = None
        self._reusable_last_event: Any | None = None
        self._reusable_needs_sync: bool = False
        self._installed = False
        self._install()

    def _default_device_dtype(self) -> tuple[torch.device, torch.dtype]:
        w = self.layer_refs[0].q_proj.weight
        return w.device, w.dtype

    def allocate_cache(
        self, batch_size: int = 1, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> IncrementalDyadicBridgeCacheV80:
        """Allocate a static reusable ``IncrementalDyadicBridgeCacheV80`` for this model."""
        def_dev, def_dt = self._default_device_dtype()
        dev, dt = (def_dev if device is None else torch.device(device)), (def_dt if dtype is None else dtype)
        return IncrementalDyadicBridgeCacheV80(
            n_layers=self.n_layers, batch_size=int(batch_size), num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim, config=self.config, device=dev, kv_dtype=dt,
            rope_theta=self.layer_refs[0].rope_theta, rope_inv_freq=self.rope_inv_freq,
            partial_rotary_factor=self.partial_rotary_factor,
        )

    def _release_reusable_cache_unlocked(self) -> None:
        prev = self._reusable_cache
        self._reusable_cache = self._reusable_cache_key = None
        self._reusable_last_stream_id = self._reusable_last_event = None
        self._reusable_needs_sync = False
        if prev is None:
            return
        clear_decode_cuda_graph_cache_v80()
        dev = prev.device
        del prev
        gc.collect()
        if (not _is_fake_mode_active()) and dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def release_reusable_cache(self) -> None:
        """Drop reusable static cache & clear decode CUDA graphs + private pools before reallocating/restoring."""
        with self._reusable_lock:
            if self._reusable_in_use:
                raise RuntimeError("Cannot release reusable cache while another generation/scoring call owns it")
            self._release_reusable_cache_unlocked()

    def _claim_reusable_ownership_v80(self) -> None:
        with self._reusable_lock:
            if not self._installed:
                raise RuntimeError("TranspiledQwen2ChordWrapperV80 has been restored")
            if self._reusable_in_use:
                raise RuntimeError("TranspiledQwen2ChordWrapperV80 reusable cache is already in use (overlapping call)")
            self._reusable_in_use = True

    def _acquire_reusable_cache_unlocked(
        self, b_sz: int, dev: torch.device, dt: torch.dtype
    ) -> IncrementalDyadicBridgeCacheV80:
        key = (b_sz, int(self.config.max_seq_len), _normalize_device_key_v80(dev), dt)
        with torch.inference_mode(False), torch.no_grad():
            if self._reusable_cache is not None and self._reusable_cache_key == key:
                if dev.type == "cuda" and torch.cuda.is_available():
                    if self._reusable_needs_sync:
                        torch.cuda.synchronize(dev)
                        self._reusable_needs_sync = False
                    else:
                        cur_s = torch.cuda.current_stream(device=dev)
                        sid = int(getattr(cur_s, "cuda_stream", 0))
                        if self._reusable_last_event is not None and self._reusable_last_stream_id != sid:
                            cur_s.wait_event(self._reusable_last_event)
                self._reusable_cache.reset()
                return self._reusable_cache
            self._release_reusable_cache_unlocked()
            cache = self.allocate_cache(batch_size=b_sz, device=dev, dtype=dt)
            self._reusable_cache = cache
            self._reusable_cache_key = key
            return cache

    def _finish_reusable_use_v80(self, dev: torch.device, acquired: bool) -> None:
        sid: int | None = None
        ev: Any | None = None
        needs_sync = False
        try:
            if acquired and dev.type == "cuda" and torch.cuda.is_available():
                cur_s = torch.cuda.current_stream(device=dev)
                sid = int(getattr(cur_s, "cuda_stream", 0))
                rec_ev = torch.cuda.Event()
                rec_ev.record(cur_s)
                ev = rec_ev
        except Exception:
            sid, ev, needs_sync = None, None, True
            raise
        finally:
            with self._reusable_lock:
                if acquired:
                    self._reusable_last_stream_id, self._reusable_last_event = sid, ev
                    self._reusable_needs_sync = needs_sync
                self._reusable_in_use = False

    def acquire_reusable_cache_v80(
        self, batch_size: int = 1, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> IncrementalDyadicBridgeCacheV80:
        """Acquire & reset persistent per-wrapper cache (non-deadlocking atomic ownership + stream handoff)."""
        def_dev, def_dt = self._default_device_dtype()
        dev = def_dev if device is None else torch.device(device)
        dt, b_sz = (def_dt if dtype is None else dtype), int(batch_size)
        if _is_fake_mode_active():
            return self.allocate_cache(batch_size=b_sz, device=dev, dtype=dt)
        self._claim_reusable_ownership_v80()
        acquired = False
        try:
            cache = self._acquire_reusable_cache_unlocked(b_sz, dev, dt)
            acquired = True
            return cache
        finally:
            self._finish_reusable_use_v80(dev, acquired)

    @contextlib.contextmanager
    def borrow_reusable_cache_v80(
        self, batch_size: int = 1, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> Iterator[IncrementalDyadicBridgeCacheV80]:
        """Atomically borrow reusable cache with exception-safe cross-stream handoff & overlap rejection."""
        def_dev, def_dt = self._default_device_dtype()
        dev = def_dev if device is None else torch.device(device)
        dt, b_sz = (def_dt if dtype is None else dtype), int(batch_size)
        if _is_fake_mode_active():
            yield self.allocate_cache(batch_size=b_sz, device=dev, dtype=dt)
            return
        self._claim_reusable_ownership_v80()
        acquired = False
        try:
            cache = self._acquire_reusable_cache_unlocked(b_sz, dev, dt)
            acquired = True
            yield cache
        finally:
            self._finish_reusable_use_v80(dev, acquired)

    @contextlib.contextmanager
    def reserve_external_cache_slot_v80(self) -> Iterator[None]:
        """Atomically guard factory-backed generation & release reusable cache BEFORE allocating external cache."""
        if _is_fake_mode_active():
            yield
            return
        self._claim_reusable_ownership_v80()
        try:
            self._release_reusable_cache_unlocked()
            yield
        finally:
            with self._reusable_lock:
                self._reusable_in_use = False

    def state_memory_bytes(self, batch_size: int = 1, *, kv_dtype: torch.dtype | None = None) -> dict[str, int]:
        """Exact analytical GPU memory breakdown of ``allocate_cache(batch_size)``."""
        _, def_dt = self._default_device_dtype()
        k_dt = self.config.kv_dtype if self.config.kv_dtype is not None else (kv_dtype or def_dt)
        a_dt = (
            self.config.acc_dtype
            if self.config.acc_dtype is not None
            else (torch.float64 if k_dt == torch.float64 else torch.float32)
        )
        c_dt = resolve_default_cross_dtype_v80(k_dt, self.config.cross_dtype)
        return estimate_state_memory_bytes_v80(
            n_layers=self.n_layers,
            batch_size=int(batch_size),
            n_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            max_seq_len=self.config.max_seq_len,
            sink_len=self.config.sink_len,
            page_size=self.config.page_size,
            min_cross_level=self.config.min_cross_level,
            kv_dtype=k_dt,
            acc_dtype=a_dt,
            cross_dtype=c_dt,
        )

    def _make_layer_forward(self, ref: GqaAttnLayerRefV80, slot_idx: int) -> Any:
        wrapper = self
        n_layers = self.n_layers

        def _chord_bridge_attn_forward(
            self_mod: nn.Module,
            hidden_states: Tensor,
            position_embeddings: tuple[Tensor, Tensor] | None = None,
            attention_mask: Tensor | None = None,
            cache: Any = None,
            past_key_value: Any = None,
            past_key_values: Any = None,
            position_ids: Tensor | None = None,
            cache_position: Tensor | None = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs: Any,
        ) -> tuple[Tensor, None]:
            del attention_mask, cache_position, output_attentions, use_cache, kwargs
            b_sz, t_new, _ = (int(hidden_states.size(s)) for s in range(3))
            dev = hidden_states.device
            h_dt = hidden_states.dtype

            resolved_cache = (
                cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
            )
            if resolved_cache is not None and not isinstance(resolved_cache, IncrementalDyadicBridgeCacheV80):
                raise ValueError(
                    "Transpiled Chord model requires IncrementalDyadicBridgeCacheV80 or cache=None, "
                    f"got {type(resolved_cache).__name__}"
                )
            if isinstance(resolved_cache, IncrementalDyadicBridgeCacheV80):
                layer_state = resolved_cache.layers[slot_idx]
                valid_mask = resolved_cache.active_valid_mask
                host_counts = resolved_cache.active_host_valid_counts
                verify_counts = resolved_cache.active_verify_host_counts
                ephemeral = False
            else:
                # Direct stateless forward without an explicit persistent cache: propagate ephemeral valid_mask!
                eff_max = max(t_new, wrapper.config.sink_len + wrapper.config.page_size)
                e_cfg = dataclasses.replace(wrapper.config, max_seq_len=eff_max, use_cuda_graph=False)
                tmp_cache = IncrementalDyadicBridgeCacheV80(
                    n_layers=1,
                    batch_size=b_sz,
                    num_kv_heads=ref.num_kv_heads,
                    head_dim=ref.head_dim,
                    config=e_cfg,
                    device=dev,
                    kv_dtype=h_dt,
                )
                layer_state = tmp_cache.layers[0]
                valid_mask = wrapper._ephemeral_valid_mask
                host_counts = None
                verify_counts = True
                ephemeral = True

            q = ref.q_proj(hidden_states).view(b_sz, t_new, ref.num_q_heads, ref.head_dim).transpose(1, 2)
            k = ref.k_proj(hidden_states).view(b_sz, t_new, ref.num_kv_heads, ref.head_dim).transpose(1, 2)
            v = ref.v_proj(hidden_states).view(b_sz, t_new, ref.num_kv_heads, ref.head_dim).transpose(1, 2)
            if ref.q_norm is not None:
                q = ref.q_norm(q)
            if ref.k_norm is not None:
                k = ref.k_norm(k)

            if position_embeddings is not None:
                cos, sin = _broadcast_rope_v80(position_embeddings[0], position_embeddings[1], q.dtype)
            else:
                if position_ids is not None:
                    p_ids = position_ids.to(device=dev, dtype=torch.int64)
                    if p_ids.ndim == 1:
                        p_ids = p_ids.unsqueeze(0).expand(b_sz, t_new)
                else:
                    if valid_mask is not None:
                        rel = (valid_mask.to(device=dev, dtype=torch.int64).cumsum(dim=1) - 1).clamp_min(0)
                        p_ids = layer_state.row_lens_t.unsqueeze(1) + rel
                    else:
                        p_ids = layer_state.row_lens_t.unsqueeze(1) + torch.arange(
                            t_new, device=dev, dtype=torch.int64
                        ).unsqueeze(0)
                cos, sin = _rope_from_positions_v80(p_ids, ref.head_dim, rope_theta=ref.rope_theta, dtype=q.dtype)

            q_rot_fused: Tensor | None = None
            if (max(layer_state.host_row_lens) + t_new) <= layer_state.max_seq_len:
                q_rot_fused = triton_fused_rope_append_kv_v80(q, k, v, cos, sin, layer_state, valid_mask=valid_mask)
            if q_rot_fused is not None:
                q = q_rot_fused
                old_lens, new_lens = layer_state.append_tokens(
                    k, v, valid_mask=valid_mask, host_valid_counts=host_counts,
                    verify_host_counts=verify_counts, prewritten_kv=True,
                )
            else:
                q = apply_rotary_half_fp32_v80(q, cos, sin, out_dtype=q.dtype)
                k = apply_rotary_half_fp32_v80(k, cos, sin, out_dtype=layer_state.kv_dtype)
                old_lens, new_lens = layer_state.append_tokens(
                    k, v, valid_mask=valid_mask, host_valid_counts=host_counts, verify_host_counts=verify_counts
                )
            tele = resolved_cache.telemetry if isinstance(resolved_cache, IncrementalDyadicBridgeCacheV80) else None
            o_heads = run_incremental_bridge_attn_v80(
                q, layer_state, old_lens, new_lens, layer_idx=slot_idx, n_layers=n_layers,
                config=wrapper.config, valid_mask=valid_mask, telemetry=tele,
            )
            o_flat = o_heads.transpose(1, 2).contiguous().view(b_sz, t_new, ref.num_q_heads * ref.head_dim)
            attn_out = ref.o_proj(o_flat)
            if ephemeral:
                del layer_state
            return attn_out, None

        return types.MethodType(_chord_bridge_attn_forward, ref.self_attn)

    def _install(self) -> None:
        if self._installed:
            return
        self._orig_forwards = [ref.self_attn.forward for ref in self.layer_refs]
        for slot_idx, ref in enumerate(self.layer_refs):
            ref.self_attn.forward = self._make_layer_forward(ref, slot_idx)  # type: ignore[method-assign]

        inner = getattr(self.model, "model", self.model)
        inner_cfg = getattr(inner, "config", getattr(self.model, "config", None))
        raw_layer_types = getattr(inner_cfg, "layer_types", None)
        mask_bypass_dict: dict[str, None] | None = (
            {str(lt): None for lt in raw_layer_types}
            if isinstance(raw_layer_types, (list, tuple)) and raw_layer_types
            else None
        )
        orig_bb_fwd = inner.forward
        self._orig_backbone_forward = orig_bb_fwd
        wrapper = self

        @functools.wraps(orig_bb_fwd)
        def _wrapped_backbone_forward(self_bb: nn.Module, *args: Any, **kwargs: Any) -> Any:
            del self_bb
            pkv = kwargs.get("cache", kwargs.get("past_key_values", kwargs.get("past_key_value")))
            if pkv is not None and not isinstance(pkv, IncrementalDyadicBridgeCacheV80):
                raise ValueError(
                    "Transpiled Chord model requires IncrementalDyadicBridgeCacheV80 or cache=None, "
                    f"got {type(pkv).__name__}"
                )
            attn_mask = kwargs.get("attention_mask")
            if isinstance(attn_mask, Tensor) and attn_mask.ndim > 2:
                raise ValueError(
                    f"Transpiled Chord bridge does not support custom {attn_mask.ndim}D attention_mask"
                )
            if isinstance(attn_mask, dict) and any(val is not None for val in attn_mask.values()):
                raise ValueError("Transpiled Chord bridge does not support non-None entries in dict attention_mask")

            is_bridge = isinstance(pkv, IncrementalDyadicBridgeCacheV80)
            is_2d = isinstance(attn_mask, Tensor) and attn_mask.ndim == 2
            new_kw = dict(kwargs)
            prev_vm = pkv.active_valid_mask if is_bridge else None
            prev_hc = pkv.active_host_valid_counts if is_bridge else None
            prev_eph = wrapper._ephemeral_valid_mask
            did_set_cache_mask = False

            inp_ids = kwargs.get("input_ids", args[0] if args else None)
            inp_emb = kwargs.get("inputs_embeds")
            src_t = inp_emb if isinstance(inp_emb, Tensor) else inp_ids

            if is_2d and isinstance(attn_mask, Tensor):
                t_new = int(src_t.size(1)) if isinstance(src_t, Tensor) and src_t.ndim >= 2 else int(attn_mask.size(1))
                vm_slice = attn_mask[:, -t_new:].to(dtype=torch.bool)
                if is_bridge:
                    pkv.active_valid_mask = vm_slice
                    if prev_hc is None or len(prev_hc) != int(vm_slice.size(0)):
                        pkv.active_host_valid_counts = None
                    did_set_cache_mask = True
                else:
                    wrapper._ephemeral_valid_mask = vm_slice
                if new_kw.get("position_ids") is None:
                    if is_bridge and t_new == 1:
                        # O(1) single-step decode position_ids: ZERO O(T) cumsum over [B, 32768]!
                        new_kw["position_ids"] = pkv.layers[0].row_lens_t.unsqueeze(1)
                    else:
                        pos_full = (attn_mask.to(dtype=torch.int64).cumsum(dim=1) - 1).clamp_min(0)
                        new_kw["position_ids"] = pos_full[:, -t_new:]
                new_kw["attention_mask"] = dict(mask_bypass_dict) if mask_bypass_dict is not None else None
            else:
                if is_bridge and new_kw.get("position_ids") is None and isinstance(src_t, Tensor) and src_t.ndim >= 2:
                    # Exact per-row RoPE positions for maskless cached decode after heterogeneous prefill (P0-2!)
                    t_new = int(src_t.size(1))
                    new_kw["position_ids"] = pkv.layers[0].row_lens_t.unsqueeze(1) + torch.arange(
                        t_new, device=pkv.device, dtype=torch.int64
                    ).unsqueeze(0)
                if mask_bypass_dict is not None and not isinstance(attn_mask, dict):
                    new_kw["attention_mask"] = dict(mask_bypass_dict)

            if not is_bridge:
                # Prevent HF Qwen2Model from auto-creating a DynamicCache on stateless calls!
                new_kw["use_cache"] = False

            try:
                return orig_bb_fwd(*args, **new_kw)
            finally:
                wrapper._ephemeral_valid_mask = prev_eph
                if is_bridge and did_set_cache_mask:
                    pkv.active_valid_mask = prev_vm
                    pkv.active_host_valid_counts = prev_hc

        inner.forward = types.MethodType(_wrapped_backbone_forward, inner)  # type: ignore[method-assign]
        self.model._chord_bridge_wrapper = self  # type: ignore[attr-defined]
        self._installed = True

    def restore(self) -> None:
        """Restore original dense ``self_attn.forward`` bindings and backbone ``forward``."""
        with self._reusable_lock:
            if not self._installed:
                return
            if self._reusable_in_use:
                raise RuntimeError("Cannot restore TranspiledQwen2ChordWrapperV80 while an active call owns its cache")
            self._installed = False
            self._release_reusable_cache_unlocked()
        for ref, orig_fwd in zip(self.layer_refs, self._orig_forwards, strict=True):
            ref.self_attn.forward = orig_fwd  # type: ignore[method-assign]
        if self._orig_backbone_forward is not None:
            inner = getattr(self.model, "model", self.model)
            inner.forward = self._orig_backbone_forward  # type: ignore[method-assign]
            self._orig_backbone_forward = None
        if getattr(self.model, "_chord_bridge_wrapper", None) is self:
            delattr(self.model, "_chord_bridge_wrapper")
        self._ephemeral_valid_mask = None
        self._orig_forwards.clear()

    def __enter__(self) -> TranspiledQwen2ChordWrapperV80:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.restore()


def transpile_qwen2_to_chord_bridge_v80(
    model: nn.Module,
    *,
    config: BridgeDecodeConfigV80,
) -> TranspiledQwen2ChordWrapperV80:
    """Transpile a Qwen2/GQA causal LM in-place so every layer runs ``O(log T)`` Minimax Dyadic Bridge."""
    return TranspiledQwen2ChordWrapperV80(model, config)
