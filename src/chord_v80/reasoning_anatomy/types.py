# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Core types, config, exact FP64 vocab adapters (dense/4-tier/stratified), and atomic KV+GDN cache."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

REASONING_ANATOMY_SCHEMA_V80 = "chord.v8_0.reasoning_anatomy.v1"

CANONICAL_TOKEN_ROLES_V80: tuple[str, ...] = (
    "digit_number",
    "math_op_sign",
    "variable_entity_recall",
    "plan_branch_discourse",
    "think_delimiter_format",
    "repeat_loop_token",
    "prose_other",
)

CANONICAL_POPULATIONS_V80: tuple[str, ...] = (
    "P_fcd",
    "P_arith",
    "P_think_prose",
    "P_answer",
    "P_wt2",
)

_DECODE_LOGIT_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def resolve_decode_logit_dtype_v80(spec: str | torch.dtype) -> torch.dtype:
    """Validate and resolve ``decode_logit_dtype`` name or ``torch.dtype`` to an allowed floating dtype."""
    if isinstance(spec, torch.dtype):
        if spec in _DECODE_LOGIT_DTYPE_MAP.values():
            return spec
        raise ValueError(f"Unsupported decode_logit_dtype {spec!r}; expected bfloat16/float16/float32/float64")
    key = str(spec).strip().lower()
    if key in _DECODE_LOGIT_DTYPE_MAP:
        return _DECODE_LOGIT_DTYPE_MAP[key]
    raise ValueError(f"Unsupported decode_logit_dtype {spec!r}; expected bfloat16/float16/float32/float64")


@dataclass(frozen=True)
class ReasoningObservatoryConfigV80:
    """Configuration for the 3-stage Empirical Reasoning-Trace Anatomy & Causal Observatory."""

    max_new_tokens_short: int = 768
    max_new_tokens_long: int = 1536
    batch_size: int = 16
    max_seq_len: int = 2048
    vocab_chunk_size: int = 16384
    grassmann_ks: tuple[int, ...] = (16, 64, 128)
    seed: int = 20260801
    use_cuda_graph: bool = True
    early_stop_check_every: int = 0
    decode_logit_dtype: str = "float32"
    pivot_neighborhood: int = 2
    max_surgical_pivots: int | None = None
    explicit_budgets: tuple[int, ...] | None = None

    def validate(self) -> None:
        if self.max_new_tokens_short < 1 or self.max_new_tokens_long < self.max_new_tokens_short:
            raise ValueError(
                f"Require 1 <= max_new_tokens_short ({self.max_new_tokens_short}) "
                f"<= max_new_tokens_long ({self.max_new_tokens_long})"
            )
        if self.explicit_budgets is not None and (
            not self.explicit_budgets
            or any(isinstance(b, bool) or not isinstance(b, int) or b < 1 for b in self.explicit_budgets)
        ):
            raise ValueError(f"explicit_budgets must contain positive ints, got {self.explicit_budgets!r}")
        if self.batch_size < 1 or self.max_seq_len < 2 or self.vocab_chunk_size < 1:
            raise ValueError("batch_size >= 1, max_seq_len >= 2, and vocab_chunk_size >= 1 required")
        if self.early_stop_check_every < 0 or self.pivot_neighborhood < 0:
            raise ValueError("early_stop_check_every >= 0 and pivot_neighborhood >= 0 required")
        if self.max_surgical_pivots is not None and self.max_surgical_pivots < 1:
            raise ValueError("max_surgical_pivots must be None or >= 1")
        if not self.grassmann_ks or any(k < 1 for k in self.grassmann_ks):
            raise ValueError(f"grassmann_ks must contain positive ints, got {self.grassmann_ks!r}")
        resolve_decode_logit_dtype_v80(self.decode_logit_dtype)

    @property
    def budgets(self) -> tuple[int, ...]:
        if self.explicit_budgets is not None:
            return tuple(sorted({int(b) for b in self.explicit_budgets}))
        if self.max_new_tokens_long == self.max_new_tokens_short:
            return (int(self.max_new_tokens_short),)
        return (int(self.max_new_tokens_short), int(self.max_new_tokens_long))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "max_new_tokens_short": int(self.max_new_tokens_short),
            "max_new_tokens_long": int(self.max_new_tokens_long),
            "batch_size": int(self.batch_size),
            "max_seq_len": int(self.max_seq_len),
            "vocab_chunk_size": int(self.vocab_chunk_size),
            "grassmann_ks": [int(k) for k in self.grassmann_ks],
            "seed": int(self.seed),
            "use_cuda_graph": bool(self.use_cuda_graph),
            "early_stop_check_every": int(self.early_stop_check_every),
            "decode_logit_dtype": str(self.decode_logit_dtype).strip().lower(),
            "pivot_neighborhood": int(self.pivot_neighborhood),
            "max_surgical_pivots": None if self.max_surgical_pivots is None else int(self.max_surgical_pivots),
        }
        if self.explicit_budgets is not None:
            out["explicit_budgets"] = list(self.budgets)
        return out


@dataclass(frozen=True)
class HybridLayerRefV80:
    """Unified descriptor for one hybrid GDN or Full-Attn decoder layer."""

    layer_idx: int
    macro_idx: int
    kind: Literal["gdn", "attn"]
    module: nn.Module
    input_norm: nn.Module
    mixer: nn.Module
    post_attn_norm: nn.Module
    mlp: nn.Module


class _VocabEmbedAdapterV80(nn.Module):
    """Lightweight ``nn.Module`` embedding adapter for ``TunedQwen35LiveStudentV73`` compressed ``.vocab``."""

    def __init__(self, vocab_mod: Any) -> None:
        super().__init__()
        self.vocab = vocab_mod

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.vocab.embed(input_ids)


def unwrap_attn_mixer_v80(mixer: Any) -> Any:
    """Unwrap ``_Qwen35LiveDyadicMixerV73`` (exposing geometry via ``base_mixer``) to its core attention mixer."""
    cur = mixer
    for _ in range(4):
        base = getattr(cur, "base_mixer", None)
        if base is not None and base is not cur:
            cur = base
            continue
        break
    return cur


def extract_hybrid_layers_v80(model: nn.Module) -> tuple[HybridLayerRefV80, ...]:
    """Extract ordered ``HybridLayerRefV80`` descriptors from ``QwenHybridTeacher`` / ``TunedQwen35LiveStudentV73``."""
    if hasattr(model, "macro_blocks"):
        refs: list[HybridLayerRefV80] = []
        l_idx = 0
        for m_idx, blk in enumerate(model.macro_blocks):  # type: ignore[union-attr]
            for d_lay in blk.deltas:
                refs.append(
                    HybridLayerRefV80(
                        layer_idx=l_idx,
                        macro_idx=m_idx,
                        kind="gdn",
                        module=d_lay,
                        input_norm=d_lay.input_norm,
                        mixer=d_lay.mixer,
                        post_attn_norm=d_lay.post_attn_norm,
                        mlp=d_lay.mlp,
                    )
                )
                l_idx += 1
            a_lay = blk.attn
            refs.append(
                HybridLayerRefV80(
                    layer_idx=l_idx,
                    macro_idx=m_idx,
                    kind="attn",
                    module=a_lay,
                    input_norm=a_lay.input_norm,
                    mixer=a_lay.mixer,
                    post_attn_norm=a_lay.post_attn_norm,
                    mlp=a_lay.mlp,
                )
            )
            l_idx += 1
        if not refs:
            raise ValueError("Model macro_blocks produced zero layers")
        return tuple(refs)
    if hasattr(model, "hybrid_layers"):
        return tuple(model.hybrid_layers)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported hybrid model type {type(model).__name__}: expected macro_blocks or hybrid_layers")


def _unwrap_vocab_head(head: Any) -> Any:
    """Unwrap LM-head wrappers (``.vocab`` and ``_EvalSuiteIndexedHeadAdapter._mod``)."""
    cur = head
    for _ in range(6):
        inner = getattr(cur, "vocab", None)
        if inner is not None and inner is not cur:
            cur = inner
            continue
        mod = getattr(cur, "_mod", None)
        if mod is not None and mod is not cur:
            cur = mod
            continue
        break
    return cur


def _is_multitier_vocab(obj: Any) -> bool:
    return hasattr(obj, "tier_codes") and hasattr(obj, "tier_id") and hasattr(obj, "e_head")


def resolve_vocab_components_v80(model: nn.Module) -> tuple[nn.Module, nn.Module, Any, int, int]:
    """Return ``(embed_tokens, final_norm, lm_head, vocab_size, hidden_size)`` (supports compressed ``.vocab``)."""
    fnorm = getattr(model, "final_norm", None)
    emb = getattr(model, "embed_tokens", None)
    head = getattr(model, "lm_head", None)
    vocab_mod = getattr(model, "vocab", None)
    if emb is None and vocab_mod is not None and hasattr(vocab_mod, "embed"):
        emb = _VocabEmbedAdapterV80(vocab_mod)
    if head is None:
        if hasattr(model, "head_object") and callable(model.head_object):
            head = model.head_object()
        elif vocab_mod is not None:
            head = vocab_mod
    if emb is None or fnorm is None or head is None:
        raise ValueError(
            f"Model {type(model).__name__} must expose final_norm and either (embed_tokens, lm_head) or vocab"
        )
    inner_h = _unwrap_vocab_head(head)
    if hasattr(inner_h, "vocab_size") and (hasattr(inner_h, "hidden_size") or hasattr(inner_h, "d_model")):
        v_sz = int(inner_h.vocab_size)
        d_sz = int(inner_h.hidden_size if hasattr(inner_h, "hidden_size") else inner_h.d_model)
    elif hasattr(head, "weight") and isinstance(head.weight, Tensor):
        v_sz, d_sz = int(head.weight.shape[0]), int(head.weight.shape[1])
    else:
        raise ValueError(f"Cannot infer (vocab_size, hidden_size) from lm_head {type(head).__name__}")
    return emb, fnorm, head, v_sz, d_sz


def effective_vocab_chunk_v80(vocab_chunk_size: int, vocab_size: int) -> int:
    """Strictly bound tile width ``< vocab_size`` whenever ``vocab_size >= 2`` (``#786`` / ``B05``)."""
    v_sz = int(vocab_size)
    if v_sz <= 1:
        return 1
    return max(1, min(int(vocab_chunk_size), v_sz - 1))


@torch.no_grad()
def _iter_multitier_logit_chunks(
    head: Any,
    h_flat: Tensor,
    *,
    vocab_chunk_size: int,
    compute_dtype: torch.dtype,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Exact ``compute_dtype`` (FP64) tiled logits for ``MultiTierTiedVocabV73`` (zero BF16/FP64 gap, ``B03``!)."""
    dev = h_flat.device
    h_2d = h_flat.reshape(-1, int(head.d_model)).to(device=dev, dtype=compute_dtype)
    m_tok = int(h_2d.shape[0])
    v_head = int(head.v_head)
    v_tail = int(head.v_tail)
    r_max = int(head.r_max)
    r_delta = int(getattr(head, "r_delta", 0))
    perm = head.perm.to(device=dev, dtype=torch.int64)

    q_all = (
        F.linear(h_2d, head.basis.to(device=dev, dtype=compute_dtype).transpose(0, 1))
        if (v_tail > 0 and r_max > 0)
        else None
    )
    u_res = getattr(head, "u_res", None)
    b_res = getattr(head, "b_res", None)
    q_res = (
        F.linear(h_2d, b_res.to(device=dev, dtype=compute_dtype).transpose(0, 1))
        if (u_res is not None and b_res is not None and r_delta > 0)
        else None
    )
    tail_scale = getattr(head, "tail_scale", None)
    tail_bias = getattr(head, "tail_bias", None)

    for s0 in range(0, v_head, vocab_chunk_size):
        s1 = min(v_head, s0 + vocab_chunk_size)
        yield perm[s0:s1], F.linear(h_2d, head.e_head[s0:s1].to(device=dev, dtype=compute_dtype))

    packed_off = v_head
    tail_off = 0
    for k_idx, (n_k, r_k) in enumerate(zip(head.tier_sizes, head.tier_ranks, strict=True)):
        u_k = head.tier_codes[k_idx]
        q_k = None if (q_all is None or r_k == 0) else q_all[:, :r_k]
        for i0 in range(0, int(n_k), vocab_chunk_size):
            i1 = min(int(n_k), i0 + vocab_chunk_size)
            ids_c = perm[packed_off + i0 : packed_off + i1]
            if q_k is not None:
                z_c = F.linear(q_k, u_k[i0:i1].to(device=dev, dtype=compute_dtype))
            else:
                z_c = torch.zeros((m_tok, i1 - i0), device=dev, dtype=compute_dtype)
            t0_c, t1_c = tail_off + i0, tail_off + i1
            if q_res is not None and u_res is not None:
                z_c = z_c + F.linear(q_res, u_res[t0_c:t1_c].to(device=dev, dtype=compute_dtype))
            if tail_scale is not None:
                z_c = z_c * tail_scale[t0_c:t1_c].to(device=dev, dtype=compute_dtype).unsqueeze(0)
            if tail_bias is not None:
                z_c = z_c + tail_bias[t0_c:t1_c].to(device=dev, dtype=compute_dtype).unsqueeze(0)
            yield ids_c, z_c
        packed_off += int(n_k)
        tail_off += int(n_k)


@torch.no_grad()
def iter_vocab_logit_chunks_v80(
    head: Any,
    h_flat: Tensor,
    *,
    vocab_size: int,
    vocab_chunk_size: int = 16384,
    compute_dtype: torch.dtype = torch.float64,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield ``(global_ids [C], logits [M, C])`` strictly with ``C < V`` in exact ``compute_dtype``."""
    eff_c = effective_vocab_chunk_v80(vocab_chunk_size, vocab_size)
    inner = _unwrap_vocab_head(head)
    if _is_multitier_vocab(inner):
        yield from _iter_multitier_logit_chunks(inner, h_flat, vocab_chunk_size=eff_c, compute_dtype=compute_dtype)
        return
    if hasattr(inner, "iter_output_logit_tiles"):
        yield from inner.iter_output_logit_tiles(h_flat, vocab_chunk_size=eff_c, compute_dtype=compute_dtype)
        return
    if hasattr(inner, "iter_lm_head_chunks"):
        for ids_c, z_c in inner.iter_lm_head_chunks(h_flat, vocab_chunk_size=eff_c):
            yield ids_c.to(device=h_flat.device, dtype=torch.int64), z_c.to(device=h_flat.device, dtype=compute_dtype)
        return
    w = head.weight if isinstance(head, nn.Linear) else head
    b = getattr(head, "bias", None) if isinstance(head, nn.Linear) else None
    dev = h_flat.device
    h_c = h_flat.to(dtype=compute_dtype)
    for v0 in range(0, int(vocab_size), eff_c):
        v1 = min(v0 + eff_c, int(vocab_size))
        ids = torch.arange(v0, v1, device=dev, dtype=torch.int64)
        w_tile = w[v0:v1].to(device=dev, dtype=compute_dtype)
        z_tile = F.linear(h_c, w_tile, None if b is None else b[v0:v1].to(device=dev, dtype=compute_dtype))
        yield ids, z_tile


@torch.no_grad()
def _multitier_affine_rows_f64(head: Any, ids_c: Tensor) -> tuple[Tensor, Tensor]:
    """Exact ``O(K * d)`` FP64 output rows ``W_out [K, d]`` and bias ``b_out [K]`` for ``MultiTierTiedVocabV73``."""
    dev = ids_c.device
    ids_p = ids_c.to(device=head.perm.device, dtype=torch.long)
    d = int(head.d_model)
    k_n = int(ids_p.numel())
    t_id = head.tier_id.index_select(0, ids_p)
    s_id = head.slot_id.index_select(0, ids_p)
    tail_s = head.tail_slot_id.index_select(0, ids_p)

    w_out = torch.zeros((k_n, d), device=head.e_head.device, dtype=torch.float64)
    if int(head.v_head) > 0:
        is_h = t_id == 0
        s_h = torch.where(is_h, s_id, torch.zeros_like(s_id))
        w_h = F.embedding(s_h, head.e_head).to(dtype=torch.float64)
        w_out = torch.where(is_h.unsqueeze(-1), w_h, w_out)
    b_f64 = head.basis.to(dtype=torch.float64) if (int(head.v_tail) > 0 and int(head.r_max) > 0) else None
    for k_idx, (n_k, r_k) in enumerate(zip(head.tier_sizes, head.tier_ranks, strict=True)):
        if n_k == 0 or r_k == 0 or b_f64 is None:
            continue
        is_k = t_id == (k_idx + 1)
        s_k = torch.where(is_k, s_id, torch.zeros_like(s_id))
        c_k = F.embedding(s_k, head.tier_codes[k_idx]).to(dtype=torch.float64)
        w_k = c_k @ b_f64[:, :r_k].transpose(0, 1)
        w_out = torch.where(is_k.unsqueeze(-1), w_k, w_out)

    b_out = torch.zeros((k_n,), device=head.e_head.device, dtype=torch.float64)
    if int(head.v_tail) > 0:
        is_tail = t_id > 0
        if getattr(head, "u_res", None) is not None and getattr(head, "b_res", None) is not None:
            u_r = F.embedding(tail_s, head.u_res).to(dtype=torch.float64)
            w_r = u_r @ head.b_res.to(dtype=torch.float64).transpose(0, 1)
            w_out = torch.where(is_tail.unsqueeze(-1), w_out + w_r, w_out)
        if getattr(head, "tail_scale", None) is not None:
            sc_c = head.tail_scale.index_select(0, tail_s).to(dtype=torch.float64)
            w_out = torch.where(is_tail.unsqueeze(-1), w_out * sc_c.unsqueeze(-1), w_out)
        if getattr(head, "tail_bias", None) is not None:
            tb_c = head.tail_bias.index_select(0, tail_s).to(dtype=torch.float64)
            b_out = torch.where(is_tail, tb_c, b_out)
    return w_out.to(device=dev), b_out.to(device=dev)


@torch.no_grad()
def get_vocab_affine_rows_f64_v80(head: Any, token_ids: Tensor) -> tuple[Tensor, Tensor]:
    """Return exact FP64 output readout ``(W_rows [K, d], b_rows [K])`` matching ``iter_vocab_logit_chunks_v80``."""
    ids_c = token_ids.reshape(-1).to(dtype=torch.int64)
    dev = ids_c.device
    inner = _unwrap_vocab_head(head)
    if _is_multitier_vocab(inner):
        return _multitier_affine_rows_f64(inner, ids_c)
    if hasattr(inner, "iter_output_logit_tiles"):
        d = int(inner.hidden_size if hasattr(inner, "hidden_size") else inner.d_model)
        eye_plus_0 = torch.cat(
            (torch.zeros((1, d), device=dev, dtype=torch.float64), torch.eye(d, device=dev, dtype=torch.float64)), dim=0
        )
        z_all = torch.zeros((d + 1, int(ids_c.numel())), device=dev, dtype=torch.float64)
        for tile_ids, z_tile in inner.iter_output_logit_tiles(
            eye_plus_0,
            vocab_chunk_size=effective_vocab_chunk_v80(4096, int(inner.vocab_size)),
            compute_dtype=torch.float64,
        ):
            matches = (tile_ids.unsqueeze(1) == ids_c.unsqueeze(0)).to(dtype=torch.float64)
            z_all = z_all + z_tile.to(device=dev, dtype=torch.float64) @ matches
        b_out = z_all[0]
        w_out = (z_all[1:] - b_out.unsqueeze(0)).transpose(0, 1).contiguous()
        return w_out, b_out
    if isinstance(inner, nn.Linear):
        w_out = inner.weight.index_select(0, ids_c.to(device=inner.weight.device)).to(device=dev, dtype=torch.float64)
        if inner.bias is None:
            b_out = torch.zeros((int(ids_c.numel()),), device=dev, dtype=torch.float64)
        else:
            b_out = inner.bias.index_select(0, ids_c.to(device=inner.bias.device)).to(device=dev, dtype=torch.float64)
        return w_out, b_out
    w_out = inner.index_select(0, ids_c.to(device=inner.device)).to(device=dev, dtype=torch.float64)
    return w_out, torch.zeros((int(ids_c.numel()),), device=dev, dtype=torch.float64)


@torch.no_grad()
def get_vocab_rows_f64_v80(head: Any, token_ids: Tensor) -> Tensor:
    """Return exact FP64 linear readout vectors ``[K, d]`` for ``token_ids``."""
    w_out, _ = get_vocab_affine_rows_f64_v80(head, token_ids)
    return w_out


@torch.no_grad()
def eval_vocab_logits_on_ids_f64_v80(head: Any, h_f64: Tensor, token_ids: Tensor) -> Tensor:
    """Evaluate exact FP64 logits ``[M, C]`` on explicit ``token_ids [C]`` (exact 4-tier/dense/stratified)."""
    ids_c = token_ids.reshape(-1).to(dtype=torch.int64)
    inner = _unwrap_vocab_head(head)
    if _is_multitier_vocab(inner) or not hasattr(inner, "logits_for_ids"):
        w_t, b_t = get_vocab_affine_rows_f64_v80(inner, ids_c)
        return F.linear(
            h_f64.to(dtype=torch.float64),
            w_t.to(device=h_f64.device, dtype=torch.float64),
            b_t.to(device=h_f64.device, dtype=torch.float64),
        )
    return inner.logits_for_ids(h_f64, ids_c).to(device=h_f64.device, dtype=torch.float64)


class StatefulHybridCacheV80:
    """Pre-allocated static GPU cache for batched GDN + Full-Attn decode with atomic restore & cache-owned graphs."""

    def __init__(
        self,
        layers: Sequence[HybridLayerRefV80],
        *,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        kv_dtype: torch.dtype,
        state_dtype: torch.dtype,
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.device = device
        self.kv_dtype = kv_dtype
        self.state_dtype = state_dtype
        self._host_max_pos: int = 0
        self._graph_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

        self.gdn_states: dict[int, Tensor] = {}
        self.conv_states: dict[int, Tensor] = {}
        self.k_caches: dict[int, Tensor] = {}
        self.v_caches: dict[int, Tensor] = {}

        for lay in layers:
            mx = lay.mixer if lay.kind == "gdn" else unwrap_attn_mixer_v80(lay.mixer)
            if lay.kind == "gdn":
                n_v = int(mx.num_v_heads)
                d_v = int(mx.head_v_dim)
                d_k = int(mx.head_k_dim)
                qkv_d = int(mx.qkv_dim)
                k_sz = int(mx.conv_kernel_size)
                self.gdn_states[lay.layer_idx] = torch.zeros(
                    (self.batch_size, n_v, d_v, d_k), device=device, dtype=state_dtype
                )
                self.conv_states[lay.layer_idx] = torch.zeros(
                    (self.batch_size, qkv_d, k_sz), device=device, dtype=kv_dtype
                )
            else:
                n_kv = int(mx.num_kv_heads)
                d_h = int(mx.head_dim)
                self.k_caches[lay.layer_idx] = torch.zeros(
                    (self.batch_size, n_kv, self.max_seq_len, d_h), device=device, dtype=kv_dtype
                )
                self.v_caches[lay.layer_idx] = torch.zeros(
                    (self.batch_size, n_kv, self.max_seq_len, d_h), device=device, dtype=kv_dtype
                )

        self.seq_pos = torch.zeros((self.batch_size,), device=device, dtype=torch.int64)
        self.kv_valid = torch.zeros((self.batch_size, self.max_seq_len), device=device, dtype=torch.bool)
        self.pos_arange = torch.arange(self.max_seq_len, device=device, dtype=torch.int64)

    def clear_graph_cache(self) -> None:
        self._graph_cache.clear()

    @torch.no_grad()
    def reset(self) -> None:
        for t in self.gdn_states.values():
            t.zero_()
        for t in self.conv_states.values():
            t.zero_()
        for t in self.k_caches.values():
            t.zero_()
        for t in self.v_caches.values():
            t.zero_()
        self.seq_pos.zero_()
        self.kv_valid.zero_()
        self._host_max_pos = 0
        self._graph_cache.clear()

    @torch.no_grad()
    def snapshot(self) -> dict[str, Any]:
        """Exact GPU-resident snapshot of all cache states and host position watermark."""
        return {
            "gdn_states": {k: v.clone() for k, v in self.gdn_states.items()},
            "conv_states": {k: v.clone() for k, v in self.conv_states.items()},
            "k_caches": {k: v.clone() for k, v in self.k_caches.items()},
            "v_caches": {k: v.clone() for k, v in self.v_caches.items()},
            "seq_pos": self.seq_pos.clone(),
            "kv_valid": self.kv_valid.clone(),
            "host_max_pos": int(self._host_max_pos),
        }

    @staticmethod
    def _validate_tensor(dst: Tensor, src: Any, name: str) -> Tensor:
        if not isinstance(src, Tensor) or dst.shape != src.shape or dst.dtype != src.dtype:
            got = (tuple(src.shape), src.dtype) if isinstance(src, Tensor) else type(src).__name__
            raise ValueError(
                f"Snapshot {name} mismatch: expected ({tuple(dst.shape)}, {dst.dtype}), got {got}"
            )
        return src

    @torch.no_grad()
    def restore(self, snap: dict[str, Any]) -> None:
        """Transactional in-place restore: validates ALL keys, shapes, dtypes & bounds BEFORE copying (`B04`)."""
        pairs: list[tuple[Tensor, Tensor]] = []
        for map_nm, dst_map in (
            ("gdn_states", self.gdn_states),
            ("conv_states", self.conv_states),
            ("k_caches", self.k_caches),
            ("v_caches", self.v_caches),
        ):
            src_map = snap[map_nm]
            if set(src_map.keys()) != set(dst_map.keys()):
                raise ValueError(f"Snapshot {map_nm} layer keys mismatch")
            for k, dst_t in dst_map.items():
                pairs.append((dst_t, self._validate_tensor(dst_t, src_map[k], f"{map_nm}[{k}]")))
        pairs.append((self.seq_pos, self._validate_tensor(self.seq_pos, snap["seq_pos"], "seq_pos")))
        pairs.append((self.kv_valid, self._validate_tensor(self.kv_valid, snap["kv_valid"], "kv_valid")))
        new_max_pos = int(snap["host_max_pos"])
        if new_max_pos < 0 or new_max_pos > self.max_seq_len:
            raise ValueError(f"Snapshot host_max_pos={new_max_pos} out of bounds [0, {self.max_seq_len}]")
        for dst_t, src_t in pairs:
            dst_t.copy_(src_t)
        self._host_max_pos = new_max_pos
