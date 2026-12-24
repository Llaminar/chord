# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exhaustive verification suite for ``chord_v80.dense_bridge_decode`` (32K O(log T) Minimax Bridge Decode)."""

from __future__ import annotations

import contextlib
import gc
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.attention_anatomy.operator_decomp import apply_rotary_half_v80
from chord_v80.dense_bridge.arms import (
    DEFAULT_WIDTH_BUCKET_EDGES_V80,
    BucketCalibrationTableV80,
)
from chord_v80.dense_bridge_decode import (
    BridgeDecodeConfigV80,
    IncrementalDyadicBridgeCacheV80,
    IncrementalLayerTreeStateV80,
    can_use_triton_decode_v80,
    clear_decode_cuda_graph_cache_v80,
    estimate_state_memory_bytes_v80,
    generate_batched_v80,
    run_incremental_bridge_attn_v80,
    score_choices_batched_v80,
    transpile_qwen2_to_chord_bridge_v80,
)
from chord_v80.dense_bridge_decode.hf_transpiler import _broadcast_rope_v80, _rope_from_positions_v80
from chord_v80.dense_bridge_decode.triton_decode_kernels import _CUDAGraphDecodeCacheV80


@dataclass
class _BackboneOut:
    last_hidden_state: Tensor
    past_key_values: Any = None


@dataclass
class _LogitsOut:
    logits: Tensor
    past_key_values: Any = None


class _SyntheticGqaSelfAttn(nn.Module):
    """Minimal zero-transformers GQA self-attention matching HF Qwen2Attention forward contract."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        use_qk_norm: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=True)
        self.v_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=True)
        self.o_proj = nn.Linear(num_heads * head_dim, d_model, bias=False)
        self.q_norm = nn.LayerNorm(head_dim) if use_qk_norm else None
        self.k_norm = nn.LayerNorm(head_dim) if use_qk_norm else None
        self.dense_calls = 0

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, None]:
        self.dense_calls += 1
        b_sz, t_new, _ = hidden_states.shape
        dev = hidden_states.device
        q = self.q_proj(hidden_states).view(b_sz, t_new, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b_sz, t_new, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b_sz, t_new, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        if position_embeddings is not None:
            cos, sin = _broadcast_rope_v80(position_embeddings[0], position_embeddings[1], q.dtype)
        else:
            p_ids = (
                position_ids
                if position_ids is not None
                else torch.arange(t_new, device=dev, dtype=torch.int64).unsqueeze(0).expand(b_sz, t_new)
            )
            cos, sin = _rope_from_positions_v80(p_ids, self.head_dim, rope_theta=self.rope_theta, dtype=q.dtype)
        q = apply_rotary_half_v80(q, cos, sin)
        k = apply_rotary_half_v80(k, cos, sin)

        if isinstance(past_key_values, list):
            # Dense test cache list of [k_cat, v_cat] per layer
            idx = len(past_key_values)
            del idx
        if isinstance(past_key_values, dict):
            prev = past_key_values.get(id(self))
            if prev is not None:
                k = torch.cat((prev[0], k), dim=2)
                v = torch.cat((prev[1], v), dim=2)
            if use_cache:
                past_key_values[id(self)] = (k, v)

        t_k = int(k.size(2))
        g_rep = self.num_heads // self.num_key_value_heads
        ke = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
        ve = v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v
        sc = torch.matmul(q.to(torch.float64), ke.to(torch.float64).transpose(-1, -2)) / math.sqrt(self.head_dim)
        q_idx = torch.arange(t_k - t_new, t_k, device=dev, dtype=torch.int64)[:, None]
        k_idx = torch.arange(t_k, device=dev, dtype=torch.int64)[None, :]
        mask = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)
        if attention_mask is not None and attention_mask.ndim == 2:
            mask = mask & (attention_mask[:, None, None, -t_k:] != 0)
        sc = torch.where(mask, sc, torch.full_like(sc, -1.0e30))
        probs = F.softmax(sc, dim=-1)
        out = torch.matmul(probs, ve.to(torch.float64)).to(q.dtype)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b_sz, t_new, -1)), None


class _SyntheticDecoderLayer(nn.Module):
    def __init__(
        self, d_model: int, num_heads: int, num_kv_heads: int, head_dim: int, *, use_qk_norm: bool = False
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = _SyntheticGqaSelfAttn(d_model, num_heads, num_kv_heads, head_dim, use_qk_norm=use_qk_norm)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))

    def forward(
        self,
        x: Tensor,
        *,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
        past_key_values: Any = None,
        position_ids: Tensor | None = None,
        use_cache: bool = False,
    ) -> Tensor:
        a_out, _ = self.self_attn(
            self.norm1(x),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=use_cache,
        )
        x = x + a_out
        return x + self.mlp(self.norm2(x))


class _SyntheticBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        pass_pos_emb: bool = True,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                _SyntheticDecoderLayer(d_model, num_heads, num_kv_heads, head_dim, use_qk_norm=use_qk_norm)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head_dim = head_dim
        self.pass_pos_emb = pass_pos_emb
        self.seen_attn_masks: list[Any] = []

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> _BackboneOut:
        self.seen_attn_masks.append(attention_mask)
        x = self.embed_tokens(input_ids)
        b_sz, t_new = int(input_ids.size(0)), int(input_ids.size(1))
        if use_cache and past_key_values is None:
            past_key_values = {}
        pos_emb = None
        if self.pass_pos_emb:
            p_ids = (
                position_ids
                if position_ids is not None
                else torch.arange(t_new, device=input_ids.device, dtype=torch.int64).unsqueeze(0).expand(b_sz, t_new)
            )
            cos, sin = _rope_from_positions_v80(p_ids, self.head_dim, rope_theta=10000.0, dtype=x.dtype)
            pos_emb = (cos.squeeze(1), sin.squeeze(1))  # HF 4.46+/5.x 3D [B, T, D]
        for layer in self.layers:
            x = layer(
                x,
                position_embeddings=pos_emb,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=use_cache,
            )
        return _BackboneOut(last_hidden_state=self.norm(x), past_key_values=past_key_values)


class _SyntheticQwen2LM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 32,
        n_layers: int = 2,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        *,
        pass_pos_emb: bool = True,
        use_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.model = _SyntheticBackbone(
            vocab_size, d_model, n_layers, num_heads, num_kv_heads, head_dim,
            pass_pos_emb=pass_pos_emb, use_qk_norm=use_qk_norm,
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> _LogitsOut:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return _LogitsOut(logits=self.lm_head(out.last_hidden_state), past_key_values=out.past_key_values)


class _LogitsOnlyWrapper(nn.Module):
    """Wrapper exposing only ``forward(...) -> logits`` (no ``.model``/``.lm_head`` split) for fallback tests."""

    def __init__(self, inner: _SyntheticQwen2LM) -> None:
        super().__init__()
        self._inner = inner

    def forward(self, input_ids: Tensor, **kwargs: Any) -> _LogitsOut:
        return self._inner(input_ids=input_ids, **kwargs)


def test_config_validation_memory_and_gate11_binding() -> None:
    """Verify Qwen2.5-7B 32K state memory <= 3.5 GiB, Gate 11 binding, and all validation branches."""
    cfg = BridgeDecodeConfigV80()
    cfg.validate()
    b11 = cfg.to_gate11_binding(32768)
    assert b11 == {
        "evaluated_arm": "A7",
        "seq_len": 32768,
        "sink_len": 4,
        "local_window": 64,
        "page_size": 16,
        "middle_b_open": 32,
        "anchor_b_open": 64,
        "min_cross_level": 4,
    }
    assert cfg.effective_anchor_layers(28) == (0, 1, 27)
    assert cfg.effective_anchor_layers(24) == (0, 1, 2, 23)
    assert cfg.layer_b_open(0, 28) == 64
    assert cfg.layer_b_open(5, 28) == 32
    assert cfg.effective_arm_flags(0, 28) == (True, 1.0)
    assert cfg.effective_arm_flags(5, 28) == (True, 2.0)

    cfg_a5 = BridgeDecodeConfigV80(arm="A5", anchor_layers=(0, 3), width_escalate_thresh=None)
    assert cfg_a5.effective_anchor_layers(4) == (0, 3)
    assert cfg_a5.layer_b_open(0, 4) == 32
    assert cfg_a5.effective_arm_flags(0, 4) == (False, None)

    mem_32k = estimate_state_memory_bytes_v80(28, 1, 4, 128, 32768, min_cross_level=4, kv_dtype=torch.bfloat16)
    assert mem_32k["total_bytes"] <= int(3.35 * (1024**3))
    assert mem_32k["n_nodes"] == 4083
    assert mem_32k["n_cross_nodes"] == 247

    mem_32832 = estimate_state_memory_bytes_v80(28, 1, 4, 128, 32832, min_cross_level=4, kv_dtype=torch.bfloat16)
    assert mem_32832["total_bytes"] <= int(3.35 * (1024**3))
    assert mem_32832["n_nodes"] == 4099
    assert mem_32832["n_cross_nodes"] == 255

    # Exact byte parity between analytical estimate and actual allocated cache!
    small_cfg = BridgeDecodeConfigV80(max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=2)
    cache = IncrementalDyadicBridgeCacheV80(
        n_layers=2, batch_size=2, num_kv_heads=2, head_dim=16,
        config=small_cfg, device=torch.device("cpu"), kv_dtype=torch.bfloat16,
    )
    est = estimate_state_memory_bytes_v80(
        2, 2, 2, 16, 128, sink_len=4, page_size=16, min_cross_level=2,
        kv_dtype=torch.bfloat16, acc_dtype=torch.float32, cross_dtype=torch.bfloat16,
    )
    assert cache.nbytes() == est["total_bytes"]
    assert cache.get_max_cache_shape() == 128
    assert cache.get_seq_length() == 0

    # Validation error branches
    for bad in (
        {"arm": "A99"},
        {"max_seq_len": 0},
        {"sink_len": -1},
        {"local_window": 0},
        {"page_size": 12},
        {"min_cross_level": -1},
        {"middle_b_open": -1},
        {"beam_width": 0},
        {"tau_wake": 1.0},
        {"prefill_q_chunk": 0},
        {"prefill_chunk_size": 0},
        {"width_escalate_thresh": -0.5},
    ):
        with pytest.raises(ValueError):
            BridgeDecodeConfigV80(**bad).validate()  # type: ignore[arg-type]


def test_cache_validation_snapshot_restore_and_const_cells() -> None:
    """Verify IncrementalLayerTreeStateV80 error checks, exact-const cells, reset, and O(log T) snapshot/restore."""
    for bad in (
        {"max_seq_len": 0},
        {"page_size": 3},
        {"batch_size": 0},
        {"num_kv_heads": 0},
        {"head_dim": 0},
    ):
        kw: dict[str, Any] = {
            "batch_size": 1, "num_kv_heads": 2, "head_dim": 8, "max_seq_len": 64,
            "sink_len": 4, "page_size": 16, "min_cross_level": 1,
            "device": torch.device("cpu"), "kv_dtype": torch.float64,
            "acc_dtype": torch.float64, "cross_dtype": torch.float64,
        }
        kw.update(bad)
        with pytest.raises(ValueError):
            IncrementalLayerTreeStateV80(**kw)

    cfg = BridgeDecodeConfigV80(
        max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    cache = IncrementalDyadicBridgeCacheV80(
        n_layers=2, batch_size=2, num_kv_heads=2, head_dim=8,
        config=cfg, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    st = cache.layers[0]
    # Empty append is a clean no-op
    ol, nl = st.append_tokens(
        torch.empty(2, 2, 0, 8, dtype=torch.float64), torch.empty(2, 2, 0, 8, dtype=torch.float64)
    )
    assert ol == [0, 0] and nl == [0, 0]

    # Shape & overflow errors
    with pytest.raises(ValueError):
        st.append_tokens(torch.zeros(1, 2, 4, 8, dtype=torch.float64), torch.zeros(1, 2, 4, 8, dtype=torch.float64))
    with pytest.raises(ValueError):
        st.append_tokens(torch.zeros(2, 2, 130, 8, dtype=torch.float64), torch.zeros(2, 2, 130, 8, dtype=torch.float64))

    # Constant keys in row 0 -> is_exact_const == True, radius == 0, C_g == 0; random in row 1!
    torch.manual_seed(7)
    k = torch.randn(2, 2, 54, 8, dtype=torch.float64)
    v = torch.randn(2, 2, 54, 8, dtype=torch.float64)
    k[0].fill_(3.25)
    vm = torch.ones(2, 54, dtype=torch.bool)
    vm[1, :10] = False  # Row 0 has 54 valid (3 leaves), Row 1 has 44 valid (2 leaves)
    for lay in cache.layers:
        lay.append_tokens(k, v, valid_mask=vm)
    assert cache.get_seq_length() == 54
    assert bool(st.is_exact_const[0, :, :3].all())
    assert float(st.radius[0, :, :3].abs().max()) == 0.0
    assert float(st.c_cent_hi[0].abs().max()) == 0.0

    # Snapshot, append 40 more tokens crossing level-2 merges, restore, verify exact bit equality!
    snap = cache.snapshot()
    ref_counts = st.counts.clone()
    ref_kmean = st.k_mean.clone()
    ref_vsum = st.v_sum.clone()
    ref_chi = st.c_cent_hi.clone()
    k2 = torch.randn(2, 2, 40, 8, dtype=torch.float64)
    v2 = torch.randn(2, 2, 40, 8, dtype=torch.float64)
    for lay in cache.layers:
        lay.append_tokens(k2, v2)
    assert cache.get_seq_length() == 94

    cache.restore(snap)
    assert cache.get_seq_length() == 54
    assert torch.equal(st.counts, ref_counts)
    assert torch.equal(st.k_mean, ref_kmean)
    assert torch.equal(st.v_sum, ref_vsum)
    assert torch.equal(st.c_cent_hi, ref_chi)

    with pytest.raises(ValueError):
        cache.restore(snap[:1])
    with pytest.raises(ValueError):
        st.append_tokens(
            torch.zeros(2, 2, 80, 8, dtype=torch.float64),
            torch.zeros(2, 2, 80, 8, dtype=torch.float64),
            valid_mask=torch.ones(2, 80, dtype=torch.bool),
        )
    cache.reset()
    assert cache.get_seq_length() == 0


def test_exact_fp64_and_fp32_parity_vs_dense_bridge_and_incremental_decode() -> None:
    """Prove <=1e-13 FP64 mcl=0/3/4 & Lean #63 oracle parity, <=1e-4 FP32 parity, & incremental decode."""
    from chord_v80.dense_bridge_decode.triton_decode_kernels import _bridge_decode_pytorch_fallback_v80

    torch.manual_seed(123)
    b_sz, h_q, h_kv, t_len, d_h = 1, 8, 2, 285, 24
    q = torch.randn(b_sz, h_q, t_len, d_h, dtype=torch.float64) * 0.4
    k = torch.randn(b_sz, h_kv, t_len, d_h, dtype=torch.float64) * 0.4
    v = torch.randn(b_sz, h_kv, t_len, d_h, dtype=torch.float64) * 0.4
    cal_tbl = BucketCalibrationTableV80(
        bucket_edges=DEFAULT_WIDTH_BUCKET_EDGES_V80,
        eta=2.0,
        c_table={0: torch.randn(h_kv, len(DEFAULT_WIDTH_BUCKET_EDGES_V80) + 1, dtype=torch.float64) * 0.08},
    )

    assert BridgeDecodeConfigV80().beam_width == 4
    ref_a7_f64: Tensor | None = None
    for arm in ("A5", "A7", "A8"):
        ref_mcl0: Tensor | None = None
        for mcl in (0, 3, 4):
            cfg = BridgeDecodeConfigV80(
                arm=arm, max_seq_len=512, sink_len=4, local_window=32, page_size=16,
                min_cross_level=mcl, middle_b_open=4, anchor_b_open=6,
                calib_table=cal_tbl if arm == "A8" else None,
                prefill_q_chunk=64, use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
            )
            cache = IncrementalDyadicBridgeCacheV80(
                n_layers=1, batch_size=1, num_kv_heads=h_kv, head_dim=d_h,
                config=cfg, device=torch.device("cpu"), kv_dtype=torch.float64,
            )
            st = cache.layers[0]
            ol, nl = st.append_tokens(k, v)
            out = run_incremental_bridge_attn_v80(q, st, ol, nl, layer_idx=0, n_layers=4, config=cfg)
            if ref_mcl0 is None:
                ref_mcl0 = out
            else:
                assert float((out - ref_mcl0).abs().max()) <= 1.0e-13
        if arm == "A7":
            ref_a7_f64 = ref_mcl0

    # Direct Lean #63 oracle check on a single wide closed cell (w=700 -> m_cert==bar_x, beta_u C_g active!)
    # and a single narrow closed cell (w=0.8 -> m_cert==bar_x + 0.0625*w^2)!
    st_m63 = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=8, max_seq_len=64, sink_len=4, page_size=16, min_cross_level=0,
        device=torch.device("cpu"), kv_dtype=torch.float64, acc_dtype=torch.float64, cross_dtype=torch.float64,
    )
    k_m, v_m = torch.randn(1, 1, 36, 8, dtype=torch.float64) * 0.5, torch.randn(1, 1, 36, 8, dtype=torch.float64) * 0.5
    st_m63.append_tokens(k_m, v_m)
    q_m = torch.randn(1, 1, 1, 8, dtype=torch.float64) * 0.5
    qp_m, phi_m = torch.tensor([[35]], dtype=torch.int64), torch.tensor([[1]], dtype=torch.int64)
    cn_m, cv_m = torch.tensor([[[[0]]]], dtype=torch.int64), torch.ones((1, 1, 1, 1), dtype=torch.bool)
    op_m, ov_m = torch.zeros((1, 1, 1, 0), dtype=torch.int64), torch.zeros((1, 1, 1, 0), dtype=torch.bool)
    for lo_v, bx_v, w_v, exp_boost in ((-350.0, 2.0, 700.0, 0.0), (-0.2, 0.2, 0.8, 0.0625 * 0.64)):
        res_m = _bridge_decode_pytorch_fallback_v80(
            q_m, st_m63, qp_m, phi_m, cn_m, cv_m,
            torch.full((1, 1, 1, 1), lo_v, dtype=torch.float64),
            torch.full((1, 1, 1, 1), w_v, dtype=torch.float64),
            torch.full((1, 1, 1, 1), bx_v, dtype=torch.float64),
            op_m, ov_m, local_window=16, use_cross_moment=True,
        )
        # Verify exact Lean #66 closed-cell contribution (zero-slack m_cert + clipped secant-minimax tilt b*)!
        q_sc_m = q_m[0, 0, 0] / math.sqrt(8.0)
        ex_idx = list(range(0, 4)) + list(range(20, 36))
        sc_ex = torch.matmul(k_m[0, 0, ex_idx], q_sc_m)
        m_cell = bx_v + exp_boost
        a_raw = max(bx_v - lo_v, 0.0)
        h_raw = max(w_v - a_raw, 0.0)
        a_eff = min(a_raw, 15.0 * h_raw)
        b64_v = 1.0 / max(1.0, (64.0 / 63.0) * a_eff)
        sec_v = (
            (-math.expm1(-(a_eff + h_raw))) / max(h_raw * math.exp(-(a_eff + h_raw)) + a_eff, 1.0e-30)
            if (a_eff > 1.0e-12 and h_raw > 1.0e-12)
            else b64_v
        )
        beta_u = min(b64_v, sec_v)
        c_g = st_m63.c_cent_hi[0, 0, 0]
        v_cell = st_m63.v_sum[0, 0, 0] / 16.0 + (beta_u / 16.0) * torch.matmul(q_sc_m, c_g)
        m_all = max(float(sc_ex.max().item()), m_cell)
        w_ex = torch.exp(sc_ex - m_all)
        w_cl = 16.0 * math.exp(m_cell - m_all)
        o_oracle = (torch.matmul(w_ex, v_m[0, 0, ex_idx]) + w_cl * v_cell) / (w_ex.sum() + w_cl)
        assert float((res_m["o_out"][0, 0, 0] - o_oracle).abs().max().item()) <= 1.0e-13

    # Lean #64 Rule 7 (0 -> 1M) & #2510 Model-Agnostic Universal Slow-Band Spectrum + protected64 witness!
    from chord_v80.dense_bridge_decode.config import build_rope_slow_masks_v80, compute_rope_slow_jcut_v80
    from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_step1_batched_v80

    assert compute_rope_slow_jcut_v80(128, 16, 0, 1_000_000.0) == 11
    assert compute_rope_slow_jcut_v80(128, 16, 11, 1_000_000.0) == 47
    assert compute_rope_slow_jcut_v80(128, 16, 13, 1_000_000.0) == 53
    assert compute_rope_slow_jcut_v80(128, 16, 15, 1_000_000.0) == 59
    assert compute_rope_slow_jcut_v80(128, 16, 16, 1_000_000.0) == 63
    assert compute_rope_slow_jcut_v80(128, 16, 16, 100.0) == 0  # all planes spun -> cleanly disables k_low!
    # Verify universal build_rope_slow_masks_v80 across diverse rope_theta, partial RoPE (0.25/0.5), NoPE, custom YaRN!
    m_1e6, a_1e6 = build_rope_slow_masks_v80(128, 16, 17, device=torch.device("cpu"), rope_theta=1_000_000.0)
    assert bool(a_1e6.all()) and int(m_1e6[16].sum().item()) == 2  # j=63 (1.30 rad < pi/2) x 2 halves = 2 dims at 1M!
    m_1e4, a_1e4 = build_rope_slow_masks_v80(128, 16, 17, device=torch.device("cpu"), rope_theta=10_000.0)
    assert bool(a_1e4[0]) and not bool(a_1e4[16])  # theta=1e4 all spun at 1M -> cleanly disabled, 0 spun dims!
    m_prf, a_prf = build_rope_slow_masks_v80(
        128, 16, 17, device=torch.device("cpu"), rope_theta=10_000.0, partial_rotary_factor=0.25
    )
    assert bool(a_prf[16]) and bool(m_prf[16, 32:].all())  # non-rotary tail stays unspun 0->1M even on theta=1e4!
    _, a_nope = build_rope_slow_masks_v80(128, 16, 17, device=torch.device("cpu"), partial_rotary_factor=0.0)
    assert not bool(a_nope.any())  # NoPE -> all dims unspun -> k_low disabled cleanly!
    custom_inv = torch.tensor([1.0, 0.0, 1.0, 1.0e-7] * 8, dtype=torch.float32)  # non-monotone YaRN-like spectrum
    m_yarn, a_yarn = build_rope_slow_masks_v80(64, 16, 17, device=torch.device("cpu"), rope_inv_freq=custom_inv)
    assert bool(a_yarn[16]) and bool(m_yarn[16, 1]) and not bool(m_yarn[16, 0]) and bool(m_yarn[16, 3])

    st_p64 = IncrementalLayerTreeStateV80(
        batch_size=1, num_kv_heads=1, head_dim=128, max_seq_len=256, sink_len=4, page_size=16, min_cross_level=4,
        device=torch.device("cpu"), kv_dtype=torch.float32, acc_dtype=torch.float32, cross_dtype=torch.float32,
        rope_theta=1_000_000.0,
    )
    k_p64 = torch.zeros((1, 1, 200, 128), dtype=torch.float32)
    v_p64 = torch.zeros((1, 1, 200, 128), dtype=torch.float32)
    # 7 distractor pages with huge fast-plane (j=0) RoPE outliers; needle on page 3 in slow plane (j=60)!
    for pg in range(8):
        t0 = 4 + pg * 16
        if pg == 3:
            k_p64[0, 0, t0 + 5, 60] = 6.0
            v_p64[0, 0, t0 + 5, 0] = 5.0
        else:
            k_p64[0, 0, t0, 0] = 100.0
            k_p64[0, 0, t0 + 1, 0] = -100.0
    st_p64.append_tokens(k_p64, v_p64)
    q_p64 = torch.zeros((1, 1, 1, 128), dtype=torch.float32)
    q_p64[0, 0, 0, 0] = 1.0
    q_p64[0, 0, 0, 60] = 1.0
    _, fr_p64 = select_decode_frontier_step1_batched_v80(
        q_p64, st_p64, torch.tensor([[199]], dtype=torch.int64), local_window=64, b_open=2, beam_width=2,
    )
    opened_p64 = fr_p64.open_pages[0, 0, 0][fr_p64.open_valid[0, 0, 0]].tolist()
    assert 3 in opened_p64, f"Lean #64 protected64 failed to open slow-band needle page 3: {opened_p64}"

    # FP32 parity check against FP64 Lean #63 reference
    assert ref_a7_f64 is not None
    q32, k32, v32 = q.float(), k.float(), v.float()
    cfg32 = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=512, sink_len=4, local_window=32, page_size=16,
        min_cross_level=4, middle_b_open=4, anchor_b_open=6, prefill_q_chunk=64, use_cuda_graph=False,
    )
    c32 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=h_kv, head_dim=d_h,
        config=cfg32, device=torch.device("cpu"), kv_dtype=torch.float32,
    )
    ol32, nl32 = c32.layers[0].append_tokens(k32, v32)
    out32 = run_incremental_bridge_attn_v80(q32, c32.layers[0], ol32, nl32, layer_idx=0, n_layers=4, config=cfg32)
    assert float((out32.double() - ref_a7_f64).abs().max()) <= 1.0e-4

    # Token-by-token incremental decode (100 prefill + 185 steps crossing 128 and 256!) vs full prefill
    cfg_inc = BridgeDecodeConfigV80(
        arm="A8", max_seq_len=512, sink_len=4, local_window=32, page_size=16,
        min_cross_level=3, middle_b_open=4, anchor_b_open=6, calib_table=cal_tbl,
        prefill_q_chunk=64, use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_full = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=h_kv, head_dim=d_h,
        config=cfg_inc, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    olf, nlf = c_full.layers[0].append_tokens(k, v)
    o_full = run_incremental_bridge_attn_v80(q, c_full.layers[0], olf, nlf, layer_idx=0, n_layers=4, config=cfg_inc)

    c_inc = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=h_kv, head_dim=d_h,
        config=cfg_inc, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    ol0, nl0 = c_inc.layers[0].append_tokens(k[:, :, :100, :], v[:, :, :100, :])
    parts = [
        run_incremental_bridge_attn_v80(
            q[:, :, :100, :], c_inc.layers[0], ol0, nl0, layer_idx=0, n_layers=4, config=cfg_inc
        )
    ]
    for t in range(100, t_len):
        olt, nlt = c_inc.layers[0].append_tokens(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :])
        parts.append(
            run_incremental_bridge_attn_v80(
                q[:, :, t : t + 1, :], c_inc.layers[0], olt, nlt, layer_idx=0, n_layers=4, config=cfg_inc
            )
        )
    o_inc = torch.cat(parts, dim=2)
    assert float((o_inc - o_full).abs().max()) <= 1.0e-13

    # Strict 0.0 future-token causality + empty-query no-op + missing calib layer fallback
    k_pert = k.clone()
    v_pert = v.clone()
    k_pert[:, :, 150:, :] += 7.5
    v_pert[:, :, 150:, :] -= 4.2
    c_caus = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=h_kv, head_dim=d_h,
        config=cfg_inc, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    olc, nlc = c_caus.layers[0].append_tokens(k_pert, v_pert)
    o_caus = run_incremental_bridge_attn_v80(q, c_caus.layers[0], olc, nlc, layer_idx=0, n_layers=4, config=cfg_inc)
    assert float((o_caus[:, :, :150, :] - o_full[:, :, :150, :]).abs().max()) == 0.0
    o_empty = run_incremental_bridge_attn_v80(
        q[:, :, :0, :], c_caus.layers[0], nlc, nlc, layer_idx=1, n_layers=4, config=cfg_inc
    )
    assert o_empty.shape == (1, h_q, 0, d_h)


def test_heterogeneous_left_padded_batch_parity() -> None:
    """Prove left-padded B=2 prefill + decode matches standalone B=1 to <=1e-13 FP64."""
    torch.manual_seed(99)
    h_q, h_kv, d_h = 4, 2, 16
    q0 = torch.randn(1, h_q, 90, d_h, dtype=torch.float64) * 0.5
    k0 = torch.randn(1, h_kv, 90, d_h, dtype=torch.float64) * 0.5
    v0 = torch.randn(1, h_kv, 90, d_h, dtype=torch.float64) * 0.5
    q1 = torch.randn(1, h_q, 65, d_h, dtype=torch.float64) * 0.5
    k1 = torch.randn(1, h_kv, 65, d_h, dtype=torch.float64) * 0.5
    v1 = torch.randn(1, h_kv, 65, d_h, dtype=torch.float64) * 0.5

    cfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=256, sink_len=4, local_window=16, page_size=16,
        min_cross_level=2, middle_b_open=2, anchor_b_open=3,
        prefill_q_chunk=32, use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )

    def _run_solo(qs: Tensor, ks: Tensor, vs: Tensor) -> Tensor:
        c = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=h_kv, head_dim=d_h,
            config=cfg, device=torch.device("cpu"), kv_dtype=torch.float64,
        )
        ol, nl = c.layers[0].append_tokens(ks[:, :, :-3, :], vs[:, :, :-3, :])
        o_p = run_incremental_bridge_attn_v80(
            qs[:, :, :-3, :], c.layers[0], ol, nl, layer_idx=0, n_layers=2, config=cfg
        )
        outs = [o_p]
        for s in range(3):
            idx = int(qs.size(2)) - 3 + s
            ols, nls = c.layers[0].append_tokens(ks[:, :, idx : idx + 1, :], vs[:, :, idx : idx + 1, :])
            outs.append(
                run_incremental_bridge_attn_v80(
                    qs[:, :, idx : idx + 1, :], c.layers[0], ols, nls, layer_idx=0, n_layers=2, config=cfg
                )
            )
        return torch.cat(outs, dim=2)

    solo0 = _run_solo(q0, k0, v0)
    solo1 = _run_solo(q1, k1, v1)

    # Left-pad row 1 by 25 tokens on prefill (87 vs 62 valid), then decode 3 steps!
    pad_n = 25
    q_pref = torch.cat(
        (q0[:, :, :-3, :], torch.cat((torch.zeros(1, h_q, pad_n, d_h, dtype=torch.float64), q1[:, :, :-3, :]), dim=2)),
        dim=0,
    )
    k_pref = torch.cat(
        (k0[:, :, :-3, :], torch.cat((torch.zeros(1, h_kv, pad_n, d_h, dtype=torch.float64), k1[:, :, :-3, :]), dim=2)),
        dim=0,
    )
    v_pref = torch.cat(
        (v0[:, :, :-3, :], torch.cat((torch.zeros(1, h_kv, pad_n, d_h, dtype=torch.float64), v1[:, :, :-3, :]), dim=2)),
        dim=0,
    )
    vm = torch.ones(2, 87, dtype=torch.bool)
    vm[1, :pad_n] = False

    cb = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=2, num_kv_heads=h_kv, head_dim=d_h,
        config=cfg, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    olb, nlb = cb.layers[0].append_tokens(k_pref, v_pref, valid_mask=vm)
    op_b = run_incremental_bridge_attn_v80(
        q_pref, cb.layers[0], olb, nlb, layer_idx=0, n_layers=2, config=cfg, valid_mask=vm
    )
    dec_b = []
    for s in range(3):
        qs_b = torch.cat((q0[:, :, 87 + s : 88 + s, :], q1[:, :, 62 + s : 63 + s, :]), dim=0)
        ks_b = torch.cat((k0[:, :, 87 + s : 88 + s, :], k1[:, :, 62 + s : 63 + s, :]), dim=0)
        vs_b = torch.cat((v0[:, :, 87 + s : 88 + s, :], v1[:, :, 62 + s : 63 + s, :]), dim=0)
        ols, nls = cb.layers[0].append_tokens(ks_b, vs_b)
        dec_b.append(run_incremental_bridge_attn_v80(qs_b, cb.layers[0], ols, nls, layer_idx=0, n_layers=2, config=cfg))
    dec_cat = torch.cat(dec_b, dim=2)

    row0_all = torch.cat((op_b[0:1], dec_cat[0:1]), dim=2)
    row1_all = torch.cat((op_b[1:2, :, pad_n:, :], dec_cat[1:2]), dim=2)
    assert float((row0_all - solo0).abs().max()) <= 1.0e-13
    assert float((row1_all - solo1).abs().max()) <= 1.0e-13
    assert float(op_b[1:2, :, :pad_n, :].abs().max()) == 0.0


def test_triton_interpret_parity_both_kernels_and_both_cross_paths() -> None:
    """Run BOTH Triton decode kernels under TRITON_INTERPRET=1 verifying raw-KV lvl<L_c & stored C_g lvl>=L_c!"""
    script = """
import os, torch
os.environ["TRITON_INTERPRET"] = "1"
from chord_v80.dense_bridge.adaptive_frontier import select_adaptive_frontier_v80
from chord_v80.dense_bridge.minimax_math import build_per_query_cover_v80
from chord_v80.dense_bridge_decode.cache import IncrementalDyadicBridgeCacheV80
from chord_v80.dense_bridge_decode.config import BridgeDecodeConfigV80
from chord_v80.dense_bridge_decode.triton_decode_kernels import (
    _bridge_decode_pytorch_fallback_v80,
    minimax_decode_bridge_attn_v80,
)
from chord_v80.dense_bridge_decode.triton_decode_src import _load_triton_decode_module_v80

torch.manual_seed(17)
mod = _load_triton_decode_module_v80()
assert mod is not None
B, Hq, Hkv, T, D = 1, 2, 1, 116, 64
cfg = BridgeDecodeConfigV80(
    arm="A7", max_seq_len=128, sink_len=4, local_window=16, page_size=16,
    min_cross_level=2, middle_b_open=1, anchor_b_open=1, use_cuda_graph=False,
)
for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 5e-3)):
    q = (torch.randn(B, Hq, T, D) * 0.35).to(dt)
    k = (torch.randn(B, Hkv, T, D) * 0.35).to(dt)
    v = (torch.randn(B, Hkv, T, D) * 0.35).to(dt)
    cache = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=B, num_kv_heads=Hkv, head_dim=D,
        config=cfg, device=torch.device("cpu"), kv_dtype=dt,
    )
    st = cache.layers[0]
    st.append_tokens(k, v)
    tv = st.as_dyadic_tree_view()
    # T=116 -> p_hi=6 (binary 110): lvl=2 stored C_g + lvl=1 raw KV -> exercises BOTH cross paths!
    qs, qe = T - 2, T
    cov = build_per_query_cover_v80(q_start=qs, q_end=qe, local_window=16, tree=tv, device=torch.device("cpu"))
    q_sub = q[:, :, qs:qe, :]
    fr = select_adaptive_frontier_v80(
        q_sub.to(torch.float32) * (D ** -0.5), st.k_buf[:, :, :T, :], tv, cov,
        b_open=1, gate_by_alarm=True, width_escalate_thresh=2.0, max_precompute_nodes=0,
    )
    q_pos = torch.arange(qs, qe, dtype=torch.int64).unsqueeze(0)
    p_hi = cov.p_hi_q.unsqueeze(0)
    for use_cross in (True, False):
        ref = _bridge_decode_pytorch_fallback_v80(
            q_sub, st, q_pos, p_hi, fr.closed_nodes, fr.closed_valid, fr.closed_lo,
            fr.closed_width, fr.closed_bar_x, fr.open_pages, fr.open_valid,
            local_window=16, use_cross_moment=use_cross,
        )
        tri = minimax_decode_bridge_attn_v80(
            q_sub, st, q_pos, p_hi, fr.closed_nodes, fr.closed_valid, fr.closed_lo,
            fr.closed_width, fr.closed_bar_x, fr.open_pages, fr.open_valid,
            local_window=16, use_cross_moment=use_cross, use_cuda_graph=False, triton_mod=mod,
        )
        err_o = float((tri["o_out"] - ref["o_out"]).abs().max())
        err_lse = float((tri["lse_out"] - ref["lse_out"]).abs().max())
        assert err_o <= tol, f"dt={dt} cross={use_cross} err_o={err_o} > {tol}"
        assert err_lse <= tol * 5.0, f"dt={dt} cross={use_cross} err_lse={err_lse}"
print("INTERPRET_OK")
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "INTERPRET_OK" in proc.stdout


def test_cuda_graph_decode_cache_default_stream_persistent_ptr_and_lru(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero-clone persistent-pointer binding, default-stream safety, 0 cur_len thrashing, and LRU eviction."""
    assert not can_use_triton_decode_v80(torch.zeros(1, 2, 4, 64))
    assert not can_use_triton_decode_v80(torch.zeros(1, 2, 4, 32))
    clear_decode_cuda_graph_cache_v80()

    # Deterministic stream-aware fake CUDA graph harness testing EVERY branch of _CUDAGraphDecodeCacheV80!
    class _FakeStream:
        def __init__(self, sid: int) -> None:
            self.cuda_stream = sid

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeStream) and self.cuda_stream == other.cuda_stream

    def_s = _FakeStream(0)
    side_s = _FakeStream(777)
    cur_stream_ref = [def_s]
    capturing_ref = [False]
    recorded_streams: list[Any] = []

    class _FakeCUDAGraph:
        def __init__(self) -> None:
            self.fn: Any = None
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            if self.fn is not None:
                self.fn()

    class _FakeGraphCtx:
        def __init__(self, graph: _FakeCUDAGraph, pool: Any = None, stream: Any = None) -> None:
            del pool
            if stream is not None and getattr(stream, "cuda_stream", -1) == 0:
                raise RuntimeError("Cannot capture on default stream when stream!=None!")
            recorded_streams.append(stream)
            self.graph = graph

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            del args

    class _CudaLikeTensor(Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _as_cuda(t: Tensor) -> Tensor:
        return t.as_subclass(_CudaLikeTensor)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeCUDAGraph, raising=False)
    monkeypatch.setattr(torch.cuda, "graph", _FakeGraphCtx, raising=False)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: 1234, raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream(999), raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur_stream_ref[0], raising=False)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: def_s, raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing_ref[0], raising=False)

    gcache = _CUDAGraphDecodeCacheV80(max_entries=2, max_bytes=4096)
    p_buf = _as_cuda(torch.arange(16, dtype=torch.float32))

    def _op(p: Tensor, d: Tensor) -> tuple[Tensor, ...]:
        out_buf = torch.empty_like(d)
        out_buf.copy_(p[:4] + d)
        return (out_buf,)

    # Default stream: must pass a non-default per-device capture stream! 1 miss + 5 hits across changing dynamic values!
    for step in range(6):
        d_in = _as_cuda(torch.full((4,), float(step), dtype=torch.float32))
        out_t = gcache.run_or_capture(("k0",), (p_buf,), (d_in,), _op, enable_graph=True)[0]
        if step == 0:
            # Wire real replay callback onto captured graph to verify replay reads mutated static_dyn!
            slot = next(iter(gcache._slots.values()))
            s_dyn = slot["dyn_in"][0]
            s_out = slot["out"][0]
            slot["graph"].fn = lambda _p=p_buf, _d=s_dyn, _o=s_out: _o.copy_(_p[:4] + _d)
        else:
            assert torch.allclose(out_t, p_buf[:4] + float(step))
    assert gcache.misses == 1
    assert gcache.hits == 5
    assert len(recorded_streams) == 1 and getattr(recorded_streams[0], "cuda_stream", 0) == 999
    assert gcache.total_bytes > 0

    # Non-default stream: must pass stream=side_s!
    cur_stream_ref[0] = side_s
    d_side = _as_cuda(torch.ones(4, dtype=torch.float32))
    _ = gcache.run_or_capture(("k0",), (p_buf,), (d_side,), _op, enable_graph=True)
    assert recorded_streams[-1] is side_s
    assert gcache.misses == 2

    # 3rd distinct key triggers LRU eviction (max_entries=2)
    _ = gcache.run_or_capture(("k1",), (p_buf,), (d_side,), _op, enable_graph=True)
    assert len(gcache._slots) == 2

    # Oversized dynamic input bypasses graph cleanly
    d_big = _as_cuda(torch.zeros(2048, dtype=torch.float32))
    r_big = gcache.run_or_capture(("k_big",), (p_buf,), (d_big,), lambda p, d: (d + 1.0,), enable_graph=True)
    assert r_big[0].shape == (2048,)

    # Capturing bypass + enable_graph=False bypass
    capturing_ref[0] = True
    r_cap = gcache.run_or_capture(("k0",), (p_buf,), (d_side,), _op, enable_graph=True)
    assert r_cap[0].shape == (4,)
    capturing_ref[0] = False
    r_off = gcache.run_or_capture(("k0",), (p_buf,), (d_side,), _op, enable_graph=False)
    assert r_off[0].shape == (4,)

    gcache.clear()
    assert gcache.total_bytes == 0 and gcache.hits == 0 and gcache.misses == 0


def test_transpiler_generation_and_choice_scoring_dense_and_chord() -> None:
    """Verify 0 dense softmax calls when transpiled, restore, generate_batched_v80, and score_choices_batched_v80."""
    torch.manual_seed(2026)
    model = _SyntheticQwen2LM(
        vocab_size=96, d_model=32, n_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, use_qk_norm=True
    ).double()
    model.eval()
    cfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=128, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=2, anchor_b_open=4,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )

    # Left-padded batch B=2: row 0 has 10 valid tokens, row 1 has 6 valid tokens (4 left pads)
    prompt = torch.tensor(
        [[5, 12, 19, 23, 31, 40, 44, 51, 62, 70], [0, 0, 0, 0, 8, 15, 22, 33, 41, 55]], dtype=torch.int64
    )
    mask = torch.tensor([[1] * 10, [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.int64)

    # 1. Dense generation + scoring
    out_dense = generate_batched_v80(
        model,
        prompt,
        mask,
        max_new_tokens=5,
        eos_token_id=[95],
        pad_token_id=0,
        vocab_chunk_size=32,
        early_stop_check_every=2,
    )
    assert out_dense["is_transpiled_chord"] is False
    assert out_dense["generated_ids"].shape == (2, 5)
    assert out_dense["full_ids"].shape == (2, 15)
    assert all(lay.self_attn.dense_calls > 0 for lay in model.model.layers)

    # Reset counters & transpile in context manager!
    for lay in model.model.layers:
        lay.self_attn.dense_calls = 0

    with transpile_qwen2_to_chord_bridge_v80(model, config=cfg) as wrapper:
        assert wrapper.state_memory_bytes(batch_size=2)["total_bytes"] == wrapper.allocate_cache(batch_size=2).nbytes()
        model.model.seen_attn_masks.clear()

        # Generate with transpiled Chord (left-padded B=2) vs standalone B=1!
        out_chord = generate_batched_v80(
            model, prompt, mask, max_new_tokens=6, eos_token_id=None, pad_token_id=0, vocab_chunk_size=32
        )
        assert out_chord["is_transpiled_chord"] is True
        assert out_chord["state_vram_gib"] > 0.0
        assert all(m is None for m in model.model.seen_attn_masks)  # ZERO 4D mask!
        assert all(lay.self_attn.dense_calls == 0 for lay in model.model.layers)  # ZERO dense softmax!

        solo_r1 = generate_batched_v80(
            model, prompt[1:2, 4:], None, max_new_tokens=6, vocab_chunk_size=32
        )
        assert torch.equal(out_chord["generated_ids"][1:2], solo_r1["generated_ids"])

        # Direct user forward with 2D attention_mask -> backbone pre-hook strips it!
        c_dir = wrapper.allocate_cache(batch_size=2)
        model.model.seen_attn_masks.clear()
        with torch.no_grad():
            _ = model(input_ids=prompt, attention_mask=mask, past_key_values=c_dir, use_cache=True)
        assert model.model.seen_attn_masks == [None]

        # Stateless ephemeral forward without cache
        with torch.no_grad():
            _ = model(input_ids=prompt[:, :4], use_cache=False)

        # Single-token choice scoring (MMLU A/B/C/D): exact FP64 parity vs naive full logits!
        choices_1 = [[[10], [20], [30], [40]], [[11], [21], [31], [41]]]
        sc_1 = score_choices_batched_v80(model, prompt, choices_1, attention_mask=mask, vocab_chunk_size=32)
        c_ref1 = wrapper.allocate_cache(batch_size=2)
        c_ref1.active_valid_mask = mask.bool()
        ref_pos = (mask.cumsum(dim=1) - 1).clamp_min(0)
        with torch.no_grad():
            ref_log1 = F.log_softmax(
                model(input_ids=prompt, position_ids=ref_pos, past_key_values=c_ref1, use_cache=True).logits[:, -1, :],
                dim=-1,
            )
        tgt1 = torch.tensor([[10, 20, 30, 40], [11, 21, 31, 41]], dtype=torch.int64)
        assert float((sc_1 - ref_log1.gather(-1, tgt1)).abs().max().item()) <= 1.0e-12

        # Multi-token choice scoring (ARC-Challenge): prefix-shared snapshot parity vs full concat!
        choices_m = [
            [[10, 11, 12], [20, 21], [30, 31, 32, 33]],
            [[14, 15], [24, 25, 26], [34]],
        ]
        sc_m = score_choices_batched_v80(
            model, prompt, choices_m, attention_mask=mask, vocab_chunk_size=32, length_normalize=False
        )
        sc_m_norm = score_choices_batched_v80(
            model, prompt, choices_m, attention_mask=mask, vocab_chunk_size=32, length_normalize=True
        )
        # Verify row 0 choice 0 against fresh full concat forward!
        ch00 = torch.tensor([[10, 11, 12]], dtype=torch.int64)
        full00 = torch.cat((prompt[0:1], ch00), dim=1)
        c_full00 = wrapper.allocate_cache(batch_size=1)
        with torch.no_grad():
            lg00 = model(input_ids=full00, past_key_values=c_full00, use_cache=True).logits[:, 9:12, :]
            lp00 = F.log_softmax(lg00, dim=-1).gather(-1, ch00.unsqueeze(-1)).squeeze(-1).sum()
        assert abs(float(sc_m[0, 0].item()) - float(lp00.item())) <= 1.0e-12
        assert abs(float(sc_m_norm[0, 0].item()) - float(lp00.item()) / 3.0) <= 1.0e-12
        assert all(lay.self_attn.dense_calls == 0 for lay in model.model.layers)

    # After exiting context manager, original dense forward is restored!
    with torch.no_grad():
        _ = model(input_ids=prompt[:, :4])
    assert all(lay.self_attn.dense_calls == 1 for lay in model.model.layers)

    # Also test no-pos-emb model + logits-only model + early-stop EOS + validation errors
    m_nopos = _SyntheticQwen2LM(
        vocab_size=64, d_model=16, n_layers=1, num_heads=2, num_kv_heads=1, head_dim=8, pass_pos_emb=False
    )
    with transpile_qwen2_to_chord_bridge_v80(m_nopos, config=cfg):
        with torch.no_grad():
            _ = m_nopos(input_ids=torch.tensor([[1, 2, 3, 4]]))
    lo_wrap = _LogitsOnlyWrapper(m_nopos)
    gen_lo = generate_batched_v80(
        lo_wrap, torch.tensor([[1, 2, 3]]), max_new_tokens=3, eos_token_id=0, early_stop_check_every=1
    )
    assert gen_lo["generated_ids"].shape[0] == 1
    sc_lo1 = score_choices_batched_v80(lo_wrap, torch.tensor([[1, 2, 3]]), [[[4], [5]]])
    sc_lom = score_choices_batched_v80(lo_wrap, torch.tensor([[1, 2, 3]]), [[[4, 5], [6, 7, 8]]], length_normalize=True)
    assert sc_lo1.shape == (1, 2) and sc_lom.shape == (1, 2)
    with pytest.raises(ValueError):
        generate_batched_v80(lo_wrap, torch.tensor([[1, 2]]), max_new_tokens=0)
    with pytest.raises(ValueError):
        score_choices_batched_v80(lo_wrap, torch.tensor([[1, 2]]), [])
    with pytest.raises(ValueError):
        score_choices_batched_v80(lo_wrap, torch.tensor([[1, 2]]), [[[]]])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_4dtype_fakecuda_purity_zero_traps_zero_quadratic_zero_vocab_alloc(dtype: torch.dtype) -> None:
    """Gate 5: 4-dtype FakeTensorMode(device='cuda') purity audit: 0 lift_fresh, 0 nonzero, 0 [B,H,T,T], 0 [B*T,V]."""
    bad_ops: list[str] = []
    t_len = 52
    vocab_sz = 64
    v_chunk = 32

    class _PurityMode(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = {} if kwargs is None else kwargs
            name = str(func)
            if any(tok in name for tok in ("lift_fresh", "nonzero", "linalg")):
                bad_ops.append(f"forbidden_op:{name}")
            out = func(*args, **kwargs)
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for o in outs:
                if isinstance(o, Tensor):
                    sh = tuple(int(s) for s in o.shape)
                    if len(sh) == 4 and sh[-1] >= t_len and sh[-2] >= t_len:
                        bad_ops.append(f"quadratic_4d:{name}:{sh}")
                    if sh and sh[-1] == vocab_sz and o.numel() >= t_len * vocab_sz:
                        bad_ops.append(f"full_vocab:{name}:{sh}")
            return out

    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with FakeTensorMode(), torch.device("cuda"):
            dev = torch.device("cuda")
            model = _SyntheticQwen2LM(
                vocab_size=vocab_sz, d_model=16, n_layers=1, num_heads=2, num_kv_heads=1, head_dim=8
            )
            cfg = BridgeDecodeConfigV80(
                arm="A7", max_seq_len=64, sink_len=4, local_window=16, page_size=16,
                min_cross_level=1, middle_b_open=1, anchor_b_open=1,
                prefill_q_chunk=32, use_cuda_graph=False, kv_dtype=dtype,
            )
            prompt = torch.ones((1, t_len), device=dev, dtype=torch.int64)
            choices_1 = [[torch.ones((1,), device=dev, dtype=torch.int64) for _ in range(3)]]
            choices_m = [
                [torch.ones((2,), device=dev, dtype=torch.int64), torch.ones((2,), device=dev, dtype=torch.int64)]
            ]
            with transpile_qwen2_to_chord_bridge_v80(model, config=cfg), _PurityMode():
                gen = generate_batched_v80(model, prompt, max_new_tokens=2, vocab_chunk_size=v_chunk)
                sc1 = score_choices_batched_v80(model, prompt, choices_1, vocab_chunk_size=v_chunk)
                scm = score_choices_batched_v80(model, prompt, choices_m, vocab_chunk_size=v_chunk)
                assert gen["generated_ids"].shape == (1, 2)
                assert sc1.shape == (1, 3)
                assert scm.shape == (1, 2)
    finally:
        torch.set_default_dtype(prev_dt)
    assert not bad_ops, f"FakeCUDA purity violations ({dtype}): {bad_ops}"


def test_sm89_ptxas_zero_spills_and_mma_sync_subprocess() -> None:
    """Compile ALL 18 generic Triton decode kernels for sm_89 in a clean subprocess: assert 0/0 spills & mma.sync."""
    script = """
import subprocess, tempfile
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from chord_v80.dense_bridge_decode.triton_decode_src import _load_triton_decode_module_v80

mod = _load_triton_decode_module_v80()
ptxas = str(next(Path(triton.__file__).parent.rglob("ptxas")))
target = GPUTarget("cuda", 89, 32)
for dt_p in ("*bf16", "*fp16", "*fp32"):
    c_p = "*fp32" if dt_p == "*fp16" else dt_p
    for d_head in (64, 128):
        sig1 = {
            "Q_ptr": dt_p, "K_ptr": dt_p, "V_ptr": dt_p,
            "PHI_Q_ptr": "*i64", "Q_POS_ptr": "*i64", "ROW_TLEN_ptr": "*i64",
            "O_OUT_ptr": "*fp32", "M_OUT_ptr": "*fp32", "L_OUT_ptr": "*fp32", "HAS_OUT_ptr": "*i8",
            "Q_len": "i32", "Max_T": "i32", "H_q": "i32", "H_kv": "i32", "G_rep": "i32",
            "Sink_len": "i32", "Page_sz": "i32", "scale_f": "fp32",
        }
        res1 = triton.compile(
            ASTSource(fn=mod._triton_decode_phase1_tc_kernel, signature=sig1,
                      constexprs={"BLOCK_M": 16, "BLOCK_N": 16, "D_HEAD": d_head}),
            target=target, options={"num_warps": 4, "num_stages": 2},
        )
        assert "mma.sync" in res1.asm["ptx"], f"Missing mma.sync for Phase1 {dt_p} D={d_head}"
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
            f.write(res1.asm["ptx"]); f.flush()
            cmd1 = [ptxas, "-v", "-arch=sm_89", f.name, "-o", "/dev/null"]
            out = subprocess.run(cmd1, capture_output=True, text=True)
        z_sp = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
        assert out.returncode == 0 and z_sp in out.stderr
        bk = 8 if d_head == 64 else 16
        for use_cross in (False, True):
            sig2 = {
                "Q_ptr": dt_p, "K_ptr": dt_p, "V_ptr": dt_p,
                "CNT_ptr": "*fp32", "VSUM_ptr": "*fp32", "KMEAN_ptr": "*fp32",
                "CONST_ptr": "*i8", "CCENT_HI_ptr": c_p,
                "NODE_LVL_ptr": "*i64", "NODE_START_ptr": "*i64",
                "CNODES_ptr": "*i64", "CVALID_ptr": "*i8",
                "CLO_ptr": "*fp32", "CWIDTH_ptr": "*fp32", "CBARX_ptr": "*fp32", "CCAL_ptr": "*fp32",
                "OPAGES_ptr": "*i64", "OVALID_ptr": "*i8",
                "Q_POS_ptr": "*i64", "ROW_TLEN_ptr": "*i64", "HAS_IN_ptr": "*i8",
                "O_OUT_ptr": "*fp32", "LSE_OUT_ptr": "*fp64", "M_OUT_ptr": "*fp32", "L_OUT_ptr": "*fp32",
                "Q_len": "i32", "Max_T": "i32", "H_q": "i32", "H_kv": "i32", "G_rep": "i32",
                "N_nodes": "i32", "N_cross": "i32", "Cross_start_off": "i32", "Min_cross_lvl": "i32",
                "F_closed": "i32", "B_open": "i32", "Sink_len": "i32", "Page_sz": "i32", "scale_f": "fp32",
            }
            res2 = triton.compile(
                ASTSource(fn=mod._triton_decode_phase23_kernel, signature=sig2,
                          constexprs={"USE_CROSS": use_cross, "BLOCK_N": 16, "BLOCK_K": bk, "D_HEAD": d_head}),
                target=target, options={"num_warps": 4, "num_stages": 2, "maxnreg": 255},
            )
            with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
                f.write(res2.asm["ptx"]); f.flush()
                cmd = [ptxas, "-v", "-arch=sm_89", f.name, "-o", "/dev/null"]
                out = subprocess.run(cmd, capture_output=True, text=True)
            assert out.returncode == 0 and z_sp in out.stderr
print("PTXAS_SM89_18OF18_ZERO_SPILLS_OK")
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["TRITON_INTERPRET"] = "0"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PTXAS_SM89_18OF18_ZERO_SPILLS_OK" in proc.stdout


def test_competency_eval_backend_contract_compatibility() -> None:
    """Verify seamless 4-symbol integration with Track B ``chord_v80.competency_eval.backend``."""
    from chord_v80.competency_eval.backend import CompetencyBridgeConfigV80, resolve_decode_backend_v80

    backend = resolve_decode_backend_v80(require_live=True)
    assert backend.is_live_bridge_decode is True
    assert backend.name == "chord_v80.dense_bridge_decode"
    live_cfg = CompetencyBridgeConfigV80(min_cross_level=4).to_decode_config(backend.config_cls)
    assert isinstance(live_cfg, BridgeDecodeConfigV80)
    live_cfg.validate()
    assert live_cfg.to_gate11_binding(32768) == CompetencyBridgeConfigV80(min_cross_level=4).to_gate11_binding(32768)


def test_branch_edge_cases_loader_mock_triton_and_generation_extractors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover loader caching, mock-Triton launcher, RoPE shapes, hook pass-through, and generation extractors."""
    import importlib.util

    from chord_v80.dense_bridge_decode.generation import (
        _extract_hidden_and_cache_v80,
        _extract_logits_and_cache_v80,
    )
    from chord_v80.dense_bridge_decode.triton_decode_kernels import minimax_decode_bridge_attn_v80
    from chord_v80.dense_bridge_decode.triton_decode_src import (
        _TRITON_DECODE_MOD_CACHE,
        _load_triton_decode_module_v80,
    )

    # 1. triton_decode_src in-process loader (atomic write + cache hit + ImportError + spec None + FakeTensor)
    m1 = _load_triton_decode_module_v80()
    m2 = _load_triton_decode_module_v80()
    assert m1 is not None and m1 is m2
    uniq_src = f"# atomic_write_test_{os.getpid()}\nVAL = 42\n"
    m_uniq = _load_triton_decode_module_v80(uniq_src)
    assert m_uniq is not None and m_uniq.VAL == 42
    _TRITON_DECODE_MOD_CACHE.clear()
    with monkeypatch.context() as mp:
        mp.setattr(importlib.util, "spec_from_file_location", lambda *a, **k: None)
        assert _load_triton_decode_module_v80(uniq_src) is None
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "triton", None)
        assert _load_triton_decode_module_v80("# no_triton_test\n") is None
    with FakeTensorMode():
        assert _load_triton_decode_module_v80() is None
        assert can_use_triton_decode_v80(torch.zeros(1, 2, 4, 64, device="cuda")) is False

    class _CudaSub(Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    assert can_use_triton_decode_v80(torch.zeros(1, 2, 4, 64).as_subclass(_CudaSub)) is True

    # 2. cache.py empty ranges, n_cross_nodes==0 reset/snapshot/restore, and explicit host_valid_counts
    cfg_nc0 = BridgeDecodeConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=10,
        use_cross_moment=False, use_cuda_graph=False,
    )
    c_nc0 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=2, num_kv_heads=1, head_dim=8,
        config=cfg_nc0, device=torch.device("cpu"), kv_dtype=torch.float32,
    )
    st_nc0 = c_nc0.layers[0]
    st_nc0._compute_leaf_range(slice(None), 0, 0)
    st_nc0._merge_parent_range(slice(None), 1, 0, 0, 0)
    st_nc0._zero_node_slice(0, 1, 1)
    snap_empty = st_nc0.snapshot_metadata()
    st_nc0.append_tokens(
        torch.randn(2, 1, 24, 8),
        torch.randn(2, 1, 24, 8),
        valid_mask=torch.tensor([[True] * 24, [False] * 4 + [True] * 20]),
        host_valid_counts=[24, 20],
    )
    st_nc0.restore_metadata(snap_empty)
    c_nc0.reset()
    # Snapshot/restore with min_cross_level=2 across lvl=1 (non-cross) and lvl=2 (cross)
    cfg_mcl2 = BridgeDecodeConfigV80(
        max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=2,
        kv_dtype=torch.float32, acc_dtype=torch.float32,
    )
    c_mcl2 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_mcl2, device=torch.device("cpu"), kv_dtype=torch.float32,
    )
    c_mcl2.layers[0].append_tokens(torch.randn(1, 1, 36, 8), torch.randn(1, 1, 36, 8))
    snap_mcl2 = c_mcl2.snapshot()
    c_mcl2.layers[0].append_tokens(torch.randn(1, 1, 48, 8), torch.randn(1, 1, 48, 8))
    c_mcl2.restore(snap_mcl2)

    # 3. minimax_decode_bridge_attn_v80 mock Triton launcher, unavailable mod RuntimeError, & empty q_len=0 fallback
    calls: list[str] = []

    class _SubscriptKernel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __getitem__(self, _grid: Any) -> Any:
            def _launch(*args: Any, **kw: Any) -> None:
                del args, kw
                calls.append(self.tag)

            return _launch

    class _MockTritonMod:
        _triton_decode_phase1_tc_kernel = _SubscriptKernel("p1")
        _triton_decode_phase23_kernel = _SubscriptKernel("p23")

    cfg0 = BridgeDecodeConfigV80(
        max_seq_len=64, sink_len=0, local_window=16, page_size=16, min_cross_level=10,
        use_cross_moment=False, use_cuda_graph=False,
    )
    c0 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=64,
        config=cfg0, device=torch.device("cpu"), kv_dtype=torch.float32,
    )
    st0 = c0.layers[0]
    st0.append_tokens(torch.randn(1, 1, 20, 64), torch.randn(1, 1, 20, 64))
    q64 = torch.randn(1, 1, 2, 64)
    z_i = torch.zeros(1, 1, 2, 1, dtype=torch.int64)
    z_b = torch.zeros(1, 1, 2, 1, dtype=torch.bool)
    z_f = torch.zeros(1, 1, 2, 1, dtype=torch.float32)
    q_pos = torch.tensor([[18, 19]], dtype=torch.int64)
    p_hi = torch.zeros(1, 2, dtype=torch.int64)
    _ = minimax_decode_bridge_attn_v80(
        q64, st0, q_pos, p_hi, z_i, z_b, z_f, z_f, z_f, z_i, z_b,
        local_window=0, use_cross_moment=False, calib_log_bias=z_f, use_cuda_graph=False, triton_mod=None,
    )
    _ = minimax_decode_bridge_attn_v80(
        q64[:, :, :0, :], st0, q_pos[:, :0], p_hi[:, :0],
        z_i[:, :, :0, :], z_b[:, :, :0, :], z_f[:, :, :0, :], z_f[:, :, :0, :], z_f[:, :, :0, :],
        z_i[:, :, :0, :], z_b[:, :, :0, :],
        local_window=16, use_cross_moment=False, use_cuda_graph=False, triton_mod=None,
    )
    _ = minimax_decode_bridge_attn_v80(
        q64, st0, q_pos, p_hi, z_i, z_b, z_f, z_f, z_f, z_i, z_b,
        local_window=16, use_cross_moment=False, calib_log_bias=z_f, use_cuda_graph=False, triton_mod=_MockTritonMod(),
    )
    assert calls == ["p1", "p23"]
    with monkeypatch.context() as mp:
        import chord_v80.dense_bridge_decode.triton_decode_kernels as tdk

        mp.setattr(tdk, "can_use_triton_decode_v80", lambda *_a, **_k: True)
        mp.setattr(tdk, "_load_triton_decode_module_v80", lambda *_a, **_k: None)
        with pytest.raises(RuntimeError):
            minimax_decode_bridge_attn_v80(
                q64, st0, q_pos, p_hi, z_i, z_b, z_f, z_f, z_f, z_i, z_b,
                local_window=16, use_cross_moment=False, use_cuda_graph=False,
            )

    # 3. _broadcast_rope_v80 2D/3D/4D + hf_transpiler 1D position_ids, valid_mask no pos_emb, double install/restore
    c2, s2 = _broadcast_rope_v80(torch.ones(4, 8), torch.zeros(4, 8), torch.float32)
    assert c2.shape == (1, 1, 4, 8) and s2.shape == (1, 1, 4, 8)
    c4, s4 = _broadcast_rope_v80(torch.ones(1, 1, 4, 8), torch.zeros(1, 1, 4, 8), torch.float32)
    assert c4.shape == (1, 1, 4, 8) and s4.shape == (1, 1, 4, 8)

    m_np = _SyntheticQwen2LM(
        vocab_size=32, d_model=16, n_layers=1, num_heads=2, num_kv_heads=1, head_dim=8, pass_pos_emb=False
    )
    cfg_np = BridgeDecodeConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=1, use_cuda_graph=False
    )
    w_np = transpile_qwen2_to_chord_bridge_v80(m_np, config=cfg_np)
    w_np._install()  # idempotent no-op
    c_np = w_np.allocate_cache(batch_size=2)
    c_np.active_valid_mask = torch.tensor([[True, True, True], [False, False, False]])  # row 1 all-masked (n_val==0!)
    with torch.no_grad():
        _ = m_np(input_ids=torch.tensor([[1, 2, 3], [0, 0, 0]]), past_key_values=c_np, use_cache=True)
        # 1D position_ids works; 4D attention_mask fails closed (P0-4)!
        c_np2 = w_np.allocate_cache(batch_size=1)
        _ = m_np(
            input_ids=torch.tensor([[1, 2, 3]]),
            position_ids=torch.tensor([0, 1, 2]),
            past_key_values=c_np2,
            use_cache=True,
        )
        with pytest.raises(ValueError, match="4D attention_mask"):
            _ = m_np(
                input_ids=torch.tensor([[1, 2, 3]]),
                attention_mask=torch.ones(1, 1, 3, 3),
                past_key_values=c_np2,
                use_cache=True,
            )
    w_np.restore()
    w_np.restore()  # idempotent no-op

    # 4. generation extractors (Tensor / tuple / invalid) + cache_factory + early-stop EOS break + 1-tok choice col
    t_x = torch.zeros(1, 2, 4)
    assert _extract_hidden_and_cache_v80(t_x) == (t_x, None)
    assert _extract_hidden_and_cache_v80((t_x, "pkv")) == (t_x, "pkv")
    assert _extract_logits_and_cache_v80(t_x) == (t_x, None)
    assert _extract_logits_and_cache_v80((t_x, "pkv")) == (t_x, "pkv")
    with pytest.raises(RuntimeError):
        _extract_hidden_and_cache_v80("bad")
    with pytest.raises(RuntimeError):
        _extract_logits_and_cache_v80("bad")

    # Force immediate EOS break on step 0 (all logits favor token 7 == eos_token_id!)
    with torch.no_grad():
        m_np.lm_head.weight.zero_()
        m_np.lm_head.weight[7, 0] = 10.0
        m_np.model.norm.weight.zero_()
        m_np.model.norm.bias.fill_(1.0)
    with transpile_qwen2_to_chord_bridge_v80(m_np, config=cfg_np) as w_eos:
        out_eos = generate_batched_v80(
            m_np,
            torch.tensor([[1, 2, 3]]),
            max_new_tokens=6,
            cache_factory=lambda b, dev, dt: w_eos.allocate_cache(batch_size=b, device=dev, dtype=dt),
            eos_token_id=7,
            early_stop_check_every=1,
        )
        assert int(out_eos["generated_ids"].size(1)) == 1
        # Multi-token choice scoring where choice 0 has max_k==1 while choice 1 has max_k==2!
        sc_mix = score_choices_batched_v80(m_np, torch.tensor([[1, 2, 3]]), [[[4], [5, 6]]])
        assert sc_mix.shape == (1, 2)
        with pytest.raises(ValueError):
            score_choices_batched_v80(m_np, torch.tensor([[1, 2], [3, 4]]), [[[1]], [[2], [3]]])

    # 5. HF 5.27+ cache= kwarg, layer_types mask-bypass dict, Cache methods, and _dense_cache_nbytes_v80
    from types import SimpleNamespace

    from chord_v80.dense_bridge_decode.generation import _cache_kwarg_name_v80, _dense_cache_nbytes_v80

    t4 = torch.zeros(1, 2, 4, 8, dtype=torch.float32)
    assert _dense_cache_nbytes_v80(None) == 0
    assert _dense_cache_nbytes_v80(c_mcl2) == c_mcl2.nbytes()
    assert _dense_cache_nbytes_v80(SimpleNamespace(layers=[SimpleNamespace(keys=t4, values=t4)])) == 2 * t4.nbytes
    assert _dense_cache_nbytes_v80(SimpleNamespace(key_cache=[t4], value_cache=[t4])) == 2 * t4.nbytes
    assert _dense_cache_nbytes_v80(((t4, t4),)) == 2 * t4.nbytes
    assert _dense_cache_nbytes_v80({0: (t4, t4)}) == 2 * t4.nbytes
    assert c_mcl2.get_query_offset(0) == c_mcl2.get_seq_length(0)
    assert c_mcl2.get_mask_sizes(3, 0) == (c_mcl2.get_seq_length(0) + 3, 0)

    class _CacheKwargMod(nn.Module):
        def forward(self, input_ids: Tensor, cache: Any = None, **kw: Any) -> Any:
            del input_ids, cache, kw
            return None

    assert _cache_kwarg_name_v80(_CacheKwargMod()) == "cache"
    assert _cache_kwarg_name_v80(m_np) == "past_key_values"

    # Synthetic HF 5.27+ backbone with config.layer_types -> pre-hook injects mask-bypass dict!
    m_lt = _SyntheticQwen2LM(vocab_size=32, d_model=16, n_layers=1, num_heads=2, num_kv_heads=1, head_dim=8)
    m_lt.model.config = SimpleNamespace(layer_types=["full_attention"])  # type: ignore[attr-defined]
    with transpile_qwen2_to_chord_bridge_v80(m_lt, config=cfg_np) as w_lt:
        c_lt = w_lt.allocate_cache(batch_size=1)
        m_lt.model.seen_attn_masks.clear()
        with torch.no_grad():
            _ = m_lt(input_ids=torch.tensor([[1, 2, 3]]), past_key_values=c_lt, use_cache=True)
        assert m_lt.model.seen_attn_masks == [{"full_attention": None}]


def test_genuine_transformers_qwen2_end_to_end_under_werror() -> None:
    """When transformers is installed, verify genuine Qwen2ForCausalLM Dense+Transpiled & 0 quadratic masks."""
    transformers = pytest.importorskip("transformers")
    qwen2_cfg_cls = transformers.Qwen2Config
    qwen2_lm_cls = transformers.Qwen2ForCausalLM

    torch.manual_seed(42)
    qcfg = qwen2_cfg_cls(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32768,
    )
    model = qwen2_lm_cls(qcfg).double().eval()
    prompt = torch.tensor([[0, 5, 11], [7, 13, 19]], dtype=torch.int64)
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.int64)

    out_d = generate_batched_v80(model, prompt, mask, max_new_tokens=3, vocab_chunk_size=16)
    assert out_d["is_transpiled_chord"] is False and out_d["state_vram_gib"] > 0.0
    sc_d1 = score_choices_batched_v80(model, prompt, [[[3], [4]], [[5], [6]]], attention_mask=mask, vocab_chunk_size=16)
    sc_dm = score_choices_batched_v80(
        model, prompt, [[[3, 4], [5]], [[6, 7], [8, 9]]], attention_mask=mask, vocab_chunk_size=16
    )
    assert sc_d1.shape == (2, 2) and sc_dm.shape == (2, 2)

    bcfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=128, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=2, anchor_b_open=2,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    with transpile_qwen2_to_chord_bridge_v80(model, config=bcfg) as w:
        c_chk = w.allocate_cache(batch_size=2)
        with torch.no_grad():
            _ = model(input_ids=prompt, attention_mask=mask, cache=c_chk, use_cache=True)
        assert c_chk.layers[0].host_row_lens == [2, 3]
        assert c_chk.get_query_offset(0) == 3 and c_chk.get_mask_sizes(1, 0) == (4, 0)

        out_c = generate_batched_v80(model, prompt, mask, max_new_tokens=3, vocab_chunk_size=16)
        solo0 = generate_batched_v80(model, prompt[0:1, 1:], None, max_new_tokens=3, vocab_chunk_size=16)
        assert torch.equal(out_c["generated_ids"][0:1], solo0["generated_ids"])
        sc_c1 = score_choices_batched_v80(
            model, prompt, [[[3], [4]], [[5], [6]]], attention_mask=mask, vocab_chunk_size=16
        )
        sc_cm = score_choices_batched_v80(
            model, prompt, [[[3, 4], [5]], [[6, 7], [8, 9]]], attention_mask=mask, vocab_chunk_size=16
        )
        assert sc_c1.shape == (2, 2) and sc_cm.shape == (2, 2)

    # Genuine Qwen2ForCausalLM FakeCUDA T=64: ZERO quadratic (1, 1, 64, 64) causal mask!
    bad_quad: list[tuple[str, tuple[int, ...]]] = []

    class _QuadCatch(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            for o in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(o, Tensor) and o.ndim == 4 and o.shape[-1] >= 64 and o.shape[-2] >= 64:
                    bad_quad.append((str(func), tuple(int(s) for s in o.shape)))
            return out

    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with FakeTensorMode(), torch.device("cuda"):
            m_big = qwen2_lm_cls(qcfg).eval()
            c_big = BridgeDecodeConfigV80(
                max_seq_len=128, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
                prefill_q_chunk=32, use_cuda_graph=False, kv_dtype=torch.bfloat16,
            )
            p_big = torch.ones((1, 64), device="cuda", dtype=torch.int64)
            with transpile_qwen2_to_chord_bridge_v80(m_big, config=c_big), _QuadCatch():
                g_big = generate_batched_v80(m_big, p_big, max_new_tokens=2, vocab_chunk_size=32)
                assert g_big["generated_ids"].shape == (1, 2)
    finally:
        torch.set_default_dtype(prev)
    assert not bad_quad, f"Quadratic causal mask leaked on genuine Qwen2ForCausalLM: {bad_quad}"


def test_p01_to_p16_adversarial_regressions_and_strict_ologt_decode() -> None:
    """Regression witnesses for all Astra Round 1 findings (P0-1..P0-4, P1-1..P1-6)."""
    from types import SimpleNamespace

    from chord_v80.dense_bridge_decode.decode_frontier_fast import select_decode_frontier_ologt_v80
    from chord_v80.dense_bridge_decode.frontier_ops import _build_cover_for_state_v80
    from chord_v80.dense_bridge_decode.generation import (
        _chunked_vocab_argmax_v80,
        _chunked_vocab_token_logprobs_v80,
    )

    # P0-1: Single-step decode at T=8192 BF16 (N_nodes=1023) under FakeCUDA must NEVER allocate/cast O(T) or O(N_nodes)!
    big_ops: list[tuple[str, tuple[int, ...]]] = []

    class _NoLinearCastMode(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            name = str(func)
            out = func(*args, **(kwargs or {}))
            if any(tok in name for tok in ("_to_copy", "abs", "clone", "copy_", "empty", "zeros", "gather")):
                for o in out if isinstance(out, (tuple, list)) else (out,):
                    if isinstance(o, Tensor) and o.ndim == 4 and int(o.size(2)) >= 1000:
                        big_ops.append((name, tuple(int(s) for s in o.shape)))
            return out

    with FakeTensorMode(), torch.device("cuda"):
        dev = torch.device("cuda")
        cfg_8k = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=8192, sink_len=4, local_window=32, page_size=16,
            min_cross_level=4, middle_b_open=4, anchor_b_open=4, use_cuda_graph=False, kv_dtype=torch.bfloat16,
        )
        c_8k = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=2, head_dim=64,
            config=cfg_8k, device=dev, kv_dtype=torch.bfloat16,
        )
        st_8k = c_8k.layers[0]
        st_8k.host_row_lens = [7999]
        st_8k.host_row_leaves = [(7999 - 4) // 16]
        st_8k.row_lens_t.fill_(7999)
        q_st = torch.ones((1, 4, 1, 64), device=dev, dtype=torch.bfloat16)
        k_st = torch.ones((1, 2, 1, 64), device=dev, dtype=torch.bfloat16)
        v_st = torch.ones((1, 2, 1, 64), device=dev, dtype=torch.bfloat16)
        with _NoLinearCastMode():
            ol_s, nl_s = st_8k.append_tokens(k_st, v_st)
            _ = run_incremental_bridge_attn_v80(q_st, st_8k, ol_s, nl_s, layer_idx=0, n_layers=4, config=cfg_8k)
    assert not big_ops, f"P0-1 regression: decode materialized O(T)/O(N_nodes) tensor: {big_ops}"

    # Also test select_decode_frontier_ologt_v80 with b_open=0 and width_escalate_thresh=None branches
    cfg_b0 = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=128, sink_len=4, local_window=16, page_size=16,
        min_cross_level=2, middle_b_open=0, anchor_b_open=0, width_escalate_thresh=None,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_b0 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_b0, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    c_b0.layers[0].append_tokens(
        torch.randn(1, 1, 80, 8, dtype=torch.float64), torch.randn(1, 1, 80, 8, dtype=torch.float64)
    )
    cov0 = _build_cover_for_state_v80(
        c_b0.layers[0], q_start=79, q_end=80, local_window=16,
        n_leaves_valid=c_b0.layers[0].host_row_leaves[0], device=torch.device("cpu"),
    )
    fr_b0 = select_decode_frontier_ologt_v80(
        torch.randn(1, 2, 1, 8, dtype=torch.float64), c_b0.layers[0], cov0,
        cur_tlen=80, b_open=0, gate_by_alarm=True, width_escalate_thresh=None,
    )
    assert fr_b0.open_pages.shape[-1] == 0
    fr_a5 = select_decode_frontier_ologt_v80(
        torch.randn(1, 2, 1, 8, dtype=torch.float64), c_b0.layers[0], cov0,
        cur_tlen=80, b_open=2, gate_by_alarm=False, width_escalate_thresh=None,
    )
    assert fr_a5.open_pages.shape[-1] == 2
    # Cover g_rep==1, sink_len==0, b_open==1, and k_open < b_open branches in decode_frontier_fast
    cfg_s0 = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=64, sink_len=0, local_window=16, page_size=16,
        min_cross_level=2, middle_b_open=1, anchor_b_open=1, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_s0 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_s0, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    c_s0.layers[0].append_tokens(
        torch.randn(1, 1, 48, 8, dtype=torch.float64), torch.randn(1, 1, 48, 8, dtype=torch.float64)
    )
    cov_s0 = _build_cover_for_state_v80(
        c_s0.layers[0], q_start=47, q_end=48, local_window=16,
        n_leaves_valid=c_s0.layers[0].host_row_leaves[0], device=torch.device("cpu"),
    )
    q_s0 = torch.randn(1, 1, 1, 8, dtype=torch.float64)
    assert select_decode_frontier_ologt_v80(
        q_s0, c_s0.layers[0], cov_s0, cur_tlen=48, b_open=1, gate_by_alarm=False
    ).open_pages.shape[-1] == 1
    assert select_decode_frontier_ologt_v80(
        q_s0, c_s0.layers[0], cov_s0, cur_tlen=48, b_open=32, gate_by_alarm=False
    ).open_pages.shape[-1] == 32
    # Cover g_rep==1 with sink_len>0 AND empty q_len==0 in compute_exact_prefix_bounds_local_v80
    from chord_v80.dense_bridge_decode.decode_frontier_fast import compute_exact_prefix_bounds_local_v80

    cov_g1 = _build_cover_for_state_v80(
        c_b0.layers[0], q_start=79, q_end=80, local_window=16, n_leaves_valid=4, device=torch.device("cpu")
    )
    _ = compute_exact_prefix_bounds_local_v80(q_s0, c_b0.layers[0].k_buf, cov_g1, cur_tlen=80)
    cov_q0 = _build_cover_for_state_v80(
        c_b0.layers[0], q_start=80, q_end=80, local_window=16, n_leaves_valid=4, device=torch.device("cpu")
    )
    _ = compute_exact_prefix_bounds_local_v80(q_s0[:, :, :0, :], c_b0.layers[0].k_buf, cov_q0, cur_tlen=80)

    # P0-2 & P0-4: Direct cached decode after masked prefill + stateless masked parity + fail-closed checks
    torch.manual_seed(314)
    m = _SyntheticQwen2LM(
        vocab_size=48, d_model=16, n_layers=2, num_heads=2, num_kv_heads=1, head_dim=8
    ).double().eval()
    cfg_m = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=32, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=1, anchor_b_open=1,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    p2 = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]], dtype=torch.int64)
    m2 = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.int64)
    with transpile_qwen2_to_chord_bridge_v80(m, config=cfg_m) as w:
        with pytest.raises(ValueError, match="already transpiled"):
            transpile_qwen2_to_chord_bridge_v80(m, config=cfg_m)
        with pytest.raises(ValueError, match="IncrementalDyadicBridgeCacheV80"):
            m(input_ids=p2, past_key_values={"not": "bridge"}, use_cache=True)
        # Direct cached prefill with attention_mask followed by direct cached decode WITHOUT attention_mask (P0-2!)
        c_p2 = w.allocate_cache(batch_size=2)
        with pytest.raises(ValueError, match="non-None entries in dict"):
            m(input_ids=p2, attention_mask={"full_attention": torch.ones(2, 1, 4, 4)}, past_key_values=c_p2)
        with torch.no_grad():
            lg_cached = m(input_ids=p2, attention_mask=m2, past_key_values=c_p2, use_cache=True).logits
            assert c_p2.active_valid_mask is None
            lg_step = m(input_ids=p2[:, -1:], past_key_values=c_p2, use_cache=True).logits
            assert lg_step.shape == (2, 1, 48) and c_p2.layers[0].host_row_lens == [3, 5]
            # 1-token decode WITH 2D attention_mask -> O(1) row_lens_t position_ids (no O(T) cumsum!)
            _ = m(
                input_ids=p2[:, -1:],
                attention_mask=torch.ones(2, 6, dtype=torch.int64),
                past_key_values=c_p2,
                use_cache=True,
            )
            assert c_p2.layers[0].host_row_lens == [4, 6]
            # Exact per-row RoPE parity vs solo B=1 on row 0 (len 2 -> pos 2, NOT batch max 3!)
            c_solo0 = w.allocate_cache(batch_size=1)
            _ = m(input_ids=p2[0:1, 2:], past_key_values=c_solo0, use_cache=True)
            lg_solo0 = m(input_ids=p2[0:1, -1:], past_key_values=c_solo0, use_cache=True).logits
            assert float((lg_step[0:1] - lg_solo0).abs().max().item()) <= 1.0e-12
            # Stateless masked forward matches cached masked forward to <= 1e-13 (P0-4!)
            lg_stateless = m(input_ids=p2, attention_mask=m2, use_cache=False).logits
        assert float((lg_stateless[:, -1, :] - lg_cached[:, -1, :]).abs().max().item()) <= 1.0e-13

    # Sliding-window fail-closed check (P0-4!)
    m_sw = _SyntheticQwen2LM(vocab_size=32, d_model=16, n_layers=1, num_heads=2, num_kv_heads=1, head_dim=8)
    m_sw.model.config = SimpleNamespace(use_sliding_window=True, layer_types=["sliding_attention"])  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="sliding_window"):
        transpile_qwen2_to_chord_bridge_v80(m_sw, config=cfg_m)

    # P0-3: FP16 D=64 large KV (k=+-64, v=k -> C_centered=65536 > 65504) exact finite across mcl in {0, 3, 4}!
    for mcl_16 in (0, 3, 4):
        cfg_fp16 = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=128, sink_len=4, local_window=16, page_size=16,
            min_cross_level=mcl_16, middle_b_open=1, anchor_b_open=1, use_cuda_graph=False, kv_dtype=torch.float16,
        )
        c16 = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=1, head_dim=64,
            config=cfg_fp16, device=torch.device("cpu"), kv_dtype=torch.float16,
        )
        assert c16.cross_dtype == torch.float32
        k16 = torch.full((1, 1, 68, 64), 64.0, dtype=torch.float16)
        k16[:, :, 1::2, :] = -64.0
        v16 = k16.clone()
        q16 = torch.full((1, 1, 68, 64), 0.125, dtype=torch.float16)
        ol16, nl16 = c16.layers[0].append_tokens(k16, v16)
        o16 = run_incremental_bridge_attn_v80(q16, c16.layers[0], ol16, nl16, layer_idx=0, n_layers=1, config=cfg_fp16)
        assert bool(torch.isfinite(o16).all())

    # P1-1: FP64 argmax precision & 1e16 shift-invariant log-softmax
    head64 = nn.Linear(1, 4, bias=False).double()
    with torch.no_grad():
        head64.weight[:, 0] = torch.tensor([0.0, 1.0, 0.0, 1.0 + 2.0**-30], dtype=torch.float64)
    assert int(_chunked_vocab_argmax_v80(torch.ones(1, 1, dtype=torch.float64), head64, vocab_chunk_size=2).item()) == 3
    with torch.no_grad():
        head64.weight[:, 0] = torch.full((4,), 1.0e16, dtype=torch.float64)
    lp_big = _chunked_vocab_token_logprobs_v80(
        torch.ones(1, 1, dtype=torch.float64), head64, torch.tensor([2], dtype=torch.int64), vocab_chunk_size=2
    )
    assert abs(float(lp_big.item()) - (-math.log(4.0))) <= 1.0e-12

    # P1-2 & P1-6: Tight max_seq_len=4 heterogeneous choice scoring + heterogeneous EOS at capacity!
    cfg_tight = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=4, sink_len=1, local_window=4, page_size=4,
        min_cross_level=1, middle_b_open=0, anchor_b_open=0,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    with transpile_qwen2_to_chord_bridge_v80(m, config=cfg_tight):
        sc_tight = score_choices_batched_v80(
            m, p2, [[[1], [2]], [[3, 4, 5], [6, 7]]], attention_mask=torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]])
        )
        assert sc_tight.shape == (2, 2) and bool(torch.isfinite(sc_tight).all())
        # Heterogeneous EOS at capacity: row 0 hits EOS at len=4 while row 1 (len=2) continues without overflow!
        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[11, 0] = 10.0
            m.model.norm.bias.fill_(1.0)
        g_cap = generate_batched_v80(
            m, torch.tensor([[1, 2, 3, 4]]), max_new_tokens=4, eos_token_id=11, early_stop_check_every=8
        )
        assert int(g_cap["generated_ids"].size(1)) == 1
        # Make row 0 emit EOS=11 (at len=4) while row 1 (at len=2) emits non-EOS token 12 and decodes all 3 steps!
        with torch.no_grad():
            for ly in m.model.layers:
                ly.self_attn.o_proj.weight.zero_()
                ly.mlp[-1].weight.zero_()
                ly.mlp[-1].bias.zero_()
            m.lm_head.weight.zero_()
            m.model.norm.bias.zero_()
            m.model.embed_tokens.weight.zero_()
            m.model.embed_tokens.weight[4, 0] = 5.0   # row 0 last token -> positive dim 0 -> EOS=11
            m.model.embed_tokens.weight[10, 0] = -5.0  # row 1 last token -> negative dim 0 -> token 12
            m.model.embed_tokens.weight[12, 0] = -5.0  # row 1 subsequent tokens -> stay token 12!
            m.lm_head.weight[11, 0] = 10.0
            m.lm_head.weight[12, 0] = -10.0
        g_het = generate_batched_v80(
            m,
            torch.tensor([[1, 2, 3, 4], [0, 0, 9, 10]]),
            attention_mask=torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]]),
            max_new_tokens=3,
            eos_token_id=11,
            early_stop_check_every=8,
        )
        assert g_het["generated_ids"].shape == (2, 3) and g_het["gen_lengths"].tolist() == [1, 3]

    # P1-3, P1-4 & P1-5: Transactional rollback, v shape check, fp16<->bf16 reject, FP64 full-leaf non-const
    with pytest.raises(ValueError, match="narrow precision"):
        BridgeDecodeConfigV80(kv_dtype=torch.float64, acc_dtype=torch.float32).validate()
    with pytest.raises(ValueError, match="narrow precision"):
        BridgeDecodeConfigV80(kv_dtype=torch.float32, acc_dtype=torch.float16).validate()
    with pytest.raises(ValueError, match="cross-convert"):
        BridgeDecodeConfigV80(kv_dtype=torch.float16, acc_dtype=torch.bfloat16).validate()

    cfg_rb = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=64, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=0, anchor_b_open=0,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_rb = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_rb, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    st_rb = c_rb.layers[0]
    k36 = torch.ones(1, 1, 36, 8, dtype=torch.float64)
    k36[0, 0, 5, 0] = 1.0 + 2.0**-30
    with pytest.raises(ValueError, match="V shape"):
        st_rb.append_tokens(k36, k36[:, :, :10, :])
    # Inject failure in _merge_parent_range (2 complete leaves -> 1 complete parent) -> rollback leaves clean state!
    orig_merge = st_rb._merge_parent_range

    def _boom(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise RuntimeError("injected merge failure")

    st_rb._merge_parent_range = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="injected merge failure"):
        st_rb.append_tokens(k36, k36)
    assert st_rb.host_row_lens == [0] and st_rb.host_row_leaves == [0]
    assert float(st_rb.counts.abs().max().item()) == 0.0
    st_rb._merge_parent_range = orig_merge  # type: ignore[method-assign]
    st_rb.append_tokens(k36, k36)
    assert float(st_rb.counts[0, 0, st_rb.level_offsets[1]].item()) == 32.0
    assert bool(st_rb.is_exact_const[0, 0, 0].item()) is False

    # All-masked append on full cache + invalid mask/counts validation
    c_full = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_tight, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    k4 = torch.ones(1, 1, 4, 8, dtype=torch.float64)
    c_full.layers[0].append_tokens(k4, k4)
    c_full.layers[0].append_tokens(
        torch.zeros(1, 1, 2, 8, dtype=torch.float64),
        torch.zeros(1, 1, 2, 8, dtype=torch.float64),
        valid_mask=torch.zeros(1, 2, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="valid_mask"):
        c_full.layers[0].append_tokens(
            torch.zeros(1, 1, 2, 8, dtype=torch.float64),
            torch.zeros(1, 1, 2, 8, dtype=torch.float64),
            valid_mask=torch.ones(1, 3, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="host_valid_counts"):
        c_full.layers[0].append_tokens(
            torch.zeros(1, 1, 2, 8, dtype=torch.float64),
            torch.zeros(1, 1, 2, 8, dtype=torch.float64),
            valid_mask=torch.zeros(1, 2, dtype=torch.bool),
            host_valid_counts=[1],
        )


def test_round4_level_scoped_priority_sync_and_fallback_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 4 witnesses: O(log T + B_open) priority slots, 1 total .tolist(), & fallback bounds guards."""
    import chord_v80.dense_bridge_decode.decode_frontier_fast as dff
    from chord_v80.dense_bridge_decode.frontier_ops import _build_cover_for_state_v80
    from chord_v80.dense_bridge_decode.triton_decode_kernels import _bridge_decode_pytorch_fallback_v80

    # 1. P0-1: Level-scoped O(log T + B_open) priority slot count at T=8192 (L=10, B_open=32) + num_levels==1!
    slot_counts: list[int] = []
    orig_sel = dff.dual_priority_select_per_head_v80

    def _spy_sel(*args: Any, **kwargs: Any) -> Any:
        slot_counts.append(int(args[2].size(-1)))
        return orig_sel(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(dff, "dual_priority_select_per_head_v80", _spy_sel)
        with FakeTensorMode(), torch.device("cuda"):
            dev = torch.device("cuda")
            cfg_8k = BridgeDecodeConfigV80(
                arm="A7", max_seq_len=8192, sink_len=4, local_window=32, page_size=16,
                min_cross_level=4, middle_b_open=32, anchor_b_open=32, beam_width=2,
                use_cuda_graph=False, kv_dtype=torch.bfloat16,
            )
            c_8k = IncrementalDyadicBridgeCacheV80(
                n_layers=1, batch_size=1, num_kv_heads=2, head_dim=64,
                config=cfg_8k, device=dev, kv_dtype=torch.bfloat16,
            )
            st_8k = c_8k.layers[0]
            assert st_8k.num_levels == 9
            cov_8k = _build_cover_for_state_v80(
                st_8k, q_start=7999, q_end=8000, local_window=32, n_leaves_valid=499, device=dev
            )
            q_8k = torch.ones((1, 4, 1, 64), device=dev, dtype=torch.bfloat16)
            fr_8k = dff.select_decode_frontier_ologt_v80(
                q_8k, st_8k, cov_8k, cur_tlen=8000, b_open=32, beam_width=2, gate_by_alarm=False
            )
            # Constant-shape closed frontier & strictly O(log T + B_open) total priority slots!
            assert int(fr_8k.closed_nodes.size(-1)) <= 200
            assert sum(slot_counts) <= 200, f"Expected O(log T + B_open) <= 200 slots, got {sum(slot_counts)}"

    # Also verify single-level tree (num_levels == 1, carry_n is None at level 0)
    cfg_l1 = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=20, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=1, anchor_b_open=1, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_l1 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_l1, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    st_l1 = c_l1.layers[0]
    assert st_l1.num_levels == 1
    st_l1.append_tokens(torch.randn(1, 1, 20, 8, dtype=torch.float64), torch.randn(1, 1, 20, 8, dtype=torch.float64))
    cov_l1 = _build_cover_for_state_v80(
        st_l1, q_start=19, q_end=20, local_window=16, n_leaves_valid=1, device=torch.device("cpu")
    )
    fr_l1 = dff.select_decode_frontier_ologt_v80(
        torch.randn(1, 1, 1, 8, dtype=torch.float64), st_l1, cov_l1, cur_tlen=20, b_open=1, gate_by_alarm=False
    )
    assert fr_l1.open_pages.shape == (1, 1, 1, 1)

    # 2. P1-2: Multi-layer (2L) left-padded scoring & generation perform at most 1 total .tolist() sync!
    torch.manual_seed(77)
    m2l = _SyntheticQwen2LM(
        vocab_size=32, d_model=16, n_layers=2, num_heads=2, num_kv_heads=1, head_dim=8
    ).double().eval()
    cfg_2l = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=32, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=1, anchor_b_open=1, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    p_sync = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]], dtype=torch.int64)
    m_sync = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.int64)
    orig_tolist = Tensor.tolist
    tolist_hits = [0]

    def _count_tolist(self: Tensor) -> Any:
        tolist_hits[0] += 1
        return orig_tolist(self)

    with transpile_qwen2_to_chord_bridge_v80(m2l, config=cfg_2l), monkeypatch.context() as mp:
        mp.setattr(Tensor, "tolist", _count_tolist)
        tolist_hits[0] = 0
        sc_1 = score_choices_batched_v80(m2l, p_sync, [[[1], [2]], [[3], [4]]], attention_mask=m_sync)
        assert sc_1.shape == (2, 2) and tolist_hits[0] == 1
        tolist_hits[0] = 0
        sc_m = score_choices_batched_v80(
            m2l, p_sync, [[[1, 2], [3]], [[4, 5, 6], [7, 8]]], attention_mask=m_sync
        )
        assert sc_m.shape == (2, 2) and tolist_hits[0] == 1
        tolist_hits[0] = 0
        g_s = generate_batched_v80(m2l, p_sync, attention_mask=m_sync, max_new_tokens=3, early_stop_check_every=0)
        assert g_s["generated_ids"].shape == (2, 3) and tolist_hits[0] == 1

    # 3. P1-4: PyTorch fallback rejects out-of-range open_pages >= max_pages AND invalid c_slot (<0 / >=n_cross)!
    cfg_fb = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=68, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=1, anchor_b_open=1, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_fb = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_fb, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    st_fb = c_fb.layers[0]
    torch.manual_seed(99)
    st_fb.append_tokens(torch.randn(1, 1, 68, 8, dtype=torch.float64), torch.randn(1, 1, 68, 8, dtype=torch.float64))
    q_fb = torch.randn(1, 1, 1, 8, dtype=torch.float64)
    q_pos_fb = torch.tensor([[67]], dtype=torch.int64)
    p_hi_fb = torch.tensor([[2]], dtype=torch.int64)
    # Closed node id=4 is a level-1 node (has 2 child leaves [0,1]) with stored cross-moment
    cn_fb = torch.tensor([[[[4]]]], dtype=torch.int64)
    cv_fb = torch.tensor([[[[True]]]], dtype=torch.bool)
    cl_fb = torch.tensor([[[[-0.5]]]], dtype=torch.float64)
    cw_fb = torch.tensor([[[[1.0]]]], dtype=torch.float64)
    cb_fb = torch.tensor([[[[0.0]]]], dtype=torch.float64)
    op_oob = torch.tensor([[[[999]]]], dtype=torch.int64)  # >= max_pages (4)
    ov_true = torch.tensor([[[[True]]]], dtype=torch.bool)
    ov_false = torch.tensor([[[[False]]]], dtype=torch.bool)

    o_oob = _bridge_decode_pytorch_fallback_v80(
        q_fb, st_fb, q_pos_fb, p_hi_fb, cn_fb, cv_fb, cl_fb, cw_fb, cb_fb, op_oob, ov_true,
        local_window=16, use_cross_moment=True,
    )["o_out"]
    o_nov = _bridge_decode_pytorch_fallback_v80(
        q_fb, st_fb, q_pos_fb, p_hi_fb, cn_fb, cv_fb, cl_fb, cw_fb, cb_fb, op_oob, ov_false,
        local_window=16, use_cross_moment=True,
    )["o_out"]
    assert torch.equal(o_oob, o_nov)

    # Corrupt cross_start_offset to force c_slot_raw < 0 and c_slot_raw >= n_cross_nodes -> must match use_cross=False!
    o_nocross = _bridge_decode_pytorch_fallback_v80(
        q_fb, st_fb, q_pos_fb, p_hi_fb, cn_fb, cv_fb, cl_fb, cw_fb, cb_fb, op_oob, ov_false,
        local_window=16, use_cross_moment=False,
    )["o_out"]
    orig_off = st_fb.cross_start_offset
    try:
        st_fb.cross_start_offset = 100  # c_slot_raw = 4 - 100 = -96 < 0
        o_neg_slot = _bridge_decode_pytorch_fallback_v80(
            q_fb, st_fb, q_pos_fb, p_hi_fb, cn_fb, cv_fb, cl_fb, cw_fb, cb_fb, op_oob, ov_false,
            local_window=16, use_cross_moment=True,
        )["o_out"]
        st_fb.cross_start_offset = -100  # c_slot_raw = 4 - (-100) = 104 >= n_cross_nodes
        o_hi_slot = _bridge_decode_pytorch_fallback_v80(
            q_fb, st_fb, q_pos_fb, p_hi_fb, cn_fb, cv_fb, cl_fb, cw_fb, cb_fb, op_oob, ov_false,
            local_window=16, use_cross_moment=True,
        )["o_out"]
    finally:
        st_fb.cross_start_offset = orig_off
    assert torch.equal(o_neg_slot, o_nocross) and torch.equal(o_hi_slot, o_nocross)

    # 4. P0-1 Round 5: Repeated identical 16-token key blocks -> F-invariant 0-ULP canonical tie-breaking & 0.0 err!
    from chord_v80.dense_bridge import (
        build_dyadic_moment_tree_v80,
        build_per_query_cover_v80,
        select_adaptive_frontier_v80,
    )

    rep_cases = [
        (444, torch.float32, 268, 28, 4, 64, 1, (1, 2, 4, 8)),
        (445, torch.float64, 268, 28, 4, 128, 1, (1, 2, 4, 8)),
        (447, torch.float64, 1040, 16, 2, 64, 2, (2,)),
    ]
    for seed, dt_c, t_len, h_q, h_kv, d_h, beam_c, b_opens in rep_cases:
        torch.manual_seed(seed)
        k_blk = torch.randn((1, h_kv, 16, d_h), dtype=dt_c)
        if dt_c == torch.float32:
            k_blk = torch.round(k_blk * 8.0) / 8.0
        n_rep = (t_len + 15) // 16
        k_rep = k_blk.repeat(1, 1, n_rep, 1)[:, :, :t_len, :].contiguous()
        v_rep = torch.randn((1, h_kv, t_len, d_h), dtype=dt_c)
        q_rep = torch.randn((1, h_q, 1, d_h), dtype=dt_c)
        if dt_c == torch.float32:
            q_rep = torch.round(q_rep * 8.0) / 8.0
        q_sc_r = q_rep / math.sqrt(float(d_h))

        cfg_r = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=t_len, sink_len=4, local_window=16, page_size=16,
            min_cross_level=1, middle_b_open=max(b_opens), anchor_b_open=max(b_opens),
            beam_width=beam_c, use_cuda_graph=False, kv_dtype=dt_c, acc_dtype=dt_c,
        )
        cache_r = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=h_kv, head_dim=d_h,
            config=cfg_r, device=torch.device("cpu"), kv_dtype=dt_c,
        )
        st_r = cache_r.layers[0]
        st_r.append_tokens(k_rep, v_rep)
        ref_tree = build_dyadic_moment_tree_v80(k_rep, v_rep, sink_len=4, page_size=16)
        cov_ref = build_per_query_cover_v80(
            q_start=t_len - 1, q_end=t_len, local_window=16, tree=ref_tree, device=torch.device("cpu")
        )
        cov_fast = _build_cover_for_state_v80(
            st_r, q_start=t_len - 1, q_end=t_len, local_window=16,
            n_leaves_valid=st_r.host_row_leaves[0], device=torch.device("cpu"),
        )
        q_pos_r = torch.tensor([[t_len - 1]], dtype=torch.int64)
        p_hi_r = cov_fast.p_hi_q.unsqueeze(0)
        for b_op in b_opens:
            fr_ref = select_adaptive_frontier_v80(
                q_sc_r, k_rep, ref_tree, cov_ref,
                b_open=b_op, beam_width=beam_c, gate_by_alarm=False, max_precompute_nodes=0,
            )
            fr_fast = dff.select_decode_frontier_ologt_v80(
                q_sc_r, st_r, cov_fast, cur_tlen=t_len, b_open=b_op, beam_width=beam_c, gate_by_alarm=False
            )
            exp_pages = torch.arange(b_op, dtype=torch.int64).view(1, 1, 1, b_op).expand(1, h_q, 1, b_op)
            assert bool(fr_fast.open_valid.all()) and torch.equal(fr_fast.open_pages, exp_pages)
            assert torch.equal(fr_fast.open_valid, fr_ref.open_valid)
            assert torch.equal(fr_fast.open_pages, fr_ref.open_pages)
            o_ref = _bridge_decode_pytorch_fallback_v80(
                q_rep, st_r, q_pos_r, p_hi_r,
                fr_ref.closed_nodes, fr_ref.closed_valid, fr_ref.closed_lo,
                fr_ref.closed_width, fr_ref.closed_bar_x, fr_ref.open_pages, fr_ref.open_valid,
                local_window=16, use_cross_moment=True,
            )["o_out"]
            o_fast = _bridge_decode_pytorch_fallback_v80(
                q_rep, st_r, q_pos_r, p_hi_r,
                fr_fast.closed_nodes, fr_fast.closed_valid, fr_fast.closed_lo,
                fr_fast.closed_width, fr_fast.closed_bar_x, fr_fast.open_pages, fr_fast.open_valid,
                local_window=16, use_cross_moment=True,
            )["o_out"]
            tol = 1.0e-6 if dt_c == torch.float32 else 1.0e-14
            assert float((o_fast - o_ref).abs().max().item()) <= tol




def test_hw_blockers_fastpath_fused_graph_compact_tree_and_chunked_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1788 hardware fixes: p_hi==0 fast-path, B=4 fused CUDAGraph, compact non-pow2 tree, & chunked prefill."""
    import chord_v80.dense_bridge_decode.frontier_ops as fops
    from chord_v80.dense_bridge.arms import BucketCalibrationTableV80

    # 1. Zero-remote fast-path (p_hi == 0): 0 frontier calls + exact parity on uniform & heterogeneous, BF16 & FP64!
    frontier_calls = [0]
    orig_ologt = fops.select_decode_frontier_ologt_v80
    orig_step1 = fops.select_decode_frontier_step1_batched_v80

    def _spy_ologt(*args: Any, **kwargs: Any) -> Any:
        frontier_calls[0] += 1
        return orig_ologt(*args, **kwargs)

    def _spy_step1(*args: Any, **kwargs: Any) -> Any:
        frontier_calls[0] += 1
        return orig_step1(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(fops, "select_decode_frontier_ologt_v80", _spy_ologt)
        mp.setattr(fops, "select_decode_frontier_step1_batched_v80", _spy_step1)

        # (a) Short prompt T=20 < sink(4)+W(32)+P(16)-1=51: 0 frontier calls in BF16 (SDPA path) & FP64 (exact parity!)
        torch.manual_seed(1788)
        m_bf = _SyntheticQwen2LM(vocab_size=32, d_model=16, n_layers=2, num_heads=4, num_kv_heads=2, head_dim=4).to(
            torch.bfloat16
        ).eval()
        cfg_short_bf = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=64, sink_len=4, local_window=32, page_size=16,
            min_cross_level=1, middle_b_open=2, anchor_b_open=4, use_cuda_graph=False, kv_dtype=torch.bfloat16,
        )
        p_short = torch.randint(0, 32, (2, 16), dtype=torch.int64)
        with transpile_qwen2_to_chord_bridge_v80(m_bf, config=cfg_short_bf):
            out_bf = generate_batched_v80(m_bf, p_short, max_new_tokens=4)
        assert out_bf["generated_ids"].shape == (2, 4)
        assert frontier_calls[0] == 0

        # (b) FP64 exact parity vs unmodified dense on both uniform and left-padded heterogeneous p_hi==0!
        m_f64 = _SyntheticQwen2LM(
            vocab_size=32, d_model=16, n_layers=2, num_heads=4, num_kv_heads=2, head_dim=4
        ).double().eval()
        cfg_short_f64 = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=64, sink_len=4, local_window=32, page_size=16,
            min_cross_level=1, middle_b_open=2, anchor_b_open=4, use_cuda_graph=False,
            kv_dtype=torch.float64, acc_dtype=torch.float64,
        )
        mask_het = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1] * 16], dtype=torch.int64)
        dense_het = generate_batched_v80(m_f64, p_short, attention_mask=mask_het, max_new_tokens=4)
        with transpile_qwen2_to_chord_bridge_v80(m_f64, config=cfg_short_f64):
            chord_het = generate_batched_v80(m_f64, p_short, attention_mask=mask_het, max_new_tokens=4)
        assert torch.equal(chord_het["generated_ids"], dense_het["generated_ids"])
        assert frontier_calls[0] == 0

        # (c) Empty-cache step1 (max_n==0) & partial non-advancing row without valid_mask
        c_z = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=2, num_kv_heads=1, head_dim=4,
            config=cfg_short_f64, device=torch.device("cpu"), kv_dtype=torch.float64,
        )
        q_z = torch.randn(2, 2, 1, 4, dtype=torch.float64)
        o_z = run_incremental_bridge_attn_v80(
            q_z, c_z.layers[0], [0, 0], [0, 0], layer_idx=0, n_layers=1, config=cfg_short_f64
        )
        assert float(o_z.abs().max().item()) == 0.0
        c_z.layers[0].append_tokens(
            torch.randn(2, 1, 4, 4, dtype=torch.float64), torch.randn(2, 1, 4, 4, dtype=torch.float64)
        )
        o_part = run_incremental_bridge_attn_v80(
            q_z, c_z.layers[0], [4, 4], [4, 5], layer_idx=0, n_layers=1, config=cfg_short_f64
        )
        assert float(o_part[0].abs().max().item()) == 0.0

    # 2. Batched vectorized B=4 heterogeneous decode (0 `for b` loop!) exact <=1e-13 FP64 parity vs solo B=1
    torch.manual_seed(1789)
    cfg_b4 = BridgeDecodeConfigV80(
        arm="A8", max_seq_len=96, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
        middle_b_open=2, anchor_b_open=2, beam_width=2, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
        calib_table=BucketCalibrationTableV80(
            bucket_edges=(0.5, 2.0),
            eta=0.1,
            c_table={0: torch.tensor([[0.05, -0.02, 0.01], [-0.03, 0.04, 0.02]], dtype=torch.float64)},
        ),
    )
    row_lens_b4 = [40, 56, 68, 84]
    c_b4 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=4, num_kv_heads=2, head_dim=8,
        config=cfg_b4, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    st_b4 = c_b4.layers[0]
    k_all = [torch.randn(1, 2, rl, 8, dtype=torch.float64) for rl in row_lens_b4]
    v_all = [torch.randn(1, 2, rl, 8, dtype=torch.float64) for rl in row_lens_b4]
    q_step_b4 = torch.randn(4, 4, 1, 8, dtype=torch.float64)
    max_rl = max(row_lens_b4)
    k_pad = torch.zeros(4, 2, max_rl, 8, dtype=torch.float64)
    v_pad = torch.zeros(4, 2, max_rl, 8, dtype=torch.float64)
    vm_pad = torch.zeros(4, max_rl, dtype=torch.bool)
    for b, rl in enumerate(row_lens_b4):
        k_pad[b : b + 1, :, max_rl - rl :, :] = k_all[b]
        v_pad[b : b + 1, :, max_rl - rl :, :] = v_all[b]
        vm_pad[b, max_rl - rl :] = True
    st_b4.append_tokens(k_pad, v_pad, valid_mask=vm_pad, host_valid_counts=row_lens_b4)
    k_nxt = torch.randn(4, 2, 1, 8, dtype=torch.float64)
    v_nxt = torch.randn(4, 2, 1, 8, dtype=torch.float64)
    vm_nxt = torch.tensor([[True], [True], [False], [True]], dtype=torch.bool)
    ol4, nl4 = st_b4.append_tokens(k_nxt, v_nxt, valid_mask=vm_nxt, host_valid_counts=[1, 1, 0, 1])
    o_b4 = run_incremental_bridge_attn_v80(
        q_step_b4, st_b4, ol4, nl4, layer_idx=0, n_layers=1, config=cfg_b4, valid_mask=vm_nxt
    )
    assert float(o_b4[2].abs().max().item()) == 0.0
    for b in (0, 1, 3):
        c_solo = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=2, head_dim=8,
            config=cfg_b4, device=torch.device("cpu"), kv_dtype=torch.float64,
        )
        c_solo.layers[0].append_tokens(k_all[b], v_all[b])
        ols, nls = c_solo.layers[0].append_tokens(k_nxt[b : b + 1], v_nxt[b : b + 1])
        o_solo = run_incremental_bridge_attn_v80(
            q_step_b4[b : b + 1], c_solo.layers[0], ols, nls, layer_idx=0, n_layers=1, config=cfg_b4
        )
        assert float((o_b4[b : b + 1] - o_solo).abs().max().item()) <= 1.0e-13

    # 3. Single-graph CUDAGraph capture & replay across cover + frontier + calib + attn (1 capture, 3 replays, 0.0 err!)
    clear_decode_cuda_graph_cache_v80()
    graph_stats = {"captures": 0, "replays": 0}
    from chord_v80.dense_bridge_decode.triton_decode_kernels import _GLOBAL_DECODE_GRAPH_CACHE

    class _MockSingleGraph:
        def __init__(self) -> None:
            self.reexec: Any = None

        def replay(self) -> None:
            graph_stats["replays"] += 1
            if self.reexec is not None:
                self.reexec()

    class _MockGraphCtx:
        def __init__(self, g: _MockSingleGraph, pool: Any = None, stream: Any = None) -> None:
            del g, pool, stream

        def __enter__(self) -> None:
            graph_stats["captures"] += 1

        def __exit__(self, *args: Any) -> None:
            del args

    orig_roc = _GLOBAL_DECODE_GRAPH_CACHE.run_or_capture

    def _recording_roc(
        key: Any, persistent_bufs: Any, dynamic_inputs: Any, fn: Any, *, enable_graph: bool = True
    ) -> Any:
        prev_keys = set(_GLOBAL_DECODE_GRAPH_CACHE._slots.keys())
        out = orig_roc(key, persistent_bufs, dynamic_inputs, fn, enable_graph=enable_graph)
        new_keys = [k for k in _GLOBAL_DECODE_GRAPH_CACHE._slots if k not in prev_keys]
        for nk in new_keys:
            ent = _GLOBAL_DECODE_GRAPH_CACHE._slots[nk]

            def _reexec(_e: dict[str, Any] = ent, _p: Any = persistent_bufs, _fn: Any = fn) -> None:
                res_t = _fn(*_p, *_e["dyn_in"])
                for dst_o, src_o in zip(_e["out"], res_t, strict=True):
                    dst_o.copy_(src_o)

            ent["graph"].reexec = _reexec
        return out

    with monkeypatch.context() as mp:

        class _FakeStream:
            cuda_stream = 0

        s0 = _FakeStream()
        mp.setattr(_GLOBAL_DECODE_GRAPH_CACHE, "run_or_capture", _recording_roc)
        mp.setattr(torch.cuda, "CUDAGraph", _MockSingleGraph, raising=False)
        mp.setattr(torch.cuda, "graph", _MockGraphCtx, raising=False)
        mp.setattr(torch.cuda, "graph_pool_handle", lambda: 77, raising=False)
        mp.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream(), raising=False)
        mp.setattr(torch.cuda, "current_stream", lambda device=None: s0, raising=False)
        mp.setattr(torch.cuda, "default_stream", lambda device=None: s0, raising=False)
        mp.setattr(torch.cuda, "synchronize", lambda device=None: None, raising=False)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False, raising=False)
        mp.setattr(Tensor, "is_cuda", property(lambda self: True), raising=False)
        mp.setattr(fops, "can_use_triton_decode_v80", lambda q, p=16: False)

        cfg_g = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=96, sink_len=4, local_window=16, page_size=16,
            min_cross_level=1, middle_b_open=1, anchor_b_open=1, use_cuda_graph=True,
            kv_dtype=torch.float32, acc_dtype=torch.float32,
        )
        cfg_g_eager = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=96, sink_len=4, local_window=16, page_size=16,
            min_cross_level=1, middle_b_open=1, anchor_b_open=1, use_cuda_graph=False,
            kv_dtype=torch.float32, acc_dtype=torch.float32,
        )
        c_g = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=2, num_kv_heads=1, head_dim=8,
            config=cfg_g, device=torch.device("cpu"), kv_dtype=torch.float32,
        )
        st_g = c_g.layers[0]
        st_g.append_tokens(torch.randn(2, 1, 52, 8), torch.randn(2, 1, 52, 8))
        for _ in range(3):
            olg, nlg = st_g.append_tokens(torch.randn(2, 1, 1, 8), torch.randn(2, 1, 1, 8))
            q_g_step = torch.randn(2, 2, 1, 8)
            og = run_incremental_bridge_attn_v80(q_g_step, st_g, olg, nlg, layer_idx=0, n_layers=1, config=cfg_g)
            og_ref = run_incremental_bridge_attn_v80(
                q_g_step, st_g, olg, nlg, layer_idx=0, n_layers=1, config=cfg_g_eager
            )
            assert og.shape == (2, 2, 1, 8) and float((og - og_ref).abs().max().item()) == 0.0
        assert graph_stats["captures"] == 1
        assert graph_stats["replays"] == 3
        assert _GLOBAL_DECODE_GRAPH_CACHE.hits == 2 and _GLOBAL_DECODE_GRAPH_CACHE.misses == 1

        # Verify A8 calib table (FP64->FP32 cast) ALSO hits CUDAGraph + fused Triton launcher path!
        triton_launches = [0]

        class _MockFusedTritonMod:
            class _K:
                def __getitem__(self, grid: Any) -> Any:
                    del grid

                    def _call(*args: Any, **kwargs: Any) -> None:
                        del args, kwargs
                        triton_launches[0] += 1

                    return _call

            _triton_decode_phase1_tc_kernel = _K()
            _triton_decode_phase23_kernel = _K()

        mp.setattr(fops, "can_use_triton_decode_v80", lambda q, p=16: True)
        mp.setattr(fops, "_load_triton_decode_module_v80", lambda: _MockFusedTritonMod())
        mp.setattr(_GLOBAL_DECODE_GRAPH_CACHE, "run_or_capture", orig_roc)
        cfg_a8g = BridgeDecodeConfigV80(
            arm="A8", max_seq_len=96, sink_len=4, local_window=16, page_size=16,
            min_cross_level=1, middle_b_open=1, anchor_b_open=1, use_cuda_graph=True,
            kv_dtype=torch.float32, acc_dtype=torch.float32,
            calib_table=BucketCalibrationTableV80(
                bucket_edges=(1.0,), eta=0.1, c_table={0: torch.tensor([[0.02, -0.01]], dtype=torch.float64)}
            ),
        )
        c_a8g = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=2, num_kv_heads=1, head_dim=64,
            config=cfg_a8g, device=torch.device("cpu"), kv_dtype=torch.float32,
        )
        c_a8g.layers[0].append_tokens(torch.randn(2, 1, 52, 64), torch.randn(2, 1, 52, 64))
        for _ in range(3):
            ola, nla = c_a8g.layers[0].append_tokens(torch.randn(2, 1, 1, 64), torch.randn(2, 1, 1, 64))
            oa = run_incremental_bridge_attn_v80(
                torch.randn(2, 2, 1, 64), c_a8g.layers[0], ola, nla, layer_idx=0, n_layers=1, config=cfg_a8g
            )
            assert oa.shape == (2, 2, 1, 64)
        assert graph_stats["captures"] == 2
        assert graph_stats["replays"] == 6
        assert _GLOBAL_DECODE_GRAPH_CACHE.hits == 4 and _GLOBAL_DECODE_GRAPH_CACHE.misses == 2
        assert triton_launches[0] == 4  # 2 kernels x (1 warmup + 1 capture), 0 eager launches on replay!
    clear_decode_cuda_graph_cache_v80()

    # 4. Exact compact non-power-of-2 tree byte parity & FP64 parity vs dense_bridge.arms (max_leaves in {0, 5, 17, 33})
    for t_max in (12, 84, 276, 532):
        cfg_np2 = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=t_max, sink_len=4, local_window=16, page_size=16,
            min_cross_level=2, middle_b_open=2, anchor_b_open=2, use_cuda_graph=False,
            kv_dtype=torch.float64, acc_dtype=torch.float64,
        )
        c_np2 = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=1, num_kv_heads=2, head_dim=8,
            config=cfg_np2, device=torch.device("cpu"), kv_dtype=torch.float64,
        )
        est_np2 = estimate_state_memory_bytes_v80(
            1, 1, 2, 8, t_max, sink_len=4, page_size=16, min_cross_level=2,
            kv_dtype=torch.float64, acc_dtype=torch.float64, cross_dtype=torch.float64,
        )
        assert c_np2.nbytes() == est_np2["total_bytes"]
    # Exact FP64 parity for compact non-pow2 max_leaves=5 (T=84) against power-of-2 max_leaves=8 (T=132)!
    torch.manual_seed(1790)
    cfg_5 = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=84, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=2, anchor_b_open=2, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    cfg_8 = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=132, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=2, anchor_b_open=2, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    q5, k5, v5 = (
        torch.randn(1, 4, 84, 8, dtype=torch.float64),
        torch.randn(1, 2, 84, 8, dtype=torch.float64),
        torch.randn(1, 2, 84, 8, dtype=torch.float64),
    )
    c_5 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=2, head_dim=8,
        config=cfg_5, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    c_8 = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=2, head_dim=8,
        config=cfg_8, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    ol5, nl5 = c_5.layers[0].append_tokens(k5, v5)
    ol8, nl8 = c_8.layers[0].append_tokens(k5, v5)
    o_inc5 = run_incremental_bridge_attn_v80(q5, c_5.layers[0], ol5, nl5, layer_idx=0, n_layers=1, config=cfg_5)
    o_ref8 = run_incremental_bridge_attn_v80(q5, c_8.layers[0], ol8, nl8, layer_idx=0, n_layers=1, config=cfg_8)
    assert float((o_inc5 - o_ref8).abs().max().item()) <= 1.0e-13

    # 5. Chunked prefill (prefill_chunk_size=16 vs unchunked) exact parity on uniform B=1, left-padded B=2, & Dense!
    torch.manual_seed(1791)
    m_ck = _SyntheticQwen2LM(
        vocab_size=32, d_model=16, n_layers=2, num_heads=4, num_kv_heads=2, head_dim=4
    ).double().eval()
    cfg_ck = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=96, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=2, anchor_b_open=2, prefill_q_chunk=32, prefill_chunk_size=16,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    p_u = torch.randint(0, 32, (1, 64), dtype=torch.int64)
    p_h = torch.randint(0, 32, (2, 64), dtype=torch.int64)
    # Leading 20 pads on row 0 and 18 pads on row 1 -> chunk [0..16] is 100% padding for BOTH rows!
    m_h = torch.ones((2, 64), dtype=torch.int64)
    m_h[0, :20] = 0
    m_h[1, :18] = 0

    with pytest.raises(ValueError, match="prefill_chunk_size"):
        generate_batched_v80(m_ck, p_u, max_new_tokens=2, prefill_chunk_size=0)

    # Dense explicit chunked prefill vs unchunked
    d_full = generate_batched_v80(m_ck, p_u, max_new_tokens=3)
    d_ck = generate_batched_v80(m_ck, p_u, max_new_tokens=3, prefill_chunk_size=16)
    assert torch.equal(d_ck["generated_ids"], d_full["generated_ids"])

    with transpile_qwen2_to_chord_bridge_v80(m_ck, config=cfg_ck):
        g_u_ck = generate_batched_v80(m_ck, p_u, max_new_tokens=4)
        g_u_un = generate_batched_v80(m_ck, p_u, max_new_tokens=4, prefill_chunk_size=512)
        assert torch.equal(g_u_ck["generated_ids"], g_u_un["generated_ids"])

        g_h_ck = generate_batched_v80(m_ck, p_h, attention_mask=m_h, max_new_tokens=4)
        g_h_un = generate_batched_v80(m_ck, p_h, attention_mask=m_h, max_new_tokens=4, prefill_chunk_size=512)
        assert torch.equal(g_h_ck["generated_ids"], g_h_un["generated_ids"])

        ch1 = [[[1], [2], [3]], [[4], [5], [6]]]
        sc1_ck = score_choices_batched_v80(m_ck, p_h, ch1, attention_mask=m_h)
        sc1_un = score_choices_batched_v80(m_ck, p_h, ch1, attention_mask=m_h, prefill_chunk_size=512)
        assert float((sc1_ck - sc1_un).abs().max().item()) <= 1.0e-12

        chm = [[[1, 2, 3], [4, 5]], [[6, 7], [8, 9, 10]]]
        scm_ck = score_choices_batched_v80(m_ck, p_h, chm, attention_mask=m_h)
        scm_un = score_choices_batched_v80(m_ck, p_h, chm, attention_mask=m_h, prefill_chunk_size=512)
        assert float((scm_ck - scm_un).abs().max().item()) <= 1.0e-12

        # 5b. P0-1: Single-sync chunked prefill (tolist_hits == 1 across generation, 1-tok, & multi-tok scoring!)
        orig_tl = Tensor.tolist
        tl_hits = [0]

        def _spy_tl(self: Tensor) -> Any:
            tl_hits[0] += 1
            return orig_tl(self)

        with monkeypatch.context() as mp:
            mp.setattr(Tensor, "tolist", _spy_tl)
            tl_hits[0] = 0
            generate_batched_v80(m_ck, p_h, attention_mask=m_h, max_new_tokens=2)
            assert tl_hits[0] == 1
            tl_hits[0] = 0
            score_choices_batched_v80(m_ck, p_h, ch1, attention_mask=m_h)
            assert tl_hits[0] == 1
            tl_hits[0] = 0
            score_choices_batched_v80(m_ck, p_h, chm, attention_mask=m_h)
            assert tl_hits[0] == 1

    # 5c. P0-2: Dense 1-token & multi-token choice scoring honor prefill_chunk_size (width <= 16 & <=1e-12 parity!)
    seen_widths: list[int] = []
    orig_bb = m_ck.model.forward

    def _spy_bb(*args: Any, **kwargs: Any) -> Any:
        inp = kwargs.get("input_ids", args[0] if args else None)
        if isinstance(inp, Tensor):
            seen_widths.append(int(inp.size(1)))
        return orig_bb(*args, **kwargs)

    d_sc1_un = score_choices_batched_v80(m_ck, p_h, ch1, attention_mask=m_h)
    d_scm_un = score_choices_batched_v80(m_ck, p_h, chm, attention_mask=m_h)
    with monkeypatch.context() as mp:
        mp.setattr(m_ck.model, "forward", _spy_bb)
        seen_widths.clear()
        d_sc1_ck = score_choices_batched_v80(m_ck, p_h, ch1, attention_mask=m_h, prefill_chunk_size=16)
        assert max(seen_widths) <= 16 and float((d_sc1_ck - d_sc1_un).abs().max().item()) <= 1.0e-12
        seen_widths.clear()
        d_scm_ck = score_choices_batched_v80(m_ck, p_h, chm, attention_mask=m_h, prefill_chunk_size=16)
        assert max(seen_widths) <= 16 and float((d_scm_ck - d_scm_un).abs().max().item()) <= 1.0e-12

    # 5d. P0-3: Exact FP32 alarm-boundary prefix-bound witness (0.0 diff between local & batched step-1!)
    import chord_v80.dense_bridge_decode.decode_frontier_fast as dff
    from chord_v80.dense_bridge_decode.triton_decode_kernels import _bridge_decode_pytorch_fallback_v80

    torch.manual_seed(444)
    cfg_ab = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=36, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
        middle_b_open=1, anchor_b_open=1, beam_width=2, tau_wake=0.2, use_cuda_graph=False,
        kv_dtype=torch.float32, acc_dtype=torch.float32,
    )
    c_ab = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=16,
        config=cfg_ab, device=torch.device("cpu"), kv_dtype=torch.float32,
    )
    st_ab = c_ab.layers[0]
    k_ab = torch.zeros(1, 1, 36, 16, dtype=torch.float32)
    v_ab = torch.zeros(1, 1, 36, 16, dtype=torch.float32)
    q_ab = torch.zeros(1, 1, 1, 16, dtype=torch.float32)
    q_ab[0, 0, 0, 0] = 1.0
    q_ab[0, 0, 0, -1] = 1.0
    k_ab[:, :, 0, :] = 0.125
    k_ab[:, :, 0, -1] = 34.451072692871094
    k_ab[:, :, 4:8, 0] = -4.0
    k_ab[:, :, 8:12, 0] = 4.0
    v_ab[:, :, 12:20, :] = 1.0
    st_ab.append_tokens(k_ab, v_ab)
    q_sc_ab = q_ab * (1.0 / (16.0**0.5))
    cov_ab = fops._build_cover_for_state_v80(
        st_ab, q_start=35, q_end=36, local_window=16, n_leaves_valid=st_ab.host_row_leaves[0],
        device=torch.device("cpu"),
    )
    fr_loc = dff.select_decode_frontier_ologt_v80(
        q_sc_ab, st_ab, cov_ab, cur_tlen=36, b_open=1, beam_width=2, tau_wake=0.2, gate_by_alarm=True,
        width_escalate_thresh=1.0,
    )
    q_pos_ab = torch.tensor([[35]], dtype=torch.int64)
    phi_bat, fr_bat = dff.select_decode_frontier_step1_batched_v80(
        q_sc_ab, st_ab, q_pos_ab, local_window=16, b_open=1, beam_width=2, tau_wake=0.2, gate_by_alarm=True,
        width_escalate_thresh=1.0,
    )
    assert torch.equal(fr_loc.z_low_log, fr_bat.z_low_log)
    assert torch.equal(fr_loc.alarm_closed, fr_bat.alarm_closed)
    o_loc_ab = _bridge_decode_pytorch_fallback_v80(
        q_ab, st_ab, q_pos_ab, cov_ab.p_hi_q.reshape(1, 1), fr_loc.closed_nodes, fr_loc.closed_valid,
        fr_loc.closed_lo, fr_loc.closed_width, fr_loc.closed_bar_x, fr_loc.open_pages, fr_loc.open_valid,
        local_window=16, use_cross_moment=True,
    )["o_out"]
    o_bat_ab = _bridge_decode_pytorch_fallback_v80(
        q_ab, st_ab, q_pos_ab, phi_bat, fr_bat.closed_nodes, fr_bat.closed_valid,
        fr_bat.closed_lo, fr_bat.closed_width, fr_bat.closed_bar_x, fr_bat.open_pages, fr_bat.open_valid,
        local_window=16, use_cross_moment=True,
    )["o_out"]
    assert float((o_loc_ab - o_bat_ab).abs().max().item()) == 0.0

    # 5e. P1: Zero-remote prefill chunk slices strictly :q_end (0 future reads, immune to future NaNs!)
    seen_klen: list[int] = []
    orig_exact = fops._exact_local_causal_attn_v80

    def _spy_exact(q_blk: Tensor, k_ctx: Tensor, v_ctx: Tensor, **kwargs: Any) -> Tensor:
        seen_klen.append(int(k_ctx.size(2)))
        return orig_exact(q_blk, k_ctx, v_ctx, **kwargs)

    cfg_sl = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
        middle_b_open=1, anchor_b_open=1, prefill_q_chunk=16, use_cuda_graph=False,
        kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_sl = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8,
        config=cfg_sl, device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    k_sl, v_sl, q_sl = (
        torch.randn(1, 1, 64, 8, dtype=torch.float64),
        torch.randn(1, 1, 64, 8, dtype=torch.float64),
        torch.randn(1, 2, 64, 8, dtype=torch.float64),
    )
    ol_sl, nl_sl = c_sl.layers[0].append_tokens(k_sl, v_sl)
    with monkeypatch.context() as mp:
        mp.setattr(fops, "_exact_local_causal_attn_v80", _spy_exact)
        o_sl = run_incremental_bridge_attn_v80(
            q_sl, c_sl.layers[0], ol_sl, nl_sl, layer_idx=0, n_layers=1, config=cfg_sl
        )
    assert seen_klen[:2] == [16, 32]
    # Mutating future keys [16:] to NaN leaves chunk 0 [0:16] bit-identical and finite!
    c_sl.layers[0].k_buf[:, :, 16:, :] = float("nan")
    o_sl_c0 = fops._run_prefill_chunk_v80(
        q_sl[:, :, :16, :], c_sl.layers[0], c_sl.layers[0], q_start=0, q_end=16, cur_tlen=64,
        n_leaves_valid=c_sl.layers[0].host_row_leaves[0], layer_idx=0, n_layers=1, config=cfg_sl,
    )
    assert torch.equal(o_sl_c0, o_sl[:, :, :16, :])


def test_cudagraph_shared_pool_and_reusable_wrapper_cache_zero_bleed(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1815/#1818/#1826: (dev,stream) pools, atomic lock, cross-stream handoff, Fake isolation, & stale-NaN!"""
    import weakref
    from collections import OrderedDict

    import chord_v80.dense_bridge_decode.generation as gen_mod
    import chord_v80.dense_bridge_decode.hf_transpiler as hft
    from chord_v80.dense_bridge_decode.triton_decode_kernels import (
        _GLOBAL_DECODE_GRAPH_CACHE,
        _bridge_decode_pytorch_fallback_v80,
    )

    # (a) Distinct (dev,stream) shared pools, per-dev capture streams, sync-before-clear, hit-clone & inf->no_grad!
    pool_calls = [0]
    seen_pools: list[Any] = []
    seen_cap_streams: list[Any] = []
    clear_order: list[str] = []

    class _PoolGraph:
        def __init__(self) -> None:
            self.fn: Any = None

        def replay(self) -> None:
            if self.fn is not None:
                self.fn()

    class _PoolCtx:
        def __init__(self, g: _PoolGraph, pool: Any = None, stream: Any = None) -> None:
            del g
            seen_pools.append(pool)
            seen_cap_streams.append(stream)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            del args

    class _FakeStream:
        def __init__(self, sid: int, dev_tag: Any = None) -> None:
            self.cuda_stream = sid
            self.dev_tag = dev_tag
            self.waited: list[Any] = []

        def wait_event(self, ev: Any) -> None:
            self.waited.append(ev)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeStream) and self.cuda_stream == other.cuda_stream

    class _FakeEvent:
        def __init__(self) -> None:
            self.recorded_on: Any = None

        def record(self, stream: Any = None) -> None:
            self.recorded_on = stream

    def _new_pool() -> tuple[str, int]:
        pool_calls[0] += 1
        return ("shared_pool", pool_calls[0])

    s0, s1 = _FakeStream(0), _FakeStream(777)
    cur_s = [s0]
    cur_dev = [0]
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "CUDAGraph", _PoolGraph, raising=False)
        mp.setattr(torch.cuda, "graph", _PoolCtx, raising=False)
        mp.setattr(torch.cuda, "graph_pool_handle", _new_pool, raising=False)
        mp.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream(900 + cur_dev[0], device), raising=False)
        mp.setattr(torch.cuda, "Event", _FakeEvent, raising=False)
        mp.setattr(torch.cuda, "current_stream", lambda device=None: cur_s[0], raising=False)
        mp.setattr(torch.cuda, "default_stream", lambda device=None: s0, raising=False)
        mp.setattr(
            torch.cuda, "synchronize",
            lambda device=None: clear_order.append(f"sync:{device}"), raising=False,
        )
        mp.setattr(torch.cuda, "is_available", lambda: True, raising=False)
        mp.setattr(torch.cuda, "current_device", lambda: cur_dev[0], raising=False)
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False, raising=False)
        mp.setattr(Tensor, "is_cuda", property(lambda self: True), raising=False)

        assert hft._normalize_device_key_v80(torch.device("cuda")) == hft._normalize_device_key_v80(
            torch.device("cuda:0")
        )
        assert hft._normalize_device_key_v80(torch.device("cuda:0")) != hft._normalize_device_key_v80(
            torch.device("cuda:1")
        )
        assert hft._normalize_device_key_v80(torch.device("cpu")) == ("cpu", -1)

        gcache = _CUDAGraphDecodeCacheV80(max_entries=16, max_bytes=1024 * 1024)
        p0 = torch.arange(8, dtype=torch.float32)
        with torch.inference_mode():
            out_step0 = gcache.run_or_capture(
                ("layer_0",), (p0,), (torch.ones(4, dtype=torch.float32),),
                lambda p, d: ((p[:4] + d).clone(),), enable_graph=True,
            )[0]
        slot0 = next(iter(gcache._slots.values()))
        slot0["graph"].fn = lambda _p=p0, _d=slot0["dyn_in"][0], _o=slot0["out"][0]: _o.copy_(_p[:4] + _d)
        snap0 = out_step0.clone()
        with torch.no_grad():
            out_step1 = gcache.run_or_capture(
                ("layer_0",), (p0,), (torch.full((4,), 5.0),),
                lambda p, d: ((p[:4] + d).clone(),), enable_graph=True,
            )[0]
            # Second hit overwrites static_out with 9.0 -> kills any mutation dropping .clone() on HIT return!
            out_step2 = gcache.run_or_capture(
                ("layer_0",), (p0,), (torch.full((4,), 9.0),),
                lambda p, d: ((p[:4] + d).clone(),), enable_graph=True,
            )[0]
        assert torch.equal(out_step0, snap0)
        assert torch.allclose(out_step1, p0[:4] + 5.0) and torch.allclose(out_step2, p0[:4] + 9.0)

        for idx in range(1, 5):
            p_b = torch.arange(8, dtype=torch.float32) + float(idx)
            d_b = torch.ones(4, dtype=torch.float32) * float(idx)
            gcache.run_or_capture((f"layer_{idx}",), (p_b,), (d_b,), lambda p, d: (p[:4] + d,), enable_graph=True)
        assert pool_calls[0] == 1 and seen_pools == [("shared_pool", 1)] * 5
        assert seen_cap_streams[0].cuda_stream == 900

        # Second concurrent stream & second device ID get distinct pools and per-device capture streams!
        cur_s[0] = s1
        gcache.run_or_capture(("layer_0",), (p0,), (torch.ones(4),), lambda p, d: (p[:4] + d,), enable_graph=True)
        assert pool_calls[0] == 2 and seen_pools[-1] == ("shared_pool", 2) and seen_cap_streams[-1] is s1

        cur_s[0], cur_dev[0] = s0, 1
        gcache.run_or_capture(("dev1_layer",), (p0,), (torch.ones(4),), lambda p, d: (p[:4] + d,), enable_graph=True)
        assert pool_calls[0] == 3 and seen_cap_streams[-1].cuda_stream == 901

        # Verify synchronize() runs STRICTLY BEFORE _slots.clear()!
        orig_slots_clear = gcache._slots.clear

        class _TrackedDict(OrderedDict):  # type: ignore[type-arg]
            def clear(self) -> None:
                clear_order.append("slots_clear")
                super().clear()

        tracked = _TrackedDict(gcache._slots)
        gcache._slots = tracked  # type: ignore[assignment]
        del orig_slots_clear
        clear_order.clear()
        gcache.clear()
        assert clear_order == ["sync:0", "sync:1", "slots_clear"]
        assert len(gcache._shared_pools) == 0 and len(gcache._capture_streams) == 0

    # (b) Reusable wrapper cache: atomic lock during reset(), release-before-alloc weakref, Fake isolation, handoff!
    torch.manual_seed(1815)
    model = _SyntheticQwen2LM(
        vocab_size=32, d_model=16, n_layers=2, num_heads=4, num_kv_heads=2, head_dim=4
    ).double().eval()
    cfg = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=96, sink_len=4, local_window=16, page_size=16,
        min_cross_level=1, middle_b_open=2, anchor_b_open=2, prefill_q_chunk=32, prefill_chunk_size=16,
        use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    prompts_b2 = [torch.randint(0, 32, (2, 48 - 4 * i), dtype=torch.int64) for i in range(5)]
    fresh_outs: list[Tensor] = []
    for p_b in prompts_b2:
        with transpile_qwen2_to_chord_bridge_v80(model, config=cfg):
            fresh_outs.append(generate_batched_v80(model, p_b, max_new_tokens=3)["generated_ids"])

    seen_ids: list[int] = []
    seen_ptrs: list[int] = []
    clear_calls = [0]
    orig_clear = hft.clear_decode_cuda_graph_cache_v80

    with monkeypatch.context() as mp:
        mp.setattr(
            hft, "clear_decode_cuda_graph_cache_v80",
            lambda: (clear_calls.__setitem__(0, clear_calls[0] + 1), orig_clear()),
        )
        wrapper = transpile_qwen2_to_chord_bridge_v80(model, config=cfg)
        try:
            for idx, p_b in enumerate(prompts_b2):
                ctx = torch.inference_mode() if idx == 0 else torch.no_grad()
                with ctx:
                    out_r = generate_batched_v80(model, p_b, max_new_tokens=3)
                assert torch.equal(out_r["generated_ids"], fresh_outs[idx])
                assert wrapper._reusable_cache is not None
                seen_ids.append(id(wrapper._reusable_cache))
                seen_ptrs.append(int(wrapper._reusable_cache.layers[0].k_buf.data_ptr()))
            assert len(set(seen_ids)) == 1 and len(set(seen_ptrs)) == 1 and clear_calls[0] == 0

            # Atomic lock rejects re-entry DURING cache.reset() (borrow & direct acquire), score, release & restore!
            live_c = wrapper._reusable_cache
            assert live_c is not None
            orig_reset = live_c.reset
            reentry_blocked = [0]

            def _spy_reset(_orig: Any = orig_reset) -> None:
                try:
                    wrapper.acquire_reusable_cache_v80(batch_size=2, device=torch.device("cpu"), dtype=torch.float64)
                except RuntimeError:
                    reentry_blocked[0] += 1
                _orig()

            live_c.reset = _spy_reset  # type: ignore[method-assign]
            wrapper.acquire_reusable_cache_v80(batch_size=2, device=torch.device("cpu"), dtype=torch.float64)
            assert reentry_blocked[0] == 1 and wrapper._reusable_in_use is False
            with wrapper.borrow_reusable_cache_v80(batch_size=2, device=torch.device("cpu"), dtype=torch.float64):
                assert reentry_blocked[0] == 2
                with pytest.raises(RuntimeError, match="already in use"):
                    generate_batched_v80(model, prompts_b2[0], max_new_tokens=2)
                with pytest.raises(RuntimeError, match="already in use"):
                    score_choices_batched_v80(model, prompts_b2[0], [[[1], [2]], [[3], [4]]])
                with pytest.raises(RuntimeError, match="already in use"):
                    generate_batched_v80(
                        model, prompts_b2[0], max_new_tokens=2,
                        cache_factory=lambda b, d, dt: wrapper.allocate_cache(batch_size=b, device=d, dtype=dt),
                    )
                with pytest.raises(RuntimeError, match="owns it"):
                    wrapper.release_reusable_cache()
                with pytest.raises(RuntimeError, match="active call"):
                    wrapper.restore()
            live_c.reset = orig_reset  # type: ignore[method-assign]
            del _spy_reset, orig_reset

            # Post-Fake restore & Fake ephemeral gen leave eager graphs untouched!
            sentinel_key = ("eager_sentinel",)
            _GLOBAL_DECODE_GRAPH_CACHE._slots[sentinel_key] = {"bytes": 0}
            try:
                with FakeTensorMode():
                    m_fk = _SyntheticQwen2LM(
                        vocab_size=16, d_model=8, n_layers=1, num_heads=2, num_kv_heads=1, head_dim=4
                    )
                    w_fk = transpile_qwen2_to_chord_bridge_v80(m_fk, config=cfg)
                    fk_c = w_fk.acquire_reusable_cache_v80(
                        batch_size=1, device=torch.device("cpu"), dtype=torch.float32
                    )
                    assert fk_c is not wrapper._reusable_cache
                    generate_batched_v80(
                        m_fk, torch.ones((1, 8), dtype=torch.int64), max_new_tokens=1,
                        cache_factory=lambda b, d, dt: w_fk.allocate_cache(batch_size=b, device=d, dtype=dt),
                    )
                w_fk.restore()  # Eager-mode restore of Fake wrapper (prev is None) must NOT wipe eager graphs!
                assert sentinel_key in _GLOBAL_DECODE_GRAPH_CACHE._slots
            finally:
                _GLOBAL_DECODE_GRAPH_CACHE._slots.pop(sentinel_key, None)

            # Release-before-allocate order: old cache weakref is DEAD & clear ran INSIDE allocate_cache on B=2 -> B=1!
            old_wref = weakref.ref(live_c)
            del live_c
            rel_before_alloc = {"dead": False, "cleared": False}
            orig_alloc = wrapper.allocate_cache
            prev_clears = clear_calls[0]

            def _checked_alloc(*args: Any, **kwargs: Any) -> IncrementalDyadicBridgeCacheV80:
                rel_before_alloc["dead"] = old_wref() is None
                rel_before_alloc["cleared"] = clear_calls[0] > prev_clears
                return orig_alloc(*args, **kwargs)

            wrapper.allocate_cache = _checked_alloc  # type: ignore[method-assign]
            p_b1 = torch.randint(0, 32, (1, 40), dtype=torch.int64)
            generate_batched_v80(model, p_b1, max_new_tokens=2)
            wrapper.allocate_cache = orig_alloc  # type: ignore[method-assign]
            assert rel_before_alloc["dead"] is True and rel_before_alloc["cleared"] is True

            # Cross-stream handoff: borrowing on s0 then s1 calls s1.wait_event(ev) before cache.reset()!
            with monkeypatch.context() as mp_cs:
                cs_s0, cs_s1 = _FakeStream(10), _FakeStream(20)
                cs_cur = [cs_s0]
                mp_cs.setattr(torch.cuda, "is_available", lambda: True, raising=False)
                mp_cs.setattr(torch.cuda, "current_stream", lambda device=None: cs_cur[0], raising=False)
                mp_cs.setattr(torch.cuda, "Event", _FakeEvent, raising=False)
                mp_cs.setattr(
                    wrapper,
                    "allocate_cache",
                    lambda **kw: orig_alloc(batch_size=kw["batch_size"], device=torch.device("cpu"), dtype=kw["dtype"]),
                )
                fake_cuda_dev = type("_FakeCudaDev", (), {"type": "cuda", "index": 0})()
                mp_cs.setattr(wrapper, "_default_device_dtype", lambda: (fake_cuda_dev, torch.float64))
                with wrapper.borrow_reusable_cache_v80(batch_size=1):
                    pass
                assert wrapper._reusable_last_stream_id == 10 and wrapper._reusable_last_event is not None
                cs_cur[0] = cs_s1
                with wrapper.borrow_reusable_cache_v80(batch_size=1):
                    pass
                assert len(cs_s1.waited) == 1 and cs_s1.waited[0].recorded_on is cs_s0
                # Distinct CUDA device indices (cuda:0 vs cuda:1) allocate distinct reusable caches!
                c_dev0 = wrapper._reusable_cache
                fake_cuda_dev1 = type("_FakeCudaDev", (), {"type": "cuda", "index": 1})()
                mp_cs.setattr(wrapper, "_default_device_dtype", lambda: (fake_cuda_dev1, torch.float64))
                with wrapper.borrow_reusable_cache_v80(batch_size=1):
                    assert wrapper._reusable_cache is not c_dev0
                # Failed wait_event preserves prior (last_stream_id, last_event) & releases _reusable_in_use!
                prev_sid, prev_ev = wrapper._reusable_last_stream_id, wrapper._reusable_last_event

                class _FailWaitStream(_FakeStream):
                    def wait_event(self, ev: Any) -> None:
                        raise RuntimeError("wait boom")

                cs_cur[0] = _FailWaitStream(99)
                with pytest.raises(RuntimeError, match="wait boom"), wrapper.borrow_reusable_cache_v80(batch_size=1):
                    pass
                assert wrapper._reusable_in_use is False
                assert wrapper._reusable_last_stream_id == prev_sid and wrapper._reusable_last_event is prev_ev
                # Failed Event.record() MUST NOT publish unrecorded event -> sets _reusable_needs_sync -> syncs next!
                cs_cur[0] = cs_s1
                sync_hits: list[Any] = []
                mp_cs.setattr(torch.cuda, "synchronize", lambda device=None: sync_hits.append(device), raising=False)

                class _FailRecEvent(_FakeEvent):
                    def record(self, stream: Any = None) -> None:
                        raise RuntimeError("rec boom")

                mp_cs.setattr(torch.cuda, "Event", _FailRecEvent, raising=False)
                with pytest.raises(RuntimeError, match="rec boom"), wrapper.borrow_reusable_cache_v80(batch_size=1):
                    pass
                assert wrapper._reusable_in_use is False
                assert wrapper._reusable_last_event is None and wrapper._reusable_needs_sync is True
                # Next acquire/borrow runs torch.cuda.synchronize(dev) and clears _reusable_needs_sync!
                mp_cs.setattr(torch.cuda, "Event", _FakeEvent, raising=False)
                wrapper.acquire_reusable_cache_v80(batch_size=1)
                assert len(sync_hits) == 1 and wrapper._reusable_needs_sync is False
                # Direct acquire_reusable_cache_v80 publishes stream event so borrow on cs_s0 waits on cs_s1!
                assert wrapper._reusable_last_stream_id == 20 and wrapper._reusable_last_event is not None
                cs_cur[0] = cs_s0
                with wrapper.borrow_reusable_cache_v80(batch_size=1):
                    pass
                assert len(cs_s0.waited) == 1 and cs_s0.waited[0].recorded_on is cs_s1
                wrapper.release_reusable_cache()

            # Independent nested-call probes AND zero-alias weakref death at ExitStack.__exit__ (1-tok & multi-tok)!
            orig_bb_fwd = model.model.forward
            orig_borrow = wrapper.borrow_reusable_cache_v80
            for choices_case in ([[[1], [2]]], [[[1, 2], [3, 4]]]):
                probe_hits, dead_at_exit = [0], [False]

                @contextlib.contextmanager
                def _checked_borrow(_dead: list[bool] = dead_at_exit, **kw: Any) -> Any:
                    with orig_borrow(**kw):
                        eph_c = wrapper.allocate_cache(**kw)
                        wref_c = weakref.ref(eph_c)
                        try:
                            yield eph_c
                        finally:
                            del eph_c
                            gc.collect()
                            _dead[0] = wref_c() is None

                def _nested_check_fwd(*a: Any, _hits: list[int] = probe_hits, **kw: Any) -> Any:
                    if _hits[0] == 0:
                        _hits[0] += 1
                        with pytest.raises(RuntimeError, match="already in use"):
                            generate_batched_v80(model, p_b1, max_new_tokens=1)
                    return orig_bb_fwd(*a, **kw)

                model.model.forward = _nested_check_fwd  # type: ignore[method-assign]
                wrapper.borrow_reusable_cache_v80 = _checked_borrow  # type: ignore[method-assign]
                try:
                    assert score_choices_batched_v80(model, p_b1, choices_case).shape == (1, 2)
                    assert probe_hits[0] == 1 and dead_at_exit[0] is True
                finally:
                    model.model.forward = orig_bb_fwd  # type: ignore[method-assign]
                    wrapper.borrow_reusable_cache_v80 = orig_borrow  # type: ignore[method-assign]

            # Ephemeral cache_factory cleanup on success & error
            eph_clears = [0]
            orig_gen_clear = gen_mod.clear_decode_cuda_graph_cache_v80
            mp.setattr(
                gen_mod, "clear_decode_cuda_graph_cache_v80",
                lambda: (eph_clears.__setitem__(0, eph_clears[0] + 1), orig_gen_clear()),
            )
            generate_batched_v80(
                model, p_b1, max_new_tokens=2,
                cache_factory=lambda b, d, dt: wrapper.allocate_cache(batch_size=b, device=d, dtype=dt),
            )
            assert eph_clears[0] == 1
            with pytest.raises(ValueError, match="zero valid tokens"):
                generate_batched_v80(
                    model, p_b1, attention_mask=torch.zeros((1, 40), dtype=torch.int64),
                    max_new_tokens=2,
                    cache_factory=lambda b, d, dt: wrapper.allocate_cache(batch_size=b, device=d, dtype=dt),
                )
            assert eph_clears[0] == 2
        finally:
            wrapper.restore()
        assert wrapper._reusable_cache is None and wrapper._reusable_cache_key is None
        # Post-restore ownership rejection across all 3 reusable/external entry points!
        with pytest.raises(RuntimeError, match="restored"):
            wrapper.acquire_reusable_cache_v80(batch_size=1)
        with pytest.raises(RuntimeError, match="restored"), wrapper.borrow_reusable_cache_v80(batch_size=1):
            pass
        with pytest.raises(RuntimeError, match="restored"), wrapper.reserve_external_cache_slot_v80():
            pass

    # (c) Right-padded prompt parity (incl. trailing all-pad chunk!) & all-zero attention_mask ValueError!
    p_solo = torch.randint(0, 32, (1, 24), dtype=torch.int64)
    p_rpad = torch.cat((p_solo, torch.zeros((1, 24), dtype=torch.int64)), dim=1)
    m_rpad = torch.cat((torch.ones((1, 24), dtype=torch.int64), torch.zeros((1, 24), dtype=torch.int64)), dim=1)
    with pytest.raises(ValueError, match="zero valid tokens"):
        score_choices_batched_v80(model, p_solo, [[[1], [2]]], attention_mask=torch.zeros((1, 24), dtype=torch.int64))
    d_solo = generate_batched_v80(model, p_solo, max_new_tokens=3)
    d_rpad = generate_batched_v80(model, p_rpad, attention_mask=m_rpad, max_new_tokens=3, prefill_chunk_size=16)
    assert torch.equal(d_rpad["generated_ids"], d_solo["generated_ids"])
    d_sc_solo = score_choices_batched_v80(model, p_solo, [[[1, 2], [3, 4]]])
    d_sc_rpad = score_choices_batched_v80(
        model, p_rpad, [[[1, 2], [3, 4]]], attention_mask=m_rpad, prefill_chunk_size=16
    )
    assert float((d_sc_rpad - d_sc_solo).abs().max().item()) <= 1.0e-12
    with transpile_qwen2_to_chord_bridge_v80(model, config=cfg):
        c_solo = generate_batched_v80(model, p_solo, max_new_tokens=3)
        c_rpad = generate_batched_v80(model, p_rpad, attention_mask=m_rpad, max_new_tokens=3)
        assert torch.equal(c_rpad["generated_ids"], c_solo["generated_ids"])
        c_sc_solo = score_choices_batched_v80(model, p_solo, [[[1, 2], [3, 4]]])
        c_sc_rpad = score_choices_batched_v80(model, p_rpad, [[[1, 2], [3, 4]]], attention_mask=m_rpad)
        assert float((c_sc_rpad - c_sc_solo).abs().max().item()) <= 1.0e-12
        # Zero extra .item() host syncs on masked Chord prefill & all-zero validation (single-chunk & multi-chunk)!
        item_hits = [0]
        orig_item = Tensor.item
        with monkeypatch.context() as mp_it:
            mp_it.setattr(Tensor, "item", lambda self: (item_hits.__setitem__(0, item_hits[0] + 1), orig_item(self))[1])
            score_choices_batched_v80(model, p_rpad, [[[1], [2]]], attention_mask=m_rpad)
            assert item_hits[0] == 0
            with pytest.raises(ValueError, match="zero valid tokens"):
                score_choices_batched_v80(
                    model, p_solo[:, :8], [[[1], [2]]], attention_mask=torch.zeros((1, 8), dtype=torch.int64)
                )
            with pytest.raises(ValueError, match="zero valid tokens"):
                score_choices_batched_v80(
                    model, p_rpad, [[[1], [2]]], attention_mask=torch.zeros((1, 48), dtype=torch.int64)
                )
            assert item_hits[0] == 0

    # (d) Stale-NaN immunity in BOTH _bridge_decode_pytorch_fallback_v80 AND _exact_local_causal_attn_v80 (p_hi==0)!
    cfg_nan = BridgeDecodeConfigV80(
        arm="A7", max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
        middle_b_open=1, anchor_b_open=1, use_cuda_graph=False, kv_dtype=torch.float64, acc_dtype=torch.float64,
    )
    c_dirty = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8, config=cfg_nan,
        device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    c_clean = IncrementalDyadicBridgeCacheV80(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=8, config=cfg_nan,
        device=torch.device("cpu"), kv_dtype=torch.float64,
    )
    c_dirty.layers[0].k_buf.fill_(float("nan"))
    c_dirty.layers[0].v_buf.fill_(float("nan"))
    c_dirty.reset()
    k_sh, v_sh, q_sh = (
        torch.randn(1, 1, 40, 8, dtype=torch.float64),
        torch.randn(1, 1, 40, 8, dtype=torch.float64),
        torch.randn(1, 2, 1, 8, dtype=torch.float64),
    )
    c_dirty.layers[0].append_tokens(k_sh, v_sh)
    c_clean.layers[0].append_tokens(k_sh, v_sh)
    qp_sh, phi_sh = torch.tensor([[39]], dtype=torch.int64), torch.tensor([[1]], dtype=torch.int64)
    cn_sh = torch.tensor([[[[0]]]], dtype=torch.int64).expand(1, 2, 1, 1)
    cv_sh = torch.ones((1, 2, 1, 1), dtype=torch.bool)
    z_sh = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
    op_sh = torch.zeros((1, 2, 1, 1), dtype=torch.int64)
    o_dir = _bridge_decode_pytorch_fallback_v80(
        q_sh, c_dirty.layers[0], qp_sh, phi_sh, cn_sh, cv_sh, z_sh, z_sh, z_sh, op_sh, cv_sh, local_window=16
    )["o_out"]
    o_cln = _bridge_decode_pytorch_fallback_v80(
        q_sh, c_clean.layers[0], qp_sh, phi_sh, cn_sh, cv_sh, z_sh, z_sh, z_sh, op_sh, cv_sh, local_window=16
    )["o_out"]
    assert bool(torch.isfinite(o_dir).all()) and torch.equal(o_dir, o_cln)
    # Heterogeneous short-row [3, 12] zero-remote (p_hi==0) decode after stale-NaN reset across fp32/bf16/fp64!
    for dt_nan in (torch.float32, torch.bfloat16, torch.float64):
        acc_nan = torch.float64 if dt_nan == torch.float64 else torch.float32
        cfg_het = BridgeDecodeConfigV80(
            arm="A7", max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=1,
            middle_b_open=1, anchor_b_open=1, use_cuda_graph=False, kv_dtype=dt_nan, acc_dtype=acc_nan,
        )
        ch_dir = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=2, num_kv_heads=1, head_dim=8, config=cfg_het,
            device=torch.device("cpu"), kv_dtype=dt_nan,
        )
        ch_cln = IncrementalDyadicBridgeCacheV80(
            n_layers=1, batch_size=2, num_kv_heads=1, head_dim=8, config=cfg_het,
            device=torch.device("cpu"), kv_dtype=dt_nan,
        )
        ch_dir.layers[0].k_buf.fill_(float("nan"))
        ch_dir.layers[0].v_buf.fill_(float("nan"))
        ch_dir.reset()
        kh, vh = torch.randn(2, 1, 12, 8, dtype=dt_nan), torch.randn(2, 1, 12, 8, dtype=dt_nan)
        vm_h = torch.zeros((2, 12), dtype=torch.bool)
        vm_h[0, :3], vm_h[1, :12] = True, True
        ch_dir.layers[0].append_tokens(kh, vh, valid_mask=vm_h)
        ch_cln.layers[0].append_tokens(kh, vh, valid_mask=vm_h)
        q_h, k1, v1 = (
            torch.randn(2, 2, 1, 8, dtype=dt_nan),
            torch.randn(2, 1, 1, 8, dtype=dt_nan),
            torch.randn(2, 1, 1, 8, dtype=dt_nan),
        )
        old_d, new_d = ch_dir.layers[0].append_tokens(k1, v1)
        old_c, new_c = ch_cln.layers[0].append_tokens(k1, v1)
        oh_dir = run_incremental_bridge_attn_v80(
            q_h, ch_dir.layers[0], old_d, new_d, layer_idx=0, n_layers=1, config=cfg_het
        )
        oh_cln = run_incremental_bridge_attn_v80(
            q_h, ch_cln.layers[0], old_c, new_c, layer_idx=0, n_layers=1, config=cfg_het
        )
        assert bool(torch.isfinite(oh_dir).all()) and torch.equal(oh_dir, oh_cln)
