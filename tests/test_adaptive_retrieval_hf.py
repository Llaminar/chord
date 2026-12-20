# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for HF wrappers, transactional patching, compact masks, and shootout runner."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.adaptive_retrieval import (
    AdaptiveDyadicConfigV80,
    AdaptiveDyadicHFAttentionWrapperV80,
    patch_hf_model_adaptive_dyadic_v80,
    run_same_config_shootout_on_model_v80,
    unpatch_hf_model_v80,
)
from chord_v80.adaptive_retrieval.hf_utils import (
    _chord_v80_compact_mask_pre_hook,
    _detect_rotary_dim_from_config,
    _extract_key_valid_mask_from_attn_mask,
    _forward_last_logit_only,
    _get_hf_cache_seq_len,
    _get_hf_decoder_layers,
    _get_hf_text_model,
    _hf_cache_kwarg_name,
    _infer_attn_head_geometry,
    _Qwen35PureLinearAttnWrapperV80,
    _remove_compact_mask_hook,
    _summarize_stats_host,
)


class _SimpleKVStore:
    """Minimal HF DynamicCache-compatible cache object (pure PyTorch, no transformers dependency)."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < len(self.key_cache):
            return int(self.key_cache[layer_idx].shape[-2])
        return 0

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(torch.empty(0, device=key_states.device, dtype=key_states.dtype))
            self.value_cache.append(torch.empty(0, device=value_states.device, dtype=value_states.dtype))
        if self.key_cache[layer_idx].numel() == 0:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class _MockAttn(nn.Module):
    def __init__(
        self, hidden: int, h_q: int, h_kv: int, head_dim: int, *, gated_q: bool = False, qk_norm: bool = False
    ) -> None:
        super().__init__()
        self.num_heads = h_q
        self.num_key_value_heads = h_kv
        self.head_dim = head_dim
        q_out = (2 if gated_q else 1) * h_q * head_dim
        self.q_proj = nn.Linear(hidden, q_out, bias=False)
        self.k_proj = nn.Linear(hidden, h_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, h_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(h_q * head_dim, hidden, bias=False)
        if qk_norm:
            self.q_norm = nn.RMSNorm(head_dim)
            self.k_norm = nn.RMSNorm(head_dim)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, None]:
        return self.o_proj(self.q_proj(hidden_states)[..., : self.num_heads * self.head_dim]), None


class _MockDecoderLayer(nn.Module):
    def __init__(
        self, hidden: int, h_q: int, h_kv: int, head_dim: int, *, gated_q: bool = False, qk_norm: bool = False
    ) -> None:
        super().__init__()
        self.self_attn = _MockAttn(hidden, h_q, h_kv, head_dim, gated_q=gated_q, qk_norm=qk_norm)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
    ) -> torch.Tensor:
        out, _ = self.self_attn(
            x,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        return x + out


class _MockTextBackbone(nn.Module):
    def __init__(
        self,
        vocab: int,
        hidden: int,
        h_q: int,
        h_kv: int,
        head_dim: int,
        n_layers: int,
        *,
        gated_q: bool = False,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [_MockDecoderLayer(hidden, h_q, h_kv, head_dim, gated_q=gated_q, qk_norm=qk_norm) for _ in range(n_layers)]
        )
        self.norm = nn.RMSNorm(hidden)
        self.head_dim = head_dim

    def _update_causal_mask(
        self, attention_mask: torch.Tensor | None, *args: Any, **kwargs: Any
    ) -> torch.Tensor | None:
        return attention_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        x = self.embed_tokens(input_ids)
        bsz, q_len = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(q_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        mask = self._update_causal_mask(attention_mask, x)
        if use_cache and past_key_values is None:
            past_key_values = _SimpleKVStore()
        ang = position_ids.to(dtype=x.dtype).unsqueeze(-1) * 0.01
        cos = torch.cos(ang).expand(bsz, q_len, self.head_dim)
        sin = torch.sin(ang).expand(bsz, q_len, self.head_dim)
        for layer in self.layers:
            x = layer(x, (cos, sin), attention_mask=mask, past_key_values=past_key_values if use_cache else None)
        return SimpleNamespace(last_hidden_state=self.norm(x), past_key_values=past_key_values)


class _MockCausalLM(nn.Module):
    def __init__(
        self,
        vocab: int = 260,
        hidden: int = 16,
        h_q: int = 2,
        h_kv: int = 1,
        head_dim: int = 8,
        n_layers: int = 2,
        *,
        gated_q: bool = False,
        qk_norm: bool = False,
        support_logits_to_keep: bool = True,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=head_dim,
            max_position_embeddings=512,
            partial_rotary_factor=0.5,
        )
        self.model = _MockTextBackbone(vocab, hidden, h_q, h_kv, head_dim, n_layers, gated_q=gated_q, qk_norm=qk_norm)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self._support_l2k = support_logits_to_keep

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        logits_to_keep: int | None = None,
    ) -> SimpleNamespace:
        if logits_to_keep is not None and not self._support_l2k:
            raise TypeError("unexpected keyword argument 'logits_to_keep'")
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        h = out.last_hidden_state[:, -logits_to_keep:, :] if logits_to_keep else out.last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h), past_key_values=out.past_key_values)


class _ByteTok:
    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [int(b) + 1 for b in text.encode("utf-8")]}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = [int(i) - 1 for i in ids if (not skip_special_tokens or int(i) != 0) and 1 <= int(i) <= 256]
        return bytes(raw).decode("utf-8", errors="replace")


def test_hf_utils_geometry_rotary_mask_and_cache_helpers() -> None:
    # Rotary dim detection across config styles
    assert _detect_rotary_dim_from_config(SimpleNamespace(rope_parameters={"partial_rotary_factor": 0.25}), 64) == 16
    assert (
        _detect_rotary_dim_from_config(SimpleNamespace(text_config=SimpleNamespace(partial_rotary_factor=0.5)), 64)
        == 32
    )
    assert _detect_rotary_dim_from_config(SimpleNamespace(rope_scaling={"partial_rotary_factor": 0.5}), 64) == 32
    assert _detect_rotary_dim_from_config(SimpleNamespace(), 64) == 64

    # Head geometry inference (explicit, config-derived, and error paths)
    a_cfg = SimpleNamespace(
        head_dim=8,
        q_proj=nn.Linear(16, 16, bias=False),
        k_proj=nn.Linear(16, 8, bias=False),
        config=SimpleNamespace(num_attention_heads=2, num_key_value_heads=1, hidden_size=16),
    )
    assert _infer_attn_head_geometry(a_cfg) == (2, 1, 8)
    assert (
        _infer_attn_head_geometry(
            SimpleNamespace(head_dim=8, o_proj=nn.Linear(16, 16, bias=False), k_proj=nn.Linear(16, 8, bias=False))
        )
        == (2, 1, 8)
    )
    assert (
        _infer_attn_head_geometry(
            SimpleNamespace(head_dim=8, q_proj=nn.Linear(16, 16, bias=False), k_proj=nn.Linear(16, 8, bias=False))
        )
        == (2, 1, 8)
    )

    # Key valid mask extraction (2D bool, 2D int, 2D float additive, None, and rejections)
    assert _extract_key_valid_mask_from_attn_mask(None, 2, 5) is None
    m_bool = _extract_key_valid_mask_from_attn_mask(torch.tensor([[True, False, True]]), 1, 3)
    assert m_bool is not None and m_bool.tolist() == [[True, False, True]]
    m_int = _extract_key_valid_mask_from_attn_mask(torch.tensor([[1, 0, 1]]), 1, 3)
    assert m_int is not None and m_int.tolist() == [[True, False, True]]
    m_flt = _extract_key_valid_mask_from_attn_mask(torch.tensor([[1.0, 0.0, 1.0]]), 1, 3)
    assert m_flt is not None and m_flt.tolist() == [[True, False, True]]
    for bad_m in (
        torch.ones((1, 1, 3, 3), dtype=torch.bool),
        torch.ones((2, 3), dtype=torch.bool),
        torch.ones((1, 4), dtype=torch.bool),
    ):
        with pytest.raises(ValueError):
            _extract_key_valid_mask_from_attn_mask(bad_m, 1, 3)

    # Cache seq len inspection across cache layouts
    assert _get_hf_cache_seq_len(None, 0) is None
    kv = _SimpleKVStore()
    kv.update(torch.zeros((1, 1, 5, 4)), torch.zeros((1, 1, 5, 4)), 0)
    assert _get_hf_cache_seq_len(kv, 0) == 5
    assert _get_hf_cache_seq_len(SimpleNamespace(layers=[SimpleNamespace(get_seq_length=lambda: 7)]), 0) == 7
    assert _get_hf_cache_seq_len(SimpleNamespace(layers=[SimpleNamespace(keys=torch.zeros((1, 1, 9, 4)))]), 0) == 0
    assert _get_hf_cache_seq_len(SimpleNamespace(key_cache=[torch.zeros((1, 1, 11, 4))]), 0) == 11
    assert _get_hf_cache_seq_len(SimpleNamespace(), 0) is None

    # Text model resolution across CausalLM, VLM wrappers, and bare backbone + error
    m_std = _MockCausalLM()
    assert _get_hf_text_model(m_std) is m_std.model
    assert len(_get_hf_decoder_layers(m_std)) == 2
    vlm1 = SimpleNamespace(model=SimpleNamespace(language_model=m_std.model))
    vlm2 = SimpleNamespace(language_model=SimpleNamespace(model=m_std.model))
    vlm3 = SimpleNamespace(language_model=m_std.model)
    assert _get_hf_text_model(vlm1) is m_std.model
    assert _get_hf_text_model(vlm2) is m_std.model
    assert _get_hf_text_model(vlm3) is m_std.model
    assert _get_hf_text_model(m_std.model) is m_std.model
    with pytest.raises(ValueError):
        _get_hf_text_model(nn.Linear(4, 4))

    # Empty stats summary + kwarg detection
    empty_sum = _summarize_stats_host([], 4)
    assert empty_sum["mean_extra_pages"] == 0.0 and empty_sum["kl_bound_status"] == "empty"
    assert _hf_cache_kwarg_name(_MockAttn(16, 2, 1, 8)) == "past_key_values"

    # Compact mask pre-hook with valid/invalid mask & dict
    mod_h = SimpleNamespace(config=SimpleNamespace(layer_types=["full_attention", "linear_attention"]))
    _, kw_out = _chord_v80_compact_mask_pre_hook(
        mod_h,
        (),
        {"attention_mask": torch.ones((1, 4), dtype=torch.long), "input_ids": torch.ones((1, 4), dtype=torch.long)},
    )
    assert isinstance(kw_out["attention_mask"], dict) and "full_attention" in kw_out["attention_mask"]
    with pytest.raises(ValueError):
        _chord_v80_compact_mask_pre_hook(mod_h, (), {"attention_mask": torch.ones((1, 1, 4, 4))})
    _remove_compact_mask_hook(mod_h)


def test_hf_wrapper_patch_unpatch_prefill_decode_and_shootout() -> None:
    torch.manual_seed(21)
    # Test both standard Qwen2-like and gated-Q + qk_norm Qwen3.5-like models
    for gated, qkn in ((False, False), (True, True)):
        mdl = _MockCausalLM(vocab=260, hidden=16, h_q=2, h_kv=1, head_dim=8, n_layers=2, gated_q=gated, qk_norm=qkn)
        cfg = AdaptiveDyadicConfigV80(
            sink_tokens=2, window_size=8, page_size=4, beam_width=1, extra_page_budget=2, rotary_dim=4
        )
        wrappers = patch_hf_model_adaptive_dyadic_v80(mdl, cfg, max_seqlen=128)
        assert len(wrappers) == 2
        # Double-patching unwraps cleanly
        wrappers2 = patch_hf_model_adaptive_dyadic_v80(mdl, cfg, max_seqlen=128)
        assert len(wrappers2) == 2

        ids = torch.randint(1, 100, (1, 24), dtype=torch.int64)
        mask = torch.ones((1, 24), dtype=torch.int64)
        mask[0, 3] = 0
        # Prefill with cache + 2 decode steps + prefix mutation + stateless forward + chunked extension (q_len > 1 with
        # cache)
        lg0, kv = _forward_last_logit_only(mdl, input_ids=ids, attention_mask=mask, use_cache=True)
        assert lg0.shape == (1, 1, 260) and kv is not None
        nxt = lg0.argmax(dim=-1)
        mask1 = torch.cat([mask, torch.ones((1, 1), dtype=torch.int64)], dim=1)
        lg1, kv = _forward_last_logit_only(
            mdl,
            input_ids=nxt,
            attention_mask=mask1,
            position_ids=torch.tensor([[24]]),
            past_key_values=kv,
            use_cache=True,
        )
        assert lg1.shape == (1, 1, 260)
        # Mutate prefix bit in attention_mask on next decode step (must raise ValueError on CPU per R4-04)
        mask2_bad = torch.cat([mask1, torch.ones((1, 1), dtype=torch.int64)], dim=1)
        mask2_bad[0, 2] = 0
        with pytest.raises(ValueError):
            _forward_last_logit_only(
                mdl,
                input_ids=nxt,
                attention_mask=mask2_bad,
                position_ids=torch.tensor([[25]]),
                past_key_values=kv,
                use_cache=True,
            )
        # Valid next decode step + multi-token chunked continuation (q_len=2 with existing cache!)
        mask2 = torch.cat([mask1, torch.ones((1, 1), dtype=torch.int64)], dim=1)
        lg2, kv = _forward_last_logit_only(
            mdl,
            input_ids=nxt,
            attention_mask=mask2,
            position_ids=torch.tensor([[25]]),
            past_key_values=kv,
            use_cache=True,
        )
        assert lg2.shape == (1, 1, 260)
        mask_c = torch.cat([mask2, torch.ones((1, 2), dtype=torch.int64)], dim=1)
        with pytest.raises(ValueError):
            _forward_last_logit_only(
                mdl,
                input_ids=torch.randint(1, 100, (1, 2)),
                attention_mask=mask_c,
                position_ids=torch.tensor([[26, 27]]),
                past_key_values=kv,
                use_cache=True,
            )
        # Stateless (use_cache=False) forward
        out_nc = mdl(input_ids=ids, attention_mask=mask, use_cache=False)
        assert out_nc.logits.shape == (1, 24, 260)
        # Reject 4D mask on patched _update_causal_mask
        with pytest.raises(ValueError):
            mdl(input_ids=ids, attention_mask=torch.ones((1, 1, 24, 24)), use_cache=False)
        unpatch_hf_model_v80(mdl)
        assert not isinstance(mdl.model.layers[0].self_attn, AdaptiveDyadicHFAttentionWrapperV80)

    # Fallback path in _forward_last_logit_only when model does not accept logits_to_keep
    mdl_no_l2k = _MockCausalLM(support_logits_to_keep=False)
    lg_fb, _ = _forward_last_logit_only(mdl_no_l2k, input_ids=torch.randint(1, 50, (1, 8)), use_cache=False)
    assert lg_fb.shape == (1, 1, 260)

    # End-to-end model-agnostic shootout on mock model across 2 arms + validation errors
    mdl_s = _MockCausalLM(vocab=260, hidden=16, h_q=2, h_kv=1, head_dim=8, n_layers=2)
    tok = _ByteTok()
    res = run_same_config_shootout_on_model_v80(
        mdl_s,
        tok,
        model_name="mock_qwen2",
        dev=torch.device("cpu"),
        run_dtype=torch.float32,
        gpu_name="cpu-mock",
        cc_str="0.0",
        context_lengths=(320,),
        depths=(0.5,),
        decoy_counts=(0,),
        trials_per_cell=1,
        extra_page_budget=2,
        beam_width=1,
        page_size=16,
        window_size=32,
        sink_tokens=4,
        max_new_tokens=3,
        seed=42,
        arms=("dense_exact", "adaptive_envelope"),
        synthetic_verification_only=True,
        warmup_len=8,
    )
    assert res["schema_version"] == "chord_v80_adaptive_dyadic_live_shootout_v2"
    assert len(res["records"]) == 2
    with pytest.raises(ValueError):
        run_same_config_shootout_on_model_v80(
            mdl_s,
            tok,
            model_name="mock",
            dev=torch.device("cpu"),
            run_dtype=torch.float32,
            gpu_name="cpu",
            cc_str="0.0",
            arms=(),
        )
    with pytest.raises(ValueError):
        run_same_config_shootout_on_model_v80(
            mdl_s,
            tok,
            model_name="mock",
            dev=torch.device("cpu"),
            run_dtype=torch.float32,
            gpu_name="cpu",
            cc_str="0.0",
            arms=("bogus",),
        )
    with pytest.raises(ValueError):
        run_same_config_shootout_on_model_v80(
            mdl_s,
            tok,
            model_name="mock",
            dev=torch.device("cpu"),
            run_dtype=torch.float32,
            gpu_name="cpu",
            cc_str="0.0",
            context_lengths=(1024,),
            allow_extrapolation=False,
        )

    # Empty layers patching fails closed
    bad_m = SimpleNamespace(model=SimpleNamespace(layers=nn.ModuleList([nn.Linear(4, 4)])))
    with pytest.raises(ValueError):
        patch_hf_model_adaptive_dyadic_v80(bad_m, AdaptiveDyadicConfigV80(), max_seqlen=32)  # type: ignore[arg-type]

    # Pure linear wrapper delegation smoke
    class _DummyLin(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    w_lin = _Qwen35PureLinearAttnWrapperV80(_DummyLin())
    assert torch.allclose(w_lin(torch.ones((1, 4))), torch.full((1, 4), 2.0))
