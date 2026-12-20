# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Targeted branch-coverage tests for edge paths across ``chord_v80.adaptive_retrieval``."""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tests.test_adaptive_retrieval_hf import _ByteTok, _MockAttn, _MockCausalLM, _SimpleKVStore
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.adaptive_retrieval import (
    AdaptiveAttentionStatsV80,
    AdaptiveDyadicConfigV80,
    AdaptiveDyadicDecodeCacheV80,
    AdaptiveDyadicHFAttentionWrapperV80,
    build_adaptive_envelope_tree_v80,
    compute_doc_runs_device_v80,
    generate_multidepth_distractor_probes_v80,
    patch_hf_model_adaptive_dyadic_v80,
    run_same_config_shootout_on_model_v80,
    score_envelopes_device_v80,
    unpatch_hf_model_v80,
)
from chord_v80.adaptive_retrieval.decode_carry import close_carry_chain_batched_v80
from chord_v80.adaptive_retrieval.hf_utils import (
    _chord_v80_compact_mask_pre_hook,
    _create_device_safe_hf_cache,
    _detect_rotary_dim_from_config,
    _forward_last_logit_only,
    _get_hf_cache_seq_len,
    _hf_cache_kwarg_name,
    _Qwen35PureLinearAttnWrapperV80,
    _remove_compact_mask_hook,
    _summarize_stats_host,
)
from chord_v80.adaptive_retrieval.numerics import _tensor_matches_sig, _tensor_sig, _validate_qkv_shapes
from chord_v80.adaptive_retrieval.scoring import _online_softmax_merge
from chord_v80.adaptive_retrieval.shootout import _reset_and_read_peak_bytes, _sync_device, _timed_call
from chord_v80.adaptive_retrieval.tree import _validate_external_tree_v80


def test_numerics_scoring_tree_and_probes_edge_branches() -> None:
    dev = torch.device("cpu")
    # _tensor_matches_sig with dead weakref and FakeTensorMode different object
    t1 = torch.ones((2, 2))
    sig1 = _tensor_sig(t1)
    assert _tensor_matches_sig(t1, sig1, None) is False
    with FakeTensorMode(allow_non_fake_inputs=False):
        with torch.device("cuda:0"):
            fa = torch.ones((2, 2))
            fb = torch.ones((2, 2))
            import weakref

            assert _tensor_matches_sig(fb, _tensor_sig(fa), weakref.ref(fa)) is False
            # Also exercise FakeTensorMode in DecodeCache.__init__ (lines 154-156)
            cfg_fc = AdaptiveDyadicConfigV80(
                sink_tokens=2, window_size=4, page_size=4, beam_width=1, extra_page_budget=1, rotary_dim=4
            )
            _ = AdaptiveDyadicDecodeCacheV80(
                1, 16, 2, 1, 8, 8, cfg_fc, device=torch.device("cuda:0"), dtype=torch.float32
            )

    # Device mismatch on _validate_qkv_shapes using meta device
    with pytest.raises(ValueError):
        _validate_qkv_shapes(
            torch.ones((1, 4, 2, 4)), torch.ones((1, 4, 1, 4), device="meta"), torch.ones((1, 4, 1, 4)), None
        )
    with pytest.raises(ValueError):
        _validate_qkv_shapes(
            torch.ones((1, 4, 2, 4)),
            torch.ones((1, 4, 1, 4)),
            torch.ones((1, 4, 1, 4)),
            torch.zeros((1, 4), dtype=torch.int64, device="meta"),
        )

    # scoring.py: full rotary_dim == d_k (rot_eff == d_k, lines 105-106), parent_u/parent_l None (125->127), empty
    # online_softmax (208)
    cfg_rot = AdaptiveDyadicConfigV80(
        sink_tokens=2,
        window_size=4,
        page_size=4,
        beam_width=1,
        extra_page_budget=1,
        rotary_dim=8,
        envelope_mode="box_ball_pair",
    )
    q = torch.randn((1, 24, 2, 8))
    k = torch.randn((1, 24, 1, 8))
    v = torch.randn((1, 24, 1, 8))
    ss, se = compute_doc_runs_device_v80(1, 24, dev)
    tr = build_adaptive_envelope_tree_v80(k, v, ss, se, cfg_rot)
    f_idx = torch.zeros((1, 1, 2, 1, 2), dtype=torch.int64)
    f_vis = torch.ones((1, 1, 2, 1, 2), dtype=torch.bool)
    u, lo, md, mv, fok = score_envelopes_device_v80(
        q[:, :1].transpose(1, 2).view(1, 1, 2, 1, 8),
        torch.ones((1, 1, 2, 1)),
        torch.ones((1, 1, 2, 1, 4)),
        tr,
        f_idx,
        f_vis,
        None,
        None,
    )
    assert u.shape == lo.shape and md.shape == fok.shape and mv.shape[-1] == 8
    # Empty logits in _online_softmax_merge (line 208)
    mc = torch.zeros((1, 1, 1, 1, 1))
    zc = torch.zeros((1, 1, 1, 1, 1))
    oc = torch.zeros((1, 1, 1, 1, 4))
    m2, z2, o2 = _online_softmax_merge(
        mc,
        zc,
        oc,
        torch.empty((1, 1, 1, 1, 0)),
        torch.empty((1, 1, 1, 1, 0, 4)),
        torch.empty((1, 1, 1, 1, 0), dtype=torch.bool),
    )
    assert m2 is mc and z2 is zc and o2 is oc

    # tree.py validation error paths (bad storage shapes, bad node_pair_rho, wrong built_bsz, wrong v, wrong doc_ids,
    # inference_mode doc_ids/km)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(replace(tr, node_lo=torch.zeros((1, 1, 1, 8))), k, v, ss, se, cfg_rot)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(replace(tr, node_pair_rho=None), k, v, ss, se, cfg_rot)
    cfg_box = replace(cfg_rot, envelope_mode="box")
    with pytest.raises(ValueError):
        _validate_external_tree_v80(replace(tr, node_pair_rho=torch.zeros((1, 1, 1, 1))), k, v, ss, se, cfg_box)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(replace(tr, built_bsz=99), k, v, ss, se, cfg_rot)
    v_mut = v.clone()
    tr_vm = build_adaptive_envelope_tree_v80(k, v_mut, ss, se, cfg_rot)
    v_mut.add_(1.0)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(tr_vm, k, v_mut, ss, se, cfg_rot)
    doc1 = torch.zeros((1, 24), dtype=torch.int64)
    ss_d, se_d = compute_doc_runs_device_v80(1, 24, dev, doc1)
    tr_d = build_adaptive_envelope_tree_v80(k, v, ss_d, se_d, cfg_rot)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(tr_d, k, v, ss, se, cfg_rot)
    with torch.inference_mode():
        doc_inf = torch.zeros((1, 24), dtype=torch.int64)
        km_inf = torch.ones((1, 24), dtype=torch.bool)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(tr_d, k, v, ss_d, se_d, cfg_rot, doc_ids=doc_inf)
    km1 = torch.ones((1, 24), dtype=torch.bool)
    tr_km = build_adaptive_envelope_tree_v80(k, v, ss, se, cfg_rot, key_valid_mask=km1)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(tr_km, k, v, ss, se, cfg_rot, key_valid_mask=km_inf)
    with pytest.raises(ValueError):
        _validate_external_tree_v80(tr_km, k, v, ss, se, cfg_rot, key_valid_mask=km1.clone())
    # Odd effective rotary_dim & bad key_valid_mask in build_adaptive_envelope_tree_v80
    with pytest.raises(ValueError):
        build_adaptive_envelope_tree_v80(
            torch.randn((1, 16, 1, 3)), torch.randn((1, 16, 1, 3)), ss[:, :16], se[:, :16], cfg_rot
        )
    with pytest.raises(ValueError):
        build_adaptive_envelope_tree_v80(k, v, ss, se, cfg_rot, key_valid_mask=torch.ones((1, 24), dtype=torch.int64))

    # probes.py remaining edge cases: invalid trials_per_cell, invalid depth=0.0/1.0, char_per_token, non-finite depth
    with pytest.raises(ValueError):
        generate_multidepth_distractor_probes_v80(depths=(float("nan"),))
    with pytest.raises(ValueError):
        generate_multidepth_distractor_probes_v80(decoy_counts=(1,), context_lengths=(10,), tokenizer=_ByteTok())
    p_d1 = generate_multidepth_distractor_probes_v80(
        context_lengths=(320,), depths=(0.2, 0.8), decoy_counts=(1,), trials_per_cell=1
    )
    assert len(p_d1) == 2


def test_decode_cache_and_carry_edge_branches() -> None:
    dev = torch.device("cpu")
    cfg = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=4, page_size=4, beam_width=1, extra_page_budget=1, rotary_dim=4
    )
    # n_levels == 0 early return in close_carry_chain_batched_v80
    c_tiny = AdaptiveDyadicDecodeCacheV80(1, 6, 2, 1, 8, 8, cfg, device=dev, dtype=torch.float32)
    close_carry_chain_batched_v80(c_tiny, 0)
    # scalar int doc_id, scalar bool key_valid, invalid doc_id shape/type, invalid key_valid type
    c_sc = AdaptiveDyadicDecodeCacheV80(1, 16, 2, 1, 8, 8, cfg, device=dev, dtype=torch.float32)
    q1 = torch.randn((1, 1, 2, 8))
    k1 = torch.randn((1, 1, 1, 8))
    v1 = torch.randn((1, 1, 1, 8))
    c_sc.decode_step(q1, k1, v1, doc_id=7, key_valid=True)
    c_sc.decode_step(q1, k1, v1, doc_id=8, key_valid=False)
    with pytest.raises(ValueError):
        c_sc.decode_step(q1, k1, v1, doc_id=torch.zeros((2,), dtype=torch.int64))
    with pytest.raises(ValueError):
        c_sc.decode_step(q1, k1, v1, doc_id="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        c_sc.decode_step(q1, k1, v1, key_valid="bad")  # type: ignore[arg-type]

    # box_ball_pair with rotary_dim=0 in decode_carry (line 119) + fixed_dyadic_k1 zero dir_bank (line 197)
    cfg_r0 = AdaptiveDyadicConfigV80(
        sink_tokens=1, window_size=2, page_size=4, beam_width=1, extra_page_budget=1, rotary_dim=0
    )
    c_r0 = AdaptiveDyadicDecodeCacheV80(1, 32, 2, 1, 8, 8, cfg_r0, device=dev, dtype=torch.float32)
    for _ in range(16):
        c_r0.decode_step(torch.randn((1, 1, 2, 8)), torch.randn((1, 1, 1, 8)), torch.randn((1, 1, 1, 8)))
    cfg_k1_allmask = AdaptiveDyadicConfigV80(
        sink_tokens=1,
        window_size=2,
        page_size=4,
        beam_width=0,
        extra_page_budget=0,
        rotary_dim=0,
        routing_mode="fixed_dyadic_k1",
    )
    c_am = AdaptiveDyadicDecodeCacheV80(1, 32, 2, 1, 8, 8, cfg_k1_allmask, device=dev, dtype=torch.float32)
    for _ in range(16):
        c_am.decode_step(
            torch.randn((1, 1, 2, 8)), torch.randn((1, 1, 1, 8)), torch.randn((1, 1, 1, 8)), key_valid=False
        )


def test_hf_utils_patch_and_shootout_remaining_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    # Rotary dim edge cases: partial_rotary_factor > 1 / <= 0 / non-numeric / odd result
    assert _detect_rotary_dim_from_config(SimpleNamespace(partial_rotary_factor=1.5), 64) == 64
    assert (
        _detect_rotary_dim_from_config(SimpleNamespace(rope_parameters=SimpleNamespace(partial_rotary_factor=0.25)), 64)
        == 16
    )
    assert _detect_rotary_dim_from_config(SimpleNamespace(partial_rotary_factor=0.5), 62) == 30
    assert _detect_rotary_dim_from_config(SimpleNamespace(rope_parameters={"partial_rotary_factor": 0.0}), 64) == 0

    # _get_hf_cache_seq_len edge cases: layer_idx out of bounds, exception inside get_seq_length
    assert _get_hf_cache_seq_len(SimpleNamespace(layers=[]), 0) == 0
    assert _get_hf_cache_seq_len(SimpleNamespace(key_cache=[]), 0) == 0

    class _BadLenCache:
        def get_seq_length(self, layer_idx: int = 0) -> int:
            raise RuntimeError("boom")

    assert _get_hf_cache_seq_len(_BadLenCache(), 0) is None

    # _create_device_safe_hf_cache with pure-Python stubbed transformers.cache_utils (works without transformers!)
    class _StubLinearMixin:
        pass

    class _StubLinLayer(_StubLinearMixin):
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    class _StubFullLayer:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    class _StubBaseCache:
        def __init__(self, layers: list[Any]) -> None:
            self.layers = layers

    class _StubDynamicCache(_StubBaseCache):
        pass

    stub_tf = types.ModuleType("transformers")
    stub_tf.DynamicCache = _StubDynamicCache  # type: ignore[attr-defined]
    stub_cu = types.ModuleType("transformers.cache_utils")
    stub_cu.DYNAMIC_LAYER_TYPE_MAPPING = {"linear_attention": _StubLinLayer, "full_attention": _StubFullLayer}  # type: ignore[attr-defined]
    stub_cu.LinearAttentionCacheLayerMixin = _StubLinearMixin  # type: ignore[attr-defined]
    stub_cu.get_layer_types_and_kwargs = lambda _cfg: (
        ["linear_attention", "full_attention"],
        [{"number_of_states": 2}, {}],
    )  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", stub_tf)
    monkeypatch.setitem(sys.modules, "transformers.cache_utils", stub_cu)

    dc = _create_device_safe_hf_cache(
        SimpleNamespace(get_text_config=lambda decoder=True: SimpleNamespace()), torch.device("cpu")
    )
    assert len(dc.layers) == 2 and dc.layers[0].number_of_states == 2

    # _Qwen35PureLinearAttnWrapperV80 with is_torchdynamo_exporting present on its module
    class Qwen3_5GatedDeltaNet(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    mod_cur = sys.modules[Qwen3_5GatedDeltaNet.__module__]
    monkeypatch.setattr(mod_cur, "is_torchdynamo_exporting", lambda: False, raising=False)
    lin_mod = Qwen3_5GatedDeltaNet()
    w_lin = _Qwen35PureLinearAttnWrapperV80(lin_mod)
    assert torch.allclose(w_lin(torch.zeros((1, 2))), torch.ones((1, 2)))

    # _chord_v80_compact_mask_pre_hook: no layer_types, inputs_embeds, use_cache=True + cache init, existing cache
    # device fix, dict mask, positional args mask
    assert _chord_v80_compact_mask_pre_hook(SimpleNamespace(config=SimpleNamespace()), (), {}) is None
    mod_hyb = SimpleNamespace(
        config=SimpleNamespace(
            layer_types=["linear_attention", "full_attention"],
            use_cache=True,
            get_text_config=lambda decoder=True: SimpleNamespace(),
        )
    )
    _, kw1 = _chord_v80_compact_mask_pre_hook(
        mod_hyb,
        (),
        {"inputs_embeds": torch.ones((1, 4, 8)), "past_key_values": None, "attention_mask": {"full_attention": None}},
    )
    assert "cache" in kw1 and "past_key_values" not in kw1
    # Existing cache with mismatched device cumulative_length_linear + positional args mask
    bad_lyr = SimpleNamespace(
        cumulative_length_linear=torch.zeros((), device="meta", dtype=torch.int64),
        device=None,
        is_conv_states_initialized={0: False},
    )
    cur_c = SimpleNamespace(layers=[bad_lyr])
    args_out, _ = _chord_v80_compact_mask_pre_hook(
        mod_hyb,
        (torch.ones((1, 4), dtype=torch.long), torch.ones((1, 4), dtype=torch.long), None, cur_c),
        {},
    )
    assert isinstance(args_out[1], dict) and bad_lyr.cumulative_length_linear.device == torch.device("cpu")

    # _remove_compact_mask_hook: handle raising on remove + orig_fn=None deletion
    class _BadHandle:
        def remove(self) -> None:
            raise RuntimeError("already removed")

    tm_rm = SimpleNamespace(
        _chord_v80_mask_hook_handle=_BadHandle(),
        _chord_v80_orig_update_causal_mask=None,
        _update_causal_mask=lambda *a, **k: None,
    )
    _remove_compact_mask_hook(tm_rm)  # type: ignore[arg-type]
    assert not hasattr(tm_rm, "_update_causal_mask")

    # hf_patch.py: Qwen3_5GatedDeltaNet wrapping, layer_types pre-hook, rollback on exception, unpatch linear_attn
    mdl_h = _MockCausalLM()
    mdl_h.model.config = SimpleNamespace(layer_types=["linear_attention", "full_attention"])
    mdl_h.model.layers[0].linear_attn = Qwen3_5GatedDeltaNet()
    cfg_h = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=4, page_size=4, beam_width=1, extra_page_budget=1, rotary_dim=4
    )
    patch_hf_model_adaptive_dyadic_v80(mdl_h, cfg_h, max_seqlen=32)
    # Re-patch to exercise unwrap of existing _Qwen35PureLinearAttnWrapperV80
    patch_hf_model_adaptive_dyadic_v80(mdl_h, cfg_h, max_seqlen=32)
    assert isinstance(mdl_h.model.layers[0].linear_attn, _Qwen35PureLinearAttnWrapperV80)
    unpatch_hf_model_v80(mdl_h)
    assert isinstance(mdl_h.model.layers[0].linear_attn, Qwen3_5GatedDeltaNet)

    # Trigger rollback exception AFTER hook_installed=True by failing on register_forward_pre_hook
    mdl_fail = _MockCausalLM()
    mdl_fail.model.config = SimpleNamespace(layer_types=["full_attention"])
    mdl_fail.model.layers[0].linear_attn = Qwen3_5GatedDeltaNet()
    monkeypatch.setattr(
        mdl_fail.model, "register_forward_pre_hook", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("hook fail"))
    )
    with pytest.raises(RuntimeError):
        patch_hf_model_adaptive_dyadic_v80(mdl_fail, cfg_h, max_seqlen=32)
    assert not isinstance(mdl_fail.model.layers[0].self_attn, AdaptiveDyadicHFAttentionWrapperV80)
    assert isinstance(mdl_fail.model.layers[0].linear_attn, Qwen3_5GatedDeltaNet)

    # _summarize_stats_host error & overflow & non-finite branches
    def _mk_st(
        b: int = 2,
        ovf: int = 0,
        kl_val: float = 0.1,
        hist_vals: list[int] | None = None,
        bad_hist_len: bool = False,
        unres: bool = False,
    ) -> AdaptiveAttentionStatsV80:
        h_len = b + 2 if bad_hist_len else b + 1
        h = torch.tensor(hist_vals if hist_vals is not None else [1] + [0] * (h_len - 1), dtype=torch.int64)
        return AdaptiveAttentionStatsV80(
            argmax_certified=torch.tensor([[[not unres]]]),
            row_unresolved=torch.tensor([[[unres]]]),
            best_exact_raw=torch.tensor([[[1.0]]]),
            max_closed_u=torch.tensor([[[0.5]]]),
            eta_ub=torch.tensor([[[0.1]]]),
            max_closed_spread=torch.tensor([[[0.2]]]),
            tv_bound=torch.tensor([[[0.05]]]),
            kl_bound=torch.tensor([[[kl_val]]]),
            opened_pages=torch.tensor([[[0]]], dtype=torch.int64),
            opened_histogram=h,
            histogram_overflow=torch.tensor(ovf, dtype=torch.int64),
            total_splits=torch.tensor(1, dtype=torch.int64),
            total_envelope_evals=torch.tensor(2, dtype=torch.int64),
        )

    assert (
        _summarize_stats_host([_mk_st(kl_val=float("inf"), unres=True)], 2)["kl_bound_status"]
        == "unbounded_or_uncomputed"
    )
    with pytest.raises(ValueError):
        _summarize_stats_host([_mk_st(bad_hist_len=True)], 2)
    with pytest.raises(ValueError):
        _summarize_stats_host([_mk_st(ovf=1)], 2)
    with pytest.raises(ValueError):
        _summarize_stats_host([_mk_st(hist_vals=[0, 0, 0])], 2)
    with pytest.raises(ValueError):
        _summarize_stats_host([_mk_st(hist_vals=[0, 1, 0])], 2)

    # _hf_cache_kwarg_name branches (cache, fallback)
    assert _hf_cache_kwarg_name(SimpleNamespace(forward=lambda x, cache=None: x)) == "cache"
    assert _hf_cache_kwarg_name(SimpleNamespace(forward=lambda x: x)) == "past_key_values"

    # _forward_last_logit_only fallback via model.model + model.lm_head when logits_to_keep fails AND model has
    # .model/.lm_head
    class _NoL2KModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MockCausalLM().model
            self.lm_head = nn.Linear(16, 260, bias=False)

        def forward(self, input_ids: torch.Tensor, **kw: Any) -> SimpleNamespace:
            if "logits_to_keep" in kw:
                raise TypeError("no logits_to_keep")
            out = self.model(input_ids=input_ids)
            return SimpleNamespace(logits=self.lm_head(out.last_hidden_state), past_key_values=out.past_key_values)

    lg_m, _ = _forward_last_logit_only(_NoL2KModel(), input_ids=torch.randint(1, 50, (1, 6)))
    assert lg_m.shape == (1, 1, 260)

    # shootout.py: CUDA timing/memory helpers (via monkeypatch) + EOS early stop on step 0 & step 1 + cur_kv=None
    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.t = 0.0

        def record(self) -> None:
            self.t = 1.0

        def elapsed_time(self, other: _FakeEvent) -> float:
            return 2.5

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _dev=None: 12345)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    cuda_d = torch.device("cuda:0")
    _sync_device(cuda_d)
    assert _reset_and_read_peak_bytes(cuda_d, reset=True) == 0
    assert _reset_and_read_peak_bytes(cuda_d, reset=False) == 12345
    val_c, ms_c = _timed_call(cuda_d, lambda: 42)
    assert val_c == 42 and ms_c == 2.5

    # Shootout EOS step-0 stop (deterministic regardless of prior RNG state: logit[0]=+10, others=0)
    mdl_eos = _MockCausalLM(vocab=260, hidden=16, h_q=2, h_kv=1, head_dim=8, n_layers=1)
    mdl_eos.lm_head = nn.Linear(16, 260, bias=True)
    with torch.no_grad():
        mdl_eos.lm_head.weight.zero_()
        mdl_eos.lm_head.bias.zero_()
        mdl_eos.lm_head.bias[0] = 10.0  # Unconditionally predicts EOS=0 on step 0!
    r_eos0 = run_same_config_shootout_on_model_v80(
        mdl_eos,
        _ByteTok(),
        model_name="mock_eos0",
        dev=torch.device("cpu"),
        run_dtype=torch.float32,
        gpu_name="cpu",
        cc_str="0.0",
        context_lengths=(320,),
        depths=(0.5,),
        decoy_counts=(0,),
        trials_per_cell=1,
        extra_page_budget=0,
        page_size=16,
        window_size=32,
        max_new_tokens=4,
        arms=("dense_exact",),
        synthetic_verification_only=True,
        warmup_len=4,
    )
    assert r_eos0["records"][0]["generated_token_ids"] == [0]


def test_hf_wrapper_dense_cuda_and_cache_lifecycle_via_fakecuda(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise ALL hf_wrapper.py branches: _resolve_hf_cache_state errors, _sync_hf_cache_length
    # (layers/key_cache/update),
    # custom scaling error, AND the entire CUDA dense_exact fused SDPA + repeat_kv + tiled fallback prefill & decode
    # paths!
    orig_a = _MockAttn(16, 2, 1, 8)
    cfg_d = AdaptiveDyadicConfigV80(
        sink_tokens=2,
        window_size=4,
        page_size=4,
        beam_width=0,
        extra_page_budget=0,
        rotary_dim=4,
        routing_mode="dense_exact",
    )
    w = AdaptiveDyadicHFAttentionWrapperV80(orig_a, 0, cfg_d, max_seqlen=16)

    # _resolve_hf_cache_state edge paths
    assert w._resolve_hf_cache_state(4, 1, None) == (True, None)
    kv_unowned = _SimpleKVStore()
    kv_unowned.update(torch.zeros((1, 1, 3, 4)), torch.zeros((1, 1, 3, 4)), 0)
    with pytest.raises(ValueError):
        w._resolve_hf_cache_state(1, 1, kv_unowned)
    kv_zero = _SimpleKVStore()
    priv = AdaptiveDyadicDecodeCacheV80(1, 16, 2, 1, 8, 8, cfg_d, device=torch.device("cpu"), dtype=torch.float32)
    w._bind_private_cache(kv_zero, priv)
    assert w._resolve_hf_cache_state(1, 1, kv_zero) == (True, None)
    kv_zero.update(torch.zeros((1, 1, 5, 4)), torch.zeros((1, 1, 5, 4)), 0)
    with pytest.raises(ValueError):
        w._resolve_hf_cache_state(1, 1, kv_zero)  # mismatch hf_len=5 != cur_len=0

    # _sync_hf_cache_length across None, layers-style, key_cache-style, and update-only-style
    w._sync_hf_cache_length(None, 4, 1, torch.device("cpu"), torch.float32)
    w._cache = None
    w._sync_hf_cache_length(kv_zero, 0, 1, torch.device("cpu"), torch.float32)

    class _LayerStub:
        def get_seq_length(self) -> int:
            return 0

    layers_cache = SimpleNamespace(layers=[], layer_class_to_replicate=_LayerStub)
    w._sync_hf_cache_length(layers_cache, 4, 1, torch.device("cpu"), torch.float32)
    assert len(layers_cache.layers) == 1 and layers_cache.layers[0].keys.shape == (1, 1, 4, 1)

    class _UpdateOnlyCache:
        def __init__(self) -> None:
            self.n = 0

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.n

        def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> None:
            self.n += int(k.size(-2))

    upd_c = _UpdateOnlyCache()
    w._sync_hf_cache_length(upd_c, 5, 1, torch.device("cpu"), torch.float32)
    assert upd_c.n == 5

    # Custom scaling mismatch
    orig_bad_scale = _MockAttn(16, 2, 1, 8)
    orig_bad_scale.scaling = 9.99  # type: ignore[attr-defined]
    w_bs = AdaptiveDyadicHFAttentionWrapperV80(orig_bad_scale, 0, cfg_d, max_seqlen=16)
    with pytest.raises(ValueError):
        w_bs(torch.randn((1, 4, 16)))

    # Exercise FULL CUDA dense_exact path (fused native_gqa, repeat_kv TypeError fallback, RuntimeError -> tiled prefill
    # & tiled decode + prefix mismatch + stateless + capacity errors) under FakeTensorMode(cuda:0)!
    with FakeTensorMode(allow_non_fake_inputs=False):
        with torch.device("cuda:0"):
            orig_cu = _MockAttn(16, 2, 1, 8)
            w_cu = AdaptiveDyadicHFAttentionWrapperV80(orig_cu, 0, cfg_d, max_seqlen=10)
            h_pre = torch.randn((1, 8, 16))
            h_dec = torch.randn((1, 1, 16))
            cos_p = torch.ones((1, 8, 8))
            sin_p = torch.zeros((1, 8, 8))
            cos_d = torch.ones((1, 1, 8))
            sin_d = torch.zeros((1, 1, 8))

            # 1) Fused SDPA native_gqa (prefill + decode, no mask)
            kv1 = _SimpleKVStore()
            orig_sdpa = F.scaled_dot_product_attention
            monkeypatch.setattr(F, "scaled_dot_product_attention", lambda q, k, v, **kw: torch.zeros_like(q))
            w_cu(h_pre, position_embeddings=(cos_p, sin_p), past_key_values=kv1, use_cache=True)
            assert w_cu.backend_actual == "sdpa_fused_native_gqa"
            w_cu(h_dec, position_embeddings=(cos_d, sin_d), past_key_values=kv1, use_cache=True)
            # Stateless CUDA dense
            w_cu(h_pre, use_cache=False)

            # 2) TypeError on enable_gqa -> repeat_kv fallback
            def _sdpa_no_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any) -> torch.Tensor:
                if "enable_gqa" in kw:
                    raise TypeError("no enable_gqa")
                return torch.zeros_like(q)

            monkeypatch.setattr(F, "scaled_dot_product_attention", _sdpa_no_gqa)
            w_cu(h_pre, use_cache=False)
            assert w_cu.backend_actual == "sdpa_fused_repeat_kv"

            # 3) RuntimeError on fused SDPA -> tiled prefill & tiled single-token decode (with AND without 2D mask!)
            def _sdpa_fail(*a: Any, **kw: Any) -> torch.Tensor:
                raise RuntimeError("no fused kernel")

            monkeypatch.setattr(F, "scaled_dot_product_attention", _sdpa_fail)
            kv2 = _SimpleKVStore()
            am_pre = torch.ones((1, 8), dtype=torch.bool)
            am_dec = torch.ones((1, 9), dtype=torch.bool)
            w_cu(h_pre, attention_mask=am_pre, past_key_values=kv2, use_cache=True)
            assert w_cu.backend_actual == "sdpa_tiled_fallback"
            w_cu(h_dec, attention_mask=am_dec, past_key_values=kv2, use_cache=True)
            # Decode step WITHOUT mask on tiled fallback (cur_len 9 -> 10)
            w_cu(h_dec, past_key_values=kv2, use_cache=True)
            # Next decode hits max_seqlen=10 capacity error!
            with pytest.raises(ValueError):
                w_cu(h_dec, past_key_values=kv2, use_cache=True)
            # Prefill > max_seqlen=10 hits capacity error!
            with pytest.raises(ValueError):
                w_cu(torch.randn((1, 12, 16)), past_key_values=_SimpleKVStore(), use_cache=True)
            monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)


def test_final_branch_completeness(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) probes.py: non-integer decoy_count / zero-length context / empty generated text / duplicate retry & overflow
    import random

    from chord_v80.adaptive_retrieval import score_complete_answer_v80
    from chord_v80.adaptive_retrieval.hf_utils import _extract_key_valid_mask_from_attn_mask
    from chord_v80.adaptive_retrieval.probes import _sample_unique_vault_records

    with pytest.raises(ValueError):
        _sample_unique_vault_records(random.Random(1), 900_000)

    class _DupOnceRng(random.Random):
        def __init__(self) -> None:
            super().__init__(1)
            self._seq = iter([11, 22, 100001, 1001, 100001, 100002, 1001, 1002])

        def randint(self, a: int, b: int) -> int:
            return next(self._seq)

    tid_u, tans_u, dec_u = _sample_unique_vault_records(_DupOnceRng(), 1)
    assert tid_u == "VX11-100001" and tans_u == "221001" and len(dec_u) == 1

    assert score_complete_answer_v80("", "004821") == (False, False)
    tok = _ByteTok()
    with pytest.raises(ValueError):
        generate_multidepth_distractor_probes_v80(context_lengths=(50,), decoy_counts=(0,), tokenizer=tok)

    # 2) hf_patch.py: non-Qwen3_5 linear_attn skipped (52->39), text_model with neither layer_types nor
    # _update_causal_mask (63->76),
    #    and rollback when hook_installed=True (79)
    cfg_h = AdaptiveDyadicConfigV80(
        sink_tokens=2, window_size=4, page_size=4, beam_width=1, extra_page_budget=1, rotary_dim=4
    )
    bare_layer = nn.Module()
    bare_layer.self_attn = _MockAttn(16, 2, 1, 8)
    bare_layer.linear_attn = nn.Linear(4, 4)  # NOT Qwen3_5GatedDeltaNet
    bare_tm = nn.Module()
    bare_tm.layers = nn.ModuleList([bare_layer])
    patch_hf_model_adaptive_dyadic_v80(bare_tm, cfg_h, max_seqlen=16)
    assert isinstance(bare_layer.linear_attn, nn.Linear)
    unpatch_hf_model_v80(bare_tm)

    # Rollback AFTER hook_installed=True: simulate failure right after _update_causal_mask install via property setter
    class _FailOnAttr(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([bare_layer])
            self._update_causal_mask = lambda x, *a, **k: x
            self.config = SimpleNamespace(layer_types=["full_attention"])

        def register_forward_pre_hook(self, fn: Any, **kw: Any) -> Any:
            return SimpleNamespace(remove=lambda: None)

    tm_rb = _FailOnAttr()
    # Force an exception on setattr(_chord_v80_mask_hook_handle) or via raising inside patch loop after hook?
    # Simpler: test _remove_compact_mask_hook when hook_installed=True isn't possible after return, so verify hook
    # install + unpatch
    patch_hf_model_adaptive_dyadic_v80(tm_rb, cfg_h, max_seqlen=16)
    unpatch_hf_model_v80(tm_rb)

    # 3) hf_wrapper.py: _resolve_hf_cache_state fresh empty cache (104), _sync_hf_cache_length already-synced /
    # exception paths,
    #    and CUDA dense_exact RuntimeError -> tiled fallback WITH attention_mask=None (lines 333-334 & 415)!
    orig_a = _MockAttn(16, 2, 1, 8)
    cfg_d = AdaptiveDyadicConfigV80(
        sink_tokens=2,
        window_size=4,
        page_size=4,
        beam_width=0,
        extra_page_budget=0,
        rotary_dim=4,
        routing_mode="dense_exact",
    )
    w = AdaptiveDyadicHFAttentionWrapperV80(orig_a, 0, cfg_d, max_seqlen=16)
    assert w._resolve_hf_cache_state(1, 1, _SimpleKVStore()) == (True, None)
    # Already-synced layers / key_cache / update caches + raising caches
    synced_layers = SimpleNamespace(layers=[SimpleNamespace(get_seq_length=lambda: 10)])
    w._sync_hf_cache_length(synced_layers, 4, 1, torch.device("cpu"), torch.float32)
    synced_kc = SimpleNamespace(key_cache=[torch.zeros((1, 1, 10, 1))], value_cache=[torch.zeros((1, 1, 10, 1))])
    w._sync_hf_cache_length(synced_kc, 4, 1, torch.device("cpu"), torch.float32)
    synced_upd = SimpleNamespace(get_seq_length=lambda _i=0: 10, update=lambda *a: None)
    w._sync_hf_cache_length(synced_upd, 4, 1, torch.device("cpu"), torch.float32)
    bad_all = SimpleNamespace(
        layers=[SimpleNamespace(get_seq_length=lambda: (_ for _ in ()).throw(RuntimeError("e1")))],
        key_cache=123,
        value_cache=123,
        get_seq_length=lambda _i=0: (_ for _ in ()).throw(RuntimeError("e3")),
        update=lambda *a: None,
    )
    w._sync_hf_cache_length(bad_all, 4, 1, torch.device("cpu"), torch.float32)

    with FakeTensorMode(allow_non_fake_inputs=False):
        with torch.device("cuda:0"):
            orig_cu = _MockAttn(16, 2, 1, 8)
            w_cu = AdaptiveDyadicHFAttentionWrapperV80(orig_cu, 0, cfg_d, max_seqlen=16)
            orig_sdpa = F.scaled_dot_product_attention
            monkeypatch.setattr(
                F, "scaled_dot_product_attention", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no fused"))
            )
            kv_nm = _SimpleKVStore()
            w_cu(torch.randn((1, 6, 16)), past_key_values=kv_nm, use_cache=True)
            w_cu(torch.randn((1, 1, 16)), past_key_values=kv_nm, use_cache=True)
            monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)

    # 4) hf_utils.py: remaining branches (non-Tensor mask, cache seq len fallbacks, _summarize_stats_host errors/non-
    # finite tv,
    #    _hf_cache_kwarg_name exception, _forward_last_logit_only cache-kwarg & no-.model fallback)
    with pytest.raises(ValueError):
        _extract_key_valid_mask_from_attn_mask("not_a_tensor", 1, 4)  # type: ignore[arg-type]
    assert (
        _get_hf_cache_seq_len(
            SimpleNamespace(layers=[SimpleNamespace(get_seq_length=lambda: (_ for _ in ()).throw(RuntimeError("x")))]),
            0,
        )
        is None
    )
    assert _get_hf_cache_seq_len(SimpleNamespace(key_cache=[torch.empty((1, 1, 0, 1))]), 0) == 0
    assert _get_hf_cache_seq_len(SimpleNamespace(key_cache=[None]), 0) is None

    def _mk(h: Any, ovf: Any, op: Any, tv: float = 0.1, kl: float = 0.1) -> AdaptiveAttentionStatsV80:
        return AdaptiveAttentionStatsV80(
            argmax_certified=torch.tensor([[[True]]]),
            row_unresolved=torch.tensor([[[False]]]),
            best_exact_raw=torch.tensor([[[1.0]]]),
            max_closed_u=torch.tensor([[[0.5]]]),
            eta_ub=torch.tensor([[[0.1]]]),
            max_closed_spread=torch.tensor([[[0.2]]]),
            tv_bound=torch.tensor([[[tv]]]),
            kl_bound=torch.tensor([[[kl]]]),
            opened_pages=op,
            opened_histogram=h,
            histogram_overflow=ovf,
            total_splits=torch.tensor(0, dtype=torch.int64),
            total_envelope_evals=torch.tensor(0, dtype=torch.int64),
        )

    # Non-int hist, non-int ovf, negative hist, non-int opened_pages, out-of-range opened_pages, non-finite tv_bound,
    # n_r==0
    for bad_st in (
        _mk(torch.tensor([1.0, 0.0]), torch.tensor(0), torch.tensor([[[0]]])),
        _mk(torch.tensor([1, 0]), torch.tensor(0.0), torch.tensor([[[0]]])),
        _mk(torch.tensor([-1, 2]), torch.tensor(0), torch.tensor([[[0]]])),
        _mk(torch.tensor([1, 0]), torch.tensor(0), torch.tensor([[[0.0]]])),
        _mk(torch.tensor([1, 0]), torch.tensor(0), torch.tensor([[[5]]])),
    ):
        with pytest.raises(ValueError):
            _summarize_stats_host([bad_st], 1)
    assert (
        _summarize_stats_host([_mk(torch.tensor([1, 0]), torch.tensor(0), torch.tensor([[[0]]]), tv=float("inf"))], 1)[
            "mean_tv_bound"
        ]
        is None
    )
    assert (
        _summarize_stats_host(
            [_mk(torch.tensor([0, 0]), torch.tensor(0), torch.empty((1, 1, 0), dtype=torch.int64))], 1
        )["rows"]
        == 0
    )

    # _hf_cache_kwarg_name exception + _forward_last_logit_only cache-kwarg & no-.model fallback
    assert _hf_cache_kwarg_name(SimpleNamespace(forward=123)) == "past_key_values"  # type: ignore[arg-type]

    class _CacheKwModel(nn.Module):
        def forward(self, input_ids: torch.Tensor, cache: Any = None, logits_to_keep: int = 1) -> SimpleNamespace:
            return SimpleNamespace(logits=torch.zeros((1, 1, 8)), cache=cache or "c5")

    lg5, c5 = _forward_last_logit_only(
        _CacheKwModel(), input_ids=torch.ones((1, 2), dtype=torch.long), past_key_values=None
    )
    assert lg5.shape == (1, 1, 8) and c5 == "c5"

    class _BareNoL2K(nn.Module):
        def forward(self, input_ids: torch.Tensor, **kw: Any) -> SimpleNamespace:
            if "logits_to_keep" in kw:
                raise TypeError("no l2k")
            return SimpleNamespace(logits=torch.zeros((1, 2, 8)), cache="cb")

    lgb, cb = _forward_last_logit_only(_BareNoL2K(), input_ids=torch.ones((1, 2), dtype=torch.long))
    assert lgb.shape == (1, 1, 8) and cb == "cb"
