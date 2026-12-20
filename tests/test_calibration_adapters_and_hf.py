# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit tests for calibration consumer adapters and HF tiled-attention provider."""

from __future__ import annotations

import dataclasses
import sys
import types

import benchmarks.v7_0_transport.real_code_skill_porting_v73 as rc73
import pytest
import torch
import torch.nn as nn

from chord_v80.calibration import (
    CalibrationAxisSpec,
    CalibrationTokenBatchV80,
    UniversalCalibrationConfigV80,
    _build_hf_causal_lm_feature_provider_v80,
    _build_synthetic_records_v80,
    _chord_v80_tiled_causal_attention_fn,
    _resolve_hf_text_backbone_v80,
    _TinyDeterministicTokenizerV80,
    adapt_adaptive_dyadic_attention_v80,
    adapt_qwen25_v80,
    adapt_qwen35_live_v80,
    adapt_qwen35_replica_v80,
    adapt_real_code_port_bijection_v80,
    adapt_retrieval_probes_v80,
    adapt_score_complete_answer_v80,
    adapt_weighted_vocab_plan_v80,
    build_universal_calibration_v80,
    evaluate_code_retention_v80,
)


def _axes5() -> tuple[CalibrationAxisSpec, ...]:
    names = ["code", "math", "json", "multilingual", "prose"]
    return tuple(CalibrationAxisSpec(i, names[i], "f", "m", "short", 2, 64, 0.2, 2, True) for i in range(5))


def _det_feat(sid: int, b: CalibrationTokenBatchV80) -> torch.Tensor:
    ar = b.input_ids.to(dtype=torch.float64).unsqueeze(-1) + 1.0
    return torch.sin(ar * torch.tensor([0.13, 0.21, 0.34, 0.55], dtype=torch.float64)) * 0.25


def _make_bundle():
    tok = _TinyDeterministicTokenizerV80(48)
    recs = _build_synthetic_records_v80(n_cells=5, per_cell=6)
    cfg = UniversalCalibrationConfigV80(
        hub_name="adapt_test",
        hidden_size=4,
        vocab_size=48,
        ops_length=0,
        device="cpu",
        vocab_chunk_size=8,
        context_chunk_size=4,
        candidate_chunk_size=8,
        min_rows_per_cell=2,
        max_selected_feature_rows=64,
        max_context_tokens=32,
        jacobi_sweeps=6,
        hedge_rounds=4,
        self_test_only=True,
    )
    exp_sp = {r.record_id: ("cal" if i % 6 < 4 else ("val" if i % 6 == 4 else "eval")) for i, r in enumerate(recs)}
    return tok, build_universal_calibration_v80(
        recs, tokenizer=tok, cfg=cfg, feature_provider=_det_feat, axes=_axes5(), explicit_splits=exp_sp
    )


def test_adapters_dispatch_and_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    tok, bundle = _make_bundle()

    # Empty populated test_batches rejected in adapt_qwen25_v80
    with pytest.raises(ValueError):
        adapt_qwen25_v80(dataclasses.replace(bundle, test_batches={"code": ()}), object(), object())

    # Mock oneshot_kld_tuner_v73 & adaptive_dyadic_retrieval_v80 & real_code_skill_porting_v73
    import benchmarks.v7_0_transport.oneshot_kld_tuner_v73 as ok73

    monkeypatch.setattr(ok73, "run_qwen25_oneshot_tuner_v73", lambda *a, **k: {"ok": "q25"})
    # Need matching signature for inspect.signature.bind -> wrap real signature
    import inspect as _insp

    def _mock_sig(fn, ret):
        sig = _insp.signature(fn)

        def _wrapper(*a, **k):
            sig.bind(*a, **k)
            return ret

        _wrapper.__signature__ = sig  # type: ignore[attr-defined]
        return _wrapper

    monkeypatch.undo()
    monkeypatch.setattr(
        ok73, "run_qwen25_oneshot_tuner_v73", _mock_sig(ok73.run_qwen25_oneshot_tuner_v73, {"ok": "q25"})
    )
    monkeypatch.setattr(
        ok73, "run_qwen35_oneshot_tuner_v73", _mock_sig(ok73.run_qwen35_oneshot_tuner_v73, {"ok": "q35"})
    )
    monkeypatch.setattr(
        ok73,
        "run_qwen35_live_oneshot_tuner_v73",
        _mock_sig(ok73.run_qwen35_live_oneshot_tuner_v73, (object(), {"ok": "q35_live"})),
    )
    assert adapt_qwen25_v80(bundle, object(), object()) == {"ok": "q25"}
    assert adapt_qwen35_replica_v80(bundle, object(), object()) == {"ok": "q35"}
    _, live_rep = adapt_qwen35_live_v80(bundle, object())
    assert live_rep == {"ok": "q35_live"}

    # adapt_weighted_vocab_plan_v80 length mismatch
    class _FakeStats:
        n_domains = 99

    with pytest.raises(ValueError):
        adapt_weighted_vocab_plan_v80(
            bundle, teacher_weight=torch.zeros((48, 4)), stats=_FakeStats(), plan=object(), minimax_cfg=object()
        )  # type: ignore[arg-type]

    # adapt_real_code_port_bijection_v80 empty code texts + late cross-tokenizer MBPP collision
    with pytest.raises(ValueError):
        adapt_real_code_port_bijection_v80(
            dataclasses.replace(bundle, calibration_code_texts=()), tok, tok, source_vocab_size=48, target_vocab_size=48
        )
    mbpp_t = {
        "task_id": 1,
        "prompt": "Write Triple X.",
        "code": "def triple_x(x):\n    return x * 3\n",
        "test_list": ["assert triple_x(2) == 6"],
    }
    hdr, _ = rc73._format_mbpp_prompt(mbpp_t)

    class _LowerTok:
        vocab_size = 48

        def encode(self, text: str, add_special_tokens: bool = False):
            return tok.encode(text.lower(), add_special_tokens=add_special_tokens)

    b_leak = dataclasses.replace(bundle, calibration_code_texts=(hdr.lower(),), functional_tasks=(mbpp_t,))
    with pytest.raises(ValueError):
        adapt_real_code_port_bijection_v80(b_leak, tok, _LowerTok(), source_vocab_size=48, target_vocab_size=48)

    # evaluate_code_retention_v80 mocked
    monkeypatch.setattr(rc73, "evaluate_mbpp_functional_v73", lambda *a, **k: [{"passed": True}, {"passed": True}])
    monkeypatch.setattr(rc73, "summarize_problem_flips_v73", lambda *a, **k: {"flips": 0})
    ret = evaluate_code_retention_v80(
        bundle,
        source_model=object(),
        source_tokenizer=tok,
        base_model=object(),
        target_model=object(),
        target_tokenizer=tok,
    )
    assert ret["clopper_pearson_retention"]["retained_tasks"] == 2

    # adapt_retrieval_probes_v80 / attention / complete answer
    class _CallableTok:
        vocab_size = 48

        def __call__(self, text: str, add_special_tokens: bool = False):
            return {"input_ids": tok.encode(text, add_special_tokens=add_special_tokens)}

        def encode(self, text: str, add_special_tokens: bool = False):
            return tok.encode(text, add_special_tokens=add_special_tokens)

        def decode(self, ids, skip_special_tokens: bool = True):
            return tok.decode(ids, skip_special_tokens=skip_special_tokens)

    probes = adapt_retrieval_probes_v80(
        bundle, tokenizer=_CallableTok(), context_lengths=(128,), depths=(0.5,), decoy_counts=(0,), trials_per_cell=1
    )
    assert len(probes) >= 1
    q = torch.randn((1, 2, 16, 4), dtype=torch.float64)
    k = torch.randn((1, 2, 16, 4), dtype=torch.float64)
    v = torch.randn((1, 2, 16, 4), dtype=torch.float64)
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    monkeypatch.setattr(ad80, "adaptive_dyadic_attention_v80", lambda q_, k_, v_, cfg_, **kw: (q_, {"ok": True, **kw}))
    b0 = bundle.cal_batches["code"][0]
    out_a, diag_a = adapt_adaptive_dyadic_attention_v80(q, k, v, b0, adaptive_cfg=object())
    assert out_a.shape == q.shape and diag_a["ok"] is True
    em, fm = adapt_score_complete_answer_v80(f"{probes[0].expected_answer}.", probes[0])
    assert isinstance(em, bool) and isinstance(fm, bool)


def test_hf_provider_pure_pytorch_mocks_all_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    # Register mock ALL_ATTENTION_FUNCTIONS so this runs with 0 dependency on transformers!
    attn_reg: dict[str, object] = {}
    mod_tfm = types.ModuleType("transformers")
    mod_mu = types.ModuleType("transformers.modeling_utils")
    mod_mu.ALL_ATTENTION_FUNCTIONS = attn_reg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", mod_tfm)
    monkeypatch.setitem(sys.modules, "transformers.modeling_utils", mod_mu)

    # 1. Direct tiled causal attention: GQA (n_q != n_kv) + MHA (n_q == n_kv) + T=1 + 2D mask + FP64 & FP32
    for dt in (torch.float32, torch.float64):
        for n_q, n_kv, t_len, use_mask in [(2, 1, 8, True), (2, 2, 8, False), (2, 2, 1, False)]:
            q = torch.randn((2, n_q, t_len, 4), dtype=dt)
            k = torch.randn((2, n_kv, t_len, 4), dtype=dt)
            v = torch.randn((2, n_kv, t_len, 4), dtype=dt)
            m = torch.ones((2, t_len), dtype=torch.bool)
            if use_mask:
                m[1, -2:] = False
            out, w = _chord_v80_tiled_causal_attention_fn(None, q, k, v, m if use_mask else None, scaling=0.5)
            assert out.shape == (2, t_len, n_q, 4) and w is None and out.dtype == dt

    # 2. _resolve_hf_text_backbone_v80 error branches + transformer/.h + language_model
    class _BareLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 8)

        def get_base_model(self):
            return self

    with pytest.raises(ValueError):
        _resolve_hf_text_backbone_v80(_BareLM())

    class _NoLayers(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = nn.Module()

    with pytest.raises(ValueError):
        _resolve_hf_text_backbone_v80(_NoLayers())

    # 3. Mock Qwen2-like (embed_tokens + rotary_emb + layers + tuple output),
    #    Mock Qwen3.5-VL-like (model.language_model + layer_types dict mask + kwargs-only pre-hook),
    #    and Mock Generic GPT-like (transformer.h + plain backbone(**kwargs))!
    class _MockCfg:
        def __init__(self, layer_types=None) -> None:
            self._attn_implementation = "eager"
            if layer_types is not None:
                self.layer_types = layer_types

    class _MockLayer(nn.Module):
        def __init__(self, d: int = 4, return_tuple: bool = True) -> None:
            super().__init__()
            self.config = _MockCfg()
            self.self_attn = nn.Module()
            self.self_attn.config = _MockCfg()
            self.post_attention_layernorm = nn.Identity()
            self.mlp = nn.Linear(d, d, bias=False)
            self.return_tuple = return_tuple

        def forward(self, hidden_states, **kwargs):
            h = self.post_attention_layernorm(hidden_states)
            out = h + self.mlp(h)
            return (out,) if self.return_tuple else out

    class _MockQwen2Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _MockCfg()
            self.embed_tokens = nn.Embedding(48, 4)
            self.rotary_emb = lambda h, p: (torch.ones_like(h), torch.zeros_like(h))
            self.layers = nn.ModuleList([_MockLayer(4, True), _MockLayer(4, False)])

    class _MockQwen2LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MockQwen2Backbone()
            self.lm_head = nn.Linear(4, 48)

    class _MockHybridBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _MockCfg(layer_types=["full_attention", "linear_attention"])
            self.embed = nn.Embedding(48, 4)
            self.layers = nn.ModuleList([_MockLayer(4, False)])

        def forward(self, input_ids, attention_mask=None, **kwargs):
            h = self.embed(input_ids)
            return self.layers[0](hidden_states=h, attention_mask=attention_mask)

    class _MockVLModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = _MockHybridBackbone()

    class _MockGenericBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(48, 4)
            self.h = nn.ModuleList([_MockLayer(4, False)])

        def forward(self, input_ids, attention_mask=None, **kwargs):
            return self.h[0](self.embed(input_ids))

    class _MockGenericLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = _MockGenericBackbone()

    dev = torch.device("cpu")
    in_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]], dtype=torch.int64)
    att = torch.tensor([[True, True, True, True], [True, True, False, False]], dtype=torch.bool)
    batch_pad = CalibrationTokenBatchV80(
        input_ids=in_ids,
        doc_ids=torch.where(att, torch.ones_like(in_ids), torch.zeros_like(in_ids)),
        attention_mask=att,
        score_mask=att[:, 1:],
        cell_ids=torch.zeros_like(in_ids),
        behavior_ids=torch.zeros_like(in_ids),
        record_ids=("a", "b"),
        has_padding=True,
    )
    batch_unpad = dataclasses.replace(batch_pad, has_padding=False)

    # Validation errors on stage_ids & missing post_attention_layernorm/mlp
    q2 = _MockQwen2LM()
    with pytest.raises(ValueError):
        _build_hf_causal_lm_feature_provider_v80(q2, [], device=dev)
    with pytest.raises(ValueError):
        _build_hf_causal_lm_feature_provider_v80(q2, [99], device=dev)

    class _BadLayer(nn.Module):
        def forward(self, x, **k):
            return "not_a_tensor"

    q_bad = _MockQwen2LM()
    q_bad.model.layers[0] = _BadLayer()
    with pytest.raises(ValueError):
        _build_hf_causal_lm_feature_provider_v80(q_bad, [1], device=dev)
    prov_bad_out = _build_hf_causal_lm_feature_provider_v80(q_bad, [2], device=dev)
    with pytest.raises(ValueError):
        prov_bad_out(2, batch_pad)

    # Exercise all 5 stages on Qwen2-like, all 3 on VL-like (kwargs pre_l0!), and generic GPT-like (padded & unpadded)
    p_q2 = _build_hf_causal_lm_feature_provider_v80(q2, [0, 1, 2, 3, 4], device=dev)
    for sid in range(5):
        assert p_q2(sid, batch_pad).shape == (2, 4, 4)
        assert p_q2(sid, batch_unpad).shape == (2, 4, 4)
    with pytest.raises(ValueError):
        _build_hf_causal_lm_feature_provider_v80(q2, [0], device=dev)(1, batch_pad)

    p_vl = _build_hf_causal_lm_feature_provider_v80(_MockVLModel(), [0, 1, 2], device=dev)
    for sid in range(3):
        assert p_vl(sid, batch_pad).shape == (2, 4, 4)

    p_gen = _build_hf_causal_lm_feature_provider_v80(_MockGenericLM(), [0, 1, 2], device=dev)
    assert p_gen(0, batch_pad).shape == (2, 4, 4)
    assert p_gen(2, batch_unpad).shape == (2, 4, 4)

    # Hook fails to capture (backbone doesn't call layer) -> RuntimeError
    class _SilentBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MockLayer(4, False)])

        def forward(self, input_ids, **kwargs):
            return torch.zeros((2, 4, 4))

    class _SilentLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _SilentBackbone()

    p_sil = _build_hf_causal_lm_feature_provider_v80(_SilentLM(), [2], device=dev)
    with pytest.raises(RuntimeError):
        p_sil(2, batch_pad)
