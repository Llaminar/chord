# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive zero-TF CPU verification suite for Phase 2B #66 v2 Native-1M Observatory Adapter (#2749)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from chord_v80.competency_eval import (
    RETRIEVAL_DIAGNOSTICS_SCHEMA_V80,
    RETRIEVAL_OBSERVATORY_SCHEMA_V80,
    SyntheticByteTokenizerV80,
    run_retrieval_observatory_v80,
)
from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.hub.run_provenance import validate_run_provenance_v80
from chord_v80.phase2b_megakernel import (
    VALID_OBSERVATORY_ARMS_V80,
    HFLongContextSpecV80,
    Phase2BMegakernelConfigV80,
    Phase2BObservatoryAdapterV80,
    Phase2BQwen2RunnerV80,
    collect_phase2b_whitebox_probe_v80,
    format_observatory_l4_commands_v80,
    inspect_hf_long_context_config_v80,
    load_hf_model_for_observatory_v80,
    recommend_prefill_chunk_v80,
)
from chord_v80.phase2b_megakernel import observatory_adapter as _oa
from chord_v80.phase2b_megakernel import observatory_probe as _op
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80


class _LogitsToKeepWrapper(torch.nn.Module):
    """Wraps MiniQwen2ForCausalLMV80 to exercise the HF ``logits_to_keep=1`` fast path."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.config = inner.config

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
    ) -> Any:
        out = self.inner(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
        if logits_to_keep is not None:
            out.logits = out.logits[:, -int(logits_to_keep) :, :]
        return out


def _make_mini_model(*, vocab_size: int = 260, n_layers: int = 2, seed: int = 41) -> torch.nn.Module:
    return build_mini_qwen2_v80(
        MiniQwen2ConfigV80(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rope_theta=1_000_000.0,
        ),
        seed=seed,
    ).eval()


def test_hf_long_context_config_inspection_and_chunk_policy_v80() -> None:
    """Verify model-agnostic dynamic HF config inspection (1M DCA, YaRN, legacy rope_scaling) & chunk policy."""
    cfg_1m = SimpleNamespace(
        model_type="qwen2",
        hidden_size=3584,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        rms_norm_eps=1.0e-6,
        max_position_embeddings=1_010_000,
        rope_theta=10_000_000.0,
        dual_chunk_attention_config={"chunk_size": 262144, "local_size": 8192},
    )
    spec_1m = inspect_hf_long_context_config_v80(cfg_1m)
    assert isinstance(spec_1m, HFLongContextSpecV80)
    assert spec_1m.native_1m_capable is True
    assert spec_1m.has_dual_chunk_attention is True
    assert spec_1m.dual_chunk_size == 262144 and spec_1m.dual_local_size == 8192
    assert spec_1m.rope_theta == 10_000_000.0
    assert spec_1m.rope_scaling_type is None and spec_1m.rope_scaling_factor is None

    cfg_rp = SimpleNamespace(
        model_type="qwen2",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=32768,
        rope_parameters={"rope_type": "yarn", "factor": 4.0, "rope_theta": 1_000_000.0},
    )
    spec_rp = inspect_hf_long_context_config_v80(cfg_rp)
    assert spec_rp.native_1m_capable is False
    assert spec_rp.head_dim == 32
    assert spec_rp.rope_scaling_type == "yarn" and spec_rp.rope_scaling_factor == 4.0
    assert spec_rp.rope_theta == 1_000_000.0

    cfg_legacy = SimpleNamespace(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8192,
        rope_scaling={"type": "dynamic", "factor": 2.0},
    )
    spec_leg = inspect_hf_long_context_config_v80(cfg_legacy)
    assert spec_leg.rope_theta == 10_000.0
    assert spec_leg.rope_scaling_type == "dynamic" and spec_leg.rope_scaling_factor == 2.0
    assert spec_leg.has_dual_chunk_attention is False

    with pytest.raises(ValueError, match="Invalid HF config geometry"):
        inspect_hf_long_context_config_v80(SimpleNamespace(hidden_size=0, num_hidden_layers=2, num_attention_heads=4))

    assert recommend_prefill_chunk_v80(8192) is None
    assert recommend_prefill_chunk_v80(16384) is None
    assert recommend_prefill_chunk_v80(32768) == 2048
    assert recommend_prefill_chunk_v80(65536) == 2048
    assert recommend_prefill_chunk_v80(131072) == 1024
    assert recommend_prefill_chunk_v80(131072, explicit_chunk=512) == 512


def test_load_hf_model_native_1m_and_yarn_injection_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify native 1M models skip YaRN while shorter models inject YaRN cleanly into rope_parameters/rope_scaling."""
    configs: dict[str, Any] = {
        "native-1m": SimpleNamespace(
            model_type="qwen2", hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=1_010_000, rope_theta=10_000_000.0,
            dual_chunk_attention_config={"chunk_size": 262144, "local_size": 8192},
        ),
        "short-rp": SimpleNamespace(
            model_type="qwen2", hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=32768, rope_theta=1_000_000.0,
            rope_parameters={"rope_theta": 1_000_000.0},
        ),
        "short-legacy": SimpleNamespace(
            model_type="qwen2", hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=32768, rope_theta=1_000_000.0,
        ),
    }

    class _FakeTok:
        @staticmethod
        def from_pretrained(model_id: str, **kw: Any) -> SyntheticByteTokenizerV80:
            del model_id, kw
            return SyntheticByteTokenizerV80()

    class _FakeCfg:
        @staticmethod
        def from_pretrained(model_id: str, **kw: Any) -> Any:
            del kw
            return configs[model_id]

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(model_id: str, *, config: Any, **kw: Any) -> torch.nn.Module:
            del model_id, kw
            m = _make_mini_model(vocab_size=260, n_layers=2, seed=7)
            m.config = config  # type: ignore[assignment]
            return m

    fake_tf: Any = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = _FakeTok
    fake_tf.AutoConfig = _FakeCfg
    fake_tf.AutoModelForCausalLM = _FakeModelCls
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    m1, _, s1 = load_hf_model_for_observatory_v80(
        "native-1m", target_context_len=131072, device="cpu", dtype=torch.float32, yarn_factor=4.0
    )
    assert not m1.training
    assert s1.native_1m_capable is True and s1.rope_scaling_type is None

    _, _, s2 = load_hf_model_for_observatory_v80(
        "short-rp", target_context_len=131072, device="cpu", dtype=torch.float32, yarn_factor=4.0
    )
    assert s2.rope_scaling_type == "yarn" and s2.rope_scaling_factor == 4.0

    _, _, s3 = load_hf_model_for_observatory_v80(
        "short-legacy", target_context_len=131072, device="cpu", dtype=torch.float32, yarn_factor=4.0
    )
    assert s3.rope_scaling_type == "yarn" and s3.rope_scaling_factor == 4.0


def test_internal_helpers_and_mocked_cuda_timer_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover EOS normalization, left-padding strip, probe layer selection, and _ArmTimerV80 CUDA branch."""
    assert _oa._normalize_eos_ids_v80(None) == set()
    assert _oa._normalize_eos_ids_v80(5) == {5}
    assert _oa._normalize_eos_ids_v80([5, 9, 5]) == {5, 9}

    ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.int64)
    assert torch.equal(_oa._strip_left_padding_b1_v80(ids, None), ids)
    assert torch.equal(_oa._strip_left_padding_b1_v80(ids, torch.ones_like(ids)), ids)
    assert torch.equal(
        _oa._strip_left_padding_b1_v80(ids, torch.tensor([[0, 0, 1, 1]], dtype=torch.int64)),
        torch.tensor([[12, 13]], dtype=torch.int64),
    )
    assert torch.equal(
        _oa._strip_left_padding_b1_v80(ids, torch.zeros_like(ids)),
        torch.tensor([[13]], dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="batch=1"):
        _oa._strip_left_padding_b1_v80(torch.zeros((2, 4), dtype=torch.int64), None)

    assert _op._select_probe_layers_v80(4, None) == [0, 1, 2, 3]
    assert _op._select_probe_layers_v80(28, None) == [0, 7, 14, 21, 27]
    assert _op._select_probe_layers_v80(6, [4, 1, 99, -1, 1]) == [1, 4]

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing
            self.recorded = False

        def record(self) -> None:
            self.recorded = True

        def elapsed_time(self, other: _FakeEvent) -> float:
            del other
            return 2.5

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda dev=None: None)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev=None: 2 * (1024**3))

    timer = _oa._ArmTimerV80(SimpleNamespace(type="cuda"))  # type: ignore[arg-type]
    assert timer.use_ev is True
    timer.mark_prefill_done()
    res = timer.finish([torch.tensor([[1]]), torch.tensor([[2]])], state_bytes=1024**3, launches_per_layer=2,
                       total_graph_nodes=56)
    assert res["prefill_ms"] == 2.5 and res["decode_ms"] == 2.5
    assert abs(res["peak_vram_gib"] - 2.0) < 1e-6 and abs(res["state_vram_gib"] - 1.0) < 1e-6
    assert res["launches_per_layer"] == 2 and res["total_graph_nodes"] == 56


def test_adapter_three_arms_release_guard_and_eos_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 3 arms, release_source_qkv ordering/guard, head_b_open forms, single-token & EOS stops."""
    tok = SyntheticByteTokenizerV80()
    m1 = _make_mini_model(vocab_size=260, n_layers=2, seed=11)
    ad1 = Phase2BObservatoryAdapterV80(
        m1, tok, max_seq_len=256, kv_quant="bf16", b_open=4, beam_width=2, max_splits=16, t_cross=64,
        min_cross_level=0, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
        head_b_open=[2, 2, 2, 2], release_source_qkv=True,
    )
    runners = ad1.make_arm_runners(["phase2b_sparse", "exact_bf16", "exact_int8_kv"])
    assert list(runners.keys()) == ["exact_bf16", "phase2b_sparse", "exact_int8_kv"]
    with pytest.raises(ValueError, match="Unknown observatory arm"):
        ad1.make_arm_runners(["bogus_arm"])

    prompt = torch.randint(4, 200, (1, 20), dtype=torch.int64, generator=torch.Generator().manual_seed(9))
    out_bf16 = runners["exact_bf16"](prompt, None, max_new_tokens=3)
    out_sp = runners["phase2b_sparse"](prompt, None, max_new_tokens=3)
    out_ex = runners["exact_int8_kv"](prompt, None, max_new_tokens=3)
    # With kv_quant="bf16" and force_sparse=False (T=20 < t_cross=64), all 3 arms agree bit-for-bit on greedy tokens!
    assert torch.equal(out_bf16["generated_ids"], out_ex["generated_ids"])
    assert torch.equal(out_bf16["generated_ids"], out_sp["generated_ids"])
    assert out_ex["gen_lengths"].tolist() == [3]

    # Single-token prompt on exact_int8_kv + immediate EOS stop on both arms
    first_tok = int(out_ex["generated_ids"][0, 0].item())
    out_eos_sp = runners["phase2b_sparse"](prompt, None, max_new_tokens=5, eos_token_id=first_tok)
    assert out_eos_sp["gen_lengths"].tolist() == [1]
    out_eos_ex = runners["exact_int8_kv"](prompt[:, :1], None, max_new_tokens=5, eos_token_id=[first_tok])
    assert out_eos_ex["gen_lengths"].tolist()[0] >= 1
    out_eos_ex2 = runners["exact_int8_kv"](prompt, None, max_new_tokens=5, eos_token_id=first_tok)
    assert out_eos_ex2["gen_lengths"].tolist() == [1]

    # Once phase2b_sparse ran with release_source_qkv=True, exact_bf16 must fail closed!
    with pytest.raises(RuntimeError, match="must run BEFORE phase2b_sparse"):
        ad1.generate_exact_bf16(prompt, None, max_new_tokens=2)

    # Bug #1 & Exact Prefill Isolation: even with force_sparse=True & envelope_mode="m67_m68",
    # generate_exact_int8_kv MUST run exact causal prefill (matching exact_bf16 under kv_quant="bf16") and restore cfg,
    # and both prefill_force_sparse=False (default) and prefill_force_sparse=True paths must run cleanly!
    m_iso = _make_mini_model(vocab_size=260, n_layers=2, seed=13)
    ad_iso = Phase2BObservatoryAdapterV80(
        m_iso, tok, max_seq_len=256, kv_quant="bf16", b_open=2, beam_width=2, max_splits=8, t_cross=32,
        min_cross_level=0, force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
        release_source_qkv=False, envelope_mode="m67_m68", prefill_force_sparse=False,
    )
    long_p = torch.randint(4, 200, (1, 96), dtype=torch.int64, generator=torch.Generator().manual_seed(19))
    out_iso_bf16 = ad_iso.generate_exact_bf16(long_p, None, max_new_tokens=3)
    out_iso_ex = ad_iso.generate_exact_int8_kv(long_p, None, max_new_tokens=3)
    out_iso_anc = ad_iso.generate_anchor_centered_int8_kv(long_p, None, max_new_tokens=3)
    out_iso_anc2 = ad_iso.generate_anchor_centered_int8_kv(long_p, None, max_new_tokens=3)
    assert torch.equal(out_iso_bf16["generated_ids"], out_iso_ex["generated_ids"])
    assert torch.equal(out_iso_bf16["generated_ids"], out_iso_anc["generated_ids"])
    assert torch.equal(out_iso_anc["generated_ids"], out_iso_anc2["generated_ids"])
    assert float(ad_iso.ensure_phase2b_runner().states[0].k_kv_anchor.abs().max().item()) == 0.0
    assert float(ad_iso.ensure_phase2b_runner().states[0].v_kv_anchor.abs().max().item()) == 0.0
    assert out_iso_ex["prefill_backend"] == "sdpa_exact_kv"
    assert out_iso_ex["decode_launches_per_layer"] == 2
    assert out_iso_bf16["prefill_backend"] == "hf_sdpa"
    assert ad_iso.ensure_phase2b_runner().config.force_sparse is True
    out_iso_sp_ex_pf = ad_iso.generate_phase2b_m67_m68(long_p, None, max_new_tokens=2)
    assert out_iso_sp_ex_pf["gen_lengths"].tolist() == [2]
    assert ad_iso.ensure_phase2b_runner().config.force_sparse is True
    ad_iso.prefill_force_sparse = True
    out_iso_sp_pf = ad_iso.generate_phase2b_m67_m68(long_p, None, max_new_tokens=2)
    assert out_iso_sp_pf["gen_lengths"].tolist() == [2]
    # Bug #6: white-box probe also runs exact causal prefill and restores force_sparse=True!
    probe_iso = collect_phase2b_whitebox_probe_v80(
        ad_iso.ensure_phase2b_runner(), long_p, needle_token_spans=[(24, 30)], probe_layers=[0]
    )
    assert probe_iso["total_envelope_soundness_violations"] == 0
    assert ad_iso.ensure_phase2b_runner().config.force_sparse is True

    # Exercise logits_to_keep=1 path, EOS stop on exact_bf16, Tensor head_b_open, and finally empty_cache branch
    m2 = _LogitsToKeepWrapper(_make_mini_model(vocab_size=260, n_layers=2, seed=12))
    ad2 = Phase2BObservatoryAdapterV80(
        m2, tok, max_seq_len=128, kv_quant="int8", use_cuda_megakernel=False, use_cuda_graph=False,
        head_b_open=torch.tensor([2, 2, 2, 2], dtype=torch.int32), release_source_qkv=False,
    )
    assert list(ad2.make_arm_runners(VALID_OBSERVATORY_ARMS_V80).keys()) == list(VALID_OBSERVATORY_ARMS_V80)
    out_l2k = ad2.generate_exact_bf16(prompt, None, max_new_tokens=4)
    # Chunked exact_bf16 prefill (8x-32x smaller MLP peak on 16K-64K) must match unchunked bit-for-bit
    ad2_ck = Phase2BObservatoryAdapterV80(
        m2, tok, max_seq_len=128, kv_quant="int8", use_cuda_megakernel=False, use_cuda_graph=False,
        prefill_chunk=8, release_source_qkv=False,
    )
    out_l2k_ck = ad2_ck.generate_exact_bf16(prompt, None, max_new_tokens=4)
    assert torch.equal(out_l2k["generated_ids"], out_l2k_ck["generated_ids"])
    eos_first = int(out_l2k["generated_ids"][0, 0].item())
    out_l2k_eos = ad2.generate_exact_bf16(prompt, None, max_new_tokens=4, eos_token_id=eos_first)
    assert out_l2k_eos["gen_lengths"].tolist() == [1]

    cleared = {"count": 0}
    orig_init = _oa._ArmTimerV80.__init__

    def _patched_init(self: Any, dev: torch.device) -> None:
        orig_init(self, dev)
        self.use_ev = False

    monkeypatch.setattr(_oa._ArmTimerV80, "__init__", _patched_init)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.__setitem__("count", cleared["count"] + 1))

    # Flip use_ev on finish-after only via subclass to hit torch.cuda.empty_cache() in finally cleanly
    class _EvFlipTimer(_oa._ArmTimerV80):
        def finish(self, *a: Any, **kw: Any) -> dict[str, Any]:
            res = super().finish(*a, **kw)
            self.use_ev = True
            return res

    monkeypatch.setattr(_oa, "_ArmTimerV80", _EvFlipTimer)
    _ = ad2.generate_exact_bf16(prompt, None, max_new_tokens=1)
    assert cleared["count"] == 1


def test_whitebox_probe_and_real_observatory_integration_v80(tmp_path: Path) -> None:
    """Verify white-box diagnostics (short + multi-level remote tree, INT8 & BF16) + real 3-arm observatory E2E."""
    tok = SyntheticByteTokenizerV80()
    m_int8 = _make_mini_model(vocab_size=260, n_layers=2, seed=21)
    ad = Phase2BObservatoryAdapterV80(
        m_int8, tok, max_seq_len=768, kv_quant="int8", b_open=2, beam_width=2, max_splits=16, t_cross=513,
        min_cross_level=0, force_sparse=False, use_cuda_megakernel=False, use_cuda_graph=False,
        release_source_qkv=False,
    )
    runner = ad.ensure_phase2b_runner()

    # T < 2 fails closed
    with pytest.raises(ValueError, match="T >= 2"):
        collect_phase2b_whitebox_probe_v80(runner, torch.tensor([[5]], dtype=torch.int64))

    # Short prompt (n_rem_pg == 0) + BF16 KV mode (next_token_kl_vs_bf16 populated)
    m_bf16 = _make_mini_model(vocab_size=260, n_layers=2, seed=22)
    r_bf16 = Phase2BQwen2RunnerV80(
        m_bf16,
        Phase2BMegakernelConfigV80(
            max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0, rank_r=4,
            b_open=2, beam_width=2, max_splits=16, t_cross=256, force_sparse=False, kv_quant="bf16",
            use_cuda_megakernel=False, use_cuda_graph=False,
        ),
    )
    probe_short = collect_phase2b_whitebox_probe_v80(
        r_bf16, torch.randint(4, 200, (1, 16), dtype=torch.int64), needle_token_spans=[(5, 8)], probe_layers=[0],
    )
    assert probe_short["schema_version"] == RETRIEVAL_DIAGNOSTICS_SCHEMA_V80
    assert probe_short["next_token_kl_vs_bf16"] is not None
    assert probe_short.get("next_token_kl_vs_int8_kv") is None

    # Multi-level remote tree (T=128 with default sink=4, local=16, page=16 -> n_rem_pg=6 -> levels 0,1,2 + cnt_lv==0)
    r_tree = Phase2BQwen2RunnerV80(
        m_int8,
        Phase2BMegakernelConfigV80(
            max_seq_len=256, sink_len=4, local_window=16, page_size=16, min_cross_level=0, rank_r=4,
            b_open=2, beam_width=2, max_splits=16, t_cross=256, force_sparse=False, kv_quant="int8",
            use_cuda_megakernel=False, use_cuda_graph=False,
        ),
    )
    ids_128 = torch.randint(4, 200, (1, 128), dtype=torch.int64, generator=torch.Generator().manual_seed(33))
    probe_tree = collect_phase2b_whitebox_probe_v80(
        r_tree, ids_128, needle_token_spans=[(24, 30)], decoy_token_spans=[(56, 62)],
        probe_layers=[0, 1], max_tree_levels_probe=8,
    )
    assert probe_tree["next_token_kl_vs_int8_kv"] is not None
    assert probe_tree.get("next_token_kl_vs_bf16") is None
    assert probe_tree["num_layers"] == 2
    assert probe_tree["total_envelope_soundness_violations"] == 0
    assert len(probe_tree["layers"][0]["tree_levels_vs_bf16"]) >= 2

    # Exercise all 3 item.prompt_token_ids branches in make_diagnostic_fn()
    diag_fn = ad.make_diagnostic_fn(probe_layers=[0])
    d_tensor = diag_fn(SimpleNamespace(prompt_token_ids=ids_128[0], needle_token_spans=[(10, 14)],
                                       decoy_token_spans=()))
    d_list = diag_fn(SimpleNamespace(prompt_token_ids=ids_128[0].tolist(), needle_token_spans=[(10, 14)],
                                     decoy_token_spans=()))
    d_text = diag_fn(SimpleNamespace(prompt="Alpha beta gamma delta epsilon.", needle_token_spans=[(2, 6)],
                                     decoy_token_spans=()))
    assert d_tensor["num_layers"] == 1 and d_list["num_layers"] == 1 and d_text["num_layers"] == 1

    # Real end-to-end integration with @sem-train-author's run_retrieval_observatory_v80 (all 3 arms + diagnostics!)
    out_json = tmp_path / "phase2b_observatory_e2e.json"
    report = run_retrieval_observatory_v80(
        ad.make_arm_runners(VALID_OBSERVATORY_ARMS_V80),
        tok,
        context_lengths=[512],
        regimes=("s_niah", "decoy_niah"),
        n_per_regime=1,
        decoy_count=2,
        max_new_tokens=4,
        device="cpu",
        pad_token_id=0,
        eos_token_id=tok.eos_token_id,
        diagnostic_fn=ad.make_diagnostic_fn(probe_layers=[0]),
        output_json=out_json,
        provenance_kwargs={"model_id": "synthetic-mini-qwen2-test", "entrypoint": "test_observatory_e2e"},
        synthetic_verification_only=True,
    )
    assert report["schema_version"] == RETRIEVAL_OBSERVATORY_SCHEMA_V80
    assert report["synthetic_verification_only"] is True
    assert set(report["results_by_length"]["512"]["arms"].keys()) == set(VALID_OBSERVATORY_ARMS_V80)
    assert "vs_exact_bf16" in report["results_by_length"]["512"]["deltas"]
    assert "vs_exact_int8_kv" in report["results_by_length"]["512"]["deltas"]
    assert len(report["retrieval_diagnostics"]["512"]["s_niah"]) == 1
    parsed = loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    validate_run_provenance_v80(parsed["run_provenance"])


def test_l4_commands_and_cli_main_v80(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify L4 CLI command generator, --print-commands, CPU fail-closed guard, and mocked live CLI run."""
    cmds = format_observatory_l4_commands_v80()
    assert "Qwen/Qwen2.5-7B-Instruct-1M" in cmds["native_1m_full_3arm"]
    assert "8192,16384,32768,65536,131072" in cmds["native_1m_128k_l4_safe"]

    rc_print = _oa.main(["--print-commands", "--context-lens", "8192,32768"])
    assert rc_print == 0
    printed = json.loads(capsys.readouterr().out)
    assert "8192,32768" in printed["native_1m_full_3arm"]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a physical CUDA GPU"):
        _oa.main(["--context-lens", "128"])

    # Mocked live CUDA CLI end-to-end (both with and without --whitebox-probe)
    tok = SyntheticByteTokenizerV80()
    spec = inspect_hf_long_context_config_v80(_make_mini_model().config)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        _oa,
        "load_hf_model_for_observatory_v80",
        lambda model_id, **kw: (_make_mini_model(vocab_size=260, n_layers=2, seed=55), tok, spec),
    )
    orig_obs = __import__("chord_v80.competency_eval.retrieval_observatory", fromlist=["run_retrieval_observatory_v80"])
    orig_run = orig_obs.run_retrieval_observatory_v80

    def _cpu_redirect_run(arm_runners: Any, tokenizer: Any, **kw: Any) -> dict[str, Any]:
        kw["device"] = "cpu"
        kw["max_new_tokens"] = 2
        return orig_run(arm_runners, tokenizer, **kw)

    monkeypatch.setattr(orig_obs, "run_retrieval_observatory_v80", _cpu_redirect_run)

    # Also disable CUDA megakernel/graph in Phase2BObservatoryAdapterV80 for this CPU-mocked CLI test
    orig_cls_init = _oa.Phase2BObservatoryAdapterV80.__init__

    def _cpu_adapter_init(self: Any, *a: Any, **kw: Any) -> None:
        kw["use_cuda_megakernel"] = False
        kw["use_cuda_graph"] = False
        kw["force_sparse"] = False
        orig_cls_init(self, *a, **kw)

    monkeypatch.setattr(_oa.Phase2BObservatoryAdapterV80, "__init__", _cpu_adapter_init)

    out_cli = tmp_path / "cli_obs.json"
    rc1 = _oa.main(
        [
            "--model-id", "Qwen/Qwen2.5-7B-Instruct-1M",
            "--context-lens", "384",
            "--arms", "phase2b_sparse,exact_int8_kv",
            "--regimes", "s_niah",
            "--n-per-regime", "1",
            "--b-open", "2", "--beam-width", "2", "--max-splits", "8",
            "--whitebox-probe",
            "--output-json", str(out_cli),
        ]
    )
    assert rc1 == 0
    cli_rep = loads_strict_rfc8259(capsys.readouterr().out)
    assert cli_rep["schema_version"] == RETRIEVAL_OBSERVATORY_SCHEMA_V80
    assert cli_rep["run_provenance"]["extra"]["prefill_backend"] == "sdpa_exact_kv"
    assert cli_rep["run_provenance"]["extra"]["decode_launches_per_layer"] == 2
    assert out_cli.exists()

    rc2 = _oa.main(
        [
            "--model-id", "Qwen/Qwen2.5-7B-Instruct-1M",
            "--context-lens", "384",
            "--arms", "phase2b_sparse",
            "--regimes", "s_niah",
            "--n-per-regime", "1",
            "--b-open", "2", "--beam-width", "2", "--max-splits", "8",
        ]
    )
    assert rc2 == 0
    cli_rep2 = loads_strict_rfc8259(capsys.readouterr().out)
    assert cli_rep2["retrieval_diagnostics"] == {}

    # Regression #2967 P0: phase2b_sparse (#66) with b_open=128, beam_width=32, max_splits=112 MUST clamp beam<=6
    # during #66 execution (preventing 0-1 page starvation) and restore beam_width=32 cleanly afterwards!
    m_cl = _make_mini_model(vocab_size=260, n_layers=2, seed=66)
    ad_cl = Phase2BObservatoryAdapterV80(
        m_cl, tok, max_seq_len=256, kv_quant="bf16", b_open=128, beam_width=32, max_splits=112, t_cross=32,
        min_cross_level=0, force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
        release_source_qkv=False,
    )
    p_cl = torch.randint(4, 200, (1, 96), dtype=torch.int64, generator=torch.Generator().manual_seed(66))
    seen_beams: list[int] = []
    runner_cl = ad_cl.ensure_phase2b_runner(envelope_mode="m66")
    orig_dec = runner_cl.decode_step

    def _spy_dec(tok_ids: torch.Tensor) -> torch.Tensor:
        seen_beams.append(int(runner_cl.graph_runner.config.beam_width))
        return orig_dec(tok_ids)

    monkeypatch.setattr(runner_cl, "decode_step", _spy_dec)
    out_cl = ad_cl.generate_phase2b_sparse(p_cl, None, max_new_tokens=2)
    assert out_cl["gen_lengths"].tolist() == [2]
    assert seen_beams == [6]
    assert runner_cl.config.beam_width == 32 and runner_cl.graph_runner.config.beam_width == 32
