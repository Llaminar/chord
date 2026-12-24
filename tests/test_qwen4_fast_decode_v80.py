# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, parity, FakeCUDA, Triton-dispatch & coverage tests for Qwen4 Option C fast decode."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensorMode

import chord_v80.qwen4_moe_transpile.cli as cli_mod
import chord_v80.qwen4_moe_transpile.fast_decode_audit as audit_mod
import chord_v80.qwen4_moe_transpile.fast_decode_bench as bench_mod
import chord_v80.qwen4_moe_transpile.fast_decode_engine as engine_mod
import chord_v80.qwen4_moe_transpile.fast_decode_ops as ops_mod
import chord_v80.qwen4_moe_transpile.fast_decode_triton_src as src_mod
from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.hub.provenance import validate_run_provenance_v80
from chord_v80.qwen4_moe_transpile import (
    TRITON_QWEN4_FAST_DECODE_KERNEL_SRC,
    TRITON_QWEN4_FAST_DECODE_SHA256,
    FastQwen4DecodeEngineV80,
    Logical256AliasedMoEV80,
    Qwen4GDNBlockV80,
    Qwen4OptionCConfigV80,
    Qwen4OptionCModelV80,
    W8LinearV80,
    analyze_qwen4_decode_roofline_v80,
    audit_qwen4_fast_decode_triton_aot_v80,
    benchmark_qwen4_fast_decode_v80,
    build_full_scale_option_c_synthetic_v80,
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
    build_qwen4_arg_parser_v80,
    can_use_triton_qwen4_fast_decode_v80,
    fast_gdn_decode_step_v80,
    fast_hc_inject_v80,
    fast_hc_read_v80,
    fast_w8_linear_v80,
    fast_w8_moe_forward_v80,
    generate_greedy_samples_v80,
    get_triton_qwen4_fast_decode_mod_if_eligible_v80,
    load_triton_qwen4_fast_decode_mod_v80,
    main_qwen4_fast_decode_v80,
    run_qwen4_fast_decode_self_test_v80,
    run_safetensors_dir_transpile_v80,
    run_selective_o6_healing_v80,
    verify_qwen4_fast_decode_fakecuda_v80,
    verify_qwen4_fast_decode_kernels_cuda_v80,
    verify_qwen4_fast_decode_parity_v80,
)
from chord_v80.qwen4_moe_transpile.self_test import _make_deterministic_tokens_v80


class _KernelRecorder:
    """Mock Triton JIT kernel capturing grid & launch kwargs on CPU CI."""

    def __init__(self, name: str, calls: list[tuple[str, Any, dict[str, Any]]]) -> None:
        self.name = name
        self.calls = calls

    def __getitem__(self, grid: Any) -> Any:
        def _launch(*args: Any, **kwargs: Any) -> None:
            self.calls.append((self.name, grid, kwargs))
            for arg in args:
                if isinstance(arg, Tensor) and arg.is_floating_point() and not arg.requires_grad:
                    arg.zero_()

        return _launch


class _FakeCudaGraph:
    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


class _FakeCudaStream:
    def __init__(self, device: Any = None) -> None:
        self.device = device
        self.waits = 0

    def wait_stream(self, _other: Any) -> None:
        self.waits += 1


def _build_mini_student(dtype: torch.dtype = torch.float32, seed: int = 202660) -> tuple[Any, Qwen4OptionCModelV80]:
    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=seed, device="cpu", dtype=dtype)
    calib = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=seed + 1)
    student = cast(
        Qwen4OptionCModelV80,
        build_option_c_student_streaming_v80(teacher, calib, quantize_w8=True, enforce_admission=False)["student"],
    )
    return teacher, student


def test_triton_src_loader_and_eligibility_guards_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SHA-256 integrity, atomic materialization, caching, error paths & eligibility predicate."""
    assert (
        TRITON_QWEN4_FAST_DECODE_SHA256
        == hashlib.sha256(TRITON_QWEN4_FAST_DECODE_KERNEL_SRC.encode("utf-8")).hexdigest()
    )
    for kname in (
        "_triton_w8_gemv_kernel",
        "_triton_w8_moe_gate_up_silu_kernel",
        "_triton_w8_moe_down_reduce_kernel",
        "_triton_depthwise_conv_silu_step_kernel",
        "_triton_gdn_step_f32_kernel",
        "_triton_gated_rmsnorm_kernel",
    ):
        assert f"def {kname}(" in TRITON_QWEN4_FAST_DECODE_KERNEL_SRC

    assert can_use_triton_qwen4_fast_decode_v80() is False
    assert can_use_triton_qwen4_fast_decode_v80(torch.zeros(4, dtype=torch.float32)) is False
    assert can_use_triton_qwen4_fast_decode_v80(torch.zeros(4, dtype=torch.bfloat16)) is False
    assert get_triton_qwen4_fast_decode_mod_if_eligible_v80(torch.zeros(4, dtype=torch.bfloat16)) is None

    with FakeTensorMode():
        fk = torch.zeros(4, device="cuda", dtype=torch.bfloat16)
        assert can_use_triton_qwen4_fast_decode_v80(fk) is False

    tiny_src = "MARKER_VALUE = 42\n"
    real_import = src_mod.importlib.import_module
    with monkeypatch.context() as mp:
        mp.setattr(src_mod, "_TRITON_FAST_DECODE_MOD_CACHE", {})
        mp.setattr(src_mod.tempfile, "gettempdir", lambda: str(tmp_path))
        mp.setattr(
            src_mod.importlib,
            "import_module",
            lambda n: (_ for _ in ()).throw(ImportError("no triton")) if n == "triton" else real_import(n),
        )
        assert load_triton_qwen4_fast_decode_mod_v80(tiny_src) is None

        # Successful atomic write + cache hit + pre-existing valid file reload + corrupted file rewrite.
        mp.setattr(src_mod.importlib, "import_module", lambda n: SimpleNamespace() if n == "triton" else real_import(n))
        m1 = load_triton_qwen4_fast_decode_mod_v80(tiny_src)
        assert m1 is not None and m1.MARKER_VALUE == 42
        m2 = load_triton_qwen4_fast_decode_mod_v80(tiny_src)
        assert m2 is m1
        # Clear memory cache -> reload from existing valid file on disk without rewriting.
        src_mod._TRITON_FAST_DECODE_MOD_CACHE.clear()
        m3 = load_triton_qwen4_fast_decode_mod_v80(tiny_src)
        assert m3 is not None and m3.MARKER_VALUE == 42
        # Corrupt file on disk -> overwritten atomically and succeeds.
        sha = hashlib.sha256(tiny_src.encode("utf-8")).hexdigest()
        mod_path = tmp_path / "chord_v80_triton" / f"qwen4_fast_decode_{sha[:16]}.py"
        mod_path.write_text("CORRUPTED = 0\n", encoding="utf-8")
        src_mod._TRITON_FAST_DECODE_MOD_CACHE.clear()
        m4 = load_triton_qwen4_fast_decode_mod_v80(tiny_src)
        assert m4 is not None and m4.MARKER_VALUE == 42

        # Post-write SHA mismatch guard.
        src_mod._TRITON_FAST_DECODE_MOD_CACHE.clear()
        mod_path.unlink()
        mp.setattr(src_mod, "atomic_write_text", lambda p, _c: Path(p).write_text("WRONG = 1\n", encoding="utf-8"))
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            load_triton_qwen4_fast_decode_mod_v80(tiny_src)

    with monkeypatch.context() as mp:
        mp.setattr(src_mod, "_TRITON_FAST_DECODE_MOD_CACHE", {})
        mp.setattr(src_mod.tempfile, "gettempdir", lambda: str(tmp_path))
        mp.setattr(src_mod.importlib, "import_module", lambda n: SimpleNamespace() if n == "triton" else real_import(n))
        mp.setattr(src_mod.importlib.util, "spec_from_file_location", lambda *_a, **_k: None)
        with pytest.raises(RuntimeError, match="module spec"):
            load_triton_qwen4_fast_decode_mod_v80("X = 7\n")

    # Eligible CUDA-like tensor path (mocked non-fake CUDA tensor + loaded module).
    fake_cuda_t = SimpleNamespace(dtype=torch.bfloat16, is_cuda=True)
    with monkeypatch.context() as mp:
        mp.setattr(src_mod, "is_fake", lambda _t: False)
        mp.setattr(src_mod, "load_triton_qwen4_fast_decode_mod_v80", lambda *_a, **_k: SimpleNamespace(ok=True))
        assert can_use_triton_qwen4_fast_decode_v80(cast(Tensor, fake_cuda_t)) is True
        got_mod = get_triton_qwen4_fast_decode_mod_if_eligible_v80(cast(Tensor, fake_cuda_t))
        assert got_mod is not None and got_mod.ok is True


def test_fast_decode_ops_parity_and_triton_dispatch_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CPU parity AND all 6 Triton kernel launch grids/strides/constexprs on CPU CI."""
    # 1. fast_w8_linear_v80: W8LinearV80, nn.Linear, activations, post_scale, invalid act & Triton dispatch.
    with pytest.raises(ValueError, match="Unsupported act"):
        fast_w8_linear_v80(torch.zeros(2, 8), nn.Linear(8, 4), act="gelu")
    lin_std = nn.Linear(8, 6, bias=False)
    x_f32 = torch.randn(2, 8)
    assert torch.allclose(fast_w8_linear_v80(x_f32, lin_std, post_scale=0.5, act="silu"), F.silu(lin_std(x_f32) * 0.5))
    assert torch.allclose(fast_w8_linear_v80(x_f32, lin_std, act="sigmoid"), torch.sigmoid(lin_std(x_f32)))
    assert torch.allclose(fast_w8_linear_v80(x_f32, lin_std), lin_std(x_f32))

    w8_small = W8LinearV80(16, 32, dtype=torch.bfloat16)
    w8_large = W8LinearV80(16, 520, dtype=torch.bfloat16)
    x_bf16 = torch.randn(2, 1, 16, dtype=torch.bfloat16)
    calls: list[tuple[str, Any, dict[str, Any]]] = []
    rec_mod = SimpleNamespace(
        _triton_w8_gemv_kernel=_KernelRecorder("w8_gemv", calls),
        _triton_w8_moe_gate_up_silu_kernel=_KernelRecorder("moe_gu", calls),
        _triton_w8_moe_down_reduce_kernel=_KernelRecorder("moe_dn", calls),
        _triton_depthwise_conv_silu_step_kernel=_KernelRecorder("conv_silu", calls),
        _triton_gdn_step_f32_kernel=_KernelRecorder("gdn_step", calls),
        _triton_gated_rmsnorm_kernel=_KernelRecorder("gated_rms", calls),
    )
    with monkeypatch.context() as mp:
        mp.setattr(ops_mod, "get_triton_qwen4_fast_decode_mod_if_eligible_v80", lambda *_a: rec_mod)
        out_s = fast_w8_linear_v80(x_bf16, w8_small, post_scale=0.25, act="silu")
        out_l = fast_w8_linear_v80(x_bf16, w8_large, act="sigmoid")
    assert out_s.shape == (2, 1, 32) and out_l.shape == (2, 1, 520)
    assert calls[0][0] == "w8_gemv" and calls[0][2]["BLOCK_N"] == 4 and calls[0][2]["ACT_MODE"] == 1
    assert calls[1][0] == "w8_gemv" and calls[1][2]["BLOCK_N"] == 16 and calls[1][2]["ACT_MODE"] == 2

    # 2. fast_w8_moe_forward_v80: generic fallback, norm_topk_prob=False, Logical256 & Triton dispatch.
    class _PassthroughMoE(nn.Module):
        def forward(self, inp: Tensor) -> tuple[Tensor, dict[str, Any]]:
            return inp * 2.0, {}

    assert torch.allclose(fast_w8_moe_forward_v80(_PassthroughMoE(), x_f32.unsqueeze(1)), x_f32.unsqueeze(1) * 2.0)
    moe = Logical256AliasedMoEV80(16, 8, 4, 8, top_k=2, norm_topk_prob=False, dtype=torch.bfloat16)
    moe.gate_up_w8.random_(-10, 11)
    moe.gate_up_scales.fill_(0.01)
    moe.down_w8.random_(-10, 11)
    moe.down_scales.fill_(0.01)
    ref_m = moe(x_bf16)[0]
    got_m = fast_w8_moe_forward_v80(moe, x_bf16)
    assert torch.allclose(got_m.float(), ref_m.float(), atol=5.0e-2)

    calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(ops_mod, "get_triton_qwen4_fast_decode_mod_if_eligible_v80", lambda *_a: rec_mod)
        out_tm = fast_w8_moe_forward_v80(moe, x_bf16)
    assert out_tm.shape == x_bf16.shape
    assert [c[0] for c in calls] == ["moe_gu", "moe_dn"] and calls[1][2]["K_TOP"] == 2

    # 3. fast_gdn_decode_step_v80: both output_gate_type='silu' & 'sigmoid', conv_k=1 & conv_k=4, Triton dispatch.
    cfg = build_mini_qwen4_config_v80()
    gdn_sig = Qwen4GDNBlockV80(cfg, dtype=torch.bfloat16)
    gdn_silu = Qwen4GDNBlockV80(
        Qwen4OptionCConfigV80(**{**cfg.__dict__, "linear_conv_kernel_dim": 1}),
        dtype=torch.bfloat16,
    )
    gdn_silu.output_gate_type = "silu"
    xg = torch.randn(2, 1, cfg.hidden_size, dtype=torch.bfloat16)
    s0 = torch.zeros((2, gdn_silu.n_v_heads, gdn_silu.d_v, gdn_silu.d_k), dtype=torch.float32)
    c0 = torch.zeros((2, 0, gdn_silu.qkv_dim), dtype=torch.bfloat16)
    y_silu = fast_gdn_decode_step_v80(gdn_silu, xg, s0, c0)
    assert y_silu.shape == xg.shape

    calls.clear()
    s1 = torch.zeros((2, gdn_sig.n_v_heads, gdn_sig.d_v, gdn_sig.d_k), dtype=torch.float32)
    c1 = torch.zeros((2, gdn_sig.conv_k - 1, gdn_sig.qkv_dim), dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(ops_mod, "get_triton_qwen4_fast_decode_mod_if_eligible_v80", lambda *_a: rec_mod)
        y_tri = fast_gdn_decode_step_v80(gdn_sig, xg, s1, c1)
    assert y_tri.shape == xg.shape
    assert [c[0] for c in calls] == ["conv_silu", "gdn_step", "gated_rms"]
    assert calls[0][2]["CONV_K"] == gdn_sig.conv_k and calls[2][2]["USE_SIGMOID"] is True

    # 4. fast_hc_read_v80 & fast_hc_inject_v80 parity vs eager Qwen4HyperConnectionV80.
    _, st = _build_mini_student(dtype=torch.float32)
    layer0 = st.layers[0]
    rails = torch.randn(2, 1, cfg.hc_count, cfg.hidden_size)
    x_sub_f, x_bar_f = fast_hc_read_v80(layer0.attn_hc, rails)
    x_sub_e, x_bar_e = layer0.attn_hc.read(rails)
    assert torch.allclose(x_sub_f, x_sub_e, atol=1.0e-5) and torch.allclose(x_bar_f, x_bar_e, atol=1.0e-5)
    inj_f = fast_hc_inject_v80(layer0.attn_hc, rails, x_bar_f, x_sub_f)
    inj_e = layer0.attn_hc.inject(rails, x_bar_e, x_sub_e)
    assert torch.allclose(inj_f, inj_e, atol=1.0e-5)


def test_fast_decode_engine_parity_guards_and_cudagraph_mock_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact FP32 autoregressive parity, greedy generation, edge guards & mocked CUDAGraph lifecycle."""
    teacher, st = _build_mini_student(dtype=torch.float32)
    cfg = st.cfg
    with pytest.raises(ValueError, match="positive"):
        FastQwen4DecodeEngineV80(st, batch_size=0, max_ctx=16)
    with pytest.raises(ValueError, match="positive"):
        FastQwen4DecodeEngineV80(st, batch_size=1, max_ctx=0)

    p1 = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=1, seq_len=6, seed=202680)
    eng = FastQwen4DecodeEngineV80(st, batch_size=1, max_ctx=16, enable_cuda_graph=True)
    assert eng.capture_cuda_graph() is False

    # Prefill overflow & decode_step shape/max_ctx guards.
    over_out = st(_make_deterministic_tokens_v80(cfg.vocab_size, bsz=1, seq_len=17, seed=202681), logits_to_keep=1)
    with pytest.raises(ValueError, match="exceeds static max_ctx"):
        eng.load_from_eager_cache(over_out["cache"])
    with pytest.raises(ValueError, match="Expected token_ids shape"):
        eng.decode_step(torch.zeros((2, 1), dtype=torch.int64))
    eng._cur_pos_host = eng.max_ctx
    with pytest.raises(ValueError, match="reached static max_ctx"):
        eng.decode_step(torch.zeros((1, 1), dtype=torch.int64))

    # Exact greedy generation parity (fast engine vs eager fallback: max_new_tokens=0, EOS hit, full length).
    eng.reset_state()
    with pytest.raises(ValueError, match="batch_size=1"):
        eng.generate_greedy_tokens(torch.zeros((2, 4), dtype=torch.int64), eos_ids=set(), max_new_tokens=2)
    with pytest.raises(ValueError, match="non-negative"):
        eng.generate_greedy_tokens(p1, eos_ids=set(), max_new_tokens=-1)
    g0 = eng.generate_greedy_tokens(p1, eos_ids=set(), max_new_tokens=0)
    assert g0["generated_token_ids"] == [] and g0["decode_tok_s"] == 0.0
    g_fast = eng.generate_greedy_tokens(p1, eos_ids=set(), max_new_tokens=4)
    g_eager = engine_mod._eager_greedy_decode_tokens_v80(st, p1[0].tolist(), eos_ids=set(), max_new_tokens=4)
    assert g_fast["generated_token_ids"] == g_eager["generated_token_ids"] and len(g_fast["generated_token_ids"]) == 4
    first_tok = g_fast["generated_token_ids"][0]
    g_eos = eng.generate_greedy_tokens(p1, eos_ids={first_tok}, max_new_tokens=4)
    assert g_eos["stopped_on_eos"] is True and g_eos["generated_token_ids"] == [first_tok]

    # Exact parity on O6-adapted student + ple_hist_len == 0 + cross-device PLE staging.
    calib = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=202682)
    run_selective_o6_healing_v80(
        st, teacher, calib, calib, steps=1, lr=2.0e-3, rollback_safe=True, enforce_admission=False
    )
    parity = verify_qwen4_fast_decode_parity_v80(st, p1, decode_steps=6, max_ctx=32, teacher_forced=False)
    assert parity["passed"] is True and parity["exact_token_match_rate"] == 1.0

    # Exercise ple_hist_len == 0 and _ple_cross_device == True cleanly (both hist > 0 & hist == 0).
    eng_nh = FastQwen4DecodeEngineV80(st, batch_size=1, max_ctx=16, enable_cuda_graph=False)
    eng_nh._ple_cross_device = True
    eng_nh._stage_ple_cold_cpu(torch.tensor([[1]], dtype=torch.int64))
    eng_nh.ple_hist_len = 0
    eng_nh._stage_ple_cold_cpu(torch.tensor([[1]], dtype=torch.int64))
    lg_nh, _ = eng_nh.decode_step(torch.tensor([[2]], dtype=torch.int64), use_graph=False)
    assert lg_nh.shape == (1, 1, cfg.vocab_size)

    # Also cover _eager_greedy_decode_tokens_v80 max_new_tokens=0 and early EOS stop directly.
    assert (
        engine_mod._eager_greedy_decode_tokens_v80(st, p1[0].tolist(), eos_ids=set(), max_new_tokens=0)[
            "generated_token_ids"
        ]
        == []
    )
    assert (
        engine_mod._eager_greedy_decode_tokens_v80(st, p1[0].tolist(), eos_ids={first_tok}, max_new_tokens=4)[
            "stopped_on_eos"
        ]
        is True
    )

    # Exercise partial cache dictionary (missing optional keys) + mocked CUDAGraph capture & replay.
    eng_cg = FastQwen4DecodeEngineV80(st, batch_size=1, max_ctx=24, enable_cuda_graph=False)
    eng_cg.load_from_eager_cache(
        {
            "layers": {
                0: {},
                3: {
                    "qsa_cache": {
                        "k": torch.zeros(1, cfg.num_key_value_heads, 2, cfg.head_dim),
                        "v": torch.zeros(1, cfg.num_key_value_heads, 2, cfg.head_dim),
                    }
                },
            }
        }
    )
    assert int(eng_cg.pos_buf.item()) == 2
    eng_cg.enable_cuda_graph = True
    eng_cg._ple_cross_device = True
    eng_cg.dev = SimpleNamespace(type="cuda")  # type: ignore[assignment]
    syncs: list[Any] = []
    cur_stream = _FakeCudaStream()
    with monkeypatch.context() as mp:
        mp.setattr(engine_mod.torch.cuda, "Stream", _FakeCudaStream)
        mp.setattr(engine_mod.torch.cuda, "current_stream", lambda _d: cur_stream)
        mp.setattr(engine_mod.torch.cuda, "stream", lambda _s: contextlib.nullcontext())
        mp.setattr(engine_mod.torch.cuda, "synchronize", syncs.append)
        mp.setattr(engine_mod.torch.cuda, "CUDAGraph", _FakeCudaGraph)
        mp.setattr(engine_mod.torch.cuda, "graph", lambda _g: contextlib.nullcontext())
        mp.setattr(eng_cg, "_decode_step_body", lambda: None)
        mp.setattr(eng_cg, "_stage_ple_cold_cpu", lambda _t: None)
        captured = eng_cg.capture_cuda_graph(warmup_steps=1)
        assert captured is True and isinstance(eng_cg._graph, _FakeCudaGraph)
        eng_cg._ple_cross_device = False
        assert eng_cg.capture_cuda_graph(warmup_steps=1) is True
        assert int(eng_cg.pos_buf.item()) == 2
        eng_cg.decode_step(torch.tensor([[3]], dtype=torch.int64), use_graph=True)
        assert eng_cg._graph.replays == 1
        # Also test generate_greedy_tokens CUDA sync + auto-capture branch cleanly.
        eng_cg._graph = None
        orig_to = Tensor.to
        mp.setattr(
            eng_cg,
            "student",
            lambda ids, **_kw: {"logits": torch.tensor([[[0.1, 0.9, 0.2]]]), "cache": {}},
        )
        mp.setattr(Tensor, "to", lambda self, *a, **k: orig_to(self, dtype=k.get("dtype", self.dtype)))
        mp.setattr(eng_cg, "load_from_eager_cache", lambda _c: None)
        g_cuda = eng_cg.generate_greedy_tokens(
            torch.tensor([[1, 2]], dtype=torch.int64), eos_ids=set(), max_new_tokens=2
        )
        assert g_cuda["used_cuda_graph"] is True and len(syncs) >= 5

    # Roofline verification at exact 35B Option C config.
    rf = analyze_qwen4_decode_roofline_v80(Qwen4OptionCConfigV80())
    assert rf["eager_total_gb"] > 200.0 and rf["fused_total_gb"] < 5.0 and rf["hbm_reduction_factor"] > 40.0


def test_fast_decode_audit_and_bench_and_cli_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FakeCUDA purity, mocked & real Triton AOT audit, kernel CUDA parity, benchmark & CLI integration."""
    # 1. FakeCUDA purity audit (real FakeTensorMode on cuda device, zero GPU required).
    fk = verify_qwen4_fast_decode_fakecuda_v80()
    assert fk["passed"] is True and fk["violations"] == [] and fk["op_count"] > 100

    # 2. audit_qwen4_fast_decode_triton_aot_v80: unavailable, mocked ptxas PASS/FAIL, and real triton if installed.
    with monkeypatch.context() as mp:
        mp.setattr(audit_mod, "load_triton_qwen4_fast_decode_mod_v80", lambda: None)
        unavail = audit_qwen4_fast_decode_triton_aot_v80((89,))
        assert unavail["available"] is False and unavail["passed"] is False

    fake_triton_root = tmp_path / "fake_triton"
    ptxas_bin = fake_triton_root / "backends" / "nvidia" / "bin" / "ptxas"
    ptxas_bin.parent.mkdir(parents=True)
    ptxas_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_kmod = SimpleNamespace(
        _triton_w8_gemv_kernel=object(),
        _triton_w8_moe_gate_up_silu_kernel=object(),
        _triton_w8_moe_down_reduce_kernel=object(),
        _triton_depthwise_conv_silu_step_kernel=object(),
        _triton_gdn_step_f32_kernel=object(),
        _triton_gated_rmsnorm_kernel=object(),
    )
    fake_triton_mod = SimpleNamespace(
        __file__=str(fake_triton_root / "__init__.py"),
        compile=lambda *_a, **_k: SimpleNamespace(asm={"ptx": "// clean ptx\n"}, metadata=SimpleNamespace(shared=0)),
    )
    real_imp = audit_mod.importlib.import_module

    def _mock_triton_import(name: str) -> Any:
        if name == "triton":
            return fake_triton_mod
        if name == "triton.backends.compiler":
            return SimpleNamespace(GPUTarget=lambda b, sm, w: (b, sm, w))
        if name == "triton.compiler":
            return SimpleNamespace(ASTSource=lambda fn, signature, constexprs: (fn, signature, constexprs))
        return real_imp(name)

    with monkeypatch.context() as mp:
        mp.setattr(audit_mod, "load_triton_qwen4_fast_decode_mod_v80", lambda: fake_kmod)
        mp.setattr(audit_mod.importlib, "import_module", _mock_triton_import)
        mp.setattr(
            audit_mod.subprocess,
            "run",
            lambda *_a, **_k: SimpleNamespace(
                stderr=(
                    "ptxas info : Used 48 registers\n"
                    "ptxas info : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                ),
                stdout="",
            ),
        )
        aot_ok = audit_qwen4_fast_decode_triton_aot_v80((89,))
        assert aot_ok["available"] is True and aot_ok["ptxas_verified"] is True and aot_ok["passed"] is True
        assert aot_ok["targets"]["sm_89"]["w8_gemv"]["n_regs"] == 48

        # Also cover no-match ptxas output + missing ptxas binary branch.
        mp.setattr(audit_mod.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stderr="other", stdout=""))
        aot_nomatch = audit_qwen4_fast_decode_triton_aot_v80((89,))
        assert aot_nomatch["passed"] is True and aot_nomatch["targets"]["sm_89"]["w8_gemv"]["n_regs"] == 0
        ptxas_bin.unlink()
        aot_noptx = audit_qwen4_fast_decode_triton_aot_v80((89,))
        assert aot_noptx["ptxas_verified"] is False and aot_noptx["passed"] is True

    if importlib.util.find_spec("triton") is not None:
        real_aot = audit_qwen4_fast_decode_triton_aot_v80((89, 80))
        assert real_aot["available"] is True and real_aot["passed"] is True

    # 3. verify_qwen4_fast_decode_kernels_cuda_v80: CPU skip + mocked CUDA branch on mini cfg.
    assert verify_qwen4_fast_decode_kernels_cuda_v80(torch.device("cpu")) == {"ran_on_cuda": False, "passed": True}
    mini_cfg = build_mini_qwen4_config_v80()
    fake_dev = SimpleNamespace(type="cuda")
    orig_mod_to = nn.Module.to
    orig_randn = torch.randn
    with monkeypatch.context() as mp:
        mp.setattr(audit_mod, "load_triton_qwen4_fast_decode_mod_v80", lambda: SimpleNamespace())
        mp.setattr(nn.Module, "to", lambda self, *_a, **_k: orig_mod_to(self, device="cpu"))
        mp.setattr(audit_mod.torch, "randn", lambda *a, device=None, **k: orig_randn(*a, device="cpu", **k))
        kres = verify_qwen4_fast_decode_kernels_cuda_v80(cast(torch.device, fake_dev), cfg=mini_cfg)
        assert kres["ran_on_cuda"] is True and kres["passed"] is True and len(kres["kernels"]) == 7

    # 4. build_full_scale_option_c_synthetic_v80 (mini cfg) + benchmark_qwen4_fast_decode_v80 (CPU + mocked CUDA/CG).
    synth_st = build_full_scale_option_c_synthetic_v80(torch.device("cpu"), cfg=mini_cfg, n_ple_rows=128)
    b_cpu = benchmark_qwen4_fast_decode_v80(
        synth_st, batch_sizes=(1,), prompt_len=4, decode_tokens=2, max_ctx=24, eager_tokens=2
    )
    assert b_cpu["B=1"]["cudagraph_captured"] is False and b_cpu["B=1"]["fused_rel_l2"] <= 0.05

    # Mock CUDA path inside benchmark_qwen4_fast_decode_v80 & verify_qwen4_fast_decode_parity_v80.
    orig_t_to = Tensor.to
    orig_decode = FastQwen4DecodeEngineV80.decode_step

    def _cpu_safe_to(self: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        new_args = [torch.device("cpu") if getattr(a, "type", None) == "cuda" else a for a in args]
        if "device" in kwargs and getattr(kwargs["device"], "type", None) == "cuda":
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return orig_t_to(self, *new_args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(type(synth_st), "embed_device", property(lambda _s: SimpleNamespace(type="cuda")))
        mp.setattr(Tensor, "to", _cpu_safe_to)
        mp.setattr(bench_mod.torch.cuda, "reset_peak_memory_stats", lambda _d: None)
        mp.setattr(bench_mod.torch.cuda, "synchronize", lambda _d: None)
        mp.setattr(bench_mod.torch.cuda, "max_memory_allocated", lambda _d: 1024 * 1024)
        mp.setattr(bench_mod.FastQwen4DecodeEngineV80, "capture_cuda_graph", lambda _s, **_k: True)
        mp.setattr(
            bench_mod.FastQwen4DecodeEngineV80,
            "decode_step",
            lambda self, tok, use_graph=True: orig_decode(self, tok, use_graph=False),
        )
        orig_init = FastQwen4DecodeEngineV80.__init__

        def _cpu_engine_init(self: FastQwen4DecodeEngineV80, st: Qwen4OptionCModelV80, **kw: Any) -> None:
            with monkeypatch.context() as mp_in:
                mp_in.setattr(type(st), "embed_device", property(lambda _s: torch.device("cpu")))
                orig_init(self, st, **kw)

        mp.setattr(FastQwen4DecodeEngineV80, "__init__", _cpu_engine_init)
        b_cuda = benchmark_qwen4_fast_decode_v80(
            synth_st, batch_sizes=(1,), prompt_len=4, decode_tokens=2, max_ctx=24, eager_tokens=2
        )
        assert b_cuda["B=1"]["cudagraph_captured"] is True and b_cuda["B=1"]["cudagraph_vs_fused_max_diff"] == 0.0
        mp.setattr(audit_mod.FastQwen4DecodeEngineV80, "capture_cuda_graph", lambda _s, **_k: True)
        p_cuda = verify_qwen4_fast_decode_parity_v80(
            synth_st,
            _make_deterministic_tokens_v80(mini_cfg.vocab_size, bsz=1, seq_len=4, seed=202690),
            decode_steps=2,
            max_ctx=24,
            teacher_forced=True,
        )
        assert p_cuda["graph_captured"] is True and p_cuda["passed"] is True

    # 5. run_qwen4_fast_decode_self_test_v80 & main_qwen4_fast_decode_v80 CLI branches.
    st_json = tmp_path / "fast_self_test.json"
    with monkeypatch.context() as mp:
        mp.setattr(
            bench_mod, "audit_qwen4_fast_decode_triton_aot_v80", lambda _t: {"available": False, "passed": False}
        )
        rep_st = run_qwen4_fast_decode_self_test_v80(output_json=st_json, require_triton_aot=False)
        assert rep_st["passed"] is True and loads_strict_rfc8259(st_json.read_text(encoding="utf-8"))["passed"] is True

    with monkeypatch.context() as mp:
        mp.setattr(bench_mod, "run_qwen4_fast_decode_self_test_v80", lambda **_k: {"passed": True})
        assert main_qwen4_fast_decode_v80(["--self-test"]) == 0
        mp.setattr(bench_mod, "run_qwen4_fast_decode_self_test_v80", lambda **_k: {"passed": False})
        assert main_qwen4_fast_decode_v80(["--self-test"]) == 1

    bench_json = tmp_path / "fast_bench.json"
    rc_mini = main_qwen4_fast_decode_v80(
        [
            "--bench-live",
            "--device",
            "cpu",
            "--batch-sizes",
            "1",
            "--decode-tokens",
            "2",
            "--eager-tokens",
            "2",
            "--max-ctx",
            "24",
            "--output-json",
            str(bench_json),
        ]
    )
    assert rc_mini == 0
    parsed_b = loads_strict_rfc8259(bench_json.read_text(encoding="utf-8"))
    b1_rep = parsed_b["benchmarks"]["B=1"]
    assert b1_rep["fused_kl_vs_eager"] <= 0.05 and b1_rep["triton_on_vs_off_kl"] == 0.0
    assert b1_rep["triton_on_vs_off_exact_token_match"] == 1.0
    validate_run_provenance_v80(parsed_b["run_provenance"])

    # Cover --student-pt, --full-scale-synthetic, --checkpoint-dir & fail-closed Triton KL drift in main.
    import chord_v80.qwen4_moe_transpile.student_checkpoint as ckpt_mod

    with monkeypatch.context() as mp:
        mp.setattr(bench_mod, "build_full_scale_option_c_synthetic_v80", lambda _d: synth_st)
        mp.setattr(
            bench_mod, "verify_qwen4_fast_decode_kernels_cuda_v80", lambda _d: {"ran_on_cuda": False, "passed": True}
        )
        ok_bench = {
            "B=1": {
                "fused_rel_l2": 0.0,
                "fused_kl_vs_eager": 0.0,
                "triton_off_vs_eager_kl": 0.0,
                "triton_off_vs_eager_exact_token_match": 1.0,
                "triton_on_vs_off_kl": 0.0,
                "triton_on_vs_off_exact_token_match": 1.0,
                "cudagraph_captured": False,
                "cudagraph_rel_l2": 0.0,
                "cudagraph_kl_vs_eager": 0.0,
                "cudagraph_vs_fused_max_diff": 0.0,
                "cudagraph_exact_token_match": 1.0,
                "fused_exact_token_match": 1.0,
            }
        }
        mp.setattr(bench_mod, "benchmark_qwen4_fast_decode_v80", lambda *_a, **_k: ok_bench)
        assert main_qwen4_fast_decode_v80(["--bench-live", "--full-scale-synthetic", "--device", "cpu"]) == 0
        mp.setattr(ckpt_mod, "load_qwen4_student_checkpoint_v80", lambda *_a, **_k: (synth_st, {}))
        assert (
            main_qwen4_fast_decode_v80(["--bench-live", "--student-pt", str(tmp_path / "s.pt"), "--device", "cpu"]) == 0
        )
        mp.setattr(bench_mod.Qwen4OptionCConfigV80, "from_hf_config_json", classmethod(lambda _c, _p: mini_cfg))
        mp.setattr(bench_mod, "stream_transpile_hf_safetensors_v80", lambda *_a, **_k: {"student": synth_st})
        assert main_qwen4_fast_decode_v80(["--bench-live", "--checkpoint-dir", str(tmp_path), "--device", "cpu"]) == 0
        # Real BF16 MoE discrete router-flip regime (reproduced in Triton-OFF) passes with bit-exact CUDAGraph.
        moe_flip_ok = {
            "B=4": {
                **ok_bench["B=1"],
                "triton_off_vs_eager_kl": 0.14,
                "triton_off_vs_eager_exact_token_match": 0.875,
                "fused_kl_vs_eager": 0.13,
                "fused_exact_token_match": 0.875,
                "triton_on_vs_off_kl": 0.04,
                "triton_on_vs_off_exact_token_match": 0.90,
                "cudagraph_captured": True,
                "cudagraph_kl_vs_eager": 0.13,
                "cudagraph_vs_fused_max_diff": 0.0,
                "cudagraph_exact_token_match": 0.875,
            }
        }
        mp.setattr(bench_mod, "benchmark_qwen4_fast_decode_v80", lambda *_a, **_k: moe_flip_ok)
        assert (
            main_qwen4_fast_decode_v80(["--bench-live", "--student-pt", str(tmp_path / "s.pt"), "--device", "cpu"]) == 0
        )
        # Fail-closed checks: Triton KL drift, CUDAGraph diff, catastrophic Triton-OFF drift, and token match drops.
        for bad_patch in (
            {"triton_on_vs_off_kl": 0.25},
            {"triton_off_vs_eager_kl": 0.60},
            {"cudagraph_captured": True, "cudagraph_vs_fused_max_diff": 1.0e-4},
            {"fused_exact_token_match": 0.75},
            {"cudagraph_captured": True, "cudagraph_exact_token_match": 0.75},
        ):
            mp.setattr(
                bench_mod,
                "benchmark_qwen4_fast_decode_v80",
                lambda *_a, _p=bad_patch, **_k: {"B=1": {**ok_bench["B=1"], **_p}},
            )
            assert (
                main_qwen4_fast_decode_v80(["--bench-live", "--student-pt", str(tmp_path / "s.pt"), "--device", "cpu"])
                == 1
            )

    # 6. cli.py integration: generate_greedy_samples_v80 fast vs eager + --bench-decode & --no-fast-decode flags.
    class _MiniTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(ch) % (mini_cfg.vocab_size - 4)) + 2) for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return ",".join(str(i) for i in ids)

    _, st_f32 = _build_mini_student(dtype=torch.float32)
    s_fast = generate_greedy_samples_v80(
        st_f32, _MiniTok(), ["hello"], eos_ids=set(), max_new_tokens=3, use_fast_engine=True
    )
    s_eag = generate_greedy_samples_v80(
        st_f32, _MiniTok(), ["hello"], eos_ids=set(), max_new_tokens=3, use_fast_engine=False
    )
    assert s_fast[0]["used_fast_engine"] is True and s_eag[0]["used_fast_engine"] is False
    assert s_fast[0]["generated_token_ids"] == s_eag[0]["generated_token_ids"]

    parsed_cli = build_qwen4_arg_parser_v80().parse_args(["--live-hf", "--no-fast-decode", "--bench-decode"])
    assert parsed_cli.no_fast_decode is True and parsed_cli.bench_decode is True
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod.Qwen4OptionCConfigV80, "from_hf_config_json", classmethod(lambda _c, _p: mini_cfg))
        mp.setattr(
            cli_mod,
            "stream_transpile_hf_safetensors_v80",
            lambda *_a, **_k: {
                "ok": True,
                "student": synth_st,
                "slot_allocation": {"slot_allocation": {}},
                "head_budget_manifest": {},
                "ple_prefetch_cert": {},
                "mtp_transpiled": False,
                "mtp_tensors_supplied": 0,
                "mtp_tensors_consumed": 0,
                "post_build_kl": 0.1,
                "post_build_greedy_agreement": 0.9,
                "cascade_pass4": True,
                "shared_absorbed_layers": 1,
                "selective_o6_healing": None,
            },
        )
        mp.setattr(cli_mod, "benchmark_qwen4_fast_decode_v80", lambda *_a, **_k: {"B=1": {"cudagraph_tok_s": 34.3}})
        rep_bd = run_safetensors_dir_transpile_v80(tmp_path, device="cpu", bench_decode=True)
        assert rep_bd["fast_decode_benchmark"] == {"B=1": {"cudagraph_tok_s": 34.3}}
        assert rep_bd["decode_roofline"]["hbm_reduction_factor"] > 1.0
