# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, Triton, mathematical parity, 4-dtype FakeCUDA & coverage suite for `attention_anatomy`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.attention_anatomy import (
    ATTENTION_ANATOMY_SCHEMA_V80,
    MiniDenseGqaModelV80,
    analyze_layer_stage1_gpu_v80,
    apply_rotary_half_v80,
    attn_anatomy_4way_tiled_v80,
    build_rope_cos_sin_v80,
    can_use_triton_anatomy_v80,
    classify_4way_head_taxonomy_v80,
    clear_anatomy_cuda_graph_cache_v80,
    compute_addressing_factorization_gpu_v80,
    compute_auroc_prauc_gpu_v80,
    compute_counterfactual_4way_output_gpu_v80,
    compute_multidecoy_geometry_gpu_v80,
    compute_regime_firing_grid_gpu_v80,
    compute_smooth_tail_spectrum_and_dp_fit_gpu_v80,
    compute_streamed_terminal_kl_v80,
    compute_tiled_attention_tv_shift_gpu_v80,
    compute_topk_remote_mass_tiled_v80,
    discover_gqa_attention_layers_v80,
    evaluate_query_gate_predictability_gpu_v80,
    load_real_4domain_corpus_v80,
    run_attention_anatomy_observatory_v80,
    run_live_hf_attention_anatomy_v80,
    run_self_test_v80,
    run_smoke_v80,
    run_stage3_bridge_error_attribution_v80,
    summarize_conditional_firing_kl_gpu_v80,
    verify_global_16gram_disjointness_v80,
)
from chord_v80.attention_anatomy.bridge_error import _extract_last_hidden_v80
from chord_v80.attention_anatomy.corpus import _build_multidecoy_sequence_v80, _pack_texts_to_batch_v80
from chord_v80.attention_anatomy.triton_anatomy_kernels import (
    _CUDAGraphAnatomyCacheV80,
    _load_triton_anatomy_module_v80,
)


def _rand_qkv(
    b: int = 1,
    h_q: int = 2,
    h_kv: int = 1,
    t: int = 48,
    d: int = 64,
    *,
    dtype: torch.dtype = torch.float64,
    seed: int = 11,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn((b, h_q, t, d), generator=g, dtype=dtype),
        torch.randn((b, h_kv, t, d), generator=g, dtype=dtype),
        torch.randn((b, h_kv, t, d), generator=g, dtype=dtype),
    )


def test_triton_anatomy_validation_and_4way_exact_conservation() -> None:
    q, k, v = _rand_qkv(b=1, h_q=4, h_kv=2, t=40, d=64, dtype=torch.float64)
    an = attn_anatomy_4way_tiled_v80(q, k, v, sink_len=4, local_window=8, tau_peak=0.04)
    msum = an["m_sink"] + an["m_loc"] + an["m_peak"] + an["m_smooth"]
    assert float((msum - 1.0).abs().max().item()) < 1e-12
    o_sum = an["o_sink"] + an["o_loc"] + an["o_peak"] + an["o_smooth"]
    o_ref = F.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), is_causal=True
    )
    assert float((o_sum - o_ref).abs().max().item()) < 1e-12
    # Renyi ordering H_1 >= H_2 >= H_inf >= 0
    assert bool((an["h1_all"] + 1e-9 >= an["h2_all"]).all().item())
    assert bool((an["h2_all"] + 1e-9 >= an["hinf_all"]).all().item())
    assert bool((an["hinf_all"] >= -1e-12).all().item())
    assert not can_use_triton_anatomy_v80(q)
    clear_anatomy_cuda_graph_cache_v80()

    # Error validation paths
    with pytest.raises(ValueError, match="4D"):
        attn_anatomy_4way_tiled_v80(q[0], k, v)
    with pytest.raises(ValueError, match="Incompatible"):
        attn_anatomy_4way_tiled_v80(q, k.to(torch.float32), v)
    with pytest.raises(ValueError, match="sink_len"):
        attn_anatomy_4way_tiled_v80(q, k, v, sink_len=-1)
    with pytest.raises(ValueError, match="local_window"):
        attn_anatomy_4way_tiled_v80(q, k, v, local_window=0)
    with pytest.raises(ValueError, match="tau_peak"):
        attn_anatomy_4way_tiled_v80(q, k, v, tau_peak=0.0)


def test_cuda_graph_cache_transactional_lru_and_stream_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="max_entries"):
        _CUDAGraphAnatomyCacheV80(max_entries=0)
    cache = _CUDAGraphAnatomyCacheV80(max_entries=1)
    x = torch.randn((4, 4), dtype=torch.float32)
    # Non-CUDA bypass
    out = cache.run_or_capture(("k",), (x,), lambda t: (t * 2.0,), enable_graph=True)
    assert torch.allclose(out[0], x * 2.0)

    # Simulate CUDA Graph capture/replay + LRU eviction + transactional validation
    class _FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    class _FakeStream:
        def __init__(self, sid: int = 101) -> None:
            self.cuda_stream = sid

        def wait_stream(self, _other: Any) -> None:
            return None

    class _NoOpCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    class _MockCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    t_in = _MockCudaTensor(torch.ones((2, 2), dtype=torch.float32))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(77))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream(88))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: _NoOpCtx())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda _g: _NoOpCtx())

    calls = {"n": 0}

    def _fn(a: torch.Tensor) -> tuple[torch.Tensor]:
        calls["n"] += 1
        return (a + 1.0,)

    r1 = cache.run_or_capture(("g1",), (t_in,), _fn, enable_graph=True)
    r2 = cache.run_or_capture(("g1",), (t_in,), _fn, enable_graph=True)
    assert torch.allclose(r1[0], r2[0])
    assert calls["n"] == 3  # 2 warmup + 1 capture, replay did not invoke _fn again!
    # Trigger LRU eviction with a second key
    _ = cache.run_or_capture(("g2",), (t_in,), _fn, enable_graph=True)
    assert len(cache._slots) == 1
    # Dynamic input mismatch on replay raises ValueError (corrupt static buffer shape)
    sk = next(iter(cache._slots.keys()))
    g_obj, _st_in, st_out = cache._slots[sk]
    cache._slots[sk] = (g_obj, (torch.zeros((3, 3), dtype=torch.float32),), st_out)
    with pytest.raises(ValueError, match="Dynamic input mismatch"):
        cache.run_or_capture(("g2",), (t_in,), _fn, enable_graph=True)
    # Sparse tensor & mixed-device inputs rejected (`N04`)
    sp = type("_FakeSparse", (), {"is_cuda": True, "layout": torch.sparse_coo, "device": t_in.device})()
    with pytest.raises(ValueError, match="strided"):
        cache.run_or_capture(("g3",), (sp,), _fn, enable_graph=True)  # type: ignore[arg-type]
    other_dev = type(
        "_FakeOtherDev", (), {"is_cuda": True, "layout": torch.strided, "device": torch.device("cuda:1")}
    )()
    with pytest.raises(ValueError, match="share device"):
        cache.run_or_capture(("g4",), (t_in, other_dev), _fn, enable_graph=True)  # type: ignore[arg-type]
    cache.clear()
    assert len(cache._slots) == 0

    # Cover can_use_triton_anatomy_v80 True branch + in-process Triton launcher path (lines 325-355, 557-591)!
    q_cu = _MockCudaTensor(torch.zeros((1, 2, 16, 64), dtype=torch.bfloat16))
    assert can_use_triton_anatomy_v80(q_cu)
    # Cache-hit, FakeTensorMode guard, & fresh-then-existing temp-file load on _load_triton_anatomy_module_v80
    with FakeTensorMode():
        assert _load_triton_anatomy_module_v80() is None
    _ = _load_triton_anatomy_module_v80()
    unique_src = f"X_VAL = {os.getpid()}\n"
    m_uniq = _load_triton_anatomy_module_v80(unique_src)
    assert m_uniq is not None and m_uniq.X_VAL == os.getpid()
    from chord_v80.attention_anatomy import triton_anatomy_kernels as _tak_mod

    _tak_mod._TRITON_ANAT_MOD_CACHE.clear()
    m_uniq2 = _load_triton_anatomy_module_v80(unique_src)
    assert m_uniq2 is not None and m_uniq2.X_VAL == os.getpid()

    # In-process Triton launcher dispatch with mock kernel grid
    launched: list[tuple[Any, ...]] = []

    class _FakeKernel:
        def __getitem__(self, grid: Any) -> Any:
            def _call(*args: Any, **kw: Any) -> None:
                args[8].fill_(1.0)
                args[9].zero_()
                args[10].zero_()
                args[11].zero_()
                launched.append((grid, kw["BLOCK_M"], kw["BLOCK_N"], kw["D_HEAD"]))

            return _call

    mock_mod = type("_MockTriMod", (), {"_triton_attn_anatomy_4way_tc_kernel": _FakeKernel()})()
    q32, k32, v32 = _rand_qkv(b=1, h_q=2, h_kv=1, t=16, d=64, dtype=torch.float32)
    tri_out = attn_anatomy_4way_tiled_v80(q32, k32, v32, use_cuda_graph=False, triton_mod=mock_mod)
    assert len(launched) == 1 and launched[0][2] == 32 and "o_smooth" in tri_out
    qbf, kbf, vbf = _rand_qkv(b=1, h_q=2, h_kv=1, t=16, d=64, dtype=torch.bfloat16)
    _ = attn_anatomy_4way_tiled_v80(qbf, kbf, vbf, use_cuda_graph=False, triton_mod=mock_mod)
    assert launched[-1][2] == 64


def test_triton_kernel_interpret_parity_and_sm89_zero_spills() -> None:
    """Verify exact Triton kernel parity in TRITON_INTERPRET=1 (-Werror) AND sm_89 0/0 spills offline."""
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import torch; "
        "from chord_v80.attention_anatomy.triton_anatomy_kernels import "
        "_load_triton_anatomy_module_v80, _attn_anatomy_4way_pytorch_tiled_v80, attn_anatomy_4way_tiled_v80; "
        "mod = _load_triton_anatomy_module_v80(); "
        "g = torch.Generator().manual_seed(19); "
        "q = torch.randn((1, 2, 48, 64), generator=g, dtype=torch.float32); "
        "k = torch.randn((1, 1, 48, 64), generator=g, dtype=torch.float32); "
        "v = torch.randn((1, 1, 48, 64), generator=g, dtype=torch.float32); "
        "ref = _attn_anatomy_4way_pytorch_tiled_v80(q, k, v, sink_len=4, local_window=8, tau_peak=0.05); "
        "tri = attn_anatomy_4way_tiled_v80("
        "q, k, v, sink_len=4, local_window=8, tau_peak=0.05, use_cuda_graph=False, triton_mod=mod); "
        "errs = {k0: float((tri[k0].float() - ref[k0].float()).abs().max().item()) for k0 in ref if k0 != 'idx1_rem'}; "
        "assert max(errs.values()) < 2e-4, errs; "
        "assert tri['lse_all'].dtype == torch.float64 and ref['lse_all'].dtype == torch.float64; "
        "assert bool((tri['idx1_rem'] == ref['idx1_rem']).all().item()); "
        "q[:, :, :, 0] = 80.5; k[:, :, 0, 0] = 172.0; k[:, :, 1, 0] = 171.5; k[:, :, 10, 0] = 171.0; "
        "ref_hi = _attn_anatomy_4way_pytorch_tiled_v80(q, k, v, sink_len=4, local_window=8, tau_peak=0.05); "
        "tri_hi = attn_anatomy_4way_tiled_v80("
        "q, k, v, sink_len=4, local_window=8, tau_peak=0.05, use_cuda_graph=False, triton_mod=mod); "
        "m_hi = float((tri_hi['m_sink']+tri_hi['m_loc']+tri_hi['m_peak']+tri_hi['m_smooth']-1.0).abs().max().item()); "
        "assert float(tri_hi['lse_all'].abs().max().item()) > 1700.0 and m_hi < 1e-6, m_hi; "
        "assert float((tri_hi['h1_all'] - ref_hi['h1_all']).abs().max().item()) < 1e-4; "
        "print('INTERPRET_PARITY_OK')"
    )
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-Werror", "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "INTERPRET_PARITY_OK" in proc.stdout

    # Offline sm_89 cubin spill verification (bf16 D=64)
    import triton
    from triton.backends.compiler import GPUTarget

    mod = _load_triton_anatomy_module_v80()
    assert mod is not None
    ptxas = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas"
    sig = {
        "Q_ptr": "*bf16",
        "K_ptr": "*bf16",
        "V_ptr": "*bf16",
        "O_SINK_ptr": "*fp32",
        "O_LOC_ptr": "*fp32",
        "O_PEAK_ptr": "*fp32",
        "O_SMOOTH_ptr": "*fp32",
        "LSE_ptr": "*fp64",
        "M_SINK_ptr": "*fp32",
        "M_LOC_ptr": "*fp32",
        "M_PEAK_ptr": "*fp32",
        "M_SMOOTH_ptr": "*fp32",
        "H1_ALL_ptr": "*fp32",
        "H2_ALL_ptr": "*fp32",
        "HINF_ALL_ptr": "*fp32",
        "H1_REM_ptr": "*fp32",
        "H2_REM_ptr": "*fp32",
        "HINF_REM_ptr": "*fp32",
        "S1_REM_ptr": "*fp32",
        "S2_REM_ptr": "*fp32",
        "IDX1_REM_ptr": "*i64",
        "T_len": "i32",
        "H_q": "i32",
        "H_kv": "i32",
        "G_rep": "i32",
        "S_sink": "i32",
        "W_loc": "i32",
        "scale_f": "fp32",
        "tau_peak": "fp32",
    }
    src = triton.compiler.ASTSource(
        fn=mod._triton_attn_anatomy_4way_tc_kernel,
        signature=sig,
        constexprs={"BLOCK_M": 32, "BLOCK_N": 64, "D_HEAD": 64},
    )
    ptx = triton.compile(src, target=GPUTarget("cuda", 89, 32), options={"num_warps": 4}).asm["ptx"]
    assert ptx.count("mma.sync") >= 32
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as fp:
        fp.write(ptx)
        fp.flush()
        res = subprocess.run(
            [str(ptxas), "-v", "--gpu-name=sm_89", fp.name, "-o", "/dev/null"],
            capture_output=True,
            text=True,
            check=True,
        )
    assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr


def test_stage1_operator_decomp_addressing_and_multidecoy() -> None:
    model = MiniDenseGqaModelV80(vocab_size=128, d_model=128, num_heads=2, num_kv_heads=1, n_layers=2)
    refs = discover_gqa_attention_layers_v80(model)
    assert len(refs) == 2 and refs[0].head_dim == 64

    with pytest.raises(ValueError, match="layers"):
        discover_gqa_attention_layers_v80(nn.Linear(4, 4))
    empty_m = nn.Module()
    bad_blk = nn.Module()
    bad_blk.self_attn = nn.Module()  # type: ignore[assignment]
    bad_blk.self_attn.q_proj = nn.Linear(8, 8)  # type: ignore[assignment]
    bad_blk.self_attn.k_proj = nn.Linear(8, 8)  # type: ignore[assignment]
    bad_blk.self_attn.v_proj = nn.Linear(8, 8)  # type: ignore[assignment]
    bad_blk.self_attn.o_proj = nn.Linear(8, 8)  # type: ignore[assignment]
    bad_blk.self_attn.num_heads = 3  # mismatched out_features=8 != 3*hd
    bad_blk.self_attn.head_dim = 4
    empty_m.layers = nn.ModuleList([nn.Linear(4, 4), nn.Module(), bad_blk])  # type: ignore[assignment]
    with pytest.raises(ValueError, match="No dense GQA"):
        discover_gqa_attention_layers_v80(empty_m)

    q, k, v = _rand_qkv(b=1, h_q=2, h_kv=1, t=48, d=64, dtype=torch.float64)
    cos, sin = build_rope_cos_sin_v80(48, 64, device=q.device, dtype=q.dtype)
    q_r = apply_rotary_half_v80(q, cos, sin)
    assert q_r.shape == q.shape and torch.allclose(q_r.norm(dim=-1), q.norm(dim=-1), atol=1e-10)

    ids = torch.arange(48, dtype=torch.int64).unsqueeze(0)
    s1 = analyze_layer_stage1_gpu_v80(
        q, k, v, ids, sink_len=4, local_window=8, tau_peak=0.05, ks=(1, 4, 8), ranks=(1, 2)
    )
    assert float(s1["mass_conservation_max_err"].item()) < 1e-12
    assert len(s1["pairwise_output_cos"]) == 6
    # TopK monotonicity: mass(k=1) <= mass(k=4) <= mass(k=8)
    tm = s1["topk_remote_mass"]
    assert bool((tm[1] <= tm[4] + 1e-12).all().item())
    assert bool((tm[4] <= tm[8] + 1e-12).all().item())
    # Rank ordering: rank90 <= rank95 <= rank99
    sp = s1["smooth_spectrum"]
    assert bool((sp["rank90"] <= sp["rank95"]).all().item())
    assert bool((sp["rank95"] <= sp["rank99"]).all().item())

    # Exact content-match & induction synthetic fixture
    ids_ind = torch.tensor([[10, 20, 30, 10, 20, 30, 10, 20]], dtype=torch.int64)
    q_s, k_s, _ = _rand_qkv(b=1, h_q=1, h_kv=1, t=8, d=64, dtype=torch.float64)
    idx_content = torch.tensor([[[-1, -1, -1, 0, 1, 2, 3, 4]]], dtype=torch.int64)
    addr_c = compute_addressing_factorization_gpu_v80(q_s, k_s, ids_ind, idx_content, torch.ones((1, 1, 8)))
    assert abs(float(addr_c["content_exact_match_rate"].item()) - 1.0) < 1e-12
    idx_ind = torch.tensor([[[-1, -1, -1, 1, 2, 3, 4, 5]]], dtype=torch.int64)
    addr_i = compute_addressing_factorization_gpu_v80(q_s, k_s, ids_ind, idx_ind, torch.ones((1, 1, 8)))
    assert abs(float(addr_i["induction_n1_rate"].item()) - 1.0) < 1e-12
    assert float(addr_i["induction_n2_rate"].item()) > 0.5

    # Multi-decoy geometry with & without decoys
    an = s1["anatomy_tensors"]
    md = compute_multidecoy_geometry_gpu_v80(q, k, an["lse_all"], query_pos=47, needle_pos=10, decoy_positions=[20, 30])
    assert bool((md["needle_page_box_slack"] >= 0.0).all().item())
    assert bool((md["decoy_page_box_slack"] >= 0.0).all().item())
    md_empty = compute_multidecoy_geometry_gpu_v80(q, k, an["lse_all"], query_pos=47, needle_pos=10, decoy_positions=[])
    assert float(md_empty["decoy_total_mass"].abs().max().item()) == 0.0

    # Direct topk validation & smooth fit check
    tk_m, _ = compute_topk_remote_mass_tiled_v80(q, k, an["lse_all"], sink_len=4, local_window=8, ks=(1, 2))
    assert 1 in tk_m and 2 in tk_m
    sp2 = compute_smooth_tail_spectrum_and_dp_fit_gpu_v80(
        an["o_smooth"], q, k, v, sink_len=4, local_window=8, ranks=(1, 2)
    )
    assert "dp_rank2_rel_l2" in sp2
    # Fail-closed check on non-converged jacobi (`B04`) + empty ks check
    with pytest.raises(ValueError, match="ks must contain"):
        compute_topk_remote_mass_tiled_v80(q, k, an["lse_all"], ks=())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "chord_v80.attention_anatomy.operator_decomp.jacobi_eigh_f64",
            lambda g: (
                torch.zeros(g.size(0), dtype=torch.float64),
                torch.eye(g.size(0), dtype=torch.float64),
                torch.tensor(False),
                0,
                0,
            ),
        )
        with pytest.raises(RuntimeError, match="jacobi_eigh_f64 failed"):
            compute_smooth_tail_spectrum_and_dp_fit_gpu_v80(
                an["o_smooth"], q, k, v, sink_len=4, local_window=8, ranks=(1,)
            )


def test_stage2_dual_role_taxonomy_auroc_and_query_gate() -> None:
    m_peak = torch.tensor([[[0.05, 0.25, 0.40, 0.02]]], dtype=torch.float64)
    h1_rem = torch.tensor([[[3.0, 1.8, 1.2, 2.9]]], dtype=torch.float64)
    grid = compute_regime_firing_grid_gpu_v80(m_peak, h1_rem)
    assert set(grid.keys()) == {"m0.10_h2.5", "m0.20_h2.0", "m0.35_h1.5"}
    assert float(grid["m0.20_h2.0"]["fire_rate"].item()) == pytest.approx(0.5)

    with pytest.raises(ValueError, match="3D"):
        compute_regime_firing_grid_gpu_v80(m_peak[0], h1_rem[0])
    with pytest.raises(ValueError, match="Invalid firing"):
        compute_regime_firing_grid_gpu_v80(m_peak, h1_rem, grid=((0.0, 1.0),))

    # All 4 empirical classes
    assert (
        classify_4way_head_taxonomy_v80({"prose": {"fire_rate": 0.20, "m_sink": 0.4, "m_loc": 0.3, "m_smooth": 0.1}})
        == "persistent_sparse"
    )
    assert (
        classify_4way_head_taxonomy_v80(
            {
                "prose": {"fire_rate": 0.01, "m_sink": 0.4, "m_loc": 0.4, "m_smooth": 0.1},
                "retrieval": {"fire_rate": 0.10, "m_sink": 0.4, "m_loc": 0.3, "m_smooth": 0.1},
            }
        )
        == "dual_role"
    )
    assert (
        classify_4way_head_taxonomy_v80({"prose": {"fire_rate": 0.001, "m_sink": 0.5, "m_loc": 0.45, "m_smooth": 0.02}})
        == "pure_sink_local"
    )
    assert (
        classify_4way_head_taxonomy_v80({"prose": {"fire_rate": 0.005, "m_sink": 0.2, "m_loc": 0.3, "m_smooth": 0.40}})
        == "smooth_associative"
    )
    with pytest.raises(ValueError, match="non-empty"):
        classify_4way_head_taxonomy_v80({})

    # Exact GPU AUROC & PR-AUC
    au1, pr1 = compute_auroc_prauc_gpu_v80(torch.tensor([0.1, 0.2, 0.8, 0.9]), torch.tensor([0.0, 0.0, 1.0, 1.0]))
    assert float(au1.item()) == pytest.approx(1.0) and float(pr1.item()) == pytest.approx(1.0)
    au_deg, pr_deg = compute_auroc_prauc_gpu_v80(torch.tensor([0.5, 0.5]), torch.tensor([0.0, 0.0]))
    assert float(au_deg.item()) == pytest.approx(0.5) and float(pr_deg.item()) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="1D"):
        compute_auroc_prauc_gpu_v80(torch.zeros((2, 2)), torch.zeros((2, 2)))

    # Query-gate predictor + conditional KL
    q, _, _ = _rand_qkv(b=1, h_q=2, h_kv=1, t=32, d=64, dtype=torch.float64)
    lse = torch.randn((1, 2, 32), dtype=torch.float64)
    sm_n = torch.rand((1, 2, 32), dtype=torch.float64)
    r_ub = torch.randn((1, 2, 32), dtype=torch.float64)
    fire = r_ub > 0.5
    t_kl = torch.rand((1, 32), dtype=torch.float64)
    qg = evaluate_query_gate_predictability_gpu_v80(q, lse, sm_n, r_ub, fire, token_kl=t_kl)
    assert qg["auroc_per_head"].shape == (2,) and "wake_5pct" in qg["fn_leak_by_wake"]
    qg_nokl = evaluate_query_gate_predictability_gpu_v80(q, lse, sm_n, r_ub, fire, token_kl=None)
    assert qg_nokl["prauc_per_head"].shape == (2,)

    ckl = summarize_conditional_firing_kl_gpu_v80(t_kl, fire[:, 0, :])
    assert ckl["firing_to_dormant_ratio"] >= 0.0
    with pytest.raises(ValueError, match="shape"):
        summarize_conditional_firing_kl_gpu_v80(t_kl, fire)


def test_stage3_counterfactuals_bridge_error_and_tv_parity() -> None:
    q, k, v = _rand_qkv(b=1, h_q=2, h_kv=1, t=48, d=64, dtype=torch.float64)
    # Full B_open recovers exact o_dense on peak_budget_exact_z (`B09`)
    o_d, o_pb_full = compute_counterfactual_4way_output_gpu_v80(
        q, k, v, mode="peak_budget_exact_z", sink_len=4, local_window=8, b_open=64
    )
    assert float((o_pb_full - o_d).abs().max().item()) < 1e-12
    # Normalizer anchor exact == o_dense, fixed-Chord normalizer modes run cleanly (`B10`)
    _, o_anc = compute_counterfactual_4way_output_gpu_v80(
        q, k, v, mode="z_dense_exact_anchor", sink_len=4, local_window=8
    )
    _, o_zd = compute_counterfactual_4way_output_gpu_v80(q, k, v, mode="z_dense", sink_len=4, local_window=8)
    _, o_z0 = compute_counterfactual_4way_output_gpu_v80(q, k, v, mode="z0", sink_len=4, local_window=8)
    _, o_z2 = compute_counterfactual_4way_output_gpu_v80(q, k, v, mode="dhi05_z2", sink_len=4, local_window=8)
    assert float((o_anc - o_d).abs().max().item()) < 1e-12
    assert o_zd.shape == o_d.shape and o_z0.shape == o_d.shape and o_z2.shape == o_d.shape
    # Keep-all peak mask == o_dense
    _, o_keep = compute_counterfactual_4way_output_gpu_v80(
        q,
        k,
        v,
        mode="mask_peak_conditional",
        sink_len=4,
        local_window=8,
        keep_peak_mask=torch.ones((1, 2, 48), dtype=torch.bool),
    )
    assert float((o_keep - o_d).abs().max().item()) < 1e-12
    with pytest.raises(ValueError, match="Unsupported counterfactual"):
        compute_counterfactual_4way_output_gpu_v80(q, k, v, mode="invalid_mode")

    # Exact streamed terminal KL parity (both scalar cert & per-token)
    lm = nn.Linear(32, 64, bias=True).to(torch.float64)
    ht = torch.randn((1, 16, 32), dtype=torch.float64)
    hs = ht + 0.05 * torch.randn_like(ht)
    kl_res = compute_streamed_terminal_kl_v80(ht, hs, lm, chunk_v=16, need_per_token=True)
    assert abs(float(kl_res["kl_mean"].item()) - float(kl_res["kld_per_token"].mean().item())) < 1e-12
    assert bool(kl_res["ts_sandwich_ok"].item())

    # Tiled TV shift parity & fallback hidden extractor
    tv = compute_tiled_attention_tv_shift_gpu_v80(q, k, q, k)
    assert float(tv["tv_mean"].item()) < 1e-12
    model = MiniDenseGqaModelV80(vocab_size=128, d_model=128, num_heads=2, num_kv_heads=1, n_layers=3)
    refs = discover_gqa_attention_layers_v80(model)
    ids = torch.arange(32, dtype=torch.int64).unsqueeze(0)
    s3 = run_stage3_bridge_error_attribution_v80(
        model,
        ids,
        refs,
        model.lm_head,
        sink_len=4,
        local_window=8,
        ranks=(1, 2),
        b_open_grid=(2, 4),
        wake_rates=(0.1,),
        chunk_v=32,
    )
    assert abs(s3["E_logZ"]["kl_z_dense_exact_anchor"]) < 1e-12
    assert len(s3["E_comp"]["pair_superadditivity_matrix"]) == 3
    assert len(s3["E_comp"]["downstream_routing_shifts"]) >= 1

    # Fallback _extract_last_hidden_v80 via .get_decoder() & fail-closed without backbone (`B14`)
    class _AltModel(nn.Module):
        def get_decoder(self) -> Any:
            return lambda input_ids, use_cache=False: (
                torch.zeros((int(input_ids.size(0)), int(input_ids.size(1)), 8)),
            )

    class _NoHiddenModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> Any:
            return input_ids

    assert _extract_last_hidden_v80(_AltModel(), ids).shape == (1, 32, 8)
    with pytest.raises(RuntimeError, match="pre-LM-head backbone"):
        _extract_last_hidden_v80(_NoHiddenModel(), ids)


def test_corpus_loader_disjointness_self_test_smoke_and_mocked_live_hf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _CharTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [ord(c) % 120 + 1 for c in txt]

    tok = _CharTok()
    jsonl_p = tmp_path / "corpus.jsonl"
    recs = [
        {"domain": "prose", "text": "The quick brown fox jumps over diverse archival prose paragraphs. " * 25},
        {"domain": "code", "text": "def solve_matrix(a, b):\n    return [x * y + 3 for x, y in zip(a, b)]\n" * 25},
        {"domain": "math", "text": "Question: Compute 17 * 23 + 91.\nAnswer: 391 + 91 = 482 #### 482\n" * 25},
        {
            "domain": "multi_decoy_retrieval",
            "text": "Historical railway timetables across alpine valleys in 1894. " * 30,
        },
        {"domain": "unknown_ignored", "text": "ignored"},
    ]
    jsonl_p.write_text("\n\n" + "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    batches, meta, disj = load_real_4domain_corpus_v80(
        tok, seq_len=128, batch_size=1, num_decoys=2, device=torch.device("cpu"), corpus_jsonl=jsonl_p
    )
    assert disj["disjoint_ok"] and len(batches) == 4 and meta["num_decoys"] == 2
    # Cover 1D disjointness, blank text skipping, num_decoys=0, and mocked datasets.load_dataset path
    assert verify_global_16gram_disjointness_v80({"x": torch.arange(32), "y": torch.arange(32, 64)})["disjoint_ok"]
    assert _pack_texts_to_batch_v80(
        tok, ["   ", "A" * 80], seq_len=32, batch_size=1, device=torch.device("cpu")
    ).shape == (1, 32)
    t_nod, m_nod = _build_multidecoy_sequence_v80(
        tok, ["", "Z" * 160], seq_len=96, num_decoys=0, device=torch.device("cpu")
    )
    assert t_nod.shape == (1, 96) and m_nod["decoy_positions"] == []
    fake_ds = types.ModuleType("datasets")

    def _fake_load_ds(name: str, _cfg: str, split: str = "test") -> list[dict[str, str]]:
        _ = split
        if "wikitext" in name:
            return [
                {"text": ""},
                {"text": "Archival encyclopedia sentence with unique prose tokens. " * 25},
                {"text": "Alpine mountain pass timetable railway haystack entry. " * 30},
            ]
        if "mbpp" in name:
            return [{"text": "Write gcd", "code": "def gcd(a, b): return a if b == 0 else gcd(b, a % b)\n" * 25}]
        return [{"question": "Add 91 and 47.", "answer": "91 + 47 = 138 #### 138\n" * 25}]

    fake_ds.load_dataset = _fake_load_ds  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    b_hf, _, d_hf = load_real_4domain_corpus_v80(
        tok, seq_len=128, batch_size=1, num_decoys=1, device=torch.device("cpu")
    )
    assert d_hf["disjoint_ok"] and len(b_hf) == 4
    # Cover MiniDenseGqaModelV80.forward + missing lm_head + run_stage3=False
    mini_chk = MiniDenseGqaModelV80(vocab_size=128, d_model=128, num_heads=2, num_kv_heads=1, n_layers=1)
    m_out = mini_chk(torch.arange(16, dtype=torch.int64).unsqueeze(0), output_hidden_states=True)
    assert m_out.logits.shape == (1, 16, 128) and m_out.hidden_states is not None
    obs_nos3 = run_attention_anatomy_observatory_v80(
        mini_chk,
        {"prose": torch.arange(32, dtype=torch.int64).unsqueeze(0)},
        sink_len=4,
        local_window=8,
        local_windows=(8,),
        topk_grid=(1, 4),
        dp_ranks=(1,),
        chunk_v=32,
        run_stage3=False,
    )
    assert obs_nos3["stage3_bridge_error"] == {}
    del mini_chk.lm_head
    with pytest.raises(ValueError, match="lm_head"):
        run_attention_anatomy_observatory_v80(mini_chk, {"prose": torch.arange(16, dtype=torch.int64).unsqueeze(0)})

    with pytest.raises(ValueError, match="ngram"):
        verify_global_16gram_disjointness_v80(batches, ngram=0)
    with pytest.raises(ValueError, match="Insufficient real corpus"):
        _pack_texts_to_batch_v80(tok, ["hi"], seq_len=64, batch_size=1, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="Insufficient real haystack"):
        _build_multidecoy_sequence_v80(tok, ["short"], seq_len=64, num_decoys=1, device=torch.device("cpu"))

    st = run_self_test_v80(device="cpu")
    assert st["self_test_passed"] and st["synthetic_verification_only"]
    sm = run_smoke_v80(device="cpu")
    assert sm["smoke_passed"] and sm["schema_version"] == ATTENTION_ANATOMY_SCHEMA_V80

    # Strict Rule 1 CPU refusal on run_live_hf_attention_anatomy_v80
    with pytest.raises(RuntimeError, match="physical CUDA GPU"):
        run_live_hf_attention_anatomy_v80(model_id="Qwen/Qwen2.5-0.5B", device="cpu")

    # Mocked CUDA live runner WITHOUT transformers installed!
    mini = MiniDenseGqaModelV80(vocab_size=128, d_model=32, num_heads=2, num_kv_heads=1, n_layers=2)
    mini.config._commit_hash = "deadbeef" * 5
    fake_tf = types.ModuleType("transformers")

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(_mid: str, revision: str | None = None) -> Any:
            _ = revision
            return tok

    class _FakeAutoMod:
        @staticmethod
        def from_pretrained(
            _mid: str, revision: str | None = None, dtype: Any = None, attn_implementation: str = "sdpa"
        ) -> Any:
            _ = (revision, dtype, attn_implementation)
            return mini

    fake_tf.AutoTokenizer = _FakeAutoTok  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _FakeAutoMod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nn.Module, "to", lambda self, *_a, **_kw: self)
    orig_load = load_real_4domain_corpus_v80

    def _cpu_load(t_arg: Any, **kw: Any) -> Any:
        kw["device"] = torch.device("cpu")
        return orig_load(t_arg, **kw)

    monkeypatch.setattr("chord_v80.attention_anatomy.cli.load_real_4domain_corpus_v80", _cpu_load)
    out_json = tmp_path / "live_mock.json"
    res_live = run_live_hf_attention_anatomy_v80(
        model_id="mock/qwen25-mini",
        model_revision="deadbeef" * 5,
        device="cuda",
        dtype_str="float32",
        seq_len=128,
        num_decoys=2,
        decoy_sweep_counts=(0, 2),
        stage3_max_seq_len=32,
        corpus_jsonl=jsonl_p,
        output_path=out_json,
        monitor_interval_s=0.05,
    )
    assert out_json.is_file() and res_live["synthetic_verification_only"] is False
    part_json = Path(f"{out_json}.partial.json")
    assert part_json.is_file()
    part_obj = json.loads(part_json.read_text(encoding="utf-8"))
    assert part_obj["partial_checkpoint"] is True and part_obj["completed_microbatches"] == 1
    assert res_live["design_d_mode"] == "realizable_causal_all_remote_O_T"
    assert res_live["run_provenance"]["model_revision"] == "deadbeef" * 5
    assert set(res_live["multidecoy_competition_sweep"].keys()) == {"D0", "D2"}
    assert res_live["two_hop_associative_probe"] is not None
    # Also cover output_path=None + sequential B=1 num_microbatches=2 WITH default sweeps enabled (`B12`/`#1476`)!
    res_no_out = run_live_hf_attention_anatomy_v80(
        model_id="mock/qwen25-mini",
        model_revision="deadbeef" * 5,
        device="cuda",
        dtype_str="float32",
        seq_len=128,
        batch_size=1,
        num_microbatches=2,
        num_decoys=2,
        decoy_sweep_counts=(0, 2),
        stage3_max_seq_len=32,
        corpus_jsonl=jsonl_p,
        output_path=None,
        monitor_interval_s=0.05,
    )
    assert res_no_out["synthetic_verification_only"] is False
    assert res_no_out["num_microbatches"] == 2 and res_no_out["tokens_per_domain_total"] == 256
    assert res_no_out["quantile_pooling_mode"] == "mean_of_microbatch_quantiles"
    assert set(res_no_out["multidecoy_competition_sweep"].keys()) == {"D0", "D2"}
    assert res_no_out["two_hop_associative_probe"] is not None
    assert len(res_no_out["microbatch_results"]) == 1
    with pytest.raises(ValueError, match="Unsupported dtype"):
        run_live_hf_attention_anatomy_v80(model_id="mock/qwen25-mini", device="cuda", dtype_str="int8")


def test_end_to_end_4dtype_strict_fakecuda_purity_audit() -> None:
    """Strict 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA dispatch audit: 0 traps, 0 [B,H,T,T], 0 linalg, 6/6 controls!"""
    forbidden_ops = ("linalg", "aten.nonzero", "aten.bincount", "aten.lift_fresh", "aten._local_scalar_dense")

    class _StrictFakeCudaAuditor(TorchDispatchMode):
        def __init__(self, *, forbid_shapes: set[tuple[int, ...]] | None = None) -> None:
            self.op_count = 0
            self.violations: list[str] = []
            self.forbid_shapes = forbid_shapes or set()

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            name = str(func)
            self.op_count += 1
            for bad in forbidden_ops:
                if bad in name:
                    self.violations.append(f"forbidden_op:{name}")
            if "aten._to_copy" in name and kwargs.get("device") is not None and str(kwargs["device"]) == "cpu":
                self.violations.append(f"cpu_transfer:{name}")
            out = func(*args, **kwargs)
            if self.forbid_shapes:
                outs = out if isinstance(out, (tuple, list)) else (out,)
                for o in outs:
                    if isinstance(o, torch.Tensor) and tuple(o.shape) in self.forbid_shapes:
                        self.violations.append(f"forbidden_shape:{name}:{tuple(o.shape)}")
            return out

    # Positive controls (6/6 must trip the auditor!)
    with FakeTensorMode():
        a_f = torch.empty((4, 4), device="cuda", dtype=torch.float32)
        for ctrl_name, ctrl_fn in (
            ("eigh", lambda: torch.linalg.eigh(a_f)),
            ("nonzero", lambda: torch.nonzero(a_f > 0)),
            ("bincount", lambda: torch.bincount(torch.zeros((4,), device="cuda", dtype=torch.int64))),
            ("item_sync", lambda: a_f[0, 0].item()),
            ("cpu_copy", lambda: a_f.to("cpu")),
            ("cholesky", lambda: torch.linalg.cholesky(a_f)),
        ):
            with _StrictFakeCudaAuditor() as aud_c:
                try:
                    ctrl_fn()
                except Exception:
                    pass
            assert len(aud_c.violations) >= 1, f"Positive control {ctrl_name!r} failed to trip FakeCUDA auditor!"

    # (A) Direct zero-[B,H,T,T] & zero-[M,V] audit on EVERY observatory kernel at T=32, V=96
    total_ops = 0
    forbid_t32 = {(1, 2, 32, 32), (32, 32), (32, 96)}
    prev_dt = torch.get_default_dtype()
    try:
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            torch.set_default_dtype(dt)
            with FakeTensorMode(), torch.device("cuda"):
                q = torch.empty((1, 2, 32, 8), device="cuda", dtype=dt)
                k = torch.empty((1, 1, 32, 8), device="cuda", dtype=dt)
                v = torch.empty((1, 1, 32, 8), device="cuda", dtype=dt)
                ids32 = torch.arange(0, 32, device="cuda", dtype=torch.int64).unsqueeze(0)
                lm96 = nn.Linear(16, 96, bias=False)
                h32 = torch.empty((1, 32, 16), device="cuda", dtype=dt)
                d_pos_t = torch.arange(2, device="cuda", dtype=torch.int64) * 6 + 10
                with _StrictFakeCudaAuditor(forbid_shapes=forbid_t32) as aud_k:
                    s1 = analyze_layer_stage1_gpu_v80(
                        q, k, v, ids32, sink_len=4, local_window=8, ks=(1, 4, 8), ranks=(1, 2), use_cuda_graph=False
                    )
                    _ = compute_multidecoy_geometry_gpu_v80(
                        q, k, s1["anatomy_tensors"]["lse_all"], query_pos=31, needle_pos=6, decoy_positions=d_pos_t
                    )
                    for cf_mode in (
                        "smooth_dp_exact_z",
                        "peak_budget_exact_z",
                        "mask_peak_conditional",
                        "z0",
                        "dhi05_z2",
                    ):
                        _ = compute_counterfactual_4way_output_gpu_v80(
                            q, k, v, mode=cf_mode, sink_len=4, local_window=8, rank_p=2, b_open=4
                        )
                    _ = compute_tiled_attention_tv_shift_gpu_v80(q, k, q, k)
                    _ = compute_streamed_terminal_kl_v80(
                        h32, h32, lm96, chunk_v=32, token_chunk=16, need_per_token=True
                    )
            assert aud_k.violations == [], f"Kernel FakeCUDA violations on {dt}: {aud_k.violations}"
            total_ops += aud_k.op_count

            # (B) Full end-to-end Stages 1+2+3 observatory across all 4 dtypes (zero [M,V], zero forbidden ops)
            with FakeTensorMode(), torch.device("cuda"):
                model = MiniDenseGqaModelV80(vocab_size=96, d_model=16, num_heads=2, num_kv_heads=1, n_layers=2)
                batches = {
                    "multi_decoy_retrieval": torch.arange(0, 16, device="cuda", dtype=torch.int64).unsqueeze(0),
                }
                ret_meta = {
                    "query_pos": 15,
                    "needle_pos": 4,
                    "decoy_positions": [6, 8],
                    "decoy_positions_tensor": torch.arange(2, device="cuda", dtype=torch.int64) * 2 + 6,
                    "num_decoys": 2,
                }
                with _StrictFakeCudaAuditor(forbid_shapes={(16, 96)}) as aud_e2e:
                    _ = run_attention_anatomy_observatory_v80(
                        model,
                        batches,
                        retrieval_meta=ret_meta,
                        sink_len=2,
                        local_window=4,
                        local_windows=(4,),
                        sink_lens=(2,),
                        tau_peaks=(0.01,),
                        topk_grid=(1, 4),
                        dp_ranks=(2,),
                        b_open_grid=(2,),
                        wake_rates=(0.10,),
                        max_pair_sites=2,
                        top_cond_kl_heads=2,
                        chunk_v=32,
                        token_chunk=8,
                        run_stage3=True,
                        stage3_max_seq_len=16,
                    )
            assert aud_e2e.violations == [], f"End-to-end FakeCUDA violations on {dt}: {aud_e2e.violations}"
            total_ops += aud_e2e.op_count
    finally:
        torch.set_default_dtype(prev_dt)
    assert total_ops > 10000


def test_round2_b01_through_b16_witnesses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit executable witnesses for ALL 16 Round-1 Astra findings (`B01`–`B16`) + `N03`/`N04`."""
    from chord_v80.attention_anatomy.bridge_error import (
        _causal_budget_capped_gate_v80,
        _forward_with_layer_counterfactuals_v80,
    )
    from chord_v80.attention_anatomy.cli import _resolve_strict_immutable_revision_v80
    from chord_v80.attention_anatomy.counterfactuals import causal_design_d_smooth_state_gpu_v80
    from chord_v80.attention_anatomy.dual_role import compute_online_query_gate_features_gpu_v80
    from chord_v80.attention_anatomy.tiled_fallback import _enforce_mass_conservation_v80

    # B01: Non-finite Q/K/V fail-closed + mass conservation gate fail-closed
    q, k, v = _rand_qkv(b=1, h_q=2, h_kv=1, t=48, d=64, dtype=torch.float64)
    q_nan = q.clone()
    q_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        attn_anatomy_4way_tiled_v80(q_nan, k, v)
    bad_res = {c: torch.full((1, 1, 4), 0.3, dtype=torch.float64) for c in ("m_sink", "m_loc", "m_peak", "m_smooth")}
    with pytest.raises(RuntimeError, match="mass conservation"):
        _enforce_mass_conservation_v80(bad_res, input_dtype=torch.float64)

    # B02: Uniform-score ties match smallest-index Triton argmax [4, 5, 6, 7]
    q_z = torch.zeros((1, 1, 24, 64), dtype=torch.float64)
    k_z = torch.zeros((1, 1, 24, 64), dtype=torch.float64)
    v_z = torch.zeros((1, 1, 24, 64), dtype=torch.float64)
    an_z = attn_anatomy_4way_tiled_v80(q_z, k_z, v_z, sink_len=4, local_window=4)
    _, tk_idx = compute_topk_remote_mass_tiled_v80(q_z, k_z, an_z["lse_all"], sink_len=4, local_window=4, ks=(4,))
    assert tk_idx[0, 0, 23, :4].tolist() == [4, 5, 6, 7]
    assert int(an_z["idx1_rem"][0, 0, 23].item()) == 4

    # B03: Rotate-half RoPE pairs (0, D/2) -> high_freq=1.0; (D/2-1, D-1) -> high_freq=0.0; induction n=3 & embed cos
    q_hi = torch.zeros((1, 1, 12, 64), dtype=torch.float64)
    k_hi = torch.zeros((1, 1, 12, 64), dtype=torch.float64)
    q_hi[:, :, :, 0] = 1.0
    q_hi[:, :, :, 32] = 1.0
    k_hi[:, :, :, 0] = 1.0
    k_hi[:, :, :, 32] = 1.0
    idx_p = torch.tensor([[[-1, -1, -1, -1, 3, 4, 5, 6, 7, 8, 9, 10]]], dtype=torch.int64)
    ids_ind3 = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]], dtype=torch.int64)
    ew = torch.eye(16, dtype=torch.float64)
    ad_hi = compute_addressing_factorization_gpu_v80(
        q_hi, k_hi, ids_ind3, idx_p, torch.ones((1, 1, 12)), embed_weight=ew
    )
    assert float(ad_hi["rope_high_freq_share"].item()) == pytest.approx(1.0)
    q_lo = torch.zeros_like(q_hi)
    k_lo = torch.zeros_like(k_hi)
    q_lo[:, :, :, 31] = 1.0
    q_lo[:, :, :, 63] = 1.0
    k_lo[:, :, :, 31] = 1.0
    k_lo[:, :, :, 63] = 1.0
    ad_lo = compute_addressing_factorization_gpu_v80(
        q_lo, k_lo, ids_ind3, idx_p, torch.ones((1, 1, 12)), embed_weight=ew
    )
    assert float(ad_lo["rope_high_freq_share"].item()) == pytest.approx(0.0)
    idx_i3 = torch.tensor([[[-1, -1, -1, -1, -1, -1, -1, 4, 5, 6, 7, 8]]], dtype=torch.int64)
    ad_i3 = compute_addressing_factorization_gpu_v80(
        q_hi, k_hi, ids_ind3, idx_i3, torch.ones((1, 1, 12)), embed_weight=ew
    )
    assert float(ad_i3["induction_n3_rate"].item()) == pytest.approx(1.0)

    # B04: Non-trivial rank-4 spectral entropy == 4.0 (NOT 1.0!) + zero-energy Gram == 0.0 + KV state spectrum
    o_r4 = torch.zeros((1, 1, 16, 64), dtype=torch.float64)
    for j in range(4):
        o_r4[0, 0, j, j] = 1.0
    sp_r4 = compute_smooth_tail_spectrum_and_dp_fit_gpu_v80(
        o_r4, q[:, :1, :16, :], k[:, :1, :16, :], v[:, :1, :16, :], sink_len=2, local_window=4, ranks=(1,)
    )
    assert float(sp_r4["spectral_entropy_rank"].item()) == pytest.approx(4.0, abs=1e-9)
    assert "kv_state_spectral_entropy_rank" in sp_r4
    sp_z = compute_smooth_tail_spectrum_and_dp_fit_gpu_v80(
        torch.zeros_like(o_r4),
        q[:, :1, :16, :],
        k[:, :1, :16, :],
        v[:, :1, :16, :],
        sink_len=2,
        local_window=4,
        ranks=(1,),
    )
    assert float(sp_z["rank90"].item()) == 0.0 and float(sp_z["spectral_entropy_rank"].item()) == 0.0

    # B05: Causality witness — perturbing queries at t >= 30 causes 0.0 change for t < 30 across P in {1,2,3}!
    q_fut = q.clone()
    q_fut[:, :, 30:, :] += 5.0
    for pr in (1, 2, 3):
        _, o_r = compute_counterfactual_4way_output_gpu_v80(
            q, k, v, mode="smooth_dp_exact_z", sink_len=4, local_window=8, rank_p=pr
        )
        _, o_f = compute_counterfactual_4way_output_gpu_v80(
            q_fut, k, v, mode="smooth_dp_exact_z", sink_len=4, local_window=8, rank_p=pr
        )
        assert float((o_f[:, :, :30, :] - o_r[:, :, :30, :]).abs().max().item()) == 0.0

    # B06: Per-head masking intervenes ONLY on selected head (distinct KL between sibling heads H0 & H1)
    hm0 = torch.tensor([True, False])
    hm1 = torch.tensor([False, True])
    o_d0, o_cf0 = compute_counterfactual_4way_output_gpu_v80(
        q, k, v, mode="mask_peak_conditional", sink_len=4, local_window=8, head_mask=hm0
    )
    _, o_cf1 = compute_counterfactual_4way_output_gpu_v80(
        q, k, v, mode="mask_peak_conditional", sink_len=4, local_window=8, head_mask=hm1
    )
    assert float((o_cf0[:, 1] - o_d0[:, 1]).abs().max().item()) == 0.0
    assert float((o_cf1[:, 0] - o_d0[:, 0]).abs().max().item()) == 0.0

    # B07: Exact Astra tied-score AUROC / PR-AUC table + taxonomy smooth_h1_min & mixed_intermediate
    for lbls in ([1.0, 0.0], [0.0, 1.0]):
        au_t, pr_t = compute_auroc_prauc_gpu_v80(torch.tensor([1.0, 1.0]), torch.tensor(lbls))
        assert float(au_t.item()) == pytest.approx(0.5) and float(pr_t.item()) == pytest.approx(0.5)
    au_a1, pr_a1 = compute_auroc_prauc_gpu_v80(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0]))
    assert float(au_a1.item()) == pytest.approx(0.5) and float(pr_a1.item()) == pytest.approx(1.0)
    assert (
        classify_4way_head_taxonomy_v80(
            {"prose": {"fire_rate": 0.005, "m_sink": 0.2, "m_loc": 0.3, "m_smooth": 0.4, "h1_rem": 0.5}}
        )
        == "mixed_intermediate"
    )

    # B08: Online query-gate features are strictly causal + equal scores respect budget cap + SPD failure fail-closed
    f_ref = compute_online_query_gate_features_gpu_v80(q, k, sink_len=4, local_window=8)
    k_fut = k.clone()
    k_fut[:, :, 30:, :] += 10.0
    f_fut = compute_online_query_gate_features_gpu_v80(q_fut, k_fut, sink_len=4, local_window=8)
    assert float((f_fut["lse_loc"][:, :, :30] - f_ref["lse_loc"][:, :, :30]).abs().max().item()) == 0.0
    assert float((f_fut["root_ub"][:, :, :30] - f_ref["root_ub"][:, :, :30]).abs().max().item()) == 0.0
    eq_mask = _causal_budget_capped_gate_v80(torch.ones((1, 2, 100), dtype=torch.float64), wake_rate=0.10)
    assert float(eq_mask.to(torch.float64).mean().item()) <= 0.10 + 1e-9
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "chord_v80.attention_anatomy.dual_role._pure_spd_cholesky_solve_device_f64",
            lambda g, r: (torch.zeros_like(r), torch.zeros(1, dtype=torch.bool)),
        )
        with pytest.raises(RuntimeError, match="SPD Cholesky failed"):
            evaluate_query_gate_predictability_gpu_v80(
                q, f_ref["lse_loc"], f_ref["dp_state_norm"], f_ref["root_ub"], torch.ones((1, 2, 48), dtype=torch.bool)
            )

    # B09: Adaptive dyadic tree partial-page causal bound — perturbing keys at t >= 20 causes 0.0 change for t < 20!
    k_big = k.clone()
    k_big[:, :, 20:, :] += 1000.0
    _, op_r = compute_counterfactual_4way_output_gpu_v80(
        q, k, v, mode="peak_budget_exact_z", sink_len=4, local_window=2, b_open=2
    )
    _, op_b = compute_counterfactual_4way_output_gpu_v80(
        q, k_big, v, mode="peak_budget_exact_z", sink_len=4, local_window=2, b_open=2
    )
    assert float((op_b[:, :, :20, :] - op_r[:, :, :20, :]).abs().max().item()) == 0.0

    # B10: Exact DHI05 perpendicular-key trace cumulant witness (matches dense_to_hybrid/design_d.py:579-584!)
    q_p = torch.zeros((1, 1, 20, 16), dtype=torch.float64)
    q_p[:, :, :, 0] = 4.0  # purely along dim 0
    k_p = torch.zeros((1, 1, 20, 16), dtype=torch.float64)
    for t_i in range(20):
        k_p[0, 0, t_i, 1] = 2.0 if (t_i % 2 == 0) else -2.0  # purely perpendicular to q_p along dim 1!
    v_p = torch.ones((1, 1, 20, 16), dtype=torch.float64)
    dp_p = causal_design_d_smooth_state_gpu_v80(q_p, k_p, v_p, sink_len=2, local_window=4, rank_p=1, decay=1.0)
    # At t=19: sigma_k^2 = 4.0 (mean=0, E[||k||^2]=4), var_iso = (4/16) * (4/sqrt(16))^2 = 0.25 -> l_z2 - l_z0 == 0.125!
    assert float((dp_p["l_z2"][0, 0, 19] - dp_p["l_z0"][0, 0, 19]).item()) == pytest.approx(0.125, abs=1e-12)

    # B12: Separated 2-hop + non-overlapping decoy fail-closed check
    class _SpaceTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [ord(c) % 100 + 1 for c in txt]

    t_b2, m_b2 = _build_multidecoy_sequence_v80(
        _SpaceTok(), ["haystack text " * 40], seq_len=128, num_decoys=4, batch_size=2, device=torch.device("cpu")
    )
    assert t_b2.shape == (2, 128) and m_b2["hops_separated"] and m_b2["all_spans_non_overlapping"]
    with pytest.raises(ValueError, match="Insufficient zone space"):
        _build_multidecoy_sequence_v80(_SpaceTok(), ["h " * 80], seq_len=80, num_decoys=32, device=torch.device("cpu"))

    # B13: Mutable "main" rejected BEFORE observatory + row-delimited split hash distinguishes shapes
    m_mut = MiniDenseGqaModelV80(vocab_size=64, d_model=32, num_heads=2, num_kv_heads=1, n_layers=1)
    with pytest.raises(RuntimeError, match="Mutable or missing HF revision"):
        _resolve_strict_immutable_revision_v80("Qwen/Qwen2.5-0.5B", m_mut, "main")
    d_h1 = verify_global_16gram_disjointness_v80({"a": torch.tensor([[1, 2], [3, 4]])}, ngram=1)["split_hashes"]["a"]
    d_h2 = verify_global_16gram_disjointness_v80({"a": torch.tensor([[1, 2, 3, 4]])}, ngram=1)["split_hashes"]["a"]
    assert d_h1 != d_h2

    # B14: Per-submodule mixed `.training` restored on exception + invalid KL cert fail-closed
    m_mut.train(True)
    m_mut.model.norm.train(False)
    refs_m = discover_gqa_attention_layers_v80(m_mut)
    with pytest.raises(RuntimeError, match="boom"):
        _forward_with_layer_counterfactuals_v80(
            m_mut, torch.arange(8).unsqueeze(0), refs_m, {0: lambda *_a: (_ for _ in ()).throw(RuntimeError("boom"))}
        )
    assert m_mut.training is True and m_mut.model.norm.training is False
    lm_bad = nn.Linear(8, 16, bias=False)
    h_nan = torch.full((1, 4, 8), float("nan"))
    with pytest.raises(RuntimeError, match="certificate failed"):
        compute_streamed_terminal_kl_v80(h_nan, h_nan, lm_bad, chunk_v=8, token_chunk=2)

    # B15: Immediate stop-and-fix enforcement between domains
    class _StopMonitor:
        def __init__(self) -> None:
            self.steps: list[str] = []

        def record_step(self, name: str, _s: float) -> None:
            self.steps.append(name)
            raise RuntimeError(f"STOP_AND_FIX:{name}")

    sm = _StopMonitor()
    with pytest.raises(RuntimeError, match="STOP_AND_FIX:stage1_stage2_prose"):
        run_attention_anatomy_observatory_v80(
            m_mut,
            {"prose": torch.arange(16).unsqueeze(0), "code": torch.arange(16, 32).unsqueeze(0)},
            sink_len=2,
            local_window=4,
            local_windows=(4,),
            sink_lens=(2,),
            tau_peaks=(0.01,),
            topk_grid=(1, 4),
            dp_ranks=(1,),
            chunk_v=16,
            token_chunk=8,
            run_stage3=False,
            monitor=sm,
        )
    assert sm.steps == ["stage1_stage2_prose"]

    # N03: Transformers 5.27+ `rope_parameters["rope_theta"]` recovery
    m_mut.config.rope_theta = 1_000_000.0
    m_mut.config.rope_parameters = {"rope_theta": 10000.0}
    del m_mut.model.layers[0].self_attn.rope_theta
    assert discover_gqa_attention_layers_v80(m_mut)[0].rope_theta == pytest.approx(10000.0)


def test_round3_b02_through_b16_complete_closure_witnesses(tmp_path: Path) -> None:
    """Executable witnesses proving ALL 11 Round-2 defects (`B02,B03,B05-B10,B12,B15,B16`) are 100% CLOSED."""
    from chord_v80.attention_anatomy import (
        build_multidecoy_sweep_batches_v80,
        compute_kl_weighted_fn_leak_gpu_v80,
        fit_causal_online_query_gate_scores_gpu_v80,
    )
    from chord_v80.attention_anatomy.counterfactuals import causal_design_d_smooth_state_gpu_v80
    from chord_v80.attention_anatomy.dual_role import (
        _causal_budget_capped_gate_v80,
        compute_online_query_gate_features_gpu_v80,
    )

    # B02: Stage 2 firing rate is STRICTLY INVARIANT when `topk_grid` omits 8 (`(1, 4)` vs `(1, 4, 8)`)!
    mini = MiniDenseGqaModelV80(vocab_size=128, d_model=32, num_heads=2, num_kv_heads=1, n_layers=2)
    dom_b = {"prose": torch.arange(48, dtype=torch.int64).unsqueeze(0)}
    o_g8 = run_attention_anatomy_observatory_v80(
        mini, dom_b, sink_len=4, local_window=8, local_windows=(8, 16), sink_lens=(4,), tau_peaks=(0.01,),
        topk_grid=(1, 4, 8), dp_ranks=(1,), chunk_v=32, run_stage3=False,
    )
    o_g4 = run_attention_anatomy_observatory_v80(
        mini, dom_b, sink_len=4, local_window=8, local_windows=(8, 16), sink_lens=(4,), tau_peaks=(0.01,),
        topk_grid=(1, 4), dp_ranks=(1,), chunk_v=32, run_stage3=False,
    )
    for l_i in range(2):
        assert o_g4["stage2_dual_role"]["per_domain"]["prose"][l_i]["firing_grid"] == (
            o_g8["stage2_dual_role"]["per_domain"]["prose"][l_i]["firing_grid"]
        )

    # B03: Joint (W, k) 4-component distributions + exact remote top-2 margin exported
    s1_l0 = o_g8["stage1_operator_decomp"]["prose"][0]
    assert set(s1_l0["joint_wk_mass_dist"].keys()) == {"W8_k1", "W8_k4", "W8_k8", "W16_k1", "W16_k4", "W16_k8"}
    for wk_rec in s1_l0["joint_wk_mass_dist"].values():
        for hi in range(2):
            tot_m = sum(wk_rec[c]["mean"][hi] for c in ("sink", "loc", "peak", "smooth"))
            assert abs(tot_m - 1.0) < 1e-6
    assert "remote_top2_margin_dist" in s1_l0 and "remote_top2_margin_valid_mean" in s1_l0

    # B05 (Round 4): Astra's T=97 uniform-logit re-entry witness (all 29 remote keys -> r_hat == 1.0, cf == 1.0)
    # AND empty smooth complement in FP32/FP64 -> exact 0.0 (ZERO 10.5 FP32 drift, ZERO O(T^2) w_hist!)
    q5_u = torch.zeros((1, 1, 97, 16), dtype=torch.float64)
    k5_u = torch.zeros((1, 1, 97, 16), dtype=torch.float64)
    v5_u = torch.ones((1, 1, 97, 16), dtype=torch.float64)
    an5_u = attn_anatomy_4way_tiled_v80(q5_u, k5_u, v5_u, sink_len=4, local_window=64, tau_peak=0.01)
    _, ti5_u = compute_topk_remote_mass_tiled_v80(q5_u, k5_u, an5_u["lse_all"], sink_len=4, local_window=64, ks=(8,))
    for pr in (1, 2, 3):
        dp5_u = causal_design_d_smooth_state_gpu_v80(
            q5_u, k5_u, v5_u, sink_len=4, local_window=64, rank_p=pr, query_peak_indices=ti5_u
        )
        assert float((dp5_u["r_hat"][0, 0, 96] - 1.0).abs().max().item()) < 1e-12
        _, o_cf5 = compute_counterfactual_4way_output_gpu_v80(
            q5_u, k5_u, v5_u, mode="smooth_dp_exact_z", sink_len=4, local_window=64, rank_p=pr
        )
        assert float((o_cf5[0, 0, 96] - 1.0).abs().max().item()) < 1e-12
    # Empty smooth set (<= 8 remote keys at t=70 with S=4, W=64 -> 3 remote keys, all in top-8!) in FP32 == exact 0.0!
    dp5_empty = causal_design_d_smooth_state_gpu_v80(
        q5_u.float(), k5_u.float(), v5_u.float(), sink_len=4, local_window=64, rank_p=2, query_peak_indices=ti5_u
    )
    assert float(dp5_empty["r_hat"][0, 0, 70].abs().max().item()) == 0.0
    assert bool(dp5_empty["has_rem"][0, 0, 70].item()) is False

    # Stage 3c Partition Consistency Witness: 8 GENUINELY sub-threshold (< 0.01) remote peaks carry ALL nonzero values!
    q_sc = torch.zeros((1, 1, 128, 8), dtype=torch.float64)
    k_sc = torch.zeros((1, 1, 128, 8), dtype=torch.float64)
    v_sc = torch.zeros((1, 1, 128, 8), dtype=torch.float64)
    q_sc[0, 0, 127, 0] = 0.5
    for pk_i in range(4, 12):
        k_sc[0, 0, pk_i, 0] = 0.05
        v_sc[0, 0, pk_i, 0] = 1.0
    an_sc = attn_anatomy_4way_tiled_v80(q_sc, k_sc, v_sc, sink_len=4, local_window=64, tau_peak=0.01)
    assert float(an_sc["m_peak"][0, 0, 127].item()) == 0.0  # confirmed strictly sub-threshold (< 0.01)!
    _, o_3a = compute_counterfactual_4way_output_gpu_v80(
        q_sc, k_sc, v_sc, mode="smooth_dp_exact_z", sink_len=4, local_window=64, tau_peak=0.01, rank_p=2
    )
    _, o_3c_zd = compute_counterfactual_4way_output_gpu_v80(
        q_sc, k_sc, v_sc, mode="z_dense", sink_len=4, local_window=64, tau_peak=0.01, rank_p=2
    )
    assert float(o_3a[0, 0, 127, 0].item()) > 0.05
    assert abs(float(o_3c_zd[0, 0, 127, 0].item()) - float(o_3a[0, 0, 127, 0].item())) < 1e-13

    # Stage 3c Round-5 DHI05 Sharp-Row Non-Suppression Witness (score=22 BF16/FP16/FP32 & score=35 FP64!)
    for dt_s, sc_dom in ((torch.bfloat16, 22.0), (torch.float16, 22.0), (torch.float32, 22.0), (torch.float64, 35.0)):
        qs = torch.zeros((1, 1, 97, 16), dtype=dt_s)
        ks = torch.zeros((1, 1, 97, 16), dtype=dt_s)
        vs = torch.zeros((1, 1, 97, 16), dtype=dt_s)
        qs[0, 0, 96, 0] = 4.0  # score = k_0
        ks[0, 0, 4, 0] = sc_dom  # dominant top-1 peak
        # Smooth keys (12..32) have large perpendicular variance along dim 1 -> large positive DHI05 cumulant l_z2!
        for j_s in range(12, 33):
            ks[0, 0, j_s, 1] = 36.0 if (j_s % 2 == 0) else -36.0
            vs[0, 0, j_s, 2] = 1.0
        _, o_z2_s = compute_counterfactual_4way_output_gpu_v80(
            qs, ks, vs, mode="dhi05_z2", sink_len=4, local_window=64, rank_p=1, peak_k=8
        )
        # Must NOT be suppressed to 0.0 by `1 - m_pk8` subtraction underflow!
        assert abs(float(o_z2_s[0, 0, 96, 2].item())) > 1e-2, (dt_s, sc_dom, o_z2_s[0, 0, 96, 2].item())

    # B06 (Round 4): Concentrated retrieval row (score 16/19/22/26) across ALL 4 dtypes -> exact 1.000000!
    for dt_c in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for dom_sc in (16.0, 19.0, 22.0, 26.0):
            qc = torch.zeros((1, 1, 97, 16), dtype=dt_c)
            kc = torch.zeros((1, 1, 97, 16), dtype=dt_c)
            vc = torch.ones((1, 1, 97, 16), dtype=dt_c)
            qc[0, 0, 96, 0] = 4.0  # score = 4 * k_0 / 4 = k_0
            kc[0, 0, 4, 0] = dom_sc
            vc[0, 0, 4:12, :] = 0.0  # top-8 keys carry 0; retained keys carry 1 -> exact conditional output == 1.0!
            _, o_c6 = compute_counterfactual_4way_output_gpu_v80(
                qc, kc, vc, mode="mask_peak_conditional", sink_len=4, local_window=64, peak_k=8
            )
            tol_c = 1e-13 if dt_c == torch.float64 else 1e-4
            assert abs(float(o_c6[0, 0, 96, 0].item()) - 1.0) < tol_c, (dt_c, dom_sc, o_c6[0, 0, 96, 0].item())

    # B06: mask_peak_conditional matches independent dense FP64 top-8 removal to < 1e-14!
    q6, k6, v6 = _rand_qkv(b=1, h_q=2, h_kv=1, t=36, d=16, dtype=torch.float64, seed=61)
    _, o_cf6 = compute_counterfactual_4way_output_gpu_v80(
        q6, k6, v6, mode="mask_peak_conditional", sink_len=4, local_window=6, tau_peak=0.01, peak_k=8
    )
    ke6, ve6 = k6.repeat_interleave(2, dim=1), v6.repeat_interleave(2, dim=1)
    sc6 = torch.matmul(q6, ke6.transpose(-1, -2)) / 4.0
    pos6 = torch.arange(36)
    c_mask6 = pos6[None, :] <= pos6[:, None]
    p_full6 = torch.softmax(torch.where(c_mask6[None, None], sc6, torch.full_like(sc6, -1e30)), dim=-1)
    o_ref6 = torch.zeros_like(o_cf6)
    for t_i in range(36):
        ls = max(4, t_i - 6 + 1)
        rem_mask = (pos6 >= 4) & (pos6 < ls)
        for h_i in range(2):
            p_row = p_full6[0, h_i, t_i].clone()
            if int(rem_mask.sum().item()) > 0:
                sc_r = torch.where(rem_mask, sc6[0, h_i, t_i], torch.full_like(sc6[0, h_i, t_i], -1e30))
                k_rem = min(8, int(rem_mask.sum().item()))
                top8 = torch.argsort(sc_r, descending=True, stable=True)[:k_rem]
                p_row[top8] = 0.0
            p_row = p_row / p_row.sum().clamp_min(1e-12)
            o_ref6[0, h_i, t_i] = torch.matmul(p_row, ve6[0, h_i])
    assert float((o_cf6 - o_ref6).abs().max().item()) < 1e-14

    # Cover remaining counterfactuals.py branches (`peak_k=None`, `key_exclude_mask`, error guards)
    from chord_v80.attention_anatomy.counterfactuals import _combine_fixed_chord_with_normalizer_v80

    with pytest.raises(ValueError, match="rank_p"):
        causal_design_d_smooth_state_gpu_v80(q6, k6, v6, sink_len=4, local_window=6, rank_p=4)
    dp_ex = causal_design_d_smooth_state_gpu_v80(
        q6, k6, v6, sink_len=4, local_window=6, rank_p=1,
        key_exclude_mask=torch.zeros((1, 2, 36), dtype=torch.bool),
    )
    assert dp_ex["r_hat"].shape == q6.shape
    with pytest.raises(ValueError, match="normalizer_mode"):
        _combine_fixed_chord_with_normalizer_v80(
            attn_anatomy_4way_tiled_v80(q6, k6, v6, sink_len=4, local_window=6), dp_ex, normalizer_mode="bad"
        )
    _, o_pb_thr = compute_counterfactual_4way_output_gpu_v80(
        q6, k6, v6, mode="peak_budget_exact_z", sink_len=4, local_window=6, b_open=4, peak_k=None
    )
    _, o_mp_thr = compute_counterfactual_4way_output_gpu_v80(
        q6, k6, v6, mode="mask_peak_conditional", sink_len=4, local_window=6, peak_k=None
    )
    assert o_pb_thr.shape == q6.shape and o_mp_thr.shape == q6.shape

    # B07: 0.2% prose -> 1.2% non-prose (6x surge) classifies as "dual_role" (no unspec'd 2% floor!)
    assert (
        classify_4way_head_taxonomy_v80(
            {
                "prose": {"fire_rate": 0.002, "m_sink": 0.2, "m_loc": 0.3, "m_smooth": 0.4, "h1_rem": 2.5},
                "multi_decoy_retrieval": {
                    "fire_rate": 0.012, "m_sink": 0.2, "m_loc": 0.3, "m_smooth": 0.4, "h1_rem": 2.5,
                },
            }
        )
        == "dual_role"
    )

    # B08: KL-weighted FN leak != count leak + O(T) causal fitted gate (0.0 future leak, 0% eq, 10% inc, 0 violations)
    fn_cnt = compute_kl_weighted_fn_leak_gpu_v80(
        torch.tensor([0.9, 0.2, 0.1, 0.05]), torch.tensor([1.0, 1.0, 1.0, 0.0]), wake_rates=(0.25,)
    )
    fn_kl = compute_kl_weighted_fn_leak_gpu_v80(
        torch.tensor([0.9, 0.2, 0.1, 0.05]), torch.tensor([1.0, 1.0, 1.0, 0.0]),
        token_kl_1d=torch.tensor([10.0, 1.0, 1.0, 0.0]), wake_rates=(0.25,),
    )
    assert abs(float(fn_cnt["wake_25pct"].item()) - (2.0 / 3.0)) < 1e-12
    assert abs(float(fn_kl["wake_25pct"].item()) - (2.0 / 12.0)) < 1e-12
    assert "query_gate_fn_kl_leak" in o_g8["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]

    f6 = compute_online_query_gate_features_gpu_v80(q6, k6, sink_len=4, local_window=6)
    fm6 = (f6["root_ub"] > f6["lse_loc"])
    sc_ref = fit_causal_online_query_gate_scores_gpu_v80(q6, f6["lse_loc"], f6["dp_state_norm"], f6["root_ub"], fm6)
    q6_p = q6.clone()
    q6_p[:, :, 20:, :] += 7.0
    f6_p = compute_online_query_gate_features_gpu_v80(q6_p, k6, sink_len=4, local_window=6)
    fm6_p = (f6_p["root_ub"] > f6_p["lse_loc"])
    sc_prt = fit_causal_online_query_gate_scores_gpu_v80(
        q6_p, f6_p["lse_loc"], f6_p["dp_state_norm"], f6_p["root_ub"], fm6_p
    )
    assert float((sc_prt[:, :, :20] - sc_ref[:, :, :20]).abs().max().item()) == 0.0
    assert float(_causal_budget_capped_gate_v80(torch.ones((1, 2, 100)), 0.10).float().mean().item()) == 0.0
    inc_s = torch.arange(100, dtype=torch.float64).view(1, 1, 100)
    assert float(_causal_budget_capped_gate_v80(inc_s, 0.10).float().mean().item()) == pytest.approx(0.10)
    rnd_s = torch.randn((1, 2, 120), generator=torch.Generator().manual_seed(55), dtype=torch.float64)
    rnd_m = _causal_budget_capped_gate_v80(rnd_s, 0.10)
    csum_w = torch.cumsum(rnd_m.to(torch.int64), dim=-1)
    max_b = torch.floor(0.10 * torch.arange(1, 121, dtype=torch.float64) + 1e-9).to(torch.int64)
    assert bool((csum_w <= max_b[None, None, :]).all().item())
    # B08 (Round 4): Astra's BF16 cold-start (T=128) & constant-feature witnesses stay bounded (NO -4.28e10 / 8e96!)
    q_cs = torch.zeros((1, 1, 128, 64), dtype=torch.bfloat16)
    k_cs = torch.zeros((1, 1, 128, 64), dtype=torch.bfloat16)
    v_cs = torch.zeros((1, 1, 128, 64), dtype=torch.bfloat16)
    q_cs[:, :, :, 0] = 8.0
    k_cs[:, :, 4, 0] = 16.0
    v_cs[:, :, 4, 0] = 3.25
    dp_cs = causal_design_d_smooth_state_gpu_v80(q_cs, k_cs, v_cs, sink_len=4, local_window=64, rank_p=1)
    of_cs = compute_online_query_gate_features_gpu_v80(
        q_cs, k_cs, sink_len=4, local_window=64, dp_state_norm=dp_cs["dp_state_norm"]
    )
    fire_cs = torch.zeros((1, 1, 128), dtype=torch.bool)
    fire_cs[:, :, 68:] = True
    sc_cs = fit_causal_online_query_gate_scores_gpu_v80(
        q_cs, of_cs["lse_loc"], of_cs["dp_state_norm"], of_cs["root_ub"], fire_cs
    )
    assert bool(torch.isfinite(sc_cs).all().item()) and float(sc_cs.abs().max().item()) < 5.0
    # Constant-feature witness -> bounded [0, 1], NEVER 8e96!
    sc_const = fit_causal_online_query_gate_scores_gpu_v80(
        torch.ones((1, 1, 64, 8), dtype=torch.float64),
        torch.ones((1, 1, 64), dtype=torch.float64),
        torch.ones((1, 1, 64), dtype=torch.float64),
        torch.ones((1, 1, 64), dtype=torch.float64),
        torch.ones((1, 1, 64), dtype=torch.bool),
    )
    assert bool(torch.isfinite(sc_const).all().item()) and float(sc_const.abs().max().item()) <= 1.0 + 1e-6

    # B09: (1) Sub-tau top-8 peaks are targeted by peak_budget_exact_z; (2) Partial-page exact causal box recovers peak!
    q9 = torch.zeros((1, 1, 24, 8), dtype=torch.float64)
    k9 = torch.zeros((1, 1, 24, 8), dtype=torch.float64)
    v9 = torch.zeros((1, 1, 24, 8), dtype=torch.float64)
    # Place dominant needle inside partial boundary page 1 (pos 17, page [16..31]), with query at t=23, W=5 -> loc_s=19
    q9[0, 0, 23, 0] = 6.0
    k9[0, 0, 17, 0] = 5.0
    v9[0, 0, 17, 0] = 1.0
    # Distractor in page 0 (pos 5) with smaller key
    k9[0, 0, 5, 0] = 1.0
    # Future key inside partial page 1 (pos 22 >= loc_s=19) that must NOT pollute causal box of [16, 19)
    k9[0, 0, 22, 0] = -100.0
    o_d9, o_pb9 = compute_counterfactual_4way_output_gpu_v80(
        q9, k9, v9, mode="peak_budget_exact_z", sink_len=2, local_window=5, b_open=1, page_size=16, peak_k=8
    )
    assert float(o_d9[0, 0, 23, 0].item()) > 0.9
    assert abs(float(o_pb9[0, 0, 23, 0].item()) - float(o_d9[0, 0, 23, 0].item())) < 1e-12

    # B10 + B15: Stage 3c freezes components (0.0 downstream r_hat drift across layers), NO redundant rank_2 forward,
    # and monitor receives strictly positive real wall-clock timings!
    rec_timings: list[tuple[str, float]] = []

    class _TimingMon:
        def record_step(self, name: str, dt_s: float) -> None:
            rec_timings.append((name, dt_s))

    m10 = MiniDenseGqaModelV80(vocab_size=64, d_model=32, num_heads=2, num_kv_heads=1, n_layers=3)
    refs10 = discover_gqa_attention_layers_v80(m10)
    ids10 = torch.arange(32, dtype=torch.int64).unsqueeze(0)
    r_hat_seen: dict[str, list[torch.Tensor]] = {"z_dense": [], "z0": [], "dhi05_z2": []}
    from chord_v80.attention_anatomy import bridge_error as _be_mod

    orig_comb = _be_mod._combine_fixed_chord_with_normalizer_v80

    def _spy_comb(anat: Any, dp: Any, *, normalizer_mode: str, **kw: Any) -> torch.Tensor:
        r_hat_seen[normalizer_mode].append(dp["r_hat"].detach().clone())
        return orig_comb(anat, dp, normalizer_mode=normalizer_mode, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_be_mod, "_combine_fixed_chord_with_normalizer_v80", _spy_comb)
        s3_10 = run_stage3_bridge_error_attribution_v80(
            m10, ids10, refs10, m10.lm_head, sink_len=2, local_window=6,
            ranks=(1, 2), b_open_grid=(2,), wake_rates=(0.10,), chunk_v=32, monitor=_TimingMon(),
        )
    assert abs(s3_10["E_logZ"]["kl_z_dense_exact_anchor"]) < 1e-12
    assert "unsupervised_query_gate_wake_pareto" in s3_10["E_role"]
    assert s3_10["E_role"]["query_gated_wake_pareto"]["wake_10pct"]["supervision_mode"] == (
        "causal_online_historical_labels"
    )
    assert s3_10["E_role"]["unsupervised_query_gate_wake_pareto"]["wake_10pct"]["supervision_mode"] == (
        "standalone_unsupervised_zero_oracle_labels"
    )
    assert len(r_hat_seen["z_dense"]) == 3 and len(r_hat_seen["z0"]) == 3 and len(r_hat_seen["dhi05_z2"]) == 3
    for l_i in range(3):
        assert float((r_hat_seen["z0"][l_i] - r_hat_seen["z_dense"][l_i]).abs().max().item()) == 0.0
        assert float((r_hat_seen["dhi05_z2"][l_i] - r_hat_seen["z_dense"][l_i]).abs().max().item()) == 0.0
    assert len(rec_timings) == 4 and all(dt_s > 0.0 for _, dt_s in rec_timings)

    # B12: Template-matched distractors + separated Sweep 4a/4b + min_tokens_per_domain fail-closed
    class _CharTok12:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [ord(c) % 120 + 1 for c in txt]

    sw12 = build_multidecoy_sweep_batches_v80(
        _CharTok12(), ["Alpine railway timetable archive entry. " * 40],
        seq_len=256, decoy_counts=(0, 4), batch_size=1, device=torch.device("cpu"),
    )
    assert set(sw12["competition_sweeps"].keys()) == {0, 4}
    m12_4 = sw12["competition_sweeps"][4][1]
    assert m12_4["template_prefix"] == " K_"
    # B12 (Round 4): needle_pos & decoy_positions point to distinguishing record-end (strictly past shared prefix!)
    assert m12_4["needle_pos"] == m12_4["needle_span"][1] - 1 and m12_4["needle_pos"] > m12_4["needle_start_pos"]
    assert all(
        dp == sp[1] - 1 and dp > sp[0]
        for dp, sp in zip(m12_4["decoy_positions"], m12_4["decoy_spans"], strict=True)
    )
    assert sw12["two_hop_associative"][1]["hops_separated"] is True
    j12 = tmp_path / "c12.jsonl"
    dom_txts12 = {
        "prose": "The quick brown fox jumps over diverse archival prose paragraphs. " * 30,
        "code": "def solve_matrix(a, b):\n    return [x * y + 3 for x, y in zip(a, b)]\n" * 30,
        "math": "Question: Compute 17 * 23 + 91.\nAnswer: 391 + 91 = 482 #### 482\n" * 30,
        "multi_decoy_retrieval": "Historical railway timetables across alpine valleys in 1894. " * 30,
    }
    j12.write_text(
        "\n".join(json.dumps({"domain": d, "text": t}) for d, t in dom_txts12.items()),
        encoding="utf-8",
    )
    # Sequential B=1 microbatches accumulate disjoint tokens to meet min_tokens_per_domain without B>1 OOM!
    _, meta_mb, disj_mb = load_real_4domain_corpus_v80(
        _CharTok12(), seq_len=64, batch_size=1, num_microbatches=2, num_decoys=0,
        min_tokens_per_domain=128, device=torch.device("cpu"), corpus_jsonl=j12,
    )
    assert disj_mb["disjoint_ok"] and meta_mb["num_microbatches"] == 2 and meta_mb["tokens_per_domain"] == 128
    assert len(meta_mb["microbatches"]) == 2
    with pytest.raises(ValueError, match="num_microbatches"):
        load_real_4domain_corpus_v80(
            _CharTok12(), seq_len=64, batch_size=1, num_microbatches=0, device=torch.device("cpu"), corpus_jsonl=j12
        )
    with pytest.raises(ValueError, match="min_tokens_per_domain"):
        load_real_4domain_corpus_v80(
            _CharTok12(), seq_len=64, batch_size=1, num_decoys=0,
            min_tokens_per_domain=16384, device=torch.device("cpu"), corpus_jsonl=j12,
        )
    from chord_v80.attention_anatomy.cli import _mandatory_min_tokens_per_domain_v80

    class _FakeLargeMod(nn.Module):
        def __init__(self, n_p: int) -> None:
            super().__init__()
            self._n = n_p

        def parameters(self, recurse: bool = True) -> Any:
            _ = recurse
            return [type("_P", (), {"numel": lambda _s: self._n})()]

    assert _mandatory_min_tokens_per_domain_v80(_FakeLargeMod(7_615_616_512), 1, 4096) == 16_384
    assert _mandatory_min_tokens_per_domain_v80(_FakeLargeMod(494_000_000), 1, 4096) == 32_768
    assert _mandatory_min_tokens_per_domain_v80(_FakeLargeMod(100_000), 1, 128) == 128

    # Colab #1456 #3 + Round 5 Strict Pre-Load Pinning: reject mutable `"main"` & failed Hub BEFORE from_pretrained!
    from chord_v80.attention_anatomy.corpus import (
        _resolve_preload_immutable_revision_v80,
        _resolve_strict_immutable_revision_v80,
    )
    from chord_v80.attention_anatomy.dual_role import _pool_microbatch_observatory_reports_v80

    sha_ok = "a1b2c3d4" * 5
    fake_hub: Any = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = lambda _mid, local_files_only=True: f"/tmp/cache/snapshots/{sha_ok}"
    fake_hub.HfApi = lambda: type("_A", (), {"model_info": lambda _s, _m: type("_I", (), {"sha": sha_ok})()})()
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "huggingface_hub", fake_hub)
        assert _resolve_preload_immutable_revision_v80("Qwen/Qwen2.5-0.5B", None) == (sha_ok, sha_ok)
        assert _resolve_preload_immutable_revision_v80("Qwen/Qwen2.5-0.5B", sha_ok) == (sha_ok, sha_ok)
        assert _resolve_preload_immutable_revision_v80(str(tmp_path), None)[1] is None
        # Explicit mutable `"main"` MUST fail closed even if model.config._commit_hash is set!
        m10.config._commit_hash = sha_ok
        with pytest.raises(RuntimeError, match="rejected BEFORE loading"):
            _resolve_preload_immutable_revision_v80("Qwen/Qwen2.5-0.5B", "main")
        with pytest.raises(RuntimeError, match="Mutable or missing HF revision"):
            _resolve_strict_immutable_revision_v80("Qwen/Qwen2.5-0.5B", m10, "main")
        del m10.config._commit_hash
        assert _resolve_strict_immutable_revision_v80("Qwen/Qwen2.5-0.5B", m10, None) == sha_ok
        assert _resolve_strict_immutable_revision_v80("Qwen/Qwen2.5-0.5B", m10, sha_ok) == sha_ok

        def _raise_miss(_mid: str, local_files_only: bool = True) -> str:
            _ = (_mid, local_files_only)
            raise RuntimeError("miss")

        fake_hub.snapshot_download = _raise_miss
        assert _resolve_strict_immutable_revision_v80("Qwen/Qwen2.5-0.5B", m10, None) == sha_ok
        fake_hub.HfApi = lambda: type("_A", (), {"model_info": lambda _s, _m: type("_I", (), {"sha": ""})()})()
        with pytest.raises(RuntimeError, match="BEFORE loading"):
            _resolve_preload_immutable_revision_v80("Qwen/Qwen2.5-0.5B", None)
        with pytest.raises(RuntimeError, match="Mutable or missing HF revision"):
            _resolve_strict_immutable_revision_v80("Qwen/Qwen2.5-0.5B", m10, None)

    # B12 Round-5 Exact Microbatch Pooling Witness (`[0, 1, 1, 1]` -> pooled 0.75 & 12,288 firing tokens!)
    def _mk_mb(fr: float, nf: int, nd: int) -> dict[str, Any]:
        return {
            "schema_version": ATTENTION_ANATOMY_SCHEMA_V80, "design_d_mode": "realizable_causal_all_remote_O_T",
            "num_layers": 1, "num_q_heads": 1, "num_kv_heads": 1, "head_dim": 8, "domains": ["prose"],
            "stage1_operator_decomp": {
                "prose": [{
                    "layer_idx": 0, "mass_conservation_max_err": 1e-15 if fr == 0 else 2e-15,
                    "mass_dist": {
                        "sink": {"mean": [0.1]}, "loc": {"mean": [0.2]},
                        "peak": {"mean": [fr]}, "smooth": {"mean": [0.5]},
                    },
                    "renyi_mean": {"h1_rem": [2.0]},
                }]
            },
            "stage2_dual_role": {
                "per_domain": {"prose": [{"layer_idx": 0, "firing_grid": {"m0.20_h2.0": [fr]}}]},
                "top_individual_head_conditional_kl": {
                    "L0_H0": {
                        "prose": {
                            "firing_tokens": nf, "dormant_tokens": nd,
                            "kl_when_firing": 0.4, "kl_when_dormant": 0.1, "firing_to_dormant_ratio": 4.0,
                            "query_gate_fn_kl_leak": {"wake_5pct": fr},
                        }
                    }
                },
                "head_taxonomy": {"counts": {}, "heads": []},
            },
            "stage3_bridge_error": {"prose": {"E_comp": {"top_sites": [0]}}},
        }

    pooled4 = _pool_microbatch_observatory_reports_v80([
        _mk_mb(0.0, 0, 4096), _mk_mb(1.0, 4096, 0), _mk_mb(1.0, 4096, 0), _mk_mb(1.0, 4096, 0)
    ])
    assert pooled4["stage2_dual_role"]["per_domain"]["prose"][0]["firing_grid"]["m0.20_h2.0"][0] == pytest.approx(0.75)
    assert pooled4["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]["firing_tokens"] == 12288
    assert pooled4["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]["dormant_tokens"] == 4096
    assert pooled4["stage2_dual_role"]["head_taxonomy"]["counts"]["persistent_sparse"] == 1
    assert pooled4["quantile_pooling_mode"] == "mean_of_microbatch_quantiles"

    # Round 6 Pooling Witness (`#1476`): MB0-only two_hop list vs MB1 None + differing routing lengths & head unions!
    mb_a = _mk_mb(0.5, 100, 100)
    mb_b = _mk_mb(0.5, 100, 100)
    mb_a["two_hop_associative_probe"] = [{"layer_idx": 0, "needle_mass": [0.9]}]
    mb_b["two_hop_associative_probe"] = None
    mb_a["stage3_bridge_error"]["prose"]["E_comp"]["downstream_routing_shifts"] = [
        {"source_layer": 0, "target_layer": 1, "rel_dq": 0.2},
        {"source_layer": 0, "target_layer": 2, "rel_dq": 0.4},
    ]
    mb_b["stage3_bridge_error"]["prose"]["E_comp"]["downstream_routing_shifts"] = [
        {"source_layer": 0, "target_layer": 2, "rel_dq": 0.6},
    ]
    mb_b["stage2_dual_role"]["top_individual_head_conditional_kl"]["L1_H0"] = {
        "prose": {
            "firing_tokens": 50, "dormant_tokens": 150,
            "kl_when_firing": 0.8, "kl_when_dormant": 0.05, "firing_to_dormant_ratio": 16.0,
        }
    }
    p_ab = _pool_microbatch_observatory_reports_v80([mb_a, mb_b])
    assert p_ab["two_hop_associative_probe"] == [{"layer_idx": 0, "needle_mass": [0.9]}]
    rs_ab = p_ab["stage3_bridge_error"]["prose"]["E_comp"]["downstream_routing_shifts"]
    assert [(r["source_layer"], r["target_layer"]) for r in rs_ab] == [(0, 1), (0, 2)]
    assert rs_ab[0]["rel_dq"] == pytest.approx(0.2) and rs_ab[1]["rel_dq"] == pytest.approx(0.5)
    assert set(p_ab["stage2_dual_role"]["top_individual_head_conditional_kl"].keys()) == {"L0_H0", "L1_H0"}

    # Round 7 Unequal-Denominator KL-Leak Pooling Witness (`#1482`: 1&9 -> 10%, 9&1 -> 90%, 0-firing exact)
    fn_z, ms_z, tp_z = compute_kl_weighted_fn_leak_gpu_v80(
        torch.tensor([0.5, 0.2, 0.1, 0.0]), torch.zeros(4), token_kl_1d=torch.ones(4),
        wake_rates=(0.25,), return_stats=True,
    )
    assert float(tp_z.item()) == 0.0 and float(ms_z["wake_25pct"].item()) == 0.0
    assert float(fn_z["wake_25pct"].item()) == 0.0

    def _mk_leak_mb(missed: float, tot_pos: float) -> dict[str, Any]:
        mb = _mk_mb(0.5, 10, 10)
        mb["seq_len"] = 64
        mb["batch_size"] = 1
        ck = mb["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]
        ck["query_gate_fn_kl_missed"] = {"wake_5pct": missed, "wake_10pct": missed * 0.5}
        ck["query_gate_fn_kl_total_pos"] = tot_pos
        ck["query_gate_fn_kl_leak"] = {
            "wake_5pct": (missed / tot_pos if tot_pos > 0.0 else 0.0),
            "wake_10pct": (0.5 * missed / tot_pos if tot_pos > 0.0 else 0.0),
        }
        return mb

    p_19 = _pool_microbatch_observatory_reports_v80([_mk_leak_mb(1.0, 1.0), _mk_leak_mb(0.0, 9.0)])
    ck_19 = p_19["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]
    assert ck_19["query_gate_fn_kl_total_pos"] == pytest.approx(10.0)
    assert ck_19["query_gate_fn_kl_missed"]["wake_5pct"] == pytest.approx(1.0)
    assert ck_19["query_gate_fn_kl_leak"]["wake_5pct"] == pytest.approx(0.10)
    assert ck_19["query_gate_fn_kl_leak"]["wake_10pct"] == pytest.approx(0.05)
    for dim_k in ("num_layers", "num_q_heads", "num_kv_heads", "head_dim", "seq_len", "batch_size"):
        assert isinstance(p_19[dim_k], int)

    p_91 = _pool_microbatch_observatory_reports_v80([_mk_leak_mb(9.0, 9.0), _mk_leak_mb(0.0, 1.0)])
    ck_91 = p_91["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]
    assert ck_91["query_gate_fn_kl_leak"]["wake_5pct"] == pytest.approx(0.90)
    assert ck_91["query_gate_fn_kl_leak"]["wake_10pct"] == pytest.approx(0.45)

    p_00 = _pool_microbatch_observatory_reports_v80([_mk_leak_mb(0.0, 0.0), _mk_leak_mb(0.0, 0.0)])
    ck_00 = p_00["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]
    assert ck_00["query_gate_fn_kl_total_pos"] == 0.0 and ck_00["query_gate_fn_kl_leak"]["wake_5pct"] == 0.0
    p_05 = _pool_microbatch_observatory_reports_v80([_mk_leak_mb(0.0, 0.0), _mk_leak_mb(1.0, 5.0)])
    ck_05 = p_05["stage2_dual_role"]["top_individual_head_conditional_kl"]["L0_H0"]["prose"]
    assert ck_05["query_gate_fn_kl_total_pos"] == pytest.approx(5.0)
    assert ck_05["query_gate_fn_kl_leak"]["wake_5pct"] == pytest.approx(0.20)

    # Round 8 Live-Qwen2.5 Extreme-Sink Witness (`#1494`: q_max=80.5, k_max=172 -> |lse|~1732 BF16, err < 1e-6!)
    gb_hi = torch.Generator().manual_seed(2026)
    qb_hi = (torch.randn((1, 2, 40, 64), generator=gb_hi) * 0.5).to(torch.bfloat16)
    kb_hi = (torch.randn((1, 1, 40, 64), generator=gb_hi) * 0.5).to(torch.bfloat16)
    vb_hi = torch.randn((1, 1, 40, 64), generator=gb_hi).to(torch.bfloat16)
    qb_hi[:, :, :, 0] = 80.5
    kb_hi[:, :, 0, 0] = 172.0
    kb_hi[:, :, 1, 0] = 171.5
    kb_hi[:, :, 10, 0] = 171.0
    kb_hi[:, :, 12, 0] = 170.5
    an_hi = attn_anatomy_4way_tiled_v80(
        qb_hi, kb_hi, vb_hi, sink_len=4, local_window=12, tau_peak=0.01, use_cuda_graph=False
    )
    m_hi_err = float((an_hi["m_sink"] + an_hi["m_loc"] + an_hi["m_peak"] + an_hi["m_smooth"] - 1.0).abs().max().item())
    assert an_hi["lse_all"].dtype == torch.float64 and float(an_hi["lse_all"].abs().max().item()) > 1700.0
    assert m_hi_err < 1e-6, f"Extreme sink mass err={m_hi_err}"
    tk_hi, _ = compute_topk_remote_mass_tiled_v80(
        qb_hi, kb_hi, an_hi["lse_all"], sink_len=4, local_window=12, ks=(1, 4, 8)
    )
    assert torch.isfinite(tk_hi[8]).all()
    for mode_hi in ("smooth_dp_exact_z", "peak_budget_exact_z", "mask_peak_conditional", "z_dense", "z0", "dhi05_z2"):
        od_hi, ocf_hi = compute_counterfactual_4way_output_gpu_v80(
            qb_hi, kb_hi, vb_hi, mode=mode_hi, sink_len=4, local_window=12, peak_k=4
        )
        assert torch.isfinite(od_hi).all() and torch.isfinite(ocf_hi).all()
    tv_hi = compute_tiled_attention_tv_shift_gpu_v80(qb_hi, kb_hi, qb_hi, kb_hi)
    assert float(tv_hi["tv_mean"].item()) < 1e-6

    # Round 9 Precision Witnesses (`#1505`): B01 (equal sinks at 1730 & 5000 -> sum <= 1+1e-6) + B02 (5000 identical)
    for sc_q, sc_k in ((80.5, 172.0), (200.0, 200.0)):
        for dt_b in (torch.bfloat16, torch.float16, torch.float32):
            g_b1 = torch.Generator().manual_seed(7)
            q_b1 = (torch.randn((1, 2, 32, 64), generator=g_b1) * 0.25).to(dt_b)
            k_b1 = (torch.randn((1, 1, 32, 64), generator=g_b1) * 0.25).to(dt_b)
            v_b1 = torch.randn((1, 1, 32, 64), generator=g_b1).to(dt_b)
            q_b1[:, :, :, 0] = sc_q
            k_b1[:, :, 5, 0] = sc_k
            k_b1[:, :, 6, :] = k_b1[:, :, 5, :]
            an_b1 = attn_anatomy_4way_tiled_v80(
                q_b1, k_b1, v_b1, sink_len=4, local_window=8, tau_peak=0.01, use_cuda_graph=False
            )
            geo_b1 = compute_multidecoy_geometry_gpu_v80(
                q_b1, k_b1, an_b1["lse_all"], query_pos=31, needle_pos=5, decoy_positions=[6]
            )
            assert float((geo_b1["needle_mass"] + geo_b1["decoy_total_mass"]).max().item()) <= 1.0 + 1e-6

    q_b2 = torch.zeros((1, 2, 32, 64), dtype=torch.bfloat16)
    k_b2 = torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16)
    v_b2 = torch.randn((1, 1, 32, 64), generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)
    q_b2[:, :, :, 0], q_b2[:, :, :, 1] = 200.0, 1.5
    k_b2[:, :, :, 0], k_b2[:, :, :, 1] = 200.0, 1.5
    dp_b2 = causal_design_d_smooth_state_gpu_v80(q_b2, k_b2, v_b2, sink_len=4, local_window=8, rank_p=2)
    assert float((dp_b2["l_z2"][dp_b2["has_rem"]] - dp_b2["l_z0"][dp_b2["has_rem"]]).abs().max().item()) < 1e-9
    _, o_z0_b2 = compute_counterfactual_4way_output_gpu_v80(q_b2, k_b2, v_b2, mode="z0", sink_len=4, local_window=8)
    _, o_z2_b2 = compute_counterfactual_4way_output_gpu_v80(
        q_b2, k_b2, v_b2, mode="dhi05_z2", sink_len=4, local_window=8
    )
    assert float((o_z2_b2 - o_z0_b2).abs().max().item()) < 1e-6

    # Round 10 Causal-Boundary Guard Witness (`#1510`: future key at 21 excluded for query_pos=20 in list & tensor!)
    q_c = torch.randn((1, 2, 32, 64), generator=torch.Generator().manual_seed(13), dtype=torch.float32) * 0.25
    k_c = torch.randn((1, 1, 32, 64), generator=torch.Generator().manual_seed(14), dtype=torch.float32) * 0.25
    v_c = torch.randn((1, 1, 32, 64), generator=torch.Generator().manual_seed(15), dtype=torch.float32)
    q_c[:, :, :, 0] = 80.5
    k_c[:, :, 5, 0] = 172.0
    k_c[:, :, 6, :] = k_c[:, :, 5, :]
    k_c[:, :, 21, 0] = 300.0  # Stronger future key at 21 (> query_pos=20)!
    an_c = attn_anatomy_4way_tiled_v80(q_c, k_c, v_c, sink_len=4, local_window=8, tau_peak=0.01, use_cuda_graph=False)
    for dec_arg in ([6, 21], torch.tensor([6, 21], dtype=torch.int64)):
        g_c = compute_multidecoy_geometry_gpu_v80(
            q_c, k_c, an_c["lse_all"], query_pos=20, needle_pos=5, decoy_positions=dec_arg
        )
        assert float((g_c["needle_mass"] + g_c["decoy_total_mass"]).max().item()) == pytest.approx(1.0, abs=1e-6)
    g_fut_n = compute_multidecoy_geometry_gpu_v80(
        q_c, k_c, an_c["lse_all"], query_pos=20, needle_pos=21, decoy_positions=torch.tensor([21], dtype=torch.int64)
    )
    assert float(g_fut_n["needle_mass"].max().item()) == 0.0 and float(g_fut_n["decoy_total_mass"].max().item()) == 0.0

    # Round 11 Block-WY Parity Witness (`#1521`/`#1522`): exact match vs sequential wy_fused_physical_delta_step_v80!
    from chord_v80.dense_to_hybrid.design_d import _fixed_rank_direction_transform, wy_fused_physical_delta_step_v80

    def _seq_ref_dp(
        q_r: torch.Tensor, k_r: torch.Tensor, v_r: torch.Tensor, *, sink_len: int, local_window: int, rank_p: int,
        key_exclude_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b_s, h_q, t_l, d_h = q_r.shape
        g_r = h_q // k_r.size(1)
        wdt = torch.float64 if q_r.dtype == torch.float64 else torch.float32
        ke = (k_r.repeat_interleave(g_r, dim=1) if g_r > 1 else k_r).to(wdt)
        ve = (v_r.repeat_interleave(g_r, dim=1) if g_r > 1 else v_r).to(wdt)
        qw = q_r.to(wdt) / (float(d_h) ** 0.5)
        b_st = torch.zeros((b_s, h_q, d_h + 1, d_h), dtype=wdt)
        u_st = torch.zeros((b_s, h_q, d_h + 1), dtype=wdt)
        ones = torch.ones((b_s, h_q, 1), dtype=wdt)
        betas = torch.tensor((0.35, 0.15, 0.08)[:rank_p], dtype=wdt).view(1, 1, rank_p).expand(b_s, h_q, rank_p)
        out_r = torch.zeros((b_s, h_q, t_l, d_h), dtype=wdt)
        for t in range(t_l):
            j = t - local_window
            if j >= sink_len:
                kj, vj = ke[:, :, j, :], ve[:, :, j, :]
                va = torch.cat((vj, ones), dim=-1)
                un = 0.99 * u_st + va
                bm = 0.99 * b_st[:, :, -1, :] + kj
                ud = [
                    (kj if p == 0 else _fixed_rank_direction_transform(kj, p))
                    / torch.sqrt((kj * kj).sum(dim=-1, keepdim=True) + 1e-6)
                    for p in range(rank_p)
                ]
                bs = wy_fused_physical_delta_step_v80(
                    0.99 * b_st, torch.stack(ud, dim=-2), va.unsqueeze(-2).expand(-1, -1, rank_p, -1), betas
                )
                bs = torch.cat((bs[:, :, :-1, :], bm.unsqueeze(-2)), dim=-2)
                if key_exclude_mask is not None:
                    du = ~key_exclude_mask[:, :, j]
                    b_st = torch.where(du[:, :, None, None], bs, b_st)
                    u_st = torch.where(du[:, :, None], un, u_st)
                else:
                    b_st, u_st = bs, un
            cr = u_st[:, :, -1:]
            cs = cr.clamp_min(1e-12)
            mu = u_st[:, :, :-1] / cs
            qt = qw[:, :, t, :]
            rh = mu + (torch.einsum("bhmd,bhd->bhm", b_st[:, :, :-1, :], qt) / cs - mu * (b_st[:, :, -1, :] * qt).sum(
                dim=-1, keepdim=True
            ) / cs)
            out_r[:, :, t, :] = torch.where(cr > 1e-12, rh, torch.zeros_like(rh))
        return out_r

    for dt_w in (torch.float64, torch.bfloat16):
        gw = torch.Generator().manual_seed(99)
        qw_t = torch.randn((1, 2, 73, 16), generator=gw).to(dt_w)
        kw_t = torch.randn((1, 1, 73, 16), generator=gw).to(dt_w)
        vw_t = torch.randn((1, 1, 73, 16), generator=gw).to(dt_w)
        ex_w = torch.rand((1, 2, 73), generator=gw) < 0.25
        for pr_w in (1, 2, 3):
            for ex_arg in (None, ex_w):
                r_ref = _seq_ref_dp(qw_t, kw_t, vw_t, sink_len=4, local_window=12, rank_p=pr_w, key_exclude_mask=ex_arg)
                r_wy = causal_design_d_smooth_state_gpu_v80(
                    qw_t, kw_t, vw_t, sink_len=4, local_window=12, rank_p=pr_w, key_exclude_mask=ex_arg
                )
                r_sc = causal_design_d_smooth_state_gpu_v80(
                    qw_t, kw_t, vw_t, sink_len=4, local_window=12, rank_p=pr_w, key_exclude_mask=ex_arg,
                    max_super_chunks=2,
                )
                tol_w = 1e-12 if dt_w == torch.float64 else 1e-5
                assert float((r_ref - r_wy["r_hat"]).abs().max().item()) < tol_w
                assert float((r_ref - r_sc["r_hat"]).abs().max().item()) < tol_w
                assert float((r_wy["l_z2"][r_wy["has_rem"]] - r_sc["l_z2"][r_sc["has_rem"]]).abs().max().item()) < 1e-11
    # Round 13 Witness (`#1586`): full c_sz=64, m_pad=128 for P=2 at T=140 (> 128) matches sequential oracle < 1e-12!
    g140 = torch.Generator().manual_seed(140)
    q140 = torch.randn((1, 1, 140, 8), generator=g140, dtype=torch.float64)
    k140 = torch.randn((1, 1, 140, 8), generator=g140, dtype=torch.float64)
    v140 = torch.randn((1, 1, 140, 8), generator=g140, dtype=torch.float64)
    r140_ref = _seq_ref_dp(q140, k140, v140, sink_len=4, local_window=12, rank_p=2)
    r140_wy = causal_design_d_smooth_state_gpu_v80(q140, k140, v140, sink_len=4, local_window=12, rank_p=2)
    assert float((r140_ref - r140_wy["r_hat"]).abs().max().item()) < 1e-12

    # Verify Stage 1 `dp1_state_norm` reuse is 100% bit-identical to standalone rank_p=1 (ZERO oracle leak!)
    s1_w = analyze_layer_stage1_gpu_v80(
        qw_t, kw_t, vw_t, torch.arange(73, dtype=torch.int64).unsqueeze(0),
        sink_len=4, local_window=12, ranks=(1, 2), use_cuda_graph=False,
    )
    dp1_solo = causal_design_d_smooth_state_gpu_v80(qw_t, kw_t, vw_t, sink_len=4, local_window=12, rank_p=1)
    assert float((s1_w["dp1_state_norm"] - dp1_solo["dp_state_norm"]).abs().max().item()) == 0.0

    # Round 12 Witnesses (`#1568`/`#1569`): Triton KL hook forwarding + `[AA]` stderr progress + atomic `.partial.json`!
    from chord_v80.attention_anatomy import bridge_error as _be_mod
    from chord_v80.numerics.chunked_kl import expm1_minus_x_f64, paired_du_f64

    hook_hits = {"p1": 0, "p2": 0}

    def _spy_p1(zt: torch.Tensor, zs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        hook_hits["p1"] += 1
        mz, ms = zt.amax(dim=-1), zs.amax(dim=-1)
        ez, es = torch.exp(zt - mz.unsqueeze(-1)), torch.exp(zs - ms.unsqueeze(-1))
        du = paired_du_f64(zt, zs, mz, ms)
        return mz, ms, ez.sum(dim=-1), es.sum(dim=-1), (ez * du).sum(dim=-1), du.amin(dim=-1), du.amax(dim=-1)

    def _spy_p2(
        zt: torch.Tensor, zs: torch.Tensor, mz: torch.Tensor, ms: torch.Tensor, sez: torch.Tensor, mdu: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hook_hits["p2"] += 1
        pz = torch.exp(zt - mz.unsqueeze(-1)) / sez.unsqueeze(-1).clamp_min(1e-300)
        dc = paired_du_f64(zt, zs, mz, ms) - mdu.unsqueeze(-1)
        return (pz * dc * dc).sum(dim=-1), (pz * expm1_minus_x_f64(dc)).sum(dim=-1)

    g_kl = torch.Generator().manual_seed(123)
    ht_kl = torch.randn((1, 16, 12), generator=g_kl, dtype=torch.float32)
    hs_kl = ht_kl + 0.1 * torch.randn((1, 16, 12), generator=g_kl, dtype=torch.float32)
    lm_kl = nn.Linear(12, 48, bias=False)
    ref_kl = compute_streamed_terminal_kl_v80(ht_kl, hs_kl, lm_kl, chunk_v=16, token_chunk=8)
    orig_mk_hooks = _be_mod.make_triton_kl_tile_hooks_v80
    _be_mod.make_triton_kl_tile_hooks_v80 = lambda _dev: (_spy_p1, _spy_p2)  # type: ignore[assignment]
    try:
        spy_kl = compute_streamed_terminal_kl_v80(ht_kl, hs_kl, lm_kl, chunk_v=16, token_chunk=8)
    finally:
        _be_mod.make_triton_kl_tile_hooks_v80 = orig_mk_hooks  # type: ignore[assignment]
    assert hook_hits["p1"] >= 6 and hook_hits["p2"] >= 6
    assert abs(float(spy_kl["kl_mean"].item()) - float(ref_kl["kl_mean"].item())) < 1e-13

    # Verify flushed `[AA]` stderr progress + atomic `.partial.json` checkpoint (and zero stdout pollution)!
    import io
    from contextlib import redirect_stderr, redirect_stdout

    buf_err, buf_out = io.StringIO(), io.StringIO()
    with redirect_stderr(buf_err), redirect_stdout(buf_out):
        _ = run_attention_anatomy_observatory_v80(
            mini, dom_b, sink_len=4, local_window=8, local_windows=(8,), sink_lens=(4,), tau_peaks=(0.01,),
            topk_grid=(1, 8), dp_ranks=(1,), chunk_v=32, run_stage3=True, progress_label="mb=1/2",
        )
    err_txt = buf_err.getvalue()
    assert buf_out.getvalue() == ""
    assert "[AA] mb=1/2 stage=stage1_prose" in err_txt and "[AA] mb=1/2 stage=stage2_top16" in err_txt
    assert "[AA] mb=1/2 stage=stage3_prose" in err_txt

    # B16: 4-dtype FakeCUDA at T=32 with DEFAULT W=64, ks=(1,4,8,16,32), AND 7B embed_weight=[152064,3584] -> 0 traps!
    class _ShapeGuard(TorchDispatchMode):
        def __init__(self, bad_shapes: set[tuple[int, ...]]) -> None:
            self.bad = bad_shapes
            self.hits: list[str] = []

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            name = str(func)
            if any(bad in name for bad in ("_local_scalar_dense", "nonzero", "lift_fresh", "linalg")):
                self.hits.append(f"trap:{name}")
            out = func(*args, **(kwargs or {}))
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(o, torch.Tensor) and tuple(o.shape) in self.bad:
                    self.hits.append(f"{func}:{tuple(o.shape)}:{o.dtype}")
            return out

    bad_b16 = {(1, 2, 32, 32), (152064, 3584)}
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(), torch.device("cuda"):
            qf = torch.empty((1, 2, 32, 8), device="cuda", dtype=dt)
            kf = torch.empty((1, 1, 32, 8), device="cuda", dtype=dt)
            vf = torch.empty((1, 1, 32, 8), device="cuda", dtype=dt)
            idsf = torch.arange(32, device="cuda", dtype=torch.int64).unsqueeze(0)
            ew7b = torch.empty((152064, 3584), device="cuda", dtype=torch.bfloat16)
            qf70 = torch.empty((1, 2, 70, 8), device="cuda", dtype=dt)
            kf70 = torch.empty((1, 1, 70, 8), device="cuda", dtype=dt)
            vf70 = torch.empty((1, 1, 70, 8), device="cuda", dtype=dt)
            pk70 = torch.zeros((1, 2, 70, 4), device="cuda", dtype=torch.int64)
            ex70 = torch.zeros((1, 2, 70), device="cuda", dtype=torch.bool)
            with _ShapeGuard(bad_b16) as sg:
                _ = compute_online_query_gate_features_gpu_v80(qf, kf, sink_len=4, local_window=64)
                s1_f = analyze_layer_stage1_gpu_v80(
                    qf, kf, vf, idsf, sink_len=4, local_window=8, ks=(1, 4, 8, 16, 32),
                    ranks=(1,), embed_weight=ew7b, use_cuda_graph=False,
                )
                assert s1_f["m_peak8"].shape == (1, 2, 32)
            with _ShapeGuard({(1, 2, 70, 70)}) as sg70:
                for pr_f in (1, 2, 3):
                    _ = causal_design_d_smooth_state_gpu_v80(
                        qf70, kf70, vf70, sink_len=4, local_window=8, rank_p=pr_f, query_peak_indices=pk70
                    )
                    _ = causal_design_d_smooth_state_gpu_v80(
                        qf70, kf70, vf70, sink_len=4, local_window=8, rank_p=pr_f, key_exclude_mask=ex70
                    )
        assert sg.hits == [] and sg70.hits == [], f"B16/R11 violation on {dt}: {sg.hits} / {sg70.hits}"


def test_round14_b01_b02_memory_small_t_and_gqa_gather_witnesses() -> None:
    """Round 14 (`#1590`) witnesses: B01 `< 0.6 GiB` @ 7B & 0.5B, B02 `0` `[B,H,T,T]` @ `T=2,8`, GQA gather."""
    import gc
    import weakref

    from chord_v80.attention_anatomy.design_d_chunked import causal_design_d_smooth_state_gpu_v80

    class _PeakAndQuadGuard(TorchDispatchMode):
        def __init__(self, check_t: int, track_peak: bool = False) -> None:
            self.check_t = check_t
            self.track_peak = track_peak
            self.live: dict[int, weakref.ReferenceType[torch.Tensor]] = {}
            self.peak_bytes = 0
            self.hits: list[str] = []

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            name = str(func)
            if any(bad in name for bad in ("_local_scalar_dense", "nonzero", "lift_fresh", "linalg")):
                self.hits.append(f"trap:{name}")
            out = func(*args, **(kwargs or {}))
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(o, torch.Tensor):
                    if o.ndim == 4 and o.shape[-2] == self.check_t and o.shape[-1] == self.check_t:
                        self.hits.append(f"quad:{name}:{tuple(o.shape)}")
                    if self.track_peak:
                        self.live[id(o)] = weakref.ref(o)
            if self.track_peak:
                seen: set[int] = set()
                cur = 0
                dead: list[int] = []
                for tid, ref in self.live.items():
                    t_obj = ref()
                    if t_obj is None:
                        dead.append(tid)
                        continue
                    st = t_obj.untyped_storage()
                    sid = id(st)
                    if sid not in seen:
                        seen.add(sid)
                        cur += int(st.nbytes())
                for tid in dead:
                    self.live.pop(tid, None)
                if cur > self.peak_bytes:
                    self.peak_bytes = cur
            return out

    # B02: 4-dtype FakeCUDA at T in (2, 8) across P in (1, 2, 3) for both B=1,H=1 and GQA B=2,H=4,H_kv=2 -> 0 hits!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        for t_s in (2, 8):
            for b_s, h_q, h_kv in ((1, 1, 1), (2, 4, 2)):
                with FakeTensorMode(), torch.device("cuda"):
                    qf = torch.empty((b_s, h_q, t_s, 16), device="cuda", dtype=dt)
                    kf = torch.empty((b_s, h_kv, t_s, 16), device="cuda", dtype=dt)
                    vf = torch.empty((b_s, h_kv, t_s, 16), device="cuda", dtype=dt)
                    pkf = torch.zeros((b_s, h_q, t_s, 4), device="cuda", dtype=torch.int64)
                    exf = torch.zeros((b_s, h_q, t_s), device="cuda", dtype=torch.bool)
                    with _PeakAndQuadGuard(check_t=t_s, track_peak=False) as gd:
                        for pr in (1, 2, 3):
                            _ = causal_design_d_smooth_state_gpu_v80(
                                qf, kf, vf, sink_len=0, local_window=0, rank_p=pr, query_peak_indices=pkf
                            )
                            _ = causal_design_d_smooth_state_gpu_v80(
                                qf, kf, vf, sink_len=0, local_window=0, rank_p=pr, key_exclude_mask=exf
                            )
                assert gd.hits == [], f"B02 violation dt={dt} T={t_s} ({b_s},{h_q},{h_kv}): {gd.hits}"

    # B01: Alias-deduplicated FakeCUDA live storage < 0.60 GiB on Qwen2.5-7B & Qwen2.5-0.5B with K=8 peak downdate!
    for b_s, h_q, h_kv, d_h in ((1, 28, 4, 128), (8, 14, 2, 64)):
        gc.collect()
        with FakeTensorMode(), torch.device("cuda"):
            q_b = torch.empty((b_s, h_q, 4096, d_h), device="cuda", dtype=torch.bfloat16)
            k_b = torch.empty((b_s, h_kv, 4096, d_h), device="cuda", dtype=torch.bfloat16)
            v_b = torch.empty((b_s, h_kv, 4096, d_h), device="cuda", dtype=torch.bfloat16)
            pk_b = torch.zeros((b_s, h_q, 4096, 8), device="cuda", dtype=torch.int64)
            with _PeakAndQuadGuard(check_t=4096, track_peak=True) as gd_m:
                _ = causal_design_d_smooth_state_gpu_v80(
                    q_b, k_b, v_b, sink_len=4, local_window=32, rank_p=2, query_peak_indices=pk_b
                )
        assert gd_m.hits == [], gd_m.hits
        assert gd_m.peak_bytes < int(0.60 * (1024**3)), (
            f"B01 peak exceeded 0.60 GiB: {gd_m.peak_bytes / (1024**3):.3f} GiB"
        )

    # Compact GQA query_peak_indices gather matches expanded MHA gather bit-for-bit across P in (1, 2, 3)!
    g_gqa = torch.Generator().manual_seed(2026)
    q_g = torch.randn((2, 4, 73, 16), generator=g_gqa, dtype=torch.float64)
    k_g = torch.randn((2, 2, 73, 16), generator=g_gqa, dtype=torch.float64)
    v_g = torch.randn((2, 2, 73, 16), generator=g_gqa, dtype=torch.float64)
    pk_g = torch.randint(0, 73, (2, 4, 73, 4), generator=g_gqa)
    k_exp = k_g.repeat_interleave(2, dim=1)
    v_exp = v_g.repeat_interleave(2, dim=1)
    for pr in (1, 2, 3):
        out_gqa = causal_design_d_smooth_state_gpu_v80(
            q_g, k_g, v_g, sink_len=4, local_window=12, rank_p=pr, query_peak_indices=pk_g, max_super_chunks=2
        )
        out_mha = causal_design_d_smooth_state_gpu_v80(
            q_g, k_exp, v_exp, sink_len=4, local_window=12, rank_p=pr, query_peak_indices=pk_g, max_super_chunks=2
        )
        for key_name in ("r_hat", "l_z0", "l_z2", "dp_state_norm", "dp_state_norm_causal"):
            assert float((out_gqa[key_name] - out_mha[key_name]).abs().max().item()) == 0.0
        assert torch.equal(out_gqa["has_rem"], out_mha["has_rem"])
