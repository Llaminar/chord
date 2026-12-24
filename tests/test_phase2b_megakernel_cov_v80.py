# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CPU-only comprehensive line & branch coverage suite for ``chord_v80.phase2b_megakernel`` (>= 90% all files)."""

from __future__ import annotations

import contextlib
import importlib
import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

import chord_v80.phase2b_megakernel.bench_l4 as bench_mod
import chord_v80.phase2b_megakernel.cuda_megakernel_src as cuda_src_mod
import chord_v80.phase2b_megakernel.megakernel_ops as ops_mod
import chord_v80.phase2b_megakernel.qwen2_adapter as adapter_mod
from chord_v80.phase2b_megakernel import (
    Phase2BGraphRunnerV80,
    Phase2BLayerWeightsV80,
    Phase2BMegakernelConfigV80,
    Phase2BQwen2RunnerV80,
    ProjectedDyadicStateV80,
    build_orthonormal_value_basis_v80,
    compute_rope_cos_sin_half_v80,
    estimate_phase2b_memory_and_roofline_v80,
    extract_qwen2_layer_weights_v80,
    merge_projected_chan_v80,
    run_phase2b_layer_pytorch_ref_v80,
    run_phase2b_layer_v80,
)
from chord_v80.phase2b_megakernel.config import resolve_head_b_open_list_v80, resolve_head_b_open_v80
from chord_v80.phase2b_megakernel.megakernel_ops import Phase2BLayerScratchV80


def _tiny_weights(
    d_model: int = 32, d_ff: int = 64, h_q: int = 2, h_kv: int = 1, head_dim: int = 16,
    *, with_bias: bool = True, dtype: torch.dtype = torch.float32,
) -> Phase2BLayerWeightsV80:
    g = torch.Generator().manual_seed(5)
    q_dim, kv_dim = h_q * head_dim, h_kv * head_dim
    sc = 0.05
    b_qkv = (torch.randn((q_dim + 2 * kv_dim,), generator=g) * sc).to(dtype) if with_bias else None
    return Phase2BLayerWeightsV80(
        rms_attn_w=torch.ones((d_model,), dtype=dtype),
        w_qkv=(torch.randn((q_dim + 2 * kv_dim, d_model), generator=g) * sc).to(dtype),
        b_qkv=b_qkv,
        w_o=(torch.randn((d_model, q_dim), generator=g) * sc).to(dtype),
        rms_mlp_w=torch.ones((d_model,), dtype=dtype),
        w_gate=(torch.randn((d_ff, d_model), generator=g) * sc).to(dtype),
        w_up=(torch.randn((d_ff, d_model), generator=g) * sc).to(dtype),
        w_down=(torch.randn((d_model, d_ff), generator=g) * sc).to(dtype),
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
    )


class _MiniRMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones((d,)))


class _MiniRotary(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        inv = 1.0 / (1_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x: torch.Tensor, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = pos_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.to(x.device).view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _MiniCausalLM(nn.Module):
    def __init__(
        self, vocab: int = 64, n_layers: int = 2, d_model: int = 32, d_ff: int = 64,
        h_q: int = 2, h_kv: int = 1, head_dim: int = 16, *, with_bias: bool = True,
        with_rotary: bool = True, support_logits_to_keep: bool = True,
    ) -> None:
        super().__init__()
        self._support_ltk = support_logits_to_keep
        self.config = SimpleNamespace(
            num_attention_heads=h_q, num_key_value_heads=h_kv, hidden_size=d_model,
            head_dim=head_dim, rms_norm_eps=1e-6, rope_theta=1_000_000.0, partial_rotary_factor=1.0,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        layers = []
        for _ in range(n_layers):
            lay = nn.Module()
            lay.input_layernorm = _MiniRMSNorm(d_model)
            lay.post_attention_layernorm = _MiniRMSNorm(d_model)
            attn = nn.Module()
            attn.q_proj = nn.Linear(d_model, h_q * head_dim, bias=with_bias)
            attn.k_proj = nn.Linear(d_model, h_kv * head_dim, bias=with_bias)
            attn.v_proj = nn.Linear(d_model, h_kv * head_dim, bias=with_bias)
            attn.o_proj = nn.Linear(h_q * head_dim, d_model, bias=False)
            lay.self_attn = attn
            mlp = nn.Module()
            mlp.gate_proj = nn.Linear(d_model, d_ff, bias=False)
            mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
            mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)
            lay.mlp = mlp
            layers.append(lay)
        self.model.layers = nn.ModuleList(layers)
        self.model.norm = _MiniRMSNorm(d_model)
        if with_rotary:
            self.model.rotary_emb = _MiniRotary(head_dim)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self, input_ids: torch.Tensor, past_key_values: Any = None, use_cache: bool = True, **kwargs: Any
    ) -> Any:
        if "logits_to_keep" in kwargs and not self._support_ltk:
            raise TypeError("logits_to_keep unsupported")
        h = self.model.embed_tokens(input_ids)
        logits = self.lm_head(h)
        if kwargs.get("logits_to_keep") == 1:
            logits = logits[:, -1:, :]
        return SimpleNamespace(logits=logits, past_key_values=("pkv",))


class _FakeTok:
    def __init__(self, *, empty_filler: bool = False) -> None:
        self._empty_filler = empty_filler

    def __call__(self, text: str, add_special_tokens: bool = False) -> Any:
        if self._empty_filler and "quick brown fox" in text:
            return SimpleNamespace(input_ids=[])
        ids = [(b % 58) + 2 for b in text.encode("utf-8")][:8]
        if add_special_tokens:
            ids = [1] + ids
        return SimpleNamespace(input_ids=ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "748291 " + " ".join(str(i) for i in ids[:4])


def test_config_validation_and_helpers_full_branches() -> None:
    """Cover every fail-closed branch in config.py (validate, roofline, resolve_head_b_open, weights, RoPE)."""
    bad_cfgs: list[dict[str, Any]] = [
        {"max_seq_len": 0}, {"sink_len": -1}, {"local_window": 0}, {"page_size": 0}, {"page_size": 3},
        {"min_cross_level": -1}, {"b_open": -1}, {"beam_width": 0}, {"rank_r": 0}, {"t_cross": -1},
        {"kv_quant": "fp4"}, {"proj_err_thresh": -0.1}, {"proj_err_thresh": float("nan")},
        {"rms_eps": 0.0}, {"rms_eps": float("inf")}, {"rope_theta": 1.0}, {"rope_theta": float("nan")},
        {"partial_rotary_factor": -0.1}, {"partial_rotary_factor": 1.5}, {"max_regs": 16}, {"max_regs": 256},
        {"threads_per_block": 64}, {"acc_dtype": torch.bfloat16}, {"proj_dtype": torch.int32},
    ]
    for kw in bad_cfgs:
        with pytest.raises(ValueError):
            Phase2BMegakernelConfigV80(**kw).validate()

    # Roofline default config=None + invalid dims
    rep = estimate_phase2b_memory_and_roofline_v80()
    assert rep.launches_per_layer == 2 and rep.total_graph_nodes == 56
    with pytest.raises(ValueError, match="dimensions"):
        estimate_phase2b_memory_and_roofline_v80(n_layers=0)
    with pytest.raises(ValueError, match="dram_gbps"):
        estimate_phase2b_memory_and_roofline_v80(dram_gbps=0.0)
    with pytest.raises(ValueError, match="batch_size"):
        estimate_phase2b_memory_and_roofline_v80(batch_size=0)

    # resolve_head_b_open_v80 & resolve_head_b_open_list_v80 all branches
    dev = torch.device("cpu")
    with pytest.raises(ValueError, match="num_q_heads"):
        resolve_head_b_open_v80(0, 4, device=dev)
    with pytest.raises(ValueError, match="default_b_open"):
        resolve_head_b_open_v80(2, -1, device=dev)
    with pytest.raises(ValueError, match="shape"):
        resolve_head_b_open_v80(2, 4, torch.zeros((3,), dtype=torch.int32), device=dev)
    with pytest.raises(ValueError, match="integer tensor"):
        resolve_head_b_open_v80(2, 4, torch.zeros((2,), dtype=torch.float32), device=dev)
    with pytest.raises(ValueError, match="integer tensor"):
        resolve_head_b_open_v80(2, 4, torch.zeros((2,), dtype=torch.bool), device=dev)
    with pytest.raises(ValueError, match="length"):
        resolve_head_b_open_v80(2, 4, [1, 2, 3], device=dev)
    with pytest.raises(ValueError, match="entries must be >= 0"):
        resolve_head_b_open_v80(2, 4, [1, -2], device=dev)

    r_list = resolve_head_b_open_list_v80([2, 2], [dev, dev], 4, torch.tensor([[1, 2], [3, 4]], dtype=torch.int32))
    assert len(r_list) == 2 and r_list[1].tolist() == [3, 4]
    r_1d = resolve_head_b_open_list_v80([2, 2], [dev, dev], 4, torch.tensor([5, 6], dtype=torch.int32))
    assert r_1d[0].tolist() == [5, 6]
    r_ll = resolve_head_b_open_list_v80([2, 2], [dev, dev], 4, [[1, 1], [2, 2]])
    assert r_ll[1].tolist() == [2, 2]
    with pytest.raises(ValueError, match="1D"):
        resolve_head_b_open_list_v80([2, 2], [dev, dev], 4, torch.zeros((1, 2, 2), dtype=torch.int32))
    with pytest.raises(ValueError, match="list length"):
        resolve_head_b_open_list_v80([2, 2], [dev, dev], 4, [[1, 2]])

    # extract_qwen2_layer_weights_v80 bias=None branch + compute_rope_cos_sin_half_v80 explicit rope_inv_freq
    m_nb = _MiniCausalLM(with_bias=False)
    w_nb = extract_qwen2_layer_weights_v80(m_nb.model.layers[0], num_q_heads=2, num_kv_heads=1, head_dim=16)
    assert w_nb.b_qkv is None and w_nb.kv_dim == 16
    inv = torch.linspace(1.0, 0.01, 8)
    c, s = compute_rope_cos_sin_half_v80(torch.arange(4), 16, rope_inv_freq=inv)
    assert c.shape == (4, 8) and s.shape == (4, 8)


def test_cuda_megakernel_src_mocked_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover can_use_cuda_megakernel_v80 & load_cuda_megakernel_ext_v80 on CPU via deterministic mocks."""
    # CPU real path
    assert not cuda_src_mod.can_use_cuda_megakernel_v80(torch.zeros((2,), dtype=torch.bfloat16))
    assert cuda_src_mod.load_cuda_megakernel_ext_v80() is None

    # Mock CUDA available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert not cuda_src_mod.can_use_cuda_megakernel_v80("not_a_tensor")
    assert not cuda_src_mod.can_use_cuda_megakernel_v80(torch.zeros((2,), dtype=torch.bfloat16))

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    t_bf = torch.zeros((2,), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    t_f32 = torch.zeros((2,), dtype=torch.float32).as_subclass(_FakeCudaTensor)
    assert cuda_src_mod.can_use_cuda_megakernel_v80(t_bf)
    assert not cuda_src_mod.can_use_cuda_megakernel_v80(t_f32)

    # load_cuda_megakernel_ext_v80: build + cache hit + ImportError fallback
    monkeypatch.setattr(cuda_src_mod, "_EXT_CACHE", {})
    calls: list[dict[str, Any]] = []
    sentinel_ext = SimpleNamespace(name="fake_ext")

    def _fake_load_inline(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return sentinel_ext

    fake_cpp = SimpleNamespace(load_inline=_fake_load_inline)
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", fake_cpp)
    ext1 = cuda_src_mod.load_cuda_megakernel_ext_v80(max_regs=80, verbose=False)
    ext2 = cuda_src_mod.load_cuda_megakernel_ext_v80(max_regs=80, verbose=False)
    assert ext1 is sentinel_ext and ext2 is sentinel_ext and len(calls) == 1

    # ImportError branch
    monkeypatch.setattr(cuda_src_mod, "_EXT_CACHE", {})
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", None)
    assert cuda_src_mod.load_cuda_megakernel_ext_v80(max_regs=64) is None


def test_projected_moments_full_branches_and_pure_jacobi() -> None:
    """Cover v_samples pure-device Jacobi basis, 3D/4D/5D Chan merge, rho_perp, INT8, min_cross_level>0, & errors."""
    g = torch.Generator().manual_seed(11)
    with pytest.raises(ValueError, match="Invalid basis dims"):
        build_orthonormal_value_basis_v80(0, 16, 4)
    with pytest.raises(ValueError, match="Invalid basis dims"):
        build_orthonormal_value_basis_v80(2, 16, 32)
    with pytest.raises(ValueError, match="v_samples shape"):
        build_orthonormal_value_basis_v80(2, 16, 4, v_samples=torch.randn((1, 8, 16), generator=g))

    v_samp = torch.randn((2, 24, 16), generator=g, dtype=torch.float32)
    u_jac = build_orthonormal_value_basis_v80(2, 16, 4, v_samples=v_samp, dtype=torch.float64)
    eye = torch.eye(4, dtype=torch.float64).unsqueeze(0).expand(2, 4, 4)
    assert torch.allclose(torch.matmul(u_jac.transpose(-1, -2), u_jac), eye, atol=1e-6)

    # merge_projected_chan_v80: 4D, 3D, 2D error, and rho_perp merge
    rl3 = torch.randn((2, 16, 4), generator=g)
    rr3 = torch.randn((2, 16, 4), generator=g)
    vl3, vr3 = torch.randn((2, 16), generator=g), torch.randn((2, 16), generator=g)
    dl3, dr3 = torch.randn((2, 16), generator=g), torch.randn((2, 16), generator=g)
    rp3, rho3 = merge_projected_chan_v80(
        rl3, rr3, vl3, vr3, dl3, dr3, u_jac.float(),
        rho_perp_left=torch.ones((2,)), rho_perp_right=torch.full((2,), 2.0),
    )
    assert rp3.shape == (2, 16, 4) and rho3 is not None and torch.allclose(rho3, torch.full((2,), 3.0))
    rp4, _ = merge_projected_chan_v80(
        rl3.unsqueeze(0), rr3.unsqueeze(0), vl3.unsqueeze(0), vr3.unsqueeze(0),
        dl3.unsqueeze(0), dr3.unsqueeze(0), u_jac.float(),
    )
    assert rp4.shape == (1, 2, 16, 4)
    with pytest.raises(ValueError, match="3D, 4D, or 5D"):
        merge_projected_chan_v80(torch.zeros((4, 4)), torch.zeros((4, 4)), vl3, vr3, dl3, dr3, u_jac.float())

    # ProjectedDyadicStateV80 errors + min_cross_level=1 (boundary materialization + lvl>min_cross) + int8 + t_new=0
    cfg_ok = Phase2BMegakernelConfigV80(max_seq_len=128, sink_len=0, page_size=16, min_cross_level=1, rank_r=4)
    with pytest.raises(ValueError, match="batch_size"):
        ProjectedDyadicStateV80(batch_size=0, num_kv_heads=2, head_dim=16, config=cfg_ok)
    with pytest.raises(ValueError, match="rank_r"):
        ProjectedDyadicStateV80(batch_size=1, num_kv_heads=2, head_dim=2, config=cfg_ok)
    with pytest.raises(ValueError, match="u_basis shape"):
        ProjectedDyadicStateV80(
            batch_size=1, num_kv_heads=2, head_dim=16, config=cfg_ok, u_basis=torch.zeros((2, 16, 2))
        )

    cfg_i8 = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=0, page_size=16, min_cross_level=1, rank_r=4, kv_quant="int8"
    )
    st_i8 = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=2, head_dim=16, config=cfg_i8, kv_dtype=torch.float32)
    with pytest.raises(ValueError, match="4D"):
        st_i8.append_tokens(torch.zeros((1, 2, 16)), torch.zeros((1, 2, 16)))
    with pytest.raises(ValueError, match="KV dims"):
        st_i8.append_tokens(torch.zeros((2, 2, 4, 16)), torch.zeros((2, 2, 4, 16)))
    with pytest.raises(ValueError, match="max_seq_len"):
        st_i8.append_tokens(torch.zeros((1, 2, 130, 16)), torch.zeros((1, 2, 130, 16)))
    assert st_i8.append_tokens(torch.zeros((1, 2, 0, 16)), torch.zeros((1, 2, 0, 16))) == (0, 0)
    k_64 = torch.randn((1, 2, 64, 16), generator=g)
    v_64 = torch.randn((1, 2, 64, 16), generator=g)
    assert st_i8.append_tokens(k_64, v_64) == (0, 64)
    assert st_i8.nbytes() > 0
    st_i8.reset()
    assert st_i8.host_row_lens == [0]

    # min_cross_level >= num_levels (n_cross_nodes == 0)
    cfg_nocross = Phase2BMegakernelConfigV80(max_seq_len=64, sink_len=0, page_size=16, min_cross_level=10, rank_r=4)
    st_nc = ProjectedDyadicStateV80(
        batch_size=1, num_kv_heads=2, head_dim=16, config=cfg_nocross, kv_dtype=torch.float32
    )
    st_nc.append_tokens(k_64[:, :, :32, :], v_64[:, :, :32, :])
    assert st_nc.n_cross_nodes == 0


def test_megakernel_ops_mocked_cuda_and_graph_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover run_phase2b_layer_v80, scratch, sparse l_off<cross_off, mocked CUDA ext, and mocked CUDAGraph."""
    w = _tiny_weights(d_model=32, d_ff=64, h_q=2, h_kv=1, head_dim=16, with_bias=True, dtype=torch.bfloat16)
    w_nb = _tiny_weights(d_model=32, d_ff=64, h_q=2, h_kv=1, head_dim=16, with_bias=False, dtype=torch.bfloat16)
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=128, sink_len=0, local_window=16, page_size=16, min_cross_level=2, b_open=2,
        beam_width=2, rank_r=4, force_sparse=True, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    st = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg, kv_dtype=torch.bfloat16)
    x = torch.randn((1, 80, 32), dtype=torch.bfloat16)
    c, s = compute_rope_cos_sin_half_v80(torch.arange(80), 16)

    # Input validation & tn==0 & x_out copy path + sparse l_off < cross_start_offset (lines 291-292!)
    with pytest.raises(ValueError, match="3D"):
        run_phase2b_layer_v80(x[0], w, st, c, s, cfg)
    with pytest.raises(ValueError, match="D_model"):
        run_phase2b_layer_v80(torch.zeros((1, 2, 16)), w, st, c[:2], s[:2], cfg)
    assert run_phase2b_layer_v80(x[:, :0, :], w, st, c[:0], s[:0], cfg).shape == (1, 0, 32)
    out_empty = torch.empty((1, 0, 32), dtype=torch.bfloat16)
    assert run_phase2b_layer_v80(x[:, :0, :], w, st, c[:0], s[:0], cfg, x_out=out_empty) is out_empty
    out_buf = torch.empty_like(x)
    y_sp = run_phase2b_layer_v80(x, w, st, c, s, cfg, x_out=out_buf)
    assert y_sp is out_buf and torch.isfinite(y_sp.float()).all()

    # Phase2BLayerScratchV80.allocate both use_int8=True/False and kv_dim=None
    sc_i8 = Phase2BLayerScratchV80.allocate(
        max_m=2, d_model=32, q_dim=32, d_ff=64, device=torch.device("cpu"), dtype=torch.bfloat16, use_int8=True
    )
    sc_bf = Phase2BLayerScratchV80.allocate(
        max_m=2, d_model=32, q_dim=32, d_ff=64, device=torch.device("cpu"), dtype=torch.bfloat16, use_int8=False
    )
    assert sc_i8.kv_tmp_sc.ndim == 3 and sc_bf.kv_tmp_sc.shape == (1,)

    # Mock CUDA megakernel extension & CUDAGraph capture/replay
    launched = {"a": 0, "b": 0}

    def _fake_launch_a(*args: Any) -> None:
        launched["a"] += 1
        row_lens = args[33]
        h_mid = args[37]
        t_new = int(args[46])
        row_lens.add_(t_new)
        h_mid.copy_(args[0].reshape_as(h_mid))

    def _fake_launch_b(*args: Any) -> None:
        launched["b"] += 1
        args[7].copy_(args[0].reshape_as(args[7]))

    fake_ext = SimpleNamespace(launch_a_attn_v80=_fake_launch_a, launch_b_mlp_v80=_fake_launch_b)
    monkeypatch.setattr(ops_mod, "can_use_cuda_megakernel_v80", lambda _x: True)
    monkeypatch.setattr(ops_mod, "load_cuda_megakernel_ext_v80", lambda max_regs=80: fake_ext)

    # Test BF16 & INT8 mocked launch paths (with/without bias, scratch, x_out, head_b_open)
    for kv_q, wt, hbo in (("bf16", w, None), ("int8", w_nb, torch.tensor([1, 2], dtype=torch.int32))):
        cfg_cu = Phase2BMegakernelConfigV80(
            max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
            rank_r=4, kv_quant=kv_q, use_cuda_megakernel=True, use_cuda_graph=True,
        )
        st_cu = ProjectedDyadicStateV80(
            batch_size=1, num_kv_heads=1, head_dim=16, config=cfg_cu, kv_dtype=torch.bfloat16
        )
        xd = torch.randn((1, 2, 32), dtype=torch.bfloat16)
        cd, sd = compute_rope_cos_sin_half_v80(torch.arange(2), 16)
        yd = run_phase2b_layer_v80(xd, wt, st_cu, cd, sd, cfg_cu, head_b_open=hbo)
        assert yd.shape == (1, 2, 32) and st_cu.host_row_lens == [2]

    # Also test ext=None fallback when can_use_cuda_megakernel_v80=True
    monkeypatch.setattr(ops_mod, "load_cuda_megakernel_ext_v80", lambda max_regs=80: None)
    cfg_fb = Phase2BMegakernelConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        rank_r=4, use_cuda_megakernel=True, use_cuda_graph=False,
    )
    st_fb = ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg_fb, kv_dtype=torch.bfloat16)
    y_fb = run_phase2b_layer_v80(xd, w, st_fb, cd, sd, cfg_fb)
    assert y_fb.shape == (1, 2, 32)

    # Phase2BGraphRunnerV80 validation + mocked CUDAGraph capture & replay
    with pytest.raises(ValueError, match="non-empty"):
        Phase2BGraphRunnerV80([], [], cfg_fb)
    monkeypatch.setattr(ops_mod, "load_cuda_megakernel_ext_v80", lambda max_regs=80: fake_ext)

    class _FakeStream:
        def __init__(self, device: Any = None) -> None:
            self.device = device

        def wait_stream(self, _other: Any) -> None:
            return None

    class _FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(device))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda _g: contextlib.nullcontext())

    cfg_g = Phase2BMegakernelConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        rank_r=4, use_cuda_megakernel=True, use_cuda_graph=True,
    )
    st_g = [ProjectedDyadicStateV80(batch_size=1, num_kv_heads=1, head_dim=16, config=cfg_g, kv_dtype=torch.bfloat16)
            for _ in range(2)]
    gr = Phase2BGraphRunnerV80([w, w_nb], st_g, cfg_g)
    gr.set_head_b_open(0, [2, 3])
    gr.set_all_head_b_open([[1, 2], [3, 4]])
    x1 = torch.randn((1, 1, 32), dtype=torch.bfloat16)
    c1, s1 = compute_rope_cos_sin_half_v80(torch.tensor([0]), 16)
    o1 = gr.step(x1, c1, s1)
    o2 = gr.step(x1, c1, s1)  # replay hit!
    assert o1.shape == (1, 1, 32) and o2.shape == (1, 1, 32) and st_g[0].host_row_lens == [2]
    assert gr._graph is not None and gr._graph.replays == 2
    gr.reset_graph()
    assert gr._graph is None
    # Defensive uninitialized static buffer guard
    monkeypatch.setattr(gr, "_capture", lambda *_a: None)
    with pytest.raises(RuntimeError, match="failed to initialize"):
        gr.step(x1, c1, s1)


def test_qwen2_adapter_full_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover validation errors, release_source_qkv (bias & no-bias), set_head_b_open, prefill/decode/eos/cuda events."""
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        rank_r=4, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    with pytest.raises(ValueError, match="CausalLM"):
        Phase2BQwen2RunnerV80(nn.Linear(4, 4), cfg)
    bad_m = _MiniCausalLM()
    bad_m.model.layers = nn.ModuleList([])
    with pytest.raises(ValueError, match="non-empty"):
        Phase2BQwen2RunnerV80(bad_m, cfg)
    bad_geo = _MiniCausalLM()
    bad_geo.config.num_attention_heads = 0
    with pytest.raises(ValueError, match="head geometry"):
        Phase2BQwen2RunnerV80(bad_geo, cfg)

    # release_source_qkv=True with bias=False + no rotary_emb fallback + set_head_b_open + EOS break
    m_nb = _MiniCausalLM(with_bias=False, with_rotary=False)
    r_nb = Phase2BQwen2RunnerV80(m_nb, cfg, release_source_qkv=True)
    r_nb.set_head_b_open(0, [2, 3])
    r_nb.set_all_head_b_open([[1, 2], [2, 1]])
    assert r_nb.roofline_report()["launches_per_layer"] == 2
    with pytest.raises(ValueError, match="input_ids shape"):
        r_nb.prefill(torch.zeros((2, 4), dtype=torch.int64))
    with pytest.raises(ValueError, match="T >= 1"):
        r_nb.prefill(torch.zeros((1, 0), dtype=torch.int64))
    with pytest.raises(ValueError, match="token_ids shape"):
        r_nb.decode_step(torch.zeros((1, 2), dtype=torch.int64))
    # Force EOS hit right after prefill
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    h_last = r_nb.prefill(ids, chunk_size=2)
    first_tok = int(adapter_mod._chunked_argmax_lm_head_v80(h_last[:, 0, :], r_nb.lm_head).item())
    gen_eos = r_nb.generate_greedy(ids, max_new_tokens=5, eos_token_id=first_tok)
    assert int(gen_eos["generated_ids"].size(1)) == 1

    # Mock CUDA event timing + release_source_qkv empty_cache + pf_sc allocation/free branch!
    m_b = _MiniCausalLM(with_bias=True, with_rotary=True)
    monkeypatch.setattr(adapter_mod, "can_use_cuda_megakernel_v80", lambda _x: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d=None: 1024 * 1024)

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self._t = 0.0

        def record(self) -> None:
            self._t = 1.0

        def elapsed_time(self, _other: Any) -> float:
            return 2.5

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    cfg_cu = Phase2BMegakernelConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        rank_r=4, use_cuda_megakernel=True, use_cuda_graph=False,
    )
    r_b = Phase2BQwen2RunnerV80(m_b, cfg_cu, release_source_qkv=True)
    # Exercise prefill pf_sc branch (tensors stay on CPU; run_phase2b_layer_v80 falls back to PyTorch ref)
    monkeypatch.setattr(ops_mod, "can_use_cuda_megakernel_v80", lambda _x: False)
    _ = r_b.prefill(ids, chunk_size=2)
    # Exercise generate_greedy CUDA Event path via device.type == "cuda" shim on runner.device only
    orig_dev = r_b.device
    orig_to = torch.Tensor.to
    orig_ar = torch.arange
    orig_fl = torch.full

    def _safe_to(self: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        if kw.get("device") is not None and getattr(kw["device"], "type", "") == "cuda":
            kw["device"] = orig_dev
        return orig_to(self, *a, **kw)

    def _safe_ar(*a: Any, **kw: Any) -> torch.Tensor:
        if getattr(kw.get("device"), "type", "") == "cuda":
            kw["device"] = orig_dev
        return orig_ar(*a, **kw)

    def _safe_fl(*a: Any, **kw: Any) -> torch.Tensor:
        if getattr(kw.get("device"), "type", "") == "cuda":
            kw["device"] = orig_dev
        return orig_fl(*a, **kw)

    monkeypatch.setattr(torch.Tensor, "to", _safe_to)
    monkeypatch.setattr(torch, "arange", _safe_ar)
    monkeypatch.setattr(torch, "full", _safe_fl)
    r_b.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]
    r_b.config = Phase2BMegakernelConfigV80(
        max_seq_len=64, sink_len=4, local_window=16, page_size=16, min_cross_level=0,
        rank_r=4, use_cuda_megakernel=False, use_cuda_graph=False,
    )
    gen_ev = r_b.generate_greedy(ids, max_new_tokens=3)
    assert gen_ev["prefill_ms"] == 2.5 and gen_ev["peak_vram_gib"] > 0.0


def test_bench_l4_full_branches_mocked(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Cover bench_l4.py (prompt builder, selftest, bench, live_hf w/ YaRN + exact control + depth sweep, main CLI)."""
    tok = _FakeTok()
    with pytest.raises(ValueError, match="needle_depth"):
        bench_mod.build_passkey_prompt_ids_v80(tok, 64, needle_depth=-0.1)
    with pytest.raises(ValueError, match="needle_depth"):
        bench_mod.build_passkey_prompt_ids_v80(tok, 64, needle_depth=0.99)
    ids_ef, _ = bench_mod.build_passkey_prompt_ids_v80(_FakeTok(empty_filler=True), 64, needle_depth=0.5)
    assert ids_ef.shape == (1, 64)

    # _make_qwen25_7b_shape_layer small check
    w_sm = bench_mod._make_qwen25_7b_shape_layer(
        d_model=32, d_ff=64, h_q=2, h_kv=1, head_dim=16, device=torch.device("cpu"), dtype=torch.float32
    )
    assert w_sm.d_model == 32

    # Fail-closed CPU checks
    with pytest.raises(RuntimeError, match="physical CUDA"):
        bench_mod.run_phase2b_selftest_v80("cpu")
    with pytest.raises(RuntimeError, match="CUDA GPU required"):
        bench_mod.run_phase2b_cuda_benchmark_v80()
    with pytest.raises(RuntimeError, match="physical CUDA"):
        bench_mod.run_phase2b_live_hf_v80()

    # Common CUDA-to-CPU shim for exercising selftest, bench, and live_hf end-to-end on CPU!
    cpu_dev = torch.device("cpu")
    orig_device = torch.device

    class _CudaShimDevice:
        def __new__(cls, spec: Any = "cpu", *args: Any, **kwargs: Any) -> Any:
            if isinstance(spec, str) and spec.startswith("cuda"):
                return cpu_dev
            return orig_device(spec, *args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d=None: "Mock-L4")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d=None: 512 * 1024 * 1024)

    # 1. selftest: ext=None failure, normal 4-mode pass, and parity-failure branch
    monkeypatch.setattr(bench_mod, "load_cuda_megakernel_ext_v80", lambda max_regs=80, verbose=True: None)
    monkeypatch.setattr(bench_mod.torch, "device", lambda spec="cpu": SimpleNamespace(type="cuda"))
    with pytest.raises(RuntimeError, match="Failed to compile"):
        bench_mod.run_phase2b_selftest_v80("cuda")

    monkeypatch.setattr(bench_mod, "load_cuda_megakernel_ext_v80", lambda max_regs=80, verbose=True: object())

    orig_st = bench_mod.ProjectedDyadicStateV80
    orig_gr = bench_mod.Phase2BGraphRunnerV80

    def _cpu_make_layer(**kw: Any) -> Phase2BLayerWeightsV80:
        return _tiny_weights(d_model=32, d_ff=64, h_q=8, h_kv=2, head_dim=16, dtype=torch.float32)

    def _cpu_state(*a: Any, **kw: Any) -> ProjectedDyadicStateV80:
        kw["device"] = cpu_dev
        kw["kv_dtype"] = torch.float32
        kw["num_kv_heads"] = 2
        kw["head_dim"] = 16
        return orig_st(*a, **kw)

    def _cpu_randn(shp: tuple[int, ...], *a: Any, **kw: Any) -> torch.Tensor:
        if len(shp) == 3 and shp[-1] in (512, 3584):
            shp = (shp[0], shp[1], 32)
        elif len(shp) == 4 and shp[-1] == 128:
            shp = (shp[0], 2, shp[2], 16)
        elif shp == (2, 64):
            shp = (2, 16)
        kw["device"] = cpu_dev
        kw["dtype"] = torch.float32
        return orig_randn(shp, *a, **kw)

    orig_randn = torch.randn
    orig_arange = torch.arange
    orig_tensor = torch.tensor
    orig_rope = bench_mod.compute_rope_cos_sin_half_v80

    def _cpu_rope(pos: torch.Tensor, hd: int, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return orig_rope(pos.to(cpu_dev), 16, **kw)

    def _cpu_arange(*a: Any, **kw: Any) -> torch.Tensor:
        kw.pop("device", None)
        return orig_arange(*a, **kw)

    def _cpu_tensor(*a: Any, **kw: Any) -> torch.Tensor:
        kw.pop("device", None)
        return orig_tensor(*a, **kw)

    def _cpu_run_layer(x: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        return run_phase2b_layer_pytorch_ref_v80(x.float(), *a, **kw)

    monkeypatch.setattr(bench_mod, "_make_qwen25_7b_shape_layer", _cpu_make_layer)
    monkeypatch.setattr(bench_mod, "ProjectedDyadicStateV80", _cpu_state)
    monkeypatch.setattr(bench_mod, "compute_rope_cos_sin_half_v80", _cpu_rope)
    monkeypatch.setattr(bench_mod, "run_phase2b_layer_v80", _cpu_run_layer)
    monkeypatch.setattr(bench_mod, "run_phase2b_layer_pytorch_ref_v80", _cpu_run_layer)
    monkeypatch.setattr(
        bench_mod, "Phase2BGraphRunnerV80",
        lambda layers, states, cfg, head_b_open=None: orig_gr(
            layers, states,
            Phase2BMegakernelConfigV80(
                max_seq_len=cfg.max_seq_len, sink_len=cfg.sink_len, local_window=cfg.local_window,
                page_size=cfg.page_size, min_cross_level=cfg.min_cross_level, b_open=cfg.b_open,
                beam_width=cfg.beam_width, rank_r=cfg.rank_r, t_cross=cfg.t_cross,
                force_sparse=cfg.force_sparse, kv_quant=cfg.kv_quant,
                use_cuda_megakernel=False, use_cuda_graph=False,
            ),
            head_b_open=head_b_open,
        ),
    )
    monkeypatch.setattr(torch, "randn", _cpu_randn)
    monkeypatch.setattr(torch, "arange", _cpu_arange)
    monkeypatch.setattr(torch, "tensor", _cpu_tensor)
    # Bypass only the `dev.type != "cuda"` guard for selftest by returning a cuda-typed shim for device("cuda")
    orig_to_t = torch.Tensor.to

    def _shim_to(self: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        a2 = tuple(cpu_dev if getattr(v, "type", "") == "cuda" else v for v in a)
        if getattr(kw.get("device"), "type", "") == "cuda":
            kw["device"] = cpu_dev
        if kw.get("dtype") == torch.bfloat16:
            kw["dtype"] = torch.float32
        return orig_to_t(self, *a2, **kw)

    monkeypatch.setattr(torch.Tensor, "to", _shim_to)
    monkeypatch.setattr(
        torch, "device", lambda s="cpu": SimpleNamespace(type="cuda") if s == "cuda" else orig_device(s)
    )

    st_res = bench_mod.run_phase2b_selftest_v80("cuda", max_regs=80)
    assert len(st_res["checks"]) == 6 and all(v["pass"] for v in st_res["checks"].values())
    assert {"bf16_force_sparse_m67_m68", "int8_force_sparse_m67_m68"}.issubset(st_res["checks"].keys())

    # 2. run_phase2b_cuda_benchmark_v80 (with prefill_len > 0!)
    b_res = bench_mod.run_phase2b_cuda_benchmark_v80(
        context_len=32, n_layers=1, decode_steps=2, kv_quant="int8", prefill_len=16
    )
    assert b_res["synthetic_layer_benchmark_only"] is True and b_res["prefill_ms_per_layer"] is not None

    # 3. run_phase2b_live_hf_v80: yarn_factor=4.0 (rope_parameters & rope_scaling), dense TypeError fallback,
    #    decode_exact_control=True, multi-depth sweep, head_b_open, and invalid depth!
    monkeypatch.setattr(torch, "device", _CudaShimDevice)
    monkeypatch.setattr(torch, "randn", orig_randn)
    monkeypatch.setattr(torch, "arange", orig_arange)
    monkeypatch.setattr(torch, "tensor", orig_tensor)
    monkeypatch.setattr(bench_mod, "ProjectedDyadicStateV80", orig_st)
    monkeypatch.setattr(bench_mod, "compute_rope_cos_sin_half_v80", orig_rope)
    monkeypatch.setattr(bench_mod, "run_phase2b_layer_v80", run_phase2b_layer_v80)
    monkeypatch.setattr(bench_mod, "run_phase2b_layer_pytorch_ref_v80", run_phase2b_layer_pytorch_ref_v80)
    monkeypatch.setattr(bench_mod, "Phase2BGraphRunnerV80", orig_gr)
    monkeypatch.setattr(ops_mod, "can_use_cuda_megakernel_v80", lambda _x: False)
    monkeypatch.setattr(adapter_mod, "can_use_cuda_megakernel_v80", lambda _x: False)
    monkeypatch.setattr(
        bench_mod, "Phase2BMegakernelConfigV80",
        lambda **kw: Phase2BMegakernelConfigV80(
            **{**kw, "rank_r": 4, "use_cuda_megakernel": False, "use_cuda_graph": False}
        ),
    )

    def _make_fake_tf(*, use_rope_params: bool, support_ltk: bool) -> Any:
        class _FakeAutoTok:
            @staticmethod
            def from_pretrained(_mid: str) -> Any:
                return _FakeTok()

        class _FakeAutoCfg:
            @staticmethod
            def from_pretrained(_mid: str) -> Any:
                if use_rope_params:
                    return SimpleNamespace(
                        max_position_embeddings=32768, rope_parameters={"rope_theta": 1_000_000.0}
                    )
                return SimpleNamespace(max_position_embeddings=32768, rope_theta=1_000_000.0)

        class _FakeAutoModel:
            @staticmethod
            def from_pretrained(_mid: str, **_kw: Any) -> nn.Module:
                m = _MiniCausalLM(n_layers=1, support_logits_to_keep=support_ltk)
                m.to = lambda _d: m  # type: ignore[method-assign]
                return m

        return SimpleNamespace(
            AutoTokenizer=_FakeAutoTok, AutoConfig=_FakeAutoCfg, AutoModelForCausalLM=_FakeAutoModel
        )

    orig_import = importlib.import_module
    fake_tf1 = _make_fake_tf(use_rope_params=True, support_ltk=False)
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_tf1 if name == "transformers" else orig_import(name, *a, **kw),
    )
    orig_full = torch.full

    def _cpu_full(shp: Any, fill: Any, *a: Any, **kw: Any) -> torch.Tensor:
        if getattr(kw.get("device"), "type", "") == "cuda":
            kw["device"] = cpu_dev
        return orig_full(shp, fill, *a, **kw)

    monkeypatch.setattr(torch, "full", _cpu_full)
    # In bench_l4 live_hf, runner.graph_runner._scratch is passed to run_phase2b_layer_v80 (ignored on CPU ref!)
    res_hf = bench_mod.run_phase2b_live_hf_v80(
        prompt_tokens=64, max_new_tokens=3, kv_quant="int8", t_cross=32, b_open=4, beam_width=2,
        min_cross_level=0, prefill_chunk=32, skip_dense=False, head_b_open=[2, 2],
        decode_exact_control=True, yarn_factor=4.0, needle_depths=[0.1, 0.5],
    )
    assert res_hf["depth_sweep_recall"] == "2/2" and res_hf["exact_decode_control_tok_s"] is not None

    # Second pass: yarn_factor=0.0 + skip_dense=True + support_ltk=True + rope_scaling path + invalid depth
    fake_tf2 = _make_fake_tf(use_rope_params=False, support_ltk=True)
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_tf2 if name == "transformers" else orig_import(name, *a, **kw),
    )
    res_hf2 = bench_mod.run_phase2b_live_hf_v80(
        prompt_tokens=64, max_new_tokens=2, skip_dense=False, yarn_factor=2.0, needle_depth=0.0
    )
    assert res_hf2["dense_decode_tok_s"] is not None
    res_hf3 = bench_mod.run_phase2b_live_hf_v80(
        prompt_tokens=64, max_new_tokens=2, skip_dense=True, yarn_factor=0.0, needle_depth=0.0
    )
    assert res_hf3["dense_decode_tok_s"] is None
    with pytest.raises(ValueError, match="needle_depth"):
        bench_mod.run_phase2b_live_hf_v80(prompt_tokens=64, needle_depths=[1.5])

    # 4. main(argv) CLI default + all flags
    assert bench_mod.main([]) == 0
    out_def = json.loads(capsys.readouterr().out)
    assert "roofline_32k_bf16" in out_def and "roofline_128k_int8" in out_def

    monkeypatch.setattr(bench_mod, "run_phase2b_selftest_v80", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(bench_mod, "run_phase2b_cuda_benchmark_v80", lambda **_kw: {"ok": True})
    monkeypatch.setattr(bench_mod, "run_phase2b_live_hf_v80", lambda **_kw: {"ok": True})
    rc_all = bench_mod.main(
        ["--self-test", "--bench", "--live-hf", "--head-b-open", "2,2", "--needle-depths", "0.1,0.5"]
    )
    assert rc_all == 0
    out_all = json.loads(capsys.readouterr().out)
    assert set(out_all.keys()) == {"self_test", "bench", "live_hf"}
