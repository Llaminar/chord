# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, parity, coverage, Astra B01-B14 witness, and 4-dtype FakeCUDA purity tests."""

from __future__ import annotations

import ast
import importlib
import json
import math
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.minimax_vocab.config import CANONICAL_DOMAINS_V80
from chord_v80.minimax_vocab.taxonomy import build_vocab_taxonomy_v80
from chord_v80.numerics.purity_spy import FOUR_DTYPES_V80, run_fakecuda_purity_audit_v80
from chord_v80.vocab_allocation.backbone_obs import (
    apply_layer_group_obs_prune_gpu_v80,
    collect_swiglu_grams_gpu_v80,
    compile_global_group_obs_backbone_v80,
    compute_group_obs_saliencies_gpu_v80,
    discover_swiglu_mlps_v80,
    rank_global_group_obs_gpu_v80,
    restore_swiglu_backbone_v80,
    snapshot_swiglu_backbone_v80,
)
from chord_v80.vocab_allocation.corpus_eval import (
    _safe_ppl,
    collect_vocab_row_weights_gpu_v80,
    evaluate_model_5domain_gpu_v80,
    extract_teacher_lm_head_v80,
    forward_final_hidden_with_optional_vocab_v80,
    load_corpus_from_jsonl_v80,
    load_real_5domain_disjoint_corpora_v80,
    pack_5domain_splits_v80,
    split_disjoint_docs_v80,
    verify_corpus_disjointness_v80,
)
from chord_v80.vocab_allocation.ledgers import (
    AllocationPointSpecV80,
    _check_float,
    _check_int,
    build_qwen35_0p8b_allocation_grid_v80,
    compute_component_interaction_v80,
    fit_convex_allocation_curve_v80,
    lrs_csr_bytes_v80,
    lrs_csr_valid_v80,
    verify_vas_lean_ledgers_v80,
)
from chord_v80.vocab_allocation.lrs_compiler import (
    benchmark_lrs_latency_gpu_v80,
    compile_lrs_vocab_gpu_v80,
)
from chord_v80.vocab_allocation.lrs_vocab import (
    LowRankSparseVocabV80,
    _col_dtype_bytes,
    _req_buf,
    _storage_dtype_bytes,
)
from chord_v80.vocab_allocation.sweep_pipeline import (
    _point_savings_pair,
    run_live_hf_vocab_allocation_v80,
    run_vocab_allocation_sweep_v80,
    save_strict_rfc8259_json_v80,
)
from chord_v80.vocab_allocation.triton_lrs_kernels import (
    TRITON_LRS_KERNEL_SRC,
    _CUDAGraphLrsCacheV80,
    _load_triton_lrs_module_v80,
    can_use_triton_lrs_v80,
    clear_lrs_cuda_graph_cache_v80,
    triton_lrs_embed_lookup_v80,
    triton_lrs_lmhead_tile_v80,
)


class _TinySwiGluLayer(nn.Module):
    def __init__(self, d_model: int, inter: int, *, bias: bool = False) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, inter, bias=bias)
        self.mlp.up_proj = nn.Linear(d_model, inter, bias=bias)
        self.mlp.down_proj = nn.Linear(inter, d_model, bias=bias)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))


class _TinyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 96,
        d_model: int = 24,
        inter: int = 32,
        n_layers: int = 2,
        *,
        mlp_bias: bool = False,
        lm_bias: bool = False,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([_TinySwiGluLayer(d_model, inter, bias=mlp_bias) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=lm_bias)
        self.lm_head_calls = 0
        if not lm_bias:
            self.lm_head.weight = self.model.embed_tokens.weight

        def _inner_fwd(
            input_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> Any:
            _ = (use_cache, return_dict)
            x = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            for layer in self.model.layers:
                x = layer(x)
            return types.SimpleNamespace(last_hidden_state=x)

        self.model.forward = _inner_fwd  # type: ignore[method-assign]

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        self.lm_head_calls += 1
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return self.lm_head(h)


def _make_taxonomy(vocab_size: int = 96) -> Any:
    toks = []
    for i in range(vocab_size):
        if i < vocab_size // 2:
            toks.append(f"word_{i}")
        elif i < (vocab_size * 5) // 8:
            toks.append(f"мир_{i}")
        elif i < (vocab_size * 3) // 4:
            toks.append(f"عرب_{i}")
        elif i < (vocab_size * 7) // 8:
            toks.append(f"नम_{i}")
        else:
            toks.append(f"漢字_{i}")
    return build_vocab_taxonomy_v80(vocab_size, token_strings=toks, device="cpu")


def test_vas_ledgers_physical_storage_b01_b03_n01_n02() -> None:
    res = verify_vas_lean_ledgers_v80(verify_hashes=True)
    assert res["verified"] is True
    assert res["qwen35_0p8b_vas09_fields_verified"] == 19
    assert res["qwen35_4b_vas10_fields_verified"] == 14
    assert len(res["seven_architectures"]) == 7

    # B01 witness: instantiate ALL 6 Qwen3.5-0.8B CSR & Hybrid layouts on meta device and verify EXACT physical bytes!
    grid = build_qwen35_0p8b_allocation_grid_v80()
    assert len(grid) == 6
    assert grid[-1].allow_full_exact_vocab is True
    v_sz, d_h = 248320, 1024
    for pt in grid:
        assert lrs_csr_valid_v80(v_sz, d_h, pt.lrs_csr_rank, pt.lrs_csr_k_nnz)
        csr_mod = LowRankSparseVocabV80(
            mode="csr", vocab_size=v_sz, hidden_size=d_h, rank=pt.lrs_csr_rank, k_nnz=pt.lrs_csr_k_nnz,
            u_mat=torch.empty((v_sz, pt.lrs_csr_rank), device="meta", dtype=torch.bfloat16),
            vt_mat=torch.empty((pt.lrs_csr_rank, d_h), device="meta", dtype=torch.bfloat16),
            row_ptr=torch.empty((v_sz + 1,), device="meta", dtype=torch.int32),
            col_idx=torch.empty((pt.lrs_csr_k_nnz,), device="meta", dtype=torch.uint16),
            vals=torch.empty((pt.lrs_csr_k_nnz,), device="meta", dtype=torch.bfloat16),
        )
        csr_phys = sum(b.numel() * b.element_size() for b in csr_mod.buffers() if b is not None)
        assert csr_phys == csr_mod.deployed_bytes_exact() <= pt.vocab_budget_bytes_bf16

        tail = v_sz - pt.lrs_hybrid_head
        hyb_mod = LowRankSparseVocabV80(
            mode="hybrid", vocab_size=v_sz, hidden_size=d_h,
            rank=pt.lrs_hybrid_rank, k_nnz=pt.lrs_hybrid_k_nnz, head_exact=pt.lrs_hybrid_head,
            head_weight=torch.empty((pt.lrs_hybrid_head, d_h), device="meta", dtype=torch.bfloat16),
            u_mat=torch.empty((tail, pt.lrs_hybrid_rank), device="meta", dtype=torch.bfloat16),
            vt_mat=torch.empty((pt.lrs_hybrid_rank, d_h), device="meta", dtype=torch.bfloat16),
            row_ptr=torch.empty((tail + 1,), device="meta", dtype=torch.int32),
            col_idx=torch.empty((pt.lrs_hybrid_k_nnz,), device="meta", dtype=torch.uint16),
            vals=torch.empty((pt.lrs_hybrid_k_nnz,), device="meta", dtype=torch.bfloat16),
            inv_perm=torch.empty((v_sz,), device="meta", dtype=torch.int32),
        )
        hyb_phys = sum(b.numel() * b.element_size() for b in hyb_mod.buffers() if b is not None)
        assert hyb_phys == hyb_mod.deployed_bytes_exact() <= pt.vocab_budget_bytes_bf16

    # B03 witness: subset A+C retains exact Arm C vocab savings 75,955,200!
    sb_c, sv_c = _point_savings_pair(grid[2], v_sz * d_h)
    assert sv_c == 75955200.0 and sb_c == 190 * 393216.0

    # N02 witness: exact math.fsum cancellation immunity & overflow check
    inter_hi = compute_component_interaction_v80(1e16, 1e16, 1.0)
    assert inter_hi["d_interaction"] == -1.0
    with pytest.raises(ValueError, match="Non-finite"):
        compute_component_interaction_v80(1e308, -1e308, -1e308)

    # B03 scale-invariance witness: at B=150,666,240 with alpha=1e-17, beta=3e-17 -> exact s_opt_frac=0.75 (NOT 0.50!)
    b_real = 150666240.0
    a_small, b_small = 1e-17, 3e-17
    pts_real = [
        {
            "s_backbone": float(pt.core_pruned_params),
            "s_vocab": float(pt.vocab_saved_params),
            "d_backbone": a_small * (float(pt.core_pruned_params) ** 2),
            "d_vocab": b_small * (float(pt.vocab_saved_params) ** 2),
        }
        for pt in grid[:5]
    ]
    fit_real = fit_convex_allocation_curve_v80(pts_real, total_budget=b_real)
    assert abs(fit_real["s_opt_backbone_frac"] - 0.75) < 1e-12
    assert abs(fit_real["alpha_backbone"] - a_small) / a_small < 1e-12
    assert abs(fit_real["beta_vocab"] - b_small) / b_small < 1e-12

    # Exact VAS02 quadratic fit recovery
    alpha_true, beta_true, b_tot = 3.0, 5.0, 8.0
    pts = [
        {"s_backbone": float(s), "d_backbone": alpha_true * (s**2), "d_vocab": beta_true * ((b_tot - s) ** 2)}
        for s in range(1, 8)
    ]
    fit = fit_convex_allocation_curve_v80(pts, total_budget=b_tot)
    assert abs(fit["s_opt_backbone"] - 5.0) < 1e-12
    assert abs(fit["predicted_opt_additive_loss"] - 120.0) < 1e-12

    with pytest.raises(ValueError):
        _check_int(True, "x")
    with pytest.raises(ValueError):
        _check_int(-1, "x", min_val=0)
    with pytest.raises(ValueError):
        _check_int(10, "x", max_val=5)
    with pytest.raises(ValueError):
        _check_float(float("nan"), "x")
    with pytest.raises(ValueError):
        _check_float(True, "x")
    with pytest.raises(ValueError):
        _check_float(-1.0, "x", min_val=0.0)
    with pytest.raises(ValueError):
        _check_float(2.0, "x", max_val=1.0)
    with pytest.raises(ValueError):
        fit_convex_allocation_curve_v80(pts[:1], total_budget=1.0)

    # Ledger mismatch and invalid layout guards
    bad_specs = {
        "vocab_allocation_sparse_ledgers": {
            "qwen35_0p8b_vas09": {k: 1 for k in res["qwen35_0p8b_vas09_checked"]},
            "qwen35_4b_vas10": {k: 1 for k in res["qwen35_4b_vas10_checked"]},
            "seven_arch_bundle_vas07": {"seven_architectures": []},
        }
    }
    with patch("chord_v80.vocab_allocation.ledgers.load_lean_certified_specs", return_value=bad_specs):
        with pytest.raises(ValueError, match="mismatch"):
            verify_vas_lean_ledgers_v80(verify_hashes=False)
    with patch("chord_v80.vocab_allocation.ledgers.lrs_csr_valid_v80", return_value=False):
        with pytest.raises(ValueError, match="validity failed"):
            verify_vas_lean_ledgers_v80(verify_hashes=True)
        with pytest.raises(ValueError, match="CSR layout exceeds"):
            build_qwen35_0p8b_allocation_grid_v80()
    with patch("chord_v80.vocab_allocation.ledgers.lrs_hybrid_valid_v80", return_value=False):
        with pytest.raises(ValueError, match="Hybrid layout exceeds"):
            build_qwen35_0p8b_allocation_grid_v80()


def test_triton_b04_b13_zero_copy_const_and_duplicate_cols() -> None:
    ast.parse(TRITON_LRS_KERNEL_SRC)
    assert can_use_triton_lrs_v80(torch.zeros((4,), dtype=torch.float32)) is False
    clear_lrs_cuda_graph_cache_v80()

    class _FakeKernel:
        def __init__(self, fn: Any) -> None:
            self._fn = fn

        def __getitem__(self, _grid: Any) -> Any:
            return self._fn

    def _mock_embed_tc(ids, u, vt, out, n_tok, v_rows, r_dim, d_dim, **_kw):
        _ = (n_tok, r_dim, d_dim)
        ok = (ids >= 0) & (ids < v_rows)
        safe = torch.where(ok, ids, torch.zeros_like(ids))
        val = torch.matmul(u[safe].to(torch.float32), vt.to(torch.float32))
        out.copy_(torch.where(ok.unsqueeze(-1), val, torch.zeros_like(val)))

    def _mock_csr_embed(ids, rp, ci, va, out, n_tok, v_rows, d_dim, **_kw):
        for m in range(n_tok):
            rid = int(ids[m].item())
            if 0 <= rid < v_rows:
                for p in range(int(rp[rid].item()), int(rp[rid + 1].item())):
                    c = int(ci[p].item())
                    if 0 <= c < d_dim:
                        out[m, c] += float(va[p].item())

    def _mock_csr_lm(ht, rp, ci, va, logits, m_tok, v_tile, d_dim, v_off, **_kw):
        _ = m_tok
        for v in range(v_tile):
            vg = v + v_off
            for p in range(int(rp[vg].item()), int(rp[vg + 1].item())):
                c = int(ci[p].item())
                if 0 <= c < d_dim:
                    logits[:, v] += ht[c, :].to(torch.float32) * float(va[p].item())

    mock_mod = types.SimpleNamespace(
        _triton_lrs_embed_tc_kernel=_FakeKernel(_mock_embed_tc),
        _triton_lrs_csr_embed_add_kernel=_FakeKernel(_mock_csr_embed),
        _triton_lrs_csr_lmhead_add_kernel=_FakeKernel(_mock_csr_lm),
    )

    torch.manual_seed(7)
    w = torch.randn((32, 16), dtype=torch.float32)
    rw = torch.ones((32,), dtype=torch.float64)
    lrs, _ = compile_lrs_vocab_gpu_v80(w, rw, mode="csr", rank=8, k_nnz=48, row_tile=16)
    ids = torch.tensor([0, 5, 17, 31], dtype=torch.int64)
    out_tr = triton_lrs_embed_lookup_v80(
        ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx, lrs.vals, triton_mod=mock_mod
    )
    assert torch.allclose(out_tr, lrs.embed_lookup(ids), atol=1e-5)

    # B04 witness: malformed CSR indices & row_ptr MUST be rejected upfront!
    with pytest.raises(ValueError, match="1D"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr.unsqueeze(0), lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError, match="Invalid CSR index dtypes"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr.to(torch.float32), lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    bad_rp = lrs.row_ptr.clone()
    bad_rp[0] = -1
    with pytest.raises(ValueError, match="Malformed CSR row_ptr"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, bad_rp, lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    bad_rp2 = lrs.row_ptr.clone()
    bad_rp2[-1] = lrs.vals.numel() + 5
    with pytest.raises(ValueError, match="Malformed CSR row_ptr"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, bad_rp2, lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError, match="int32/int64"):
        triton_lrs_embed_lookup_v80(
            ids.to(torch.float32), lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError, match="row_ptr length"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr[:-1], lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError, match="col_idx length"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx[:-1], lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError, match="vals dtype"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx, lrs.vals.to(torch.float16), triton_mod=mock_mod
        )
    with pytest.raises(ValueError, match="same device"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx,
            torch.empty((lrs.vals.numel(),), device="meta", dtype=lrs.vals.dtype), triton_mod=mock_mod,
        )
    # B04 Round 3 witness: col_idx >= d_dim rejected upfront in launcher AND in LowRankSparseVocabV80.__init__!
    bad_ci = lrs.col_idx.clone()
    bad_ci[0] = 16  # == d_dim (OOB!)
    with pytest.raises(ValueError, match="Malformed CSR col_idx"):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr, bad_ci, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError, match="Malformed CSR row_ptr"):
        LowRankSparseVocabV80(
            mode="csr", vocab_size=2, hidden_size=4, rank=2, k_nnz=1,
            u_mat=torch.zeros((2, 2)), vt_mat=torch.zeros((2, 4)),
            row_ptr=torch.tensor([-1, 1, 2], dtype=torch.int32),
            col_idx=torch.tensor([0], dtype=torch.uint16), vals=torch.tensor([1.0]),
        )

    h = torch.randn((6, 16), dtype=torch.float32)
    z = lrs.precompute_z_proj(h)
    ht = lrs.precompute_h_t(h)
    lm_tr = triton_lrs_lmhead_tile_v80(
        h, z, lrs.u_mat[8:20], lrs.row_ptr, lrs.col_idx, lrs.vals, v_row_offset=8, h_t_cache=ht, triton_mod=mock_mod
    )
    assert torch.allclose(lm_tr, lrs.lm_head_logits_tile(h, 8, 20, z_proj_cache=z, h_t_cache=ht), atol=1e-5)
    with pytest.raises(ValueError, match="h_t_cache"):
        triton_lrs_lmhead_tile_v80(
            h, z, lrs.u_mat[:4], lrs.row_ptr, lrs.col_idx, lrs.vals, h_t_cache=h, triton_mod=mock_mod
        )

    # Empty & validation error branches
    assert triton_lrs_embed_lookup_v80(
        torch.empty((0,), dtype=torch.int64), lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx, lrs.vals,
        triton_mod=mock_mod,
    ).shape == (0, 16)
    assert triton_lrs_lmhead_tile_v80(
        h[:0], z[:0], lrs.u_mat[:4], lrs.row_ptr, lrs.col_idx, lrs.vals, triton_mod=mock_mod
    ).shape == (0, 4)
    with pytest.raises(ValueError):
        triton_lrs_embed_lookup_v80(
            ids.unsqueeze(0), lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError):
        triton_lrs_embed_lookup_v80(
            ids, lrs.u_mat, lrs.vt_mat[:-1, :], lrs.row_ptr, lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError):
        triton_lrs_lmhead_tile_v80(
            h.unsqueeze(0), z, lrs.u_mat[:4], lrs.row_ptr, lrs.col_idx, lrs.vals, triton_mod=mock_mod
        )
    with pytest.raises(ValueError):
        triton_lrs_lmhead_tile_v80(
            h, z, lrs.u_mat[:4], lrs.row_ptr, lrs.col_idx, lrs.vals, v_row_offset=30, triton_mod=mock_mod
        )

    # B13 witness: CUDAGraph cache copies ONLY dynamic inputs, NEVER const CSR/factor buffers!
    with pytest.raises(ValueError):
        _CUDAGraphLrsCacheV80(max_entries=0)
    cache = _CUDAGraphLrsCacheV80(max_entries=1)
    assert cache.run_or_capture(("k",), (h,), (w,), lambda x, _c: (x + 1.0,))[0].allclose(h + 1.0)

    class _FakeStream:
        def __init__(self, sid: int = 101) -> None:
            self.cuda_stream = sid

        def wait_stream(self, _other: Any) -> None:
            return None

    class _FakeCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    replays = [0]

    class _FakeGraph:
        def replay(self) -> None:
            replays[0] += 1

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor, *, ptr: int = 1000) -> None:
            self._t = t
            self._ptr = ptr
            self.copies = 0
            self.is_cuda = True
            self.shape = t.shape
            self.dtype = t.dtype
            self.device = torch.device("cpu")

        def data_ptr(self) -> int:
            return self._ptr

        def detach(self) -> _FakeCudaTensor:
            return self

        def clone(self) -> _FakeCudaTensor:
            return _FakeCudaTensor(self._t.clone(), ptr=self._ptr + 1)

        def copy_(self, src: _FakeCudaTensor) -> None:
            self.copies += 1
            self._t.copy_(src._t)

    dyn1 = _FakeCudaTensor(torch.ones((2, 2)), ptr=100)
    dyn2 = _FakeCudaTensor(torch.full((2, 2), 3.0), ptr=200)
    const_big = _FakeCudaTensor(torch.zeros((8, 8)), ptr=9999)
    with (
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(torch.cuda, "current_stream", return_value=_FakeStream(1)),
        patch.object(torch.cuda, "Stream", side_effect=lambda **_kw: _FakeStream(2)),
        patch.object(torch.cuda, "stream", side_effect=lambda _s: _FakeCtx()),
        patch.object(torch.cuda, "CUDAGraph", _FakeGraph),
        patch.object(torch.cuda, "graph", side_effect=lambda _g: _FakeCtx()),
    ):
        (o1,) = cache.run_or_capture(("a",), (dyn1,), (const_big,), lambda x, _c: (x.clone(),))
        (o2,) = cache.run_or_capture(("a",), (dyn2,), (const_big,), lambda x, _c: (x.clone(),))
        (o3,) = cache.run_or_capture(("b",), (dyn1,), (const_big,), lambda x, _c: (x.clone(),))
        assert replays[0] == 3
        assert const_big.copies == 0  # ZERO copies of constant CSR/factor buffers!
        # B13 Round 3 witness: transactional check rejects sparse dynamic input BEFORE mutating static buffer!
        bad_dyn = _FakeCudaTensor(torch.ones((2, 2)), ptr=100)
        bad_dyn.is_sparse = True
        with pytest.raises(ValueError, match="Dynamic input mismatch"):
            cache.run_or_capture(("b",), (bad_dyn,), (const_big,), lambda x, _c: (x.clone(),))
        assert o1._t.allclose(torch.ones((2, 2))) and o2._t.allclose(torch.ones((2, 2)))
        assert o3._t.allclose(torch.ones((2, 2)))
        assert len(cache._slots) == 1
    cache.clear()

    # Loader success, cache hit, k_nnz=0, and import-failure branches
    fake_triton = types.ModuleType("triton")
    with patch.dict(sys.modules, {"triton": fake_triton}):
        m1 = _load_triton_lrs_module_v80("VAL_OK_R2 = 42\n")
        m2 = _load_triton_lrs_module_v80("VAL_OK_R2 = 42\n")
        assert m1 is m2 and m1.VAL_OK_R2 == 42
        fake_cuda_t = types.SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
        with patch("chord_v80.vocab_allocation.triton_lrs_kernels._load_triton_lrs_module_v80", return_value=m1):
            assert can_use_triton_lrs_v80(fake_cuda_t) is True

    lrs0, _ = compile_lrs_vocab_gpu_v80(w, rw, mode="csr", rank=8, k_nnz=0, row_tile=16)
    assert triton_lrs_embed_lookup_v80(
        ids, lrs0.u_mat, lrs0.vt_mat, lrs0.row_ptr, lrs0.col_idx, lrs0.vals, triton_mod=mock_mod
    ).shape == (4, 16)
    assert triton_lrs_lmhead_tile_v80(
        h, lrs0.precompute_z_proj(h), lrs0.u_mat[:8], lrs0.row_ptr, lrs0.col_idx, lrs0.vals, triton_mod=mock_mod
    ).shape == (6, 8)

    orig_import = __import__

    def _block_triton(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "triton":
            raise ImportError("no triton")
        return orig_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_block_triton):
        assert _load_triton_lrs_module_v80("# unique_src_no_triton_r2") is None
        with pytest.raises(RuntimeError):
            triton_lrs_embed_lookup_v80(ids, lrs.u_mat, lrs.vt_mat, lrs.row_ptr, lrs.col_idx, lrs.vals)
        with pytest.raises(RuntimeError):
            triton_lrs_lmhead_tile_v80(h, z, lrs.u_mat[:4], lrs.row_ptr, lrs.col_idx, lrs.vals)


def test_lrs_vocab_b02_b10_n03_n04_and_latency() -> None:
    # B02 witness: exact Astra BF16 counterexample E=[[2,3],[3,4.53125]] MUST NOT worsen lookup error!
    e_bf16 = torch.tensor([[2.0, 3.0], [3.0, 4.53125]], dtype=torch.bfloat16)
    w_bf16 = torch.ones((2,), dtype=torch.float64)
    m_k0, c_k0 = compile_lrs_vocab_gpu_v80(e_bf16, w_bf16, mode="csr", rank=1, k_nnz=0)
    m_k1, c_k1 = compile_lrs_vocab_gpu_v80(e_bf16, w_bf16, mode="csr", rank=1, k_nnz=1)
    ids2 = torch.arange(2, dtype=torch.int64)
    err0 = float(((e_bf16.to(torch.float64) - m_k0.embed_lookup(ids2).to(torch.float64)) ** 2).sum().item())
    err1 = float(((e_bf16.to(torch.float64) - m_k1.embed_lookup(ids2).to(torch.float64)) ** 2).sum().item())
    assert err1 <= err0 + 1e-12
    assert abs(c_k0["weighted_frob_after_sparse"] - err0) < 1e-12
    assert abs(c_k1["weighted_frob_after_sparse"] - err1) < 1e-12
    assert c_k1["vas03_monotone_ok"] is True

    # B02 witness: failed jacobi_eigh_f64 ok=False MUST fail closed!
    with patch(
        "chord_v80.vocab_allocation.lrs_compiler.jacobi_eigh_f64",
        return_value=(torch.zeros(2), torch.eye(2), torch.tensor(False), torch.tensor(1.0), torch.tensor(1.0)),
    ):
        with pytest.raises(RuntimeError, match="jacobi_eigh_f64 failed"):
            compile_lrs_vocab_gpu_v80(e_bf16, w_bf16, mode="csr", rank=1, k_nnz=0)

    # N03 witness: k_nnz >= 2**31 MUST be rejected for signed int32 row_ptr!
    with pytest.raises(ValueError):
        compile_lrs_vocab_gpu_v80(e_bf16, w_bf16, mode="csr", rank=1, k_nnz=1 << 31)

    torch.manual_seed(11)
    v_sz, d_h = 48, 16
    w = torch.randn((v_sz, d_h), dtype=torch.float64)
    b = torch.randn((v_sz,), dtype=torch.float64)
    rw = torch.linspace(1.0, 10.0, v_sz, dtype=torch.float64)
    ids = torch.arange(v_sz, dtype=torch.int64)
    h = torch.randn((5, d_h), dtype=torch.float64)

    # Exact FP64 mode preserves FP64 logit precision (B09!) AND measures BF16 quantization error (B02!)
    mod_ex, cert_ex = compile_lrs_vocab_gpu_v80(w, rw, mode="exact", bias=b)
    assert cert_ex["vas03_identity_err"] == 0.0
    assert cert_ex["weighted_frob_after_sparse"] == 0.0
    _, cert_ex_bf16 = compile_lrs_vocab_gpu_v80(w, rw, mode="exact", storage_dtype=torch.bfloat16)
    assert cert_ex_bf16["weighted_frob_after_sparse"] > 0.0
    _, cert_hyb_q = compile_lrs_vocab_gpu_v80(
        w, rw, mode="hybrid", rank=4, k_nnz=0, head_exact=12, storage_dtype=torch.bfloat16, row_tile=16
    )
    assert cert_hyb_q["vas03_identity_err"] < 1e-10
    assert mod_ex.deployed_bytes_exact() == 8 * v_sz * d_h + 8 * v_sz
    lm_ex = mod_ex.lm_head_logits_tile(h, 0, v_sz)
    assert lm_ex.dtype == torch.float64
    assert torch.allclose(lm_ex, h @ w.t() + b, atol=1e-12)
    assert mod_ex.precompute_z_proj(h) is None

    # CSR mode
    mod_csr, cert_csr = compile_lrs_vocab_gpu_v80(w, rw, mode="csr", rank=6, k_nnz=96, bias=b, row_tile=16)
    assert cert_csr["vas03_monotone_ok"] is True and cert_csr["vas03_identity_err"] < 1e-12
    assert cert_csr["weighted_frob_after_sparse"] < cert_csr["weighted_frob_before_sparse"]
    exp_csr_b = lrs_csr_bytes_v80(v_sz, d_h, 6, 96, val_bytes=8, col_idx_bytes=2, row_ptr_bytes=4) + 8 * v_sz
    assert mod_csr.deployed_bytes_exact() == exp_csr_b
    e_csr = mod_csr.embed_lookup(ids)
    z_csr = mod_csr.precompute_z_proj(h)
    lm_csr = mod_csr.lm_head_logits_tile(h, 4, 28, z_proj_cache=z_csr)
    assert torch.allclose(lm_csr, h @ e_csr[4:28].t() + b[4:28], atol=1e-11)
    assert torch.allclose(mod_csr.lm_head_logits_permuted_tile(h, 4, 28, z_proj_cache=z_csr), lm_csr, atol=1e-12)

    # B10 witness: BF16 Hybrid lm_head_logits_tile vs lm_head_logits_permuted_tile MUST match to 0.0!
    w_b = w.to(torch.bfloat16)
    h_b = h.to(torch.bfloat16)
    mod_hyb, cert_hyb = compile_lrs_vocab_gpu_v80(
        w_b, rw, mode="hybrid", rank=4, k_nnz=64, head_exact=12, bias=b.to(torch.bfloat16), row_tile=16
    )
    assert cert_hyb["vas03_monotone_ok"] is True
    perm_h = mod_hyb.compute_perm_from_inv_perm()
    lm_orig = mod_hyb.lm_head_logits_tile(h_b, 0, v_sz)
    lm_perm = mod_hyb.lm_head_logits_permuted_tile(h_b, 0, v_sz, perm_cache=perm_h)
    assert float((lm_perm - lm_orig[:, perm_h]).abs().max().item()) == 0.0

    # N04 witness: empty permuted tile right at head_exact boundary returns (M, 0) cleanly!
    assert tuple(mod_hyb.lm_head_logits_permuted_tile(h_b, 12, 12).shape) == (5, 0)

    # Edge modes + latency benchmark + error branches
    mod_r0, _ = compile_lrs_vocab_gpu_v80(w.to(torch.float32), rw, mode="csr", rank=0, k_nnz=0)
    assert torch.allclose(mod_r0.embed_lookup(ids), torch.zeros((v_sz, d_h)))
    assert tuple(mod_r0.lm_head_logits_tile(h[:0].to(torch.float32), 0, 4).shape) == (0, 4)
    mod_h0, _ = compile_lrs_vocab_gpu_v80(w.to(torch.float32), rw, mode="hybrid", rank=4, k_nnz=0, head_exact=0)
    assert mod_h0.embed_lookup(ids[:4]).shape == (4, d_h)
    mod_hall, _ = compile_lrs_vocab_gpu_v80(w.to(torch.float32), rw, mode="hybrid", rank=0, k_nnz=0, head_exact=v_sz)
    assert torch.allclose(mod_hall.embed_lookup(ids), w.to(torch.float32), atol=1e-6)
    assert mod_hall.lm_head_logits_tile(h.to(torch.float32), 0, 8).shape == (5, 8)

    lat = benchmark_lrs_latency_gpu_v80(mod_hyb, w_b, batch_tokens=16, lmhead_tile=16, warmup=1, iters=2)
    assert lat["dense_embed_ms"] >= 0.0 and lat["lrs_lmhead_ms"] >= 0.0
    assert _storage_dtype_bytes(torch.bfloat16) == 2
    assert _col_dtype_bytes(torch.int64) == 8 and _col_dtype_bytes(torch.int32) == 4
    with pytest.raises(ValueError):
        _storage_dtype_bytes(torch.int32)
    with pytest.raises(ValueError):
        _col_dtype_bytes(torch.float32)
    with pytest.raises(ValueError):
        compile_lrs_vocab_gpu_v80(w, rw, mode="bogus")
    with pytest.raises(ValueError):
        compile_lrs_vocab_gpu_v80(w.unsqueeze(0), rw)
    with pytest.raises(ValueError):
        compile_lrs_vocab_gpu_v80(w, rw[:-1])
    with pytest.raises(ValueError):
        compile_lrs_vocab_gpu_v80(w, rw, mode="csr", rank=4, k_nnz=v_sz * d_h + 1)
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(mode="bad", vocab_size=8, hidden_size=4, rank=2, k_nnz=0)
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(mode="exact", vocab_size=8, hidden_size=4, rank=4, k_nnz=0)
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(mode="csr", vocab_size=8, hidden_size=4, rank=2, k_nnz=0)
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(
            mode="csr", vocab_size=8, hidden_size=4, rank=2, k_nnz=0,
            u_mat=torch.zeros((7, 2)), vt_mat=torch.zeros((2, 4)),
            row_ptr=torch.zeros((9,), dtype=torch.int32),
            col_idx=torch.empty((0,), dtype=torch.uint16), vals=torch.empty((0,)),
        )
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(
            mode="csr", vocab_size=8, hidden_size=4, rank=2, k_nnz=0,
            u_mat=torch.zeros((8, 2)), vt_mat=torch.zeros((2, 4)),
            row_ptr=torch.zeros((8,), dtype=torch.int32),
            col_idx=torch.empty((0,), dtype=torch.uint16), vals=torch.empty((0,)),
        )
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(
            mode="csr", vocab_size=8, hidden_size=4, rank=2, k_nnz=1,
            u_mat=torch.zeros((8, 2)), vt_mat=torch.zeros((2, 4)),
            row_ptr=torch.zeros((9,), dtype=torch.int32),
            col_idx=torch.empty((0,), dtype=torch.uint16), vals=torch.empty((0,)),
        )
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(
            mode="hybrid", vocab_size=8, hidden_size=4, rank=2, k_nnz=0, head_exact=2,
            u_mat=torch.zeros((6, 2)), vt_mat=torch.zeros((2, 4)),
            row_ptr=torch.zeros((7,), dtype=torch.int32),
            col_idx=torch.empty((0,), dtype=torch.uint16), vals=torch.empty((0,)),
        )
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(
            mode="hybrid", vocab_size=8, hidden_size=4, rank=2, k_nnz=0, head_exact=2,
            u_mat=torch.zeros((6, 2)), vt_mat=torch.zeros((2, 4)),
            row_ptr=torch.zeros((7,), dtype=torch.int32),
            col_idx=torch.empty((0,), dtype=torch.uint16), vals=torch.empty((0,)),
            head_weight=torch.zeros((1, 4)), inv_perm=torch.arange(8),
        )
    with pytest.raises(ValueError):
        LowRankSparseVocabV80(
            mode="exact", vocab_size=8, hidden_size=4, rank=4, k_nnz=0,
            exact_weight=torch.zeros((8, 4)), bias=torch.zeros((7,)),
        )
    with pytest.raises(ValueError):
        mod_csr.lm_head_logits_tile(h[:, :-1], 0, 4)
    with pytest.raises(RuntimeError):
        _req_buf(None, "x")
    assert mod_csr.embed_lookup(torch.empty((0,), dtype=torch.int64)).shape == (0, d_h)


def test_backbone_obs_b05_b06_b12_and_atomic_restore() -> None:
    torch.manual_seed(17)
    model = _TinyCausalLM(vocab_size=64, d_model=16, inter=32, n_layers=2, mlp_bias=True, lm_bias=True)
    model.train(True)  # B06: verify training mode AND exact Parameter identity/requires_grad restored!
    orig_param = model.model.layers[0].mlp.down_proj.weight
    orig_param.requires_grad_(True)
    snap = snapshot_swiglu_backbone_v80(model)

    # B12 witness: calibration Gram collection MUST NOT call lm_head!
    cal = [torch.randint(0, 64, (2, 12), dtype=torch.int64) for _ in range(3)]
    grams = collect_swiglu_grams_gpu_v80(model, cal, max_tokens_per_layer=32)
    assert model.lm_head_calls == 0
    assert set(grams.keys()) == {0, 1}

    # B05 witness: Astra BF16 Gram fixture MUST stay SPD in FP32 and match exact saliencies!
    x_b05 = torch.tensor([[1.0] * 16 + [1.046875] * 16], dtype=torch.bfloat16)
    g_b05 = x_b05.to(torch.float32).t() @ x_b05.to(torch.float32)
    sal_b05, _ = compute_group_obs_saliencies_gpu_v80(torch.ones((1, 32)), g_b05, group_size=16, ridge_frac=1e-2)
    assert abs(float(sal_b05[0].item()) - 0.1602903) < 1e-4
    assert abs(float(sal_b05[1].item()) - 0.1756597) < 1e-4
    with pytest.raises(RuntimeError, match="SPD Cholesky failed"):
        compute_group_obs_saliencies_gpu_v80(torch.ones((1, 8)), torch.full((8, 8), float("nan")), group_size=4)

    refs = discover_swiglu_mlps_v80(model)
    w0 = refs[0].down_proj.weight.detach().to(torch.float64)
    g0 = grams[0].to(torch.float64)
    sal, h_inv = compute_group_obs_saliencies_gpu_v80(w0, g0, group_size=8, ridge_frac=1e-2)
    assert sal.shape == (4,) and bool((sal >= 0.0).all())
    w_uncomp = w0.clone()
    w_uncomp[:, :8] = 0.0
    err_uncomp = float(torch.trace((w_uncomp - w0) @ g0 @ (w_uncomp - w0).t()).item())

    cert_p = apply_layer_group_obs_prune_gpu_v80(refs[0], h_inv, torch.tensor([0]), group_size=8)
    assert cert_p["pruned_channels"] == 8 and cert_p["kept_channels"] == 24
    w_obs = torch.zeros_like(w0)
    w_obs[:, 8:] = refs[0].down_proj.weight.detach().to(torch.float64)
    err_obs = float(torch.trace((w_obs - w0) @ g0 @ (w_obs - w0).t()).item())
    assert err_obs <= err_uncomp + 1e-9

    # B06 witness: exact same Parameter object, requires_grad=True, and per-submodule training flags restored!
    model.model.layers[1].norm.train(False)
    snap_mix = snapshot_swiglu_backbone_v80(model)
    model.eval()
    restore_swiglu_backbone_v80(model, snap_mix)
    assert model.training is True and model.model.layers[1].norm.training is False
    restore_swiglu_backbone_v80(model, snap)
    assert model.model.layers[0].mlp.down_proj.weight is orig_param
    assert model.model.layers[0].mlp.down_proj.weight.requires_grad is True
    assert model.training is True

    c0 = compile_global_group_obs_backbone_v80(model, grams, n_groups_prune=0, group_size=8)
    assert c0["n_groups_pruned"] == 0
    c2 = compile_global_group_obs_backbone_v80(model, grams, n_groups_prune=3, group_size=8)
    assert c2["n_groups_pruned"] == 3 and c2["total_pruned_params"] == 3 * 3 * 16 * 8
    restore_swiglu_backbone_v80(model, snap)

    c_empty = apply_layer_group_obs_prune_gpu_v80(refs[0], h_inv, torch.empty((0,), dtype=torch.int64), group_size=8)
    assert c_empty["pruned_groups"] == 0
    c_cap = compile_global_group_obs_backbone_v80(
        model, grams, n_groups_prune=2, group_size=8, min_kept_groups_per_layer=3
    )
    assert c_cap["n_groups_pruned"] == 2
    restore_swiglu_backbone_v80(model, snap)

    weird_model = nn.Module()
    weird_model.layers = nn.ModuleList([nn.Identity(), nn.Sequential(nn.Linear(4, 4))])
    with pytest.raises(ValueError, match="No SwiGLU"):
        discover_swiglu_mlps_v80(weird_model)
    with pytest.raises(ValueError):
        discover_swiglu_mlps_v80(nn.Linear(4, 4))
    with pytest.raises(ValueError):
        collect_swiglu_grams_gpu_v80(model, [])
    with pytest.raises(ValueError):
        compute_group_obs_saliencies_gpu_v80(w0[0], g0, group_size=8)
    with pytest.raises(ValueError):
        compute_group_obs_saliencies_gpu_v80(w0, g0[:-1, :-1], group_size=8)
    with pytest.raises(ValueError):
        compute_group_obs_saliencies_gpu_v80(w0, g0, group_size=7)
    with pytest.raises(ValueError):
        apply_layer_group_obs_prune_gpu_v80(refs[0], h_inv, torch.arange(4), group_size=8)
    with pytest.raises(ValueError):
        compile_global_group_obs_backbone_v80(model, grams, n_groups_prune=99, group_size=8)
    with pytest.raises(KeyError):
        compile_global_group_obs_backbone_v80(model, {0: grams[0]}, n_groups_prune=1, group_size=8)


def test_real_corpus_b07_b08_b09_and_5domain_eval(tmp_path: Path) -> None:
    docs = [f"Unique real paragraph number {i} with distinct content." for i in range(20)]
    cal, val, test = split_disjoint_docs_v80(["", "   "] + docs + docs[:3])
    assert len(cal) + len(val) + len(test) == 20
    c3, v3, t3 = split_disjoint_docs_v80(docs[:3], cal_frac=0.8, val_frac=0.15)
    assert len(c3) >= 1 and len(t3) >= 1 and len(c3) + len(v3) + len(t3) == 3

    # B07 witness: cross-domain overlap math.cal == code.test MUST be rejected!
    with pytest.raises(ValueError, match="Global cross-domain disjointness"):
        verify_corpus_disjointness_v80(
            {
                "math": {"cal": ["shared_doc"], "val": [], "test": ["m_te"]},
                "code": {"cal": ["c_cal"], "val": [], "test": ["shared_doc"]},
            }
        )
    with pytest.raises(ValueError):
        verify_corpus_disjointness_v80({"prose": {"cal": ["dup"], "val": [], "test": ["dup"]}})
    with pytest.raises(ValueError):
        split_disjoint_docs_v80(["only one"])
    with pytest.raises(ValueError):
        split_disjoint_docs_v80(docs, cal_frac=0.6, val_frac=0.5)

    # B09 witness: true overflow-only PPL (exact at 100 and 709.5; inf on overflow!)
    assert abs(_safe_ppl(100.0) - math.exp(100.0)) / math.exp(100.0) < 1e-12
    assert abs(_safe_ppl(709.5) - math.exp(709.5)) / math.exp(709.5) < 1e-12
    assert math.isinf(_safe_ppl(800.0))

    jl = tmp_path / "corpus.jsonl"
    lines = [""]
    for dom in CANONICAL_DOMAINS_V80:
        for i in range(4):
            lines.append(json.dumps({"domain": dom, "split": "cal", "text": f"{dom} cal doc {i} hello world"}))
            lines.append(json.dumps({"domain": dom, "split": "val", "text": f"{dom} val doc {i} foo bar"}))
            lines.append(json.dumps({"domain": dom, "split": "test", "text": f"{dom} test doc {i} baz qux"}))
    jl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded, prov = load_real_5domain_disjoint_corpora_v80(corpus_jsonl=jl)
    assert prov["synthetic_filler_used"] is False and set(loaded.keys()) == set(CANONICAL_DOMAINS_V80)

    miss_jl = tmp_path / "miss_split.jsonl"
    miss_jl.write_text(json.dumps({"domain": "prose", "split": "cal", "text": "only cal"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing cal/test"):
        load_corpus_from_jsonl_v80(miss_jl)
    with pytest.raises(FileNotFoundError):
        load_corpus_from_jsonl_v80(tmp_path / "missing.jsonl")
    bad_jl = tmp_path / "bad.jsonl"
    bad_jl.write_text(json.dumps({"domain": "unknown", "split": "cal", "text": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_corpus_from_jsonl_v80(bad_jl)

    def _mock_hf(ds_id: str, cfg: str | None = None, *, split: str = "train", streaming: bool = False) -> Any:
        _ = streaming
        if ds_id == "Salesforce/wikitext":
            return [{"text": f"Wiki {split} article {i} " + ("content " * 12)} for i in range(15)]
        if ds_id == "openai/gsm8k":
            return [{"question": f"Math q {split} {i}", "answer": f"Ans {i}"} for i in range(15)]
        if ds_id == "google-research-datasets/mbpp":
            return [{"code": f"def f_{split}_{i}(x):\n    return x + {i}\n"} for i in range(15)]
        if ds_id == "NousResearch/hermes-function-calling-v1":
            raise RuntimeError("transient network error")
        if ds_id == "glaiveai/glaive-function-calling-v2":
            payload = '{"fn":"call","args":{"k":1,"desc":"tool schema payload"}} ' * 3
            return [{"system": f"tool_schema_definition_{i}", "chat": f"{payload} id={i}"} for i in range(30)]
        if ds_id == "wikimedia/wikipedia":
            if cfg == "20231101.fr":
                raise RuntimeError("one language skipped")
            return [{"text": "tiny"}] + [
                {"text": f"LANG_{cfg}_DOC_{i} " + ("multilingual content " * 12)} for i in range(10)
            ]
        raise AssertionError(f"Unexpected ds_id {ds_id}")

    hf_splits, hf_prov = load_real_5domain_disjoint_corpora_v80(
        max_docs_per_lang=8, max_json_docs=24, hf_loader=_mock_hf
    )
    assert hf_prov["synthetic_filler_used"] is False
    # B08 witness: EVERY loaded language appears in BOTH multilingual cal AND held-out test!
    for lg in ("zh", "ru", "ar", "hi", "de"):
        assert any(f"20231101.{lg}" in doc for doc in hf_splits["multilingual"]["cal"])
        assert any(f"20231101.{lg}" in doc for doc in hf_splits["multilingual"]["test"])

    def _mock_hf_primary(ds_id: str, cfg: str | None = None, *, split: str = "train", streaming: bool = False) -> Any:
        if ds_id == "NousResearch/hermes-function-calling-v1":
            payload = '{"fn":"primary_call","args":{"k":1,"desc":"primary tool schema"}} ' * 3
            return [{"a": "short"}] + [{"system": f"p_{i}", "chat": f"{payload} {i}"} for i in range(18)]
        return _mock_hf(ds_id, cfg, split=split, streaming=streaming)

    _, hf_prov2 = load_real_5domain_disjoint_corpora_v80(
        max_docs_per_lang=8, max_json_docs=14, hf_loader=_mock_hf_primary
    )
    assert "NousResearch/hermes-function-calling-v1" in hf_prov2["datasets"]["json"]

    def _fail_json(ds_id: str, cfg: str | None = None, *, split: str = "train", streaming: bool = False) -> Any:
        if "function-calling" in ds_id:
            raise RuntimeError("offline")
        return _mock_hf(ds_id, cfg, split=split, streaming=streaming)

    with pytest.raises(RuntimeError, match="templated filler forbidden"):
        load_real_5domain_disjoint_corpora_v80(hf_loader=_fail_json)

    def _fail_ml(ds_id: str, cfg: str | None = None, *, split: str = "train", streaming: bool = False) -> Any:
        if ds_id == "wikimedia/wikipedia":
            raise RuntimeError("offline")
        return _mock_hf(ds_id, cfg, split=split, streaming=streaming)

    with pytest.raises(RuntimeError, match="templated filler forbidden"):
        load_real_5domain_disjoint_corpora_v80(hf_loader=_fail_ml)

    class _Tok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            # Distinct per-language token bands to verify B08 per-language token quotas!
            for idx_l, tag in enumerate(("20231101.zh", "20231101.ru", "20231101.ar", "20231101.hi", "20231101.de")):
                if tag in txt:
                    return [50 + idx_l] * 24
            return [((ord(ch) + idx) % 48) for idx, ch in enumerate(txt[:48])]

    cal_b, eval_b = pack_5domain_splits_v80(
        _Tok(), hf_splits, seq_len=16, cal_tokens_per_domain=30, eval_tokens_per_domain=25
    )
    # B08 Round 3 witness: ALL 5 loaded languages (tokens 50..54) MUST appear in packed multilingual test batches!
    ml_test_toks = set(torch.cat(eval_b["multilingual"], dim=1).reshape(-1).tolist())
    assert {50, 51, 52, 53, 54}.issubset(ml_test_toks)
    # Empty by_lang fallback check
    empty_splits = {d: {"cal": [""], "val": [], "test": [""], "cal_by_lang": {"zh": []}} for d in CANONICAL_DOMAINS_V80}
    with pytest.raises(ValueError, match="packed empty"):
        pack_5domain_splits_v80(_Tok(), empty_splits)

    # B09 witness: exact FP64 evaluation parity < 1e-13!
    model = _TinyCausalLM(vocab_size=64, d_model=16, inter=32, n_layers=2, lm_bias=True).to(torch.float64).eval()
    w_t, b_t = extract_teacher_lm_head_v80(model)
    tax = _make_taxonomy(64)
    rw = collect_vocab_row_weights_gpu_v80(64, cal_b, device=torch.device("cpu"))
    assert abs(float(rw.sum().item()) - 1.0) < 1e-12

    ev, h_cache = evaluate_model_5domain_gpu_v80(model, w_t, b_t, eval_b, tax, chunk_v=16)
    assert ev["macro_kl_vs_teacher"] < 1e-13
    assert set(h_cache.keys()) == set(CANONICAL_DOMAINS_V80)
    dom0 = CANONICAL_DOMAINS_V80[0]
    b0 = eval_b[dom0][0]
    ce_num = sum(
        float(
            F.cross_entropy(
                model(b)[:, :-1, :].reshape(-1, 64).to(torch.float64),
                b[:, 1:].reshape(-1),
                reduction="sum",
            ).item()
        )
        for b in eval_b[dom0]
    )
    ce_den = sum(int(b.size(0) * (b.size(1) - 1)) for b in eval_b[dom0])
    assert abs(ev["per_domain"][dom0]["nll"] - (ce_num / ce_den)) < 1e-13
    with pytest.raises(ValueError):
        forward_final_hidden_with_optional_vocab_v80(nn.Linear(4, 4), b0)


def test_sweep_pipeline_live_failclosed_n05_and_cli(tmp_path: Path) -> None:
    torch.manual_seed(23)
    v_sz, d_m, inter, g_sz = 64, 16, 32, 8
    model = _TinyCausalLM(vocab_size=v_sz, d_model=d_m, inter=inter, n_layers=2).eval()
    w_orig = model.model.layers[0].mlp.down_proj.weight
    tax = _make_taxonomy(v_sz)
    cal_b = {d: [torch.randint(0, v_sz, (2, 12), dtype=torch.int64)] for d in CANONICAL_DOMAINS_V80}
    eval_b = {d: [torch.randint(0, v_sz, (2, 12), dtype=torch.int64)] for d in CANONICAL_DOMAINS_V80}
    grid = (
        AllocationPointSpecV80("A", 1, 512, 1024, 0.125, 0.5, 4, 64, 16, 4, 48, False, 384, 512),
        AllocationPointSpecV80("B", 2, 1024, 2048, 0.250, 0.0, 8, 32, 32, 8, 32, True, 768, 128),
    )
    rep = run_vocab_allocation_sweep_v80(
        model, cal_b, eval_b, tax, grid,
        vocab_modes=("lowrank_only", "lrs_csr", "lrs_hybrid", "exact"),
        group_size=g_sz, chunk_v=16, row_tile=16, latency_batch_tokens=16, latency_iters=1,
        synthetic_verification_only=True,
    )
    assert model.model.layers[0].mlp.down_proj.weight is w_orig
    assert len(rep["allocation_sweep"]) == 2
    assert "exact" not in rep["allocation_sweep"][0]["vocab_modes"]
    assert "exact" in rep["allocation_sweep"][1]["vocab_modes"]
    assert "lrs_csr" in rep["convex_allocation_fits_vas02"]
    for arm in rep["allocation_sweep"]:
        for vm_rec in arm["vocab_modes"].values():
            mi = vm_rec["interactions_vas01"]["macro_kl"]
            assert abs((mi["d_combined"] - mi["d_backbone"] - mi["d_vocab"]) - mi["d_interaction"]) < 1e-13

    out_p = tmp_path / "report.json"
    save_strict_rfc8259_json_v80(out_p, rep)
    assert json.loads(out_p.read_text(encoding="utf-8"))["schema"] == rep["schema"]
    with pytest.raises(ValueError):
        save_strict_rfc8259_json_v80(tmp_path / "nan.json", {"bad": float("nan")})
    with pytest.raises(ValueError):
        run_vocab_allocation_sweep_v80(model, cal_b, eval_b, tax, ())
    with pytest.raises(ValueError):
        run_vocab_allocation_sweep_v80(model, cal_b, eval_b, tax, grid, vocab_modes=())
    with pytest.raises(ValueError):
        run_vocab_allocation_sweep_v80(model, cal_b, eval_b, tax, grid, vocab_modes=("bad",))

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CPU fail-closed"):
            run_live_hf_vocab_allocation_v80("Qwen/Qwen3.5-0.8B", device="cuda")
    with pytest.raises(RuntimeError, match="CPU fail-closed"):
        run_live_hf_vocab_allocation_v80("Qwen/Qwen3.5-0.8B", device="cpu")

    jl = tmp_path / "live_corpus.jsonl"
    jl_lines = []
    for dom in CANONICAL_DOMAINS_V80:
        for i in range(4):
            jl_lines.append(json.dumps({"domain": dom, "split": "cal", "text": f"{dom} cal text {i} " * 8}))
            jl_lines.append(json.dumps({"domain": dom, "split": "val", "text": f"{dom} val text {i} " * 8}))
            jl_lines.append(json.dumps({"domain": dom, "split": "test", "text": f"{dom} test text {i} " * 8}))
    jl.write_text("\n".join(jl_lines) + "\n", encoding="utf-8")

    class _FakeTok:
        all_special_ids = (0,)

        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [((ord(ch) + i) % v_sz) for i, ch in enumerate(txt[:64])]

        def decode(self, ids: list[int], **_kw: Any) -> str:
            return f"t_{ids[0]}"

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(*_a: Any, **_kw: Any) -> _FakeTok:
            return _FakeTok()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(*_a: Any, **_kw: Any) -> _TinyCausalLM:
            m = _TinyCausalLM(vocab_size=v_sz, d_model=d_m, inter=inter, n_layers=2)
            m.config = types.SimpleNamespace(_commit_hash="deadbeef1234")
            return m

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = _FakeAutoTok  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _FakeAutoModel  # type: ignore[attr-defined]
    orig_device = torch.device

    with (
        patch.dict(sys.modules, {"transformers": fake_tf}),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=0),
        patch.object(torch.cuda, "is_bf16_supported", return_value=False),
        patch(
            "chord_v80.vocab_allocation.sweep_pipeline.torch.device",
            side_effect=lambda *_a, **_k: orig_device("cpu"),
        ),
    ):
        with pytest.raises(ValueError):
            run_live_hf_vocab_allocation_v80("", device="cuda")
        # N05 witness: incompatible model rejected when default 0.8B grid is selected!
        with pytest.raises(ValueError, match="Default VAS09 Qwen3.5-0.8B"):
            run_live_hf_vocab_allocation_v80("mock/wrong_arch", device="cuda", corpus_jsonl=jl)
        with pytest.raises(ValueError, match="No allocation arms"):
            run_live_hf_vocab_allocation_v80(
                "mock/model", device="cuda", corpus_jsonl=jl, allocation_grid=grid, arm_names=("NO_SUCH_ARM",)
            )
        live_out = tmp_path / "live_out.json"
        live_rep = run_live_hf_vocab_allocation_v80(
            "mock/model",
            device="cuda",
            corpus_jsonl=jl,
            vocab_modes=("lrs_csr",),
            seq_len=12,
            cal_tokens_per_domain=22,
            eval_tokens_per_domain=22,
            group_size=g_sz,
            chunk_v=16,
            row_tile=16,
            seeds=(1,),
            output_json=live_out,
            arm_names=("A",),
            allocation_grid=grid,
        )
        assert live_rep["synthetic_verification_only"] is False
        assert live_rep["run_provenance"]["model_revision"] == "deadbeef1234"
        assert live_out.is_file()
        # Cover arm_names=None, output_json=None, and _point_savings_pair fallback branch
        sb_f, sv_f = _point_savings_pair(
            AllocationPointSpecV80("Z", 1, 512, 1024, 0.25, 0.5, 4, 0, 0, 0, 0), 1024
        )
        assert sb_f == 0.25 and sv_f == 0.5
        live_rep2 = run_live_hf_vocab_allocation_v80(
            "mock/model", device="cuda", corpus_jsonl=jl, vocab_modes=("lrs_csr",),
            seq_len=12, cal_tokens_per_domain=22, eval_tokens_per_domain=22,
            group_size=g_sz, chunk_v=16, row_tile=16, seeds=(1,),
            output_json=None, arm_names=None, allocation_grid=grid[:1], model_revision="v1.0-tag",
        )
        assert len(live_rep2["allocation_sweep"]) == 1
        assert live_rep2["run_provenance"]["extra"]["requested_model_revision"] == "v1.0-tag"
        assert live_rep2["run_provenance"]["extra"]["resolved_commit_hash"] == "deadbeef1234"
        # B02 fail-closed check in sweep_pipeline when vas03_monotone_ok=False
        with patch(
            "chord_v80.vocab_allocation.sweep_pipeline.compile_lrs_vocab_gpu_v80",
            return_value=(None, {"vas03_monotone_ok": False}),
        ):
            with pytest.raises(RuntimeError, match="VAS03 monotonicity failed"):
                run_vocab_allocation_sweep_v80(
                    model, cal_b, eval_b, tax, grid[:1], vocab_modes=("lrs_csr",), group_size=g_sz, chunk_v=16
                )

    cli_path = Path(__file__).resolve().parents[1] / "benchmarks" / "v7_0_transport"
    if str(cli_path) not in sys.path:
        sys.path.insert(0, str(cli_path))
    cli_mod = importlib.import_module("vocab_allocation_sparse_v80")
    cli_json = tmp_path / "cli_smoke.json"
    assert cli_mod.main(["--smoke", "--device", "cpu", "--output-json", str(cli_json)]) == 0
    assert json.loads(cli_json.read_text(encoding="utf-8"))["synthetic_verification_only"] is True
    assert cli_mod.main(["--live-hf", "--device", "cpu"]) == 1


def test_fakecuda_4dtype_end_to_end_purity_audit() -> None:
    """Strict 4-dtype (BF16/FP16/FP32/FP64) end-to-end FakeCUDA purity audit (`B11` — ZERO traps!)."""

    def _workload(dev: torch.device, dt: torch.dtype) -> None:
        v_sz, d_h, inter, g_sz = 32, 16, 16, 8
        with torch.device(dev):
            model = _TinyCausalLM(vocab_size=v_sz, d_model=d_h, inter=inter, n_layers=2)
            # Cast module params in-place without triggering swap_tensors on tied weights
            for m in model.modules():
                if isinstance(m, (nn.Linear, nn.Embedding, nn.LayerNorm)):
                    m.weight = nn.Parameter(m.weight.detach().to(dtype=dt), requires_grad=False)
                    if getattr(m, "bias", None) is not None:
                        m.bias = nn.Parameter(m.bias.detach().to(dtype=dt), requires_grad=False)
            model.lm_head.weight = model.model.embed_tokens.weight

        w = model.lm_head.weight.detach()
        b_tok = torch.arange(16, device=dev, dtype=torch.int64).reshape(2, 8)
        cal_b = {"prose": [b_tok]}
        eval_b = {"prose": [b_tok]}
        rw = collect_vocab_row_weights_gpu_v80(v_sz, cal_b, device=dev)

        # Full LRS CSR + Hybrid compile, embed, LM-head, and latency benchmark
        mod_csr, _ = compile_lrs_vocab_gpu_v80(w, rw, mode="csr", rank=4, k_nnz=32, row_tile=16)
        mod_hyb, _ = compile_lrs_vocab_gpu_v80(w, rw, mode="hybrid", rank=4, k_nnz=16, head_exact=8, row_tile=16)
        _ = benchmark_lrs_latency_gpu_v80(mod_hyb, w, batch_tokens=8, lmhead_tile=16, warmup=1, iters=1)

        # Full Group-OBS calibration, global GPU ranking, pruning, snapshot & restore
        snap = snapshot_swiglu_backbone_v80(model)
        grams = collect_swiglu_grams_gpu_v80(model, [b_tok])
        refs = discover_swiglu_mlps_v80(model)
        _masks, _invs = rank_global_group_obs_gpu_v80(refs, grams, n_groups_prune=2, group_size=g_sz)
        _ = compile_global_group_obs_backbone_v80(model, grams, n_groups_prune=2, group_size=g_sz)
        restore_swiglu_backbone_v80(model, snap)

        # Full streamed 5-domain evaluation with Hybrid + CSR vocab_mod on FakeCUDA
        tax = types.SimpleNamespace(
            script_id=torch.zeros((v_sz,), device=dev, dtype=torch.int64),
            frequency_bin=torch.zeros((v_sz,), device=dev, dtype=torch.int64),
        )
        _ev, h_cache = evaluate_model_5domain_gpu_v80(model, w, None, eval_b, tax, vocab_mod=None, chunk_v=16)
        _ = evaluate_model_5domain_gpu_v80(
            model, w, None, eval_b, tax, vocab_mod=mod_csr, teacher_hidden_cache=h_cache, chunk_v=16
        )
        _ = evaluate_model_5domain_gpu_v80(
            model, w, None, eval_b, tax, vocab_mod=mod_hyb, teacher_hidden_cache=h_cache, chunk_v=16
        )

    report = run_fakecuda_purity_audit_v80(_workload, dtypes=FOUR_DTYPES_V80)
    assert report.passed is True, f"FakeCUDA purity failed: {report}"
    assert all(len(v) == 0 for v in report.violations.values())
    assert sum(report.op_counts.values()) > 500
    assert all(report.positive_controls.values())
