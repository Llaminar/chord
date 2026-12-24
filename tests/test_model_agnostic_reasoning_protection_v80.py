# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tests for Lean #70/#72 model-agnostic layer sensitivity discovery, KKT allocation & Bit-Plane SwiGLU."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu import BitPlaneSwiGLUConfigV80
from chord_v80.reasoning_anatomy.model_agnostic_kkt import (
    _resolve_lm_head_and_vocab_v80,
    accumulate_layer_sensitivity_stats_gpu_v80,
    compute_chunked_top2_margins_v80,
    compute_layer_pruning_sensitivity_gpu_v80,
    compute_margin_weights_m70_v80,
    extract_causal_ffn_layers_v80,
    solve_kkt_layer_ffn_budget_m72_v80,
)
from chord_v80.reasoning_anatomy.model_agnostic_protection import (
    apply_bitplane_swiglu_ffn_v80,
    build_kkt_protected_hybrid_view_v80,
    discover_layer_reasoning_sensitivity_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.synthetic_model import build_synthetic_teacher_student_pair_v80

_FORBIDDEN_FAKE_OPS = frozenset(
    {
        "aten._local_scalar_dense.default",
        "aten.lift_fresh.default",
        "aten.lift_fresh_copy.default",
        "aten.nonzero.default",
        "aten.linalg_eigh.default",
        "aten._linalg_svd.default",
        "aten.linalg_qr.default",
        "aten._linalg_solve_ex.default",
    }
)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyHFBlock(nn.Module):
    """Minimal HF-style decoder block with optional shifted orthogonal reasoning signal injection."""

    def __init__(self, d_model: int, d_ff: int, *, orth_probe: bool = False) -> None:
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = _TinySwiGLUMLP(d_model, d_ff)
        self.orth_probe = orth_probe
        self.half_d = d_model // 2

    def forward(self, h: Tensor, is_reason: Tensor | None = None) -> Tensor:
        x_in = self.post_attention_layernorm(h)
        if self.orth_probe and is_reason is not None:
            # At shifted target layers, reasoning occupies the orthogonal upper-half subspace
            # while prose occupies the lower-half subspace (mimicking 87.6% WT2 orthogonality!).
            mask_r = is_reason.to(dtype=x_in.dtype).unsqueeze(-1)
            lo = torch.zeros_like(x_in)
            hi = torch.zeros_like(x_in)
            lo[..., : self.half_d] = x_in[..., : self.half_d]
            hi[..., self.half_d :] = x_in[..., self.half_d :]
            x_in = torch.where(mask_r > 0.5, hi * 3.0, lo * 3.0)
        elif not self.orth_probe:
            # Non-target layers share the exact same lower-half subspace for BOTH prose and reasoning
            x_shared = torch.zeros_like(x_in)
            x_shared[..., : self.half_d] = x_in[..., : self.half_d]
            x_in = x_shared
        return h + self.mlp(x_in)


class _TinyHFCausalLM(nn.Module):
    """Generic HF-like causal LM (model.layers[0..L-1], model.norm, lm_head) with arbitrary depth L."""

    def __init__(
        self,
        *,
        num_layers: int,
        target_orth_layers: set[int],
        vocab_size: int = 64,
        d_model: int = 16,
        d_ff: int = 32,
        accept_use_cache: bool = True,
        seed: int = 17,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.accept_use_cache = accept_use_cache
        self.config = SimpleNamespace(num_hidden_layers=num_layers, hidden_size=d_model, vocab_size=vocab_size)
        embed = nn.Embedding(vocab_size, d_model)
        with torch.no_grad():
            embed.weight.copy_(torch.randn((vocab_size, d_model), generator=gen) * 0.5)
        layers = nn.ModuleList()
        half_d, half_ff = d_model // 2, d_ff // 2
        for li in range(num_layers):
            blk = _TinyHFBlock(d_model, d_ff, orth_probe=(li in target_orth_layers))
            with torch.no_grad():
                # Lower-half neurons read lower-half dims; upper-half neurons read upper-half dims
                blk.mlp.gate_proj.weight.zero_()
                blk.mlp.up_proj.weight.zero_()
                blk.mlp.down_proj.weight.zero_()
                blk.mlp.gate_proj.weight[:half_ff, :half_d] = torch.randn((half_ff, half_d), generator=gen) * 0.5
                blk.mlp.up_proj.weight[:half_ff, :half_d] = torch.randn((half_ff, half_d), generator=gen) * 0.5
                blk.mlp.down_proj.weight[:half_d, :half_ff] = torch.randn((half_d, half_ff), generator=gen) * 0.5
                blk.mlp.gate_proj.weight[half_ff:, half_d:] = torch.randn((half_ff, half_d), generator=gen) * 0.5
                blk.mlp.up_proj.weight[half_ff:, half_d:] = torch.randn((half_ff, half_d), generator=gen) * 0.5
                blk.mlp.down_proj.weight[half_d:, half_ff:] = torch.randn((half_d, half_ff), generator=gen) * 0.5
            layers.append(blk)
        self.model = nn.Module()
        self.model.embed_tokens = embed
        self.model.layers = layers
        self.model.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn((vocab_size, d_model), generator=gen) * 0.4)

    def _run(self, input_ids: Tensor) -> Tensor:
        # Convention in synthetic test: token IDs >= 32 represent reasoning tokens, < 32 prose tokens
        is_reason = input_ids >= 32
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h, is_reason=is_reason)
        return self.model.norm(h)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None, **kwargs: Any) -> Tensor:
        if not self.accept_use_cache and "use_cache" in kwargs:
            raise TypeError("use_cache unsupported")
        _ = attention_mask
        return self._run(input_ids)


class _FakeAuditor(TorchDispatchMode):
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)
        self.traps: list[str] = []
        self.ops = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kw = {} if kwargs is None else kwargs
        self.ops += 1
        op = str(func)
        if op in _FORBIDDEN_FAKE_OPS:
            self.traps.append(op)
        out = func(*args, **kw)
        if (
            isinstance(out, Tensor)
            and out.ndim == 2
            and int(out.shape[-1]) == self.vocab_size
            and 1 < int(out.shape[0]) < self.vocab_size
            and op not in ("aten.embedding.default", "aten.index_select.default")
        ):
            self.traps.append(f"FULL_VOCAB_ALLOC:{op}:{tuple(out.shape)}")
        return out


@pytest.mark.parametrize(
    ("num_layers", "target_layers"),
    [
        (6, {0, 1}),   # Early reasoning circuit
        (8, {3, 4}),   # Middle reasoning circuit
        (10, {8, 9}),  # Late reasoning circuit
    ],
)
def test_blind_shifted_band_discovery_across_depths(num_layers: int, target_layers: set[int]) -> None:
    """Zero hardcoded indices: discovers early, mid, OR late orthogonal reasoning layers across diverse depths."""
    model = _TinyHFCausalLM(num_layers=num_layers, target_orth_layers=target_layers, d_model=16, d_ff=32, seed=41)
    prose_seqs = [[1 + (i + j) % 24 for j in range(12)] for i in range(4)]
    reason_seqs = [[33 + (i + j) % 28 for j in range(12)] for i in range(4)]

    rep = discover_layer_reasoning_sensitivity_v80(
        model,
        prose_seqs,
        reason_seqs,
        target_mean_keep_frac=0.75,
        min_keep_frac=0.50,
        max_keep_frac=1.0,
        probe_prune_keep_frac=0.50,
        grassmann_k=8,
        vocab_chunk_size=19,
        max_protected_layers=len(target_layers),
        width_granularity=4,
    )
    assert rep["n_layers"] == num_layers
    assert set(rep["protected_layers"]) == target_layers
    assert set(rep["ranked_layers_desc"][: len(target_layers)]) == target_layers
    assert rep["kkt_allocation"]["cauchy_schwarz_gain"] > 1.05
    for row in rep["per_layer"]:
        if row["layer_idx"] in target_layers:
            assert row["subspace_orthogonality"] > 0.90
            assert row["pruning_error_ratio"] > 0.90
            assert row["protected"] is True
        else:
            assert row["subspace_orthogonality"] < 0.20
            assert row["protected"] is False


def test_margin_chunked_parity_and_m70_weights() -> None:
    """Tiled top1-top2 margins match dense FP64 logits to <1e-12 with strict M70 weight properties."""
    gen = torch.Generator().manual_seed(11)
    head = nn.Linear(12, 53, bias=True, dtype=torch.float64)
    h = torch.randn((7, 12), generator=gen, dtype=torch.float64)
    dense_z = head(h)
    top2_ref = torch.topk(dense_z, k=2, dim=-1).values
    ref_gap = (top2_ref[:, 0] - top2_ref[:, 1]).clamp_min(0.0)

    chunk_gap = compute_chunked_top2_margins_v80(
        head, h, vocab_size=53, vocab_chunk_size=13, compute_dtype=torch.float64
    )
    assert float((chunk_gap - ref_gap).abs().max().item()) < 1e-12
    assert torch.all(compute_chunked_top2_margins_v80(head, h, vocab_size=1) == 0.0)

    margins = torch.tensor([0.05, 0.5, 2.0, 10.0, float("nan")], dtype=torch.float64)
    mask = torch.tensor([True, True, True, True, False], dtype=torch.bool)
    w_ord = compute_margin_weights_m70_v80(margins, valid_mask=mask, gamma_floor=0.25, max_weight_ratio=2000.0)
    assert float(w_ord[4].item()) == 0.0
    assert abs(float(w_ord[:4].mean().item()) - 1.0) < 1e-12
    assert float(w_ord[0].item()) > float(w_ord[1].item()) > float(w_ord[2].item()) > float(w_ord[3].item())

    w_cap = compute_margin_weights_m70_v80(margins, valid_mask=mask, gamma_floor=0.25, max_weight_ratio=16.0)
    assert float(w_cap[0].item() / w_cap[3].item()) <= 16.0 + 1e-9

    w_unmasked = compute_margin_weights_m70_v80(margins[:4], gamma_floor=0.25, max_weight_ratio=64.0)
    assert abs(float(w_unmasked.mean().item()) - 1.0) < 1e-12

    with pytest.raises(ValueError, match="gamma_floor"):
        compute_margin_weights_m70_v80(margins, gamma_floor=0.0)
    with pytest.raises(ValueError, match="max_weight_ratio"):
        compute_margin_weights_m70_v80(margins, max_weight_ratio=0.5)


def test_kkt_solver_exactness_bounds_and_errors() -> None:
    """Exact Lean #72 KKT allocation satisfies budget, monotonicity, Cauchy-Schwarz gain >= 1, and edge guards."""
    sens = [0.05, 0.05, 0.1, 0.2, 2.5, 4.0, 6.0, 0.1]
    res = solve_kkt_layer_ffn_budget_m72_v80(
        sens,
        layer_costs=[1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.0],
        target_mean_keep_frac=0.72,
        min_keep_frac=0.50,
        max_keep_frac=1.0,
        ffn_dims=[64] * 8,
        width_granularity=8,
    )
    assert abs(res["mean_keep_frac"] - 0.72) < 1e-5
    assert res["cauchy_schwarz_gain"] > 1.05
    assert res["ranked_layers_desc"][:3] == [6, 5, 4]
    assert set(res["protected_layers"]).issuperset({5, 6})
    assert all(d % 8 == 0 and 32 <= d <= 64 for d in res["kkt_ffn_dims"])

    # Boundary & zero-sensitivity regimes
    lo_res = solve_kkt_layer_ffn_budget_m72_v80(sens, target_mean_keep_frac=0.50, min_keep_frac=0.50, max_keep_frac=1.0)
    assert all(x == 0.5 for x in lo_res["keep_fracs"]) and lo_res["protected_layers"] == [6]
    hi_res = solve_kkt_layer_ffn_budget_m72_v80([0.0, 0.0, 0.0], target_mean_keep_frac=1.0, min_keep_frac=0.5)
    assert all(x == 1.0 for x in hi_res["keep_fracs"]) and hi_res["cauchy_schwarz_gain"] == 1.0

    # Validation error paths
    for kw in (
        {"sensitivities": []},
        {"sensitivities": [1.0, 2.0], "layer_costs": [1.0]},
        {"sensitivities": [1.0, 2.0], "layer_costs": [1.0, -2.0]},
        {"sensitivities": [1.0], "min_keep_frac": 0.9, "max_keep_frac": 0.8},
        {"sensitivities": [1.0], "target_mean_keep_frac": 0.4, "min_keep_frac": 0.5},
        {"sensitivities": [1.0], "exponent_p": 0.0},
        {"sensitivities": [1.0], "width_granularity": 0},
        {"sensitivities": [1.0, 2.0], "ffn_dims": [32]},
    ):
        with pytest.raises(ValueError):
            solve_kkt_layer_ffn_budget_m72_v80(**kw)  # type: ignore[arg-type]


def test_bitplane_orthogonal_invariance_hybrid_and_hf_rollback() -> None:
    """Bit-Plane SwiGLU retains 100% neuron support (0 deleted) and eliminates orthogonal pruning collapse."""
    # 1. Standard HF causal LM (all layers AND KKT-selected subset + exact rollback + fallback forward)
    hf_mod = _TinyHFCausalLM(num_layers=6, target_orth_layers={2, 3}, d_model=16, d_ff=32, accept_use_cache=False)
    disc_fb = discover_layer_reasoning_sensitivity_v80(
        hf_mod, [[1, 3, 5, 7]], [[35, 37, 39, 41]], grassmann_k=8, vocab_chunk_size=19, max_protected_layers=2
    )
    assert set(disc_fb["protected_layers"]) == {2, 3}
    ids_r = torch.tensor([[35, 41, 47, 53, 59, 37]], dtype=torch.int64)
    with torch.no_grad():
        y_dense = hf_mod(ids_r)

        cfg = BitPlaneSwiGLUConfigV80(scheme="full_int8", active_frac=1.0, use_triton_b1=False, group_size=16)
        with apply_bitplane_swiglu_ffn_v80(hf_mod, cfg=cfg) as h_all:
            summ = h_all.summary_dict()
            assert summ["mode"] == "all_layers"
            assert summ["converted_layers"] == 6
            assert summ["rank_preserved_fraction"] == 1.0
            assert summ["deleted_neurons"] == 0
            assert summ["max_bitplane_recon_err"] == 0.0
            y_bp = hf_mod(ids_r)
            rel_err = float((y_bp - y_dense).norm().item() / y_dense.norm().clamp_min(1e-12).item())
            assert rel_err < 0.03
            assert h_all.dispatch_counts()["pytorch"] == 6
            h_all.restore()  # idempotent double-restore check
        assert float((hf_mod(ids_r) - y_dense).abs().max().item()) == 0.0

        # KKT subset mode on HF model
        with apply_bitplane_swiglu_ffn_v80(hf_mod, cfg=cfg, layer_indices=[2, 3]) as h_sub:
            assert h_sub.summary_dict()["mode"] == "kkt_hybrid_subset"
            assert h_sub.converted_layer_indices == [2, 3]
            assert float((hf_mod(ids_r) - y_dense).norm().item() / y_dense.norm().clamp_min(1e-12).item()) < 0.03

    # 2. Chord hybrid model + KKT protected pointer-shared view + Bit-Plane on view!
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, ffn_size=32, n_macro_blocks=2, dtype=torch.float32, seed=23
    )
    prose_h = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]]
    reason_h = [[13, 17, 19, 23, 29, 31], [15, 21, 25, 27, 33, 35]]
    disc_h = discover_layer_reasoning_sensitivity_v80(
        t_mod, prose_h, reason_h, grassmann_k=8, vocab_chunk_size=19, max_protected_layers=None
    )
    assert disc_h["n_layers"] == 8
    assert len(disc_h["protected_layers"]) >= 1

    view = build_kkt_protected_hybrid_view_v80(t_mod, s_mod, disc_h["protected_layers"], arm_name="S_KKT_Auto")
    dec_before = StatefulHybridDecoderV80(view, max_seq_len=32, vocab_chunk_size=19, use_cuda_graph=False)
    inp_h = torch.tensor([[3, 7, 11, 17]], dtype=torch.int64)
    y_view_ref = dec_before.prefill(inp_h, dec_before.allocate_cache(1, device=inp_h.device, dtype=torch.float32))
    with apply_bitplane_swiglu_ffn_v80(view, cfg=cfg, layer_indices=disc_h["protected_layers"]) as h_view:
        dec_bp = StatefulHybridDecoderV80(view, max_seq_len=32, vocab_chunk_size=19, use_cuda_graph=False)
        y_view_bp = dec_bp.prefill(inp_h, dec_bp.allocate_cache(1, device=inp_h.device, dtype=torch.float32))
        assert float((y_view_bp - y_view_ref).norm() / y_view_ref.norm().clamp_min(1e-12)) < 0.03
        assert h_view.summary_dict()["deleted_neurons"] == 0
    dec_after = StatefulHybridDecoderV80(view, max_seq_len=32, vocab_chunk_size=19, use_cuda_graph=False)
    y_view_after = dec_after.prefill(inp_h, dec_after.allocate_cache(1, device=inp_h.device, dtype=torch.float32))
    assert float((y_view_after - y_view_ref).abs().max().item()) == 0.0


def test_error_guards_and_edge_cases() -> None:
    """Exercise defensive guards for invalid models, sequences, keep_fracs, and layer indices."""
    hf_mod = _TinyHFCausalLM(num_layers=4, target_orth_layers={1}, d_model=16, d_ff=32)
    with pytest.raises(ValueError, match="Invalid layer_indices"):
        apply_bitplane_swiglu_ffn_v80(hf_mod, layer_indices=[99])
    with pytest.raises(ValueError, match="Invalid layer_indices"):
        apply_bitplane_swiglu_ffn_v80(hf_mod, layer_indices=[])
    with pytest.raises(ValueError, match="sequences must be non-empty"):
        discover_layer_reasoning_sensitivity_v80(hf_mod, [], [[1, 2]])
    with pytest.raises(ValueError, match="length >= 1"):
        discover_layer_reasoning_sensitivity_v80(hf_mod, [[]], [[1, 2]])

    # keep_frac=1.0 -> exact 0.0 pruning error; invalid keep_frac/alpha_orth raise
    g = torch.eye(8, dtype=torch.float64)
    e = torch.ones((16,), dtype=torch.float64)
    wd = torch.ones((8, 16), dtype=torch.float64)
    m_full = compute_layer_pruning_sensitivity_gpu_v80(g, g, e, e, wd, keep_frac=1.0, grassmann_k=4)
    assert float(m_full["pruning_error_ratio"].item()) == 0.0
    with pytest.raises(ValueError, match="keep_frac"):
        compute_layer_pruning_sensitivity_gpu_v80(g, g, e, e, wd, keep_frac=0.0)
    with pytest.raises(ValueError, match="alpha_orth"):
        compute_layer_pruning_sensitivity_gpu_v80(g, g, e, e, wd, alpha_orth=1.5)

    # Non-SwiGLU MLP rejection & missing lm_head rejection
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=8, ffn_size=16, n_macro_blocks=1)
    t_big, _ = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=8, ffn_size=16, n_macro_blocks=2)
    with pytest.raises(ValueError, match="Teacher layers"):
        build_kkt_protected_hybrid_view_v80(t_big, s_mod, [0])
    with pytest.raises(ValueError, match="out-of-range"):
        build_kkt_protected_hybrid_view_v80(t_mod, s_mod, [99])

    orig_mlp = t_mod.macro_blocks[0].attn.mlp
    t_mod.macro_blocks[0].attn.mlp = nn.Identity()
    with pytest.raises(ValueError, match="must expose Linear"):
        extract_causal_ffn_layers_v80(t_mod)
    t_mod.macro_blocks[0].attn.mlp = orig_mlp

    hf_mod.lm_head = None
    with pytest.raises(ValueError, match="lm_head"):
        _resolve_lm_head_and_vocab_v80(hf_mod)

    # Exception rollback in apply_bitplane_swiglu_ffn_v80 restores earlier layers cleanly
    hf_ok = _TinyHFCausalLM(num_layers=3, target_orth_layers={1}, d_model=16, d_ff=32)
    orig_l0 = hf_ok.model.layers[0].mlp
    from chord_v80.reasoning_anatomy import model_agnostic_protection as _map

    real_cls = _map.BitPlaneSwiGLULayerV80
    calls = {"n": 0}

    def _boom_on_second(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected_layer2_fail")
        return real_cls(*args, **kwargs)

    _map.BitPlaneSwiGLULayerV80 = _boom_on_second  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="injected_layer2_fail"):
            apply_bitplane_swiglu_ffn_v80(hf_ok, cfg=BitPlaneSwiGLUConfigV80(group_size=16, use_triton_b1=False))
    finally:
        _map.BitPlaneSwiGLULayerV80 = real_cls  # type: ignore[assignment]
    assert hf_ok.model.layers[0].mlp is orig_l0

    # Forward pass where final_norm hook never fires raises cleanly
    hf_dead = _TinyHFCausalLM(num_layers=2, target_orth_layers={0}, d_model=16, d_ff=32)
    hf_dead._run = lambda ids: torch.zeros((ids.shape[0], ids.shape[1], 16))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="final_norm forward hook"):
        discover_layer_reasoning_sensitivity_v80(hf_dead, [[1, 2]], [[33, 34]], grassmann_k=4, vocab_chunk_size=16)


def test_fakecuda_4dtype_purity_audit() -> None:
    """Zero FakeCUDA traps across bf16/fp16/fp32/fp64 for margins, M70 weights, Gram/sensitivity & Bit-Plane."""
    v_sz = 41
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        t_cpu, _ = build_synthetic_teacher_student_pair_v80(
            vocab_size=v_sz, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float32, seed=31
        )
        with FakeTensorMode(allow_non_fake_inputs=True) as fm:
            with fm:
                dev = torch.device("cuda")
                t_mod = t_cpu.to(device=dev, dtype=dt)
                refs = extract_causal_ffn_layers_v80(t_mod)
                x_pre = torch.randn((2, 6, 16), device=dev, dtype=dt)
                h_flat = torch.randn((6, 16), device=dev, dtype=dt)
                w_m = torch.ones((2, 6), device=dev, dtype=torch.float64)
                gp = torch.zeros((16, 16), device=dev, dtype=torch.float64)
                gr = torch.zeros((16, 16), device=dev, dtype=torch.float64)
                ep = torch.zeros((32,), device=dev, dtype=torch.float64)
                er = torch.zeros((32,), device=dev, dtype=torch.float64)
                cfg = BitPlaneSwiGLUConfigV80(scheme="full_int8", active_frac=0.50, group_size=16, use_triton_b1=False)
                with _FakeAuditor(vocab_size=v_sz) as aud:
                    gap = compute_chunked_top2_margins_v80(t_mod.lm_head, h_flat, vocab_size=v_sz, vocab_chunk_size=16)
                    w70 = compute_margin_weights_m70_v80(gap)
                    accumulate_layer_sensitivity_stats_gpu_v80(x_pre, refs[0].gate_proj, refs[0].up_proj, w_m, gp, ep)
                    accumulate_layer_sensitivity_stats_gpu_v80(
                        x_pre, refs[0].gate_proj, refs[0].up_proj, w70.unsqueeze(0).expand(2, 6), gr, er
                    )
                    _ = compute_layer_pruning_sensitivity_gpu_v80(
                        gp, gr, ep, er, refs[0].down_proj.weight, keep_frac=0.5, grassmann_k=8
                    )
                    with apply_bitplane_swiglu_ffn_v80(t_mod, cfg=cfg, layer_indices=[0, 1]) as h_bp:
                        _ = h_bp.layers[0](x_pre)
                assert aud.traps == [], f"FakeCUDA traps for {dt}: {aud.traps}"
                assert aud.ops > 0
