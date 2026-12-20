# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unit tests for hf_wrapper, split_planner, diagnostics, retrieval_eval, pipeline, and facade."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid import (
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    IntraLayerSplitHFAttentionWrapperV80,
    _compact_mask_pre_hook_v80,
    _extract_key_valid_mask_2d_v80,
    _extract_model_final_hidden_v80,
    _extract_model_pre_and_post_norm_hidden_v80,
    _remove_compact_mask_hook_v80,
    _resolve_hf_layers_v80,
    _run_hf_dense_to_hybrid_pipeline_v80,
    _shift_target_mask_to_pred_positions_v80,
    _validate_hf_full_attn_layer_v80,
    build_matched_byte_split_plan_gpu_v80,
    build_matched_byte_split_plan_v80,
    build_multi_depth_retrieval_probe_batch_v80,
    evaluate_protected_retrieval_em_v80,
    make_default_design_d_params_v80,
    patch_hf_model_dense_to_hybrid_v80,
    run_frozen_mixer_counterfactuals_v80,
    run_three_probe_diagnostic_gpu_v80,
    run_three_probe_diagnostic_suite_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
)


class _MockRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x / rms) * self.weight


class _MockSelfAttn(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_q: int,
        n_kv: int,
        *,
        with_qk_norm: bool = False,
        set_head_dim: bool = True,
    ) -> None:
        super().__init__()
        hd = d_model // n_q
        if set_head_dim:
            self.head_dim = hd
        self.num_heads = n_q
        self.scaling = 1.0 / math.sqrt(float(hd))
        self.q_proj = nn.Linear(d_model, n_q * hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * hd, bias=False)
        self.o_proj = nn.Linear(n_q * hd, d_model, bias=False)
        self.q_norm = _MockRMSNorm(hd) if with_qk_norm else None
        self.k_norm = _MockRMSNorm(hd) if with_qk_norm else None

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        attention_mask: Any = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, None]:
        del position_embeddings, attention_mask, use_cache
        return self.o_proj(self.q_proj(hidden_states)), None


class _MockDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int, *, with_qk_norm: bool = False) -> None:
        super().__init__()
        self.attention_type = "full_attention"
        self.self_attn = _MockSelfAttn(d_model, n_q, n_kv, with_qk_norm=with_qk_norm)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False), nn.SiLU(), nn.Linear(d_model, d_model, bias=False)
        )

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Any = None,
    ) -> Tensor:
        attn_out, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            use_cache=False,
        )
        h = hidden_states + attn_out
        return h + self.mlp(h)


class _MockTextBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_q: int,
        n_kv: int,
        *,
        with_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            layer_types=["full_attention"] * n_layers,
            num_attention_heads=n_q,
        )
        self.head_dim = d_model // n_q
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_MockDecoderLayer(d_model, n_q, n_kv, with_qk_norm=with_qk_norm) for _ in range(n_layers)]
        )
        self.norm = _MockRMSNorm(d_model)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Any = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del use_cache
        h = self.embed_tokens(input_ids)
        bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
        pos = torch.arange(t_len, device=input_ids.device, dtype=h.dtype).unsqueeze(0).expand(bsz, t_len)
        freqs = torch.linspace(0.1, 1.0, self.head_dim, device=input_ids.device, dtype=h.dtype)
        angles = pos.unsqueeze(-1) * freqs.view(1, 1, self.head_dim)
        pos_emb = (torch.cos(angles), torch.sin(angles))
        am_layer = attention_mask.get("full_attention") if isinstance(attention_mask, dict) else attention_mask
        for layer in self.layers:
            h = layer(h, position_embeddings=pos_emb, attention_mask=am_layer)
        return SimpleNamespace(last_hidden_state=self.norm(h))


class _MockCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 16,
        n_layers: int = 2,
        n_q: int = 4,
        n_kv: int = 2,
        *,
        with_qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.model = _MockTextBackbone(vocab_size, d_model, n_layers, n_q, n_kv, with_qk_norm=with_qk_norm)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head


class _MiniByteTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [(b % 120) + 1 for b in text.encode("utf-8")]


def test_hf_wrapper_validation_hooks_and_transactional_patching() -> None:
    torch.manual_seed(41)
    # _extract_key_valid_mask_2d_v80
    assert _extract_key_valid_mask_2d_v80(None, 2, 4) is None
    m_bool = torch.ones((2, 4), dtype=torch.bool)
    assert _extract_key_valid_mask_2d_v80(m_bool, 2, 4) is m_bool
    m_int = torch.tensor([[1, 0, 1, 1], [1, 1, 0, 0]])
    assert _extract_key_valid_mask_2d_v80(m_int, 2, 4).dtype == torch.bool  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="2D Tensor"):
        _extract_key_valid_mask_2d_v80("bad", 2, 4)
    with pytest.raises(ValueError, match="4D attention_mask"):
        _extract_key_valid_mask_2d_v80(torch.ones((2, 1, 4, 4)), 2, 4)
    with pytest.raises(ValueError, match="shape"):
        _extract_key_valid_mask_2d_v80(torch.ones((2, 3)), 2, 4)

    # _compact_mask_pre_hook_v80 all branches
    m_no_lt = nn.Module()
    assert _compact_mask_pre_hook_v80(m_no_lt, (), {}) is None
    m_lt = nn.Module()
    m_lt.config = SimpleNamespace(layer_types=["full_attention"])  # type: ignore[attr-defined]
    assert _compact_mask_pre_hook_v80(m_lt, (), {"attention_mask": {"full_attention": None}}) is None
    with pytest.raises(ValueError, match="Unsupported attention_mask"):
        _compact_mask_pre_hook_v80(m_lt, (), {"attention_mask": torch.ones((1, 1, 4, 4))})
    out_kw = _compact_mask_pre_hook_v80(m_lt, (), {"attention_mask": torch.ones((1, 4))})
    assert out_kw is not None and isinstance(out_kw[1]["attention_mask"], dict)
    out_pos = _compact_mask_pre_hook_v80(m_lt, (torch.zeros((1, 4)), torch.ones((1, 4))), {})
    assert out_pos is not None and isinstance(out_pos[0][1], dict)
    _remove_compact_mask_hook_v80(m_no_lt)

    # _validate_hf_full_attn_layer_v80 rejection branches
    lm = _MockCausalLM(vocab_size=64, d_model=16, n_layers=2, n_q=4, n_kv=2, with_qk_norm=True).eval()
    specs = [
        [GroupRoutingSpecV80(op_mode="exact", window_size=8, sink_tokens=2, rotary_dim=4) for _ in range(2)]
        for _ in range(2)
    ]

    bad_lt = _MockTextBackbone(64, 16, 1, 4, 2)
    bad_lt.config.layer_types = ["linear_attention"]
    with pytest.raises(ValueError, match="layer_type"):
        _validate_hf_full_attn_layer_v80(bad_lt, bad_lt.layers[0], 0, specs[0])

    bad_at = _MockDecoderLayer(16, 4, 2)
    bad_at.attention_type = "sliding_attention"
    with pytest.raises(ValueError, match="attention_type"):
        _validate_hf_full_attn_layer_v80(lm.model, bad_at, 0, specs[0])

    no_sa = nn.Module()
    with pytest.raises(ValueError, match="missing self_attn"):
        _validate_hf_full_attn_layer_v80(lm.model, no_sa, 0, specs[0])

    sw_layer = _MockDecoderLayer(16, 4, 2)
    sw_layer.self_attn.sliding_window = 8  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="sliding_window"):
        _validate_hf_full_attn_layer_v80(lm.model, sw_layer, 0, specs[0])

    miss_p = _MockDecoderLayer(16, 4, 2)
    miss_p.self_attn.v_proj = None  # type: ignore[assignment]
    with pytest.raises(ValueError, match="missing required projection"):
        _validate_hf_full_attn_layer_v80(lm.model, miss_p, 0, specs[0])

    gated_l = _MockDecoderLayer(16, 4, 2)
    gated_l.self_attn.q_proj = nn.Linear(16, 32, bias=False)
    with pytest.raises(ValueError, match="gated/mismatched"):
        _validate_hf_full_attn_layer_v80(lm.model, gated_l, 0, specs[0])

    kv_mis = _MockDecoderLayer(16, 4, 2)
    kv_mis.self_attn.v_proj = nn.Linear(16, 4, bias=False)
    with pytest.raises(ValueError, match="k_proj.out_features"):
        _validate_hf_full_attn_layer_v80(lm.model, kv_mis, 0, specs[0])

    # head_dim <= 0 fallback (valid and invalid)
    no_hd = _MockDecoderLayer(16, 4, 2)
    del no_hd.self_attn.head_dim
    _, hd_fb, _, _ = _validate_hf_full_attn_layer_v80(lm.model, no_hd, 0, specs[0])
    assert hd_fb == 4
    no_hd.self_attn.num_heads = 3
    with pytest.raises(ValueError, match="cannot determine valid head_dim"):
        _validate_hf_full_attn_layer_v80(lm.model, no_hd, 0, specs[0])

    bad_div = _MockDecoderLayer(16, 4, 2)
    bad_div.self_attn.head_dim = 6
    with pytest.raises(ValueError, match="not divisible"):
        _validate_hf_full_attn_layer_v80(lm.model, bad_div, 0, specs[0])

    bad_gqa = _MockDecoderLayer(16, 4, 2)
    bad_gqa.self_attn.k_proj = nn.Linear(16, 12, bias=False)
    bad_gqa.self_attn.v_proj = nn.Linear(16, 12, bias=False)
    with pytest.raises(ValueError, match="invalid GQA"):
        _validate_hf_full_attn_layer_v80(lm.model, bad_gqa, 0, specs[0])

    bad_sc = _MockDecoderLayer(16, 4, 2)
    bad_sc.self_attn.scaling = 0.999
    with pytest.raises(ValueError, match="unsupported attention scaling"):
        _validate_hf_full_attn_layer_v80(lm.model, bad_sc, 0, specs[0])

    # Wrapper init errors + forward with q_norm/k_norm + RoPE + cache/scaling/group errors
    with pytest.raises(ValueError, match="design_d_params len"):
        IntraLayerSplitHFAttentionWrapperV80(lm.model.layers[0].self_attn, 0, specs[0], design_d_params=[None])
    dd_spec = [GroupRoutingSpecV80(op_mode="design_d", window_size=26, sink_tokens=2, write_rank=1, rotary_dim=4)] * 2
    p32 = make_default_design_d_params_v80(
        1, 2, window_size=32, sink_tokens=2, write_rank=1, device=torch.device("cpu")
    )
    with pytest.raises(ValueError, match="B06"):
        IntraLayerSplitHFAttentionWrapperV80(lm.model.layers[0].self_attn, 0, dd_spec, design_d_params=[p32, None])

    w0 = IntraLayerSplitHFAttentionWrapperV80(lm.model.layers[0].self_attn, 0, specs[0])
    w0_bad_len = IntraLayerSplitHFAttentionWrapperV80(lm.model.layers[0].self_attn, 0, specs[0][:1])
    with pytest.raises(ValueError, match="expected 2 group_specs"):
        w0_bad_len(torch.zeros((1, 4, 16)))
    with pytest.raises(ValueError, match="use_cache=False"):
        w0(torch.zeros((1, 4, 16)), past_key_values="cache")
    lm.model.layers[0].self_attn.scaling = 0.123
    with pytest.raises(ValueError, match="scaling"):
        w0(torch.zeros((1, 4, 16)))
    lm.model.layers[0].self_attn.scaling = 0.5

    # Patch, run with attention_mask (triggers q_norm/k_norm + compact mask hook), repatch, and unpatch
    ws = patch_hf_model_dense_to_hybrid_v80(lm, specs, query_tile=4)
    assert len(ws) == 2
    ids = torch.randint(0, 64, (1, 10))
    am = torch.ones((1, 10), dtype=torch.int64)
    h_out = _extract_model_final_hidden_v80(lm, ids, attention_mask=am)
    h_pre, h_post = _extract_model_pre_and_post_norm_hidden_v80(lm, ids, attention_mask=am)
    assert h_out.shape == (10, 16) and h_pre.shape == (10, 16) and torch.allclose(h_out, h_post)

    # Repatch over already-wrapped model (exercises orig = orig.orig_attn + had_prev_hook=True)
    ws2 = patch_hf_model_dense_to_hybrid_v80(lm, specs, query_tile=4)
    assert ws2[0].orig_attn is ws[0].orig_attn
    unpatch_hf_model_dense_to_hybrid_v80(lm)

    # Patch validation & rollback on hook registration failure
    with pytest.raises(ValueError, match="layer_group_specs"):
        patch_hf_model_dense_to_hybrid_v80(lm, specs[:1])
    with pytest.raises(ValueError, match="layer_design_d_params"):
        patch_hf_model_dense_to_hybrid_v80(lm, specs, layer_design_d_params=[None])

    orig_reg = lm.model.register_forward_pre_hook

    def _boom_reg(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("hook failure")

    lm.model.register_forward_pre_hook = _boom_reg  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="hook failure"):
        patch_hf_model_dense_to_hybrid_v80(lm, specs)
    lm.model.register_forward_pre_hook = orig_reg  # type: ignore[method-assign]
    assert not isinstance(lm.model.layers[0].self_attn, IntraLayerSplitHFAttentionWrapperV80)

    # _resolve_hf_layers_v80 direct backbone & unsupported
    tm, lys = _resolve_hf_layers_v80(lm.model)
    assert tm is lm.model and len(lys) == 2
    with pytest.raises(ValueError, match="Unsupported HF model"):
        _resolve_hf_layers_v80(nn.Linear(4, 4))

    # _shift_target_mask_to_pred_positions_v80 & pre/post norm errors
    with pytest.raises(ValueError, match="2D"):
        _shift_target_mask_to_pred_positions_v80(torch.ones((4,), dtype=torch.bool))
    assert _shift_target_mask_to_pred_positions_v80(torch.ones((1, 1), dtype=torch.bool)).tolist() == [[False]]
    lm_nonorm = _MockTextBackbone(64, 16, 1, 4, 2)
    lm_nonorm.norm = None  # type: ignore[assignment]
    with pytest.raises(ValueError, match="no `.norm`"):
        _extract_model_pre_and_post_norm_hidden_v80(lm_nonorm, ids)

    # Hook not firing error path
    class _SkipNormBackbone(_MockTextBackbone):
        def forward(self, input_ids: Tensor, attention_mask: Any = None, use_cache: bool = False) -> SimpleNamespace:
            del attention_mask, use_cache
            return SimpleNamespace(last_hidden_state=self.embed_tokens(input_ids))

    with pytest.raises(RuntimeError, match="Failed to capture"):
        _extract_model_pre_and_post_norm_hidden_v80(_SkipNormBackbone(64, 16, 1, 4, 2), ids)


def test_split_planner_diagnostics_retrieval_and_pipeline_pure_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(43)
    # split_planner: GPU + host wrapper (list & tensor inputs, 2-action & 3-action, errors, infeasible, byte mismatch)
    kl_t = torch.tensor([[0.2, 0.01], [0.15, 0.02]], dtype=torch.float64)
    ret_t = torch.tensor([[0.1, 0.0], [0.05, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="matching 2D"):
        build_matched_byte_split_plan_gpu_v80(kl_t.unsqueeze(0), ret_t)
    with pytest.raises(ValueError, match="nonempty 2D tensor"):
        build_matched_byte_split_plan_v80(torch.empty((0, 2)), torch.empty((0, 2)))
    with pytest.raises(ValueError, match="nonempty 2D table"):
        build_matched_byte_split_plan_v80([], [])

    plan_2act = build_matched_byte_split_plan_v80(
        kl_t, ret_t, n_retained_groups=1, n_w26_groups=0, converted_window=32, head_dim=4
    )
    assert plan_2act["bellman_feasible"] and plan_2act["n_retained_groups"] == 1
    plan_3act = build_matched_byte_split_plan_v80(
        kl_t.tolist(),
        ret_t.tolist(),
        single_group_kl_w26=kl_t.tolist(),
        single_group_ret_w26=ret_t.tolist(),
        n_retained_groups=1,
        n_w26_groups=1,
        converted_window=32,
        head_dim=4,
    )
    assert plan_3act["bellman_feasible"] and plan_3act["n_retained_groups"] == 1

    # Monkeypatch byte mismatch guard
    from chord_v80.dense_to_hybrid import split_planner as sp_mod

    orig_gpu_plan = sp_mod.build_matched_byte_split_plan_gpu_v80

    def _corrupt_bytes(*args: Any, **kwargs: Any) -> Any:
        cert, b_dd, b_dd26, b_ret, uses_three = orig_gpu_plan(*args, **kwargs)
        cert.selected_bytes = cert.selected_bytes + 1
        return cert, b_dd, b_dd26, b_ret, uses_three

    monkeypatch.setattr(sp_mod, "build_matched_byte_split_plan_gpu_v80", _corrupt_bytes)
    with pytest.raises(RuntimeError, match="Certified vs materialized byte mismatch"):
        build_matched_byte_split_plan_v80(kl_t, ret_t, n_retained_groups=1, n_w26_groups=0, head_dim=4)
    monkeypatch.setattr(sp_mod, "build_matched_byte_split_plan_gpu_v80", orig_gpu_plan)

    # retrieval_eval: probe batch error branches + empty filler fallback + EM with & without h_teacher
    tok = _MiniByteTok()
    batch = build_multi_depth_retrieval_probe_batch_v80(tok, seqlen_diag=64, seed=7)
    assert batch["input_ids"].shape == (3, 64)

    class _EmptyFillerTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if "log" in text:
                return []
            return [1, 2]

    batch_ef = build_multi_depth_retrieval_probe_batch_v80(_EmptyFillerTok(), seqlen_diag=64, seed=7)
    assert batch_ef["input_ids"].shape == (3, 64)

    class _EmptySegTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del text, add_special_tokens
            return []

    with pytest.raises(ValueError, match="empty segment"):
        build_multi_depth_retrieval_probe_batch_v80(_EmptySegTok(), seqlen_diag=64)

    class _LongTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1] * (len(text) * 4)

    with pytest.raises(ValueError, match="too short"):
        build_multi_depth_retrieval_probe_batch_v80(_LongTok(), seqlen_diag=64)

    lm = _MockCausalLM(vocab_size=128, d_model=16, n_layers=2, n_q=4, n_kv=2).eval()
    em_no_t = evaluate_protected_retrieval_em_v80(
        lm, batch["input_ids"], batch["protected_token_mask"], vocab_chunk_size=32
    )
    assert "protected_answer_kl" not in em_no_t and "protected_token_em" in em_no_t

    # diagnostics: pair_sites explicit, n_sites <= 8, probe_w26=False, calibrate_design_d=True, wrapped layer 0
    cfg_small = DenseToHybridRecipeConfigV80(
        anatomy_windows=(4, 8),
        sink_tokens=2,
        page_size=16,
        adaptive_window=16,
        query_tile=8,
        key_tile=8,
        vocab_chunk_size=32,
        top_risk_sites=2,
    )
    diag_ps = run_three_probe_diagnostic_suite_v80(
        lm,
        batch["input_ids"][:1, :24],
        cfg_small,
        protected_token_mask=batch["protected_token_mask"][:1, :24],
        max_probe_layers=2,
        probe_w26=False,
        calibrate_design_d=True,
        pair_sites=[(0, 0), (1, 1)],
    )
    assert diag_ps["n_layers_probed"] == 2 and len(diag_ps["probe3_top_risk_sites"]) == 2

    # diagnostics large n_sites > max(8, top_risk_sites) branch (5 layers * 2 kv = 10 sites!)
    lm5 = _MockCausalLM(vocab_size=64, d_model=16, n_layers=5, n_q=4, n_kv=2).eval()
    # Also test already-wrapped layer 0 in run_three_probe_diagnostic_gpu_v80 & run_frozen_mixer_counterfactuals_v80
    ex5 = [
        [
            GroupRoutingSpecV80(op_mode="exact", window_size=8, sink_tokens=2, page_size=16, rotary_dim=4)
            for _ in range(2)
        ]
        for _ in range(5)
    ]
    patch_hf_model_dense_to_hybrid_v80(lm5, ex5, query_tile=4)
    g5 = run_three_probe_diagnostic_gpu_v80(
        lm5, torch.randint(0, 64, (1, 16)), cfg_small, probe_w26=False, calibrate_design_d=False
    )
    assert g5["i_mat_t"].shape == (2, 2)

    # run_frozen_mixer_counterfactuals_v80 without base_routing_grid / h_teacher / head_dim (wrapped lm)
    patch_hf_model_dense_to_hybrid_v80(lm, ex5[:2], query_tile=4)
    cf = run_frozen_mixer_counterfactuals_v80(
        lm, batch["input_ids"][:1, :20], [[True, False], [False, True]], cfg_small, target_cache_seqlen=128
    )
    assert set(cf.keys()) == {"exact", "static_dyadic", "adaptive_full", "adaptive_bounded"}

    # pipeline: all 3 deployment regimes + infeasible fail-closed
    for regime in ("static_frontier", "adaptive_full", "adaptive_bounded"):
        rep = _run_hf_dense_to_hybrid_pipeline_v80(
            lm,
            tok,
            model_name="mock/qwen2",
            dev=torch.device("cpu"),
            run_dtype=torch.float32,
            gpu_name="cpu-mock",
            cc_str="0.0",
            deployment_regime=regime,  # type: ignore[arg-type]
            n_retained_groups=2,
            seqlen_diag=64,
            target_cache_seqlen=256,
            seed=7,
            synthetic_verification_only=True,
        )
        assert rep["equal_byte_split"]["bellman_feasible"] is True
        assert rep["post_conversion_rmsnorm_newton_cg"]["executed"] is True

    # Also test pipeline when norm has no `.weight` (e.g., nn.Identity) -> executed=False
    lm_idnorm = _MockCausalLM(vocab_size=128, d_model=16, n_layers=2, n_q=4, n_kv=2).eval()
    lm_idnorm.model.norm = nn.Identity()  # type: ignore[assignment]
    rep_id = _run_hf_dense_to_hybrid_pipeline_v80(
        lm_idnorm,
        tok,
        model_name="mock/qwen2-idnorm",
        dev=torch.device("cpu"),
        run_dtype=torch.float32,
        gpu_name="cpu-mock",
        cc_str="0.0",
        deployment_regime="static_frontier",
        n_retained_groups=2,
        seqlen_diag=64,
        target_cache_seqlen=256,
        seed=7,
        synthetic_verification_only=True,
    )
    assert rep_id["post_conversion_rmsnorm_newton_cg"]["executed"] is False

    from chord_v80.dense_to_hybrid import pipeline as pipe_mod

    monkeypatch.setattr(
        pipe_mod,
        "build_matched_byte_split_plan_v80",
        lambda *a, **k: {"bellman_feasible": False, "routing_grid": None},
    )
    with pytest.raises(RuntimeError, match="infeasible"):
        _run_hf_dense_to_hybrid_pipeline_v80(
            lm,
            tok,
            model_name="mock/qwen2",
            dev=torch.device("cpu"),
            run_dtype=torch.float32,
            gpu_name="cpu-mock",
            cc_str="0.0",
            n_retained_groups=2,
            seqlen_diag=64,
            target_cache_seqlen=256,
            seed=7,
            synthetic_verification_only=True,
        )


def test_facade_exports_and_live_hf_cpu_fail_closed() -> None:
    import benchmarks.v7_0_transport.dense_to_hybrid_recipe_v80 as facade

    assert hasattr(facade, "run_self_test_v80")
    assert hasattr(facade, "run_synthetic_smoke_v80")
    with pytest.raises(ValueError, match="model_name"):
        facade.run_live_hf_dense_to_hybrid_v80(model_name="  ")
    with pytest.raises(ValueError, match="deployment_regime"):
        facade.run_live_hf_dense_to_hybrid_v80(deployment_regime="bad")  # type: ignore[arg-type]
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="requires CUDA GPU"):
            facade.run_live_hf_dense_to_hybrid_v80(model_name="Qwen/Qwen3.5-0.8B")


def test_optional_real_transformers_selftest_and_smoke() -> None:
    pytest.importorskip("transformers")
    from tests._dense_to_hybrid_selftest import run_self_test_v80, run_synthetic_smoke_v80

    st = run_self_test_v80()
    assert st["all_passed"] is True
    assert st["test8_fake_cuda_purity"]["fake_cuda_purity_traps"] == 0
    sm = run_synthetic_smoke_v80()
    assert sm["all_passed"] is True
