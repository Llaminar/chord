# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 5A P0-E KV dtype, tree maintenance, multi-layer geometry, and tariff helper tests for transpile_recipe."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.dense_bridge_decode import BridgeDecodeConfigV80
from chord_v80.transpile_recipe import (
    MiniQwen2ConfigV80,
    MiniQwen2ForCausalLMV80,
    MTPConfigV80,
    SelfSpecDecodeConfigV80,
    SharedBasisMTPHeadV80,
    TranspileRecipeConfigV80,
    build_mini_qwen2_v80,
    extract_model_geometry_v80,
    run_lean_guided_transpile_v80,
    self_speculative_generate_v80,
)


def test_round5_p0e_accounting_multilayer_geometry_and_prefill_mode() -> None:
    """Round 5 regressions: multi-layer geometry check, actual KV dtype + tree/rollback exact tariffs, prefill mode."""
    cfg_m = MiniQwen2ConfigV80(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    m_bad = build_mini_qwen2_v80(cfg_m)
    m_bad.model.layers[1].self_attn.k_proj = nn.Linear(32, 8, bias=False)
    with pytest.raises(ValueError, match="Inconsistent k_proj shape on layer 1"):
        extract_model_geometry_v80(m_bad)
    m_bad2 = build_mini_qwen2_v80(cfg_m)
    m_bad2.model.layers[1].mlp.down_proj = nn.Linear(48, 32, bias=False)
    with pytest.raises(ValueError, match="Inconsistent down_proj shape on layer 1"):
        extract_model_geometry_v80(m_bad2)
    m_bad_meta = build_mini_qwen2_v80(cfg_m)
    m_bad_meta.model.layers[1].self_attn.head_dim = 16
    m_bad_meta.model.layers[1].self_attn.num_heads = 2
    m_bad_meta.model.layers[1].self_attn.num_key_value_heads = 1
    with pytest.raises(ValueError, match="Inconsistent head_dim on layer 1"):
        extract_model_geometry_v80(m_bad_meta)
    m_bad_cfg = build_mini_qwen2_v80(cfg_m)
    m_bad_cfg.model.layers[1].self_attn.config = types.SimpleNamespace(num_attention_heads=2, num_key_value_heads=1)
    with pytest.raises(ValueError, match="Inconsistent self_attn.config.num_attention_heads on layer 1"):
        extract_model_geometry_v80(m_bad_cfg)
    m_bad_cfghd = build_mini_qwen2_v80(cfg_m)
    m_bad_cfghd.model.layers[1].self_attn.config = types.SimpleNamespace(head_dim=16)
    with pytest.raises(ValueError, match="Inconsistent self_attn.config.head_dim on layer 1"):
        extract_model_geometry_v80(m_bad_cfghd)
    for comp in ("v_proj", "o_proj", "mlp", "gate_proj", "up_proj", "down_proj"):
        m_l0_miss = build_mini_qwen2_v80(cfg_m)
        if comp in ("v_proj", "o_proj"):
            delattr(m_l0_miss.model.layers[0].self_attn, comp)
        elif comp == "mlp":
            delattr(m_l0_miss.model.layers[0], "mlp")
        else:
            delattr(m_l0_miss.model.layers[0].mlp, comp)
        with pytest.raises(ValueError, match="Layer 0 missing required"):
            extract_model_geometry_v80(m_l0_miss)
    m_miss_k = build_mini_qwen2_v80(cfg_m)
    delattr(m_miss_k.model.layers[1].self_attn, "k_proj")
    with pytest.raises(ValueError, match="Layer 1 missing required self_attn.k_proj"):
        extract_model_geometry_v80(m_miss_k)
    m_miss_mlp = build_mini_qwen2_v80(cfg_m)
    delattr(m_miss_mlp.model.layers[1], "mlp")
    with pytest.raises(ValueError, match="Layer 1 missing required .mlp"):
        extract_model_geometry_v80(m_miss_mlp)
    m_miss_down = build_mini_qwen2_v80(cfg_m)
    delattr(m_miss_down.model.layers[1].mlp, "down_proj")
    with pytest.raises(ValueError, match="Layer 1 missing required mlp.down_proj"):
        extract_model_geometry_v80(m_miss_down)
    m_kv_mismatch = build_mini_qwen2_v80(cfg_m)
    m_kv_mismatch.model.layers[0].self_attn.num_key_value_heads = 1
    with pytest.raises(ValueError, match="Inconsistent KV head geometry on layer 0"):
        extract_model_geometry_v80(m_kv_mismatch)
    m_q_mismatch = build_mini_qwen2_v80(cfg_m)
    m_q_mismatch.model.layers[0].self_attn.num_heads = 2
    with pytest.raises(ValueError, match="Inconsistent Q head geometry on layer 0"):
        extract_model_geometry_v80(m_q_mismatch)
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
    cal = torch.randint(0, 32, (2, 16), generator=torch.Generator().manual_seed(19))
    dc9 = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=9)
    m_bf16 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)
    bc_bf = BridgeDecodeConfigV80(
        max_seq_len=64, page_size=4, local_window=4, min_cross_level=4, kv_dtype=torch.bfloat16, use_cuda_graph=False,
    )
    mc_d0 = MTPConfigV80(gamma=4, active_vocab_m=16, damped_steps=0)
    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    art_bf16 = run_lean_guided_transpile_v80(
        m_bf16, cal, prompt,
        config=TranspileRecipeConfigV80(
            context_len=64, mtp_config=mc_d0, decode_config=dc9, restore_model_after_run=False, bridge_config=bc_bf,
        ),
    )
    d_bf16 = art_bf16.stage3_result
    assert art_bf16.prefill_projection_mode == "sliced_last_token"
    assert art_bf16.to_json_dict()["prefill_projection_mode"] == "sliced_last_token"
    assert d_bf16.traffic_accounting_mode == "executed_logical_operands"
    assert d_bf16.to_dict()["traffic_accounting_mode"] == "executed_logical_operands"
    assert d_bf16.valid_cycle_trace is False and d_bf16.valid_self_draft_cycle_trace is True
    assert d_bf16.analytical_tariff_ledger is not None and d_bf16.analytical_tariff_ledger.verify_kv_read == 8192
    assert d_bf16.verify_cycles == 8 and d_bf16.rollback_replay_forwards == 7
    assert d_bf16.executed_totals.verify_kv_write == 4352 and d_bf16.executed_totals.verify_kv_read >= 2375680
    assert d_bf16.executed_totals.tree_maintenance == 6300
    assert d_bf16.executed_totals.rollback_traffic >= 7 * (37440 + 8192) + 7 * (64 + 128) + 5040
    d_omit = self_speculative_generate_v80(m_bf16, art_bf16.mtp_head, prompt, config=dc9, verify_backbone_bytes=1000)
    assert d_omit.traffic_accounting_mode == "logical_operand_tariff" and d_omit.executed_totals.verify_kv_write == 4352
    assert d_omit.executed_totals.verify_kv_read == d_bf16.executed_totals.verify_kv_read
    assert d_omit.executed_totals.tree_maintenance == 6300
    assert d_omit.executed_totals.rollback_traffic >= 7 * 1000 + sum(range(6, 13)) * 128 + 7 * (64 + 128) + 5040
    m_fp32kv = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)
    dc9_fp = SelfSpecDecodeConfigV80(
        gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=9, slice_prefill_logits=False,
    )
    bc_fp = BridgeDecodeConfigV80(
        max_seq_len=64, page_size=4, local_window=4, min_cross_level=4, kv_dtype=torch.float32, use_cuda_graph=False,
    )
    art_fp32kv = run_lean_guided_transpile_v80(
        m_fp32kv, cal, prompt,
        config=TranspileRecipeConfigV80(
            context_len=64, mtp_config=mc4, decode_config=dc9_fp, restore_model_after_run=False, bridge_config=bc_fp,
        ),
    )
    d_fp32kv = art_fp32kv.stage3_result
    assert art_fp32kv.prefill_projection_mode == "full_prompt"
    assert art_fp32kv.to_json_dict()["prefill_projection_mode"] == "full_prompt"
    assert d_fp32kv.analytical_tariff_ledger is not None and d_fp32kv.analytical_tariff_ledger.verify_kv_read == 16384
    assert d_fp32kv.executed_totals.verify_kv_read >= 2 * d_bf16.executed_totals.verify_kv_read
    assert d_fp32kv.executed_totals.verify_kv_read >= 4751360 and d_fp32kv.executed_totals.verify_kv_write == 8704
    assert d_fp32kv.executed_totals.tree_maintenance == 8220
    assert d_fp32kv.executed_totals.rollback_traffic >= 7 * (37440 + 16384) + 7 * (64 + 256) + 6576
    m_l0 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)
    bc_l0 = BridgeDecodeConfigV80(
        max_seq_len=64, page_size=4, local_window=4, min_cross_level=0, kv_dtype=torch.bfloat16, use_cuda_graph=False,
    )
    art_l0 = run_lean_guided_transpile_v80(
        m_l0, cal, prompt,
        config=TranspileRecipeConfigV80(
            context_len=64, mtp_config=mc4, decode_config=dc9, restore_model_after_run=False, bridge_config=bc_l0,
        ),
    )
    assert art_l0.stage3_result.executed_totals.tree_maintenance == 6300 + 7680
    assert art_l0.stage3_result.analytical_tariff_ledger is not None
    assert art_l0.stage3_result.analytical_tariff_ledger.rollback_traffic == (
        d_bf16.analytical_tariff_ledger.rollback_traffic + 6144 // 8
    )
    assert art_l0.stage3_result.executed_totals.rollback_traffic >= 7 * 37440 + 7 * (64 + 128) + 5040 + 6144
    m_fp32 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    h_fp32 = art_bf16.mtp_head.to(dtype=torch.float32)
    d_fp32 = self_speculative_generate_v80(m_fp32, h_fp32, prompt, config=dc9)
    mtp_params_per_prop = 32 * h_fp32.rank_r + h_fp32.rank_r * h_fp32.feat_dim_n
    assert d_fp32.executed_totals.draft_mtp == d_fp32.total_drafted * (4 * mtp_params_per_prop)
    assert d_fp32.executed_totals.draft_output == d_fp32.total_drafted * (4 * 8 * 32)
    exp_act_fp32 = (
        d_fp32.total_drafted * (2 * 4 * 8 * 32 + 8 * 8 + (h_fp32.feat_dim_n + 2 * h_fp32.rank_r) * 4 + (5 * 32 + 8) * 4)
        + sum(d_fp32.verify_input_lengths) * (2 * 32 + 32) * 4
    )
    assert d_fp32.executed_totals.activation_traffic == exp_act_fp32 and exp_act_fp32 > 0
    assert d_fp32.runtime_ledger.activation_traffic == (exp_act_fp32 + d_fp32.verify_cycles - 1) // d_fp32.verify_cycles
    assert d_fp32.executed_totals.total_traffic >= 864670
    assert d_fp32.executed_totals.verify_output == d_fp32.verify_cycles * (4 * 32 * 32)
    assert d_fp32.executed_totals.verify_input == sum(d_fp32.verify_input_lengths) * (4 * 32)
    assert d_fp32.runtime_ledger.verify_backbone >= 73728 and d_fp32.executed_totals.verify_kv_read > 0
    assert d_fp32.executed_totals.verify_kv_write > sum(d_fp32.verify_input_lengths) * 256
    m_fp64 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float64)
    h_fp64 = art_bf16.mtp_head.to(dtype=torch.float64)
    d_fp64 = self_speculative_generate_v80(m_fp64, h_fp64, prompt, config=dc9)
    assert d_fp64.executed_totals.draft_mtp == d_fp64.total_drafted * (8 * mtp_params_per_prop)
    exp_act_fp64 = (
        d_fp64.total_drafted * (2 * 8 * 8 * 32 + 8 * 8 + (h_fp64.feat_dim_n + 2 * h_fp64.rank_r) * 8 + (5 * 32 + 8) * 8)
        + sum(d_fp64.verify_input_lengths) * (2 * 32 + 32) * 8
    )
    assert d_fp64.executed_totals.activation_traffic == exp_act_fp64
    assert d_fp64.runtime_ledger.activation_traffic == (exp_act_fp64 + d_fp64.verify_cycles - 1) // d_fp64.verify_cycles
    assert d_fp64.executed_totals.total_traffic >= 1966142 and d_fp64.runtime_ledger.verify_backbone >= 147456
    h_r4_32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    assert self_speculative_generate_v80(m_fp32, h_r4_32, prompt, config=dc9).executed_totals.total_traffic >= 864670
    h_r4_64 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float64)
    assert self_speculative_generate_v80(m_fp64, h_r4_64, prompt, config=dc9).executed_totals.total_traffic >= 1662462
    # R10 Fractional per-cycle rounding killer (46,944 / 5 -> ceil=9,389 != floor=9,388; kills floor-div mutant!)
    dc_fr = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=6)
    d_frac = self_speculative_generate_v80(m_fp32, h_r4_32, prompt, config=dc_fr)
    assert d_frac.verify_cycles == 5 and d_frac.executed_totals.activation_traffic == 46944
    assert d_frac.executed_totals.activation_traffic % d_frac.verify_cycles == 4
    assert d_frac.runtime_ledger.activation_traffic == 9389
    # R10 Equal-width mixed-dtype cast regression: FP16 model (d=512, hd=128, C=1) + BF16 MTP head vs FP16/FP16!
    cfg_big = MiniQwen2ConfigV80(
        vocab_size=32, hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128,
    )
    m_fp16_big = build_mini_qwen2_v80(cfg_big, seed=19).to(dtype=torch.float16)
    h_bf16_big = SharedBasisMTPHeadV80(512, 4, 4, 4).to(dtype=torch.bfloat16)
    h_fp16_big = SharedBasisMTPHeadV80(512, 4, 4, 4).to(dtype=torch.float16)
    scfg_c1 = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=1, init_vocab_cap=1, max_new_tokens=9)
    d_mix = self_speculative_generate_v80(m_fp16_big, h_bf16_big, prompt, config=scfg_c1)
    d_hom = self_speculative_generate_v80(m_fp16_big, h_fp16_big, prompt, config=scfg_c1)
    assert d_mix.total_drafted == 26
    assert d_mix.executed_totals.activation_traffic - d_hom.executed_totals.activation_traffic == 26 * (4 + 512) * 4
    assert d_mix.executed_totals.total_traffic == d_hom.executed_totals.total_traffic + 53664
    assert d_mix.executed_totals.total_traffic >= 76695764
    # Singleton support (cap=1) greedy 1-vs-4 proposals, prompt-len 1/6/24, int32 conversion (C), & zero-cycle (D)!
    sc_c1 = SelfSpecDecodeConfigV80(gamma=1, vocab_cap=1, init_vocab_cap=1, max_new_tokens=2)
    d_c1_p1 = self_speculative_generate_v80(m_fp32, h_fp32, torch.tensor([[1]], dtype=torch.int64), config=sc_c1)
    d_c1_p6 = self_speculative_generate_v80(m_fp32, h_fp32, prompt, config=sc_c1)
    p24_i64 = torch.arange(1, 25, dtype=torch.int64).unsqueeze(0)
    d_c1_p24 = self_speculative_generate_v80(m_fp32, h_fp32, p24_i64, config=sc_c1)
    d_c1_p24_i32 = self_speculative_generate_v80(m_fp32, h_fp32, p24_i64.to(torch.int32), config=sc_c1)
    assert d_c1_p1.executed_totals.sampling_traffic >= 489
    assert d_c1_p1.executed_totals.support_traffic >= 4283
    assert d_c1_p6.executed_totals.support_traffic - d_c1_p1.executed_totals.support_traffic == 5 * 40
    assert d_c1_p24.executed_totals.support_traffic - d_c1_p6.executed_totals.support_traffic == 18 * 40
    assert d_c1_p24_i32.executed_totals.support_traffic - d_c1_p24.executed_totals.support_traffic == 24 * 12
    # P0-E (D): Zero-cycle execution preserves completed support-init work in executed_totals while per-cycle is 0!
    d_z1 = self_speculative_generate_v80(
        m_fp32, h_fp32, prompt, config=SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=1)
    )
    tok1 = int(d_z1.output_ids[0, -1].item())
    d_zeos = self_speculative_generate_v80(
        m_fp32, h_fp32, prompt,
        config=SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=5, eos_token_id=tok1),
    )
    assert d_z1.verify_cycles == 0 and d_z1.runtime_ledger.total_traffic == 0
    assert d_z1.executed_totals.support_traffic >= 3940
    assert d_zeos.verify_cycles == 0 and d_zeos.runtime_ledger.total_traffic == 0
    assert d_zeos.executed_totals.support_traffic == d_z1.executed_totals.support_traffic
    d_g1 = self_speculative_generate_v80(
        m_fp32, h_fp32, prompt, config=SelfSpecDecodeConfigV80(gamma=1, vocab_cap=8, max_new_tokens=2)
    )
    d_g4 = self_speculative_generate_v80(
        m_fp32, h_fp32, prompt, config=SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, max_new_tokens=5)
    )
    assert d_g4.total_drafted > d_g1.total_drafted
    assert d_g4.executed_totals.sampling_traffic > d_g1.executed_totals.sampling_traffic

    class _NoCacheGeomModel(nn.Module):
        def __init__(self, b: MiniQwen2ForCausalLMV80) -> None:
            super().__init__()
            self._b, self.layers, self.lm_head = b, b.model.layers, b.lm_head

        def forward(self, input_ids: torch.Tensor, **kw: Any) -> Any:
            del kw
            h = self._b.model(input_ids, use_cache=False).last_hidden_state
            return types.SimpleNamespace(logits=self.lm_head(h), hidden_states=(h,))

    d_nc = self_speculative_generate_v80(
        _NoCacheGeomModel(build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)),
        art_bf16.mtp_head, prompt, config=SelfSpecDecodeConfigV80(gamma=2, vocab_cap=8, max_new_tokens=4),
        verify_kv_read_bytes=4096, verify_kv_write_bytes=512,
    )
    assert d_nc.used_persistent_cache is False
    assert d_nc.executed_totals.verify_kv_write == 0 and d_nc.executed_totals.verify_kv_read == 0

    # Custom opaque crop-cache (inferred_kvw==0) exercises kv_per_tok_bytes & verify_kv_write_bytes fallback branches!
    class _OpaqueCache:
        def __init__(self) -> None:
            self.n = 0

        def get_seq_length(self, layer_idx: int = 0) -> int:
            del layer_idx
            return self.n

        def crop(self, max_length: int) -> None:
            self.n = min(self.n, max_length)

    class _OpaqueCacheModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 5, bias=False)

        def forward(self, input_ids: torch.Tensor, past_key_values: Any = None, **kw: Any) -> Any:
            del kw
            c = past_key_values if past_key_values is not None else _OpaqueCache()
            c.n += int(input_ids.shape[1])
            b_sz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            h = torch.ones((b_sz, t_len, 4), dtype=torch.float32)
            return types.SimpleNamespace(logits=self.lm_head(h), hidden_states=(h,), past_key_values=c)

    m_op, h_op, p_op = _OpaqueCacheModel(), SharedBasisMTPHeadV80(4, 2, 2, 2), torch.tensor([[0, 1]], dtype=torch.int64)
    sc_op = SelfSpecDecodeConfigV80(gamma=2, vocab_cap=5, max_new_tokens=3)
    d_op1 = self_speculative_generate_v80(m_op, h_op, p_op, config=sc_op, kv_per_tok_bytes=64)
    assert d_op1.used_persistent_cache is True and d_op1.executed_totals.verify_kv_write > 0
    d_op2 = self_speculative_generate_v80(m_op, h_op, p_op, config=sc_op, verify_kv_write_bytes=192)
    assert d_op2.used_persistent_cache is True and d_op2.executed_totals.verify_kv_write > 0


def test_round5_kv_and_dyadic_node_accounting_helpers_exact() -> None:
    """Exact branch-level checks of actual-KV-dtype & completed dyadic tree node + cross-moment helpers."""
    from chord_v80.transpile_recipe.spec_decode_ops import (
        _count_dyadic_nodes_span_v80,
        _dyadic_cross_node_bytes_v80,
        _dyadic_tree_node_bytes_v80,
        _dyadic_tree_span_bytes_v80,
        _infer_kv_per_tok_bytes_v80,
    )

    ns = types.SimpleNamespace
    no_model = nn.Module()
    # Bridge cache (k_buf/v_buf): 3 layers * 2 heads * 8 hd * (4 B FP32 K + 2 B BF16 V) = 288 B/tok
    kb, vb = torch.zeros((1, 2, 5, 8), dtype=torch.float32), torch.zeros((1, 2, 5, 8), dtype=torch.bfloat16)
    assert _infer_kv_per_tok_bytes_v80(no_model, ns(layers=[ns(k_buf=kb, v_buf=vb)] * 3)) == 288
    # HF DynamicCache-style layers[i].keys: 2 * 2 layers * 2 heads * 8 hd * 2 B = 128 B/tok
    keys = torch.zeros((1, 2, 5, 8), dtype=torch.float16)
    assert _infer_kv_per_tok_bytes_v80(no_model, ns(layers=[ns(keys=keys)] * 2)) == 128
    # MiniKVCacheV80-style k_cache list: 2 * 1 layer * 2 heads * 8 hd * 4 B = 128 B/tok
    assert _infer_kv_per_tok_bytes_v80(no_model, ns(k_cache=[torch.zeros((1, 2, 5, 8))])) == 128
    # Unrecognised cache layers (no k_buf, no 4D keys) / empty k_cache fall through to k_proj fallback
    kp_model = ns(model=ns(layers=[ns(self_attn=ns(k_proj=nn.Linear(32, 16, bias=False)))] * 2))
    assert _infer_kv_per_tok_bytes_v80(kp_model, ns(layers=[ns(keys=None)], k_cache=[])) == 2 * 2 * 16 * 4
    assert _infer_kv_per_tok_bytes_v80(kp_model, None) == 256
    # No cache, no k_proj / no self_attn / no layers -> honest 0
    assert _infer_kv_per_tok_bytes_v80(ns(model=ns(layers=[ns(self_attn=None)])), None) == 0
    assert _infer_kv_per_tok_bytes_v80(ns(model=ns(layers=[ns(self_attn=ns(k_proj=None))])), None) == 0
    assert _infer_kv_per_tok_bytes_v80(no_model, None) == 0

    # Dyadic node payload: 2 layers * 2 heads * (4 + 4 + 1 + (2 + 2 + 4 + 4) * 8) = 420 B/node
    # Cross-moment payload: 2 layers * 2 heads * 8 * 8 * 2 B = 512 B/node (for lvl >= min_cross_level)
    lay = ns(
        counts=torch.zeros((1, 2, 4), dtype=torch.float32),
        radius=torch.zeros((1, 2, 4), dtype=torch.float32),
        is_exact_const=torch.zeros((1, 2, 4), dtype=torch.bool),
        k_min=torch.zeros((1, 2, 4, 8), dtype=torch.bfloat16),
        k_max=torch.zeros((1, 2, 4, 8), dtype=torch.bfloat16),
        k_mean=torch.zeros((1, 2, 4, 8), dtype=torch.float32),
        v_sum=torch.zeros((1, 2, 4, 8), dtype=torch.float32),
        c_cent_hi=torch.zeros((1, 2, 15, 8, 8), dtype=torch.bfloat16),
        min_cross_level=1,
        level_sizes=(8, 4, 2, 1),
    )
    assert _dyadic_tree_node_bytes_v80(ns(layers=[lay, lay])) == 420
    assert _dyadic_cross_node_bytes_v80(ns(layers=[lay, lay])) == 512
    assert _dyadic_cross_node_bytes_v80(ns(layers=[])) == 0
    assert _dyadic_cross_node_bytes_v80(ns(layers=[ns(c_cent_hi=None)])) == 0
    assert _dyadic_tree_node_bytes_v80(ns(layers=[])) == 0
    assert _dyadic_tree_node_bytes_v80(None) == 0
    assert _dyadic_tree_node_bytes_v80(ns(layers=[ns(k_min=lay.k_min)])) == 0

    # Exact completed nodes (cache.py:317,502): [2, 6) -> L0 (6-2)=4, L1 (3-1)=2, L2 (1-0)=1, L3 (0-0)=0 -> 7!
    c_tree = ns(layers=[lay, lay])
    assert _count_dyadic_nodes_span_v80(c_tree, 2, 6) == 7
    assert _dyadic_tree_span_bytes_v80(c_tree, 2, 6) == 7 * 420 + (2 + 1) * 512
    assert _dyadic_tree_span_bytes_v80(c_tree, 5, 5) == 0
    assert _dyadic_tree_span_bytes_v80(None, 0, 4) == 0
    assert _count_dyadic_nodes_span_v80(c_tree, 0, 8) == 8 + 4 + 2 + 1
    assert _count_dyadic_nodes_span_v80(c_tree, 7, 8) == 4  # leaf 7 completes all 4 levels!
    assert _count_dyadic_nodes_span_v80(c_tree, 5, 5) == 0 and _count_dyadic_nodes_span_v80(c_tree, 6, 2) == 0
    assert _count_dyadic_nodes_span_v80(ns(layers=[]), 0, 4) == 0
    assert _count_dyadic_nodes_span_v80(ns(layers=[ns(level_sizes=(2, 1))]), 4, 6) == 0
    assert _count_dyadic_nodes_span_v80(ns(layers=[ns(level_sizes=(2, 1))]), 1, 6) == 1 + 1


