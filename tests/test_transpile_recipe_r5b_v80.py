# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 5B/11/12 mismatched LM, shared weight, autocast, and rollback replay tests for transpile_recipe."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from chord_v80.dense_bridge_decode import BridgeDecodeConfigV80
from chord_v80.transpile_recipe import (
    MiniQwen2ConfigV80,
    MTPConfigV80,
    SelfSpecDecodeConfigV80,
    SharedBasisMTPHeadV80,
    TranspileRecipeConfigV80,
    build_mini_qwen2_v80,
    run_lean_guided_transpile_v80,
    self_speculative_generate_v80,
)


def test_round5_p0e_mismatched_lm_shared_weights_autocast_and_rollback() -> None:
    """Round 5B/11/12 regressions: mismatched LM, shared weights, autocast, and rollback replay KV reads."""
    cfg_m = MiniQwen2ConfigV80(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
    cal = torch.randint(0, 32, (2, 16), generator=torch.Generator().manual_seed(19))
    dc9 = SelfSpecDecodeConfigV80(gamma=4, vocab_cap=8, init_vocab_cap=2, max_new_tokens=9)
    mc4 = MTPConfigV80(gamma=4, rank_r=4, feat_dim_n=4, active_vocab_m=16, damped_steps=1)
    bc_fp = BridgeDecodeConfigV80(
        max_seq_len=64, page_size=4, local_window=4, min_cross_level=4, kv_dtype=torch.float32, use_cuda_graph=False,
    )
    m_fp32 = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    h_r4_32 = SharedBasisMTPHeadV80(32, 4, 4, 4).to(dtype=torch.float32)
    # R11 End-to-end mismatched-LM regression (FP32 backbone + BF16 lm_head) through BOTH generator AND recipe!
    # Kills deleting lm_casts_hidden=(lm_dt != h_dt) at self_spec_decode.py AND verifies P0-E.1 & P0-E.2!
    class _CastingLMHead(nn.Module):
        def __init__(self, inner: nn.Linear) -> None:
            super().__init__()
            self.weight, self.bias = inner.weight, inner.bias

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x.to(dtype=self.weight.dtype), self.weight, self.bias)

    m_lm_mis = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_lm_mis.lm_head = _CastingLMHead(m_lm_mis.lm_head.to(dtype=torch.bfloat16))
    d_lm_mis = self_speculative_generate_v80(m_lm_mis, h_r4_32, prompt, config=dc9)
    exp_lm_act = (
        d_lm_mis.total_drafted
        * (2 * 4 * 8 * 32 + 8 * 8 + (4 + 8) * 4 + (5 * 32 + 8) * 4 + 8 * 32 * (2 + 4))
        + sum(d_lm_mis.verify_input_lengths) * (32 * (4 + 2) + 32 * 2 + 32 * (4 + 2))
    )
    assert d_lm_mis.executed_totals.activation_traffic == exp_lm_act
    # Kills R12 surviving mutant (incorrectly rescaling direct-generator backbone bytes by LM/hidden width ratio)!
    assert d_lm_mis.runtime_ledger.verify_backbone == 74880
    assert d_lm_mis.executed_totals.verify_backbone == d_lm_mis.verify_cycles * 74880
    art_lm_mis = run_lean_guided_transpile_v80(
        m_lm_mis, cal, prompt,
        config=TranspileRecipeConfigV80(
            context_len=32, mtp_config=mc4, bridge_config=bc_fp, decode_config=dc9, restore_model_after_run=False,
        ),
    )
    assert art_lm_mis.stage3_result.runtime_ledger.verify_backbone == 74880
    assert art_lm_mis.stage3_result.executed_totals.total_traffic >= 1105920
    # R12 P0-E.3: Shared backbone weights MUST charge identically to equal-valued clones (generator & recipe)!
    m_shared = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_clone = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    with torch.no_grad():
        m_clone.model.layers[1].mlp.up_proj.weight.copy_(m_clone.model.layers[0].mlp.up_proj.weight)
    m_shared.model.layers[1].mlp.up_proj.weight = m_shared.model.layers[0].mlp.up_proj.weight
    scfg_sh = dc9
    d_sh = self_speculative_generate_v80(m_shared, h_r4_32, prompt, config=scfg_sh)
    d_cl = self_speculative_generate_v80(m_clone, h_r4_32, prompt, config=scfg_sh)
    assert d_sh.runtime_ledger.verify_backbone == d_cl.runtime_ledger.verify_backbone == 74880
    assert d_sh.executed_totals.total_traffic == d_cl.executed_totals.total_traffic
    rcfg_sh = TranspileRecipeConfigV80(
        context_len=32, apply_hadamard=False, mtp_config=mc4, bridge_config=bc_fp, decode_config=scfg_sh,
        restore_model_after_run=False,
    )
    art_sh = run_lean_guided_transpile_v80(m_shared, cal, prompt, config=rcfg_sh)
    art_cl = run_lean_guided_transpile_v80(m_clone, cal, prompt, config=rcfg_sh)
    assert art_sh.stage3_result.runtime_ledger.verify_backbone == art_cl.stage3_result.runtime_ledger.verify_backbone
    assert art_sh.stage3_result.executed_totals.total_traffic == art_cl.stage3_result.executed_totals.total_traffic
    # R12 P0-E.4: Fail closed under BOTH outer torch.autocast AND scoped lm_head autocast!
    with (
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        pytest.raises(ValueError, match="Active torch.autocast"),
    ):
        self_speculative_generate_v80(m_fp32, h_r4_32, prompt, config=scfg_sh)

    class _ScopedAutocastLMHead(nn.Module):
        def __init__(self, inner: nn.Linear) -> None:
            super().__init__()
            self.weight, self.bias = inner.weight, inner.bias

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.autocast(x.device.type, dtype=torch.bfloat16, cache_enabled=False):
                return torch.nn.functional.linear(x, self.weight, self.bias)

    m_sc_ac = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.float32)
    m_sc_ac.lm_head = _ScopedAutocastLMHead(m_sc_ac.lm_head)
    with pytest.raises(ValueError, match="Scoped torch.autocast"):
        self_speculative_generate_v80(m_sc_ac, h_r4_32, prompt, config=scfg_sh)
    # Also exercise lm_casts_hidden=True branch directly for 100% branch coverage on mixed lm_head/hidden dtypes!
    from chord_v80.transpile_recipe.spec_decode_ops import _build_executed_and_per_cycle_ledgers_v80

    ex_lmc, _ = _build_executed_and_per_cycle_ledgers_v80(
        tot_cycles=1, tot_drafted=2, tot_verify_tokens=3, tot_rb_fwds=0, tot_rb_tokens=0, tot_rb_lm_scans=0,
        tot_refreshes=0, tot_bonus=0, tot_tree_write_bytes=0, tot_rb_clear_bytes=0, d_model=16, v_size=32, eff_cap=4,
        mtp_rank_r=4, mtp_feat_n=4, verify_backbone_bytes=100, verify_kv_read_bytes=0,
        verify_kv_write_per_tok_bytes=0, stochastic=False, lm_elem_bytes=4, hidden_elem_bytes=2, lm_casts_hidden=True,
    )
    ex_nolmc, _ = _build_executed_and_per_cycle_ledgers_v80(
        tot_cycles=1, tot_drafted=2, tot_verify_tokens=3, tot_rb_fwds=0, tot_rb_tokens=0, tot_rb_lm_scans=0,
        tot_refreshes=0, tot_bonus=0, tot_tree_write_bytes=0, tot_rb_clear_bytes=0, d_model=16, v_size=32, eff_cap=4,
        mtp_rank_r=4, mtp_feat_n=4, verify_backbone_bytes=100, verify_kv_read_bytes=0,
        verify_kv_write_per_tok_bytes=0, stochastic=False, lm_elem_bytes=4, hidden_elem_bytes=2, lm_casts_hidden=False,
    )
    assert ex_lmc.activation_traffic - ex_nolmc.activation_traffic == 2 * (4 * 16 * 6) + 3 * (16 * 6)
    # P0-E (B): Exact rollback replay-prefix KV read on longer-than-average replay prefix (11 vs avg 10 -> 40072 B)!
    m_rb = build_mini_qwen2_v80(cfg_m, seed=19).to(dtype=torch.bfloat16)
    dc_rb = SelfSpecDecodeConfigV80(
        gamma=4, vocab_cap=32, init_vocab_cap=32, max_new_tokens=9, temperature=1.0, seed=0
    )
    bc_rb = BridgeDecodeConfigV80(
        max_seq_len=64, page_size=4, local_window=32, min_cross_level=4, kv_dtype=torch.bfloat16, use_cuda_graph=False,
    )
    art_rb = run_lean_guided_transpile_v80(
        m_rb, cal, prompt,
        config=TranspileRecipeConfigV80(
            context_len=64, mtp_config=mc4, bridge_config=bc_rb, decode_config=dc_rb, restore_model_after_run=False,
        ),
    )
    d_rb = self_speculative_generate_v80(m_rb, art_rb.mtp_head, prompt, config=dc_rb)
    assert d_rb.verify_cycles == 3 and d_rb.rollback_replay_forwards == 1
    assert d_rb.executed_totals.verify_kv_read >= (6 + 11 + 13) * 128
    assert d_rb.executed_totals.rollback_traffic >= 40072
