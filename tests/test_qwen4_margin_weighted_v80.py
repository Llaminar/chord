# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tests for Lean #70 ``1 / margin^2``-weighted transpilation, KL+hinge loss & termination telemetry."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.qwen4_moe_transpile import (
    MarginWeightConfigM70V80,
    absorb_shared_down_residual_v80,
    allocate_head_effort_m70_v80,
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
    build_qwen4_arg_parser_v80,
    compute_chunked_kl_and_agree_v80,
    compute_chunked_teacher_margin_weights_v80,
    compute_teacher_margin_weights_v80,
    compute_teacher_margins_v80,
    detect_periodic_loop_and_eos_metrics_v80,
    margin_weighted_kl_and_hinge_loss_v80,
    merge_logical_experts_coactivation_v80,
    run_selective_o6_healing_v80,
    stream_transpile_hf_safetensors_v80,
    verify_two_role_minimax_m70_v80,
)
from chord_v80.qwen4_moe_transpile.competency_runner import run_qwen4_competency_smoke_v80
from chord_v80.qwen4_moe_transpile.safetensors_io import write_safetensors_file_v80


def test_m70_config_validation_and_lean_witnesses() -> None:
    """Verify MarginWeightConfigM70V80 validation + exact Lean #70 roleWitness70 & HeadEffort70 laws."""
    MarginWeightConfigM70V80().validate()
    with pytest.raises(ValueError, match="gamma_floor"):
        MarginWeightConfigM70V80(gamma_floor=0.0).validate()
    with pytest.raises(ValueError, match="max_weight_ratio"):
        MarginWeightConfigM70V80(max_weight_ratio=0.5).validate()
    with pytest.raises(ValueError, match="margin_hinge_alpha"):
        MarginWeightConfigM70V80(margin_hinge_alpha=-0.1).validate()
    with pytest.raises(ValueError, match="margin_safety_ratio"):
        MarginWeightConfigM70V80(margin_safety_ratio=1.5).validate()

    # Exact Lean #70 roleWitness70: alpha=1/50, g=1, b=6, K=1/2 -> r_opt=5/353, ratio=353/10=35.3x!
    wit = verify_two_role_minimax_m70_v80(alpha=1.0 / 50.0, g_crit=1.0, b_bulk=6.0, budget_k=0.5)
    assert math.isclose(float(wit["r_opt"]), 5.0 / 353.0, rel_tol=1.0e-12)
    assert math.isclose(float(wit["risk_improvement_ratio"]), 353.0 / 10.0, rel_tol=1.0e-12)
    assert wit["crit_safe"] is True and wit["bulk_safe"] is True and wit["uniform_unsafe"] is True

    with pytest.raises(ValueError, match="alpha"):
        verify_two_role_minimax_m70_v80(0.0, 1.0, 6.0, 0.5)
    with pytest.raises(ValueError, match="0 < g_crit < b_bulk"):
        verify_two_role_minimax_m70_v80(0.1, 6.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="budget_k"):
        verify_two_role_minimax_m70_v80(0.02, 1.0, 6.0, 0.05)

    # Exact Lean #70 HeadEffort70 continuous minimax allocation dominates uniform!
    mu = torch.tensor([0.02, 0.98], dtype=torch.float64)
    sens = torch.tensor([1.0, 1.0], dtype=torch.float64)
    margins = torch.tensor([1.0, 6.0], dtype=torch.float64)
    eff = allocate_head_effort_m70_v80(mu, sens, margins, total_budget=100.0, exponent_p=1.0)
    assert math.isclose(float(eff["allocation"].sum().item()), 100.0, rel_tol=1.0e-9)
    assert float(eff["risk_optimal"].item()) < float(eff["risk_uniform"].item())
    assert float(eff["risk_reduction_ratio"].item()) > 1.0
    with pytest.raises(ValueError, match="1D"):
        allocate_head_effort_m70_v80(torch.ones((2, 2)), torch.ones((2, 2)), torch.ones((2, 2)), total_budget=10.0)
    with pytest.raises(ValueError, match="total_budget"):
        allocate_head_effort_m70_v80(mu, sens, margins, total_budget=0.0)
    with pytest.raises(ValueError, match="exponent_p"):
        allocate_head_effort_m70_v80(mu, sens, margins, total_budget=10.0, exponent_p=0.0)


def test_margin_weights_kl_hinge_and_fakecuda_4dtypes() -> None:
    """Verify margin weights, exact KL+hinge gradients, error paths, and 0-trap 4-dtype FakeCUDA purity."""
    # Construct logits with known margins: tok 0 has margin 1.0, tok 1 has margin 6.0 -> 36:1 weight ratio!
    t_logits = torch.tensor([[2.0, 1.0, 0.0, -1.0], [7.0, 1.0, 0.0, -1.0]], dtype=torch.float32)
    gamma, top1 = compute_teacher_margins_v80(t_logits)
    assert torch.allclose(gamma, torch.tensor([1.0, 6.0]))
    assert torch.equal(top1, torch.tensor([0, 0]))

    w = compute_teacher_margin_weights_v80(t_logits, gamma_floor=1.0, max_weight_ratio=36.0)
    assert math.isclose(float(w.mean().item()), 1.0, rel_tol=1.0e-6)
    assert math.isclose(float((w[0] / w[1]).item()), 36.0, rel_tol=1.0e-5)

    # Chunked hidden -> margin weights matches direct logits bit-for-bit
    lm_w = torch.randn((8, 4), generator=torch.Generator().manual_seed(7001))
    h = torch.randn((2, 5, 4), generator=torch.Generator().manual_seed(7002))
    w_chunk, g_chunk = compute_chunked_teacher_margin_weights_v80(
        h, lambda x: x @ lm_w.T, gamma_floor=0.5, max_weight_ratio=36.0, token_chunk_size=3
    )
    w_direct = compute_teacher_margin_weights_v80(h.reshape(-1, 4) @ lm_w.T, gamma_floor=0.5, max_weight_ratio=36.0)
    assert torch.allclose(w_chunk, w_direct, atol=1.0e-6)
    assert g_chunk.shape == (10,)

    with pytest.raises(ValueError, match="vocab >= 2"):
        compute_teacher_margins_v80(torch.zeros((2, 1)))
    with pytest.raises(ValueError, match="teacher_hidden"):
        compute_chunked_teacher_margin_weights_v80(torch.zeros((4,)), lambda x: x)
    with pytest.raises(ValueError, match="token_chunk_size"):
        compute_chunked_teacher_margin_weights_v80(h, lambda x: x @ lm_w.T, token_chunk_size=0)

    # Margin-weighted KL + hinge loss: zero when student == teacher; positive & differentiable when flipped!
    s_same = t_logits.clone().requires_grad_(True)
    loss_same, info_same = margin_weighted_kl_and_hinge_loss_v80(t_logits, s_same, margin_hinge_alpha=0.25)
    assert float(loss_same.item()) < 1.0e-6 and float(info_same["margin_hinge"].item()) == 0.0
    assert float(info_same["agree"].item()) == 1.0

    s_flip = torch.tensor([[0.5, 2.5, 0.0, -1.0], [7.0, 1.0, 0.0, -1.0]], dtype=torch.float32, requires_grad=True)
    loss_flip, info_flip = margin_weighted_kl_and_hinge_loss_v80(
        t_logits, s_flip, gamma_floor=1.0, max_weight_ratio=36.0, margin_hinge_alpha=0.25
    )
    assert float(info_flip["margin_hinge"].item()) > 0.0
    assert float(info_flip["weighted_kl"].item()) > float(info_flip["unweighted_kl"].item())
    assert float(info_flip["agree"].item()) == 0.5
    loss_flip.backward()
    assert s_flip.grad is not None and bool(torch.isfinite(s_flip.grad).all().item())

    with pytest.raises(ValueError, match="Logit shape mismatch"):
        margin_weighted_kl_and_hinge_loss_v80(t_logits, t_logits[:1])
    with pytest.raises(ValueError, match="token_weights shape"):
        margin_weighted_kl_and_hinge_loss_v80(t_logits, t_logits, token_weights=torch.ones((1,)))

    # 4-dtype FakeCUDA purity audit (0 traps, 0 host syncs)
    for dt in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        with FakeTensorMode():
            tf = torch.empty((2, 6, 16), device="cuda", dtype=dt)
            sf = torch.empty((2, 6, 16), device="cuda", dtype=dt)
            wf = compute_teacher_margin_weights_v80(tf)
            lf, infof = margin_weighted_kl_and_hinge_loss_v80(tf, sf)
            lf_w, _ = margin_weighted_kl_and_hinge_loss_v80(tf, sf, token_weights=wf)
            assert wf.device.type == "cuda" and lf.device.type == "cuda" and lf_w.device.type == "cuda"
            assert infof["margin_hinge"].device.type == "cuda"


def test_detect_periodic_loop_and_eos_metrics() -> None:
    """Verify automatic eos_closure_rate, cap_exhaustion_rate & Z-algorithm periodic_loop_rate."""
    empty = detect_periodic_loop_and_eos_metrics_v80([], eos_token_ids=[2], max_new_tokens=32)
    assert empty["num_sequences"] == 0 and empty["eos_closure_rate"] == 0.0
    with pytest.raises(ValueError, match="max_new_tokens"):
        detect_periodic_loop_and_eos_metrics_v80([], eos_token_ids=[2], max_new_tokens=0)

    seq_closed = [10, 11, 12, 2]  # EOS closed cleanly
    seq_loop = [5, 6] + [101, 102, 103, 104, 105, 106] * 5  # 32 tokens, exact period=6 x5 at cap!
    seq_cap_noloop = list(range(10, 42))  # 32 tokens, cap exhausted, no loop
    seq_short_open = [10, 11, 12]  # short, neither EOS nor cap
    rep = detect_periodic_loop_and_eos_metrics_v80(
        [seq_closed, seq_loop, seq_cap_noloop, seq_short_open], eos_token_ids={2}, max_new_tokens=32
    )
    assert rep["num_sequences"] == 4
    assert rep["eos_closed_count"] == 1 and math.isclose(rep["eos_closure_rate"], 0.25)
    assert rep["cap_exhausted_count"] == 2 and math.isclose(rep["cap_exhaustion_rate"], 0.50)
    assert rep["periodic_loop_count"] == 1 and math.isclose(rep["periodic_loop_rate"], 0.25)
    assert math.isclose(rep["mean_loop_period"], 6.0)


def test_margin_weighted_gram_o6_streaming_and_competency_hooks(tmp_path: Path) -> None:
    """Verify opt-in sqrt(w_t) Gram, margin-weighted KL+hinge O6, streaming pass, CLI flags & telemetry."""
    g = torch.Generator().manual_seed(202670)
    # 1. Opt-in token_weights in merge_logical_experts_coactivation_v80 & absorb_shared_down_residual_v80
    gu = torch.randn((8, 16, 12), generator=g) * 0.2
    dn = torch.randn((8, 12, 8), generator=g) * 0.2
    x = torch.randn((16, 12), generator=g) * 0.3
    top_ids = torch.randint(0, 8, (16, 2), generator=g)
    top_w = torch.full((16, 2), 0.5)
    tw = torch.linspace(0.25, 4.0, 16)
    tw_unif = torch.ones((16,))

    m_none = merge_logical_experts_coactivation_v80(gu, dn, x, top_ids, top_w, num_physical=4, quantize_w8=True)
    m_unif = merge_logical_experts_coactivation_v80(
        gu, dn, x, top_ids, top_w, num_physical=4, quantize_w8=True, token_weights=tw_unif
    )
    m_wt = merge_logical_experts_coactivation_v80(
        gu, dn, x, top_ids, top_w, num_physical=4, quantize_w8=True, token_weights=tw
    )
    assert torch.equal(m_none["alias_map"], m_unif["alias_map"])
    assert math.isclose(m_none["rel_routed_l2_error"], m_unif["rel_routed_l2_error"], rel_tol=1.0e-5)
    assert math.isfinite(m_wt["rel_routed_l2_error"])

    with pytest.raises(ValueError, match="token_weights length"):
        merge_logical_experts_coactivation_v80(
            gu, dn, x, top_ids, top_w, num_physical=4, token_weights=torch.ones((5,))
        )

    sh_res = absorb_shared_down_residual_v80(
        x,
        torch.randn((16, 12), generator=g) * 0.1,
        torch.randn((1, 12), generator=g) * 0.1,
        torch.randn((16, 12), generator=g) * 0.1,
        torch.randn((12, 8), generator=g) * 0.1,
        token_weights=tw,
    )
    assert sh_res["shared_down_weight"].shape == (12, 8)

    # 2. Opt-in use_margin_weighted_kl in compute_chunked_kl_and_agree_v80 (both grad-checkpoint & no_grad!)
    # Verify exact 128-vs-64 (and 128-vs-32) chunk-size invariance on asymmetric 1-tight + 127-bulk tokens!
    d_chk, v_chk = 12, 16
    lm_id = torch.eye(v_chk, d_chk, dtype=torch.float32)
    h_asym_t = torch.zeros((1, 128, d_chk), dtype=torch.float32)
    h_asym_t[0, 0, 0], h_asym_t[0, 0, 1] = 2.0, 1.0  # 1 rare tight-margin token in chunk 0 (gamma=1.0)
    h_asym_t[0, 1:, 0], h_asym_t[0, 1:, 1] = 7.0, 1.0  # 127 bulk tokens (gamma=6.0 -> 36x lower weight)
    noise_128 = 0.25 * torch.randn((1, 128, d_chk), generator=g)
    h_s128 = (h_asym_t + noise_128).detach().requires_grad_(True)
    h_s64 = (h_asym_t + noise_128).detach().requires_grad_(True)
    h_s32 = (h_asym_t + noise_128).detach().requires_grad_(True)
    kl_128, ag_128 = compute_chunked_kl_and_agree_v80(
        h_asym_t, h_s128, lambda z: z @ lm_id.T, lambda z: z @ lm_id.T,
        token_chunk_size=128, use_margin_weighted_kl=True, gamma_floor=1.0, margin_hinge_alpha=0.25,
    )
    kl_64, ag_64 = compute_chunked_kl_and_agree_v80(
        h_asym_t, h_s64, lambda z: z @ lm_id.T, lambda z: z @ lm_id.T,
        token_chunk_size=64, use_margin_weighted_kl=True, gamma_floor=1.0, margin_hinge_alpha=0.25,
    )
    kl_32, ag_32 = compute_chunked_kl_and_agree_v80(
        h_asym_t, h_s32, lambda z: z @ lm_id.T, lambda z: z @ lm_id.T,
        token_chunk_size=32, use_margin_weighted_kl=True, gamma_floor=1.0, margin_hinge_alpha=0.25,
    )
    kl_128.backward()
    kl_64.backward()
    kl_32.backward()
    assert math.isclose(float(kl_128.item()), float(kl_64.item()), rel_tol=1.0e-6, abs_tol=1.0e-6)
    assert math.isclose(float(kl_128.item()), float(kl_32.item()), rel_tol=1.0e-6, abs_tol=1.0e-6)
    assert math.isclose(ag_128, ag_64, rel_tol=1.0e-6, abs_tol=1.0e-6)
    assert h_s128.grad is not None and h_s64.grad is not None and h_s32.grad is not None
    assert torch.allclose(h_s128.grad, h_s64.grad, atol=1.0e-6, rtol=1.0e-6)
    assert torch.allclose(h_s128.grad, h_s32.grad, atol=1.0e-6, rtol=1.0e-6)
    with torch.no_grad():
        kl_ng64, ag_ng64 = compute_chunked_kl_and_agree_v80(
            h_asym_t, h_s64.detach(), lambda z: z @ lm_id.T, lambda z: z @ lm_id.T,
            token_chunk_size=64, use_margin_weighted_kl=True, gamma_floor=1.0, margin_hinge_alpha=0.25,
        )
        assert math.isclose(float(kl_128.item()), float(kl_ng64.item()), rel_tol=1.0e-6, abs_tol=1.0e-6)
        assert math.isclose(ag_128, ag_ng64, rel_tol=1.0e-6, abs_tol=1.0e-6)

    # 3. End-to-end mini Qwen4 selective O6 healing with use_margin_weighted_kl=True + streaming safetensors Gram+KL
    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=202671, device="cpu", dtype=torch.bfloat16)
    cal_ids = torch.randint(0, cfg.vocab_size, (2, 12), generator=g, dtype=torch.int64)
    built = build_option_c_student_streaming_v80(teacher, cal_ids, quantize_w8=True, enforce_admission=True)
    o6 = run_selective_o6_healing_v80(
        built["student"], teacher, cal_ids, cal_ids, steps=2, lr=1.0e-3,
        use_margin_weighted_kl=True, gamma_floor=0.5, margin_hinge_alpha=0.25,
    )
    assert o6["ok"] is True and o6["use_margin_weighted_kl"] is True

    # Write mini HF safetensors checkpoint & run stream_transpile_hf_safetensors_v80 with BOTH flags True!
    import json

    ckpt_dir = tmp_path / "mini_q4_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({
            "hidden_size": cfg.hidden_size, "vocab_size": cfg.vocab_size,
            "num_hidden_layers": cfg.num_hidden_layers, "full_attention_interval": cfg.full_attention_interval,
            "num_mtp_layers": 0, "hc_count": cfg.hc_count, "hc_lowrank": cfg.hc_lowrank,
            "linear_num_key_heads": cfg.linear_num_key_heads, "linear_num_value_heads": cfg.linear_num_value_heads,
            "linear_key_head_dim": cfg.linear_key_head_dim, "linear_value_head_dim": cfg.linear_value_head_dim,
            "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
            "num_attention_heads": cfg.num_attention_heads, "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim, "indexer_n_heads": cfg.indexer_n_heads,
            "indexer_kv_heads": cfg.indexer_kv_heads, "indexer_head_dim": cfg.indexer_head_dim,
            "indexer_compress_ratio": cfg.indexer_compress_ratio, "indexer_budget": cfg.indexer_budget,
            "num_experts": cfg.num_logical_experts, "num_experts_per_tok": cfg.num_experts_per_tok,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
            "ngram_size": cfg.ngram_size, "heads_per_ngram": cfg.heads_per_ngram,
            "ngram_vocab_size_base": cfg.ngram_vocab_size_base, "ple_embed_dim": cfg.ple_embed_dim,
            "ple_conv_kernel_size": cfg.ple_conv_kernel_size, "ple_conv_dilation": cfg.ple_conv_dilation,
            "ple_inject_layer": cfg.ple_inject_layer, "eos_token_id": cfg.vocab_size - 1,
        }),
        encoding="utf-8",
    )
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": teacher.embed_tokens.weight.detach(),
        "lm_head.weight": teacher.lm_head.weight.detach(),
        "model.hyper_connection_mixer.hc_norm.weight": teacher.terminal_hc.norm_weight.detach(),
        "model.hyper_connection_mixer.input_mix_weight_down.weight": teacher.terminal_hc.mix_down.weight.detach(),
        "model.hyper_connection_mixer.input_mix_weight_up.weight": teacher.terminal_hc.mix_up.weight.detach(),
        "model.ngram_embedding.weight": teacher.ple_table.backing_table.detach(),
        "model.ngram_embedding.layer_multipliers": teacher.ple_layer_multipliers.detach(),
        "model.ngram_embedding.ngram_heads_offsets": teacher.ple_ngram_heads_offsets.detach(),
        "model.ngram_embedding.ngram_heads_vocab_sizes": teacher.ple_ngram_heads_vocab_sizes.detach(),
    }
    for li, lyr in enumerate(teacher.layers):
        p = f"model.layers.{li}"
        if lyr.ple_inject is not None:
            tensors[f"{p}.ple.key_proj.weight"] = lyr.ple_inject.key_proj.weight.detach()
            tensors[f"{p}.ple.value_proj.weight"] = lyr.ple_inject.value_proj.weight.detach()
            tensors[f"{p}.ple.conv1d.weight"] = lyr.ple_inject.conv1d.weight.detach()
            tensors[f"{p}.ple.q_norm.weight"] = lyr.ple_inject.q_norm.detach()
            tensors[f"{p}.ple.k_norm.weight"] = lyr.ple_inject.k_norm.detach()
            tensors[f"{p}.ple.out_norm.weight"] = lyr.ple_inject.out_norm.detach()
        for hc_nm, hc_m in (("attn_hyper_connection", lyr.attn_hc), ("mlp_hyper_connection", lyr.moe_hc)):
            tensors[f"{p}.{hc_nm}.hc_norm.weight"] = hc_m.norm_weight.detach()
            tensors[f"{p}.{hc_nm}.input_mix_weight_down.weight"] = hc_m.mix_down.weight.detach()
            tensors[f"{p}.{hc_nm}.input_mix_weight_up.weight"] = hc_m.mix_up.weight.detach()
            tensors[f"{p}.{hc_nm}.block_inject_weight.weight"] = hc_m.inject_proj.weight.detach()
        if lyr.layer_type == "linear_attention":
            g_b = lyr.attn_block
            tensors[f"{p}.linear_attn.in_proj_qkv.weight"] = g_b.in_proj_qkv.weight.detach()
            tensors[f"{p}.linear_attn.in_proj_z.weight"] = g_b.in_proj_z.weight.detach()
            tensors[f"{p}.linear_attn.in_proj_a.weight"] = g_b.in_proj_a.weight.detach()
            tensors[f"{p}.linear_attn.in_proj_b.weight"] = g_b.in_proj_b.weight.detach()
            tensors[f"{p}.linear_attn.out_proj.weight"] = g_b.out_proj.weight.detach()
            tensors[f"{p}.linear_attn.conv1d.weight"] = g_b.conv1d.weight.detach()
            tensors[f"{p}.linear_attn.norm.weight"] = g_b.norm_weight.detach()
            tensors[f"{p}.linear_attn.A_log"] = g_b.A_log.detach()
            tensors[f"{p}.linear_attn.dt_bias"] = g_b.dt_bias.detach()
        else:
            q = lyr.attn_block
            for a in ("q_proj", "k_proj", "v_proj", "o_proj"):
                tensors[f"{p}.self_attn.{a}.weight"] = getattr(q, a).weight.detach()
            tensors[f"{p}.self_attn.q_norm.weight"] = q.q_norm.detach()
            tensors[f"{p}.self_attn.k_norm.weight"] = q.k_norm.detach()
            tensors[f"{p}.self_attn.indexer.index_qk_proj.weight"] = q.indexer.index_qk_proj.weight.detach()
            tensors[f"{p}.self_attn.indexer.q_layernorm.weight"] = q.indexer.q_layernorm.detach()
            tensors[f"{p}.self_attn.indexer.k_layernorm.weight"] = q.indexer.k_layernorm.detach()
        m = lyr.moe_block
        tensors[f"{p}.mlp.gate.weight"] = m.router.weight.detach()
        tensors[f"{p}.mlp.experts.gate_up_proj"] = m.gate_up_proj.detach()
        tensors[f"{p}.mlp.experts.down_proj"] = m.down_proj.detach()
        tensors[f"{p}.mlp.shared_expert_gate.weight"] = m.shared_gate.weight.detach()
        tensors[f"{p}.mlp.shared_expert.gate_up_proj.weight"] = m.shared_gate_up.weight.detach()
        tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = m.shared_down.weight.detach()
    write_safetensors_file_v80(ckpt_dir / "model.safetensors", tensors)
    st_res = stream_transpile_hf_safetensors_v80(
        ckpt_dir, cal_ids, cfg=cfg, device="cpu", dtype=torch.bfloat16,
        heal_steps=2, use_margin_weighted_gram=True, use_margin_weighted_kl=True,
        margin_gamma_floor=0.5, margin_hinge_alpha=0.25,
    )
    assert st_res["ok"] is True
    assert st_res["use_margin_weighted_gram"] is True and st_res["use_margin_weighted_kl"] is True

    # 4. CLI flags parse cleanly + competency_runner smoke emits termination_metrics!
    parsed = build_qwen4_arg_parser_v80().parse_args([
        "--live-hf", "--use-margin-weighted-gram", "--use-margin-weighted-kl",
        "--margin-gamma-floor", "0.75", "--margin-hinge-alpha", "0.3",
    ])
    assert parsed.use_margin_weighted_gram is True and parsed.use_margin_weighted_kl is True
    assert parsed.margin_gamma_floor == 0.75 and parsed.margin_hinge_alpha == 0.3

    comp_rep = run_qwen4_competency_smoke_v80(tmp_path)
    tm = comp_rep["engine_stats"]["termination_metrics"]
    assert tm["num_sequences"] >= 3
    assert 0.0 <= tm["eos_closure_rate"] <= 1.0 and 0.0 <= tm["periodic_loop_rate"] <= 1.0
