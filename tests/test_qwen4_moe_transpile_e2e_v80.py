# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""End-to-end, HF Qwen4 parity, streaming safetensors, 4-dtype FakeCUDA, O6 & CLI tests."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import subprocess
import sys
import tracemalloc
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

import chord_v80.qwen4_moe_transpile as q4
import chord_v80.qwen4_moe_transpile.safetensors_io as _st_io
import chord_v80.qwen4_moe_transpile.safetensors_streaming as _st_stream
from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.hub.provenance import validate_run_provenance_v80
from chord_v80.qwen4_moe_transpile.cli import (
    _iter_tensors_v80,
    build_qwen4_arg_parser_v80,
    check_ozaki_fp64_env_v80,
    main_qwen4_moe_transpile_v80,
    plan_live_hf_qwen4_from_paths_v80,
    run_live_hf_qwen4_transpile_v80,
    run_qwen4_fakecuda_4dtype_audit_v80,
    run_qwen4_moe_transpile_self_test_v80,
    run_qwen4_moe_transpile_smoke_v80,
    run_safetensors_dir_transpile_v80,
)
from chord_v80.qwen4_moe_transpile.composed_student import (
    Qwen4OptionCModelV80,
    Qwen4QSASparseAttentionV80,
    Qwen4TeacherMoELayerV80,
    W8EmbeddingV80,
    W8LinearV80,
    compute_chunked_kl_and_agree_v80,
    pack_student_non_expert_w8_v80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80, validate_head_budget_manifest_v80
from chord_v80.qwen4_moe_transpile.gdn_and_hc import RollbackHistoryBufferV80
from chord_v80.qwen4_moe_transpile.safetensors_streaming import (
    SafetensorsShardReaderV80,
    read_safetensors_header_v80,
    stream_transpile_hf_safetensors_v80,
    write_safetensors_file_v80,
)
from chord_v80.qwen4_moe_transpile.selective_o6_healing import (
    AdaptedLogicalMoEV80,
    ChordO6SelectiveOptimizerV80,
    LowRankDownAdapterV80,
    collect_selective_main_arm_params_v80,
    flatten_decode_cache_v80,
    restore_decode_cache_v80,
    run_selective_o6_healing_v80,
)
from chord_v80.qwen4_moe_transpile.streaming_builder import (
    _copy_linear_or_w8_v80,
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
    collect_streaming_calibration_v80,
    enforce_qwen4_admission_v80,
    plan_hf_33shard_streaming_order_v80,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPT = REPO_ROOT / "benchmarks" / "v7_0_transport" / "qwen4_moe_transpile_v80.py"
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


def _tok_batch(vocab: int = 128, bsz: int = 2, seq_len: int = 16, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(1, vocab - 2, (bsz, seq_len), generator=gen, dtype=torch.int64)


def _export_moe_tensors(
    dst: dict[str, torch.Tensor],
    mp: str,
    m: Any,
    *,
    split_shared_proj: bool,
    unfused_experts: bool,
) -> None:
    dst[f"{mp}.gate.weight"] = m.router.weight.detach()
    dst[f"{mp}.shared_expert_gate.weight"] = m.shared_gate.weight.detach()
    if split_shared_proj:
        sg, su = m.shared_gate_up.weight.detach().chunk(2, dim=0)
        dst[f"{mp}.shared_expert.gate_proj.weight"] = sg
        dst[f"{mp}.shared_expert.up_proj.weight"] = su
    else:
        dst[f"{mp}.shared_expert.gate_up_proj.weight"] = m.shared_gate_up.weight.detach()
    dst[f"{mp}.shared_expert.down_proj.weight"] = m.shared_down.weight.detach()
    if unfused_experts:
        for e_i in range(m.num_logical):
            eg, eu = m.gate_up_proj[e_i].detach().chunk(2, dim=0)
            dst[f"{mp}.experts.{e_i}.gate_proj.weight"] = eg
            dst[f"{mp}.experts.{e_i}.up_proj.weight"] = eu
            dst[f"{mp}.experts.{e_i}.down_proj.weight"] = m.down_proj[e_i].detach()
    else:
        dst[f"{mp}.experts.gate_up_proj"] = m.gate_up_proj.detach()
        dst[f"{mp}.experts.down_proj"] = m.down_proj.detach()


def _export_teacher_to_sharded_safetensors(
    teacher: Qwen4OptionCModelV80,
    out_dir: Path,
    *,
    text_pfx: str = "model",
    split_shared_proj: bool = True,
    sharded_ple: bool = True,
    unfused_experts: bool = False,
    include_mtp: bool = False,
    fused_mtp_fc: bool = True,
    single_file: bool = False,
) -> Path:
    """Export a miniature teacher in exact HuggingFace Qwen4-35B-A3B sharded or single-file safetensors layout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    c = teacher.cfg
    hf_cfg = {
        "text_config": {
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "num_hidden_layers": c.num_hidden_layers,
            "full_attention_interval": c.full_attention_interval,
            "layer_types": ["indexed_attention" if t != "linear_attention" else t for t in c.layer_types],
            "num_mtp_layers": c.num_mtp_layers,
            "hc_count": c.hc_count,
            "hc_lowrank": c.hc_lowrank,
            "linear_num_key_heads": c.linear_num_key_heads,
            "linear_num_value_heads": c.linear_num_value_heads,
            "linear_key_head_dim": c.linear_key_head_dim,
            "linear_value_head_dim": c.linear_value_head_dim,
            "linear_conv_kernel_dim": c.linear_conv_kernel_dim,
            "num_attention_heads": c.num_attention_heads,
            "num_key_value_heads": c.num_key_value_heads,
            "head_dim": c.head_dim,
            "indexer_n_heads": c.indexer_n_heads,
            "indexer_kv_heads": c.indexer_kv_heads,
            "indexer_head_dim": c.indexer_head_dim,
            "indexer_compress_ratio": c.indexer_compress_ratio,
            "indexer_budget": c.indexer_budget,
            "num_experts": c.num_logical_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "moe_intermediate_size": c.moe_intermediate_size,
            "shared_expert_intermediate_size": c.shared_expert_intermediate_size,
            "option_c_large_slots": c.option_c_large_slots,
            "option_c_small_slots": c.option_c_small_slots,
            "option_c_num_small_layers": c.option_c_num_small_layers,
            "mtp_physical_slots": c.mtp_physical_slots,
            "ngram_size": c.ngram_size,
            "heads_per_ngram": c.heads_per_ngram,
            "ngram_vocab_size_base": c.ngram_vocab_size_base,
            "make_ngram_vocab_size_divisible_by": c.ple_alignment,
            "split_ngram_parts": c.split_ngram_parts,
            "ple_embed_dim": c.ple_embed_dim,
            "ple_conv_kernel_size": c.ple_conv_kernel_size,
            "ple_layer_ids": [c.ple_inject_layer + 1],
            "eos_token_id": c.vocab_size - 1,
            "hot_ple_rows": c.hot_ple_rows,
            "vision_params": 0,
            "workspace_bytes": c.workspace_bytes,
        }
    }
    (out_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")

    shard0: dict[str, torch.Tensor] = {
        f"{text_pfx}.embed_tokens.weight": teacher.embed_tokens.weight.detach(),
        "lm_head.weight": teacher.lm_head.weight.detach(),
        f"{text_pfx}.hyper_connection_mixer.hc_norm.weight": teacher.terminal_hc.norm_weight.detach(),
        f"{text_pfx}.hyper_connection_mixer.input_mix_weight_down.weight": teacher.terminal_hc.mix_down.weight.detach(),
        f"{text_pfx}.hyper_connection_mixer.input_mix_weight_up.weight": teacher.terminal_hc.mix_up.weight.detach(),
    }
    bufs = teacher.ple_buffers
    ple_pfx = f"{text_pfx}.layers.{c.ple_inject_layer}.ple.ple_embedding"
    shard1: dict[str, torch.Tensor] = {
        f"{ple_pfx}.layer_multipliers": bufs.layer_multipliers.detach(),
        f"{ple_pfx}.ngram_heads_offsets": bufs.ngram_heads_offsets.detach(),
        f"{ple_pfx}.ngram_heads_vocab_sizes": bufs.ngram_heads_vocab_sizes.detach(),
    }
    backing = teacher.ple_table.backing_table.detach()
    if sharded_ple:
        n_parts = max(1, c.split_ngram_parts)
        rows_per = int(backing.shape[0]) // n_parts
        for p_i in range(n_parts):
            s_r = p_i * rows_per
            e_r = int(backing.shape[0]) if p_i == n_parts - 1 else (p_i + 1) * rows_per
            shard1[f"{ple_pfx}.ngram_embedding.shard_{p_i}"] = backing[s_r:e_r]
    else:
        shard1[f"{ple_pfx}.ngram_embedding.weight"] = backing

    for l_idx, layer in enumerate(teacher.layers):
        lp = f"{text_pfx}.layers.{l_idx}"
        dst = shard0 if l_idx % 2 == 0 else shard1
        for tag, hc in (("attn_hyper_connection", layer.attn_hc), ("mlp_hyper_connection", layer.moe_hc)):
            dst[f"{lp}.{tag}.hc_norm.weight"] = hc.norm_weight.detach()
            dst[f"{lp}.{tag}.input_mix_weight_down.weight"] = hc.mix_down.weight.detach()
            dst[f"{lp}.{tag}.input_mix_weight_up.weight"] = hc.mix_up.weight.detach()
            dst[f"{lp}.{tag}.block_inject_weight.weight"] = hc.inject_proj.weight.detach()
        if layer.ple_inject is not None:
            pp = f"{lp}.ple"
            dst[f"{pp}.key_proj.weight"] = layer.ple_inject.key_proj.weight.detach()
            dst[f"{pp}.value_proj.weight"] = layer.ple_inject.value_proj.weight.detach()
            dst[f"{pp}.conv1d.weight"] = layer.ple_inject.conv1d.weight.detach()
            q_nm, k_nm, o_nm = (
                ("norm_query", "norm_key", "norm_conv") if sharded_ple else ("q_norm", "k_norm", "out_norm")
            )
            dst[f"{pp}.{q_nm}.weight"] = layer.ple_inject.q_norm.detach()
            dst[f"{pp}.{k_nm}.weight"] = layer.ple_inject.k_norm.detach()
            dst[f"{pp}.{o_nm}.weight"] = layer.ple_inject.out_norm.detach()
        if layer.layer_type == "linear_attention":
            gp = f"{lp}.linear_attn"
            g = layer.attn_block
            dst[f"{gp}.in_proj_qkv.weight"] = g.in_proj_qkv.weight.detach()
            dst[f"{gp}.in_proj_z.weight"] = g.in_proj_z.weight.detach()
            dst[f"{gp}.in_proj_a.weight"] = g.in_proj_a.weight.detach()
            dst[f"{gp}.in_proj_b.weight"] = g.in_proj_b.weight.detach()
            dst[f"{gp}.out_proj.weight"] = g.out_proj.weight.detach()
            dst[f"{gp}.conv1d.weight"] = g.conv1d.weight.detach()
            dst[f"{gp}.norm.weight"] = g.norm_weight.detach()
            dst[f"{gp}.A_log"] = g.A_log.detach()
            dst[f"{gp}.dt_bias"] = g.dt_bias.detach()
        else:
            sp = f"{lp}.self_attn"
            q = layer.attn_block
            for a in ("q_proj", "k_proj", "v_proj", "o_proj"):
                dst[f"{sp}.{a}.weight"] = getattr(q, a).weight.detach()
            dst[f"{sp}.q_norm.weight"] = q.q_norm.detach()
            dst[f"{sp}.k_norm.weight"] = q.k_norm.detach()
            dst[f"{sp}.indexer.index_qk_proj.weight"] = q.indexer.index_qk_proj.weight.detach()
            dst[f"{sp}.indexer.q_layernorm.weight"] = q.indexer.q_layernorm.detach()
            dst[f"{sp}.indexer.k_layernorm.weight"] = q.indexer.k_layernorm.detach()
        _export_moe_tensors(
            dst, f"{lp}.mlp", layer.moe_block, split_shared_proj=split_shared_proj, unfused_experts=unfused_experts
        )

    if include_mtp and teacher.mtp_block is not None:
        mb = teacher.mtp_block
        mp = "mtp"
        mlp0 = f"{mp}.layers.0"
        shard1[f"{mp}.pre_fc_norm_embedding.weight"] = mb.enorm_w.detach()
        shard1[f"{mp}.pre_fc_norm_hidden.weight"] = mb.hnorm_w.detach()
        if fused_mtp_fc:
            shard1[f"{mp}.fc.weight"] = torch.cat([mb.eh_proj_e.weight.detach(), mb.eh_proj_h.weight.detach()], dim=1)
        else:
            shard1[f"{mp}.fc_embedding.weight"] = mb.eh_proj_e.weight.detach()
            shard1[f"{mp}.fc_hidden.weight"] = mb.eh_proj_h.weight.detach()
        for tag, hc in (("attn_hyper_connection", mb.attn_hc), ("mlp_hyper_connection", mb.moe_hc)):
            shard1[f"{mlp0}.{tag}.hc_norm.weight"] = hc.norm_weight.detach()
            shard1[f"{mlp0}.{tag}.input_mix_weight_down.weight"] = hc.mix_down.weight.detach()
            shard1[f"{mlp0}.{tag}.input_mix_weight_up.weight"] = hc.mix_up.weight.detach()
            shard1[f"{mlp0}.{tag}.block_inject_weight.weight"] = hc.inject_proj.weight.detach()
        mq = mb.attn_block
        for a in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shard1[f"{mlp0}.self_attn.{a}.weight"] = getattr(mq, a).weight.detach()
        shard1[f"{mlp0}.self_attn.q_norm.weight"] = mq.q_norm.detach()
        shard1[f"{mlp0}.self_attn.k_norm.weight"] = mq.k_norm.detach()
        shard1[f"{mlp0}.self_attn.indexer.index_qk_proj.weight"] = mq.indexer.index_qk_proj.weight.detach()
        shard1[f"{mlp0}.self_attn.indexer.q_layernorm.weight"] = mq.indexer.q_layernorm.detach()
        shard1[f"{mlp0}.self_attn.indexer.k_layernorm.weight"] = mq.indexer.k_layernorm.detach()
        _export_moe_tensors(
            shard1, f"{mlp0}.mlp", mb.moe_block, split_shared_proj=split_shared_proj, unfused_experts=unfused_experts
        )
        shard1[f"{mp}.hyper_connection_mixer.hc_norm.weight"] = mb.terminal_hc.norm_weight.detach()
        shard1[f"{mp}.hyper_connection_mixer.input_mix_weight_down.weight"] = mb.terminal_hc.mix_down.weight.detach()
        shard1[f"{mp}.hyper_connection_mixer.input_mix_weight_up.weight"] = mb.terminal_hc.mix_up.weight.detach()

    if single_file:
        merged = {**shard0, **shard1}
        write_safetensors_file_v80(out_dir / "model.safetensors", merged)
    else:
        sf0, sf1 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
        write_safetensors_file_v80(out_dir / sf0, shard0)
        write_safetensors_file_v80(out_dir / sf1, shard1)
        wmap = {k: sf0 for k in shard0}
        wmap.update({k: sf1 for k in shard1})
        (out_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    return out_dir


def test_package_exports_w8_linear_and_w8_embedding() -> None:
    assert "Qwen4OptionCModelV80" in q4.__all__
    assert "W8EmbeddingV80" in q4.__all__
    assert "stream_transpile_hf_safetensors_v80" in q4.__all__
    lin = nn.Linear(16, 12, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.normal_(0.0, 0.2)
    w8 = W8LinearV80.from_linear(lin)
    w8_chunked = W8LinearV80.from_linear(lin, row_chunk_size=5)
    x = torch.randn((2, 4, 16), dtype=torch.bfloat16)
    assert float((lin(x).float() - w8(x).float()).abs().max().item()) < 0.05
    assert torch.equal(w8(x), w8_chunked(x))
    # R3-P0-01c: Custom W8 autograd retains ZERO dequantized BF16 weights & matches exact backward gradient!
    x1 = x.detach().clone().requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    saved_dtypes: list[torch.dtype] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_dtypes.append(t.dtype), t)[1], lambda t: t):
        w8(x1).float().sum().backward()
        w8_chunked(x2).float().sum().backward()
    assert x1.grad is not None and x2.grad is not None
    assert float((x1.grad.float() - x2.grad.float()).abs().max().item()) <= 0.02
    assert torch.int8 in saved_dtypes
    with pytest.raises(ValueError, match="row_chunk_size"):
        W8LinearV80(16, 12, row_chunk_size=0)

    emb = nn.Embedding(32, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        emb.weight.normal_(0.0, 0.2)
    w8_emb = W8EmbeddingV80.from_embedding(emb)
    ids = torch.tensor([[1, 5, 19, 31]], dtype=torch.int64)
    assert float((emb(ids).float() - w8_emb(ids).float()).abs().max().item()) < 0.05

    holder = nn.Module()
    holder.proj = nn.Linear(16, 12, bias=False, dtype=torch.bfloat16)
    _copy_linear_or_w8_v80(holder, "proj", lin, quantize_w8=False)
    assert torch.equal(holder.proj.weight, lin.weight)
    _copy_linear_or_w8_v80(holder, "proj", w8, quantize_w8=True)
    assert isinstance(holder.proj, W8LinearV80)
    with pytest.raises(TypeError, match="Unsupported linear"):
        _copy_linear_or_w8_v80(holder, "proj", nn.Identity(), quantize_w8=True)


def test_composed_student_causality_cached_decode_and_32k_memory_bound() -> None:
    cfg = build_mini_qwen4_config_v80()
    bad_cfg = Qwen4OptionCConfigV80(**{**cfg.__dict__, "num_attention_heads": 5, "num_key_value_heads": 2})
    with pytest.raises(ValueError, match="divisible"):
        Qwen4QSASparseAttentionV80(bad_cfg)

    qsa = Qwen4QSASparseAttentionV80(cfg, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Expected 1D"):
        qsa.set_head_budget_schedule(torch.ones((2, 2), dtype=torch.int32))
    qsa.set_head_budget_schedule(torch.tensor([2, 3, 5, 6], dtype=torch.int32))
    assert qsa.max_head_budget == 6
    qsa.set_head_budget_schedule(torch.tensor([2, 3, 4, 5], dtype=torch.int32), max_head_budget=5)
    assert qsa.max_head_budget == 5
    qsa.quantize_projections_w8()
    assert isinstance(qsa.q_proj, W8LinearV80)
    with pytest.raises(ValueError, match="Expected x"):
        qsa(torch.zeros((2, 64), dtype=torch.bfloat16))

    # Exercise n_groups == 0 (T < compress_ratio) + incremental KV cache + compressed c_keys + tail.
    x_tiny = torch.randn((1, 1, cfg.hidden_size), dtype=torch.bfloat16)
    y_tiny, c_tiny = qsa(x_tiny, use_dyadic_box=True)
    assert y_tiny.shape == (1, 1, cfg.hidden_size)
    x_odd = torch.randn((1, 5, cfg.hidden_size), dtype=torch.bfloat16)
    y_odd_box, c_odd = qsa(x_odd, kv_cache=c_tiny, use_dyadic_box=True, return_head_stats=True)
    y_odd_flat, _ = qsa(x_odd, kv_cache=c_tiny, use_dyadic_box=False)
    assert float((y_odd_box.float() - y_odd_flat.float()).abs().max().item()) == 0.0
    # Additional 1-token decode step hitting elif isinstance(prev_c, Tensor) (n_new_g == 0 with existing c_keys).
    y_one, _ = qsa(x_tiny, kv_cache=c_odd, use_dyadic_box=True)
    assert y_one.shape == (1, 1, cfg.hidden_size)

    # P1-03: Future-length causal independence across BF16/FP16/FP32 (exact Astra R1 reproducer).
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        mc = Qwen4OptionCConfigV80.mini_smoke_v80()
        q_c = Qwen4QSASparseAttentionV80(mc, dtype=dt).eval()
        with torch.no_grad():
            q_c.set_head_budget_schedule(torch.tensor([1, 2, 3, 4], dtype=torch.int32))
            q_c.q_proj.weight.zero_()
            q_c.k_proj.weight.zero_()
            q_c.o_proj.weight.copy_(torch.eye(mc.hidden_size, dtype=dt))
            q_c.v_proj.weight.zero_()
            q_c.v_proj.weight[:, : mc.head_dim].copy_(torch.eye(mc.head_dim, dtype=dt))
            x16 = torch.zeros((1, 16, mc.hidden_size), dtype=dt)
            x16[0, 4, 0] = 1.0
            y6_f, _ = q_c(x16[:, :6], use_dyadic_box=False)
            y16_f, _ = q_c(x16, use_dyadic_box=False)
            y6_b, _ = q_c(x16[:, :6], use_dyadic_box=True)
            y16_b, _ = q_c(x16, use_dyadic_box=True)
            assert float((y6_f[0, 5].float() - y16_f[0, 5].float()).abs().max().item()) == 0.0
            assert float((y6_b[0, 5].float() - y16_b[0, 5].float()).abs().max().item()) == 0.0

    # P0-02: Verify production 32K QSA prefill never materializes [1,16,32768,32768] (>200 MB cap per tensor!).
    class _MaxAlloc(TorchDispatchMode):
        def __init__(self) -> None:
            self.max_bytes = 0

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            res = func(*args, **(kwargs or {}))
            for t in _iter_tensors_v80(res):
                self.max_bytes = max(self.max_bytes, int(t.numel() * t.element_size()))
            return res

    with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda:0"):
        p_cfg = Qwen4OptionCConfigV80()
        q32 = Qwen4QSASparseAttentionV80(p_cfg, q_chunk_size=32, dtype=torch.bfloat16)
        x32 = torch.zeros((1, 4096, p_cfg.hidden_size), device="cuda:0", dtype=torch.bfloat16)
        with _MaxAlloc() as ma:
            _ = q32(x32, use_dyadic_box=False)
        assert ma.max_bytes < 150_000_000

    # Teacher MoE chunking parity + validation + unnormalized top-k branch.
    t_moe = Qwen4TeacherMoELayerV80(64, 16, 16, top_k=4, norm_topk_prob=False, token_chunk_size=3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Expected x"):
        t_moe(torch.zeros((2, 64), dtype=torch.bfloat16))
    m_out, t_ids, t_w = t_moe(torch.randn((2, 4, 64), dtype=torch.bfloat16))
    assert m_out.shape == (2, 4, 64) and t_ids.shape == (2, 4, 4) and t_w.shape == (2, 4, 4)

    # P1-01: Cached decode PLE trigram equivalence across BF16/FP16/FP32 + recurrent-only rollback ring.
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        teacher = build_mini_qwen4_teacher_v80(cfg, seed=202660, dtype=dt)
        tri = torch.tensor([[9, 15, 42]], dtype=torch.int64)
        with torch.no_grad():
            o_full = teacher(tri, use_dyadic_box=False)
            o_pre = teacher(tri[:, :2], use_dyadic_box=False)
            o_dec = teacher(tri[:, 2:], cache=o_pre["cache"], use_dyadic_box=False)
            assert torch.equal(o_full["ple_row_ids"][:, -1], o_dec["ple_row_ids"][:, -1])
            tol = 1e-2 if dt == torch.bfloat16 else (2e-3 if dt == torch.float16 else 1e-5)
            assert float((o_full["logits"][:, -1].float() - o_dec["logits"][:, -1].float()).abs().max().item()) <= tol

    teacher = build_mini_qwen4_teacher_v80(cfg, seed=11)
    with pytest.raises(ValueError, match="slot_schedule length"):
        Qwen4OptionCModelV80(cfg, slot_schedule=[6], ple_table=teacher.ple_table, ple_buffers=teacher.ple_buffers)
    with pytest.raises(ValueError, match="input_ids must be 2D"):
        teacher(torch.zeros((8,), dtype=torch.int64))
    no_mtp_cfg = Qwen4OptionCConfigV80(**{**cfg.__dict__, "num_mtp_layers": 0})
    no_mtp_model = Qwen4OptionCModelV80(
        no_mtp_cfg,
        ple_table=teacher.ple_table,
        ple_buffers=teacher.ple_buffers,
        is_teacher=False,
        quantize_embed_w8=True,
    )
    assert no_mtp_model.embed_device.type == "cpu"
    assert isinstance(no_mtp_model.lm_head, W8LinearV80)
    assert pack_student_non_expert_w8_v80(no_mtp_model) is no_mtp_model
    unpacked_s = Qwen4OptionCModelV80(
        cfg, ple_table=teacher.ple_table, ple_buffers=teacher.ple_buffers, is_teacher=False, quantize_embed_w8=False
    )
    assert isinstance(unpacked_s.embed_tokens, nn.Embedding)
    pack_student_non_expert_w8_v80(unpacked_s)
    assert isinstance(unpacked_s.embed_tokens, W8EmbeddingV80) and isinstance(unpacked_s.lm_head, W8LinearV80)
    with pytest.raises(ValueError, match="without an MTP"):
        no_mtp_model.draft_mtp(torch.zeros((1, 2, 64), dtype=torch.bfloat16), torch.ones((1, 2), dtype=torch.int64))

    # P1-08: Recurrent-only decode cache snapshot excludes KV banks & restores exact logits via O(1) truncation!
    toks = _tok_batch(cfg.vocab_size, bsz=2, seq_len=8, seed=19)
    pref = teacher(toks, use_dyadic_box=True)
    flat_rec = flatten_decode_cache_v80(pref["cache"], recurrent_only=True)
    assert not any(k.endswith((".k", ".v", ".c_keys")) for k in flat_rec)
    flat_full = flatten_decode_cache_v80(pref["cache"], recurrent_only=False)
    assert any(k.endswith(".k") for k in flat_full)
    assert "layers" in restore_decode_cache_v80(flat_full, live_cache=None)
    assert flatten_decode_cache_v80({"layers": {0: {"meta": 1, "qsa_cache": {"meta": 1}}}}) == {}
    restore_decode_cache_v80(
        {"L0.qsa_cache.kv_len": torch.tensor(2, dtype=torch.int64)}, live_cache={"layers": {0: {"qsa_cache": {}}}}
    )
    ring = RollbackHistoryBufferV80(max_versions=6)
    ring.snapshot(0, flat_rec)
    nxt = toks[:, -1:]
    with torch.no_grad():
        c0 = restore_decode_cache_v80(
            ring.restore(0), live_cache=pref["cache"], compress_ratio=cfg.indexer_compress_ratio
        )
        d1 = teacher(nxt, cache=c0, use_dyadic_box=True)
        c1_rb = restore_decode_cache_v80(
            ring.restore(0), live_cache=d1["cache"], compress_ratio=cfg.indexer_compress_ratio
        )
        d2 = teacher(nxt, cache=c1_rb, use_dyadic_box=True)
    assert torch.equal(d1["logits"], d2["logits"])
    with pytest.raises(ValueError, match="Malformed"):
        restore_decode_cache_v80({"badkey": torch.zeros(1)})
    with pytest.raises(ValueError, match="Unsupported cache nesting"):
        restore_decode_cache_v80({"L0.a.b.c": torch.zeros(1)})

    # R3-P0-01 & R3-P0-03 & R3-P1-01: HF-exact logits_to_keep, return_logits=False, prefetched PLE & fail-closed KL!
    out_k1 = teacher(toks, use_dyadic_box=False, logits_to_keep=1)
    assert tuple(out_k1["logits"].shape) == (2, 1, cfg.vocab_size) and out_k1["logits_to_keep_applied"] == 1
    out_k0 = teacher(toks, use_dyadic_box=False, logits_to_keep=0)
    assert tuple(out_k0["logits"].shape) == (2, 8, cfg.vocab_size) and out_k0["logits_to_keep_applied"] == 8
    staged_cold = teacher.ple_table.prefetch_cold_rows_cpu(out_k0["ple_row_ids"])
    out_pf = teacher(toks, use_dyadic_box=False, logits_to_keep=0, prefetched_ple_cold_rows=staged_cold)
    assert torch.equal(out_k0["logits"], out_pf["logits"])
    out_nolog = teacher(toks, use_dyadic_box=False, return_logits=False)
    assert out_nolog["logits"] is None and out_nolog["logits_to_keep_applied"] == 0
    with pytest.raises(ValueError, match="logits_to_keep"):
        teacher(toks, logits_to_keep=-1)

    # Chunked KL exactness + fail-closed shape mismatch (zero silent broadcast at B*T >= 541!).
    kl_full, ag_full = compute_chunked_kl_and_agree_v80(
        out_nolog["hidden"], out_nolog["hidden"], teacher.lm_head, teacher.lm_head, token_chunk_size=5
    )
    assert float(kl_full.item()) == 0.0 and ag_full == 1.0
    with pytest.raises(ValueError, match="Hidden shape mismatch"):
        compute_chunked_kl_and_agree_v80(
            out_nolog["hidden"], out_nolog["hidden"][:, :1, :], teacher.lm_head, teacher.lm_head
        )
    with pytest.raises(ValueError, match="token_chunk_size"):
        compute_chunked_kl_and_agree_v80(
            out_nolog["hidden"], out_nolog["hidden"], teacher.lm_head, teacher.lm_head, token_chunk_size=0
        )
    from chord_v80.qwen4_moe_transpile.selective_o6_healing import _kl_and_agree_v80

    with pytest.raises(ValueError, match="KL shape mismatch"):
        _kl_and_agree_v80(out_k0["logits"], out_k1["logits"])

    with FakeTensorMode(allow_non_fake_inputs=False), torch.device("cuda:0"):
        prod_lm = W8LinearV80(2048, 248_320, dtype=torch.bfloat16)
        h_last = torch.zeros((1, 1, 2048), dtype=torch.bfloat16, requires_grad=True)
        max_alloc_b = 0
        saved_lm_b = 0

        class _MaxAllocMode(TorchDispatchMode):
            def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                nonlocal max_alloc_b
                res = func(*args, **(kwargs or {}))
                items = res if isinstance(res, (tuple, list)) else (res,)
                for it in items:
                    if isinstance(it, torch.Tensor):
                        max_alloc_b = max(max_alloc_b, int(it.numel() * it.element_size()))
                return res

        def _pack_count(t: torch.Tensor) -> torch.Tensor:
            nonlocal saved_lm_b
            if t is not prod_lm.weight_w8 and t is not prod_lm.weight_scales:
                saved_lm_b += int(t.numel() * t.element_size())
            return t

        with _MaxAllocMode(), torch.autograd.graph.saved_tensors_hooks(_pack_count, lambda t: t):
            y_lm = prod_lm(h_last)
        assert tuple(y_lm.shape) == (1, 1, 248_320)
        assert max_alloc_b < 200 * (1 << 20), f"Chunked W8 lm_head allocated {max_alloc_b} B!"
        assert saved_lm_b == 0, f"W8LinearV80 retained {saved_lm_b} B of non-buffer tensors in autograd!"


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed in Zero-transformers coverage env")
def test_genuine_transformers_qwen4_full_model_parity(tmp_path: Path) -> None:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    from chord_v80.qwen4_moe_transpile.tiered_ple import PLEAddressingBuffersV80, TieredLosslessPLETableV80

    for dt, tol in ((torch.bfloat16, 5e-3), (torch.float16, 1e-3), (torch.float32, 1e-6)):
        hf_cfg = Qwen4MoeTextConfig(
            hidden_size=64,
            vocab_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            hc_count=4,
            hc_lowrank=16,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=2,
            num_experts=16,
            num_experts_per_tok=4,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=32,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=4,
            ple_embed_dim=64,
            ple_conv_kernel_size=4,
            ple_layer_ids=[2],
            layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
            output_gate_type="sigmoid",
            eos_token_id=127,
        )
        hf_cfg._attn_implementation = "eager"
        torch.manual_seed(42)
        hf_m = Qwen4MoeForCausalLM(hf_cfg).to(dtype=dt).eval()
        our_cfg = Qwen4OptionCConfigV80.from_hf_config_dict(hf_cfg.to_dict())
        hf_ple = hf_m.model.layers[1].ple.ple_embedding
        backing = hf_ple.ngram_embedding.weight.detach().clone()
        bufs = PLEAddressingBuffersV80(
            layer_multipliers=hf_ple.layer_multipliers.detach().clone().to(torch.int64),
            ngram_heads_offsets=hf_ple.ngram_heads_offsets.detach().clone().to(torch.int64),
            ngram_heads_vocab_sizes=hf_ple.ngram_heads_vocab_sizes.detach().clone().to(torch.int64),
            shard_rows=max(1, int(backing.shape[0]) // 4),
            total_rows=int(backing.shape[0]),
            eos_token_id=127,
            from_checkpoint=True,
        )
        ple_tbl = TieredLosslessPLETableV80(
            backing, torch.arange(min(32, int(backing.shape[0])), dtype=torch.int64), hot_device="cpu"
        )
        our_m = Qwen4OptionCModelV80(our_cfg, is_teacher=True, ple_table=ple_tbl, ple_buffers=bufs, dtype=dt).eval()
        with torch.no_grad():
            our_m.embed_tokens.weight.copy_(hf_m.model.embed_tokens.weight)
            our_m.lm_head.weight.copy_(hf_m.lm_head.weight)
            our_m.terminal_hc.norm_weight.copy_(hf_m.model.hyper_connection_mixer.hc_norm.weight)
            our_m.terminal_hc.mix_down.weight.copy_(hf_m.model.hyper_connection_mixer.input_mix_weight_down.weight)
            our_m.terminal_hc.mix_up.weight.copy_(hf_m.model.hyper_connection_mixer.input_mix_weight_up.weight)
            for i in range(4):
                hl, ol = hf_m.model.layers[i], our_m.layers[i]
                for h_hc, o_hc in ((hl.attn_hyper_connection, ol.attn_hc), (hl.mlp_hyper_connection, ol.moe_hc)):
                    o_hc.norm_weight.copy_(h_hc.hc_norm.weight)
                    o_hc.mix_down.weight.copy_(h_hc.input_mix_weight_down.weight)
                    o_hc.mix_up.weight.copy_(h_hc.input_mix_weight_up.weight)
                    o_hc.inject_proj.weight.copy_(h_hc.block_inject_weight.weight)
                if ol.ple_inject is not None:
                    ol.ple_inject.key_proj.weight.copy_(hl.ple.key_proj.weight)
                    ol.ple_inject.value_proj.weight.copy_(hl.ple.value_proj.weight)
                    ol.ple_inject.conv1d.weight.copy_(hl.ple.conv1d.weight)
                    ol.ple_inject.q_norm.copy_(hl.ple.norm_query.weight)
                    ol.ple_inject.k_norm.copy_(hl.ple.norm_key.weight)
                    ol.ple_inject.out_norm.copy_(hl.ple.norm_conv.weight)
                if ol.layer_type == "linear_attention":
                    hg, og = hl.linear_attn, ol.attn_block
                    for a in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "conv1d"):
                        getattr(og, a).weight.copy_(getattr(hg, a).weight)
                    og.norm_weight.copy_(hg.norm.weight)
                    og.A_log.copy_(hg.A_log.to(og.A_log.dtype))
                    og.dt_bias.copy_(hg.dt_bias.to(og.dt_bias.dtype))
                else:
                    hq, oq = hl.self_attn, ol.attn_block
                    for a in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        getattr(oq, a).weight.copy_(getattr(hq, a).weight)
                    oq.q_norm.copy_(hq.q_norm.weight)
                    oq.k_norm.copy_(hq.k_norm.weight)
                    oq.indexer.index_qk_proj.weight.copy_(hq.indexer.index_qk_proj.weight)
                    oq.indexer.q_layernorm.copy_(hq.indexer.q_layernorm.weight)
                    oq.indexer.k_layernorm.copy_(hq.indexer.k_layernorm.weight)
                hm, om = hl.mlp, ol.moe_block
                om.router.weight.copy_(hm.gate.weight)
                om.shared_gate.weight.copy_(hm.shared_expert_gate.weight)
                om.shared_gate_up.weight.copy_(
                    torch.cat([hm.shared_expert.gate_proj.weight, hm.shared_expert.up_proj.weight], dim=0)
                )
                om.shared_down.weight.copy_(hm.shared_expert.down_proj.weight)
                om.gate_up_proj.copy_(hm.experts.gate_up_proj)
                om.down_proj.copy_(hm.experts.down_proj)
            toks = torch.tensor([[9, 15, 42, 7, 33, 88, 12, 55]], dtype=torch.int64)
            hf_logits = hf_m(input_ids=toks).logits
            our_logits = our_m(toks, use_dyadic_box=True)["logits"]
            assert float((hf_logits.float() - our_logits.float()).abs().max().item()) <= tol
            assert torch.equal(hf_logits.argmax(dim=-1), our_logits.argmax(dim=-1))

            # R2-P0-03: Native transformers 5.27.1 `save_pretrained` (unfused per-expert shards) -> streaming transpile!
            if dt == torch.bfloat16:
                native_dir = tmp_path / "hf_native_save_pretrained"
                hf_m.save_pretrained(native_dir, max_shard_size="200KB", safe_serialization=True)
                cal_ids = _tok_batch(hf_cfg.vocab_size, bsz=2, seq_len=12, seed=71)
                ev_ids = _tok_batch(hf_cfg.vocab_size, bsz=2, seq_len=12, seed=72)
                st_res = stream_transpile_hf_safetensors_v80(
                    native_dir, cal_ids, device="cpu", dtype=torch.bfloat16, quantize_w8=True, ple_eval_ids=ev_ids
                )
                assert st_res["ok"] is True
                assert st_res["mtp_transpiled"] is False and st_res["student"].mtp_block is None
                assert st_res["ple_prefetch_cert"]["fits"] is True


def test_safetensors_streaming_single_layer_transpiler_and_errors(tmp_path: Path) -> None:
    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=202660, dtype=torch.bfloat16)
    calib_ids = _tok_batch(cfg.vocab_size, bsz=2, seq_len=16, seed=55)
    eval_ids = _tok_batch(cfg.vocab_size, bsz=2, seq_len=16, seed=56)

    # 1. R2-P0-02 & R2-P0-04: Sharded PLE + native MTP (fused fc) + weakref <= 1 teacher layer + 0.0 cross-seed diff!
    ckpt_dir = _export_teacher_to_sharded_safetensors(
        teacher, tmp_path / "ckpt_sharded_mtp", split_shared_proj=True, sharded_ple=True, include_mtp=True
    )
    live_layers: list[weakref.ref[Any]] = []
    live_moes: list[weakref.ref[Any]] = []
    max_live_layers = 0
    max_live_moes = 0
    orig_loader = _st_stream._load_single_teacher_layer_v80

    def _tracked_loader(*args: Any, **kwargs: Any) -> Any:
        nonlocal max_live_layers, max_live_moes
        gc.collect()
        layer = orig_loader(*args, **kwargs)
        live_layers.append(weakref.ref(layer))
        live_moes.append(weakref.ref(layer.moe_block))
        max_live_layers = max(max_live_layers, sum(1 for r in live_layers if r() is not None))
        max_live_moes = max(max_live_moes, sum(1 for r in live_moes if r() is not None))
        return layer

    _st_stream._load_single_teacher_layer_v80 = _tracked_loader  # type: ignore[assignment]
    try:
        torch.manual_seed(11)
        res = stream_transpile_hf_safetensors_v80(
            ckpt_dir,
            calib_ids,
            cfg=cfg,
            device="cpu",
            dtype=torch.bfloat16,
            quantize_w8=True,
            ple_eval_ids=eval_ids,
        )
    finally:
        _st_stream._load_single_teacher_layer_v80 = orig_loader  # type: ignore[assignment]

    assert max_live_layers == 1 and max_live_moes == 1
    assert res["ok"] is True
    assert res["mtp_transpiled"] is True
    assert res["mtp_tensors_supplied"] > 0 and res["mtp_tensors_consumed"] == res["mtp_tensors_supplied"]
    assert res["mtp_merge_cert"] is not None
    assert int(res["student"].mtp_block.moe_block.gate_up_w8.abs().sum().item()) > 0
    assert isinstance(res["student"].embed_tokens, W8EmbeddingV80)
    assert res["ple_prefetch_cert"]["fits"] is True and res["ple_prefetch_cert"]["total_cold_accesses"] > 0

    # Cross-seed determinism: identical checkpoint under different random init seeds yields 0.0 draft-logit diff!
    torch.manual_seed(99)
    res_seed2 = stream_transpile_hf_safetensors_v80(
        ckpt_dir, calib_ids, cfg=cfg, device="cpu", dtype=torch.bfloat16, quantize_w8=True
    )
    with torch.no_grad():
        o1 = res["student"](calib_ids, use_dyadic_box=True)
        o2 = res_seed2["student"](calib_ids, use_dyadic_box=True)
        d1 = res["student"].draft_mtp(o1["hidden"][:, :-1, :], calib_ids[:, 1:], use_dyadic_box=True)["draft_logits"]
        d2 = res_seed2["student"].draft_mtp(o2["hidden"][:, :-1, :], calib_ids[:, 1:], use_dyadic_box=True)[
            "draft_logits"
        ]
    assert float((d1.float() - d2.float()).abs().max().item()) == 0.0

    # 2. R2-P0-03: `model.language_model.*` namespace + unfused per-expert shards + split MTP eh_proj_e/eh_proj_h!
    ckpt_lm = _export_teacher_to_sharded_safetensors(
        teacher,
        tmp_path / "ckpt_lang_unfused",
        text_pfx="model.language_model",
        split_shared_proj=True,
        sharded_ple=True,
        unfused_experts=True,
        include_mtp=True,
        fused_mtp_fc=False,
    )
    res_lm = stream_transpile_hf_safetensors_v80(
        ckpt_lm, calib_ids, device="cpu", dtype=torch.bfloat16, quantize_w8=True
    )
    assert res_lm["ok"] is True and res_lm["mtp_transpiled"] is True
    assert res_lm["mtp_tensors_consumed"] == res_lm["mtp_tensors_supplied"]

    # 3. Single-file model.safetensors + unsharded PLE + fused shared + quantize_w8=False + no-MTP omission & guard.
    no_mtp_cfg = Qwen4OptionCConfigV80(**{**cfg.__dict__, "num_mtp_layers": 0})
    t2 = build_mini_qwen4_teacher_v80(no_mtp_cfg, seed=202661, dtype=torch.bfloat16)
    ckpt_single = _export_teacher_to_sharded_safetensors(
        t2, tmp_path / "ckpt_single", split_shared_proj=False, sharded_ple=False, include_mtp=False, single_file=True
    )
    res2 = stream_transpile_hf_safetensors_v80(
        ckpt_single, calib_ids, device="cpu", dtype=torch.bfloat16, quantize_w8=False, enforce_admission=False
    )
    assert res2["ok"] is True and res2["mtp_transpiled"] is False and res2["student"].mtp_block is None
    with pytest.raises(ValueError, match="missing required MTP"):
        stream_transpile_hf_safetensors_v80(ckpt_single, calib_ids, require_mtp=True)

    # 4. R2-P1-01: Missing PLE shard_0, gap, incomplete count, duplicate index & short rows all fail closed!
    idx_p = ckpt_dir / "model.safetensors.index.json"
    orig_idx = json.loads(idx_p.read_text(encoding="utf-8"))
    no_s0 = tmp_path / "ckpt_no_shard0"
    no_s0.mkdir()
    for p in ckpt_dir.iterdir():
        if p.name != "model.safetensors.index.json":
            (no_s0 / p.name).write_bytes(p.read_bytes())
    wmap_no_s0 = {k: v for k, v in orig_idx["weight_map"].items() if not k.endswith(".shard_0")}
    (no_s0 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap_no_s0}), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing/non-contiguous PLE partition"):
        stream_transpile_hf_safetensors_v80(no_s0, calib_ids, require_complete_index=False)

    wmap_no_last = {k: v for k, v in orig_idx["weight_map"].items() if not k.endswith(".shard_3")}
    (no_s0 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap_no_last}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete PLE partitions"):
        stream_transpile_hf_safetensors_v80(no_s0, calib_ids, require_complete_index=False)

    # 5. CLI local safetensors runner (both output_json=Path and output_json=None + Ozaki guard).
    st_json = tmp_path / "dir_transpile.json"
    d_rep = run_safetensors_dir_transpile_v80(ckpt_dir, output_json=st_json)
    assert d_rep["ok"] is True and d_rep["metadata_plan_only"] is False and d_rep["mtp_transpiled"] is True
    validate_run_provenance_v80(d_rep["run_provenance"])
    assert run_safetensors_dir_transpile_v80(ckpt_dir, output_json=None)["ok"] is True
    prev_oz = os.environ.pop("CUBLAS_EMULATE_DOUBLE_PRECISION", None)
    try:
        with pytest.raises(RuntimeError, match="Ozaki FP64"):
            run_safetensors_dir_transpile_v80(ckpt_dir, require_ozaki=True)
    finally:
        if prev_oz is not None:
            os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = prev_oz

    # 6. Fail-closed reader/loader error paths.
    with pytest.raises(FileNotFoundError, match="Missing safetensors index"):
        SafetensorsShardReaderV80(tmp_path / "nonexistent")
    bad_idx_dir = tmp_path / "bad_idx"
    bad_idx_dir.mkdir()
    (bad_idx_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid safetensors index"):
        SafetensorsShardReaderV80(bad_idx_dir)
    (bad_idx_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "missing.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="missing shard"):
        SafetensorsShardReaderV80(bad_idx_dir)

    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated safetensors header length"):
        read_safetensors_header_v80(trunc)
    trunc.write_bytes((100).to_bytes(8, "little") + b"{}")
    with pytest.raises(ValueError, match="Truncated safetensors JSON header"):
        read_safetensors_header_v80(trunc)
    trunc.write_bytes((2).to_bytes(8, "little") + b"[]")
    with pytest.raises(ValueError, match="Invalid safetensors header"):
        read_safetensors_header_v80(trunc)

    with pytest.raises(ValueError, match="Unsupported safetensors dtype"):
        write_safetensors_file_v80(tmp_path / "c.safetensors", {"z": torch.zeros(2, dtype=torch.complex64)})

    empty_st = tmp_path / "empty_t"
    empty_st.mkdir()
    write_safetensors_file_v80(empty_st / "s.safetensors", {"e": torch.empty((0,), dtype=torch.float32)})
    (empty_st / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"e": "s.safetensors", "ghost": "s.safetensors"}}), encoding="utf-8"
    )
    rdr = SafetensorsShardReaderV80(empty_st)
    assert rdr.load_tensor("e").numel() == 0
    assert rdr.tensor_metadata("e")["shape"] == [0]
    with pytest.raises(KeyError, match="not found"):
        rdr.load_tensor("unknown")
    with pytest.raises(KeyError, match="not found"):
        rdr.tensor_metadata("unknown")
    with pytest.raises(KeyError, match="missing from header"):
        rdr.load_tensor("ghost")
    with pytest.raises(KeyError, match="missing from header"):
        rdr.tensor_metadata("ghost")
    with pytest.raises(KeyError, match="embed_tokens"):
        _st_io._resolve_text_prefix_v80(rdr)
    with pytest.raises(KeyError, match="lm_head"):
        _st_io._resolve_lm_head_key_v80(rdr, "model")
    with pytest.raises(KeyError, match="None of candidate"):
        _st_io._load_first_v80(rdr, ("a", "b"), torch.device("cpu"), torch.float32)
    with pytest.raises(FileNotFoundError, match="Missing HuggingFace config.json"):
        stream_transpile_hf_safetensors_v80(empty_st, calib_ids)
    with pytest.raises(ValueError, match="calib_ids must be 2D"):
        stream_transpile_hf_safetensors_v80(ckpt_dir, torch.ones((1, 1), dtype=torch.int64), cfg=cfg)
    with pytest.raises(ValueError, match="missing required PLE I64"):
        _st_io._load_ple_from_reader_v80(cfg, rdr)

    # Missing PLE embedding weight, duplicate shard index, inconsistent shard metadata & short backing rows.
    ple_err = tmp_path / "ple_err"
    ple_err.mkdir()
    base_ple = {
        "p.layer_multipliers": torch.tensor([1, 2, 3], dtype=torch.int64),
        "p.ngram_heads_offsets": torch.tensor([0, 10, 20, 30], dtype=torch.int64),
        "p.ngram_heads_vocab_sizes": torch.tensor([10, 10, 10, 10], dtype=torch.int64),
    }
    write_safetensors_file_v80(ple_err / "model.safetensors", base_ple)
    with pytest.raises(ValueError, match="missing PLE ngram_embedding"):
        _st_io._load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(ple_err))
    write_safetensors_file_v80(
        ple_err / "model.safetensors",
        {**base_ple, "p.ngram_embedding.weight": torch.zeros((8, 16), dtype=torch.bfloat16)},
    )
    with pytest.raises(ValueError, match="shorter than addressing"):
        _st_io._load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(ple_err))
    dup_shards = {
        **base_ple,
        "a.ngram_embedding.shard_0": torch.zeros((4, 16), dtype=torch.bfloat16),
        "b.ngram_embedding.shard_0": torch.zeros((4, 16), dtype=torch.bfloat16),
    }
    write_safetensors_file_v80(ple_err / "model.safetensors", dup_shards)
    with pytest.raises(ValueError, match="Duplicate PLE partition"):
        _st_io._load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(ple_err))
    bad_meta = {
        **base_ple,
        **{f"p.ngram_embedding.shard_{i}": torch.zeros((4, 16 if i else 8), dtype=torch.bfloat16) for i in range(4)},
    }
    write_safetensors_file_v80(ple_err / "model.safetensors", bad_meta)
    with pytest.raises(ValueError, match="Inconsistent PLE"):
        _st_io._load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(ple_err))
    short_sharded = {
        **base_ple,
        **{f"p.ngram_embedding.shard_{i}": torch.zeros((4, 16), dtype=torch.bfloat16) for i in range(4)},
    }
    write_safetensors_file_v80(ple_err / "model.safetensors", short_sharded)
    with pytest.raises(ValueError, match="shorter than addressing"):
        _st_io._load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(ple_err))
    # Missing MoE experts on a minimal reader containing router/shared only.
    m0 = teacher.layers[0].moe_block
    no_exp_dir = tmp_path / "no_exp_only"
    no_exp_dir.mkdir()
    write_safetensors_file_v80(
        no_exp_dir / "model.safetensors",
        {
            "m.gate.weight": m0.router.weight.detach(),
            "m.shared_expert_gate.weight": m0.shared_gate.weight.detach(),
            "m.shared_expert.gate_up_proj.weight": m0.shared_gate_up.weight.detach(),
            "m.shared_expert.down_proj.weight": m0.shared_down.weight.detach(),
        },
    )
    with pytest.raises(KeyError, match="Missing MoE experts"):
        _st_io._load_moe_from_reader_v80(
            m0, SafetensorsShardReaderV80(no_exp_dir), "m", torch.device("cpu"), torch.bfloat16
        )
    # Hardening polish: reject broadcastable shape mismatch, negative/non-positive PLE addressing, and 0-row PLE shard.
    with pytest.raises(ValueError, match="Shape mismatch"):
        _st_io._copy_exact_v80(torch.zeros((4, 8)), torch.zeros((1, 8)), "test.weight")
    neg_ple = {
        "p.layer_multipliers": torch.tensor([1, 2, 3], dtype=torch.int64),
        "p.ngram_heads_offsets": torch.tensor([-1, 10, 20, 30], dtype=torch.int64),
        "p.ngram_heads_vocab_sizes": torch.tensor([10, 10, 10, 10], dtype=torch.int64),
        "p.ngram_embedding.weight": torch.zeros((64, 16), dtype=torch.bfloat16),
    }
    write_safetensors_file_v80(ple_err / "model.safetensors", neg_ple)
    with pytest.raises(ValueError, match="Invalid PLE addressing"):
        _st_io._load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(ple_err))
    zero_row_sharded = {
        **base_ple,
        **{
            f"p.ngram_embedding.shard_{i}": torch.zeros((0 if i == 0 else 16, 16), dtype=torch.bfloat16)
            for i in range(4)
        },
    }
    write_safetensors_file_v80(ple_err / "model.safetensors", zero_row_sharded)
    with pytest.raises(ValueError, match="Inconsistent PLE"):
        _st_io._load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(ple_err))


def test_streaming_builder_admissions_plan_and_no_w8_branch(tmp_path: Path) -> None:
    adm_ok = enforce_qwen4_admission_v80("infer")
    assert adm_ok["admitted"] is True
    with pytest.raises(ValueError, match="cap_bytes must be positive"):
        enforce_qwen4_admission_v80("infer", cap_bytes=0)
    with pytest.raises(RuntimeError, match="admission rejected"):
        enforce_qwen4_admission_v80("infer", cap_bytes=1024)

    # Complete Pass-0 manifest vs missing shard / PLE addressing fail-closed checks (P1-04).
    idx_file = tmp_path / "model.safetensors.index.json"
    complete_wmap = {
        "model.visual.patch_embed.weight": "model-00001-of-00002.safetensors",
        "model.layers.0.linear_attn.in_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.1.ple.ple_embedding.layer_multipliers": "model-00002-of-00002.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_heads_offsets": "model-00002-of-00002.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": "model-00002-of-00002.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0": "model-00002-of-00002.safetensors",
        "model.layers.3.self_attn.indexer.index_qk_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00002.safetensors",
        "mtp.layers.0.mlp.experts.down_proj": "model-00002-of-00002.safetensors",
    }
    idx_file.write_text(json.dumps({"weight_map": complete_wmap}), encoding="utf-8")
    plan = plan_hf_33shard_streaming_order_v80(idx_file)
    assert plan["all_admitted"] is True and plan["metadata_plan_only"] is True
    assert plan["index_summary"]["bucket_counts"]["vision_excluded"] == 1

    missing_shard = tmp_path / "missing_shard.json"
    missing_shard.write_text(
        json.dumps({"weight_map": {k: v for k, v in complete_wmap.items() if "00002-of-00002" in v}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing_shards"):
        plan_hf_33shard_streaming_order_v80(missing_shard)

    no_ple_bufs = tmp_path / "no_ple_bufs.json"
    no_ple_bufs.write_text(
        json.dumps({"weight_map": {k: v for k, v in complete_wmap.items() if "layer_multipliers" not in k}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing_ple_addressing"):
        plan_hf_33shard_streaming_order_v80(no_ple_bufs)

    no_ple_shard = tmp_path / "no_ple_shard.json"
    no_ple_shard.write_text(
        json.dumps({"weight_map": {k: v for k, v in complete_wmap.items() if "shard_0" not in k}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="PLE table shard"):
        plan_hf_33shard_streaming_order_v80(no_ple_shard)

    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=202660)
    with pytest.raises(ValueError, match="calib_ids"):
        collect_streaming_calibration_v80(teacher, torch.ones((1, 1), dtype=torch.int64))

    calib_ids = _tok_batch(cfg.vocab_size, bsz=2, seq_len=16, seed=31)
    eval_ids = _tok_batch(cfg.vocab_size, bsz=2, seq_len=16, seed=32)
    built_w8 = build_option_c_student_streaming_v80(
        teacher, calib_ids, quantize_w8=True, enforce_admission=True, ple_eval_ids=eval_ids
    )
    assert built_w8["ok"] is True
    assert isinstance(built_w8["student"].embed_tokens, W8EmbeddingV80)
    assert built_w8["ledger"]["slot_ledger_reconciled"] is True
    assert built_w8["ple_prefetch_cert"]["total_cold_accesses"] > 0
    assert built_w8["ple_prefetch_cert"]["fits"] is True
    assert built_w8["head_budget_manifest"]["strictly_beats_uniform"] is True

    built_now8 = build_option_c_student_streaming_v80(teacher, calib_ids, quantize_w8=False, enforce_admission=False)
    assert built_now8["ok"] is True

    with pytest.raises(TypeError, match="Qwen4TeacherMoELayerV80"):
        build_option_c_student_streaming_v80(built_w8["student"], calib_ids, quantize_w8=True)
    no_mtp_cfg = Qwen4OptionCConfigV80(**{**cfg.__dict__, "num_mtp_layers": 0, "split_ngram_parts": 3})
    no_mtp_teacher = build_mini_qwen4_teacher_v80(no_mtp_cfg, seed=41)
    built_nomtp = build_option_c_student_streaming_v80(no_mtp_teacher, calib_ids, quantize_w8=True)
    assert built_nomtp["ok"] is True and built_nomtp["mtp_merge_cert"] is None

    with pytest.raises(ValueError, match="Rule 6 production gate"):
        validate_head_budget_manifest_v80(
            {"budget_policy": "uniform_uncalibrated_fallback", "head_budget_schedule": [[4, 4, 4, 4], [4, 4, 4, 4]]},
            num_qsa_layers=2,
            num_heads=4,
            require_calibrated=True,
        )


def test_selective_o6_healing_exact_dtype_rollback_and_non_regression() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        LowRankDownAdapterV80(0, 16, 64, rank=4)
    with pytest.raises(ValueError, match="at least one"):
        ChordO6SelectiveOptimizerV80([])

    p_dummy = nn.Parameter(torch.ones((4, 4), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="Invalid optimizer"):
        ChordO6SelectiveOptimizerV80([p_dummy], lr=0.0)
    opt_d = ChordO6SelectiveOptimizerV80([p_dummy], lr=1e-2, weight_decay=1e-2, rollback_safe=False)
    assert opt_d.persistent_state_bytes() == 8 * p_dummy.numel()
    assert opt_d.restore_best() is False
    assert opt_d.step() == 0.0
    p_dummy.grad = torch.ones_like(p_dummy)
    assert opt_d.step() > 0.0

    # P1-07: Exact-dtype rollback across BF16, FP16, and FP32 (0 corrupted parameters!).
    cfg = build_mini_qwen4_config_v80()
    calib_ids = _tok_batch(cfg.vocab_size, bsz=2, seq_len=12, seed=78)
    eval_ids = _tok_batch(cfg.vocab_size, bsz=2, seq_len=12, seed=79)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        teacher = build_mini_qwen4_teacher_v80(cfg, seed=77, dtype=dt)
        built = build_option_c_student_streaming_v80(teacher, calib_ids, quantize_w8=True)
        student = built["student"]
        with torch.no_grad():
            pre_logits = student(eval_ids, use_dyadic_box=True)["logits"].clone()
        arm = collect_selective_main_arm_params_v80(
            student, attach_down_adapters=True, adapter_rank=4, num_adapted_slots=4
        )
        assert isinstance(student.layers[0].moe_block, AdaptedLogicalMoEV80)
        with torch.no_grad():
            assert torch.equal(pre_logits, student(eval_ids, use_dyadic_box=True)["logits"])
        opt = ChordO6SelectiveOptimizerV80(arm["params"], rollback_safe=True)
        orig = [p.detach().clone() for p in arm["params"]]
        opt.snapshot_best()
        with torch.no_grad():
            for p in arm["params"]:
                p.add_(0.25)
        opt.restore_best()
        assert sum(int((p != o).sum().item()) for p, o in zip(arm["params"], orig, strict=True)) == 0
        h = run_selective_o6_healing_v80(
            student, teacher, calib_ids, eval_ids, steps=2, lr=2e-3, rollback_safe=True, max_kl_regression=0.0
        )
        assert h["ok"] is True and h["kl_after"] <= h["kl_before"]

    teacher = build_mini_qwen4_teacher_v80(cfg, seed=77)
    st2 = build_option_c_student_streaming_v80(teacher, calib_ids, quantize_w8=True)["student"]
    with pytest.raises(ValueError, match="non-negative"):
        run_selective_o6_healing_v80(st2, teacher, calib_ids, eval_ids, steps=-1)
    h_no = run_selective_o6_healing_v80(
        st2,
        teacher,
        calib_ids,
        eval_ids,
        steps=2,
        lr=2e-3,
        rollback_safe=False,
        attach_down_adapters=False,
        enforce_admission=False,
        max_kl_regression=0.05,
    )
    assert h_no["ok"] is True and h_no["o6_state_bytes"] == 8 * h_no["trainable_param_count"]
    with pytest.raises(TypeError, match="Logical256AliasedMoEV80"):
        collect_selective_main_arm_params_v80(teacher, attach_down_adapters=False)


def test_fakecuda_audit_selftest_smoke_plan_hf_and_cli(tmp_path: Path) -> None:
    assert len(_iter_tensors_v80({"a": [torch.zeros(1), 3], "b": (torch.ones(1),)})) == 2
    fc = run_qwen4_fakecuda_4dtype_audit_v80()
    assert fc["passed"] is True
    assert fc["host_tier_cpu_resident"] is True
    assert fc["total_violations"] == 0
    assert set(fc["ops_by_dtype"]) == {"bf16", "fp16", "fp32", "fp64"}
    assert all(v > 0 for v in fc["ops_by_dtype"].values())

    st_path = tmp_path / "selftest.json"
    st = run_qwen4_moe_transpile_self_test_v80(output_json=st_path)
    assert st["passed"] is True
    assert st["cached_decode_max_diff"] == 0.0
    assert st["causal_extension_max_diff"] == 0.0
    assert loads_strict_rfc8259(st_path.read_text(encoding="utf-8"))["passed"] is True
    assert run_qwen4_moe_transpile_self_test_v80(output_json=None)["passed"] is True

    sm_path = tmp_path / "smoke.json"
    sm = run_qwen4_moe_transpile_smoke_v80(seed=202660, heal_steps=2, output_json=sm_path, argv=["--smoke"])
    assert sm["ok"] is True and sm["synthetic_verification_only"] is True
    assert sm["qsa_dyadic_vs_flat_max_diff"] == 0.0
    assert sm["selective_o6_healing"]["kl_after"] <= sm["selective_o6_healing"]["kl_before"]
    validate_run_provenance_v80(sm["run_provenance"])
    assert loads_strict_rfc8259(sm_path.read_text(encoding="utf-8"))["ok"] is True
    assert run_qwen4_moe_transpile_smoke_v80(seed=202660, heal_steps=1, output_json=None)["ok"] is True

    # --plan-hf metadata validator (explicit metadata_plan_only=True, synthetic_verification_only=True).
    cfg_json = tmp_path / "config.json"
    idx_json = tmp_path / "model.safetensors.index.json"
    cfg_json.write_text(json.dumps({"text_config": {"split_ngram_parts": 2}}), encoding="utf-8")
    plan_wmap = {
        "model.layers.0.linear_attn.in_proj.weight": "model-00001-of-00001.safetensors",
        "model.layers.1.ple.ple_embedding.layer_multipliers": "model-00001-of-00001.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_heads_offsets": "model-00001-of-00001.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": "model-00001-of-00001.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0": "model-00001-of-00001.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1": "model-00001-of-00001.safetensors",
    }
    idx_json.write_text(json.dumps({"weight_map": plan_wmap}), encoding="utf-8")
    live_out = tmp_path / "plan.json"
    lp = plan_live_hf_qwen4_from_paths_v80(cfg_json, idx_json, output_json=live_out)
    assert lp["ok"] is True and lp["metadata_plan_only"] is True and lp["synthetic_verification_only"] is True
    validate_run_provenance_v80(lp["run_provenance"])
    assert plan_live_hf_qwen4_from_paths_v80(cfg_json, idx_json, output_json=None)["ok"] is True
    assert main_qwen4_moe_transpile_v80(["--plan-hf"]) == 1
    assert (
        main_qwen4_moe_transpile_v80(["--plan-hf", "--config-json", str(cfg_json), "--index-json", str(idx_json)]) == 0
    )
    # R2-P1-01: Missing PLE shard_0 or trailing shard_1 fails closed with RC=1!
    for drop_k in (
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1",
    ):
        bad_idx = tmp_path / f"bad_{drop_k.rsplit('.', 1)[-1]}.json"
        bad_idx.write_text(
            json.dumps({"weight_map": {k: v for k, v in plan_wmap.items() if k != drop_k}}), encoding="utf-8"
        )
        assert (
            main_qwen4_moe_transpile_v80(["--plan-hf", "--config-json", str(cfg_json), "--index-json", str(bad_idx)])
            == 1
        )

    prev_ozaki = os.environ.pop("CUBLAS_EMULATE_DOUBLE_PRECISION", None)
    try:
        with pytest.raises(RuntimeError, match="Ozaki FP64"):
            plan_live_hf_qwen4_from_paths_v80(cfg_json, idx_json, require_ozaki=True)
    finally:
        if prev_ozaki is not None:
            os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = prev_ozaki

    big_cfg = tmp_path / "oversized_config.json"
    big_cfg.write_text(json.dumps({"text_config": {"hidden_size": 16384, "split_ngram_parts": 2}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="admission gates"):
        plan_live_hf_qwen4_from_paths_v80(big_cfg, idx_json)

    # Fail-closed CPU --live-hf check & main entrypoint modes.
    with pytest.raises(RuntimeError, match="live CUDA GPU"):
        run_live_hf_qwen4_transpile_v80(device="cpu")
    assert main_qwen4_moe_transpile_v80(["--live-hf", "--device", "cpu"]) == 1
    assert (
        main_qwen4_moe_transpile_v80(["--smoke", "--heal-steps", "1", "--output-json", str(tmp_path / "m_sm.json")])
        == 0
    )
    assert main_qwen4_moe_transpile_v80(["--self-test", "--output-json", str(tmp_path / "m_st.json")]) == 0

    parser = build_qwen4_arg_parser_v80()
    for bad_flag in ("--self-t", "--smo", "--out"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([bad_flag])
        assert exc_info.value.code == 2

    env = dict(os.environ)
    p_live = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(CLI_SCRIPT), "--live-hf", "--device", "cpu"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_live.returncode == 1
    p_abbr = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(CLI_SCRIPT), "--self-t"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_abbr.returncode == 2
    sub_out = tmp_path / "sub_smoke.json"
    p_sm = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            "-Werror",
            str(CLI_SCRIPT),
            "--smoke",
            "--heal-steps",
            "1",
            "--output-json",
            str(sub_out),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_sm.returncode == 0, p_sm.stderr
    parsed: dict[str, Any] = loads_strict_rfc8259(sub_out.read_text(encoding="utf-8"))
    assert parsed["ok"] is True and parsed["ozaki_env"]["ozaki_configured"] is True
    assert isinstance(check_ozaki_fp64_env_v80()["ozaki_configured"], bool)


def test_r5_oom_w8_backward_readinto_and_rule6_reload_v80(tmp_path: Path) -> None:
    """R5 regression suite closing ALL 6 #2463 real-world OOM, W8 backward, readinto, PLE & Rule-6 reload bugs."""
    from chord_v80.qwen4_moe_transpile.config_and_ledger import (
        PLE_PRIME_OFFSETS_V80,
        build_option_c_slot_schedule_v80,
        check_qwen4_admission_v80,
        compute_qwen4_option_c_ledger_v80,
    )
    from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import dequantize_w8_per_row_v80
    from chord_v80.qwen4_moe_transpile.tiered_ple import PLEAddressingBuffersV80, TieredLosslessPLETableV80

    # --- 1. R4-P1-04: Chunked W8LinearV80 backward exact forward-dtype effective weights (BF16 seed 11 + FP64) ---
    torch.manual_seed(11)
    lin_bf = nn.Linear(64, 16_415, bias=False, dtype=torch.bfloat16)
    w8_bf = W8LinearV80.from_linear(lin_bf, row_chunk_size=16_384)
    xr = torch.randn((2, 128, 64), dtype=torch.bfloat16, requires_grad=True)
    xa = xr.detach().clone().requires_grad_(True)
    w_full = dequantize_w8_per_row_v80(w8_bf.weight_w8, w8_bf.weight_scales, dtype=torch.bfloat16)
    y_ref = torch.nn.functional.linear(xr, w_full)
    t_log = (y_ref.detach() + 0.1 * torch.randn_like(y_ref)).to(torch.float32)

    def _kl(s: torch.Tensor) -> torch.Tensor:
        tlp = torch.nn.functional.log_softmax(t_log, dim=-1)
        slp = torch.nn.functional.log_softmax(s.to(torch.float32), dim=-1)
        return (tlp.exp() * (tlp - slp)).sum(dim=-1).mean()

    _kl(y_ref).backward()
    _kl(w8_bf(xa)).backward()
    assert xr.grad is not None and xa.grad is not None
    neq = int((xa.grad != xr.grad).sum().item())
    sflip = int((((xa.grad > 0) != (xr.grad > 0)) & (xa.grad != 0) & (xr.grad != 0)).sum().item())
    rel_l2 = float(((xa.grad.float() - xr.grad.float()).norm() / xr.grad.float().norm()).item())
    assert neq <= 16 and sflip == 0 and rel_l2 < 1.0e-4

    lin64 = nn.Linear(16, 40, bias=False, dtype=torch.float64)
    w8_64 = W8LinearV80.from_linear(lin64, row_chunk_size=16)
    x64_r = torch.randn((2, 8, 16), dtype=torch.float64, requires_grad=True)
    x64_a = x64_r.detach().clone().requires_grad_(True)
    w64_f = dequantize_w8_per_row_v80(w8_64.weight_w8, w8_64.weight_scales, dtype=torch.float64)
    torch.nn.functional.linear(x64_r, w64_f).square().mean().backward()
    w8_64(x64_a).square().mean().backward()
    assert x64_r.grad is not None and x64_a.grad is not None
    assert float((x64_a.grad - x64_r.grad).abs().max().item()) < 1.0e-14

    # --- 2. R4-P0-03a: Zero-copy readinto (1x host RAM, zero doubling) + fail-closed guards ---
    st_dir = tmp_path / "readinto"
    big = torch.arange(512 * 1024, dtype=torch.bfloat16).reshape(4096, 128)
    write_safetensors_file_v80(
        st_dir / "model.safetensors", {"ple": big, "empty": torch.empty((0, 4), dtype=torch.int64)}
    )
    rdr = SafetensorsShardReaderV80(st_dir)
    tracemalloc.start()
    got = rdr.load_tensor("ple", device="cpu")
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert torch.equal(got, big) and py_peak < 100_000
    assert tuple(rdr.load_tensor("empty", device="cpu").shape) == (0, 4)
    with pytest.raises(ValueError, match="Destination mismatch"):
        rdr.load_tensor_into("ple", torch.empty((1, 128), dtype=torch.bfloat16))
    # Header byte-count mismatch & invalid unsharded PLE shape fail closed.
    bad_dir = tmp_path / "bad_unsharded_ple"
    write_safetensors_file_v80(
        bad_dir / "model.safetensors",
        {
            "m.layer_multipliers": torch.tensor([1, 2, 3], dtype=torch.int64),
            "m.ngram_heads_offsets": torch.tensor([0, 2], dtype=torch.int64),
            "m.ngram_heads_vocab_sizes": torch.tensor([2, 2], dtype=torch.int64),
            "m.ngram_embedding.weight": torch.zeros((4,), dtype=torch.bfloat16),
        },
    )
    with pytest.raises(ValueError, match="Invalid unsharded PLE metadata"):
        _st_io._load_ple_from_reader_v80(build_mini_qwen4_config_v80(), SafetensorsShardReaderV80(bad_dir))
    bad_len_dir = tmp_path / "bad_payload_len"
    write_safetensors_file_v80(bad_len_dir / "model.safetensors", {"w": torch.ones((4, 4), dtype=torch.float32)})
    raw_st = bytearray((bad_len_dir / "model.safetensors").read_bytes())
    raw_st_hdr = json.loads(raw_st[8 : 8 + int.from_bytes(raw_st[:8], "little")].decode("utf-8"))
    raw_st_hdr["w"]["data_offsets"] = [0, 32]
    hdr_b = json.dumps(raw_st_hdr, separators=(",", ":")).encode("utf-8")
    (bad_len_dir / "model.safetensors").write_bytes(len(hdr_b).to_bytes(8, "little") + hdr_b + bytes(64))
    with pytest.raises(ValueError, match="Payload byte mismatch"):
        SafetensorsShardReaderV80(bad_len_dir).load_tensor("w", device="cpu")
    # Truncated file body fails closed inside readinto loop.
    trunc_dir = tmp_path / "trunc_body"
    write_safetensors_file_v80(trunc_dir / "model.safetensors", {"w": torch.ones((4, 4), dtype=torch.float32)})
    (trunc_dir / "model.safetensors").write_bytes((trunc_dir / "model.safetensors").read_bytes()[:-16])
    with pytest.raises(ValueError, match="Truncated tensor payload"):
        SafetensorsShardReaderV80(trunc_dir).load_tensor("w", device="cpu")

    # --- 3. R4-P0-03b: Dtype-aware admission rejects production FP32 on L4 / 53GB host ---
    cfg_p = Qwen4OptionCConfigV80()
    assert check_qwen4_admission_v80("construct", cfg_p, dtype=torch.bfloat16)["admitted"] is True
    assert check_qwen4_admission_v80("construct", cfg_p, dtype=torch.float32)["admitted"] is False
    cfg_j = tmp_path / "prod_cfg.json"
    idx_j = tmp_path / "prod_idx.json"
    cfg_j.write_text(json.dumps({"text_config": {"split_ngram_parts": 2}}), encoding="utf-8")
    idx_j.write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.1.ple.ple_embedding.layer_multipliers": "model-00001-of-00001.safetensors",
                    "model.layers.1.ple.ple_embedding.ngram_heads_offsets": "model-00001-of-00001.safetensors",
                    "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": "model-00001-of-00001.safetensors",
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0": "model-00001-of-00001.safetensors",
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1": "model-00001-of-00001.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    assert (
        main_qwen4_moe_transpile_v80(
            ["--plan-hf", "--config-json", str(cfg_j), "--index-json", str(idx_j), "--dtype", "float32"]
        )
        == 1
    )

    # --- 4. R4-P1-06 + R4-P1-05 + R4-P0-01 compact cache views + R4-P0-02 L4-compatible precomputed O6 ---
    cfg_m = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg_m, seed=202660, device="cpu", dtype=torch.bfloat16)
    c_ids = _tok_batch(cfg_m.vocab_size, bsz=2, seq_len=16, seed=91)
    built = build_option_c_student_streaming_v80(teacher, c_ids, quantize_w8=True, enforce_admission=True)
    st_orig = built["student"]

    # R4-P1-06: strict state_dict reload syncs max_head_budget (0.0 logit diff!), and default init works.
    st_reload = Qwen4OptionCModelV80(
        cfg_m,
        slot_schedule=st_orig.main_slot_schedule,
        mtp_slots=st_orig.mtp_slots,
        is_teacher=False,
        ple_table=st_orig.ple_table,
        ple_buffers=st_orig.ple_buffers,
        quantize_embed_w8=True,
        dtype=torch.bfloat16,
    )
    st_reload.load_state_dict(st_orig.state_dict(), strict=True)
    with torch.no_grad():
        o_orig = st_orig(c_ids, use_dyadic_box=True)
        o_rel = st_reload(c_ids, use_dyadic_box=True)
    assert float((o_orig["logits"].float() - o_rel["logits"].float()).abs().max().item()) == 0.0
    qsa_direct = Qwen4QSASparseAttentionV80(cfg_m, head_budget_schedule=torch.tensor([1, 1, 7, 6], dtype=torch.int32))
    assert qsa_direct.max_head_budget >= 7
    bad_qsa_sd = dict(qsa_direct.state_dict())
    bad_qsa_sd["indexer.head_budget_schedule"] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    with pytest.raises(ValueError, match="positive budgets"):
        qsa_direct.load_state_dict(bad_qsa_sd, strict=True)

    # R4-P0-01: compact cache view storage checks (no giant backing storages retained!).
    assert (
        o_orig["cache"]["ple_prev_tokens"].untyped_storage().nbytes() == o_orig["cache"]["ple_prev_tokens"].numel() * 8
    )
    qsa_c = o_orig["cache"]["layers"][3]["qsa_cache"]
    assert qsa_c["k_idx_tail"].untyped_storage().nbytes() == 0

    # Real-HF Qwen4-35B MTP 4-rail [B,T,C,d] == flat [B,T,C*d] exact parity + legacy [B,T,d] + invalid shape guard!
    with torch.no_grad():
        o_tr = st_orig(c_ids, use_dyadic_box=True, return_traces=True)
        r4 = o_tr["rails"][:, :-1, :, :]
        r3_wide = r4.reshape(r4.shape[0], r4.shape[1], -1)
        m_4d = st_orig.draft_mtp(r4, c_ids[:, 1:], use_dyadic_box=True)["draft_logits"]
        m_3d = st_orig.draft_mtp(r3_wide, c_ids[:, 1:], use_dyadic_box=True)["draft_logits"]
        m_col = st_orig.draft_mtp(o_tr["hidden"][:, :-1, :], c_ids[:, 1:], use_dyadic_box=True)["draft_logits"]
    assert float((m_4d.float() - m_3d.float()).abs().max().item()) == 0.0
    assert torch.isfinite(m_col).all().item()
    with pytest.raises(ValueError, match="Unexpected MTP prev_hidden shape"):
        st_orig.draft_mtp(torch.zeros((2, 15, 7), dtype=torch.bfloat16), c_ids[:, 1:])

    # R4-P1-05: raw INT8 PLE prefetch rejected fail-closed!
    bad_i8 = torch.zeros((2, 16, cfg_m.num_ple_heads, cfg_m.ple_head_dim), dtype=torch.int8)
    with pytest.raises(ValueError):
        st_orig(c_ids, prefetched_ple_cold_rows=bad_i8)

    # R4-P0-02: AdaptedLogicalMoEV80 backward parity + precomputed teacher=None O6 + fail-closed missing teacher!
    with torch.no_grad():
        th_c = teacher(c_ids, use_dyadic_box=False, return_logits=False)["hidden"].detach()
    with pytest.raises(ValueError, match="Provide either teacher"):
        run_selective_o6_healing_v80(st_orig, None, c_ids, c_ids, steps=1, enforce_admission=False)
    h_pre = run_selective_o6_healing_v80(
        st_orig,
        None,
        c_ids,
        c_ids,
        steps=2,
        lr=2.0e-3,
        rollback_safe=True,
        teacher_train_hidden=th_c,
        teacher_eval_hidden=th_c,
    )
    assert h_pre["ok"] is True and h_pre["kl_after"] <= h_pre["kl_before"] and st_orig.gradient_checkpointing is False
    h_pre2 = run_selective_o6_healing_v80(
        st_reload,
        None,
        c_ids,
        c_ids,
        steps=1,
        lr=2.0e-3,
        rollback_safe=True,
        teacher_train_hidden=th_c,
        teacher_eval_hidden=th_c,
        teacher_lm_head=teacher.lm_head,
    )
    assert h_pre2["ok"] is True

    # R4-P0-01 + R4-P0-02: Production 35B->12B FakeCUDA simultaneous unique-storage O6 < 22 GB!
    class _LiveStor(TorchDispatchMode):
        def __init__(self) -> None:
            self.live: dict[int, int] = {}
            self.cur = 0
            self.peak = 0

        def track(self, t: torch.Tensor) -> None:
            if t.device.type != "cuda":
                return
            st = t.untyped_storage()
            sid = id(st)
            nb = int(st.nbytes())
            if sid in self.live or nb <= 0:
                return
            self.live[sid] = nb
            self.cur += nb
            self.peak = max(self.peak, self.cur)

            def _rm(_r: Any, _s: int = sid, _n: int = nb) -> None:
                if _s in self.live:
                    del self.live[_s]
                    self.cur -= _n

            weakref.finalize(st, _rm, None)

        def __torch_dispatch__(
            self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
        ) -> Any:
            res = func(*args, **(kwargs or {}))
            for t in _iter_tensors_v80(res):
                self.track(t)
            return res

    ledger = compute_qwen4_option_c_ledger_v80(cfg_p)
    ple_total = ledger["ple_total_rows"]
    with FakeTensorMode():
        p_buf = PLEAddressingBuffersV80(
            layer_multipliers=torch.tensor([1, 2, 3], dtype=torch.int64),
            ngram_heads_offsets=torch.tensor(PLE_PRIME_OFFSETS_V80, dtype=torch.int64),
            ngram_heads_vocab_sizes=torch.full((cfg_p.num_ple_heads,), cfg_p.ngram_vocab_size_base, dtype=torch.int64),
            shard_rows=ple_total // cfg_p.split_ngram_parts,
            total_rows=ple_total,
            eos_token_id=cfg_p.eos_token_id,
            from_checkpoint=False,
        )
        p_tbl = TieredLosslessPLETableV80(
            torch.zeros(ple_total, cfg_p.ple_head_dim, dtype=torch.bfloat16, device="cpu"),
            hot_row_ids=torch.arange(cfg_p.hot_ple_rows, dtype=torch.int64, device="cuda:0"),
            hot_device="cuda:0",
        )
        prod = Qwen4OptionCModelV80(
            cfg_p,
            ple_table=p_tbl,
            ple_buffers=p_buf,
            is_teacher=False,
            slot_schedule=build_option_c_slot_schedule_v80(cfg_p)["main_layer_slots"],
            quantize_embed_w8=True,
            device="cuda:0",
            dtype=torch.bfloat16,
        )
        tr = _LiveStor()
        for p in prod.parameters():
            tr.track(p)
        for b in prod.buffers():
            tr.track(b)
        with tr:
            arm = collect_selective_main_arm_params_v80(
                prod, attach_down_adapters=True, adapter_rank=8, num_adapted_slots=8
            )
            opt = ChordO6SelectiveOptimizerV80(arm["params"], lr=2.0e-3, rollback_safe=True)
            opt.snapshot_best()
            tr.peak = tr.cur
            ids64 = torch.zeros((1, 64), device="cuda:0", dtype=torch.int64)
            pref64 = torch.zeros(
                (1, 64, cfg_p.num_ple_heads, cfg_p.ple_head_dim), device="cuda:0", dtype=torch.bfloat16
            )
            _ = prod(ids64, use_dyadic_box=True, return_logits=False, prefetched_ple_cold_rows=pref64)
            assert tr.peak < 21_500_000_000
            assert tr.cur < 20_000_000_000


def test_real_text_eval_streaming_o6_healing_and_greedy_decode_v80(tmp_path: Path) -> None:
    """Verify --real-text-eval tokenizer split, pre-hot-PLE streaming O6 healing & dynamic-EOS greedy decode."""
    from chord_v80.qwen4_moe_transpile.cli import (
        _encode_fixed_batch_v80,
        _resolve_dynamic_eos_ids_v80,
        generate_greedy_samples_v80,
    )

    cfg_m = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg_m, seed=202660, device="cpu", dtype=torch.bfloat16)
    ckpt = tmp_path / "mini_real_text_ckpt"
    _export_teacher_to_sharded_safetensors(teacher, ckpt, fused_mtp_fc=False, include_mtp=True)

    class _MiniTok:
        eos_token_id = [cfg_m.vocab_size - 1, cfg_m.vocab_size - 2]

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [1 + (ord(ch) % (cfg_m.vocab_size - 4)) for ch in text]

        def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
            _ = skip_special_tokens
            return " ".join(f"t{i}" for i in ids)

    tok = _MiniTok()
    eos_set = _resolve_dynamic_eos_ids_v80(tok, cfg_m)
    assert (cfg_m.vocab_size - 1) in eos_set and (cfg_m.vocab_size - 2) in eos_set

    out_json = tmp_path / "real_text_o6.json"
    rep = run_safetensors_dir_transpile_v80(
        ckpt,
        model_id="synthetic://mini-qwen4-real-text",
        device="cpu",
        dtype="bfloat16",
        output_json=out_json,
        real_text_eval=True,
        calib_seq_len=16,
        gen_max_new_tokens=5,
        heal_steps=4,
        heal_lr=1.0e-3,
        heal_bsz=10,
        heal_micro_bsz=2,
        heal_eval_interval=2,
        tokenizer=tok,
    )
    assert rep["ok"] is True and rep["real_text_eval"] is True
    assert rep["calib_shape"] == [16, 16] and rep["heal_shape"] == [10, 16] and rep["eval_shape"] == [4, 16]
    assert rep["cascade_pass4"] is True and isinstance(rep["shared_absorbed_layers"], int)
    assert rep["ridge_lambda"] == 10.0
    o6_rep = rep["selective_o6_healing"]
    assert o6_rep is not None and o6_rep["steps_executed"] == 4
    assert o6_rep["kl_after"] <= o6_rep["kl_before"]
    eval_steps = [int(e["step"]) for e in o6_rep["loss_trace"] if "eval_kl" in e]
    assert eval_steps == [1, 2, 4]
    assert isinstance(rep["greedy_samples"], list) and len(rep["greedy_samples"]) == 2
    assert all(s["generated_tokens"] >= 1 and len(s["generated_text"]) > 0 for s in rep["greedy_samples"])
    parsed = loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    validate_run_provenance_v80(parsed["run_provenance"])

    # Verify zero prompt-leakage of test gen prompt ('fibonacci') in calib/heal/eval corpora (16 calib + 32 heal!).
    from chord_v80.qwen4_moe_transpile.self_test import (
        _REAL_TEXT_CALIB_PROMPTS_V80,
        _REAL_TEXT_EVAL_PROMPTS_V80,
        _REAL_TEXT_HEAL_PROMPTS_V80,
    )

    assert len(_REAL_TEXT_CALIB_PROMPTS_V80) == 16 and len(_REAL_TEXT_HEAL_PROMPTS_V80) == 32
    assert all(
        "fibonacci" not in p.lower()
        for p in (*_REAL_TEXT_CALIB_PROMPTS_V80, *_REAL_TEXT_HEAL_PROMPTS_V80, *_REAL_TEXT_EVAL_PROMPTS_V80)
    )
    # Verify streaming validation guards, non-cascade opt-out, fp32_master rollback, and EOS/zero-token greedy branches.
    c_ids = _encode_fixed_batch_v80(tok, ["hi"], seq_len=8, vocab_size=cfg_m.vocab_size)
    assert tuple(c_ids.shape) == (1, 8)
    with pytest.raises(ValueError, match="eval_ids must be 2D"):
        stream_transpile_hf_safetensors_v80(ckpt, c_ids, eval_ids=torch.zeros((1, 1), dtype=torch.int64))
    with pytest.raises(ValueError, match="heal_ids must be 2D"):
        stream_transpile_hf_safetensors_v80(ckpt, c_ids, heal_ids=torch.zeros((1, 1), dtype=torch.int64))
    with pytest.raises(ValueError, match="heal_steps"):
        stream_transpile_hf_safetensors_v80(ckpt, c_ids, heal_steps=-1)
    with pytest.raises(ValueError, match="micro_batch_size"):
        stream_transpile_hf_safetensors_v80(ckpt, c_ids, heal_steps=1, heal_micro_batch_size=0)
    with pytest.raises(ValueError, match="eval_interval"):
        stream_transpile_hf_safetensors_v80(ckpt, c_ids, heal_steps=1, heal_eval_interval=0)
    with pytest.raises(ValueError, match="heal_bsz"):
        run_safetensors_dir_transpile_v80(ckpt, real_text_eval=True, heal_bsz=0, tokenizer=tok)
    with pytest.raises(ValueError, match="calib_bsz"):
        run_safetensors_dir_transpile_v80(ckpt, real_text_eval=True, calib_bsz=0, tokenizer=tok)

    built = stream_transpile_hf_safetensors_v80(
        ckpt, c_ids, eval_ids=c_ids, heal_steps=0, cascade_pass4=False, absorb_shared_residual=False, device="cpu"
    )
    assert built["ok"] is True and built["cascade_pass4"] is False and built["shared_absorbed_layers"] == 0
    st_m = built["student"]
    first_tok = generate_greedy_samples_v80(st_m, tok, ["abc"], eos_ids=set(), max_new_tokens=1)[0][
        "generated_token_ids"
    ][0]
    eos_hit = generate_greedy_samples_v80(st_m, tok, ["abc"], eos_ids={first_tok}, max_new_tokens=5)[0]
    assert eos_hit["stopped_on_eos"] is True and eos_hit["generated_tokens"] == 1
    zero_g = generate_greedy_samples_v80(st_m, tok, ["abc"], eos_ids=set(), max_new_tokens=0)[0]
    assert zero_g["generated_tokens"] == 0
    with pytest.raises(ValueError, match="max_new_tokens"):
        generate_greedy_samples_v80(st_m, tok, ["abc"], eos_ids=set(), max_new_tokens=-1)

    # Verify fp32_master accumulates tiny BF16 updates without ULP underflow AND restores exact snapshot on rollback!
    p_ref = nn.Parameter(torch.full((4, 4), 0.5, dtype=torch.bfloat16))
    opt_m = ChordO6SelectiveOptimizerV80([p_ref], lr=1.0e-4, rollback_safe=True, snapshot_on_cpu=True, fp32_master=True)
    opt_m.snapshot_best()
    for _ in range(30):
        p_ref.grad = torch.ones_like(p_ref)
        opt_m.step(lr_scale=1.0)
    assert float(p_ref.mean().item()) < 0.499
    assert opt_m.restore_best() is True and float(p_ref.mean().item()) == 0.5

    # Verify CLI parser exposes --real-text-eval / --calib-bsz / --heal-bsz / --heal-micro-bsz / --heal-eval-interval.
    args = build_qwen4_arg_parser_v80().parse_args(
        [
            "--live-hf",
            "--real-text-eval",
            "--calib-bsz",
            "8",
            "--ridge-lambda",
            "10.0",
            "--heal-bsz",
            "32",
            "--heal-micro-bsz",
            "4",
            "--heal-eval-interval",
            "4",
            "--heal-steps",
            "64",
            "--heal-lr",
            "3e-5",
            "--calib-seq-len",
            "64",
            "--gen-max-new-tokens",
            "32",
            "--no-cascade-pass4",
            "--no-absorb-shared",
        ]
    )
    assert args.real_text_eval is True and args.calib_bsz == 8 and args.ridge_lambda == 10.0
    assert args.heal_bsz == 32 and args.heal_micro_bsz == 4 and args.heal_eval_interval == 4
    assert args.heal_steps == 64 and args.heal_lr == 3.0e-5 and args.calib_seq_len == 64
    assert args.no_cascade_pass4 is True and args.no_absorb_shared is True


def test_cli_zero_tf_branch_coverage_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero-TF mocked branch coverage for cli.py helpers, tokenizer resolution, CUDA stats, --live-hf & main."""
    from types import SimpleNamespace

    import chord_v80.qwen4_moe_transpile.cli as cli_mod

    # 1. _select_real_text_prompts_v80: local HF cache enrichment, filtering, breaks, exhaustion & ImportError fallback.
    sources = (
        ("src/a", "cfg_a", "train", "question"),
        ("src/b", "cfg_b", "train", "question"),
    )
    loaded_sources: list[str] = []

    def _fake_load_ds(name: str, _cfg: str, split: str = "", download_config: Any = None) -> list[dict[str, str]]:
        assert split == "train" and download_config == {"local_files_only": True}
        loaded_sources.append(name)
        return [
            {"question": "short"},
            {"question": "Write a python fibonacci generator function that exceeds forty eight characters in length."},
            {"question": "Explain how orbital angular momentum conservation governs elliptical planetary motion."},
            {"question": "Describe thermodynamic entropy in isolated systems.", "answer": "Entropy never decreases."},
            {"question": "Extra row beyond target_bsz that triggers the inner loop early break condition cleanly."},
        ]

    fake_ds_mod = SimpleNamespace(
        DownloadConfig=lambda local_files_only=False: {"local_files_only": local_files_only},
        load_dataset=_fake_load_ds,
    )
    real_import = cli_mod.importlib.import_module
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod.importlib, "import_module", lambda n: fake_ds_mod if n == "datasets" else real_import(n))
        picked = cli_mod._select_real_text_prompts_v80(("base",), 3, sources, label="calib_bsz")
        assert len(picked) == 3 and loaded_sources == ["src/a"]
        assert all("fibonacci" not in p.lower() for p in picked)
        assert "Entropy never decreases." in picked[2]
        # Exhaust both inner and outer loops when available rows < target_bsz.
        picked_exhaust = cli_mod._select_real_text_prompts_v80(("base",), 10, sources[:1], label="calib_bsz")
        assert len(picked_exhaust) == 4

    with monkeypatch.context() as mp:
        mp.setattr(cli_mod.importlib, "import_module", lambda _n: (_ for _ in ()).throw(ImportError("no datasets")))
        fallback = cli_mod._select_real_text_prompts_v80(("base_only",), 5, sources, label="calib_bsz")
        assert fallback == ["base_only"]

    # 2. _resolve_dynamic_eos_ids_v80: int, bool-rejected, list/tuple/set filtering & None.
    eos_a = cli_mod._resolve_dynamic_eos_ids_v80(
        SimpleNamespace(eos_token_id=7),
        SimpleNamespace(eos_token_id=[8, True, "bad", 9]),
    )
    assert eos_a == {7, 8, 9}
    eos_b = cli_mod._resolve_dynamic_eos_ids_v80(
        SimpleNamespace(eos_token_id=True),
        SimpleNamespace(eos_token_id=None),
    )
    assert eos_b == set()

    # 3. _encode_text_ids_v80 (callable fallback without .encode) & _encode_fixed_batch_v80 empty error.
    class _CallableTok:
        def __call__(self, text: str) -> dict[str, list[int]]:
            return {"input_ids": [3, 4] if text else []}

    assert cli_mod._encode_text_ids_v80(_CallableTok(), "hi") == [3, 4]
    tiled = cli_mod._encode_fixed_batch_v80(_CallableTok(), ["hi"], seq_len=5, vocab_size=16)
    assert tiled.tolist() == [[3, 4, 3, 4, 3]]
    with pytest.raises(ValueError, match="empty token sequence"):
        cli_mod._encode_fixed_batch_v80(_CallableTok(), [""], seq_len=4, vocab_size=16)

    # 4. generate_greedy_samples_v80: empty prompt error, no-.decode fallback & CUDA sync path.
    class _StubCudaStudent:
        embed_device = SimpleNamespace(type="cuda")

        def __call__(self, ids: torch.Tensor, **_kw: Any) -> dict[str, Any]:
            assert ids.ndim == 2
            return {"logits": torch.tensor([[[0.1, 0.9, 0.2]]]), "cache": {"step": 1}}

    with pytest.raises(ValueError, match="empty prompt token list"):
        cli_mod.generate_greedy_samples_v80(_StubCudaStudent(), _CallableTok(), [""], eos_ids=set(), max_new_tokens=1)

    sync_calls: list[Any] = []
    orig_tensor = torch.tensor
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod.torch.cuda, "synchronize", sync_calls.append)
        mp.setattr(cli_mod.torch, "tensor", lambda data, device=None, dtype=None: orig_tensor(data, dtype=dtype))
        samples = cli_mod.generate_greedy_samples_v80(
            _StubCudaStudent(), _CallableTok(), ["hello"], eos_ids=set(), max_new_tokens=2
        )
    assert len(sync_calls) == 3
    assert samples[0]["generated_token_ids"] == [1, 1] and samples[0]["generated_text"] == ""

    # 5. _load_real_tokenizer_v80: model_id fallback, ckpt tokenizer.json & tokenizer-compat priority.
    fake_tf = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda src, trust_remote_code=False: (src, trust_remote_code))
    )
    tok_dir = tmp_path / "tok_ckpt"
    tok_dir.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod.importlib, "import_module", lambda n: fake_tf if n == "transformers" else real_import(n))
        assert cli_mod._load_real_tokenizer_v80(tok_dir, "org/model") == ("org/model", False)
        (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        assert cli_mod._load_real_tokenizer_v80(tok_dir, "org/model") == (str(tok_dir), False)
        compat = tok_dir / "tokenizer-compat"
        compat.mkdir()
        (compat / "tokenizer.json").write_text("{}", encoding="utf-8")
        assert cli_mod._load_real_tokenizer_v80(tok_dir, "org/model") == (str(compat), False)

    # 6. plan_live_hf_qwen4_from_paths_v80: require_ozaki guard, admission failure & output_json=None.
    mini_cfg = build_mini_qwen4_config_v80()
    with monkeypatch.context() as mp:
        mp.delenv("CUBLAS_EMULATE_SINGLE_PRECISION", raising=False)
        mp.delenv("CUBLAS_EMULATION_STRATEGY", raising=False)
        mp.setattr(cli_mod.Qwen4OptionCConfigV80, "from_hf_config_json", classmethod(lambda _cls, _p: mini_cfg))
        with pytest.raises(RuntimeError, match="Ozaki"):
            plan_live_hf_qwen4_from_paths_v80(tmp_path / "c.json", tmp_path / "i.json", require_ozaki=True)
        mp.setattr(cli_mod, "plan_hf_33shard_streaming_order_v80", lambda *_a, **_k: {"all_admitted": False})
        with pytest.raises(RuntimeError, match="failed Lean #60"):
            plan_live_hf_qwen4_from_paths_v80(tmp_path / "c.json", tmp_path / "i.json")
        mp.setattr(cli_mod, "plan_hf_33shard_streaming_order_v80", lambda *_a, **_k: {"all_admitted": True})
        plan_rep = plan_live_hf_qwen4_from_paths_v80(tmp_path / "c.json", tmp_path / "i.json", output_json=None)
        assert plan_rep["ok"] is True and plan_rep["metadata_plan_only"] is True

    # 7. run_safetensors_dir_transpile_v80: Ozaki guard, CUDA peak stats, tokenizer=None auto-load & output_json=None.
    stub_stream_res = {
        "ok": True,
        "student": _StubCudaStudent(),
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
    }
    reset_calls: list[Any] = []
    with monkeypatch.context() as mp:
        mp.delenv("CUBLAS_EMULATE_SINGLE_PRECISION", raising=False)
        mp.delenv("CUBLAS_EMULATION_STRATEGY", raising=False)
        with pytest.raises(RuntimeError, match="Ozaki"):
            run_safetensors_dir_transpile_v80(tmp_path, require_ozaki=True)
        mp.setattr(cli_mod.Qwen4OptionCConfigV80, "from_hf_config_json", classmethod(lambda _cls, _p: mini_cfg))
        mp.setattr(cli_mod.torch.cuda, "reset_peak_memory_stats", reset_calls.append)
        mp.setattr(cli_mod.torch.cuda, "max_memory_allocated", lambda _dev: 4096)
        mp.setattr(cli_mod, "_load_real_tokenizer_v80", lambda _ckpt, _mid: _CallableTok())
        mp.setattr(cli_mod, "stream_transpile_hf_safetensors_v80", lambda *_a, **_k: stub_stream_res)
        mp.setattr(cli_mod, "generate_greedy_samples_v80", lambda *_a, **_k: [])
        rep_cuda = run_safetensors_dir_transpile_v80(
            tmp_path,
            device="cuda",
            real_text_eval=True,
            calib_bsz=2,
            heal_bsz=2,
            calib_seq_len=4,
            tokenizer=None,
            output_json=None,
        )
        assert (
            len(reset_calls) == 1 and rep_cuda["peak_vram_bytes"] == 4096 and rep_cuda["selective_o6_healing"] is None
        )
        rep_cpu = run_safetensors_dir_transpile_v80(tmp_path, device="cpu", real_text_eval=False, output_json=None)
        assert rep_cpu["peak_vram_bytes"] == 0 and rep_cpu["greedy_samples"] is None

    # 8. run_live_hf_qwen4_transpile_v80: live CUDA pass-through with explicit checkpoint_dir & snapshot_download.
    live_calls: list[tuple[Path, dict[str, Any]]] = []
    fake_hub = SimpleNamespace(snapshot_download=lambda repo_id: str(tmp_path / f"snap_{repo_id.replace('/', '_')}"))
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod.torch.cuda, "is_available", lambda: True)
        mp.setattr(
            cli_mod,
            "run_safetensors_dir_transpile_v80",
            lambda ckpt, **kw: live_calls.append((Path(ckpt), kw)) or {"ok": True},
        )
        mp.setattr(cli_mod.importlib, "import_module", lambda n: fake_hub if n == "huggingface_hub" else real_import(n))
        assert run_live_hf_qwen4_transpile_v80(checkpoint_dir=tmp_path, device="cuda")["ok"] is True
        assert run_live_hf_qwen4_transpile_v80(model_id="org/q4", checkpoint_dir=None, device="cuda")["ok"] is True
    assert live_calls[0][0] == tmp_path and live_calls[0][1]["require_ozaki"] is True
    assert live_calls[1][0] == tmp_path / "snap_org_q4" and live_calls[1][1]["synthetic_verification_only"] is False

    # 9. main_qwen4_moe_transpile_v80: --self-test, --smoke, --plan-hf & --live-hf (pass/fail + error return codes).
    captured_live: list[dict[str, Any]] = []
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod, "run_qwen4_moe_transpile_self_test_v80", lambda **_k: {"passed": True})
        assert main_qwen4_moe_transpile_v80(["--self-test"]) == 0
        mp.setattr(cli_mod, "run_qwen4_moe_transpile_self_test_v80", lambda **_k: {"passed": False})
        assert main_qwen4_moe_transpile_v80(["--self-test"]) == 1

        mp.setattr(cli_mod, "run_qwen4_moe_transpile_smoke_v80", lambda **_k: {"ok": True})
        assert main_qwen4_moe_transpile_v80(["--smoke", "--heal-steps", "1"]) == 0
        mp.setattr(cli_mod, "run_qwen4_moe_transpile_smoke_v80", lambda **_k: {"ok": False})
        assert main_qwen4_moe_transpile_v80(["--smoke"]) == 1

        assert main_qwen4_moe_transpile_v80(["--plan-hf"]) == 1
        mp.setattr(cli_mod, "plan_live_hf_qwen4_from_paths_v80", lambda *_a, **_k: {"ok": True})
        assert main_qwen4_moe_transpile_v80(["--plan-hf", "--config-json", "c.json", "--index-json", "i.json"]) == 0
        mp.setattr(cli_mod, "plan_live_hf_qwen4_from_paths_v80", lambda *_a, **_k: {"ok": False})
        assert main_qwen4_moe_transpile_v80(["--plan-hf", "--config-json", "c.json", "--index-json", "i.json"]) == 1

        mp.setattr(
            cli_mod,
            "run_live_hf_qwen4_transpile_v80",
            lambda **kw: captured_live.append(kw) or {"ok": True},
        )
        rc_ok = main_qwen4_moe_transpile_v80(
            ["--live-hf", "--real-text-eval", "--heal-steps", "2", "--no-cascade-pass4", "--no-absorb-shared"]
        )
        assert rc_ok == 0 and captured_live[-1]["heal_steps"] == 2
        assert captured_live[-1]["cascade_pass4"] is False and captured_live[-1]["absorb_shared_residual"] is False
        mp.setattr(cli_mod, "run_live_hf_qwen4_transpile_v80", lambda **_k: {"ok": False})
        assert main_qwen4_moe_transpile_v80(["--live-hf"]) == 1
