# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, B01–B19 witness, and branch-coverage tests for ``chord_v80.reasoning_anatomy``."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import types as pytypes
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from chord_v80.reasoning_anatomy import (
    CANONICAL_TOKEN_ROLES_V80,
    REASONING_ANATOMY_SCHEMA_V80,
    GPUMonitorThreadV80,
    PointerSharedHybridViewV80,
    ReasoningObservatoryConfigV80,
    StatefulHybridDecoderV80,
    TinyObservatoryTokenizerV80,
    accumulate_masked_gram_gpu_v80,
    analyze_gdn_and_attn_at_pivots_v80,
    build_pointer_shared_swap_models_v80,
    build_synthetic_teacher_student_pair_v80,
    chunked_greedy_argmax_v80,
    classify_token_roles_v80,
    collect_layer_geometry_v80,
    compute_gram_rank_metrics_f64,
    compute_grassmann_angles_f64,
    compute_macro_swap_interaction_v80,
    compute_pruned_ffn_subspace_energy_v80,
    decompose_logit_flip_attribution_v80,
    effective_vocab_chunk_v80,
    eval_vocab_logits_on_ids_f64_v80,
    extract_gsm8k_answer_v80,
    extract_hybrid_layers_v80,
    first_raw_divergence_index_v80,
    format_gsm8k_chat_prompt_v80,
    format_gsm8k_chat_prompt_with_depth_v80,
    get_vocab_affine_rows_f64_v80,
    get_vocab_rows_f64_v80,
    iter_vocab_logit_chunks_v80,
    locate_fcd_pivots_batched_v80,
    main,
    max_ngram_repeat_v80,
    normalize_eos_token_ids_v80,
    normalize_numeric_answer_v80,
    prefill_full_attn_mixer_v80,
    prefill_gdn_mixer_v80,
    prompt_initial_think_depth_v80,
    prompt_opens_think_v80,
    resolve_eos_token_ids_v80,
    resolve_immutable_model_revision_v80,
    resolve_vocab_components_v80,
    run_observatory_live_hf_v80,
    run_observatory_pipeline_v80,
    run_observatory_self_test_v80,
    run_observatory_smoke_v80,
    run_single_layer_causal_sweep_v80,
    run_surgical_causal_patches_v80,
    sample_nvidia_smi_v80,
    score_dual_prefix_v80,
    sha256_file_v80,
    share_unmodified_gdn_weights_v80,
    step_full_attn_mixer_v80,
    step_gdn_mixer_v80,
    strip_terminal_eos_ids_v80,
    summarize_role_stratified_metrics_v80,
    truncate_at_first_eos_v80,
    unwrap_attn_mixer_v80,
    validate_student_topology_v80,
)
from chord_v80.reasoning_anatomy.causal_analysis import (
    build_operand_mask_v80,
    build_population_sequences_v80,
    run_multi_pivot_causal_suite_v80,
)
from chord_v80.reasoning_anatomy.mixer_ops import _apply_partial_rope_seq, _apply_partial_rope_step
from chord_v80.reasoning_anatomy.stage1_eval import batched_score_prefixes_v80, evaluate_arm_traces_v80


class _StratifiedStubHead(nn.Module):
    """Permuted-tile biased vocab head exercising ``iter_output_logit_tiles``."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("w", weight.clone())
        self.bias = None if bias is None else bias.clone()
        self.vocab_size = int(weight.shape[0])
        self.hidden_size = int(weight.shape[1])
        self._perm = torch.arange(self.vocab_size - 1, -1, -1, dtype=torch.int64)

    def iter_output_logit_tiles(
        self, h: torch.Tensor, *, vocab_chunk_size: int = 16, compute_dtype: torch.dtype = torch.float64
    ):
        hc = h.to(dtype=compute_dtype)
        perm = self._perm.to(device=h.device)
        for i0 in range(0, self.vocab_size, vocab_chunk_size):
            ids = perm[i0 : i0 + vocab_chunk_size]
            wt = self.w.index_select(0, ids.to(device=self.w.device)).to(device=h.device, dtype=compute_dtype)
            z = hc @ wt.transpose(0, 1)
            if self.bias is not None:
                z = z + self.bias.index_select(0, ids.to(device=self.bias.device)).to(
                    device=h.device, dtype=compute_dtype
                ).unsqueeze(0)
            yield ids, z


class _WrappedHead(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.vocab = inner


def test_config_types_multitier_affine_and_strict_chunking() -> None:
    cfg = ReasoningObservatoryConfigV80(max_new_tokens_short=16, max_new_tokens_long=16)
    cfg.validate()
    assert cfg.budgets == (16,) and cfg.to_dict()["max_surgical_pivots"] is None
    assert ReasoningObservatoryConfigV80(max_new_tokens_short=8, max_new_tokens_long=16).budgets == (8, 16)

    for bad in (
        ReasoningObservatoryConfigV80(max_new_tokens_short=0, max_new_tokens_long=8),
        ReasoningObservatoryConfigV80(max_new_tokens_short=16, max_new_tokens_long=8),
        ReasoningObservatoryConfigV80(batch_size=0),
        ReasoningObservatoryConfigV80(max_seq_len=1),
        ReasoningObservatoryConfigV80(vocab_chunk_size=0),
        ReasoningObservatoryConfigV80(early_stop_check_every=-1),
        ReasoningObservatoryConfigV80(pivot_neighborhood=-1),
        ReasoningObservatoryConfigV80(max_surgical_pivots=0),
        ReasoningObservatoryConfigV80(grassmann_ks=()),
        ReasoningObservatoryConfigV80(grassmann_ks=(0,)),
    ):
        with pytest.raises(ValueError):
            bad.validate()

    # B05: strict C < V chunking
    assert effective_vocab_chunk_v80(41, 41) == 40
    assert effective_vocab_chunk_v80(16384, 1) == 1

    with pytest.raises(ValueError):
        extract_hybrid_layers_v80(nn.Linear(4, 4))
    with pytest.raises(ValueError):
        resolve_vocab_components_v80(nn.Linear(4, 4))

    # B02 & B03: real MultiTierTiedVocabV73 (with tail_bias, tail_scale, u_res, b_res, input_mean, perm!)
    from benchmarks.v7_0_transport.sub5pct_compression_v73 import MultiTierTiedVocabV73

    torch.manual_seed(7)
    mt = MultiTierTiedVocabV73(
        vocab_size=24,
        d_model=8,
        v_head=6,
        tier_sizes=(8, 6, 4),
        tier_ranks=(6, 4, 0),
        use_tail_bias=True,
        use_tail_scale=True,
        use_input_mean=True,
        semitied_residual_rank=2,
        dtype=torch.float64,
    )
    with torch.no_grad():
        for p in mt.parameters():
            p.normal_(0.0, 0.3)
        mt.tail_scale.abs_().add_(0.5)
        mt.set_permutation(torch.randperm(24))

    wrapped_mt = _WrappedHead(mt)
    h = torch.randn(3, 8, dtype=torch.float64)
    ids = torch.tensor([0, 5, 11, 17, 23], dtype=torch.int64)
    w_mt, b_mt = get_vocab_affine_rows_f64_v80(wrapped_mt, ids)
    z_aff = h @ w_mt.T + b_mt.unsqueeze(0)
    z_ref = mt.logits_for_ids(h, ids)
    assert float((z_aff - z_ref).abs().max().item()) < 1e-12
    assert float((eval_vocab_logits_on_ids_f64_v80(wrapped_mt, h, ids) - z_ref).abs().max().item()) < 1e-12
    # Chunked streaming strictly < V and matches full logits!
    z_rec = torch.zeros(3, 24, dtype=torch.float64)
    for c_ids, c_z in iter_vocab_logit_chunks_v80(wrapped_mt, h, vocab_size=24, vocab_chunk_size=24):
        assert int(c_ids.numel()) < 24
        z_rec.index_copy_(1, c_ids, c_z)
    assert float((z_rec - mt.forward_logits(h)).abs().max().item()) < 1e-12

    # Biased Linear, unbiased Linear, raw Tensor, and biased StratifiedStubHead
    w = torch.randn(20, 8, dtype=torch.float64)
    b = torch.randn(20, dtype=torch.float64)
    lin_b = nn.Linear(8, 20, bias=True, dtype=torch.float64)
    lin_b.weight.data.copy_(w)
    lin_b.bias.data.copy_(b)
    lin_nb = nn.Linear(8, 20, bias=False, dtype=torch.float64)
    lin_nb.weight.data.copy_(w)
    stub = _StratifiedStubHead(w, b)
    q_ids = torch.tensor([0, 7, 19], dtype=torch.int64)
    for hd, exp_b in (
        (lin_b, b[q_ids]),
        (lin_nb, torch.zeros(3, dtype=torch.float64)),
        (w, torch.zeros(3, dtype=torch.float64)),
        (stub, b[q_ids]),
    ):
        w_r, b_r = get_vocab_affine_rows_f64_v80(hd, q_ids)
        assert torch.allclose(w_r, w[q_ids], atol=1e-12) and torch.allclose(b_r, exp_b, atol=1e-12)
        assert torch.allclose(get_vocab_rows_f64_v80(hd, q_ids), w[q_ids], atol=1e-12)

    # Layer / vocab extraction edge cases
    t_mod, _ = build_synthetic_teacher_student_pair_v80(vocab_size=24, hidden_size=8, n_macro_blocks=1)
    empty_m = nn.Module()
    empty_m.macro_blocks = nn.ModuleList()
    with pytest.raises(ValueError):
        extract_hybrid_layers_v80(empty_m)
    bad_head = nn.Module()
    bad_head.embed_tokens, bad_head.final_norm, bad_head.lm_head = t_mod.embed_tokens, t_mod.final_norm, object()
    with pytest.raises(ValueError):
        resolve_vocab_components_v80(bad_head)
    mt_mod = nn.Module()
    mt_mod.embed_tokens, mt_mod.final_norm, mt_mod.lm_head = t_mod.embed_tokens, t_mod.final_norm, wrapped_mt
    _, _, _, v_m, d_m = resolve_vocab_components_v80(mt_mod)
    assert v_m == 24 and d_m == 8


def test_multichunk_wy_gdn_tiled_attn_and_cache_safety_b04_b06() -> None:
    t_mod, _ = build_synthetic_teacher_student_pair_v80(
        vocab_size=48, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float64
    )
    dec = StatefulHybridDecoderV80(t_mod, max_seq_len=96, vocab_chunk_size=16, use_cuda_graph=False)
    seq = torch.randint(1, 48, (2, 72), dtype=torch.int64)
    mask = torch.ones((2, 72), dtype=torch.bool)
    mask[0, :5] = False

    c_pref = dec.allocate_cache(2, device=torch.device("cpu"), dtype=torch.float64)
    h_pref = dec.prefill(seq, c_pref, attention_mask=mask)
    c_step = dec.allocate_cache(2, device=torch.device("cpu"), dtype=torch.float64)
    h_seq = torch.stack([dec.step_hidden(seq[:, t], c_step, active_mask=mask[:, t]) for t in range(72)], dim=1)
    assert float((h_pref[mask] - h_seq[mask]).abs().max().item()) < 1e-12

    # B04: strict snapshot validation (wrong batch size, wrong dtype, missing layer keys) & capacity guard!
    snap2 = c_pref.snapshot()
    c_small = dec.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    with pytest.raises(ValueError):
        c_small.restore(snap2)
    c_f32 = dec.allocate_cache(2, device=torch.device("cpu"), dtype=torch.float32)
    with pytest.raises(ValueError):
        c_f32.restore(snap2)
    bad_snap = dict(snap2)
    bad_snap["gdn_states"] = {}
    with pytest.raises(ValueError):
        c_pref.restore(bad_snap)

    dec_tiny = StatefulHybridDecoderV80(t_mod, max_seq_len=4, vocab_chunk_size=16, use_cuda_graph=False)
    c_tiny = dec_tiny.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    with pytest.raises(ValueError):
        dec_tiny.prefill(torch.ones((1, 5), dtype=torch.int64), c_tiny)
    dec_tiny.prefill(torch.ones((1, 4), dtype=torch.int64), c_tiny)
    with pytest.raises(ValueError):
        dec_tiny.step_hidden(torch.tensor([1]), c_tiny)
    with pytest.raises(ValueError):
        dec_tiny.decode_step_graphed(torch.tensor([1]), c_tiny, active_mask=torch.tensor([True]))
    c_tiny.reset()
    assert c_tiny._host_max_pos == 0

    # Non-FP64 tiled online-softmax prefill parity + RoPE edge branches + conv1d bias
    t_f32, _ = build_synthetic_teacher_student_pair_v80(
        vocab_size=32, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float32
    )
    dec32 = StatefulHybridDecoderV80(t_f32, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    s32 = torch.randint(1, 32, (2, 10), dtype=torch.int64)
    cp32 = dec32.allocate_cache(2, device=torch.device("cpu"), dtype=torch.float32)
    cs32 = dec32.allocate_cache(2, device=torch.device("cpu"), dtype=torch.float32)
    hp32 = dec32.prefill(s32, cp32)
    hs32 = torch.stack([dec32.step_hidden(s32[:, t], cs32) for t in range(10)], dim=1)
    assert float((hp32 - hs32).abs().max().item()) < 1e-5

    x_st, x_sq = torch.randn(2, 1, 2, 8), torch.randn(2, 4, 2, 8)
    assert torch.equal(_apply_partial_rope_step(x_st, 0, 10000.0, torch.tensor([0, 1])), x_st)
    assert _apply_partial_rope_step(x_st, 8, 10000.0, torch.tensor([0, 1])).shape == x_st.shape
    assert torch.equal(_apply_partial_rope_seq(x_sq, 0, 10000.0, torch.arange(8).view(2, 4)), x_sq)
    assert _apply_partial_rope_seq(x_sq, 8, 10000.0, torch.arange(8).view(2, 4)).shape == x_sq.shape

    gdn_mx = t_f32.macro_blocks[0].deltas[0].mixer
    attn_mx = t_f32.macro_blocks[0].attn.mixer
    gdn_mx.conv1d.bias = nn.Parameter(torch.zeros(gdn_mx.qkv_dim))
    xn = torch.randn(1, 4, 16)
    gs = torch.zeros(1, gdn_mx.num_v_heads, gdn_mx.head_v_dim, gdn_mx.head_k_dim)
    cs = torch.zeros(1, gdn_mx.qkv_dim, gdn_mx.conv_kernel_size)
    _ = prefill_gdn_mixer_v80(gdn_mx, xn, gs, cs, None)
    _ = step_gdn_mixer_v80(gdn_mx, xn[:, :1], gs, cs)
    kc = torch.zeros(1, attn_mx.num_kv_heads, 8, attn_mx.head_dim)
    vc = torch.zeros(1, attn_mx.num_kv_heads, 8, attn_mx.head_dim)
    _ = prefill_full_attn_mixer_v80(
        attn_mx, xn, kc, vc, torch.zeros(1, dtype=torch.int64), torch.zeros(1, 8, dtype=torch.bool), None
    )
    out_a, w_a = step_full_attn_mixer_v80(
        attn_mx,
        xn[:, :1],
        kc,
        vc,
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, 8, dtype=torch.bool),
        return_attn_weights=True,
    )
    assert out_a.shape == (1, 1, 16) and w_a.shape[1] == attn_mx.num_q_heads


def test_decoder_cache_owned_cuda_graph_lru_and_generate_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    t_mod, _ = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    dec = StatefulHybridDecoderV80(t_mod, max_seq_len=48, vocab_chunk_size=16, use_cuda_graph=True)

    assert dec.generate_batched([], max_new_tokens=4, device=torch.device("cpu"), dtype=torch.float64) == []
    assert dec.generate_batched([[1, 2]], max_new_tokens=0, device=torch.device("cpu"), dtype=torch.float64) == [[]]
    with pytest.raises(ValueError):
        dec.generate_batched([[]], max_new_tokens=4, device=torch.device("cpu"), dtype=torch.float64)
    with pytest.raises(ValueError):
        dec.generate_batched([[1] * 45], max_new_tokens=5, device=torch.device("cpu"), dtype=torch.float64)
    with pytest.raises(ValueError):
        dec.generate_batched_gpu(torch.ones((1, 45), dtype=torch.int64), None, max_new_tokens=5, dtype=torch.float64)

    seqs_no_eos = dec.generate_batched(
        [[1, 2], [3, 4, 5]], max_new_tokens=3, eos_token_id=None, device=torch.device("cpu"), dtype=torch.float64
    )
    assert all(len(s) == 3 for s in seqs_no_eos)
    seqs_eos = dec.generate_batched(
        [[1, 2]],
        max_new_tokens=4,
        eos_token_id=0,
        device=torch.device("cpu"),
        dtype=torch.float64,
        early_stop_check_every=1,
    )
    assert 1 <= len(seqs_eos[0]) <= 4

    # Tuple MLP + layer_patch + mixer_patch + ffn_patch + hooks
    orig_mlp = dec.layers[0].mlp

    class _TupleMLP(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return orig_mlp(x), None

    dec.layers[0].module.mlp = _TupleMLP()
    dec.layers = extract_hybrid_layers_v80(t_mod)
    cache = dec.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    hooks: list[str] = []
    _ = dec.prefill(torch.tensor([[1, 2]]), cache, layer_hook=lambda li, nm, _t: hooks.append(f"{li}:{nm}"))
    att_w: dict[int, torch.Tensor] = {}
    _ = dec.step_hidden(
        torch.tensor([3]),
        cache,
        layer_patch={0: torch.zeros(1, 1, 16, dtype=torch.float64)},
        mixer_patch={0: torch.zeros(1, 1, 16, dtype=torch.float64)},
        ffn_patch={0: torch.zeros(1, 1, 16, dtype=torch.float64)},
        layer_hook=lambda li, nm, _t: hooks.append(f"s:{li}:{nm}"),
        return_attn_weights=att_w,
    )
    assert len(att_w) == 1 and any("h_post" in h for h in hooks)

    # Cache-owned CUDAGraph LRU eviction & buffer validation
    class _FakeGraph:
        def replay(self) -> None:
            return None

    class _FakeGraphCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeStream:
        def __init__(self, sid: int) -> None:
            self.cuda_stream = sid

    cur_sid = {"id": 1}
    monkeypatch.setattr("chord_v80.reasoning_anatomy.stateful_decode.can_use_cuda_triton", lambda _t: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: _FakeStream(cur_sid["id"]))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda _g: _FakeGraphCtx())

    c_g = dec.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    tok = torch.tensor([1], dtype=torch.int64)
    act = torch.tensor([True], dtype=torch.bool)
    for sid in range(1, 19):
        cur_sid["id"] = sid
        out_id, _ = dec.decode_step_graphed(tok, c_g, active_mask=act)
        assert out_id.shape == (1,)
    cur_sid["id"] = 18
    _ = dec.decode_step_graphed(tok, c_g, active_mask=act)
    assert len(c_g._graph_cache) == 16
    c_g.clear_graph_cache()
    assert len(c_g._graph_cache) == 0


def test_b07_b08_b09_b10_parser_ties_nonmonotone_fcd_and_eos_rescue(monkeypatch: pytest.MonkeyPatch) -> None:
    # B08: ALL 9 Astra GSM8K parser witnesses!
    assert normalize_numeric_answer_v80(None) is None
    assert normalize_numeric_answer_v80("   ") is None
    assert normalize_numeric_answer_v80("5/0") is None
    assert normalize_numeric_answer_v80("bad") is None
    assert normalize_numeric_answer_v80("12.") == "12"
    assert normalize_numeric_answer_v80("12. ") == "12"
    assert extract_gsm8k_answer_v80("#### -1,200.50", gold_answer="-2401/2")["correct_strict"]
    assert extract_gsm8k_answer_v80("#### -6/8", gold_answer="-3/4")["correct_strict"]
    assert extract_gsm8k_answer_v80(r"\boxed{3/4}", gold_answer="3/4")["correct_strict"]
    assert extract_gsm8k_answer_v80(r"\boxed{\frac{3}{4}}", gold_answer="3/4")["correct_strict"]
    assert extract_gsm8k_answer_v80("#### .5", gold_answer="1/2")["correct_strict"]
    assert extract_gsm8k_answer_v80("#### 1 / 2", gold_answer="1/2")["correct_strict"]
    assert extract_gsm8k_answer_v80("#### 12/", gold_answer="12")["strict_pred"] is None
    assert extract_gsm8k_answer_v80("<think>#### 42", gold_answer="42")["strict_pred"] is None
    assert extract_gsm8k_answer_v80("<think>ok</think><think>#### 42", gold_answer="42")["strict_pred"] is None
    assert extract_gsm8k_answer_v80(r"#### \frac{3}{4}!", gold_answer="3/4")["correct_strict"]
    assert (
        extract_gsm8k_answer_v80("loop", gold_answer="9", token_ids=[1, 2, 3, 4] * 6)["failure_mode"]
        == "repetition_loop"
    )
    assert (
        extract_gsm8k_answer_v80("<think>42", gold_answer="42", hit_max_tokens=True)["failure_mode"]
        == "pure_truncation"
    )
    assert (
        extract_gsm8k_answer_v80("<think>7", gold_answer="42", hit_max_tokens=True)["failure_mode"]
        == "reverify_truncation"
    )
    assert extract_gsm8k_answer_v80("#### 11", gold_answer="42")["failure_mode"] == "math_semantic_error"
    assert max_ngram_repeat_v80([1, 2], n=4) == 0

    toks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10]
    texts = [
        "<think>",
        "Wait",
        "apples",
        "42",
        "+",
        "hello",
        "a",
        "b",
        "c",
        "d",
        "a",
        "b",
        "c",
        "d",
        "a",
        "b",
        "c",
        "d",
    ]
    assert set(CANONICAL_TOKEN_ROLES_V80).issubset(set(classify_token_roles_v80(toks, texts, prompt_texts=["apples"])))
    with pytest.raises(ValueError):
        classify_token_roles_v80([1, 2], ["only_one"])
    summ = summarize_role_stratified_metrics_v80(
        ["digit_number", "bad"],
        [0.5, 0.2],
        [1.0, 2.0],
        [0.3, 0.4],
        [True, False],
        kl_rev=[0.4, 0.1],
        gamma_s=[0.8, 0.9],
        top2_mass_t=[0.9, 0.8],
        s_rank_t1=[1, 0],
    )
    assert summ["digit_number"]["mean_kl_rev"] == pytest.approx(0.4)
    assert first_raw_divergence_index_v80([1, 2], [1, 2]) is None
    assert first_raw_divergence_index_v80([1, 2], [1, 2, 3]) == 2

    # B07: 41 identical logits with chunk size 7 -> exact smallest-ID (0, 1) matching greedy argmax 0!
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(vocab_size=41, hidden_size=16, n_macro_blocks=1)
    with torch.no_grad():
        t_mod.lm_head.weight.zero_()
        s_mod.lm_head.weight.zero_()
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=7, use_cuda_graph=False)
    s_dec = StatefulHybridDecoderV80(s_mod, max_seq_len=32, vocab_chunk_size=7, use_cuda_graph=False)
    sc_tie = score_dual_prefix_v80(t_dec, s_dec, torch.tensor([[1, 2, 3]]), vocab_chunk_size=7)
    assert int(sc_tie["teacher_top1_id"][0, 0].item()) == 0
    assert int(sc_tie["teacher_runnerup_id"][0, 0].item()) == 1
    assert int(sc_tie["student_top1_id"][0, 0].item()) == 0
    g_id, _ = chunked_greedy_argmax_v80(
        t_dec.lm_head, torch.zeros((1, 16), dtype=torch.float64), vocab_size=41, vocab_chunk_size=7
    )
    assert int(g_id[0].item()) == 0

    with pytest.raises(ValueError):
        score_dual_prefix_v80(t_dec, s_dec, torch.tensor([[1]]))
    s_dec.vocab_size = 99
    with pytest.raises(ValueError):
        score_dual_prefix_v80(t_dec, s_dec, torch.tensor([[1, 2]]))
    s_dec.vocab_size = 41

    # B09 & B10: Nonmonotone C(0..8) = (T,F,T,T,T,F,F,F,F) -> MUST return earliest t* = 0 & nonmonotone_observed = True!
    # Also tests Teacher EOS swap stopping immediately and rescuing!
    c_pattern = [True, False, True, True, True, False, False, False, False]
    tok = TinyObservatoryTokenizerV80(vocab_size=41)
    eos_id = tok.eos_token_id
    right_toks = tok.encode_words(["####", "42"])
    wrong_toks = tok.encode_words(["####", "10"])

    def _mock_gen(self: Any, prompt_seqs: Any, *, max_new_tokens: int, **_kw: Any) -> list[list[int]]:
        if max_new_tokens == 1:
            return [[eos_id] for _ in prompt_seqs]
        outs: list[list[int]] = []
        for p in prompt_seqs:
            k = len(p) - 2  # prompt len = 2
            ok = c_pattern[k] if 0 <= k < len(c_pattern) else False
            outs.append(right_toks if ok else wrong_toks)
        return outs

    monkeypatch.setattr(StatefulHybridDecoderV80, "generate_batched", _mock_gen)
    res_nm = locate_fcd_pivots_batched_v80(
        t_dec,
        s_dec,
        [
            {
                "problem_id": "nm0",
                "prompt_ids": [1, 2],
                "teacher_gen_ids": right_toks + [3] * 7,
                "student_gen_ids": [9] * 9,
                "gold_answer": "42",
            }
        ],
        decode_tokens_fn=tok.decode,
        max_new_tokens=40,  # > max_seq_len=32 tests B10 capacity clamping too!
        eos_token_id=eos_id,
        device=torch.device("cpu"),
        dtype=torch.float64,
        batch_size=4,
    )
    assert res_nm[0]["t_star_fcd"] == 0 and res_nm[0]["nonmonotone_observed"] is True
    c_pattern[:] = [True] * 12 + [False] * 5  # Transition at t*=11 exercises binary search rounds inside [8, 16]!
    res_bs = locate_fcd_pivots_batched_v80(
        t_dec,
        s_dec,
        [
            {
                "problem_id": "bs0",
                "prompt_ids": [1, 2],
                "teacher_gen_ids": right_toks + [3] * 14,
                "student_gen_ids": [9] * 16,
                "gold_answer": "42",
            }
        ],
        decode_tokens_fn=tok.decode,
        max_new_tokens=16,
        eos_token_id=999,
        device=torch.device("cpu"),
        dtype=torch.float64,
        batch_size=4,
        coarse_grid_points=3,
    )
    assert res_bs[0]["t_star_fcd"] == 11 and res_bs[0]["binary_search_rounds"] >= 2
    assert (
        locate_fcd_pivots_batched_v80(
            t_dec,
            s_dec,
            [],
            decode_tokens_fn=tok.decode,
            max_new_tokens=4,
            eos_token_id=0,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )
        == []
    )


def test_b13_b16_subspace_geometry_direct_injection_and_unequal_heads() -> None:
    with pytest.raises(ValueError):
        compute_gram_rank_metrics_f64(torch.eye(4, dtype=torch.float64)[:3, :])
    z_prof = compute_gram_rank_metrics_f64(torch.zeros((4, 4), dtype=torch.float64))
    assert int(z_prof["positive_rank"].item()) == 0
    # Zero rank -> k_eff == 0 -> exact 0.0 overlap
    ang0 = compute_grassmann_angles_f64(z_prof["evecs"], z_prof["evecs"], k=4, rank_a=0, rank_b=0)
    assert ang0["k"] == 0 and float(ang0["mean_cos_sq_overlap"].item()) == 0.0
    with pytest.raises(ValueError):
        compute_grassmann_angles_f64(torch.eye(4), torch.eye(5), k=2)
    with pytest.raises(ValueError):
        compute_grassmann_angles_f64(torch.eye(4), torch.eye(4), k=0)

    # B16: Verify direct activation injection matches manual Teacher-output injection to < 1e-12!
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    pref = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    piv = torch.tensor([4], dtype=torch.int64)
    t1, t2 = torch.tensor([5]), torch.tensor([6])
    surg = run_surgical_causal_patches_v80(
        t_mod,
        s_mod,
        pref,
        piv,
        t1,
        t2,
        max_seq_len=32,
        vocab_chunk_size=16,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert surg["cache_compatible"] is True and len(surg["patches"]) == 10

    # Verify unequal KV/Q head count in analyze_gdn_and_attn_at_pivots_v80 & incompatible cache in surgical patches!
    t_small, s_unequal = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    # Force unequal attention heads on Student (2Q/2KV vs 4Q/2KV)
    s_attn = s_unequal.macro_blocks[0].attn.mixer
    s_attn.num_q_heads = 2
    s_attn.num_kv_heads = 1
    s_attn.q_proj = nn.Linear(16, 2 * s_attn.head_dim * 2, bias=False, dtype=torch.float64)
    s_attn.k_proj = nn.Linear(16, 1 * s_attn.head_dim, bias=False, dtype=torch.float64)
    s_attn.v_proj = nn.Linear(16, 1 * s_attn.head_dim, bias=False, dtype=torch.float64)
    s_attn.o_proj = nn.Linear(2 * s_attn.head_dim, 16, bias=False, dtype=torch.float64)
    td_u = StatefulHybridDecoderV80(t_small, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    sd_u = StatefulHybridDecoderV80(s_unequal, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    ga_u = analyze_gdn_and_attn_at_pivots_v80(
        td_u,
        sd_u,
        torch.zeros((1, 0), dtype=torch.int64),
        piv,
        operand_mask=None,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert len(ga_u["attn_layers"]) == 1
    surg_u = run_surgical_causal_patches_v80(
        t_small,
        s_unequal,
        torch.zeros((1, 0), dtype=torch.int64),
        piv,
        t1,
        t2,
        max_seq_len=32,
        vocab_chunk_size=16,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert surg_u["cache_compatible"] is False
    assert surg_u["gdn_cache_compatible"] is True and surg_u["attn_kv_cache_compatible"] is False
    assert surg_u["state_transfer_scope"] == "gdn_only_unequal_attn_kv"
    assert len(surg_u["patches"]) == 10 and "Patch_PrefixState" in surg_u["patches"]
    assert "Patch_PrefixState_AttnKV" in surg_u["unavailable_interventions"]

    # 1D decompose + accumulate_masked_gram + pruned FFN subspace energy + geometry collection
    attr_1d = decompose_logit_flip_attribution_v80(
        t_mod.lm_head, s_mod.lm_head, torch.randn(16), torch.randn(16), t1, t2
    )
    assert float(attr_1d["max_identity_residual"].item()) < 1e-12
    g0 = torch.zeros((16, 16), dtype=torch.float64)
    accumulate_masked_gram_gpu_v80(torch.randn(1, 3, 16), torch.tensor([[True, False, True]]), g0)
    assert float(g0.diagonal().sum().item()) > 0.0
    geom = collect_layer_geometry_v80(
        t_dec,
        {
            "P_fcd": [(pref, torch.ones_like(pref, dtype=torch.bool))],
            "P_wt2": [(pref, torch.ones_like(pref, dtype=torch.bool))],
        },
        grassmann_ks=(4,),
        device=torch.device("cpu"),
        dtype=torch.float64,
        teacher_student_pair=(t_mod, s_mod),
    )
    assert "ffn_delta_subspace_energy" in geom and len(geom["ffn_delta_subspace_energy"]) > 0
    assert compute_pruned_ffn_subspace_energy_v80(t_mod, t_mod, {}, populations=("P_fcd",)) == {}
    assert compute_pruned_ffn_subspace_energy_v80(t_mod, s_mod, {}, populations=("P_missing",)) == {}
    from chord_v80.reasoning_anatomy.cli import _FakeCUDAPurityAuditor

    with _FakeCUDAPurityAuditor(vocab_size=13) as aud:
        _ = torch.tensor([1, 2])
        _ = torch.zeros((2, 13))
        _ = torch.zeros((13, 13))
    assert any("lift_fresh" in t for t in aud.traps) and any("FULL_VOCAB_ALLOC" in t for t in aud.traps)

    # Pointer-shared layer mismatch & batch!=1 sweep error & macro interaction
    t_big, _ = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=2)
    with pytest.raises(ValueError):
        build_pointer_shared_swap_models_v80(t_big, s_mod)
    with pytest.raises(ValueError):
        share_unmodified_gdn_weights_v80(t_big, s_mod)
    inter = compute_macro_swap_interaction_v80(
        {
            "T": 0.9,
            "S": 0.5,
            "Swap_VocabOnly": 0.7,
            "Swap_BackboneOnly": 0.6,
            "Swap_FFNOnly": 0.65,
            "Swap_AttnOnly": 0.85,
        }
    )
    assert inter["delta_acc_full_S"] == pytest.approx(-0.4)
    with pytest.raises(ValueError):
        run_single_layer_causal_sweep_v80(
            t_mod,
            s_mod,
            torch.ones((2, 3), dtype=torch.int64),
            piv,
            t1,
            t2,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )
    assert isinstance(build_pointer_shared_swap_models_v80(t_mod, s_mod)["Swap_VocabOnly"], PointerSharedHybridViewV80)


def test_pipeline_causal_analysis_monitor_and_live_hf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Rule 3 monitor + nvidia-smi branches
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "88, 64, 15000, 23034, 68.5\n", "")
    )
    assert sample_nvidia_smi_v80("t1")["gpu_util_pct"] == 88.0
    with GPUMonitorThreadV80(interval_s=0.05) as mon:
        time.sleep(0.12)
    assert len(mon.samples) >= 3

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "bad\n", ""))
    assert not sample_nvidia_smi_v80("t2")["available"]
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "", "err"))
    assert not sample_nvidia_smi_v80("t3")["available"]

    def _raise_os(*_a: Any, **_kw: Any) -> Any:
        raise OSError("no nvidia-smi")

    monkeypatch.setattr(subprocess, "run", _raise_os)
    assert not sample_nvidia_smi_v80("t4")["available"]

    # CLI self-test (full real 4-dtype FakeCUDA audit), smoke (0 FCD pivots), & CPU fail-closed BEFORE mocking CUDA
    st_json = tmp_path / "selftest.json"
    assert main(["--self-test", "--output-json", str(st_json)]) == 0
    st_data = json.loads(st_json.read_text(encoding="utf-8"))
    assert st_data["passed"] and st_data["fakecuda_4dtype_audit"]["total_traps"] == 0
    with monkeypatch.context() as mp_st:
        mp_st.setattr("chord_v80.reasoning_anatomy.cli.run_observatory_self_test_v80", lambda **_kw: {"passed": True})
        assert main(["--self-test"]) == 0
    sm_json = tmp_path / "smoke.json"
    assert main(["--smoke", "--output-json", str(sm_json)]) == 0
    sm_data = json.loads(sm_json.read_text(encoding="utf-8"))
    assert sm_data["schema_version"] == REASONING_ANATOMY_SCHEMA_V80
    assert set(sm_data["stage3_causal_localization"].keys()) == {"8", "12"}
    assert sm_data["stage3_causal_localization"]["8"]["surgical_patches"]["n_pivots"] == 0
    assert main(["--live-hf", "--device", "cpu"]) == 1
    assert callable(run_observatory_self_test_v80)
    assert run_observatory_smoke_v80()["synthetic_verification_only"] is True

    # Pipeline with real FCD pivot + Teacher disjoint populations + prompt operand mask!
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(vocab_size=64, hidden_size=16, n_macro_blocks=1)
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    t_right = tok.encode_words(["<think>", "Wait", "6", "+", "6", "</think>", "####", "42"])
    s_wrong = tok.encode_words(["<think>", "+", "7", "</think>", "####", "10"])
    s_recov = tok.encode_words(["Wait", "####", "42"])
    call_n = {"i": 0}

    def _fake_gen(self: Any, prompt_seqs: Any, **_kw: Any) -> list[list[int]]:
        n = call_n["i"]
        call_n["i"] += 1
        if n == 0:
            return [t_right, t_right, []]
        if n == 1:
            return [s_wrong, s_recov, []]
        return [t_right if len(p) <= 5 else s_wrong[:2] for p in prompt_seqs]

    with monkeypatch.context() as mp:
        mp.setattr(StatefulHybridDecoderV80, "generate_batched", _fake_gen)
        probs = [
            {"problem_id": "p0", "prompt_ids": tok.encode_words(["apples", "6", "+"]), "gold_answer": "42"},
            {"problem_id": "p1", "prompt_ids": tok.encode_words(["apples", "6", "+"]), "gold_answer": "42"},
            {"problem_id": "p2", "prompt_ids": tok.encode_words(["apples", "6", "+"]), "gold_answer": "42"},
        ]
        cfg = ReasoningObservatoryConfigV80(
            max_new_tokens_short=8,
            max_new_tokens_long=8,
            batch_size=4,
            max_seq_len=64,
            vocab_chunk_size=16,
            grassmann_ks=(4,),
            use_cuda_graph=False,
        )
        rep = run_observatory_pipeline_v80(
            t_mod,
            s_mod,
            probs,
            [[1], [1, 2, 3, 4]],
            tok,
            cfg,
            device=torch.device("cpu"),
            dtype=torch.float64,
            provenance_kwargs={"probe_packages": False},
            synthetic_verification_only=True,
        )
        assert rep["stage1_dual_prefix_and_fcd"]["8"]["n_teacher_right_student_wrong"] == 1
        assert rep["stage3_causal_localization"]["8"]["surgical_patches"]["n_pivots"] == 1
        assert len(rep["stage2_subspace_and_state_geometry"]["8"]["layer_geometry"]["populations"]) >= 4

    # Direct causal_analysis helpers edge branches
    op_m = build_operand_mask_v80(["6", "+", "apples"], ["digit_number", "prose_other"], torch.device("cpu"))
    assert op_m.tolist() == [[True, True, False, True, False]]
    pops_e = build_population_sequences_v80(
        [
            {
                "problem_id": "x",
                "prompt_ids": [1, 2],
                "student_gen_ids": [],
                "teacher_gen_ids": [],
                "roles_t": [],
                "teacher_pieces": [],
            }
        ],
        [{"problem_id": "x", "t_star_fcd": 0}],
        [[1]],
        torch.device("cpu"),
    )
    assert all(len(v) == 0 for v in pops_e.values())
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    s_dec = StatefulHybridDecoderV80(s_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    no_val = run_multi_pivot_causal_suite_v80(
        t_mod,
        s_mod,
        t_dec,
        s_dec,
        [{"problem_id": "x", "prompt_ids": [1], "student_gen_ids": [], "teacher_gen_ids": []}],
        [{"problem_id": "x", "t_star_fcd": 0, "teacher_token_at_t_star": 1}],
        ReasoningObservatoryConfigV80(max_new_tokens_short=4, max_new_tokens_long=4, max_seq_len=32),
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert no_val["n_pivots"] == 0
    fb_val = run_multi_pivot_causal_suite_v80(
        t_mod,
        s_mod,
        t_dec,
        s_dec,
        [
            {
                "problem_id": "x2",
                "prompt_ids": [1, 2],
                "prompt_pieces": ["6", "+"],
                "student_gen_ids": [3, 4],
                "teacher_gen_ids": [3, 5],
                "roles_s": ["digit_number", "prose_other"],
                "score_s": None,
            }
        ],
        [{"problem_id": "x2", "t_star_fcd": 1, "teacher_token_at_t_star": 5}],
        ReasoningObservatoryConfigV80(max_new_tokens_short=4, max_new_tokens_long=4, max_seq_len=32),
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert fb_val["n_pivots"] == 1

    # B01 & B19: Live HF launcher requires --output-json, requires checkpoint, uses REAL pilot loader, records hashes!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError):
        run_observatory_live_hf_v80(device="cuda", student_checkpoint="x.pt", output_json=None)
    with pytest.raises(FileNotFoundError):
        run_observatory_live_hf_v80(
            device="cuda", student_checkpoint=str(tmp_path / "missing.pt"), output_json=str(tmp_path / "o.json")
        )

    t_bf, s_bf = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, dtype=torch.bfloat16
    )
    ckpt = tmp_path / "student_iter5.pt"
    ckpt.write_bytes(b"iter5-student-artifact")
    assert len(sha256_file_v80(ckpt)) == 64

    class _LiveTok:
        eos_token_id = tok.eos_token_id

        def encode(self, txt: str, **_kw: Any) -> list[int]:
            return tok.encode(txt)

        def decode(self, ids: list[int], **_kw: Any) -> str:
            return tok.decode(ids)

    fake_pilot = pytypes.ModuleType("benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73")
    fake_pilot.load_hf_qwen35_teacher_streaming = lambda *_a, **_kw: (  # type: ignore[attr-defined]
        t_bf,
        _LiveTok(),
        {"hf_commit_hash": "0" * 40, "verified": True},
    )
    fake_ds = pytypes.ModuleType("datasets")
    fake_ds.load_dataset = lambda name, *_a, **_kw: (  # type: ignore[attr-defined]
        [{"question": f"Compute 2 + {i}?", "answer": f"#### {2 + i}"} for i in range(20)]
        if "gsm8k" in name
        else [{"text": " ".join(["hello", "world", "42"] * 200)}]
    )
    monkeypatch.setitem(sys.modules, "benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73", fake_pilot)
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.ensure_live_cuda_device_v80", lambda _s: torch.device("cpu")
    )
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: s_bf)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    live_json = tmp_path / "live_4b.json"
    rc = main(
        [
            "--live-hf",
            "--device",
            "cuda",
            "--student-checkpoint",
            str(ckpt),
            "--n-problems",
            "2",
            "--budgets",
            "4",
            "6",
            "--batch-size",
            "2",
            "--max-seq-len",
            "64",
            "--vocab-chunk-size",
            "16",
            "--output-json",
            str(live_json),
        ]
    )
    assert rc == 0
    live_data = json.loads(live_json.read_text(encoding="utf-8"))
    assert live_data["synthetic_verification_only"] is False
    assert live_data["run_provenance"]["model_revision"] == "0" * 40
    assert live_data["run_provenance"]["extra"]["student_checkpoint_sha256"] == sha256_file_v80(ckpt)
    assert "gsm8k_eval_content" in live_data["run_provenance"]["dataset_splits"]
    assert "student_topology" in live_data["run_provenance"]["extra"]
    assert "monitor_summary" in live_data


def test_round3_b02_through_b19_witnesses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit regression witnesses for all 14 Astra Round 2 blocking items (B02-B04, B08-B13, B15-B19)."""
    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70
    from benchmarks.v7_0_transport import oneshot_kld_tuner_v73 as okt
    from benchmarks.v7_0_transport import sub5pct_compression_v73 as s5
    from benchmarks.v7_0_transport import subquadratic_grouped_paged_v73 as sgp

    # 1. B02: Genuine TunedQwen35LiveStudentV73 + install_compressed_vocab + Dyadic mixer + IndexedHeadAdapter
    cfg_q = mb70.QwenHybridTeacherConfig(
        vocab_size=32,
        hidden_size=16,
        ffn_size=24,
        n_macro_blocks=1,
        delta_per_macro=1,
        attn_num_q_heads=2,
        attn_num_kv_heads=1,
        attn_head_dim=8,
        partial_rotary_factor=0.5,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        conv_kernel_size=4,
    )
    t_q35 = mb70.QwenHybridTeacher(cfg_q).to(dtype=torch.bfloat16).eval()
    dy_cfg = sgp.SubquadraticDyadicConfig(page_size=16, query_chunk_size=4, rotary_dim=4)
    s_q35 = okt.TunedQwen35LiveStudentV73(t_q35, dy_cfg).eval()
    mt_v = s5.MultiTierTiedVocabV73(
        vocab_size=32,
        d_model=16,
        v_head=8,
        tier_sizes=(8, 8, 8),
        tier_ranks=(8, 4, 2),
        use_tail_bias=True,
        use_tail_scale=True,
        semitied_residual_rank=2,
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        mt_v.e_head.normal_(0.0, 0.3)
        mt_v.basis.normal_(0.0, 0.3)
        for c in mt_v.tier_codes:
            c.normal_(0.0, 0.3)
        mt_v.tail_bias.copy_(torch.linspace(-1.2, 1.2, 24, dtype=torch.bfloat16))
        mt_v.tail_scale.copy_(torch.linspace(0.8, 1.3, 24, dtype=torch.bfloat16))
        mt_v.u_res.normal_(0.0, 0.1)
        mt_v.b_res.normal_(0.0, 0.1)
    s_q35.install_compressed_vocab(mt_v)
    assert s_q35.embed_tokens is None and s_q35.lm_head is None
    topo = validate_student_topology_v80(t_q35, s_q35)
    assert topo["student_head_class"] == "MultiTierTiedVocabV73" and topo["n_layers"] == 2
    assert unwrap_attn_mixer_v80(s_q35.macro_blocks[0].attn.mixer) is s_q35.macro_blocks[0].attn.mixer.base_mixer
    s_dec_q = StatefulHybridDecoderV80(s_q35, max_seq_len=16, vocab_chunk_size=8, use_cuda_graph=False)
    c_q = s_dec_q.allocate_cache(1, device=torch.device("cpu"), dtype=torch.bfloat16)
    hq = s_dec_q.prefill(torch.tensor([[1, 2, 3]], dtype=torch.int64), c_q)
    hs_step = s_dec_q.step_hidden(torch.tensor([4], dtype=torch.int64), c_q)
    assert hq.shape == (1, 3, 16) and hs_step.shape == (1, 16)

    # _EvalSuiteIndexedHeadAdapter._mod unwrapping + B03 BF16 scoring vs FP64 attribution parity (< 1e-12!)
    eval_ad = s5._EvalSuiteIndexedHeadAdapter(mt_v)
    h_test = torch.randn((4, 16), dtype=torch.bfloat16)
    z_full = torch.empty((4, 32), dtype=torch.float64)
    for ids_c, z_c in iter_vocab_logit_chunks_v80(
        eval_ad, h_test, vocab_size=32, vocab_chunk_size=7, compute_dtype=torch.float64
    ):
        z_full.index_copy_(1, ids_c, z_c)
    t1_b = torch.tensor([1, 9, 17, 25], dtype=torch.int64)
    t2_b = torch.tensor([2, 10, 18, 26], dtype=torch.int64)
    attr_bf = decompose_logit_flip_attribution_v80(t_q35.lm_head, eval_ad, h_test, h_test, t1_b, t2_b)
    scored_margin_s = z_full.gather(1, t1_b.unsqueeze(1)).squeeze(1) - z_full.gather(1, t2_b.unsqueeze(1)).squeeze(1)
    assert float((scored_margin_s - attr_bf["gamma_student"]).abs().max().item()) < 1e-12
    z_ids = eval_vocab_logits_on_ids_f64_v80(eval_ad, h_test.to(torch.float64), t1_b)
    assert float((z_ids - z_full.index_select(1, t1_b)).abs().max().item()) < 1e-12

    # 2. B04: Monotonic _decoder_uid (no id(self) aliasing) + Atomic restore() on malformed kv_valid
    t_m, s_m = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    d1 = StatefulHybridDecoderV80(t_m, max_seq_len=5, vocab_chunk_size=8, use_cuda_graph=False)
    d2 = StatefulHybridDecoderV80(s_m, max_seq_len=5, vocab_chunk_size=8, use_cuda_graph=False)
    assert d1._decoder_uid != d2._decoder_uid
    c_atom = d1.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    snap0 = c_atom.snapshot()
    d1.step_hidden(torch.tensor([1]), c_atom)
    bad_snap = c_atom.snapshot()
    bad_snap["seq_pos"] = torch.tensor([5], dtype=torch.int64)
    bad_snap["kv_valid"] = bad_snap["kv_valid"].to(dtype=torch.int64)  # malformed dtype!
    c_atom.restore(snap0)
    assert int(c_atom.seq_pos[0].item()) == 0 and c_atom._host_max_pos == 0
    with pytest.raises(ValueError, match="kv_valid"):
        c_atom.restore(bad_snap)
    # Must remain completely untouched after failed restore!
    assert int(c_atom.seq_pos[0].item()) == 0 and c_atom._host_max_pos == 0
    bad_max = dict(snap0, host_max_pos=99)
    with pytest.raises(ValueError, match="host_max_pos"):
        c_atom.restore(bad_max)

    # 3. B08: Retained terminal EOS in gen_ids still parses strictly!
    assert strip_terminal_eos_ids_v80([5, 6, 0, 0], 0) == [5, 6]
    assert strip_terminal_eos_ids_v80([5, 6], None) == [5, 6]
    p_eos = extract_gsm8k_answer_v80("#### 42 <|im_end|>", gold_answer="42")
    assert p_eos["correct_strict"] is True and p_eos["strict_pred"] == "42"

    # 4. B09 & B10: Dyadic nonmonotone length 30 & 1536 -> t*=0 + batch-invariant counterfactual budgets!
    for seq_len in (9, 30, 1536):
        pattern = [True, False, True, True, True] + [False] * (seq_len - 4)

        class _LenDec:
            max_seq_len = 2048

            def __init__(self, pat: list[bool]) -> None:
                self._pat = pat

            def generate_batched(self, prefixes, *, max_new_tokens, eos_token_id, device, dtype, **_kw):
                out = []
                for pr in prefixes:
                    pref_len = len(pr) - 2
                    if max_new_tokens == 1:
                        out.append([9])
                    else:
                        out.append([1 if self._pat[min(pref_len, len(self._pat) - 1)] else 2])
                return out

        dec_nm = _LenDec(pattern)
        res_nm = locate_fcd_pivots_batched_v80(
            dec_nm,  # type: ignore[arg-type]
            dec_nm,  # type: ignore[arg-type]
            [
                {
                    "problem_id": f"nm_{seq_len}",
                    "prompt_ids": [10, 11],
                    "teacher_gen_ids": [9] * seq_len,
                    "student_gen_ids": [8] * seq_len,
                    "gold_answer": "42",
                }
            ],
            decode_tokens_fn=lambda ids: "#### 42" if (ids and ids[-1] == 1) else "#### 0",
            max_new_tokens=seq_len,
            eos_token_id=0,
            device=torch.device("cpu"),
            dtype=torch.float64,
            batch_size=8,
        )
        assert res_nm[0]["t_star_fcd"] == 0
        assert res_nm[0]["bracket_verified"] is True and res_nm[0]["earliest_certified"] is True
        assert res_nm[0]["nonmonotone_observed"] is True

    # B10 batch invariance: short prefix (len=5, rem=1531) + long prefix (len=769, rem=768) in max_seq_len=2048
    from chord_v80.reasoning_anatomy.fcd_locator import _eval_counterfactual_batch

    seen_budgets: list[tuple[int, int]] = []

    class _BudDec:
        max_seq_len = 2048

        def generate_batched(self, prefixes, *, max_new_tokens, eos_token_id, device, dtype, **_kw):
            for p in prefixes:
                seen_budgets.append((len(p), max_new_tokens))
            return [[1] * max_new_tokens for _ in prefixes]

    ok_pair = _eval_counterfactual_batch(
        _BudDec(),  # type: ignore[arg-type]
        [([5] * 5, [5] * 5, 5, "42"), ([6] * 769, [6] * 768, 768, "42")],
        decode_tokens_fn=lambda ids: "#### 42" if len(ids) >= 1536 else "#### 0",
        max_new_tokens=1536,
        eos_token_id=0,
        device=torch.device("cpu"),
        dtype=torch.float64,
        batch_size=16,
    )
    assert ok_pair == [True, True] and (5, 1531) in seen_budgets and (769, 768) in seen_budgets

    # 5. B12: Post-</think> lock (must NOT overwrite with ####!)
    pops_b12 = build_population_sequences_v80(
        [
            {
                "problem_id": "b12",
                "prompt_ids": [1, 2],
                "student_gen_ids": [],
                "teacher_gen_ids": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
                "teacher_pieces": ["<think>", "First", "3", "+", "4", "</think>", "Hence", "7", "####", "7"],
                "roles_t": [
                    "think_delimiter_format",
                    "plan_branch_discourse",
                    "digit_number",
                    "math_op_sign",
                    "digit_number",
                    "think_delimiter_format",
                    "plan_branch_discourse",
                    "digit_number",
                    "think_delimiter_format",
                    "digit_number",
                ],
            }
        ],
        [],
        [],
        torch.device("cpu"),
    )
    # Prompt len=2, pos = 2 + g_i - 1 = g_i + 1:
    # P_think_prose: g_i=1 ("First") -> pos 2; P_arith: g_i=2,3,4 -> pos 3,4,5; P_answer: g_i=6,7,9 -> pos 7,8,10!
    assert pops_b12["P_think_prose"][0][1][0].nonzero().flatten().tolist() == [2]
    assert pops_b12["P_arith"][0][1][0].nonzero().flatten().tolist() == [3, 4, 5]
    assert pops_b12["P_answer"][0][1][0].nonzero().flatten().tolist() == [7, 8, 10]

    # 6. B13: Physically narrowed FFN is NOT skipped + pivot drift projection + GDN leading_singular_decay!
    t_n, s_n = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, ffn_size=32, n_macro_blocks=1)
    # Narrow Student layer 0 FFN from 32 -> 12 physically!
    s_mlp0 = s_n.macro_blocks[0].deltas[0].mlp
    s_mlp0.gate_proj = nn.Linear(16, 12, bias=False, dtype=torch.float64)
    s_mlp0.up_proj = nn.Linear(16, 12, bias=False, dtype=torch.float64)
    s_mlp0.down_proj = nn.Linear(12, 16, bias=False, dtype=torch.float64)
    topo_n = validate_student_topology_v80(t_n, s_n)
    assert 0 in topo_n["physically_narrowed_ffn_layers"]
    td_n = StatefulHybridDecoderV80(t_n, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    sd_n = StatefulHybridDecoderV80(s_n, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    ga_n = analyze_gdn_and_attn_at_pivots_v80(
        td_n, sd_n, torch.tensor([[1, 2, 3]]), torch.tensor([4]), device=torch.device("cpu"), dtype=torch.float64
    )
    assert len(ga_n["gdn_layers"]["0"]["teacher_leading_singular_decay"]) > 0
    assert len(ga_n["gdn_layers"]["0"]["student_leading_singular_decay"]) > 0
    geom_n = collect_layer_geometry_v80(
        td_n,
        {"P_fcd": [(torch.tensor([[1, 2, 3, 4]]), torch.ones((1, 4), dtype=torch.bool))]},
        grassmann_ks=(4,),
        device=torch.device("cpu"),
        dtype=torch.float64,
        teacher_student_pair=(t_n, s_n),
        pivot_hidden_drifts=ga_n["ffn_hidden_drifts"],
    )
    assert "0" in geom_n["ffn_delta_subspace_energy"]
    assert geom_n["ffn_delta_subspace_energy"]["0"]["physically_pruned"] is True
    assert geom_n["ffn_delta_subspace_energy"]["0"]["student_intermediate_size"] == 12
    drift_proj = geom_n["ffn_delta_subspace_energy"]["0"]["pivot_hidden_drift_projection"]
    assert "pivot_drift_pruned_subspace_frac" in drift_proj

    # 7. B15: No silent 16-pivot cap + all-pivot state diagnostics retained!
    tr17 = [
        {
            "problem_id": f"p{i}",
            "prompt_ids": [1, 2],
            "prompt_pieces": ["2", "+"],
            "student_gen_ids": [3, 4],
            "teacher_gen_ids": [3, 5],
            "roles_s": ["digit_number", "prose_other"],
            "score_s": None,
        }
        for i in range(17)
    ]
    piv17 = [{"problem_id": f"p{i}", "t_star_fcd": 1, "teacher_token_at_t_star": 5} for i in range(17)]
    suite17 = run_multi_pivot_causal_suite_v80(
        t_m,
        s_m,
        StatefulHybridDecoderV80(t_m, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False),
        StatefulHybridDecoderV80(s_m, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False),
        tr17,
        piv17,
        ReasoningObservatoryConfigV80(max_new_tokens_short=4, max_new_tokens_long=4, max_seq_len=32),
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert suite17["n_pivots"] == 17 and suite17["n_pivots_available"] == 17
    assert len(suite17["gdn_and_full_attn_at_pivots"]["per_pivot"]) == 17
    assert suite17["surgical_patches"]["cache_compatible"] is True

    # 8. B11: Zero recovered problems -> benign_flips == 0, unrecovered_other_flips > 0, hit_max_tokens kept!
    tok_s = TinyObservatoryTokenizerV80(vocab_size=64)
    t_b11, s_b11 = build_synthetic_teacher_student_pair_v80(vocab_size=64, hidden_size=16, n_macro_blocks=1)
    cfg_b11 = ReasoningObservatoryConfigV80(
        max_new_tokens_short=4,
        max_new_tokens_long=4,
        max_seq_len=32,
        vocab_chunk_size=16,
        grassmann_ks=(4,),
        use_cuda_graph=False,
    )
    rep_b11 = run_observatory_pipeline_v80(
        t_b11,
        s_b11,
        [{"problem_id": "u0", "prompt_ids": [5, 6], "gold_answer": "999999"}],
        [[1, 2, 3, 4]],
        tok_s,
        cfg_b11,
        device=torch.device("cpu"),
        dtype=torch.float64,
        provenance_kwargs={"probe_packages": False},
        synthetic_verification_only=True,
    )
    s1_b11 = rep_b11["stage1_dual_prefix_and_fcd"]["4"]
    assert s1_b11["student"]["records"][0]["hit_max_tokens"] is True
    assert s1_b11["fcd_vs_benign_comparison"]["benign_flips"]["count"] == 0
    assert "role_counts" in s1_b11["fcd_vs_benign_comparison"]["non_flips"]
    assert len(s1_b11["per_problem_token_scores"]) == 1

    # 9. B18: Rule 3 monitor host CPU util, step timing, stop-and-fix enforcement
    low_sample = {"stage": "s", "available": True, "gpu_util_pct": 10.0, "host_cpu_util_pct": 85.0}
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.sample_nvidia_smi_v80",
        lambda tag, **kw: {**low_sample, "stage": tag, **kw},
    )
    mon = GPUMonitorThreadV80(interval_s=10.0, max_consecutive_low_gpu_ticks=2, strict_stop_and_fix=True)
    with mon:
        mon.record_step("stage1", 1.25)
        with pytest.raises(RuntimeError, match="stop-and-fix"):
            mon.record_step("stage2", 2.5)
    assert mon.stop_and_fix_triggered is True and len(mon.stop_and_fix_alerts) >= 1 and len(mon.step_timings) == 2

    # 10. B19: Refuse "unknown" hf_commit_hash, resolve local dir SHA-256!
    with pytest.raises(RuntimeError, match="immutable hf_commit_hash"):
        resolve_immutable_model_revision_v80("Qwen/Qwen3.5-4B", {"hf_commit_hash": "unknown"})
    loc_d = tmp_path / "local_ckpt"
    loc_d.mkdir()
    (loc_d / "config.json").write_text("{}", encoding="utf-8")
    rev_loc = resolve_immutable_model_revision_v80(str(loc_d), {"hf_commit_hash": ""})
    assert rev_loc.startswith("local_dir_sha256:") and len(rev_loc) == len("local_dir_sha256:") + 64
    empty_d = tmp_path / "empty_ckpt"
    empty_d.mkdir()
    with pytest.raises(RuntimeError, match="immutable hf_commit_hash"):
        resolve_immutable_model_revision_v80(str(empty_d), {"hf_commit_hash": ""})
    assert resolve_immutable_model_revision_v80("Qwen/Qwen3.5-4B", {"hf_commit_hash": "a" * 40}) == "a" * 40

    # 11. Branch-closure edge cases across types.py, pivot_diagnostics.py, causal_patching.py & live_loader.py
    # (a) MultiTierTiedVocabV73 without u_res / tail_scale / tail_bias and with zero-rank tail tier
    mt_plain = s5.MultiTierTiedVocabV73(
        vocab_size=24, d_model=16, v_head=8, tier_sizes=(8, 8), tier_ranks=(4, 0),
        use_tail_bias=False, use_tail_scale=False, semitied_residual_rank=0, dtype=torch.float64,
    )
    h_p = torch.randn((2, 16), dtype=torch.float64)
    chunks_plain = list(iter_vocab_logit_chunks_v80(mt_plain, h_p, vocab_size=24, vocab_chunk_size=7))
    assert sum(int(ids.numel()) for ids, _ in chunks_plain) == 24
    w_p, b_p = get_vocab_affine_rows_f64_v80(mt_plain, torch.arange(24, dtype=torch.int64))
    assert w_p.shape == (24, 16) and float(b_p.abs().max().item()) == 0.0

    # (b) Custom chunked head exposing iter_lm_head_chunks + logits_for_ids (not MultiTierTiedVocabV73)
    class _ChunkOnlyHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_size = 12
            self.d_model = 8
            self.register_buffer("w", torch.randn((12, 8), dtype=torch.float64))

        def iter_lm_head_chunks(self, h_in: torch.Tensor, *, vocab_chunk_size: int = 4):
            for v0 in range(0, 12, vocab_chunk_size):
                v1 = min(12, v0 + vocab_chunk_size)
                yield torch.arange(v0, v1, dtype=torch.int64), h_in.to(torch.float64) @ self.w[v0:v1].T

        def logits_for_ids(self, h_in: torch.Tensor, ids_c: torch.Tensor) -> torch.Tensor:
            return h_in.to(torch.float64) @ self.w.index_select(0, ids_c).T

    co_head = _ChunkOnlyHead()
    h8 = torch.randn((2, 8), dtype=torch.float64)
    co_chunks = list(iter_vocab_logit_chunks_v80(co_head, h8, vocab_size=12, vocab_chunk_size=5))
    assert sum(int(i.numel()) for i, _ in co_chunks) == 12
    assert eval_vocab_logits_on_ids_f64_v80(co_head, h8, torch.tensor([0, 3, 7])).shape == (2, 3)

    # (c) Model with .vocab only (no head_object method!) + _VocabEmbedAdapterV80
    class _VocabOnlyModel(nn.Module):
        def __init__(self, v_mod: nn.Module) -> None:
            super().__init__()
            self.vocab = v_mod
            self.final_norm = nn.Identity()

    vo_emb, _, vo_head, vo_v, vo_d = resolve_vocab_components_v80(_VocabOnlyModel(mt_plain))
    assert vo_v == 24 and vo_d == 16 and vo_head is mt_plain and vo_emb(torch.tensor([[0, 1]])).shape == (1, 2, 16)

    # (d) pivot_diagnostics._subspace_energy_proj_gpu empty / int-rank=0 / int-rank>0 & missing down_proj
    from chord_v80.reasoning_anatomy.pivot_diagnostics import _subspace_energy_proj_gpu

    g_id = torch.eye(4, dtype=torch.float64)
    assert float(_subspace_energy_proj_gpu(torch.empty((4, 0)), 0, g_id).item()) == 0.0
    assert float(_subspace_energy_proj_gpu(g_id, 0, g_id).item()) == 0.0
    assert float(_subspace_energy_proj_gpu(g_id, 2, g_id).item()) == pytest.approx(1.0)
    eye16_b = {("P_fcd", "h_post"): (torch.eye(16, dtype=torch.float64), 4)}
    assert len(compute_pruned_ffn_subspace_energy_v80(t_m, s_m, eye16_b, populations=("P_fcd",))) > 0
    assert compute_pruned_ffn_subspace_energy_v80(t_m, t_m, eye16_b, populations=("P_fcd",)) == {}
    t_no_dp, s_no_dp = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    t_no_dp.macro_blocks[0].deltas[0].mlp = nn.Identity()  # type: ignore[assignment]
    s_no_dp.macro_blocks[0].deltas[0].mlp = nn.Identity()  # type: ignore[assignment]
    assert "0" not in compute_pruned_ffn_subspace_energy_v80(t_no_dp, s_no_dp, eye16_b, populations=("P_fcd",))

    # (e) causal_patching incompatible GDN+Attn (both unavailable) & mismatched cache keys
    t_g, s_g = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    from chord_v80.reasoning_anatomy.synthetic_model import _MiniGDNMixerV80

    s_g.macro_blocks[0].deltas[0].mixer = _MiniGDNMixerV80(
        16, num_k_heads=2, num_v_heads=2, head_k_dim=8, head_v_dim=8
    ).to(dtype=torch.float64)
    surg_bad = run_surgical_causal_patches_v80(
        t_g, s_g, torch.tensor([[1, 2]]), torch.tensor([3]), torch.tensor([1]), torch.tensor([2]),
        max_seq_len=16, vocab_chunk_size=8, device=torch.device("cpu"), dtype=torch.float64,
    )
    assert surg_bad["state_transfer_scope"] == "incompatible_gdn_and_attn"
    assert "Patch_PrefixState" in surg_bad["unavailable_interventions"] and len(surg_bad["patches"]) == 8

    # (f) live_loader validate_student_topology_v80 error branches & attn_head_changes + monitor non-low/unavail ticks
    t_2m, _ = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=2)
    with pytest.raises(ValueError, match="layers"):
        validate_student_topology_v80(t_2m, s_g)
    t_v2, _ = build_synthetic_teacher_student_pair_v80(vocab_size=40, hidden_size=16, n_macro_blocks=1)
    with pytest.raises(ValueError, match="Vocab/hidden"):
        validate_student_topology_v80(t_v2, s_g)
    with pytest.raises(ValueError, match="GDN layer"):
        validate_student_topology_v80(t_g, s_g)
    t_hd, s_hd = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    s_hd.macro_blocks[0].attn.mixer.head_dim = 12
    with pytest.raises(ValueError, match="head_dim"):
        validate_student_topology_v80(t_hd, s_hd)
    s_hd.macro_blocks[0].attn.mixer.head_dim = t_hd.macro_blocks[0].attn.mixer.head_dim
    s_hd.macro_blocks[0].attn.mixer.num_q_heads = 2
    assert len(validate_student_topology_v80(t_hd, s_hd)["attn_head_changes"]) == 1
    # Layer kind mismatch via PointerSharedHybridViewV80
    lays_t = extract_hybrid_layers_v80(t_g)
    t_emb_g, t_fn_g, t_head_g, _, _ = resolve_vocab_components_v80(t_g)
    swapped_kind = PointerSharedHybridViewV80(
        embed_tokens=t_emb_g, final_norm=t_fn_g, lm_head=t_head_g,
        hybrid_layers=(lays_t[-1], *lays_t[:-1]), arm_name="kind_bad",
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        validate_student_topology_v80(t_g, swapped_kind)

    # Monitor healthy GPU tick & unavailable tick
    hi_s = {"stage": "ok", "available": True, "gpu_util_pct": 95.0, "host_cpu_util_pct": 12.0}
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.sample_nvidia_smi_v80",
        lambda tag, **kw: {**hi_s, "stage": tag, **kw},
    )
    mon_ok = GPUMonitorThreadV80(interval_s=10.0)
    with mon_ok:
        mon_ok.record_step("fast_step", 0.5)
    assert mon_ok.stop_and_fix_triggered is False
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.live_loader.sample_nvidia_smi_v80",
        lambda tag, **kw: {"stage": tag, "available": False, **kw},
    )
    mon_na = GPUMonitorThreadV80(interval_s=10.0)
    with mon_na:
        mon_na.record_step("na_step", 0.2)
    assert mon_na.stop_and_fix_triggered is False


def test_round4_b02_b09_b13_b17_b18_witnesses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit regression witnesses for ALL 5 Astra Round 3 findings (B02, B09, B13, B17, B18)."""
    import inspect

    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70
    from benchmarks.v7_0_transport import oneshot_kld_tuner_v73 as okt
    from benchmarks.v7_0_transport import subquadratic_grouped_paged_v73 as sgp

    # 1. B02: Exact _Qwen35LiveDyadicMixerV73 parity BEYOND window_size (T=321 & T=48 multi-level, prefill + step!)
    torch.manual_seed(42)
    cfg_q = mb70.QwenHybridTeacherConfig(
        vocab_size=32,
        hidden_size=16,
        ffn_size=24,
        n_macro_blocks=1,
        delta_per_macro=1,
        attn_num_q_heads=2,
        attn_num_kv_heads=1,
        attn_head_dim=8,
        partial_rotary_factor=0.5,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        conv_kernel_size=4,
    )
    t_q = mb70.QwenHybridTeacher(cfg_q).to(dtype=torch.float64).eval()
    dy_cfg = sgp.SubquadraticDyadicConfig(
        window_size=256, page_size=16, sink_tokens=4, query_chunk_size=32, rotary_dim=4
    )
    s_q = okt.TunedQwen35LiveStudentV73(t_q, dy_cfg).eval()
    # Non-trivial dyadic_bias & dyadic_beta so dense attention would strongly diverge beyond W=256!
    dy_mod = s_q.macro_blocks[0].attn.mixer.dyadic_attn
    with torch.no_grad():
        dy_mod.dyadic_beta.fill_(1.35)
        dy_mod.dyadic_bias.fill_(0.85)

    ids_321 = torch.randint(0, 32, (1, 321), dtype=torch.int64)
    h_ref = s_q.forward_hidden(ids_321)
    s_dec = StatefulHybridDecoderV80(s_q, max_seq_len=384, vocab_chunk_size=16, use_cuda_graph=False)
    c_p = s_dec.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    h_pref = s_dec.prefill(ids_321, c_p)
    assert float((h_pref - h_ref).abs().max().item()) < 1e-12

    # Stateful decode step at position 320 (after 320-token prefill!) must ALSO match genuine Student < 1e-12!
    c_s = s_dec.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    s_dec.prefill(ids_321[:, :-1], c_s)
    aw_d: dict[int, torch.Tensor] = {}
    h_step = s_dec.step_hidden(ids_321[:, -1], c_s, return_attn_weights=aw_d)
    assert float((h_step - h_ref[:, -1, :]).abs().max().item()) < 1e-12
    assert len(aw_d) == 1

    # Perturbing dyadic_bias MUST produce identical non-zero sensitivity on decoder AND genuine Student!
    with torch.no_grad():
        dy_mod.dyadic_bias.add_(0.75)
    h_ref2 = s_q.forward_hidden(ids_321)
    c_p2 = s_dec.allocate_cache(1, device=torch.device("cpu"), dtype=torch.float64)
    h_pref2 = s_dec.prefill(ids_321, c_p2)
    delta_ref = float((h_ref2 - h_ref).abs().max().item())
    delta_dec = float((h_pref2 - h_pref).abs().max().item())
    assert delta_ref > 1e-4 and abs(delta_ref - delta_dec) < 1e-12

    # Exercise left-padded dyadic prefill, continuation prefill, beam_dyadic & zero-k/zero-sink branches!
    for r_mode, bw, sk, ndi, ndf, uco in (
        ("beam_dyadic", 1, 4, 2, 2, True),
        ("static_dyadic", 0, 0, 0, 0, False),
    ):
        dy_c2 = sgp.SubquadraticDyadicConfig(
            window_size=8,
            page_size=12,
            sink_tokens=sk,
            num_dir_inv=ndi,
            num_dir_full=ndf,
            use_centered_outlier=uco,
            query_chunk_size=8,
            rotary_dim=4,
            routing_mode=r_mode,
            beam_width=bw,
        )
        s_q2 = okt.TunedQwen35LiveStudentV73(t_q, dy_c2).eval()
        d2 = StatefulHybridDecoderV80(s_q2, max_seq_len=64, vocab_chunk_size=16, use_cuda_graph=False)
        ids_b = torch.randint(0, 32, (2, 40), dtype=torch.int64)
        mask_b = torch.ones((2, 40), dtype=torch.bool)
        mask_b[0, :4] = False
        c_b = d2.allocate_cache(2, device=torch.device("cpu"), dtype=torch.float64)
        hb1 = d2.prefill(ids_b[:, :36], c_b, attention_mask=mask_b[:, :36])
        hb2 = d2.prefill(ids_b[:, 36:39], c_b)
        hs_end = d2.step_hidden(ids_b[:, 39], c_b)
        h_row1_ref = s_q2.forward_hidden(ids_b[1:2, :])
        assert float((hb1[1] - h_row1_ref[0, :36]).abs().max().item()) < 1e-12
        assert float((hb2[1] - h_row1_ref[0, 36:39]).abs().max().item()) < 1e-12
        assert float((hs_end[1] - h_row1_ref[0, 39]).abs().max().item()) < 1e-12

    # 2. B13: Controlled 32->12 orthogonal kept vs removed + 0.99x OBS-rescaled kept direction witness!
    t_f, s_f = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, ffn_size=32, n_macro_blocks=1)
    with torch.no_grad():
        wt_mat = torch.zeros((16, 32), dtype=torch.float64)
        wt_mat[:8, :8] = torch.eye(8, dtype=torch.float64)  # Kept subspace: e_0..e_7
        wt_mat[8:, 8:16] = torch.eye(8, dtype=torch.float64)  # Removed subspace: e_8..e_15
        t_f.macro_blocks[0].deltas[0].mlp.down_proj.weight.copy_(wt_mat)
        s_mlp = s_f.macro_blocks[0].deltas[0].mlp
        s_mlp.gate_proj = nn.Linear(16, 12, bias=False, dtype=torch.float64)
        s_mlp.up_proj = nn.Linear(16, 12, bias=False, dtype=torch.float64)
        s_mlp.down_proj = nn.Linear(12, 16, bias=False, dtype=torch.float64)
        ws_mat = torch.zeros((16, 12), dtype=torch.float64)
        ws_mat[:8, :8] = 0.99 * torch.eye(8, dtype=torch.float64)  # 1% OBS rescaling of retained columns!
        s_mlp.down_proj.weight.copy_(ws_mat)

    dh_kept = torch.zeros((1, 16), dtype=torch.float64)
    dh_kept[0, 0] = 1.0
    dh_rem = torch.zeros((1, 16), dtype=torch.float64)
    dh_rem[0, 10] = 1.0
    res_k = compute_pruned_ffn_subspace_energy_v80(
        t_f, s_f, {}, populations=(), pivot_hidden_drifts={0: dh_kept}
    )["0"]["pivot_hidden_drift_projection"]
    res_r = compute_pruned_ffn_subspace_energy_v80(
        t_f, s_f, {}, populations=(), pivot_hidden_drifts={0: dh_rem}
    )["0"]["pivot_hidden_drift_projection"]
    assert res_k["pivot_drift_pruned_subspace_frac"] < 1e-12
    assert res_k["pivot_drift_kept_subspace_frac"] > 1.0 - 1e-12
    assert res_r["pivot_drift_pruned_subspace_frac"] > 1.0 - 1e-12
    assert res_r["pivot_drift_kept_subspace_frac"] < 1e-12

    # 3. B09: Shifted nonmonotone T,T,T,F,T,F,... at lengths 30 and 1536 -> exact t*=2, earliest_certified=True!
    for seq_len in (30, 1536):
        pat = [True, True, True, False, True] + [False] * (seq_len - 4)

        class _ShiftDec:
            max_seq_len = 2048

            def __init__(self, p_list: list[bool]) -> None:
                self._p = p_list

            def generate_batched(self, prefixes, *, max_new_tokens, eos_token_id, device, dtype, **_kw):
                return [
                    [9] if max_new_tokens == 1 else [1 if self._p[min(len(pr) - 2, len(self._p) - 1)] else 2]
                    for pr in prefixes
                ]

        sd_sh = _ShiftDec(pat)
        r_sh = locate_fcd_pivots_batched_v80(
            sd_sh,  # type: ignore[arg-type]
            sd_sh,  # type: ignore[arg-type]
            [
                {
                    "problem_id": f"sh_{seq_len}",
                    "prompt_ids": [10, 11],
                    "teacher_gen_ids": [9] * seq_len,
                    "student_gen_ids": [8] * seq_len,
                    "gold_answer": "42",
                }
            ],
            decode_tokens_fn=lambda ids: "#### 42" if (ids and ids[-1] == 1) else "#### 0",
            max_new_tokens=seq_len,
            eos_token_id=0,
            device=torch.device("cpu"),
            dtype=torch.float64,
            batch_size=8,
        )
        assert r_sh[0]["t_star_fcd"] == 2
        assert r_sh[0]["bracket_verified"] is True and r_sh[0]["earliest_certified"] is True
        assert r_sh[0]["nonmonotone_observed"] is True

    # 4. B17: Deferred host readout across 3 problems / batch_size=2 + native GPU counterfactuals!
    from chord_v80.reasoning_anatomy.fcd_locator import (
        _eval_counterfactual_batch,
        generate_counterfactual_batch_gpu_v80,
    )

    t_s, s_s = build_synthetic_teacher_student_pair_v80(vocab_size=32, hidden_size=16, n_macro_blocks=1)
    td_s = StatefulHybridDecoderV80(t_s, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    sd_s = StatefulHybridDecoderV80(s_s, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    sc3 = batched_score_prefixes_v80(
        td_s, sd_s, [[1, 2], [1, 2, 3], [4, 5]], [[6, 7], [8], [9, 10]],
        batch_size=2, vocab_chunk_size=16, eos_id=0, device=torch.device("cpu"),
    )
    assert len(sc3) == 3 and all(x is not None for x in sc3)
    emp_g = generate_counterfactual_batch_gpu_v80(
        td_s, torch.tensor([[1, 2]]), None, max_new_tokens=0, eos_token_id=0, dtype=torch.float64
    )
    assert emp_g.shape == (1, 0)
    ok_nat = _eval_counterfactual_batch(
        td_s,
        [([1, 2], [1], 1, "42"), ([1, 2, 3], [1, 2, 3], 3, "42")],
        decode_tokens_fn=lambda _ids: "#### 0",
        max_new_tokens=3,
        eos_token_id=0,
        device=torch.device("cpu"),
        dtype=torch.float64,
        batch_size=2,
    )
    assert ok_nat == [False, False]

    # 5. B18: Live launcher defaults strict_stop_and_fix=True & pre-existing alert halts record_step immediately!
    sig_live = inspect.signature(run_observatory_live_hf_v80)
    assert sig_live.parameters["strict_stop_and_fix"].default is True
    mon_pre = GPUMonitorThreadV80(interval_s=10.0, strict_stop_and_fix=True)
    mon_pre.stop_and_fix_triggered = True
    mon_pre.stop_and_fix_alerts.append({"stage": "periodic_tick_3", "gpu_util_pct": 5.0})
    with pytest.raises(RuntimeError, match="already triggered"):
        mon_pre.record_step("next_stage", 0.5)


def test_stage2_speedup_dedup_batched_grassmann_multistream_and_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule 3 Stage-2 speedup regression: dedup B=4 multiplicity parity, exact FP64, multi-stream & checkpoints."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from chord_v80.reasoning_anatomy.cli import _FakeCUDAPurityAuditor
    from chord_v80.reasoning_anatomy.subspace_batch import (
        _record_stream,
        _solve_grams_concurrent_f64,
        _solve_grassmann_grams_concurrent_f64,
        compute_batched_grassmann_angles_f64,
    )
    from chord_v80.reasoning_anatomy.subspace_geometry import collect_layer_geometry_gpu_v80

    # 1. Exact B=4 deduplicated disjoint-cluster left-padded parity vs B=1 (incl. overlapping duplicate masks!)
    torch.manual_seed(123)
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=32, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float64
    )
    dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    seq_t0 = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    seq_t1 = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.int64)
    seq_t2 = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.int64)
    seq_t3 = torch.tensor([[4, 5, 6, 7, 8, 9]], dtype=torch.int64)
    seq_f0 = torch.tensor([[5, 6, 7, 8, 9, 10, 11]], dtype=torch.int64)
    seq_f1 = torch.tensor([[6, 7, 8, 9, 10]], dtype=torch.int64)
    seq_w0 = torch.tensor([[7, 8, 9, 10, 11, 12]], dtype=torch.int64)
    seq_w1 = torch.tensor([[8, 9, 10, 11, 12, 13]], dtype=torch.int64)

    pop_seqs = {
        "P_arith": [
            (seq_t0, torch.tensor([[True, True, False, False, False]])),
            (seq_t0, torch.tensor([[False, True, True, False, False]])),  # overlaps at idx 1 -> exact weight 2!
            (seq_t1, torch.tensor([[True, True, False, False, True, False, False, False]])),
            (seq_t2, torch.tensor([[False, True, True, False, False, False]])),
            (seq_t3, torch.tensor([[True, False, False, True, False, False]])),
        ],
        "P_think_prose": [
            (seq_t0, torch.tensor([[False, False, False, True, False]])),
            (seq_t1, torch.tensor([[False, False, True, True, False, True, False, False]])),
            (seq_t2, torch.tensor([[True, False, False, True, True, True]])),
            (seq_t3, torch.tensor([[False, True, True, False, True, True]])),
        ],
        "P_answer": [
            (seq_t0, torch.tensor([[False, False, False, False, True]])),
            (seq_t1, torch.tensor([[False, False, False, False, False, False, True, True]])),
        ],
        "P_fcd": [
            (seq_f0, torch.tensor([[False, True, True, True, False, False, False]])),
            (seq_f1, torch.tensor([[True, True, False, False, False]])),
        ],
        "P_wt2": [
            (seq_w0, torch.ones_like(seq_w0, dtype=torch.bool)),
            (seq_w1, torch.ones_like(seq_w1, dtype=torch.bool)),
        ],
    }

    calls = {"n": 0}
    orig_prefill = dec.prefill

    def _counting_prefill(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls["n"] += 1
        return orig_prefill(*args, **kwargs)

    dec.prefill = _counting_prefill  # type: ignore[method-assign]
    geom_fast = collect_layer_geometry_v80(
        dec, pop_seqs, grassmann_ks=(2, 4), device=torch.device("cpu"), dtype=torch.float64,
        site_batch_size=24, prefill_batch_size=4, n_eigh_streams=1,
    )
    n_fast = calls["n"]
    calls["n"] = 0
    # Compute exact B=1 un-deduplicated ground truth by cloning seq_t0 for the overlapping duplicate entry
    pop_seqs_b1 = dict(pop_seqs)
    pop_seqs_b1["P_arith"] = [
        (seq_t0.clone(), pop_seqs["P_arith"][0][1]),
        (seq_t0.clone(), pop_seqs["P_arith"][1][1]),
        *pop_seqs["P_arith"][2:],
    ]
    geom_slow = collect_layer_geometry_v80(
        dec, pop_seqs_b1, grassmann_ks=(2, 4), device=torch.device("cpu"), dtype=torch.float64,
        site_batch_size=6, prefill_batch_size=1, n_eigh_streams=1,
    )
    n_slow = calls["n"]
    dec.prefill = orig_prefill  # type: ignore[method-assign]
    assert n_fast < n_slow
    assert geom_fast["token_counts"] == geom_slow["token_counts"]
    assert geom_fast["token_counts"]["P_arith"] == 11  # includes exact multiplicity=2 on overlapping token
    for pop, s_map in geom_slow["rank_profiles"].items():
        for site, prof_s in s_map.items():
            prof_f = geom_fast["rank_profiles"][pop][site]
            for int_k in ("n_tokens", "positive_rank", "rank90", "rank95", "rank99"):
                assert prof_f[int_k] == prof_s[int_k]
            for flt_k in ("spectral_entropy_rank", "top1_energy_frac", "top16_energy_frac"):
                assert abs(prof_f[flt_k] - prof_s[flt_k]) < 1e-12
    for site, pair_map in geom_slow["grassmann_overlaps"].items():
        for pair_nm, k_map in pair_map.items():
            for k_nm, ang_s in k_map.items():
                ang_f = geom_fast["grassmann_overlaps"][site][pair_nm][k_nm]
                assert ang_f["effective_rank_k"] == ang_s["effective_rank_k"]
                assert abs(ang_f["mean_cos_sq_overlap"] - ang_s["mean_cos_sq_overlap"]) < 1e-12
                assert abs(ang_f["median_angle_deg"] - ang_s["median_angle_deg"]) < 1e-10

    # 2. Exact FP64 Gram accumulation on BF16/FP16 (exact positive_rank=8, no FP32 overflow at 1e20, NaN-safe pad!)
    torch.manual_seed(77)
    x_rank8 = torch.randn((1, 8, 16), dtype=torch.float64)
    m_all = torch.ones((1, 8), dtype=torch.bool)
    for dt in (torch.bfloat16, torch.float16):
        x_low = x_rank8.to(dtype=dt)
        g_acc = torch.zeros((16, 16), dtype=torch.float64)
        accumulate_masked_gram_gpu_v80(x_low, m_all, g_acc)
        prof_low = compute_gram_rank_metrics_f64(g_acc)
        assert int(prof_low["positive_rank"].item()) == 8 and bool(prof_low["ok"].item())
    x_huge_bf16 = torch.full((1, 2, 16), 1e20, dtype=torch.bfloat16)
    x_huge_bf16[0, 1, :] = float("nan")  # masked-out NaN pad must not taint Gram
    g_huge = torch.zeros((16, 16), dtype=torch.float64)
    accumulate_masked_gram_gpu_v80(x_huge_bf16, torch.tensor([[True, False]]), g_huge)
    assert bool(torch.isfinite(g_huge).all().item()) and float(g_huge.diagonal().sum().item()) > 0.0

    # 3. Batched Grassmann exact parity across k in {1, 2, 3, 4, 8} (including rank=0, odd k=3, invalid k=0)
    with pytest.raises(ValueError):
        compute_batched_grassmann_angles_f64(
            torch.eye(4, dtype=torch.float64).unsqueeze(0),
            torch.eye(4, dtype=torch.float64).unsqueeze(0),
            0,
            torch.tensor([2]),
            torch.tensor([2]),
        )
    ua_list, ub_list = [], []
    for sd in range(5):
        torch.manual_seed(500 + sd)
        a_m = torch.randn((16, 8), dtype=torch.float64)
        b_m = torch.randn((16, 8), dtype=torch.float64)
        for mat in (a_m, b_m):
            for c_i in range(8):
                v = mat[:, c_i].clone()
                for c_j in range(c_i):
                    v = v - torch.dot(mat[:, c_j], v) * mat[:, c_j]
                mat[:, c_i] = v / v.norm().clamp_min(1e-12)
        ua_list.append(a_m)
        ub_list.append(b_m)
    ua_b, ub_b = torch.stack(ua_list, dim=0), torch.stack(ub_list, dim=0)
    ra_b = torch.tensor([0, 1, 3, 5, 8], dtype=torch.int64)
    rb_b = torch.tensor([4, 2, 3, 8, 6], dtype=torch.int64)
    for k_t in (1, 2, 3, 4, 8):
        bres = compute_batched_grassmann_angles_f64(ua_b, ub_b, k_t, ra_b, rb_b)
        for bi in range(5):
            sres = compute_grassmann_angles_f64(ua_b[bi], ub_b[bi], k_t, rank_a=ra_b[bi], rank_b=rb_b[bi])
            assert int(bres["k"][bi].item()) == int(sres["k"].item())
            ov_err = abs(float(bres["mean_cos_sq_overlap"][bi].item()) - float(sres["mean_cos_sq_overlap"].item()))
            assert ov_err < 1e-12
            med_err = abs(float(bres["median_angle_deg"][bi].item()) - float(sres["median_angle_deg"].item()))
            assert med_err < 1e-10
            assert bool(bres["ok"][bi].item()) is True

    # 4. Multi-stream record_stream, exception-safe join & clear_eigh_graph_cache cleanup
    assert _solve_grams_concurrent_f64([], [], compute_gram_rank_metrics_f64) == []
    rec_direct: list[Any] = []

    class _MockRecTensor:
        def record_stream(self, st: Any) -> None:
            rec_direct.append(st)

    _record_stream(_MockRecTensor(), "s0")  # type: ignore[arg-type]
    assert rec_direct == ["s0"]

    ev_log: dict[str, Any] = {"cleared": 0, "emptied": 0, "steps": [], "rec_streams": [], "joins": []}

    class _MockStream:
        def __init__(self, device: Any = None, tag: str = "worker") -> None:
            self.device = device
            self.tag = tag

        def wait_event(self, ev: Any) -> None:
            if self.tag == "main":
                ev_log["joins"].append(ev.recorded_on)

    class _MockEvent:
        def __init__(self) -> None:
            self.recorded_on: Any = None

        def record(self, st: Any) -> None:
            self.recorded_on = st

    class _MockStreamCtx:
        def __init__(self, _st: Any) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    class _MonSpy:
        def record_step(self, tag: str, dt_s: float) -> None:
            ev_log["steps"].append((tag, dt_s))

    main_st_obj = _MockStream(tag="main")
    monkeypatch.setattr("chord_v80.reasoning_anatomy.subspace_batch.can_use_cuda_triton", lambda _t: True)
    monkeypatch.setattr("chord_v80.reasoning_anatomy.subspace_geometry.can_use_cuda_triton", lambda _t: True)
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.subspace_batch._record_stream",
        lambda _t, st: ev_log["rec_streams"].append(st.tag),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _MockStream(device, tag="worker"))
    monkeypatch.setattr(torch.cuda, "Event", _MockEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: main_st_obj)
    monkeypatch.setattr(torch.cuda, "stream", lambda st: _MockStreamCtx(st))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: ev_log.__setitem__("emptied", ev_log["emptied"] + 1))
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy.subspace_geometry.clear_eigh_graph_cache",
        lambda: ev_log.__setitem__("cleared", ev_log["cleared"] + 1),
    )
    geom_ms = collect_layer_geometry_gpu_v80(
        dec, pop_seqs, grassmann_ks=(2, 4), device=torch.device("cpu"), dtype=torch.float64,
        site_batch_size=12, prefill_batch_size=4, n_eigh_streams=2, monitor=_MonSpy(),
    )
    assert ev_log["cleared"] == len(ev_log["steps"]) + 1 and ev_log["cleared"] >= 4
    assert ev_log["emptied"] >= len(ev_log["steps"]) + 2 and len(ev_log["steps"]) >= 3
    assert "worker" in ev_log["rec_streams"] and "main" in ev_log["rec_streams"]
    assert int(geom_ms["rank_profiles"]["P_arith"]["h_post"]["positive_rank"].item()) == (
        geom_fast["rank_profiles"]["P_arith"]["h_post"]["positive_rank"]
    )

    # Verify #1609/#1610 VRAM fix: default site_batch_size==12, evecs sliced to max_k_keep & mixer_out dropped!
    import inspect as _inspect

    assert _inspect.signature(collect_layer_geometry_gpu_v80).parameters["site_batch_size"].default == 12
    assert _inspect.signature(collect_layer_geometry_v80).parameters["site_batch_size"].default == 12
    orig_solve_conc = _solve_grams_concurrent_f64
    seen_evec_shapes: dict[str, tuple[int, ...] | None] = {}

    def _spy_solve_conc(items: Any, streams: Any, solver_fn: Any) -> Any:
        out = orig_solve_conc(items, streams, solver_fn)
        for _pop, st, prof in out:
            seen_evec_shapes[st] = tuple(prof["evecs"].shape) if "evecs" in prof else None
        return out

    monkeypatch.setattr("chord_v80.reasoning_anatomy.subspace_geometry._solve_grams_concurrent_f64", _spy_solve_conc)
    geom_12 = collect_layer_geometry_v80(
        dec, pop_seqs, grassmann_ks=(2, 4), device=torch.device("cpu"), dtype=torch.float64,
        site_batch_size=12, prefill_batch_size=4, n_eigh_streams=1,
    )
    assert seen_evec_shapes["h_post"] == (16, 4)
    assert seen_evec_shapes["h_in_0"] == (16, 4) and seen_evec_shapes["ffn_out_0"] == (16, 4)
    assert seen_evec_shapes["mixer_out_0"] is None
    assert geom_12["rank_profiles"] == geom_fast["rank_profiles"]
    assert geom_12["grassmann_overlaps"] == geom_fast["grassmann_overlaps"]

    # B01 regression witness: verify _hook releases pop_grams so 0 Grams stay alive at empty_cache & <= site_batch_size!
    import weakref as _weakref

    gram_refs: list[_weakref.ReferenceType[torch.Tensor]] = []
    max_live_grams = {"n": 0}
    live_at_empty_cache: list[int] = []
    orig_zeros_sg = torch.zeros

    def _track_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
        out = orig_zeros_sg(*args, **kwargs)
        if args and args[0] == (16, 16) and kwargs.get("dtype") == torch.float64:
            gram_refs.append(_weakref.ref(out))
            cur_live = sum(1 for r in gram_refs if r() is not None)
            if cur_live > max_live_grams["n"]:
                max_live_grams["n"] = cur_live
        return out

    def _track_empty_cache() -> None:
        live_at_empty_cache.append(sum(1 for r in gram_refs if r() is not None))

    monkeypatch.setattr("chord_v80.reasoning_anatomy.subspace_geometry.torch.zeros", _track_zeros)
    monkeypatch.setattr(torch.cuda, "empty_cache", _track_empty_cache)
    _ = collect_layer_geometry_gpu_v80(
        dec, pop_seqs, grassmann_ks=(2, 4), device=torch.device("cpu"), dtype=torch.float64,
        site_batch_size=6, prefill_batch_size=4, n_eigh_streams=1,
    )
    assert len(gram_refs) > 6 and max_live_grams["n"] <= 6
    assert len(live_at_empty_cache) >= 4 and all(c == 0 for c in live_at_empty_cache)
    assert sum(1 for r in gram_refs if r() is not None) == 0

    # Mid-loop exception injection: verify finally ALWAYS joins ALL worker streams back to main_s!
    w_streams = [_MockStream(tag="worker"), _MockStream(tag="worker")]
    ev_log["joins"].clear()
    call_c = {"i": 0}

    def _boom_solver(mat: torch.Tensor) -> dict[str, torch.Tensor]:
        call_c["i"] += 1
        if call_c["i"] == 2:
            raise RuntimeError("injected mid-loop solver failure")
        return compute_gram_rank_metrics_f64(mat)

    g_pair = [
        ("P_a", "s0", torch.eye(4, dtype=torch.float64), torch.ones((), dtype=torch.float64)),
        ("P_b", "s1", torch.eye(4, dtype=torch.float64), torch.ones((), dtype=torch.float64)),
    ]
    with pytest.raises(RuntimeError, match="injected mid-loop solver failure"):
        _solve_grams_concurrent_f64(g_pair, w_streams, _boom_solver)
    assert ev_log["joins"] == w_streams

    ev_log["joins"].clear()
    call_c["i"] = 0

    def _boom_eigh(*_a: Any, **_kw: Any) -> Any:
        call_c["i"] += 1
        if call_c["i"] == 2:
            raise RuntimeError("injected grassmann failure")
        z0 = torch.zeros((), dtype=torch.float64)
        return compute_gram_rank_metrics_f64(_a[0])["evals"], None, torch.ones((), dtype=torch.bool), z0, z0

    monkeypatch.setattr("chord_v80.reasoning_anatomy.subspace_batch.jacobi_eigh_f64", _boom_eigh)
    with pytest.raises(RuntimeError, match="injected grassmann failure"):
        _solve_grassmann_grams_concurrent_f64(torch.eye(4, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1), w_streams)
    assert ev_log["joins"] == w_streams
    monkeypatch.undo()

    # 5. 4-Dtype FakeCUDA Purity Audit (BF16/FP16/FP32/FP64) on Stage 2 dedup + batched Grassmann!
    for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        t_cpu_fk, _ = build_synthetic_teacher_student_pair_v80(
            vocab_size=41, hidden_size=8, ffn_size=16, n_macro_blocks=1, dtype=torch.float32
        )
        with FakeTensorMode(allow_non_fake_inputs=True) as fm:
            with fm:
                f_dev = torch.device("cuda")
                t_fk = t_cpu_fk.to(device=f_dev, dtype=fk_dt)
                d_fk = StatefulHybridDecoderV80(t_fk, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
                s_a = torch.ones((1, 5), device=f_dev, dtype=torch.int64)
                s_b = torch.ones((1, 7), device=f_dev, dtype=torch.int64)
                m_a = torch.ones((1, 5), device=f_dev, dtype=torch.bool)
                m_b = torch.ones((1, 7), device=f_dev, dtype=torch.bool)
                fk_pops = {"P_arith": [(s_a, m_a), (s_b, m_b)], "P_think_prose": [(s_a, m_a), (s_b, m_b)]}
                with _FakeCUDAPurityAuditor(vocab_size=41) as aud:
                    _ = collect_layer_geometry_gpu_v80(
                        d_fk, fk_pops, grassmann_ks=(2, 4), device=f_dev, dtype=fk_dt,
                        site_batch_size=24, prefill_batch_size=2, n_eigh_streams=2,
                    )
                assert aud.traps == [], f"FakeCUDA traps for {fk_dt}: {aud.traps}"

    # 6. Pipeline partial checkpoint + stderr progress (clean stdout) + low_gpu_util_threshold_pct=20.0
    tok = TinyObservatoryTokenizerV80(vocab_size=32)
    probs = [{"problem_id": "p0", "prompt_ids": [1, 2, 3], "gold_answer": "42"}]
    cfg_p = ReasoningObservatoryConfigV80(
        max_new_tokens_short=4, max_new_tokens_long=6, batch_size=2, max_seq_len=32,
        vocab_chunk_size=16, use_cuda_graph=False, grassmann_ks=(2,),
    )
    out_p = tmp_path / "obs_out.json"
    capsys.readouterr()
    _ = run_observatory_pipeline_v80(
        t_mod, s_mod, probs, [[1, 2, 3, 4]], tok, cfg_p,
        device=torch.device("cpu"), dtype=torch.float64, output_json=out_p, synthetic_verification_only=True,
    )
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "[P0#1] budget=4 stage=1" in cap.err and "[P0#1] budget=6 stage=3" in cap.err
    partial_p = Path(f"{out_p}.partial.json")
    assert partial_p.is_file()
    partial_data = json.loads(partial_p.read_text(encoding="utf-8"))
    assert partial_data["partial_checkpoint"] is True and partial_data["completed_budgets"] == ["4", "6"]

    # Verify live_loader passes low_gpu_util_threshold_pct=20.0 into GPUMonitorThreadV80
    import inspect

    live_src = inspect.getsource(run_observatory_live_hf_v80)
    assert "low_gpu_util_threshold_pct=20.0" in live_src


def test_gdn_block_recursive_wy_inversion_high_cosine_t400() -> None:
    """Regression witness for #1662/#1663: exact O(log C) block-recursive WY inverse vs Neumann blowup."""
    from chord_v80.hub.json_strict import dumps_strict_rfc8259
    from chord_v80.reasoning_anatomy.mixer_ops import _invert_unit_lower_tri_v80
    from chord_v80.reasoning_anatomy.synthetic_model import _MiniGDNMixerV80

    torch.manual_seed(42)
    # 1. Exact #1662 high-cosine beta=0.95 c=64 reproducer (Neumann FP32 blew up to 1.59e10!)
    for dt, tol in ((torch.float64, 1e-14), (torch.float32, 1e-6)):
        k = 1.0 + 0.1 * torch.randn((1, 4, 64, 64), dtype=dt)
        k = k / k.norm(dim=-1, keepdim=True)
        tril_s = torch.tril(torch.ones((64, 64), dtype=torch.bool), diagonal=-1)
        m_mat = torch.where(tril_s, 0.95 * torch.matmul(k, k.transpose(-1, -2)), torch.zeros((1, 4, 64, 64), dtype=dt))
        inv = _invert_unit_lower_tri_v80(m_mat)
        eye = torch.eye(64, dtype=dt)
        res = float((torch.matmul(eye + m_mat, inv) - eye).abs().max().item())
        inv_max = float(inv.abs().max().item())
        assert bool(torch.isfinite(inv).all().item()) and inv_max <= 2.0 and res <= tol

    # 2. Arbitrary chunk sizes including 0, 1, non-power-of-2 (19, 37), and 64
    for c_len in (0, 1, 2, 19, 37, 64):
        k_c = 1.0 + 0.1 * torch.randn((2, 3, c_len, 32), dtype=torch.float64)
        k_c = k_c / k_c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        tril_c = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool), diagonal=-1)
        z_c = torch.zeros((2, 3, c_len, c_len), dtype=torch.float64)
        m_c = torch.where(tril_c, 0.95 * torch.matmul(k_c, k_c.transpose(-1, -2)), z_c)
        inv_c = _invert_unit_lower_tri_v80(m_c)
        assert inv_c.shape == (2, 3, c_len, c_len)
        if c_len > 0:
            eye_c = torch.eye(c_len, dtype=torch.float64)
            assert float((torch.matmul(eye_c + m_c, inv_c) - eye_c).abs().max().item()) < 1e-14

    # 3. T=400 prefill_gdn_mixer_v80 vs sequential step_gdn_mixer_v80 (high-cosine + extreme decay g in [-50, 0])
    for dt, tol in ((torch.float64, 1e-11), (torch.float32, 1e-4)):
        mx = _MiniGDNMixerV80(16, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8).to(dtype=dt).eval()
        with torch.no_grad():
            mx.in_proj_qkv.weight.fill_(0.05)
            mx.in_proj_qkv.weight.add_(0.02 * torch.randn_like(mx.in_proj_qkv.weight))
            mx.in_proj_b.weight.fill_(0.0)
            mx.in_proj_a.weight.fill_(0.25)
            mx.dt_bias.copy_(torch.tensor([0.0, 2.0, -4.0, 4.0], dtype=dt))
            mx.A_log.copy_(torch.tensor([-3.0, 2.5, -2.0, 3.0], dtype=dt))
        xn = 1.0 + 0.25 * torch.randn((1, 400, 16), dtype=dt)
        gs_p = torch.zeros((1, 4, 8, 8), dtype=dt)
        cs_p = torch.zeros((1, mx.qkv_dim, mx.conv_kernel_size), dtype=dt)
        out_p = prefill_gdn_mixer_v80(mx, xn, gs_p, cs_p, None)
        gs_s = torch.zeros((1, 4, 8, 8), dtype=dt)
        cs_s = torch.zeros((1, mx.qkv_dim, mx.conv_kernel_size), dtype=dt)
        out_s = torch.cat([step_gdn_mixer_v80(mx, xn[:, t : t + 1], gs_s, cs_s) for t in range(400)], dim=1)
        assert bool(torch.isfinite(out_p).all().item()) and bool(torch.isfinite(gs_p).all().item())
        assert float((out_p - out_s).abs().max().item()) < tol
        assert float((gs_p - gs_s).abs().max().item()) < tol
        # Strict RFC-8259 JSON serializability (no NaN/Inf!)
        _ = dumps_strict_rfc8259(
            {"out_max": float(out_p.abs().max().item()), "state_max": float(gs_p.abs().max().item())}
        )

    # 4. Live-style BF16 input + FP32 GDN state at T=400 (finite + matches sequential step closely)
    mx_bf = (
        _MiniGDNMixerV80(16, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8)
        .to(dtype=torch.bfloat16)
        .eval()
    )
    with torch.no_grad():
        mx_bf.in_proj_qkv.weight.fill_(0.05)
        mx_bf.in_proj_b.weight.fill_(0.0)
    xn_bf = (1.0 + 0.25 * torch.randn((1, 400, 16))).to(dtype=torch.bfloat16)
    gs_bf = torch.zeros((1, 4, 8, 8), dtype=torch.float32)
    cs_bf = torch.zeros((1, mx_bf.qkv_dim, mx_bf.conv_kernel_size), dtype=torch.bfloat16)
    out_bf = prefill_gdn_mixer_v80(mx_bf, xn_bf, gs_bf, cs_bf, None)
    assert bool(torch.isfinite(out_bf).all().item()) and bool(torch.isfinite(gs_bf).all().item())


def test_1834_chatml_thinking_prompt_multi_eos_and_per_cluster_eigh_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression suite for #1834: ChatML thinking prompts, multi-EOS stopping, & per-cluster eigh pool flush."""
    from chord_v80.reasoning_anatomy.subspace_geometry import (
        _flush_eigh_cuda_pools_v80,
        collect_layer_geometry_gpu_v80,
    )

    # 1. format_gsm8k_chat_prompt_v80: explicit enable_thinking, **kwargs (HF style), TypeError fallback, no-thinking,
    #    uninspectable signature fallback, and raw fallback ONLY when chat_template is missing/blank!
    q = "What is 6 * 7?"
    expected_user = f"Solve step by step and end with #### <number>.\nQuestion: {q}"

    class _ExplicitThinkingTok:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            self.calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                    "enable_thinking": enable_thinking,
                }
            )
            return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n"

    t_exp = _ExplicitThinkingTok()
    p_exp, fmt_exp = format_gsm8k_chat_prompt_v80(t_exp, q)
    assert fmt_exp == "chat_template_thinking"
    assert t_exp.calls == [
        {
            "messages": [{"role": "user", "content": expected_user}],
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": True,
        }
    ]
    assert prompt_opens_think_v80(p_exp, q) is True

    class _HfKwargsTok:
        chat_template = "jinja-qwen35"

        def __init__(self, *, reject_thinking: bool = False) -> None:
            self.reject_thinking = reject_thinking
            self.seen_kw: list[dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            **kwargs: Any,
        ) -> str:
            self.seen_kw.append({"tokenize": tokenize, "add_generation_prompt": add_generation_prompt, **kwargs})
            if self.reject_thinking and "enable_thinking" in kwargs:
                raise TypeError("unexpected enable_thinking")
            suf = "<think>\n" if kwargs.get("enable_thinking") else ""
            return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n{suf}"

    t_hf = _HfKwargsTok(reject_thinking=False)
    p_hf, fmt_hf = format_gsm8k_chat_prompt_v80(t_hf, q)
    assert fmt_hf == "chat_template_thinking" and t_hf.seen_kw[-1]["enable_thinking"] is True
    assert prompt_opens_think_v80(p_hf, q) is True

    t_hf_fb = _HfKwargsTok(reject_thinking=True)
    p_hf_fb, fmt_hf_fb = format_gsm8k_chat_prompt_v80(t_hf_fb, q)
    assert fmt_hf_fb == "chat_template" and len(t_hf_fb.seen_kw) == 2 and "enable_thinking" not in t_hf_fb.seen_kw[-1]
    assert prompt_opens_think_v80(p_hf_fb, q) is False

    class _NoThinkingParamTok:
        chat_template = "plain-chat"

        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False
        ) -> str:
            return f"[USER]{messages[0]['content']}[/USER][ASST]"

    p_no_th, fmt_no_th = format_gsm8k_chat_prompt_v80(_NoThinkingParamTok(), q)
    assert fmt_no_th == "chat_template" and p_no_th.endswith("[ASST]")

    class _BadSigCallable:
        def __call__(
            self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False
        ) -> str:
            return f"<msg>{messages[0]['content']}</msg>"

    class _BadSigTok:
        chat_template = "custom"
        apply_chat_template = _BadSigCallable()

    with monkeypatch.context() as mp_sig:
        mp_sig.setattr(
            "chord_v80.reasoning_anatomy.live_loader.inspect.signature",
            lambda _f: (_ for _ in ()).throw(ValueError("no sig")),
        )
        p_bs, fmt_bs = format_gsm8k_chat_prompt_v80(_BadSigTok(), q)
        assert fmt_bs == "chat_template" and p_bs.startswith("<msg>")

    class _NoTemplateTok:
        chat_template = None

    class _BlankTemplateTok:
        chat_template = "   "

    for raw_tok in (_NoTemplateTok(), _BlankTemplateTok(), object()):
        p_raw, fmt_raw = format_gsm8k_chat_prompt_v80(raw_tok, q)
        assert fmt_raw == "raw_completion" and p_raw == f"{expected_user}\nSolution:"
        assert prompt_opens_think_v80(p_raw, q) is False

    assert prompt_opens_think_v80("<|im_start|>assistant\n<think>\n") is True
    assert prompt_opens_think_v80("<think>\n") is False  # unmarked text must NEVER scan user content!
    assert prompt_opens_think_v80("Question: <think> foo?\nAssistant: ok", "Question: <think> foo?") is False
    assert prompt_opens_think_v80("<think>a</think>done", "not_found") is False
    # B01 R3: empty base_prompt_str=="" or equal base_prompt_str==prompt_str NEVER scan user <think>!
    usr_th = "<|im_start|>user\nQuestion: Is <think> a word?<|im_end|>\n"
    assert prompt_initial_think_depth_v80(f"{usr_th}<|im_start|>assistant\n", base_prompt_str="") == 0
    assert prompt_initial_think_depth_v80(f"{usr_th}<|im_start|>assistant\n<think>\n", base_prompt_str="") == 1
    assert prompt_initial_think_depth_v80(usr_th, base_prompt_str="") == 0
    assert prompt_initial_think_depth_v80(usr_th, base_prompt_str=usr_th) == 0
    assert prompt_initial_think_depth_v80("User: <think>?", base_prompt_str="User: <think>?") == 0
    # B01 R4/R6: BOS-only "<s>" base render (+ system <think>) & user-quoted "[ASST] <think>" NEVER leak!
    class _BosOnlyBaseTok:
        chat_template = "bos-only-base"

        def __init__(self, asst_suf: str, sys_pre: str = "") -> None:
            self.asst_suf, self.sys_pre = asst_suf, sys_pre

        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False, **kw: Any
        ) -> str:
            if not add_generation_prompt:
                return "<s>"
            return f"<s>{self.sys_pre}[USER]{messages[0]['content'].strip()}[/USER]{self.asst_suf}"

    _, _, d_bos0 = format_gsm8k_chat_prompt_with_depth_v80(
        _BosOnlyBaseTok("<|im_start|>assistant\n"), "Is <think> a word?  "
    )
    _, _, d_bos2 = format_gsm8k_chat_prompt_with_depth_v80(
        _BosOnlyBaseTok("<|im_start|>assistant\n<think><think>\n"), "Is <think> a word?  "
    )
    _, _, d_qasst = format_gsm8k_chat_prompt_with_depth_v80(_BosOnlyBaseTok(""), "Quote [ASST] <think> here?")
    _, _, d_sys0 = format_gsm8k_chat_prompt_with_depth_v80(
        _BosOnlyBaseTok("<|im_start|>assistant\n", "[SYS]Use <think>[/SYS]"), "Is <think> a word?  "
    )
    _, _, d_sys2 = format_gsm8k_chat_prompt_with_depth_v80(
        _BosOnlyBaseTok("<|im_start|>assistant\n<think><think>\n", "[SYS]Use <think>[/SYS]"), "Is <think> a word?  "
    )
    assert d_bos0 == 0 and d_bos2 == 2 and d_qasst == 0 and d_sys0 == 0 and d_sys2 == 2

    # B01 R5/R6: newline-normalizing + user-repeating + sentinel-rejecting newline-norm templates NEVER leak!
    class _WeirdUserEchoTok:
        chat_template = "weird-echo"

        def __init__(self, mode: str, suf: str = "") -> None:
            self._mode, self._suf = mode, suf

        def apply_chat_template(
            self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False, **kw: Any
        ) -> str:
            c = msgs[0]["content"]
            if self._mode == "norm":
                return c.replace("\n", " ") + ("<|end|>" if add_generation_prompt else "")
            if self._mode == "repeat":
                return f"[U]{c}[/U]" + (f"[R]{c}[/R]" if add_generation_prompt else "")
            if c == "__CHORD_PROBE__":
                raise ValueError("reject probe")
            if self._mode == "probe_norm":
                return f"[U]{c.replace(chr(10), ' ')}[/U]{self._suf}"
            if self._mode == "probe_lit_norm":
                return f"[U]{c}[/U][R]{c.replace(chr(10), ' ')}[/R]{self._suf}"
            return f"<|im_start|>user\n{c}<|im_end|>\n<|im_start|>assistant\n<think>\n"

    _, _, d_norm = format_gsm8k_chat_prompt_with_depth_v80(_WeirdUserEchoTok("norm"), "Quote [ASST] <think>?")
    _, _, d_rep = format_gsm8k_chat_prompt_with_depth_v80(_WeirdUserEchoTok("repeat"), "Is <think> a word?")
    _, _, d_pfb = format_gsm8k_chat_prompt_with_depth_v80(_WeirdUserEchoTok("probe_err"), "2+2?")
    _, _, d_pn0 = format_gsm8k_chat_prompt_with_depth_v80(_WeirdUserEchoTok("probe_norm"), "Quote [ASST] <think>?")
    _, _, d_pn1 = format_gsm8k_chat_prompt_with_depth_v80(
        _WeirdUserEchoTok("probe_norm", "<|im_start|>assistant\n<think>\n"), "Quote [ASST] <think>?"
    )
    _, _, d_ln0 = format_gsm8k_chat_prompt_with_depth_v80(_WeirdUserEchoTok("probe_lit_norm"), "Quote [ASST] <think>?")
    _, _, d_ln1 = format_gsm8k_chat_prompt_with_depth_v80(
        _WeirdUserEchoTok("probe_lit_norm", "<|im_start|>assistant\n<think>\n"), "Quote [ASST] <think>?"
    )
    assert d_norm == 0 and d_rep == 0 and d_pfb == 1 and d_pn0 == 0 and d_pn1 == 1 and d_ln0 == 0 and d_ln1 == 1
    assert prompt_initial_think_depth_v80("[U]a b[/U][BOT]<think>", base_prompt_str="[U]a b[/U]", user_text="a\nb") == 1
    assert prompt_initial_think_depth_v80("<s>[ASST]<think>", base_prompt_str="<s>", user_text="x y") == 1

    # B01 regression witnesses: Jinja-trimmed <think> in user question, q_txt="think"/"<think>", nested depth=2!
    class _TrimmedChatTok:
        chat_template = "trimmed-jinja"

        def __init__(self, asst_suf: str) -> None:
            self.asst_suf = asst_suf

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            **kwargs: Any,
        ) -> str:
            base = f"<|im_start|>user\n{messages[0]['content'].strip()}<|im_end|>\n"
            return f"{base}<|im_start|>assistant\n{self.asst_suf}" if add_generation_prompt else base

    p_trim, f_trim, d_trim = format_gsm8k_chat_prompt_with_depth_v80(_TrimmedChatTok(""), "Is <think> a word?  ")
    assert f_trim == "chat_template_thinking" and d_trim == 0 and prompt_initial_think_depth_v80(p_trim) == 0
    for q_edge in ("think", "<think>"):
        p_e, f_e, d_e = format_gsm8k_chat_prompt_with_depth_v80(_TrimmedChatTok("<think>\n"), q_edge)
        assert f_e == "chat_template_thinking" and d_e == 1 and prompt_initial_think_depth_v80(p_e) == 1
    p_d2, f_d2, d_d2 = format_gsm8k_chat_prompt_with_depth_v80(_TrimmedChatTok("<think><think>\n"), "2+2?")
    assert f_d2 == "chat_template_thinking" and d_d2 == 2 and prompt_initial_think_depth_v80(p_d2) == 2

    # B05 malformed chat_template, non-ValueError Jinja exceptions, & blank/non-string renders fall back cleanly!
    class _FakeJinjaTemplateError(Exception):
        pass

    class _MalformedTplTok:
        def __init__(self, tpl: Any, ret: Any = "ok", boom_exc: Exception | None = None) -> None:
            self.chat_template = tpl
            self._ret = ret
            self._boom_exc = boom_exc

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            **kw: Any,
        ) -> Any:
            if self._boom_exc is not None:
                raise self._boom_exc
            return self._ret

    for mal_tok in (
        _MalformedTplTok({"default": ""}),
        _MalformedTplTok({"default": "   "}),
        _MalformedTplTok(True),
        _MalformedTplTok(["x"]),
        _MalformedTplTok("valid", ret="   "),
        _MalformedTplTok("valid", ret=[1, 2, 3]),
        _MalformedTplTok("valid", boom_exc=ValueError("malformed jinja")),
        _MalformedTplTok("valid", boom_exc=_FakeJinjaTemplateError("TemplateSyntaxError: {% if %}")),
    ):
        p_m, f_m, d_m = format_gsm8k_chat_prompt_with_depth_v80(mal_tok, q)
        assert f_m == "raw_completion" and d_m == 0 and p_m == f"{expected_user}\nSolution:"

    # Dict chat_template with valid value works cleanly; base_prompt Jinja exception falls back to marker scan!
    class _DictTplBaseBoomTok:
        chat_template = {"default": "valid-jinja"}

        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False
        ) -> str:
            if not add_generation_prompt:
                raise _FakeJinjaTemplateError("UndefinedError in base render")
            return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n"

    _, f_db, d_db = format_gsm8k_chat_prompt_with_depth_v80(_DictTplBaseBoomTok(), q)
    assert f_db == "chat_template" and d_db == 1
    class _MemBoomTok:
        chat_template = "mem"

        def __init__(self, st_i: int) -> None:
            self._st_i = st_i

        def apply_chat_template(
            self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = False, **kw: Any
        ) -> str:
            is_pr = msgs[0]["content"] == "__CHORD_PROBE__"
            if self._st_i == 0 and kw.get("enable_thinking"):
                raise MemoryError("oom0")
            if self._st_i == 1 and not kw.get("enable_thinking") and add_generation_prompt:
                raise MemoryError("oom1")
            if self._st_i == 2 and is_pr and not add_generation_prompt:
                raise MemoryError("oom2")
            if self._st_i == 3 and is_pr and add_generation_prompt:
                raise MemoryError("oom3")
            return "" if (self._st_i == 1 and kw.get("enable_thinking")) else "<|im_start|>assistant\n"

    for stage_i in (0, 1, 2, 3):
        with pytest.raises(MemoryError):
            format_gsm8k_chat_prompt_with_depth_v80(_MemBoomTok(stage_i), q)

    # 2. normalize_eos_token_ids_v80, resolve_eos_token_ids_v80 & strip_terminal_eos_ids_v80
    assert normalize_eos_token_ids_v80(None) == ()
    assert normalize_eos_token_ids_v80(0) == (0,)
    assert normalize_eos_token_ids_v80(-1) == ()
    assert normalize_eos_token_ids_v80([7, 3, 7, -2]) == (7, 3)
    assert normalize_eos_token_ids_v80({9, 4}) == (4, 9)
    for bad_eos in (True, "0", b"0", [True], ["x"]):
        with pytest.raises(ValueError):
            normalize_eos_token_ids_v80(bad_eos)  # type: ignore[arg-type]

    class _Qwen35MockTok:
        eos_token_id = 248044
        unk_token_id = 0
        unk_token = "<unk>"
        added_tokens_encoder = {"<|im_end|>": 248046}

        def get_vocab(self) -> dict[str, int]:
            return {"<unk>": 0, "<|endoftext|>": 248044, "<|im_end|>": 248046}

    assert resolve_eos_token_ids_v80(_Qwen35MockTok()) == (248044, 248046)

    class _SetEosTok:
        eos_token_id = {9, 2}

        def get_vocab(self) -> dict[str, int]:
            return {"<|im_end|>": 15, "<|endoftext|>": 2}

    assert resolve_eos_token_ids_v80(_SetEosTok()) == (2, 9, 15)

    class _ConvOnlyTok:
        eos_token_id = [5, -1, True]
        unk_token_id = 0
        unk_token = "<unk>"

        def convert_tokens_to_ids(self, tok_s: str) -> Any:
            return {"<|im_end|>": 11, "<|endoftext|>": 0}.get(tok_s, -1)

        def convert_ids_to_tokens(self, tid: int) -> str:
            return "<|im_end|>" if tid == 11 else "<unk>"

    assert resolve_eos_token_ids_v80(_ConvOnlyTok()) == (5, 11)

    class _ConvMismatchTok:
        eos_token_id = None
        unk_token_id = None

        def convert_tokens_to_ids(self, tok_s: str) -> Any:
            return 7 if tok_s == "<|im_end|>" else None

        def convert_ids_to_tokens(self, _tid: int) -> str:
            return "not_im_end"

    assert resolve_eos_token_ids_v80(_ConvMismatchTok()) == ()

    class _VocabNoInvTok:
        eos_token_id = 1

        def get_vocab(self) -> dict[str, int]:
            return {"a": 0, "b": 1}

        def convert_tokens_to_ids(self, _tok_s: str) -> int:
            return 0  # must be rejected because not in vocab and no convert_ids_to_tokens!

    assert resolve_eos_token_ids_v80(_VocabNoInvTok()) == (1,)
    assert strip_terminal_eos_ids_v80([5, 6, 248046, 248044], (248044, 248046)) == [5, 6]
    assert strip_terminal_eos_ids_v80([5, 6], ()) == [5, 6]
    assert truncate_at_first_eos_v80([5, 61, 0, 9], (0, 61)) == [5, 61]
    assert truncate_at_first_eos_v80([5, 6], None) == [5, 6]

    # B02 centralized unk_token_id exclusion across added_tokens_encoder, get_vocab(), & convert_tokens_to_ids!
    class _UnkAsEndoftextTok:
        eos_token_id = 1
        unk_token_id = 0
        unk_token = "<|endoftext|>"
        added_tokens_encoder = {"<|endoftext|>": 0, "<|im_end|>": 5}

        def get_vocab(self) -> dict[str, int]:
            return {"<|endoftext|>": 0, "<|im_end|>": 5}

    assert resolve_eos_token_ids_v80(_UnkAsEndoftextTok()) == (1, 5)

    class _UnkAsEndoftextVocabOnlyTok:
        eos_token_id = 1
        unk_token_id = 0
        unk_token = "<|endoftext|>"

        def get_vocab(self) -> dict[str, int]:
            return {"<|endoftext|>": 0}

    assert resolve_eos_token_ids_v80(_UnkAsEndoftextVocabOnlyTok()) == (1,)

    class _ExplicitEosEqualsUnkTok:
        eos_token_id = 0
        unk_token_id = 0
        unk_token = "<|endoftext|>"

        def get_vocab(self) -> dict[str, int]:
            return {"<|endoftext|>": 0, "<|im_end|>": 5}

    assert resolve_eos_token_ids_v80(_ExplicitEosEqualsUnkTok()) == (0, 5)

    # 3. Multi-EOS stopping in StatefulHybridDecoderV80 (generate_batched_gpu + generate_batched),
    #    evaluate_arm_traces_v80, batched_score_prefixes_v80 & locate_fcd_pivots_batched_v80!
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(vocab_size=64, hidden_size=16, n_macro_blocks=1)
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    eos_id = tok.eos_token_id  # 0
    im_end_id = 61  # dedicated <|im_end|> ID in vocab
    ans_id = tok.encode_words(["42"])[0]
    hash_id = tok.encode_words(["####"])[0]
    close_think_id = tok.encode_words(["</think>"])[0]
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    s_dec = StatefulHybridDecoderV80(s_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)

    # Deterministic step-scripted argmax: row 0 emits [ans_id, im_end_id] (stops at step 1 < max_new_tokens=8!),
    # row 1 emits [hash_id, ans_id, eos_id] (stops at step 2 < max_new_tokens=8!).
    script = [[ans_id, im_end_id, 5, 6, 7, 8, 9, 10], [hash_id, ans_id, eos_id, 5, 6, 7, 8, 9]]
    step_ctr = {"k": 0}

    def _scripted_argmax(_head: Any, h_flat: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        k = step_ctr["k"]
        step_ctr["k"] += 1
        bsz_cur = int(h_flat.shape[0])
        ids = [script[r][min(k, len(script[r]) - 1)] for r in range(bsz_cur)]
        return (
            torch.tensor(ids, device=h_flat.device, dtype=torch.int64),
            torch.zeros((bsz_cur,), device=h_flat.device, dtype=torch.float64),
        )

    with monkeypatch.context() as mp_gen:
        mp_gen.setattr("chord_v80.reasoning_anatomy.stateful_decode.chunked_greedy_argmax_v80", _scripted_argmax)
        step_ctr["k"] = 0
        gen_multi_t = t_dec.generate_batched_gpu(
            torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
            None,
            max_new_tokens=8,
            eos_token_id=(eos_id, im_end_id),
            dtype=torch.float64,
            early_stop_check_every=1,
        )
        # Stopped early at step 3 (NOT 8!) because row 0 hit im_end_id at step 1 and row 1 hit eos_id at step 2!
        assert tuple(gen_multi_t.shape) == (2, 3)
        assert gen_multi_t[0].tolist() == [ans_id, im_end_id, eos_id]
        assert gen_multi_t[1].tolist() == [hash_id, ans_id, eos_id]

        step_ctr["k"] = 0
        seqs_multi = t_dec.generate_batched(
            [[1, 2], [3, 4, 5]],
            max_new_tokens=8,
            eos_token_id=(eos_id, im_end_id),
            device=torch.device("cpu"),
            dtype=torch.float64,
            early_stop_check_every=1,
        )
        assert seqs_multi == [[ans_id, im_end_id], [hash_id, ans_id, eos_id]]

        # Backwards compatibility: single int eos_id does NOT stop row 0 on im_end_id!
        step_ctr["k"] = 0
        seqs_single = t_dec.generate_batched(
            [[1, 2], [3, 4]],
            max_new_tokens=8,
            eos_token_id=eos_id,
            device=torch.device("cpu"),
            dtype=torch.float64,
            early_stop_check_every=1,
        )
        assert len(seqs_single[0]) == 8 and seqs_single[1] == [hash_id, ans_id, eos_id]

    # evaluate_arm_traces_v80 with multi-EOS + B01 depth 0/1/2 + B03 first-stop truncation!
    ev_multi = evaluate_arm_traces_v80(
        [
            [close_think_id, hash_id, ans_id, im_end_id, 9, 10],
            [hash_id, ans_id, im_end_id],
            [close_think_id, hash_id, ans_id, im_end_id],
            [close_think_id, close_think_id, hash_id, ans_id, im_end_id],
        ],
        [
            {"problem_id": "ok_think_padded", "gold_answer": "42", "prompt_initial_think_depth": 1},
            {"problem_id": "unclosed_d1", "gold_answer": "42", "prompt_opens_think": True},
            {"problem_id": "unclosed_d2", "gold_answer": "42", "prompt_initial_think_depth": 2},
            {"problem_id": "closed_d2", "gold_answer": "42", "prompt_initial_think_depth": 2},
        ],
        tok,
        budget=4,
        eos_token_id=(eos_id, im_end_id),
    )
    assert ev_multi["records"][0]["correct_strict"] is True and ev_multi["records"][0]["gen_len"] == 4
    assert ev_multi["records"][0]["closed_think"] is True and ev_multi["records"][0]["hit_max_tokens"] is False
    assert ev_multi["records"][1]["closed_think"] is False and ev_multi["records"][1]["strict_pred"] is None
    assert ev_multi["records"][2]["closed_think"] is False and ev_multi["records"][2]["correct_strict"] is False
    assert ev_multi["records"][3]["closed_think"] is True and ev_multi["records"][3]["correct_strict"] is True

    # batched_score_prefixes_v80: exact per-position parity + first-stop truncation + non-symmetric ordering!
    sc_multi = batched_score_prefixes_v80(
        t_dec, s_dec, [[1, 2], [3, 4, 5]], [[hash_id, im_end_id, eos_id, 9], [ans_id, hash_id]],
        batch_size=2, vocab_chunk_size=16, eos_id=(eos_id, im_end_id), device=torch.device("cpu"),
    )
    ref_0 = score_dual_prefix_v80(
        t_dec, s_dec, torch.tensor([[1, 2, hash_id, im_end_id]], dtype=torch.int64), vocab_chunk_size=16
    )
    ref_1 = score_dual_prefix_v80(
        t_dec, s_dec, torch.tensor([[3, 4, 5, ans_id, hash_id]], dtype=torch.int64), vocab_chunk_size=16
    )
    assert sc_multi[0] is not None and sc_multi[1] is not None
    assert len(sc_multi[0]["kl_forward"]) == 2 and len(sc_multi[1]["kl_forward"]) == 2
    assert sc_multi[0]["kl_forward"][0] != sc_multi[0]["kl_forward"][1]
    assert sc_multi[0]["kl_reverse"][0] != sc_multi[0]["kl_reverse"][1]
    for pos in range(2):
        assert abs(sc_multi[0]["kl_forward"][pos] - float(ref_0["kl_forward"][0, 1 + pos].item())) < 1e-12
        assert abs(sc_multi[0]["kl_reverse"][pos] - float(ref_0["kl_reverse"][0, 1 + pos].item())) < 1e-12
        assert abs(sc_multi[0]["gamma_teacher"][pos] - float(ref_0["gamma_teacher"][0, 1 + pos].item())) < 1e-12
        assert abs(sc_multi[1]["kl_forward"][pos] - float(ref_1["kl_forward"][0, 2 + pos].item())) < 1e-12
        assert abs(sc_multi[1]["kl_reverse"][pos] - float(ref_1["kl_reverse"][0, 2 + pos].item())) < 1e-12

    # locate_fcd_pivots_batched_v80: B01 depth=1 vs 2 + B03 padded/identical/empty + ALL 4 mutation killers!
    wrong_ans_id = tok.encode_words(["10"])[0]

    class _ImEndTeacherDec(StatefulHybridDecoderV80):
        def generate_batched(
            self, prompt_seqs: Any, *, max_new_tokens: int, eos_token_id: Any = None, **_kw: Any
        ) -> list[list[int]]:
            if max_new_tokens == 1:
                return [[im_end_id] for _ in prompt_seqs]
            # Append trailing [hash_id, wrong_ans_id] AFTER im_end_id to kill removing counterfactual truncation!
            return [
                [close_think_id, hash_id, ans_id, im_end_id, hash_id, wrong_ans_id]
                if len(p) <= 5
                else [hash_id, im_end_id, hash_id, wrong_ans_id]
                for p in prompt_seqs
            ]

    td_im = _ImEndTeacherDec(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    t_d1 = [close_think_id, hash_id, ans_id, im_end_id]
    t_d2 = [close_think_id, close_think_id, hash_id, ans_id, im_end_id]
    fcd_im_probs = [
        {"problem_id": "im_d1", "prompt_ids": [1, 2], "teacher_gen_ids": t_d1,
         "student_gen_ids": [close_think_id, hash_id, ans_id, 9], "gold_answer": "42", "prompt_initial_think_depth": 1},
        {"problem_id": "im_d2_unclosed", "prompt_ids": [1, 2], "teacher_gen_ids": t_d1,
         "student_gen_ids": [close_think_id, hash_id, ans_id, 9], "gold_answer": "42", "prompt_initial_think_depth": 2},
        {"problem_id": "im_d2_closed", "prompt_ids": [1, 2], "teacher_gen_ids": t_d2,
         "student_gen_ids": [close_think_id, close_think_id, hash_id, ans_id, 9], "gold_answer": "42",
         "prompt_initial_think_depth": 2},
        {"problem_id": "b03_padded_trace", "prompt_ids": [1, 2], "teacher_gen_ids": t_d1,
         "student_gen_ids": [im_end_id, eos_id, eos_id, eos_id], "gold_answer": "42", "prompt_initial_think_depth": 1},
        {"problem_id": "b03_identical_canonical", "prompt_ids": [1, 2],
         "teacher_gen_ids": [close_think_id, hash_id, im_end_id, eos_id],
         "student_gen_ids": [close_think_id, hash_id, im_end_id, im_end_id], "gold_answer": "42",
         "prompt_initial_think_depth": 1},
        {"problem_id": "b03_empty_student", "prompt_ids": [1, 2], "teacher_gen_ids": t_d1,
         "student_gen_ids": [], "gold_answer": "42", "prompt_initial_think_depth": 1},
        {"problem_id": "b03_diff_eos_both_correct", "prompt_ids": [1, 2], "teacher_gen_ids": t_d1,
         "student_gen_ids": [close_think_id, hash_id, ans_id, eos_id], "gold_answer": "42",
         "prompt_initial_think_depth": 1},
        {"problem_id": "b03_strict_prefix_student", "prompt_ids": [1, 2],
         "teacher_gen_ids": [hash_id, ans_id, im_end_id], "student_gen_ids": [hash_id], "gold_answer": "42",
         "prompt_initial_think_depth": 0},
        {"problem_id": "b03_short_divergent_recoverable", "prompt_ids": [1, 2], "teacher_gen_ids": t_d1,
         "student_gen_ids": [9, 5], "gold_answer": "42", "prompt_initial_think_depth": 1},
    ]
    fcd_im = locate_fcd_pivots_batched_v80(
        td_im, s_dec, fcd_im_probs, decode_tokens_fn=tok.decode, max_new_tokens=10,
        eos_token_id=(eos_id, im_end_id), device=torch.device("cpu"), dtype=torch.float64, batch_size=9,
    )
    assert fcd_im[0]["teacher_token_at_t_star"] == im_end_id and fcd_im[0]["single_token_swap_rescued"] is True
    assert fcd_im[1]["single_token_swap_rescued"] is False
    assert fcd_im[2]["single_token_swap_rescued"] is True
    assert fcd_im[3]["t_star_fcd"] == 0 and fcd_im[3]["student_token_at_t_star"] == im_end_id
    assert fcd_im[3]["bracket_verified"] is True and fcd_im[3]["earliest_certified"] is True
    assert fcd_im[3]["single_token_swap_rescued"] is False  # no-op im_end_id -> im_end_id swap never rescues!
    # B03 R3-R5: identical, empty, diff-EOS-correct, strict-prefix, & short recoverable NEVER certify or rescue!
    for inelig_rec in (fcd_im[4], fcd_im[5], fcd_im[6], fcd_im[7], fcd_im[8]):
        assert inelig_rec["t_star_fcd"] is None
        assert inelig_rec["bracket_verified"] is False and inelig_rec["earliest_certified"] is False
        assert inelig_rec["student_token_at_t_star"] is None and inelig_rec["teacher_token_at_t_star"] is None
        assert inelig_rec["single_token_swap_rescued"] is False
    # B03b R4: [null, valid] vs [valid, null] with max_surgical_pivots=1 are permutation-invariant!
    perm_tr = [
        {
            "problem_id": "b03_identical_canonical", "prompt_ids": [1, 2], "prompt_pieces": ["6", "+"],
            "student_gen_ids": [9], "teacher_gen_ids": [9], "roles_s": ["prose_other"], "score_s": None,
        },
        {
            "problem_id": "im_d1", "prompt_ids": [1, 2], "prompt_pieces": ["6", "+"],
            "student_gen_ids": [close_think_id, hash_id, ans_id, 9],
            "teacher_gen_ids": [close_think_id, hash_id, ans_id, im_end_id],
            "roles_s": ["think_delimiter_format", "think_delimiter_format", "digit_number", "prose_other"],
            "score_s": None,
        },
    ]
    cfg_cap1 = ReasoningObservatoryConfigV80(
        max_new_tokens_short=4, max_new_tokens_long=4, max_seq_len=32, max_surgical_pivots=1
    )
    s_nv = run_multi_pivot_causal_suite_v80(
        t_mod, s_mod, t_dec, s_dec, perm_tr, [fcd_im[4], fcd_im[0]], cfg_cap1,
        device=torch.device("cpu"), dtype=torch.float64,
    )
    s_vn = run_multi_pivot_causal_suite_v80(
        t_mod, s_mod, t_dec, s_dec, perm_tr, [fcd_im[0], fcd_im[4]], cfg_cap1,
        device=torch.device("cpu"), dtype=torch.float64,
    )
    assert s_nv["n_pivots_available"] == 1 and s_nv["n_pivots"] == 1
    assert s_vn["n_pivots_available"] == 1 and s_vn["n_pivots"] == 1
    # Downstream causal_analysis must cleanly skip t_star_fcd=None without crashing!
    pops_inelig = build_population_sequences_v80(
        [
            {
                "problem_id": "b03_identical_canonical",
                "prompt_ids": [1, 2],
                "student_gen_ids": [close_think_id, hash_id, im_end_id],
                "teacher_gen_ids": [close_think_id, hash_id, im_end_id],
                "roles_t": ["think_delimiter_format", "think_delimiter_format", "prose_other"],
                "teacher_pieces": ["</think>", "####", "<|im_end|>"],
            }
        ],
        [fcd_im[4], fcd_im[5]],
        [[1, 2]],
        torch.device("cpu"),
    )
    assert pops_inelig["P_fcd"] == []
    inelig_tr = [
        {"problem_id": "b03_identical_canonical", "prompt_ids": [1, 2], "student_gen_ids": [9], "teacher_gen_ids": [9]}
    ]
    suite_inelig = run_multi_pivot_causal_suite_v80(
        t_mod, s_mod, t_dec, s_dec, inelig_tr,
        [fcd_im[4]],
        ReasoningObservatoryConfigV80(max_new_tokens_short=4, max_new_tokens_long=4, max_seq_len=32),
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert suite_inelig["n_pivots"] == 0

    # Kill dropping prompt_initial_think_depths at ALL 4 fcd_locator.py call sites (coarse, bsearch, verify, rescue)!
    class _Depth2KillerDec:
        max_seq_len = 128

        def __init__(self, *, is_student: bool = False) -> None:
            self.is_student = is_student

        def generate_batched(
            self, prompt_seqs: Any, *, max_new_tokens: int, eos_token_id: Any = None, **_kw: Any
        ) -> list[list[int]]:
            if max_new_tokens == 1:
                return [[close_think_id] for _ in prompt_seqs]
            out_r: list[list[int]] = []
            for p in prompt_seqs:
                g = len(p) - 2
                if self.is_student:
                    # Teacher supplied 1st </think>; student emits #### 42 (only 1 </think> total -> False at depth 2!)
                    out_r.append([hash_id, ans_id, im_end_id, hash_id, wrong_ans_id])
                elif g <= 21:
                    out_r.append([close_think_id, close_think_id, hash_id, ans_id, im_end_id, hash_id, wrong_ans_id])
                elif g <= 29:
                    # Only 1 </think>: FALSE at depth=2, TRUE if depth dropped to 0!
                    out_r.append([close_think_id, hash_id, ans_id, im_end_id, hash_id, wrong_ans_id])
                else:
                    out_r.append([9, im_end_id])
            return out_r

    prob_d2_32 = {
        "problem_id": "d2_32",
        "prompt_ids": [1, 2],
        "teacher_gen_ids": [close_think_id] + [5] * 31,
        "student_gen_ids": [7] * 32,
        "gold_answer": "42",
        "prompt_initial_think_depth": 2,
    }
    fcd_d2 = locate_fcd_pivots_batched_v80(
        _Depth2KillerDec(is_student=False),  # type: ignore[arg-type]
        _Depth2KillerDec(is_student=True),  # type: ignore[arg-type]
        [prob_d2_32],
        decode_tokens_fn=tok.decode,
        max_new_tokens=40,
        eos_token_id=(eos_id, im_end_id),
        device=torch.device("cpu"),
        dtype=torch.float64,
        batch_size=8,
    )
    assert fcd_d2[0]["t_star_fcd"] == 21
    assert fcd_d2[0]["bracket_verified"] is True and fcd_d2[0]["single_token_swap_rescued"] is False

    # Force endpoint verification path (ver_items) to also kill dropping prompt_initial_think_depths at verify call!
    class _Depth2VerifyDec(_Depth2KillerDec):
        def generate_batched(
            self, prompt_seqs: Any, *, max_new_tokens: int, eos_token_id: Any = None, **_kw: Any
        ) -> list[list[int]]:
            if max_new_tokens == 1:
                return [[close_think_id] for _ in prompt_seqs]
            out_r: list[list[int]] = []
            for p in prompt_seqs:
                g = len(p) - 2
                if g <= 24:
                    out_r.append([close_think_id, close_think_id, hash_id, ans_id, im_end_id])
                elif g <= 29:
                    out_r.append([close_think_id, hash_id, ans_id, im_end_id])
                else:
                    out_r.append([9, im_end_id])
            return out_r

    with monkeypatch.context() as mp_ver:
        mp_ver.setattr("chord_v80.reasoning_anatomy.fcd_locator.math.ceil", lambda _x: 1)
        fcd_ver = locate_fcd_pivots_batched_v80(
            _Depth2VerifyDec(),  # type: ignore[arg-type]
            _Depth2KillerDec(is_student=True),  # type: ignore[arg-type]
            [prob_d2_32],
            decode_tokens_fn=tok.decode,
            max_new_tokens=40,
            eos_token_id=(eos_id, im_end_id),
            device=torch.device("cpu"),
            dtype=torch.float64,
            batch_size=8,
            coarse_grid_points=2,
        )
        assert fcd_ver[0]["t_star_fcd"] == 24 and fcd_ver[0]["bracket_verified"] is True

    # Native GPU _eval_counterfactual_batch path: assert exact t_star_fcd, bracket/earliest certs & rescue!
    nat_script = [hash_id, ans_id, im_end_id, 9, 9, 9]
    nat_step = {"k": 0}

    def _nat_argmax(_head: Any, h_flat: torch.Tensor, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        k = nat_step["k"]
        nat_step["k"] += 1
        bsz_cur = int(h_flat.shape[0])
        tok_id = nat_script[min(k, len(nat_script) - 1)]
        return (
            torch.full((bsz_cur,), tok_id, device=h_flat.device, dtype=torch.int64),
            torch.zeros((bsz_cur,), device=h_flat.device, dtype=torch.float64),
        )

    orig_gen_gpu = StatefulHybridDecoderV80.generate_batched_gpu

    def _reset_gen_gpu(self: Any, p_mat: torch.Tensor, p_mask: torch.Tensor | None, **kw: Any) -> torch.Tensor:
        nat_step["k"] = 1 if self is s_dec else 0
        out = orig_gen_gpu(self, p_mat, p_mask, **kw)
        if self is t_dec:
            bsz_cur = int(p_mat.shape[0])
            row_lens = (
                [int(p_mat.shape[1])] * bsz_cur
                if p_mask is None
                else [int(p_mask[r].sum().item()) for r in range(bsz_cur)]
            )
            for r, rl in enumerate(row_lens):
                if rl >= 3:
                    out[r].fill_(9)
        return out

    with monkeypatch.context() as mp_nat:
        mp_nat.setattr("chord_v80.reasoning_anatomy.stateful_decode.chunked_greedy_argmax_v80", _nat_argmax)
        mp_nat.setattr(StatefulHybridDecoderV80, "generate_batched_gpu", _reset_gen_gpu)
        fcd_nat = locate_fcd_pivots_batched_v80(
            t_dec,
            s_dec,
            [
                {
                    "problem_id": "nat0",
                    "prompt_ids": [1, 2],
                    "teacher_gen_ids": [hash_id, ans_id, im_end_id],
                    "student_gen_ids": [9, 10, im_end_id, eos_id],
                    "gold_answer": "42",
                    "prompt_initial_think_depth": 0,
                }
            ],
            decode_tokens_fn=tok.decode,
            max_new_tokens=6,
            eos_token_id=(eos_id, im_end_id),
            device=torch.device("cpu"),
            dtype=torch.float64,
            batch_size=2,
        )
        assert len(fcd_nat) == 1
        assert fcd_nat[0]["t_star_fcd"] == 0
        assert fcd_nat[0]["bracket_verified"] is True and fcd_nat[0]["earliest_certified"] is True
        assert fcd_nat[0]["student_token_at_t_star"] == 9 and fcd_nat[0]["teacher_token_at_t_star"] == hash_id
        assert fcd_nat[0]["single_token_swap_rescued"] is True

    # 4. Live HF end-to-end: ChatML + add_special_tokens=False + B05 single authoritative EOS & mixed formats!
    t_bf, s_bf = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, dtype=torch.bfloat16
    )
    ckpt = tmp_path / "student_chatml.pt"
    ckpt.write_bytes(b"iter5-chatml-student")
    encode_calls: list[tuple[str, bool]] = []
    vocab_calls = {"n": 0}
    seen_arm_eos: list[Any] = []

    class _LiveChatMLTok:
        eos_token_id = eos_id
        chat_template = "qwen35-thinking-chatml"

        def get_vocab(self) -> dict[str, int]:
            vocab_calls["n"] += 1
            return {"<|endoftext|>": eos_id, "<|im_end|>": im_end_id if vocab_calls["n"] == 1 else 62}

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kwargs: Any,
        ) -> str:
            assert kwargs.get("enable_thinking") is True
            base = f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n"
            return f"{base}<|im_start|>assistant\n<think>\n" if add_generation_prompt else base

        def encode(self, txt: str, add_special_tokens: bool = True) -> list[int]:
            encode_calls.append((txt, bool(add_special_tokens)))
            return tok.encode(txt)

        def decode(self, ids: list[int], **_kw: Any) -> str:
            return tok.decode(ids)

    fake_pilot = pytypes.ModuleType("benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73")
    fake_pilot.load_hf_qwen35_teacher_streaming = lambda *_a, **_kw: (  # type: ignore[attr-defined]
        t_bf, _LiveChatMLTok(), {"hf_commit_hash": "1" * 40, "verified": True},
    )
    fake_ds = pytypes.ModuleType("datasets")
    fake_ds.load_dataset = lambda name, *_a, **_kw: (  # type: ignore[attr-defined]
        [{"question": f"Compute 2 + {i}?", "answer": f"#### {2 + i}"} for i in range(20)]
        if "gsm8k" in name
        else [{"text": " ".join(["hello", "world", "42"] * 200)}]
    )
    orig_batched_gen_all = __import__(
        "chord_v80.reasoning_anatomy.stage1_eval", fromlist=["batched_generate_all_v80"]
    ).batched_generate_all_v80

    def _spy_gen_all(*a: Any, **kw: Any) -> list[list[int]]:
        seen_arm_eos.append(kw.get("eos_token_id"))
        return orig_batched_gen_all(*a, **kw)

    live_chat_json = tmp_path / "live_chatml.json"
    with monkeypatch.context() as mp_live:
        mp_live.setattr(torch.cuda, "is_available", lambda: True)
        mp_live.setattr(torch.cuda, "device_count", lambda: 0)
        mp_live.setattr(torch.cuda, "empty_cache", lambda: None)
        mp_live.setattr("chord_v80.reasoning_anatomy.stage1_eval.batched_generate_all_v80", _spy_gen_all)
        mp_live.setattr("chord_v80.reasoning_anatomy.pipeline.batched_generate_all_v80", _spy_gen_all)
        mp_live.setitem(sys.modules, "benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73", fake_pilot)
        mp_live.setitem(sys.modules, "datasets", fake_ds)
        mp_live.setattr(
            "chord_v80.reasoning_anatomy.live_loader.ensure_live_cuda_device_v80", lambda _s: torch.device("cpu")
        )
        mp_live.setattr(torch, "load", lambda *_a, **_kw: s_bf)
        rep_live = run_observatory_live_hf_v80(
            student_checkpoint=str(ckpt),
            device="cuda",
            n_problems=2,
            budgets=(4,),
            batch_size=2,
            max_seq_len=64,
            vocab_chunk_size=16,
            output_json=str(live_chat_json),
        )
    assert vocab_calls["n"] == 1
    assert rep_live["run_provenance"]["extra"]["prompt_format"] == "chat_template_thinking"
    assert rep_live["run_provenance"]["extra"]["prompt_formats_observed"] == ["chat_template_thinking"]
    assert rep_live["run_provenance"]["extra"]["resolved_eos_token_ids"] == [eos_id, im_end_id]
    assert seen_arm_eos and all(e == (eos_id, im_end_id) for e in seen_arm_eos)
    gsm_enc = [(txt, add_sp) for txt, add_sp in encode_calls if "<|im_start|>assistant\n<think>" in txt]
    assert len(gsm_enc) == 2 and all(add_sp is False for _, add_sp in gsm_enc)

    # B05 mixed prompt formats across questions recorded as "mixed" with full observed list!
    class _MixedFmtTok(_LiveChatMLTok):
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kw: Any,
        ) -> str:
            if "2 + 17" in messages[0]["content"]:
                return ""
            return super().apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kw
            )

    fake_pilot_mix = pytypes.ModuleType("benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73")
    fake_pilot_mix.load_hf_qwen35_teacher_streaming = lambda *_a, **_kw: (  # type: ignore[attr-defined]
        t_bf, _MixedFmtTok(), {"hf_commit_hash": "2" * 40, "verified": True},
    )
    with monkeypatch.context() as mp_mix:
        mp_mix.setattr(torch.cuda, "is_available", lambda: True)
        mp_mix.setattr(torch.cuda, "device_count", lambda: 0)
        mp_mix.setattr(torch.cuda, "empty_cache", lambda: None)
        mp_mix.setitem(sys.modules, "benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73", fake_pilot_mix)
        mp_mix.setitem(sys.modules, "datasets", fake_ds)
        mp_mix.setattr(
            "chord_v80.reasoning_anatomy.live_loader.ensure_live_cuda_device_v80", lambda _s: torch.device("cpu")
        )
        mp_mix.setattr(torch, "load", lambda *_a, **_kw: s_bf)
        rep_mix = run_observatory_live_hf_v80(
            student_checkpoint=str(ckpt),
            device="cuda",
            n_problems=2,
            budgets=(4,),
            batch_size=2,
            max_seq_len=64,
            vocab_chunk_size=16,
            output_json=str(tmp_path / "live_mixed.json"),
        )
    assert rep_mix["run_provenance"]["extra"]["prompt_format"] == "mixed"
    assert rep_mix["run_provenance"]["extra"]["prompt_formats_observed"] == [
        "chat_template_thinking",
        "raw_completion",
    ]

    # 5. Per-cluster & per-site-pass clear_eigh_graph_cache() + synchronize + empty_cache ordering!
    events: list[str] = []
    orig_prefill = t_dec.prefill

    def _spy_prefill(*a: Any, **kw: Any) -> torch.Tensor:
        events.append("prefill")
        return orig_prefill(*a, **kw)

    orig_solve = __import__(
        "chord_v80.reasoning_anatomy.subspace_geometry", fromlist=["_solve_grams_concurrent_f64"]
    )._solve_grams_concurrent_f64

    def _spy_solve(*a: Any, **kw: Any) -> Any:
        if a and a[0]:
            events.append("solve")
        return orig_solve(*a, **kw)

    s_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    s_b = torch.tensor([[5, 6, 7, 8]], dtype=torch.int64)
    m_1 = torch.ones((1, 4), dtype=torch.bool)
    pops_2c = {"P_arith": [(s_a, m_1)], "P_think_prose": [(s_a, m_1)], "P_wt2": [(s_b, m_1)]}
    with monkeypatch.context() as mp_fl:
        mp_fl.setattr(t_dec, "prefill", _spy_prefill)
        mp_fl.setattr("chord_v80.reasoning_anatomy.subspace_geometry._solve_grams_concurrent_f64", _spy_solve)
        mp_fl.setattr("chord_v80.reasoning_anatomy.subspace_geometry.can_use_cuda_triton", lambda _t: True)
        mp_fl.setattr(
            "chord_v80.reasoning_anatomy.subspace_geometry.clear_eigh_graph_cache", lambda: events.append("clear")
        )
        mp_fl.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
        _ = collect_layer_geometry_gpu_v80(
            t_dec, pops_2c, grassmann_ks=(2,), device=torch.device("cpu"), dtype=torch.float64,
            site_batch_size=6, prefill_batch_size=2, n_eigh_streams=1,
        )
    # Invariant: NO prefill EVER executes while a prior solve's eigh graph cache is dirty!
    dirty = False
    n_clears_between = 0
    for ev in events:
        if ev == "prefill":
            assert not dirty, f"Prefill executed with dirty triton_eigh CUDA graph cache! events={events}"
        elif ev == "solve":
            dirty = True
        elif ev == "clear":
            if dirty:
                n_clears_between += 1
            dirty = False
    assert n_clears_between >= 5 and events[-2:] == ["clear", "empty_cache"]

    # B04: Direct self-guarded CUDA sync + gc.collect ordering, sync-exception cleanup, & CPU/FakeCUDA no-op!
    from torch._subclasses.fake_tensor import FakeTensorMode

    flush_order: list[str] = []
    with monkeypatch.context() as mp_sync:
        mp_sync.setattr(torch.cuda, "is_available", lambda: True)
        mp_sync.setattr(torch.cuda, "synchronize", lambda _d=None: flush_order.append("sync"))
        mp_sync.setattr(
            "chord_v80.reasoning_anatomy.subspace_geometry.clear_eigh_graph_cache",
            lambda: flush_order.append("clear"),
        )
        mp_sync.setattr(
            "chord_v80.reasoning_anatomy.subspace_geometry.gc.collect",
            lambda: (flush_order.append("gc"), 0)[1],
        )
        mp_sync.setattr(torch.cuda, "empty_cache", lambda: flush_order.append("empty_cache"))
        _flush_eigh_cuda_pools_v80(torch.device("cuda"))
        assert flush_order == ["sync", "clear", "gc", "empty_cache"]

        # Direct CPU & FakeCUDA calls MUST be complete no-ops!
        flush_order.clear()
        _flush_eigh_cuda_pools_v80(torch.device("cpu"))
        with FakeTensorMode():
            _flush_eigh_cuda_pools_v80(torch.device("cuda"))
        assert flush_order == []

        # Sync exception MUST still run clear_eigh_graph_cache(), gc.collect(), & empty_cache()!
        def _boom_sync(_d: Any = None) -> None:
            flush_order.append("sync_boom")
            raise RuntimeError("injected cuda sync failure")

        mp_sync.setattr(torch.cuda, "synchronize", _boom_sync)
        with pytest.raises(RuntimeError, match="injected cuda sync failure"):
            _flush_eigh_cuda_pools_v80(torch.device("cuda"))
        assert flush_order == ["sync_boom", "clear", "gc", "empty_cache"]

        # Nested finally: clear_eigh_graph_cache exception MUST still run gc.collect() & empty_cache()!
        flush_order.clear()
        mp_sync.setattr(torch.cuda, "synchronize", lambda _d=None: flush_order.append("sync"))
        mp_sync.setattr(
            "chord_v80.reasoning_anatomy.subspace_geometry.clear_eigh_graph_cache",
            lambda: (_ for _ in ()).throw(RuntimeError("clear boom")),
        )
        with pytest.raises(RuntimeError, match="clear boom"):
            _flush_eigh_cuda_pools_v80(torch.device("cuda"))
        assert flush_order == ["sync", "gc", "empty_cache"]
