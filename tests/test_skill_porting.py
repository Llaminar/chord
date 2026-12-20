# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit tests for ``chord_v80.skill_porting`` core submodules."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import benchmarks.v7_0_transport.real_code_skill_porting_v73 as facade_v73
import pytest
import torch
import torch.nn as nn
from tests._skill_porting_selftest import (
    _build_synthetic_pair_tokenizers,
    _run_self_test,
    _run_smoke,
    _SyntheticCodeTokenizer,
)

from chord_v80.skill_porting import (
    RealCodePortConfigV73,
    _apply_sandbox_rlimits,
    _build_live_dataset_provenance,
    _device_orthonormalize_columns_jacobi,
    _device_top_r_right_directions,
    _extract_signature_header_only,
    _extract_unique_decoded_utf8_map,
    _format_mbpp_prompt,
    _normalize_mbpp_test_setup,
    _pack_token_batches,
    _select_endpoint_index_device,
    _select_live_cuda_dtype,
    _should_stop_mbpp_generation,
    _slice_code_prefixes,
    _slice_prose_prefixes,
    _tokenize_prompt_list,
    _tokenize_prompt_pair_aligned,
    _ur12_tolerance_for_dtype,
    build_shared_vocab_bijection_v73,
    capture_endpoint_layer_and_event_tensors_v73,
    chunked_greedy_next_token_v73,
    evaluate_full_vocab_ppl_v73,
    evaluate_mbpp_functional_v73,
    export_large_k_adapter_metrics_v73,
    export_stage1_ffn_report_v73,
    extract_python_completion_v73,
    fit_large_k_shared_code_adapter_v73,
    forward_backbone_hidden_v73,
    get_decoder_layers_v73,
    get_ffn_down_proj_v73,
    get_lm_head_weights_v73,
    graft_multilayer_ffn_protected_v73,
    greedy_decode_chunked_v73,
    load_v73_transport_deps,
    match_relative_layer_indices_v73,
    parse_and_validate_cli_v73,
    run_python_unittest_sandboxed_v73,
    run_real_code_port_pipeline_v73,
    summarize_problem_flips_v73,
    unwrap_causal_backbone_v73,
)

# ---------------------------------------------------------------------------
# 1. Config, dtype selection, UR12 tolerance, provenance
# ---------------------------------------------------------------------------


def test_config_validation_all_branches() -> None:
    cfg = RealCodePortConfigV73(k_shared_code_tokens=16, num_graft_layers=2, adapter_rank=4)
    cfg.validate(source_vocab_size=32, target_vocab_size=32, target_hidden_size=16, target_num_layers=4)

    bad_configs = [
        lambda: RealCodePortConfigV73(ffn_base_lambda_grid=()).validate(),
        lambda: RealCodePortConfigV73(ffn_alpha_grid=()).validate(),
        lambda: RealCodePortConfigV73(ffn_alpha_grid=(0.0,)).validate(),
        lambda: RealCodePortConfigV73(adapter_lambda_grid=()).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=8, adapter_rank=9).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=10, adapter_rank=4).validate(source_vocab_size=11),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=10, adapter_rank=4).validate(target_vocab_size=11),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=10, adapter_rank=8).validate(target_hidden_size=4),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=10, num_graft_layers=5, adapter_rank=4).validate(
            target_num_layers=4
        ),
    ]
    for fn in bad_configs:
        with pytest.raises(ValueError):
            fn()


def test_select_live_cuda_dtype_all_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _select_live_cuda_dtype(torch.device("cpu")) == torch.float32
    cuda_dev = torch.device("cuda:0")
    assert _select_live_cuda_dtype(cuda_dev, compute_capability=(7, 5)) == torch.float16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert _select_live_cuda_dtype(cuda_dev, compute_capability=(8, 9)) == torch.bfloat16

    def _legacy_bf16() -> bool:
        return True

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _legacy_bf16)
    assert _select_live_cuda_dtype(cuda_dev, compute_capability=(8, 0)) == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    assert _select_live_cuda_dtype(cuda_dev, compute_capability=(8, 0)) == torch.float16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", None)
    assert _select_live_cuda_dtype(cuda_dev, compute_capability=(8, 0)) == torch.float16

    monkeypatch.setattr(torch.cuda, "get_device_capability", None)
    assert _select_live_cuda_dtype(cuda_dev) == torch.float16

    def _raise_cap(_dev: Any) -> tuple[int, int]:
        raise RuntimeError("no cuda")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _raise_cap)
    assert _select_live_cuda_dtype(cuda_dev) == torch.float16

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 6))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert _select_live_cuda_dtype(cuda_dev) == torch.bfloat16


def test_ur12_tolerance_and_provenance() -> None:
    assert _ur12_tolerance_for_dtype(torch.float64, 0.5, None) == 1e-10
    assert _ur12_tolerance_for_dtype(torch.float32, float("nan"), 3.0) == 3e-6
    assert _ur12_tolerance_for_dtype(torch.bfloat16, 4.0, 2.0) == 4e-5
    assert _ur12_tolerance_for_dtype(torch.float16, 0.0, float("inf")) == 1e-5
    prov = _build_live_dataset_provenance(code_tokens=100, prose_tokens=200, code_docs=5, prose_docs=6)
    assert len(prov) == 2 and prov[0].domain == "code" and prov[1].domain == "prose"


# ---------------------------------------------------------------------------
# 2. Shared Vocabulary Bijection
# ---------------------------------------------------------------------------


def test_bijection_edge_cases() -> None:
    class _QuirkyTok:
        all_special_ids = None

        def decode(self, ids: Sequence[int], **_: Any) -> Any:
            tid = int(ids[0])
            if tid == 0:
                raise RuntimeError("boom")
            if tid == 1:
                return ""
            if tid == 2:
                return "bad\ufffd"
            if tid in (3, 4):
                return "dup"
            if tid == 5:
                return "err_enc"
            if tid == 6:
                return "multi_rt"
            if tid == 7:
                return "def"
            if tid == 8:
                return "\u00e9"
            return f"t{tid}"

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            if s == "err_enc":
                raise RuntimeError("encode error")
            if s == "multi_rt":
                return [6, 7]
            if s == "def":
                return [7]
            if s == "\u00e9":
                return [8]
            if s.startswith("t"):
                return [int(s[1:])]
            return []

    qt = _QuirkyTok()
    m = _extract_unique_decoded_utf8_map(qt, 12)
    assert b"dup" not in m and b"def" in m and b"err_enc" in m

    bij = build_shared_vocab_bijection_v73(
        qt, qt, source_vocab_size=12, target_vocab_size=12, k_events=4, code_corpus_texts=["", "def"]
    )
    assert bij["n_selected"] == 4 and bij["bijection_verified_exact"]

    bij_no_corpus = build_shared_vocab_bijection_v73(
        qt, qt, source_vocab_size=12, target_vocab_size=12, k_events=3, code_corpus_texts=None
    )
    assert bij_no_corpus["corpus_covered_tokens"] == 0

    with pytest.raises(ValueError, match="k_events"):
        build_shared_vocab_bijection_v73(qt, qt, source_vocab_size=12, target_vocab_size=12, k_events=11)

    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    tiny_tok = _SyntheticCodeTokenizer(["<eos>", "only_one", "other_a", "other_b"])
    with pytest.raises(ValueError, match="fewer than requested"):
        build_shared_vocab_bijection_v73(tok_a, tiny_tok, source_vocab_size=128, target_vocab_size=4, k_events=2)


# ---------------------------------------------------------------------------
# 3. Model Introspection & Endpoint Capture
# ---------------------------------------------------------------------------


class _FakeHFLayer(nn.Module):
    def __init__(self, d: int, *, return_tuple: bool = False, bias: bool = True) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(d, d, bias=bias)
        self.return_tuple = return_tuple

    def forward(self, x: torch.Tensor) -> Any:
        y = x + self.mlp.down_proj(x)
        return (y,) if self.return_tuple else y


class _FakeHFBackbone(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int = 2, *, return_mode: str = "dict") -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_FakeHFLayer(d, return_tuple=(i == 0)) for i in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.return_mode = return_mode

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> Any:
        h = self.embed_tokens(input_ids)
        for lyr in self.layers:
            out = lyr(h)
            h = out[0] if isinstance(out, tuple) else out
        h = self.norm(h)
        if self.return_mode == "tuple":
            return (h,)
        if self.return_mode == "bad":
            return 12345
        return SimpleNamespace(last_hidden_state=h, past_key_values=("kv", int(input_ids.shape[1])))


class _FakeHFCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 8, n_layers: int = 2, *, return_mode: str = "dict") -> None:
        super().__init__()
        self.model = _FakeHFBackbone(vocab, d, n_layers, return_mode=return_mode)
        self.lm_head = nn.Linear(d, vocab, bias=True)

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head


def test_backbone_introspection_all_variants() -> None:
    hf_lm = _FakeHFCausalLM()
    assert unwrap_causal_backbone_v73(hf_lm) is hf_lm.model
    assert len(get_decoder_layers_v73(hf_lm)) == 2
    assert isinstance(get_ffn_down_proj_v73(hf_lm.model.layers[0]), nn.Linear)
    w, b = get_lm_head_weights_v73(hf_lm)
    assert w.shape == (32, 8) and b is not None

    # Fallback variants without `.norm` (so unwrap_text_backbone_v80 raises ValueError)
    vlm_inner = nn.Module()
    vlm_inner.layers = nn.ModuleList([nn.Identity()])
    vlm_wrap = nn.Module()
    vlm_wrap.model = nn.Module()
    vlm_wrap.model.language_model = vlm_inner
    assert unwrap_causal_backbone_v73(vlm_wrap) is vlm_inner

    m_embed_only = nn.Module()
    m_embed_only.model = nn.Module()
    m_embed_only.model.embed_tokens = nn.Embedding(8, 4)
    assert unwrap_causal_backbone_v73(m_embed_only) is m_embed_only.model

    lm_direct = nn.Module()
    lm_direct.language_model = nn.Module()
    lm_direct.language_model.embed_tokens = nn.Embedding(8, 4)
    assert unwrap_causal_backbone_v73(lm_direct) is lm_direct.language_model

    tr_model = nn.Module()
    tr_model.transformer = nn.Module()
    tr_model.transformer.h = nn.ModuleList([nn.Identity()])
    assert unwrap_causal_backbone_v73(tr_model) is tr_model.transformer
    assert len(get_decoder_layers_v73(tr_model)) == 1

    with pytest.raises(RuntimeError, match="Unsupported model type"):
        unwrap_causal_backbone_v73(nn.Linear(2, 2))

    # get_decoder_layers error
    empty_bb = nn.Module()
    empty_bb.transformer = nn.Module()
    with pytest.raises(RuntimeError, match="non-empty nn.ModuleList"):
        get_decoder_layers_v73(empty_bb)

    # get_ffn_down_proj variants & error
    direct_ffn = nn.Module()
    direct_ffn.down_proj = nn.Linear(4, 4)
    assert get_ffn_down_proj_v73(direct_ffn) is direct_ffn.down_proj

    ff_layer = nn.Module()
    ff_layer.feed_forward = nn.Module()
    ff_layer.feed_forward.w2 = nn.Linear(4, 4)
    assert get_ffn_down_proj_v73(ff_layer) is ff_layer.feed_forward.w2

    with pytest.raises(RuntimeError, match="FFN down-projection"):
        get_ffn_down_proj_v73(nn.Identity())

    # get_lm_head_weights fallback & error
    lm_only = nn.Module()
    lm_only.get_output_embeddings = lambda: None  # type: ignore[method-assign]
    lm_only.lm_head = nn.Linear(4, 8, bias=False)
    w2, b2 = get_lm_head_weights_v73(lm_only)
    assert w2.shape == (8, 4) and b2 is None
    with pytest.raises(RuntimeError, match="lm_head"):
        get_lm_head_weights_v73(nn.Identity())

    # forward_backbone_hidden return modes
    ids = torch.tensor([[1, 2, 3]])
    h_dict = forward_backbone_hidden_v73(hf_lm, ids, attention_mask=torch.ones_like(ids))
    assert h_dict.shape == (1, 3, 8)
    hf_tuple = _FakeHFCausalLM(return_mode="tuple")
    assert forward_backbone_hidden_v73(hf_tuple, ids).shape == (1, 3, 8)
    hf_bad = _FakeHFCausalLM(return_mode="bad")
    with pytest.raises(RuntimeError, match="Unexpected backbone output"):
        forward_backbone_hidden_v73(hf_bad, ids)

    # match_relative_layer_indices edge cases
    assert match_relative_layer_indices_v73(4, 4, 0) == []
    assert match_relative_layer_indices_v73(1, 3, 2) == [(1, 0), (2, 0)]
    assert match_relative_layer_indices_v73(3, 1, 1) == [(0, 0)]


def test_endpoint_index_and_capture_errors_and_hooks() -> None:
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    idx_none, act_none = _select_endpoint_index_device(ids, None)
    assert idx_none.tolist() == [2, 2] and act_none.tolist() == [True, True]
    mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
    idx_m, act_m = _select_endpoint_index_device(ids, mask)
    assert idx_m.tolist() == [1, 0] and act_m.tolist() == [True, False]

    hf_lm = _FakeHFCausalLM(vocab=32, d=8, n_layers=2)
    ev = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    with pytest.raises(ValueError, match="non-empty"):
        capture_endpoint_layer_and_event_tensors_v73(hf_lm, [], ev, [0])
    with pytest.raises(ValueError, match="zero active attention_mask"):
        capture_endpoint_layer_and_event_tensors_v73(hf_lm, [(ids, mask)], ev, [0])

    cap = capture_endpoint_layer_and_event_tensors_v73(
        hf_lm, [(ids, torch.tensor([[1, 1, 0], [0, 1, 1]]))], ev, [0, 1], capture_ffn_inputs=True, vocab_chunk_size=8
    )
    assert cap["final_hidden"].shape == (2, 8)
    assert cap["ffn_inputs"][0].shape == (2, 8)
    assert cap["ffn_outputs"][1].shape == (2, 8)


# ---------------------------------------------------------------------------
# 4. Chunked PPL & Greedy Decoding
# ---------------------------------------------------------------------------


def test_chunked_ppl_and_greedy_decode_branches() -> None:
    usp73, _ = load_v73_transport_deps()
    hf_lm = _FakeHFCausalLM(vocab=24, d=8, n_layers=2).eval()
    seq = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    ev = torch.tensor([1, 2, 3], dtype=torch.int64)
    ad = usp73.SkillPortAdapterV73(8, 2, ev, vocab_size=24, dtype=torch.float32)

    # PPL with bias and without adapter + with adapter
    p_no_ad = evaluate_full_vocab_ppl_v73(hf_lm, [seq], vocab_chunk_size=6, context_chunk_size=2)
    assert bool(p_no_ad["ok"].item())
    p_ad = evaluate_full_vocab_ppl_v73(hf_lm, [seq], adapter=ad, vocab_chunk_size=6, context_chunk_size=2)
    assert bool(p_ad["ok"].item())

    # PPL validation errors
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_full_vocab_ppl_v73(hf_lm, [])
    bad_ad = usp73.SkillPortAdapterV73(4, 2, ev, vocab_size=24, dtype=torch.float32)
    with pytest.raises(ValueError, match="target_hidden_size"):
        evaluate_full_vocab_ppl_v73(hf_lm, [seq], adapter=bad_ad)
    with pytest.raises(ValueError, match="integer 2D"):
        evaluate_full_vocab_ppl_v73(hf_lm, [torch.tensor([[1]], dtype=torch.int64)])

    # chunked_greedy_next_token validation & non-return_valid
    h = torch.randn((2, 8))
    w, b = get_lm_head_weights_v73(hf_lm)
    tok_only = chunked_greedy_next_token_v73(h, w, b_head=b, vocab_chunk_size=6)
    assert tok_only.shape == (2,)
    with pytest.raises(ValueError, match="h_last must be 2D"):
        chunked_greedy_next_token_v73(torch.randn((2, 4)), w)

    # greedy_decode_chunked on HF backbone (past_key_values path) + stop_fn + error
    with pytest.raises(ValueError, match="prompt_ids must be 2D"):
        greedy_decode_chunked_v73(hf_lm, torch.tensor([1, 2]))
    seen_steps: list[int] = []

    def _stop_after_2(ids_hist: list[int]) -> bool:
        seen_steps.append(len(ids_hist))
        return len(ids_hist) >= 2

    out_hf = greedy_decode_chunked_v73(
        hf_lm, torch.tensor([[1, 2]], dtype=torch.int64), max_new_tokens=5,
        adapter=ad, eos_token_id=None, stop_fn=_stop_after_2, vocab_chunk_size=6,
    )
    assert tuple(out_hf.shape) == (1, 2) and seen_steps == [1, 2]

    # Batched B=2 with stop_fn (stop_fn only fires for bsz==1, loops cleanly)
    out_b2 = greedy_decode_chunked_v73(
        hf_lm, torch.tensor([[1, 2], [3, 4]], dtype=torch.int64), max_new_tokens=2,
        stop_fn=_stop_after_2, vocab_chunk_size=6, return_details=True,
    )
    assert tuple(out_b2["tokens"].shape) == (2, 2)


# ---------------------------------------------------------------------------
# 5. Subspace Orthonormalization & Top-r Directions
# ---------------------------------------------------------------------------


def test_subspace_orthonormalize_and_top_r_all_branches() -> None:
    torch.manual_seed(7)
    mat = torch.randn((12, 4), dtype=torch.float64)
    mat[:, 3] = 0.0
    q, ok_q = _device_orthonormalize_columns_jacobi(mat, sweeps=8)
    assert bool(ok_q.item()) and q.shape == (12, 4)

    # rank > min(N, K)
    v_bad, ok_bad = _device_top_r_right_directions(torch.randn((3, 5), dtype=torch.float64), 4)
    assert (not bool(ok_bad.item())) and float(v_bad.abs().amax().item()) == 0.0

    # Primal Gram branch (K < N, min <= 512)
    y_primal = torch.randn((20, 6), dtype=torch.float64)
    v_p, ok_p = _device_top_r_right_directions(y_primal, 3, jacobi_sweeps=10)
    assert bool(ok_p.item()) and v_p.shape == (6, 3)

    # Zero matrix & NaN matrix
    _, ok_zero = _device_top_r_right_directions(torch.zeros((4, 6), dtype=torch.float64), 2)
    assert not bool(ok_zero.item())
    y_nan = torch.randn((4, 6), dtype=torch.float64)
    y_nan[0, 0] = float("nan")
    _, ok_nan = _device_top_r_right_directions(y_nan, 2)
    assert not bool(ok_nan.item())

    # Large-(N, K) (> 512 in both dims) clean low-rank recovery (passes dominance & ritz)
    q_big, _ = torch.linalg.qr(torch.randn((520, 3), dtype=torch.float64))
    u_big, _ = torch.linalg.qr(torch.randn((520, 3), dtype=torch.float64))
    y_big = u_big @ torch.diag(torch.tensor([10.0, 5.0, 2.0], dtype=torch.float64)) @ q_big.T
    v_big, ok_big = _device_top_r_right_directions(y_big, 3, power_iters=4, jacobi_sweeps=8)
    assert bool(ok_big.item()) and v_big.shape == (520, 3)


# ---------------------------------------------------------------------------
# 6. Prompts, Signature Extraction, Alignment, & Packing
# ---------------------------------------------------------------------------


def test_prompts_slicing_signature_and_packing_branches() -> None:
    code_docs = [
        "single_line_only",
        "def foo(a, b):\n    x = a + b\n    y = x * 2\n    return y\n",
        "def bar(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n",
    ]
    p1 = _slice_code_prefixes(code_docs, max_prefixes=2, seed=42)
    assert len(p1) == 2
    p2 = _slice_code_prefixes(code_docs, max_prefixes=100, seed=42, exclude_prefixes=set(p1))
    assert set(p1).isdisjoint(p2)

    prose_docs = [
        "too short prose",
        " ".join(f"word{i}" for i in range(18)),
        " ".join(f"alpha{i}" for i in range(45)),
    ]
    pr1 = _slice_prose_prefixes(prose_docs, max_prefixes=2, seed=42)
    assert len(pr1) == 2
    pr2 = _slice_prose_prefixes(prose_docs, max_prefixes=100, seed=42, exclude_prefixes=set(pr1))
    assert set(pr1).isdisjoint(pr2)

    # Signature extraction: async def, syntax-error fallback (nested brackets, quotes, missing colon, no def)
    assert (
        _extract_signature_header_only("async def go(x: int) -> int:\n    return x\n")
        == "async def go(x: int) -> int:"
    )
    assert _extract_signature_header_only("def f(a='a:b', b=[1, 2]): ???\n") == "def f(a='a:b', b=[1, 2]):"
    assert _extract_signature_header_only("def broken_no_colon(x\n") == "def broken_no_colon(x"
    assert _extract_signature_header_only("x = 1\n") == "def solve(*args):"

    # MBPP setup normalization & prompt formatting
    assert _normalize_mbpp_test_setup({"test_imports": "import os", "test_setup_code": "X = 1"}) == "import os\nX = 1"
    assert _normalize_mbpp_test_setup({"test_imports": ["import re", "  "], "test_setup_code": ""}) == "import re"
    hdr, sig = _format_mbpp_prompt({"text": "Desc", "code": "def f(x):\n    return x\n"})
    assert sig == "def f(x):" and "# Example:" not in hdr

    # _tokenize_prompt_list & _tokenize_prompt_pair_aligned edge branches
    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    assert len(_tokenize_prompt_list(tok_a, ["def add(a, b):"])) == 1

    class _EmptyCallTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [1, 2, 3, 4, 5] if len(s) > 0 else []

        def __call__(self, s: str, **_: Any) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.empty((1, 0), dtype=torch.int64)}

    assert _tokenize_prompt_list(_EmptyCallTok(), ["abc"]) == []
    sa_e, sb_e, kp_e = _tokenize_prompt_pair_aligned(_EmptyCallTok(), _EmptyCallTok(), ["", "abc"], max_len=2)
    assert sa_e == [] and sb_e == [] and kp_e == []

    class _EmptyPostCallTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [1]

        def __call__(self, s: str, **_: Any) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.empty((1, 0), dtype=torch.int64)}

    assert _tokenize_prompt_pair_aligned(_EmptyPostCallTok(), _EmptyPostCallTok(), ["a"], max_len=4) == ([], [], [])

    # _pack_token_batches: blank text skipped & corpus shorter than target_tokens
    b_short = _pack_token_batches(tok_b, ["", "   ", "def add(a, b):"], seq_len=8, target_tokens=100)
    assert len(b_short) >= 1


# ---------------------------------------------------------------------------
# 7. MBPP Sandbox, Completion Extraction, Flips, & Functional Eval
# ---------------------------------------------------------------------------


def test_mbpp_sandbox_extraction_flips_and_eval_branches() -> None:
    class _StrTok:
        def decode(self, ids: Sequence[Any], skip_special_tokens: bool = False) -> str:
            return "".join(str(x) for x in ids)

    st = _StrTok()
    assert not _should_stop_mbpp_generation(st, ["a"] * 7)  # type: ignore[arg-type]
    assert _should_stop_mbpp_generation(st, ["x"] * 7 + ["\nassert f(1)==1"])  # type: ignore[arg-type]
    assert _should_stop_mbpp_generation(st, ["x"] * 7 + ["\nif __name__ == '__main__':"])  # type: ignore[arg-type]
    assert not _should_stop_mbpp_generation(st, ["a"] * 8)  # type: ignore[arg-type]

    # Completion extraction edge branches
    assert "return 1" in extract_python_completion_v73("def f():\n", "    return 1\n```\ntrailing")
    assert "return 1" not in extract_python_completion_v73("def f():\n", "```python")
    c_stop = extract_python_completion_v73("def f(x):\n", "    return x\ndef g():\n    pass\nassert f(1)==1")
    assert "def g" not in c_stop and "assert" not in c_stop
    c_assert = extract_python_completion_v73("def f(x):\n", "    return x\nassert f(1)==1")
    assert "assert" not in c_assert
    c_nodef = extract_python_completion_v73("# comment\n", "def g():\n    return 2\n")
    assert "def g():" in c_nodef

    # Sandbox: empty code, non-colon stderr exit
    r_empty = run_python_unittest_sandboxed_v73("   ", ["assert True"], timeout_sec=1.0)
    assert r_empty["error_type"] == "EmptyCode" and not r_empty["syntax_valid"]
    r_sig = run_python_unittest_sandboxed_v73("import sys\nsys.exit(2)\n", ["assert True"], timeout_sec=1.0)
    assert not r_sig["passed"] and r_sig["error_type"] == "exit_code=2"
    # Exercise _apply_sandbox_rlimits helper coverage cleanly in child-safe mock
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("os.setsid", lambda: None)
        mp.setattr("resource.setrlimit", lambda _k, _v: (_ for _ in ()).throw(OSError("denied")))
        _apply_sandbox_rlimits(2, 64 * 1024 * 1024)

    # summarize_problem_flips_v73 all 4 quadrants + error branches
    base_rows = [
        {"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False, "code": "a"},
        {"task_id": 2, "passed": False, "syntax_valid": True, "timed_out": False, "error_type": "AssertionError"},
        {"task_id": 3, "passed": True, "syntax_valid": True, "timed_out": False, "code": "c"},
        {"task_id": 4, "passed": False, "syntax_valid": False, "timed_out": True},
    ]
    port_rows = [
        {"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False},
        {"task_id": 2, "passed": True, "syntax_valid": True, "timed_out": False},
        {"task_id": 3, "passed": False, "syntax_valid": True, "timed_out": False, "error_type": "ValueError"},
        {"task_id": 4, "passed": False, "syntax_valid": False, "timed_out": False},
    ]
    fl = summarize_problem_flips_v73(base_rows, port_rows, teacher_results=port_rows)
    ft = fl["flip_table"]
    assert (ft["both_pass"], ft["base_fail_ported_pass"], ft["base_pass_ported_fail"], ft["both_fail"]) == (1, 1, 1, 1)
    assert "source_teacher" in fl

    with pytest.raises(ValueError, match="equal length"):
        summarize_problem_flips_v73([], [])
    with pytest.raises(ValueError, match="teacher_results length"):
        summarize_problem_flips_v73(base_rows, port_rows, teacher_results=base_rows[:2])
    with pytest.raises(ValueError, match="Duplicate task_id"):
        summarize_problem_flips_v73([base_rows[0], base_rows[0]], port_rows[:2])
    with pytest.raises(ValueError, match="identical task_id"):
        summarize_problem_flips_v73([{"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False}],
                                    [{"task_id": 9, "passed": True, "syntax_valid": True, "timed_out": False}])
    with pytest.raises(ValueError, match="teacher_results task_id"):
        summarize_problem_flips_v73(
            [{"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False}],
            [{"task_id": 1, "passed": True, "syntax_valid": True, "timed_out": False}],
            [{"task_id": 9, "passed": True, "syntax_valid": True, "timed_out": False}],
        )

    # evaluate_mbpp_functional_v73: normal + list eos_token_id + NonfiniteDecodeLogits
    tok_a, _ = _build_synthetic_pair_tokenizers()
    hf_lm = _FakeHFCausalLM(vocab=len(tok_a), d=8, n_layers=1).eval()
    tasks = [
        {
            "task_id": 10,
            "prompt": "Add",
            "code": "def add(a, b):\n    return a + b\n",
            "test_list": ["assert add(1, 2) == 3"],
        }
    ]
    tok_a.eos_token_id = [0]  # type: ignore[assignment]
    res_ok = evaluate_mbpp_functional_v73(hf_lm, tok_a, tasks, max_new_tokens=4, timeout_sec=1.0, vocab_chunk_size=16)
    assert len(res_ok) == 1 and res_ok[0]["task_id"] == 10

    with torch.no_grad():
        hf_lm.lm_head.weight.fill_(float("nan"))
    tok_a.eos_token_id = None  # type: ignore[assignment]
    res_nan = evaluate_mbpp_functional_v73(hf_lm, tok_a, tasks, max_new_tokens=4, timeout_sec=1.0, vocab_chunk_size=16)
    assert res_nan[0]["error_type"] == "NonfiniteDecodeLogits" and not res_nan[0]["passed"]


# ---------------------------------------------------------------------------
# 8. Stage 1 FFN Graft, Stage 2 Adapter, Pipeline Orchestration, CLI, Facade
# ---------------------------------------------------------------------------


def _make_mini_models_with_bias(vocab: int = 32, d: int = 8) -> tuple[nn.Module, nn.Module]:
    class _BiasFFN(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.up = nn.Linear(hidden, hidden, bias=True, dtype=torch.float64)
            self.down_proj = nn.Linear(hidden, hidden, bias=True, dtype=torch.float64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(torch.relu(self.up(x)))

    class _MiniBiasModel(nn.Module):
        def __init__(self, v: int, hidden: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(v, hidden, dtype=torch.float64)
            self.ffns = nn.ModuleList([_BiasFFN(hidden), _BiasFFN(hidden)])
            self.lm_head = nn.Linear(hidden, v, bias=False, dtype=torch.float64)

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(ids)
            for ffn in self.ffns:
                h = h + ffn(h)
            return h

    return _MiniBiasModel(vocab, d).eval(), _MiniBiasModel(vocab, d).eval()


def test_stage1_ffn_graft_accepted_rejected_and_validation_branches() -> None:
    torch.manual_seed(11)
    src, tgt = _make_mini_models_with_bias(vocab=24, d=6)
    with torch.no_grad():
        tgt.load_state_dict(src.state_dict())
        tgt.ffns[1].down_proj.weight.zero_()

    ev = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    p_fit = [(torch.tensor([[1, 2, 3, i + 4]]), None) for i in range(6)]
    p_val = [(torch.tensor([[2, 3, 4, i + 5]]), None) for i in range(4)]
    val_ppl = [torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)]
    src_val_cap = capture_endpoint_layer_and_event_tensors_v73(src, p_val, ev, [], vocab_chunk_size=8)

    cfg_acc = RealCodePortConfigV73(
        k_shared_code_tokens=4, num_graft_layers=1,
        ffn_base_lambda_grid=(0.1, 1.0), ffn_alpha_grid=(0.5, 1.0),
        min_layer_kl_drop=1e-6, max_layer_base_kl=10.0, max_base_ppl_rel_increase=10.0,
        adapter_rank=2, vocab_chunk_size=8, context_chunk_size=4,
    )
    rep_acc = graft_multilayer_ffn_protected_v73(
        src, tgt,
        source_fit_prompts=p_fit, target_fit_prompts=p_fit, n_skill_fit=3,
        target_val_prompts=p_val, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=2,
        target_val_base_ppl_batches=val_ppl,
        source_event_ids=ev, target_event_ids=ev, cfg=cfg_acc,
    )
    assert rep_acc["layers_attempted"] == 1 and rep_acc["layers_accepted"] == 1

    cfg_zero_b = RealCodePortConfigV73(
        k_shared_code_tokens=4, num_graft_layers=1,
        ffn_base_lambda_grid=(1.0,), ffn_alpha_grid=(0.5,),
        min_layer_kl_drop=0.0, max_layer_base_kl=0.0, max_base_ppl_rel_increase=0.5,
        adapter_rank=2, vocab_chunk_size=8, context_chunk_size=4,
    )
    rep_zb = graft_multilayer_ffn_protected_v73(
        src, tgt,
        source_fit_prompts=p_fit, target_fit_prompts=p_fit, n_skill_fit=3,
        target_val_prompts=p_val, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=2,
        target_val_base_ppl_batches=val_ppl,
        source_event_ids=ev, target_event_ids=ev, cfg=cfg_zero_b,
    )
    assert rep_zb["layers_attempted"] == 1

    cfg_0 = RealCodePortConfigV73(k_shared_code_tokens=4, num_graft_layers=0, adapter_rank=2, vocab_chunk_size=8)
    rep_0 = graft_multilayer_ffn_protected_v73(
        src, tgt,
        source_fit_prompts=p_fit, target_fit_prompts=p_fit, n_skill_fit=3,
        target_val_prompts=p_val, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=2,
        target_val_base_ppl_batches=val_ppl,
        source_event_ids=ev, target_event_ids=ev, cfg=cfg_0, sync_report=True,
    )
    assert rep_0["layers_attempted"] == 0 and rep_0["baseline_ok"] is True
    raw_0 = graft_multilayer_ffn_protected_v73(
        src, tgt,
        source_fit_prompts=p_fit, target_fit_prompts=p_fit, n_skill_fit=3,
        target_val_prompts=p_val, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=2,
        target_val_base_ppl_batches=val_ppl,
        source_event_ids=ev, target_event_ids=ev, cfg=cfg_0, sync_report=False,
    )
    assert raw_0["layer_pairs"] == []
    assert export_stage1_ffn_report_v73({"layer_pairs": []})["baseline_ok"] is True

    bad_calls = [
        dict(source_fit_prompts=[]),
        dict(target_val_base_ppl_batches=[]),
        dict(source_fit_prompts=["not_a_pair"]),  # type: ignore[list-item]
        dict(source_fit_prompts=[(torch.tensor([[1, 2]]), torch.ones((1, 5)))] + p_fit[1:]),
        dict(source_fit_prompts=p_fit[:2]),
        dict(target_val_prompts=p_val[:1]),
    ]
    for overrides in bad_calls:
        kw: dict[str, Any] = dict(
            source_fit_prompts=p_fit, target_fit_prompts=p_fit, n_skill_fit=3,
            target_val_prompts=p_val, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=2,
            target_val_base_ppl_batches=val_ppl, source_event_ids=ev, target_event_ids=ev, cfg=cfg_0,
        )
        kw.update(overrides)
        with pytest.raises(ValueError):
            graft_multilayer_ffn_protected_v73(src, tgt, **kw)


def test_stage2_adapter_edge_branches_and_metrics_exporter() -> None:
    torch.manual_seed(33)
    k_ev, r, d_b, v_sz = 6, 2, 6, 16
    xa = torch.randn((8, 6), dtype=torch.float64)
    xb = torch.randn((8, d_b), dtype=torch.float64)
    s_z = torch.randn((8, k_ev + 1), dtype=torch.float64)
    t_z = s_z.clone()
    ev = torch.arange(1, 1 + k_ev, dtype=torch.int64)
    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=k_ev, num_graft_layers=0, adapter_rank=r,
        adapter_min_skill_kl_drop=0.0, adapter_max_base_kl_budget=0.0,
        adapter_lambda_grid=(0.0, 1.0), jacobi_sweeps=6, power_iters=4,
    )

    with pytest.raises(ValueError, match="x_source_fit"):
        fit_large_k_shared_code_adapter_v73(
            xa[:4], xb, t_z, s_z, 4, xb, t_z, s_z, 4, xb, t_z, s_z, 4, ev, v_sz, cfg
        )
    with pytest.raises(ValueError, match="Event width"):
        fit_large_k_shared_code_adapter_v73(
            xa, xb, t_z[:, :-1], s_z[:, :-1], 4, xb, t_z[:, :-1], s_z[:, :-1], 4,
            xb, t_z[:, :-1], s_z[:, :-1], 4, ev, v_sz, cfg,
        )
    with pytest.raises(ValueError, match="target_event_ids length"):
        fit_large_k_shared_code_adapter_v73(
            xa, xb, t_z, s_z, 4, xb, t_z, s_z, 4, xb, t_z, s_z, 4, ev[:3], v_sz, cfg
        )

    xb_ker = torch.zeros((8, d_b), dtype=torch.float64)
    xb_ker[:4, :2] = torch.eye(2, dtype=torch.float64).repeat(2, 1)
    xb_ker[4:, 2:4] = torch.eye(2, dtype=torch.float64).repeat(2, 1)
    t_ker = s_z.clone()
    t_ker[:4, :k_ev] += (xb_ker[:4, :2] @ torch.randn((2, k_ev), dtype=torch.float64)) * 0.5
    raw_ker = fit_large_k_shared_code_adapter_v73(
        xb_ker, xb_ker, t_ker, s_z, 4, xb_ker, t_ker, s_z, 4, xb_ker, t_ker, s_z, 4, ev, v_sz, cfg
    )
    m_ker = export_large_k_adapter_metrics_v73(raw_ker, cfg)
    assert m_ker["selected_candidate_name"] in ("approx_ker_B_protected", "ker_B_protected", "incumbent_zero_rollback")

    keys = raw_ker["summary_keys"]
    base_vals = [
        1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1e-8,
        0.5, 0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0,
        0.5, 0.1, 0.0, 0.2, 0.0, 0.0, 0.0,
    ]
    m_idx0 = export_large_k_adapter_metrics_v73(
        {
            "device_summary": torch.tensor(base_vals, dtype=torch.float64),
            "summary_keys": keys,
            "candidate_names": ("approx_ker_B_protected", "pareto_lam_0"),
            "adapter_params": 10,
            "deployed_dtype": "torch.float64",
        },
        cfg,
    )
    assert m_idx0["selected_candidate_name"] == "approx_ker_B_protected" and m_idx0["certificate_valid"]

    vals_unk = list(base_vals)
    vals_unk[1] = 99.0
    m_unk = export_large_k_adapter_metrics_v73(
        {
            "device_summary": torch.tensor(vals_unk, dtype=torch.float64),
            "summary_keys": keys,
            "candidate_names": ("approx_ker_B_protected",),
            "adapter_params": 10,
            "deployed_dtype": "torch.float64",
        },
        cfg,
    )
    assert m_unk["selected_candidate_name"] == "unknown"

    vals_nan = list(base_vals)
    vals_nan[7] = float("nan")
    m_nan = export_large_k_adapter_metrics_v73(
        {
            "device_summary": torch.tensor(vals_nan, dtype=torch.float64),
            "summary_keys": keys,
            "candidate_names": ("approx_ker_B_protected",),
            "adapter_params": 10,
            "deployed_dtype": "torch.float64",
        },
        cfg,
    )
    assert not m_nan["all_metrics_finite"] and not m_nan["certificate_valid"]


def test_pipeline_end_to_end_and_error_branches(tmp_path: Path) -> None:
    usp73, _ = load_v73_transport_deps()
    torch.manual_seed(55)
    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    mod_a = usp73.MiniHybridGatedDeltaSourceV73(
        vocab_size=128, hidden_size=24, num_layers=2, dtype=torch.float32
    ).eval()
    mod_b = usp73.MiniDenseAttentionTargetV73(vocab_size=96, hidden_size=16, num_layers=2, dtype=torch.float32).eval()

    mbpp_train = [
        {"task_id": i, "code": f"def add(a, b):\n    x = a + {i}\n    y = b + {i + 1}\n    return x + y\n"}
        for i in range(1, 9)
    ]
    mbpp_val = [
        {"task_id": 100 + i, "code": f"def mul(a, b):\n    x = a * {i}\n    y = b * {i + 2}\n    return x + y\n"}
        for i in range(1, 9)
    ]
    mbpp_full_test = [
        {"task_id": 200 + i, "code": f"def sq(x):\n    r = x * x + {i}\n    s = r + {i + 3}\n    return s\n"}
        for i in range(1, 7)
    ]
    mbpp_san_test = [
        {
            "task_id": 1,
            "prompt": "Overlap", "code": "def add(a, b):\n    return a + b\n", "test_list": ["assert add(1, 2) == 3"],
        },
        {
            "task_id": 201,
            "prompt": "Add", "code": "def add(a, b):\n    return a + b\n", "test_list": ["assert add(1, 2) == 3"],
        },
        {
            "task_id": 301,
            "prompt": "Inc", "code": "def inc(n):\n    r = n + 1\n    return r\n", "test_list": ["assert inc(1) == 2"],
        },
        {
            "task_id": 302,
            "prompt": "Sq", "code": "def sq(x):\n    r = x * x\n    return r\n", "test_list": ["assert sq(2) == 4"],
        },
    ]
    wt_train = [
        f"the data word {i} and text line {i + 10} from val {i + 20} is code with list res min max add mul sq inc"
        for i in range(12)
    ]
    wt_val = [
        f"the text line {i + 50} and data word {i + 60} from res {i + 70} is val with list code min max add mul sq inc"
        for i in range(12)
    ]
    wt_test = [
        f"from val {i + 90} the data word {i + 100} and text line {i + 110} is res with list code min max add mul sq"
        for i in range(12)
    ]

    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=24, num_graft_layers=1,
        ffn_base_lambda_grid=(1.0,), ffn_alpha_grid=(0.5,),
        adapter_rank=4, adapter_lambda_grid=(0.0, 1.0), adapter_k_block_size=12,
        vocab_chunk_size=32, context_chunk_size=16, jacobi_sweeps=6, power_iters=4, max_new_tokens=6,
    )
    out_path = tmp_path / "pipeline_out.json"
    rep = run_real_code_port_pipeline_v73(
        mod_a, mod_b, tok_a, tok_b,
        mbpp_train=mbpp_train, mbpp_val=mbpp_val, mbpp_full_test=mbpp_full_test, mbpp_san_test=mbpp_san_test,
        wt_train=wt_train, wt_val=wt_val, wt_test=wt_test,
        source_hf="syn/source", target_hf="syn/target", cfg=cfg,
        n_fit=4, n_val=4, n_test=4, n_mbpp_eval=2, eval_ppl_tokens=32, seq_len=8,
        output_json=str(out_path), seed=123,
    )
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == rep["schema_version"]
    assert loaded["functional_mbpp_eval"]["base_target"]["num_problems"] == 2

    # Also test output_json=None path cleanly
    cfg_fast = RealCodePortConfigV73(
        k_shared_code_tokens=24, num_graft_layers=0, adapter_rank=4,
        adapter_lambda_grid=(0.0,), adapter_k_block_size=12,
        vocab_chunk_size=32, context_chunk_size=16, jacobi_sweeps=4, power_iters=4, max_new_tokens=4,
    )
    rep_no_out = run_real_code_port_pipeline_v73(
        mod_a, mod_b, tok_a, tok_b,
        mbpp_train=mbpp_train, mbpp_val=mbpp_val, mbpp_full_test=mbpp_full_test, mbpp_san_test=mbpp_san_test,
        wt_train=wt_train, wt_val=wt_val, wt_test=wt_test,
        source_hf="syn/source", target_hf="syn/target", cfg=cfg_fast,
        n_fit=4, n_val=4, n_test=4, n_mbpp_eval=1, eval_ppl_tokens=16, seq_len=8,
        output_json=None, seed=124,
    )
    assert rep_no_out["schema_version"] == rep["schema_version"]

    with pytest.raises(RuntimeError, match="overlap"):
        run_real_code_port_pipeline_v73(
            mod_a, mod_b, tok_a, tok_b,
            mbpp_train=mbpp_train, mbpp_val=mbpp_train[:1], mbpp_full_test=mbpp_full_test, mbpp_san_test=mbpp_san_test,
            wt_train=wt_train, wt_val=wt_val, wt_test=wt_test,
            source_hf="syn/s", target_hf="syn/t", cfg=cfg, n_fit=4, n_val=4, n_test=4, n_mbpp_eval=1,
            eval_ppl_tokens=16, seq_len=8,
        )
    with pytest.raises(RuntimeError, match="No disjoint MBPP"):
        run_real_code_port_pipeline_v73(
            mod_a, mod_b, tok_a, tok_b,
            mbpp_train=mbpp_train, mbpp_val=mbpp_val, mbpp_full_test=mbpp_full_test, mbpp_san_test=mbpp_san_test[:1],
            wt_train=wt_train, wt_val=wt_val, wt_test=wt_test,
            source_hf="syn/s", target_hf="syn/t", cfg=cfg, n_fit=4, n_val=4, n_test=4, n_mbpp_eval=1,
            eval_ppl_tokens=16, seq_len=8,
        )
    with pytest.raises(RuntimeError, match="zero valid skill/base"):
        run_real_code_port_pipeline_v73(
            mod_a, mod_b, tok_a, tok_b,
            mbpp_train=mbpp_train, mbpp_val=mbpp_val, mbpp_full_test=mbpp_full_test, mbpp_san_test=mbpp_san_test,
            wt_train=["too short"], wt_val=wt_val, wt_test=wt_test,
            source_hf="syn/s", target_hf="syn/t", cfg=cfg, n_fit=4, n_val=4, n_test=4, n_mbpp_eval=1,
            eval_ppl_tokens=16, seq_len=8,
        )


def test_cli_validation_and_facade_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, args_st, _, _ = parse_and_validate_cli_v73(["--self-test"])
    assert args_st.self_test is True
    _, args_live, cfg_live, lp = parse_and_validate_cli_v73(
        [
            "--source-hf", "org/a", "--target-hf", "org/b",
            "--k-shared-tokens", "64", "--adapter-rank", "8", "--n-mbpp", "5",
        ]
    )
    assert args_live.source_hf == "org/a" and cfg_live.k_shared_code_tokens == 64 and lp["n_mbpp"] == 5

    for bad_argv in (
        ["--source-hf", "org/a"],
        ["--self-test", "--smoke"],
        ["--smoke", "--n-fit", "16"],
    ):
        with pytest.raises(SystemExit):
            parse_and_validate_cli_v73(bad_argv)

    assert facade_v73.main([]) == 0
    smoke_json = tmp_path / "smoke.json"
    assert facade_v73.main(["--smoke", "--output-json", str(smoke_json)]) == 0
    out_txt = capsys.readouterr().out
    assert smoke_json.is_file() and "smoke_bijection_selected" in out_txt


def test_selftest_and_smoke_direct() -> None:
    st = _run_self_test()
    assert st["status"] == "PASS" and st["fake_cuda_purity_traps"] == 0
    sm = _run_smoke(seed=20260703)
    assert sm["shared_vocab_bijection"]["bijection_verified_exact"] is True
