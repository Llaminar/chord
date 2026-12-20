# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, parity, Astra B01-B14/N01-N05 witness, and 4-dtype FakeCUDA tests."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import benchmarks.v7_0_transport.real_code_skill_porting_v73 as facade_v73
import pytest
import torch
import torch.nn as nn
from tests._skill_porting_selftest import _build_synthetic_pair_tokenizers

from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
from chord_v80.skill_porting import (
    FUNCTIONAL_SKILL_TRIAL_SCHEMA_V80,
    HISTORICAL_MBPP_50_TASK_IDS_V80,
    NineArmTrialConfigV80,
    RealCodePortConfigV73,
    batched_greedy_decode_v80,
    build_matched_random_control_v80,
    canonical_code_ast_hash_v80,
    canonical_prompt_hash_v80,
    capture_endpoint_batched_v80,
    capture_endpoint_layer_and_event_tensors_v73,
    capture_ffn_weights_v80,
    chunked_greedy_next_token_v73,
    crossed_random_panel_bootstrap_tensor_v80,
    crossed_random_panel_bootstrap_v80,
    evaluate_donor_eligibility_v80,
    evaluate_full_vocab_ppl_fast_v80,
    evaluate_full_vocab_ppl_v73,
    evaluate_nine_arm_statistics_v80,
    evaluate_tasks_batched_v80,
    evaluate_validation_acceptance_gate_v80,
    exact_mcnemar_test_v80,
    execute_sandbox_batch_v80,
    extract_real_intervention_budget_v80,
    fit_recipient_only_matched_v80,
    greedy_decode_chunked_v73,
    hash_arm_state_v80,
    load_v73_transport_deps,
    normalize_coding_task_row_v80,
    paired_bootstrap_ci_tensor_v80,
    paired_bootstrap_ci_v80,
    parse_and_validate_cli_v73,
    partition_disjoint_mbpp_splits_v80,
    reconstruct_mbpp_stop_ids_v80,
    restore_ffn_weights_v80,
    run_live_hf_nine_arm_trial_v80,
    run_nine_arm_skill_trial_v80,
    single_read_chunked_argmax_v80,
)
from chord_v80.skill_porting.batched_decode import _CUDAGraphArgmaxRunner
from chord_v80.skill_porting.dataset_splits import _assert_pairwise_disjoint_v80
from chord_v80.skill_porting.stats_eval import _align_arm_vectors, _exact_binomial_tail_half
from chord_v80.skill_porting.subspace import (
    _dual_protected_ridge_f64,
    _measure_matrix_rank_and_frob_f64,
    _project_rank_and_frob_f64,
    _pure_batched_spd_cholesky_solve_f64,
    _spd_solve_jacobi_f64,
    _thin_svd_via_jacobi_f64,
)
from chord_v80.skill_porting.trial_runner import _filter_leaking_code_prefixes_v80


class _DummyLayer(nn.Module):
    def __init__(
        self, d: int, d_ff: int, *, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.up = nn.Linear(d, d_ff, bias=False, device=device, dtype=dtype)
        self.mlp.down_proj = nn.Linear(d_ff, d, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp.down_proj(torch.relu(self.mlp.up(x)))


class _DummyHFBackbone(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int,
        d_ff: int,
        n_layers: int = 2,
        *,
        accept_pos: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d, device=device, dtype=dtype)
        self.layers = nn.ModuleList([_DummyLayer(d, d_ff, device=device, dtype=dtype) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d, device=device, dtype=dtype)
        self._accept_pos = accept_pos

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        return_dict: bool = True,
        position_ids: torch.Tensor | None = None,
    ) -> Any:
        if position_ids is not None and not self._accept_pos:
            raise TypeError("position_ids not supported")
        h = self.embed_tokens(input_ids)
        if attention_mask is not None and past_key_values is None:
            h = h * attention_mask.unsqueeze(-1).to(h.dtype)
        for lyr in self.layers:
            h = lyr(h)
        h = self.norm(h)
        prev_len = 0 if past_key_values is None else int(past_key_values[1])
        return SimpleNamespace(last_hidden_state=h, past_key_values=("kv", prev_len + int(input_ids.shape[1])))


class _DummyTransformers527Backbone(nn.Module):
    """Mimics Transformers 5.27+ where ``cache`` replaces ``past_key_values`` (B10)."""

    def __init__(self, vocab: int, d: int, d_ff: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_DummyLayer(d, d_ff)])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Any = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> Any:
        h = self.layers[0](self.embed_tokens(input_ids))
        prev = 0 if cache is None else int(cache[1])
        return SimpleNamespace(last_hidden_state=h, cache=("c527", prev + int(input_ids.shape[1])))


class _DummyHFLM(nn.Module):
    def __init__(
        self,
        vocab: int = 64,
        d: int = 16,
        d_ff: int = 24,
        n_layers: int = 2,
        *,
        accept_pos: bool = True,
        t527: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.model = (
            _DummyTransformers527Backbone(vocab, d, d_ff)
            if t527
            else _DummyHFBackbone(vocab, d, d_ff, n_layers, accept_pos=accept_pos, device=device, dtype=dtype)
        )
        self.lm_head = nn.Linear(d, vocab, bias=True, device=device, dtype=dtype)
        self.config = SimpleNamespace(_commit_hash="dummy-rev-v80")


# ---------------------------------------------------------------------------
# 1. Dataset splits, B03/B04/B14 witnesses
# ---------------------------------------------------------------------------


def test_dataset_splits_dedup_witnesses_and_errors() -> None:
    assert len(HISTORICAL_MBPP_50_TASK_IDS_V80) == 50
    assert NineArmTrialConfigV80().historical_eval_ids == HISTORICAL_MBPP_50_TASK_IDS_V80
    assert canonical_prompt_hash_v80("  Write   a Function ") == canonical_prompt_hash_v80("write a function")
    assert canonical_code_ast_hash_v80("def f(x):\n    return x + 1\n") == canonical_code_ast_hash_v80(
        "def f(x): return x+1"
    )
    assert len(canonical_code_ast_hash_v80("def broken(:")) == 64

    he_row = normalize_coding_task_row_v80(
        {
            "task_id": "HumanEval/0",
            "prompt": "def f(x):\n",
            "canonical_solution": "    return x\n",
            "entry_point": "f",
            "test": "def check(fn): assert fn(1) == 1",
        },
        source_dataset="humaneval",
    )
    assert he_row["source_dataset"] == "humaneval" and "check(f)" in he_row["test_list"][0]
    mb_row = normalize_coding_task_row_v80(
        {"task_id": 11, "text": "Add", "code": "def add(a,b): return a+b", "test_imports": "import math"},
        source_dataset="mbpp",
    )
    assert mb_row["test_imports"] == ["import math"]

    san_test = [
        {
            "task_id": 11 + i,
            "prompt": f"Test task {i}",
            "code": f"def t{i}(x):\n    return x + {i}\n",
            "test_list": [f"assert t{i}(1) == {1 + i}"],
        }
        for i in range(6)
    ]
    san_val = [
        {
            "task_id": 511,
            "prompt": "Test task 0",
            "code": "def v_col(x): return x",
            "test_list": ["assert v_col(1)==1"],
        },
        {
            "task_id": 512,
            "prompt": "Val task A",
            "code": "def va(x):\n    return x * 2\n",
            "test_list": ["assert va(2)==4"],
        },
    ]
    full_val = [
        {"task_id": 512, "text": "Val task A", "code": "def va(x): return x * 2", "test_list": ["assert va(2)==4"]},
        {
            "task_id": 520,
            "text": "Donor screen 1",
            "code": "def ds1(x):\n    return x + 10\n",
            "test_list": ["assert ds1(1)==11"],
        },
    ]
    full_test = [
        {
            "task_id": 248,
            "text": "Hidden full test",
            "code": "def ft_dup(x):\n    return x + 99\n",
            "test_list": ["assert ft_dup(1)==100"],
        }
    ]
    full_train = [
        {
            "task_id": 704,
            "text": "Other",
            "code": "def ft_dup(x): return x + 99",
            "test_list": ["assert ft_dup(1)==100"],
        },
        {"task_id": 625, "text": "Other 2", "code": "def va(x): return x * 2", "test_list": ["assert va(2)==4"]},
        {
            "task_id": 719,
            "text": "Train dup A",
            "code": "def tr_d(x):\n    return x + 77\n",
            "test_list": ["assert tr_d(1)==78"],
        },
        {
            "task_id": 930,
            "text": "Train dup B",
            "code": "def tr_d(x): return x + 77",
            "test_list": ["assert tr_d(1)==78"],
        },
    ] + [
        {
            "task_id": 601 + i,
            "text": f"Clean train {i}",
            "code": f"def tr{i}(x):\n    y = x + {i}\n    return y\n",
            "test_list": [f"assert tr{i}(1)=={1 + i}"],
        }
        for i in range(10)
    ]

    splits = partition_disjoint_mbpp_splits_v80(
        mbpp_full_train=full_train,
        mbpp_full_val=full_val,
        mbpp_san_val=san_val,
        mbpp_san_test=list(san_test) + [san_test[0]],
        mbpp_full_test=full_test,
        min_test_tasks=4,
        max_test_tasks=10,
        historical_eval_ids=(11, 12),
        extra_test_tasks=[he_row],
    )
    assert len(splits.dedup_functional_test) == 7 and 11 not in splits.fresh_test_ids
    assert 704 in splits.removed_collisions["train_colliding_higher"]

    # B14: Changing a test assertion MUST change functional_test split hash!
    san_test_mod = [dict(r) for r in san_test]
    san_test_mod[0]["test_list"] = ["assert t0(99) == 99"]
    splits_mod = partition_disjoint_mbpp_splits_v80(
        mbpp_full_train=full_train,
        mbpp_full_val=full_val,
        mbpp_san_val=san_val,
        mbpp_san_test=san_test_mod,
        min_test_tasks=4,
        historical_eval_ids=(),
    )
    assert splits_mod.split_hashes["functional_test"] != splits.split_hashes["functional_test"]

    # B03: 5 distinct task_ids inside 1 connected component MUST fail min_test_tasks=3!
    one_comp = [
        {
            "task_id": 100 + i,
            "prompt": "Same task",
            "code": "def same(x): return x + 1",
            "test_list": ["assert same(1)==2"],
        }
        for i in range(5)
    ]
    with pytest.raises(ValueError, match="unique independent functional test components"):
        partition_disjoint_mbpp_splits_v80(
            mbpp_full_train=full_train,
            mbpp_full_val=full_val,
            mbpp_san_val=san_val,
            mbpp_san_test=one_comp,
            min_test_tasks=3,
        )

    # B04a: Prefix filter removes calibration prefix containing a functional-test formatted header!
    leak_hdr = '"""Test task 0"""\n# Example: assert t0(1) == 1\ndef t0(x):\n'
    filtered = _filter_leaking_code_prefixes_v80([leak_hdr, "def safe_fn(z):\n    return z * 7\n"], san_test)
    assert len(filtered) == 1 and "safe_fn" in filtered[0]

    # Standard error branches
    for kw in (
        dict(min_test_tasks=0),
        dict(min_test_tasks=2, internal_val_fraction=0.9),
        dict(min_test_tasks=4, max_test_tasks=2),
    ):
        with pytest.raises(ValueError):
            partition_disjoint_mbpp_splits_v80(
                mbpp_full_train=full_train, mbpp_full_val=full_val, mbpp_san_val=san_val, mbpp_san_test=san_test, **kw
            )
    with pytest.raises(ValueError, match="fewer than min_test_tasks"):
        partition_disjoint_mbpp_splits_v80(
            mbpp_full_train=full_train,
            mbpp_full_val=full_val,
            mbpp_san_val=san_val,
            mbpp_san_test=san_test[:2],
            min_test_tasks=5,
        )
    with pytest.raises(RuntimeError, match="Insufficient clean calibration"):
        partition_disjoint_mbpp_splits_v80(
            mbpp_full_train=full_train[:2],
            mbpp_full_val=full_val,
            mbpp_san_val=san_val,
            mbpp_san_test=san_test,
            min_test_tasks=3,
        )
    with pytest.raises(RuntimeError, match="Split leakage"):
        _assert_pairwise_disjoint_v80({"a": [san_test[0]], "b": [san_test[0]]})


# ---------------------------------------------------------------------------
# 2. Exact McNemar (including N03 extreme tail), GPU bootstrap, B01/B03 IUT
# ---------------------------------------------------------------------------


def test_stats_mcnemar_bootstrap_and_closed_loop_iut() -> None:
    assert exact_mcnemar_test_v80([True, False], [True, False])["exact_p_two_sided"] == 1.0
    mc8 = exact_mcnemar_test_v80([True] * 10, [True] * 2 + [False] * 8)
    assert math.isclose(mc8["exact_p_two_sided"], 2.0 / 256.0, rel_tol=1e-12)

    # N03 witness: (1075, 0) two-sided probability is 2^-1074 == 5e-324 (non-zero subnormal!)
    p_tail = _exact_binomial_tail_half(0, 1075, two_sided=True)
    assert p_tail == math.ldexp(1.0, -1074) and p_tail > 0.0
    assert _exact_binomial_tail_half(-1, 5) == 0.0 and _exact_binomial_tail_half(5, 5) == 1.0
    assert 0.0 <= _exact_binomial_tail_half(100, 1200, two_sided=True) < 1e-10
    with pytest.raises(ValueError):
        _exact_binomial_tail_half(0, -1)

    diff = torch.tensor([100.0] * 12 + [0.0] * 8, dtype=torch.float64)
    ci1 = paired_bootstrap_ci_v80(diff, n_bootstrap=400, seed=7, chunk_size=128)
    assert ci1["ci_low_pp"] > 0.0 and ci1["ci_low_pp"] <= ci1["mean_pp"] <= ci1["ci_high_pp"]
    real_t = torch.tensor([1.0] * 16 + [0.0] * 4, dtype=torch.float64)
    rand_m = torch.tensor([[1.0] * 6 + [0.0] * 14] * 5, dtype=torch.float64)
    rp = crossed_random_panel_bootstrap_v80(real_t, rand_m, n_bootstrap=300, seed=11, chunk_size=128)
    assert rp["k_seeds"] == 5 and rp["paired_ci95_pp"][0] > 0.0 and rp["crossed_ci95_pp"][0] > 0.0
    assert crossed_random_panel_bootstrap_v80(real_t, rand_m[:1], n_bootstrap=200, seed=11)["random_std_pct"] == 0.0

    def _rows(flags: list[bool]) -> list[dict[str, Any]]:
        return [{"task_id": i, "passed": flags[i], "syntax_valid": True} for i in range(len(flags))]

    # B03: 200+ tasks x 7 comparators PASS; 20 tasks or min_comparators=3 MUST FAIL confirmatory!
    st_ok = evaluate_nine_arm_statistics_v80(
        donor_results=_rows([True] * 180 + [False] * 20),
        before_results=_rows([True] * 60 + [False] * 140),
        real_results=_rows([True] * 150 + [False] * 50),
        random_results_by_seed={f"arm3_random_seed_{k}": _rows([True] * 60 + [False] * 140) for k in range(5)},
        recipient_only_results=_rows([True] * 60 + [False] * 140),
        n_bootstrap=250,
        seed=99,
        required_gates_passed=True,
        min_comparators=7,
    )
    assert st_ok["confirmatory_iut"]["confirmatory_superiority_passed"] is True

    st_small_n = evaluate_nine_arm_statistics_v80(
        donor_results=_rows([True] * 18 + [False] * 2),
        before_results=_rows([True] * 6 + [False] * 14),
        real_results=_rows([True] * 15 + [False] * 5),
        random_results_by_seed={f"arm3_random_seed_{k}": _rows([True] * 6 + [False] * 14) for k in range(5)},
        recipient_only_results=_rows([True] * 6 + [False] * 14),
        n_bootstrap=200,
        required_gates_passed=True,
        min_comparators=3,
    )
    assert st_small_n["confirmatory_iut"]["confirmatory_superiority_passed"] is False

    # B01/B03: Failed upstream gate OR fewer than 7 comparators (even with min_comparators=3!) MUST block!
    st_gate_fail = evaluate_nine_arm_statistics_v80(
        donor_results=_rows([True] * 180 + [False] * 20),
        before_results=_rows([True] * 60 + [False] * 140),
        real_results=_rows([True] * 150 + [False] * 50),
        random_results_by_seed={f"arm3_random_seed_{k}": _rows([True] * 60 + [False] * 140) for k in range(5)},
        recipient_only_results=_rows([True] * 60 + [False] * 140),
        n_bootstrap=200,
        required_gates_passed=False,
    )
    assert st_gate_fail["confirmatory_iut"]["confirmatory_superiority_passed"] is False
    st_few_cmp = evaluate_nine_arm_statistics_v80(
        donor_results=_rows([True] * 180 + [False] * 20),
        before_results=_rows([True] * 60 + [False] * 140),
        real_results=_rows([True] * 150 + [False] * 50),
        random_results_by_seed={"arm3_random_seed_0": _rows([True] * 60 + [False] * 140)},
        recipient_only_results=_rows([True] * 60 + [False] * 140),
        n_bootstrap=200,
        min_comparators=3,
    )
    assert st_few_cmp["confirmatory_iut"]["confirmatory_superiority_passed"] is False

    # Error branches
    for fn in (
        lambda: exact_mcnemar_test_v80([], []),
        lambda: paired_bootstrap_ci_v80(torch.zeros((2, 2))),
        lambda: paired_bootstrap_ci_v80(torch.zeros((4,)), n_bootstrap=10),
        lambda: paired_bootstrap_ci_v80(torch.zeros((4,)), chunk_size=0),
        lambda: paired_bootstrap_ci_v80(torch.zeros((4,)), alpha=0.8),
        lambda: crossed_random_panel_bootstrap_v80(torch.zeros((2, 2)), rand_m),
        lambda: crossed_random_panel_bootstrap_v80(real_t, rand_m[:, :5]),
        lambda: crossed_random_panel_bootstrap_v80(real_t, rand_m, n_bootstrap=10),
        lambda: _align_arm_vectors({}, "passed"),
        lambda: _align_arm_vectors({"a": []}, "passed"),
        lambda: _align_arm_vectors({"a": [{"task_id": 1, "passed": True}] * 2}, "passed"),
        lambda: _align_arm_vectors(
            {
                "a": [{"task_id": 1, "passed": True}, {"task_id": 2, "passed": False}],
                "b": [{"task_id": 1, "passed": True}] * 2,
            },
            "passed",
        ),
        lambda: _align_arm_vectors(
            {"a": [{"task_id": 1, "passed": True}], "b": [{"task_id": 2, "passed": True}]}, "passed"
        ),
        lambda: evaluate_nine_arm_statistics_v80(
            donor_results=_rows([True]),
            before_results=_rows([True]),
            real_results=_rows([True]),
            random_results_by_seed={},
            recipient_only_results=_rows([True]),
        ),
    ):
        with pytest.raises(ValueError):
            fn()


# ---------------------------------------------------------------------------
# 3. B08a/B08b UR12 witnesses, B09 stop-before-NaN, B10 T5.27 cache, N01
# ---------------------------------------------------------------------------


def test_ur12_argmax_ppl_witnesses_and_batched_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    usp73, _ = load_v73_transport_deps()
    torch.manual_seed(42)
    mod = _DummyHFLM(vocab=64, d=16, d_ff=24, n_layers=2).eval()
    w_head, b_head = mod.lm_head.weight, mod.lm_head.bias
    ev_ids = torch.tensor([3, 7, 15, 22, 31, 45, 52, 60], dtype=torch.int64)
    adapter = usp73.SkillPortAdapterV73(16, 4, ev_ids, vocab_size=64, dtype=torch.float32)
    with torch.no_grad():
        adapter.u_proj.copy_(torch.randn_like(adapter.u_proj) * 0.3)
        adapter.c_head.copy_(torch.randn_like(adapter.c_head) * 0.5)

    h = torch.randn((5, 16), dtype=torch.float32)
    for ad in (None, adapter):
        ref_id, ref_ok = chunked_greedy_next_token_v73(
            h, w_head, b_head=b_head, adapter=ad, vocab_chunk_size=16, return_valid=True
        )
        sr_id, sr_ok = single_read_chunked_argmax_v80(h, w_head, b_head=b_head, adapter=ad, vocab_chunk_size=16)
        assert torch.equal(ref_id, sr_id) and torch.equal(ref_ok, sr_ok)

    # B08a witnesses: BOTH cross-tile [0, -1, 1e-18, 1] AND in-tile [0, 1e-18, -1, 1] ties!
    for logits_vec in ([0.0, -1.0, 1e-18, 1.0], [0.0, 1e-18, -1.0, 1.0]):
        w_w = torch.zeros((4, 2), dtype=torch.float64)
        b_w = torch.tensor(logits_vec, dtype=torch.float64)
        h_w = torch.ones((1, 2), dtype=torch.float64)
        ad_w = usp73.SkillPortAdapterV73(2, 1, torch.tensor([3], dtype=torch.int64), vocab_size=4, dtype=torch.float64)
        with torch.no_grad():
            ad_w.u_proj.fill_(1.0)
            ad_w.c_head.fill_(-1.0)  # delta = (1+1)*(-1) = -2.0 on event 3
        ref_w, _ = chunked_greedy_next_token_v73(
            h_w, w_w, b_head=b_w, adapter=ad_w, vocab_chunk_size=2, return_valid=True
        )
        sr_w, ok_w = single_read_chunked_argmax_v80(h_w, w_w, b_head=b_w, adapter=ad_w, vocab_chunk_size=2)
        assert bool(ok_w.item()) and int(ref_w[0].item()) == 0 and int(sr_w[0].item()) == 0

    # B08b witness: 4 identical logits == 2^54 with adapter shift +1 on target -> exact PPL == 1 + 3*exp(-1)
    class _ConstHeadLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList()
            self.lm_head = nn.Linear(2, 4, bias=True, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.bias.fill_(float(2**54))

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            return torch.ones((int(ids.shape[0]), int(ids.shape[1]), 2), dtype=torch.float64)

    clm = _ConstHeadLM()
    ad_p = usp73.SkillPortAdapterV73(2, 1, torch.tensor([1], dtype=torch.int64), vocab_size=4, dtype=torch.float64)
    with torch.no_grad():
        ad_p.u_proj.fill_(0.5)
        ad_p.c_head.fill_(1.0)  # (1*0.5 + 1*0.5) * 1.0 = +1.0 on token 1
    ppl_res = evaluate_full_vocab_ppl_fast_v80(
        clm, [torch.tensor([[0, 1]], dtype=torch.int64)], adapter=ad_p, vocab_chunk_size=2, context_chunk_size=2
    )
    expected_ppl = 1.0 + 3.0 * math.exp(-1.0)
    assert abs(float(ppl_res["ppl"].item()) - expected_ppl) < 1e-12

    # B08b witness #2: [0, -1, 1, 1e16] with event 3 shift -2e16 -> exact PPL == 3.0!
    class _ExtremeShiftLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList()
            self.lm_head = nn.Linear(2, 4, bias=True, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.bias.copy_(torch.tensor([0.0, -1.0, 1.0, 1e16], dtype=torch.float64))

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            return torch.ones((int(ids.shape[0]), int(ids.shape[1]), 2), dtype=torch.float64)

    ad_ext = usp73.SkillPortAdapterV73(2, 1, torch.tensor([3], dtype=torch.int64), vocab_size=4, dtype=torch.float64)
    with torch.no_grad():
        ad_ext.u_proj.fill_(1.0)
        ad_ext.c_head.fill_(-1e16)  # (1+1)*(-1e16) = -2e16
    ppl_ext = evaluate_full_vocab_ppl_fast_v80(
        _ExtremeShiftLM(), [torch.tensor([[1, 0]], dtype=torch.int64)], adapter=ad_ext, vocab_chunk_size=2
    )
    assert abs(float(ppl_ext["ppl"].item()) - 3.0) < 1e-12

    # N01 validation errors (including inconsistent same-shaped prevalidated lookup tensors!)
    with pytest.raises(ValueError):
        single_read_chunked_argmax_v80(torch.zeros((2, 16), dtype=torch.int64), w_head)
    with pytest.raises(ValueError):
        single_read_chunked_argmax_v80(h, w_head, b_head=torch.zeros((10,)))
    with pytest.raises(ValueError):
        single_read_chunked_argmax_v80(
            h, w_head, adapter=adapter, prevalidated=(None, None, torch.ones((), dtype=torch.bool))
        )
    bad_ev = torch.arange(0, int(adapter.num_events), dtype=torch.int64)
    bad_mask = torch.zeros((64,), dtype=torch.bool).scatter_(0, bad_ev, True)
    with pytest.raises(ValueError, match="inconsistent"):
        single_read_chunked_argmax_v80(
            h, w_head, adapter=adapter, prevalidated=(bad_ev, bad_mask, torch.ones((), dtype=torch.bool))
        )

    # B10: Transformers 5.27+ `cache=` backbone (warning-free under -Werror!) + legacy + mini
    mod_527 = _DummyHFLM(vocab=64, d=16, d_ff=24, t527=True).eval()
    p_list = [torch.tensor([[2, 3, 4, 5]], dtype=torch.int64), torch.tensor([[6, 7]], dtype=torch.int64)]
    b527 = batched_greedy_decode_v80(
        mod_527, p_list, max_new_tokens=4, batch_size=2, eos_token_id=0, vocab_chunk_size=16
    )
    s527 = greedy_decode_chunked_v73(
        mod_527, p_list[0], max_new_tokens=4, eos_token_id=0, vocab_chunk_size=16, return_details=True
    )
    assert torch.equal(b527[0]["tokens"], s527["tokens"])

    b_res = batched_greedy_decode_v80(
        mod,
        p_list,
        max_new_tokens=6,
        batch_size=2,
        adapter=adapter,
        eos_token_id=0,
        vocab_chunk_size=16,
        sync_check_interval=2,
    )
    for i, p_t in enumerate(p_list):
        s_res = greedy_decode_chunked_v73(
            mod, p_t, max_new_tokens=6, adapter=adapter, eos_token_id=0, vocab_chunk_size=16, return_details=True
        )
        assert torch.equal(b_res[i]["tokens"], s_res["tokens"])

    mod_nopos = _DummyHFLM(vocab=64, d=16, d_ff=24, n_layers=2, accept_pos=False).eval()
    assert (
        len(
            batched_greedy_decode_v80(
                mod_nopos, p_list, max_new_tokens=4, batch_size=2, eos_token_id=None, vocab_chunk_size=16
            )
        )
        == 2
    )
    assert batched_greedy_decode_v80(mod, []) == []
    mini = usp73.MiniDenseAttentionTargetV73(vocab_size=64, hidden_size=16, num_layers=2, dtype=torch.float32).eval()
    assert (
        len(
            batched_greedy_decode_v80(mini, p_list, max_new_tokens=4, batch_size=2, eos_token_id=0, vocab_chunk_size=16)
        )
        == 2
    )

    # Fast PPL parity (including multi-batch equal-length packing + trailing shorter tail!) & error branches
    batches = [
        torch.randint(0, 64, (1, 10), dtype=torch.int64),
        torch.randint(0, 64, (1, 10), dtype=torch.int64),
        torch.randint(0, 64, (1, 6), dtype=torch.int64),
    ]
    for ad in (None, adapter):
        p_ref = evaluate_full_vocab_ppl_v73(mod, batches, adapter=ad, vocab_chunk_size=16, context_chunk_size=8)
        p_fast = evaluate_full_vocab_ppl_fast_v80(mod, batches, adapter=ad, vocab_chunk_size=16, context_chunk_size=8)
        assert abs(float(p_ref["nll"].item()) - float(p_fast["nll"].item())) < 1e-6
    with pytest.raises(ValueError):
        evaluate_full_vocab_ppl_fast_v80(mod, [])
    with pytest.raises(ValueError):
        evaluate_full_vocab_ppl_fast_v80(mod, [torch.zeros((1, 1), dtype=torch.int64)])

    # Batched endpoint capture parity
    tok_prompts = [
        (torch.tensor([[1, 2, 3, 4]], dtype=torch.int64), torch.ones((1, 4), dtype=torch.int64)),
        (torch.tensor([[5, 6]], dtype=torch.int64), None),
    ]
    c_ref = capture_endpoint_layer_and_event_tensors_v73(
        mod, tok_prompts, ev_ids, [0, 1], capture_ffn_inputs=True, vocab_chunk_size=16
    )
    c_bat = capture_endpoint_batched_v80(
        mod, tok_prompts, ev_ids, [0, 1], capture_ffn_inputs=True, vocab_chunk_size=16, batch_size=2
    )
    assert torch.allclose(c_ref["final_hidden"], c_bat["final_hidden"], atol=1e-5)
    with pytest.raises(ValueError):
        capture_endpoint_batched_v80(mod, [], ev_ids, [])

    # B09 witness: Stop boundary at token 8 followed by nonfinite step 9 stays VALID!
    class _TokStop:
        eos_token_id = 99
        pad_token_id = 99

        def __call__(self, _s: str, **_: Any) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2]], dtype=torch.int64)}

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            pieces = ["    return x + 1\n", "    # ", "a", "b", "c", "d", "e", "\nassert f(1)==2"]
            return "".join(pieces[i] if 0 <= i < len(pieces) else "" for i in ids)

    monkeypatch.setattr(
        "chord_v80.skill_porting.validation_gate.batched_greedy_decode_v80",
        lambda *a, **kw: [
            {
                "tokens": torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, -1]], dtype=torch.int64),
                "step_valid": torch.tensor([True] * 8 + [False]),
                "length": torch.tensor(8, dtype=torch.int64),
                "valid": torch.tensor(False),
                "finished": torch.tensor(True),
            }
        ],
    )
    b09_rows = evaluate_tasks_batched_v80(
        mod,
        _TokStop(),
        [{"task_id": 1, "prompt": "inc", "code": "def f(x):\n    return x+1\n", "test_list": ["assert f(1)==2"]}],
    )
    assert b09_rows[0]["error_type"] != "NonfiniteDecodeLogits" and b09_rows[0]["passed"] is True

    # Stop reconstruction & CUDAGraph runner eager/clear paths
    assert reconstruct_mbpp_stop_ids_v80(_TokStop(), [0, 1]) == [0, 1]
    runner = _CUDAGraphArgmaxRunner(max_entries=1)
    t_out, ok_out = runner.run(
        h,
        w_head,
        b_head=b_head,
        adapter=None,
        vocab_chunk_size=16,
        prevalidated=(None, None, torch.ones((), dtype=torch.bool)),
    )
    assert ok_out.all() and t_out.shape == (5,)
    runner.clear()


# ---------------------------------------------------------------------------
# 4. Arm 4 & Arm 3a..3e controls (B05/B06/B14/N02)
# ---------------------------------------------------------------------------


def test_controls_matching_rank_deficiency_and_validation_gates() -> None:
    usp73, _ = load_v73_transport_deps()
    torch.manual_seed(77)
    mod = _DummyHFLM(vocab=48, d=12, d_ff=16, n_layers=2).eval()
    ev_ids = torch.arange(2, 14, dtype=torch.int64)
    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=12,
        num_graft_layers=2,
        adapter_rank=3,
        adapter_k_block_size=6,
        vocab_chunk_size=16,
        jacobi_sweeps=8,
        power_iters=4,
    )

    # Pure-GPU SPD solves & B06 zero-design fail-closed
    a_spd = torch.eye(4, dtype=torch.float64) * 3.0 + 0.2 * torch.ones((4, 4), dtype=torch.float64)
    x_s, ok_s = _spd_solve_jacobi_f64(a_spd, torch.ones((4, 2), dtype=torch.float64))
    assert bool(ok_s.item()) and torch.allclose(a_spd @ x_s, torch.ones((4, 2), dtype=torch.float64), atol=1e-8)
    x_b, ok_b = _pure_batched_spd_cholesky_solve_f64(
        a_spd.unsqueeze(0).repeat(3, 1, 1), torch.ones((3, 4, 1), dtype=torch.float64)
    )
    assert bool(ok_b.item()) and torch.allclose(a_spd @ x_b[0], torch.ones((4, 1), dtype=torch.float64), atol=1e-10)
    _, ok_z = _project_rank_and_frob_f64(
        torch.zeros((6, 4), dtype=torch.float64), 2, torch.tensor(1.0, dtype=torch.float64)
    )
    assert not bool(ok_z.item())

    snap = capture_ffn_weights_v80(mod, [0, 1])
    with torch.no_grad():
        # Faithful low-rank (rank=3 <= n_skill_fit=6) FFN intervention matching Stage 1 structure
        u_dw = torch.randn((12, 3)) * 0.25
        v_dw = torch.randn((16, 3)) * 0.25
        mod.model.layers[1].mlp.down_proj.weight.add_(u_dw @ v_dw.transpose(0, 1))
    ad_real = usp73.SkillPortAdapterV73(12, 3, ev_ids, vocab_size=48, dtype=torch.float32)
    with torch.no_grad():
        ad_real.u_proj.copy_(torch.randn_like(ad_real.u_proj) * 0.2)
        ad_real.c_head.copy_(torch.randn_like(ad_real.c_head) * 0.4)

    # B14: hash_arm_state_v80 sensitive to event_token_ids AND FP64 sub-FP32 delta
    h1 = hash_arm_state_v80(mod, [0, 1], ad_real)
    ad_ev2 = usp73.SkillPortAdapterV73(
        12, 3, torch.arange(3, 15, dtype=torch.int64), vocab_size=48, dtype=torch.float32
    )
    with torch.no_grad():
        ad_ev2.u_proj.copy_(ad_real.u_proj)
        ad_ev2.c_head.copy_(ad_real.c_head)
    assert hash_arm_state_v80(mod, [0, 1], ad_ev2) != h1

    # Distinct final tokens across 6 skill prompts so Y_s2 has full rank >= 3
    fit_prompts = [
        (
            torch.tensor([[2 + i, 10 + i, 15 + i, 20 + i, 2 + i]], dtype=torch.int64),
            torch.ones((1, 5), dtype=torch.int64),
        )
        for i in range(6)
    ] + [(torch.randint(15, 44, (1, 5), dtype=torch.int64), torch.ones((1, 5), dtype=torch.int64)) for _ in range(6)]
    cap_fit = capture_endpoint_batched_v80(mod, fit_prompts[:6], ev_ids, [], vocab_chunk_size=16, batch_size=4)
    budget = extract_real_intervention_budget_v80(snap, mod, ad_real, cap_fit["final_hidden"], jacobi_sweeps=8)
    assert (
        budget["layers"][0]["active"] is False
        and budget["layers"][1]["active"] is True
        and budget["adapter_active"] is True
    )

    # B05b: Singleton prompt (T=1) MUST raise ValueError!
    bad_prompts = [(torch.tensor([[3]], dtype=torch.int64), torch.ones((1, 1), dtype=torch.int64))] + fit_prompts[1:]
    with pytest.raises(ValueError, match="length 1 < 2"):
        fit_recipient_only_matched_v80(
            mod, target_fit_prompts=bad_prompts, n_skill_fit=6, target_event_ids=ev_ids, budget=budget, cfg=cfg
        )

    # B05c: Arm 4 matches Stage 2 norm on COMMON full code_fit prompts!
    restore_ffn_weights_v80(mod, snap)
    arm4 = fit_recipient_only_matched_v80(
        mod,
        target_fit_prompts=fit_prompts,
        n_skill_fit=6,
        target_event_ids=ev_ids,
        budget=budget,
        cfg=cfg,
        eta=0.25,
        batch_size=4,
    )
    assert (
        arm4["matched_ok"] is True
        and arm4["layer_budgets"][1]["deployed_rank_dtype_tol"] == 3
        and arm4["layer_budgets"][1]["rel_err"] < 1e-2
        and arm4["layer_budgets"][1]["spec_rel_err"] < 1e-2
        and arm4["adapter_budget"]["rel_err"] < 1e-2
    )
    # B05/B06: Zero budget & failed budget SVD MUST fail closed (matched_ok=False) in BOTH control builders!
    zero_bud = {
        "layers": {
            0: {
                "active": False,
                "frob_t": torch.zeros((), dtype=torch.float64),
                "frob_norm": 0.0,
                "rank": 0,
                "sigmas": torch.zeros((0,), dtype=torch.float64),
                "ok_t": torch.tensor(True),
            }
        },
        "adapter_active": False,
        "adapter_frob_t": torch.zeros((), dtype=torch.float64),
        "adapter_frob_norm": 0.0,
        "adapter_rank": 0,
        "adapter_sigmas": torch.zeros((0,), dtype=torch.float64),
        "adapter_ok_t": torch.tensor(True),
        "all_budget_svds_ok": True,
        "budget_is_zero": True,
    }
    restore_ffn_weights_v80(mod, snap)
    assert (
        fit_recipient_only_matched_v80(
            mod, target_fit_prompts=fit_prompts, n_skill_fit=6, target_event_ids=ev_ids, budget=zero_bud, cfg=cfg
        )["matched_ok"]
        is False
    )
    assert (
        build_matched_random_control_v80(
            mod,
            target_fit_prompts=fit_prompts,
            n_skill_fit=6,
            target_event_ids=ev_ids,
            budget=zero_bud,
            cfg=cfg,
            control_seed=5,
        )["matched_ok"]
        is False
    )
    bad_svd_bud = dict(budget, all_budget_svds_ok=False)
    restore_ffn_weights_v80(mod, snap)
    assert (
        build_matched_random_control_v80(
            mod,
            target_fit_prompts=fit_prompts,
            n_skill_fit=6,
            target_event_ids=ev_ids,
            budget=bad_svd_bud,
            cfg=cfg,
            control_seed=6,
        )["matched_ok"]
        is False
    )

    # B05a witness: Identical final-token labels collapse Y_s2 to rank 1 -> matched_ok MUST be False!
    collapsed_prompts = [
        (torch.tensor([[2 + i, 10 + i, 15 + i, 20 + i, 2]], dtype=torch.int64), torch.ones((1, 5), dtype=torch.int64))
        for i in range(6)
    ] + fit_prompts[6:]
    restore_ffn_weights_v80(mod, snap)
    arm4_col = fit_recipient_only_matched_v80(
        mod,
        target_fit_prompts=collapsed_prompts,
        n_skill_fit=6,
        target_event_ids=ev_ids,
        budget=budget,
        cfg=cfg,
        eta=0.25,
        batch_size=4,
    )
    assert arm4_col["matched_ok"] is False and arm4_col["adapter_budget"]["ok"] is False

    # Arm 3a..3b matched controls + B06 rank-deficient carrier MUST report matched_ok=False!
    restore_ffn_weights_v80(mod, snap)
    r0 = build_matched_random_control_v80(
        mod,
        target_fit_prompts=fit_prompts,
        n_skill_fit=6,
        target_event_ids=ev_ids,
        budget=budget,
        cfg=cfg,
        control_seed=101,
        batch_size=4,
    )
    restore_ffn_weights_v80(mod, snap)
    r1 = build_matched_random_control_v80(
        mod,
        target_fit_prompts=fit_prompts,
        n_skill_fit=6,
        target_event_ids=ev_ids,
        budget=budget,
        cfg=cfg,
        control_seed=202,
        batch_size=4,
    )
    assert r0["matched_ok"] is True and r0["artifact_sha256"] != r1["artifact_sha256"]
    dup_prompts = [fit_prompts[0]] * 6 + fit_prompts[6:]
    restore_ffn_weights_v80(mod, snap)
    r_def = build_matched_random_control_v80(
        mod,
        target_fit_prompts=dup_prompts,
        n_skill_fit=6,
        target_event_ids=ev_ids,
        budget=budget,
        cfg=cfg,
        control_seed=303,
        batch_size=4,
    )
    assert r_def["matched_ok"] is False and r_def["adapter_budget"]["ok"] is False

    # N02: Validation gates order-invariant by task_id & reject inf/negative PPL!
    d_rows = [{"task_id": i, "passed": True, "syntax_valid": True} for i in range(8)]
    b_rows = [{"task_id": i, "passed": False, "syntax_valid": True} for i in range(8)]
    assert evaluate_donor_eligibility_v80(d_rows, list(reversed(b_rows)))["donor_eligible"] is True
    tcfg = NineArmTrialConfigV80(min_test_tasks=2, n_random_seeds=2, n_bootstrap=200)
    vg_bad_ppl = evaluate_validation_acceptance_gate_v80(
        before_val_results=b_rows,
        candidate_val_results=list(reversed(d_rows)),
        combined_prose_kl=0.0,
        before_prose_ppl=float("inf"),
        candidate_prose_ppl=-1.0,
        before_code_ppl=10.0,
        candidate_code_ppl=10.0,
        ur12_verified=True,
        trial_cfg=tcfg,
    )
    assert vg_bad_ppl["accepted"] is False
    assert execute_sandbox_batch_v80([]) == []
    assert (
        execute_sandbox_batch_v80([("def f(x): return x+1", ["assert f(1)==2"], "")], max_workers=1)[0]["passed"]
        is True
    )
    assert (
        execute_sandbox_batch_v80([("def f(x): return x+1", ["assert f(1)==2"], "")], max_workers=2)[0]["passed"]
        is True
    )


# ---------------------------------------------------------------------------
# 5. End-to-End 9-arm trial (B01/B02/B07/B13/B14/N05) + 4-dtype FakeCUDA (B11)
# ---------------------------------------------------------------------------


def test_nine_arm_trial_closed_loop_restoration_cli_and_ozaki(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    usp73, _ = load_v73_transport_deps()
    torch.manual_seed(88)
    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    mod_a = usp73.MiniHybridGatedDeltaSourceV73(
        vocab_size=128, hidden_size=24, num_layers=2, dtype=torch.float32
    ).eval()
    mod_b = usp73.MiniDenseAttentionTargetV73(vocab_size=96, hidden_size=16, num_layers=2, dtype=torch.float32).eval()

    mbpp_train = [
        {
            "task_id": 601 + i,
            "text": f"Train p{i}",
            "code": f"def add(a, b):\n    x = a + {i}\n    y = b + {i + 1}\n    return x + y\n",
            "test_list": ["assert add(1, 2) == 3"],
        }
        for i in range(16)
    ]
    mbpp_full_val = [
        {
            "task_id": 520 + i,
            "text": f"Screen p{i}",
            "code": f"def inc(n):\n    r = n + {i}\n    return r\n",
            "test_list": [f"assert inc(1) == {1 + i}"],
        }
        for i in range(2)
    ]
    mbpp_san_val = [
        {
            "task_id": 511 + i,
            "prompt": f"FVal p{i}",
            "code": f"def sq(x):\n    r = x * x + {i}\n    return r\n",
            "test_list": [f"assert sq(2) == {4 + i}"],
        }
        for i in range(2)
    ]
    mbpp_san_test = [
        {
            "task_id": 11 + i,
            "prompt": f"Test p{i}",
            "code": f"def mul(a, b):\n    r = a * b + {i}\n    return r\n",
            "test_list": [f"assert mul(2, 3) == {6 + i}"],
        }
        for i in range(4)
    ]
    wt_train = [
        f"the data word {i} and text line {i + 10} from val {i + 20} is code with list res min max add mul"
        for i in range(16)
    ]
    wt_val = [
        f"the text line {i + 50} and data word {i + 60} from res {i + 70} is val with list code min max add mul"
        for i in range(16)
    ]

    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=24,
        num_graft_layers=1,
        ffn_base_lambda_grid=(1.0,),
        ffn_alpha_grid=(0.5,),
        adapter_rank=4,
        adapter_lambda_grid=(0.0, 1.0),
        adapter_k_block_size=12,
        vocab_chunk_size=32,
        context_chunk_size=16,
        jacobi_sweeps=6,
        power_iters=4,
        max_new_tokens=4,
    )
    pristine_snap = capture_ffn_weights_v80(mod_b, [1])

    # B01 + B07: Default strict mode blocks test panel when donor_eligible/val_gate fail AND restores pristine weights!
    tcfg_strict = NineArmTrialConfigV80(
        min_test_tasks=3,
        n_random_seeds=2,
        decode_batch_size=2,
        sync_check_interval=2,
        sandbox_workers=1,
        n_bootstrap=200,
        historical_eval_ids=(11,),
        allow_unqualified_diagnostic_eval=False,
    )
    rep_blk = run_nine_arm_skill_trial_v80(
        mod_a,
        mod_b,
        tok_a,
        tok_b,
        mbpp_full_train=mbpp_train,
        mbpp_full_val=mbpp_full_val,
        mbpp_san_val=mbpp_san_val,
        mbpp_san_test=mbpp_san_test,
        wt_train=wt_train,
        wt_val=wt_val,
        source_hf="syn/a",
        target_hf="syn/b",
        cfg=cfg,
        trial_cfg=tcfg_strict,
        n_fit=4,
        n_val=3,
        eval_ppl_tokens=24,
        seq_len=8,
        seed=321,
    )
    assert rep_blk["test_panel_opened"] is False and rep_blk["confirmatory_superiority_passed"] is False
    assert rep_blk["protocol"]["prompt_exposes_first_assertion_example"] is True
    assert rep_blk["provenance"]["dataset_splits"] == rep_blk["splits"]["split_hashes"]
    assert torch.equal(mod_b.ffns[1].down_proj.weight, pristine_snap[1])

    # Diagnostic override evaluates all 9 arms while keeping confirmatory_superiority_passed=False!
    tcfg_diag = NineArmTrialConfigV80(
        min_test_tasks=3,
        n_random_seeds=2,
        decode_batch_size=2,
        sync_check_interval=2,
        sandbox_workers=2,
        n_bootstrap=200,
        historical_eval_ids=(11,),
        allow_unqualified_diagnostic_eval=True,
    )
    out_json = tmp_path / "trial_v80.json"
    rep = run_nine_arm_skill_trial_v80(
        mod_a,
        mod_b,
        tok_a,
        tok_b,
        mbpp_full_train=mbpp_train,
        mbpp_full_val=mbpp_full_val,
        mbpp_san_val=mbpp_san_val,
        mbpp_san_test=mbpp_san_test,
        wt_train=wt_train,
        wt_val=wt_val,
        source_hf="syn/a",
        target_hf="syn/b",
        cfg=cfg,
        trial_cfg=tcfg_diag,
        n_fit=4,
        n_val=3,
        eval_ppl_tokens=24,
        seq_len=8,
        output_json=str(out_json),
        seed=321,
    )
    assert rep["schema_version"] == FUNCTIONAL_SKILL_TRIAL_SCHEMA_V80 and out_json.is_file()
    assert rep["test_panel_opened"] is True and rep["confirmatory_superiority_passed"] is False
    assert "ur12_adapter_verification" in rep and "arm4_recipient_only_matched" in rep["arms"]
    assert torch.equal(mod_b.ffns[1].down_proj.weight, pristine_snap[1])

    # B07: Injected exception mid-trial MUST still restore pristine recipient weights!
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("injected mid-trial crash")

    monkeypatch.setattr("chord_v80.skill_porting.trial_runner.build_matched_random_control_v80", _boom)
    with pytest.raises(RuntimeError, match="injected mid-trial crash"):
        run_nine_arm_skill_trial_v80(
            mod_a,
            mod_b,
            tok_a,
            tok_b,
            mbpp_full_train=mbpp_train,
            mbpp_full_val=mbpp_full_val,
            mbpp_san_val=mbpp_san_val,
            mbpp_san_test=mbpp_san_test,
            wt_train=wt_train,
            wt_val=wt_val,
            source_hf="syn/a",
            target_hf="syn/b",
            cfg=cfg,
            trial_cfg=tcfg_diag,
            n_fit=4,
            n_val=3,
            eval_ppl_tokens=24,
            seq_len=8,
            seed=321,
        )
    assert torch.equal(mod_b.ffns[1].down_proj.weight, pristine_snap[1])

    # B03 CLI guards: --trial-v80 rejects --n-mbpp < 200 and --n-random-seeds < 5
    for bad_cli in (
        ["--source-hf", "org/a", "--target-hf", "org/b", "--trial-v80", "--n-mbpp", "6"],
        ["--source-hf", "org/a", "--target-hf", "org/b", "--trial-v80", "--n-random-seeds", "1"],
    ):
        with pytest.raises(SystemExit):
            facade_v73.main(bad_cli)

    # B13 witness: facade unconditionally overwrites preexisting CUBLAS_EMULATE_DOUBLE_PRECISION=0!
    env = dict(os.environ)
    env["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "0"
    env["CUBLAS_EMULATION_STRATEGY"] = "default"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import os, benchmarks.v7_0_transport.real_code_skill_porting_v73; "
            "print(os.environ['CUBLAS_EMULATE_DOUBLE_PRECISION'], os.environ['CUBLAS_EMULATION_STRATEGY'])",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "1 performant"

    # Fail-closed CPU + mocked live CUDA run_live_hf_nine_arm_trial_v80
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        run_live_hf_nine_arm_trial_v80("org/a", "org/b", cfg=cfg, trial_cfg=tcfg_strict)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        facade_v73._run_live_hf_real_code_port("org/a", "org/b", cfg=cfg)

    _, _, _, lp_t = parse_and_validate_cli_v73(["--source-hf", "org/a", "--target-hf", "org/b", "--trial-v80"])
    assert lp_t["trial_v80"] is True and lp_t["n_random_seeds"] == 5

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    fake_tr = ModuleType("transformers")

    class _FAT:
        @staticmethod
        def from_pretrained(name: str, trust_remote_code: bool = False) -> Any:
            return tok_a if name == "org/a" else tok_b

    class _FAM:
        @staticmethod
        def from_pretrained(name: str, torch_dtype: Any = None, trust_remote_code: bool = False) -> Any:
            m = mod_a if name == "org/a" else mod_b
            monkeypatch.setattr(m, "to", lambda _dev: m)
            return m

    fake_tr.AutoTokenizer = _FAT  # type: ignore[attr-defined]
    fake_tr.AutoModelForCausalLM = _FAM  # type: ignore[attr-defined]
    fake_ds = ModuleType("datasets")

    def _fds(name: str, subset: str, split: str, revision: str | None = None) -> Any:
        if "wikitext" in name:
            return [{"text": t} for t in (wt_train if split == "train" else wt_val)]
        if subset == "sanitized":
            return mbpp_san_val if split == "validation" else mbpp_san_test
        return mbpp_train if split == "train" else (mbpp_full_val if split == "validation" else [])

    fake_ds.load_dataset = _fds  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tr)
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    live_out = tmp_path / "live_trial.json"
    live_rep = run_live_hf_nine_arm_trial_v80(
        "org/a",
        "org/b",
        cfg=cfg,
        trial_cfg=tcfg_strict,
        n_fit=4,
        n_val=3,
        eval_ppl_tokens=24,
        output_json=str(live_out),
        seed=321,
    )
    assert live_rep["gpu_telemetry"] is not None and live_out.is_file()

    # B12 + #1409 witness: monitor_start(0%) + 1 periodic tick(0%) must NOT false-trigger,
    # while sustained low GPU utilization triggers Rule 3 stop-and-fix fail-closed RuntimeError!
    class _ColdStartOkMonitor:
        def __init__(self, **_kw: Any) -> None:
            self.samples = [
                {"stage": "monitor_start", "available": True, "gpu_util_pct": 0.0, "vram_used_mib": 100.0},
                {"stage": "periodic_tick_1", "available": True, "gpu_util_pct": 0.0, "vram_used_mib": 1000.0},
                {"stage": "periodic_tick_2", "available": True, "gpu_util_pct": 95.0, "vram_used_mib": 1000.0},
                {"stage": "monitor_stop", "available": True, "gpu_util_pct": 0.0, "vram_used_mib": 1000.0},
            ]

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _LowUtilMonitor:
        def __init__(self, **_kw: Any) -> None:
            self.samples = [
                {"stage": "periodic_tick_1", "available": True, "gpu_util_pct": 95.0, "vram_used_mib": 1000.0},
                {"stage": "periodic_tick_2", "available": True, "gpu_util_pct": 3.0, "vram_used_mib": 1000.0},
                {"stage": "periodic_tick_3", "available": True, "gpu_util_pct": 3.0, "vram_used_mib": 1000.0},
                {
                    "stage": "periodic_tick_4",
                    "available": True,
                    "gpu_util_pct": 3.0,
                    "vram_used_mib": 1000.0,
                    "stop_and_fix_triggered": True,
                },
            ]

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    with monkeypatch.context() as mp_ok_mon:
        mp_ok_mon.setattr("chord_v80.reasoning_anatomy.GPUMonitorThreadV80", _ColdStartOkMonitor)
        ok_mon_rep = run_live_hf_nine_arm_trial_v80(
            "org/a", "org/b", cfg=cfg, trial_cfg=tcfg_strict, n_fit=4, n_val=3, eval_ppl_tokens=24, seed=321
        )
        assert ok_mon_rep["gpu_telemetry"]["stop_and_fix_triggered"] is False
        assert ok_mon_rep["gpu_telemetry"]["max_low_util_streak"] == 1

    with monkeypatch.context() as mp_mon:
        mp_mon.setattr("chord_v80.reasoning_anatomy.GPUMonitorThreadV80", _LowUtilMonitor)
        with pytest.raises(RuntimeError, match="stop-and-fix"):
            run_live_hf_nine_arm_trial_v80(
                "org/a", "org/b", cfg=cfg, trial_cfg=tcfg_strict, n_fit=4, n_val=3, eval_ppl_tokens=24, seed=321
            )

    # #1409 bit-exact SHA-256 witness vs legacy UntypedStorage bytes + empty tensor guard
    import hashlib as _hl

    from chord_v80.skill_porting.recipient_control import _update_sha256_tensor_bytes

    t_chk = torch.randn((3, 5), dtype=torch.float64)
    h_fast, h_ref = _hl.sha256(), _hl.sha256()
    _update_sha256_tensor_bytes(h_fast, t_chk)
    h_ref.update(bytes(t_chk.contiguous().untyped_storage()))
    assert h_fast.hexdigest() == h_ref.hexdigest()
    h_empty = _hl.sha256()
    _update_sha256_tensor_bytes(h_empty, torch.empty((0,), dtype=torch.float64))
    assert h_empty.hexdigest() == _hl.sha256().hexdigest()
    monkeypatch.setattr(facade_v73, "run_live_hf_nine_arm_trial_v80", lambda *a, **kw: live_rep)
    assert (
        facade_v73.main(
            ["--source-hf", "org/a", "--target-hf", "org/b", "--trial-v80", "--n-mbpp", "257", "--n-random-seeds", "5"]
        )
        == 0
    )


def test_strict_fakecuda_four_dtype_purity_all_v80_paths() -> None:
    """B11: Comprehensive 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA purity across ALL new P1 kernels!"""
    usp73, _ = load_v73_transport_deps()

    def _run_all(device: torch.device, dtype: torch.dtype) -> None:
        mod = _DummyHFLM(vocab=32, d=8, d_ff=12, n_layers=2, device=device, dtype=dtype).eval()
        w, b = mod.lm_head.weight, mod.lm_head.bias
        h = torch.randn((4, 8), device=device, dtype=dtype)
        ev = torch.arange(1, 7, device=device, dtype=torch.int64)
        ad = usp73.SkillPortAdapterV73(8, 2, ev, vocab_size=32, device=device, dtype=dtype)
        single_read_chunked_argmax_v80(h, w, b_head=b, adapter=ad, vocab_chunk_size=16)
        # B11: chunk_size=1 MUST allocate ZERO [B, V] tensors across all 4 dtypes!
        single_read_chunked_argmax_v80(h, w, b_head=b, adapter=ad, vocab_chunk_size=1)
        evaluate_full_vocab_ppl_fast_v80(
            mod, [torch.randint(0, 32, (2, 5), device=device, dtype=torch.int64)], adapter=ad, vocab_chunk_size=16
        )
        p_t = [
            (
                torch.randint(1, 30, (1, 4), device=device, dtype=torch.int64),
                torch.ones((1, 4), device=device, dtype=torch.int64),
            )
            for _ in range(4)
        ]
        capture_endpoint_batched_v80(mod, p_t, ev, [1], capture_ffn_inputs=True, vocab_chunk_size=16, batch_size=2)
        batched_greedy_decode_v80(
            mod,
            [p_t[0][0], p_t[1][0]],
            max_new_tokens=2,
            batch_size=2,
            adapter=ad,
            vocab_chunk_size=16,
            sync_check_interval=0,
        )
        _spd_solve_jacobi_f64(
            torch.eye(4, device=device, dtype=torch.float64) * 2.0,
            torch.ones((4, 2), device=device, dtype=torch.float64),
            sweeps=4,
        )
        _pure_batched_spd_cholesky_solve_f64(
            torch.eye(3, device=device, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1),
            torch.ones((2, 3, 1), device=device, dtype=torch.float64),
        )
        _thin_svd_via_jacobi_f64(torch.randn((6, 4), device=device, dtype=dtype), 2, sweeps=4)
        _dual_protected_ridge_f64(
            torch.randn((4, 8), device=device, dtype=dtype),
            torch.randn((4, 8), device=device, dtype=dtype),
            torch.randn((4, 6), device=device, dtype=dtype),
            base_lambda=1.0,
            solve_reg=1e-4,
            sweeps=4,
        )
        _project_rank_and_frob_f64(
            torch.randn((6, 4), device=device, dtype=dtype),
            2,
            torch.ones((), device=device, dtype=torch.float64),
            sweeps=4,
        )
        _measure_matrix_rank_and_frob_f64(torch.randn((6, 4), device=device, dtype=dtype), dtype, sweeps=4)
        snap = capture_ffn_weights_v80(mod, [1])
        budget = extract_real_intervention_budget_v80(
            snap, mod, ad, torch.randn((4, 8), device=device, dtype=dtype), jacobi_sweeps=4
        )
        cfg = RealCodePortConfigV73(
            k_shared_code_tokens=6,
            num_graft_layers=1,
            adapter_rank=2,
            adapter_k_block_size=4,
            vocab_chunk_size=16,
            jacobi_sweeps=4,
            power_iters=2,
        )
        fit_recipient_only_matched_v80(
            mod, target_fit_prompts=p_t, n_skill_fit=2, target_event_ids=ev, budget=budget, cfg=cfg, batch_size=2
        )
        build_matched_random_control_v80(
            mod,
            target_fit_prompts=p_t,
            n_skill_fit=2,
            target_event_ids=ev,
            budget=budget,
            cfg=cfg,
            control_seed=7,
            batch_size=2,
        )
        paired_bootstrap_ci_tensor_v80(
            torch.randn((8,), device=device, dtype=torch.float64), n_bootstrap=128, chunk_size=64
        )
        crossed_random_panel_bootstrap_tensor_v80(
            torch.ones((8,), device=device, dtype=torch.float64),
            torch.zeros((3, 8), device=device, dtype=torch.float64),
            n_bootstrap=128,
            chunk_size=64,
        )

    audit = run_fakecuda_purity_audit_v80(_run_all)
    assert audit.passed is True and sum(audit.op_counts.values()) > 0


def test_branch_completeness_v80_gates_and_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise CUDA-graph LRU capture/replay, fence stop boundaries, gate error paths, and accepted trial exit."""
    from chord_v80.skill_porting.validation_gate import _align_two_result_lists

    usp73, _ = load_v73_transport_deps()
    # 1. _CUDAGraphArgmaxRunner capture, hit, and LRU eviction under mocked CUDA
    runner = _CUDAGraphArgmaxRunner(max_entries=1)
    h = torch.randn((2, 8), dtype=torch.float32)
    w = torch.randn((16, 8), dtype=torch.float32)
    ev = torch.tensor([1, 3, 5], dtype=torch.int64)
    ad = usp73.SkillPortAdapterV73(8, 2, ev, vocab_size=16, dtype=torch.float32)
    pre = (ev, torch.zeros((16,), dtype=torch.bool).scatter_(0, ev, True), torch.tensor(True))

    class _FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    class _FakeCtx:
        def __init__(self, _g: Any) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    class _FakeDev:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    with monkeypatch.context() as mp_cuda:
        mp_cuda.setattr(torch.cuda, "is_available", lambda: True)
        mp_cuda.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp_cuda.setattr(torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=77))
        mp_cuda.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
        mp_cuda.setattr(torch.cuda, "graph", lambda g: _FakeCtx(g))
        t0, ok0 = runner.run(h, w, b_head=None, adapter=ad, vocab_chunk_size=8, prevalidated=pre, use_cuda_graph=True)
        assert t0.shape == (2,) and bool(ok0.all().item())

        class _CudaTypedTensor(torch.Tensor):
            @property
            def device(self) -> Any:  # type: ignore[override]
                return _FakeDev()

            def detach(self) -> torch.Tensor:
                return torch.Tensor(self.data)

        h_c = h.as_subclass(_CudaTypedTensor)
        with pytest.raises(ValueError, match="same device"):
            single_read_chunked_argmax_v80(h_c, w)
        t1, ok1 = runner.run(h_c, w, b_head=None, adapter=ad, vocab_chunk_size=8, prevalidated=pre, use_cuda_graph=True)
        t2, ok2 = runner.run(h_c, w, b_head=None, adapter=ad, vocab_chunk_size=8, prevalidated=pre, use_cuda_graph=True)
        t3, ok3 = runner.run(h_c, w, b_head=None, adapter=None, vocab_chunk_size=8, prevalidated=(None, None, pre[2]))
        assert torch.equal(t1, t2) and bool(ok1.all().item()) and bool(ok2.all().item()) and bool(ok3.all().item())
        assert len(runner._cache) == 1
        runner.clear()
        assert len(runner._cache) == 0

    # 2. reconstruct_mbpp_stop_ids_v80 fence branches + no-stop fallback
    class _FenceTok:
        def __init__(self, pieces: list[str]) -> None:
            self.pieces = pieces

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            return "".join(self.pieces[i] for i in ids)

    tok_f2 = _FenceTok(["```", "a", "b", "c", "d", "e", "f", "```", "tail"])
    assert len(reconstruct_mbpp_stop_ids_v80(tok_f2, list(range(9)))) == 8
    tok_f1 = _FenceTok(["x", "a", "b", "c", "d", "e", "f", "```", "tail"])
    assert len(reconstruct_mbpp_stop_ids_v80(tok_f1, list(range(9)))) == 8
    tok_no = _FenceTok(["a"] * 10)
    assert len(reconstruct_mbpp_stop_ids_v80(tok_no, list(range(10)))) == 10

    # 3. validation_gate edge cases (_align_two_result_lists, empty/nonfinite/rejection reasons)
    assert _align_two_result_lists([], []) == ([], [])
    with pytest.raises(ValueError, match="lengths differ"):
        _align_two_result_lists([{"task_id": 1}], [])
    with pytest.raises(ValueError, match="Duplicate task_id"):
        _align_two_result_lists([{"task_id": 1}, {"task_id": 1}], [{"task_id": 1}, {"task_id": 2}])
    with pytest.raises(ValueError, match="Duplicate task_id"):
        _align_two_result_lists([{"task_id": 1}, {"task_id": 2}], [{"task_id": 1}, {"task_id": 1}])
    with pytest.raises(ValueError, match="Task ID sets"):
        _align_two_result_lists([{"task_id": 1}], [{"task_id": 2}])
    assert evaluate_tasks_batched_v80(_DummyHFLM(vocab=32, d=8, d_ff=12).eval(), _FenceTok([]), []) == []
    assert evaluate_donor_eligibility_v80([], [])["donor_eligible"] is False
    tcfg = NineArmTrialConfigV80()
    assert (
        evaluate_validation_acceptance_gate_v80(
            before_val_results=[],
            candidate_val_results=[],
            combined_prose_kl=0.0,
            before_prose_ppl=10.0,
            candidate_prose_ppl=10.0,
            before_code_ppl=5.0,
            candidate_code_ppl=5.0,
            ur12_verified=True,
            trial_cfg=tcfg,
        )["accepted"]
        is False
    )
    vg_rej = evaluate_validation_acceptance_gate_v80(
        before_val_results=[{"task_id": 1, "passed": False, "syntax_valid": True}],
        candidate_val_results=[{"task_id": 1, "passed": False, "syntax_valid": False}],
        combined_prose_kl=1.0,
        before_prose_ppl=10.0,
        candidate_prose_ppl=15.0,
        before_code_ppl=5.0,
        candidate_code_ppl=10.0,
        ur12_verified=False,
        trial_cfg=tcfg,
    )
    assert vg_rej["accepted"] is False and "ur12_unverified" in vg_rej["rejection_reasons"]

    # Nonfinite decode without clean stop -> NonfiniteDecodeLogits + list eos_token_id
    class _ListEosTok:
        eos_token_id = [0]
        pad_token_id = 0

        def __call__(self, _s: str, **_: Any) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2]], dtype=torch.int64)}

        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            return "x" * len(ids)

    with monkeypatch.context() as mp:
        mp.setattr(
            "chord_v80.skill_porting.validation_gate.batched_greedy_decode_v80",
            lambda *a, **kw: [
                {
                    "tokens": torch.tensor([[-1, -1]], dtype=torch.int64),
                    "step_valid": torch.tensor([False, False]),
                    "length": torch.tensor(0, dtype=torch.int64),
                    "valid": torch.tensor(False),
                    "finished": torch.tensor(True),
                }
            ],
        )
        nf_rows = evaluate_tasks_batched_v80(
            _DummyHFLM(vocab=32, d=8, d_ff=12).eval(),
            _ListEosTok(),
            [{"task_id": 9, "prompt": "p", "code": "def f():\n    return 1\n", "test_list": ["assert f()==1"]}],
        )
        assert nf_rows[0]["error_type"] == "NonfiniteDecodeLogits" and nf_rows[0]["passed"] is False

    # 4. Accepted-gate trial exit branch (keeps real FFN weights on exit) + unmatched control gate blocks
    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    mod_a = usp73.MiniHybridGatedDeltaSourceV73(
        vocab_size=128, hidden_size=24, num_layers=2, dtype=torch.float32
    ).eval()
    mod_b = usp73.MiniDenseAttentionTargetV73(vocab_size=96, hidden_size=16, num_layers=2, dtype=torch.float32).eval()
    mbpp_train = [
        {
            "task_id": 601 + i,
            "text": f"Train p{i}",
            "code": f"def add(a, b):\n    x = a + {i}\n    y = b + {i + 1}\n    return x + y\n",
            "test_list": ["assert add(1, 2) == 3"],
        }
        for i in range(16)
    ]
    mbpp_fv = [
        {
            "task_id": 520 + i,
            "text": f"Screen p{i}",
            "code": f"def inc(n):\n    r = n + {i}\n    return r\n",
            "test_list": [f"assert inc(1) == {1 + i}"],
        }
        for i in range(2)
    ]
    mbpp_sv = [
        {
            "task_id": 511 + i,
            "prompt": f"FVal p{i}",
            "code": f"def sq(x):\n    r = x * x + {i}\n    return r\n",
            "test_list": [f"assert sq(2) == {4 + i}"],
        }
        for i in range(2)
    ]
    mbpp_st = [
        {
            "task_id": 20 + i,
            "prompt": f"Test p{i}",
            "code": f"def mul(a, b):\n    r = a * b + {i}\n    return r\n",
            "test_list": [f"assert mul(2, 3) == {6 + i}"],
        }
        for i in range(3)
    ]
    wt_tr = [
        f"the data word {i} and text line {i + 10} from val {i + 20} is code with list res min max add mul"
        for i in range(16)
    ]
    wt_va = [
        f"the text line {i + 50} and data word {i + 60} from res {i + 70} is val with list code min max add mul"
        for i in range(16)
    ]
    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=20,
        num_graft_layers=1,
        ffn_base_lambda_grid=(1.0,),
        ffn_alpha_grid=(0.5,),
        adapter_rank=4,
        adapter_lambda_grid=(0.0, 1.0),
        adapter_k_block_size=10,
        vocab_chunk_size=32,
        context_chunk_size=16,
        jacobi_sweeps=4,
        power_iters=3,
        max_new_tokens=3,
    )
    monkeypatch.setattr(
        "chord_v80.skill_porting.trial_runner.evaluate_donor_eligibility_v80",
        lambda *_a, **_kw: {
            "num_tasks": 2,
            "donor_passed": 2,
            "before_passed": 0,
            "exact_p_greater": 0.01,
            "donor_eligible": True,
        },
    )
    monkeypatch.setattr(
        "chord_v80.skill_porting.trial_runner.evaluate_validation_acceptance_gate_v80",
        lambda *_a, **_kw: {"evaluated": True, "accepted": True, "rejection_reasons": []},
    )
    orig_fit = fit_recipient_only_matched_v80
    orig_rnd = build_matched_random_control_v80

    def _fit_unmatched(*a: Any, **kw: Any) -> dict[str, Any]:
        res = orig_fit(*a, **kw)
        res["matched_ok"] = False
        return res

    def _rnd_unmatched(*a: Any, **kw: Any) -> dict[str, Any]:
        res = orig_rnd(*a, **kw)
        res["matched_ok"] = False
        return res

    monkeypatch.setattr("chord_v80.skill_porting.trial_runner.fit_recipient_only_matched_v80", _fit_unmatched)
    monkeypatch.setattr("chord_v80.skill_porting.trial_runner.build_matched_random_control_v80", _rnd_unmatched)
    tcfg_ok = NineArmTrialConfigV80(
        min_test_tasks=3,
        n_random_seeds=1,
        decode_batch_size=2,
        sync_check_interval=2,
        sandbox_workers=1,
        n_bootstrap=100,
        historical_eval_ids=(9999,),
        allow_unqualified_diagnostic_eval=True,
    )
    pristine_b_snap = capture_ffn_weights_v80(mod_b, [1])
    rep_ok = run_nine_arm_skill_trial_v80(
        mod_a,
        mod_b,
        tok_a,
        tok_b,
        mbpp_full_train=mbpp_train,
        mbpp_full_val=mbpp_fv,
        mbpp_san_val=mbpp_sv,
        mbpp_san_test=mbpp_st,
        wt_train=wt_tr,
        wt_val=wt_va,
        source_hf="syn/a",
        target_hf="syn/b",
        cfg=cfg,
        trial_cfg=tcfg_ok,
        n_fit=4,
        n_val=3,
        eval_ppl_tokens=20,
        seq_len=8,
        seed=11,
    )
    assert rep_ok["test_panel_opened"] is True and rep_ok["confirmatory_superiority_passed"] is False
    assert "arm4_control_unmatched" in rep_ok["gate_block_reasons"]
    assert "arm3_random_seed_0_unmatched" in rep_ok["gate_block_reasons"]
    # B07: Unmatched-control exit MUST restore pristine recipient weights!
    assert torch.equal(mod_b.ffns[1].down_proj.weight, pristine_b_snap[1])

    # B01 + B07: Strict mode blocks test panel BEFORE opening when controls are unmatched or < 200 components!
    tcfg_strict_r3 = NineArmTrialConfigV80(
        min_test_tasks=3,
        n_random_seeds=1,
        decode_batch_size=2,
        sync_check_interval=2,
        sandbox_workers=1,
        n_bootstrap=100,
        historical_eval_ids=(9999,),
        allow_unqualified_diagnostic_eval=False,
    )
    rep_prequal_blk = run_nine_arm_skill_trial_v80(
        mod_a,
        mod_b,
        tok_a,
        tok_b,
        mbpp_full_train=mbpp_train,
        mbpp_full_val=mbpp_fv,
        mbpp_san_val=mbpp_sv,
        mbpp_san_test=mbpp_st,
        wt_train=wt_tr,
        wt_val=wt_va,
        source_hf="syn/a",
        target_hf="syn/b",
        cfg=cfg,
        trial_cfg=tcfg_strict_r3,
        n_fit=4,
        n_val=3,
        eval_ppl_tokens=20,
        seq_len=8,
        seed=11,
    )
    assert rep_prequal_blk["test_panel_opened"] is False
    assert torch.equal(mod_b.ffns[1].down_proj.weight, pristine_b_snap[1])

    # B04b + B14 witness: Historical-component alias excluded from fresh_test_ids & primary dedup hash changes!
    def _mk_r3(tid: int, prompt: str, code: str) -> dict[str, Any]:
        return {"task_id": tid, "prompt": prompt, "code": code, "test_list": [f"assert f_{tid}() == {tid}"]}

    sp_alias = partition_disjoint_mbpp_splits_v80(
        mbpp_full_train=[_mk_r3(700 + i, f"tr{i}", f"def tr_{i}():\n    return {i}") for i in range(6)],
        mbpp_full_val=[_mk_r3(520, "dv", "def dv():\n    return 1")],
        mbpp_san_val=[_mk_r3(511, "fv", "def fv():\n    return 2")],
        mbpp_san_test=[
            _mk_r3(9001, "Same historical prompt", "def hist_fn():\n    return 11"),
            _mk_r3(9002, "Truly fresh prompt", "def fresh_fn():\n    return 99"),
        ],
        mbpp_full_test=[_mk_r3(11, "Same historical prompt", "def hist_fn():\n    return 11")],
        min_test_tasks=2,
        historical_eval_ids=(11,),
    )
    assert 9001 not in sp_alias.fresh_test_ids and 9002 in sp_alias.fresh_test_ids
    assert "functional_test_primary_dedup" in sp_alias.split_hashes
    assert "functional_test_fresh" in sp_alias.split_hashes

    # B04a: Token-equivalent differently-spelled prefix (same tok_a/tok_b IDs!) filtered cleanly
    from chord_v80.skill_porting.prompts import _format_mbpp_prompt

    real_hdr, _ = _format_mbpp_prompt(mbpp_st[0])
    alt_hdr = real_hdr.replace("Test", "Quiz")
    assert alt_hdr != real_hdr

    class _AliasTok:
        def __call__(self, text: str, **_: Any) -> dict[str, torch.Tensor]:
            canon = text.replace("Quiz", "Test")
            return {"input_ids": torch.tensor([[ord(c) % 32 for c in canon[:12]]], dtype=torch.int64)}

    assert _filter_leaking_code_prefixes_v80([alt_hdr], mbpp_st, tok_a=_AliasTok(), tok_b=tok_b) == []
    assert _filter_leaking_code_prefixes_v80([alt_hdr], mbpp_st, tok_a=tok_a, tok_b=_AliasTok()) == []

    # B07: Exception during provenance construction STILL restores pristine recipient weights!
    with monkeypatch.context() as mp_prov:
        mp_prov.setattr(
            "chord_v80.skill_porting.trial_runner.build_run_provenance_v80",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected provenance error")),
        )
        with pytest.raises(RuntimeError, match="injected provenance error"):
            run_nine_arm_skill_trial_v80(
                mod_a,
                mod_b,
                tok_a,
                tok_b,
                mbpp_full_train=mbpp_train,
                mbpp_full_val=mbpp_fv,
                mbpp_san_val=mbpp_sv,
                mbpp_san_test=mbpp_st,
                wt_train=wt_tr,
                wt_val=wt_va,
                source_hf="syn/a",
                target_hf="syn/b",
                cfg=cfg,
                trial_cfg=tcfg_ok,
                n_fit=4,
                n_val=3,
                eval_ppl_tokens=20,
                seq_len=8,
                seed=11,
            )
    assert torch.equal(mod_b.ffns[1].down_proj.weight, pristine_b_snap[1])

    # Cover zero_intervention_budget gate block & zero-pair RuntimeError
    with monkeypatch.context() as mp_zero:
        orig_bud = extract_real_intervention_budget_v80

        def _zero_bud(*a: Any, **kw: Any) -> dict[str, Any]:
            b = orig_bud(*a, **kw)
            b["budget_is_zero"] = True
            return b

        mp_zero.setattr("chord_v80.skill_porting.trial_runner.extract_real_intervention_budget_v80", _zero_bud)
        rep_zb = run_nine_arm_skill_trial_v80(
            mod_a,
            mod_b,
            tok_a,
            tok_b,
            mbpp_full_train=mbpp_train,
            mbpp_full_val=mbpp_fv,
            mbpp_san_val=mbpp_sv,
            mbpp_san_test=mbpp_st,
            wt_train=wt_tr,
            wt_val=wt_va,
            source_hf="syn/a",
            target_hf="syn/b",
            cfg=cfg,
            trial_cfg=tcfg_strict_r3,
            n_fit=4,
            n_val=3,
            eval_ppl_tokens=20,
            seq_len=8,
            seed=11,
        )
        assert rep_zb["test_panel_opened"] is False and "zero_intervention_budget" in rep_zb["gate_block_reasons"]

    # B01 + B07: Duplicate random hashes fail closed; full 200-component x 5-seed qualified run keeps real weights!
    with monkeypatch.context() as mp_dup:
        mp_dup.setattr(
            "chord_v80.skill_porting.trial_runner.fit_recipient_only_matched_v80",
            lambda *_a, **_kw: {
                "arm_id": "arm4",
                "adapter": None,
                "eta": 0.25,
                "layer_budgets": [],
                "adapter_budget": {},
                "matched_ok": True,
                "artifact_sha256": "arm4_ok",
            },
        )
        mp_dup.setattr(
            "chord_v80.skill_porting.trial_runner.build_matched_random_control_v80",
            lambda *_a, **_kw: {
                "seed": 1,
                "adapter": None,
                "layer_budgets": [],
                "adapter_budget": {},
                "matched_ok": True,
                "artifact_sha256": "SAME_DUP_HASH",
            },
        )
        tcfg_dup = NineArmTrialConfigV80(
            min_test_tasks=3,
            n_random_seeds=2,
            decode_batch_size=2,
            sync_check_interval=2,
            sandbox_workers=1,
            n_bootstrap=100,
            historical_eval_ids=(9999,),
            allow_unqualified_diagnostic_eval=True,
        )
        rep_dup = run_nine_arm_skill_trial_v80(
            mod_a,
            mod_b,
            tok_a,
            tok_b,
            mbpp_full_train=mbpp_train,
            mbpp_full_val=mbpp_fv,
            mbpp_san_val=mbpp_sv,
            mbpp_san_test=mbpp_st,
            wt_train=wt_tr,
            wt_val=wt_va,
            source_hf="syn/a",
            target_hf="syn/b",
            cfg=cfg,
            trial_cfg=tcfg_dup,
            n_fit=4,
            n_val=3,
            eval_ppl_tokens=20,
            seq_len=8,
            seed=11,
        )
        assert "duplicate_random_control_hashes" in rep_dup["gate_block_reasons"]
        assert rep_dup["confirmatory_superiority_passed"] is False

    # Full 200-component x 5-seed all-gates-pass path (fast mocked task evaluator)
    with monkeypatch.context() as mp_full:
        mbpp_200 = [
            {
                "task_id": 1000 + i,
                "prompt": f"Unique200 p{i}",
                "code": f"def fn200_{i}(x):\n    return x + {i}\n",
                "test_list": [f"assert fn200_{i}(1) == {1 + i}"],
            }
            for i in range(200)
        ]
        call_n = {"i": 0}

        def _fast_eval(_m: Any, _t: Any, tasks: Any, **_kw: Any) -> list[dict[str, Any]]:
            idx_c = call_n["i"]
            call_n["i"] += 1
            # 0..3: val screens; 4: donor, 5: real, 6: before, 7: arm4, 8..12: 5 randoms
            pass_cnt = 180 if idx_c in (4, 5) else 60
            return [
                {
                    "task_id": r["task_id"],
                    "prompt_sha256": "p",
                    "completion_sha256": "c",
                    "syntax_valid": True,
                    "passed": j < pass_cnt,
                    "timed_out": False,
                    "error_type": None,
                    "generated_tokens": 1,
                }
                for j, r in enumerate(tasks)
            ]

        mp_full.setattr("chord_v80.skill_porting.trial_runner.evaluate_tasks_batched_v80", _fast_eval)
        mp_full.setattr(
            "chord_v80.skill_porting.trial_runner.fit_recipient_only_matched_v80",
            lambda *_a, **_kw: {
                "arm_id": "arm4",
                "adapter": None,
                "eta": 0.25,
                "layer_budgets": [],
                "adapter_budget": {},
                "matched_ok": True,
                "artifact_sha256": "arm4_200_ok",
            },
        )
        mp_full.setattr(
            "chord_v80.skill_porting.trial_runner.build_matched_random_control_v80",
            lambda *_a, control_seed=0, **_kw: {
                "seed": int(control_seed),
                "adapter": None,
                "layer_budgets": [],
                "adapter_budget": {},
                "matched_ok": True,
                "artifact_sha256": f"rand_200_{control_seed}",
            },
        )
        tcfg_200 = NineArmTrialConfigV80(
            min_test_tasks=200,
            n_random_seeds=5,
            decode_batch_size=2,
            sync_check_interval=2,
            sandbox_workers=1,
            n_bootstrap=200,
            historical_eval_ids=(1000,),
            allow_unqualified_diagnostic_eval=False,
        )
        rep_200 = run_nine_arm_skill_trial_v80(
            mod_a,
            mod_b,
            tok_a,
            tok_b,
            mbpp_full_train=mbpp_train,
            mbpp_full_val=mbpp_fv,
            mbpp_san_val=mbpp_sv,
            mbpp_san_test=mbpp_200,
            wt_train=wt_tr,
            wt_val=wt_va,
            source_hf="syn/a",
            target_hf="syn/b",
            cfg=cfg,
            trial_cfg=tcfg_200,
            n_fit=4,
            n_val=3,
            eval_ppl_tokens=20,
            seq_len=8,
            seed=11,
        )
        assert rep_200["test_panel_opened"] is True and rep_200["confirmatory_superiority_passed"] is True
        restore_ffn_weights_v80(mod_b, pristine_b_snap)

    with pytest.raises(RuntimeError, match="zero valid skill/base"):
        run_nine_arm_skill_trial_v80(
            mod_a,
            mod_b,
            tok_a,
            tok_b,
            mbpp_full_train=[
                {
                    "task_id": 901 + i,
                    "text": f"x{i}",
                    "code": f"def z{i}():\n    return {i}\n",
                    "test_list": [f"assert z{i}()=={i}"],
                }
                for i in range(12)
            ],
            mbpp_full_val=mbpp_fv,
            mbpp_san_val=mbpp_sv,
            mbpp_san_test=mbpp_st,
            wt_train=wt_tr,
            wt_val=wt_va,
            source_hf="syn/a",
            target_hf="syn/b",
            cfg=cfg,
            trial_cfg=tcfg_ok,
            n_fit=4,
            n_val=3,
            eval_ppl_tokens=20,
            seq_len=8,
            seed=11,
        )
