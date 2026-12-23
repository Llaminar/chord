# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 7–17 adversarial regressions closing ALL Astra R6–R16 findings and killing ALL mutations."""

from __future__ import annotations

import inspect
import math
import threading
import types
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.blackbox_recreation import (
    BudgetExceededError,
    ChordDyadicFactMemoryV80,
    CommonVocabMappingV80,
    HeldOutEvaluatorV80,
    MiniCausalLMV80,
    OracleBudgetV80,
    SealedTeacherOracleV80,
    apply_on_policy_gkd_step_v80,
    build_arg_parser_v80,
    build_independent_fact_corpus_v80,
    build_synthetic_probe_suite_v80,
    cluster_bootstrap_ci_v80,
    coarsened_topk_kl_tv_f64_v80,
    compute_behavioral_fisher_pullback_v80,
    detect_frozen95_feasibility_v80,
    evaluate_blackbox_recreation_gates_v80,
    fit_protected_blackbox_ridge_v80,
    locate_blackbox_fcd_v80,
    run_a3_protected_closed_form_arm_v80,
    run_blackbox_recreation_probe_v80,
    score_arm_post_freeze_v80,
    solve_spd_f64_v80,
    student_tiled_rollout_v80,
    symmetric_eigh_f64_v80,
    tiled_topk_and_tail_logp_v80,
    validate_live_hf_device_v80,
    verify_fact_corpus_integrity_v80,
    verify_probe_suite_integrity_v80,
)
from chord_v80.blackbox_recreation.cli import _verify_shared_tokenizer_alignment_v80
from chord_v80.blackbox_recreation.estimators_and_gates import (
    _PREREGISTERED_GATE_THRESHOLDS_V80,
    _evidence_attestation_digest_v80,
    _mint_live_eval_attestation_token_v80,
)
from chord_v80.blackbox_recreation.synthetic_models import _student_seq_logp_tiled_v80
from chord_v80.blackbox_recreation.tiled_vocab import tiled_logsumexp_shifted_lm_head_v80
from chord_v80.hub.run_provenance import build_run_provenance_v80

_CLI_SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "v7_0_transport" / "blackbox_recreation_v80.py"
_H1 = "0123456789abcdef" * 4
_H2 = "fedcba9876543210" * 4
_H3 = "0011223344556677" * 4
_H4 = "aabbccddeeff0011" * 4


def _base_live_evidence(prov: dict[str, Any]) -> dict[str, Any]:
    return {
        "evaluation_mode": "live_certified",
        "synthetic_verification_only": False,
        "required_protected_tiers": ["math_prot"],
        "run_provenance": prov,
        "all_solvers_ok": True,
        "all_certificates_valid": True,
        "active_token_speedup_80": 3.0,
        "active_token_speedup_95": 5.0,
        "o2_kl_improvement_matched_calls": 0.1,
        "o2_holds_under_bit_control": True,
        "zipf_slope_identifiable": True,
        "zipf_slope_rel_err": 0.05,
        "fcd_beats_matched_random": True,
        "zb_ceiling_pred_abs_err": 0.01,
        "parametric_respects_fano": True,
        "retrieval_fact_retention": 0.99,
        "protected_tier_regressions": {"math_prot": 0.0},
        "full_seq_kl_forward_ucb": 0.002,
        "full_seq_kl_measured": True,
        "num_eval_sequences": 16,
        "seq_kl_ci_n_clusters": 4,
    }


def _auth_prov(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> dict[str, Any]:
    live_cuda = overrides.pop("live_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(live_cuda))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1 if live_cuda else 0)
    extra_d = {
        "mode": "live_capability_eval",
        "evaluation_mode": "live_certified",
        "synthetic_verification_only": False,
        "integrity_verified": True,
        "splits_disjoint": True,
        "live_eval_attestation_token": "fake_offline_token",
    }
    extra_d.update(overrides.pop("extra_overrides", {}))
    rt_ovr = overrides.pop("rt_overrides", {})
    kw: dict[str, Any] = {
        "source_paths": [_CLI_SCRIPT],
        "model_id": "Qwen/Qwen2.5-7B-Instruct->Qwen/Qwen2.5-1.5B",
        "model_revision": "a" * 40,
        "dataset_splits": {"heldout_eval": _H1, "protected_eval": _H2},
        "argv": ["--live-hf", "--device", "cuda:0"],
        "entrypoint": "chord_v80.blackbox_recreation.cli",
        "seeds": {"s": 1},
        "extra": extra_d,
        "probe_packages": False,
    }
    kw.update(overrides)
    prov = build_run_provenance_v80(**kw)
    prov["runtime"]["cuda_available"] = True
    prov["runtime"]["gpu_count"] = 1
    prov["runtime"]["gpu_name"] = "NVIDIA L4"
    prov["runtime"]["gpu_total_vram_bytes"] = 24_000_000_000
    prov["runtime"].update(rt_ovr)
    return prov


def _signed_live_evidence(prov: dict[str, Any], *, mint: bool = True) -> dict[str, Any]:
    ev = _base_live_evidence(prov)
    if mint:
        prov_c = dict(prov)
        prov_c["extra"] = dict(prov_c["extra"])
        ev["run_provenance"] = prov_c
        prov_c["extra"]["live_eval_attestation_token"] = _mint_live_eval_attestation_token_v80(ev)
    return ev


def test_r7_p0_01_live_provenance_and_cuda_binding_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close R6-P0-01 and kill R6 Survivor #1 (int 1 for cuda_available)."""
    # 1. Offline CPU runtime MUST fail closed even if caller fabricates all runtime fields!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="without active CUDA"):
        _mint_live_eval_attestation_token_v80({})
    offline_p = _auth_prov(monkeypatch, live_cuda=False)
    with pytest.raises(ValueError, match="offline non-CUDA"):
        evaluate_blackbox_recreation_gates_v80(
            _base_live_evidence(offline_p), required_protected_tiers=("math_prot",), evaluation_mode="live_certified"
        )
    # Unicode superscript digit in validate_live_hf_device_v80 also rejected!
    with pytest.raises(RuntimeError, match="invalid CUDA"):
        validate_live_hf_device_v80("cuda:³")

    # 2. Active mocked CUDA + payload-bound minted token PASSES on valid provenance!
    ok_p = _auth_prov(monkeypatch)
    assert (
        evaluate_blackbox_recreation_gates_v80(
            _signed_live_evidence(ok_p), required_protected_tiers=("math_prot",), evaluation_mode="live_certified"
        )["verdict"]
        == "PASS"
    )

    # 3. Every adversarial R6-P0-01 bypass & R6 Survivor #1 MUST fail closed!
    zero_split_p = _auth_prov(monkeypatch)
    zero_split_p["dataset_splits"]["heldout_eval"] = "0" * 64
    bad_cases = [
        (_auth_prov(monkeypatch, rt_overrides={"gpu_count": 0}), True),
        (_auth_prov(monkeypatch, rt_overrides={"gpu_name": None}), True),
        (_auth_prov(monkeypatch, rt_overrides={"gpu_total_vram_bytes": None}), True),
        (_auth_prov(monkeypatch, rt_overrides={"cuda_available": 1}), True),  # R6 Survivor #1!
        (_auth_prov(monkeypatch, extra_overrides={"live_eval_attestation_token": "forged_token"}), False),
        (_auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:256"]), True),
        (_auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda", "--junk"]), True),
        (_auth_prov(monkeypatch, argv=["--live-hf", "--device", "cuda", "--seed"]), True),
        (_auth_prov(monkeypatch, argv=["--live-hf", "--", "--device", "cuda"]), True),
        (_auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:³"]), True),
        (_auth_prov(monkeypatch, dataset_splits={"train_only": _H1}), True),
        (_auth_prov(monkeypatch, dataset_splits={"eval_only": _H1, "train": _H2}), True),
        (zero_split_p, True),
        (_auth_prov(monkeypatch, model_revision=None, model_revisions={"foo": "x"}), True),
        (_auth_prov(monkeypatch, extra_overrides={"integrity_verified": False}), True),
        (_auth_prov(monkeypatch, extra_overrides={"splits_disjoint": False}), True),
    ]
    for bp, do_mint in bad_cases:
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                _signed_live_evidence(bp, mint=do_mint),
                required_protected_tiers=("math_prot",),
                evaluation_mode="live_certified",
            )


def test_r7_p1_01_p2_01_p1_07b_tiled_other_prefix_and_ties_v80() -> None:
    """Close R6-P1-01, R6-P1-07(b), R6-P2-01 and kill R6 Survivor #2 (reversed tiled comparison)."""

    class _WidthSpy(TorchDispatchMode):
        def __init__(self, bad_dim: int) -> None:
            super().__init__()
            self.bad_dim = bad_dim
            self.hits: list[str] = []

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **({} if kwargs is None else kwargs))
            ts = [out] if isinstance(out, Tensor) else (list(out) if isinstance(out, (tuple, list)) else [])
            for t in ts:
                if isinstance(t, Tensor) and t.ndim >= 2 and int(t.shape[-1]) == self.bad_dim:
                    self.hits.append(f"{tuple(t.shape)}@{func}")
            return out

    # R6-P1-01: Forced OTHER-prefix A8 scoring on V_S=67 with shared_v in {60, 66, 67} -> ZERO [*, 67] tensors!
    torch.manual_seed(7)
    v_t, v_s = 80, 67
    t_lm = MiniCausalLMV80(vocab_size=v_t, d_model=8, d_ff=16, num_layers=1, dtype=torch.float64).eval()
    s_lm = MiniCausalLMV80(vocab_size=v_s, d_model=8, d_ff=16, num_layers=1, dtype=torch.float64).eval()
    mem = ChordDyadicFactMemoryV80(
        torch.randn((8, 8), dtype=torch.float64), torch.arange(8, dtype=torch.int64), block_size=4
    )
    for v_sh in (60, 66, 67):
        vm = CommonVocabMappingV80(v_t, v_s, v_sh, eos_token_id=0, pad_token_id=1)
        ev = HeldOutEvaluatorV80(t_lm.forward, vm)
        p_ev = torch.tensor([[2, 3, 4], [3, 4, 5]], dtype=torch.int64)
        # Force OTHER (= v_sh) in conditioning prefix!
        t_seq = torch.tensor([[2, 3, 4, v_sh, 5], [3, 4, 5, 6, v_sh]], dtype=torch.int64)
        fs = types.SimpleNamespace(
            vocab_map=vm,
            eval_prompts=p_ev,
            protected_eval_prompts=p_ev,
            eval_cluster_ids=torch.tensor([0, 1], dtype=torch.int64),
            evaluator=ev,
        )
        spy = _WidthSpy(v_s)
        with spy:
            sc = score_arm_post_freeze_v80(
                s_lm,
                fs,  # type: ignore[arg-type]
                t_seq,
                t_seq,
                prompt_len=3,
                gen_tokens=2,
                tile_v=16,
                retrieval_memory=mem,
                retrieval_alpha=0.5,
            )
        assert len(spy.hits) == 0, f"v_sh={v_sh}: full-width hits {spy.hits[:5]}"
        assert sc["eval_divergence"]["exact_marginalized"] is True

    # R6-P2-01 & R6 Survivor #2: Exact tie-breaking parity (shared 0 beats OTHER) AND clear-winner agreement == 1.0!
    vm_tie = CommonVocabMappingV80(4, 4, 3, eos_token_id=0, pad_token_id=1)
    ev_tie = HeldOutEvaluatorV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float64), vm_tie)
    seq_tie = torch.tensor([[0, 0]], dtype=torch.int64)
    head_eq = {
        "forward_hidden": lambda x: torch.ones((x.shape[0], x.shape[1], 2), dtype=torch.float64),
        "lm_weight": torch.zeros((4, 2), dtype=torch.float64),
        "tile_v": 2,
    }
    d_dense = ev_tie.evaluate_sequence_divergence(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float64), seq_tie, prompt_len=1
    )
    d_tiled = ev_tie.evaluate_sequence_divergence(None, seq_tie, prompt_len=1, student_tiled_head=head_eq)
    assert float(d_dense["per_seq_token_agreement"][0].item()) == 1.0
    assert float(d_tiled["per_seq_token_agreement"][0].item()) == 1.0

    # R6 Survivor #2: Distinct probabilities (token 0 >> others) -> tiled agreement MUST be 1.0 (not 0.0)!
    w_clear = torch.tensor([[5.0, 0.0], [-5.0, 0.0], [-5.0, 0.0], [-5.0, 0.0]], dtype=torch.float64)
    head_cl = {
        "forward_hidden": lambda x: torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float64),
        "lm_weight": w_clear,
        "tile_v": 2,
    }
    d_cl = ev_tie.evaluate_sequence_divergence(None, seq_tie, prompt_len=1, student_tiled_head=head_cl)
    assert float(d_cl["per_seq_token_agreement"][0].item()) == 1.0

    # R6-P1-07(b): Non-finite lm_weight, lm_bias, or overflow logits MUST raise ValueError in tiled evaluator!
    w_nan = torch.zeros((4, 2), dtype=torch.float64)
    w_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite student lm_weight"):
        ev_tie.evaluate_sequence_divergence(
            None, seq_tie, prompt_len=1, student_tiled_head={**head_eq, "lm_weight": w_nan}
        )
    b_inf = torch.tensor([float("inf"), 0.0, 0.0, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="non-finite student lm_bias"):
        ev_tie.evaluate_sequence_divergence(
            None, seq_tie, prompt_len=1, student_tiled_head={**head_eq, "lm_bias": b_inf}
        )
    w_huge = torch.full((4, 2), 1.0e200, dtype=torch.float64)
    with pytest.raises(ValueError, match="non-finite student logits"):
        ev_tie.evaluate_sequence_divergence(
            None,
            seq_tie,
            prompt_len=1,
            student_tiled_head={
                "forward_hidden": lambda x: torch.full((x.shape[0], x.shape[1], 2), 1.0e200, dtype=torch.float64),
                "lm_weight": w_huge,
                "tile_v": 2,
            },
        )


def test_r7_p1_02_to_07_and_surviving_mutations_3_4_5_v80() -> None:
    """Close R6-P1-02..07(a), R6-P2-02 and kill R6 Survivors #3, #4, #5."""
    # R6-P1-02 Witness A, B, C & R6 Survivor #3:
    r_a = detect_frozen95_feasibility_v80(
        torch.diag(torch.tensor([1.0e100, 1.0e-300], dtype=torch.float64)),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
    )
    assert r_a["cert_valid"] is False and r_a["normalization_underflow"] is True

    r_b = detect_frozen95_feasibility_v80(
        torch.tensor([[5.0, 2.75], [5.0, 2.7500000000000004]], dtype=torch.float64),
        torch.tensor([[1.0], [-1.0]], dtype=torch.float64),
    )
    assert r_b["cert_valid"] is False

    for delta, c_val in ((4.07e-7, 0.32), (4.02e-7, 0.33)):
        h_c = torch.tensor([[1.0, 1.0], [1.0, 1.0 + delta], [0.0, 0.0]], dtype=torch.float64)
        y_c = torch.tensor([[1.0], [-1.0], [c_val]], dtype=torch.float64)
        r_c = detect_frozen95_feasibility_v80(h_c, y_c)
        assert r_c["cert_valid"] is False

    # R6 Survivor #3: diag(1, 1e-15) with IN-SPAN target (1, 0)^T MUST remain uncertified!
    r_s3 = detect_frozen95_feasibility_v80(
        torch.diag(torch.tensor([1.0, 1.0e-15], dtype=torch.float64)),
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
    )
    assert r_s3["cert_valid"] is False

    # R6-P1-03: A3 extreme-scale FP64 features (1e-170, 1e-300) MUST NOT underflow fitted_update_l2 to 0!
    suite_s = build_synthetic_probe_suite_v80(
        teacher_vocab=24,
        student_vocab=20,
        teacher_dim=8,
        student_dim=6,
        prompt_len=3,
        num_train=4,
        num_eval=4,
        num_protected_train=2,
        num_protected_eval=2,
        seed=2026,
    )
    t_ev = torch.cat([suite_s.eval_prompts, torch.full((4, 2), 2, dtype=torch.int64)], dim=1)
    t_pr = torch.cat([suite_s.protected_eval_prompts, torch.full((2, 2), 2, dtype=torch.int64)], dim=1)
    k_ids = torch.tensor([[2, 3], [2, 3], [2, 3], [2, 3]], dtype=torch.int64)
    for sc_e in (1.0e-170, 1.0e-300):
        a3_e = run_a3_protected_closed_form_arm_v80(
            suite_s,
            torch.full((4, 6), sc_e, dtype=torch.float64),
            k_ids,
            torch.full((4, 2), -1.0, dtype=torch.float64),
            t_ev,
            t_pr,
            prompt_len=3,
            gen_tokens=2,
            device=torch.device("cpu"),
            dtype=torch.float64,
            tile_v=8,
        )
        pr_e = a3_e["protected_ridge"]
        assert pr_e["fitted_update_l2"] > 0.0 and pr_e["applied_update_l2"] == 0.0
        assert pr_e["deployed_matches_fitted"] is False

    # R6-P1-04 & R6 Survivor #4: Nonfinite stored keys rejected; zero stored keys excluded; 1e-300 query hits!
    with pytest.raises(ValueError, match="finite"):
        ChordDyadicFactMemoryV80(
            torch.tensor([[float("nan"), 0.0], [-1.0, 0.0]], dtype=torch.float64),
            torch.tensor([0, 1], dtype=torch.int64),
            block_size=2,
        )
    mem_zk = ChordDyadicFactMemoryV80(
        torch.tensor([[0.0, 0.0], [-1.0, 0.0]], dtype=torch.float64),
        torch.tensor([0, 1], dtype=torch.int64),
        block_size=2,
    )
    with pytest.raises(ValueError, match="finite"):
        mem_zk.query(torch.tensor([[float("nan"), 0.0]], dtype=torch.float64))
    q_zk = mem_zk.query(torch.tensor([[1.0, 0.0]], dtype=torch.float64), min_cosine=0.0)
    assert int(q_zk["best_indices"][0].item()) == 1 and bool(q_zk["hit_mask"][0].item()) is False

    mem_allz = ChordDyadicFactMemoryV80(
        torch.zeros((2, 2), dtype=torch.float64), torch.tensor([0, 1], dtype=torch.int64), block_size=2
    )
    q_allz = mem_allz.query(torch.tensor([[1.0, 0.0]], dtype=torch.float64), min_cosine=-1.0)
    assert bool(q_allz["hit_mask"][0].item()) is False and float(q_allz["best_cosine"][0].item()) == 0.0

    # R6 Survivor #4: 1e-300 query hits exact index 0 (killed if downcast through FP32)!
    mem_sub = ChordDyadicFactMemoryV80(
        torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        torch.tensor([10, 20], dtype=torch.int64),
        block_size=1,
    )
    q_sub = mem_sub.query(torch.tensor([[1.0e-300, 0.0]], dtype=torch.float64), min_cosine=0.9)
    assert bool(q_sub["hit_mask"][0].item()) is True and int(q_sub["best_indices"][0].item()) == 0

    # R6-P1-05 & R6 Survivor #5: Mixed tokenizer interfaces reject alias; empty token {"": 0, "b": 1} rejected!
    ns = types.SimpleNamespace
    tok_alias = ns(
        get_vocab=lambda: {"a": 0, "b": 1, "alias": 0},
        convert_ids_to_tokens=lambda _i: ["a", "b"],
    )
    tok_conv_only = ns(convert_ids_to_tokens=lambda _i: ["a", "b"])
    tok_disagree = ns(get_vocab=lambda: {"a": 0, "b": 1}, convert_ids_to_tokens=lambda _i: ["b", "a"])
    for tt, ts in (
        (tok_alias, tok_conv_only),
        (tok_conv_only, tok_alias),
        (tok_disagree, tok_conv_only),
        (ns(get_vocab=lambda: {"": 0, "b": 1}), ns(get_vocab=lambda: {"": 0, "b": 1})),  # R6 Survivor #5!
    ):
        with pytest.raises(ValueError):
            _verify_shared_tokenizer_alignment_v80(tt, ts, 2)
    # Valid mixed-interface pair (one get_vocab, one convert_ids_to_tokens) accepted!
    _verify_shared_tokenizer_alignment_v80(ns(get_vocab=lambda: {"a": 0, "b": 1}), tok_conv_only, 2)

    # R6-P1-06: Cross-dtype duplicate facts rejected & tampered fact digest invalidates enclosing suite!
    fc_dup_dt = type(suite_s.fact_corpus)(
        **{
            **suite_s.fact_corpus.__dict__,
            "eval_keys": suite_s.fact_corpus.train_keys.double(),
            "eval_answers": suite_s.fact_corpus.train_answers.clone(),
        }
    )
    chk_dt = verify_fact_corpus_integrity_v80(fc_dup_dt)
    assert chk_dt["cross_disjoint"] is False and chk_dt["disjoint_verified"] is False
    fc_bad_sha = type(suite_s.fact_corpus)(**{**suite_s.fact_corpus.__dict__, "eval_content_sha256": "0" * 64})
    assert verify_fact_corpus_integrity_v80(fc_bad_sha)["hashes_match_stored"] is False
    assert (
        verify_probe_suite_integrity_v80(type(suite_s)(**{**suite_s.__dict__, "fact_corpus": fc_bad_sha}))[
            "integrity_ok"
        ]
        is False
    )

    # R6-P1-07(a): Consistent tiled contraction & Higham cancellation rejection on 1e16/-1e16 uniform head!
    h_can = torch.ones((2, 8), dtype=torch.float64)
    w_can = torch.ones((8, 8), dtype=torch.float64)
    w_can[:, 0] = 1.0e16
    w_can[:, 1] = -1.0e16
    ids_c = torch.zeros((2, 1), dtype=torch.int64)
    tiled_c = tiled_topk_and_tail_logp_v80(h_can, w_can, ids_c, tile_v=4)
    assert bool((tiled_c["topk_logp"] <= 1.0e-12).all().item())
    assert bool(tiled_c["distribution_valid"].any().item()) is False
    head_can = torch.nn.Linear(8, 8, bias=False, dtype=torch.float64)
    head_can.weight.data.copy_(w_can)
    w_before = head_can.weight.detach().clone()
    st_can = apply_on_policy_gkd_step_v80(
        h_can,
        head_can,
        topk_common_ids=ids_c,
        topk_logp_q=torch.full((2, 1), -2.0794415416798357, dtype=torch.float64),
        tail_mass=torch.full((2,), 0.875, dtype=torch.float64),
        mode="forward_kl",
        tile_v=4,
    )
    assert st_can["ok"] is False and torch.equal(head_can.weight, w_before)
    st_sft_can = apply_on_policy_gkd_step_v80(
        h_can, head_can, target_ids=torch.zeros((2,), dtype=torch.int64), mode="sft", tile_v=4
    )
    assert st_sft_can["ok"] is False and torch.equal(head_can.weight, w_before)


def test_r8_close_all_astra_r7_findings_and_3_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 11 Astra R7 findings (1 P0, 7 P1, 3 P2 + R7-P2-04) and kill ALL 3 R7 surviving mutations."""
    # 1. R7-P0-01 & R7-P2-04: GPU count binding, distinct eval/protected splits, model_revisions,
    # payload-bound single-use attestation tokens, and --help/-h raising ValueError (not SystemExit(0)).
    t64, ti, gk_live = (
        lambda x: torch.tensor(x, dtype=torch.float64),  # noqa: E731
        lambda x: torch.tensor(x, dtype=torch.int64),  # noqa: E731
        {"required_protected_tiers": ("math_prot",), "evaluation_mode": "live_certified"},
    )
    parser_r = build_arg_parser_v80(raise_on_error=True)
    for h_flag in (["--help"], ["-h"], ["--live-hf", "--device=cuda:0", "--help"]):
        with pytest.raises(ValueError):
            parser_r.parse_args(h_flag)
    for bp in (
        _auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:1"], rt_overrides={"gpu_count": 2}),
        _auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:256"], rt_overrides={"gpu_count": 257}),
        _auth_prov(monkeypatch, rt_overrides={"gpu_count": True}),
        _auth_prov(monkeypatch, dataset_splits={"heldout_eval": _H1, "protected_eval": _H1}),
        _auth_prov(monkeypatch, dataset_splits={"protected_eval": _H2}),
        _auth_prov(monkeypatch, model_revision="a" * 40, model_revisions={"foo": "x"}),
        _auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:0", "--help"]),
        _auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:0", "-h"]),
    ):
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(_signed_live_evidence(bp), **gk_live)

    # Payload-bound single-use token: mutated evidence fails, valid evidence passes ONCE, replay fails!
    ev_signed = _signed_live_evidence(_auth_prov(monkeypatch))
    with pytest.raises(ValueError, match="payload digest"):
        evaluate_blackbox_recreation_gates_v80({**ev_signed, "active_token_speedup_80": 9.9}, **gk_live)
    ev_once = _signed_live_evidence(_auth_prov(monkeypatch))
    assert evaluate_blackbox_recreation_gates_v80(ev_once, **gk_live)["verdict"] == "PASS"
    with pytest.raises(ValueError, match="attestation token"):
        evaluate_blackbox_recreation_gates_v80(ev_once, **gk_live)

    # 2. R7-P1-01 & R7-P1-02: Extreme dynamic-range Gram underflow, dense 1-ULP rank collapse, & exact 0.05 boundary.
    h_u = t64([[3.0 * (2.0**100), 4.0 * (2.0**100)], [2.0**-971, 2.0**-971]])
    assert detect_frozen95_feasibility_v80(h_u, t64([[1.0], [0.25]]))["cert_valid"] is False
    assert (
        detect_frozen95_feasibility_v80(t64([[5.0, 2.75], [6.25, 3.4375000000000004]]), t64([[5.0], [6.25]]))[
            "cert_valid"
        ]
        is False
    )
    r_str = detect_frozen95_feasibility_v80(t64([[1.0, 0.0], [0.0, 0.0]]), t64([[1.0], [0.0]]))
    assert r_str["cert_valid"] is True and r_str["frozen95_feasible"] is True
    r_bdr = detect_frozen95_feasibility_v80(t64([[1.0], [0.0]]), t64([[1.0], [0.22941573387080327]]))
    assert r_bdr["cert_valid"] is True and r_bdr["orth_energy_frac"] > 0.05 and r_bdr["frozen95_feasible"] is False

    # 3. R7-P1-03 & R7-P2-01: Signed-zero & positive scalar-multiple fact duplicates + exact key_valid payload bytes.
    suite_r8 = build_synthetic_probe_suite_v80(
        teacher_vocab=24,
        student_vocab=20,
        teacher_dim=8,
        student_dim=6,
        prompt_len=3,
        num_train=4,
        num_eval=4,
        num_protected_train=2,
        num_protected_eval=2,
        seed=2026,
    )
    fc_base = suite_r8.fact_corpus
    k_pos0, k_neg0 = (
        t64([[0.0, 1.0] + [0.0] * (fc_base.key_dim - 2)]),
        t64([[-0.0, 1.0] + [0.0] * (fc_base.key_dim - 2)]),
    )
    fc_signed0 = type(fc_base)(
        **{
            **fc_base.__dict__,
            "train_keys": torch.cat([k_pos0, fc_base.train_keys[1:].double()], dim=0),
            "eval_keys": torch.cat([k_neg0, fc_base.eval_keys[1:].double()], dim=0),
        }
    )
    chk_s0 = verify_fact_corpus_integrity_v80(fc_signed0)
    assert chk_s0["cross_disjoint"] is False and chk_s0["disjoint_verified"] is False
    chk_sc = verify_fact_corpus_integrity_v80(
        type(fc_base)(**{**fc_base.__dict__, "eval_keys": fc_base.train_keys.double() * 3.7})
    )
    assert chk_sc["cross_disjoint"] is False and chk_sc["disjoint_verified"] is False
    mem_pb = ChordDyadicFactMemoryV80(t64([[1.0, 0.0], [0.0, 1.0]]), ti([0, 1]), block_size=2)
    assert mem_pb.memory_payload_bytes == 2 * 2 * 2 * 8 + 2 * 1 + 2 * 8 + 1 * 2 * 8 + 1 * 8

    # 4. R7-P1-04: Common +1e16 bias preserves [0, 1] dot precision & uniform-bias invariance across all tiled ops!
    h_b, w_b, b_eq, b_un, ids_b = (
        t64([[1.0]]),
        t64([[0.0], [1.0]]),
        t64([1.0e16, 1.0e16]),
        t64([0.0, 1.0e16]),
        ti([[0, 1]]),
    )
    t_eq = tiled_topk_and_tail_logp_v80(h_b, w_b, ids_b, lm_bias=b_eq, tile_v=1)
    assert bool(t_eq["distribution_valid"].all().item()) is True
    kl_eq = coarsened_topk_kl_tv_f64_v80(
        torch.log(t64([[0.5, 0.5]])),
        t64([0.0]),
        t_eq["topk_logits"],
        t_eq["logz"],
        student_topk_logp=t_eq["topk_logp"],
        student_tail_logp=t_eq["tail_logp"],
    )
    expected_kl = 0.5 * (math.log(0.5) - (-math.log(1.0 + math.e))) + 0.5 * (
        math.log(0.5) - (1.0 - math.log(1.0 + math.e))
    )
    assert abs(float(kl_eq["kl_forward"][0].item()) - expected_kl) < 1.0e-12
    _, lzs_eq = tiled_logsumexp_shifted_lm_head_v80(h_b, w_b, lm_bias=b_eq, tile_v=1)
    assert abs(float(lzs_eq[0].item()) - math.log(1.0 + math.exp(-1.0))) < 1.0e-12
    assert (
        bool(tiled_topk_and_tail_logp_v80(h_b, w_b, ids_b, lm_bias=b_un, tile_v=1)["distribution_valid"].any().item())
        is False
    )
    head_b = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        head_b.weight.copy_(w_b)
        head_b.bias.copy_(b_eq)
    st_b = apply_on_policy_gkd_step_v80(h_b, head_b, target_ids=ti([0]), mode="sft", lr=1.0e-2, tile_v=1)
    assert st_b["ok"] is True and st_b["weight_update_l2"] > 0.0

    # 5. R7-P1-05: Fisher pullback rejects cancelled-dot logits (distribution_valid=False -> psd_valid=False).
    pb_bad = compute_behavioral_fisher_pullback_v80(
        t64([[1.0, 1.0, 1.0]]), t64([[1.0e16, 1.0, -1.0e16], [1.0e16, 0.0, -1.0e16]]), ti([[0, 1]]), tile_v=2
    )
    assert pb_bad["psd_valid"] is False

    # 6. R7-P1-06 & R7-P2-02: Non-finite lm_bias fails closed across ALL 3 GKD modes; lr=1e-200 preserves update_l2 > 0.
    head_inf = torch.nn.Linear(2, 3, bias=True, dtype=torch.float64)
    with torch.no_grad():
        head_inf.weight.copy_(t64([[0.2, -0.1], [-0.3, 0.4], [0.1, 0.2]]))
        head_inf.bias.copy_(t64([0.0, 0.0, -float("inf")]))
    w_inf0, h_inf = head_inf.weight.detach().clone(), t64([[1.0, -0.5]])
    kl_kw_inf = {"topk_common_ids": ti([[0, 1]]), "topk_logp_q": torch.log(t64([[0.5, 0.4]])), "tail_mass": t64([0.1])}
    for mode_i, kw_i in (("sft", {"target_ids": ti([0])}), ("forward_kl", kl_kw_inf), ("reverse_kl", kl_kw_inf)):
        res_i = apply_on_policy_gkd_step_v80(h_inf, head_inf, mode=mode_i, tile_v=2, **kw_i)
        assert res_i["ok"] is False and torch.equal(head_inf.weight.detach(), w_inf0)
    head_tiny = torch.nn.Linear(2, 3, bias=False, dtype=torch.float64)
    with torch.no_grad():
        head_tiny.weight.zero_()
    st_tiny = apply_on_policy_gkd_step_v80(h_inf, head_tiny, target_ids=ti([0]), mode="sft", lr=1.0e-200, tile_v=2)
    assert st_tiny["ok"] is True and st_tiny["weight_update_l2"] > 0.0

    # 7. R7-P1-07: Oversized lm_weight / lm_bias shape mismatch rejected in tiled evaluator!
    vm4 = CommonVocabMappingV80(4, 4, 3, eos_token_id=0, pad_token_id=1)
    ev4 = HeldOutEvaluatorV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float64), vm4)
    seq4, fh2 = ti([[0, 3, 0, 0]]), lambda x: torch.ones((x.shape[0], x.shape[1], 2), dtype=torch.float64)  # noqa: E731
    with pytest.raises(ValueError, match="lm_weight"):
        ev4.evaluate_sequence_divergence(
            None,
            seq4,
            prompt_len=1,
            student_tiled_head={
                "forward_hidden": fh2,
                "lm_weight": torch.zeros((5, 2), dtype=torch.float64),
                "tile_v": 2,
            },
        )
    with pytest.raises(ValueError, match="lm_bias"):
        ev4.evaluate_sequence_divergence(
            None,
            seq4,
            prompt_len=1,
            student_tiled_head={
                "forward_hidden": fh2,
                "lm_weight": torch.zeros((4, 2), dtype=torch.float64),
                "lm_bias": torch.zeros((5,), dtype=torch.float64),
                "tile_v": 2,
            },
        )

    # 8. R7-P2-03 — Kill ALL 3 R7 surviving mutations!
    t_ev8 = torch.cat([suite_r8.eval_prompts, torch.full((4, 2), 2, dtype=torch.int64)], dim=1)
    t_pr8 = torch.cat([suite_r8.protected_eval_prompts, torch.full((2, 2), 2, dtype=torch.int64)], dim=1)
    a3_s1 = run_a3_protected_closed_form_arm_v80(
        suite_r8,
        torch.full((4, 6), 1.0e-200, dtype=torch.float64),
        ti([[2, 3], [2, 3], [2, 3], [2, 3]]),
        torch.full((4, 2), -1.0, dtype=torch.float64),
        t_ev8,
        t_pr8,
        prompt_len=3,
        gen_tokens=2,
        device=torch.device("cpu"),
        dtype=torch.float64,
        tile_v=8,
    )
    pr_s1 = a3_s1["protected_ridge"]
    assert pr_s1["fitted_update_l2"] > 0.0 and pr_s1["deployment_rounding_error_l2"] > 0.0
    assert abs(pr_s1["deployment_rounding_error_l2"] - pr_s1["fitted_update_l2"]) <= 1.0e-12 * pr_s1["fitted_update_l2"]

    ns = types.SimpleNamespace
    tok_pre, tok_ok = ns(get_vocab=lambda: {"alias": 0, "a": 0, "b": 1}), ns(get_vocab=lambda: {"a": 0, "b": 1})
    for tt, ts in ((tok_pre, tok_ok), (tok_ok, tok_pre)):
        with pytest.raises(ValueError, match="alias"):
            _verify_shared_tokenizer_alignment_v80(tt, ts, 2)

    head_s3 = {"forward_hidden": fh2, "lm_weight": torch.zeros((4, 2), dtype=torch.float64), "tile_v": 2}
    d_s3_dense = ev4.evaluate_sequence_divergence(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float64), seq4, prompt_len=1
    )
    d_s3_tiled = ev4.evaluate_sequence_divergence(None, seq4, prompt_len=1, student_tiled_head=head_s3)
    assert abs(float(d_s3_dense["per_seq_token_agreement"][0].item()) - (2.0 / 3.0)) < 1.0e-12
    assert abs(float(d_s3_tiled["per_seq_token_agreement"][0].item()) - (2.0 / 3.0)) < 1.0e-12


def test_r9_close_all_17_astra_r8_findings_and_5_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 17 Astra R8 findings (2 P0, 11 P1, 4 P2) and kill ALL 5 surviving R8 mutations."""
    t64, ti, gk_live = (
        lambda x: torch.tensor(x, dtype=torch.float64),  # noqa: E731
        lambda x: torch.tensor(x, dtype=torch.int64),  # noqa: E731
        {"required_protected_tiers": ("math_prot",), "evaluation_mode": "live_certified"},
    )
    # 1. R8-P0-01: Explicit split roles (reject metadata/train-eval overlap; accept disjoint train+eval+protected).
    for bad_splits in (
        {"eval_cluster_ids": _H1, "protected_train_prompts": _H2},
        {"heldout_eval": _H1, "protected_eval": _H2, "train": _H1},
        {"heldout_eval": _H1, "protected_eval": _H2, "train": _H2},
    ):
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                _signed_live_evidence(_auth_prov(monkeypatch, dataset_splits=bad_splits)), **gk_live
            )
    ok_3split = _auth_prov(monkeypatch, dataset_splits={"heldout_eval": _H1, "protected_eval": _H2, "train": _H3})
    assert evaluate_blackbox_recreation_gates_v80(_signed_live_evidence(ok_3split), **gk_live)["verdict"] == "PASS"

    # 2. R8-P0-02: Atomic single-use token consumption under concurrent two-thread barrier race!
    ev_race, barrier, outcomes, out_lock = (
        _signed_live_evidence(_auth_prov(monkeypatch)),
        threading.Barrier(2),
        [],
        threading.Lock(),
    )

    def _consume() -> None:
        ev_copy = {
            **ev_race,
            "run_provenance": {**ev_race["run_provenance"], "extra": dict(ev_race["run_provenance"]["extra"])},
        }
        barrier.wait()
        try:
            res_tag = str(evaluate_blackbox_recreation_gates_v80(ev_copy, **gk_live)["verdict"])
        except ValueError:
            res_tag = "VALUE_ERROR"
        with out_lock:
            outcomes.append(res_tag)

    t1, t2 = threading.Thread(target=_consume), threading.Thread(target=_consume)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert sorted(outcomes) == ["PASS", "VALUE_ERROR"]

    # 3. R8-P1-01: Locked preregistered thresholds cannot be overridden under live_certified!
    ev_hi_kl = _base_live_evidence(_auth_prov(monkeypatch))
    ev_hi_kl["full_seq_kl_forward_ucb"] = 0.09
    prov_kl = {**ev_hi_kl["run_provenance"], "extra": dict(ev_hi_kl["run_provenance"]["extra"])}
    ev_hi_kl["run_provenance"] = prov_kl
    prov_kl["extra"]["live_eval_attestation_token"] = _mint_live_eval_attestation_token_v80(ev_hi_kl)
    with pytest.raises(ValueError, match="overridden preregistered thresholds"):
        evaluate_blackbox_recreation_gates_v80(ev_hi_kl, max_seq_kl_ucb_95=0.1, **gk_live)
    assert evaluate_blackbox_recreation_gates_v80(ev_hi_kl, **gk_live)["verdict"] == "FAIL"

    # 4. R8-P1-02 & R8-P1-03: Frozen95 Gram rank-resolution floor & consistent zero-threshold uncertainty!
    r_sp = detect_frozen95_feasibility_v80(t64([[1.0, 7.0], [1.0, 7.0]]), t64([[1.0], [1.0]]), rel_sv_tol=1.0e-10)
    assert r_sp["cert_valid"] is False and r_sp["cert_scope"] == "numerical_truncated_span"
    assert (
        detect_frozen95_feasibility_v80(t64([[1.0], [2.0]]), t64([[1.0e-6], [2.0e-6]]), threshold_orth_frac=0.0)[
            "cert_valid"
        ]
        is False
    )
    r_full = detect_frozen95_feasibility_v80(
        torch.eye(2, dtype=torch.float64), t64([[1.0e-6], [2.0e-6]]), threshold_orth_frac=0.0
    )
    assert r_full["cert_valid"] is True and r_full["frozen95_feasible"] is True
    r_orth = detect_frozen95_feasibility_v80(t64([[1.0], [2.0]]), t64([[2.0], [-1.0]]), threshold_orth_frac=0.0)
    assert r_orth["cert_valid"] is True and r_orth["frozen95_feasible"] is False

    # 5. R8-P1-04: Layout-independent & rounding-boundary-free fact disjointness (exact 16-dim witness)!
    fc9 = build_independent_fact_corpus_v80(num_train=4, num_eval=4, key_dim=16, seed=1337)
    x_vec = t64([63.0, 37.0, 15.0, 40.0, 20.0, 43.0, 27.0, 3.0] + [0.0] * 8)
    tr_lay, ev_lay = fc9.train_keys.double().clone(), fc9.eval_keys.double().clone()
    tr_lay[0], ev_lay[0] = x_vec, 2.0 * x_vec
    ev_strided = ev_lay.transpose(0, 1).contiguous().transpose(0, 1)  # stride (1, d)!
    chk_lay = verify_fact_corpus_integrity_v80(
        type(fc9)(**{**fc9.__dict__, "train_keys": tr_lay, "eval_keys": ev_strided})
    )
    assert chk_lay["cross_disjoint"] is False and chk_lay["disjoint_verified"] is False
    tr_bdr, ev_bdr = fc9.train_keys.double().clone(), fc9.eval_keys.double().clone()
    v_bdr = t64([5761.0, 3.0] + [0.0] * (fc9.key_dim - 2))
    tr_bdr[0], ev_bdr[0] = v_bdr, 3.7 * v_bdr
    chk_bdr = verify_fact_corpus_integrity_v80(type(fc9)(**{**fc9.__dict__, "train_keys": tr_bdr, "eval_keys": ev_bdr}))
    assert chk_bdr["cross_disjoint"] is False and chk_bdr["disjoint_verified"] is False

    # 6. R8-P1-05: Rollout sampler & A6 sequence logp preserve uniform +1e16 bias invariance!
    hd_b = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_b.weight.copy_(t64([[0.0], [1.0]]))
        hd_b.bias.copy_(t64([1.0e16, 1.0e16]))
    m_b: Any = types.SimpleNamespace(
        d_model=1,
        lm_head=hd_b,
        forward_hidden=lambda ids: torch.ones((ids.shape[0], ids.shape[1], 1), dtype=torch.float64),
    )
    p_b = torch.zeros((1, 2), dtype=torch.int64)
    assert int(student_tiled_rollout_v80(m_b, p_b, max_new_tokens=1, greedy=True, tile_v=1)[0, 0].item()) == 1
    lp0 = float(_student_seq_logp_tiled_v80(m_b, p_b, ti([[0]]), tile_v=1)[0].item())
    lp1 = float(_student_seq_logp_tiled_v80(m_b, p_b, ti([[1]]), tile_v=1)[0].item())
    assert abs(lp0 - (-math.log(1.0 + math.e))) < 1.0e-12 and abs(lp1 - (1.0 - math.log(1.0 + math.e))) < 1.0e-12
    assert abs(math.exp(lp0) + math.exp(lp1) - 1.0) < 1.0e-12

    # 7. R8-P1-06: Held-out tiled evaluator rejects cancelled & non-uniform huge-bias logits!
    vm2 = CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1)
    ev2 = HeldOutEvaluatorV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 2), dtype=torch.float64), vm2)
    seq2 = ti([[0, 1]])
    for h_bad in (
        {
            "forward_hidden": lambda x: torch.ones((x.shape[0], x.shape[1], 3), dtype=torch.float64),
            "lm_weight": t64([[1.0e16, 1.0, -1.0e16], [1.0e16, 0.0, -1.0e16]]),
            "tile_v": 1,
        },
        {
            "forward_hidden": lambda x: torch.ones((x.shape[0], x.shape[1], 1), dtype=torch.float64),
            "lm_weight": t64([[0.0], [1.0]]),
            "lm_bias": t64([0.0, 1.0e16]),
            "tile_v": 1,
        },
    ):
        d_bad = ev2.evaluate_sequence_divergence(None, seq2, prompt_len=1, student_tiled_head=h_bad)
        assert d_bad["distribution_valid"] is False and d_bad["exact_marginalized"] is False

    # 8. R8-P1-07: Fisher pullback rejects OTHER derivative cancellation AND probability underflow!
    for tv in (1, 2, 3):
        assert (
            compute_behavioral_fisher_pullback_v80(
                torch.zeros((1, 1), dtype=torch.float64), t64([[0.0], [1.0e16], [1.0], [-1.0e16]]), ti([[0]]), tile_v=tv
            )["psd_valid"]
            is False
        )
    for tk in (ti([[0]]), ti([[0, 1]])):
        assert (
            compute_behavioral_fisher_pullback_v80(
                torch.zeros((1, 1), dtype=torch.float64),
                t64([[0.0], [1.0e175]]),
                tk,
                student_lm_bias=t64([0.0, -800.0]),
                tile_v=1,
            )["psd_valid"]
            is False
        )

    # 9. R8-P1-08 & R8-P2-02: Winning-row SFT & forward-KL cancellation-free gradients + proposed vs deployed norm!
    h_w, exp_u = t64([[1.0e18]]), math.exp(-40.0) * 1.0e18
    for g_mode, g_kw in (
        ("sft", {"target_ids": ti([0])}),
        ("forward_kl", {"topk_common_ids": ti([[0]]), "topk_logp_q": t64([[0.0]]), "tail_mass": t64([0.0])}),
    ):
        hd_w = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_w.weight.zero_()
            hd_w.bias.copy_(t64([0.0, -40.0]))
        st_w = apply_on_policy_gkd_step_v80(h_w, hd_w, lr=1.0, mode=g_mode, tile_v=1, **g_kw)
        assert st_w["ok"] is True and st_w["deployed_matches_proposed"] is True
        assert (
            abs(float(hd_w.weight[0, 0].item()) - exp_u) < 1.0e-8
            and abs(float(hd_w.weight[1, 0].item()) + exp_u) < 1.0e-8
        )
        assert abs(st_w["proposed_update_l2"] - (exp_u * math.sqrt(2.0))) < 1.0e-8

    hd_one = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_one.weight.fill_(1.0)
    st_one = apply_on_policy_gkd_step_v80(
        torch.tensor([[1.0]], dtype=torch.float64),
        hd_one,
        target_ids=torch.tensor([0], dtype=torch.int64),
        mode="sft",
        lr=1.0e-200,
        tile_v=1,
    )
    assert st_one["ok"] is True and st_one["proposed_update_l2"] > 0.0
    assert st_one["deployed_update_l2"] == 0.0 and st_one["deployed_matches_proposed"] is False

    # 10. R8-P1-09: Coarsened KL fallback rejects unresolved student tail when teacher tail is 0!
    lz_40 = torch.logsumexp(torch.tensor([[0.0, 0.0, -40.0]], dtype=torch.float64), dim=-1)
    kl_unres = coarsened_topk_kl_tv_f64_v80(
        torch.log(torch.tensor([[0.5, 0.5]], dtype=torch.float64)),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        lz_40,
    )
    assert kl_unres["valid"].tolist() == [False]

    # 11. R8-P1-10: Subnormal protected ridge relative error stays exact 1.0!
    r_sub = fit_protected_blackbox_ridge_v80(
        torch.zeros((1, 1), dtype=torch.float64), torch.tensor([[1.0e-310]], dtype=torch.float64)
    )
    assert r_sub["ok"] is True and abs(r_sub["rel_fit_error"] - 1.0) < 1.0e-12
    assert abs(r_sub["rel_fit_energy_error"] - 1.0) < 1.0e-12

    # 12. R8-P1-11 & R8-P2-03: FP32 1e9 student head A3 deployment mismatch fails G0 & pipeline + schedule semantics!
    suite_1e9 = build_synthetic_probe_suite_v80(
        teacher_vocab=24,
        student_vocab=20,
        teacher_dim=8,
        student_dim=6,
        prompt_len=3,
        num_train=4,
        num_eval=4,
        num_protected_train=2,
        num_protected_eval=2,
        seed=2026,
        dtype=torch.float32,
    )
    with torch.no_grad():
        suite_1e9.student_init_state["lm_head.weight"] = torch.full_like(
            suite_1e9.student_init_state["lm_head.weight"], 1.0e9
        )
    p_1e9 = run_blackbox_recreation_probe_v80(suite=suite_1e9, gen_tokens=2, top_k=4, dtype=torch.float32)
    assert p_1e9["arms"]["A3_protected_closed_form"]["protected_ridge"]["deployed_matches_fitted"] is False
    assert p_1e9["gates"]["gates"]["G0_all_solvers_and_certs_ok"] is False
    assert p_1e9["ok"] is False and p_1e9["gates"]["verdict"] == "SYNTHETIC_SMOKE_FAIL"
    assert p_1e9["synthetic_schedule_semantics"]["g1_g2_live_only_untested_in_single_pass_smoke"] is True
    assert p_1e9["gates"]["live_certified_only_gates"] == ["G1_active_efficiency_80", "G2_active_efficiency_95"]

    # 13. R8-P2-01: Identical keys [1, 1] and [1, 2] hit exact min_cosine=1.0 with exact_certified=True!
    k_ep = torch.tensor([[1.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    mem_ep = ChordDyadicFactMemoryV80(k_ep, torch.tensor([0, 1], dtype=torch.int64), block_size=2)
    q_ep = mem_ep.query(k_ep, min_cosine=1.0, exact_branch_and_bound=True)
    assert q_ep["hit_rate"] == 1.0 and q_ep["exact_certified"] is True
    assert bool((q_ep["best_cosine"] == 1.0).all().item())

    # 14. R8-P2-04: Kill ALL 5 surviving R8 guard mutations (M1..M5)!
    # M1: Recorded gpu_count=2 with 1 active GPU & cuda:0 MUST fail!
    with pytest.raises(ValueError, match="inconsistent with active"):
        evaluate_blackbox_recreation_gates_v80(
            _signed_live_evidence(
                _auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:0"], rt_overrides={"gpu_count": 2})
            ),
            required_protected_tiers=("math_prot",),
            evaluation_mode="live_certified",
        )
    # M2: Valid gpu_count=1 with 1 active GPU & cuda:1 MUST fail!
    with pytest.raises(ValueError, match="out of available"):
        evaluate_blackbox_recreation_gates_v80(
            _signed_live_evidence(
                _auth_prov(monkeypatch, argv=["--live-hf", "--device=cuda:1"], rt_overrides={"gpu_count": 1})
            ),
            required_protected_tiers=("math_prot",),
            evaluation_mode="live_certified",
        )
    # M3: H=(1, 1e-200)^T Gram-squaring underflow MUST be uncertified!
    assert (
        detect_frozen95_feasibility_v80(
            torch.tensor([[1.0], [1.0e-200]], dtype=torch.float64),
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        )["cert_valid"]
        is False
    )
    # M4: SFT with non-uniform [0, 1e16] bias MUST reject with 0 committed weight updates!
    hd_m4 = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_m4.weight.copy_(torch.tensor([[0.0], [1.0]], dtype=torch.float64))
        hd_m4.bias.copy_(torch.tensor([0.0, 1.0e16], dtype=torch.float64))
    w_m4_0 = hd_m4.weight.detach().clone()
    st_m4 = apply_on_policy_gkd_step_v80(
        torch.tensor([[1.0]], dtype=torch.float64),
        hd_m4,
        target_ids=torch.tensor([0], dtype=torch.int64),
        mode="sft",
        tile_v=1,
    )
    assert st_m4["ok"] is False and torch.equal(hd_m4.weight.detach(), w_m4_0)
    # M5: Upfront non-finite bias rejection fires BEFORE supervision validation!
    hd_m5 = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_m5.bias.copy_(torch.tensor([0.0, float("nan")], dtype=torch.float64))
    assert apply_on_policy_gkd_step_v80(torch.ones((1, 1), dtype=torch.float64), hd_m5, mode="sft")["ok"] is False
    assert (
        apply_on_policy_gkd_step_v80(torch.ones((1, 1), dtype=torch.float64), hd_m5, mode="forward_kl")["ok"] is False
    )


def test_r10_close_all_11_astra_r9_findings_oracle_race_and_4_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 11 Astra R9 findings (1 P0, 8 P1, 2 P2), oracle concurrency & ALL 4 R9 surviving mutations."""
    import chord_v80.blackbox_recreation.estimators_and_gates as eg_mod
    import chord_v80.blackbox_recreation.pipeline as pipe_mod

    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    gk_live = {"required_protected_tiers": ("math_prot",), "evaluation_mode": "live_certified"}

    # 1. R9-P0-01 & R9 Survivor #1: Strict closed split-role allowlist + metadata disjointness!
    for bad_sp in (
        {"contest": _H1, "protest": _H2},
        {"eval_stats": _H1, "protected_eval_stats": _H2},
        {"eval_count": _H1, "protected_test_count": _H2},
        {"unprotected_eval": _H1, "test": _H2},
        {"heldout_eval": _H1, "protected_eval": _H2, "train_input_ids": _H2},
        {"heldout_eval": _H1, "protected_eval": _H2, "train_prompts_seeded": _H1},
        {"eval_cluster_ids": _H1, "protected_eval": _H2},
        {"heldout_eval": _H1, "protected_eval": _H2, "eval_cluster_ids": _H1},
    ):
        with pytest.raises(ValueError):
            evaluate_blackbox_recreation_gates_v80(
                _signed_live_evidence(_auth_prov(monkeypatch, dataset_splits=bad_sp)), **gk_live
            )
    ok_meta = _auth_prov(
        monkeypatch, dataset_splits={"heldout_eval": _H1, "protected_eval": _H2, "eval_cluster_ids": _H3}
    )
    assert evaluate_blackbox_recreation_gates_v80(_signed_live_evidence(ok_meta), **gk_live)["verdict"] == "PASS"

    # 2. R9-P2-02 Survivor #2: Deterministic lock-interleaving killer around attestation token lookup & pop!
    class _BarrierGetDict(dict[str, str]):
        def __init__(self) -> None:
            super().__init__()
            self.bar = threading.Barrier(2)

        def get(self, key: Any, default: Any = None) -> Any:
            val = super().get(key, default)
            if val is not None:
                try:
                    self.bar.wait(timeout=0.15)
                except threading.BrokenBarrierError:
                    pass
            return val

    monkeypatch.setattr(eg_mod, "_LIVE_EVAL_ATTESTATION_TOKENS_V80", _BarrierGetDict())
    ev_lk, lk_out, lk_m, start_b = (
        _signed_live_evidence(_auth_prov(monkeypatch)),
        [],
        threading.Lock(),
        threading.Barrier(2),
    )

    def _hit_lk() -> None:
        ev_c = {**ev_lk, "run_provenance": {**ev_lk["run_provenance"], "extra": dict(ev_lk["run_provenance"]["extra"])}}
        start_b.wait()
        try:
            v = str(evaluate_blackbox_recreation_gates_v80(ev_c, **gk_live)["verdict"])
        except ValueError:
            v = "VALUE_ERROR"
        with lk_m:
            lk_out.append(v)

    th1, th2 = threading.Thread(target=_hit_lk), threading.Thread(target=_hit_lk)
    th1.start()
    th2.start()
    th1.join()
    th2.join()
    assert sorted(lk_out) == ["PASS", "VALUE_ERROR"]

    # 3. R9-P2-02 Survivor #3: Threshold digest binding killer (mismatched threshold token MUST fail)!
    ev_th = _base_live_evidence(_auth_prov(monkeypatch))
    alt_thr = {**_PREREGISTERED_GATE_THRESHOLDS_V80, "max_seq_kl_ucb_95": 0.1}
    assert _evidence_attestation_digest_v80(ev_th) != _evidence_attestation_digest_v80(ev_th, thresholds=alt_thr)
    prov_th = {**ev_th["run_provenance"], "extra": dict(ev_th["run_provenance"]["extra"])}
    ev_th["run_provenance"] = prov_th
    prov_th["extra"]["live_eval_attestation_token"] = _mint_live_eval_attestation_token_v80(ev_th, thresholds=alt_thr)
    with pytest.raises(ValueError, match="payload digest"):
        evaluate_blackbox_recreation_gates_v80(ev_th, **gk_live)

    # 4. R9-P1-01: Fisher pullback rejects severely quantized nonzero subnormal probability (bias=-745, W=1e161)!
    for tk in (ti([[0]]), ti([[0, 1]])):
        assert (
            compute_behavioral_fisher_pullback_v80(
                torch.zeros((1, 1), dtype=torch.float64),
                t64([[0.0], [1.0e161]]),
                tk,
                student_lm_bias=t64([0.0, -745.0]),
                tile_v=1,
            )["psd_valid"]
            is False
        )

    # 5. R9-P1-02: Shift-centered rollout sampling (50/50 at W=[1e16,1e16]) & unresolved bias-cancellation rejection!
    fh1 = lambda ids: torch.ones((ids.shape[0], ids.shape[1], 1), dtype=torch.float64)  # noqa: E731
    hd_eq = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_eq.weight.fill_(1.0e16)
    m_eq: Any = types.SimpleNamespace(d_model=1, lm_head=hd_eq, forward_hidden=fh1)
    torch.manual_seed(42)
    draws = student_tiled_rollout_v80(
        m_eq, torch.zeros((4096, 1), dtype=torch.int64), max_new_tokens=1, greedy=False, tile_v=1
    )
    assert 0.46 < float((draws == 1).to(torch.float64).mean().item()) < 0.54
    hd_bc = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_bc.weight.fill_(1.0e16)
        hd_bc.bias.copy_(t64([0.0, 1.0]))
    m_bc: Any = types.SimpleNamespace(d_model=1, lm_head=hd_bc, forward_hidden=fh1)
    assert student_tiled_rollout_v80(
        m_bc, torch.zeros((1, 1), dtype=torch.int64), max_new_tokens=1, greedy=True, tile_v=1
    ).tolist() == [[1]]
    hd_cancel = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_cancel.weight[0].copy_(t64([1.0e16, 1.0, -1.0e16]))
        hd_cancel.weight[1].zero_()
    m_cancel: Any = types.SimpleNamespace(
        d_model=3,
        lm_head=hd_cancel,
        forward_hidden=lambda ids: torch.ones((ids.shape[0], ids.shape[1], 3), dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="unresolved logit"):
        student_tiled_rollout_v80(
            m_cancel, torch.zeros((1, 1), dtype=torch.int64), max_new_tokens=1, greedy=True, tile_v=1
        )

    # 6. R9-P1-03: A6 sequence likelihood rejects cancelled contractions (never emits logp > 0 / sum > 1)!
    hd_a6 = torch.nn.Linear(5, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_a6.weight[0].copy_(t64([1.0e16, 1.0, 1.0, 1.0, -1.0e16]))
        hd_a6.weight[1].zero_()
    m_a6: Any = types.SimpleNamespace(
        d_model=5,
        lm_head=hd_a6,
        forward_hidden=lambda ids: torch.ones((ids.shape[0], ids.shape[1], 5), dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="unresolved logit"):
        _student_seq_logp_tiled_v80(
            m_a6, torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64), tile_v=1
        )

    # 7. R9-P1-04: Reverse-KL winning-row exact derivative & zero-sum gradient conservation!
    hd_rk = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_rk.weight.zero_()
        hd_rk.bias.copy_(t64([0.0, -40.0]))
    st_rk = apply_on_policy_gkd_step_v80(
        t64([[1.0e18]]),
        hd_rk,
        topk_common_ids=ti([[0]]),
        topk_logp_q=t64([[math.log(0.5)]]),
        tail_mass=t64([0.5]),
        lr=1.0,
        mode="reverse_kl",
        tile_v=1,
    )
    ref_rk, w0, w1 = 40.0 * math.exp(-40.0) * 1.0e18, float(hd_rk.weight[0, 0].item()), float(hd_rk.weight[1, 0].item())
    assert st_rk["ok"] is True and abs(w0 + ref_rk) < 1.0e-6 and abs(w1 - ref_rk) < 1.0e-6 and abs(w0 + w1) < 1.0e-9

    # 8. R9-P1-05: Representable SFT & forward-KL updates under intermediate probability underflow fail closed!
    for m_u, kw_u in (
        ("sft", {"target_ids": ti([0])}),
        ("forward_kl", {"topk_common_ids": ti([[0]]), "topk_logp_q": t64([[0.0]]), "tail_mass": t64([0.0])}),
    ):
        hd_u = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_u.weight.zero_()
            hd_u.bias.copy_(t64([0.0, -800.0]))
        st_u = apply_on_policy_gkd_step_v80(t64([[1.0e300]]), hd_u, lr=1.0e47, mode=m_u, tile_v=1, **kw_u)
        assert st_u["ok"] is False and bool((hd_u.weight == 0.0).all().item())

    # 9. R9-P1-06: Shifted KL complement fallback rejects fabricated OTHER probability at shifts 1e4, 1e6, 1e9!
    for sh in (1.0e4, 1.0e6, 1.0e9):
        raw_z = t64([[sh, sh, sh - 40.0]])
        assert coarsened_topk_kl_tv_f64_v80(
            torch.log(t64([[0.4, 0.4]])), t64([0.2]), raw_z[:, :2], torch.logsumexp(raw_z, dim=-1)
        )["valid"].tolist() == [False]

    # 10. R9-P1-07: Held-out evaluator rejects malformed [1, 2, 2] teacher & student batches!
    vm2, seq_2x2 = CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1), ti([[0, 1], [1, 0]])
    ev_bad_t = HeldOutEvaluatorV80(lambda _x: torch.zeros((1, 2, 2), dtype=torch.float64), vm2)
    with pytest.raises(ValueError, match="Teacher logits"):
        ev_bad_t.evaluate_sequence_divergence(lambda x: torch.zeros((x.shape[0], x.shape[1], 2)), seq_2x2, prompt_len=1)
    ev_ok_t = HeldOutEvaluatorV80(lambda x: torch.zeros((x.shape[0], x.shape[1], 2), dtype=torch.float64), vm2)
    with pytest.raises(ValueError, match="forward_hidden"):
        ev_ok_t.evaluate_sequence_divergence(
            None,
            seq_2x2,
            prompt_len=1,
            student_tiled_head={
                "forward_hidden": lambda _x: torch.ones((1, 2, 2), dtype=torch.float64),
                "lm_weight": torch.zeros((2, 2), dtype=torch.float64),
                "tile_v": 1,
            },
        )

    # 11. R9-P1-08: Alphabet metadata bound into corpus digest & answer range validated!
    fc16 = build_independent_fact_corpus_v80(num_train=4, num_eval=4, alphabet_size=16, key_dim=8, seed=7)
    assert (
        verify_fact_corpus_integrity_v80(type(fc16)(**{**fc16.__dict__, "alphabet_size": 256}))["hashes_match_stored"]
        is False
    )
    assert (
        verify_fact_corpus_integrity_v80(
            type(fc16)(**{**fc16.__dict__, "eval_answers": torch.full_like(fc16.eval_answers, 16)})
        )["answers_range_ok"]
        is False
    )

    # 12. R9-P2-01: Nonparallel FP64 vectors normalizing identically rejected at min_cosine=1.0; true scaled passes!
    mem_col = ChordDyadicFactMemoryV80(t64([[4.0, 3.0]]), ti([7]), block_size=1)
    q_nonp = mem_col.query(t64([[4.000000000000001, 3.0000000000000004]]), min_cosine=1.0)
    assert q_nonp["hit_rate"] == 0.0 and q_nonp["threshold_uncertain"] is True and q_nonp["exact_certified"] is False
    q_par = mem_col.query(t64([[8.0, 6.0]]), min_cosine=1.0)
    assert q_par["hit_rate"] == 1.0 and q_par["threshold_uncertain"] is False and q_par["exact_certified"] is True
    q_mix = mem_col.query(t64([[4.0, 3.0], [0.0, 1.0], [4.0, 3.0 + 2.0e-7]]), min_cosine=1.0)
    assert q_mix["hit_mask"].tolist() == [True, False, False] and q_mix["threshold_uncertain"] is True

    # 13. R9-P2-02 Survivor #4: Spy exact zb_ceiling_pred_abs_err passed into gate equals deployed residual error!
    captured_ev, orig_eval_gates = [], pipe_mod.evaluate_blackbox_recreation_gates_v80

    def _spy_gates(ev: Any, **kw: Any) -> dict[str, Any]:
        captured_ev.append(dict(ev))
        return orig_eval_gates(ev, **kw)

    monkeypatch.setattr(pipe_mod, "evaluate_blackbox_recreation_gates_v80", _spy_gates)
    s_g6 = build_synthetic_probe_suite_v80(
        teacher_vocab=24,
        student_vocab=20,
        teacher_dim=8,
        student_dim=6,
        prompt_len=3,
        num_train=4,
        num_eval=4,
        num_protected_train=2,
        num_protected_eval=2,
        seed=2026,
        dtype=torch.float32,
    )
    with torch.no_grad():
        s_g6.student_init_state["lm_head.weight"] = torch.full_like(s_g6.student_init_state["lm_head.weight"], 1.0e9)
    p_g6 = run_blackbox_recreation_probe_v80(suite=s_g6, gen_tokens=2, top_k=4, dtype=torch.float32)
    a3_g6 = p_g6["arms"]["A3_protected_closed_form"]
    exp_g6 = abs(a3_g6["frozen95"]["orth_energy_frac"] - a3_g6["protected_ridge"]["deployed_rel_fit_energy_error"])
    assert len(captured_ev) == 1 and abs(captured_ev[0]["zb_ceiling_pred_abs_err"] - exp_g6) < 1.0e-12

    # 14. Oracle atomic concurrent pre-reservation: 2 simultaneous threads on max_calls=1 enter teacher ONCE!
    vm_o, entered, ent_lock, o_bar, o_res = (
        CommonVocabMappingV80(8, 8, 8, eos_token_id=0, pad_token_id=1),
        [0],
        threading.Lock(),
        threading.Barrier(2),
        [],
    )

    def _slow_teacher(x: Tensor) -> Tensor:
        with ent_lock:
            entered[0] += 1
        return torch.zeros((x.shape[0], x.shape[1], 8), dtype=torch.float32)

    orc = SealedTeacherOracleV80(_slow_teacher, vm_o, channel="O1", budget=OracleBudgetV80(max_calls=1))

    def _call_o(tok: int) -> None:
        o_bar.wait()
        try:
            orc.query(torch.full((1, 2), tok, dtype=torch.int64), max_new_tokens=1, greedy=True)
            tag = "OK"
        except BudgetExceededError:
            tag = "BUDGET"
        with ent_lock:
            o_res.append(tag)

    ot1, ot2 = threading.Thread(target=_call_o, args=(2,)), threading.Thread(target=_call_o, args=(3,))
    ot1.start()
    ot2.start()
    ot1.join()
    ot2.join()
    assert entered[0] == 1 and orc.meter.calls == 1 and sorted(o_res) == ["BUDGET", "OK"]


def test_r11_close_all_13_astra_r10_findings_and_3_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 13 Astra R10 findings (P0-01, P1-01..07, P2-01..05) and kill ALL 3 R10 surviving mutations."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    gk_live = {"required_protected_tiers": ("math_prot",), "evaluation_mode": "live_certified"}

    # 1. R10-P0-01: Strict pairwise disjointness across ALL 6 role pairs among eval/prot/train/meta!
    for bad_hashes in (
        {"heldout_eval": _H1, "protected_eval": _H2, "train": _H3, "eval_cluster_ids": _H3},
        {"heldout_eval": _H1, "protected_eval": _H1, "train": _H3, "eval_cluster_ids": _H4},
        {"heldout_eval": _H1, "protected_eval": _H2, "train": _H1, "eval_cluster_ids": _H4},
        {"heldout_eval": _H1, "protected_eval": _H2, "train": _H2, "eval_cluster_ids": _H4},
        {"heldout_eval": _H1, "protected_eval": _H2, "train": _H3, "eval_cluster_ids": _H1},
        {"heldout_eval": _H1, "protected_eval": _H2, "train": _H3, "eval_cluster_ids": _H2},
    ):
        ev_disj = _base_live_evidence(_auth_prov(monkeypatch))
        prov_d = {
            **ev_disj["run_provenance"],
            "dataset_splits": bad_hashes,
            "extra": dict(ev_disj["run_provenance"]["extra"]),
        }
        ev_disj["run_provenance"] = prov_d
        prov_d["extra"]["live_eval_attestation_token"] = _mint_live_eval_attestation_token_v80(ev_disj)
        with pytest.raises(ValueError, match="pairwise disjoint"):
            evaluate_blackbox_recreation_gates_v80(ev_disj, **gk_live)
    ev_4ok = _base_live_evidence(_auth_prov(monkeypatch))
    prov_4 = {
        **ev_4ok["run_provenance"],
        "dataset_splits": {"heldout_eval": _H1, "protected_eval": _H2, "train": _H3, "eval_cluster_ids": _H4},
        "extra": dict(ev_4ok["run_provenance"]["extra"]),
    }
    ev_4ok["run_provenance"] = prov_4
    prov_4["extra"]["live_eval_attestation_token"] = _mint_live_eval_attestation_token_v80(ev_4ok)
    assert evaluate_blackbox_recreation_gates_v80(ev_4ok, **gk_live)["all_gates_passed"] is True

    # 2. R10-P1-01: Scale-relative Fisher subnormal certification (normal bias=-700 PASS; -745/-746 at 1e22/1e161 FAIL)!
    z11 = torch.zeros((1, 1), dtype=torch.float64)
    for tk in (ti([[0]]), ti([[0, 1]])):
        assert (
            compute_behavioral_fisher_pullback_v80(
                z11, t64([[0.0], [1.0e161]]), tk, student_lm_bias=t64([0.0, -700.0]), tile_v=1
            )["psd_valid"]
            is True
        )
        for w_val, b_val in ((1.0e161, -745.0), (1.0e22, -745.0), (1.0e22, -746.0)):
            assert (
                compute_behavioral_fisher_pullback_v80(
                    z11, t64([[0.0], [w_val]]), tk, student_lm_bias=t64([0.0, b_val]), tile_v=1
                )["psd_valid"]
                is False
            )

    # 3. R10-P1-02: Anchor-shifted rollout resolves scalar-product rounding (exact greedy=1 & exact p1=0.952574)!
    fh15 = lambda ids: torch.full((ids.shape[0], ids.shape[1], 1), 1.5, dtype=torch.float64)  # noqa: E731
    hd_sp = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_sp.weight.copy_(t64([[14000000000000004.0], [14000000000000006.0]]))
    m_sp: Any = types.SimpleNamespace(d_model=1, lm_head=hd_sp, forward_hidden=fh15)
    assert student_tiled_rollout_v80(
        m_sp, torch.zeros((1, 1), dtype=torch.int64), max_new_tokens=1, greedy=True, tile_v=1
    ).tolist() == [[1]]
    hd_sp2 = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_sp2.weight.copy_(t64([[1.0e16], [1.0e16 + 2.0]]))
    m_sp2: Any = types.SimpleNamespace(d_model=1, lm_head=hd_sp2, forward_hidden=fh15)
    torch.manual_seed(123)
    d_sp2 = student_tiled_rollout_v80(
        m_sp2, torch.zeros((8192, 1), dtype=torch.int64), max_new_tokens=1, greedy=False, tile_v=1
    )
    assert 0.942 < float((d_sp2 == 1).to(torch.float64).mean().item()) < 0.963

    # 4. R10-P1-03 & R10-P2-05(a): Reverse-KL underflow guard catches extreme log-prob & huge lr/h updates!
    for h_r, lr_r, tk_r, lp_r in (
        (1.0e80, 1.0, [[0, 1]], [[0.0, -1.0e300]]),
        (1.0e300, 1.0e47, [[0]], [[0.0]]),
    ):
        hd_r = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_r.weight.zero_()
            hd_r.bias.copy_(t64([0.0, -800.0]))
        st_r = apply_on_policy_gkd_step_v80(
            t64([[h_r]]),
            hd_r,
            topk_common_ids=ti(tk_r),
            topk_logp_q=t64(lp_r),
            tail_mass=t64([0.0]),
            lr=lr_r,
            mode="reverse_kl",
            tile_v=1,
        )
        assert st_r["ok"] is False and bool((hd_r.weight == 0.0).all().item())

    # 5. R10-P1-04: Low-precision FP32/FP16 KL complement fallback rejects fabricated OTHER probability!
    for dt_lp, sh_lp in ((torch.float32, 0.0), (torch.float32, 1.0e4), (torch.float16, 0.0)):
        raw_lp = torch.tensor([[sh_lp, sh_lp, sh_lp - 40.0]], dtype=dt_lp)
        assert coarsened_topk_kl_tv_f64_v80(
            torch.log(t64([[0.4, 0.4]])), t64([0.2]), raw_lp[:, :2], torch.logsumexp(raw_lp, dim=-1)
        )["valid"].tolist() == [False]

    # 6. R10-P1-05: Exact subnormal teacher tail_t=2^-1074 reverse KL (371.526889, no 1e-320 floor distortion)!
    kl_subt = coarsened_topk_kl_tv_f64_v80(
        t64([[0.0]]), t64([2.0**-1074]), t64([[0.0]]), t64([math.log(2.0)]), student_tail_logp=t64([-math.log(2.0)])
    )
    assert (
        kl_subt["valid"].tolist() == [True]
        and abs(float(kl_subt["kl_reverse"][0].item()) - 371.52688924989964) < 1.0e-4
    )

    # 7. R10-P1-06: Exact rational tie-breaking on near-tied multi-record fact memory & subnormal-norm parallel keys!
    mem_tie = ChordDyadicFactMemoryV80(
        t64([[4.000000000000001, 3.0000000000000004], [4.0, 3.0]]), ti([0, 1]), block_size=1
    )
    q_tie_50 = mem_tie.query(t64([[4.0, 3.0]]), min_cosine=0.5)
    assert q_tie_50["best_indices"].tolist() == [1] and q_tie_50["exact_certified"] is True
    q_tie_100 = mem_tie.query(t64([[4.0, 3.0]]), min_cosine=1.0)
    assert (
        q_tie_100["best_indices"].tolist() == [1]
        and q_tie_100["hit_rate"] == 1.0
        and q_tie_100["exact_certified"] is True
    )
    mem_sub = ChordDyadicFactMemoryV80(t64([[1.0e-200, 1.0]]), ti([5]), block_size=1)
    q_sub = mem_sub.query(t64([[2.0e-200, 2.0]]), min_cosine=1.0)
    assert q_sub["hit_rate"] == 1.0 and q_sub["exact_certified"] is True and q_sub["threshold_uncertain"] is False

    # 8. R10-P1-07: Subnormal eigh fails closed on rescaled residual; subnormal ridge recovers exact 0.1683315652!
    _, _, eigh_sub_ok = symmetric_eigh_f64_v80((2.0**-1074) * t64([[1.0, 1.0], [1.0, 0.0]]))
    assert bool(eigh_sub_ok.item()) is False
    rd_sub = fit_protected_blackbox_ridge_v80(t64([[1.0e-162]]), t64([[1.0e-162]]), lambda_ridge=2.0**-1074)
    assert rd_sub["ok"] is True and abs(float(rd_sub["delta_w"][0, 0].item()) - 0.1683315652) < 1.0e-6

    # 9. R10-P2-01: Empty train split still validates eval answer range!
    fc_empty = build_independent_fact_corpus_v80(num_train=4, num_eval=4, alphabet_size=16, key_dim=8, seed=9)
    fc_empty_oob = type(fc_empty)(
        **{
            **fc_empty.__dict__,
            "train_keys": fc_empty.train_keys[:0],
            "train_answers": fc_empty.train_answers[:0],
            "eval_answers": torch.full_like(fc_empty.eval_answers, 16),
        }
    )
    assert verify_fact_corpus_integrity_v80(fc_empty_oob)["answers_range_ok"] is False

    # 10. R10-P2-02: Oracle rejects wrong sequence length [2, 1, 2] and [2, 3, 2] on [2, 2] inputs!
    vm2 = CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1)
    for bad_seq in (1, 3):
        orc_bad = SealedTeacherOracleV80(
            lambda _x, s=bad_seq: torch.zeros((2, s, 2), dtype=torch.float64), vm2, channel="O1", top_k=2
        )
        with pytest.raises(ValueError, match="Teacher logits"):
            orc_bad.query(ti([[0, 1], [1, 0]]), max_new_tokens=1, greedy=True)

    # 11. R10-P2-03: FCD holds atomic multi-call reservation & attributes charged_calls strictly to itself!
    vm4, fcd_started, fcd_release = (
        CommonVocabMappingV80(4, 4, 4, eos_token_id=0, pad_token_id=1),
        threading.Event(),
        threading.Event(),
    )

    def _fcd_teacher(x: Tensor) -> Tensor:
        fcd_started.set()
        fcd_release.wait(timeout=2.0)
        return torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float32)

    orc_f3 = SealedTeacherOracleV80(_fcd_teacher, vm4, channel="O3", top_k=2, budget=OracleBudgetV80(max_calls=3))
    bg_err: list[str] = []

    def _bg_q() -> None:
        fcd_started.wait(timeout=2.0)
        try:
            orc_f3.query(torch.tensor([[2, 3]], dtype=torch.int64), max_new_tokens=1, greedy=True)
            bg_err.append("OK")
        except BudgetExceededError:
            bg_err.append("BUDGET")
        finally:
            fcd_release.set()

    tf = threading.Thread(target=_bg_q)
    tf.start()
    fcd_r3 = locate_blackbox_fcd_v80(
        orc_f3,
        torch.tensor([[2, 3]], dtype=torch.int64),
        torch.tensor([[2, 2]], dtype=torch.int64),
        counterfactual_window=1,
    )
    tf.join()
    assert bg_err == ["BUDGET"] and fcd_r3["charged_calls"] == 3 and orc_f3.meter._reserved_calls == 0

    # Concurrent caller with 1 spare call (max_calls=4): FCD still reports charged_calls == 3 (NOT 4)!
    fcd_s4, fcd_r4 = threading.Event(), threading.Event()

    def _fcd_t4(x: Tensor) -> Tensor:
        if x.shape[0] == 1 and int(x[0, 0].item()) == 2:
            fcd_s4.set()
            fcd_r4.wait(timeout=2.0)
        return torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float32)

    orc_f4 = SealedTeacherOracleV80(_fcd_t4, vm4, channel="O3", top_k=2, budget=OracleBudgetV80(max_calls=4))
    bg4: list[str] = []

    def _bg_q4() -> None:
        fcd_s4.wait(timeout=2.0)
        orc_f4.query(torch.tensor([[3, 3]], dtype=torch.int64), max_new_tokens=1, greedy=True)
        bg4.append("OK")
        fcd_r4.set()

    tf4 = threading.Thread(target=_bg_q4)
    tf4.start()
    fcd_res4 = locate_blackbox_fcd_v80(
        orc_f4,
        torch.tensor([[2, 3]], dtype=torch.int64),
        torch.tensor([[2, 2]], dtype=torch.int64),
        counterfactual_window=1,
    )
    tf4.join()
    assert bg4 == ["OK"] and fcd_res4["charged_calls"] == 3 and orc_f4.meter.calls == 4

    # 12. R10-P2-04: Sequence-weighted cluster ratio estimator prevents unequal-cluster bias!
    vals_uw = torch.cat([torch.full((1000,), 0.1, dtype=torch.float64), torch.zeros((99,), dtype=torch.float64)])
    cids_uw = torch.cat([torch.zeros((1000,), dtype=torch.int64), torch.arange(1, 100, dtype=torch.int64)])
    ci_uw = cluster_bootstrap_ci_v80(vals_uw, cids_uw, n_resamples=512, seed=42)
    assert ci_uw["estimand"] == "sequence_weighted_cluster_ratio"
    assert abs(ci_uw["mean"] - (100.0 / 1099.0)) < 1.0e-6 and ci_uw["ucb"] > 0.05

    # 13. R10-P2-05(b,c): Reservation rollback on teacher exception + forced-interleaving concurrency killer!
    fail_once = [True]

    def _flaky_t(x: Tensor) -> Tensor:
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("injected teacher failure")
        return torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float32)

    orc_rb = SealedTeacherOracleV80(_flaky_t, vm4, channel="O1", top_k=2, budget=OracleBudgetV80(max_calls=1))
    with pytest.raises(RuntimeError, match="injected teacher failure"):
        orc_rb.query(torch.tensor([[2, 3]], dtype=torch.int64), max_new_tokens=1, greedy=True)
    assert (
        orc_rb.meter._reserved_calls == 0
        and orc_rb.meter._reserved_output_tokens == 0
        and orc_rb.meter._reserved_wire_bits == 0
    )
    orc_rb.query(torch.tensor([[2, 3]], dtype=torch.int64), max_new_tokens=1, greedy=True)
    assert orc_rb.meter.calls == 1

    # Forced interleaving inside teacher: if pre-reservation were removed, BOTH threads enter and pass the barrier!
    in_bar = threading.Barrier(2)
    in_cnt = [0]
    in_lock = threading.Lock()

    def _barrier_t(x: Tensor) -> Tensor:
        with in_lock:
            in_cnt[0] += 1
        try:
            in_bar.wait(timeout=0.05)
        except threading.BrokenBarrierError:
            pass
        return torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float32)

    orc_b2 = SealedTeacherOracleV80(_barrier_t, vm4, channel="O1", top_k=2, budget=OracleBudgetV80(max_calls=1))
    b2_start = threading.Barrier(2)
    b2_res: list[str] = []

    def _run_b2(tok: int) -> None:
        b2_start.wait()
        try:
            orc_b2.query(torch.full((1, 2), tok, dtype=torch.int64), max_new_tokens=1, greedy=True)
            tag = "OK"
        except BudgetExceededError:
            tag = "BUDGET"
        with in_lock:
            b2_res.append(tag)

    tb1, tb2 = threading.Thread(target=_run_b2, args=(2,)), threading.Thread(target=_run_b2, args=(3,))
    tb1.start()
    tb2.start()
    tb1.join()
    tb2.join()
    assert in_cnt[0] == 1 and orc_b2.meter.calls == 1 and sorted(b2_res) == ["BUDGET", "OK"]


def test_r12_close_all_11_astra_r11_findings_and_mutation_v80() -> None:
    """Close ALL 11 Astra R11 findings (6 P1, 5 P2) and kill the final surviving mutation."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    z11 = torch.zeros((1, 1), dtype=torch.float64)

    # 1. R11-P1-01(a,b): Scale-free Fisher cancellation rejection & accumulated subnormal log-sum-exp rejection!
    assert (
        compute_behavioral_fisher_pullback_v80(z11, t64([[0.0], [1.0e6], [1.0e-11], [-1.0e6]]), ti([[0]]), tile_v=2)[
            "psd_valid"
        ]
        is False
    )
    w_1k = torch.cat([t64([[0.0], [1.0]]), torch.full((1000, 1), 1.0e158, dtype=torch.float64)])
    b_1k = torch.cat([torch.zeros((2,), dtype=torch.float64), torch.full((1000,), -746.0, dtype=torch.float64)])
    assert (
        compute_behavioral_fisher_pullback_v80(z11, w_1k, ti([[0]]), student_lm_bias=b_1k, tile_v=64)["psd_valid"]
        is False
    )
    f_zero = compute_behavioral_fisher_pullback_v80(
        z11, torch.full((4, 1), 5.0, dtype=torch.float64), ti([[0]]), tile_v=2
    )
    assert f_zero["psd_valid"] is True and f_zero["trace"] == 0.0

    # 2. R11-P1-02: Greedy rollout rejects unresolved winning margin when contraction error hides +1e-6 logit!
    hd_gm = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_gm.weight[0].zero_()
        hd_gm.weight[1].copy_(t64([1.0e11, 1.0e-6, -1.0e11]))
    m_gm: Any = types.SimpleNamespace(
        d_model=3,
        lm_head=hd_gm,
        forward_hidden=lambda ids: torch.ones((ids.shape[0], ids.shape[1], 3), dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="unresolved greedy argmax margin"):
        student_tiled_rollout_v80(m_gm, torch.zeros((1, 1), dtype=torch.int64), max_new_tokens=1, greedy=True, tile_v=1)

    # 3. R11-P1-03: Representable SFT/forward-KL updates at h=1e80 & teacher-underflow forward-KL fail closed!
    for m_u, kw_u in (
        ("sft", {"target_ids": ti([0])}),
        ("forward_kl", {"topk_common_ids": ti([[0]]), "topk_logp_q": t64([[0.0]]), "tail_mass": t64([0.0])}),
    ):
        hd_80 = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_80.weight.zero_()
            hd_80.bias.copy_(t64([0.0, -800.0]))
        st_80 = apply_on_policy_gkd_step_v80(t64([[1.0e80]]), hd_80, lr=1.0, mode=m_u, tile_v=1, **kw_u)
        assert st_80["ok"] is False and bool((hd_80.weight == 0.0).all().item())
    hd_tu = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_tu.weight.zero_()
        hd_tu.bias.copy_(t64([0.0, -1600.0]))
    for tk_t, lp_t, tm_t in (([[0, 1]], [[0.0, -800.0]], [0.0]), ([[0]], [[0.0]], [2.0**-1074])):
        st_t = apply_on_policy_gkd_step_v80(
            t64([[1.0e300]]),
            hd_tu,
            topk_common_ids=ti(tk_t),
            topk_logp_q=t64(lp_t),
            tail_mass=t64(tm_t),
            lr=1.0e47,
            mode="forward_kl",
            tile_v=1,
        )
        assert st_t["ok"] is False and bool((hd_tu.weight == 0.0).all().item())

    # 4. R11-P1-04: Explicit low-precision FP32/FP16 student_topk_logp cannot bypass KL uncertainty guard!
    for dt_lp in (torch.float32, torch.float16):
        z_lp = torch.tensor([[0.0, 0.0, -40.0]], dtype=dt_lp)
        kl_ex = coarsened_topk_kl_tv_f64_v80(
            torch.log(t64([[0.4, 0.4]])),
            t64([0.2]),
            z_lp[:, :2].to(torch.float64),
            torch.logsumexp(z_lp.to(torch.float64), dim=-1),
            student_topk_logp=torch.log_softmax(z_lp, dim=-1)[:, :2],
        )
        assert kl_ex["valid"].tolist() == [False]

    # 5. R11-P1-05: Power-of-2 normal-coordinate residual rejects subnormal eigensolver 2^-1074 * [[2,1],[1,0]]!
    assert bool(symmetric_eigh_f64_v80((2.0**-1074) * t64([[2.0, 1.0], [1.0, 0.0]]))[2].item()) is False

    # 6. R11-P1-06(a,b): Final rescaled ridge backward residual & H^T Y cancellation fail closed!
    rd_b = fit_protected_blackbox_ridge_v80(t64([[1.0]]), t64([[2.0**-1074]]), lambda_ridge=0.25)
    assert rd_b["ok"] is False and rd_b["solver_rel_residual"] > 0.1
    assert (
        fit_protected_blackbox_ridge_v80(
            t64([[1.0], [1.0], [1.0]]),
            t64([[1.0e16], [1.0e-4], [-1.0e16]]),
            lambda_ridge=1.0,
            normalize_by_samples=False,
        )["ok"]
        is False
    )

    # 7. R11-P2-01: Invalid student_id=4 on V=4 does NOT leak FCD reservation; subsequent valid FCD succeeds!
    vm4 = CommonVocabMappingV80(4, 4, 4, eos_token_id=0, pad_token_id=1)
    orc_cln = SealedTeacherOracleV80(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float32),
        vm4,
        channel="O3",
        top_k=2,
        budget=OracleBudgetV80(max_calls=3),
    )
    with pytest.raises(ValueError, match="out of"):
        locate_blackbox_fcd_v80(orc_cln, ti([[2, 3]]), ti([[4, 2]]), counterfactual_window=1)
    assert (
        orc_cln.meter._reserved_calls == 0
        and orc_cln.meter._reserved_output_tokens == 0
        and orc_cln.meter._reserved_wire_bits == 0
    )
    fcd_ok = locate_blackbox_fcd_v80(orc_cln, ti([[2, 3]]), ti([[2, 2]]), counterfactual_window=1)
    assert fcd_ok["charged_calls"] == 3 and orc_cln.meter.calls == 3

    # 8. R11-P2-02: Exact int64 keys [2^53+1, 1] vs [2^53, 1] never collapse during Fraction tie-breaking!
    big = 1 << 53
    mem_i64 = ChordDyadicFactMemoryV80(ti([[big + 1, 1], [big, 1]]), ti([10, 20]), block_size=1)
    for mc in (0.5, 1.0):
        qi = mem_i64.query(ti([[big, 1]]), min_cosine=mc)
        assert qi["best_indices"].tolist() == [1] and qi["hit_rate"] == 1.0 and qi["exact_certified"] is True

    # 9. R11-P2-03: evaluate_fact_retention rejects 2D (N, 1) gold_answers (no silent broadcasting)!
    with pytest.raises(ValueError, match="1D"):
        mem_i64.evaluate_fact_retention(
            ti([[big + 1, 1], [big, 1]]),
            ti([[10], [20]]),
            alphabet_size=32,
            parametric_accuracy=0.5,
            parametric_bits_received=100.0,
        )

    # 10. R11-P2-04: Pruning-pure tie detection NEVER scores pruned keys (0 contractions of full width 16)!
    k16, scored_widths = torch.eye(16, dtype=torch.float64), []
    mem_p16 = ChordDyadicFactMemoryV80(k16, torch.arange(16, dtype=torch.int64), block_size=2)

    class _PruneSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            if "mm" in str(func) or "bmm" in str(func):
                for a in args:
                    if isinstance(a, Tensor) and 16 in tuple(a.shape) and a.shape == (16, 16):
                        scored_widths.append(16)
                if isinstance(out, Tensor) and out.shape == (1, 16):
                    scored_widths.append(16)
            return out

    with _PruneSpy():
        q_pr = mem_p16.query(k16[0:1], initial_blocks=1, exact_branch_and_bound=True)
    assert q_pr["blocks_visited"] == 1 and q_pr["total_blocks"] == 8 and scored_widths == []

    # 11. R11-P2-05: Reverse-KL mutation killer (bias=[0,-745], h=1e60, lp_t=[0,-1e300] kills -668 -> -750)!
    hd_mk = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_mk.weight.zero_()
        hd_mk.bias.copy_(t64([0.0, -745.0]))
    st_mk = apply_on_policy_gkd_step_v80(
        t64([[1.0e60]]),
        hd_mk,
        topk_common_ids=ti([[0, 1]]),
        topk_logp_q=t64([[0.0, -1.0e300]]),
        tail_mass=t64([0.0]),
        lr=1.0,
        mode="reverse_kl",
        tile_v=1,
    )
    assert st_mk["ok"] is False and bool((hd_mk.weight == 0.0).all().item())


def test_r13_close_all_10_astra_r12_findings_and_5_mutations_v80() -> None:
    """Close ALL 10 Astra R12 findings (5 P1, 5 P2) and kill ALL 5 surviving R12 mutations."""
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731

    # 1. R12-P1-01(a,b): Fisher logit-contraction uncertainty & subnormal dw^2 underflow fail closed!
    w_lc = t64([[0.0, 0.0, 0.0], [1.0e11, 1.0e-6, -1.0e11], [-1.0e11, 0.0, 1.0e11], [1000.0, 0.0, 0.0]])
    assert (
        compute_behavioral_fisher_pullback_v80(
            torch.ones((1, 3), dtype=torch.float64),
            w_lc,
            ti([[0]]),
            student_lm_bias=t64([0.0, 0.0, 0.0, -1000.0]),
            tile_v=2,
        )["psd_valid"]
        is False
    )
    assert (
        compute_behavioral_fisher_pullback_v80(
            torch.zeros((1, 1), dtype=torch.float64), t64([[0.0], [2.0**-536]]), ti([[0]]), tile_v=1
        )["psd_valid"]
        is False
    )

    # 2. R12-P1-02: Ridge overlapping H_i * Y_i product underflow under separate normalization fails closed!
    assert (
        fit_protected_blackbox_ridge_v80(
            t64([[2.0**-400], [0.0], [2.0**-900]]),
            t64([[0.0], [2.0**1000], [2.0**100]]),
            lambda_ridge=2.0**-800,
            normalize_by_samples=False,
        )["ok"]
        is False
    )

    # 3. R12-P1-03(a,b): Batch-contraction cancellation across ALL 3 GKD modes & intermediate g*h underflow!
    h_bc = t64([[float(1 << 70)], [1.0], [-float(1 << 70)]])
    for m_bc, kw_bc in (
        ("sft", {"target_ids": torch.zeros((3,), dtype=torch.int64)}),
        (
            "forward_kl",
            {
                "topk_common_ids": ti([[0, 1]] * 3),
                "topk_logp_q": t64([[0.0, -float("inf")]] * 3),
                "tail_mass": torch.zeros((3,), dtype=torch.float64),
            },
        ),
        (
            "reverse_kl",
            {
                "topk_common_ids": ti([[0, 1]] * 3),
                "topk_logp_q": torch.log(t64([[0.8, 0.2]] * 3)),
                "tail_mass": torch.zeros((3,), dtype=torch.float64),
            },
        ),
    ):
        hd_bc = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_bc.weight.zero_()
            hd_bc.bias.zero_()
        st_bc = apply_on_policy_gkd_step_v80(h_bc, hd_bc, lr=1.0, mode=m_bc, tile_v=1, **kw_bc)
        assert st_bc["ok"] is False and bool((hd_bc.weight == 0.0).all().item())
    hd_iu = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_iu.weight.zero_()
        hd_iu.bias.copy_(t64([0.0, -60.0]))
    st_iu = apply_on_policy_gkd_step_v80(t64([[1.0e-300]]), hd_iu, target_ids=ti([0]), lr=1.0e308, mode="sft", tile_v=1)
    assert st_iu["ok"] is False and bool((hd_iu.weight == 0.0).all().item())

    # 4. R12-P1-04: Greedy margin guard rejects underflowed winner (h=[2^-538]*4, W1=[2^-538]*4)!
    hd_ufg = torch.nn.Linear(4, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_ufg.weight[0].zero_()
        hd_ufg.weight[1].fill_(2.0**-538)
    m_ufg: Any = types.SimpleNamespace(
        d_model=4,
        lm_head=hd_ufg,
        forward_hidden=lambda ids: torch.full((ids.shape[0], ids.shape[1], 4), 2.0**-538, dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="unresolved greedy argmax margin"):
        student_tiled_rollout_v80(
            m_ufg, torch.zeros((1, 1), dtype=torch.int64), max_new_tokens=1, greedy=True, tile_v=1
        )

    # 5. R12-P1-05: Centered OTHER-prefix posterior normalization preserves exact sum=1 (TV=0, KL=0) at -1e16!
    vm_p = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1)

    def _huge_neg_logits(ids: Tensor) -> Tensor:
        bsz_l, t_l = int(ids.shape[0]), int(ids.shape[1])
        out = torch.zeros((bsz_l, t_l, 4), dtype=torch.float64)
        out[:, :, 2] = -1.0e16
        out[:, :, 3] = -1.0e16
        return out

    ev_p = HeldOutEvaluatorV80(_huge_neg_logits, vm_p)
    seq_p = torch.tensor([[0, 2, 0]], dtype=torch.int64)
    res_dense = ev_p.evaluate_sequence_divergence(_huge_neg_logits, seq_p, prompt_len=1)
    assert res_dense["distribution_valid"] is True and res_dense["exact_marginalized"] is True
    assert abs(res_dense["mean_step_tv"]) < 1.0e-12 and abs(res_dense["mean_seq_kl_forward"]) < 1.0e-12

    # Also verify tiled student path preserves exact centered posterior normalization (0 TV / 0 KL at -2e12)!
    def _neg_2e12_logits(ids: Tensor) -> Tensor:
        out = torch.zeros((int(ids.shape[0]), int(ids.shape[1]), 4), dtype=torch.float64)
        out[:, :, 2] = -2.0e12
        out[:, :, 3] = -2.0e12
        return out

    ev_pt = HeldOutEvaluatorV80(_neg_2e12_logits, vm_p)
    res_tiled = ev_pt.evaluate_sequence_divergence(
        None,
        seq_p,
        prompt_len=1,
        student_tiled_head={
            "forward_hidden": lambda ids: torch.zeros((ids.shape[0], ids.shape[1], 1), dtype=torch.float64),
            "lm_weight": torch.zeros((4, 1), dtype=torch.float64),
            "lm_bias": torch.tensor([0.0, 0.0, -2.0e12, -2.0e12], dtype=torch.float64),
            "tile_v": 2,
        },
    )
    assert res_tiled["distribution_valid"] is True and res_tiled["exact_marginalized"] is True
    assert abs(res_tiled["mean_step_tv"]) < 1.0e-12 and abs(res_tiled["mean_seq_kl_forward"]) < 1.0e-12

    # 6. R12-P2-01(a,b): Representable underflowed KL term fails closed; exact log-domain TV for exp(-40) vs exp(-41)!
    kl_uf_t = coarsened_topk_kl_tv_f64_v80(
        torch.tensor([[0.0, -746.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([[0.0, -1.0e308]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        student_topk_logp=torch.tensor([[0.0, -1.0e308]], dtype=torch.float64),
        student_tail_logp=torch.tensor([-float("inf")], dtype=torch.float64),
    )
    assert kl_uf_t["valid"].tolist() == [False]
    lp40 = math.log1p(-math.exp(-40.0))
    lp41 = math.log1p(-math.exp(-41.0))
    kl_tv = coarsened_topk_kl_tv_f64_v80(
        torch.tensor([[lp40]], dtype=torch.float64),
        torch.tensor([math.exp(-40.0)], dtype=torch.float64),
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([-lp41], dtype=torch.float64),
        student_topk_logp=torch.tensor([[lp41]], dtype=torch.float64),
        student_tail_logp=torch.tensor([-41.0], dtype=torch.float64),
    )
    exp_tv = math.exp(-40.0) - math.exp(-41.0)
    assert kl_tv["valid"].tolist() == [True] and abs(float(kl_tv["tv"][0].item()) - exp_tv) / exp_tv < 1.0e-12

    # 7. R12-P2-02 & R12-P2-03: Exact rational retention threshold + propagated uncertainty + strict input validation!
    n_big = 1 << 53
    mem_r = ChordDyadicFactMemoryV80(
        torch.tensor([[n_big, n_big, n_big, n_big + 1]], dtype=torch.int64),
        torch.tensor([3], dtype=torch.int64),
        block_size=1,
    )
    ret_r = mem_r.evaluate_fact_retention(
        torch.tensor([[1, 0, 0, 0]], dtype=torch.int64),
        torch.tensor([3], dtype=torch.int64),
        alphabet_size=16,
        parametric_accuracy=0.5,
        parametric_bits_received=10.0,
    )
    assert ret_r["retrieval_accuracy"] == 0.0 and ret_r["threshold_uncertain"] is True
    assert ret_r["exact_certified"] is False
    # Exact > 0.5 boundary still hits cleanly!
    mem_r_hi = ChordDyadicFactMemoryV80(
        torch.tensor([[n_big, n_big, n_big, n_big - 1]], dtype=torch.int64),
        torch.tensor([3], dtype=torch.int64),
        block_size=1,
    )
    assert mem_r_hi.query(torch.tensor([[1, 0, 0, 0]], dtype=torch.int64), min_cosine=0.5)["hit_rate"] == 1.0
    with pytest.raises(ValueError, match="integer dtype"):
        mem_r.evaluate_fact_retention(
            torch.tensor([[1, 0, 0, 0]], dtype=torch.int64),
            torch.tensor([0.5], dtype=torch.float64),
            alphabet_size=16,
            parametric_accuracy=0.5,
            parametric_bits_received=10.0,
        )
    with pytest.raises(ValueError, match="parametric_accuracy"):
        mem_r.evaluate_fact_retention(
            torch.tensor([[1, 0, 0, 0]], dtype=torch.int64),
            torch.tensor([3], dtype=torch.int64),
            alphabet_size=16,
            parametric_accuracy=float("nan"),
            parametric_bits_received=10.0,
        )
    with pytest.raises(ValueError, match="parametric_bits_received"):
        mem_r.evaluate_fact_retention(
            torch.tensor([[1, 0, 0, 0]], dtype=torch.int64),
            torch.tensor([3], dtype=torch.int64),
            alphabet_size=16,
            parametric_accuracy=0.5,
            parametric_bits_received=-1.0,
        )

    # 8. R12-P2-04: FCD explicitly discloses canonical_private_prefix_substitution semantics!
    vm4 = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1)
    orc_pol = SealedTeacherOracleV80(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float32), vm4, channel="O3", top_k=2
    )
    fcd_pol = locate_blackbox_fcd_v80(
        orc_pol,
        torch.tensor([[0, 1]], dtype=torch.int64),
        torch.tensor([[2, 0]], dtype=torch.int64),
        counterfactual_window=1,
    )
    assert fcd_pol["common_event_fcd_policy"] == "canonical_private_prefix_substitution"

    # 9. R12-P2-05: Kill ALL 5 surviving R12 guard mutations!
    # (a) Cross-tile Fisher logaddexp -> max (tile_v=4: per-tile max < thresh, 1k-event sum > thresh)!
    w_1k = torch.cat(
        [torch.tensor([[0.0], [1.0]], dtype=torch.float64), torch.full((1000, 1), 1.0e158, dtype=torch.float64)]
    )
    b_1k = torch.cat([torch.zeros((2,), dtype=torch.float64), torch.full((1000,), -746.0, dtype=torch.float64)])
    f_xtile = compute_behavioral_fisher_pullback_v80(
        torch.zeros((1, 1), dtype=torch.float64),
        w_1k,
        torch.tensor([[0]], dtype=torch.int64),
        student_lm_bias=b_1k,
        tile_v=4,
    )
    assert f_xtile["psd_valid"] is False
    # (b) Cross-row Fisher subnormal accumulation: 10 rows each with 1e-6 energy (single-row/10 < thresh, 10-row avg >)!
    f_xrow = compute_behavioral_fisher_pullback_v80(
        torch.zeros((10, 1), dtype=torch.float64),
        torch.tensor([[0.0], [1.0], [1.0e159]], dtype=torch.float64),
        torch.zeros((10, 1), dtype=torch.int64),
        student_lm_bias=torch.tensor([0.0, 0.0, -746.0], dtype=torch.float64),
        tile_v=1,
    )
    assert f_xrow["psd_valid"] is False
    # Also 100 rows where only row 0 has sub_e=-15.16 (> -15.39) while 100-row avg=-19.77 (< -15.39 -> MUST pass)!
    h_100 = torch.zeros((100, 2), dtype=torch.float64)
    h_100[1:, 1] = -200.0
    f_100 = compute_behavioral_fisher_pullback_v80(
        h_100,
        torch.tensor([[0.0, 0.0], [1.0, 0.0], [5.0e158, 1.0]], dtype=torch.float64),
        torch.zeros((100, 1), dtype=torch.int64),
        student_lm_bias=torch.tensor([0.0, 0.0, -746.0], dtype=torch.float64),
        tile_v=1,
    )
    assert f_100["psd_valid"] is True
    # (c) Winning-row contraction uncertainty in greedy margin (row 1 err=1.78e-4 > margin=1e-4, row 0 err=0)!
    hd_wr = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_wr.weight[0].zero_()
        hd_wr.weight[1].copy_(torch.tensor([1.0e11, 1.0e-4, -1.0e11], dtype=torch.float64))
    m_wr: Any = types.SimpleNamespace(
        d_model=3,
        lm_head=hd_wr,
        forward_hidden=lambda ids: torch.ones((ids.shape[0], ids.shape[1], 3), dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="unresolved greedy argmax margin"):
        student_tiled_rollout_v80(m_wr, torch.zeros((1, 1), dtype=torch.int64), max_new_tokens=1, greedy=True, tile_v=1)
    # (d) Restore 1e-320 student-tail log floor killer (k_top=1 complement rem=2^-1074 -> exact 371.526889, NOT 367.72)!
    kl_stf = coarsened_topk_kl_tv_f64_v80(
        torch.tensor([[math.log(0.5)]], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        student_topk_logp=torch.tensor([[-(2.0**-1074)]], dtype=torch.float64),
    )
    assert kl_stf["valid"].tolist() == [True]
    assert abs(float(kl_stf["kl_forward"][0].item()) - 371.5268887801307) < 1.0e-4
    # (e) Exact int64 QUERY key preservation killer (query [2^53+1, 1] vs stored [[2^53, 1], [2^53+1, 1]] -> record 1)!
    mem_iq = ChordDyadicFactMemoryV80(
        torch.tensor([[n_big, 1], [n_big + 1, 1]], dtype=torch.int64),
        torch.tensor([10, 20], dtype=torch.int64),
        block_size=1,
    )
    q_iq = mem_iq.query(torch.tensor([[n_big + 1, 1]], dtype=torch.int64), min_cosine=1.0)
    assert q_iq["best_indices"].tolist() == [1] and q_iq["hit_rate"] == 1.0 and q_iq["exact_certified"] is True


def test_r14_close_all_10_astra_r13_findings_and_7_mutations_v80() -> None:
    """Close ALL 10 Astra R13 findings (5 P1, 5 P2), 4 boundary tightenings & kill ALL 7 surviving mutations."""
    t64 = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    s537 = 2.0**-537
    w_sub4 = t64(
        [
            [1.75 * s537, 2.25 * s537],
            [1.75 * s537, -2.25 * s537],
            [-1.75 * s537, 2.25 * s537],
            [-1.75 * s537, -2.25 * s537],
        ]
    )
    for tv in (1, 2, 3):
        for sel in (torch.tensor([[0, 1, 2]], dtype=torch.int64), torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)):
            assert (
                compute_behavioral_fisher_pullback_v80(
                    torch.zeros((1, 2), dtype=torch.float64), w_sub4, sel, tile_v=tv
                )["psd_valid"]
                is False
            )

    # 2. R13-P1-02: Coordinate-level RHS cancellation amplified by G^-1 fails closed!
    x20 = 2.0**-20
    assert (
        fit_protected_blackbox_ridge_v80(
            t64([[1.0, 0.0], [0.0, x20], [0.0, x20], [0.0, x20]]),
            t64([[1.0], [2.0**47], [2.0**-7], [-(2.0**47)]]),
            lambda_ridge=2.0**-40,
            normalize_by_samples=False,
        )["ok"]
        is False
    )

    # 3. R13-P1-03(a,b) & lr/M underflow boundary: projector underflow & logit cancellation in GKD fail closed!
    i01, z1 = torch.tensor([[0, 1]], dtype=torch.int64), t64([0.0])
    for m_p, kw_p in (
        ("sft", {"target_ids": torch.tensor([0], dtype=torch.int64)}),
        ("forward_kl", {"topk_common_ids": i01, "topk_logp_q": t64([[0.0, -float("inf")]]), "tail_mass": z1}),
        ("reverse_kl", {"topk_common_ids": i01, "topk_logp_q": torch.log(t64([[0.8, 0.2]])), "tail_mass": z1}),
    ):
        hd_pu = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
        with torch.no_grad():
            hd_pu.weight.zero_()
        st_pu = apply_on_policy_gkd_step_v80(
            t64([[2.0**-990]]), hd_pu, lr=2.0**1023, mode=m_p, tile_v=1, grad_projector=t64([[2.0**-100]]), **kw_p
        )
        assert st_pu["ok"] is False and bool((hd_pu.weight == 0.0).all().item())
    for m_lc in ("forward_kl", "reverse_kl"):
        hd_lc = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
        with torch.no_grad():
            hd_lc.weight[0].zero_()
            hd_lc.weight[1].copy_(t64([1.0e11, 1.0e-18, -1.0e11]))
        assert (
            apply_on_policy_gkd_step_v80(
                torch.ones((1, 3), dtype=torch.float64),
                hd_lc,
                topk_common_ids=i01,
                topk_logp_q=torch.log(t64([[0.5, 0.5]])),
                tail_mass=z1,
                lr=1.0e10,
                mode=m_lc,
                tile_v=1,
            )["ok"]
            is False
        )
    hd_tiny_lr = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_tiny_lr.weight.zero_()
    assert (
        apply_on_policy_gkd_step_v80(
            torch.ones((2, 1), dtype=torch.float64),
            hd_tiny_lr,
            target_ids=torch.zeros((2,), dtype=torch.int64),
            lr=2.0**-1074,
            mode="sft",
            tile_v=1,
        )["ok"]
        is True
    )

    # 4. R13-P1-04(a,b): Pre-centered obs likelihood preserves 0.5 prior gap & identical -1e308 gives mc_seq_tv=0!
    vm4 = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1)

    def _prior_gap_teacher(ids: Tensor, obs_neg: float = -1.0e16) -> Tensor:
        bsz_l, t_l = int(ids.shape[0]), int(ids.shape[1])
        out = torch.zeros((bsz_l, t_l, 4), dtype=torch.float64)
        # Step 0: private token 2 has 0.5 logit lead over private token 3!
        out[:, 0, 2] = 0.0
        out[:, 0, 3] = -0.5
        if t_l >= 2:
            # Step 1: common observation token 0 has huge negative logit obs_neg on BOTH histories!
            out[:, 1, 0] = obs_neg
            out[:, 1, 1] = 0.0
        if t_l >= 3:
            # Step 2: opposing predictions for the two private histories (token 2 -> 0, token 3 -> 1)!
            is_h2 = ids[:, 1] == 2
            out[is_h2, 2, 0] = 2.0
            out[is_h2, 2, 1] = 0.0
            out[~is_h2, 2, 0] = 0.0
            out[~is_h2, 2, 1] = 2.0
        return out

    ev_pg = HeldOutEvaluatorV80(_prior_gap_teacher, vm4)
    res_pg = ev_pg.evaluate_sequence_divergence(
        lambda x: torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float64),
        torch.tensor([[0, 2, 0, 0]]),
        prompt_len=1,
    )
    assert (
        res_pg["exact_marginalized"] is True and res_pg["mean_step_tv"] > 0.02 and res_pg["mean_seq_kl_forward"] > 0.01
    )

    def _neg308(ids: Tensor) -> Tensor:
        out = torch.zeros((int(ids.shape[0]), int(ids.shape[1]), 4), dtype=torch.float64)
        out[:, :, 2:] = -1.0e308
        return out

    ev_308 = HeldOutEvaluatorV80(_neg308, vm4)
    res_308 = ev_308.evaluate_sequence_divergence(_neg308, torch.tensor([[0, 2, 2]]), prompt_len=1)
    assert res_308["distribution_valid"] is True and abs(res_308["mc_seq_tv"]) < 1.0e-12

    # 5. R13-P1-05 & boundaries: Exact uint64 keys never flip sign; Fraction threshold, fractional answers & OOB gold!
    u63 = 1 << 63
    mem_u64 = ChordDyadicFactMemoryV80(
        torch.tensor([[u63, 1], [u63 - 1, 1]], dtype=torch.uint64), torch.tensor([0, 1]), block_size=1
    )
    q_u64 = mem_u64.query(torch.tensor([[1, 0]]), min_cosine=0.5)
    assert q_u64["best_indices"].tolist() == [0] and q_u64["exact_certified"] is True
    with pytest.raises(ValueError, match="integer dtype"):
        ChordDyadicFactMemoryV80(t64([[1.0, 0.0]]), torch.tensor([0.5]))
    with pytest.raises(ValueError, match="out of"):
        mem_u64.evaluate_fact_retention(
            torch.tensor([[1, 0]]),
            torch.tensor([16]),
            alphabet_size=16,
            parametric_accuracy=0.5,
            parametric_bits_received=10.0,
        )
    mem_fr = ChordDyadicFactMemoryV80(torch.tensor([[1, 2, 2]]), torch.tensor([1]), block_size=1)
    assert mem_fr.query(torch.tensor([[1, 0, 0]]), min_cosine=Fraction(1, 3))["hit_rate"] == 1.0

    # 6. R13-P2-01: Subnormal logp=-745 vs -1e308 KL fails closed!
    kl_745 = coarsened_topk_kl_tv_f64_v80(
        t64([[0.0, -745.0]]),
        z1,
        t64([[0.0, -1.0e308]]),
        z1,
        student_topk_logp=t64([[0.0, -1.0e308]]),
        student_tail_logp=t64([-float("inf")]),
    )
    assert kl_745["valid"].tolist() == [False]

    # 7. R13-P2-02: Both dense & tiled evaluator paths compute exact log-domain TV on [0, -40] vs [0, -41]!
    vm2 = CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1)
    ev_tv = HeldOutEvaluatorV80(lambda x: t64([[[0.0, -40.0]] * int(x.shape[1])] * int(x.shape[0])), vm2)
    exp_tv40 = math.exp(-40.0) - math.exp(-41.0)
    r_tv_d = ev_tv.evaluate_sequence_divergence(
        lambda x: t64([[[0.0, -41.0]] * int(x.shape[1])] * int(x.shape[0])), torch.tensor([[0, 0]]), prompt_len=1
    )
    assert abs(r_tv_d["mean_step_tv"] - exp_tv40) / exp_tv40 < 1.0e-12
    st_tv = {
        "forward_hidden": lambda x: torch.zeros((x.shape[0], x.shape[1], 1), dtype=torch.float64),
        "lm_weight": torch.zeros((2, 1), dtype=torch.float64),
        "lm_bias": t64([0.0, -41.0]),
        "tile_v": 1,
    }
    r_tv_t = ev_tv.evaluate_sequence_divergence(None, torch.tensor([[0, 0]]), prompt_len=1, student_tiled_head=st_tv)
    assert abs(r_tv_t["mean_step_tv"] - exp_tv40) / exp_tv40 < 1.0e-12

    # 8. R13-P2-03: Extreme-scale ridge Y=1.7e308 computes exact rel_fit_error=1/3 (zero overflow/NaN)!
    t64_r = t64
    rd_big = fit_protected_blackbox_ridge_v80(
        t64_r([[1.0], [1.0]]), t64_r([[1.7e308], [1.7e308]]), lambda_ridge=1.0, normalize_by_samples=False
    )
    assert rd_big["ok"] is True and abs(rd_big["rel_fit_error"] - (1.0 / 3.0)) < 1.0e-12
    rd_mix = fit_protected_blackbox_ridge_v80(
        t64_r([[1.0], [1.0]]), t64_r([[1.7e308], [-1.7e308]]), lambda_ridge=1.0, normalize_by_samples=False
    )
    assert math.isfinite(rd_mix["rel_fit_error"])

    # 9. R13-P2-04: Pipeline G0 rejects FP32 lr=1e-40 where deployed_matches_proposed is False!
    s_lr40 = build_synthetic_probe_suite_v80(
        teacher_vocab=24,
        student_vocab=20,
        teacher_dim=8,
        student_dim=6,
        prompt_len=3,
        num_train=4,
        num_eval=4,
        num_protected_train=2,
        num_protected_eval=2,
        seed=2026,
        dtype=torch.float32,
    )
    p_lr40 = run_blackbox_recreation_probe_v80(suite=s_lr40, gen_tokens=2, top_k=4, lr=1.0e-40, dtype=torch.float32)
    assert p_lr40["gates"]["gates"]["G0_all_solvers_and_certs_ok"] is False
    assert p_lr40["gates"]["verdict"] == "SYNTHETIC_SMOKE_FAIL"

    # 10. R13-P2-05: Kill ALL 7 surviving behavior-changing guard mutations!
    w_ep = t64_r([[1.0e11, 1.0e-6, -1.0e11], [0.0, 0.0, 0.0]])
    assert (
        compute_behavioral_fisher_pullback_v80(
            torch.ones((1, 3), dtype=torch.float64), w_ep, torch.tensor([[0, 1]]), tile_v=1
        )["psd_valid"]
        is False
    )
    rd_guf = fit_protected_blackbox_ridge_v80(
        t64_r([[1.0, 0.0], [0.0, 2.0**-520]]),
        t64_r([[1.0], [0.0]]),
        lambda_ridge=2.0**-950,
        rel_spd_tol=1.0e-300,
        normalize_by_samples=False,
    )
    assert rd_guf["ok"] is False
    hd_pp = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_pp.weight.zero_()
    h_pp = t64_r([[float(1 << 70), 1.0], [0.0, 1.0], [-float(1 << 70), 1.0]])
    assert (
        apply_on_policy_gkd_step_v80(
            h_pp,
            hd_pp,
            target_ids=torch.zeros((3,), dtype=torch.int64),
            lr=0.1,
            mode="sft",
            tile_v=1,
            grad_projector=t64_r([[0.0, 0.0], [0.0, 1.0]]),
        )["ok"]
        is True
    )
    hd_pm = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_pm.weight.zero_()
    pr_pm = t64_r([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert (
        apply_on_policy_gkd_step_v80(
            t64_r([[2.0e9, 4.0, -2.0e9]]),
            hd_pm,
            target_ids=torch.zeros((1,), dtype=torch.int64),
            lr=0.1,
            mode="sft",
            tile_v=1,
            grad_projector=pr_pm,
        )["ok"]
        is False
    )
    k10, a0 = torch.tensor([[1, 0]], dtype=torch.int64), torch.tensor([0], dtype=torch.int64)
    with pytest.raises(ValueError, match="parametric_accuracy"):
        mem_u64.evaluate_fact_retention(
            k10, a0, alphabet_size=16, parametric_accuracy=1.01, parametric_bits_received=10.0
        )
    with pytest.raises(ValueError, match="parametric_bits_received"):
        mem_u64.evaluate_fact_retention(
            k10, a0, alphabet_size=16, parametric_accuracy=0.5, parametric_bits_received=float("inf")
        )
    mem_neg = ChordDyadicFactMemoryV80(
        torch.tensor([[1, 0, 0, 0]], dtype=torch.int64), torch.tensor([7], dtype=torch.int64), block_size=1
    )
    assert mem_neg.query(torch.tensor([[-1, 1, 1, 1]], dtype=torch.int64), min_cosine=-0.5)["hit_rate"] == 1.0
    n_big = 1 << 53
    mem_neg_m = ChordDyadicFactMemoryV80(
        torch.tensor([[n_big, n_big, n_big, n_big - 1]], dtype=torch.int64),
        torch.tensor([7], dtype=torch.int64),
        block_size=1,
    )
    assert mem_neg_m.query(torch.tensor([[-1, 0, 0, 0]], dtype=torch.int64), min_cosine=-0.5)["hit_rate"] == 0.0


def test_r15_close_all_12_astra_r14_findings_and_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 12 Astra R14 findings (R14-P1-01..04, R14-P2-01..08) & kill all R14 surviving mutants."""
    t64 = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80
    # --- R14-P1-01: Protected Gram sqrt(lam_p)*H_p prescaling, log2 h_exp overflow safety & hp_eff gram_uf ---
    for x_exp, rtol, exp_c1 in [(-20, 1.0e-12, 0.49996948428440646), (-30, 1.0e-24, 0.007692307692307693)]:
        x = 2.0**x_exp
        r_p1 = fr(
            t64([[1.0, 0.0], [0.0, x]]),
            t64([[0.0], [x]]),
            h_prot=t64([[0.0, 2.0**-538]]),
            lambda_prot=2.0**1023,
            lambda_ridge=x * x,
            rel_spd_tol=rtol,
            normalize_by_samples=False,
        )
        assert r_p1["ok"] is True and abs(float(r_p1["delta_w"][1, 0].item()) - exp_c1) < 1.0e-12
    r_ov = fr(
        t64([[2.0**1000]]),
        t64([[2.0**1000]]),
        h_prot=t64([[2.0**900]]),
        lambda_prot=2.0**300,
        lambda_ridge=1.0,
        normalize_by_samples=False,
    )
    assert r_ov["ok"] is True and abs(float(r_ov["delta_w"][0, 0].item()) - 2.0**-100) / (2.0**-100) < 1.0e-12
    r_gpuf = fr(
        t64([[1.0, 0.0]]),
        t64([[1.0]]),
        h_prot=t64([[0.0, 2.0**-520]]),
        lambda_prot=1.0,
        lambda_ridge=2.0**-950,
        rel_spd_tol=1.0e-300,
        normalize_by_samples=False,
    )
    assert r_gpuf["ok"] is False

    # --- R14-P1-02: GKD rejects erased representable updates (bias 2^-56 & weight 2^-112), preserves well-cond ---
    kl_kw: dict[str, Any] = {
        "topk_common_ids": torch.tensor([[0, 1]], dtype=torch.int64),
        "topk_logp_q": t64([[-math.log(2.0), -math.log(2.0)]]),
        "tail_mass": torch.zeros((1,), dtype=torch.float64),
        "lr": 1.0,
        "tile_v": 1,
    }
    for g_mode in ("forward_kl", "reverse_kl"):
        hd_b = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_b.weight.zero_()
            hd_b.bias.copy_(t64([2.0**-56, 0.0]))
        st_b = gkd(t64([[2.0**56]]), hd_b, mode=g_mode, **kl_kw)
        assert st_b["ok"] is False and st_b["weight_update_l2"] == 0.0 and bool((hd_b.weight == 0.0).all().item())
        hd_w = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
        w0 = t64([[0.0], [2.0**-112]])
        with torch.no_grad():
            hd_w.weight.copy_(w0)
        st_w = gkd(t64([[2.0**56]]), hd_w, mode=g_mode, **kl_kw)
        assert st_w["ok"] is False and st_w["weight_update_l2"] == 0.0 and torch.equal(hd_w.weight, w0)
    hd_ok = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_ok.weight.zero_()
        hd_ok.bias.copy_(t64([2.0**-20, 0.0]))
    st_ok = gkd(t64([[2.0**20]]), hd_ok, mode="forward_kl", **kl_kw)
    assert st_ok["ok"] is True and st_ok["weight_update_l2"] > 0.3

    # --- R14-P1-03: History-dependent normalizers (~3 vs ~1) at -1e16 (dense) & -2^39 (tiled), shared & OTHER ---
    vm6 = CommonVocabMappingV80(6, 6, 4, eos_token_id=0, pad_token_id=1)
    p_exact = 1.0 / (1.0 + 3.0 * math.exp(-0.5))
    exp_tv = abs(p_exact - 0.5) / 3.0
    exp_kl = p_exact * math.log(p_exact / 0.5) + (1.0 - p_exact) * math.log((1.0 - p_exact) / 0.5)

    def _make_norm_model(s_val: float, *, flat_last: bool, obs_other: bool) -> Any:
        def _fwd(x: Tensor) -> Tensor:
            bsz, t_l = int(x.shape[0]), int(x.shape[1])
            out = torch.full((bsz, t_l, 6), -1.0e9, device=x.device, dtype=torch.float64)
            for bi in range(bsz):
                out[bi, 0] = t64([-50.0, -50.0, -50.0, -50.0, 0.5, 0.0])
                if t_l >= 2:
                    is_a, sp = int(x[bi, 1].item()) == 4, s_val - 128.0
                    if obs_other:
                        row1 = [0.0, 0.0, 0.0, -1.0e9, s_val, sp] if is_a else [0.0, -1.0e9, -1.0e9, -1.0e9, s_val, sp]
                    else:
                        row1 = (
                            [s_val, 0.0, 0.0, 0.0, -1.0e9, -1.0e9]
                            if is_a
                            else [s_val, 0.0, -1.0e9, -1.0e9, -1.0e9, -1.0e9]
                        )
                    out[bi, 1] = t64(row1)
                if t_l >= 3:
                    row2 = (
                        [0.0, 0.0, -1.0e9, -1.0e9, -1.0e9, -1.0e9]
                        if flat_last
                        else (
                            [0.0, -1.0e9, -1.0e9, -1.0e9, -1.0e9, -1.0e9]
                            if int(x[bi, 1].item()) == 4
                            else [-1.0e9, 0.0, -1.0e9, -1.0e9, -1.0e9, -1.0e9]
                        )
                    )
                    out[bi, 2] = t64(row2)
            return out

        return _fwd

    eye6 = torch.eye(6, dtype=torch.float64)
    for obs_o, seq_row in [(False, [0, 4, 0, 0]), (True, [0, 4, 4, 0])]:
        seq_t = torch.tensor([seq_row], dtype=torch.int64)
        ev_ext = HeldOutEvaluatorV80(_make_norm_model(-1.0e16, flat_last=False, obs_other=obs_o), vm6)
        r_d = ev_ext.evaluate_sequence_divergence(
            _make_norm_model(-50.0, flat_last=True, obs_other=obs_o), seq_t, prompt_len=1
        )
        assert r_d["distribution_valid"] is True and r_d["exact_marginalized"] is True
        assert abs(r_d["mean_step_tv"] - exp_tv) < 1.0e-7 and abs(r_d["mean_seq_kl_forward"] - exp_kl) < 1.0e-7
        ev_ref = HeldOutEvaluatorV80(_make_norm_model(-50.0, flat_last=True, obs_other=obs_o), vm6)
        r_sd = ev_ref.evaluate_sequence_divergence(
            _make_norm_model(-1.0e16, flat_last=False, obs_other=obs_o), seq_t, prompt_len=1
        )
        r_t = ev_ref.evaluate_sequence_divergence(
            None,
            seq_t,
            prompt_len=1,
            student_tiled_head={
                "forward_hidden": _make_norm_model(-(2.0**39), flat_last=False, obs_other=obs_o),
                "lm_weight": eye6,
                "tile_v": 2,
            },
        )
        for rr in (r_sd, r_t):
            assert rr["distribution_valid"] is True and rr["exact_marginalized"] is True
            assert abs(rr["mean_step_tv"] - exp_tv) < 1.0e-7 and abs(rr["mean_seq_kl_reverse"] - exp_kl) < 1.0e-7

    # --- R14-P1-04 & R14-P2-06: uint64 stored answers/queries/gold, exact Fraction range/rounding, bool/neg ---
    big_u = 1 << 63
    ret_kw: dict[str, Any] = {"parametric_accuracy": 0.5, "parametric_bits_received": 10.0}
    ku2 = torch.tensor([[big_u, 1], [big_u + 1, 1]], dtype=torch.uint64)
    au2 = torch.tensor([big_u, 5], dtype=torch.uint64)
    mem_u_ans = ChordDyadicFactMemoryV80(ku2, au2, block_size=1)
    q_u0 = mem_u_ans.query(torch.tensor([[big_u, 1]], dtype=torch.uint64), min_cosine=0.5)
    assert q_u0["exact_certified"] is True and q_u0["pred_answers"].dtype == torch.uint64
    assert int(q_u0["pred_answers"][0].item()) == big_u
    q_u1 = mem_u_ans.query(torch.tensor([[big_u + 1, 1]], dtype=torch.uint64), min_cosine=0.5)
    assert int(q_u1["best_indices"][0].item()) == 1 and int(q_u1["pred_answers"][0].item()) == 5
    assert mem_u_ans.evaluate_fact_retention(ku2, au2, alphabet_size=big_u + 16, **ret_kw)["retrieval_accuracy"] == 1.0
    with pytest.raises(ValueError, match="gold_answers out of"):
        mem_u_ans.evaluate_fact_retention(
            torch.tensor([[big_u, 1]], dtype=torch.uint64),
            torch.tensor([big_u], dtype=torch.uint64),
            alphabet_size=16,
            **ret_kw,
        )
    mem_i_ans = ChordDyadicFactMemoryV80(
        torch.tensor([[1, 2, 2]], dtype=torch.int64), torch.tensor([5], dtype=torch.int64), block_size=1
    )
    assert (
        mem_i_ans.evaluate_fact_retention(
            torch.tensor([[1, 2, 2]], dtype=torch.int64),
            torch.tensor([5], dtype=torch.uint64),
            alphabet_size=16,
            **ret_kw,
        )["retrieval_accuracy"]
        == 1.0
    )
    for bad_f in (Fraction(1) + Fraction(1, 1 << 90), Fraction(-1) - Fraction(1, 1 << 90)):
        with pytest.raises(ValueError, match="min_cosine"):
            mem_i_ans.query(torch.tensor([[1, 0, 0]], dtype=torch.int64), min_cosine=bad_f)
    assert mem_i_ans.query(torch.tensor([[1, 0, 0]], dtype=torch.int64), min_cosine=Fraction(1, 3))["hit_rate"] == 1.0
    assert (
        mem_i_ans.query(torch.tensor([[1, 0, 0]], dtype=torch.int64), min_cosine=Fraction(1, 3) + Fraction(1, 1 << 80))[
            "hit_rate"
        ]
        == 0.0
    )
    with pytest.raises(ValueError, match="integer dtype"):
        ChordDyadicFactMemoryV80(torch.tensor([[1.0, 0.0]]), torch.tensor([True]), block_size=1)
    with pytest.raises(ValueError, match="integer dtype"):
        mem_i_ans.evaluate_fact_retention(
            torch.tensor([[1, 2, 2]]),
            torch.tensor([True]),
            alphabet_size=16,
            parametric_accuracy=0.5,
            parametric_bits_received=0.0,
        )
    with pytest.raises(ValueError, match="gold_answers out of"):
        mem_i_ans.evaluate_fact_retention(
            torch.tensor([[1, 2, 2]]),
            torch.tensor([-1]),
            alphabet_size=16,
            parametric_accuracy=0.5,
            parametric_bits_received=0.0,
        )

    # --- R14-P2-01: Mixed-scale Fisher rows (dominant trace on coord 0, subnormal underflow on coord 1) ---
    s537 = 2.0**-537
    w_ms = t64([[1.0, 1.75 * s537], [-1.0, -1.75 * s537], [1.0, -1.75 * s537], [-1.0, 1.75 * s537]])
    for tk_ms in ([[0, 1, 2]], [[0, 1, 2, 3]]):
        assert (
            compute_behavioral_fisher_pullback_v80(t64([[0.0, 0.0]]), w_ms, torch.tensor(tk_ms), tile_v=2)["psd_valid"]
            is False
        )
    w_sqo = t64([[0.0, 2.0**-485], [20.0 * math.log(2.0), 0.0]])
    assert (
        compute_behavioral_fisher_pullback_v80(t64([[1.0, 0.0]]), w_sqo, torch.tensor([[0]]), tile_v=1)["psd_valid"]
        is False
    )

    # --- R14-P2-02: Independently normalized H_prot drift ratio + ridge scale_loss/rhs_uf/proj_uf killers ---
    rkw = {"lambda_ridge": 1.0, "normalize_by_samples": False}
    for hp_v, lp_v in ((2.0**-1074, 1.0), (1.0e300, 0.0)):
        r_dr = fr(t64([[1.0]]), t64([[1.0]]), h_prot=t64([[hp_v]]), lambda_prot=lp_v, **rkw)
        assert r_dr["ok"] is True and abs(r_dr["protected_drift_ratio"] - 0.5) < 1.0e-12
    assert fr(t64([[2.0**600]]), t64([[2.0**-600]]), **rkw)["ok"] is False
    assert fr(t64([[2.0**-600]]), t64([[1.0]]), **rkw)["ok"] is False
    hd_puf = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_puf.weight.zero_()
    pr_puf = t64([[2.0**-520, 0.0], [0.0, 0.0]])
    st_puf = gkd(
        t64([[2.0**-520, 0.0]]),
        hd_puf,
        target_ids=torch.tensor([0]),
        lr=2.0**1000,
        mode="sft",
        tile_v=1,
        grad_projector=pr_puf,
    )
    assert st_puf["ok"] is False and bool((hd_puf.weight == 0.0).all().item())

    # --- R14-P2-03: Equiprobable OTHER prefix + (-40/-41) exact TV (shared-dom AND tail-dom, dense & tiled) ---
    vm4, eye4 = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1), torch.eye(4, dtype=torch.float64)
    exp_tv40, seq_o = 0.5 * (math.exp(-40.0) - math.exp(-41.0)), torch.tensor([[0, 2, 0]], dtype=torch.int64)
    for tail_dom in (False, True):

        def _mk_tv40(val: float, td: bool = tail_dom) -> Any:
            def _f(x: Tensor) -> Tensor:
                out = torch.full((int(x.shape[0]), int(x.shape[1]), 4), -1.0e9, dtype=torch.float64)
                out[:, 0] = t64([-1.0e9, -1.0e9, 0.0, 0.0])
                if int(x.shape[1]) >= 2:
                    out[:, 1] = t64([val, -1.0e9, 0.0, -1.0e9] if td else [0.0, val, -1.0e9, -1.0e9])
                return out

            return _f

        ev4 = HeldOutEvaluatorV80(_mk_tv40(-40.0), vm4)
        rd4 = ev4.evaluate_sequence_divergence(_mk_tv40(-41.0), seq_o, prompt_len=1)
        rt4 = ev4.evaluate_sequence_divergence(
            None,
            seq_o,
            prompt_len=1,
            student_tiled_head={"forward_hidden": _mk_tv40(-41.0), "lm_weight": eye4, "tile_v": 1},
        )
        for rr in (rd4, rt4):
            assert rr["distribution_valid"] is True and rr["exact_marginalized"] is True
            assert abs(rr["mean_step_tv"] - exp_tv40) / exp_tv40 < 1.0e-12

    # --- R14-P2-04: Evaluator & coarsened_topk_kl_tv subnormal KL guards (teacher & student, shared & tail) ---
    for seq_k, s_other in ((torch.tensor([[0, 0]], dtype=torch.int64), False), (seq_o, True)):
        for t_row, s_row in (
            ([0.0, -1.0e308, -1.0e9, -1.0e9], [0.0, -745.0, -1.0e9, -1.0e9]),
            ([0.0, -745.0, -1.0e9, -1.0e9], [0.0, -1.0e308, -1.0e9, -1.0e9]),
            ([0.0, -1.0e9, -1.0e308, -1.0e9], [0.0, -1.0e9, -745.0, -1.0e9]),
        ):

            def _mk_kl(row: list[float], so: bool = s_other) -> Any:
                def _f(x: Tensor) -> Tensor:
                    out = torch.full((int(x.shape[0]), int(x.shape[1]), 4), -1.0e9, dtype=torch.float64)
                    if so:
                        out[:, 0] = t64([-1.0e9, -1.0e9, 0.0, 0.0])
                        if int(x.shape[1]) >= 2:
                            out[:, 1] = t64(row)
                    else:
                        out[:, 0] = t64(row)
                    return out

                return _f

            evk = HeldOutEvaluatorV80(_mk_kl(t_row), vm4)
            rk_d = evk.evaluate_sequence_divergence(_mk_kl(s_row), seq_k, prompt_len=1)
            rk_t = evk.evaluate_sequence_divergence(
                None,
                seq_k,
                prompt_len=1,
                student_tiled_head={"forward_hidden": _mk_kl(s_row), "lm_weight": eye4, "tile_v": 1},
            )
            assert rk_d["distribution_valid"] is False and rk_d["exact_marginalized"] is False
            assert rk_t["distribution_valid"] is False and rk_t["exact_marginalized"] is False
    z1 = t64([0.0])
    ck_s1 = coarsened_topk_kl_tv_f64_v80(
        t64([[0.0, -1.0e308]]),
        z1,
        t64([[0.0, -745.0]]),
        z1,
        student_topk_logp=t64([[0.0, -745.0]]),
        student_tail_logp=t64([-float("inf")]),
    )
    ck_s2 = coarsened_topk_kl_tv_f64_v80(
        t64([[0.0]]), t64([1.0e-100]), t64([[0.0]]), z1, student_topk_logp=t64([[0.0]]), student_tail_logp=t64([-745.0])
    )
    assert ck_s1["valid"].tolist() == [False] and ck_s2["valid"].tolist() == [False]

    # --- R14-P2-07: SFT L2 norm overflow rolls back weights and fails closed ---
    hd_ov = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_ov.weight.zero_()
    st_ov = gkd(t64([[1.99]]), hd_ov, target_ids=torch.tensor([0]), lr=1.6e308, mode="sft", tile_v=1)
    assert st_ov["ok"] is False and st_ov["deployed_matches_proposed"] is False
    assert st_ov["weight_update_l2"] == 0.0 and bool((hd_ov.weight == 0.0).all().item())

    # --- R14-P2-05 & R14-P2-08: ALL deployment-gate call-sites (A1, A2, G3, A4, A5, A8, A9) enforce G0 ---
    import chord_v80.blackbox_recreation.pipeline as _pl
    import chord_v80.blackbox_recreation.pipeline_arms as _pa

    orig_gkd = apply_on_policy_gkd_step_v80
    mini_suite = build_synthetic_probe_suite_v80(
        teacher_vocab=24,
        student_vocab=20,
        teacher_dim=12,
        student_dim=8,
        prompt_len=3,
        num_train=4,
        num_eval=4,
        num_protected_train=2,
        num_protected_eval=2,
        seed=2026,
    )
    sites: list[tuple[str, int]] = []

    def _rec_gkd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        fr = inspect.currentframe()
        if fr is not None and fr.f_back is not None:
            site = (Path(fr.f_back.f_code.co_filename).name, int(fr.f_back.f_lineno))
            if site not in sites:
                sites.append(site)
        return orig_gkd(*args, **kwargs)

    monkeypatch.setattr(_pl, "apply_on_policy_gkd_step_v80", _rec_gkd)
    monkeypatch.setattr(_pa, "apply_on_policy_gkd_step_v80", _rec_gkd)
    base_res = run_blackbox_recreation_probe_v80(suite=mini_suite, gen_tokens=2, top_k=4)
    assert base_res["gates"]["gates"]["G0_all_solvers_and_certs_ok"] is True and len(sites) >= 8
    for target_site in sites:
        hit_cnt = [0]

        def _fail_first(
            *args: Any, _ts: tuple[str, int] = target_site, _hc: list[int] = hit_cnt, **kwargs: Any
        ) -> dict[str, Any]:
            res = orig_gkd(*args, **kwargs)
            fr = inspect.currentframe()
            if fr is not None and fr.f_back is not None:
                cur = (Path(fr.f_back.f_code.co_filename).name, int(fr.f_back.f_lineno))
                if cur == _ts:
                    _hc[0] += 1
                    if _hc[0] == 1:
                        res = {**res, "deployed_matches_proposed": False}
            return res

        monkeypatch.setattr(_pl, "apply_on_policy_gkd_step_v80", _fail_first)
        monkeypatch.setattr(_pa, "apply_on_policy_gkd_step_v80", _fail_first)
        fail_res = run_blackbox_recreation_probe_v80(suite=mini_suite, gen_tokens=2, top_k=4)
        assert fail_res["gates"]["gates"]["G0_all_solvers_and_certs_ok"] is False, f"G0 missed site {target_site}"
        assert fail_res["gates"]["verdict"] == "SYNTHETIC_SMOKE_FAIL", f"verdict missed site {target_site}"


def test_r16_close_all_10_astra_r15_findings_and_mutations_v80() -> None:
    """Close ALL 10 Astra R15 findings (R15-P1-01..04, R15-P2-01..06) & kill all 19 R15 surviving mutants."""
    t64, ti = lambda v: torch.tensor(v, dtype=torch.float64), lambda v: torch.tensor(v, dtype=torch.int64)  # noqa: E731
    fr, gkd, ck = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80, coarsened_topk_kl_tv_f64_v80
    # 1. R15-P1-01: Demmel-Veselic equilibrated Cholesky SPD solve preserves small off-diagonal ridge couplings!
    for x_e, rtol, exp_c1 in ((-30, 1.0e-24, -15.999999999999986), (-19, 1.0e-12, -(2.0**-18))):
        x = 2.0**x_e
        r_c = fr(
            t64([[1.0, 0.0], [0.0, x]]),
            t64([[1.0], [0.0]]),
            h_prot=t64([[1.0, 2.0**-54]]),
            lambda_prot=1.0,
            lambda_ridge=x * x,
            rel_spd_tol=rtol,
            normalize_by_samples=False,
        )
        assert r_c["ok"] is True and abs(float(r_c["delta_w"][1, 0].item()) - exp_c1) / abs(exp_c1) < 1.0e-10
    assert fr(t64([[1.0, 0.0], [0.0, 1.0e-8]]), t64([[1.0], [1.0]]), lambda_ridge=1.0e-20)["ok"] is False

    # 2. R15-P1-02: Forward-KL dominant OTHER complement preserves exact autograd & zero row sum (tile_v=1,2)!
    for tv in (1, 2):
        hd_o = torch.nn.Linear(1, 3, bias=True, dtype=torch.float64)
        with torch.no_grad():
            hd_o.weight.zero_()
            hd_o.bias.copy_(t64([-40.0, -40.0, 0.0]))
        st_o = gkd(
            t64([[2.0**56]]),
            hd_o,
            topk_common_ids=ti([[0]]),
            topk_logp_q=t64([[-float("inf")]]),
            tail_mass=t64([1.0]),
            lr=1.0,
            mode="forward_kl",
            tile_v=tv,
        )
        dw_o = hd_o.weight.detach().squeeze(-1)
        assert st_o["ok"] is True and st_o["deployed_matches_proposed"] is True
        assert abs(float(dw_o[0].item()) + 0.3061261863) < 1.0e-6 and abs(float(dw_o[2].item()) - 0.3061261863) < 1.0e-6
        assert abs(float(dw_o.sum().item())) < 1.0e-12

    # 3. R15-P1-03: Double-Double posterior filtering preserves compensating likelihoods (0.25 exact, dense & tiled)!
    vm6, eye6 = CommonVocabMappingV80(6, 6, 4, eos_token_id=0, pad_token_id=1), torch.eye(6, dtype=torch.float64)
    for obs_o, seq_r in ((False, [0, 4, 0, 0]), (True, [0, 4, 4, 0])):

        def _mk_comp(d_val: float, oo: bool = obs_o) -> Any:
            n9 = -1.0e9

            def _f(x: Tensor) -> Tensor:
                b, tl = int(x.shape[0]), int(x.shape[1])
                out = torch.full((b, tl, 6), n9, dtype=torch.float64)
                for bi in range(b):
                    out[bi, 0] = t64([-50.0, -50.0, -50.0, -50.0, 0.0, -d_val])
                    if tl >= 2:
                        is0 = int(x[bi, 1].item()) == 4
                        r1 = (
                            ([0.0, 0.0, 0.0, n9, -d_val, -d_val - 128.0] if is0 else [n9, n9, n9, n9, 0.0, n9])
                            if oo
                            else ([-d_val, 0.0, 0.0, 0.0, n9, n9] if is0 else [0.0, n9, n9, n9, n9, n9])
                        )
                        out[bi, 1] = t64(r1)
                    if tl >= 3:
                        out[bi, 2] = t64(
                            [0.0, n9, n9, n9, n9, n9] if int(x[bi, 1].item()) == 4 else [n9, 0.0, n9, n9, n9, n9]
                        )
                return out

            return _f

        sq, ev_c = ti([seq_r]), HeldOutEvaluatorV80(_mk_comp(50.0), vm6)
        rd_c = ev_c.evaluate_sequence_divergence(_mk_comp(1.0e16), sq, prompt_len=1)
        st_c = {"forward_hidden": _mk_comp(2.0**39), "lm_weight": eye6, "tile_v": 2}
        rt_c = ev_c.evaluate_sequence_divergence(None, sq, prompt_len=1, student_tiled_head=st_c)
        for rr in (rd_c, rt_c):
            assert rr["distribution_valid"] and rr["exact_marginalized"] and rr["mean_step_tv"] < 1.0e-12

    # 4. R15-P1-04: student_tiled_rollout_v80 applies unsigned-safe uint64 modulo BEFORE signed int64 conversion!
    stu_u = MiniCausalLMV80(vocab_size=64, d_model=4, d_ff=8, num_layers=1, dtype=torch.float64).eval()
    with torch.no_grad():
        stu_u.lm_head.weight.zero_()
        if stu_u.lm_head.bias is not None:
            stu_u.lm_head.bias.zero_()
    pr_u = ti([[1, 2]])
    h_u = stu_u.forward_hidden(pr_u)[:, -1, :].detach()
    for ans_u, exp_tok in ((1 << 63, 8), ((1 << 64) - 1, 15)):
        mem_r = ChordDyadicFactMemoryV80(h_u, torch.tensor([ans_u], dtype=torch.uint64), block_size=1)
        gen_u = student_tiled_rollout_v80(
            stu_u,
            pr_u,
            max_new_tokens=1,
            greedy=True,
            tile_v=16,
            retrieval_memory=mem_r,
            retrieval_shared_vocab=60,
            retrieval_alpha=10.0,
        )
        assert int(gen_u[0, 0].item()) == exp_tok

    # 5. R15-P2-01..06: drift cancel, Fisher subnormal, tied-priv TV/MC-TV, GKD KL/floor, uint16/32 & signed/u64!
    eye3, kw0 = torch.eye(3, dtype=torch.float64), {"lambda_ridge": 1.0, "normalize_by_samples": False}
    r_dc = fr(
        eye3, t64([[2.0**60], [2.0**60], [-(2.0**60)]]), h_prot=t64([[1.0, 2.0**-60, 1.0]]), lambda_prot=0.0, **kw0
    )
    assert r_dc["ok"] is True and abs(r_dc["protected_drift_ratio"] - 0.3535533905932738) < 1.0e-12
    assert (
        fr(eye3, t64([[1.0], [0.0], [-1.0]]), h_prot=t64([[1.0, 0.0, 1.0]]), lambda_prot=0.0, **kw0)[
            "protected_drift_ratio"
        ]
        == 0.0
    )
    assert (
        fr(t64([[1.0, 2.0**-1074]]), t64([[1.0]]), h_prot=t64([[2.0**500, 0.0]]), lambda_prot=1.0, **kw0)["ok"] is False
    )
    assert fr(t64([[1.0], [1.0]]), t64([[2.0**500], [2.0**-1074]]), **kw0)["ok"] is False
    w_f2, b_f2 = t64([[1.0e4, 0.0], [-1.0e4, 0.0], [0.0, 1.0e162]]), t64([0.0, 0.0, -745.0])
    for tk_f2 in ([[0, 1, 2]], [[0, 1]]):
        assert (
            compute_behavioral_fisher_pullback_v80(t64([[0.0, 0.0]]), w_f2, ti(tk_f2), student_lm_bias=b_f2, tile_v=1)[
                "psd_valid"
            ]
            is False
        )
    vm4, eye4 = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1), torch.eye(4, dtype=torch.float64)
    mk4 = lambda r: lambda x: t64(r).view(1, 1, 4).expand(int(x.shape[0]), int(x.shape[1]), 4).clone()  # noqa: E731
    ev_tp, exp_tp = HeldOutEvaluatorV80(mk4([-40.0, -1.0e9, 0.0, 0.0]), vm4), 0.5 * (math.exp(-40.0) - math.exp(-41.0))
    for rr in (
        ev_tp.evaluate_sequence_divergence(mk4([-41.0, -1.0e9, 0.0, 0.0]), ti([[0, 2]]), prompt_len=1),
        ev_tp.evaluate_sequence_divergence(
            None,
            ti([[0, 2]]),
            prompt_len=1,
            student_tiled_head={"forward_hidden": mk4([-41.0, -1.0e9, 0.0, 0.0]), "lm_weight": eye4, "tile_v": 1},
        ),
    ):
        assert abs(rr["mean_step_tv"] - exp_tp) / exp_tp < 1.0e-12
    ev_mc, exp_mc = HeldOutEvaluatorV80(mk4([0.0, -41.0, -1.0e9, -1.0e9]), vm4), math.exp(-40.0) - math.exp(-41.0)
    for rr in (
        ev_mc.evaluate_sequence_divergence(mk4([0.0, -40.0, -1.0e9, -1.0e9]), ti([[0, 0]]), prompt_len=1),
        ev_mc.evaluate_sequence_divergence(
            None,
            ti([[0, 0]]),
            prompt_len=1,
            student_tiled_head={"forward_hidden": mk4([0.0, -40.0, -1.0e9, -1.0e9]), "lm_weight": eye4, "tile_v": 1},
        ),
    ):
        assert abs(rr["mc_seq_tv"] - exp_mc) / exp_mc < 1.0e-12
    hd_z = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
    gk_kw: dict[str, Any] = {"topk_common_ids": ti([[0, 1]]), "tail_mass": t64([0.0]), "lr": 1.0, "tile_v": 1}
    for sub_lp in (-745.0, -746.0):
        with torch.no_grad():
            hd_z.weight.zero_()
            hd_z.bias.copy_(t64([0.0, -1.0e308]))
        assert gkd(t64([[0.0]]), hd_z, topk_logp_q=t64([[0.0, sub_lp]]), mode="forward_kl", **gk_kw)["ok"] is False
        with torch.no_grad():
            hd_z.bias.copy_(t64([0.0, sub_lp]))
        assert gkd(t64([[0.0]]), hd_z, topk_logp_q=t64([[0.0, -1.0e308]]), mode="reverse_kl", **gk_kw)["ok"] is False
    with torch.no_grad():
        hd_z.weight.zero_()
        hd_z.bias.copy_(t64([2.0**-56, 0.0]))
    assert (
        gkd(t64([[2.0**10]]), hd_z, topk_logp_q=t64([[-math.log(2.0), -math.log(2.0)]]), mode="forward_kl", **gk_kw)[
            "ok"
        ]
        is False
    )
    hd_sft = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        hd_sft.weight.zero_()
    assert (
        gkd(t64([[2.0**56], [-(2.0**56)]]), hd_sft, target_ids=ti([0, 0]), lr=1.0, mode="sft", tile_v=1)["ok"] is False
    )
    z1, inf1 = t64([0.0]), t64([-float("inf")])
    ck_t = ck(
        t64([[0.0, -745.0]]),
        z1,
        t64([[0.0, -1.0e308]]),
        z1,
        student_topk_logp=t64([[0.0, -1.0e308]]),
        student_tail_logp=inf1,
    )
    ck_i = ck(
        t64([[0.0, -float("inf")]]),
        z1,
        t64([[0.0, -1000.0]]),
        z1,
        student_topk_logp=t64([[0.0, -float("inf")]]),
        student_tail_logp=inf1,
    )
    assert (
        ck_t["valid"].tolist() == [False]
        and ck_i["valid"].tolist() == [True]
        and float(ck_i["kl_forward"].item()) == 0.0
    )
    rq0 = {"parametric_accuracy": 0.0, "parametric_bits_received": 0.0}
    mem_neg = ChordDyadicFactMemoryV80(ti([[1, 0]]), ti([-1]), block_size=1)
    assert (
        mem_neg.evaluate_fact_retention(
            ti([[1, 0]]), torch.tensor([(1 << 64) - 1], dtype=torch.uint64), alphabet_size=(1 << 64), **rq0
        )["retrieval_accuracy"]
        == 0.0
    )
    mem_us = ChordDyadicFactMemoryV80(ti([[1, 0]]), torch.tensor([5], dtype=torch.uint64), block_size=1)
    for dt_u in (torch.uint16, torch.uint32, torch.int64):
        assert (
            mem_us.evaluate_fact_retention(ti([[1, 0]]), torch.tensor([5], dtype=dt_u), alphabet_size=16, **rq0)[
                "retrieval_accuracy"
            ]
            == 1.0
        )
    for dt_u in (torch.uint16, torch.uint32):
        with pytest.raises(ValueError, match="gold_answers out of"):
            mem_us.evaluate_fact_retention(ti([[1, 0]]), torch.tensor([20], dtype=dt_u), alphabet_size=16, **rq0)


def test_r17_close_all_8_astra_r16_findings_and_5_mutations_v80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 8 Astra R16 findings (3 P1, 5 P2) & kill ALL 5 final surviving R16 mutations."""
    import chord_v80.blackbox_recreation.fcd_and_gkd as _fcd_mod

    t64 = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    ti = lambda x: torch.tensor(x, dtype=torch.int64)  # noqa: E731
    fr, gkd = fit_protected_blackbox_ridge_v80, apply_on_policy_gkd_step_v80

    # 1. R16-P1-01: Singular & indefinite systems MUST NOT be certified SPD even at rel_spd_tol=1e-24!
    for a_bad in ([[9.0, 21.0], [21.0, 49.0]], [[289.0, 119.0], [119.0, 48.99999999999999]]):
        assert solve_spd_f64_v80(t64(a_bad), t64([[1.0], [0.0]]), rel_spd_tol=1.0e-24)["ok"] is False

    # 2. R16-P1-02: Log2-equilibrated RHS preserves representable components & rejects >1021-bit erasure!
    a_diag = t64([[1.0, 0.0], [0.0, 2.0**-60]])
    assert solve_spd_f64_v80(a_diag, t64([[2.0**1023], [2.0**-53]]), rel_spd_tol=1.0e-24)["ok"] is False
    r_eq = solve_spd_f64_v80(a_diag, t64([[2.0**500], [2.0**-53]]), rel_spd_tol=1.0e-24)
    assert r_eq["ok"] is True and float(r_eq["solution"][1, 0].item()) == 128.0

    # 3. R16-P1-03: Double-Double posterior preserves raised-competing-logit delta & rejects 3-scale (>106-bit) loss!
    vm4, eye4 = CommonVocabMappingV80(4, 4, 2, eos_token_id=0, pad_token_id=1), torch.eye(4, dtype=torch.float64)
    seq_p3 = ti([[0, 2, 0, 0]])

    def _mk_p3(d_mag: float, delta: float):
        def _fn(inp: Tensor) -> Tensor:
            bsz, tl = int(inp.shape[0]), int(inp.shape[1])
            out = torch.full((bsz, tl, 4), -1.0e9, dtype=torch.float64)
            out[:, 0] = t64([-1.0e9, -1.0e9, -math.log(3.0), -d_mag])
            if tl >= 2:
                is_p0 = inp[:, 1] == 2
                r0 = t64([-d_mag, delta, -1.0e9, -1.0e9])
                r1 = t64([0.0, -1.0e9, -1.0e9, -1.0e9])
                out[:, 1] = torch.where(is_p0.unsqueeze(-1), r0, r1)
            if tl >= 3:
                is_p0 = inp[:, 1] == 2
                out[:, 2] = torch.where(
                    is_p0.unsqueeze(-1), t64([0.0, -1.0e9, -1.0e9, -1.0e9]), t64([-1.0e9, 0.0, -1.0e9, -1.0e9])
                )
            return out

        return _fn

    def _ref_p3(inp: Tensor) -> Tensor:
        bsz, tl = int(inp.shape[0]), int(inp.shape[1])
        out = torch.full((bsz, tl, 4), -1.0e9, dtype=torch.float64)
        out[:, 0] = t64([-1.0e9, -1.0e9, 0.0, -1.0e9])
        if tl >= 2:
            out[:, 1] = t64([-1.0e9, 0.0, -1.0e9, -1.0e9])
        if tl >= 3:
            out[:, 2] = t64([0.0, -1.0e9, -1.0e9, -1.0e9])
        return out

    ev_ref3 = HeldOutEvaluatorV80(_ref_p3, vm4)
    for d_m, dl_m, do_tiled in ((1.0e16, 1.0, False), (2.0**39, 2.0**-14, True)):
        exp_p0 = 1.0 / (1.0 + 3.0 * math.exp(dl_m))
        exp_tv = (1.0 - exp_p0) / 3.0
        fn_m = _mk_p3(d_m, dl_m)
        r_dn = ev_ref3.evaluate_sequence_divergence(fn_m, seq_p3, prompt_len=1)
        assert (
            r_dn["distribution_valid"] and r_dn["exact_marginalized"] and abs(r_dn["mean_step_tv"] - exp_tv) < 1.0e-12
        )
        if do_tiled:
            r_tl = ev_ref3.evaluate_sequence_divergence(
                None, seq_p3, prompt_len=1, student_tiled_head={"forward_hidden": fn_m, "lm_weight": eye4, "tile_v": 1}
            )
            assert (
                r_tl["distribution_valid"]
                and r_tl["exact_marginalized"]
                and abs(r_tl["mean_step_tv"] - exp_tv) < 1.0e-12
            )
    r_3sc = ev_ref3.evaluate_sequence_divergence(_mk_p3(2.0**120, 2.0**60), seq_p3, prompt_len=1)
    assert r_3sc["distribution_valid"] is False and r_3sc["exact_marginalized"] is False

    # 4. R16-P2-01: Exact rational fallback recovers 0.35355339059327373 on complete cancellation at 2^120 & 2^160!
    eye5 = torch.eye(5, dtype=torch.float64)
    for exp_p in (120, 160):
        s_p = 2.0**exp_p
        hp_p = t64([[1.0, 2.0 ** (-(exp_p // 2)), 2.0 ** (-exp_p), 2.0 ** (-(exp_p // 2)), 1.0]])
        r_p = fr(
            eye5,
            t64([[s_p], [s_p], [s_p], [-s_p], [-s_p]]),
            h_prot=hp_p,
            lambda_prot=0.0,
            lambda_ridge=1.0,
            normalize_by_samples=False,
        )
        assert r_p["ok"] is True and abs(r_p["protected_drift_ratio"] - 0.35355339059327373) < 1.0e-12

    # 5. R16-P2-02: Double-Double MC-TV recovers exact 2/3 at D=1e16 (dense) & D=2^39 (dense/tiled) & rejects D=2^120!
    vm2, eye2, seq_mc = (
        CommonVocabMappingV80(2, 2, 2, eos_token_id=0, pad_token_id=1),
        torch.eye(2, dtype=torch.float64),
        ti([[0, 0, 0]]),
    )
    for d_mc, do_tl in ((1.0e16, False), (2.0**39, True)):

        def _t_mc(inp: Tensor, _d: float = d_mc) -> Tensor:
            out = torch.zeros((int(inp.shape[0]), int(inp.shape[1]), 2), dtype=torch.float64)
            out[:, 0], out[:, 1] = t64([0.0, -1.0e9]), t64([-_d, 0.0])
            return out

        def _s_mc(inp: Tensor, _d: float = d_mc) -> Tensor:
            out = torch.zeros((int(inp.shape[0]), int(inp.shape[1]), 2), dtype=torch.float64)
            out[:, 0], out[:, 1] = t64([-_d, 0.0]), t64([0.0, math.log(2.0)])
            return out

        ev_mc2 = HeldOutEvaluatorV80(_t_mc, vm2)
        rd_mc = ev_mc2.evaluate_sequence_divergence(_s_mc, seq_mc, prompt_len=1)
        assert (
            rd_mc["distribution_valid"]
            and rd_mc["exact_marginalized"]
            and abs(rd_mc["mc_seq_tv"] - 2.0 / 3.0) < 1.0e-12
        )
        if do_tl:
            rt_mc = ev_mc2.evaluate_sequence_divergence(
                None, seq_mc, prompt_len=1, student_tiled_head={"forward_hidden": _s_mc, "lm_weight": eye2, "tile_v": 1}
            )
            assert (
                rt_mc["distribution_valid"]
                and rt_mc["exact_marginalized"]
                and abs(rt_mc["mc_seq_tv"] - 2.0 / 3.0) < 1.0e-12
            )
    ev_mc_hi = HeldOutEvaluatorV80(
        lambda x: (
            torch.stack([t64([0.0, -1.0e9]), t64([-(2.0**120), 0.0]), t64([0.0, 0.0])])
            .unsqueeze(0)
            .expand(int(x.shape[0]), -1, -1)
            .clone()
        ),
        vm2,
    )
    r_mc_hi = ev_mc_hi.evaluate_sequence_divergence(
        lambda x: (
            torch.stack([t64([-(2.0**120), 0.0]), t64([0.0, math.log(2.0)]), t64([0.0, 0.0])])
            .unsqueeze(0)
            .expand(int(x.shape[0]), -1, -1)
            .clone()
        ),
        seq_mc,
        prompt_len=1,
    )
    assert r_mc_hi["distribution_valid"] is False and r_mc_hi["exact_marginalized"] is False

    # 6. R16-P2-03: Exact uniform GKD equilibrium accepted for ALL (h, W) combos (shift-invariant)!
    u_lp = t64([[-math.log(2.0), -math.log(2.0)]])
    kw_eq = {"topk_common_ids": ti([[0, 1]]), "topk_logp_q": u_lp, "tail_mass": t64([0.0]), "lr": 1.0, "tile_v": 1}
    for h_v, w_v in ((1.0, 0.0), (1.0, 1.0), (2.0**14, 0.0), (2.0**14, 1.0)):
        for mode_eq in ("forward_kl", "reverse_kl"):
            hd_eq = torch.nn.Linear(1, 2, bias=True, dtype=torch.float64)
            with torch.no_grad():
                hd_eq.weight.fill_(w_v)
                hd_eq.bias.zero_()
            r_eq_g = gkd(t64([[h_v]]), hd_eq, mode=mode_eq, **kw_eq)
            assert r_eq_g["ok"] is True and r_eq_g["weight_update_l2"] == 0.0

    # 7. R16-P2-04: query(..., return_diagnostics=False) skips unused host-scalar diagnostic extractions!
    mem_d = ChordDyadicFactMemoryV80(t64([[1.0, 0.0]]), ti([3]), block_size=1)
    q_nd = mem_d.query(t64([[1.0, 0.0]]), return_diagnostics=False)
    assert set(q_nd.keys()) == {"pred_answers", "best_cosine", "hit_mask"}

    # 8. R16-P2-05: Kill ALL 5 final R16 surviving mutations!
    kw_fr = {"lambda_ridge": 1.0, "normalize_by_samples": False}
    # M1 (pullback_and_frozen95:472): acquisition-feature ha_s scaling-loss guard
    r_m1 = fr(t64([[1.0], [2.0**-1074]]), t64([[1.0], [0.0]]), h_prot=t64([[2.0**500]]), lambda_prot=1.0, **kw_fr)
    assert r_m1["ok"] is False
    # M2 (numerics:139): scale-relative Jacobi threshold
    _, ev_j, ok_j = symmetric_eigh_f64_v80(t64([[1.0, 2.0**-55], [2.0**-55, 2.0**-60]]))
    assert ok_j and abs(float(ev_j[0, 1].item())) > 1.0e-17
    # M3 (pullback_and_frozen95:462): TwoProd product-error e_p contribution (below Fraction fallback threshold!)
    a_tp = 1.0 + 2.0**-27
    y_tp = (2.0**60) * t64([[a_tp], [-(1.0 + 2.0**-26)], [2.0**-54]])
    r_tp = fr(torch.eye(3, dtype=torch.float64), y_tp, h_prot=t64([[a_tp, 1.0, 1.0]]), lambda_prot=0.0, **kw_fr)
    assert r_tp["ok"] is True and abs(r_tp["protected_drift_ratio"] - 64.0 / math.sqrt(a_tp * a_tp + 2.0)) < 1.0e-10
    # M4 (tiled_vocab:222): dominant OTHER complement tail_dom_lp vs ordinary subtraction
    t_dom = tiled_topk_and_tail_logp_v80(
        t64([[0.0]]), torch.zeros((3, 1), dtype=torch.float64), ti([[0]]), lm_bias=t64([-40.0, 0.0, 0.0]), tile_v=1
    )
    assert abs(float(t_dom["tail_logp"][0].item()) + 0.5 * math.exp(-40.0)) < 1.0e-25
    # M5 (fcd_and_gkd:562): gradient-conservation check cons_err > err_lim
    orig_tiled = _fcd_mod.tiled_topk_and_tail_logp_v80
    monkeypatch.setattr(
        _fcd_mod,
        "tiled_topk_and_tail_logp_v80",
        lambda *a, **kw: {**orig_tiled(*a, **kw), "tail_logp": t64([-2.0 * math.exp(-40.0)])},
    )
    hd_m5 = torch.nn.Linear(1, 3, bias=True, dtype=torch.float64)
    with torch.no_grad():
        hd_m5.weight.zero_()
        hd_m5.bias.copy_(t64([-40.0, -40.0, 0.0]))
    kw_m5 = {"topk_common_ids": ti([[0]]), "topk_logp_q": t64([[-float("inf")]]), "tail_mass": t64([1.0]), "lr": 1.0}
    assert gkd(t64([[2.0**56]]), hd_m5, mode="forward_kl", tile_v=1, **kw_m5)["ok"] is False
