# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Round 6 & Round 7 adversarial regression & 15-mutant-killer suite for Chord v8.0 Neural Upscaling."""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import math
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80
from chord_v80.neural_upscaling import (
    InferenceScheduleLedgerV80,
    MiniQwen2SwiGLUV80,
    StrictFakeCudaSpyV80,
    UpscalingItemV80,
    build_c2_temporal_lag_ledger_v80,
    build_canonical_packed_from_mlp_v80,
    build_locked_disjoint_splits_v80,
    build_mini_qwen2_swiglu_v80,
    build_randomized_world_controls_v80,
    build_synthetic_upscaling_batches_v80,
    check_l4_memory_admission_v80,
    collect_scored_hidden_states_v80,
    compute_convex_dual_upper_bound_v80,
    compute_equal_problem_stratum_weights_v80,
    compute_equal_stratum_weights_v80,
    compute_signed_a7_interaction_v80,
    evaluate_upscaling_gates_v80,
    exact_kl_gain_and_certs_v80,
    fit_push_through_down_ridge_v80,
    fit_shared_dictionary_c1_v80,
    fit_temporal_lag_c2_v80,
    fit_terminal_fisher_32atoms_v80,
    full_eigh_f64_v80,
    gpu_stratified_cluster_bootstrap_v80,
    run_neural_upscaling_experiment_v80,
    stratified_cluster_means_device_v80,
    tiled_kl_and_certs_from_hidden_v80,
)
from chord_v80.neural_upscaling.certificates import _EPS_F64, _finalize_kl_certs_v80, _kl_pen_bounds_v80
from chord_v80.neural_upscaling.corpus import _extract_world_context_clause_v80
from chord_v80.neural_upscaling.kl_primitives import _sum_3tier_f64
from chord_v80.neural_upscaling.spd_solve import _safe_frob_f64, solve_spd_eigh_f64_v80
from chord_v80.neural_upscaling.stats_and_gates import (
    _LIVE_EXEC_TOKENS_V80,
    _mint_live_execution_token_v80,
    _stratified_cluster_bootstrap_device_v80,
    authenticate_live_evidence_v80,
)
from chord_v80.neural_upscaling.streaming_helpers import (
    _capture_single_layer_mlp_in_v80,
    _eval_suffix_norm_rows_v80,
    _expand_per_seq_to_scored_rows,
    _extract_backbone_hidden_v80,
    _greedy_agreement_tiled_tensor_v80,
    _greedy_agreement_tiled_v80,
    _scored_indices_valid_tensor_v80,
    _select_best_step_fraction_v80,
    _select_scored_flat_rows,
    _validate_or_build_scored_indices_v80,
)


def test_r5_01_02_r4_09_11_mixed_scale_subnormal_and_margin_mutants() -> None:
    """Close R5-01, R5-02, R4-09, R4-11 AND kill Mutants #1 (dual subnorm), #11 (bare pen), #12 (1024*eps gain)."""
    # R5-01: Mixed-scale counterexample (true recovery = -2.999999988347, NEVER +0.82!)
    zt = torch.tensor([[1e-17, 0.0, -100.0]], dtype=torch.float64)
    zb = torch.tensor([[0.0, 0.0, -103.0]], dtype=torch.float64)
    zc = torch.tensor([[-1e-17, 0.0, -101.0]], dtype=torch.float64)
    eye3 = torch.eye(3, dtype=torch.float64)
    for res in (
        exact_kl_gain_and_certs_v80(zt, zb, zc),
        tiled_kl_and_certs_from_hidden_v80(zt, zb, zc, eye3, vocab_tile=2),
    ):
        assert bool(res["bounds_valid"].item()) and bool(res["rho_cert_valid"].item())
        assert abs(float(res["kl_base"].item()) - 1.250000003813e-35) <= 1e-44
        assert abs(float(res["kl_cand"].item()) - 5.000000000684e-35) <= 1e-44
        assert abs(float(res["r_kl"].item()) - (-2.999999988347)) <= 1e-8
        assert float(res["rho_cert"].item()) <= -2.999999988347

    # R4-11: Signed A7 inherits per-coordinate TwoDiff accuracy on the mixed-scale witness!
    a7 = compute_signed_a7_interaction_v80(zt, zb, zc)
    assert bool(a7["weights_valid"].item())
    assert abs(float(a7["kl_attn_a7"].item()) - 1.250000003813e-35) <= 1e-44
    assert abs(float(a7["kl_joint"].item()) - 5.000000000684e-35) <= 1e-44
    assert abs(float(a7["kl_a7_to_joint"].item()) - 1.250000000406e-35) <= 1e-44
    assert float(a7["raw_identity_residual"].item()) <= 1e-48

    # R4-09 / R5-01: Subnormal witnesses (1e-161, 1e-155) MUST NOT invert lo > hi or certify rho_cert=1.0!
    eye2 = torch.eye(2, dtype=torch.float64)
    for s in (1e-161, 1e-155):
        zt_s = torch.tensor([[s, 0.0]], dtype=torch.float64)
        zb_s = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
        zc_s = torch.tensor([[0.5 * s, 0.0]], dtype=torch.float64)
        for res in (
            exact_kl_gain_and_certs_v80(zt_s, zb_s, zc_s),
            tiled_kl_and_certs_from_hidden_v80(zt_s, zb_s, zc_s, eye2, vocab_tile=1),
        ):
            assert bool(res["bounds_valid"].item()) and not bool(res["rho_cert_valid"].item())
            assert float(res["b_minus_mean"].item()) <= float(res["d_q_c_mean"].item())
            assert float(res["d_q_c_mean"].item()) <= float(res["b_plus_mean"].item())
            assert float(res["cert_gain_lower"].item()) <= 0.0

    # R5-02 + Mutant #1 killer: Dual subnormal [1e-320, -1e-320] strictly >= Decimal feasible gain 4.62112e-321!
    du_sub = compute_convex_dual_upper_bound_v80(
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[[1e-320], [-1e-320]]], dtype=torch.float64),
        radius=1.0,
    )
    assert bool(du_sub["weights_valid"].item())
    assert float(du_sub["upper_bound_gain"].item()) > 4.6211201259412e-321
    # R5-02 mixed-scale dual witness: exact grad norm 2.5e-18 & upper bound >= 1.25e-35!
    du_mix = compute_convex_dual_upper_bound_v80(
        zt, zb, torch.tensor([[[1.0], [0.0], [0.0]]], dtype=torch.float64), radius=1e-17
    )
    assert bool(du_mix["weights_valid"].item())
    assert abs(float(du_mix["dual_grad_norm"].item()) - 2.5e-18) <= 1e-28
    assert float(du_mix["upper_bound_gain"].item()) >= 1.25e-35

    # Mutant #11 & R6-10 killer (bare penalty 1024*eps outward margins on BOTH B- and B+, kills 512*eps!)
    v_t = torch.tensor([0.25e-36], dtype=torch.float64)
    m_t = torch.tensor([1.0e-18], dtype=torch.float64)
    bm, bp = _kl_pen_bounds_v80(v_t, m_t)
    exact_mid = 0.5 * 0.25e-36
    assert (exact_mid - float(bm.item())) >= 900.0 * _EPS_F64 * exact_mid
    assert (float(bp.item()) - exact_mid) >= 900.0 * _EPS_F64 * exact_mid

    # Mutant #12 & R6-10 killer (1024*eps gain margin strictly enforced in cert_gain_lower, kills 512*eps!)
    r_m12 = exact_kl_gain_and_certs_v80(
        torch.tensor([[0.0, 2.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
    )
    # exact_gain - d_q_c + b_plus = lin - b_plus; gap to cert_gain_lower must be >= 900*eps*(|lin| + b_plus)!
    lin_est = float(r_m12["exact_gain"].item()) + float(r_m12["d_q_c_mean"].item())
    bp_est = float(r_m12["b_plus_mean"].item())
    raw_lo = lin_est - bp_est
    assert (raw_lo - float(r_m12["cert_gain_lower"].item())) >= 900.0 * _EPS_F64 * (abs(lin_est) + abs(bp_est))


def test_r5_03_r6_04_live_evidence_authenticity_and_all_auth_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Close R5-03 & R6-04: fabricated metadata, weak types & offline runs MUST NEVER authenticate!"""
    panel_ok = {
        "composite_task_diff_lcb": 0.05,
        "protected_vs_direct_lcbs": {"scaffold": 0.0, "world": 0.0},
        "protected_vs_dense_lcbs": {"scaffold": -0.005, "world": -0.005},
        "closed_book_vs_direct_lcb": 0.0,
        "calibration_increase_ucb": 0.002,
    }
    p_sha = hashlib.sha256(
        json.dumps(panel_ok, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    m_sha = hashlib.sha256(b"manifest_v80").hexdigest()
    c_sha = hashlib.sha256(b"cal_split_v80").hexdigest()
    v_sha = hashlib.sha256(b"val_split_v80").hexdigest()
    e_sha = hashlib.sha256(b"eval_split_v80").hexdigest()
    valid_prov = {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "manifest_sha256": m_sha,
        "split_sha256": {"calibration": c_sha, "validation": v_sha, "evaluation": e_sha},
        "post_tokenization_quotas_satisfied": True,
        "corpus_disjoint_ok": True,
        "ozaki_fp64_env_ok": True,
        "capability_panel_sha256": p_sha,
    }
    base_args: dict[str, Any] = dict(
        synthetic_verification_only=False,
        synthetic_model_detected=False,
        device_type="cuda",
        cuda_available=True,
        vocab_size=152_064,
        d_model=3584,
        n_layers=28,
        n_eval_clusters=1761,
        n_eval_strata=4,
        capability_panel_metrics=panel_ok,
        live_evidence_provenance=valid_prov,
    )
    # R6-04: On offline CPU, even a complete caller-fabricated dict MUST FAIL!
    ok_off, rs_off = authenticate_live_evidence_v80(**base_args)
    assert ok_off is False and "unverified_runtime_attestation" in rs_off
    assert (
        _mint_live_execution_token_v80(
            model_id=valid_prov["model_id"],
            revision=valid_prov["revision"],
            manifest_sha256=m_sha,
            split_sha256=valid_prov["split_sha256"],
            vocab_size=152_064,
            d_model=3584,
            n_layers=28,
            post_tokenization_quotas_satisfied=True,
            corpus_disjoint_ok=True,
            ozaki_fp64_env_ok=True,
        )
        is None
    )

    # Positive runtime-attestation unit test under isolated mocked CUDA + Ozaki env!
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
        mp.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
        tok = _mint_live_execution_token_v80(
            model_id=valid_prov["model_id"],
            revision=valid_prov["revision"],
            manifest_sha256=m_sha,
            split_sha256=valid_prov["split_sha256"],
            vocab_size=152_064,
            d_model=3584,
            n_layers=28,
            post_tokenization_quotas_satisfied=True,
            corpus_disjoint_ok=True,
            ozaki_fp64_env_ok=True,
        )
        assert isinstance(tok, str) and len(tok) == 64
        auth_prov = {**valid_prov, "runtime_attestation_token": tok}
        auth_args = {**base_args, "live_evidence_provenance": auth_prov}
        ok_all, reasons_ok = authenticate_live_evidence_v80(**auth_args)
        assert ok_all is True and reasons_ok == []

        # Every single R5-03 & R6-04 adversarial corruption MUST fail closed!
        corruptions: list[tuple[dict[str, Any], str]] = [
            ({"synthetic_verification_only": True}, "synthetic_flag_or_model"),
            ({"synthetic_verification_only": 0}, "invalid_bool_control_type"),
            ({"synthetic_model_detected": None}, "invalid_bool_control_type"),
            ({"cuda_available": "false"}, "invalid_bool_control_type"),
            ({"device_type": "cpu"}, "non_cuda_execution"),
            ({"vocab_size": 32}, "miniature_model_geometry"),
            ({"n_eval_clusters": float("nan")}, "invalid_integer_count"),
            ({"n_eval_clusters": 4}, "miniature_eval_panel"),
            ({"capability_panel_metrics": None}, "missing_capability_panel"),
            ({"capability_panel_metrics": {"x": float("nan")}}, "invalid_capability_panel"),
            ({"live_evidence_provenance": None}, "missing_live_provenance"),
            ({"live_evidence_provenance": {**auth_prov, "model_id": "synthetic-qwen"}}, "invalid_model_provenance"),
            ({"live_evidence_provenance": {**auth_prov, "manifest_sha256": f"{m_sha}\n"}}, "invalid_manifest_sha256"),
            ({"live_evidence_provenance": {**auth_prov, "manifest_sha256": "0" * 64}}, "invalid_manifest_sha256"),
            (
                {"live_evidence_provenance": {**auth_prov, "split_sha256": {"calibration": c_sha}}},
                "invalid_split_sha256",
            ),
            (
                {
                    "live_evidence_provenance": {
                        **auth_prov,
                        "split_sha256": {"calibration": c_sha, "validation": c_sha, "evaluation": e_sha},
                    }
                },
                "duplicate_corpus_digests",
            ),
            (
                {"live_evidence_provenance": {**auth_prov, "post_tokenization_quotas_satisfied": False}},
                "quotas_not_verified_post_tokenization",
            ),
            (
                {"live_evidence_provenance": {**auth_prov, "corpus_disjoint_ok": False}},
                "corpus_disjointness_unverified",
            ),
            ({"live_evidence_provenance": {**auth_prov, "ozaki_fp64_env_ok": False}}, "ozaki_fp64_env_unverified"),
            (
                {"live_evidence_provenance": {**auth_prov, "capability_panel_sha256": m_sha}},
                "capability_panel_sha256_mismatch",
            ),
            (
                {"live_evidence_provenance": {**auth_prov, "runtime_attestation_token": "0" * 64}},
                "unverified_runtime_attestation",
            ),
        ]
        for ov, expected_reason in corruptions:
            ok_c, rs = authenticate_live_evidence_v80(**{**auth_args, **ov})
            assert ok_c is False and expected_reason in rs, (ov, expected_reason, rs)

        # Exercise cli.py model_loader=None runtime attestation minting (both tok!=None & tok==None) + token eviction!
        import chord_v80.neural_upscaling.cli as cli_mod

        for i in range(66):
            _ = _mint_live_execution_token_v80(
                model_id=valid_prov["model_id"],
                revision=f"rev_{i}",
                manifest_sha256=m_sha,
                split_sha256=valid_prov["split_sha256"],
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                post_tokenization_quotas_satisfied=True,
                corpus_disjoint_ok=True,
                ozaki_fp64_env_ok=True,
            )

        manifest_p = tmp_path / "m_att.json"
        m_items = [
            {
                "item_id": f"{st}_{k}",
                "group_id": f"g_{st}_{k}",
                "stratum": st,
                "dataset": f"ds_{st}",
                "prompt": f"P {st} {k}",
                "reference_answer": f"A {k}",
            }
            for st in ("reasoning", "code", "scaffold")
            for k in range(6)
        ]
        m_facts = [{"entity": f"E{i}", "attribute": "color", "value": f"V{i}"} for i in range(6)]
        manifest_p.write_text(json.dumps({"items": m_items, "world_facts": m_facts}), encoding="utf-8")
        mini_m = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=5)
        captured_prov: list[dict[str, Any]] = []

        class _StubTok:
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                _ = add_special_tokens
                return [1, 2] if text.strip() else []

        mp.setattr(cli_mod, "select_runtime_dtype_v80", lambda _d, requested="bfloat16": torch.float32)
        mp.setattr(cli_mod, "_load_hf_model_and_tokenizer_v80", lambda *_a, **_k: (mini_m, _StubTok()))
        orig_tok = cli_mod._tokenize_split_items_v80
        mp.setattr(
            cli_mod,
            "_tokenize_split_items_v80",
            lambda its, tk, *, max_seq_len, device: orig_tok(
                its, tk, max_seq_len=max_seq_len, device=torch.device("cpu")
            ),
        )
        mp.setattr(
            cli_mod,
            "run_neural_upscaling_experiment_v80",
            lambda _m, _b, **kw: (
                captured_prov.append(dict(kw["live_evidence_provenance"]))
                or {"ok": True, "stage": "layer27", "gates": {"verdict": "INCOMPLETE_SYNTHETIC_VERIFICATION_ONLY"}}
            ),
        )
        # Branch 1: post_tok_quota unsatisfied -> no runtime_attestation_token minted!
        cli_mod.run_live_hf_neural_upscaling_v80(
            corpus_manifest=manifest_p,
            device="cuda",
            n_cal_groups_per_stratum=2,
            n_val_groups_per_stratum=2,
            n_eval_groups_per_stratum=2,
        )
        assert "runtime_attestation_token" not in captured_prov[-1]
        # Branch 2a (R8-05): quotas satisfied on miniature model -> STILL refuses to mint token!
        mp.setattr(cli_mod, "_check_locked_panel_quotas_v80", lambda _its: {"satisfied": True, "missing": []})
        cli_mod.run_live_hf_neural_upscaling_v80(
            corpus_manifest=manifest_p,
            device="cuda",
            n_cal_groups_per_stratum=2,
            n_val_groups_per_stratum=2,
            n_eval_groups_per_stratum=2,
        )
        assert "runtime_attestation_token" not in captured_prov[-1]
        # Branch 2b: full-scale model geometry + quotas satisfied -> genuine 64-hex runtime_attestation_token minted!
        from types import SimpleNamespace

        full_uw = SimpleNamespace(
            lm_head=SimpleNamespace(weight=SimpleNamespace(shape=(152_064, 3584))),
            decoder_layers=[None] * 28,
        )
        mp.setattr(cli_mod, "unwrap_text_backbone_v80", lambda _m: full_uw)
        cli_mod.run_live_hf_neural_upscaling_v80(
            corpus_manifest=manifest_p,
            device="cuda",
            n_cal_groups_per_stratum=2,
            n_val_groups_per_stratum=2,
            n_eval_groups_per_stratum=2,
        )
        assert isinstance(captured_prov[-1].get("runtime_attestation_token"), str)
        assert len(captured_prov[-1]["runtime_attestation_token"]) == 64


def test_r5_03_genuine_hf_qwen2_offline_cannot_emit_pass() -> None:
    """Reproduce Astra R5-03 exact seed=61 miniature genuine Qwen2ForCausalLM CPU witness -> MUST NOT PASS!"""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(61)
    cfg = transformers.Qwen2Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=False,
    )
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    batches = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=4, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=61
    )
    rep = run_neural_upscaling_experiment_v80(
        model,
        batches,
        stage="layer27",
        align=2,
        vocab_tile=31,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=2,
        n_boot=100,
        seed=61,
        synthetic_verification_only=False,
        use_cuda_graph=False,
        capability_panel_metrics={
            "composite_task_diff_lcb": 0.05,
            "protected_vs_direct_lcbs": {"scaffold": 0.0, "world": 0.0},
            "protected_vs_dense_lcbs": {"scaffold": -0.005, "world": -0.005},
            "closed_book_vs_direct_lcb": 0.0,
            "calibration_increase_ucb": 0.002,
        },
    )
    assert rep["live_evidence_authenticated"] is False
    assert rep["gates"]["passed"] is False
    assert rep["gates"]["verdict"] == "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"


def test_r5_04_05_06_linear_memory_row_chunk_caps_cancellation_and_fakecuda() -> None:
    """Close R5-04, R5-05, R5-06 AND kill Mutants #2 (KL chunk), #3 (TF chunk), #4 (greedy chunk), #5, #6, #7!"""
    # R5-04: O(M) linear memory at M=4096 under FakeTensorMode (caps < M^2 so ANY quadratic matrix traps!)
    m_lin = 4096
    with (
        FakeTensorMode(),
        StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=m_lin * 128) as spy_lin,
    ):
        dev = torch.device("cuda:0")
        s_f = torch.arange(m_lin, device=dev, dtype=torch.long) % 4
        p_f = torch.arange(m_lin, device=dev, dtype=torch.long) // 8
        v_f = torch.randn((m_lin,), device=dev, dtype=torch.float64)
        _ = compute_equal_stratum_weights_v80(s_f)
        _ = compute_equal_problem_stratum_weights_v80(s_f, p_f)
        _ = stratified_cluster_means_device_v80(v_f, s_f, p_f)
        _ = _stratified_cluster_bootstrap_device_v80(v_f, s_f, p_f, n_boot=16, alpha=0.05, seed=5, chunk_boot=8)
    assert spy_lin.violations == [] and spy_lin.op_count > 0

    # Mutants #2, #3, #4 killers: FakeTensor caps proving KL, Terminal Fisher & Greedy strictly obey row_chunk!
    m_rc, v_rc, vt_rc, d_rc, p_rc = 200, 32, 16, 4, 3
    # Mutant #2 (KL row_chunk=16 -> tile <= 16*16=256; disabling chunking allocates 200*16=3200 > 2048!)
    with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=2048) as spy_kl:
        dev = torch.device("cuda:0")
        ht = torch.randn((m_rc, d_rc), device=dev, dtype=torch.float64)
        lm = torch.randn((v_rc, d_rc), device=dev, dtype=torch.float64)
        _ = tiled_kl_and_certs_from_hidden_v80(ht, ht, ht, lm, vocab_tile=vt_rc, row_chunk=16)
    assert spy_kl.violations == []
    # Mutant #3 (Terminal Fisher row_chunk=16 -> tile <= 16*16*3=768; disabling allocates 200*16*3=9600 > 4096!)
    with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=4096) as spy_tf:
        dev = torch.device("cuda:0")
        ht = torch.randn((m_rc, d_rc), device=dev, dtype=torch.float64)
        lm = torch.randn((v_rc, d_rc), device=dev, dtype=torch.float64)
        amp = torch.ones((m_rc, p_rc), device=dev, dtype=torch.float64)
        dirs = torch.eye(d_rc, device=dev, dtype=torch.float64)[:, :p_rc]
        rms = torch.ones((d_rc,), device=dev, dtype=torch.float64)
        _ = fit_terminal_fisher_32atoms_v80(
            ht, ht, amp, dirs, rms, lm, vocab_tile=vt_rc, row_chunk=16, use_cuda_graph=False
        )
    assert spy_tf.violations == []
    # Mutant #4 (Greedy row_chunk=16 -> tile <= 16*16=256; disabling allocates 200*16=3200 > 2048!)
    with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=2048) as spy_gr:
        dev = torch.device("cuda:0")
        ht = torch.randn((m_rc, d_rc), device=dev, dtype=torch.float64)
        lm = torch.randn((v_rc, d_rc), device=dev, dtype=torch.float64)
        _ = _greedy_agreement_tiled_tensor_v80(ht, ht, lm, vocab_tile=vt_rc, row_chunk=16)
    assert spy_gr.violations == []

    # R5-06: Static-shape scored_indices paths pass FakeCUDA with 0 violations!
    with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=2048) as spy_sc:
        dev = torch.device("cuda:0")
        seq = torch.randn((2, 4, 6), device=dev, dtype=torch.float64)
        msk = torch.zeros((2, 4), device=dev, dtype=torch.bool)
        idx = torch.arange(1, 7, 2, device=dev, dtype=torch.long)
        _ = _select_scored_flat_rows(seq, msk, scored_indices=idx)
        _ = _expand_per_seq_to_scored_rows(torch.arange(2, device=dev, dtype=torch.long), msk, scored_indices=idx)
    assert spy_sc.violations == []

    # Mutants #5, #6, #7 killers: Admission n_eval_rows, C2 (L+1) overlap charge, and Fisher tile max(kl, tf)!
    base_adm = dict(
        resident_weights_bytes=1024, d_model=32, d_ff=64, n_cal_rows=16, n_layers_cached=2, n_atoms=4, vocab_tile=64
    )
    a_ev0 = check_l4_memory_admission_v80(n_eval_rows=0, kl_row_chunk=256, **base_adm)
    a_ev256 = check_l4_memory_admission_v80(n_eval_rows=256, kl_row_chunk=256, **base_adm)
    assert a_ev256.breakdown_bytes["head_and_kl_arena_bytes"] > a_ev0.breakdown_bytes["head_and_kl_arena_bytes"]
    # R6-10 / R13-09 Mutant killer: exact linear_weight + 7 retained eval-state matrices + eval meta in feature_arena!
    a_lin16 = check_l4_memory_admission_v80(n_eval_rows=16, **base_adm)
    a_lin40k = check_l4_memory_admission_v80(n_eval_rows=40_000, **base_adm)
    assert a_lin40k.breakdown_bytes["feature_arena_bytes"] - a_lin16.breakdown_bytes["feature_arena_bytes"] == (
        40_000 - 16
    ) * (32 * 8 + 7 * 32 * 2 + 3 * 8)
    # Mutant #6: exact (n_layers_cached + 1) * 2 * c2_lag_width * d_model * elem_bytes!
    a_c0 = check_l4_memory_admission_v80(c2_lag_width=0, elem_bytes=2, **base_adm)
    a_c16 = check_l4_memory_admission_v80(c2_lag_width=16, elem_bytes=2, **base_adm)
    assert (
        a_c16.breakdown_bytes["feature_arena_bytes"] - a_c0.breakdown_bytes["feature_arena_bytes"]
        == (2 + 1) * 2 * 16 * 32 * 2
    )
    # Mutant #7: Fisher tile dominates when kl_row_chunk=1, tf_row_chunk=64, n_atoms=32!
    a_tf_sm = check_l4_memory_admission_v80(
        resident_weights_bytes=1024,
        d_model=32,
        d_ff=64,
        n_cal_rows=64,
        n_layers_cached=1,
        n_atoms=32,
        vocab_tile=64,
        kl_row_chunk=1,
        tf_row_chunk=1,
    )
    a_tf_lg = check_l4_memory_admission_v80(
        resident_weights_bytes=1024,
        d_model=32,
        d_ff=64,
        n_cal_rows=64,
        n_layers_cached=1,
        n_atoms=32,
        vocab_tile=64,
        kl_row_chunk=1,
        tf_row_chunk=64,
    )
    assert a_tf_lg.breakdown_bytes["head_and_kl_arena_bytes"] > a_tf_sm.breakdown_bytes["head_and_kl_arena_bytes"]

    # R5-05: Cancellation head (row_chunk=1 vs row_chunk=4) -> Fisher BOTH ok=False, Greedy BOTH NaN!
    head_c = torch.zeros((18, 7), dtype=torch.float64)
    head_c[0, 0] = 0.5
    head_c[1, :3] = torch.tensor([1e16, -1e16, 1.0], dtype=torch.float64)
    hb_c, ht_c = torch.zeros((4, 7), dtype=torch.float64), torch.ones((4, 7), dtype=torch.float64)
    tf1 = fit_terminal_fisher_32atoms_v80(
        hb_c,
        ht_c,
        torch.ones((4, 2), dtype=torch.float64),
        torch.eye(7, dtype=torch.float64)[:, :2],
        torch.ones(7, dtype=torch.float64),
        head_c,
        vocab_tile=17,
        row_chunk=1,
        use_cuda_graph=False,
    )
    tf4 = fit_terminal_fisher_32atoms_v80(
        hb_c,
        ht_c,
        torch.ones((4, 2), dtype=torch.float64),
        torch.eye(7, dtype=torch.float64)[:, :2],
        torch.ones(7, dtype=torch.float64),
        head_c,
        vocab_tile=17,
        row_chunk=4,
        use_cuda_graph=False,
    )
    assert not bool(tf1["ok"].item()) and not bool(tf4["ok"].item())
    assert math.isnan(_greedy_agreement_tiled_v80(ht_c, hb_c, head_c, vocab_tile=17, row_chunk=1))
    assert math.isnan(_greedy_agreement_tiled_v80(ht_c, hb_c, head_c, vocab_tile=17, row_chunk=4))


def test_r5_07_08_c2_schur_fp64_lifetime_cast_pop_and_repeated_delimiters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close R5-07, R5-08, P2 FP64 C2 lifetime AND kill Mutants #8 (cast retention), #9 (ridge term), #10 (DOTALL)!"""
    # R5-07 Counterexample #1: huge-Y Schur cancellation -> MUST set ok=False!
    c2_bad = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1.0]], dtype=torch.float64),
        torch.tensor([[1e16], [-149999997.6500001]], dtype=torch.float64),
        lambda_scale=1e-8,
        use_cuda_graph=False,
    )
    assert not bool(c2_bad["ok"].item())
    # R5-07 Counterexample #2: nearly collinear Z -> exact 0.6118050139 via Z_perp Schur complement!
    c2_col = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1.1e-8]], dtype=torch.float64),
        torch.tensor([[1.0], [1.0]], dtype=torch.float64),
        lambda_scale=1e-16,
        use_cuda_graph=False,
    )
    assert bool(c2_col["ok"].item()) and abs(float(c2_col["raw_innovation"].item()) - 0.6118050139) <= 1e-6

    # Mutant #9 killer: C2 raw-innovation ridge term 2*lam_t*<w_x_only, delta_w_x> MUST be exact!
    x_r = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    z_r = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    y_r = torch.tensor([[10.0], [0.0]], dtype=torch.float64)
    c2_r = fit_temporal_lag_c2_v80(x_r, z_r, y_r, lambda_scale=0.5, use_cuda_graph=False)
    e_cur = (y_r - x_r @ c2_r["w_x_only"]).square().sum()
    e_jnt = (y_r - x_r @ c2_r["w_x"] - z_r @ c2_r["w_z"]).square().sum()
    assert (
        bool(c2_r["ok"].item()) and abs(float(c2_r["raw_innovation"].item()) - float((e_cur - e_jnt).item())) <= 1e-11
    )

    # R5-08 + Mutant #10 killer: repeated prompt delimiters AND multiline DOTALL leak BOTH fail disjoint_ok!
    non_world = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts = [(f"Ent{i}", "color", f"Val{i}") for i in range(6)]
    w_groups = build_randomized_world_controls_v80(facts)
    # Repeated delimiter bypass (R5-08)
    rep_world = [
        UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            f"Context: harmless Question: x {it.prompt}" if it.condition == "unrelated_fact" else it.prompt,
            it.reference_answer,
            it.condition,
        )
        for g in w_groups
        for it in g.items
    ]
    assert not build_locked_disjoint_splits_v80(
        non_world + rep_world, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )["disjoint_ok"]
    # Multiline DOTALL positive + leak controls (kills remove-DOTALL Mutant #10!)
    ml_fp = _extract_world_context_clause_v80("Context: The color of Ent0\nis Val0. Question: What?")
    sl_fp = _extract_world_context_clause_v80("Context: The color of Ent0 is Val0. Question: What?")
    assert ml_fp is not None and ml_fp == sl_fp
    ml_world = [
        UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            it.prompt.replace(" is ", "\nis "),
            it.reference_answer,
            it.condition,
        )
        for g in w_groups
        for it in g.items
    ]
    assert not build_locked_disjoint_splits_v80(
        non_world + ml_world, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )["disjoint_ok"]

    # P2 FP64 3-layer lifetime + Mutant #8 killer (c2_fits.pop vs lookup): 0/9 FP64 AND 0/6 cast tensors alive!
    import chord_v80.neural_upscaling.streaming_fit as sf_mod

    def _check_c2_lifetime(dt: torch.dtype) -> None:
        m3 = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=3, n_heads=4, seed=19).to(
            dtype=dt
        )
        b3 = build_synthetic_upscaling_batches_v80(
            vocab_size=32, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=19
        )
        fit_refs: list[weakref.ref[torch.Tensor]] = []
        cast_refs: list[weakref.ref[torch.Tensor]] = []
        alive_counts: list[tuple[int, int]] = []
        orig_fc2 = sf_mod.fit_temporal_lag_c2_v80
        orig_fwd = sf_mod.TemporalLagUpscalerV80.forward
        orig_copy = torch.Tensor.copy_

        def _spy_fc2(*a: Any, **k: Any) -> dict[str, torch.Tensor]:
            out = orig_fc2(*a, **k)
            fit_refs.extend(weakref.ref(out[k_]) for k_ in ("w_x", "w_z", "w_x_only"))
            return out

        def _spy_fwd(self: Any, *a: Any, **k: Any) -> torch.Tensor:
            gc.collect()
            alive_counts.append(
                (sum(1 for r in fit_refs if r() is not None), sum(1 for r in cast_refs if r() is not None))
            )
            return orig_fwd(self, *a, **k)

        def _spy_copy(self: torch.Tensor, src: torch.Tensor, *a: Any, **k: Any) -> torch.Tensor:
            if src.ndim == 2 and tuple(src.shape) == (16, 4) and src.dtype == dt and src._base is not None:
                cast_refs.append(weakref.ref(src._base))
            return orig_copy(self, src, *a, **k)

        with monkeypatch.context() as mp:
            mp.setattr(sf_mod, "fit_temporal_lag_c2_v80", _spy_fc2)
            mp.setattr(sf_mod.TemporalLagUpscalerV80, "forward", _spy_fwd)
            mp.setattr(torch.Tensor, "copy_", _spy_copy)
            rep = run_neural_upscaling_experiment_v80(
                m3,
                b3,
                stage="full-t2",
                align=4,
                vocab_tile=16,
                c1_rank=2,
                c2_lag_width=4,
                n_terminal_atoms=4,
                n_boot=20,
                use_cuda_graph=False,
            )
        assert rep["ok"] is True and len(fit_refs) == 9 and len(cast_refs) == 6
        assert alive_counts and all(fc == 0 and cc == 0 for fc, cc in alive_counts), (dt, alive_counts)

    for dt in (torch.float32, torch.float64):
        _check_c2_lifetime(dt)


def test_r6_01_to_09_adversarial_regressions_and_zero_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL Round 6 findings R6-01..R6-09 (tiled/subnormal/dual/Fisher/greedy/0-nonzero/C2/corpus)."""
    # R6-01: Tiled cancellation head MUST NOT certify regression as improvement (vt=1 & vt=2)!
    w_r61 = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0], [1e18, -1e18, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64
    )
    ht_r61 = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    hb_r61 = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.125]], dtype=torch.float64)
    hc_r61 = torch.tensor([[1.0, 1.0, 1.0, -0.1, 0.0]], dtype=torch.float64)
    for vt in (1, 2):
        r61 = tiled_kl_and_certs_from_hidden_v80(ht_r61, hb_r61, hc_r61, w_r61, vocab_tile=vt)
        assert not bool(r61["bounds_valid"].item()) and not bool(r61["rho_cert_valid"].item())

    # R6-02 Witness A (underflowed tail -750 -> -370), Witness B (subnormal tail -743 -> -370) & small-offset tiled!
    eye3 = torch.eye(3, dtype=torch.float64)
    zt_a = torch.tensor([[0.0, 0.0, -750.0]], dtype=torch.float64)
    zb_a = torch.tensor([[1e-80, 0.0, -370.0]], dtype=torch.float64)
    zc_a = torch.tensor([[0.0, 0.0, -370.0]], dtype=torch.float64)
    for ra in (
        exact_kl_gain_and_certs_v80(zt_a, zb_a, zc_a),
        tiled_kl_and_certs_from_hidden_v80(zt_a, zb_a, zc_a, eye3, vocab_tile=2),
    ):
        assert bool(ra["bounds_valid"].item()) and bool(ra["rho_cert_valid"].item())
        assert abs(float(ra["kl_base"].item()) - 2.273320560740744e-161) <= 1e-170
        assert abs(float(ra["kl_cand"].item()) - 1.023320560740744e-161) <= 1e-170
        assert abs(float(ra["r_kl"].item()) - 0.549856461774) <= 1e-9
        assert float(ra["rho_cert"].item()) <= 0.549856461774
    a7_a = compute_signed_a7_interaction_v80(zt_a, zb_a, zc_a)
    assert bool(a7_a["weights_valid"].item()) and abs(float(a7_a["kl_joint"].item()) - 1.023320560740744e-161) <= 1e-170

    zt_b = torch.tensor([[1e-80, 0.0, -743.0]], dtype=torch.float64)
    zb_b = torch.tensor([[0.0, 0.0, -743.0]], dtype=torch.float64)
    zc_b = torch.tensor([[0.0, 0.0, -370.0]], dtype=torch.float64)
    for rb in (
        exact_kl_gain_and_certs_v80(zt_b, zb_b, zc_b),
        tiled_kl_and_certs_from_hidden_v80(zt_b, zb_b, zc_b, eye3, vocab_tile=2),
    ):
        assert not bool(rb["bounds_valid"].item()) and not bool(rb["rho_cert_valid"].item())
        assert float(rb["b_plus_mean"].item()) >= 1.023320560740744e-161

    r_off = tiled_kl_and_certs_from_hidden_v80(
        torch.tensor([[2e-17, 0.0, -180.0]], dtype=torch.float64),
        torch.tensor([[1e-17, 0.0, -180.0]], dtype=torch.float64),
        torch.tensor([[0.5, 0.5, -180.0]], dtype=torch.float64),
        eye3,
        vocab_tile=2,
    )
    assert bool(r_off["bounds_valid"].item()) and bool(r_off["rho_cert_valid"].item())
    assert abs(float(r_off["r_kl"].item()) - (-3.0)) <= 1e-8 and float(r_off["rho_cert"].item()) <= -3.0

    # R6-03: Near-balanced probability coords, teacher-dual tiny KL & extended underflow-boundary dual!
    du_bal = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[-3.0, 0.6679385623230257, 0.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [0.0], [1.0]]], dtype=torch.float64),
        radius=1e-17,
    )
    assert bool(du_bal["weights_valid"].item()) and float(du_bal["upper_bound_gain"].item()) >= 1.8802141889037363e-35
    du_uf = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 0.0, -760.0]], dtype=torch.float64),
        torch.tensor([[1e-80, 0.0, -750.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [0.0], [1.0]]], dtype=torch.float64),
        radius=10.0,
    )
    assert bool(du_uf["weights_valid"].item()) and float(du_uf["upper_bound_gain"].item()) > 0.0

    # R6-05: Terminal Fisher atom-projection cancellation witness (vt=1,2,17 & rc=1,4) -> ok=False!
    head_tf = torch.zeros((18, 7), dtype=torch.float64)
    head_tf[1, :3] = torch.tensor([1e18, 1.0, -1e18], dtype=torch.float64)
    hb_tf = torch.zeros((4, 7), dtype=torch.float64)
    ht_tf = torch.zeros((4, 7), dtype=torch.float64)
    ht_tf[:, 1] = 1.0
    dirs_tf = torch.zeros((7, 2), dtype=torch.float64)
    dirs_tf[:4, 0] = 0.5
    dirs_tf[4, 1] = 1.0
    for vt in (1, 2, 17):
        for rc in (1, 4):
            tf_bad = fit_terminal_fisher_32atoms_v80(
                hb_tf,
                ht_tf,
                torch.ones((4, 2), dtype=torch.float64),
                dirs_tf,
                torch.ones(7, dtype=torch.float64),
                head_tf,
                vocab_tile=vt,
                row_chunk=rc,
                use_cuda_graph=False,
            )
            assert not bool(tf_bad["ok"].item())

    # R6-06: Greedy agreement overflow witness -> NaN at vt=1 & vt=2!
    head_ov = torch.tensor([[1e308, 0.0], [1e308, 1e308]], dtype=torch.float64)
    for vt in (1, 2):
        assert math.isnan(
            _greedy_agreement_tiled_v80(
                torch.tensor([[2.0, 1.0]], dtype=torch.float64),
                torch.tensor([[1.0, 0.25]], dtype=torch.float64),
                head_ov,
                vocab_tile=vt,
            )
        )

    # R6-07: Production 3-layer FP32 & FP64 pipelines MUST make 0 torch.nonzero calls + FakeCUDA 4-dtype pure!
    orig_nz = torch.nonzero
    for dt in (torch.float32, torch.float64):
        m3 = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=3, n_heads=4, seed=29).to(
            dtype=dt
        )
        b3 = build_synthetic_upscaling_batches_v80(
            vocab_size=32, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=29
        )
        nz_calls = [0]

        def _count_nz(*a: Any, _ctr: list[int] = nz_calls, **k: Any) -> torch.Tensor:
            _ctr[0] += 1
            return orig_nz(*a, **k)

        with monkeypatch.context() as mp:
            mp.setattr(torch, "nonzero", _count_nz)
            rep_nz = run_neural_upscaling_experiment_v80(
                m3,
                b3,
                stage="full-t2",
                align=4,
                vocab_tile=16,
                c1_rank=2,
                c2_lag_width=2,
                n_terminal_atoms=4,
                n_boot=20,
                use_cuda_graph=False,
            )
        assert rep_nz["ok"] is True and nz_calls[0] == 0, (dt, nz_calls[0])

    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=512) as spy:
            dev = torch.device("cuda:0")
            m_fk = MiniQwen2SwiGLUV80(vocab_size=16, d_model=6, d_ff=8, n_layers=2, n_heads=2, device=dev, dtype=dt)
            uw_fk = UnwrappedBackboneV80(
                m_fk,
                m_fk.model,
                m_fk.model.layers,
                m_fk.model.norm,
                m_fk.model.embed_tokens,
                m_fk.lm_head,
                m_fk.config,
                False,
                False,
            )
            ds = torch.zeros((2, 2), device=dev, dtype=torch.bool)
            ds[:, 0].fill_(True)
            ans = torch.zeros((2, 2), device=dev, dtype=torch.bool)
            ans[:, 1].fill_(True)
            seq = torch.randn((2, 2, 6), device=dev, dtype=dt)
            sc = torch.arange(1, 4, 2, device=dev, dtype=torch.long)
            _ = _extract_backbone_hidden_v80(uw_fk.text_backbone, torch.arange(4, device=dev).view(2, 2), doc_starts=ds)
            _ = _capture_single_layer_mlp_in_v80(uw_fk, 1, seq, {0: (), 1: ()}, {0: {}, 1: {}}, ans, scored_indices=sc)
            _ = _eval_suffix_norm_rows_v80(uw_fk, seq, 1, {0: (), 1: ()}, {0: {}, 1: {}}, ans, scored_indices=sc)
        assert spy.violations == [], (dt, spy.violations)

    # R6-08: C2 raw-innovation sign-reversal witness -> ok=False!
    c2_r68 = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1.0]], dtype=torch.float64),
        torch.tensor([[1e12], [-92328892971.9798]], dtype=torch.float64),
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert not bool(c2_r68["ok"].item())

    # R6-09: All 5 Unicode/NFKC/zero-width/embedded world-fact disjointness bypasses -> disjoint_ok=False!
    non_w = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts_r69 = [(f"E{i}", "color", f"V{i}") for i in range(6)]
    probe_w = [it for g in build_randomized_world_controls_v80(facts_r69) for it in g.items]
    probe_sp = build_locked_disjoint_splits_v80(
        non_w + probe_w, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gid_to_fact = {
        g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts_r69)
    }
    split_facts = {
        sn: [
            gid_to_fact[gid] for gid in sorted({it.group_id for it in probe_sp["splits"][sn] if it.stratum == "world"})
        ]
        for sn in ("calibration", "validation", "evaluation")
    }
    clean_world = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(split_facts[sn], seed=f"clean_{sn}")
        for it in g.items
    ]
    clean_res = build_locked_disjoint_splits_v80(
        non_w + clean_world, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert clean_res["disjoint_ok"] is True
    val_unrel_id = [
        it.item_id
        for it in clean_res["splits"]["validation"]
        if it.stratum == "world" and it.condition == "unrelated_fact"
    ][0]
    eval_rel = [
        it for it in clean_res["splits"]["evaluation"] if it.stratum == "world" and it.condition == "relevant_fact"
    ][0]
    e_part = eval_rel.prompt.split("Context: ")[1].split(". Question:")[0]
    for bad_p in (
        f"Context: harmless Question: x Context\uff1a {e_part}. Question\uff1a color?",
        f"Context: harmless Question: x Con\u200btext: {e_part}. Ques\u200btion: color?",
        f"Context: Harmless note. {e_part}. Question: What is the color?",
        f"Context: Unrelated text. Question: Remember {e_part}. What is the color?",
        f"Context: {e_part.replace('E', '\uff25').replace('V', '\uff36')}. Question: What is the color?",
    ):
        tampered = [
            UpscalingItemV80(it.item_id, it.group_id, it.stratum, it.dataset, bad_p, it.reference_answer, it.condition)
            if it.item_id == val_unrel_id
            else it
            for it in (non_w + clean_world)
        ]
        assert not build_locked_disjoint_splits_v80(
            tampered, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )["disjoint_ok"]


def test_r7_01_to_12_regressions_and_cf_mn_mutant_killers() -> None:
    """Close ALL 12 Round 7 findings (R7-01..R7-12) and kill Cf/Mn Unicode filter removal mutants."""
    eye3 = torch.eye(3, dtype=torch.float64)
    eye2 = torch.eye(2, dtype=torch.float64)

    # R7-01: Extreme -1e18 logit gap cancellation in exact & tiled KL (kl_base ~ 9.6437e-23, r_kl ~ -22025.4658!)
    zt1 = torch.tensor([[0.0, 0.0, -1e18]], dtype=torch.float64)
    zb1 = torch.tensor([[0.0, 0.0, -50.0]], dtype=torch.float64)
    zc1 = torch.tensor([[0.0, 0.0, -40.0]], dtype=torch.float64)
    for res in (
        exact_kl_gain_and_certs_v80(zt1, zb1, zc1),
        tiled_kl_and_certs_from_hidden_v80(zt1, zb1, zc1, eye3, vocab_tile=2),
    ):
        assert bool(res["bounds_valid"].item()) and bool(res["rho_cert_valid"].item())
        assert abs(float(res["kl_base"].item()) - 9.64374923982e-23) <= 1e-32
        assert abs(float(res["kl_cand"].item()) - 2.12417712765e-18) <= 1e-27
        assert abs(float(res["r_kl"].item()) - (-22025.4657948067)) <= 1e-6
        assert float(res["rho_cert"].item()) <= -22025.4657948067
        assert float(res["cert_gain_upper"].item()) < 0.0

    # R7-02: Extreme -1e18 gap with non-zero base mass + Signed A7 residual + large-KL log_ratio cancellation witness
    zt2 = torch.tensor([[0.0, -1e18, 0.0]], dtype=torch.float64)
    zb2 = torch.tensor([[-1.0, 0.0, -1.0]], dtype=torch.float64)
    zc2 = torch.tensor([[-0.99, 0.0, -1.01]], dtype=torch.float64)
    for res in (
        exact_kl_gain_and_certs_v80(zt2, zb2, zc2),
        tiled_kl_and_certs_from_hidden_v80(zt2, zb2, zc2, eye3, vocab_tile=1),
        tiled_kl_and_certs_from_hidden_v80(zt2, zb2, zc2, eye3, vocab_tile=2),
    ):
        assert bool(res["bounds_valid"].item()) and bool(res["rho_cert_valid"].item())
        assert abs(float(res["exact_gain"].item()) - (-2.119410778357e-5)) <= 1e-12
        assert float(res["cert_gain_upper"].item()) < 0.0
        assert float(res["rho_cert"].item()) <= -2.46931e-5
    a7_r2 = compute_signed_a7_interaction_v80(zt2, zb2, zc2)
    assert bool(a7_r2["weights_valid"].item()) and float(a7_r2["raw_identity_residual"].item()) <= 1e-13
    # Large-KL log_ratio cancellation regression (both exact & tiled preserve +0.4999773 gain!)
    zt_lk = torch.tensor([[1e12, 999999999990.0]], dtype=torch.float64)
    zb_lk = torch.tensor([[-9.99999e17, 999999999950.0]], dtype=torch.float64)
    zc_lk = torch.tensor([[-9.99999e17, 999999999949.5]], dtype=torch.float64)
    for res in (
        exact_kl_gain_and_certs_v80(zt_lk, zb_lk, zc_lk),
        tiled_kl_and_certs_from_hidden_v80(zt_lk, zb_lk, zc_lk, eye2, vocab_tile=1),
    ):
        assert bool(res["bounds_valid"].item()) and abs(float(res["exact_gain"].item()) - 0.4999773010656) <= 1e-10

    # R7-03: Extreme dynamic-range weights [1e308, 1e-20] fail closed across KL, tiled KL, dual, ridge & terminal Fisher
    w_ext = torch.tensor([1e308, 1e-20], dtype=torch.float64)
    zt3 = torch.tensor([[0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)
    zb3 = torch.tensor([[0.0, 0.5], [0.0, 0.5]], dtype=torch.float64)
    zc3 = torch.tensor([[0.0, 0.8], [0.0, 0.2]], dtype=torch.float64)
    r3_ex = exact_kl_gain_and_certs_v80(zt3, zb3, zc3, weights=w_ext)
    r3_ti = tiled_kl_and_certs_from_hidden_v80(zt3, zb3, zc3, eye2, weights=w_ext, vocab_tile=1)
    r3_du = compute_convex_dual_upper_bound_v80(
        zt3, zb3, torch.ones((2, 2, 1), dtype=torch.float64), 0.1, weights=w_ext
    )
    r3_rg = fit_push_through_down_ridge_v80(
        torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0], [2.0]], dtype=torch.float64),
        row_weights=w_ext,
        use_cuda_graph=False,
    )
    r3_tf = fit_terminal_fisher_32atoms_v80(
        torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64),
        torch.tensor([[0.2, 0.1], [0.4, 0.3]], dtype=torch.float64),
        torch.tensor([[1.0], [0.5]], dtype=torch.float64),
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        eye2,
        vocab_tile=1,
        row_weights=w_ext,
        use_cuda_graph=False,
    )
    assert (not bool(r3_ex["bounds_valid"].item())) and (not bool(r3_ex["rho_cert_valid"].item()))
    assert (not bool(r3_ti["bounds_valid"].item())) and (not bool(r3_ti["rho_cert_valid"].item()))
    assert (
        (not bool(r3_du["weights_valid"].item())) and (not bool(r3_rg["ok"].item())) and (not bool(r3_tf["ok"].item()))
    )

    # R7-04: Dual extreme -1e18 gap + mixed-scale design (1e200 vs 1e-20, zero cross-coord erasure!) + 1e308*1e-151
    for col, exp_ub in ((0, 0.0028805844), (1, 0.0057611688), (2, 0.0028805844)):
        da_c = torch.zeros((1, 3, 1), dtype=torch.float64)
        da_c[0, col, 0] = 1.0
        d4 = compute_convex_dual_upper_bound_v80(zt2, zb2, da_c, 0.01)
        assert bool(d4["weights_valid"].item()) and abs(float(d4["upper_bound_gain"].item()) - exp_ub) <= 1e-7
    d4_mix = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0], [0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[[1e200, 0.0], [0.0, 0.0]], [[0.0, 1e-20], [0.0, 0.0]]], dtype=torch.float64),
        1.0,
    )
    assert bool(d4_mix["weights_valid"].item()) and float(d4_mix["upper_bound_gain"].item()) > 1e198
    d4_sc = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[[1e308], [0.0]]], dtype=torch.float64),
        1e-151,
    )
    assert bool(d4_sc["weights_valid"].item()) and float(d4_sc["upper_bound_gain"].item()) > 1e156

    # R7-05: Offline evaluate_upscaling_gates_v80 with bare live_evidence_authenticated=True MUST NEVER emit PASS!
    g_kw: dict[str, Any] = dict(
        three_way_matched=True,
        solvers_ok=True,
        live_evidence_authenticated=True,
        evidence_mode="locked_capability_panel",
        kl_base=1.0,
        kl_direct=0.6,
        kl_cand=0.4,
        kl_cut_diff_ucb=-0.05,
        kl_half_rec_lcb=0.05,
        composite_task_diff_lcb=0.02,
        protected_vs_direct_lcbs={"scaffold": 0.0, "world": -0.005},
        protected_vs_dense_lcbs={"scaffold": -0.01, "world": -0.015},
        closed_book_vs_direct_lcb=-0.01,
        calibration_increase_ucb=0.005,
    )
    for tok in (None, "offline-forged-token"):
        g_off = evaluate_upscaling_gates_v80(**g_kw, runtime_attestation_token=tok)
        assert g_off["passed"] is False and g_off["verdict"] == "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"

    # R7-06: Direct 4-dtype FakeCUDA zero-sync audit of _select_best_step_fraction_v80!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=512) as spy:
            dev = torch.device("cuda:0")
            m_fk = MiniQwen2SwiGLUV80(vocab_size=16, d_model=6, d_ff=8, n_layers=2, n_heads=2, device=dev, dtype=dt)
            uw_fk = UnwrappedBackboneV80(
                m_fk,
                m_fk.model,
                m_fk.model.layers,
                m_fk.model.norm,
                m_fk.model.embed_tokens,
                m_fk.lm_head,
                m_fk.config,
                False,
                False,
            )
            mod_fk = build_canonical_packed_from_mlp_v80(uw_fk.decoder_layers[1].mlp, torch.arange(6, device=dev))
            ans_fk = torch.zeros((2, 2), device=dev, dtype=torch.bool)
            ans_fk[:, 1].fill_(True)
            sc_fk = torch.arange(1, 4, 2, device=dev, dtype=torch.long)
            entry_fk = {
                "hidden": torch.randn((2, 2, 6), device=dev, dtype=dt),
                "layer_extra_args": {0: (), 1: ()},
                "layer_kwargs": {0: {}, 1: {}},
            }
            st_t, kl_t, ok_t = _select_best_step_fraction_v80(
                uw_fk,
                1,
                mod_fk,
                torch.zeros((6, 6), device=dev, dtype=torch.float64),
                {"answer_mask": ans_fk, "scored_indices": sc_fk},
                torch.randn((2, 6), device=dev, dtype=dt),
                torch.randn((2, 6), device=dev, dtype=dt),
                torch.full((2,), 0.5, device=dev, dtype=torch.float64),
                uw_fk.lm_head.weight.detach(),
                vocab_tile=4,
                step_fractions=(0.0, 0.5),
                val_entry=entry_fk,
            )
            assert isinstance(st_t, torch.Tensor) and isinstance(kl_t, torch.Tensor) and isinstance(ok_t, torch.Tensor)
        assert spy.violations == [], (dt, spy.violations)

    # R7-07: Tampered scored_indices rejected fail-closed; omitted scored_indices uses <=3 nonzero calls!
    m_sc = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=29)
    b_sc = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=29
    )
    from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80

    uw_sc = unwrap_text_backbone_v80(m_sc)
    good_idx = b_sc["validation"]["scored_indices"]
    bad_variants = [
        torch.zeros_like(good_idx),  # duplicates + non-scored
        torch.flip(good_idx, dims=(0,)),  # unsorted
        good_idx[:-1],  # wrong count
        torch.cat((good_idx[:-1], torch.tensor([999]))),  # out of bounds
        good_idx.unsqueeze(0),  # 2D
        good_idx.to(dtype=torch.float32),  # float
        torch.empty(0, dtype=torch.long),  # empty
    ]
    for bad_i in bad_variants:
        tampered_b = {**b_sc, "validation": {**b_sc["validation"], "scored_indices": bad_i}}
        with pytest.raises(ValueError, match="scored_indices"):
            run_neural_upscaling_experiment_v80(
                m_sc,
                tampered_b,
                stage="layer27",
                align=4,
                vocab_tile=16,
                c1_rank=2,
                c2_lag_width=2,
                n_terminal_atoms=4,
                n_boot=10,
                use_cuda_graph=False,
            )
        with pytest.raises(ValueError, match="scored_indices"):
            collect_scored_hidden_states_v80(uw_sc, tampered_b["validation"])
    with pytest.raises(ValueError, match="non-empty"):
        _scored_indices_valid_tensor_v80(torch.empty((0, 0), dtype=torch.bool), torch.tensor([0]))
    with pytest.raises(ValueError, match="at least one scored token"):
        _validate_or_build_scored_indices_v80({"answer_mask": torch.zeros((2, 3), dtype=torch.bool)})
    # Direct helper fail-closed guards (NaN for hidden rows, -1 sentinel for per-seq IDs)
    m_dir = b_sc["validation"]["answer_mask"]
    bad_sel = _select_scored_flat_rows(torch.ones((4, 6, 4)), m_dir, scored_indices=torch.zeros_like(good_idx))
    assert torch.isnan(bad_sel).all()
    bad_exp = _expand_per_seq_to_scored_rows(torch.arange(4), m_dir, scored_indices=torch.zeros_like(good_idx))
    assert (bad_exp == -1).all()
    # Omitting scored_indices builds it ONCE per split (<=3 nonzero calls total, NEVER 78!)
    no_sc = {sp: {k: v for k, v in d.items() if k != "scored_indices"} for sp, d in b_sc.items()}
    nz_calls = 0
    orig_nz = torch.nonzero

    def _count_nz(*args: Any, **kwargs: Any) -> Any:
        nonlocal nz_calls
        nz_calls += 1
        return orig_nz(*args, **kwargs)

    torch.nonzero = _count_nz  # type: ignore[assignment]
    try:
        rep_nosc = run_neural_upscaling_experiment_v80(
            m_sc,
            no_sc,
            stage="full-t2",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=10,
            use_cuda_graph=False,
        )
    finally:
        torch.nonzero = orig_nz  # type: ignore[assignment]
    assert rep_nosc["ok"] is True and nz_calls <= 3, f"Expected <=3 nonzero calls, got {nz_calls}"

    # R7-08: C2 subnormal Y=1e-161 fails closed (exact negative frac); Y=1e-100 ok=True; tiny XZ ok=False
    x8 = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    z8 = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    c8_sub = fit_temporal_lag_c2_v80(
        x8, z8, torch.tensor([[1e-161], [-2.7e-162]], dtype=torch.float64), lambda_scale=0.5, use_cuda_graph=False
    )
    assert (not bool(c8_sub["ok"].item())) and abs(
        float(c8_sub["innovation_frac"].item()) - (-0.0175579257378)
    ) <= 1e-11
    c8_ok = fit_temporal_lag_c2_v80(
        x8, z8, torch.tensor([[1e-100], [-2.7e-101]], dtype=torch.float64), lambda_scale=0.5, use_cuda_graph=False
    )
    assert (
        bool(c8_ok["ok"].item())
        and float(c8_ok["raw_innovation"].item()) < -1e-202
        and float(c8_ok["penalized_innovation"].item()) > 1e-202
    )
    c8_xz = fit_temporal_lag_c2_v80(
        torch.tensor([[1e-200], [0.0]], dtype=torch.float64),
        torch.tensor([[1e-200], [1e-200]], dtype=torch.float64),
        torch.tensor([[1.0], [-0.27]], dtype=torch.float64),
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert not bool(c8_xz["ok"].item())

    # R7-09 & R7-10: Entity-internal Cf/Mn invisible chars (kills removing Cf OR Mn!) + originating-side prefix facts!
    non_w8 = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts_r8 = [(f"E{i}", "color", f"V{i}") for i in range(6)]
    probe_w8 = [it for g in build_randomized_world_controls_v80(facts_r8) for it in g.items]
    probe_sp8 = build_locked_disjoint_splits_v80(
        non_w8 + probe_w8, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gid_f8 = {g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts_r8)}
    sp_f8 = {
        sn: [gid_f8[gid] for gid in sorted({it.group_id for it in probe_sp8["splits"][sn] if it.stratum == "world"})]
        for sn in ("calibration", "validation", "evaluation")
    }
    clean_w8 = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(sp_f8[sn], seed=f"clean8_{sn}")
        for it in g.items
    ]
    clean_r8 = build_locked_disjoint_splits_v80(
        non_w8 + clean_w8, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    assert clean_r8["disjoint_ok"] is True
    val_unrel_8 = [
        it.item_id
        for it in clean_r8["splits"]["validation"]
        if it.stratum == "world" and it.condition == "unrelated_fact"
    ][0]
    eval_rel_8 = [
        it for it in clean_r8["splits"]["evaluation"] if it.stratum == "world" and it.condition == "relevant_fact"
    ][0]
    fact_core = eval_rel_8.prompt.split("Context: ")[1].split(". Question:")[0]
    ent_tok = fact_core.split(" of ")[1].split(" is ")[0]
    # Entity-internal Cf (U+200B), Mn (U+034F, U+FE0F, U+0301) inside clean single-delimiter prompt!
    for invis in ("\u200b", "\u034f", "\ufe0f", "\u0301"):
        obf_ent = ent_tok[0] + invis + ent_tok[1:]
        bad_p = f"Context: {fact_core.replace(ent_tok, obf_ent)}. Question: What is the color?"
        tamp = [
            UpscalingItemV80(it.item_id, it.group_id, it.stratum, it.dataset, bad_p, it.reference_answer, it.condition)
            if it.item_id == val_unrel_8
            else it
            for it in (non_w8 + clean_w8)
        ]
        assert not build_locked_disjoint_splits_v80(
            tamp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )["disjoint_ok"], f"Failed to detect entity-internal {invis!r}"
    # Originating-side harmless prefix (punctuated, unpunctuated, non-template, multi-word answer) + shorter leaked val!
    for orig_p, orig_ans, leak_p in (
        (
            f"Context: Harmless note. {fact_core}. Question: What?",
            eval_rel_8.reference_answer,
            f"Context: {fact_core}. Question: What?",
        ),
        (
            f"Context: Note that {fact_core.lower()}. Question: What?",
            eval_rel_8.reference_answer,
            f"Context: {fact_core}. Question: What?",
        ),
        (
            "Context: Preface: Alpha beta gamma Deep Blue. Question: What?",
            "Deep Blue",
            "Context: Alpha beta gamma Deep Blue. Question: What?",
        ),
        (
            "Context: Note that the shade of X9 is Deep Blue forever. Question: What?",
            "Deep Blue",
            "Context: The shade of X9 is Deep Blue. Question: What?",
        ),
    ):
        tamp_orig = []
        for it in non_w8 + clean_w8:
            if it.item_id == eval_rel_8.item_id:
                tamp_orig.append(
                    UpscalingItemV80(it.item_id, it.group_id, it.stratum, it.dataset, orig_p, orig_ans, it.condition)
                )
            elif it.item_id == val_unrel_8:
                tamp_orig.append(
                    UpscalingItemV80(
                        it.item_id, it.group_id, it.stratum, it.dataset, leak_p, it.reference_answer, it.condition
                    )
                )
            else:
                tamp_orig.append(it)
        assert not build_locked_disjoint_splits_v80(
            tamp_orig, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )["disjoint_ok"], f"Failed originating-prefix leak check: {orig_p}"

    # R7-11: Literally ZERO `.linalg` occurrences across all 20 src/ modules + CLI facade!
    repo_root = Path(__file__).resolve().parents[1]
    scan_paths = sorted((repo_root / "src/chord_v80/neural_upscaling").glob("*.py")) + [
        repo_root / "benchmarks/v7_0_transport/neural_upscaling_v80.py"
    ]
    assert len(scan_paths) == 21
    for p_src in scan_paths:
        assert ".linalg" not in p_src.read_text(encoding="utf-8"), f"Found literal .linalg in {p_src}"

    # R7-12: C2 all_basic_flops exact accounting (80 when current_width=2, 40 when current_width=0 at d=8, L=1, lag=2)
    base_l = InferenceScheduleLedgerV80("base", 16, 1000, 0, 1000, 1000, 100, 120, 4)
    c2_both = build_c2_temporal_lag_ledger_v80(base_l, d_model=8, n_layers=1, lag_width=2, current_width=2)
    c2_lag_only = build_c2_temporal_lag_ledger_v80(base_l, d_model=8, n_layers=1, lag_width=2, current_width=0)
    assert c2_both.all_basic_flops - base_l.all_basic_flops == 80
    assert c2_lag_only.all_basic_flops - base_l.all_basic_flops == 40


def test_r8_01_to_13_regressions_and_mutant_killers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 13 Round 8 findings (R8-01..R8-13) and kill ALL 3 surviving R8 mutations."""
    eye2 = torch.eye(2, dtype=torch.float64)
    eye3 = torch.eye(3, dtype=torch.float64)

    # R8-01: Weighted subnormal KL aggregation fails closed on BOTH exact & tiled!
    zt1 = torch.tensor([[0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    zb1 = torch.tensor([[0.0, 0.0], [0.0, 5e-17]], dtype=torch.float64)
    zc1 = torch.tensor([[0.0, 0.0], [0.0, 5e-18]], dtype=torch.float64)
    w1 = torch.tensor([1.0, 1e-290], dtype=torch.float64)
    for res in (
        exact_kl_gain_and_certs_v80(zt1, zb1, zc1, weights=w1),
        tiled_kl_and_certs_from_hidden_v80(zt1, zb1, zc1, eye2, weights=w1, vocab_tile=1),
    ):
        assert (not bool(res["bounds_valid"].item())) and (not bool(res["rho_cert_valid"].item()))

    # R8-02: Convex dual extreme-weight + sparse-tail exponent-safe product encloses feasible gain 4.097e-312!
    du2 = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 0.0], [0.0, -90.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0], [0.0, -1e18]], dtype=torch.float64),
        torch.tensor([[[0.0], [0.0]], [[0.0], [1e18]]], dtype=torch.float64),
        1.0,
        weights=torch.tensor([1.0, 1e-290], dtype=torch.float64),
    )
    assert bool(du2["weights_valid"].item()) and float(du2["upper_bound_gain"].item()) >= 8.19401262399e-312

    # R8-03 + R8 Surviving Mutant #2 killer: Non-overflowing ridge [1e308, 1e-20] with Y=[[0.1],[2]] MUST fail closed!
    rg3 = fit_push_through_down_ridge_v80(
        eye2,
        torch.tensor([[0.1], [2.0]], dtype=torch.float64),
        row_weights=torch.tensor([1e308, 1e-20], dtype=torch.float64),
        use_cuda_graph=False,
    )
    assert not bool(rg3["ok"].item())

    # R8-04: C2 catastrophic cancellation to exact 0.0 MUST fail closed (never emit raw_innovation=0, ok=True)!
    c2_4 = fit_temporal_lag_c2_v80(
        torch.tensor([[0.0], [0.0], [0.0], [1.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1.0], [1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1e20], [1.0], [-1e20], [0.0]], dtype=torch.float64),
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert not bool(c2_4["ok"].item())

    # R8-05: Under mocked CUDA, _mint_live_execution_token_v80 rejects miniature/invalid provenance & gate enforces!
    good_sp = {
        "calibration": "123456789abcdef0" * 4,
        "validation": "23456789abcdef01" * 4,
        "evaluation": "3456789abcdef012" * 4,
    }
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
        mp.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
        # Miniature geometry rejected at mint time
        assert (
            _mint_live_execution_token_v80(
                model_id="Qwen/Qwen2.5-7B-Instruct",
                revision="rev1",
                manifest_sha256="0123456789abcdef" * 4,
                split_sha256=good_sp,
                vocab_size=32,
                d_model=16,
                n_layers=2,
                post_tokenization_quotas_satisfied=True,
                corpus_disjoint_ok=True,
                ozaki_fp64_env_ok=True,
            )
            is None
        )
        # Empty / synthetic provenance & duplicate digests rejected at mint time
        assert (
            _mint_live_execution_token_v80(
                model_id="",
                revision="",
                manifest_sha256="a" * 64,
                split_sha256=good_sp,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                post_tokenization_quotas_satisfied=True,
                corpus_disjoint_ok=True,
                ozaki_fp64_env_ok=True,
            )
            is None
        )
        # Even if a malformed entry is injected into _LIVE_EXEC_TOKENS_V80, evaluate_upscaling_gates_v80 rejects it!
        bad_tok = "injected_mini_tok_r805"
        _LIVE_EXEC_TOKENS_V80[bad_tok] = {
            "model_id": "synthetic-mini",
            "revision": "",
            "manifest_sha256": "",
            "split_sha256": {},
            "vocab_size": 32,
            "d_model": 16,
            "n_layers": 2,
        }
        try:
            g_bad = evaluate_upscaling_gates_v80(
                three_way_matched=True,
                solvers_ok=True,
                live_evidence_authenticated=True,
                runtime_attestation_token=bad_tok,
                evidence_mode="locked_capability_panel",
                kl_base=1.0,
                kl_direct=0.6,
                kl_cand=0.4,
                kl_cut_diff_ucb=-0.05,
                kl_half_rec_lcb=0.05,
                composite_task_diff_lcb=0.02,
                protected_vs_direct_lcbs={"scaffold": 0.0, "world": -0.005},
                protected_vs_dense_lcbs={"scaffold": -0.01, "world": -0.015},
                closed_book_vs_direct_lcb=-0.01,
                calibration_increase_ucb=0.005,
            )
            assert g_bad["passed"] is False and g_bad["verdict"] == "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"
        finally:
            _LIVE_EXEC_TOKENS_V80.pop(bad_tok, None)

    # R8-06: Unpunctuated non-template originating prefix caught + distinct multi-word answers ZERO false positive!
    non_w = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts6 = [(f"Ent{i}", "color", f"Val{i}") for i in range(6)]
    probe_w = [it for g in build_randomized_world_controls_v80(facts6) for it in g.items]
    probe_sp = build_locked_disjoint_splits_v80(
        non_w + probe_w, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gid_f = {g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts6)}
    sp_f = {
        sn: [gid_f[gid] for gid in sorted({it.group_id for it in probe_sp["splits"][sn] if it.stratum == "world"})]
        for sn in ("calibration", "validation", "evaluation")
    }
    clean_w = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(sp_f[sn], seed=f"r806_{sn}")
        for it in g.items
    ]
    clean_r = build_locked_disjoint_splits_v80(
        non_w + clean_w, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    val_unrel = [
        it.item_id
        for it in clean_r["splits"]["validation"]
        if it.stratum == "world" and it.condition == "unrelated_fact"
    ][0]
    eval_rel = [
        it for it in clean_r["splits"]["evaluation"] if it.stratum == "world" and it.condition == "relevant_fact"
    ][0]
    # Unpunctuated non-template originating prefix MUST be caught!
    tamp_unp = [
        UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            "Context: Note that Alpha beta gamma Deep Blue. Question: What?",
            "Deep Blue",
            it.condition,
        )
        if it.item_id == eval_rel.item_id
        else UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            "Context: Alpha beta gamma Deep Blue. Question: What?",
            it.reference_answer,
            it.condition,
        )
        if it.item_id == val_unrel
        else it
        for it in (non_w + clean_w)
    ]
    assert not build_locked_disjoint_splits_v80(
        tamp_unp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )["disjoint_ok"]
    # Distinct multi-word answers sharing first token ("New York" vs "New Jersey") MUST NOT false-positive!
    tamp_mw = [
        UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            "Context: The capital of Alpha is New York. Question: What?",
            "New York",
            it.condition,
        )
        if it.item_id == eval_rel.item_id
        else UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            "Context: The capital of Alpha is New Jersey. Question: What?",
            "New Jersey",
            it.condition,
        )
        if it.item_id == val_unrel
        else it
        for it in (non_w + clean_w)
    ]
    assert build_locked_disjoint_splits_v80(
        tamp_mw, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )["disjoint_ok"]
    # Empty reference_answer template fallback branch coverage
    tamp_emp = [
        UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            "Context: The color of Z9 is Aqua. Question: What?",
            "",
            it.condition,
        )
        if it.item_id == eval_rel.item_id
        else UpscalingItemV80(
            it.item_id,
            it.group_id,
            it.stratum,
            it.dataset,
            "Context: The color of Z9 is Aqua. Question: What?",
            it.reference_answer,
            it.condition,
        )
        if it.item_id == val_unrel
        else it
        for it in (non_w + clean_w)
    ]
    assert not build_locked_disjoint_splits_v80(
        tamp_emp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )["disjoint_ok"]

    # R8-07: C1 active-row prescaling recovers 1e-180 signal (coord 1, rel_resid == 1/3)!
    c1_7 = fit_shared_dictionary_c1_v80(
        [eye2],
        [torch.diag(torch.tensor([0.0, 1e-180], dtype=torch.float64))],
        rank=1,
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert bool(c1_7["ok"].item()) and bool(c1_7["spectral_certified"].item())
    assert abs(float(c1_7["u_global"][1, 0].item())) > 0.999999
    assert abs(float((c1_7["shared_resid_norm"] / c1_7["base_norm"]).item()) - (1.0 / 3.0)) <= 1e-12

    # R8-08: Terminal Fisher scale-safe RMSNorm at 1e155 and 1e180 gives exact base_kl = 0.861057171580548!
    for sc in (1e155, 1e180):
        tf8 = fit_terminal_fisher_32atoms_v80(
            torch.tensor([[sc, 0.0]], dtype=torch.float64),
            torch.tensor([[0.0, sc]], dtype=torch.float64),
            torch.tensor([[1.0]], dtype=torch.float64),
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
            torch.ones(2, dtype=torch.float64),
            eye2,
            vocab_tile=1,
            use_cuda_graph=False,
        )
        assert bool(tf8["ok"].item()) and abs(float(tf8["base_kl"].item()) - 0.861057171580548) <= 1e-12

    # R8-09: Subnormal eigh 5e-324 * [[1,1],[1,0]] evaluates residual on returned eigenpairs -> ok=False!
    _, _, ok_e9, res_e9, _ = full_eigh_f64_v80(5e-324 * torch.tensor([[1.0, 1.0], [1.0, 0.0]], dtype=torch.float64))
    assert (not bool(ok_e9.item())) and float(res_e9.item()) > 0.1

    # R8-10: Uncached _select_best_step_fraction_v80 (val_entry=None) with explicit scored_indices is FakeCUDA-pure!
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=512) as spy:
            dev = torch.device("cuda:0")
            m_fk = MiniQwen2SwiGLUV80(vocab_size=16, d_model=6, d_ff=8, n_layers=2, n_heads=2, device=dev, dtype=dt)
            uw_fk = UnwrappedBackboneV80(
                m_fk,
                m_fk.model,
                m_fk.model.layers,
                m_fk.model.norm,
                m_fk.model.embed_tokens,
                m_fk.lm_head,
                m_fk.config,
                False,
                False,
            )
            mod_fk = build_canonical_packed_from_mlp_v80(uw_fk.decoder_layers[1].mlp, torch.arange(6, device=dev))
            ans_fk = torch.zeros((2, 2), device=dev, dtype=torch.bool)
            ans_fk[:, 1].fill_(True)
            ds_fk = torch.zeros((2, 2), device=dev, dtype=torch.bool)
            ds_fk[:, 0].fill_(True)
            sc_fk = torch.arange(1, 4, 2, device=dev, dtype=torch.long)
            vb_fk = {
                "input_ids": torch.arange(4, device=dev).view(2, 2),
                "answer_mask": ans_fk,
                "doc_starts": ds_fk,
                "scored_indices": sc_fk,
            }
            _ = _select_best_step_fraction_v80(
                uw_fk,
                1,
                mod_fk,
                torch.zeros((6, 6), device=dev, dtype=torch.float64),
                vb_fk,
                torch.randn((2, 6), device=dev, dtype=dt),
                torch.randn((2, 6), device=dev, dtype=dt),
                torch.full((2,), 0.5, device=dev, dtype=torch.float64),
                uw_fk.lm_head.weight.detach(),
                vocab_tile=4,
                step_fractions=(0.0, 0.5),
                val_entry=None,
            )
        assert spy.violations == [], (dt, spy.violations)

    # R8-11: Bootstrap [1e308, 1e308] finite exact mean + small-n_boot conservative upper quantile (>= 95%!)
    b_big = gpu_stratified_cluster_bootstrap_v80(
        torch.tensor([1e308, 1e308], dtype=torch.float64),
        torch.tensor([0, 0]),
        cluster_ids=torch.tensor([0, 0]),
        n_boot=10,
        seed=1,
    )
    assert math.isfinite(b_big["point_mean"]) and abs(b_big["point_mean"] - 1e308) <= 1e295
    assert math.isfinite(b_big["lcb_one_sided"]) and math.isfinite(b_big["ucb_one_sided"])
    b_sm = gpu_stratified_cluster_bootstrap_v80(
        torch.tensor([-1.0, 0.25], dtype=torch.float64),
        torch.tensor([0, 0]),
        n_boot=10,
        alpha=0.05,
        seed=1,
    )
    assert b_sm["ucb_one_sided"] >= 0.25 - 1e-12

    # R8-12: Large-KL r_kl computed from exact_gain / kl_base (never cancelled 0.0 < rho_cert!)
    zt12 = torch.tensor([[1e12, 999999999990.0]], dtype=torch.float64)
    zb12 = torch.tensor([[-9.99999e17, 999999999950.0]], dtype=torch.float64)
    zc12 = torch.tensor([[-9.99999e17, 999999999949.5]], dtype=torch.float64)
    for res in (
        exact_kl_gain_and_certs_v80(zt12, zb12, zc12),
        tiled_kl_and_certs_from_hidden_v80(zt12, zb12, zc12, eye2, vocab_tile=1),
    ):
        assert bool(res["rho_cert_valid"].item()) and float(res["r_kl"].item()) > 4.9e-19
        assert float(res["rho_cert"].item()) <= float(res["r_kl"].item())

    # R8-13 Surviving Mutant #1 killer: V=3 large-KL witness kills forcing small-KL branch in exact_kl_gain_and_certs!
    zt_m1 = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64)
    zb_m1 = torch.tensor([[-1e18, 0.0, -1.0]], dtype=torch.float64)
    zc_m1 = torch.tensor([[-1e18, -0.1, -0.9]], dtype=torch.float64)
    true_g_m1 = math.log((1.0 + math.exp(-1.0)) / (math.exp(-0.1) + math.exp(-0.9)))
    for res in (
        exact_kl_gain_and_certs_v80(zt_m1, zb_m1, zc_m1),
        tiled_kl_and_certs_from_hidden_v80(zt_m1, zb_m1, zc_m1, eye3, vocab_tile=2),
    ):
        assert bool(res["bounds_valid"].item()) and abs(float(res["exact_gain"].item()) - true_g_m1) <= 1e-12

    # R8-13 Surviving Mutant #3 killer: strictly increasing, exact-count, in-bounds ZERO-OVERLAP scored_indices!
    m_z = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=16, d_ff=32, n_layers=2, n_heads=4, seed=31)
    b_z = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=31
    )
    from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80

    uw_z = unwrap_text_backbone_v80(m_z)
    val_mask = b_z["validation"]["answer_mask"]
    n_true = int(val_mask.sum().item())
    false_pos = torch.nonzero(~val_mask.reshape(-1), as_tuple=False).reshape(-1)[:n_true]
    assert int(false_pos.numel()) == n_true and bool((false_pos[1:] > false_pos[:-1]).all().item())
    assert not bool(val_mask.reshape(-1).index_select(0, false_pos).any().item())
    tamp_z = {**b_z, "validation": {**b_z["validation"], "scored_indices": false_pos}}
    with pytest.raises(ValueError, match="scored_indices"):
        run_neural_upscaling_experiment_v80(
            m_z,
            tamp_z,
            stage="layer27",
            align=4,
            vocab_tile=16,
            c1_rank=2,
            c2_lag_width=2,
            n_terminal_atoms=4,
            n_boot=10,
            use_cuda_graph=False,
        )
    with pytest.raises(ValueError, match="scored_indices"):
        collect_scored_hidden_states_v80(uw_z, tamp_z["validation"])
    assert torch.isnan(_select_scored_flat_rows(torch.ones((4, 6, 4)), val_mask, scored_indices=false_pos)).all()


def test_r9_01_to_11_regressions_and_mutant_killers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 11 Round 9 findings (R9-01..R9-11) and kill BOTH surviving R9 guard mutations."""
    eye2 = torch.eye(2, dtype=torch.float64)

    # R9-01: Subnormal / zero-collapsed negative rho_cert quotients MUST fail closed (never round upward!)
    zt1 = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    zb1 = torch.tensor([[0.0, 1e200]], dtype=torch.float64)
    for zc_val in (-6e-124, -1e-140):
        zc1 = torch.tensor([[zc_val, 1e200]], dtype=torch.float64)
        for res in (
            exact_kl_gain_and_certs_v80(zt1, zb1, zc1),
            tiled_kl_and_certs_from_hidden_v80(zt1, zb1, zc1, eye2, vocab_tile=1),
        ):
            assert (not bool(res["rho_cert_valid"].item())) and math.isnan(float(res["rho_cert"].item()))
    res_neg = exact_kl_gain_and_certs_v80(
        zt1,
        torch.tensor([[0.0, 10.0]], dtype=torch.float64),
        torch.tensor([[-1e-5, 10.0]], dtype=torch.float64),
    )
    assert bool(res_neg["rho_cert_valid"].item()) and float(res_neg["rho_cert"].item()) < float(res_neg["r_kl"].item())

    # R9-02: Tiled sparse power-of-2 projection underflow (-5e-324 * 0.25 -> 0.0) MUST fail closed!
    w_r92 = torch.tensor([[0.25, 0.0], [0.0, 1.0]], dtype=torch.float64)
    r92 = tiled_kl_and_certs_from_hidden_v80(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1e-140]], dtype=torch.float64),
        torch.tensor([[-5e-324, 1e-140]], dtype=torch.float64),
        w_r92,
        vocab_tile=1,
    )
    assert (not bool(r92["bounds_valid"].item())) and (not bool(r92["rho_cert_valid"].item()))
    r92_d = tiled_kl_and_certs_from_hidden_v80(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1e-140]], dtype=torch.float64),
        torch.tensor([[0.0, 1e-140]], dtype=torch.float64),
        w_r92,
        norm_h_direct=torch.tensor([[-5e-324, 1e-140]], dtype=torch.float64),
        vocab_tile=1,
    )
    assert not bool(r92_d["bounds_valid"].item())

    # R9-03 + R9-11 Survivor A: Mantissa-exponent dual encloses subnormal p-r, Witness A, Witness B & Survivor A!
    du_a = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 5e-324]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e308]]], dtype=torch.float64),
        1.0,
    )
    assert (
        bool(du_a["weights_valid"].item())
        and 1.2351641146031164e-16 <= float(du_a["upper_bound_gain"].item()) <= 1.24e-16
    )
    # Regime 1 subnormal-mean cancellation killer (without Regime 1, mean_rp rounds to 2u cancelling dz_rp[1]=2u to 0!)
    du_a3 = compute_convex_dual_upper_bound_v80(
        torch.tensor([[1.5e-323, 5e-324, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e308], [0.0]]], dtype=torch.float64),
        1.0,
    )
    assert bool(du_a3["weights_valid"].item()) and float(du_a3["upper_bound_gain"].item()) >= 5.4896e-17
    for a_b in (
        torch.tensor([[[0.0], [1e300]]], dtype=torch.float64),
        torch.tensor([[[1e300], [0.0]]], dtype=torch.float64),
    ):
        du_b = compute_convex_dual_upper_bound_v80(
            torch.tensor([[0.0, -690.0]], dtype=torch.float64),
            torch.tensor([[0.0, -690.0000000000001]], dtype=torch.float64),
            a_b,
            1e-50,
        )
        assert bool(du_b["weights_valid"].item()) and float(du_b["upper_bound_gain"].item()) >= 2.4689805757017253e-63
    # Deep tail beyond exp(-745) + Regime 3 (r-dominant) coverage
    du_deep = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, -1000.0]], dtype=torch.float64),
        torch.tensor([[0.0, -1001.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e308]]], dtype=torch.float64),
        1e200,
    )
    assert bool(du_deep["weights_valid"].item()) and float(du_deep["upper_bound_gain"].item()) >= 1e70
    du_r3 = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, -1001.0]], dtype=torch.float64),
        torch.tensor([[0.0, -1000.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e308]]], dtype=torch.float64),
        1e200,
    )
    assert bool(du_r3["weights_valid"].item()) and float(du_r3["upper_bound_gain"].item()) >= 1e70
    # V=3 partition-shift underflow killer (dz==0 on active coord 1 while deep tail col 2 shifts by 1e-13!)
    du_s3 = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 0.0, -730.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, -730.0000000000001]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e300], [0.0]]], dtype=torch.float64),
        1e40,
    )
    assert bool(du_s3["weights_valid"].item()) and float(du_s3["upper_bound_gain"].item()) >= 2.6e9
    # R9-11 Survivor A killer: isolating exponent-safe support product from -1e18 error padding!
    du_surv_a = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 0.0], [0.0, -90.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0], [0.0, -100.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [0.0]], [[0.0], [1e18]]], dtype=torch.float64),
        1.0,
        weights=torch.tensor([1.0, 1e-290], dtype=torch.float64),
    )
    assert (
        bool(du_surv_a["weights_valid"].item()) and float(du_surv_a["upper_bound_gain"].item()) >= 8.193640617657e-312
    )

    # R9-04 + R9-11 Survivor B: C2 scale-safe cancellation norms reject 1e150/1e308 prescale collapse & Survivor B!
    x_c2 = torch.tensor([[0.0], [0.0], [0.0], [1.0]], dtype=torch.float64)
    z_c2 = torch.tensor([[1.0], [1.0], [1.0], [0.0]], dtype=torch.float64)
    for y_c2 in (
        torch.tensor([[1.0], [1e-18], [-1.0], [1e150]], dtype=torch.float64),
        torch.tensor([[1.0], [1e-18], [-1.0], [1e308]], dtype=torch.float64),
        torch.tensor([[1.0], [4e-11], [-1.0], [0.0]], dtype=torch.float64),
    ):
        c2_r = fit_temporal_lag_c2_v80(x_c2, z_c2, y_c2, lambda_scale=0.5, use_cuda_graph=False)
        assert not bool(c2_r["ok"].item())
    # Positive multi-scale C2 control (kills BOTH err_b_cancel=0 AND unsafe squared Frobenius norm underflow!)
    c2_ok_ms = fit_temporal_lag_c2_v80(
        x_c2,
        z_c2,
        torch.tensor([[1.0], [1.0], [1.0], [1e150]], dtype=torch.float64),
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert bool(c2_ok_ms["ok"].item()) and abs(float(c2_ok_ms["raw_innovation"].item()) - 2.8125) <= 1e-10

    # R9-05: C1 contraction formation-error propagation rejects cancelled X^T Y (any row order!) & certifies well-cond!
    x_c1 = torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float64)
    for y_bad_c1 in (
        torch.tensor([[0.0, 1e20], [0.0, 1.0], [0.0, -1e20]], dtype=torch.float64),
        torch.tensor([[0.0, 1e20], [0.0, -1e20], [0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1e-1, 1e20], [1e-1, 1.0], [1e-1, -1e20]], dtype=torch.float64),
    ):
        c1_bad = fit_shared_dictionary_c1_v80([x_c1], [y_bad_c1], rank=1, lambda_scale=0.5, use_cuda_graph=False)
        assert (not bool(c1_bad["ok"].item())) and (not bool(c1_bad["spectral_certified"].item()))
    c1_good = fit_shared_dictionary_c1_v80(
        [x_c1],
        [torch.tensor([[0.0, 1e4], [0.0, 1.0], [0.0, -1e4]], dtype=torch.float64)],
        rank=1,
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert bool(c1_good["ok"].item()) and bool(c1_good["spectral_certified"].item())
    assert abs(float(c1_good["u_global"][1, 0].item())) > 0.999999
    assert abs(float(c1_good["raw_gain"].item()) - 8.0 / 27.0) <= 1e-10

    # R9-06: Ridge prescaled diagnostics preserve exact rho_f = 8/9 for tiny finite target 1e-180!
    rg96 = fit_push_through_down_ridge_v80(
        eye2, torch.tensor([[0.0], [1e-180]], dtype=torch.float64), lambda_scale=0.5, use_cuda_graph=False
    )
    assert bool(rg96["ok"].item()) and abs(float(rg96["rho_f"].item()) - 8.0 / 9.0) <= 1e-12
    assert abs(float(rg96["delta_down"][0, 1].item()) - (2.0 / 3.0) * 1e-180) <= 1e-192

    # R9-07: Synthetic revisions rejected everywhere; verifier outcome & panel SHA strictly bound to public gate!
    sp97 = {
        "calibration": "123456789abcdef0" * 4,
        "validation": "23456789abcdef01" * 4,
        "evaluation": "3456789abcdef012" * 4,
    }
    m97 = "0123456789abcdef" * 4
    panel97 = {
        "composite_task_diff_lcb": 0.05,
        "protected_vs_direct_lcbs": {"scaffold": 0.0, "world": 0.0},
        "protected_vs_dense_lcbs": {"scaffold": -0.005, "world": -0.005},
        "closed_book_vs_direct_lcb": 0.0,
        "calibration_increase_ucb": 0.002,
    }
    p97_sha = hashlib.sha256(json.dumps(panel97, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    gate97_kw: dict[str, Any] = dict(
        three_way_matched=True,
        solvers_ok=True,
        integrity_ok=True,
        synthetic_verification_only=False,
        live_evidence_authenticated=True,
        evidence_mode="locked_capability_panel",
        kl_base=1.0,
        kl_direct=0.6,
        kl_cand=0.4,
        kl_cut_diff_ucb=-0.05,
        kl_half_rec_lcb=0.05,
        **panel97,
    )
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
        mp.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
        for bad_rev in ("synthetic", "mock-rev", "mini-branch", "dummy1"):
            assert (
                _mint_live_execution_token_v80(
                    model_id="Qwen/Qwen2.5-7B-Instruct",
                    revision=bad_rev,
                    manifest_sha256=m97,
                    split_sha256=sp97,
                    vocab_size=152_064,
                    d_model=3584,
                    n_layers=28,
                    post_tokenization_quotas_satisfied=True,
                    corpus_disjoint_ok=True,
                    ozaki_fp64_env_ok=True,
                )
                is None
            )
            ok_br, rs_br = authenticate_live_evidence_v80(
                synthetic_verification_only=False,
                synthetic_model_detected=False,
                device_type="cuda",
                cuda_available=True,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                n_eval_clusters=1761,
                n_eval_strata=4,
                capability_panel_metrics=panel97,
                live_evidence_provenance={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "revision": bad_rev,
                    "manifest_sha256": m97,
                    "split_sha256": sp97,
                    "post_tokenization_quotas_satisfied": True,
                    "corpus_disjoint_ok": True,
                    "ozaki_fp64_env_ok": True,
                    "capability_panel_sha256": p97_sha,
                    "runtime_attestation_token": "0" * 64,
                },
            )
            assert (not ok_br) and ("invalid_model_provenance" in rs_br)
        tok97 = _mint_live_execution_token_v80(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            revision="a09a35458c702b33eeacc393d103063234e8bc28",
            manifest_sha256=m97,
            split_sha256=sp97,
            vocab_size=152_064,
            d_model=3584,
            n_layers=28,
            post_tokenization_quotas_satisfied=True,
            corpus_disjoint_ok=True,
            ozaki_fp64_env_ok=True,
        )
        assert isinstance(tok97, str)
        try:
            # Unverified freshly minted token CANNOT PASS public gate!
            assert not evaluate_upscaling_gates_v80(**gate97_kw, runtime_attestation_token=tok97)["passed"]
            prov97 = {
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
                "manifest_sha256": m97,
                "split_sha256": sp97,
                "post_tokenization_quotas_satisfied": True,
                "corpus_disjoint_ok": True,
                "ozaki_fp64_env_ok": True,
                "capability_panel_sha256": p97_sha,
                "runtime_attestation_token": tok97,
            }
            # Authenticated control PASSES
            ok_v, rs_v = authenticate_live_evidence_v80(
                synthetic_verification_only=False,
                synthetic_model_detected=False,
                device_type="cuda",
                cuda_available=True,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                n_eval_clusters=1761,
                n_eval_strata=4,
                capability_panel_metrics=panel97,
                live_evidence_provenance=prov97,
            )
            assert ok_v and rs_v == []
            assert evaluate_upscaling_gates_v80(**gate97_kw, runtime_attestation_token=tok97)["verdict"] == "PASS"
            # Forged alternate passing panel metrics rejected by public gate!
            g_diff_p = evaluate_upscaling_gates_v80(
                **{**gate97_kw, "composite_task_diff_lcb": 0.09}, runtime_attestation_token=tok97
            )
            assert (not g_diff_p["passed"]) and g_diff_p["verdict"] == "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"
            # Rejected verifier (n_eval_clusters=1) revokes token so direct gate also rejects PASS!
            ok_1c, _ = authenticate_live_evidence_v80(
                synthetic_verification_only=False,
                synthetic_model_detected=False,
                device_type="cuda",
                cuda_available=True,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                n_eval_clusters=1,
                n_eval_strata=4,
                capability_panel_metrics=panel97,
                live_evidence_provenance=prov97,
            )
            assert (not ok_1c) and (
                not evaluate_upscaling_gates_v80(**gate97_kw, runtime_attestation_token=tok97)["passed"]
            )
            # Re-verify then fail panel SHA mismatch -> revokes token so direct gate also rejects PASS!
            assert authenticate_live_evidence_v80(
                synthetic_verification_only=False,
                synthetic_model_detected=False,
                device_type="cuda",
                cuda_available=True,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                n_eval_clusters=1761,
                n_eval_strata=4,
                capability_panel_metrics=panel97,
                live_evidence_provenance=prov97,
            )[0]
            ok_ps, _ = authenticate_live_evidence_v80(
                synthetic_verification_only=False,
                synthetic_model_detected=False,
                device_type="cuda",
                cuda_available=True,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                n_eval_clusters=1761,
                n_eval_strata=4,
                capability_panel_metrics=panel97,
                live_evidence_provenance={**prov97, "capability_panel_sha256": m97},
            )
            assert (not ok_ps) and (
                not evaluate_upscaling_gates_v80(**gate97_kw, runtime_attestation_token=tok97)["passed"]
            )
            # Float-typed registry geometry rejected by BOTH verifier and direct gate!
            _LIVE_EXEC_TOKENS_V80[tok97]["vocab_size"] = 152_064.0
            ok_flt, rs_flt = authenticate_live_evidence_v80(
                synthetic_verification_only=False,
                synthetic_model_detected=False,
                device_type="cuda",
                cuda_available=True,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                n_eval_clusters=1761,
                n_eval_strata=4,
                capability_panel_metrics=panel97,
                live_evidence_provenance=prov97,
            )
            assert (not ok_flt) and ("unverified_runtime_attestation" in rs_flt)
            assert not evaluate_upscaling_gates_v80(**gate97_kw, runtime_attestation_token=tok97)["passed"]
        finally:
            _LIVE_EXEC_TOKENS_V80.pop(tok97, None)

    # R9-08: All 5 punctuation/Unicode/attribute/prefix corpus probes match exact scientific expectation!
    non_w9 = [
        UpscalingItemV80(f"{st}_{k}", f"g_{st}_{k}", st, f"ds_{st}", f"Q {st} {k}", f"A {k}")
        for st in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts9 = [(f"Ent{i}", "color", f"Val{i}") for i in range(6)]
    probe_w9 = [it for g in build_randomized_world_controls_v80(facts9) for it in g.items]
    probe_sp9 = build_locked_disjoint_splits_v80(
        non_w9 + probe_w9, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gid_f9 = {g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts9)}
    sp_f9 = {
        sn: [gid_f9[gid] for gid in sorted({it.group_id for it in probe_sp9["splits"][sn] if it.stratum == "world"})]
        for sn in ("calibration", "validation", "evaluation")
    }
    clean_w9 = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(sp_f9[sn], seed=f"r908_{sn}")
        for it in g.items
    ]
    clean_r9 = build_locked_disjoint_splits_v80(
        non_w9 + clean_w9, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    val_u9 = [
        it.item_id
        for it in clean_r9["splits"]["validation"]
        if it.stratum == "world" and it.condition == "unrelated_fact"
    ][0]
    eval_r9 = [
        it for it in clean_r9["splits"]["evaluation"] if it.stratum == "world" and it.condition == "relevant_fact"
    ][0]
    for orig_c, ans_c, other_c, exp_disj in (
        ("Note that Alpha beta gamma: Deep Blue.", "Deep Blue", "Alpha beta gamma Deep Blue.", False),
        ("Note that Alpha beta gamma St. Louis.", "St. Louis", "Alpha beta gamma St. Louis.", False),
        ("Note that Alpha beta gamma 東京.", "東京", "Alpha beta gamma 東京.", False),
        ("The capital of Alpha is New York.", "New York", "The capital of Alpha is New York City.", True),
        ("The color of Alpha is Deep Blue.", "Deep Blue", "The flag of Alpha is Deep Blue.", True),
    ):
        tamp9 = [
            UpscalingItemV80(
                it.item_id,
                it.group_id,
                it.stratum,
                it.dataset,
                f"Context: {orig_c} Question: What?",
                ans_c,
                it.condition,
            )
            if it.item_id == eval_r9.item_id
            else UpscalingItemV80(
                it.item_id,
                it.group_id,
                it.stratum,
                it.dataset,
                f"Context: {other_c} Question: What?",
                it.reference_answer,
                it.condition,
            )
            if it.item_id == val_u9
            else it
            for it in (non_w9 + clean_w9)
        ]
        got_disj = build_locked_disjoint_splits_v80(
            tamp9, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )["disjoint_ok"]
        assert got_disj is exp_disj, (orig_c, other_c, got_disj, exp_disj)

    # R9-09: Terminal Fisher tiny nonzero teacher states (1e-180 + rms_weight=1e177/1e180) & unit-weight 1e-20!
    tf_amp = torch.tensor([[1.0]], dtype=torch.float64)
    tf_dir = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    tf1 = fit_terminal_fisher_32atoms_v80(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1e-180, 0.0]], dtype=torch.float64),
        tf_amp,
        tf_dir,
        torch.tensor([1e177, 1.0], dtype=torch.float64),
        eye2,
        rms_eps=1e-6,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert bool(tf1["ok"].item()) and abs(float(tf1["base_kl"].item()) - 0.11094407167172736) <= 1e-12
    assert float(tf1["base_fisher_energy"].item()) > 0.1 and float(tf1["rho_f"].item()) > 0.9
    tf2 = fit_terminal_fisher_32atoms_v80(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1e-180, 0.0]], dtype=torch.float64),
        tf_amp,
        tf_dir,
        torch.tensor([1e180, 1.0], dtype=torch.float64),
        eye2,
        rms_eps=1e-6,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert bool(tf2["ok"].item()) and abs(float(tf2["base_kl"].item()) - math.log(2.0)) <= 1e-12
    tf3 = fit_terminal_fisher_32atoms_v80(
        torch.tensor([[0.0, 1e-20]], dtype=torch.float64),
        torch.tensor([[1e-20, 0.0]], dtype=torch.float64),
        tf_amp,
        tf_dir,
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        eye2,
        rms_eps=1e-6,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert bool(tf3["ok"].item()) and abs(float(tf3["base_kl"].item()) - 5e-35) <= 1e-44
    assert abs(float(tf3["base_fisher_energy"].item()) - 1e-34) <= 1e-44

    # R9-10: Compensated cluster accumulation ([1e20, 1.0, -1e20] == 1/3) & per-cluster prescaling ([1e308, 1e-180])!
    v_canc = torch.tensor([1e20, 1.0, -1e20], dtype=torch.float64)
    b_c1 = gpu_stratified_cluster_bootstrap_v80(
        v_canc, torch.tensor([0, 0, 0]), cluster_ids=torch.tensor([0, 0, 0]), n_boot=32, seed=7
    )
    assert (
        abs(b_c1["point_mean"] - 1.0 / 3.0) <= 1e-12
        and abs(b_c1["lcb_one_sided"] - 1.0 / 3.0) <= 1e-12
        and abs(b_c1["ucb_one_sided"] - 1.0 / 3.0) <= 1e-12
    )
    b_c3 = gpu_stratified_cluster_bootstrap_v80(
        v_canc, torch.tensor([0, 0, 0]), cluster_ids=torch.tensor([0, 1, 2]), n_boot=32, seed=7
    )
    assert abs(b_c3["point_mean"] - 1.0 / 3.0) <= 1e-12
    cm_dr, _, mask_dr = stratified_cluster_means_device_v80(
        torch.tensor([1e308, 1e-180], dtype=torch.float64),
        torch.tensor([0, 0], dtype=torch.long),
        torch.tensor([0, 1], dtype=torch.long),
    )
    assert mask_dr.tolist() == [True, True] and float(cm_dr[0].item()) == 1e308
    assert abs(float(cm_dr[1].item()) - 1e-180) <= 1e-194


def test_r10_01_to_10_regressions_and_mutant_killers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL R10-01..R10-10 findings (2 P0, 7 P1, 1 P2) & kill all 3 surviving R10-10 mutations."""
    # R10-01 (P0): Exact KL Reproducer A (V=65,539) & Tiled KL Reproducer B (V=5,403, vocab_tile=1)
    n_t10 = 65_536
    zt10 = torch.tensor([[0.3, 0.0, 0.0] + [-36.0] * n_t10], dtype=torch.float64)
    zb10 = torch.tensor([[0.0, 0.0, 0.0] + [-36.0] * n_t10], dtype=torch.float64)
    zc10 = torch.tensor([[1e-14, -1e-14, 0.0] + [-36.0] * n_t10], dtype=torch.float64)
    res_a = exact_kl_gain_and_certs_v80(zt10, zb10, zc10)
    assert bool(res_a["bounds_valid"].item()) and bool(res_a["rho_cert_valid"].item())
    assert float(res_a["cert_gain_lower"].item()) <= 1.0443986677383762e-15 <= float(res_a["cert_gain_upper"].item())
    assert float(res_a["b_minus_mean"].item()) <= 3.333333333332074e-29 <= float(res_a["b_plus_mean"].item())
    assert 9.8695175e-14 <= float(res_a["rho_cert"].item()) <= 9.869517526850104e-14
    assert abs(float(res_a["r_kl"].item()) - 9.8695175268501042e-14) <= 1e-27
    assert (
        float(_sum_3tier_f64(torch.tensor([[1.0] + [2.0**-54] * 65_536], dtype=torch.float64)).item()) == 1.0 + 2.0**-38
    )

    n_b10 = 5_400
    head_b10 = torch.eye(4, dtype=torch.float64)[[0, 1, 2] + [3] * n_b10]
    ht_b10 = torch.tensor([[0.3, 0.0, 0.0, -36.1]], dtype=torch.float64)
    hb_b10 = torch.tensor([[0.0, 0.0, 0.0, -36.1]], dtype=torch.float64)
    hc_b10 = torch.tensor([[-1e-14, 1e-14, 0.0, -36.1]], dtype=torch.float64)
    res_b = tiled_kl_and_certs_from_hidden_v80(ht_b10, hb_b10, hc_b10, head_b10, vocab_tile=8)
    assert bool(res_b["bounds_valid"].item()) and bool(res_b["rho_cert_valid"].item())
    assert float(res_b["cert_gain_lower"].item()) <= -1.0443986677428288e-15 <= float(res_b["cert_gain_upper"].item())
    assert float(res_b["b_minus_mean"].item()) <= 3.333333333332074e-29 <= float(res_b["b_plus_mean"].item())
    assert -9.8695176e-14 <= float(res_b["rho_cert"].item()) <= -9.869517526875464e-14
    # Exact vocab_tile=1 sequential-swallowing witness (1*exp(-36.1) < 0.5*ulp(2.48) -> swallowed if uncompensated!)
    head_b1 = torch.eye(4, dtype=torch.float64)[[0, 1, 2] + [3] * 600]
    res_b1 = tiled_kl_and_certs_from_hidden_v80(ht_b10, hb_b10, hc_b10, head_b1, vocab_tile=1)
    assert bool(res_b1["bounds_valid"].item()) and bool(res_b1["rho_cert_valid"].item())
    assert -9.8695176e-14 <= float(res_b1["rho_cert"].item()) <= -9.869517526875e-14
    assert abs(float(res_b1["kl_base"].item()) - 1.0582064066444756e-2) <= 1e-16
    assert abs(float(res_b1["r_kl"].item()) - (-9.8695175268772347e-14)) <= 1e-27

    # R10-02 (P0): Convex dual explicit primal-gain counterexample (-1e18 vs -75), mixed subnormal+tail & hi_pos
    d_primal = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 0.0, -1e18]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, -75.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e-33], [0.0]]], dtype=torch.float64),
        1.0,
    )
    assert bool(d_primal["weights_valid"].item())
    assert 6.696e-67 <= float(d_primal["upper_bound_gain"].item()) <= 6.70e-67
    assert float(d_primal["upper_bound_gain"].item()) > 5.4465924045201954e-67

    d_mixed = compute_convex_dual_upper_bound_v80(
        torch.tensor([[1.5e-323, 5e-324, 0.0, -1000.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0, -1001.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e308], [0.0], [0.0]]], dtype=torch.float64),
        1.0,
    )
    assert bool(d_mixed["weights_valid"].item())
    assert 5.4896182871249614e-17 <= float(d_mixed["upper_bound_gain"].item()) <= 5.5e-17

    d_hipos = compute_convex_dual_upper_bound_v80(
        torch.tensor([[0.0, 0.0, -1e18]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 10.0]], dtype=torch.float64),
        torch.tensor([[[0.0], [1e-33], [0.0]]], dtype=torch.float64),
        1.0,
    )
    assert bool(d_hipos["weights_valid"].item()) and float(d_hipos["upper_bound_gain"].item()) >= 4.9995e-34

    # R10-03 (P1): C2 wrong-sign, false-zero, cross-unit extreme scale & orthogonal tiny-lag witnesses
    x_c2 = torch.tensor([[1.0], [0.0], [1e-200]], dtype=torch.float64)
    z_c2 = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float64)
    c2_ws = fit_temporal_lag_c2_v80(
        x_c2, z_c2, torch.tensor([[5e-12], [1e-12], [1e150]], dtype=torch.float64), lambda_scale=0.5
    )
    assert bool(c2_ws["ok"].item()) and abs(float(c2_ws["raw_innovation"].item()) - 3.0715464901359628e-24) <= 1e-28
    c2_fz = fit_temporal_lag_c2_v80(
        x_c2, z_c2, torch.tensor([[6e-12], [0.0], [1e150]], dtype=torch.float64), lambda_scale=0.5
    )
    assert bool(c2_fz["ok"].item()) and abs(float(c2_fz["raw_innovation"].item()) - 9.524760186256713e-25) <= 1e-29
    # Cross-unit scale where unscaled m_proj @ w_z_u underflows (< 1e-320) & sx=sz=1e100 cross-unit scale
    c2_xu = fit_temporal_lag_c2_v80(
        torch.tensor([[1e100], [1e100]], dtype=torch.float64),
        torch.tensor([[1e-10], [0.0]], dtype=torch.float64),
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        lambda_scale=100.0,
    )
    assert bool(c2_xu["ok"].item()) and abs(float(c2_xu["raw_innovation"].item()) - 1.9419416363238875e-222) <= 1e-227
    c2_sub = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1e-160]], dtype=torch.float64),
        lambda_scale=0.5,
    )
    assert not bool(c2_sub["ok"].item())
    c2_norm = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1e-100]], dtype=torch.float64),
        lambda_scale=0.5,
    )
    assert bool(c2_norm["ok"].item()) and abs(float(c2_norm["raw_innovation"].item()) - (8.0 / 9.0) * 1e-200) <= 1e-210

    # R10-04 (P1): C1 tiny-X / huge-Y underflow witness (single-layer AND 2-layer where layer 1 has err_c > 0!)
    c1_uf = fit_shared_dictionary_c1_v80(
        [torch.tensor([[1e-170]], dtype=torch.float64)],
        [torch.tensor([[0.0, 1e150]], dtype=torch.float64)],
        rank=1,
        lambda_scale=0.5,
    )
    assert (not bool(c1_uf["ok"].item())) and (not bool(c1_uf["spectral_certified"].item()))
    c1_uf2 = fit_shared_dictionary_c1_v80(
        [torch.tensor([[1e-170]], dtype=torch.float64), torch.tensor([[1.0]], dtype=torch.float64)],
        [torch.tensor([[0.0, 1e150]], dtype=torch.float64), torch.tensor([[1.0, 0.0]], dtype=torch.float64)],
        rank=1,
        lambda_scale=0.5,
    )
    assert (not bool(c1_uf2["ok"].item())) and (not bool(c1_uf2["spectral_certified"].item()))

    # R10-05 (P1): SPD residual preserves nonfinite norms & rejects subnormal-erased solutions without overflow
    assert math.isinf(float(_safe_frob_f64(torch.tensor([float("inf")], dtype=torch.float64)).item()))
    assert math.isnan(float(_safe_frob_f64(torch.tensor([float("nan")], dtype=torch.float64)).item()))
    for gv, bv, min_r in ((10.0, 5e-324, 0.99), (1.25, 5e-324, 0.19), (1e200, 1e-145, 0.99)):
        sp = solve_spd_eigh_f64_v80(torch.tensor([[gv]], dtype=torch.float64), torch.tensor([bv], dtype=torch.float64))
        assert (not bool(sp["ok"].item())) and float(sp["solve_rel_res"].item()) >= min_r
    for gv, bv in ((1e200, 1e-100), (1e-200, 1e100)):
        sp_ok = solve_spd_eigh_f64_v80(
            torch.tensor([[gv]], dtype=torch.float64), torch.tensor([bv], dtype=torch.float64)
        )
        assert bool(sp_ok["ok"].item()) and abs(float(sp_ok["solution"].item()) - (bv / gv)) <= 1e-12 * abs(bv / gv)

    # R10-06 (P1): Push-through ridge rejects cancellation-corrupted feature contractions across all 6 perms
    x_r10 = torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float64)
    for perm in itertools.permutations([1e20, 1.0, -1e20]):
        rr_bad = fit_push_through_down_ridge_v80(
            x_r10, torch.tensor([[v] for v in perm], dtype=torch.float64), lambda_scale=0.5
        )
        assert not bool(rr_bad["ok"].item())
    rr_bad2 = fit_push_through_down_ridge_v80(
        x_r10, torch.tensor([[-1e16], [1e16], [1.0]], dtype=torch.float64), lambda_scale=0.5
    )
    assert not bool(rr_bad2["ok"].item())

    # R10-07 (P1): Unicode ideographic full stop & multi-dot abbreviation cross-split fact leakage probes
    _assert_world_disjoint_cases_v80(
        (
            ("The capital of Alpha is 東京.", "東京", "The capital of Alpha is 東京。 Next sentence.", False),
            (
                "The capital of Alpha is New York.",
                "New York",
                "Here. The capital of Alpha is New York。 Another.",
                False,
            ),
            ("The capital of Alpha is N.Y.C.", "N.Y.C.", "See here. The capital of Alpha is N.Y.C. Next.", False),
            ("The capital of Alpha is New York.", "New York", "The capital of Alpha is New York City.", True),
            ("The capital of Alpha is New York.", "New York", "The capital of Alpha is New Yorkshire.", True),
        ),
        prefix="r1007",
        other_split="validation",
    )

    # R10-08 (P1): Terminal Fisher mixed-scale RMSNorm coordinate underflow witness rejects across 1e170..1e300
    for exp_w in (170, 180, 200, 300):
        tf_uf = fit_terminal_fisher_32atoms_v80(
            torch.tensor([[10.0**exp_w, 0.0]], dtype=torch.float64),
            torch.tensor([[10.0**exp_w, 10.0 ** (-exp_w)]], dtype=torch.float64),
            torch.tensor([[1.0]], dtype=torch.float64),
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
            torch.tensor([1.0, 10.0**exp_w], dtype=torch.float64),
            torch.tensor([[1.0, 0.0], [0.0, 10.0**exp_w]], dtype=torch.float64),
            rms_eps=1e-6,
            vocab_tile=1,
            use_cuda_graph=False,
        )
        assert not bool(tf_uf["ok"].item())

    # R10-09 (P1) & R10-10 Survivor 3: Exact Kulisch int64 bootstrap eliminates within-band sign reversal!
    sign_vals = [-1.0000000000000002e20, -1e20, 1e20, 1e20, 1.0]
    st5 = torch.zeros((5,), dtype=torch.long)
    c1_5, cm_5 = torch.zeros((5,), dtype=torch.long), torch.arange(5, dtype=torch.long)
    for perm_v in (sign_vals, list(reversed(sign_vals)), [1e20, -1.0000000000000002e20, 1.0, 1e20, -1e20]):
        tv = torch.tensor(perm_v, dtype=torch.float64)
        b1 = gpu_stratified_cluster_bootstrap_v80(tv, st5, cluster_ids=c1_5, n_boot=16, seed=1)
        bm = gpu_stratified_cluster_bootstrap_v80(tv, st5, cluster_ids=cm_5, n_boot=16, seed=1)
        assert abs(b1["point_mean"] - (-3276.6)) <= 1e-10 and abs(b1["lcb_one_sided"] - (-3276.6)) <= 1e-10
        assert abs(b1["ucb_one_sided"] - (-3276.6)) <= 1e-10 and abs(bm["point_mean"] - (-3276.6)) <= 1e-10
    unit_v = torch.tensor([-1.0000000000000002, -1.0, 1.0, 1.0, 1e-20], dtype=torch.float64)
    bu1 = gpu_stratified_cluster_bootstrap_v80(unit_v, st5, cluster_ids=c1_5, n_boot=16, seed=1)
    bum = gpu_stratified_cluster_bootstrap_v80(unit_v, st5, cluster_ids=cm_5, n_boot=16, seed=1)
    assert abs(bu1["point_mean"] - (-4.440692098500626e-17)) <= 1e-29 and bu1["ucb_one_sided"] < 0.0
    assert abs(bum["point_mean"] - (-4.440692098500626e-17)) <= 1e-29
    # Multi-stratum unequal C_s extreme dynamic range
    ms_v = torch.tensor([-1.0000000000000002e20, -1e20, 1e20, 1e20, 1.0, 1e150, 1e-150, -1e150], dtype=torch.float64)
    b_ms = gpu_stratified_cluster_bootstrap_v80(ms_v, torch.tensor([0, 0, 0, 0, 0, 1, 1, 1]), n_boot=16, seed=1)
    assert abs(b_ms["point_mean"] - (-1638.3)) <= 1e-10

    # R10-10 Survivor 1 killer: exact downward nextafter rounding at certificates.py _finalize_kl_certs_v80
    fin_out = _finalize_kl_certs_v80(
        w=torch.tensor([1.0], dtype=torch.float64),
        w_ok=torch.tensor(True),
        in_fin=torch.tensor(True),
        kl_q_rows=torch.tensor([2.0], dtype=torch.float64),
        kl_c_rows=torch.tensor([1.0], dtype=torch.float64),
        lin_rows=torch.tensor([1.0], dtype=torch.float64),
        d_q_c_rows=torch.tensor([0.0], dtype=torch.float64),
        var_d_q=torch.tensor([0.0], dtype=torch.float64),
        osc_rows=torch.tensor([0.0], dtype=torch.float64),
        tail_underflow=torch.tensor([False]),
        lin_abs_rows=torch.tensor([1.0], dtype=torch.float64),
        kl_d_rows=None,
        direct_fin=torch.tensor(True),
        v_sz=1,
    )
    pad1 = 1024.0 * _EPS_F64
    rho_raw_exp = (1.0 - pad1) / (2.0 + 2.0 * pad1)
    rho_got = float(fin_out["rho_cert"].item())
    assert bool(fin_out["rho_cert_valid"].item())
    assert rho_got == math.nextafter(rho_raw_exp, -math.inf) and rho_got < rho_raw_exp
    fin_v = _finalize_kl_certs_v80(
        w=torch.tensor([1.0], dtype=torch.float64),
        w_ok=torch.tensor(True),
        in_fin=torch.tensor(True),
        kl_q_rows=torch.tensor([2.0], dtype=torch.float64),
        kl_c_rows=torch.tensor([1.0], dtype=torch.float64),
        lin_rows=torch.tensor([1.0], dtype=torch.float64),
        d_q_c_rows=torch.tensor([0.0], dtype=torch.float64),
        var_d_q=torch.tensor([0.0], dtype=torch.float64),
        osc_rows=torch.tensor([0.0], dtype=torch.float64),
        tail_underflow=torch.tensor([False]),
        lin_abs_rows=torch.tensor([1.0], dtype=torch.float64),
        kl_d_rows=None,
        direct_fin=torch.tensor(True),
        v_sz=65_536,
    )
    assert float(fin_v["cert_gain_lower"].item()) == 1.0 - (4.0 * 65_536.0 * _EPS_F64)

    # R10-10 Survivor 2 killer: explicit verified_ok is True check at stats_and_gates.py evaluate_upscaling_gates_v80
    with monkeypatch.context() as mp10:
        mp10.setenv("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
        mp10.setenv("CUBLAS_EMULATION_STRATEGY", "performant")
        mp10.setattr(torch.cuda, "is_available", lambda: True)
        m10 = "0123456789abcdef" * 4
        s10 = {
            "calibration": "123456789abcdef0" * 4,
            "validation": "23456789abcdef01" * 4,
            "evaluation": "3456789abcdef012" * 4,
        }
        tok10 = _mint_live_execution_token_v80(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            revision="a09a35458c702b33eeacc393d103063234e8bc28",
            manifest_sha256=m10,
            split_sha256=s10,
            vocab_size=152_064,
            d_model=3584,
            n_layers=28,
            post_tokenization_quotas_satisfied=True,
            corpus_disjoint_ok=True,
            ozaki_fp64_env_ok=True,
        )
        assert isinstance(tok10, str)
        try:
            panel10 = {
                "composite_task_diff_lcb": 0.05,
                "protected_vs_direct_lcbs": {"scaffold": 0.01, "world": 0.01},
                "protected_vs_dense_lcbs": {"scaffold": 0.01, "world": 0.01},
                "closed_book_vs_direct_lcb": 0.01,
                "calibration_increase_ucb": 0.001,
            }
            p_sha10 = hashlib.sha256(
                json.dumps(panel10, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            prov10 = {
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
                "manifest_sha256": m10,
                "split_sha256": s10,
                "post_tokenization_quotas_satisfied": True,
                "corpus_disjoint_ok": True,
                "ozaki_fp64_env_ok": True,
                "capability_panel_sha256": p_sha10,
                "runtime_attestation_token": tok10,
            }
            ok10, _ = authenticate_live_evidence_v80(
                synthetic_verification_only=False,
                synthetic_model_detected=False,
                device_type="cuda",
                cuda_available=True,
                vocab_size=152_064,
                d_model=3584,
                n_layers=28,
                n_eval_clusters=1761,
                n_eval_strata=4,
                capability_panel_metrics=panel10,
                live_evidence_provenance=prov10,
            )
            gate10_kw: dict[str, Any] = {
                "kl_base": 1.0,
                "kl_direct": 0.9,
                "kl_cand": 0.2,
                "three_way_matched": True,
                "kl_cut_diff_ucb": -0.1,
                "kl_half_rec_lcb": 0.1,
                "composite_task_diff_lcb": 0.05,
                "protected_vs_direct_lcbs": {"scaffold": 0.01, "world": 0.01},
                "protected_vs_dense_lcbs": {"scaffold": 0.01, "world": 0.01},
                "closed_book_vs_direct_lcb": 0.01,
                "calibration_increase_ucb": 0.001,
                "live_evidence_authenticated": True,
            }
            assert (
                ok10 and evaluate_upscaling_gates_v80(**gate10_kw, runtime_attestation_token=tok10)["verdict"] == "PASS"
            )
            # Flip ONLY verified_ok=False while keeping all other verified_* fields intact -> gate MUST reject PASS!
            _LIVE_EXEC_TOKENS_V80[tok10]["verified_ok"] = False
            g_unv = evaluate_upscaling_gates_v80(**gate10_kw, runtime_attestation_token=tok10)
            assert (not g_unv["passed"]) and g_unv["verdict"] == "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"
        finally:
            _LIVE_EXEC_TOKENS_V80.pop(tok10, None)


def test_r11_01_to_10_regressions_and_mutant_killers() -> None:
    """Close ALL 9 Round 11 findings (R11-01..R11-04, R11-06..R11-10) & kill all 6 prior R11 surviving mutants."""
    # R11-01: Signed A7 mantissa-exponent interaction (exact -6.696592404520195e-67, not 0.0!) + cross_uf guard
    zt_a7 = torch.tensor([[0.0, 0.0, -1e18]], dtype=torch.float64)
    za_a7 = torch.tensor([[0.0, 0.0, -75.0]], dtype=torch.float64)
    zc_a7 = torch.tensor([[0.0, 1e-33, -75.0]], dtype=torch.float64)
    a7_out = compute_signed_a7_interaction_v80(zt_a7, za_a7, zc_a7)
    assert bool(a7_out["weights_valid"].item())
    assert abs(float(a7_out["signed_cross_term"].item()) - (-6.696592404520195e-67)) <= 1e-76
    assert float(a7_out["raw_identity_residual"].item()) <= 1e-47
    # Underflow in (a - p) * tca fails closed (cross_uf killer)
    a7_uf = compute_signed_a7_interaction_v80(
        zt_a7,
        torch.tensor([[0.0, 0.0, -700.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1e-100, -700.0]], dtype=torch.float64),
    )
    assert not bool(a7_uf["weights_valid"].item())

    # R11-02 (P0): Cancelling-tail convex dual at -511/-512 (exact 106-bit Cody-Waite + full err_p_rel/s_err_u/quad)
    zt_d = torch.tensor([[511.0, 511.0, -8e-19], [512.0, 512.0, -8e-19]], dtype=torch.float64)
    zr_d = torch.tensor([[511.0, 511.0, 0.0], [512.0, 512.0, 0.0]], dtype=torch.float64)
    des_d = torch.tensor(
        [
            [[0.0], [0.0], [-1e-34]],
            [[0.0], [0.0], [2.7182818284588903e-34]],
        ],
        dtype=torch.float64,
    )
    dual_r11 = compute_convex_dual_upper_bound_v80(zt_d, zr_d, des_d, radius=1.0)
    assert bool(dual_r11["weights_valid"].item())
    assert abs(float(dual_r11["dual_grad_norm"].item()) - 1.3564563019619823e-288) <= 1e-292
    assert float(dual_r11["upper_bound_gain"].item()) >= 1.3547362066630087e-288
    # Exact math.e ratio where computed gradient cancels near 0 MUST STILL maintain sound error-bounded upper bound!
    des_e = torch.tensor(
        [
            [[0.0], [0.0], [-1e-34]],
            [[0.0], [0.0], [math.e * 1e-34]],
        ],
        dtype=torch.float64,
    )
    dual_e = compute_convex_dual_upper_bound_v80(zt_d, zr_d, des_e, radius=1.0)
    assert bool(dual_e["weights_valid"].item()) and float(dual_e["upper_bound_gain"].item()) >= 1e-287

    # R11-03: C2 exact power-of-2 prescaled Schur (no false zero at 1e-140) + standalone current/joint + c2_uf
    c2_r11 = fit_temporal_lag_c2_v80(
        torch.tensor([[1e-140], [0.0]], dtype=torch.float64),
        torch.tensor([[0.0], [1e-140]], dtype=torch.float64),
        torch.tensor([[1e150], [1e-40]], dtype=torch.float64),
        lambda_scale=1e-268,
        use_cuda_graph=False,
    )
    assert bool(c2_r11["ok"].item())
    assert abs(float(c2_r11["raw_innovation"].item()) - 7.5e-81) <= 1e-90
    assert abs(float(c2_r11["penalized_innovation"].item()) - 5.0e-81) <= 1e-90
    assert abs(float(c2_r11["w_z"][0, 0].item()) - 5e99) <= 1e88
    # R10 wrong-sign witness: standalone current_gain & joint_gain exact to 12+ digits
    c2_cur = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1e-12]], dtype=torch.float64),
        torch.tensor([[1e-12], [1e-12]], dtype=torch.float64),
        lambda_scale=0.4,
        use_cuda_graph=False,
    )
    assert bool(c2_cur["ok"].item())
    cur_exp = (1.0 + 0.8) / (1.4 * 1.4) * 1e-24
    assert abs(float(c2_cur["current_gain"].item()) - cur_exp) <= 1e-35
    assert abs(float(c2_cur["joint_gain"].item()) - (cur_exp + float(c2_cur["raw_innovation"].item()))) <= 1e-35
    # Unique c2_uf killer: 2-col X with normal col 0 & subnormal col 1 (1e-170) fails ONLY via c2_uf!
    c2_uf = fit_temporal_lag_c2_v80(
        torch.tensor([[1.0, 1e-170], [0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        torch.tensor([[1.0], [1.0]], dtype=torch.float64),
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert not bool(c2_uf["ok"].item())
    c2_cur_uf = fit_temporal_lag_c2_v80(
        torch.tensor([[1e-140], [0.0]], dtype=torch.float64),
        torch.tensor([[0.0], [1e100]], dtype=torch.float64),
        torch.tensor([[1e-100], [1e-100]], dtype=torch.float64),
        lambda_scale=1e-280,
        use_cuda_graph=False,
    )
    assert not bool(c2_cur_uf["ok"].item())

    # R11-04 & R11-10 Survivor #1: C1 per-column underflow + rank-k spectral noise + unique xtx_uf_l killer
    eye2 = torch.eye(2, dtype=torch.float64)
    for y_bad in (
        torch.tensor([[1e154, 0.0, 0.0], [0.0, 0.0, 1e-10]], dtype=torch.float64),
        torch.tensor([[1e20, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64),
    ):
        c1_bad = fit_shared_dictionary_c1_v80([eye2], [y_bad], rank=2, lambda_scale=0.5, use_cuda_graph=False)
        assert not bool(c1_bad["ok"].item()) and not bool(c1_bad["spectral_certified"].item())
    # Unique R11-10 Survivor #1 killer: removing xtx_uf_l lets subnormal x^T x column slip through at rank=1!
    c1_xtx_uf = fit_shared_dictionary_c1_v80(
        [torch.tensor([[1.0, 1e-170]], dtype=torch.float64)],
        [torch.tensor([[1.0, 0.0]], dtype=torch.float64)],
        rank=1,
        lambda_scale=0.5,
        use_cuda_graph=False,
    )
    assert not bool(c1_xtx_uf["ok"].item())

    # R11-06 & R11-10 Survivors #2/#3: Ridge exact power-of-2 prescaled tiles + a_u_uf + quad_resolved killers
    x_sub = torch.full((1, 3), 1.6e-162, dtype=torch.float64)
    y_sub = torch.tensor([[1e150]], dtype=torch.float64)
    for ft in (1, 3):
        rg_sub = fit_push_through_down_ridge_v80(x_sub, y_sub, lambda_scale=0.5, feature_tile=ft, use_cuda_graph=False)
        assert bool(rg_sub["ok"].item())
        assert abs(float(rg_sub["quadratic_gain"].item()) - 3.072e-11) <= 1e-22
        assert torch.allclose(
            rg_sub["delta_down"], torch.full((1, 3), 3.2, dtype=torch.float64), rtol=1e-12, atol=1e-12
        )
    # Unique R11-10 Survivor #2 killer: mixed-scale tile underflow fails closed (kills removing a_u_uf!)
    rg_auf = fit_push_through_down_ridge_v80(
        torch.tensor([[1.0, 1.6e-162]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
        lambda_scale=0.5,
        feature_tile=1,
        use_cuda_graph=False,
    )
    assert not bool(rg_auf["ok"].item())
    # Unique R11-10 Survivor #3 killer: huge target cancellation fails closed (kills removing quad_resolved!)
    rg_qres = fit_push_through_down_ridge_v80(
        torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float64),
        torch.tensor([[1e8], [-1e8], [1.0]], dtype=torch.float64),
        lambda_scale=0.5,
        feature_tile=1,
        use_cuda_graph=False,
    )
    assert not bool(rg_qres["ok"].item())
    # Ridge gain underflow fails closed (out_scale_ok killer: X=1e-162, Y=1e-100 -> exact gain ~1e-501)
    rg_guf = fit_push_through_down_ridge_v80(
        torch.full((1, 3), 1.6e-162, dtype=torch.float64),
        torch.tensor([[1e-100]], dtype=torch.float64),
        lambda_scale=0.5,
        feature_tile=1,
        use_cuda_graph=False,
    )
    assert not bool(rg_guf["ok"].item())

    # R11-07 & R11-10 Survivor #4: Unicode Po sentinel pre-NFKD + multi-dot + long dotted abbreviations up to 16
    _assert_world_disjoint_cases_v80(
        (
            (
                "The capital of Alpha is A. B. C. D. E.",
                "A. B. C. D. E.",
                "Note. The capital of Alpha is A. B. C. D. E. End.",
                False,
            ),
            ("The capital of Alpha is Lahore.", "Lahore", "The capital of Alpha is Lahore\u06d4 Next sentence.", False),
            (
                "The capital of Alpha is \u4e16\u754c.",
                "\u4e16\u754c",
                "The capital of Alpha is \u4e16\u754c\uff0e\u548c\u5e73",
                False,
            ),
            (
                "The capital of Alpha is \u4e16\u754c.",
                "\u4e16\u754c",
                "The capital of Alpha is \u4e16\u754c\u2026\u548c\u5e73",
                False,
            ),
            ("The capital of Alpha is Beta.", "Beta", "The capital of Alpha is Beta...Gamma", False),
            ("The capital of Alpha is New York.", "New York", "The capital of Alpha is New York City.", True),
            ("The capital of Alpha is New York.", "New York", "The capital of Alpha is New Yorkshire.", True),
            ("The flag of Alpha is red.", "red", "The color of Beta is blue.", True),
        ),
        prefix="r1107",
        other_split="validation",
        base_seed="r11_base",
    )

    # R11-08 & R11-10 Survivor #5: Terminal Fisher v_uf scale-equivalent atom + unique nt_uf killer
    tf_vuf = fit_terminal_fisher_32atoms_v80(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1e200]], dtype=torch.float64),
        torch.tensor([[0.0], [1e-200]], dtype=torch.float64),
        torch.tensor([1.0, 1e-200], dtype=torch.float64),
        torch.tensor([[0.0, 0.0], [0.0, 1e200]], dtype=torch.float64),
        rms_eps=1.0,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert not bool(tf_vuf["ok"].item())
    tf_ntuf = fit_terminal_fisher_32atoms_v80(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1e-200]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor([[0.0, 0.0], [0.0, 1e-200]], dtype=torch.float64),
        rms_eps=1.0,
        vocab_tile=1,
        use_cuda_graph=False,
    )
    assert not bool(tf_ntuf["ok"].item())

    # R11-09 & R11-10 Survivor #6: 75-limb Kogge-Stone Kulisch + 210-bit deferred-division stratified bootstrap
    st3 = torch.tensor([0, 0, 0], dtype=torch.long)
    c1_3 = torch.tensor([0, 0, 0], dtype=torch.long)
    c3_3 = torch.tensor([0, 1, 2], dtype=torch.long)
    for vals, exp_m, tol in (
        ([1e200, 1e-200, -1e200], 1e-200 / 3.0, 1e-215),
        ([2.0**1000, 2.0**-1000, -(2.0**1000)], (2.0**-1000) / 3.0, 1e-316),
        ([-(2.0**1000), -(2.0**-1000), 2.0**1000], -(2.0**-1000) / 3.0, 1e-316),
        ([5e-324, 5e-324, 5e-324], 5e-324, 0.0),
    ):
        vt = torch.tensor(vals, dtype=torch.float64)
        for cid in (c1_3, c3_3):
            b_ex = gpu_stratified_cluster_bootstrap_v80(vt, st3, cluster_ids=cid, n_boot=16, seed=1)
            assert abs(b_ex["point_mean"] - exp_m) <= tol
            if cid is c1_3:
                assert abs(b_ex["lcb_one_sided"] - exp_m) <= tol and abs(b_ex["ucb_one_sided"] - exp_m) <= tol
    b_max = gpu_stratified_cluster_bootstrap_v80(
        torch.tensor([1e308, 1e308], dtype=torch.float64),
        torch.tensor([0, 0], dtype=torch.long),
        cluster_ids=torch.tensor([0, 0], dtype=torch.long),
        n_boot=16,
        seed=1,
    )
    assert b_max["point_mean"] == 1e308 and b_max["lcb_one_sided"] == 1e308 and b_max["ucb_one_sided"] == 1e308
    # Astra R11-09 Part B: ordinary-scale tie rounding sign-reversal witness (exact +2^-54/3, 0 ULP!)
    b_tie = gpu_stratified_cluster_bootstrap_v80(
        torch.tensor([1.0, math.nextafter(1.0, math.inf), -1.0, -(2.0**-54)], dtype=torch.float64),
        torch.tensor([0, 0, 1, 2], dtype=torch.long),
        cluster_ids=torch.tensor([0, 0, 1, 2], dtype=torch.long),
        n_boot=32,
        seed=1,
    )
    exp_tie = (2.0**-54) / 3.0
    assert b_tie["point_mean"] == exp_tie and b_tie["lcb_one_sided"] == exp_tie and b_tie["ucb_one_sided"] == exp_tie
    # Repeating 1/3 107-bit cross-stratum cancellation witness (kills dropping 5-chunk deferred quotient limbs!)
    b_rep = gpu_stratified_cluster_bootstrap_v80(
        torch.tensor([1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 2.0**-108], dtype=torch.float64),
        torch.tensor([0, 0, 0, 1, 1, 1, 2], dtype=torch.long),
        cluster_ids=torch.tensor([0, 0, 0, 1, 1, 1, 2], dtype=torch.long),
        n_boot=16,
        seed=1,
    )
    exp_rep = (2.0**-108) / 3.0
    assert b_rep["point_mean"] == exp_rep and b_rep["lcb_one_sided"] == exp_rep and b_rep["ucb_one_sided"] == exp_rep


def _assert_world_disjoint_cases_v80(
    cases: tuple[tuple[str, str, str, bool], ...],
    prefix: str,
    *,
    other_split: str = "validation",
    base_seed: str | None = None,
) -> None:
    """Assert cross-split fact-leakage disjoint_ok outcomes on a fresh randomized world split."""
    nw = [
        UpscalingItemV80(f"{prefix}_{s}_{k}", f"g_{prefix}_{s}_{k}", s, "d", f"U {prefix} {s} {k}?", f"a_{k}")
        for s in ("reasoning", "code", "scaffold")
        for k in range(6)
    ]
    facts = [(f"Ent_{prefix}_{i}", "color", f"Val_{prefix}_{i}") for i in range(6)]
    kw = {} if base_seed is None else {"seed": base_seed}
    wp = [it for g in build_randomized_world_controls_v80(facts, **kw) for it in g.items]
    sp = build_locked_disjoint_splits_v80(
        nw + wp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    gf = {g.group_id: (g.entity, g.attribute, g.true_value) for g in build_randomized_world_controls_v80(facts, **kw)}
    cw = [
        it
        for sn in ("calibration", "validation", "evaluation")
        for g in build_randomized_world_controls_v80(
            [gf[gid] for gid in sorted({x.group_id for x in sp["splits"][sn] if x.stratum == "world"})],
            seed=f"{prefix}_{sn}",
        )
        for it in g.items
    ]
    cr = build_locked_disjoint_splits_v80(
        nw + cw, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
    )
    other_u = [
        x.item_id for x in cr["splits"][other_split] if x.stratum == "world" and x.condition == "unrelated_fact"
    ][0]
    ev_r = [x for x in cr["splits"]["evaluation"] if x.stratum == "world" and x.condition == "relevant_fact"][0]
    for orig_c, ans_c, other_c, exp_d in cases:
        tamp = [
            UpscalingItemV80(
                x.item_id,
                x.group_id,
                x.stratum,
                x.dataset,
                f"Context: {orig_c if x.item_id == ev_r.item_id else other_c} Question: What?",
                ans_c if x.item_id == ev_r.item_id else x.reference_answer,
                x.condition,
            )
            if x.item_id in (ev_r.item_id, other_u)
            else x
            for x in (nw + cw)
        ]
        got_d = build_locked_disjoint_splits_v80(
            tamp, n_cal_groups_per_stratum=2, n_val_groups_per_stratum=2, n_eval_groups_per_stratum=2
        )["disjoint_ok"]
        assert got_d is exp_d, f"Expected disjoint_ok={exp_d} for {orig_c!r} vs {other_c!r}"


def test_r12_01_to_11_regressions_and_mutant_killers() -> None:
    """Close ALL 11 Round 12 findings (R12-01..R12-11) & kill named Astra R12 guard mutations."""
    from fractions import Fraction

    def _t(x: Any) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.float64)

    eye2, eye3 = torch.eye(2, dtype=torch.float64), torch.eye(3, dtype=torch.float64)

    # R12-01 (P0): Nonfinite shifted logits at H=1e308 MUST fail closed (never UB=0.0 with weights_valid=True!)
    big_h = 1e308
    for n_r in (1, 2):
        d_inf = compute_convex_dual_upper_bound_v80(
            _t([[big_h, 0.0, -big_h]] * n_r),
            _t([[big_h, big_h, -big_h]] * n_r),
            _t([[[0.0], [-big_h], [0.0]]] * n_r),
            1.0,
        )
        assert (not bool(d_inf["weights_valid"].item())) and math.isnan(float(d_inf["upper_bound_gain"].item()))
    d_fin = compute_convex_dual_upper_bound_v80(
        _t([[0.8e308, 0.0, -0.8e308]]), _t([[0.8e308, 0.8e308, -0.8e308]]), _t([[[0.0], [-0.8e308], [0.0]]]), 1.0
    )
    assert bool(d_fin["weights_valid"].item()) and float(d_fin["upper_bound_gain"].item()) >= 0.6931471805599453
    assert not bool(
        compute_convex_dual_upper_bound_v80(
            _t([[0.8e308, 0.0, -0.8e308]]), _t([[-0.8e308, 0.0, 0.8e308]]), _t([[[0.0], [1.0], [0.0]]]), 1.0
        )["weights_valid"].item()
    )
    z_bh, z_b2, z0 = _t([[big_h, 0.0, -big_h]]), _t([[big_h, big_h, -big_h]]), _t([[0.0, 0.0, 0.0]])
    assert not bool(exact_kl_gain_and_certs_v80(z_bh, z_b2, z_bh)["bounds_valid"].item())
    assert not bool(exact_kl_gain_and_certs_v80(z0, z0, z0, z_direct=z_bh)["bounds_valid"].item())
    assert not bool(tiled_kl_and_certs_from_hidden_v80(z_bh, z_b2, z_bh, eye3, vocab_tile=1)["bounds_valid"].item())
    # R12-11: s_err_sc dominant error slack killer (deep -500 tail drives err_p_rel >> 64*eps on active coord 1)
    d_serr = compute_convex_dual_upper_bound_v80(
        _t([[0.0, 0.0, -500.0]]), _t([[0.0, 0.0, -500.0 + 1e-10]]), _t([[[0.0], [1e220], [0.0]]]), 1.0
    )
    assert bool(d_serr["weights_valid"].item())
    assert float(d_serr["support_slack"].item()) - float(d_serr["dual_grad_norm"].item()) > 1e-12 * float(
        d_serr["dual_grad_norm"].item()
    )

    # R12-02 (P1): 4-term double-double shifted difference preserves 2^-107 signal across dense & tiled KL!
    m_v, a_v = math.nextafter(1.0, 0.0), 2.0**-54
    b_v = math.nextafter(a_v, 0.0)
    zt2, zb2, zc2 = _t([[0.0, 0.0, 0.0]]), _t([[m_v, m_v, b_v]]), _t([[m_v, m_v, a_v]])
    for res2 in (
        exact_kl_gain_and_certs_v80(zt2, zb2, zc2),
        tiled_kl_and_certs_from_hidden_v80(zt2, zb2, zc2, eye3, vocab_tile=1),
        tiled_kl_and_certs_from_hidden_v80(zt2, zb2, zc2, eye3, vocab_tile=2),
    ):
        assert bool(res2["bounds_valid"].item()) and bool(res2["rho_cert_valid"].item())
        assert abs(float(res2["d_q_c_mean"].item()) - 2.492110369976685e-66) <= 1e-76
        assert abs(float(res2["exact_gain"].item()) - 1.096830537607373e-33) <= 1e-43
        assert float(res2["b_plus_mean"].item()) >= float(res2["d_q_c_mean"].item())

    # R12-03 (P1): Signed A7 exact 0.3641753271487436648 in dense & tiled (tiles 1 & 2) + perturbed fail-closed
    zt3, za3, zc3 = _t([[1.0, 0.0, 0.0]]), _t([[0.0, 1.0, 0.0]]), _t([[0.0, 2.0, -1e18]])
    for zt_a, za_a, zc_a, exp_a in (
        (zt3, za3, zc3, 0.3641753271487436648),
        (
            _t([[1.0, 0.0, 10.0]]),
            _t([[0.0, 1.0, 10.0]]),
            _t([[0.0, 2.0, -1e18]]),
            (math.e - 1.0) / (math.exp(10.0) + math.e + 1.0),
        ),
    ):
        a7_r = compute_signed_a7_interaction_v80(zt_a, za_a, zc_a)
        assert bool(a7_r["weights_valid"].item()) and abs(float(a7_r["signed_cross_term"].item()) - exp_a) <= 1e-15
        assert abs(float(exact_kl_gain_and_certs_v80(zt_a, za_a, zc_a)["signed_a7_cross"].item()) - exp_a) <= 1e-15
        for vt in (1, 2):
            t_a7 = tiled_kl_and_certs_from_hidden_v80(zt_a, za_a, zc_a, eye3, vocab_tile=vt)
            assert abs(float(t_a7["signed_a7_cross"].item()) - exp_a) <= 1e-15
    assert not bool(compute_signed_a7_interaction_v80(zt3, _t([[0.0, 1.0 + 1e-15, 0.0]]), zc3)["weights_valid"].item())

    # R12-04 (P1) & R12-11: C2 cancelled X^T Y + individual C2 underflow killers (z^Tz, x^Ty_u)
    x4, z4 = [[1.0], [1.0], [1.0], [0.0]], [[0.0], [0.0], [0.0], [1.0]]
    for xv, zv, yv in (
        (x4, z4, [[1e16], [1.0], [-1e16], [2.0]]),
        (x4, z4, [[1e16], [1.0], [-1e16], [1e12]]),
        (x4, z4, [[1e16, 1e16], [1.0, 1e16], [-1e16, -2e16], [1e27, 0.0]]),
        (x4, z4, [[1.0], [1.0 + 2.0**-52], [-2.0], [1e12]]),
        ([[1.0], [0.0]], [[0.0, 0.0], [1.0, 1e-170]], [[1.0], [1.0]]),
        ([[1e-100], [0.0]], [[0.0], [1.0]], [[1e-240], [1.0]]),
    ):
        assert not bool(
            fit_temporal_lag_c2_v80(_t(xv), _t(zv), _t(yv), lambda_scale=0.5, use_cuda_graph=False)["ok"].item()
        )

    # R12-05 (P1): C1 erased rank-2 & rank-3 eigenvalues rejected; genuine exact rank-1 accepted!
    for xm, ym, rk, exp_ok in (
        (eye2, _t([[1e20, 1e20, 1e20, 1e20], [0.0, 1.0, -1.0, 0.0]]), 2, False),
        (eye3, _t([[1e20, 1e20, 1e20, 1e20], [1e10, -1e10, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]]), 3, False),
        (eye2, _t([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]), 2, True),
        (eye2, _t([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]), 2, True),
    ):
        c1_r = fit_shared_dictionary_c1_v80([xm], [ym], rank=rk, lambda_scale=0.5, use_cuda_graph=False)
        assert bool(c1_r["ok"].item()) is exp_ok and bool(c1_r["spectral_certified"].item()) is exp_ok

    # R12-06 (P1): Ridge X=[[1.35e154]], Y=[[1]], lam=0.5 preserves finite reg 9.1125e307 & gain 8/9; lam=2 fails closed
    rg6 = fit_push_through_down_ridge_v80(_t([[1.35e154]]), _t([[1.0]]), lambda_scale=0.5, use_cuda_graph=False)
    assert bool(rg6["ok"].item()) and abs(float(rg6["lam"].item()) - 9.1125e307) <= 1e295
    assert abs(float(rg6["delta_down"][0, 0].item()) - 4.938271604938272e-155) <= 1e-167
    assert abs(float(rg6["quadratic_gain"].item()) - (8.0 / 9.0)) <= 1e-12
    assert not bool(
        fit_push_through_down_ridge_v80(_t([[1.35e154]]), _t([[1.0]]), lambda_scale=2.0, use_cuda_graph=False)[
            "ok"
        ].item()
    )

    # R12-07 (P1): Uncapped O(L) corpus boundary matcher (17/26-seg abbrev, smart quotes, CJK brackets, em-dash, CR)
    ab17, ab26 = " ".join(f"{chr(65 + i)}." for i in range(17)), " ".join(f"{chr(65 + i)}." for i in range(26))
    cb = "The capital of Alpha is Beta."
    _assert_world_disjoint_cases_v80(
        (
            (f"The capital of Alpha is {ab17}", ab17, f"Intro. The capital of Alpha is {ab17} End.", False),
            (f"The capital of Alpha is {ab26}", ab26, f"Intro. The capital of Alpha is {ab26} End.", False),
            (cb, "Beta", f"He wrote \u201c{cb}\u201d Next.", False),
            (cb, "Beta", "The capital of Alpha is Beta\u2028Next.", False),
            (cb, "Beta", "The capital of Alpha is Beta\u2029Next.", False),
            (cb, "Beta", "The capital of Alpha is Beta\rNext.", False),
            (cb, "Beta", f"He wrote \u300c{cb}\u300d Next.", False),
            (cb, "Beta", "The capital of Alpha is Beta\u2014Next.", False),
            ("The capital of Alpha is New York.", "New York", "The capital of Alpha is New York City.", True),
        ),
        prefix="r1207",
        other_split="calibration",
        base_seed="r12b",
    )

    # R12-08 (P1) & R12-11: TF cancellation, subnormal rho_f <= 1, AND unique hv_uf / atom_uf / d_uf / u_sq_uf killers!
    h10, h20, g11 = [[1.0, 0.0]], [[2.0, 0.0]], [1.0, 1.0]
    v200 = [[1.0, 0.0], [0.0, 1e-200]]
    for hb_v, ht_v, am_v, dr_v, gm_v, hd_v in (
        (
            [[0.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0]],
            [[float(2**60)]],
            [[1.0], [2.0**-60], [-1.0]],
            [1.0] * 3,
            [[0.0] * 3, [1.0] * 3],
        ),
        ([[0.0, 0.0]], [[0.0, 1e-160]], [[1.0]], [[0.0], [1.0]], g11, [[0.0, 0.0], [0.0, 1.0]]),
        ([[0.0, 0.0]], [[0.0, 1e-150]], [[1.0]], [[0.0], [1.0]], g11, [[0.0, 0.0], [0.0, 1.0]]),
        ([[1e-200, 0.0]], [[0.0, 1.0]], [[1.0]], [[1e-200], [1.0]], [1e200, 1.0], [[0.0, 0.0], [1.0, 1.0]]),
        (h10, h20, [[1.0, 1.0]], v200, g11, [[0.0, 0.0], [2.0, 2e-200]]),
        (h10, h20, [[1.0, 1e-200]], v200, g11, [[0.0, 0.0], [2.0, 2.0]]),
    ):
        tf_r = fit_terminal_fisher_32atoms_v80(
            _t(hb_v), _t(ht_v), _t(am_v), _t(dr_v), _t(gm_v), _t(hd_v), rms_eps=1.0, vocab_tile=1, use_cuda_graph=False
        )
        assert (not bool(tf_r["ok"].item())) and float(tf_r["rho_f"].item()) <= 1.0

    # R12-09 & R12-10 (P1): Exact-LCM 0-ULP RNE across all 24 perms, prime LCM>2^32 Fraction fallback & chunked FakeCUDA
    r1209_items = [(-1.0, 0, 0), (-(2.0**-220), 0, 0), (0.5, 1, 1), (2.0**-222, 2, 2)]
    exp_09 = float(((Fraction(-1) + Fraction(-(2.0**-220))) / 2 + Fraction(1, 2) + Fraction(2.0**-222)) / 3)
    for perm in itertools.permutations(r1209_items):
        b09 = gpu_stratified_cluster_bootstrap_v80(
            _t([p[0] for p in perm]),
            torch.tensor([p[1] for p in perm], dtype=torch.long),
            cluster_ids=torch.tensor([p[2] for p in perm], dtype=torch.long),
            n_boot=16,
            seed=1,
        )
        assert b09["point_mean"] == exp_09 and b09["lcb_one_sided"] == exp_09 and b09["ucb_one_sided"] == exp_09
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
    vp = [-1.0 if j == 0 else (-(2.0**-220) if j == 1 else 0.0) for p in primes for j in range(p)]
    sp = [i for i, p in enumerate(primes) for _ in range(p)]
    b_pr = gpu_stratified_cluster_bootstrap_v80(
        _t(vp), torch.tensor(sp, dtype=torch.long), cluster_ids=torch.tensor(sp, dtype=torch.long), n_boot=16, seed=7
    )
    assert b_pr["point_mean"] == float(sum((Fraction(-1) + Fraction(-(2.0**-220))) / p for p in primes) / len(primes))
    g_vals = [1e200, -1e200] + [1.0] * 2097 + [2.0**-100]
    cm_g, _, mk_g = stratified_cluster_means_device_v80(
        _t(g_vals), torch.zeros((2100,), dtype=torch.long), torch.zeros((2100,), dtype=torch.long)
    )
    assert float(cm_g[0].item()) == float(sum((Fraction(x) for x in g_vals), Fraction(0)) / 2100) and bool(
        mk_g[0].item()
    )
    # Exact halfway-tie + 2^-252 below_nz sticky bit killer (1.0 + 2^-53 + 2^-252 MUST round UP to nextafter(1.0, inf)!)
    z4l = torch.zeros((4,), dtype=torch.long)
    b_stk = gpu_stratified_cluster_bootstrap_v80(
        _t([2.0, 2.0, 2.0**-51, 2.0**-250]), z4l, cluster_ids=z4l, n_boot=8, seed=1
    )
    assert b_stk["point_mean"] == math.nextafter(1.0, math.inf)
    m_cap = 8192
    with FakeTensorMode(), StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=m_cap * 8) as spy_b:
        dev_c = torch.device("cuda:0")
        v_c = torch.randn((m_cap,), device=dev_c, dtype=torch.float64)
        s_c, c_c = (
            torch.arange(m_cap, device=dev_c, dtype=torch.long) % 4,
            torch.arange(m_cap, device=dev_c, dtype=torch.long) // 4,
        )
        _ = stratified_cluster_means_device_v80(v_c, s_c, c_c)
        _ = _stratified_cluster_bootstrap_device_v80(v_c, s_c, c_c, n_boot=4, alpha=0.05, seed=1, chunk_boot=4)
    assert spy_b.violations == [] and spy_b.op_count > 0

    # Lift pipeline.py branch coverage cleanly above 90% via extra_provenance hook
    mdl12 = build_mini_qwen2_swiglu_v80(vocab_size=32, d_model=8, d_ff=16, n_layers=2, n_heads=2, seed=12)
    b12 = build_synthetic_upscaling_batches_v80(
        vocab_size=32, seq_len=4, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=12
    )
    rep12 = run_neural_upscaling_experiment_v80(
        mdl12,
        b12,
        stage="layer27",
        align=4,
        context_len=32,
        vocab_tile=16,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=2,
        n_boot=16,
        use_cuda_graph=False,
        extra_provenance={"r13_probe": True},
    )
    assert rep12["run_provenance"]["extra"]["r13_probe"] is True
