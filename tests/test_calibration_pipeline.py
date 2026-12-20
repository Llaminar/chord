# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit tests for calibration builder, builder_helpers, audit_core, and reporting."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest
import torch

from chord_v80.calibration import (
    CANONICAL_BEHAVIOR_STATES_V80,
    CalibrationAxisSpec,
    CalibrationRecordV80,
    CalibrationTokenBatchV80,
    UniversalCalibrationConfigV80,
    _TinyDeterministicTokenizerV80,
    audit_calibration_coverage_v80,
    build_universal_calibration_v80,
    export_calibration_report_v80,
    summarize_functional_retention_v80,
)


def _axes5() -> tuple[CalibrationAxisSpec, ...]:
    names = ["code", "math", "json", "multilingual", "prose"]
    return tuple(CalibrationAxisSpec(i, names[i], "f", "m", "short", 2, 64, 0.2, 2, True) for i in range(5))


def _det_feat(sid: int, b: CalibrationTokenBatchV80) -> torch.Tensor:
    ar = b.input_ids.to(device=b.input_ids.device, dtype=torch.float64).unsqueeze(-1) + 1.0
    basis = torch.tensor([0.13, 0.21, 0.34, 0.55], device=b.input_ids.device, dtype=torch.float64).reshape(1, 1, 4)
    return torch.sin(ar * basis + float(sid + 1)) * 0.25


def _make_recs(n_per_axis: int = 6, prefix: str = "pipe") -> tuple[list[CalibrationRecordV80], dict[str, str]]:
    recs: list[CalibrationRecordV80] = []
    vocab_words = [
        "def",
        "return",
        "for",
        "while",
        "if",
        "else",
        "try",
        "except",
        "class",
        "import",
        "lambda",
        "yield",
        "async",
        "await",
        "match",
        "case",
        "SELECT",
        "FROM",
        "WHERE",
        "JOIN",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "omega",
        "sigma",
        "theta",
        "kappa",
        "zeta",
        "eta",
    ]
    for ai in range(5):
        for j in range(n_per_axis):
            idx = ai * n_per_axis + j
            rid = f"{prefix}_{ai}_{j}"
            w0, w1, w2 = (
                vocab_words[idx % len(vocab_words)],
                vocab_words[(idx + 3) % len(vocab_words)],
                vocab_words[(idx + 7) % len(vocab_words)],
            )
            txt = f"{w0} {w1} {w2} {w0} {w2} {w1} {vocab_words[(idx + 11) % len(vocab_words)]}"
            recs.append(
                CalibrationRecordV80(
                    rid,
                    txt,
                    ai,
                    f"src_{rid}",
                    prompt=f"p_{w2} {w1} {w0}",
                    content_sha256=hashlib.sha256(txt.encode()).hexdigest(),
                )
            )
    exp_sp = {r.record_id: ("cal" if i % 6 < 4 else ("val" if i % 6 == 4 else "eval")) for i, r in enumerate(recs)}
    return recs, exp_sp


def _cfg(**kw):
    d = dict(
        hub_name="pipe_test",
        hidden_size=4,
        vocab_size=48,
        ops_length=0,
        device="cpu",
        vocab_chunk_size=8,
        context_chunk_size=4,
        candidate_chunk_size=8,
        min_rows_per_cell=2,
        max_selected_feature_rows=64,
        max_context_tokens=32,
        innovation_delta=0.2,
        jacobi_sweeps=8,
        hedge_rounds=6,
        self_test_only=True,
    )
    d.update(kw)
    return UniversalCalibrationConfigV80(**d)


def test_builder_streaming_exposure_rollouts_and_reporting() -> None:
    tok = _TinyDeterministicTokenizerV80(48)
    recs, exp_sp = _make_recs()
    to_id = CANONICAL_BEHAVIOR_STATES_V80.index("tool_open")
    ta_id = CANONICAL_BEHAVIOR_STATES_V80.index("tool_arguments")
    tc_id = CANONICAL_BEHAVIOR_STATES_V80.index("tool_close")

    # 1. Stage-streamed 2-stage build + valid rollout + exposure floors + reference_records + target_tokenizer
    def _valid_ro(b, **_k):
        bsz = int(b.input_ids.shape[0])
        return {
            "token_ids": torch.tensor([[5, 6, 7]] * bsz, dtype=torch.int64),
            "teacher_log_prob": torch.full((bsz, 3), -1.0, dtype=torch.float64),
            "prefix_state_ids": torch.tensor([[to_id, ta_id, tc_id]] * bsz, dtype=torch.int64),
            "transition_ids": torch.tensor([[-1, 8, 9]] * bsz, dtype=torch.int64),
            "valid_mask": torch.ones((bsz, 3), dtype=torch.bool),
            "any_malformed": torch.zeros((), dtype=torch.bool),
        }

    cfg_str = _cfg(
        ops_length=1,
        workspace_cap_bytes=600,
        exposure_floors=(0.01,) * 6,
        required_behavior_ids=(ta_id,),
        required_transition_ids=(9,),
        spectral_multiplier_max=50.0,
        spectral_additive_max=10.0,
    )
    b_str = build_universal_calibration_v80(
        recs,
        tokenizer=tok,
        cfg=cfg_str,
        feature_provider=_det_feat,
        rollout_provider=_valid_ro,
        axes=_axes5(),
        explicit_splits=exp_sp,
        target_tokenizer=tok,
        niah_probes=[{"prompt_text": "unique_needle_xyz", "prompt_ids": torch.tensor([[41, 42, 43]])}],
    )
    assert b_str.provenance["stage_streaming_used"] is True
    assert bool(b_str.rollout_valid_ok.item())
    # Re-audit all 3 phases + local_witnesses (exact & bad) + probability_probe (valid & invalid)
    for ph in ("design", "validation", "frozen_eval"):
        aud = audit_calibration_coverage_v80(b_str, feature_provider=_det_feat, phase=ph)
        rep = export_calibration_report_v80(
            b_str,
            audit=aud,
            functional_summary=summarize_functional_retention_v80([True, True, False], [True, False, True]),
        )
        assert rep["phase"] == ph and isinstance(rep["selected_feature_rows"], list)
        assert isinstance(rep["selected_feature_rows_by_stage"], dict)

    # Re-audit with mask-only replay (no indices) and with no masks/indices fallback
    b_mask_only = dataclasses.replace(b_str, selected_feature_indices=None, selected_feature_indices_by_stage=None)
    aud_m = audit_calibration_coverage_v80(b_mask_only, feature_provider=_det_feat, phase="design")
    rep_m = export_calibration_report_v80(b_mask_only, audit=aud_m)
    assert isinstance(rep_m["selected_feature_rows_by_stage"], dict)

    b_nomask = dataclasses.replace(b_mask_only, selected_feature_mask=None, selected_feature_masks_by_stage=None)
    aud_nm = audit_calibration_coverage_v80(b_nomask, feature_provider=_det_feat, phase="frozen_eval")
    assert len(aud_nm.stage_reports) == 2

    # 2. Local execution witness inside public audit (valid & mismatched shapes / missing keys)
    ev_bs = [b for bs in b_str.eval_batches.values() for b in bs]
    n_ev = sum(int(b.attention_mask.sum().item()) for b in ev_bs)
    f0 = torch.cat([_det_feat(0, b).reshape(-1, 4)[b.attention_mask.reshape(-1)] for b in ev_bs], dim=0)
    f1 = torch.cat([_det_feat(1, b).reshape(-1, 4)[b.attention_mask.reshape(-1)] for b in ev_bs], dim=0)
    d_p = torch.eye(4, dtype=torch.float64) * 0.1
    w_bad_shape = {
        "weights": torch.full((n_ev,), 1.0 / n_ev, dtype=torch.float64),
        "stage_features": {0: f0, 1: f1},
        "stage_probes": {0: d_p, 1: d_p},
        "stage_source_sd_sq": {0: (f0 @ d_p.T).square().sum(dim=-1), 1: (f1 @ d_p.T).square().sum(dim=-1)},
        "stage_cal_grams": {0: torch.zeros((2, 2), dtype=torch.float64), 1: torch.zeros((4, 4), dtype=torch.float64)},
        "f": torch.full((6,), 0.05, dtype=torch.float64),
        "g": torch.full((14,), 0.05, dtype=torch.float64),
        "rem": {0: 0.01, 1: 0.01},
        "terminal_extra_sd_sq": torch.zeros((n_ev,), dtype=torch.float64),
        "observed_perturbation_diameters": torch.full((n_ev,), 0.1, dtype=torch.float64),
        "R": 1.0,
        "transport_verified": True,
    }
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(
            b_str, feature_provider=_det_feat, phase="frozen_eval", local_witnesses=w_bad_shape
        )
    w_zero_g = dict(
        w_bad_shape,
        stage_cal_grams={0: torch.zeros((4, 4), dtype=torch.float64), 1: torch.zeros((4, 4), dtype=torch.float64)},
    )
    aud_lw_bad = audit_calibration_coverage_v80(
        b_str, feature_provider=_det_feat, phase="frozen_eval", local_witnesses=w_zero_g
    )
    assert not bool(aud_lw_bad.execution_certificate_ok.item())
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(
            b_str,
            feature_provider=_det_feat,
            phase="frozen_eval",
            local_witnesses=dict(w_bad_shape, stage_cal_grams={}),
        )

    # 3. Probability floor probe branches: float scalars, bad types, missing KL, required without probe
    cfg_pf = _cfg(require_probability_floors=True, probability_floors=(0.01,) * 6, require_local_certificate=True)
    b_pf = build_universal_calibration_v80(
        recs, tokenizer=tok, cfg=cfg_pf, feature_provider=_det_feat, axes=_axes5(), explicit_splits=exp_sp
    )
    rep_pf = export_calibration_report_v80(b_pf, audit=b_pf.audit)
    assert "student_probability_floors" in rep_pf["uncovered_obligations"]

    for probe_ret, expect_ok in [
        (
            {
                "probability_floor_ok": True,
                "numerical_ok": True,
                "mean_direct_bregman_kl": 0.2,
                "mean_floor_kl_bound": 0.5,
            },
            True,
        ),
        ({"probability_floor_ok": True, "mean_direct_bregman_kl": "bad", "mean_floor_kl_bound": "bad"}, False),
        ({"probability_floor_ok": True}, False),
        ({"probability_floor_ok": True, "mean_direct_bregman_kl": 0.5, "mean_floor_kl_bound": 0.1}, False),
    ]:
        aud_p = audit_calibration_coverage_v80(
            b_pf,
            feature_provider=_det_feat,
            phase="frozen_eval",
            student_probability_probe=lambda _b, _t, _c, _r=probe_ret: _r,
        )
        assert bool(aud_p.probability_floor_ok.item()) is expect_ok
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(
            b_pf, feature_provider=_det_feat, phase="frozen_eval", student_probability_probe=lambda _b, _t, _c: {}
        )


def test_builder_and_audit_error_and_failure_branches() -> None:
    tok = _TinyDeterministicTokenizerV80(48)
    recs, exp_sp = _make_recs(prefix="err")
    ans_id = CANONICAL_BEHAVIOR_STATES_V80.index("answer")

    # Invalid workspace_cap_bytes < 1 stage
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs,
            tokenizer=tok,
            cfg=_cfg(workspace_cap_bytes=256),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
        )
    # Invalid rollout missing key & shape mismatch
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs,
            tokenizer=tok,
            cfg=_cfg(),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
            rollout_provider=lambda _b, **_k: {"token_ids": torch.zeros((1, 2), dtype=torch.int64)},
        )
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs,
            tokenizer=tok,
            cfg=_cfg(),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
            rollout_provider=lambda _b, **_k: {
                "token_ids": torch.zeros((1, 2), dtype=torch.int64),
                "valid_mask": torch.ones((1, 3), dtype=torch.bool),
                "prefix_state_ids": torch.zeros((1, 2), dtype=torch.int64),
                "transition_ids": torch.full((1, 2), -1, dtype=torch.int64),
                "teacher_log_prob": torch.zeros((1, 2), dtype=torch.float64),
            },
        )
    # Masked predecessor forged rollout fails closed (`B10`)
    b_forge = build_universal_calibration_v80(
        recs,
        tokenizer=tok,
        cfg=_cfg(required_transition_ids=(9,)),
        feature_provider=_det_feat,
        axes=_axes5(),
        explicit_splits=exp_sp,
        rollout_provider=lambda _b, **_k: {
            "token_ids": torch.tensor([[5, 6, 7]], dtype=torch.int64),
            "valid_mask": torch.tensor([[False, True, True]], dtype=torch.bool),
            "prefix_state_ids": torch.tensor([[ans_id, ans_id, ans_id]], dtype=torch.int64),
            "transition_ids": torch.tensor([[-1, 9, -1]], dtype=torch.int64),
            "teacher_log_prob": torch.tensor([[-1.0, -1.0, -1.0]], dtype=torch.float64),
        },
    )
    assert not bool(b_forge.rollout_valid_ok.item())

    # audit_calibration_coverage_v80: bad phase, forbidden targets, empty targets, missing stage obligations
    b_ok = build_universal_calibration_v80(
        recs,
        tokenizer=tok,
        cfg=_cfg(ops_length=1, require_full_stage_audit=False, stage_ids=(0,)),
        feature_provider=_det_feat,
        axes=_axes5(),
        explicit_splits=exp_sp,
    )
    rep_part = export_calibration_report_v80(b_ok, audit=b_ok.audit)
    assert "missing_stage_1" in rep_part["uncovered_obligations"]
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(b_ok, feature_provider=_det_feat, phase="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(b_ok, feature_provider=_det_feat, phase="design", target_batches={"code": ()})
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(
            b_ok, feature_provider=_det_feat, phase="design", target_batches=b_ok.val_batches
        )
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(
            b_ok, feature_provider=_det_feat, phase="validation", target_batches=b_ok.cal_batches
        )
    with pytest.raises(ValueError):
        audit_calibration_coverage_v80(
            b_ok, feature_provider=_det_feat, phase="frozen_eval", target_batches=b_ok.cal_batches
        )
    # Valid explicit target_batches in design, validation, frozen_eval
    aud_d = audit_calibration_coverage_v80(
        b_ok, feature_provider=_det_feat, phase="design", target_batches=b_ok.cal_batches
    )
    aud_v = audit_calibration_coverage_v80(
        b_ok, feature_provider=_det_feat, phase="validation", target_batches=b_ok.val_batches
    )
    aud_e = audit_calibration_coverage_v80(
        b_ok, feature_provider=_det_feat, phase="frozen_eval", target_batches=b_ok.eval_batches
    )
    assert bool(aud_d.split_disjoint) and bool(aud_v.split_disjoint) and bool(aud_e.split_disjoint)

    # Clopper-Pearson summarize_functional_retention_v80 edge cases
    with pytest.raises(ValueError):
        summarize_functional_retention_v80([True], [True, False])
    assert summarize_functional_retention_v80([False, False], [True, False])["retention_rate"] is None
    assert summarize_functional_retention_v80([True] * 59, [True] * 59)["meets_clopper_pearson_95_zero_reg"] is True
    r_mid = summarize_functional_retention_v80([True] * 10, [True] * 8 + [False] * 2)
    assert 0.4 < r_mid["retention_lower_95"] < 0.8
    assert summarize_functional_retention_v80([True, True], [False, False])["retention_lower_95"] == 0.0


def test_pipeline_remaining_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _TinyDeterministicTokenizerV80(48)
    recs, exp_sp = _make_recs(prefix="rem")
    # Give one val record a distinct prompt so builder_helpers exercises prompt fingerprint paths
    recs_p = [
        dataclasses.replace(r, prompt="distinct prompt for val record") if exp_sp[r.record_id] == "val" else r
        for r in recs
    ]

    # 1. Empty split rejected (all assigned to cal)
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs_p,
            tokenizer=tok,
            cfg=_cfg(),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits={r.record_id: "cal" for r in recs_p},
        )

    # 2. Empty reference_records rejected
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs_p,
            tokenizer=tok,
            cfg=_cfg(),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
            reference_records=[],
        )

    # 3. Valid disjoint reference_records with prompt & target_tokenizer AND leaking reference_records
    from chord_v80.calibration.catalogue import CalibrationRecordV80

    ref_clean = [
        CalibrationRecordV80("ext_ref_0", "fn let x = 1", 0, "ext_src", prompt="write rust fn let x"),
        CalibrationRecordV80("ext_ref_1", "return sum total", 1, "ext_src", prompt="sum numbers"),
    ]
    b_ref = build_universal_calibration_v80(
        recs_p,
        tokenizer=tok,
        cfg=_cfg(),
        feature_provider=_det_feat,
        axes=_axes5(),
        explicit_splits=exp_sp,
        reference_records=ref_clean,
        target_tokenizer=tok,
        functional_tasks=[
            {
                "task_id": 99,
                "prompt": "  Extra   Task  ",
                "code": "def z_unique(): return 7",
                "test_list": ["assert z_unique() == 7"],
            }
        ],
    )
    assert len(b_ref.ref_batches) >= 1

    # Leaking reference record (copied from eval split) rejected fail-closed
    eval_rec = next(r for r in recs_p if exp_sp[r.record_id] == "eval")
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs_p,
            tokenizer=tok,
            cfg=_cfg(),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
            reference_records=[dataclasses.replace(eval_rec, record_id="leak_ref")],
            target_tokenizer=tok,
        )

    # 4. exposure_floors wrong length & len(cal_recs) == 1 + missing domains in eval_batches
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs_p,
            tokenizer=tok,
            cfg=_cfg(exposure_floors=(0.1, 0.1)),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
        )
    recs_3 = [
        CalibrationRecordV80("c0", "def foo bar", 0, "s0"),
        CalibrationRecordV80("v0", "let baz qux", 0, "s1"),
        CalibrationRecordV80("e0", "fn quux corge", 0, "s2"),
    ]
    b_1cal = build_universal_calibration_v80(
        recs_3,
        tokenizer=tok,
        cfg=_cfg(exposure_floors=(0.01,) * 6, require_all_cells=False),
        feature_provider=_det_feat,
        axes=_axes5(),
        explicit_splits={"c0": "cal", "v0": "val", "e0": "eval"},
    )
    assert b_1cal.cal_batches["math"] == () and "math" not in b_1cal.test_batches

    # 5. Rollout matching held-out val tokens on CPU fails closed (`B10`/`B11`), 1-token rollout & device probes
    val_rec = next(r for r in recs_p if exp_sp[r.record_id] == "val")
    val_ids = tok.encode(val_rec.text)[:8]

    def _leak_ro(_b, **_k):
        n = len(val_ids)
        return {
            "token_ids": torch.tensor([val_ids], dtype=torch.int64),
            "valid_mask": torch.ones((1, n), dtype=torch.bool),
            "prefix_state_ids": torch.full((1, n), 3, dtype=torch.int64),
            "transition_ids": torch.full((1, n), -1, dtype=torch.int64),
            "teacher_log_prob": torch.full((1, n), -1.0, dtype=torch.float64),
        }

    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs_p,
            tokenizer=tok,
            cfg=_cfg(),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
            rollout_provider=_leak_ro,
        )

    # 1-token valid rollout + device probe tensor (clean & leaking) via monkeypatched _extract_probe_token_rows_v80
    import chord_v80.calibration.splits as sp_mod

    orig_ext = sp_mod._extract_probe_token_rows_v80
    monkeypatch.setattr(
        sp_mod,
        "_extract_probe_token_rows_v80",
        lambda prb, *, max_len: ([], [torch.tensor([[41, 42, 43]], dtype=torch.int64)]),
    )
    b_devp = build_universal_calibration_v80(
        recs_p,
        tokenizer=tok,
        cfg=_cfg(),
        feature_provider=_det_feat,
        axes=_axes5(),
        explicit_splits=exp_sp,
        niah_probes=[{"prompt_ids": [41, 42, 43]}],
        rollout_provider=lambda _b, **_k: {
            "token_ids": torch.tensor([[5]], dtype=torch.int64),
            "valid_mask": torch.tensor([[True]], dtype=torch.bool),
            "prefix_state_ids": torch.tensor([[3]], dtype=torch.int64),
            "transition_ids": torch.tensor([[-1]], dtype=torch.int64),
            "teacher_log_prob": torch.tensor([[-0.5]], dtype=torch.float64),
        },
    )
    assert bool(b_devp.rollout_valid_ok.item())

    cal_rec0 = next(r for r in recs_p if exp_sp[r.record_id] == "cal")
    cal_ids0 = tok.encode(cal_rec0.text)[:8]
    monkeypatch.setattr(
        sp_mod,
        "_extract_probe_token_rows_v80",
        lambda prb, *, max_len: ([], [torch.tensor([cal_ids0], dtype=torch.int64)]),
    )
    with pytest.raises(ValueError):
        build_universal_calibration_v80(
            recs_p,
            tokenizer=tok,
            cfg=_cfg(),
            feature_provider=_det_feat,
            axes=_axes5(),
            explicit_splits=exp_sp,
            niah_probes=[{"prompt_ids": cal_ids0}],
        )
    monkeypatch.setattr(sp_mod, "_extract_probe_token_rows_v80", orig_ext)

    # 6. reporting.py: missing_states & missing_transitions obligations, behavior_cal_transition_counts=None,
    # selected_feature_mask fallback without indices, and design target_batches with ref_batches vs cal_batches
    aud_notr = dataclasses.replace(
        b_ref.audit, behavior_cal_transition_counts=None, behavior_target_transition_counts=None
    )
    b_req_miss = dataclasses.replace(
        b_ref,
        cfg=dataclasses.replace(b_ref.cfg, required_behavior_ids=(7,), required_transition_ids=(8,)),
        selected_feature_indices=None,
        selected_feature_indices_by_stage=None,
        selected_feature_masks_by_stage=None,
    )
    rep_nt = export_calibration_report_v80(b_req_miss, audit=aud_notr)
    assert any(o.startswith("missing_behavior_states") for o in rep_nt["uncovered_obligations"])
    assert any(o.startswith("missing_behavior_transitions") for o in rep_nt["uncovered_obligations"])
    assert isinstance(rep_nt["selected_feature_rows"], list)
    aud_d_cal = audit_calibration_coverage_v80(
        b_ref, feature_provider=_det_feat, phase="design", target_batches=b_ref.cal_batches
    )
    assert bool(aud_d_cal.split_disjoint)

    # 7. builder_helpers.py remaining branches: streamed build with None spectral limits,
    # 0-token rollout, and direct _run_active_spectral_selection_v80 workspace_cap_bytes check
    b_str_none = build_universal_calibration_v80(
        recs_p,
        tokenizer=tok,
        cfg=_cfg(ops_length=1, workspace_cap_bytes=600, spectral_multiplier_max=None, spectral_additive_max=None),
        feature_provider=_det_feat,
        axes=_axes5(),
        explicit_splits=exp_sp,
        rollout_provider=lambda _b, **_k: {
            "token_ids": torch.empty((1, 0), dtype=torch.int64),
            "valid_mask": torch.empty((1, 0), dtype=torch.bool),
            "prefix_state_ids": torch.empty((1, 0), dtype=torch.int64),
            "transition_ids": torch.empty((1, 0), dtype=torch.int64),
            "teacher_log_prob": torch.empty((1, 0), dtype=torch.float64),
        },
    )
    assert b_str_none.provenance["stage_streaming_used"] is True
    from chord_v80.calibration.builder_helpers import _run_active_spectral_selection_v80

    with pytest.raises(ValueError):
        _run_active_spectral_selection_v80(
            cfg=_cfg(workspace_cap_bytes=16),
            ax_tup=_axes5(),
            dev=torch.device("cpu"),
            cal_flat=[b for bs in b_ref.cal_batches.values() for b in bs],
            ref_flat=list(b_ref.ref_batches),
            feature_provider=_det_feat,
            active_selection_budget=4,
        )
