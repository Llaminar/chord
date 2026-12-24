# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive verification suite for Resumable Stage 1–3 Observatory & Rule-3-safe Stage 2 (#2115)."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from chord_v80.hub.run_provenance import validate_run_provenance_v80
from chord_v80.reasoning_anatomy.pipeline import run_observatory_pipeline_v80
from chord_v80.reasoning_anatomy.stage1_eval import collect_stage1_for_budget_v80
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.subspace_geometry import collect_layer_geometry_v80
from chord_v80.reasoning_anatomy.synthetic_model import (
    TinyObservatoryTokenizerV80,
    build_synthetic_teacher_student_pair_v80,
)
from chord_v80.reasoning_anatomy.types import ReasoningObservatoryConfigV80
from chord_v80.reasoning_anatomy_resume import (
    CHECKPOINT_SCHEMA_V80,
    audit_flush_safe_fakecuda_4dtype_v80,
    build_resumable_arg_parser_v80,
    collect_layer_geometry_flush_safe_v80,
    compute_stage_checkpoint_fingerprint_v80,
    deserialize_trace_bundle_v80,
    run_resumable_live_hf_v80,
    run_resumable_observatory_cli_v80,
    run_resumable_observatory_pipeline_v80,
    serialize_trace_bundle_v80,
    stage_arm_checkpoint_path_v80,
    stage_checkpoint_path_v80,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER_CLI = _REPO_ROOT / "benchmarks" / "v7_0_transport" / "reasoning_trace_resumable_runner_v80.py"


def _make_mini_fixture(seed: int = 20260801) -> tuple[Any, Any, Any, list[dict[str, Any]], list[list[int]], Any]:
    dev = torch.device("cpu")
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=96, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=seed
    )
    tok = TinyObservatoryTokenizerV80(vocab_size=96)
    problems = [
        {"problem_id": "p0", "prompt_ids": [5, 11, 17, 23], "gold_answer": "42"},
        {"problem_id": "p1", "prompt_ids": [7, 13, 19, 29], "gold_answer": "15"},
    ]
    wt2 = [[3, 5, 7, 11, 13, 17]]
    cfg = ReasoningObservatoryConfigV80(
        max_new_tokens_short=6,
        max_new_tokens_long=6,
        batch_size=2,
        max_seq_len=32,
        vocab_chunk_size=32,
        grassmann_ks=(4,),
        seed=seed,
        use_cuda_graph=False,
    )
    return t_mod, s_mod, tok, problems, wt2, cfg


def test_stage2_flush_order_and_numerical_parity_v80() -> None:
    """Verify `record_step` ALWAYS precedes pool flush AND outputs match sealed `collect_layer_geometry_v80`."""
    dev = torch.device("cpu")
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=8, ffn_size=16, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=11
    )
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    seq_a = torch.tensor([[3, 5, 7, 11, 13]], dtype=torch.int64)
    seq_b = torch.tensor([[4, 6, 8, 10, 12]], dtype=torch.int64)
    pop_seqs = {
        "P_arith": [(seq_a, torch.tensor([[True, False, True, False, True]], dtype=torch.bool))],
        "P_think_prose": [(seq_a, torch.tensor([[False, True, False, True, False]], dtype=torch.bool))],
        "P_wt2": [(seq_b, torch.ones_like(seq_b, dtype=torch.bool))],
    }
    piv_drifts = {0: torch.ones((1, 8), dtype=torch.float64) * 0.25}

    events: list[str] = []

    class _SpyMonitor:
        def record_step(self, stage: str, dt_s: float) -> None:
            assert dt_s >= 0.0
            events.append(f"record:{stage}")

    def _spy_flush(_dev: torch.device) -> None:
        events.append("flush")

    rep_safe = collect_layer_geometry_flush_safe_v80(
        t_dec,
        pop_seqs,
        grassmann_ks=(4,),
        device=dev,
        dtype=torch.float64,
        site_batch_size=4,
        prefill_batch_size=2,
        teacher_student_pair=(t_mod, s_mod),
        pivot_hidden_drifts=piv_drifts,
        monitor=_SpyMonitor(),
        flush_fn=_spy_flush,
    )
    rep_ref = collect_layer_geometry_v80(
        t_dec,
        pop_seqs,
        grassmann_ks=(4,),
        device=dev,
        dtype=torch.float64,
        site_batch_size=12,
        prefill_batch_size=8,
        teacher_student_pair=(t_mod, s_mod),
        pivot_hidden_drifts=piv_drifts,
    )
    assert rep_safe == rep_ref

    # Every per-pass flush immediately follows stage2_geom_* record_step, and Grassmann record precedes final flush
    assert events[0].startswith("record:stage2_geom_")
    assert events[-2] == "record:stage2_grassmann_batched"
    assert events[-1] == "flush"
    for idx, ev in enumerate(events):
        if ev == "flush":
            assert idx > 0 and events[idx - 1].startswith("record:"), f"Flush without prior record_step: {events}"

    # Default flush_fn=None & monitor=None on CPU + fail-closed validation
    rep_plain = collect_layer_geometry_flush_safe_v80(
        t_dec, {"P_wt2": [(seq_b, torch.ones_like(seq_b, dtype=torch.bool))]}, grassmann_ks=(4,), device=dev,
        dtype=torch.float64,
    )
    assert rep_plain["populations"] == ["P_wt2"]
    with pytest.raises(ValueError, match="site_batch_size"):
        collect_layer_geometry_flush_safe_v80(
            t_dec, pop_seqs, grassmann_ks=(4,), device=dev, dtype=torch.float64, site_batch_size=0
        )
    with pytest.raises(ValueError, match="prefill_batch_size"):
        collect_layer_geometry_flush_safe_v80(
            t_dec, pop_seqs, grassmann_ks=(4,), device=dev, dtype=torch.float64, prefill_batch_size=0
        )
    with pytest.raises(ValueError, match="grassmann_ks"):
        collect_layer_geometry_flush_safe_v80(
            t_dec, pop_seqs, grassmann_ks=(), device=dev, dtype=torch.float64
        )


def test_stage1_stage2_stage3_atomic_checkpoints_and_partial_resume_v80(tmp_path: Path) -> None:
    """Verify exact bit-identical parity against sealed baseline AND clean crash->resume across Stages 1/2/3."""
    dev = torch.device("cpu")
    t_mod, s_mod, tok, probs, wt2, cfg = _make_mini_fixture(seed=101)

    rep_sealed = run_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
    )

    out_p = tmp_path / "obs_resume.json"

    # Simulate crash during Stage 2 after Stage 1 checkpoint has been written atomically
    def _crashing_flush(_dev: torch.device) -> None:
        raise RuntimeError("Simulated L4 Stage 2 interruption")

    with pytest.raises(RuntimeError, match="Simulated L4 Stage 2 interruption"):
        run_resumable_observatory_pipeline_v80(
            t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
            output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
            resume_from_checkpoints=True, flush_fn=_crashing_flush,
        )
    assert stage_checkpoint_path_v80(out_p, 6, "stage1").is_file()
    assert not stage_checkpoint_path_v80(out_p, 6, "stage2").is_file()
    assert not stage_checkpoint_path_v80(out_p, 6, "stage3").is_file()

    # Resume from Stage 1 checkpoint: stage1_fn MUST NOT be called, and Stage 2/3 complete bit-identically!
    stage1_calls = 0

    def _counting_stage1(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal stage1_calls
        stage1_calls += 1
        return collect_stage1_for_budget_v80(*args, **kwargs)

    class _MiniMonitor:
        def __init__(self) -> None:
            self.step_timings: list[dict[str, Any]] = []
            self.stop_and_fix_triggered = False
            self.stop_and_fix_alerts: list[dict[str, Any]] = []

        def record_step(self, stage: str, dt_s: float) -> None:
            self.step_timings.append({"stage": stage, "step_time_s": dt_s})

    mon = _MiniMonitor()
    rep_resumed_s1 = run_resumable_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
        monitor=mon, resume_from_checkpoints=True, stage1_fn=_counting_stage1,
    )
    assert stage1_calls == 0
    assert rep_resumed_s1["resumed_stages"] == ["budget_6_stage1"]
    assert rep_resumed_s1["stage1_dual_prefix_and_fcd"] == rep_sealed["stage1_dual_prefix_and_fcd"]
    assert rep_resumed_s1["stage2_subspace_and_state_geometry"] == rep_sealed["stage2_subspace_and_state_geometry"]
    assert rep_resumed_s1["stage3_causal_localization"] == rep_sealed["stage3_causal_localization"]
    assert rep_resumed_s1["monitor_summary"]["step_timings"]
    assert stage_checkpoint_path_v80(out_p, 6, "stage2").is_file()
    assert stage_checkpoint_path_v80(out_p, 6, "stage3").is_file()
    assert Path(f"{out_p}.partial.json").is_file()
    assert out_p.is_file()

    # Resume AGAIN when all 3 checkpoints exist: skips Stages 1, 2, AND 3 with exact bit-identical outputs!
    rep_resumed_all = run_resumable_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
        resume_from_checkpoints=True, stage1_fn=_counting_stage1,
    )
    assert stage1_calls == 0
    assert rep_resumed_all["resumed_stages"] == ["budget_6_stage1", "budget_6_stage2", "budget_6_stage3"]
    assert rep_resumed_all["stage1_dual_prefix_and_fcd"] == rep_sealed["stage1_dual_prefix_and_fcd"]
    assert rep_resumed_all["stage2_subspace_and_state_geometry"] == rep_sealed["stage2_subspace_and_state_geometry"]
    assert rep_resumed_all["stage3_causal_localization"] == rep_sealed["stage3_causal_localization"]

    # Also verify output_json=None and explicit eos_token_ids path
    rep_mem = run_resumable_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        output_json=None, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
        eos_token_ids=(tok.eos_token_id,),
    )
    assert rep_mem["resumed_stages"] == []
    assert rep_mem["stage1_dual_prefix_and_fcd"] == rep_sealed["stage1_dual_prefix_and_fcd"]


def test_checkpoint_fingerprint_validation_and_mismatch_policies_v80(tmp_path: Path) -> None:
    """Verify SHA-256 fingerprint sensitivity, fail-closed `error` policy, and `recompute` overwrite policy."""
    dev = torch.device("cpu")
    t_mod, s_mod, tok, probs, wt2, cfg = _make_mini_fixture(seed=55)

    with pytest.raises(ValueError, match="Unsupported checkpoint stage"):
        stage_checkpoint_path_v80(tmp_path / "x.json", 6, "stage4")
    with pytest.raises(ValueError, match="on_checkpoint_mismatch"):
        run_resumable_observatory_pipeline_v80(
            t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
            on_checkpoint_mismatch="ignore",
        )

    fp_base = compute_stage_checkpoint_fingerprint_v80(
        budget=6, problems=probs, wt2_windows=wt2, cfg=cfg, eos_ids=(0,),
        artifact_identity={"student_checkpoint_sha256": "aaa"},
    )
    fp_diff = compute_stage_checkpoint_fingerprint_v80(
        budget=6, problems=probs, wt2_windows=wt2, cfg=cfg, eos_ids=(0,),
        artifact_identity={"student_checkpoint_sha256": "bbb"},
    )
    assert fp_base != fp_diff

    out_p = tmp_path / "fp_test.json"
    rep0 = run_resumable_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
        artifact_identity={"student_checkpoint_sha256": "aaa"},
    )
    # 1) Altered artifact_identity fails closed under on_checkpoint_mismatch="error"
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        run_resumable_observatory_pipeline_v80(
            t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
            output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
            artifact_identity={"student_checkpoint_sha256": "bbb"}, on_checkpoint_mismatch="error",
        )
    # 2) Recompute policy cleanly overwrites mismatched checkpoints
    rep_recomp = run_resumable_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
        artifact_identity={"student_checkpoint_sha256": "bbb"}, on_checkpoint_mismatch="recompute",
    )
    assert rep_recomp["resumed_stages"] == []
    assert rep_recomp["stage1_dual_prefix_and_fcd"] == rep0["stage1_dual_prefix_and_fcd"]

    # 3) Corrupt / non-RFC-8259 JSON fails closed under "error" and recovers under "recompute"
    s1_p = stage_checkpoint_path_v80(out_p, 6, "stage1")
    s1_p.write_text('{"budget": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt stage checkpoint"):
        run_resumable_observatory_pipeline_v80(
            t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
            output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
            artifact_identity={"student_checkpoint_sha256": "bbb"}, on_checkpoint_mismatch="error",
        )
    rep_recover = run_resumable_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
        artifact_identity={"student_checkpoint_sha256": "bbb"}, on_checkpoint_mismatch="recompute",
    )
    assert "budget_6_stage1" not in rep_recover["resumed_stages"]
    assert "budget_6_stage2" in rep_recover["resumed_stages"]


def test_trace_bundle_roundtrip_exact_int64_and_none_score_v80() -> None:
    """Verify lossless JSON round-trip of Stage 1 `_trace_bundle` for both scored & unscored traces."""
    dev = torch.device("cpu")
    orig = [
        {
            "problem_id": "p0",
            "prompt_ids": [5, 11],
            "prompt_pieces": ["5", "11"],
            "teacher_gen_ids": [17, 19],
            "teacher_pieces": ["17", "19"],
            "roles_t": ["digit_number", "digit_number"],
            "student_gen_ids": [17, 23],
            "roles_s": ["digit_number", "digit_number"],
            "gold_answer": "42",
            "prompt_initial_think_depth": 1,
            "prompt_opens_think": True,
            "t0_raw_divergence": 1,
            "student_correct_strict": False,
            "score_s": {
                "teacher_top1_id": torch.tensor([[17, 19, 21]], dtype=torch.int64),
                "teacher_runnerup_id": torch.tensor([[23, 29, 31]], dtype=torch.int64),
            },
        },
        {
            "problem_id": "p1",
            "prompt_ids": [7],
            "prompt_pieces": ["7"],
            "teacher_gen_ids": [],
            "teacher_pieces": [],
            "roles_t": [],
            "student_gen_ids": [],
            "roles_s": [],
            "gold_answer": "15",
            "prompt_initial_think_depth": 0,
            "prompt_opens_think": False,
            "t0_raw_divergence": None,
            "student_correct_strict": True,
            "score_s": None,
        },
    ]
    ser = serialize_trace_bundle_v80(orig)
    restored = deserialize_trace_bundle_v80(ser, device=dev)
    assert restored[0]["t0_raw_divergence"] == 1
    assert restored[0]["score_s"]["teacher_top1_id"].shape == (1, 3)
    assert torch.equal(restored[0]["score_s"]["teacher_top1_id"], orig[0]["score_s"]["teacher_top1_id"])
    assert torch.equal(restored[0]["score_s"]["teacher_runnerup_id"], orig[0]["score_s"]["teacher_runnerup_id"])
    assert restored[1]["score_s"] is None
    assert restored[1]["t0_raw_divergence"] is None


def test_flush_safe_fakecuda_4dtype_zero_traps_v80() -> None:
    """Verify ZERO CPU/linalg/sync/nonzero traps across BF16/FP16/FP32/FP64 under FakeTensorMode(device='cuda')."""
    audit = audit_flush_safe_fakecuda_4dtype_v80()
    assert audit["total_traps"] == 0, f"Unexpected FakeCUDA traps: {audit}"
    assert audit["positive_control_caught"] is True
    for dt_name in ("bfloat16", "float16", "float32", "float64"):
        assert audit["per_dtype"][dt_name]["ops"] > 0
        assert audit["per_dtype"][dt_name]["traps"] == []


def test_resumable_live_hf_orchestration_and_fail_closed_v80(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fail-closed live-HF gates AND end-to-end resumable live-HF orchestration with injected loaders."""
    # Fail-closed gates
    with pytest.raises(RuntimeError, match="Rule 1 fail-closed"):
        run_resumable_live_hf_v80(device="cpu", output_json=tmp_path / "x.json")
    with pytest.raises(ValueError, match="--output-json"):
        run_resumable_live_hf_v80(device="cpu", output_json=None, _device_resolver_fn=lambda _d: torch.device("cpu"))
    with pytest.raises(FileNotFoundError, match="--student-checkpoint"):
        run_resumable_live_hf_v80(
            device="cpu",
            output_json=tmp_path / "x.json",
            student_checkpoint=str(tmp_path / "missing.pt"),
            _device_resolver_fn=lambda _d: torch.device("cpu"),
        )

    # Full injected live-HF run + exact resume + student-checkpoint SHA tamper fail-closed check
    dev = torch.device("cpu")
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=96, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=77
    )

    class _ChatTok(TinyObservatoryTokenizerV80):
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            del add_special_tokens
            return super().encode(text)

    tok = _ChatTok(vocab_size=96)
    ckpt_file = tmp_path / "student_iter5.pt"
    ckpt_file.write_bytes(b"student-iter5-artifact-v1")

    def _load_teacher(model_id: str, **kwargs: Any) -> tuple[Any, Any, dict[str, Any]]:
        del model_id, kwargs
        return t_mod, tok, {"hf_commit_hash": "0123456789abcdef0123456789abcdef01234567"}

    def _load_student(_path: str, _dev: torch.device) -> Any:
        return s_mod

    def _load_dataset(name: str, cfg_name: str, split: str = "test") -> list[dict[str, str]]:
        del cfg_name, split
        if "gsm8k" in name:
            return [
                {"question": "What is 6 + 7?", "answer": "6 + 7 = 13 #### 13"},
                {"question": "What is 8 + 9?", "answer": "8 + 9 = 17 #### 17"},
            ]
        return [{"text": "WikiText calibration prose window tokens " * 6}]

    out_live = tmp_path / "live_obs.json"
    rep1 = run_resumable_live_hf_v80(
        model_id="Qwen/Qwen3.5-4B",
        student_checkpoint=str(ckpt_file),
        device="cpu",
        n_problems=2,
        budgets=(6,),
        batch_size=2,
        max_seq_len=32,
        vocab_chunk_size=32,
        output_json=out_live,
        monitor_interval_s=30.0,
        strict_stop_and_fix=False,
        resume_from_checkpoints=True,
        stage2_site_batch_size=8,
        stage2_prefill_batch_size=6,
        _device_resolver_fn=lambda _d: dev,
        _load_teacher_fn=_load_teacher,
        _load_student_fn=_load_student,
        _load_dataset_fn=_load_dataset,
        _gsm8k_start_idx=0,
        _live_dtype=torch.float64,
        _use_cuda_graph=False,
    )
    assert rep1["resumed_stages"] == []
    assert rep1["run_provenance"]["extra"]["shared_gdn_layers"] > 0
    assert rep1["run_provenance"]["extra"]["stage2_site_batch_size"] == 8
    assert rep1["run_provenance"]["extra"]["stage2_prefill_batch_size"] == 6

    # Second run exercises default lazy-import branches + torch.load student path and resumes all 3 stages identically
    torch.save(s_mod, ckpt_file)
    # Re-run baseline with the saved torch checkpoint so SHA matches before resuming via default loaders
    rep1_saved = run_resumable_live_hf_v80(
        model_id="Qwen/Qwen3.5-4B",
        student_checkpoint=str(ckpt_file),
        device="cpu",
        n_problems=2,
        budgets=(6,),
        batch_size=2,
        max_seq_len=32,
        vocab_chunk_size=32,
        output_json=out_live,
        monitor_interval_s=30.0,
        strict_stop_and_fix=False,
        resume_from_checkpoints=True,
        on_checkpoint_mismatch="recompute",
        _device_resolver_fn=lambda _d: dev,
        _load_teacher_fn=_load_teacher,
        _load_student_fn=_load_student,
        _load_dataset_fn=_load_dataset,
        _gsm8k_start_idx=0,
        _live_dtype=torch.float64,
        _use_cuda_graph=False,
    )
    fake_pilot: Any = types.ModuleType("benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73")
    fake_pilot.load_hf_qwen35_teacher_streaming = _load_teacher
    fake_datasets: Any = types.ModuleType("datasets")
    fake_datasets.load_dataset = _load_dataset
    monkeypatch.setitem(sys.modules, "benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73", fake_pilot)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    rep2 = run_resumable_live_hf_v80(
        model_id="Qwen/Qwen3.5-4B",
        student_checkpoint=str(ckpt_file),
        device="cpu",
        n_problems=2,
        budgets=(6,),
        batch_size=2,
        max_seq_len=32,
        vocab_chunk_size=32,
        output_json=out_live,
        monitor_interval_s=30.0,
        strict_stop_and_fix=False,
        resume_from_checkpoints=True,
        _device_resolver_fn=lambda _d: dev,
        _gsm8k_start_idx=0,
        _live_dtype=torch.float64,
        _use_cuda_graph=False,
    )
    assert rep2["resumed_stages"] == ["budget_6_stage1", "budget_6_stage2", "budget_6_stage3"]
    assert rep2["stage1_dual_prefix_and_fcd"] == rep1_saved["stage1_dual_prefix_and_fcd"]
    assert rep2["stage2_subspace_and_state_geometry"] == rep1_saved["stage2_subspace_and_state_geometry"]
    assert rep2["stage3_causal_localization"] == rep1_saved["stage3_causal_localization"]

    # Mutating student checkpoint file bytes changes SHA-256 fingerprint -> MUST fail closed on resume!
    ckpt_file.write_bytes(b"student-iter6-artifact-v2")
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        run_resumable_live_hf_v80(
            model_id="Qwen/Qwen3.5-4B",
            student_checkpoint=str(ckpt_file),
            device="cpu",
            n_problems=2,
            budgets=(6,),
            batch_size=2,
            max_seq_len=32,
            vocab_chunk_size=32,
            output_json=out_live,
            monitor_interval_s=30.0,
            strict_stop_and_fix=False,
            resume_from_checkpoints=True,
            on_checkpoint_mismatch="error",
            _device_resolver_fn=lambda _d: dev,
            _load_teacher_fn=_load_teacher,
            _load_student_fn=_load_student,
            _load_dataset_fn=_load_dataset,
            _gsm8k_start_idx=0,
            _live_dtype=torch.float64,
            _use_cuda_graph=False,
        )


def test_resumable_cli_inprocess_and_subprocess_v80(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CLI `--self-test`, `--smoke`, and fail-closed `--live-hf` both in-process and via `-B -O -Werror`."""
    st_json = tmp_path / "self_test.json"
    assert run_resumable_observatory_cli_v80(["--self-test", "--output-json", str(st_json)]) == 0
    assert run_resumable_observatory_cli_v80(["--self-test"]) == 0
    st_obj = json.loads(st_json.read_text(encoding="utf-8"))
    assert st_obj["schema_version"] == CHECKPOINT_SCHEMA_V80
    assert st_obj["passed"] is True
    assert st_obj["flush_order_record_before_flush"] is True
    assert st_obj["fakecuda_4dtype_audit"]["total_traps"] == 0

    sm_json = tmp_path / "smoke_inproc.json"
    assert run_resumable_observatory_cli_v80(["--smoke", "--output-json", str(sm_json)]) == 0
    assert sm_json.is_file()

    assert run_resumable_observatory_cli_v80(["--live-hf", "--device", "cpu"]) == 1

    # Mocked live-HF success branch in CLI
    monkeypatch.setattr(
        "chord_v80.reasoning_anatomy_resume.cli.run_resumable_live_hf_v80",
        lambda **_kw: {"schema_version": "chord.v8_0.reasoning_anatomy.v1"},
    )
    assert run_resumable_observatory_cli_v80(["--live-hf", "--device", "cuda"]) == 0

    # Real subprocess checks under `-B -O -Werror`
    p_st = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(_RUNNER_CLI), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_st.returncode == 0, p_st.stderr
    assert json.loads(p_st.stdout)["passed"] is True

    sm_sub = tmp_path / "smoke_sub.json"
    p_sm = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(_RUNNER_CLI), "--smoke", "--output-json", str(sm_sub)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_sm.returncode == 0, p_sm.stderr
    sm_out = json.loads(p_sm.stdout)
    assert sm_out["passed"] is True
    validate_run_provenance_v80(sm_out["run_provenance"])

    p_live = subprocess.run(
        [sys.executable, "-B", "-O", "-Werror", str(_RUNNER_CLI), "--live-hf", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_live.returncode == 1
    assert "Rule 1 fail-closed" in p_live.stderr


def test_per_arm_stage1_stage3_checkpoints_partial_resume_and_cli_defaults_v80(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify atomic Teacher/Student rollout & per-Stage-3-arm crash-resume parity + early_stop_check_every=16."""
    # 1. CLI defaults: early_stop_check_every=16 and decode_logit_dtype="float32"
    parsed_def = build_resumable_arg_parser_v80().parse_args(["--live-hf"])
    assert parsed_def.early_stop_check_every == 16
    assert parsed_def.decode_logit_dtype == "float32"

    captured_kw: dict[str, Any] = {}
    with monkeypatch.context() as mp_cli:
        def _cap_live(**kw: Any) -> dict[str, Any]:
            captured_kw.update(kw)
            return {"schema_version": "chord.v8_0.reasoning_anatomy.v1"}

        mp_cli.setattr("chord_v80.reasoning_anatomy_resume.cli.run_resumable_live_hf_v80", _cap_live)
        assert (
            run_resumable_observatory_cli_v80(
                ["--live-hf", "--device", "cuda", "--early-stop-check-every", "8", "--decode-logit-dtype", "bfloat16"]
            )
            == 0
        )
    assert captured_kw["early_stop_check_every"] == 8
    assert captured_kw["decode_logit_dtype"] == "bfloat16"

    # 2. Path validation for stage1_teacher/stage1_student & stage3 arm paths
    out_p = tmp_path / "per_arm_resume.json"
    assert stage_checkpoint_path_v80(out_p, 6, "stage1_teacher").name.endswith(".b6.stage1_teacher.json")
    assert stage_checkpoint_path_v80(out_p, 6, "stage1_student").name.endswith(".b6.stage1_student.json")
    assert stage_arm_checkpoint_path_v80(out_p, 6, "Swap_FFNOnly").name.endswith(".b6.stage3.Swap_FFNOnly.json")
    for bad_arm in ("", "../escape", "bad/name", "space arm"):
        with pytest.raises(ValueError, match="Unsupported Stage 3 checkpoint arm_name"):
            stage_arm_checkpoint_path_v80(out_p, 6, bad_arm)

    # 3. Baseline sealed run
    dev = torch.device("cpu")
    t_mod, s_mod, tok, probs, wt2, cfg = _make_mini_fixture(seed=131)
    rep_sealed = run_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
    )

    # 4. Crash after Teacher rollout (before Student rollout completes) -> Teacher checkpoint MUST persist!
    from chord_v80.reasoning_anatomy.stage1_eval import batched_generate_all_v80 as orig_gen_all

    gen_calls = {"n": 0}

    def _fail_on_student(*args: Any, **kwargs: Any) -> list[list[int]]:
        gen_calls["n"] += 1
        if gen_calls["n"] == 2:
            raise RuntimeError("Simulated crash during Student rollout")
        return orig_gen_all(*args, **kwargs)

    with monkeypatch.context() as mp_s1:
        mp_s1.setattr("chord_v80.reasoning_anatomy_resume.arm_checkpoints.batched_generate_all_v80", _fail_on_student)
        with pytest.raises(RuntimeError, match="Simulated crash during Student rollout"):
            run_resumable_observatory_pipeline_v80(
                t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
                output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
                resume_from_checkpoints=True,
            )
    assert stage_checkpoint_path_v80(out_p, 6, "stage1_teacher").is_file()
    assert not stage_checkpoint_path_v80(out_p, 6, "stage1_student").is_file()
    assert not stage_checkpoint_path_v80(out_p, 6, "stage1").is_file()

    # 5. Resume from Teacher rollout, then simulate crash after 2 Stage 3 macro-swap arms!
    gen_calls["n"] = 0

    def _fail_on_third_stage3_arm(*args: Any, **kwargs: Any) -> list[list[int]]:
        gen_calls["n"] += 1
        # Call 1 = stage1_student (teacher resumed!), Call 2 = Swap_VocabOnly, Call 3 = Swap_BackboneOnly, Call 4 = boom
        if gen_calls["n"] == 4:
            raise RuntimeError("Simulated crash during 3rd Stage 3 macro-swap arm")
        return orig_gen_all(*args, **kwargs)

    with monkeypatch.context() as mp_s3:
        mp_s3.setattr(
            "chord_v80.reasoning_anatomy_resume.arm_checkpoints.batched_generate_all_v80", _fail_on_third_stage3_arm
        )
        with pytest.raises(RuntimeError, match="Simulated crash during 3rd Stage 3 macro-swap arm"):
            run_resumable_observatory_pipeline_v80(
                t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
                output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
                resume_from_checkpoints=True,
            )
    assert stage_checkpoint_path_v80(out_p, 6, "stage1").is_file()
    assert stage_checkpoint_path_v80(out_p, 6, "stage2").is_file()
    assert stage_arm_checkpoint_path_v80(out_p, 6, "Swap_VocabOnly").is_file()
    assert stage_arm_checkpoint_path_v80(out_p, 6, "Swap_BackboneOnly").is_file()
    assert not stage_arm_checkpoint_path_v80(out_p, 6, "Swap_FFNOnly").is_file()
    assert not stage_checkpoint_path_v80(out_p, 6, "stage3").is_file()

    # 6. Final resume: resumes Stage 1, Stage 2, and first 2 Stage 3 arms; runs ONLY remaining 2 arms bit-identically!
    gen_calls["n"] = 0

    def _count_remaining(*args: Any, **kwargs: Any) -> list[list[int]]:
        gen_calls["n"] += 1
        return orig_gen_all(*args, **kwargs)

    with monkeypatch.context() as mp_fin:
        mp_fin.setattr(
            "chord_v80.reasoning_anatomy_resume.arm_checkpoints.batched_generate_all_v80", _count_remaining
        )
        rep_fin = run_resumable_observatory_pipeline_v80(
            t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
            output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
            resume_from_checkpoints=True,
        )
    assert gen_calls["n"] == 2
    assert rep_fin["resumed_stages"] == [
        "budget_6_stage1",
        "budget_6_stage2",
        "budget_6_stage3_Swap_VocabOnly",
        "budget_6_stage3_Swap_BackboneOnly",
    ]
    assert rep_fin["stage1_dual_prefix_and_fcd"] == rep_sealed["stage1_dual_prefix_and_fcd"]
    assert rep_fin["stage2_subspace_and_state_geometry"] == rep_sealed["stage2_subspace_and_state_geometry"]
    assert rep_fin["stage3_causal_localization"] == rep_sealed["stage3_causal_localization"]

    # 7. Also verify stage1_teacher + stage1_student resume when stage1.json is removed
    stage_checkpoint_path_v80(out_p, 6, "stage1").unlink()
    gen_calls["n"] = 0
    with monkeypatch.context() as mp_s1_only:
        mp_s1_only.setattr(
            "chord_v80.reasoning_anatomy_resume.arm_checkpoints.batched_generate_all_v80", _count_remaining
        )
        rep_s1_res = run_resumable_observatory_pipeline_v80(
            t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
            output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
            resume_from_checkpoints=True,
        )
    assert gen_calls["n"] == 0
    assert "budget_6_stage1_teacher" in rep_s1_res["resumed_stages"]
    assert "budget_6_stage1_student" in rep_s1_res["resumed_stages"]
    assert rep_s1_res["stage1_dual_prefix_and_fcd"] == rep_sealed["stage1_dual_prefix_and_fcd"]

    # 8. Also verify stage1_fn custom hook executes cleanly when stage1 checkpoint is missing
    stage_checkpoint_path_v80(out_p, 6, "stage1").unlink()
    hook_hits = {"n": 0}

    def _custom_s1(*args: Any, **kwargs: Any) -> dict[str, Any]:
        hook_hits["n"] += 1
        return collect_stage1_for_budget_v80(*args, **kwargs)

    rep_hook = run_resumable_observatory_pipeline_v80(
        t_mod, s_mod, probs, wt2, tok, cfg, device=dev, dtype=torch.float64,
        output_json=out_p, provenance_kwargs={"probe_packages": False}, synthetic_verification_only=True,
        resume_from_checkpoints=True, stage1_fn=_custom_s1,
    )
    assert hook_hits["n"] == 1
    assert rep_hook["stage1_dual_prefix_and_fcd"] == rep_sealed["stage1_dual_prefix_and_fcd"]
