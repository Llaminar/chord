# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI, live-HF resumable launcher, synthetic smoke, and 4-dtype FakeCUDA self-test (#2115)."""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import DynamicOutputShapeException, FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.reasoning_anatomy.gsm8k_parser import resolve_eos_token_ids_v80
from chord_v80.reasoning_anatomy.live_loader import (
    GPUMonitorThreadV80,
    build_live_observatory_config_v80,
    ensure_live_cuda_device_v80,
    format_gsm8k_chat_prompt_with_depth_v80,
    resolve_immutable_model_revision_v80,
    sha256_file_v80,
    share_unmodified_gdn_weights_v80,
    validate_student_topology_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.synthetic_model import (
    TinyObservatoryTokenizerV80,
    build_synthetic_teacher_student_pair_v80,
)
from chord_v80.reasoning_anatomy.types import (
    REASONING_ANATOMY_SCHEMA_V80,
    ReasoningObservatoryConfigV80,
)
from chord_v80.reasoning_anatomy_resume.checkpoint_runner import (
    CHECKPOINT_SCHEMA_V80,
    run_resumable_observatory_pipeline_v80,
    stage_checkpoint_path_v80,
)
from chord_v80.reasoning_anatomy_resume.stage2_flush_safe import (
    collect_layer_geometry_flush_safe_gpu_v80,
    collect_layer_geometry_flush_safe_v80,
)

_FORBIDDEN_OPS = frozenset(
    {
        "aten._local_scalar_dense.default",
        "aten.lift_fresh.default",
        "aten.lift_fresh_copy.default",
        "aten.nonzero.default",
        "aten.linalg_eigh.default",
        "aten._linalg_svd.default",
        "aten.linalg_qr.default",
        "aten._linalg_solve_ex.default",
    }
)


class _FakeCUDAPurityTrapDetector(TorchDispatchMode):
    def __init__(self) -> None:
        self.traps: list[str] = []
        self.op_count = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kw = {} if kwargs is None else kwargs
        self.op_count += 1
        op_name = str(func)
        if op_name in _FORBIDDEN_OPS:
            self.traps.append(op_name)
        return func(*args, **kw)


def audit_flush_safe_fakecuda_4dtype_v80() -> dict[str, Any]:
    """Verify ZERO CPU/linalg/sync/nonzero traps on ``collect_layer_geometry_flush_safe_gpu_v80`` across 4 dtypes."""
    per_dtype: dict[str, dict[str, Any]] = {}
    total_traps = 0
    v_sz = 41
    positive_control_caught = False
    for dt_name, dt in (
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
        ("float32", torch.float32),
        ("float64", torch.float64),
    ):
        t_cpu, _ = build_synthetic_teacher_student_pair_v80(
            vocab_size=v_sz, hidden_size=4, ffn_size=8, n_macro_blocks=1, dtype=torch.float32, seed=17
        )
        _, s_cpu = build_synthetic_teacher_student_pair_v80(
            vocab_size=v_sz, hidden_size=4, ffn_size=8, n_macro_blocks=1, dtype=torch.float32, seed=19
        )
        with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
            with fake_mode:
                dev = torch.device("cuda")
                t_mod = t_cpu.to(device=dev, dtype=dt)
                s_mod = s_cpu.to(device=dev, dtype=dt)
                t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
                inp = torch.arange(8, device=dev, dtype=torch.int64).view(2, 4) % v_sz
                m2 = torch.ones((2, 4), device=dev, dtype=torch.bool)
                with _FakeCUDAPurityTrapDetector() as auditor:
                    _ = collect_layer_geometry_flush_safe_gpu_v80(
                        t_dec,
                        {"P_fcd": [(inp[:1], m2[:1])], "P_wt2": [(inp[1:], m2[1:])]},
                        grassmann_ks=(2,),
                        device=dev,
                        dtype=dt,
                        site_batch_size=8,
                        prefill_batch_size=6,
                        teacher_student_pair=(t_mod, s_mod),
                    )
                per_dtype[dt_name] = {"ops": auditor.op_count, "traps": list(auditor.traps)}
                total_traps += len(auditor.traps)
                if not positive_control_caught:
                    with _FakeCUDAPurityTrapDetector() as pos_auditor:
                        try:
                            _ = torch.nonzero(m2)
                        except DynamicOutputShapeException:
                            pass
                    positive_control_caught = "aten.nonzero.default" in pos_auditor.traps
    return {
        "total_traps": total_traps,
        "positive_control_caught": positive_control_caught,
        "per_dtype": per_dtype,
    }


def run_resumable_live_hf_v80(
    *,
    model_id: str = "Qwen/Qwen3.5-4B",
    student_checkpoint: str | None = None,
    device: str = "cuda",
    n_problems: int = 100,
    budgets: Sequence[int] = (768, 1536),
    batch_size: int = 16,
    max_seq_len: int = 2048,
    vocab_chunk_size: int = 16384,
    output_json: str | Path | None = None,
    monitor_interval_s: float = 60.0,
    strict_stop_and_fix: bool = True,
    resume_from_checkpoints: bool = True,
    on_checkpoint_mismatch: str = "error",
    stage2_site_batch_size: int = 8,
    stage2_prefill_batch_size: int = 6,
    early_stop_check_every: int = 16,
    decode_logit_dtype: str = "float32",
    seed: int = 20260801,
    _device_resolver_fn: Callable[[str], torch.device] | None = None,
    _load_teacher_fn: Callable[..., tuple[Any, Any, dict[str, Any]]] | None = None,
    _load_student_fn: Callable[[str, torch.device], Any] | None = None,
    _load_dataset_fn: Callable[..., Any] | None = None,
    _gsm8k_start_idx: int = 16,
    _live_dtype: torch.dtype = torch.bfloat16,
    _use_cuda_graph: bool | None = None,
) -> dict[str, Any]:
    """Fail-closed live CUDA launcher using atomic per-stage checkpoints & Rule-3-safe Stage 2 (#2115)."""
    dev = (_device_resolver_fn or ensure_live_cuda_device_v80)(device)
    if output_json is None:
        raise ValueError("Live observatory requires explicit --output-json path (never discard live run outputs!)")
    if student_checkpoint is None or not Path(student_checkpoint).is_file():
        raise FileNotFoundError(
            "Live observatory requires --student-checkpoint pointing to the compiled student artifact "
            f"(got {student_checkpoint!r})."
        )
    ckpt_sha256 = sha256_file_v80(student_checkpoint)

    if _load_teacher_fn is None:
        from benchmarks.v7_0_transport.pilot_qwen35_4b_thinking_v73 import load_hf_qwen35_teacher_streaming

        teacher_loader = load_hf_qwen35_teacher_streaming
    else:
        teacher_loader = _load_teacher_fn
    if _load_dataset_fn is None:
        from datasets import load_dataset

        dataset_loader = load_dataset
    else:
        dataset_loader = _load_dataset_fn

    teacher_model, tokenizer, load_meta = teacher_loader(
        model_id, device=dev, teacher_dtype=_live_dtype, verify_hf_parity=False
    )
    hf_rev = resolve_immutable_model_revision_v80(model_id, load_meta)
    student_model = (
        _load_student_fn(student_checkpoint, dev)
        if _load_student_fn is not None
        else torch.load(student_checkpoint, map_location=dev, weights_only=False)
    )
    topology = validate_student_topology_v80(teacher_model, student_model)
    n_shared_gdn = share_unmodified_gdn_weights_v80(teacher_model, student_model)

    ds_gsm = dataset_loader("openai/gsm8k", "main", split="test")
    problems: list[dict[str, Any]] = []
    gsm_content_records: list[dict[str, str]] = []
    observed_formats: list[str] = []
    resolved_eos_ids = resolve_eos_token_ids_v80(tokenizer)
    start_idx = max(0, int(_gsm8k_start_idx))
    for idx in range(start_idx, min(start_idx + int(n_problems), len(ds_gsm))):
        row = ds_gsm[idx]
        q_txt = str(row["question"])
        a_txt = str(row["answer"])
        gold = a_txt.split("####")[-1].strip() if "####" in a_txt else a_txt.strip()
        prompt_str, p_fmt, init_depth = format_gsm8k_chat_prompt_with_depth_v80(tokenizer, q_txt)
        if p_fmt not in observed_formats:
            observed_formats.append(p_fmt)
        is_templated = p_fmt != "raw_completion"
        p_ids = [int(x) for x in tokenizer.encode(prompt_str, add_special_tokens=not is_templated)]
        problems.append(
            {
                "problem_id": f"gsm8k_test_{idx}",
                "prompt_ids": p_ids,
                "gold_answer": gold,
                "prompt_format": p_fmt,
                "prompt_initial_think_depth": init_depth,
                "prompt_opens_think": init_depth > 0,
            }
        )
        gsm_content_records.append({"id": f"gsm8k_test_{idx}", "question": q_txt, "gold": gold})
    prompt_format = (
        observed_formats[0]
        if len(observed_formats) == 1
        else ("mixed" if len(observed_formats) > 1 else "raw_completion")
    )

    ds_wt2 = dataset_loader("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_text = "\n".join(str(x["text"]) for x in ds_wt2 if str(x["text"]).strip())
    wt2_ids = [int(x) for x in tokenizer.encode(wt2_text, add_special_tokens=False)]
    wt2_win_len = min(512, max(2, int(max_seq_len)))
    n_wt2 = min(32, len(wt2_ids) // wt2_win_len)
    wt2_windows = [wt2_ids[i * wt2_win_len : (i + 1) * wt2_win_len] for i in range(n_wt2)]

    use_cg = (dev.type == "cuda") if _use_cuda_graph is None else bool(_use_cuda_graph)
    cfg = build_live_observatory_config_v80(
        budgets,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        vocab_chunk_size=vocab_chunk_size,
        use_cuda_graph=use_cg,
        early_stop_check_every=early_stop_check_every,
        decode_logit_dtype=decode_logit_dtype,
        seed=seed,
    )
    with GPUMonitorThreadV80(
        interval_s=monitor_interval_s,
        low_gpu_util_threshold_pct=20.0,
        strict_stop_and_fix=strict_stop_and_fix,
    ) as monitor:
        rep = run_resumable_observatory_pipeline_v80(
            teacher_model,
            student_model,
            problems,
            wt2_windows,
            tokenizer,
            cfg,
            device=dev,
            dtype=_live_dtype,
            output_json=output_json,
            provenance_kwargs={
                "model_id": model_id,
                "model_revision": hf_rev,
                "dataset_splits": {
                    "gsm8k_eval_content": gsm_content_records,
                    "wt2_eval_windows": wt2_windows,
                },
                "extra": {
                    "student_checkpoint_path": str(student_checkpoint),
                    "student_checkpoint_sha256": ckpt_sha256,
                    "shared_gdn_layers": n_shared_gdn,
                    "student_topology": topology,
                    "teacher_load_meta": load_meta,
                    "prompt_format": prompt_format,
                    "prompt_formats_observed": list(observed_formats),
                    "resolved_eos_token_ids": list(resolved_eos_ids),
                    "stage2_site_batch_size": int(stage2_site_batch_size),
                    "stage2_prefill_batch_size": int(stage2_prefill_batch_size),
                    "early_stop_check_every": int(early_stop_check_every),
                    "decode_logit_dtype": str(cfg.decode_logit_dtype),
                },
            },
            extra_telemetry=monitor.samples,
            monitor=monitor,
            synthetic_verification_only=False,
            eos_token_ids=resolved_eos_ids,
            resume_from_checkpoints=resume_from_checkpoints,
            on_checkpoint_mismatch=on_checkpoint_mismatch,
            stage2_site_batch_size=stage2_site_batch_size,
            stage2_prefill_batch_size=stage2_prefill_batch_size,
            artifact_identity={
                "model_id": model_id,
                "model_revision": hf_rev,
                "student_checkpoint_sha256": ckpt_sha256,
                "dtype": str(_live_dtype),
            },
        )
    return rep


def run_resumable_smoke_v80(*, output_json: str | Path | None = None, seed: int = 20260801) -> dict[str, Any]:
    """Synthetic end-to-end smoke test verifying flush-safe Stage 2 + Stage 1/2/3 atomic checkpoints & resume."""
    dev = torch.device("cpu")
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=96, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=seed
    )
    tok = TinyObservatoryTokenizerV80(vocab_size=96)
    probs = [
        {"problem_id": "sm0", "prompt_ids": [5, 11, 17, 23], "gold_answer": "42"},
        {"problem_id": "sm1", "prompt_ids": [7, 13, 19, 29], "gold_answer": "15"},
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
    with tempfile.TemporaryDirectory(prefix="chord_ra_resume_") as td:
        out_p = Path(output_json) if output_json is not None else (Path(td) / "smoke.json")
        rep1 = run_resumable_observatory_pipeline_v80(
            t_mod,
            s_mod,
            probs,
            wt2,
            tok,
            cfg,
            device=dev,
            dtype=torch.float64,
            output_json=out_p,
            provenance_kwargs={"probe_packages": False},
            synthetic_verification_only=True,
            resume_from_checkpoints=False,
        )
        s1_ok = stage_checkpoint_path_v80(out_p, 6, "stage1").is_file()
        s2_ok = stage_checkpoint_path_v80(out_p, 6, "stage2").is_file()
        s3_ok = stage_checkpoint_path_v80(out_p, 6, "stage3").is_file()
        rep2 = run_resumable_observatory_pipeline_v80(
            t_mod,
            s_mod,
            probs,
            wt2,
            tok,
            cfg,
            device=dev,
            dtype=torch.float64,
            output_json=out_p,
            provenance_kwargs={"probe_packages": False},
            synthetic_verification_only=True,
            resume_from_checkpoints=True,
        )
    parity_ok = (
        rep1["stage1_dual_prefix_and_fcd"] == rep2["stage1_dual_prefix_and_fcd"]
        and rep1["stage2_subspace_and_state_geometry"] == rep2["stage2_subspace_and_state_geometry"]
        and rep1["stage3_causal_localization"] == rep2["stage3_causal_localization"]
    )
    expected_resumed = ["budget_6_stage1", "budget_6_stage2", "budget_6_stage3"]
    return {
        "schema_version": REASONING_ANATOMY_SCHEMA_V80,
        "synthetic_verification_only": True,
        "passed": bool(s1_ok and s2_ok and s3_ok and parity_ok and rep2["resumed_stages"] == expected_resumed),
        "stage1_checkpoint_written": s1_ok,
        "stage2_checkpoint_written": s2_ok,
        "stage3_checkpoint_written": s3_ok,
        "resumed_stages": rep2["resumed_stages"],
        "resume_parity_exact": parity_ok,
        "run_provenance": rep2["run_provenance"],
    }


def run_resumable_self_test_v80() -> dict[str, Any]:
    """Self-test verifying flush-order invariant, 4-dtype FakeCUDA purity, and atomic stage resume parity."""
    events: list[str] = []

    class _OrderMonitor:
        def record_step(self, stage: str, dt_s: float) -> None:
            del dt_s
            events.append(f"record:{stage}")

    def _spy_flush(_dev: torch.device) -> None:
        events.append("flush")

    dev = torch.device("cpu")
    t_mod, _ = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=8, ffn_size=16, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=7
    )
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    seq = torch.tensor([[3, 5, 7, 11]], dtype=torch.int64)
    msk = torch.ones_like(seq, dtype=torch.bool)
    _ = collect_layer_geometry_flush_safe_v80(
        t_dec,
        {"P_wt2": [(seq, msk)]},
        grassmann_ks=(4,),
        device=dev,
        dtype=torch.float64,
        site_batch_size=4,
        prefill_batch_size=2,
        monitor=_OrderMonitor(),
        flush_fn=_spy_flush,
    )
    order_ok = bool(events) and events[0].startswith("record:stage2_geom_") and all(
        events[i - 1].startswith("record:")
        for i, ev in enumerate(events)
        if ev == "flush" and 0 < i < len(events) - 1
    )
    fake_audit = audit_flush_safe_fakecuda_4dtype_v80()
    smoke = run_resumable_smoke_v80()
    return {
        "schema_version": CHECKPOINT_SCHEMA_V80,
        "synthetic_verification_only": True,
        "flush_order_record_before_flush": order_ok,
        "fakecuda_4dtype_audit": fake_audit,
        "smoke_resume_parity": bool(smoke["passed"]),
        "passed": bool(
            order_ok
            and fake_audit["total_traps"] == 0
            and fake_audit["positive_control_caught"]
            and smoke["passed"]
        ),
    }


def build_resumable_arg_parser_v80() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chord v8.0 Resumable Reasoning-Trace Observatory Runner (#2115)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--live-hf", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--student-checkpoint", default=None)
    p.add_argument("--n-problems", type=int, default=100)
    p.add_argument("--budgets", type=int, nargs="+", default=[768, 1536])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--vocab-chunk-size", type=int, default=16384)
    p.add_argument("--stage2-site-batch-size", type=int, default=8)
    p.add_argument("--stage2-prefill-batch-size", type=int, default=6)
    p.add_argument("--early-stop-check-every", type=int, default=16)
    p.add_argument(
        "--decode-logit-dtype",
        choices=("bfloat16", "float16", "float32", "float64"),
        default="float32",
    )
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--on-checkpoint-mismatch", choices=("error", "recompute"), default="error")
    p.add_argument("--output-json", default=None)
    p.add_argument("--seed", type=int, default=20260801)
    return p


def run_resumable_observatory_cli_v80(argv: Sequence[str] | None = None) -> int:
    """Fail-closed CLI entrypoint for resumable Stage 1–3 Observatory (`--self-test`, `--smoke`, `--live-hf`)."""
    args = build_resumable_arg_parser_v80().parse_args(list(argv) if argv is not None else None)
    if args.self_test:
        rep = run_resumable_self_test_v80()
        if args.output_json:
            Path(args.output_json).write_text(dumps_strict_rfc8259(rep, indent=2) + "\n", encoding="utf-8")
        print(dumps_strict_rfc8259(rep, indent=2))
        return 0 if rep["passed"] else 1
    if args.smoke:
        rep = run_resumable_smoke_v80(output_json=args.output_json, seed=args.seed)
        print(dumps_strict_rfc8259(rep, indent=2))
        return 0 if rep["passed"] else 1
    try:
        res = run_resumable_live_hf_v80(
            model_id=args.model_id,
            student_checkpoint=args.student_checkpoint,
            device=args.device,
            n_problems=args.n_problems,
            budgets=args.budgets,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            vocab_chunk_size=args.vocab_chunk_size,
            output_json=args.output_json,
            resume_from_checkpoints=not args.no_resume,
            on_checkpoint_mismatch=args.on_checkpoint_mismatch,
            stage2_site_batch_size=args.stage2_site_batch_size,
            stage2_prefill_batch_size=args.stage2_prefill_batch_size,
            early_stop_check_every=args.early_stop_check_every,
            decode_logit_dtype=args.decode_logit_dtype,
            seed=args.seed,
        )
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(dumps_strict_rfc8259({"schema_version": res["schema_version"], "ok": True}, indent=2))
    return 0
