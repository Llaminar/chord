# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI, smoke, --plan-hf metadata validator & fail-closed --live-hf streaming entrypoint for Qwen4 Option C."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.provenance import build_run_provenance_v80
from chord_v80.qwen4_moe_transpile.composed_student import Qwen4OptionCModelV80
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.fast_decode_bench import benchmark_qwen4_fast_decode_v80
from chord_v80.qwen4_moe_transpile.fast_decode_engine import (
    FastQwen4DecodeEngineV80,
    _eager_greedy_decode_tokens_v80,
    analyze_qwen4_decode_roofline_v80,
)
from chord_v80.qwen4_moe_transpile.safetensors_streaming import stream_transpile_hf_safetensors_v80
from chord_v80.qwen4_moe_transpile.self_test import (
    _REAL_TEXT_CALIB_PROMPTS_V80,
    _REAL_TEXT_EVAL_PROMPTS_V80,
    _REAL_TEXT_GEN_PROMPTS_V80,
    _REAL_TEXT_HEAL_PROMPTS_V80,
    _iter_tensors_v80,
    _make_deterministic_tokens_v80,
    check_ozaki_fp64_env_v80,
    run_qwen4_fakecuda_4dtype_audit_v80,
    run_qwen4_moe_transpile_self_test_v80,
)
from chord_v80.qwen4_moe_transpile.streaming_builder import plan_hf_33shard_streaming_order_v80
from chord_v80.qwen4_moe_transpile.student_checkpoint import (
    load_qwen4_student_checkpoint_v80,
    run_loaded_student_checkpoint_v80,
    run_qwen4_moe_transpile_smoke_v80,
    save_qwen4_student_checkpoint_v80,
)

__all__ = [
    "DEFAULT_QWEN4_MODEL_ID_V80",
    "_iter_tensors_v80",
    "build_qwen4_arg_parser_v80",
    "check_ozaki_fp64_env_v80",
    "generate_greedy_samples_v80",
    "load_qwen4_student_checkpoint_v80",
    "main_qwen4_moe_transpile_v80",
    "plan_live_hf_qwen4_from_paths_v80",
    "run_live_hf_qwen4_transpile_v80",
    "run_qwen4_fakecuda_4dtype_audit_v80",
    "run_qwen4_moe_transpile_self_test_v80",
    "run_qwen4_moe_transpile_smoke_v80",
    "run_safetensors_dir_transpile_v80",
    "save_qwen4_student_checkpoint_v80",
]

DEFAULT_QWEN4_MODEL_ID_V80: str = "Qwen/Qwen4-35B-A3B"


def _select_real_text_prompts_v80(
    base_prompts: tuple[str, ...],
    target_bsz: int,
    hf_sources: tuple[tuple[str, str, str, str], ...],
    *,
    label: str,
) -> list[str]:
    """Select diverse built-in prompts (+ fail-soft offline local HF cache enrichment if target_bsz > built-in)."""
    if int(target_bsz) <= 0:
        raise ValueError(f"{label} must be positive, got {target_bsz}")
    prompts = list(base_prompts)
    if target_bsz <= len(prompts):
        return prompts[: int(target_bsz)]
    try:
        ds_mod = importlib.import_module("datasets")
        dl_cfg = ds_mod.DownloadConfig(local_files_only=True)
        for ds_name, ds_cfg, split, field in hf_sources:
            if len(prompts) >= target_bsz:
                break
            ds = ds_mod.load_dataset(ds_name, ds_cfg, split=split, download_config=dl_cfg)
            for row in ds:
                if len(prompts) >= target_bsz:
                    break
                txt = str(row.get(field, "")).strip()
                ans = str(row.get("answer", "")).strip()
                comb = f"{txt}\n{ans}".strip() if ans else txt
                if len(comb) >= 48 and "fibonacci" not in comb.lower():
                    prompts.append(comb)
    except Exception:
        pass
    return prompts[: int(target_bsz)]


_CALIB_HF_SOURCES_V80 = (
    ("cais/mmlu", "all", "validation", "question"),
    ("allenai/ai2_arc", "ARC-Challenge", "train", "question"),
)
_HEAL_HF_SOURCES_V80 = (
    ("openai/gsm8k", "main", "train", "question"),
    ("hotpotqa/hotpot_qa", "distractor", "train", "question"),
)


def _resolve_dynamic_eos_ids_v80(tokenizer: Any, cfg: Qwen4OptionCConfigV80) -> set[int]:
    """Collect EOS token IDs dynamically from tokenizer & config (Rule 7 #2510: zero hardcoded IDs!)."""
    out: set[int] = set()
    for raw in (getattr(tokenizer, "eos_token_id", None), getattr(cfg, "eos_token_id", None)):
        if isinstance(raw, int) and not isinstance(raw, bool):
            out.add(int(raw))
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, int) and not isinstance(item, bool):
                    out.add(int(item))
    return out


def _encode_text_ids_v80(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    return [int(x) for x in tokenizer(text)["input_ids"]]


def _encode_fixed_batch_v80(tokenizer: Any, texts: Sequence[str], *, seq_len: int, vocab_size: int) -> Tensor:
    rows: list[list[int]] = []
    for txt in texts:
        toks = _encode_text_ids_v80(tokenizer, txt)
        if not toks:
            raise ValueError("Tokenizer returned empty token sequence for real-text calibration/eval prompt")
        while len(toks) < seq_len:
            toks = toks + toks
        rows.append([int(t) % vocab_size for t in toks[:seq_len]])
    return torch.tensor(rows, dtype=torch.int64)


@torch.no_grad()
def generate_greedy_samples_v80(
    student: Qwen4OptionCModelV80,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    eos_ids: set[int],
    max_new_tokens: int = 32,
    use_fast_engine: bool = True,
) -> list[dict[str, Any]]:
    """Run cached incremental greedy decoding on real prompts (Triton-W8/CUDAGraph fast path + dynamic EOS)."""
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    encoded = [_encode_text_ids_v80(tokenizer, p) for p in prompts]
    if any(not ids for ids in encoded):
        raise ValueError("Tokenizer returned empty prompt token list")
    dev = student.embed_device
    engine = (
        FastQwen4DecodeEngineV80(
            student,
            batch_size=1,
            max_ctx=max(16, max(len(x) for x in encoded) + max_new_tokens + 4),
            enable_cuda_graph=(dev.type == "cuda"),
        )
        if (use_fast_engine and isinstance(student, Qwen4OptionCModelV80) and encoded)
        else None
    )
    samples: list[dict[str, Any]] = []
    for prompt, p_ids_list in zip(prompts, encoded, strict=True):
        if engine is not None:
            g = engine.generate_greedy_tokens(
                torch.tensor([p_ids_list], dtype=torch.int64), eos_ids=eos_ids, max_new_tokens=max_new_tokens
            )
            used_fast = True
        else:
            g = _eager_greedy_decode_tokens_v80(student, p_ids_list, eos_ids=eos_ids, max_new_tokens=max_new_tokens)
            used_fast = False
        gen_ids = g["generated_token_ids"]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False) if hasattr(tokenizer, "decode") else ""
        samples.append(
            {
                "prompt": prompt,
                "prompt_tokens": len(p_ids_list),
                "generated_tokens": len(gen_ids),
                "generated_token_ids": gen_ids,
                "generated_text": str(gen_text),
                "stopped_on_eos": g["stopped_on_eos"],
                "prefill_ms": g["prefill_ms"],
                "decode_ms": g["decode_ms"],
                "decode_tok_s": g["decode_tok_s"],
                "used_fast_engine": used_fast,
                "used_cuda_graph": g["used_cuda_graph"],
            }
        )
    return samples


def _load_real_tokenizer_v80(ckpt: Path, model_id: str) -> Any:
    auto_tok = importlib.import_module("transformers").AutoTokenizer
    tok_files = ("tokenizer.json", "tokenizer_config.json")
    compat = ckpt / "tokenizer-compat"
    if any((compat / fn).is_file() for fn in tok_files):
        return auto_tok.from_pretrained(str(compat), trust_remote_code=False)
    src = str(ckpt) if any((ckpt / fn).is_file() for fn in tok_files) else str(model_id)
    return auto_tok.from_pretrained(src, trust_remote_code=False)


def plan_live_hf_qwen4_from_paths_v80(
    config_path: str | Path,
    index_path: str | Path,
    *,
    model_id: str = DEFAULT_QWEN4_MODEL_ID_V80,
    device: str = "cuda",
    dtype: str = "bfloat16",
    output_json: str | Path | None = None,
    argv: Sequence[str] | None = None,
    probe_packages: bool = False,
    require_ozaki: bool = False,
) -> dict[str, Any]:
    """Validate HF Qwen4 config + safetensors index metadata (explicitly ``metadata_plan_only=True``)."""
    ozaki = check_ozaki_fp64_env_v80()
    if require_ozaki and not ozaki["ozaki_configured"]:
        raise RuntimeError("Ozaki FP64 emulation env vars must be configured before live CUDA execution")
    cfg = Qwen4OptionCConfigV80.from_hf_config_json(config_path)
    plan = plan_hf_33shard_streaming_order_v80(index_path, cfg, require_ple_metadata=True, dtype=dtype)
    if not plan["all_admitted"]:
        raise RuntimeError(f"HF Qwen4 checkpoint {model_id!r} failed Lean #60 hardware admission gates")
    prov = build_run_provenance_v80(
        source_paths=["src/chord_v80/qwen4_moe_transpile"],
        model_id=model_id,
        argv=list(argv) if argv is not None else None,
        entrypoint="chord_v80.qwen4_moe_transpile.cli",
        extra={"device": device, "dtype": dtype, "metadata_plan_only": True, "synthetic_verification_only": True},
        probe_packages=probe_packages,
    )
    report: dict[str, Any] = {
        "ok": True,
        "metadata_plan_only": True,
        "synthetic_verification_only": True,
        "model_id": model_id,
        "device": device,
        "dtype": dtype,
        "ozaki_env": ozaki,
        "streaming_plan": plan,
        "run_provenance": prov,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


def run_safetensors_dir_transpile_v80(
    checkpoint_dir: str | Path,
    *,
    model_id: str = DEFAULT_QWEN4_MODEL_ID_V80,
    device: str = "cpu",
    dtype: str = "bfloat16",
    seed: int = 202660,
    output_json: str | Path | None = None,
    argv: Sequence[str] | None = None,
    probe_packages: bool = False,
    require_ozaki: bool = False,
    synthetic_verification_only: bool = True,
    real_text_eval: bool = False,
    calib_bsz: int = 16,
    calib_seq_len: int = 64,
    gen_max_new_tokens: int = 32,
    ridge_lambda: float | None = None,
    heal_steps: int = 0,
    heal_lr: float = 3.0e-5,
    heal_bsz: int = 32,
    heal_micro_bsz: int = 4,
    heal_eval_interval: int = 1,
    cascade_pass4: bool = True,
    absorb_shared_residual: bool = True,
    use_margin_weighted_gram: bool = False,
    use_margin_weighted_kl: bool = False,
    margin_gamma_floor: float = 0.5,
    margin_hinge_alpha: float = 0.25,
    use_fast_decode: bool = True,
    bench_decode: bool = False,
    save_student_pt: str | Path | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run genuine single-layer streaming safetensors transpilation (+ optional real-text eval & O6 healing)."""
    ozaki = check_ozaki_fp64_env_v80()
    if require_ozaki and not ozaki["ozaki_configured"]:
        raise RuntimeError("Ozaki FP64 emulation env vars must be configured before live CUDA execution")
    ckpt = Path(checkpoint_dir)
    dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    cfg = Qwen4OptionCConfigV80.from_hf_config_json(ckpt / "config.json")
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tok_obj = tokenizer
    heal_ids: Tensor | None = None
    eval_ids: Tensor | None = None
    eff_seq = min(int(calib_seq_len), cfg.max_resident_context)
    eff_ridge = float(ridge_lambda) if ridge_lambda is not None else (10.0 if real_text_eval else 1.0e-2)
    if real_text_eval:
        if tok_obj is None:
            tok_obj = _load_real_tokenizer_v80(ckpt, model_id)
        cal_txts = _select_real_text_prompts_v80(
            _REAL_TEXT_CALIB_PROMPTS_V80, int(calib_bsz), _CALIB_HF_SOURCES_V80, label="calib_bsz"
        )
        calib_ids = _encode_fixed_batch_v80(tok_obj, cal_txts, seq_len=eff_seq, vocab_size=cfg.vocab_size)
        heal_txts = _select_real_text_prompts_v80(
            _REAL_TEXT_HEAL_PROMPTS_V80, int(heal_bsz), _HEAL_HF_SOURCES_V80, label="heal_bsz"
        )
        heal_ids = _encode_fixed_batch_v80(tok_obj, heal_txts, seq_len=eff_seq, vocab_size=cfg.vocab_size)
        eval_ids = _encode_fixed_batch_v80(
            tok_obj, _REAL_TEXT_EVAL_PROMPTS_V80, seq_len=eff_seq, vocab_size=cfg.vocab_size
        )
    else:
        calib_ids = _make_deterministic_tokens_v80(
            cfg.vocab_size, bsz=2, seq_len=min(32, cfg.max_resident_context), seed=seed
        )

    res = stream_transpile_hf_safetensors_v80(
        ckpt,
        calib_ids,
        heal_ids=heal_ids,
        eval_ids=eval_ids,
        device=device,
        dtype=dt_map[dtype],
        ridge_lambda=eff_ridge,
        enforce_admission=True,
        heal_steps=int(heal_steps),
        heal_lr=float(heal_lr),
        heal_micro_batch_size=int(heal_micro_bsz),
        heal_eval_interval=int(heal_eval_interval),
        cascade_pass4=bool(cascade_pass4),
        absorb_shared_residual=bool(absorb_shared_residual),
        use_margin_weighted_gram=bool(use_margin_weighted_gram),
        use_margin_weighted_kl=bool(use_margin_weighted_kl),
        margin_gamma_floor=float(margin_gamma_floor),
        margin_hinge_alpha=float(margin_hinge_alpha),
    )
    greedy_samples: list[dict[str, Any]] | None = None
    if real_text_eval and tok_obj is not None:
        eos_ids = _resolve_dynamic_eos_ids_v80(tok_obj, cfg)
        greedy_samples = generate_greedy_samples_v80(
            res["student"],
            tok_obj,
            _REAL_TEXT_GEN_PROMPTS_V80,
            eos_ids=eos_ids,
            max_new_tokens=int(gen_max_new_tokens),
            use_fast_engine=bool(use_fast_decode),
        )
    fast_decode_bench = None
    if bench_decode:
        fast_decode_bench = benchmark_qwen4_fast_decode_v80(
            res["student"],
            prompt_len=min(16, max(2, cfg.max_resident_context // 4)),
            max_ctx=min(256, cfg.max_resident_context),
        )
    peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    o6_raw = res.get("selective_o6_healing")
    o6_keys = (
        "trainable_param_count o6_state_bytes steps_executed kl_before kl_after kl_delta "
        "greedy_agree_before greedy_agree_after rolled_back loss_trace"
    ).split()
    o6_summary = {k: o6_raw[k] for k in o6_keys} if isinstance(o6_raw, dict) else None
    prov = build_run_provenance_v80(
        source_paths=["src/chord_v80/qwen4_moe_transpile"],
        model_id=model_id,
        argv=list(argv) if argv is not None else None,
        entrypoint="chord_v80.qwen4_moe_transpile.cli",
        extra={
            "device": device,
            "dtype": dtype,
            "real_text_eval": bool(real_text_eval),
            "ridge_lambda": eff_ridge,
            "heal_steps": int(heal_steps),
            "heal_micro_bsz": int(heal_micro_bsz),
            "heal_eval_interval": int(heal_eval_interval),
            "synthetic_verification_only": synthetic_verification_only,
        },
        probe_packages=probe_packages,
    )
    res_keys = (
        "head_budget_manifest ple_prefetch_cert mtp_transpiled mtp_tensors_supplied mtp_tensors_consumed "
        "post_build_kl post_build_greedy_agreement cascade_pass4 shared_absorbed_layers"
    ).split()
    report: dict[str, Any] = {
        "ok": bool(res["ok"]),
        "metadata_plan_only": False,
        "synthetic_verification_only": bool(synthetic_verification_only),
        "real_text_eval": bool(real_text_eval),
        "ridge_lambda": eff_ridge,
        "calib_shape": [int(d) for d in calib_ids.shape],
        "heal_shape": [int(d) for d in (heal_ids if heal_ids is not None else calib_ids).shape],
        "eval_shape": [int(d) for d in (eval_ids if eval_ids is not None else calib_ids).shape],
        "model_id": model_id,
        "device": device,
        "dtype": dtype,
        "peak_vram_bytes": peak_vram_bytes,
        "ozaki_env": ozaki,
        "slot_schedule": res["slot_allocation"]["slot_allocation"],
        **{k: res[k] for k in res_keys},
        "use_margin_weighted_gram": bool(res.get("use_margin_weighted_gram", use_margin_weighted_gram)),
        "use_margin_weighted_kl": bool(res.get("use_margin_weighted_kl", use_margin_weighted_kl)),
        "selective_o6_healing": o6_summary,
        "saved_student_pt": None,
        "greedy_samples": greedy_samples,
        "fast_decode_benchmark": fast_decode_bench,
        "decode_roofline": analyze_qwen4_decode_roofline_v80(cfg),
        "run_provenance": prov,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    if save_student_pt is not None:
        report["saved_student_pt"] = save_qwen4_student_checkpoint_v80(
            res["student"],
            save_student_pt,
            source_checkpoint_dir=ckpt,
            release_student=True,
            metadata={
                "model_id": model_id,
                "synthetic_verification_only": bool(synthetic_verification_only),
                "post_build_kl": res["post_build_kl"],
                "selective_o6_healing": o6_summary,
            },
        )
        if output_json is not None:
            atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


def run_live_hf_qwen4_transpile_v80(
    *,
    model_id: str = DEFAULT_QWEN4_MODEL_ID_V80,
    checkpoint_dir: str | Path | None = None,
    device: str = "cuda",
    heal_eval_interval: int = 4,
    **kwargs: Any,
) -> dict[str, Any]:
    """Fail-closed live CUDA streaming safetensors transpiler (requires live GPU, Ozaki FP64 & complete shards)."""
    if str(device).lower().startswith("cpu") or not torch.cuda.is_available():
        raise RuntimeError(
            f"--live-hf requires a live CUDA GPU (device={device!r}, cuda_available={torch.cuda.is_available()})"
        )
    ckpt = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else Path(importlib.import_module("huggingface_hub").snapshot_download(repo_id=model_id))
    )
    return run_safetensors_dir_transpile_v80(
        ckpt,
        model_id=model_id,
        device=device,
        probe_packages=True,
        require_ozaki=True,
        synthetic_verification_only=False,
        heal_eval_interval=heal_eval_interval,
        **kwargs,
    )


def build_qwen4_arg_parser_v80() -> argparse.ArgumentParser:
    """Build strict CLI argument parser (``allow_abbrev=False``) for Qwen4 Option C."""
    parser = argparse.ArgumentParser(
        prog="qwen4_moe_transpile_v80",
        description="Chord v8.0 Qwen4-35B-A3B -> 12B Option C + Lossless Tiered PLE + Rule 6 #61",
        allow_abbrev=False,
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true", help="Run full Lean #60 / Rule 6 #61 / FakeCUDA self-test")
    grp.add_argument("--smoke", action="store_true", help="Run deterministic miniature Option C smoke pipeline")
    grp.add_argument("--plan-hf", action="store_true", help="Validate HF config.json + safetensors index metadata")
    grp.add_argument("--live-hf", action="store_true", help="Run live CUDA streaming safetensors transpilation")
    grp.add_argument("--load-student-pt", type=str, default=None, help="Load saved Qwen4 Option C .pt student")
    for k in ("--model-id", "--checkpoint-dir", "--config-json", "--index-json", "--output-json", "--save-student-pt"):
        parser.add_argument(k, type=str, default=DEFAULT_QWEN4_MODEL_ID_V80 if k == "--model-id" else None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, choices=("bfloat16", "float16", "float32"), default="bfloat16")
    for flag, dflt in (
        ("--seed", 202660),
        ("--heal-steps", None),
        ("--heal-bsz", 32),
        ("--heal-micro-bsz", 4),
        ("--heal-eval-interval", 4),
        ("--calib-bsz", 16),
        ("--calib-seq-len", 64),
        ("--gen-max-new-tokens", 32),
    ):
        parser.add_argument(flag, type=int, default=dflt)
    parser.add_argument("--heal-lr", type=float, default=3.0e-5)
    parser.add_argument("--ridge-lambda", type=float, default=None)
    parser.add_argument("--margin-gamma-floor", type=float, default=0.5)
    parser.add_argument("--margin-hinge-alpha", type=float, default=0.25)
    for flag in (
        "--real-text-eval", "--no-cascade-pass4", "--no-absorb-shared", "--no-fast-decode",
        "--bench-decode", "--use-margin-weighted-gram", "--use-margin-weighted-kl",
    ):
        parser.add_argument(flag, action="store_true")
    return parser


def main_qwen4_moe_transpile_v80(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on pass and 1 on fail-closed error."""
    args = build_qwen4_arg_parser_v80().parse_args(list(argv) if argv is not None else None)
    try:
        if args.self_test:
            rep = run_qwen4_moe_transpile_self_test_v80(output_json=args.output_json)
            print(dumps_strict_rfc8259(rep))
            return 0 if rep["passed"] else 1
        if args.smoke:
            sm_kw: dict[str, Any] = {
                "seed": args.seed,
                "heal_steps": 3 if args.heal_steps is None else int(args.heal_steps),
                "output_json": args.output_json,
                "argv": argv,
            }
            if args.save_student_pt is not None:
                sm_kw["save_student_pt"] = args.save_student_pt
            rep = run_qwen4_moe_transpile_smoke_v80(**sm_kw)
            print(dumps_strict_rfc8259(rep))
            return 0 if rep["ok"] else 1
        if args.plan_hf:
            if not args.config_json or not args.index_json:
                raise ValueError("--plan-hf requires both --config-json and --index-json")
            rep = plan_live_hf_qwen4_from_paths_v80(
                args.config_json,
                args.index_json,
                model_id=args.model_id,
                device=args.device,
                dtype=args.dtype,
                output_json=args.output_json,
                argv=argv,
            )
            print(dumps_strict_rfc8259(rep))
            return 0 if rep["ok"] else 1
        if args.load_student_pt:
            rep = run_loaded_student_checkpoint_v80(
                args.load_student_pt,
                model_id=args.model_id,
                checkpoint_dir=args.checkpoint_dir,
                device=args.device,
                output_json=args.output_json,
                argv=argv,
                real_text_eval=bool(args.real_text_eval),
                gen_max_new_tokens=int(args.gen_max_new_tokens),
                use_fast_decode=not bool(args.no_fast_decode),
                bench_decode=bool(args.bench_decode),
                load_tokenizer_fn=_load_real_tokenizer_v80,
                resolve_eos_fn=_resolve_dynamic_eos_ids_v80,
                generate_samples_fn=generate_greedy_samples_v80,
            )
            print(dumps_strict_rfc8259(rep))
            return 0 if rep["ok"] else 1
        live_kw: dict[str, Any] = {
            "model_id": args.model_id,
            "checkpoint_dir": args.checkpoint_dir,
            "device": args.device,
            "dtype": args.dtype,
            "seed": args.seed,
            "output_json": args.output_json,
            "argv": argv,
            "real_text_eval": bool(args.real_text_eval),
            "calib_bsz": int(args.calib_bsz),
            "calib_seq_len": int(args.calib_seq_len),
            "gen_max_new_tokens": int(args.gen_max_new_tokens),
            "ridge_lambda": args.ridge_lambda,
            "heal_steps": 0 if args.heal_steps is None else int(args.heal_steps),
            "heal_lr": float(args.heal_lr),
            "heal_bsz": int(args.heal_bsz),
            "heal_micro_bsz": int(args.heal_micro_bsz),
            "heal_eval_interval": int(args.heal_eval_interval),
            "cascade_pass4": not bool(args.no_cascade_pass4),
            "absorb_shared_residual": not bool(args.no_absorb_shared),
            "use_margin_weighted_gram": bool(args.use_margin_weighted_gram),
            "use_margin_weighted_kl": bool(args.use_margin_weighted_kl),
            "margin_gamma_floor": float(args.margin_gamma_floor),
            "margin_hinge_alpha": float(args.margin_hinge_alpha),
            "use_fast_decode": not bool(args.no_fast_decode),
            "bench_decode": bool(args.bench_decode),
        }
        if args.save_student_pt is not None:
            live_kw["save_student_pt"] = args.save_student_pt
        rep = run_live_hf_qwen4_transpile_v80(**live_kw)
        print(dumps_strict_rfc8259(rep))
        return 0 if rep["ok"] else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
