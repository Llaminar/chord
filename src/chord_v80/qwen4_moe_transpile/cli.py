# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI, smoke, --plan-hf metadata validator & fail-closed --live-hf streaming entrypoint for Qwen4 Option C."""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.provenance import build_run_provenance_v80
from chord_v80.qwen4_moe_transpile.composed_student import Qwen4OptionCModelV80
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.safetensors_streaming import stream_transpile_hf_safetensors_v80
from chord_v80.qwen4_moe_transpile.selective_o6_healing import run_selective_o6_healing_v80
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
from chord_v80.qwen4_moe_transpile.streaming_builder import (
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
    plan_hf_33shard_streaming_order_v80,
)

__all__ = [
    "DEFAULT_QWEN4_MODEL_ID_V80",
    "_iter_tensors_v80",
    "build_qwen4_arg_parser_v80",
    "check_ozaki_fp64_env_v80",
    "generate_greedy_samples_v80",
    "main_qwen4_moe_transpile_v80",
    "plan_live_hf_qwen4_from_paths_v80",
    "run_live_hf_qwen4_transpile_v80",
    "run_qwen4_fakecuda_4dtype_audit_v80",
    "run_qwen4_moe_transpile_self_test_v80",
    "run_qwen4_moe_transpile_smoke_v80",
    "run_safetensors_dir_transpile_v80",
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
) -> list[dict[str, Any]]:
    """Run cached incremental greedy decoding on real prompts (dynamic EOS stopping, zero hardcoded IDs)."""
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    dev = student.embed_device
    samples: list[dict[str, Any]] = []
    for prompt in prompts:
        p_ids_list = _encode_text_ids_v80(tokenizer, prompt)
        if not p_ids_list:
            raise ValueError("Tokenizer returned empty prompt token list")
        p_ids = torch.tensor([p_ids_list], device=dev, dtype=torch.int64)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out = student(p_ids, use_dyadic_box=True, logits_to_keep=1)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        cache = out["cache"]
        gen_ids: list[int] = []
        stopped_on_eos = False
        t1 = time.perf_counter()
        if max_new_tokens > 0:
            next_id = int(out["logits"][0, -1, :].argmax(dim=-1).item())
            for step_i in range(max_new_tokens):
                gen_ids.append(next_id)
                if next_id in eos_ids:
                    stopped_on_eos = True
                    break
                if step_i + 1 >= max_new_tokens:
                    break
                step_t = torch.tensor([[next_id]], device=dev, dtype=torch.int64)
                out = student(step_t, cache=cache, use_dyadic_box=True, logits_to_keep=1)
                cache = out["cache"]
                next_id = int(out["logits"][0, -1, :].argmax(dim=-1).item())
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        decode_ms = (time.perf_counter() - t1) * 1000.0
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False) if hasattr(tokenizer, "decode") else ""
        samples.append(
            {
                "prompt": prompt,
                "prompt_tokens": len(p_ids_list),
                "generated_tokens": len(gen_ids),
                "generated_token_ids": gen_ids,
                "generated_text": str(gen_text),
                "stopped_on_eos": stopped_on_eos,
                "prefill_ms": round(prefill_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "decode_tok_s": round(len(gen_ids) / max(decode_ms / 1000.0, 1.0e-6), 2) if gen_ids else 0.0,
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


def run_qwen4_moe_transpile_smoke_v80(
    *,
    seed: int = 202660,
    heal_steps: int = 3,
    output_json: str | Path | None = None,
    argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run deterministic miniature Qwen4 Option C smoke pipeline with strict non-regression O6 & provenance."""
    cfg = build_mini_qwen4_config_v80()
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=seed, device="cpu", dtype=torch.bfloat16)
    calib_ids = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=seed + 1)
    eval_ids = _make_deterministic_tokens_v80(cfg.vocab_size, bsz=2, seq_len=16, seed=seed + 2)
    built = build_option_c_student_streaming_v80(
        teacher, calib_ids, quantize_w8=True, enforce_admission=True, ple_eval_ids=eval_ids
    )
    student: Qwen4OptionCModelV80 = built["student"]

    with torch.no_grad():
        o_box = student(eval_ids, use_dyadic_box=True)
        o_flat = student(eval_ids, use_dyadic_box=False)
        qsa_diff = float((o_box["logits"].to(torch.float32) - o_flat["logits"].to(torch.float32)).abs().max().item())
        mtp_o = student.draft_mtp(o_box["hidden"][:, :-1, :], eval_ids[:, 1:], use_dyadic_box=True)
        mtp_ok = bool(torch.isfinite(mtp_o["draft_logits"]).all().item())

    heal = run_selective_o6_healing_v80(
        student,
        teacher,
        calib_ids,
        eval_ids,
        steps=int(heal_steps),
        lr=2.0e-3,
        rollback_safe=True,
        max_kl_regression=0.0,
    )
    prov = build_run_provenance_v80(
        source_paths=["src/chord_v80/qwen4_moe_transpile"],
        model_id="synthetic://mini-qwen4-option-c",
        dataset_splits={"calib_tokens": calib_ids.tolist(), "eval_tokens": eval_ids.tolist()},
        argv=list(argv) if argv is not None else None,
        entrypoint="chord_v80.qwen4_moe_transpile.cli",
        seeds={"main": int(seed)},
        extra={"synthetic_verification_only": True, "lean_module": 60, "rule6_module": 61},
        probe_packages=False,
    )
    report: dict[str, Any] = {
        "ok": bool(built["ok"] and heal["ok"] and qsa_diff == 0.0 and mtp_ok and heal["kl_after"] <= heal["kl_before"]),
        "synthetic_verification_only": True,
        "seed": int(seed),
        "ozaki_env": check_ozaki_fp64_env_v80(),
        "slot_schedule": built["slot_allocation"]["slot_allocation"],
        "head_budget_manifest": built["head_budget_manifest"],
        "head_budget_validation": built["head_budget_validation"],
        "ple_prefetch_cert": built["ple_prefetch_cert"],
        "qsa_dyadic_vs_flat_max_diff": qsa_diff,
        "mtp_draft_ok": mtp_ok,
        "post_build_kl": built["post_build_kl"],
        "post_build_greedy_agreement": built["post_build_greedy_agreement"],
        "selective_o6_healing": {
            k: heal[k]
            for k in (
                "trainable_param_count o6_state_bytes steps_executed kl_before kl_after kl_delta "
                "greedy_agree_before greedy_agree_after rolled_back"
            ).split()
        },
        "run_provenance": prov,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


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
    )
    greedy_samples: list[dict[str, Any]] | None = None
    if real_text_eval and tok_obj is not None:
        eos_ids = _resolve_dynamic_eos_ids_v80(tok_obj, cfg)
        greedy_samples = generate_greedy_samples_v80(
            res["student"], tok_obj, _REAL_TEXT_GEN_PROMPTS_V80, eos_ids=eos_ids, max_new_tokens=int(gen_max_new_tokens)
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
        "head_budget_manifest": res["head_budget_manifest"],
        "ple_prefetch_cert": res["ple_prefetch_cert"],
        "mtp_transpiled": res["mtp_transpiled"],
        "mtp_tensors_supplied": res["mtp_tensors_supplied"],
        "mtp_tensors_consumed": res["mtp_tensors_consumed"],
        "post_build_kl": res["post_build_kl"],
        "post_build_greedy_agreement": res["post_build_greedy_agreement"],
        "cascade_pass4": res["cascade_pass4"],
        "shared_absorbed_layers": res["shared_absorbed_layers"],
        "selective_o6_healing": o6_summary,
        "greedy_samples": greedy_samples,
        "run_provenance": prov,
    }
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
    for k in ("--model-id", "--checkpoint-dir", "--config-json", "--index-json", "--output-json"):
        parser.add_argument(k, type=str, default=DEFAULT_QWEN4_MODEL_ID_V80 if k == "--model-id" else None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=202660)
    parser.add_argument("--heal-steps", type=int, default=None)
    parser.add_argument("--heal-lr", type=float, default=3.0e-5)
    parser.add_argument("--heal-bsz", type=int, default=32)
    parser.add_argument("--heal-micro-bsz", type=int, default=4)
    parser.add_argument("--heal-eval-interval", type=int, default=4)
    parser.add_argument("--ridge-lambda", type=float, default=None)
    parser.add_argument("--real-text-eval", action="store_true", help="Real-text calib/heal/eval + greedy generation")
    parser.add_argument("--calib-bsz", type=int, default=16)
    parser.add_argument("--calib-seq-len", type=int, default=64)
    parser.add_argument("--gen-max-new-tokens", type=int, default=32)
    parser.add_argument("--no-cascade-pass4", action="store_true")
    parser.add_argument("--no-absorb-shared", action="store_true")
    return parser


def main_qwen4_moe_transpile_v80(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on pass and 1 on fail-closed error."""
    parser = build_qwen4_arg_parser_v80()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.self_test:
            rep = run_qwen4_moe_transpile_self_test_v80(output_json=args.output_json)
            print(dumps_strict_rfc8259(rep))
            return 0 if rep["passed"] else 1
        if args.smoke:
            smoke_steps = 3 if args.heal_steps is None else int(args.heal_steps)
            rep = run_qwen4_moe_transpile_smoke_v80(
                seed=args.seed, heal_steps=smoke_steps, output_json=args.output_json, argv=argv
            )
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
        live_steps = 0 if args.heal_steps is None else int(args.heal_steps)
        rep = run_live_hf_qwen4_transpile_v80(
            model_id=args.model_id,
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            output_json=args.output_json,
            argv=argv,
            real_text_eval=bool(args.real_text_eval),
            calib_bsz=int(args.calib_bsz),
            calib_seq_len=int(args.calib_seq_len),
            gen_max_new_tokens=int(args.gen_max_new_tokens),
            ridge_lambda=args.ridge_lambda,
            heal_steps=live_steps,
            heal_lr=float(args.heal_lr),
            heal_bsz=int(args.heal_bsz),
            heal_micro_bsz=int(args.heal_micro_bsz),
            heal_eval_interval=int(args.heal_eval_interval),
            cascade_pass4=not bool(args.no_cascade_pass4),
            absorb_shared_residual=not bool(args.no_absorb_shared),
        )
        print(dumps_strict_rfc8259(rep))
        return 0 if rep["ok"] else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
