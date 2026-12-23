# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI for Chord v8.0 Black-Box Output-Only Model Recreation Stage 1 Probe."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from chord_v80.blackbox_recreation.ledgers import (
    CommonVocabMappingV80,
    check_l4_memory_admission_v80,
    measure_instantiated_model_ledger_v80,
)
from chord_v80.blackbox_recreation.pipeline import run_blackbox_recreation_probe_v80
from chord_v80.blackbox_recreation.self_test import run_self_test_v80
from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80, validate_run_provenance_v80

__all__ = [
    "build_arg_parser_v80",
    "main",
    "validate_live_hf_device_v80",
]


def validate_live_hf_device_v80(device_str: str) -> torch.device:
    """Hard-block ``--live-hf`` on CPU, unavailable CUDA, or out-of-range/wrapped CUDA ordinal (Rule #666)."""
    if not isinstance(device_str, str) or not device_str.strip():
        raise ValueError(f"device must be a non-empty string, got {device_str!r}")
    raw = device_str.strip()
    if raw == "cuda":
        idx = 0
    elif raw.startswith("cuda:"):
        suffix = raw[5:]
        if not suffix or not suffix.isascii() or not suffix.isdigit():
            raise RuntimeError(f"Refusing --live-hf: invalid CUDA device ordinal in {device_str!r}.")
        idx = int(suffix)
    else:
        raise RuntimeError(
            f"Refusing --live-hf on non-CUDA device {device_str!r} (Rule #666: live HF weights require CUDA GPU)."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Refusing --live-hf: CUDA is not available on this host.")
    n_dev = int(torch.cuda.device_count())
    if idx < 0 or idx >= n_dev:
        raise RuntimeError(f"Refusing --live-hf: CUDA device ordinal {idx} out of range [0, {n_dev}).")
    return torch.device(f"cuda:{idx}")


def _estimate_bf16_bytes_from_hf_config_v80(cfg: Any) -> int:
    """Conservative BF16 weight-byte estimate directly from AutoConfig BEFORE loading weights onto GPU."""
    v = int(getattr(cfg, "vocab_size", 0) or 0)
    h = int(getattr(cfg, "hidden_size", 0) or 0)
    n_l = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    inter = int(getattr(cfg, "intermediate_size", 0) or 0)
    n_h = int(getattr(cfg, "num_attention_heads", 1) or 1)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_h) or n_h)
    tie = bool(getattr(cfg, "tie_word_embeddings", False))
    if v <= 0 or h <= 0 or n_l <= 0:
        return 2 * max(1, v * max(1, h))
    hd = max(1, h // max(1, n_h))
    attn_bias = (h + 2 * n_kv * hd) if bool(getattr(cfg, "attention_bias", True)) else 0
    per_layer = (h * h) + 2 * (h * n_kv * hd) + (h * h) + 3 * (h * inter) + 2 * h + attn_bias
    emb_and_head = (v * h) if tie else (2 * v * h)
    return 2 * (n_l * per_layer + emb_and_head + h)


def _extract_shared_vocab_bijection_v80(raw_vocab: Any, shared_v: int, label: str) -> dict[int, str]:
    """Validate strict typed bijection from ``get_vocab()`` over shared IDs ``[0, shared_v)``."""
    if not isinstance(raw_vocab, Mapping):
        raise ValueError(f"{label} get_vocab() must return a Mapping")
    inv: dict[int, str] = {}
    for tok, tid in raw_vocab.items():
        if not isinstance(tok, str) or not tok:
            raise ValueError(f"{label} vocabulary contains non-string or empty token: {tok!r}")
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError(f"{label} vocabulary contains non-integer token ID for {tok!r}: {tid!r}")
        if 0 <= tid < shared_v:
            if tid in inv:
                raise ValueError(f"{label} vocabulary contains alias mapping to shared id={tid}: {inv[tid]!r}, {tok!r}")
            inv[tid] = tok
    if len(inv) != shared_v or len(set(inv.values())) != shared_v:
        raise ValueError(f"Incomplete or non-bijective {label} shared vocabulary coverage: {len(inv)} != {shared_v}")
    return inv


def _extract_shared_token_sequence_v80(tok: Any, shared_v: int, label: str) -> list[str]:
    """Independently validate a tokenizer via its strongest available interface before comparison."""
    get_v = getattr(tok, "get_vocab", None)
    conv = getattr(tok, "convert_ids_to_tokens", None)
    if callable(get_v):
        inv = _extract_shared_vocab_bijection_v80(get_v(), shared_v, label)
        seq = [inv[tid] for tid in range(shared_v)]
        if callable(conv):
            conv_toks = conv(list(range(shared_v)))
            if not isinstance(conv_toks, list) or conv_toks != seq:
                raise ValueError(f"{label} convert_ids_to_tokens() disagrees with get_vocab() over [0, {shared_v})")
        return seq
    if callable(conv):
        toks = conv(list(range(shared_v)))
        if (
            not isinstance(toks, list)
            or len(toks) != shared_v
            or any(not isinstance(t, str) or not t for t in toks)
            or len(set(toks)) != shared_v
        ):
            raise ValueError(
                f"{label} shared tokenizer has duplicate, empty, or incomplete tokens under convert_ids_to_tokens"
            )
        return toks
    raise ValueError(
        f"{label} tokenizer must expose get_vocab() or convert_ids_to_tokens() for shared alignment verification"
    )


def _verify_shared_tokenizer_alignment_v80(tok_t: Any, tok_s: Any, shared_v: int) -> None:
    """Verify teacher & student tokenizers form identical typed bijections over ``[0, shared_v)``."""
    seq_t = _extract_shared_token_sequence_v80(tok_t, shared_v, "teacher")
    seq_s = _extract_shared_token_sequence_v80(tok_s, shared_v, "student")
    for tid in range(shared_v):
        if seq_t[tid] != seq_s[tid]:
            raise ValueError(f"Shared tokenizer mismatch at id={tid}: teacher={seq_t[tid]!r} != student={seq_s[tid]!r}")


def _run_live_hf_admission_v80(
    *,
    teacher_id: str,
    student_id: str,
    device: torch.device,
    seed: int,
    output_path: Path | None,
    argv: list[str],
) -> dict[str, Any]:
    """Lazy-import HuggingFace live pre-allocation admission & tokenizer alignment check (CUDA ONLY)."""
    import transformers  # noqa: PLC0415

    tok_t = transformers.AutoTokenizer.from_pretrained(teacher_id)
    tok_s = transformers.AutoTokenizer.from_pretrained(student_id)
    cfg_t = transformers.AutoConfig.from_pretrained(teacher_id)
    cfg_s = transformers.AutoConfig.from_pretrained(student_id)

    v_t = int(cfg_t.vocab_size)
    v_s = int(cfg_s.vocab_size)
    eos_t = int(getattr(tok_t, "eos_token_id", 0) or 0)
    eos_s = int(getattr(tok_s, "eos_token_id", 0) or 0)
    pad_s = int(getattr(tok_s, "pad_token_id", eos_s) or eos_s)
    if eos_t != eos_s:
        raise ValueError(f"Tokenizer EOS mismatch: teacher eos={eos_t} != student eos={eos_s}")
    shared_v = min(v_t, v_s)
    _verify_shared_tokenizer_alignment_v80(tok_t, tok_s, shared_v)
    v_map = CommonVocabMappingV80(
        teacher_vocab_size=v_t,
        student_vocab_size=v_s,
        shared_vocab_size=shared_v,
        eos_token_id=eos_s,
        pad_token_id=pad_s,
    )

    # Check config-level L4 memory admission BEFORE loading or moving ANY weights onto CUDA!
    est_t_bytes = _estimate_bf16_bytes_from_hf_config_v80(cfg_t)
    est_s_bytes = _estimate_bf16_bytes_from_hf_config_v80(cfg_s)
    pre_admission = check_l4_memory_admission_v80(
        teacher_bytes=est_t_bytes,
        student_bytes=est_s_bytes,
        workspace_bytes=1_073_741_824,
        mode="phase_separated",
        optimizer_state_multiplier=4,
    )
    if not bool(pre_admission["admitted"]):
        raise RuntimeError(
            f"Pre-allocation L4 memory admission FAILED: estimated peak {pre_admission['peak_bytes']} B "
            f"> budget {pre_admission['vram_budget_bytes']} B"
        )

    model_s = (
        transformers.AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=torch.bfloat16).to(device).eval()
    )
    stu_ledger = measure_instantiated_model_ledger_v80(model_s)
    del model_s
    torch.cuda.empty_cache()

    model_t = (
        transformers.AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=torch.bfloat16).to(device).eval()
    )
    tea_ledger = measure_instantiated_model_ledger_v80(model_t)
    del model_t
    torch.cuda.empty_cache()

    admission = check_l4_memory_admission_v80(
        teacher_bytes=tea_ledger["weight_bytes"],
        student_bytes=stu_ledger["weight_bytes"],
        workspace_bytes=1_073_741_824,
        mode="phase_separated",
        optimizer_state_multiplier=4,
    )
    pkg_files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    provenance = build_run_provenance_v80(
        source_paths=pkg_files,
        model_id=f"{teacher_id}->{student_id}",
        argv=argv,
        entrypoint="chord_v80.blackbox_recreation.cli",
        seeds={"live_seed": seed},
        extra={"mode": "live_hf_admission_only", "teacher_id": teacher_id, "student_id": student_id},
        probe_packages=False,
    )
    validate_run_provenance_v80(provenance)

    payload: dict[str, Any] = {
        "schema_version": "chord.v8_0.blackbox_recreation_live_admission.v1",
        "status": "admitted" if admission["admitted"] else "rejected",
        "execution_scope": "admission_and_alignment_only",
        "teacher_id": teacher_id,
        "student_id": student_id,
        "tokenizer_vocab_sizes": {"teacher": len(tok_t), "student": len(tok_s)},
        "tokenizer_eos_aligned": True,
        "common_vocab_shared_size": v_map.shared_vocab_size,
        "pre_allocation_admission": pre_admission,
        "instantiated_ledgers": {"teacher": tea_ledger, "student": stu_ledger},
        "l4_phase_separated_admission": admission,
        "run_provenance": provenance,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(dumps_strict_rfc8259(payload) + "\n", encoding="utf-8")
    return payload


class _RaisingArgParserV80(argparse.ArgumentParser):
    """Non-exiting parser variant used to validate recorded CLI argv cleanly without stderr noise."""

    def error(self, message: str) -> Any:
        raise ValueError(f"Invalid CLI argv: {message}")

    def exit(self, status: int = 0, message: str | None = None) -> Any:
        raise ValueError(f"Invalid CLI argv exit(status={status}): {message or 'help/exit flag'}")


def build_arg_parser_v80(*, raise_on_error: bool = False) -> argparse.ArgumentParser:
    """Construct CLI parser for ``--self-test``, ``--smoke``, and CUDA-only ``--live-hf``."""
    parser_cls = _RaisingArgParserV80 if raise_on_error else argparse.ArgumentParser
    p = parser_cls(
        description="Chord v8.0 Black-Box Output-Only Model Recreation Stage 1 Probe",
        allow_abbrev=False,
        add_help=not raise_on_error,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run 10 analytical + 4-dtype FakeCUDA purity checks.")
    mode.add_argument("--smoke", action="store_true", help="Run synthetic Stage 1 probe across arms A0..A9.")
    mode.add_argument("--live-hf", action="store_true", help="Run CUDA-only live HF pre-allocation admission check.")
    p.add_argument("--teacher-id", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="HF teacher checkpoint ID.")
    p.add_argument("--student-id", type=str, default="Qwen/Qwen2.5-1.5B", help="HF student Hub checkpoint ID.")
    p.add_argument("--device", type=str, default="cpu", help="Execution device (live-hf requires cuda).")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed.")
    p.add_argument("--gen-tokens", type=int, default=4, help="Generated tokens per smoke probe query.")
    p.add_argument("--top-k", type=int, default=8, help="O2/O3+ top-K logprob cardinality.")
    p.add_argument("--output", type=str, default=None, help="Optional output path for strict RFC-8259 JSON.")
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit code ``0`` on success and ``1`` on failure."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser_v80().parse_args(raw_argv)
    out_path = Path(args.output) if args.output else None

    if args.self_test:
        res = run_self_test_v80()
        text = dumps_strict_rfc8259(res)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if bool(res["self_test_passed"]) else 1

    if args.smoke:
        res = run_blackbox_recreation_probe_v80(
            seed=int(args.seed),
            device=str(args.device),
            gen_tokens=int(args.gen_tokens),
            top_k=int(args.top_k),
            evaluation_mode="synthetic_smoke",
            argv=raw_argv,
        )
        text = dumps_strict_rfc8259(res)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if bool(res["ok"]) else 1

    try:
        dev = validate_live_hf_device_v80(str(args.device))
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    res_live = _run_live_hf_admission_v80(
        teacher_id=str(args.teacher_id),
        student_id=str(args.student_id),
        device=dev,
        seed=int(args.seed),
        output_path=out_path,
        argv=raw_argv,
    )
    print(dumps_strict_rfc8259(res_live))
    return 0 if res_live.get("status") == "admitted" else 1
