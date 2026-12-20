# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""CLI entry point and calibration loader for Chord v8.0 Out-of-Core Streaming Transpiler."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259, loads_strict_rfc8259
from chord_v80.ooc_streaming.config import OOCTranspileConfigV80, parse_model_profile_from_config_json_v80
from chord_v80.ooc_streaming.ledger import _select_compute_dtype, _validate_bool, _validate_int
from chord_v80.ooc_streaming.planner import discover_live_hardware_profile_v80
from chord_v80.ooc_streaming.reference import resolve_hf_checkpoint_dir_v80
from chord_v80.ooc_streaming.safetensors_reader import LazySafetensorsReaderV80
from chord_v80.ooc_streaming.transpiler import StreamingOOCTranspilerV80


def _build_real_calibration_ids_v80(
    ckpt_dir: Path,
    *,
    vocab_size: int,
    n_cal: int,
    seq_len: int,
    seed: int,
    cal_tokens_file: str | None = None,
    allow_synthetic_cal: bool = False,
    device: torch.device | None = None,
) -> tuple[Tensor, str]:
    """Fail-closed calibration token loader (strict int/bool check, zero silent fallback)."""
    allow_syn = _validate_bool(allow_synthetic_cal, "allow_synthetic_cal")
    n_c = _validate_int(n_cal, "n_cal", min_val=1)
    s_len = _validate_int(seq_len, "seq_len", min_val=1)
    bsz = max(1, (n_c + s_len - 1) // s_len)
    need = bsz * s_len

    if cal_tokens_file is not None:
        p = Path(cal_tokens_file)
        if not p.is_file():
            raise FileNotFoundError(f"--cal-tokens-file not found: {p}")
        data = loads_strict_rfc8259(p.read_text(encoding="utf-8"))
        if not isinstance(data, list) or len(data) < need:
            raise ValueError(f"--cal-tokens-file must contain JSON list of >= {need} int token IDs")
        ids: list[int] = []
        for idx, v in enumerate(data[:need]):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"--cal-tokens-file[{idx}] must be int (not bool/float/str), got {v!r}")
            if v < 0 or v >= vocab_size:
                raise ValueError(f"--cal-tokens-file[{idx}]={v} out of range [0, {vocab_size})")
            ids.append(v)
        return torch.tensor(ids, dtype=torch.long).view(bsz, s_len), f"file:{p}"

    has_tokenizer_files = any(
        (ckpt_dir / fn).is_file()
        for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model")
    )
    if has_tokenizer_files:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
        passages = [
            (
                "In numerical linear algebra, the Woodbury matrix identity expresses the inverse "
                "of a low-rank update in terms of the original inverse.\n"
            ),
            (
                "def solve_schur_complement(p_mat, q_mat, d_mat, rhs):\n"
                "    return d_mat - q_mat.T @ p_mat.inverse() @ q_mat\n"
            ),
            (
                "A three-stage double-buffered GPU pipeline overlaps H2D DMA transfers, "
                "matrix multiplication, and D2H writeback.\n"
            ),
        ]
        buf: list[int] = []
        rep_i = 0
        while len(buf) < need:
            text = f"Passage {rep_i}: " + passages[rep_i % len(passages)]
            encoded = tok.encode(text, add_special_tokens=False)
            if not encoded:
                raise ValueError("Tokenizer returned empty token sequence for non-empty calibration passage")
            for t in encoded:
                if isinstance(t, bool) or not isinstance(t, int) or t < 0 or t >= vocab_size:
                    raise ValueError(f"Tokenizer produced out-of-range token ID {t!r} for vocab_size={vocab_size}")
                buf.append(t)
            rep_i += 1
        return torch.tensor(buf[:need], dtype=torch.long).view(bsz, s_len), "hf_local_tokenizer_passages"

    if not allow_syn:
        raise FileNotFoundError(
            f"No tokenizer files found in {ckpt_dir} and no --cal-tokens-file provided "
            f"(pass --allow-synthetic-cal to permit deterministic synthetic token IDs)"
        )
    gen_dev = device if device is not None else torch.device("cpu")
    gen = torch.Generator(device=gen_dev).manual_seed(seed)
    return (
        torch.randint(0, vocab_size, (bsz, s_len), generator=gen, dtype=torch.long, device=gen_dev),
        f"synthetic_uniform_seed_{seed}",
    )


def run_hf_model_ooc_v80(args: argparse.Namespace) -> dict[str, Any]:
    """Production ``--hf-model`` driver: streams real safetensors shards on CUDA (fail-closed on CPU)."""
    dev = torch.device(args.device) if args.device else torch.device("cuda")
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Production --hf-model requires a live CUDA GPU (AGENTS.md Rule 1); "
            f"CPU execution/fallback is forbidden (device={dev}, cuda_available={torch.cuda.is_available()})."
        )
    ckpt_dir = resolve_hf_checkpoint_dir_v80(args.hf_model)
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (Path.cwd() / "chord_v80_ooc_compiled")

    with LazySafetensorsReaderV80(ckpt_dir) as r_probe:
        total_w = r_probe.total_weight_bytes
        emb_m = r_probe.meta("model.embed_tokens.weight")
        compute_dtype = _select_compute_dtype(args.dtype, dev)
        prof, _ = parse_model_profile_from_config_json_v80(
            ckpt_dir / "config.json",
            total_w_in_bytes=total_w,
            weight_elem_bytes=emb_m.elem_bytes,
            out_elem_bytes=compute_dtype.itemsize,
        )

    hw = discover_live_hardware_profile_v80(
        max_vram_bytes=args.max_vram_bytes,
        max_ram_bytes=args.max_ram_bytes,
        max_disk_bytes=args.max_disk_bytes,
        device=dev,
    )
    cfg = OOCTranspileConfigV80(
        schedule=args.schedule,
        ffn_keep_ratio=args.ffn_keep_ratio,
        ridge_mu=args.ridge_mu,
        ridge_rel_floor=getattr(args, "ridge_rel_floor", 5e-4),
        vocab_head_size=args.vocab_head_size,
        vocab_tail_rank=args.vocab_tail_rank,
        fit_terminal_rms_gain=not args.no_terminal_rms_gain,
        force_activation_spill=args.force_activation_spill,
        seed=args.seed,
    )
    cal_ids, cal_source = _build_real_calibration_ids_v80(
        ckpt_dir,
        vocab_size=prof.vocab_size,
        n_cal=args.n_cal,
        seq_len=args.seq_len,
        seed=args.seed,
        cal_tokens_file=args.cal_tokens_file,
        allow_synthetic_cal=getattr(args, "allow_synthetic_cal", False),
        device=dev,
    )
    return StreamingOOCTranspilerV80(
        ckpt_dir, out_dir, cfg=cfg, hw=hw, device=dev, compute_dtype=compute_dtype
    ).run(
        cal_ids,
        calibration_source=cal_source,
        hf_model_label=args.hf_model,
        mode_label="hf_model_ooc_transpile",
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chord v8.0 Optimal Out-of-Core RAM/SSD-to-GPU Streaming Transpiler")
    p.add_argument("--self-test", action="store_true", help="Run synthetic OOC vs monolithic & FakeCUDA suite")
    p.add_argument("--smoke", action="store_true", help="Run fast synthetic multi-shard 2-pass smoke + L4 ledger")
    p.add_argument("--hf-model", type=str, default=None, help="Local checkpoint directory or HF repo ID")
    p.add_argument("--output-dir", type=str, default=None, help="Output directory for compiled safetensors shards")
    p.add_argument("--schedule", type=str, choices=("1pass", "2pass"), default="2pass")
    p.add_argument("--ffn-keep-ratio", type=float, default=0.75)
    p.add_argument("--ridge-mu", type=float, default=1e-4)
    p.add_argument("--ridge-rel-floor", type=float, default=5e-4)
    p.add_argument("--vocab-head-size", type=int, default=8192)
    p.add_argument("--vocab-tail-rank", type=int, default=0)
    p.add_argument("--no-terminal-rms-gain", action="store_true")
    p.add_argument("--force-activation-spill", action="store_true")
    p.add_argument("--n-cal", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--cal-tokens-file", type=str, default=None)
    p.add_argument("--allow-synthetic-cal", action="store_true")
    p.add_argument("--max-vram-bytes", type=int, default=None)
    p.add_argument("--max-ram-bytes", type=int, default=None)
    p.add_argument("--max-disk-bytes", type=int, default=None)
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=8001)
    p.add_argument("--out-json", type=str, default=None)
    return p


def main(
    argv: Sequence[str] | None = None,
    *,
    self_test_fn: Callable[..., dict[str, Any]] | None = None,
    smoke_fn: Callable[..., dict[str, Any]] | None = None,
) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    modes_selected = sum(bool(x) for x in (args.self_test, args.smoke, args.hf_model is not None))
    if modes_selected == 0:
        parser.error("Specify exactly one of --self-test, --smoke, or --hf-model")
    if modes_selected > 1:
        parser.error("--self-test, --smoke, and --hf-model are mutually exclusive")

    dev = torch.device(args.device) if args.device else None
    if args.self_test:
        if self_test_fn is None:
            raise RuntimeError(
                "self_test_fn must be provided "
                "(use benchmarks/v7_0_transport/streaming_ooc_transpiler_v80.py --self-test)"
            )
        out = self_test_fn(device=dev)
    elif args.smoke:
        if smoke_fn is None:
            raise RuntimeError(
                "smoke_fn must be provided (use benchmarks/v7_0_transport/streaming_ooc_transpiler_v80.py --smoke)"
            )
        out = smoke_fn(device=dev)
    else:
        out = run_hf_model_ooc_v80(args)

    text = dumps_strict_rfc8259(out, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        atomic_write_text(Path(args.out_json), text)
    sys.stdout.write(text)
    return 0
