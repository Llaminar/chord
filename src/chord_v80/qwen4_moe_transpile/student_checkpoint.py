# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Atomic .pt persistence & fast reload for transpiled Qwen4 Option C students (pre- and post-O6)."""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.provenance import build_run_provenance_v80
from chord_v80.qwen4_moe_transpile.composed_student import (
    Qwen4DecoderLayerV80,
    Qwen4OptionCModelV80,
    Qwen4QSASparseAttentionV80,
    W8EmbeddingV80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.fast_decode_bench import benchmark_qwen4_fast_decode_v80
from chord_v80.qwen4_moe_transpile.fast_decode_engine import analyze_qwen4_decode_roofline_v80
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import Logical256AliasedMoEV80
from chord_v80.qwen4_moe_transpile.safetensors_io import SafetensorsShardReaderV80, _load_ple_from_reader_v80
from chord_v80.qwen4_moe_transpile.selective_o6_healing import AdaptedLogicalMoEV80, run_selective_o6_healing_v80
from chord_v80.qwen4_moe_transpile.self_test import (
    _REAL_TEXT_GEN_PROMPTS_V80,
    _make_deterministic_tokens_v80,
    check_ozaki_fp64_env_v80,
)
from chord_v80.qwen4_moe_transpile.streaming_builder import (
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
)
from chord_v80.qwen4_moe_transpile.tiered_ple import PLEAddressingBuffersV80, TieredLosslessPLETableV80

__all__ = [
    "STUDENT_CHECKPOINT_FORMAT_V80",
    "load_qwen4_student_checkpoint_v80",
    "run_loaded_student_checkpoint_v80",
    "run_qwen4_moe_transpile_smoke_v80",
    "save_qwen4_student_checkpoint_v80",
]

STUDENT_CHECKPOINT_FORMAT_V80: str = "chord_v80_qwen4_option_c_student_v1"
_INLINE_PLE_MAX_BYTES_V80: int = 64 * (1 << 20)
_DTYPE_TO_STR_V80: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.float64: "float64",
}
_STR_TO_DTYPE_V80: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR_V80.items()}


def _extract_max_head_budget_v80(student: Qwen4OptionCModelV80) -> int | None:
    for layer in student.layers:
        if isinstance(layer, Qwen4DecoderLayerV80) and isinstance(layer.attn_block, Qwen4QSASparseAttentionV80):
            return int(layer.attn_block.max_head_budget)
    return None


@torch.no_grad()
def save_qwen4_student_checkpoint_v80(
    student: Qwen4OptionCModelV80,
    path: str | Path,
    *,
    source_checkpoint_dir: str | Path | None = None,
    save_ple_backing: bool | None = None,
    release_student: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a transpiled Qwen4 Option C student (inline small PLE or external HF PLE reference).

    When ``not inline_ple``, omits ``ple_table.hot_rows`` (reconstructed bit-exact from Tier-1 backing +
    ``ple_table.directory`` on reload) and, if ``release_student=True``, releases the 40.96 GB host PLE
    backing table before moving CUDA tensors to CPU so peak host RAM stays under ~17 GB on 54 GB hosts.
    """
    if not isinstance(student, Qwen4OptionCModelV80):
        raise TypeError(f"Expected Qwen4OptionCModelV80, got {type(student).__name__}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(student.cfg)
    cfg_dict["layer_types"] = list(student.cfg.layer_types)

    adapted_layers: dict[str, dict[str, int]] = {}
    for l_idx, layer in enumerate(student.layers):
        if isinstance(layer, Qwen4DecoderLayerV80) and isinstance(layer.moe_block, AdaptedLogicalMoEV80):
            ad = layer.moe_block.down_adapter
            adapted_layers[str(l_idx)] = {"rank": int(ad.rank), "num_adapted_slots": int(ad.num_adapted_slots)}
    mtp_adapted: dict[str, int] | None = None
    if student.mtp_block is not None and isinstance(student.mtp_block.moe_block, AdaptedLogicalMoEV80):
        ad_m = student.mtp_block.moe_block.down_adapter
        mtp_adapted = {"rank": int(ad_m.rank), "num_adapted_slots": int(ad_m.num_adapted_slots)}

    backing = student.ple_table.backing_table
    backing_shape = [int(d) for d in backing.shape]
    backing_dtype_str = _DTYPE_TO_STR_V80[backing.dtype]
    backing_bytes = int(backing.numel()) * int(backing.element_size())
    inline_ple = (
        (backing_bytes <= _INLINE_PLE_MAX_BYTES_V80 or source_checkpoint_dir is None)
        if save_ple_backing is None
        else bool(save_ple_backing)
    )
    hot_rows_omitted = not inline_ple
    hot_t = student.ple_table.hot_rows
    ple_meta: dict[str, Any] = {
        "shard_rows": int(student._ple_shard_rows),
        "total_rows": int(student._ple_total_rows),
        "eos_token_id": student._ple_eos_token_id,
        "from_checkpoint": bool(student._ple_from_checkpoint),
        "backing_shape": backing_shape,
        "backing_dtype": backing_dtype_str,
        "hot_rows_omitted": hot_rows_omitted,
        "hot_rows_shape": [int(d) for d in hot_t.shape],
        "hot_rows_dtype": _DTYPE_TO_STR_V80[hot_t.dtype],
        "source_checkpoint_dir": str(source_checkpoint_dir) if source_checkpoint_dir is not None else None,
    }
    inline_backing_cpu: Tensor | None = backing.detach().to(device="cpu") if inline_ple else None
    if release_student and not inline_ple:
        student.ple_table._host_backing_table = torch.empty((0, backing_shape[1]), dtype=backing.dtype)
        del backing
        gc.collect()

    state_cpu: dict[str, Tensor] = {}
    for k, v in student.state_dict().items():
        if hot_rows_omitted and k == "ple_table.hot_rows":
            continue
        state_cpu[k] = v.detach().to(device="cpu")
    payload: dict[str, Any] = {
        "format_version": STUDENT_CHECKPOINT_FORMAT_V80,
        "config": cfg_dict,
        "dtype": _DTYPE_TO_STR_V80[student.exec_dtype],
        "is_teacher": bool(student.is_teacher),
        "budget_policy": str(student.budget_policy),
        "main_slot_schedule": [int(s) for s in student.main_slot_schedule],
        "mtp_slots": int(student.mtp_slots),
        "quantize_embed_w8": bool(isinstance(student.embed_tokens, W8EmbeddingV80)),
        "max_head_budget": _extract_max_head_budget_v80(student),
        "adapted_layers": adapted_layers,
        "mtp_adapted": mtp_adapted,
        "ple_meta": ple_meta,
        "ple_backing_inline": inline_ple,
        "ple_backing_table": inline_backing_cpu,
        "state_dict": state_cpu,
        "metadata": dict(metadata) if metadata is not None else {},
    }
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    num_tensors = len(state_cpu)
    del payload, state_cpu, inline_backing_cpu
    gc.collect()
    return {
        "path": str(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "format_version": STUDENT_CHECKPOINT_FORMAT_V80,
        "ple_backing_inline": inline_ple,
        "hot_rows_omitted": hot_rows_omitted,
        "num_state_tensors": num_tensors,
        "adapted_layer_count": len(adapted_layers),
    }


@torch.no_grad()
def _reconstruct_hot_ple_rows_v80(
    backing: Tensor, dir_cpu: Tensor, dst_hot: Tensor, *, chunk_rows: int = 262_144
) -> None:
    """Populate Tier-0 VRAM ``hot_rows`` bit-exact from host Tier-1 ``backing`` & ``directory`` in bounded chunks."""
    hot_row_ids = torch.nonzero(dir_cpu >= 0, as_tuple=False).squeeze(-1)
    n_hot = int(hot_row_ids.numel())
    if n_hot == 0:
        return
    hot_slots = dir_cpu.index_select(0, hot_row_ids).to(torch.int64)
    dst_dev, dst_dt = dst_hot.device, dst_hot.dtype
    for s0 in range(0, n_hot, chunk_rows):
        s1 = min(n_hot, s0 + chunk_rows)
        vals = backing.index_select(0, hot_row_ids[s0:s1]).to(device=dst_dev, dtype=dst_dt)
        dst_hot.index_copy_(0, hot_slots[s0:s1].to(device=dst_dev), vals)


@torch.no_grad()
def load_qwen4_student_checkpoint_v80(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    checkpoint_dir: str | Path | None = None,
) -> tuple[Qwen4OptionCModelV80, dict[str, Any]]:
    """Fail-closed reload of a saved Qwen4 Option C student (low host-RAM peak: GPU load before Tier-1 PLE)."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Saved student checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != STUDENT_CHECKPOINT_FORMAT_V80:
        raise ValueError(f"Unsupported student checkpoint format in {ckpt_path}")

    raw_cfg = dict(payload["config"])
    raw_cfg["layer_types"] = tuple(str(x) for x in raw_cfg["layer_types"])
    cfg = Qwen4OptionCConfigV80(**raw_cfg)
    exec_dtype = _STR_TO_DTYPE_V80[str(payload["dtype"])]
    state_dict: dict[str, Tensor] = payload["state_dict"]
    ple_meta: dict[str, Any] = payload["ple_meta"]
    inline_ple = bool(payload["ple_backing_inline"])
    hot_omitted = bool(ple_meta.get("hot_rows_omitted", False))
    exp_shape = [int(d) for d in ple_meta["backing_shape"]]
    exp_dtype = _STR_TO_DTYPE_V80[str(ple_meta["backing_dtype"])]

    src_dir: str | Path | None = None
    inline_backing: Tensor | None = None
    if inline_ple:
        raw_bk = payload["ple_backing_table"]
        if not isinstance(raw_bk, Tensor):
            raise ValueError("Inline PLE checkpoint missing ple_backing_table tensor")
        inline_backing = raw_bk
    else:
        src_dir = checkpoint_dir if checkpoint_dir is not None else ple_meta.get("source_checkpoint_dir")
        if src_dir is None:
            raise ValueError("External PLE backing checkpoint requires checkpoint_dir or saved source_checkpoint_dir")

    ple_bufs = PLEAddressingBuffersV80(
        layer_multipliers=state_dict["ple_layer_multipliers"].to(torch.int64),
        ngram_heads_offsets=state_dict["ple_ngram_heads_offsets"].to(torch.int64),
        ngram_heads_vocab_sizes=state_dict["ple_ngram_heads_vocab_sizes"].to(torch.int64),
        shard_rows=int(ple_meta["shard_rows"]),
        total_rows=int(ple_meta["total_rows"]),
        eos_token_id=ple_meta["eos_token_id"],
        from_checkpoint=bool(ple_meta["from_checkpoint"]),
    )

    dev = torch.device(device)
    placeholder_bk = torch.empty((1, exp_shape[1]), dtype=exp_dtype, device="cpu")
    ple_table = TieredLosslessPLETableV80(placeholder_bk, torch.empty((0,), dtype=torch.int64), hot_device=dev)
    saved_dir = state_dict["ple_table.directory"]
    ple_table.directory = torch.empty(saved_dir.shape, device=dev, dtype=saved_dir.dtype)
    if hot_omitted:
        hot_shape = tuple(int(d) for d in ple_meta["hot_rows_shape"])
        hot_dt = _STR_TO_DTYPE_V80[str(ple_meta["hot_rows_dtype"])]
    else:
        saved_hot = state_dict["ple_table.hot_rows"]
        hot_shape, hot_dt = tuple(saved_hot.shape), saved_hot.dtype
    ple_table.hot_rows = torch.empty(hot_shape, device=dev, dtype=hot_dt)

    student = Qwen4OptionCModelV80(
        cfg,
        slot_schedule=[int(x) for x in payload["main_slot_schedule"]],
        mtp_slots=int(payload["mtp_slots"]),
        is_teacher=bool(payload["is_teacher"]),
        ple_table=ple_table,
        ple_buffers=ple_bufs,
        max_head_budget=payload.get("max_head_budget"),
        budget_policy=str(payload["budget_policy"]),
        quantize_embed_w8=bool(payload["quantize_embed_w8"]),
        device=dev,
        dtype=exec_dtype,
    )
    adapted_layers: dict[str, dict[str, int]] = payload.get("adapted_layers", {})
    for l_str, ad_cfg in adapted_layers.items():
        layer = student.layers[int(l_str)]
        if isinstance(layer, Qwen4DecoderLayerV80) and isinstance(layer.moe_block, Logical256AliasedMoEV80):
            layer.moe_block = AdaptedLogicalMoEV80(
                layer.moe_block, rank=int(ad_cfg["rank"]), num_adapted_slots=int(ad_cfg["num_adapted_slots"])
            )
    mtp_ad = payload.get("mtp_adapted")
    if (
        isinstance(mtp_ad, dict)
        and student.mtp_block is not None
        and isinstance(student.mtp_block.moe_block, Logical256AliasedMoEV80)
    ):
        student.mtp_block.moe_block = AdaptedLogicalMoEV80(
            student.mtp_block.moe_block, rank=int(mtp_ad["rank"]), num_adapted_slots=int(mtp_ad["num_adapted_slots"])
        )

    incompat = student.load_state_dict(state_dict, strict=False)
    exp_missing = ["ple_table.hot_rows"] if hot_omitted else []
    if list(incompat.unexpected_keys) or list(incompat.missing_keys) != exp_missing:
        raise RuntimeError(
            f"State dict mismatch loading {ckpt_path}: missing={list(incompat.missing_keys)}, "
            f"unexpected={list(incompat.unexpected_keys)}"
        )

    dir_cpu: Tensor | None = state_dict["ple_table.directory"].detach().to(device="cpu") if hot_omitted else None
    saved_meta = dict(payload.get("metadata", {}))
    adapted_cnt = len(adapted_layers)
    # Release CPU state_dict (~14 GB) BEFORE loading external 40.96 GB Tier-1 PLE into host RAM!
    del state_dict, payload
    gc.collect()

    if inline_backing is not None:
        backing = inline_backing
    else:
        backing, _ = _load_ple_from_reader_v80(cfg, SafetensorsShardReaderV80(src_dir))  # type: ignore[arg-type]
    if [int(d) for d in backing.shape] != exp_shape or backing.dtype != exp_dtype:
        raise ValueError(
            f"PLE backing mismatch: got {list(backing.shape)}/{backing.dtype}, expected {exp_shape}/{exp_dtype}"
        )
    student.ple_table._host_backing_table = backing.detach()
    if dir_cpu is not None:
        _reconstruct_hot_ple_rows_v80(backing, dir_cpu, student.ple_table.hot_rows)
        del dir_cpu

    student.eval()
    info = {
        "path": str(ckpt_path),
        "format_version": STUDENT_CHECKPOINT_FORMAT_V80,
        "ple_backing_inline": inline_ple,
        "hot_rows_omitted": hot_omitted,
        "adapted_layer_count": adapted_cnt,
        "metadata": saved_meta,
    }
    return student, info


def run_loaded_student_checkpoint_v80(
    student_pt_path: str | Path,
    *,
    model_id: str,
    checkpoint_dir: str | Path | None = None,
    device: str = "cpu",
    output_json: str | Path | None = None,
    argv: Sequence[str] | None = None,
    real_text_eval: bool = False,
    gen_max_new_tokens: int = 32,
    use_fast_decode: bool = True,
    bench_decode: bool = False,
    tokenizer: Any | None = None,
    load_tokenizer_fn: Callable[[Path, str], Any],
    resolve_eos_fn: Callable[[Any, Qwen4OptionCConfigV80], set[int]],
    generate_samples_fn: Callable[..., list[dict[str, Any]]],
) -> dict[str, Any]:
    """Load a saved Option C student .pt and run optional fast greedy decode & roofline/tok-s benchmark."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    student, load_info = load_qwen4_student_checkpoint_v80(
        student_pt_path, device=device, checkpoint_dir=checkpoint_dir
    )
    cfg = student.cfg
    greedy_samples: list[dict[str, Any]] | None = None
    if real_text_eval:
        tok_obj = tokenizer
        if tok_obj is None:
            tok_dir = Path(checkpoint_dir) if checkpoint_dir is not None else Path(".")
            tok_obj = load_tokenizer_fn(tok_dir, model_id)
        eos_ids = resolve_eos_fn(tok_obj, cfg)
        greedy_samples = generate_samples_fn(
            student,
            tok_obj,
            _REAL_TEXT_GEN_PROMPTS_V80,
            eos_ids=eos_ids,
            max_new_tokens=int(gen_max_new_tokens),
            use_fast_engine=bool(use_fast_decode),
        )
    fast_decode_bench = None
    if bench_decode:
        fast_decode_bench = benchmark_qwen4_fast_decode_v80(
            student,
            prompt_len=min(16, max(2, cfg.max_resident_context // 4)),
            max_ctx=min(256, cfg.max_resident_context),
        )
    peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    saved_meta = load_info.get("metadata", {})
    synth_flag = bool(saved_meta.get("synthetic_verification_only", dev.type != "cuda"))
    prov = build_run_provenance_v80(
        source_paths=["src/chord_v80/qwen4_moe_transpile"],
        model_id=model_id,
        argv=list(argv) if argv is not None else None,
        entrypoint="chord_v80.qwen4_moe_transpile.cli",
        extra={
            "device": device,
            "loaded_student_pt": str(student_pt_path),
            "real_text_eval": bool(real_text_eval),
            "bench_decode": bool(bench_decode),
            "synthetic_verification_only": synth_flag,
        },
        probe_packages=False,
    )
    report: dict[str, Any] = {
        "ok": True,
        "loaded_student_pt": load_info,
        "synthetic_verification_only": synth_flag,
        "model_id": model_id,
        "device": device,
        "dtype": _DTYPE_TO_STR_V80[student.exec_dtype],
        "peak_vram_bytes": peak_vram_bytes,
        "ozaki_env": check_ozaki_fp64_env_v80(),
        "slot_schedule": list(student.main_slot_schedule),
        "greedy_samples": greedy_samples,
        "fast_decode_benchmark": fast_decode_bench,
        "decode_roofline": analyze_qwen4_decode_roofline_v80(cfg),
        "run_provenance": prov,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


def run_qwen4_moe_transpile_smoke_v80(
    *,
    seed: int = 202660,
    heal_steps: int = 3,
    output_json: str | Path | None = None,
    save_student_pt: str | Path | None = None,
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
        "saved_student_pt": (
            save_qwen4_student_checkpoint_v80(
                student, save_student_pt, metadata={"synthetic_verification_only": True, "seed": int(seed)}
            )
            if save_student_pt is not None
            else None
        ),
        "run_provenance": prov,
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report
