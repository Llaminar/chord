# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Reusable Step 2 (Qwen4-35B -> 11.99B) competency evaluator using RAM-safe .pt load & FastDecodeEngine."""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.competency_eval.backend import SyntheticByteTokenizerV80
from chord_v80.competency_eval.hf_loaders import (
    load_gsm8k_dataset_v80,
    load_humaneval_dataset_v80,
    load_mmlu_dataset_v80,
)
from chord_v80.competency_eval.humaneval_eval import HumanEvalProblemV80, evaluate_humaneval_v80
from chord_v80.competency_eval.math_eval import MathProblemV80, evaluate_gsm8k_v80
from chord_v80.competency_eval.mc_eval import MultipleChoiceItemV80, evaluate_multiple_choice_v80
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.provenance import build_run_provenance_v80
from chord_v80.qwen4_moe_transpile.cli import (
    DEFAULT_QWEN4_MODEL_ID_V80,
    _load_real_tokenizer_v80,
    _resolve_dynamic_eos_ids_v80,
)
from chord_v80.qwen4_moe_transpile.composed_student import Qwen4OptionCModelV80
from chord_v80.qwen4_moe_transpile.fast_decode_engine import (
    FastQwen4DecodeEngineV80,
    analyze_qwen4_decode_roofline_v80,
)
from chord_v80.qwen4_moe_transpile.margin_weighted_transpile import detect_periodic_loop_and_eos_metrics_v80
from chord_v80.qwen4_moe_transpile.self_test import check_ozaki_fp64_env_v80
from chord_v80.qwen4_moe_transpile.streaming_builder import (
    build_mini_qwen4_config_v80,
    build_mini_qwen4_teacher_v80,
    build_option_c_student_streaming_v80,
)
from chord_v80.qwen4_moe_transpile.student_checkpoint import (
    load_qwen4_student_checkpoint_v80,
    save_qwen4_student_checkpoint_v80,
)

__all__ = (
    "SUPPORTED_QWEN4_COMPETENCY_PILLARS_V80 Qwen4FastCompetencyAdapterV80 "
    "build_qwen4_competency_parser_v80 main_qwen4_competency_v80 "
    "run_qwen4_competency_eval_v80 run_qwen4_competency_smoke_v80"
).split()

SUPPORTED_QWEN4_COMPETENCY_PILLARS_V80: tuple[str, ...] = ("mmlu", "gsm8k", "humaneval")


def _strip_left_pad_sequences_v80(input_ids: Tensor, attention_mask: Tensor | None) -> list[list[int]]:
    """Recover exact unpadded token sequences from left-padded ``[B, P]`` batch (zero pad pollution on GDN/PLE)."""
    ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64).tolist()
    if attention_mask is None:
        return [[int(t) for t in row] for row in ids_cpu]
    mask_cpu = attention_mask.detach().to(device="cpu", dtype=torch.int64).tolist()
    out: list[list[int]] = []
    for row, mrow in zip(ids_cpu, mask_cpu, strict=True):
        seq = [int(t) for t, m in zip(row, mrow, strict=True) if int(m) != 0]
        out.append(seq if seq else [int(row[-1])])
    return out


def _resolve_pad_id_v80(tokenizer: Any, eos_ids: set[int]) -> int:
    raw_pad = getattr(tokenizer, "pad_token_id", None)
    if isinstance(raw_pad, int) and not isinstance(raw_pad, bool) and raw_pad >= 0:
        return int(raw_pad)
    return min(eos_ids) if eos_ids else 0


class Qwen4FastCompetencyAdapterV80:
    """Adapter connecting ``Qwen4OptionCModelV80`` + batched ``FastQwen4DecodeEngineV80`` to ``competency_eval``."""

    def __init__(
        self,
        student: Qwen4OptionCModelV80,
        *,
        batch_size: int = 4,
        max_ctx: int = 1536,
        enable_cuda_graph: bool = True,
    ) -> None:
        if not isinstance(student, Qwen4OptionCModelV80):
            raise TypeError(f"Expected Qwen4OptionCModelV80, got {type(student).__name__}")
        if int(batch_size) < 1 or int(max_ctx) < 16:
            raise ValueError(f"Expected batch_size >= 1 and max_ctx >= 16, got {batch_size}, {max_ctx}")
        self.student, self.dev = student, student.embed_device
        self.batch_size = int(batch_size)
        self.max_ctx = min(int(max_ctx), int(student.cfg.max_resident_context))
        self.enable_cuda_graph = bool(enable_cuda_graph and self.dev.type == "cuda")
        self._eng_b1: FastQwen4DecodeEngineV80 | None = None
        self._eng_bn: FastQwen4DecodeEngineV80 | None = None
        self.fast_b1_calls, self.fast_bn_calls, self.generated_tokens_total = 0, 0, 0
        self.prefill_ms_total, self.decode_ms_total = 0.0, 0.0
        self._gen_records: list[list[int]] = []
        self._gen_eos_ids: set[int] = set()
        self._gen_max_new: int = 1

    def _get_engine(self, bsz: int) -> FastQwen4DecodeEngineV80:
        if bsz == 1:
            if self._eng_b1 is None:
                self._eng_b1 = FastQwen4DecodeEngineV80(
                    self.student, batch_size=1, max_ctx=self.max_ctx, enable_cuda_graph=self.enable_cuda_graph
                )
            return self._eng_b1
        if self._eng_bn is None:
            self._eng_bn = FastQwen4DecodeEngineV80(
                self.student, batch_size=self.batch_size, max_ctx=self.max_ctx, enable_cuda_graph=self.enable_cuda_graph
            )
        return self._eng_bn

    def stats_summary(self) -> dict[str, Any]:
        dec_s = max(self.decode_ms_total / 1000.0, 1.0e-6)
        tok_s = round(float(self.generated_tokens_total) / dec_s, 2) if self.generated_tokens_total > 0 else 0.0
        return {
            "batch_size": self.batch_size, "max_ctx": self.max_ctx, "cuda_graph_enabled": self.enable_cuda_graph,
            "fast_b1_calls": self.fast_b1_calls, "fast_bn_calls": self.fast_bn_calls,
            "generated_tokens_total": self.generated_tokens_total,
            "prefill_ms_total": round(self.prefill_ms_total, 2), "decode_ms_total": round(self.decode_ms_total, 2),
            "effective_decode_tok_s": tok_s,
            "termination_metrics": detect_periodic_loop_and_eos_metrics_v80(
                self._gen_records, eos_token_ids=self._gen_eos_ids, max_new_tokens=self._gen_max_new
            ),
        }

    @torch.no_grad()
    def score_choices(
        self,
        model: Any,
        prompt_ids: Tensor,
        choices: Sequence[Sequence[Sequence[int]]],
        *,
        attention_mask: Tensor | None = None,
        pad_token_id: int = 0,
        vocab_chunk_size: int = 4096,
        length_normalize: bool = False,
    ) -> Tensor:
        """Exact pad-free log-probability scoring for MMLU (single-token) and ARC (multi-token) choices."""
        _ = (model, pad_token_id, vocab_chunk_size)
        seqs = _strip_left_pad_sequences_v80(prompt_ids, attention_mask)
        bsz, n_choices = len(seqs), len(choices[0]) if seqs else 0
        scores = torch.empty((bsz, n_choices), device=self.dev, dtype=torch.float32)
        if all(len(c) == 1 for row in choices for c in row):
            by_len: dict[int, list[int]] = defaultdict(list)
            for idx, s in enumerate(seqs):
                by_len[len(s)].append(idx)
            for grp in by_len.values():
                p_sub = torch.tensor([seqs[i] for i in grp], device=self.dev, dtype=torch.int64)
                logp = F.log_softmax(
                    self.student(p_sub, use_dyadic_box=True, logits_to_keep=1)["logits"][:, -1].float(), -1
                )
                c_idx = torch.tensor(
                    [[int(choices[i][k][0]) for k in range(n_choices)] for i in grp], device=self.dev, dtype=torch.int64
                )
                picked = logp.gather(1, c_idx)
                for row_j, orig_i in enumerate(grp):
                    scores[orig_i] = picked[row_j]
            return scores
        for orig_i, (p_seq, row_choices) in enumerate(zip(seqs, choices, strict=True)):
            for k_idx, c_ids in enumerate(row_choices):
                c_list = [int(t) for t in c_ids]
                full = torch.tensor([p_seq + c_list], device=self.dev, dtype=torch.int64)
                out = self.student(full, use_dyadic_box=True, logits_to_keep=len(c_list) + 1)
                logp = F.log_softmax(out["logits"][0, :-1].float(), dim=-1)
                tot = logp.gather(1, torch.tensor(c_list, device=self.dev, dtype=torch.int64).unsqueeze(-1)).sum()
                scores[orig_i, k_idx] = tot / float(len(c_list)) if length_normalize else tot
        return scores

    @torch.no_grad()
    def _decode_uniform_group(
        self, grp_seqs: list[list[int]], *, eos_set: set[int], max_new_tokens: int
    ) -> tuple[list[list[int]], float, float]:
        """Run exact-length group on ``FastQwen4DecodeEngineV80`` (``B=1`` for singletons, ``B=batch_size`` for >=2)."""
        k_real, p_len = len(grp_seqs), len(grp_seqs[0])
        use_bn = k_real >= 2 and self.batch_size > 1
        eng = self._get_engine(self.batch_size if use_bn else 1)
        if use_bn:
            self.fast_bn_calls += 1
            padded_seqs = grp_seqs + [grp_seqs[0]] * (self.batch_size - k_real)
        else:
            self.fast_b1_calls += 1
            padded_seqs = grp_seqs
        if p_len > eng.max_ctx:
            padded_seqs = [s[-eng.max_ctx :] for s in padded_seqs]
            p_len = eng.max_ctx
        eff_max_new = max(0, min(int(max_new_tokens), eng.max_ctx - p_len))
        p_dev = torch.tensor(padded_seqs, device=self.dev, dtype=torch.int64)
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        out = self.student(p_dev, use_dyadic_box=True, logits_to_keep=1)
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        eng.load_from_eager_cache(out["cache"])
        if eff_max_new > 0 and eng.enable_cuda_graph and eng._graph is None:
            eng.capture_cuda_graph(warmup_steps=2)

        gens: list[list[int]] = [[] for _ in range(k_real)]
        finished = [False] * k_real
        t1 = time.perf_counter()
        if eff_max_new > 0:
            nxt_vec = out["logits"][:, -1, :].argmax(dim=-1).detach().to("cpu").tolist()
            for step_i in range(eff_max_new):
                for j in range(k_real):
                    if not finished[j]:
                        tid = int(nxt_vec[j])
                        gens[j].append(tid)
                        if tid in eos_set:
                            finished[j] = True
                if all(finished) or step_i + 1 >= eff_max_new:
                    break
                step_in = torch.tensor([[int(t)] for t in nxt_vec], device="cpu", dtype=torch.int64)
                _, nxt_gpu = eng.decode_step(step_in, use_graph=True)
                nxt_vec = nxt_gpu.detach().to("cpu").tolist()
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        decode_ms = (time.perf_counter() - t1) * 1000.0
        self.prefill_ms_total += prefill_ms
        self.decode_ms_total += decode_ms
        self.generated_tokens_total += sum(len(g) for g in gens)
        self._gen_records.extend(gens)
        self._gen_eos_ids.update(eos_set)
        self._gen_max_new = max(self._gen_max_new, int(max_new_tokens))
        return gens, prefill_ms, decode_ms

    @torch.no_grad()
    def generate(
        self,
        model: Any,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        max_new_tokens: int = 512,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int = 0,
        vocab_chunk_size: int = 4096,
    ) -> dict[str, Any]:
        """Pad-free exact-length-grouped batched greedy generation for ``evaluate_gsm8k_v80`` / ``humaneval``."""
        _ = (model, vocab_chunk_size)
        seqs = _strip_left_pad_sequences_v80(input_ids, attention_mask)
        bsz = len(seqs)
        eos_set: set[int] = set()
        if isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool):
            eos_set.add(int(eos_token_id))
        elif eos_token_id is not None:
            eos_set.update(int(x) for x in eos_token_id)
        by_len: dict[int, list[int]] = defaultdict(list)
        for idx, s in enumerate(seqs):
            by_len[len(s)].append(idx)

        all_gens: list[list[int]] = [[] for _ in range(bsz)]
        tot_prefill_ms, tot_decode_ms = 0.0, 0.0
        for idxs in by_len.values():
            for off in range(0, len(idxs), self.batch_size):
                sub_idxs = idxs[off : off + self.batch_size]
                gens, p_ms, d_ms = self._decode_uniform_group(
                    [seqs[i] for i in sub_idxs], eos_set=eos_set, max_new_tokens=int(max_new_tokens)
                )
                tot_prefill_ms += p_ms
                tot_decode_ms += d_ms
                for orig_i, g in zip(sub_idxs, gens, strict=True):
                    all_gens[orig_i] = g

        max_g = max(1, max((len(g) for g in all_gens), default=1))
        gen_tensor = torch.full((bsz, max_g), int(pad_token_id), dtype=torch.int64)
        len_tensor = torch.zeros((bsz,), dtype=torch.int64)
        for i, g in enumerate(all_gens):
            len_tensor[i] = len(g)
            if g:
                gen_tensor[i, : len(g)] = torch.tensor(g, dtype=torch.int64)
        return {
            "generated_ids": gen_tensor,
            "gen_lengths": len_tensor,
            "prefill_ms": float(tot_prefill_ms),
            "decode_ms": float(tot_decode_ms),
            "is_transpiled_chord": True,
        }


def _parse_pillars_v80(pillars: Sequence[str] | str) -> list[str]:
    raw = [p.strip().lower() for p in (pillars.split(",") if isinstance(pillars, str) else pillars) if p.strip()]
    if not raw:
        raise ValueError("At least one pillar must be specified")
    out: list[str] = []
    for p in raw:
        if p not in SUPPORTED_QWEN4_COMPETENCY_PILLARS_V80:
            raise ValueError(f"Unsupported pillar {p!r}; expected subset of {SUPPORTED_QWEN4_COMPETENCY_PILLARS_V80}")
        if p not in out:
            out.append(p)
    return out


def run_qwen4_competency_eval_v80(
    student_pt_path: str | Path,
    *,
    checkpoint_dir: str | Path | None = None,
    model_id: str = DEFAULT_QWEN4_MODEL_ID_V80,
    device: str = "cuda",
    pillars: Sequence[str] | str = SUPPORTED_QWEN4_COMPETENCY_PILLARS_V80,
    batch_size: int = 4,
    mmlu_items: int = 400,
    gsm8k_items: int = 200,
    humaneval_items: int = 164,
    max_new_tokens: int = 512,
    max_ctx: int = 1536,
    enable_cuda_graph: bool = True,
    humaneval_timeout_sec: float = 3.0,
    output_json: str | Path | None = None,
    argv: Sequence[str] | None = None,
    tokenizer: Any | None = None,
    datasets_override: dict[str, Any] | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    dataset_revisions: dict[str, str] | None = None,
    synthetic_verification_only: bool | None = None,
) -> dict[str, Any]:
    """Load saved Step 2 student .pt via RAM-safe loader and run canonical MMLU / GSM8K / HumanEval pillars."""
    pillar_list, dev = _parse_pillars_v80(pillars), torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_load0 = time.perf_counter()
    student, load_info = load_qwen4_student_checkpoint_v80(
        student_pt_path, device=device, checkpoint_dir=checkpoint_dir
    )
    load_sec = float(time.perf_counter() - t_load0)
    tok_obj = tokenizer
    if tok_obj is None:
        tok_obj = _load_real_tokenizer_v80(Path(checkpoint_dir) if checkpoint_dir is not None else Path("."), model_id)
    eos_ids = _resolve_dynamic_eos_ids_v80(tok_obj, student.cfg)
    pad_id, eos_tuple = _resolve_pad_id_v80(tok_obj, eos_ids), tuple(sorted(eos_ids))
    adapter = Qwen4FastCompetencyAdapterV80(
        student, batch_size=int(batch_size), max_ctx=int(max_ctx), enable_cuda_graph=bool(enable_cuda_graph)
    )
    saved_meta = load_info.get("metadata", {})
    synth_flag = (
        bool(synthetic_verification_only)
        if synthetic_verification_only is not None
        else bool(saved_meta.get("synthetic_verification_only", dev.type != "cuda"))
    )
    rev_map: dict[str, str] = {}
    req_revs, ds_ov, pillar_results = dataset_revisions or {}, datasets_override or {}, {}

    def _build_report(status: str) -> dict[str, Any]:
        peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        prov = build_run_provenance_v80(
            source_paths=["src/chord_v80/qwen4_moe_transpile", "src/chord_v80/competency_eval"],
            model_id=model_id,
            argv=list(argv) if argv is not None else None,
            entrypoint="chord_v80.qwen4_moe_transpile.competency_runner",
            extra={
                "device": device,
                "pillars": pillar_list,
                "batch_size": int(batch_size),
                "max_new_tokens": int(max_new_tokens),
                "max_ctx": int(max_ctx),
                "loaded_student_pt": str(student_pt_path),
                "dataset_revisions": dict(rev_map),
                "synthetic_verification_only": synth_flag,
            },
            probe_packages=(dev.type == "cuda" and not synth_flag),
        )
        return {
            "ok": status == "completed", "status": status, "synthetic_verification_only": synth_flag,
            "model_id": model_id, "device": device, "ozaki_env": check_ozaki_fp64_env_v80(),
            "loaded_student_pt": load_info, "load_elapsed_sec": round(load_sec, 3), "peak_vram_bytes": peak_vram,
            "decode_roofline": analyze_qwen4_decode_roofline_v80(student.cfg),
            "engine_stats": adapter.stats_summary(), "dataset_revisions": dict(rev_map),
            "pillars": pillar_results, "run_provenance": prov,
        }

    for pillar in pillar_list:
        if pillar == "mmlu":
            items = (
                list(ds_ov["mmlu"])
                if "mmlu" in ds_ov
                else load_mmlu_dataset_v80(
                    max_items=int(mmlu_items),
                    revision=req_revs.get("cais/mmlu"),
                    load_dataset_fn=load_dataset_fn,
                    revisions_out=rev_map,
                )
            )
            res = evaluate_multiple_choice_v80(
                student,
                tok_obj,
                items,
                benchmark_name="mmlu",
                score_choices_fn=adapter.score_choices,
                batch_size=int(batch_size),
                length_normalize=False,
                device=dev,
                pad_token_id=pad_id,
            )
            pillar_results["mmlu"] = res
            print(
                f"[Q4_COMP_STEP] mmlu | {res['num_correct']}/{res['num_items']} ({100.0 * res['accuracy']:.2f}%) "
                f"in {res['elapsed_sec']:.1f}s",
                flush=True,
            )
        elif pillar == "gsm8k":
            probs = (
                list(ds_ov["gsm8k"])
                if "gsm8k" in ds_ov
                else load_gsm8k_dataset_v80(
                    max_problems=int(gsm8k_items),
                    revision=req_revs.get("openai/gsm8k"),
                    load_dataset_fn=load_dataset_fn,
                    revisions_out=rev_map,
                )
            )
            res = evaluate_gsm8k_v80(
                student,
                tok_obj,
                probs,
                generate_fn=adapter.generate,
                batch_size=int(batch_size),
                max_new_tokens=int(max_new_tokens),
                device=dev,
                pad_token_id=pad_id,
                eos_token_id=eos_tuple or None,
                expect_transpiled=True,
            )
            pillar_results["gsm8k"] = res
            tok_s = adapter.stats_summary()["effective_decode_tok_s"]
            print(
                f"[Q4_COMP_STEP] gsm8k | {res['num_correct']}/{res['num_problems']} ({100.0 * res['accuracy']:.2f}%) "
                f"ext={100.0 * res['extraction_rate']:.1f}% in {res['elapsed_sec']:.1f}s decode={tok_s:.2f} tok/s",
                flush=True,
            )
        else:
            he_probs = (
                list(ds_ov["humaneval"])
                if "humaneval" in ds_ov
                else load_humaneval_dataset_v80(
                    max_problems=int(humaneval_items),
                    revision=req_revs.get("openai/openai_humaneval"),
                    load_dataset_fn=load_dataset_fn,
                    revisions_out=rev_map,
                )
            )
            he_sorted = sorted(he_probs, key=lambda p: (len(tok_obj.encode(p.prompt)), p.task_id))
            res = evaluate_humaneval_v80(
                student,
                tok_obj,
                he_sorted,
                generate_fn=adapter.generate,
                batch_size=int(batch_size),
                max_new_tokens=int(max_new_tokens),
                timeout_sec=float(humaneval_timeout_sec),
                device=dev,
                pad_token_id=pad_id,
                eos_token_id=eos_tuple or None,
                expect_transpiled=True,
            )
            pillar_results["humaneval"] = res
            tok_s = adapter.stats_summary()["effective_decode_tok_s"]
            print(
                f"[Q4_COMP_STEP] humaneval | {res['num_passed']}/{res['num_problems']} "
                f"({100.0 * res['pass_at_1']:.2f}%) in {res['elapsed_sec']:.1f}s decode={tok_s:.2f} tok/s",
                flush=True,
            )
        if output_json is not None:
            atomic_write_text(Path(output_json), dumps_strict_rfc8259(_build_report("in_progress"), indent=2) + "\n")
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    final_report = _build_report("completed")
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(final_report, indent=2) + "\n")
    return final_report


def run_qwen4_competency_smoke_v80(
    tmp_dir: str | Path, *, output_json: str | Path | None = None, argv: Sequence[str] | None = None
) -> dict[str, Any]:
    """Deterministic synthetic end-to-end smoke test of save -> RAM-safe load -> MMLU/GSM8K/HumanEval."""
    tok = SyntheticByteTokenizerV80()
    cfg = replace(build_mini_qwen4_config_v80(), vocab_size=tok.vocab_size, eos_token_id=tok.eos_token_id)
    teacher = build_mini_qwen4_teacher_v80(cfg, seed=202698, device="cpu", dtype=torch.bfloat16)
    cal_ids = torch.randint(
        0, cfg.vocab_size, (2, 12), generator=torch.Generator(device="cpu").manual_seed(202699), dtype=torch.int64
    )
    built = build_option_c_student_streaming_v80(teacher, cal_ids, quantize_w8=True, enforce_admission=True)
    pt_path = Path(tmp_dir) / "mini_qwen4_comp_smoke.pt"
    save_qwen4_student_checkpoint_v80(built["student"], pt_path, metadata={"synthetic_verification_only": True})
    ds_override: dict[str, Any] = {
        "mmlu": [
            MultipleChoiceItemV80("m0", "mmlu", "Q: 1+1?\nA. 1\nB. 2\nAnswer:", (" A", " B"), 1, "math", "STEM"),
            MultipleChoiceItemV80("m1", "mmlu", "Q: 2+2?\nA. 3\nB. 4\nAnswer:", (" A", " B"), 1, "math", "STEM"),
        ],
        "gsm8k": [MathProblemV80("g0", "gsm8k", "1+1?", "2"), MathProblemV80("g1", "gsm8k", "2+2?", "4")],
        "humaneval": [
            HumanEvalProblemV80("he/0", "def add(a, b):\n", "def check(fn):\n    assert fn(1, 2) == 3\n", "add")
        ],
    }
    return run_qwen4_competency_eval_v80(
        pt_path,
        model_id="synthetic://mini-qwen4-option-c",
        device="cpu",
        pillars=("mmlu", "gsm8k", "humaneval"),
        batch_size=2,
        max_new_tokens=4,
        max_ctx=64,
        enable_cuda_graph=False,
        output_json=output_json,
        argv=argv,
        tokenizer=tok,
        datasets_override=ds_override,
        synthetic_verification_only=True,
    )


def build_qwen4_competency_parser_v80() -> argparse.ArgumentParser:
    """Build strict CLI parser (``allow_abbrev=False``) for Step 2 Qwen4 Option C competency evaluation."""
    p = argparse.ArgumentParser(
        prog="qwen4_competency_runner_v80",
        description="Step 2 Qwen4-35B -> 11.99B Option C Competency Eval (MMLU / GSM8K / HumanEval)",
        allow_abbrev=False,
    )
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--smoke", action="store_true", help="Run deterministic synthetic competency smoke")
    grp.add_argument("--student-pt", type=str, default=None, help="Path to saved Qwen4 Option C student .pt")
    for fl, df in (
        ("--checkpoint-dir", None),
        ("--model-id", DEFAULT_QWEN4_MODEL_ID_V80),
        ("--device", "cuda"),
        ("--pillars", "mmlu,gsm8k,humaneval"),
        ("--output-json", None),
    ):
        p.add_argument(fl, type=str, default=df)
    for fl, df in (
        ("--batch-size", 4),
        ("--mmlu-items", 400),
        ("--gsm8k-items", 200),
        ("--humaneval-items", 164),
        ("--max-new-tokens", 512),
        ("--max-ctx", 1536),
    ):
        p.add_argument(fl, type=int, default=df)
    p.add_argument("--humaneval-timeout-sec", type=float, default=3.0)
    p.add_argument("--no-cuda-graph", action="store_true")
    return p


def main_qwen4_competency_v80(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on pass and 1 on fail-closed error."""
    args = build_qwen4_competency_parser_v80().parse_args(list(argv) if argv is not None else None)
    try:
        if args.smoke:
            with tempfile.TemporaryDirectory(prefix="qwen4_comp_smoke_") as td:
                rep = run_qwen4_competency_smoke_v80(td, output_json=args.output_json, argv=argv)
        else:
            rep = run_qwen4_competency_eval_v80(
                args.student_pt,
                checkpoint_dir=args.checkpoint_dir,
                model_id=args.model_id,
                device=args.device,
                pillars=args.pillars,
                batch_size=int(args.batch_size),
                mmlu_items=int(args.mmlu_items),
                gsm8k_items=int(args.gsm8k_items),
                humaneval_items=int(args.humaneval_items),
                max_new_tokens=int(args.max_new_tokens),
                max_ctx=int(args.max_ctx),
                enable_cuda_graph=not bool(args.no_cuda_graph),
                humaneval_timeout_sec=float(args.humaneval_timeout_sec),
                output_json=args.output_json,
                argv=argv,
            )
        print(dumps_strict_rfc8259(rep))
        return 0 if rep["ok"] else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main_qwen4_competency_v80())
