#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""One-command reproducible runner for the Chord v7.3 Evaluation & Provenance Suite.

Invokes cleared ``eval_suite_v73.run_full_eval_suite_v73`` across all 3 evaluation pillars with
strict RFC-8259 JSON and full provenance stamping (zero duplicated scoring math):
  1. Bounded-memory streaming multi-domain Teacher-KL, NLL, PPL & ``< 5%`` relative PPL gate
     across all 5 canonical domains (``prose``, ``code``, ``math``, ``structured_json``,
     ``multilingual``; enforces exact shifted-transition budget ``>= target_total_tokens`` so
     ``--target-total-tokens 1000000`` genuinely scores ``>= 1,000,000`` transitions with zero
     ``[M, V]`` logit allocation and zero materialized batch lists).
  2. Deterministic long-context NIAH / multi-needle retrieval (teacher-forced or AR greedy) using
     memory-bounded SDPA in ``fast`` mode (zero 32 GiB ``[B, H, T, T]`` FP64 allocation at 8K on
     24 GB L4) or exact FP64-checked attention in ``certified`` mode.
  3. Downstream multiple-choice scoring (optional ``--mc-jsonl`` benchmark file or explicitly
     labeled illustrative smoke check) + validated ``lm-eval`` CLI adapter with explicit target
     provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common as common  # noqa: E402
import eval_suite_v73 as es73  # noqa: E402
import pilot_qwen35_0p8b_v70 as pilot  # noqa: E402
import vocab_compression_v73 as vc73  # noqa: E402

# Default 5-domain HuggingFace streaming catalog for >= 1M-token full GPU evaluation
DEFAULT_5DOMAIN_HF_SOURCES: dict[str, dict[str, Any]] = {
    "prose": {
        "type": "hf",
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "splits": ["validation", "test"],
        "text_field": "text",
        "streaming": True,
    },
    "code": {
        "type": "hf",
        "dataset": "bigcode/the-stack-smol",
        "config": "data/python",
        "splits": ["train"],
        "text_field": "content",
        "streaming": True,
    },
    "math": {
        "type": "hf",
        "dataset": "openai/gsm8k",
        "config": "main",
        "splits": ["test", "train"],
        "text_fields": ["question", "answer"],
        "streaming": True,
    },
    "structured_json": {
        "type": "hf",
        "dataset": "Salesforce/xlam-function-calling-60k",
        "config": None,
        "splits": ["train"],
        "text_fields": ["query", "tools", "answers"],
        "streaming": True,
    },
    "multilingual": {
        "type": "hf",
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.de",
        "splits": ["train"],
        "text_field": "text",
        "streaming": True,
    },
}


def _stream_smoke_domain(
    *,
    domain_idx: int,
    tokens_per_domain: int,
    seq_len: int,
    d_model: int,
    vocab_size: int,
    seed: int,
    device: torch.device,
) -> Iterator[es73.EvalBatchV73]:
    """Bounded-memory generator yielding EXACTLY ``tokens_per_domain`` shifted transitions."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 1009 * domain_idx)
    rem = int(tokens_per_domain)
    while rem > 0:
        cur = min(int(seq_len), rem)
        ht = torch.randn((1, cur + 1, d_model), generator=gen, dtype=torch.float32).to(device=device)
        hs = ht + torch.randn((1, cur + 1, d_model), generator=gen, dtype=torch.float32).to(device=device) * 0.03
        tgt = torch.randint(0, vocab_size, (1, cur + 1), generator=gen, dtype=torch.int64).to(device=device)
        doc = torch.zeros((1, cur + 1), device=device, dtype=torch.int64)
        yield es73.EvalBatchV73(h_teacher=ht, h_student=hs, target_ids=tgt, doc_ids=doc)
        rem -= cur


class _SmokeHiddenModule(nn.Module):
    """Lightweight deterministic ``nn.Module`` hidden callback honoring ``attention_mask``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        ar = torch.arange(1, self.d_model + 1, device=input_ids.device, dtype=torch.float32)
        h = torch.sin(input_ids.to(dtype=torch.float32).unsqueeze(-1) * ar * 0.17)
        if attention_mask is not None:
            h = torch.where(attention_mask.unsqueeze(-1), h, torch.zeros_like(h))
        return h


def _extract_record_text(rec: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    if "text_fields" in spec and spec["text_fields"]:
        parts: list[str] = []
        for fld in spec["text_fields"]:
            val = rec.get(fld)
            if val is not None:
                parts.append(val if isinstance(val, str) else json.dumps(val, ensure_ascii=False))
        return "\n".join(p for p in parts if p.strip())
    fld = str(spec.get("text_field", "text"))
    val = rec.get(fld, "")
    return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)


def _iter_source_documents(
    domain: str,
    spec: Mapping[str, Any],
    *,
    cache_dir: str | None = None,
) -> Iterator[str]:
    """Bounded-memory document iterator supporting HF streaming, local JSONL, and local text."""
    src_type = str(spec.get("type", "hf")).lower()
    if src_type == "local_jsonl":
        fp = Path(str(spec["path"]))
        if not fp.is_file():
            raise FileNotFoundError(f"Domain {domain!r} local_jsonl file not found: {fp}")
        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                txt = _extract_record_text(json.loads(s), spec)
                if txt.strip():
                    yield txt
        return

    if src_type == "local_text":
        fp = Path(str(spec["path"]))
        if not fp.is_file():
            raise FileNotFoundError(f"Domain {domain!r} local_text file not found: {fp}")
        buf: list[str] = []
        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    buf.append(line.rstrip("\n"))
                elif buf:
                    yield "\n".join(buf)
                    buf = []
        if buf:
            yield "\n".join(buf)
        return

    if src_type == "hf":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                f"Domain {domain!r} uses HF dataset {spec.get('dataset')!r} which requires `datasets` installed"
            ) from exc
        ds_name = str(spec["dataset"])
        ds_cfg = spec.get("config")
        splits = spec.get("splits")
        if splits is None:
            splits = [str(spec.get("split", "validation"))]
        streaming = bool(spec.get("streaming", True))
        ds_kwargs: dict[str, Any] = {"streaming": streaming}
        if cache_dir is not None:
            ds_kwargs["cache_dir"] = cache_dir
        for sp in splits:
            ds = (
                load_dataset(ds_name, ds_cfg, split=str(sp), **ds_kwargs)
                if ds_cfg is not None
                else load_dataset(ds_name, split=str(sp), **ds_kwargs)
            )
            for rec in ds:
                txt = _extract_record_text(rec, spec)
                if txt.strip():
                    yield txt
        return

    raise ValueError(f"Unsupported source type {src_type!r} for domain {domain!r}")


def _stream_tokenized_domain_batches(
    domain: str,
    doc_iter: Iterable[str],
    tokenizer: Any,
    *,
    target_transitions: int,
    seq_len: int,
    batch_size: int,
    stats_out: dict[str, int],
) -> Iterator[es73.EvalBatchV73]:
    """Bounded-memory generator yielding ``EvalBatchV73`` chunks until ``>= target_transitions`` scored.

    Tracks exact shifted same-doc transitions ``(doc[:, 1:] == doc[:, :-1]).sum()`` rather than
    raw token counts, guaranteeing the ``>= 1,000,000`` token milestone never silently undershoots
    due to sequence-end or document-boundary masking.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    stride = int(batch_size) * int(seq_len)
    tok_buf: list[int] = []
    doc_buf: list[int] = []
    doc_idx = 0
    scored = 0
    raw_tokens = 0
    n_batches = 0

    def _encode_doc(text: str) -> list[int]:
        if hasattr(tokenizer, "encode"):
            try:
                ids = list(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                ids = list(tokenizer.encode(text))
        else:
            ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        if eos_id is not None and (not ids or ids[-1] != int(eos_id)):
            ids.append(int(eos_id))
        return [int(i) for i in ids]

    def _emit_full_batches() -> Iterator[es73.EvalBatchV73]:
        nonlocal tok_buf, doc_buf, scored, raw_tokens, n_batches
        while len(tok_buf) >= stride and scored < target_transitions:
            rem_need = target_transitions - scored
            # Trim final single-batch chunk cleanly if a smaller prefix suffices
            if batch_size == 1 and rem_need < (seq_len - 1):
                need_len = rem_need + 1
                # Walk forward if document boundaries exist inside the prefix so we still hit >= rem_need
                while need_len < seq_len:
                    d_pref = doc_buf[:need_len]
                    same_cnt = sum(1 for k in range(1, need_len) if d_pref[k] == d_pref[k - 1])
                    if same_cnt >= rem_need:
                        break
                    need_len += 1
                t_ten = torch.tensor(tok_buf[:need_len], dtype=torch.long).view(1, need_len)
                d_ten = torch.tensor(doc_buf[:need_len], dtype=torch.long).view(1, need_len)
                tok_buf = tok_buf[need_len:]
                doc_buf = doc_buf[need_len:]
            else:
                t_ten = torch.tensor(tok_buf[:stride], dtype=torch.long).view(batch_size, seq_len)
                d_ten = torch.tensor(doc_buf[:stride], dtype=torch.long).view(batch_size, seq_len)
                tok_buf = tok_buf[stride:]
                doc_buf = doc_buf[stride:]
            step_scored = int(d_ten[:, 1:].eq(d_ten[:, :-1]).sum().item()) if int(d_ten.shape[1]) > 1 else 0
            scored += step_scored
            raw_tokens += int(t_ten.numel())
            n_batches += 1
            yield es73.EvalBatchV73(input_ids=t_ten, doc_ids=d_ten)

    for text in doc_iter:
        if scored >= target_transitions:
            break
        ids = _encode_doc(text)
        if len(ids) < 2:
            continue
        tok_buf.extend(ids)
        doc_buf.extend([doc_idx] * len(ids))
        doc_idx += 1
        if len(tok_buf) >= stride:
            yield from _emit_full_batches()

    # Drain trailing tail buffer in chunks capped strictly to <= seq_len (safe for multi-batch inputs!)
    while scored < target_transitions and len(tok_buf) >= 2:
        rem_need = target_transitions - scored
        n_take = min(len(tok_buf), seq_len)
        if rem_need < (n_take - 1):
            need_len = rem_need + 1
            while need_len < n_take:
                d_pref = doc_buf[:need_len]
                same_cnt = sum(1 for k in range(1, need_len) if d_pref[k] == d_pref[k - 1])
                if same_cnt >= rem_need:
                    break
                need_len += 1
            n_take = need_len
        t_ten = torch.tensor(tok_buf[:n_take], dtype=torch.long).view(1, n_take)
        d_ten = torch.tensor(doc_buf[:n_take], dtype=torch.long).view(1, n_take)
        tok_buf = tok_buf[n_take:]
        doc_buf = doc_buf[n_take:]
        step_scored = int(d_ten[:, 1:].eq(d_ten[:, :-1]).sum().item())
        if step_scored > 0:
            scored += step_scored
            raw_tokens += int(t_ten.numel())
            n_batches += 1
            yield es73.EvalBatchV73(input_ids=t_ten, doc_ids=d_ten)

    stats_out["scored_transitions"] = int(scored)
    stats_out["raw_tokens"] = int(raw_tokens)
    stats_out["n_docs"] = int(doc_idx)
    stats_out["n_batches"] = int(n_batches)
    if scored < target_transitions:
        raise RuntimeError(
            f"Domain {domain!r} corpus exhausted at {scored} scored same-doc transitions "
            f"(< required {target_transitions}); supply a larger corpus via --domain-sources"
        )


def _load_domain_sources_spec(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    if args.domain_sources is not None:
        raw = json.loads(Path(args.domain_sources).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            raise ValueError("--domain-sources must be a non-empty JSON object mapping domain -> source spec")
        specs = {str(k): dict(v) for k, v in raw.items()}
    elif args.allow_single_domain:
        specs = {"prose": dict(DEFAULT_5DOMAIN_HF_SOURCES["prose"])}
    else:
        specs = {k: dict(v) for k, v in DEFAULT_5DOMAIN_HF_SOURCES.items()}

    if not args.allow_single_domain:
        missing = [d for d in es73.CANONICAL_EVAL_DOMAINS_V73 if d not in specs]
        if missing:
            raise ValueError(
                f"Missing required canonical domains {missing} in domain sources "
                "(supply all 5 canonical domains via --domain-sources or pass --allow-single-domain explicitly)"
            )
    return specs


def _load_mc_examples_full(
    args: argparse.Namespace,
    tokenizer: Any,
    vocab_size: int,
) -> tuple[list[es73.MultipleChoiceExampleV73], str]:
    if args.mc_jsonl is not None:
        fp = Path(args.mc_jsonl)
        if not fp.is_file():
            raise FileNotFoundError(f"--mc-jsonl file not found: {fp}")
        raw_items = [json.loads(line) for line in fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not raw_items:
            raise ValueError(f"--mc-jsonl file is empty: {fp}")
        return es73.tokenize_mc_examples_v73(raw_items, tokenizer, vocab_size=vocab_size), f"external_jsonl:{fp.name}"

    mc_raw = [
        {
            "task": "piqa",
            "id": "piqa_0",
            "prompt": "To boil water faster you should",
            "choices": [" put a lid on the pot.", " place the pot in snow."],
            "gold": 0,
        },
        {
            "task": "arc_easy",
            "id": "arc_0",
            "prompt": "Which planet is closest to the Sun?",
            "choices": [" Mercury", " Neptune"],
            "gold": 0,
        },
    ]
    return es73.tokenize_mc_examples_v73(mc_raw, tokenizer, vocab_size=vocab_size), "illustrative_smoke_mc_check"


def _distribute_domain_targets(total_tokens: int, domains: Sequence[str]) -> dict[str, int]:
    """Distribute ``total_tokens`` across ``domains`` so ``sum == total_tokens`` exactly."""
    n_dom = len(domains)
    if n_dom <= 0:
        raise ValueError("At least one domain is required")
    base, rem = divmod(int(total_tokens), n_dom)
    return {dom: int(base + (1 if i < rem else 0)) for i, dom in enumerate(domains)}


def run_reproduction(args: argparse.Namespace) -> dict[str, Any]:
    common.validate_nonneg_seed(args.seed, "--seed")
    if args.smoke and args.student_ckpt is not None:
        raise ValueError("--student-ckpt cannot be combined with --smoke (omit --smoke to evaluate a checkpoint)")
    if args.smoke and args.domain_sources is not None:
        raise ValueError("--domain-sources cannot be combined with --smoke")
    if (
        args.target_total_tokens < 50
        or args.vocab_chunk_size < 1
        or args.tok_chunk_size < 1
        or args.seq_len < 16
        or args.batch_size < 1
        or args.niah_needles < 1
        or args.niah_batch_size < 1
    ):
        raise ValueError("Token, batch, needle, and chunk hyperparameters must be strictly positive")
    if args.lmeval_limit is not None and args.lmeval_limit < 1:
        raise ValueError(f"--lmeval-limit must be >= 1, got {args.lmeval_limit}")
    if args.path_label not in common.PATH_LABEL_CHOICES:
        raise ValueError(f"--path-label must be one of {common.PATH_LABEL_CHOICES}, got {args.path_label!r}")

    niah_lens = common.parse_csv_ints(args.niah_lengths, "--niah-lengths", min_val=32)
    niah_depths = common.parse_csv_floats(args.niah_depths, "--niah-depths", low=0.0, high=1.0)
    lmeval_tasks = common.parse_csv_strings(args.lmeval_tasks, "--lmeval-tasks", unique=True)
    dev = common.resolve_device(args.device)
    t_start = time.perf_counter()

    # Resolve lm-eval target cleanly with zero silent teacher-vs-student ambiguity (N5)
    if args.lmeval_model_args is not None:
        lmeval_model_args = str(args.lmeval_model_args)
        lmeval_target_scope = "explicit_cli_model_args"
    elif args.student_ckpt is not None:
        if args.run_lmeval_live:
            raise ValueError(
                "Refusing live --run-lmeval-live against teacher pretrained weights while --student-ckpt is set; "
                "export the student to HuggingFace format and pass --lmeval-model-args pretrained=<dir>"
            )
        lmeval_model_args = f"pretrained={args.model_id}"
        lmeval_target_scope = "dry_run_teacher_placeholder_student_requires_hf_export"
    else:
        lmeval_model_args = f"pretrained={args.model_id}"
        lmeval_target_scope = "teacher_pretrained_baseline"

    lmeval_cfg: dict[str, Any] = {
        "model": "hf",
        "model_args": lmeval_model_args,
        "tasks": lmeval_tasks,
        "seed": int(args.seed),
        "dry_run": not bool(args.run_lmeval_live),
    }
    if args.lmeval_limit is not None:
        lmeval_cfg["limit"] = int(args.lmeval_limit)

    ckpt_meta: dict[str, Any] | None = None
    stream_stats: dict[str, dict[str, int]] = {}
    mc_scope = "illustrative_smoke_mc_check"

    if args.smoke:
        v_sz, d_m = 128, 32
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        t_head = nn.Linear(d_m, v_sz, bias=False, device=dev, dtype=torch.float32)
        with torch.no_grad():
            t_head.weight.copy_(torch.randn((v_sz, d_m), generator=gen, dtype=torch.float32).to(device=dev) * 0.25)
        h_cal = torch.randn((64, d_m), generator=gen, dtype=torch.float32).to(device=dev)
        m_v = vc73.collect_vocab_metrics_streamed_v73(
            t_head.weight.detach(), [h_cal], vocab_chunk_size=min(32, v_sz), device=dev
        )
        s_head = vc73.compile_tied_head_tail_vocab_v73(
            t_head.weight.detach(), m_v, v_head=32, r_mid=16, lambda_in=0.0, target_dtype=torch.float32
        ).module

        dom_targets = _distribute_domain_targets(args.target_total_tokens, es73.CANONICAL_EVAL_DOMAINS_V73)
        dom_batches: Mapping[str, Any] = {
            dom: _stream_smoke_domain(
                domain_idx=i,
                tokens_per_domain=dom_targets[dom],
                seq_len=64,
                d_model=d_m,
                vocab_size=v_sz,
                seed=args.seed,
                device=dev,
            )
            for i, dom in enumerate(es73.CANONICAL_EVAL_DOMAINS_V73)
        }
        niah_probes = es73.generate_niah_probes_v73(
            context_lengths=niah_lens,
            depths=niah_depths,
            n_trials_per_cell=1,
            n_needles=args.niah_needles,
            seed=args.seed,
            vocab_size=v_sz,
        )
        mc_examples = [
            es73.MultipleChoiceExampleV73("piqa", "p0", (10, 11, 12), ((13, 14), (15, 16, 17)), gold_choice=0),
            es73.MultipleChoiceExampleV73("arc_easy", "a0", (20, 21), ((22,), (23, 24)), gold_choice=1),
        ]
        hid_mod = _SmokeHiddenModule(d_m)
        ds_prov = [
            es73.DatasetProvenanceV73(f"smoke_{dom}", "synthetic", dom, int(dom_targets[dom]))
            for dom in es73.CANONICAL_EVAL_DOMAINS_V73
        ]
        rep = es73.run_full_eval_suite_v73(
            teacher_head=t_head,
            student_head=s_head,
            teacher_hidden_fn=hid_mod,
            student_hidden_fn=hid_mod,
            domain_batches=dom_batches,
            niah_probes=niah_probes,
            mc_examples=mc_examples,
            lmeval_config=lmeval_cfg,
            datasets=ds_prov,
            teacher_config=t_head,
            student_config=s_head,
            seeds={"eval": int(args.seed)},
            shift_labels=True,
            vocab_chunk_size=min(args.vocab_chunk_size, 32),
            tok_chunk_size=args.tok_chunk_size,
            niah_autoregressive=bool(args.niah_autoregressive),
            niah_batch_size=args.niah_batch_size,
            path_label=args.path_label,
            device=dev,
            output_json_path=None,
        )
    else:
        source_specs = _load_domain_sources_spec(args)
        teacher, tok, _ = pilot.load_hf_qwen35_teacher(
            args.model_id, device=dev, teacher_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32
        )
        if args.student_ckpt is not None:
            student, _uq, _lam, ckpt_meta, ckpt_ngram = pilot.load_student_checkpoint(
                args.student_ckpt,
                device=dev,
                dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
                return_ngram=True,
            )
            if ckpt_ngram is not None:
                raise ValueError(
                    f"Checkpoint {args.student_ckpt} includes an attached N-gram residual, which is not "
                    "supported by pure backbone+lm_head eval_suite_v73"
                )
            s_hidden_fn = common.make_model_hidden_fn(student, dev, path_label=args.path_label)
            s_head_obj: Any = student.lm_head
            s_cfg_obj: Any = student.cfg
        else:
            # Zero-backprop matched 2-tier tied vocab student head on the frozen teacher backbone
            cal_b, _, _, _ = pilot.load_wikitext2_batches(
                tok,
                seq_len=512,
                batch_size=1,
                calib_batches_n=4,
                heal_batches_n=1,
                val_batches_n=1,
                cache_dir=args.cache_dir,
            )
            with torch.no_grad():
                h_cal_list = [
                    common.forward_backbone_h_post(
                        teacher, x.to(dev), d.to(dev), path_label=args.path_label
                    ).reshape(-1, teacher.cfg.hidden_size)
                    for x, d in cal_b
                ]
                id_cal_list = [x.to(dev).reshape(-1) for x, _ in cal_b]
            m_v = vc73.collect_vocab_metrics_streamed_v73(
                teacher.embed_tokens.weight.detach(),
                h_cal_list,
                input_id_batches=id_cal_list,
                default_h_in_eye=True,
                vocab_chunk_size=args.vocab_chunk_size,
                device=dev,
            )
            tr_h_out = float(torch.trace(m_v.h_out).item())
            tr_h_in = float(torch.trace(m_v.h_in).item()) if m_v.h_in is not None else float(teacher.cfg.hidden_size)
            auto_lam_in = float(0.25 * tr_h_out / max(1.0e-12, tr_h_in))
            v_mid_2t, _, _ = vc73.compute_matched_two_tier_split(
                int(teacher.cfg.vocab_size) - 32768, int(teacher.cfg.hidden_size), 384, 512, 256
            )
            s_head_obj = vc73.compile_tied_head_tail_vocab_v73(
                teacher.embed_tokens.weight.detach(),
                m_v,
                v_head=32768,
                r_mid=512,
                v_mid=v_mid_2t,
                r_far=256,
                lambda_in=auto_lam_in,
                target_dtype=teacher.embed_tokens.weight.dtype,
            ).module
            s_hidden_fn = common.make_model_hidden_fn(
                teacher, dev, embed_override=s_head_obj.embed, path_label=args.path_label
            )
            s_cfg_obj = s_head_obj

        t_hidden_fn = common.make_model_hidden_fn(teacher, dev, path_label=args.path_label)
        domain_names = list(source_specs.keys())
        dom_targets = _distribute_domain_targets(args.target_total_tokens, domain_names)
        dom_batches_real: dict[str, Iterator[es73.EvalBatchV73]] = {}
        for dom in domain_names:
            st_dict: dict[str, int] = {}
            stream_stats[dom] = st_dict
            doc_iter = _iter_source_documents(dom, source_specs[dom], cache_dir=args.cache_dir)
            dom_batches_real[dom] = _stream_tokenized_domain_batches(
                dom,
                doc_iter,
                tok,
                target_transitions=dom_targets[dom],
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                stats_out=st_dict,
            )

        niah_probes_real = es73.generate_niah_probes_v73(
            context_lengths=niah_lens,
            depths=niah_depths,
            n_trials_per_cell=1,
            n_needles=args.niah_needles,
            seed=args.seed,
            tokenizer=tok,
            vocab_size=int(teacher.cfg.vocab_size),
        )
        mc_examples_real, mc_scope = _load_mc_examples_full(args, tok, int(teacher.cfg.vocab_size))
        ds_prov_real = [
            es73.DatasetProvenanceV73(
                str(source_specs[dom].get("dataset", source_specs[dom].get("path", dom))),
                ",".join(str(s) for s in source_specs[dom].get("splits", [source_specs[dom].get("split", "local")])),
                dom,
                int(dom_targets[dom]),
            )
            for dom in domain_names
        ]
        rep = es73.run_full_eval_suite_v73(
            teacher_head=teacher.lm_head,
            student_head=s_head_obj,
            teacher_hidden_fn=t_hidden_fn,
            student_hidden_fn=s_hidden_fn,
            domain_batches=dom_batches_real,
            niah_probes=niah_probes_real,
            mc_examples=mc_examples_real,
            lmeval_config=lmeval_cfg,
            datasets=ds_prov_real,
            teacher_config=teacher.cfg,
            student_config=s_cfg_obj,
            seeds={"eval": int(args.seed)},
            shift_labels=True,
            vocab_chunk_size=args.vocab_chunk_size,
            tok_chunk_size=args.tok_chunk_size,
            niah_autoregressive=bool(args.niah_autoregressive),
            niah_batch_size=args.niah_batch_size,
            path_label=args.path_label,
            device=dev,
            output_json_path=None,
        )
        # Update declared dataset token/doc counts with exact post-stream counts (N3)
        if stream_stats:
            ev_ds = rep["provenance"]["evaluation_config"]["datasets"]
            total_actual_scored = 0
            for d_entry in ev_ds:
                dom_k = str(d_entry["domain"])
                if dom_k in stream_stats:
                    d_entry["token_count"] = int(stream_stats[dom_k]["scored_transitions"])
                    d_entry["n_docs"] = int(stream_stats[dom_k]["n_docs"])
                total_actual_scored += int(d_entry["token_count"])
            rep["provenance"]["evaluation_config"]["total_declared_dataset_tokens"] = int(total_actual_scored)

    # Stamp runner + shared helper + macroblock SHA-256 directly in provenance.dependency_sha256 (N1)
    common.stamp_extra_dependencies(
        rep["provenance"],
        (
            Path(__file__).resolve(),
            Path(common.__file__).resolve(),
            common.V70_DIR / "chord_v70_macroblock.py",
        ),
    )

    # Enforce explicit milestone checks BEFORE reporting pass (B7)
    kl_sec = rep["multidomain_kl_ppl"]
    scored_tokens = int(kl_sec["aggregate"]["n_tokens"])
    missing_canon = list(kl_sec.get("missing_canonical_domains", []))
    all_5_present = len(missing_canon) == 0
    meets_target = scored_tokens >= int(args.target_total_tokens)
    meets_1m = scored_tokens >= 1_000_000

    if not meets_target:
        raise RuntimeError(
            f"Scored only {scored_tokens} transitions (< requested --target-total-tokens={args.target_total_tokens})"
        )
    if (not args.allow_single_domain) and (not all_5_present):
        raise RuntimeError(
            f"Missing canonical evaluation domains {missing_canon}; "
            "pass --allow-single-domain only for explicit single-domain runs"
        )
    if int(args.target_total_tokens) >= 1_000_000 and not meets_1m:
        raise RuntimeError(f"1M-token milestone requested but scored only {scored_tokens} transitions")

    rep["milestone_checks"] = {
        "target_total_tokens": int(args.target_total_tokens),
        "scored_tokens": scored_tokens,
        "meets_target_tokens": bool(meets_target),
        "meets_1m_token_milestone": bool(meets_1m),
        "all_5_canonical_domains_present": bool(all_5_present),
        "missing_canonical_domains": missing_canon,
        "single_domain_override": bool(args.allow_single_domain),
        "stream_stats_by_domain": stream_stats if stream_stats else None,
    }
    rep["builtin_mc_scope"] = mc_scope
    rep["lmeval_target_scope"] = lmeval_target_scope
    rep["checkpoint_metadata"] = ckpt_meta
    rep["runner_wall_s"] = float(time.perf_counter() - t_start)
    rep["runner_script"] = "scripts/reproduce/reproduce_v73_eval_suite.py"
    rep["runner_script_sha256"] = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    rep["student_source"] = (
        "smoke_tied_vocab"
        if args.smoke
        else ("checkpoint" if args.student_ckpt is not None else "zero_backprop_tied_2tier_vocab_on_teacher_backbone")
    )

    es73.assert_strict_rfc8259_json(rep)
    if args.output is not None:
        rep["artifact_sha256"] = es73.save_json_atomic(args.output, rep)
    return rep


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproduce Chord v7.3 Multi-Domain KL/PPL + NIAH + Downstream MC Suite.")
    p.add_argument("--smoke", action="store_true", help="Fast CPU 5-domain + NIAH + MC + lm-eval dry-run mode")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B", help="HF model ID for full GPU runs")
    p.add_argument("--student-ckpt", type=Path, default=None, help="Optional ChordV70Model checkpoint path")
    p.add_argument("--device", default="cpu", help="Torch device ('cpu', 'cuda', or 'cuda:<idx>')")
    p.add_argument(
        "--target-total-tokens",
        type=int,
        default=None,
        help="Streamed scored eval transitions (3200 smoke; 1000000 full)",
    )
    p.add_argument(
        "--domain-sources",
        type=Path,
        default=None,
        help=(
            "Optional JSON file mapping canonical domains "
            "(prose,code,math,structured_json,multilingual) to HF/local sources"
        ),
    )
    p.add_argument(
        "--allow-single-domain",
        action="store_true",
        help="Explicit opt-in to run prose-only evaluation instead of requiring all 5 canonical domains",
    )
    p.add_argument("--seq-len", type=int, default=512, help="Sequence length for full streaming mode")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size for full streaming mode")
    p.add_argument(
        "--niah-lengths",
        default=None,
        help="Comma-separated NIAH context lengths (default: 64,128 smoke; 1024,4096,8192 full)",
    )
    p.add_argument("--niah-depths", default="0.25,0.50,0.75", help="Comma-separated NIAH depths in (0, 1)")
    p.add_argument("--niah-needles", type=int, default=2, help="Number of needles per NIAH probe")
    p.add_argument("--niah-autoregressive", action="store_true", help="Use autoregressive greedy NIAH decode")
    p.add_argument(
        "--niah-batch-size",
        type=int,
        default=None,
        help="Batch size for NIAH evaluation (default: 2 smoke; 1 full for 8K L4 VRAM safety)",
    )
    p.add_argument("--mc-jsonl", type=Path, default=None, help="Optional JSONL benchmark file of MC items")
    p.add_argument("--lmeval-tasks", default="piqa,hellaswag,arc_easy,winogrande", help="Comma-separated lm-eval tasks")
    p.add_argument(
        "--lmeval-model-args",
        default=None,
        help="Explicit lm-eval --model_args (e.g. 'pretrained=/path/to/exported_student')",
    )
    p.add_argument("--lmeval-limit", type=int, default=None, help="Optional per-task example limit for lm-eval")
    p.add_argument("--run-lmeval-live", action="store_true", help="Execute lm_eval live (default: validated dry_run)")
    p.add_argument("--vocab-chunk-size", type=int, default=16384, help="Vocab chunk size (0 [M, V] OOM)")
    p.add_argument("--tok-chunk-size", type=int, default=128, help="Token chunk size")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic non-negative RNG seed")
    p.add_argument(
        "--path-label",
        default="fast",
        choices=common.PATH_LABEL_CHOICES,
        help="Backbone attention execution & provenance path ('fast' memory-bounded SDPA default; or 'certified')",
    )
    p.add_argument("--cache-dir", default=None, help="Optional HF cache directory")
    p.add_argument("--output", type=Path, default=None, help="Optional output path for strict RFC-8259 JSON")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.target_total_tokens is None:
        args.target_total_tokens = 3200 if args.smoke else 1_000_000
    if args.niah_lengths is None:
        args.niah_lengths = "64,128" if args.smoke else "1024,4096,8192"
    if args.niah_batch_size is None:
        args.niah_batch_size = 2 if args.smoke else 1
    rep = run_reproduction(args)
    kl_agg = rep["multidomain_kl_ppl"]["aggregate"]
    niah_ov = rep["niah_retrieval"]["overall"]
    mc_ov = rep["downstream"]["builtin_mc"]["overall"]
    mc_chk = rep["milestone_checks"]
    rel_v = kl_agg["rel_ppl_delta_pct"]
    rel_s = f"{rel_v:.2f}%" if rel_v is not None else "overflow"
    tag = "PASS" if mc_chk["all_5_canonical_domains_present"] else "PASS (single-domain override)"
    print(
        f"[{tag}] reproduce_v73_eval_suite ({'smoke' if args.smoke else 'full'}): "
        f"tokens={kl_agg['n_tokens']}, domains={len(rep['multidomain_kl_ppl']['domains_present'])}/5, "
        f"1m_ok={mc_chk['meets_1m_token_milestone']}, kl={kl_agg['kl_t_to_s']:.4f}, rel_ppl={rel_s}, "
        f"niah_em_s={niah_ov['student_exact_match']:.2f}, mc_agree={mc_ov['teacher_student_choice_agreement']:.2f}, "
        f"wall={rep['runner_wall_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
