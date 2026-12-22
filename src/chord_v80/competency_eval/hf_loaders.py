# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Injectable lazy HF dataset & model loaders with strict 40-hex revision pinning (`P1.1`)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from chord_v80.attention_anatomy.corpus import (
    _resolve_preload_immutable_revision_v80,
    _resolve_strict_immutable_revision_v80,
)
from chord_v80.competency_eval.humaneval_eval import HumanEvalProblemV80
from chord_v80.competency_eval.ifeval_eval import IFEvalPromptV80
from chord_v80.competency_eval.long_context_tasks import MultiDocQaSourceV80
from chord_v80.competency_eval.math_eval import MathProblemV80, extract_gsm8k_answer_v80
from chord_v80.competency_eval.mc_eval import (
    MultipleChoiceItemV80,
    format_arc_item_v80,
    format_mmlu_item_v80,
    stratify_mmlu_items_v80,
)

_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float64": torch.float64,
    "fp64": torch.float64,
}


def _resolve_hf_dataset_hub_sha_v80(dataset_id: str) -> str:
    """Resolve immutable 40-hex HF dataset commit SHA via ``huggingface_hub.HfApi``."""
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except Exception:
        return ""
    try:
        sha = str(getattr(HfApi().dataset_info(dataset_id), "sha", "") or "").strip()
        if _HEX40_RE.match(sha):
            return sha.lower()
    except Exception:
        pass
    return ""


def resolve_dataset_revision_v80(dataset_id: str, requested_rev: str | None) -> str:
    """Pin an immutable 40-hex dataset commit SHA BEFORE calling ``load_dataset`` (`P1.1`)."""
    if requested_rev is not None:
        req = str(requested_rev).strip()
        if not _HEX40_RE.match(req):
            raise RuntimeError(
                f"Mutable or non-40-hex HF dataset revision {requested_rev!r} for {dataset_id!r} rejected (`P1.1`)"
            )
        return req.lower()
    hub_sha = _resolve_hf_dataset_hub_sha_v80(dataset_id)
    if _HEX40_RE.match(hub_sha):
        return hub_sha
    raise RuntimeError(f"Unable to resolve immutable 40-hex HF dataset SHA for {dataset_id!r} BEFORE loading (`P1.1`)")


def _resolve_load_dataset_fn_v80(load_dataset_fn: Callable[..., Any] | None) -> Callable[..., Any]:
    if load_dataset_fn is not None:
        return load_dataset_fn
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("HuggingFace `datasets` package is required for --live-hf dataset loading") from exc
    return load_dataset


def _load_pinned_split_v80(
    dataset_id: str,
    *config_args: str,
    split: str,
    revision: str | None,
    load_dataset_fn: Callable[..., Any] | None,
    revisions_out: dict[str, str] | None,
) -> list[Mapping[str, Any]]:
    ld = _resolve_load_dataset_fn_v80(load_dataset_fn)
    pinned = resolve_dataset_revision_v80(dataset_id, revision)
    if revisions_out is not None:
        revisions_out[dataset_id] = pinned
    return list(ld(dataset_id, *config_args, split=split, revision=pinned))


def _slice_rows_v80(rows: Sequence[Mapping[str, Any]], max_items: int | None) -> list[Mapping[str, Any]]:
    lst = list(rows)
    return lst[: max(1, int(max_items))] if max_items is not None else lst


def load_humaneval_dataset_v80(
    *,
    max_problems: int | None = None,
    revision: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    revisions_out: dict[str, str] | None = None,
) -> list[HumanEvalProblemV80]:
    """Load pinned ``openai/openai_humaneval`` (164 coding problems, 100% disjoint from MBPP)."""
    rows = _slice_rows_v80(
        _load_pinned_split_v80(
            "openai/openai_humaneval",
            split="test",
            revision=revision,
            load_dataset_fn=load_dataset_fn,
            revisions_out=revisions_out,
        ),
        max_problems,
    )
    return [
        HumanEvalProblemV80(
            task_id=str(r["task_id"]),
            prompt=str(r["prompt"]),
            test=str(r["test"]),
            entry_point=str(r["entry_point"]),
            canonical_solution=str(r.get("canonical_solution", "")),
        )
        for r in rows
    ]


def load_gsm8k_dataset_v80(
    *,
    max_problems: int | None = 200,
    revision: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    revisions_out: dict[str, str] | None = None,
) -> list[MathProblemV80]:
    """Load pinned ``openai/gsm8k`` (``main`` / ``test``) with deterministic gold extraction."""
    rows = _slice_rows_v80(
        _load_pinned_split_v80(
            "openai/gsm8k",
            "main",
            split="test",
            revision=revision,
            load_dataset_fn=load_dataset_fn,
            revisions_out=revisions_out,
        ),
        max_problems,
    )
    out: list[MathProblemV80] = []
    for idx, r in enumerate(rows):
        gold = extract_gsm8k_answer_v80(str(r["answer"])) or str(r["answer"]).strip()
        out.append(
            MathProblemV80(problem_id=f"gsm8k/{idx}", dataset="gsm8k", question=str(r["question"]), gold_answer=gold)
        )
    return out


def load_math500_dataset_v80(
    *,
    max_problems: int | None = 200,
    revision: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    revisions_out: dict[str, str] | None = None,
) -> list[MathProblemV80]:
    """Load pinned ``HuggingFaceH4/MATH-500`` (``test`` split)."""
    rows = _slice_rows_v80(
        _load_pinned_split_v80(
            "HuggingFaceH4/MATH-500",
            split="test",
            revision=revision,
            load_dataset_fn=load_dataset_fn,
            revisions_out=revisions_out,
        ),
        max_problems,
    )
    return [
        MathProblemV80(
            problem_id=str(r.get("unique_id", f"math500/{idx}")),
            dataset="math500",
            question=str(r["problem"]),
            gold_answer=str(r["answer"]),
            level=str(r.get("level", "")),
            subject=str(r.get("subject", "")),
        )
        for idx, r in enumerate(rows)
    ]


def load_mmlu_dataset_v80(
    *,
    max_items: int | None = 400,
    revision: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    revisions_out: dict[str, str] | None = None,
) -> list[MultipleChoiceItemV80]:
    """Load pinned ``cais/mmlu`` (``all`` / ``test``) stratified across all 4 official supercategories."""
    rows = _load_pinned_split_v80(
        "cais/mmlu",
        "all",
        split="test",
        revision=revision,
        load_dataset_fn=load_dataset_fn,
        revisions_out=revisions_out,
    )
    items = [
        format_mmlu_item_v80(
            item_id=f"mmlu/{idx}",
            question=str(r["question"]),
            choices=[str(c) for c in r["choices"]],
            gold_index=int(r["answer"]),
            subject=str(r.get("subject", "miscellaneous")),
        )
        for idx, r in enumerate(rows)
    ]
    return stratify_mmlu_items_v80(items, max_items)


def load_arc_challenge_dataset_v80(
    *,
    max_items: int | None = None,
    revision: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    revisions_out: dict[str, str] | None = None,
) -> list[MultipleChoiceItemV80]:
    """Load pinned ``allenai/ai2_arc`` (``ARC-Challenge`` / ``test``)."""
    rows = _slice_rows_v80(
        _load_pinned_split_v80(
            "allenai/ai2_arc",
            "ARC-Challenge",
            split="test",
            revision=revision,
            load_dataset_fn=load_dataset_fn,
            revisions_out=revisions_out,
        ),
        max_items,
    )
    return [
        format_arc_item_v80(
            item_id=str(r.get("id", f"arc/{idx}")),
            question=str(r["question"]),
            choice_labels=[str(x) for x in r["choices"]["label"]],
            choice_texts=[str(x) for x in r["choices"]["text"]],
            answer_key=str(r["answerKey"]),
        )
        for idx, r in enumerate(rows)
    ]


def load_ifeval_dataset_v80(
    *,
    max_prompts: int | None = None,
    revision: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    revisions_out: dict[str, str] | None = None,
) -> list[IFEvalPromptV80]:
    """Load pinned ``google/IFEval`` (``train`` split — the standard 541-prompt evaluation split)."""
    rows = _slice_rows_v80(
        _load_pinned_split_v80(
            "google/IFEval",
            split="train",
            revision=revision,
            load_dataset_fn=load_dataset_fn,
            revisions_out=revisions_out,
        ),
        max_prompts,
    )
    return [
        IFEvalPromptV80(
            key=str(r.get("key", f"ifeval/{idx}")),
            prompt=str(r["prompt"]),
            instruction_id_list=tuple(str(x) for x in r["instruction_id_list"]),
            kwargs_list=tuple(dict(kw or {}) for kw in r["kwargs"]),
        )
        for idx, r in enumerate(rows)
    ]


def load_multidoc_qa_dataset_v80(
    *,
    max_items: int | None = 16,
    revision: str | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    revisions_out: dict[str, str] | None = None,
) -> list[MultiDocQaSourceV80]:
    """Load pinned real HotpotQA Wikipedia distractor multi-document QA examples."""
    rows = _slice_rows_v80(
        _load_pinned_split_v80(
            "hotpotqa/hotpot_qa",
            "distractor",
            split="validation",
            revision=revision,
            load_dataset_fn=load_dataset_fn,
            revisions_out=revisions_out,
        ),
        max_items,
    )
    sources: list[MultiDocQaSourceV80] = []
    for idx, r in enumerate(rows):
        ctx = r.get("context") or {}
        titles = list(ctx.get("title") or [])
        sents = list(ctx.get("sentences") or [])
        sup_titles = {str(t) for t in (r.get("supporting_facts") or {}).get("title", [])}
        sup_docs: list[str] = []
        dis_docs: list[str] = []
        for title, s_list in zip(titles, sents, strict=True):
            doc_txt = f"Document [{title}]: " + " ".join(str(x).strip() for x in s_list)
            if str(title) in sup_titles:
                sup_docs.append(doc_txt)
            else:
                dis_docs.append(doc_txt)
        if not sup_docs and dis_docs:
            sup_docs.append(dis_docs.pop(0))
        sources.append(
            MultiDocQaSourceV80(
                qa_id=str(r.get("id", f"hotpot/{idx}")),
                question=str(r["question"]),
                gold_answers=(str(r["answer"]),),
                supporting_docs=tuple(sup_docs),
                distractor_docs=tuple(dis_docs[:4]),
            )
        )
    return sources


def resolve_torch_dtype_v80(dtype_str: str) -> torch.dtype:
    """Resolve CLI dtype string into ``torch.dtype`` (fail-closed on unknown dtype)."""
    key = str(dtype_str).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; expected one of {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


def load_hf_model_and_tokenizer_v80(
    model_id: str,
    *,
    model_revision: str | None = None,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    auto_model_cls: Any | None = None,
    auto_tokenizer_cls: Any | None = None,
) -> tuple[Any, Any, str]:
    """Load HF model & tokenizer with strict 40-hex revision pinning & post-load commit cross-check (`P1.1`)."""
    dtype = resolve_torch_dtype_v80(dtype_str)
    preload_rev, rev_arg = _resolve_preload_immutable_revision_v80(model_id, model_revision)
    if auto_model_cls is None or auto_tokenizer_cls is None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("HuggingFace `transformers` package is required for --live-hf model loading") from exc
        auto_model_cls = auto_model_cls or AutoModelForCausalLM
        auto_tokenizer_cls = auto_tokenizer_cls or AutoTokenizer

    tok_kwargs: dict[str, Any] = {}
    mod_kwargs: dict[str, Any] = {"dtype": dtype}
    if rev_arg is not None:
        tok_kwargs["revision"] = rev_arg
        mod_kwargs["revision"] = rev_arg

    tokenizer = auto_tokenizer_cls.from_pretrained(model_id, **tok_kwargs)
    if getattr(tokenizer, "pad_token_id", None) is None:
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None:
            tokenizer.pad_token_id = int(eos)
    try:
        model = auto_model_cls.from_pretrained(model_id, **mod_kwargs)
    except TypeError:
        mod_kwargs.pop("dtype", None)
        mod_kwargs["torch_dtype"] = dtype
        model = auto_model_cls.from_pretrained(model_id, **mod_kwargs)
    model = model.to(device=torch.device(device), dtype=dtype).eval()
    final_rev = _resolve_strict_immutable_revision_v80(model_id, model, rev_arg or preload_rev)

    # Cross-check BOTH model._commit_hash and model.config._commit_hash (reject malformed/mismatched, `P1.1`)
    seen_commits: set[str] = set()
    for field_name, raw_val in (
        ("model._commit_hash", getattr(model, "_commit_hash", None)),
        ("model.config._commit_hash", getattr(getattr(model, "config", None), "_commit_hash", None)),
    ):
        if raw_val is None or str(raw_val).strip() == "":
            continue
        ch = str(raw_val).strip().lower()
        if not _HEX40_RE.match(ch):
            raise RuntimeError(f"Malformed non-40-hex {field_name} ({raw_val!r}) for {model_id!r} (`P1.1`)")
        seen_commits.add(ch)
        if _HEX40_RE.match(final_rev) and ch != final_rev.lower():
            raise RuntimeError(
                f"{field_name} ({ch}) disagrees with pinned revision ({final_rev}) for {model_id!r} (`P1.1`)"
            )
    if len(seen_commits) > 1:
        raise RuntimeError(f"Conflicting commit hashes on loaded model {model_id!r}: {sorted(seen_commits)} (`P1.1`)")
    return model, tokenizer, final_rev
