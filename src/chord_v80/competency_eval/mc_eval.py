# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pillar 3: GPU-batched MMLU (4-supercategory stratified) and ARC-Challenge evaluators."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.competency_eval.backend import left_pad_token_batches_v80

MMLU_SUBJECT_TO_CATEGORY_V80: dict[str, str] = {
    # STEM (18 official MMLU subjects)
    "abstract_algebra": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    # Humanities
    "formal_logic": "Humanities",
    "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "international_law": "Humanities",
    "jurisprudence": "Humanities",
    "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "professional_law": "Humanities",
    "world_religions": "Humanities",
    # Social Sciences
    "econometrics": "Social Sciences",
    "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences",
    "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences",
    "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences",
    "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences",
    "security_studies": "Social Sciences",
    "sociology": "Social Sciences",
    "us_foreign_policy": "Social Sciences",
    # Other (14 official MMLU subjects)
    "anatomy": "Other",
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
}

MMLU_SUPERCATEGORIES_V80: tuple[str, ...] = ("STEM", "Humanities", "Social Sciences", "Other")
_CHOICE_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")


@dataclass(frozen=True)
class MultipleChoiceItemV80:
    """Single MMLU or ARC-Challenge multiple-choice item."""

    item_id: str
    dataset: str
    prompt: str
    choice_texts: tuple[str, ...]
    gold_index: int
    subject: str = ""
    category: str = "Other"


def mmlu_category_for_subject_v80(subject: str) -> str:
    """Map an MMLU subject name to one of the 4 official supercategories."""
    key = str(subject).strip().lower().replace(" ", "_")
    return MMLU_SUBJECT_TO_CATEGORY_V80.get(key, "Other")


def format_mmlu_item_v80(
    item_id: str,
    question: str,
    choices: Sequence[str],
    gold_index: int,
    *,
    subject: str = "miscellaneous",
) -> MultipleChoiceItemV80:
    """Build a 0-shot MMLU multiple-choice item scored over single-letter continuations A/B/C/D."""
    if len(choices) < 2 or len(choices) > len(_CHOICE_LETTERS):
        raise ValueError(f"MMLU item {item_id!r} must have 2..{len(_CHOICE_LETTERS)} choices, got {len(choices)}")
    g_idx = int(gold_index)
    if not (0 <= g_idx < len(choices)):
        raise ValueError(f"gold_index {g_idx} out of range for {len(choices)} choices")
    pretty_subj = str(subject).replace("_", " ").strip()
    lines = [
        f"The following is a multiple choice question (with answers) about {pretty_subj}.",
        "",
        str(question).strip(),
    ]
    letters: list[str] = []
    for idx, ch in enumerate(choices):
        let = _CHOICE_LETTERS[idx]
        lines.append(f"{let}. {str(ch).strip()}")
        letters.append(f" {let}")
    lines.append("Answer:")
    return MultipleChoiceItemV80(
        item_id=str(item_id),
        dataset="mmlu",
        prompt="\n".join(lines),
        choice_texts=tuple(letters),
        gold_index=g_idx,
        subject=str(subject),
        category=mmlu_category_for_subject_v80(subject),
    )


def format_arc_item_v80(
    item_id: str,
    question: str,
    choice_labels: Sequence[str],
    choice_texts: Sequence[str],
    answer_key: str,
) -> MultipleChoiceItemV80:
    """Build an ARC-Challenge completion-scoring item (handles both A-E and 1-5 answer keys)."""
    if len(choice_labels) != len(choice_texts) or len(choice_texts) < 2:
        raise ValueError(f"ARC item {item_id!r} requires matching >=2 choice labels & texts")
    key_norm = str(answer_key).strip().upper()
    gold_idx: int | None = None
    for idx, lbl in enumerate(choice_labels):
        if str(lbl).strip().upper() == key_norm:
            gold_idx = idx
            break
    if gold_idx is None:
        raise ValueError(f"ARC answerKey {answer_key!r} not found in labels {list(choice_labels)!r}")
    prompt = f"Question: {str(question).strip()}\nAnswer:"
    completions = tuple(f" {str(txt).strip()}" for txt in choice_texts)
    return MultipleChoiceItemV80(
        item_id=str(item_id),
        dataset="arc_challenge",
        prompt=prompt,
        choice_texts=completions,
        gold_index=gold_idx,
        subject="science",
        category="STEM",
    )


def stratify_mmlu_items_v80(
    items: Sequence[MultipleChoiceItemV80],
    max_items: int | None,
) -> list[MultipleChoiceItemV80]:
    """Deterministically stratify MMLU items across the 4 supercategories and their subjects."""
    all_items = list(items)
    if max_items is None or max_items >= len(all_items):
        return all_items
    if int(max_items) < 1:
        raise ValueError(f"max_items must be >= 1 or None, got {max_items}")

    # Organize each category as a deterministic subject-level round-robin queue
    cat_queues: dict[str, list[MultipleChoiceItemV80]] = {}
    by_cat_subj: dict[str, dict[str, list[MultipleChoiceItemV80]]] = defaultdict(lambda: defaultdict(list))
    for item in all_items:
        by_cat_subj[item.category][item.subject].append(item)

    for cat in MMLU_SUPERCATEGORIES_V80:
        subj_map = by_cat_subj.get(cat, {})
        subj_names = sorted(subj_map.keys())
        cursors = {s: 0 for s in subj_names}
        rr: list[MultipleChoiceItemV80] = []
        active = True
        while active:
            active = False
            for s in subj_names:
                lst = subj_map[s]
                if cursors[s] < len(lst):
                    rr.append(lst[cursors[s]])
                    cursors[s] += 1
                    active = True
        cat_queues[cat] = rr

    selected: list[MultipleChoiceItemV80] = []
    cat_cursors = {cat: 0 for cat in MMLU_SUPERCATEGORIES_V80}
    target = int(max_items)
    while len(selected) < target:
        progressed = False
        for cat in MMLU_SUPERCATEGORIES_V80:
            q = cat_queues[cat]
            if cat_cursors[cat] < len(q):
                selected.append(q[cat_cursors[cat]])
                cat_cursors[cat] += 1
                progressed = True
                if len(selected) >= target:
                    break
        if not progressed:
            break
    return selected


def _encode_choice_tokens_v80(tokenizer: Any, choice_text: str) -> list[int]:
    """Tokenize a choice continuation cleanly without special tokens, ensuring >= 1 token."""
    try:
        ids = list(tokenizer.encode(choice_text, add_special_tokens=False))
    except TypeError:
        ids = list(tokenizer.encode(choice_text))
    if not ids:
        stripped = choice_text.strip()
        try:
            ids = list(tokenizer.encode(stripped, add_special_tokens=False))
        except TypeError:
            ids = list(tokenizer.encode(stripped))
    if not ids:
        raise ValueError(f"Tokenizer produced empty token list for choice {choice_text!r}")
    return [int(t) for t in ids]


def _encode_prompt_and_choice_v80(
    tokenizer: Any,
    prompt: str,
    prompt_ids: Sequence[int],
    choice_text: str,
    *,
    choice_cache: dict[str, list[int]] | None = None,
) -> list[int]:
    """Encode choice tokens & validate zero BPE token-merge mismatch across prompt+choice (`P2.2`)."""
    if choice_cache is not None and choice_text in choice_cache:
        c_ids = choice_cache[choice_text]
    else:
        c_ids = _encode_choice_tokens_v80(tokenizer, choice_text)
        if choice_cache is not None:
            choice_cache[choice_text] = c_ids
    joint_ids = [int(t) for t in tokenizer.encode(prompt + choice_text)]
    p_list = [int(t) for t in prompt_ids]
    if joint_ids == p_list + c_ids:
        return c_ids
    if len(joint_ids) > len(p_list) and joint_ids[: len(p_list)] == p_list:
        return joint_ids[len(p_list) :]
    raise ValueError(
        f"BPE boundary mismatch: encode(prompt + choice)={joint_ids!r} does not preserve "
        f"prompt prefix {p_list!r} for choice {choice_text!r} (`P2.2`)"
    )


_PRETOKENIZED_MC_CACHE_V80: dict[
    tuple[Any, ...], tuple[list[list[int]], list[list[list[int]]]]
] = {}


def _mc_cache_key_v80(tokenizer: Any, items: Sequence[MultipleChoiceItemV80]) -> tuple[Any, ...]:
    return (id(tokenizer), tuple((it.item_id, it.prompt, it.choice_texts) for it in items))


def pretokenize_mc_items_v80(
    tokenizer: Any,
    items: Sequence[MultipleChoiceItemV80],
    *,
    store_cache: bool = True,
) -> tuple[list[list[int]], list[list[list[int]]]]:
    """Pre-tokenize all MC prompts & choice continuations ONCE (optionally cached before GPU monitor arms)."""
    choice_cache: dict[str, list[int]] = {}
    prompt_seqs_all = [list(tokenizer.encode(it.prompt)) for it in items]
    choice_rows_all = [
        [
            _encode_prompt_and_choice_v80(tokenizer, it.prompt, p_seq, ch_txt, choice_cache=choice_cache)
            for ch_txt in it.choice_texts
        ]
        for it, p_seq in zip(items, prompt_seqs_all, strict=True)
    ]
    if store_cache:
        if len(_PRETOKENIZED_MC_CACHE_V80) >= 8:
            _PRETOKENIZED_MC_CACHE_V80.clear()
        _PRETOKENIZED_MC_CACHE_V80[_mc_cache_key_v80(tokenizer, items)] = (prompt_seqs_all, choice_rows_all)
    return prompt_seqs_all, choice_rows_all


def clear_pretokenized_mc_cache_v80() -> None:
    """Release any pre-tokenized MC cache populated prior to live GPU evaluation."""
    _PRETOKENIZED_MC_CACHE_V80.clear()


def _plan_mc_batches_v80(
    items: Sequence[MultipleChoiceItemV80],
    prompt_seqs: Sequence[Sequence[int]],
    choice_rows: Sequence[Sequence[Sequence[int]]],
    *,
    batch_size: int,
    exact_length_uniform: bool,
    exact_local_cap: int = 84,
) -> list[list[int]]:
    """Plan rectangular ``[B, K]`` batches: exact-length uniform first, then tail-packed to avoid ``B=1`` storms."""
    bsz = int(batch_size)
    if exact_length_uniform:
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, (item, p_seq) in enumerate(zip(items, prompt_seqs, strict=True)):
            groups[(len(item.choice_texts), len(p_seq))].append(idx)
        tagged: list[tuple[int, list[int]]] = []
        short_leftovers: dict[int, list[int]] = defaultdict(list)
        long_singletons: dict[int, list[int]] = defaultdict(list)
        cap = max(0, int(exact_local_cap))
        for (k_ch, p_len), idxs in sorted(groups.items()):
            idxs.sort(key=lambda i: (tuple(sorted(len(c) for c in choice_rows[i])), i))
            n_full = (len(idxs) // bsz) * bsz
            for start in range(0, n_full, bsz):
                tagged.append((0, idxs[start : start + bsz]))
            rem = idxs[n_full:]
            if not rem:
                continue
            if len(rem) >= 2:
                tagged.append((0, rem))
            elif p_len <= cap:
                short_leftovers[k_ch].extend(rem)
            else:
                long_singletons[k_ch].extend(rem)
        # Frontier Fast-path 1 & 2 vectorize ALL het batches (p_hi==0 SDPA & p_hi>0 K1+K2) at full batch_size!
        for tier, pool in ((1, short_leftovers), (2, long_singletons)):
            for _k_ch, idxs in sorted(pool.items()):
                idxs.sort(key=lambda i: (len(prompt_seqs[i]), tuple(sorted(len(c) for c in choice_rows[i])), i))
                for start in range(0, len(idxs), bsz):
                    tagged.append((tier, idxs[start : start + bsz]))
        # Descending batch size keeps reusable bridge cache warm (<= batch_size-1 reallocs total)
        tagged.sort(
            key=lambda item: (
                -len(item[1]),
                item[0],
                max(len(prompt_seqs[i]) for i in item[1]),
                item[1][0],
            )
        )
        return [ch for _tier, ch in tagged]
    buckets: dict[int, list[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        buckets[len(item.choice_texts)].append(idx)
    dense_batches: list[list[int]] = []
    for _k_ch, idxs in sorted(buckets.items()):
        idxs.sort(key=lambda i: (len(prompt_seqs[i]), i))
        for start in range(0, len(idxs), bsz):
            dense_batches.append(idxs[start : start + bsz])
    return dense_batches


@torch.no_grad()
def evaluate_multiple_choice_v80(
    model: Any,
    tokenizer: Any,
    items: Sequence[MultipleChoiceItemV80],
    *,
    benchmark_name: str,
    score_choices_fn: Callable[..., Tensor],
    batch_size: int = 8,
    length_normalize: bool = False,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    vocab_chunk_size: int = 4096,
) -> dict[str, Any]:
    """Run 100% GPU-batched multiple-choice scoring with pre-tokenization & length-uniform batching."""
    if not items:
        raise ValueError(f"{benchmark_name} items must be non-empty")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    ids_seen = [it.item_id for it in items]
    if len(set(ids_seen)) != len(ids_seen):
        raise ValueError(f"Duplicate item_id detected in {benchmark_name} items (`P0.3`)")

    t0 = time.perf_counter()
    dev = torch.device(device)
    n_items = len(items)
    outcomes: list[bool] = [False] * n_items
    by_category: dict[str, dict[str, int]] = {}

    # Reuse upfront pre-tokenized prompts/choices when prepared before GPUMonitorThreadV80 armed
    cached_tok = _PRETOKENIZED_MC_CACHE_V80.get(_mc_cache_key_v80(tokenizer, items))
    if cached_tok is not None:
        prompt_seqs_all, choice_rows_all = cached_tok
    else:
        prompt_seqs_all, choice_rows_all = pretokenize_mc_items_v80(tokenizer, items, store_cache=False)

    wrapper = getattr(model, "_chord_bridge_wrapper", None)
    is_chord = wrapper is not None
    w_cfg = getattr(wrapper, "config", None) if is_chord else None
    exact_local_cap = (
        int(getattr(w_cfg, "sink_len", 4))
        + int(getattr(w_cfg, "local_window", 64))
        + int(getattr(w_cfg, "page_size", 16))
    )
    batches = _plan_mc_batches_v80(
        items,
        prompt_seqs_all,
        choice_rows_all,
        batch_size=int(batch_size),
        exact_length_uniform=is_chord,
        exact_local_cap=exact_local_cap,
    )

    for batch_idxs in batches:
        batch_items = [items[i] for i in batch_idxs]
        prompt_seqs = [prompt_seqs_all[i] for i in batch_idxs]
        choice_id_rows = [choice_rows_all[i] for i in batch_idxs]
        prompt_ids, attn_mask = left_pad_token_batches_v80(prompt_seqs, pad_token_id=pad_token_id, device=dev)
        # On Chord multi-token choices (ARC), align choice slots by length so uniform=True avoids het loops!
        choice_perms: list[list[int]] | None = None
        scored_choices = choice_id_rows
        if is_chord and any(len(c) > 1 for row in choice_id_rows for c in row):
            choice_perms = [
                sorted(range(len(row)), key=lambda k: (len(row[k]), k)) for row in choice_id_rows
            ]
            scored_choices = [[row[k] for k in perm] for row, perm in zip(choice_id_rows, choice_perms, strict=True)]
        scores = score_choices_fn(
            model,
            prompt_ids,
            scored_choices,
            attention_mask=attn_mask,
            pad_token_id=int(pad_token_id),
            vocab_chunk_size=int(vocab_chunk_size),
            length_normalize=bool(length_normalize),
        )
        if not bool(torch.isfinite(scores).all().item()):
            raise ValueError(f"{benchmark_name} encountered non-finite choice scores")
        if choice_perms is not None:
            perm_t = torch.tensor(choice_perms, dtype=torch.int64, device=scores.device)
            unpermed = torch.empty_like(scores)
            unpermed.scatter_(1, perm_t, scores)
            scores = unpermed
        preds = scores.argmax(dim=-1).detach().to("cpu").tolist()
        for orig_idx, item, pred_i in zip(batch_idxs, batch_items, preds, strict=True):
            ok = int(pred_i) == int(item.gold_index)
            outcomes[orig_idx] = ok
            cat_slot = by_category.setdefault(item.category, {"correct": 0, "total": 0})
            cat_slot["total"] += 1
            cat_slot["correct"] += int(ok)

    num_correct = sum(outcomes)
    return {
        "benchmark": benchmark_name,
        "num_items": n_items,
        "num_correct": int(num_correct),
        "accuracy": float(num_correct) / float(n_items),
        "length_normalize": bool(length_normalize),
        "by_category": {
            cat: {**vals, "accuracy": float(vals["correct"]) / float(vals["total"])}
            for cat, vals in sorted(by_category.items())
        },
        "outcomes": outcomes,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def make_smoke_mc_items_v80() -> tuple[list[MultipleChoiceItemV80], list[MultipleChoiceItemV80]]:
    """Deterministic offline MMLU (all 4 supercategories) & ARC-Challenge items for ``--smoke``."""
    mmlu = [
        format_mmlu_item_v80(
            "SmokeMMLU/0", "What is the derivative of x^2?", ("x", "2x", "x^2", "2"), 1, subject="college_mathematics"
        ),
        format_mmlu_item_v80(
            "SmokeMMLU/1", "Who wrote the Nicomachean Ethics?", ("Plato", "Aristotle", "Kant", "Hume"), 1,
            subject="philosophy"
        ),
        format_mmlu_item_v80(
            "SmokeMMLU/2", "What measures responsiveness of quantity demanded to price?",
            ("GDP", "CPI", "Elasticity", "Tariff"), 2, subject="high_school_microeconomics"
        ),
        format_mmlu_item_v80(
            "SmokeMMLU/3", "Which vitamin is synthesized in skin under sunlight?",
            ("Vitamin A", "Vitamin B12", "Vitamin C", "Vitamin D"), 3, subject="nutrition"
        ),
    ]
    arc = [
        format_arc_item_v80(
            "SmokeARC/0",
            "Which organ pumps blood through the circulatory system?",
            ("A", "B", "C", "D"),
            ("lungs", "heart", "stomach", "liver"),
            "B",
        ),
        format_arc_item_v80(
            "SmokeARC/1",
            "Which planet is closest to the Sun?",
            ("1", "2", "3"),
            ("Mercury", "Venus", "Mars"),
            "1",
        ),
    ]
    return mmlu, arc
