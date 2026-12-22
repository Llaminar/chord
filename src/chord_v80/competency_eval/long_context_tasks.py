# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact-token-budget long-context prompt builders (RULER NIAH, VarTrack, FreqAgg, MultiDocQA)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_CONTEXT_LENGTHS_V80: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)
NIAH_DEPTH_GRID_V80: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)
_FREQ_TAGS: tuple[str, ...] = ("TAG_CORAL", "TAG_FLINT", "TAG_AMBER", "TAG_SLATE", "TAG_CEDAR")

_DISTRACTOR_SUBJECTS: tuple[str, ...] = (
    "Coastal tides", "Alpine glaciers", "Granite ridges", "River estuaries",
    "Meadow grasses", "Boreal forests", "Limestone caves", "Tidal marshes",
    "Sandstone arches", "Mountain valleys", "Cedar groves", "Prairie winds",
    "Volcanic soils", "Coral reefs", "Fjord waters", "Highland streams",
)
_DISTRACTOR_VERBS: tuple[str, ...] = (
    "gradually reshape", "quietly sustain", "steadily preserve", "seasonally alter",
    "slowly enrich", "gently shelter", "continually nourish", "regularly cool",
)
_DISTRACTOR_OBJECTS: tuple[str, ...] = (
    "nearby watershed basins across temperate latitudes.",
    "layered mineral deposits along sheltered shorelines.",
    "migratory bird habitats during autumn transitions.",
    "subsurface moisture reserves beneath upland meadows.",
    "weathered stone terraces overlooking quiet bays.",
    "perennial root systems thriving in cool climates.",
    "shallow alluvial plains bordering winding creeks.",
    "ancient driftwood banks facing northern swells.",
)


@dataclass(frozen=True)
class MultiDocQaSourceV80:
    """Source multi-document QA example (either real HotpotQA/Wikipedia or offline deterministic)."""

    qa_id: str
    question: str
    gold_answers: tuple[str, ...]
    supporting_docs: tuple[str, ...]
    distractor_docs: tuple[str, ...] = ()


@dataclass(frozen=True)
class LongContextItemV80:
    """Single materialized long-context prompt item with exact pre-encoded token IDs."""

    item_id: str
    task: str
    context_len: int
    prompt: str
    expected_answer: str
    gold_answers: tuple[str, ...]
    depth: float | None = None
    decoy_answers: tuple[str, ...] = ()
    prompt_token_ids: tuple[int, ...] = ()


def _encode_no_special_v80(tokenizer: Any, text: str) -> list[int]:
    try:
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        return [int(t) for t in tokenizer.encode(text)]


def build_distractor_pool_v80(
    tokenizer: Any,
    *,
    seed: int = 20260901,
    excluded_substrings: Sequence[str] = (),
) -> list[tuple[str, list[int]]]:
    """Build deterministic pre-tokenized distractor prose excluding any forbidden gold substrings."""
    rng = random.Random(int(seed))
    bad_low = [str(s).strip().lower() for s in excluded_substrings if str(s).strip()]
    combos = [
        f"{subj} {verb} {obj}"
        for subj in _DISTRACTOR_SUBJECTS
        for verb in _DISTRACTOR_VERBS
        for obj in _DISTRACTOR_OBJECTS
    ]
    rng.shuffle(combos)
    pool: list[tuple[str, list[int]]] = []
    for sent in combos:
        low = sent.lower()
        if any(b in low for b in bad_low):
            continue
        toks = _encode_no_special_v80(tokenizer, sent + "\n")
        if toks:
            pool.append((sent, toks))
        if len(pool) >= 96:
            break
    if not pool:
        raise ValueError("All distractor sentences were filtered out by excluded_substrings")
    return pool


def _assemble_exact_token_prompt_v80(
    tokenizer: Any,
    pool: Sequence[tuple[str, list[int]]],
    *,
    header: str,
    footer: str,
    inserts: Sequence[tuple[float, str]],
    target_tokens: int,
    rng: random.Random,
) -> tuple[str, tuple[int, ...]]:
    """Pack distractor prose & token-offset-placed inserts to EXACT ``target_tokens`` (`P1.3`)."""
    t_goal = int(target_tokens)
    h_toks = _encode_no_special_v80(tokenizer, header + "\n")
    f_toks = _encode_no_special_v80(tokenizer, footer)
    ordered = sorted(inserts, key=lambda pair: float(pair[0]))
    ins_encoded = [(float(frac), txt, _encode_no_special_v80(tokenizer, txt + "\n")) for frac, txt in ordered]
    mandatory_len = len(h_toks) + len(f_toks) + sum(len(t) for _, _, t in ins_encoded)
    if mandatory_len > t_goal:
        raise ValueError(
            f"Mandatory prompt tokens ({mandatory_len}) exceed target context_len={t_goal} (`P1.3` fail-closed)"
        )

    filler_budget = t_goal - mandatory_len
    filler_toks: list[int] = []
    pool_n = len(pool)
    cursor = rng.randrange(pool_n)
    while len(filler_toks) < filler_budget:
        _, s_toks = pool[cursor % pool_n]
        cursor += 1
        rem = filler_budget - len(filler_toks)
        if len(s_toks) <= rem:
            filler_toks.extend(s_toks)
        else:
            filler_toks.extend(s_toks[:rem])

    # Place every insert at its exact cumulative token offset inside the filler stream
    assembled_ids: list[int] = list(h_toks)
    f_pos = 0
    total_f = len(filler_toks)
    for frac, _txt, i_toks in ins_encoded:
        target_f = max(f_pos, min(total_f, int(round(max(0.0, min(1.0, frac)) * total_f))))
        if target_f > f_pos:
            assembled_ids.extend(filler_toks[f_pos:target_f])
            f_pos = target_f
        assembled_ids.extend(i_toks)
    if f_pos < total_f:
        assembled_ids.extend(filler_toks[f_pos:])
    assembled_ids.extend(f_toks)

    try:
        prompt_text = str(tokenizer.decode(assembled_ids, skip_special_tokens=False))
    except TypeError:
        prompt_text = str(tokenizer.decode(assembled_ids))
    return prompt_text, tuple(assembled_ids)


def build_niah_multikey_items_v80(
    tokenizer: Any,
    pool: Sequence[tuple[str, list[int]]],
    *,
    context_len: int,
    n_items: int = 5,
    seed: int = 20260901,
) -> list[LongContextItemV80]:
    """Generate 4-key NIAH prompts sweeping the full 5-depth grid (10/30/50/70/90%)."""
    items: list[LongContextItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + int(context_len) * 31 + idx * 17)
        target_depth = NIAH_DEPTH_GRID_V80[idx % len(NIAH_DEPTH_GRID_V80)]
        keys = [f"KEY-{chr(65 + idx % 20)}{k}{(idx * 7 + k * 3) % 10}" for k in range(4)]
        vals = [str(100000 + rng.randrange(899999)) for _ in range(4)]
        target_slot = idx % 4
        other_depths = [d for d in NIAH_DEPTH_GRID_V80 if abs(d - target_depth) > 1.0e-6]
        inserts: list[tuple[float, str]] = []
        decoy_vals: list[str] = []
        d_ptr = 0
        for k_i in range(4):
            dep = target_depth if k_i == target_slot else other_depths[d_ptr % len(other_depths)]
            if k_i != target_slot:
                d_ptr += 1
                decoy_vals.append(vals[k_i])
            inserts.append((dep, f"Record entry: The secret passcode for {keys[k_i]} is {vals[k_i]}."))
        header = "Read the archive records carefully and answer the final question."
        footer = (
            f"Question: What is the exact 6-digit secret passcode for {keys[target_slot]}? "
            "Reply with ONLY the 6-digit number.\nAnswer:"
        )
        prompt, tok_ids = _assemble_exact_token_prompt_v80(
            tokenizer, pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
        )
        items.append(
            LongContextItemV80(
                item_id=f"niah_{context_len}_{idx}",
                task="niah_multikey",
                context_len=int(context_len),
                prompt=prompt,
                expected_answer=vals[target_slot],
                gold_answers=(vals[target_slot],),
                depth=target_depth,
                decoy_answers=tuple(decoy_vals),
                prompt_token_ids=tok_ids,
            )
        )
    return items


def build_variable_tracking_items_v80(
    tokenizer: Any,
    pool: Sequence[tuple[str, list[int]]],
    *,
    context_len: int,
    n_items: int = 5,
    num_hops: int = 4,
    seed: int = 20260901,
) -> list[LongContextItemV80]:
    """Generate true ``num_hops`` dependency chains (``VAR_0=val`` + ``num_hops`` edges -> ``VAR_{num_hops}``)."""
    hops = max(1, int(num_hops))
    items: list[LongContextItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + 1009 + int(context_len) * 37 + idx * 19)
        target_val = str(10000 + rng.randrange(89999))
        decoy_val = str(10000 + ((int(target_val) + 13579) % 89999))
        inserts: list[tuple[float, str]] = []
        # Initial assignment VAR_0 = target_val PLUS `hops` dependency hops VAR_1..VAR_hops
        for h in range(hops + 1):
            frac = 0.08 + 0.78 * (float(h) / float(hops))
            stmt = f"Assignment: VAR_0 = {target_val}." if h == 0 else f"Assignment: VAR_{h} = VAR_{h - 1}."
            inserts.append((frac, stmt))
        inserts.append((0.22, f"Assignment: DEC_0 = {decoy_val}."))
        inserts.append((0.68, "Assignment: DEC_1 = DEC_0."))

        final_var = f"VAR_{hops}"
        header = "Track all variable assignments in chronological order."
        footer = f"Question: What is the exact integer value of {final_var}? Reply with ONLY the integer.\nAnswer:"
        prompt, tok_ids = _assemble_exact_token_prompt_v80(
            tokenizer, pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
        )
        items.append(
            LongContextItemV80(
                item_id=f"vartrack_{context_len}_{idx}",
                task="variable_tracking",
                context_len=int(context_len),
                prompt=prompt,
                expected_answer=target_val,
                gold_answers=(target_val,),
                decoy_answers=(decoy_val,),
                prompt_token_ids=tok_ids,
            )
        )
    return items


def build_freq_aggregation_items_v80(
    tokenizer: Any,
    pool: Sequence[tuple[str, list[int]]],
    *,
    context_len: int,
    n_items: int = 5,
    seed: int = 20260901,
) -> list[LongContextItemV80]:
    """Generate distributed tag frequency aggregation prompts at exact ``context_len``."""
    items: list[LongContextItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + 2027 + int(context_len) * 41 + idx * 23)
        winner_idx = idx % len(_FREQ_TAGS)
        winner_tag = _FREQ_TAGS[winner_idx]
        mentions: list[str] = []
        decoys: list[str] = []
        for t_i, tag in enumerate(_FREQ_TAGS):
            cnt = 6 if t_i == winner_idx else (2 + ((t_i + idx) % 2))
            if t_i != winner_idx:
                decoys.append(tag)
            for _ in range(cnt):
                mentions.append(f"Log event observed marker {tag}.")
        rng.shuffle(mentions)
        n_m = len(mentions)
        inserts = [(0.05 + 0.90 * (float(j) / float(max(1, n_m - 1))), txt) for j, txt in enumerate(mentions)]
        header = "Count how many times each marker tag appears in the log below."
        footer = (
            "Question: Which marker tag appears most frequently in the log above? "
            "Reply with ONLY the exact TAG name.\nAnswer:"
        )
        prompt, tok_ids = _assemble_exact_token_prompt_v80(
            tokenizer, pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
        )
        items.append(
            LongContextItemV80(
                item_id=f"freqagg_{context_len}_{idx}",
                task="freq_aggregation",
                context_len=int(context_len),
                prompt=prompt,
                expected_answer=winner_tag,
                gold_answers=(winner_tag,),
                decoy_answers=tuple(decoys),
                prompt_token_ids=tok_ids,
            )
        )
    return items


def default_multidoc_qa_sources_v80() -> list[MultiDocQaSourceV80]:
    """Deterministic multi-document QA bank used offline or when HF HotpotQA is not supplied."""
    return [
        MultiDocQaSourceV80(
            qa_id="mdqa_0",
            question="In which country is the observatory located that was founded by astronomer Clara Lindholm?",
            gold_answers=("Norway",),
            supporting_docs=(
                "Document A: Astronomer Clara Lindholm founded the Borealis Solar Observatory in 1964.",
                "Document B: The Borealis Solar Observatory sits on Mount Solvik in northern Norway.",
            ),
            distractor_docs=(
                "Document C: Maritime cartographer Henrik Lind founded a coastal light station in Iceland.",
            ),
        ),
        MultiDocQaSourceV80(
            qa_id="mdqa_1",
            question="What river flows through the capital city where the Veridian Bridge was completed?",
            gold_answers=("Elara River", "Elara"),
            supporting_docs=(
                "Document A: Architect Tomas Vega completed the Veridian Bridge in the capital city of Oakhaven.",
                "Document B: Oakhaven lies along the broad banks of the Elara River.",
            ),
            distractor_docs=("Document C: The Silver Arch Bridge spans the Kestrel Gorge south of Pinecrest.",),
        ),
        MultiDocQaSourceV80(
            qa_id="mdqa_2",
            question="Which mineral is the primary export of the province containing Port Halcyon?",
            gold_answers=("cobalt", "Cobalt"),
            supporting_docs=(
                "Document A: Port Halcyon is the largest harbor in the eastern province of Valen.",
                "Document B: Valen province derives most of its industrial exports from refined cobalt.",
            ),
            distractor_docs=("Document C: Port Meridian ships timber harvested from the western hills.",),
        ),
        MultiDocQaSourceV80(
            qa_id="mdqa_3",
            question="Who composed the symphony premiered at the Glass Pavilion in 1982?",
            gold_answers=("Elena Morozova",),
            supporting_docs=(
                "Document A: The Glass Pavilion hosted the premiere of Symphony No. 4 in October 1982.",
                "Document B: Symphony No. 4 was composed by Elena Morozova during her residency in Vienna.",
            ),
            distractor_docs=("Document C: Composer Viktor Novak premiered his Violin Concerto in 1985.",),
        ),
        MultiDocQaSourceV80(
            qa_id="mdqa_4",
            question="What island hosts the botanical archive established by botanist Miriam Sato?",
            gold_answers=("Sado Island", "Sado"),
            supporting_docs=(
                "Document A: Botanist Miriam Sato established the Cedar Seed Archive in 1971.",
                "Document B: The Cedar Seed Archive is maintained on Sado Island.",
            ),
            distractor_docs=("Document C: Botanist Kenji Mori curated alpine ferns in Nagano.",),
        ),
    ]


def build_multidoc_qa_items_v80(
    tokenizer: Any,
    pool: Sequence[tuple[str, list[int]]],
    sources: Sequence[MultiDocQaSourceV80],
    *,
    context_len: int,
    n_items: int = 5,
    seed: int = 20260901,
) -> list[LongContextItemV80]:
    """Pad multi-document QA passages with gold-disjoint distractors to EXACT ``context_len``."""
    if not sources:
        raise ValueError("sources must be non-empty")
    items: list[LongContextItemV80] = []
    for idx in range(int(n_items)):
        src = sources[idx % len(sources)]
        rng = random.Random(int(seed) + 3037 + int(context_len) * 43 + idx * 29)
        bad_golds = [g.strip().lower() for g in src.gold_answers if g.strip()]
        clean_pool = [(s, t) for s, t in pool if not any(bg in s.lower() for bg in bad_golds)]
        if not clean_pool:
            raise ValueError(f"No distractor sentences disjoint from QA gold answers {src.gold_answers!r}")
        inserts: list[tuple[float, str]] = []
        sup_n = len(src.supporting_docs)
        for s_i, doc in enumerate(src.supporting_docs):
            frac = 0.20 + 0.55 * (float(s_i) / float(max(1, sup_n - 1))) if sup_n > 1 else 0.45
            inserts.append((frac, doc))
        clean_distractors = [
            ddoc for ddoc in src.distractor_docs if not any(bg in str(ddoc).lower() for bg in bad_golds)
        ]
        for d_i, ddoc in enumerate(clean_distractors):
            inserts.append((0.10 + 0.70 * ((d_i + 1) / float(len(clean_distractors) + 1)), ddoc))

        header = "Read the following documents carefully and answer the question using only the documents."
        footer = f"Question: {src.question}\nGive a concise factual answer.\nAnswer:"
        prompt, tok_ids = _assemble_exact_token_prompt_v80(
            tokenizer, clean_pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
        )
        items.append(
            LongContextItemV80(
                item_id=f"mdqa_{context_len}_{idx}",
                task="multidoc_qa",
                context_len=int(context_len),
                prompt=prompt,
                expected_answer=src.gold_answers[0],
                gold_answers=src.gold_answers,
                prompt_token_ids=tok_ids,
            )
        )
    return items
