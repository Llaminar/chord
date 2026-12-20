# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Token-exact multi-depth distractor retrieval probe generator and strict complete-answer scorer."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from chord_v80.adaptive_retrieval.config import (
    _MAX_SAFE_INT_CFG,
    _MAX_SEED_INT,
    _validate_int_strict,
    _validate_seed_strict,
)


@dataclass(frozen=True)
class RetrievalProbeV80:
    """Deterministic multi-depth, multi-distractor complete-answer retrieval probe (`B16`, `B22`)."""

    probe_id: str
    context_length: int
    depth_target: float
    depth_actual: float
    num_decoys: int
    decoys_before_target: int
    decoys_after_target: int
    seed: int
    prompt_text: str
    prompt_token_ids: tuple[int, ...] | None
    needle_token_span: tuple[int, int] | None
    page_crossing: bool | None
    target_vault_id: str
    expected_answer: str
    prompt_sha256: str
    decoy_placement_policy: str = "proportional_two_sided"


_FILLER_SENTENCES_V80: tuple[str, ...] = (
    "The archival index records routine meteorological readings across coastal stations throughout the autumn quarter.",
    ("Standard maintenance schedules for regional rail corridors follow quarterly inspection timetables "
     "without incident."),
    "Municipal water treatment facilities publish weekly turbidity and mineralization logs for public transparency.",
    "Botanical surveys along the northern ridge document gradual seasonal shifts in alpine lichen coverage.",
    "Commercial shipping manifests summarize bulk grain tonnage arriving at port terminals each Tuesday morning.",
    "Observatory calibration logs verify meridian transit alignment prior to scheduled photometric exposures.",
)

_MAX_UNIQUE_DECOYS_V80: int = 899_999  # 100000..999999 = 900,000 IDs minus 1 target (`B14`)


def _sample_unique_vault_records(rng: random.Random, num_decoys: int) -> tuple[str, str, list[tuple[str, str]]]:
    if num_decoys > _MAX_UNIQUE_DECOYS_V80:
        raise ValueError(f"num_decoys={num_decoys} exceeds unique ID space {_MAX_UNIQUE_DECOYS_V80} (`B14`)")
    shared_pfx = f"VX{rng.randint(10, 99)}"
    ans_pfx = f"{rng.randint(10, 99)}"
    used_ids: set[str] = set()
    used_ans: set[str] = set()

    def _uniq_id() -> str:
        while True:
            cand = f"{shared_pfx}-{rng.randint(100000, 999999)}"
            if cand not in used_ids:
                used_ids.add(cand)
                return cand

    def _uniq_ans() -> str:
        while True:
            cand = (
                f"{ans_pfx}{rng.randint(0, 999999):06d}"
                if num_decoys >= 9000
                else f"{ans_pfx}{rng.randint(0, 9999):04d}"
            )
            if cand not in used_ans:
                used_ans.add(cand)
                return cand

    tgt_id = _uniq_id()
    tgt_ans = _uniq_ans()
    decoys = [(_uniq_id(), _uniq_ans()) for _ in range(num_decoys)]
    return tgt_id, tgt_ans, decoys


def generate_multidepth_distractor_probes_v80(
    *,
    context_lengths: Sequence[int] = (2048, 8192),
    depths: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
    decoy_counts: Sequence[int] = (0, 8, 64),
    trials_per_cell: int = 1,
    seed: int = 20261219,
    tokenizer: Any | None = None,
    page_size: int = 16,
    chars_per_token_est: float = 4.0,
) -> list[RetrievalProbeV80]:
    """Generate deterministic multi-depth, two-sided-decoy complete-answer passkey probes (`B14`, `B16`, `B22`,
    `R3-09`).

    When `tokenizer` is provided (always used in live runs!), builds prompts strictly in **exact
    token counts**:
      - Guarantees `len(prompt_ids) <= context_length` with ZERO truncation of `Question:` or needle!
      - Uses proportional two-sided placement (`decoy_placement_policy="proportional_two_sided"`):
        places `n_before = clamp(round(depth * nd), 1, nd - 1)` confusable decoys strictly BEFORE
        the target needle and `n_after = nd - n_before` strictly AFTER the target needle whenever
        `nd >= 2` (guaranteeing distractors on BOTH sides at every depth including `0.05` & `0.95`
        while preserving all requested depth strata without middle collapse; for `nd == 1`, places
        the single decoy on the larger side).
      - Computes exact `needle_token_span`, `depth_actual`, and `page_crossing` on final token IDs!
    """
    seed_i = _validate_seed_strict(seed, "seed")
    tpc = _validate_int_strict(trials_per_cell, "trials_per_cell", min_val=1, max_val=10000)
    p_sz = _validate_int_strict(page_size, "page_size", min_val=2, max_val=_MAX_SAFE_INT_CFG)
    if len(context_lengths) == 0 or len(depths) == 0 or len(decoy_counts) == 0:
        raise ValueError("context_lengths, depths, and decoy_counts must all be nonempty (`B14`)")

    probes: list[RetrievalProbeV80] = []
    probe_counter = 0
    for ctx_len in context_lengths:
        ctx_i = _validate_int_strict(ctx_len, "context_length", min_val=128, max_val=_MAX_SAFE_INT_CFG)
        for depth_raw in depths:
            if (
                isinstance(depth_raw, bool)
                or not isinstance(depth_raw, (int, float))
                or not math.isfinite(float(depth_raw))
            ):
                raise ValueError(f"depth must be finite float in (0, 1), got {depth_raw!r}")
            depth = float(depth_raw)
            if not (0.0 < depth < 1.0):
                raise ValueError(f"depth must be strictly in (0, 1), got {depth}")
            for n_dec in decoy_counts:
                nd = _validate_int_strict(n_dec, "num_decoys", min_val=0, max_val=_MAX_UNIQUE_DECOYS_V80)
                for trial in range(tpc):
                    probe_counter += 1
                    cell_seed = (
                        seed_i
                        ^ (ctx_i * 1000003)
                        ^ (int(round(depth * 1_000_000)) * 9176)
                        ^ (nd * 31337)
                        ^ (trial * 7919)
                    ) & _MAX_SEED_INT
                    rng = random.Random(cell_seed)
                    tgt_id, tgt_ans, decoy_pairs = _sample_unique_vault_records(rng, nd)
                    n_digits = len(tgt_ans)
                    tgt_stmt = f"RECORD: The secret passkey for vault {tgt_id} is {tgt_ans}."
                    dec_stmts = [f"RECORD: The secret passkey for vault {did} is {dans}." for did, dans in decoy_pairs]
                    query_suffix = (
                        f"\nQuestion: What is the exact {n_digits}-digit secret passkey for vault {tgt_id}?\n"
                        f"Answer (reply with ONLY the {n_digits}-digit passkey followed by a period):"
                    )
                    # Proportional two-sided decoy split preserves all 5 requested depth strata
                    # `[5%, 25%, 50%, 75%, 95%]` while ALWAYS keeping at least 1 decoy on BOTH sides
                    # whenever `nd >= 2` (`B22`, `R2-08`, `R3-09`)!
                    if nd >= 2:
                        n_before = max(1, min(nd - 1, int(round(depth * float(nd)))))
                    elif nd == 1:
                        n_before = 1 if depth >= 0.5 else 0
                    else:
                        n_before = 0
                    n_after = nd - n_before
                    dec_before = dec_stmts[:n_before]
                    dec_after = dec_stmts[n_before:]

                    if tokenizer is not None:

                        def _tok_ids(txt: str) -> list[int]:
                            out_e = tokenizer(txt, add_special_tokens=False)
                            return [int(x) for x in out_e["input_ids"]]

                        q_ids = _tok_ids(query_suffix)
                        tgt_ids = _tok_ids(" " + tgt_stmt + " ")
                        dec_b_ids = [_tok_ids(" " + s + " ") for s in dec_before]
                        dec_a_ids = [_tok_ids(" " + s + " ") for s in dec_after]
                        filler_pool = [_tok_ids(" " + s) for s in _FILLER_SENTENCES_V80]

                        fixed_cost = (
                            len(q_ids) + len(tgt_ids) + sum(len(x) for x in dec_b_ids) + sum(len(x) for x in dec_a_ids)
                        )
                        if fixed_cost > ctx_i:
                            raise ValueError(
                                f"context_length={ctx_i} too small for {nd} decoys + needle + question "
                                f"(requires {fixed_cost} tokens; refusing silent Question truncation `B22`!)"
                            )
                        rem_filler = ctx_i - fixed_cost
                        target_body_budget = ctx_i - len(q_ids)
                        # Allocate filler tokens before vs after target to hit requested `depth` cleanly
                        dec_b_tot = sum(len(x) for x in dec_b_ids)
                        desired_before_start = int(round(depth * float(max(1, target_body_budget - len(tgt_ids)))))
                        filler_before_toks = max(0, min(rem_filler, desired_before_start - dec_b_tot))
                        filler_after_toks = rem_filler - filler_before_toks

                        def _build_half_tokens(
                            dec_list: list[list[int]],
                            fill_budget: int,
                            pool: list[list[int]] = filler_pool,
                            local_rng: random.Random = rng,
                        ) -> list[int]:
                            # Interleave decoys evenly across filler segments
                            n_segs = len(dec_list) + 1
                            base_seg = fill_budget // n_segs
                            extra_seg = fill_budget % n_segs
                            buf: list[int] = []
                            for si in range(n_segs):
                                seg_b = base_seg + (1 if si < extra_seg else 0)
                                taken = 0
                                while taken < seg_b:
                                    f_toks = pool[local_rng.randrange(len(pool))]
                                    take_n = min(len(f_toks), seg_b - taken)
                                    buf.extend(f_toks[:take_n])
                                    taken += take_n
                                if si < len(dec_list):
                                    buf.extend(dec_list[si])
                            return buf

                        left_ids = _build_half_tokens(dec_b_ids, filler_before_toks)
                        needle_start = len(left_ids)
                        needle_end = needle_start + len(tgt_ids)
                        right_ids = _build_half_tokens(dec_a_ids, filler_after_toks)
                        all_ids = left_ids + tgt_ids + right_ids + q_ids
                        if len(all_ids) != ctx_i:
                            raise AssertionError(f"Token-exact prompt length {len(all_ids)} != {ctx_i}")
                        prompt_text = tokenizer.decode(all_ids, skip_special_tokens=False)
                        depth_actual = float(needle_start) / float(max(1, len(all_ids) - len(q_ids)))
                        page_crossing = (needle_start // p_sz) != (max(needle_start, needle_end - 1) // p_sz)
                        prompt_ids_tup: tuple[int, ...] | None = tuple(all_ids)
                        span_tup: tuple[int, int] | None = (needle_start, needle_end)
                        sha_src = json.dumps(all_ids, separators=(",", ":")).encode("utf-8")
                    else:
                        target_chars = int(ctx_i * chars_per_token_est)
                        fixed_chars = len(query_suffix) + len(tgt_stmt) + sum(len(s) + 1 for s in dec_stmts)
                        body_budget = max(0, target_chars - fixed_chars)
                        before_chars = int(round(depth * body_budget))
                        after_chars = body_budget - before_chars

                        def _build_half_text(
                            dec_list: list[str], char_budget: int, local_rng: random.Random = rng
                        ) -> str:
                            n_segs = len(dec_list) + 1
                            base_c = char_budget // n_segs
                            parts: list[str] = []
                            for si in range(n_segs):
                                cur = 0
                                while cur < base_c:
                                    s = _FILLER_SENTENCES_V80[local_rng.randrange(len(_FILLER_SENTENCES_V80))]
                                    parts.append(s)
                                    cur += len(s) + 1
                                if si < len(dec_list):
                                    parts.append(dec_list[si])
                            return " ".join(parts)

                        left_txt = _build_half_text(dec_before, before_chars)
                        right_txt = _build_half_text(dec_after, after_chars)
                        body_txt = " ".join(p for p in (left_txt, tgt_stmt, right_txt) if p)
                        prompt_text = body_txt + query_suffix
                        tgt_pos_c = len(left_txt) + (1 if left_txt else 0)
                        depth_actual = float(tgt_pos_c) / float(max(1, len(body_txt)))
                        prompt_ids_tup = None
                        span_tup = None
                        page_crossing = None
                        sha_src = prompt_text.encode("utf-8")

                    # Collision-free probe_id (`B16`: full 6-decimal depth + sequential counter!)
                    pid = f"p{probe_counter:05d}_L{ctx_i}_d{int(round(depth * 1_000_000)):06d}_dec{nd}_t{trial}"
                    probes.append(
                        RetrievalProbeV80(
                            probe_id=pid,
                            context_length=ctx_i,
                            depth_target=depth,
                            depth_actual=depth_actual,
                            num_decoys=nd,
                            decoys_before_target=n_before,
                            decoys_after_target=n_after,
                            seed=cell_seed,
                            prompt_text=prompt_text,
                            prompt_token_ids=prompt_ids_tup,
                            needle_token_span=span_tup,
                            page_crossing=page_crossing,
                            target_vault_id=tgt_id,
                            expected_answer=tgt_ans,
                            prompt_sha256=hashlib.sha256(sha_src).hexdigest(),
                            decoy_placement_policy="proportional_two_sided",
                        )
                    )
    return probes


def score_complete_answer_v80(
    generated_text: str,
    expected_answer: str,
    *,
    generated_token_ids: Sequence[int] | None = None,
    expected_first_token_id: int | None = None,
    require_period_delimiter: bool = True,
) -> tuple[bool, bool]:
    """Strict complete-answer & token-ID first-token scorer (`B23`).

    - Rejects trailing extra answers/text (`123456. WRONG`, `123456 888888`, `123456/777`, `1234567`).
    - When `require_period_delimiter=True`, requires the exact answer followed by `.` (and optional
      trailing whitespace/newline only — ZERO non-whitespace tokens after the delimiter!).
    - When `generated_token_ids` and `expected_first_token_id` are supplied, scores
      `first_token_exact` strictly on tokenizer token IDs!
    """
    stripped = generated_text.strip()
    if require_period_delimiter:
        complete_ok = stripped == f"{expected_answer}."
    else:
        complete_ok = (stripped == expected_answer) or (stripped == f"{expected_answer}.")

    if generated_token_ids is not None and expected_first_token_id is not None:
        first_ok = len(generated_token_ids) > 0 and int(generated_token_ids[0]) == int(expected_first_token_id)
    else:
        first_ok = len(stripped) > 0 and len(expected_answer) > 0 and stripped[0] == expected_answer[0]
    return complete_ok, first_ok
