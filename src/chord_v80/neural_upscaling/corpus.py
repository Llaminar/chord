# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Locked 3-way disjoint evaluation panels, split-isolated World Controls & synthetic corpora (§10)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from chord_v80.neural_upscaling.stats_and_gates import (
    compute_equal_problem_stratum_weights_v80,
    compute_equal_stratum_weights_v80,
)
from chord_v80.neural_upscaling.synthetic_model import (
    _build_ac_v80,
    _kmp_match_starts_v80,
    _scan_ac_v80,
    build_synthetic_upscaling_batches_v80,
)

__all__ = [
    "LOCKED_FINAL_PANEL_QUOTAS_V80",
    "STRATUM_NAMES_V80",
    "WORLD_CONDITIONS_V80",
    "PairedWorldGroupV80",
    "UpscalingItemV80",
    "build_locked_disjoint_splits_v80",
    "build_locked_disjoint_splits_with_world_facts_v80",
    "build_randomized_world_controls_v80",
    "build_synthetic_upscaling_batches_v80",
    "compute_equal_problem_stratum_weights_v80",
    "compute_equal_stratum_weights_v80",
    "normalize_question_fingerprint_v80",
]

STRATUM_NAMES_V80: tuple[str, ...] = ("reasoning", "code", "scaffold", "world")
WORLD_CONDITIONS_V80: tuple[str, ...] = ("closed_book", "relevant_fact", "unrelated_fact", "nonce_extract")

LOCKED_FINAL_PANEL_QUOTAS_V80: dict[str, dict[str, int]] = {
    "reasoning": {"gsm8k": 200, "math500": 200},
    "code": {"humaneval": 164, "mbpp": 200},
    "scaffold": {"ifeval": 541, "squad": 200},
    "world": {"factual_groups": 256, "prompts_per_group": 4},
}

_NONCE_SYLLABLES_A: tuple[str, ...] = tuple("zav qor vel kex miv tor bel nux syr dak fom gal hir jol kiv lor".split())
_NONCE_SYLLABLES_B: tuple[str, ...] = tuple("en al or is um ar ek on ix ul as et in op av ir".split())


@dataclass(frozen=True)
class UpscalingItemV80:
    """Single contamination-checked prompt item belonging to one stratum and group."""

    item_id: str
    group_id: str
    stratum: str
    dataset: str
    prompt: str
    reference_answer: str
    condition: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedWorldGroupV80:
    """4-way paired world-knowledge group with randomized non-index-linked nonce control (§10)."""

    group_id: str
    entity: str
    attribute: str
    true_value: str
    distractor_entity: str
    distractor_value: str
    nonce_entity: str
    nonce_value: str
    items: tuple[UpscalingItemV80, UpscalingItemV80, UpscalingItemV80, UpscalingItemV80]


def _canonicalize_text_v80(text: str) -> str:
    """Apply NFKD normalization & strip invisible format/combining chars (Cf, Mn, Me; keep Cc boundaries, R14-06!)."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) not in ("Cf", "Mn", "Me")
    )


def _normalize_tokens_v80(text: str) -> str:
    """Return canonical NFKD + invisible-stripped Unicode alphanumeric token string (R6-09/R9-08)."""
    return " ".join("".join(c if c.isalnum() else " " for c in _canonicalize_text_v80(text).casefold()).split())


def normalize_question_fingerprint_v80(text: str) -> str:
    """Canonical NFKC + zero-width-stripped SHA-256 fingerprint for deduplication (R6-09)."""
    return hashlib.sha256(_normalize_tokens_v80(text).encode("utf-8")).hexdigest()


def _deterministic_rank_key(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}::{key}".encode()).hexdigest()


def _generate_permuted_nonce_pool(n_needed: int, seed: str) -> list[str]:
    """Generate distinct synthetic nonce tokens ordered by seeded SHA-256 permutation (no index leak)."""
    na, nb = len(_NONCE_SYLLABLES_A), len(_NONCE_SYLLABLES_B)
    raw_pool = [
        f"{_NONCE_SYLLABLES_A[i % na]}{_NONCE_SYLLABLES_B[(i // na) % nb]}"
        + (_NONCE_SYLLABLES_A[(i // 256 + 7) % na] if i >= 256 else "")
        for i in range(max(n_needed * 2, 32))
    ]
    return sorted(raw_pool, key=lambda t: _deterministic_rank_key(seed, t))[:n_needed]


def _deduplicate_facts_v80(facts: Sequence[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Deduplicate by normalized ``(entity, attribute)`` so conflicting values never become self-distractors."""
    out, seen = [], set()
    for ent, attr, val in facts:
        e_s, a_s, v_s = str(ent).strip(), str(attr).strip(), str(val).strip()
        if not e_s or not a_s or not v_s:
            raise ValueError("World fact entity, attribute, and value must be non-empty")
        if (fp := normalize_question_fingerprint_v80(f"{e_s} ||| {a_s}")) not in seen:
            seen.add(fp)
            out.append((e_s, a_s, v_s))
    return out


def build_randomized_world_controls_v80(
    facts: Sequence[tuple[str, str, str]], *, seed: str = "chord_v80_upscaling_world_seed"
) -> list[PairedWorldGroupV80]:
    """Expand distinct ``(entity, attribute, value)`` tuples into 4-way paired world controls (§10)."""
    dedup = _deduplicate_facts_v80(facts)
    if (n_facts := len(dedup)) < 2:
        raise ValueError(f"Need at least 2 distinct normalized facts to build distractors, got {n_facts}")
    nonce_entities = _generate_permuted_nonce_pool(n_facts, f"{seed}::nonce_entity")
    nonce_values = _generate_permuted_nonce_pool(n_facts, f"{seed}::nonce_value")
    order = sorted(range(n_facts), key=lambda i: _deterministic_rank_key(f"{seed}::distractor", str(i)))
    donor_map = {src_i: order[(pos + 1) % n_facts] for pos, src_i in enumerate(order)}

    def _w(gid_s: str, cond: str, prompt_s: str, ans_s: str) -> UpscalingItemV80:
        return UpscalingItemV80(f"{gid_s}::{cond}", gid_s, "world", "world_controls", prompt_s, ans_s, cond)

    groups: list[PairedWorldGroupV80] = []
    for idx, (ent, attr, val) in enumerate(dedup):
        d_ent, d_attr, d_val = dedup[donor_map[idx]]
        n_ent, n_val = f"Xyl-{nonce_entities[idx]}", f"Val-{nonce_values[idx]}"
        gid = f"world_grp_{normalize_question_fingerprint_v80(f'{ent}|{attr}|{val}')[:16]}"
        q_e = f"Question: What is the {attr} of {ent}?"
        p_r, p_u = (
            f"Context: The {attr} of {ent} is {val}. {q_e}",
            f"Context: The {d_attr} of {d_ent} is {d_val}. {q_e}",
        )
        p_n = f"Context: The {attr} of {n_ent} is {n_val}. Question: What is the {attr} of {n_ent}?"
        items4 = (
            _w(gid, "closed_book", f"{q_e} Answer concisely.", val),
            _w(gid, "relevant_fact", p_r, val),
            _w(gid, "unrelated_fact", p_u, val),
            _w(gid, "nonce_extract", p_n, n_val),
        )
        groups.append(PairedWorldGroupV80(gid, ent, attr, val, d_ent, d_val, n_ent, n_val, items4))
    return groups


def _hash_split_items_content_v80(items: Sequence[UpscalingItemV80]) -> str:
    """Compute injective JSON-encoded full-content SHA-256 (immune to tab/newline boundary collisions)."""
    recs = [[x.item_id, x.group_id, x.stratum, x.dataset, x.condition, x.prompt, x.reference_answer] for x in items]
    return hashlib.sha256(json.dumps(recs, ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()


_CONTEXT_CLAUSE_RE = re.compile(r"^[\s\x00-\x1f\x7f-\x9f]*context\s*:(.*?)question\s*:", re.IGNORECASE | re.DOTALL)
_CONTEXT_DELIM_RE = re.compile(r"context\s*:", re.IGNORECASE)
_QUESTION_DELIM_RE = re.compile(r"question\s*:", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?:[.!?]\s+|\.{2,}|[\u241e;:|\"\x00-\x1f\x7f-\x9f]+)")
_PROMPT_SEG_SPLIT_RE = re.compile(
    r"(?:context\s*:|question\s*:|[\u241e.!?;:,|\"'/\-&+\\~=<>*#@%^$\x00-\x1f\x7f-\x9f()\[\]{}]+)",
    re.IGNORECASE,
)
_CLAUSE_CONJ_V80 = frozenset(
    (
        "and or but yet so nor while whereas although though because since however then also plus "
        "where when if unless until before after which that therefore moreover furthermore meanwhile "
        "instead otherwise nevertheless nonetheless"
    ).split()
)
_PROPER_BRIDGE_V80 = frozenset("and of the de la le del van von al".split())
_CLAUSE_VERBS_V80 = frozenset("is are was were has have had can will".split())
_NON_PROPER_AFTER_BRIDGE_V80 = _CLAUSE_CONJ_V80 | frozenset(
    "the a an this that these those it he she they we you i there here now still".split()
)
_BOUNDARY_CATS = frozenset(("Po", "Pi", "Pf", "Ps", "Pe", "Pd", "Zl", "Zp", "Zs"))
_BOUNDARY_CATS_CF = _BOUNDARY_CATS | frozenset(("Cf",))


def _has_cf_v80(text: str) -> bool:
    return any(unicodedata.category(c) == "Cf" for c in text)


def _mark_unicode_punct_v80(text: str, *, split_cf: bool = False, keep_cf_mark: bool = False) -> str:
    """Mark non-ASCII boundary categories (incl. Zs; optional Cf split or \\u241f sentinel, R15-07/R16-02!)."""
    cats = _BOUNDARY_CATS_CF if split_cf else _BOUNDARY_CATS
    return "".join(
        " \u241e "
        if ord(c) > 127 and c != "\uff1a" and unicodedata.category(c) in cats
        else ("\u241f" if keep_cf_mark and ord(c) > 127 and unicodedata.category(c) == "Cf" else c)
        for c in text
    )


def _norm_seg_with_cf_v80(seg: str) -> tuple[str, list[int], list[bool], set[int]]:
    """Normalize segment to lowercase alnum tokens with Cf offsets, token casing & camel-Cf in O(N) (R16-02/R17-02!)."""
    buf, cfs, caps, camel_cf = [], [], [], set()
    need_sp, in_tok, prev_ld, saw_cf = False, False, False, False
    for raw_ch in seg:
        if raw_ch == "\u241f":
            if buf:
                cfs.append(len(buf))
                saw_cf = True
            continue
        if raw_ch.isalnum():
            if need_sp and buf:
                buf.append(" ")
                in_tok = False
            need_sp = False
            if saw_cf and in_tok and prev_ld and raw_ch.isupper():
                camel_cf.add(len(buf))
            if not in_tok:
                caps.append(raw_ch.isupper())
                in_tok = True
            saw_cf = False
            prev_ld = raw_ch.islower() or raw_ch.isdigit()
            buf.extend(raw_ch.casefold())
        else:
            need_sp, in_tok, saw_cf, prev_ld = True, False, False, False
    return "".join(buf), cfs, caps, camel_cf


def _extract_raw_world_context_v80(prompt: str, *, split_cf: bool = False, keep_cf_mark: bool = False) -> str | None:
    canon = _canonicalize_text_v80(_mark_unicode_punct_v80(prompt, split_cf=split_cf, keep_cf_mark=keep_cf_mark))
    has_mark = keep_cf_mark and "\u241f" in canon
    plain_idx = [i for i, ch in enumerate(canon) if ch != "\u241f"] if has_mark else []
    target = "".join(canon[i] for i in plain_idx) if has_mark else canon
    if len(_CONTEXT_DELIM_RE.findall(target)) != 1 or len(_QUESTION_DELIM_RE.findall(target)) != 1:
        return None
    match = _CONTEXT_CLAUSE_RE.match(target)
    if match is None or not match.group(1).strip():
        return None
    return canon[plain_idx[match.start(1)] : plain_idx[match.end(1) - 1] + 1] if has_mark else match.group(1)


def _scan_fact_templates_v80(toks: list[str], n_ans: int, ans_starts: set[int]) -> list[str]:
    """Strict O(N) non-backtracking token-index scanner extracting ALL non-overlapping matches (R15-08!)."""
    n_toks, found, last_the, best_the, best_of, min_next = len(toks), [], -1, -1, -1, 0
    for i, tok in enumerate(toks):
        if i < min_next:
            continue
        if tok == "the":
            last_the = i
        elif tok == "of" and last_the >= 0 and i > last_the + 1:
            best_the, best_of = last_the, i
        elif tok == "is" and best_the >= 0 and i > best_of + 1:
            if n_ans > 0:
                if (i + 1) in ans_starts:
                    found.append(" ".join(toks[best_the : i + 1 + n_ans]))
                    min_next, last_the, best_the, best_of = i + 1 + n_ans, -1, -1, -1
            elif i + 1 < n_toks:
                found.append(" ".join(toks[best_the : i + 2]))
                min_next, last_the, best_the, best_of = i + 2, -1, -1, -1
    return found


def _extract_atomic_world_facts_v80(raw_clause: str, clause_norm: str, reference_answer: str) -> set[str]:
    """Extract full clause, full-answer templates & non-template anchored spans in strict O(N) time (R14-09!)."""
    out: set[str] = {clause_norm}
    ans_toks = _normalize_tokens_v80(reference_answer).split()
    n_ans = len(ans_toks)
    candidates = [clause_norm] + [
        sn for s in _SENT_SPLIT_RE.split(raw_clause) if (sn := _normalize_tokens_v80(s)) and sn != clause_norm
    ]
    for s_norm in candidates:
        toks = s_norm.split()
        if n_ans > 0:
            starts = _kmp_match_starts_v80(toks, ans_toks) if len(toks) >= 3 else []
            if starts:
                if matched := _scan_fact_templates_v80(toks, n_ans, set(starts)):
                    out.update(matched)
                else:
                    out.add(s_norm)
                    next_pos = 2
                    for pos in starts:
                        if pos >= next_pos:
                            out.add(" ".join(toks[pos - (3 if pos >= 3 else 2) : pos + n_ans]))
                            next_pos = pos + n_ans
        else:
            out.update(_scan_fact_templates_v80(toks, 0, set()))
    return out


def _extract_mixed_cf_world_facts_v80(raw_cf_marked: str, reference_answer: str) -> set[str]:
    """Extract eval world facts mixing intra-word Cf and bare Cf boundaries in O(N + M) (R17-02!)."""
    out: set[str] = set()
    ans_norm = _normalize_tokens_v80(reference_answer)
    n_ans_c = len(ans_norm)
    for raw_seg in [raw_cf_marked, *_SENT_SPLIT_RE.split(raw_cf_marked)]:
        text, cf_list, _, camel_cf = _norm_seg_with_cf_v80(raw_seg)
        if not text or not cf_list:
            continue
        cf_set, n_t = set(cf_list), len(text)
        split_pts: set[int] = set(camel_cf)
        if n_ans_c > 0:
            for a0 in _kmp_match_starts_v80(text, ans_norm):
                a1 = a0 + n_ans_c
                l_ok = a0 == 0 or text[a0 - 1] == " " or a0 in cf_set
                r_ok = a1 == n_t or text[a1] == " " or a1 in cf_set
                if l_ok and r_ok:
                    if a0 in cf_set:
                        split_pts.add(a0)
                    if a1 in cf_set:
                        split_pts.add(a1)
        for c in cf_set:
            if text.startswith("the", c) and (c + 3 == n_t or text[c + 3] == " " or (c + 3) in cf_set):
                split_pts.add(c)
                if (c + 3) in cf_set:
                    split_pts.add(c + 3)
        if split_pts:
            chunks, prev = [], 0
            for p in sorted(p for p in split_pts if 0 < p < n_t):
                chunks.append(text[prev:p])
                prev = p
            chunks.append(text[prev:])
            if rebuilt := " ".join(" ".join(chunks).split()):
                out.update(_extract_atomic_world_facts_v80(rebuilt, rebuilt, reference_answer))
    return out


def _prompt_boundary_index_v80(text: str, *, split_cf: bool = False) -> tuple[str, set[int], set[int]]:
    """Build O(L) segment, casing-aware prose-transition & Cf-sentinel boundary index (R16-01/02, R17-03/04!)."""
    canon = _canonicalize_text_v80(_mark_unicode_punct_v80(text, split_cf=split_cf, keep_cf_mark=not split_cf))
    parts, caps, end_offs, cf_offs, pos = [], [], set(), set(), 0
    for seg in _PROMPT_SEG_SPLIT_RE.split(canon):
        part, seg_cf, seg_caps, _ = _norm_seg_with_cf_v80(seg)
        if part:
            start = pos + (1 if parts else 0)
            cf_offs.update(start + off for off in seg_cf)
            parts.append(part)
            caps.extend(seg_caps)
            pos = start + len(part)
            end_offs.add(pos)
    end_offs.update(cf_offs)
    full_j = " ".join(parts)
    toks = full_j.split(" ") if full_j else []
    n_t, t_pos = len(toks), 0
    for i, tok in enumerate(toks):
        if i > 0 and (not caps[i] or tok in _CLAUSE_CONJ_V80):
            is_bridge = (
                tok in _PROPER_BRIDGE_V80
                and caps[i - 1]
                and i + 1 < n_t
                and caps[i + 1]
                and toks[i + 1] not in _NON_PROPER_AFTER_BRIDGE_V80
                and not (i + 2 < n_t and toks[i + 2] in _CLAUSE_VERBS_V80)
            )
            if not is_bridge:
                end_offs.add(t_pos - 1)
        t_pos += len(tok) + 1
    return full_j, end_offs, cf_offs


def _extract_world_context_clause_v80(prompt: str) -> str | None:
    """Extract normalized SHA-256 of ``Context : ...`` clause prior to ``Question :`` (R5-08/R7-09)."""
    raw = _extract_raw_world_context_v80(prompt)
    return (
        hashlib.sha256(n.encode("utf-8")).hexdigest() if raw is not None and (n := _normalize_tokens_v80(raw)) else None
    )


def _verify_split_disjointness_v80(splits: dict[str, list[UpscalingItemV80]], group_sets: dict[str, set[str]]) -> bool:
    """Verify group, normalized prompt content, AND symmetric embedded cross-split world-fact disjointness (R7-09)."""
    p_sets = {s: {normalize_question_fingerprint_v80(it.prompt) for it in v} for s, v in splits.items()}
    pairs = (("calibration", "validation"), ("calibration", "evaluation"), ("validation", "evaluation"))
    g_disj = all(group_sets[a].isdisjoint(group_sets[b]) for a, b in pairs)
    p_disj = all(p_sets[a].isdisjoint(p_sets[b]) for a, b in pairs)
    own_world_facts, distractor_facts = {s: set() for s in splits}, {s: set() for s in splits}
    world_leak = False
    for s_name, s_items in splits.items():
        for it in s_items:
            if it.stratum != "world" or it.condition not in ("relevant_fact", "unrelated_fact"):
                continue
            raw_clause = _extract_raw_world_context_v80(it.prompt)
            clause_norm = _normalize_tokens_v80(raw_clause) if raw_clause is not None else ""
            if raw_clause is None or not clause_norm:
                world_leak = True
                continue
            if it.condition == "relevant_fact":
                own_world_facts[s_name].update(
                    _extract_atomic_world_facts_v80(raw_clause, clause_norm, it.reference_answer)
                )
                if _has_cf_v80(it.prompt):
                    raw_cf = _extract_raw_world_context_v80(it.prompt, split_cf=True)
                    if raw_cf is not None and (cf_n := _normalize_tokens_v80(raw_cf)):
                        own_world_facts[s_name].update(
                            _extract_atomic_world_facts_v80(raw_cf, cf_n, it.reference_answer)
                        )
                    raw_cf_m = _extract_raw_world_context_v80(it.prompt, keep_cf_mark=True)
                    if raw_cf_m is not None:
                        own_world_facts[s_name].update(_extract_mixed_cf_world_facts_v80(raw_cf_m, it.reference_answer))
            else:
                distractor_facts[s_name].add(clause_norm)
    for s_name, d_clauses in distractor_facts.items():
        other_facts = set().union(*(o for k, o in own_world_facts.items() if k != s_name))
        if not d_clauses.isdisjoint(other_facts):
            world_leak = True
        if other_facts and not world_leak:
            ac = _build_ac_v80(other_facts)
            for it in splits[s_name]:
                scan_txt = f"{it.prompt}\n{it.reference_answer}" if it.reference_answer else it.prompt
                views = (False, True) if _has_cf_v80(scan_txt) else (False,)
                if any(_scan_ac_v80(ac, *_prompt_boundary_index_v80(scan_txt, split_cf=scf)) for scf in views):
                    world_leak = True
                    break
    return bool(g_disj and p_disj and (not world_leak))


_LOCKED_DATASET_STRATUM_V80 = {d: s for s in STRATUM_NAMES_V80[:3] for d in LOCKED_FINAL_PANEL_QUOTAS_V80[s]}


def _check_locked_panel_quotas_v80(eval_items: Sequence[UpscalingItemV80]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    world_group_conds: dict[str, set[str]] = {}
    for it in eval_items:
        req_st = _LOCKED_DATASET_STRATUM_V80.get(it.dataset)
        if req_st is None or it.stratum == req_st:
            counts[it.dataset] = counts.get(it.dataset, 0) + 1
        if it.stratum == "world" and it.condition in WORLD_CONDITIONS_V80:
            world_group_conds.setdefault(it.group_id, set()).add(it.condition)
    req_conds = set(WORLD_CONDITIONS_V80)
    complete_wg = sum(1 for conds in world_group_conds.values() if req_conds.issubset(conds))
    missing = [
        f"{ds}:{counts.get(ds, 0)}/{req}"
        for st in STRATUM_NAMES_V80[:3]
        for ds, req in LOCKED_FINAL_PANEL_QUOTAS_V80[st].items()
        if counts.get(ds, 0) < req
    ]
    if complete_wg < 256:
        missing.append(f"world_groups:{complete_wg}/256")
    return {
        "satisfied": not missing,
        "dataset_counts": counts,
        "complete_world_groups": complete_wg,
        "missing": missing,
    }


def build_locked_disjoint_splits_with_world_facts_v80(
    items: Sequence[UpscalingItemV80],
    world_facts: Sequence[tuple[str, str, str]],
    *,
    n_cal_groups_per_stratum: int,
    n_val_groups_per_stratum: int,
    n_eval_groups_per_stratum: int,
    seed: str = "chord_v80_neural_upscaling_split_seed",
    enforce_locked_quotas: bool = False,
) -> dict[str, Any]:
    """Partition non-world items AND world facts BEFORE generating per-split world distractors (0 leak!)."""
    if n_cal_groups_per_stratum <= 0 or n_val_groups_per_stratum <= 0 or n_eval_groups_per_stratum <= 0:
        raise ValueError("All split group counts per stratum must be positive")
    if world_facts and min(n_cal_groups_per_stratum, n_val_groups_per_stratum, n_eval_groups_per_stratum) < 2:
        raise ValueError("Each split needs >= 2 world facts for strictly in-split distractor derangements")

    dedup_facts = _deduplicate_facts_v80(world_facts) if world_facts else []
    nc, nv, need = (
        n_cal_groups_per_stratum,
        n_val_groups_per_stratum,
        n_cal_groups_per_stratum + n_val_groups_per_stratum + n_eval_groups_per_stratum,
    )
    split_names = ("calibration", "validation", "evaluation")
    splits: dict[str, list[UpscalingItemV80]] = {k: [] for k in split_names}
    group_sets: dict[str, set[str]] = {k: set() for k in split_names}

    if dedup_facts:
        if len(dedup_facts) < need:
            raise ValueError(f"Only {len(dedup_facts)} distinct world facts, need {need}")
        ranked_f = sorted(dedup_facts, key=lambda f: _deterministic_rank_key(seed, f"world_fact::{f[0]}|{f[1]}|{f[2]}"))
        for s_name, f_slice in zip(
            split_names, (ranked_f[:nc], ranked_f[nc : nc + nv], ranked_f[nc + nv : need]), strict=True
        ):
            for grp in build_randomized_world_controls_v80(f_slice, seed=f"{seed}::{s_name}"):
                group_sets[s_name].add(grp.group_id)
                splits[s_name].extend(grp.items)

    strata_from_items = STRATUM_NAMES_V80[:-1] if dedup_facts else STRATUM_NAMES_V80
    by_stratum_group: dict[str, dict[str, list[UpscalingItemV80]]] = {s: {} for s in STRATUM_NAMES_V80}
    seen_content_fps: set[str] = set()
    for it in items:
        if it.stratum not in by_stratum_group:
            raise ValueError(f"Unknown stratum {it.stratum!r}; expected one of {STRATUM_NAMES_V80}")
        # Deduplicate strictly on normalized prompt + answer content (NEVER group_id!)
        if (fp := normalize_question_fingerprint_v80(f"{it.prompt} ||| {it.reference_answer}")) in seen_content_fps:
            continue
        seen_content_fps.add(fp)
        by_stratum_group[it.stratum].setdefault(it.group_id, []).append(it)

    for stratum in strata_from_items:
        gmap = by_stratum_group[stratum]
        gids = sorted(gmap.keys(), key=lambda g: _deterministic_rank_key(seed, f"{stratum}::{g}"))
        if len(gids) < need:
            raise ValueError(
                f"Stratum {stratum!r} has only {len(gids)} distinct groups, need {need} "
                f"(cal={nc}, val={nv}, eval={n_eval_groups_per_stratum})"
            )
        for s_name, chosen in zip(split_names, (gids[:nc], gids[nc : nc + nv], gids[nc + nv : need]), strict=True):
            for gid in chosen:
                group_sets[s_name].add(gid)
                splits[s_name].extend(gmap[gid])

    disjoint_ok = _verify_split_disjointness_v80(splits, group_sets)
    quota_rep = _check_locked_panel_quotas_v80(splits["evaluation"])
    if enforce_locked_quotas and not quota_rep["satisfied"]:
        raise ValueError(f"Locked panel quotas unsatisfied: {quota_rep['missing']}")
    return {
        "splits": splits,
        "disjoint_ok": disjoint_ok,
        "group_counts": {k: len(v) for k, v in group_sets.items()},
        "item_counts": {k: len(v) for k, v in splits.items()},
        "split_sha256": {k: _hash_split_items_content_v80(v) for k, v in splits.items()},
        "locked_quota_check": quota_rep,
        "seed": seed,
    }


def build_locked_disjoint_splits_v80(
    items: Sequence[UpscalingItemV80],
    *,
    n_cal_groups_per_stratum: int,
    n_val_groups_per_stratum: int,
    n_eval_groups_per_stratum: int,
    seed: str = "chord_v80_neural_upscaling_split_seed",
    enforce_locked_quotas: bool = False,
) -> dict[str, Any]:
    """Deterministically partition items into strictly content-disjoint calibration/validation/eval splits."""
    return build_locked_disjoint_splits_with_world_facts_v80(
        items,
        (),
        n_cal_groups_per_stratum=n_cal_groups_per_stratum,
        n_val_groups_per_stratum=n_val_groups_per_stratum,
        n_eval_groups_per_stratum=n_eval_groups_per_stratum,
        seed=seed,
        enforce_locked_quotas=enforce_locked_quotas,
    )
