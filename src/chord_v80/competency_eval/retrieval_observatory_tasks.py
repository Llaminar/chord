# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""5-regime high-entropy real-prose RULER/Doc-QA probe builders (2K -> 128K+, exact token spans, #2749)."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from chord_v80.competency_eval.long_context_tasks import (
    NIAH_DEPTH_GRID_V80,
    MultiDocQaSourceV80,
    _encode_no_special_v80,
    default_multidoc_qa_sources_v80,
)

__all__ = [
    "OBSERVATORY_REGIMES_V80",
    "ObservatoryProbeItemV80",
    "build_observatory_suite_v80",
    "load_high_entropy_haystack_corpus_v80",
]

OBSERVATORY_REGIMES_V80: tuple[str, ...] = (
    "s_niah",
    "mk_niah",
    "decoy_niah",
    "multi_hop_vt",
    "closed_cell_agg",
)

_AGG_MARKERS: tuple[str, ...] = ("CODE_QUARTZ", "CODE_BASALT", "CODE_COBALT", "CODE_JASPER", "CODE_ONYX")

_PROSE_DOMAINS: tuple[tuple[str, str, str], ...] = (
    ("spectral interferometry", "calibrates sub-arcsecond phase baselines across", "arid high-altitude radio arrays"),
    ("distributed consensus", "reconciles raft term commitments without stalling", "cross-region quorum replicas"),
    ("enzymatic kinetics", "modulates allosteric binding curves inside", "low-pH mitochondrial membranes"),
    ("compiler vectorization", "eliminates redundant loop-carried aliasing across", "heterogeneous SIMD pipelines"),
    ("bathymetric sonar", "reconstructs abyssal trench topography beneath", "subpolar thermocline currents"),
    ("maritime admiralty law", "allocates salvage liability clauses between", "chartered bulk-carrier syndicates"),
    ("seismic tomography", "inverts mantle shear-wave travel residuals through", "convergent subduction slabs"),
    ("sovereign bond clearing", "reconciles intraday collateral haircuts across", "multi-currency settlement vaults"),
)
_PROSE_METHODS: tuple[str, ...] = (
    "adaptive Krylov preconditioning",
    "piecewise Chebyshev interpolation",
    "stratified Monte Carlo resampling",
    "bounded-lag sliding checksums",
    "canonical Kalman innovation gating",
    "incremental B-tree compaction",
    "zero-copy ring-buffer batching",
    "deterministic Merkle audit logs",
)
_CODE_VERBS: tuple[str, ...] = ("reconcile", "partition", "aggregate", "verify", "dispatch", "compact", "encode")
_CODE_NOUNS: tuple[str, ...] = ("ledger", "shard", "manifest", "window", "frame", "bucket", "cursor", "envelope")
_LOG_SERVICES: tuple[str, ...] = ("ingest-gw", "kv-router", "tx-arbiter", "compactor", "telemetry-hub", "auth-edge")
_LOG_REGIONS: tuple[str, ...] = ("us-west2", "eu-central1", "ap-northeast1", "us-east4", "eu-north1", "ap-south1")


@dataclass(frozen=True)
class ObservatoryProbeItemV80:
    """Exact-length retrieval observatory probe item with token-level needle/decoy ground-truth spans."""

    item_id: str
    regime: str
    sub_task: str
    context_len: int
    prompt: str
    prompt_token_ids: tuple[int, ...]
    expected_answers: tuple[str, ...]
    decoy_answers: tuple[str, ...] = ()
    depths: tuple[float, ...] = ()
    needle_token_spans: tuple[tuple[int, int], ...] = ()
    decoy_token_spans: tuple[tuple[int, int], ...] = ()


def _generate_high_entropy_segments_v80(n_segments: int, *, seed: int) -> list[str]:
    """Generate high-entropy multi-domain prose/code/log/ledger segments (ZERO repetitive filler!)."""
    rng = random.Random(int(seed))
    out: list[str] = []
    for i in range(max(1, int(n_segments))):
        kind = i % 4
        if kind == 0:
            topic, verb, obj = _PROSE_DOMAINS[(i // 4 + rng.randrange(len(_PROSE_DOMAINS))) % len(_PROSE_DOMAINS)]
            method = _PROSE_METHODS[rng.randrange(len(_PROSE_METHODS))]
            yr = 1978 + (i * 7 + rng.randrange(41)) % 48
            err = f"{0.015 + rng.random() * 0.42:.3f}"
            sec = f"Section {1 + (i % 19)}.{1 + rng.randrange(12)}"
            out.append(
                f"[{sec}, {yr}] Empirical study of {topic} demonstrates that {method} {verb} {obj}, "
                f"reducing residual drift to {err} sigma under non-stationary load (cohort #{1000 + i * 13})."
            )
        elif kind == 1:
            fn_nm = f"{_CODE_VERBS[rng.randrange(len(_CODE_VERBS))]}_{_CODE_NOUNS[rng.randrange(len(_CODE_NOUNS))]}"
            lim = 16 + rng.randrange(240)
            stride = 1 + rng.randrange(7)
            bias = f"{0.1 + rng.random() * 2.5:.2f}"
            out.append(
                f"def {fn_nm}_{i}(rows, cap={lim}, step={stride}):\n"
                f"    acc = [r for k, r in enumerate(rows[:cap]) if (k % step) == 0]\n"
                f"    return {{'count': len(acc), 'weight': round(len(acc) * {bias}, 4), 'epoch': {i + 101}}}"
            )
        elif kind == 2:
            svc = _LOG_SERVICES[rng.randrange(len(_LOG_SERVICES))]
            reg = _LOG_REGIONS[rng.randrange(len(_LOG_REGIONS))]
            p99 = f"{3.2 + rng.random() * 88.0:.1f}"
            trace = f"{rng.randrange(16**8):08x}"
            code = (200, 201, 206, 409, 429, 503)[rng.randrange(6)]
            out.append(
                f"2026-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}T{(i % 23):02d}:{(i * 5) % 60:02d}:{(i * 11) % 60:02d}Z "
                f"svc={svc} region={reg} status={code} p99_ms={p99} trace={trace} queue={rng.randrange(512)}"
            )
        else:
            code_id = f"DOC-{chr(65 + (i % 26))}{chr(65 + ((i // 3) % 26))}-{100 + (i * 17) % 899}"
            qtr = f"Q{(i % 4) + 1}-{2019 + (i % 7)}"
            delta = f"{-14.5 + rng.random() * 29.0:+.2f}%"
            units = 250 + rng.randrange(9750)
            out.append(
                f"Archival memo {code_id} ({qtr}): audited throughput shifted {delta} across {units} verified units "
                f"after re-indexing storage partition P{(i % 64) + 1} with deterministic checksum verification."
            )
    return out


def load_high_entropy_haystack_corpus_v80(
    *,
    texts: Sequence[str] | None = None,
    hf_dataset: str | None = None,
    hf_config: str | None = None,
    hf_split: str = "validation",
    min_segments: int = 256,
    seed: int = 20260917,
) -> tuple[list[str], str]:
    """Load real prose/code/log corpus segments (caller-supplied, lazy HF dataset, or high-entropy fallback)."""
    if texts is not None:
        cleaned = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned:
            raise ValueError("Caller-supplied corpus texts must contain at least one non-empty string")
        return cleaned, "caller_supplied_corpus"
    if hf_dataset is not None:
        from datasets import load_dataset  # lazy import (zero top-level HF deps)

        ds = (
            load_dataset(hf_dataset, hf_config, split=hf_split)
            if hf_config
            else load_dataset(hf_dataset, split=hf_split)
        )
        segs: list[str] = []
        for row in ds:
            if not isinstance(row, Mapping):
                continue
            for col in ("text", "content", "article", "passage"):
                val = row.get(col)
                if isinstance(val, str) and len(val.strip()) >= 40:
                    segs.append(val.strip())
                    break
            if len(segs) >= max(256, int(min_segments)):
                break
        if segs:
            cfg_tag = hf_config if hf_config else "default"
            return segs, f"hf:{hf_dataset}/{cfg_tag}:{hf_split}"
    return _generate_high_entropy_segments_v80(max(256, int(min_segments)), seed=seed), (
        "deterministic_high_entropy_multidomain_v80"
    )


def _tokenize_haystack_pool_v80(
    tokenizer: Any,
    segments: Sequence[str],
    *,
    excluded_substrings: Sequence[str] = (),
) -> list[tuple[str, list[int]]]:
    bad = [str(s).strip().lower() for s in excluded_substrings if str(s).strip()]
    pool: list[tuple[str, list[int]]] = []
    for seg in segments:
        low = seg.lower()
        if any(b in low for b in bad):
            continue
        toks = _encode_no_special_v80(tokenizer, seg + "\n")
        if toks:
            pool.append((seg, toks))
    if not pool:
        raise ValueError("All haystack segments were filtered out by excluded_substrings")
    return pool


def _pack_exact_context_with_spans_v80(
    tokenizer: Any,
    pool: Sequence[tuple[str, list[int]]],
    *,
    header: str,
    footer: str,
    inserts: Sequence[tuple[float, str, str]],
    target_tokens: int,
    rng: random.Random,
) -> tuple[str, tuple[int, ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Pack high-entropy haystack & inserts to EXACT ``target_tokens`` and return exact token spans."""
    t_goal = int(target_tokens)
    h_toks = _encode_no_special_v80(tokenizer, header + "\n")
    f_toks = _encode_no_special_v80(tokenizer, footer)
    ordered = sorted(inserts, key=lambda tri: float(tri[0]))
    enc_ins = [(float(frac), kind, _encode_no_special_v80(tokenizer, txt + "\n")) for frac, txt, kind in ordered]
    mandatory = len(h_toks) + len(f_toks) + sum(len(t) for _, _, t in enc_ins)
    if mandatory > t_goal:
        raise ValueError(f"Mandatory prompt tokens ({mandatory}) exceed target context_len={t_goal} (fail-closed)")

    filler_budget = t_goal - mandatory
    filler_toks: list[int] = []
    pool_n = len(pool)
    cursor = rng.randrange(pool_n)
    while len(filler_toks) < filler_budget:
        _, s_toks = pool[cursor % pool_n]
        cursor += 1
        rem = filler_budget - len(filler_toks)
        filler_toks.extend(s_toks if len(s_toks) <= rem else s_toks[:rem])

    assembled: list[int] = list(h_toks)
    needle_spans: list[tuple[int, int]] = []
    decoy_spans: list[tuple[int, int]] = []
    f_pos = 0
    total_f = len(filler_toks)
    for frac, kind, i_toks in enc_ins:
        clamped = max(0.0, min(1.0, frac))
        target_f = max(f_pos, min(total_f, int(round(clamped * total_f))))
        if target_f > f_pos:
            assembled.extend(filler_toks[f_pos:target_f])
            f_pos = target_f
        sp_s = len(assembled)
        assembled.extend(i_toks)
        sp_e = len(assembled)
        if kind == "needle":
            needle_spans.append((sp_s, sp_e))
        elif kind == "decoy":
            decoy_spans.append((sp_s, sp_e))
    if f_pos < total_f:
        assembled.extend(filler_toks[f_pos:])
    assembled.extend(f_toks)

    try:
        prompt_text = str(tokenizer.decode(assembled, skip_special_tokens=False))
    except TypeError:
        prompt_text = str(tokenizer.decode(assembled))
    return prompt_text, tuple(assembled), tuple(needle_spans), tuple(decoy_spans)


def _unique_codes_v80(rng: random.Random, count: int, *, low: int = 100000, span: int = 899999) -> list[str]:
    vals: list[str] = []
    seen: set[str] = set()
    while len(vals) < count:
        cand = str(low + rng.randrange(span))
        if cand not in seen:
            seen.add(cand)
            vals.append(cand)
    return vals


def _build_s_niah_items_v80(
    tokenizer: Any, pool: Sequence[tuple[str, list[int]]], *, context_len: int, n_items: int, seed: int
) -> list[ObservatoryProbeItemV80]:
    items: list[ObservatoryProbeItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + int(context_len) * 19 + idx * 13)
        dep = NIAH_DEPTH_GRID_V80[idx % len(NIAH_DEPTH_GRID_V80)]
        key = f"KEY-S{idx:02d}{chr(65 + (idx * 5) % 26)}"
        val = _unique_codes_v80(rng, 1)[0]
        ins = [(dep, f"Archive memo: The verified secret passcode for {key} is {val}.", "needle")]
        header = "Review the technical archive below and answer the question accurately."
        footer = f"Question: What is the exact 6-digit secret passcode for {key}? Reply with ONLY the number.\nAnswer:"
        prompt, tids, n_sp, d_sp = _pack_exact_context_with_spans_v80(
            tokenizer, pool, header=header, footer=footer, inserts=ins, target_tokens=context_len, rng=rng
        )
        items.append(
            ObservatoryProbeItemV80(
                item_id=f"s_niah_{context_len}_{idx}", regime="s_niah", sub_task="s_niah",
                context_len=int(context_len), prompt=prompt, prompt_token_ids=tids,
                expected_answers=(val,), depths=(dep,), needle_token_spans=n_sp, decoy_token_spans=d_sp,
            )
        )
    return items


def _build_mk_niah_items_v80(
    tokenizer: Any, pool: Sequence[tuple[str, list[int]]], *, context_len: int, n_items: int,
    mk_num_needles: int, seed: int,
) -> list[ObservatoryProbeItemV80]:
    k_n = max(2, int(mk_num_needles))
    items: list[ObservatoryProbeItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + 1009 + int(context_len) * 23 + idx * 17)
        n_dec = 2
        codes = _unique_codes_v80(rng, k_n + n_dec)
        t_keys = [f"MK-{chr(65 + (idx + j) % 26)}{j}{(idx * 3 + j) % 10}" for j in range(k_n)]
        d_keys = [f"MK-X{idx % 10}{j}" for j in range(n_dec)]
        t_vals, d_vals = codes[:k_n], codes[k_n:]
        depths = [0.08 + 0.84 * (float(j) / float(max(1, k_n - 1))) for j in range(k_n)]
        inserts: list[tuple[float, str, str]] = [
            (depths[j], f"Vault entry: The passcode assigned to {t_keys[j]} is {t_vals[j]}.", "needle")
            for j in range(k_n)
        ]
        for j in range(n_dec):
            dec_txt = f"Vault entry: The passcode assigned to {d_keys[j]} is {d_vals[j]}."
            inserts.append((0.15 + 0.65 * float(j), dec_txt, "decoy"))
        key_list = ", ".join(t_keys)
        header = "Extract all requested vault passcodes from the corpus below."
        footer = (
            f"Question: List the exact 6-digit passcodes for ALL of [{key_list}] separated by commas. "
            "Reply with ONLY the numbers.\nAnswer:"
        )
        prompt, tids, n_sp, d_sp = _pack_exact_context_with_spans_v80(
            tokenizer, pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
        )
        items.append(
            ObservatoryProbeItemV80(
                item_id=f"mk_niah_{context_len}_{idx}", regime="mk_niah", sub_task=f"mk_niah_{k_n}",
                context_len=int(context_len), prompt=prompt, prompt_token_ids=tids,
                expected_answers=tuple(t_vals), decoy_answers=tuple(d_vals), depths=tuple(depths),
                needle_token_spans=n_sp, decoy_token_spans=d_sp,
            )
        )
    return items


def _build_decoy_niah_items_v80(
    tokenizer: Any, pool: Sequence[tuple[str, list[int]]], *, context_len: int, n_items: int,
    decoy_count: int, seed: int,
) -> list[ObservatoryProbeItemV80]:
    n_tot = max(2, int(decoy_count) + 1)
    items: list[ObservatoryProbeItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + 2027 + int(context_len) * 29 + idx * 19)
        target_depth = NIAH_DEPTH_GRID_V80[idx % len(NIAH_DEPTH_GRID_V80)]
        base = 90 if n_tot <= 10 else 100
        keys = [f"KEY-Z{base + k}" for k in range(n_tot)]
        vals = _unique_codes_v80(rng, n_tot)
        target_slot = idx % n_tot
        other_depths = [
            d
            for d in (0.06 + 0.88 * (float(j) / float(max(1, n_tot - 1))) for j in range(n_tot))
            if abs(d - target_depth) > 0.02
        ]
        inserts: list[tuple[float, str, str]] = []
        d_ptr = 0
        for k in range(n_tot):
            is_t = k == target_slot
            dep = target_depth if is_t else other_depths[d_ptr % max(1, len(other_depths))]
            if not is_t:
                d_ptr += 1
            inserts.append(
                (dep, f"Credential record: The access code for {keys[k]} is {vals[k]}.", "needle" if is_t else "decoy")
            )
        header = "Carefully distinguish near-duplicate credential keys in the records below."
        footer = (
            f"Question: What is the exact 6-digit access code for {keys[target_slot]} "
            "(not any similarly named key)? Reply with ONLY the 6-digit number.\nAnswer:"
        )
        prompt, tids, n_sp, d_sp = _pack_exact_context_with_spans_v80(
            tokenizer, pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
        )
        items.append(
            ObservatoryProbeItemV80(
                item_id=f"decoy_niah_{context_len}_{idx}", regime="decoy_niah", sub_task=f"decoy_niah_{n_tot}",
                context_len=int(context_len), prompt=prompt, prompt_token_ids=tids,
                expected_answers=(vals[target_slot],),
                decoy_answers=tuple(v for j, v in enumerate(vals) if j != target_slot),
                depths=(target_depth,), needle_token_spans=n_sp, decoy_token_spans=d_sp,
            )
        )
    return items


def _build_multi_hop_vt_items_v80(
    tokenizer: Any, pool: Sequence[tuple[str, list[int]]], *, context_len: int, n_items: int,
    vt_num_hops: int, seed: int,
) -> list[ObservatoryProbeItemV80]:
    hops = max(2, int(vt_num_hops))
    items: list[ObservatoryProbeItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + 3037 + int(context_len) * 31 + idx * 23)
        t_val, d_val = _unique_codes_v80(rng, 2, low=10000, span=89999)
        inserts: list[tuple[float, str, str]] = []
        depths: list[float] = []
        for h in range(hops + 1):
            frac = 0.08 + 0.80 * (float(h) / float(hops))
            depths.append(frac)
            stmt = f"Binding: NODE_0 = {t_val}." if h == 0 else f"Binding: NODE_{h} = NODE_{h - 1}."
            inserts.append((frac, stmt, "needle"))
        inserts.append((0.18, f"Binding: ALT_0 = {d_val}.", "decoy"))
        inserts.append((0.52, "Binding: ALT_1 = ALT_0.", "decoy"))
        inserts.append((0.79, "Binding: ALT_2 = ALT_1.", "decoy"))
        header = "Trace all chained variable bindings through the document below."
        footer = f"Question: What is the exact integer value of NODE_{hops}? Reply with ONLY the integer.\nAnswer:"
        prompt, tids, n_sp, d_sp = _pack_exact_context_with_spans_v80(
            tokenizer, pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
        )
        items.append(
            ObservatoryProbeItemV80(
                item_id=f"multi_hop_vt_{context_len}_{idx}", regime="multi_hop_vt", sub_task=f"vt_{hops}hop",
                context_len=int(context_len), prompt=prompt, prompt_token_ids=tids,
                expected_answers=(t_val,), decoy_answers=(d_val,), depths=tuple(depths),
                needle_token_spans=n_sp, decoy_token_spans=d_sp,
            )
        )
    return items


def _build_closed_cell_agg_items_v80(
    tokenizer: Any, pool: Sequence[tuple[str, list[int]]], sources: Sequence[MultiDocQaSourceV80], *,
    context_len: int, n_items: int, seed: int,
) -> list[ObservatoryProbeItemV80]:
    if not sources:
        raise ValueError("multidoc_sources must be non-empty")
    items: list[ObservatoryProbeItemV80] = []
    for idx in range(int(n_items)):
        rng = random.Random(int(seed) + 4049 + int(context_len) * 37 + idx * 29)
        if idx % 2 == 0:
            w_idx = (idx // 2) % len(_AGG_MARKERS)
            winner = _AGG_MARKERS[w_idx]
            mentions: list[tuple[str, str]] = []
            decoys: list[str] = []
            for m_i, tag in enumerate(_AGG_MARKERS):
                cnt = 7 if m_i == w_idx else (2 + ((m_i + idx) % 2))
                if m_i != w_idx:
                    decoys.append(tag)
                for _ in range(cnt):
                    mentions.append((f"Audit marker observed: {tag}.", "needle" if m_i == w_idx else "decoy"))
            rng.shuffle(mentions)
            n_m = len(mentions)
            inserts = [
                (0.05 + 0.90 * (float(j) / float(max(1, n_m - 1))), txt, knd) for j, (txt, knd) in enumerate(mentions)
            ]
            header = "Aggregate marker frequencies across the entire audit corpus below."
            footer = "Question: Which CODE_* marker appears most frequently? Reply with ONLY the CODE name.\nAnswer:"
            prompt, tids, n_sp, d_sp = _pack_exact_context_with_spans_v80(
                tokenizer, pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
            )
            items.append(
                ObservatoryProbeItemV80(
                    item_id=f"closed_cell_fwe_{context_len}_{idx}", regime="closed_cell_agg", sub_task="fwe",
                    context_len=int(context_len), prompt=prompt, prompt_token_ids=tids,
                    expected_answers=(winner,), decoy_answers=tuple(decoys),
                    needle_token_spans=n_sp, decoy_token_spans=d_sp,
                )
            )
        else:
            src = sources[(idx // 2) % len(sources)]
            bad_golds = [g.strip().lower() for g in src.gold_answers if g.strip()]
            clean_pool = [(s, t) for s, t in pool if not any(bg in s.lower() for bg in bad_golds)]
            if not clean_pool:
                raise ValueError(f"No haystack segments disjoint from QA gold answers {src.gold_answers!r}")
            sup_n = len(src.supporting_docs)
            inserts = [
                (0.18 + 0.62 * (float(s_i) / float(max(1, sup_n - 1))) if sup_n > 1 else 0.45, doc, "needle")
                for s_i, doc in enumerate(src.supporting_docs)
            ]
            for d_i, ddoc in enumerate(src.distractor_docs):
                if not any(bg in str(ddoc).lower() for bg in bad_golds):
                    inserts.append((0.10 + 0.75 * ((d_i + 1) / float(len(src.distractor_docs) + 1)), ddoc, "decoy"))
            header = "Synthesize the supporting documents embedded across the corpus to answer the question."
            footer = f"Question: {src.question}\nGive a concise factual answer.\nAnswer:"
            prompt, tids, n_sp, d_sp = _pack_exact_context_with_spans_v80(
                tokenizer, clean_pool, header=header, footer=footer, inserts=inserts, target_tokens=context_len, rng=rng
            )
            items.append(
                ObservatoryProbeItemV80(
                    item_id=f"closed_cell_mdqa_{context_len}_{idx}", regime="closed_cell_agg", sub_task="multidoc_qa",
                    context_len=int(context_len), prompt=prompt, prompt_token_ids=tids,
                    expected_answers=src.gold_answers, needle_token_spans=n_sp, decoy_token_spans=d_sp,
                )
            )
    return items


def build_observatory_suite_v80(
    tokenizer: Any,
    *,
    context_len: int,
    regimes: Sequence[str] = OBSERVATORY_REGIMES_V80,
    n_per_regime: int = 5,
    mk_num_needles: int = 4,
    decoy_count: int = 9,
    vt_num_hops: int = 4,
    corpus_texts: Sequence[str] | None = None,
    corpus_source: str | None = None,
    multidoc_sources: Sequence[MultiDocQaSourceV80] | None = None,
    seed: int = 20260917,
) -> tuple[dict[str, list[ObservatoryProbeItemV80]], str]:
    """Build all requested 5-regime retrieval observatory suites packed to exact ``context_len``."""
    reg_list = [str(r) for r in regimes]
    unknown = [r for r in reg_list if r not in OBSERVATORY_REGIMES_V80]
    if unknown:
        raise ValueError(f"Unsupported observatory regimes {unknown!r}; expected subset of {OBSERVATORY_REGIMES_V80!r}")
    sources = list(multidoc_sources) if multidoc_sources is not None else default_multidoc_qa_sources_v80()
    segs, detected_src = load_high_entropy_haystack_corpus_v80(texts=corpus_texts, seed=seed)
    eff_src = str(corpus_source) if corpus_source is not None else detected_src
    all_golds = [g for s in sources for g in s.gold_answers] + list(_AGG_MARKERS)
    pool = _tokenize_haystack_pool_v80(tokenizer, segs, excluded_substrings=all_golds)
    n_r = max(1, int(n_per_regime))

    suite: dict[str, list[ObservatoryProbeItemV80]] = {}
    for reg in reg_list:
        if reg == "s_niah":
            suite[reg] = _build_s_niah_items_v80(tokenizer, pool, context_len=context_len, n_items=n_r, seed=seed)
        elif reg == "mk_niah":
            suite[reg] = _build_mk_niah_items_v80(
                tokenizer, pool, context_len=context_len, n_items=n_r, mk_num_needles=mk_num_needles, seed=seed
            )
        elif reg == "decoy_niah":
            suite[reg] = _build_decoy_niah_items_v80(
                tokenizer, pool, context_len=context_len, n_items=n_r, decoy_count=decoy_count, seed=seed
            )
        elif reg == "multi_hop_vt":
            suite[reg] = _build_multi_hop_vt_items_v80(
                tokenizer, pool, context_len=context_len, n_items=n_r, vt_num_hops=vt_num_hops, seed=seed
            )
        else:
            suite[reg] = _build_closed_cell_agg_items_v80(
                tokenizer, pool, sources, context_len=context_len, n_items=n_r, seed=seed
            )
    return suite, eff_src
