# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Locked 3-way capability corpus splits, 4-way world-knowledge controls & synthetic SwiGLU model.

Implements Astra 6.3 (`xhigh`) Stage 1 corpus hygiene:
- Deterministic SHA-256 ordered, order-independent group- and question-deduplicated 3-way disjoint
  splits (`calibration`, `validation`, `evaluation`) across the 4 capability tiers (`reasoning`,
  `code`, `scaffold`, `world`).
- O(N) pure-device problem-level normalization weights, BPE-aware token-role stratification
  (`formatting`, `prose`, `math_op`, `answer`, `discourse`), and quantile/frozen-edge matched
  support strata.
- Mandatory 4-way paired world-knowledge controls (`closed_book`, `relevant_fact`,
  `unrelated_fact`, `nonce_extract`) and rank/energy-matched negative controls.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.swiglu_subcircuit.synthetic_model import MiniSwiGLUGqaModelV80

__all__ = [
    "CAPABILITY_TIERS_V80",
    "PAIRED_WORLD_ARMS_V80",
    "SPLIT_NAMES_V80",
    "TOKEN_ROLES_V80",
    "MiniSwiGLUGqaModelV80",
    "StratifiedItemV80",
    "build_locked_3way_tier_splits_v80",
    "build_matched_support_strata_v80",
    "build_paired_world_controls_v80",
    "build_random_matched_span_v80",
    "compute_problem_normalized_weights_v80",
    "fit_support_stratum_edges_v80",
    "normalize_group_fingerprint_v80",
    "permute_tier_labels_within_strata_v80",
    "stratify_token_roles_v80",
    "swap_reasoning_world_priority_v80",
]

CAPABILITY_TIERS_V80: tuple[str, ...] = ("reasoning", "code", "scaffold", "world")
SPLIT_NAMES_V80: tuple[str, ...] = ("calibration", "validation", "evaluation")
TOKEN_ROLES_V80: tuple[str, ...] = ("formatting", "prose", "math_op", "answer", "discourse")
PAIRED_WORLD_ARMS_V80: tuple[str, ...] = ("closed_book", "relevant_fact", "unrelated_fact", "nonce_extract")

_WS_RE = re.compile(r"\s+")
_MATH_OR_PUNCT_RE = re.compile(r"(<=|>=|!=|==|[+\-*/<>=^%])|([^\w\s]+)")
_BPE_PREFIX_CHARS = " \t\r\n\u0120\u2581\u010a"
_EDGE_PUNCT_CHARS = ",.;:!?\"'()[]{}`"
_DISCOURSE_WORDS = frozenset(
    {"therefore", "however", "thus", "wait", "so", "hence", "because", "then", "first", "next"}
)
_MATH_OP_CHARS = frozenset("+-*/=<>^%()0123456789.,!")


@dataclass(frozen=True)
class StratifiedItemV80:
    """Single prompt/problem record with deterministic group fingerprint and stratification metadata."""

    item_id: str
    tier: str
    group_key: str
    text: str
    token_ids: tuple[int, ...]
    token_roles: tuple[str, ...] = ()
    answer: str = ""
    entropy_bin: int = 0
    length_bin: int = 0
    meta: Mapping[str, Any] | None = None


def _normalize_text_preserving_math_ops_v80(text: str) -> str:
    """Unicode NFKC normalize while preserving mathematical operators (`+`, `-`, `<=`, `>=`, `!=`, ...)."""
    nfkc = unicodedata.normalize("NFKC", str(text)).lower()

    def _repl(match: re.Match[str]) -> str:
        op = match.group(1)
        return f" {op} " if op is not None else " "

    spaced = _MATH_OR_PUNCT_RE.sub(_repl, nfkc)
    return _WS_RE.sub(" ", spaced).strip()


def normalize_group_fingerprint_v80(text: str, *, extra_key: str = "") -> str:
    """Compute canonical NFKC math-operator-preserving SHA-256 fingerprint for group deduplication."""
    norm = _normalize_text_preserving_math_ops_v80(text)
    extra = _normalize_text_preserving_math_ops_v80(extra_key) if extra_key else ""
    payload = f"{norm}||{extra}".encode()
    return hashlib.sha256(payload).hexdigest()


def _deterministic_rank_hash(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}::{key}".encode()).hexdigest()


def build_locked_3way_tier_splits_v80(
    items_by_tier: Mapping[str, Sequence[StratifiedItemV80]],
    *,
    cal_count: int = 128,
    val_count: int = 32,
    eval_count: int = 64,
    seed: str = "chord_v80_swiglu_stage1_seed",
) -> dict[str, dict[str, list[StratifiedItemV80]]]:
    """Build deterministic SHA-256 ordered, group- and question-disjoint 3-way splits per capability tier.

    Deduplicates deterministically (independent of input list order) by BOTH explicit ``group_key``
    and normalized question-only fingerprint across ALL tiers, and assigns scarcer tiers first so
    feasible cross-tier allocations succeed without leaking groups or questions across splits.
    """
    if cal_count < 0 or val_count < 0 or eval_count < 0:
        raise ValueError(f"Split counts must be >= 0; got ({cal_count}, {val_count}, {eval_count})")
    n_req = cal_count + val_count + eval_count

    # Pre-canonicalize and order-independently deduplicate within each tier first
    per_tier_candidates: dict[str, list[tuple[str, str, StratifiedItemV80]]] = {}
    for tier in CAPABILITY_TIERS_V80:
        raw_sorted = sorted(
            items_by_tier.get(tier, ()),
            key=lambda it: (str(it.item_id), str(it.group_key), str(it.text), str(it.answer)),
        )
        seen_local_pair: set[tuple[str, str]] = set()
        deduped: list[tuple[str, str, StratifiedItemV80]] = []
        for it in raw_sorted:
            q_key = normalize_group_fingerprint_v80(it.text)
            g_key = str(it.group_key).strip() or normalize_group_fingerprint_v80(it.text, extra_key=it.answer)
            if (g_key, q_key) in seen_local_pair:
                continue
            seen_local_pair.add((g_key, q_key))
            deduped.append((g_key, q_key, it))
        per_tier_candidates[tier] = deduped

    # Exact complete deterministic MRV backtracking solver (with scarcity-first candidate order):
    # O(N) with 0 backtracks on standard corpora AND 100% complete on arbitrary overlapping-group/question
    # 4-tier graphs regardless of seed!
    tier_order = sorted(
        CAPABILITY_TIERS_V80,
        key=lambda t: (len(per_tier_candidates[t]), CAPABILITY_TIERS_V80.index(t)),
    )
    g_freq: dict[str, int] = {}
    q_freq: dict[str, int] = {}
    for t in tier_order:
        for g_k, q_k, _ in per_tier_candidates[t]:
            g_freq[g_k] = g_freq.get(g_k, 0) + 1
            q_freq[q_k] = q_freq.get(q_k, 0) + 1
    ordered_cands: dict[str, list[tuple[str, str, StratifiedItemV80]]] = {
        t: sorted(
            per_tier_candidates[t],
            key=lambda rec: (
                max(g_freq[rec[0]], q_freq[rec[1]]),
                _deterministic_rank_hash(seed, f"{t}:{rec[0]}:{rec[1]}"),
            ),
        )
        for t in tier_order
    }
    for t in tier_order:
        if len(ordered_cands[t]) < n_req:
            raise ValueError(
                f"Tier {t!r} has only {len(ordered_cands[t])} unique groups after deduplication, need {n_req} "
                f"(cal={cal_count}, val={val_count}, eval={eval_count})"
            )

    used_g: set[str] = set()
    used_q: set[str] = set()
    assigned_by_tier: dict[str, list[tuple[str, str, StratifiedItemV80]]] = {t: [] for t in CAPABILITY_TIERS_V80}

    if n_req > 0:
        # Iterative MRV DFS stack (zero recursion depth limit on 256+ items/tier!)
        def _make_frame(ti: int, si: int) -> list[Any] | None:
            while ti < len(tier_order) and len(assigned_by_tier[tier_order[ti]]) == n_req:
                ti += 1
                si = 0
            if ti >= len(tier_order):
                return None
            t_c = tier_order[ti]
            need = n_req - len(assigned_by_tier[t_c])
            cands_t = ordered_cands[t_c]
            avail = [
                (idx, cands_t[idx])
                for idx in range(si, len(cands_t))
                if cands_t[idx][0] not in used_g and cands_t[idx][1] not in used_q
            ]
            return [ti, avail, 0, need, None]

        solved = False
        stack: list[list[Any]] = [
            [0, [(idx, rec) for idx, rec in enumerate(ordered_cands[tier_order[0]])], 0, n_req, None]
        ]
        while stack:
            fr = stack[-1]
            ti, avail, ptr, need, placed = fr
            t_c = tier_order[ti]
            if placed is not None:
                assigned_by_tier[t_c].pop()
                used_g.remove(placed[0])
                used_q.remove(placed[1])
                fr[4] = None
            if len(avail) - ptr < need:
                stack.pop()
                continue
            idx, rec = avail[ptr]
            fr[2] = ptr + 1
            used_g.add(rec[0])
            used_q.add(rec[1])
            assigned_by_tier[t_c].append(rec)
            fr[4] = rec
            nxt = _make_frame(ti, idx + 1)
            if nxt is None:
                solved = True
                break
            stack.append(nxt)
        if not solved:
            raise ValueError(
                f"No disjoint cross-tier assignment exists with {n_req} unique groups per tier "
                f"(cal={cal_count}, val={val_count}, eval={eval_count})"
            )

    splits: dict[str, dict[str, list[StratifiedItemV80]]] = {
        s: {t: [] for t in CAPABILITY_TIERS_V80} for s in SPLIT_NAMES_V80
    }
    for tier in CAPABILITY_TIERS_V80:
        chosen = sorted(
            assigned_by_tier[tier],
            key=lambda rec: _deterministic_rank_hash(seed, f"split:{tier}:{rec[0]}:{rec[1]}"),
        )
        splits["calibration"][tier] = [it for _, _, it in chosen[:cal_count]]
        splits["validation"][tier] = [it for _, _, it in chosen[cal_count : cal_count + val_count]]
        splits["evaluation"][tier] = [it for _, _, it in chosen[cal_count + val_count : n_req]]
    return splits


def stratify_token_roles_v80(
    tokens: Sequence[str],
    *,
    answer_span: tuple[int, int] | None = None,
    ignore_mask: Sequence[bool] | None = None,
) -> tuple[list[str], list[bool]]:
    """Classify each token into Astra's 5 roles (`formatting`, `prose`, `math_op`, `answer`, `discourse`).

    Strips BPE space markers (`Ġ`, `▁`) and edge punctuation before classifying discourse/math tokens,
    and automatically sets ``scored=False`` for template/special ``<|...|>`` tokens even when
    ``ignore_mask`` is ``None``.
    """
    n_tok = len(tokens)
    if ignore_mask is not None and len(ignore_mask) != n_tok:
        raise ValueError(f"ignore_mask length {len(ignore_mask)} != tokens length {n_tok}")
    ans_lo, ans_hi = answer_span if answer_span is not None else (-1, -1)
    roles: list[str] = []
    scored: list[bool] = []
    for idx, tok in enumerate(tokens):
        raw = str(tok)
        stripped = raw.strip(_BPE_PREFIX_CHARS)
        is_special = stripped.startswith("<|") and stripped.endswith("|>")
        is_ignored = (bool(ignore_mask[idx]) if ignore_mask is not None else False) or is_special
        scored.append(not is_ignored)
        word_clean = stripped.strip(_EDGE_PUNCT_CHARS).lower()
        if ans_lo <= idx < ans_hi and not is_special:
            roles.append("answer")
        elif (
            is_special
            or not stripped
            or stripped in ("####", ":", ";", "{", "}", "[", "]", "\n", "\\n")
            or stripped.startswith("<|")
        ):
            roles.append("formatting")
        elif word_clean in _DISCOURSE_WORDS:
            roles.append("discourse")
        elif all(ch in _MATH_OP_CHARS for ch in stripped) and any(ch not in ".,!" for ch in stripped):
            roles.append("math_op")
        else:
            roles.append("prose")
    return roles, scored


@torch.no_grad()
def compute_problem_normalized_weights_v80(
    problem_ids: Tensor,
    scored_mask: Tensor,
    *,
    num_problems: int | None = None,
) -> Tensor:
    """Compute O(N)-memory pure-device per-token weights so every scored problem has equal total weight 1/P.

    Zero ``[N, N]`` allocations, zero ``bincount``/``unique``/``nonzero``, zero host syncs.
    """
    if problem_ids.ndim != 1 or scored_mask.shape != problem_ids.shape:
        raise ValueError("problem_ids and scored_mask must be 1D tensors of identical shape")
    dev = problem_ids.device
    n_tok = int(problem_ids.numel())
    if n_tok == 0:
        return torch.empty((0,), device=dev, dtype=torch.float64)
    pid = problem_ids.to(torch.int64)
    sc = scored_mask.to(torch.bool)
    sc_f = sc.to(torch.float64)

    if num_problems is not None:
        n_p = int(num_problems)
        if n_p < 1:
            raise ValueError(f"num_problems must be >= 1, got {n_p}")
        if not is_fake(pid) and bool(((pid < 0) | (pid >= n_p)).any().item()):
            raise ValueError(f"problem_ids must lie in [0, {n_p}) when num_problems is specified")
        cnt = torch.zeros((n_p,), device=dev, dtype=torch.float64)
        cnt.scatter_add_(0, pid, sc_f)
        cnt_per_tok = cnt.gather(0, pid)
    else:
        pid_s, order = torch.sort(pid)
        sc_s = sc_f.index_select(0, order)
        if n_tok == 1:
            run_id = torch.zeros((1,), device=dev, dtype=torch.int64)
        else:
            is_new = torch.cat(
                (torch.ones((1,), device=dev, dtype=torch.bool), pid_s[1:] != pid_s[:-1]),
                dim=0,
            )
            run_id = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
        run_cnt = torch.zeros((n_tok,), device=dev, dtype=torch.float64)
        run_cnt.scatter_add_(0, run_id, sc_s)
        cnt_sorted = run_cnt.gather(0, run_id)
        cnt_per_tok = torch.empty((n_tok,), device=dev, dtype=torch.float64)
        cnt_per_tok.scatter_(0, order, cnt_sorted)

    raw_w = torch.where(sc & (cnt_per_tok > 0.0), 1.0 / cnt_per_tok.clamp_min(1.0), torch.zeros_like(cnt_per_tok))
    tot_probs = raw_w.sum()
    return torch.where(tot_probs > 0.0, raw_w / tot_probs.clamp_min(1.0e-30), torch.zeros_like(raw_w))


def _compute_quantile_edges_v80(values: Sequence[float], n_bins: int) -> tuple[float, ...]:
    """Compute ``n_bins - 1`` empirical quantile edges (outlier-invariant) from finite values."""
    if n_bins <= 1 or not values:
        return ()
    s_vals = sorted(float(v) for v in values)
    n = len(s_vals)
    edges: list[float] = []
    for b in range(1, n_bins):
        pos = (b * (n - 1)) / float(n_bins)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        edges.append(s_vals[lo] * (1.0 - frac) + s_vals[hi] * frac)
    return tuple(edges)


def fit_support_stratum_edges_v80(
    entropies: Sequence[float],
    margins: Sequence[float],
    *,
    n_entropy_bins: int = 4,
    n_margin_bins: int = 3,
) -> dict[str, tuple[float, ...]]:
    """Fit frozen calibration quantile edges for entropy & margin support strata (rejects NaN/Inf)."""
    if n_entropy_bins < 1 or n_margin_bins < 1:
        raise ValueError("Bin counts must be >= 1")
    for name, seq in (("entropies", entropies), ("margins", margins)):
        if any(not math.isfinite(float(x)) for x in seq):
            raise ValueError(f"{name} must contain only finite values")
    return {
        "entropy_edges": _compute_quantile_edges_v80(entropies, n_entropy_bins),
        "margin_edges": _compute_quantile_edges_v80(margins, n_margin_bins),
    }


def _digitize_edges_v80(val: float, edges: Sequence[float]) -> int:
    b = 0
    for edge in edges:
        if val > float(edge):
            b += 1
        else:
            break
    return b


def build_matched_support_strata_v80(
    entropies: Sequence[float],
    margins: Sequence[float],
    rel_positions: Sequence[float],
    roles: Sequence[str],
    *,
    n_entropy_bins: int = 4,
    n_margin_bins: int = 3,
    n_pos_bins: int = 3,
    entropy_edges: Sequence[float] | None = None,
    margin_edges: Sequence[float] | None = None,
    length_bins: Sequence[int] | None = None,
    script_tags: Sequence[str] | None = None,
) -> list[str]:
    """Assign deterministic confound-control stratum keys with finite validation & quantile/frozen edges."""
    n = len(entropies)
    if not (len(margins) == n and len(rel_positions) == n and len(roles) == n):
        raise ValueError("entropies, margins, rel_positions, and roles must have identical length")
    if length_bins is not None and len(length_bins) != n:
        raise ValueError(f"length_bins length {len(length_bins)} != {n}")
    if script_tags is not None and len(script_tags) != n:
        raise ValueError(f"script_tags length {len(script_tags)} != {n}")
    if n_entropy_bins < 1 or n_margin_bins < 1 or n_pos_bins < 1:
        raise ValueError("Bin counts must be >= 1")
    for name, seq in (("entropies", entropies), ("margins", margins), ("rel_positions", rel_positions)):
        if any(not math.isfinite(float(x)) for x in seq):
            raise ValueError(f"{name} must contain only finite values")

    e_edges = _compute_quantile_edges_v80(entropies, n_entropy_bins) if entropy_edges is None else tuple(entropy_edges)
    m_edges = _compute_quantile_edges_v80(margins, n_margin_bins) if margin_edges is None else tuple(margin_edges)

    strata: list[str] = []
    for i in range(n):
        eb = _digitize_edges_v80(float(entropies[i]), e_edges)
        mb = _digitize_edges_v80(float(margins[i]), m_edges)
        pb = min(n_pos_bins - 1, max(0, int(float(rel_positions[i]) * n_pos_bins)))
        key = f"r={roles[i]}|e={eb}|m={mb}|p={pb}"
        if length_bins is not None:
            key += f"|l={int(length_bins[i])}"
        if script_tags is not None:
            key += f"|s={script_tags[i]}"
        strata.append(key)
    return strata


def build_paired_world_controls_v80(
    facts: Sequence[Mapping[str, str]],
) -> list[dict[str, dict[str, str]]]:
    """Construct Astra's mandatory 4-way paired world-knowledge control prompts with matched templates."""
    out: list[dict[str, dict[str, str]]] = []
    for idx, row in enumerate(facts):
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        rel = str(row["relevant_fact"]).strip()
        unrel = str(row["unrelated_fact"]).strip()
        nonce_e = str(row.get("nonce_entity", f"Zelvarion-{idx}")).strip()
        nonce_a = str(row.get("nonce_answer", f"Krenthal-{idx}")).strip()
        nonce_ctx = f"Context: By record, {nonce_e} is associated with {nonce_a}."
        nonce_q = f"Question: What is {nonce_e} associated with?\nAnswer:"
        out.append(
            {
                "closed_book": {"prompt": f"Context: None.\nQuestion: {q}\nAnswer:", "answer": a},
                "relevant_fact": {"prompt": f"Context: {rel}\nQuestion: {q}\nAnswer:", "answer": a},
                "unrelated_fact": {"prompt": f"Context: {unrel}\nQuestion: {q}\nAnswer:", "answer": a},
                "nonce_extract": {"prompt": f"{nonce_ctx}\n{nonce_q}", "answer": nonce_a},
            }
        )
    return out


def permute_tier_labels_within_strata_v80(
    tier_labels: Sequence[str],
    strata: Sequence[str],
    *,
    seed: int = 20260852,
) -> list[str]:
    """Deterministic negative-control permutation of tier labels strictly within matched strata.

    Guarantees an effective label reassignment (non-identical label vector) in every stratum that
    contains at least two distinct tier labels.
    """
    n = len(tier_labels)
    if len(strata) != n:
        raise ValueError(f"tier_labels length {n} != strata length {len(strata)}")
    by_stratum: dict[str, list[int]] = {}
    for i, st in enumerate(strata):
        by_stratum.setdefault(st, []).append(i)
    out = list(tier_labels)
    for st, idxs in sorted(by_stratum.items()):
        if len(idxs) <= 1:
            continue
        orig_labels = [tier_labels[i] for i in idxs]
        perm_src = sorted(idxs, key=lambda idx: _deterministic_rank_hash(f"{seed}:{st}", str(idx)))
        if len(set(orig_labels)) >= 2:
            if [tier_labels[i] for i in perm_src] == orig_labels:
                for shift in range(1, len(perm_src)):
                    cand = perm_src[shift:] + perm_src[:shift]
                    if [tier_labels[i] for i in cand] != orig_labels:
                        perm_src = cand
                        break
        elif perm_src == idxs:
            perm_src = perm_src[1:] + perm_src[:1]
        for dst_i, src_i in zip(idxs, perm_src, strict=True):
            out[dst_i] = tier_labels[src_i]
    return out


def swap_reasoning_world_priority_v80(tier_weights: Mapping[str, float]) -> dict[str, float]:
    """Negative-control priority swap exchanging ``reasoning`` and ``world`` preservation weights."""
    out = {str(k): float(v) for k, v in tier_weights.items()}
    if "reasoning" not in out or "world" not in out:
        raise ValueError("tier_weights must contain both 'reasoning' and 'world' keys")
    out["reasoning"], out["world"] = out["world"], out["reasoning"]
    return out


@torch.no_grad()
def _mgs2_orthonormalize_columns_f64(mat: Tensor) -> Tensor:
    """Pure-device two-pass Modified Gram-Schmidt orthonormalization of ``[d, k]`` columns."""
    d_out, k_cols = int(mat.shape[0]), int(mat.shape[1])
    dev = mat.device
    q_cols: list[Tensor] = []
    for j in range(k_cols):
        v = mat[:, j].to(torch.float64)
        for _ in range(2):
            for prev in q_cols:
                v = v - (prev * v).sum() * prev
        nrm = torch.sqrt(v.square().sum().clamp_min(0.0))
        q_cols.append(
            torch.where(
                nrm > 1.0e-15, v / nrm.clamp_min(1.0e-30), torch.zeros((d_out,), device=dev, dtype=torch.float64)
            )
        )
    return torch.stack(q_cols, dim=1) if q_cols else torch.empty((d_out, 0), device=dev, dtype=torch.float64)


@torch.no_grad()
def _pivoted_mgs2_mask_f64(mat: Tensor, *, tol_rel: float = 1.0e-10) -> tuple[Tensor, Tensor]:
    """Direct pivoted two-pass MGS on ``[d, k]`` without Gram squaring (pure-device, FakeCUDA safe)."""
    d_out, k_cols = int(mat.shape[0]), int(mat.shape[1])
    k_min = min(d_out, k_cols)
    dev = mat.device
    if k_min == 0:
        return torch.empty((d_out, 0), device=dev, dtype=torch.float64), torch.empty((0,), device=dev, dtype=torch.bool)
    res = mat.to(torch.float64).clone()
    max_nrm = torch.sqrt(res.square().sum(dim=0).clamp_min(0.0)).amax().clamp_min(1.0e-30)
    tol = max_nrm * float(tol_rel)
    q_cols: list[Tensor] = []
    act_flags: list[Tensor] = []
    for _ in range(k_min):
        piv = torch.sqrt(res.square().sum(dim=0).clamp_min(0.0)).argmax().unsqueeze(0)
        v = res.index_select(1, piv).squeeze(1)
        for _ in range(2):
            for prev in q_cols:
                v = v - (prev * v).sum() * prev
        nrm = torch.sqrt(v.square().sum().clamp_min(0.0))
        is_act = nrm > tol
        q_v = torch.where(is_act, v / nrm.clamp_min(1.0e-30), torch.zeros_like(v))
        for _ in range(2):
            res = res - q_v.unsqueeze(1) @ (q_v.unsqueeze(0) @ res)
        q_cols.append(q_v)
        act_flags.append(is_act)
    return torch.stack(q_cols, dim=1), torch.stack(act_flags, dim=0)


@torch.no_grad()
def build_random_matched_span_v80(
    protected_outputs: Tensor,
    *,
    seed: int = 20260852,
    rank_tol_rel: float = 1.0e-10,
) -> Tensor:
    """Generate a random output span matching shape, exact numerical rank, singular spectrum & Frobenius energy."""
    if protected_outputs.ndim != 2:
        raise ValueError(f"protected_outputs must be 2D [d, k], got {tuple(protected_outputs.shape)}")
    dev = protected_outputs.device
    d_out, k_cols = int(protected_outputs.shape[0]), int(protected_outputs.shape[1])
    if k_cols == 0:
        return torch.empty((d_out, 0), device=dev, dtype=torch.float64)
    p64 = protected_outputs.to(torch.float64)
    k_min = min(d_out, k_cols)
    q_ref, act_mask = _pivoted_mgs2_mask_f64(p64, tol_rel=rank_tol_rel)
    r_ref = torch.where(
        act_mask.unsqueeze(1),
        q_ref.transpose(0, 1) @ p64,
        torch.zeros((k_min, k_cols), device=dev, dtype=torch.float64),
    )
    if is_fake(protected_outputs):
        g_rand = torch.randn((d_out, k_min), device=dev, dtype=torch.float64)
    else:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        g_rand = torch.randn((d_out, k_min), generator=gen, device=dev, dtype=torch.float64)
    q_rand = _mgs2_orthonormalize_columns_f64(g_rand)
    return q_rand @ r_ref
