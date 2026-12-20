# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact integer parameter ledgers (MV31-MV39, MV44-MV46), stratified plans, and M3 catalogs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from chord_v80.minimax_vocab.config import (
    CANONICAL_CLUSTERS_V80,
    QWEN35_0P8B_CAND_A_CORE_PARAMS,
    QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
    QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
    QWEN35_0P8B_HIDDEN_SIZE,
    QWEN35_0P8B_M1_CLUSTER_SIZES,
    QWEN35_0P8B_M1_HEAD_SIZES,
    QWEN35_0P8B_M1_TIED_RANKS,
    QWEN35_0P8B_M1_TOTAL_PARAMS,
    QWEN35_0P8B_M1_VOCAB_PARAMS,
    QWEN35_0P8B_M2_RESIDUAL_PARAMS,
    QWEN35_0P8B_M2_RESIDUAL_RANKS,
    QWEN35_0P8B_M2_TIED_RANKS,
    QWEN35_0P8B_TEACHER_CORE_PARAMS,
    QWEN35_0P8B_TEACHER_TOTAL_PARAMS,
    QWEN35_0P8B_TEACHER_VOCAB_PARAMS,
    QWEN35_0P8B_VOCAB_SIZE,
    _check_bool,
    _check_float,
    _check_int,
)


def cluster_storage_params_v80(
    cluster_size: int,
    head_size: int,
    hidden_size: int,
    tied_rank: int,
    *,
    residual_rank: int = 0,
    tail_bias: bool = True,
    tail_scale: bool = False,
    input_mean: bool = False,
) -> int:
    """Exact integer parameter count for one cluster (``MV31``, ``MV37``, ``MV45``, ``MV46``):
        ``P_c = H_c * d + (T_c + d) * r_c + (T_c + d) * u_c + [tail_bias]*T_c + [tail_scale]*T_c + [input_mean]*d``
    where ``T_c = cluster_size - head_size`` (rank/tail terms vanish when ``T_c == 0``)."""
    n_c = _check_int(cluster_size, "cluster_size", min_val=0)
    h_c = _check_int(head_size, "head_size", min_val=0, max_val=n_c)
    d = _check_int(hidden_size, "hidden_size", min_val=1)
    r_c = _check_int(tied_rank, "tied_rank", min_val=0)
    u_c = _check_int(residual_rank, "residual_rank", min_val=0)
    tb = _check_bool(tail_bias, "tail_bias")
    ts = _check_bool(tail_scale, "tail_scale")
    im = _check_bool(input_mean, "input_mean")
    t_c = n_c - h_c
    if t_c == 0:
        if r_c > 0 or u_c > 0:
            raise ValueError(f"Nonzero tied_rank ({r_c}) or residual_rank ({u_c}) when tail_size == 0")
        return h_c * d + (d if im else 0)
    if r_c > min(t_c, d):
        raise ValueError(f"tied_rank ({r_c}) exceeds min(tail_size={t_c}, hidden_size={d})")
    if u_c > min(t_c, d):
        raise ValueError(f"residual_rank ({u_c}) exceeds min(tail_size={t_c}, hidden_size={d})")
    p_head = h_c * d
    p_tied = (t_c + d) * r_c if r_c > 0 else 0
    p_res = (t_c + d) * u_c if u_c > 0 else 0
    p_tb = t_c if tb else 0
    p_ts = t_c if ts else 0
    p_im = d if im else 0
    return p_head + p_tied + p_res + p_tb + p_ts + p_im


def pooled_vs_multi_subspace_param_gap_v80(
    n_clusters: int,
    tail_per_cluster: int,
    rank_per_cluster: int,
) -> int:
    """Exact parameter gap ``B_pooled(C*k) - B_multi = C * (C - 1) * n * k`` (``MV39``, Theorem 3.9)."""
    c = _check_int(n_clusters, "n_clusters", min_val=1)
    n = _check_int(tail_per_cluster, "tail_per_cluster", min_val=0)
    k = _check_int(rank_per_cluster, "rank_per_cluster", min_val=0)
    return c * (c - 1) * n * k


@dataclass(frozen=True)
class StratifiedVocabPlanV80:
    """Exact integer architecture ledger for a multi-cluster stratified vocabulary."""

    name: str
    vocab_size: int
    hidden_size: int
    cluster_names: tuple[str, ...]
    cluster_sizes: tuple[int, ...]
    head_sizes: tuple[int, ...]
    tied_ranks: tuple[int, ...]
    residual_ranks: tuple[int, ...]
    tail_bias: bool = True
    tail_scale: bool = False
    input_mean: bool = False
    shared_tail_basis: bool = False
    fixed_core_params: int = 0
    max_total_params: int | None = None

    def validate(self) -> None:
        v = _check_int(self.vocab_size, "vocab_size", min_val=1)
        d = _check_int(self.hidden_size, "hidden_size", min_val=1)
        _check_bool(self.shared_tail_basis, "shared_tail_basis")
        c = len(self.cluster_sizes)
        if c < 1:
            raise ValueError("cluster_sizes must be non-empty")
        if not (
            len(self.cluster_names)
            == len(self.head_sizes)
            == len(self.tied_ranks)
            == len(self.residual_ranks)
            == c
        ):
            raise ValueError("All per-cluster tuples in StratifiedVocabPlanV80 must have identical length")
        if sum(self.cluster_sizes) != v:
            raise ValueError(f"sum(cluster_sizes)={sum(self.cluster_sizes)} != vocab_size={v}")
        _check_int(self.fixed_core_params, "fixed_core_params", min_val=0)
        if self.max_total_params is not None:
            _check_int(self.max_total_params, "max_total_params", min_val=1)
        for idx in range(c):
            cluster_storage_params_v80(
                self.cluster_sizes[idx],
                self.head_sizes[idx],
                d,
                self.tied_ranks[idx],
                residual_rank=self.residual_ranks[idx],
                tail_bias=self.tail_bias,
                tail_scale=self.tail_scale,
                input_mean=False,
            )
            if v > 1 and (self.tied_ranks[idx] >= v or self.residual_ranks[idx] >= v):
                raise ValueError(
                    f"Cluster {idx} ranks (tied={self.tied_ranks[idx]}, residual={self.residual_ranks[idx]}) "
                    f"must be strictly < vocab_size ({v}) for vocab_size > 1"
                )
        if self.max_total_params is not None and self.total_params > self.max_total_params:
            raise ValueError(
                f"Plan '{self.name}' total_params={self.total_params} "
                f"(core={self.fixed_core_params} + vocab={self.vocab_params}) exceeds "
                f"max_total_params={self.max_total_params}"
            )

    @property
    def tail_sizes(self) -> tuple[int, ...]:
        return tuple(n - h for n, h in zip(self.cluster_sizes, self.head_sizes, strict=True))

    @property
    def shared_basis_rank(self) -> int:
        if not self.shared_tail_basis:
            return 0
        return max((r for t, r in zip(self.tail_sizes, self.tied_ranks, strict=True) if t > 0), default=0)

    @property
    def per_cluster_params(self) -> tuple[int, ...]:
        if self.shared_tail_basis:
            out: list[int] = []
            d = self.hidden_size
            for i in range(len(self.cluster_sizes)):
                h_c = self.head_sizes[i]
                t_c = self.cluster_sizes[i] - h_c
                r_c = self.tied_ranks[i]
                u_c = self.residual_ranks[i]
                p_c = h_c * d
                if t_c > 0:
                    p_c += t_c * r_c
                    if u_c > 0:
                        p_c += (t_c + d) * u_c
                    if self.tail_bias:
                        p_c += t_c
                    if self.tail_scale:
                        p_c += t_c
                out.append(p_c)
            return tuple(out)
        return tuple(
            cluster_storage_params_v80(
                self.cluster_sizes[i],
                self.head_sizes[i],
                self.hidden_size,
                self.tied_ranks[i],
                residual_rank=self.residual_ranks[i],
                tail_bias=self.tail_bias,
                tail_scale=self.tail_scale,
                input_mean=False,
            )
            for i in range(len(self.cluster_sizes))
        )

    @property
    def vocab_params(self) -> int:
        base = sum(self.per_cluster_params)
        if self.shared_tail_basis:
            base += self.hidden_size * self.shared_basis_rank
        if self.input_mean:
            base += self.hidden_size
        return base

    @property
    def residual_params(self) -> int:
        return sum(
            (t + self.hidden_size) * u if (t > 0 and u > 0) else 0
            for t, u in zip(self.tail_sizes, self.residual_ranks, strict=True)
        )

    @property
    def total_params(self) -> int:
        return int(self.fixed_core_params) + self.vocab_params

    def to_architecture_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "cluster_names": list(self.cluster_names),
            "cluster_sizes": list(self.cluster_sizes),
            "head_sizes": list(self.head_sizes),
            "tail_sizes": list(self.tail_sizes),
            "tied_ranks": list(self.tied_ranks),
            "output_residual_ranks": list(self.residual_ranks),
            "sum_local_tied_ranks": sum(self.tied_ranks),
            "sum_output_residual_ranks": sum(self.residual_ranks),
            "residual_params": self.residual_params,
            "per_cluster_params": list(self.per_cluster_params),
            "tail_bias": self.tail_bias,
            "tail_scale": self.tail_scale,
            "input_mean": self.input_mean,
            "shared_tail_basis": self.shared_tail_basis,
            "shared_basis_rank": self.shared_basis_rank,
            "vocab_params": self.vocab_params,
            "total_params": self.total_params,
        }


def build_qwen35_0p8b_reference_ledgers_v80() -> dict[str, Any]:
    """Exact axiom-free reference parameter ledgers for Qwen3.5-0.8B (``MV44``, ``MV45``, ``MV46``)."""
    cand_a_vocab = (
        32_768 * 1_024
        + 1_024 * 640
        + 26_944 * 640
        + 40_416 * 448
        + 67_360 * 352
        + 80_832 * 288
        + 2 * 215_552
        + 1_024
    )
    if cand_a_vocab != QWEN35_0P8B_CAND_A_VOCAB_PARAMS:
        raise AssertionError("Candidate A vocab param identity failed")
    if QWEN35_0P8B_CAND_A_CORE_PARAMS + cand_a_vocab != QWEN35_0P8B_CAND_A_TOTAL_PARAMS:
        raise AssertionError("Candidate A total param identity failed")

    m1 = StratifiedVocabPlanV80(
        name="M1",
        vocab_size=QWEN35_0P8B_VOCAB_SIZE,
        hidden_size=QWEN35_0P8B_HIDDEN_SIZE,
        cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=QWEN35_0P8B_M1_CLUSTER_SIZES,
        head_sizes=QWEN35_0P8B_M1_HEAD_SIZES,
        tied_ranks=QWEN35_0P8B_M1_TIED_RANKS,
        residual_ranks=(0, 0, 0, 0, 0, 0),
        tail_bias=True,
        tail_scale=False,
        input_mean=False,
        fixed_core_params=QWEN35_0P8B_CAND_A_CORE_PARAMS,
        max_total_params=QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
    )
    m1.validate()
    if m1.vocab_params != QWEN35_0P8B_M1_VOCAB_PARAMS or m1.total_params != QWEN35_0P8B_M1_TOTAL_PARAMS:
        raise AssertionError("M1 ledger identity failed")

    m2 = StratifiedVocabPlanV80(
        name="M2",
        vocab_size=QWEN35_0P8B_VOCAB_SIZE,
        hidden_size=QWEN35_0P8B_HIDDEN_SIZE,
        cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=QWEN35_0P8B_M1_CLUSTER_SIZES,
        head_sizes=QWEN35_0P8B_M1_HEAD_SIZES,
        tied_ranks=QWEN35_0P8B_M2_TIED_RANKS,
        residual_ranks=QWEN35_0P8B_M2_RESIDUAL_RANKS,
        tail_bias=True,
        tail_scale=False,
        input_mean=False,
        fixed_core_params=QWEN35_0P8B_CAND_A_CORE_PARAMS,
        max_total_params=QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
    )
    m2.validate()
    if (
        m2.residual_params != QWEN35_0P8B_M2_RESIDUAL_PARAMS
        or m2.vocab_params != QWEN35_0P8B_M1_VOCAB_PARAMS
        or m2.total_params != QWEN35_0P8B_M1_TOTAL_PARAMS
    ):
        raise AssertionError("M2 ledger identity failed")

    pooled_tail = QWEN35_0P8B_VOCAB_SIZE - 32_768
    max_pooled_rank_no_bias = (QWEN35_0P8B_CAND_A_VOCAB_PARAMS - 32_768 * 1_024) // (pooled_tail + 1_024)
    max_pooled_rank_with_bias = (QWEN35_0P8B_M1_VOCAB_PARAMS - 32_768 * 1_024 - pooled_tail) // (pooled_tail + 1_024)

    return {
        "teacher": {
            "model": "Qwen/Qwen3.5-0.8B",
            "vocab_size": QWEN35_0P8B_VOCAB_SIZE,
            "hidden_size": QWEN35_0P8B_HIDDEN_SIZE,
            "total_params": QWEN35_0P8B_TEACHER_TOTAL_PARAMS,
            "core_params": QWEN35_0P8B_TEACHER_CORE_PARAMS,
            "vocab_params": QWEN35_0P8B_TEACHER_VOCAB_PARAMS,
        },
        "candidate_a": {
            "core_params": QWEN35_0P8B_CAND_A_CORE_PARAMS,
            "vocab_params": QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
            "total_params": QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
            "removed_params": QWEN35_0P8B_TEACHER_TOTAL_PARAMS - QWEN35_0P8B_CAND_A_TOTAL_PARAMS,
            "reduction_pct": 100.0
            * float(QWEN35_0P8B_TEACHER_TOTAL_PARAMS - QWEN35_0P8B_CAND_A_TOTAL_PARAMS)
            / float(QWEN35_0P8B_TEACHER_TOTAL_PARAMS),
        },
        "M1": m1,
        "M2": m2,
        "saving_vs_cand_a": QWEN35_0P8B_CAND_A_TOTAL_PARAMS - m1.total_params,
        "max_pooled_rank_no_bias": max_pooled_rank_no_bias,
        "max_pooled_rank_with_bias": max_pooled_rank_with_bias,
        "m1_reduction_pct": 100.0
        * float(QWEN35_0P8B_TEACHER_TOTAL_PARAMS - m1.total_params)
        / float(QWEN35_0P8B_TEACHER_TOTAL_PARAMS),
    }


def build_dynamic_cluster_plan_v80(
    *,
    name: str,
    cluster_sizes: Sequence[int],
    hidden_size: int,
    max_vocab_params: int,
    cluster_names: Sequence[str] = CANONICAL_CLUSTERS_V80,
    head_frac: float = 0.132,
    min_head_floor_frac: float = 0.08,
    residual_rank_per_cluster: int = 0,
    tail_bias: bool = True,
    rank_step: int = 16,
    fixed_core_params: int = 0,
    max_total_params: int | None = None,
) -> StratifiedVocabPlanV80:
    """Dynamically compute a budget-feasible stratified multi-subspace plan (``M1`` or ``M2`` style)
    for ANY tokenizer's measured cluster counts, strictly satisfying ``plan.vocab_params <= max_vocab_params``."""
    d = _check_int(hidden_size, "hidden_size", min_val=1)
    max_vp = _check_int(max_vocab_params, "max_vocab_params", min_val=1)
    core_p = _check_int(fixed_core_params, "fixed_core_params", min_val=0)
    if max_total_params is not None:
        max_tp = _check_int(max_total_params, "max_total_params", min_val=1)
        if core_p >= max_tp:
            raise ValueError(f"fixed_core_params ({core_p}) >= max_total_params ({max_tp}); zero budget left for vocab")
        max_vp = min(max_vp, max_tp - core_p)
    r_step = _check_int(rank_step, "rank_step", min_val=1)
    u_req = _check_int(residual_rank_per_cluster, "residual_rank_per_cluster", min_val=0)
    _check_float(head_frac, "head_frac", min_val=0.0, max_val=1.0)
    _check_float(min_head_floor_frac, "min_head_floor_frac", min_val=0.0, max_val=1.0)
    tb = _check_bool(tail_bias, "tail_bias")

    sizes = tuple(_check_int(x, f"cluster_sizes[{i}]", min_val=0) for i, x in enumerate(cluster_sizes))
    c = len(sizes)
    if c < 1 or len(cluster_names) != c:
        raise ValueError("cluster_sizes and cluster_names must be non-empty and match in length")
    v_total = sum(sizes)
    if v_total < 1:
        raise ValueError("Total vocabulary size across clusters must be >= 1")

    floors = [min(n, int(math.ceil(n * min_head_floor_frac))) if n > 0 else 0 for n in sizes]
    floor_cost = sum(
        cluster_storage_params_v80(sizes[i], floors[i], d, 0, residual_rank=0, tail_bias=tb) for i in range(c)
    )
    if floor_cost > max_vp:
        raise ValueError(
            f"Protected exact-head floors {floors} require {floor_cost} params > effective max_vocab_params ({max_vp})"
        )

    heads = [min(sizes[i], max(floors[i], int(round(sizes[i] * head_frac)))) for i in range(c)]
    base_cost = sum(
        cluster_storage_params_v80(sizes[i], heads[i], d, 0, residual_rank=0, tail_bias=tb) for i in range(c)
    )
    if base_cost > max_vp:
        surplus = [heads[i] - floors[i] for i in range(c)]
        surplus_cost = base_cost - floor_cost
        avail_surplus = max_vp - floor_cost
        scale = float(avail_surplus) / float(max(1, surplus_cost))
        heads = [floors[i] + int(math.floor(surplus[i] * scale)) for i in range(c)]
        while (
            sum(cluster_storage_params_v80(sizes[i], heads[i], d, 0, residual_rank=0, tail_bias=tb) for i in range(c))
            > max_vp
        ):
            reduced = False
            for i in range(c):
                if heads[i] > floors[i]:
                    heads[i] -= 1
                    reduced = True
            if not reduced:
                raise ValueError(f"Cannot satisfy protected exact-head floors {floors} within {max_vp}")

    if d >= 64 and d % 64 == 0:
        for i in range(c):
            t_i = sizes[i] - heads[i]
            rem64 = t_i % 64
            if t_i > 0 and rem64 > 0:
                cand_h = heads[i] + rem64
                old_p = cluster_storage_params_v80(sizes[i], heads[i], d, 0, residual_rank=0, tail_bias=tb)
                new_p = cluster_storage_params_v80(sizes[i], cand_h, d, 0, residual_rank=0, tail_bias=tb)
                cur_all = sum(
                    cluster_storage_params_v80(sizes[k], heads[k], d, 0, residual_rank=0, tail_bias=tb)
                    for k in range(c)
                )
                if cur_all - old_p + new_p <= max_vp:
                    heads[i] = cand_h

    tails = [sizes[i] - heads[i] for i in range(c)]
    rank_strict_cap = (v_total - 1) if v_total > 1 else 1
    res_ranks = [min(u_req, tails[i], d, rank_strict_cap) if tails[i] > 0 else 0 for i in range(c)]
    tied_ranks = [0 for _ in range(c)]

    def _cur_params() -> int:
        return sum(
            cluster_storage_params_v80(
                sizes[i], heads[i], d, tied_ranks[i], residual_rank=res_ranks[i], tail_bias=tb
            )
            for i in range(c)
        )

    while _cur_params() > max_vp and any(u > 0 for u in res_ranks):
        for i in range(c):
            if res_ranks[i] > 0:
                res_ranks[i] = max(0, res_ranks[i] - 1)

    progressed = True
    while progressed:
        progressed = False
        for i in range(c):
            if tails[i] == 0:
                continue
            max_r = min(tails[i], d, rank_strict_cap)
            if tied_ranks[i] >= max_r:
                continue
            step = min(r_step, max_r - tied_ranks[i])
            if _cur_params() + (tails[i] + d) * step <= max_vp:
                tied_ranks[i] += step
                progressed = True

    plan = StratifiedVocabPlanV80(
        name=name,
        vocab_size=v_total,
        hidden_size=d,
        cluster_names=tuple(cluster_names),
        cluster_sizes=sizes,
        head_sizes=tuple(heads),
        tied_ranks=tuple(tied_ranks),
        residual_ranks=tuple(res_ranks),
        tail_bias=tb,
        tail_scale=False,
        input_mean=False,
        fixed_core_params=fixed_core_params,
        max_total_params=max_total_params,
    )
    plan.validate()
    if plan.vocab_params > max_vp:
        raise RuntimeError(f"Dynamic plan exceeded budget: {plan.vocab_params} > {max_vp}")
    return plan


def _build_m3_discrete_catalog_v80(
    base_plan: StratifiedVocabPlanV80,
    *,
    allow_residual_rank: int = 16,
    rank_delta: int = 32,
    min_head_floors: Sequence[int] | None = None,
    vary_heads: bool = True,
) -> list[list[tuple[int, int, int]]]:
    """Build a structured exact-GCD-friendly discrete per-cluster candidate catalog
    ``(head_size, tied_rank, residual_rank)`` around ``base_plan`` for M3 Bellman-DP + Hedge."""
    d = base_plan.hidden_size
    v_total = base_plan.vocab_size
    rank_strict_cap = (v_total - 1) if v_total > 1 else 1
    c_cnt = len(base_plan.cluster_sizes)
    u_opt = _check_int(allow_residual_rank, "allow_residual_rank", min_val=0)
    rd = _check_int(rank_delta, "rank_delta", min_val=1)
    if min_head_floors is not None and len(min_head_floors) != c_cnt:
        raise ValueError(f"min_head_floors length ({len(min_head_floors)}) != n_clusters ({c_cnt})")

    align64 = (d >= 64) and (d % 64 == 0)
    catalog: list[list[tuple[int, int, int]]] = []
    for c in range(c_cnt):
        n_c = base_plan.cluster_sizes[c]
        h_c = base_plan.head_sizes[c]
        fl_c = 0
        if min_head_floors is not None:
            fl_c = _check_int(min_head_floors[c], f"min_head_floors[{c}]", min_val=0, max_val=n_c)
            if h_c < fl_c:
                raise ValueError(f"base_plan head_sizes[{c}] ({h_c}) < protected floor ({fl_c})")
        t_c = n_c - h_c
        r_c = min(base_plan.tied_ranks[c], min(t_c, d, rank_strict_cap))
        if t_c == 0:
            catalog.append([(h_c, 0, 0)])
            continue

        h_cands: list[int] = [h_c]
        if vary_heads:
            if align64:
                if ((t_c + d) % 64 == 0) and t_c >= 1024 and (h_c + 512 <= n_c):
                    h_cands.append(h_c + 512)
                if ((t_c + d) % 64 == 0) and (h_c - 512 >= fl_c):
                    h_cands.insert(0, h_c - 512)
            else:
                h_step = max(1, t_c // 4)
                h_cands.append(h_c + h_step)
                if h_c - h_step >= fl_c and (h_c - h_step) not in h_cands:
                    h_cands.insert(0, h_c - h_step)

        opts_set: list[tuple[int, int, int]] = []
        for hc_i in h_cands:
            tc_i = n_c - hc_i
            if tc_i == 0:
                opts_set.append((hc_i, 0, 0))
                continue
            max_r = min(tc_i, d, rank_strict_cap)
            rc_base = min(r_c, max_r)
            if align64 and c_cnt > 1 and ((tc_i + d) % 64 != 0):
                r_list = [rc_base]
            else:
                step_c = rd if rd <= max_r else max(1, max_r)
                r_cands_raw: list[int] = [rc_base]
                if rc_base >= step_c:
                    r_cands_raw.insert(0, rc_base - step_c)
                if rc_base + step_c <= max_r:
                    r_cands_raw.append(rc_base + step_c)
                r_list = r_cands_raw
            for r_cand in r_list:
                for u_cand in ((0, min(u_opt, max_r)) if u_opt > 0 else (0,)):
                    if u_cand > 0 and r_cand >= u_cand:
                        pair = (hc_i, r_cand - u_cand, u_cand)
                    else:
                        pair = (hc_i, r_cand, 0)
                    if pair not in opts_set:
                        opts_set.append(pair)
        catalog.append(opts_set)
    return catalog
