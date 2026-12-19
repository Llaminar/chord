# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""
Chord v8.0 — Module #40 Operational: Minimax Worst-Domain & Multi-Script Vocabulary Compression
===============================================================================================
100% pure-GPU (`#666` / `#786` compliant, zero `[M, V]` or `[V, V]` allocations, zero host syncs
in hot loops, 4-dtype `BF16`/`FP16`/`FP32`/`FP64` `FakeTensorMode` verified) minimax multi-domain
and multi-script vocabulary compression compiler and controlled ablation benchmark suite, directly
companion to `Chord/MinimaxVocabCoverageV80.lean` (`MV01`–`MV50`) and
`astra_v80_minimax_vocab_coverage.md`.

Capabilities:
  1. Exact Qwen3.5-0.8B integer parameter ledgers (`MV44`–`MV46`): Teacher (`752,393,024`),
     Candidate A (`601,726,784`, `-20.02494%`), M1 6-cluster tied stratified (`601,662,784`,
     `-20.03344%`, `2,160` summed local tied ranks vs `383` uniform pooled rank), and M2
     semi-untied 6-cluster (`601,662,784`, `2,064` tied + `96` output-residual ranks, exact
     residual cost `3,547,136`), plus dynamic ledger recomputation for any tokenizer's measured
     cluster counts.
  2. Deterministic one-time host Unicode Script & Architecture Cluster Classifier (`§4.2`):
     separates architecture clusters (`6`) from reporting scripts (`6`: Latin, CJK, Cyrillic,
     Arabic, Devanagari, Other) and frozen reference frequency deciles (`10` -> `60` joint cells).
  3. Streamed multi-domain FP64 statistics (`§4.3`): `input_count[D, V]`, `p_sum[D, V]`,
     `p_sq_sum[D, V]`, `hidden_gram[D, d, d]`, logging both exact diagonal Fisher
     `(P - Q) / N_d` and upper-bound moment `P / N_d` with zero `[M, V]` allocations.
  4. Pure-GPU per-cluster weighted SVD (`§4.4`) via cleared Brent–Luk round-robin Jacobi
     (`oneshot_kld_tuner_v73._sym_eig_jacobi_device_f64`) with explicit eigen-residual and
     orthonormality verification, nested rank prefixes (`MV35`), and spectral heterogeneity
     diagnostics.
  5. Exact integer-budget GCD-reduced GPU Bellman DP (`§4.5`, `MV36`, zero silent ceiling
     quantization) + Sharp Hoeffding (`M^2/8`) Hedge minimax outer loop (`§4.6`, `MV29`, `MV42`,
     `MV48`, `MV50`) with fixed-shape device loop and exact deterministic best-iterate dual gap.
  6. Stratified multi-subspace vocabulary module (`StratifiedMultiSubspaceVocabV80`) supporting
     both M1 (tied) and M2 (semi-untied output residual, `MV37`–`MV38`) + tail-only marginal
     bias calibration (`Sub5.tail_marginal_bias_kl_drop`) gated on worst-domain KL.
  7. Streamed lossless multi-axis evaluation (`§4.8`, `MV16`, `MV41`, `MV49`): cancellation-free
     piecewise `tokenBregman`, ground-truth excess NLL, `partitionKLChain` macro-script vs
     within-script KL, 4-arm vocab-swap isolation (`TT`/`TS`/`ST`/`SS`, `MV08`–`MV09`, `MV40`),
     and controlled ablation suite (`Exp A`–`Exp F`, strict `< 5%` every-domain PPL and
     `< 1 pp` downstream gates).
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import contextlib
import hashlib
import math
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_suite_v73 as ev73  # noqa: E402
import oneshot_kld_tuner_v73 as ok73  # noqa: E402

MINIMAX_VOCAB_COVERAGE_SCHEMA_V80 = "chord_v80_minimax_vocab_coverage_v1"

CANONICAL_DOMAINS_V80: Tuple[str, ...] = ("prose", "math", "code", "json", "multilingual")
CANONICAL_SCRIPTS_V80: Tuple[str, ...] = ("latin", "cjk", "cyrillic", "arabic", "devanagari", "other")
CANONICAL_CLUSTERS_V80: Tuple[str, ...] = (
    "latin_prose",
    "code_math_json",
    "cjk",
    "cyrillic_greek_ext_latin",
    "arabic_hebrew_indic",
    "other_rare_byte",
)
NUM_FREQ_DECILES_V80 = 10
NUM_JOINT_GROUPS_V80 = len(CANONICAL_SCRIPTS_V80) * NUM_FREQ_DECILES_V80  # 60

# Exact Qwen3.5-0.8B integer parameter ledger constants (Module #40 MV44-MV46)
QWEN35_0P8B_VOCAB_SIZE = 248_320
QWEN35_0P8B_HIDDEN_SIZE = 1_024
QWEN35_0P8B_TEACHER_TOTAL_PARAMS = 752_393_024
QWEN35_0P8B_TEACHER_VOCAB_PARAMS = 254_279_680  # 248_320 * 1_024
QWEN35_0P8B_TEACHER_CORE_PARAMS = 498_113_344   # 752_393_024 - 254_279_680
QWEN35_0P8B_FFN_GROUP_PARAMS = 393_216          # 3 * 1_024 * 128
QWEN35_0P8B_CAND_A_REMOVED_FFN_GROUPS = 34
QWEN35_0P8B_CAND_A_CORE_PARAMS = 484_744_000    # 498_113_344 - 34 * 393_216
QWEN35_0P8B_CAND_A_VOCAB_PARAMS = 116_982_784
QWEN35_0P8B_CAND_A_TOTAL_PARAMS = 601_726_784
QWEN35_0P8B_M1_CLUSTER_SIZES: Tuple[int, ...] = (104_448, 28_672, 57_344, 24_576, 20_480, 12_800)
QWEN35_0P8B_M1_HEAD_SIZES: Tuple[int, ...] = (12_288, 6_144, 6_144, 3_072, 3_072, 2_048)
QWEN35_0P8B_M1_TIED_RANKS: Tuple[int, ...] = (384, 352, 400, 352, 352, 320)
QWEN35_0P8B_M2_TIED_RANKS: Tuple[int, ...] = (368, 336, 384, 336, 336, 304)
QWEN35_0P8B_M2_RESIDUAL_RANKS: Tuple[int, ...] = (16, 16, 16, 16, 16, 16)
QWEN35_0P8B_M1_VOCAB_PARAMS = 116_918_784
QWEN35_0P8B_M1_TOTAL_PARAMS = 601_662_784
QWEN35_0P8B_M2_RESIDUAL_PARAMS = 3_547_136

_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
_MAX_VALID_SEED = (1 << 63) - 1


# =============================================================================
# 1. Strict Validation, Exact Parameter Ledgers (MV31-MV39, MV44-MV46) & Config
# =============================================================================


def _check_int(
    val: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer (not bool), got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return int(val)


def _check_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real float (not bool), got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {f}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {f}")
    if max_val is not None and not (f <= max_val):
        raise ValueError(f"{name} must be <= {max_val}, got {f}")
    return f


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}: {val!r}")
    return val


def _select_live_cuda_dtype(dev: torch.device) -> torch.dtype:
    """Hardware-native live deployment dtype: BF16 strictly on sm_80+ with non-emulated BF16,
    FP16 on Turing T4 (cc 7.5), FP32 on CPU."""
    if dev.type != "cuda":
        return torch.float32
    cap_fn = getattr(torch.cuda, "get_device_capability", None)
    if not callable(cap_fn):
        return torch.float16
    try:
        major, _ = cap_fn(dev)
    except Exception:
        return torch.float16
    if int(major) < 8:
        return torch.float16
    bf16_check = getattr(torch.cuda, "is_bf16_supported", None)
    if callable(bf16_check):
        try:
            if bool(bf16_check(including_emulation=False)):
                return torch.bfloat16
        except TypeError:
            if bool(bf16_check()):
                return torch.bfloat16
    return torch.float16


def _effective_vocab_chunk(vocab_chunk_size: int, vocab_size: int) -> int:
    """Guarantee strict `< vocab_size` chunking whenever `vocab_size > 1` (zero `[M, V]` allocs!)."""
    vc = _check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    vs = _check_int(vocab_size, "vocab_size", min_val=1)
    if vs <= 1:
        return 1
    return min(vc, vs - 1)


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
    """Exact integer parameter count for one cluster (`MV31`, `MV37`, `MV45`, `MV46`):
        P_c = H_c * d + (T_c + d) * r_c + (T_c + d) * u_c + [tail_bias]*T_c + [tail_scale]*T_c + [input_mean]*d
    where `T_c = cluster_size - head_size` (rank/tail terms vanish when `T_c == 0`)."""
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
    """Exact parameter gap `B_pooled(C*k) - B_multi = C * (C - 1) * n * k` (`MV39`, Theorem 3.9)."""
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
    cluster_names: Tuple[str, ...]
    cluster_sizes: Tuple[int, ...]
    head_sizes: Tuple[int, ...]
    tied_ranks: Tuple[int, ...]
    residual_ranks: Tuple[int, ...]
    tail_bias: bool = True
    tail_scale: bool = False
    input_mean: bool = False
    shared_tail_basis: bool = False
    fixed_core_params: int = 0
    max_total_params: Optional[int] = None

    def validate(self) -> None:
        v = _check_int(self.vocab_size, "vocab_size", min_val=1)
        d = _check_int(self.hidden_size, "hidden_size", min_val=1)
        _check_bool(self.shared_tail_basis, "shared_tail_basis")
        c = len(self.cluster_sizes)
        if c < 1:
            raise ValueError("cluster_sizes must be non-empty")
        if not (len(self.cluster_names) == len(self.head_sizes) == len(self.tied_ranks) == len(self.residual_ranks) == c):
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
            # B22: Prevent degenerate rank == V where [M, r] projection matches [M, V] allocation
            if v > 1 and (self.tied_ranks[idx] >= v or self.residual_ranks[idx] >= v):
                raise ValueError(
                    f"Cluster {idx} ranks (tied={self.tied_ranks[idx]}, residual={self.residual_ranks[idx]}) "
                    f"must be strictly < vocab_size ({v}) for vocab_size > 1"
                )
        # B06: Enforce total parameter ceiling whenever `max_total_params` is declared!
        if self.max_total_params is not None and self.total_params > self.max_total_params:
            raise ValueError(
                f"Plan '{self.name}' total_params={self.total_params} "
                f"(core={self.fixed_core_params} + vocab={self.vocab_params}) exceeds "
                f"max_total_params={self.max_total_params}"
            )

    @property
    def tail_sizes(self) -> Tuple[int, ...]:
        return tuple(n - h for n, h in zip(self.cluster_sizes, self.head_sizes))

    @property
    def shared_basis_rank(self) -> int:
        if not self.shared_tail_basis:
            return 0
        return max((r for t, r in zip(self.tail_sizes, self.tied_ranks) if t > 0), default=0)

    @property
    def per_cluster_params(self) -> Tuple[int, ...]:
        if self.shared_tail_basis:
            out: List[int] = []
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
            for t, u in zip(self.tail_sizes, self.residual_ranks)
        )

    @property
    def total_params(self) -> int:
        return int(self.fixed_core_params) + self.vocab_params

    def to_architecture_dict(self) -> Dict[str, Any]:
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


def build_qwen35_0p8b_reference_ledgers_v80() -> Dict[str, Any]:
    """Exact axiom-free reference parameter ledgers for Qwen3.5-0.8B (`MV44`, `MV45`, `MV46`)."""
    # Candidate A exact 4-tier breakdown (§3.15.1)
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
    assert cand_a_vocab == QWEN35_0P8B_CAND_A_VOCAB_PARAMS
    assert QWEN35_0P8B_CAND_A_CORE_PARAMS + cand_a_vocab == QWEN35_0P8B_CAND_A_TOTAL_PARAMS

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
    assert m1.vocab_params == QWEN35_0P8B_M1_VOCAB_PARAMS
    assert m1.total_params == QWEN35_0P8B_M1_TOTAL_PARAMS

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
    assert m2.residual_params == QWEN35_0P8B_M2_RESIDUAL_PARAMS
    assert m2.vocab_params == QWEN35_0P8B_M1_VOCAB_PARAMS
    assert m2.total_params == QWEN35_0P8B_M1_TOTAL_PARAMS

    pooled_tail = QWEN35_0P8B_VOCAB_SIZE - 32_768  # 215_552
    max_pooled_rank_no_bias = (QWEN35_0P8B_CAND_A_VOCAB_PARAMS - 32_768 * 1_024) // (pooled_tail + 1_024)
    max_pooled_rank_with_bias = (QWEN35_0P8B_M1_VOCAB_PARAMS - 32_768 * 1_024 - pooled_tail) // (pooled_tail + 1_024)
    assert max_pooled_rank_no_bias == 385
    assert max_pooled_rank_with_bias == 383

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
    max_total_params: Optional[int] = None,
) -> StratifiedVocabPlanV80:
    """Dynamically compute a budget-feasible stratified multi-subspace plan (`M1` or `M2` style)
    for ANY tokenizer's measured cluster counts (`§3.16`), strictly satisfying
    `plan.vocab_params <= max_vocab_params`."""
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

    # B10: Strictly enforce per-cluster protected exact-head floors (NEVER shrink below floor!)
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
        # Scale ONLY the surplus above mandatory floors so protected floors are NEVER violated!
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

    # B07: When hidden_size is divisible by 64, align cluster tail sizes to multiples of 64
    # (promoting remainder or tiny tails `< 64` to exact head if still within budget) so exact
    # DP GCD across clusters stays large (`>= 64 * rank_delta`) without any approximation!
    if d >= 64 and d % 64 == 0:
        for i in range(c):
            t_i = sizes[i] - heads[i]
            rem64 = t_i % 64
            if t_i > 0 and rem64 > 0:
                cand_h = heads[i] + rem64
                if cand_h <= sizes[i]:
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

    # Ensure residual ranks themselves fit inside budget
    while _cur_params() > max_vp and any(u > 0 for u in res_ranks):
        for i in range(c):
            if res_ranks[i] > 0:
                res_ranks[i] = max(0, res_ranks[i] - 1)

    # Round-robin allocate tied rank steps across clusters with nonzero tails until budget saturated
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
            if step <= 0:
                continue
            delta_p = (tails[i] + d) * step
            if _cur_params() + delta_p <= max_vp:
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


@dataclass(frozen=True)
class MinimaxVocabConfigV80:
    """Configuration for the v8.0 Minimax Multi-Domain / Multi-Script Vocabulary Compiler."""

    vocab_chunk_size: int = 4096
    context_chunk_size: int = 256
    lambda_out: float = 1.0
    lambda_in: float = 0.05
    lambda_prior: float = 1e-6
    output_fisher_mode: str = "upper"  # "upper" (P/N_d) or "diag" ((P-Q)/N_d)
    hidden_metric_reg: float = 1e-6
    jacobi_sweeps: Optional[int] = None
    eig_residual_tol: float = 1e-6
    eig_orth_tol: float = 1e-6
    hedge_rounds: int = 16
    hedge_eta: Optional[float] = None
    hedge_loss_scale_cap: float = 10.0
    exact_dp_max_bins: int = 65536
    fit_tail_bias: bool = True
    tail_bias_prior_eps: float = 1e-12
    tail_bias_clip: float = 8.0
    decomp_abs_tol: float = 1e-9
    decomp_rel_tol: float = 1e-7

    def validate(self, *, vocab_size: Optional[int] = None) -> None:
        _check_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)
        _check_int(self.context_chunk_size, "context_chunk_size", min_val=1)
        _check_float(self.lambda_out, "lambda_out", min_val=0.0)
        _check_float(self.lambda_in, "lambda_in", min_val=0.0)
        _check_float(self.lambda_prior, "lambda_prior", min_val=0.0, strict_min=True)
        if self.output_fisher_mode not in ("upper", "diag"):
            raise ValueError(f"output_fisher_mode must be 'upper' or 'diag', got {self.output_fisher_mode!r}")
        _check_float(self.hidden_metric_reg, "hidden_metric_reg", min_val=0.0, strict_min=True)
        if self.jacobi_sweeps is not None:
            _check_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1, max_val=256)
        _check_float(self.eig_residual_tol, "eig_residual_tol", min_val=0.0, strict_min=True)
        _check_float(self.eig_orth_tol, "eig_orth_tol", min_val=0.0, strict_min=True)
        _check_int(self.hedge_rounds, "hedge_rounds", min_val=1, max_val=1024)
        if self.hedge_eta is not None:
            _check_float(self.hedge_eta, "hedge_eta", min_val=0.0, strict_min=True)
        _check_float(self.hedge_loss_scale_cap, "hedge_loss_scale_cap", min_val=1e-6, strict_min=True)
        _check_int(self.exact_dp_max_bins, "exact_dp_max_bins", min_val=1, max_val=1_000_000)
        _check_bool(self.fit_tail_bias, "fit_tail_bias")
        _check_float(self.tail_bias_prior_eps, "tail_bias_prior_eps", min_val=0.0, strict_min=True)
        _check_float(self.tail_bias_clip, "tail_bias_clip", min_val=0.0, strict_min=True)
        _check_float(self.decomp_abs_tol, "decomp_abs_tol", min_val=0.0, strict_min=True)
        _check_float(self.decomp_rel_tol, "decomp_rel_tol", min_val=0.0, strict_min=True)
        if vocab_size is not None:
            _check_int(vocab_size, "vocab_size", min_val=2)


# =============================================================================
# 2. Deterministic Host-Once Unicode Script & Cluster Classifier (§4.2)
# =============================================================================

_CODE_STRUCTURAL_CHARS = frozenset("{}[]()<>=+-*/%&|^~:;,.!?@#$\\_`\"'")
_CODE_KEYWORDS = frozenset(
    {
        "def", "return", "class", "import", "from", "lambda", "yield", "async", "await",
        "elif", "except", "finally", "while", "for", "break", "continue", "pass", "raise",
        "assert", "None", "True", "False", "null", "true", "false", "const", "let", "var",
        "function", "struct", "impl", "pub", "fn", "int", "float", "str", "bool", "dict",
        "list", "tuple", "set", "len", "range", "sum", "min", "max", "abs", "print",
        "self", "cls", "init", "main", "json", "http", "https", "utf", "sql", "select",
    }
)


PINNED_UNICODE_SCRIPT_TABLE_VERSION_V80 = "Unicode-16.0.0-Scripts+ScriptExtensions-disjoint-exact"

# Exact, strictly disjoint, sorted intervals generated directly from official Unicode 16.0.0
# `Scripts.txt` + `ScriptExtensions.txt` (`§4.2`, `R3-07`, zero overlaps across all 1,114,112 code points!).
# Bucket codes: 0=latin_ascii, 1=latin_ext, 2=greek, 3=cyrillic, 4=arabic, 5=hebrew, 6=devanagari, 7=indic_other, 8=cjk.
_UNICODE16_BUCKET_NAMES_V80: Tuple[str, ...] = (
    "latin_ascii", "latin_ext", "greek", "cyrillic", "arabic", "hebrew", "devanagari", "indic_other", "cjk",
)
_UNICODE16_SCRIPT_INTERVALS_V80: Tuple[Tuple[int, int, int], ...] = (
    (0x0041,0x005A,0), (0x0061,0x007A,0), (0x00AA,0x00AA,1), (0x00BA,0x00BA,1), (0x00C0,0x00D6,1), (0x00D8,0x00F6,1),
    (0x00F8,0x02B8,1), (0x02E0,0x02E4,1), (0x02EA,0x02EB,8), (0x0342,0x0342,2), (0x0345,0x0345,2), (0x0363,0x036F,1),
    (0x0370,0x0373,2), (0x0375,0x0377,2), (0x037A,0x037D,2), (0x037F,0x037F,2), (0x0384,0x0384,2), (0x0386,0x0386,2),
    (0x0388,0x038A,2), (0x038C,0x038C,2), (0x038E,0x03A1,2), (0x03A3,0x03E1,2), (0x03F0,0x03FF,2), (0x0400,0x0484,3),
    (0x0487,0x052F,3), (0x0591,0x05C7,5), (0x05D0,0x05EA,5), (0x05EF,0x05F4,5), (0x0600,0x0604,4), (0x0606,0x060B,4),
    (0x060D,0x061A,4), (0x061C,0x061E,4), (0x0620,0x063F,4), (0x0641,0x064A,4), (0x0656,0x066F,4), (0x0671,0x06DC,4),
    (0x06DE,0x06FF,4), (0x0750,0x077F,4), (0x0870,0x088E,4), (0x0890,0x0891,4), (0x0897,0x08E1,4), (0x08E3,0x08FF,4),
    (0x0900,0x0950,6), (0x0955,0x0963,6), (0x0966,0x097F,6), (0x0980,0x0983,7), (0x0985,0x098C,7), (0x098F,0x0990,7),
    (0x0993,0x09A8,7), (0x09AA,0x09B0,7), (0x09B2,0x09B2,7), (0x09B6,0x09B9,7), (0x09BC,0x09C4,7), (0x09C7,0x09C8,7),
    (0x09CB,0x09CE,7), (0x09D7,0x09D7,7), (0x09DC,0x09DD,7), (0x09DF,0x09E3,7), (0x09E6,0x09FE,7), (0x0A01,0x0A03,7),
    (0x0A05,0x0A0A,7), (0x0A0F,0x0A10,7), (0x0A13,0x0A28,7), (0x0A2A,0x0A30,7), (0x0A32,0x0A33,7), (0x0A35,0x0A36,7),
    (0x0A38,0x0A39,7), (0x0A3C,0x0A3C,7), (0x0A3E,0x0A42,7), (0x0A47,0x0A48,7), (0x0A4B,0x0A4D,7), (0x0A51,0x0A51,7),
    (0x0A59,0x0A5C,7), (0x0A5E,0x0A5E,7), (0x0A66,0x0A76,7), (0x0A81,0x0A83,7), (0x0A85,0x0A8D,7), (0x0A8F,0x0A91,7),
    (0x0A93,0x0AA8,7), (0x0AAA,0x0AB0,7), (0x0AB2,0x0AB3,7), (0x0AB5,0x0AB9,7), (0x0ABC,0x0AC5,7), (0x0AC7,0x0AC9,7),
    (0x0ACB,0x0ACD,7), (0x0AD0,0x0AD0,7), (0x0AE0,0x0AE3,7), (0x0AE6,0x0AF1,7), (0x0AF9,0x0AFF,7), (0x0B01,0x0B03,7),
    (0x0B05,0x0B0C,7), (0x0B0F,0x0B10,7), (0x0B13,0x0B28,7), (0x0B2A,0x0B30,7), (0x0B32,0x0B33,7), (0x0B35,0x0B39,7),
    (0x0B3C,0x0B44,7), (0x0B47,0x0B48,7), (0x0B4B,0x0B4D,7), (0x0B55,0x0B57,7), (0x0B5C,0x0B5D,7), (0x0B5F,0x0B63,7),
    (0x0B66,0x0B77,7), (0x0B82,0x0B83,7), (0x0B85,0x0B8A,7), (0x0B8E,0x0B90,7), (0x0B92,0x0B95,7), (0x0B99,0x0B9A,7),
    (0x0B9C,0x0B9C,7), (0x0B9E,0x0B9F,7), (0x0BA3,0x0BA4,7), (0x0BA8,0x0BAA,7), (0x0BAE,0x0BB9,7), (0x0BBE,0x0BC2,7),
    (0x0BC6,0x0BC8,7), (0x0BCA,0x0BCD,7), (0x0BD0,0x0BD0,7), (0x0BD7,0x0BD7,7), (0x0BE6,0x0BFA,7), (0x0C00,0x0C0C,7),
    (0x0C0E,0x0C10,7), (0x0C12,0x0C28,7), (0x0C2A,0x0C39,7), (0x0C3C,0x0C44,7), (0x0C46,0x0C48,7), (0x0C4A,0x0C4D,7),
    (0x0C55,0x0C56,7), (0x0C58,0x0C5A,7), (0x0C5D,0x0C5D,7), (0x0C60,0x0C63,7), (0x0C66,0x0C6F,7), (0x0C77,0x0C8C,7),
    (0x0C8E,0x0C90,7), (0x0C92,0x0CA8,7), (0x0CAA,0x0CB3,7), (0x0CB5,0x0CB9,7), (0x0CBC,0x0CC4,7), (0x0CC6,0x0CC8,7),
    (0x0CCA,0x0CCD,7), (0x0CD5,0x0CD6,7), (0x0CDD,0x0CDE,7), (0x0CE0,0x0CE3,7), (0x0CE6,0x0CEF,7), (0x0CF1,0x0CF3,7),
    (0x0D00,0x0D0C,7), (0x0D0E,0x0D10,7), (0x0D12,0x0D44,7), (0x0D46,0x0D48,7), (0x0D4A,0x0D4F,7), (0x0D54,0x0D63,7),
    (0x0D66,0x0D7F,7), (0x0D81,0x0D83,7), (0x0D85,0x0D96,7), (0x0D9A,0x0DB1,7), (0x0DB3,0x0DBB,7), (0x0DBD,0x0DBD,7),
    (0x0DC0,0x0DC6,7), (0x0DCA,0x0DCA,7), (0x0DCF,0x0DD4,7), (0x0DD6,0x0DD6,7), (0x0DD8,0x0DDF,7), (0x0DE6,0x0DEF,7),
    (0x0DF2,0x0DF4,7), (0x1100,0x11FF,8), (0x1C80,0x1C8A,3), (0x1CD1,0x1CD1,6), (0x1CD4,0x1CD4,6), (0x1CDB,0x1CDB,6),
    (0x1CDE,0x1CDF,6), (0x1CE2,0x1CE8,6), (0x1CEB,0x1CEC,6), (0x1CEE,0x1CF1,6), (0x1CF7,0x1CF7,7), (0x1D00,0x1D25,1),
    (0x1D26,0x1D2A,2), (0x1D2B,0x1D2B,3), (0x1D2C,0x1D5C,1), (0x1D5D,0x1D61,2), (0x1D62,0x1D65,1), (0x1D66,0x1D6A,2),
    (0x1D6B,0x1D77,1), (0x1D78,0x1D78,3), (0x1D79,0x1DBE,1), (0x1DBF,0x1DC1,2), (0x1E00,0x1EFF,1), (0x1F00,0x1F15,2),
    (0x1F18,0x1F1D,2), (0x1F20,0x1F45,2), (0x1F48,0x1F4D,2), (0x1F50,0x1F57,2), (0x1F59,0x1F59,2), (0x1F5B,0x1F5B,2),
    (0x1F5D,0x1F5D,2), (0x1F5F,0x1F7D,2), (0x1F80,0x1FB4,2), (0x1FB6,0x1FC4,2), (0x1FC6,0x1FD3,2), (0x1FD6,0x1FDB,2),
    (0x1FDD,0x1FEF,2), (0x1FF2,0x1FF4,2), (0x1FF6,0x1FFE,2), (0x2071,0x2071,1), (0x207F,0x207F,1), (0x2090,0x209C,1),
    (0x2126,0x2126,2), (0x212A,0x212B,1), (0x2132,0x2132,1), (0x214E,0x214E,1), (0x2160,0x2188,1), (0x2C60,0x2C7F,1),
    (0x2DE0,0x2DFF,3), (0x2E80,0x2E99,8), (0x2E9B,0x2EF3,8), (0x2F00,0x2FD5,8), (0x3003,0x3003,8), (0x3005,0x3007,8),
    (0x3013,0x3013,8), (0x301C,0x301F,8), (0x3021,0x3035,8), (0x3037,0x303F,8), (0x3041,0x3096,8), (0x3099,0x30FA,8),
    (0x30FC,0x30FF,8), (0x3105,0x312F,8), (0x3131,0x318E,8), (0x3190,0x31E5,8), (0x31F0,0x321E,8), (0x3220,0x3247,8),
    (0x3260,0x327E,8), (0x3280,0x32B0,8), (0x32C0,0x32CB,8), (0x32D0,0x3370,8), (0x337B,0x337F,8), (0x33E0,0x33FE,8),
    (0x3400,0x4DBF,8), (0x4E00,0x9FFF,8), (0xA640,0xA69F,3), (0xA722,0xA787,1), (0xA78B,0xA7CD,1), (0xA7D0,0xA7D1,1),
    (0xA7D3,0xA7D3,1), (0xA7D5,0xA7DC,1), (0xA7F2,0xA7FF,1), (0xA8E0,0xA8FF,6), (0xA960,0xA97C,8), (0xAB30,0xAB5A,1),
    (0xAB5C,0xAB64,1), (0xAB65,0xAB65,2), (0xAB66,0xAB69,1), (0xAC00,0xD7A3,8), (0xD7B0,0xD7C6,8), (0xD7CB,0xD7FB,8),
    (0xF900,0xFA6D,8), (0xFA70,0xFAD9,8), (0xFB00,0xFB06,1), (0xFB1D,0xFB36,5), (0xFB38,0xFB3C,5), (0xFB3E,0xFB3E,5),
    (0xFB40,0xFB41,5), (0xFB43,0xFB44,5), (0xFB46,0xFB4F,5), (0xFB50,0xFBC2,4), (0xFBD3,0xFD3D,4), (0xFD40,0xFD8F,4),
    (0xFD92,0xFDC7,4), (0xFDCF,0xFDCF,4), (0xFDF0,0xFDFF,4), (0xFE2E,0xFE2F,3), (0xFE45,0xFE46,8), (0xFE70,0xFE74,4),
    (0xFE76,0xFEFC,4), (0xFF21,0xFF3A,1), (0xFF41,0xFF5A,1), (0xFF66,0xFFBE,8), (0xFFC2,0xFFC7,8), (0xFFCA,0xFFCF,8),
    (0xFFD2,0xFFD7,8), (0xFFDA,0xFFDC,8), (0x10140,0x1018E,2), (0x101A0,0x101A0,2), (0x10780,0x10785,1), (0x10787,0x107B0,1),
    (0x107B2,0x107BA,1), (0x10E60,0x10E7E,4), (0x10EC2,0x10EC4,4), (0x10EFC,0x10EFF,4), (0x111E1,0x111F4,7), (0x11B00,0x11B09,6),
    (0x11FC0,0x11FF1,7), (0x11FFF,0x11FFF,7), (0x16FE2,0x16FE3,8), (0x16FF0,0x16FF1,8), (0x1AFF0,0x1AFF3,8), (0x1AFF5,0x1AFFB,8),
    (0x1AFFD,0x1AFFE,8), (0x1B000,0x1B122,8), (0x1B132,0x1B132,8), (0x1B150,0x1B152,8), (0x1B155,0x1B155,8), (0x1B164,0x1B167,8),
    (0x1D200,0x1D245,2), (0x1D360,0x1D371,8), (0x1DF00,0x1DF1E,1), (0x1DF25,0x1DF2A,1), (0x1E030,0x1E06D,3), (0x1E08F,0x1E08F,3),
    (0x1EE00,0x1EE03,4), (0x1EE05,0x1EE1F,4), (0x1EE21,0x1EE22,4), (0x1EE24,0x1EE24,4), (0x1EE27,0x1EE27,4), (0x1EE29,0x1EE32,4),
    (0x1EE34,0x1EE37,4), (0x1EE39,0x1EE39,4), (0x1EE3B,0x1EE3B,4), (0x1EE42,0x1EE42,4), (0x1EE47,0x1EE47,4), (0x1EE49,0x1EE49,4),
    (0x1EE4B,0x1EE4B,4), (0x1EE4D,0x1EE4F,4), (0x1EE51,0x1EE52,4), (0x1EE54,0x1EE54,4), (0x1EE57,0x1EE57,4), (0x1EE59,0x1EE59,4),
    (0x1EE5B,0x1EE5B,4), (0x1EE5D,0x1EE5D,4), (0x1EE5F,0x1EE5F,4), (0x1EE61,0x1EE62,4), (0x1EE64,0x1EE64,4), (0x1EE67,0x1EE6A,4),
    (0x1EE6C,0x1EE72,4), (0x1EE74,0x1EE77,4), (0x1EE79,0x1EE7C,4), (0x1EE7E,0x1EE7E,4), (0x1EE80,0x1EE89,4), (0x1EE8B,0x1EE9B,4),
    (0x1EEA1,0x1EEA3,4), (0x1EEA5,0x1EEA9,4), (0x1EEAB,0x1EEBB,4), (0x1EEF0,0x1EEF1,4), (0x1F200,0x1F200,8), (0x1F250,0x1F251,8),
    (0x20000,0x2A6DF,8), (0x2A700,0x2B739,8), (0x2B740,0x2B81D,8), (0x2B820,0x2CEA1,8), (0x2CEB0,0x2EBE0,8), (0x2EBF0,0x2EE5D,8),
    (0x2F800,0x2FA1D,8), (0x30000,0x3134A,8), (0x31350,0x323AF,8),
)
_UNICODE16_INTERVAL_STARTS_V80: Tuple[int, ...] = tuple(iv[0] for iv in _UNICODE16_SCRIPT_INTERVALS_V80)


def _classify_codepoint_script_v80(cp: int) -> str:
    """Exact O(log N) binary-search lookup against pinned disjoint Unicode 16.0.0 `Scripts.txt` +
    `ScriptExtensions.txt` intervals (`§4.2`, `R3-07`). Common/Inherited/unmapped code points return `'neutral'`."""
    idx = bisect_right(_UNICODE16_INTERVAL_STARTS_V80, cp) - 1
    if idx >= 0:
        lo, hi, b_code = _UNICODE16_SCRIPT_INTERVALS_V80[idx]
        if lo <= cp <= hi:
            return _UNICODE16_BUCKET_NAMES_V80[b_code]
    return "neutral"


def _is_code_math_json_token_v80(text: str) -> bool:
    """Documented deterministic ASCII structural rule separating code/math/JSON tokens (`§4.2`)."""
    if not text:
        return False
    stripped = text.strip()
    if not stripped:
        # Multi-space indentation or newline+indent is structural for code/JSON
        return ("\n" in text) or ("\t" in text) or (len(text) >= 2 and set(text) == {" "})
    if not stripped.isascii():
        return False
    if stripped in _CODE_KEYWORDS:
        return True
    if any(ch in _CODE_STRUCTURAL_CHARS for ch in stripped):
        return True
    if stripped.isdigit():
        return True
    if "_" in stripped:
        return True
    # camelCase identifier heuristic (e.g., `getElement`, `maxVal`)
    if any(c.islower() for c in stripped) and any(c.isupper() for c in stripped[1:]):
        return True
    return False


def classify_token_string_v80(
    text: str,
    *,
    is_special: bool = False,
    is_byte_fallback: bool = False,
) -> Tuple[int, int, bool]:
    """Deterministically map one decoded token string to `(architecture_cluster_id, reporting_script_id, is_mixed_script)`.

    Architecture clusters (`CANONICAL_CLUSTERS_V80`):
      0: latin_prose
      1: code_math_json
      2: cjk
      3: cyrillic_greek_ext_latin
      4: arabic_hebrew_indic
      5: other_rare_byte

    Reporting scripts (`CANONICAL_SCRIPTS_V80`):
      0: latin
      1: cjk
      2: cyrillic
      3: arabic
      4: devanagari
      5: other
    """
    if is_special or is_byte_fallback or ("\ufffd" in text):
        return 5, 5, False

    counts: Dict[str, int] = {}
    for ch in text:
        sc = _classify_codepoint_script_v80(ord(ch))
        if sc != "neutral":
            counts[sc] = counts.get(sc, 0) + 1

    # Collapse fine script buckets into reporting scripts with deterministic tie-breaking
    rep_counts: Dict[int, int] = {}
    for sc, cnt in counts.items():
        if sc in ("latin_ascii", "latin_ext"):
            rep_counts[0] = rep_counts.get(0, 0) + cnt
        elif sc == "cjk":
            rep_counts[1] = rep_counts.get(1, 0) + cnt
        elif sc == "cyrillic":
            rep_counts[2] = rep_counts.get(2, 0) + cnt
        elif sc == "arabic":
            rep_counts[3] = rep_counts.get(3, 0) + cnt
        elif sc == "devanagari":
            rep_counts[4] = rep_counts.get(4, 0) + cnt
        else:
            rep_counts[5] = rep_counts.get(5, 0) + cnt

    is_mixed = len(rep_counts) > 1
    if len(rep_counts) == 0:
        # Pure symbols/digits/whitespace/punctuation
        if _is_code_math_json_token_v80(text):
            return 1, 5, False
        return 5, 5, False

    # Deterministic tie-breaking: highest count, then lowest script index
    best_rep = sorted(rep_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    best_fine = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    if best_fine == "cjk":
        arch_c = 2
    elif best_fine in ("cyrillic", "greek", "latin_ext"):
        arch_c = 3
    elif best_fine in ("arabic", "hebrew", "devanagari", "indic_other"):
        arch_c = 4
    elif best_fine == "latin_ascii":
        arch_c = 1 if _is_code_math_json_token_v80(text) else 0
    else:
        arch_c = 5
    return arch_c, best_rep, is_mixed


@dataclass
class VocabTaxonomyV80:
    """Host-built once, GPU-resident integer routing & multi-axis evaluation metadata (`§4.2`)."""

    vocab_size: int
    n_clusters: int
    cluster_names: Tuple[str, ...]
    script_names: Tuple[str, ...]
    cluster_sizes: Tuple[int, ...]
    cluster_id: torch.Tensor       # int64[V]
    script_id: torch.Tensor        # int64[V]
    frequency_bin: torch.Tensor    # int64[V] in 0..9
    joint_group_id: torch.Tensor   # int64[V] = 10 * script_id + frequency_bin in 0..59
    is_special: torch.Tensor       # bool[V]
    is_byte_fallback: torch.Tensor # bool[V]
    is_mixed_script: torch.Tensor  # bool[V]
    cluster_token_ids: Tuple[torch.Tensor, ...]  # per-cluster global token IDs sorted by ref freq desc
    taxonomy_sha256: str

    def validate_dtypes(self) -> None:
        """Enforce strict integer routing and boolean flag dtypes (`R2-08`, zero fractional truncation!)."""
        for name, t in (
            ("cluster_id", self.cluster_id),
            ("script_id", self.script_id),
            ("frequency_bin", self.frequency_bin),
            ("joint_group_id", self.joint_group_id),
        ):
            if t.dtype not in _INT_DTYPES:
                raise ValueError(f"taxonomy.{name} must have integer dtype, got {t.dtype}")
        for name, t in (
            ("is_special", self.is_special),
            ("is_byte_fallback", self.is_byte_fallback),
            ("is_mixed_script", self.is_mixed_script),
        ):
            if t.dtype != torch.bool:
                raise ValueError(f"taxonomy.{name} must have torch.bool dtype, got {t.dtype}")
        for c_i, c_ids in enumerate(self.cluster_token_ids):
            if c_ids.dtype not in _INT_DTYPES:
                raise ValueError(f"taxonomy.cluster_token_ids[{c_i}] must have integer dtype, got {c_ids.dtype}")


    def to(self, device: torch.device | str) -> "VocabTaxonomyV80":
        dev = torch.device(device)
        return VocabTaxonomyV80(
            vocab_size=self.vocab_size,
            n_clusters=self.n_clusters,
            cluster_names=self.cluster_names,
            script_names=self.script_names,
            cluster_sizes=self.cluster_sizes,
            cluster_id=self.cluster_id.to(dev),
            script_id=self.script_id.to(dev),
            frequency_bin=self.frequency_bin.to(dev),
            joint_group_id=self.joint_group_id.to(dev),
            is_special=self.is_special.to(dev),
            is_byte_fallback=self.is_byte_fallback.to(dev),
            is_mixed_script=self.is_mixed_script.to(dev),
            cluster_token_ids=tuple(t.to(dev) for t in self.cluster_token_ids),
            taxonomy_sha256=self.taxonomy_sha256,
        )


def _compute_taxonomy_sha256_v80(
    vocab_size: int,
    cluster_names: Sequence[str],
    cluster_token_ids: Sequence[torch.Tensor],
    *,
    base_digest: str = "",
) -> str:
    """Compute a genuine 64-character SHA-256 hex digest over effective cluster routing metadata (`N02`)."""
    h = hashlib.sha256()
    h.update(f"v80_tax:{PINNED_UNICODE_SCRIPT_TABLE_VERSION_V80}:{vocab_size}:{base_digest}:".encode("utf-8"))
    for name, ids in zip(cluster_names, cluster_token_ids):
        h.update(f"|{name}:".encode("utf-8"))
        h.update(",".join(str(int(x)) for x in ids.detach().to("cpu").tolist()).encode("utf-8"))
    return h.hexdigest()


def build_vocab_taxonomy_v80(
    vocab_size: int,
    *,
    tokenizer: Optional[Any] = None,
    token_strings: Optional[Sequence[str]] = None,
    special_ids: Optional[Iterable[int]] = None,
    reference_counts: Optional[Sequence[float]] = None,
    device: torch.device | str = "cpu",
) -> VocabTaxonomyV80:
    """Build deterministic one-time host vocabulary taxonomy (`§4.2`) and upload integer metadata
    once to `device`.

    - Supports either an HF tokenizer OR an explicit `token_strings` sequence of length `vocab_size`.
    - Frequency deciles (`0..9`, `0` = most frequent) are frozen from `reference_counts` (independent
      of held-out test labels!) with deterministic stable `(count_desc, token_id_asc)` tie-breaking.
    """
    v_size = _check_int(vocab_size, "vocab_size", min_val=2)
    if (tokenizer is None) == (token_strings is None):
        raise ValueError("Provide exactly one of `tokenizer` or `token_strings`")
    if token_strings is not None and len(token_strings) != v_size:
        raise ValueError(f"len(token_strings)={len(token_strings)} != vocab_size={v_size}")

    spec_set = (
        set(_check_int(x, "special_ids element", min_val=0) for x in special_ids)
        if special_ids is not None
        else set()
    )
    if tokenizer is not None:
        raw_spec = getattr(tokenizer, "all_special_ids", ())
        for sid in raw_spec:
            if isinstance(sid, int) and 0 <= sid < v_size:
                spec_set.add(int(sid))

    c_ids = [0] * v_size
    s_ids = [0] * v_size
    sp_flags = [False] * v_size
    bf_flags = [False] * v_size
    mx_flags = [False] * v_size

    def _is_byte_marker(s: str) -> bool:
        if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            hx = s[3:5]
            return all(ch in "0123456789abcdefABCDEF" for ch in hx)
        return False

    for vid in range(v_size):
        is_sp = vid in spec_set
        if token_strings is not None:
            txt = str(token_strings[vid])
            is_bf = ("\ufffd" in txt) or _is_byte_marker(txt)
        else:
            try:
                txt = str(tokenizer.decode([vid], skip_special_tokens=False, clean_up_tokenization_spaces=False))
            except TypeError:
                txt = str(tokenizer.decode([vid], skip_special_tokens=False))
            except Exception:
                txt = ""
            is_bf = ("\ufffd" in txt) or _is_byte_marker(txt) or (len(txt) == 0 and not is_sp)
        arch_c, rep_s, is_mx = classify_token_string_v80(txt, is_special=is_sp, is_byte_fallback=is_bf)
        c_ids[vid] = arch_c
        s_ids[vid] = rep_s
        sp_flags[vid] = is_sp
        bf_flags[vid] = is_bf
        mx_flags[vid] = is_mx

    # Reference frequency deciles (0 = highest frequency, 9 = lowest frequency) with stable tie-break
    if reference_counts is not None:
        if len(reference_counts) != v_size:
            raise ValueError(f"len(reference_counts)={len(reference_counts)} != vocab_size={v_size}")
        ref_vals = [float(x) for x in reference_counts]
        if any(not math.isfinite(x) or x < 0.0 for x in ref_vals):
            raise ValueError("reference_counts must be finite and >= 0")
    else:
        # Deterministic fallback order when no reference corpus is supplied (token_id ascending = rank)
        ref_vals = [float(v_size - vid) for vid in range(v_size)]

    rank_order = sorted(range(v_size), key=lambda vid: (-ref_vals[vid], vid))
    freq_bins = [0] * v_size
    for rank_pos, vid in enumerate(rank_order):
        freq_bins[vid] = min(NUM_FREQ_DECILES_V80 - 1, (rank_pos * NUM_FREQ_DECILES_V80) // v_size)

    joint_ids = [NUM_FREQ_DECILES_V80 * s_ids[vid] + freq_bins[vid] for vid in range(v_size)]

    n_clusters = len(CANONICAL_CLUSTERS_V80)
    per_cluster_lists: List[List[int]] = [[] for _ in range(n_clusters)]
    for vid in rank_order:
        per_cluster_lists[c_ids[vid]].append(vid)
    cluster_sizes = tuple(len(lst) for lst in per_cluster_lists)
    assert sum(cluster_sizes) == v_size

    h = hashlib.sha256()
    h.update(f"V={v_size}|C={n_clusters}|".encode("utf-8"))
    h.update(bytes(c_ids))
    h.update(bytes(s_ids))
    h.update(bytes(freq_bins))
    h.update(bytes(int(x) for x in sp_flags))
    h.update(bytes(int(x) for x in bf_flags))
    h.update(bytes(int(x) for x in mx_flags))
    # B24: Include within-decile exact token ordering in taxonomy SHA-256!
    h.update(b"|order|")
    for vid in rank_order:
        h.update(int(vid).to_bytes(4, "little", signed=False))
    tax_sha = h.hexdigest()

    dev = torch.device(device)
    return VocabTaxonomyV80(
        vocab_size=v_size,
        n_clusters=n_clusters,
        cluster_names=CANONICAL_CLUSTERS_V80,
        script_names=CANONICAL_SCRIPTS_V80,
        cluster_sizes=cluster_sizes,
        cluster_id=torch.tensor(c_ids, device=dev, dtype=torch.int64),
        script_id=torch.tensor(s_ids, device=dev, dtype=torch.int64),
        frequency_bin=torch.tensor(freq_bins, device=dev, dtype=torch.int64),
        joint_group_id=torch.tensor(joint_ids, device=dev, dtype=torch.int64),
        is_special=torch.tensor(sp_flags, device=dev, dtype=torch.bool),
        is_byte_fallback=torch.tensor(bf_flags, device=dev, dtype=torch.bool),
        is_mixed_script=torch.tensor(mx_flags, device=dev, dtype=torch.bool),
        cluster_token_ids=tuple(torch.tensor(lst, device=dev, dtype=torch.int64) for lst in per_cluster_lists),
        taxonomy_sha256=tax_sha,
    )


# =============================================================================
# 3. Pure-GPU Stratified Multi-Subspace Vocabulary Module (M1 / M2 / M3)
# =============================================================================


class _StratifiedEmbedWrapperV80(nn.Module):
    """Drop-in `nn.Embedding`-compatible tied input wrapper for 4-arm vocab-swap isolation."""

    def __init__(self, vocab: "StratifiedMultiSubspaceVocabV80") -> None:
        super().__init__()
        self.vocab = vocab

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.vocab.forward_embed(input_ids)


class _StratifiedLmHeadWrapperV80(nn.Module):
    """Drop-in `lm_head` wrapper exposing chunked `< V` readout (forbids dense `[M, V]` forward)."""

    def __init__(self, vocab: "StratifiedMultiSubspaceVocabV80", *, vocab_chunk_size: int = 4096) -> None:
        super().__init__()
        self.vocab = vocab
        self.vocab_chunk_size = _check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)

    def iter_output_logit_tiles(
        self, h_flat: torch.Tensor, *, vocab_chunk_size: Optional[int] = None, compute_dtype: torch.dtype = torch.float64
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        vc = self.vocab_chunk_size if vocab_chunk_size is None else vocab_chunk_size
        yield from self.vocab.iter_output_logit_tiles(h_flat, vocab_chunk_size=vc, compute_dtype=compute_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise RuntimeError(
            "Dense [M, V] forward on _StratifiedLmHeadWrapperV80 is forbidden under #666; "
            "use iter_output_logit_tiles(..., vocab_chunk_size < V) instead."
        )


class StratifiedMultiSubspaceVocabV80(nn.Module):
    """Deployed, zero-padding multi-cluster stratified vocabulary supporting both M1 (tied)
    and M2 (semi-untied per-cluster output residual) + optional tail-only output bias (`§3.16–3.17`).

    All runtime forward paths (`forward_embed`, `iter_output_logit_tiles`) are 100% pure-device
    across `BF16`/`FP16`/`FP32`/`FP64` with ZERO boolean indexing, ZERO `nonzero`, ZERO host syncs,
    and ZERO `[M, V]` logit allocations!"""

    def __init__(
        self,
        plan: StratifiedVocabPlanV80,
        head_global_ids: Sequence[torch.Tensor],
        tail_global_ids: Sequence[torch.Tensor],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        plan.validate()
        self.plan = plan
        self.vocab_size = plan.vocab_size
        self.hidden_size = plan.hidden_size
        self.n_clusters = len(plan.cluster_sizes)
        self.deploy_dtype = dtype
        dev = torch.device(device)

        if len(head_global_ids) != self.n_clusters or len(tail_global_ids) != self.n_clusters:
            raise ValueError("head_global_ids and tail_global_ids must match number of clusters")

        # Build exact bijective routing tables on device without `.item()`
        c_id = torch.full((self.vocab_size,), -1, device=dev, dtype=torch.int64)
        is_h = torch.zeros((self.vocab_size,), device=dev, dtype=torch.bool)
        loc_r = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        seen_cnt = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        ids_in_range = torch.ones((), device=dev, dtype=torch.bool)

        self.head_weights = nn.ParameterList()
        self.tail_u = nn.ParameterList()
        self.tail_b = nn.ParameterList()
        self.res_a = nn.ParameterList()
        self.res_d = nn.ParameterList()
        self.tail_bias = nn.ParameterList()
        self.tail_scale = nn.ParameterList()
        # R3-05: Support exact Candidate A shared tail basis + optional input_mean vector!
        if plan.shared_tail_basis:
            self.shared_tail_b: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros((self.hidden_size, plan.shared_basis_rank), device=dev, dtype=dtype),
                requires_grad=False,
            )
        else:
            self.shared_tail_b = None
        if plan.input_mean:
            self.input_mean_vec: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros((self.hidden_size,), device=dev, dtype=dtype),
                requires_grad=False,
            )
        else:
            self.input_mean_vec = None

        for c in range(self.n_clusters):
            if head_global_ids[c].dtype not in _INT_DTYPES or tail_global_ids[c].dtype not in _INT_DTYPES:
                raise ValueError(
                    f"Cluster {c} routing IDs must have integer dtypes, got "
                    f"head={head_global_ids[c].dtype}, tail={tail_global_ids[c].dtype}"
                )
            h_ids = head_global_ids[c].to(device=dev, dtype=torch.int64).reshape(-1)
            t_ids = tail_global_ids[c].to(device=dev, dtype=torch.int64).reshape(-1)
            h_c = plan.head_sizes[c]
            t_c = plan.tail_sizes[c]
            r_c = plan.tied_ranks[c]
            u_c = plan.residual_ranks[c]
            if int(h_ids.numel()) != h_c or int(t_ids.numel()) != t_c:
                raise ValueError(
                    f"Cluster {c} ID lengths ({int(h_ids.numel())}, {int(t_ids.numel())}) "
                    f"do not match plan ({h_c}, {t_c})"
                )
            h_ok = (h_ids >= 0).all() & (h_ids < self.vocab_size).all() if h_c > 0 else torch.ones((), device=dev, dtype=torch.bool)
            t_ok = (t_ids >= 0).all() & (t_ids < self.vocab_size).all() if t_c > 0 else torch.ones((), device=dev, dtype=torch.bool)
            ids_in_range = ids_in_range & h_ok & t_ok
            h_safe = h_ids.clamp(0, self.vocab_size - 1) if h_c > 0 else h_ids
            t_safe = t_ids.clamp(0, self.vocab_size - 1) if t_c > 0 else t_ids
            self.register_buffer(f"head_ids_{c}", h_safe)
            self.register_buffer(f"tail_ids_{c}", t_safe)

            if h_c > 0:
                c_id.scatter_(0, h_safe, torch.full((h_c,), c, device=dev, dtype=torch.int64))
                is_h.scatter_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.bool))
                loc_r.scatter_(0, h_safe, torch.arange(h_c, device=dev, dtype=torch.int64))
                seen_cnt.scatter_add_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.int64))
            if t_c > 0:
                c_id.scatter_(0, t_safe, torch.full((t_c,), c, device=dev, dtype=torch.int64))
                is_h.scatter_(0, t_safe, torch.zeros((t_c,), device=dev, dtype=torch.bool))
                loc_r.scatter_(0, t_safe, torch.arange(t_c, device=dev, dtype=torch.int64))
                seen_cnt.scatter_add_(0, t_safe, torch.ones((t_c,), device=dev, dtype=torch.int64))

            self.head_weights.append(nn.Parameter(torch.zeros((h_c, self.hidden_size), device=dev, dtype=dtype), requires_grad=False))
            self.tail_u.append(nn.Parameter(torch.zeros((t_c, r_c), device=dev, dtype=dtype), requires_grad=False))
            b_cols = 0 if plan.shared_tail_basis else r_c
            self.tail_b.append(nn.Parameter(torch.zeros((self.hidden_size, b_cols), device=dev, dtype=dtype), requires_grad=False))
            self.res_a.append(nn.Parameter(torch.zeros((t_c, u_c), device=dev, dtype=dtype), requires_grad=False))
            self.res_d.append(nn.Parameter(torch.zeros((self.hidden_size, u_c), device=dev, dtype=dtype), requires_grad=False))
            tb_len = t_c if (plan.tail_bias and t_c > 0) else 0
            self.tail_bias.append(nn.Parameter(torch.zeros((tb_len,), device=dev, dtype=dtype), requires_grad=False))
            ts_len = t_c if (plan.tail_scale and t_c > 0) else 0
            self.tail_scale.append(nn.Parameter(torch.ones((ts_len,), device=dev, dtype=dtype), requires_grad=False))

        self.register_buffer("cluster_id", c_id)
        self.register_buffer("is_head", is_h)
        self.register_buffer("local_row", loc_r)
        self.register_buffer("routing_bijective_ok", ids_in_range & (seen_cnt == 1).all())
        self.register_buffer("last_embed_ids_valid", torch.ones((), device=dev, dtype=torch.bool))

    def _cluster_basis(self, c: int) -> torch.Tensor:
        r_c = self.plan.tied_ranks[c]
        if self.shared_tail_b is not None:
            return self.shared_tail_b[:, :r_c]
        return self.tail_b[c]

    @torch.no_grad()
    def verify_live_routing_bijective_device(self) -> torch.Tensor:
        """Pure-device dynamic re-verification of FULL forward<->inverse routing consistency (`R2-08`/`R3-03`):
        catches duplicate global IDs, OOB IDs, AND any post-construction mutation of `cluster_id`,
        `is_head`, `local_row`, or reversed/swapped `head_ids`/`tail_ids`!"""
        dev = self.cluster_id.device
        seen = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        exp_cid = torch.full((self.vocab_size,), -1, device=dev, dtype=torch.int64)
        exp_is_h = torch.zeros((self.vocab_size,), device=dev, dtype=torch.bool)
        exp_loc = torch.zeros((self.vocab_size,), device=dev, dtype=torch.int64)
        ok = self.routing_bijective_ok.to(device=dev, dtype=torch.bool)
        for c in range(self.n_clusters):
            h_ids = self.get_head_ids(c)
            t_ids = self.get_tail_ids(c)
            h_c = self.plan.head_sizes[c]
            t_c = self.plan.tail_sizes[c]
            if int(h_ids.numel()) != h_c or int(t_ids.numel()) != t_c:
                return torch.zeros((), device=dev, dtype=torch.bool)
            if h_c > 0:
                ok = ok & ((h_ids >= 0) & (h_ids < self.vocab_size)).all()
                h_safe = h_ids.clamp(0, self.vocab_size - 1)
                seen.scatter_add_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.int64))
                exp_cid.scatter_(0, h_safe, torch.full((h_c,), c, device=dev, dtype=torch.int64))
                exp_is_h.scatter_(0, h_safe, torch.ones((h_c,), device=dev, dtype=torch.bool))
                exp_loc.scatter_(0, h_safe, torch.arange(h_c, device=dev, dtype=torch.int64))
            if t_c > 0:
                ok = ok & ((t_ids >= 0) & (t_ids < self.vocab_size)).all()
                t_safe = t_ids.clamp(0, self.vocab_size - 1)
                seen.scatter_add_(0, t_safe, torch.ones((t_c,), device=dev, dtype=torch.int64))
                exp_cid.scatter_(0, t_safe, torch.full((t_c,), c, device=dev, dtype=torch.int64))
                exp_is_h.scatter_(0, t_safe, torch.zeros((t_c,), device=dev, dtype=torch.bool))
                exp_loc.scatter_(0, t_safe, torch.arange(t_c, device=dev, dtype=torch.int64))
        return (
            ok
            & (seen == 1).all()
            & (self.cluster_id == exp_cid).all()
            & (self.is_head == exp_is_h).all()
            & (self.local_row == exp_loc).all()
        )

    @torch.no_grad()
    def verify_deployed_parameters_finite_device(self, row_tile_size: int = 4096) -> torch.Tensor:
        """Pure-device full deployment safety check (`R3-04`): verifies live routing bijectivity,
        finiteness of ALL stored parameter tensors, AND finiteness of tiled reconstructed embeddings
        in actual `deploy_dtype` (catching unused-token overflow in repaired vocabularies!)."""
        ok = self.verify_live_routing_bijective_device()
        if self.shared_tail_b is not None:
            ok = ok & torch.isfinite(self.shared_tail_b).all()
        if self.input_mean_vec is not None:
            ok = ok & torch.isfinite(self.input_mean_vec).all()
        tile = max(1, int(row_tile_size))
        for c in range(self.n_clusters):
            ok = (
                ok
                & torch.isfinite(self.head_weights[c]).all()
                & torch.isfinite(self.tail_u[c]).all()
                & torch.isfinite(self.tail_b[c]).all()
                & torch.isfinite(self.res_a[c]).all()
                & torch.isfinite(self.res_d[c]).all()
                & torch.isfinite(self.tail_bias[c]).all()
                & torch.isfinite(self.tail_scale[c]).all()
            )
            h_c = self.plan.head_sizes[c]
            if h_c > 0 and self.input_mean_vec is not None:
                for lo in range(0, h_c, tile):
                    hi = min(lo + tile, h_c)
                    rec_h = self.head_weights[c][lo:hi] + self.input_mean_vec.unsqueeze(0)
                    ok = ok & torch.isfinite(rec_h).all()
            t_c = self.plan.tail_sizes[c]
            r_c = self.plan.tied_ranks[c]
            if t_c > 0 and r_c > 0:
                b_c = self._cluster_basis(c)
                bt = b_c.transpose(0, 1)
                for lo in range(0, t_c, tile):
                    hi = min(lo + tile, t_c)
                    rec = self.tail_u[c][lo:hi] @ bt
                    if self.input_mean_vec is not None:
                        rec = rec + self.input_mean_vec.unsqueeze(0)
                    ok = ok & torch.isfinite(rec).all()
        return ok

    def get_head_ids(self, cluster_idx: int) -> torch.Tensor:
        return getattr(self, f"head_ids_{cluster_idx}")

    def get_tail_ids(self, cluster_idx: int) -> torch.Tensor:
        return getattr(self, f"tail_ids_{cluster_idx}")

    def parameter_count(self) -> int:
        """Exact deployed parameter count matching `plan.vocab_params` bit-for-bit."""
        tot = 0
        for p in self.parameters():
            tot += int(p.numel())
        return tot

    def as_input_embedding_wrapper(self) -> _StratifiedEmbedWrapperV80:
        return _StratifiedEmbedWrapperV80(self)

    def as_lm_head_wrapper(self, *, vocab_chunk_size: int = 4096) -> _StratifiedLmHeadWrapperV80:
        return _StratifiedLmHeadWrapperV80(self, vocab_chunk_size=vocab_chunk_size)

    @torch.no_grad()
    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Pure-device tied input embedding lookup `E_in` (ZERO boolean indexing, ZERO `nonzero`,
        ZERO host syncs!). Output-only residuals `(res_a, res_d)` and `tail_bias` are strictly
        excluded from `E_in` (`§3.13`)."""
        if input_ids.dtype not in _INT_DTYPES:
            raise ValueError(f"input_ids must have integer dtype, got {input_ids.dtype}")
        orig_shape = tuple(int(s) for s in input_ids.shape)
        dev = self.cluster_id.device
        flat = input_ids.to(device=dev, dtype=torch.int64).reshape(-1)
        # B18 / R2-08: Reject OOB CPU lookup IDs explicitly; track device-side OOB validity on CUDA/FakeTensor!
        ids_in_bounds = (
            ((flat >= 0) & (flat < self.vocab_size)).all()
            if int(flat.numel()) > 0
            else torch.ones((), device=dev, dtype=torch.bool)
        )
        self.last_embed_ids_valid.copy_(ids_in_bounds)
        if type(flat) is torch.Tensor and flat.device.type == "cpu" and int(flat.numel()) > 0:
            if not bool(ids_in_bounds.item()):
                raise IndexError(
                    f"forward_embed input_ids out of range [0, {self.vocab_size - 1}]"
                )
        safe_flat = flat.clamp(0, self.vocab_size - 1)
        cl = self.cluster_id.index_select(0, safe_flat)
        is_h = self.is_head.index_select(0, safe_flat)
        loc = self.local_row.index_select(0, safe_flat)

        out = torch.zeros((int(flat.numel()), self.hidden_size), device=dev, dtype=self.deploy_dtype)
        for c in range(self.n_clusters):
            h_c = self.plan.head_sizes[c]
            t_c = self.plan.tail_sizes[c]
            r_c = self.plan.tied_ranks[c]
            if h_c > 0:
                mh = ((cl == c) & is_h).unsqueeze(-1)
                lh = loc.clamp(0, h_c - 1)
                out = torch.where(mh, self.head_weights[c].index_select(0, lh), out)
            if t_c > 0 and r_c > 0:
                mt = ((cl == c) & (~is_h)).unsqueeze(-1)
                lt = loc.clamp(0, t_c - 1)
                u_sel = self.tail_u[c].index_select(0, lt)
                e_tail = u_sel @ self._cluster_basis(c).transpose(0, 1)
                out = torch.where(mt, e_tail, out)
        # R4-03: Exact Booster-V gauge-centering semantics (`MultiTierTiedVocabV73.embed`):
        # restore `input_mean_vec` on ALL tokens (head AND tail) strictly in input lookup!
        if self.input_mean_vec is not None:
            out = out + self.input_mean_vec.unsqueeze(0)
        return out.reshape(orig_shape + (self.hidden_size,))

    @torch.no_grad()
    def iter_output_logit_tiles(
        self,
        h_flat: torch.Tensor,
        *,
        vocab_chunk_size: int = 4096,
        compute_dtype: torch.dtype = torch.float64,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Yield `(global_ids [tile], logits [M, tile])` across ALL clusters strictly with
        `tile <= eff_chunk < vocab_size` (visiting EVERY vocab ID `0..V-1` exactly once; ZERO `[M, V]` allocs!).
        When `input_mean` gauge-centering is active (`R4-03`), both head and tail parameters are stored in
        centered coordinates `(E - 1 mu^T)` and `tail_scale` multiplies ONLY centered tail logits, matching
        archived `MultiTierTiedVocabV73.iter_lm_head_chunks` bit-for-bit."""
        if h_flat.ndim != 2 or int(h_flat.shape[1]) != self.hidden_size:
            raise ValueError(f"h_flat must have shape [M, {self.hidden_size}], got {tuple(h_flat.shape)}")
        eff_c = _effective_vocab_chunk(vocab_chunk_size, self.vocab_size)
        h_dep = h_flat.to(device=self.cluster_id.device, dtype=self.deploy_dtype)
        h_cmp = h_dep.to(dtype=compute_dtype)

        for c in range(self.n_clusters):
            h_c = self.plan.head_sizes[c]
            t_c = self.plan.tail_sizes[c]
            r_c = self.plan.tied_ranks[c]
            u_c = self.plan.residual_ranks[c]
            h_ids = self.get_head_ids(c)
            t_ids = self.get_tail_ids(c)

            if h_c > 0:
                w_h = self.head_weights[c]
                for lo in range(0, h_c, eff_c):
                    hi = min(lo + eff_c, h_c)
                    z_h = h_cmp @ w_h[lo:hi].to(dtype=compute_dtype).transpose(0, 1)
                    yield h_ids[lo:hi], z_h

            if t_c > 0:
                # Project hidden states ONCE per cluster (M, r_c) and (M, u_c) instead of per tile!
                b_c = self._cluster_basis(c)
                h_proj_t = (h_cmp @ b_c.to(dtype=compute_dtype)) if r_c > 0 else None
                h_proj_r = (h_cmp @ self.res_d[c].to(dtype=compute_dtype)) if u_c > 0 else None
                tb_c = self.tail_bias[c] if (self.plan.tail_bias and int(self.tail_bias[c].numel()) == t_c) else None
                ts_c = self.tail_scale[c] if (self.plan.tail_scale and int(self.tail_scale[c].numel()) == t_c) else None
                for lo in range(0, t_c, eff_c):
                    hi = min(lo + eff_c, t_c)
                    if h_proj_t is not None:
                        z_t = h_proj_t @ self.tail_u[c][lo:hi].to(dtype=compute_dtype).transpose(0, 1)
                    else:
                        z_t = torch.zeros((int(h_cmp.shape[0]), hi - lo), device=h_cmp.device, dtype=compute_dtype)
                    if h_proj_r is not None:
                        z_t = z_t + h_proj_r @ self.res_a[c][lo:hi].to(dtype=compute_dtype).transpose(0, 1)
                    if ts_c is not None:
                        z_t = z_t * ts_c[lo:hi].to(dtype=compute_dtype).unsqueeze(0)
                    if tb_c is not None:
                        z_t = z_t + tb_c[lo:hi].to(dtype=compute_dtype).unsqueeze(0)
                    yield t_ids[lo:hi], z_t


# =============================================================================
# 4. Streamed Multi-Domain Statistics (§4.3) & Pure-GPU Per-Cluster SVD (§4.4)
# =============================================================================


class StreamedMultiDomainStatsV80:
    """Pure-GPU FP64 multi-domain vocabulary statistics accumulator (`§4.3`):
      - `input_count[D, V]` (int64)
      - `p_sum[D, V]` (float64) & `p_sq_sum[D, V]` (float64) via exact two-pass online logaddexp
      - `hidden_gram[D, d, d]` (float64) & `hidden_sum[D, d]` (float64) & `n_tokens[D]` (int64)
      - `device_ok[]` (bool)
    Strictly ZERO `[M, V]` allocations, ZERO `bincount`/`nonzero`, ZERO `.item()` in hot loops!"""

    def __init__(
        self,
        n_domains: int,
        vocab_size: int,
        hidden_size: int,
        *,
        domain_names: Optional[Sequence[str]] = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_domains = _check_int(n_domains, "n_domains", min_val=1)
        self.vocab_size = _check_int(vocab_size, "vocab_size", min_val=2)
        self.hidden_size = _check_int(hidden_size, "hidden_size", min_val=1)
        if domain_names is not None:
            if len(domain_names) != self.n_domains:
                raise ValueError("len(domain_names) must match n_domains")
            self.domain_names = tuple(str(x) for x in domain_names)
        else:
            self.domain_names = tuple(f"domain_{i}" for i in range(self.n_domains))
        self.device = torch.device(device)

        self.input_count = torch.zeros((self.n_domains, self.vocab_size), device=self.device, dtype=torch.int64)
        self.p_sum = torch.zeros((self.n_domains, self.vocab_size), device=self.device, dtype=torch.float64)
        self.p_sq_sum = torch.zeros((self.n_domains, self.vocab_size), device=self.device, dtype=torch.float64)
        self.hidden_gram = torch.zeros((self.n_domains, self.hidden_size, self.hidden_size), device=self.device, dtype=torch.float64)
        self.hidden_sum = torch.zeros((self.n_domains, self.hidden_size), device=self.device, dtype=torch.float64)
        self.n_tokens = torch.zeros((self.n_domains,), device=self.device, dtype=torch.int64)
        self.device_ok = torch.ones((), device=self.device, dtype=torch.bool)

    @torch.no_grad()
    def update_domain_batch(
        self,
        domain_idx: int,
        hidden_states: torch.Tensor,
        target_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        input_ids: Optional[torch.Tensor] = None,
        lm_head_bias: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        vocab_chunk_size: int = 4096,
        context_chunk_size: int = 256,
    ) -> None:
        """Accumulate one batch of `(hidden_states [M, d], target_ids [M], input_ids [M])` for
        domain `domain_idx` purely on device in FP64 with strictly `< V` vocabulary tiles and
        centered `(z_max, sum_exp)` normalization (`B09`, `B11`)."""
        d_idx = _check_int(domain_idx, "domain_idx", min_val=0, max_val=self.n_domains - 1)
        eff_v = _effective_vocab_chunk(vocab_chunk_size, self.vocab_size)
        eff_m = _check_int(context_chunk_size, "context_chunk_size", min_val=1)
        if hidden_states.ndim != 2 or int(hidden_states.shape[1]) != self.hidden_size:
            raise ValueError(f"hidden_states must be [M, {self.hidden_size}], got {tuple(hidden_states.shape)}")
        m_tot = int(hidden_states.shape[0])
        if target_ids.ndim != 1 or int(target_ids.shape[0]) != m_tot or target_ids.dtype not in _INT_DTYPES:
            raise ValueError(f"target_ids must be 1D int [{m_tot}], got {tuple(target_ids.shape)} {target_ids.dtype}")
        in_tok_src = target_ids if input_ids is None else input_ids
        if in_tok_src.ndim != 1 or int(in_tok_src.shape[0]) != m_tot or in_tok_src.dtype not in _INT_DTYPES:
            raise ValueError(f"input_ids must be 1D int [{m_tot}], got {tuple(in_tok_src.shape)} {in_tok_src.dtype}")
        if lm_head_weight.ndim != 2 or tuple(int(s) for s in lm_head_weight.shape) != (self.vocab_size, self.hidden_size):
            raise ValueError(f"lm_head_weight must be [{self.vocab_size}, {self.hidden_size}]")
        if lm_head_bias is not None and tuple(int(s) for s in lm_head_bias.shape) != (self.vocab_size,):
            raise ValueError(f"lm_head_bias must be [{self.vocab_size}]")

        dev = self.device
        h_all = hidden_states.to(device=dev)
        y_all = target_ids.to(device=dev, dtype=torch.int64)
        x_in_all = in_tok_src.to(device=dev, dtype=torch.int64)
        w_all = lm_head_weight.to(device=dev)
        b_all = None if lm_head_bias is None else lm_head_bias.to(device=dev)
        if valid_mask is None:
            v_all = torch.ones((m_tot,), device=dev, dtype=torch.bool)
        else:
            if tuple(int(s) for s in valid_mask.shape) != (m_tot,):
                raise ValueError(f"valid_mask must have shape [{m_tot}]")
            v_all = valid_mask.to(device=dev, dtype=torch.bool)

        ids_ok = (
            ((~v_all) | ((y_all >= 0) & (y_all < self.vocab_size))).all()
            & ((~v_all) | ((x_in_all >= 0) & (x_in_all < self.vocab_size))).all()
        )
        self.device_ok = self.device_ok & ids_ok & torch.isfinite(h_all).all() & torch.isfinite(w_all).all()
        if b_all is not None:
            self.device_ok = self.device_ok & torch.isfinite(b_all).all()

        # B09: Input token counts accumulated from actual backbone `input_ids` via scatter_add_ (0 bincount/nonzero!)
        x_safe = torch.where(v_all & (x_in_all >= 0) & (x_in_all < self.vocab_size), x_in_all, torch.zeros_like(x_in_all))
        self.input_count[d_idx].scatter_add_(0, x_safe, v_all.to(torch.int64))
        self.n_tokens[d_idx] = self.n_tokens[d_idx] + v_all.to(torch.int64).sum()

        for c0 in range(0, m_tot, eff_m):
            c1 = min(c0 + eff_m, m_tot)
            h_c = h_all[c0:c1].to(dtype=torch.float64)
            v_c = v_all[c0:c1]
            v_f = v_c.to(dtype=torch.float64)
            h_masked = torch.where(v_c.unsqueeze(-1), torch.where(torch.isfinite(h_c), h_c, torch.zeros_like(h_c)), torch.zeros_like(h_c))
            self.hidden_gram[d_idx] = self.hidden_gram[d_idx] + (h_masked.transpose(0, 1) @ h_masked)
            self.hidden_sum[d_idx] = self.hidden_sum[d_idx] + h_masked.sum(dim=0)
            self.device_ok = self.device_ok & torch.isfinite(self.hidden_gram[d_idx]).all()

            # B11: Pass 1 — Centered shift-invariant online `(z_max, sum_exp)` (immune to `1e20` / `DBL_MAX` shifts!)
            z_max = torch.full((c1 - c0,), -torch.inf, device=dev, dtype=torch.float64)
            sum_exp = torch.zeros((c1 - c0,), device=dev, dtype=torch.float64)
            for v0 in range(0, self.vocab_size, eff_v):
                v1 = min(v0 + eff_v, self.vocab_size)
                z_tile = h_masked @ w_all[v0:v1].to(dtype=torch.float64).transpose(0, 1)
                if b_all is not None:
                    z_tile = z_tile + b_all[v0:v1].to(dtype=torch.float64).unsqueeze(0)
                self.device_ok = self.device_ok & torch.isfinite(z_tile).all()
                z_safe = torch.where(torch.isfinite(z_tile), z_tile, torch.zeros_like(z_tile))
                t_max = z_safe.amax(dim=-1)
                new_max = torch.maximum(z_max, t_max)
                old_scale = torch.where(torch.isfinite(z_max), torch.exp((z_max - new_max).clamp_max(0.0)), torch.zeros_like(z_max))
                sum_exp = sum_exp * old_scale + torch.exp(z_safe - new_max.unsqueeze(-1)).sum(dim=-1)
                z_max = new_max
            log_sum_exp = torch.log(sum_exp.clamp_min(1e-300))

            # Pass 2: exact centered softmax probabilities `(z_safe - z_max) - log_sum_exp` & P / Q sums
            for v0 in range(0, self.vocab_size, eff_v):
                v1 = min(v0 + eff_v, self.vocab_size)
                z_tile = h_masked @ w_all[v0:v1].to(dtype=torch.float64).transpose(0, 1)
                if b_all is not None:
                    z_tile = z_tile + b_all[v0:v1].to(dtype=torch.float64).unsqueeze(0)
                z_safe = torch.where(torch.isfinite(z_tile), z_tile, torch.zeros_like(z_tile))
                lp_tile = (z_safe - z_max.unsqueeze(-1)) - log_sum_exp.unsqueeze(-1)
                p_tile = torch.exp(lp_tile) * v_f.unsqueeze(-1)
                self.p_sum[d_idx, v0:v1] = self.p_sum[d_idx, v0:v1] + p_tile.sum(dim=0)
                self.p_sq_sum[d_idx, v0:v1] = self.p_sq_sum[d_idx, v0:v1] + p_tile.square().sum(dim=0)

    @torch.no_grad()
    def domain_row_weights_f64(
        self,
        *,
        lambda_out: float = 1.0,
        lambda_in: float = 0.05,
        lambda_prior: float = 1e-6,
        output_fisher_mode: str = "upper",
    ) -> Dict[str, torch.Tensor]:
        """Compute exact per-domain row weights (`[D, V]`, FP64) logging BOTH `f_diag` (`(P-Q)/N_d`)
        and `f_upper` (`P/N_d`) separately (`§4.3`)."""
        denom = self.n_tokens.to(dtype=torch.float64).clamp_min(1.0).unsqueeze(-1)  # [D, 1]
        has_tok = (self.n_tokens > 0).unsqueeze(-1)
        f_upper = torch.where(has_tok, self.p_sum / denom, torch.zeros_like(self.p_sum))
        f_diag = torch.where(has_tok, (self.p_sum - self.p_sq_sum).clamp_min(0.0) / denom, torch.zeros_like(self.p_sum))
        f_in = torch.where(has_tok, self.input_count.to(dtype=torch.float64) / denom, torch.zeros_like(self.p_sum))
        f_out = f_upper if output_fisher_mode == "upper" else f_diag
        prior = torch.full((1, self.vocab_size), 1.0 / float(self.vocab_size), device=self.device, dtype=torch.float64)
        a_dv = float(lambda_out) * f_out + float(lambda_in) * f_in + float(lambda_prior) * prior
        return {
            "row_weights": a_dv,
            "f_upper": f_upper,
            "f_diag": f_diag,
            "f_in": f_in,
            "ok": (
                self.device_ok
                & (self.n_tokens > 0).all()
                & torch.isfinite(self.hidden_gram).all()
                & torch.isfinite(a_dv).all()
                & (a_dv > 0.0).all()
            ),
        }

    @torch.no_grad()
    def domain_hidden_second_moments_f64(self) -> torch.Tensor:
        """Per-domain normalized hidden second moment `H_d = (1/N_d) sum h h^T` (`[D, d, d]`, FP64)."""
        denom = self.n_tokens.to(dtype=torch.float64).clamp_min(1.0).reshape(-1, 1, 1)
        has_tok = (self.n_tokens > 0).reshape(-1, 1, 1)
        return torch.where(has_tok, self.hidden_gram / denom, torch.zeros_like(self.hidden_gram))


@torch.no_grad()
def _verified_jacobi_eigh_f64(
    sym_mat: torch.Tensor,
    *,
    n_sweeps: Optional[int] = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-GPU scale-normalized Brent–Luk Jacobi eigensolver (`§4.4`, `B14`, `B15`):
      - Scales matrix by `max(|A|)` before eigensolve & residual norm (immune to `1e-180` underflow!),
      - Solves `n == 2` via exact closed-form FP64 rotation (bypassing inherited 2x2 perm bug!),
      - Explicitly verifies relative eigen-residual and orthonormality."""
    a64 = sym_mat.detach().to(dtype=torch.float64)
    n = int(a64.shape[0])
    dev = a64.device
    in_fin = torch.isfinite(a64).all()
    if n == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        return torch.empty((0,), device=dev, dtype=torch.float64), torch.empty((0, 0), device=dev, dtype=torch.float64), in_fin, z0, z0
    a_clean = torch.where(in_fin, a64, torch.zeros_like(a64))
    a_sym = 0.5 * (a_clean + a_clean.transpose(0, 1))
    scale = a_sym.abs().amax()
    has_scale = scale > 0.0
    # R2-05: Use the EXACT SAME `safe_scale` for dividing AND unscaling so representable tiny matrices
    # (`1e-302 * I_2`) recover exact eigenvalues instead of shrinking by 100x!
    safe_scale = torch.where(has_scale, scale, torch.ones_like(scale))
    a_u_raw = torch.where(has_scale, a_sym / safe_scale, torch.zeros_like(a_sym))
    scale_ok = in_fin & torch.isfinite(a_u_raw).all()
    a_u = torch.where(scale_ok, a_u_raw, torch.zeros_like(a_u_raw))
    sym_err_u = torch.where(
        has_scale & scale_ok,
        (a_clean - a_clean.transpose(0, 1)).abs().amax() / safe_scale,
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    eye_n = torch.eye(n, device=dev, dtype=torch.float64)

    if n == 1:
        evals_u = a_u.reshape(1)
        evecs = torch.ones((1, 1), device=dev, dtype=torch.float64)
        ok_jac = scale_ok
    elif n == 2:
        # B15 / R2-05: Exact algebraic 2x2 Rutishauser-Jacobi rotation (zero rotation on exact diagonal
        # `diag(1, 1e20)`, zero catastrophic cancellation on reversed dynamic range, zero host syncs!)
        a00 = a_u[0, 0]
        a11 = a_u[1, 1]
        a01 = a_u[0, 1]
        has_off = a01.abs() > 0.0
        safe_off = torch.where(has_off, a01, torch.ones_like(a01))
        tau = (a11 - a00) / (2.0 * safe_off)
        t_rot = torch.where(
            tau >= 0.0,
            1.0 / (tau + torch.hypot(torch.ones_like(tau), tau)),
            -1.0 / (-tau + torch.hypot(torch.ones_like(tau), tau)),
        )
        c_rot = torch.where(has_off, torch.rsqrt(1.0 + t_rot * t_rot), torch.ones_like(t_rot))
        s_rot = torch.where(has_off, t_rot * c_rot, torch.zeros_like(t_rot))
        # Q = [[c, s], [-s, c]] satisfies Q^T A Q = diag(d0, d1)
        v0 = torch.stack([c_rot, -s_rot])
        v1 = torch.stack([s_rot, c_rot])
        l0 = torch.where(has_off, a00 - t_rot * a01, a00)
        l1 = torch.where(has_off, a11 + t_rot * a01, a11)
        swap = l1 > l0
        evals_u = torch.stack([torch.where(swap, l1, l0), torch.where(swap, l0, l1)])
        col0 = torch.where(swap, v1, v0)
        col1 = torch.where(swap, v0, v1)
        evecs = torch.stack([col0, col1], dim=1)
        ok_jac = scale_ok & torch.isfinite(evals_u).all() & torch.isfinite(evecs).all()
    else:
        evals_u, evecs, ok_jac = ok73._sym_eig_jacobi_device_f64(a_u, n_sweeps=n_sweeps)
        ok_jac = ok_jac & scale_ok

    a_u_frob = torch.sqrt(a_u.square().sum().clamp_min(0.0))
    res_mat_u = a_u @ evecs - evecs * evals_u.unsqueeze(0)
    eig_res = torch.where(
        has_scale & scale_ok,
        torch.sqrt(res_mat_u.square().sum().clamp_min(0.0)) / a_u_frob.clamp_min(1e-300),
        torch.zeros((), device=dev, dtype=torch.float64),
    )
    orth_err = torch.sqrt((evecs.transpose(0, 1) @ evecs - eye_n).square().sum().clamp_min(0.0))
    evals = torch.where(has_scale, evals_u * safe_scale, torch.zeros_like(evals_u))
    ok = (
        scale_ok
        & ok_jac
        & torch.isfinite(evals).all()
        & torch.isfinite(evecs).all()
        & (sym_err_u <= 1e-8)
        & (eig_res <= float(residual_tol))
        & (orth_err <= float(orth_tol))
    )
    return evals, evecs, ok, eig_res, orth_err


@torch.no_grad()
def device_spd_metric_factors_f64(
    gram_mat: torch.Tensor,
    *,
    reg: float = 1e-6,
    n_sweeps: Optional[int] = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute invertible symmetric SPD metric factor `R = (G + reg*I)^{1/2}` and its inverse
    `R_inv = (G + reg*I)^{-1/2}` purely on GPU via verified Brent–Luk Jacobi (`§4.4`)."""
    g64 = gram_mat.detach().to(dtype=torch.float64)
    d = int(g64.shape[0])
    dev = g64.device
    eye_d = torch.eye(d, device=dev, dtype=torch.float64)
    g_reg = 0.5 * (g64 + g64.transpose(0, 1)) + float(reg) * eye_d
    evals, evecs, ok_e, _, _ = _verified_jacobi_eigh_f64(
        g_reg, n_sweeps=n_sweeps, residual_tol=residual_tol, orth_tol=orth_tol
    )
    pos_ok = (evals.amin() > 0.0) if d > 0 else torch.ones((), device=dev, dtype=torch.bool)
    ev_pos = evals.clamp_min(1e-300)
    r_mat = (evecs * ev_pos.sqrt().unsqueeze(0)) @ evecs.transpose(0, 1)
    r_inv = (evecs * ev_pos.rsqrt().unsqueeze(0)) @ evecs.transpose(0, 1)
    inv_err = (r_mat @ r_inv - eye_d).abs().amax() if d > 0 else torch.zeros((), device=dev, dtype=torch.float64)
    ok = ok_e & pos_ok & torch.isfinite(r_mat).all() & torch.isfinite(r_inv).all() & (inv_err <= max(1e-5, 10.0 * orth_tol))
    return torch.where(ok, r_mat, eye_d), torch.where(ok, r_inv, eye_d), ok


@torch.no_grad()
def fit_cluster_weighted_svd_v80(
    e_cluster: torch.Tensor,
    row_weights_w: torch.Tensor,
    r_metric: torch.Tensor,
    r_metric_inv: torch.Tensor,
    max_rank: int,
    *,
    row_tile_size: int = 4096,
    n_sweeps: Optional[int] = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Pure-GPU tiled weighted cluster SVD (`§4.4`, `MV35`):
      - Accumulates `G_c = sum_J (E_{c,J} R)^T diag(a_{c,J}) (E_{c,J} R)` in row tiles (`[d, d]` workspace only!)
      - Runs verified Brent–Luk Jacobi `G_c = Q diag(lam) Q^T`
      - Returns `U_c = (E_c R) Q[:, :r]`, `B_c = R^{-T} Q[:, :r]`, full descending `evals [d]`,
        exact nested residual prefix table `ey_residuals[r] = sum_{j >= r} evals[j]`, and `ok` flag!"""
    t_rows, d = int(e_cluster.shape[0]), int(e_cluster.shape[1])
    dev = e_cluster.device
    r_eff = _check_int(max_rank, "max_rank", min_val=0, max_val=d)
    tile = _check_int(row_tile_size, "row_tile_size", min_val=1)

    a64 = row_weights_w.to(device=dev, dtype=torch.float64).reshape(-1)
    r64 = r_metric.to(device=dev, dtype=torch.float64)
    ri64 = r_metric_inv.to(device=dev, dtype=torch.float64)
    in_ok = (
        (int(a64.shape[0]) == t_rows)
        & torch.isfinite(a64).all()
        & (a64 >= 0.0).all()
        & torch.isfinite(r64).all()
        & torch.isfinite(ri64).all()
        & torch.isfinite(e_cluster).all()
    )
    a_safe = torch.where(in_ok, a64.clamp_min(0.0), torch.zeros_like(a64))

    gram = torch.zeros((d, d), device=dev, dtype=torch.float64)
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_tile = e_cluster[lo:hi].to(dtype=torch.float64)
        e_tile = torch.where(in_ok, e_tile, torch.zeros_like(e_tile))
        x_tile = e_tile @ r64  # [tile, d]
        w_sqrt = a_safe[lo:hi].sqrt().unsqueeze(-1)
        wx = w_sqrt * x_tile
        gram = gram + (wx.transpose(0, 1) @ wx)

    evals, q_full, ok_e, eig_res, orth_err = _verified_jacobi_eigh_f64(
        gram, n_sweeps=n_sweeps, residual_tol=residual_tol, orth_tol=orth_tol
    )
    evals_nn = evals.clamp_min(0.0)
    # B16: Exact nested Eckart–Young residual table via reverse cumsum (preserves representable small tail energies!)
    rev_cs = torch.flip(torch.flip(evals_nn, dims=[0]).cumsum(dim=0), dims=[0])
    ey_residuals = torch.cat((rev_cs, torch.zeros((1,), device=dev, dtype=torch.float64)), dim=0)  # [d + 1]

    q_top = q_full[:, :r_eff]  # [d, r_eff]
    rq = r64 @ q_top           # [d, r_eff]
    # Tile U_c = E_c @ (R @ Q_r) to keep peak temporary memory strictly O(tile * r_eff)
    u_blocks: List[torch.Tensor] = []
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_tile = e_cluster[lo:hi].to(dtype=torch.float64)
        u_blocks.append(e_tile @ rq)
    u_c = torch.cat(u_blocks, dim=0) if len(u_blocks) > 0 else torch.zeros((0, r_eff), device=dev, dtype=torch.float64)
    b_c = ri64.transpose(0, 1) @ q_top  # [d, r_eff]
    # B17: Balance column scales `(U_c, B_c)` preserving `U_c @ B_c^T` identically so FP16/BF16 casts don't overflow!
    if r_eff > 0 and t_rows > 0:
        u_max = u_c.abs().amax(dim=0).clamp_min(1e-300)
        b_max = b_c.abs().amax(dim=0).clamp_min(1e-300)
        nz = (u_c.abs().amax(dim=0) > 0.0) & (b_c.abs().amax(dim=0) > 0.0)
        g_col = torch.where(nz, torch.sqrt(u_max / b_max), torch.ones_like(u_max))
        u_c = u_c / g_col.unsqueeze(0)
        b_c = b_c * g_col.unsqueeze(0)
    ok = in_ok & ok_e & torch.isfinite(u_c).all() & torch.isfinite(b_c).all()
    return {
        "u": torch.where(ok, u_c, torch.zeros_like(u_c)),
        "b": torch.where(ok, b_c, torch.zeros_like(b_c)),
        "q_full": q_full,
        "evals": evals_nn,
        "ey_residuals": ey_residuals,
        "eig_residual": eig_res,
        "orth_error": orth_err,
        "ok": ok,
    }


@torch.no_grad()
def compute_spectral_heterogeneity_diagnostics_v80(
    cluster_q_bases: Sequence[torch.Tensor],
    cluster_evals: Sequence[torch.Tensor],
    rank_probe: int,
) -> Dict[str, Any]:
    """Compute Phase-2 spectral evidence (`§6.2`): per-cluster energy concentration and pairwise
    principal-subspace overlap `||Q_a^T Q_b||_F^2 / r` in `[0, 1]` (`0` = completely orthogonal scripts,
    `1` = identical subspaces)."""
    c = len(cluster_q_bases)
    r = _check_int(rank_probe, "rank_probe", min_val=1)
    overlap = torch.zeros((c, c), device=cluster_q_bases[0].device, dtype=torch.float64)
    energy_frac: List[float] = []
    for i in range(c):
        ev = cluster_evals[i].to(dtype=torch.float64).clamp_min(0.0)
        tot = ev.sum().clamp_min(1e-300)
        r_i = min(r, int(ev.numel()))
        energy_frac.append(float((ev[:r_i].sum() / tot).item()))
        qi = cluster_q_bases[i][:, :r_i].to(dtype=torch.float64)
        for j in range(c):
            r_j = min(r, int(cluster_q_bases[j].shape[1]))
            qj = cluster_q_bases[j][:, :r_j].to(dtype=torch.float64)
            denom = float(max(1, min(r_i, r_j)))
            overlap[i, j] = (qi.transpose(0, 1) @ qj).square().sum() / denom
    ov_cpu = overlap.detach().to("cpu").tolist()
    off_diag = [ov_cpu[i][j] for i in range(c) for j in range(c) if i != j]
    return {
        "rank_probe": r,
        "per_cluster_energy_captured_at_r": energy_frac,
        "pairwise_subspace_overlap": ov_cpu,
        "mean_off_diagonal_overlap": (sum(off_diag) / float(len(off_diag))) if off_diag else 1.0,
        "min_off_diagonal_overlap": min(off_diag) if off_diag else 1.0,
    }


# =============================================================================
# 5. Exact Integer-Budget GPU Bellman DP (§4.5) & Sharp Hedge Compiler (§4.6)
# =============================================================================


@dataclass(frozen=True)
class ExactIntegerBudgetReductionV80:
    """Exact static GCD-reduced integer budget problem (`§4.5`, zero approximate quantization!)."""

    n_clusters: int
    max_options: int
    budget_cap: int
    min_cluster_costs: Tuple[int, ...]
    shifted_budget: int
    gcd_quantum: int
    cap_bins: int
    option_raw_costs: Tuple[Tuple[int, ...], ...]
    option_bin_costs: Tuple[Tuple[int, ...], ...]
    option_valid: Tuple[Tuple[bool, ...], ...]


def reduce_exact_integer_budget_v80(
    option_costs: Sequence[Sequence[int]],
    option_valid: Sequence[Sequence[bool]],
    budget_cap: int,
    *,
    max_bins: int = 16384,
) -> ExactIntegerBudgetReductionV80:
    """Exact integer cost reduction (`§4.5`):
      - Subtracts mandatory minimum spend `m_c^min` per cluster (`B' = B - sum m_c^min`),
      - Rejects infeasible budgets (`B' < 0`) fail-closed,
      - Divides shifted costs by exact `q = gcd({delta_m > 0})` (or `1` if all zero),
      - Refuses silent approximate ceiling quantization if `B' // q > max_bins`!"""
    b_cap = _check_int(budget_cap, "budget_cap", min_val=0)
    lim = _check_int(max_bins, "max_bins", min_val=1)
    c_cnt = len(option_costs)
    if c_cnt < 1 or len(option_valid) != c_cnt:
        raise ValueError("option_costs and option_valid must be non-empty and match in length")
    k_max = max(len(row) for row in option_costs)
    if k_max < 1:
        raise ValueError("Each cluster must have at least 1 option")

    padded_costs: List[Tuple[int, ...]] = []
    padded_valid: List[Tuple[bool, ...]] = []
    min_costs: List[int] = []
    for c in range(c_cnt):
        row_c = option_costs[c]
        row_v = option_valid[c]
        if len(row_c) != len(row_v) or len(row_c) < 1:
            raise ValueError(f"Cluster {c} option_costs/option_valid mismatch or empty")
        c_vals: List[int] = []
        v_vals: List[bool] = []
        valid_c_costs: List[int] = []
        for j in range(k_max):
            if j < len(row_c):
                cj = _check_int(row_c[j], f"option_costs[{c}][{j}]", min_val=0)
                vj = _check_bool(row_v[j], f"option_valid[{c}][{j}]")
            else:
                cj = 0
                vj = False
            c_vals.append(cj)
            v_vals.append(vj)
            if vj:
                valid_c_costs.append(cj)
        if len(valid_c_costs) == 0:
            raise ValueError(f"Cluster {c} has zero valid options")
        min_costs.append(min(valid_c_costs))
        padded_costs.append(tuple(c_vals))
        padded_valid.append(tuple(v_vals))

    shifted_b = b_cap - sum(min_costs)
    if shifted_b < 0:
        raise ValueError(
            f"Infeasible budget_cap={b_cap}: minimum mandatory spend across {c_cnt} clusters is {sum(min_costs)}"
        )

    q = 0
    for c in range(c_cnt):
        m_min = min_costs[c]
        for j in range(k_max):
            if padded_valid[c][j]:
                delta = padded_costs[c][j] - m_min
                if delta > 0:
                    q = delta if q == 0 else math.gcd(q, delta)
    if q == 0:
        q = 1
    cap_bins = shifted_b // q
    if cap_bins > lim:
        raise ValueError(
            f"Exact GCD-reduced Bellman table requires cap_bins={cap_bins} (q={q}, B'={shifted_b}) "
            f"> exact_dp_max_bins={lim}; silent approximate ceiling quantization is forbidden."
        )

    bin_costs: List[Tuple[int, ...]] = []
    for c in range(c_cnt):
        m_min = min_costs[c]
        b_row: List[int] = []
        for j in range(k_max):
            if padded_valid[c][j]:
                delta = padded_costs[c][j] - m_min
                assert delta % q == 0
                b_row.append(delta // q)
            else:
                b_row.append(cap_bins + 1)
        bin_costs.append(tuple(b_row))

    return ExactIntegerBudgetReductionV80(
        n_clusters=c_cnt,
        max_options=k_max,
        budget_cap=b_cap,
        min_cluster_costs=tuple(min_costs),
        shifted_budget=shifted_b,
        gcd_quantum=q,
        cap_bins=cap_bins,
        option_raw_costs=tuple(padded_costs),
        option_bin_costs=tuple(bin_costs),
        option_valid=tuple(padded_valid),
    )


@torch.no_grad()
def solve_exact_bellman_dp_device_v80(
    option_losses: torch.Tensor,
    option_bin_costs: torch.Tensor,
    option_valid: torch.Tensor,
    cap_bins: int,
) -> Dict[str, torch.Tensor]:
    """100% pure-GPU exact discrete Bellman DP (`§4.5`, `MV36`):
      - `option_losses`: `[C, K]` FP64
      - `option_bin_costs`: `[C, K]` int64 (nonnegative shifted exact bins)
      - `option_valid`: `[C, K]` bool
      - `cap_bins`: exact integer shifted bin capacity
    Returns `(opt_loss, chosen_idx [C], chosen_bin_cost, bellman_slack, ok)` with ZERO host syncs,
    ZERO `nonzero`, and ZERO boolean indexing!"""
    if option_losses.ndim != 2 or option_bin_costs.shape != option_losses.shape or option_valid.shape != option_losses.shape:
        raise ValueError("option_losses, option_bin_costs, and option_valid must be 2D with identical shapes")
    if option_bin_costs.dtype not in _INT_DTYPES:
        raise ValueError(f"option_bin_costs must have integer dtype, got {option_bin_costs.dtype}")
    if option_valid.dtype != torch.bool:
        raise ValueError(f"option_valid must have bool dtype, got {option_valid.dtype}")
    cap = _check_int(cap_bins, "cap_bins", min_val=0)
    c_cnt, k_cnt = int(option_losses.shape[0]), int(option_losses.shape[1])
    dev = option_losses.device

    f_all = option_losses.to(device=dev, dtype=torch.float64)
    m_all = option_bin_costs.to(device=dev, dtype=torch.int64)
    v_all = option_valid.to(device=dev, dtype=torch.bool)

    valid_fin = ((~v_all) | torch.isfinite(f_all)).all()
    valid_nonneg_m = ((~v_all) | (m_all >= 0)).all()

    grid = torch.arange(cap + 1, device=dev, dtype=torch.int64)  # [B+1]
    dp = torch.zeros((cap + 1,), device=dev, dtype=torch.float64)
    inf_val = torch.full((), torch.inf, device=dev, dtype=torch.float64)
    traces: List[torch.Tensor] = []

    for c in range(c_cnt):
        f_c = f_all[c]  # [K]
        m_c = m_all[c]  # [K]
        v_c = v_all[c]  # [K]
        f_safe = torch.where(v_c & torch.isfinite(f_c), f_c, torch.zeros_like(f_c))
        m_safe = torch.where(v_c & (m_c >= 0), m_c, torch.full_like(m_c, cap + 1))

        j = grid.unsqueeze(0) - m_safe.unsqueeze(1)  # [K, B+1]
        feas = (j >= 0) & v_c.unsqueeze(1) & torch.isfinite(f_c).unsqueeze(1)
        prev_vals = dp.index_select(0, j.clamp(0, cap).reshape(-1)).reshape(k_cnt, cap + 1)
        cand = torch.where(feas, prev_vals + f_safe.unsqueeze(1), inf_val)
        dp, best_k = cand.min(dim=0)
        traces.append(best_k)

    # Pure-device backpointer trace from b = cap
    b = grid[-1:]  # [1]
    chosen_rev: List[torch.Tensor] = []
    for c in range(c_cnt - 1, -1, -1):
        k_c = traces[c].gather(0, b.clamp(0, cap))  # [1]
        chosen_rev.append(k_c)
        step_m = m_all[c].gather(0, k_c)
        b = (b - step_m).clamp(0, cap)
    chosen = torch.cat(chosen_rev[::-1], dim=0)  # [C]

    # Exact verification of recovered path cost, validity, and Bellman optimality slack
    c_arange = torch.arange(c_cnt, device=dev, dtype=torch.int64)
    sel_losses = f_all[c_arange, chosen]
    sel_costs = m_all[c_arange, chosen]
    sel_valid = v_all[c_arange, chosen]
    opt_loss = dp[-1]
    path_loss = sel_losses.sum()
    path_bin_cost = sel_costs.sum()
    bellman_slack = torch.abs(opt_loss - path_loss)
    ok = (
        valid_fin
        & valid_nonneg_m
        & sel_valid.all()
        & torch.isfinite(opt_loss)
        & torch.isfinite(path_loss)
        & (path_bin_cost <= cap)
        & (bellman_slack <= 1e-10 * opt_loss.abs().clamp_min(1.0))
    )
    return {
        "opt_loss": opt_loss,
        "chosen_idx": chosen,
        "chosen_bin_cost": path_bin_cost,
        "bellman_slack": bellman_slack,
        "ok": ok,
    }


@torch.no_grad()
def hedge_update_log_weights_v80(
    log_w: torch.Tensor,
    domain_losses: torch.Tensor,
    eta: Union[float, torch.Tensor],
    *,
    loss_cap: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically stable log-domain Hedge update (`§4.6`, `MV29`):
        log_w_{t+1} = log_softmax(log_w_t + eta * L_t).
    Supports either Python float `eta` or pure-device FP64 scalar tensor `eta` (0 host syncs!)."""
    lw64 = log_w.to(dtype=torch.float64)
    l64 = domain_losses.to(device=lw64.device, dtype=torch.float64)
    if isinstance(eta, torch.Tensor):
        eta_t = eta.to(device=lw64.device, dtype=torch.float64)
        eta_ok = torch.isfinite(eta_t).all() & (eta_t > 0.0).all()
    else:
        eta_f = _check_float(eta, "eta", min_val=0.0, strict_min=True)
        eta_t = torch.full((), eta_f, device=lw64.device, dtype=torch.float64)
        eta_ok = torch.ones((), device=lw64.device, dtype=torch.bool)
    ok = eta_ok & torch.isfinite(lw64).all() & torch.isfinite(l64).all()
    l_safe = torch.where(torch.isfinite(l64), l64, torch.zeros_like(l64))
    if loss_cap is not None:
        cap_f = _check_float(loss_cap, "loss_cap", min_val=0.0, strict_min=True)
        l_safe = l_safe.clamp(-cap_f, cap_f)
    eta_safe = torch.where(eta_ok, eta_t, torch.ones_like(eta_t))
    nxt = F.log_softmax(lw64 + eta_safe * l_safe, dim=0)
    ok = ok & torch.isfinite(nxt).all()
    return torch.where(ok, nxt, lw64), ok


@torch.no_grad()
def fit_cluster_semitied_residuals_v80(
    e_tail: torch.Tensor,
    u_tied: torch.Tensor,
    b_tied: torch.Tensor,
    output_row_weights: torch.Tensor,
    r_metric: torch.Tensor,
    r_metric_inv: torch.Tensor,
    residual_rank: int,
    *,
    row_tile_size: int = 4096,
    n_sweeps: Optional[int] = None,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Fit M2 output-only low-rank residual `(A_c, D_c)` of rank `u_c` targeting
    `E_res = E_tail - U_tied @ B_tied^T` under purely OUTPUT Fisher weights (`§3.13`, `MV37`–`MV38`),
    accumulating `G_res = (E_res R)^T diag(w_out) (E_res R)` strictly in row tiles (`[d, d]` workspace)."""
    t_rows, d = int(e_tail.shape[0]), int(e_tail.shape[1])
    dev = e_tail.device
    u_eff = _check_int(residual_rank, "residual_rank", min_val=0, max_val=d)
    if u_eff == 0 or t_rows == 0:
        return {
            "a": torch.zeros((t_rows, u_eff), device=dev, dtype=torch.float64),
            "d": torch.zeros((d, u_eff), device=dev, dtype=torch.float64),
            "evals": torch.zeros((d,), device=dev, dtype=torch.float64),
            "ok": torch.ones((), device=dev, dtype=torch.bool),
        }

    tile = _check_int(row_tile_size, "row_tile_size", min_val=1)
    w64 = output_row_weights.to(device=dev, dtype=torch.float64).reshape(-1)
    r64 = r_metric.to(device=dev, dtype=torch.float64)
    ri64 = r_metric_inv.to(device=dev, dtype=torch.float64)
    u64 = u_tied.to(device=dev, dtype=torch.float64)
    b64 = b_tied.to(device=dev, dtype=torch.float64)

    in_ok = (
        torch.isfinite(e_tail).all()
        & torch.isfinite(u64).all()
        & torch.isfinite(b64).all()
        & torch.isfinite(w64).all()
        & (w64 >= 0.0).all()
    )
    w_safe = torch.where(in_ok, w64.clamp_min(0.0), torch.zeros_like(w64))
    bt_r = b64.transpose(0, 1) @ r64  # [r_tied, d]

    gram = torch.zeros((d, d), device=dev, dtype=torch.float64)
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_t = e_tail[lo:hi].to(dtype=torch.float64)
        e_t = torch.where(in_ok, e_t, torch.zeros_like(e_t))
        x_res = e_t @ r64 - u64[lo:hi] @ bt_r  # [tile, d]
        wx = w_safe[lo:hi].sqrt().unsqueeze(-1) * x_res
        gram = gram + (wx.transpose(0, 1) @ wx)

    evals, q_full, ok_e, _, _ = _verified_jacobi_eigh_f64(
        gram, n_sweeps=n_sweeps, residual_tol=residual_tol, orth_tol=orth_tol
    )
    q_top = q_full[:, :u_eff]
    rq = r64 @ q_top
    bt_rq = b64.transpose(0, 1) @ rq  # [r_tied, u_eff]

    a_blocks: List[torch.Tensor] = []
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        e_t = e_tail[lo:hi].to(dtype=torch.float64)
        a_blocks.append(e_t @ rq - u64[lo:hi] @ bt_rq)
    a_res = torch.cat(a_blocks, dim=0)
    d_res = ri64.transpose(0, 1) @ q_top
    # B17: Balance residual factor column scales `(A_c, D_c)` before deployment cast
    if u_eff > 0 and t_rows > 0:
        a_max = a_res.abs().amax(dim=0).clamp_min(1e-300)
        d_max = d_res.abs().amax(dim=0).clamp_min(1e-300)
        nz = (a_res.abs().amax(dim=0) > 0.0) & (d_res.abs().amax(dim=0) > 0.0)
        g_col = torch.where(nz, torch.sqrt(a_max / d_max), torch.ones_like(a_max))
        a_res = a_res / g_col.unsqueeze(0)
        d_res = d_res * g_col.unsqueeze(0)
    ok = in_ok & ok_e & torch.isfinite(a_res).all() & torch.isfinite(d_res).all()
    return {
        "a": torch.where(ok, a_res, torch.zeros_like(a_res)),
        "d": torch.where(ok, d_res, torch.zeros_like(d_res)),
        "evals": evals.clamp_min(0.0),
        "ok": ok,
    }


@torch.no_grad()
def _normalize_domain_weights_f64(
    domain_weights: Optional[torch.Tensor],
    n_domains: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant pure-device simplex normalization (`R2-12`): pre-scales by `w_max` BEFORE summing
    so `[1e308, 1e308]` and `[1e-310, 1e-310]` BOTH normalize cleanly to `[0.5, 0.5]` with `ok=True`,
    while `[0, 0]`, negative, or non-finite inputs fail closed (`ok=False`) with uniform fallback."""
    unif = torch.full((n_domains,), 1.0 / float(n_domains), device=device, dtype=torch.float64)
    if domain_weights is None:
        return unif, torch.ones((), device=device, dtype=torch.bool)
    w_raw = domain_weights.to(device=device, dtype=torch.float64).reshape(-1)
    if int(w_raw.numel()) != n_domains:
        raise ValueError(f"domain_weights length {int(w_raw.numel())} != n_domains {n_domains}")
    w_fin = torch.isfinite(w_raw).all()
    w_nn = (w_raw >= 0.0).all()
    w_safe = torch.where(torch.isfinite(w_raw), w_raw.clamp_min(0.0), torch.zeros_like(w_raw))
    w_max = w_safe.amax()
    has_pos = w_max > 0.0
    safe_max = torch.where(has_pos, w_max, torch.ones_like(w_max))
    w_scaled = torch.where(has_pos, w_safe / safe_max, torch.zeros_like(w_safe))
    w_sum = w_scaled.sum()
    safe_sum = torch.where(w_sum > 0.0, w_sum, torch.ones_like(w_sum))
    w_norm = torch.where(has_pos & (w_sum > 0.0), w_scaled / safe_sum, unif)
    w_ok = (
        w_fin
        & w_nn
        & has_pos
        & torch.isfinite(w_scaled).all()
        & torch.isfinite(w_norm).all()
        & (w_norm >= 0.0).all()
        & ((w_norm.sum() - 1.0).abs() <= 1e-12)
    )
    return torch.where(w_ok, w_norm, unif), w_ok


@torch.no_grad()
def _check_deployed_tail_embed_finite_v80(
    u_dep: torch.Tensor,
    b_dep: torch.Tensor,
    row_tile_size: int,
) -> torch.Tensor:
    """Verify tiled reconstructed input embeddings `(u_dep[lo:hi] @ b_dep.T)` in actual `deploy_dtype`
    are finite (`R2-06`, zero `[M, V]` allocs, zero host syncs!)."""
    dev = u_dep.device
    t_rows = int(u_dep.shape[0])
    r_c = int(u_dep.shape[1])
    ok = torch.isfinite(u_dep).all() & torch.isfinite(b_dep).all()
    if t_rows == 0 or r_c == 0:
        return ok
    bt = b_dep.transpose(0, 1)
    tile = max(1, int(row_tile_size))
    for lo in range(0, t_rows, tile):
        hi = min(lo + tile, t_rows)
        rec_tile = u_dep[lo:hi] @ bt
        ok = ok & torch.isfinite(rec_tile).all()
    return ok


@torch.no_grad()
def compile_stratified_vocab_from_plan_v80(
    teacher_weight: torch.Tensor,
    taxonomy: VocabTaxonomyV80,
    stats: StreamedMultiDomainStatsV80,
    plan: StratifiedVocabPlanV80,
    cfg: MinimaxVocabConfigV80,
    *,
    domain_weights: Optional[torch.Tensor] = None,
    deploy_dtype: Optional[torch.dtype] = None,
    preserve_cluster_order: bool = False,
) -> Dict[str, Any]:
    """Compile a concrete `StratifiedVocabPlanV80` (`A0`, `A1`, `A2`, `M1`, `M2`, or Bellman-selected `M3`)
    purely on GPU using weighted per-cluster exact-head selection (or preserved explicit head membership when
    `preserve_cluster_order=True`, `R2-02`) + per-cluster Brent–Luk Jacobi SVD + optional M2 output residual
    + deployed-dtype tiled embedding finiteness verification (`R2-06`)."""
    plan.validate()
    taxonomy.validate_dtypes()
    cfg.validate(vocab_size=plan.vocab_size)
    dev = teacher_weight.device
    dep_dt = teacher_weight.dtype if deploy_dtype is None else deploy_dtype
    d_cnt = stats.n_domains
    c_cnt = len(plan.cluster_sizes)
    if c_cnt != taxonomy.n_clusters or plan.cluster_sizes != taxonomy.cluster_sizes:
        raise ValueError(
            f"plan.cluster_sizes {plan.cluster_sizes} must match taxonomy.cluster_sizes {taxonomy.cluster_sizes}"
        )

    w_dom, w_dom_ok = _normalize_domain_weights_f64(domain_weights, d_cnt, dev)

    rw = stats.domain_row_weights_f64(
        lambda_out=cfg.lambda_out,
        lambda_in=cfg.lambda_in,
        lambda_prior=cfg.lambda_prior,
        output_fisher_mode=cfg.output_fisher_mode,
    )
    a_dv = rw["row_weights"]  # [D, V]
    a_mix = (w_dom.unsqueeze(0) @ a_dv).squeeze(0)  # [V]
    f_out_all = rw["f_upper"] if cfg.output_fisher_mode == "upper" else rw["f_diag"]
    out_prior = torch.full((1, plan.vocab_size), 1.0 / float(plan.vocab_size), device=dev, dtype=torch.float64)
    a_out_mix = (w_dom.unsqueeze(0) @ (float(cfg.lambda_out) * f_out_all + float(cfg.lambda_prior) * out_prior)).squeeze(0)  # [V]

    h_grams = stats.domain_hidden_second_moments_f64()  # [D, d, d]
    h_mix = torch.einsum("d,dij->ij", w_dom, h_grams)   # [d, d]
    r_mat, r_inv, ok_r = device_spd_metric_factors_f64(
        h_mix,
        reg=cfg.hidden_metric_reg,
        n_sweeps=cfg.jacobi_sweeps,
        residual_tol=cfg.eig_residual_tol,
        orth_tol=cfg.eig_orth_tol,
    )

    head_ids_list: List[torch.Tensor] = []
    tail_ids_list: List[torch.Tensor] = []
    head_w_list: List[torch.Tensor] = []
    u_list: List[torch.Tensor] = []
    b_list: List[torch.Tensor] = []
    res_a_list: List[torch.Tensor] = []
    res_d_list: List[torch.Tensor] = []
    ts_list: List[torch.Tensor] = []
    q_bases: List[torch.Tensor] = []
    evals_list: List[torch.Tensor] = []
    all_ok = rw["ok"] & ok_r & w_dom_ok

    # 1. Optional Booster-V global weighted softmax gauge centering (`R3-05`/`R4-03`: exact
    #    `MultiTierTiedVocabV73` semantics — center ALL rows `E - 1 mu^T`, restore `mu` only in `forward_embed`!)
    mu_f64 = torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64)
    mu_dep: Optional[torch.Tensor] = None
    if plan.input_mean:
        w_num = torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64)
        w_den = torch.zeros((), device=dev, dtype=torch.float64)
        tile_m = max(1, int(cfg.vocab_chunk_size))
        for lo in range(0, plan.vocab_size, tile_m):
            hi = min(lo + tile_m, plan.vocab_size)
            wm = a_mix[lo:hi]
            em = teacher_weight[lo:hi].to(dtype=torch.float64)
            w_num = w_num + (wm.unsqueeze(-1) * em).sum(dim=0)
            w_den = w_den + wm.sum()
        mu_f64 = torch.where(w_den > 0.0, w_num / w_den.clamp_min(1e-300), mu_f64)
        mu_dep = mu_f64.to(dtype=dep_dt)
        all_ok = all_ok & torch.isfinite(mu_dep).all()
        mu_f64 = mu_dep.to(dtype=torch.float64)

    # 2. Resolve per-cluster head/tail splits and exact head weights (gauge-centered when `plan.input_mean=True`)
    for c in range(c_cnt):
        c_ids = taxonomy.cluster_token_ids[c].to(device=dev, dtype=torch.int64)
        n_c = plan.cluster_sizes[c]
        h_c = plan.head_sizes[c]
        if n_c > 0 and not preserve_cluster_order:
            scores_c = a_mix.index_select(0, c_ids)
            order_c = torch.argsort(scores_c, descending=True, stable=True)
            sorted_ids = c_ids.index_select(0, order_c)
        else:
            sorted_ids = c_ids
        h_ids = sorted_ids[:h_c]
        t_ids = sorted_ids[h_c:]
        head_ids_list.append(h_ids)
        tail_ids_list.append(t_ids)
        if h_c > 0:
            hw_raw = teacher_weight.index_select(0, h_ids)
            hw_dep = (
                (hw_raw.to(dtype=torch.float64) - mu_f64.unsqueeze(0)).to(dtype=dep_dt)
                if plan.input_mean
                else hw_raw.to(dtype=dep_dt)
            )
        else:
            hw_dep = torch.zeros((0, plan.hidden_size), device=dev, dtype=dep_dt)
        all_ok = all_ok & torch.isfinite(hw_dep).all()
        head_w_list.append(hw_dep)

    nonempty_tails = [t_ids for t_ids in tail_ids_list if int(t_ids.numel()) > 0]

    def _fit_tail_scale_c(
        e_tail_raw: torch.Tensor,
        u_d: torch.Tensor,
        b_d: torch.Tensor,
        ra_d: torch.Tensor,
        rd_d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_rows = int(e_tail_raw.shape[0])
        if not plan.tail_scale or t_rows == 0:
            return torch.ones((0,), device=dev, dtype=dep_dt), torch.ones((), device=dev, dtype=torch.bool)
        scales_blocks: List[torch.Tensor] = []
        tile_s = max(1, int(cfg.vocab_chunk_size))
        bt64 = b_d.to(dtype=torch.float64).transpose(0, 1)
        rd64 = rd_d.to(dtype=torch.float64).transpose(0, 1)
        for lo in range(0, t_rows, tile_s):
            hi = min(lo + tile_s, t_rows)
            et = e_tail_raw[lo:hi].to(dtype=torch.float64)
            if plan.input_mean:
                et = et - mu_f64.unsqueeze(0)
            ehat = (u_d[lo:hi].to(dtype=torch.float64) @ bt64) if int(u_d.shape[1]) > 0 else torch.zeros_like(et)
            if int(ra_d.shape[1]) > 0:
                ehat = ehat + (ra_d[lo:hi].to(dtype=torch.float64) @ rd64)
            nt = (et @ r_mat).square().sum(dim=-1)
            nh = (ehat @ r_mat).square().sum(dim=-1)
            ratio = torch.where(nh > 1e-24, torch.sqrt((nt / nh.clamp_min(1e-24)).clamp_min(0.0)), torch.ones_like(nt))
            scales_blocks.append(ratio.clamp(0.5, 2.0))
        ts_dep = torch.cat(scales_blocks, dim=0).to(dtype=dep_dt)
        return ts_dep, torch.isfinite(ts_dep).all()

    # 3. Fit either ONE shared nested tail basis (`plan.shared_tail_basis=True`, exact Candidate A!)
    #    or independent per-cluster bases (`plan.shared_tail_basis=False`, M1/M2/M3!)
    shared_b_dep: Optional[torch.Tensor] = None
    if plan.shared_tail_basis:
        r_max = plan.shared_basis_rank
        if nonempty_tails and r_max > 0:
            all_t_ids = torch.cat(nonempty_tails, dim=0)
            e_all_centered = teacher_weight.index_select(0, all_t_ids).to(dtype=torch.float64)
            if plan.input_mean:
                e_all_centered = e_all_centered - mu_f64.unsqueeze(0)
            w_all_t = a_mix.index_select(0, all_t_ids)
            svd_sh = fit_cluster_weighted_svd_v80(
                e_all_centered, w_all_t, r_mat, r_inv, r_max,
                row_tile_size=cfg.vocab_chunk_size, n_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol, orth_tol=cfg.eig_orth_tol,
            )
            shared_b_dep = svd_sh["b"].to(dtype=dep_dt)
            u_all_dep = svd_sh["u"].to(dtype=dep_dt)
            all_ok = all_ok & svd_sh["ok"] & torch.isfinite(shared_b_dep).all() & torch.isfinite(u_all_dep).all()
            sh_q = svd_sh["q_full"]
            sh_ev = svd_sh["evals"]
        else:
            shared_b_dep = torch.zeros((plan.hidden_size, r_max), device=dev, dtype=dep_dt)
            u_all_dep = torch.zeros((0, r_max), device=dev, dtype=dep_dt)
            sh_q = torch.eye(plan.hidden_size, device=dev, dtype=torch.float64)
            sh_ev = torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64)

        offset = 0
        for c in range(c_cnt):
            t_c = plan.tail_sizes[c]
            r_c = plan.tied_ranks[c]
            u_c = plan.residual_ranks[c]
            t_ids = tail_ids_list[c]
            if t_c > 0:
                u_dep = u_all_dep[offset : offset + t_c, :r_c].contiguous() if r_c > 0 else torch.zeros((t_c, 0), device=dev, dtype=dep_dt)
                offset += t_c
                b_c_view = shared_b_dep[:, :r_c]
                e_tail = teacher_weight.index_select(0, t_ids)
                if u_c > 0:
                    w_out_tail = a_out_mix.index_select(0, t_ids)
                    e_tail_for_res = (e_tail.to(dtype=torch.float64) - mu_f64.unsqueeze(0)) if plan.input_mean else e_tail
                    res_c = fit_cluster_semitied_residuals_v80(
                        e_tail_for_res, u_dep, b_c_view, w_out_tail, r_mat, r_inv, u_c,
                        row_tile_size=cfg.vocab_chunk_size, n_sweeps=cfg.jacobi_sweeps,
                        residual_tol=cfg.eig_residual_tol, orth_tol=cfg.eig_orth_tol,
                    )
                    ra_dep = res_c["a"].to(dtype=dep_dt)
                    rd_dep = res_c["d"].to(dtype=dep_dt)
                    all_ok = all_ok & res_c["ok"] & torch.isfinite(ra_dep).all() & torch.isfinite(rd_dep).all()
                else:
                    ra_dep = torch.zeros((t_c, 0), device=dev, dtype=dep_dt)
                    rd_dep = torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt)
                ts_dep, ts_ok = _fit_tail_scale_c(e_tail, u_dep, b_c_view, ra_dep, rd_dep)
                all_ok = all_ok & ts_ok
                u_list.append(u_dep)
                b_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                res_a_list.append(ra_dep)
                res_d_list.append(rd_dep)
                ts_list.append(ts_dep)
                q_bases.append(sh_q)
                evals_list.append(sh_ev)
            else:
                u_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                b_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                res_a_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                res_d_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                ts_list.append(torch.ones((0,), device=dev, dtype=dep_dt))
                q_bases.append(torch.eye(plan.hidden_size, device=dev, dtype=torch.float64))
                evals_list.append(torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64))
    else:
        for c in range(c_cnt):
            t_c = plan.tail_sizes[c]
            r_c = plan.tied_ranks[c]
            u_c = plan.residual_ranks[c]
            t_ids = tail_ids_list[c]
            if t_c > 0:
                e_tail = teacher_weight.index_select(0, t_ids)
                e_tail_c = (e_tail.to(dtype=torch.float64) - mu_f64.unsqueeze(0)) if plan.input_mean else e_tail
                w_tail = a_mix.index_select(0, t_ids)
                svd_c = fit_cluster_weighted_svd_v80(
                    e_tail_c, w_tail, r_mat, r_inv, r_c,
                    row_tile_size=cfg.vocab_chunk_size, n_sweeps=cfg.jacobi_sweeps,
                    residual_tol=cfg.eig_residual_tol, orth_tol=cfg.eig_orth_tol,
                )
                u_dep = svd_c["u"].to(dtype=dep_dt)
                b_dep = svd_c["b"].to(dtype=dep_dt)
                emb_fin = _check_deployed_tail_embed_finite_v80(u_dep, b_dep, cfg.vocab_chunk_size)
                all_ok = all_ok & svd_c["ok"] & emb_fin
                u_list.append(u_dep)
                b_list.append(b_dep)
                q_bases.append(svd_c["q_full"])
                evals_list.append(svd_c["evals"])

                if u_c > 0:
                    w_out_tail = a_out_mix.index_select(0, t_ids)
                    res_c = fit_cluster_semitied_residuals_v80(
                        e_tail_c, u_dep, b_dep, w_out_tail, r_mat, r_inv, u_c,
                        row_tile_size=cfg.vocab_chunk_size, n_sweeps=cfg.jacobi_sweeps,
                        residual_tol=cfg.eig_residual_tol, orth_tol=cfg.eig_orth_tol,
                    )
                    ra_dep = res_c["a"].to(dtype=dep_dt)
                    rd_dep = res_c["d"].to(dtype=dep_dt)
                    all_ok = all_ok & res_c["ok"] & torch.isfinite(ra_dep).all() & torch.isfinite(rd_dep).all()
                else:
                    ra_dep = torch.zeros((t_c, 0), device=dev, dtype=dep_dt)
                    rd_dep = torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt)
                ts_dep, ts_ok = _fit_tail_scale_c(e_tail, u_dep, b_dep, ra_dep, rd_dep)
                all_ok = all_ok & ts_ok
                res_a_list.append(ra_dep)
                res_d_list.append(rd_dep)
                ts_list.append(ts_dep)
            else:
                u_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                b_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                res_a_list.append(torch.zeros((0, 0), device=dev, dtype=dep_dt))
                res_d_list.append(torch.zeros((plan.hidden_size, 0), device=dev, dtype=dep_dt))
                ts_list.append(torch.ones((0,), device=dev, dtype=dep_dt))
                q_bases.append(torch.eye(plan.hidden_size, device=dev, dtype=torch.float64))
                evals_list.append(torch.zeros((plan.hidden_size,), device=dev, dtype=torch.float64))

    vocab_mod = StratifiedMultiSubspaceVocabV80(
        plan, head_ids_list, tail_ids_list, device=dev, dtype=dep_dt
    )
    if vocab_mod.shared_tail_b is not None and shared_b_dep is not None:
        vocab_mod.shared_tail_b.copy_(shared_b_dep)
    if vocab_mod.input_mean_vec is not None and mu_dep is not None:
        vocab_mod.input_mean_vec.copy_(mu_dep)
    for c in range(c_cnt):
        vocab_mod.head_weights[c].copy_(head_w_list[c])
        vocab_mod.tail_u[c].copy_(u_list[c])
        vocab_mod.tail_b[c].copy_(b_list[c])
        vocab_mod.res_a[c].copy_(res_a_list[c])
        vocab_mod.res_d[c].copy_(res_d_list[c])
        if int(vocab_mod.tail_scale[c].numel()) > 0:
            vocab_mod.tail_scale[c].copy_(ts_list[c])

    # Full pure-device deployment finiteness + routing check (`R2-06`/`R3-04`)!
    all_ok = all_ok & vocab_mod.verify_deployed_parameters_finite_device(cfg.vocab_chunk_size)
    if vocab_mod.shared_tail_b is not None:
        vocab_mod.shared_tail_b.copy_(torch.where(all_ok, vocab_mod.shared_tail_b.detach(), torch.zeros_like(vocab_mod.shared_tail_b)))
    if vocab_mod.input_mean_vec is not None:
        vocab_mod.input_mean_vec.copy_(torch.where(all_ok, vocab_mod.input_mean_vec.detach(), torch.zeros_like(vocab_mod.input_mean_vec)))
    for c in range(c_cnt):
        vocab_mod.head_weights[c].copy_(torch.where(all_ok, vocab_mod.head_weights[c].detach(), torch.zeros_like(vocab_mod.head_weights[c])))
        vocab_mod.tail_u[c].copy_(torch.where(all_ok, vocab_mod.tail_u[c].detach(), torch.zeros_like(vocab_mod.tail_u[c])))
        vocab_mod.tail_b[c].copy_(torch.where(all_ok, vocab_mod.tail_b[c].detach(), torch.zeros_like(vocab_mod.tail_b[c])))
        vocab_mod.res_a[c].copy_(torch.where(all_ok, vocab_mod.res_a[c].detach(), torch.zeros_like(vocab_mod.res_a[c])))
        vocab_mod.res_d[c].copy_(torch.where(all_ok, vocab_mod.res_d[c].detach(), torch.zeros_like(vocab_mod.res_d[c])))
        if int(vocab_mod.tail_scale[c].numel()) > 0:
            vocab_mod.tail_scale[c].copy_(torch.where(all_ok, vocab_mod.tail_scale[c].detach(), torch.ones_like(vocab_mod.tail_scale[c])))

    if vocab_mod.parameter_count() != plan.vocab_params:
        raise RuntimeError(
            f"Deployed parameter count {vocab_mod.parameter_count()} != plan.vocab_params {plan.vocab_params}"
        )
    return {
        "vocab": vocab_mod,
        "plan": plan,
        "cluster_q_bases": q_bases,
        "cluster_evals": evals_list,
        "domain_weights": w_dom,
        "ok": all_ok,
    }


@torch.no_grad()
def _score_cluster_catalog_domain_surrogate_f64(
    teacher_weight: torch.Tensor,
    taxonomy: VocabTaxonomyV80,
    f_in_dv: torch.Tensor,
    f_out_dv: torch.Tensor,
    a_ref_mix: torch.Tensor,
    a_out_ref_mix: torch.Tensor,
    r_ref: torch.Tensor,
    r_ref_inv: torch.Tensor,
    r_dom_list: Sequence[torch.Tensor],
    cluster_options: Sequence[Sequence[Tuple[int, int, int]]],
    cfg: MinimaxVocabConfigV80,
    *,
    deploy_dtype: Optional[torch.dtype] = None,
    option_valid: Optional[Sequence[Sequence[bool]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate FIXED, round-independent, deployment-consistent per-domain weighted input+output
    reconstruction loss `option_domain_loss [C, K, D]` purely on device (`B01`/`B03`/`R2-03`/`R2-06`/`R2-10`):
      - Skips masked invalid options (`option_valid[c][j] == False`) BEFORE computing any SVD/residual
        factors (`R2-10`, preventing forbidden `[V, V]` allocations on masked rank-`V` entries!).
      - Evaluates exact head-cast error `e_tile - e_tile.to(dep_dt).to(f64)` on exact heads (`R2-03`).
      - Evaluates deployed INPUT error using actual deployed-dtype matmul `(u_dep @ b_dep.T)` (`R2-03`)
        and verifies finiteness of tiled reconstructed embeddings (`R2-06`)!
      - Evaluates OUTPUT error using exact FP64 readout product `(u_dep.f64 @ b_dep.f64.T + a_dep.f64 @ d_dep.f64.T)`
        matching `StratifiedMultiSubspaceVocabV80.iter_output_logit_tiles(..., compute_dtype=float64)`!"""
    taxonomy.validate_dtypes()
    dev = teacher_weight.device
    dep_dt = teacher_weight.dtype if deploy_dtype is None else deploy_dtype
    d_cnt = int(f_in_dv.shape[0])
    v_size = taxonomy.vocab_size
    c_cnt = len(cluster_options)
    k_max = max(len(opts) for opts in cluster_options)
    d_hid = int(teacher_weight.shape[1])

    loss_ckd = torch.zeros((c_cnt, k_max, d_cnt), device=dev, dtype=torch.float64)
    all_ok = torch.ones((), device=dev, dtype=torch.bool)
    tile = _check_int(cfg.vocab_chunk_size, "vocab_chunk_size", min_val=1)
    prior_val = float(cfg.lambda_prior) / float(v_size)

    for c in range(c_cnt):
        c_ids = taxonomy.cluster_token_ids[c].to(device=dev, dtype=torch.int64)
        n_c = int(c_ids.numel())
        if n_c == 0:
            continue
        scores_c = a_ref_mix.index_select(0, c_ids)
        order_c = torch.argsort(scores_c, descending=True, stable=True)
        sorted_ids = c_ids.index_select(0, order_c)

        # R2-10: Inspect ONLY valid (unmasked) options before computing cached SVD ranks!
        valid_opts_c: List[Tuple[int, int, int, int]] = []
        for j, (h_c, r_c, u_c) in enumerate(cluster_options[c]):
            if option_valid is not None and (j >= len(option_valid[c]) or not option_valid[c][j]):
                continue
            valid_opts_c.append((j, h_c, r_c, u_c))

        unique_heads: List[int] = []
        for _, h_c, _, _ in valid_opts_c:
            if h_c not in unique_heads:
                unique_heads.append(h_c)

        svd_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        head_err_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for h_c in unique_heads:
            # R2-03: Exact deployed head-cast error across `sorted_ids[:h_c]`
            h_dom_err = torch.zeros((d_cnt,), device=dev, dtype=torch.float64)
            h_ok = torch.ones((), device=dev, dtype=torch.bool)
            if h_c > 0:
                h_ids_all = sorted_ids[:h_c]
                for lo in range(0, h_c, tile):
                    hi = min(lo + tile, h_c)
                    ids_t = h_ids_all[lo:hi]
                    e_t_raw = teacher_weight.index_select(0, ids_t)
                    e_t_dep = e_t_raw.to(dtype=dep_dt)
                    h_ok = h_ok & torch.isfinite(e_t_dep).all()
                    delta_h = e_t_raw.to(dtype=torch.float64) - e_t_dep.to(dtype=torch.float64)
                    w_tot_t = (
                        float(cfg.lambda_in) * f_in_dv.index_select(1, ids_t)
                        + float(cfg.lambda_out) * f_out_dv.index_select(1, ids_t)
                        + prior_val
                    )
                    for d_idx in range(d_cnt):
                        sq_h = (delta_h @ r_dom_list[d_idx]).square().sum(dim=-1)
                        h_dom_err[d_idx] = h_dom_err[d_idx] + (w_tot_t[d_idx] * sq_h).sum()
            head_err_cache[h_c] = (h_dom_err, h_ok)
            all_ok = all_ok & h_ok

            t_c = n_c - h_c
            if t_c <= 0:
                svd_cache[h_c] = (
                    torch.zeros((0, 0), device=dev, dtype=torch.float64),
                    torch.zeros((d_hid, 0), device=dev, dtype=torch.float64),
                    torch.zeros((0,), device=dev, dtype=torch.int64),
                    torch.ones((), device=dev, dtype=torch.bool),
                )
                continue
            t_ids = sorted_ids[h_c:]
            e_tail = teacher_weight.index_select(0, t_ids)
            w_tail = a_ref_mix.index_select(0, t_ids)
            max_r_tied = max(min(d_hid, r_c) for _, hh, r_c, _ in valid_opts_c if hh == h_c)
            svd_res = fit_cluster_weighted_svd_v80(
                e_tail,
                w_tail,
                r_ref,
                r_ref_inv,
                max_r_tied,
                row_tile_size=tile,
                n_sweeps=cfg.jacobi_sweeps,
                residual_tol=cfg.eig_residual_tol,
                orth_tol=cfg.eig_orth_tol,
            )
            all_ok = all_ok & svd_res["ok"]
            svd_cache[h_c] = (svd_res["u"], svd_res["b"], t_ids, svd_res["ok"])

        for j, h_c, r_c, u_c in valid_opts_c:
            h_dom_err, _ = head_err_cache[h_c]
            u_full, b_full, t_ids, _ = svd_cache[h_c]
            t_c = int(t_ids.numel())
            dom_err = h_dom_err.clone()
            if t_c == 0:
                loss_ckd[c, j] = dom_err
                continue
            u_tied_dep = u_full[:, :r_c].to(dtype=dep_dt)
            b_tied_dep = b_full[:, :r_c].to(dtype=dep_dt)
            # R2-06: Verify finiteness of deployed factors AND tiled reconstructed embeddings!
            all_ok = all_ok & _check_deployed_tail_embed_finite_v80(u_tied_dep, b_tied_dep, tile)
            u_tied = u_tied_dep.to(dtype=torch.float64)
            b_tied = b_tied_dep.to(dtype=torch.float64)

            if u_c > 0:
                e_tail = teacher_weight.index_select(0, t_ids)
                w_out_tail = a_out_ref_mix.index_select(0, t_ids)
                res_fit = fit_cluster_semitied_residuals_v80(
                    e_tail,
                    u_tied_dep,
                    b_tied_dep,
                    w_out_tail,
                    r_ref,
                    r_ref_inv,
                    u_c,
                    row_tile_size=tile,
                    n_sweeps=cfg.jacobi_sweeps,
                    residual_tol=cfg.eig_residual_tol,
                    orth_tol=cfg.eig_orth_tol,
                )
                a_res_dep = res_fit["a"].to(dtype=dep_dt)
                d_res_dep = res_fit["d"].to(dtype=dep_dt)
                all_ok = all_ok & res_fit["ok"] & torch.isfinite(a_res_dep).all() & torch.isfinite(d_res_dep).all()
                a_res = a_res_dep.to(dtype=torch.float64)
                d_res = d_res_dep.to(dtype=torch.float64)
            else:
                a_res = None
                d_res = None

            # Accumulate exact per-domain deployed INPUT + OUTPUT weighted Frobenius squared error under R_d!
            b_tied_dep_t = b_tied_dep.transpose(0, 1)
            b_tied_t = b_tied.transpose(0, 1)
            d_res_t = None if d_res is None else d_res.transpose(0, 1)
            for lo in range(0, t_c, tile):
                hi = min(lo + tile, t_c)
                ids_tile = t_ids[lo:hi]
                e_tile = teacher_weight.index_select(0, ids_tile).to(dtype=torch.float64)
                if r_c > 0:
                    # R2-03: Deployed input path multiplies strictly in `deploy_dtype` (matching `forward_embed`)!
                    rec_in_dep = u_tied_dep[lo:hi] @ b_tied_dep_t
                    all_ok = all_ok & torch.isfinite(rec_in_dep).all()
                    delta_in = e_tile - rec_in_dep.to(dtype=torch.float64)
                    # Output readout multiplies cast factors in FP64 (matching `iter_output_logit_tiles`)!
                    delta_out_base = e_tile - (u_tied[lo:hi] @ b_tied_t)
                else:
                    delta_in = e_tile
                    delta_out_base = e_tile
                delta_out = (delta_out_base - (a_res[lo:hi] @ d_res_t)) if (a_res is not None and d_res_t is not None) else delta_out_base

                w_in_tile = float(cfg.lambda_in) * f_in_dv.index_select(1, ids_tile)  # [D, tile]
                w_out_tile = float(cfg.lambda_out) * f_out_dv.index_select(1, ids_tile) + prior_val  # [D, tile]
                for d_idx in range(d_cnt):
                    r_d = r_dom_list[d_idx]
                    in_sq = (delta_in @ r_d).square().sum(dim=-1)
                    out_sq = (delta_out @ r_d).square().sum(dim=-1)
                    dom_err[d_idx] = dom_err[d_idx] + (w_in_tile[d_idx] * in_sq + w_out_tile[d_idx] * out_sq).sum()
            loss_ckd[c, j] = dom_err

    return loss_ckd, all_ok & torch.isfinite(loss_ckd).all()


@torch.no_grad()
def run_minimax_hedge_compiler_v80(
    teacher_weight: torch.Tensor,
    taxonomy: VocabTaxonomyV80,
    stats: StreamedMultiDomainStatsV80,
    cluster_options: Sequence[Sequence[Tuple[int, int, int]]],
    max_vocab_params: int,
    cfg: MinimaxVocabConfigV80,
    *,
    plan_name: str = "M3_minimax_hedge",
    min_head_floors: Optional[Sequence[int]] = None,
    tail_bias: bool = True,
    fixed_core_params: int = 0,
    max_total_params: Optional[int] = None,
    deploy_dtype: Optional[torch.dtype] = None,
    sync_report: bool = True,
) -> Dict[str, Any]:
    """Pure-GPU Sharp Hoeffding Hedge + Exact Integer-Budget Bellman DP Minimax Compiler (`§4.5–4.6`,
    `MV29`, `MV36`, `MV42`, `MV48`):
      - Precomputes static exact GCD-reduced integer bin costs + mandatory head floors BEFORE GPU loop,
      - Evaluates the FIXED round-independent exact per-domain input+output loss table `loss_ckd [C,K,D]`
        ONCE before Hedge (closing `B01` & `B03` and guaranteeing exact Bellman weighted-oracle optimality!),
      - Runs `T = cfg.hedge_rounds` unclipped log-domain Hedge rounds (`B02`, ZERO `.item()` in loop!),
      - Certifies BOTH `dual_lower_bound <= best_worst_loss + tol` (`MV42`) AND
        `avg_worst_loss <= dual_lower_bound + log(D)/(eta*T) + eta*M^2/8 + slack` (`MV29`), failing
        closed (`all_ok=False`, zero deployed factors) on any contradiction or numerical failure (`B05`)!"""
    cfg.validate(vocab_size=taxonomy.vocab_size)
    taxonomy.validate_dtypes()
    dev = teacher_weight.device
    dep_dt = teacher_weight.dtype if deploy_dtype is None else deploy_dtype
    d_hid = int(teacher_weight.shape[1])
    d_cnt = stats.n_domains
    c_cnt = taxonomy.n_clusters
    v_size = taxonomy.vocab_size
    if len(cluster_options) != c_cnt:
        raise ValueError(f"cluster_options length {len(cluster_options)} != n_clusters {c_cnt}")
    eff_max_vp = _check_int(max_vocab_params, "max_vocab_params", min_val=1)
    core_p = _check_int(fixed_core_params, "fixed_core_params", min_val=0)
    if max_total_params is not None:
        max_tp = _check_int(max_total_params, "max_total_params", min_val=1)
        if core_p >= max_tp:
            raise ValueError(f"fixed_core_params ({core_p}) >= max_total_params ({max_tp})")
        eff_max_vp = min(eff_max_vp, max_tp - core_p)

    floors_list = [0] * c_cnt
    if min_head_floors is not None:
        if len(min_head_floors) != c_cnt:
            raise ValueError(f"min_head_floors length {len(min_head_floors)} != n_clusters {c_cnt}")
        floors_list = [_check_int(x, f"min_head_floors[{i}]", min_val=0, max_val=taxonomy.cluster_sizes[i]) for i, x in enumerate(min_head_floors)]

    # 1. Exact static integer parameter costs, protected head floors (`B10`), & GCD reduction (before GPU loop!)
    raw_costs: List[List[int]] = []
    valid_flags: List[List[bool]] = []
    for c in range(c_cnt):
        n_c = taxonomy.cluster_sizes[c]
        c_row: List[int] = []
        v_row: List[bool] = []
        for h_c, r_c, u_c in cluster_options[c]:
            try:
                if h_c < floors_list[c]:
                    raise ValueError("Below protected exact-head floor")
                if v_size > 1 and (r_c >= v_size or u_c >= v_size):
                    raise ValueError("Rank must be strictly < vocab_size")
                p_c = cluster_storage_params_v80(
                    n_c, h_c, d_hid, r_c, residual_rank=u_c, tail_bias=tail_bias
                )
                c_row.append(p_c)
                v_row.append(True)
            except ValueError:
                c_row.append(0)
                v_row.append(False)
        raw_costs.append(c_row)
        valid_flags.append(v_row)

    red = reduce_exact_integer_budget_v80(
        raw_costs, valid_flags, eff_max_vp, max_bins=cfg.exact_dp_max_bins
    )
    bin_costs_t = torch.empty((red.n_clusters, red.max_options), device=dev, dtype=torch.int64)
    valid_t = torch.empty((red.n_clusters, red.max_options), device=dev, dtype=torch.bool)
    for c_i in range(red.n_clusters):
        for j_i in range(red.max_options):
            bin_costs_t[c_i, j_i].fill_(int(red.option_bin_costs[c_i][j_i]))
            valid_t[c_i, j_i].fill_(bool(red.option_valid[c_i][j_i]))

    rw = stats.domain_row_weights_f64(
        lambda_out=cfg.lambda_out,
        lambda_in=cfg.lambda_in,
        lambda_prior=cfg.lambda_prior,
        output_fisher_mode=cfg.output_fisher_mode,
    )
    a_dv = rw["row_weights"]  # [D, V]
    f_in_dv = rw["f_in"]
    f_out_dv = rw["f_upper"] if cfg.output_fisher_mode == "upper" else rw["f_diag"]
    h_grams = stats.domain_hidden_second_moments_f64()  # [D, d, d]

    # Fixed uniform reference metric for round-independent discrete option table (`B01`, `B03`)!
    w_ref = torch.full((d_cnt,), 1.0 / float(d_cnt), device=dev, dtype=torch.float64)
    a_ref_mix = (w_ref.unsqueeze(0) @ a_dv).squeeze(0)
    out_prior = torch.full((1, v_size), 1.0 / float(v_size), device=dev, dtype=torch.float64)
    a_out_ref_mix = (w_ref.unsqueeze(0) @ (float(cfg.lambda_out) * f_out_dv + float(cfg.lambda_prior) * out_prior)).squeeze(0)
    h_ref = torch.einsum("d,dij->ij", w_ref, h_grams)
    r_ref, r_ref_inv, ok_r_ref = device_spd_metric_factors_f64(
        h_ref, reg=cfg.hidden_metric_reg, n_sweeps=cfg.jacobi_sweeps,
        residual_tol=cfg.eig_residual_tol, orth_tol=cfg.eig_orth_tol,
    )
    r_dom_list: List[torch.Tensor] = []
    ok_r_dom = ok_r_ref
    for d_idx in range(d_cnt):
        rd, _, ok_rd = device_spd_metric_factors_f64(
            h_grams[d_idx], reg=cfg.hidden_metric_reg, n_sweeps=cfg.jacobi_sweeps,
            residual_tol=cfg.eig_residual_tol, orth_tol=cfg.eig_orth_tol,
        )
        r_dom_list.append(rd)
        ok_r_dom = ok_r_dom & ok_rd

    loss_ckd, ok_s = _score_cluster_catalog_domain_surrogate_f64(
        teacher_weight, taxonomy, f_in_dv, f_out_dv, a_ref_mix, a_out_ref_mix,
        r_ref, r_ref_inv, r_dom_list, cluster_options, cfg,
        deploy_dtype=dep_dt, option_valid=red.option_valid,
    )

    rounds = cfg.hedge_rounds
    # Compute exact unclipped step size on device (`B02`: ZERO clipping mismatch!)
    valid_loss_mask = valid_t.unsqueeze(-1).expand_as(loss_ckd)
    max_cat_loss_t = torch.where(valid_loss_mask & torch.isfinite(loss_ckd), loss_ckd, torch.zeros_like(loss_ckd)).amax()
    m_bound_t = (max_cat_loss_t * float(c_cnt)).clamp_min(1e-12)
    if cfg.hedge_eta is not None:
        eta_t = torch.full((), float(cfg.hedge_eta), device=dev, dtype=torch.float64)
    else:
        eta_t = torch.sqrt(
            torch.full((), 8.0 * math.log(max(2, d_cnt)) / float(rounds), device=dev, dtype=torch.float64)
        ) / m_bound_t

    log_w = torch.full((d_cnt,), -math.log(float(d_cnt)), device=dev, dtype=torch.float64)
    c_arange = torch.arange(c_cnt, device=dev, dtype=torch.int64)

    round_losses = torch.zeros((rounds, d_cnt), device=dev, dtype=torch.float64)
    round_weights = torch.zeros((rounds, d_cnt), device=dev, dtype=torch.float64)
    round_choices = torch.zeros((rounds, c_cnt), device=dev, dtype=torch.int64)
    round_slacks = torch.zeros((rounds,), device=dev, dtype=torch.float64)
    all_ok = rw["ok"] & ok_r_dom & ok_s

    for t in range(rounds):
        w_t = torch.exp(log_w)
        round_weights[t] = w_t
        weighted_ck = torch.einsum("ckd,d->ck", loss_ckd, w_t)
        dp_res = solve_exact_bellman_dp_device_v80(weighted_ck, bin_costs_t, valid_t, red.cap_bins)
        chosen_t = dp_res["chosen_idx"]  # [C]
        l_vec_t = loss_ckd[c_arange, chosen_t].sum(dim=0)  # [D]

        round_losses[t] = l_vec_t
        round_choices[t] = chosen_t
        round_slacks[t] = dp_res["bellman_slack"]
        # B02: Unclipped log-domain Hedge update matching exact Hoeffding bound!
        log_w, ok_h = hedge_update_log_weights_v80(log_w, l_vec_t, eta_t, loss_cap=None)
        all_ok = all_ok & dp_res["ok"] & ok_h

    # Pure-device deterministic best-iterate selection & certified MV29 / MV42 dual-gap verification!
    worst_per_round = round_losses.amax(dim=1)  # [T]
    best_round_t = worst_per_round.argmin()     # []
    best_worst_t = worst_per_round.index_select(0, best_round_t.reshape(1))[0]
    best_choice_t = round_choices.index_select(0, best_round_t.reshape(1))[0]   # [C]
    best_weights_t = round_weights.index_select(0, best_round_t.reshape(1))[0]  # [D]
    avg_domain_losses_t = round_losses.mean(dim=0)  # [D]
    avg_worst_t = avg_domain_losses_t.amax()
    dual_lb_t = (round_weights * round_losses).sum(dim=1).mean()  # (1/T) sum_t <w_t, L_t>
    max_slack_t = round_slacks.amax()
    loss_span_t = (round_losses.amax() - round_losses.amin()).clamp_min(0.0)
    hedge_bound_t = (
        torch.full((), math.log(float(d_cnt)) / float(rounds), device=dev, dtype=torch.float64) / eta_t.clamp_min(1e-300)
        + (eta_t * loss_span_t.square() / 8.0)
    )
    raw_gap_t = best_worst_t - dual_lb_t
    cert_tol_t = 1e-9 * best_worst_t.abs().clamp_min(1.0) + max_slack_t
    dual_ok_t = (dual_lb_t <= best_worst_t + cert_tol_t) & torch.isfinite(dual_lb_t) & torch.isfinite(best_worst_t)
    regret_ok_t = (avg_worst_t <= dual_lb_t + hedge_bound_t + cert_tol_t) & torch.isfinite(hedge_bound_t)
    all_ok = all_ok & dual_ok_t & regret_ok_t
    det_gap_t = torch.where(dual_ok_t, raw_gap_t.clamp_min(0.0), raw_gap_t)

    # N04: Reconcile subsidiary certificate flags with overall `all_ok` BEFORE early `sync_report=False` return!
    device_summary = {
        "best_round": best_round_t,
        "best_choice": best_choice_t,
        "best_domain_weights": best_weights_t,
        "reference_domain_weights": w_ref,
        "eta": eta_t,
        "best_worst_loss": best_worst_t,
        "avg_worst_loss": avg_worst_t,
        "dual_lower_bound": dual_lb_t,
        "deterministic_gap_bound": det_gap_t,
        "hedge_hoeffding_regret_bound": hedge_bound_t,
        "max_bellman_slack": max_slack_t,
        "round_losses": round_losses,
        "round_weights": round_weights,
        "dual_certificate_ok": dual_ok_t & all_ok,
        "regret_certificate_ok": regret_ok_t & all_ok,
        "ok": all_ok,
    }
    if not sync_report:
        return {"device_summary": device_summary, "reduction": red}

    # Single host boundary sync to compact the winning deterministic iterate into deployed StratVocab!
    best_idx_list = [int(x) for x in best_choice_t.detach().to("cpu").tolist()]
    sel_heads: List[int] = []
    sel_ranks: List[int] = []
    sel_res: List[int] = []
    for c in range(c_cnt):
        h_c, r_c, u_c = cluster_options[c][best_idx_list[c]]
        sel_heads.append(h_c)
        sel_ranks.append(r_c)
        sel_res.append(u_c)

    win_plan = StratifiedVocabPlanV80(
        name=plan_name,
        vocab_size=taxonomy.vocab_size,
        hidden_size=d_hid,
        cluster_names=taxonomy.cluster_names,
        cluster_sizes=taxonomy.cluster_sizes,
        head_sizes=tuple(sel_heads),
        tied_ranks=tuple(sel_ranks),
        residual_ranks=tuple(sel_res),
        tail_bias=tail_bias,
        tail_scale=False,
        input_mean=False,
        fixed_core_params=core_p,
        max_total_params=max_total_params,
    )
    win_plan.validate()
    if win_plan.vocab_params > eff_max_vp:
        raise RuntimeError(f"Winning Bellman plan exceeded budget: {win_plan.vocab_params} > {eff_max_vp}")

    # Compile with the EXACT reference weights `w_ref` used to build the certified option catalog (`B01`/`B03`)!
    compiled = compile_stratified_vocab_from_plan_v80(
        teacher_weight,
        taxonomy,
        stats,
        win_plan,
        cfg,
        domain_weights=w_ref,
        deploy_dtype=dep_dt,
    )
    final_ok_t = all_ok & compiled["ok"]
    # N04: Keep device_summary["ok"] and subsidiary cert flags strictly consistent with final deployment validity!
    device_summary["ok"] = final_ok_t
    device_summary["dual_certificate_ok"] = dual_ok_t & final_ok_t
    device_summary["regret_certificate_ok"] = regret_ok_t & final_ok_t
    # B05: If any certificate or compilation check failed, zero deployed factors fail-closed!
    voc = compiled["vocab"]
    for c in range(c_cnt):
        voc.head_weights[c].copy_(torch.where(final_ok_t, voc.head_weights[c].detach(), torch.zeros_like(voc.head_weights[c])))
        voc.tail_u[c].copy_(torch.where(final_ok_t, voc.tail_u[c].detach(), torch.zeros_like(voc.tail_u[c])))
        voc.tail_b[c].copy_(torch.where(final_ok_t, voc.tail_b[c].detach(), torch.zeros_like(voc.tail_b[c])))
        voc.res_a[c].copy_(torch.where(final_ok_t, voc.res_a[c].detach(), torch.zeros_like(voc.res_a[c])))
        voc.res_d[c].copy_(torch.where(final_ok_t, voc.res_d[c].detach(), torch.zeros_like(voc.res_d[c])))

    final_ok_b = bool(final_ok_t.detach().to("cpu").item())

    def _opt_fin(t: torch.Tensor) -> Optional[float]:
        if not final_ok_b:
            return None
        v = float(t.detach().to("cpu").item())
        return v if math.isfinite(v) else None

    bw_raw = [float(x) for x in best_weights_t.detach().to("cpu").tolist()]
    bw_clean: Optional[List[float]] = bw_raw if all(math.isfinite(x) for x in bw_raw) else None
    # R3-08: Export unavailable/non-finite diagnostics as `None` on failure and assert strict RFC-8259 JSON!
    opt_report = {
        "rounds": rounds,
        "eta": _opt_fin(eta_t),
        "objective": "fixed_catalog_worst_domain_input_output_surrogate",
        "exact_integer_quantum": red.gcd_quantum,
        "cap_bins": red.cap_bins,
        "bellman_slack": _opt_fin(max_slack_t),
        "best_round": int(best_round_t.detach().to("cpu").item()) if final_ok_b else None,
        "best_worst_surrogate_loss": _opt_fin(best_worst_t),
        "averaged_worst_surrogate_loss": _opt_fin(avg_worst_t),
        "dual_lower_bound": _opt_fin(dual_lb_t),
        "deterministic_gap_bound": _opt_fin(det_gap_t),
        "hedge_hoeffding_regret_bound": _opt_fin(hedge_bound_t),
        "best_domain_weights": bw_clean,
        "dual_certificate_ok": bool((dual_ok_t & final_ok_t).detach().to("cpu").item()),
        "regret_certificate_ok": bool((regret_ok_t & final_ok_t).detach().to("cpu").item()),
        "all_ok": final_ok_b,
    }
    ev73.assert_strict_rfc8259_json(opt_report)
    return {
        "vocab": voc,
        "plan": win_plan,
        "cluster_q_bases": compiled["cluster_q_bases"],
        "cluster_evals": compiled["cluster_evals"],
        "optimization": opt_report,
        "device_summary": device_summary,
        "reduction": red,
        "ok": final_ok_t,
    }


@torch.no_grad()
def fit_tail_marginal_bias_minimax_v80(
    vocab: StratifiedMultiSubspaceVocabV80,
    teacher_weight: torch.Tensor,
    domain_hidden_batches: Sequence[Sequence[torch.Tensor]],
    cfg: MinimaxVocabConfigV80,
    *,
    teacher_bias: Optional[torch.Tensor] = None,
    domain_weights: Optional[torch.Tensor] = None,
    gate_on_worst_domain: bool = True,
) -> Dict[str, torch.Tensor]:
    """Exact tail-only marginal bias calibration (`§3.14`, `Sub5.tail_marginal_bias_kl_drop`)
    strictly in `< V` tiles with centered `(z_max, sum_exp)` normalization (`B11`, `B12`),
    exception-atomic multi-cluster commit (`B13`), ZERO `[M, V]` allocs, ZERO `.item()` in hot loops!"""
    dev = vocab.cluster_id.device
    v_size = vocab.vocab_size
    d_cnt = len(domain_hidden_batches)
    if d_cnt < 1:
        raise ValueError("domain_hidden_batches must be non-empty")
    eff_v = _effective_vocab_chunk(cfg.vocab_chunk_size, v_size)
    eff_m = _check_int(cfg.context_chunk_size, "context_chunk_size", min_val=1)
    eps = float(cfg.tail_bias_prior_eps)
    clip_v = float(cfg.tail_bias_clip)

    w_dom, w_dom_ok = _normalize_domain_weights_f64(domain_weights, d_cnt, dev)
    live_route_ok = vocab.verify_live_routing_bijective_device()

    def _measure_domain_marginals_and_kl() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_mix = torch.zeros((v_size,), device=dev, dtype=torch.float64)
        q_mix = torch.zeros((v_size,), device=dev, dtype=torch.float64)
        dom_kl = torch.zeros((d_cnt,), device=dev, dtype=torch.float64)
        ok_m = live_route_ok & w_dom_ok
        for d_idx in range(d_cnt):
            p_d = torch.zeros((v_size,), device=dev, dtype=torch.float64)
            q_d = torch.zeros((v_size,), device=dev, dtype=torch.float64)
            kl_d = torch.zeros((), device=dev, dtype=torch.float64)
            n_d = 0
            for h_batch in domain_hidden_batches[d_idx]:
                m_tot = int(h_batch.shape[0])
                n_d += m_tot
                for c0 in range(0, m_tot, eff_m):
                    c1 = min(c0 + eff_m, m_tot)
                    h_c = h_batch[c0:c1].to(device=dev)
                    h64 = h_c.to(dtype=torch.float64)
                    ok_m = ok_m & torch.isfinite(h64).all()
                    # B11/B12: Pass 1 — Centered shift-invariant `(z_max, sum_exp)` for BOTH teacher & student!
                    zt_max = torch.full((c1 - c0,), -torch.inf, device=dev, dtype=torch.float64)
                    zt_sum = torch.zeros((c1 - c0,), device=dev, dtype=torch.float64)
                    zs_max = zt_max.clone()
                    zs_sum = zt_sum.clone()
                    for ids_tile, s_tile in vocab.iter_output_logit_tiles(h_c, vocab_chunk_size=eff_v, compute_dtype=torch.float64):
                        t_tile = h64 @ teacher_weight.index_select(0, ids_tile).to(device=dev, dtype=torch.float64).transpose(0, 1)
                        if teacher_bias is not None:
                            t_tile = t_tile + teacher_bias.index_select(0, ids_tile).to(device=dev, dtype=torch.float64).unsqueeze(0)
                        ok_m = ok_m & torch.isfinite(t_tile).all() & torch.isfinite(s_tile).all()
                        t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                        s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))

                        tm = t_safe.amax(dim=-1)
                        nm_t = torch.maximum(zt_max, tm)
                        os_t = torch.where(torch.isfinite(zt_max), torch.exp((zt_max - nm_t).clamp_max(0.0)), torch.zeros_like(zt_max))
                        zt_sum = zt_sum * os_t + torch.exp(t_safe - nm_t.unsqueeze(-1)).sum(dim=-1)
                        zt_max = nm_t

                        sm = s_safe.amax(dim=-1)
                        nm_s = torch.maximum(zs_max, sm)
                        os_s = torch.where(torch.isfinite(zs_max), torch.exp((zs_max - nm_s).clamp_max(0.0)), torch.zeros_like(zs_max))
                        zs_sum = zs_sum * os_s + torch.exp(s_safe - nm_s.unsqueeze(-1)).sum(dim=-1)
                        zs_max = nm_s

                    lse_t = torch.log(zt_sum.clamp_min(1e-300))
                    lse_s = torch.log(zs_sum.clamp_min(1e-300))
                    # Pass 2: exact centered marginals + cancellation-resistant Bregman KL
                    for ids_tile, s_tile in vocab.iter_output_logit_tiles(h_c, vocab_chunk_size=eff_v, compute_dtype=torch.float64):
                        t_tile = h64 @ teacher_weight.index_select(0, ids_tile).to(device=dev, dtype=torch.float64).transpose(0, 1)
                        if teacher_bias is not None:
                            t_tile = t_tile + teacher_bias.index_select(0, ids_tile).to(device=dev, dtype=torch.float64).unsqueeze(0)
                        t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                        s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))
                        lp = (t_safe - zt_max.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                        lq = (s_safe - zs_max.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                        p = torch.exp(lp)
                        q = torch.exp(lq)
                        p_d.scatter_add_(0, ids_tile, p.sum(dim=0))
                        q_d.scatter_add_(0, ids_tile, q.sum(dim=0))
                        x = lq - lp
                        small = x.abs() <= 16.0
                        breg = torch.where(small, p * (torch.expm1(x.clamp(-16.0, 16.0)) - x), p * (lp - lq) - p + q)
                        kl_d = kl_d + breg.sum()
                        ok_m = ok_m & torch.isfinite(breg).all()
            if n_d == 0:
                ok_m = ok_m & torch.zeros((), device=dev, dtype=torch.bool)
            denom = float(max(1, n_d))
            p_mix = p_mix + w_dom[d_idx] * (p_d / denom)
            q_mix = q_mix + w_dom[d_idx] * (q_d / denom)
            dom_kl[d_idx] = kl_d / denom
        return p_mix, q_mix, dom_kl, ok_m & torch.isfinite(dom_kl).all()

    p_mix, q_mix, pre_dom_kl, ok_pre = _measure_domain_marginals_and_kl()
    if not vocab.plan.tail_bias:
        return {
            "accepted": torch.zeros((), device=dev, dtype=torch.bool),
            "pre_domain_kl": pre_dom_kl,
            "post_domain_kl": pre_dom_kl,
            "ok": ok_pre,
        }

    is_h = vocab.is_head
    p_h = torch.where(is_h, p_mix, torch.zeros_like(p_mix)).sum()
    q_h = torch.where(is_h, q_mix, torch.zeros_like(q_mix)).sum()
    log_head_ratio = torch.log((p_h + eps) / (q_h + eps))
    delta_b_full = (torch.log((p_mix + eps) / (q_mix + eps)) - log_head_ratio).clamp(-clip_v, clip_v)
    delta_b_full = torch.where(is_h, torch.zeros_like(delta_b_full), delta_b_full)

    # Save backup biases, evaluate candidate, and guarantee EVERY cluster is attempted on restore (`B13`/`R2-07`)!
    backups = [vocab.tail_bias[c].detach().clone() for c in range(vocab.n_clusters)]

    def _restore_all_backups_best_effort() -> Optional[Exception]:
        first_restore_err: Optional[Exception] = None
        failed_clusters: List[int] = []
        for c_r in range(vocab.n_clusters):
            t_cr = vocab.plan.tail_sizes[c_r]
            if t_cr > 0 and int(vocab.tail_bias[c_r].numel()) == t_cr:
                try:
                    vocab.tail_bias[c_r].copy_(backups[c_r])
                except Exception as exc:
                    if first_restore_err is None:
                        first_restore_err = exc
                    failed_clusters.append(c_r)
        # R2-07: Retry any cluster hit by a one-shot transient fault so ALL clusters end restored
        # before re-raising the original error!
        for c_r in failed_clusters:
            try:
                vocab.tail_bias[c_r].copy_(backups[c_r])
            except Exception:
                pass
        return first_restore_err

    candidates_b: List[torch.Tensor] = []
    cand_fin = torch.ones((), device=dev, dtype=torch.bool)
    eval_exc: Optional[Exception] = None
    try:
        for c in range(vocab.n_clusters):
            t_c = vocab.plan.tail_sizes[c]
            if t_c > 0 and int(vocab.tail_bias[c].numel()) == t_c:
                t_ids = vocab.get_tail_ids(c)
                cand_b = (backups[c].to(dtype=torch.float64) + delta_b_full.index_select(0, t_ids)).clamp(-clip_v, clip_v).to(dtype=vocab.deploy_dtype)
                cand_fin = cand_fin & torch.isfinite(cand_b).all()
                candidates_b.append(cand_b)
                vocab.tail_bias[c].copy_(torch.where(torch.isfinite(cand_b), cand_b, backups[c]))
            else:
                candidates_b.append(backups[c])

        _, _, post_dom_kl, ok_post = _measure_domain_marginals_and_kl()
    except Exception as exc:
        eval_exc = exc
        raise
    finally:
        restore_err = _restore_all_backups_best_effort()
        if eval_exc is None and restore_err is not None:
            raise restore_err

    pre_worst = pre_dom_kl.amax()
    post_worst = post_dom_kl.amax()
    ok_all = ok_pre & ok_post & cand_fin & torch.isfinite(delta_b_full).all()
    accept = ok_all & ((post_worst <= pre_worst) if gate_on_worst_domain else torch.ones((), device=dev, dtype=torch.bool))
    try:
        for c in range(vocab.n_clusters):
            t_c = vocab.plan.tail_sizes[c]
            if t_c > 0 and int(vocab.tail_bias[c].numel()) == t_c:
                vocab.tail_bias[c].copy_(torch.where(accept, candidates_b[c], backups[c]))
    except Exception:
        _restore_all_backups_best_effort()
        raise

    final_dom_kl = torch.where(accept, post_dom_kl, pre_dom_kl)
    return {
        "accepted": accept,
        "pre_domain_kl": pre_dom_kl,
        "post_domain_kl": final_dom_kl,
        "ok": ok_all,
    }


# =============================================================================
# 6. Streamed Lossless Multi-Axis Evaluation (§4.8), 4-Arm Swap & Gates (§4.10)
# =============================================================================


@torch.no_grad()
def _iter_dense_or_stratified_tiles(
    head: Union[StratifiedMultiSubspaceVocabV80, torch.Tensor],
    h_flat: torch.Tensor,
    *,
    vocab_size: int,
    vocab_chunk_size: int,
    bias: Optional[torch.Tensor] = None,
    compute_dtype: torch.dtype = torch.float64,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Yield `(global_ids [tile], logits [M, tile])` in strictly `< vocab_size` tiles for EITHER
    a `StratifiedMultiSubspaceVocabV80` OR a dense `[V, d]` weight matrix."""
    eff_v = _effective_vocab_chunk(vocab_chunk_size, vocab_size)
    if isinstance(head, StratifiedMultiSubspaceVocabV80):
        yield from head.iter_output_logit_tiles(h_flat, vocab_chunk_size=eff_v, compute_dtype=compute_dtype)
        return
    dev = head.device
    h_cmp = h_flat.to(device=dev, dtype=compute_dtype)
    for lo in range(0, vocab_size, eff_v):
        hi = min(lo + eff_v, vocab_size)
        ids = torch.arange(lo, hi, device=dev, dtype=torch.int64)
        z = h_cmp @ head[lo:hi].to(dtype=compute_dtype).transpose(0, 1)
        if bias is not None:
            z = z + bias[lo:hi].to(device=dev, dtype=compute_dtype).unsqueeze(0)
        yield ids, z


@torch.no_grad()
def evaluate_streamed_bregman_decomposition_v80(
    teacher_weight: torch.Tensor,
    student_head: Union[StratifiedMultiSubspaceVocabV80, torch.Tensor],
    teacher_hidden_batches: Sequence[torch.Tensor],
    student_hidden_batches: Sequence[torch.Tensor],
    target_id_batches: Sequence[torch.Tensor],
    taxonomy: VocabTaxonomyV80,
    cfg: MinimaxVocabConfigV80,
    *,
    teacher_bias: Optional[torch.Tensor] = None,
    student_bias: Optional[torch.Tensor] = None,
    valid_mask_batches: Optional[Sequence[Optional[torch.Tensor]]] = None,
    sync_report: bool = True,
) -> Dict[str, Any]:
    """Pure-GPU two-pass streamed lossless multi-axis evaluation (`§4.8`, `MV16`, `MV41`, `MV49`):
      - ZERO `[M, V]` allocations, ZERO host syncs in hot loops, 100% FP64 accumulation!
      - Piecewise cancellation-resistant `tokenBregman`: `p * (expm1(x) - x)` for `|x| <= 16`,
        exact log-domain `p * (lp - lq) - p + q` otherwise.
      - Computes exact direct KL, teacher/student NLL, excess NLL, relative PPL change, top-1
        agreement, exact-head coverage mass, 60-cell `script × frequency_decile` lossless KL &
        excess-NLL attribution, AND exact `partitionKLChain` (`MV49`) macro-script vs within-script KL!"""
    cfg.validate(vocab_size=taxonomy.vocab_size)
    taxonomy.validate_dtypes()
    n_batches = len(teacher_hidden_batches)
    if n_batches < 1 or len(student_hidden_batches) != n_batches or len(target_id_batches) != n_batches:
        raise ValueError("teacher_hidden_batches, student_hidden_batches, and target_id_batches must be non-empty and match in length")
    if valid_mask_batches is not None and len(valid_mask_batches) != n_batches:
        raise ValueError("valid_mask_batches length mismatch")

    dev = teacher_weight.device
    v_size = taxonomy.vocab_size
    # R2-08: Enforce strict vocabulary-size agreement across teacher, student, and taxonomy!
    if int(teacher_weight.shape[0]) != v_size:
        raise ValueError(f"teacher_weight vocab size ({int(teacher_weight.shape[0])}) != taxonomy.vocab_size ({v_size})")
    if isinstance(student_head, StratifiedMultiSubspaceVocabV80):
        if student_head.vocab_size != v_size:
            raise ValueError(f"student_head.vocab_size ({student_head.vocab_size}) != taxonomy.vocab_size ({v_size})")
    else:
        if int(student_head.shape[0]) != v_size:
            raise ValueError(f"student_head vocab size ({int(student_head.shape[0])}) != taxonomy.vocab_size ({v_size})")
    eff_v = _effective_vocab_chunk(cfg.vocab_chunk_size, v_size)
    eff_m = _check_int(cfg.context_chunk_size, "context_chunk_size", min_val=1)
    n_scripts = len(CANONICAL_SCRIPTS_V80)
    n_groups = NUM_JOINT_GROUPS_V80

    script_map = taxonomy.script_id.to(device=dev, dtype=torch.int64)
    freq_map = taxonomy.frequency_bin.to(device=dev, dtype=torch.int64)
    joint_map = taxonomy.joint_group_id.to(device=dev, dtype=torch.int64)
    if isinstance(student_head, StratifiedMultiSubspaceVocabV80):
        head_mask_v = student_head.is_head.to(device=dev, dtype=torch.bool)
    else:
        head_mask_v = torch.ones((v_size,), device=dev, dtype=torch.bool)

    total_tokens = torch.zeros((), device=dev, dtype=torch.int64)
    kl_direct_sum = torch.zeros((), device=dev, dtype=torch.float64)
    nll_t_sum = torch.zeros((), device=dev, dtype=torch.float64)
    nll_s_sum = torch.zeros((), device=dev, dtype=torch.float64)
    dnll_direct_sum = torch.zeros((), device=dev, dtype=torch.float64)
    top1_match_sum = torch.zeros((), device=dev, dtype=torch.float64)
    head_mass_sum = torch.zeros((), device=dev, dtype=torch.float64)
    script_mass_kl_sum = torch.zeros((), device=dev, dtype=torch.float64)
    within_script_kl_sum = torch.zeros((), device=dev, dtype=torch.float64)
    joint_kl_sum = torch.zeros((n_groups,), device=dev, dtype=torch.float64)
    joint_dnll_sum = torch.zeros((n_groups,), device=dev, dtype=torch.float64)
    script_gt_count = torch.zeros((n_scripts,), device=dev, dtype=torch.int64)
    decile_gt_count = torch.zeros((NUM_FREQ_DECILES_V80,), device=dev, dtype=torch.int64)
    min_breg_seen = torch.zeros((), device=dev, dtype=torch.float64)
    # R3-03: Verify taxonomy bounds AND exact `joint_group_id == script_id * 10 + frequency_bin` consistency on device!
    eval_ok = (
        (int(script_map.numel()) == v_size)
        and (int(freq_map.numel()) == v_size)
        and (int(joint_map.numel()) == v_size)
        and torch.ones((), device=dev, dtype=torch.bool)
    )
    if not isinstance(eval_ok, torch.Tensor):
        eval_ok = torch.zeros((), device=dev, dtype=torch.bool)
    else:
        eval_ok = (
            eval_ok
            & (script_map >= 0).all()
            & (script_map < n_scripts).all()
            & (freq_map >= 0).all()
            & (freq_map < NUM_FREQ_DECILES_V80).all()
            & (joint_map == (script_map * NUM_FREQ_DECILES_V80 + freq_map)).all()
        )
    script_map_safe = script_map.clamp(0, n_scripts - 1) if int(script_map.numel()) == v_size else torch.zeros((v_size,), device=dev, dtype=torch.int64)
    freq_map_safe = freq_map.clamp(0, NUM_FREQ_DECILES_V80 - 1) if int(freq_map.numel()) == v_size else torch.zeros((v_size,), device=dev, dtype=torch.int64)
    joint_map_safe = joint_map.clamp(0, n_groups - 1) if int(joint_map.numel()) == v_size else torch.zeros((v_size,), device=dev, dtype=torch.int64)
    if isinstance(student_head, StratifiedMultiSubspaceVocabV80):
        # B18 / R2-08 / R3-03: Dynamically re-verify FULL forward<->inverse live routing consistency!
        eval_ok = eval_ok & student_head.verify_live_routing_bijective_device().to(device=dev, dtype=torch.bool)
    neg_inf = torch.full((), -torch.inf, device=dev, dtype=torch.float64)

    for b_idx in range(n_batches):
        ht_b = teacher_hidden_batches[b_idx].to(device=dev)
        hs_b = student_hidden_batches[b_idx].to(device=dev)
        y_raw = target_id_batches[b_idx]
        # B18: Validate integer label dtype BEFORE casting to int64 (reject fractional labels!)
        if y_raw.dtype not in _INT_DTYPES:
            raise ValueError(f"target_id_batches[{b_idx}] must have an integer dtype, got {y_raw.dtype}")
        y_b = y_raw.to(device=dev, dtype=torch.int64)
        vm_b = None if valid_mask_batches is None else valid_mask_batches[b_idx]
        m_tot = int(ht_b.shape[0])
        if int(hs_b.shape[0]) != m_tot or int(y_b.shape[0]) != m_tot:
            raise ValueError(f"Batch {b_idx} row-count mismatch across teacher/student/targets")
        v_all = torch.ones((m_tot,), device=dev, dtype=torch.bool) if vm_b is None else vm_b.to(device=dev, dtype=torch.bool)

        eval_ok = eval_ok & ((~v_all) | ((y_b >= 0) & (y_b < v_size))).all()
        eval_ok = eval_ok & torch.isfinite(ht_b).all() & torch.isfinite(hs_b).all()

        for c0 in range(0, m_tot, eff_m):
            c1 = min(c0 + eff_m, m_tot)
            m_c = c1 - c0
            ht_c = ht_b[c0:c1]
            hs_c = hs_b[c0:c1]
            ht64 = ht_c.to(dtype=torch.float64)
            y_c = y_b[c0:c1]
            v_c = v_all[c0:c1]
            v_f = v_c.to(dtype=torch.float64)
            y_safe = torch.where(v_c & (y_c >= 0) & (y_c < v_size), y_c, torch.zeros_like(y_c))

            total_tokens = total_tokens + v_c.to(torch.int64).sum()
            script_gt_count.scatter_add_(0, script_map_safe.index_select(0, y_safe), v_c.to(torch.int64))
            decile_gt_count.scatter_add_(0, freq_map_safe.index_select(0, y_safe), v_c.to(torch.int64))

            # Pass 1 (`B11`/`B23`/§6):
            #  - Centered shift-invariant global `(z_max, sum_exp)` for teacher & student
            #  - Centered per-script `(sc_max, sc_sum)` for exact conditional KL (`B23`)
            #  - Tile-width & tile-order invariant smallest-ID top-1 argmax (§6)
            zt_max = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            zt_sum = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            zs_max = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            zs_sum = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            t_sc_max = torch.full((m_c, n_scripts), -torch.inf, device=dev, dtype=torch.float64)
            t_sc_sum = torch.zeros((m_c, n_scripts), device=dev, dtype=torch.float64)
            s_sc_max = torch.full((m_c, n_scripts), -torch.inf, device=dev, dtype=torch.float64)
            s_sc_sum = torch.zeros((m_c, n_scripts), device=dev, dtype=torch.float64)
            max_t = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            arg_t = torch.full((m_c,), v_size, device=dev, dtype=torch.int64)
            max_s = torch.full((m_c,), -torch.inf, device=dev, dtype=torch.float64)
            arg_s = torch.full((m_c,), v_size, device=dev, dtype=torch.int64)

            for ids_tile, s_tile in _iter_dense_or_stratified_tiles(
                student_head, hs_c, vocab_size=v_size, vocab_chunk_size=eff_v, bias=student_bias, compute_dtype=torch.float64
            ):
                ids_in_range = (ids_tile >= 0) & (ids_tile < v_size)
                eval_ok = eval_ok & ids_in_range.all()
                ids_tile_safe = ids_tile.clamp(0, v_size - 1)
                t_tile = ht64 @ teacher_weight.index_select(0, ids_tile_safe).to(dtype=torch.float64).transpose(0, 1)
                if teacher_bias is not None:
                    t_tile = t_tile + teacher_bias.index_select(0, ids_tile_safe).to(device=dev, dtype=torch.float64).unsqueeze(0)
                eval_ok = eval_ok & torch.isfinite(t_tile).all() & torch.isfinite(s_tile).all()
                t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))

                # Centered global teacher softmax running stats
                tm_val = t_safe.amax(dim=-1)
                nm_t = torch.maximum(zt_max, tm_val)
                os_t = torch.where(torch.isfinite(zt_max), torch.exp((zt_max - nm_t).clamp_max(0.0)), torch.zeros_like(zt_max))
                zt_sum = zt_sum * os_t + torch.exp(t_safe - nm_t.unsqueeze(-1)).sum(dim=-1)
                zt_max = nm_t

                # Centered global student softmax running stats
                sm_val = s_safe.amax(dim=-1)
                nm_s = torch.maximum(zs_max, sm_val)
                os_s = torch.where(torch.isfinite(zs_max), torch.exp((zs_max - nm_s).clamp_max(0.0)), torch.zeros_like(zs_max))
                zs_sum = zs_sum * os_s + torch.exp(s_safe - nm_s.unsqueeze(-1)).sum(dim=-1)
                zs_max = nm_s

                # Tile-width & order invariant smallest-global-ID top-1 argmax (§6)
                v_fill = torch.full((1, int(ids_tile_safe.numel())), v_size, device=dev, dtype=torch.int64)
                tm_gid = torch.where(t_safe == tm_val.unsqueeze(-1), ids_tile_safe.unsqueeze(0), v_fill).amin(dim=-1)
                better_t = (tm_val > max_t) | ((tm_val == max_t) & (tm_gid < arg_t))
                max_t = torch.where(better_t, tm_val, max_t)
                arg_t = torch.where(better_t, tm_gid, arg_t)

                sm_gid = torch.where(s_safe == sm_val.unsqueeze(-1), ids_tile_safe.unsqueeze(0), v_fill).amin(dim=-1)
                better_s = (sm_val > max_s) | ((sm_val == max_s) & (sm_gid < arg_s))
                max_s = torch.where(better_s, sm_val, max_s)
                arg_s = torch.where(better_s, sm_gid, arg_s)

                # Centered per-script running `(max, sum_exp)` for exact conditional KL (`B23`)
                sc_tile = script_map_safe.index_select(0, ids_tile_safe)  # [tile]
                for s_idx in range(n_scripts):
                    in_s = (sc_tile == s_idx).unsqueeze(0)  # [1, tile]
                    t_s_max = torch.where(in_s, t_safe, neg_inf).amax(dim=-1)
                    nm_ts = torch.maximum(t_sc_max[:, s_idx], t_s_max)
                    old_ts_fin = torch.isfinite(t_sc_max[:, s_idx])
                    cur_ts_fin = torch.isfinite(t_s_max)
                    nm_ts_safe = torch.where(cur_ts_fin, nm_ts, torch.zeros_like(nm_ts))
                    os_ts = torch.where(
                        old_ts_fin & torch.isfinite(nm_ts),
                        torch.exp((t_sc_max[:, s_idx] - nm_ts).clamp_max(0.0)),
                        torch.zeros_like(nm_ts),
                    )
                    add_ts = torch.where(
                        in_s & cur_ts_fin.unsqueeze(-1),
                        torch.exp((t_safe - nm_ts_safe.unsqueeze(-1)).clamp_max(0.0)),
                        torch.zeros_like(t_safe),
                    ).sum(dim=-1)
                    t_sc_sum[:, s_idx] = t_sc_sum[:, s_idx] * os_ts + add_ts
                    t_sc_max[:, s_idx] = nm_ts

                    s_s_max = torch.where(in_s, s_safe, neg_inf).amax(dim=-1)
                    nm_ss = torch.maximum(s_sc_max[:, s_idx], s_s_max)
                    old_ss_fin = torch.isfinite(s_sc_max[:, s_idx])
                    cur_ss_fin = torch.isfinite(s_s_max)
                    nm_ss_safe = torch.where(cur_ss_fin, nm_ss, torch.zeros_like(nm_ss))
                    os_ss = torch.where(
                        old_ss_fin & torch.isfinite(nm_ss),
                        torch.exp((s_sc_max[:, s_idx] - nm_ss).clamp_max(0.0)),
                        torch.zeros_like(nm_ss),
                    )
                    add_ss = torch.where(
                        in_s & cur_ss_fin.unsqueeze(-1),
                        torch.exp((s_safe - nm_ss_safe.unsqueeze(-1)).clamp_max(0.0)),
                        torch.zeros_like(s_safe),
                    ).sum(dim=-1)
                    s_sc_sum[:, s_idx] = s_sc_sum[:, s_idx] * os_ss + add_ss
                    s_sc_max[:, s_idx] = nm_ss

            top1_match_sum = top1_match_sum + ((arg_t == arg_s) & v_c).to(torch.float64).sum()

            # Exact centered log-partition corrections + exact macro script log-masses (`B11`/`B23`)
            lse_t = torch.log(zt_sum.clamp_min(1e-300))
            lse_s = torch.log(zs_sum.clamp_min(1e-300))
            has_sc_t = torch.isfinite(t_sc_max) & (t_sc_sum > 0.0)
            has_sc_s = torch.isfinite(s_sc_max) & (s_sc_sum > 0.0)
            t_sc_m_safe = torch.where(has_sc_t, t_sc_max, torch.zeros_like(t_sc_max))
            s_sc_m_safe = torch.where(has_sc_s, s_sc_max, torch.zeros_like(s_sc_max))
            t_sc_lse = torch.log(t_sc_sum.clamp_min(1e-300))
            s_sc_lse = torch.log(s_sc_sum.clamp_min(1e-300))

            log_p_script = torch.where(
                has_sc_t,
                (t_sc_m_safe - zt_max.unsqueeze(-1)) + t_sc_lse - lse_t.unsqueeze(-1),
                neg_inf,
            )
            log_q_script = torch.where(
                has_sc_s,
                (s_sc_m_safe - zs_max.unsqueeze(-1)) + s_sc_lse - lse_s.unsqueeze(-1),
                neg_inf,
            )
            p_sc = torch.exp(log_p_script)
            q_sc = torch.exp(log_q_script)

            # Pass 2: exact centered piecewise tokenBregman, ground-truth NLL, head mass,
            # AND directly centered within-script conditional Bregman (`B23`, immune to macro cancellation!)
            within_kl_c = torch.zeros((m_c,), device=dev, dtype=torch.float64)

            for ids_tile, s_tile in _iter_dense_or_stratified_tiles(
                student_head, hs_c, vocab_size=v_size, vocab_chunk_size=eff_v, bias=student_bias, compute_dtype=torch.float64
            ):
                ids_in_range = (ids_tile >= 0) & (ids_tile < v_size)
                eval_ok = eval_ok & ids_in_range.all()
                ids_tile_safe = ids_tile.clamp(0, v_size - 1)
                t_tile = ht64 @ teacher_weight.index_select(0, ids_tile_safe).to(dtype=torch.float64).transpose(0, 1)
                if teacher_bias is not None:
                    t_tile = t_tile + teacher_bias.index_select(0, ids_tile_safe).to(device=dev, dtype=torch.float64).unsqueeze(0)
                t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))

                lp = (t_safe - zt_max.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                lq = (s_safe - zs_max.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                p = torch.exp(lp)
                q = torch.exp(lq)

                # Piecewise cancellation-resistant nonnegative Bregman: p*(expm1(x)-x) for |x|<=16
                x = lq - lp
                small = x.abs() <= 16.0
                breg = torch.where(
                    small,
                    p * (torch.expm1(x.clamp(-16.0, 16.0)) - x),
                    p * (lp - lq) - p + q,
                )
                breg_v = breg * v_f.unsqueeze(-1)
                min_breg_seen = torch.minimum(min_breg_seen, breg_v.amin())
                kl_direct_sum = kl_direct_sum + breg_v.sum()

                g_tile = joint_map_safe.index_select(0, ids_tile_safe)
                joint_kl_sum.scatter_add_(0, g_tile, breg_v.sum(dim=0))

                # Exact-head probability mass coverage
                hm_tile = head_mask_v.index_select(0, ids_tile_safe).to(dtype=torch.float64).unsqueeze(0)
                head_mass_sum = head_mass_sum + (p * hm_tile * v_f.unsqueeze(-1)).sum()

                # Ground-truth NLL & 4-term Knuth TwoSum/TwoDiff compensated excess NLL (`R2-04`/`R3-02`/`R4-01`):
                # Preserves exact low-order residuals across `(t_y, -s_y, m_s, -m_t)` before adding `(lse_s - lse_t)`
                # (recovers exact `0.05` on `t=[0,-T,-T], s=[T,-0.05,0]` at `T=2^46, 1e16, 1e20` AND handles `±DBL_MAX`!).
                is_y = (y_safe.unsqueeze(-1) == ids_tile_safe.unsqueeze(0)) & v_c.unsqueeze(-1) & ids_in_range.unsqueeze(0)
                is_y_f = is_y.to(dtype=torch.float64)
                nll_t_sum = nll_t_sum + ((-lp) * is_y_f).sum()
                nll_s_sum = nll_s_sum + ((-lq) * is_y_f).sum()
                tm_col = zt_max.unsqueeze(-1)
                sm_col = zs_max.unsqueeze(-1)
                lse_diff = (lse_s - lse_t).unsqueeze(-1)
                # Primary Pairing B: TwoDiff(t_y, s_y) + TwoDiff(m_s, m_t) via Knuth EFT
                e_hi = t_safe - s_safe
                e_bb = e_hi - t_safe
                e_lo = (t_safe - (e_hi - e_bb)) - (s_safe + e_bb)
                m_hi = sm_col - tm_col
                m_bb = m_hi - sm_col
                m_lo = (sm_col - (m_hi - m_bb)) - (tm_col + m_bb)
                s_hi = e_hi + m_hi
                s_bb = s_hi - e_hi
                s_lo = (e_hi - (s_hi - s_bb)) + (m_hi - s_bb)
                res_b = s_hi + ((s_lo + (e_lo + m_lo)) + lse_diff)
                # Fallback Pairing A (for opposite-sign DBL_MAX shifts where `t_y - s_y` overflows):
                dt_hi = t_safe - tm_col
                dt_bb = dt_hi - t_safe
                dt_lo = (t_safe - (dt_hi - dt_bb)) - (tm_col + dt_bb)
                ds_hi = s_safe - sm_col
                ds_bb = ds_hi - s_safe
                ds_lo = (s_safe - (ds_hi - ds_bb)) - (sm_col + ds_bb)
                a_hi = dt_hi - ds_hi
                a_bb = a_hi - dt_hi
                a_lo = (dt_hi - (a_hi - a_bb)) - (ds_hi + a_bb)
                res_a = a_hi + ((a_lo + (dt_lo - ds_lo)) + lse_diff)
                dnll_centered = torch.where(torch.isfinite(res_b), res_b, res_a)
                dnll_direct_sum = dnll_direct_sum + (dnll_centered * is_y_f).sum()
                dnll_tile = (dnll_centered * is_y_f).sum(dim=0)
                joint_dnll_sum.scatter_add_(0, g_tile, dnll_tile)

                # B23: Directly centered within-script conditional Bregman:
                # sum_{v in s} P_s * [p_{v|s} * (log p_{v|s} - log q_{v|s}) - p_{v|s} + q_{v|s}]
                # where p_v = P_s * p_{v|s} = exp(lp), avoiding `(total - macro)` cancellation!
                sc_tile = script_map_safe.index_select(0, ids_tile_safe)  # [tile]
                for s_idx in range(n_scripts):
                    in_s = (sc_tile == s_idx).unsqueeze(0)  # [1, tile]
                    lp_c = (t_safe - t_sc_m_safe[:, s_idx].unsqueeze(-1)) - t_sc_lse[:, s_idx].unsqueeze(-1)
                    lq_c = (s_safe - s_sc_m_safe[:, s_idx].unsqueeze(-1)) - s_sc_lse[:, s_idx].unsqueeze(-1)
                    x_c = lq_c - lp_c
                    small_c = x_c.abs() <= 16.0
                    q_cond = torch.exp(lq_c)
                    p_s_col = p_sc[:, s_idx].unsqueeze(-1)
                    breg_c = torch.where(
                        small_c,
                        p * (torch.expm1(x_c.clamp(-16.0, 16.0)) - x_c),
                        p * (lp_c - lq_c) - p + p_s_col * q_cond,
                    )
                    breg_c_v = torch.where(in_s, breg_c * v_f.unsqueeze(-1), torch.zeros_like(breg_c))
                    min_breg_seen = torch.minimum(min_breg_seen, breg_c_v.amin())
                    within_kl_c = within_kl_c + breg_c_v.sum(dim=-1)

            # Macro script-mass Bregman per context (`MV49`)
            has_lp = torch.isfinite(log_p_script)
            has_lq = torch.isfinite(log_q_script)
            has_p = has_lp & (p_sc > 0.0)
            eval_ok = eval_ok & (~(has_p & (~has_lq))).all()
            lp_sc_s = torch.where(has_lp, log_p_script, torch.zeros_like(log_p_script))
            lq_sc_s = torch.where(has_lq, log_q_script, torch.zeros_like(log_q_script))
            x_sc = lq_sc_s - lp_sc_s
            small_sc = has_p & has_lq & (x_sc.abs() <= 16.0)
            macro_breg = torch.where(
                small_sc,
                p_sc * (torch.expm1(x_sc.clamp(-16.0, 16.0)) - x_sc),
                torch.where(has_p & has_lq, p_sc * (lp_sc_s - lq_sc_s) - p_sc + q_sc, q_sc),
            ) * v_f.unsqueeze(-1)
            macro_kl_c = macro_breg.sum(dim=-1)
            script_mass_kl_sum = script_mass_kl_sum + macro_kl_c.sum()
            within_script_kl_sum = within_script_kl_sum + within_kl_c.sum()

    denom = total_tokens.to(dtype=torch.float64).clamp_min(1.0)
    has_tok = total_tokens > 0
    kl_direct = kl_direct_sum / denom
    nll_t = nll_t_sum / denom
    nll_s = nll_s_sum / denom
    delta_nll = dnll_direct_sum / denom
    # B23 / R2-09: Test actual FP64 exponential finiteness directly (never suppress representable `exp(709.5)`!)
    nan_f64 = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    ppl_t_raw = torch.exp(nll_t)
    ppl_s_raw = torch.exp(nll_s)
    rel_ppl_raw = torch.expm1(delta_nll)
    ppl_t = torch.where(torch.isfinite(ppl_t_raw), ppl_t_raw, nan_f64)
    ppl_s = torch.where(torch.isfinite(ppl_s_raw), ppl_s_raw, nan_f64)
    rel_ppl = torch.where(torch.isfinite(rel_ppl_raw), rel_ppl_raw, nan_f64)
    top1_agree = top1_match_sum / denom
    head_mass = head_mass_sum / denom
    script_mass_kl = script_mass_kl_sum / denom
    within_script_kl = within_script_kl_sum / denom
    joint_kl = joint_kl_sum / denom
    joint_dnll = joint_dnll_sum / denom

    # Exact lossless identity residuals BEFORE any clipping (§4.8!)
    kl_sum_err = torch.abs(kl_direct - joint_kl.sum())
    dnll_sum_err = torch.abs(delta_nll - joint_dnll.sum())
    chain_err = torch.abs(kl_direct - (script_mass_kl + within_script_kl))
    kl_tol = cfg.decomp_abs_tol + cfg.decomp_rel_tol * kl_direct.abs()
    dnll_tol = cfg.decomp_abs_tol + cfg.decomp_rel_tol * delta_nll.abs()
    decomp_ok = (
        eval_ok
        & has_tok
        & torch.isfinite(kl_direct)
        & torch.isfinite(nll_t)
        & torch.isfinite(nll_s)
        & torch.isfinite(script_mass_kl)
        & torch.isfinite(within_script_kl)
        & (kl_sum_err <= kl_tol)
        & (dnll_sum_err <= dnll_tol)
        & (chain_err <= kl_tol)
        & (min_breg_seen >= -1e-12)
    )

    device_out = {
        "scored_tokens": total_tokens,
        "kl_direct": kl_direct,
        "teacher_nll": nll_t,
        "student_nll": nll_s,
        "excess_nll": delta_nll,
        "teacher_ppl": ppl_t,
        "student_ppl": ppl_s,
        "relative_ppl_change": rel_ppl,
        "top1_agreement": top1_agree,
        "exact_head_coverage_mass": head_mass,
        "script_mass_kl": script_mass_kl,
        "within_script_kl": within_script_kl,
        "joint_kl": joint_kl,
        "joint_dnll": joint_dnll,
        "kl_sum_error": kl_sum_err,
        "dnll_sum_error": dnll_sum_err,
        "chain_rule_error": chain_err,
        "decomposition_verified": decomp_ok,
    }
    if not sync_report:
        return device_out

    # Single host boundary export into structured §4.9 Exp D breakdown dictionary!
    j_kl = joint_kl.detach().to("cpu").reshape(n_scripts, NUM_FREQ_DECILES_V80).tolist()
    j_dn = joint_dnll.detach().to("cpu").reshape(n_scripts, NUM_FREQ_DECILES_V80).tolist()
    sc_cnts = script_gt_count.detach().to("cpu").tolist()
    dc_cnts = decile_gt_count.detach().to("cpu").tolist()

    script_bd: Dict[str, Any] = {}
    for s_i, s_name in enumerate(CANONICAL_SCRIPTS_V80):
        script_bd[s_name] = {
            "kl": float(sum(j_kl[s_i])),
            "excess_nll": float(sum(j_dn[s_i])),
            "gt_tokens": int(sc_cnts[s_i]),
        }
    freq_bd: Dict[str, Any] = {}
    for d_i in range(NUM_FREQ_DECILES_V80):
        freq_bd[f"decile_{d_i}"] = {
            "kl": float(sum(j_kl[s_i][d_i] for s_i in range(n_scripts))),
            "excess_nll": float(sum(j_dn[s_i][d_i] for s_i in range(n_scripts))),
            "gt_tokens": int(dc_cnts[d_i]),
        }
    sf_bd: Dict[str, Any] = {}
    for s_i, s_name in enumerate(CANONICAL_SCRIPTS_V80):
        sf_bd[s_name] = {
            f"decile_{d_i}": {"kl": float(j_kl[s_i][d_i]), "excess_nll": float(j_dn[s_i][d_i])}
            for d_i in range(NUM_FREQ_DECILES_V80)
        }

    def _opt_finite(t: torch.Tensor) -> Optional[float]:
        v = float(t.detach().to("cpu").item())
        return v if math.isfinite(v) else None

    rel_ppl_val = _opt_finite(rel_ppl)
    rel_ppl_pct_raw = (100.0 * rel_ppl_val) if rel_ppl_val is not None else None
    rel_ppl_pct = rel_ppl_pct_raw if (rel_ppl_pct_raw is not None and math.isfinite(rel_ppl_pct_raw)) else None
    return {
        "scored_tokens": int(total_tokens.detach().to("cpu").item()),
        "teacher_nll": float(nll_t.detach().to("cpu").item()),
        "student_nll": float(nll_s.detach().to("cpu").item()),
        "excess_nll": float(delta_nll.detach().to("cpu").item()),
        "teacher_ppl": _opt_finite(ppl_t),
        "student_ppl": _opt_finite(ppl_s),
        "relative_ppl_change": rel_ppl_val,
        "relative_ppl_change_pct": rel_ppl_pct,
        "forward_kl": float(kl_direct.detach().to("cpu").item()),
        "top1_agreement": float(top1_agree.detach().to("cpu").item()),
        "exact_head_coverage_mass": float(head_mass.detach().to("cpu").item()),
        "script_mass_kl": float(script_mass_kl.detach().to("cpu").item()),
        "within_script_kl": float(within_script_kl.detach().to("cpu").item()),
        "kl_sum_error": float(kl_sum_err.detach().to("cpu").item()),
        "dnll_sum_error": float(dnll_sum_err.detach().to("cpu").item()),
        "chain_rule_error": float(chain_err.detach().to("cpu").item()),
        "decomposition_verified": bool(decomp_ok.detach().to("cpu").item()),
        "script_breakdown": script_bd,
        "frequency_breakdown": freq_bd,
        "script_frequency_breakdown": sf_bd,
    }


def _unwrap_lm_backbone_v80(model: nn.Module) -> nn.Module:
    """Resolve causal LM backbone across `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM`,
    `Qwen2ForCausalLM`, and miniature test models."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None:
            return lm
        if hasattr(inner, "embed_tokens") or hasattr(inner, "layers"):
            return inner
    return model


def _get_embed_and_head_refs_v80(model: nn.Module) -> Tuple[nn.Module, str, nn.Module, str]:
    """Return `(embed_parent, embed_attr, head_parent, head_attr)` for safe temporary vocab swap."""
    bb = _unwrap_lm_backbone_v80(model)
    if hasattr(bb, "embed_tokens"):
        e_parent, e_attr = bb, "embed_tokens"
    elif hasattr(model, "embed_tokens"):
        e_parent, e_attr = model, "embed_tokens"
    elif hasattr(model, "tok_emb"):
        e_parent, e_attr = model, "tok_emb"
    else:
        raise AttributeError(f"Cannot locate input embedding on {type(model).__name__}")
    if hasattr(model, "lm_head"):
        h_parent, h_attr = model, "lm_head"
    else:
        raise AttributeError(f"Cannot locate lm_head on {type(model).__name__}")
    return e_parent, e_attr, h_parent, h_attr


@torch.no_grad()
def _forward_final_hidden_v80(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Extract final pre-`lm_head` hidden states `[B, T, d]` without computing `[B, T, V]` logits!"""
    if hasattr(model, "forward_hidden") and callable(model.forward_hidden):
        return model.forward_hidden(input_ids)
    bb = _unwrap_lm_backbone_v80(model)
    out = bb(input_ids=input_ids, use_cache=False, return_dict=True)
    h = getattr(out, "last_hidden_state", None)
    if h is None:
        h = out[0]
    return h


@torch.no_grad()
def evaluate_four_arm_vocab_swap_v80(
    teacher_model: nn.Module,
    student_backbone_model: nn.Module,
    student_vocab: StratifiedMultiSubspaceVocabV80,
    domain_token_batches: Mapping[str, Sequence[torch.Tensor]],
    taxonomy: VocabTaxonomyV80,
    cfg: MinimaxVocabConfigV80,
) -> Dict[str, Any]:
    """Experiment C — Exact 4-arm tied vocab-swap isolation (`TT`, `TS`, `ST`, `SS`) +
    fixed-hidden output-only swap (`TS_fixed_hidden`) on the EXACT same token sequences (`MV08`–`MV09`, `MV40`).

    Always restores original embeddings inside `try/finally:` so neither model is left mutated!"""
    t_ep, t_ea, t_hp, t_ha = _get_embed_and_head_refs_v80(teacher_model)
    s_ep, s_ea, _, _ = _get_embed_and_head_refs_v80(student_backbone_model)
    orig_t_emb = getattr(t_ep, t_ea)
    orig_s_emb = getattr(s_ep, s_ea)
    t_head = getattr(t_hp, t_ha)
    w_teacher = t_head.weight.detach()
    b_teacher = None if getattr(t_head, "bias", None) is None else t_head.bias.detach()
    dev = w_teacher.device
    s_emb_wrap = student_vocab.as_input_embedding_wrapper()

    def _capture_domain_hiddens(mod: nn.Module, seqs: Sequence[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        hs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        for seq in seqs:
            # R2-08: Validate integer token dtype BEFORE converting to int64!
            if seq.dtype not in _INT_DTYPES:
                raise ValueError(f"Evaluation token batch must have an integer dtype, got {seq.dtype}")
            seq_d = seq.to(device=dev, dtype=torch.int64)
            if seq_d.ndim != 2 or int(seq_d.shape[1]) < 2:
                raise ValueError(f"Evaluation token batch must be [B, T>=2], got {tuple(seq_d.shape)}")
            h = _forward_final_hidden_v80(mod, seq_d[:, :-1])
            hs.append(h.reshape(-1, int(h.shape[-1])))
            ys.append(seq_d[:, 1:].reshape(-1))
        return hs, ys

    per_domain: Dict[str, Any] = {}
    try:
        for d_name, seqs in domain_token_batches.items():
            # 1. TT: Teacher vocab + Teacher backbone
            setattr(t_ep, t_ea, orig_t_emb)
            h_tt, y_list = _capture_domain_hiddens(teacher_model, seqs)

            # 2. TS (full tied swap): Student vocab input & output + Teacher backbone
            setattr(t_ep, t_ea, s_emb_wrap)
            h_ts, _ = _capture_domain_hiddens(teacher_model, seqs)
            setattr(t_ep, t_ea, orig_t_emb)

            # 3. ST: Teacher vocab input & output + Student backbone
            setattr(s_ep, s_ea, orig_t_emb)
            h_st, _ = _capture_domain_hiddens(student_backbone_model, seqs)

            # 4. SS: Student vocab input & output + Student backbone
            setattr(s_ep, s_ea, s_emb_wrap)
            h_ss, _ = _capture_domain_hiddens(student_backbone_model, seqs)
            setattr(s_ep, s_ea, orig_s_emb)

            # Evaluate all arms against exact TT teacher reference!
            m_tt = evaluate_streamed_bregman_decomposition_v80(
                w_teacher, w_teacher, h_tt, h_tt, y_list, taxonomy, cfg, teacher_bias=b_teacher, student_bias=b_teacher
            )
            m_ts = evaluate_streamed_bregman_decomposition_v80(
                w_teacher, student_vocab, h_tt, h_ts, y_list, taxonomy, cfg, teacher_bias=b_teacher
            )
            m_ts_fixed = evaluate_streamed_bregman_decomposition_v80(
                w_teacher, student_vocab, h_tt, h_tt, y_list, taxonomy, cfg, teacher_bias=b_teacher
            )
            m_st = evaluate_streamed_bregman_decomposition_v80(
                w_teacher, w_teacher, h_tt, h_st, y_list, taxonomy, cfg, teacher_bias=b_teacher, student_bias=b_teacher
            )
            m_ss = evaluate_streamed_bregman_decomposition_v80(
                w_teacher, student_vocab, h_tt, h_ss, y_list, taxonomy, cfg, teacher_bias=b_teacher
            )

            # Exact MV09 four-arm NLL interaction & MV40 tied input-embedding hidden-shift interaction (`R3-02`):
            # Use stable cancellation-free per-arm `excess_nll` directly (NEVER subtract absolute `student_nll - nll_tt`!)
            dn_ts = m_ts["excess_nll"]
            dn_ts_fixed = m_ts_fixed["excess_nll"]
            dn_st = m_st["excess_nll"]
            dn_ss = m_ss["excess_nll"]
            nll_interaction = dn_ss - dn_ts - dn_st
            input_embed_shift_nll = dn_ts - dn_ts_fixed
            per_domain[d_name] = {
                "TT": m_tt,
                "TS": m_ts,
                "TS_fixed_hidden_output_only": m_ts_fixed,
                "ST": m_st,
                "SS": m_ss,
                "exact_nll_accounting": {
                    "delta_nll_vocab_only_TS": dn_ts,
                    "delta_nll_output_only_TS_fixed_hidden": dn_ts_fixed,
                    "delta_nll_tied_input_embed_shift": input_embed_shift_nll,
                    "delta_nll_backbone_only_ST": dn_st,
                    "delta_nll_full_SS": dn_ss,
                    "nll_interaction_MV09": nll_interaction,
                    "identity_residual": abs(dn_ss - (dn_ts + dn_st + nll_interaction)),
                },
            }
    finally:
        setattr(t_ep, t_ea, orig_t_emb)
        setattr(s_ep, s_ea, orig_s_emb)

    return per_domain


def check_gap1_acceptance_gates_v80(
    *,
    total_params: int,
    max_total_params: int,
    domain_reports: Mapping[str, Mapping[str, Any]],
    vocab_params: Optional[int] = None,
    max_vocab_params: Optional[int] = None,
    compilation_verified: bool = True,
    four_arm_verified: Optional[bool] = None,
    downstream_teacher_acc: Optional[float] = None,
    downstream_student_acc: Optional[float] = None,
    downstream_teacher_correct: Optional[int] = None,
    downstream_student_correct: Optional[int] = None,
    downstream_total_examples: Optional[int] = None,
    downstream_protocol_verified: Optional[bool] = None,
    gpu_purity_verified: Optional[bool] = None,
    required_domains: Sequence[str] = CANONICAL_DOMAINS_V80,
) -> Dict[str, Any]:
    """Exact Review Gap #1 acceptance gates (`§4.10`, `MV13`, `MV44`–`MV46`, `R2-01`/`R2-08`/`R2-09`/`R4-04`):
      - `total_params <= max_total_params` (default `601,726,784`) and optional `vocab_params <= max_vocab_params`
      - All 5 canonical domains present with strictly FINITE, physically valid, consistent metrics
        (`teacher_nll >= 0`, `student_nll >= 0`, `forward_kl >= 0`, `excess_nll` consistent with
        `student_nll - teacher_nll` within scale-aware tolerance, positive `scored_tokens >= 1`)
      - STRICT `< 5%` PPL degradation in EVERY domain: `max_d delta_nll_d < log(21/20)`!
      - STRICT `< 1 pp` downstream drop: exact integer count check `100*(t - s) < N` or exact Decimal diff `< 0.01`,
        explicitly distinguishing aggregate checks from full 5-task paired-CI protocol certification
      - Genuine boolean `compilation_verified`, `decomposition_verified`, `four_arm_verified`, and `gpu_purity_verified`!"""
    _check_int(total_params, "total_params", min_val=1)
    _check_int(max_total_params, "max_total_params", min_val=1)
    if not isinstance(compilation_verified, bool):
        raise ValueError(f"compilation_verified must be a strict bool, got {compilation_verified!r}")
    if four_arm_verified is not None and not isinstance(four_arm_verified, bool):
        raise ValueError(f"four_arm_verified must be a strict bool or None, got {four_arm_verified!r}")
    if downstream_protocol_verified is not None and not isinstance(downstream_protocol_verified, bool):
        raise ValueError(
            f"downstream_protocol_verified must be a strict bool or None, got {downstream_protocol_verified!r}"
        )
    if gpu_purity_verified is not None and not isinstance(gpu_purity_verified, bool):
        raise ValueError(f"gpu_purity_verified must be a strict bool or None, got {gpu_purity_verified!r}")

    param_ok = total_params <= max_total_params
    vocab_ok: Optional[bool] = None
    if vocab_params is not None or max_vocab_params is not None:
        if vocab_params is None or max_vocab_params is None:
            raise ValueError("vocab_params and max_vocab_params must be provided together")
        _check_int(vocab_params, "vocab_params", min_val=1)
        _check_int(max_vocab_params, "max_vocab_params", min_val=1)
        vocab_ok = vocab_params <= max_vocab_params

    all_dom_present = all(d in domain_reports for d in required_domains)
    log_5pct = math.log(21.0 / 20.0)

    # R3-06 / R4-04: Require complete, physically valid, mutually consistent domain evidence:
    # all 6 mandatory keys, `scored_tokens >= 1`, `forward_kl >= -1e-12`, `teacher_nll >= -1e-12`,
    # `student_nll >= -1e-12`, `|excess_nll - (student_nll - teacher_nll)| <= max(1e-6, 1e-11*scale)`,
    # and strict bool `decomposition_verified`!
    required_domain_keys = ("excess_nll", "forward_kl", "teacher_nll", "student_nll", "scored_tokens", "decomposition_verified")
    metrics_finite = len(domain_reports) > 0
    evidence_keys_complete = len(domain_reports) > 0
    kl_nonneg = len(domain_reports) > 0
    nll_nonneg = len(domain_reports) > 0
    nll_consistent = len(domain_reports) > 0
    finite_dnlls: Dict[str, float] = {}
    decomp_ok = len(domain_reports) > 0
    for d_name, rep in domain_reports.items():
        if not isinstance(rep, Mapping):
            metrics_finite = False
            evidence_keys_complete = False
            kl_nonneg = False
            nll_nonneg = False
            nll_consistent = False
            decomp_ok = False
            continue
        if not all(k in rep for k in required_domain_keys):
            evidence_keys_complete = False
            metrics_finite = False
        raw_dnll = rep.get("excess_nll")
        dnll_val_ok = False
        ex_v = 0.0
        if isinstance(raw_dnll, bool) or not isinstance(raw_dnll, (int, float)) or not math.isfinite(float(raw_dnll)):
            metrics_finite = False
        else:
            ex_v = float(raw_dnll)
            finite_dnlls[str(d_name)] = ex_v
            dnll_val_ok = True
        parsed_nums: Dict[str, float] = {}
        for req_num in ("forward_kl", "teacher_nll", "student_nll"):
            val_k = rep.get(req_num)
            if isinstance(val_k, bool) or not isinstance(val_k, (int, float)) or not math.isfinite(float(val_k)):
                metrics_finite = False
            else:
                fv = float(val_k)
                parsed_nums[req_num] = fv
                if req_num == "forward_kl" and fv < -1e-12:
                    kl_nonneg = False
                if req_num in ("teacher_nll", "student_nll") and fv < -1e-12:
                    nll_nonneg = False
        if dnll_val_ok and ("teacher_nll" in parsed_nums) and ("student_nll" in parsed_nums):
            t_v = parsed_nums["teacher_nll"]
            s_v = parsed_nums["student_nll"]
            nll_scale = max(abs(t_v), abs(s_v))
            cons_tol = max(1e-6, 1e-11 * nll_scale)
            if abs(ex_v - (s_v - t_v)) > cons_tol:
                nll_consistent = False
        else:
            nll_consistent = False
        st_k = rep.get("scored_tokens")
        if isinstance(st_k, bool) or not isinstance(st_k, int) or st_k < 1:
            metrics_finite = False
        dv = rep.get("decomposition_verified")
        if not (isinstance(dv, bool) and dv is True):
            decomp_ok = False

    if four_arm_verified is False:
        decomp_ok = False
        metrics_finite = False

    if (
        metrics_finite
        and evidence_keys_complete
        and kl_nonneg
        and nll_nonneg
        and nll_consistent
        and len(finite_dnlls) == len(domain_reports)
    ):
        worst_dom = max(finite_dnlls.keys(), key=lambda k: finite_dnlls[k])
        max_dnll: Optional[float] = finite_dnlls[worst_dom]
        ppl_lt_5pct = bool(all_dom_present and decomp_ok and (max_dnll < log_5pct))
        # R2-09: Check finiteness AFTER multiplying by 100 so `100.0 * expm1(709)` NEVER emits `Inf`!
        try:
            rp_pct_raw = 100.0 * math.expm1(max_dnll)
            max_rel_ppl_pct: Optional[float] = rp_pct_raw if math.isfinite(rp_pct_raw) else None
        except OverflowError:
            max_rel_ppl_pct = None
    else:
        worst_dom = None
        max_dnll = None
        ppl_lt_5pct = False
        max_rel_ppl_pct = None

    ds_drop: Optional[float] = None
    ds_ok: Optional[bool] = None
    if (
        downstream_teacher_correct is not None
        or downstream_student_correct is not None
        or downstream_total_examples is not None
    ):
        if (
            downstream_teacher_correct is None
            or downstream_student_correct is None
            or downstream_total_examples is None
        ):
            raise ValueError(
                "downstream_teacher_correct, downstream_student_correct, and downstream_total_examples must be provided together"
            )
        tot_ex = _check_int(downstream_total_examples, "downstream_total_examples", min_val=1)
        t_cor = _check_int(downstream_teacher_correct, "downstream_teacher_correct", min_val=0, max_val=tot_ex)
        s_cor = _check_int(downstream_student_correct, "downstream_student_correct", min_val=0, max_val=tot_ex)
        ds_drop = float(t_cor - s_cor) / float(tot_ex)
        ds_ok = bool(100 * (t_cor - s_cor) < tot_ex)
    elif downstream_teacher_acc is not None and downstream_student_acc is not None:
        acc_t = _check_float(downstream_teacher_acc, "downstream_teacher_acc", min_val=0.0, max_val=1.0)
        acc_s = _check_float(downstream_student_acc, "downstream_student_acc", min_val=0.0, max_val=1.0)
        ds_drop = acc_t - acc_s
        ds_ok = bool((Decimal(str(acc_t)) - Decimal(str(acc_s))) < Decimal("0.01"))
    elif downstream_teacher_acc is not None or downstream_student_acc is not None:
        raise ValueError("downstream_teacher_acc and downstream_student_acc must be provided together")

    vocab_pass_eff = True if vocab_ok is None else vocab_ok
    any_checked_failed = (
        (not param_ok)
        or (not vocab_pass_eff)
        or (not all_dom_present)
        or (not evidence_keys_complete)
        or (not metrics_finite)
        or (not kl_nonneg)
        or (not nll_nonneg)
        or (not nll_consistent)
        or (not ppl_lt_5pct)
        or (not decomp_ok)
        or (not compilation_verified)
        or (four_arm_verified is False)
        or (ds_ok is False)
        or (downstream_protocol_verified is False)
        or (gpu_purity_verified is False)
    )
    # R3-06 / R4-04: Fail closed (`False`) immediately if ANY checked gate or evidence requirement fails;
    # return `None` (provisional) ONLY when all supplied checks pass but `four_arm_verified`,
    # `ds_ok`, or `gpu_purity_verified` is not yet supplied!
    overall: Optional[bool]
    if any_checked_failed:
        overall = False
    elif four_arm_verified is None or ds_ok is None or gpu_purity_verified is None:
        overall = None
    else:
        overall = True

    if ds_ok is None:
        ds_cert_level = "not_supplied"
    elif downstream_protocol_verified is True:
        ds_cert_level = "full_five_task_paired_ci"
    else:
        ds_cert_level = "aggregate_score_only"

    return {
        "parameter_cap_pass": param_ok,
        "vocab_budget_pass": vocab_ok,
        "compilation_verified": compilation_verified,
        "four_arm_verified": four_arm_verified,
        "evidence_complete": evidence_keys_complete and (four_arm_verified is not None) and (ds_ok is not None) and (gpu_purity_verified is not None),
        "metrics_finite": metrics_finite,
        "kl_nonnegative": kl_nonneg,
        "nll_nonnegative": nll_nonneg,
        "nll_consistent": nll_consistent,
        "all_domains_present": all_dom_present,
        "log_5pct_threshold": log_5pct,
        "worst_domain": worst_dom,
        "max_excess_nll": max_dnll,
        "max_relative_ppl_change_pct": max_rel_ppl_pct,
        "all_domains_ppl_lt_5pct": ppl_lt_5pct,
        "downstream_acc_drop": ds_drop,
        "downstream_drop_lt_1pp": ds_ok,
        "downstream_protocol_verified": downstream_protocol_verified,
        "downstream_certification_level": ds_cert_level,
        "full_experimental_protocol_certified": bool((overall is True) and (downstream_protocol_verified is True)),
        "decomposition_verified": decomp_ok,
        "gpu_purity_verified": gpu_purity_verified,
        "overall_pass": overall,
    }


# =============================================================================
# 7. Controlled Multi-Domain Live HF Runner (§4.9), Smoke & Exhaustive Self-Test
# =============================================================================


def _pack_domain_token_streams_with_doc_count_v80(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    seq_len: int = 256,
    target_scored_tokens: int = 16384,
) -> Tuple[List[torch.Tensor], int]:
    """Pack token streams into `[1, <= seq_len]` batches and return `(batches, consumed_docs)` (`N01`)."""
    sl = _check_int(seq_len, "seq_len", min_val=2)
    tgt = _check_int(target_scored_tokens, "target_scored_tokens", min_val=1)
    n_full = tgt // (sl - 1)
    rem = tgt % (sl - 1)
    raw_need = n_full * sl + ((rem + 1) if rem > 0 else 0)
    buf: List[int] = []
    consumed_docs = 0
    for txt in texts:
        if not txt or not txt.strip():
            continue
        # R3-03: Reject non-integer / fractional tokenizer outputs before packing!
        enc_ids = tokenizer.encode(txt, add_special_tokens=False)
        buf.extend(_check_int(t, "tokenizer.encode token", min_val=0) for t in enc_ids)
        consumed_docs += 1
        if len(buf) >= raw_need:
            break
    batches: List[torch.Tensor] = []
    emitted = 0
    pos = 0
    while pos + sl <= len(buf) and emitted + (sl - 1) <= tgt:
        batches.append(torch.tensor([buf[pos : pos + sl]], dtype=torch.int64))
        pos += sl
        emitted += sl - 1
    if emitted < tgt and (len(buf) - pos) >= 2:
        need_t = min(len(buf) - pos, sl, (tgt - emitted) + 1)
        if need_t >= 2:
            batches.append(torch.tensor([buf[pos : pos + need_t]], dtype=torch.int64))
    return batches, consumed_docs


def _pack_domain_token_streams_v80(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    seq_len: int = 256,
    target_scored_tokens: int = 16384,
) -> List[torch.Tensor]:
    """Pack token streams into `[1, <= seq_len]` batches so total next-token predictions reach
    `target_scored_tokens` exactly when corpus allows (including partial tail batch `>= 2` tokens)."""
    batches, _ = _pack_domain_token_streams_with_doc_count_v80(
        tokenizer, texts, seq_len=seq_len, target_scored_tokens=target_scored_tokens
    )
    return batches


def _count_scored_tokens_v80(batches: Sequence[torch.Tensor]) -> int:
    """Count exact next-token prediction positions across packed `[B, T>=2]` token batches."""
    total = 0
    for b in batches:
        if b.ndim == 2 and int(b.shape[1]) >= 2:
            total += int(b.shape[0]) * (int(b.shape[1]) - 1)
    return total


def _measure_model_param_breakdown_v80(model: nn.Module) -> Tuple[int, int, int, bool]:
    """Return `(total_params, vocab_params, non_vocab_core_params, is_tied)` from unique model parameters (`B06`)."""
    e_parent, e_attr, h_parent, h_attr = _get_embed_and_head_refs_v80(model)
    emb_mod = getattr(e_parent, e_attr)
    head_mod = getattr(h_parent, h_attr)
    emb_w = getattr(emb_mod, "weight", None)
    head_w = getattr(head_mod, "weight", None)
    head_b = getattr(head_mod, "bias", None)
    vocab_param_ids = set()
    vocab_params = 0
    for p in (emb_w, head_w, head_b):
        if isinstance(p, torch.Tensor) and id(p) not in vocab_param_ids:
            vocab_param_ids.add(id(p))
            vocab_params += int(p.numel())
    seen: set[int] = set()
    total_params = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total_params += int(p.numel())
    core_params = max(0, total_params - vocab_params)
    is_tied = (emb_w is not None) and (head_w is not None) and (emb_w is head_w)
    return total_params, vocab_params, core_params, is_tied


@torch.no_grad()
def _audit_deployed_model_params_v80(
    backbone_model: nn.Module,
    deployed_vocab: StratifiedMultiSubspaceVocabV80,
    *,
    row_tile_size: int = 4096,
) -> Dict[str, Any]:
    """Single authoritative audit of the COMPLETE deduplicated deployed parameter set (`R4-02`):
    active `backbone_model` core parameters (excluding replaced original embed/head tensors) PLUS
    deduplicated `deployed_vocab` parameters. Computes size, finiteness (including tiled deployed
    embedding reconstruction AND every deployed core tensor), and trainable count from ONE set!"""
    e_parent, e_attr, h_parent, h_attr = _get_embed_and_head_refs_v80(backbone_model)
    emb_mod = getattr(e_parent, e_attr)
    head_mod = getattr(h_parent, h_attr)
    replaced_vocab_ids = {
        id(p)
        for p in (
            getattr(emb_mod, "weight", None),
            getattr(head_mod, "weight", None),
            getattr(head_mod, "bias", None),
        )
        if isinstance(p, torch.Tensor)
    }
    seen_ids: set[int] = set()
    deployed_core_tensors: List[torch.Tensor] = []
    for p in backbone_model.parameters():
        pid = id(p)
        if pid in replaced_vocab_ids or pid in seen_ids:
            continue
        seen_ids.add(pid)
        deployed_core_tensors.append(p)

    deployed_vocab_tensors: List[torch.Tensor] = []
    for p in deployed_vocab.parameters():
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        deployed_vocab_tensors.append(p)

    core_params = sum(int(p.numel()) for p in deployed_core_tensors)
    vocab_params = sum(int(p.numel()) for p in deployed_vocab_tensors)
    trainable_core_params = sum(int(p.numel()) for p in deployed_core_tensors if p.requires_grad)
    trainable_vocab_params = sum(int(p.numel()) for p in deployed_vocab_tensors if p.requires_grad)

    core_finite = True
    for p in deployed_core_tensors:
        if not bool(torch.isfinite(p).all().detach().to("cpu").item()):
            core_finite = False
            break
    vocab_finite = bool(
        deployed_vocab.verify_deployed_parameters_finite_device(row_tile_size).detach().to("cpu").item()
    )
    return {
        "core_params": core_params,
        "vocab_params": vocab_params,
        "total_params": core_params + vocab_params,
        "trainable_core_params": trainable_core_params,
        "trainable_vocab_params": trainable_vocab_params,
        "trainable_params": trainable_core_params + trainable_vocab_params,
        "core_parameters_finite": core_finite,
        "vocab_parameters_finite": vocab_finite,
        "deployed_parameters_finite": core_finite and vocab_finite,
    }


def _build_m3_discrete_catalog_v80(
    base_plan: StratifiedVocabPlanV80,
    *,
    allow_residual_rank: int = 16,
    rank_delta: int = 32,
    min_head_floors: Optional[Sequence[int]] = None,
    vary_heads: bool = True,
) -> List[List[Tuple[int, int, int]]]:
    """Build a structured exact-GCD-friendly discrete per-cluster candidate catalog
    `(head_size, tied_rank, residual_rank)` around `base_plan` for M3 Bellman-DP + Hedge (`B07`/`B10`/`R2-02`):
      - Jointly optimizes BOTH exact-head sizes (`h_c >= floor_c`) AND tied/semi-untied ranks!
      - Preserves exact integer GCD `>= 512` on Qwen3.5 (`d % 64 == 0`, `h_step = 512`, `rd = 32`)
        so exact integer DP fits well inside `65,536` bins with zero approximation."""
    d = base_plan.hidden_size
    v_total = base_plan.vocab_size
    rank_strict_cap = (v_total - 1) if v_total > 1 else 1
    c_cnt = len(base_plan.cluster_sizes)
    u_opt = _check_int(allow_residual_rank, "allow_residual_rank", min_val=0)
    rd = _check_int(rank_delta, "rank_delta", min_val=1)
    if min_head_floors is not None and len(min_head_floors) != c_cnt:
        raise ValueError(f"min_head_floors length ({len(min_head_floors)}) != n_clusters ({c_cnt})")

    align64 = (d >= 64) and (d % 64 == 0)
    catalog: List[List[Tuple[int, int, int]]] = []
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

        # R2-02: Allow head-size variation while preserving exact GCD on large `d % 64 == 0` models!
        h_cands: List[int] = [h_c]
        if vary_heads:
            if align64:
                # 512-token head step keeps `(t_c - 512)` divisible by 64 and delta cost divisible by 512!
                if ((t_c + d) % 64 == 0) and t_c >= 1024 and (h_c + 512 <= n_c):
                    h_cands.append(h_c + 512)
                if ((t_c + d) % 64 == 0) and (h_c - 512 >= fl_c):
                    h_cands.insert(0, h_c - 512)
            else:
                h_step = max(1, t_c // 4)
                if h_c + h_step <= n_c:
                    h_cands.append(h_c + h_step)
                if h_c - h_step >= fl_c and (h_c - h_step) not in h_cands:
                    h_cands.insert(0, h_c - h_step)

        opts_set: List[Tuple[int, int, int]] = []
        for hc_i in h_cands:
            tc_i = n_c - hc_i
            if tc_i == 0:
                pair = (hc_i, 0, 0)
                if pair not in opts_set:
                    opts_set.append(pair)
                continue
            max_r = min(tc_i, d, rank_strict_cap)
            rc_base = min(r_c, max_r)
            if align64 and c_cnt > 1 and ((tc_i + d) % 64 != 0):
                r_list = [rc_base]
            else:
                step_c = rd if rd <= max_r else max(1, max_r)
                r_cands_raw: List[int] = [rc_base]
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


def build_four_tier_pooled_plan_and_taxonomy_v80(
    *,
    name: str,
    vocab_size: int,
    hidden_size: int,
    global_freq_order: Sequence[int],
    max_vocab_params: int,
    fixed_core_params: int,
    max_total_params: int,
    base_taxonomy: VocabTaxonomyV80,
    device: torch.device,
) -> Tuple[StratifiedVocabPlanV80, VocabTaxonomyV80]:
    """Construct the EXACT frozen Candidate A shared-basis 4-tier comparator (`R3-05`, `MV44`):
      - Tier 0: Exact head rows (`32,768` on Qwen3.5-0.8B, `r = 0`),
      - Tiers 1–4: Nested ranks (`640 / 448 / 352 / 288` on Qwen3.5-0.8B) over ONE shared basis
        (`shared_tail_basis=True`) + `tail_bias=True` + `tail_scale=True` + `input_mean=True`!
    Matches Candidate A's exact `116,982,784` vocabulary parameters bit-for-bit on Qwen3.5-0.8B
    and strictly enforces `plan.vocab_params <= max_vocab_params` for any vocabulary size."""
    v = _check_int(vocab_size, "vocab_size", min_val=1)
    d = _check_int(hidden_size, "hidden_size", min_val=1)
    max_vp = _check_int(max_vocab_params, "max_vocab_params", min_val=1)
    core_p = _check_int(fixed_core_params, "fixed_core_params", min_val=0)
    max_tp = _check_int(max_total_params, "max_total_params", min_val=1)
    if core_p >= max_tp:
        raise ValueError(f"fixed_core_params ({core_p}) >= max_total_params ({max_tp})")
    eff_vp = min(max_vp, max_tp - core_p)
    rank_cap = (v - 1) if v > 1 else 1
    # R3-03: Strictly validate integer permutation `global_freq_order` (reject floats like `[0.9,1.9,...]`!)
    order_list = [_check_int(x, f"global_freq_order[{i}]", min_val=0, max_val=v - 1) for i, x in enumerate(global_freq_order)]
    if len(order_list) != v or len(set(order_list)) != v:
        raise ValueError(f"global_freq_order must be a bijective permutation of 0..{v - 1}")

    # Exact Qwen3.5-0.8B frozen Candidate A shared-basis 4-tier architecture (`MV44`: 116,982,784 EXACT!)
    if (
        v == QWEN35_0P8B_VOCAB_SIZE
        and d == QWEN35_0P8B_HIDDEN_SIZE
        and eff_vp >= QWEN35_0P8B_CAND_A_VOCAB_PARAMS
    ):
        t_sizes: Tuple[int, ...] = (32_768, 26_944, 40_416, 67_360, 80_832)
        t_heads: Tuple[int, ...] = (32_768, 0, 0, 0, 0)
        t_ranks: Tuple[int, ...] = (0, 640, 448, 352, 288)
        t_bias = True
        t_scale = True
        t_mean = True
        use_shared = True
    else:
        # Proportional Candidate A shared-basis 4-tier architecture strictly <= `eff_vp`!
        h0 = min(v, max(1, int(round((32_768.0 / 248_320.0) * v))))
        t_bias = True
        t_scale = True
        t_mean = True
        use_shared = True

        def _overhead(h_try: int, tb: bool, ts: bool, im: bool) -> int:
            rem_t = v - h_try
            return h_try * d + (rem_t if tb else 0) + (rem_t if ts else 0) + (d if im else 0)

        # Degrade optional boosters cleanly ONLY if budget is ultra-tight (e.g. max_vocab_params=5!)
        while h0 > 0 and _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            h0 -= 1
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            t_mean = False
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            t_scale = False
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            t_bias = False
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            raise ValueError(f"Cannot build feasible 4-tier pooled plan within max_vocab_params={eff_vp}")

        rem_tail = v - h0
        if rem_tail >= 4:
            s1 = max(1, (rem_tail * 2) // 16)
            s2 = max(1, (rem_tail * 3) // 16)
            s3 = max(1, (rem_tail * 5) // 16)
            s4 = rem_tail - s1 - s2 - s3
            if s4 < 1:
                s4 = 1
                s3 = max(1, rem_tail - s1 - s2 - s4)
            t_sizes = (h0, s1, s2, s3, s4) if h0 > 0 else (s1, s2, s3, s4)
            t_heads = (h0, 0, 0, 0, 0) if h0 > 0 else (0, 0, 0, 0)
            n_t = len(t_sizes)
            ranks_m = [0] * n_t
            start_idx = 1 if h0 > 0 else 0

            def _cost_shared(rm: Sequence[int]) -> int:
                r_mx = max((rm[i] for i in range(n_t) if t_sizes[i] - t_heads[i] > 0), default=0)
                tot_c = _overhead(h0, t_bias, t_scale, t_mean) + d * r_mx
                for i in range(start_idx, n_t):
                    tot_c += t_sizes[i] * rm[i]
                return tot_c

            # Allocate nested descending ranks `r1 >= r2 >= r3 >= r4` (Candidate A ratios ~20:14:11:9)
            step_weights = (20, 14, 11, 9)
            base_step = max(1, min(16, d // 16))
            progressed = True
            while progressed:
                progressed = False
                for off, w_mult in enumerate(step_weights):
                    idx = start_idx + off
                    if idx >= n_t:
                        continue
                    max_ri = min(t_sizes[idx], d, rank_cap)
                    if ranks_m[idx] >= max_ri:
                        continue
                    inc = min(max(1, (base_step * w_mult) // 9), max_ri - ranks_m[idx])
                    while inc > 0:
                        cand_r = list(ranks_m)
                        cand_r[idx] += inc
                        if _cost_shared(cand_r) <= eff_vp:
                            break
                        inc //= 2
                    if inc > 0:
                        ranks_m[idx] += inc
                        progressed = True
            t_ranks = tuple(ranks_m)
        else:
            t_sizes = (v,)
            t_heads = (h0,)
            use_shared = False
            p_rem = max(0, eff_vp - _overhead(h0, t_bias, t_scale, t_mean))
            p_r = min(rem_tail, d, rank_cap, p_rem // max(1, rem_tail + d)) if rem_tail > 0 else 0
            t_ranks = (p_r,)

    n_tiers = len(t_sizes)
    t_names = tuple(f"tier_{i}_pooled_freq" for i in range(n_tiers))
    c_tok_ids: List[torch.Tensor] = []
    cid_vec = torch.zeros((v,), device=device, dtype=torch.int64)
    cursor = 0
    for i, sz in enumerate(t_sizes):
        slice_ids = torch.tensor(order_list[cursor : cursor + sz], device=device, dtype=torch.int64)
        c_tok_ids.append(slice_ids)
        if sz > 0:
            cid_vec.scatter_(0, slice_ids, torch.full((sz,), i, device=device, dtype=torch.int64))
        cursor += sz

    plan = StratifiedVocabPlanV80(
        name=name,
        vocab_size=v,
        hidden_size=d,
        cluster_names=t_names,
        cluster_sizes=t_sizes,
        head_sizes=t_heads,
        tied_ranks=t_ranks,
        residual_ranks=tuple(0 for _ in range(n_tiers)),
        tail_bias=t_bias,
        tail_scale=t_scale,
        input_mean=t_mean,
        shared_tail_basis=use_shared,
        fixed_core_params=core_p,
        max_total_params=max_tp,
    )
    plan.validate()
    if plan.vocab_params > eff_vp:
        raise RuntimeError(f"4-tier pooled plan vocab_params ({plan.vocab_params}) > max_vocab_params ({eff_vp})")
    tax = VocabTaxonomyV80(
        vocab_size=v,
        n_clusters=n_tiers,
        cluster_names=t_names,
        script_names=base_taxonomy.script_names,
        cluster_sizes=t_sizes,
        cluster_id=cid_vec,
        script_id=base_taxonomy.script_id,
        frequency_bin=base_taxonomy.frequency_bin,
        joint_group_id=base_taxonomy.joint_group_id,
        is_special=base_taxonomy.is_special,
        is_byte_fallback=base_taxonomy.is_byte_fallback,
        is_mixed_script=base_taxonomy.is_mixed_script,
        cluster_token_ids=tuple(c_tok_ids),
        taxonomy_sha256=_compute_taxonomy_sha256_v80(v, t_names, c_tok_ids, base_digest=base_taxonomy.taxonomy_sha256),
    )
    return plan, tax


def _build_live_dataset_provenance_v80(
    domain_token_counts: Mapping[str, int],
    domain_doc_counts: Mapping[str, int],
) -> List[ev73.DatasetProvenanceV73]:
    """Construct genuine schema-compliant `DatasetProvenanceV73` descriptors for live HF runs."""
    ds_map = {
        "prose": ("Salesforce/wikitext", "wikitext-2-raw-v1(train=cal+val/test)"),
        "math": ("openai/gsm8k", "main(train=cal+val/test)"),
        "code": ("google-research-datasets/mbpp", "full(train=cal+val/test)"),
        "json": ("structured_json_corpus", "disjoint_cal_val/test"),
        "multilingual": ("multilingual_multiscript_corpus", "disjoint_cal_val/test"),
    }
    out: List[ev73.DatasetProvenanceV73] = []
    for dom in CANONICAL_DOMAINS_V80:
        name, split = ds_map[dom]
        out.append(
            ev73.DatasetProvenanceV73(
                name=name,
                split=split,
                domain=dom,
                token_count=int(domain_token_counts.get(dom, 0)),
                n_docs=int(domain_doc_counts.get(dom, 0)),
            )
        )
    return out


def _split_train_cal_val_docs_v80(docs: Sequence[str], domain_name: str) -> Tuple[List[str], List[str]]:
    """Deterministically partition a domain's training documents into strictly disjoint calibration (75%)
    and validation (25%) document lists so held-out `test` is NEVER used for model selection (`B04`)."""
    n = len(docs)
    if n < 2:
        raise ValueError(f"Domain '{domain_name}' train split has only {n} document(s); need >= 2 for disjoint cal/val")
    split_idx = max(1, min(n - 1, (3 * n) // 4))
    return list(docs[:split_idx]), list(docs[split_idx:])


@torch.no_grad()
def run_live_hf_minimax_vocab_benchmark_v80(
    hf_model: str,
    *,
    cfg: MinimaxVocabConfigV80,
    max_vocab_params: Optional[int] = None,
    fixed_core_params: Optional[int] = None,
    max_total_params: Optional[int] = None,
    n_cal_tokens: int = 81920,
    n_eval_tokens_per_domain: int = 8192,
    n_val_tokens_per_domain: Optional[int] = None,
    seq_len: int = 256,
    student_backbone_model: Optional[nn.Module] = None,
    o6_repair_fn: Optional[Callable[[StratifiedMultiSubspaceVocabV80, Mapping[str, Any]], Tuple[StratifiedMultiSubspaceVocabV80, int]]] = None,
    downstream_eval_fn: Optional[Callable[[nn.Module, nn.Module, StratifiedMultiSubspaceVocabV80], Mapping[str, Any]]] = None,
    output_json: Optional[str] = None,
    seed: int = 20260801,
) -> Dict[str, Any]:
    """Run controlled live HF Gap #1 benchmark (`B04`–`B10`, `B19`–`B22`):
      - `Exp A`: Strictly equal-token calibration coverage (English-only vs 5-domain uniform vs Hedge),
      - `Exp B`: Full matched-budget architecture matrix (`A0_pooled_english_only`,
        `A0_pooled_uniform_multidomain`, `A1_stratified_heads_pooled_tail`,
        `A2_pooled_heads_clustered_tails`, `M1`, `M2`, `M3`),
      - `Exp C`: Exact 4-arm vocab-swap isolation (`TT`/`TS`/`ST`/`SS`, supporting distinct `student_backbone_model`),
      - `Exp D`: Full 60-cell `script × decile` + `partitionKLChain` breakdown retained for EVERY valid arm,
      - `Exp E`: Strict zero-step record kept cleanly separate from optional `o6_repair_fn` record,
      - `Exp F`: Optional `downstream_eval_fn` exact integer/Decimal `< 1 pp` acceptance gate!
      - Model selection runs STRICTLY on disjoint `val` split carved from `train` — NEVER on `test` (`B04`)!"""
    # Early validation BEFORE any expensive HF model or dataset loader calls (§6)
    if not isinstance(hf_model, str) or not hf_model.strip() or "\x00" in hf_model:
        raise ValueError(f"hf_model must be a clean non-empty locator, got {hf_model!r}")
    cfg.validate()
    _check_int(n_cal_tokens, "n_cal_tokens", min_val=10)
    if n_cal_tokens % len(CANONICAL_DOMAINS_V80) != 0:
        raise ValueError(f"n_cal_tokens ({n_cal_tokens}) must be divisible by {len(CANONICAL_DOMAINS_V80)}")
    _check_int(n_eval_tokens_per_domain, "n_eval_tokens_per_domain", min_val=16)
    per_dom_cal = n_cal_tokens // len(CANONICAL_DOMAINS_V80)
    val_tok_per_dom = (
        min(n_eval_tokens_per_domain, max(5, per_dom_cal))
        if n_val_tokens_per_domain is None
        else _check_int(n_val_tokens_per_domain, "n_val_tokens_per_domain", min_val=1)
    )
    _check_int(seq_len, "seq_len", min_val=8)
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    if max_vocab_params is not None:
        _check_int(max_vocab_params, "max_vocab_params", min_val=1)
    if fixed_core_params is not None:
        _check_int(fixed_core_params, "fixed_core_params", min_val=0)
    if max_total_params is not None:
        _check_int(max_total_params, "max_total_params", min_val=1)

    from datasets import load_dataset  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dt = _select_live_cuda_dtype(dev)
    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tok = AutoTokenizer.from_pretrained(hf_model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    eval_backbone = model if student_backbone_model is None else student_backbone_model.to(dev).eval()
    backbone_mode = "teacher_backbone_vocab_isolation" if student_backbone_model is None else "distinct_student_backbone"

    _, _, h_parent, h_attr = _get_embed_and_head_refs_v80(model)
    lm_head = getattr(h_parent, h_attr)
    w_teacher = lm_head.weight.detach()
    b_teacher = None if getattr(lm_head, "bias", None) is None else lm_head.bias.detach()
    v_size, d_hid = int(w_teacher.shape[0]), int(w_teacher.shape[1])

    # B06: Measure ACTUAL parameter counts directly from teacher & deployed backbone — NEVER certify an undeployed core reduction!
    total_teacher_params, teacher_vocab_params, teacher_core_params, teacher_is_tied = _measure_model_param_breakdown_v80(model)
    _, _, actual_deployed_core_params, _ = _measure_model_param_breakdown_v80(eval_backbone)

    if max_vocab_params is None:
        max_vp = QWEN35_0P8B_CAND_A_VOCAB_PARAMS if (v_size == QWEN35_0P8B_VOCAB_SIZE and d_hid == QWEN35_0P8B_HIDDEN_SIZE) else int(round(0.46 * (v_size * d_hid)))
    else:
        max_vp = _check_int(max_vocab_params, "max_vocab_params", min_val=1)

    if fixed_core_params is not None and fixed_core_params != actual_deployed_core_params:
        raise ValueError(
            f"fixed_core_params ({fixed_core_params}) does not match actual deployed backbone non-vocab "
            f"core parameters ({actual_deployed_core_params}); pass a compressed student_backbone_model instead of overriding core params"
        )
    core_p = actual_deployed_core_params
    # R2-02: Enforce frozen Candidate A total ceiling (`601,726,784`) by default for Qwen3.5-0.8B
    # so unchanged-core runs NEVER silently certify `615.10M`!
    is_qwen35_ref = (v_size == QWEN35_0P8B_VOCAB_SIZE) and (d_hid == QWEN35_0P8B_HIDDEN_SIZE)
    if max_total_params is None:
        max_tp = QWEN35_0P8B_CAND_A_TOTAL_PARAMS if is_qwen35_ref else (core_p + max_vp)
    else:
        max_tp = _check_int(max_total_params, "max_total_params", min_val=1)
    if core_p >= max_tp:
        raise ValueError(
            f"Actual deployed non-vocab core_params ({core_p}) >= max_total_params ({max_tp}); "
            f"cannot certify total parameter cap without a compressed student_backbone_model"
        )
    eff_max_vp = min(max_vp, max_tp - core_p)

    # Load strictly disjoint real 5-domain train (split into cal + val!) and held-out test corpora (`B04`)
    wt_tr_all = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train") if len(str(r["text"]).strip()) > 60]
    wt_te = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test") if len(str(r["text"]).strip()) > 60]
    gsm_tr_all = [f"Question: {r['question']}\nAnswer: {r['answer']}\n" for r in load_dataset("openai/gsm8k", "main", split="train")]
    gsm_te = [f"Question: {r['question']}\nAnswer: {r['answer']}\n" for r in load_dataset("openai/gsm8k", "main", split="test")]
    mbpp_tr_all = [str(r["code"]) for r in load_dataset("google-research-datasets/mbpp", "full", split="train")]
    mbpp_te = [str(r["code"]) for r in load_dataset("google-research-datasets/mbpp", "full", split="test")]

    # Deterministic structured JSON & multi-script multilingual corpora (strictly disjoint cal/val vs test!)
    json_tr_all = [f'{{"record_id": {i}, "service": "shard_{i % 17}", "metrics": {{"latency_ms": {1.25 * (i + 1):.2f}, "ok": {"true" if i % 2 == 0 else "false"}}}, "tags": ["v80", "k_{i % 31}"]}}\n' for i in range(1, 1600)]
    json_te = [f'{{"record_id": {5000 + i}, "service": "eval_node_{i % 19}", "metrics": {{"latency_ms": {0.85 * (i + 3):.2f}, "ok": {"true" if i % 3 != 0 else "false"}}}, "tags": ["heldout", "m_{i % 29}"]}}\n' for i in range(1, 600)]
    multi_tr_all = [
        f"中文数据第{i}条：大规模语言模型词表压缩与多语言覆盖分析。Русский текст номер {i}: минимаксная оптимизация словаря. النص العربي رقم {i}: ضغط المفردات متعدد اللغات. हिन्दी वाक्य संख्या {i}: बहुभाषी शब्दावली संपीड़न। Français numéro {i}: résumé multilingue.\n"
        for i in range(1, 1400)
    ]
    multi_te = [
        f"评估样本{5000 + i}：跨脚本词表表示与困惑度保持。Тестовый абзац {5000 + i}: равномерное сохранение качества на редких скриптах. عينة اختبار {5000 + i}: تقييم الأداء عبر النصوص المختلفة. परीक्षण अनुच्छेद {5000 + i}: सटीक बहुभाषी मूल्यांकन। Español prueba {5000 + i}: evaluación controlada.\n"
        for i in range(1, 500)
    ]

    train_all = {"prose": wt_tr_all, "math": gsm_tr_all, "code": mbpp_tr_all, "json": json_tr_all, "multilingual": multi_tr_all}
    cal_texts: Dict[str, List[str]] = {}
    val_texts: Dict[str, List[str]] = {}
    for d in CANONICAL_DOMAINS_V80:
        cal_texts[d], val_texts[d] = _split_train_cal_val_docs_v80(train_all[d], d)
    tst_texts = {"prose": wt_te, "math": gsm_te, "code": mbpp_te, "json": json_te, "multilingual": multi_te}

    cal_batches_uniform = {d: _pack_domain_token_streams_v80(tok, cal_texts[d], seq_len=seq_len, target_scored_tokens=per_dom_cal) for d in CANONICAL_DOMAINS_V80}
    cal_batches_eng_only = {"prose": _pack_domain_token_streams_v80(tok, cal_texts["prose"], seq_len=seq_len, target_scored_tokens=n_cal_tokens)}
    val_batches = {d: _pack_domain_token_streams_v80(tok, val_texts[d], seq_len=seq_len, target_scored_tokens=val_tok_per_dom) for d in CANONICAL_DOMAINS_V80}
    tst_batches: Dict[str, List[torch.Tensor]] = {}
    tst_consumed_docs: Dict[str, int] = {}
    for d in CANONICAL_DOMAINS_V80:
        tb_d, doc_d = _pack_domain_token_streams_with_doc_count_v80(
            tok, tst_texts[d], seq_len=seq_len, target_scored_tokens=n_eval_tokens_per_domain
        )
        tst_batches[d] = tb_d
        tst_consumed_docs[d] = doc_d

    # B08: Strictly enforce exact requested token counts across English cal, every multidomain cal domain, val, and test!
    eng_cal_scored = _count_scored_tokens_v80(cal_batches_eng_only["prose"])
    if eng_cal_scored != n_cal_tokens:
        raise ValueError(
            f"English-only calibration corpus shortfall: packed {eng_cal_scored} scored tokens != requested {n_cal_tokens}"
        )
    for d in CANONICAL_DOMAINS_V80:
        c_got = _count_scored_tokens_v80(cal_batches_uniform[d])
        if c_got != per_dom_cal:
            raise ValueError(
                f"Multidomain calibration corpus shortfall for '{d}': packed {c_got} scored tokens != requested {per_dom_cal}"
            )
        v_got = _count_scored_tokens_v80(val_batches[d])
        if v_got != val_tok_per_dom:
            raise ValueError(
                f"Validation corpus shortfall for '{d}': packed {v_got} scored tokens != requested {val_tok_per_dom}"
            )
        t_got = _count_scored_tokens_v80(tst_batches[d])
        if t_got != n_eval_tokens_per_domain:
            raise ValueError(
                f"Held-out test corpus shortfall for '{d}': packed {t_got} scored tokens != requested {n_eval_tokens_per_domain}"
            )

    # Build reference frequency counts strictly from calibration tokens (NEVER from val or test!)
    ref_cnt = [0.0] * v_size
    for seqs in cal_batches_uniform.values():
        for seq in seqs:
            for tid in seq.reshape(-1).tolist():
                if 0 <= tid < v_size:
                    ref_cnt[tid] += 1.0

    taxonomy = build_vocab_taxonomy_v80(v_size, tokenizer=tok, reference_counts=ref_cnt, device=dev)

    # Accumulate streamed English-only equal-token calibration statistics (Exp A) with exact input_ids (`B09`)!
    stats_eng = StreamedMultiDomainStatsV80(1, v_size, d_hid, domain_names=("prose",), device=dev)
    eng_cal_hiddens: List[torch.Tensor] = []
    for seq in cal_batches_eng_only["prose"]:
        seq_d = seq.to(device=dev, dtype=torch.int64)
        x_f = seq_d[:, :-1].reshape(-1)
        h_f = _forward_final_hidden_v80(model, seq_d[:, :-1]).reshape(-1, d_hid)
        y_f = seq_d[:, 1:].reshape(-1)
        stats_eng.update_domain_batch(
            0, h_f, y_f, w_teacher, input_ids=x_f, lm_head_bias=b_teacher,
            vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size,
        )
        eng_cal_hiddens.append(h_f)

    # Accumulate streamed 5-domain equal-token calibration statistics (Exp A / Exp B) with exact input_ids (`B09`)!
    stats_multi = StreamedMultiDomainStatsV80(len(CANONICAL_DOMAINS_V80), v_size, d_hid, domain_names=CANONICAL_DOMAINS_V80, device=dev)
    domain_cal_hiddens: List[List[torch.Tensor]] = []
    for d_idx, d_name in enumerate(CANONICAL_DOMAINS_V80):
        d_hs: List[torch.Tensor] = []
        for seq in cal_batches_uniform[d_name]:
            seq_d = seq.to(device=dev, dtype=torch.int64)
            x_f = seq_d[:, :-1].reshape(-1)
            h_f = _forward_final_hidden_v80(model, seq_d[:, :-1]).reshape(-1, d_hid)
            y_f = seq_d[:, 1:].reshape(-1)
            stats_multi.update_domain_batch(
                d_idx, h_f, y_f, w_teacher, input_ids=x_f, lm_head_bias=b_teacher,
                vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size,
            )
            d_hs.append(h_f)
        domain_cal_hiddens.append(d_hs)

    # Dynamic matched-budget plans for M1 (tied 6-cluster) & M2 (semi-untied 6-cluster) with protected floors (`B10`)
    min_floor_frac = 0.08
    min_head_floors = tuple(
        min(sz, max(1, int(math.ceil(sz * min_floor_frac)))) if sz > 0 else 0
        for sz in taxonomy.cluster_sizes
    )
    m1_plan = build_dynamic_cluster_plan_v80(
        name="M1", cluster_sizes=taxonomy.cluster_sizes, hidden_size=d_hid, max_vocab_params=eff_max_vp,
        min_head_floor_frac=min_floor_frac, residual_rank_per_cluster=0, tail_bias=True,
        fixed_core_params=core_p, max_total_params=max_tp,
    )
    m2_res_req = min(16, max(1, d_hid // 4)) if (v_size > 2 and d_hid >= 4) else 0
    m2_plan = build_dynamic_cluster_plan_v80(
        name="M2", cluster_sizes=taxonomy.cluster_sizes, hidden_size=d_hid, max_vocab_params=eff_max_vp,
        min_head_floor_frac=min_floor_frac, residual_rank_per_cluster=m2_res_req, tail_bias=True,
        fixed_core_params=core_p, max_total_params=max_tp,
    )

    # Compile helper preserving explicit head membership when `preserve_cluster_order=True` (`R2-02`)!
    def _compile_and_bias_arm(
        arm_name: str,
        arm_tax: VocabTaxonomyV80,
        arm_stats: StreamedMultiDomainStatsV80,
        arm_plan: StratifiedVocabPlanV80,
        bias_hiddens: Sequence[Sequence[torch.Tensor]],
        cal_coverage: str,
        *,
        preserve_cluster_order: bool = False,
    ) -> Dict[str, Any]:
        comp = compile_stratified_vocab_from_plan_v80(
            w_teacher, arm_tax, arm_stats, arm_plan, cfg,
            deploy_dtype=load_dt, preserve_cluster_order=preserve_cluster_order,
        )
        ok_flag = bool(comp["ok"].detach().to("cpu").item())
        if cfg.fit_tail_bias and ok_flag and arm_plan.tail_bias:
            tb_r = fit_tail_marginal_bias_minimax_v80(comp["vocab"], w_teacher, bias_hiddens, cfg, teacher_bias=b_teacher)
            ok_flag = ok_flag and bool(tb_r["ok"].detach().to("cpu").item())
        spec_d = compute_spectral_heterogeneity_diagnostics_v80(
            comp["cluster_q_bases"], comp["cluster_evals"], rank_probe=min(64, d_hid)
        )
        return {
            "name": arm_name,
            "plan": comp["plan"],
            "vocab": comp["vocab"],
            "compile_ok": ok_flag,
            "calibration": {
                "coverage": cal_coverage,
                "n_scored_tokens": int(arm_stats.n_tokens.sum().detach().to("cpu").item()),
                "domain_counts": [int(x) for x in arm_stats.n_tokens.detach().to("cpu").tolist()],
                "taxonomy_sha256": arm_tax.taxonomy_sha256,
            },
            "optimization": None,
            "spectral_diagnostics": spec_d,
        }

    # Compile M1 & M2 first so A1 inherits M1's EXACT compiled stratified head token IDs (`R2-02`)!
    m1_arm = _compile_and_bias_arm("M1", taxonomy, stats_multi, m1_plan, domain_cal_hiddens, "uniform_multidomain")
    m2_arm = _compile_and_bias_arm("M2", taxonomy, stats_multi, m2_plan, domain_cal_hiddens, "uniform_multidomain")

    # Exp B comparators (`R2-02`, `N02`):
    #  - A0: 4-tier frequency-partitioned pooled Candidate-A comparator (`preserve_cluster_order=True`)
    #  - A1: M1's EXACT compiled stratified heads + single pooled tail (`preserve_cluster_order=True`!)
    #  - A2: Exact global top-H frequency heads + 6-cluster script-specific tails (`preserve_cluster_order=True`!)
    rank_strict_cap = (v_size - 1) if v_size > 1 else 1
    global_freq_order = sorted(range(v_size), key=lambda tid: (-ref_cnt[tid], tid))
    a0_plan, a0_tax = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="A0_4tier_pooled_baseline",
        vocab_size=v_size,
        hidden_size=d_hid,
        global_freq_order=global_freq_order,
        max_vocab_params=eff_max_vp,
        fixed_core_params=core_p,
        max_total_params=max_tp,
        base_taxonomy=taxonomy,
        device=dev,
    )
    # Also build English-only global frequency order for A0_pooled_english_only
    eng_cnt = [0.0] * v_size
    for seq in cal_batches_eng_only["prose"]:
        for tid in seq.reshape(-1).tolist():
            if 0 <= tid < v_size:
                eng_cnt[tid] += 1.0
    eng_freq_order = sorted(range(v_size), key=lambda tid: (-eng_cnt[tid], tid))
    a0_eng_plan, a0_eng_tax = build_four_tier_pooled_plan_and_taxonomy_v80(
        name="A0_4tier_pooled_english_only",
        vocab_size=v_size,
        hidden_size=d_hid,
        global_freq_order=eng_freq_order,
        max_vocab_params=eff_max_vp,
        fixed_core_params=core_p,
        max_total_params=max_tp,
        base_taxonomy=taxonomy,
        device=dev,
    )

    # A1: Take M1's EXACT compiled stratified head IDs as head block + remaining tokens as ONE pooled tail!
    m1_voc: StratifiedMultiSubspaceVocabV80 = m1_arm["vocab"]
    a1_head_ids = torch.cat([m1_voc.get_head_ids(c).detach().clone() for c in range(taxonomy.n_clusters)], dim=0)
    a1_tail_ids = torch.cat([m1_voc.get_tail_ids(c).detach().clone() for c in range(taxonomy.n_clusters)], dim=0)
    a1_head_n = int(a1_head_ids.numel())
    a1_tail_n = int(a1_tail_ids.numel())
    a1_order = torch.cat([a1_head_ids, a1_tail_ids], dim=0)
    a1_rem = max(0, eff_max_vp - a1_head_n * d_hid - a1_tail_n)
    a1_rank = min(a1_tail_n, d_hid, rank_strict_cap, a1_rem // max(1, a1_tail_n + d_hid)) if a1_tail_n > 0 else 0
    a1_tax = VocabTaxonomyV80(
        vocab_size=v_size, n_clusters=1, cluster_names=("stratified_head_pooled_tail",), script_names=taxonomy.script_names,
        cluster_sizes=(v_size,), cluster_id=torch.zeros((v_size,), device=dev, dtype=torch.int64),
        script_id=taxonomy.script_id, frequency_bin=taxonomy.frequency_bin, joint_group_id=taxonomy.joint_group_id,
        is_special=taxonomy.is_special, is_byte_fallback=taxonomy.is_byte_fallback,
        is_mixed_script=taxonomy.is_mixed_script,
        cluster_token_ids=(a1_order,),
        taxonomy_sha256=_compute_taxonomy_sha256_v80(
            v_size, ("stratified_head_pooled_tail",), (a1_order,), base_digest=taxonomy.taxonomy_sha256
        ),
    )
    a1_plan = StratifiedVocabPlanV80(
        name="A1_stratified_heads_pooled_tail", vocab_size=v_size, hidden_size=d_hid,
        cluster_names=("stratified_head_pooled_tail",), cluster_sizes=(v_size,),
        head_sizes=(a1_head_n,), tied_ranks=(a1_rank,), residual_ranks=(0,),
        tail_bias=True, fixed_core_params=core_p, max_total_params=max_tp,
    )
    a1_plan.validate()

    # A2: Place exact global top-H frequency IDs FIRST in each of the 6 clusters (`preserve_cluster_order=True`)!
    top_h_set = set(global_freq_order[:a1_head_n])
    a2_heads: List[int] = []
    a2_cluster_ids: List[torch.Tensor] = []
    for c in range(taxonomy.n_clusters):
        c_ids_list = taxonomy.cluster_token_ids[c].detach().to("cpu").tolist()
        in_top_h = [tid for tid in c_ids_list if tid in top_h_set]
        not_top_h = [tid for tid in c_ids_list if tid not in top_h_set]
        a2_heads.append(len(in_top_h))
        a2_cluster_ids.append(torch.tensor(in_top_h + not_top_h, device=dev, dtype=torch.int64))
    a2_tax = VocabTaxonomyV80(
        vocab_size=v_size, n_clusters=taxonomy.n_clusters, cluster_names=taxonomy.cluster_names,
        script_names=taxonomy.script_names, cluster_sizes=taxonomy.cluster_sizes,
        cluster_id=taxonomy.cluster_id, script_id=taxonomy.script_id,
        frequency_bin=taxonomy.frequency_bin, joint_group_id=taxonomy.joint_group_id,
        is_special=taxonomy.is_special, is_byte_fallback=taxonomy.is_byte_fallback,
        is_mixed_script=taxonomy.is_mixed_script, cluster_token_ids=tuple(a2_cluster_ids),
        taxonomy_sha256=_compute_taxonomy_sha256_v80(
            v_size, taxonomy.cluster_names, a2_cluster_ids, base_digest=taxonomy.taxonomy_sha256
        ),
    )
    a2_tails = [taxonomy.cluster_sizes[c] - a2_heads[c] for c in range(taxonomy.n_clusters)]
    a2_ranks = [0 for _ in range(taxonomy.n_clusters)]
    def _a2_cost() -> int:
        return sum(
            cluster_storage_params_v80(taxonomy.cluster_sizes[c], a2_heads[c], d_hid, a2_ranks[c], residual_rank=0, tail_bias=True)
            for c in range(taxonomy.n_clusters)
        )
    a2_step = min(16, max(1, d_hid // 4))
    prog = True
    while prog:
        prog = False
        for c in range(taxonomy.n_clusters):
            max_rc = min(a2_tails[c], d_hid, rank_strict_cap)
            if a2_tails[c] == 0 or a2_ranks[c] >= max_rc:
                continue
            st_c = min(a2_step, max_rc - a2_ranks[c])
            if _a2_cost() + (a2_tails[c] + d_hid) * st_c <= eff_max_vp:
                a2_ranks[c] += st_c
                prog = True
    a2_plan = StratifiedVocabPlanV80(
        name="A2_pooled_heads_clustered_tails", vocab_size=v_size, hidden_size=d_hid,
        cluster_names=taxonomy.cluster_names, cluster_sizes=taxonomy.cluster_sizes,
        head_sizes=tuple(a2_heads), tied_ranks=tuple(a2_ranks),
        residual_ranks=tuple(0 for _ in range(taxonomy.n_clusters)),
        tail_bias=True, fixed_core_params=core_p, max_total_params=max_tp,
    )
    a2_plan.validate()

    arms: List[Dict[str, Any]] = [
        _compile_and_bias_arm("A0_pooled_english_only", a0_eng_tax, stats_eng, a0_eng_plan, [eng_cal_hiddens], "english_only", preserve_cluster_order=True),
        _compile_and_bias_arm("A0_pooled_uniform_multidomain", a0_tax, stats_multi, a0_plan, domain_cal_hiddens, "uniform_multidomain", preserve_cluster_order=True),
        _compile_and_bias_arm("A1_stratified_heads_pooled_tail", a1_tax, stats_multi, a1_plan, domain_cal_hiddens, "uniform_multidomain", preserve_cluster_order=True),
        _compile_and_bias_arm("A2_pooled_heads_clustered_tails", a2_tax, stats_multi, a2_plan, domain_cal_hiddens, "uniform_multidomain", preserve_cluster_order=True),
        m1_arm,
        m2_arm,
    ]

    # M3 Bellman-DP + unclipped Hedge Minimax (`B07`/`B10`/`B22` — direct on-device domain_weights handoff!)
    m3_cat = _build_m3_discrete_catalog_v80(
        m1_plan, allow_residual_rank=m2_res_req, rank_delta=32, min_head_floors=min_head_floors
    )
    m3_comp = run_minimax_hedge_compiler_v80(
        w_teacher, taxonomy, stats_multi, m3_cat, eff_max_vp, cfg,
        plan_name="M3_minimax_hedge", min_head_floors=min_head_floors,
        fixed_core_params=core_p, max_total_params=max_tp, deploy_dtype=load_dt,
    )
    m3_ok = bool(m3_comp["ok"].detach().to("cpu").item())
    if cfg.fit_tail_bias and m3_ok:
        # B22: Pass existing on-device `best_domain_weights` tensor directly (ZERO CPU->GPU round-trip!)
        m3_tb = fit_tail_marginal_bias_minimax_v80(
            m3_comp["vocab"], w_teacher, domain_cal_hiddens, cfg, teacher_bias=b_teacher,
            domain_weights=m3_comp["device_summary"]["best_domain_weights"],
        )
        m3_ok = m3_ok and bool(m3_tb["ok"].detach().to("cpu").item())
    m3_spec = compute_spectral_heterogeneity_diagnostics_v80(
        m3_comp["cluster_q_bases"], m3_comp["cluster_evals"], rank_probe=min(64, d_hid)
    )
    arms.append(
        {
            "name": "M3",
            "plan": m3_comp["plan"],
            "vocab": m3_comp["vocab"],
            "compile_ok": m3_ok,
            "calibration": {
                "coverage": "minimax_multidomain",
                "n_scored_tokens": int(stats_multi.n_tokens.sum().detach().to("cpu").item()),
                "domain_counts": [int(x) for x in stats_multi.n_tokens.detach().to("cpu").tolist()],
                "taxonomy_sha256": taxonomy.taxonomy_sha256,
            },
            "optimization": m3_comp["optimization"],
            "spectral_diagnostics": m3_spec,
        }
    )

    # B05: Fail closed if NO candidate arm passed numerical compilation verification!
    valid_arms = [a for a in arms if a["compile_ok"]]
    if not valid_arms:
        raise RuntimeError(
            "Live compilation failed closed: zero candidate arms passed numerical verification "
            f"(statuses: { {a['name']: a['compile_ok'] for a in arms} })"
        )

    # R2-01: Select AND gate on FULL DEPLOYED `SS` whenever a distinct `student_backbone_model` is provided!
    primary_eval_arm = "SS" if student_backbone_model is not None else "TS"

    def _is_four_arm_valid(ev_map: Mapping[str, Mapping[str, Any]]) -> bool:
        for d_k in CANONICAL_DOMAINS_V80:
            for arm_k in ("TT", "TS", "ST", "SS"):
                sub = ev_map[d_k][arm_k]
                if not (isinstance(sub.get("decomposition_verified"), bool) and sub["decomposition_verified"] is True):
                    return False
                for m_k in ("excess_nll", "forward_kl", "teacher_nll", "student_nll"):
                    val_m = sub.get(m_k)
                    if isinstance(val_m, bool) or not isinstance(val_m, (int, float)) or not math.isfinite(float(val_m)):
                        return False
        return True

    def _parse_downstream_callback(
        raw_ds: Mapping[str, Any],
    ) -> Tuple[Optional[float], Optional[float], Optional[int], Optional[int], Optional[int], Optional[bool]]:
        """R2-08 / R4-04: Strictly validate integer counts & optional protocol verification flag."""
        proto_v = raw_ds.get("downstream_protocol_verified")
        if proto_v is not None and not isinstance(proto_v, bool):
            raise ValueError(f"downstream.downstream_protocol_verified must be bool or None, got {proto_v!r}")
        if any(k in raw_ds for k in ("teacher_correct", "student_correct", "total_examples")):
            if not all(k in raw_ds for k in ("teacher_correct", "student_correct", "total_examples")):
                raise ValueError("downstream_eval_fn must return all of teacher_correct, student_correct, total_examples")
            tot_e = _check_int(raw_ds["total_examples"], "downstream.total_examples", min_val=1)
            t_c = _check_int(raw_ds["teacher_correct"], "downstream.teacher_correct", min_val=0, max_val=tot_e)
            s_c = _check_int(raw_ds["student_correct"], "downstream.student_correct", min_val=0, max_val=tot_e)
            return None, None, t_c, s_c, tot_e, proto_v
        if "teacher_acc" in raw_ds or "student_acc" in raw_ds:
            if not ("teacher_acc" in raw_ds and "student_acc" in raw_ds):
                raise ValueError("downstream_eval_fn must return both teacher_acc and student_acc")
            t_a = _check_float(raw_ds["teacher_acc"], "downstream.teacher_acc", min_val=0.0, max_val=1.0)
            s_a = _check_float(raw_ds["student_acc"], "downstream.student_acc", min_val=0.0, max_val=1.0)
            return t_a, s_a, None, None, None, proto_v
        return None, None, None, None, None, proto_v

    # B04 + R2-01 + R3-01: Select winning valid architecture STRICTLY on disjoint `val_batches` using `primary_eval_arm`,
    # and FAIL CLOSED if zero candidates pass 4-arm validation verification!
    val_scores_by_arm: Dict[str, Dict[str, float]] = {}
    for arm in valid_arms:
        val_4arm = evaluate_four_arm_vocab_swap_v80(model, eval_backbone, arm["vocab"], val_batches, taxonomy, cfg)
        arm["val_four_arm_ok"] = _is_four_arm_valid(val_4arm)
        raw_val_scores = {
            d: float(val_4arm[d][primary_eval_arm]["excess_nll"]) for d in CANONICAL_DOMAINS_V80
        }
        val_scores_by_arm[arm["name"]] = {
            d: (v if math.isfinite(v) else None) for d, v in raw_val_scores.items()
        }
        vals_list = list(raw_val_scores.values())
        arm["val_worst_excess_nll"] = max(vals_list) if (arm["val_four_arm_ok"] and all(math.isfinite(x) for x in vals_list)) else float("inf")

    val_valid_arms = [a for a in valid_arms if a["val_four_arm_ok"] and math.isfinite(float(a["val_worst_excess_nll"]))]
    if not val_valid_arms:
        raise RuntimeError(
            "Live validation failed closed: zero candidate arms passed 4-arm validation verification "
            f"(compiled_arms={[a['name'] for a in valid_arms]})"
        )
    best_arm = min(val_valid_arms, key=lambda a: float(a["val_worst_excess_nll"]))

    # Evaluate all valid arms ONCE on untouched held-out `tst_batches` (full 4-arm + 60-cell retention, `B20`!)
    test_eval_by_arm: Dict[str, Dict[str, Any]] = {}
    for arm in valid_arms:
        test_eval_by_arm[arm["name"]] = evaluate_four_arm_vocab_swap_v80(
            model, eval_backbone, arm["vocab"], tst_batches, taxonomy, cfg
        )

    best_name = str(best_arm["name"])
    best_plan: StratifiedVocabPlanV80 = best_arm["plan"]
    best_eval = test_eval_by_arm[best_name]
    best_four_arm_ok = _is_four_arm_valid(best_eval)
    dom_reports = {d: best_eval[d][primary_eval_arm] for d in CANONICAL_DOMAINS_V80}

    # Exp F zero-step downstream evaluation strictly on the zero-step winning vocabulary (`R2-02`)!
    downstream_report: Dict[str, Any] = {}
    ds_t_acc: Optional[float] = None
    ds_s_acc: Optional[float] = None
    ds_t_cor: Optional[int] = None
    ds_s_cor: Optional[int] = None
    ds_tot: Optional[int] = None
    ds_proto_v: Optional[bool] = None
    if downstream_eval_fn is not None:
        raw_ds = dict(downstream_eval_fn(model, eval_backbone, best_arm["vocab"]))
        ds_t_acc, ds_s_acc, ds_t_cor, ds_s_cor, ds_tot, ds_proto_v = _parse_downstream_callback(raw_ds)
        downstream_report = raw_ds

    # R4-02: Audit complete deduplicated deployed parameter set (active core + winning vocab) for zero-step too!
    zs_audit = _audit_deployed_model_params_v80(eval_backbone, best_arm["vocab"], row_tile_size=cfg.vocab_chunk_size)

    # Zero-step acceptance gates (strictly zero-step params, zero-step primary_eval_arm, zero-step downstream, `R2-01`/`R2-02`/`R4-02`)
    gates = check_gap1_acceptance_gates_v80(
        total_params=zs_audit["total_params"],
        max_total_params=max_tp,
        vocab_params=zs_audit["vocab_params"],
        max_vocab_params=max_vp,
        domain_reports=dom_reports,
        compilation_verified=bool(best_arm["compile_ok"]) and bool(zs_audit["deployed_parameters_finite"]),
        four_arm_verified=best_four_arm_ok,
        downstream_teacher_acc=ds_t_acc,
        downstream_student_acc=ds_s_acc,
        downstream_teacher_correct=ds_t_cor,
        downstream_student_correct=ds_s_cor,
        downstream_total_examples=ds_tot,
        downstream_protocol_verified=ds_proto_v,
        gpu_purity_verified=None,
    )

    # Optional Exp E O6 repair record with FULL deployed model audit (active core + vocab size,
    # finiteness across every deployed tensor, AND full trainable-parameter count, `R3-04`/`R4-02`)!
    repair_record: Dict[str, Any] = {
        "mode": "zero_step",
        "committed_training_updates": 0,
        "repair_tokens": 0,
        "optimizer_state": None,
        "trainable_core_params": 0,
        "trainable_vocab_params": 0,
        "trainable_params": 0,
        "selection_procedure": "disjoint_val_zero_step_only",
        "repair_metadata_complete": True,
    }
    if o6_repair_fn is not None:
        raw_o6 = o6_repair_fn(best_arm["vocab"], {"taxonomy": taxonomy, "plan": best_plan, "cfg": cfg})
        repair_meta: Mapping[str, Any] = {}
        if isinstance(raw_o6, tuple) and len(raw_o6) == 3:
            repaired_vocab, n_updates, repair_meta = raw_o6
        else:
            repaired_vocab, n_updates = raw_o6
        _check_int(n_updates, "o6_repair_updates", min_val=0)
        # R4-02: Single deduplicated deployed-parameter audit across active `eval_backbone` core + `repaired_vocab`!
        rep_audit = _audit_deployed_model_params_v80(
            eval_backbone, repaired_vocab, row_tile_size=cfg.vocab_chunk_size
        )
        rep_core_params = rep_audit["core_params"]
        rep_vocab_params = rep_audit["vocab_params"]
        rep_total_params = rep_audit["total_params"]
        rep_trainable_core = rep_audit["trainable_core_params"]
        rep_trainable_vocab = rep_audit["trainable_vocab_params"]
        rep_trainable_params = rep_audit["trainable_params"]
        rep_deploy_ok = bool(rep_audit["deployed_parameters_finite"])
        rep_eval = evaluate_four_arm_vocab_swap_v80(model, eval_backbone, repaired_vocab, tst_batches, taxonomy, cfg)
        rep_four_arm_ok = _is_four_arm_valid(rep_eval)
        rep_dom_reports = {d: rep_eval[d][primary_eval_arm] for d in CANONICAL_DOMAINS_V80}
        rep_ds_report: Dict[str, Any] = {}
        r_ta = r_sa = None
        r_tc = r_sc = r_tot = None
        r_proto: Optional[bool] = None
        if downstream_eval_fn is not None:
            rep_ds_raw = dict(downstream_eval_fn(model, eval_backbone, repaired_vocab))
            r_ta, r_sa, r_tc, r_sc, r_tot, r_proto = _parse_downstream_callback(rep_ds_raw)
            rep_ds_report = rep_ds_raw
        rep_gates = check_gap1_acceptance_gates_v80(
            total_params=rep_total_params,
            max_total_params=max_tp,
            vocab_params=rep_vocab_params,
            max_vocab_params=max_vp,
            domain_reports=rep_dom_reports,
            compilation_verified=rep_deploy_ok,
            four_arm_verified=rep_four_arm_ok,
            downstream_teacher_acc=r_ta,
            downstream_student_acc=r_sa,
            downstream_teacher_correct=r_tc,
            downstream_student_correct=r_sc,
            downstream_total_examples=r_tot,
            downstream_protocol_verified=r_proto,
            gpu_purity_verified=None,
        )
        rep_tokens_val = repair_meta.get("repair_tokens") if isinstance(repair_meta, Mapping) else None
        rep_opt_state = repair_meta.get("optimizer_state") if isinstance(repair_meta, Mapping) else None
        rep_sel_proc = repair_meta.get("selection_procedure") if isinstance(repair_meta, Mapping) else None
        meta_complete = (
            isinstance(rep_tokens_val, int)
            and not isinstance(rep_tokens_val, bool)
            and rep_tokens_val >= 0
            and isinstance(rep_opt_state, str)
            and bool(rep_opt_state.strip())
            and isinstance(rep_sel_proc, str)
            and bool(rep_sel_proc.strip())
        )
        zs_vals = [float(best_eval[d][primary_eval_arm]["excess_nll"]) for d in CANONICAL_DOMAINS_V80]
        rp_vals = [float(rep_eval[d][primary_eval_arm]["excess_nll"]) for d in CANONICAL_DOMAINS_V80]
        repair_record = {
            "mode": "o6_repaired",
            "committed_training_updates": int(n_updates),
            "repair_tokens": rep_tokens_val,
            "optimizer_state": rep_opt_state,
            "trainable_core_params": rep_trainable_core,
            "trainable_vocab_params": rep_trainable_vocab,
            "trainable_params": rep_trainable_params,
            "vocab_only_repair_verified": (rep_trainable_core == 0) and (rep_core_params == core_p),
            "selection_procedure": rep_sel_proc,
            "repair_metadata_complete": meta_complete,
            "repaired_core_params": rep_core_params,
            "backbone_core_unchanged": (rep_core_params == core_p),
            "repaired_vocab_params": rep_vocab_params,
            "repaired_total_params": rep_total_params,
            "repaired_core_parameters_finite": bool(rep_audit["core_parameters_finite"]),
            "repaired_vocab_parameters_finite": bool(rep_audit["vocab_parameters_finite"]),
            "repaired_deployed_parameters_finite": rep_deploy_ok,
            "zero_step_worst_domain_excess_nll": max(zs_vals) if all(math.isfinite(x) for x in zs_vals) else None,
            "repaired_worst_domain_excess_nll": max(rp_vals) if all(math.isfinite(x) for x in rp_vals) else None,
            "repaired_domains": rep_dom_reports,
            "repaired_four_arm_isolation": {d: rep_eval[d]["exact_nll_accounting"] for d in CANONICAL_DOMAINS_V80},
            "repaired_downstream": rep_ds_report,
            "repaired_gates": rep_gates,
        }

    dom_tok_counts = {d: int(dom_reports[d]["scored_tokens"]) for d in CANONICAL_DOMAINS_V80}
    provenance = ev73.build_provenance_metadata(
        device=dev,
        teacher_config={
            "hf_model": hf_model, "vocab_size": v_size, "hidden_size": d_hid,
            "total_params": total_teacher_params, "is_tied": teacher_is_tied,
        },
        student_config={
            "selected_arch": best_name, "selection_split": "disjoint_val",
            "primary_eval_arm": primary_eval_arm,
            "backbone_mode": backbone_mode, "plan": best_plan.to_architecture_dict(), "cfg": asdict(cfg),
        },
        seeds={"main": seed},
        datasets=_build_live_dataset_provenance_v80(dom_tok_counts, tst_consumed_docs),
        student_path_label="minimax_vocab_coverage_live_hf",
        extra_dependency_files=(Path(__file__).resolve(), _THIS_DIR / "oneshot_kld_tuner_v73.py"),
    )

    arch_comparison: Dict[str, Any] = {}
    for arm in arms:
        a_name = str(arm["name"])
        a_plan: StratifiedVocabPlanV80 = arm["plan"]
        entry: Dict[str, Any] = {
            "compile_ok": bool(arm["compile_ok"]),
            "vocab_params": a_plan.vocab_params,
            "total_params": a_plan.total_params,
            "calibration": arm["calibration"],
            "optimization": arm["optimization"],
            "spectral_diagnostics": arm["spectral_diagnostics"],
        }
        if a_name in test_eval_by_arm:
            ev = test_eval_by_arm[a_name]
            rel_pcts = [ev[d][primary_eval_arm]["relative_ppl_change_pct"] for d in CANONICAL_DOMAINS_V80]
            val_w = arm["val_worst_excess_nll"]
            entry.update(
                {
                    "four_arm_verified": _is_four_arm_valid(ev),
                    "validation_per_domain_excess_nll": val_scores_by_arm[a_name],
                    "validation_worst_domain_excess_nll": float(val_w) if math.isfinite(float(val_w)) else None,
                    "per_domain_ts_excess_nll": {d: ev[d]["TS"]["excess_nll"] for d in CANONICAL_DOMAINS_V80},
                    "per_domain_ss_excess_nll": {d: ev[d]["SS"]["excess_nll"] for d in CANONICAL_DOMAINS_V80},
                    "per_domain_primary_excess_nll": {d: ev[d][primary_eval_arm]["excess_nll"] for d in CANONICAL_DOMAINS_V80},
                    "per_domain_primary_rel_ppl_pct": {d: ev[d][primary_eval_arm]["relative_ppl_change_pct"] for d in CANONICAL_DOMAINS_V80},
                    "worst_domain_rel_ppl_pct": max(rel_pcts) if all(x is not None for x in rel_pcts) else None,
                    "four_arm_isolation": {d: ev[d]["exact_nll_accounting"] for d in CANONICAL_DOMAINS_V80},
                    "domains": {d: ev[d][primary_eval_arm] for d in CANONICAL_DOMAINS_V80},
                }
            )
        arch_comparison[a_name] = entry

    peak_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    # B21: Top-level calibration, spectral_diagnostics, and optimization belong STRICTLY to `best_arm`!
    report: Dict[str, Any] = {
        "schema_version": MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
        "mode": "live_hf_minimax_vocab_coverage",
        "backbone_mode": backbone_mode,
        "primary_eval_arm": primary_eval_arm,
        "selection_split": "disjoint_val",
        "selected_architecture": best_name,
        "teacher": {
            "model": hf_model,
            "vocab_size": v_size,
            "hidden_size": d_hid,
            "total_params": total_teacher_params,
            "core_params": teacher_core_params,
            "vocab_params": teacher_vocab_params,
            "is_tied": teacher_is_tied,
        },
        "budget": {
            "max_total_params": max_tp,
            "max_vocab_params": max_vp,
            "effective_max_vocab_params": eff_max_vp,
            "actual_deployed_core_params": core_p,
        },
        "architecture": best_plan.to_architecture_dict(),
        "calibration": best_arm["calibration"],
        "spectral_diagnostics": best_arm["spectral_diagnostics"],
        "optimization": best_arm["optimization"],
        "repair": repair_record,
        "architecture_comparison": arch_comparison,
        "evaluation": {
            "domains": {d: {k: v for k, v in dom_reports[d].items() if not k.endswith("_breakdown")} for d in CANONICAL_DOMAINS_V80},
            "four_arm_isolation": {d: best_eval[d]["exact_nll_accounting"] for d in CANONICAL_DOMAINS_V80},
            "script_breakdown": {d: dom_reports[d]["script_breakdown"] for d in CANONICAL_DOMAINS_V80},
            "frequency_breakdown": {d: dom_reports[d]["frequency_breakdown"] for d in CANONICAL_DOMAINS_V80},
            "script_frequency_breakdown": {d: dom_reports[d]["script_frequency_breakdown"] for d in CANONICAL_DOMAINS_V80},
            "downstream": downstream_report,
        },
        "gates": gates,
        "elapsed_sec": time.perf_counter() - t0,
        "peak_vram_bytes": peak_alloc,
        "provenance": provenance,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


# =============================================================================
# 8. Miniature Tied Model, Synthetic Smoke & Exhaustive Self-Test + FakeCUDA
# =============================================================================


class _MiniTiedTransformerV80(nn.Module):
    """Minimal tied-embedding causal LM for synthetic 4-arm vocab-swap isolation verification."""

    def __init__(self, vocab_size: int, hidden_size: int, *, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, device=device, dtype=dtype)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.norm = nn.LayerNorm(hidden_size, device=device, dtype=dtype)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
        self.lm_head.weight = self.embed_tokens.weight

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        return self.norm(x + 0.15 * torch.tanh(self.proj(x)))


def _build_synthetic_multiscript_tokens_v80(vocab_size: int = 96) -> List[str]:
    """Deterministic multi-script synthetic vocabulary covering all 6 architecture clusters
    and all 6 reporting scripts (`latin`, `cjk`, `cyrillic`, `arabic`, `devanagari`, `other`)."""
    assert vocab_size >= 48 and vocab_size % 6 == 0
    per_c = vocab_size // 6
    toks: List[str] = []
    # 0: Latin prose
    toks.extend([f"word{i}" for i in range(per_c)])
    # 1: Code/Math/JSON symbols
    toks.extend([f"def_{i}()" for i in range(per_c)])
    # 2: CJK
    toks.extend([chr(0x4E00 + i) + chr(0x4E50 + i) for i in range(per_c)])
    # 3: Cyrillic
    toks.extend([chr(0x0410 + (i % 32)) + chr(0x0430 + (i % 32)) for i in range(per_c)])
    # 4: Arabic / Devanagari alternating
    for i in range(per_c):
        if i % 2 == 0:
            toks.append(chr(0x0627 + (i % 20)) + chr(0x0628 + (i % 20)))
        else:
            toks.append(chr(0x0905 + (i % 20)) + chr(0x0915 + (i % 20)))
    # 5: Special / byte-fallback / other
    toks.extend([f"<0x{i:02x}>" for i in range(per_c)])
    return toks


def _run_smoke(output_json: Optional[str] = None, seed: int = 20260801) -> Dict[str, Any]:
    """Synthetic multi-script smoke benchmark (explicitly labeled `synthetic_smoke`):
    demonstrates strict equal-budget dominance of 6-cluster stratified minimax (`M1`/`M2`/`M3`)
    over pooled single-subspace compression on orthogonal multi-script embeddings + 4-arm swap."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    v_size, d_hid, n_c = 96, 24, 6
    toks = _build_synthetic_multiscript_tokens_v80(v_size)
    tax = build_vocab_taxonomy_v80(v_size, token_strings=toks, device=dev)
    assert tax.cluster_sizes == (16, 16, 16, 16, 16, 16)

    # Plant orthogonal 4D subspaces per cluster (MV39 witness: rank 4 per cluster -> sum 24 = d!)
    teacher = _MiniTiedTransformerV80(v_size, d_hid, device=dev, dtype=torch.float64).eval()
    student_bb = _MiniTiedTransformerV80(v_size, d_hid, device=dev, dtype=torch.float64).eval()
    with torch.no_grad():
        student_bb.load_state_dict(teacher.state_dict())
        student_bb.proj.weight.add_(0.02 * torch.randn_like(student_bb.proj.weight))
        w_orth = torch.zeros((v_size, d_hid), device=dev, dtype=torch.float64)
        for c in range(n_c):
            c_ids = tax.cluster_token_ids[c]
            w_orth[c_ids, 4 * c : 4 * (c + 1)] = torch.randn((16, 4), device=dev, dtype=torch.float64) * 0.9
        teacher.embed_tokens.weight.copy_(w_orth)
        student_bb.embed_tokens.weight.copy_(w_orth)

    # 5 synthetic domains aligned to distinct scripts/clusters
    domain_batches: Dict[str, List[torch.Tensor]] = {}
    for d_i, d_name in enumerate(CANONICAL_DOMAINS_V80):
        lo = 16 * d_i
        hi = lo + 16
        domain_batches[d_name] = [torch.randint(lo, hi, (4, 12), device=dev, dtype=torch.int64)]

    cfg = MinimaxVocabConfigV80(
        vocab_chunk_size=24, context_chunk_size=16, hedge_rounds=8, jacobi_sweeps=10, fit_tail_bias=True
    )
    stats = StreamedMultiDomainStatsV80(5, v_size, d_hid, domain_names=CANONICAL_DOMAINS_V80, device=dev)
    dom_hiddens: List[List[torch.Tensor]] = []
    for d_i, d_name in enumerate(CANONICAL_DOMAINS_V80):
        seq = domain_batches[d_name][0]
        x_f = seq[:, :-1].reshape(-1)
        h_f = teacher.forward_hidden(seq[:, :-1]).reshape(-1, d_hid)
        y_f = seq[:, 1:].reshape(-1)
        stats.update_domain_batch(d_i, h_f, y_f, teacher.lm_head.weight, input_ids=x_f, vocab_chunk_size=24, context_chunk_size=16)
        dom_hiddens.append([h_f])

    # Equal-budget comparison: Pooled vs M1 (tied 6-cluster) vs M2 (semi-untied) vs M3 (Bellman-DP + Hedge)!
    m1_plan = StratifiedVocabPlanV80(
        name="M1_smoke", vocab_size=v_size, hidden_size=d_hid, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(2, 2, 2, 2, 2, 2),
        tied_ranks=(4, 4, 4, 4, 4, 4), residual_ranks=(0, 0, 0, 0, 0, 0), tail_bias=True,
    )
    m1_plan.validate()
    m2_plan = StratifiedVocabPlanV80(
        name="M2_smoke", vocab_size=v_size, hidden_size=d_hid, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(2, 2, 2, 2, 2, 2),
        tied_ranks=(3, 3, 3, 3, 3, 3), residual_ranks=(1, 1, 1, 1, 1, 1), tail_bias=True,
    )
    m2_plan.validate()
    pooled_tax = VocabTaxonomyV80(
        vocab_size=v_size, n_clusters=1, cluster_names=("pooled_all",), script_names=tax.script_names,
        cluster_sizes=(v_size,), cluster_id=torch.zeros((v_size,), device=dev, dtype=torch.int64),
        script_id=tax.script_id, frequency_bin=tax.frequency_bin, joint_group_id=tax.joint_group_id,
        is_special=tax.is_special, is_byte_fallback=tax.is_byte_fallback, is_mixed_script=tax.is_mixed_script,
        cluster_token_ids=(torch.cat(tax.cluster_token_ids, dim=0),), taxonomy_sha256=tax.taxonomy_sha256 + "_pooled",
    )
    p_head = 12
    p_tail = v_size - p_head
    p_rank = max(1, (m1_plan.vocab_params - p_head * d_hid - p_tail) // (p_tail + d_hid))
    pooled_plan = StratifiedVocabPlanV80(
        name="Pooled_smoke", vocab_size=v_size, hidden_size=d_hid, cluster_names=("pooled_all",),
        cluster_sizes=(v_size,), head_sizes=(p_head,), tied_ranks=(p_rank,), residual_ranks=(0,), tail_bias=True,
    )
    pooled_plan.validate()

    pooled_comp = compile_stratified_vocab_from_plan_v80(teacher.lm_head.weight, pooled_tax, stats, pooled_plan, cfg, deploy_dtype=torch.float64)
    m1_comp = compile_stratified_vocab_from_plan_v80(teacher.lm_head.weight, tax, stats, m1_plan, cfg, deploy_dtype=torch.float64)
    m2_comp = compile_stratified_vocab_from_plan_v80(teacher.lm_head.weight, tax, stats, m2_plan, cfg, deploy_dtype=torch.float64)
    tb_res = fit_tail_marginal_bias_minimax_v80(m1_comp["vocab"], teacher.lm_head.weight, dom_hiddens, cfg)

    # M3 Bellman-DP + Hedge over discrete per-cluster catalog at exact M1 budget
    cat_m3 = [[(2, 2, 0), (2, 3, 0), (2, 4, 0), (2, 3, 1)] for _ in range(n_c)]
    m3_comp = run_minimax_hedge_compiler_v80(teacher.lm_head.weight, tax, stats, cat_m3, m1_plan.vocab_params, cfg, plan_name="M3_smoke", deploy_dtype=torch.float64)

    # 4-arm vocab-swap isolation (`TT`, `TS`, `ST`, `SS`) + equal-budget pooled comparison
    four_arm_pooled = evaluate_four_arm_vocab_swap_v80(teacher, student_bb, pooled_comp["vocab"], domain_batches, tax, cfg)
    four_arm = evaluate_four_arm_vocab_swap_v80(teacher, student_bb, m1_comp["vocab"], domain_batches, tax, cfg)
    four_arm_m2 = evaluate_four_arm_vocab_swap_v80(teacher, student_bb, m2_comp["vocab"], domain_batches, tax, cfg)
    pooled_max_ts_kl = max(four_arm_pooled[d]["TS"]["forward_kl"] for d in CANONICAL_DOMAINS_V80)
    max_ts_kl = max(four_arm[d]["TS"]["forward_kl"] for d in CANONICAL_DOMAINS_V80)
    m2_max_ts_kl = max(four_arm_m2[d]["TS"]["forward_kl"] for d in CANONICAL_DOMAINS_V80)
    max_id_res = max(four_arm[d]["exact_nll_accounting"]["identity_residual"] for d in CANONICAL_DOMAINS_V80)
    all_decomp_ok = all(four_arm[d]["SS"]["decomposition_verified"] for d in CANONICAL_DOMAINS_V80)

    report = {
        "schema_version": MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
        "mode": "synthetic_smoke",
        "pooled_vocab_params": pooled_comp["vocab"].parameter_count(),
        "pooled_max_ts_kl": pooled_max_ts_kl,
        "m1_vocab_params": m1_comp["vocab"].parameter_count(),
        "m1_max_ts_kl": max_ts_kl,
        "m2_vocab_params": m2_comp["vocab"].parameter_count(),
        "m2_max_ts_kl": m2_max_ts_kl,
        "m1_tail_bias_accepted": bool(tb_res["accepted"].detach().to("cpu").item()),
        "m3_vocab_params": m3_comp["vocab"].parameter_count(),
        "m3_best_worst_surrogate": m3_comp["optimization"]["best_worst_surrogate_loss"],
        "m3_deterministic_gap": m3_comp["optimization"]["deterministic_gap_bound"],
        "four_arm_max_identity_residual": max_id_res,
        "all_decompositions_verified": all_decomp_ok,
        "elapsed_sec": time.perf_counter() - t0,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


def _run_self_test(output_json: Optional[str] = None, seed: int = 20260801) -> Dict[str, Any]:
    """Exhaustive synthetic verification suite (`synthetic_self_test`) covering:
    1. Exact Qwen3.5-0.8B parameter ledgers (`MV44`–`MV46`, `MV39` gap `C(C-1)nk`) & exact Qwen-scale DP bins (`B07`),
    2. 20 random 6-cluster exact integer-budget Bellman DP checks vs brute-force enumeration (`MV36`),
    3. 10 random weighted cluster SVD checks + `1e-90` Jacobi scale (`B14`), `d=2` Jacobi (`B15`),
       `diag(1e10,1,1)` tail energy (`B16`), FP16 factor balancing (`B17`), & failed-convergence propagation,
    4. Constructive multi-script separation (`M1` exact `0` residual vs equal-budget pooled failure!),
    5. Fixed-objective Hedge minimax + unclipped Hoeffding (`B01`/`B02`/`B03`), `MV50` witness, & protected floors (`B10`),
    6. Streamed 60-group lossless `tokenBregman`, `1e20` shift (`B11`), `NLL=100` PPL & centered conditional KL (`B23`),
       bad-routing rejection (`B18`), tile-invariant top-1 (§6), & Unicode/hash contract (`B24`),
    7. Tail-bias atomic rollback (`B13`) & strict acceptance gates (`B19`, `533/1000` vs `532/1000`, `0.29-0.28`),
    8. 4-dtype (`BF16`/`FP16`/`FP32`/`FP64`) `#666`/`#786` `FakeTensorMode(device="cuda:0")` purity (`0` traps)!"""
    from torch._subclasses.fake_tensor import FakeTensorMode

    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact Qwen3.5-0.8B parameter ledgers (MV44-MV46), MV39 gap, & Qwen-scale exact DP bin count (B07)
    ledgers = build_qwen35_0p8b_reference_ledgers_v80()
    assert ledgers["teacher"]["total_params"] == 752_393_024
    assert ledgers["candidate_a"]["core_params"] == 484_744_000
    assert ledgers["candidate_a"]["vocab_params"] == 116_982_784
    assert ledgers["candidate_a"]["total_params"] == 601_726_784
    assert ledgers["M1"].vocab_params == 116_918_784
    assert ledgers["M1"].total_params == 601_662_784
    assert ledgers["M2"].vocab_params == 116_918_784
    assert ledgers["M2"].residual_params == 3_547_136
    assert ledgers["saving_vs_cand_a"] == 64_000
    assert ledgers["max_pooled_rank_no_bias"] == 385
    assert ledgers["max_pooled_rank_with_bias"] == 383
    assert pooled_vs_multi_subspace_param_gap_v80(6, 1000, 16) == 6 * 5 * 1000 * 16
    # B07: Dynamic Qwen3.5-0.8B reference AND skewed 248,320 clusters fit comfortably inside default exact_dp_max_bins!
    for q_sizes in (QWEN35_0P8B_M1_CLUSTER_SIZES, (200003, 20011, 15013, 10007, 3269, 17)):
        q_plan = build_dynamic_cluster_plan_v80(
            name="Q_test", cluster_sizes=q_sizes, hidden_size=1024, max_vocab_params=QWEN35_0P8B_CAND_A_VOCAB_PARAMS
        )
        q_cat = _build_m3_discrete_catalog_v80(q_plan, allow_residual_rank=16, rank_delta=32)
        q_costs = [
            [cluster_storage_params_v80(q_sizes[c], h, 1024, r, residual_rank=u, tail_bias=True) for h, r, u in q_cat[c]]
            for c in range(6)
        ]
        q_red = reduce_exact_integer_budget_v80(
            q_costs, [[True] * len(row) for row in q_costs], QWEN35_0P8B_CAND_A_VOCAB_PARAMS, max_bins=65536
        )
        assert q_red.cap_bins <= 65536

    # 2. 20 random 6-cluster exact integer-budget Bellman DP checks vs brute-force enumeration (`MV36`)
    torch.manual_seed(101)
    for trial in range(20):
        c_cnt, k_cnt = 6, 3
        raw_c = [[int(torch.randint(1, 5, ()).item()) * 32 for _ in range(k_cnt)] for _ in range(c_cnt)]
        val_c = [[True] * k_cnt for _ in range(c_cnt)]
        min_sum = sum(min(r) for r in raw_c)
        max_sum = sum(max(r) for r in raw_c)
        b_cap = min_sum + ((max_sum - min_sum) * ((trial % 4) + 1)) // 5
        red = reduce_exact_integer_budget_v80(raw_c, val_c, b_cap, max_bins=1024)
        losses = torch.rand((c_cnt, k_cnt), device=dev, dtype=torch.float64) * 5.0
        dp_r = solve_exact_bellman_dp_device_v80(
            losses,
            torch.tensor(red.option_bin_costs, device=dev, dtype=torch.int64),
            torch.tensor(red.option_valid, device=dev, dtype=torch.bool),
            red.cap_bins,
        )
        assert bool(dp_r["ok"].item()) and float(dp_r["bellman_slack"].item()) < 1e-12
        l_cpu = losses.detach().to("cpu").tolist()
        best_bf = float("inf")
        def _dfs(idx: int, cur_c: int, cur_l: float) -> None:
            nonlocal best_bf
            if cur_c > b_cap:
                return
            if idx == c_cnt:
                if cur_l < best_bf:
                    best_bf = cur_l
                return
            for j in range(k_cnt):
                _dfs(idx + 1, cur_c + raw_c[idx][j], cur_l + l_cpu[idx][j])
        _dfs(0, 0, 0.0)
        assert abs(float(dp_r["opt_loss"].item()) - best_bf) < 1e-12
    for bad_dp in (
        lambda: reduce_exact_integer_budget_v80([[100, 200], [100, 200]], [[True, True], [True, True]], 199),
        lambda: reduce_exact_integer_budget_v80([[0, 1], [0, 1]], [[True, True], [True, True]], 50, max_bins=10),
    ):
        try:
            bad_dp()
            raise AssertionError("Expected ValueError on infeasible/over-bin exact DP")
        except ValueError:
            pass

    # 3. 10 random weighted SVD checks + B14 (1e-90) + B15 (d=2) + B16 (diag(1e10,1,1)) + B17 (FP16 500)
    torch.manual_seed(202)
    for _ in range(10):
        e_m = torch.randn((32, 12), device=dev, dtype=torch.float64)
        w_m = torch.rand((32,), device=dev, dtype=torch.float64) + 0.05
        a_g = torch.randn((12, 12), device=dev, dtype=torch.float64)
        g_m = a_g.T @ a_g
        r_m, ri_m, ok_r = device_spd_metric_factors_f64(g_m, reg=1e-3, n_sweeps=10)
        assert bool(ok_r.item())
        svd_r = fit_cluster_weighted_svd_v80(e_m, w_m, r_m, ri_m, 4, row_tile_size=11, n_sweeps=10)
        assert bool(svd_r["ok"].item())
        x_w = w_m.sqrt().unsqueeze(-1) * (e_m @ r_m)
        s_ref = torch.linalg.svdvals(x_w).square()
        assert torch.allclose(svd_r["evals"][:12], s_ref, atol=1e-9, rtol=1e-8)
        rec = svd_r["u"] @ svd_r["b"].transpose(0, 1)
        err_rec = (w_m.sqrt().unsqueeze(-1) * ((e_m - rec) @ r_m)).square().sum()
        assert abs(float(err_rec.item()) - float(svd_r["ey_residuals"][4].item())) < 1e-9
    # B14 / R2-05: 1e-180 AND 1e-302 scaled matrices + diag(1, 1e20) 2x2 dynamic range!
    ev_tiny, _, ok_tiny, _, _ = _verified_jacobi_eigh_f64(torch.diag(torch.tensor([3.0, 2.0, 1.0], device=dev, dtype=torch.float64)) * 1e-180, n_sweeps=6)
    assert bool(ok_tiny.item()) and float(ev_tiny[0].item()) > 0.0
    ev_302, _, ok_302, _, _ = _verified_jacobi_eigh_f64(torch.eye(2, device=dev, dtype=torch.float64) * 1e-302, n_sweeps=6)
    assert bool(ok_302.item()) and abs(float(ev_302[0].item()) - 1e-302) <= 1e-314
    # B15 / R2-05: d=2 identity & reversed dynamic range diag(1, 1e20) -> rank-1 residual == 1.0!
    ev2, q2, ok2, _, _ = _verified_jacobi_eigh_f64(torch.eye(2, device=dev, dtype=torch.float64), n_sweeps=6)
    assert bool(ok2.item()) and torch.allclose(q2.T @ q2, torch.eye(2, device=dev, dtype=torch.float64), atol=1e-12)
    svd_dr = fit_cluster_weighted_svd_v80(
        torch.diag(torch.tensor([1.0, 1e10], device=dev, dtype=torch.float64)),
        torch.ones((2,), device=dev, dtype=torch.float64),
        torch.eye(2, device=dev, dtype=torch.float64),
        torch.eye(2, device=dev, dtype=torch.float64),
        1, row_tile_size=2,
    )
    assert bool(svd_dr["ok"].item()) and abs(float(svd_dr["ey_residuals"][1].item()) - 1.0) < 1e-9
    # R2-12: Scale-invariant domain-weight normalization at 1e308 and 1e-310
    w_hi, ok_hi = _normalize_domain_weights_f64(torch.tensor([1e308, 1e308], device=dev, dtype=torch.float64), 2, dev)
    w_lo, ok_lo = _normalize_domain_weights_f64(torch.tensor([1e-310, 1e-310], device=dev, dtype=torch.float64), 2, dev)
    assert bool(ok_hi.item()) and torch.allclose(w_hi, torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64), atol=1e-12)
    assert bool(ok_lo.item()) and torch.allclose(w_lo, torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64), atol=1e-12)
    # B16: diag(1e10, 1, 1) preserves representable small tail energy 2.0
    e_b16 = torch.diag(torch.tensor([1e10, 1.0, 1.0], device=dev, dtype=torch.float64))
    r_id3 = torch.eye(3, device=dev, dtype=torch.float64)
    svd_b16 = fit_cluster_weighted_svd_v80(e_b16, torch.ones((3,), device=dev, dtype=torch.float64), r_id3, r_id3, 1, row_tile_size=2)
    assert bool(svd_b16["ok"].item()) and abs(float(svd_b16["ey_residuals"][1].item()) - 2.0) < 1e-9
    # B17: FP16 500/500 factor balancing produces finite deployable factors!
    w_b17 = torch.full((4, 1), 500.0, device=dev, dtype=torch.float16)
    tax_b17 = build_vocab_taxonomy_v80(4, token_strings=["a", "b", "c", "d"], device=dev)
    tax_b17_1 = VocabTaxonomyV80(
        vocab_size=4, n_clusters=1, cluster_names=("c0",), script_names=tax_b17.script_names,
        cluster_sizes=(4,), cluster_id=torch.zeros((4,), device=dev, dtype=torch.int64),
        script_id=tax_b17.script_id, frequency_bin=tax_b17.frequency_bin, joint_group_id=tax_b17.joint_group_id,
        is_special=tax_b17.is_special, is_byte_fallback=tax_b17.is_byte_fallback, is_mixed_script=tax_b17.is_mixed_script,
        cluster_token_ids=(torch.arange(4, device=dev, dtype=torch.int64),), taxonomy_sha256="b17",
    )
    st_b17 = StreamedMultiDomainStatsV80(1, 4, 1, device=dev)
    st_b17.update_domain_batch(0, torch.full((4, 1), 500.0, device=dev, dtype=torch.float16), torch.arange(4, device=dev, dtype=torch.int64), w_b17, vocab_chunk_size=2, context_chunk_size=2)
    pl_b17 = StratifiedVocabPlanV80(name="b17", vocab_size=4, hidden_size=1, cluster_names=("c0",), cluster_sizes=(4,), head_sizes=(0,), tied_ranks=(1,), residual_ranks=(0,), tail_bias=False)
    comp_b17 = compile_stratified_vocab_from_plan_v80(w_b17, tax_b17_1, st_b17, pl_b17, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=2), deploy_dtype=torch.float16)
    assert bool(comp_b17["ok"].item()) and bool(torch.isfinite(comp_b17["vocab"].tail_u[0]).all().item())
    # Non-finite input MUST propagate `ok == False`
    e_nan = e_m.clone()
    e_nan[0, 0] = float("nan")
    assert not bool(fit_cluster_weighted_svd_v80(e_nan, w_m, r_m, ri_m, 4, row_tile_size=11)["ok"].item())

    # 4. Constructive multi-script separation + B01/B02/B03 Hedge certificate + MV50 witness + B10 protected floor
    toks96 = _build_synthetic_multiscript_tokens_v80(96)
    tax96 = build_vocab_taxonomy_v80(96, token_strings=toks96, device=dev)
    w_sep = torch.zeros((96, 24), device=dev, dtype=torch.float64)
    torch.manual_seed(303)
    for c in range(6):
        w_sep[tax96.cluster_token_ids[c], 4 * c : 4 * (c + 1)] = torch.randn((16, 4), device=dev, dtype=torch.float64)
    st_sep = StreamedMultiDomainStatsV80(6, 96, 24, device=dev)
    for c in range(6):
        h_c = torch.randn((16, 24), device=dev, dtype=torch.float64) * 0.3
        y_c = tax96.cluster_token_ids[c]
        st_sep.update_domain_batch(c, h_c, y_c, w_sep, input_ids=y_c, vocab_chunk_size=24, context_chunk_size=8)
    cfg_sep = MinimaxVocabConfigV80(vocab_chunk_size=24, context_chunk_size=8, hedge_rounds=8, jacobi_sweeps=10)
    m1_sep_plan = StratifiedVocabPlanV80(
        name="M1_sep", vocab_size=96, hidden_size=24, cluster_names=CANONICAL_CLUSTERS_V80,
        cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(0, 0, 0, 0, 0, 0),
        tied_ranks=(4, 4, 4, 4, 4, 4), residual_ranks=(0, 0, 0, 0, 0, 0), tail_bias=False,
    )
    m1_sep = compile_stratified_vocab_from_plan_v80(w_sep, tax96, st_sep, m1_sep_plan, cfg_sep, deploy_dtype=torch.float64)
    assert bool(m1_sep["ok"].item())
    pooled_rank_eq = m1_sep_plan.vocab_params // (96 + 24)
    assert pooled_rank_eq == 8
    m1_rec_err = max(
        float((w_sep.index_select(0, m1_sep["vocab"].get_tail_ids(c)) - m1_sep["vocab"].tail_u[c] @ m1_sep["vocab"].tail_b[c].transpose(0, 1)).abs().amax().item())
        for c in range(6)
    )
    assert m1_rec_err < 1e-10
    pooled_err_sq = float(torch.linalg.svdvals(w_sep)[pooled_rank_eq:].square().sum().item())
    assert pooled_err_sq > 10.0

    # B01/B02/B03: Hedge dual lower bound <= best_worst AND avg_worst <= dual_lb + regret_bound
    h_cat = [[(0, 2, 0), (0, 4, 0), (0, 3, 1)] for _ in range(6)]
    h_res = run_minimax_hedge_compiler_v80(w_sep, tax96, st_sep, h_cat, m1_sep_plan.vocab_params, cfg_sep, deploy_dtype=torch.float64)
    assert bool(h_res["ok"].item()) and h_res["optimization"]["all_ok"] is True
    assert h_res["optimization"]["dual_lower_bound"] <= h_res["optimization"]["best_worst_surrogate_loss"] + 1e-7
    assert h_res["optimization"]["averaged_worst_surrogate_loss"] <= h_res["optimization"]["dual_lower_bound"] + h_res["optimization"]["hedge_hoeffding_regret_bound"] + 1e-7
    # Real MV50 counterexample (`N03`): 2-round oscillating Hedge where every single iterate has worst=10 > mix worst=5!
    mv50_losses = torch.tensor([[0.0, 10.0], [10.0, 0.0]], device=dev, dtype=torch.float64)
    mv50_best_iterate_worst = float(mv50_losses.amax(dim=1).amin().item())
    mv50_mix_worst = float(mv50_losses.mean(dim=0).amax().item())
    assert mv50_best_iterate_worst == 10.0 and mv50_mix_worst == 5.0 and mv50_mix_worst < mv50_best_iterate_worst
    # R2-06: Deployed FP16 embedding overflow MUST fail closed (`ok == False`)!
    w_r206 = torch.tensor([[65504.0, 4812.0], [9632.0, 14568.0], [19984.0, -30416.0], [-17808.0, 17248.0]], device=dev, dtype=torch.float16)
    st_r206 = StreamedMultiDomainStatsV80(1, 4, 2, device=dev)
    st_r206.update_domain_batch(0, torch.eye(2, device=dev, dtype=torch.float16).repeat(2, 1), torch.arange(4, device=dev, dtype=torch.int64), w_r206, input_ids=torch.arange(4, device=dev, dtype=torch.int64), vocab_chunk_size=2, context_chunk_size=2)
    pl_r206 = StratifiedVocabPlanV80(name="r206", vocab_size=4, hidden_size=2, cluster_names=("c0",), cluster_sizes=(4,), head_sizes=(0,), tied_ranks=(2,), residual_ranks=(0,), tail_bias=False)
    comp_r206 = compile_stratified_vocab_from_plan_v80(w_r206, tax_b17_1, st_r206, pl_r206, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=2, lambda_in=1.0, lambda_out=0.0), deploy_dtype=torch.float16)
    assert bool(comp_r206["ok"].item()) is False
    # R2-07 / N03: Actual injected copy_ rollback check on 2-cluster tail bias!
    pl_rb = StratifiedVocabPlanV80(name="rb", vocab_size=4, hidden_size=2, cluster_names=("c0", "c1"), cluster_sizes=(2, 2), head_sizes=(0, 0), tied_ranks=(1, 1), residual_ranks=(0, 0), tail_bias=True)
    v_rb = StratifiedMultiSubspaceVocabV80(pl_rb, [torch.empty(0, device=dev, dtype=torch.int64)] * 2, [torch.tensor([0, 1], device=dev, dtype=torch.int64), torch.tensor([2, 3], device=dev, dtype=torch.int64)], device=dev, dtype=torch.float64)
    with torch.no_grad():
        v_rb.tail_bias[0].fill_(0.11)
        v_rb.tail_bias[1].fill_(0.22)
    rb_orig0, rb_orig1 = v_rb.tail_bias[0].clone(), v_rb.tail_bias[1].clone()
    rb_calls = {"n": 0}
    _orig_copy = torch.Tensor.copy_
    _c0_ptr = v_rb.tail_bias[0].data_ptr()
    def _faulty_copy(self_t: torch.Tensor, src_t: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
        if self_t.data_ptr() == _c0_ptr:
            rb_calls["n"] += 1
            if rb_calls["n"] == 2:  # One-shot fault during temporary restoration of cluster 0!
                raise RuntimeError("injected_r207_restore_fault")
        return _orig_copy(self_t, src_t, non_blocking=non_blocking)
    torch.Tensor.copy_ = _faulty_copy  # type: ignore[method-assign]
    try:
        fit_tail_marginal_bias_minimax_v80(v_rb, torch.randn((4, 2), device=dev, dtype=torch.float64), [[torch.randn((4, 2), device=dev, dtype=torch.float64)]], MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=2))
        raise AssertionError("Expected injected_r207_restore_fault")
    except RuntimeError as exc:
        assert "injected_r207_restore_fault" in str(exc)
    finally:
        torch.Tensor.copy_ = _orig_copy  # type: ignore[method-assign]
    assert torch.equal(v_rb.tail_bias[0], rb_orig0) and torch.equal(v_rb.tail_bias[1], rb_orig1)
    # B10: Protected exact-head floor MUST reject infeasible budget rather than dropping heads to 0!
    try:
        build_dynamic_cluster_plan_v80(name="b10", cluster_sizes=(10, 10, 10, 10, 10, 10), hidden_size=8, max_vocab_params=60, min_head_floor_frac=0.08)
        raise AssertionError("Expected ValueError when protected floor exceeds budget")
    except ValueError:
        pass

    # 5. Streamed 60-group lossless tokenBregman, B11 (1e20), B18 (bad routing), B23 (NLL=100 & conditional KL), B24 (Unicode)
    torch.manual_seed(404)
    w_t = torch.randn((96, 24), device=dev, dtype=torch.float64) * 0.4
    w_s = w_t + torch.randn((96, 24), device=dev, dtype=torch.float64) * 0.15
    h_ev = torch.randn((20, 24), device=dev, dtype=torch.float64)
    y_ev = torch.randint(0, 96, (20,), device=dev, dtype=torch.int64)
    dec_res = evaluate_streamed_bregman_decomposition_v80(w_t, w_s, [h_ev], [h_ev], [y_ev], tax96, cfg_sep, sync_report=True)
    assert dec_res["decomposition_verified"]
    z_t_ref, z_s_ref = h_ev @ w_t.T, h_ev @ w_s.T
    lp_ref, lq_ref = F.log_softmax(z_t_ref, dim=-1), F.log_softmax(z_s_ref, dim=-1)
    kl_dense = float((lp_ref.exp() * (lp_ref - lq_ref)).sum(dim=-1).mean().item())
    assert abs(dec_res["forward_kl"] - kl_dense) < 1e-12
    assert abs(dec_res["teacher_nll"] - float(F.cross_entropy(z_t_ref, y_ev).item())) < 1e-12
    assert abs(dec_res["student_nll"] - float(F.cross_entropy(z_s_ref, y_ev).item())) < 1e-12
    assert dec_res["kl_sum_error"] < 1e-12 and dec_res["dnll_sum_error"] < 1e-12 and dec_res["chain_rule_error"] < 1e-12
    # B23 witness: teacher=[0,0,-100], student=[-1e16,-1e16+2,0], scripts=[Latin,Latin,CJK] -> conditional KL = 0.43378083048!
    tax_b23 = build_vocab_taxonomy_v80(3, token_strings=["aa", "bb", "中"], device=dev)
    dec_b23 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.tensor([2], device=dev, dtype=torch.int64)],
        tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
        teacher_bias=torch.tensor([0.0, 0.0, -100.0], device=dev, dtype=torch.float64),
        student_bias=torch.tensor([-1e16, -1e16 + 2.0, 0.0], device=dev, dtype=torch.float64),
    )
    assert dec_b23["decomposition_verified"]
    assert abs(dec_b23["within_script_kl"] - (1.0 - math.log(2.0) + math.log(1.0 + math.exp(-2.0)))) < 1e-11
    assert dec_b23["teacher_ppl"] is not None and abs(dec_b23["teacher_ppl"] - math.exp(100.0 + math.log(2.0))) / math.exp(100.0 + math.log(2.0)) < 1e-12
    # R2-04: Centered excess NLL recovers log(2) on teacher=[0,-1e20,-1e20], student=[0,-1e20,0], target=1!
    dec_r204 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.tensor([1], device=dev, dtype=torch.int64)],
        tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
        teacher_bias=torch.tensor([0.0, -1e20, -1e20], device=dev, dtype=torch.float64),
        student_bias=torch.tensor([0.0, -1e20, 0.0], device=dev, dtype=torch.float64),
    )
    assert abs(dec_r204["excess_nll"] - math.log(2.0)) < 1e-12
    # R2-09: NLL=709.5 returns finite exp(709.5) AND excess_nll=709 returns None for pct (strict RFC-8259 JSON)!
    dec_r209 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.tensor([1], device=dev, dtype=torch.int64)],
        tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
        teacher_bias=torch.tensor([0.0, 0.0, 0.0], device=dev, dtype=torch.float64),
        student_bias=torch.tensor([0.0, -709.5, -709.5], device=dev, dtype=torch.float64),
    )
    assert dec_r209["student_ppl"] is not None and math.isfinite(dec_r209["student_ppl"])
    ev73.assert_strict_rfc8259_json(dec_r209)
    # B18: Non-bijective routing MUST fail decomposition_verified!
    pl_b18 = StratifiedVocabPlanV80(name="b18", vocab_size=3, hidden_size=1, cluster_names=("c0",), cluster_sizes=(3,), head_sizes=(2,), tied_ranks=(1,), residual_ranks=(0,), tail_bias=False)
    v_b18 = StratifiedMultiSubspaceVocabV80(
        pl_b18, [torch.tensor([0, 1], device=dev, dtype=torch.int64)], [torch.tensor([1], device=dev, dtype=torch.int64)],
        device=dev, dtype=torch.float64,
    )
    dec_b18 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), device=dev, dtype=torch.float64), v_b18,
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)], [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.tensor([2], device=dev, dtype=torch.int64)], tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
    )
    assert dec_b18["decomposition_verified"] is False
    # B24 / R2-11 / N03: Pinned Unicode Script witnesses + genuine 20-token within-decile hash sensitivity!
    toks_u = ["\u1100", "\uff21", "\U00030000", "<0xFE>", "\u0250", "\uff76", "\u3005", "\u3007", "\uffa1"] + [f"w{k}" for k in range(11)]
    cnts_a = [20.0 - float(k) for k in range(20)]
    cnts_b = list(cnts_a)
    cnts_b[0], cnts_b[1] = cnts_b[1], cnts_b[0]  # Swap within decile 0 (both stay in decile 0!)
    tax_b24_a = build_vocab_taxonomy_v80(20, token_strings=toks_u, reference_counts=cnts_a, device=dev)
    tax_b24_b = build_vocab_taxonomy_v80(20, token_strings=toks_u, reference_counts=cnts_b, device=dev)
    assert int(tax_b24_a.script_id[0].item()) == 1  # Hangul Jamo -> CJK
    assert int(tax_b24_a.script_id[1].item()) == 0  # Fullwidth Latin -> Latin
    assert int(tax_b24_a.script_id[2].item()) == 1  # CJK Ext G -> CJK
    assert bool(tax_b24_a.is_byte_fallback[3].item()) is True
    assert int(tax_b24_a.script_id[4].item()) == 0  # U+0250 IPA -> Latin
    assert int(tax_b24_a.script_id[5].item()) == 1  # U+FF76 Halfwidth Katakana -> CJK
    assert int(tax_b24_a.script_id[6].item()) == 1  # U+3005 Ideographic Iteration -> CJK
    assert int(tax_b24_a.script_id[7].item()) == 1  # U+3007 Ideographic Zero -> CJK
    assert int(tax_b24_a.script_id[8].item()) == 1  # U+FFA1 Halfwidth Hangul -> CJK
    assert torch.equal(tax_b24_a.frequency_bin, tax_b24_b.frequency_bin)  # Same deciles!
    assert tax_b24_a.taxonomy_sha256 != tax_b24_b.taxonomy_sha256  # Different within-decile order!

    # 6. Strict Gap #1 acceptance gate boundaries (`B19`/`R3-06`, complete evidence, `< log(21/20)`, `533/1000` vs `532/1000`, `0.29-0.28`, NaN/1000/-KL/incomplete/"False")
    ex_ok_val = math.log(21.0 / 20.0) - 1e-4
    dom_ok_mock = {
        d: {
            "excess_nll": ex_ok_val,
            "forward_kl": 0.04,
            "teacher_nll": 2.0,
            "student_nll": 2.0 + ex_ok_val,
            "scored_tokens": 100,
            "decomposition_verified": True,
        }
        for d in CANONICAL_DOMAINS_V80
    }
    g_pass = check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_ok_mock,
        four_arm_verified=True,
        downstream_teacher_correct=542, downstream_student_correct=533, downstream_total_examples=1000, gpu_purity_verified=True,
    )
    assert g_pass["overall_pass"] is True
    # R3-06: Incomplete domain evidence & negative forward_kl MUST fail!
    dom_incomplete = {d: {"excess_nll": 0.0, "decomposition_verified": True} for d in CANONICAL_DOMAINS_V80}
    assert check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_incomplete,
        four_arm_verified=True, downstream_teacher_acc=0.542, downstream_student_acc=0.533, gpu_purity_verified=True,
    )["overall_pass"] is False
    dom_neg_kl = {d: dict(v) for d, v in dom_ok_mock.items()}
    dom_neg_kl["prose"]["forward_kl"] = -1.0
    assert check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_neg_kl,
        four_arm_verified=True, downstream_teacher_acc=0.542, downstream_student_acc=0.533, gpu_purity_verified=True,
    )["overall_pass"] is False
    g_fail_ds = check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_ok_mock,
        four_arm_verified=True,
        downstream_teacher_correct=542, downstream_student_correct=532, downstream_total_examples=1000, gpu_purity_verified=True,
    )
    assert g_fail_ds["downstream_drop_lt_1pp"] is False and g_fail_ds["overall_pass"] is False
    g_fail_dec = check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_ok_mock,
        four_arm_verified=True,
        downstream_teacher_acc=0.29, downstream_student_acc=0.28, gpu_purity_verified=True,
    )
    assert g_fail_dec["downstream_drop_lt_1pp"] is False and g_fail_dec["overall_pass"] is False
    dom_nan = {d: dict(v) for d, v in dom_ok_mock.items()}
    dom_nan["code"]["excess_nll"] = float("nan")
    assert check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_nan,
        four_arm_verified=True, downstream_teacher_acc=0.542, downstream_student_acc=0.533, gpu_purity_verified=True,
    )["overall_pass"] is False
    dom_huge = {d: dict(v) for d, v in dom_ok_mock.items()}
    dom_huge["code"]["excess_nll"] = 1000.0
    dom_huge["code"]["student_nll"] = 1002.0
    g_huge = check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_huge,
        four_arm_verified=True, downstream_teacher_acc=0.542, downstream_student_acc=0.533, gpu_purity_verified=True,
    )
    assert g_huge["overall_pass"] is False and g_huge["max_relative_ppl_change_pct"] is None
    # R3-02 / R4-01: Compensated 4-term Knuth TwoSum/TwoDiff excess NLL witnesses!
    for t_mag in (float(2 ** 46), 1e16, 1e20):
        dec_r401 = evaluate_streamed_bregman_decomposition_v80(
            torch.zeros((3, 1), device=dev, dtype=torch.float64),
            torch.zeros((3, 1), device=dev, dtype=torch.float64),
            [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
            [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
            [torch.tensor([1], device=dev, dtype=torch.int64)],
            tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
            teacher_bias=torch.tensor([0.0, -t_mag, -t_mag], device=dev, dtype=torch.float64),
            student_bias=torch.tensor([t_mag, -0.05, 0.0], device=dev, dtype=torch.float64),
        )
        assert abs(dec_r401["excess_nll"] - 0.05) < 1e-12
    dec_r302 = evaluate_streamed_bregman_decomposition_v80(
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        torch.zeros((3, 1), device=dev, dtype=torch.float64),
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.zeros((1, 1), device=dev, dtype=torch.float64)],
        [torch.tensor([1], device=dev, dtype=torch.int64)],
        tax_b23, MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=1),
        teacher_bias=torch.tensor([0.0, -1e16, -1e16], device=dev, dtype=torch.float64),
        student_bias=torch.tensor([0.05, -1e16, -1e16], device=dev, dtype=torch.float64),
    )
    assert abs(dec_r302["excess_nll"] - 0.05) < 1e-12
    # R4-04: Contradictory (`teacher_nll=1, student_nll=2, excess_nll=0`) & negative NLLs MUST fail closed!
    dom_contra = {d: {**v, "teacher_nll": 1.0, "student_nll": 2.0, "excess_nll": 0.0} for d, v in dom_ok_mock.items()}
    assert check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_contra,
        four_arm_verified=True, downstream_teacher_acc=0.542, downstream_student_acc=0.533, gpu_purity_verified=True,
    )["overall_pass"] is False
    dom_neg_nll = {d: {**v, "teacher_nll": -1.0, "student_nll": -1.0, "excess_nll": 0.0} for d, v in dom_ok_mock.items()}
    assert check_gap1_acceptance_gates_v80(
        total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_neg_nll,
        four_arm_verified=True, downstream_teacher_acc=0.542, downstream_student_acc=0.533, gpu_purity_verified=True,
    )["overall_pass"] is False
    # R4-03: Exact archived `MultiTierTiedVocabV73` 5-token gauge-centering parity!
    pl_r403 = StratifiedVocabPlanV80(
        name="r403_5tok", vocab_size=5, hidden_size=1, cluster_names=("head", "tail"),
        cluster_sizes=(1, 4), head_sizes=(1, 0), tied_ranks=(0, 1), residual_ranks=(0, 0),
        tail_bias=True, tail_scale=True, input_mean=True, shared_tail_basis=True,
    )
    voc_r403 = StratifiedMultiSubspaceVocabV80(
        pl_r403,
        [torch.tensor([0], device=dev, dtype=torch.int64), torch.empty(0, device=dev, dtype=torch.int64)],
        [torch.empty(0, device=dev, dtype=torch.int64), torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.int64)],
        device=dev, dtype=torch.float64,
    )
    with torch.no_grad():
        voc_r403.head_weights[0].copy_(torch.tensor([[0.0]], device=dev, dtype=torch.float64))
        voc_r403.shared_tail_b.copy_(torch.tensor([[1.0]], device=dev, dtype=torch.float64))
        voc_r403.tail_u[1].copy_(torch.tensor([[-1.0], [0.0], [1.0], [2.0]], device=dev, dtype=torch.float64))
        voc_r403.tail_scale[1].copy_(torch.tensor([2.0, 0.5, 1.0, 1.0], device=dev, dtype=torch.float64))
        voc_r403.tail_bias[1].fill_(0.25)
        voc_r403.input_mean_vec.fill_(1.0)
    assert torch.allclose(voc_r403.forward_embed(torch.arange(5, device=dev)).squeeze(-1), torch.tensor([1.0, 0.0, 1.0, 2.0, 3.0], device=dev, dtype=torch.float64))
    z_r403 = torch.empty((1, 5), device=dev, dtype=torch.float64)
    for g_ids, z_t in voc_r403.iter_output_logit_tiles(torch.ones((1, 1), device=dev, dtype=torch.float64), vocab_chunk_size=2):
        z_r403[:, g_ids] = z_t
    assert torch.allclose(z_r403.squeeze(0), torch.tensor([0.0, -1.75, 0.25, 1.25, 2.25], device=dev, dtype=torch.float64))
    # Fractional `special_ids` MUST raise ValueError!
    try:
        build_vocab_taxonomy_v80(4, token_strings=["a", "b", "c", "d"], special_ids=[1.9], device=dev)  # type: ignore[list-item]
        raise AssertionError("Expected ValueError for fractional special_ids")
    except ValueError:
        pass
    # R3-07: Exact Unicode 16.0 witnesses (`U+16FE3` -> CJK, `U+AB65` -> Greek/Other, `U+FEFF` -> neutral/Other)
    assert classify_token_string_v80("\U00016FE3")[1] == 1  # CJK
    assert classify_token_string_v80("\uAB65")[:2] == (3, 5)  # Greek (cluster 3, reporting Other=5)
    assert classify_token_string_v80("\uFEFF")[1] == 5  # Common/neutral -> Other
    assert tax_b23.to("cpu").vocab_size == 3  # VocabTaxonomyV80.to() works!
    try:
        check_gap1_acceptance_gates_v80(
            total_params=601_662_784, max_total_params=601_726_784, domain_reports=dom_ok_mock,
            downstream_teacher_acc=0.542, downstream_student_acc=0.533, gpu_purity_verified="False",  # type: ignore[arg-type]
        )
        raise AssertionError("Expected ValueError for non-bool gpu_purity_verified")
    except ValueError:
        pass

    # 7. 4-Dtype (`BF16`/`FP16`/`FP32`/`FP64`) `#666`/`#786` FakeTensorMode(device="cuda:0") Purity Audit (`0` traps!)
    fk_ops_by_dtype: Dict[str, int] = {}
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda:0")
        v_fk, d_fk, m_fk = 96, 8, 16
        spy_ctrl = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=m_fk * v_fk)
        with spy_ctrl:
            _ = torch.empty((m_fk, v_fk), device=fk_dev, dtype=torch.float32)
        assert len(spy_ctrl.alloc_violations) > 0
        spy_cpu = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=m_fk * v_fk)
        with spy_cpu:
            _ = torch.zeros((4,), device="cpu")
        assert len(spy_cpu.device_violations) > 0

        fk_tax = VocabTaxonomyV80(
            vocab_size=v_fk, n_clusters=6, cluster_names=CANONICAL_CLUSTERS_V80, script_names=CANONICAL_SCRIPTS_V80,
            cluster_sizes=(16, 16, 16, 16, 16, 16),
            cluster_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) // 16,
            script_id=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6,
            frequency_bin=torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10,
            joint_group_id=(torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 6) * 10
            + (torch.arange(v_fk, device=fk_dev, dtype=torch.int64) % 10),
            is_special=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_byte_fallback=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            is_mixed_script=torch.zeros((v_fk,), device=fk_dev, dtype=torch.bool),
            cluster_token_ids=tuple(torch.arange(16 * c, 16 * (c + 1), device=fk_dev, dtype=torch.int64) for c in range(6)),
            taxonomy_sha256="fake_tax",
        )
        fk_plan = StratifiedVocabPlanV80(
            name="M2_fake", vocab_size=v_fk, hidden_size=d_fk, cluster_names=CANONICAL_CLUSTERS_V80,
            cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(2, 2, 2, 2, 2, 2),
            tied_ranks=(2, 2, 2, 2, 2, 2), residual_ranks=(1, 1, 1, 1, 1, 1), tail_bias=True,
        )
        fk_plan_a0 = StratifiedVocabPlanV80(
            name="A0_fake", vocab_size=v_fk, hidden_size=d_fk, cluster_names=CANONICAL_CLUSTERS_V80,
            cluster_sizes=(16, 16, 16, 16, 16, 16), head_sizes=(16, 0, 0, 0, 0, 0),
            tied_ranks=(0, 4, 3, 2, 2, 1), residual_ranks=(0, 0, 0, 0, 0, 0),
            tail_bias=True, tail_scale=True, input_mean=True, shared_tail_basis=True,
        )
        fk_cfg = MinimaxVocabConfigV80(vocab_chunk_size=16, context_chunk_size=8, hedge_rounds=2, jacobi_sweeps=4)
        fk_cat = [[(2, 1, 0), (2, 2, 0), (2, 1, 1)] for _ in range(6)]

        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            spy = ok73._HardenedFakeCudaPuritySpy(max_alloc_numel=m_fk * v_fk)
            with spy:
                fk_w = torch.randn((v_fk, d_fk), device=fk_dev, dtype=fk_dt)
                fk_h = torch.randn((m_fk, d_fk), device=fk_dev, dtype=fk_dt)
                fk_y = torch.randint(0, v_fk, (m_fk,), device=fk_dev, dtype=torch.int64)
                fk_st = StreamedMultiDomainStatsV80(5, v_fk, d_fk, domain_names=CANONICAL_DOMAINS_V80, device=fk_dev)
                for di in range(5):
                    fk_st.update_domain_batch(di, fk_h, fk_y, fk_w, input_ids=fk_y, vocab_chunk_size=16, context_chunk_size=8)
                fk_comp = compile_stratified_vocab_from_plan_v80(fk_w, fk_tax, fk_st, fk_plan, fk_cfg, deploy_dtype=fk_dt)
                fk_voc = fk_comp["vocab"]
                _ = fk_voc.verify_deployed_parameters_finite_device(row_tile_size=16)
                _ = fk_voc.forward_embed(fk_y.reshape(2, 8))
                # R3-05: Shared-basis Candidate A (`shared_tail_basis=True, tail_scale=True, input_mean=True`) FakeCUDA purity!
                fk_a0_comp = compile_stratified_vocab_from_plan_v80(
                    fk_w, fk_tax, fk_st, fk_plan_a0, fk_cfg, deploy_dtype=fk_dt, preserve_cluster_order=True
                )
                fk_a0_voc = fk_a0_comp["vocab"]
                _ = fk_a0_voc.verify_deployed_parameters_finite_device(row_tile_size=16)
                _ = fk_a0_voc.forward_embed(fk_y.reshape(2, 8))
                _ = evaluate_streamed_bregman_decomposition_v80(
                    fk_w, fk_a0_voc, [fk_h], [fk_h], [fk_y], fk_tax, fk_cfg, sync_report=False
                )
                fk_m3 = run_minimax_hedge_compiler_v80(
                    fk_w, fk_tax, fk_st, fk_cat, fk_plan.vocab_params, fk_cfg, deploy_dtype=fk_dt, sync_report=False
                )
                # B22: Direct on-device `best_domain_weights` handoff into tail-bias fitter (0 CPU->GPU transfers!)
                _ = fit_tail_marginal_bias_minimax_v80(
                    fk_voc, fk_w, [[fk_h] for _ in range(5)], fk_cfg,
                    domain_weights=fk_m3["device_summary"]["best_domain_weights"],
                )
                _ = evaluate_streamed_bregman_decomposition_v80(
                    fk_w, fk_voc, [fk_h], [fk_h], [fk_y], fk_tax, fk_cfg, sync_report=False
                )
            tot_traps = len(spy.forbidden_ops) + len(spy.device_violations) + len(spy.alloc_violations)
            assert tot_traps == 0, (
                f"FakeCUDA purity traps ({fk_dt}): forbidden={spy.forbidden_ops[:5]}, "
                f"device={spy.device_violations[:5]}, alloc={spy.alloc_violations[:5]}"
            )
            fk_ops_by_dtype[str(fk_dt)] = int(spy.op_count)

        # R2-10: Masked invalid rank-equals-V option (`V=7, M=13, d=9`, `[(0,7,0),(0,1,0)]`) MUST NEVER allocate `[7,7]` or `[13,7]`!
        from torch.utils._python_dispatch import TorchDispatchMode

        class _R210ShapeSpy(TorchDispatchMode):
            def __init__(self) -> None:
                self.bad_shapes: List[str] = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                out = func(*args, **(kwargs or {}))
                stack = [out]
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, torch.Tensor):
                        sh = tuple(int(s) for s in cur.shape)
                        if sh in ((7, 7), (13, 7), (7, 13)):
                            self.bad_shapes.append(f"{func}:{sh}")
                    elif isinstance(cur, (tuple, list)):
                        stack.extend(cur)
                return out

        fk_tax7 = VocabTaxonomyV80(
            vocab_size=7, n_clusters=1, cluster_names=("c0",), script_names=CANONICAL_SCRIPTS_V80,
            cluster_sizes=(7,), cluster_id=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            script_id=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            frequency_bin=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            joint_group_id=torch.zeros((7,), device=fk_dev, dtype=torch.int64),
            is_special=torch.zeros((7,), device=fk_dev, dtype=torch.bool),
            is_byte_fallback=torch.zeros((7,), device=fk_dev, dtype=torch.bool),
            is_mixed_script=torch.zeros((7,), device=fk_dev, dtype=torch.bool),
            cluster_token_ids=(torch.arange(7, device=fk_dev, dtype=torch.int64),),
            taxonomy_sha256="0" * 64,
        )
        fk_cfg7 = MinimaxVocabConfigV80(vocab_chunk_size=2, context_chunk_size=4, hedge_rounds=2, jacobi_sweeps=4)
        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            w7 = torch.randn((7, 9), device=fk_dev, dtype=fk_dt)
            h7 = torch.randn((13, 9), device=fk_dev, dtype=fk_dt)
            y7 = torch.randint(0, 7, (13,), device=fk_dev, dtype=torch.int64)
            st7 = StreamedMultiDomainStatsV80(2, 7, 9, domain_names=("d0", "d1"), device=fk_dev)
            st7.update_domain_batch(0, h7, y7, w7, input_ids=y7, vocab_chunk_size=2, context_chunk_size=4)
            st7.update_domain_batch(1, h7, y7, w7, input_ids=y7, vocab_chunk_size=2, context_chunk_size=4)
            spy7 = _R210ShapeSpy()
            with spy7:
                _ = run_minimax_hedge_compiler_v80(
                    w7, fk_tax7, st7, [[(0, 7, 0), (0, 1, 0)]], 200, fk_cfg7, tail_bias=False, deploy_dtype=fk_dt, sync_report=False
                )
            assert len(spy7.bad_shapes) == 0, f"R2-10 FakeCUDA shape violation ({fk_dt}): {spy7.bad_shapes[:5]}"

    report = {
        "schema_version": MINIMAX_VOCAB_COVERAGE_SCHEMA_V80,
        "mode": "synthetic_self_test",
        "status": "PASS",
        "seed": seed,
        "qwen35_0p8b_m1_total_params": ledgers["M1"].total_params,
        "qwen35_0p8b_m2_residual_params": ledgers["M2"].residual_params,
        "equal_budget_m1_max_err": m1_rec_err,
        "equal_budget_pooled_err_sq": pooled_err_sq,
        "streamed_60group_kl_err": dec_res["kl_sum_error"],
        "streamed_partition_chain_err": dec_res["chain_rule_error"],
        "b23_conditional_kl_witness": dec_b23["within_script_kl"],
        "fake_cuda_purity_traps": 0,
        "fake_cuda_ops_by_dtype": fk_ops_by_dtype,
        "elapsed_sec": time.perf_counter() - t0,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v8.0 Module #40 — Minimax Worst-Domain & Multi-Script Vocabulary Compression"
    )
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive synthetic self-test + 4-dtype FakeCUDA gate")
    parser.add_argument("--smoke", action="store_true", help="Run synthetic multi-script Pooled/M1/M2/M3 + 4-arm swap smoke")
    parser.add_argument("--hf-model", type=str, default=None, help="Live HF causal LM locator (e.g. Qwen/Qwen3.5-0.8B)")
    parser.add_argument("--max-vocab-params", type=int, default=None, help="Live HF vocab parameter cap")
    parser.add_argument("--fixed-core-params", type=int, default=None, help="Live HF fixed non-vocab core parameter count")
    parser.add_argument("--max-total-params", type=int, default=None, help="Live HF total parameter cap")
    parser.add_argument("--n-cal-tokens", type=int, default=None, help="Total calibration tokens (divisible by 5, default 81920)")
    parser.add_argument("--n-eval-tokens", type=int, default=None, help="Held-out eval tokens per domain (default 8192)")
    parser.add_argument("--hedge-rounds", type=int, default=None, help="Hedge outer minimax rounds (default 16)")
    parser.add_argument("--vocab-chunk-size", type=int, default=None, help="Strict < V vocab tile width (default 4096)")
    parser.add_argument("--exact-dp-max-bins", type=int, default=None, help="Max exact integer DP bins after GCD reduction (default 65536)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional strict RFC-8259 JSON output path")
    parser.add_argument("--seed", type=int, default=20260801, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    _check_int(args.seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    is_live = args.hf_model is not None
    if int(args.self_test) + int(args.smoke) + int(is_live) > 1:
        parser.error("--self-test, --smoke, and --hf-model are mutually exclusive")

    live_only = [
        f
        for f, v in (
            ("--max-vocab-params", args.max_vocab_params),
            ("--fixed-core-params", args.fixed_core_params),
            ("--max-total-params", args.max_total_params),
            ("--n-cal-tokens", args.n_cal_tokens),
            ("--n-eval-tokens", args.n_eval_tokens),
            ("--hedge-rounds", args.hedge_rounds),
            ("--vocab-chunk-size", args.vocab_chunk_size),
            ("--exact-dp-max-bins", args.exact_dp_max_bins),
        )
        if v is not None
    ]
    if live_only and not is_live:
        parser.error(f"Live-HF-only flags ({', '.join(live_only)}) require --hf-model")

    if not args.self_test and not args.smoke and not is_live:
        parser.print_help()
        return 0

    if args.self_test:
        res = _run_self_test(output_json=args.output_json, seed=args.seed)
        print(ev73.dump_strict_json(res, indent=2))
        return 0
    if args.smoke:
        rep = _run_smoke(output_json=args.output_json, seed=args.seed)
        print(ev73.dump_strict_json(rep, indent=2))
        return 0

    if not args.hf_model.strip() or "\x00" in args.hf_model:
        parser.error(f"--hf-model must be a clean non-empty locator, got {args.hf_model!r}")

    cfg = MinimaxVocabConfigV80(
        vocab_chunk_size=4096 if args.vocab_chunk_size is None else args.vocab_chunk_size,
        hedge_rounds=16 if args.hedge_rounds is None else args.hedge_rounds,
        exact_dp_max_bins=65536 if args.exact_dp_max_bins is None else args.exact_dp_max_bins,
    )
    cfg.validate()
    rep = run_live_hf_minimax_vocab_benchmark_v80(
        args.hf_model,
        cfg=cfg,
        max_vocab_params=args.max_vocab_params,
        fixed_core_params=args.fixed_core_params,
        max_total_params=args.max_total_params,
        n_cal_tokens=81920 if args.n_cal_tokens is None else args.n_cal_tokens,
        n_eval_tokens_per_domain=8192 if args.n_eval_tokens is None else args.n_eval_tokens,
        output_json=args.output_json,
        seed=args.seed,
    )
    print(ev73.dump_strict_json({"schema_version": rep["schema_version"], "architecture": rep["architecture"]["name"], "gates": rep["gates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
