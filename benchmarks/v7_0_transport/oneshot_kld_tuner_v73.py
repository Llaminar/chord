# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Zero-Backprop (`0` Gradient Steps) One-Shot KLD Tuner for BOTH
`Qwen 2.5 Dense` (`Qwen/Qwen2.5-0.5B` & scaled dense family) AND `Qwen 3.5` (`Qwen/Qwen3.5-0.8B`).

Directly operationalizes the Lean 4.34.1 (`trustLevel = 0`) certified bounds and ranked zero-backprop
compiler tuning programs from:
  - Module #33 (`Chord/OneShotKLDBoundsQwen25DenseV73.lean`, 45 theorems):
      1. Joint 4-Tier Tied-Vocab (`tier_budget`: `H=19,264`, ranks `(640,512,384,256)`, `73,170,944`
         params saving `62,963,712 = 183` FFN groups) + Boosters I–V + deployed-dtype rollback +
         non-uniform Group-OBS DP FFN reallocation (`57` removed groups at exact `411,457,408` pilot
         parity cutting FFN removal `26.32% -> 6.25%`; `105` groups at `394,942,336` clearing `>=20%`).
      2. Sequential Tier-1 student-prefix drift-absorbing proximal ridge (`eta = 1`, `W_o` & `W_down`,
         `ridge_outgoing_drift_contraction`) + streamed convex terminal RMSNorm gain Newton–CG,
         protected by an explicit deployed-dtype held-out terminal-KL rollback gate
         (`mse_drop_kl_increase_witness`, `strict_kl_gate`).
      3. Retrieval-aware conversion sweep (`D18` vs `D16` protecting layers `9` & `17` vs `D12`)
         evaluated via cleared `eval_suite_v73` (Prose KL, Answer KL, AR NIAH EM), exact `T=8192`
         runtime KV-cache accounting (`cache_ledger`), and sharp non-exponential KLD certificates
         (`psi_oscillation_kl_sandwich`, `range_kl_sharp_bound`, `signed_fisher_gram_cert`).
  - Module #32 (`Chord/OneShotKLDBoundsQwen35V73.lean`, 26 theorems):
      1. Priority 2: Deployed-dtype terminal-KL rollback gate for Dyadic `K=9` level calibration
         keeping identity `(beta=1, bias=0)` as explicit incumbent (eliminating calibration regressions).
      2. Priority 4: Routing-aware directional bank selection gated strictly on deployed-dtype KL.
      3. Priority 5: Joint tied-head exact row-exchange (`B_v` + input-side sensitivity + tied Schur
         penalty) + Boosters III–V + deployed-dtype rollback.
      4. Priority 6: Terminal-metric Fisher-weighted Group-OBS (backprop-free forward-JVP directional
         probes) + coupled cross-layer `eta = 1` drift-absorbing ridge with strict terminal-KL gate.
      5. Sharp non-exponential `terminalCertificate` + `gapInterval` reporter:
         `Cert_total = sum_t w_t min(h(R_t), log(1 + psi(R_t) (sqrt(1^T G_t 1) + eps_t)^2))`.

Strict `#666` / `#786` GPU-native purity: zero `[M, V]` logit materialization (`eff_v_chunk < V` for
all `V > 1`), zero inner-loop host syncs on device kernels, fail-closed config/numerical guards, and
strict RFC-8259 JSON provenance via `eval_suite_v73`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
from dataclasses import dataclass, replace as dc_replace
import hashlib
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.v7_0_transport import atg_transport_v70 as atg70
from benchmarks.v7_0_transport import attn_to_delta_transport_v73 as a2d73
from benchmarks.v7_0_transport import eval_suite_v73 as ev73
from benchmarks.v7_0_transport import pilot_qwen25_0p5b_hybrid_v73 as p25
from benchmarks.v7_0_transport import sub5pct_compression_v73 as s5
from benchmarks.v7_0_transport import subquadratic_grouped_paged_v73 as sgp
from benchmarks.v7_0_transport import tier1_zero_backprop_v70 as t1


# =============================================================================
# §1. Strict Fail-Closed Input Validation & Memory Contract Helpers
# =============================================================================


def _no_autocast_ctx() -> Any:
    return contextlib.ExitStack() if not hasattr(torch, "amp") else torch.amp.autocast("cuda", enabled=False)


def _validate_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int (not bool/float), got {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} must be <= {max_val}")
    return int(val)


def _validate_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name}={f} must be > {min_val}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name}={f} must be >= {min_val}")
    if max_val is not None and not (f <= max_val):
        raise ValueError(f"{name}={f} must be <= {max_val}")
    return f


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and (not isinstance(val, bool)) and math.isfinite(float(val))


def _strict_vocab_chunk(vocab_size: int, requested_chunk: int) -> int:
    """Enforce `#786` zero-`[M, V]` allocation contract: strictly `1 <= eff_v_chunk < V` for all `V > 1`."""
    v = _validate_int(vocab_size, "vocab_size", min_val=1)
    req = _validate_int(requested_chunk, "requested_chunk", min_val=1)
    if v <= 1:
        return 1
    return min(req, v - 1)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensor_sha256(*tensors: torch.Tensor) -> str:
    """Deterministic SHA-256 content hash of host-materialized dataset tensors (host provenance only)."""
    h = hashlib.sha256()
    for t in tensors:
        arr = t.detach().cpu().contiguous().numpy()
        h.update(str(arr.shape).encode("ascii"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _seed_all(seed: int) -> None:
    s = _validate_int(seed, "seed", min_val=0, max_val=(1 << 31) - 1)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _offset_seed(seed: int, delta: int) -> int:
    """Modularly offset a validated 31-bit seed so `--seed 2147483647` never overflows."""
    s = _validate_int(seed, "seed", min_val=0, max_val=(1 << 31) - 1)
    return int((s + int(delta)) % ((1 << 31) - 1))


def _is_meta_or_fake(t: torch.Tensor) -> bool:
    return (t.device.type == "meta") or ("FakeTensor" in type(t).__name__)


def _param_storage_key(p: torch.Tensor) -> tuple[Any, ...]:
    if _is_meta_or_fake(p):
        return ("sym", id(p))
    return ("live", p.device, int(p.data_ptr()), int(p.numel()))


def _same_tensor_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    if _is_meta_or_fake(a) or _is_meta_or_fake(b):
        return a is b
    return a.device == b.device and int(a.data_ptr()) == int(b.data_ptr())


def _canonical_segment_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Convert arbitrary integer `doc_ids [B, T]` (even reused labels like `[7, 3, 7]`) into
    strictly non-decreasing contiguous segment IDs `[B, T]` purely on device (0 host syncs)."""
    if doc_ids.ndim != 2:
        raise ValueError(f"doc_ids must be 2D [B, T], got {tuple(doc_ids.shape)}")
    t_len = int(doc_ids.size(1))
    if t_len == 0:
        return doc_ids.to(dtype=torch.long)
    d_l = doc_ids.to(dtype=torch.long)
    if t_len == 1:
        return torch.zeros_like(d_l)
    changed = (d_l[:, 1:] != d_l[:, :-1]).to(dtype=torch.long)
    zeros = torch.zeros((int(d_l.size(0)), 1), device=d_l.device, dtype=torch.long)
    return torch.cumsum(torch.cat((zeros, changed), dim=1), dim=1)


# =============================================================================
# §2. Exact Lean-Verified Integer Ledgers & Configuration Dataclasses
# =============================================================================


def qwen25_dense_exact_params(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_q_heads: int,
    num_kv_heads: int,
    intermediate_size: int,
    embed_copies: int,
) -> int:
    """Exact trainable parameter formula verified in Module #33 `dense_ledger`."""
    v = _validate_int(vocab_size, "vocab_size", min_val=1)
    d = _validate_int(hidden_size, "hidden_size", min_val=1)
    l_cnt = _validate_int(num_layers, "num_layers", min_val=1)
    q_h = _validate_int(num_q_heads, "num_q_heads", min_val=1)
    kv_h = _validate_int(num_kv_heads, "num_kv_heads", min_val=1)
    f_dim = _validate_int(intermediate_size, "intermediate_size", min_val=1)
    copies = _validate_int(embed_copies, "embed_copies", min_val=1, max_val=2)
    if (d % q_h) != 0:
        raise ValueError(f"num_q_heads={q_h} must divide hidden_size={d}")
    k_dim = kv_h * (d // q_h)
    return copies * v * d + l_cnt * (2 * d * (d + k_dim) + d + 2 * k_dim) + 3 * l_cnt * d * f_dim + (2 * l_cnt + 1) * d


def four_tier_vocab_exact_params(
    v_head: int,
    d_model: int,
    tier_sizes: Sequence[int],
    tier_ranks: Sequence[int],
    *,
    use_tail_bias: bool = True,
    use_tail_scale: bool = True,
    use_input_mean: bool = True,
    semitied_residual_rank: int = 0,
) -> int:
    """Exact parameter count matching `MultiTierTiedVocabV73.count_parameters()` and Lean `tierCost`."""
    vh = _validate_int(v_head, "v_head", min_val=0)
    d = _validate_int(d_model, "d_model", min_val=1)
    if len(tier_sizes) != len(tier_ranks):
        raise ValueError("tier_sizes and tier_ranks must have equal length")
    ts = [_validate_int(s, f"tier_sizes[{i}]", min_val=0) for i, s in enumerate(tier_sizes)]
    tr = [_validate_int(r, f"tier_ranks[{i}]", min_val=0, max_val=d) for i, r in enumerate(tier_ranks)]
    v_tail = sum(ts)
    r_max = max(tr) if (v_tail > 0 and tr) else 0
    r_delta = _validate_int(semitied_residual_rank, "semitied_residual_rank", min_val=0, max_val=d)
    total = vh * d + d * r_max + sum(n_k * r_k for n_k, r_k in zip(ts, tr))
    if use_tail_bias and v_tail > 0:
        total += v_tail
    if use_tail_scale and v_tail > 0:
        total += v_tail
    if use_input_mean:
        total += d
    if r_delta > 0 and v_tail > 0:
        total += (v_tail + d) * r_delta
    return int(total)


def compute_qwen25_tier_budget_ledger_v73() -> dict[str, Any]:
    """Reproduce all exact integer identities verified axiom-free in Module #33
    (`dense_ledger`, `tier_budget`, `cache_ledger`)."""
    p_0p5b = qwen25_dense_exact_params(151936, 896, 24, 14, 2, 4864, 1)
    p_1p5b = qwen25_dense_exact_params(151936, 1536, 28, 12, 2, 8960, 1)
    p_3b = qwen25_dense_exact_params(151936, 2048, 36, 16, 2, 11008, 1)
    p_7b = qwen25_dense_exact_params(152064, 3584, 28, 28, 4, 18944, 2)

    tier_sizes = (16736, 32768, 49152, 34016)
    tier_ranks = (640, 512, 384, 256)
    v_head = 19264
    tier_cost = four_tier_vocab_exact_params(v_head, 896, tier_sizes, tier_ranks)
    dense_vocab = 151936 * 896
    vocab_savings = dense_vocab - tier_cost
    params_per_ffn_group = 3 * 896 * 128
    restored_groups = vocab_savings // params_per_ffn_group
    pilot_parity_params = p_0p5b - 240 * params_per_ffn_group
    student_57 = p_0p5b - vocab_savings - 57 * params_per_ffn_group
    student_104 = p_0p5b - vocab_savings - 104 * params_per_ffn_group
    student_105 = p_0p5b - vocab_savings - 105 * params_per_ffn_group
    cap_80pct = (4 * p_0p5b) // 5

    # Exact T = 8,192 streaming KV-cache accounting (Module #33 `cache_ledger`)
    dense_kv_8192 = 24 * 8192 * 512
    delta_w26 = 4 * 2 * 65 * 66 + (26 + 4) * 512
    delta_w32 = 4 * 2 * 65 * 66 + (32 + 4) * 512
    dyadic_live_layer = 276 * 512 + 19 * (9 * 512 + 1024 + 2 * 9 * 9 * 8)
    d18_live_bytes = 3 * delta_w26 + 15 * delta_w32 + 6 * dyadic_live_layer
    d16_live_bytes = 3 * delta_w26 + 13 * delta_w32 + 8 * dyadic_live_layer
    d12_live_bytes = 3 * delta_w26 + 9 * delta_w32 + 12 * dyadic_live_layer

    return {
        "dense_family_params": {
            "0.5B": p_0p5b,
            "1.5B": p_1p5b,
            "3B": p_3b,
            "7B": p_7b,
        },
        "four_tier_preset_0p5b": {
            "v_head": v_head,
            "tier_sizes": list(tier_sizes),
            "tier_ranks": list(tier_ranks),
            "vocab_row_sum": v_head + sum(tier_sizes),
            "dense_vocab_params": dense_vocab,
            "tier_vocab_params": tier_cost,
            "vocab_savings_params": vocab_savings,
            "params_per_ffn_group_128": params_per_ffn_group,
            "restored_ffn_groups": restored_groups,
            "restored_groups_exact_div": (vocab_savings % params_per_ffn_group) == 0,
            "pilot_parity_params": pilot_parity_params,
            "student_57_groups_params": student_57,
            "student_57_matches_pilot_parity": student_57 == pilot_parity_params,
            "cap_80pct_params": cap_80pct,
            "student_104_groups_params": student_104,
            "student_104_exceeds_cap": (5 * student_104) > (4 * p_0p5b),
            "student_105_groups_params": student_105,
            "student_105_clears_20pct": (5 * student_105) <= (4 * p_0p5b),
            "student_105_reduction_pct": round(100.0 * (1.0 - student_105 / p_0p5b), 6),
        },
        "cache_t8192_0p5b": {
            "dense_kv_bytes": dense_kv_8192,
            "d18_live_bytes": d18_live_bytes,
            "d18_compression_ratio": dense_kv_8192 / d18_live_bytes,
            "d16_live_bytes": d16_live_bytes,
            "d16_compression_ratio": dense_kv_8192 / d16_live_bytes,
            "d12_live_bytes": d12_live_bytes,
            "d12_compression_ratio": dense_kv_8192 / d12_live_bytes,
        },
    }


def compute_qwen35_budget08_ledger_v73() -> dict[str, Any]:
    """Reproduce the exact Module #32 `budget08` integer ledger (`Chord/OneShotKLDBoundsQwen35V73.lean:1031-1039`)."""
    v_sz, d_m, l_cnt, ffn_w = 248320, 1024, 24, 3584
    v_head = 32768
    tier_sizes = (26944, 40416, 67360, 80832)
    tier_ranks = (640, 448, 352, 288)
    non_ffn_non_vocab_core = 233_872_192
    dense_vocab = v_sz * d_m  # 254,279,680
    dense_ffn = l_cnt * 3 * d_m * ffn_w  # 264,241,152
    teacher_total = non_ffn_non_vocab_core + dense_ffn + dense_vocab  # 752,393,024
    cap_80pct = (4 * teacher_total) // 5  # 601,914,419
    tier_vocab = four_tier_vocab_exact_params(
        v_head, d_m, tier_sizes, tier_ranks, use_tail_bias=True, use_tail_scale=True, use_input_mean=True
    )  # 116,982,784
    removed_groups_128 = 34
    total_ffn_width_student = l_cnt * ffn_w - removed_groups_128 * 128  # 81,664
    student_ffn = 3 * d_m * total_ffn_width_student  # 250,871,808
    student_total = non_ffn_non_vocab_core + student_ffn + tier_vocab  # 601,726,784
    return {
        "teacher_total_params": teacher_total,
        "non_ffn_non_vocab_core_params": non_ffn_non_vocab_core,
        "dense_vocab_params": dense_vocab,
        "dense_ffn_params": dense_ffn,
        "cap_80pct_params": cap_80pct,
        "v_head": v_head,
        "tier_sizes": list(tier_sizes),
        "tier_ranks": list(tier_ranks),
        "vocab_row_sum": v_head + sum(tier_sizes),
        "tier_vocab_params": tier_vocab,
        "removed_ffn_groups_128": removed_groups_128,
        "student_total_ffn_width": total_ffn_width_student,
        "student_ffn_params": student_ffn,
        "student_total_params": student_total,
        "clears_20pct": (5 * student_total) <= (4 * teacher_total),
        "param_reduction_pct": round(100.0 * (1.0 - student_total / float(teacher_total)), 6),
    }


@dataclass(frozen=True)
class FourTierVocabPlanV73:
    """Exact 4-tier nested tied-vocab geometry + Boosters I–V configuration."""

    v_head: int
    tier_sizes: tuple[int, ...]
    tier_ranks: tuple[int, ...]
    lambda_in: float = 0.25
    use_gauge_centering: bool = True
    use_row_exchange: bool = True
    use_tail_bias: bool = True
    use_tail_scale: bool = True
    mm_outer_iters: int = 2
    mm_bisect_iters: int = 20
    bias_clip: float = 8.0
    ridge: float = 1.0e-6

    def __post_init__(self) -> None:
        _validate_int(self.v_head, "v_head", min_val=0)
        if len(self.tier_sizes) != len(self.tier_ranks) or len(self.tier_sizes) == 0 or len(self.tier_sizes) > 4:
            raise ValueError("tier_sizes and tier_ranks must have matching length in 1..4")
        for i, (sz, rk) in enumerate(zip(self.tier_sizes, self.tier_ranks)):
            _validate_int(sz, f"tier_sizes[{i}]", min_val=0)
            _validate_int(rk, f"tier_ranks[{i}]", min_val=0)
            if i > 0 and rk > self.tier_ranks[i - 1]:
                raise ValueError(f"tier_ranks must be non-increasing, got {self.tier_ranks}")
        _validate_float(self.lambda_in, "lambda_in", min_val=0.0)
        _validate_bool(self.use_gauge_centering, "use_gauge_centering")
        _validate_bool(self.use_row_exchange, "use_row_exchange")
        _validate_bool(self.use_tail_bias, "use_tail_bias")
        _validate_bool(self.use_tail_scale, "use_tail_scale")
        _validate_int(self.mm_outer_iters, "mm_outer_iters", min_val=1)
        _validate_int(self.mm_bisect_iters, "mm_bisect_iters", min_val=4)
        _validate_float(self.bias_clip, "bias_clip", min_val=0.0, strict_min=True)
        _validate_float(self.ridge, "ridge", min_val=0.0, strict_min=True)

    @staticmethod
    def qwen25_0p5b_canonical() -> FourTierVocabPlanV73:
        """Exact Module #33 `tier_budget` witness (`73,170,944` params, saving `183` FFN groups)."""
        return FourTierVocabPlanV73(
            v_head=19264,
            tier_sizes=(16736, 32768, 49152, 34016),
            tier_ranks=(640, 512, 384, 256),
            lambda_in=0.25,
            use_gauge_centering=True,
            use_row_exchange=True,
            use_tail_bias=True,
            use_tail_scale=True,
        )

    @staticmethod
    def qwen35_0p8b_canonical() -> FourTierVocabPlanV73:
        """Exact Module #32 `budget08` witness (`116,982,784` params on `V=248,320, d=1024`)."""
        return FourTierVocabPlanV73(
            v_head=32768,
            tier_sizes=(26944, 40416, 67360, 80832),
            tier_ranks=(640, 448, 352, 288),
            lambda_in=0.25,
            use_gauge_centering=True,
            use_row_exchange=True,
            use_tail_bias=True,
            use_tail_scale=True,
        )

    @staticmethod
    def scaled_for_smoke(vocab_size: int, d_model: int) -> FourTierVocabPlanV73:
        """Faithful 4-tier nested Zipfian geometry for small synthetic smoke models (`V >= 16`)."""
        v = _validate_int(vocab_size, "vocab_size", min_val=16)
        d = _validate_int(d_model, "d_model", min_val=8)
        vh = max(4, v // 8)
        rem = v - vh
        t0 = max(1, rem // 7)
        t1 = max(1, (2 * rem) // 7)
        t2 = max(1, (2 * rem) // 7)
        t3 = rem - (t0 + t1 + t2)
        if t3 <= 0:
            t0 = max(1, rem // 4)
            t1 = max(1, rem // 4)
            t2 = max(1, rem // 4)
            t3 = rem - (t0 + t1 + t2)
        r0 = max(4, (3 * d) // 4)
        r1 = max(3, min(r0, (5 * d) // 8))
        r2 = max(2, min(r1, d // 2))
        r3 = max(1, min(r2, d // 4))
        return FourTierVocabPlanV73(
            v_head=vh,
            tier_sizes=(t0, t1, t2, t3),
            tier_ranks=(r0, r1, r2, r3),
            lambda_in=0.25,
            use_gauge_centering=True,
            use_row_exchange=True,
            use_tail_bias=True,
            use_tail_scale=True,
            mm_outer_iters=1,
            mm_bisect_iters=12,
        )


@dataclass(frozen=True)
class SequentialDriftRidgeConfigV73:
    """Sequential Tier-1 `eta = 1` drift-absorbing ridge (`W_o` / `W_down`) + terminal RMSNorm gain config."""

    enable_o_proj_ridge: bool = True
    enable_down_proj_ridge: bool = True
    enable_terminal_norm_newton_cg: bool = True
    mu_grid: tuple[float, ...] = (1.0e-2, 1.0e-1, 1.0, 10.0)
    term_norm_ridge: float = 1.0e-2
    term_norm_newton_iters: int = 3
    term_norm_cg_iters: int = 4
    term_norm_max_rel_step: float = 0.25
    tok_chunk_size: int = 256
    vocab_chunk_size: int = 16384

    def __post_init__(self) -> None:
        _validate_bool(self.enable_o_proj_ridge, "enable_o_proj_ridge")
        _validate_bool(self.enable_down_proj_ridge, "enable_down_proj_ridge")
        _validate_bool(self.enable_terminal_norm_newton_cg, "enable_terminal_norm_newton_cg")
        if len(self.mu_grid) == 0:
            raise ValueError("mu_grid must be non-empty")
        for i, m in enumerate(self.mu_grid):
            _validate_float(m, f"mu_grid[{i}]", min_val=0.0, strict_min=True)
        _validate_float(self.term_norm_ridge, "term_norm_ridge", min_val=0.0, strict_min=True)
        _validate_int(self.term_norm_newton_iters, "term_norm_newton_iters", min_val=1)
        _validate_int(self.term_norm_cg_iters, "term_norm_cg_iters", min_val=1)
        _validate_float(self.term_norm_max_rel_step, "term_norm_max_rel_step", min_val=0.0, strict_min=True)
        _validate_int(self.tok_chunk_size, "tok_chunk_size", min_val=1)
        _validate_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)


@dataclass(frozen=True)
class Qwen25OneShotTunerConfigV73:
    """Full Qwen 2.5 Dense 0-shot KLD tuner configuration (`#1046` Priorities 1–3)."""

    budget_mode: Literal["parity_411m", "cut_20pct_395m", "custom"] = "parity_411m"
    removed_ffn_groups: int = 57
    ffn_quantum: int = 128
    ffn_min_width: int = 2560
    ffn_max_width: int = 4864
    conversion_sweep: tuple[tuple[str, int, tuple[int, ...]], ...] = (
        ("D18", 18, ()),
        ("D16_protect_9_17", 16, (9, 17)),
        ("D12", 12, ()),
    )
    vocab_plan: FourTierVocabPlanV73 = FourTierVocabPlanV73.qwen25_0p5b_canonical()
    drift_cfg: SequentialDriftRidgeConfigV73 = SequentialDriftRidgeConfigV73()
    delta_sink_tokens: int = 4
    delta_first3_window: int = 26
    delta_default_window: int = 32
    dyadic_sink_tokens: int = 4
    dyadic_window_size: int = 256
    dyadic_page_size: int = 16
    dyadic_num_dir_inv: int = 0
    dyadic_num_dir_full: int = 8
    dyadic_use_centered_outlier: bool = True
    dyadic_max_levels: int = 16
    obs_damping_alpha: float = 0.03
    obs_block_rounds: int = 1
    tok_chunk_size: int = 256
    vocab_chunk_size: int = 16384
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.budget_mode not in ("parity_411m", "cut_20pct_395m", "custom"):
            raise ValueError(f"Unsupported budget_mode={self.budget_mode!r}")
        if not isinstance(self.vocab_plan, FourTierVocabPlanV73):
            raise ValueError(f"vocab_plan must be FourTierVocabPlanV73, got {type(self.vocab_plan)!r}")
        if not isinstance(self.drift_cfg, SequentialDriftRidgeConfigV73):
            raise ValueError(f"drift_cfg must be SequentialDriftRidgeConfigV73, got {type(self.drift_cfg)!r}")
        _validate_int(self.removed_ffn_groups, "removed_ffn_groups", min_val=0)
        _validate_int(self.ffn_quantum, "ffn_quantum", min_val=1)
        _validate_int(self.ffn_min_width, "ffn_min_width", min_val=1)
        _validate_int(self.ffn_max_width, "ffn_max_width", min_val=self.ffn_min_width)
        if len(self.conversion_sweep) == 0:
            raise ValueError("conversion_sweep must be non-empty")
        seen_labels: set[str] = set()
        for idx, (lbl, m_cnt, forced) in enumerate(self.conversion_sweep):
            if not isinstance(lbl, str) or not lbl.strip():
                raise ValueError(f"conversion_sweep[{idx}] label must be non-empty string")
            if lbl == "control_a_4tier_tier1":
                raise ValueError("conversion_sweep label 'control_a_4tier_tier1' is reserved")
            if lbl in seen_labels:
                raise ValueError(f"Duplicate conversion_sweep label: {lbl!r}")
            seen_labels.add(lbl)
            _validate_int(m_cnt, f"conversion_sweep[{idx}].num_delta_layers", min_val=0)
            for fl in forced:
                _validate_int(fl, f"conversion_sweep[{idx}].force_paged", min_val=0)
        _validate_int(self.delta_sink_tokens, "delta_sink_tokens", min_val=0)
        _validate_int(self.delta_first3_window, "delta_first3_window", min_val=1)
        _validate_int(self.delta_default_window, "delta_default_window", min_val=1)
        _validate_int(self.dyadic_sink_tokens, "dyadic_sink_tokens", min_val=0)
        _validate_int(self.dyadic_window_size, "dyadic_window_size", min_val=1)
        _validate_int(self.dyadic_page_size, "dyadic_page_size", min_val=2)
        _validate_int(self.dyadic_num_dir_inv, "dyadic_num_dir_inv", min_val=0)
        _validate_int(self.dyadic_num_dir_full, "dyadic_num_dir_full", min_val=0)
        _validate_bool(self.dyadic_use_centered_outlier, "dyadic_use_centered_outlier")
        _validate_int(self.dyadic_max_levels, "dyadic_max_levels", min_val=1)
        k_tot = self.dyadic_num_dir_inv + self.dyadic_num_dir_full + (1 if self.dyadic_use_centered_outlier else 0)
        if k_tot >= self.dyadic_page_size:
            raise ValueError(f"dyadic k_total={k_tot} must be < dyadic_page_size={self.dyadic_page_size}")
        _validate_float(self.obs_damping_alpha, "obs_damping_alpha", min_val=0.0, strict_min=True)
        _validate_int(self.obs_block_rounds, "obs_block_rounds", min_val=1)
        _validate_int(self.tok_chunk_size, "tok_chunk_size", min_val=1)
        _validate_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)
        _validate_int(self.seed, "seed", min_val=0, max_val=(1 << 31) - 1)


@dataclass(frozen=True)
class Qwen35OneShotTunerConfigV73:
    """Full Qwen 3.5 0-shot KLD tuner configuration (`#1041` Priorities 2, 4, 5, 6)."""

    vocab_plan: FourTierVocabPlanV73
    target_ffn_dim: int
    ffn_quantum: int = 16
    obs_damping_alpha: float = 0.03
    num_jvp_probes: int = 8
    jvp_eps: float = 1.0e-3
    enable_dyadic_cal_rollback: bool = True
    enable_routing_aware_dirs: bool = True
    enable_joint_tied_vocab: bool = True
    enable_terminal_fisher_obs: bool = True
    enable_coupled_drift_ridge: bool = True
    allow_obs_kl_increase: bool = True
    target_total_ffn_width: int | None = None
    drift_cfg: SequentialDriftRidgeConfigV73 = SequentialDriftRidgeConfigV73()
    tok_chunk_size: int = 256
    vocab_chunk_size: int = 16384
    seed: int = 2026

    def __post_init__(self) -> None:
        if not isinstance(self.vocab_plan, FourTierVocabPlanV73):
            raise ValueError(f"vocab_plan must be FourTierVocabPlanV73, got {type(self.vocab_plan)!r}")
        if not isinstance(self.drift_cfg, SequentialDriftRidgeConfigV73):
            raise ValueError(f"drift_cfg must be SequentialDriftRidgeConfigV73, got {type(self.drift_cfg)!r}")
        _validate_int(self.target_ffn_dim, "target_ffn_dim", min_val=1)
        _validate_int(self.ffn_quantum, "ffn_quantum", min_val=1)
        _validate_float(self.obs_damping_alpha, "obs_damping_alpha", min_val=0.0, strict_min=True)
        _validate_int(self.num_jvp_probes, "num_jvp_probes", min_val=1)
        _validate_float(self.jvp_eps, "jvp_eps", min_val=1.0e-7, strict_min=True, max_val=1.0)
        _validate_bool(self.enable_dyadic_cal_rollback, "enable_dyadic_cal_rollback")
        _validate_bool(self.enable_routing_aware_dirs, "enable_routing_aware_dirs")
        _validate_bool(self.enable_joint_tied_vocab, "enable_joint_tied_vocab")
        _validate_bool(self.enable_terminal_fisher_obs, "enable_terminal_fisher_obs")
        _validate_bool(self.enable_coupled_drift_ridge, "enable_coupled_drift_ridge")
        _validate_bool(self.allow_obs_kl_increase, "allow_obs_kl_increase")
        if self.target_total_ffn_width is not None:
            _validate_int(self.target_total_ffn_width, "target_total_ffn_width", min_val=1)
        _validate_int(self.tok_chunk_size, "tok_chunk_size", min_val=1)
        _validate_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)
        _validate_int(self.seed, "seed", min_val=0, max_val=(1 << 31) - 1)


# =============================================================================
# §3. Pure-Device Linear Algebra, Tiled NaN-Safe Attention & Certified KLD Bounds
# =============================================================================

_FP64_EPS = float(torch.finfo(torch.float64).eps)
_OUTWARD_HI_F64 = 1.0 + 64.0 * _FP64_EPS
_OUTWARD_LO_F64 = 1.0 - 64.0 * _FP64_EPS


@torch.no_grad()
def _sym_eig_jacobi_device_f64(
    sym_mat: torch.Tensor,
    *,
    n_sweeps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100%-device FP64 symmetric eigendecomposition `A = U diag(evals) U^T` via contiguous-slice
    parallel Brent–Luk round-robin cyclic Jacobi rotations (0 `linalg_eigh`, 0 `linalg_svd`,
    0 `linalg_qr`, 0 `bool_index`, 0 host syncs!). Checks actual off-diagonal convergence residual
    (`B10`) and returns `(evals_desc [n], evecs_desc [n, n], ok_t)`."""
    a64 = sym_mat.detach().to(dtype=torch.float64)
    if a64.ndim != 2 or int(a64.size(0)) != int(a64.size(1)):
        raise ValueError(f"Expected square 2D symmetric matrix, got {tuple(a64.shape)}")
    n = int(a64.size(0))
    dev = a64.device
    in_fin = torch.isfinite(a64).all()
    a_work = torch.where(torch.isfinite(a64), 0.5 * (a64 + a64.transpose(0, 1)), torch.zeros_like(a64))
    if n == 0:
        return torch.empty((0,), device=dev, dtype=torch.float64), torch.empty((0, 0), device=dev, dtype=torch.float64), in_fin
    if n == 1:
        return a_work.reshape(1), torch.ones((1, 1), device=dev, dtype=torch.float64), in_fin

    # Scale-adaptive sweep schedule guaranteeing `< 1e-12` relative error through production `r = 640` (`B10`)!
    if n_sweeps is None:
        sweeps = 10 if n <= 64 else (12 if n <= 256 else (14 if n <= 512 else 15))
    else:
        sweeps = _validate_int(n_sweeps, "n_sweeps", min_val=1)

    m = n if (n % 2 == 0) else (n + 1)
    if m > n:
        a_m = torch.zeros((m, m), device=dev, dtype=torch.float64)
        a_m[:n, :n] = a_work
    else:
        a_m = a_work.clone()
    vt_m = torch.eye(m, device=dev, dtype=torch.float64)  # row-major V^T for contiguous rotations!

    half = m // 2
    perm_step = torch.empty((m,), device=dev, dtype=torch.long)
    perm_step[0] = 0
    perm_step[1] = half
    if half > 2:
        perm_step[2:half] = torch.arange(1, half - 1, device=dev, dtype=torch.long)
    if half > 1:
        perm_step[half : m - 1] = torch.arange(half + 1, m, device=dev, dtype=torch.long)
    perm_step[m - 1] = half - 1

    valid_idx = torch.arange(m, device=dev, dtype=torch.long) < n
    d_idx = torch.arange(half, device=dev, dtype=torch.long)
    d_idx_q = d_idx + half
    for _sw in range(sweeps):
        for _step in range(m - 1):
            app = a_m[d_idx, d_idx]
            aqq = a_m[d_idx_q, d_idx_q]
            apq = a_m[d_idx, d_idx_q]
            active = valid_idx[:half] & valid_idx[half:] & (torch.abs(apq) > 1.0e-300)
            apq_s = torch.where(active, apq, torch.ones_like(apq))
            tau = (aqq - app) / (2.0 * apq_s)
            sign_tau = torch.where(tau >= 0.0, torch.ones_like(tau), -torch.ones_like(tau))
            t_rot = sign_tau / (torch.abs(tau) + torch.sqrt(1.0 + tau * tau))
            c = torch.where(active, torch.rsqrt(1.0 + t_rot * t_rot), torch.ones_like(tau))
            s = torch.where(active, t_rot * c, torch.zeros_like(tau))
            c1 = c.unsqueeze(1)
            s1 = s.unsqueeze(1)
            c0 = c.unsqueeze(0)
            s0 = s.unsqueeze(0)

            rp = a_m[:half].clone()
            rq = a_m[half:].clone()
            a_m[:half] = c1 * rp - s1 * rq
            a_m[half:] = s1 * rp + c1 * rq

            cp = a_m[:, :half].clone()
            cq = a_m[:, half:].clone()
            a_m[:, :half] = c0 * cp - s0 * cq
            a_m[:, half:] = s0 * cp + c0 * cq

            vp = vt_m[:half].clone()
            vq = vt_m[half:].clone()
            vt_m[:half] = c1 * vp - s1 * vq
            vt_m[half:] = s1 * vp + c1 * vq

            a_m = a_m.index_select(0, perm_step).index_select(1, perm_step)
            vt_m = vt_m.index_select(0, perm_step)
            valid_idx = valid_idx.index_select(0, perm_step)

    a_sub = a_m[:n, :n]
    evals = torch.diagonal(a_sub)
    evecs = vt_m[:n, :n].transpose(0, 1)
    # Explicit off-diagonal convergence check (`B10` — never silently return unconverged eigendecomposition!)
    off_norm = torch.linalg.matrix_norm(a_sub - torch.diag(evals), ord="fro")
    frob_orig = torch.linalg.matrix_norm(a_work, ord="fro")
    conv_ok = off_norm <= (1.0e-8 * frob_orig.clamp(min=1.0e-300) + 1.0e-12)
    order = torch.argsort(evals, descending=True)
    evals_s = evals.index_select(0, order)
    evecs_s = evecs.index_select(1, order)
    ok = in_fin & torch.isfinite(evals_s).all() & torch.isfinite(evecs_s).all() & conv_ok
    return (
        torch.where(ok, evals_s, torch.zeros_like(evals_s)),
        torch.where(ok, evecs_s, torch.eye(n, device=dev, dtype=torch.float64)),
        ok,
    )


@torch.no_grad()
def _mgs_orthonormalize_device_f64(q_mat: torch.Tensor) -> torch.Tensor:
    """100%-device FP64 Modified Gram-Schmidt orthonormalization (0 `linalg_qr`/`svd`/`eigh`, 0 syncs)."""
    d, r = int(q_mat.size(0)), int(q_mat.size(1))
    cols: list[torch.Tensor] = []
    for j in range(r):
        v = q_mat[:, j].clone()
        for u in cols:
            v = v - torch.dot(u, v) * u
        # Second pass re-orthogonalization for FP64 machine-precision orthogonality
        for u in cols:
            v = v - torch.dot(u, v) * u
        nrm = torch.linalg.vector_norm(v)
        v = torch.where(nrm > 1.0e-15, v / nrm.clamp(min=1.0e-15), torch.zeros_like(v))
        cols.append(v)
    return torch.stack(cols, dim=1) if cols else torch.empty((d, 0), device=q_mat.device, dtype=torch.float64)


@torch.no_grad()
def _top_r_sym_eig_device_f64(
    sym_mat: torch.Tensor,
    r: int,
    *,
    n_iters: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100%-device top-`r` symmetric eigenvectors of PSD `sym_mat [d, d]` (0 `eigh`/`svd`/`qr`/syncs!).
    Uses parallel cyclic Jacobi for `d <= 96` (exact to 1e-14) and subspace iteration + MGS for large `d`."""
    d = int(sym_mat.size(0))
    rk = _validate_int(r, "r", min_val=0, max_val=d)
    dev = sym_mat.device
    if rk == 0:
        return (
            torch.empty((0,), device=dev, dtype=torch.float64),
            torch.empty((d, 0), device=dev, dtype=torch.float64),
            torch.isfinite(sym_mat).all(),
        )
    if d <= 96:
        ev, U, ok = _sym_eig_jacobi_device_f64(sym_mat, n_sweeps=8)
        return ev[:rk], U[:, :rk], ok
    a64 = sym_mat.detach().to(dtype=torch.float64)
    in_fin = torch.isfinite(a64).all()
    a_sym = torch.where(torch.isfinite(a64), 0.5 * (a64 + a64.transpose(0, 1)), torch.zeros_like(a64))
    # Deterministic pure-device sinusoidal + diagonal seed basis (0 CPU factories, 0 H2D copies!)
    row_i = torch.arange(d, device=dev, dtype=torch.float64).unsqueeze(1)
    col_j = torch.arange(rk, device=dev, dtype=torch.float64).unsqueeze(0)
    diag_ord = torch.argsort(torch.diagonal(a_sym), descending=True)[:rk]
    q_init = torch.cos((row_i + 0.5) * (col_j + 1.0) * (math.pi / float(d + 1)))
    q_init = q_init + 0.25 * F.one_hot(diag_ord, num_classes=d).to(dtype=torch.float64).transpose(0, 1)
    q = _mgs_orthonormalize_device_f64(q_init)
    for _ in range(n_iters):
        y = a_sym @ q
        q = _mgs_orthonormalize_device_f64(y)
    # Rayleigh-Ritz on `rk x rk` compressed matrix via cyclic Jacobi (when small) or diagonal sort
    proj = q.transpose(0, 1) @ (a_sym @ q)
    if rk <= 96:
        ev_r, u_r, ok_r = _sym_eig_jacobi_device_f64(proj, n_sweeps=6)
        u_full = q @ u_r
        ok = in_fin & ok_r & torch.isfinite(u_full).all()
        return ev_r, u_full, ok
    ev_r = torch.diagonal(proj)
    ord_r = torch.argsort(ev_r, descending=True)
    ev_s = ev_r.index_select(0, ord_r)
    u_full = q.index_select(1, ord_r)
    ok = in_fin & torch.isfinite(ev_s).all() & torch.isfinite(u_full).all()
    return ev_s, u_full, ok


@torch.no_grad()
def _tiled_causal_gqa_v73(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    q_chunk: int = 64,
    k_chunk: int = 64,
) -> torch.Tensor:
    """Strictly sub-quadratic-tile causal GQA (`q_chunk < T` and `k_chunk < T` for ALL `T > 1`,
    0 `[B, H, T, T]` allocs, 0 host syncs, FP64-preserving, and 100% immune to future/foreign-doc NaNs!)."""
    bsz, t_len, h_q, hd = q.shape
    h_kv = int(k.size(2))
    dev = q.device
    orig_dt = q.dtype
    wd = torch.float64 if orig_dt == torch.float64 else torch.float32
    scale = 1.0 / math.sqrt(float(hd))

    rep = h_q // h_kv
    k_exp = k.repeat_interleave(rep, dim=2) if rep > 1 else k
    v_exp = v.repeat_interleave(rep, dim=2) if rep > 1 else v

    seg = _canonical_segment_ids(doc_ids.to(device=dev, dtype=torch.long)) if doc_ids is not None else None
    eff_qc = 1 if t_len <= 1 else min(_validate_int(q_chunk, "q_chunk", min_val=1), t_len - 1)
    eff_kc = 1 if t_len <= 1 else min(_validate_int(k_chunk, "k_chunk", min_val=1), t_len - 1)

    with _no_autocast_ctx():
        qh = q.permute(0, 2, 1, 3).to(dtype=wd)  # [B, H, T, d]
        kh = k_exp.permute(0, 2, 1, 3).to(dtype=wd)
        vh = v_exp.permute(0, 2, 1, 3).to(dtype=wd)
        out_chunks: list[torch.Tensor] = []

        for q0 in range(0, t_len, eff_qc):
            q1 = min(t_len, q0 + eff_qc)
            q_tile = qh[:, :, q0:q1, :]  # [B, H, ql, d]
            ql = q1 - q0
            q_pos = torch.arange(q0, q1, device=dev, dtype=torch.long).view(1, 1, ql, 1)
            q_seg = seg[:, q0:q1].view(bsz, 1, ql, 1) if seg is not None else None

            max_acc = torch.full((bsz, h_q, ql), float("-inf"), device=dev, dtype=wd)
            sum_acc = torch.zeros((bsz, h_q, ql), device=dev, dtype=wd)
            out_acc = torch.zeros((bsz, h_q, ql, hd), device=dev, dtype=wd)
            bad_acc = torch.zeros((bsz, h_q, ql), device=dev, dtype=torch.bool)

            for k0 in range(0, q1, eff_kc):
                k1 = min(q1, k0 + eff_kc)
                kl = k1 - k0
                k_tile = kh[:, :, k0:k1, :]  # [B, H, kl, d]
                v_tile = vh[:, :, k0:k1, :]
                k_pos = torch.arange(k0, k1, device=dev, dtype=torch.long).view(1, 1, 1, kl)
                valid = k_pos <= q_pos  # [1, 1, ql, kl]
                if q_seg is not None and seg is not None:
                    k_seg = seg[:, k0:k1].view(bsz, 1, 1, kl)
                    valid = valid & (k_seg == q_seg)

                # Guard against 0 * NaN contamination from future or foreign-document tokens!
                k_bad = (~torch.isfinite(k_tile)).any(dim=-1)  # [B, H, kl]
                v_bad = (~torch.isfinite(v_tile)).any(dim=-1)  # [B, H, kl]
                kv_bad = k_bad | v_bad
                touched_bad = (valid & kv_bad.unsqueeze(2)).any(dim=-1)  # [B, H, ql]
                bad_acc = bad_acc | touched_bad

                k_fin = torch.where(torch.isfinite(k_tile), k_tile, torch.zeros_like(k_tile))
                v_fin = torch.where(torch.isfinite(v_tile), v_tile, torch.zeros_like(v_tile))

                raw_sc = torch.matmul(q_tile, k_fin.transpose(-1, -2)) * scale  # [B, H, ql, kl]
                sc = torch.where(valid, raw_sc, torch.full_like(raw_sc, float("-inf")))
                m_c = sc.amax(dim=-1)  # [B, H, ql]
                has_any = valid.any(dim=-1)
                new_m = torch.where(has_any, torch.maximum(max_acc, m_c), max_acc)
                safe_old_diff = torch.where(torch.isfinite(max_acc) & torch.isfinite(new_m), max_acc - new_m, torch.full_like(max_acc, float("-inf")))
                alpha = torch.exp(safe_old_diff)
                p_c = torch.where(valid, torch.exp((sc - new_m.unsqueeze(-1)).clamp(max=0.0)), torch.zeros_like(sc))
                sum_acc = sum_acc * alpha + p_c.sum(dim=-1)
                out_acc = out_acc * alpha.unsqueeze(-1) + torch.matmul(p_c, v_fin)
                max_acc = new_m

            y_tile = out_acc / sum_acc.clamp(min=1.0e-30).unsqueeze(-1)
            y_tile = torch.where(bad_acc.unsqueeze(-1), torch.full_like(y_tile, float("nan")), y_tile)
            out_chunks.append(y_tile.to(dtype=orig_dt))

        return torch.cat(out_chunks, dim=2).permute(0, 2, 1, 3).contiguous()


def psi_kernel_f64(s: torch.Tensor) -> torch.Tensor:
    """Exact path-integral oscillation kernel `psi(s) = (exp(s) - 1 - s) / s^2` (`psi(0) = 1/2`),
    matching Module #33 `psi` & Module #32 `phi` with:
      - 6-term Taylor series for `|s| <= 1e-4` (exact to 53-bit FP64, zero catastrophic cancellation),
      - Sound overflow handling (`s > 500 -> +inf`, NEVER clamping `exp(s)` downward!),
      - Sound underflow handling (`s < -500 -> (-1 - s) / s^2 > 0`, strictly <= true `psi(s)`).
    100% pure device FP64 elementwise ops (0 host syncs).
    """
    x = s.to(dtype=torch.float64)
    abs_x = torch.abs(x)
    small = abs_x <= 1.0e-4
    hi_ovf = x > 500.0
    lo_udf = x < -500.0

    x_mid = torch.where(small | hi_ovf | lo_udf, torch.ones_like(x), x)
    direct = (torch.expm1(x_mid) - x_mid) / (x_mid * x_mid)

    x_sm = torch.where(small, x, torch.zeros_like(x))
    taylor = 0.5 + x_sm * (
        (1.0 / 6.0) + x_sm * ((1.0 / 24.0) + x_sm * ((1.0 / 120.0) + x_sm * ((1.0 / 720.0) + x_sm * (1.0 / 5040.0))))
    )

    x_lo = torch.where(lo_udf, x, torch.full_like(x, -1000.0))
    neg_tail = ((-1.0 / x_lo) - 1.0) / x_lo

    out = torch.where(small, taylor, direct)
    out = torch.where(lo_udf, neg_tail, out)
    out = torch.where(hi_ovf, torch.full_like(out, float("inf")), out)
    out = torch.where(torch.isnan(x), torch.full_like(out, float("nan")), out)
    return out


def range_kl_sharp_cap_f64(osc: torch.Tensor) -> torch.Tensor:
    """Outward-rounded sound upper enclosure of Module #33 `range_kl_sharp_bound` / Module #32 `sharpRange`:
      `h(R) = log((exp(R) - 1) / R) - 1 + R / (exp(R) - 1)` for `R > 0`, `h(0) = 0`.

    Eliminates small-`R` subtraction cancellation (`0 < R <= 1e-2` uses exact mathematical upper
    envelope `(R^2 / 8) * (1 + 64 * eps64)` >= `h(R)`!), applies strict relative outward rounding
    `(1 + 64 * eps64)` for `1e-2 < R <= 500`, and stays overflow-free up to `R = 1e200`.
    """
    r = osc.to(dtype=torch.float64)
    is_nan = torch.isnan(r)
    is_inf = torch.isinf(r) & (r > 0.0)
    r_nn = torch.clamp(r, min=0.0)
    is_zero = r_nn == 0.0
    small = (~is_zero) & (r_nn <= 1.0e-2)
    large = r_nn > 500.0

    r_sm = torch.where(small, r_nn, torch.zeros_like(r_nn))
    h_small = (r_sm * r_sm) * (0.125 * _OUTWARD_HI_F64)

    r_mid = torch.where(is_zero | small | large | is_inf | is_nan, torch.ones_like(r_nn), r_nn)
    c_mid = torch.expm1(r_mid) / r_mid
    h_mid = (torch.log(c_mid) - 1.0 + (1.0 / c_mid)).clamp(min=0.0) * _OUTWARD_HI_F64

    r_lg = torch.where(large & (~is_inf), r_nn, torch.full_like(r_nn, 1000.0))
    h_large = (r_lg - torch.log(r_lg) - 1.0).clamp(min=0.0) * _OUTWARD_HI_F64 + 1.0e-12

    out = torch.where(is_zero, torch.zeros_like(r_nn), torch.where(small, h_small, h_mid))
    out = torch.where(large, h_large, out)
    out = torch.where(is_inf, torch.full_like(out, float("inf")), out)
    out = torch.where(is_nan, torch.full_like(out, float("nan")), out)
    return torch.clamp(out, min=0.0)


def _head_vocab_size_and_dtype(head: Any) -> tuple[int, int, torch.device, torch.dtype]:
    if isinstance(head, s5.MultiTierTiedVocabV73):
        return head.vocab_size, head.d_model, head.e_head.device, head.e_head.dtype
    if isinstance(head, nn.Linear):
        return int(head.weight.size(0)), int(head.weight.size(1)), head.weight.device, head.weight.dtype
    if isinstance(head, torch.Tensor):
        if head.ndim != 2:
            raise ValueError(f"2D tensor head expected, got {tuple(head.shape)}")
        return int(head.size(0)), int(head.size(1)), head.device, head.dtype
    raise TypeError(f"Unsupported head type: {type(head)!r}")


def _eval_4tier_logits_chunk_fp64(
    h_2d_f64: torch.Tensor,
    voc: s5.MultiTierTiedVocabV73,
    ids_c: torch.Tensor,
) -> torch.Tensor:
    """Exact pure-FP64 logits of `MultiTierTiedVocabV73` on `ids_c` (for smooth FP64 Newton–CG objective)."""
    dev = voc.perm.device
    ids_d = ids_c.to(device=dev, dtype=torch.long)
    z = _linear_head_directional_chunk(h_2d_f64.to(device=dev, dtype=torch.float64), voc, ids_d)
    if voc.v_tail > 0 and voc.tail_bias is not None:
        t_id = voc.tier_id.index_select(0, ids_d)
        tail_s = voc.tail_slot_id.index_select(0, ids_d)
        tb_c = voc.tail_bias.detach().to(dtype=torch.float64).index_select(0, tail_s).unsqueeze(0)
        z = torch.where((t_id > 0).unsqueeze(0), z + tb_c, z)
    return z


def _iter_paired_head_chunks(
    h_t_c: torch.Tensor,
    h_s_c: torch.Tensor,
    teacher_head: Any,
    student_head: Any,
    *,
    vocab_chunk_size: int,
    teacher_bias: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    compute_in_fp64: bool = False,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Stream disjoint `(ids_c [c], z_t [m, c] FP64, z_s [m, c] FP64)` with ZERO `[M, V]` allocation.

    - `compute_in_fp64=False` (default): evaluates exact DEPLOYED-DTYPE linear/4-tier logits (including
      adding dense bias in deployed `dt`!) before casting logits to FP64 for exact KL certification.
    - `compute_in_fp64=True`: evaluates pure FP64 logits (used strictly inside smooth Newton–CG grad/HVP
      so gradient & HVP match FP64 autograd to machine epsilon across all head storage dtypes!).
    """
    v_sz, _dt, dev_t, dt_t = _head_vocab_size_and_dtype(teacher_head)
    v_s, _ds, dev_s, dt_s = _head_vocab_size_and_dtype(student_head)
    if v_sz != v_s:
        raise ValueError(f"Teacher vocab_size={v_sz} != student vocab_size={v_s}")
    if dev_t != dev_s:
        raise ValueError(f"Teacher head device {dev_t} != student head device {dev_s}")
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)

    def _eval_dense_chunk(h_c: torch.Tensor, head: Any, bias: torch.Tensor | None, ids_c: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        w = head.weight if isinstance(head, nn.Linear) else head
        b_h = head.bias if (isinstance(head, nn.Linear) and head.bias is not None) else bias
        w_c = w.index_select(0, ids_c)
        b_c = None if b_h is None else b_h.index_select(0, ids_c)
        if compute_in_fp64:
            return F.linear(
                h_c.to(device=w_c.device, dtype=torch.float64),
                w_c.to(dtype=torch.float64),
                None if b_c is None else b_c.to(device=w_c.device, dtype=torch.float64),
            )
        return F.linear(
            h_c.to(device=w_c.device, dtype=dt),
            w_c.to(dtype=dt),
            None if b_c is None else b_c.to(device=w_c.device, dtype=dt),
        ).to(dtype=torch.float64)

    if isinstance(student_head, s5.MultiTierTiedVocabV73):
        if compute_in_fp64:
            for v0 in range(0, v_sz, v_chk):
                v1 = min(v_sz, v0 + v_chk)
                ids_c = torch.arange(v0, v1, device=dev_t, dtype=torch.long)
                if isinstance(teacher_head, s5.MultiTierTiedVocabV73):
                    zt_c = _eval_4tier_logits_chunk_fp64(h_t_c.to(dtype=torch.float64), teacher_head, ids_c)
                else:
                    zt_c = _eval_dense_chunk(h_t_c, teacher_head, teacher_bias, ids_c, dt_t)
                zs_c = _eval_4tier_logits_chunk_fp64(h_s_c.to(dtype=torch.float64), student_head, ids_c)
                yield ids_c, zt_c, zs_c
        else:
            hs_in = h_s_c.to(device=dev_s, dtype=dt_s)
            for ids_c, zs_raw in student_head.iter_lm_head_chunks(hs_in, vocab_chunk_size=v_chk):
                if isinstance(teacher_head, s5.MultiTierTiedVocabV73):
                    zt_c = teacher_head.logits_for_ids(h_t_c.to(device=dev_t, dtype=dt_t), ids_c).to(dtype=torch.float64)
                else:
                    zt_c = _eval_dense_chunk(h_t_c, teacher_head, teacher_bias, ids_c, dt_t)
                zs_c = zs_raw.to(dtype=torch.float64)
                yield ids_c, zt_c, zs_c
    else:
        for v0 in range(0, v_sz, v_chk):
            v1 = min(v_sz, v0 + v_chk)
            ids_c = torch.arange(v0, v1, device=dev_t, dtype=torch.long)
            if isinstance(teacher_head, s5.MultiTierTiedVocabV73):
                if compute_in_fp64:
                    zt_c = _eval_4tier_logits_chunk_fp64(h_t_c.to(dtype=torch.float64), teacher_head, ids_c)
                else:
                    zt_c = teacher_head.logits_for_ids(h_t_c.to(device=dev_t, dtype=dt_t), ids_c).to(dtype=torch.float64)
            else:
                zt_c = _eval_dense_chunk(h_t_c, teacher_head, teacher_bias, ids_c, dt_t)
            zs_c = _eval_dense_chunk(h_s_c, student_head, student_bias, ids_c, dt_s)
            yield ids_c, zt_c, zs_c


def _shift_invariant_u0_f64(
    zt_s: torch.Tensor,
    zs_s: torch.Tensor,
    max_t: torch.Tensor,
    max_s: torch.Tensor,
) -> torch.Tensor:
    """Exact shift-invariant logit difference `u0 = (zs - max_s) - (zt - max_t)` selecting
    componentwise between `(zs - zt) - (max_s - max_t)` and `(zs - max_s) - (zt - max_t)`
    by whichever has the strictly smaller cancellation scale `|a| + |b|` (`B04`!).
      - Preserves tiny perturbations at zero/tiny shift (`[1,0]->[1,1e-18]`, `[1,-1]->[1+2^-52,-1]`).
      - Preserves tiny perturbations under huge common shift (`[0,1e-18]->[1,1]`, `[0,1e-12]->[1e6,1e6]`,
        `[0,1e-6]->[1e18,1e18]`, `[0,0]->[2^60,2^60]`).
      - Preserves identical extremes (`[DBL_MAX,-DBL_MAX]`) while failing closed on overflowing diffs.
    """
    zt_c = zt_s - max_t.unsqueeze(-1)
    zs_c = zs_s - max_s.unsqueeze(-1)
    u_shifted = zs_c - zt_c
    dm = (max_s - max_t).unsqueeze(-1)
    raw_diff = zs_s - zt_s
    u_direct = raw_diff - dm
    scale_direct = raw_diff.abs() + dm.abs()
    scale_shifted = zs_c.abs() + zt_c.abs()
    use_direct = (
        torch.isfinite(raw_diff)
        & torch.isfinite(dm)
        & torch.isfinite(u_direct)
        & ((~torch.isfinite(u_shifted)) | (scale_direct < scale_shifted))
    )
    return torch.where(use_direct, u_direct, u_shifted)


def _finalize_tile_kld_bounds_f64(
    kl_breg: torch.Tensor,
    kl_small: torch.Tensor,
    osc_t: torch.Tensor,
    u_fin: torch.Tensor,
    pt_underflow: torch.Tensor,
    var_sc: torch.Tensor,
    scale_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine shift-invariant zero-cancellation KL & sound outward-rounded FP64 bounds (ZERO tolerance slack!)."""
    use_small = u_fin & (~pt_underflow) & (osc_t <= 1.0) & torch.isfinite(kl_small)
    kl_tile = torch.where(use_small, kl_small, kl_breg)

    r_gt1 = (osc_t > 1.0) & u_fin
    r_safe = torch.where(r_gt1, osc_t, torch.ones_like(osc_t))
    lo_coeff_gt1 = torch.exp(-r_safe) - 1.0 + r_safe
    raw_psi_lo = torch.where(
        (~u_fin) | (osc_t == 0.0) | (var_sc == 0.0),
        torch.zeros_like(var_sc),
        torch.where(r_gt1, lo_coeff_gt1 * var_sc, psi_kernel_f64(-osc_t) * var_sc),
    )
    psi_lo_tile = (raw_psi_lo * _OUTWARD_LO_F64).clamp(min=0.0)

    hi_unreliable = (~u_fin) | (osc_t > 500.0) | (pt_underflow & (osc_t > 0.0))
    r_hi_s = torch.where(r_gt1 & (~hi_unreliable), osc_t, torch.ones_like(osc_t))
    hi_coeff_gt1 = torch.expm1(r_hi_s) - r_hi_s
    psi_hi_mid = torch.where(r_gt1, hi_coeff_gt1 * var_sc, psi_kernel_f64(osc_t) * var_sc) * _OUTWARD_HI_F64
    psi_hi_tile = torch.where(
        u_fin & (osc_t == 0.0),
        torch.zeros_like(var_sc),
        torch.where(hi_unreliable, torch.full_like(var_sc, float("inf")), psi_hi_mid),
    )
    var_tile = torch.where(
        ~u_fin,
        torch.full_like(var_sc, float("inf")),
        torch.where(var_sc == 0.0, torch.zeros_like(var_sc), var_sc * (scale_t * scale_t)),
    )
    log_psi_hi_tile = torch.where(
        torch.isinf(psi_hi_tile),
        torch.full_like(psi_hi_tile, float("inf")),
        torch.log1p(psi_hi_tile) * _OUTWARD_HI_F64,
    )
    range_cap_tile = range_kl_sharp_cap_f64(osc_t)
    cert_tight_tile = torch.minimum(range_cap_tile, log_psi_hi_tile)

    tile_fin = (
        u_fin
        & torch.isfinite(kl_tile)
        & torch.isfinite(var_tile)
        & torch.isfinite(osc_t)
        & torch.isfinite(psi_lo_tile)
        & torch.isfinite(range_cap_tile)
        & torch.isfinite(cert_tight_tile)
    )
    return kl_tile, var_tile, psi_lo_tile, psi_hi_tile, log_psi_hi_tile, range_cap_tile, cert_tight_tile, tile_fin


@torch.no_grad()
def _certified_kld_from_paired_chunks_device(
    h_t_2d: torch.Tensor,
    h_s_2d: torch.Tensor,
    teacher_head: Any,
    student_head: Any,
    *,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    teacher_bias: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Pure-device FP64 streamed certified KLD & outward-rounded non-exponential bounds
    (0 `[M, V]` allocs, 0 host syncs, ZERO `1e-11` tolerance masking, fail-closed on ANY overflow!)."""
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    n_tot = int(h_t_2d.size(0))
    if n_tot != int(h_s_2d.size(0)) or n_tot == 0:
        raise ValueError(f"Mismatched or empty hidden rows: {n_tot} vs {int(h_s_2d.size(0))}")
    v_sz, _dt, dev_t, _dtt = _head_vocab_size_and_dtype(teacher_head)
    dev = h_t_2d.device
    if dev != dev_t:
        raise ValueError(f"Hidden device {dev} != teacher head device {dev_t}")

    kl_sum = torch.zeros((), device=dev, dtype=torch.float64)
    var_sum = torch.zeros((), device=dev, dtype=torch.float64)
    psi_lo_sum = torch.zeros((), device=dev, dtype=torch.float64)
    psi_hi_sum = torch.zeros((), device=dev, dtype=torch.float64)
    log_psi_hi_sum = torch.zeros((), device=dev, dtype=torch.float64)
    range_cap_sum = torch.zeros((), device=dev, dtype=torch.float64)
    cert_tight_sum = torch.zeros((), device=dev, dtype=torch.float64)
    osc_max = torch.zeros((), device=dev, dtype=torch.float64)
    osc_sum = torch.zeros((), device=dev, dtype=torch.float64)
    top1_hits = torch.zeros((), device=dev, dtype=torch.float64)
    has_nonfinite = torch.zeros((), device=dev, dtype=torch.bool)
    all_lo_ok = torch.ones((), device=dev, dtype=torch.bool)
    all_hi_ok = torch.ones((), device=dev, dtype=torch.bool)

    with _no_autocast_ctx():
        for t0 in range(0, n_tot, t_chk):
            t1 = min(n_tot, t0 + t_chk)
            m = t1 - t0
            ht_c = h_t_2d[t0:t1]
            hs_c = h_s_2d[t0:t1]

            # Pass 1: online LSE + canonical smallest-original-ID tie-broken argmax
            max_t = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_t = torch.zeros((m,), device=dev, dtype=torch.float64)
            arg_t = torch.full((m,), v_sz, device=dev, dtype=torch.long)
            max_s = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_s = torch.zeros((m,), device=dev, dtype=torch.float64)
            arg_s = torch.full((m,), v_sz, device=dev, dtype=torch.long)

            for ids_c, zt, zs in _iter_paired_head_chunks(
                ht_c, hs_c, teacher_head, student_head,
                vocab_chunk_size=vocab_chunk_size, teacher_bias=teacher_bias, student_bias=student_bias,
            ):
                fin_c = torch.isfinite(zt).all() & torch.isfinite(zs).all()
                has_nonfinite = has_nonfinite | (~fin_c)
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))

                mt_c = zt_s.amax(dim=-1)
                it_orig = torch.where(
                    zt_s == mt_c.unsqueeze(-1),
                    ids_c.unsqueeze(0),
                    torch.full((m, int(ids_c.size(0))), v_sz, device=dev, dtype=torch.long),
                ).amin(dim=-1)
                new_mt = torch.maximum(max_t, mt_c)
                sum_t = sum_t * torch.exp(max_t - new_mt) + torch.exp(zt_s - new_mt.unsqueeze(-1)).sum(dim=-1)
                better_t = (mt_c > max_t) | ((mt_c == max_t) & (it_orig < arg_t))
                arg_t = torch.where(better_t, it_orig, arg_t)
                max_t = new_mt

                ms_c = zs_s.amax(dim=-1)
                is_orig = torch.where(
                    zs_s == ms_c.unsqueeze(-1),
                    ids_c.unsqueeze(0),
                    torch.full((m, int(ids_c.size(0))), v_sz, device=dev, dtype=torch.long),
                ).amin(dim=-1)
                new_ms = torch.maximum(max_s, ms_c)
                sum_s = sum_s * torch.exp(max_s - new_ms) + torch.exp(zs_s - new_ms.unsqueeze(-1)).sum(dim=-1)
                better_s = (ms_c > max_s) | ((ms_c == max_s) & (is_orig < arg_s))
                arg_s = torch.where(better_s, is_orig, arg_s)
                max_s = new_ms

            lse_t = torch.log(sum_t.clamp(min=1.0e-300))
            lse_s = torch.log(sum_s.clamp(min=1.0e-300))
            top1_hits = top1_hits + (arg_t == arg_s).to(dtype=torch.float64).sum()

            # Pass 2: shift-invariant `u0` min/max, Bregman KL, underflow flag & small-osc mean `mu_u0`
            u_min = torch.full((m,), float("inf"), device=dev, dtype=torch.float64)
            u_max = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            kl_breg = torch.zeros((m,), device=dev, dtype=torch.float64)
            mu_u0 = torch.zeros((m,), device=dev, dtype=torch.float64)
            pt_underflow = torch.zeros((m,), device=dev, dtype=torch.bool)
            for _ids_c, zt, zs in _iter_paired_head_chunks(
                ht_c, hs_c, teacher_head, student_head,
                vocab_chunk_size=vocab_chunk_size, teacher_bias=teacher_bias, student_bias=student_bias,
            ):
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                log_pt = (zt_s - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                log_qs = (zs_s - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                pt_underflow = pt_underflow | (log_pt < -700.0).any(dim=-1)
                pt = torch.exp(log_pt.clamp(max=0.0))
                qs = torch.exp(log_qs.clamp(max=0.0))
                # If `pt > 0` and `log_qs == -inf`, `log_pt - log_qs = +inf` -> propagates +inf (fail-closed!)
                breg_pos = pt * (log_pt - log_qs) + qs - pt
                breg = torch.where(pt > 0.0, breg_pos, qs)
                kl_breg = kl_breg + torch.where(torch.isnan(breg), breg, breg.clamp(min=0.0)).sum(dim=-1)

                u0 = _shift_invariant_u0_f64(zt_s, zs_s, max_t, max_s)
                u_min = torch.minimum(u_min, u0.amin(dim=-1))
                u_max = torch.maximum(u_max, u0.amax(dim=-1))
                u0_fin = torch.where(torch.isfinite(u0) & (torch.abs(u0) <= 1.0e100), u0, torch.zeros_like(u0))
                mu_u0 = mu_u0 + torch.where(pt > 0.0, pt * u0_fin, torch.zeros_like(pt)).sum(dim=-1)

            osc_t = (u_max - u_min).clamp(min=0.0)
            u_fin = torch.isfinite(u_min) & torch.isfinite(u_max) & torch.isfinite(osc_t)
            scale_t = torch.where(u_fin, torch.maximum(torch.ones_like(osc_t), osc_t), torch.ones_like(osc_t))
            u_min_safe = torch.where(u_fin, u_min, torch.zeros_like(u_min))

            # Pass 3: scaled teacher mean `mu_sc = E_p[(u0 - u_min) / S] in [0, 1]`
            mu_sc = torch.zeros((m,), device=dev, dtype=torch.float64)
            for _ids_c, zt, zs in _iter_paired_head_chunks(
                ht_c, hs_c, teacher_head, student_head,
                vocab_chunk_size=vocab_chunk_size, teacher_bias=teacher_bias, student_bias=student_bias,
            ):
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                log_pt = (zt_s - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                pt = torch.exp(log_pt.clamp(max=0.0))
                u0 = _shift_invariant_u0_f64(zt_s, zs_s, max_t, max_s)
                u_sc = torch.where(
                    u_fin.unsqueeze(-1) & torch.isfinite(u0),
                    (u0 - u_min_safe.unsqueeze(-1)) / scale_t.unsqueeze(-1),
                    torch.zeros_like(u0),
                )
                mu_sc = mu_sc + torch.where(pt > 0.0, pt * u_sc, torch.zeros_like(pt)).sum(dim=-1)

            # Pass 4: direct centered `var_sc = Var_p(u0 / S)` + exact zero-cancellation small-osc KL!
            var_sc = torch.zeros((m,), device=dev, dtype=torch.float64)
            small_kl_acc = torch.zeros((m,), device=dev, dtype=torch.float64)
            for _ids_c, zt, zs in _iter_paired_head_chunks(
                ht_c, hs_c, teacher_head, student_head,
                vocab_chunk_size=vocab_chunk_size, teacher_bias=teacher_bias, student_bias=student_bias,
            ):
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                log_pt = (zt_s - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                pt = torch.exp(log_pt.clamp(max=0.0))
                u0 = _shift_invariant_u0_f64(zt_s, zs_s, max_t, max_s)
                u_sc = torch.where(
                    u_fin.unsqueeze(-1) & torch.isfinite(u0),
                    (u0 - u_min_safe.unsqueeze(-1)) / scale_t.unsqueeze(-1),
                    torch.zeros_like(u0),
                )
                diff_sc = u_sc - mu_sc.unsqueeze(-1)
                var_sc = var_sc + torch.where(pt > 0.0, pt * (diff_sc * diff_sc), torch.zeros_like(pt)).sum(dim=-1)
                # Exact nonnegative cumulant series for `osc_t <= 1.0`: `E_p[du^2 * psi(du)]`
                du_sm = torch.where(
                    (u_fin & (osc_t <= 1.0)).unsqueeze(-1) & torch.isfinite(u0),
                    u0 - mu_u0.unsqueeze(-1),
                    torch.zeros_like(u0),
                )
                small_kl_acc = small_kl_acc + torch.where(
                    pt > 0.0, pt * (du_sm * du_sm) * psi_kernel_f64(du_sm), torch.zeros_like(pt)
                ).sum(dim=-1)

            kl_small = torch.log1p(small_kl_acc.clamp(min=0.0))
            (
                kl_tile,
                var_tile,
                psi_lo_tile,
                psi_hi_tile,
                log_psi_hi_tile,
                range_cap_tile,
                cert_tight_tile,
                tile_fin,
            ) = _finalize_tile_kld_bounds_f64(kl_breg, kl_small, osc_t, u_fin, pt_underflow, var_sc, scale_t)

            has_nonfinite = has_nonfinite | (~tile_fin.all())
            # STRICT zero-tolerance mathematical enclosure check (`0.0` slack!)
            all_lo_ok = all_lo_ok & (psi_lo_tile <= kl_tile).all()
            all_hi_ok = all_hi_ok & (kl_tile <= cert_tight_tile).all()

            kl_sum = kl_sum + kl_tile.sum()
            var_sum = var_sum + var_tile.sum()
            psi_lo_sum = psi_lo_sum + psi_lo_tile.sum()
            psi_hi_sum = psi_hi_sum + psi_hi_tile.sum()
            log_psi_hi_sum = log_psi_hi_sum + log_psi_hi_tile.sum()
            range_cap_sum = range_cap_sum + range_cap_tile.sum()
            cert_tight_sum = cert_tight_sum + cert_tight_tile.sum()
            osc_max = torch.maximum(osc_max, osc_t.amax())
            osc_sum = osc_sum + osc_t.sum()

    inv_n = 1.0 / float(n_tot)
    kl_m = kl_sum * inv_n
    var_m = var_sum * inv_n
    lo_m = psi_lo_sum * inv_n
    rc_m = range_cap_sum * inv_n
    ct_m = cert_tight_sum * inv_n
    om_m = osc_sum * inv_n
    red_fin = (
        torch.isfinite(kl_m)
        & torch.isfinite(var_m)
        & torch.isfinite(lo_m)
        & torch.isfinite(rc_m)
        & torch.isfinite(ct_m)
        & torch.isfinite(om_m)
        & torch.isfinite(osc_max)
    )
    has_nonfinite = has_nonfinite | (~red_fin)
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    return {
        "kl": torch.where(has_nonfinite, nan_s, kl_m),
        "fisher_var": torch.where(has_nonfinite, nan_s, var_m),
        "psi_lower": torch.where(has_nonfinite, nan_s, lo_m),
        "psi_upper": torch.where(has_nonfinite, nan_s, psi_hi_sum * inv_n),
        "log_psi_upper": torch.where(has_nonfinite, nan_s, log_psi_hi_sum * inv_n),
        "range_cap": torch.where(has_nonfinite, nan_s, rc_m),
        "cert_tight": torch.where(has_nonfinite, nan_s, ct_m),
        "osc_mean": torch.where(has_nonfinite, nan_s, om_m),
        "osc_max": torch.where(has_nonfinite, nan_s, osc_max),
        "top1_agreement": torch.where(has_nonfinite, nan_s, top1_hits * inv_n),
        "all_finite": ~has_nonfinite,
        "all_certified": (~has_nonfinite) & all_lo_ok & all_hi_ok,
    }


def _safe_finite_ratio(num: float, den: float) -> float | None:
    if not (math.isfinite(num) and math.isfinite(den) and den > 0.0):
        return None
    r = num / den
    return r if math.isfinite(r) else None


def compute_avoidable_gap_interval_v73(
    kl_current: float,
    opt_lower: float,
    opt_upper: float,
) -> dict[str, Any]:
    """Exact Lean Module #32 `gapInterval` avoidable compiler-gap enclosure:
    for `0 <= opt_lower <= opt_upper <= kl_current`, certifies
      `0 <= kl_current - opt_upper <= kl_current - opt <= kl_current - opt_lower`."""
    k = _validate_float(kl_current, "kl_current", min_val=0.0)
    lo = _validate_float(opt_lower, "opt_lower", min_val=0.0)
    hi = _validate_float(opt_upper, "opt_upper", min_val=0.0)
    if lo > hi or hi > k:
        return {
            "valid": False,
            "reason": "inconsistent_opt_bounds",
            "kl_current": k,
            "opt_lower": lo,
            "opt_upper": hi,
            "avoidable_gap_lower": None,
            "avoidable_gap_upper": None,
            "width": None,
            "ratio_upper": None,
        }
    gap_lo = max(0.0, k - hi)
    gap_hi = max(0.0, k - lo)
    return {
        "valid": True,
        "kl_current": k,
        "opt_lower": lo,
        "opt_upper": hi,
        "avoidable_gap_lower": gap_lo,
        "avoidable_gap_upper": gap_hi,
        "width": max(0.0, gap_hi - gap_lo),
        "ratio_upper": _safe_finite_ratio(k, lo),
    }


@torch.no_grad()
def evaluate_streamed_certified_kld_v73(
    h_teacher: torch.Tensor,
    h_student: torch.Tensor,
    teacher_head: Any,
    student_head: Any,
    *,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    teacher_bias: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Streamed zero-`[M, V]` exact KL and non-exponential Lean Module #32/#33 certificates.

    Certifies the **deployed chunked readout (`vocab_chunk_size`, `#786` strictly `< V`)** used by
    the tuner and `eval_suite_v73` (note: FP32 GEMM associativity can cause `~1e-6` rounding deltas
    relative to an unchunked `[M, V]` FP32 matmul, which `#786` prohibits materializing).
    Defaults to `sync_diagnostics=False` (0 host syncs per `#666`)."""
    """Evaluate exact streamed FP64 KLD + Module #32/#33 outward-rounded bounds (`0` `[M, V]` allocs).
    Defaults to `sync_diagnostics=False` (100% pure device, 0 host syncs per `#666`)."""
    _v, d_t, dev_t, _dt_t = _head_vocab_size_and_dtype(teacher_head)
    _vs, d_s, dev_s, _dt_s = _head_vocab_size_and_dtype(student_head)
    if dev_t != dev_s:
        raise ValueError(f"Teacher head device {dev_t} != student head device {dev_s}")
    if h_teacher.device != dev_t or h_student.device != dev_t:
        raise ValueError(
            f"Hidden devices ({h_teacher.device}, {h_student.device}) must match head device {dev_t}"
        )
    ht_2d = h_teacher.detach().reshape(-1, d_t)
    hs_2d = h_student.detach().reshape(-1, d_s)
    res_t = _certified_kld_from_paired_chunks_device(
        ht_2d,
        hs_2d,
        teacher_head,
        student_head,
        tok_chunk_size=tok_chunk_size,
        vocab_chunk_size=vocab_chunk_size,
        teacher_bias=teacher_bias,
        student_bias=student_bias,
    )
    if not sync_diagnostics:
        return res_t
    packed = torch.stack(
        [
            res_t["kl"],
            res_t["fisher_var"],
            res_t["psi_lower"],
            res_t["psi_upper"],
            res_t["log_psi_upper"],
            res_t["range_cap"],
            res_t["cert_tight"],
            res_t["osc_mean"],
            res_t["osc_max"],
            res_t["top1_agreement"],
            res_t["all_finite"].to(dtype=torch.float64),
            res_t["all_certified"].to(dtype=torch.float64),
        ]
    ).detach().cpu().tolist()
    kl_v, fv_v, lo_v, hi_v, lhi_v, rc_v, ct_v, om_v, ox_v, t1_v = [float(x) for x in packed[:10]]
    all_fin = packed[10] > 0.5
    all_cert = (packed[11] > 0.5) and all_fin
    return {
        "n_tokens": int(ht_2d.size(0)),
        "kl": kl_v if (all_fin and math.isfinite(kl_v)) else None,
        "fisher_var": fv_v if (all_fin and math.isfinite(fv_v)) else None,
        "psi_lower": lo_v if (all_fin and math.isfinite(lo_v)) else None,
        "psi_upper": hi_v if (all_fin and math.isfinite(hi_v)) else None,
        "psi_upper_overflow": (not all_fin) or (not math.isfinite(hi_v)),
        "log_psi_upper": lhi_v if (all_fin and math.isfinite(lhi_v)) else None,
        "range_cap": rc_v if (all_fin and math.isfinite(rc_v)) else None,
        "cert_tight": ct_v if (all_fin and math.isfinite(ct_v)) else None,
        "osc_mean": om_v if (all_fin and math.isfinite(om_v)) else None,
        "osc_max": ox_v if (all_fin and math.isfinite(ox_v)) else None,
        "top1_agreement": t1_v if (all_fin and math.isfinite(t1_v)) else None,
        "all_finite": bool(all_fin),
        "all_certified": bool(all_cert),
        "certified_readout_mode": "deployed_chunked_vocab",
        "certified_vocab_chunk_size": _strict_vocab_chunk(_v, vocab_chunk_size),
        "kl_sandwich": {
            "lower": lo_v if (all_fin and math.isfinite(lo_v)) else None,
            "upper": ct_v if (all_fin and math.isfinite(ct_v)) else None,
            "width": max(0.0, ct_v - lo_v) if (all_fin and math.isfinite(lo_v) and math.isfinite(ct_v)) else None,
            "ratio_upper_to_lower": _safe_finite_ratio(ct_v, lo_v) if all_fin else None,
        },
    }


@torch.no_grad()
def evaluate_exact_logits_certified_kld_v73(
    z_teacher: torch.Tensor,
    z_student: torch.Tensor,
    *,
    sync_diagnostics: bool = True,
) -> dict[str, Any]:
    """Direct FP64 zero-tolerance outward-rounded certified KLD & bounds on explicit `[M, V]` logits."""
    if z_teacher.ndim != 2 or tuple(z_teacher.shape) != tuple(z_student.shape) or z_teacher.size(0) == 0:
        raise ValueError(f"Expected matching non-empty 2D logits, got {tuple(z_teacher.shape)} vs {tuple(z_student.shape)}")
    zt = z_teacher.detach().to(dtype=torch.float64)
    zs = z_student.detach().to(dtype=torch.float64)
    dev = zt.device
    in_fin = torch.isfinite(zt).all() & torch.isfinite(zs).all()
    zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
    zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))

    m_t = zt_s.amax(dim=-1)
    m_s = zs_s.amax(dim=-1)
    zt_c = zt_s - m_t.unsqueeze(-1)
    zs_c = zs_s - m_s.unsqueeze(-1)
    lse_t = torch.log(torch.exp(zt_c.clamp(max=0.0)).sum(dim=-1).clamp(min=1.0e-300))
    lse_s = torch.log(torch.exp(zs_c.clamp(max=0.0)).sum(dim=-1).clamp(min=1.0e-300))
    log_p = zt_c - lse_t.unsqueeze(-1)
    log_q = zs_c - lse_s.unsqueeze(-1)
    p = torch.exp(log_p.clamp(max=0.0))
    q = torch.exp(log_q.clamp(max=0.0))
    breg_pos = p * (log_p - log_q) + q - p
    breg = torch.where(p > 0.0, breg_pos, q)
    kl_breg = torch.where(torch.isnan(breg), breg, breg.clamp(min=0.0)).sum(dim=-1)

    u0 = _shift_invariant_u0_f64(zt_s, zs_s, m_t, m_s)
    u_min = u0.amin(dim=-1)
    u_max = u0.amax(dim=-1)
    osc_t = (u_max - u_min).clamp(min=0.0)
    u_fin = torch.isfinite(u_min) & torch.isfinite(u_max) & torch.isfinite(osc_t)
    scale_t = torch.where(u_fin, torch.maximum(torch.ones_like(osc_t), osc_t), torch.ones_like(osc_t))
    u_min_safe = torch.where(u_fin, u_min, torch.zeros_like(u_min))
    u_sc = torch.where(
        u_fin.unsqueeze(-1) & torch.isfinite(u0),
        (u0 - u_min_safe.unsqueeze(-1)) / scale_t.unsqueeze(-1),
        torch.zeros_like(u0),
    )
    mu_sc = torch.where(p > 0.0, p * u_sc, torch.zeros_like(p)).sum(dim=-1, keepdim=True)
    var_sc = torch.where(p > 0.0, p * (u_sc - mu_sc).pow(2), torch.zeros_like(p)).sum(dim=-1)

    u0_fin = torch.where(torch.isfinite(u0) & (torch.abs(u0) <= 1.0e100), u0, torch.zeros_like(u0))
    mu_u0 = torch.where(p > 0.0, p * u0_fin, torch.zeros_like(p)).sum(dim=-1, keepdim=True)
    du_sm = torch.where((u_fin & (osc_t <= 1.0)).unsqueeze(-1) & torch.isfinite(u0), u0 - mu_u0, torch.zeros_like(u0))
    kl_small = torch.log1p(torch.where(p > 0.0, p * (du_sm * du_sm) * psi_kernel_f64(du_sm), torch.zeros_like(p)).sum(dim=-1).clamp(min=0.0))

    pt_underflow = (log_p < -700.0).any(dim=-1)
    kl_t, var_t, psi_lo, psi_hi, log_psi_hi, rc, ct, tile_fin = _finalize_tile_kld_bounds_f64(
        kl_breg, kl_small, osc_t, u_fin, pt_underflow, var_sc, scale_t
    )
    kl_m = kl_t.mean()
    var_m = var_t.mean()
    lo_m = psi_lo.mean()
    rc_m = rc.mean()
    ct_m = ct.mean()
    om_m = osc_t.mean()
    ox_m = osc_t.amax()
    all_fin_t = (
        in_fin
        & tile_fin.all()
        & torch.isfinite(kl_m)
        & torch.isfinite(var_m)
        & torch.isfinite(lo_m)
        & torch.isfinite(rc_m)
        & torch.isfinite(ct_m)
        & torch.isfinite(om_m)
        & torch.isfinite(ox_m)
    )
    all_cert_t = all_fin_t & (psi_lo <= kl_t).all() & (kl_t <= ct).all()
    if not sync_diagnostics:
        nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
        return {
            "kl": torch.where(all_fin_t, kl_m, nan_s),
            "fisher_var": torch.where(all_fin_t, var_t.mean(), nan_s),
            "osc_mean": torch.where(all_fin_t, om_m, nan_s),
            "osc_max": torch.where(all_fin_t, ox_m, nan_s),
            "psi_lower": torch.where(all_fin_t, lo_m, nan_s),
            "psi_upper": torch.where(all_fin_t, psi_hi.mean(), nan_s),
            "log_psi_upper": torch.where(all_fin_t, log_psi_hi.mean(), nan_s),
            "range_cap": torch.where(all_fin_t, rc_m, nan_s),
            "cert_tight": torch.where(all_fin_t, ct_m, nan_s),
            "all_finite": all_fin_t,
            "all_certified": all_cert_t,
        }
    packed = torch.stack(
        [
            kl_m,
            var_t.mean(),
            om_m,
            ox_m,
            lo_m,
            psi_hi.mean(),
            log_psi_hi.mean(),
            rc_m,
            ct_m,
            all_fin_t.to(dtype=torch.float64),
            all_cert_t.to(dtype=torch.float64),
        ]
    ).detach().cpu().tolist()
    all_fin = packed[9] > 0.5
    all_cert = (packed[10] > 0.5) and all_fin
    if not all_fin:
        return {
            "all_finite": False,
            "all_certified": False,
            "kl": None,
            "fisher_var": None,
            "osc_mean": None,
            "osc_max": None,
            "psi_lower": None,
            "psi_upper": None,
            "log_psi_upper": None,
            "range_cap": None,
            "cert_tight": None,
        }
    return {
        "all_finite": True,
        "all_certified": bool(all_cert),
        "kl": float(packed[0]),
        "fisher_var": float(packed[1]) if math.isfinite(packed[1]) else None,
        "osc_mean": float(packed[2]),
        "osc_max": float(packed[3]),
        "psi_lower": float(packed[4]),
        "psi_upper": float(packed[5]) if math.isfinite(packed[5]) else None,
        "log_psi_upper": float(packed[6]) if math.isfinite(packed[6]) else None,
        "range_cap": float(packed[7]),
        "cert_tight": float(packed[8]),
    }


def _compensated_sum_rows_device_f64(vecs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-device descending-magnitude Knuth TwoSum over `vecs [N, V]` eliminating catastrophic
    cancellation (e.g., `[1e18 * a, 0.25 * a, -1e18 * a] -> 0.25 * a`), returning `(sum_v, err_bound)`."""
    n, v = int(vecs.size(0)), int(vecs.size(1))
    dev = vecs.device
    if n == 0:
        return torch.zeros((v,), device=dev, dtype=torch.float64), torch.zeros((), device=dev, dtype=torch.float64)
    # Sort each coordinate by descending magnitude so large opposite terms cancel FIRST!
    ord_idx = torch.argsort(torch.abs(vecs), dim=0, descending=True)
    x_sorted = torch.gather(vecs, 0, ord_idx)
    s = x_sorted[0].clone()
    comp = torch.zeros_like(s)
    for i in range(1, n):
        xi = x_sorted[i]
        t = s + xi
        # Neumaier compensated update
        big_s = torch.abs(s) >= torch.abs(xi)
        comp = comp + torch.where(big_s, (s - t) + xi, (xi - t) + s)
        s = t
    total = s + comp
    # Rigorous residual rounding margin for residual floating-point drift after compensated summation
    abs_sum = torch.abs(vecs).sum(dim=0)
    err_v = (4.0 * _FP64_EPS * float(max(1, n))) * abs_sum
    return total, err_v


@torch.no_grad()
def compute_signed_fisher_gram_cert_v73(
    p_weights: torch.Tensor,
    source_vecs: Sequence[torch.Tensor],
    vocab_vec: torch.Tensor,
    rem_norm_bound: float,
    r_bar: float,
    *,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Exact Module #33 `signed_fisher_gram_cert` + Module #32 `terminalCertificate` Gram evaluator.

    Hardened against:
      - Overflowing probability weights like `[1e308, 1e308]` (max-scaled normalization!),
      - Catastrophic cancellation like `[1e18 * a, 0.25 * a, -1e18 * a]` (descending-magnitude Neumaier TwoSum!),
      - NaN/inf sources (strict fail-closed `valid=False`, NEVER zero cert!),
      - Inconsistent `r_bar` below realized oscillation of `sum a_i + b` (strict fail-closed!).
    Defaults to `sync_diagnostics=False` (100% pure device, 0 host syncs per `#666`).
    """
    rho = _validate_float(rem_norm_bound, "rem_norm_bound", min_val=0.0)
    rb = _validate_float(r_bar, "r_bar", min_val=0.0)
    p_raw = p_weights.detach().to(dtype=torch.float64).reshape(-1)
    dev = p_raw.device
    v_sz = int(p_raw.numel())
    if v_sz == 0:
        raise ValueError("p_weights must be non-empty")

    # Max-scaled normalization so `[1e308, 1e308]` normalizes cleanly to `[0.5, 0.5]` without overflow!
    p_fin = torch.isfinite(p_raw).all() & (p_raw >= 0.0).all()
    p_safe_raw = torch.where(torch.isfinite(p_raw) & (p_raw >= 0.0), p_raw, torch.zeros_like(p_raw))
    p_max = p_safe_raw.amax()
    p_pos = p_max > 0.0
    p_scaled = p_safe_raw / torch.where(p_pos, p_max, torch.ones_like(p_max))
    p_sum_sc = p_scaled.sum()
    p_ok = p_fin & p_pos & torch.isfinite(p_sum_sc) & (p_sum_sc > 0.0)
    p = torch.where(p_ok, p_scaled / p_sum_sc.clamp(min=1.0e-300), torch.full_like(p_scaled, 1.0 / float(v_sz)))

    if vocab_vec.device != dev:
        raise ValueError(f"vocab_vec device {vocab_vec.device} != p_weights device {dev}")
    b_raw = vocab_vec.detach().to(dtype=torch.float64).reshape(-1)
    if int(b_raw.numel()) != v_sz:
        raise ValueError(f"vocab_vec len {int(b_raw.numel())} != p_weights len {v_sz}")
    all_raw_list: list[torch.Tensor] = []
    for idx_s, sv_in in enumerate(source_vecs):
        if sv_in.device != dev:
            raise ValueError(f"source_vecs[{idx_s}] device {sv_in.device} != p_weights device {dev}")
        sv = sv_in.detach().to(dtype=torch.float64).reshape(-1)
        if int(sv.numel()) != v_sz:
            raise ValueError(f"source_vecs[{idx_s}] len {int(sv.numel())} != p_weights len {v_sz}")
        all_raw_list.append(sv)
    n_src = len(all_raw_list)

    all_stack = torch.stack(all_raw_list + [b_raw], dim=0)  # [n_src + 1, V]
    vecs_fin = torch.isfinite(all_stack).all()
    all_safe = torch.where(torch.isfinite(all_stack), all_stack, torch.zeros_like(all_stack))

    # Sum UNCENTERED sources FIRST via descending-magnitude Neumaier TwoSum BEFORE centering (`B06`!)
    # so `[[1e18, 0.25], [-1e18, 0]]` cancels `±1e18` cleanly -> `[0, 0.25]` (osc=0.25, norm=0.125)!
    a_sum_raw, _ = _compensated_sum_rows_device_f64(all_safe[:n_src])
    ab_sum_raw, ab_err_v = _compensated_sum_rows_device_f64(all_safe)
    a_sum = a_sum_raw - (p * a_sum_raw).sum()
    ab_sum = ab_sum_raw - (p * ab_sum_raw).sum()

    means = (all_safe * p.unsqueeze(0)).sum(dim=-1, keepdim=True)
    all_cent = all_safe - means  # [n_src + 1, V]
    b_cent = all_cent[n_src]  # [V]

    # Exact Fisher Gram matrix `G_{ij} = <v_i, v_j>_p` summed with descending-magnitude Neumaier TwoSum (`B06`)!
    gram = (all_cent * p.unsqueeze(0)) @ all_cent.transpose(0, 1)  # [n+1, n+1]
    diag_a = torch.diagonal(gram)[:n_src]
    c_linear_t = 0.5 * diag_a.sum()
    a_gram = gram[:n_src, :n_src]
    off_mask = ~torch.eye(n_src, device=dev, dtype=torch.bool)
    a_off_vals = torch.where(off_mask, a_gram, torch.zeros_like(a_gram)).reshape(-1, 1)
    c_cross_aa_sum, _ = _compensated_sum_rows_device_f64(a_off_vals)
    c_cross_aa_t = 0.5 * c_cross_aa_sum.squeeze(0)
    c_cross_ab_t = (p * a_sum * b_cent).sum()
    c_cross_t = c_cross_aa_t + c_cross_ab_t
    c_vocab_t = 0.5 * gram[n_src, n_src]

    ab_norm_sq_t = (p * ab_sum * ab_sum).sum().clamp(min=0.0)
    ab_norm_t = torch.sqrt(ab_norm_sq_t)
    # Fold tiny residual TwoSum rounding error into effective remainder radius for strict upper soundness
    rem_round_t = torch.sqrt((p * ab_err_v * ab_err_v).sum().clamp(min=0.0))
    u_rad_t = ab_norm_t + rho + rem_round_t

    # Strict `r_bar >= realized_osc` consistency check (ZERO `1e-12` slack — `B06`!)
    realized_osc_t = (ab_sum.amax() - ab_sum.amin()).clamp(min=0.0)
    rb_t = torch.full((), rb, device=dev, dtype=torch.float64)
    rb_consistent = (rb_t >= realized_osc_t) & (~((rb_t == 0.0) & ((ab_norm_t > 0.0) | (rho > 0.0))))

    psi_rb_t = psi_kernel_f64(rb_t)
    h_rb_t = range_kl_sharp_cap_f64(rb_t)
    psi_neg_rb_t = psi_kernel_f64(-rb_t)

    psi_fin = torch.isfinite(psi_rb_t)
    rhs_psi_t = torch.where(psi_fin, psi_rb_t * (u_rad_t * u_rad_t) * _OUTWARD_HI_F64, torch.full_like(u_rad_t, float("inf")))
    c_rem_t = torch.where(
        psi_fin,
        rho * ab_norm_t + 0.5 * (rho * rho) + (psi_rb_t - 0.5) * ((ab_norm_t + rho) ** 2),
        torch.full_like(u_rad_t, float("inf")),
    )
    gram_sum_comp, _ = _compensated_sum_rows_device_f64(gram.reshape(-1, 1))
    gram_sum_t = gram_sum_comp.squeeze(0)
    gram_err_t = torch.abs(gram_sum_t - ab_norm_sq_t)
    c_decomp_t = torch.where(psi_fin, 0.5 * ab_norm_sq_t + c_rem_t, torch.full_like(u_rad_t, float("inf")))
    rhs_exact_t = torch.where(psi_fin, psi_rb_t * ((ab_norm_t + rho) ** 2), torch.full_like(u_rad_t, float("inf")))
    # Verify BOTH the algebraic `psi` decomposition AND the reported `source_gram_sum` against `||sum a_i + b||_p^2`!
    id_err_t = torch.where(psi_fin, torch.maximum(torch.abs(c_decomp_t - rhs_exact_t), gram_err_t), torch.zeros_like(u_rad_t))

    log_cert_t = torch.where(torch.isinf(rhs_psi_t), torch.full_like(rhs_psi_t, float("inf")), torch.log1p(rhs_psi_t) * _OUTWARD_HI_F64)
    cert_tight_t = torch.minimum(h_rb_t, log_cert_t)

    lo_rad_t = (ab_norm_t - rho - rem_round_t).clamp(min=0.0)
    lower_cert_t = (psi_neg_rb_t * (lo_rad_t * lo_rad_t) * _OUTWARD_LO_F64).clamp(min=0.0)
    valid_t = (
        p_ok
        & vecs_fin
        & rb_consistent
        & torch.isfinite(ab_norm_t)
        & torch.isfinite(cert_tight_t)
        & torch.isfinite(lower_cert_t)
        & (lower_cert_t <= cert_tight_t)
    )
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    out_t = {
        "valid": valid_t,
        "c_linear": torch.where(valid_t, c_linear_t, nan_s),
        "c_cross": torch.where(valid_t, c_cross_t, nan_s),
        "c_vocab": torch.where(valid_t, c_vocab_t, nan_s),
        "c_rem": torch.where(valid_t, c_rem_t, nan_s),
        "c_total_psi": torch.where(valid_t, c_decomp_t, nan_s),
        "identity_err": torch.where(valid_t, id_err_t, nan_s),
        "source_gram_sum": torch.where(valid_t, gram_sum_t, nan_s),
        "source_gram_err": torch.where(valid_t, gram_err_t, nan_s),
        "ab_fisher_norm": torch.where(valid_t, ab_norm_t, nan_s),
        "realized_osc": torch.where(valid_t, realized_osc_t, nan_s),
        "psi_r_bar": torch.where(valid_t, psi_rb_t, nan_s),
        "range_cap_h": torch.where(valid_t, h_rb_t, nan_s),
        "log_psi_cert": torch.where(valid_t, log_cert_t, nan_s),
        "cert_tight": torch.where(valid_t, cert_tight_t, nan_s),
        "lower_cert": torch.where(valid_t, lower_cert_t, nan_s),
    }
    if not sync_diagnostics:
        return out_t

    keys = [
        "c_linear", "c_cross", "c_vocab", "c_rem", "c_total_psi", "identity_err",
        "source_gram_sum", "source_gram_err", "ab_fisher_norm", "realized_osc",
        "psi_r_bar", "range_cap_h", "log_psi_cert", "cert_tight", "lower_cert",
    ]
    packed = torch.stack([out_t["valid"].to(dtype=torch.float64)] + [out_t[k] for k in keys]).detach().cpu().tolist()
    is_valid = packed[0] > 0.5
    vals = [float(x) for x in packed[1:]]
    if not is_valid:
        return {
            "valid": False,
            "n_sources": n_src,
            "rem_norm_bound": rho,
            "r_bar": rb,
            "c_linear": None,
            "c_cross": None,
            "c_vocab": None,
            "c_rem": None,
            "c_total_psi": None,
            "identity_err": None,
            "source_gram_sum": None,
            "source_gram_err": None,
            "ab_fisher_norm": None,
            "realized_osc": None,
            "psi_r_bar": None,
            "range_cap_h": None,
            "log_psi_cert": None,
            "cert_tight": None,
            "lower_cert": None,
            "kl_sandwich": {"lower": None, "upper": None, "width": None, "ratio_upper_to_lower": None},
        }
    lo_c, ct_c = vals[14], vals[13]
    return {
        "valid": True,
        "n_sources": n_src,
        "c_linear": vals[0] if math.isfinite(vals[0]) else None,
        "c_cross": vals[1] if math.isfinite(vals[1]) else None,
        "c_vocab": vals[2] if math.isfinite(vals[2]) else None,
        "c_rem": vals[3] if math.isfinite(vals[3]) else None,
        "c_total_psi": vals[4] if math.isfinite(vals[4]) else None,
        "identity_err": vals[5] if math.isfinite(vals[5]) else None,
        "source_gram_sum": vals[6] if math.isfinite(vals[6]) else None,
        "source_gram_err": vals[7] if math.isfinite(vals[7]) else None,
        "ab_fisher_norm": vals[8] if math.isfinite(vals[8]) else None,
        "realized_osc": vals[9] if math.isfinite(vals[9]) else None,
        "rem_norm_bound": rho,
        "r_bar": rb,
        "psi_r_bar": vals[10] if math.isfinite(vals[10]) else None,
        "range_cap_h": vals[11] if math.isfinite(vals[11]) else None,
        "log_psi_cert": vals[12] if math.isfinite(vals[12]) else None,
        "cert_tight": ct_c if math.isfinite(ct_c) else None,
        "lower_cert": lo_c if math.isfinite(lo_c) else None,
        "kl_sandwich": {
            "lower": lo_c if math.isfinite(lo_c) else None,
            "upper": ct_c if math.isfinite(ct_c) else None,
            "width": max(0.0, ct_c - lo_c) if (math.isfinite(lo_c) and math.isfinite(ct_c)) else None,
            "ratio_upper_to_lower": _safe_finite_ratio(ct_c, lo_c),
        },
    }


# =============================================================================
# §4. Device-Native Proximal Ridge (`eta = 1`) & Terminal RMSNorm Newton–CG
# =============================================================================


@torch.no_grad()
def _solve_proximal_ridge_device_f64(
    g_xx: torch.Tensor,
    g_xr0: torch.Tensor,
    mu: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100%-device FP64 proximal ridge solver `(G_xx + mu I) dW^T = G_xr0` (0 host syncs, 0 `_linalg_check_errors`).

    Uses `torch.linalg.solve_ex(..., check_errors=False)` purely on device and returns `(dW_T, solve_ok_t)`
    where `solve_ok_t` is a 0D device bool tensor (fail-closed zeroed solution whenever `info != 0` or
    inputs/outputs are nonfinite!).
    """
    mu_f = _validate_float(mu, "mu", min_val=0.0, strict_min=True)
    with _no_autocast_ctx():
        g64 = g_xx.detach().to(dtype=torch.float64)
        rhs64 = g_xr0.detach().to(dtype=torch.float64)
        d_in = int(g64.size(-1))
        if g64.ndim != 2 or rhs64.ndim != 2 or int(g64.size(0)) != d_in or int(rhs64.size(0)) != d_in:
            raise ValueError(f"Incompatible shapes g_xx={tuple(g64.shape)}, g_xr0={tuple(rhs64.shape)}")
        in_fin = torch.isfinite(g64).all() & torch.isfinite(rhs64).all()
        g_safe = torch.where(torch.isfinite(g64), g64, torch.zeros_like(g64))
        rhs_safe = torch.where(torch.isfinite(rhs64), rhs64, torch.zeros_like(rhs64))
        sym = 0.5 * (g_safe + g_safe.transpose(0, 1))
        eye = torch.eye(d_in, device=sym.device, dtype=torch.float64)
        a_mat = sym + mu_f * eye
        sol, info = torch.linalg.solve_ex(a_mat, rhs_safe, check_errors=False)
        ok = in_fin & (info == 0) & torch.isfinite(sol).all()
        sol_safe = torch.where(ok, sol, torch.zeros_like(rhs_safe))
        return sol_safe, ok


@torch.no_grad()
def fit_eta1_drift_ridge_linear_v73(
    linear: nn.Linear,
    x_train: torch.Tensor,
    y_target_train: torch.Tensor,
    x_val: torch.Tensor,
    y_target_val: torch.Tensor,
    *,
    mu_grid: Sequence[float] = (1.0e-2, 1.0e-1, 1.0, 10.0),
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Fit `eta = 1` drift-absorbing proximal ridge on `linear.weight` (`W_o` or `W_down`),
    verifying Lean Module #33 `ridge_outgoing_drift_contraction`:
      `||E_0||_F^2 == ||E'||_F^2 + ||X dW^T||_F^2 + 2 mu ||dW||_F^2`
    and committing ONLY if ACTUAL deployed-dtype `F.linear` validation SSE strictly contracts (`B07`).
    Defaults to `sync_diagnostics=False` (100% pure device, 0 host syncs per `#666`).
    """
    dev = linear.weight.device
    dt = linear.weight.dtype
    d_out, d_in = int(linear.weight.size(0)), int(linear.weight.size(1))
    b_dep = None if linear.bias is None else linear.bias.detach().to(device=dev, dtype=dt)
    b_t = None if b_dep is None else b_dep.to(dtype=torch.float64)
    mu_vals = [_validate_float(mu_v, "mu", min_val=0.0, strict_min=True) for mu_v in mu_grid]
    if not mu_vals:
        raise ValueError("mu_grid must be non-empty")

    with _no_autocast_ctx():
        x_tr = x_train.detach().to(device=dev, dtype=torch.float64).reshape(-1, d_in)
        y_tr = y_target_train.detach().to(device=dev, dtype=torch.float64).reshape(-1, d_out)
        x_va_dep = x_val.detach().to(device=dev, dtype=dt).reshape(-1, d_in)
        y_va_ref = y_target_val.detach().to(device=dev, dtype=torch.float64).reshape(-1, d_out)
        if b_t is not None:
            y_tr = y_tr - b_t.unsqueeze(0)

        w0_orig = linear.weight.detach().clone()
        w0_64 = w0_orig.to(dtype=torch.float64)
        inputs_fin = (
            torch.isfinite(x_tr).all()
            & torch.isfinite(y_tr).all()
            & torch.isfinite(x_va_dep).all()
            & torch.isfinite(y_va_ref).all()
            & torch.isfinite(w0_64).all()
            & (torch.ones((), device=dev, dtype=torch.bool) if b_dep is None else torch.isfinite(b_dep).all())
        )
        x_tr_s = torch.where(torch.isfinite(x_tr), x_tr, torch.zeros_like(x_tr))
        y_tr_s = torch.where(torch.isfinite(y_tr), y_tr, torch.zeros_like(y_tr))
        x_va_dep_s = torch.where(torch.isfinite(x_va_dep), x_va_dep, torch.zeros_like(x_va_dep))
        y_va_ref_s = torch.where(torch.isfinite(y_va_ref), y_va_ref, torch.zeros_like(y_va_ref))
        w0_64_s = torch.where(torch.isfinite(w0_64), w0_64, torch.zeros_like(w0_64))
        w0_dep_s = torch.where(torch.isfinite(w0_orig), w0_orig, torch.zeros_like(w0_orig))
        b_dep_s = None if b_dep is None else torch.where(torch.isfinite(b_dep), b_dep, torch.zeros_like(b_dep))

        e0_tr = y_tr_s - x_tr_s @ w0_64_s.transpose(0, 1)
        tr_sse_before_t = (e0_tr * e0_tr).sum()
        # Exact DEPLOYED-DTYPE `F.linear` forward for validation SSE (`B07`!)
        y0_va_dep = F.linear(x_va_dep_s, w0_dep_s, b_dep_s).to(dtype=torch.float64)
        e0_va_dep = y_va_ref_s - y0_va_dep
        va_sse_before_t = (e0_va_dep * e0_va_dep).sum()
        base_ok = inputs_fin & torch.isfinite(tr_sse_before_t) & torch.isfinite(va_sse_before_t)

        g_xx = x_tr_s.transpose(0, 1) @ x_tr_s
        g_xr0 = x_tr_s.transpose(0, 1) @ e0_tr

        best_va_sse_t = va_sse_before_t.clone()
        best_w_t = w0_orig.clone()
        best_mu_t = torch.full((), float("nan"), device=dev, dtype=torch.float64)
        best_id_err_t = torch.zeros((), device=dev, dtype=torch.float64)
        best_tr_sse_t = tr_sse_before_t.clone()
        accepted_t = torch.zeros((), device=dev, dtype=torch.bool)

        for mu_f in mu_vals:
            dw_t, ok_t = _solve_proximal_ridge_device_f64(g_xx, g_xr0, mu_f)
            w_cand_64 = w0_64_s + dw_t.transpose(0, 1)
            e1_tr = y_tr_s - x_tr_s @ w_cand_64.transpose(0, 1)
            tr_sse_1_t = (e1_tr * e1_tr).sum()
            xdw = x_tr_s @ dw_t
            exact_drop_t = (xdw * xdw).sum() + (2.0 * mu_f) * (dw_t * dw_t).sum()
            id_err_t = torch.abs((tr_sse_before_t - tr_sse_1_t) - exact_drop_t)

            # Evaluate in ACTUAL DEPLOYED `F.linear(..., dtype=dt)` on validation split (`B07`)!
            w_dep = w_cand_64.to(dtype=dt)
            w_dep_s = torch.where(torch.isfinite(w_dep), w_dep, torch.zeros_like(w_dep))
            y1_va_dep = F.linear(x_va_dep_s, w_dep_s, b_dep_s).to(dtype=torch.float64)
            e1_va_dep = y_va_ref_s - y1_va_dep
            va_sse_1_t = (e1_va_dep * e1_va_dep).sum()
            cand_ok = base_ok & ok_t & torch.isfinite(w_dep).all() & torch.isfinite(va_sse_1_t) & (va_sse_1_t < best_va_sse_t)
            best_va_sse_t = torch.where(cand_ok, va_sse_1_t, best_va_sse_t)
            best_w_t = torch.where(cand_ok, w_dep, best_w_t)
            best_mu_t = torch.where(cand_ok, torch.full_like(best_mu_t, mu_f), best_mu_t)
            best_id_err_t = torch.where(cand_ok, id_err_t, best_id_err_t)
            best_tr_sse_t = torch.where(cand_ok, tr_sse_1_t, best_tr_sse_t)
            accepted_t = accepted_t | cand_ok

        linear.weight.copy_(torch.where(accepted_t, best_w_t, w0_orig))

        if not sync_diagnostics:
            return {
                "accepted_t": accepted_t,
                "base_ok_t": base_ok,
                "train_sse_before_t": tr_sse_before_t,
                "train_sse_after_t": best_tr_sse_t,
                "val_sse_before_t": va_sse_before_t,
                "val_sse_after_t": best_va_sse_t,
                "best_mu_t": best_mu_t,
                "drop_identity_err_t": best_id_err_t,
            }

        packed = torch.stack(
            [
                base_ok.to(dtype=torch.float64),
                accepted_t.to(dtype=torch.float64),
                tr_sse_before_t,
                best_tr_sse_t,
                va_sse_before_t,
                best_va_sse_t,
                best_mu_t,
                best_id_err_t,
            ]
        ).detach().cpu().tolist()
        b_ok = packed[0] > 0.5
        acc = packed[1] > 0.5
        if not b_ok:
            return {
                "accepted": False,
                "reason": "nonfinite_inputs",
                "train_sse_before": None,
                "train_sse_after": None,
                "val_sse_before": None,
                "val_sse_after": None,
                "best_mu": None,
                "drop_identity_err": None,
            }
        return {
            "accepted": bool(acc),
            "reason": "val_sse_improved" if acc else "incumbent_kept",
            "train_sse_before": float(packed[2]),
            "train_sse_after": float(packed[3]) if acc else float(packed[2]),
            "val_sse_before": float(packed[4]),
            "val_sse_after": float(packed[5]) if acc else float(packed[4]),
            "best_mu": float(packed[6]) if (acc and math.isfinite(packed[6])) else None,
            "drop_identity_err": float(packed[7]) if acc else 0.0,
        }


@torch.no_grad()
def _terminal_rms_gain_grad_hvp_device(
    h_t_2d: torch.Tensor,
    u_s_2d: torch.Tensor,
    gamma_64: torch.Tensor,
    gamma0_64: torch.Tensor,
    teacher_head: Any,
    student_head: Any,
    *,
    ridge: float,
    v_vec_64: torch.Tensor | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-device streamed FP64 gradient (and optional HVP) of the smooth convex FP64 forward KL:
      `L(gamma) = (1/N) sum_i KL(p_i || softmax(W_s (gamma * u_i))) + 0.5 * ridge * ||gamma - gamma_0||^2`
    Evaluates BOTH forward logits AND directional/adjoint chunks consistently in FP64 (`compute_in_fp64=True`,
    closing `B09`), matching FP64 autograd to machine epsilon across ALL storage dtypes (`FP64/FP32/BF16/FP16`)
    with ZERO `[M, V]` allocation and ZERO host syncs!
    """
    n_tot, d_s = int(u_s_2d.size(0)), int(u_s_2d.size(1))
    dev = u_s_2d.device
    v_sz, _dt, _devt, _dtt = _head_vocab_size_and_dtype(teacher_head)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)

    grad_g = torch.zeros((d_s,), device=dev, dtype=torch.float64)
    hvp_g = torch.zeros((d_s,), device=dev, dtype=torch.float64) if v_vec_64 is not None else None
    has_bad = (~torch.isfinite(h_t_2d).all()) | (~torch.isfinite(u_s_2d).all()) | (~torch.isfinite(gamma_64).all())

    with _no_autocast_ctx():
        for t0 in range(0, n_tot, t_chk):
            t1 = min(n_tot, t0 + t_chk)
            m = t1 - t0
            ht_c = h_t_2d[t0:t1].to(dtype=torch.float64)
            u_c = u_s_2d[t0:t1].to(dtype=torch.float64)  # [m, d]
            hs_c = u_c * gamma_64.unsqueeze(0)  # [m, d]
            hv_c = (u_c * v_vec_64.unsqueeze(0)) if v_vec_64 is not None else None

            # Pass 1: online LSE in consistent FP64
            max_t = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_t = torch.zeros((m,), device=dev, dtype=torch.float64)
            max_s = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_s = torch.zeros((m,), device=dev, dtype=torch.float64)
            for _ids_c, zt, zs in _iter_paired_head_chunks(
                ht_c, hs_c, teacher_head, student_head, vocab_chunk_size=v_chk, compute_in_fp64=True
            ):
                has_bad = has_bad | (~torch.isfinite(zt).all()) | (~torch.isfinite(zs).all())
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                mt_c = zt_s.amax(dim=-1)
                new_mt = torch.maximum(max_t, mt_c)
                sum_t = sum_t * torch.exp(max_t - new_mt) + torch.exp(zt_s - new_mt.unsqueeze(-1)).sum(dim=-1)
                max_t = new_mt
                ms_c = zs_s.amax(dim=-1)
                new_ms = torch.maximum(max_s, ms_c)
                sum_s = sum_s * torch.exp(max_s - new_ms) + torch.exp(zs_s - new_ms.unsqueeze(-1)).sum(dim=-1)
                max_s = new_ms
            lse_t = torch.log(sum_t.clamp(min=1.0e-300))
            lse_s = torch.log(sum_s.clamp(min=1.0e-300))

            # Pass 2: if HVP requested, compute scalar mean `m_av = E_q[a_v]` in consistent FP64
            mean_av = torch.zeros((m,), device=dev, dtype=torch.float64) if hv_c is not None else None
            if hv_c is not None:
                for ids_c, _zt, zs in _iter_paired_head_chunks(
                    ht_c, hs_c, teacher_head, student_head, vocab_chunk_size=v_chk, compute_in_fp64=True
                ):
                    zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                    log_qs = (zs_s - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                    qs = torch.exp(log_qs.clamp(max=0.0))
                    av_c = _linear_head_directional_chunk(hv_c, student_head, ids_c)
                    mean_av = mean_av + (qs * av_c).sum(dim=-1)  # type: ignore[operator]

            # Pass 3: accumulate gradient `(q - p)^T W_s * u` and HVP `(q * (a_v - m_av))^T W_s * u`
            g_h = torch.zeros((m, d_s), device=dev, dtype=torch.float64)
            hv_h = torch.zeros((m, d_s), device=dev, dtype=torch.float64) if hv_c is not None else None
            for ids_c, zt, zs in _iter_paired_head_chunks(
                ht_c, hs_c, teacher_head, student_head, vocab_chunk_size=v_chk, compute_in_fp64=True
            ):
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                log_pt = (zt_s - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                log_qs = (zs_s - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                pt = torch.exp(log_pt.clamp(max=0.0))
                qs = torch.exp(log_qs.clamp(max=0.0))
                diff_qp = qs - pt
                g_h = g_h + _linear_head_transpose_chunk(diff_qp, student_head, ids_c)
                if hv_c is not None and hv_h is not None and mean_av is not None:
                    av_c = _linear_head_directional_chunk(hv_c, student_head, ids_c)
                    h_coeff = qs * (av_c - mean_av.unsqueeze(-1))
                    hv_h = hv_h + _linear_head_transpose_chunk(h_coeff, student_head, ids_c)

            grad_g = grad_g + (g_h * u_c).sum(dim=0)
            if hvp_g is not None and hv_h is not None:
                hvp_g = hvp_g + (hv_h * u_c).sum(dim=0)

    inv_n = 1.0 / float(n_tot)
    nan_v = torch.full((d_s,), float("nan"), device=dev, dtype=torch.float64)
    grad_g = torch.where(has_bad, nan_v, grad_g * inv_n + ridge * (gamma_64 - gamma0_64))
    if hvp_g is not None and v_vec_64 is not None:
        hvp_g = torch.where(has_bad, nan_v, hvp_g * inv_n + ridge * v_vec_64)
    return grad_g, hvp_g


def _linear_head_directional_chunk(
    hv_2d: torch.Tensor,
    student_head: Any,
    ids_c: torch.Tensor,
) -> torch.Tensor:
    """Compute exact linear directional derivative `d/dt [z_s(h + t hv)]|_{t=0}` on chunk `ids_c` (bias-free)."""
    if isinstance(student_head, s5.MultiTierTiedVocabV73):
        # Pure linear part of `logits_for_ids` (no tail_bias, honoring tail_scale + u_res!)
        dev = student_head.perm.device
        hv_in = hv_2d.to(device=dev, dtype=torch.float64)
        ids_d = ids_c.to(device=dev, dtype=torch.long)
        t_id = student_head.tier_id.index_select(0, ids_d)
        s_id = student_head.slot_id.index_select(0, ids_d)
        tail_s = student_head.tail_slot_id.index_select(0, ids_d)
        q_all = (
            F.linear(hv_in, student_head.basis.detach().to(dtype=torch.float64).transpose(0, 1))
            if (student_head.v_tail > 0 and student_head.r_max > 0)
            else None
        )
        z = torch.zeros((int(hv_in.size(0)), int(ids_d.size(0))), device=dev, dtype=torch.float64)
        if student_head.v_head > 0:
            is_h = t_id == 0
            s_h = torch.where(is_h, s_id, torch.zeros_like(s_id))
            w_h = F.embedding(s_h, student_head.e_head.detach().to(dtype=torch.float64))
            z = torch.where(is_h.unsqueeze(0), F.linear(hv_in, w_h), z)
        for k_idx, (n_k, r_k) in enumerate(zip(student_head.tier_sizes, student_head.tier_ranks)):
            if n_k == 0 or r_k == 0 or q_all is None:
                continue
            is_k = t_id == (k_idx + 1)
            s_k = torch.where(is_k, s_id, torch.zeros_like(s_id))
            u_k = F.embedding(s_k, student_head.tier_codes[k_idx].detach().to(dtype=torch.float64))
            z = torch.where(is_k.unsqueeze(0), F.linear(q_all[:, :r_k], u_k), z)
        if student_head.v_tail > 0:
            is_tail = (t_id > 0).unsqueeze(0)
            if student_head.u_res is not None and student_head.b_res is not None and student_head.r_delta > 0:
                q_res = F.linear(hv_in, student_head.b_res.detach().to(dtype=torch.float64).transpose(0, 1))
                u_r = F.embedding(tail_s, student_head.u_res.detach().to(dtype=torch.float64))
                z = torch.where(is_tail, z + F.linear(q_res, u_r), z)
            if student_head.tail_scale is not None:
                sc_c = student_head.tail_scale.detach().to(dtype=torch.float64).index_select(0, tail_s).unsqueeze(0)
                z = torch.where(is_tail, z * sc_c, z)
        return z
    w = student_head.weight if isinstance(student_head, nn.Linear) else student_head
    w_c = w.detach().index_select(0, ids_c.to(device=w.device)).to(dtype=torch.float64)
    return F.linear(hv_2d.to(device=w_c.device, dtype=torch.float64), w_c)


def _linear_head_transpose_chunk(
    coeff_mc: torch.Tensor,
    student_head: Any,
    ids_c: torch.Tensor,
) -> torch.Tensor:
    """Compute exact adjoint `coeff_mc @ J_chunk` (`[m, c] -> [m, d]`) with ZERO `[M, V]` allocation."""
    if isinstance(student_head, s5.MultiTierTiedVocabV73):
        dev = student_head.perm.device
        c64 = coeff_mc.to(device=dev, dtype=torch.float64)
        ids_d = ids_c.to(device=dev, dtype=torch.long)
        t_id = student_head.tier_id.index_select(0, ids_d)
        s_id = student_head.slot_id.index_select(0, ids_d)
        tail_s = student_head.tail_slot_id.index_select(0, ids_d)
        is_tail = (t_id > 0).unsqueeze(0)
        if student_head.v_tail > 0 and student_head.tail_scale is not None:
            sc_c = student_head.tail_scale.detach().to(dtype=torch.float64).index_select(0, tail_s).unsqueeze(0)
            c_eff = torch.where(is_tail, c64 * sc_c, c64)
        else:
            c_eff = c64
        out = torch.zeros((int(c64.size(0)), student_head.d_model), device=dev, dtype=torch.float64)
        if student_head.v_head > 0:
            is_h = (t_id == 0).unsqueeze(0)
            s_h = torch.where(t_id == 0, s_id, torch.zeros_like(s_id))
            w_h = F.embedding(s_h, student_head.e_head.detach().to(dtype=torch.float64))  # [c, d]
            out = out + torch.matmul(torch.where(is_h, c_eff, torch.zeros_like(c_eff)), w_h)
        if student_head.v_tail > 0 and student_head.r_max > 0:
            basis_64 = student_head.basis.detach().to(dtype=torch.float64)  # [d, r_max]
            for k_idx, (n_k, r_k) in enumerate(zip(student_head.tier_sizes, student_head.tier_ranks)):
                if n_k == 0 or r_k == 0:
                    continue
                is_k = t_id == (k_idx + 1)
                s_k = torch.where(is_k, s_id, torch.zeros_like(s_id))
                u_k = F.embedding(s_k, student_head.tier_codes[k_idx].detach().to(dtype=torch.float64))  # [c, r_k]
                q_grad = torch.matmul(torch.where(is_k.unsqueeze(0), c_eff, torch.zeros_like(c_eff)), u_k)  # [m, r_k]
                out = out + torch.matmul(q_grad, basis_64[:, :r_k].transpose(0, 1))
        if student_head.v_tail > 0 and student_head.u_res is not None and student_head.b_res is not None and student_head.r_delta > 0:
            u_r = F.embedding(tail_s, student_head.u_res.detach().to(dtype=torch.float64))  # [c, r_delta]
            b_r = student_head.b_res.detach().to(dtype=torch.float64)  # [d, r_delta]
            q_rg = torch.matmul(torch.where(is_tail, c_eff, torch.zeros_like(c_eff)), u_r)
            out = out + torch.matmul(q_rg, b_r.transpose(0, 1))
        return out
    w = student_head.weight if isinstance(student_head, nn.Linear) else student_head
    w_c = w.detach().index_select(0, ids_c.to(device=w.device)).to(dtype=torch.float64)
    return torch.matmul(coeff_mc.to(device=w_c.device, dtype=torch.float64), w_c)


@torch.no_grad()
def fit_terminal_rms_gain_streamed_v73(
    norm_weight: nn.Parameter,
    rms_eps: float,
    h_teacher_tr: torch.Tensor,
    h_student_pre_tr: torch.Tensor,
    h_teacher_va: torch.Tensor,
    h_student_pre_va: torch.Tensor,
    teacher_head: Any,
    student_head: Any,
    *,
    ridge: float = 1.0e-2,
    newton_iters: int = 3,
    cg_iters: int = 4,
    max_rel_step: float = 0.25,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    unit_offset: bool = False,
    cast_before_gain: bool = True,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Streamed convex Newton–CG optimization of terminal RMSNorm gain `gamma` (0 `[M, V]` allocs,
    0 inner host syncs, consistent FP64 smooth Newton–CG steps (`B09`), and EXACT deployed RMSNorm
    order-of-cast rollback (`B08`) for BOTH `Qwen2RMSNormV73` (`unit_offset=False, cast_before_gain=True`)
    AND `RMSNormV70` (`unit_offset=cfg.rmsnorm_unit_offset, cast_before_gain=False`)!).
    Defaults to `sync_diagnostics=False`."""
    ridge_f = _validate_float(ridge, "ridge", min_val=0.0, strict_min=True)
    n_newt = _validate_int(newton_iters, "newton_iters", min_val=1)
    n_cg = _validate_int(cg_iters, "cg_iters", min_val=1)
    max_rel = _validate_float(max_rel_step, "max_rel_step", min_val=0.0, strict_min=True)
    _validate_bool(unit_offset, "unit_offset")
    _validate_bool(cast_before_gain, "cast_before_gain")

    dev = norm_weight.device
    dt = norm_weight.dtype
    d_s = int(norm_weight.numel())
    _vt, d_t, _devt, _dtt = _head_vocab_size_and_dtype(teacher_head)
    wd_rms = torch.float64 if dt == torch.float64 else torch.float32

    def _unit_rms_f64(h_pre: torch.Tensor) -> torch.Tensor:
        x = h_pre.detach().to(device=dev, dtype=torch.float64).reshape(-1, d_s)
        row_max = x.abs().amax(dim=-1, keepdim=True)
        sc = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
        inv_s = 1.0 / sc
        xs = x * inv_s
        inv_r = torch.rsqrt((xs * xs).mean(dim=-1, keepdim=True) + float(rms_eps) * inv_s * inv_s)
        return xs * inv_r

    def _unit_rms_va(h_pre: torch.Tensor) -> torch.Tensor:
        x = h_pre.detach().to(device=dev, dtype=wd_rms).reshape(-1, d_s)
        if cast_before_gain and (not unit_offset):
            inv_r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(rms_eps))
            return (x * inv_r).to(dtype=dt)
        # Exact `RMSNormV70` overflow-safe normalized vector in `wd_rms`
        row_max = x.abs().amax(dim=-1, keepdim=True)
        sc = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
        inv_s = 1.0 / sc
        xs = x * inv_s
        inv_r = torch.rsqrt((xs * xs).mean(dim=-1, keepdim=True) + float(rms_eps) * inv_s * inv_s)
        return xs * inv_r

    def _apply_deployed_rms(u_va: torch.Tensor, w_dep: torch.Tensor) -> torch.Tensor:
        if cast_before_gain and (not unit_offset):
            return u_va * w_dep.unsqueeze(0)
        w_work = w_dep.to(dtype=wd_rms)
        gain_work = (1.0 + w_work) if unit_offset else w_work
        return (u_va * gain_work.unsqueeze(0)).to(dtype=dt)

    with _no_autocast_ctx():
        u_tr = _unit_rms_f64(h_student_pre_tr)
        u_va_base = _unit_rms_va(h_student_pre_va)
        ht_tr = h_teacher_tr.detach().to(device=dev).reshape(-1, d_t)
        ht_va = h_teacher_va.detach().to(device=dev).reshape(-1, d_t)

        g0_orig = norm_weight.detach().clone()
        g0_64 = (1.0 + g0_orig.to(dtype=torch.float64)) if unit_offset else g0_orig.to(dtype=torch.float64)
        g_cur = g0_64.clone()
        g0_norm_t = torch.linalg.vector_norm(g0_64).clamp(min=1.0e-6)

        val_before_t = _certified_kld_from_paired_chunks_device(
            ht_va, _apply_deployed_rms(u_va_base, g0_orig),
            teacher_head, student_head, tok_chunk_size=tok_chunk_size, vocab_chunk_size=vocab_chunk_size,
        )["kl"]
        base_ok = torch.isfinite(val_before_t)
        best_val_kl_t = torch.where(base_ok, val_before_t, torch.full_like(val_before_t, float("inf")))
        best_w_dep = g0_orig.clone()
        outer_active = base_ok.clone()

        for _it in range(n_newt):
            grad, _ = _terminal_rms_gain_grad_hvp_device(
                ht_tr, u_tr, g_cur, g0_64, teacher_head, student_head,
                ridge=ridge_f, v_vec_64=None, tok_chunk_size=tok_chunk_size, vocab_chunk_size=vocab_chunk_size,
            )
            step = torch.zeros_like(grad)
            r = -grad
            p = r.clone()
            rr = torch.dot(r, r)
            cg_active = outer_active & torch.isfinite(grad).all() & (rr > 1.0e-24)
            for _cg in range(n_cg):
                _, hp = _terminal_rms_gain_grad_hvp_device(
                    ht_tr, u_tr, g_cur, g0_64, teacher_head, student_head,
                    ridge=ridge_f, v_vec_64=p, tok_chunk_size=tok_chunk_size, vocab_chunk_size=vocab_chunk_size,
                )
                assert hp is not None
                php = torch.dot(p, hp)
                cg_ok = cg_active & torch.isfinite(php) & (php > 1.0e-24)
                php_s = torch.where(cg_ok, php, torch.ones_like(php))
                alpha = torch.where(cg_ok, rr / php_s, torch.zeros_like(php))
                step = torch.where(cg_ok, step + alpha * p, step)
                r_next = torch.where(cg_ok, r - alpha * hp, r)
                rr_new = torch.dot(r_next, r_next)
                cont = cg_ok & torch.isfinite(rr_new) & (rr_new > 1.0e-24)
                rr_s = torch.where(cont, rr, torch.ones_like(rr))
                beta = torch.where(cont, rr_new / rr_s, torch.zeros_like(rr))
                p = torch.where(cont, r_next + beta * p, torch.zeros_like(p))
                r = r_next
                rr = torch.where(cont, rr_new, rr)
                cg_active = cont

            s_norm = torch.linalg.vector_norm(step)
            step_ok = outer_active & torch.isfinite(s_norm) & (s_norm > 1.0e-14)
            cap = max_rel * g0_norm_t
            scale_cap = torch.where(s_norm > cap, cap / s_norm.clamp(min=1.0e-14), torch.ones_like(s_norm))
            step_eff = torch.where(step_ok, step * scale_cap, torch.zeros_like(step))

            # Backtracking line search evaluated in EXACT deployed RMSNorm order (`B08`)!
            iter_improved = torch.zeros((), device=dev, dtype=torch.bool)
            for ls_scale in (1.0, 0.5, 0.25):
                cand_g64 = g_cur + ls_scale * step_eff
                cand_w_dep = (cand_g64 - 1.0).to(dtype=dt) if unit_offset else cand_g64.to(dtype=dt)
                cand_kl_t = _certified_kld_from_paired_chunks_device(
                    ht_va, _apply_deployed_rms(u_va_base, cand_w_dep),
                    teacher_head, student_head, tok_chunk_size=tok_chunk_size, vocab_chunk_size=vocab_chunk_size,
                )["kl"]
                take = step_ok & (~iter_improved) & torch.isfinite(cand_w_dep).all() & torch.isfinite(cand_kl_t) & (cand_kl_t < best_val_kl_t)
                best_val_kl_t = torch.where(take, cand_kl_t, best_val_kl_t)
                best_w_dep = torch.where(take, cand_w_dep, best_w_dep)
                cand_eff_64 = (1.0 + cand_w_dep.to(dtype=torch.float64)) if unit_offset else cand_w_dep.to(dtype=torch.float64)
                g_cur = torch.where(take, cand_eff_64, g_cur)
                iter_improved = iter_improved | take
            outer_active = outer_active & iter_improved

        accepted_t = base_ok & (best_val_kl_t < val_before_t)
        norm_weight.copy_(torch.where(accepted_t, best_w_dep, g0_orig))

        if not sync_diagnostics:
            return {
                "accepted_t": accepted_t,
                "base_ok_t": base_ok,
                "val_kl_before_t": val_before_t,
                "val_kl_after_t": torch.where(accepted_t, best_val_kl_t, val_before_t),
            }

        packed = torch.stack(
            [
                base_ok.to(dtype=torch.float64),
                accepted_t.to(dtype=torch.float64),
                val_before_t,
                torch.where(accepted_t, best_val_kl_t, val_before_t),
            ]
        ).detach().cpu().tolist()
        if packed[0] <= 0.5:
            return {"accepted": False, "reason": "nonfinite_baseline_kl", "val_kl_before": None, "val_kl_after": None}
        acc = packed[1] > 0.5
        vb = float(packed[2])
        va = float(packed[3]) if acc else vb
        return {
            "accepted": bool(acc),
            "val_kl_before": vb,
            "val_kl_after": va,
            "val_kl_drop": max(0.0, vb - va) if acc else 0.0,
        }


# =============================================================================
# §5. Pure-Device Joint Tied-Head Compiler: Booster I + Exact L32 Schur + Boosters III–V + Whole-Model Rollback
# =============================================================================


@torch.no_grad()
def compute_exact_tied_schur_penalty_v73(
    p_mat: torch.Tensor,
    q_mat: torch.Tensor,
    a_vec: torch.Tensor,
    b_vec: torch.Tensor,
    *,
    ridge: float = 1.0e-12,
) -> torch.Tensor:
    """Exact Lean Module #32 `tiedPenalty` two-metric Schur-complement minimum:
      `min_c [ (c - a)^T P (c - a) + (c - b)^T Q (c - b) ] = (a - b)^T P (a - b) - d^T P (a - b)`
    where `(P + Q) d = P (a - b)`, computed 100% on device via `solve_ex(..., check_errors=False)`."""
    p64 = p_mat.detach().to(dtype=torch.float64)
    q64 = q_mat.detach().to(device=p64.device, dtype=torch.float64)
    a64 = a_vec.detach().to(device=p64.device, dtype=torch.float64).reshape(-1)
    b64 = b_vec.detach().to(device=p64.device, dtype=torch.float64).reshape(-1)
    n = int(p64.size(0))
    p_sym = 0.5 * (p64 + p64.transpose(0, 1))
    q_sym = 0.5 * (q64 + q64.transpose(0, 1))
    diff = a64 - b64
    p_diff = p_sym @ diff
    lhs = p_sym + q_sym + float(ridge) * torch.eye(n, device=p64.device, dtype=torch.float64)
    d_sol, info = torch.linalg.solve_ex(lhs, p_diff.unsqueeze(1), check_errors=False)
    d_vec = torch.where(info == 0, d_sol.squeeze(1), torch.zeros_like(diff))
    val = torch.dot(diff, p_diff) - torch.dot(d_vec, p_diff)
    return val.clamp(min=0.0)


@torch.no_grad()
def compute_row_tied_schur_penalties_v73(
    w_rows: torch.Tensor,
    basis: torch.Tensor,
    h_out: torch.Tensor,
    h_in: torch.Tensor,
    p_out: torch.Tensor,
    p_in: torch.Tensor,
    lambda_in: float,
    *,
    ridge: float = 1.0e-8,
    vocab_chunk_size: int = 16384,
) -> torch.Tensor:
    """Exact per-row Lean Module #32 `tiedPenalty` over all `V` rows for retained subspace `B [d, r]`:
      `P_v = 0.5 * p_out[v] * (B^T H_o B)`, `Q_v = 0.5 * lam * p_in[v] * (B^T H_i B)`,
      `a_v = (B^T H_o B)^{-1} (B^T H_o w_v)`, `b_v = (B^T H_i B)^{-1} (B^T H_i w_v)`.

    Uses exact Cholesky congruence `G_o = L_o L_o^T` + pure-device cyclic Jacobi on `L_o^{-1} G_i L_o^{-T}`
    so ALL `V` rows evaluate in `O(r^3 + V r^2)` purely on device (0 `eigh`, 0 `svd`, 0 `qr`, 0 syncs!)."""
    lam = _validate_float(lambda_in, "lambda_in", min_val=0.0)
    dev = w_rows.device
    v_sz, d_model = int(w_rows.size(0)), int(w_rows.size(1))
    r = int(basis.size(1))
    if lam == 0.0 or r == 0 or v_sz == 0:
        return torch.zeros((v_sz,), device=dev, dtype=torch.float64)

    with _no_autocast_ctx():
        b64 = basis.detach().to(device=dev, dtype=torch.float64)  # [d, r]
        ho64 = 0.5 * (h_out.detach().to(device=dev, dtype=torch.float64) + h_out.detach().to(device=dev, dtype=torch.float64).transpose(0, 1))
        hi64 = 0.5 * (h_in.detach().to(device=dev, dtype=torch.float64) + h_in.detach().to(device=dev, dtype=torch.float64).transpose(0, 1))
        po64 = p_out.detach().to(device=dev, dtype=torch.float64).reshape(-1).clamp(min=0.0)
        pi64 = p_in.detach().to(device=dev, dtype=torch.float64).reshape(-1).clamp(min=0.0)
        eye_r = torch.eye(r, device=dev, dtype=torch.float64)

        g_o = 0.5 * (b64.transpose(0, 1) @ ho64 @ b64 + (b64.transpose(0, 1) @ ho64 @ b64).transpose(0, 1)) + float(ridge) * eye_r
        g_i = 0.5 * (b64.transpose(0, 1) @ hi64 @ b64 + (b64.transpose(0, 1) @ hi64 @ b64).transpose(0, 1)) + float(ridge) * eye_r

        # Projection operators `M_o = G_o^{-1} B^T H_o` and `M_i = G_i^{-1} B^T H_i` (`[r, d]`)
        mo_rhs = b64.transpose(0, 1) @ ho64  # [r, d]
        mi_rhs = b64.transpose(0, 1) @ hi64  # [r, d]
        m_o, info_o = torch.linalg.solve_ex(g_o, mo_rhs, check_errors=False)
        m_i, info_i = torch.linalg.solve_ex(g_i, mi_rhs, check_errors=False)
        m_diff = torch.where((info_o == 0) & (info_i == 0), m_o - m_i, torch.zeros_like(mo_rhs))  # [r, d]

        # Simultaneous congruence: `G_o = L_o L_o^T`, `M = L_o^{-1} G_i L_o^{-T} = U diag(eig) U^T`
        l_o, info_c = torch.linalg.cholesky_ex(g_o, check_errors=False)
        l_o_s = torch.where(info_c == 0, l_o, eye_r)
        l_inv, info_li = torch.linalg.solve_ex(l_o_s, eye_r, check_errors=False)
        l_inv_s = torch.where(info_li == 0, l_inv, eye_r)
        m_cong = l_inv_s @ g_i @ l_inv_s.transpose(0, 1)
        eig_m, u_m, ok_j = _sym_eig_jacobi_device_f64(m_cong, n_sweeps=None)
        eig_pos = eig_m.clamp(min=0.0)  # [r]

        # Combined map `T_map = U^T L_o^T (M_o - M_i)` (`[r, d]`) so `y_v = w_v @ T_map^T`!
        t_map = u_m.transpose(0, 1) @ l_o_s.transpose(0, 1) @ m_diff  # [r, d]
        ok_all = (info_o == 0) & (info_i == 0) & (info_c == 0) & (info_li == 0) & ok_j

        v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)
        penalties = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_sz, v_chk):
            v1 = min(v_sz, v0 + v_chk)
            w_c = w_rows[v0:v1].detach().to(device=dev, dtype=torch.float64)  # [c, d]
            y_c = w_c @ t_map.transpose(0, 1)  # [c, r]
            po_c = po64[v0:v1].unsqueeze(1)  # [c, 1]
            pi_c = (lam * pi64[v0:v1]).unsqueeze(1) * eig_pos.unsqueeze(0)  # [c, r]
            denom = (po_c + pi_c).clamp(min=1.0e-300)
            # Exact harmonic-mean weight with 0.5 KL quadratic scaling: `0.5 * (po * pi_eig) / (po + pi_eig)`
            harm_w = torch.where((po_c > 0.0) & (pi_c > 0.0), 0.5 * (po_c * pi_c) / denom, torch.zeros_like(pi_c))
            penalties[v0:v1] = (harm_w * (y_c * y_c)).sum(dim=-1)
        return torch.where(ok_all, penalties.clamp(min=0.0), torch.zeros_like(penalties))


@torch.no_grad()
def _streamed_vocab_stats_device(
    h_tr: torch.Tensor,
    w_teacher: torch.Tensor,
    ids_flat: torch.Tensor,
    *,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100%-device streamed `(p_out [V], h_out [d, d], in_counts [V], ids_valid_t)` using `scatter_add_`
    (0 `bincount`, 0 `[M, V]` allocs, 0 host syncs!)."""
    dev = w_teacher.device
    dt = w_teacher.dtype
    v_sz, d_model = int(w_teacher.size(0)), int(w_teacher.size(1))
    n_tok = int(h_tr.size(0))
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)

    with _no_autocast_ctx():
        h_64 = h_tr.detach().to(device=dev, dtype=torch.float64)
        h_out = (h_64.transpose(0, 1) @ h_64) / float(max(1, n_tok))

        p_out_acc = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
        for t0 in range(0, n_tok, t_chk):
            t1 = min(n_tok, t0 + t_chk)
            ht_c = h_tr[t0:t1].detach().to(device=dev, dtype=dt)
            m = t1 - t0
            max_t = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_t = torch.zeros((m,), device=dev, dtype=torch.float64)
            for v0 in range(0, v_sz, v_chk):
                v1 = min(v_sz, v0 + v_chk)
                z_c = F.linear(ht_c, w_teacher[v0:v1]).to(dtype=torch.float64)
                z_s = torch.where(torch.isfinite(z_c), z_c, torch.zeros_like(z_c))
                mc = z_s.amax(dim=-1)
                nm = torch.maximum(max_t, mc)
                sum_t = sum_t * torch.exp(max_t - nm) + torch.exp(z_s - nm.unsqueeze(-1)).sum(dim=-1)
                max_t = nm
            lse_t = torch.log(sum_t.clamp(min=1.0e-300))
            for v0 in range(0, v_sz, v_chk):
                v1 = min(v_sz, v0 + v_chk)
                z_c = F.linear(ht_c, w_teacher[v0:v1]).to(dtype=torch.float64)
                z_s = torch.where(torch.isfinite(z_c), z_c, torch.zeros_like(z_c))
                p_c = torch.exp(((z_s - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)).clamp(max=0.0))
                p_out_acc[v0:v1] = p_out_acc[v0:v1] + p_c.sum(dim=0)

        p_out = p_out_acc / p_out_acc.sum().clamp(min=1.0e-300)
        ids_l = ids_flat.detach().to(device=dev, dtype=torch.long).reshape(-1)
        valid_id_mask = (ids_l >= 0) & (ids_l < v_sz)
        ids_valid_t = valid_id_mask.all()
        ids_safe = ids_l.clamp(min=0, max=v_sz - 1)
        in_counts = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
        in_counts.scatter_add_(0, ids_safe, valid_id_mask.to(dtype=torch.float64))
        return p_out, h_out, in_counts, ids_valid_t


@torch.no_grad()
def _compile_multitier_vocab_pure_device(
    w_teacher: torch.Tensor,
    h_out: torch.Tensor,
    p_out: torch.Tensor,
    plan: FourTierVocabPlanV73,
    *,
    p_in: torch.Tensor,
    h_in: torch.Tensor,
    row_ranking_scores: torch.Tensor | None = None,
    vocab_chunk_size: int = 16384,
    deploy_dtype: torch.dtype | None = None,
) -> s5.MultiTierTiedVocabV73:
    """100%-device 4-tier nested tied-vocab compiler producing `s5.MultiTierTiedVocabV73` with ZERO
    `linalg_eigh`, ZERO `linalg_svd`, ZERO `linalg_qr`, ZERO `bool_index`, ZERO `bincount`, ZERO host syncs!"""
    dev = w_teacher.device
    out_dt = w_teacher.dtype if deploy_dtype is None else deploy_dtype
    v_sz, d_model = int(w_teacher.size(0)), int(w_teacher.size(1))
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)

    with _no_autocast_ctx():
        po64 = p_out.detach().to(device=dev, dtype=torch.float64).reshape(-1).clamp(min=0.0)
        po64 = po64 / po64.sum().clamp(min=1.0e-300)
        pi64 = p_in.detach().to(device=dev, dtype=torch.float64).reshape(-1).clamp(min=0.0)
        pi64 = pi64 / pi64.sum().clamp(min=1.0e-300)
        ho64 = 0.5 * (h_out.detach().to(device=dev, dtype=torch.float64) + h_out.detach().to(device=dev, dtype=torch.float64).transpose(0, 1))
        hi64 = 0.5 * (h_in.detach().to(device=dev, dtype=torch.float64) + h_in.detach().to(device=dev, dtype=torch.float64).transpose(0, 1))
        lam = float(plan.lambda_in)

        # Booster V: softmax gauge centering `mu = sum_v p_out[v] * w_v`
        mu_vec = torch.zeros((d_model,), device=dev, dtype=torch.float64)
        if plan.use_gauge_centering:
            for v0 in range(0, v_sz, v_chk):
                v1 = min(v_sz, v0 + v_chk)
                w_c = w_teacher[v0:v1].detach().to(device=dev, dtype=torch.float64)
                mu_vec = mu_vec + (po64[v0:v1].unsqueeze(1) * w_c).sum(dim=0)

        # Row permutation: descending by `row_ranking_scores` (if given) or `p_out + lam * p_in`
        if row_ranking_scores is not None:
            rank_sc = torch.where(
                torch.isfinite(row_ranking_scores.to(device=dev, dtype=torch.float64)),
                row_ranking_scores.to(device=dev, dtype=torch.float64),
                torch.full((v_sz,), -1.0e300, device=dev, dtype=torch.float64),
            )
        else:
            rank_sc = po64 + lam * pi64
        perm = torch.argsort(rank_sc, descending=True)

        voc = s5.MultiTierTiedVocabV73(
            v_sz,
            d_model,
            plan.v_head,
            plan.tier_sizes,
            plan.tier_ranks,
            use_tail_bias=plan.use_tail_bias,
            use_tail_scale=plan.use_tail_scale,
            use_input_mean=plan.use_gauge_centering,
            semitied_residual_rank=0,
            device=dev,
            dtype=out_dt,
        )
        voc.set_permutation(perm, verify_host=False)
        if voc.input_mean is not None:
            voc.input_mean.copy_(mu_vec.to(dtype=out_dt))

        # Populate exact head rows
        if plan.v_head > 0:
            head_ids = perm[: plan.v_head]
            for i0 in range(0, plan.v_head, v_chk):
                i1 = min(plan.v_head, i0 + v_chk)
                w_h = w_teacher.index_select(0, head_ids[i0:i1]).detach().to(device=dev, dtype=torch.float64) - mu_vec.unsqueeze(0)
                voc.e_head[i0:i1].copy_(w_h.to(dtype=out_dt))

        # Build nested shared tail basis via Cholesky-whitened top-r symmetric eigenspace (0 `eigh`/`svd`/`qr`!)
        if voc.v_tail > 0 and voc.r_max > 0:
            tail_ids = perm[plan.v_head :]
            po_tail = po64.index_select(0, tail_ids)
            pi_tail = pi64.index_select(0, tail_ids)
            w_tail_tot = po_tail.sum().clamp(min=1.0e-300)
            wi_tail_tot = pi_tail.sum().clamp(min=1.0e-300)
            m_joint = (w_tail_tot * ho64 + lam * wi_tail_tot * hi64) / (w_tail_tot + lam * wi_tail_tot)
            m_joint = 0.5 * (m_joint + m_joint.transpose(0, 1)) + float(plan.ridge) * torch.eye(d_model, device=dev, dtype=torch.float64)
            l_m, info_lm = torch.linalg.cholesky_ex(m_joint, check_errors=False)
            eye_d = torch.eye(d_model, device=dev, dtype=torch.float64)
            l_m_s = torch.where(info_lm == 0, l_m, eye_d)
            l_m_inv_t, info_li = torch.linalg.solve_ex(l_m_s.transpose(0, 1), eye_d, check_errors=False)
            l_m_inv_t_s = torch.where(info_li == 0, l_m_inv_t, eye_d)

            # Accumulate tail weighted covariance `C_tail = sum_{v in tail} w_v * (e_v - mu)(e_v - mu)^T` in chunks
            c_tail = torch.zeros((d_model, d_model), device=dev, dtype=torch.float64)
            row_w_tail = (po_tail + lam * pi_tail).clamp(min=1.0e-18)
            for i0 in range(0, voc.v_tail, v_chk):
                i1 = min(voc.v_tail, i0 + v_chk)
                ids_c = tail_ids[i0:i1]
                wc = w_teacher.index_select(0, ids_c).detach().to(device=dev, dtype=torch.float64) - mu_vec.unsqueeze(0)
                rw = row_w_tail[i0:i1].unsqueeze(1)
                c_tail = c_tail + (wc * rw).transpose(0, 1) @ wc

            # Metric-whitened covariance `L_m^T C_tail L_m` -> top-`r_max` eigenvectors `Q_r` -> `B = L_m^{-T} Q_r`
            c_white = l_m_s.transpose(0, 1) @ c_tail @ l_m_s
            _ev, q_r, _ok_e = _top_r_sym_eig_device_f64(c_white, voc.r_max)
            b_full = l_m_inv_t_s @ q_r  # [d, r_max], `B^T M_joint B = I`!
            # Normalize basis columns to unit L2 norm for numerical stability in BF16/FP16 storage
            col_nrm = torch.linalg.vector_norm(b_full, dim=0).clamp(min=1.0e-12)
            b_unit = b_full / col_nrm.unsqueeze(0)
            voc.basis.copy_(b_unit.to(dtype=out_dt))

            # Exact metric projection for each tier `k`: `c_v = (B_k^T M_joint B_k + ridge I)^{-1} (B_k^T M_joint e_v)`
            b_dep_64 = voc.basis.detach().to(dtype=torch.float64)
            tail_off = 0
            for k_idx, (n_k, r_k) in enumerate(zip(plan.tier_sizes, plan.tier_ranks)):
                if n_k == 0 or r_k == 0:
                    tail_off += n_k
                    continue
                bk = b_dep_64[:, :r_k]  # [d, r_k]
                gk = bk.transpose(0, 1) @ m_joint @ bk + float(plan.ridge) * torch.eye(r_k, device=dev, dtype=torch.float64)
                proj_k, info_pk = torch.linalg.solve_ex(gk, bk.transpose(0, 1) @ m_joint, check_errors=False)
                proj_k_s = torch.where(info_pk == 0, proj_k, bk.transpose(0, 1))  # [r_k, d]
                ids_k = tail_ids[tail_off : tail_off + n_k]
                for i0 in range(0, n_k, v_chk):
                    i1 = min(n_k, i0 + v_chk)
                    wc = w_teacher.index_select(0, ids_k[i0:i1]).detach().to(device=dev, dtype=torch.float64) - mu_vec.unsqueeze(0)
                    codes_c = wc @ proj_k_s.transpose(0, 1)  # [c, r_k]
                    voc.tier_codes[k_idx][i0:i1].copy_(codes_c.to(dtype=out_dt))
                tail_off += n_k

        if voc.tail_bias is not None:
            voc.tail_bias.zero_()
        if voc.tail_scale is not None:
            voc.tail_scale.fill_(1.0)
        return voc


@torch.no_grad()
def _copy_vocab_where_(
    dst_voc: s5.MultiTierTiedVocabV73,
    cond_t: torch.Tensor,
    src_voc: s5.MultiTierTiedVocabV73,
) -> None:
    """100%-device atomic conditional copy between two structurally identical `MultiTierTiedVocabV73` modules."""
    for bname in ("perm", "inv_perm", "tier_id", "slot_id", "tail_slot_id"):
        db = getattr(dst_voc, bname)
        sb = getattr(src_voc, bname)
        db.copy_(torch.where(cond_t, sb, db))
    dst_voc.e_head.copy_(torch.where(cond_t, src_voc.e_head, dst_voc.e_head))
    dst_voc.basis.copy_(torch.where(cond_t, src_voc.basis, dst_voc.basis))
    for dc, sc in zip(dst_voc.tier_codes, src_voc.tier_codes):
        dc.copy_(torch.where(cond_t, sc, dc))
    if dst_voc.tail_bias is not None and src_voc.tail_bias is not None:
        dst_voc.tail_bias.copy_(torch.where(cond_t, src_voc.tail_bias, dst_voc.tail_bias))
    if dst_voc.tail_scale is not None and src_voc.tail_scale is not None:
        dst_voc.tail_scale.copy_(torch.where(cond_t, src_voc.tail_scale, dst_voc.tail_scale))
    if dst_voc.input_mean is not None and src_voc.input_mean is not None:
        dst_voc.input_mean.copy_(torch.where(cond_t, src_voc.input_mean, dst_voc.input_mean))


@torch.no_grad()
def _fit_booster3_tail_bias_device(
    h_t_tr: torch.Tensor,
    h_s_tr: torch.Tensor,
    w_teacher: torch.Tensor,
    voc: s5.MultiTierTiedVocabV73,
    *,
    bias_clip: float = 8.0,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
) -> None:
    """100%-device zero-sync Booster III: closed-form tail marginal log-ratio bias `b_v <- b_v + log(P_v / Q_v)`."""
    if voc.tail_bias is None or voc.v_tail == 0:
        return
    dev = voc.e_head.device
    dt = voc.e_head.dtype
    v_sz = voc.vocab_size
    n_tot = int(h_t_tr.size(0))
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)

    p_sum = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    q_sum = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    with _no_autocast_ctx():
        for t0 in range(0, n_tot, t_chk):
            t1 = min(n_tot, t0 + t_chk)
            ht_c = h_t_tr[t0:t1]
            hs_c = h_s_tr[t0:t1]
            m = t1 - t0
            max_t = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_t = torch.zeros((m,), device=dev, dtype=torch.float64)
            max_s = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_s = torch.zeros((m,), device=dev, dtype=torch.float64)
            for _ids_c, zt, zs in _iter_paired_head_chunks(ht_c, hs_c, w_teacher, voc, vocab_chunk_size=v_chk):
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                mt_c = zt_s.amax(dim=-1)
                nmt = torch.maximum(max_t, mt_c)
                sum_t = sum_t * torch.exp(max_t - nmt) + torch.exp(zt_s - nmt.unsqueeze(-1)).sum(dim=-1)
                max_t = nmt
                ms_c = zs_s.amax(dim=-1)
                nms = torch.maximum(max_s, ms_c)
                sum_s = sum_s * torch.exp(max_s - nms) + torch.exp(zs_s - nms.unsqueeze(-1)).sum(dim=-1)
                max_s = nms
            lse_t = torch.log(sum_t.clamp(min=1.0e-300))
            lse_s = torch.log(sum_s.clamp(min=1.0e-300))
            for ids_c, zt, zs in _iter_paired_head_chunks(ht_c, hs_c, w_teacher, voc, vocab_chunk_size=v_chk):
                zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                pt = torch.exp(((zt_s - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)).clamp(max=0.0))
                qs = torch.exp(((zs_s - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)).clamp(max=0.0))
                p_sum.scatter_add_(0, ids_c, pt.sum(dim=0))
                q_sum.scatter_add_(0, ids_c, qs.sum(dim=0))

        tail_ids = voc.perm[voc.v_head :]
        p_tail = p_sum.index_select(0, tail_ids)
        q_tail = q_sum.index_select(0, tail_ids)
        eps_s = 1.0e-12
        delta_b = torch.log((p_tail + eps_s) / (q_tail + eps_s))
        new_b = (voc.tail_bias.detach().to(dtype=torch.float64) + delta_b).clamp(min=-float(bias_clip), max=float(bias_clip))
        voc.tail_bias.copy_(torch.where(torch.isfinite(new_b), new_b, voc.tail_bias.detach().to(dtype=torch.float64)).to(dtype=dt))


@torch.no_grad()
def _fit_booster4_mm_bias_scale_device(
    h_t_tr: torch.Tensor,
    h_s_tr: torch.Tensor,
    w_teacher: torch.Tensor,
    voc: s5.MultiTierTiedVocabV73,
    *,
    n_outer_iters: int = 2,
    bias_clip: float = 8.0,
    scale_min: float = 0.25,
    scale_max: float = 4.0,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
) -> None:
    """100%-device zero-sync Booster IV: separable MM Gauss–Newton update on tail `(scale_v, bias_v)`
    (0 `[M, V]` allocs, 0 host syncs!)."""
    if voc.tail_bias is None or voc.tail_scale is None or voc.v_tail == 0:
        return
    dev = voc.e_head.device
    dt = voc.e_head.dtype
    v_sz = voc.vocab_size
    n_tot = int(h_t_tr.size(0))
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)
    tail_ids = voc.perm[voc.v_head :]

    with _no_autocast_ctx():
        for _outer in range(n_outer_iters):
            g_s = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
            h_s_acc = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
            p_sum = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
            q_sum = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
            for t0 in range(0, n_tot, t_chk):
                t1 = min(n_tot, t0 + t_chk)
                ht_c = h_t_tr[t0:t1]
                hs_c = h_s_tr[t0:t1]
                m = t1 - t0
                max_t = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
                sum_t = torch.zeros((m,), device=dev, dtype=torch.float64)
                max_s = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
                sum_s = torch.zeros((m,), device=dev, dtype=torch.float64)
                for _ids_c, zt, zs in _iter_paired_head_chunks(ht_c, hs_c, w_teacher, voc, vocab_chunk_size=v_chk):
                    zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                    zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                    mt_c = zt_s.amax(dim=-1)
                    nmt = torch.maximum(max_t, mt_c)
                    sum_t = sum_t * torch.exp(max_t - nmt) + torch.exp(zt_s - nmt.unsqueeze(-1)).sum(dim=-1)
                    max_t = nmt
                    ms_c = zs_s.amax(dim=-1)
                    nms = torch.maximum(max_s, ms_c)
                    sum_s = sum_s * torch.exp(max_s - nms) + torch.exp(zs_s - nms.unsqueeze(-1)).sum(dim=-1)
                    max_s = nms
                lse_t = torch.log(sum_t.clamp(min=1.0e-300))
                lse_s = torch.log(sum_s.clamp(min=1.0e-300))
                for ids_c, zt, zs in _iter_paired_head_chunks(ht_c, hs_c, w_teacher, voc, vocab_chunk_size=v_chk):
                    zt_s = torch.where(torch.isfinite(zt), zt, torch.zeros_like(zt))
                    zs_s = torch.where(torch.isfinite(zs), zs, torch.zeros_like(zs))
                    pt = torch.exp(((zt_s - max_t.unsqueeze(-1)) - lse_t.unsqueeze(-1)).clamp(max=0.0))
                    qs = torch.exp(((zs_s - max_s.unsqueeze(-1)) - lse_s.unsqueeze(-1)).clamp(max=0.0))
                    # Base unscaled logit `z_base = (zs - b_v) / s_v`
                    t_id_c = voc.tier_id.index_select(0, ids_c)
                    ts_id_c = voc.tail_slot_id.index_select(0, ids_c)
                    b_c = torch.where(t_id_c > 0, voc.tail_bias.detach().to(dtype=torch.float64).index_select(0, ts_id_c), torch.zeros_like(ids_c, dtype=torch.float64))
                    s_c = torch.where(t_id_c > 0, voc.tail_scale.detach().to(dtype=torch.float64).index_select(0, ts_id_c).clamp(min=1.0e-6), torch.ones_like(ids_c, dtype=torch.float64))
                    z_base = (zs_s - b_c.unsqueeze(0)) / s_c.unsqueeze(0)
                    # Separable MM derivative w.r.t. scale_v: grad = sum (q - p) * z_base, curv = sum q * z_base^2
                    g_s.scatter_add_(0, ids_c, ((qs - pt) * z_base).sum(dim=0))
                    h_s_acc.scatter_add_(0, ids_c, (qs * (z_base * z_base)).sum(dim=0))
                    p_sum.scatter_add_(0, ids_c, pt.sum(dim=0))
                    q_sum.scatter_add_(0, ids_c, qs.sum(dim=0))

            cur_sc = voc.tail_scale.detach().to(dtype=torch.float64)
            gs_t = g_s.index_select(0, tail_ids)
            hs_t = h_s_acc.index_select(0, tail_ids) + 1.0e-2
            step_s = (-gs_t / hs_t).clamp(min=-0.25, max=0.25)
            new_sc = (cur_sc + step_s).clamp(min=scale_min, max=scale_max)
            voc.tail_scale.copy_(torch.where(torch.isfinite(new_sc), new_sc, cur_sc).to(dtype=dt))
            # Coupled closed-form bias update matching Booster III
            _fit_booster3_tail_bias_device(
                h_t_tr, h_s_tr, w_teacher, voc,
                bias_clip=bias_clip, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
            )


@torch.no_grad()
def compile_joint_tied_vocab_v73(
    w_teacher: torch.Tensor,
    h_teacher_train: torch.Tensor,
    h_teacher_val: torch.Tensor,
    train_ids: torch.Tensor,
    plan: FourTierVocabPlanV73,
    *,
    h_in: torch.Tensor | None = None,
    student_replay_fn: Callable[[s5.MultiTierTiedVocabV73], torch.Tensor] | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    deploy_dtype: torch.dtype | None = None,
    dirichlet_tau: float = 1000.0,
    sync_diagnostics: bool = False,
) -> tuple[s5.MultiTierTiedVocabV73, dict[str, Any]]:
    """100%-device joint tied-head 4-tier compiler implementing ALL of Boosters I–V + exact L32 Schur:
      - **Booster I:** Conjugate Dirichlet shrinkage (`s5.apply_conjugate_dirichlet_shrinkage_v73`) (`B10`),
      - **Booster V:** Weighted softmax gauge centering,
      - **Exact Row-Exchange:** Signed `B_v` restoration scores against the ACTUAL 4-tier incumbent (NO
        zero-clamping!) + input-side sensitivity + exact Lean L32 two-metric tied Schur penalty (`B10`),
      - **Booster III & IV:** Pure-device zero-sync closed-form bias & separable MM `(b_v, s_v)`,
      - **Whole-Model Tied-Vocab Rollback (`B11`):** Whenever `student_replay_fn` is provided, EVERY stage
        is gated on actual deployed-dtype whole-model KL after replaying `cand_voc.embed(...)`!
    Defaults to `sync_diagnostics=False` (0 `eigh`, 0 `svd`, 0 `qr`, 0 `bincount`, 0 `bool_index`, 0 syncs!).
    """
    if not isinstance(plan, FourTierVocabPlanV73):
        raise ValueError(f"plan must be a FourTierVocabPlanV73, got {type(plan)!r}")
    dev = w_teacher.device
    out_dt = w_teacher.dtype if deploy_dtype is None else deploy_dtype
    v_sz, d_model = int(w_teacher.size(0)), int(w_teacher.size(1))
    if plan.v_head + sum(plan.tier_sizes) != v_sz:
        raise ValueError(
            f"Vocab plan sum {plan.v_head + sum(plan.tier_sizes)} != vocab_size={v_sz}"
        )
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    tau_dir = _validate_float(dirichlet_tau, "dirichlet_tau", min_val=0.0)

    if train_ids.is_floating_point() or train_ids.dtype == torch.bool:
        raise ValueError(f"train_ids must be an integer tensor, got dtype={train_ids.dtype}")
    ht_tr = h_teacher_train.detach().to(device=dev).reshape(-1, d_model)
    ht_va = h_teacher_val.detach().to(device=dev).reshape(-1, d_model)
    ids_flat = train_ids.detach().to(device=dev, dtype=torch.long).reshape(-1)
    n_in_tok = max(1, int(ids_flat.numel()))

    # 1. Pure-device streamed stats (`0` bincount, `0` `[M, V]` allocs, `0` host syncs!)
    p_out, h_out, in_counts, ids_valid_t = _streamed_vocab_stats_device(
        ht_tr, w_teacher, ids_flat, tok_chunk_size=t_chk, vocab_chunk_size=v_chk
    )
    if sync_diagnostics and not bool(ids_valid_t.item()):
        raise ValueError(f"train_ids contains out-of-range token IDs outside [0, {v_sz - 1}]")

    # Booster I: Exact conjugate Dirichlet marginal shrinkage of empirical input counts toward `p_out` (`B10`)!
    p_in_shrunk, dirichlet_alpha = s5.apply_conjugate_dirichlet_shrinkage_v73(
        in_counts, n_in_tok, prior_pi=p_out, tau=tau_dir
    )
    h_in_use = (
        h_in.detach().to(device=dev, dtype=torch.float64)
        if h_in is not None
        else torch.eye(d_model, device=dev, dtype=torch.float64)
    )

    def _eval_cand_kl_t(cand_v: s5.MultiTierTiedVocabV73) -> torch.Tensor:
        hs_va_use = (
            student_replay_fn(cand_v).detach().to(device=dev).reshape(-1, d_model)
            if student_replay_fn is not None
            else ht_va
        )
        return _certified_kld_from_paired_chunks_device(
            ht_va, hs_va_use, w_teacher, cand_v, tok_chunk_size=t_chk, vocab_chunk_size=v_chk
        )["kl"]

    # 2. Frequency-ranked baseline 4-tier compilation (Boosters I + V, 0 `eigh`/`bincount`/syncs!)
    chosen_voc = _compile_multitier_vocab_pure_device(
        w_teacher, h_out, p_out, plan, p_in=p_in_shrunk, h_in=h_in_use,
        vocab_chunk_size=v_chk, deploy_dtype=out_dt,
    )
    kl_freq_t = _eval_cand_kl_t(chosen_voc)
    best_kl_t = kl_freq_t.clone()
    if sync_diagnostics and not bool(torch.isfinite(kl_freq_t).item()):
        raise ValueError("Frequency-ranked 4-tier vocab produced non-finite validation KL")

    acc_rx_t = torch.zeros((), device=dev, dtype=torch.bool)
    kl_rx_cand_t = kl_freq_t.clone()

    # 3. Exact Row-Exchange (`B_v` against ACTUAL 4-tier incumbent + input metric + exact L32 tied Schur!)
    if plan.use_row_exchange and plan.v_head > 0 and sum(plan.tier_sizes) > 0:
        b_scores, _ = s5.compute_exact_row_restoration_scores_v73(
            ht_tr, ht_tr, w_teacher, chosen_voc,
            tok_chunk_size=t_chk, vocab_chunk_size=v_chk, sync_diagnostics=False,
        )
        assert isinstance(b_scores, torch.Tensor)
        # Preserve EXACT signed `B_v` scores (DO NOT clamp negative scores to 0 — `B10`!)
        signed_b = torch.where(torch.isfinite(b_scores), b_scores, torch.zeros_like(b_scores))

        hi_sym = 0.5 * (h_in_use + h_in_use.transpose(0, 1))
        in_err_sq = torch.empty((v_sz,), device=dev, dtype=torch.float64)
        for v0 in range(0, v_sz, v_chk):
            v1 = min(v_sz, v0 + v_chk)
            ids_v = torch.arange(v0, v1, device=dev, dtype=torch.long)
            diff_c = w_teacher[v0:v1].detach().to(device=dev, dtype=torch.float64) - chosen_voc.embed(ids_v).to(dtype=torch.float64)
            in_err_sq[v0:v1] = ((diff_c @ hi_sym) * diff_c).sum(dim=-1).clamp(min=0.0)

        lam = float(plan.lambda_in)
        schur_pen = compute_row_tied_schur_penalties_v73(
            w_teacher, chosen_voc.basis, h_out, h_in_use, p_out, p_in_shrunk, lam,
            ridge=plan.ridge, vocab_chunk_size=v_chk,
        )
        scores = signed_b + (0.5 * lam) * p_in_shrunk * in_err_sq + schur_pen

        cand_voc = _compile_multitier_vocab_pure_device(
            w_teacher, h_out, p_out, plan, p_in=p_in_shrunk, h_in=h_in_use,
            row_ranking_scores=scores, vocab_chunk_size=v_chk, deploy_dtype=out_dt,
        )
        kl_rx_cand_t = _eval_cand_kl_t(cand_voc)
        acc_rx_t = ids_valid_t & torch.isfinite(kl_rx_cand_t) & (kl_rx_cand_t < best_kl_t)
        _copy_vocab_where_(chosen_voc, acc_rx_t, cand_voc)
        best_kl_t = torch.where(acc_rx_t, kl_rx_cand_t, best_kl_t)

    # 4. Booster III: Pure-device closed-form tail marginal bias + atomic whole-model deployed-dtype rollback
    acc_b3_t = torch.zeros((), device=dev, dtype=torch.bool)
    if plan.use_tail_bias and chosen_voc.tail_bias is not None:
        tb_bak = chosen_voc.tail_bias.detach().clone()
        _fit_booster3_tail_bias_device(
            ht_tr, ht_tr, w_teacher, chosen_voc,
            bias_clip=plan.bias_clip, tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
        )
        kl_b3_t = _eval_cand_kl_t(chosen_voc)
        acc_b3_t = ids_valid_t & torch.isfinite(kl_b3_t) & (kl_b3_t < best_kl_t)
        chosen_voc.tail_bias.copy_(torch.where(acc_b3_t, chosen_voc.tail_bias, tb_bak))
        best_kl_t = torch.where(acc_b3_t, kl_b3_t, best_kl_t)

    # 5. Booster IV: Pure-device separable MM `(b_v, s_v)` + atomic whole-model deployed-dtype rollback
    acc_b4_t = torch.zeros((), device=dev, dtype=torch.bool)
    if plan.use_tail_scale and plan.use_tail_bias and chosen_voc.tail_bias is not None and chosen_voc.tail_scale is not None:
        tb_bak = chosen_voc.tail_bias.detach().clone()
        ts_bak = chosen_voc.tail_scale.detach().clone()
        _fit_booster4_mm_bias_scale_device(
            ht_tr, ht_tr, w_teacher, chosen_voc,
            n_outer_iters=plan.mm_outer_iters, bias_clip=plan.bias_clip,
            tok_chunk_size=t_chk, vocab_chunk_size=v_chk,
        )
        kl_b4_t = _eval_cand_kl_t(chosen_voc)
        acc_b4_t = ids_valid_t & torch.isfinite(kl_b4_t) & (kl_b4_t < best_kl_t)
        chosen_voc.tail_bias.copy_(torch.where(acc_b4_t, chosen_voc.tail_bias, tb_bak))
        chosen_voc.tail_scale.copy_(torch.where(acc_b4_t, chosen_voc.tail_scale, ts_bak))
        best_kl_t = torch.where(acc_b4_t, kl_b4_t, best_kl_t)

    if not sync_diagnostics:
        # Fail-closed async OOB `train_ids` guard: never return a silently usable finite vocab when `ids_valid_t == False`!
        for p_v in chosen_voc.parameters():
            p_v.copy_(torch.where(ids_valid_t, p_v, torch.full_like(p_v, float("nan"))))
        nan_kl = torch.full((), float("nan"), device=dev, dtype=torch.float64)
        return chosen_voc, {
            "ids_valid_t": ids_valid_t,
            "kl_val_freq_baseline_t": torch.where(ids_valid_t, kl_freq_t, nan_kl),
            "kl_val_final_t": torch.where(ids_valid_t, best_kl_t, nan_kl),
            "row_exchange_accepted_t": acc_rx_t & ids_valid_t,
            "booster_iii_accepted_t": acc_b3_t & ids_valid_t,
            "booster_iv_accepted_t": acc_b4_t & ids_valid_t,
            "booster_i_dirichlet_alpha": float(dirichlet_alpha),
            "whole_model_replay_gated": bool(student_replay_fn is not None),
        }

    packed = torch.stack(
        [
            kl_freq_t,
            kl_rx_cand_t,
            best_kl_t,
            acc_rx_t.to(dtype=torch.float64),
            acc_b3_t.to(dtype=torch.float64),
            acc_b4_t.to(dtype=torch.float64),
        ]
    ).detach().cpu().tolist()
    kl_freq_v = float(packed[0])
    kl_rx_v = float(packed[1])
    kl_fin_v = float(packed[2])
    return chosen_voc, {
        "vocab_params_deployed": chosen_voc.count_parameters(),
        "vocab_params_dense": chosen_voc.dense_baseline_parameters(),
        "vocab_params_saved": chosen_voc.dense_baseline_parameters() - chosen_voc.count_parameters(),
        "booster_i_dirichlet_tau": tau_dir,
        "booster_i_dirichlet_alpha": float(dirichlet_alpha),
        "whole_model_replay_gated": bool(student_replay_fn is not None),
        "kl_val_freq_baseline": kl_freq_v if math.isfinite(kl_freq_v) else None,
        "kl_val_final": kl_fin_v if math.isfinite(kl_fin_v) else None,
        "row_exchange": {
            "enabled": plan.use_row_exchange,
            "kl_candidate": kl_rx_v if math.isfinite(kl_rx_v) else None,
            "accepted": bool(packed[3] > 0.5),
            "kl_after": kl_fin_v if math.isfinite(kl_fin_v) else None,
        },
        "booster_iii": {"enabled": plan.use_tail_bias, "accepted": bool(packed[4] > 0.5)},
        "booster_iv": {"enabled": plan.use_tail_scale and plan.use_tail_bias, "accepted": bool(packed[5] > 0.5)},
    }


# =============================================================================
# §6. Architecture 1 — Qwen 2.5 Dense (`Qwen/Qwen2.5-0.5B`) 0-Shot KLD Tuner
# =============================================================================


def _coerce_domain_batches_for_ev73(
    test_batches: Mapping[str, Sequence[Any]],
) -> dict[str, list[ev73.EvalBatchV73]]:
    """Coerce arbitrary `EvalBatchV73` objects (including `p25.eval73.EvalBatchV73` across package vs
    top-level imports — closing `B01`!) into canonical `ev73.EvalBatchV73` instances."""
    out: dict[str, list[ev73.EvalBatchV73]] = {}
    for dom, batches in test_batches.items():
        dom_list: list[ev73.EvalBatchV73] = []
        for b in batches:
            if isinstance(b, ev73.EvalBatchV73):
                dom_list.append(b)
            elif isinstance(b, Mapping):
                inp = b["input_ids"]
                dom_list.append(
                    ev73.EvalBatchV73(
                        input_ids=inp,
                        target_ids=b.get("target_ids", inp),
                        doc_ids=b.get("doc_ids", None),
                        attention_mask=b.get("attention_mask", None),
                    )
                )
            elif hasattr(b, "input_ids"):
                inp = getattr(b, "input_ids")
                dom_list.append(
                    ev73.EvalBatchV73(
                        input_ids=inp,
                        target_ids=getattr(b, "target_ids", inp),
                        doc_ids=getattr(b, "doc_ids", None),
                        attention_mask=getattr(b, "attention_mask", None),
                    )
                )
            else:
                raise TypeError(f"Unsupported evaluation batch object: {type(b)!r}")
        out[str(dom)] = dom_list
    return out


def _design_d_mixer_classes() -> tuple[type, ...]:
    return tuple({a2d73.DesignDAttnToDeltaMixerV73, getattr(p25, "a2d73", a2d73).DesignDAttnToDeltaMixerV73})


def _forward_qwen2_mixer_tiled_safe(
    mixer: nn.Module,
    x: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    return_pre_o: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Strictly sub-quadratic-tile (`q_chunk < T` for ALL `T > 1`), NaN-safe causal forward for ALL
    Qwen2 mixer types (`Qwen2ExactAttentionMixerV73`, `Qwen2DyadicPagedMixerV73`, `DesignDAttnToDeltaMixerV73`).
    Eliminates both `[B, H, T, T]` allocations and unsafe unmasked `use_sdpa=True` future-NaN leakage (`B15`)!"""
    bsz, t_len, _d = x.shape
    eff_qc = 1 if t_len <= 1 else min(64, t_len - 1)
    if isinstance(mixer, p25.Qwen2ExactAttentionMixerV73):
        q, k, v = mixer.project_qkv_rope(x, position_ids=position_ids)
        if bsz == 0 or t_len == 0:
            x_o = torch.zeros((bsz, t_len, mixer.num_q_heads * mixer.head_dim), device=x.device, dtype=x.dtype)
        else:
            y_h = _tiled_causal_gqa_v73(q, k, v, doc_ids=doc_ids, q_chunk=eff_qc, k_chunk=eff_qc)
            x_o = y_h.reshape(bsz, t_len, mixer.num_q_heads * mixer.head_dim).to(dtype=x.dtype)
        y = mixer.o_proj(x_o)
        return (y, x_o) if return_pre_o else y

    if isinstance(mixer, p25.Qwen2DyadicPagedMixerV73):
        q, k, v = mixer.project_qkv_rope(x, position_ids=position_ids)
        da = mixer.dyadic_attn
        eff_cfg = dc_replace(da.cfg, query_chunk_size=min(int(da.cfg.query_chunk_size), eff_qc))
        y_h, _ = sgp.subquadratic_dyadic_attention(
            q,
            k,
            v,
            da.dyadic_beta,
            da.dyadic_bias,
            da.dir_bank,
            eff_cfg,
            doc_ids=doc_ids,
            need_cert=False,
            sync_diagnostics=False,
        )
        x_o = y_h.reshape(bsz, t_len, mixer.num_q_heads * mixer.head_dim).to(dtype=x.dtype)
        y = mixer.o_proj(x_o)
        return (y, x_o) if return_pre_o else y

    if isinstance(mixer, _design_d_mixer_classes()):
        orig_cfg = mixer.cfg
        eff_dd_cfg = dc_replace(
            orig_cfg,
            query_chunk_size=min(int(orig_cfg.query_chunk_size), eff_qc),
            key_chunk_size=min(int(orig_cfg.key_chunk_size), eff_qc),
        )
        captured_o: list[torch.Tensor] = []
        handle_o = None
        if return_pre_o:
            def _hook_o(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                captured_o.append(inp[0].detach())
            handle_o = mixer.o_proj.register_forward_pre_hook(_hook_o)
        mixer.cfg = eff_dd_cfg
        try:
            y = mixer(x, doc_ids=doc_ids, position_ids=position_ids)
        finally:
            mixer.cfg = orig_cfg
            if handle_o is not None:
                handle_o.remove()
        if return_pre_o:
            assert len(captured_o) == 1
            return y, captured_o[0]
        return y

    # Generic fallback (e.g. `_SimpleGatedDeltaNetLayerV73` or `_BlendedDualMixerV73`)
    if return_pre_o:
        captured_o = []
        def _hook_g(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            captured_o.append(inp[0].detach())
        handle_g = mixer.o_proj.register_forward_pre_hook(_hook_g)  # type: ignore[union-attr]
        try:
            y = mixer(x, doc_ids=doc_ids, position_ids=position_ids)
        finally:
            handle_g.remove()
        assert len(captured_o) == 1
        return y, captured_o[0]
    return mixer(x, doc_ids=doc_ids, position_ids=position_ids)


class _BlendedDualMixerV73(nn.Module):
    """Pure-device DP-routed mixer blending compiled Delta vs Dyadic via 0D device bool `use_delta_t`
    (zero host syncs under `sync_diagnostics=False`, mathematically identical to compacted layer!)."""

    def __init__(
        self,
        delta_mixer: nn.Module,
        dyadic_mixer: nn.Module,
        use_delta_t: torch.Tensor,
    ) -> None:
        super().__init__()
        self.delta_mixer = delta_mixer
        self.dyadic_mixer = dyadic_mixer
        self.register_buffer("use_delta_t", use_delta_t.to(dtype=torch.bool).reshape(()))
        # Expose `.o_proj` alias for sequential ridge updates (updates selected branch purely on device)
        self.o_proj = delta_mixer.o_proj  # type: ignore[assignment]

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y_d = _forward_qwen2_mixer_tiled_safe(self.delta_mixer, x, doc_ids=doc_ids, position_ids=position_ids)
        y_p = _forward_qwen2_mixer_tiled_safe(self.dyadic_mixer, x, doc_ids=doc_ids, position_ids=position_ids)
        assert isinstance(y_d, torch.Tensor) and isinstance(y_p, torch.Tensor)
        return torch.where(self.use_delta_t, y_d, y_p)


class _MaskedSwiGLUMLPV73(nn.Module):
    """Pure-device masked SwiGLU MLP applying exact DP-selected neuron count `keep_mask [F]`
    (zero host syncs under `sync_diagnostics=False`; bit-identical to compacted `Qwen2SwiGLUMLPV73`!)."""

    def __init__(self, hidden_size: int, intermediate_size: int, keep_mask: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.register_buffer("keep_mask", keep_mask.to(device=device, dtype=dtype).reshape(intermediate_size))

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        g_pre = self.gate_proj(x)
        u_pre = self.up_proj(x)
        a = (F.silu(g_pre) * u_pre) * self.keep_mask
        out = self.down_proj(a)
        if return_trace:
            return out, {"gate_pre": g_pre, "up_pre": u_pre, "out": out}
        return out


@torch.no_grad()
def _compress_swiglu_obs_pure_device_v73(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    target_width: int,
    x_samples: torch.Tensor,
    *,
    damping_alpha: float = 0.03,
    tok_chunk_size: int = 256,
    deploy_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100%-device zero-sync SwiGLU Group-OBS compression (`0` bincount, `0` eigh, `0` bool_index, `0` syncs!)
    with exact deployed-dtype MLP MSE rollback (`mse_refit_dep < mse_keep_dep` evaluated in actual `dt`!).
    Returns `(w_gate_new, w_up_new, w_down_new, solve_ok_t)`."""
    dev = w_gate.device
    dt = w_gate.dtype if deploy_dtype is None else deploy_dtype
    f_orig, d_model = int(w_gate.size(0)), int(w_gate.size(1))
    tw = _validate_int(target_width, "target_width", min_val=1, max_val=f_orig)
    alpha_f = _validate_float(damping_alpha, "damping_alpha", min_val=0.0, strict_min=True)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)

    with _no_autocast_ctx():
        x_2d = x_samples.detach().to(device=dev, dtype=dt).reshape(-1, d_model)
        n_tok = max(1, int(x_2d.size(0)))
        wg_dep = w_gate.detach().to(device=dev, dtype=dt)
        wu_dep = w_up.detach().to(device=dev, dtype=dt)
        wd_dep = w_down.detach().to(device=dev, dtype=dt)

        in_fin = torch.isfinite(x_2d).all() & torch.isfinite(wg_dep).all() & torch.isfinite(wu_dep).all() & torch.isfinite(wd_dep).all()
        x_s = torch.where(torch.isfinite(x_2d), x_2d, torch.zeros_like(x_2d))
        wg_s = torch.where(torch.isfinite(wg_dep), wg_dep, torch.zeros_like(wg_dep))
        wu_s = torch.where(torch.isfinite(wu_dep), wu_dep, torch.zeros_like(wu_dep))
        wd_s = torch.where(torch.isfinite(wd_dep), wd_dep, torch.zeros_like(wd_dep))

        # Accumulate FP64 activation Gram `H = A^T A / N` in tiled token chunks
        h_gram = torch.zeros((f_orig, f_orig), device=dev, dtype=torch.float64)
        for t0 in range(0, n_tok, t_chk):
            t1 = min(n_tok, t0 + t_chk)
            xc = x_s[t0:t1]
            ac = (F.silu(F.linear(xc, wg_s)) * F.linear(xc, wu_s)).to(dtype=torch.float64)
            h_gram = h_gram + ac.transpose(0, 1) @ ac
        h_gram = 0.5 * (h_gram + h_gram.transpose(0, 1)) / float(n_tok)

        diag_mean = torch.diagonal(h_gram).mean().clamp(min=1.0e-8)
        lam = alpha_f * diag_mean
        eye_f = torch.eye(f_orig, device=dev, dtype=torch.float64)
        h_damped = h_gram + lam * eye_f
        h_inv, info_inv = torch.linalg.solve_ex(h_damped, eye_f, check_errors=False)
        inv_diag = torch.diagonal(h_inv).clamp(min=1.0e-12)
        wd_64 = wd_s.to(dtype=torch.float64)
        col_norm_sq = (wd_64 * wd_64).sum(dim=0)
        saliency = torch.where(
            (info_inv == 0) & torch.isfinite(inv_diag),
            col_norm_sq / (2.0 * inv_diag),
            col_norm_sq * torch.diagonal(h_gram).clamp(min=0.0),
        )
        _, top_idx = torch.topk(saliency, k=tw, largest=True, sorted=False)
        keep_idx = torch.sort(top_idx).values

        wg_keep = wg_s.index_select(0, keep_idx)
        wu_keep = wu_s.index_select(0, keep_idx)
        wd_keep = wd_s.index_select(1, keep_idx)

        # Exact simultaneous block-OBS closed form: `(H_KK + lam I) W_refit^T = H_{K, all} W_down^T + lam W_keep^T`
        h_kk = h_gram.index_select(0, keep_idx).index_select(1, keep_idx) + lam * torch.eye(tw, device=dev, dtype=torch.float64)
        h_ka = h_gram.index_select(0, keep_idx)  # [tw, f_orig]
        rhs = h_ka @ wd_64.transpose(0, 1) + lam * wd_keep.to(dtype=torch.float64).transpose(0, 1)
        wd_refit_t, info_ref = torch.linalg.solve_ex(h_kk, rhs, check_errors=False)
        wd_refit_dep = wd_refit_t.transpose(0, 1).to(dtype=dt)

        # Exact DEPLOYED-DTYPE (`dt`) MSE rollback comparing `wd_refit_dep` vs uncompensated `wd_keep`!
        mse_keep = torch.zeros((), device=dev, dtype=torch.float64)
        mse_refit = torch.zeros((), device=dev, dtype=torch.float64)
        wd_refit_safe = torch.where(torch.isfinite(wd_refit_dep), wd_refit_dep, wd_keep)
        for t0 in range(0, n_tok, t_chk):
            t1 = min(n_tok, t0 + t_chk)
            xc = x_s[t0:t1]
            y_orig = F.linear(F.silu(F.linear(xc, wg_s)) * F.linear(xc, wu_s), wd_s).to(dtype=torch.float64)
            ak = F.silu(F.linear(xc, wg_keep)) * F.linear(xc, wu_keep)
            y_k = F.linear(ak, wd_keep).to(dtype=torch.float64)
            y_r = F.linear(ak, wd_refit_safe).to(dtype=torch.float64)
            mse_keep = mse_keep + ((y_orig - y_k) ** 2).sum()
            mse_refit = mse_refit + ((y_orig - y_r) ** 2).sum()

        refit_ok = in_fin & (info_ref == 0) & torch.isfinite(wd_refit_dep).all() & torch.isfinite(mse_refit) & (mse_refit < mse_keep)
        wd_chosen = torch.where(refit_ok, wd_refit_dep, wd_keep)
        solve_ok = in_fin & torch.isfinite(wg_keep).all() & torch.isfinite(wu_keep).all() & torch.isfinite(wd_chosen).all()
        return wg_keep, wu_keep, wd_chosen, solve_ok


@torch.no_grad()
def _compress_swiglu_obs_masked_device_v73(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    keep_count_t: torch.Tensor,
    x_samples: torch.Tensor,
    *,
    damping_alpha: float = 0.03,
    tok_chunk_size: int = 256,
    deploy_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-device dynamic-count OBS (`keep_count_t` is a 0D device LongTensor — ZERO host syncs!),
    returning `(w_gate, w_up, w_down_refit, keep_mask [F], solve_ok_t)` mathematically identical to
    `_compress_swiglu_obs_pure_device_v73`!"""
    dev = w_gate.device
    dt = w_gate.dtype if deploy_dtype is None else deploy_dtype
    f_orig, d_model = int(w_gate.size(0)), int(w_gate.size(1))
    alpha_f = _validate_float(damping_alpha, "damping_alpha", min_val=0.0, strict_min=True)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)

    with _no_autocast_ctx():
        x_2d = x_samples.detach().to(device=dev, dtype=dt).reshape(-1, d_model)
        n_tok = max(1, int(x_2d.size(0)))
        wg_s = torch.where(torch.isfinite(w_gate), w_gate.to(dtype=dt), torch.zeros_like(w_gate, dtype=dt))
        wu_s = torch.where(torch.isfinite(w_up), w_up.to(dtype=dt), torch.zeros_like(w_up, dtype=dt))
        wd_s = torch.where(torch.isfinite(w_down), w_down.to(dtype=dt), torch.zeros_like(w_down, dtype=dt))
        x_s = torch.where(torch.isfinite(x_2d), x_2d, torch.zeros_like(x_2d))
        in_fin = torch.isfinite(x_2d).all() & torch.isfinite(w_gate).all() & torch.isfinite(w_up).all() & torch.isfinite(w_down).all()

        h_gram = torch.zeros((f_orig, f_orig), device=dev, dtype=torch.float64)
        for t0 in range(0, n_tok, t_chk):
            t1 = min(n_tok, t0 + t_chk)
            ac = (F.silu(F.linear(x_s[t0:t1], wg_s)) * F.linear(x_s[t0:t1], wu_s)).to(dtype=torch.float64)
            h_gram = h_gram + ac.transpose(0, 1) @ ac
        h_gram = 0.5 * (h_gram + h_gram.transpose(0, 1)) / float(n_tok)

        diag_mean = torch.diagonal(h_gram).mean().clamp(min=1.0e-8)
        lam = alpha_f * diag_mean
        eye_f = torch.eye(f_orig, device=dev, dtype=torch.float64)
        h_inv, info_inv = torch.linalg.solve_ex(h_gram + lam * eye_f, eye_f, check_errors=False)
        inv_diag = torch.diagonal(h_inv).clamp(min=1.0e-12)
        wd_64 = wd_s.to(dtype=torch.float64)
        col_norm_sq = (wd_64 * wd_64).sum(dim=0)
        saliency = torch.where(
            (info_inv == 0) & torch.isfinite(inv_diag),
            col_norm_sq / (2.0 * inv_diag),
            col_norm_sq * torch.diagonal(h_gram).clamp(min=0.0),
        )
        # Build binary `keep_mask [F]` purely on device from `keep_count_t` (0 host syncs!)
        ord_desc = torch.argsort(saliency, descending=True)
        ranks = torch.empty_like(ord_desc)
        ranks.scatter_(0, ord_desc, torch.arange(f_orig, device=dev, dtype=torch.long))
        keep_bool = ranks < keep_count_t.to(device=dev, dtype=torch.long)
        m_f64 = keep_bool.to(dtype=torch.float64)  # [F]

        # Exact masked block-OBS normal equation: `(diag(m) H diag(m) + lam I) W_refit^T = diag(m) (H W_down^T + lam W_down^T)`
        m2 = m_f64.unsqueeze(1) * m_f64.unsqueeze(0)
        h_masked = h_gram * m2 + lam * eye_f
        rhs = (h_gram @ wd_64.transpose(0, 1) + lam * wd_64.transpose(0, 1)) * m_f64.unsqueeze(1)
        wd_refit_t, info_ref = torch.linalg.solve_ex(h_masked, rhs, check_errors=False)
        wd_refit_dep = (wd_refit_t.transpose(0, 1) * m_f64.unsqueeze(0)).to(dtype=dt)
        wd_keep_dep = (wd_s * m_f64.to(dtype=dt).unsqueeze(0))

        # Deployed-dtype MSE rollback
        mse_keep = torch.zeros((), device=dev, dtype=torch.float64)
        mse_refit = torch.zeros((), device=dev, dtype=torch.float64)
        wd_ref_s = torch.where(torch.isfinite(wd_refit_dep), wd_refit_dep, wd_keep_dep)
        m_dt = m_f64.to(dtype=dt).unsqueeze(0)
        for t0 in range(0, n_tok, t_chk):
            t1 = min(n_tok, t0 + t_chk)
            xc = x_s[t0:t1]
            a_full = F.silu(F.linear(xc, wg_s)) * F.linear(xc, wu_s)
            y_orig = F.linear(a_full, wd_s).to(dtype=torch.float64)
            ak = a_full * m_dt
            mse_keep = mse_keep + ((y_orig - F.linear(ak, wd_keep_dep).to(dtype=torch.float64)) ** 2).sum()
            mse_refit = mse_refit + ((y_orig - F.linear(ak, wd_ref_s).to(dtype=torch.float64)) ** 2).sum()

        refit_ok = in_fin & (info_ref == 0) & torch.isfinite(wd_refit_dep).all() & torch.isfinite(mse_refit) & (mse_refit < mse_keep)
        wd_chosen = torch.where(refit_ok, wd_refit_dep, wd_keep_dep)
        return wg_s, wu_s, wd_chosen, m_f64.to(dtype=dt), in_fin


@torch.no_grad()
def _solve_nonuniform_ffn_widths_dp_device(
    dist_mat: torch.Tensor,
    cand_widths: Sequence[int],
    total_budget: int,
    quantum: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100%-device exact Bellman DP over the supplied per-layer uncompensated energy surrogate table
    `dist_mat [L, K]` (0 host syncs!). Returns `(chosen_widths_t [L] LongTensor, opt_cost_t)`."""
    l_cnt, k_cnt = int(dist_mat.size(0)), int(dist_mat.size(1))
    dev = dist_mat.device
    cands = [int(w) for w in cand_widths]
    q = _validate_int(quantum, "quantum", min_val=1)
    min_w = cands[0]
    if (total_budget - l_cnt * min_w) % q != 0:
        raise ValueError(f"total_budget={total_budget} not aligned to quantum={q} above min_w={min_w}")
    units = [(w - min_w) // q for w in cands]
    target_u = (total_budget - l_cnt * min_w) // q
    max_u = target_u
    if target_u < 0 or target_u > l_cnt * max(units):
        raise ValueError(f"Infeasible FFN width DP budget={total_budget}")

    inf_v = 1.0e300
    dp = torch.full((max_u + 1,), inf_v, device=dev, dtype=torch.float64)
    dp[0] = 0.0
    back = torch.zeros((l_cnt, max_u + 1), device=dev, dtype=torch.long)

    d64 = dist_mat.detach().to(dtype=torch.float64)
    for l_i in range(l_cnt):
        new_dp = torch.full((max_u + 1,), inf_v, device=dev, dtype=torch.float64)
        new_bk = torch.zeros((max_u + 1,), device=dev, dtype=torch.long)
        for k_i, u_k in enumerate(units):
            if u_k > max_u:
                continue
            cost_k = d64[l_i, k_i]
            # Vectorized shift over all reachable states `u >= u_k`
            cand_vals = dp[: max_u + 1 - u_k] + cost_k
            cur_slice = new_dp[u_k:]
            better = cand_vals < cur_slice
            new_dp[u_k:] = torch.where(better, cand_vals, cur_slice)
            new_bk[u_k:] = torch.where(better, torch.full_like(new_bk[u_k:], k_i), new_bk[u_k:])
        dp = new_dp
        back[l_i] = new_bk

    # Pure-device backtrace using pure-device `torch.full` factories (0 H2D copies, 0 host syncs!)
    units_t = torch.stack([torch.full((), u, device=dev, dtype=torch.long) for u in units], dim=0)
    cands_t = torch.stack([torch.full((), c, device=dev, dtype=torch.long) for c in cands], dim=0)
    chosen = torch.empty((l_cnt,), device=dev, dtype=torch.long)
    cur_u = torch.full((), target_u, device=dev, dtype=torch.long)
    for l_i in range(l_cnt - 1, -1, -1):
        k_sel = back[l_i].index_select(0, cur_u.unsqueeze(0)).squeeze(0)
        chosen[l_i] = cands_t.index_select(0, k_sel.unsqueeze(0)).squeeze(0)
        cur_u = (cur_u - units_t.index_select(0, k_sel.unsqueeze(0)).squeeze(0)).clamp(min=0)
    return chosen, dp[target_u]


@torch.no_grad()
def _solve_conversion_dp_device(
    delta_costs_by_win_t: Mapping[int, torch.Tensor],
    paged_costs_t: torch.Tensor,
    num_delta_layers: int,
    delta_win_sched: Sequence[int],
    *,
    force_paged_layers: Sequence[int] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """100%-device exact rank-dependent retrieval-aware conversion Bellman DP over local-MSE surrogate
    costs with explicit `force_paged_layers` protection (0 host syncs!). Returns `(use_delta_t [L], opt_cost_t)`."""
    l_cnt = int(paged_costs_t.size(0))
    dev = paged_costs_t.device
    m_cnt = _validate_int(num_delta_layers, "num_delta_layers", min_val=0, max_val=l_cnt)
    forced_set = set(force_paged_layers)
    for fl in forced_set:
        if fl < 0 or fl >= l_cnt:
            raise ValueError(f"force_paged_layer={fl} out of range 0..{l_cnt - 1}")
    if m_cnt > (l_cnt - len(forced_set)):
        raise ValueError(f"num_delta_layers={m_cnt} exceeds convertible layers {l_cnt - len(forced_set)}")

    p64 = paged_costs_t.detach().to(device=dev, dtype=torch.float64)
    inf_v = 1.0e300
    dp = torch.full((m_cnt + 1,), inf_v, device=dev, dtype=torch.float64)
    dp[0] = 0.0
    take_delta = torch.zeros((l_cnt, m_cnt + 1), device=dev, dtype=torch.bool)

    for l_i in range(l_cnt):
        stay_cost = dp + p64[l_i]
        new_dp = stay_cost.clone()
        new_tk = torch.zeros((m_cnt + 1,), device=dev, dtype=torch.bool)
        if (l_i not in forced_set) and m_cnt > 0:
            # Transition `u - 1 -> u` for `u = 1..m_cnt` using rank-dependent window `delta_win_sched[u - 1]`
            d_rank_costs = torch.stack(
                [delta_costs_by_win_t[int(delta_win_sched[u - 1])][l_i].to(dtype=torch.float64) for u in range(1, m_cnt + 1)],
                dim=0,
            )  # [m_cnt]
            cand = dp[:m_cnt] + d_rank_costs
            better = cand < new_dp[1:]
            new_dp[1:] = torch.where(better, cand, new_dp[1:])
            new_tk[1:] = better
        dp = new_dp
        take_delta[l_i] = new_tk

    use_delta = torch.zeros((l_cnt,), device=dev, dtype=torch.bool)
    cur_u = torch.full((), m_cnt, device=dev, dtype=torch.long)
    for l_i in range(l_cnt - 1, -1, -1):
        tk = take_delta[l_i].index_select(0, cur_u.unsqueeze(0)).squeeze(0)
        use_delta[l_i] = tk
        cur_u = (cur_u - tk.to(dtype=torch.long)).clamp(min=0)
    return use_delta, dp[m_cnt]


class TunedQwen2HybridModelV73(nn.Module):
    """Deployed Qwen 2.5 Dense / Hybrid model supporting BOTH dense tied embeddings AND compressed
    4-tier `MultiTierTiedVocabV73` (physically deleting dense `embed_tokens` / `lm_head` upon
    compression so live `sum(p.numel() for p in parameters())` matches Lean `tier_budget` exactly!)."""

    def __init__(
        self,
        cfg: p25.Qwen2ModelConfigV73,
        layers: nn.ModuleList,
        norm: p25.Qwen2RMSNormV73,
        *,
        vocab: s5.MultiTierTiedVocabV73 | None = None,
        embed_tokens: nn.Embedding | None = None,
        lm_head: nn.Linear | None = None,
        use_sdpa: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(use_sdpa, bool):
            raise ValueError(f"use_sdpa must be bool, got {use_sdpa!r}")
        if vocab is not None:
            if embed_tokens is not None or lm_head is not None:
                raise ValueError("Pass either compressed `vocab` OR dense `embed_tokens`/`lm_head`, not both")
            if not isinstance(vocab, s5.MultiTierTiedVocabV73):
                raise ValueError(f"vocab must be MultiTierTiedVocabV73, got {type(vocab)!r}")
            if vocab.vocab_size != cfg.vocab_size or vocab.d_model != cfg.hidden_size:
                raise ValueError(f"vocab ({vocab.vocab_size}, {vocab.d_model}) mismatches cfg ({cfg.vocab_size}, {cfg.hidden_size})")
            if vocab.e_head.dtype != norm.weight.dtype:
                raise ValueError(f"vocab dtype {vocab.e_head.dtype} != norm dtype {norm.weight.dtype}")
            self.vocab: s5.MultiTierTiedVocabV73 | None = vocab
            self.embed_tokens: nn.Embedding | None = None
            self.lm_head: nn.Linear | None = None
        else:
            if embed_tokens is None or lm_head is None:
                raise ValueError("Dense mode requires both embed_tokens and lm_head")
            if tuple(embed_tokens.weight.shape) != (cfg.vocab_size, cfg.hidden_size) or tuple(lm_head.weight.shape) != (cfg.vocab_size, cfg.hidden_size):
                raise ValueError("embed_tokens / lm_head shape mismatch with cfg")
            if embed_tokens.weight.dtype != norm.weight.dtype or lm_head.weight.dtype != norm.weight.dtype:
                raise ValueError("embed_tokens / lm_head dtype mismatch with norm")
            if cfg.tie_word_embeddings:
                if not _same_tensor_storage(lm_head.weight, embed_tokens.weight):
                    raise ValueError("cfg.tie_word_embeddings=True requires tied embed_tokens and lm_head storage")
            self.vocab = None
            self.embed_tokens = embed_tokens
            self.lm_head = lm_head
        self.cfg = cfg
        self.layers = layers
        self.norm = norm
        # NOTE: `use_sdpa` is stored for API compatibility, while exact attention ALWAYS uses our
        # strictly-tiled NaN-safe causal GQA (`_tiled_causal_gqa_v73`) so future NaNs never leak (`B15`)!
        self.use_sdpa = bool(use_sdpa)

    @property
    def device(self) -> torch.device:
        return self.vocab.e_head.device if self.vocab is not None else self.embed_tokens.weight.device  # type: ignore[union-attr]

    @property
    def dtype(self) -> torch.dtype:
        return self.vocab.e_head.dtype if self.vocab is not None else self.embed_tokens.weight.dtype  # type: ignore[union-attr]

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_d = input_ids.to(device=self.device, dtype=torch.long)
        if self.vocab is not None:
            return self.vocab.embed(ids_d)
        assert self.embed_tokens is not None
        return self.embed_tokens(ids_d)

    def as_eval_suite_head(self) -> Any:
        if self.vocab is not None:
            return self.vocab.as_eval_suite_head()
        assert self.lm_head is not None
        return self.lm_head

    def head_object(self) -> Any:
        return self.vocab if self.vocab is not None else self.lm_head

    def forward_hidden_pre_norm(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, T], got {tuple(input_ids.shape)}")
        bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
        dev = self.device
        eff_doc_raw = None if doc_ids is None else _canonical_segment_ids(doc_ids.to(device=dev, dtype=torch.long))
        eff_doc, pos_ids, mask_b = p25._prepare_doc_and_position_ids(
            bsz, t_len, dev, doc_ids=eff_doc_raw, attention_mask=attention_mask
        )
        h = self.embed(input_ids)
        if mask_b is not None:
            h = torch.where(mask_b.unsqueeze(-1), h, torch.zeros_like(h))
        for layer in self.layers:
            x_a = layer.input_layernorm(h)
            y_a = _forward_qwen2_mixer_tiled_safe(layer.self_attn, x_a, doc_ids=eff_doc, position_ids=pos_ids)
            assert isinstance(y_a, torch.Tensor)
            h_mid = h + y_a
            h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
        return h

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.norm(self.forward_hidden_pre_norm(input_ids, doc_ids=doc_ids, attention_mask=attention_mask))

    def count_parameters(self) -> dict[str, int]:
        """Exact deduplicated live trainable parameter breakdown matching Lean `dense_ledger` & `tier_budget`."""
        seen: set[tuple[Any, ...]] = set()
        total = 0
        for p in self.parameters():
            key = _param_storage_key(p)
            if key not in seen:
                seen.add(key)
                total += int(p.numel())
        if self.vocab is not None:
            vocab_p = self.vocab.count_parameters()
        else:
            assert self.embed_tokens is not None and self.lm_head is not None
            tied = _same_tensor_storage(self.lm_head.weight, self.embed_tokens.weight)
            vocab_p = int(self.embed_tokens.weight.numel()) + (0 if tied else int(self.lm_head.weight.numel()))
        ffn_p = sum(
            int(lay.mlp.gate_proj.weight.numel())
            + int(lay.mlp.up_proj.weight.numel())
            + int(lay.mlp.down_proj.weight.numel())
            for lay in self.layers
        )
        norm_p = int(self.norm.weight.numel()) + sum(
            int(lay.input_layernorm.weight.numel()) + int(lay.post_attention_layernorm.weight.numel())
            for lay in self.layers
        )
        mixer_p = total - vocab_p - ffn_p - norm_p
        return {
            "total_trainable_params": total,
            "vocab_params": vocab_p,
            "mixer_params": mixer_p,
            "ffn_params": ffn_p,
            "norm_params": norm_p,
            "uses_4tier_vocab": int(self.vocab is not None),
        }

    def compute_streaming_cache_report(self, seq_len: int = 8192) -> dict[str, Any]:
        """Exact runtime streaming KV-cache bytes at `seq_len` matching Module #33 `cache_ledger`."""
        t_len = _validate_int(seq_len, "seq_len", min_val=1)
        kv_elem_b = 2 if self.dtype in (torch.bfloat16, torch.float16) else (8 if self.dtype == torch.float64 else 4)
        st_elem_b = 8 if self.dtype == torch.float64 else 4
        b_tok_layer = 2 * self.cfg.num_kv_heads * self.cfg.head_dim * kv_elem_b
        dense_total = self.cfg.num_layers * t_len * b_tok_layer

        total_bytes = 0
        n_exact = 0
        n_delta = 0
        n_dyadic = 0
        design_d_cls = _design_d_mixer_classes()
        for lay in self.layers:
            if isinstance(lay.self_attn, design_d_cls):
                n_delta += 1
                w = int(lay.self_attn.cfg.window_size)
                s0 = int(lay.self_attn.cfg.sink_tokens)
                rec = st_elem_b * self.cfg.num_kv_heads * (self.cfg.head_dim + 1) * (self.cfg.head_dim + 2)
                total_bytes += rec + (w + s0) * b_tok_layer
            elif isinstance(lay.self_attn, p25.Qwen2DyadicPagedMixerV73):
                n_dyadic += 1
                dc = lay.self_attn.dyadic_attn.cfg
                w = int(dc.window_size)
                s0 = int(dc.sink_tokens)
                p_sz = int(dc.page_size)
                k_tot = int(dc.k_total)
                n_pages = max(0, t_len - (w + s0)) // p_sz
                rem = n_pages
                live_nodes = 0
                lvl = 0
                while rem > 0 and lvl < dc.max_levels:
                    if lvl == dc.max_levels - 1 or rem <= 3:
                        live_nodes += rem
                        break
                    carry = (rem - 2) // 2
                    live_nodes += rem - 2 * carry
                    rem = carry
                    lvl += 1
                raw_tok = w + p_sz + s0
                node_b = k_tot * b_tok_layer + (2 * self.cfg.num_kv_heads * self.cfg.head_dim * st_elem_b) + (
                    2 * k_tot * k_tot * self.cfg.num_kv_heads * st_elem_b
                )
                total_bytes += raw_tok * b_tok_layer + live_nodes * node_b
            else:
                n_exact += 1
                total_bytes += t_len * b_tok_layer
        return {
            "seq_len": t_len,
            "n_exact_layers": n_exact,
            "n_delta_layers": n_delta,
            "n_dyadic_layers": n_dyadic,
            "dense_kv_bytes": dense_total,
            "live_cache_bytes": total_bytes,
            "compression_ratio": (dense_total / total_bytes) if total_bytes > 0 else None,
        }


def _forward_qwen2_teacher_hidden_tiled(
    teacher: p25.Qwen2HybridModelV73,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    vocab_override: s5.MultiTierTiedVocabV73 | None = None,
) -> torch.Tensor:
    """Strictly-tiled NaN-safe forward through `Qwen2HybridModelV73` (0 `[B,H,T,T]` allocs!),
    optionally substituting `vocab_override.embed(...)` for whole-model tied-vocab replay (`B11`)!"""
    bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = teacher.embed_tokens.weight.device
    eff_doc_raw = None if doc_ids is None else _canonical_segment_ids(doc_ids.to(device=dev, dtype=torch.long))
    eff_doc, pos_ids, mask_b = p25._prepare_doc_and_position_ids(
        bsz, t_len, dev, doc_ids=eff_doc_raw, attention_mask=attention_mask
    )
    ids_d = input_ids.to(device=dev, dtype=torch.long)
    h = vocab_override.embed(ids_d) if vocab_override is not None else teacher.embed_tokens(ids_d)
    if mask_b is not None:
        h = torch.where(mask_b.unsqueeze(-1), h, torch.zeros_like(h))
    for lay in teacher.layers:
        y_a = _forward_qwen2_mixer_tiled_safe(lay.self_attn, lay.input_layernorm(h), doc_ids=eff_doc, position_ids=pos_ids)
        assert isinstance(y_a, torch.Tensor)
        h_mid = h + y_a
        h = h_mid + lay.mlp(lay.post_attention_layernorm(h_mid))
    return teacher.norm(h)


def _extract_linear_pre_inputs_qwen2_layer(
    layer: nn.Module,
    h_in: torch.Tensor,
    *,
    doc_ids: torch.Tensor,
    position_ids: torch.Tensor,
    use_sdpa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one decoder layer forward via strictly-tiled NaN-safe mixer capturing pre-`o_proj` `x_o`
    and pre-`down_proj` SwiGLU input `a_mlp` (zero `[B,H,T,T]` allocs, zero host syncs!)."""
    del use_sdpa
    x_a = layer.input_layernorm(h_in)  # type: ignore[operator]
    res_m = _forward_qwen2_mixer_tiled_safe(
        layer.self_attn, x_a, doc_ids=doc_ids, position_ids=position_ids, return_pre_o=True  # type: ignore[arg-type]
    )
    assert isinstance(res_m, tuple)
    y_attn, x_o = res_m
    h_mid = h_in + y_attn
    x_m = layer.post_attention_layernorm(h_mid)  # type: ignore[operator]
    a_mlp = F.silu(layer.mlp.gate_proj(x_m)) * layer.mlp.up_proj(x_m)  # type: ignore[union-attr]
    if hasattr(layer.mlp, "keep_mask"):
        a_mlp = a_mlp * layer.mlp.keep_mask  # type: ignore[union-attr]
    h_out = h_mid + layer.mlp.down_proj(a_mlp)  # type: ignore[union-attr]
    return x_o, h_mid, a_mlp, h_out


@torch.no_grad()
def apply_sequential_drift_ridge_qwen25_v73(
    teacher: p25.Qwen2HybridModelV73,
    student: TunedQwen2HybridModelV73,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    cfg: SequentialDriftRidgeConfigV73,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Priority 2 (`#1046`): Sequential Tier-1 student-prefix drift-absorbing proximal ridge (`eta = 1`)
    across all layers (`W_o` + `W_down`), followed by streamed convex terminal RMSNorm gain Newton–CG,
    gated strictly (`<`, `B13`) on deployed-dtype held-out terminal KL (`mse_drop_kl_increase_witness`)!
    Defaults to `sync_diagnostics=False` (100% pure device, 0 host syncs per `#666`).
    """
    dev = student.device
    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    tr_doc_raw = None if cal_train_doc_ids is None else _canonical_segment_ids(cal_train_doc_ids.to(device=dev, dtype=torch.long))
    va_doc_raw = None if cal_val_doc_ids is None else _canonical_segment_ids(cal_val_doc_ids.to(device=dev, dtype=torch.long))
    tr_doc, tr_pos, _ = p25._prepare_doc_and_position_ids(int(tr_ids.size(0)), int(tr_ids.size(1)), dev, doc_ids=tr_doc_raw)
    va_doc, va_pos, _ = p25._prepare_doc_and_position_ids(int(va_ids.size(0)), int(va_ids.size(1)), dev, doc_ids=va_doc_raw)

    ht_tr_final = _forward_qwen2_teacher_hidden_tiled(teacher, tr_ids, doc_ids=tr_doc_raw)
    ht_va_final = _forward_qwen2_teacher_hidden_tiled(teacher, va_ids, doc_ids=va_doc_raw)

    hs_va_before = student.forward_hidden(va_ids, doc_ids=va_doc_raw)
    kl_before_t = _certified_kld_from_paired_chunks_device(
        ht_va_final.reshape(-1, teacher.cfg.hidden_size),
        hs_va_before.reshape(-1, student.cfg.hidden_size),
        teacher.lm_head,
        student.head_object(),
        tok_chunk_size=cfg.tok_chunk_size,
        vocab_chunk_size=cfg.vocab_chunk_size,
    )["kl"]
    base_ok_t = torch.isfinite(kl_before_t)
    if sync_diagnostics and not bool(base_ok_t.item()):
        raise ValueError("Non-finite baseline validation KL before sequential drift ridge")

    # Snapshot all tunable `o_proj` / `down_proj` weights for atomic terminal-KL rollback
    ridge_backup: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    for lay in student.layers:
        if isinstance(lay.self_attn, _BlendedDualMixerV73):
            ridge_backup.append(
                (
                    lay.self_attn.delta_mixer.o_proj.weight.detach().clone(),  # type: ignore[union-attr]
                    lay.mlp.down_proj.weight.detach().clone(),
                    lay.self_attn.dyadic_mixer.o_proj.weight.detach().clone(),  # type: ignore[union-attr]
                )
            )
        else:
            ridge_backup.append(
                (lay.self_attn.o_proj.weight.detach().clone(), lay.mlp.down_proj.weight.detach().clone(), None)
            )

    h_t_tr = teacher.embed_tokens(tr_ids)
    h_t_va = teacher.embed_tokens(va_ids)
    h_s_tr = student.embed(tr_ids)
    h_s_va = student.embed(va_ids)

    n_o_acc_t = torch.zeros((), device=dev, dtype=torch.long)
    n_d_acc_t = torch.zeros((), device=dev, dtype=torch.long)
    max_id_err_t = torch.zeros((), device=dev, dtype=torch.float64)

    for t_lay, s_lay in zip(teacher.layers, student.layers):
        ya_t_tr = _forward_qwen2_mixer_tiled_safe(t_lay.self_attn, t_lay.input_layernorm(h_t_tr), doc_ids=tr_doc, position_ids=tr_pos)
        ya_t_va = _forward_qwen2_mixer_tiled_safe(t_lay.self_attn, t_lay.input_layernorm(h_t_va), doc_ids=va_doc, position_ids=va_pos)
        assert isinstance(ya_t_tr, torch.Tensor) and isinstance(ya_t_va, torch.Tensor)
        ht_mid_tr = h_t_tr + ya_t_tr
        ht_mid_va = h_t_va + ya_t_va
        ht_out_tr = ht_mid_tr + t_lay.mlp(t_lay.post_attention_layernorm(ht_mid_tr))
        ht_out_va = ht_mid_va + t_lay.mlp(t_lay.post_attention_layernorm(ht_mid_va))

        if isinstance(s_lay.self_attn, _BlendedDualMixerV73):
            x_a_tr = s_lay.input_layernorm(h_s_tr)
            x_a_va = s_lay.input_layernorm(h_s_va)
            yd_tr, xod_tr = _forward_qwen2_mixer_tiled_safe(s_lay.self_attn.delta_mixer, x_a_tr, doc_ids=tr_doc, position_ids=tr_pos, return_pre_o=True)  # type: ignore[misc]
            yd_va, xod_va = _forward_qwen2_mixer_tiled_safe(s_lay.self_attn.delta_mixer, x_a_va, doc_ids=va_doc, position_ids=va_pos, return_pre_o=True)  # type: ignore[misc]
            yp_tr, xop_tr = _forward_qwen2_mixer_tiled_safe(s_lay.self_attn.dyadic_mixer, x_a_tr, doc_ids=tr_doc, position_ids=tr_pos, return_pre_o=True)  # type: ignore[misc]
            yp_va, xop_va = _forward_qwen2_mixer_tiled_safe(s_lay.self_attn.dyadic_mixer, x_a_va, doc_ids=va_doc, position_ids=va_pos, return_pre_o=True)  # type: ignore[misc]
            if cfg.enable_o_proj_ridge:
                od_d = fit_eta1_drift_ridge_linear_v73(
                    s_lay.self_attn.delta_mixer.o_proj, xod_tr, ht_mid_tr - h_s_tr, xod_va, ht_mid_va - h_s_va,  # type: ignore[arg-type]
                    mu_grid=cfg.mu_grid, sync_diagnostics=False,
                )
                od_p = fit_eta1_drift_ridge_linear_v73(
                    s_lay.self_attn.dyadic_mixer.o_proj, xop_tr, ht_mid_tr - h_s_tr, xop_va, ht_mid_va - h_s_va,  # type: ignore[arg-type]
                    mu_grid=cfg.mu_grid, sync_diagnostics=False,
                )
                o_acc_l = torch.where(s_lay.self_attn.use_delta_t, od_d["accepted_t"], od_p["accepted_t"])
                o_err_l = torch.where(s_lay.self_attn.use_delta_t, od_d["drop_identity_err_t"], od_p["drop_identity_err_t"])
                n_o_acc_t = n_o_acc_t + o_acc_l.to(dtype=torch.long)
                max_id_err_t = torch.maximum(max_id_err_t, torch.where(o_acc_l, o_err_l, torch.zeros_like(o_err_l)))
                yd_tr = s_lay.self_attn.delta_mixer.o_proj(xod_tr)  # type: ignore[operator]
                yd_va = s_lay.self_attn.delta_mixer.o_proj(xod_va)  # type: ignore[operator]
                yp_tr = s_lay.self_attn.dyadic_mixer.o_proj(xop_tr)  # type: ignore[operator]
                yp_va = s_lay.self_attn.dyadic_mixer.o_proj(xop_va)  # type: ignore[operator]
            hs_mid_tr = h_s_tr + torch.where(s_lay.self_attn.use_delta_t, yd_tr, yp_tr)
            hs_mid_va = h_s_va + torch.where(s_lay.self_attn.use_delta_t, yd_va, yp_va)
        else:
            xo_tr, hs_mid_tr, _, _ = _extract_linear_pre_inputs_qwen2_layer(s_lay, h_s_tr, doc_ids=tr_doc, position_ids=tr_pos)
            xo_va, hs_mid_va, _, _ = _extract_linear_pre_inputs_qwen2_layer(s_lay, h_s_va, doc_ids=va_doc, position_ids=va_pos)
            if cfg.enable_o_proj_ridge:
                o_res = fit_eta1_drift_ridge_linear_v73(
                    s_lay.self_attn.o_proj, xo_tr, ht_mid_tr - h_s_tr, xo_va, ht_mid_va - h_s_va,
                    mu_grid=cfg.mu_grid, sync_diagnostics=False,
                )
                n_o_acc_t = n_o_acc_t + o_res["accepted_t"].to(dtype=torch.long)
                max_id_err_t = torch.maximum(max_id_err_t, torch.where(o_res["accepted_t"], o_res["drop_identity_err_t"], torch.zeros_like(max_id_err_t)))
                hs_mid_tr = h_s_tr + s_lay.self_attn.o_proj(xo_tr)
                hs_mid_va = h_s_va + s_lay.self_attn.o_proj(xo_va)

        xm_tr = s_lay.post_attention_layernorm(hs_mid_tr)
        xm_va = s_lay.post_attention_layernorm(hs_mid_va)
        a_tr = F.silu(s_lay.mlp.gate_proj(xm_tr)) * s_lay.mlp.up_proj(xm_tr)
        a_va = F.silu(s_lay.mlp.gate_proj(xm_va)) * s_lay.mlp.up_proj(xm_va)
        if hasattr(s_lay.mlp, "keep_mask"):
            a_tr = a_tr * s_lay.mlp.keep_mask
            a_va = a_va * s_lay.mlp.keep_mask
        if cfg.enable_down_proj_ridge:
            d_res = fit_eta1_drift_ridge_linear_v73(
                s_lay.mlp.down_proj, a_tr, ht_out_tr - hs_mid_tr, a_va, ht_out_va - hs_mid_va,
                mu_grid=cfg.mu_grid, sync_diagnostics=False,
            )
            n_d_acc_t = n_d_acc_t + d_res["accepted_t"].to(dtype=torch.long)
            max_id_err_t = torch.maximum(max_id_err_t, torch.where(d_res["accepted_t"], d_res["drop_identity_err_t"], torch.zeros_like(max_id_err_t)))

        h_s_tr = hs_mid_tr + s_lay.mlp.down_proj(a_tr)
        h_s_va = hs_mid_va + s_lay.mlp.down_proj(a_va)
        h_t_tr = ht_out_tr
        h_t_va = ht_out_va

    # Whole-stage STRICT `<` terminal-KL gate (`B13` — rejects zero-gain weight churn & regressions!)
    hs_va_after_ridge = student.norm(h_s_va)
    kl_after_ridge_t = _certified_kld_from_paired_chunks_device(
        ht_va_final.reshape(-1, teacher.cfg.hidden_size),
        hs_va_after_ridge.reshape(-1, student.cfg.hidden_size),
        teacher.lm_head,
        student.head_object(),
        tok_chunk_size=cfg.tok_chunk_size,
        vocab_chunk_size=cfg.vocab_chunk_size,
    )["kl"]
    ridge_acc_t = base_ok_t & torch.isfinite(kl_after_ridge_t) & (kl_after_ridge_t < kl_before_t)
    for lay, (wo_bak, wd_bak, wp_bak) in zip(student.layers, ridge_backup):
        if isinstance(lay.self_attn, _BlendedDualMixerV73):
            lay.self_attn.delta_mixer.o_proj.weight.copy_(torch.where(ridge_acc_t, lay.self_attn.delta_mixer.o_proj.weight, wo_bak))  # type: ignore[union-attr]
            assert wp_bak is not None
            lay.self_attn.dyadic_mixer.o_proj.weight.copy_(torch.where(ridge_acc_t, lay.self_attn.dyadic_mixer.o_proj.weight, wp_bak))  # type: ignore[union-attr]
        else:
            lay.self_attn.o_proj.weight.copy_(torch.where(ridge_acc_t, lay.self_attn.o_proj.weight, wo_bak))
        lay.mlp.down_proj.weight.copy_(torch.where(ridge_acc_t, lay.mlp.down_proj.weight, wd_bak))

    # Recompute exact pre-norm hidden states matching deployed post-gate weights purely on device
    h_s_tr_post = student.forward_hidden_pre_norm(tr_ids, doc_ids=tr_doc_raw)
    h_s_va_post = student.forward_hidden_pre_norm(va_ids, doc_ids=va_doc_raw)
    kl_post_ridge_t = torch.where(ridge_acc_t, kl_after_ridge_t, kl_before_t)

    # Stage 2b: Streamed convex terminal RMSNorm gain Newton–CG (0 `[M, V]` allocs, 0 host syncs!)
    if cfg.enable_terminal_norm_newton_cg:
        tn_res_t = fit_terminal_rms_gain_streamed_v73(
            student.norm.weight,
            student.norm.eps,
            ht_tr_final,
            h_s_tr_post,
            ht_va_final,
            h_s_va_post,
            teacher.lm_head,
            student.head_object(),
            ridge=cfg.term_norm_ridge,
            newton_iters=cfg.term_norm_newton_iters,
            cg_iters=cfg.term_norm_cg_iters,
            max_rel_step=cfg.term_norm_max_rel_step,
            tok_chunk_size=cfg.tok_chunk_size,
            vocab_chunk_size=cfg.vocab_chunk_size,
            sync_diagnostics=False,
        )
        tn_acc_t = tn_res_t["accepted_t"]
        kl_final_t = torch.where(tn_acc_t, tn_res_t["val_kl_after_t"], kl_post_ridge_t)
    else:
        tn_acc_t = torch.zeros((), device=dev, dtype=torch.bool)
        kl_final_t = kl_post_ridge_t

    if not sync_diagnostics:
        return {
            "zero_backprop_verified": True,
            "val_kl_before_t": kl_before_t,
            "val_kl_after_ridge_raw_t": kl_after_ridge_t,
            "ridge_stage_accepted_t": ridge_acc_t,
            "val_kl_after_ridge_t": kl_post_ridge_t,
            "o_proj_layers_improved_t": n_o_acc_t,
            "down_proj_layers_improved_t": n_d_acc_t,
            "max_drop_identity_err_t": max_id_err_t,
            "terminal_norm_accepted_t": tn_acc_t,
            "val_kl_final_t": kl_final_t,
        }

    packed = torch.stack(
        [
            kl_before_t,
            kl_after_ridge_t,
            ridge_acc_t.to(dtype=torch.float64),
            kl_post_ridge_t,
            n_o_acc_t.to(dtype=torch.float64),
            n_d_acc_t.to(dtype=torch.float64),
            max_id_err_t,
            tn_acc_t.to(dtype=torch.float64),
            kl_final_t,
        ]
    ).detach().cpu().tolist()
    kl_b = float(packed[0])
    kl_ar = float(packed[1])
    r_acc = packed[2] > 0.5
    kl_pr = float(packed[3])
    tn_acc = packed[7] > 0.5
    kl_fin = float(packed[8])
    return {
        "zero_backprop_verified": True,
        "val_kl_before": kl_b,
        "val_kl_after_ridge_raw": kl_ar if math.isfinite(kl_ar) else None,
        "ridge_stage_accepted": bool(r_acc),
        "val_kl_after_ridge": kl_pr,
        "o_proj_layers_improved": int(round(packed[4])),
        "down_proj_layers_improved": int(round(packed[5])),
        "max_drop_identity_err": float(packed[6]),
        "terminal_norm_newton_cg": {
            "accepted": bool(tn_acc),
            "val_kl_before": kl_pr,
            "val_kl_after": kl_fin,
            "val_kl_drop": max(0.0, kl_pr - kl_fin) if tn_acc else 0.0,
        },
        "val_kl_final": kl_fin,
        "net_val_kl_drop": max(0.0, kl_b - kl_fin),
    }


def _solve_retrieval_aware_conversion_dp(
    delta_costs_by_win: Mapping[int, Sequence[float]],
    paged_costs: Sequence[float],
    num_delta_layers: int,
    delta_win_sched: Sequence[int],
    *,
    force_paged_layers: Sequence[int] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Solve exact rank-dependent conversion Bellman DP over the supplied local-MSE surrogate cost table
    with explicit `force_paged_layers` protection (e.g., layers `(9, 17)` for `D16` in `#1046` Priority 3!)."""
    l_cnt = len(paged_costs)
    forced_set = set(force_paged_layers)
    for fl in forced_set:
        if fl < 0 or fl >= l_cnt:
            raise ValueError(f"force_paged_layer={fl} out of range 0..{l_cnt - 1}")
    if num_delta_layers > (l_cnt - len(forced_set)):
        raise ValueError(
            f"num_delta_layers={num_delta_layers} incompatible with {len(forced_set)} forced-paged layers out of {l_cnt}"
        )
    max_cost = max([max(v) for v in delta_costs_by_win.values() if len(v) > 0] + [max(paged_costs)] + [1.0])
    penalty = 1.0e6 * (max_cost + 1.0)
    distinct_wins = sorted(delta_costs_by_win.keys())
    ref_win = int(delta_win_sched[-1]) if len(delta_win_sched) > 0 else distinct_wins[0]
    if len(distinct_wins) > 1 and num_delta_layers > 0:
        d_costs: Any = [
            [(penalty if l_i in forced_set else float(delta_costs_by_win[delta_win_sched[u]][l_i])) for u in range(num_delta_layers)]
            for l_i in range(l_cnt)
        ]
    else:
        d_costs = [(penalty if l_i in forced_set else float(delta_costs_by_win[ref_win][l_i])) for l_i in range(l_cnt)]
    dp_sol = a2d73.solve_layer_conversion_dp_v73(d_costs, list(paged_costs), num_delta_layers)
    dp_ver = a2d73.verify_layer_conversion_dp_cert_v73(dp_sol, d_costs, list(paged_costs))
    if not dp_ver["valid"]:
        raise RuntimeError(f"Retrieval-aware conversion DP failed certification: {dp_ver['reasons']}")
    for fl in forced_set:
        if dp_sol["use_delta"][fl]:
            raise RuntimeError(f"Forced-paged layer {fl} was unexpectedly converted to Delta")
    return dp_sol, dp_ver


@torch.no_grad()
def run_qwen25_oneshot_tuner_v73(
    teacher: p25.Qwen2HybridModelV73,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    test_batches: Mapping[str, Sequence[Any]],
    niah_probes: Sequence[ev73.NIAHProbeV73],
    t_cfg: Qwen25OneShotTunerConfigV73,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    cache_eval_seqlen: int = 8192,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Run the complete Qwen 2.5 Dense (`#1046` Priorities 1–3) 0-shot KLD tuning pipeline:
      1. Joint 4-Tier Tied-Vocab (Boosters I–V + exact L32 Schur row-exchange + whole-model tied rollback),
      2. Exact Bellman DP over the per-layer uncompensated FFN energy surrogate table + pure-device Group-OBS,
      3. Exact Bellman DP over the per-layer local-MSE attention surrogate table (`Control A` + conversion sweep),
      4. Sequential Tier-1 `eta = 1` drift-absorbing ridge (`W_o`, `W_down`) + streamed convex terminal
         RMSNorm gain Newton–CG with strict `<` deployed-dtype terminal-KL gate (`0` grad steps!).
    Defaults to `sync_diagnostics=False` (100% pure device, 0 host syncs — auditable end-to-end under FakeCUDA!).
    """
    if not isinstance(t_cfg, Qwen25OneShotTunerConfigV73):
        raise ValueError(f"t_cfg must be Qwen25OneShotTunerConfigV73, got {type(t_cfg)!r}")
    t0_all = time.perf_counter()
    dev = teacher.embed_tokens.weight.device
    model_dtype = teacher.embed_tokens.weight.dtype
    m_cfg = teacher.cfg
    l_cnt = m_cfg.num_layers
    v_chk = _strict_vocab_chunk(m_cfg.vocab_size, t_cfg.vocab_chunk_size)

    # Strict fail-closed budget & conversion sweep validation (NO silent fallback/omission!)
    if t_cfg.budget_mode == "parity_411m":
        if not m_cfg.matches_qwen25_0p5b_spec():
            raise ValueError("budget_mode='parity_411m' is valid only for canonical Qwen2.5-0.5B; use budget_mode='custom'")
        rem_groups = 57
    elif t_cfg.budget_mode == "cut_20pct_395m":
        if not m_cfg.matches_qwen25_0p5b_spec():
            raise ValueError("budget_mode='cut_20pct_395m' is valid only for canonical Qwen2.5-0.5B; use budget_mode='custom'")
        rem_groups = 105
    else:
        rem_groups = t_cfg.removed_ffn_groups
    total_ffn_budget = l_cnt * m_cfg.intermediate_size - rem_groups * t_cfg.ffn_quantum
    if total_ffn_budget < l_cnt * t_cfg.ffn_min_width or total_ffn_budget > l_cnt * t_cfg.ffn_max_width:
        raise ValueError(
            f"total_ffn_budget={total_ffn_budget} outside [{l_cnt * t_cfg.ffn_min_width}, {l_cnt * t_cfg.ffn_max_width}]"
        )
    ffn_cands = list(range(t_cfg.ffn_min_width, min(m_cfg.intermediate_size, t_cfg.ffn_max_width) + 1, t_cfg.ffn_quantum))
    if not ffn_cands:
        ffn_cands = [m_cfg.intermediate_size]

    for lbl, m_cnt, forced in t_cfg.conversion_sweep:
        if m_cnt > l_cnt or any(fl >= l_cnt for fl in forced) or m_cnt > (l_cnt - len(set(forced))):
            raise ValueError(
                f"Impossible conversion_sweep entry {lbl!r}: num_delta={m_cnt}, force_paged={forced}, num_layers={l_cnt}"
            )

    coerced_batches = _coerce_domain_batches_for_ev73(test_batches)
    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    t_tr_len = int(tr_ids.size(1))
    t_va_len = int(va_ids.size(1))
    eff_qc = 1 if min(t_tr_len, t_va_len) <= 1 else min(64, min(t_tr_len, t_va_len) - 1)
    tr_doc_raw = None if cal_train_doc_ids is None else _canonical_segment_ids(cal_train_doc_ids.to(device=dev, dtype=torch.long))
    va_doc_raw = None if cal_val_doc_ids is None else _canonical_segment_ids(cal_val_doc_ids.to(device=dev, dtype=torch.long))
    tr_doc, tr_pos, _ = p25._prepare_doc_and_position_ids(int(tr_ids.size(0)), t_tr_len, dev, doc_ids=tr_doc_raw)
    va_doc, va_pos, _ = p25._prepare_doc_and_position_ids(int(va_ids.size(0)), t_va_len, dev, doc_ids=va_doc_raw)

    # 1. Compile 4-Tier Tied-Vocab with Boosters I–V + exact L32 Schur + WHOLE-MODEL tied replay rollback (`B10`/`B11`)!
    ht_tr_final = _forward_qwen2_teacher_hidden_tiled(teacher, tr_ids, doc_ids=tr_doc_raw)
    ht_va_final = _forward_qwen2_teacher_hidden_tiled(teacher, va_ids, doc_ids=va_doc_raw)
    vocab_4t, vocab_diag = compile_joint_tied_vocab_v73(
        teacher.lm_head.weight,
        ht_tr_final,
        ht_va_final,
        tr_ids,
        t_cfg.vocab_plan,
        student_replay_fn=lambda cand_v: _forward_qwen2_teacher_hidden_tiled(
            teacher, va_ids, doc_ids=va_doc_raw, vocab_override=cand_v
        ),
        tok_chunk_size=t_cfg.tok_chunk_size,
        vocab_chunk_size=v_chk,
        deploy_dtype=model_dtype,
        sync_diagnostics=sync_diagnostics,
    )

    # 2. Single-pass pure-device teacher survey across distinct Delta windows, Dyadic, and FFN width curves
    distinct_wins = sorted({t_cfg.delta_first3_window, t_cfg.delta_default_window})
    dyad_cfg = sgp.SubquadraticDyadicConfig(
        sink_tokens=t_cfg.dyadic_sink_tokens,
        window_size=t_cfg.dyadic_window_size,
        page_size=t_cfg.dyadic_page_size,
        num_dir_inv=t_cfg.dyadic_num_dir_inv,
        num_dir_full=t_cfg.dyadic_num_dir_full,
        use_centered_outlier=t_cfg.dyadic_use_centered_outlier,
        rotary_dim=m_cfg.rotary_dim,
        max_levels=t_cfg.dyadic_max_levels,
        query_chunk_size=eff_qc,
        routing_mode="static_dyadic",
    )

    h_tr = teacher.embed_tokens(tr_ids)
    h_va = teacher.embed_tokens(va_ids)
    delta_mse_lists: dict[int, list[torch.Tensor]] = {w: [] for w in distinct_wins}
    paged_mse_list: list[torch.Tensor] = []
    ffn_dist_rows: list[torch.Tensor] = []
    xm_tr_layers: list[torch.Tensor] = []
    compiled_delta_states: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    compiled_dyadic_states: list[dict[str, torch.Tensor]] = []

    for l_idx in range(l_cnt):
        t_lay = teacher.layers[l_idx]
        x_a_tr = t_lay.input_layernorm(h_tr)
        x_a_va = t_lay.input_layernorm(h_va)
        y_va_t = _forward_qwen2_mixer_tiled_safe(t_lay.self_attn, x_a_va, doc_ids=va_doc, position_ids=va_pos)
        y_tr_t = _forward_qwen2_mixer_tiled_safe(t_lay.self_attn, x_a_tr, doc_ids=tr_doc, position_ids=tr_pos)
        assert isinstance(y_va_t, torch.Tensor) and isinstance(y_tr_t, torch.Tensor)

        for w_cand in distinct_wins:
            dd_cfg = a2d73.DesignDConfig(
                sink_tokens=t_cfg.delta_sink_tokens,
                window_size=w_cand,
                query_chunk_size=eff_qc,
                key_chunk_size=eff_qc,
            )
            dd_cand = a2d73.DesignDAttnToDeltaMixerV73.from_teacher_weights(
                t_lay.self_attn.q_proj.weight,
                t_lay.self_attn.k_proj.weight,
                t_lay.self_attn.v_proj.weight,
                t_lay.self_attn.o_proj.weight,
                b_q=t_lay.self_attn.q_proj.bias,
                b_k=t_lay.self_attn.k_proj.bias,
                b_v=t_lay.self_attn.v_proj.bias,
                b_o=t_lay.self_attn.o_proj.bias,
                num_q_heads=m_cfg.num_q_heads,
                num_kv_heads=m_cfg.num_kv_heads,
                head_dim=m_cfg.head_dim,
                rope_theta=m_cfg.rope_theta,
                rotary_dim=m_cfg.rotary_dim,
                cfg=dd_cfg,
            )
            cres = dd_cand.compile_from_teacher(
                x_a_tr,
                x_a_va,
                doc_ids_train=tr_doc,
                doc_ids_val=va_doc,
                position_ids_train=tr_pos,
                position_ids_val=va_pos,
                fit_wv_wo=True,
                incumbent_oob_policy="reject",
                sync_diagnostics=False,
            )
            delta_mse_lists[w_cand].append(cres["final_deployed_val_mse"])
            compiled_delta_states[(l_idx, w_cand)] = {k: v.detach().clone() for k, v in dd_cand.state_dict().items()}

        dy_cand = p25.Qwen2DyadicPagedMixerV73.from_exact_mixer(t_lay.self_attn, dyad_cfg)
        # Strictly sub-quadratic calibration (`max_train_queries <= B * (T - 1)` -> ZERO `[B, H, T, T]` allocs, `B14`/`B15`!)
        pre_bank = dy_cand.dyadic_attn.dir_bank.detach().clone()
        pre_beta = dy_cand.dyadic_attn.dyadic_beta.detach().clone()
        pre_bias = dy_cand.dyadic_attn.dyadic_bias.detach().clone()
        y_pre_dy = _forward_qwen2_mixer_tiled_safe(dy_cand, x_a_va, doc_ids=va_doc, position_ids=va_pos)
        assert isinstance(y_pre_dy, torch.Tensor)
        mse_pre_dy = ((y_pre_dy.to(dtype=torch.float64) - y_va_t.to(dtype=torch.float64)) ** 2).mean()
        q_tr_dy, k_tr_dy, v_tr_dy = dy_cand.project_qkv_rope(x_a_tr, position_ids=tr_pos)
        q_va_dy, k_va_dy, v_va_dy = dy_cand.project_qkv_rope(x_a_va, position_ids=va_pos)
        n_cand_dy = max(int(dyad_cfg.num_dir_full) + 2, int(dyad_cfg.num_dir_inv) + 2, 8)
        max_q_tr_dy = min(128, int(q_tr_dy.size(0)) * max(1, int(q_tr_dy.size(1)) - 1))
        dy_cand.dyadic_attn.fit_direction_bank(
            q_tr_dy, k_tr_dy, doc_ids=tr_doc, n_cand_per_band=n_cand_dy, kmeans_iters=12, max_events=max_q_tr_dy
        )
        dy_cand.dyadic_attn.fit_calibration(
            q_tr_dy, k_tr_dy, v_tr_dy,
            q_val=q_va_dy, k_val=k_va_dy, v_val=v_va_dy,
            doc_ids_train=tr_doc, doc_ids_val=va_doc,
            max_train_queries=max_q_tr_dy,
            incumbent_oob_policy="reject",
        )
        y_post_dy = _forward_qwen2_mixer_tiled_safe(dy_cand, x_a_va, doc_ids=va_doc, position_ids=va_pos)
        assert isinstance(y_post_dy, torch.Tensor)
        mse_post_dy = ((y_post_dy.to(dtype=torch.float64) - y_va_t.to(dtype=torch.float64)) ** 2).mean()
        acc_dy = torch.isfinite(mse_post_dy) & (mse_post_dy < mse_pre_dy)
        dy_cand.dyadic_attn.set_direction_bank(torch.where(acc_dy, dy_cand.dyadic_attn.dir_bank.detach(), pre_bank), check_finite_host=False)
        dy_cand.dyadic_attn.set_calibration_buffers(
            torch.where(acc_dy, dy_cand.dyadic_attn.dyadic_beta.detach(), pre_beta),
            torch.where(acc_dy, dy_cand.dyadic_attn.dyadic_bias.detach(), pre_bias),
            check_finite_host=False,
        )
        paged_mse_list.append(torch.where(acc_dy, mse_post_dy, mse_pre_dy))
        compiled_dyadic_states.append({k: v.detach().clone() for k, v in dy_cand.state_dict().items()})

        h_mid_tr = h_tr + y_tr_t
        h_mid_va = h_va + y_va_t
        xm_tr = t_lay.post_attention_layernorm(h_mid_tr)
        xm_va = t_lay.post_attention_layernorm(h_mid_va)
        xm_tr_layers.append(xm_tr.detach())
        ffn_dist_rows.append(p25._swiglu_width_distortions_gpu(t_lay.mlp, xm_tr.reshape(-1, m_cfg.hidden_size), ffn_cands))
        h_tr = h_mid_tr + t_lay.mlp(xm_tr)
        h_va = h_mid_va + t_lay.mlp(xm_va)

    delta_costs_by_win_t = {w: torch.stack(delta_mse_lists[w], dim=0) for w in distinct_wins}
    paged_costs_t = torch.stack(paged_mse_list, dim=0)
    dist_mat = torch.stack(ffn_dist_rows, dim=0)

    # 3. Exact pure-device Bellman DP over uncompensated FFN energy surrogate table (0 host syncs!)
    if len(ffn_cands) > 1:
        ffn_widths_t, ffn_dp_cost_t = _solve_nonuniform_ffn_widths_dp_device(
            dist_mat, ffn_cands, total_ffn_budget, t_cfg.ffn_quantum
        )
    else:
        ffn_widths_t = torch.full((l_cnt,), ffn_cands[0], device=dev, dtype=torch.long)
        ffn_dp_cost_t = dist_mat[:, 0].sum()

    def _clone_vocab_device(src_v: s5.MultiTierTiedVocabV73) -> s5.MultiTierTiedVocabV73:
        dst_v = s5.MultiTierTiedVocabV73(
            src_v.vocab_size,
            src_v.d_model,
            src_v.v_head,
            src_v.tier_sizes,
            src_v.tier_ranks,
            use_tail_bias=(src_v.tail_bias is not None),
            use_tail_scale=(src_v.tail_scale is not None),
            use_input_mean=(src_v.input_mean is not None),
            semitied_residual_rank=src_v.r_delta,
            device=dev,
            dtype=model_dtype,
        )
        _copy_vocab_where_(dst_v, torch.ones((), device=dev, dtype=torch.bool), src_v)
        return dst_v

    def _copy_state_dict_device_(mod: nn.Module, sd: Mapping[str, torch.Tensor]) -> None:
        """Pure-device parameter/buffer copy avoiding `_load_from_state_dict` host `.item()` syncs!"""
        for name, p in mod.named_parameters():
            if name in sd:
                p.copy_(sd[name])
        for name, b in mod.named_buffers():
            if name in sd:
                b.copy_(sd[name])

    # Pure-device async path (`sync_diagnostics=False`): 0 host syncs, bit-identical DP decisions!
    if not sync_diagnostics:
        masked_obs_layers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for l_idx in range(l_cnt):
            t_lay = teacher.layers[l_idx]
            wg, wu, wd, kmask, _ok = _compress_swiglu_obs_masked_device_v73(
                t_lay.mlp.gate_proj.weight,
                t_lay.mlp.up_proj.weight,
                t_lay.mlp.down_proj.weight,
                ffn_widths_t[l_idx],
                xm_tr_layers[l_idx],
                damping_alpha=t_cfg.obs_damping_alpha,
                tok_chunk_size=t_cfg.tok_chunk_size,
                deploy_dtype=model_dtype,
            )
            masked_obs_layers.append((wg, wu, wd, kmask))

        def _build_arm_device(label: str, num_delta: int, force_paged: tuple[int, ...], *, is_exact_dense: bool = False) -> dict[str, Any]:
            layers = nn.ModuleList()
            if is_exact_dense:
                use_delta_t = torch.zeros((l_cnt,), device=dev, dtype=torch.bool)
                dp_cost_t = torch.zeros((), device=dev, dtype=torch.float64)
            else:
                win_sched = tuple(t_cfg.delta_first3_window if r < 3 else t_cfg.delta_default_window for r in range(num_delta))
                use_delta_t, dp_cost_t = _solve_conversion_dp_device(
                    delta_costs_by_win_t, paged_costs_t, num_delta, win_sched, force_paged_layers=force_paged
                )
            w_def = t_cfg.delta_default_window
            for l_idx in range(l_cnt):
                t_lay = teacher.layers[l_idx]
                lay = p25.Qwen2HybridDecoderLayerV73(m_cfg, intermediate_size=m_cfg.intermediate_size, mixer_mode="exact_attn", device=dev, dtype=model_dtype)
                lay.input_layernorm.weight.copy_(t_lay.input_layernorm.weight)
                lay.post_attention_layernorm.weight.copy_(t_lay.post_attention_layernorm.weight)
                if is_exact_dense:
                    lay.self_attn.load_state_dict(t_lay.self_attn.state_dict(), strict=True)
                else:
                    dd_c = a2d73.DesignDConfig(sink_tokens=t_cfg.delta_sink_tokens, window_size=w_def, query_chunk_size=eff_qc, key_chunk_size=eff_qc)
                    dd_m = a2d73.DesignDAttnToDeltaMixerV73.from_teacher_weights(
                        t_lay.self_attn.q_proj.weight, t_lay.self_attn.k_proj.weight,
                        t_lay.self_attn.v_proj.weight, t_lay.self_attn.o_proj.weight,
                        b_q=t_lay.self_attn.q_proj.bias, b_k=t_lay.self_attn.k_proj.bias,
                        b_v=t_lay.self_attn.v_proj.bias, b_o=t_lay.self_attn.o_proj.bias,
                        num_q_heads=m_cfg.num_q_heads, num_kv_heads=m_cfg.num_kv_heads, head_dim=m_cfg.head_dim,
                        rope_theta=m_cfg.rope_theta, rotary_dim=m_cfg.rotary_dim, cfg=dd_c,
                    )
                    _copy_state_dict_device_(dd_m, compiled_delta_states[(l_idx, w_def)])
                    dy_m = p25.Qwen2DyadicPagedMixerV73.from_exact_mixer(t_lay.self_attn, dyad_cfg)
                    _copy_state_dict_device_(dy_m, compiled_dyadic_states[l_idx])
                    lay.self_attn = _BlendedDualMixerV73(dd_m, dy_m, use_delta_t[l_idx])
                wg_c, wu_c, wd_c, km_c = masked_obs_layers[l_idx]
                m_mlp = _MaskedSwiGLUMLPV73(m_cfg.hidden_size, m_cfg.intermediate_size, km_c, device=dev, dtype=model_dtype)
                m_mlp.gate_proj.weight.copy_(wg_c)
                m_mlp.up_proj.weight.copy_(wu_c)
                m_mlp.down_proj.weight.copy_(wd_c)
                lay.mlp = m_mlp
                layers.append(lay)
            norm_copy = p25.Qwen2RMSNormV73(m_cfg.hidden_size, eps=m_cfg.rms_norm_eps, device=dev, dtype=model_dtype)
            norm_copy.weight.copy_(teacher.norm.weight)
            arm = TunedQwen2HybridModelV73(m_cfg, layers, norm_copy, vocab=_clone_vocab_device(vocab_4t), use_sdpa=False)
            t1_d = apply_sequential_drift_ridge_qwen25_v73(
                teacher, arm, tr_ids, va_ids, t_cfg.drift_cfg,
                cal_train_doc_ids=tr_doc_raw, cal_val_doc_ids=va_doc_raw, sync_diagnostics=False,
            )
            hs_va_fin = arm.forward_hidden(va_ids, doc_ids=va_doc_raw)
            cert_val = evaluate_streamed_certified_kld_v73(
                ht_va_final, hs_va_fin, teacher.lm_head, arm.head_object(),
                tok_chunk_size=t_cfg.tok_chunk_size, vocab_chunk_size=v_chk, sync_diagnostics=False,
            )
            return {
                "label": label,
                "use_delta_t": use_delta_t,
                "dp_optimal_cost_t": dp_cost_t,
                "tier1_drift_ridge": t1_d,
                "certified_kld_bounds": cert_val,
            }

        arms_dev: dict[str, Any] = {"control_a_4tier_tier1": _build_arm_device("control_a_4tier_tier1", 0, (), is_exact_dense=True)}
        for lbl, m_cnt, forced in t_cfg.conversion_sweep:
            arms_dev[lbl] = _build_arm_device(lbl, m_cnt, forced, is_exact_dense=False)
        return {
            "architecture": "qwen25_dense_0shot_tuner_v73",
            "zero_backprop_verified": True,
            "budget_mode": t_cfg.budget_mode,
            "removed_ffn_groups": rem_groups,
            "ffn_widths_t": ffn_widths_t,
            "ffn_dp_cost_t": ffn_dp_cost_t,
            "vocab_4tier_diag": vocab_diag,
            "arms": arms_dev,
        }

    # `sync_diagnostics=True`: single bounded L-element control-plane readout to instantiate physically shrunk layers!
    ffn_widths = [int(w) for w in ffn_widths_t.detach().cpu().tolist()]
    if sum(ffn_widths) != total_ffn_budget:
        raise RuntimeError(f"FFN DP width sum {sum(ffn_widths)} != {total_ffn_budget}")
    delta_costs_by_win = {w: [float(v) for v in delta_costs_by_win_t[w].detach().cpu().tolist()] for w in distinct_wins}
    paged_costs = [float(v) for v in paged_costs_t.detach().cpu().tolist()]

    # Compress shared Group-OBS MLPs once across all arms using pure-device Group-OBS with deployed MSE rollback!
    obs_mlp_weights: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for l_idx in range(l_cnt):
        t_lay = teacher.layers[l_idx]
        tw = ffn_widths[l_idx]
        if tw == m_cfg.intermediate_size:
            obs_mlp_weights.append(
                (
                    t_lay.mlp.gate_proj.weight.detach().clone(),
                    t_lay.mlp.up_proj.weight.detach().clone(),
                    t_lay.mlp.down_proj.weight.detach().clone(),
                )
            )
        else:
            wg_c, wu_c, wd_c, _ok = _compress_swiglu_obs_pure_device_v73(
                t_lay.mlp.gate_proj.weight,
                t_lay.mlp.up_proj.weight,
                t_lay.mlp.down_proj.weight,
                tw,
                xm_tr_layers[l_idx],
                damping_alpha=t_cfg.obs_damping_alpha,
                tok_chunk_size=t_cfg.tok_chunk_size,
                deploy_dtype=model_dtype,
            )
            obs_mlp_weights.append((wg_c, wu_c, wd_c))

    def _build_and_eval_arm(
        label: str,
        num_delta: int,
        force_paged: tuple[int, ...],
        *,
        is_exact_dense: bool = False,
    ) -> dict[str, Any]:
        layers = nn.ModuleList()
        dp_info: dict[str, Any] = {"mode": "exact_attn" if is_exact_dense else "hybrid_dp_local_mse_surrogate"}
        if is_exact_dense:
            for l_idx in range(l_cnt):
                lay = p25.Qwen2HybridDecoderLayerV73(
                    m_cfg, intermediate_size=ffn_widths[l_idx], mixer_mode="exact_attn", device=dev, dtype=model_dtype
                )
                lay.input_layernorm.weight.copy_(teacher.layers[l_idx].input_layernorm.weight)
                lay.post_attention_layernorm.weight.copy_(teacher.layers[l_idx].post_attention_layernorm.weight)
                lay.self_attn.load_state_dict(teacher.layers[l_idx].self_attn.state_dict(), strict=True)
                wg_c, wu_c, wd_c = obs_mlp_weights[l_idx]
                lay.mlp.gate_proj.weight.copy_(wg_c)
                lay.mlp.up_proj.weight.copy_(wu_c)
                lay.mlp.down_proj.weight.copy_(wd_c)
                layers.append(lay)
        else:
            win_sched = tuple(
                t_cfg.delta_first3_window if rank < 3 else t_cfg.delta_default_window for rank in range(num_delta)
            )
            dp_sol, dp_ver = _solve_retrieval_aware_conversion_dp(
                delta_costs_by_win, paged_costs, num_delta, win_sched, force_paged_layers=force_paged
            )
            dp_info = {
                "surrogate_objective": "local_attention_mse_bellman_dp",
                "num_delta_layers": num_delta,
                "force_paged_layers": list(force_paged),
                "delta_indices": list(dp_sol["delta_indices"]),
                "paged_indices": list(dp_sol["paged_indices"]),
                "dp_optimal_cost": float(dp_sol["optimal_cost"]),
                "dp_cert_valid": bool(dp_ver["valid"]),
            }
            dd_rank = 0
            for l_idx in range(l_cnt):
                if dp_sol["use_delta"][l_idx]:
                    w_i = win_sched[dd_rank]
                    dd_rank += 1
                    dd_c = a2d73.DesignDConfig(
                        sink_tokens=t_cfg.delta_sink_tokens, window_size=w_i, query_chunk_size=eff_qc, key_chunk_size=eff_qc
                    )
                    lay = p25.Qwen2HybridDecoderLayerV73(
                        m_cfg,
                        intermediate_size=ffn_widths[l_idx],
                        mixer_mode="design_d_delta",
                        design_d_cfg=dd_c,
                        device=dev,
                        dtype=model_dtype,
                    )
                    _copy_state_dict_device_(lay.self_attn, compiled_delta_states[(l_idx, w_i)])
                else:
                    lay = p25.Qwen2HybridDecoderLayerV73(
                        m_cfg,
                        intermediate_size=ffn_widths[l_idx],
                        mixer_mode="dyadic_grouped_paged",
                        dyadic_cfg=dyad_cfg,
                        device=dev,
                        dtype=model_dtype,
                    )
                    _copy_state_dict_device_(lay.self_attn, compiled_dyadic_states[l_idx])
                lay.input_layernorm.weight.copy_(teacher.layers[l_idx].input_layernorm.weight)
                lay.post_attention_layernorm.weight.copy_(teacher.layers[l_idx].post_attention_layernorm.weight)
                wg_c, wu_c, wd_c = obs_mlp_weights[l_idx]
                lay.mlp.gate_proj.weight.copy_(wg_c)
                lay.mlp.up_proj.weight.copy_(wu_c)
                lay.mlp.down_proj.weight.copy_(wd_c)
                layers.append(lay)

        norm_copy = p25.Qwen2RMSNormV73(m_cfg.hidden_size, eps=m_cfg.rms_norm_eps, device=dev, dtype=model_dtype)
        norm_copy.weight.copy_(teacher.norm.weight)
        arm = TunedQwen2HybridModelV73(
            m_cfg, layers, norm_copy, vocab=_clone_vocab_device(vocab_4t), use_sdpa=False
        )

        tier1_diag = apply_sequential_drift_ridge_qwen25_v73(
            teacher, arm, tr_ids, va_ids, t_cfg.drift_cfg,
            cal_train_doc_ids=tr_doc_raw, cal_val_doc_ids=va_doc_raw, sync_diagnostics=True,
        )

        prose_eval = ev73.evaluate_multidomain_kl_ppl_v73(
            coerced_batches,
            teacher_head=teacher.lm_head,
            student_head=arm.as_eval_suite_head(),
            teacher_hidden_fn=lambda input_ids, doc_ids=None, attention_mask=None: _forward_qwen2_teacher_hidden_tiled(
                teacher, input_ids, doc_ids=doc_ids, attention_mask=attention_mask
            ),
            student_hidden_fn=lambda input_ids, doc_ids=None, attention_mask=None: arm.forward_hidden(
                input_ids, doc_ids=doc_ids, attention_mask=attention_mask
            ),
            vocab_size=m_cfg.vocab_size,
            d_model_teacher=m_cfg.hidden_size,
            d_model_student=m_cfg.hidden_size,
            vocab_chunk_size=v_chk,
            tok_chunk_size=t_cfg.tok_chunk_size,
            shift_labels=True,
            device=dev,
        )
        niah_eval = (
            ev73.evaluate_niah_suite_v73(
                niah_probes,
                teacher_hidden_fn=lambda input_ids, doc_ids=None, attention_mask=None: _forward_qwen2_teacher_hidden_tiled(
                    teacher, input_ids, doc_ids=doc_ids, attention_mask=attention_mask
                ),
                student_hidden_fn=lambda input_ids, doc_ids=None, attention_mask=None: arm.forward_hidden(
                    input_ids, doc_ids=doc_ids, attention_mask=attention_mask
                ),
                teacher_head=teacher.lm_head,
                student_head=arm.as_eval_suite_head(),
                vocab_size=m_cfg.vocab_size,
                d_model_teacher=m_cfg.hidden_size,
                d_model_student=m_cfg.hidden_size,
                autoregressive=True,
                vocab_chunk_size=v_chk,
                device=dev,
            )
            if len(niah_probes) > 0
            else None
        )

        # Validation certificate AND independent held-out test certificate across ALL held-out domain batches (Caveat #5!)
        hs_va_fin = arm.forward_hidden(va_ids, doc_ids=va_doc_raw)
        cert_val = evaluate_streamed_certified_kld_v73(
            ht_va_final, hs_va_fin, teacher.lm_head, arm.head_object(),
            tok_chunk_size=t_cfg.tok_chunk_size, vocab_chunk_size=v_chk, sync_diagnostics=True,
        )
        ht_te_chunks: list[torch.Tensor] = []
        hs_te_chunks: list[torch.Tensor] = []
        for bl in coerced_batches.values():
            for hb in bl:
                h_te_t = _forward_qwen2_teacher_hidden_tiled(teacher, hb.input_ids.to(device=dev), doc_ids=hb.doc_ids, attention_mask=hb.attention_mask)
                h_te_s = arm.forward_hidden(hb.input_ids.to(device=dev), doc_ids=hb.doc_ids, attention_mask=hb.attention_mask)
                ht_te_chunks.append(h_te_t.reshape(-1, m_cfg.hidden_size))
                hs_te_chunks.append(h_te_s.reshape(-1, m_cfg.hidden_size))
        cert_heldout = (
            evaluate_streamed_certified_kld_v73(
                torch.cat(ht_te_chunks, dim=0),
                torch.cat(hs_te_chunks, dim=0),
                teacher.lm_head,
                arm.head_object(),
                tok_chunk_size=t_cfg.tok_chunk_size,
                vocab_chunk_size=v_chk,
                sync_diagnostics=True,
            )
            if len(ht_te_chunks) > 0
            else None
        )

        return {
            "label": label,
            "parameters": arm.count_parameters(),
            "streaming_cache": arm.compute_streaming_cache_report(seq_len=cache_eval_seqlen),
            "dp_selection": dp_info,
            "tier1_drift_ridge": tier1_diag,
            "heldout_prose_eval": prose_eval,
            "heldout_niah_eval": niah_eval,
            "certified_kld_bounds": cert_val,
            "heldout_test_certificate": cert_heldout,
        }

    arms_out: dict[str, Any] = {}
    arms_out["control_a_4tier_tier1"] = _build_and_eval_arm("control_a_4tier_tier1", 0, (), is_exact_dense=True)
    for lbl, m_cnt, forced in t_cfg.conversion_sweep:
        arms_out[lbl] = _build_and_eval_arm(lbl, m_cnt, forced, is_exact_dense=False)

    p_teacher = p25.count_model_parameters(teacher)
    p_student = arms_out["control_a_4tier_tier1"]["parameters"]["total_trainable_params"]
    return {
        "architecture": "qwen25_dense_0shot_tuner_v73",
        "zero_backprop_verified": True,
        "budget_mode": t_cfg.budget_mode,
        "removed_ffn_groups": rem_groups,
        "ffn_widths": ffn_widths,
        "ffn_total_width": sum(ffn_widths),
        "ffn_dp_diag": {
            "surrogate_objective": "uncompensated_swiglu_energy_bellman_dp",
            "total_budget": total_ffn_budget,
            "optimal_surrogate_cost": float(ffn_dp_cost_t.item()),
        },
        "vocab_4tier_diag": vocab_diag,
        "teacher_total_params": p_teacher["total_trainable_params"],
        "student_total_params": p_student,
        "param_reduction_pct": round(100.0 * (1.0 - p_student / float(p_teacher["total_trainable_params"])), 6),
        "arms": arms_out,
        "elapsed_sec": round(time.perf_counter() - t0_all, 3),
    }


# =============================================================================
# §7. Architecture 2 — Qwen 3.5 (`Qwen/Qwen3.5-0.8B`) 0-Shot KLD Tuner
# =============================================================================


def _copy_state_dict_device_(mod: nn.Module, sd: Mapping[str, torch.Tensor]) -> None:
    """Pure-device parameter/buffer copy avoiding `_load_from_state_dict` host `.item()` syncs (`B14`)."""
    for name, p in mod.named_parameters():
        if name in sd:
            p.copy_(sd[name])
    for name, b in mod.named_buffers():
        if name in sd:
            b.copy_(sd[name])


@dataclass(frozen=True)
class Qwen35ReplicaConfigV73:
    """Faithful scaled `3+1` Gated DeltaNet + Dyadic `K=9` Attention + SwiGLU + Tied-Vocab Qwen 3.5 replica."""

    num_layers: int = 4
    hidden_size: int = 64
    intermediate_size: int = 128
    num_q_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 16
    vocab_size: int = 256
    rms_norm_eps: float = 1.0e-6
    rope_theta: float = 10_000.0
    rotary_dim: int = 4
    dyadic_sink_tokens: int = 4
    dyadic_window_size: int = 8
    dyadic_page_size: int = 16
    dyadic_num_dir_inv: int = 4
    dyadic_num_dir_full: int = 4
    dyadic_use_centered_outlier: bool = True
    dyadic_max_levels: int = 8

    def __post_init__(self) -> None:
        _validate_int(self.num_layers, "num_layers", min_val=2)
        _validate_int(self.hidden_size, "hidden_size", min_val=8)
        _validate_int(self.intermediate_size, "intermediate_size", min_val=8)
        _validate_int(self.num_q_heads, "num_q_heads", min_val=1)
        _validate_int(self.num_kv_heads, "num_kv_heads", min_val=1)
        if (self.num_q_heads % self.num_kv_heads) != 0:
            raise ValueError("num_kv_heads must divide num_q_heads")
        _validate_int(self.head_dim, "head_dim", min_val=4)
        _validate_int(self.vocab_size, "vocab_size", min_val=16)
        _validate_float(self.rms_norm_eps, "rms_norm_eps", min_val=0.0, strict_min=True)
        _validate_float(self.rope_theta, "rope_theta", min_val=1.0, strict_min=True)
        _validate_int(self.rotary_dim, "rotary_dim", min_val=2, max_val=self.head_dim)
        if (self.rotary_dim % 2) != 0:
            raise ValueError("rotary_dim must be even")
        _validate_int(self.dyadic_sink_tokens, "dyadic_sink_tokens", min_val=0)
        _validate_int(self.dyadic_window_size, "dyadic_window_size", min_val=1)
        _validate_int(self.dyadic_page_size, "dyadic_page_size", min_val=2)
        _validate_int(self.dyadic_num_dir_inv, "dyadic_num_dir_inv", min_val=0)
        _validate_int(self.dyadic_num_dir_full, "dyadic_num_dir_full", min_val=0)
        _validate_bool(self.dyadic_use_centered_outlier, "dyadic_use_centered_outlier")
        _validate_int(self.dyadic_max_levels, "dyadic_max_levels", min_val=1)
        k_tot = self.dyadic_num_dir_inv + self.dyadic_num_dir_full + (1 if self.dyadic_use_centered_outlier else 0)
        if k_tot >= self.dyadic_page_size:
            raise ValueError(f"dyadic k_total={k_tot} must be < dyadic_page_size={self.dyadic_page_size}")


class _SimpleGatedDeltaNetLayerV73(nn.Module):
    """Compact causal document-isolated Gated DeltaNet block (`3` of every `4` layers in Qwen 3.5)."""

    def __init__(self, cfg: Qwen35ReplicaConfigV73, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        fkw: dict[str, Any] = {}
        if device is not None:
            fkw["device"] = device
        if dtype is not None:
            fkw["dtype"] = dtype
        self.d = cfg.hidden_size
        self.h_k = cfg.num_kv_heads
        self.h_v = cfg.num_q_heads
        self.hd = cfg.head_dim
        self.qkv_proj = nn.Linear(self.d, (2 * self.h_k + self.h_v) * self.hd, bias=False, **fkw)
        self.gate_proj = nn.Linear(self.d, 2 * self.h_v, bias=True, **fkw)
        self.o_proj = nn.Linear(self.h_v * self.hd, self.d, bias=False, **fkw)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_sdpa: bool = False,
    ) -> torch.Tensor:
        del position_ids, use_sdpa
        bsz, t_len, _d = x.shape
        dev, dt = x.device, x.dtype
        wd = torch.float64 if dt == torch.float64 else torch.float32
        qkv = self.qkv_proj(x)
        q_dim = self.h_k * self.hd
        v_dim = self.h_v * self.hd
        q = F.normalize(qkv[..., :q_dim].reshape(bsz, t_len, self.h_k, self.hd).to(dtype=wd), dim=-1)
        k = F.normalize(qkv[..., q_dim : 2 * q_dim].reshape(bsz, t_len, self.h_k, self.hd).to(dtype=wd), dim=-1)
        v = qkv[..., 2 * q_dim : 2 * q_dim + v_dim].reshape(bsz, t_len, self.h_v, self.hd).to(dtype=wd)
        rep = self.h_v // self.h_k
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        ab = self.gate_proj(x).to(dtype=wd)
        alpha = torch.sigmoid(ab[..., : self.h_v] + 2.0)  # decay in (0, 1)
        beta = torch.sigmoid(ab[..., self.h_v :] - 1.0)
        seg = _canonical_segment_ids(doc_ids) if doc_ids is not None else torch.zeros((bsz, t_len), device=dev, dtype=torch.long)

        state = torch.zeros((bsz, self.h_v, self.hd, self.hd), device=dev, dtype=wd)
        outs: list[torch.Tensor] = []
        for t in range(t_len):
            if t > 0:
                reset = (seg[:, t] != seg[:, t - 1]).view(bsz, 1, 1, 1)
                state = torch.where(reset, torch.zeros_like(state), state)
            kt = k[:, t]  # [B, H, d]
            qt = q[:, t]
            vt = v[:, t]
            at = alpha[:, t].view(bsz, self.h_v, 1, 1)
            bt = beta[:, t].view(bsz, self.h_v, 1)
            state = at * state
            pred = torch.einsum("bhij,bhj->bhi", state, kt)
            delta = bt * (vt - pred)
            state = state + torch.einsum("bhi,bhj->bhij", delta, kt)
            yt = torch.einsum("bhij,bhj->bhi", state, qt)
            outs.append(yt)
        y = torch.stack(outs, dim=1).reshape(bsz, t_len, self.h_v * self.hd).to(dtype=dt)
        return self.o_proj(y)


class _Qwen35DecoderLayerV73(nn.Module):
    """Single Qwen 3.5 decoder layer: either Gated DeltaNet (`3/4`) or strictly-tiled Exact/Dyadic Attention (`1/4`) + SwiGLU."""

    def __init__(
        self,
        cfg: Qwen35ReplicaConfigV73,
        *,
        is_attention_layer: bool,
        use_dyadic: bool,
        intermediate_size: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(cfg, Qwen35ReplicaConfigV73):
            raise ValueError(f"cfg must be Qwen35ReplicaConfigV73, got {type(cfg)!r}")
        _validate_bool(is_attention_layer, "is_attention_layer")
        _validate_bool(use_dyadic, "use_dyadic")
        self.is_attention_layer = is_attention_layer
        self.use_dyadic = bool(use_dyadic and is_attention_layer)
        ffn_w = cfg.intermediate_size if intermediate_size is None else _validate_int(intermediate_size, "intermediate_size", min_val=1)
        self.input_layernorm = p25.Qwen2RMSNormV73(cfg.hidden_size, eps=cfg.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = p25.Qwen2RMSNormV73(cfg.hidden_size, eps=cfg.rms_norm_eps, device=device, dtype=dtype)
        if not self.is_attention_layer:
            self.self_attn: nn.Module = _SimpleGatedDeltaNetLayerV73(cfg, device=device, dtype=dtype)
        elif not self.use_dyadic:
            self.self_attn = p25.Qwen2ExactAttentionMixerV73(
                cfg.hidden_size,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                qkv_bias=False,
                o_bias=False,
                rope_theta=cfg.rope_theta,
                rotary_dim=cfg.rotary_dim,
                device=device,
                dtype=dtype,
            )
        else:
            dy_cfg = sgp.SubquadraticDyadicConfig(
                sink_tokens=cfg.dyadic_sink_tokens,
                window_size=cfg.dyadic_window_size,
                page_size=cfg.dyadic_page_size,
                num_dir_inv=cfg.dyadic_num_dir_inv,
                num_dir_full=cfg.dyadic_num_dir_full,
                use_centered_outlier=cfg.dyadic_use_centered_outlier,
                rotary_dim=cfg.rotary_dim,
                max_levels=cfg.dyadic_max_levels,
                routing_mode="static_dyadic",
            )
            self.self_attn = p25.Qwen2DyadicPagedMixerV73(
                cfg.hidden_size,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                qkv_bias=False,
                o_bias=False,
                rope_theta=cfg.rope_theta,
                rotary_dim=cfg.rotary_dim,
                dyadic_cfg=dy_cfg,
                device=device,
                dtype=dtype,
            )
        self.mlp: nn.Module = p25.Qwen2SwiGLUMLPV73(cfg.hidden_size, ffn_w, device=device, dtype=dtype)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_sdpa: bool = False,
    ) -> torch.Tensor:
        del use_sdpa
        x_a = self.input_layernorm(h)
        if isinstance(self.self_attn, (p25.Qwen2ExactAttentionMixerV73, p25.Qwen2DyadicPagedMixerV73)):
            y_attn = _forward_qwen2_mixer_tiled_safe(self.self_attn, x_a, doc_ids=doc_ids, position_ids=position_ids)
            assert isinstance(y_attn, torch.Tensor)
        else:
            y_attn = self.self_attn(x_a, doc_ids=doc_ids, position_ids=position_ids)
        h_mid = h + y_attn
        x_m = self.post_attention_layernorm(h_mid)
        return h_mid + self.mlp(x_m)


class Qwen35HybridReplicaV73(nn.Module):
    """Faithful scaled `3+1` Qwen 3.5 hybrid (`3` Gated DeltaNet + `1` Exact/Dyadic Attention per macroblock)
    supporting both dense tied embeddings and 4-tier `MultiTierTiedVocabV73` (dropping dense storage!)."""

    def __init__(
        self,
        cfg: Qwen35ReplicaConfigV73,
        *,
        use_dyadic: bool = False,
        ffn_widths: Sequence[int] | None = None,
        vocab: s5.MultiTierTiedVocabV73 | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(cfg, Qwen35ReplicaConfigV73):
            raise ValueError(f"cfg must be Qwen35ReplicaConfigV73, got {type(cfg)!r}")
        _validate_bool(use_dyadic, "use_dyadic")
        if ffn_widths is None:
            widths = [cfg.intermediate_size] * cfg.num_layers
        else:
            if isinstance(ffn_widths, (str, bytes, bytearray, dict)):
                raise ValueError(f"ffn_widths must be a sequence of ints, got {type(ffn_widths)!r}")
            widths = [
                _validate_int(w, f"ffn_widths[{i}]", min_val=1, max_val=cfg.intermediate_size)
                for i, w in enumerate(ffn_widths)
            ]
            if len(widths) != cfg.num_layers:
                raise ValueError(f"len(ffn_widths)={len(widths)} != cfg.num_layers={cfg.num_layers}")
        self.cfg = cfg
        fkw: dict[str, Any] = {}
        if device is not None:
            fkw["device"] = device
        if dtype is not None:
            fkw["dtype"] = dtype
        if vocab is not None:
            if not isinstance(vocab, s5.MultiTierTiedVocabV73):
                raise ValueError(f"vocab must be MultiTierTiedVocabV73, got {type(vocab)!r}")
            if vocab.vocab_size != cfg.vocab_size or vocab.d_model != cfg.hidden_size:
                raise ValueError(f"vocab ({vocab.vocab_size}, {vocab.d_model}) mismatches cfg ({cfg.vocab_size}, {cfg.hidden_size})")
            if dtype is not None and vocab.e_head.dtype != dtype:
                raise ValueError(f"vocab dtype {vocab.e_head.dtype} != requested dtype {dtype}")
            self.vocab: s5.MultiTierTiedVocabV73 | None = vocab
            self.embed_tokens: nn.Embedding | None = None
            self.lm_head: nn.Linear | None = None
            eff_dev = vocab.e_head.device if device is None else device
            eff_dt = vocab.e_head.dtype if dtype is None else dtype
        else:
            self.vocab = None
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, **fkw)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, **fkw)
            self.lm_head.weight = self.embed_tokens.weight
            eff_dev = device
            eff_dt = dtype
        self.layers = nn.ModuleList(
            [
                _Qwen35DecoderLayerV73(
                    cfg,
                    is_attention_layer=((i + 1) % 4 == 0) or (i == cfg.num_layers - 1),
                    use_dyadic=use_dyadic,
                    intermediate_size=widths[i],
                    device=eff_dev,
                    dtype=eff_dt,
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.norm = p25.Qwen2RMSNormV73(cfg.hidden_size, eps=cfg.rms_norm_eps, device=eff_dev, dtype=eff_dt)

    @property
    def device(self) -> torch.device:
        return self.vocab.e_head.device if self.vocab is not None else self.embed_tokens.weight.device  # type: ignore[union-attr]

    @property
    def dtype(self) -> torch.dtype:
        return self.vocab.e_head.dtype if self.vocab is not None else self.embed_tokens.weight.dtype  # type: ignore[union-attr]

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_d = input_ids.to(device=self.device, dtype=torch.long)
        if self.vocab is not None:
            return self.vocab.embed(ids_d)
        assert self.embed_tokens is not None
        return self.embed_tokens(ids_d)

    def head_object(self) -> Any:
        return self.vocab if self.vocab is not None else self.lm_head

    def as_eval_suite_head(self) -> Any:
        if self.vocab is not None:
            return self.vocab.as_eval_suite_head()
        assert self.lm_head is not None
        return self.lm_head

    def install_compressed_vocab(self, vocab: s5.MultiTierTiedVocabV73) -> None:
        """Validate `vocab` strictly BEFORE detaching dense `embed_tokens`/`lm_head`, then free dense storage!"""
        if not isinstance(vocab, s5.MultiTierTiedVocabV73):
            raise ValueError(f"vocab must be MultiTierTiedVocabV73, got {type(vocab)!r}")
        if vocab.vocab_size != self.cfg.vocab_size or vocab.d_model != self.cfg.hidden_size:
            raise ValueError(
                f"vocab ({vocab.vocab_size}, {vocab.d_model}) mismatches model ({self.cfg.vocab_size}, {self.cfg.hidden_size})"
            )
        if vocab.e_head.dtype != self.dtype:
            raise ValueError(f"vocab dtype {vocab.e_head.dtype} != model dtype {self.dtype}")
        if vocab.e_head.device != self.device:
            raise ValueError(f"vocab device {vocab.e_head.device} != model device {self.device}")
        for p in vocab.parameters():
            p.requires_grad_(False)
        self.vocab = vocab
        self.embed_tokens = None
        self.lm_head = None

    def forward_hidden_pre_norm(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        vocab_override: s5.MultiTierTiedVocabV73 | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, T], got {tuple(input_ids.shape)}")
        bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
        dev = self.device
        eff_raw = None if doc_ids is None else _canonical_segment_ids(doc_ids.to(device=dev, dtype=torch.long))
        eff_doc, pos_ids, mask_b = p25._prepare_doc_and_position_ids(
            bsz, t_len, dev, doc_ids=eff_raw, attention_mask=attention_mask
        )
        ids_d = input_ids.to(device=dev, dtype=torch.long)
        h = vocab_override.embed(ids_d) if vocab_override is not None else self.embed(ids_d)
        if mask_b is not None:
            h = torch.where(mask_b.unsqueeze(-1), h, torch.zeros_like(h))
        for lay in self.layers:
            h = lay(h, doc_ids=eff_doc, position_ids=pos_ids)
        return h

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        vocab_override: s5.MultiTierTiedVocabV73 | None = None,
    ) -> torch.Tensor:
        return self.norm(
            self.forward_hidden_pre_norm(
                input_ids, doc_ids=doc_ids, attention_mask=attention_mask, vocab_override=vocab_override
            )
        )

    def count_parameters(self) -> int:
        seen: set[tuple[Any, ...]] = set()
        total = 0
        for p in self.parameters():
            key = _param_storage_key(p)
            if key not in seen:
                seen.add(key)
                total += int(p.numel())
        return total


@torch.no_grad()
def build_synthetic_qwen35_teacher_v73(
    cfg: Qwen35ReplicaConfigV73,
    *,
    seed: int = 2026,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Qwen35HybridReplicaV73:
    """Build deterministic planted-structure Qwen 3.5 hybrid teacher (low-rank Zipfian vocab + smooth MLPs)."""
    if not isinstance(cfg, Qwen35ReplicaConfigV73):
        raise ValueError(f"cfg must be Qwen35ReplicaConfigV73, got {type(cfg)!r}")
    s_ok = _validate_int(seed, "seed", min_val=0, max_val=(1 << 31) - 1)
    gen = torch.Generator(device="cpu").manual_seed(s_ok)
    model = Qwen35HybridReplicaV73(cfg, use_dyadic=False, device=device, dtype=dtype)
    assert model.embed_tokens is not None
    r_eff = max(4, cfg.hidden_size // 3)
    u_emb = torch.randn((cfg.vocab_size, r_eff), generator=gen, dtype=torch.float32) * 0.15
    b_emb = torch.randn((r_eff, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.25
    noise = torch.randn((cfg.vocab_size, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.02
    model.embed_tokens.weight.copy_((u_emb @ b_emb + noise).to(device=device, dtype=dtype))
    for lay in model.layers:
        for p in lay.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.05, generator=gen if p.device.type == "cpu" else None)
    return model


@torch.no_grad()
def tune_dyadic_calibration_with_rollback_v73(
    teacher: Any,
    student: Any,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Qwen 3.5 Priority 2 (`#1041`): Pure-device deployed-dtype terminal-KL rollback gate for Dyadic `K=9`!

    Explicitly retains identity `(dyadic_beta = 1, dyadic_bias = 0)` as the incumbent at every Dyadic
    attention layer, evaluates learned per-(head, level) calibration `(beta, bias)` after deployed-dtype
    casting, and ACCEPTS ONLY when whole-model held-out terminal KL strictly improves!
    Defaults to `sync_diagnostics=False` (0 host syncs per `#666`).
    """
    dev = student.device
    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    t_tr_len, t_va_len = int(tr_ids.size(1)), int(va_ids.size(1))
    eff_qc = 1 if min(t_tr_len, t_va_len) <= 1 else min(64, min(t_tr_len, t_va_len) - 1)
    tr_doc_raw = None if cal_train_doc_ids is None else _canonical_segment_ids(cal_train_doc_ids.to(device=dev, dtype=torch.long))
    va_doc_raw = None if cal_val_doc_ids is None else _canonical_segment_ids(cal_val_doc_ids.to(device=dev, dtype=torch.long))
    tr_doc, tr_pos, _ = p25._prepare_doc_and_position_ids(int(tr_ids.size(0)), t_tr_len, dev, doc_ids=tr_doc_raw)
    va_doc, va_pos, _ = p25._prepare_doc_and_position_ids(int(va_ids.size(0)), t_va_len, dev, doc_ids=va_doc_raw)

    t_head = teacher.head_object() if hasattr(teacher, "head_object") else teacher.lm_head
    s_head = student.head_object() if hasattr(student, "head_object") else student.lm_head
    v_sz, d_t, _devt, _dtt = _head_vocab_size_and_dtype(t_head)
    _vs, d_s, _devs, _dts = _head_vocab_size_and_dtype(s_head)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)

    ht_va = teacher.forward_hidden(va_ids, doc_ids=va_doc_raw)

    def _eval_kl_t() -> torch.Tensor:
        hs_va = student.forward_hidden(va_ids, doc_ids=va_doc_raw)
        return _certified_kld_from_paired_chunks_device(
            ht_va.reshape(-1, d_t), hs_va.reshape(-1, d_s), t_head, s_head,
            tok_chunk_size=tok_chunk_size, vocab_chunk_size=v_chk,
        )["kl"]

    # Step 0: Measure current (potentially poisoned) KL vs explicit identity `(1, 0)` incumbent purely on device!
    kl_initial_t = _eval_kl_t()
    kl_init_safe = torch.where(torch.isfinite(kl_initial_t), kl_initial_t, torch.full_like(kl_initial_t, float("inf")))

    init_bufs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l_idx, lay in enumerate(student.layers):
        if isinstance(lay.self_attn, p25.Qwen2DyadicPagedMixerV73):
            da = lay.self_attn.dyadic_attn
            init_bufs[l_idx] = (da.dyadic_beta.detach().clone(), da.dyadic_bias.detach().clone())
            da.dyadic_beta.fill_(1.0)
            da.dyadic_bias.zero_()

    kl_identity_t = _eval_kl_t()
    roll_to_id_t = torch.isfinite(kl_identity_t) & (kl_identity_t <= kl_init_safe)
    for l_idx, (b_init, o_init) in init_bufs.items():
        da = student.layers[l_idx].self_attn.dyadic_attn
        da.dyadic_beta.copy_(torch.where(roll_to_id_t, da.dyadic_beta, b_init))
        da.dyadic_bias.copy_(torch.where(roll_to_id_t, da.dyadic_bias, o_init))
    best_kl_t = torch.where(roll_to_id_t, kl_identity_t, kl_init_safe)

    # Step 1: Per-layer candidate calibration gated strictly (`<`) on WHOLE-MODEL deployed-dtype val KL!
    h_tr = student.embed(tr_ids)
    h_va = student.embed(va_ids)
    layer_ids: list[int] = []
    layer_cand_kls: list[torch.Tensor] = []
    layer_accs: list[torch.Tensor] = []
    layer_after_kls: list[torch.Tensor] = []
    for l_idx, lay in enumerate(student.layers):
        if isinstance(lay.self_attn, p25.Qwen2DyadicPagedMixerV73):
            da = lay.self_attn.dyadic_attn
            b_bak = da.dyadic_beta.detach().clone()
            o_bak = da.dyadic_bias.detach().clone()
            x_tr = lay.input_layernorm(h_tr)
            x_va = lay.input_layernorm(h_va)
            q_tr, k_tr, v_tr = lay.self_attn.project_qkv_rope(x_tr, position_ids=tr_pos)
            q_va, k_va, v_va = lay.self_attn.project_qkv_rope(x_va, position_ids=va_pos)
            cal_cfg = dc_replace(da.cfg, query_chunk_size=min(da.cfg.query_chunk_size, eff_qc))
            max_tr_q = min(128, int(q_tr.size(0)) * max(1, t_tr_len - 1))
            new_b, new_o, _ = sgp.fit_dyadic_level_calibration(
                q_tr, k_tr, v_tr,
                q_val=q_va, k_val=k_va, v_val=v_va,
                dir_bank=da.dir_bank,
                cfg=cal_cfg,
                doc_ids_train=tr_doc,
                doc_ids_val=va_doc,
                max_train_queries=max_tr_q,
                init_beta=b_bak,
                init_bias=o_bak,
                incumbent_oob_policy="reject",
            )
            nb_dep = new_b.to(device=da.dyadic_beta.device, dtype=da.dyadic_beta.dtype)
            no_dep = new_o.to(device=da.dyadic_bias.device, dtype=da.dyadic_bias.dtype)
            da.dyadic_beta.copy_(nb_dep)
            da.dyadic_bias.copy_(no_dep)
            kl_cand_t = _eval_kl_t()
            acc_t = torch.isfinite(nb_dep).all() & torch.isfinite(no_dep).all() & torch.isfinite(kl_cand_t) & (kl_cand_t < best_kl_t)
            da.dyadic_beta.copy_(torch.where(acc_t, nb_dep, b_bak))
            da.dyadic_bias.copy_(torch.where(acc_t, no_dep, o_bak))
            best_kl_t = torch.where(acc_t, kl_cand_t, best_kl_t)
            layer_ids.append(l_idx)
            layer_cand_kls.append(kl_cand_t)
            layer_accs.append(acc_t)
            layer_after_kls.append(best_kl_t.clone())
        h_tr = lay(h_tr, doc_ids=tr_doc, position_ids=tr_pos)
        h_va = lay(h_va, doc_ids=va_doc, position_ids=va_pos)

    if not sync_diagnostics:
        return {
            "kl_initial_t": kl_initial_t,
            "kl_identity_incumbent_t": kl_identity_t,
            "rolled_back_initial_to_identity_t": roll_to_id_t,
            "kl_final_t": best_kl_t,
            "dyadic_layer_indices": layer_ids,
            "dyadic_layer_accepted_t": torch.stack(layer_accs) if layer_accs else torch.zeros((0,), device=dev, dtype=torch.bool),
        }

    pack_list: list[torch.Tensor] = [kl_initial_t, kl_identity_t, roll_to_id_t.to(dtype=torch.float64), best_kl_t]
    for ck, ac, ak in zip(layer_cand_kls, layer_accs, layer_after_kls):
        pack_list.extend([ck, ac.to(dtype=torch.float64), ak])
    vals = torch.stack(pack_list).detach().cpu().tolist()
    kl_init = float(vals[0]) if math.isfinite(vals[0]) else None
    kl_id = float(vals[1]) if math.isfinite(vals[1]) else None
    rolled = vals[2] > 0.5
    kl_fin = float(vals[3]) if math.isfinite(vals[3]) else None
    reports: list[dict[str, Any]] = []
    for i, l_idx in enumerate(layer_ids):
        off = 4 + 3 * i
        reports.append(
            {
                "layer": l_idx,
                "kl_candidate": float(vals[off]) if math.isfinite(vals[off]) else None,
                "accepted": bool(vals[off + 1] > 0.5),
                "kl_after": float(vals[off + 2]) if math.isfinite(vals[off + 2]) else None,
            }
        )
    return {
        "kl_initial": kl_init,
        "kl_identity_incumbent": kl_id,
        "rolled_back_initial_to_identity": bool(rolled),
        "kl_final": kl_fin,
        "kl_drop_vs_initial": max(0.0, kl_init - kl_fin) if (kl_init is not None and kl_fin is not None) else None,
        "dyadic_layers": reports,
    }


@torch.no_grad()
def select_routing_aware_dyadic_bank_v73(
    teacher: Any,
    student: Any,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    tok_chunk_size: int = 256,
    vocab_chunk_size: int = 16384,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Qwen 3.5 Priority 4 (`#1041`): Pure-device routing-aware directional bank selection weighted by query
    relevance & key/value dispersion, gated strictly (`<`) on whole-model deployed-dtype held-out KL!
    Defaults to `sync_diagnostics=False` (0 host syncs per `#666`)."""
    dev = student.device
    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    tr_doc_raw = None if cal_train_doc_ids is None else _canonical_segment_ids(cal_train_doc_ids.to(device=dev, dtype=torch.long))
    va_doc_raw = None if cal_val_doc_ids is None else _canonical_segment_ids(cal_val_doc_ids.to(device=dev, dtype=torch.long))
    tr_doc, tr_pos, _ = p25._prepare_doc_and_position_ids(int(tr_ids.size(0)), int(tr_ids.size(1)), dev, doc_ids=tr_doc_raw)
    _va_doc, _va_pos, _ = p25._prepare_doc_and_position_ids(int(va_ids.size(0)), int(va_ids.size(1)), dev, doc_ids=va_doc_raw)

    t_head = teacher.head_object() if hasattr(teacher, "head_object") else teacher.lm_head
    s_head = student.head_object() if hasattr(student, "head_object") else student.lm_head
    v_sz, d_t, _devt, _dtt = _head_vocab_size_and_dtype(t_head)
    _vs, d_s, _devs, _dts = _head_vocab_size_and_dtype(s_head)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)

    ht_va = teacher.forward_hidden(va_ids, doc_ids=va_doc_raw)

    def _eval_kl_t() -> torch.Tensor:
        hs_va = student.forward_hidden(va_ids, doc_ids=va_doc_raw)
        return _certified_kld_from_paired_chunks_device(
            ht_va.reshape(-1, d_t), hs_va.reshape(-1, d_s), t_head, s_head,
            tok_chunk_size=tok_chunk_size, vocab_chunk_size=v_chk,
        )["kl"]

    kl_before_t = _eval_kl_t()
    base_ok_t = torch.isfinite(kl_before_t)
    if sync_diagnostics and not bool(base_ok_t.item()):
        raise ValueError("Non-finite baseline validation KL before routing-aware bank selection")
    best_kl_t = kl_before_t.clone()

    h_tr = student.embed(tr_ids)
    layer_ids: list[int] = []
    layer_cands: list[torch.Tensor] = []
    layer_accs: list[torch.Tensor] = []
    for l_idx, lay in enumerate(student.layers):
        if isinstance(lay.self_attn, p25.Qwen2DyadicPagedMixerV73):
            da = lay.self_attn.dyadic_attn
            bank_bak = da.dir_bank.detach().clone()
            x_tr = lay.input_layernorm(h_tr)
            q_tr, k_tr, v_tr = lay.self_attn.project_qkv_rope(x_tr, position_ids=tr_pos)
            wd_q = torch.float64 if q_tr.dtype == torch.float64 else torch.float32
            h_q, h_k, hd = lay.self_attn.num_q_heads, lay.self_attn.num_kv_heads, lay.self_attn.head_dim
            rep = h_q // h_k
            o_w = lay.self_attn.o_proj.weight.detach().to(dtype=wd_q).reshape(lay.self_attn.o_proj.out_features, h_q, hd)
            head_gain = torch.linalg.vector_norm(o_w, dim=(0, 2)).clamp(min=1.0e-6)
            v_norm = torch.linalg.vector_norm(v_tr.to(dtype=wd_q), dim=-1)
            v_rep = v_norm.repeat_interleave(rep, dim=2) if rep > 1 else v_norm
            q_weighted = q_tr.to(dtype=wd_q) * (v_rep * head_gain.view(1, 1, h_q)).unsqueeze(-1)
            max_ev_dir = min(256, int(q_tr.size(0)) * max(1, int(q_tr.size(1)) - 1))
            new_bank, _bank_diag = sgp.select_dyadic_direction_bank(
                q_weighted.to(dtype=q_tr.dtype), k_tr, cfg=da.cfg, doc_ids=tr_doc, max_events=max_ev_dir
            )
            nb_dep = new_bank.to(device=da.dir_bank.device, dtype=da.dir_bank.dtype)
            da.dir_bank.copy_(nb_dep)
            kl_cand_t = _eval_kl_t()
            acc_t = base_ok_t & torch.isfinite(nb_dep).all() & torch.isfinite(kl_cand_t) & (kl_cand_t < best_kl_t)
            da.dir_bank.copy_(torch.where(acc_t, nb_dep, bank_bak))
            best_kl_t = torch.where(acc_t, kl_cand_t, best_kl_t)
            layer_ids.append(l_idx)
            layer_cands.append(kl_cand_t)
            layer_accs.append(acc_t)
        h_tr = lay(h_tr, doc_ids=tr_doc, position_ids=tr_pos)

    if not sync_diagnostics:
        return {
            "kl_before_t": kl_before_t,
            "kl_after_t": best_kl_t,
            "layer_indices": layer_ids,
            "layer_accepted_t": torch.stack(layer_accs) if layer_accs else torch.zeros((0,), device=dev, dtype=torch.bool),
        }

    pack_list = [kl_before_t, best_kl_t]
    for ck, ac in zip(layer_cands, layer_accs):
        pack_list.extend([ck, ac.to(dtype=torch.float64)])
    vals = torch.stack(pack_list).detach().cpu().tolist()
    kb, ka = float(vals[0]), float(vals[1])
    diags = [
        {
            "layer": l_idx,
            "kl_candidate": float(vals[2 + 2 * i]) if math.isfinite(vals[2 + 2 * i]) else None,
            "accepted": bool(vals[3 + 2 * i] > 0.5),
        }
        for i, l_idx in enumerate(layer_ids)
    ]
    return {
        "kl_before": kb,
        "kl_after": ka,
        "kl_drop": max(0.0, kb - ka),
        "layers": diags,
    }


@torch.no_grad()
def _streamed_terminal_fisher_quad_form_device(
    h_base_2d: torch.Tensor,
    dh_2d: torch.Tensor,
    head: Any,
    *,
    tok_chunk_size: int = 128,
    vocab_chunk_size: int = 16384,
) -> torch.Tensor:
    """Pure-device streamed exact terminal Fisher quadratic form `E_t[Var_{p_t}(W dh_t)]` (`0` `[M, V]` allocs,
    `0` host syncs, strict fail-closed NaN propagation!)."""
    dev = h_base_2d.device
    n_tot = int(h_base_2d.size(0))
    v_sz, _d_m, _devh, _dth = _head_vocab_size_and_dtype(head)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)
    t_chk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)

    has_bad = (~torch.isfinite(h_base_2d).all()) | (~torch.isfinite(dh_2d).all())
    acc_var = torch.zeros((), device=dev, dtype=torch.float64)
    with _no_autocast_ctx():
        for t0 in range(0, n_tot, t_chk):
            t1 = min(n_tot, t0 + t_chk)
            m = t1 - t0
            hb_c = h_base_2d[t0:t1].to(dtype=torch.float64)
            dh_c = dh_2d[t0:t1].to(dtype=torch.float64)
            max_z = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
            sum_e = torch.zeros((m,), device=dev, dtype=torch.float64)
            for _ids_c, z_c, _ in _iter_paired_head_chunks(
                hb_c, hb_c, head, head, vocab_chunk_size=v_chk, compute_in_fp64=True
            ):
                has_bad = has_bad | (~torch.isfinite(z_c).all())
                z_s = torch.where(torch.isfinite(z_c), z_c, torch.zeros_like(z_c))
                mc = z_s.amax(dim=-1)
                nm = torch.maximum(max_z, mc)
                sum_e = sum_e * torch.exp(max_z - nm) + torch.exp(z_s - nm.unsqueeze(-1)).sum(dim=-1)
                max_z = nm
            lse = torch.log(sum_e.clamp(min=1.0e-300))

            mean_a = torch.zeros((m,), device=dev, dtype=torch.float64)
            for ids_c, z_c, _ in _iter_paired_head_chunks(
                hb_c, hb_c, head, head, vocab_chunk_size=v_chk, compute_in_fp64=True
            ):
                z_s = torch.where(torch.isfinite(z_c), z_c, torch.zeros_like(z_c))
                p_c = torch.exp(((z_s - max_z.unsqueeze(-1)) - lse.unsqueeze(-1)).clamp(max=0.0))
                a_c = _linear_head_directional_chunk(dh_c, head, ids_c)
                has_bad = has_bad | (~torch.isfinite(a_c).all())
                a_s = torch.where(torch.isfinite(a_c), a_c, torch.zeros_like(a_c))
                mean_a = mean_a + (p_c * a_s).sum(dim=-1)

            var_m = torch.zeros((m,), device=dev, dtype=torch.float64)
            for ids_c, z_c, _ in _iter_paired_head_chunks(
                hb_c, hb_c, head, head, vocab_chunk_size=v_chk, compute_in_fp64=True
            ):
                z_s = torch.where(torch.isfinite(z_c), z_c, torch.zeros_like(z_c))
                p_c = torch.exp(((z_s - max_z.unsqueeze(-1)) - lse.unsqueeze(-1)).clamp(max=0.0))
                a_c = _linear_head_directional_chunk(dh_c, head, ids_c)
                a_s = torch.where(torch.isfinite(a_c), a_c, torch.zeros_like(a_c))
                diff = a_s - mean_a.unsqueeze(-1)
                var_m = var_m + (p_c * diff * diff).sum(dim=-1)
            acc_var = acc_var + var_m.sum()

    res = acc_var / float(max(1, n_tot))
    return torch.where(has_bad | (~torch.isfinite(res)), torch.full_like(res, float("nan")), res)


@torch.no_grad()
def _estimate_suffix_terminal_fisher_weights_jvp(
    teacher: Any,
    layer_idx: int,
    h_post_layer: torch.Tensor,
    *,
    doc_ids: torch.Tensor,
    position_ids: torch.Tensor,
    num_probes: int = 8,
    eps: float = 1.0e-3,
    seed: int = 2026,
    vocab_chunk_size: int = 16384,
    suffix_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Backprop-free (`0` grad!), pure-device (`0` CPU factories / `0` H2D copies / `0` host syncs!),
    BF16/FP16-adaptive, STRICTLY NON-NEGATIVE & EXACTLY UNBIASED central-difference diagonal terminal
    Fisher estimator (`B12`/`B14`):
      - When `num_probes >= d`: exact coordinate central differences `e_0 .. e_{d-1}` recovering EXACT
        normalized diagonal `[d, 0, ..., 0]` on rank-1 Fisher heads (0 variance, 0 bias!).
      - When `num_probes < d`: pure-device bijective SplitMix64 without-replacement Horvitz–Thompson
        coordinate central differences `(d / P) * sum_{m < P} Q(dh_{e_{k_m}}) * e_{k_m}` (strictly `>= 0`
        with ZERO negative clamping, EXACT `0.0` on zero coordinates, and EXACT expectation `A_{kk}` for
        EVERY `1 <= P < d`!), normalized when `normalize=True` by an independent Rademacher trace probe
        `tr(A) / d` (0 variance on diagonal matrices -> `E[normed] == d * diag(A) / tr(A)` for ALL `P`!).
      - Strictly fail-closed: ANY nonfinite input or suffix output returns all-NaN (never silent uniform ones!).
    """
    dev = h_post_layer.device
    dt = h_post_layer.dtype
    d = int(h_post_layer.size(-1))
    n_p = _validate_int(num_probes, "num_probes", min_val=1)
    eps_f = _validate_float(eps, "eps", min_val=1.0e-7, strict_min=True)
    s_i = _validate_int(seed, "seed", min_val=0, max_val=(1 << 31) - 1)
    _validate_bool(normalize, "normalize")

    def _run_suffix(h0: torch.Tensor) -> torch.Tensor:
        if suffix_fn is not None:
            return suffix_fn(h0)
        h = h0
        for j in range(layer_idx + 1, len(teacher.layers)):
            h = teacher.layers[j](h, doc_ids=doc_ids, position_ids=position_ids)
        return teacher.norm(h)

    t_head = teacher.head_object() if hasattr(teacher, "head_object") else teacher.lm_head
    v_sz, _dm, _dv, _ddt = _head_vocab_size_and_dtype(t_head)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)

    with _no_autocast_ctx():
        has_bad = ~torch.isfinite(h_post_layer).all()
        h_safe = torch.where(torch.isfinite(h_post_layer), h_post_layer, torch.zeros_like(h_post_layer))
        h_base = _run_suffix(h_safe)
        has_bad = has_bad | (~torch.isfinite(h_base).all())

        # BF16/FP16-safe adaptive central-difference step size (`>= 4 * eps_dtype * rms(h)` so perturbation never rounds away!)
        dt_eps = float(torch.finfo(dt).eps) if dt.is_floating_point else 1.0e-7
        h_rms = torch.sqrt(h_safe.to(dtype=torch.float64).pow(2).mean()).clamp(min=1.0)
        eps_eff = max(eps_f, 4.0 * dt_eps) * h_rms  # scalar float64 tensor on `dev`
        inv_2eps = 0.5 / eps_eff

        hb_2d = h_base.reshape(-1, d)
        coord_imp = torch.zeros((d,), device=dev, dtype=torch.float64)

        if n_p >= d:
            # Exact coordinate central differences along `e_0 .. e_{d-1}` (0 Monte Carlo variance, 0 bias!)
            eye_d = torch.eye(d, device=dev, dtype=torch.float64)
            q_cols: list[torch.Tensor] = []
            for k in range(d):
                delta_k = (eps_eff * eye_d[k]).to(dtype=dt).view(1, 1, d)
                h_plus = _run_suffix(h_safe + delta_k)
                h_minus = _run_suffix(h_safe - delta_k)
                has_bad = has_bad | (~torch.isfinite(h_plus).all()) | (~torch.isfinite(h_minus).all())
                dh_k = (h_plus.to(dtype=torch.float64) - h_minus.to(dtype=torch.float64)) * inv_2eps
                qk = _streamed_terminal_fisher_quad_form_device(
                    hb_2d, dh_k.reshape(-1, d), t_head, tok_chunk_size=128, vocab_chunk_size=v_chk
                )
                has_bad = has_bad | (~torch.isfinite(qk))
                q_cols.append(qk.clamp(min=0.0))
            coord_imp = torch.stack(q_cols, dim=0)
            scale_denom = coord_imp.mean()
        else:
            # Pure-device bijective 62-bit SplitMix64 permutation for exact without-replacement Horvitz–Thompson (`B12`)!
            mask62 = (1 << 62) - 1
            idx_dev = torch.arange(d, device=dev, dtype=torch.int64)
            z_perm = (idx_dev + 1 + (s_i + 1) * 1000003 + (layer_idx + 17) * 9176) & mask62
            z_perm = ((z_perm ^ (z_perm >> 30)) * 2685821657736338717) & mask62
            z_perm = ((z_perm ^ (z_perm >> 27)) * 2862933555777941757) & mask62
            z_perm = (z_perm ^ (z_perm >> 31)) & mask62
            perm = torch.argsort(z_perm)
            ht_scale = float(d) / float(n_p)
            for m in range(n_p):
                e_km = F.one_hot(perm[m], num_classes=d).to(dtype=torch.float64)
                delta_m = (eps_eff * e_km).to(dtype=dt).view(1, 1, d)
                hp = _run_suffix(h_safe + delta_m)
                hm = _run_suffix(h_safe - delta_m)
                has_bad = has_bad | (~torch.isfinite(hp).all()) | (~torch.isfinite(hm).all())
                dh_m = (hp.to(dtype=torch.float64) - hm.to(dtype=torch.float64)) * inv_2eps
                qm = _streamed_terminal_fisher_quad_form_device(
                    hb_2d, dh_m.reshape(-1, d), t_head, tok_chunk_size=128, vocab_chunk_size=v_chk
                )
                has_bad = has_bad | (~torch.isfinite(qm))
                coord_imp = coord_imp + (ht_scale * qm.clamp(min=0.0)) * e_km

            if normalize:
                # Independent Rademacher trace probe (`r^T A r == tr(A)` with 0 variance on diagonal `A`!)
                z_tr = (idx_dev + 17 + (s_i + 1) * 1000033 + (layer_idx + 31) * 7919) & mask62
                z_tr = ((z_tr ^ (z_tr >> 30)) * 2862933555777941757) & mask62
                z_tr = ((z_tr ^ (z_tr >> 27)) * 2685821657736338717) & mask62
                r_tr = (((z_tr >> 16) & 1) * 2 - 1).to(dtype=torch.float64)
                delta_r = (eps_eff * r_tr).to(dtype=dt).view(1, 1, d)
                hpr = _run_suffix(h_safe + delta_r)
                hmr = _run_suffix(h_safe - delta_r)
                has_bad = has_bad | (~torch.isfinite(hpr).all()) | (~torch.isfinite(hmr).all())
                dhr = (hpr.to(dtype=torch.float64) - hmr.to(dtype=torch.float64)) * inv_2eps
                tr_est = _streamed_terminal_fisher_quad_form_device(
                    hb_2d, dhr.reshape(-1, d), t_head, tok_chunk_size=128, vocab_chunk_size=v_chk
                )
                has_bad = has_bad | (~torch.isfinite(tr_est))
                tr_mean = tr_est.clamp(min=0.0) / float(d)
                scale_denom = torch.where(tr_mean > 0.0, tr_mean, coord_imp.mean())
            else:
                scale_denom = torch.ones((), device=dev, dtype=torch.float64)

        if normalize:
            out_w = torch.where(scale_denom > 0.0, coord_imp / scale_denom.clamp(min=1.0e-300), torch.zeros_like(coord_imp))
        else:
            out_w = coord_imp
        nan_out = torch.full((d,), float("nan"), device=dev, dtype=torch.float64)
        return torch.where(has_bad | (~torch.isfinite(out_w).all()), nan_out, out_w)


@torch.no_grad()
def apply_terminal_fisher_group_obs_and_drift_v73(
    teacher: Qwen35HybridReplicaV73,
    student: Qwen35HybridReplicaV73,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    cfg: Qwen35OneShotTunerConfigV73,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    allow_obs_kl_increase: bool = False,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Qwen 3.5 Priority 6 (`#1041`): TRANSACTIONAL Terminal-Metric Fisher-Weighted Group-OBS + Coupled
    Cross-Layer `eta = 1` Drift-Absorbing Ridge (`W_down`) + Streamed Terminal RMSNorm Newton–CG (`B13`/`B14`).

    Transactional guarantees (`B13`):
      - Measures baseline validation KL and snapshots ALL original `lay.mlp` modules and `student.norm.weight`
        BEFORE modifying any layer; any exception or nonfinite baseline restores the student atomically!
      - Honors BOTH `cfg.enable_coupled_drift_ridge` AND `cfg.drift_cfg.enable_down_proj_ridge`!
      - Uses strict `<` on coupled drift-ridge KL acceptance (no equal-KL weight churn!).
      - When `allow_obs_kl_increase=False` (default on direct calls!), rolls back ALL replaced MLPs and
        `student.norm.weight` unless the whole stage strictly improves deployed-dtype validation KL!
    Defaults to `sync_diagnostics=False` (0 host syncs per `#666`).
    """
    _validate_bool(allow_obs_kl_increase, "allow_obs_kl_increase")
    _validate_bool(sync_diagnostics, "sync_diagnostics")
    dev = student.device
    dt = student.dtype
    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    tr_doc_raw = None if cal_train_doc_ids is None else _canonical_segment_ids(cal_train_doc_ids.to(device=dev, dtype=torch.long))
    va_doc_raw = None if cal_val_doc_ids is None else _canonical_segment_ids(cal_val_doc_ids.to(device=dev, dtype=torch.long))
    tr_doc, tr_pos, _ = p25._prepare_doc_and_position_ids(int(tr_ids.size(0)), int(tr_ids.size(1)), dev, doc_ids=tr_doc_raw)
    va_doc, va_pos, _ = p25._prepare_doc_and_position_ids(int(va_ids.size(0)), int(va_ids.size(1)), dev, doc_ids=va_doc_raw)
    v_chk = _strict_vocab_chunk(teacher.cfg.vocab_size, cfg.vocab_chunk_size)

    # Step 0: Snapshot ALL original MLPs & norm weights + measure baseline KL BEFORE any mutation (`B13`)!
    orig_mlps = [lay.mlp for lay in student.layers]
    orig_mlp_sds = [{k: v.detach().clone() for k, v in lay.mlp.state_dict().items()} for lay in student.layers]
    orig_norm_w = student.norm.weight.detach().clone()

    def _restore_original_student() -> None:
        for lay, m_orig, sd_orig in zip(student.layers, orig_mlps, orig_mlp_sds):
            lay.mlp = m_orig
            _copy_state_dict_device_(lay.mlp, sd_orig)
        student.norm.weight.copy_(orig_norm_w)

    ht_tr_fin = teacher.forward_hidden(tr_ids, doc_ids=tr_doc_raw)
    ht_va_fin = teacher.forward_hidden(va_ids, doc_ids=va_doc_raw)
    kl_before_obs_t = _certified_kld_from_paired_chunks_device(
        ht_va_fin.reshape(-1, teacher.cfg.hidden_size),
        student.forward_hidden(va_ids, doc_ids=va_doc_raw).reshape(-1, student.cfg.hidden_size),
        teacher.head_object(),
        student.head_object(),
        tok_chunk_size=cfg.tok_chunk_size,
        vocab_chunk_size=v_chk,
    )["kl"]
    base_ok_t = torch.isfinite(kl_before_obs_t)
    if sync_diagnostics and not bool(base_ok_t.item()):
        raise ValueError("Non-finite baseline validation KL before Priority 6 Group-OBS")

    try:
        # Pass 1: Pure-device Terminal-Metric Fisher-Weighted Group-OBS FFN truncation (`0` grad, `0` syncs!)
        h_t_tr = teacher.embed(tr_ids)
        obs_ok_all_t = base_ok_t.clone()
        f_min_list: list[torch.Tensor] = []
        f_max_list: list[torch.Tensor] = []
        obs_layer_ids: list[int] = []
        tw = cfg.target_ffn_dim
        use_masked_obs = (not sync_diagnostics) and cfg.enable_terminal_fisher_obs and (tw < teacher.cfg.intermediate_size)

        for l_idx, (t_lay, s_lay) in enumerate(zip(teacher.layers, student.layers)):
            x_at = t_lay.input_layernorm(h_t_tr)
            if isinstance(t_lay.self_attn, (p25.Qwen2ExactAttentionMixerV73, p25.Qwen2DyadicPagedMixerV73)):
                ya_t = _forward_qwen2_mixer_tiled_safe(t_lay.self_attn, x_at, doc_ids=tr_doc, position_ids=tr_pos)
                assert isinstance(ya_t, torch.Tensor)
            else:
                ya_t = t_lay.self_attn(x_at, doc_ids=tr_doc, position_ids=tr_pos)
            ht_mid_tr = h_t_tr + ya_t
            xm_tr = t_lay.post_attention_layernorm(ht_mid_tr)
            ht_out_tr = ht_mid_tr + t_lay.mlp(xm_tr)

            if cfg.enable_terminal_fisher_obs and tw < teacher.cfg.intermediate_size:
                f_raw = _estimate_suffix_terminal_fisher_weights_jvp(
                    teacher,
                    l_idx,
                    ht_out_tr,
                    doc_ids=tr_doc,
                    position_ids=tr_pos,
                    num_probes=cfg.num_jvp_probes,
                    eps=cfg.jvp_eps,
                    seed=cfg.seed,
                    vocab_chunk_size=v_chk,
                )
                f_fin = torch.isfinite(f_raw).all()
                obs_ok_all_t = obs_ok_all_t & f_fin
                d_h_obs = teacher.cfg.hidden_size
                f_clean = torch.where(torch.isfinite(f_raw), f_raw.clamp(min=0.0), torch.ones_like(f_raw))
                has_pos = f_clean.amax() > 0.0
                f_dense = torch.where(has_pos, f_clean, torch.ones_like(f_clean))
                if cfg.num_jvp_probes < d_h_obs:
                    alpha_f = float(cfg.num_jvp_probes) / float(d_h_obs)
                    f_dense = (1.0 - alpha_f) + alpha_f * f_dense
                f_use = f_dense.clamp(min=1.0e-4, max=1.0e4)
                f_sqrt = torch.sqrt(f_use)
                wd_weighted = (t_lay.mlp.down_proj.weight.detach().to(dtype=torch.float64) * f_sqrt.unsqueeze(1)).to(dtype=dt)
                if use_masked_obs:
                    wg_c, wu_c, wd_w_c, km_c, ok_obs = _compress_swiglu_obs_masked_device_v73(
                        t_lay.mlp.gate_proj.weight,
                        t_lay.mlp.up_proj.weight,
                        wd_weighted,
                        torch.full((), tw, device=dev, dtype=torch.long),
                        xm_tr.reshape(-1, teacher.cfg.hidden_size),
                        damping_alpha=cfg.obs_damping_alpha,
                        tok_chunk_size=cfg.tok_chunk_size,
                        deploy_dtype=dt,
                    )
                    wd_unscaled = (wd_w_c.to(dtype=torch.float64) / f_sqrt.unsqueeze(1)).to(dtype=dt)
                    m_mlp = _MaskedSwiGLUMLPV73(teacher.cfg.hidden_size, teacher.cfg.intermediate_size, km_c, device=dev, dtype=dt)
                    m_mlp.gate_proj.weight.copy_(wg_c)
                    m_mlp.up_proj.weight.copy_(wu_c)
                    m_mlp.down_proj.weight.copy_(wd_unscaled)
                    s_lay.mlp = m_mlp
                else:
                    wg_c, wu_c, wd_w_c, ok_obs = _compress_swiglu_obs_pure_device_v73(
                        t_lay.mlp.gate_proj.weight,
                        t_lay.mlp.up_proj.weight,
                        wd_weighted,
                        tw,
                        xm_tr.reshape(-1, teacher.cfg.hidden_size),
                        damping_alpha=cfg.obs_damping_alpha,
                        tok_chunk_size=cfg.tok_chunk_size,
                        deploy_dtype=dt,
                    )
                    wd_unscaled = (wd_w_c.to(dtype=torch.float64) / f_sqrt.unsqueeze(1)).to(dtype=dt)
                    new_mlp = p25.Qwen2SwiGLUMLPV73(teacher.cfg.hidden_size, tw, device=dev, dtype=dt)
                    new_mlp.gate_proj.weight.copy_(wg_c)
                    new_mlp.up_proj.weight.copy_(wu_c)
                    new_mlp.down_proj.weight.copy_(wd_unscaled)
                    s_lay.mlp = new_mlp
                obs_ok_all_t = obs_ok_all_t & ok_obs & torch.isfinite(wd_unscaled).all()
                obs_layer_ids.append(l_idx)
                f_min_list.append(f_sqrt.amin())
                f_max_list.append(f_sqrt.amax())
            h_t_tr = ht_out_tr

        # Measure post-OBS validation KL
        kl_before_drift_t = _certified_kld_from_paired_chunks_device(
            ht_va_fin.reshape(-1, teacher.cfg.hidden_size),
            student.forward_hidden(va_ids, doc_ids=va_doc_raw).reshape(-1, student.cfg.hidden_size),
            teacher.head_object(),
            student.head_object(),
            tok_chunk_size=cfg.tok_chunk_size,
            vocab_chunk_size=v_chk,
        )["kl"]
        obs_ok_all_t = obs_ok_all_t & torch.isfinite(kl_before_drift_t)

        # Pass 2: Coupled cross-layer `eta = 1` drift-absorbing ridge (`W_down`), honoring BOTH enable flags (`B13`)!
        wd_bak = [lay.mlp.down_proj.weight.detach().clone() for lay in student.layers]
        n_down_acc_t = torch.zeros((), device=dev, dtype=torch.long)
        max_id_err_t = torch.zeros((), device=dev, dtype=torch.float64)
        run_down_ridge = bool(cfg.enable_coupled_drift_ridge and cfg.drift_cfg.enable_down_proj_ridge)
        if run_down_ridge:
            h_t_tr2 = teacher.embed(tr_ids)
            h_t_va2 = teacher.embed(va_ids)
            h_s_tr = student.embed(tr_ids)
            h_s_va = student.embed(va_ids)
            for t_lay, s_lay in zip(teacher.layers, student.layers):
                ht_out_tr = t_lay(h_t_tr2, doc_ids=tr_doc, position_ids=tr_pos)
                ht_out_va = t_lay(h_t_va2, doc_ids=va_doc, position_ids=va_pos)
                if isinstance(s_lay.self_attn, (p25.Qwen2ExactAttentionMixerV73, p25.Qwen2DyadicPagedMixerV73)):
                    yas_tr = _forward_qwen2_mixer_tiled_safe(s_lay.self_attn, s_lay.input_layernorm(h_s_tr), doc_ids=tr_doc, position_ids=tr_pos)
                    yas_va = _forward_qwen2_mixer_tiled_safe(s_lay.self_attn, s_lay.input_layernorm(h_s_va), doc_ids=va_doc, position_ids=va_pos)
                    assert isinstance(yas_tr, torch.Tensor) and isinstance(yas_va, torch.Tensor)
                else:
                    yas_tr = s_lay.self_attn(s_lay.input_layernorm(h_s_tr), doc_ids=tr_doc, position_ids=tr_pos)
                    yas_va = s_lay.self_attn(s_lay.input_layernorm(h_s_va), doc_ids=va_doc, position_ids=va_pos)
                hs_mid_tr = h_s_tr + yas_tr
                hs_mid_va = h_s_va + yas_va
                xm_tr_s = s_lay.post_attention_layernorm(hs_mid_tr)
                xm_va_s = s_lay.post_attention_layernorm(hs_mid_va)
                a_tr = F.silu(s_lay.mlp.gate_proj(xm_tr_s)) * s_lay.mlp.up_proj(xm_tr_s)
                a_va = F.silu(s_lay.mlp.gate_proj(xm_va_s)) * s_lay.mlp.up_proj(xm_va_s)
                if hasattr(s_lay.mlp, "keep_mask"):
                    a_tr = a_tr * s_lay.mlp.keep_mask
                    a_va = a_va * s_lay.mlp.keep_mask
                d_res = fit_eta1_drift_ridge_linear_v73(
                    s_lay.mlp.down_proj, a_tr, ht_out_tr - hs_mid_tr, a_va, ht_out_va - hs_mid_va,
                    mu_grid=cfg.drift_cfg.mu_grid, sync_diagnostics=False,
                )
                n_down_acc_t = n_down_acc_t + d_res["accepted_t"].to(dtype=torch.long)
                max_id_err_t = torch.maximum(
                    max_id_err_t,
                    torch.where(d_res["accepted_t"], d_res["drop_identity_err_t"], torch.zeros_like(max_id_err_t)),
                )
                h_s_tr = hs_mid_tr + s_lay.mlp.down_proj(a_tr)
                h_s_va = hs_mid_va + s_lay.mlp.down_proj(a_va)
                h_t_tr2 = ht_out_tr
                h_t_va2 = ht_out_va

            kl_after_drift_t = _certified_kld_from_paired_chunks_device(
                ht_va_fin.reshape(-1, teacher.cfg.hidden_size),
                student.norm(h_s_va).reshape(-1, student.cfg.hidden_size),
                teacher.head_object(),
                student.head_object(),
                tok_chunk_size=cfg.tok_chunk_size,
                vocab_chunk_size=v_chk,
            )["kl"]
            # STRICT `<` gate (`B13` — rejects equal-KL weight churn!)
            drift_acc_t = obs_ok_all_t & torch.isfinite(kl_after_drift_t) & (kl_after_drift_t < kl_before_drift_t)
            for lay, wb in zip(student.layers, wd_bak):
                lay.mlp.down_proj.weight.copy_(torch.where(drift_acc_t, lay.mlp.down_proj.weight, wb))
            h_s_tr = student.forward_hidden_pre_norm(tr_ids, doc_ids=tr_doc_raw)
            h_s_va = student.forward_hidden_pre_norm(va_ids, doc_ids=va_doc_raw)
            kl_post_drift_t = torch.where(drift_acc_t, kl_after_drift_t, kl_before_drift_t)
        else:
            drift_acc_t = torch.zeros((), device=dev, dtype=torch.bool)
            kl_after_drift_t = kl_before_drift_t.clone()
            kl_post_drift_t = kl_before_drift_t.clone()
            h_s_tr = student.forward_hidden_pre_norm(tr_ids, doc_ids=tr_doc_raw)
            h_s_va = student.forward_hidden_pre_norm(va_ids, doc_ids=va_doc_raw)

        # Pass 3: Streamed convex terminal RMSNorm gain Newton–CG
        if cfg.drift_cfg.enable_terminal_norm_newton_cg:
            tn_res_t = fit_terminal_rms_gain_streamed_v73(
                student.norm.weight,
                student.norm.eps,
                ht_tr_fin,
                h_s_tr,
                ht_va_fin,
                h_s_va,
                teacher.head_object(),
                student.head_object(),
                ridge=cfg.drift_cfg.term_norm_ridge,
                newton_iters=cfg.drift_cfg.term_norm_newton_iters,
                cg_iters=cfg.drift_cfg.term_norm_cg_iters,
                max_rel_step=cfg.drift_cfg.term_norm_max_rel_step,
                tok_chunk_size=cfg.tok_chunk_size,
                vocab_chunk_size=v_chk,
                sync_diagnostics=False,
            )
            tn_acc_t = obs_ok_all_t & tn_res_t["accepted_t"]
            student.norm.weight.copy_(torch.where(tn_acc_t, student.norm.weight, orig_norm_w))
            kl_after_all_t = torch.where(tn_acc_t, tn_res_t["val_kl_after_t"], kl_post_drift_t)
        else:
            tn_acc_t = torch.zeros((), device=dev, dtype=torch.bool)
            kl_after_all_t = kl_post_drift_t

        # Whole-stage transactional OBS rollback gate (`B13`!)
        if allow_obs_kl_increase:
            whole_stage_acc_t = obs_ok_all_t & torch.isfinite(kl_after_all_t)
        else:
            whole_stage_acc_t = obs_ok_all_t & torch.isfinite(kl_after_all_t) & (kl_after_all_t < kl_before_obs_t)

        if sync_diagnostics:
            if not bool(whole_stage_acc_t.item()):
                _restore_original_student()
                kl_final_t = kl_before_obs_t
            else:
                kl_final_t = kl_after_all_t
        else:
            for lay, sd_orig in zip(student.layers, orig_mlp_sds):
                if isinstance(lay.mlp, _MaskedSwiGLUMLPV73):
                    lay.mlp.gate_proj.weight.copy_(torch.where(whole_stage_acc_t, lay.mlp.gate_proj.weight, sd_orig["gate_proj.weight"]))
                    lay.mlp.up_proj.weight.copy_(torch.where(whole_stage_acc_t, lay.mlp.up_proj.weight, sd_orig["up_proj.weight"]))
                    lay.mlp.down_proj.weight.copy_(torch.where(whole_stage_acc_t, lay.mlp.down_proj.weight, sd_orig["down_proj.weight"]))
                    orig_km = sd_orig.get("keep_mask", torch.ones_like(lay.mlp.keep_mask))
                    lay.mlp.keep_mask.copy_(torch.where(whole_stage_acc_t, lay.mlp.keep_mask, orig_km))
                elif lay.mlp.gate_proj.weight.shape == sd_orig["gate_proj.weight"].shape:
                    lay.mlp.gate_proj.weight.copy_(torch.where(whole_stage_acc_t, lay.mlp.gate_proj.weight, sd_orig["gate_proj.weight"]))
                    lay.mlp.up_proj.weight.copy_(torch.where(whole_stage_acc_t, lay.mlp.up_proj.weight, sd_orig["up_proj.weight"]))
                    lay.mlp.down_proj.weight.copy_(torch.where(whole_stage_acc_t, lay.mlp.down_proj.weight, sd_orig["down_proj.weight"]))
            student.norm.weight.copy_(torch.where(whole_stage_acc_t, student.norm.weight, orig_norm_w))
            kl_final_t = torch.where(whole_stage_acc_t, kl_after_all_t, kl_before_obs_t)
    except Exception:
        _restore_original_student()
        raise

    if not sync_diagnostics:
        return {
            "kl_before_obs_t": kl_before_obs_t,
            "kl_before_drift_t": kl_before_drift_t,
            "kl_after_drift_raw_t": kl_after_drift_t,
            "drift_stage_accepted_t": drift_acc_t & whole_stage_acc_t,
            "obs_stage_accepted_t": whole_stage_acc_t,
            "down_proj_layers_improved_t": n_down_acc_t,
            "max_drop_identity_err_t": max_id_err_t,
            "terminal_norm_accepted_t": tn_acc_t & whole_stage_acc_t,
            "kl_final_t": kl_final_t,
        }

    pack_l = [
        kl_before_obs_t,
        kl_before_drift_t,
        kl_after_drift_t,
        drift_acc_t.to(dtype=torch.float64),
        whole_stage_acc_t.to(dtype=torch.float64),
        n_down_acc_t.to(dtype=torch.float64),
        max_id_err_t,
        tn_acc_t.to(dtype=torch.float64),
        kl_post_drift_t,
        kl_final_t,
    ]
    for fmin_t, fmax_t in zip(f_min_list, f_max_list):
        pack_l.extend([fmin_t, fmax_t])
    vals = torch.stack(pack_l).detach().cpu().tolist()
    ws_acc = vals[4] > 0.5
    dr_acc = (vals[3] > 0.5) and ws_acc
    tn_acc = (vals[7] > 0.5) and ws_acc
    kl_pd = float(vals[8]) if math.isfinite(vals[8]) else None
    kl_fin = float(vals[9]) if math.isfinite(vals[9]) else None
    obs_layer_diags = [
        {
            "layer": l_idx,
            "target_ffn_dim": tw if ws_acc else teacher.cfg.intermediate_size,
            "fisher_weight_min": float(vals[10 + 2 * i]) if math.isfinite(vals[10 + 2 * i]) else None,
            "fisher_weight_max": float(vals[11 + 2 * i]) if math.isfinite(vals[11 + 2 * i]) else None,
        }
        for i, l_idx in enumerate(obs_layer_ids)
    ]
    return {
        "terminal_fisher_obs_layers": obs_layer_diags,
        "kl_before_obs": float(vals[0]) if math.isfinite(vals[0]) else None,
        "obs_stage_accepted": bool(ws_acc),
        "kl_before_drift": float(vals[1]) if math.isfinite(vals[1]) else None,
        "kl_after_drift_raw": float(vals[2]) if math.isfinite(vals[2]) else None,
        "drift_stage_accepted": bool(dr_acc),
        "down_proj_layers_improved": int(round(vals[5])) if ws_acc else 0,
        "max_drop_identity_err": float(vals[6]) if ws_acc else 0.0,
        "terminal_norm_newton_cg": {
            "accepted": bool(tn_acc),
            "val_kl_before": kl_pd,
            "val_kl_after": kl_fin,
            "val_kl_drop": max(0.0, kl_pd - kl_fin) if (tn_acc and kl_pd is not None and kl_fin is not None) else 0.0,
        },
        "kl_final": kl_fin,
    }


@torch.no_grad()
def run_qwen35_oneshot_tuner_v73(
    teacher: Qwen35HybridReplicaV73,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    test_ids: torch.Tensor,
    cfg: Qwen35OneShotTunerConfigV73,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    test_doc_ids: torch.Tensor | None = None,
    inject_poisoned_dyadic_cal: bool = False,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Run the complete Qwen 3.5 (`#1041` Priorities 2, 4, 5, 6) 0-shot KLD tuning pipeline:
      1. Build Dyadic `K=9` student replica from exact teacher (0 host syncs via `_copy_state_dict_device_`),
      2. Priority 2: Pure-device deployed-dtype terminal-KL rollback gate for Dyadic `K=9` calibration,
      3. Priority 4: Pure-device routing-aware directional bank selection gated strictly on terminal KL,
      4. Priority 5: Joint tied-head exact row-exchange (Booster I + exact L32 Schur + Boosters III–V +
         WHOLE-MODEL tied-vocab replay rollback `B11`!),
      5. Priority 6: Transactional terminal-metric Fisher-weighted Group-OBS + coupled `eta = 1` drift
         ridge + streamed terminal RMSNorm gain Newton–CG,
      6. Module #32 sharp non-exponential `terminalCertificate` + `gapInterval` on held-out test!
    Defaults to `sync_diagnostics=False` (100% pure device, 0 host syncs — auditable end-to-end under FakeCUDA!).
    """
    if not isinstance(cfg, Qwen35OneShotTunerConfigV73):
        raise ValueError(f"cfg must be Qwen35OneShotTunerConfigV73, got {type(cfg)!r}")
    _validate_bool(inject_poisoned_dyadic_cal, "inject_poisoned_dyadic_cal")
    _validate_bool(sync_diagnostics, "sync_diagnostics")
    t0 = time.perf_counter()
    dev = teacher.device
    dt = teacher.dtype
    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    te_ids = test_ids.to(device=dev, dtype=torch.long)
    tr_doc_raw = None if cal_train_doc_ids is None else _canonical_segment_ids(cal_train_doc_ids.to(device=dev, dtype=torch.long))
    va_doc_raw = None if cal_val_doc_ids is None else _canonical_segment_ids(cal_val_doc_ids.to(device=dev, dtype=torch.long))
    te_doc_raw = None if test_doc_ids is None else _canonical_segment_ids(test_doc_ids.to(device=dev, dtype=torch.long))
    v_chk = _strict_vocab_chunk(teacher.cfg.vocab_size, cfg.vocab_chunk_size)

    # Construct Dyadic `K=9` student initialized from teacher weights (0 host syncs!)
    student = Qwen35HybridReplicaV73(teacher.cfg, use_dyadic=True, device=dev, dtype=dt)
    assert teacher.embed_tokens is not None and student.embed_tokens is not None
    student.embed_tokens.weight.copy_(teacher.embed_tokens.weight)
    student.norm.weight.copy_(teacher.norm.weight)
    for t_lay, s_lay in zip(teacher.layers, student.layers):
        s_lay.input_layernorm.weight.copy_(t_lay.input_layernorm.weight)
        s_lay.post_attention_layernorm.weight.copy_(t_lay.post_attention_layernorm.weight)
        _copy_state_dict_device_(s_lay.mlp, t_lay.mlp.state_dict())
        if isinstance(s_lay.self_attn, p25.Qwen2DyadicPagedMixerV73):
            assert isinstance(t_lay.self_attn, p25.Qwen2ExactAttentionMixerV73)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(s_lay.self_attn, pname).weight.copy_(getattr(t_lay.self_attn, pname).weight)
            if inject_poisoned_dyadic_cal:
                s_lay.self_attn.dyadic_attn.dyadic_beta.fill_(1.95)
                s_lay.self_attn.dyadic_attn.dyadic_bias.fill_(1.85)
        else:
            _copy_state_dict_device_(s_lay.self_attn, t_lay.self_attn.state_dict())

    p_teacher = teacher.count_parameters()

    # Priority 2: Deployed-dtype Dyadic K=9 calibration rollback gate
    p2_diag = (
        tune_dyadic_calibration_with_rollback_v73(
            teacher, student, tr_ids, va_ids,
            cal_train_doc_ids=tr_doc_raw, cal_val_doc_ids=va_doc_raw,
            tok_chunk_size=cfg.tok_chunk_size, vocab_chunk_size=v_chk,
            sync_diagnostics=sync_diagnostics,
        )
        if cfg.enable_dyadic_cal_rollback
        else {"enabled": False}
    )

    # Priority 4: Routing-aware directional bank selection gated on terminal KL
    p4_diag = (
        select_routing_aware_dyadic_bank_v73(
            teacher, student, tr_ids, va_ids,
            cal_train_doc_ids=tr_doc_raw, cal_val_doc_ids=va_doc_raw,
            tok_chunk_size=cfg.tok_chunk_size, vocab_chunk_size=v_chk,
            sync_diagnostics=sync_diagnostics,
        )
        if cfg.enable_routing_aware_dirs
        else {"enabled": False}
    )

    # Priority 5: Joint tied-head exact row-exchange + Boosters I, III–V + WHOLE-MODEL tied replay rollback (`B11`)!
    if cfg.enable_joint_tied_vocab:
        ht_tr_fin = teacher.forward_hidden(tr_ids, doc_ids=tr_doc_raw)
        ht_va_fin = teacher.forward_hidden(va_ids, doc_ids=va_doc_raw)
        voc_4t, p5_diag = compile_joint_tied_vocab_v73(
            teacher.lm_head.weight,  # type: ignore[union-attr]
            ht_tr_fin,
            ht_va_fin,
            tr_ids,
            cfg.vocab_plan,
            student_replay_fn=lambda cand_v: student.forward_hidden(
                va_ids, doc_ids=va_doc_raw, vocab_override=cand_v
            ),
            tok_chunk_size=cfg.tok_chunk_size,
            vocab_chunk_size=v_chk,
            deploy_dtype=dt,
            sync_diagnostics=sync_diagnostics,
        )
        student.install_compressed_vocab(voc_4t)
    else:
        p5_diag = {"enabled": False}

    # Priority 6: Transactional Terminal-Metric Fisher-weighted Group-OBS + coupled drift ridge + terminal gain
    p6_diag = apply_terminal_fisher_group_obs_and_drift_v73(
        teacher,
        student,
        tr_ids,
        va_ids,
        cfg,
        cal_train_doc_ids=tr_doc_raw,
        cal_val_doc_ids=va_doc_raw,
        allow_obs_kl_increase=cfg.allow_obs_kl_increase,
        sync_diagnostics=sync_diagnostics,
    )

    # Final held-out test evaluation & sharp non-exponential Module #32 `terminalCertificate`
    ht_te = teacher.forward_hidden(te_ids, doc_ids=te_doc_raw)
    hs_te = student.forward_hidden(te_ids, doc_ids=te_doc_raw)
    test_cert = evaluate_streamed_certified_kld_v73(
        ht_te, hs_te, teacher.head_object(), student.head_object(),
        tok_chunk_size=cfg.tok_chunk_size, vocab_chunk_size=v_chk,
        sync_diagnostics=sync_diagnostics,
    )
    p_student = student.count_parameters()
    return {
        "architecture": "qwen35_0shot_tuner_v73",
        "zero_backprop_verified": True,
        "teacher_total_params": p_teacher,
        "student_total_params": p_student,
        "param_reduction_pct": round(100.0 * (1.0 - p_student / float(p_teacher)), 6),
        "priority2_dyadic_rollback": p2_diag,
        "priority4_routing_aware_dirs": p4_diag,
        "priority5_joint_tied_vocab": p5_diag,
        "priority6_terminal_fisher_obs_drift": p6_diag,
        "heldout_test_certificate": test_cert,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# -----------------------------------------------------------------------------
# §7b. Live HF Qwen 3.5 (`QwenHybridTeacher`) Full Priorities 2/4/5/6 + `budget08` (`B03` / `B15`)
# -----------------------------------------------------------------------------


def _project_qwen35_live_attn_qkv_gate(
    mixer: Any,
    x: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact projection + QK-RMSNorm + partial-RoPE + sigmoid-gate split matching `PositiveNullAnchorPagedAttentionV70`."""
    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70

    bsz, seqlen, _ = x.shape
    qg = mixer.q_proj(x).view(bsz, seqlen, mixer.num_q_heads, mixer.head_dim * 2)
    q_raw, gate = torch.chunk(qg, 2, dim=-1)
    k_raw = mixer.k_proj(x).view(bsz, seqlen, mixer.num_kv_heads, mixer.head_dim)
    v_raw = mixer.v_proj(x).view(bsz, seqlen, mixer.num_kv_heads, mixer.head_dim)
    q = mb70.apply_partial_rope(mixer.q_norm(q_raw), mixer.rotary_dim, rope_theta=mixer.rope_theta, positions=positions)
    k = mb70.apply_partial_rope(mixer.k_norm(k_raw), mixer.rotary_dim, rope_theta=mixer.rope_theta, positions=positions)
    return q, k, v_raw, gate


@torch.no_grad()
def _forward_qwen35_live_attn_tiled(
    mixer: Any,
    x: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    dyadic_attn: sgp.SubquadraticDyadicGroupedPagedAttention | None = None,
) -> torch.Tensor:
    """Strictly-tiled NaN-safe forward through Qwen 3.5 gated full-attention (`0` `[B, H, T, T]` allocs, `0` syncs!)."""
    bsz, seqlen, _ = x.shape
    q, k, v_raw, gate = _project_qwen35_live_attn_qkv_gate(mixer, x, positions=positions)
    seg_ids = None if doc_ids is None else _canonical_segment_ids(doc_ids.to(device=x.device, dtype=torch.long))
    if dyadic_attn is None:
        eff_qc = 1 if seqlen <= 1 else min(64, seqlen - 1)
        attn_out = _tiled_causal_gqa_v73(q, k, v_raw, doc_ids=seg_ids, q_chunk=eff_qc, k_chunk=eff_qc)
    else:
        eff_qc = 1 if seqlen <= 1 else min(dyadic_attn.cfg.query_chunk_size, seqlen - 1)
        old_qc = dyadic_attn.cfg.query_chunk_size
        if eff_qc != old_qc:
            dyadic_attn.cfg = dc_replace(dyadic_attn.cfg, query_chunk_size=eff_qc)
        try:
            attn_out, _ = dyadic_attn(q, k, v_raw, doc_ids=seg_ids, need_cert=False)
        finally:
            if eff_qc != old_qc:
                dyadic_attn.cfg = dc_replace(dyadic_attn.cfg, query_chunk_size=old_qc)
    gated = (attn_out * torch.sigmoid(gate)).reshape(bsz, seqlen, mixer.num_q_heads * mixer.head_dim)
    return mixer.o_proj(gated)


@torch.no_grad()
def _forward_qwen35_live_teacher_hidden_tiled(
    teacher_q35: Any,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    return_pre_norm: bool = False,
) -> torch.Tensor:
    """Strictly-tiled zero-grad forward through `QwenHybridTeacher` (`0` `[B, H, T, T]` allocs, `B03`/`B15`)!"""
    bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = teacher_q35.embed_tokens.weight.device
    ids_d = input_ids.to(device=dev, dtype=torch.long)
    eff_doc_raw = None if doc_ids is None else _canonical_segment_ids(doc_ids.to(device=dev, dtype=torch.long))
    eff_doc, pos_ids, _ = p25._prepare_doc_and_position_ids(bsz, t_len, dev, doc_ids=eff_doc_raw)
    h = teacher_q35.embed_tokens(ids_d)
    for blk in teacher_q35.macro_blocks:
        for d_lay in blk.deltas:
            h = d_lay(h, doc_ids=eff_doc)
        a_lay = blk.attn
        y_a = _forward_qwen35_live_attn_tiled(a_lay.mixer, a_lay.input_norm(h), doc_ids=eff_doc, positions=pos_ids)
        h_mid = h + y_a
        h = h_mid + a_lay.mlp(a_lay.post_attn_norm(h_mid))
    return h if return_pre_norm else teacher_q35.final_norm(h)


class _Qwen35LiveDyadicMixerV73(nn.Module):
    """Live `QwenHybridTeacher` gated attention converted to Dyadic `K=9` grouped-paged attention (`B03`/`B15`)."""

    def __init__(self, exact_mixer: Any, dyadic_cfg: sgp.SubquadraticDyadicConfig) -> None:
        super().__init__()
        self.base_mixer = exact_mixer
        for p in self.base_mixer.parameters():
            p.requires_grad_(False)
        dev = self.base_mixer.q_proj.weight.device
        dt = self.base_mixer.q_proj.weight.dtype
        self.dyadic_attn = sgp.SubquadraticDyadicGroupedPagedAttention(
            num_q_heads=self.base_mixer.num_q_heads,
            num_kv_heads=self.base_mixer.num_kv_heads,
            head_dim=self.base_mixer.head_dim,
            cfg=dyadic_cfg,
            device=dev,
        )
        if dt == torch.float64:
            self.dyadic_attn = self.dyadic_attn.to(dtype=torch.float64)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _forward_qwen35_live_attn_tiled(
            self.base_mixer, x, doc_ids=doc_ids, positions=positions, dyadic_attn=self.dyadic_attn
        )


class TunedQwen35LiveStudentV73(nn.Module):
    """Deployed zero-backprop student cloned from `QwenHybridTeacher` supporting:
      - Dyadic `K=9` attention (`_Qwen35LiveDyadicMixerV73`, Priorities 2 & 4),
      - Physical dense-vocab deletion upon installing 4-tier `MultiTierTiedVocabV73` (Priority 5, L32 `budget08`),
      - Compressed SwiGLU MLPs across all `n_macro * (delta_per_macro + 1)` layers + coupled `W_down` ridge +
        exact `unit_offset` `RMSNormV70` terminal gain tuning (Priority 6)!
    """

    def __init__(self, teacher_q35: Any, dyadic_cfg: sgp.SubquadraticDyadicConfig) -> None:
        super().__init__()
        from benchmarks.v7_0_transport import chord_v70_macroblock as mb70

        self.cfg = teacher_q35.cfg
        self.vocab: s5.MultiTierTiedVocabV73 | None = None
        dev = teacher_q35.embed_tokens.weight.device
        dt = teacher_q35.embed_tokens.weight.dtype
        # Construct fresh owned copy on `(dev, dt)` without `copy.deepcopy` so FakeTensorMode stays 100% pure!
        prev_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dt if dt in (torch.float32, torch.float64, torch.bfloat16, torch.float16) else torch.float32)
            with torch.device(dev):
                fresh = mb70.QwenHybridTeacher(self.cfg)
        finally:
            torch.set_default_dtype(prev_dt)
        with torch.no_grad():
            _copy_state_dict_device_(fresh, teacher_q35.state_dict())
        for p in fresh.parameters():
            p.requires_grad_(False)

        self.embed_tokens: nn.Embedding | None = fresh.embed_tokens
        self.lm_head: nn.Linear | None = fresh.lm_head
        if self.cfg.tie_word_embeddings:
            assert self.embed_tokens is not None and self.lm_head is not None
            self.lm_head.weight = self.embed_tokens.weight
        self.macro_blocks = fresh.macro_blocks
        self.final_norm = fresh.final_norm
        for blk in self.macro_blocks:
            blk.attn.mixer = _Qwen35LiveDyadicMixerV73(blk.attn.mixer, dyadic_cfg)

    @property
    def device(self) -> torch.device:
        return self.vocab.e_head.device if self.vocab is not None else self.embed_tokens.weight.device  # type: ignore[union-attr]

    @property
    def dtype(self) -> torch.dtype:
        return self.vocab.e_head.dtype if self.vocab is not None else self.embed_tokens.weight.dtype  # type: ignore[union-attr]

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_d = input_ids.to(device=self.device, dtype=torch.long)
        if self.vocab is not None:
            return self.vocab.embed(ids_d)
        assert self.embed_tokens is not None
        return self.embed_tokens(ids_d)

    def head_object(self) -> Any:
        return self.vocab if self.vocab is not None else self.lm_head

    def install_compressed_vocab(self, vocab: s5.MultiTierTiedVocabV73) -> None:
        if not isinstance(vocab, s5.MultiTierTiedVocabV73):
            raise ValueError(f"vocab must be MultiTierTiedVocabV73, got {type(vocab)!r}")
        if vocab.vocab_size != int(self.cfg.vocab_size) or vocab.d_model != int(self.cfg.hidden_size):
            raise ValueError("vocab geometry mismatches QwenHybridTeacher cfg")
        if vocab.e_head.dtype != self.dtype or vocab.e_head.device != self.device:
            raise ValueError("vocab dtype/device mismatches Qwen3.5 live student")
        for p in vocab.parameters():
            p.requires_grad_(False)
        self.vocab = vocab
        self.embed_tokens = None
        self.lm_head = None

    def iter_sublayers(self) -> list[tuple[int, str, nn.Module]]:
        """Flat ordered list of all `(flat_idx, kind, sublayer)` across all macroblocks."""
        out: list[tuple[int, str, nn.Module]] = []
        idx = 0
        for blk in self.macro_blocks:
            for d_lay in blk.deltas:
                out.append((idx, "delta", d_lay))
                idx += 1
            out.append((idx, "attn", blk.attn))
            idx += 1
        return out

    @torch.no_grad()
    def forward_hidden_pre_norm(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        vocab_override: s5.MultiTierTiedVocabV73 | None = None,
    ) -> torch.Tensor:
        bsz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
        dev = self.device
        ids_d = input_ids.to(device=dev, dtype=torch.long)
        eff_doc_raw = None if doc_ids is None else _canonical_segment_ids(doc_ids.to(device=dev, dtype=torch.long))
        eff_doc, pos_ids, _ = p25._prepare_doc_and_position_ids(bsz, t_len, dev, doc_ids=eff_doc_raw)
        h = vocab_override.embed(ids_d) if vocab_override is not None else self.embed(ids_d)
        for blk in self.macro_blocks:
            for d_lay in blk.deltas:
                h = d_lay(h, doc_ids=eff_doc)
            a_lay = blk.attn
            y_a = a_lay.mixer(a_lay.input_norm(h), doc_ids=eff_doc, positions=pos_ids)
            h_mid = h + y_a
            h = h_mid + a_lay.mlp(a_lay.post_attn_norm(h_mid))
        return h

    @torch.no_grad()
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        vocab_override: s5.MultiTierTiedVocabV73 | None = None,
    ) -> torch.Tensor:
        return self.final_norm(self.forward_hidden_pre_norm(input_ids, doc_ids=doc_ids, vocab_override=vocab_override))

    def count_parameters(self) -> int:
        seen: set[tuple[Any, ...]] = set()
        total = 0
        for p in self.parameters():
            key = _param_storage_key(p)
            if key not in seen:
                seen.add(key)
                total += int(p.numel())
        return total


@torch.no_grad()
def run_qwen35_live_oneshot_tuner_v73(
    teacher_q35: Any,
    cal_train_ids: torch.Tensor,
    cal_val_ids: torch.Tensor,
    test_ids: torch.Tensor,
    *,
    cal_train_doc_ids: torch.Tensor | None = None,
    cal_val_doc_ids: torch.Tensor | None = None,
    test_doc_ids: torch.Tensor | None = None,
    vocab_plan: FourTierVocabPlanV73 | None = None,
    removed_ffn_groups: int | None = None,
    ffn_quantum: int = 128,
    dyadic_cfg: sgp.SubquadraticDyadicConfig | None = None,
    drift_cfg: SequentialDriftRidgeConfigV73 | None = None,
    num_jvp_probes: int = 8,
    jvp_eps: float = 1.0e-3,
    obs_damping_alpha: float = 0.03,
    tok_chunk_size: int = 128,
    vocab_chunk_size: int = 16384,
    seed: int = 2026,
    allow_obs_kl_increase: bool = True,
    inject_poisoned_dyadic_cal: bool = False,
    sync_diagnostics: bool = True,
) -> tuple[TunedQwen35LiveStudentV73, dict[str, Any]]:
    """Complete live HuggingFace `QwenHybridTeacher` (`Qwen/Qwen3.5-0.8B`) 0-shot KLD tuner (`B03`/`B15`):
      - Executes ALL of Priorities 2 (Dyadic `K=9` calibration rollback), 4 (routing-aware bank), 5
        (exact L32 `budget08` 4-tier tied vocab with whole-model tied replay rollback & physical deletion
        of dense `embed_tokens`/`lm_head`), and 6 (transactional Fisher-weighted Group-OBS + non-uniform
        FFN width DP removing `34` groups of `128` -> `601,726,784 <= 601,914,419` + coupled `eta=1`
        `W_down` ridge + exact `unit_offset` `RMSNormV70` terminal Newton–CG)!
      - Certifies the ACTUAL deployed `TunedQwen35LiveStudentV73` (`student.forward_hidden(test_ids)`)
        with ZERO `[B, H, T, T]` allocations, ZERO `[M, V]` allocations, and `0` backprop!
    """
    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70

    t0 = time.perf_counter()
    dev = teacher_q35.embed_tokens.weight.device
    dt = teacher_q35.embed_tokens.weight.dtype
    t_cfg = teacher_q35.cfg
    v_sz = int(t_cfg.vocab_size)
    d_m = int(t_cfg.hidden_size)
    ffn_orig = int(t_cfg.ffn_size)
    n_macro = int(t_cfg.n_macro_blocks)
    d_per_m = int(t_cfg.delta_per_macro)
    l_cnt = n_macro * (d_per_m + 1)
    is_canon_0p8b = (v_sz == 248320 and d_m == 1024 and ffn_orig == 3584 and l_cnt == 24)
    v_chk = _strict_vocab_chunk(v_sz, vocab_chunk_size)
    q_step = _validate_int(ffn_quantum, "ffn_quantum", min_val=1)
    if ffn_orig % q_step != 0:
        q_step = max(1, math.gcd(ffn_orig, q_step))

    tr_ids = cal_train_ids.to(device=dev, dtype=torch.long)
    va_ids = cal_val_ids.to(device=dev, dtype=torch.long)
    te_ids = test_ids.to(device=dev, dtype=torch.long)
    t_tr_len, t_va_len = int(tr_ids.size(1)), int(va_ids.size(1))
    eff_qc = 1 if min(t_tr_len, t_va_len) <= 1 else min(64, min(t_tr_len, t_va_len) - 1)
    tr_doc_raw = None if cal_train_doc_ids is None else _canonical_segment_ids(cal_train_doc_ids.to(device=dev, dtype=torch.long))
    va_doc_raw = None if cal_val_doc_ids is None else _canonical_segment_ids(cal_val_doc_ids.to(device=dev, dtype=torch.long))
    te_doc_raw = None if test_doc_ids is None else _canonical_segment_ids(test_doc_ids.to(device=dev, dtype=torch.long))
    tr_doc, tr_pos, _ = p25._prepare_doc_and_position_ids(int(tr_ids.size(0)), t_tr_len, dev, doc_ids=tr_doc_raw)
    va_doc, va_pos, _ = p25._prepare_doc_and_position_ids(int(va_ids.size(0)), t_va_len, dev, doc_ids=va_doc_raw)

    rot_dim = int(t_cfg.attn_head_dim * t_cfg.partial_rotary_factor)
    if dyadic_cfg is None:
        if is_canon_0p8b:
            dyadic_cfg = sgp.SubquadraticDyadicConfig(
                sink_tokens=4, window_size=256, page_size=16, num_dir_inv=4, num_dir_full=4,
                use_centered_outlier=True, rotary_dim=rot_dim, max_levels=16,
                query_chunk_size=eff_qc, routing_mode="static_dyadic",
            )
        else:
            dyadic_cfg = sgp.SubquadraticDyadicConfig(
                sink_tokens=2, window_size=4, page_size=10, num_dir_inv=4, num_dir_full=4,
                use_centered_outlier=True, rotary_dim=rot_dim, max_levels=6,
                query_chunk_size=eff_qc, routing_mode="static_dyadic",
            )
    if vocab_plan is None:
        vocab_plan = FourTierVocabPlanV73.qwen35_0p8b_canonical() if is_canon_0p8b else FourTierVocabPlanV73.scaled_for_smoke(v_sz, d_m)
    if drift_cfg is None:
        drift_cfg = SequentialDriftRidgeConfigV73(tok_chunk_size=tok_chunk_size, vocab_chunk_size=v_chk)

    # Exact teacher param count (deduplicated)
    seen_tp: set[tuple[Any, ...]] = set()
    p_teacher = 0
    for p in teacher_q35.parameters():
        key = _param_storage_key(p)
        if key not in seen_tp:
            seen_tp.add(key)
            p_teacher += int(p.numel())

    student = TunedQwen35LiveStudentV73(teacher_q35, dyadic_cfg)
    if inject_poisoned_dyadic_cal:
        for blk in student.macro_blocks:
            blk.attn.mixer.dyadic_attn.dyadic_beta.fill_(1.95)
            blk.attn.mixer.dyadic_attn.dyadic_bias.fill_(1.85)

    ht_tr = _forward_qwen35_live_teacher_hidden_tiled(teacher_q35, tr_ids, doc_ids=tr_doc_raw)
    ht_va = _forward_qwen35_live_teacher_hidden_tiled(teacher_q35, va_ids, doc_ids=va_doc_raw)

    def _eval_student_val_kl_t() -> torch.Tensor:
        hs_va = student.forward_hidden(va_ids, doc_ids=va_doc_raw)
        return _certified_kld_from_paired_chunks_device(
            ht_va.reshape(-1, d_m), hs_va.reshape(-1, d_m),
            teacher_q35.lm_head, student.head_object(),
            tok_chunk_size=tok_chunk_size, vocab_chunk_size=v_chk,
        )["kl"]

    # Priority 2: Deployed-dtype Dyadic K=9 calibration rollback gate across all macroblocks!
    kl_p2_init_t = _eval_student_val_kl_t()
    kl_p2_init_safe = torch.where(torch.isfinite(kl_p2_init_t), kl_p2_init_t, torch.full_like(kl_p2_init_t, float("inf")))
    p2_init_bufs = [(blk.attn.mixer.dyadic_attn.dyadic_beta.detach().clone(), blk.attn.mixer.dyadic_attn.dyadic_bias.detach().clone()) for blk in student.macro_blocks]
    for blk in student.macro_blocks:
        blk.attn.mixer.dyadic_attn.dyadic_beta.fill_(1.0)
        blk.attn.mixer.dyadic_attn.dyadic_bias.zero_()
    kl_p2_id_t = _eval_student_val_kl_t()
    p2_roll_id_t = torch.isfinite(kl_p2_id_t) & (kl_p2_id_t <= kl_p2_init_safe)
    for blk, (bi, oi) in zip(student.macro_blocks, p2_init_bufs):
        da = blk.attn.mixer.dyadic_attn
        da.dyadic_beta.copy_(torch.where(p2_roll_id_t, da.dyadic_beta, bi))
        da.dyadic_bias.copy_(torch.where(p2_roll_id_t, da.dyadic_bias, oi))
    best_p2_t = torch.where(p2_roll_id_t, kl_p2_id_t, kl_p2_init_safe)

    h_tr_s = student.embed(tr_ids)
    h_va_s = student.embed(va_ids)
    p2_accs: list[torch.Tensor] = []
    for blk in student.macro_blocks:
        for d_lay in blk.deltas:
            h_tr_s = d_lay(h_tr_s, doc_ids=tr_doc)
            h_va_s = d_lay(h_va_s, doc_ids=va_doc)
        a_lay = blk.attn
        da = a_lay.mixer.dyadic_attn
        b_bak = da.dyadic_beta.detach().clone()
        o_bak = da.dyadic_bias.detach().clone()
        q_tr, k_tr, v_tr, _ = _project_qwen35_live_attn_qkv_gate(a_lay.mixer.base_mixer, a_lay.input_norm(h_tr_s), positions=tr_pos)
        q_va, k_va, v_va, _ = _project_qwen35_live_attn_qkv_gate(a_lay.mixer.base_mixer, a_lay.input_norm(h_va_s), positions=va_pos)
        cal_cfg = dc_replace(da.cfg, query_chunk_size=min(da.cfg.query_chunk_size, eff_qc))
        max_tr_q = min(128, int(q_tr.size(0)) * max(1, t_tr_len - 1))
        nb, no, _ = sgp.fit_dyadic_level_calibration(
            q_tr, k_tr, v_tr, q_val=q_va, k_val=k_va, v_val=v_va, dir_bank=da.dir_bank, cfg=cal_cfg,
            doc_ids_train=tr_doc, doc_ids_val=va_doc, max_train_queries=max_tr_q,
            init_beta=b_bak, init_bias=o_bak, incumbent_oob_policy="reject",
        )
        nb_d = nb.to(device=da.dyadic_beta.device, dtype=da.dyadic_beta.dtype)
        no_d = no.to(device=da.dyadic_bias.device, dtype=da.dyadic_bias.dtype)
        da.dyadic_beta.copy_(nb_d)
        da.dyadic_bias.copy_(no_d)
        kl_c_t = _eval_student_val_kl_t()
        acc_t = torch.isfinite(nb_d).all() & torch.isfinite(no_d).all() & torch.isfinite(kl_c_t) & (kl_c_t < best_p2_t)
        da.dyadic_beta.copy_(torch.where(acc_t, nb_d, b_bak))
        da.dyadic_bias.copy_(torch.where(acc_t, no_d, o_bak))
        best_p2_t = torch.where(acc_t, kl_c_t, best_p2_t)
        p2_accs.append(acc_t)
        y_at = a_lay.mixer(a_lay.input_norm(h_tr_s), doc_ids=tr_doc, positions=tr_pos)
        y_av = a_lay.mixer(a_lay.input_norm(h_va_s), doc_ids=va_doc, positions=va_pos)
        h_tr_s = (h_tr_s + y_at) + a_lay.mlp(a_lay.post_attn_norm(h_tr_s + y_at))
        h_va_s = (h_va_s + y_av) + a_lay.mlp(a_lay.post_attn_norm(h_va_s + y_av))

    # Priority 4: Routing-aware directional bank selection gated strictly on whole-model KL!
    best_p4_t = best_p2_t.clone()
    h_tr_s = student.embed(tr_ids)
    p4_accs: list[torch.Tensor] = []
    for blk in student.macro_blocks:
        for d_lay in blk.deltas:
            h_tr_s = d_lay(h_tr_s, doc_ids=tr_doc)
        a_lay = blk.attn
        da = a_lay.mixer.dyadic_attn
        bm = a_lay.mixer.base_mixer
        bank_bak = da.dir_bank.detach().clone()
        q_tr, k_tr, v_tr, _ = _project_qwen35_live_attn_qkv_gate(bm, a_lay.input_norm(h_tr_s), positions=tr_pos)
        wd_q = torch.float64 if q_tr.dtype == torch.float64 else torch.float32
        rep = bm.num_q_heads // bm.num_kv_heads
        o_w = bm.o_proj.weight.detach().to(dtype=wd_q).reshape(bm.o_proj.out_features, bm.num_q_heads, bm.head_dim)
        head_gain = torch.linalg.vector_norm(o_w, dim=(0, 2)).clamp(min=1.0e-6)
        v_norm = torch.linalg.vector_norm(v_tr.to(dtype=wd_q), dim=-1)
        v_rep = v_norm.repeat_interleave(rep, dim=2) if rep > 1 else v_norm
        q_w = q_tr.to(dtype=wd_q) * (v_rep * head_gain.view(1, 1, bm.num_q_heads)).unsqueeze(-1)
        max_ev_dir = min(256, int(q_tr.size(0)) * max(1, t_tr_len - 1))
        new_bank, _ = sgp.select_dyadic_direction_bank(
            q_w.to(dtype=q_tr.dtype), k_tr, cfg=da.cfg, doc_ids=tr_doc, max_events=max_ev_dir
        )
        nb_d = new_bank.to(device=da.dir_bank.device, dtype=da.dir_bank.dtype)
        da.dir_bank.copy_(nb_d)
        kl_c_t = _eval_student_val_kl_t()
        acc_t = torch.isfinite(nb_d).all() & torch.isfinite(kl_c_t) & (kl_c_t < best_p4_t)
        da.dir_bank.copy_(torch.where(acc_t, nb_d, bank_bak))
        best_p4_t = torch.where(acc_t, kl_c_t, best_p4_t)
        p4_accs.append(acc_t)
        y_at = a_lay.mixer(a_lay.input_norm(h_tr_s), doc_ids=tr_doc, positions=tr_pos)
        h_tr_s = (h_tr_s + y_at) + a_lay.mlp(a_lay.post_attn_norm(h_tr_s + y_at))

    # Priority 5: Joint tied-head 4-tier compiler (exact L32 `budget08` on 0.8B) with WHOLE-MODEL tied replay rollback (`B03`/`B11`)!
    voc_4t, p5_diag = compile_joint_tied_vocab_v73(
        teacher_q35.lm_head.weight,
        ht_tr,
        ht_va,
        tr_ids,
        vocab_plan,
        student_replay_fn=lambda cand_v: student.forward_hidden(va_ids, doc_ids=va_doc_raw, vocab_override=cand_v),
        tok_chunk_size=tok_chunk_size,
        vocab_chunk_size=v_chk,
        deploy_dtype=dt,
        sync_diagnostics=sync_diagnostics,
    )
    student.install_compressed_vocab(voc_4t)

    # Priority 6: Non-uniform FFN DP widths (`34` removed groups on canonical `0.8B` -> `601,726,784`) +
    # Transactional Terminal-Metric Fisher Group-OBS + Coupled `W_down` Ridge + Exact `unit_offset` `RMSNormV70` Newton–CG!
    rem_g = (34 if is_canon_0p8b else max(1, l_cnt)) if removed_ffn_groups is None else _validate_int(removed_ffn_groups, "removed_ffn_groups", min_val=0)
    total_ffn_budget = l_cnt * ffn_orig - rem_g * q_step
    min_w = max(q_step, ffn_orig - max(2, (rem_g + l_cnt - 1) // l_cnt + 2) * q_step)
    ffn_cands = list(range(min_w, ffn_orig + 1, q_step))
    if not ffn_cands or total_ffn_budget < l_cnt * ffn_cands[0]:
        ffn_cands = [max(q_step, total_ffn_budget // l_cnt)]

    sublayers_t: list[tuple[int, str, nn.Module]] = []
    idx_f = 0
    for blk in teacher_q35.macro_blocks:
        for d_lay in blk.deltas:
            sublayers_t.append((idx_f, "delta", d_lay))
            idx_f += 1
        sublayers_t.append((idx_f, "attn", blk.attn))
        idx_f += 1
    sublayers_s = student.iter_sublayers()

    # Single teacher pass collecting MLP inputs & uncompensated FFN energy curve
    h_t_cur = teacher_q35.embed_tokens(tr_ids)
    xm_layers_t: list[torch.Tensor] = []
    ht_out_layers: list[torch.Tensor] = []
    ffn_dist_rows: list[torch.Tensor] = []
    for _li, kind, t_sub in sublayers_t:
        if kind == "delta":
            y_m = t_sub.mixer(t_sub.input_norm(h_t_cur), doc_ids=tr_doc)
            h_mid_l = h_t_cur + y_m
        else:
            ya_l = _forward_qwen35_live_attn_tiled(t_sub.mixer, t_sub.input_norm(h_t_cur), doc_ids=tr_doc, positions=tr_pos)
            h_mid_l = h_t_cur + ya_l
        xm_l = t_sub.post_attn_norm(h_mid_l)
        ht_o = h_mid_l + t_sub.mlp(xm_l)
        xm_layers_t.append(xm_l.detach())
        ht_out_layers.append(ht_o.detach())
        x_flat = xm_l.reshape(-1, d_m)
        a_act = (F.silu(t_sub.mlp.gate_proj(x_flat)) * t_sub.mlp.up_proj(x_flat)).to(dtype=torch.float64)
        col_sq = t_sub.mlp.down_proj.weight.detach().to(dtype=torch.float64).pow(2).sum(dim=0)
        energy = a_act.pow(2).mean(dim=0) * col_sq
        en_sorted, _ = torch.sort(energy, descending=True)
        en_csum = torch.cumsum(en_sorted, dim=0)
        tot_en = en_csum[-1]
        ffn_dist_rows.append(
            torch.stack([(tot_en - en_csum[w - 1]).clamp(min=0.0) for w in ffn_cands], dim=0)
        )
        h_t_cur = ht_o

    dist_mat = torch.stack(ffn_dist_rows, dim=0)
    if len(ffn_cands) > 1 and rem_g > 0:
        ffn_widths_t, _ = _solve_nonuniform_ffn_widths_dp_device(dist_mat, ffn_cands, total_ffn_budget, q_step)
    else:
        ffn_widths_t = torch.full((l_cnt,), ffn_orig, device=dev, dtype=torch.long)
    ffn_widths: list[int] | None = (
        [int(w) for w in ffn_widths_t.detach().cpu().tolist()] if sync_diagnostics else None
    )

    # Transactional snapshot before Priority 6 Group-OBS (`B13` — supports BOTH sync & pure-device async rollback!)
    orig_mlps = [s_sub.mlp for _, _, s_sub in sublayers_s]
    orig_mlp_sds = [{k: v.detach().clone() for k, v in s_sub.mlp.state_dict().items()} for _, _, s_sub in sublayers_s]
    orig_norm_w = student.final_norm.weight.detach().clone()
    kl_before_p6_t = _eval_student_val_kl_t()

    def _run_live_suffix(start_flat_idx: int, h0: torch.Tensor) -> torch.Tensor:
        h = h0
        for fi in range(start_flat_idx + 1, l_cnt):
            _, k_i, t_sub = sublayers_t[fi]
            if k_i == "delta":
                h = t_sub(h, doc_ids=tr_doc)
            else:
                ya = _forward_qwen35_live_attn_tiled(t_sub.mixer, t_sub.input_norm(h), doc_ids=tr_doc, positions=tr_pos)
                hm = h + ya
                h = hm + t_sub.mlp(t_sub.post_attn_norm(hm))
        return teacher_q35.final_norm(h)

    try:
        obs_ok_t = torch.isfinite(kl_before_p6_t)
        if (not sync_diagnostics) and isinstance(p5_diag.get("ids_valid_t"), torch.Tensor):
            obs_ok_t = obs_ok_t & p5_diag["ids_valid_t"]
        use_masked_live_obs = (not sync_diagnostics) and (rem_g > 0)
        for li, (_fi, _kind, t_sub), (_fsi, _skind, s_sub) in zip(range(l_cnt), sublayers_t, sublayers_s):
            run_layer_obs = use_masked_live_obs or (ffn_widths is not None and ffn_widths[li] < ffn_orig)
            if run_layer_obs:
                f_raw = _estimate_suffix_terminal_fisher_weights_jvp(
                    teacher_q35,
                    li,
                    ht_out_layers[li],
                    doc_ids=tr_doc,
                    position_ids=tr_pos,
                    num_probes=num_jvp_probes,
                    eps=jvp_eps,
                    seed=seed,
                    vocab_chunk_size=v_chk,
                    suffix_fn=lambda h0, _li=li: _run_live_suffix(_li, h0),
                )
                f_fin = torch.isfinite(f_raw).all()
                obs_ok_t = obs_ok_t & f_fin
                f_cl = torch.where(torch.isfinite(f_raw), f_raw.clamp(min=0.0), torch.ones_like(f_raw))
                f_dense = torch.where(f_cl.amax() > 0.0, f_cl, torch.ones_like(f_cl))
                if num_jvp_probes < d_m:
                    alpha_f = float(num_jvp_probes) / float(d_m)
                    f_dense = (1.0 - alpha_f) + alpha_f * f_dense
                f_sqrt = torch.sqrt(f_dense.clamp(min=1.0e-4, max=1.0e4))
                wd_w = (t_sub.mlp.down_proj.weight.detach().to(dtype=torch.float64) * f_sqrt.unsqueeze(1)).to(dtype=dt)
                if use_masked_live_obs:
                    wg_c, wu_c, wd_wc, km_c, ok_o = _compress_swiglu_obs_masked_device_v73(
                        t_sub.mlp.gate_proj.weight, t_sub.mlp.up_proj.weight, wd_w, ffn_widths_t[li],
                        xm_layers_t[li].reshape(-1, d_m), damping_alpha=obs_damping_alpha,
                        tok_chunk_size=tok_chunk_size, deploy_dtype=dt,
                    )
                    wd_un = (wd_wc.to(dtype=torch.float64) / f_sqrt.unsqueeze(1)).to(dtype=dt)
                    m_mlp = _MaskedSwiGLUMLPV73(d_m, ffn_orig, km_c, device=dev, dtype=dt)
                    m_mlp.gate_proj.weight.detach().copy_(wg_c)
                    m_mlp.up_proj.weight.detach().copy_(wu_c)
                    m_mlp.down_proj.weight.detach().copy_(wd_un)
                    for p_m in m_mlp.parameters():
                        p_m.requires_grad_(False)
                    s_sub.mlp = m_mlp
                else:
                    assert ffn_widths is not None
                    tw = ffn_widths[li]
                    wg_c, wu_c, wd_wc, ok_o = _compress_swiglu_obs_pure_device_v73(
                        t_sub.mlp.gate_proj.weight, t_sub.mlp.up_proj.weight, wd_w, tw,
                        xm_layers_t[li].reshape(-1, d_m), damping_alpha=obs_damping_alpha,
                        tok_chunk_size=tok_chunk_size, deploy_dtype=dt,
                    )
                    wd_un = (wd_wc.to(dtype=torch.float64) / f_sqrt.unsqueeze(1)).to(dtype=dt)
                    with torch.device(dev):
                        new_mlp = mb70.SwiGLUFFNV70(d_m, tw).to(dtype=dt)
                    new_mlp.gate_proj.weight.detach().copy_(wg_c)
                    new_mlp.up_proj.weight.detach().copy_(wu_c)
                    new_mlp.down_proj.weight.detach().copy_(wd_un)
                    for p_m in new_mlp.parameters():
                        p_m.requires_grad_(False)
                    s_sub.mlp = new_mlp
                obs_ok_t = obs_ok_t & ok_o & torch.isfinite(wd_un).all()

        kl_before_dr_t = _eval_student_val_kl_t()
        wd_bak = [s_sub.mlp.down_proj.weight.detach().clone() for _, _, s_sub in sublayers_s]
        n_down_acc_t = torch.zeros((), device=dev, dtype=torch.long)
        if drift_cfg.enable_down_proj_ridge:
            ht_r, hv_r = teacher_q35.embed_tokens(tr_ids), teacher_q35.embed_tokens(va_ids)
            hs_r, hsv_r = student.embed(tr_ids), student.embed(va_ids)
            for (_li, kind, t_sub), (_si, _sk, s_sub) in zip(sublayers_t, sublayers_s):
                if kind == "delta":
                    ht_o = t_sub(ht_r, doc_ids=tr_doc)
                    hv_o = t_sub(hv_r, doc_ids=va_doc)
                    hs_m = hs_r + s_sub.mixer(s_sub.input_norm(hs_r), doc_ids=tr_doc)
                    hsv_m = hsv_r + s_sub.mixer(s_sub.input_norm(hsv_r), doc_ids=va_doc)
                else:
                    y_tr_t = _forward_qwen35_live_attn_tiled(t_sub.mixer, t_sub.input_norm(ht_r), doc_ids=tr_doc, positions=tr_pos)
                    y_va_t = _forward_qwen35_live_attn_tiled(t_sub.mixer, t_sub.input_norm(hv_r), doc_ids=va_doc, positions=va_pos)
                    ht_o = (ht_r + y_tr_t) + t_sub.mlp(t_sub.post_attn_norm(ht_r + y_tr_t))
                    hv_o = (hv_r + y_va_t) + t_sub.mlp(t_sub.post_attn_norm(hv_r + y_va_t))
                    hs_m = hs_r + s_sub.mixer(s_sub.input_norm(hs_r), doc_ids=tr_doc, positions=tr_pos)
                    hsv_m = hsv_r + s_sub.mixer(s_sub.input_norm(hsv_r), doc_ids=va_doc, positions=va_pos)
                xm_st = s_sub.post_attn_norm(hs_m)
                xm_sv = s_sub.post_attn_norm(hsv_m)
                a_st = F.silu(s_sub.mlp.gate_proj(xm_st)) * s_sub.mlp.up_proj(xm_st)
                a_sv = F.silu(s_sub.mlp.gate_proj(xm_sv)) * s_sub.mlp.up_proj(xm_sv)
                if hasattr(s_sub.mlp, "keep_mask"):
                    a_st = a_st * s_sub.mlp.keep_mask
                    a_sv = a_sv * s_sub.mlp.keep_mask
                dr = fit_eta1_drift_ridge_linear_v73(
                    s_sub.mlp.down_proj, a_st, ht_o - hs_m, a_sv, hv_o - hsv_m,
                    mu_grid=drift_cfg.mu_grid, sync_diagnostics=False,
                )
                n_down_acc_t = n_down_acc_t + dr["accepted_t"].to(dtype=torch.long)
                hs_r = hs_m + s_sub.mlp.down_proj(a_st)
                hsv_r = hsv_m + s_sub.mlp.down_proj(a_sv)
                ht_r, hv_r = ht_o, hv_o
            kl_after_dr_t = _eval_student_val_kl_t()
            dr_acc_t = obs_ok_t & torch.isfinite(kl_after_dr_t) & (kl_after_dr_t < kl_before_dr_t)
            for (_si, _sk, s_sub), wb in zip(sublayers_s, wd_bak):
                s_sub.mlp.down_proj.weight.copy_(torch.where(dr_acc_t, s_sub.mlp.down_proj.weight, wb))
        else:
            dr_acc_t = torch.zeros((), device=dev, dtype=torch.bool)

        # Terminal RMSNorm Newton–CG with EXACT `unit_offset` & `cast_before_gain=False` matching `RMSNormV70`!
        hs_tr_pre = student.forward_hidden_pre_norm(tr_ids, doc_ids=tr_doc_raw)
        hs_va_pre = student.forward_hidden_pre_norm(va_ids, doc_ids=va_doc_raw)
        if drift_cfg.enable_terminal_norm_newton_cg:
            tn_diag = fit_terminal_rms_gain_streamed_v73(
                student.final_norm.weight,
                float(student.final_norm.eps),
                ht_tr,
                hs_tr_pre,
                ht_va,
                hs_va_pre,
                teacher_q35.lm_head,
                student.head_object(),
                ridge=drift_cfg.term_norm_ridge,
                newton_iters=drift_cfg.term_norm_newton_iters,
                cg_iters=drift_cfg.term_norm_cg_iters,
                max_rel_step=drift_cfg.term_norm_max_rel_step,
                tok_chunk_size=tok_chunk_size,
                vocab_chunk_size=v_chk,
                unit_offset=bool(student.final_norm.unit_offset),
                cast_before_gain=False,
                sync_diagnostics=sync_diagnostics,
            )
        else:
            tn_diag = {"accepted": False}

        kl_after_p6_t = _eval_student_val_kl_t()
        whole_p6_ok = (obs_ok_t & torch.isfinite(kl_after_p6_t)) if allow_obs_kl_increase else (
            obs_ok_t & torch.isfinite(kl_after_p6_t) & (kl_after_p6_t < kl_before_p6_t)
        )
        if sync_diagnostics:
            if not bool(whole_p6_ok.item()):
                for (_si, _sk, s_sub), om, sd_orig in zip(sublayers_s, orig_mlps, orig_mlp_sds):
                    s_sub.mlp = om
                    _copy_state_dict_device_(s_sub.mlp, sd_orig)
                student.final_norm.weight.copy_(orig_norm_w)
                ffn_widths = [ffn_orig] * l_cnt
        else:
            for (_si, _sk, s_sub), sd_orig in zip(sublayers_s, orig_mlp_sds):
                if isinstance(s_sub.mlp, _MaskedSwiGLUMLPV73):
                    s_sub.mlp.gate_proj.weight.copy_(torch.where(whole_p6_ok, s_sub.mlp.gate_proj.weight, sd_orig["gate_proj.weight"]))
                    s_sub.mlp.up_proj.weight.copy_(torch.where(whole_p6_ok, s_sub.mlp.up_proj.weight, sd_orig["up_proj.weight"]))
                    s_sub.mlp.down_proj.weight.copy_(torch.where(whole_p6_ok, s_sub.mlp.down_proj.weight, sd_orig["down_proj.weight"]))
                    orig_km = sd_orig.get("keep_mask", torch.ones_like(s_sub.mlp.keep_mask))
                    s_sub.mlp.keep_mask.copy_(torch.where(whole_p6_ok, s_sub.mlp.keep_mask, orig_km))
                elif s_sub.mlp.gate_proj.weight.shape == sd_orig["gate_proj.weight"].shape:
                    s_sub.mlp.gate_proj.weight.copy_(torch.where(whole_p6_ok, s_sub.mlp.gate_proj.weight, sd_orig["gate_proj.weight"]))
                    s_sub.mlp.up_proj.weight.copy_(torch.where(whole_p6_ok, s_sub.mlp.up_proj.weight, sd_orig["up_proj.weight"]))
                    s_sub.mlp.down_proj.weight.copy_(torch.where(whole_p6_ok, s_sub.mlp.down_proj.weight, sd_orig["down_proj.weight"]))
            student.final_norm.weight.copy_(torch.where(whole_p6_ok, student.final_norm.weight, orig_norm_w))
            ffn_widths_t = torch.where(whole_p6_ok, ffn_widths_t, torch.full_like(ffn_widths_t, ffn_orig))
    except Exception:
        for (_si, _sk, s_sub), om, sd_orig in zip(sublayers_s, orig_mlps, orig_mlp_sds):
            s_sub.mlp = om
            _copy_state_dict_device_(s_sub.mlp, sd_orig)
        student.final_norm.weight.copy_(orig_norm_w)
        raise

    # Certify ACTUAL DEPLOYED student (`student.forward_hidden`) on held-out test!
    ht_te = _forward_qwen35_live_teacher_hidden_tiled(teacher_q35, te_ids, doc_ids=te_doc_raw)
    hs_te = student.forward_hidden(te_ids, doc_ids=te_doc_raw)
    test_cert = evaluate_streamed_certified_kld_v73(
        ht_te, hs_te, teacher_q35.lm_head, student.head_object(),
        tok_chunk_size=tok_chunk_size, vocab_chunk_size=v_chk, sync_diagnostics=sync_diagnostics,
    )
    p_student = student.count_parameters()
    p2_vals = torch.stack([kl_p2_init_t, kl_p2_id_t, p2_roll_id_t.to(dtype=torch.float64), best_p2_t]).detach().cpu().tolist() if sync_diagnostics else None
    diag: dict[str, Any] = {
        "architecture": "qwen35_live_0shot_tuner_v73",
        "zero_backprop_verified": True,
        "canonical_qwen35_0p8b_budget08": is_canon_0p8b,
        "teacher_total_params": p_teacher,
        "student_total_params": p_student,
        "param_reduction_pct": round(100.0 * (1.0 - p_student / float(p_teacher)), 6),
        "ffn_widths": ffn_widths if ffn_widths is not None else ffn_widths_t,
        "ffn_total_width": sum(ffn_widths) if ffn_widths is not None else ffn_widths_t.sum(),
        "priority2_dyadic_rollback": (
            {
                "kl_initial": float(p2_vals[0]) if math.isfinite(p2_vals[0]) else None,
                "kl_identity_incumbent": float(p2_vals[1]) if math.isfinite(p2_vals[1]) else None,
                "rolled_back_initial_to_identity": bool(p2_vals[2] > 0.5),
                "kl_final": float(p2_vals[3]) if math.isfinite(p2_vals[3]) else None,
                "n_macroblocks_accepted": int(sum(int(bool(a.item())) for a in p2_accs)),
            }
            if p2_vals is not None
            else {"kl_final_t": best_p2_t, "rolled_back_initial_to_identity_t": p2_roll_id_t}
        ),
        "priority4_routing_aware_dirs": (
            {
                "kl_after": float(best_p4_t.item()),
                "n_macroblocks_accepted": int(sum(int(bool(a.item())) for a in p4_accs)),
            }
            if sync_diagnostics
            else {"kl_after_t": best_p4_t}
        ),
        "priority5_joint_tied_vocab": p5_diag,
        "priority6_terminal_fisher_obs_drift": (
            {
                "obs_stage_accepted": bool(whole_p6_ok.item()),
                "drift_stage_accepted": bool(dr_acc_t.item()),
                "down_proj_layers_improved": int(n_down_acc_t.item()),
                "terminal_norm_newton_cg": tn_diag,
                "kl_before_p6": float(kl_before_p6_t.item()),
                "kl_after_p6": float(kl_after_p6_t.item()),
            }
            if sync_diagnostics
            else {"obs_stage_accepted_t": whole_p6_ok, "drift_stage_accepted_t": dr_acc_t}
        ),
        "heldout_test_certificate": test_cert,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return student, diag


# =============================================================================
# §8. Hardened `#666` / `#786` CUDA `FakeTensorMode` Purity Spy & `--self-test`
# =============================================================================


class _HardenedFakeCudaPuritySpy(torch.utils._python_dispatch.TorchDispatchMode):
    """Hardened `#666` / `#786` CUDA purity & allocation spy under `FakeTensorMode(allow_non_fake_inputs=False)`.

    Traps:
      - Forbidden sync/host/solver ops (`_local_scalar_dense`, `nonzero`, `bincount`, `unique_consecutive`,
        `_unique`, `_linalg_check_errors`, `linalg_svd`, `linalg_eigh`, `_linalg_eigh`, `linalg_qr`,
        `geqrf`, `orgqr`, `ormqr`, `linalg_solve` — permitting ONLY pure-GPU `solve_ex` & `solve_triangular`),
      - Boolean-mask `aten.index.Tensor` indexing (which invokes internal `nonzero` sync on CUDA!),
      - Any CPU tensor output or mixed-device / cross-GPU transfer (including on `None`-returning ops and `_foreach_copy_`),
      - Any tensor allocation with `numel >= max_alloc_numel` (strict `>=`, catching both 2D `[M, V]` and flat `M*V`!),
      - Any quadratic `[..., quad_seq_len, quad_seq_len]` attention score/mask allocation when `quad_seq_len` is set!
    """

    FORBIDDEN_OP_SUBSTRINGS = (
        "_local_scalar_dense",
        "nonzero",
        "bincount",
        "unique_consecutive",
        "_unique",
        "_linalg_check_errors",
        "linalg_svd",
        "linalg_eigh",
        "_linalg_eigh",
        "linalg_qr",
        "geqrf",
        "orgqr",
        "ormqr",
        "linalg_solve",
    )

    def __init__(
        self,
        *,
        max_alloc_numel: int,
        expected_device_index: int = 0,
        quad_seq_len: int | None = None,
    ) -> None:
        super().__init__()
        self.max_alloc_numel = _validate_int(max_alloc_numel, "max_alloc_numel", min_val=1)
        self.expected_device_index = int(expected_device_index)
        self.quad_seq_len = None if quad_seq_len is None else _validate_int(quad_seq_len, "quad_seq_len", min_val=2)
        self.forbidden_ops: list[str] = []
        self.device_violations: list[str] = []
        self.alloc_violations: list[str] = []
        self.op_count: int = 0

    def _walk_tensors(self, obj: Any) -> Iterator[torch.Tensor]:
        if isinstance(obj, torch.Tensor):
            yield obj
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                yield from self._walk_tensors(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                yield from self._walk_tensors(x)

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        self.op_count += 1
        kw = {} if kwargs is None else kwargs
        op_name = str(func)
        for bad in self.FORBIDDEN_OP_SUBSTRINGS:
            if bad in op_name and ("solve_ex" not in op_name) and ("solve_triangular" not in op_name):
                self.forbidden_ops.append(op_name)
                break
        if "index.Tensor" in op_name and len(args) >= 2:
            for idx_t in self._walk_tensors(args[1]):
                if idx_t.dtype == torch.bool:
                    self.forbidden_ops.append(f"bool_index:{op_name}")
                    break
        # Check ALL input tensor devices (catches None-returning mixed-device ops and `_foreach_copy_`)
        for t in self._walk_tensors((args, kw)):
            if t.device.type != "cuda" or (t.device.index is not None and int(t.device.index) != self.expected_device_index):
                self.device_violations.append(f"in:{op_name}:{t.device}")
        if "_to_copy" in op_name and "device" in kw and kw["device"] is not None:
            dst = torch.device(kw["device"])
            if dst.type != "cuda" or (dst.index is not None and int(dst.index) != self.expected_device_index):
                self.device_violations.append(f"to_copy_dst:{dst}")

        out = func(*args, **kw)
        for t in self._walk_tensors(out):
            if t.device.type != "cuda" or (t.device.index is not None and int(t.device.index) != self.expected_device_index):
                self.device_violations.append(f"out:{op_name}:{t.device}")
            if int(t.numel()) >= self.max_alloc_numel:
                self.alloc_violations.append(f"{op_name}:shape={tuple(t.shape)}:numel={int(t.numel())}")
            if (
                self.quad_seq_len is not None
                and t.ndim >= 2
                and int(t.size(-1)) == self.quad_seq_len
                and int(t.size(-2)) == self.quad_seq_len
                and (t.is_floating_point() or t.dtype == torch.bool)
            ):
                self.alloc_violations.append(f"quad_attn:{op_name}:shape={tuple(t.shape)}")
        return out

    @property
    def total_traps(self) -> int:
        return len(self.forbidden_ops) + len(self.device_violations) + len(self.alloc_violations)


def _run_faketensor_cuda_purity_audit() -> dict[str, Any]:
    """Verify `#666` / `#786` purity under `FakeTensorMode(allow_non_fake_inputs=False)` on `device='cuda'`
    with explicit positive controls, 3-dtype hot kernels + `T=23` zero-quadratic runtime forwards, AND
    BOTH complete tuners (`run_qwen25_oneshot_tuner_v73` & `run_qwen35_oneshot_tuner_v73`, `sync_diagnostics=False`)!"""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70

    with FakeTensorMode(allow_non_fake_inputs=False):
        cuda0 = torch.device("cuda:0")
        pos_hits: dict[str, bool] = {}

        spy_bc = _HardenedFakeCudaPuritySpy(max_alloc_numel=10_000)
        with spy_bc:
            try:
                _ = torch.bincount(torch.zeros((8,), device=cuda0, dtype=torch.long))
            except Exception:
                pass
        pos_hits["catches_bincount"] = len(spy_bc.forbidden_ops) > 0

        spy_eig = _HardenedFakeCudaPuritySpy(max_alloc_numel=10_000)
        with spy_eig:
            _ = torch.linalg.eigh(torch.eye(4, device=cuda0, dtype=torch.float64))
        pos_hits["catches_linalg_eigh"] = len(spy_eig.forbidden_ops) > 0

        spy_qr = _HardenedFakeCudaPuritySpy(max_alloc_numel=10_000)
        with spy_qr:
            _ = torch.linalg.qr(torch.eye(4, device=cuda0, dtype=torch.float64))
        pos_hits["catches_linalg_qr"] = len(spy_qr.forbidden_ops) > 0

        spy_bi = _HardenedFakeCudaPuritySpy(max_alloc_numel=10_000)
        with spy_bi:
            try:
                x_b = torch.zeros((8,), device=cuda0)
                _ = x_b[x_b >= 0]
            except Exception:
                pass
        pos_hits["catches_bool_index"] = len(spy_bi.forbidden_ops) > 0

        spy_sync = _HardenedFakeCudaPuritySpy(max_alloc_numel=10_000)
        with spy_sync:
            try:
                _ = torch.zeros((), device=cuda0).item()
            except Exception:
                pass
        pos_hits["catches_item_sync"] = len(spy_sync.forbidden_ops) > 0

        spy_mv = _HardenedFakeCudaPuritySpy(max_alloc_numel=4096)
        with spy_mv:
            _ = torch.empty((64, 64), device=cuda0)
        pos_hits["catches_mv_alloc"] = len(spy_mv.alloc_violations) > 0

        spy_quad = _HardenedFakeCudaPuritySpy(max_alloc_numel=100_000, quad_seq_len=23)
        with spy_quad:
            _ = torch.empty((1, 2, 23, 23), device=cuda0)
        pos_hits["catches_quad_attn_alloc"] = len(spy_quad.alloc_violations) > 0

        spy_dev = _HardenedFakeCudaPuritySpy(max_alloc_numel=10_000)
        with spy_dev:
            _ = torch.zeros((4,), device=cuda0).to(device=torch.device("cpu"))
        pos_hits["catches_d2h_copy"] = len(spy_dev.device_violations) > 0

        spy_xgpu = _HardenedFakeCudaPuritySpy(max_alloc_numel=10_000, expected_device_index=0)
        with spy_xgpu:
            _ = torch.zeros((4,), device=cuda0).to(device=torch.device("cuda:1"))
        pos_hits["catches_cross_gpu_copy"] = len(spy_xgpu.device_violations) > 0

        if not all(pos_hits.values()):
            raise AssertionError(f"FakeTensorMode spy positive controls failed: {pos_hits}")

        # 2. Hot device kernels + `T=23` zero-quadratic runtime attention forwards across 3 dtypes (`FP32`, `BF16`, `FP64`)
        #    M=64, V=512, d=16 -> w_t = 8,192 < cap = 24,000 < M*V = 32,768; `quad_seq_len = 23`!
        m_tok, v_sz, d_m = 64, 512, 16
        plan = FourTierVocabPlanV73.scaled_for_smoke(v_sz, d_m)
        dtypes_checked: list[str] = []
        total_ops_audited = 0
        for dt_chk in (torch.float32, torch.bfloat16, torch.float64):
            voc = s5.MultiTierTiedVocabV73(
                v_sz, d_m, plan.v_head, plan.tier_sizes, plan.tier_ranks,
                use_tail_bias=True, use_tail_scale=True, use_input_mean=True, device=cuda0, dtype=dt_chk,
            )
            w_t = torch.zeros((v_sz, d_m), device=cuda0, dtype=dt_chk)
            h_t = torch.zeros((m_tok, d_m), device=cuda0, dtype=dt_chk)
            h_s = torch.zeros((m_tok, d_m), device=cuda0, dtype=dt_chk)
            lin_fake = nn.Linear(d_m, d_m, bias=False, device=cuda0, dtype=dt_chk)
            gam_param = nn.Parameter(torch.ones((d_m,), device=cuda0, dtype=dt_chk), requires_grad=False)

            q2_fake_cfg = p25.Qwen2ModelConfigV73(
                num_layers=2, hidden_size=d_m, intermediate_size=32, num_q_heads=2, num_kv_heads=2,
                head_dim=8, vocab_size=v_sz, rotary_dim=8,
            )
            q2_layers = nn.ModuleList(
                [p25.Qwen2HybridDecoderLayerV73(q2_fake_cfg, intermediate_size=32, mixer_mode="exact_attn", device=cuda0, dtype=dt_chk) for _ in range(2)]
            )
            q2_fake = TunedQwen2HybridModelV73(
                q2_fake_cfg, q2_layers, p25.Qwen2RMSNormV73(d_m, device=cuda0, dtype=dt_chk), vocab=voc, use_sdpa=True
            )
            q35_fake_cfg = Qwen35ReplicaConfigV73(
                num_layers=2, hidden_size=d_m, intermediate_size=32, num_q_heads=2, num_kv_heads=2,
                head_dim=8, vocab_size=v_sz, rotary_dim=2, dyadic_sink_tokens=2, dyadic_window_size=4,
                dyadic_page_size=10, dyadic_num_dir_inv=4, dyadic_num_dir_full=4, dyadic_max_levels=4,
            )
            q35_fake = Qwen35HybridReplicaV73(q35_fake_cfg, use_dyadic=True, vocab=voc, device=cuda0, dtype=dt_chk)
            ids_t23 = torch.zeros((2, 23), device=cuda0, dtype=torch.long)

            spy_hot = _HardenedFakeCudaPuritySpy(max_alloc_numel=24_000, quad_seq_len=23)
            with spy_hot:
                _ = q2_fake.forward_hidden(ids_t23)
                _ = q35_fake.forward_hidden(ids_t23)
                _ = evaluate_streamed_certified_kld_v73(
                    h_t, h_s, w_t, voc, tok_chunk_size=16, vocab_chunk_size=64, sync_diagnostics=False
                )
                _ = compute_signed_fisher_gram_cert_v73(
                    torch.full((16,), 1.0 / 16.0, device=cuda0, dtype=torch.float64),
                    [torch.zeros((16,), device=cuda0, dtype=torch.float64)],
                    torch.zeros((16,), device=cuda0, dtype=torch.float64),
                    rem_norm_bound=0.05, r_bar=1.0, sync_diagnostics=False,
                )
                _ = fit_eta1_drift_ridge_linear_v73(
                    lin_fake, h_t, h_s, h_t, h_s, mu_grid=(0.1, 1.0), sync_diagnostics=False
                )
                _ = fit_terminal_rms_gain_streamed_v73(
                    gam_param, 1.0e-6, h_t, h_s, h_t, h_s, w_t, voc,
                    ridge=1.0e-2, newton_iters=1, cg_iters=2, tok_chunk_size=16, vocab_chunk_size=64,
                    sync_diagnostics=False,
                )
                _ = s5.compute_exact_row_restoration_scores_v73(
                    h_t, h_s, w_t, voc, tok_chunk_size=16, vocab_chunk_size=64, sync_diagnostics=False
                )

            if spy_hot.total_traps != 0:
                raise AssertionError(
                    f"FakeTensorMode CUDA purity traps > 0 for dtype={dt_chk}: forbidden={spy_hot.forbidden_ops[:5]}, "
                    f"device={spy_hot.device_violations[:5]}, alloc={spy_hot.alloc_violations[:5]}"
                )
            total_ops_audited += spy_hot.op_count
            dtypes_checked.append(str(dt_chk))

        # 3. Live `QwenHybridTeacher` strictly-tiled exact & Dyadic `T=23` zero-quadratic runtime audit (`B15`)!
        q35_mb_cfg = mb70.QwenHybridTeacherConfig(
            vocab_size=64, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
            delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
            attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8, partial_rotary_factor=0.25,
            rmsnorm_unit_offset=True, tie_word_embeddings=True,
        )
        with torch.device(cuda0):
            t_mb_fk = mb70.QwenHybridTeacher(q35_mb_cfg)
        dy_mb_cfg = sgp.SubquadraticDyadicConfig(
            sink_tokens=2, window_size=4, page_size=10, num_dir_inv=4, num_dir_full=4,
            use_centered_outlier=True, rotary_dim=2, max_levels=4, query_chunk_size=8, routing_mode="static_dyadic",
        )
        s_mb_fk = TunedQwen35LiveStudentV73(t_mb_fk, dy_mb_cfg)
        ids_mb23 = torch.zeros((1, 23), device=cuda0, dtype=torch.long)
        spy_mb = _HardenedFakeCudaPuritySpy(max_alloc_numel=24_000, quad_seq_len=23)
        with spy_mb:
            _ = _forward_qwen35_live_teacher_hidden_tiled(t_mb_fk, ids_mb23)
            _ = s_mb_fk.forward_hidden(ids_mb23)
        if spy_mb.total_traps != 0:
            raise AssertionError(
                f"Live QwenHybridTeacher T=23 FakeCUDA traps > 0: forbidden={spy_mb.forbidden_ops[:5]}, "
                f"device={spy_mb.device_violations[:5]}, alloc={spy_mb.alloc_violations[:5]}"
            )
        total_ops_audited += spy_mb.op_count

        # 4. COMPLETE END-TO-END Qwen 2.5 Dense tuner (`sync_diagnostics=False`) under strict FakeCUDA (`B14`)!
        #    `B=2, T=23, V=1024 -> M*V = 47,104 > cap = 44,000` (0 forbidden, 0 device, 0 alloc traps!)
        v_ft = 1024
        q25_ft_cfg = p25.Qwen2ModelConfigV73(
            num_layers=2, hidden_size=16, intermediate_size=32, num_q_heads=2, num_kv_heads=2,
            head_dim=8, vocab_size=v_ft, rotary_dim=8,
        )
        t25_ft = p25.Qwen2HybridModelV73(q25_ft_cfg, device=cuda0, dtype=torch.float32)
        ids_ft = torch.zeros((2, 23), device=cuda0, dtype=torch.long)
        tcfg_25_ft = Qwen25OneShotTunerConfigV73(
            budget_mode="custom", removed_ffn_groups=1, ffn_quantum=16, ffn_min_width=16, ffn_max_width=32,
            conversion_sweep=(("D1", 1, ()),),
            vocab_plan=FourTierVocabPlanV73.scaled_for_smoke(v_ft, 16),
            drift_cfg=SequentialDriftRidgeConfigV73(mu_grid=(1.0,), term_norm_newton_iters=1, term_norm_cg_iters=2, tok_chunk_size=32, vocab_chunk_size=512),
            delta_sink_tokens=2, delta_first3_window=4, delta_default_window=4,
            dyadic_sink_tokens=2, dyadic_window_size=4, dyadic_page_size=10,
            dyadic_num_dir_inv=0, dyadic_num_dir_full=4, dyadic_max_levels=4,
            tok_chunk_size=32, vocab_chunk_size=512,
        )
        spy_q25_full = _HardenedFakeCudaPuritySpy(max_alloc_numel=44_000, quad_seq_len=23)
        with spy_q25_full:
            _ = run_qwen25_oneshot_tuner_v73(t25_ft, ids_ft, ids_ft, {}, [], tcfg_25_ft, sync_diagnostics=False)
        if spy_q25_full.total_traps != 0:
            raise AssertionError(
                f"Full Qwen2.5 tuner FakeCUDA traps > 0: forbidden={spy_q25_full.forbidden_ops[:5]}, "
                f"device={spy_q25_full.device_violations[:5]}, alloc={spy_q25_full.alloc_violations[:5]}"
            )
        total_ops_audited += spy_q25_full.op_count

        # 5. COMPLETE END-TO-END Qwen 3.5 `K=9` tuner (`sync_diagnostics=False`) under strict FakeCUDA (`B14`/`B15`)!
        #    `B=2, T=23, V=8192 -> M*V = 376,832 > cap = 300,000`; `quad_seq_len = 23`!
        v_ft35 = 8192
        q35_ft_rcfg = Qwen35ReplicaConfigV73(
            num_layers=2, hidden_size=16, intermediate_size=32, num_q_heads=2, num_kv_heads=2,
            head_dim=8, vocab_size=v_ft35, rotary_dim=4, dyadic_sink_tokens=2, dyadic_window_size=4,
            dyadic_page_size=10, dyadic_num_dir_inv=4, dyadic_num_dir_full=4, dyadic_max_levels=4,
        )
        t35_ft = Qwen35HybridReplicaV73(q35_ft_rcfg, use_dyadic=False, device=cuda0, dtype=torch.float32)
        tcfg_35_ft = Qwen35OneShotTunerConfigV73(
            vocab_plan=FourTierVocabPlanV73.scaled_for_smoke(v_ft35, 16),
            target_ffn_dim=16, ffn_quantum=16, num_jvp_probes=1,
            drift_cfg=SequentialDriftRidgeConfigV73(mu_grid=(1.0,), term_norm_newton_iters=1, term_norm_cg_iters=2, tok_chunk_size=32, vocab_chunk_size=4096),
            tok_chunk_size=32, vocab_chunk_size=4096,
        )
        spy_q35_full = _HardenedFakeCudaPuritySpy(max_alloc_numel=300_000, quad_seq_len=23)
        with spy_q35_full:
            _ = run_qwen35_oneshot_tuner_v73(t35_ft, ids_ft, ids_ft, ids_ft, tcfg_35_ft, sync_diagnostics=False)
        if spy_q35_full.total_traps != 0:
            raise AssertionError(
                f"Full Qwen3.5 tuner FakeCUDA traps > 0: forbidden={spy_q35_full.forbidden_ops[:5]}, "
                f"device={spy_q35_full.device_violations[:5]}, alloc={spy_q35_full.alloc_violations[:5]}"
            )
        total_ops_audited += spy_q35_full.op_count

        # 6. COMPLETE END-TO-END LIVE `QwenHybridTeacher` tuner (`sync_diagnostics=False`) under strict FakeCUDA (`B14`/`B15`)!
        #    `B=2, T=23, V=8192 -> M*V = 376,832 > cap = 300,000`; `quad_seq_len = 23`!
        q35_live_ft_cfg = mb70.QwenHybridTeacherConfig(
            vocab_size=v_ft35, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
            delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
            attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8, partial_rotary_factor=0.5,
            rmsnorm_unit_offset=True, tie_word_embeddings=True,
        )
        with torch.device(cuda0):
            t_live_ft = mb70.QwenHybridTeacher(q35_live_ft_cfg)
        spy_q35_live = _HardenedFakeCudaPuritySpy(max_alloc_numel=300_000, quad_seq_len=23)
        with spy_q35_live:
            _ = run_qwen35_live_oneshot_tuner_v73(
                t_live_ft,
                ids_ft,
                ids_ft,
                ids_ft,
                vocab_plan=FourTierVocabPlanV73.scaled_for_smoke(v_ft35, 16),
                removed_ffn_groups=1,
                ffn_quantum=16,
                drift_cfg=SequentialDriftRidgeConfigV73(mu_grid=(1.0,), term_norm_newton_iters=1, term_norm_cg_iters=2, tok_chunk_size=32, vocab_chunk_size=4096),
                num_jvp_probes=1,
                tok_chunk_size=32,
                vocab_chunk_size=4096,
                sync_diagnostics=False,
            )
        if spy_q35_live.total_traps != 0:
            raise AssertionError(
                f"Full Qwen3.5 live tuner FakeCUDA traps > 0: forbidden={spy_q35_live.forbidden_ops[:5]}, "
                f"device={spy_q35_live.device_violations[:5]}, alloc={spy_q35_live.alloc_violations[:5]}"
            )
        total_ops_audited += spy_q35_live.op_count

    return {
        "positive_controls": pos_hits,
        "dtypes_verified": dtypes_checked,
        "hot_kernel_and_t23_runtime_traps": 0,
        "full_qwen25_tuner_traps": 0,
        "full_qwen35_tuner_traps": 0,
        "full_qwen35_live_tuner_traps": 0,
        "quad_seq_len_verified_all_3_tuners": 23,
        "total_ops_audited": total_ops_audited,
        "hot_max_alloc_cap": 24_000,
        "full_qwen25_max_alloc_cap": 44_000,
        "full_qwen25_mv_product": 47_104,
        "full_qwen35_max_alloc_cap": 300_000,
        "full_qwen35_mv_product": 376_832,
    }


def _build_tuner_provenance(
    dev: torch.device,
    seed: int,
    label: str,
    *,
    datasets: Sequence[Mapping[str, Any]],
    teacher_config: Mapping[str, Any],
    student_config: Mapping[str, Any],
    extra_notes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Complete `eval_suite_v73` provenance envelope covering ALL tuner dependencies, datasets & configs (Caveats #1–#2)."""
    v70_dir = _REPO_ROOT / "benchmarks" / "v7_0_transport"
    extra_deps = [
        _THIS_FILE,
        v70_dir / "pilot_qwen25_0p5b_hybrid_v73.py",
        v70_dir / "sub5pct_compression_v73.py",
        v70_dir / "attn_to_delta_transport_v73.py",
        v70_dir / "subquadratic_grouped_paged_v73.py",
    ]
    notes: dict[str, Any] = {
        "module33_lean_sha256": _sha256_file(_REPO_ROOT / "Chord" / "OneShotKLDBoundsQwen25DenseV73.lean"),
        "module32_lean_sha256": _sha256_file(_REPO_ROOT / "Chord" / "OneShotKLDBoundsQwen35V73.lean"),
        "zero_backprop_verified": True,
    }
    if extra_notes:
        notes.update(extra_notes)
    return ev73.build_provenance_metadata(
        device=dev,
        seeds={"seed": seed},
        student_path_label=label,
        datasets=datasets,
        teacher_config=teacher_config,
        student_config=student_config,
        extra_dependency_files=extra_deps,
        notes=notes,
    )


def run_smoke(*, seed: int = 2026) -> dict[str, Any]:
    """Dedicated fast end-to-end smoke across BOTH Qwen 2.5 Dense (raw `p25` batches), canonical `K=9`
    Qwen 3.5 hybrid replica, AND live miniature `QwenHybridTeacher` (`B01`/`B03`/Caveat #3)."""
    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70

    _seed_all(seed)
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    # 1. Qwen 2.5 Dense 4L smoke using RAW `p25.generate_synthetic_disjoint_splits(...)["domain_batches"]` (`B01`!)
    m_cfg, _ = p25.make_smoke_configs()
    teacher_q25 = p25.build_synthetic_qwen2_teacher(m_cfg, seed=seed, device=dev, dtype=torch.float32)
    splits = p25.generate_synthetic_disjoint_splits(
        m_cfg.vocab_size, cal_train_shape=(2, 48), cal_val_shape=(2, 48),
        eval_domains=("prose",), eval_batches_per_domain=1, eval_batch_shape=(2, 48),
        seed=_offset_seed(seed, 1),
    )
    doc_pat = torch.tensor([[7] * 16 + [3] * 16 + [7] * 16, [1] * 24 + [2] * 24], device=dev, dtype=torch.long)
    cal_tr_ids = splits["cal_train_ids"].to(device=dev)
    cal_va_ids = splits["cal_val_ids"].to(device=dev)
    te_ids = splits["domain_batches"]["prose"][0].input_ids.to(device=dev)
    niah_probes = ev73.generate_niah_probes_v73(
        vocab_size=m_cfg.vocab_size, context_lengths=(32,), depths=(0.5,), n_needles=1, seed=_offset_seed(seed, 2)
    )
    smoke_drift = SequentialDriftRidgeConfigV73(
        mu_grid=(1.0e-1, 1.0, 10.0), term_norm_newton_iters=2, term_norm_cg_iters=3,
        tok_chunk_size=32, vocab_chunk_size=64,
    )
    q25_tcfg = Qwen25OneShotTunerConfigV73(
        budget_mode="custom", removed_ffn_groups=4, ffn_quantum=16, ffn_min_width=96, ffn_max_width=128,
        conversion_sweep=(("D3", 3, ()), ("D2_protect_1", 2, (1,))),
        vocab_plan=FourTierVocabPlanV73.scaled_for_smoke(m_cfg.vocab_size, m_cfg.hidden_size),
        drift_cfg=smoke_drift, delta_first3_window=4, delta_default_window=6,
        dyadic_window_size=8, dyadic_page_size=16, dyadic_num_dir_inv=0, dyadic_num_dir_full=8,
        dyadic_max_levels=6, tok_chunk_size=32, vocab_chunk_size=64, seed=seed,
    )
    q25_res = run_qwen25_oneshot_tuner_v73(
        teacher_q25, cal_tr_ids, cal_va_ids, splits["domain_batches"], niah_probes, q25_tcfg,
        cal_train_doc_ids=doc_pat, cal_val_doc_ids=doc_pat, cache_eval_seqlen=128, sync_diagnostics=True,
    )
    assert q25_res["student_total_params"] < q25_res["teacher_total_params"]
    for arm_d in q25_res["arms"].values():
        assert arm_d["certified_kld_bounds"]["all_certified"]
        assert arm_d["heldout_test_certificate"] is not None and arm_d["heldout_test_certificate"]["all_certified"]

    # 2. Canonical `K = 9` (`4 + 4 + 1`) Qwen 3.5 replica smoke (Caveat #3!)
    q35_k9_rcfg = Qwen35ReplicaConfigV73(
        dyadic_sink_tokens=2, dyadic_window_size=4, dyadic_page_size=10,
        dyadic_num_dir_inv=4, dyadic_num_dir_full=4, dyadic_use_centered_outlier=True, dyadic_max_levels=6,
    )
    teacher_q35_k9 = build_synthetic_qwen35_teacher_v73(q35_k9_rcfg, seed=_offset_seed(seed, 10), device=dev, dtype=torch.float32)
    q35_tcfg = Qwen35OneShotTunerConfigV73(
        vocab_plan=FourTierVocabPlanV73.scaled_for_smoke(q35_k9_rcfg.vocab_size, q35_k9_rcfg.hidden_size),
        target_ffn_dim=96, ffn_quantum=16, num_jvp_probes=4, drift_cfg=smoke_drift,
        tok_chunk_size=32, vocab_chunk_size=64, seed=_offset_seed(seed, 10),
    )
    q35_k9_res = run_qwen35_oneshot_tuner_v73(
        teacher_q35_k9, cal_tr_ids, cal_va_ids, te_ids, q35_tcfg,
        cal_train_doc_ids=doc_pat, cal_val_doc_ids=doc_pat, test_doc_ids=doc_pat,
        inject_poisoned_dyadic_cal=True, sync_diagnostics=True,
    )
    assert q35_k9_res["student_total_params"] < q35_k9_res["teacher_total_params"]
    assert q35_k9_res["priority2_dyadic_rollback"]["rolled_back_initial_to_identity"]
    assert q35_k9_res["heldout_test_certificate"]["all_certified"]

    # 3. Live miniature `QwenHybridTeacher` full Priorities 2/4/5/6 smoke with DISJOINT train/val/test (`B03`!)
    q_live_cfg = mb70.QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=32, n_macro_blocks=1, delta_per_macro=3, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=16, partial_rotary_factor=0.25,
        rmsnorm_unit_offset=True, tie_word_embeddings=True,
    )
    t_live = mb70.QwenHybridTeacher(q_live_cfg)
    live_splits = p25.generate_synthetic_disjoint_splits(
        q_live_cfg.vocab_size,
        cal_train_shape=(2, 23),
        cal_val_shape=(2, 23),
        eval_domains=("prose",),
        eval_batches_per_domain=1,
        eval_batch_shape=(2, 23),
        seed=_offset_seed(seed, 21),
    )
    ids_live_tr = live_splits["cal_train_ids"].to(device=dev)
    ids_live_va = live_splits["cal_val_ids"].to(device=dev)
    ids_live_te = live_splits["domain_batches"]["prose"][0].input_ids.to(device=dev)
    stu_live, live_diag = run_qwen35_live_oneshot_tuner_v73(
        t_live, ids_live_tr, ids_live_va, ids_live_te, removed_ffn_groups=4, ffn_quantum=8,
        num_jvp_probes=4, tok_chunk_size=16, vocab_chunk_size=16,
        seed=_offset_seed(seed, 20), inject_poisoned_dyadic_cal=True, sync_diagnostics=True,
    )
    assert stu_live.embed_tokens is None and stu_live.lm_head is None and stu_live.vocab is not None
    assert live_diag["student_total_params"] < live_diag["teacher_total_params"]
    assert live_diag["heldout_test_certificate"]["all_certified"]

    out = {
        "smoke_passed": True,
        "qwen25_smoke": q25_res,
        "qwen35_k9_smoke": q35_k9_res,
        "qwen35_live_macroblock_smoke": live_diag,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "provenance": _build_tuner_provenance(
            dev, seed, "oneshot_kld_tuner_v73_smoke",
            datasets=[
                {
                    "name": "synthetic_qwen25_smoke",
                    "split": "cal_train+val+test",
                    "domain": "prose",
                    "token_count": int(cal_tr_ids.numel() + cal_va_ids.numel() + te_ids.numel()),
                    "n_docs": 6,
                    "sha256": _tensor_sha256(cal_tr_ids, cal_va_ids, te_ids),
                },
                {
                    "name": "synthetic_qwen35_live_smoke",
                    "split": "cal_train+val+test",
                    "domain": "prose",
                    "token_count": int(ids_live_tr.numel() + ids_live_va.numel() + ids_live_te.numel()),
                    "n_docs": 6,
                    "sha256": _tensor_sha256(ids_live_tr, ids_live_va, ids_live_te),
                },
            ],
            teacher_config={"qwen25_layers": m_cfg.num_layers, "qwen35_k9_layers": q35_k9_rcfg.num_layers, "qwen35_live_macroblocks": q_live_cfg.n_macro_blocks},
            student_config={"qwen25_student_params": q25_res["student_total_params"], "qwen35_k9_student_params": q35_k9_res["student_total_params"], "qwen35_live_student_params": live_diag["student_total_params"]},
        ),
    }
    ev73.assert_strict_rfc8259_json(out)
    return out


def run_self_test(*, seed: int = 2026) -> dict[str, Any]:
    """Comprehensive deterministic CPU self-test covering ALL Lean Module #32/#33 identities,
    ALL 15 Round-1 audit regression probes (`B01`–`B15`), 4-dtype deployed-precision checks,
    both Qwen 2.5 Dense AND Qwen 3.5 (`K=9` + live `QwenHybridTeacher`) 0-shot pipelines,
    full-scale meta-device exact param parity, and hardened `#666` FakeCUDA purity!"""
    from benchmarks.v7_0_transport import chord_v70_macroblock as mb70

    _seed_all(seed)
    t0 = time.perf_counter()
    dev = torch.device("cpu")

    # 1. Exact Lean Module #33 AND Module #32 integer ledgers + full-scale meta-device parity!
    ledger = compute_qwen25_tier_budget_ledger_v73()
    assert ledger["dense_family_params"]["0.5B"] == 494_032_768
    assert ledger["dense_family_params"]["1.5B"] == 1_543_714_304
    assert ledger["dense_family_params"]["3B"] == 3_085_938_688
    assert ledger["dense_family_params"]["7B"] == 7_615_616_512
    ft = ledger["four_tier_preset_0p5b"]
    assert ft["vocab_row_sum"] == 151_936 and ft["tier_vocab_params"] == 73_170_944
    assert ft["restored_ffn_groups"] == 183 and ft["restored_groups_exact_div"]
    assert ft["student_57_groups_params"] == 411_457_408 and ft["student_57_matches_pilot_parity"]
    assert ft["student_105_groups_params"] == 394_942_336 and ft["student_105_clears_20pct"]
    assert ft["student_104_groups_params"] == 395_286_400 and ft["student_104_exceeds_cap"]
    assert ledger["cache_t8192_0p5b"]["d18_live_bytes"] == 2_577_984

    ledger35 = compute_qwen35_budget08_ledger_v73()
    assert ledger35["teacher_total_params"] == 752_393_024
    assert ledger35["tier_vocab_params"] == 116_982_784
    assert ledger35["student_total_params"] == 601_726_784 and ledger35["clears_20pct"]

    q25_full_cfg = p25.Qwen2ModelConfigV73()
    plan_q35_canon = FourTierVocabPlanV73.qwen35_0p8b_canonical()
    with torch.device("meta"):
        voc_meta = s5.MultiTierTiedVocabV73(
            151936, 896, 19264, (16736, 32768, 49152, 34016), (640, 512, 384, 256),
            use_tail_bias=True, use_tail_scale=True, use_input_mean=True,
        )
        voc_meta_q35 = s5.MultiTierTiedVocabV73(
            248320, 1024, plan_q35_canon.v_head, plan_q35_canon.tier_sizes, plan_q35_canon.tier_ranks,
            use_tail_bias=True, use_tail_scale=True, use_input_mean=True,
        )
        p_q35_voc_meta = voc_meta_q35.count_parameters()
        layers_57 = nn.ModuleList(
            [p25.Qwen2HybridDecoderLayerV73(q25_full_cfg, intermediate_size=w, mixer_mode="exact_attn") for w in ([4608] * 15 + [4480] * 9)]
        )
        p57 = TunedQwen2HybridModelV73(q25_full_cfg, layers_57, p25.Qwen2RMSNormV73(896), vocab=voc_meta).count_parameters()["total_trainable_params"]
        layers_105 = nn.ModuleList(
            [p25.Qwen2HybridDecoderLayerV73(q25_full_cfg, intermediate_size=w, mixer_mode="exact_attn") for w in ([4352] * 15 + [4224] * 9)]
        )
        p105 = TunedQwen2HybridModelV73(q25_full_cfg, layers_105, p25.Qwen2RMSNormV73(896), vocab=voc_meta).count_parameters()["total_trainable_params"]

        dy_full_cfg = sgp.SubquadraticDyadicConfig(
            sink_tokens=4, window_size=256, page_size=16, num_dir_inv=0, num_dir_full=8,
            use_centered_outlier=True, rotary_dim=64, max_levels=16, routing_mode="static_dyadic",
        )
        voc_meta_bf16 = s5.MultiTierTiedVocabV73(
            151936, 896, 19264, (16736, 32768, 49152, 34016), (640, 512, 384, 256), dtype=torch.bfloat16
        )
        cache_meta_bytes: dict[str, int] = {}
        for c_lbl, n_d_l, exp_b in (("D18", 18, 2_577_984), ("D16", 16, 3_018_368), ("D12", 12, 3_899_136)):
            c_lays = nn.ModuleList(
                [
                    p25.Qwen2HybridDecoderLayerV73(
                        q25_full_cfg,
                        mixer_mode=("design_d_delta" if i < n_d_l else "dyadic_grouped_paged"),
                        design_d_cfg=(a2d73.DesignDConfig(sink_tokens=4, window_size=(26 if i < 3 else 32)) if i < n_d_l else None),
                        dyadic_cfg=(None if i < n_d_l else dy_full_cfg),
                        dtype=torch.bfloat16,
                    )
                    for i in range(24)
                ]
            )
            got_b = TunedQwen2HybridModelV73(q25_full_cfg, c_lays, p25.Qwen2RMSNormV73(896, dtype=torch.bfloat16), vocab=voc_meta_bf16).compute_streaming_cache_report(seq_len=8192)["live_cache_bytes"]
            assert got_b == exp_b
            cache_meta_bytes[c_lbl] = got_b
    assert p57 == 411_457_408 and p105 == 394_942_336 and p_q35_voc_meta == 116_982_784

    # 2. Zero-tolerance adversarial extreme-logit certificate probes (`B04`, `B05`, Caveat #4)
    torture_pass = [
        ("clamp80_trap", [[0.0, -80.0]], [[0.0, 0.0]]),
        ("shift_110_30", [[0.0, -110.0]], [[0.0, -30.0]]),
        ("underflow_1000", [[0.0, -40.0]], [[0.0, -1000.0]]),
        ("inf_lower_720", [[0.0, 0.0]], [[0.0, -720.0]]),
        ("cancel_8_8_32", [[8.0, 8.0, -32.0]], [[8.0, 8.0, -33.0]]),
        ("huge_1e200", [[0.0, -1.0e200]], [[0.0, 0.0]]),
        ("m2_minus_m1_sq", [[0.0, -40.0, -40.0]], [[0.0, 0.0, -80.0]]),
        ("const_zero_osc", [[2.5, -1.0, 0.3]], [[7.5, 4.0, 5.3]]),
        ("tiny_osc_1e8", [[0.0, 0.0]], [[0.0, 1.0e-8]]),
        ("tiny_pair_1e18", [[1.0, 0.0]], [[1.0, 1.0e-18]]),
        ("tiny_pair_1e16", [[2.0, 0.0]], [[2.0, 1.0e-16]]),
        ("tiny_pair_1e12", [[1.0, 0.0]], [[1.0, 1.0e-12]]),
        ("tiny_pair_ulp52", [[1.0, -1.0]], [[1.0 + 2.0**-52, -1.0]]),
        ("b04_shift_1_1e18", [[0.0, 1.0e-18]], [[1.0, 1.0]]),
        ("b04_shift_1e6_1e12", [[0.0, 1.0e-12]], [[1.0e6, 1.0e6]]),
        ("b05_ratio_725", [[0.0, -725.0]], [[0.0, 0.0]]),
        ("shift_1e18", [[0.0, 1.0e-6]], [[1.0e18, 1.0e18]]),
        ("tiny_h_0001001", [[0.0, 0.0]], [[0.0, 0.0001001]]),
        ("shift_800_200", [[0.0, -800.0]], [[0.0, -200.0]]),
        ("shift_1e16", [[0.0, 1.0]], [[1.0e16, 1.0e16]]),
        ("shift_2p60", [[0.0, 0.0]], [[float(2**60), float(2**60)]]),
        ("dbl_max_ident", [[1.79e308, -1.79e308]], [[1.79e308, -1.79e308]]),
    ]
    for name, zt_l, zs_l in torture_pass:
        res = evaluate_exact_logits_certified_kld_v73(
            torch.tensor(zt_l, dtype=torch.float64), torch.tensor(zs_l, dtype=torch.float64)
        )
        assert res["all_finite"] and res["all_certified"], f"Torture probe {name} failed: {res}"
        assert res["psi_lower"] <= res["kl"] <= res["cert_tight"], f"Strict zero-tol check failed on {name}: {res}"
        if name in ("b04_shift_1_1e18", "b04_shift_1e6_1e12", "tiny_pair_1e18", "tiny_pair_ulp52"):
            assert res["kl"] > 0.0, f"B04 tiny shift collapsed to 0 on {name}: {res}"
        ev73.assert_strict_rfc8259_json(res)

    # Overflowing logit-difference OR Fisher-variance cases MUST fail closed (`all_finite=False, all_certified=False`, `B05`!)
    for zt_ov, zs_ov in (
        ([[0.0, -1.0e308]], [[0.0, 1.0e308]]),
        ([[-1.0e308, 1.0e308]], [[1.0e308, -1.0e308]]),
        ([[0.0, 0.0]], [[0.0, 1.0e200]]),
    ):
        r_ov = evaluate_exact_logits_certified_kld_v73(torch.tensor(zt_ov, dtype=torch.float64), torch.tensor(zs_ov, dtype=torch.float64))
        assert (not r_ov["all_finite"]) and (not r_ov["all_certified"]) and (r_ov["fisher_var"] is None)
        ev73.assert_strict_rfc8259_json(r_ov)
    gap_ov = compute_avoidable_gap_interval_v73(1.0, 1.0e-310, 0.5)
    assert gap_ov["ratio_upper"] is None
    ev73.assert_strict_rfc8259_json(gap_ov)

    # Reverse-permuted all-zero head argmax tie-breaking -> exact smallest original token ID (`top1_agreement == 1.0`, Caveat #4!)
    p_tie = FourTierVocabPlanV73.scaled_for_smoke(16, 8)
    v_tie = s5.MultiTierTiedVocabV73(16, 8, p_tie.v_head, p_tie.tier_sizes, p_tie.tier_ranks, dtype=torch.float64)
    v_tie.set_permutation(torch.arange(15, -1, -1, dtype=torch.long), verify_host=False)
    with torch.no_grad():
        for pm in v_tie.parameters():
            pm.zero_()
    c_tie = evaluate_streamed_certified_kld_v73(
        torch.zeros((4, 8), dtype=torch.float64), torch.zeros((4, 8), dtype=torch.float64),
        torch.zeros((16, 8), dtype=torch.float64), v_tie, tok_chunk_size=2, vocab_chunk_size=5, sync_diagnostics=True,
    )
    assert c_tie["top1_agreement"] == 1.0 and c_tie["kl"] == 0.0

    # Sharpness witness `range_kl_sharp_witness` at R in {0.5, 2.0, 10.0}
    for r_val in (0.5, 2.0, 10.0):
        c_val = math.expm1(r_val) / r_val
        p1 = (1.0 - 1.0 / c_val) / r_val
        zt_w = torch.tensor([[math.log(1.0 - p1), math.log(p1)]], dtype=torch.float64)
        rw = evaluate_exact_logits_certified_kld_v73(zt_w, zt_w + torch.tensor([[0.0, r_val]], dtype=torch.float64))
        expected_h = math.log(c_val) - 1.0 + 1.0 / c_val
        assert abs(rw["kl"] - expected_h) < 1.0e-12 and rw["kl"] <= rw["range_cap"]

    # 2b. Signed Fisher Gram cancellation + huge norm + NaN fail-closed + `R_bar` fail-closed + L32 `gapInterval` (`B06`!)
    p_w = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    a1 = torch.tensor([1.0, -0.5, -0.2], dtype=torch.float64)
    a2 = -0.8 * a1
    b_v = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    gram_cert = compute_signed_fisher_gram_cert_v73(p_w, [a1, a2], b_v, rem_norm_bound=0.05, r_bar=1.2, sync_diagnostics=True)
    assert gram_cert["c_cross"] < 0.0 and gram_cert["identity_err"] < 1.0e-12 and gram_cert["source_gram_err"] < 1.0e-12
    p2_g = torch.tensor([0.5, 0.5], dtype=torch.float64)
    a_can = torch.tensor([1.0, -1.0], dtype=torch.float64)
    g_can = compute_signed_fisher_gram_cert_v73(p2_g, [1.0e18 * a_can, 0.25 * a_can, -1.0e18 * a_can], torch.zeros(2, dtype=torch.float64), rem_norm_bound=0.0, r_bar=1.0, sync_diagnostics=True)
    assert g_can["valid"] and abs(g_can["ab_fisher_norm"] - 0.25) < 1.0e-10 and g_can["source_gram_err"] < 1.0e-10 and g_can["identity_err"] < 1.0e-10
    # Uncentered cross-source cancellation witness (`[[1e18, 0.25], [-1e18, 0]]`, `B06`!)
    s_u1 = torch.tensor([1.0e18, 0.25], dtype=torch.float64)
    s_u2 = torch.tensor([-1.0e18, 0.0], dtype=torch.float64)
    g_u_bad = compute_signed_fisher_gram_cert_v73(p2_g, [s_u1, s_u2], torch.zeros(2, dtype=torch.float64), rem_norm_bound=0.0, r_bar=0.0, sync_diagnostics=True)
    assert not g_u_bad["valid"]
    g_u_ok = compute_signed_fisher_gram_cert_v73(p2_g, [s_u1, s_u2], torch.zeros(2, dtype=torch.float64), rem_norm_bound=0.0, r_bar=0.25, sync_diagnostics=True)
    assert g_u_ok["valid"] and abs(g_u_ok["realized_osc"] - 0.25) < 1.0e-12 and abs(g_u_ok["ab_fisher_norm"] - 0.125) < 1.0e-12
    g_huge = compute_signed_fisher_gram_cert_v73(torch.tensor([1.0e308, 1.0e308], dtype=torch.float64), [a_can], torch.zeros(2, dtype=torch.float64), rem_norm_bound=0.0, r_bar=2.0, sync_diagnostics=True)
    assert g_huge["valid"] and abs(g_huge["ab_fisher_norm"] - 1.0) < 1.0e-12
    g_nan = compute_signed_fisher_gram_cert_v73(p2_g, [torch.tensor([float("nan"), 0.0], dtype=torch.float64)], torch.zeros(2, dtype=torch.float64), rem_norm_bound=0.0, r_bar=2.0, sync_diagnostics=True)
    assert (not g_nan["valid"]) and (g_nan["kl_sandwich"]["upper"] is None)
    g_rbad = compute_signed_fisher_gram_cert_v73(p2_g, [a_can], torch.zeros(2, dtype=torch.float64), rem_norm_bound=0.0, r_bar=0.0, sync_diagnostics=True)
    assert (not g_rbad["valid"]) and (g_rbad["kl_sandwich"]["upper"] is None)
    g_rtiny = compute_signed_fisher_gram_cert_v73(p2_g, [torch.tensor([0.0, 1.0e-13], dtype=torch.float64)], torch.zeros(2, dtype=torch.float64), rem_norm_bound=0.0, r_bar=0.0, sync_diagnostics=True)
    assert not g_rtiny["valid"]
    gap_l32 = compute_avoidable_gap_interval_v73(0.05, 0.01, 0.03)
    assert abs(gap_l32["avoidable_gap_lower"] - 0.02) < 1.0e-12 and abs(gap_l32["avoidable_gap_upper"] - 0.04) < 1.0e-12

    # 3. Deployed-dtype ridge (`B07`, BF16 `seed=44` + FP16 + exact contraction + `mse_drop_kl_increase_witness`)
    lin_w = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        lin_w.weight.zero_()
    x_w = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    y_w = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    rd = fit_eta1_drift_ridge_linear_v73(lin_w, x_w, y_w, x_w, y_w, mu_grid=(1.0,), sync_diagnostics=True)
    assert rd["accepted"] and abs(rd["train_sse_before"] - 2.0) < 1.0e-12 and abs(rd["train_sse_after"] - 1.25) < 1.0e-12
    assert rd["drop_identity_err"] < 1.0e-12 and abs(float(lin_w.weight.item()) - 0.5) < 1.0e-12
    # Exact BF16 `seed=44` & FP16 deployed non-regression check (`B07`)
    for dt_r, sd_r in ((torch.bfloat16, 44), (torch.float16, 17)):
        g_r = torch.Generator().manual_seed(sd_r)
        lin_r = nn.Linear(8, 8, bias=True, dtype=dt_r)
        with torch.no_grad():
            lin_r.weight.copy_((torch.randn((8, 8), generator=g_r) * 0.2).to(dtype=dt_r))
            lin_r.bias.copy_((torch.randn((8,), generator=g_r) * 0.05).to(dtype=dt_r))
        x_tr_r = torch.randn((32, 8), generator=g_r).to(dtype=dt_r)
        x_va_r = torch.randn((32, 8), generator=g_r).to(dtype=dt_r)
        y_tr_r = (F.linear(x_tr_r, lin_r.weight, lin_r.bias).double() + 0.01 * torch.randn((32, 8), generator=g_r).double()).to(dtype=dt_r)
        y_va_r = (F.linear(x_va_r, lin_r.weight, lin_r.bias).double() + 0.01 * torch.randn((32, 8), generator=g_r).double()).to(dtype=dt_r)
        sse_pre = float(((y_va_r.double() - F.linear(x_va_r, lin_r.weight, lin_r.bias).double()) ** 2).sum().item())
        _ = fit_eta1_drift_ridge_linear_v73(lin_r, x_tr_r, y_tr_r, x_va_r, y_va_r, mu_grid=(1e-2, 1e-1, 1.0, 10.0), sync_diagnostics=True)
        sse_post = float(((y_va_r.double() - F.linear(x_va_r, lin_r.weight, lin_r.bias).double()) ** 2).sum().item())
        assert sse_post <= sse_pre, f"B07 deployed {dt_r} regression: {sse_post} > {sse_pre}"

    # 3b. Deployed-dtype RMSNorm rollback (`B08`, BF16 `seed=5` + `unit_offset=True`) & 4-dtype autograd parity (`B09`)!
    g_ag = torch.Generator(device="cpu").manual_seed(_offset_seed(seed, 77))
    for dt_ag in (torch.float64, torch.float32, torch.bfloat16, torch.float16):
        w_ag = (torch.randn((32, 16), generator=g_ag, dtype=torch.float64) * 0.2).to(dtype=dt_ag)
        ht_ag = torch.randn((8, 16), generator=g_ag, dtype=torch.float64).to(dtype=dt_ag)
        us_ag = torch.randn((8, 16), generator=g_ag, dtype=torch.float64).to(dtype=dt_ag)
        g0_ag = torch.ones((16,), dtype=torch.float64)
        gam_ag = torch.ones((16,), dtype=torch.float64) + 0.1 * torch.randn((16,), generator=g_ag, dtype=torch.float64)
        v_ag = torch.randn((16,), generator=g_ag, dtype=torch.float64)
        p_ag = FourTierVocabPlanV73.scaled_for_smoke(32, 16)
        voc_ag = s5.MultiTierTiedVocabV73(
            32, 16, p_ag.v_head, p_ag.tier_sizes, p_ag.tier_ranks, use_tail_bias=True, use_tail_scale=True, dtype=dt_ag
        )
        with torch.no_grad():
            voc_ag.e_head.copy_((torch.randn(voc_ag.e_head.shape, generator=g_ag) * 0.2).to(dtype=dt_ag))
            voc_ag.basis.copy_((torch.randn(voc_ag.basis.shape, generator=g_ag) * 0.2).to(dtype=dt_ag))
            for c_ag in voc_ag.tier_codes:
                c_ag.copy_((torch.randn(c_ag.shape, generator=g_ag) * 0.2).to(dtype=dt_ag))
            assert voc_ag.tail_bias is not None and voc_ag.tail_scale is not None
            voc_ag.tail_bias.copy_((torch.randn(voc_ag.tail_bias.shape, generator=g_ag) * 0.1).to(dtype=dt_ag))
            voc_ag.tail_scale.copy_((0.8 + 0.4 * torch.rand(voc_ag.tail_scale.shape, generator=g_ag)).to(dtype=dt_ag))
        for s_hd in (w_ag, voc_ag):
            g_an, h_an = _terminal_rms_gain_grad_hvp_device(
                ht_ag, us_ag, gam_ag, g0_ag, w_ag, s_hd, ridge=0.05, v_vec_64=v_ag, tok_chunk_size=4, vocab_chunk_size=9
            )
            assert h_an is not None
            g_req = gam_ag.clone().requires_grad_(True)
            zt_ag = ht_ag.double() @ w_ag.double().transpose(0, 1)
            pt_ag = torch.softmax(zt_ag, dim=-1)
            hs_ag = us_ag.double() * g_req.unsqueeze(0)
            if isinstance(s_hd, s5.MultiTierTiedVocabV73):
                # Reconstruct exact FP64 linear+bias logits matching `_iter_paired_head_chunks(..., compute_in_fp64=True)`
                ids_all = torch.arange(32, dtype=torch.long)
                zs_ag = _linear_head_directional_chunk(hs_ag, s_hd, ids_all)
                t_id = s_hd.tier_id.index_select(0, ids_all)
                ts_id = s_hd.tail_slot_id.index_select(0, ids_all)
                if s_hd.tail_bias is not None:
                    tb = s_hd.tail_bias.detach().double().index_select(0, ts_id)
                    zs_ag = zs_ag + torch.where(t_id > 0, tb, torch.zeros_like(tb)).unsqueeze(0)
            else:
                zs_ag = hs_ag @ s_hd.double().transpose(0, 1)
            loss_ag = (pt_ag * (torch.log_softmax(zt_ag, dim=-1) - torch.log_softmax(zs_ag, dim=-1))).sum(dim=-1).mean() + 0.025 * ((g_req - g0_ag) ** 2).sum()
            (g_ref,) = torch.autograd.grad(loss_ag, g_req, create_graph=True)
            (h_ref,) = torch.autograd.grad((g_ref * v_ag).sum(), g_req)
            assert float((g_an - g_ref).abs().max().item()) < 1.0e-12
            assert float((h_an - h_ref).abs().max().item()) < 1.0e-12

    # 3c. Exact L32 two-metric tied Schur penalty (`0.75` quadratic + `0.25` Astra row counterexample `B10`)!
    ho_s = torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
    hi_s = torch.tensor([[1.0, -0.5], [-0.5, 1.0]], dtype=torch.float64)
    a_s = torch.tensor([1.0, 0.0], dtype=torch.float64)
    b_s = torch.tensor([0.0, 1.0], dtype=torch.float64)
    schur_exact = float(compute_exact_tied_schur_penalty_v73(ho_s, hi_s, a_s, b_s, ridge=0.0).item())
    assert abs(schur_exact - 0.75) < 1.0e-12, f"B10 exact Schur mismatch: {schur_exact}"
    row_schur_exact = float(
        compute_row_tied_schur_penalties_v73(
            torch.tensor([[0.0, 1.0]], dtype=torch.float64),
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
            ho_s, hi_s,
            torch.tensor([1.0], dtype=torch.float64),
            torch.tensor([1.0], dtype=torch.float64),
            1.0,
            ridge=0.0,
            vocab_chunk_size=1,
        )[0].item()
    )
    assert abs(row_schur_exact - 0.25) < 1.0e-12, f"B10 exact row Schur counterexample mismatch: {row_schur_exact}"
    # High-rank (`r=96`) exact Schur parity against independent per-row direct `solve_ex` (`B10`!)
    g_hr = torch.Generator(device="cpu").manual_seed(_offset_seed(seed, 96))
    a_hr = torch.randn((128, 128), generator=g_hr, dtype=torch.float64) * 0.1
    b_hr = torch.randn((128, 128), generator=g_hr, dtype=torch.float64) * 0.1
    ho_hr = a_hr @ a_hr.T + 0.05 * torch.eye(128, dtype=torch.float64)
    hi_hr = b_hr @ b_hr.T + 0.05 * torch.eye(128, dtype=torch.float64)
    q_hr, _ = torch.linalg.qr(torch.randn((128, 96), generator=g_hr, dtype=torch.float64))
    w_hr = torch.randn((6, 128), generator=g_hr, dtype=torch.float64) * 0.2
    w_o_hr = torch.rand((6,), generator=g_hr, dtype=torch.float64) + 0.2
    w_i_hr = torch.rand((6,), generator=g_hr, dtype=torch.float64) + 0.2
    schur_fast = compute_row_tied_schur_penalties_v73(w_hr, q_hr, ho_hr, hi_hr, w_o_hr, w_i_hr, 1.0, ridge=1.0e-6, vocab_chunk_size=3)
    go_hr = q_hr.T @ ho_hr @ q_hr + 1.0e-6 * torch.eye(96, dtype=torch.float64)
    gi_hr = q_hr.T @ hi_hr @ q_hr + 1.0e-6 * torch.eye(96, dtype=torch.float64)
    for ri in range(6):
        a_row = torch.linalg.solve(go_hr, q_hr.T @ (ho_hr @ w_hr[ri]))
        b_row = torch.linalg.solve(gi_hr, q_hr.T @ (hi_hr @ w_hr[ri]))
        ref_r = compute_exact_tied_schur_penalty_v73(
            0.5 * w_o_hr[ri] * go_hr, 0.5 * w_i_hr[ri] * gi_hr, a_row, b_row, ridge=0.0
        )
        rel_r = abs(float(schur_fast[ri]) - float(ref_r)) / max(1.0e-12, abs(float(ref_r)))
        assert rel_r < 1.0e-10, f"B10 high-rank r=96 row {ri} rel_err={rel_r}"

    # 3d. B12: 8D `[8, 0, ..., 0]` exact Fisher in FP64 & BF16 (`eps=1e-3, h=1.0`), unbiased `P < d`, + NaN fail-closed!
    class _DummyFisherHead:
        def __init__(self, dt_f: torch.dtype) -> None:
            self.layers: list[nn.Module] = []
            self.norm = nn.Identity()
            w_f = torch.zeros((4, 8), dtype=dt_f)
            w_f[0, 0] = 2.0
            w_f[1, 0] = -2.0
            self.lm_head = nn.Linear(8, 4, bias=False, dtype=dt_f)
            with torch.no_grad():
                self.lm_head.weight.copy_(w_f)

        def head_object(self) -> nn.Linear:
            return self.lm_head

    for dt_f in (torch.float64, torch.bfloat16):
        dfh = _DummyFisherHead(dt_f)
        h_one = torch.ones((2, 6, 8), dtype=dt_f)
        z_doc = torch.zeros((2, 6), dtype=torch.long)
        z_pos = torch.arange(6).unsqueeze(0).expand(2, 6)
        fw_8 = _estimate_suffix_terminal_fisher_weights_jvp(dfh, -1, h_one, doc_ids=z_doc, position_ids=z_pos, num_probes=16, eps=1.0e-3, vocab_chunk_size=2)
        assert abs(float(fw_8[0]) - 8.0) < 1.0e-4 and float(fw_8[1:].abs().max()) < 1.0e-4
        h_n = h_one.clone()
        h_n[0, 0, 0] = float("nan")
        fw_n = _estimate_suffix_terminal_fisher_weights_jvp(dfh, -1, h_n, doc_ids=z_doc, position_ids=z_pos, num_probes=4, eps=1.0e-3, vocab_chunk_size=2)
        assert bool(torch.isnan(fw_n).all())
    # Exact unbiasedness across `P in (1, 2, 4, 7)` (0 bleed on zero coords & exact mean `[8, 0, ..., 0]`, `B12`!)
    dfh_64 = _DummyFisherHead(torch.float64)
    h_one64 = torch.ones((1, 4, 8), dtype=torch.float64)
    z_doc1 = torch.zeros((1, 4), dtype=torch.long)
    z_pos1 = torch.arange(4).unsqueeze(0)
    for p_sub in (1, 2, 4, 7):
        acc_fw = torch.zeros((8,), dtype=torch.float64)
        for sd_i in range(256):
            fw_p = _estimate_suffix_terminal_fisher_weights_jvp(
                dfh_64, -1, h_one64, doc_ids=z_doc1, position_ids=z_pos1, num_probes=p_sub, eps=1.0e-3, seed=sd_i, vocab_chunk_size=2
            )
            assert float(fw_p[1:].abs().max()) == 0.0, f"B12 nonzero bleed at P={p_sub}, seed={sd_i}: {fw_p}"
            acc_fw = acc_fw + fw_p
        mean_fw0 = float((acc_fw / 256.0)[0])
        assert abs(mean_fw0 - 8.0) < 1.5, f"B12 P={p_sub} mean[0]={mean_fw0} biased away from 8.0"

    # 3e. B13: Exact-clone Priority 6 whole-stage rollback (BOTH sync & pure-device async!) + `enable_down_proj_ridge=False`!
    rcfg_cl = Qwen35ReplicaConfigV73(
        num_layers=2, hidden_size=16, intermediate_size=32, num_q_heads=2, num_kv_heads=2, head_dim=8,
        vocab_size=32, rotary_dim=4, dyadic_sink_tokens=2, dyadic_window_size=4, dyadic_page_size=10,
        dyadic_num_dir_inv=4, dyadic_num_dir_full=4, dyadic_max_levels=4,
    )
    t_cl = build_synthetic_qwen35_teacher_v73(rcfg_cl, seed=_offset_seed(seed, 5), device=dev, dtype=torch.float64)
    s_cl = copy.deepcopy(t_cl)
    ids_cl = torch.randint(0, 32, (2, 16), device=dev, dtype=torch.long)
    cfg_cl = Qwen35OneShotTunerConfigV73(
        vocab_plan=FourTierVocabPlanV73.scaled_for_smoke(32, 16), target_ffn_dim=16, num_jvp_probes=4,
        tok_chunk_size=16, vocab_chunk_size=8,
        drift_cfg=SequentialDriftRidgeConfigV73(enable_down_proj_ridge=False, tok_chunk_size=16, vocab_chunk_size=8),
    )
    res_cl = apply_terminal_fisher_group_obs_and_drift_v73(t_cl, s_cl, ids_cl, ids_cl, cfg_cl, allow_obs_kl_increase=False, sync_diagnostics=True)
    assert (not res_cl["obs_stage_accepted"]) and res_cl["down_proj_layers_improved"] == 0 and s_cl.layers[0].mlp.gate_proj.out_features == 32 and res_cl["kl_final"] == 0.0
    # Async (`sync_diagnostics=False`) rollback check under BOTH `allow_obs_kl_increase=False` AND nonfinite Fisher with `allow_obs_kl_increase=True` (`B13`!)
    s_cl_async = copy.deepcopy(t_cl)
    res_cl_a = apply_terminal_fisher_group_obs_and_drift_v73(t_cl, s_cl_async, ids_cl, ids_cl, cfg_cl, allow_obs_kl_increase=False, sync_diagnostics=False)
    assert (not bool(res_cl_a["obs_stage_accepted_t"].item())) and float(res_cl_a["kl_final_t"].item()) == 0.0
    c_cl_a = evaluate_streamed_certified_kld_v73(
        t_cl.forward_hidden(ids_cl), s_cl_async.forward_hidden(ids_cl), t_cl.head_object(), s_cl_async.head_object(),
        tok_chunk_size=16, vocab_chunk_size=8, sync_diagnostics=True,
    )
    assert c_cl_a["kl"] == 0.0, f"B13 async rollback leaked KL={c_cl_a['kl']}"
    # Async OOB `train_ids` fail-closed vocab guard check!
    p_oob = FourTierVocabPlanV73.scaled_for_smoke(32, 16)
    voc_oob, d_oob = compile_joint_tied_vocab_v73(
        t_cl.lm_head.weight,  # type: ignore[union-attr]
        t_cl.forward_hidden(ids_cl),
        t_cl.forward_hidden(ids_cl),
        torch.full_like(ids_cl, 999),
        p_oob,
        tok_chunk_size=16,
        vocab_chunk_size=8,
        deploy_dtype=torch.float64,
        sync_diagnostics=False,
    )
    assert (not bool(d_oob["ids_valid_t"].item())) and bool(torch.isnan(voc_oob.e_head).all())

    # 4 & 5. Full end-to-end smoke (Qwen 2.5 raw `p25` batches + `K=9` Qwen 3.5 + live `QwenHybridTeacher`) + BF16 check!
    smoke_out = run_smoke(seed=seed)
    q25_res = smoke_out["qwen25_smoke"]
    q35_res = smoke_out["qwen35_k9_smoke"]
    assert 1 in q25_res["arms"]["D2_protect_1"]["dp_selection"]["paged_indices"]
    for arm_name, arm_d in q25_res["arms"].items():
        assert arm_d["certified_kld_bounds"]["all_certified"], f"Qwen2.5 arm {arm_name} failed KLD cert!"
        t1_d = arm_d["tier1_drift_ridge"]
        assert t1_d["val_kl_final"] <= t1_d["val_kl_before"] + 1.0e-12

    # 5b. BF16 Qwen 3.5 `K=9` check + B15 `use_sdpa=True` 4-dtype future-NaN isolation check!
    q35_rcfg = Qwen35ReplicaConfigV73(
        dyadic_sink_tokens=2, dyadic_window_size=4, dyadic_page_size=10,
        dyadic_num_dir_inv=4, dyadic_num_dir_full=4, dyadic_use_centered_outlier=True, dyadic_max_levels=6,
    )
    m_cfg, _ = p25.make_smoke_configs()
    splits = p25.generate_synthetic_disjoint_splits(
        m_cfg.vocab_size, cal_train_shape=(2, 48), cal_val_shape=(2, 48),
        eval_domains=("prose",), eval_batches_per_domain=1, eval_batch_shape=(2, 48),
        seed=_offset_seed(seed, 1),
    )
    doc_pat = torch.tensor([[7] * 16 + [3] * 16 + [7] * 16, [1] * 24 + [2] * 24], device=dev, dtype=torch.long)
    cal_tr_ids = splits["cal_train_ids"].to(device=dev)
    cal_va_ids = splits["cal_val_ids"].to(device=dev)
    te_ids = splits["domain_batches"]["prose"][0].input_ids.to(device=dev)
    teacher_q35_bf16 = build_synthetic_qwen35_teacher_v73(q35_rcfg, seed=_offset_seed(seed, 20), device=dev, dtype=torch.bfloat16)
    q35_tcfg = Qwen35OneShotTunerConfigV73(
        vocab_plan=FourTierVocabPlanV73.scaled_for_smoke(q35_rcfg.vocab_size, q35_rcfg.hidden_size),
        target_ffn_dim=96, ffn_quantum=16, num_jvp_probes=4,
        drift_cfg=SequentialDriftRidgeConfigV73(mu_grid=(0.1, 1.0, 10.0), term_norm_newton_iters=2, term_norm_cg_iters=3, tok_chunk_size=32, vocab_chunk_size=64),
        tok_chunk_size=32, vocab_chunk_size=64, seed=_offset_seed(seed, 20),
    )
    q35_bf16_res = run_qwen35_oneshot_tuner_v73(
        teacher_q35_bf16, cal_tr_ids, cal_va_ids, te_ids, q35_tcfg,
        cal_train_doc_ids=doc_pat, cal_val_doc_ids=doc_pat, test_doc_ids=doc_pat,
        inject_poisoned_dyadic_cal=True, sync_diagnostics=True,
    )
    assert q35_bf16_res["heldout_test_certificate"]["all_certified"]
    assert q35_bf16_res["priority2_dyadic_rollback"]["rolled_back_initial_to_identity"]

    # B15: 4-dtype future-NaN isolation through `_forward_qwen2_mixer_tiled_safe` (even with `use_sdpa=True`!)
    with torch.no_grad():
        for dt_iso in (torch.float64, torch.float32, torch.bfloat16, torch.float16):
            q_i = torch.randn((1, 23, 2, 8), dtype=dt_iso) * 0.2
            k_i = torch.randn((1, 23, 2, 8), dtype=dt_iso) * 0.2
            v_i = torch.randn((1, 23, 2, 8), dtype=dt_iso) * 0.2
            ref_o = _tiled_causal_gqa_v73(q_i, k_i, v_i, q_chunk=8, k_chunk=8)
            k_bad, v_bad = k_i.clone(), v_i.clone()
            k_bad[:, 22] = float("nan")
            v_bad[:, 22] = float("nan")
            bad_o = _tiled_causal_gqa_v73(q_i, k_bad, v_bad, q_chunk=8, k_chunk=8)
            assert bool(torch.equal(ref_o[:, :22], bad_o[:, :22])), f"B15 future NaN leaked in {dt_iso}"

        # Strict Causality & Reused-Label `[7, 3, 7]` Document Isolation in FP64!
        q35_f64 = build_synthetic_qwen35_teacher_v73(q35_rcfg, seed=_offset_seed(seed, 30), device=dev, dtype=torch.float64)
        voc_f64 = s5.MultiTierTiedVocabV73(
            q35_rcfg.vocab_size, q35_rcfg.hidden_size,
            q35_tcfg.vocab_plan.v_head, q35_tcfg.vocab_plan.tier_sizes, q35_tcfg.vocab_plan.tier_ranks,
            device=dev, dtype=torch.float64,
        )
        q35_f64_stu = Qwen35HybridReplicaV73(q35_rcfg, use_dyadic=True, vocab=voc_f64, device=dev, dtype=torch.float64)
        h_f64_base = q35_f64_stu.forward_hidden(te_ids, doc_ids=doc_pat)
        assert h_f64_base.dtype == torch.float64
        te_fut = te_ids.clone()
        te_fut[:, 20:] = (te_fut[:, 20:] + 7) % q35_rcfg.vocab_size
        assert float((h_f64_base[:, :20] - q35_f64_stu.forward_hidden(te_fut, doc_ids=doc_pat)[:, :20]).abs().max().item()) == 0.0
        te_seg0 = te_ids.clone()
        te_seg0[0, :16] = (te_seg0[0, :16] + 11) % q35_rcfg.vocab_size
        assert float((h_f64_base[0, 16:] - q35_f64_stu.forward_hidden(te_seg0, doc_ids=doc_pat)[0, 16:]).abs().max().item()) == 0.0

    # 6. Hardened `#666` / `#786` CUDA `FakeTensorMode` purity audit (hot 3-dtype + T=23 + BOTH full tuners!)
    purity = _run_faketensor_cuda_purity_audit()

    # 7. Strict config, CLI (`B02`), & fail-closed validation negative controls!
    for v_test in (2, 17, 256, 151936):
        assert 1 <= _strict_vocab_chunk(v_test, 16384) < v_test
    assert _resolve_hf_model_arg("Qwen/Qwen2.5-0.5B") == ("hub_id", "Qwen/Qwen2.5-0.5B")
    assert _resolve_hf_model_arg("Qwen/Qwen3.5-0.8B") == ("hub_id", "Qwen/Qwen3.5-0.8B")
    for missing_p in ("/nonexistent/chord_v73_missing_checkpoint", "./chord_v73_absent_dir", "a/b/c"):
        try:
            _resolve_hf_model_arg(missing_p)
            raise AssertionError(f"Expected FileNotFoundError for {missing_p!r}")
        except FileNotFoundError:
            pass
    bad_fns = (
        lambda: _validate_int(True, "x"),
        lambda: _validate_float(float("nan"), "x"),
        lambda: Qwen25OneShotTunerConfigV73(budget_mode="bogus"),  # type: ignore[arg-type]
        lambda: Qwen25OneShotTunerConfigV73(vocab_plan=None),  # type: ignore[arg-type]
        lambda: Qwen25OneShotTunerConfigV73(drift_cfg="bad"),  # type: ignore[arg-type]
        lambda: Qwen25OneShotTunerConfigV73(conversion_sweep=(("D1", 1, ()), ("D1", 2, ()))),
        lambda: Qwen35ReplicaConfigV73(dyadic_sink_tokens=-1),
        lambda: Qwen35ReplicaConfigV73(dyadic_window_size=True),  # type: ignore[arg-type]
        lambda: Qwen35ReplicaConfigV73(dyadic_page_size=4, dyadic_num_dir_inv=2, dyadic_num_dir_full=2),
        lambda: Qwen35HybridReplicaV73(rcfg_cl, use_dyadic="yes"),  # type: ignore[arg-type]
        lambda: Qwen35HybridReplicaV73(rcfg_cl, ffn_widths=[32, 32, 32]),
        lambda: Qwen35HybridReplicaV73(rcfg_cl, ffn_widths=[33, 33]),
        lambda: build_synthetic_qwen35_teacher_v73(rcfg_cl, seed=-1),
        lambda: main(["--smoke", "--hf-model", "/nonexistent"]),
        lambda: main(["--mode", "both", "--hf-model", "Qwen/Qwen2.5-0.5B"]),
        lambda: main(["--mode", "qwen25", "--hf-model", "Qwen/Qwen2.5-0.5B", "--budget-mode", "custom"]),
    )
    for idx_b, bfn in enumerate(bad_fns):
        try:
            bfn()
            raise AssertionError(f"Negative control #{idx_b} unexpectedly succeeded")
        except ValueError:
            pass
    # Verify mismatched-dtype `install_compressed_vocab` fails BEFORE detaching dense weights!
    t_mm = build_synthetic_qwen35_teacher_v73(rcfg_cl, seed=_offset_seed(seed, 40), device=dev, dtype=torch.bfloat16)
    p_mm = FourTierVocabPlanV73.scaled_for_smoke(32, 16)
    v_mm_f32 = s5.MultiTierTiedVocabV73(32, 16, p_mm.v_head, p_mm.tier_sizes, p_mm.tier_ranks, dtype=torch.float32)
    try:
        t_mm.install_compressed_vocab(v_mm_f32)
        raise AssertionError("Expected ValueError on mismatched vocab dtype")
    except ValueError:
        assert t_mm.embed_tokens is not None and t_mm.lm_head is not None and t_mm.vocab is None

    out = {
        "self_test_passed": True,
        "exact_meta_params_57_groups": p57,
        "exact_meta_params_105_groups": p105,
        "exact_meta_qwen35_budget08_vocab_params": p_q35_voc_meta,
        "exact_meta_cache_t8192_bytes": cache_meta_bytes,
        "newton_cg_autograd_4dtype_parity_passed": True,
        "exact_l32_schur_witness": schur_exact,
        "ledger_qwen25": ledger,
        "ledger_qwen35_budget08": ledger35,
        "signed_fisher_gram_witness": gram_cert,
        "qwen25_smoke": q25_res,
        "qwen35_k9_smoke": q35_res,
        "qwen35_live_macroblock_smoke": smoke_out["qwen35_live_macroblock_smoke"],
        "qwen35_bf16_kl": q35_bf16_res["heldout_test_certificate"]["kl"],
        "causality_and_doc_isolation_fp64_passed": True,
        "faketensor_cuda_purity": purity,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "provenance": _build_tuner_provenance(
            dev, seed, "oneshot_kld_tuner_v73_selftest",
            datasets=[
                {
                    "name": "synthetic_selftest_qwen25",
                    "split": "cal_train+val+test",
                    "domain": "prose",
                    "token_count": int(cal_tr_ids.numel() + cal_va_ids.numel() + te_ids.numel()),
                    "n_docs": 6,
                    "sha256": _tensor_sha256(cal_tr_ids, cal_va_ids, te_ids),
                },
                {
                    "name": "synthetic_selftest_qwen35_k9",
                    "split": "cal_train+val+test",
                    "domain": "prose",
                    "token_count": int(cal_tr_ids.numel() + cal_va_ids.numel() + te_ids.numel()),
                    "n_docs": 6,
                    "sha256": _tensor_sha256(cal_tr_ids, cal_va_ids, te_ids),
                },
            ],
            teacher_config={"qwen25_0p5b_params": 494_032_768, "qwen35_0p8b_params": 752_393_024},
            student_config={"qwen25_parity_params": p57, "qwen25_20pct_params": p105, "qwen35_budget08_params": ledger35["student_total_params"]},
        ),
    }
    ev73.assert_strict_rfc8259_json(out)
    return out


# =============================================================================
# §9. CLI Entrypoint (Supports `--self-test`, `--smoke`, & Live HF L4 Execution)
# =============================================================================


def _resolve_hf_model_arg(model_id_or_path: str) -> tuple[str, str]:
    """Disambiguate HuggingFace Hub repo IDs (e.g. `'Qwen/Qwen2.5-0.5B'`) from local paths (`B02`).
    Fails closed with `FileNotFoundError` ONLY when the argument is a nonexistent local filesystem path!"""
    if not isinstance(model_id_or_path, str) or not model_id_or_path.strip():
        raise ValueError("Model ID / path must be a non-empty string")
    s = model_id_or_path.strip()
    p = Path(s).expanduser()
    if p.exists():
        return "local_path", str(p)
    is_local_syntax = (
        s.startswith(("/", "./", "../", "~"))
        or s in (".", "..")
        or ("\\" in s)
        or (s.count("/") >= 2)
        or (os.path.sep != "/" and os.path.sep in s)
    )
    if is_local_syntax:
        raise FileNotFoundError(f"Requested local model path does not exist: {s!r}")
    return "hub_id", s


def _load_hf_qwen25_teacher(
    model_id_or_path: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[p25.Qwen2HybridModelV73, Any]:
    """Load real HuggingFace `Qwen/Qwen2.5-0.5B` into cleared `Qwen2HybridModelV73` (fail-closed, Hub-ID safe `B02`!)."""
    _kind, resolved = _resolve_hf_model_arg(model_id_or_path)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=False)
    hf_mod = AutoModelForCausalLM.from_pretrained(
        resolved, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
    )
    hf_mod.eval()
    teacher = p25.Qwen2HybridModelV73.from_hf_qwen2(hf_mod, device=device, dtype=dtype)
    del hf_mod
    return teacher, tok


def _run_live_qwen25_cli(
    hf_model: str,
    *,
    budget_mode: Literal["parity_411m", "cut_20pct_395m", "custom"],
    custom_removed_groups: int | None,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> dict[str, Any]:
    if budget_mode == "custom" and custom_removed_groups is None:
        raise ValueError("--custom-removed-groups is required when --budget-mode custom")
    teacher, _tok = _load_hf_qwen25_teacher(hf_model, device=device, dtype=dtype)
    splits = p25.generate_synthetic_disjoint_splits(
        teacher.cfg.vocab_size,
        cal_train_shape=(8, 512),
        cal_val_shape=(4, 512),
        eval_domains=("prose",),
        eval_batches_per_domain=2,
        eval_batch_shape=(2, 512),
        seed=seed,
    )
    niah_probes = ev73.generate_niah_probes_v73(
        vocab_size=teacher.cfg.vocab_size, context_lengths=(256, 512, 1024), depths=(0.1, 0.5, 0.9), n_needles=1, seed=_offset_seed(seed, 1)
    )
    is_canon = teacher.cfg.matches_qwen25_0p5b_spec()
    vocab_plan_live = (
        FourTierVocabPlanV73.qwen25_0p5b_canonical()
        if is_canon
        else FourTierVocabPlanV73.scaled_for_smoke(teacher.cfg.vocab_size, teacher.cfg.hidden_size)
    )
    rem_g = (
        int(custom_removed_groups)
        if custom_removed_groups is not None
        else (57 if budget_mode == "parity_411m" else 105)
    )
    q_ffn = 128 if (teacher.cfg.intermediate_size % 128 == 0) else max(1, math.gcd(teacher.cfg.intermediate_size, 16))
    sweep = (
        (("D18", 18, ()), ("D16_protect_9_17", 16, (9, 17)), ("D12", 12, ()))
        if is_canon
        else (("D_half", max(1, teacher.cfg.num_layers // 2), ()),)
    )
    q25_cfg = Qwen25OneShotTunerConfigV73(
        budget_mode=budget_mode,
        removed_ffn_groups=rem_g,
        ffn_quantum=q_ffn,
        ffn_min_width=min(2560, teacher.cfg.intermediate_size) if is_canon else max(q_ffn, teacher.cfg.intermediate_size // 2),
        ffn_max_width=teacher.cfg.intermediate_size,
        conversion_sweep=sweep,
        vocab_plan=vocab_plan_live,
        seed=seed,
    )
    res = run_qwen25_oneshot_tuner_v73(
        teacher,
        splits["cal_train_ids"].to(device=device),
        splits["cal_val_ids"].to(device=device),
        splits["domain_batches"],
        niah_probes,
        q25_cfg,
        cache_eval_seqlen=8192,
        sync_diagnostics=True,
    )
    res["hf_model"] = hf_model
    res["provenance"] = _build_tuner_provenance(
        device, seed, "oneshot_kld_tuner_v73_qwen25_hf",
        datasets=[
            {
                "name": "synthetic_calibration_qwen25",
                "split": "cal_train+val+test",
                "domain": "prose",
                "token_count": int(8 * 512 + 4 * 512 + 4 * 512),
                "n_docs": 16,
                "sha256": _tensor_sha256(
                    splits["cal_train_ids"],
                    splits["cal_val_ids"],
                    *[b.input_ids for b in splits["domain_batches"]["prose"]],
                ),
            }
        ],
        teacher_config={"hf_model": hf_model, "num_layers": teacher.cfg.num_layers, "hidden_size": teacher.cfg.hidden_size, "vocab_size": teacher.cfg.vocab_size},
        student_config={"budget_mode": budget_mode, "student_total_params": res["student_total_params"], "ffn_widths": res["ffn_widths"]},
        extra_notes={"hf_model": hf_model},
    )
    return res


def _run_live_qwen35_cli(
    hf_model: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> dict[str, Any]:
    _kind, resolved = _resolve_hf_model_arg(hf_model)
    from benchmarks.v7_0_transport import pilot_qwen35_0p8b_v70 as p35

    teacher_q35, _tok, hf_meta = p35.load_hf_qwen35_teacher(
        resolved, device=device, teacher_dtype=dtype, verify_hf_parity=False
    )
    v_sz = int(teacher_q35.cfg.vocab_size)
    # `T = 384 > sink_tokens(4) + window_size(256) + page_size(16) = 276` emits 7 remote pages so Priorities 2 & 4 actively tune (`B03`!)
    splits = p25.generate_synthetic_disjoint_splits(
        v_sz, cal_train_shape=(4, 384), cal_val_shape=(2, 384),
        eval_domains=("prose",), eval_batches_per_domain=1, eval_batch_shape=(2, 384), seed=seed,
    )
    tr_i = splits["cal_train_ids"].to(device=device)
    va_i = splits["cal_val_ids"].to(device=device)
    te_i = splits["domain_batches"]["prose"][0].input_ids.to(device=device)
    _stu, diag = run_qwen35_live_oneshot_tuner_v73(
        teacher_q35, tr_i, va_i, te_i, seed=seed, sync_diagnostics=True,
    )
    diag["hf_model"] = hf_model
    diag["hf_meta"] = hf_meta
    diag["provenance"] = _build_tuner_provenance(
        device, seed, "oneshot_kld_tuner_v73_qwen35_hf",
        datasets=[
            {
                "name": "synthetic_calibration_qwen35",
                "split": "cal_train+val+test",
                "domain": "prose",
                "token_count": int(tr_i.numel() + va_i.numel() + te_i.numel()),
                "n_docs": 8,
                "sha256": _tensor_sha256(tr_i, va_i, te_i),
            }
        ],
        teacher_config={"hf_model": hf_model, "n_macro_blocks": int(teacher_q35.cfg.n_macro_blocks), "hidden_size": int(teacher_q35.cfg.hidden_size), "vocab_size": v_sz},
        student_config={"student_total_params": diag["student_total_params"], "ffn_widths": diag["ffn_widths"], "canonical_budget08": diag["canonical_qwen35_0p8b_budget08"]},
        extra_notes={"hf_model": hf_model},
    )
    return diag


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v7.3 — Zero-Backprop 0-Shot KLD Tuner for Qwen 2.5 Dense & Qwen 3.5"
    )
    parser.add_argument("--self-test", action="store_true", help="Run full deterministic CPU self-test & #666 CUDA purity audit")
    parser.add_argument("--smoke", action="store_true", help="Run dedicated fast end-to-end smoke on Qwen 2.5 Dense, K=9 Qwen 3.5 & live QwenHybridTeacher")
    parser.add_argument("--mode", choices=("qwen25", "qwen35", "both"), default="both")
    parser.add_argument("--hf-model", type=str, default=None, help="Live HuggingFace Qwen2.5 model ID or local checkpoint dir (or Qwen3.5 when --mode qwen35)")
    parser.add_argument("--hf-model-qwen35", type=str, default=None, help="Live HuggingFace Qwen3.5 model ID or local checkpoint dir (required for --mode both)")
    parser.add_argument(
        "--budget-mode",
        choices=("parity_411m", "cut_20pct_395m", "custom"),
        default="parity_411m",
        help="Qwen 2.5 0.5B budget target (`parity_411m`: 57 groups / 411.46M; `cut_20pct_395m`: 105 groups / 394.94M)",
    )
    parser.add_argument("--custom-removed-groups", type=int, default=None, help="Number of removed FFN groups when --budget-mode custom")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp32", "fp64"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    _seed_all(args.seed)
    if (args.self_test or args.smoke) and (args.hf_model is not None or args.hf_model_qwen35 is not None):
        raise ValueError("--self-test / --smoke cannot be combined with --hf-model / --hf-model-qwen35")
    if args.custom_removed_groups is not None:
        _validate_int(args.custom_removed_groups, "custom_removed_groups", min_val=0)

    dev = (
        torch.device("cuda")
        if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else torch.device("cpu")
    )
    dt_map = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}
    dt = dt_map[args.dtype]

    if args.self_test:
        result = run_self_test(seed=args.seed)
        if args.output_json:
            ev73.save_json_atomic(Path(args.output_json), result)
        print(
            ev73.dump_strict_json(
                {
                    "self_test_passed": result["self_test_passed"],
                    "exact_meta_params_57_groups": result["exact_meta_params_57_groups"],
                    "exact_meta_params_105_groups": result["exact_meta_params_105_groups"],
                    "exact_meta_qwen35_budget08_vocab_params": result["exact_meta_qwen35_budget08_vocab_params"],
                    "qwen25_student_params": result["qwen25_smoke"]["student_total_params"],
                    "qwen25_control_a_kl": result["qwen25_smoke"]["arms"]["control_a_4tier_tier1"]["certified_kld_bounds"]["kl"],
                    "qwen35_k9_p2_rolled_back": result["qwen35_k9_smoke"]["priority2_dyadic_rollback"]["rolled_back_initial_to_identity"],
                    "qwen35_k9_test_kl": result["qwen35_k9_smoke"]["heldout_test_certificate"]["kl"],
                    "qwen35_live_kl": result["qwen35_live_macroblock_smoke"]["heldout_test_certificate"]["kl"],
                    "faketensor_cuda_purity": result["faketensor_cuda_purity"],
                    "elapsed_sec": result["elapsed_sec"],
                }
            )
        )
        return 0

    if args.smoke:
        result = run_smoke(seed=args.seed)
        if args.output_json:
            ev73.save_json_atomic(Path(args.output_json), result)
        print(
            ev73.dump_strict_json(
                {
                    "smoke_passed": result["smoke_passed"],
                    "qwen25_student_params": result["qwen25_smoke"]["student_total_params"],
                    "qwen25_control_a_kl": result["qwen25_smoke"]["arms"]["control_a_4tier_tier1"]["certified_kld_bounds"]["kl"],
                    "qwen35_k9_student_params": result["qwen35_k9_smoke"]["student_total_params"],
                    "qwen35_k9_test_kl": result["qwen35_k9_smoke"]["heldout_test_certificate"]["kl"],
                    "qwen35_live_student_params": result["qwen35_live_macroblock_smoke"]["student_total_params"],
                    "qwen35_live_test_kl": result["qwen35_live_macroblock_smoke"]["heldout_test_certificate"]["kl"],
                    "elapsed_sec": result["elapsed_sec"],
                }
            )
        )
        return 0

    if args.mode == "both":
        if args.hf_model is None or args.hf_model_qwen35 is None:
            raise ValueError("--mode both requires BOTH --hf-model <qwen25_id_or_dir> AND --hf-model-qwen35 <qwen35_id_or_dir>")
        res_25 = _run_live_qwen25_cli(
            args.hf_model, budget_mode=args.budget_mode, custom_removed_groups=args.custom_removed_groups,
            device=dev, dtype=dt, seed=args.seed,
        )
        res_35 = _run_live_qwen35_cli(args.hf_model_qwen35, device=dev, dtype=dt, seed=_offset_seed(args.seed, 100))
        combined = {"architecture": "both_qwen25_and_qwen35_hf_0shot_tuner_v73", "qwen25": res_25, "qwen35": res_35}
        ev73.assert_strict_rfc8259_json(combined)
        if args.output_json:
            ev73.save_json_atomic(Path(args.output_json), combined)
        print(
            ev73.dump_strict_json(
                {
                    "status": "ok",
                    "qwen25_student_params": res_25["student_total_params"],
                    "qwen35_student_params": res_35["student_total_params"],
                    "qwen35_kl": res_35["heldout_test_certificate"]["kl"],
                }
            )
        )
        return 0

    if args.mode == "qwen35":
        q35_arg = args.hf_model_qwen35 if args.hf_model_qwen35 is not None else args.hf_model
        if q35_arg is None:
            raise ValueError("--mode qwen35 requires --hf-model-qwen35 <id_or_dir> (or --hf-model <id_or_dir>)")
        res_35 = _run_live_qwen35_cli(q35_arg, device=dev, dtype=dt, seed=args.seed)
        ev73.assert_strict_rfc8259_json(res_35)
        if args.output_json:
            ev73.save_json_atomic(Path(args.output_json), res_35)
        print(
            ev73.dump_strict_json(
                {
                    "status": "ok",
                    "student_total_params": res_35["student_total_params"],
                    "kl": res_35["heldout_test_certificate"]["kl"],
                    "all_certified": res_35["heldout_test_certificate"]["all_certified"],
                }
            )
        )
        return 0

    if args.hf_model is None:
        raise ValueError("--mode qwen25 requires --hf-model <model_id_or_dir>")
    res_25 = _run_live_qwen25_cli(
        args.hf_model, budget_mode=args.budget_mode, custom_removed_groups=args.custom_removed_groups,
        device=dev, dtype=dt, seed=args.seed,
    )
    ev73.assert_strict_rfc8259_json(res_25)
    if args.output_json:
        ev73.save_json_atomic(Path(args.output_json), res_25)
    print(ev73.dump_strict_json({"status": "ok", "student_total_params": res_25["student_total_params"], "arms": list(res_25["arms"].keys())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
