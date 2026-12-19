# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Unified Cross-Architecture Representation Alignment & Protected Zero-Backprop
Skill Porting Pipeline (operationalizing Lean Module #37 `Chord.V73.UnifiedRep`).

Implements Astra 6.3 (`xhigh`) §5's 4-step GPU-native, zero-backpropagation skill isolation
and protected cross-architecture skill-porting algorithm across arbitrary source Architecture A
and target Architecture B (including distinct architectures such as Hybrid GatedDeltaNet
Qwen3.5 <-> Dense All-Attention Qwen2.5, distinct hidden widths `d_A != d_B`, and distinct
vocabularies `V_A != V_B` bridged via `UR12` `partitionKLChain`):

  Step 1. Chunked `< V` Dual-Distribution Event & Fisher Sketch (`D_skill` vs `D_base`,
          strictly zero `[M, V]` native-vocab allocations for every supported `1 <= K_ev <= V - 2`,
          shift-preserving two-pass remainder cell `logsumexp_{v not in E}`).
  Step 2. Cross-Architecture Anchor-Probe Feature Alignment (ridge pullback `U = W^T D`,
          direct target ridge, and exact rectangular/square Jacobi polar `orthogonal_procrustes`).
  Step 3. Generalized-Rayleigh Skill Isolation (`UR15` `whitenedRayleigh`, `UR16` `kyFanIsolation`),
          Strict vs Approximate `ker(B)` Protected Projection (`UR17`/`UR18`/`UR25`/`UR29`),
          Verified SPD Hard-Skill Schur Complement (`UR19` `hardSkillSchur`), and Canonical Sorted
          Base-Budgeted Pareto `lambda`-Sweep (`UR20`/`UR21`/`UR22`), targeting either a
          frozen-backbone terminal low-rank adapter (`SkillPortAdapterV73`) or an atomic deployed
          FFN down-projection carrier (`graft_into_ffn_down_v73`).
  Step 4. Deployed-Precision Dual Verification & Device-Native Rollback (`UR09` `unifiedFisherCap`,
          `UR24` `weightedSkillCertificate`, zero-corruption NaN-safe rollback, direct achieved
          skill-drop check), plus all four individually scoped Module #37 Portability Obstruction
          Lower Bounds (`UR23`/`UR26` `bounded_affine_carrier_ball`, `UR27`
          `rank_bounded_observable`, `UR28` `fixed_state_partition`, and `finite_menu`).

GPU-Purity Contract (`#666` / `#786`):
  - Every non-trivial numerical calculation runs natively on the active tensor device (`cuda`
    when available; verified via parameterized 4-dtype `FakeTensorMode(device="cuda:0")` across
    chunked extraction, full-vocab streaming, all 3 alignment modes, Schur, FFN graft, and
    tiled causal miniature models with zero `cpu_out`, zero `h2d`, zero cross-GPU/wrong-device
    factories, zero `mixed_dev`, zero `aten::nonzero`, zero `bool_index`, zero
    `aten::_local_scalar_dense`, zero `aten::_linalg_check_errors`, zero
    `linalg_svd`/`linalg_qr`/`geqrf`/`eigh`/`_linalg_eigh`, zero `.numpy()`, zero quadratic
    `[B, H, T, T]` attention allocations, and zero `[M, V]`/`[V, M]` native-vocab allocations).
  - Pure CPU operations are strictly limited to static configuration/five-lane integer ledger
    arithmetic (`UR01`), CLI/tokenizer prompt orchestration, final post-pipeline export of the
    compact 1D summary tensor into strict RFC-8259 JSON via `eval_suite_v73`, and CPU-only
    self-test/smoke execution when CUDA is unavailable.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_suite_v73 as ev73  # noqa: E402


# =============================================================================
# 0. Constants, Strict Fail-Closed Validation & Five-Lane Exact Integer Ledger
# =============================================================================

UNIFIED_SKILL_PORT_SCHEMA_V73 = "chord.v7_3.unified_skill_porting.v2"

_MAX_VALID_SEED = (1 << 63) - 1
_FP64_EPS = 2.220446049250313e-16

VALID_ALIGNMENT_MODES = ("ridge_pullback", "direct_target", "orthogonal_procrustes")
_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _check_int(
    val: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int (not bool/float), got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} must be <= {max_val}")
    return int(val)


def _check_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a finite real number, got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f!r}")
    if min_val is not None:
        if strict_min and f <= min_val:
            raise ValueError(f"{name}={f} must be > {min_val}")
        if (not strict_min) and f < min_val:
            raise ValueError(f"{name}={f} must be >= {min_val}")
    return f


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}: {val!r}")
    return val


def _validate_model_locator(model_id: str, name: str) -> str:
    """Validate HF model ID or local filesystem path BEFORE loading any weights (B21)."""
    if not isinstance(model_id, str) or len(model_id.strip()) == 0:
        raise ValueError(f"{name} must be a non-empty model identifier or local path")
    s = model_id.strip()
    looks_local = (
        s.startswith("/")
        or s.startswith("./")
        or s.startswith("../")
        or s.startswith("~")
        or Path(s).exists()
    )
    if looks_local:
        p = Path(s).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"{name} local path does not exist: {s!r}")
    return s


def _effective_vocab_chunk(vocab_size: int, requested_chunk: int) -> int:
    """Enforce `#786`: NEVER materialize a full `[M, V]` logit tile for any `V > 1`."""
    _check_int(vocab_size, "vocab_size", min_val=1)
    _check_int(requested_chunk, "requested_chunk", min_val=1)
    if vocab_size <= 1:
        return 1
    return min(requested_chunk, max(1, vocab_size // 2))


def _validate_event_ids_device(
    event_token_ids: torch.Tensor,
    *,
    vocab_size: Optional[int] = None,
    require_strictly_lt_v_minus_1: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shared fail-closed event-ID validator across extractor, streamer, adapter, and pipeline
    (B06 & B07): enforces 1D integer tensor, `O(K log K)` sort-based distinctness (ZERO `[K, K]`
    allocation!), nonnegativity, and upper bound `< vocab_size` purely on device (ZERO `.item()`!)."""
    if not isinstance(event_token_ids, torch.Tensor):
        raise TypeError(f"event_token_ids must be a torch.Tensor, got {type(event_token_ids).__name__}")
    if event_token_ids.ndim != 1 or event_token_ids.dtype not in _INT_DTYPES:
        raise ValueError(
            f"event_token_ids must be a 1D integer tensor, got shape={tuple(event_token_ids.shape)}, dtype={event_token_ids.dtype}"
        )
    k_ev = int(event_token_ids.shape[0])
    if k_ev < 1:
        raise ValueError(f"event_token_ids must be non-empty, got length {k_ev}")
    if vocab_size is not None:
        _check_int(vocab_size, "vocab_size", min_val=2)
        if require_strictly_lt_v_minus_1:
            if vocab_size < 3 or k_ev > vocab_size - 2:
                raise ValueError(
                    f"Chunked event extraction requires vocab_size >= 3 and 1 <= K_ev <= vocab_size - 2 "
                    f"(strictly < [M, V] output width), got K_ev={k_ev}, vocab_size={vocab_size}"
                )
        elif k_ev >= vocab_size:
            raise ValueError(f"event_token_ids count ({k_ev}) must be < vocab_size ({vocab_size})")

    ids = event_token_ids.to(dtype=torch.int64)
    in_bounds = ids >= 0
    if vocab_size is not None:
        in_bounds = in_bounds & (ids < vocab_size)
    all_ib = in_bounds.all()
    if k_ev > 1:
        sorted_ids, _ = torch.sort(ids)
        all_dist = (sorted_ids[1:] != sorted_ids[:-1]).all()
    else:
        all_dist = torch.ones((), device=ids.device, dtype=torch.bool)
    ids_ok = all_ib & all_dist
    safe_ids = torch.where(in_bounds, ids, torch.zeros_like(ids))
    return safe_ids, ids_ok


def _four_tier_vocab_params_int(
    h_sz: int, d: int, t1: int, t2: int, t3: int, t4: int, r1: int, r2: int, r3: int, r4: int
) -> int:
    return (
        h_sz * d
        + d * r1
        + (t1 * r1 + t2 * r2 + t3 * r3 + t4 * r4)
        + 2 * (t1 + t2 + t3 + t4)
        + d
    )


def _qwen25_dense_params_int(v: int, d: int, layers: int, q: int, g: int, ffn: int, copies: int) -> int:
    k = g * (d // q)
    return copies * v * d + layers * (2 * d * (d + k) + d + 2 * k) + 3 * layers * d * ffn + (2 * layers + 1) * d


def _dyadic_depth_int(m: int) -> int:
    q = m // 16
    return 1 if q == 0 else q.bit_length()


def _dyadic_slots_int(d: int, n: int) -> int:
    total = 0
    cur = n
    for _ in range(d):
        total += cur
        cur //= 2
    return total


def _ds41_four_bank_memory_int(t_len: int, node_bytes: int) -> int:
    def _mem(t_i: int) -> int:
        return t_i * 288 + _dyadic_slots_int(_dyadic_depth_int(t_i), t_i // 16) * node_bytes

    return 3 * _mem(t_len // 2) + _mem(t_len)


def compute_five_lane_unification_ledger() -> Dict[str, Any]:
    """Exact five-lane integer ledger matching Lean Module #37 `UR01` (`fiveLaneLedger`)
    plus the Monograph §5.11 exact L4 VRAM tensor byte budget for Qwen3.5-0.8B -> Qwen2.5-0.5B."""
    v4a = _four_tier_vocab_params_int(32768, 2560, 26944, 40416, 67360, 80832, 1600, 1120, 880, 720)
    q35_08 = 233872192 + 3072 * 86016 + 248320 * 1024
    q35_4b_cand4a = 4205751296 - 248320 * 2560 - 509 * (3 * 2560 * 128) + v4a

    q25_05 = _qwen25_dense_params_int(151936, 896, 24, 14, 2, 4864, 1)
    q25_15 = _qwen25_dense_params_int(151936, 1536, 28, 12, 2, 8960, 1)
    q25_3b = _qwen25_dense_params_int(151936, 2048, 36, 16, 2, 11008, 1)
    q25_7b = _qwen25_dense_params_int(152064, 3584, 28, 28, 4, 18944, 2)

    engram_exact = (384006168 + 384016682) * 256
    ds41_four_bank_1m = _ds41_four_bank_memory_int(1048576, 384)

    l4_bf16_weights = 2 * (q35_08 + q25_05)
    l4_anchors = 2 * 1024 * (1024 + 896)
    l4_events = 2 * 1024 * 11 * 8
    l4_rank4_adapter_params = 896 * 4 + 4 * 10

    return {
        "qwen35_0p8b_params": q35_08,
        "qwen35_4b_cand4a_params": q35_4b_cand4a,
        "qwen25_0p5b_params": q25_05,
        "qwen25_1p5b_params": q25_15,
        "qwen25_3b_params": q25_3b,
        "qwen25_7b_params": q25_7b,
        "nemochonk_main_text_total_params": 95192439007,
        "nemochonk_main_text_active_params": 6759733471,
        "deepseek_v41_nominal_total_B": 552 + 196,
        "deepseek_v41_engram_scalar_params": engram_exact,
        "deepseek_v41_four_bank_1M_bytes": ds41_four_bank_1m,
        "qwen38_flash_next_total_params": 179999981424,
        "qwen38_flash_next_active_params": 6671300480,
        "l4_q35_to_q25_bf16_weights_bytes": l4_bf16_weights,
        "l4_q35_to_q25_anchors_bytes": l4_anchors,
        "l4_q35_to_q25_event_logits_bytes": l4_events,
        "l4_q35_to_q25_principal_total_bytes": l4_bf16_weights + l4_anchors + l4_events,
        "l4_rank4_adapter_params": l4_rank4_adapter_params,
        "l4_rank4_adapter_bf16_bytes": 2 * l4_rank4_adapter_params,
    }


@dataclass(frozen=True)
class SkillPortConfigV73:
    """Configuration for Module #37 zero-backprop cross-architecture skill porting."""

    carrier_rank: int = 4
    subspace_dim: int = 8
    alignment_mode: str = "ridge_pullback"
    ridge_rho: float = 1.0
    base_whiten_eta: float = 1e-5
    solve_reg: float = 1e-8
    nullspace_tol: float = 1e-10
    lambda_grid: Tuple[float, ...] = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    min_skill_kl_drop: float = 1e-4
    max_base_kl_budget: float = 1e-4
    obstruction_alpha: float = 1.0
    vocab_chunk_size: int = 4096
    context_chunk_size: int = 32
    jacobi_sweeps: int = 16
    solve_tol: float = 1e-7
    eig_tol: float = 1e-7
    include_nullspace_candidate: bool = True

    def validate(
        self,
        *,
        target_hidden_size: Optional[int] = None,
        num_events: Optional[int] = None,
    ) -> None:
        _check_int(self.carrier_rank, "carrier_rank", min_val=1, max_val=1048576)
        _check_int(self.subspace_dim, "subspace_dim", min_val=1, max_val=1048576)
        if not isinstance(self.alignment_mode, str) or self.alignment_mode not in VALID_ALIGNMENT_MODES:
            raise ValueError(
                f"alignment_mode must be one of {VALID_ALIGNMENT_MODES}, got {self.alignment_mode!r}"
            )
        _check_float(self.ridge_rho, "ridge_rho", min_val=0.0, strict_min=True)
        _check_float(self.base_whiten_eta, "base_whiten_eta", min_val=0.0, strict_min=True)
        _check_float(self.solve_reg, "solve_reg", min_val=0.0, strict_min=False)
        _check_float(self.nullspace_tol, "nullspace_tol", min_val=0.0, strict_min=False)
        if not isinstance(self.lambda_grid, (tuple, list)) or len(self.lambda_grid) == 0:
            raise ValueError("lambda_grid must be a non-empty sequence of nonnegative floats")
        for idx, lam in enumerate(self.lambda_grid):
            _check_float(lam, f"lambda_grid[{idx}]", min_val=0.0, strict_min=False)
        _check_float(self.min_skill_kl_drop, "min_skill_kl_drop", min_val=0.0, strict_min=False)
        _check_float(self.max_base_kl_budget, "max_base_kl_budget", min_val=0.0, strict_min=False)
        _check_float(self.obstruction_alpha, "obstruction_alpha", min_val=0.0, strict_min=True)
        _check_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
        _check_int(self.context_chunk_size, "context_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
        _check_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1, max_val=256)
        _check_float(self.solve_tol, "solve_tol", min_val=0.0, strict_min=True)
        _check_float(self.eig_tol, "eig_tol", min_val=0.0, strict_min=True)
        _check_bool(self.include_nullspace_candidate, "include_nullspace_candidate")

        # B21 / R2-12: Reject oversized carrier_rank / subspace_dim fail-closed (even before HF load!)
        if num_events is not None:
            _check_int(num_events, "num_events", min_val=1)
            if self.carrier_rank > num_events:
                raise ValueError(
                    f"carrier_rank ({self.carrier_rank}) exceeds num_events ({num_events})"
                )
            max_sub = self.carrier_rank * num_events
            if self.subspace_dim > max_sub:
                raise ValueError(
                    f"subspace_dim ({self.subspace_dim}) exceeds carrier_rank * num_events ({max_sub})"
                )
        if target_hidden_size is not None:
            _check_int(target_hidden_size, "target_hidden_size", min_val=1)
            if self.carrier_rank > target_hidden_size:
                raise ValueError(
                    f"carrier_rank ({self.carrier_rank}) exceeds target_hidden_size ({target_hidden_size})"
                )


# =============================================================================
# 1. GPU-Native Linear Algebra & Analytic Fisher-Rao Primitives (ZERO eigh/svd/qr)
# =============================================================================


def _device_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Device-native RMSNorm preserving FP64 on FP64 inputs and FP32 accumulation on BF16/FP16/FP32."""
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_f = x.to(acc_dt)
    inv_rms = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms).to(x.dtype) * weight.to(x.dtype)


def _device_solve_verified(
    mat: torch.Tensor,
    rhs: torch.Tensor,
    *,
    tol: float = 1e-7,
    require_spd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Device-native verified linear solve via `linalg.solve_ex(..., check_errors=False)` (B09):
    - ZERO `_linalg_check_errors` host sync!
    - Scale-relative residual check against `y_norm` (rejects singular inconsistent RHS like
      `[[225,165],[165,121]]` with `[0, 1e-9]`),
    - Optional `require_spd=True` verifies strict SPD via `cholesky_ex(..., check_errors=False)`
      + diagonal pivot ratio `L_diag.amin() > 1e-7 * L_diag.amax()`!"""
    m64 = mat.to(torch.float64)
    y64 = rhs.to(torch.float64)
    in_fin = torch.isfinite(m64).all() & torch.isfinite(y64).all()
    n = int(m64.shape[0])
    eye_n = torch.eye(n, device=m64.device, dtype=torch.float64)
    m_safe = torch.where(in_fin, m64, eye_n)
    y_safe = torch.where(in_fin, y64, torch.zeros_like(y64))

    spd_ok = torch.ones((), device=m64.device, dtype=torch.bool)
    if require_spd:
        m_sym = 0.5 * (m_safe + m_safe.transpose(0, 1))
        sym_err = (m_safe - m_safe.transpose(0, 1)).abs().amax()
        m_sc = m_safe.abs().amax().clamp_min(1e-300)
        l_fac, chol_info = torch.linalg.cholesky_ex(m_sym, check_errors=False)
        l_diag = torch.diagonal(l_fac)
        spd_ok = (
            (chol_info == 0)
            & torch.isfinite(l_fac).all()
            & (sym_err <= 1e-8 * m_sc)
            & (l_diag.amin() > 0.0)
            & (l_diag.amin() > 1e-7 * l_diag.amax().clamp_min(1e-300))
        )

    x_sol, info = torch.linalg.solve_ex(m_safe, y_safe, check_errors=False)
    sol_fin = torch.isfinite(x_sol).all()
    x_clean = torch.where(sol_fin, x_sol, torch.zeros_like(x_sol))
    # R2-06: Per-column multi-RHS residual & conditioning check (rejects inconsistent tiny columns
    # alongside large consistent columns, e.g. Y = [[15, 0], [11, 1e-9]]!)
    y_2d = y_safe.unsqueeze(-1) if y_safe.ndim == 1 else y_safe
    x_2d = x_clean.unsqueeze(-1) if x_clean.ndim == 1 else x_clean
    col_resid = (m_safe @ x_2d - y_2d).abs().amax(dim=0)
    col_y_norm = y_2d.abs().amax(dim=0)
    col_x_norm = x_2d.abs().amax(dim=0)
    m_norm = m_safe.abs().amax()
    col_rhs_zero = col_y_norm == 0.0
    col_rel_ok = torch.where(
        col_rhs_zero,
        (col_resid == 0.0) & (col_x_norm == 0.0),
        (col_resid <= tol * col_y_norm) & ((m_norm * col_x_norm) <= 1e12 * col_y_norm.clamp_min(1e-300)),
    )
    resid = col_resid.amax()
    rel_ok = col_rel_ok.all()
    ok = in_fin & spd_ok & (info == 0) & sol_fin & rel_ok
    out_resid = torch.where(in_fin & sol_fin, resid, torch.full_like(resid, torch.inf))
    return torch.where(ok, x_clean, torch.zeros_like(x_clean)), ok, out_resid


def _device_ridge_solve(
    x_mat: torch.Tensor,
    y_mat: torch.Tensor,
    rho: float,
    *,
    tol: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve SPD `(X^T X + rho I) W = X^T Y` natively on device with SPD + residual verification."""
    x64 = x_mat.to(torch.float64)
    y64 = y_mat.to(torch.float64)
    n = int(x64.shape[1])
    gram = x64.transpose(0, 1) @ x64 + float(rho) * torch.eye(n, device=x64.device, dtype=torch.float64)
    rhs = x64.transpose(0, 1) @ y64
    return _device_solve_verified(gram, rhs, tol=tol, require_spd=True)


def _device_sym_eigh_jacobi(
    mat: torch.Tensor,
    *,
    sweeps: int = 16,
    tol: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale-normalized parallel round-robin Jacobi symmetric eigensolver in FP64 purely on device
    (B09): ZERO `linalg_eigh`, ZERO `_linalg_eigh`, ZERO `linalg_svd`, ZERO host syncs, ZERO CPU
    transfers! Normalizes by `m_scale = max|M|` before rotating so tiny matrices like
    `1e-31 * ones(2, 2)` and huge matrices like `1e+150 * M` both converge to full FP64 accuracy!"""
    dev = mat.device
    n = int(mat.shape[0])
    m_sym = 0.5 * (mat.to(torch.float64) + mat.to(torch.float64).transpose(0, 1))
    in_fin = torch.isfinite(m_sym).all()
    m_safe = torch.where(in_fin, m_sym, torch.zeros_like(m_sym))

    if n == 0:
        empty_v = torch.empty((0,), device=dev, dtype=torch.float64)
        empty_q = torch.empty((0, 0), device=dev, dtype=torch.float64)
        zero = torch.zeros((), device=dev, dtype=torch.float64)
        return empty_v, empty_q, in_fin, zero, zero
    if n == 1:
        ev = m_safe.reshape(1)
        q = torch.ones((1, 1), device=dev, dtype=torch.float64)
        zero = torch.zeros((), device=dev, dtype=torch.float64)
        return ev, q, in_fin, zero, zero

    m_scale = m_safe.abs().amax()
    nonzero_scale = m_scale > 0.0
    safe_scale = torch.where(nonzero_scale, m_scale, torch.ones_like(m_scale))
    m_unit = torch.where(nonzero_scale, m_safe / safe_scale, torch.zeros_like(m_safe))

    is_odd = (n % 2) == 1
    m = n + (1 if is_odd else 0)
    half = m // 2
    a = torch.zeros((m, m), device=dev, dtype=torch.float64)
    a[:n, :n] = m_unit
    v = torch.eye(m, device=dev, dtype=torch.float64)

    ring_base = torch.arange(m - 1, device=dev, dtype=torch.int64)
    k_top_rest = torch.arange(half - 1, device=dev, dtype=torch.int64)
    k_bot = torch.arange(half, device=dev, dtype=torch.int64)
    pivot_zero = torch.zeros((1,), device=dev, dtype=torch.int64)
    rounds_p: List[torch.Tensor] = []
    rounds_q: List[torch.Tensor] = []
    for rnd in range(m - 1):
        ring = ((ring_base + rnd) % (m - 1)) + 1
        top = torch.cat((pivot_zero, ring.index_select(0, k_top_rest)), dim=0)
        bot = ring.index_select(0, (m - 2) - k_bot)
        rounds_p.append(torch.minimum(top, bot))
        rounds_q.append(torch.maximum(top, bot))

    for _ in range(max(1, sweeps)):
        for p_idx, q_idx in zip(rounds_p, rounds_q):
            a_pp = a[p_idx, p_idx]
            a_qq = a[q_idx, q_idx]
            a_pq = a[p_idx, q_idx]
            # Scale-invariant cutoff on unit-scaled `m_unit`!
            active = a_pq.abs() > 1e-30
            if is_odd:
                active = active & (p_idx < n) & (q_idx < n)
            safe_pq = torch.where(active, a_pq, torch.ones_like(a_pq))
            tau = (a_qq - a_pp) / (2.0 * safe_pq)
            sign_tau = torch.where(tau >= 0.0, torch.ones_like(tau), -torch.ones_like(tau))
            t_rot = sign_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau))
            t_rot = torch.where(active, t_rot, torch.zeros_like(t_rot))
            c = torch.rsqrt(1.0 + t_rot * t_rot)
            s = t_rot * c

            row_p = a.index_select(0, p_idx)
            row_q = a.index_select(0, q_idx)
            c_col = c.unsqueeze(1)
            s_col = s.unsqueeze(1)
            a[p_idx] = c_col * row_p - s_col * row_q
            a[q_idx] = s_col * row_p + c_col * row_q

            col_p = a.index_select(1, p_idx)
            col_q = a.index_select(1, q_idx)
            c_row = c.unsqueeze(0)
            s_row = s.unsqueeze(0)
            a[:, p_idx] = c_row * col_p - s_row * col_q
            a[:, q_idx] = s_row * col_p + c_row * col_q

            vp = v.index_select(1, p_idx)
            vq = v.index_select(1, q_idx)
            v[:, p_idx] = c_row * vp - s_row * vq
            v[:, q_idx] = s_row * vp + c_row * vq

    d_unit = torch.diagonal(a)[:n]
    q_raw = v[:n, :n]
    d_unit_sorted, order = torch.sort(d_unit, descending=True)
    q_sorted = q_raw.index_select(1, order)
    d_sorted = torch.where(nonzero_scale, d_unit_sorted * safe_scale, torch.zeros_like(d_unit_sorted))

    eye_n = torch.eye(n, device=dev, dtype=torch.float64)
    # Strictly scale-relative residual on `m_unit` (no absolute `+ 1.0` floor hiding tiny-matrix bugs!)
    unit_resid = (m_unit @ q_sorted - q_sorted * d_unit_sorted.unsqueeze(0)).abs().amax()
    eig_resid = torch.where(nonzero_scale, unit_resid * safe_scale, torch.zeros_like(unit_resid))
    orth_def = (q_sorted.transpose(0, 1) @ q_sorted - eye_n).abs().amax()
    ok = (
        in_fin
        & torch.isfinite(d_sorted).all()
        & torch.isfinite(q_sorted).all()
        & (unit_resid <= tol)
        & (orth_def <= tol)
    )
    return d_sorted, q_sorted, ok, torch.where(in_fin, eig_resid, torch.full_like(eig_resid, torch.inf)), orth_def


def _device_rectangular_polar_procrustes(
    cross_cov: torch.Tensor,
    *,
    sweeps: int = 16,
    tol: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact square OR rectangular SVD-free polar factor `Q [d_A, d_B]` of `M = X_A^T X_B`
    solving `max_{Q^T Q = I or Q Q^T = I} tr(Q^T M)` purely via scale-normalized Jacobi (B10):
    ZERO `linalg_svd`/`linalg_eigh`, supports arbitrary `d_A != d_B` (e.g. `5 x 6`, `48 x 32`,
    `1024 x 896`) cleanly, and returns `(Q, ok, orth_defect)`!"""
    m64 = cross_cov.to(torch.float64)
    d_a, d_b = int(m64.shape[0]), int(m64.shape[1])
    dev = m64.device
    in_fin = torch.isfinite(m64).all()
    m_sc = torch.where(in_fin, m64.abs().amax(), torch.zeros((), device=dev, dtype=torch.float64))
    has_scale = in_fin & (m_sc > 0.0)
    m_u = torch.where(has_scale, m64 / m_sc.clamp_min(1e-300), torch.zeros_like(m64))

    if d_a >= d_b:
        gram = m_u.transpose(0, 1) @ m_u  # [d_b, d_b]
        evals, evecs, e_ok, _, _ = _device_sym_eigh_jacobi(gram, sweeps=sweeps, tol=tol)
        # Require full column rank for unique polar factor
        rank_ok = (evals.amin() > 0.0) & (evals.amin() > 1e-12 * evals.amax().clamp_min(1e-300))
        inv_sqrt = (evecs * evals.clamp_min(1e-300).rsqrt().unsqueeze(0)) @ evecs.transpose(0, 1)
        q_mat = m_u @ inv_sqrt  # [d_a, d_b], Q^T Q = I_{d_b}
        orth_def = (q_mat.transpose(0, 1) @ q_mat - torch.eye(d_b, device=dev, dtype=torch.float64)).abs().amax()
    else:
        gram = m_u @ m_u.transpose(0, 1)  # [d_a, d_a]
        evals, evecs, e_ok, _, _ = _device_sym_eigh_jacobi(gram, sweeps=sweeps, tol=tol)
        rank_ok = (evals.amin() > 0.0) & (evals.amin() > 1e-12 * evals.amax().clamp_min(1e-300))
        inv_sqrt = (evecs * evals.clamp_min(1e-300).rsqrt().unsqueeze(0)) @ evecs.transpose(0, 1)
        q_mat = inv_sqrt @ m_u  # [d_a, d_b], Q Q^T = I_{d_a}
        orth_def = (q_mat @ q_mat.transpose(0, 1) - torch.eye(d_a, device=dev, dtype=torch.float64)).abs().amax()

    ok = has_scale & e_ok & rank_ok & torch.isfinite(q_mat).all() & (orth_def <= max(1e-6, 10.0 * tol))
    return torch.where(ok, q_mat, torch.zeros_like(q_mat)), ok, orth_def


def _phi_plus_stable(r: torch.Tensor) -> torch.Tensor:
    """Exact `φ(R) = (e^R - 1 - R)/R^2` (`φ(0) = 1/2`), returning `+inf` for `R > 80`
    so upper bounds NEVER clip downward!"""
    r64 = r.to(torch.float64).clamp_min(0.0)
    r_small = r64.clamp_max(1e-2)
    taylor = (
        0.5
        + r_small / 6.0
        + r_small.square() / 24.0
        + r_small.pow(3) / 120.0
        + r_small.pow(4) / 720.0
        + r_small.pow(5) / 5040.0
    )
    in_range = r64 <= 80.0
    r_safe = torch.where(r64 >= 1e-3, r64.clamp_max(80.0), torch.ones_like(r64))
    exact = (torch.expm1(r_safe) - r_safe) / r_safe.square()
    val = torch.where(r64 < 1e-3, taylor, exact)
    return torch.where(in_range, val, torch.full_like(val, torch.inf))


def _phi_minus_stable(r: torch.Tensor) -> torch.Tensor:
    """Exact `φ(-R) = (e^{-R} - 1 + R)/R^2` (`φ(0) = 1/2`) for ALL `R >= 0` (NEVER clamps `R`!)."""
    r64 = r.to(torch.float64).clamp_min(0.0)
    r_small = r64.clamp_max(1e-2)
    taylor = (
        0.5
        - r_small / 6.0
        + r_small.square() / 24.0
        - r_small.pow(3) / 120.0
        + r_small.pow(4) / 720.0
        - r_small.pow(5) / 5040.0
    )
    r_safe = torch.where(r64 >= 1e-3, r64, torch.ones_like(r64))
    exact = (torch.expm1(-r_safe) + r_safe) / r_safe.square()
    # Guard large R where `r_safe.square()` overflows (> 1e150): `phi(-R) ~ 1/R`
    exact_large = torch.where(r_safe <= 1e150, exact, 1.0 / r_safe)
    return torch.where(r64 < 1e-3, taylor, exact_large).clamp_min(0.0)


def _sharp_range_cap_h(r: torch.Tensor) -> torch.Tensor:
    """Overflow-free & cancellation-free sharp oscillation cap
    `h(R) = log((e^R - 1)/R) - 1 + R/(e^R - 1)` (`UR09`, B02 & R2-02):
    - For `0 <= R <= 0.5`: degree-14 alternating Bernoulli Maclaurin upper bound
      `R^2/8 - R^4/576 + R^6/25920 - R^8/1075200 + R^10/43545600 - 691*R^12/1207084032000 + R^14/69742632960`
      (zero cancellation, strictly `>= h(R)` analytically across `[0, 0.5]`, `< 3e-14` relative slack at `R=0.5`!).
    - For `R > 0.5`: overflow-free `R + log(1 - e^{-R}) - log(R) - 1 + R*e^{-R}/(1 - e^{-R})`
      with `1 + 1e-11` outward rounding cushion, guarded cleanly up to `DBL_MAX`!"""
    r64 = r.to(torch.float64).clamp_min(0.0)
    r_sm = r64.clamp_max(0.5)
    r2 = r_sm.square()
    # Alternating Bernoulli series truncated at positive R^14 term -> STRICT analytic upper bound on [0, 0.5]!
    h_small = r2 * (
        0.125
        + r2
        * (
            -1.0 / 576.0
            + r2
            * (
                1.0 / 25920.0
                + r2
                * (
                    -1.0 / 1075200.0
                    + r2
                    * (
                        1.0 / 43545600.0
                        + r2 * (-691.0 / 1207084032000.0 + r2 * (1.0 / 69742632960.0))
                    )
                )
            )
        )
    )

    r_safe = torch.where(r64 > 0.5, r64, torch.ones_like(r64))
    e_neg = torch.exp(-r_safe)
    one_m = (-torch.expm1(-r_safe)).clamp_min(1e-300)
    # Guard `r_safe * e_neg` when `r_safe = +inf` (inf * 0 -> 0 since lim_{R->inf} R e^{-R} = 0!)
    r_eneg = torch.where(r_safe <= 1000.0, r_safe * e_neg, torch.zeros_like(r_safe))
    h_big = (r_safe + torch.log(one_m) - torch.log(r_safe) - 1.0 + r_eneg / one_m) * (1.0 + 1e-13)
    h_raw = torch.where(r64 <= 0.5, h_small, h_big)
    return torch.where(torch.isfinite(r64), h_raw.clamp_min(0.0), torch.full_like(r64, torch.inf))


def _safe_bregman_kl_terms(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Exact nonnegative per-class Bregman KL terms `p * (expm1(u) - u)` where `u = log_q - log_p`,
    using degree-8 Taylor on `|u| < 0.05` (zero `q - p - p*u` cancellation, R2-02 & R2-11) and
    guarding `p == 0` so `0.0 * inf` NEVER produces `NaN` (B04)!"""
    u = log_q - log_p
    p = torch.exp(log_p)
    q = torch.exp(log_q)
    u_s = u.clamp(-0.05, 0.05)
    u2 = u_s.square()
    breg_small = p * u2 * (
        0.5
        + u_s
        * (
            1.0 / 6.0
            + u_s
            * (
                1.0 / 24.0
                + u_s
                * (
                    1.0 / 120.0
                    + u_s * (1.0 / 720.0 + u_s * (1.0 / 5040.0 + u_s * (1.0 / 40320.0)))
                )
            )
        )
    )
    pu_term = torch.where(p > 0.0, p * u, torch.zeros_like(u))
    breg_large = (q - p - pu_term).clamp_min(0.0)
    return torch.where(u.abs() < 0.05, breg_small, breg_large)


@torch.no_grad()
def score_event_logits_f64(
    z_ref: torch.Tensor,
    z_cand: torch.Tensor,
    *,
    weights: Optional[torch.Tensor] = None,
    normalize_weights: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute exact weighted forward KL and `UR09` `unifiedFisherCap` / `UR24` two-sided
    Fisher–Range–Hoeffding certificates on event logit matrices `z_ref, z_cand [N, K]` (B01, B02, B04, B05).

    - Uses direct paired differencing `u_direct = z_cand - z_ref` first so representable tiny
      perturbations like `[1, -1]` vs `[1 + 2^-52, -1]` are NEVER lost to separate max-shifts (B01).
    - Uses cancellation-free Bernoulli series for `h(R)` at `R <= 0.1` with conservative outward
      rounding (B02).
    - Guards `inf * 0` in `fisher_hi` and `0 * inf` in variance/Bregman terms (B04).
    - Validates finite nonnegative weights with overflow-safe max-scaling and supports BOTH
      normalized empirical means (`normalize_weights=True`) and exact Lean `UR24` weighted sums
      (`normalize_weights=False`) (B05)."""
    zr = z_ref.to(torch.float64)
    zc = z_cand.to(torch.float64)
    if zr.ndim != 2 or zc.ndim != 2 or zr.shape != zc.shape or zr.shape[0] < 1 or zr.shape[1] < 2:
        raise ValueError(
            f"z_ref and z_cand must have identical 2D shape [N>=1, K>=2], got {tuple(zr.shape)} vs {tuple(zc.shape)}"
        )
    n_obs, k_cls = int(zr.shape[0]), int(zr.shape[1])
    dev = zr.device
    in_fin = torch.isfinite(zr).all() & torch.isfinite(zc).all()

    use_log_w = torch.zeros((), device=dev, dtype=torch.bool)
    pos_w = torch.ones((n_obs,), device=dev, dtype=torch.bool)
    log_w_norm = torch.zeros((n_obs,), device=dev, dtype=torch.float64)
    if weights is None:
        w = torch.full((n_obs,), (1.0 / float(n_obs)) if normalize_weights else 1.0, device=dev, dtype=torch.float64)
        w_ok = torch.ones((), device=dev, dtype=torch.bool)
    else:
        if weights.ndim != 1 or int(weights.shape[0]) != n_obs:
            raise ValueError(f"weights must have shape ({n_obs},), got {tuple(weights.shape)}")
        w_raw = weights.to(device=dev, dtype=torch.float64)
        w_fin = torch.isfinite(w_raw).all()
        w_max = torch.where(w_fin, w_raw.amax(), torch.zeros((), device=dev, dtype=torch.float64))
        w_ok = w_fin & (w_raw >= 0.0).all() & (w_max > 0.0)
        if normalize_weights:
            # Overflow-safe scaling + R2-03 log-domain normalization for extreme dynamic ranges (e.g. [1e-200, 1e200])
            pos_w = w_ok & (w_raw > 0.0)
            w_ratio = torch.where(pos_w, w_raw / w_max.clamp_min(1e-323), torch.ones_like(w_raw))
            use_log_w = w_ok & (pos_w & (w_ratio < 1e-280)).any()
            log_w = torch.where(pos_w, torch.log(w_raw.clamp_min(1e-323)), torch.full_like(w_raw, -torch.inf))
            log_w_safe = torch.where(w_ok, log_w, torch.zeros_like(log_w))
            log_w_norm = log_w_safe - torch.logsumexp(log_w_safe, dim=0)
            w_sc = torch.where(w_ok, w_raw / w_max.clamp_min(1e-323), torch.ones_like(w_raw))
            w = w_sc / w_sc.sum().clamp_min(1e-323)
        else:
            w = torch.where(w_ok, w_raw, torch.zeros_like(w_raw))

    max_r = zr.amax(dim=-1, keepdim=True)
    max_c = zc.amax(dim=-1, keepdim=True)
    zr_s = zr - max_r
    zc_s = zc - max_c
    lp = F.log_softmax(zr_s, dim=-1)
    lq = F.log_softmax(zc_s, dim=-1)
    p = torch.exp(lp)
    q = torch.exp(lq)

    # B01 & R2-01: Use direct paired differencing ONLY when the common shift `dm = max_c - max_r`
    # does not swamp the logit spreads (preserves BOTH `[1,-1]` vs `[1+2^-52,-1]` AND
    # `[0,1]` vs `[1e16,1e16]` / `[0,3*2^-14]` vs `[2^40,2^40]`!).
    u_direct = zc - zr
    direct_fin = torch.isfinite(u_direct).all(dim=-1, keepdim=True)
    r_spread = (max_r - zr.amin(dim=-1, keepdim=True)).clamp_min(0.0)
    c_spread = (max_c - zc.amin(dim=-1, keepdim=True)).clamp_min(0.0)
    dm = max_c - max_r
    big_shift = (
        (~direct_fin)
        | (~torch.isfinite(dm))
        | (dm.abs() > 2.0 * torch.maximum(r_spread, c_spread))
        | (dm.abs() > 1e6)
    )
    u_raw = torch.where(big_shift, zc_s - zr_s, u_direct)
    u_row_fin = torch.isfinite(u_raw).all(dim=-1)

    # Shift `u_raw` by its per-row minimum so `u_s >= 0` and large constant shifts cancel exactly
    u_min = u_raw.amin(dim=-1, keepdim=True)
    u_s = u_raw - u_min
    osc_row = (u_raw.amax(dim=-1) - u_min.squeeze(-1)).clamp_min(0.0)
    # Guard `p * u_s` when `p == 0` and `u_s` is huge/inf
    pu_s = torch.where(p > 0.0, p * u_s, torch.zeros_like(u_s))
    mean_u = pu_s.sum(dim=-1, keepdim=True)
    u_c = u_s - mean_u
    # Guard `p * u_c^2` against `0 * inf` (B04)
    uc_sq = torch.where(u_c.abs() <= 1e150, u_c.square(), torch.full_like(u_c, torch.inf))
    var_terms = torch.where(p > 0.0, p * uc_sq, torch.zeros_like(u_c))
    var_row = var_terms.sum(dim=-1).clamp_min(0.0)

    # Exact small-oscillation KL (`log1p(E_p[expm1(u_c) - u_c])`) & TV (`0.5 * E_p[|expm1(u_c - kl)|]`)
    # R2-02: degree-8 Taylor up to `osc_row <= 0.05` eliminates `q - p - p*u` cancellation at `R=1e-3`!
    uc_s = u_c.clamp(-0.05, 0.05)
    uc2 = uc_s.square()
    g_small = uc2 * (
        0.5
        + uc_s
        * (
            1.0 / 6.0
            + uc_s
            * (
                1.0 / 24.0
                + uc_s
                * (
                    1.0 / 120.0
                    + uc_s * (1.0 / 720.0 + uc_s * (1.0 / 5040.0 + uc_s * (1.0 / 40320.0)))
                )
            )
        )
    )
    kl_small = torch.log1p((p * g_small).sum(dim=-1).clamp_min(0.0))
    kl_large = _safe_bregman_kl_terms(lp, lq).sum(dim=-1).clamp_min(0.0)
    kl_row = torch.where(osc_row <= 0.05, kl_small, kl_large).clamp_min(0.0)

    tv_small = 0.5 * (p * torch.expm1(u_c - kl_small.unsqueeze(-1)).abs()).sum(dim=-1)
    tv_large = 0.5 * (p - q).abs().sum(dim=-1)
    tv_row = torch.where(osc_row <= 0.05, tv_small, tv_large)

    # Conservative outward/inward FP64 rounding envelope (B02, B04, R2-02, R2-03: ZERO `inf * 0` or underflow 0 upper!)
    eps_scale = 256.0 * float(k_cls) * _FP64_EPS
    phi_lo = _phi_minus_stable(osc_row)
    h_hi = _sharp_range_cap_h(osc_row) * (1.0 + eps_scale)
    hoeff_hi = torch.where(
        osc_row <= 1e150,
        (osc_row.square() / 8.0) * (1.0 + eps_scale),
        torch.full_like(osc_row, torch.inf),
    )
    cap_hi = torch.minimum(h_hi, hoeff_hi)

    # R2-03: If `p` underflows (< 1e-300) where `q > 0`, or `var_row == 0` with `kl_row > 0`,
    # Fisher variance underflowed (e.g. `[0,-760] -> [0,-690]`); fall back `fisher_hi -> cap_hi`!
    fisher_underflow = ((p < 1e-300) & (q > 0.0)).any(dim=-1) | ((var_row == 0.0) & (kl_row > 0.0))
    in_phi_range = (osc_row <= 80.0) & torch.isfinite(var_row) & (~fisher_underflow)
    phi_hi_safe = _phi_plus_stable(osc_row.clamp_max(80.0))
    fisher_hi = torch.where(in_phi_range, phi_hi_safe * var_row * (1.0 + eps_scale), cap_hi)
    hi_row = torch.minimum(fisher_hi, cap_hi)

    fisher_lo = torch.where(
        torch.isfinite(var_row) & torch.isfinite(phi_lo),
        phi_lo * var_row * (1.0 - eps_scale),
        torch.zeros_like(var_row),
    )
    pinsker_lo = 2.0 * tv_row.square() * (1.0 - eps_scale)
    lo_row = torch.maximum(fisher_lo, pinsker_lo).clamp_min(0.0)

    # Poison any row where `u_raw` was non-finite (e.g. `DBL_MAX - (-DBL_MAX)`), or global `in_fin & w_ok` fails!
    row_ok = u_row_fin & torch.isfinite(kl_row) & torch.isfinite(lo_row) & torch.isfinite(hi_row)
    all_ok = in_fin & w_ok & row_ok.all()
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    zero_s = torch.zeros((), device=dev, dtype=torch.float64)

    def _agg(vec: torch.Tensor) -> torch.Tensor:
        std_val = (w * vec).sum()
        pos_v = pos_w & (vec > 0.0)
        has_pos = pos_v.any()
        log_term = torch.where(pos_v, log_w_norm + torch.log(vec.clamp_min(1e-323)), torch.full_like(vec, -torch.inf))
        log_term_safe = torch.where(has_pos, log_term, torch.zeros_like(log_term))
        log_val = torch.where(has_pos, torch.exp(torch.logsumexp(log_term_safe, dim=0)), zero_s)
        val = torch.where(use_log_w, log_val, std_val)
        return torch.where(all_ok, val, nan_s)

    shift_eq_all = ((u_raw == u_raw[:, :1]).all()) & all_ok
    return {
        "kl": _agg(kl_row),
        "lower": _agg(lo_row),
        "fisher_lower": _agg(fisher_lo),
        "pinsker_lower": _agg(pinsker_lo),
        "upper": _agg(hi_row),
        "fisher_upper": _agg(fisher_hi),
        "range_upper": _agg(h_hi),
        "hoeffding_upper": _agg(hoeff_hi),
        "fisher_var": _agg(var_row),
        "tv": _agg(tv_row),
        "osc_max": torch.where(all_ok, osc_row.amax(), nan_s),
        "p_min": torch.where(all_ok, p.amin(), nan_s),
        "shift_equivalent": shift_eq_all.to(torch.float64),
        "kl_rows": kl_row,
        "osc_rows": osc_row,
        "var_rows": var_row,
    }


def _gpu_ky_fan_tail_lower_bound(
    gram: torch.Tensor,
    rank: int,
    *,
    sweeps: int = 16,
    eig_tol: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale-normalized Higham FP64-rounding-safe dual Ky Fan lower bound on discarded squared
    singular energy `tr(G) - sum_{j <= r} lambda_j(G)` for symmetric PSD `G [d, d]` (B16):
    Normalizes `G` by `g_scale = max|G|` BEFORE computing spectral powers so BOTH `1e16` AND
    `1e-100` rank-1 matrices (`1e-100 * [[169, 13], [13, 1]]`) ALWAYS return exact `0.0`!"""
    g = 0.5 * (gram.to(torch.float64) + gram.to(torch.float64).transpose(0, 1))
    d = int(g.shape[0])
    dev = g.device
    in_fin = torch.isfinite(g).all()
    g_safe = torch.where(in_fin, g, torch.zeros_like(g))
    tr_g = torch.diagonal(g_safe).sum().clamp_min(0.0)
    if rank >= d:
        return torch.zeros((), device=dev, dtype=torch.float64), tr_g

    g_scale = g_safe.abs().amax()
    nonzero = in_fin & (g_scale > 0.0)
    sc = torch.where(nonzero, g_scale, torch.ones_like(g_scale))
    gu = torch.where(nonzero, g_safe / sc, torch.zeros_like(g_safe))
    tr_u = torch.diagonal(gu).sum().clamp_min(0.0)
    fp64_slack = 64.0 * float(d) * _FP64_EPS * tr_u

    # Bound 1: Simple unconditional bound on unit-scaled `gu` (zero underflow/overflow!)
    gu2 = gu @ gu
    # Use Frobenius-norm^2 of `gu` (Schatten-2) & Gershgorin row-sum & Schatten-4 (only when gu2 > 0)
    gersh_u = gu.abs().sum(dim=-1).amax().clamp_min(0.0)
    sch2_u = torch.sqrt(gu.square().sum().clamp_min(0.0))
    sch4_sq = gu2.square().sum()
    sch4_u = torch.where(sch4_sq > 0.0, torch.pow(sch4_sq.clamp_min(1e-300), 0.25), gersh_u)
    lam_max_u = torch.minimum(torch.minimum(gersh_u, sch2_u), sch4_u) * (1.0 + 16.0 * float(d) * _FP64_EPS)
    lb_simple_u = (tr_u - float(rank) * lam_max_u - fp64_slack).clamp_min(0.0)

    # Bound 2: Dual Ky Fan certificate via verified scale-normalized Jacobi top-r eigenvectors
    _, q_all, eig_ok, _, orth_def = _device_sym_eigh_jacobi(gu, sweeps=sweeps, tol=eig_tol)
    q = q_all[:, :rank]
    gq = gu @ q
    b_mat = 0.5 * (q.transpose(0, 1) @ gq + (q.transpose(0, 1) @ gq).transpose(0, 1))
    eye_d = torch.eye(d, device=dev, dtype=torch.float64)
    p_perp = eye_d - q @ q.transpose(0, 1)
    g_perp = 0.5 * (p_perp @ gu @ p_perp + (p_perp @ gu @ p_perp).transpose(0, 1))
    e_off = gu - (q @ b_mat @ q.transpose(0, 1)) - g_perp
    e_off_ub = torch.sqrt(e_off.square().sum().clamp_min(0.0))

    gp_gersh = g_perp.abs().sum(dim=-1).amax().clamp_min(0.0)
    gp_sch2 = torch.sqrt(g_perp.square().sum().clamp_min(0.0))
    gp2 = g_perp @ g_perp
    gp4_sq = gp2.square().sum()
    gp_sch4 = torch.where(gp4_sq > 0.0, torch.pow(gp4_sq.clamp_min(1e-300), 0.25), gp_gersh)
    tau_perp = torch.minimum(torch.minimum(gp_gersh, gp_sch2), gp_sch4) * (1.0 + 16.0 * float(d) * _FP64_EPS)
    tau = tau_perp + e_off_ub

    eye_r = torch.eye(rank, device=dev, dtype=torch.float64)
    m_mat = b_mat - tau_perp * eye_r
    m_diag = torch.diagonal(m_mat)
    m_off_abs = (m_mat - torch.diag(m_diag)).abs().sum(dim=-1)
    tr_y = (m_diag + m_off_abs).clamp_min(0.0).sum()
    dual_raw_u = (tr_u - float(rank) * tau - tr_y - fp64_slack - orth_def * tr_u).clamp_min(0.0)
    lb_dual_u = torch.where(eig_ok & (orth_def < 1e-6), dual_raw_u, torch.zeros_like(dual_raw_u))
    lb_u = torch.maximum(lb_simple_u, lb_dual_u)
    return torch.where(nonzero, lb_u * sc, torch.zeros_like(lb_u)), tr_g


# =============================================================================
# 2. Step 1 — Chunked `< V` Event Logit Extraction & Full-Vocab Streamed KL
# =============================================================================


@torch.no_grad()
def extract_chunked_event_logits_v73(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    event_token_ids: torch.Tensor,
    *,
    lm_head_bias: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 4096,
) -> torch.Tensor:
    """Extract shift-normalized `[M, K_ev + 1]` event logits `(z_{e_0}, ..., z_{e_{K-1}}, logsumexp_{rest})`
    strictly in vocabulary chunks `eff_c < V` (B06, B07, B08):
    - Enforces `V >= 3` and `1 <= K_ev <= V - 2` so EVERY intermediate AND output tensor has
      width strictly `< V` (unconditional zero `[M, V]` allocation!).
    - Two-pass per-row max-shifted remainder aggregation preserves exact `log(2)` even under
      `[1e16, 1e16, 1e16]` common shifts (`[1/3, 2/3]` to 16 digits!).
    - Uses `O(K log K)` sort-based device-native ID validation (ZERO `.item()` sync, ZERO `[K, K]` alloc!)."""
    if hidden.ndim != 2 or lm_head_weight.ndim != 2 or int(hidden.shape[1]) != int(lm_head_weight.shape[1]):
        raise ValueError(
            f"hidden {tuple(hidden.shape)} and lm_head_weight {tuple(lm_head_weight.shape)} must be 2D with matching d"
        )
    v_sz = int(lm_head_weight.shape[0])
    if lm_head_bias is not None and (lm_head_bias.ndim != 1 or int(lm_head_bias.shape[0]) != v_sz):
        raise ValueError(f"lm_head_bias must have shape ({v_sz},), got {tuple(lm_head_bias.shape)}")
    safe_ids, ids_ok = _validate_event_ids_device(
        event_token_ids.to(device=hidden.device), vocab_size=v_sz, require_strictly_lt_v_minus_1=True
    )
    k_ev = int(safe_ids.shape[0])
    eff_c = _effective_vocab_chunk(v_sz, vocab_chunk_size)
    dev = hidden.device
    h_w = hidden.to(lm_head_weight.dtype)
    n_obs = int(h_w.shape[0])

    # Pass 1: gather tracked event logits AND compute per-row `rest_max = max_{v not in ids} z_v`
    # R2-04: Pre-sort `safe_ids` ONCE and use 1D `torch.searchsorted` (ZERO `[chunk, K_ev]` allocs!)
    sorted_ev_ids, _ = torch.sort(safe_ids)
    ev_logits = torch.zeros((n_obs, k_ev), device=dev, dtype=torch.float64)
    rest_max = torch.full((n_obs,), -torch.inf, device=dev, dtype=torch.float64)
    for lo in range(0, v_sz, eff_c):
        hi = min(lo + eff_c, v_sz)
        w_tile = lm_head_weight[lo:hi]
        b_tile = None if lm_head_bias is None else lm_head_bias[lo:hi].to(w_tile.dtype)
        z_tile = F.linear(h_w, w_tile, b_tile).to(torch.float64)
        n_c = hi - lo

        j = safe_ids - lo
        hit = (j >= 0) & (j < n_c)
        selected = z_tile.index_select(1, j.clamp(0, n_c - 1))
        ev_logits = torch.where(hit.unsqueeze(0), selected, ev_logits)

        global_ix = torch.arange(lo, hi, device=dev, dtype=torch.int64)
        pos = torch.searchsorted(sorted_ev_ids, global_ix)
        is_ev = (pos < k_ev) & (sorted_ev_ids.index_select(0, pos.clamp(max=k_ev - 1)) == global_ix)
        z_rest = z_tile.masked_fill(is_ev.unsqueeze(0), -torch.inf)
        rest_max = torch.maximum(rest_max, z_rest.amax(dim=1))

    # Pass 2: max-shifted remainder `sum_v exp(z_v - rest_max)` -> zero `1e16 + log(2)` absorption!
    rest_sum_exp = torch.zeros((n_obs,), device=dev, dtype=torch.float64)
    for lo in range(0, v_sz, eff_c):
        hi = min(lo + eff_c, v_sz)
        w_tile = lm_head_weight[lo:hi]
        b_tile = None if lm_head_bias is None else lm_head_bias[lo:hi].to(w_tile.dtype)
        z_tile = F.linear(h_w, w_tile, b_tile).to(torch.float64)

        global_ix = torch.arange(lo, hi, device=dev, dtype=torch.int64)
        pos = torch.searchsorted(sorted_ev_ids, global_ix)
        is_ev = (pos < k_ev) & (sorted_ev_ids.index_select(0, pos.clamp(max=k_ev - 1)) == global_ix)
        z_shift = (z_tile - rest_max.unsqueeze(1)).masked_fill(is_ev.unsqueeze(0), -torch.inf)
        rest_sum_exp = rest_sum_exp + torch.exp(z_shift).sum(dim=1)

    # Subtract common row_max from BOTH ev_logits and rest_max BEFORE adding log(rest_sum_exp) (B08)!
    row_max = torch.maximum(ev_logits.amax(dim=1), rest_max)
    ev_shifted = ev_logits - row_max.unsqueeze(1)
    rest_shifted = (rest_max - row_max) + torch.log(rest_sum_exp.clamp_min(1e-300))
    out = torch.cat((ev_shifted, rest_shifted.unsqueeze(1)), dim=1)
    return torch.where(ids_ok, out, torch.full_like(out, float("nan")))


@torch.no_grad()
def streamed_full_vocab_kl_with_event_adapter_v73(
    h_ref: torch.Tensor,
    w_ref: torch.Tensor,
    h_cand: torch.Tensor,
    w_cand: torch.Tensor,
    *,
    ref_bias: Optional[torch.Tensor] = None,
    cand_bias: Optional[torch.Tensor] = None,
    event_token_ids: Optional[torch.Tensor] = None,
    event_delta_logits: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 1024,
    context_chunk_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Stream exact full-vocabulary `KL(P_ref || P_cand)` and `UR09` sandwich strictly in
    tiles `eff_c < V` (B03, B04, B06, B08):
    - Per-row max-shifted running log-normalizers + direct paired `u_direct = zc - zr` +
      small-oscillation `log1p`/`expm1` KL/TV (exact on `1e-18`, `1e-16`, `1e16`, `2^60`!),
    - Supports `ref_bias` & `cand_bias`, shared event-ID validation, paired argument checks,
      `context_chunk_size >= 1`, and identical FP64 logit accumulation matching `SkillPortAdapterV73`!"""
    _check_int(context_chunk_size, "context_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
    if h_ref.ndim != 2 or h_cand.ndim != 2 or w_ref.ndim != 2 or w_cand.ndim != 2:
        raise ValueError("h_ref, h_cand, w_ref, w_cand must all be 2D tensors")
    if int(h_ref.shape[0]) != int(h_cand.shape[0]) or int(h_ref.shape[0]) < 1:
        raise ValueError(f"Observation counts must match and be >= 1, got {h_ref.shape[0]} vs {h_cand.shape[0]}")
    if int(w_ref.shape[0]) != int(w_cand.shape[0]) or int(w_ref.shape[0]) < 2:
        raise ValueError(f"Vocabulary sizes must match and be >= 2, got {w_ref.shape[0]} vs {w_cand.shape[0]}")
    if int(h_ref.shape[1]) != int(w_ref.shape[1]) or int(h_cand.shape[1]) != int(w_cand.shape[1]):
        raise ValueError("Hidden dimensions must match respective LM head weight widths")

    v_sz = int(w_ref.shape[0])
    n_obs = int(h_ref.shape[0])
    if ref_bias is not None and (ref_bias.ndim != 1 or int(ref_bias.shape[0]) != v_sz):
        raise ValueError(f"ref_bias must have shape ({v_sz},)")
    if cand_bias is not None and (cand_bias.ndim != 1 or int(cand_bias.shape[0]) != v_sz):
        raise ValueError(f"cand_bias must have shape ({v_sz},)")
    if (event_token_ids is None) != (event_delta_logits is None):
        raise ValueError("event_token_ids and event_delta_logits must either both be provided or both be None")

    dev = h_ref.device
    eff_c = _effective_vocab_chunk(v_sz, vocab_chunk_size)
    inv_n = 1.0 / float(n_obs)

    ids_ok = torch.ones((), device=dev, dtype=torch.bool)
    ev_ids: Optional[torch.Tensor] = None
    ev_delta: Optional[torch.Tensor] = None
    if event_token_ids is not None and event_delta_logits is not None:
        ev_ids, ids_ok = _validate_event_ids_device(
            event_token_ids.to(device=dev), vocab_size=v_sz, require_strictly_lt_v_minus_1=True
        )
        if event_delta_logits.ndim != 2 or tuple(event_delta_logits.shape) != (n_obs, int(ev_ids.shape[0])):
            raise ValueError(
                f"event_delta_logits must have shape ({n_obs}, {int(ev_ids.shape[0])}), got {tuple(event_delta_logits.shape)}"
            )
        ev_delta = event_delta_logits.to(device=dev, dtype=torch.float64)

    kl_sum = torch.zeros((), device=dev, dtype=torch.float64)
    lo_sum = torch.zeros((), device=dev, dtype=torch.float64)
    hi_sum = torch.zeros((), device=dev, dtype=torch.float64)
    osc_max = torch.zeros((), device=dev, dtype=torch.float64)
    all_ok = ids_ok

    for m_lo in range(0, n_obs, context_chunk_size):
        m_hi = min(m_lo + context_chunk_size, n_obs)
        hr = h_ref[m_lo:m_hi].to(w_ref.dtype)
        hc = h_cand[m_lo:m_hi].to(w_cand.dtype)
        rows = m_hi - m_lo
        d_slice = ev_delta[m_lo:m_hi] if ev_delta is not None else None

        # R2-05: When an event adapter is attached, subtract per-row base max BEFORE adding `d_slice`
        # so `[1e16]*3 + delta` matches `extract_chunked_event_logits_v73` + `SkillPortAdapterV73` identically!
        base_max_r = torch.zeros((rows,), device=dev, dtype=torch.float64)
        base_max_c = torch.zeros((rows,), device=dev, dtype=torch.float64)
        if ev_ids is not None and d_slice is not None:
            base_max_r = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            base_max_c = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                br = None if ref_bias is None else ref_bias[lo:hi].to(w_ref.dtype)
                bc = None if cand_bias is None else cand_bias[lo:hi].to(w_cand.dtype)
                zr_0 = F.linear(hr, w_ref[lo:hi], br).to(torch.float64)
                zc_0 = F.linear(hc, w_cand[lo:hi], bc).to(torch.float64)
                base_max_r = torch.maximum(base_max_r, zr_0.amax(dim=-1))
                base_max_c = torch.maximum(base_max_c, zc_0.amax(dim=-1))

        def _tile_pair(lo: int, hi: int) -> Tuple[torch.Tensor, torch.Tensor]:
            br = None if ref_bias is None else ref_bias[lo:hi].to(w_ref.dtype)
            bc = None if cand_bias is None else cand_bias[lo:hi].to(w_cand.dtype)
            zr_t = F.linear(hr, w_ref[lo:hi], br).to(torch.float64)
            zc_t = F.linear(hc, w_cand[lo:hi], bc).to(torch.float64)
            if ev_ids is not None and d_slice is not None:
                zr_t = zr_t - base_max_r.unsqueeze(-1)
                zc_t = zc_t - base_max_c.unsqueeze(-1)
                n_c = hi - lo
                j = ev_ids - lo
                hit = (j >= 0) & (j < n_c)
                safe_j = j.clamp(0, n_c - 1)
                add_vals = torch.where(hit.unsqueeze(0), d_slice, torch.zeros_like(d_slice))
                zc_t = zc_t.clone()
                zc_t.scatter_add_(1, safe_j.unsqueeze(0).expand(rows, -1), add_vals)
            return zr_t, zc_t

        # Pass 1: per-row min/max of zr, zc and direct paired u_d_min, u_d_max (B03 & R2-01!)
        max_r = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
        min_r = torch.full((rows,), torch.inf, device=dev, dtype=torch.float64)
        max_c = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
        min_c = torch.full((rows,), torch.inf, device=dev, dtype=torch.float64)
        u_d_min = torch.full((rows,), torch.inf, device=dev, dtype=torch.float64)
        u_d_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
        raw_fin = torch.ones((rows,), device=dev, dtype=torch.bool)
        direct_fin = torch.ones((rows,), device=dev, dtype=torch.bool)
        for lo in range(0, v_sz, eff_c):
            hi = min(lo + eff_c, v_sz)
            zr, zc = _tile_pair(lo, hi)
            raw_fin = raw_fin & torch.isfinite(zr).all(dim=-1) & torch.isfinite(zc).all(dim=-1)
            max_r = torch.maximum(max_r, zr.amax(dim=-1))
            min_r = torch.minimum(min_r, zr.amin(dim=-1))
            max_c = torch.maximum(max_c, zc.amax(dim=-1))
            min_c = torch.minimum(min_c, zc.amin(dim=-1))
            u_d = zc - zr
            direct_fin = direct_fin & torch.isfinite(u_d).all(dim=-1)
            u_d_min = torch.minimum(u_d_min, u_d.amin(dim=-1))
            u_d_max = torch.maximum(u_d_max, u_d.amax(dim=-1))

        r_spread = (max_r - min_r).clamp_min(0.0)
        c_spread = (max_c - min_c).clamp_min(0.0)
        dm = max_c - max_r
        big_shift = (
            (~direct_fin)
            | (~torch.isfinite(dm))
            | (dm.abs() > 2.0 * torch.maximum(r_spread, c_spread))
            | (dm.abs() > 1e6)
        )

        # Pass 2: max-shifted normalizers `sum_exp_r`, `sum_exp_c` AND shifted `u_sh_min`/`u_sh_max`
        sum_exp_r = torch.zeros((rows,), device=dev, dtype=torch.float64)
        sum_exp_c = torch.zeros((rows,), device=dev, dtype=torch.float64)
        u_sh_min = torch.full((rows,), torch.inf, device=dev, dtype=torch.float64)
        u_sh_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
        sh_fin = torch.ones((rows,), device=dev, dtype=torch.bool)
        for lo in range(0, v_sz, eff_c):
            hi = min(lo + eff_c, v_sz)
            zr, zc = _tile_pair(lo, hi)
            zr_sh = zr - max_r.unsqueeze(-1)
            zc_sh = zc - max_c.unsqueeze(-1)
            sum_exp_r = sum_exp_r + torch.exp(zr_sh).sum(dim=-1)
            sum_exp_c = sum_exp_c + torch.exp(zc_sh).sum(dim=-1)
            u_sh = zc_sh - zr_sh
            sh_fin = sh_fin & torch.isfinite(u_sh).all(dim=-1)
            u_sh_min = torch.minimum(u_sh_min, u_sh.amin(dim=-1))
            u_sh_max = torch.maximum(u_sh_max, u_sh.amax(dim=-1))
        log_zr = torch.log(sum_exp_r.clamp_min(1e-300))
        log_zc = torch.log(sum_exp_c.clamp_min(1e-300))
        u_min = torch.where(big_shift, u_sh_min, u_d_min)
        u_max = torch.where(big_shift, u_sh_max, u_d_max)
        u_row_fin = torch.where(big_shift, sh_fin, direct_fin)
        chunk_fin = raw_fin.all() & u_row_fin.all()

        # Pass 3: `mean_u = E_p[u_s]` where `u_s = u_raw - u_min`
        mean_u = torch.zeros((rows,), device=dev, dtype=torch.float64)
        for lo in range(0, v_sz, eff_c):
            hi = min(lo + eff_c, v_sz)
            zr, zc = _tile_pair(lo, hi)
            zr_sh = zr - max_r.unsqueeze(-1)
            zc_sh = zc - max_c.unsqueeze(-1)
            lp = zr_sh - log_zr.unsqueeze(-1)
            p = torch.exp(lp)
            u_raw = torch.where(big_shift.unsqueeze(-1), zc_sh - zr_sh, zc - zr)
            u_s = u_raw - u_min.unsqueeze(-1)
            mean_u = mean_u + torch.where(p > 0.0, p * u_s, torch.zeros_like(u_s)).sum(dim=-1)

        # Pass 4: centered variance `Var_p(u_c)` + small-osc `log1p` KL + large-osc Bregman KL + underflow flag
        var_row = torch.zeros((rows,), device=dev, dtype=torch.float64)
        g_sum = torch.zeros((rows,), device=dev, dtype=torch.float64)
        kl_large = torch.zeros((rows,), device=dev, dtype=torch.float64)
        p_subnormal = torch.zeros((rows,), device=dev, dtype=torch.bool)
        for lo in range(0, v_sz, eff_c):
            hi = min(lo + eff_c, v_sz)
            zr, zc = _tile_pair(lo, hi)
            zr_sh = zr - max_r.unsqueeze(-1)
            zc_sh = zc - max_c.unsqueeze(-1)
            lp = zr_sh - log_zr.unsqueeze(-1)
            lq = zc_sh - log_zc.unsqueeze(-1)
            p = torch.exp(lp)
            q = torch.exp(lq)
            p_subnormal = p_subnormal | ((p < 1e-300) & (q > 0.0)).any(dim=-1)
            u_raw = torch.where(big_shift.unsqueeze(-1), zc_sh - zr_sh, zc - zr)
            u_c = (u_raw - u_min.unsqueeze(-1)) - mean_u.unsqueeze(-1)
            uc_sq = torch.where(u_c.abs() <= 1e150, u_c.square(), torch.full_like(u_c, torch.inf))
            var_row = var_row + torch.where(p > 0.0, p * uc_sq, torch.zeros_like(u_c)).sum(dim=-1)

            uc_s = u_c.clamp(-0.05, 0.05)
            uc2 = uc_s.square()
            g_t = uc2 * (
                0.5
                + uc_s
                * (
                    1.0 / 6.0
                    + uc_s
                    * (
                        1.0 / 24.0
                        + uc_s
                        * (
                            1.0 / 120.0
                            + uc_s * (1.0 / 720.0 + uc_s * (1.0 / 5040.0 + uc_s * (1.0 / 40320.0)))
                        )
                    )
                )
            )
            g_sum = g_sum + (p * g_t).sum(dim=-1)
            kl_large = kl_large + _safe_bregman_kl_terms(lp, lq).sum(dim=-1)

        osc_row = (u_max - u_min).clamp_min(0.0)
        kl_small = torch.log1p(g_sum.clamp_min(0.0))
        kl_row = torch.where(osc_row <= 0.05, kl_small, kl_large).clamp_min(0.0)

        eps_s = 256.0 * float(v_sz) * _FP64_EPS
        phi_lo = _phi_minus_stable(osc_row)
        lo_row = torch.where(
            torch.isfinite(var_row) & torch.isfinite(phi_lo),
            phi_lo * var_row * (1.0 - eps_s),
            torch.zeros_like(var_row),
        ).clamp_min(0.0)
        h_hi = _sharp_range_cap_h(osc_row) * (1.0 + eps_s)
        hoeff_hi = torch.where(
            osc_row <= 1e150,
            (osc_row.square() / 8.0) * (1.0 + eps_s),
            torch.full_like(osc_row, torch.inf),
        )
        cap_hi = torch.minimum(h_hi, hoeff_hi)
        fisher_uf = p_subnormal | ((var_row == 0.0) & (kl_row > 0.0))
        in_phi_range = (osc_row <= 80.0) & torch.isfinite(var_row) & (~fisher_uf)
        fisher_hi = torch.where(
            in_phi_range, _phi_plus_stable(osc_row.clamp_max(80.0)) * var_row * (1.0 + eps_s), cap_hi
        )
        hi_row = torch.minimum(fisher_hi, cap_hi)

        all_ok = all_ok & chunk_fin & torch.isfinite(kl_row).all() & torch.isfinite(lo_row).all() & torch.isfinite(hi_row).all()
        # R2-03: Scale by `inv_n` BEFORE summing across rows so huge chunks never overflow prematurely!
        kl_sum = kl_sum + (kl_row * inv_n).sum()
        lo_sum = lo_sum + (lo_row * inv_n).sum()
        hi_sum = hi_sum + (hi_row * inv_n).sum()
        osc_max = torch.maximum(osc_max, osc_row.amax())

    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    return {
        "kl": torch.where(all_ok, kl_sum, nan_s),
        "lower": torch.where(all_ok, lo_sum, nan_s),
        "upper": torch.where(all_ok, hi_sum, nan_s),
        "osc_max": torch.where(all_ok, osc_max, nan_s),
    }


# =============================================================================
# 3. Steps 2 & 3 — Cross-Architecture Alignment, Spectral Skill Isolation & Solvers
# =============================================================================


class SkillPortAdapterV73(nn.Module):
    """Frozen-backbone terminal low-rank skill adapter (`ΔZ_events = (X_B @ U) @ C`):
    preserves input embeddings and native LM head weights identically while delivering an exact
    affine observable response on the `K_ev` tracked skill events (`UR12` `KL_native == KL_event`).
    Uses a SINGLE unified deployment arithmetic contract across all 4 dtypes (B08):
    computes `delta = (X_B @ U) @ C` in deployed dtype, then accumulates into FP64 base logits!"""

    def __init__(
        self,
        target_hidden_size: int,
        carrier_rank: int,
        event_token_ids: torch.Tensor,
        *,
        vocab_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        # R2-04: Validate IDs WITHOUT silently rewriting negative IDs to 0 or discarding validity!
        _, ids_ok = _validate_event_ids_device(
            event_token_ids,
            vocab_size=vocab_size,
            require_strictly_lt_v_minus_1=(vocab_size is not None),
        )
        self.target_hidden_size = target_hidden_size
        self.carrier_rank = carrier_rank
        self.num_events = int(event_token_ids.shape[0])
        self.u_proj = nn.Parameter(torch.zeros((target_hidden_size, carrier_rank), device=device, dtype=dtype))
        self.c_head = nn.Parameter(torch.zeros((carrier_rank, self.num_events), device=device, dtype=dtype))
        self.register_buffer("event_token_ids", event_token_ids.to(device=device, dtype=torch.int64).clone())
        self.register_buffer("event_ids_valid", ids_ok.to(device=device, dtype=torch.bool))

    def delta_event_logits(self, x_target: torch.Tensor) -> torch.Tensor:
        """Compute deployed-precision additive event-logit shift `[M, K_ev]` (fail-closed NaN if event IDs invalid)."""
        x_d = x_target.to(self.u_proj.dtype)
        out = (x_d @ self.u_proj) @ self.c_head
        return torch.where(self.event_ids_valid, out, torch.full_like(out, float("nan")))

    def apply_to_event_logits(self, x_target: torch.Tensor, base_event_logits: torch.Tensor) -> torch.Tensor:
        """Apply deployed-precision adapter to `[M, K_ev + 1]` event logits using the unified FP64
        logit accumulation contract matching `streamed_full_vocab_kl_with_event_adapter_v73` (B08):
        exact zero delta preserves FP64 base logits bit-for-bit across BF16, FP16, FP32, FP64!"""
        delta64 = self.delta_event_logits(x_target).to(torch.float64)
        base64 = base_event_logits.to(torch.float64)
        updated_ev = base64[:, : self.num_events] + delta64
        out = torch.cat((updated_ev, base64[:, self.num_events :]), dim=1)
        return torch.where(self.event_ids_valid, out, torch.full_like(out, float("nan")))


def _relative_event_logits(event_logits: torch.Tensor) -> torch.Tensor:
    """Remainder-referenced shift-invariant event logits `z[:, :-1] - z[:, -1:]` (§5.5)."""
    return event_logits[:, :-1] - event_logits[:, -1:]


def _build_fisher_event_design(
    carrier_h: torch.Tensor,
    ref_event_logits: torch.Tensor,
    target_shift: torch.Tensor,
    *,
    weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct Fisher-whitened design `(A [N*K_all, r*K_ev], b [N*K_all, 1])` so that
    `‖A θ - b‖_2^2 = ∑_i w_i Var_{p_i}(J_i θ - target_shift_i)` identically (`UR15`/`UR18`/`UR24`)."""
    h64 = carrier_h.to(torch.float64)
    z64 = ref_event_logits.to(torch.float64)
    y64 = target_shift.to(torch.float64)
    n_obs, k_all = int(z64.shape[0]), int(z64.shape[1])
    k_ev = k_all - 1
    dev = z64.device

    e_mat = torch.eye(k_all, device=dev, dtype=torch.float64)[:, :k_ev]
    j_mat = (h64[:, None, :, None] * e_mat[None, :, None, :]).flatten(2)
    z_s = z64 - z64.amax(dim=-1, keepdim=True)
    p = F.softmax(z_s, dim=-1)

    def _center_p(x_t: torch.Tensor) -> torch.Tensor:
        return x_t - (p.unsqueeze(-1) * x_t).sum(dim=1, keepdim=True)

    if weights is None:
        w_obs = torch.full((n_obs,), 1.0 / float(max(1, n_obs)), device=dev, dtype=torch.float64)
    else:
        w_raw = weights.to(device=dev, dtype=torch.float64)
        w_sc = w_raw / w_raw.amax().clamp_min(1e-300)
        w_obs = w_sc / w_sc.sum().clamp_min(1e-300)

    sqrt_wp = torch.sqrt((w_obs.unsqueeze(-1) * p).clamp_min(0.0)).unsqueeze(-1)
    a_mat = (sqrt_wp * _center_p(j_mat)).flatten(0, 1)
    b_vec = (sqrt_wp * _center_p(y64.unsqueeze(-1))).reshape(-1, 1)
    return a_mat, b_vec


@torch.no_grad()
def align_cross_architecture_carrier_v73(
    x_source_fit: torch.Tensor,
    x_target_fit: torch.Tensor,
    t_logits_fit: torch.Tensor,
    s_logits_fit: torch.Tensor,
    n_skill_fit: int,
    cfg: SkillPortConfigV73,
) -> Dict[str, Any]:
    """Step 2 — Cross-architecture anchor-probe alignment producing deployed carrier projection
    `U [d_B, r]` in `x_target_fit.dtype` across ALL 3 modes (including true rectangular/square
    Jacobi polar `orthogonal_procrustes`, B10!)."""
    k_ev = int(t_logits_fit.shape[1]) - 1
    cfg.validate(target_hidden_size=int(x_target_fit.shape[1]), num_events=k_ev)
    xa = x_source_fit.to(torch.float64)
    xb = x_target_fit.to(torch.float64)
    t_s = t_logits_fit[:n_skill_fit].to(torch.float64)
    s_s = s_logits_fit[:n_skill_fit].to(torch.float64)
    y_rel = _relative_event_logits(t_s) - _relative_event_logits(s_s)
    r = cfg.carrier_rank

    _, v_y, ok_v, eig_res_y, _ = _device_sym_eigh_jacobi(
        y_rel.transpose(0, 1) @ y_rel, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
    )
    y_proj = y_rel @ v_y[:, :r]
    polar_orth_def = torch.zeros((), device=xb.device, dtype=torch.float64)

    if cfg.alignment_mode == "direct_target":
        u64, ok_align, res_align = _device_ridge_solve(xb[:n_skill_fit], y_proj, cfg.ridge_rho, tol=cfg.solve_tol)
        ok_all = ok_v & ok_align
        align_resid = res_align
    elif cfg.alignment_mode == "orthogonal_procrustes":
        # B10: Exact rectangular or square Jacobi polar Procrustes (NEVER falls back silently to ridge!)
        q_orth, ok_q, polar_orth_def = _device_rectangular_polar_procrustes(
            xa.transpose(0, 1) @ xb, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
        )
        d_src, ok_d, res_d = _device_ridge_solve(xa[:n_skill_fit], y_proj, cfg.ridge_rho, tol=cfg.solve_tol)
        u64 = q_orth.transpose(0, 1) @ d_src
        ok_all = ok_v & ok_q & ok_d
        align_resid = res_d
    else:
        w_map, ok_w, res_w = _device_ridge_solve(xa, xb, cfg.ridge_rho, tol=cfg.solve_tol)
        d_src, ok_d, res_d = _device_ridge_solve(xa[:n_skill_fit], y_proj, cfg.ridge_rho, tol=cfg.solve_tol)
        u64 = w_map.transpose(0, 1) @ d_src
        ok_all = ok_v & ok_w & ok_d
        align_resid = torch.maximum(res_w, res_d)

    u_dep = u64.to(x_target_fit.dtype)
    ok_all = ok_all & torch.isfinite(u_dep).all()
    return {
        "u_proj": torch.where(ok_all, u_dep, torch.zeros_like(u_dep)),
        "ok": ok_all,
        "actual_alignment_mode": cfg.alignment_mode,
        "align_residual": align_resid,
        "polar_orth_defect": polar_orth_def,
        "y_eig_residual": eig_res_y,
    }


@torch.no_grad()
def solve_hard_skill_schur_v73(
    h_base_reg: torch.Tensor,
    c_constraint: torch.Tensor,
    b_target: torch.Tensor,
    *,
    sweeps: int = 16,
    tol: float = 1e-7,
) -> Dict[str, torch.Tensor]:
    """Exact Module #37 `UR19` (`hardSkillSchur`) minimizer (B12):
    validates strict SPD on `H` AND on Schur complement `C H^{-1} C^T` (rejecting indefinite
    `diag(1, -1)`!) AND finite `quad_h == quad_d` (rejecting `b = 1e200` overflow!)."""
    h64 = h_base_reg.to(torch.float64)
    c64 = c_constraint.to(torch.float64)
    b64 = b_target.to(torch.float64).reshape(-1, 1)
    m = int(h64.shape[0])
    p = int(c64.shape[0])
    dev = h64.device
    in_fin = torch.isfinite(h64).all() & torch.isfinite(c64).all() & torch.isfinite(b64).all()

    h_sym = 0.5 * (h64 + h64.transpose(0, 1))
    sym_err = (h64 - h64.transpose(0, 1)).abs().amax()
    evals_h, _, eh_ok, _, _ = _device_sym_eigh_jacobi(h_sym, sweeps=sweeps, tol=tol)
    h_spd_ok = (
        in_fin
        & eh_ok
        & (sym_err <= 1e-8 * h64.abs().amax().clamp_min(1e-300))
        & (evals_h.amin() > 0.0)
        & (evals_h.amin() > 1e-12 * evals_h.amax().clamp_min(1e-300))
    )

    eye_m = torch.eye(m, device=dev, dtype=torch.float64)
    eye_p = torch.eye(p, device=dev, dtype=torch.float64)
    k_inv, ok_k, res_k = _device_solve_verified(h_sym, eye_m, tol=tol, require_spd=True)
    schur_raw = c64 @ k_inv @ c64.transpose(0, 1)
    schur_s = 0.5 * (schur_raw + schur_raw.transpose(0, 1))
    d_inv, ok_d, res_d = _device_solve_verified(schur_s, eye_p, tol=tol, require_spd=True)

    x_star = (k_inv @ c64.transpose(0, 1) @ d_inv @ b64).reshape(-1)
    b_flat = b64.reshape(-1)
    quad_h = (x_star * (h_sym @ x_star)).sum()
    quad_d = (b_flat * (d_inv @ b_flat)).sum()
    feas_err = (c64 @ x_star - b_flat).abs().amax()
    b_norm = b_flat.abs().amax()
    quad_ok = (
        torch.isfinite(x_star).all()
        & torch.isfinite(quad_h)
        & torch.isfinite(quad_d)
        & ((quad_h - quad_d).abs() <= max(tol, 1e-7) * (1.0 + quad_d.abs()))
    )
    feas_ok = torch.where(b_norm > 0.0, feas_err <= tol * b_norm, feas_err <= tol)
    ok = h_spd_ok & ok_k & ok_d & quad_ok & feas_ok
    return {
        "x_star": torch.where(ok, x_star, torch.zeros_like(x_star)),
        "quad_h": quad_h,
        "quad_d": quad_d,
        "feasibility_err": feas_err,
        "residual": torch.maximum(res_k, res_d),
        "ok": ok,
    }


@torch.no_grad()
def fit_protected_skill_graft_v73(
    x_source_fit: torch.Tensor,
    x_target_fit: torch.Tensor,
    t_logits_fit: torch.Tensor,
    s_logits_fit: torch.Tensor,
    n_skill_fit: int,
    cfg: SkillPortConfigV73,
    *,
    u_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Steps 2 + 3: Align carrier `U`, extract generalized-Rayleigh skill subspace (`UR15`/`UR16`),
    and generate both the `ker(B)` protected candidate (explicitly auditing strict `B θ == 0` vs
    approximate protection, B11!) and the canonically sorted Pareto `lambda`-sweep candidates
    (checking BOTH FP64 and deployed-dtype Pareto monotonicity, B12!)."""
    if x_source_fit.ndim != 2 or x_target_fit.ndim != 2 or t_logits_fit.ndim != 2 or s_logits_fit.ndim != 2:
        raise ValueError("All fit inputs must be 2D tensors")
    n_fit = int(x_target_fit.shape[0])
    if n_fit < 2:
        raise ValueError(f"Fit split must contain at least 2 observations (skill + base), got {n_fit}")
    _check_int(n_skill_fit, "n_skill_fit", min_val=1, max_val=n_fit - 1)
    if (
        int(x_source_fit.shape[0]) != n_fit
        or int(t_logits_fit.shape[0]) != n_fit
        or int(s_logits_fit.shape[0]) != n_fit
    ):
        raise ValueError("Fit tensors must share identical observation count")
    if int(t_logits_fit.shape[1]) != int(s_logits_fit.shape[1]) or int(t_logits_fit.shape[1]) < 2:
        raise ValueError("Event logits must share identical width >= 2")

    dev = x_target_fit.device
    dep_dt = x_target_fit.dtype
    k_ev = int(t_logits_fit.shape[1]) - 1
    d_b = int(x_target_fit.shape[1])
    if u_override is not None:
        if u_override.ndim != 2 or int(u_override.shape[0]) != d_b or int(u_override.shape[1]) != cfg.carrier_rank:
            raise ValueError(
                f"u_override must have shape ({d_b}, {cfg.carrier_rank}), got {tuple(u_override.shape)}"
            )
    cfg.validate(target_hidden_size=d_b, num_events=k_ev)

    if u_override is not None:
        u_proj = u_override.to(device=dev, dtype=dep_dt)
        ok_align = torch.isfinite(u_proj).all()
        align_resid = torch.zeros((), device=dev, dtype=torch.float64)
        polar_orth_def = torch.zeros((), device=dev, dtype=torch.float64)
        y_eig_res = torch.zeros((), device=dev, dtype=torch.float64)
        actual_align_mode = "u_override"
    else:
        al = align_cross_architecture_carrier_v73(
            x_source_fit, x_target_fit, t_logits_fit, s_logits_fit, n_skill_fit, cfg
        )
        u_proj = al["u_proj"]
        ok_align = al["ok"]
        align_resid = al["align_residual"]
        polar_orth_def = al["polar_orth_defect"]
        y_eig_res = al["y_eig_residual"]
        actual_align_mode = str(al["actual_alignment_mode"])

    r = cfg.carrier_rank
    h_fit = x_target_fit @ u_proj

    a_mat, y_vec = _build_fisher_event_design(
        h_fit[:n_skill_fit],
        t_logits_fit[:n_skill_fit],
        t_logits_fit[:n_skill_fit] - s_logits_fit[:n_skill_fit],
    )
    b_mat, _ = _build_fisher_event_design(
        h_fit[n_skill_fit:],
        s_logits_fit[n_skill_fit:],
        torch.zeros_like(s_logits_fit[n_skill_fit:]),
    )

    p_dim = int(a_mat.shape[1])
    eye_p = torch.eye(p_dim, device=dev, dtype=torch.float64)
    f_skill = 0.5 * (a_mat.transpose(0, 1) @ a_mat + (a_mat.transpose(0, 1) @ a_mat).transpose(0, 1))
    f_base = 0.5 * (b_mat.transpose(0, 1) @ b_mat + (b_mat.transpose(0, 1) @ b_mat).transpose(0, 1))
    g_vec = a_mat.transpose(0, 1) @ y_vec

    # Generalized Rayleigh Skill Subspace (`UR15` `whitenedRayleigh` & `UR16` `kyFanIsolation`)
    h_reg = f_base + float(cfg.base_whiten_eta) * eye_p
    d_base, q_base, ok_eb, res_eb, orth_eb = _device_sym_eigh_jacobi(
        h_reg, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
    )
    ok_pos = d_base.amin() >= 0.5 * float(cfg.base_whiten_eta)
    r_whiten = (q_base * d_base.clamp_min(0.5 * float(cfg.base_whiten_eta)).rsqrt().unsqueeze(0)) @ q_base.transpose(0, 1)
    c_whiten = 0.5 * (r_whiten @ f_skill @ r_whiten + (r_whiten @ f_skill @ r_whiten).transpose(0, 1))
    rayleigh_vals, v_ray, ok_er, res_er, orth_er = _device_sym_eigh_jacobi(
        c_whiten, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
    )

    k_sub = cfg.subspace_dim
    k_basis = r_whiten @ v_ray[:, :k_sub]
    sub_orth_def = (k_basis.transpose(0, 1) @ h_reg @ k_basis - torch.eye(k_sub, device=dev, dtype=torch.float64)).abs().amax()
    ky_fan_trace = rayleigh_vals[:k_sub].sum()

    jacobi_ok = ok_eb & ok_pos & ok_er & (sub_orth_def <= max(1e-6, 10.0 * cfg.eig_tol))
    base_ok = ok_align & jacobi_ok & torch.isfinite(h_fit).all()

    candidates: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    max_solve_res = torch.zeros((), device=dev, dtype=torch.float64)
    ker_b_strict_ok = torch.zeros((), device=dev, dtype=torch.bool)
    fit_nullspace_ok = torch.ones((), device=dev, dtype=torch.bool)
    nullspace_cand_idx = -1
    eig_res_max = torch.maximum(torch.maximum(y_eig_res, res_eb), res_er)

    # Candidate 0 (optional): Protected `ker(B)` Projection (`UR17`/`UR18`/`UR25`/`UR29`, B11, R2-06, R2-12!)
    if cfg.include_nullspace_candidate:
        nullspace_cand_idx = 0
        d_fb, q_fb, ok_fb, res_fb, _ = _device_sym_eigh_jacobi(
            f_base, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
        )
        eig_res_max = torch.maximum(eig_res_max, res_fb)
        null_mask = (d_fb <= float(cfg.nullspace_tol)).to(torch.float64)
        p_null = (q_fb * null_mask.unsqueeze(0)) @ q_fb.transpose(0, 1)
        lhs_null = p_null @ f_skill @ p_null + (eye_p - p_null) + float(cfg.solve_reg) * p_null
        rhs_null = p_null @ g_vec
        d_null, ok_sn, res_sn = _device_solve_verified(
            lhs_null, rhs_null, tol=cfg.solve_tol, require_spd=(cfg.solve_reg > 0.0)
        )
        theta_null = (p_null @ d_null).reshape(-1)
        c_null = theta_null.reshape(r, k_ev).to(dep_dt)
        theta_null_dep = c_null.to(torch.float64).reshape(-1)
        b_null_norm = torch.sqrt((b_mat @ theta_null_dep).square().sum().clamp_min(0.0))
        base_delta_max = (h_fit[n_skill_fit:].to(dep_dt) @ c_null).abs().amax()
        ker_b_strict_ok = (
            ok_align
            & ok_fb
            & ok_sn
            & (b_null_norm == 0.0)
            & (base_delta_max == 0.0)
            & (cfg.nullspace_tol == 0.0)
            & (cfg.solve_reg == 0.0)
        )
        # R2-06: Default label is conservative `approx_ker_B_protected`; exporter promotes to
        # `ker_B_protected` ONLY when `ker_b_strict_verified == 1` AND validation base KL == 0!
        cand_name = "approx_ker_B_protected"
        fit_nullspace_ok = ok_fb & ok_sn & torch.isfinite(c_null).all()
        cand_ok = base_ok & fit_nullspace_ok
        candidates.append((cand_name, torch.where(cand_ok, c_null, torch.zeros_like(c_null)), cand_ok, theta_null))
        # R2-12: Always propagate failed optional solve residual (never hide under 0!)
        max_solve_res = torch.maximum(max_solve_res, res_sn)

    # Candidates 1..L: Canonically sorted Pareto `lambda`-Sweep (`UR20`/`UR21`/`UR22`, B12 & R2-07!)
    sorted_lambdas = tuple(sorted(float(x) for x in cfg.lambda_grid))
    k_fs_k = k_basis.transpose(0, 1) @ f_skill @ k_basis
    k_fb_k = k_basis.transpose(0, 1) @ f_base @ k_basis
    k_g = k_basis.transpose(0, 1) @ g_vec
    eye_k = torch.eye(k_sub, device=dev, dtype=torch.float64)

    # Precompute exact skill/base softmax weights for R2-07 actual deployed-matmul Pareto response costs
    t_s64 = t_logits_fit[:n_skill_fit].to(torch.float64)
    s_s64 = s_logits_fit[:n_skill_fit].to(torch.float64)
    s_b64 = s_logits_fit[n_skill_fit:].to(torch.float64)
    p_sk_fit = F.softmax(t_s64 - t_s64.amax(dim=-1, keepdim=True), dim=-1)
    p_ba_fit = F.softmax(s_b64 - s_b64.amax(dim=-1, keepdim=True), dim=-1)
    target_diff_sk = t_s64 - s_s64
    h_fit_dep_s = h_fit[:n_skill_fit].to(dep_dt)
    h_fit_dep_b = h_fit[n_skill_fit:].to(dep_dt)
    zero_rem_s = torch.zeros((n_skill_fit, 1), device=dev, dtype=torch.float64)
    zero_rem_b = torch.zeros((n_fit - n_skill_fit, 1), device=dev, dtype=torch.float64)

    pareto_fp64_skill: List[torch.Tensor] = []
    pareto_fp64_base: List[torch.Tensor] = []
    pareto_dep_skill: List[torch.Tensor] = []
    pareto_dep_base: List[torch.Tensor] = []
    pareto_all_ok = torch.ones((), device=dev, dtype=torch.bool)

    for lam in sorted_lambdas:
        lhs_l = k_fs_k + lam * k_fb_k + float(cfg.solve_reg) * eye_k
        a_sol, ok_sl, res_sl = _device_solve_verified(
            lhs_l, k_g, tol=cfg.solve_tol, require_spd=(cfg.solve_reg > 0.0)
        )
        theta_l = (k_basis @ a_sol).reshape(-1)
        c_l = theta_l.reshape(r, k_ev).to(dep_dt)
        cand_ok = base_ok & ok_sl & torch.isfinite(c_l).all()
        pareto_all_ok = pareto_all_ok & cand_ok
        candidates.append((f"pareto_lam_{lam:g}", torch.where(cand_ok, c_l, torch.zeros_like(c_l)), cand_ok, theta_l))
        # B23: NEVER zero out failed solve residuals!
        max_solve_res = torch.maximum(max_solve_res, res_sl)

        # Exact FP64 Pareto quadratic objectives (`UR21`)
        pareto_fp64_skill.append((y_vec.reshape(-1) - a_mat @ theta_l).square().sum())
        pareto_fp64_base.append((b_mat @ theta_l).square().sum())
        # R2-07: Actual deployed-matmul Pareto Fisher responses `(h_fit_dep @ c_l)`!
        dep_ds = torch.cat(((h_fit_dep_s @ c_l).to(torch.float64), zero_rem_s), dim=1) - target_diff_sk
        dep_ds_c = dep_ds - (p_sk_fit * dep_ds).sum(dim=-1, keepdim=True)
        pareto_dep_skill.append((p_sk_fit * dep_ds_c.square()).sum(dim=-1).mean())
        dep_db = torch.cat(((h_fit_dep_b @ c_l).to(torch.float64), zero_rem_b), dim=1)
        dep_db_c = dep_db - (p_ba_fit * dep_db).sum(dim=-1, keepdim=True)
        pareto_dep_base.append((p_ba_fit * dep_db_c.square()).sum(dim=-1).mean())

    pareto_fp64_mono = pareto_all_ok
    pareto_dep_mono = pareto_all_ok
    for i in range(len(sorted_lambdas) - 1):
        if sorted_lambdas[i] < sorted_lambdas[i + 1]:
            pareto_fp64_mono = pareto_fp64_mono & (
                (pareto_fp64_base[i + 1] <= pareto_fp64_base[i] + 1e-9 * (1.0 + pareto_fp64_base[i].abs()))
                & (pareto_fp64_skill[i] <= pareto_fp64_skill[i + 1] + 1e-9 * (1.0 + pareto_fp64_skill[i + 1].abs()))
            )
            pareto_dep_mono = pareto_dep_mono & (
                (pareto_dep_base[i + 1] <= pareto_dep_base[i] + 1e-12 * (1.0 + pareto_dep_base[i].abs()))
                & (pareto_dep_skill[i] <= pareto_dep_skill[i + 1] + 1e-12 * (1.0 + pareto_dep_skill[i + 1].abs()))
            )

    fit_all_ok = base_ok & fit_nullspace_ok & pareto_all_ok
    return {
        "u_proj": u_proj,
        "candidates": candidates,
        "nullspace_candidate_idx": nullspace_cand_idx,
        "actual_alignment_mode": actual_align_mode,
        "rayleigh_vals": rayleigh_vals,
        "ky_fan_trace": ky_fan_trace,
        "A_design": a_mat,
        "y_design": y_vec,
        "B_design": b_mat,
        "F_skill": f_skill,
        "F_base": f_base,
        "fit_ok": fit_all_ok,
        "fit_align_ok": ok_align,
        "fit_jacobi_ok": jacobi_ok,
        "fit_nullspace_ok": fit_nullspace_ok,
        "fit_pareto_all_ok": pareto_all_ok,
        "ker_b_strict_verified": ker_b_strict_ok,
        "align_residual": align_resid,
        "polar_orth_defect": polar_orth_def,
        "eigen_residual": eig_res_max,
        "orthogonality_defect": torch.maximum(torch.maximum(orth_eb, orth_er), sub_orth_def),
        "solver_residual": max_solve_res,
        "pareto_fp64_monotone": pareto_fp64_mono,
        "pareto_deployed_monotone": pareto_dep_mono,
    }


# =============================================================================
# 4. Step 4 — Deployed-Precision Verification, Rollback & Obstruction Bounds
# =============================================================================


@torch.no_grad()
def verify_and_select_skill_graft_v73(
    x_target_val: torch.Tensor,
    t_logits_val: torch.Tensor,
    s_logits_val: torch.Tensor,
    n_skill_val: int,
    fit_result: Mapping[str, Any],
    cfg: SkillPortConfigV73,
    *,
    event_token_ids: torch.Tensor,
    target_vocab_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Step 4a — Evaluate every candidate in ACTUAL deployed precision on validation split and
    select the optimal passing candidate purely on device (B14: checks achieved drop
    `inc_skill - sk_t >= min_skill_kl_drop` directly, NEVER absorbed at `5e15`; R2-04: validates
    `event_token_ids` and gates acceptance fail-closed!), rolling back BOTH `U` and `C` to exact
    zeros if no candidate passes!"""
    dev = x_target_val.device
    dep_dt = x_target_val.dtype
    u_proj: torch.Tensor = fit_result["u_proj"]
    candidates: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = fit_result["candidates"]
    r = int(u_proj.shape[1])

    # R2-04: Validate event_token_ids inside standalone selection (rejects negatives, duplicates, OOB!)
    _, ev_ids_ok = _validate_event_ids_device(
        event_token_ids.to(device=dev),
        vocab_size=target_vocab_size,
        require_strictly_lt_v_minus_1=(target_vocab_size is not None),
    )

    inc_skill = score_event_logits_f64(t_logits_val[:n_skill_val], s_logits_val[:n_skill_val])
    inc_base = score_event_logits_f64(s_logits_val[n_skill_val:], s_logits_val[n_skill_val:])

    adapter = SkillPortAdapterV73(
        int(x_target_val.shape[1]),
        r,
        event_token_ids,
        vocab_size=target_vocab_size,
        device=dev,
        dtype=dep_dt,
    )
    adapter.u_proj.copy_(u_proj)

    skill_kls: List[torch.Tensor] = []
    skill_los: List[torch.Tensor] = []
    skill_his: List[torch.Tensor] = []
    base_kls: List[torch.Tensor] = []
    base_los: List[torch.Tensor] = []
    base_his: List[torch.Tensor] = []
    base_shift_eqs: List[torch.Tensor] = []
    flags: List[torch.Tensor] = []
    c_stack_list: List[torch.Tensor] = []
    theta_stack_list: List[torch.Tensor] = []

    for _, c_mat, c_ok, theta_f64 in candidates:
        adapter.c_head.copy_(c_mat)
        cand_logits = adapter.apply_to_event_logits(x_target_val, s_logits_val)
        sc_s = score_event_logits_f64(t_logits_val[:n_skill_val], cand_logits[:n_skill_val])
        sc_b = score_event_logits_f64(s_logits_val[n_skill_val:], cand_logits[n_skill_val:])

        row_fin = (
            torch.isfinite(sc_s["kl"])
            & torch.isfinite(sc_s["lower"])
            & torch.isfinite(sc_s["upper"])
            & torch.isfinite(sc_b["kl"])
            & torch.isfinite(sc_b["lower"])
            & torch.isfinite(sc_b["upper"])
        )
        bounds_ok = (
            (sc_s["lower"] <= sc_s["kl"])
            & (sc_s["kl"] <= sc_s["upper"])
            & (sc_b["lower"] <= sc_b["kl"])
            & (sc_b["kl"] <= sc_b["upper"])
        )
        skill_kls.append(sc_s["kl"])
        skill_los.append(sc_s["lower"])
        skill_his.append(sc_s["upper"])
        base_kls.append(sc_b["kl"])
        base_los.append(sc_b["lower"])
        base_his.append(sc_b["upper"])
        base_shift_eqs.append(sc_b["shift_equivalent"])
        flags.append(c_ok & row_fin & bounds_ok)
        c_stack_list.append(c_mat)
        theta_stack_list.append(theta_f64)

    sk_t = torch.stack(skill_kls)
    sk_lo_t = torch.stack(skill_los)
    sk_hi_t = torch.stack(skill_his)
    bk_t = torch.stack(base_kls)
    bk_lo_t = torch.stack(base_los)
    bk_hi_t = torch.stack(base_his)
    b_sh_t = torch.stack(base_shift_eqs)
    fl_t = torch.stack(flags)
    all_c = torch.stack(c_stack_list)
    all_theta = torch.stack(theta_stack_list)

    # B14: Check achieved improvement directly (NEVER `sk_t <= inc - drop` which absorbs drop at 5e15!)
    achieved_drop = inc_skill["kl"] - sk_t
    if cfg.min_skill_kl_drop > 0.0:
        skill_ok = torch.isfinite(achieved_drop) & (achieved_drop >= float(cfg.min_skill_kl_drop)) & (sk_t < inc_skill["kl"])
    else:
        skill_ok = torch.isfinite(achieved_drop) & (achieved_drop >= 0.0)

    # B01: When `max_base_kl_budget == 0.0`, additionally require exact shift equivalence!
    if cfg.max_base_kl_budget == 0.0:
        base_ok = (bk_t == 0.0) & (b_sh_t >= 0.5)
    else:
        base_ok = bk_t <= float(cfg.max_base_kl_budget)

    accepted = fl_t & skill_ok & base_ok & ev_ids_ok
    cost = torch.where(accepted, sk_t, torch.full_like(sk_t, torch.inf))
    best_idx = cost.argmin().reshape(1)
    any_accepted = accepted.any()

    # Atomic zero-corruption rollback: sanitize BOTH `U` and `C` on rejection!
    u_committed = torch.where(any_accepted, u_proj, torch.zeros_like(u_proj))
    c_proposed = all_c.index_select(0, best_idx)[0]
    c_committed = torch.where(any_accepted, c_proposed, torch.zeros_like(c_proposed))
    theta_proposed = all_theta.index_select(0, best_idx)[0]
    theta_committed = torch.where(any_accepted, theta_proposed, torch.zeros_like(theta_proposed))

    adapter.u_proj.copy_(u_committed)
    adapter.c_head.copy_(c_committed)

    # B19: Report BOTH exact validation menu minimum AND conservative validation menu lower bound!
    alpha = float(cfg.obstruction_alpha)
    menu_exact_vals = torch.cat(
        ((inc_skill["kl"] + alpha * inc_base["kl"]).reshape(1), sk_t + alpha * bk_t),
        dim=0,
    )
    menu_lb_vals = torch.cat(
        ((inc_skill["lower"] + alpha * inc_base["lower"]).reshape(1), sk_lo_t + alpha * bk_lo_t),
        dim=0,
    )
    val_menu_exact_min = menu_exact_vals.amin().clamp_min(0.0)
    val_menu_lb = torch.minimum(menu_lb_vals.amin().clamp_min(0.0), val_menu_exact_min)

    return {
        "adapter": adapter,
        "u_committed": u_committed,
        "c_committed": c_committed,
        "theta_committed": theta_committed,
        "accepted": any_accepted,
        "event_ids_valid": ev_ids_ok,
        "selected_idx": best_idx[0],
        "incumbent_val_skill": inc_skill,
        "incumbent_val_base": inc_base,
        "cand_val_skill_kl": sk_t,
        "cand_val_skill_lo": sk_lo_t,
        "cand_val_skill_hi": sk_hi_t,
        "cand_val_base_kl": bk_t,
        "cand_val_base_lo": bk_lo_t,
        "cand_val_base_hi": bk_hi_t,
        "cand_flags": fl_t,
        "val_menu_exact_min": val_menu_exact_min,
        "val_menu_lb": val_menu_lb,
    }


@torch.no_grad()
def compute_portability_obstructions_v73(
    a_design: torch.Tensor,
    y_design: torch.Tensor,
    b_design: torch.Tensor,
    t_logits_skill: torch.Tensor,
    s_logits_skill: torch.Tensor,
    *,
    c_s_factor: torch.Tensor,
    c_b_factor: torch.Tensor,
    osc_max_skill: torch.Tensor,
    p_min_skill: torch.Tensor,
    carrier_rank: int,
    alpha: float = 1.0,
    theta_radius_cap: Optional[torch.Tensor] = None,
    deployed_dual_remainder_rho: Optional[torch.Tensor] = None,
    deployed_rank_remainder_rho: Optional[torch.Tensor] = None,
    fiber_ids: Optional[torch.Tensor] = None,
    num_fibers: Optional[int] = None,
    cfg: Optional[SkillPortConfigV73] = None,
) -> Dict[str, torch.Tensor]:
    """Step 4b — Compute individually scoped Module #37 portability obstruction floors (B15–B19):
      1. `l_dual_bounded_affine` (`bounded_affine_carrier_ball`, `UR23`/`UR26` Eq. 5.2):
         builds Jacobi pseudo-inverse orthogonal residual `w = Y - D theta_pinv`, subtracts
         `2 * M * ‖D^T w‖` for explicit radius `M`, and folds `UR26` deployed rounding remainder `rho`!
         If `theta_radius_cap` is omitted and `‖D^T w‖ > 1e-12 * ‖Y‖`, conservatively returns `0.0`!
      2. `l_rank_observable` (`rank_bounded_observable`, `UR27` `incrementRankFloor`):
         shift-stable paired centering (`B16`) + scale-normalized Ky Fan (`1e-100` safe!) +
         `UR26` deployed rounding remainder (`B17`)!
      3. `l_collision_fiber` (`fixed_state_partition`, `UR28` `collisionFiberFloor`, ZERO `.item()`):
         conservative downward rounding so identical rows ALWAYS return exact `0.0` (`B18`)!"""
    dev = a_design.device
    sweeps = 16 if cfg is None else cfg.jacobi_sweeps
    eig_tol = 1e-7 if cfg is None else cfg.eig_tol

    # 1. `L_dual` (`UR23`/`UR26`, B15 & B17): Jacobi pseudo-inverse orthogonal dual witness
    sq_cs = torch.sqrt(c_s_factor.to(torch.float64).clamp_min(0.0))
    sq_cb = torch.sqrt((float(alpha) * c_b_factor.to(torch.float64)).clamp_min(0.0))
    d_joint = torch.cat((sq_cs * a_design, sq_cb * b_design), dim=0)
    y_joint = torch.cat(
        (sq_cs * y_design.reshape(-1), torch.zeros((b_design.shape[0],), device=dev, dtype=torch.float64)),
        dim=0,
    )
    gram_d = d_joint.transpose(0, 1) @ d_joint
    ev_d, q_d, ok_ed, _, _ = _device_sym_eigh_jacobi(gram_d, sweeps=sweeps, tol=eig_tol)
    d_max = ev_d.amax().clamp_min(0.0)
    keep_d = (ev_d > 1e-12 * d_max) & (ev_d > 0.0)
    inv_ev_d = torch.where(keep_d, 1.0 / ev_d.clamp_min(1e-300), torch.zeros_like(ev_d))
    theta_pinv = (q_d * inv_ev_d.unsqueeze(0)) @ (q_d.transpose(0, 1) @ (d_joint.transpose(0, 1) @ y_joint))
    w_dual = y_joint - d_joint @ theta_pinv
    dual_orth_norm = torch.sqrt((d_joint.transpose(0, 1) @ w_dual).square().sum().clamp_min(0.0))
    y_norm = torch.sqrt(y_joint.square().sum().clamp_min(0.0))

    if theta_radius_cap is None:
        # B15 & R2-09: Unconstrained `inf_theta ||D theta - y||^2` requires EXACT orthogonality
        # `||D^T w|| == 0.0` (any nonzero residual gives `-inf`, conservatively clamped to `0.0`!).
        m_cap = torch.zeros((), device=dev, dtype=torch.float64)
        dual_domain_ok = dual_orth_norm == 0.0
    else:
        m_cap = theta_radius_cap.to(device=dev, dtype=torch.float64).clamp_min(0.0)
        dual_domain_ok = torch.ones((), device=dev, dtype=torch.bool)

    orth_fp_margin = 64.0 * float(d_joint.shape[0] + d_joint.shape[1]) * _FP64_EPS * d_joint.abs().amax() * w_dual.abs().amax()
    raw_dual = (
        2.0 * (w_dual * y_joint).sum()
        - w_dual.square().sum()
        - 2.0 * m_cap * (dual_orth_norm + orth_fp_margin)
    ).clamp_min(0.0)
    # B17 & R2-10: Apply UR26 `jointOverlapFloor` deployed rounding remainder + conservative downward rounding
    rho_d = (
        torch.zeros((), device=dev, dtype=torch.float64)
        if deployed_dual_remainder_rho is None
        else deployed_dual_remainder_rho.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    )
    adj_dual = (torch.sqrt(raw_dual) - rho_d).clamp_min(0.0).square() * (1.0 - 64.0 * _FP64_EPS)
    l_dual = torch.where(ok_ed & dual_domain_ok & torch.isfinite(adj_dual), adj_dual, torch.zeros_like(adj_dual))

    # 2. `L_rank` (`UR27`, B16, B17 & R2-10): Shift-stable paired centering + scale-normalized Ky Fan
    n_obs = int(t_logits_skill.shape[0])
    t64 = t_logits_skill.to(torch.float64)
    s64 = s_logits_skill.to(torch.float64)
    # Subtract per-row min of each matrix BEFORE differencing so `[1e16+4]*6` becomes `[0]*6`!
    t_rel = t64 - t64.amin(dim=-1, keepdim=True)
    s_rel = s64 - s64.amin(dim=-1, keepdim=True)
    diff_ts = t_rel - s_rel
    diff_s = diff_ts - diff_ts.amin(dim=-1, keepdim=True)
    diff_centered = diff_s - diff_s.mean(dim=-1, keepdim=True)
    gram_diff = (diff_centered.transpose(0, 1) @ diff_centered) / float(max(1, n_obs))
    tail_lb, _ = _gpu_ky_fan_tail_lower_bound(gram_diff, carrier_rank, sweeps=sweeps, eig_tol=eig_tol)
    raw_rank = (_phi_minus_stable(osc_max_skill) * p_min_skill.to(torch.float64).clamp_min(0.0) * tail_lb).clamp_min(0.0)
    rho_r = (
        torch.zeros((), device=dev, dtype=torch.float64)
        if deployed_rank_remainder_rho is None
        else deployed_rank_remainder_rho.to(device=dev, dtype=torch.float64).clamp_min(0.0)
    )
    l_rank = (torch.sqrt(raw_rank) - rho_r).clamp_min(0.0).square() * (1.0 - 64.0 * _FP64_EPS)

    # 3. `L_collision` (`UR28`, B18 & R2-11): ZERO `.item()`, exact identical-fiber detection (handles 10,000+
    #    identical rows -> exact 0.0!) + conservative multiplicative downward rounding (`*(1 - 64*K*eps_64)`!)
    if fiber_ids is not None:
        f_idx = fiber_ids.to(device=dev, dtype=torch.int64).reshape(-1)
        if int(f_idx.shape[0]) != n_obs:
            raise ValueError(f"fiber_ids length ({int(f_idx.shape[0])}) must equal n_obs ({n_obs})")
        k_fibers = n_obs if num_fibers is None else _check_int(num_fibers, "num_fibers", min_val=1)
        f_valid = (f_idx >= 0) & (f_idx < k_fibers)
        safe_f = torch.where(f_valid, f_idx, torch.zeros_like(f_idx))
        t_sh = t64 - t64.amax(dim=-1, keepdim=True)
        k_cols = int(t_sh.shape[1])
        safe_f_exp = safe_f.unsqueeze(1).expand(-1, k_cols)
        t_f_min = torch.full((k_fibers, k_cols), torch.inf, device=dev, dtype=torch.float64)
        t_f_max = torch.full((k_fibers, k_cols), -torch.inf, device=dev, dtype=torch.float64)
        t_f_min.scatter_reduce_(0, safe_f_exp, t_sh, reduce="amin", include_self=False)
        t_f_max.scatter_reduce_(0, safe_f_exp, t_sh, reduce="amax", include_self=False)
        fiber_identical = (t_f_max - t_f_min).abs().amax(dim=-1) == 0.0
        row_fiber_identical = fiber_identical.index_select(0, safe_f)

        p_t = F.softmax(t_sh, dim=-1)
        inv_n = 1.0 / float(max(1, n_obs))
        w_i = torch.full((n_obs,), inv_n, device=dev, dtype=torch.float64)
        w_f = torch.zeros((k_fibers,), device=dev, dtype=torch.float64)
        w_f.scatter_add_(0, safe_f, w_i)
        m_num = torch.zeros((k_fibers, k_cols), device=dev, dtype=torch.float64)
        m_num.scatter_add_(0, safe_f_exp, w_i.unsqueeze(1) * p_t)
        m_bar = m_num / w_f.clamp_min(1e-300).unsqueeze(1)
        m_at_i = m_bar.index_select(0, safe_f).clamp_min(1e-300)
        p_spread = (p_t - m_at_i).abs().amax(dim=-1)
        lp_i = torch.log(p_t.clamp_min(1e-300))
        lm_i = torch.log(m_at_i)
        row_kl = _safe_bregman_kl_terms(lp_i, lm_i).sum(dim=-1).clamp_min(0.0)
        k_c = float(k_cols)
        # First-order FP64 softmax/barycenter rounding envelope: `|delta(p - m)| <= O(K * eps_64)`
        # induces `|delta KL| <= O(K * eps_64 * sqrt(KL)) + O(K * eps_64 * KL)` (R2-11).
        coll_slack = (
            64.0 * k_c * _FP64_EPS * row_kl
            + 16.0 * k_c * _FP64_EPS * torch.sqrt(row_kl.clamp_min(0.0))
            + 64.0 * k_c * (_FP64_EPS ** 2)
        )
        row_kl_safe = torch.where(
            row_fiber_identical | (p_spread <= 16.0 * k_c * _FP64_EPS),
            torch.zeros_like(row_kl),
            (row_kl - coll_slack).clamp_min(0.0),
        )
        raw_coll = (w_i * row_kl_safe).sum().clamp_min(0.0)
        l_coll = torch.where(f_valid.all(), raw_coll, torch.full_like(raw_coll, float("nan")))
    else:
        l_coll = torch.full((), float("nan"), device=dev, dtype=torch.float64)

    return {
        "l_dual_bounded_affine": l_dual,
        "l_dual_orth_norm": dual_orth_norm,
        "l_dual_theta_radius_cap": m_cap,
        "l_rank_observable": l_rank,
        "l_collision_fiber": l_coll,
    }


@torch.no_grad()
def graft_into_ffn_down_v73(
    down_proj: nn.Linear,
    ffn_hidden_fit: torch.Tensor,
    delta_residual_target_skill: torch.Tensor,
    n_skill_fit: int,
    *,
    base_lambda: float = 10.0,
    solve_reg: float = 1e-6,
    solve_tol: float = 1e-7,
) -> Dict[str, torch.Tensor]:
    """Atomic zero-backprop FFN down-projection carrier graft (§5.14, B13):
    - Solves the exact documented sum-of-squares objective
      `min_{ΔW} ‖H_s ΔW^T - ΔR_s‖_F^2 + λ ‖H_b ΔW^T‖_F^2 + reg ‖ΔW‖_F^2` (no silent averaging!).
    - Builds candidate `w_cand = (w_orig + dw).to(orig_dtype)` WITHOUT mutating `down_proj.weight`!
    - Verifies `w_cand.isfinite().all()` AND measures ACTUAL deployed forward response
      `F.linear(x, w_cand) - F.linear(x, w_orig)`, rejecting both `Inf` overflow and
      rounding-absorbed zero updates (`eps/4`)!
    - Commits atomically via `torch.where(commit_ok, w_cand, w_orig)`."""
    _check_float(base_lambda, "base_lambda", min_val=0.0, strict_min=False)
    _check_float(solve_reg, "solve_reg", min_val=0.0, strict_min=False)
    _check_float(solve_tol, "solve_tol", min_val=0.0, strict_min=True)
    n_tot = int(ffn_hidden_fit.shape[0])
    _check_int(n_skill_fit, "n_skill_fit", min_val=1, max_val=max(1, n_tot - 1))

    w_orig = down_proj.weight.detach().clone()
    b_orig = None if down_proj.bias is None else down_proj.bias.detach().clone()
    orig_dt = w_orig.dtype
    dev = w_orig.device

    h_s_dep = ffn_hidden_fit[:n_skill_fit].to(device=dev, dtype=orig_dt)
    h_b_dep = ffn_hidden_fit[n_skill_fit:].to(device=dev, dtype=orig_dt)
    h_s = h_s_dep.to(torch.float64)
    h_b = h_b_dep.to(torch.float64)
    dr_s = delta_residual_target_skill.to(device=dev, dtype=torch.float64)
    d_ff = int(h_s.shape[1])

    # Exact documented sum-of-squares normal equations (B13C)
    lhs = (
        h_s.transpose(0, 1) @ h_s
        + float(base_lambda) * (h_b.transpose(0, 1) @ h_b)
        + float(solve_reg) * torch.eye(d_ff, device=dev, dtype=torch.float64)
    )
    rhs = h_s.transpose(0, 1) @ dr_s
    dw_t, ok_solve, resid = _device_solve_verified(lhs, rhs, tol=solve_tol, require_spd=(solve_reg > 0.0))

    # Build candidate weight WITHOUT mutating `down_proj.weight` (B13A, B13B & R2-08)
    w_cand = (w_orig.to(torch.float64) + dw_t.transpose(0, 1)).to(orig_dt)
    b_fin = torch.ones((), device=dev, dtype=torch.bool) if b_orig is None else torch.isfinite(b_orig).all()
    w_cand_fin = torch.isfinite(w_cand).all() & torch.isfinite(w_orig).all() & b_fin
    w_safe_eval = torch.where(w_cand_fin, w_cand, w_orig)

    # R2-08 CRITICAL: Include actual `down_proj.bias` in ALL deployed forward evaluations!
    y_s_old = F.linear(h_s_dep, w_orig, b_orig).to(torch.float64)
    y_s_new = F.linear(h_s_dep, w_safe_eval, b_orig).to(torch.float64)
    y_b_old = F.linear(h_b_dep, w_orig, b_orig).to(torch.float64)
    y_b_new = F.linear(h_b_dep, w_safe_eval, b_orig).to(torch.float64)

    actual_ds = y_s_new - y_s_old
    actual_db = y_b_new - y_b_old
    orig_skill_mse = dr_s.square().mean()
    actual_skill_mse = (actual_ds - dr_s).square().mean()
    actual_base_drift_mse = actual_db.square().mean()

    outputs_fin = (
        torch.isfinite(y_s_old).all()
        & torch.isfinite(y_s_new).all()
        & torch.isfinite(y_b_old).all()
        & torch.isfinite(y_b_new).all()
        & torch.isfinite(actual_skill_mse)
        & torch.isfinite(actual_base_drift_mse)
    )
    # Require genuine deployed improvement (rejects `eps/4` and large-bias absorbed updates where actual_ds == 0!)
    nonzero_target = orig_skill_mse > 0.0
    improved = torch.where(nonzero_target, actual_skill_mse < orig_skill_mse, actual_skill_mse == 0.0)
    commit_ok = ok_solve & w_cand_fin & outputs_fin & improved

    # Atomic conditional commit (retains exact `w_orig` on any failure/overflow/absorption!)
    down_proj.weight.copy_(torch.where(commit_ok, w_cand, w_orig))

    final_skill_mse = torch.where(commit_ok, actual_skill_mse, orig_skill_mse)
    final_base_mse = torch.where(commit_ok, actual_base_drift_mse, torch.zeros_like(actual_base_drift_mse))
    return {
        "ok": commit_ok.to(torch.float64),
        "solve_residual": resid,
        "skill_mse": final_skill_mse,
        "base_drift_mse": final_base_mse,
        "orig_skill_mse": orig_skill_mse,
    }


def _validate_split_tensors(
    name: str,
    x_tgt: torch.Tensor,
    t_log: torch.Tensor,
    s_log: torch.Tensor,
    n_skill: int,
    *,
    expected_d_b: int,
    expected_k_all: int,
    expected_dev: torch.device,
    expected_dtype: torch.dtype,
) -> None:
    """Strict fail-closed split tensor validator (B22): checks shapes, counts, device, and dtype."""
    if x_tgt.ndim != 2 or t_log.ndim != 2 or s_log.ndim != 2:
        raise ValueError(f"{name} tensors must all be 2D")
    n_rows = int(x_tgt.shape[0])
    if n_rows < 2:
        raise ValueError(f"{name} split must contain >= 2 observations (skill + base), got {n_rows}")
    _check_int(n_skill, f"n_skill_{name}", min_val=1, max_val=n_rows - 1)
    if int(t_log.shape[0]) != n_rows or int(s_log.shape[0]) != n_rows:
        raise ValueError(
            f"{name} observation counts mismatch: x={n_rows}, t={int(t_log.shape[0])}, s={int(s_log.shape[0])}"
        )
    if int(x_tgt.shape[1]) != expected_d_b:
        raise ValueError(f"{name} target width ({int(x_tgt.shape[1])}) != fit width ({expected_d_b})")
    if int(t_log.shape[1]) != expected_k_all or int(s_log.shape[1]) != expected_k_all:
        raise ValueError(
            f"{name} event widths ({int(t_log.shape[1])}, {int(s_log.shape[1])}) != fit width ({expected_k_all})"
        )
    if x_tgt.device != expected_dev or t_log.device != expected_dev or s_log.device != expected_dev:
        raise ValueError(f"{name} tensors must all reside on device {expected_dev}")
    if x_tgt.dtype != expected_dtype:
        raise ValueError(f"{name} target feature dtype ({x_tgt.dtype}) != fit dtype ({expected_dtype})")


def _fisher_var_of_perturbation(ref_logits: torch.Tensor, delta_full: torch.Tensor) -> torch.Tensor:
    """Compute exact mean Fisher variance `(1/N) sum_i Var_{p_i}(delta_i)` directly without adding
    `delta_full` onto `ref_logits` (prevents `2^36 + 2^-17` / `2^52 + 1` absorption, R2-10!)."""
    z64 = ref_logits.to(torch.float64)
    p = F.softmax(z64 - z64.amax(dim=-1, keepdim=True), dim=-1)
    d64 = delta_full.to(torch.float64)
    d_c = d64 - (p * d64).sum(dim=-1, keepdim=True)
    return (p * d_c.square()).sum(dim=-1).mean().clamp_min(0.0)


@torch.no_grad()
def run_unified_skill_porting_pipeline_v73(
    x_source_fit: torch.Tensor,
    x_target_fit: torch.Tensor,
    t_logits_fit: torch.Tensor,
    s_logits_fit: torch.Tensor,
    n_skill_fit: int,
    x_target_val: torch.Tensor,
    t_logits_val: torch.Tensor,
    s_logits_val: torch.Tensor,
    n_skill_val: int,
    x_target_test: torch.Tensor,
    t_logits_test: torch.Tensor,
    s_logits_test: torch.Tensor,
    n_skill_test: int,
    event_token_ids: torch.Tensor,
    cfg: SkillPortConfigV73,
    *,
    target_vocab_size: Optional[int] = None,
    fiber_ids_fit: Optional[torch.Tensor] = None,
    num_fibers_fit: Optional[int] = None,
    u_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Complete end-to-end 4-step GPU-native Module #37 cross-architecture skill-porting pipeline
    with full split validation (B22), mandatory `target_vocab_size` & `1 <= K_ev <= V - 2`
    event-ID validation (B06, R2-04), full deployed rounding remainders incl. final logit addition
    (B17, R2-10), strict obstruction consistency (R2-10, R2-11), and per-stage audit flags (B23, R2-12)."""
    if target_vocab_size is None:
        raise ValueError(
            "target_vocab_size must be provided (>= 3) so event_token_ids upper bounds and "
            "1 <= K_ev <= target_vocab_size - 2 are fail-closed validated"
        )
    if x_source_fit.ndim != 2 or x_target_fit.ndim != 2 or t_logits_fit.ndim != 2 or s_logits_fit.ndim != 2:
        raise ValueError("All fit tensors must be 2D")
    dev = x_target_fit.device
    dep_dt = x_target_fit.dtype
    d_b = int(x_target_fit.shape[1])
    k_all = int(t_logits_fit.shape[1])
    k_ev = k_all - 1
    if x_source_fit.device != dev:
        raise ValueError(f"x_source_fit device ({x_source_fit.device}) != x_target_fit device ({dev})")

    _validate_split_tensors(
        "fit", x_target_fit, t_logits_fit, s_logits_fit, n_skill_fit,
        expected_d_b=d_b, expected_k_all=k_all, expected_dev=dev, expected_dtype=dep_dt,
    )
    _validate_split_tensors(
        "val", x_target_val, t_logits_val, s_logits_val, n_skill_val,
        expected_d_b=d_b, expected_k_all=k_all, expected_dev=dev, expected_dtype=dep_dt,
    )
    _validate_split_tensors(
        "test", x_target_test, t_logits_test, s_logits_test, n_skill_test,
        expected_d_b=d_b, expected_k_all=k_all, expected_dev=dev, expected_dtype=dep_dt,
    )
    _, ev_ids_ok = _validate_event_ids_device(
        event_token_ids.to(device=dev), vocab_size=target_vocab_size, require_strictly_lt_v_minus_1=True
    )
    if int(event_token_ids.shape[0]) != k_ev:
        raise ValueError(f"event_token_ids length ({int(event_token_ids.shape[0])}) != event width - 1 ({k_ev})")
    cfg.validate(target_hidden_size=d_b, num_events=k_ev)

    fit_res = fit_protected_skill_graft_v73(
        x_source_fit, x_target_fit, t_logits_fit, s_logits_fit, n_skill_fit, cfg, u_override=u_override
    )
    # Propagate event-ID validity cleanly into candidate flags (B06 & R2-04)
    fit_res_gated = dict(fit_res)
    fit_res_gated["candidates"] = [
        (name, c_mat, c_ok & ev_ids_ok, th) for name, c_mat, c_ok, th in fit_res["candidates"]
    ]
    sel_res = verify_and_select_skill_graft_v73(
        x_target_val,
        t_logits_val,
        s_logits_val,
        n_skill_val,
        fit_res_gated,
        cfg,
        event_token_ids=event_token_ids.to(device=dev),
        target_vocab_size=target_vocab_size,
    )
    adapter: SkillPortAdapterV73 = sel_res["adapter"]

    val_committed_logits = adapter.apply_to_event_logits(x_target_val, s_logits_val)
    val_skill_post = score_event_logits_f64(t_logits_val[:n_skill_val], val_committed_logits[:n_skill_val])
    val_base_post = score_event_logits_f64(s_logits_val[n_skill_val:], val_committed_logits[n_skill_val:])

    test_skill_pre = score_event_logits_f64(t_logits_test[:n_skill_test], s_logits_test[:n_skill_test])
    test_base_pre = score_event_logits_f64(s_logits_test[n_skill_test:], s_logits_test[n_skill_test:])
    test_committed_logits = adapter.apply_to_event_logits(x_target_test, s_logits_test)
    test_skill_post = score_event_logits_f64(t_logits_test[:n_skill_test], test_committed_logits[:n_skill_test])
    test_base_post = score_event_logits_f64(s_logits_test[n_skill_test:], test_committed_logits[n_skill_test:])

    # Fit-split committed evaluation + UR26 deployed-rounding remainder (B17 & R2-10!)
    fit_committed_logits = adapter.apply_to_event_logits(x_target_fit, s_logits_fit)
    fit_skill_post = score_event_logits_f64(t_logits_fit[:n_skill_fit], fit_committed_logits[:n_skill_fit])
    fit_base_post = score_event_logits_f64(s_logits_fit[n_skill_fit:], fit_committed_logits[n_skill_fit:])

    h_fit_dep = x_target_fit @ adapter.u_proj
    delta_exact_f64 = h_fit_dep.to(torch.float64) @ adapter.c_head.to(torch.float64)
    # R2-10: Capture BOTH deployed matmul rounding AND final incumbent logit-addition rounding!
    s_fit64 = s_logits_fit.to(torch.float64)
    delta_realized = fit_committed_logits[:, :k_ev] - s_fit64[:, :k_ev]
    round_err = delta_realized - delta_exact_f64
    round_pad = torch.cat((round_err, torch.zeros((int(x_target_fit.shape[0]), 1), device=dev, dtype=torch.float64)), dim=1)
    r_skill_var = _fisher_var_of_perturbation(t_logits_fit[:n_skill_fit], round_pad[:n_skill_fit])
    r_base_var = _fisher_var_of_perturbation(s_logits_fit[n_skill_fit:], round_pad[n_skill_fit:])
    c_s_min = _phi_minus_stable(fit_skill_post["osc_max"])
    c_b_min = _phi_minus_stable(fit_base_post["osc_max"])
    eps_dep = float(torch.finfo(dep_dt).eps)
    dep_scale_pad = math.sqrt(float(k_ev)) * eps_dep * (
        h_fit_dep.to(torch.float64).abs().amax() * adapter.c_head.to(torch.float64).abs().amax() + 1.0
    )
    rho_dual_dep = (
        torch.sqrt((c_s_min * r_skill_var + float(cfg.obstruction_alpha) * c_b_min * r_base_var).clamp_min(0.0))
        + dep_scale_pad
    )
    rho_rank_dep = torch.sqrt((c_s_min * r_skill_var).clamp_min(0.0)) + dep_scale_pad

    theta_dep_norm = torch.sqrt(sel_res["c_committed"].to(torch.float64).square().sum().clamp_min(0.0))
    obs_res = compute_portability_obstructions_v73(
        fit_res["A_design"],
        fit_res["y_design"],
        fit_res["B_design"],
        t_logits_fit[:n_skill_fit],
        s_logits_fit[:n_skill_fit],
        c_s_factor=c_s_min,
        c_b_factor=c_b_min,
        osc_max_skill=fit_skill_post["osc_max"],
        p_min_skill=fit_skill_post["p_min"],
        carrier_rank=int(adapter.carrier_rank),
        alpha=cfg.obstruction_alpha,
        theta_radius_cap=theta_dep_norm + 1.0,
        deployed_dual_remainder_rho=rho_dual_dep,
        deployed_rank_remainder_rho=rho_rank_dep,
        fiber_ids=fiber_ids_fit,
        num_fibers=num_fibers_fit,
        cfg=cfg,
    )

    # R2-10 & R2-11: Exact zero-slack obstruction consistency (NO `+ 1e-12` allowance!) + collision check!
    fit_joint_kl = fit_skill_post["kl"] + float(cfg.obstruction_alpha) * fit_base_post["kl"]
    obs_valid = (
        (obs_res["l_dual_bounded_affine"] <= fit_joint_kl)
        & (obs_res["l_rank_observable"] <= fit_skill_post["kl"])
        & (sel_res["val_menu_lb"] <= sel_res["val_menu_exact_min"])
    )
    if fiber_ids_fit is not None:
        obs_valid = (
            obs_valid
            & torch.isfinite(obs_res["l_collision_fiber"])
            & (obs_res["l_collision_fiber"] <= fit_skill_post["kl"])
        )

    summary_keys = (
        "accepted",
        "selected_candidate_idx",
        "event_ids_valid",
        "fit_ok",
        "fit_align_ok",
        "fit_jacobi_ok",
        "fit_nullspace_ok",
        "fit_pareto_all_ok",
        "fit_pareto_fp64_monotone",
        "fit_pareto_deployed_monotone",
        "ker_b_strict_verified",
        "obstruction_valid",
        "val_skill_kl_pre",
        "val_skill_kl_post",
        "val_achieved_skill_drop",
        "val_skill_lower",
        "val_skill_upper",
        "val_base_kl_post",
        "val_base_lower",
        "val_base_upper",
        "val_base_shift_equivalent",
        "test_skill_kl_pre",
        "test_skill_kl_post",
        "test_skill_lower",
        "test_skill_upper",
        "test_skill_range_upper",
        "test_base_kl_pre",
        "test_base_kl_post",
        "test_base_lower",
        "test_base_upper",
        "test_base_range_upper",
        "test_skill_osc_max",
        "test_base_osc_max",
        "fit_skill_kl_post",
        "fit_base_kl_post",
        "fit_ky_fan_isolation_trace",
        "fit_align_residual",
        "fit_polar_orth_defect",
        "fit_eigen_residual",
        "fit_orthogonality_defect",
        "fit_solver_residual",
        "obstruction_fit_dual_bounded_affine",
        "obstruction_fit_dual_theta_radius_cap",
        "obstruction_fit_dual_osc_skill_cap",
        "obstruction_fit_dual_osc_base_cap",
        "obstruction_fit_rank_observable",
        "obstruction_fit_collision_fiber",
        "obstruction_val_finite_menu_lb",
        "obstruction_val_finite_menu_exact_min",
    )
    device_summary = torch.stack(
        [
            sel_res["accepted"].to(torch.float64),
            sel_res["selected_idx"].to(torch.float64),
            ev_ids_ok.to(torch.float64),
            fit_res["fit_ok"].to(torch.float64),
            fit_res["fit_align_ok"].to(torch.float64),
            fit_res["fit_jacobi_ok"].to(torch.float64),
            fit_res["fit_nullspace_ok"].to(torch.float64),
            fit_res["fit_pareto_all_ok"].to(torch.float64),
            fit_res["pareto_fp64_monotone"].to(torch.float64),
            fit_res["pareto_deployed_monotone"].to(torch.float64),
            fit_res["ker_b_strict_verified"].to(torch.float64),
            obs_valid.to(torch.float64),
            sel_res["incumbent_val_skill"]["kl"],
            val_skill_post["kl"],
            sel_res["incumbent_val_skill"]["kl"] - val_skill_post["kl"],
            val_skill_post["lower"],
            val_skill_post["upper"],
            val_base_post["kl"],
            val_base_post["lower"],
            val_base_post["upper"],
            val_base_post["shift_equivalent"],
            test_skill_pre["kl"],
            test_skill_post["kl"],
            test_skill_post["lower"],
            test_skill_post["upper"],
            test_skill_post["range_upper"],
            test_base_pre["kl"],
            test_base_post["kl"],
            test_base_post["lower"],
            test_base_post["upper"],
            test_base_post["range_upper"],
            test_skill_post["osc_max"],
            test_base_post["osc_max"],
            fit_skill_post["kl"],
            fit_base_post["kl"],
            fit_res["ky_fan_trace"],
            fit_res["align_residual"],
            fit_res["polar_orth_defect"],
            fit_res["eigen_residual"],
            fit_res["orthogonality_defect"],
            fit_res["solver_residual"],
            obs_res["l_dual_bounded_affine"],
            obs_res["l_dual_theta_radius_cap"],
            fit_skill_post["osc_max"],
            fit_base_post["osc_max"],
            obs_res["l_rank_observable"],
            obs_res["l_collision_fiber"],
            sel_res["val_menu_lb"],
            sel_res["val_menu_exact_min"],
        ]
    )
    return {
        "adapter": adapter,
        "device_summary": device_summary,
        "summary_keys": summary_keys,
        "candidate_names": tuple(name for name, _, _, _ in fit_res["candidates"]),
        "nullspace_candidate_idx": int(fit_res.get("nullspace_candidate_idx", -1)),
        "actual_alignment_mode": fit_res["actual_alignment_mode"],
        "deployed_dtype": str(adapter.u_proj.dtype),
        "adapter_params": int(adapter.u_proj.numel() + adapter.c_head.numel()),
        "collision_evaluated": fiber_ids_fit is not None,
    }


def export_skill_port_report_dict(
    raw_result: Mapping[str, Any],
    *,
    source_meta: Mapping[str, Any],
    target_meta: Mapping[str, Any],
    port_cfg: SkillPortConfigV73,
    device: torch.device,
    mode_label: str,
    seed: int,
    extra_notes: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Single post-pipeline host readout exporting `device_summary` into strict RFC-8259 JSON
    with strict fail-closed per-stage gating (B14, B18, B19, B23)."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    vals = [float(x) for x in raw_result["device_summary"].detach().to("cpu").tolist()]
    keys = raw_result["summary_keys"]
    collision_eval = bool(raw_result.get("collision_evaluated", False))

    metrics: Dict[str, Any] = {}
    all_required_finite = True
    nonfinite_keys: List[str] = []
    for k, v in zip(keys, vals):
        if k == "obstruction_fit_collision_fiber" and not collision_eval:
            metrics[k] = None
            continue
        if not math.isfinite(v):
            all_required_finite = False
            nonfinite_keys.append(k)
            metrics[k] = None
        else:
            metrics[k] = v

    metrics["all_metrics_finite"] = all_required_finite
    metrics["nonfinite_metric_keys"] = nonfinite_keys
    metrics["deployed_dtype"] = str(raw_result["deployed_dtype"])
    metrics["actual_alignment_mode"] = str(raw_result.get("actual_alignment_mode", port_cfg.alignment_mode))
    metrics["adapter_params"] = int(raw_result["adapter_params"])

    cand_names = raw_result.get("candidate_names", ())
    null_idx = int(raw_result.get("nullspace_candidate_idx", -1))
    # R2-12: Reflect ACTUAL committed adapter state independently of unrelated nonfinite metrics!
    accepted_flag = bool(metrics["accepted"] is not None and metrics["accepted"] >= 0.5)
    if accepted_flag and metrics["selected_candidate_idx"] is not None and len(cand_names) > 0:
        sel_i = int(round(metrics["selected_candidate_idx"]))
        if 0 <= sel_i < len(cand_names):
            if sel_i == null_idx:
                # R2-06: NEVER label `ker_B_protected` unless strict kernel verification PASSED!
                strict_ok = bool(
                    metrics["ker_b_strict_verified"] is not None
                    and metrics["ker_b_strict_verified"] >= 0.5
                    and metrics["val_base_kl_post"] is not None
                    and metrics["val_base_kl_post"] == 0.0
                    and metrics["val_base_shift_equivalent"] is not None
                    and metrics["val_base_shift_equivalent"] >= 0.5
                    and port_cfg.nullspace_tol == 0.0
                    and port_cfg.solve_reg == 0.0
                )
                metrics["selected_candidate_name"] = "ker_B_protected" if strict_ok else "approx_ker_B_protected"
            else:
                metrics["selected_candidate_name"] = cand_names[sel_i]
        else:
            metrics["selected_candidate_name"] = "unknown"
    else:
        metrics["selected_candidate_name"] = "incumbent_zero_rollback"

    # B23 & R2-12: Separate auditable status flags for rollback safety, numerical validity, obstruction validity, & acceptance
    numerical_valid = bool(
        all_required_finite
        and metrics["event_ids_valid"] >= 0.5
        and metrics["fit_ok"] >= 0.5
        and metrics["fit_align_ok"] >= 0.5
        and metrics["fit_jacobi_ok"] >= 0.5
        and metrics["fit_nullspace_ok"] >= 0.5
        and metrics["fit_pareto_all_ok"] >= 0.5
        and metrics["fit_pareto_fp64_monotone"] >= 0.5
    )
    if accepted_flag:
        if all_required_finite:
            if port_cfg.min_skill_kl_drop > 0.0:
                skill_drop_ok = bool(
                    metrics["val_achieved_skill_drop"] >= port_cfg.min_skill_kl_drop
                    and metrics["val_skill_kl_post"] < metrics["val_skill_kl_pre"]
                )
            else:
                skill_drop_ok = bool(metrics["val_achieved_skill_drop"] >= 0.0)
            if port_cfg.max_base_kl_budget == 0.0:
                base_budget_ok = bool(
                    metrics["val_base_kl_post"] == 0.0 and metrics["val_base_shift_equivalent"] >= 0.5
                )
            else:
                base_budget_ok = bool(metrics["val_base_kl_post"] <= port_cfg.max_base_kl_budget)
        else:
            skill_drop_ok = False
            base_budget_ok = False
    else:
        skill_drop_ok = True
        base_budget_ok = bool(metrics["val_base_kl_post"] is not None and metrics["val_base_kl_post"] == 0.0)

    sandwiches_ok = bool(
        all_required_finite
        and metrics["val_skill_lower"] <= metrics["val_skill_kl_post"] <= metrics["val_skill_upper"]
        and metrics["val_base_lower"] <= metrics["val_base_kl_post"] <= metrics["val_base_upper"]
        and metrics["test_skill_lower"] <= metrics["test_skill_kl_post"] <= metrics["test_skill_upper"]
        and metrics["test_base_lower"] <= metrics["test_base_kl_post"] <= metrics["test_base_upper"]
    )
    obstruction_valid = bool(all_required_finite and metrics["obstruction_valid"] >= 0.5)
    cert_valid = bool(numerical_valid and sandwiches_ok and skill_drop_ok and base_budget_ok and obstruction_valid)

    metrics["numerical_valid"] = numerical_valid
    metrics["sandwiches_valid"] = sandwiches_ok
    metrics["skill_drop_gate_valid"] = skill_drop_ok
    metrics["base_budget_gate_valid"] = base_budget_ok
    metrics["obstruction_gate_valid"] = obstruction_valid
    metrics["rollback_safe"] = bool((not accepted_flag) and all_required_finite and metrics["val_base_kl_post"] == 0.0)
    metrics["certificate_valid"] = cert_valid
    # R2-07: Explicitly distinguish certified FP64 UR21 convexity from separately reported deployed-matmul monotonicity
    metrics["pareto_certificate_scope"] = (
        "certificate_valid_certifies_fp64_UR21_convex_monotonicity; "
        "fit_pareto_deployed_monotone_reports_actual_deployed_matmul_monotonicity_separately"
    )
    metrics["obstruction_scopes"] = {
        "obstruction_fit_dual_bounded_affine": "bounded_affine_carrier_ball_on_fit_split",
        "obstruction_fit_rank_observable": "rank_bounded_observable_on_fit_split",
        "obstruction_fit_collision_fiber": (
            "fixed_state_partition_on_fit_split" if collision_eval else "not_evaluated"
        ),
        "obstruction_val_finite_menu_lb": "finite_menu_lower_bound_on_val_split",
        "obstruction_val_finite_menu_exact_min": "finite_menu_exact_minimum_on_val_split",
    }

    notes_dict: Dict[str, Any] = {"schema": UNIFIED_SKILL_PORT_SCHEMA_V73}
    if extra_notes is not None:
        notes_dict.update(dict(extra_notes))
    provenance = ev73.build_provenance_metadata(
        device=device,
        teacher_config=dict(source_meta),
        student_config={"target": dict(target_meta), "port_config": asdict(port_cfg)},
        seeds={"main": seed},
        student_path_label=mode_label,
        extra_dependency_files=(
            Path(__file__).resolve(),
            _THIS_DIR.parent.parent / "Chord" / "UnifiedRepresentationAndSkillTransportV73.lean",
        ),
        notes=notes_dict,
    )
    report = {
        "schema_version": UNIFIED_SKILL_PORT_SCHEMA_V73,
        "mode": mode_label,
        "five_lane_ledger": compute_five_lane_unification_ledger(),
        "metrics": metrics,
        "provenance": provenance,
    }
    ev73.assert_strict_rfc8259_json(report)
    return report


# =============================================================================
# 5. Faithful Cross-Architecture Miniature Pair (Tiled Causal + Doc Isolation!)
# =============================================================================


def _compute_segment_ids_device(doc_ids: Optional[torch.Tensor], bsz: int, seq_len: int, dev: torch.device) -> torch.Tensor:
    """Compute contiguous per-document segment IDs `[B, T]` natively on device (handles reused
    doc labels like `[7, 7, 3, 7]` -> `[0, 0, 1, 2]` with ZERO `.item()` / `nonzero`!)."""
    if doc_ids is None:
        return torch.zeros((bsz, seq_len), device=dev, dtype=torch.int64)
    if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, seq_len):
        raise ValueError(f"doc_ids must have shape ({bsz}, {seq_len}), got {tuple(doc_ids.shape)}")
    d = doc_ids.to(device=dev, dtype=torch.int64)
    is_start = torch.ones((bsz, seq_len), device=dev, dtype=torch.int64)
    if seq_len > 1:
        is_start[:, 1:] = (d[:, 1:] != d[:, :-1]).to(torch.int64)
    return torch.cumsum(is_start, dim=1) - 1


class MiniGatedDeltaLayerV73(nn.Module):
    """Causal GatedDeltaNet linear-recurrent state layer with `doc_ids` state-reset isolation
    (`S_t = g_t S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T`, mirroring Qwen3.5)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.norm_w = nn.Parameter(torch.ones((hidden_size,), device=device, dtype=dtype))
        self.qkv = nn.Linear(hidden_size, 3 * num_heads * head_dim, bias=False, device=device, dtype=dtype)
        self.gate_proj = nn.Linear(hidden_size, 2 * num_heads, bias=False, device=device, dtype=dtype)
        self.out_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, *, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        seg_ids = _compute_segment_ids_device(doc_ids, bsz, seq_len, x.device)

        xn = _device_rms_norm(x, self.norm_w, 1e-6)
        qkv = self.qkv(xn).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = F.normalize(qkv[:, :, 0].to(acc_dt), dim=-1)
        k = F.normalize(qkv[:, :, 1].to(acc_dt), dim=-1)
        v = qkv[:, :, 2].to(acc_dt)
        gb = self.gate_proj(xn).to(acc_dt).reshape(bsz, seq_len, 2, self.num_heads)
        decay = torch.sigmoid(gb[:, :, 0]) * 0.9 + 0.05
        beta = torch.sigmoid(gb[:, :, 1])

        state = torch.zeros((bsz, self.num_heads, self.head_dim, self.head_dim), device=x.device, dtype=acc_dt)
        outs: List[torch.Tensor] = []
        for t_idx in range(seq_len):
            if t_idx > 0:
                same_seg = (seg_ids[:, t_idx] == seg_ids[:, t_idx - 1]).view(bsz, 1, 1, 1)
                state = torch.where(same_seg, state, torch.zeros_like(state))
            qt = q[:, t_idx]
            kt = k[:, t_idx]
            vt = v[:, t_idx]
            gt = decay[:, t_idx].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t_idx].unsqueeze(-1)
            pred = torch.einsum("bhde,bhe->bhd", state, kt)
            delta = bt * (vt - pred)
            state = gt * state + torch.einsum("bhd,bhe->bhde", delta, kt)
            outs.append(torch.einsum("bhde,bhe->bhd", state, qt))
        y = torch.stack(outs, dim=1).reshape(bsz, seq_len, self.num_heads * self.head_dim).to(x.dtype)
        return self.out_proj(y)


class MiniCausalGQALayerV73(nn.Module):
    """Strictly tiled (`q_chunk < T`) causal Grouped-Query Attention with `doc_ids` isolation
    and ZERO `0 * NaN` future/cross-doc leak (B20: ZERO `[B, H, T, T]` allocation!)."""

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.norm_w = nn.Parameter(torch.ones((hidden_size,), device=device, dtype=dtype))
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, *, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        dev = x.device
        acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        seg_ids = _compute_segment_ids_device(doc_ids, bsz, seq_len, dev)

        xn = _device_rms_norm(x, self.norm_w, 1e-6)
        q = self.q_proj(xn).reshape(bsz, seq_len, self.num_q_heads, self.head_dim).transpose(1, 2).to(acc_dt)
        k = self.k_proj(xn).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2).to(acc_dt)
        v = self.v_proj(xn).reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2).to(acc_dt)
        rep = self.num_q_heads // self.num_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        # B20: Zero nonfinite K/V BEFORE matmul so inaccessible future/cross-doc NaNs NEVER leak,
        # while propagating NaN ONLY when an allowed (causal & same-doc) key/value is nonfinite!
        kv_fin = torch.isfinite(k).all(dim=-1) & torch.isfinite(v).all(dim=-1)  # [B, H, T]
        k_zero = torch.where(kv_fin.unsqueeze(-1), k, torch.zeros_like(k))
        v_zero = torch.where(kv_fin.unsqueeze(-1), v, torch.zeros_like(v))

        scale = 1.0 / math.sqrt(float(self.head_dim))
        # Strictly sub-quadratic query chunk `q_chunk < seq_len` for all `seq_len > 1`!
        q_chunk = 1 if seq_len <= 1 else min(8, max(1, seq_len // 2))
        t_all = torch.arange(seq_len, device=dev, dtype=torch.int64)
        out_chunks: List[torch.Tensor] = []
        for q_lo in range(0, seq_len, q_chunk):
            q_hi = min(q_lo + q_chunk, seq_len)
            q_c = q[:, :, q_lo:q_hi, :]  # [B, H, C, D]
            q_pos = t_all[q_lo:q_hi].view(1, q_hi - q_lo, 1)
            allowed = (t_all.view(1, 1, seq_len) <= q_pos) & (
                seg_ids[:, q_lo:q_hi].unsqueeze(-1) == seg_ids.unsqueeze(1)
            )  # [B, C, T]
            allowed_h = allowed.unsqueeze(1)  # [B, 1, C, T]
            bad_allowed = (allowed_h & (~kv_fin).unsqueeze(2)).any(dim=-1)  # [B, H, C]

            scores = torch.matmul(q_c, k_zero.transpose(-1, -2)) * scale  # [B, H, C < T, T]
            scores = scores.masked_fill(~allowed_h, -torch.inf)
            attn = torch.where(allowed_h, F.softmax(scores, dim=-1), torch.zeros_like(scores))
            out_c = torch.matmul(attn, v_zero)  # [B, H, C, D]
            out_c = torch.where(bad_allowed.unsqueeze(-1), torch.full_like(out_c, float("nan")), out_c)
            out_chunks.append(out_c)

        out = torch.cat(out_chunks, dim=2).transpose(1, 2).reshape(bsz, seq_len, self.num_q_heads * self.head_dim)
        return self.o_proj(out.to(x.dtype))


class MiniSwiGLUFFNV73(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones((hidden_size,), device=device, dtype=dtype))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = _device_rms_norm(x, self.norm_w, 1e-6)
        act = F.silu(self.gate_proj(xn)) * self.up_proj(xn)
        return self.down_proj(act), act


class MiniHybridGatedDeltaSourceV73(nn.Module):
    """Faithful scaled Source Architecture A (Hybrid GatedDeltaNet + tiled GQA, width `d_A`,
    vocab `V_A`, mirroring Qwen3.5-0.8B) with `doc_ids` isolation & zero `[B, H, T, T]` allocs."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_size: int = 48,
        num_layers: int = 4,
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, device=device, dtype=dtype)
        with torch.no_grad():
            self.embed_tokens.weight.mul_(1.0 / math.sqrt(float(hidden_size)))
        self.mixers = nn.ModuleList(
            [
                MiniCausalGQALayerV73(hidden_size, 4, 2, hidden_size // 4, device=device, dtype=dtype)
                if (i % 2 == 1)
                else MiniGatedDeltaLayerV73(hidden_size, 4, hidden_size // 4, device=device, dtype=dtype)
                for i in range(num_layers)
            ]
        )
        self.ffns = nn.ModuleList(
            [MiniSwiGLUFFNV73(hidden_size, hidden_size * 2, device=device, dtype=dtype) for _ in range(num_layers)]
        )
        self.final_norm_w = nn.Parameter(torch.ones((hidden_size,), device=device, dtype=dtype))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)

    def forward_hidden(self, input_ids: torch.Tensor, *, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for mixer, ffn in zip(self.mixers, self.ffns):
            x = x + mixer(x, doc_ids=doc_ids)
            ffn_out, _ = ffn(x)
            x = x + ffn_out
        return _device_rms_norm(x, self.final_norm_w, 1e-6)


class MiniDenseAttentionTargetV73(nn.Module):
    """Faithful scaled Target Architecture B (Dense All-Attention tiled GQA, distinct width
    `d_B != d_A`, distinct tied vocab `V_B != V_A`, mirroring Qwen2.5-0.5B) with `doc_ids` isolation."""

    def __init__(
        self,
        vocab_size: int = 192,
        hidden_size: int = 32,
        num_layers: int = 4,
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, device=device, dtype=dtype)
        with torch.no_grad():
            self.embed_tokens.weight.mul_(1.0 / math.sqrt(float(hidden_size)))
        self.attns = nn.ModuleList(
            [
                MiniCausalGQALayerV73(hidden_size, 4, 2, hidden_size // 4, device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
        )
        self.ffns = nn.ModuleList(
            [MiniSwiGLUFFNV73(hidden_size, hidden_size * 2, device=device, dtype=dtype) for _ in range(num_layers)]
        )
        self.final_norm_w = nn.Parameter(torch.ones((hidden_size,), device=device, dtype=dtype))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
        self.lm_head.weight = self.embed_tokens.weight

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: Optional[torch.Tensor] = None,
        return_last_ffn_act: bool = False,
    ) -> Any:
        x = self.embed_tokens(input_ids)
        last_act: Optional[torch.Tensor] = None
        for attn, ffn in zip(self.attns, self.ffns):
            x = x + attn(x, doc_ids=doc_ids)
            ffn_out, act = ffn(x)
            x = x + ffn_out
            last_act = act
        h = _device_rms_norm(x, self.final_norm_w, 1e-6)
        if return_last_ffn_act:
            return h, last_act
        return h


# =============================================================================
# 6. Live HuggingFace L4 Cross-Architecture CLI (`--source-hf` -> `--target-hf`)
# =============================================================================


def _build_default_domain_prompts(domain: str, n_total: int, seed: int) -> Tuple[List[str], List[str]]:
    """Build strictly document-disjoint, aperiodic skill & base prompts for ANY `n_total >= 3` (B24):
    every prompt includes its unique item index `i` so zero fit/val/test overlap can ever occur!"""
    _check_int(n_total, "n_total", min_val=3, max_val=1000000)
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    skill_prompts: List[str] = []
    base_prompts: List[str] = []
    base_templates = (
        "In classical mechanics, the principle of least action states that the trajectory of",
        "The architectural history of coastal cities reflects centuries of maritime trade and",
        "When designing distributed storage engines, engineers balance write amplification against",
        "Photosynthesis converts solar radiation into chemical energy inside chloroplasts by",
        "Modern typography evolved from movable metal type into mathematical spline outlines",
        "Ocean currents transport thermal energy from equatorial latitudes toward polar basins",
    )
    for i in range(n_total):
        a = ((i * 37 + seed) % 899) + 100
        b = ((i * 53 + (seed // 7)) % 899) + 100
        if domain == "code":
            skill_prompts.append(f"# Case {i + 1}\ndef compute_{i}():\n    x = {a} + {b}\n    return x % 10  # result: ")
        else:
            skill_prompts.append(
                f"Problem {i + 1}: Compute the exact last decimal digit of ({a} * {b} + {i}). Answer: "
            )
        tpl = base_templates[i % len(base_templates)]
        base_prompts.append(f"[Doc {i + 1} seed={seed % 9973}] {tpl} section {i + 1} and")
    return skill_prompts, base_prompts


def _extract_model_revision(mod: Any) -> Optional[str]:
    """Extract actual model commit/revision string from an HF model or config (R2-13)."""
    cfg_obj = getattr(mod, "config", None)
    for obj in (cfg_obj, mod):
        if obj is None:
            continue
        for attr in ("_commit_hash", "commit_hash", "revision"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _extract_tokenizer_revision(tok: Any) -> Optional[str]:
    """Extract actual tokenizer commit/revision string from an HF tokenizer (R2-13)."""
    for attr in ("_commit_hash", "commit_hash", "revision"):
        val = getattr(tok, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    init_kw = getattr(tok, "init_kwargs", None)
    if isinstance(init_kw, Mapping):
        for k in ("_commit_hash", "commit_hash", "revision"):
            val = init_kw.get(k, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _resolve_digit_token_ids(
    tokenizer: Any,
    device: torch.device,
    *,
    sample_prompts: Optional[Sequence[str]] = None,
) -> Tuple[torch.Tensor, List[int]]:
    """Resolve 10 distinct standalone single-token decimal digit IDs `0..9` in `tokenizer` and
    (when `sample_prompts` are provided, B24 & R2-13!) verify continuation tokenization on ALL prompts."""
    ids: List[int] = []
    for d_str in "0123456789":
        toks = tokenizer.encode(d_str, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Digit {d_str!r} did not encode to a single token: {toks!r}")
        ids.append(int(toks[0]))
    if len(set(ids)) != 10:
        raise ValueError(f"Digit token IDs are not distinct: {ids!r}")
    if sample_prompts is not None:
        # R2-13: Validate EVERY prompt (skill + base), never just the first 4!
        for prompt in sample_prompts:
            base_ids = tokenizer.encode(prompt, add_special_tokens=False)
            for d_str, d_id in zip("0123456789", ids):
                ext_ids = tokenizer.encode(prompt + d_str, add_special_tokens=False)
                if ext_ids != base_ids + [d_id]:
                    raise ValueError(
                        f"Continuation tokenization mismatch for digit {d_str!r} on prompt {prompt!r}: "
                        f"expected suffix [{d_id}], got {ext_ids[len(base_ids):]!r}"
                    )
    return torch.tensor(ids, device=device, dtype=torch.int64), ids


@torch.no_grad()
def _collect_hf_anchor_features_and_events(
    hf_model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    event_token_ids: torch.Tensor,
    *,
    device: torch.device,
    vocab_chunk_size: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract final NON-PADDING endpoint hidden states `[N, d]` (handling BOTH left- and right-padding
    purely on device with ZERO `.item()` host sync + `.clone()` + `del` to free full `[B, T, d]`
    immediately, B24 & R2-13!) and exact `#786` chunked event logits `[N, 11]` WITHOUT ever invoking
    `lm_head` on full `[B, T, V]`!"""
    if len(prompts) == 0:
        raise ValueError("prompts must be non-empty")
    backbone = getattr(hf_model, "model", None)
    if backbone is None:
        backbone = getattr(hf_model, "transformer", None)
    if backbone is None:
        raise RuntimeError("HF model does not expose `.model` or `.transformer` hidden-only backbone")
    lm_head = hf_model.get_output_embeddings()
    w_head = lm_head.weight
    b_head = getattr(lm_head, "bias", None)
    max_ctx = getattr(getattr(hf_model, "config", None), "max_position_embeddings", None)

    h_list: List[torch.Tensor] = []
    z_list: List[torch.Tensor] = []
    for prompt in prompts:
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inp_raw = enc["input_ids"]
        inp = inp_raw.to(device)
        if inp.ndim != 2 or int(inp.shape[1]) < 1:
            raise ValueError(f"Prompt tokenized to empty sequence: {prompt!r}")
        t_len = int(inp.shape[1])
        if isinstance(max_ctx, int) and max_ctx > 0 and t_len > max_ctx:
            raise ValueError(f"Prompt length ({t_len}) exceeds model max_position_embeddings ({max_ctx})")
        attn_mask_raw = enc.get("attention_mask", None)
        if attn_mask_raw is not None:
            # Validate CPU tokenizer mask BEFORE moving to device (zero CUDA sync, FakeCUDA-safe!)
            if (
                isinstance(attn_mask_raw, torch.Tensor)
                and attn_mask_raw.device.type == "cpu"
                and not torch._subclasses.fake_tensor.is_fake(attn_mask_raw)
            ):
                if bool(((attn_mask_raw > 0).sum(dim=1) < 1).any()):
                    raise ValueError(f"Prompt has zero active attention_mask tokens: {prompt!r}")
            attn_mask = attn_mask_raw.to(device)
            active_mask = attn_mask > 0
            has_active = active_mask.any(dim=1)
            # R2-13: Pure-device last-active-index handles BOTH left-padding `[0,0,1,1]` -> 3 AND
            # right-padding `[1,1,0,0]` -> 1 with ZERO `.item()` / `aten._local_scalar_dense`!
            pos_idx = torch.arange(t_len, device=device, dtype=torch.int64).unsqueeze(0)
            last_idx = (active_mask.to(torch.int64) * pos_idx).amax(dim=1)
            out = backbone(input_ids=inp, attention_mask=attn_mask, use_cache=False, return_dict=True)
        else:
            has_active = torch.ones((int(inp.shape[0]),), device=device, dtype=torch.bool)
            last_idx = torch.full((int(inp.shape[0]),), t_len - 1, device=device, dtype=torch.int64)
            out = backbone(input_ids=inp, use_cache=False, return_dict=True)
        h_full = out.last_hidden_state
        batch_ar = torch.arange(int(inp.shape[0]), device=device, dtype=torch.int64)
        # B24 & R2-13: `.clone()` + `del out, h_full` frees `[B, T, d]` immediately; fail-closed NaN if all-pad!
        h_sel = h_full[batch_ar, last_idx, :].clone()
        h_last = torch.where(has_active.unsqueeze(-1), h_sel, torch.full_like(h_sel, float("nan")))
        del out, h_full
        z_ev = extract_chunked_event_logits_v73(
            h_last, w_head, event_token_ids, lm_head_bias=b_head, vocab_chunk_size=vocab_chunk_size
        )
        h_list.append(h_last)
        z_list.append(z_ev)
    return torch.cat(h_list, dim=0), torch.cat(z_list, dim=0)


def _hash_prompt_list(prompts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for p in prompts:
        b = p.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def _run_live_hf_skill_port(
    source_hf: str,
    target_hf: str,
    *,
    domain: str = "math",
    n_fit: int = 64,
    n_val: int = 32,
    n_test: int = 32,
    cfg: SkillPortConfigV73,
    output_json: Optional[str] = None,
    seed: int = 20260703,
) -> Dict[str, Any]:
    """Run live HuggingFace cross-architecture zero-backprop skill porting on L4/CUDA with
    complete pre-load validation (B21) and rich dataset/revision provenance (B24)."""
    # B21 & R2-12: Validate ALL parameters, split counts, local paths, AND event-count bounds (10 digits)
    # BEFORE importing or loading any checkpoint!
    source_hf = _validate_model_locator(source_hf, "source_hf")
    target_hf = _validate_model_locator(target_hf, "target_hf")
    if domain not in ("math", "code"):
        raise ValueError(f"domain must be 'math' or 'code', got {domain!r}")
    _check_int(n_fit, "n_fit", min_val=1, max_val=100000)
    _check_int(n_val, "n_val", min_val=1, max_val=100000)
    _check_int(n_test, "n_test", min_val=1, max_val=100000)
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    cfg.validate(num_events=10)

    n_tot = n_fit + n_val + n_test
    skill_p, base_p = _build_default_domain_prompts(domain, n_tot, seed)
    if len(set(skill_p)) != n_tot or len(set(base_p)) != n_tot:
        raise RuntimeError("Generated prompts failed disjointness check")

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tok_a = AutoTokenizer.from_pretrained(source_hf, trust_remote_code=False)
    tok_b = AutoTokenizer.from_pretrained(target_hf, trust_remote_code=False)
    mod_a = AutoModelForCausalLM.from_pretrained(source_hf, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    mod_b = AutoModelForCausalLM.from_pretrained(target_hf, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    t_load = time.perf_counter() - t0

    # R2-13: Validate continuation digit tokenization across ALL skill AND base prompts!
    all_prompts = list(skill_p) + list(base_p)
    ev_ids_a, ev_list_a = _resolve_digit_token_ids(tok_a, dev, sample_prompts=all_prompts)
    ev_ids_b, ev_list_b = _resolve_digit_token_ids(tok_b, dev, sample_prompts=all_prompts)

    def _split_pack(lo: int, hi: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        prompts = skill_p[lo:hi] + base_p[lo:hi]
        xa, za = _collect_hf_anchor_features_and_events(
            mod_a, tok_a, prompts, ev_ids_a, device=dev, vocab_chunk_size=cfg.vocab_chunk_size
        )
        xb, zb = _collect_hf_anchor_features_and_events(
            mod_b, tok_b, prompts, ev_ids_b, device=dev, vocab_chunk_size=cfg.vocab_chunk_size
        )
        return xa, xb, za, zb, (hi - lo)

    t1 = time.perf_counter()
    xa_fit, xb_fit, za_fit, zb_fit, ns_fit = _split_pack(0, n_fit)
    _, xb_val, za_val, zb_val, ns_val = _split_pack(n_fit, n_fit + n_val)
    _, xb_tst, za_tst, zb_tst, ns_tst = _split_pack(n_fit + n_val, n_tot)
    t_calib = time.perf_counter() - t1

    t2 = time.perf_counter()
    raw = run_unified_skill_porting_pipeline_v73(
        xa_fit, xb_fit, za_fit, zb_fit, ns_fit,
        xb_val, za_val, zb_val, ns_val,
        xb_tst, za_tst, zb_tst, ns_tst,
        ev_ids_b, cfg,
        target_vocab_size=int(mod_b.get_output_embeddings().weight.shape[0]),
    )
    t_port = time.perf_counter() - t2

    peak_alloc_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    peak_res_bytes = int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else 0
    src_model_rev = _extract_model_revision(mod_a)
    src_tok_rev = _extract_tokenizer_revision(tok_a)
    tgt_model_rev = _extract_model_revision(mod_b)
    tgt_tok_rev = _extract_tokenizer_revision(tok_b)
    split_prov = {
        "domain": domain,
        "n_fit": n_fit,
        "n_val": n_val,
        "n_test": n_test,
        "skill_prompts_sha256": _hash_prompt_list(skill_p),
        "base_prompts_sha256": _hash_prompt_list(base_p),
        "source_event_token_ids": ev_list_a,
        "target_event_token_ids": ev_list_b,
    }
    rev_prov = {
        "source_hf": source_hf,
        "source_model_revision": src_model_rev,
        "source_tokenizer_name": getattr(tok_a, "name_or_path", source_hf),
        "source_tokenizer_revision": src_tok_rev,
        "target_hf": target_hf,
        "target_model_revision": tgt_model_rev,
        "target_tokenizer_name": getattr(tok_b, "name_or_path", target_hf),
        "target_tokenizer_revision": tgt_tok_rev,
    }
    report = export_skill_port_report_dict(
        raw,
        source_meta={
            "hf_model": source_hf,
            "hidden_size": int(xa_fit.shape[1]),
            "vocab_size": int(mod_a.get_output_embeddings().weight.shape[0]),
            "model_commit": src_model_rev,
            "model_revision": src_model_rev,
            "tokenizer_name": getattr(tok_a, "name_or_path", source_hf),
            "tokenizer_revision": src_tok_rev,
            "splits": split_prov,
        },
        target_meta={
            "hf_model": target_hf,
            "hidden_size": int(xb_fit.shape[1]),
            "vocab_size": int(mod_b.get_output_embeddings().weight.shape[0]),
            "model_commit": tgt_model_rev,
            "model_revision": tgt_model_rev,
            "tokenizer_name": getattr(tok_b, "name_or_path", target_hf),
            "tokenizer_revision": tgt_tok_rev,
            "splits": split_prov,
        },
        port_cfg=cfg,
        device=dev,
        mode_label=f"live_hf_{domain}",
        seed=seed,
        extra_notes={"live_eval_spec": split_prov, "model_and_tokenizer_revisions": rev_prov},
    )
    report["timings_sec"] = {"load": t_load, "calibration": t_calib, "port_and_verify": t_port}
    report["vram_bytes"] = {"peak_allocated": peak_alloc_bytes, "peak_reserved": peak_res_bytes}
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


# =============================================================================
# 7. Exhaustive Self-Test (`--self-test`) & Scaled Cross-Arch Smoke (`--smoke`)
# =============================================================================


def _walk_tensors(obj: Any) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for it in obj:
            out.extend(_walk_tensors(it))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_walk_tensors(v))
    return out


def _make_synthetic_cross_arch_benchmark(
    *,
    dev: torch.device,
    dtype: torch.dtype,
    seed: int = 2026,
    n_fit: int = 64,
    n_val: int = 24,
    n_test: int = 24,
    seq_len: int = 8,
    v_a: int = 256,
    v_b: int = 192,
    d_a: int = 48,
    d_b: int = 32,
    k_ev: int = 10,
    vocab_chunk_size: int = 64,
) -> Dict[str, Any]:
    """Construct a faithful cross-architecture miniature pair (Hybrid GatedDeltaNet Source A
    `d_A=48, V_A=256` -> Dense All-Attention Target B `d_B=32, V_B=192`) carrying a genuine
    rank-4 transferable domain skill on `D_skill` separated from `D_base`."""
    torch.manual_seed(seed)
    src = MiniHybridGatedDeltaSourceV73(vocab_size=v_a, hidden_size=d_a, num_layers=4, device=dev, dtype=dtype).eval()
    tgt = MiniDenseAttentionTargetV73(vocab_size=v_b, hidden_size=d_b, num_layers=4, device=dev, dtype=dtype).eval()

    ev_a = torch.arange(1, 1 + k_ev, device=dev, dtype=torch.int64)
    ev_b = torch.arange(2, 2 + k_ev, device=dev, dtype=torch.int64)

    n_tot = n_fit + n_val + n_test
    half_v = min(v_a, v_b) // 2
    skill_ids = torch.randint(half_v, min(v_a, v_b), (n_tot, seq_len), device=dev, dtype=torch.int64)
    base_ids = torch.randint(k_ev + 4, half_v, (n_tot, seq_len), device=dev, dtype=torch.int64)

    with torch.no_grad():
        h_s_a = src.forward_hidden(skill_ids)[:, -1, :]
        h_b_a = src.forward_hidden(base_ids)[:, -1, :]
        h_s_b, ffn_s_b = tgt.forward_hidden(skill_ids, return_last_ffn_act=True)
        h_b_b, ffn_b_b = tgt.forward_hidden(base_ids, return_last_ffn_act=True)
        h_s_b = h_s_b[:, -1, :]
        h_b_b = h_b_b[:, -1, :]
        ffn_s_b = ffn_s_b[:, -1, :]
        ffn_b_b = ffn_b_b[:, -1, :]

        skill_lat = torch.randn((n_tot, 4), device=dev, dtype=torch.float64)
        proj_a = torch.randn((4, d_a), device=dev, dtype=torch.float64) * 0.85
        proj_b = torch.randn((4, d_b), device=dev, dtype=torch.float64) * 0.85
        skill_head = torch.randn((4, k_ev), device=dev, dtype=torch.float64) * 0.85
        h_s_a = (h_s_a.to(torch.float64) + skill_lat @ proj_a).to(dtype)
        h_s_b = (h_s_b.to(torch.float64) + skill_lat @ proj_b).to(dtype)

        z_s_a = extract_chunked_event_logits_v73(h_s_a, src.lm_head.weight, ev_a, vocab_chunk_size=vocab_chunk_size)
        z_b_a = extract_chunked_event_logits_v73(h_b_a, src.lm_head.weight, ev_a, vocab_chunk_size=vocab_chunk_size)
        z_s_b = extract_chunked_event_logits_v73(h_s_b, tgt.lm_head.weight, ev_b, vocab_chunk_size=vocab_chunk_size)
        z_b_b = extract_chunked_event_logits_v73(h_b_b, tgt.lm_head.weight, ev_b, vocab_chunk_size=vocab_chunk_size)

        z_s_b[:, :k_ev] = z_s_b[:, :k_ev] + 2.5
        z_s_a = z_s_b.clone()
        z_s_a[:, :k_ev] = z_s_a[:, :k_ev] + (skill_lat @ skill_head)

    def _cat_split(lo: int, hi: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return (
            torch.cat((h_s_a[lo:hi], h_b_a[lo:hi]), dim=0),
            torch.cat((h_s_b[lo:hi], h_b_b[lo:hi]), dim=0),
            torch.cat((z_s_a[lo:hi], z_b_a[lo:hi]), dim=0),
            torch.cat((z_s_b[lo:hi], z_b_b[lo:hi]), dim=0),
            hi - lo,
        )

    xa_f, xb_f, za_f, zb_f, ns_f = _cat_split(0, n_fit)
    xa_v, xb_v, za_v, zb_v, ns_v = _cat_split(n_fit, n_fit + n_val)
    xa_t, xb_t, za_t, zb_t, ns_t = _cat_split(n_fit + n_val, n_tot)
    return {
        "source": src,
        "target": tgt,
        "ev_a": ev_a,
        "ev_b": ev_b,
        "fit": (xa_f, xb_f, za_f, zb_f, ns_f),
        "val": (xa_v, xb_v, za_v, zb_v, ns_v),
        "test": (xa_t, xb_t, za_t, zb_t, ns_t),
        "ffn_act_fit": torch.cat((ffn_s_b[:n_fit], ffn_b_b[:n_fit]), dim=0),
    }


def _run_self_test() -> Dict[str, Any]:
    """Exhaustive Module #37 verification suite covering EVERY Round-1 finding `B01`–`B25`!"""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact Five-Lane Ledger (`UR01`)
    led = compute_five_lane_unification_ledger()
    assert led["qwen35_0p8b_params"] == 752393024
    assert led["qwen35_4b_cand4a_params"] == 3363952640
    assert led["qwen25_0p5b_params"] == 494032768
    assert led["qwen25_1p5b_params"] == 1543714304
    assert led["qwen25_3b_params"] == 3085938688
    assert led["qwen25_7b_params"] == 7615616512
    assert led["nemochonk_main_text_total_params"] == 95192439007
    assert led["nemochonk_main_text_active_params"] == 6759733471
    assert led["deepseek_v41_nominal_total_B"] == 748
    assert led["deepseek_v41_engram_scalar_params"] == 196613849600
    assert led["deepseek_v41_four_bank_1M_bytes"] == 880802304
    assert led["qwen38_flash_next_total_params"] == 179999981424
    assert led["qwen38_flash_next_active_params"] == 6671300480
    assert led["l4_q35_to_q25_principal_total_bytes"] == 2496963968
    assert led["l4_rank4_adapter_params"] == 3624

    # 2. Fail-closed config, rank, split, & path validation (B06, B07, B21, B22)
    for bad_fn in (
        lambda: SkillPortConfigV73(carrier_rank=0).validate(),
        lambda: SkillPortConfigV73(carrier_rank=True).validate(),  # type: ignore[arg-type]
        lambda: SkillPortConfigV73(carrier_rank=5).validate(target_hidden_size=4, num_events=4),
        lambda: SkillPortConfigV73(carrier_rank=2, subspace_dim=9).validate(target_hidden_size=4, num_events=4),
        lambda: SkillPortConfigV73(alignment_mode="bad_mode").validate(),
        lambda: SkillPortConfigV73(ridge_rho=0.0).validate(),
        lambda: SkillPortConfigV73(base_whiten_eta=float("nan")).validate(),
        lambda: SkillPortConfigV73(lambda_grid=()).validate(),
        lambda: SkillPortConfigV73(lambda_grid=(-1.0,)).validate(),
        lambda: SkillPortConfigV73(include_nullspace_candidate=1).validate(),  # type: ignore[arg-type]
        lambda: _check_int(1 << 80, "seed", min_val=0, max_val=_MAX_VALID_SEED),
        lambda: _validate_model_locator("/nonexistent/local/model_path_v73", "source_hf"),
        lambda: extract_chunked_event_logits_v73(
            torch.ones((2, 4), device=dev), torch.ones((2, 4), device=dev), torch.tensor([0], device=dev)
        ),
        lambda: streamed_full_vocab_kl_with_event_adapter_v73(
            torch.ones((2, 4), device=dev), torch.ones((8, 4), device=dev),
            torch.ones((2, 4), device=dev), torch.ones((8, 4), device=dev),
            context_chunk_size=-1,
        ),
        lambda: streamed_full_vocab_kl_with_event_adapter_v73(
            torch.ones((2, 4), device=dev), torch.ones((8, 4), device=dev),
            torch.ones((2, 4), device=dev), torch.ones((10, 4), device=dev),
        ),
        lambda: streamed_full_vocab_kl_with_event_adapter_v73(
            torch.ones((2, 4), device=dev), torch.ones((8, 4), device=dev),
            torch.ones((2, 4), device=dev), torch.ones((8, 4), device=dev),
            event_token_ids=torch.tensor([0, 1], device=dev),
        ),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected validation error")
        except (TypeError, ValueError, FileNotFoundError):
            pass

    # 3. B01, B02, B03, B04, B05, B08 Scoring, Range Cap, Streamer & Weights Regressions!
    # B01: `[1, -1]` vs `[1 + 2^-52, -1]` MUST NOT collapse to 0!
    z_b01 = torch.tensor([[1.0, -1.0]], device=dev, dtype=torch.float64)
    s_b01 = torch.tensor([[1.0 + 2.0 ** -52, -1.0]], device=dev, dtype=torch.float64)
    sc_b01 = score_event_logits_f64(z_b01, s_b01)
    assert abs(float(sc_b01["kl"].item()) - 2.588291713244055e-33) < 1e-44
    assert float(sc_b01["lower"].item()) <= float(sc_b01["kl"].item()) <= float(sc_b01["upper"].item())
    assert float(sc_b01["shift_equivalent"].item()) == 0.0

    # B02: `R = 1e-4` & binary sharpness witness at `R = 1e-3, 2.0, 10.0`
    sc_1e4 = score_event_logits_f64(
        torch.zeros((1, 2), device=dev, dtype=torch.float64),
        torch.tensor([[0.0, 1e-4]], device=dev, dtype=torch.float64),
    )
    assert float(sc_1e4["lower"].item()) <= float(sc_1e4["kl"].item()) <= float(sc_1e4["upper"].item())
    for r_w in (1e-3, 1e-2, 2.0, 10.0):
        c_r = math.expm1(r_w) / r_w
        p_r = (1.0 - 1.0 / c_r) / r_w
        z_w = torch.tensor([[math.log(1.0 - p_r), math.log(p_r)]], device=dev, dtype=torch.float64)
        s_w = z_w + torch.tensor([[0.0, r_w]], device=dev, dtype=torch.float64)
        sc_w = score_event_logits_f64(z_w, s_w)
        assert float(sc_w["lower"].item()) <= float(sc_w["kl"].item()) <= float(sc_w["upper"].item())
        assert abs(float(sc_w["kl"].item()) - float(sc_w["range_upper"].item())) <= 1e-12 * max(1.0, float(sc_w["kl"].item()))

    # B04: `[0, -800]` vs `[0, -200]` & `[0, -DBL_MAX]` vs `[0, 0]` produce FINITE bounds (zero inf*0 NaN!)
    for z_p, s_p in (
        (torch.tensor([[0.0, -800.0]], device=dev, dtype=torch.float64), torch.tensor([[0.0, -200.0]], device=dev, dtype=torch.float64)),
        (torch.tensor([[0.0, -1.7e308]], device=dev, dtype=torch.float64), torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float64)),
        (torch.tensor([[500.0, 0.0]], device=dev, dtype=torch.float64), torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float64)),
    ):
        sc_e = score_event_logits_f64(z_p, s_p)
        assert bool(torch.isfinite(sc_e["kl"]).item()) and bool(torch.isfinite(sc_e["upper"]).item())
        assert float(sc_e["lower"].item()) <= float(sc_e["kl"].item()) <= float(sc_e["upper"].item())

    # B05: Overflow-safe weights `[1e308, 1e308]` & `[1e-310, 0]`, UR24 `normalize_weights=False`, reject `[-1,-1]`
    zr_w = torch.zeros((2, 2), device=dev, dtype=torch.float64)
    zc_w = torch.tensor([[1.0, 0.0], [1.0, 0.0]], device=dev, dtype=torch.float64)
    kl_w1 = float(score_event_logits_f64(zr_w, zc_w, weights=torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64))["kl"].item())
    kl_w_big = float(score_event_logits_f64(zr_w, zc_w, weights=torch.tensor([1e308, 1e308], device=dev, dtype=torch.float64))["kl"].item())
    kl_w_sum = float(score_event_logits_f64(zr_w, zc_w, weights=torch.tensor([1.0, 1.0], device=dev, dtype=torch.float64), normalize_weights=False)["kl"].item())
    kl_w_neg = score_event_logits_f64(zr_w, zc_w, weights=torch.tensor([-1.0, -1.0], device=dev, dtype=torch.float64))["kl"]
    assert abs(kl_w_big - kl_w1) < 1e-15
    assert abs(kl_w_sum - 2.0 * kl_w1) < 1e-15
    assert not bool(torch.isfinite(kl_w_neg).item())

    # B03 & B08: Streamed full-vocab KL near identity (`1e-18`, `1e-16`), huge shifts (`1e16`, `2^60`), & `[1e16, 1e16, 1e16]`
    h1 = torch.ones((1, 1), device=dev, dtype=torch.float64)
    for w_r_v, w_c_v, exp_kl in (
        ([0.0, 0.0], [0.0, 1e-18], 1.25e-37),
        ([0.0, 0.0], [0.0, 1e-16], 1.25e-33),
        ([0.0, 0.0], [1e16, 1e16], 0.0),
        ([0.0, 0.0], [float(2 ** 60), float(2 ** 60)], 0.0),
        ([1e16, 1e16], [1e16, 1e16 - 2.0], 0.4337808304830272),
    ):
        st = streamed_full_vocab_kl_with_event_adapter_v73(
            h1, torch.tensor(w_r_v, device=dev, dtype=torch.float64).unsqueeze(1),
            h1, torch.tensor(w_c_v, device=dev, dtype=torch.float64).unsqueeze(1),
            vocab_chunk_size=1, context_chunk_size=1,
        )
        kl_st = float(st["kl"].item())
        assert float(st["lower"].item()) <= kl_st <= float(st["upper"].item())
        if exp_kl == 0.0:
            assert kl_st == 0.0
        else:
            assert abs(kl_st - exp_kl) <= 1e-9 * exp_kl

    # R2-01: `[0, 1]` vs `[1e16, 1e16]` MUST NOT cancel to 0 in scorer OR streamer!
    z_r201 = torch.tensor([[0.0, 1.0]], device=dev, dtype=torch.float64)
    s_r201 = torch.tensor([[1e16, 1e16]], device=dev, dtype=torch.float64)
    sc_r201 = score_event_logits_f64(z_r201, s_r201)
    assert abs(float(sc_r201["kl"].item()) - 0.11094407167172736) < 1e-12
    assert float(sc_r201["shift_equivalent"].item()) == 0.0
    assert float(sc_r201["lower"].item()) <= float(sc_r201["kl"].item()) <= float(sc_r201["upper"].item())
    st_r201 = streamed_full_vocab_kl_with_event_adapter_v73(
        h1, z_r201.transpose(0, 1), h1, s_r201.transpose(0, 1), vocab_chunk_size=1, context_chunk_size=1
    )
    assert abs(float(st_r201["kl"].item()) - 0.11094407167172736) < 1e-12
    # R2-01 end-to-end harmful intervention MUST be rejected!
    raw_harm = run_unified_skill_porting_pipeline_v73(
        torch.tensor([[1.0], [0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[1.0], [0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[2.0, 0.0], [0.0, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[0.0, 0.0], [0.0, 0.0]], device=dev, dtype=torch.float64),
        1,
        torch.tensor([[1.0], [0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[0.0, 1.0], [0.0, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[1e16 - 2.0, 1e16], [0.0, 0.0]], device=dev, dtype=torch.float64),
        1,
        torch.tensor([[1.0], [0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[0.0, 1.0], [0.0, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[1e16 - 2.0, 1e16], [0.0, 0.0]], device=dev, dtype=torch.float64),
        1,
        torch.tensor([0], device=dev, dtype=torch.int64),
        SkillPortConfigV73(carrier_rank=1, subspace_dim=1, solve_reg=0.0, nullspace_tol=0.0, lambda_grid=(0.0,), max_base_kl_budget=0.0),
        target_vocab_size=8,
        u_override=torch.ones((1, 1), device=dev, dtype=torch.float64),
    )
    assert float(raw_harm["device_summary"][0].item()) == 0.0

    # R2-02: `R = 0.10004` exact witness MUST satisfy `lower <= kl <= Decimal_KL <= upper`!
    sc_r010 = score_event_logits_f64(
        torch.tensor([[-0.6766140561077565, -0.7099582509689721]], device=dev, dtype=torch.float64),
        torch.tensor([[-0.6766140561077565, -0.6099182509689721]], device=dev, dtype=torch.float64),
    )
    assert float(sc_r010["lower"].item()) <= float(sc_r010["kl"].item()) <= float(sc_r010["upper"].item())
    assert float(sc_r010["upper"].item()) >= 0.0012508263496080045

    # R2-03: Underflow Fisher fallback `[0,-760]->[0,-690]`, chunk-3 overflow safety, & log-domain extreme weights!
    sc_uf = score_event_logits_f64(
        torch.tensor([[0.0, -760.0]], device=dev, dtype=torch.float64),
        torch.tensor([[0.0, -690.0]], device=dev, dtype=torch.float64),
    )
    assert float(sc_uf["kl"].item()) > 1e-305 and float(sc_uf["upper"].item()) >= float(sc_uf["kl"].item())
    st_c3 = streamed_full_vocab_kl_with_event_adapter_v73(
        torch.ones((3, 1), device=dev, dtype=torch.float64),
        torch.tensor([[0.0], [0.0]], device=dev, dtype=torch.float64),
        torch.ones((3, 1), device=dev, dtype=torch.float64),
        torch.tensor([[0.0], [-1.5e308]], device=dev, dtype=torch.float64),
        vocab_chunk_size=1, context_chunk_size=3,
    )
    assert bool(torch.isfinite(st_c3["kl"]).item()) and abs(float(st_c3["kl"].item()) - 7.5e307) < 1e295
    sc_ew = score_event_logits_f64(
        torch.zeros((2, 2), device=dev, dtype=torch.float64),
        torch.tensor([[0.0, -1e300], [0.0, 0.0]], device=dev, dtype=torch.float64),
        weights=torch.tensor([1e-200, 1e200], device=dev, dtype=torch.float64),
    )
    assert abs(float(sc_ew["kl"].item()) - 5e-101) < 1e-110

    # R2-05: Large-offset `[1e16]*3 + delta` (`delta=1` & `delta=3`) exact parity between event adapter & streamer!
    w_1e16_3 = torch.full((3, 1), 1e16, device=dev, dtype=torch.float64)
    z_ev_1e16 = extract_chunked_event_logits_v73(h1, w_1e16_3, torch.tensor([0], device=dev), vocab_chunk_size=1)
    for d_val in (1.0, 3.0):
        d_t = torch.tensor([[d_val]], device=dev, dtype=torch.float64)
        z_ev_d = z_ev_1e16.clone()
        z_ev_d[:, :1] = z_ev_d[:, :1] + d_t
        kl_ev_d = float(score_event_logits_f64(z_ev_1e16, z_ev_d)["kl"].item())
        kl_st_d = float(
            streamed_full_vocab_kl_with_event_adapter_v73(
                h1, w_1e16_3, h1, w_1e16_3,
                event_token_ids=torch.tensor([0], device=dev), event_delta_logits=d_t,
                vocab_chunk_size=1, context_chunk_size=1,
            )["kl"].item()
        )
        assert abs(kl_ev_d - kl_st_d) < 1e-13

    # R2-04: Direct adapter invalid IDs keep raw IDs & poison outputs; `V=3, K_ev=2` rejected!
    bad_ad = SkillPortAdapterV73(4, 1, torch.tensor([-1, 2], device=dev, dtype=torch.int64), device=dev)
    assert not bool(bad_ad.event_ids_valid.item()) and int(bad_ad.event_token_ids[0].item()) == -1
    assert not bool(torch.isfinite(bad_ad.delta_event_logits(torch.ones((1, 4), device=dev))).any().item())
    try:
        streamed_full_vocab_kl_with_event_adapter_v73(
            h1, torch.zeros((3, 1), device=dev, dtype=torch.float64),
            h1, torch.zeros((3, 1), device=dev, dtype=torch.float64),
            event_token_ids=torch.tensor([0, 1], device=dev), event_delta_logits=torch.zeros((1, 2), device=dev, dtype=torch.float64),
            vocab_chunk_size=1,
        )
        raise AssertionError("Expected K_ev=V-1 rejection in streamer")
    except ValueError:
        pass

    # B08A: `[1e16, 1e16, 1e16]` with 1 tracked event -> exact `[1/3, 2/3]` probabilities!
    w_1e16 = torch.full((3, 1), 1e16, device=dev, dtype=torch.float64)
    z_1e16 = extract_chunked_event_logits_v73(h1, w_1e16, torch.tensor([0], device=dev), vocab_chunk_size=1)
    p_1e16 = F.softmax(z_1e16, dim=-1)[0]
    assert abs(float(p_1e16[0].item()) - (1.0 / 3.0)) < 1e-14 and abs(float(p_1e16[1].item()) - (2.0 / 3.0)) < 1e-14

    # B08B/C: Exact `UR12` `partitionKLChain` WITH bias across all 4 dtypes!
    torch.manual_seed(19)
    w_nat = torch.randn((32, 16), device=dev, dtype=torch.float64) * 0.3
    b_nat = torch.randn((32,), device=dev, dtype=torch.float64) * 0.5
    h_nat = torch.randn((8, 16), device=dev, dtype=torch.float64)
    ev_nat = torch.tensor([3, 7, 15, 25], device=dev, dtype=torch.int64)
    delta_nat = torch.randn((8, 4), device=dev, dtype=torch.float64) * 0.4
    z_ev_0 = extract_chunked_event_logits_v73(h_nat, w_nat, ev_nat, lm_head_bias=b_nat, vocab_chunk_size=8)
    z_ev_1 = z_ev_0.clone()
    z_ev_1[:, :4] = z_ev_1[:, :4] + delta_nat
    kl_ev_chain = float(score_event_logits_f64(z_ev_0, z_ev_1)["kl"].item())
    kl_nat_chain = float(
        streamed_full_vocab_kl_with_event_adapter_v73(
            h_nat, w_nat, h_nat, w_nat, ref_bias=b_nat, cand_bias=b_nat,
            event_token_ids=ev_nat, event_delta_logits=delta_nat, vocab_chunk_size=8,
        )["kl"].item()
    )
    assert abs(kl_ev_chain - kl_nat_chain) < 1e-13

    # 4. B09, B10, B12, B13, B14, B15, B16, B17, B18, B19 Solver, Obstruction & Atomic FFN Regressions!
    # B09 & R2-06: Tiny Jacobi `1e-31 * ones(2, 2)`, single-RHS AND multi-RHS inconsistent solve rejected!
    ev_tiny, _, ok_tiny, _, _ = _device_sym_eigh_jacobi(1e-31 * torch.ones((2, 2), device=dev, dtype=torch.float64))
    assert bool(ok_tiny.item()) and abs(float(ev_tiny[0].item()) - 2e-31) < 1e-44 and abs(float(ev_tiny[1].item())) < 1e-44
    m_sing = torch.tensor([[225.0, 165.0], [165.0, 121.0]], device=dev, dtype=torch.float64)
    _, ok_s1, _ = _device_solve_verified(m_sing, torch.tensor([[0.0], [1e-9]], device=dev, dtype=torch.float64))
    assert not bool(ok_s1.item())
    _, ok_s2, _ = _device_solve_verified(m_sing, torch.tensor([[15.0, 0.0], [11.0, 1e-9]], device=dev, dtype=torch.float64))
    assert not bool(ok_s2.item())

    # B10: Rectangular `5 x 6` polar Procrustes (`Q Q^T = I_5`)
    torch.manual_seed(11)
    m_rect = torch.randn((5, 6), device=dev, dtype=torch.float64)
    q_rect, ok_qr, odef_qr = _device_rectangular_polar_procrustes(m_rect)
    assert bool(ok_qr.item()) and float(odef_qr.item()) < 1e-12

    # B12: Indefinite `diag(1,-1)` & overflow `b=1e200` rejected by `solve_hard_skill_schur_v73`; valid SPD passes!
    sch_bad_indef = solve_hard_skill_schur_v73(
        torch.diag(torch.tensor([1.0, -1.0], device=dev, dtype=torch.float64)),
        torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([1.0], device=dev, dtype=torch.float64),
    )
    assert not bool(sch_bad_indef["ok"].item())
    sch_bad_ovf = solve_hard_skill_schur_v73(
        torch.ones((1, 1), device=dev, dtype=torch.float64),
        torch.ones((1, 1), device=dev, dtype=torch.float64),
        torch.tensor([1e200], device=dev, dtype=torch.float64),
    )
    assert not bool(sch_bad_ovf["ok"].item())
    a_r = torch.randn((8, 6), device=dev, dtype=torch.float64)
    h_spd = a_r.transpose(0, 1) @ a_r + 0.5 * torch.eye(6, device=dev, dtype=torch.float64)
    sch_ok = solve_hard_skill_schur_v73(h_spd, torch.randn((3, 6), device=dev, dtype=torch.float64), torch.randn((3,), device=dev, dtype=torch.float64))
    assert bool(sch_ok["ok"].item()) and abs(float(sch_ok["quad_h"].item()) - float(sch_ok["quad_d"].item())) < 1e-10

    # B13 & R2-08: Atomic FFN graft rejects `Inf` overflow (incl. biased layers!) AND absorbed updates across all 4 dtypes!
    for dt_ff in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        lin_ovf = nn.Linear(1, 1, bias=False, device=dev, dtype=dt_ff)
        fmax = float(torch.finfo(dt_ff).max)
        with torch.no_grad():
            lin_ovf.weight.fill_(fmax)
        rep_ovf = graft_into_ffn_down_v73(
            lin_ovf, torch.tensor([[1.0], [0.0]], device=dev, dtype=dt_ff),
            torch.tensor([[fmax]], device=dev, dtype=dt_ff), 1, base_lambda=0.0, solve_reg=0.0,
        )
        assert float(rep_ovf["ok"].item()) == 0.0 and bool(torch.isfinite(lin_ovf.weight).all().item())
        lin_eps = nn.Linear(1, 1, bias=False, device=dev, dtype=dt_ff)
        with torch.no_grad():
            lin_eps.weight.fill_(1.0)
        rep_eps = graft_into_ffn_down_v73(
            lin_eps, torch.tensor([[1.0], [0.0]], device=dev, dtype=dt_ff),
            torch.tensor([[torch.finfo(dt_ff).eps / 4.0]], device=dev, dtype=dt_ff), 1, base_lambda=0.0, solve_reg=0.0,
        )
        assert float(rep_eps["ok"].item()) == 0.0
        # R2-08: Biased layer overflow (`0.75 * finfo.max` bias + `0.75 * finfo.max` delta) MUST reject!
        lin_b_ovf = nn.Linear(1, 1, bias=True, device=dev, dtype=dt_ff)
        with torch.no_grad():
            lin_b_ovf.weight.zero_()
            lin_b_ovf.bias.fill_(0.75 * fmax)
        rep_b_ovf = graft_into_ffn_down_v73(
            lin_b_ovf, torch.tensor([[1.0], [0.0]], device=dev, dtype=dt_ff),
            torch.tensor([[0.75 * fmax]], device=dev, dtype=dt_ff), 1, base_lambda=0.0, solve_reg=0.0,
        )
        assert float(rep_b_ovf["ok"].item()) == 0.0 and float(lin_b_ovf.weight.item()) == 0.0
        # R2-08: Large bias `4 / eps` absorbing unit increment MUST reject!
        lin_b_abs = nn.Linear(1, 1, bias=True, device=dev, dtype=dt_ff)
        with torch.no_grad():
            lin_b_abs.weight.zero_()
            lin_b_abs.bias.fill_(4.0 / float(torch.finfo(dt_ff).eps))
        rep_b_abs = graft_into_ffn_down_v73(
            lin_b_abs, torch.tensor([[1.0], [0.0]], device=dev, dtype=dt_ff),
            torch.tensor([[1.0]], device=dev, dtype=dt_ff), 1, base_lambda=0.0, solve_reg=0.0,
        )
        assert float(rep_b_abs["ok"].item()) == 0.0 and float(lin_b_abs.weight.item()) == 0.0

    # B16: Degenerate rank-1 Ky Fan at BOTH `1e16` AND `1e-100`, AND shifted `[1e16+4]*6` -> `L_rank = 0.0`!
    for sc_kf in (1e16, 1e-100):
        g_deg = torch.tensor([[169.0, 13.0], [13.0, 1.0]], device=dev, dtype=torch.float64) * sc_kf
        lb_d, _ = _gpu_ky_fan_tail_lower_bound(g_deg, rank=1)
        assert float(lb_d.item()) == 0.0, f"Degenerate Ky Fan failed at scale {sc_kf}: {lb_d.item()}"
    obs_sh = compute_portability_obstructions_v73(
        torch.zeros((12, 1), device=dev, dtype=torch.float64),
        torch.zeros((12, 1), device=dev, dtype=torch.float64),
        torch.zeros((12, 1), device=dev, dtype=torch.float64),
        torch.zeros((2, 6), device=dev, dtype=torch.float64),
        torch.tensor([[1e16 + 4.0] * 6, [2.0, -2.0, 0.0, 0.0, 0.0, 0.0]], device=dev, dtype=torch.float64),
        c_s_factor=torch.tensor(0.5, device=dev, dtype=torch.float64),
        c_b_factor=torch.tensor(0.5, device=dev, dtype=torch.float64),
        osc_max_skill=torch.tensor(4.0, device=dev, dtype=torch.float64),
        p_min_skill=torch.tensor(1.0 / 6.0, device=dev, dtype=torch.float64),
        carrier_rank=1,
    )
    assert float(obs_sh["l_rank_observable"].item()) == 0.0

    # B18 & R2-11: Identical rows (incl. 10,000 rows!) in collision fiber -> EXACT `0.0`; 2-row conservative!
    for n_id_rows in (3, 10000):
        obs_id_coll = compute_portability_obstructions_v73(
            torch.zeros((6, 1), device=dev, dtype=torch.float64),
            torch.zeros((6, 1), device=dev, dtype=torch.float64),
            torch.zeros((6, 1), device=dev, dtype=torch.float64),
            torch.tensor([[0.2, 0.0]], device=dev, dtype=torch.float64).expand(n_id_rows, 2).contiguous(),
            torch.zeros((n_id_rows, 2), device=dev, dtype=torch.float64),
            c_s_factor=torch.tensor(0.5, device=dev, dtype=torch.float64),
            c_b_factor=torch.tensor(0.5, device=dev, dtype=torch.float64),
            osc_max_skill=torch.tensor(1.0, device=dev, dtype=torch.float64),
            p_min_skill=torch.tensor(0.1, device=dev, dtype=torch.float64),
            carrier_rank=1, fiber_ids=torch.zeros((n_id_rows,), device=dev, dtype=torch.int64), num_fibers=1,
        )
        assert float(obs_id_coll["l_collision_fiber"].item()) == 0.0
    obs_sym2 = compute_portability_obstructions_v73(
        torch.zeros((4, 1), device=dev, dtype=torch.float64),
        torch.zeros((4, 1), device=dev, dtype=torch.float64),
        torch.zeros((4, 1), device=dev, dtype=torch.float64),
        torch.tensor([[0.0, 0.000211], [0.000211, 0.0]], device=dev, dtype=torch.float64),
        torch.zeros((2, 2), device=dev, dtype=torch.float64),
        c_s_factor=torch.tensor(0.5, device=dev, dtype=torch.float64),
        c_b_factor=torch.tensor(0.5, device=dev, dtype=torch.float64),
        osc_max_skill=torch.tensor(0.001, device=dev, dtype=torch.float64),
        p_min_skill=torch.tensor(0.49, device=dev, dtype=torch.float64),
        carrier_rank=1, fiber_ids=torch.zeros((2,), device=dev, dtype=torch.int64), num_fibers=1,
    )
    assert float(obs_sym2["l_collision_fiber"].item()) <= 5.56512496903e-9

    # R2-09: Uncapped `L_dual` on `H = [[1, 0], [0, 2^-44]]` MUST return `0.0`!
    a_r209, y_r209 = _build_fisher_event_design(
        torch.tensor([[1.0, 0.0], [0.0, 2.0 ** -44]], device=dev, dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=dev, dtype=torch.float64),
    )
    obs_r209 = compute_portability_obstructions_v73(
        a_r209, y_r209, torch.zeros_like(a_r209),
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=dev, dtype=torch.float64),
        torch.zeros((2, 3), device=dev, dtype=torch.float64),
        c_s_factor=torch.tensor(0.4, device=dev, dtype=torch.float64),
        c_b_factor=torch.tensor(0.4, device=dev, dtype=torch.float64),
        osc_max_skill=torch.tensor(1.0, device=dev, dtype=torch.float64),
        p_min_skill=torch.tensor(0.1, device=dev, dtype=torch.float64),
        carrier_rank=2, theta_radius_cap=None,
    )
    assert float(obs_r209["l_dual_bounded_affine"].item()) == 0.0

    # 5. Exact `ker(B)` zero-base-forgetting (`UR17`/`UR18`/`UR25`/`UR29`) + R2-06 strict label + B17/R2-10 rounding
    torch.manual_seed(7)
    n_s_null, n_b_null, d_null, k_ev_null = 24, 24, 8, 4
    xb_null = torch.zeros((n_s_null + n_b_null, d_null), device=dev, dtype=torch.float64)
    xb_null[:n_s_null, :4] = torch.randn((n_s_null, 4), device=dev, dtype=torch.float64)
    # Base is active on col 3 (inside u_eye_4) and cols 4..7, strictly 0 on ker(B) cols 0..2;
    # tiny 1e-6 leakage on true_c[3] ensures ONLY `ker_B_protected` satisfies max_base_kl_budget=0.0.
    xb_null[n_s_null:, 3:] = torch.randn((n_b_null, 5), device=dev, dtype=torch.float64)
    s_null = torch.randn((n_s_null + n_b_null, k_ev_null + 1), device=dev, dtype=torch.float64) * 0.3
    true_c = torch.randn((4, k_ev_null), device=dev, dtype=torch.float64) * 0.5
    true_c[3] = true_c[3] * 1e-6
    t_null = s_null.clone()
    t_null[:n_s_null, :k_ev_null] = t_null[:n_s_null, :k_ev_null] + xb_null[:n_s_null, :4] @ true_c
    u_eye_4 = torch.cat((torch.eye(4, device=dev, dtype=torch.float64), torch.zeros((4, 4), device=dev, dtype=torch.float64)), dim=0)
    ev_ids_4 = torch.arange(k_ev_null, device=dev, dtype=torch.int64)
    null_cfg = SkillPortConfigV73(
        carrier_rank=4, subspace_dim=16, solve_reg=0.0, nullspace_tol=0.0,
        lambda_grid=(0.0, 1.0, 100.0), min_skill_kl_drop=1e-4, max_base_kl_budget=0.0,
        include_nullspace_candidate=True, vocab_chunk_size=16,
    )
    null_raw = run_unified_skill_porting_pipeline_v73(
        xb_null, xb_null, t_null, s_null, n_s_null,
        xb_null, t_null, s_null, n_s_null,
        xb_null, t_null, s_null, n_s_null,
        ev_ids_4, null_cfg, target_vocab_size=32, u_override=u_eye_4,
    )
    null_rep = export_skill_port_report_dict(
        null_raw, source_meta={"mode": "ker_B_exact"}, target_meta={"mode": "ker_B_exact"},
        port_cfg=null_cfg, device=dev, mode_label="ker_B_exact_zero_forgetting", seed=7,
    )
    nm = null_rep["metrics"]
    assert nm["certificate_valid"] and nm["accepted"] == 1.0 and nm["ker_b_strict_verified"] == 1.0
    assert nm["selected_candidate_name"] == "ker_B_protected"
    assert nm["test_base_kl_post"] == 0.0 and nm["test_skill_kl_post"] < 1e-12
    assert nm["obstruction_fit_collision_fiber"] is None

    # R2-06: BF16 `[[1,0],[1,15]]` non-strict candidate MUST NEVER be labeled `ker_B_protected`!
    x_bf_r6 = torch.tensor([[1.0, 0.0], [1.0, 15.0]], device=dev, dtype=torch.bfloat16)
    t_bf_r6 = torch.tensor([[1.0, 0.2, 0.0], [0.0, 0.0, 0.0]], device=dev, dtype=torch.float64)
    s_bf_r6 = torch.zeros((2, 3), device=dev, dtype=torch.float64)
    cfg_bf_r6 = SkillPortConfigV73(
        carrier_rank=2, subspace_dim=1, solve_reg=0.0, nullspace_tol=0.0,
        lambda_grid=(1.0,), min_skill_kl_drop=1e-4, max_base_kl_budget=1e-2,
    )
    raw_bf_r6 = run_unified_skill_porting_pipeline_v73(
        x_bf_r6, x_bf_r6, t_bf_r6, s_bf_r6, 1,
        x_bf_r6, t_bf_r6, s_bf_r6, 1,
        x_bf_r6, t_bf_r6, s_bf_r6, 1,
        torch.tensor([0, 1], device=dev), cfg_bf_r6, target_vocab_size=16,
        u_override=torch.eye(2, device=dev, dtype=torch.bfloat16),
    )
    rep_bf_r6 = export_skill_port_report_dict(
        raw_bf_r6, source_meta={"mode": "r206"}, target_meta={"mode": "r206"},
        port_cfg=cfg_bf_r6, device=dev, mode_label="r206_bf16_strict_label", seed=7,
    )
    assert rep_bf_r6["metrics"]["ker_b_strict_verified"] == 0.0
    assert rep_bf_r6["metrics"]["selected_candidate_name"] != "ker_B_protected"

    # B17 & R2-10: BF16 `X @ C` AND FP64 `2^36` / `2^52` incumbent-addition rounding -> exact `0` floors!
    x_b17 = torch.tensor([[1.0], [1.5], [0.0]], device=dev, dtype=torch.bfloat16)
    u_b17 = torch.ones((1, 1), device=dev, dtype=torch.bfloat16)
    c_b17 = torch.tensor([[1.0, 1.07]], device=dev, dtype=torch.bfloat16)
    s_b17 = torch.zeros((3, 3), device=dev, dtype=torch.float64)
    t_b17 = s_b17.clone()
    t_b17[:, :2] = ((x_b17 @ u_b17) @ c_b17).to(torch.float64)
    cfg_b17 = SkillPortConfigV73(
        carrier_rank=1, subspace_dim=2, solve_reg=0.0, nullspace_tol=0.0,
        lambda_grid=(0.0, 1.0), min_skill_kl_drop=1e-4, max_base_kl_budget=0.0,
    )
    raw_b17 = run_unified_skill_porting_pipeline_v73(
        x_b17, x_b17, t_b17, s_b17, 2,
        x_b17, t_b17, s_b17, 2,
        x_b17, t_b17, s_b17, 2,
        torch.tensor([0, 1], device=dev), cfg_b17, target_vocab_size=16, u_override=u_b17,
    )
    rep_b17 = export_skill_port_report_dict(
        raw_b17, source_meta={"mode": "b17"}, target_meta={"mode": "b17"},
        port_cfg=cfg_b17, device=dev, mode_label="b17_bf16_exact", seed=7,
    )
    assert rep_b17["metrics"]["certificate_valid"]
    assert rep_b17["metrics"]["obstruction_fit_dual_bounded_affine"] <= rep_b17["metrics"]["fit_skill_kl_post"]
    assert rep_b17["metrics"]["obstruction_fit_rank_observable"] <= rep_b17["metrics"]["fit_skill_kl_post"]

    for inc_scale in (float(2 ** 36), float(2 ** 52)):
        x_r10 = torch.tensor([[1.0], [1.5], [0.0]], device=dev, dtype=torch.float64)
        u_r10 = torch.ones((1, 1), device=dev, dtype=torch.float64)
        s_r10 = torch.full((3, 3), inc_scale, device=dev, dtype=torch.float64)
        t_r10 = s_r10.clone()
        step_r10 = 2.0 ** -16 if inc_scale == float(2 ** 36) else 1.0
        t_r10[:, :2] = s_r10[:, :2] + (x_r10 @ torch.tensor([[1.0, 2.0]], device=dev, dtype=torch.float64)) * step_r10
        cfg_r10 = SkillPortConfigV73(
            carrier_rank=1, subspace_dim=2, solve_reg=0.0, nullspace_tol=0.0,
            lambda_grid=(0.0, 1.0), min_skill_kl_drop=1e-15, max_base_kl_budget=0.0,
        )
        raw_r10 = run_unified_skill_porting_pipeline_v73(
            x_r10, x_r10, t_r10, s_r10, 2,
            x_r10, t_r10, s_r10, 2,
            x_r10, t_r10, s_r10, 2,
            torch.tensor([0, 1], device=dev), cfg_r10, target_vocab_size=16, u_override=u_r10,
        )
        rep_r10 = export_skill_port_report_dict(
            raw_r10, source_meta={"mode": "r210"}, target_meta={"mode": "r210"},
            port_cfg=cfg_r10, device=dev, mode_label="r210_logit_add_round", seed=7,
        )
        m10 = rep_r10["metrics"]
        assert m10["certificate_valid"] and m10["obstruction_fit_dual_bounded_affine"] <= m10["fit_skill_kl_post"]
        assert m10["obstruction_fit_rank_observable"] <= m10["fit_skill_kl_post"]

    # 6. B20: Miniature models future-NaN isolation AND `[7, 3, 7]` doc_ids isolation across ALL 4 dtypes!
    for dt_iso in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        src_iso = MiniHybridGatedDeltaSourceV73(vocab_size=32, hidden_size=16, num_layers=2, device=dev, dtype=dt_iso).eval()
        tgt_iso = MiniDenseAttentionTargetV73(vocab_size=32, hidden_size=16, num_layers=2, device=dev, dtype=dt_iso).eval()
        ids_iso = torch.randint(1, 30, (2, 9), device=dev, dtype=torch.int64)
        ids_iso[0, 5:] = 0
        docs_iso = torch.tensor([[7, 7, 7, 3, 3, 7, 7, 7, 7], [7, 7, 7, 3, 3, 7, 7, 7, 7]], device=dev, dtype=torch.int64)
        with torch.no_grad():
            src_iso.embed_tokens.weight[0].fill_(float("nan"))
            tgt_iso.embed_tokens.weight[0].fill_(float("nan"))
            hs_i = src_iso.forward_hidden(ids_iso, doc_ids=docs_iso)
            ht_i = tgt_iso.forward_hidden(ids_iso, doc_ids=docs_iso)
            assert bool(torch.isfinite(hs_i[0, :5, :]).all().item()), f"Hybrid source leaked future NaN on {dt_iso}!"
            assert bool(torch.isfinite(ht_i[0, :5, :]).all().item()), f"Dense target leaked future NaN on {dt_iso}!"

    # 7. B24: Live prompt generator disjointness at 1,024 prompts (`1024/1024` unique, 0 overlap!)
    sp_1024, bp_1024 = _build_default_domain_prompts("math", 1024, 20260703)
    assert len(set(sp_1024)) == 1024 and len(set(bp_1024)) == 1024

    # 8. Cross-Architecture Miniature Pair (`Hybrid GDN d_A=48, V_A=256 -> Dense Attn d_B=32, V_B=192`)
    #    across ALL 4 DTYPES (`BF16`, `FP16`, `FP32`, `FP64`) + all 3 alignment modes + NaN rollback!
    port_cfg = SkillPortConfigV73(
        carrier_rank=4, subspace_dim=32, alignment_mode="ridge_pullback",
        ridge_rho=0.25, base_whiten_eta=1e-5, solve_reg=1e-6,
        lambda_grid=(0.0, 0.05, 0.5, 5.0, 50.0, 500.0),
        min_skill_kl_drop=1e-4, max_base_kl_budget=0.05, vocab_chunk_size=64,
    )
    dtype_summary: Dict[str, Dict[str, Any]] = {}
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        bm = _make_synthetic_cross_arch_benchmark(dev=dev, dtype=dt, seed=2026, n_fit=64, n_val=24, n_test=24)
        xa_f, xb_f, za_f, zb_f, ns_f = bm["fit"]
        _, xb_v, za_v, zb_v, ns_v = bm["val"]
        _, xb_t, za_t, zb_t, ns_t = bm["test"]
        raw = run_unified_skill_porting_pipeline_v73(
            xa_f, xb_f, za_f, zb_f, ns_f,
            xb_v, za_v, zb_v, ns_v,
            xb_t, za_t, zb_t, ns_t,
            bm["ev_b"], port_cfg, target_vocab_size=192,
        )
        rep = export_skill_port_report_dict(
            raw, source_meta={"arch": "MiniHybridGDN", "d": 48, "V": 256},
            target_meta={"arch": "MiniDenseAttn", "d": 32, "V": 192},
            port_cfg=port_cfg, device=dev, mode_label=f"cross_arch_{dt}", seed=2026,
        )
        m = rep["metrics"]
        assert m["certificate_valid"], f"Cross-arch {dt} failed cert: {m}"
        assert m["accepted"] == 1.0 and m["test_skill_kl_post"] < 0.7 * m["test_skill_kl_pre"]
        assert raw["adapter"].u_proj.dtype == dt and m["deployed_dtype"] == str(dt)
        dtype_summary[str(dt)] = {
            "accepted": True,
            "test_skill_pre": m["test_skill_kl_pre"],
            "test_skill_post": m["test_skill_kl_post"],
            "test_base_post": m["test_base_kl_post"],
        }

    bm32 = _make_synthetic_cross_arch_benchmark(dev=dev, dtype=torch.float32, seed=2026, n_fit=64, n_val=24, n_test=24)
    xa_f, xb_f, za_f, zb_f, ns_f = bm32["fit"]
    _, xb_v, za_v, zb_v, ns_v = bm32["val"]
    _, xb_t, za_t, zb_t, ns_t = bm32["test"]
    for a_mode in ("direct_target", "orthogonal_procrustes"):
        acfg = SkillPortConfigV73(
            carrier_rank=4, subspace_dim=32, alignment_mode=a_mode,
            ridge_rho=0.25, min_skill_kl_drop=1e-4, max_base_kl_budget=0.05, vocab_chunk_size=64,
        )
        araw = run_unified_skill_porting_pipeline_v73(
            xa_f, xb_f, za_f, zb_f, ns_f,
            xb_v, za_v, zb_v, ns_v,
            xb_t, za_t, zb_t, ns_t,
            bm32["ev_b"], acfg, target_vocab_size=192,
        )
        arep = export_skill_port_report_dict(
            araw, source_meta={"mode": a_mode}, target_meta={"mode": a_mode},
            port_cfg=acfg, device=dev, mode_label=f"align_{a_mode}", seed=2026,
        )
        assert arep["metrics"]["certificate_valid"] and arep["metrics"]["accepted"] == 1.0
        assert arep["metrics"]["actual_alignment_mode"] == a_mode

    # NaN rollback check
    za_nan = za_f.clone()
    za_nan[0, 0] = float("nan")
    nan_raw = run_unified_skill_porting_pipeline_v73(
        xa_f, xb_f, za_nan, zb_f, ns_f,
        xb_v, za_v, zb_v, ns_v,
        xb_t, za_t, zb_t, ns_t,
        bm32["ev_b"], port_cfg, target_vocab_size=192,
    )
    assert float(nan_raw["adapter"].u_proj.abs().amax().item()) == 0.0
    assert float(nan_raw["adapter"].c_head.abs().amax().item()) == 0.0
    nan_rep = export_skill_port_report_dict(
        nan_raw, source_meta={"mode": "nan"}, target_meta={"mode": "nan"},
        port_cfg=port_cfg, device=dev, mode_label="nan_rollback", seed=2026,
    )
    assert nan_rep["metrics"]["accepted"] == 0.0 and nan_rep["metrics"]["certificate_valid"] is False

    # 9. B25: Parameterized 4-Dtype Hardened `#666`/`#786` FakeTensorMode(device="cuda:0") Purity Gate
    #    covering ALL 7 positive controls, ALL 4 dtypes, ALL 3 alignment modes, miniature models,
    #    full-vocab streamer, Schur solver, AND FFN graft!
    fk_traps: List[str] = []
    numpy_hits: List[str] = []
    orig_numpy = torch.Tensor.numpy

    def _trap_numpy(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        numpy_hits.append(str(tuple(int(s) for s in self_t.shape)))
        raise RuntimeError("#666 forbidden .numpy() call inside GPU path")

    _FORBIDDEN = frozenset(
        {
            "aten::nonzero", "aten::nonzero_numpy", "aten::nonzero_static",
            "aten::_local_scalar_dense", "aten::_linalg_check_errors",
            "aten::equal", "aten::masked_select",
            "aten::linalg_svd", "aten::_linalg_svd",
            "aten::linalg_qr", "aten::geqrf", "aten::qr",
            "aten::linalg_eigh", "aten::_linalg_eigh", "aten::bincount",
        }
    )
    _VIEWS = frozenset(
        {
            "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::expand",
            "aten::slice", "aten::select", "aten::t", "aten::transpose",
            "aten::permute", "aten::as_strided", "aten::detach", "aten::alias",
        }
    )

    class _ParameterizedFakeCudaPuritySpy(TorchDispatchMode):
        def __init__(
            self,
            *,
            expected_device: str = "cuda:0",
            vocab_size: Optional[int] = None,
            batch_tokens: Optional[int] = None,
            quad_seq: Optional[int] = None,
            quad_heads: Optional[int] = None,
            allow_weight_rows: bool = False,
        ) -> None:
            self.expected_device = expected_device
            self.vocab_size = vocab_size
            self.batch_tokens = batch_tokens
            self.quad_seq = quad_seq
            self.quad_heads = quad_heads
            self.allow_weight_rows = allow_weight_rows

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            schema = func._schema.name
            kw = kwargs or {}
            if schema in _FORBIDDEN:
                fk_traps.append(schema)
            if schema == "aten::index" and len(args) >= 2:
                for it in args[1]:
                    if isinstance(it, torch.Tensor) and it.dtype == torch.bool:
                        fk_traps.append("bool_index")
            in_tensors = _walk_tensors((args, kw))
            in_devs = {str(t_in.device) for t_in in in_tensors}
            if len(in_devs) > 1:
                fk_traps.append(f"mixed_dev:{schema}:{sorted(in_devs)}")
            if any(t_in.device.type == "cpu" for t_in in in_tensors):
                fk_traps.append(f"cpu_in:{schema}")
            if any(str(t_in.device) != self.expected_device for t_in in in_tensors):
                fk_traps.append(f"wrong_in_dev:{schema}:{sorted(in_devs)}")

            out_r = func(*args, **kw)
            for t_out in _walk_tensors(out_r):
                out_dev_str = str(t_out.device)
                if t_out.device.type == "cpu":
                    fk_traps.append(f"cpu_out:{schema}")
                elif out_dev_str != self.expected_device:
                    fk_traps.append(f"wrong_out_dev:{schema}:{out_dev_str}")
                if schema not in _VIEWS:
                    if self.vocab_size is not None:
                        v_sz = self.vocab_size
                        if t_out.ndim >= 2:
                            if int(t_out.shape[-1]) >= v_sz and int(t_out.shape[-2]) >= 1:
                                fk_traps.append(f"big_MV:{schema}:{tuple(int(s) for s in t_out.shape)}")
                            if (not self.allow_weight_rows) and int(t_out.shape[-2]) >= v_sz and int(t_out.shape[-1]) >= 1:
                                fk_traps.append(f"big_VM:{schema}:{tuple(int(s) for s in t_out.shape)}")
                        if self.batch_tokens is not None and int(t_out.numel()) >= self.batch_tokens * v_sz:
                            fk_traps.append(f"numel_MV:{schema}:{tuple(int(s) for s in t_out.shape)}")
                    if (
                        self.quad_seq is not None
                        and self.quad_heads is not None
                        and t_out.ndim == 4
                        and int(t_out.shape[1]) == self.quad_heads
                        and int(t_out.shape[2]) == self.quad_seq
                        and int(t_out.shape[3]) == self.quad_seq
                    ):
                        fk_traps.append(f"quad_attn:{schema}:{tuple(int(s) for s in t_out.shape)}")
            return out_r

    torch.Tensor.numpy = _trap_numpy  # type: ignore[method-assign]
    try:
        with FakeTensorMode(allow_non_fake_inputs=False):
            fk_dev = torch.device("cuda:0")
            # 7 positive controls (B25: incl. V=509, [V,M], [B,H,T,T], standalone cuda:1 factory, eigh!)
            with _ParameterizedFakeCudaPuritySpy():
                _ = torch.zeros((2,), device="cpu")
            assert any(t.startswith("cpu_out:") for t in fk_traps); fk_traps.clear()

            with _ParameterizedFakeCudaPuritySpy():
                _ = torch.zeros((2,), device="cuda:1")
            assert any(t.startswith("wrong_out_dev:") for t in fk_traps); fk_traps.clear()

            with _ParameterizedFakeCudaPuritySpy(vocab_size=509, batch_tokens=16):
                _ = torch.zeros((16, 509), device=fk_dev)
            assert any(t.startswith("big_MV:") for t in fk_traps); fk_traps.clear()

            with _ParameterizedFakeCudaPuritySpy(vocab_size=509, batch_tokens=16):
                _ = torch.zeros((509, 16), device=fk_dev)
            assert any(t.startswith("big_VM:") for t in fk_traps); fk_traps.clear()

            with _ParameterizedFakeCudaPuritySpy(vocab_size=509, batch_tokens=16):
                _ = torch.zeros((16, 2, 509), device=fk_dev)
            assert any(t.startswith("big_MV:") for t in fk_traps); fk_traps.clear()

            with _ParameterizedFakeCudaPuritySpy(quad_seq=7, quad_heads=4):
                _ = torch.zeros((2, 4, 7, 7), device=fk_dev)
            assert any(t.startswith("quad_attn:") for t in fk_traps); fk_traps.clear()

            with _ParameterizedFakeCudaPuritySpy():
                _ = torch.linalg.eigh(torch.eye(2, device=fk_dev))
            assert any("eigh" in t for t in fk_traps); fk_traps.clear()

            # Cover ALL 4 dtypes x (chunked extract w/ bias, full-vocab streamer, all 3 alignment modes,
            # Schur, FFN graft, AND tiled miniature Hybrid GDN + Dense Attn models)!
            v_fk, m_fk = 509, 12
            fk_ev = torch.arange(1, 5, device=fk_dev, dtype=torch.int64)
            fk_tok = torch.randint(0, v_fk, (2, 7), device=fk_dev, dtype=torch.int64)
            fk_docs = torch.tensor([[7, 7, 3, 3, 7, 7, 7], [7, 7, 3, 3, 7, 7, 7]], device=fk_dev, dtype=torch.int64)
            for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
                fk_h_a = torch.randn((m_fk, 16), device=fk_dev, dtype=fk_dt)
                fk_h_b = torch.randn((m_fk, 12), device=fk_dev, dtype=fk_dt)
                fk_w_a = torch.randn((v_fk, 16), device=fk_dev, dtype=fk_dt)
                fk_w_b = torch.randn((v_fk, 12), device=fk_dev, dtype=fk_dt)
                fk_b_b = torch.randn((v_fk,), device=fk_dev, dtype=fk_dt)
                fk_lin = nn.Linear(8, 12, bias=False, device=fk_dev, dtype=fk_dt)
                fk_src = MiniHybridGatedDeltaSourceV73(vocab_size=v_fk, hidden_size=16, num_layers=2, device=fk_dev, dtype=fk_dt)
                fk_tgt = MiniDenseAttentionTargetV73(vocab_size=v_fk, hidden_size=12, num_layers=2, device=fk_dev, dtype=fk_dt)
                with _ParameterizedFakeCudaPuritySpy(vocab_size=v_fk, batch_tokens=m_fk, quad_seq=7, quad_heads=4):
                    fk_za = extract_chunked_event_logits_v73(fk_h_a, fk_w_a, fk_ev, vocab_chunk_size=128)
                    fk_zb = extract_chunked_event_logits_v73(fk_h_b, fk_w_b, fk_ev, lm_head_bias=fk_b_b, vocab_chunk_size=128)
                    _ = streamed_full_vocab_kl_with_event_adapter_v73(
                        fk_h_b, fk_w_b, fk_h_b, fk_w_b, ref_bias=fk_b_b, cand_bias=fk_b_b,
                        event_token_ids=fk_ev, event_delta_logits=torch.zeros((m_fk, 4), device=fk_dev, dtype=fk_dt),
                        vocab_chunk_size=128, context_chunk_size=6,
                    )
                    for mode_fk in VALID_ALIGNMENT_MODES:
                        fk_cfg = SkillPortConfigV73(
                            carrier_rank=2, subspace_dim=4, alignment_mode=mode_fk,
                            lambda_grid=(0.0, 1.0), vocab_chunk_size=128, jacobi_sweeps=6,
                        )
                        fk_raw = run_unified_skill_porting_pipeline_v73(
                            fk_h_a, fk_h_b, fk_za, fk_zb, m_fk // 2,
                            fk_h_b, fk_za, fk_zb, m_fk // 2,
                            fk_h_b, fk_za, fk_zb, m_fk // 2,
                            fk_ev, fk_cfg, target_vocab_size=v_fk,
                        )
                        assert fk_raw["device_summary"].device.type == "cuda"
                    _ = solve_hard_skill_schur_v73(
                        torch.eye(4, device=fk_dev, dtype=torch.float64),
                        torch.ones((1, 4), device=fk_dev, dtype=torch.float64),
                        torch.ones((1,), device=fk_dev, dtype=torch.float64),
                        sweeps=4,
                    )
                    _ = graft_into_ffn_down_v73(
                        fk_lin,
                        torch.randn((8, 8), device=fk_dev, dtype=fk_dt),
                        torch.randn((4, 12), device=fk_dev, dtype=fk_dt),
                        4,
                    )
                    _ = fk_src.forward_hidden(fk_tok, doc_ids=fk_docs)
                    _ = fk_tgt.forward_hidden(fk_tok, doc_ids=fk_docs)
                # R2-04: High-event-count (`K_ev = 507 = V - 2` & `K_ev = 254`) extractor MUST have 0 `[chunk, K_ev]` traps!
                for k_hi in (254, v_fk - 2):
                    fk_ev_hi = torch.arange(k_hi, device=fk_dev, dtype=torch.int64)
                    with _ParameterizedFakeCudaPuritySpy(vocab_size=v_fk, batch_tokens=16):
                        _ = extract_chunked_event_logits_v73(
                            torch.randn((16, 12), device=fk_dev, dtype=fk_dt),
                            fk_w_b,
                            fk_ev_hi,
                            vocab_chunk_size=254,
                        )
    finally:
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]

    assert len(numpy_hits) == 0, f"#666 .numpy() hits: {numpy_hits}"
    assert len(fk_traps) == 0, f"#666/#786 FakeTensorMode CUDA purity traps: {fk_traps}"

    return {
        "status": "PASS",
        "elapsed_sec": time.perf_counter() - t0,
        "ker_B_exact_base_kl": nm["test_base_kl_post"],
        "ker_B_exact_skill_kl": nm["test_skill_kl_post"],
        "ur12_partition_chain_diff": abs(kl_ev_chain - kl_nat_chain),
        "four_dtype_cross_arch": dtype_summary,
        "fake_cuda_purity_traps": 0,
        "mv_alloc_traps": 0,
        "quad_attn_traps": 0,
    }


def _run_smoke(output_json: Optional[str] = None, seed: int = 20260703) -> Dict[str, Any]:
    """Run end-to-end cross-architecture skill-porting smoke benchmark (`MiniHybridGatedDeltaSourceV73`
    `d_A=48, V_A=256` -> `MiniDenseAttentionTargetV73` `d_B=32, V_B=192`) exporting strict RFC-8259 JSON."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SkillPortConfigV73(
        carrier_rank=4,
        subspace_dim=32,
        alignment_mode="ridge_pullback",
        ridge_rho=0.25,
        base_whiten_eta=1e-5,
        solve_reg=1e-6,
        lambda_grid=(0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
        min_skill_kl_drop=1e-4,
        max_base_kl_budget=0.05,
        vocab_chunk_size=64,
    )
    bm = _make_synthetic_cross_arch_benchmark(dev=dev, dtype=torch.float32, seed=seed, n_fit=64, n_val=24, n_test=24)
    xa_f, xb_f, za_f, zb_f, ns_f = bm["fit"]
    _, xb_v, za_v, zb_v, ns_v = bm["val"]
    _, xb_t, za_t, zb_t, ns_t = bm["test"]
    raw = run_unified_skill_porting_pipeline_v73(
        xa_f, xb_f, za_f, zb_f, ns_f,
        xb_v, za_v, zb_v, ns_v,
        xb_t, za_t, zb_t, ns_t,
        bm["ev_b"], cfg, target_vocab_size=192,
    )
    report = export_skill_port_report_dict(
        raw,
        source_meta={"arch": "MiniHybridGatedDeltaSourceV73", "hidden_size": 48, "vocab_size": 256, "layers": 4},
        target_meta={"arch": "MiniDenseAttentionTargetV73", "hidden_size": 32, "vocab_size": 192, "layers": 4},
        port_cfg=cfg,
        device=dev,
        mode_label="smoke_hybrid_gdn_to_dense_attn",
        seed=seed,
    )
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v7.3 Module #37 Unified Cross-Architecture Zero-Backprop Skill Porting Pipeline"
    )
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive Module #37 self-test + FakeCUDA purity gate")
    parser.add_argument("--smoke", action="store_true", help="Run Hybrid GDN -> Dense Attention cross-architecture smoke benchmark")
    parser.add_argument("--source-hf", type=str, default=None, help="Live HF source model ID or local path (must be paired with --target-hf)")
    parser.add_argument("--target-hf", type=str, default=None, help="Live HF target model ID or local path (must be paired with --source-hf)")
    parser.add_argument("--domain", type=str, default=None, choices=("math", "code"), help="Skill domain for live HF porting (default: math)")
    parser.add_argument("--carrier-rank", type=int, default=None, help="Low-rank skill carrier rank r for live HF porting (default: 4)")
    parser.add_argument("--subspace-dim", type=int, default=None, help="Whitened generalized-Rayleigh subspace dim k for live HF porting (default: 8)")
    parser.add_argument("--alignment-mode", type=str, default=None, choices=VALID_ALIGNMENT_MODES, help="Alignment mode for live HF porting (default: ridge_pullback)")
    parser.add_argument("--max-base-kl", type=float, default=None, help="Validation base KL non-interference cap for live HF porting (default: 1e-4)")
    parser.add_argument("--min-skill-drop", type=float, default=None, help="Minimum validation skill KL reduction for live HF porting (default: 1e-4)")
    parser.add_argument("--n-fit", type=int, default=None, help="Fit anchors per split for live HF porting (default: 64)")
    parser.add_argument("--n-val", type=int, default=None, help="Val anchors per split for live HF porting (default: 32)")
    parser.add_argument("--n-test", type=int, default=None, help="Held-out test anchors per split for live HF porting (default: 32)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional strict RFC-8259 JSON output path")
    parser.add_argument("--seed", type=int, default=20260703, help="Deterministic RNG seed in [0, 2^63 - 1]")
    args = parser.parse_args(argv)

    # B21 & R2-12: Fail-closed CLI validation BEFORE executing ANY mode!
    _check_int(args.seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    if (args.source_hf is None) != (args.target_hf is None):
        parser.error("--source-hf and --target-hf must be supplied together")

    live_only_supplied = [
        flag
        for flag, val in (
            ("--domain", args.domain),
            ("--carrier-rank", args.carrier_rank),
            ("--subspace-dim", args.subspace_dim),
            ("--alignment-mode", args.alignment_mode),
            ("--max-base-kl", args.max_base_kl),
            ("--min-skill-drop", args.min_skill_drop),
            ("--n-fit", args.n_fit),
            ("--n-val", args.n_val),
            ("--n-test", args.n_test),
        )
        if val is not None
    ]
    is_live = args.source_hf is not None and args.target_hf is not None
    if live_only_supplied and not is_live:
        parser.error(
            f"Live-HF-only flags ({', '.join(live_only_supplied)}) cannot be passed without --source-hf and --target-hf"
        )

    domain = "math" if args.domain is None else args.domain
    carrier_rank = 4 if args.carrier_rank is None else args.carrier_rank
    subspace_dim = 8 if args.subspace_dim is None else args.subspace_dim
    alignment_mode = "ridge_pullback" if args.alignment_mode is None else args.alignment_mode
    max_base_kl = 1e-4 if args.max_base_kl is None else args.max_base_kl
    min_skill_drop = 1e-4 if args.min_skill_drop is None else args.min_skill_drop
    n_fit = 64 if args.n_fit is None else args.n_fit
    n_val = 32 if args.n_val is None else args.n_val
    n_test = 32 if args.n_test is None else args.n_test

    _check_int(n_fit, "n_fit", min_val=1, max_val=100000)
    _check_int(n_val, "n_val", min_val=1, max_val=100000)
    _check_int(n_test, "n_test", min_val=1, max_val=100000)
    live_cfg = SkillPortConfigV73(
        carrier_rank=carrier_rank,
        subspace_dim=subspace_dim,
        alignment_mode=alignment_mode,
        min_skill_kl_drop=min_skill_drop,
        max_base_kl_budget=max_base_kl,
    )
    if is_live:
        live_cfg.validate(num_events=10)
        _validate_model_locator(args.source_hf, "source_hf")
        _validate_model_locator(args.target_hf, "target_hf")
    else:
        live_cfg.validate()

    if not args.self_test and not args.smoke and not is_live:
        parser.print_help()
        return 0

    if args.self_test:
        res = _run_self_test()
        print(ev73.dump_strict_json(res, indent=2))
    if args.smoke:
        rep = _run_smoke(output_json=args.output_json, seed=args.seed)
        m = rep["metrics"]
        print(
            ev73.dump_strict_json(
                {
                    "smoke_accepted": bool(m["accepted"] >= 0.5),
                    "smoke_certificate_valid": m["certificate_valid"],
                    "smoke_selected_candidate": m["selected_candidate_name"],
                    "smoke_test_skill_pre": m["test_skill_kl_pre"],
                    "smoke_test_skill_post": m["test_skill_kl_post"],
                    "smoke_test_skill_lower": m["test_skill_lower"],
                    "smoke_test_skill_upper": m["test_skill_upper"],
                    "smoke_test_base_post": m["test_base_kl_post"],
                    "smoke_test_base_upper": m["test_base_upper"],
                    "smoke_fit_dual_obstruction": m["obstruction_fit_dual_bounded_affine"],
                    "smoke_val_menu_lb": m["obstruction_val_finite_menu_lb"],
                },
                indent=2,
            )
        )
    if is_live:
        rep = _run_live_hf_skill_port(
            args.source_hf,
            args.target_hf,
            domain=domain,
            n_fit=n_fit,
            n_val=n_val,
            n_test=n_test,
            cfg=live_cfg,
            output_json=args.output_json,
            seed=args.seed,
        )
        print(
            ev73.dump_strict_json(
                {
                    "metrics": rep["metrics"],
                    "timings_sec": rep["timings_sec"],
                    "vram_bytes": rep["vram_bytes"],
                    "provenance": rep["provenance"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
