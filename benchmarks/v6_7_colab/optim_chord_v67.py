# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 AdamW-Free Unified ATG Dual-Norm Optimizer (`ChordATGOptim`).

Directly implements the Lean 4 verified specifications in
`Chord/ATGVisionAndUnifiedOptV67.lean` (Part III — Workstream C):

  - **100% AdamW-free** across ALL 4 ATG parameter geometries:
      * Geometry A (`clos3_block`): Square `[..., k, k]` Clos-3 legs via batched cubic/quintic
        Newton-Schulz + balanced 3-leg decoupled weight decay (`exact_k_factor_wd`).
      * Geometry B (`rect_matrix`): All rectangular/dense 2D+ operators via auto-oriented
        rectangular cubic or monotone-quintic Newton-Schulz (`rectNS_cubic_transpose_equiv`,
        `rectNS_orientation_gram_min`, `rectNS_quintic_invariant`) scaled by `sqrt(m / n)`
        (`rect_operator_dual_norm`).
      * Geometry C (`vocab_row`, `head_row`, `tied_vocab_row`, `pos_row`): Rowwise ℓ₂ dual
        normalization (`emb_row_rms_dual`, `head_row_logit_dual`) with exact tied-embedding
        intersection `r* = min(b_in * sqrt(d), b_out / sqrt(d))`
        (`tied_embedding_head_intersection`).
      * Geometry D (`filter_dw`, `scalar_softsign`): Depthwise 1D/2D conv filters normalized
        per channel and scaled by `1 / sqrt(q)` (`depthwise2D_linf_le`), and scalar/norm/bias
        parameters via exact regularized capped soft-sign `e / max(|e|, f)`
        (`scalar_softSign_regularized_optimal`) + permanent hard-box projections on
        `rail_norm.weight` (`[-rail_gain_cap, rail_gain_cap]` for 200x Q30 headroom),
        `log_tau`, and `null_logit`.
  - **Exact `4N` persistent optimizer state (`mode="O6"`, default):**
      Exactly 1 FP32 momentum tensor per trainable parameter (`50.0%` state memory cut vs
      AdamW's `8N` bytes; Lean `v67_chart_momentum_bytes_witness`: `5,458,224 B` vs
      `10,916,448 B` on T2b `ChordV67`), plus optional `"O7"` (`+4R` bytes/row scalar EMA on
      Geometry C) and `"O8"` (`+4S` bytes scalar second-moment EMA on Geometry D) ablations.
  - **Internal per-atom alignment safeguard (`guard_gamma >= 0`):**
      Directly executes Lean `atgGuardedGroupStep` and `guarded_atg_optimizer_end_to_end_stationarity`:
      accepts candidate momentum direction `(hCand, UCand)` iff `0 <= hCand` AND
      `gamma * hG * ||G||_F <= hCand * <G, UCand>`, otherwise restarts cleanly on that atom to
      exact current-gradient dual direction `(hG, Dual(G))` (with restart telemetry).
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
from torch.optim import Optimizer

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V67_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V65_DIR, V67_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import models_dense as md  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402


VALID_KINDS = frozenset({
    "clos3_block",
    "rect_matrix",
    "vocab_row",
    "head_row",
    "tied_vocab_row",
    "pos_row",
    "filter_dw",
    "scalar_softsign",
})

VOCAB_ROW_KINDS = frozenset({"vocab_row", "head_row", "tied_vocab_row"})
VALID_MODES = frozenset({"O6", "O7", "O8"})
VALID_NS_ORDERS = frozenset({"cubic", "quintic"})
VALID_BLOCK_POLAR_METHODS = frozenset({"svd", "ns"})
_FAST_KERNELS_MOD = None
_FAST_KERNELS_TRIED = False


def _get_fast_kernels_mod():
    """Lazy-import `cuda_v67_fast_kernels` without creating module-load circular imports."""
    global _FAST_KERNELS_MOD, _FAST_KERNELS_TRIED
    if not _FAST_KERNELS_TRIED:
        _FAST_KERNELS_TRIED = True
        try:
            import cuda_v67_fast_kernels as fk67  # noqa: E402
            _FAST_KERNELS_MOD = fk67
        except Exception:
            _FAST_KERNELS_MOD = None
    return _FAST_KERNELS_MOD
_STATE_SCHEMA_VERSION = 1
# Maximum guard_gamma certifiable in finite-precision FP32/FP64 without irrational-norm impossibility
# (e.g. ||g||_2 = sqrt(2) for g=[1,1] cannot satisfy both ||u||_2 <= 1 and <g,u> >= ||g||_2 in FP32; closes A1!).
MAX_GUARD_GAMMA = 1.0 - 1e-5
_FB_UNIT_SCALE = 1.0 - 5.0e-7    # Ensures FP32-cast vector dual directions strictly satisfy ||u||_2 <= 1 in FP64
_MAT_INWARD_SCALE = 1.0 - 4.0e-6  # Ensures FP32 NS matrix dual directions strictly satisfy opNormRect(U) <= 1 in FP64 (closes A1 #2!)
_CUDA_SUPPORTED_EPS = (0.0, 1e-12)
_REQUIRED_GROUP_KEYS = frozenset({
    "params",
    "kind",
    "lr",
    "beta",
    "beta2",
    "eps",
    "weight_decay",
    "ns_steps",
    "ns_order",
    "nesterov",
    "polar_lr_scale",
    "rect_lr_scale",
    "emb_lr_scale",
    "head_logit_scale",
    "dw_lr_scale",
    "scalar_lr_scale",
    "scalar_softsign_floor",
    "rms_floor",
    "guard_gamma",
    "box_bounds",
    "lr_mult",
    "monarch_factors",
    "base_wd",
    "use_mup",
    "rect_block_size",
    "ns_cadence",
})


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    base = int(t.data_ptr())
    es = int(t.element_size())
    min_off = 0
    max_off = 0
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            span = (int(sz) - 1) * int(st)
            if span < 0:
                min_off += span
            else:
                max_off += span
    return base + min_off * es, base + (max_off + 1) * es


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    sa = _tensor_byte_span(a)
    sb = _tensor_byte_span(b)
    if sa is None or sb is None:
        return False
    return not (sa[1] <= sb[0] or sb[1] <= sa[0])


def _autocast_disabled(device: torch.device):
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=False)


_EYE_CACHE: dict[tuple[int, torch.device, torch.dtype, float], torch.Tensor] = {}
_SCALAR_CACHE: dict[tuple[float, torch.device, torch.dtype], torch.Tensor] = {}


def _in_special_dispatch_mode() -> bool:
    """True whenever FakeTensorMode / TorchDispatchMode / TorchFunctionMode / torch.compile is active (closes B3!)."""
    from torch.utils import _python_dispatch as _pd
    if _pd.is_in_torch_dispatch_mode() or _pd._len_torch_dispatch_stack() > 0:
        return True
    if torch._C._len_torch_function_stack() > 0:
        return True
    fake_key = getattr(torch._C._TorchDispatchModeKey, "FAKE", None)
    if fake_key is not None and torch._C._get_dispatch_mode(fake_key) is not None:
        return True
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return True
    return False


def _get_scalar_cached(val: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return read-only cached 0-D scalar tensor (private, bounded, inference/dispatch-mode safe; closes B3!)."""
    if _in_special_dispatch_mode():
        with torch.no_grad():
            return torch.full((), float(val), device=device, dtype=dtype)
    key = (float(val), device, dtype)
    buf = _SCALAR_CACHE.get(key)
    if buf is None:
        with torch.inference_mode(False), torch.no_grad():
            buf = torch.full((), float(val), device=device, dtype=dtype)
        if len(_SCALAR_CACHE) >= 64:
            _SCALAR_CACHE.pop(next(iter(_SCALAR_CACHE)))
        _SCALAR_CACHE[key] = buf
    return buf


def _get_eye_cached(n: int, device: torch.device, dtype: torch.dtype, scale: float = 1.0) -> torch.Tensor:
    """Return read-only cached `[1, n, n]` scaled identity matrix (private, bounded, inference/dispatch-mode safe; closes B3!)."""
    if _in_special_dispatch_mode():
        with torch.no_grad():
            e = torch.eye(int(n), device=device, dtype=dtype).unsqueeze(0)
            return e if scale == 1.0 else (e * float(scale))
    key = (int(n), device, dtype, float(scale))
    buf = _EYE_CACHE.get(key)
    if buf is None:
        with torch.inference_mode(False), torch.no_grad():
            e = torch.eye(int(n), device=device, dtype=dtype).unsqueeze(0)
            buf = e if scale == 1.0 else (e * float(scale))
        if len(_EYE_CACHE) >= 64:
            _EYE_CACHE.pop(next(iter(_EYE_CACHE)))
        _EYE_CACHE[key] = buf
    return buf


def _resolve_frob_active(
    flat: torch.Tensor,
    frob_d: torch.Tensor,
    nz: torch.Tensor,
    eps: float,
    *,
    exact_tiebreak: bool = True,
    frob_active_backend_fn=None,
    sync_counter: list[int] | None = None,
) -> torch.Tensor:
    """Exact threshold resolution `||x||_F > eps` via u256 CUDA kernel or arbitrary-precision `Fraction`."""
    eps_f = float(eps)
    if eps_f == 0.0:
        return nz
    if (
        eps_f in _CUDA_SUPPORTED_EPS
        and frob_active_backend_fn is not None
        and flat.is_cuda
        and flat.dtype == torch.float32
        and (not flat.is_conj())
        and (not flat.is_neg())
    ):
        # Verified 256-bit on-device threshold for eps in {0.0, 1e-12} (zero GPU->CPU syncs!).
        # Exotic eps values fall through to exact Python Fraction arithmetic below (closes A7 #4!).
        return frob_active_backend_fn(flat.contiguous(), eps_f)
    active = nz & (frob_d > eps_f)
    # Resolve the entire ambiguity band `[0.5*eps, 2.0*eps]` via exact arbitrary-precision Fraction
    # arithmetic so EVERY finite eps >= 0 (including eps = 2^125) is 100% exact (closes A7 #4!).
    ambig = nz & (frob_d >= 0.5 * eps_f) & (frob_d <= 2.0 * eps_f)
    if sync_counter is not None:
        sync_counter[0] += 1  # ambig.any().item()
    if bool(ambig.any().item()):
        ef = Fraction(1, 10**12) if eps_f == 1e-12 else Fraction(eps_f)
        thresh_sq = ef * ef
        if sync_counter is not None:
            sync_counter[0] += 3  # nonzero() + tolist() + flat.detach().cpu()
        ambig_idx = ambig.nonzero(as_tuple=False).squeeze(-1).tolist()
        if isinstance(ambig_idx, int):
            ambig_idx = [ambig_idx]
        flat_cpu = flat.detach().cpu()
        active = active.clone()
        for bi in ambig_idx:
            row_vals = flat_cpu[bi].tolist()
            exact_sq = sum((Fraction(v) * Fraction(v) for v in row_vals), Fraction(0))
            active[bi] = (exact_sq > thresh_sq)
    return active


def _safe_frob_norm_stats(
    flat: torch.Tensor,  # [N, D] FP32
    eps: float = 1e-12,
    exact_tiebreak: bool = True,
    frob_active_backend_fn=None,
    sync_counter: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass prescaled FP64 Frobenius norm returning `(frob_f32, frob_d, safe_scale_d, scaled_d, frob_scaled_d, nz, active)`."""
    n_items = flat.size(0)
    if n_items == 0:
        empty = flat.new_zeros(0)
        empty_d = flat.new_zeros(0, dtype=torch.float64)
        empty_b = torch.zeros(0, device=flat.device, dtype=torch.bool)
        return empty, empty_d, empty_d, flat.new_zeros(flat.shape, dtype=torch.float64), empty_d, empty_b, empty_b

    dev = flat.device
    z64 = _get_scalar_cached(0.0, dev, torch.float64)
    o32 = _get_scalar_cached(1.0, dev, torch.float32)
    z32 = _get_scalar_cached(0.0, dev, torch.float32)
    max_abs = flat.abs().amax(dim=-1)  # [N]; propagates both NaN and +Inf!
    nz = torch.isfinite(max_abs) & (max_abs > 0.0)
    # Single prescaled FP64 pass: immune to overflow/underflow across full FP32 range [1e-45, 3.4e38]
    safe_scale_d = torch.where(nz, max_abs, o32).double()
    scaled_d = torch.where(nz.unsqueeze(-1), flat.double() / safe_scale_d.unsqueeze(-1), z64)
    frob_scaled_d = torch.linalg.vector_norm(scaled_d, ord=2, dim=-1)  # in [1, sqrt(D)] when nz
    frob_d = frob_scaled_d * safe_scale_d
    active = _resolve_frob_active(
        flat, frob_d, nz, eps,
        exact_tiebreak=exact_tiebreak, frob_active_backend_fn=frob_active_backend_fn,
        sync_counter=sync_counter,
    )
    frob_f32 = torch.where(
        nz,
        frob_d.clamp_max(float(torch.finfo(torch.float32).max)).float(),
        z32,
    )
    return frob_f32, frob_d, safe_scale_d, scaled_d, frob_scaled_d, nz, active


def _safe_frob_norm_full(
    flat: torch.Tensor,  # [N, D] FP32
    eps: float = 1e-12,
    exact_tiebreak: bool = True,
    frob_active_backend_fn=None,
    sync_counter: list[int] | None = None,
    *,
    need_f32_scaled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overflow/underflow-safe Frobenius norm with exact FP64 + rational/u256 threshold resolution.

    Returns `(frob_f32, frob_d, safe_scale_d, scaled, frob_scaled, nz, active)`.
    """
    frob_f32, frob_d, safe_scale_d, scaled_d, frob_scaled_d, nz, active = _safe_frob_norm_stats(
        flat, eps=eps, exact_tiebreak=exact_tiebreak,
        frob_active_backend_fn=frob_active_backend_fn, sync_counter=sync_counter,
    )
    if need_f32_scaled:
        return frob_f32, frob_d, safe_scale_d, scaled_d.float(), frob_scaled_d.float(), nz, active
    return frob_f32, frob_d, safe_scale_d, flat.new_empty(0), flat.new_empty(0), nz, active


def _safe_frob_norm_and_active(
    flat: torch.Tensor,  # [N, D] FP32
    eps: float = 1e-12,
    exact_tiebreak: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backwards-compatible 4-tuple wrapper returning `(frob_f32, scaled, frob_scaled, active)`."""
    frob_f32, _, _, scaled, frob_scaled, _, active = _safe_frob_norm_full(
        flat, eps=eps, exact_tiebreak=exact_tiebreak
    )
    return frob_f32, scaled, frob_scaled, active


_F64_UNIT = 2.0 ** -53
_F32_UNIT = 2.0 ** -24
_F64_MIN_SUB = math.nextafter(0.0, 1.0)


def _vector_norm_upper_bound_f64(u_f32: torch.Tensor) -> torch.Tensor:
    """Exact Higham outward FP64 upper bound on `||u||_2` for `[N, D]` FP32 vectors (closes A1 #5!).

    Single-nonzero vectors have zero summation error (`exact max|u_i|`); multi-nonzero vectors
    multiply by `(1 + (D + 8) * 2^-53)` so tiny `2^-27` tail coordinates cannot hide under `1.0`.
    """
    u_d = u_f32.double()
    d_len = int(u_d.size(-1))
    nnz = (u_f32 != 0.0).sum(dim=-1)
    max_abs = u_d.abs().amax(dim=-1) if d_len > 0 else u_d.new_zeros((u_d.size(0),))
    raw_norm = torch.linalg.vector_norm(u_d, ord=2, dim=-1)
    scale_up = 1.0 + float(d_len + 8) * _F64_UNIT
    return torch.where(nnz <= 1, max_abs, raw_norm * scale_up)


def _inward_unit_vectors_f32(
    flat_f32: torch.Tensor,
    active: torch.Tensor,
    safe_scale_d: torch.Tensor,
    frob_d: torch.Tensor,
    *,
    no_host_sync: bool = False,
    scaled_d: torch.Tensor | None = None,
    frob_scaled_d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact FP64-inward normalized FP32 unit vectors strictly guaranteeing `||u||_2 <= 1.0` in exact reals (closes A1 #3 & #5!)."""
    dev = flat_f32.device
    z64 = _get_scalar_cached(0.0, dev, torch.float64)
    o64 = _get_scalar_cached(1.0, dev, torch.float64)
    z32 = _get_scalar_cached(0.0, dev, torch.float32)
    if scaled_d is not None and frob_scaled_d is not None:
        frob_sd = torch.where(active, frob_scaled_d, o64)
        u_d = torch.where(active.unsqueeze(-1), scaled_d / frob_sd.unsqueeze(-1), z64)
    else:
        frob_sd = torch.where(active, frob_d / safe_scale_d, o64)
        u_d = torch.where(
            active.unsqueeze(-1),
            (flat_f32.double() / safe_scale_d.unsqueeze(-1)) / frob_sd.unsqueeze(-1),
            z64,
        )
    u_raw = torch.where(active.unsqueeze(-1), u_d.float(), z32)
    u_ub_d = _vector_norm_upper_bound_f64(u_raw)
    need_shrink = active & (u_ub_d > 1.0)
    # Exact 1-pass algebraic FP32 rounding bound (shared identically across sync & async paths for 0.0 parity!):
    # ||fl_32(u_d / denom)||_2 <= (1 + u32)*(1 + (D+8)*u64) / (1 + 4*u32 + 2e-7 + (D+16)*u64) + sqrt(D)*2^-150 < 1.0!
    margin_v = 4.0 * _F32_UNIT + 2.0e-7 + float(int(flat_f32.size(-1)) + 16) * _F64_UNIT
    if no_host_sync:
        denom = torch.where(need_shrink, u_ub_d * (1.0 + margin_v), o64)
        return torch.where(need_shrink.unsqueeze(-1), (u_d / denom.unsqueeze(-1)).float(), u_raw)
    if bool(need_shrink.any().item()):
        denom = torch.where(need_shrink, u_ub_d * (1.0 + margin_v), o64)
        u_adj = (u_d / denom.unsqueeze(-1)).float()
        u_adj_ub = _vector_norm_upper_bound_f64(u_adj)
        still_over = need_shrink & (u_adj_ub > 1.0)
        if bool(still_over.any().item()):
            denom2 = torch.where(still_over, u_adj_ub * (1.0 + 1.0e-6), o64)
            u_adj = torch.where(still_over.unsqueeze(-1), (u_adj.double() / denom2.unsqueeze(-1)).float(), u_adj)
        return torch.where(need_shrink.unsqueeze(-1), u_adj, u_raw)
    return u_raw


def rect_frob_normalize(
    mat: torch.Tensor,
    eps: float = 1e-12,
    exact_tiebreak: bool = True,
    frob_active_backend_fn=None,
    *,
    no_host_sync: bool = False,
    sync_counter: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-NS `O(m n)` Frobenius normalization `rectFrobNormalize` (`opNormRect <= ||U||_F <= 1.0`; Lean §V.3)."""
    if mat.ndim < 2:
        raise ValueError(f"rect_frob_normalize requires ndim >= 2, got {tuple(mat.shape)}")
    lead_shape = mat.shape[:-2]
    m, n = int(mat.size(-2)), int(mat.size(-1))
    n_blk = 1
    for s in lead_shape:
        n_blk *= int(s)
    with _autocast_disabled(mat.device):
        x = mat.float().reshape(n_blk, m, n)
        if n_blk == 0 or m == 0 or n == 0:
            return x.reshape(mat.shape), x.new_zeros(lead_shape)
        flat = x.reshape(n_blk, m * n)
        frob_f32, frob_d, safe_scale_d, scaled_d, frob_scaled_d, _, active = _safe_frob_norm_stats(
            flat, eps=eps, exact_tiebreak=exact_tiebreak,
            frob_active_backend_fn=frob_active_backend_fn, sync_counter=sync_counter,
        )
        u_flat = _inward_unit_vectors_f32(
            flat, active, safe_scale_d, frob_d,
            no_host_sync=no_host_sync, scaled_d=scaled_d, frob_scaled_d=frob_scaled_d,
        )
        return u_flat.reshape(mat.shape), frob_f32.reshape(lead_shape)


def _zero_sync_sym_opnorm_ub_f64(m_sym: torch.Tensor, s_min: int) -> torch.Tensor:
    """Strictly outward-rounded, 0-`_local_scalar_dense` FP64 upper bound on `||M||_2` for `[N, s, s]` symmetric `M`.

    Prescales `M` by `max|M|` to prevent intermediate overflow/underflow and takes the minimum of
    outward-rounded Gershgorin (`||M||_inf`), Schatten-4 (`||M^2||_F^{1/2}`), and Schatten-8
    (`||M^4||_F^{1/4}`) norms with explicit Higham FP64 rounding margins (ZERO `eigvalsh`/`svd`!).
    """
    n_blk = m_sym.size(0)
    sc = m_sym.abs().amax(dim=(-2, -1))
    nz = sc > 0.0
    safe_sc = torch.where(nz, sc, torch.ones_like(sc))
    mu = torch.where(nz[:, None, None], m_sym / safe_sc[:, None, None], torch.zeros_like(m_sym))

    # Conservative Higham FP64 forward error constants for s x s matmul & vector_norm
    g_mm = float(2 * s_min + 8) * _F64_UNIT
    g_vn = float(s_min * s_min + 16) * _F64_UNIT
    err_m2 = 2.0 * g_mm * float(s_min * s_min)

    # 1. Gershgorin / inf-norm bound: ||mu||_2 <= ||mu||_inf
    b_gersh = mu.abs().sum(dim=-1).amax(dim=-1) * (1.0 + float(s_min + 8) * _F64_UNIT)

    # 2. Schatten-4 bound: ||mu||_2 <= ||mu^2||_F^{1/2}
    m2 = mu @ mu
    frob_m2 = torch.linalg.vector_norm(m2.reshape(n_blk, -1), ord=2, dim=-1)
    frob_m2_ub = frob_m2 * (1.0 + g_vn) + err_m2
    b_s4 = torch.sqrt(frob_m2_ub.clamp_min(0.0)) * (1.0 + 4.0 * _F64_UNIT)

    # 3. Prescaled Schatten-8 bound: ||mu||_2 <= ||mu^4||_F^{1/4}
    s2 = m2.abs().amax(dim=(-2, -1))
    nz2 = s2 > 0.0
    safe_s2 = torch.where(nz2, s2, torch.ones_like(s2))
    m2_u = torch.where(nz2[:, None, None], m2 / safe_s2[:, None, None], torch.zeros_like(m2))
    m4_u = m2_u @ m2_u
    frob_m4_u = torch.linalg.vector_norm(m4_u.reshape(n_blk, -1), ord=2, dim=-1)
    frob_m4_u_ub = frob_m4_u * (1.0 + g_vn) + err_m2
    # ||m2||_2 <= safe_s2 * sqrt(frob_m4_u_ub); add m2 matmul error err_m2 to get ||mu^2||_2 = ||mu||_2^2
    norm_m2_ub = torch.where(nz2, safe_s2 * torch.sqrt(frob_m4_u_ub.clamp_min(0.0)), torch.zeros_like(s2))
    b_s8 = torch.sqrt((norm_m2_ub + err_m2).clamp_min(0.0)) * (1.0 + 8.0 * _F64_UNIT)

    # Account for scaling division error (||mu - M/safe_sc||_2 <= s_min * 2^-53)
    best_u = torch.minimum(b_gersh, torch.minimum(b_s4, b_s8)) + float(2 * s_min + 4) * _F64_UNIT
    return torch.where(nz, safe_sc * best_u * (1.0 + 4.0 * _F64_UNIT), torch.zeros_like(sc))


def _zero_sync_dual_probe_chol_ub_f64(
    g_sym: torch.Tensor,
    ub_base: torch.Tensor,
    s_min: int,
    eye_s: torch.Tensor,
    eps_mat: float,
    *,
    frob_g_raw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync 1-launch dual-probe FP32 Cholesky + unconditional FP64 Weyl-Cholesky spectral certificate.

    Replaces the 28-step FP64 cuSOLVER bisection loop with a SINGLE batched FP32
    `torch.linalg.cholesky_ex(..., check_errors=False)` launch on `[c1*I - G_u, c2*I - G_u]`
    (ZERO host syncs, ZERO FP64 cuSOLVER calls -> ~30x faster on 1/32-FP64 SM 7.5 GPUs!):
      - Shot 1 (`c1` just below `1 / (1 + eps_mat)`): certifies `opNorm(Y) <= 1.0` with ZERO
        shrinkage on >99.9% of Newton-Schulz outputs (including `[128, 48]` & padded super-buckets!).
      - Shot 2 (`c2 = (1 + margin_2) / (1 + eps_mat)`): tightly certifies exact-unit orthogonal
        matrices and tiny FP32 NS overshoots (`< 2e-5` max diff vs exact `eigvalsh`).
      - Unconditional a posteriori FP64 Weyl-Cholesky residual bound on the winning FP32 factor
        `L_d = tril(L_f32).double()` (exact PSD `L_d @ L_d^T >= 0` in exact reals regardless of
        FP32 factorization accuracy!):
          `lambda_max(G_u) <= c_win + ||(c_win*I - G_u) - L_d L_d^T||_F + Higham_f64_err`
        falling back cleanly to `ub_base` whenever `info != 0` or any residual term is nonfinite.
    """
    n_blk = g_sym.size(0)
    dev = g_sym.device
    z64 = _get_scalar_cached(0.0, dev, torch.float64)
    o64 = _get_scalar_cached(1.0, dev, torch.float64)
    sc = g_sym.abs().amax(dim=(-2, -1))
    nz = (sc > 0.0) & torch.isfinite(sc) & torch.isfinite(ub_base) & (ub_base > 0.0)
    safe_sc = torch.where(nz, sc, o64)
    g_u = torch.where(nz[:, None, None], g_sym / safe_sc[:, None, None], z64)
    ub_u = torch.where(nz, (ub_base / safe_sc).clamp_min(0.0), z64)

    c_target_raw = 1.0 / (1.0 + float(eps_mat))
    margin_1 = max(2.0e-7, 1.5 * _F32_UNIT * math.sqrt(float(s_min)))
    margin_2 = max(4.0e-6, 4.0e-8 * float(s_min))
    c1_u = torch.minimum(ub_u, ((c_target_raw * (1.0 - margin_1)) / safe_sc).clamp_min(0.0))
    c2_u = torch.minimum(ub_u, ((c_target_raw * (1.0 + margin_2)) / safe_sc).clamp_min(0.0))

    # Build dual-probe FP32 inputs directly (FP64 residual is computed ONCE on the winning probe!)
    eye_f32 = _get_eye_cached(s_min, dev, torch.float32)
    g_u_f32 = g_u.float()
    c_both_f32 = torch.cat((c1_u, c2_u), dim=0).float()
    nz_both = nz.repeat(2)
    a_both_f32 = torch.where(
        nz_both[:, None, None],
        c_both_f32[:, None, None] * eye_f32 - g_u_f32.repeat(2, 1, 1),
        eye_f32,
    )

    l_both, info_both = torch.linalg.cholesky_ex(a_both_f32, check_errors=False)
    ok_both = nz_both & info_both.eq(0) & torch.isfinite(l_both).all(dim=(-2, -1))
    ok1, ok2 = ok_both[:n_blk], ok_both[n_blk:]
    l1, l2 = l_both[:n_blk], l_both[n_blk:]

    l_win_f32 = torch.where(ok1[:, None, None], l1, l2)
    c_win_u = torch.where(ok1, c1_u, c2_u)
    ok_win = ok1 | ok2

    # Self-certifying a posteriori FP64 Weyl-Cholesky residual bound on winning factor (1 FP64 GEMM!)
    a_win_d = torch.where(nz[:, None, None], c_win_u[:, None, None] * eye_s - g_u, eye_s)
    l_tril = torch.where(ok_win[:, None, None], torch.tril(l_win_f32).double(), z64)
    p_mat = torch.bmm(l_tril, l_tril.transpose(-2, -1))
    r_mat = a_win_d - p_mat
    frob_r = torch.linalg.vector_norm(r_mat.reshape(n_blk, -1), ord=2, dim=-1)
    frob_l_sq = (l_tril * l_tril).sum(dim=(-2, -1))
    frob_g = (
        torch.where(nz, frob_g_raw / safe_sc, z64)
        if frob_g_raw is not None
        else torch.linalg.vector_norm(g_u.reshape(n_blk, -1), ord=2, dim=-1)
    )
    # Exact triangle-inequality & Cauchy-Schwarz upper bounds with folded Python scalar constants:
    k_c = 1.0 + 8.0 * math.sqrt(float(s_min)) * _F64_UNIT
    k_r = 1.0 + float(s_min * s_min + 16) * _F64_UNIT
    k_l = float(2 * s_min + 12) * _F64_UNIT * (1.0 + float(s_min * s_min + 8) * _F64_UNIT)
    k_g = 8.0 * _F64_UNIT
    k_const = float(2 * s_min + 4) * _F64_UNIT + 4.0 * _F64_MIN_SUB
    k_out = (1.0 + 4.0 * _F64_UNIT) * (1.0 + 4.0 * _F64_UNIT)
    chol_u_ub = c_win_u * k_c + frob_r * k_r + frob_l_sq * k_l + frob_g * k_g + k_const
    chol_ub = safe_sc * chol_u_ub * k_out
    use_chol = ok_win & torch.isfinite(chol_ub)
    return torch.where(nz, torch.where(use_chol, torch.minimum(ub_base, chol_ub), ub_base), z64)


def _matrix_opnorm_upper_bound_f64(
    y_f32: torch.Tensor,
    active: torch.Tensor,
    *,
    force_eig: bool = False,
    no_host_sync: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Outward-rounded FP64 upper bound on `opNorm(Y)` for `[N, m, n]` FP32 matrices (closes A1 #5!)."""
    n_blk, m, n = y_f32.shape
    dev = y_f32.device
    if n_blk == 0 or m == 0 or n == 0:
        z = y_f32.new_zeros((n_blk,), dtype=torch.float64)
        return z, torch.zeros((n_blk,), device=dev, dtype=torch.bool)
    z64 = _get_scalar_cached(0.0, dev, torch.float64)
    inf64 = _get_scalar_cached(float("inf"), dev, torch.float64)
    s_min = min(m, n)
    s_max = max(m, n)
    nz_mask = y_f32 != 0.0
    is_diag_like = (nz_mask.sum(dim=-1).amax(dim=-1) <= 1) & (nz_mask.sum(dim=-2).amax(dim=-1) <= 1)
    y_d = y_f32.double()
    max_abs = y_d.abs().amax(dim=(-2, -1))
    eps_mat = float((2 * s_max + 4 * s_min + 16) * s_min) * _F64_UNIT

    gram_d = torch.bmm(y_d.transpose(-1, -2), y_d) if m >= n else torch.bmm(y_d, y_d.transpose(-1, -2))
    g_sym = 0.5 * (gram_d + gram_d.transpose(-1, -2))
    gersh_d = g_sym.abs().sum(dim=-1).amax(dim=-1)
    gram_fin = torch.isfinite(gersh_d)  # Exact iff all entries finite for FP32 Y (max <= s_min*s_max*1.2e77 << 1e308!)
    gersh_ub = gersh_d * (1.0 + eps_mat)
    op_ub = torch.where(is_diag_like, max_abs, torch.sqrt(gersh_ub.clamp_min(0.0)))
    op_ub = torch.where(active, op_ub, z64)

    need_eig = active & (~is_diag_like) & gram_fin & (True if force_eig else (gersh_ub > 1.0))
    if no_host_sync:
        eye_s = _get_eye_cached(s_min, dev, torch.float64)
        g_safe = torch.where(need_eig[:, None, None], g_sym, z64)
        gersh_safe = torch.where(need_eig, gersh_d, z64) * (1.0 + float(s_min + 8) * _F64_UNIT)
        frob_safe = torch.linalg.vector_norm(g_safe.reshape(n_blk, -1), ord=2, dim=-1) * (
            1.0 + float(s_min * s_min + 16) * _F64_UNIT
        )
        lam_base = torch.minimum(gersh_safe, frob_safe)
        if force_eig:
            diag_g = g_safe.diagonal(dim1=-2, dim2=-1)
            c_mid = 0.5 * (diag_g.amax(dim=-1) + diag_g.amin(dim=-1))
            lam_mid = (c_mid + _zero_sync_sym_opnorm_ub_f64(g_safe - c_mid[:, None, None] * eye_s, s_min)) * (
                1.0 + 4.0 * _F64_UNIT
            )
            lam_base = torch.minimum(lam_base, lam_mid)
        lam_best = _zero_sync_dual_probe_chol_ub_f64(g_safe, lam_base, s_min, eye_s, eps_mat, frob_g_raw=frob_safe)
        op_async_ub = torch.sqrt((lam_best * (1.0 + eps_mat)).clamp_min(0.0)) * (1.0 + 2.0 * _F64_UNIT)
        op_async_ub = torch.where(torch.isfinite(op_async_ub), op_async_ub, inf64)
        op_ub = torch.where(need_eig, op_async_ub, op_ub)
    elif bool(need_eig.any().item()):
        g_sub = g_sym[need_eig]
        eig_max = torch.linalg.eigvalsh(g_sub)[..., -1].clamp_min(0.0)
        op_eig_ub = torch.sqrt(eig_max * (1.0 + eps_mat))
        op_ub = op_ub.clone()
        op_ub[need_eig] = op_eig_ub
    op_ub = torch.where(active & (~gram_fin), inf64, op_ub)
    return op_ub, need_eig


def _inward_unit_matrices_f32(
    y: torch.Tensor,
    active: torch.Tensor,
    *,
    no_host_sync: bool = False,
) -> torch.Tensor:
    """Measure outward-certified FP64 spectral norm & shrink ONLY overshoot blocks so `opNormRect(Y) <= 1.0` strictly (closes A1 #3 & #5!)."""
    n_blk, m, n = y.shape
    if n_blk == 0 or m == 0 or n == 0:
        return y
    dev = y.device
    z32 = _get_scalar_cached(0.0, dev, torch.float32)
    o64 = _get_scalar_cached(1.0, dev, torch.float64)
    y = torch.where(active[:, None, None], y, z32)
    op_ub, _ = _matrix_opnorm_upper_bound_f64(y, active, no_host_sync=no_host_sync)
    over = active & (op_ub > 1.0) & torch.isfinite(op_ub)
    if no_host_sync:
        s_min = min(m, n)
        margin_f32 = 2.0 * _F32_UNIT * math.sqrt(float(s_min)) + 4.0e-7
        denom1 = torch.where(over, op_ub * (1.0 + margin_f32), o64)
        return torch.where(over[:, None, None], (y.double() / denom1[:, None, None]).float(), y)
    if not bool(over.any().item()):
        return y
    idx_over = over.nonzero(as_tuple=False).squeeze(-1)
    y_d = y.double()
    y_out = y.clone()
    y_adj = (y_d[idx_over] / (op_ub[idx_over] * (1.0 + 4.0e-7))[:, None, None]).float()
    op_chk, _ = _matrix_opnorm_upper_bound_f64(y_adj, torch.ones((idx_over.numel(),), device=dev, dtype=torch.bool))
    still = (op_chk > 1.0) & torch.isfinite(op_chk)
    if bool(still.any().item()):
        y_adj[still] = (y_adj[still].double() / (op_chk[still] * (1.0 + 1.0e-6))[:, None, None]).float()
    y_out[idx_over] = y_adj
    return y_out


def _run_ns_iters_f32(y: torch.Tensor, steps: int, order: str) -> torch.Tensor:
    """Fused cuBLAS `baddbmm`/`bmm` Newton-Schulz iterations (2 kernels/cubic step, 4 kernels/quintic step)."""
    n_blk, m, n = y.shape
    s_min = min(m, n)
    if s_min <= 1 or n_blk == 0:
        return y
    tall = m >= n
    if order == "cubic":
        # Exact dyadic factors: p_3(x) = 1.5*x - 0.5*x^3 (1 baddbmm + 1 bmm per step!)
        eye15_2 = _get_eye_cached(s_min, y.device, torch.float32, 1.5).expand(n_blk, s_min, s_min)
        if tall:
            for _ in range(int(steps)):
                poly = torch.baddbmm(eye15_2, y.transpose(-1, -2), y, beta=1.0, alpha=-0.5)
                y = torch.bmm(y, poly)
        else:
            for _ in range(int(steps)):
                poly = torch.baddbmm(eye15_2, y, y.transpose(-1, -2), beta=1.0, alpha=-0.5)
                y = torch.bmm(poly, y)
    else:
        # Exact dyadic factors: p_5(x) = 1.875*x - 1.25*x^3 + 0.375*x^5
        eye15_8 = _get_eye_cached(s_min, y.device, torch.float32, 1.875).expand(n_blk, s_min, s_min)
        if tall:
            for _ in range(int(steps)):
                g = torch.bmm(y.transpose(-1, -2), y)
                poly = torch.baddbmm(eye15_8, g, g, beta=1.0, alpha=0.375).add_(g, alpha=-1.25)
                y = torch.bmm(y, poly)
        else:
            for _ in range(int(steps)):
                g = torch.bmm(y, y.transpose(-1, -2))
                poly = torch.baddbmm(eye15_8, g, g, beta=1.0, alpha=0.375).add_(g, alpha=-1.25)
                y = torch.bmm(poly, y)
    return y


def _rect_newton_schulz_core(
    mat: torch.Tensor,
    steps: int = 7,
    order: str = "cubic",
    eps: float = 1e-12,
    exact_tiebreak: bool = True,
    frob_active_backend_fn=None,
    *,
    no_host_sync: bool = False,
    sync_counter: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal Newton-Schulz returning `(u, frob_f32, frob_d, safe_scale_d, nz, active)` with 1 Frobenius pass."""
    lead_shape = mat.shape[:-2]
    m, n = int(mat.size(-2)), int(mat.size(-1))
    n_blk = 1
    for s in lead_shape:
        n_blk *= int(s)

    with _autocast_disabled(mat.device):
        x = mat.float().reshape(n_blk, m, n)
        if n_blk == 0 or m == 0 or n == 0:
            zf = x.new_zeros(lead_shape)
            zd = x.new_zeros(lead_shape, dtype=torch.float64)
            zb = torch.zeros(lead_shape, device=x.device, dtype=torch.bool)
            return x.reshape(mat.shape), zf, zd, zd, zb, zb

        flat = x.reshape(n_blk, m * n)
        frob_f32, frob_d, safe_scale_d, scaled_d, frob_scaled_d, nz, active = _safe_frob_norm_stats(
            flat, eps=eps, exact_tiebreak=exact_tiebreak,
            frob_active_backend_fn=frob_active_backend_fn, sync_counter=sync_counter,
        )
        s_min = min(m, n)
        if s_min == 1:
            y_adj = _inward_unit_vectors_f32(
                flat, active, safe_scale_d, frob_d,
                no_host_sync=no_host_sync, scaled_d=scaled_d, frob_scaled_d=frob_scaled_d,
            )
            return (
                y_adj.reshape(mat.shape), frob_f32.reshape(lead_shape),
                frob_d.reshape(lead_shape), safe_scale_d.reshape(lead_shape),
                nz.reshape(lead_shape), active.reshape(lead_shape),
            )

        safe_fs_d = torch.where(active, frob_scaled_d, 1.0)
        y = torch.where(
            active[:, None, None],
            (scaled_d / safe_fs_d.unsqueeze(-1)).float().reshape(n_blk, m, n),
            0.0,
        )
        y = _run_ns_iters_f32(y, steps, order)
        # Measured FP64 Gram spectral cap guarantees `opNormRect(Y) <= 1.0` strictly for ANY shape (closes A1 #3!)
        y = _inward_unit_matrices_f32(y, active, no_host_sync=no_host_sync)
        return (
            y.reshape(mat.shape), frob_f32.reshape(lead_shape),
            frob_d.reshape(lead_shape), safe_scale_d.reshape(lead_shape),
            nz.reshape(lead_shape), active.reshape(lead_shape),
        )


def rect_newton_schulz(
    mat: torch.Tensor,
    steps: int = 7,
    order: str = "cubic",
    eps: float = 1e-12,
    exact_tiebreak: bool = True,
    frob_active_backend_fn=None,
    *,
    no_host_sync: bool = False,
    sync_counter: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Auto-oriented batched rectangular cubic or monotone-quintic Newton-Schulz on `[..., m, n]`.

    Directly matches Lean `rectNSCubicStep`, `rectNSCubicLeft`, `rectNS_cubic_transpose_equiv`,
    `rectNS_orientation_gram_min`, `rectNS_cubic_iter_contractive`, `rectNS_cubic_zero_fixed`,
    `rectNS_quintic_invariant`, and `rectNS_quintic_error_exact`:
      - If `m >= n`: forms smaller right Gram `G = Y^T Y` (`n x n`).
      - If `m < n`:  forms smaller left  Gram `G = Y Y^T` (`m x m`).
      - `order == "cubic"`:   `p_3(x) = (3x - x^3) / 2`  (quadratically convergent, invariant on `[0, 1]`).
      - `order == "quintic"`: `p_5(x) = (15x - 10x^3 + 3x^5) / 8` (cubically convergent, monotone invariant on `[0, 1]`).

    Returns `(U, frob_norm)` where `U` has shape `[..., m, n]` (`opNormRect(U) <= 1.0` strictly in FP64)
    and `frob_norm` has shape `[...]` in FP32.
    """
    if mat.ndim < 2:
        raise ValueError(f"rect_newton_schulz requires ndim >= 2, got {tuple(mat.shape)}")
    if order not in VALID_NS_ORDERS:
        raise ValueError(f"Unknown ns_order={order!r}; expected one of {sorted(VALID_NS_ORDERS)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    u, frob_f32, _, _, _, _ = _rect_newton_schulz_core(
        mat, steps=steps, order=order, eps=eps, exact_tiebreak=exact_tiebreak,
        frob_active_backend_fn=frob_active_backend_fn,
        no_host_sync=no_host_sync, sync_counter=sync_counter,
    )
    return u, frob_f32


def rect_blockwise_nuclear_l2_polar(
    mat: torch.Tensor,
    block_size: int,
    steps: int = 7,
    order: str = "cubic",
    eps: float = 1e-12,
    exact_tiebreak: bool = True,
    frob_active_backend_fn=None,
    *,
    method: str = "svd",
    no_host_sync: bool = False,
    sync_counter: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lean §V.2 Nuclear-Weighted `ℓ₂`-of-Spectral Blockwise Polar (`blockwise_nuclear_l2_polar_optimal`, closes #6!).

    Partitions `[..., P*B, Q*B]` into `P * Q` independent `B x B` tiles:
      - `method="svd"` (default): computes the EXACT FP64 partial-isometry polar factor `U_{p,q}`
        and exact nuclear norm `nu_{p,q} = ||E_{p,q}||_* = sum_i sigma_i(E_{p,q})` per tile,
        attaining the exact Lean optimal objective `sqrt(sum_{p,q} ||E_{p,q}||_*^2) >= ||E||_F`
        up to FP32 representation precision while strictly certifying global `opNormRect(U) <= 1.0`
        via outward blockwise spectral-norm ℓ₂ verification (zero shrinkage on exact rank-1/diagonal blocks!).
      - `method="ns"`: optional approximate finite-step blockwise Newton-Schulz proxy (`O(m n B)`).
    Falls back cleanly to `rect_newton_schulz` whenever `(m, n)` is not cleanly tiled by `block_size`.
    """
    if method not in ("svd", "ns"):
        raise ValueError(f"rect_blockwise_nuclear_l2_polar method must be 'svd' or 'ns', got {method!r}")
    b_sz = int(block_size)
    if mat.ndim < 2:
        raise ValueError(f"rect_blockwise_nuclear_l2_polar requires ndim >= 2, got {tuple(mat.shape)}")
    m, n = int(mat.size(-2)), int(mat.size(-1))
    # R7-3: Check single-tile `method="svd"` (`m <= b_sz and n <= b_sz`, incl. 128x48 patch_embed & small matrices) BEFORE divisibility fallback!
    single_svd_tile = (method == "svd") and (b_sz >= 2) and (1 <= m <= b_sz) and (1 <= n <= b_sz)
    if (not single_svd_tile) and (
        b_sz < 2 or (m % b_sz != 0) or (n % b_sz != 0) or (method == "ns" and m <= b_sz and n <= b_sz)
    ):
        return rect_newton_schulz(
            mat, steps=steps, order=order, eps=eps,
            exact_tiebreak=exact_tiebreak, frob_active_backend_fn=frob_active_backend_fn,
            no_host_sync=no_host_sync, sync_counter=sync_counter,
        )

    lead_shape = mat.shape[:-2]
    n_blk = 1
    for s in lead_shape:
        n_blk *= int(s)
    p_cnt = 1 if single_svd_tile else (m // b_sz)
    q_cnt = 1 if single_svd_tile else (n // b_sz)
    bm = m if single_svd_tile else b_sz
    bn = n if single_svd_tile else b_sz
    pq_tot = p_cnt * q_cnt

    with _autocast_disabled(mat.device):
        x = mat.float().reshape(n_blk, m, n)
        if n_blk == 0:
            return x.reshape(mat.shape), x.new_zeros(lead_shape)
        flat = x.reshape(n_blk, m * n)
        frob_f32, _, safe_scale_d, _, _, _, active = _safe_frob_norm_full(
            flat, eps=eps, exact_tiebreak=exact_tiebreak,
            frob_active_backend_fn=frob_active_backend_fn, sync_counter=sync_counter,
        )
        tiles = x.reshape(n_blk, p_cnt, bm, q_cnt, bn).permute(0, 1, 3, 2, 4).contiguous()
        e_s_d = tiles.double() / safe_scale_d[:, None, None, None, None]
        # Advisory H: mask nonfinite blocks before SVD so NaN/Inf gradients route cleanly to transactional skips!
        fin_blk = torch.isfinite(x).all(dim=(-2, -1)) & torch.isfinite(e_s_d).all(dim=(-4, -3, -2, -1))
        e_s_clean = torch.where(fin_blk[:, None, None, None, None], e_s_d, torch.zeros_like(e_s_d))

        if method == "svd":
            if sync_counter is not None:
                sync_counter[0] += 1  # torch.linalg.svd calls internal _linalg_check_errors -> _local_scalar_dense
            u_svd, s_svd, vh_svd = torch.linalg.svd(e_s_clean, full_matrices=False)
            s_max = s_svd[..., :1]
            # R6-5: retain EVERY resolvable positive singular direction (no arbitrary 1e-13 relative cutoff!)
            s_keep = (s_svd > 0.0) & (s_max > 0.0)
            u_tiles_d = (u_svd * s_keep.to(torch.float64).unsqueeze(-2)) @ vh_svd
            nu_pq = s_svd.sum(dim=-1).clamp_min(0.0)
        else:
            tiles_clean = torch.where(fin_blk[:, None, None, None, None], tiles, torch.zeros_like(tiles))
            u_tiles_f, _ = rect_newton_schulz(
                tiles_clean, steps=steps, order=order, eps=0.0, exact_tiebreak=exact_tiebreak,
                no_host_sync=no_host_sync,
            )
            u_tiles_d = u_tiles_f.double()
            nu_pq = (e_s_clean * u_tiles_d).sum(dim=(-2, -1)).clamp_min(0.0)

        nu_l2 = torch.linalg.vector_norm(nu_pq.reshape(n_blk, pq_tot), ord=2, dim=-1)
        valid = active & fin_blk & (nu_l2 > 0.0)
        alpha_pq = torch.where(
            valid[:, None, None],
            nu_pq / nu_l2[:, None, None].clamp_min(1e-300),
            torch.zeros_like(nu_pq),
        )
        if no_host_sync and method == "ns":
            # Every tile in `u_tiles_f` ALREADY satisfies exact `||u_tiles_f[p,q]||_2 <= 1.0` (proven by
            # `rect_newton_schulz`). Apply exact 1-pass algebraic FP32 rounding bound on `alpha_pq * u_tiles_d`
            # (ZERO extra Gram matmuls & ZERO Cholesky launches in `_block_l2_opnorm_ub`!):
            #   - Single-tile / single-nonzero-tile blocks: `alpha_pq == 1.0` -> `u_tiles_f` directly (`0` diff).
            #   - Multi-tile blocks: `(sum_pq ||fl_32(alpha_pq * U_pq / denom_alg)||_2^2)^{1/2} <= 1.0` strictly!
            s_tile = min(bm, bn)
            n_nz_tiles = (nu_pq > 0.0).reshape(n_blk, pq_tot).sum(dim=-1)
            single_nz = (pq_tot == 1) | (n_nz_tiles <= 1)
            alpha_norm_ub = (
                torch.linalg.vector_norm(alpha_pq.reshape(n_blk, pq_tot), ord=2, dim=-1)
                * (1.0 + float(pq_tot + 8) * _F64_UNIT)
            )
            alg_margin = 2.0 * _F32_UNIT * math.sqrt(float(s_tile)) + 4.0e-7
            denom_alg = (alpha_norm_ub * (1.0 + alg_margin)).clamp_min(1.0)
            u_multi = ((alpha_pq[:, :, :, None, None] * u_tiles_d) / denom_alg[:, None, None, None, None]).float()
            u_single = torch.where((nu_pq > 0.0)[:, :, :, None, None], u_tiles_f, torch.zeros_like(u_tiles_f))
            u_scaled = torch.where(
                valid[:, None, None, None, None],
                torch.where(single_nz[:, None, None, None, None], u_single, u_multi),
                torch.zeros_like(u_tiles_f),
            )
        else:
            u_scaled = (alpha_pq[:, :, :, None, None] * u_tiles_d).float()

            def _block_l2_opnorm_ub(u_t: torch.Tensor) -> torch.Tensor:
                blk_flat = u_t.reshape(n_blk * pq_tot, bm, bn)
                blk_act = valid[:, None, None].expand(n_blk, p_cnt, q_cnt).reshape(n_blk * pq_tot)
                if no_host_sync:
                    op_blk, _ = _matrix_opnorm_upper_bound_f64(
                        blk_flat, blk_act, force_eig=True, no_host_sync=True
                    )
                    op_pq = op_blk.reshape(n_blk, pq_tot)
                    n_nz_blk = (op_pq > 0.0).sum(dim=-1)
                    raw_l2 = torch.linalg.vector_norm(op_pq, ord=2, dim=-1)
                    return torch.where(
                        n_nz_blk <= 1,
                        op_pq.amax(dim=-1),
                        raw_l2 * (1.0 + float(pq_tot + 8) * _F64_UNIT),
                    )
                op_blk, _ = _matrix_opnorm_upper_bound_f64(blk_flat, blk_act)
                op_pq = op_blk.reshape(n_blk, pq_tot)
                n_nz_blk = (op_pq > 0.0).sum(dim=-1)
                raw_l2 = torch.linalg.vector_norm(op_pq, ord=2, dim=-1)
                tot_fast = torch.where(
                    n_nz_blk <= 1,
                    op_pq.amax(dim=-1),
                    raw_l2 * (1.0 + float(pq_tot + 8) * _F64_UNIT),
                )
                # Tighten Gershgorin overestimate on scaled tiles (`alpha * U_tile` has Gram norm < 1)
                # via exact outward FP64 `eigvalsh` ONLY when the fast Gershgorin L2 bound exceeds 1.0!
                need_tight = valid & (tot_fast > 1.0) & torch.isfinite(tot_fast)
                if bool(need_tight.any().item()):
                    t_mask = need_tight[:, None, None].expand(n_blk, p_cnt, q_cnt).reshape(n_blk * pq_tot)
                    op_eig_sub, _ = _matrix_opnorm_upper_bound_f64(
                        blk_flat[t_mask], blk_act[t_mask], force_eig=True
                    )
                    op_blk_t = op_blk.clone()
                    op_blk_t[t_mask] = op_eig_sub
                    op_pq_t = op_blk_t.reshape(n_blk, pq_tot)
                    raw_l2_t = torch.linalg.vector_norm(op_pq_t, ord=2, dim=-1)
                    tot_tight = torch.where(
                        n_nz_blk <= 1,
                        op_pq_t.amax(dim=-1),
                        raw_l2_t * (1.0 + float(pq_tot + 8) * _F64_UNIT),
                    )
                    return torch.where(need_tight, tot_tight, tot_fast)
                return tot_fast

            tot_ub = _block_l2_opnorm_ub(u_scaled)
            over_g = valid & (tot_ub > 1.0) & torch.isfinite(tot_ub)
            if no_host_sync:
                s_tile = min(bm, bn)
                margin_g = 2.0 * _F32_UNIT * math.sqrt(float(s_tile)) + 4.0e-7
                denom_g = torch.where(over_g, tot_ub * (1.0 + margin_g), torch.ones_like(tot_ub))
                u_scaled = torch.where(
                    over_g[:, None, None, None, None],
                    ((alpha_pq[:, :, :, None, None] * u_tiles_d) / denom_g[:, None, None, None, None]).float(),
                    u_scaled,
                )
            elif bool(over_g.any().item()):
                denom_g = torch.where(over_g, tot_ub * (1.0 + 4.0e-7), torch.ones_like(tot_ub))
                u_scaled = torch.where(
                    over_g[:, None, None, None, None],
                    ((alpha_pq[:, :, :, None, None] * u_tiles_d) / denom_g[:, None, None, None, None]).float(),
                    u_scaled,
                )
                tot_ub2 = _block_l2_opnorm_ub(u_scaled)
                still_g = over_g & (tot_ub2 > 1.0) & torch.isfinite(tot_ub2)
                if bool(still_g.any().item()):
                    denom_g2 = torch.where(still_g, tot_ub2 * (1.0 + 1.0e-6), torch.ones_like(tot_ub2))
                    u_scaled = torch.where(
                        still_g[:, None, None, None, None],
                        (u_scaled.double() / denom_g2[:, None, None, None, None]).float(),
                        u_scaled,
                    )

        u_out = u_scaled.permute(0, 1, 3, 2, 4).reshape(n_blk, m, n)
        u_out = torch.where(fin_blk[:, None, None], u_out, torch.full_like(u_out, float("nan")))
        return u_out.reshape(mat.shape), frob_f32.reshape(lead_shape)


def rms_trust_factor(frob_norm: torch.Tensor, floor: float) -> torch.Tensor:
    """Exact Lean `rmsTrust(F, ||G||_F) = min(1, ||G||_F / F)` when `F > 0`, else `1.0`."""
    if floor <= 0.0:
        return torch.ones_like(frob_norm)
    return (frob_norm.double() / float(floor)).clamp(0.0, 1.0).to(frob_norm.dtype)


def _rms_trust_f64(frob_d: torch.Tensor, floor: float | torch.Tensor) -> torch.Tensor:
    if isinstance(floor, torch.Tensor):
        fl_d = floor.to(device=frob_d.device, dtype=torch.float64)
        return torch.where(fl_d > 0.0, (frob_d / fl_d.clamp_min(1e-300)).clamp(0.0, 1.0), 1.0)
    if floor <= 0.0:
        return torch.ones_like(frob_d, dtype=torch.float64)
    return (frob_d / float(floor)).clamp(0.0, 1.0)


def soft_sign_capped(e: torch.Tensor, floor: float) -> torch.Tensor:
    """Exact Lean regularized `l_inf`-ball optimal direction `e / max(|e|, f)` (`scalar_softSign_regularized_optimal`).

    Nonfinite entries propagate as `NaN` consistently across CPU and CUDA.
    """
    f = float(floor)
    fin = torch.isfinite(e)
    if f <= 0.0:
        out = torch.sign(e)
    else:
        out = e / e.abs().clamp_min(f)
    return torch.where(fin, out, torch.full_like(e, float("nan")))


def _scale_safe_rms_ema_update(
    rms_state: torch.Tensor,
    cur_rms: torch.Tensor,
    beta2: float,
    step_t: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overflow/underflow-safe RMS EMA update `s_t = hypot(sqrt(beta2)*s_{t-1}, sqrt(1-beta2)*cur_rms)`.

    Mathematically identical to `sqrt(beta2 * v_{t-1} + (1 - beta2) * cur_rms^2)` without squaring
    `cur_rms` (handles full `1e22`–`1e38` gradients with zero `Inf` overflow!).
    Returns `(new_rms_state, bias_corrected_rms_hat)`.
    """
    a = rms_state.double() * math.sqrt(float(beta2))
    b = cur_rms.double() * math.sqrt(1.0 - float(beta2))
    new_rms_d = torch.hypot(a, b)
    bc2 = max(1.0 - (float(beta2) ** int(step_t)), 1e-300)
    rms_hat_d = new_rms_d / math.sqrt(bc2)
    f32_max = float(torch.finfo(torch.float32).max)
    return new_rms_d.clamp_max(f32_max).float(), rms_hat_d.clamp_max(f32_max).float()


class _ATGParamState(dict):
    """Per-parameter state dict flushing lazy CUDA fast-step counters on `"step"` reads (0 extra bytes!).

    Serializes and deep-copies as a plain Python `dict` so `torch.save` / `pickle` / `copy.deepcopy`
    never leak an owning optimizer reference (closes A6 #3!).
    """

    def __init__(self, owner: ChordATGOptim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_owner", owner)

    def __getitem__(self, key):
        if key == "step":
            object.__getattribute__(self, "_owner")._flush_fast_step_counters()
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "step":
            object.__getattribute__(self, "_owner")._flush_fast_step_counters()
        return super().get(key, default)

    def copy(self):
        object.__getattribute__(self, "_owner")._flush_fast_step_counters()
        return dict(dict.items(self))

    def __copy__(self):
        object.__getattribute__(self, "_owner")._flush_fast_step_counters()
        return dict(dict.items(self))

    def __deepcopy__(self, memo):
        import copy as _copy
        object.__getattribute__(self, "_owner")._flush_fast_step_counters()
        return {k: _copy.deepcopy(v, memo) for k, v in dict.items(self)}

    def __reduce__(self):
        object.__getattribute__(self, "_owner")._flush_fast_step_counters()
        return (dict, (dict(dict.items(self)),))


class ChordATGOptim(Optimizer):
    """Unified 100% AdamW-Free ATG Dual-Norm Optimizer for Chord v6.7 (`O6`/`O7`/`O8`).

    Every trainable parameter in a `ChordV67` (or `ChordV66`) model belongs to one of the
    four Lean-verified ATG geometries (`clos3_block`, `rect_matrix`, `{vocab,head,tied_vocab,pos}_row`,
    `filter_dw` / `scalar_softsign`) with ZERO AdamW fallback groups.
    """

    def __init__(
        self,
        params: Iterable[dict] | Iterable[torch.Tensor],
        lr: float = 1e-3,
        beta: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-12,
        weight_decay: float = 0.01,
        mode: str = "O6",
        ns_steps: int = 7,
        ns_order: str = "cubic",
        nesterov: bool = True,
        polar_lr_scale: float = 1.0,
        rect_lr_scale: float = 4.0,
        emb_lr_scale: float = 2.0,
        head_logit_scale: float = 256.0,
        dw_lr_scale: float = 4.0,
        scalar_lr_scale: float = 1.0,
        scalar_softsign_floor: float = 1e-4,
        rms_floor: float = 0.0,
        guard_gamma: float = 0.0,
        rect_block_size: int | None = None,
        ns_cadence: int = 1,
        block_polar_method: str = "svd",
        fast_mode: bool = False,
    ):
        if lr < 0.0 or not math.isfinite(lr):
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"Invalid beta: {beta}")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid beta2: {beta2}")
        if eps < 0.0 or not math.isfinite(eps):
            raise ValueError(f"Invalid eps: {eps}")
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode={mode!r}; expected one of {sorted(VALID_MODES)}")
        if ns_order not in VALID_NS_ORDERS:
            raise ValueError(f"Invalid ns_order={ns_order!r}; expected one of {sorted(VALID_NS_ORDERS)}")
        if isinstance(ns_steps, bool) or (not isinstance(ns_steps, int)) or ns_steps < 1:
            raise ValueError(f"ns_steps must be int >= 1, got {ns_steps!r}")
        if rms_floor < 0.0 or not math.isfinite(rms_floor):
            raise ValueError(f"Invalid rms_floor: {rms_floor}")
        if (not math.isfinite(guard_gamma)) or (not (0.0 <= guard_gamma <= MAX_GUARD_GAMMA)):
            raise ValueError(
                f"guard_gamma must lie in [0, {MAX_GUARD_GAMMA}] for finite-precision certification "
                f"(got {guard_gamma})"
            )
        if rect_block_size is not None:
            if isinstance(rect_block_size, bool) or (not isinstance(rect_block_size, int)) or rect_block_size < 2:
                raise ValueError(f"rect_block_size must be int >= 2 or None, got {rect_block_size!r}")
        if isinstance(ns_cadence, bool) or (not isinstance(ns_cadence, int)) or ns_cadence < 1:
            raise ValueError(f"ns_cadence must be int >= 1, got {ns_cadence!r}")
        if (not isinstance(block_polar_method, str)) or block_polar_method not in VALID_BLOCK_POLAR_METHODS:
            raise ValueError(
                f"block_polar_method must be one of {sorted(VALID_BLOCK_POLAR_METHODS)}, got {block_polar_method!r}"
            )

        self.mode = str(mode)
        self._guard_checks_host: int = 0
        self.guard_restarts: int = 0
        self._nonfinite_skips_host: int = 0
        self._ns_steps_executed_host: int = 0
        self._off_cadence_steps_host: int = 0
        self._guard_restart_dev: torch.Tensor | None = None
        self._step_bad_dev: torch.Tensor | None = None
        self._tmp_restarts_dev: torch.Tensor | None = None
        self._nonfinite_skips_dev: torch.Tensor | None = None
        self._pending_fast_steps: list[tuple[list[dict], int, torch.Tensor]] = []
        self._fast_tx_dirty: bool = False
        self._flushing_fast_steps: bool = False
        self._fast_train: bool = bool(fast_mode)
        # Batched SM 7.5 zero-sync O6 dispatcher (`cuda_v67_fast_kernels.BatchedATGStepDispatcher`, lazy-created on CUDA)
        self._batched_dispatcher = None
        self._use_batched_cuda_dispatcher: bool = True
        self._dispatcher_dirty: bool = False
        self._pending_disp_steps: list[tuple[torch.device, int, list[tuple[int, int, int]], torch.Tensor]] = []
        self._dispatcher_synced_global_step: dict[torch.device, int] = {}
        self._disp_tracked_steps: dict[int, int] = {}
        self._dispatcher_synced_restarts: dict[torch.device, int] = {}
        self._dispatcher_synced_skips: dict[torch.device, int] = {}
        self._dispatcher_synced_cpu_restarts: int = 0
        self._dispatcher_synced_cpu_skips: int = 0
        self._hybrid_struct_sig: tuple | None = None
        self._hybrid_dev_cache: dict[str, Any] = {}
        self._last_step_telemetry: dict[str, Any] = {}
        # Optional fused CUDA Megakernel v6.7 optimizer backend hooks (two-phase atomic, 0 GPU->CPU syncs!)
        self._clos3_backend_fn = None
        self._rowwise_backend_fn = None
        self._softsign_backend_fn = None
        self._frob_active_backend_fn = None
        self._commit_step_backend_fn = None

        defaults = dict(
            lr=float(lr),
            beta=float(beta),
            beta2=float(beta2),
            eps=float(eps),
            weight_decay=float(weight_decay),
            ns_steps=int(ns_steps),
            ns_order=str(ns_order),
            nesterov=bool(nesterov),
            polar_lr_scale=float(polar_lr_scale),
            rect_lr_scale=float(rect_lr_scale),
            emb_lr_scale=float(emb_lr_scale),
            head_logit_scale=float(head_logit_scale),
            dw_lr_scale=float(dw_lr_scale),
            scalar_lr_scale=float(scalar_lr_scale),
            scalar_softsign_floor=float(scalar_softsign_floor),
            rms_floor=float(rms_floor),
            guard_gamma=float(guard_gamma),
            kind="rect_matrix",
            lr_mult=1.0,
            monarch_factors=1,
            base_wd=float(weight_decay),
            use_mup=True,
            box_bounds=None,
            rect_block_size=rect_block_size,
            ns_cadence=int(ns_cadence),
            block_polar_method=str(block_polar_method),
        )

        # Isolate caller-provided group dicts so mutating groups never leaks across optimizer instances
        params_list = list(params)
        if params_list and isinstance(params_list[0], dict):
            isolated = []
            for g in params_list:
                if isinstance(g, dict):
                    gp = g["params"]
                    gp_list = [gp] if isinstance(gp, torch.Tensor) else list(gp)
                    isolated.append({**g, "params": gp_list})
                else:
                    isolated.append(g)
        else:
            isolated = params_list
        super().__init__(isolated, defaults)

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        try:
            self._validate_group_config(group, "add_param_group")
            for p in group["params"]:
                self._validate_param_and_state_entry(self.mode, p, group, None, "add_param_group")
        except Exception:
            self.param_groups.pop()
            raise

    @property
    def guard_checks(self) -> int:
        self._flush_fast_step_counters()
        return int(self._guard_checks_host)

    @guard_checks.setter
    def guard_checks(self, val: int) -> None:
        self._flush_fast_step_counters()
        self._guard_checks_host = int(val)

    @property
    def nonfinite_skips(self) -> int:
        self._flush_fast_step_counters()
        return int(self._nonfinite_skips_host)

    @nonfinite_skips.setter
    def nonfinite_skips(self, val: int) -> None:
        self._flush_fast_step_counters()
        self._nonfinite_skips_host = int(val)

    @property
    def fast_mode(self) -> bool:
        return bool(self._fast_train)

    @fast_mode.setter
    def fast_mode(self, val: bool) -> None:
        self._fast_train = bool(val)

    def _get_batched_dispatcher(self):
        if self._batched_dispatcher is None:
            fk67 = _get_fast_kernels_mod()
            if fk67 is None:
                return None
            self._batched_dispatcher = fk67.BatchedATGStepDispatcher(use_cuda_ext=True, strict_cuda=False)
        return self._batched_dispatcher

    @staticmethod
    def _is_batched_cuda_eligible(group: dict[str, Any], p: torch.Tensor, g: torch.Tensor) -> bool:
        if p.device.type != "cuda" or p.numel() == 0:
            return False
        if (not p.is_contiguous()) or p.dtype not in (torch.float32, torch.float16):
            return False
        if (not g.is_contiguous()) or g.is_conj() or g.is_neg() or g.dtype not in (torch.float32, torch.float16):
            return False
        if float(group["eps"]) not in _CUDA_SUPPORTED_EPS:
            return False
        kind = str(group["kind"])
        if kind == "clos3_block":
            return int(p.size(-1)) in (8, 16)
        if kind == "rect_matrix":
            if str(group.get("block_polar_method", "svd")) != "ns":
                return False
            rbs = group.get("rect_block_size")
            if rbs not in (16, 32, 64):
                return False
            m_dim = int(p.size(0))
            n_dim = int(p.numel() // m_dim)
            return (m_dim % int(rbs) == 0) and (n_dim % int(rbs) == 0)
        return kind in ("vocab_row", "head_row", "tied_vocab_row", "pos_row", "filter_dw", "scalar_softsign")

    def _sync_batched_dispatcher_after_load(self) -> None:
        disp = self._batched_dispatcher
        self._hybrid_struct_sig = None
        self._hybrid_dev_cache = {}
        self._pending_disp_steps = []
        self._disp_tracked_steps.clear()
        if disp is None:
            return
        disp._struct_sig = None
        disp._dev_cache = {}
        disp._dev_steps_ahead.clear()
        disp._param_step_host_override.clear()
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state.get(p)
                if isinstance(st, dict) and len(st) > 0 and p.is_cuda:
                    disp._get_param_step_dev(p).fill_(int(dict.__getitem__(st, "step")))
                else:
                    disp._param_step_devs.pop(id(p), None)
        self._dispatcher_dirty = False

    def _prepare_disp_step_telemetry(
        self, active_entries: list[tuple[dict, torch.Tensor, torch.Tensor]]
    ) -> tuple[int, list[tuple[int, int, int]], dict[int, int]]:
        """Precompute static per-step guard-check & cadence-tracking atom counts with 0 host syncs."""
        delta_checks = 0
        cad_entries: list[tuple[int, int, int]] = []
        pre_steps: dict[int, int] = {}
        for group, p, _ in active_entries:
            if p.numel() == 0:
                continue
            kind = str(group["kind"])
            if float(group.get("guard_gamma", 0.0)) > 0.0:
                if kind == "clos3_block":
                    k = int(p.size(-1))
                    delta_checks += int(p.numel() // (k * k))
                elif kind in ("vocab_row", "head_row", "tied_vocab_row", "pos_row"):
                    delta_checks += int(p.numel() // int(p.size(-1)))
                elif kind == "filter_dw":
                    delta_checks += int(p.size(0))
                elif kind == "scalar_softsign":
                    delta_checks += int(p.numel())
                elif kind == "rect_matrix":
                    delta_checks += 1
            if kind in ("clos3_block", "rect_matrix"):
                pid = id(p)
                if kind == "clos3_block":
                    k = int(p.size(-1))
                    n_atoms = int(p.numel() // (k * k))
                else:
                    n_atoms = 1
                cad_entries.append((pid, int(group.get("ns_cadence", 1)), n_atoms))
                if pid not in self._disp_tracked_steps and pid not in pre_steps:
                    st = self.state.get(p)
                    pre_steps[pid] = int(dict.__getitem__(st, "step")) if (isinstance(st, dict) and len(st) > 0) else 0
        return delta_checks, cad_entries, pre_steps

    def _record_disp_step_telemetry(
        self,
        cdev: torch.device,
        disp,
        delta_checks: int,
        cad_entries: list[tuple[int, int, int]],
        pre_steps: dict[int, int],
    ) -> None:
        for pid, sv in pre_steps.items():
            self._disp_tracked_steps.setdefault(pid, sv)
        with torch.inference_mode(False):
            gs_snap = disp._get_counters(cdev)["global_step"].clone()
        self._pending_disp_steps.append((cdev, int(delta_checks), cad_entries, gs_snap))
        self._dispatcher_dirty = True

    def _flush_fast_step_counters(self) -> None:
        """Synchronize any deferred on-device fast-CUDA step/skip/check counters onto host.

        Strictly zero GPU->CPU syncs when no fast CUDA transaction is dirty or pending (closes D2 #15!).
        """
        if self._flushing_fast_steps:
            return
        disp = self._batched_dispatcher
        has_disp_work = (
            disp is not None
            and (self._dispatcher_dirty or bool(disp._dev_steps_ahead) or bool(self._pending_disp_steps))
        )
        if (not self._pending_fast_steps) and (not self._fast_tx_dirty) and (not has_disp_work):
            return
        self._flushing_fast_steps = True
        try:
            if self._pending_fast_steps:
                pending = self._pending_fast_steps
                self._pending_fast_steps = []
                flags_t = torch.cat([entry[-1] for entry in pending], dim=0)
                ok_list = flags_t.tolist()
                for entry, ok_val in zip(pending, ok_list):
                    if len(entry) == 5:
                        st_list, d_checks, d_ns, d_off, _ = entry
                    else:
                        st_list, d_checks, _ = entry
                        d_ns, d_off = 0, 0
                    if int(ok_val) != 0:
                        self._guard_checks_host += int(d_checks)
                        self._ns_steps_executed_host += int(d_ns)
                        self._off_cadence_steps_host += int(d_off)
                        for st in st_list:
                            dict.__setitem__(st, "step", int(dict.__getitem__(st, "step")) + 1)
            if self._fast_tx_dirty and self._nonfinite_skips_dev is not None:
                self._nonfinite_skips_host += int(self._nonfinite_skips_dev.item())
                self._nonfinite_skips_dev.zero_()
            self._fast_tx_dirty = False
            if disp is not None and has_disp_work:
                if self._pending_disp_steps:
                    q_disp = self._pending_disp_steps
                    self._pending_disp_steps = []
                    by_dev: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
                    for q_idx, (cdev_i, _, _, gs_snap) in enumerate(q_disp):
                        by_dev.setdefault(cdev_i, []).append((q_idx, gs_snap))
                    gs_vals = [0] * len(q_disp)
                    for cdev_i, pairs_i in by_dev.items():
                        vals_i = torch.cat([t for _, t in pairs_i], dim=0).tolist()
                        for (q_idx, _), v_i in zip(pairs_i, vals_i):
                            gs_vals[q_idx] = int(v_i)
                    for (cdev_i, d_chk, cad_list, _), gs_val in zip(q_disp, gs_vals):
                        prev_gs = self._dispatcher_synced_global_step.get(cdev_i, 0)
                        self._dispatcher_synced_global_step[cdev_i] = int(gs_val)
                        if int(gs_val) > prev_gs:
                            self._guard_checks_host += int(d_chk)
                            for pid, ns_cad, n_atoms in cad_list:
                                s_cur = self._disp_tracked_steps.get(pid, 0)
                                if ns_cad <= 1 or (s_cur % ns_cad) == 0:
                                    self._ns_steps_executed_host += int(n_atoms)
                                else:
                                    self._off_cadence_steps_host += int(n_atoms)
                                self._disp_tracked_steps[pid] = s_cur + 1
                    self._disp_tracked_steps.clear()
                disp.flush_state_steps(state=self.state)
                for cdev in list(disp._device_counters.keys()):
                    if cdev.type != "cuda":
                        continue
                    tel = disp.get_telemetry(cdev, state=self.state)
                    prev_r = self._dispatcher_synced_restarts.get(cdev, 0)
                    prev_s = self._dispatcher_synced_skips.get(cdev, 0)
                    self.guard_restarts += max(0, int(tel["live_restarts"]) - prev_r)
                    self._nonfinite_skips_host += max(0, int(tel["nonfinite_skips"]) - prev_s)
                    self._dispatcher_synced_restarts[cdev] = int(tel["live_restarts"])
                    self._dispatcher_synced_skips[cdev] = int(tel["nonfinite_skips"])
                    self._dispatcher_synced_global_step[cdev] = int(tel["committed_step"])
                cpu_r = int(disp._cpu_live_restarts)
                cpu_s = int(disp._cpu_nonfinite_skips)
                if cpu_r > self._dispatcher_synced_cpu_restarts:
                    self.guard_restarts += cpu_r - self._dispatcher_synced_cpu_restarts
                    self._dispatcher_synced_cpu_restarts = cpu_r
                if cpu_s > self._dispatcher_synced_cpu_skips:
                    self._nonfinite_skips_host += cpu_s - self._dispatcher_synced_cpu_skips
                    self._dispatcher_synced_cpu_skips = cpu_s
                self._dispatcher_dirty = False
        finally:
            self._flushing_fast_steps = False

    def _get_restart_dev(self, device: torch.device) -> torch.Tensor:
        with torch.inference_mode(False):
            if self._guard_restart_dev is None:
                self._guard_restart_dev = torch.zeros(1, device=device, dtype=torch.int64)
            elif self._guard_restart_dev.device != device:
                self.guard_restarts += int(self._guard_restart_dev.item())
                self._guard_restart_dev = torch.zeros(1, device=device, dtype=torch.int64)
        return self._guard_restart_dev

    def _get_fast_tx_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.inference_mode(False):
            if self._step_bad_dev is None or self._step_bad_dev.device != device:
                self._step_bad_dev = torch.zeros(1, device=device, dtype=torch.int32)
            if self._tmp_restarts_dev is None or self._tmp_restarts_dev.device != device:
                self._tmp_restarts_dev = torch.zeros(1, device=device, dtype=torch.int64)
            if self._nonfinite_skips_dev is None or self._nonfinite_skips_dev.device != device:
                if self._nonfinite_skips_dev is not None:
                    self._nonfinite_skips_host += int(self._nonfinite_skips_dev.item())
                self._nonfinite_skips_dev = torch.zeros(1, device=device, dtype=torch.int64)
        return self._step_bad_dev, self._tmp_restarts_dev, self._nonfinite_skips_dev

    def total_guard_restarts(self) -> int:
        self._flush_fast_step_counters()
        dev_val = int(self._guard_restart_dev.item()) if self._guard_restart_dev is not None else 0
        return int(self.guard_restarts) + dev_val

    @staticmethod
    def _has_internal_overlap(t: torch.Tensor) -> bool:
        if t.numel() <= 1:
            return False
        if t.is_contiguous():
            return False
        nz_dims = [(int(sz), int(st)) for sz, st in zip(t.shape, t.stride()) if sz > 1]
        if any(st == 0 for _, st in nz_dims):
            return True
        if all(st > 0 for _, st in nz_dims):
            nz_dims.sort(key=lambda pair: pair[1])
            max_off = 0
            for sz, st in nz_dims:
                if st <= max_off:
                    return True
                max_off += (sz - 1) * st
            return False
        offsets = torch.zeros(1, dtype=torch.int64)
        for sz, st in nz_dims:
            axis = torch.arange(sz, dtype=torch.int64) * st
            offsets = (offsets.unsqueeze(-1) + axis).reshape(-1)
            if offsets.unique().numel() != offsets.numel():
                return True
        return False

    @classmethod
    def _expected_state_layout(
        cls, mode: str, kind: str, p: torch.Tensor
    ) -> tuple[tuple[int, ...], int | None, tuple[int, ...] | None]:
        if kind == "clos3_block":
            if p.ndim < 2 or p.size(-1) != p.size(-2) or p.size(-1) <= 0:
                raise ValueError(f"clos3_block expects square [..., k, k] (k>=1), got {tuple(p.shape)}")
            k = int(p.size(-1))
            n_blk = int(p.numel() // (k * k))
            return (n_blk, k, k), None, None
        if kind in VOCAB_ROW_KINDS:
            if p.ndim < 2 or p.size(-1) <= 0:
                raise ValueError(f"{kind} expects ndim >= 2 with positive last dim, got {tuple(p.shape)}")
            n_rows = int(p.numel() // int(p.size(-1)))
            return tuple(p.shape), (n_rows if mode in ("O7", "O8") else None), None
        if kind in ("pos_row", "rect_matrix", "filter_dw"):
            if p.ndim < 2 or p.size(0) <= 0 or p.size(-1) <= 0:
                raise ValueError(f"{kind} expects ndim >= 2 with positive dims, got {tuple(p.shape)}")
            return tuple(p.shape), None, None
        # scalar_softsign
        return tuple(p.shape), None, (tuple(p.shape) if mode == "O8" else None)

    @classmethod
    def _validate_group_config(cls, group: dict, context: str) -> None:
        kind = group.get("kind")
        if kind not in VALID_KINDS:
            raise ValueError(f"{context}: invalid ATG geometry kind={kind!r}; valid={sorted(VALID_KINDS)}")
        f32_max = float(torch.finfo(torch.float32).max)
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        beta = float(group["beta"])
        beta2 = float(group["beta2"])
        eps = float(group["eps"])
        rms_floor = float(group.get("rms_floor", 0.0))
        gamma = float(group.get("guard_gamma", 0.0))
        if (not math.isfinite(lr)) or lr < 0.0 or lr > f32_max:
            raise ValueError(f"{context}: invalid lr={lr}")
        if (not math.isfinite(wd)) or wd < 0.0 or wd > f32_max:
            raise ValueError(f"{context}: invalid weight_decay={wd} (must be finite and >= 0)")
        wd_mul = 1.0 - lr * wd
        if (not math.isfinite(wd_mul)) or abs(wd_mul) > f32_max:
            raise ValueError(f"{context}: derived wd_mul={wd_mul} overflows FP32 range")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"{context}: invalid beta={beta}")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"{context}: invalid beta2={beta2}")
        if (not math.isfinite(eps)) or eps < 0.0 or eps > f32_max:
            raise ValueError(f"{context}: invalid eps={eps}")
        if (not math.isfinite(rms_floor)) or rms_floor < 0.0 or rms_floor > f32_max:
            raise ValueError(f"{context}: invalid rms_floor={rms_floor}")
        if (not math.isfinite(gamma)) or (not (0.0 <= gamma <= MAX_GUARD_GAMMA)):
            raise ValueError(
                f"{context}: invalid guard_gamma={gamma} (must lie in [0, {MAX_GUARD_GAMMA}])"
            )
        if group["ns_order"] not in VALID_NS_ORDERS:
            raise ValueError(f"{context}: invalid ns_order={group['ns_order']!r}")
        ns_steps_v = group["ns_steps"]
        if isinstance(ns_steps_v, bool) or (not isinstance(ns_steps_v, int)) or ns_steps_v < 1:
            raise ValueError(f"{context}: ns_steps must be int >= 1, got {ns_steps_v!r}")
        if not isinstance(group.get("nesterov"), bool):
            raise ValueError(f"{context}: nesterov must be bool, got {group.get('nesterov')!r}")
        if not isinstance(group.get("use_mup"), bool):
            raise ValueError(f"{context}: use_mup must be bool, got {group.get('use_mup')!r}")
        mf_v = group.get("monarch_factors")
        if isinstance(mf_v, bool) or (not isinstance(mf_v, int)) or mf_v < 1:
            raise ValueError(f"{context}: monarch_factors must be int >= 1, got {mf_v!r}")
        for m_key in ("lr_mult", "base_wd"):
            mv = group.get(m_key)
            if isinstance(mv, bool) or (not isinstance(mv, (int, float))):
                raise ValueError(f"{context}: {m_key} must be finite float, got {mv!r}")
            mvf = float(mv)
            if (not math.isfinite(mvf)) or mvf < 0.0 or mvf > f32_max:
                raise ValueError(f"{context}: invalid {m_key}={mvf} (must be finite, >= 0, <= FP32 max)")
        rbs_v = group.get("rect_block_size")
        if rbs_v is not None:
            if isinstance(rbs_v, bool) or (not isinstance(rbs_v, int)) or rbs_v < 2:
                raise ValueError(f"{context}: rect_block_size must be int >= 2 or None, got {rbs_v!r}")
        cad_v = group.get("ns_cadence", 1)
        if isinstance(cad_v, bool) or (not isinstance(cad_v, int)) or cad_v < 1:
            raise ValueError(f"{context}: ns_cadence must be int >= 1, got {cad_v!r}")
        bp_m = group.get("block_polar_method", "svd")
        if (not isinstance(bp_m, str)) or bp_m not in VALID_BLOCK_POLAR_METHODS:
            raise ValueError(
                f"{context}: block_polar_method must be one of {sorted(VALID_BLOCK_POLAR_METHODS)}, got {bp_m!r}"
            )
        for s_key in (
            "polar_lr_scale",
            "rect_lr_scale",
            "emb_lr_scale",
            "head_logit_scale",
            "dw_lr_scale",
            "scalar_lr_scale",
            "scalar_softsign_floor",
        ):
            sv = float(group[s_key])
            if (not math.isfinite(sv)) or sv < 0.0 or sv > f32_max:
                raise ValueError(f"{context}: invalid {s_key}={sv} (must be finite, >= 0, <= FP32 max)")
        bounds = group.get("box_bounds")
        if bounds is not None:
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError(f"{context}: box_bounds must be (lo, hi), got {bounds!r}")
            lo, hi = float(bounds[0]), float(bounds[1])
            if (not math.isfinite(lo)) or (not math.isfinite(hi)) or lo > hi:
                raise ValueError(f"{context}: invalid box_bounds ({lo}, {hi})")

    @classmethod
    def _validate_param_and_state_entry(
        cls,
        mode: str,
        p: torch.Tensor,
        group: dict,
        st: Any,
        context: str,
        *,
        allow_none: bool = True,
    ) -> None:
        if p.is_sparse or p.layout != torch.strided or p.is_nested:
            raise RuntimeError(f"{context}: ChordATGOptim requires dense strided parameters")
        if p.is_inference() or p.is_conj() or p.is_neg():
            raise RuntimeError(f"{context}: parameter tensor is not writable in-place")
        if not p.is_floating_point():
            raise ValueError(f"{context}: parameter must be floating-point, got {p.dtype}")
        if p.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise TypeError(
                f"{context}: ChordATGOptim supports only float32/float16/bfloat16 parameters, got {p.dtype} (closes R7-2!)"
            )
        if cls._has_internal_overlap(p):
            raise ValueError(f"{context}: parameter with overlapping storage cannot be updated safely in-place")

        kind = str(group["kind"])
        mom_shape, row_cnt, sv_shape = cls._expected_state_layout(mode, kind, p)

        # Validate box bounds representability in p.dtype & derived FP32 step scales
        bounds = group.get("box_bounds")
        if bounds is not None:
            vis67.inward_box_bounds(float(bounds[0]), float(bounds[1]), p.dtype)

        f32_max = float(torch.finfo(torch.float32).max)
        lr = float(group["lr"])
        rms_floor = float(group.get("rms_floor", 0.0))
        if kind == "clos3_block":
            k = int(p.size(-1))
            sc = lr * math.sqrt(float(k)) * float(group["polar_lr_scale"])
            fl = float(k) * rms_floor
        elif kind == "rect_matrix":
            m = int(p.size(0))
            n = int(p.numel() // m)
            sc = lr * math.sqrt(float(m) / float(n)) * float(group["rect_lr_scale"])
            fl = math.sqrt(float(m * n)) * rms_floor
        elif kind in ("vocab_row", "head_row", "tied_vocab_row", "pos_row"):
            d_row = int(p.size(-1))
            sqrt_d = math.sqrt(float(d_row))
            b_in = lr * float(group["emb_lr_scale"])
            b_out = lr * float(group["head_logit_scale"])
            sc = b_in * sqrt_d if kind in ("vocab_row", "pos_row") else (b_out / sqrt_d if kind == "head_row" else min(b_in * sqrt_d, b_out / sqrt_d))
            fl = sqrt_d * rms_floor
        elif kind == "filter_dw":
            c_out = int(p.size(0))
            q_taps = int(p.numel() // c_out)
            sc = (lr * float(group["dw_lr_scale"])) / math.sqrt(float(q_taps))
            fl = math.sqrt(float(q_taps)) * rms_floor
        else:
            sc = lr * float(group["scalar_lr_scale"])
            fl = 0.0
        if (not math.isfinite(sc)) or sc > f32_max or (not math.isfinite(fl)) or fl > f32_max:
            raise ValueError(f"{context}: derived step_scale={sc} or frob_floor={fl} overflows FP32 range")

        if st is None:
            if allow_none:
                return
            raise ValueError(f"{context}: state entry must be dict, got NoneType")
        if not isinstance(st, dict):
            raise ValueError(f"{context}: state entry must be dict, got {type(st).__name__}")
        if len(st) == 0:
            return
        expected_keys = {"step", "momentum"}
        if row_cnt is not None:
            expected_keys.add("row_rms")
        if sv_shape is not None:
            expected_keys.add("scalar_rms")
        actual_keys = set(dict.keys(st))
        if actual_keys != expected_keys:
            raise ValueError(
                f"{context}: incompatible state keys for mode={mode}, kind={kind}: "
                f"expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
            )
        step_val = dict.__getitem__(st, "step")
        if isinstance(step_val, bool) or (not isinstance(step_val, int)) or step_val < 0:
            raise ValueError(f"{context}: invalid step scalar {step_val!r}")
        state_tensors: list[tuple[str, torch.Tensor]] = []
        for key, exp_shape in (
            ("momentum", mom_shape),
            ("row_rms", (row_cnt,) if row_cnt is not None else None),
            ("scalar_rms", sv_shape),
        ):
            if exp_shape is None:
                continue
            t = dict.__getitem__(st, key)
            if (not isinstance(t, torch.Tensor)) or t.is_sparse or t.layout != torch.strided or t.is_nested:
                raise ValueError(f"{context}: state[{key!r}] must be a dense strided tensor")
            if tuple(t.shape) != tuple(exp_shape):
                raise ValueError(f"{context}: state[{key!r}] shape {tuple(t.shape)} != expected {tuple(exp_shape)}")
            if not t.is_floating_point():
                raise ValueError(f"{context}: state[{key!r}] must be floating-point, got {t.dtype}")
            if t.is_conj() or t.is_neg() or t.is_inference():
                raise RuntimeError(f"{context}: state[{key!r}] is not writable in-place")
            if cls._has_internal_overlap(t):
                raise ValueError(f"{context}: state[{key!r}] has overlapping storage")
            if _tensors_overlap(t, p):
                raise ValueError(f"{context}: state[{key!r}] storage overlaps parameter storage")
            for prev_k, prev_t in state_tensors:
                if _tensors_overlap(t, prev_t):
                    raise ValueError(f"{context}: state[{key!r}] storage overlaps state[{prev_k!r}]")
            state_tensors.append((key, t))

    @staticmethod
    def _ensure_momentum(
        state: dict,
        p: torch.Tensor,
        shape: tuple[int, ...],
        *,
        row_rms_count: int | None = None,
        scalar_rms_shape: tuple[int, ...] | None = None,
        fast_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
        if len(state) == 0:
            state["step"] = 0
            with torch.inference_mode(False):
                state["momentum"] = torch.zeros(shape, device=p.device, dtype=torch.float32)
                if row_rms_count is not None:
                    state["row_rms"] = torch.zeros((row_rms_count,), device=p.device, dtype=torch.float32)
                if scalar_rms_shape is not None:
                    state["scalar_rms"] = torch.zeros(scalar_rms_shape, device=p.device, dtype=torch.float32)
        state["step"] = int(state["step"]) + 1
        if not fast_mode:
            with torch.inference_mode(False):
                if (not state["momentum"].is_contiguous()) or state["momentum"].dtype != torch.float32 or state["momentum"].device != p.device:
                    state["momentum"] = state["momentum"].detach().to(device=p.device, dtype=torch.float32).contiguous()
                if row_rms_count is not None and "row_rms" in state:
                    if (not state["row_rms"].is_contiguous()) or state["row_rms"].dtype != torch.float32 or state["row_rms"].device != p.device:
                        state["row_rms"] = state["row_rms"].detach().to(device=p.device, dtype=torch.float32).contiguous()
                if scalar_rms_shape is not None and "scalar_rms" in state:
                    if (not state["scalar_rms"].is_contiguous()) or state["scalar_rms"].dtype != torch.float32 or state["scalar_rms"].device != p.device:
                        state["scalar_rms"] = state["scalar_rms"].detach().to(device=p.device, dtype=torch.float32).contiguous()
        return state["momentum"], state.get("row_rms"), state.get("scalar_rms"), int(state["step"])

    def _guarded_matrix_direction(
        self,
        g_mat: torch.Tensor,      # [N, m, n] FP32 current gradient
        g_eff: torch.Tensor,      # [N, m, n] FP32 momentum / Nesterov candidate
        ns_steps: int,
        ns_order: str,
        eps: float,
        frob_floor: float | torch.Tensor,
        guard_gamma: float | torch.Tensor,
        step_scale: float | torch.Tensor = 1.0,
        fast_mode: bool = False,
        rect_block_size: int | None = None,
        on_cadence: bool | torch.Tensor = True,
        block_polar_method: str = "svd",
        no_host_sync: bool = False,
        sync_counter: list[int] | None = None,
        *,
        has_guard: bool | None = None,
        has_frob_floor: bool | None = None,
        step_scale_positive: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """Execute exact zero-slack Lean `atgGuardedGroupStep` / `cadenceGuardedGroupStep` on `[N, m, n]` atoms.

        - On-cadence (`on_cadence=True`): runs polar NS (or Part V `rect_blockwise_nuclear_l2_polar`
          when `rect_block_size` is set) with cubic-NS / blockwise-polar fallback on guard failure.
        - Off-cadence (`on_cadence=False`): runs ZERO-NS exact FP64-inward `rect_frob_normalize`
          for BOTH candidate and guard fallback (`cadence_off_fallback_zero_ns`, `frob_fallback_guard_feasible`).
        - When `on_cadence` is a 1D `[N]` boolean device tensor (`fast_mode=True`), selects per-item
          on/off-cadence directions on-device with ZERO GPU->CPU host syncs.
        - In `fast_mode=True` with `has_guard=True` and `rect_block_size is None`, batches `[g_eff, g_mat]`
          through a SINGLE Frobenius pass, SINGLE NS + spectral cap, and SINGLE vectorized 3-way
          alignment check (cutting Guarded O6 launches by >2x with 0 host syncs!).
        - Supports both scalar `float` and 1D `[N]` tensor `frob_floor`, `guard_gamma`, `step_scale`
          for cross-shape super-bucketing.
        """
        exact_tb = not fast_mode
        n_blk = int(g_mat.size(0))
        m_dim = int(g_mat.size(-2))
        n_dim = int(g_mat.size(-1))
        s_min = min(m_dim, n_dim)
        dev = g_mat.device
        f32_max = float(torch.finfo(torch.float32).max)
        zero_i64 = torch.zeros((), device=dev, dtype=torch.int64)
        on_cad_is_tensor = isinstance(on_cadence, torch.Tensor)

        s_is_tensor = isinstance(step_scale, torch.Tensor)
        s_d: float | torch.Tensor = step_scale.to(device=dev, dtype=torch.float64) if s_is_tensor else float(step_scale)
        s_pos = bool(step_scale_positive) if step_scale_positive is not None else (
            bool((s_d > 0.0).all().item()) if s_is_tensor else (float(s_d) > 0.0)
        )
        fl_is_tensor = isinstance(frob_floor, torch.Tensor)
        fl_val: float | torch.Tensor = frob_floor.to(device=dev, dtype=torch.float64) if fl_is_tensor else float(frob_floor)
        use_frob_floor = bool(has_frob_floor) if has_frob_floor is not None else (
            True if fl_is_tensor else (float(fl_val) > 0.0)
        )
        gg_is_tensor = isinstance(guard_gamma, torch.Tensor)
        gg_val: float | torch.Tensor = guard_gamma.to(device=dev, dtype=torch.float64) if gg_is_tensor else float(guard_gamma)
        use_guard = bool(has_guard) if has_guard is not None else (
            True if gg_is_tensor else (float(gg_val) > 0.0)
        )

        # ---- Fast Batched [g_eff, g_mat] Guarded Path (`fast_mode=True`, `use_guard=True`, `rect_block_size=None`) ----
        if fast_mode and use_guard and rect_block_size is None:
            g_both = torch.cat((g_eff, g_mat), dim=0)  # [2*N, m, n]
            flat_both = g_both.reshape(2 * n_blk, -1)
            _, frob_d_b, safe_scale_d_b, scaled_d_b, frob_scaled_d_b, nz_b, _ = _safe_frob_norm_stats(
                flat_both, eps=0.0, exact_tiebreak=False,
            )
            frob_eff_d, frob_gd = frob_d_b[:n_blk], frob_d_b[n_blk:]
            safe_sg_d = safe_scale_d_b[n_blk:]
            scaled_g_d = scaled_d_b[n_blk:]
            frob_sg_d = frob_scaled_d_b[n_blk:]
            nz_eff, nz_g = nz_b[:n_blk], nz_b[n_blk:]
            active_eff = (
                nz_eff
                if float(eps) == 0.0
                else _resolve_frob_active(
                    g_eff.reshape(n_blk, -1), frob_eff_d, nz_eff, eps,
                    exact_tiebreak=False, frob_active_backend_fn=self._frob_active_backend_fn,
                    sync_counter=sync_counter,
                )
            )
            active_both = torch.cat((active_eff, nz_g), dim=0)

            if s_min == 1 or ((not on_cad_is_tensor) and (not on_cadence)):
                u_both = _inward_unit_vectors_f32(
                    flat_both, active_both, safe_scale_d_b, frob_d_b,
                    no_host_sync=no_host_sync, scaled_d=scaled_d_b, frob_scaled_d=frob_scaled_d_b,
                ).reshape(2 * n_blk, m_dim, n_dim)
                u_cand, u_fb = u_both[:n_blk], u_both[n_blk:]
                u_frob = u_fb
            else:
                safe_fs_b = torch.where(active_both, frob_scaled_d_b, 1.0)
                y0_b = torch.where(
                    active_both[:, None, None],
                    (scaled_d_b / safe_fs_b.unsqueeze(-1)).float().reshape(2 * n_blk, m_dim, n_dim),
                    0.0,
                )
                if ns_order == "cubic":
                    y_b = _run_ns_iters_f32(y0_b, ns_steps, "cubic")
                else:
                    y_c = _run_ns_iters_f32(y0_b[:n_blk], ns_steps, ns_order)
                    y_f = _run_ns_iters_f32(y0_b[n_blk:], ns_steps, "cubic")
                    y_b = torch.cat((y_c, y_f), dim=0)
                u_ns_b = _inward_unit_matrices_f32(y_b, active_both, no_host_sync=no_host_sync)
                if on_cad_is_tensor:
                    u_frob_b = _inward_unit_vectors_f32(
                        flat_both, active_both, safe_scale_d_b, frob_d_b,
                        no_host_sync=no_host_sync, scaled_d=scaled_d_b, frob_scaled_d=frob_scaled_d_b,
                    ).reshape(2 * n_blk, m_dim, n_dim)
                    oc_m = on_cadence.to(device=dev, dtype=torch.bool)[:, None, None]
                    u_cand = torch.where(oc_m, u_ns_b[:n_blk], u_frob_b[:n_blk])
                    u_fb = torch.where(oc_m, u_ns_b[n_blk:], u_frob_b[n_blk:])
                    u_frob = u_frob_b[n_blk:]
                else:
                    u_cand, u_fb = u_ns_b[:n_blk], u_ns_b[n_blk:]
                    u_frob = _inward_unit_vectors_f32(
                        g_mat.reshape(n_blk, -1), nz_g, safe_sg_d, frob_gd,
                        no_host_sync=no_host_sync, scaled_d=scaled_g_d, frob_scaled_d=frob_sg_d,
                    ).reshape(n_blk, m_dim, n_dim)

            if use_frob_floor:
                h_cand_d = _rms_trust_f64(frob_eff_d, fl_val)
                h_g_d = _rms_trust_f64(frob_gd, fl_val)
                h_cand_d = torch.minimum(h_cand_d, h_g_d).clamp_min(0.0)
                eff_step_cand_f = (h_cand_d * s_d).clamp_max(f32_max).float()
                eff_step_g_f = (h_g_d * s_d).clamp_max(f32_max).float()
                delta_cand = u_cand * eff_step_cand_f[:, None, None]
                delta_fb = u_fb * eff_step_g_f[:, None, None]
                delta_frob = u_frob * eff_step_g_f[:, None, None]
            else:
                h_cand_d = torch.ones((n_blk,), device=dev, dtype=torch.float64)
                h_g_d = h_cand_d
                if s_is_tensor:
                    eff_step_f = s_d.clamp_max(f32_max).float()
                    delta_cand = u_cand * eff_step_f[:, None, None]
                    delta_fb = u_fb * eff_step_f[:, None, None]
                    delta_frob = u_frob * eff_step_f[:, None, None]
                else:
                    eff_s_f = min(float(s_d), f32_max)
                    delta_cand = u_cand * eff_s_f
                    delta_fb = u_fb * eff_s_f
                    delta_frob = u_frob * eff_s_f

            # Certified lower/upper FP64 alignment enclosure on BOTH sides (vectorized 3-way check in 1 pass!)
            d_elem = m_dim * n_dim
            nnz_g = (g_mat.reshape(n_blk, d_elem) != 0.0).sum(dim=-1)
            frob_sg_ub = torch.where(
                nnz_g <= 1,
                torch.where(nz_g, 1.0, 0.0),
                frob_sg_d * (1.0 + float(d_elem + 16) * _F64_UNIT),
            )
            if use_frob_floor:
                frob_gd_ub = torch.where(nnz_g <= 1, safe_sg_d, (frob_sg_ub * safe_sg_d) * (1.0 + 4.0 * _F64_UNIT))
                if fl_is_tensor:
                    h_g_ub: float | torch.Tensor = torch.where(
                        fl_val > 0.0,
                        ((frob_gd_ub / fl_val.clamp_min(1e-300)) * (1.0 + 4.0 * _F64_UNIT)).clamp(0.0, 1.0),
                        1.0,
                    )
                else:
                    h_g_ub = ((frob_gd_ub / float(fl_val)) * (1.0 + 4.0 * _F64_UNIT)).clamp(0.0, 1.0)
            else:
                h_g_ub = 1.0

            if s_pos:
                eff_step_g_ub = (h_g_ub * s_d) * (1.0 + 8.0 * _F64_UNIT) + 4.0 * _F64_MIN_SUB
                lhs_ub = (gg_val * eff_step_g_ub * frob_sg_ub) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * _F64_MIN_SUB
                cand3 = torch.stack((delta_cand, delta_fb, delta_frob), dim=0).reshape(3, n_blk, d_elem).double()
                prod3 = scaled_g_d.unsqueeze(0) * cand3
                ip3 = prod3.sum(dim=-1)
                abs_ip3 = prod3.abs().sum(dim=-1)
                rhs_lb3 = ip3 - (float(d_elem + 16) * _F64_UNIT) * abs_ip3 - 4.0 * float(d_elem + 2) * _F64_MIN_SUB
                h3_ok = (torch.stack((h_cand_d, h_g_d, h_g_d), dim=0) >= 0.0) if use_frob_floor else True
            else:
                lhs_ub = (gg_val * h_g_ub * frob_sg_ub) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * _F64_MIN_SUB
                cand3 = torch.stack((u_cand, u_fb, u_frob), dim=0).reshape(3, n_blk, d_elem).double()
                prod3 = scaled_g_d.unsqueeze(0) * cand3
                ip3 = prod3.sum(dim=-1)
                abs_ip3 = prod3.abs().sum(dim=-1)
                ip_lb3 = ip3 - (float(d_elem + 16) * _F64_UNIT) * abs_ip3 - 4.0 * float(d_elem + 2) * _F64_MIN_SUB
                h3_d = torch.stack((h_cand_d, h_g_d, h_g_d), dim=0)
                h3_fd = h3_d.float().double()
                rhs_lb3 = h3_fd * ip_lb3 - 4.0 * _F64_UNIT * (h3_fd * ip_lb3).abs() - 4.0 * _F64_MIN_SUB
                h3_ok = h3_d >= 0.0

            ok3 = (~nz_g.unsqueeze(0)) | (h3_ok & torch.isfinite(rhs_lb3) & torch.isfinite(lhs_ub.unsqueeze(0)) & (rhs_lb3 >= lhs_ub.unsqueeze(0)))
            ok, fb_ok, frob_ok = ok3[0], ok3[1], ok3[2]
            failed = ~ok
            n_fail_t = failed.sum(dtype=torch.int64)
            need_frob = failed & (~fb_ok)
            u_fb_fin = torch.where(need_frob[:, None, None], u_frob, u_fb)
            delta_fb_fin = torch.where(need_frob[:, None, None], delta_frob, delta_fb)
            guard_ok = (ok | fb_ok | frob_ok).all()
            delta_eff = torch.where(failed[:, None, None], delta_fb_fin, delta_cand)
            u_eff = torch.where(failed[:, None, None], u_fb_fin, u_cand)
            return delta_eff, u_eff, n_blk, n_fail_t, guard_ok

        # ---- Standard / Strict / Blockwise-Polar Path ----
        frob_eff_d_cached: torch.Tensor | None = None
        if on_cad_is_tensor:
            u_off, _ = rect_frob_normalize(
                g_eff, eps=eps, exact_tiebreak=exact_tb, frob_active_backend_fn=self._frob_active_backend_fn,
                no_host_sync=no_host_sync, sync_counter=sync_counter,
            )
            if rect_block_size is not None:
                u_on, _ = rect_blockwise_nuclear_l2_polar(
                    g_eff, block_size=rect_block_size, steps=ns_steps, order=ns_order, eps=eps,
                    method=block_polar_method,
                    exact_tiebreak=exact_tb, frob_active_backend_fn=self._frob_active_backend_fn,
                    no_host_sync=no_host_sync, sync_counter=sync_counter,
                )
            else:
                u_on, _, frob_eff_d_cached, _, _, _ = _rect_newton_schulz_core(
                    g_eff, steps=ns_steps, order=ns_order, eps=eps,
                    exact_tiebreak=exact_tb, frob_active_backend_fn=self._frob_active_backend_fn,
                    no_host_sync=no_host_sync, sync_counter=sync_counter,
                )
            u_cand = torch.where(on_cadence.to(device=dev, dtype=torch.bool)[:, None, None], u_on, u_off)
        elif not on_cadence:
            u_cand, _ = rect_frob_normalize(
                g_eff, eps=eps, exact_tiebreak=exact_tb, frob_active_backend_fn=self._frob_active_backend_fn,
                no_host_sync=no_host_sync, sync_counter=sync_counter,
            )
        elif rect_block_size is not None:
            u_cand, _ = rect_blockwise_nuclear_l2_polar(
                g_eff, block_size=rect_block_size, steps=ns_steps, order=ns_order, eps=eps,
                method=block_polar_method,
                exact_tiebreak=exact_tb, frob_active_backend_fn=self._frob_active_backend_fn,
                no_host_sync=no_host_sync, sync_counter=sync_counter,
            )
        else:
            u_cand, _, frob_eff_d_cached, _, _, _ = _rect_newton_schulz_core(
                g_eff, steps=ns_steps, order=ns_order, eps=eps,
                exact_tiebreak=exact_tb, frob_active_backend_fn=self._frob_active_backend_fn,
                no_host_sync=no_host_sync, sync_counter=sync_counter,
            )

        if (not use_guard) and (not use_frob_floor):
            if s_is_tensor:
                eff_step_f = s_d.clamp_max(f32_max).float()
                delta_cand = u_cand * eff_step_f[:, None, None]
            else:
                delta_cand = u_cand * min(float(s_d), f32_max)
            return delta_cand, u_cand, 0, zero_i64, torch.ones((), device=dev, dtype=torch.bool)

        if use_frob_floor:
            if frob_eff_d_cached is None:
                _, frob_eff_d_cached, _, _, _, _, _ = _safe_frob_norm_stats(
                    g_eff.reshape(n_blk, -1), eps=0.0, exact_tiebreak=False,
                )
            h_cand_d = _rms_trust_f64(frob_eff_d_cached, fl_val)
        else:
            h_cand_d = torch.ones((n_blk,), device=dev, dtype=torch.float64)

        _, frob_gd, safe_sg_d, scaled_g_d, frob_sg_d, nz_g, _ = _safe_frob_norm_stats(
            g_mat.reshape(n_blk, -1), eps=0.0, exact_tiebreak=exact_tb,
        )
        h_g_d = _rms_trust_f64(frob_gd, fl_val)
        h_cand_d = torch.minimum(h_cand_d, h_g_d).clamp_min(0.0)

        eff_step_cand_f = (h_cand_d * s_d).clamp_max(f32_max).float()
        delta_cand = u_cand * eff_step_cand_f[:, None, None]

        if not use_guard:
            return delta_cand, u_cand, 0, zero_i64, torch.ones((), device=dev, dtype=torch.bool)

        # Certified lower/upper FP64 alignment enclosure on BOTH sides (closes R6-3!)
        d_elem = m_dim * n_dim
        g_scaled_d = scaled_g_d
        nnz_g = (g_mat.reshape(n_blk, d_elem) != 0.0).sum(dim=-1)
        frob_sg_ub = torch.where(
            nnz_g <= 1,
            torch.where(nz_g, 1.0, 0.0),
            frob_sg_d * (1.0 + float(d_elem + 16) * _F64_UNIT),
        )
        frob_gd_ub = torch.where(nnz_g <= 1, safe_sg_d, (frob_sg_ub * safe_sg_d) * (1.0 + 4.0 * _F64_UNIT))
        if use_frob_floor:
            if fl_is_tensor:
                h_g_ub = torch.where(
                    fl_val > 0.0,
                    ((frob_gd_ub / fl_val.clamp_min(1e-300)) * (1.0 + 4.0 * _F64_UNIT)).clamp(0.0, 1.0),
                    1.0,
                )
            else:
                h_g_ub = ((frob_gd_ub / float(fl_val)) * (1.0 + 4.0 * _F64_UNIT)).clamp(0.0, 1.0)
        else:
            h_g_ub = torch.ones_like(frob_sg_d)
        eff_step_g_d = h_g_d * s_d
        if s_pos:
            eff_step_g_ub = (h_g_ub * s_d) * (1.0 + 8.0 * _F64_UNIT) + 4.0 * _F64_MIN_SUB
            lhs_ub = (gg_val * eff_step_g_ub * frob_sg_ub) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * _F64_MIN_SUB
        else:
            lhs_ub = (gg_val * h_g_ub * frob_sg_ub) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * _F64_MIN_SUB

        def _check_align(d_blk: torch.Tensor, u_blk: torch.Tensor, h_d: torch.Tensor, mask_nz: torch.Tensor, gs_d: torch.Tensor, lhs_sub: torch.Tensor) -> torch.Tensor:
            if s_pos:
                prod = gs_d * d_blk.reshape(d_blk.size(0), -1).double()
                ip_sub = prod.sum(dim=-1)
                abs_ip = prod.abs().sum(dim=-1)
                rhs_lb = ip_sub - (float(d_elem + 16) * _F64_UNIT) * abs_ip - 4.0 * float(d_elem + 2) * _F64_MIN_SUB
            else:
                prod = gs_d * u_blk.reshape(u_blk.size(0), -1).double()
                ip_sub = prod.sum(dim=-1)
                abs_ip = prod.abs().sum(dim=-1)
                ip_lb = ip_sub - (float(d_elem + 16) * _F64_UNIT) * abs_ip - 4.0 * float(d_elem + 2) * _F64_MIN_SUB
                h_fd = h_d.float().double()
                rhs_lb = h_fd * ip_lb - 4.0 * _F64_UNIT * (h_fd * ip_lb).abs() - 4.0 * _F64_MIN_SUB
            return (~mask_nz) | ((h_d >= 0.0) & torch.isfinite(rhs_lb) & torch.isfinite(lhs_sub) & (rhs_lb >= lhs_sub))

        ok = _check_align(delta_cand, u_cand, h_cand_d, nz_g, g_scaled_d, lhs_ub)
        failed = ~ok
        n_fail_t = failed.sum(dtype=torch.int64)
        eff_step_g_f = eff_step_g_d.clamp_max(f32_max).float()

        def _compute_fb(sub_g: torch.Tensor, sub_on_cad: bool | torch.Tensor = on_cadence) -> torch.Tensor:
            if isinstance(sub_on_cad, torch.Tensor):
                u_f_off, _ = rect_frob_normalize(sub_g, eps=0.0, exact_tiebreak=exact_tb, no_host_sync=no_host_sync)
                if rect_block_size is not None:
                    u_f_on, _ = rect_blockwise_nuclear_l2_polar(
                        sub_g, block_size=rect_block_size, steps=ns_steps, order="cubic", eps=0.0,
                        method=block_polar_method, exact_tiebreak=exact_tb,
                        no_host_sync=no_host_sync, sync_counter=sync_counter,
                    )
                else:
                    u_f_on, _ = rect_newton_schulz(
                        sub_g, steps=ns_steps, order="cubic", eps=0.0, exact_tiebreak=exact_tb,
                        no_host_sync=no_host_sync,
                    )
                return torch.where(sub_on_cad.to(device=sub_g.device, dtype=torch.bool)[:, None, None], u_f_on, u_f_off)
            if not sub_on_cad:
                u_f, _ = rect_frob_normalize(sub_g, eps=0.0, exact_tiebreak=exact_tb, no_host_sync=no_host_sync)
                return u_f
            if rect_block_size is not None:
                u_f, _ = rect_blockwise_nuclear_l2_polar(
                    sub_g, block_size=rect_block_size, steps=ns_steps, order="cubic", eps=0.0,
                    method=block_polar_method, exact_tiebreak=exact_tb,
                    no_host_sync=no_host_sync, sync_counter=sync_counter,
                )
                return u_f
            u_f, _ = rect_newton_schulz(
                sub_g, steps=ns_steps, order="cubic", eps=0.0, exact_tiebreak=exact_tb,
                no_host_sync=no_host_sync,
            )
            return u_f

        if fast_mode:
            u_fb = _compute_fb(g_mat, on_cadence)
            delta_fb = u_fb * eff_step_g_f[:, None, None]
            fb_ok = _check_align(delta_fb, u_fb, h_g_d, nz_g, g_scaled_d, lhs_ub)
            need_frob = failed & (~fb_ok)
            u_frob = _inward_unit_vectors_f32(
                g_mat.reshape(n_blk, -1), nz_g, safe_sg_d, frob_gd,
                no_host_sync=no_host_sync, scaled_d=scaled_g_d, frob_scaled_d=frob_sg_d,
            ).reshape(n_blk, m_dim, n_dim)
            delta_frob = u_frob * eff_step_g_f[:, None, None]
            frob_ok = _check_align(delta_frob, u_frob, h_g_d, nz_g, g_scaled_d, lhs_ub)
            u_fb_fin = torch.where(need_frob[:, None, None], u_frob, u_fb)
            delta_fb_fin = torch.where(need_frob[:, None, None], delta_frob, delta_fb)
            guard_ok = (ok | fb_ok | frob_ok).all()
            delta_eff = torch.where(failed[:, None, None], delta_fb_fin, delta_cand)
            u_eff = torch.where(failed[:, None, None], u_fb_fin, u_cand)
            return delta_eff, u_eff, n_blk, n_fail_t, guard_ok

        if bool(failed.any().item()):
            sub_cad = on_cadence[failed] if on_cad_is_tensor else on_cadence
            u_fb = _compute_fb(g_mat[failed], sub_cad)
            delta_fb = u_fb * eff_step_g_f[failed][:, None, None]
            fb_ok = _check_align(delta_fb, u_fb, h_g_d[failed], nz_g[failed], g_scaled_d[failed], lhs_ub[failed])
            guard_ok_sub = fb_ok
            if not bool(fb_ok.all().item()):
                bad_local = ~fb_ok
                u_frob_s, _ = rect_frob_normalize(g_mat[failed][bad_local], eps=0.0, exact_tiebreak=exact_tb)
                delta_frob_s = u_frob_s * eff_step_g_f[failed][bad_local][:, None, None]
                frob_ok_s = _check_align(
                    delta_frob_s, u_frob_s, h_g_d[failed][bad_local], nz_g[failed][bad_local],
                    g_scaled_d[failed][bad_local], lhs_ub[failed][bad_local],
                )
                u_fb = u_fb.clone()
                delta_fb = delta_fb.clone()
                u_fb[bad_local] = u_frob_s
                delta_fb[bad_local] = delta_frob_s
                guard_ok_sub = fb_ok.clone()
                guard_ok_sub[bad_local] = frob_ok_s
            delta_eff = delta_cand.clone()
            u_eff = u_cand.clone()
            delta_eff[failed] = delta_fb
            u_eff[failed] = u_fb
            return delta_eff, u_eff, n_blk, n_fail_t, guard_ok_sub.all()
        return delta_cand, u_cand, n_blk, zero_i64, torch.ones((), device=dev, dtype=torch.bool)

    def _guarded_vector_direction(
        self,
        g_vec: torch.Tensor,      # [N, D] FP32 current gradient
        g_eff: torch.Tensor,      # [N, D] FP32 momentum / Nesterov candidate
        eps: float,
        frob_floor: float,
        guard_gamma: float,
        step_scale: float = 1.0,
        fast_mode: bool = False,
        pre_guard_damp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """Rowwise / per-channel ℓ₂ dual direction with exact measured FP64 inward norm & zero-slack guard (closes A1 #2 & #3!).

        Returns `(delta_eff [N, D], u_eff [N, D], frob_eff [N], delta_checks, delta_restarts_t)`
        where `delta_eff` is the exact FP32 update verified by the FP64 alignment guard.
        """
        exact_tb = not fast_mode
        s_d = float(step_scale)
        f32_max = float(torch.finfo(torch.float32).max)
        zero_i64 = torch.zeros((), device=g_vec.device, dtype=torch.int64)
        frob_eff, frob_eff_d, safe_seff_d, _, _, _, active_eff = _safe_frob_norm_full(
            g_eff, eps=eps, exact_tiebreak=exact_tb, frob_active_backend_fn=self._frob_active_backend_fn
        )
        u_cand = _inward_unit_vectors_f32(g_eff, active_eff, safe_seff_d, frob_eff_d)
        h_cand_d = _rms_trust_f64(frob_eff_d, frob_floor)
        if pre_guard_damp is not None:
            h_cand_d = h_cand_d * pre_guard_damp.double().clamp(0.0, 1.0)

        if guard_gamma <= 0.0 and frob_floor <= 0.0:
            eff_step_f = (h_cand_d * s_d).clamp_max(f32_max).float()
            delta_cand = u_cand * eff_step_f.unsqueeze(-1)
            return delta_cand, u_cand, frob_eff, 0, zero_i64, torch.ones((), device=g_vec.device, dtype=torch.bool)

        _, frob_gd, safe_sg_d, _, _, nz_g, _ = _safe_frob_norm_full(
            g_vec, eps=0.0, exact_tiebreak=exact_tb
        )
        h_g_d = _rms_trust_f64(frob_gd, frob_floor)
        h_cand_d = torch.minimum(h_cand_d, h_g_d).clamp_min(0.0)

        eff_step_cand_f = (h_cand_d * s_d).clamp_max(f32_max).float()
        delta_cand = u_cand * eff_step_cand_f.unsqueeze(-1)

        if guard_gamma <= 0.0:
            return delta_cand, u_cand, frob_eff, 0, zero_i64, torch.ones((), device=g_vec.device, dtype=torch.bool)

        # Certified lower/upper FP64 alignment enclosure on BOTH sides (closes R6-3!)
        g_vec_d = g_vec.double()
        d_elem = int(g_vec_d.size(-1))
        f64_min_sub = math.nextafter(0.0, 1.0)
        g_scaled_d = torch.where(
            nz_g.unsqueeze(-1),
            g_vec_d / safe_sg_d.unsqueeze(-1),
            torch.zeros_like(g_vec_d),
        )
        nnz_g = (g_vec_d != 0.0).sum(dim=-1)
        frob_sg_d = torch.where(nz_g, frob_gd / safe_sg_d, torch.zeros_like(safe_sg_d))
        frob_sg_ub = torch.where(
            nnz_g <= 1,
            torch.where(nz_g, torch.ones_like(frob_sg_d), torch.zeros_like(frob_sg_d)),
            frob_sg_d * (1.0 + float(d_elem + 16) * _F64_UNIT),
        )
        frob_gd_ub = torch.where(nnz_g <= 1, safe_sg_d, (frob_sg_ub * safe_sg_d) * (1.0 + 4.0 * _F64_UNIT))
        h_g_ub = (
            ((frob_gd_ub / float(frob_floor)) * (1.0 + 4.0 * _F64_UNIT)).clamp(0.0, 1.0)
            if frob_floor > 0.0
            else torch.ones_like(frob_sg_d)
        )
        eff_step_g_d = h_g_d * s_d
        if s_d > 0.0:
            eff_step_g_ub = (h_g_ub * s_d) * (1.0 + 8.0 * _F64_UNIT) + 4.0 * f64_min_sub
            lhs_ub = (float(guard_gamma) * eff_step_g_ub * frob_sg_ub) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * f64_min_sub
        else:
            lhs_ub = (float(guard_gamma) * h_g_ub * frob_sg_ub) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * f64_min_sub

        def _check_vec_align(d_v: torch.Tensor, u_v: torch.Tensor, h_d: torch.Tensor) -> torch.Tensor:
            if s_d > 0.0:
                prod = g_scaled_d * d_v.double()
                ip_v = prod.sum(dim=-1)
                abs_ip = prod.abs().sum(dim=-1)
                rhs_lb = ip_v - (float(d_elem + 16) * _F64_UNIT) * abs_ip - 4.0 * float(d_elem + 2) * f64_min_sub
            else:
                prod = g_scaled_d * u_v.double()
                ip_v = prod.sum(dim=-1)
                abs_ip = prod.abs().sum(dim=-1)
                ip_lb = ip_v - (float(d_elem + 16) * _F64_UNIT) * abs_ip - 4.0 * float(d_elem + 2) * f64_min_sub
                h_fd = h_d.float().double()
                rhs_lb = h_fd * ip_lb - 4.0 * _F64_UNIT * (h_fd * ip_lb).abs() - 4.0 * f64_min_sub
            return (~nz_g) | ((h_d >= 0.0) & torch.isfinite(rhs_lb) & torch.isfinite(lhs_ub) & (rhs_lb >= lhs_ub))

        ok = _check_vec_align(delta_cand, u_cand, h_cand_d)

        failed = ~ok
        n_fail_t = failed.sum(dtype=torch.int64)
        eff_step_g_f = eff_step_g_d.clamp_max(f32_max).float()
        if fast_mode or bool(failed.any().item()):
            u_fb = _inward_unit_vectors_f32(g_vec, nz_g, safe_sg_d, frob_gd)
            delta_fb = u_fb * eff_step_g_f.unsqueeze(-1)
            fb_ok = _check_vec_align(delta_fb, u_fb, h_g_d)
            guard_ok = (ok | fb_ok).all()
            delta_eff = torch.where(failed.unsqueeze(-1), delta_fb, delta_cand)
            u_eff = torch.where(failed.unsqueeze(-1), u_fb, u_cand)
            return delta_eff, u_eff, frob_eff, int(g_vec.size(0)), n_fail_t, guard_ok
        return delta_cand, u_cand, frob_eff, int(g_vec.size(0)), zero_i64, torch.ones((), device=g_vec.device, dtype=torch.bool)

    def _validate_cross_buffer_overlap(self, active_entries: list[tuple[dict, torch.Tensor, torch.Tensor]]) -> None:
        """Reject any storage overlap between an active writable tensor and ANY optimizer param/state (active OR inactive!) in O(K log K) (closes C5 #13!)."""
        active_param_ids = {id(p) for _grp, p, _g in active_entries}
        spans_by_dev: dict[torch.device, list[tuple[int, int, bool, str]]] = {}
        seen_state_param_ids: set[int] = set()

        for g_idx, group in enumerate(self.param_groups):
            for p_idx, p in enumerate(group["params"]):
                is_act = id(p) in active_param_ids
                sp = _tensor_byte_span(p)
                if sp is not None:
                    spans_by_dev.setdefault(p.device, []).append(
                        (sp[0], sp[1], is_act, f"param[{g_idx}:{p_idx}]({'active' if is_act else 'inactive'})")
                    )
                if p.grad is not None:
                    g_sp = _tensor_byte_span(p.grad)
                    if g_sp is not None:
                        spans_by_dev.setdefault(p.grad.device, []).append(
                            (g_sp[0], g_sp[1], False, f"grad[{g_idx}:{p_idx}]")
                        )
                st = self.state.get(p)
                if isinstance(st, dict):
                    seen_state_param_ids.add(id(p))
                    for sk in ("momentum", "row_rms", "scalar_rms"):
                        t = dict.get(st, sk)
                        if isinstance(t, torch.Tensor):
                            st_sp = _tensor_byte_span(t)
                            if st_sp is not None:
                                spans_by_dev.setdefault(t.device, []).append(
                                    (st_sp[0], st_sp[1], is_act, f"state[{g_idx}:{p_idx}].{sk}({'active' if is_act else 'inactive'})")
                                )

        # Also check any stray state entries whose parameter key is not currently in param_groups
        for p_k, st in self.state.items():
            if id(p_k) in seen_state_param_ids or (not isinstance(st, dict)):
                continue
            for sk in ("momentum", "row_rms", "scalar_rms"):
                t = dict.get(st, sk)
                if isinstance(t, torch.Tensor):
                    st_sp = _tensor_byte_span(t)
                    if st_sp is not None:
                        spans_by_dev.setdefault(t.device, []).append(
                            (st_sp[0], st_sp[1], False, f"orphan_state.{sk}")
                        )

        for _dev, spans in spans_by_dev.items():
            spans.sort(key=lambda x: (x[0], x[1]))
            max_hi_all = -1
            max_lbl_all = ""
            max_hi_act = -1
            max_lbl_act = ""
            for lo, hi, is_act, lbl in spans:
                if is_act and lo < max_hi_all:
                    raise ValueError(
                        f"step: writable storage overlap detected between {max_lbl_all} and {lbl}"
                    )
                if (not is_act) and lo < max_hi_act:
                    raise ValueError(
                        f"step: active writable storage overlap with inactive buffer between {max_lbl_act} and {lbl}"
                    )
                if hi > max_hi_all:
                    max_hi_all = hi
                    max_lbl_all = lbl
                if is_act and hi > max_hi_act:
                    max_hi_act = hi
                    max_lbl_act = lbl

    @torch.no_grad()
    def step(self, closure=None):
        """Genuinely two-phase atomic ATG optimizer step (closes Astra A3, A1, A7, C5!).

        Phase 0 (always runs, even in `fast_mode=True`): validates all group configs, shapes,
        dtypes, box bounds, and cross-buffer storage aliasing (zero GPU->CPU syncs!).
        Phase 1: stages proposed `(param, momentum[, row_rms, scalar_rms])` updates WITHOUT mutating
        any live tensor, state dict, step counter, or guard telemetry.
        Phase 2: commits ALL updates atomically iff EVERY active parameter's input, momentum, RMS
        state, and target-dtype output are finite; otherwise skips the entire step with zero
        mutations and increments `nonfinite_skips` (on-device with zero GPU->CPU syncs in CUDA
        steady-state `fast_mode=True`!).
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        fast_mode = bool(self._fast_train)

        # ---- Phase 0: Immutable Config, Structural & Cross-Buffer Overlap Preflight (ALWAYS runs!) ----
        active_entries: list[tuple[dict, torch.Tensor, torch.Tensor]] = []
        active_devices: set[torch.device] = set()
        all_allocated = True
        all_fast_tx_ok = True
        all_batched_cuda_eligible = True
        any_batched_cuda_eligible = False
        hybrid_fallback_only_rect = True
        for group in self.param_groups:
            self._validate_group_config(group, "step")
            for p in group["params"]:
                st = self.state.get(p)
                # R8-1: Validate EVERY parameter (including inactive p.grad is None) BEFORE early skip!
                self._validate_param_and_state_entry(self.mode, p, group, st, "step")
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse or g.layout != torch.strided or g.is_nested:
                    raise RuntimeError("ChordATGOptim does not support sparse/nested gradients")
                if not g.is_floating_point():
                    raise ValueError(f"step: gradient must be floating-point, got {g.dtype}")
                if g.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise TypeError(
                        f"step: ChordATGOptim supports only float32/float16/bfloat16 gradients, got {g.dtype} (closes R7-2!)"
                    )
                if g.device != p.device or tuple(g.shape) != tuple(p.shape):
                    raise ValueError(f"Gradient shape/device mismatch for param shape {tuple(p.shape)}")
                if st is None or len(st) == 0:
                    all_allocated = False
                    all_fast_tx_ok = False
                else:
                    mom_t = dict.get(st, "momentum")
                    if (
                        (not p.is_contiguous())
                        or (p.dtype not in (torch.float16, torch.float32))
                        or (float(group["eps"]) not in _CUDA_SUPPORTED_EPS)
                        or mom_t is None
                        or (not mom_t.is_contiguous())
                        or mom_t.dtype != torch.float32
                        or mom_t.device != p.device
                    ):
                        all_fast_tx_ok = False
                is_be = self._is_batched_cuda_eligible(group, p, g)
                if is_be:
                    any_batched_cuda_eligible = True
                else:
                    all_batched_cuda_eligible = False
                    if (
                        str(group["kind"]) != "rect_matrix"
                        or p.numel() == 0
                        or (not p.is_contiguous())
                        or p.dtype not in (torch.float16, torch.float32)
                    ):
                        hybrid_fallback_only_rect = False
                active_entries.append((group, p, g))
                active_devices.add(p.device)

        if not active_entries:
            return loss
        self._validate_cross_buffer_overlap(active_entries)

        # Determine if we can execute a zero-sync on-device CUDA two-phase transaction
        single_cuda_dev = (
            next(iter(active_devices))
            if (len(active_devices) == 1 and next(iter(active_devices)).type == "cuda")
            else None
        )

        # ---- Fast SM 7.5 Batched O6 Dispatcher (`<= 5` launches / 0 host syncs even when `ns_cadence > 1`!) ----
        fk67_mod = None
        fk67_ext = None
        if fast_mode and self.mode == "O6" and self._use_batched_cuda_dispatcher and single_cuda_dev is not None and any_batched_cuda_eligible:
            fk67_mod = _get_fast_kernels_mod()
            if fk67_mod is not None:
                fk67_ext = fk67_mod.get_fast_cuda_ext(strict=False)

        def _canonicalize_o6_states_for_dispatcher(disp_obj) -> None:
            """Promote validated O6 `_ATGParamState` / plain dicts to `_DispatcherParamState` after load/strict steps (B3!)."""
            for _, p_c, _ in active_entries:
                st_c = self.state.get(p_c)
                if not isinstance(st_c, dict) or len(st_c) == 0:
                    continue
                if isinstance(st_c, fk67_mod._DispatcherParamState):
                    owner_c = object.__getattribute__(st_c, "_owner_ref")()
                    if owner_c is disp_obj:
                        continue
                    if owner_c is not None:
                        owner_c._flush_single_param_step(p_c, st_c)
                cur_s = int(dict.__getitem__(st_c, "step"))
                mom_live = dict.__getitem__(st_c, "momentum")
                self.state[p_c] = fk67_mod._DispatcherParamState(
                    disp_obj, p_c, {"step": cur_s, "momentum": mom_live}
                )
                disp_obj._get_param_step_dev(p_c, init_val=cur_s).fill_(cur_s)
                disp_obj._param_step_host_override.discard(id(p_c))

        # Path 1: 100% of active params are batched-CUDA-eligible -> delegate directly to `BatchedATGStepDispatcher`!
        if fk67_ext is not None and fk67_mod is not None and all_batched_cuda_eligible:
            disp = self._get_batched_dispatcher()
            assert disp is not None
            need_canon_1 = all_allocated and all_fast_tx_ok and any(
                (not isinstance(self.state.get(p), fk67_mod._DispatcherParamState))
                or object.__getattribute__(self.state.get(p), "_owner_ref")() is not disp
                for _, p, _ in active_entries
            )
            if (
                self._pending_fast_steps
                or self._fast_tx_dirty
                or (
                    bool(self._pending_disp_steps)
                    and (
                        need_canon_1
                        or any(id(p) in disp._param_step_host_override for _, p, _ in active_entries)
                    )
                )
            ):
                self._flush_fast_step_counters()
            if need_canon_1:
                _canonicalize_o6_states_for_dispatcher(disp)
            d_chk, cad_entries, pre_steps = self._prepare_disp_step_telemetry(active_entries)
            tel = disp.step(self.param_groups, self.state)
            cdev = fk67_mod._canon_dev(single_cuda_dev)
            self._record_disp_step_telemetry(cdev, disp, d_chk, cad_entries, pre_steps)
            self._last_step_telemetry = tel
            return loss

        # Path 2: Hybrid Batched + Auxiliary `rect_matrix` Steady-State Atomic CUDA Step (0 host syncs on ChordV67!)
        if (
            fk67_ext is not None
            and fk67_mod is not None
            and all_allocated
            and all_fast_tx_ok
            and any_batched_cuda_eligible
            and hybrid_fallback_only_rect
        ):
            disp = self._get_batched_dispatcher()
            if disp is not None:
                need_canon_2 = any(
                    (not isinstance(self.state.get(p), fk67_mod._DispatcherParamState))
                    or object.__getattribute__(self.state.get(p), "_owner_ref")() is not disp
                    for _, p, _ in active_entries
                )
                if (
                    self._pending_fast_steps
                    or self._fast_tx_dirty
                    or (
                        bool(self._pending_disp_steps)
                        and (
                            need_canon_2
                            or any(id(p) in disp._param_step_host_override for _, p, _ in active_entries)
                        )
                    )
                ):
                    self._flush_fast_step_counters()
                if need_canon_2:
                    _canonicalize_o6_states_for_dispatcher(disp)
                return self._step_hybrid_batched_cuda(
                    fk67_mod, fk67_ext, disp, single_cuda_dev, active_entries, loss
                )

        use_fast_cuda_tx = (
            fast_mode
            and self.mode == "O6"
            and all_allocated
            and all_fast_tx_ok
            and (single_cuda_dev is not None)
            and (self._commit_step_backend_fn is not None)
        )
        any_cadence_gt1 = any(int(g.get("ns_cadence", 1)) > 1 for g in self.param_groups)
        if (not use_fast_cuda_tx) or any_cadence_gt1 or self._dispatcher_dirty:
            # Resolve deferred committed step counters BEFORE cadence selection or switching away from batched dispatcher!
            self._flush_fast_step_counters()

        # Optional on-device transaction flags (for CUDA stage kernels & zero-sync fast CUDA commit)
        bad_flag_dev: torch.Tensor | None = None
        tmp_restarts_dev: torch.Tensor | None = None
        nonfinite_skips_dev: torch.Tensor | None = None
        if single_cuda_dev is not None and (
            use_fast_cuda_tx
            or self._clos3_backend_fn is not None
            or self._rowwise_backend_fn is not None
            or self._softsign_backend_fn is not None
        ):
            bad_flag_dev, tmp_restarts_dev, nonfinite_skips_dev = self._get_fast_tx_buffers(single_cuda_dev)
            bad_flag_dev.zero_()
            tmp_restarts_dev.zero_()

        # ---- Phase 1: Stage Proposed Updates (ZERO live mutations!) ----
        # Each staged entry: (p, st_existing, next_step, p_prop, mom_prop, row_rms_prop, scalar_rms_prop)
        staged: list[tuple[torch.Tensor, dict | None, int, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
        ok_tensors: list[torch.Tensor] = []
        total_delta_checks = 0
        total_delta_ns_exec = 0
        total_delta_off_cad = 0
        delta_restarts_tensors: list[torch.Tensor] = []

        def _get_read_only_state(
            p: torch.Tensor,
            shape: tuple[int, ...],
            *,
            row_rms_count: int | None = None,
            scalar_rms_shape: tuple[int, ...] | None = None,
        ) -> tuple[dict | None, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
            st = self.state.get(p)
            if st is None or len(st) == 0:
                with torch.inference_mode(False):
                    mom_r = torch.zeros(shape, device=p.device, dtype=torch.float32)
                    rr_r = torch.zeros((row_rms_count,), device=p.device, dtype=torch.float32) if row_rms_count is not None else None
                    sr_r = torch.zeros(scalar_rms_shape, device=p.device, dtype=torch.float32) if scalar_rms_shape is not None else None
                return None, mom_r, rr_r, sr_r, 1
            mom_r = dict.__getitem__(st, "momentum")
            if (not mom_r.is_contiguous()) or mom_r.dtype != torch.float32 or mom_r.device != p.device:
                mom_r = mom_r.detach().to(device=p.device, dtype=torch.float32).contiguous()
            rr_r = dict.get(st, "row_rms")
            if rr_r is not None and ((not rr_r.is_contiguous()) or rr_r.dtype != torch.float32 or rr_r.device != p.device):
                rr_r = rr_r.detach().to(device=p.device, dtype=torch.float32).contiguous()
            sr_r = dict.get(st, "scalar_rms")
            if sr_r is not None and ((not sr_r.is_contiguous()) or sr_r.dtype != torch.float32 or sr_r.device != p.device):
                sr_r = sr_r.detach().to(device=p.device, dtype=torch.float32).contiguous()
            cur_step = int(dict.__getitem__(st, "step"))
            return st, mom_r, rr_r, sr_r, cur_step + 1

        def _record_ok(ok_t: torch.Tensor) -> None:
            if use_fast_cuda_tx and bad_flag_dev is not None:
                bad_flag_dev.add_((~ok_t).to(dtype=torch.int32).reshape(1))
            else:
                ok_tensors.append(ok_t)

        for group in self.param_groups:
            kind = str(group["kind"])
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta = float(group["beta"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            ns_order = str(group["ns_order"])
            nesterov = bool(group["nesterov"])
            rms_floor = float(group.get("rms_floor", 0.0))
            guard_gamma = float(group.get("guard_gamma", 0.0))
            box_bounds = group.get("box_bounds")
            rect_block_size = group.get("rect_block_size")
            ns_cadence = int(group.get("ns_cadence", 1))
            wd_mul = 1.0 - lr * wd

            if kind == "rect_matrix":
                buckets: dict[tuple[int, int, torch.device, bool], list[tuple[torch.Tensor, torch.Tensor, dict | None, torch.Tensor, int]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    m = int(p.size(0))
                    n = int(p.numel() // m)
                    st_ex, mom_old, _, _, next_step = _get_read_only_state(p, tuple(p.shape))
                    on_cad = ((next_step - 1) % ns_cadence) == 0
                    buckets.setdefault((m, n, p.device, on_cad), []).append((p, p.grad, st_ex, mom_old, next_step))
                for (m, n, dev, on_cad), items in buckets.items():
                    with _autocast_disabled(dev):
                        g_mat = torch.stack(
                            [g.detach().resolve_conj().resolve_neg().float().reshape(m, n) for _, g, _, _, _ in items],
                            dim=0,
                        )
                        mom_old_stk = torch.stack([mo.reshape(m, n) for _, _, _, mo, _ in items], dim=0)
                        g_scaled = g_mat * (1.0 - beta)
                        mom_new = mom_old_stk * beta + g_scaled
                        g_eff = mom_new * beta + g_scaled if nesterov else mom_new

                        frob_floor = math.sqrt(float(m * n)) * rms_floor if rms_floor > 0.0 else 0.0
                        step_scale = lr * math.sqrt(float(m) / float(n)) * float(group["rect_lr_scale"])
                        deltas, _u_eff, d_chk, d_rst, g_ok = self._guarded_matrix_direction(
                            g_mat, g_eff, ns_steps, ns_order, eps, frob_floor, guard_gamma,
                            step_scale=step_scale, fast_mode=fast_mode,
                            rect_block_size=rect_block_size, on_cadence=on_cad,
                            block_polar_method=str(group.get("block_polar_method", "svd")),
                        )
                        if on_cad:
                            total_delta_ns_exec += len(items)
                        else:
                            total_delta_off_cad += len(items)
                        total_delta_checks += d_chk
                        if use_fast_cuda_tx and tmp_restarts_dev is not None and guard_gamma > 0.0:
                            tmp_restarts_dev.add_(d_rst.reshape(1))
                        elif guard_gamma > 0.0:
                            delta_restarts_tensors.append(d_rst)

                        for idx_i, (p, _, st_ex, mom_old_i, next_step) in enumerate(items):
                            p_old = p.detach()
                            p_f32 = p_old.float()
                            if wd != 0.0:
                                p_f32 = p_f32 * wd_mul
                            p_f32 = p_f32 - deltas[idx_i].reshape_as(p_f32)
                            if box_bounds is not None:
                                lo_in, hi_in = vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p.dtype)
                                p_f32 = p_f32.clamp(lo_in, hi_in)
                            p_prop = p_f32.to(p.dtype)
                            mom_prop = mom_new[idx_i].reshape_as(mom_old_i).contiguous()
                            ok_i = (
                                g_ok
                                & torch.isfinite(p_old).all()
                                & torch.isfinite(g_mat[idx_i]).all()
                                & torch.isfinite(mom_old_i).all()
                                & torch.isfinite(mom_prop).all()
                                & torch.isfinite(p_prop).all()
                            )
                            _record_ok(ok_i)
                            staged.append((p, st_ex, next_step, p_prop, mom_prop, None, None))
                continue

            for p in group["params"]:
                if p.grad is None:
                    continue
                g_raw = p.grad

                with _autocast_disabled(p.device):
                    if kind == "clos3_block":
                        k = int(p.size(-1))
                        n_blk = p.numel() // (k * k)
                        st_ex, mom_old, _, _, next_step = _get_read_only_state(p, (n_blk, k, k))
                        on_cad = ((next_step - 1) % ns_cadence) == 0
                        frob_floor = float(k) * rms_floor if rms_floor > 0.0 else 0.0
                        step_scale = lr * math.sqrt(float(k)) * float(group["polar_lr_scale"])

                        if (
                            on_cad
                            and self._clos3_backend_fn is not None
                            and bad_flag_dev is not None
                            and (eps in _CUDA_SUPPORTED_EPS)
                            and p.is_cuda
                            and p.device == single_cuda_dev
                            and k in (8, 16)
                            and p.is_contiguous()
                            and (not p.is_conj())
                            and (not p.is_neg())
                            and p.dtype in (torch.float16, torch.float32)
                            and g_raw.dtype in (torch.float16, torch.float32)
                            and box_bounds is None
                        ):
                            g_clean = g_raw.detach().resolve_conj().resolve_neg().contiguous()
                            with torch.inference_mode(False):
                                p_prop = torch.empty_like(p)
                                mom_prop = torch.empty_like(mom_old)
                            rdev = tmp_restarts_dev if guard_gamma > 0.0 else None
                            self._clos3_backend_fn(
                                p, p_prop, g_clean, mom_old, mom_prop,
                                lr, wd, beta, eps, step_scale,
                                ns_steps, ns_order, nesterov, frob_floor, guard_gamma, rdev, bad_flag_dev,
                            )
                            total_delta_ns_exec += int(n_blk)
                            if guard_gamma > 0.0:
                                total_delta_checks += int(n_blk)
                            staged.append((p, st_ex, next_step, p_prop, mom_prop, None, None))
                            continue

                        g_blk = g_raw.detach().resolve_conj().resolve_neg().float().reshape(n_blk, k, k)
                        g_scaled = g_blk * (1.0 - beta)
                        mom_prop = (mom_old * beta + g_scaled).contiguous()
                        g_eff = mom_prop * beta + g_scaled if nesterov else mom_prop

                        deltas, _u_eff, d_chk, d_rst, g_ok = self._guarded_matrix_direction(
                            g_blk, g_eff, ns_steps, ns_order, eps, frob_floor, guard_gamma,
                            step_scale=step_scale, fast_mode=fast_mode, on_cadence=on_cad,
                        )
                        if on_cad:
                            total_delta_ns_exec += int(n_blk)
                        else:
                            total_delta_off_cad += int(n_blk)
                        total_delta_checks += d_chk
                        if use_fast_cuda_tx and tmp_restarts_dev is not None and guard_gamma > 0.0:
                            tmp_restarts_dev.add_(d_rst.reshape(1))
                        elif guard_gamma > 0.0:
                            delta_restarts_tensors.append(d_rst)

                        p_old = p.detach()
                        p_f32 = p_old.float()
                        if wd != 0.0:
                            p_f32 = p_f32 * wd_mul
                        p_f32 = p_f32 - deltas.reshape_as(p_f32)
                        if box_bounds is not None:
                            lo_in, hi_in = vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p.dtype)
                            p_f32 = p_f32.clamp(lo_in, hi_in)
                        p_prop = p_f32.to(p.dtype)
                        ok_i = (
                            g_ok
                            & torch.isfinite(p_old).all()
                            & torch.isfinite(g_blk).all()
                            & torch.isfinite(mom_old).all()
                            & torch.isfinite(mom_prop).all()
                            & torch.isfinite(p_prop).all()
                        )
                        _record_ok(ok_i)
                        staged.append((p, st_ex, next_step, p_prop, mom_prop, None, None))

                    elif kind in ("vocab_row", "head_row", "tied_vocab_row", "pos_row"):
                        d_row = int(p.size(-1))
                        n_rows = int(p.numel() // d_row)
                        want_row_rms = n_rows if (self.mode in ("O7", "O8") and kind in VOCAB_ROW_KINDS) else None
                        st_ex, mom_old, row_rms_old, _, next_step = _get_read_only_state(
                            p, tuple(p.shape), row_rms_count=want_row_rms
                        )
                        frob_floor = math.sqrt(float(d_row)) * rms_floor if rms_floor > 0.0 else 0.0
                        sqrt_d = math.sqrt(float(d_row))
                        b_in = lr * float(group["emb_lr_scale"])
                        b_out = lr * float(group["head_logit_scale"])
                        if kind in ("vocab_row", "pos_row"):
                            r_star = b_in * sqrt_d
                        elif kind == "head_row":
                            r_star = b_out / sqrt_d
                        else:
                            r_star = min(b_in * sqrt_d, b_out / sqrt_d)

                        if (
                            self._rowwise_backend_fn is not None
                            and bad_flag_dev is not None
                            and (eps in _CUDA_SUPPORTED_EPS)
                            and row_rms_old is None
                            and p.is_cuda
                            and p.device == single_cuda_dev
                            and p.is_contiguous()
                            and (not p.is_conj())
                            and (not p.is_neg())
                            and p.dtype in (torch.float16, torch.float32)
                            and g_raw.dtype in (torch.float16, torch.float32)
                            and box_bounds is None
                        ):
                            g_clean = g_raw.detach().resolve_conj().resolve_neg().contiguous()
                            with torch.inference_mode(False):
                                p_prop = torch.empty_like(p)
                                mom_prop = torch.empty_like(mom_old)
                            rdev = tmp_restarts_dev if guard_gamma > 0.0 else None
                            self._rowwise_backend_fn(
                                p, p_prop, g_clean, mom_old, mom_prop,
                                n_rows, d_row, lr, wd, beta, eps,
                                r_star, nesterov, frob_floor, guard_gamma, rdev, bad_flag_dev,
                            )
                            if guard_gamma > 0.0:
                                total_delta_checks += int(n_rows)
                            staged.append((p, st_ex, next_step, p_prop, mom_prop, None, None))
                            continue

                        g_rows = g_raw.detach().resolve_conj().resolve_neg().float().reshape(n_rows, d_row)
                        mom_old_r = mom_old.reshape(n_rows, d_row)
                        g_scaled = g_rows * (1.0 - beta)
                        mom_new_r = mom_old_r * beta + g_scaled
                        g_eff = mom_new_r * beta + g_scaled if nesterov else mom_new_r

                        # Compute O7/O8 scale-safe row RMS EMA in FP64 BEFORE narrowing (closes A3 & A5!)
                        pre_damp = None
                        new_row_rms = None
                        if row_rms_old is not None:
                            _, g_frob_d, _, _, _, _, _ = _safe_frob_norm_full(g_rows, eps=0.0, exact_tiebreak=False)
                            _, eff_frob_d, _, _, _, _, _ = _safe_frob_norm_full(g_eff, eps=0.0, exact_tiebreak=False)
                            cur_g_rms_d = g_frob_d / sqrt_d
                            new_row_rms, rms_hat = _scale_safe_rms_ema_update(row_rms_old, cur_g_rms_d, beta2, next_step)
                            eff_rms_d = eff_frob_d / sqrt_d
                            pre_damp = (eff_rms_d / rms_hat.double().clamp_min(1e-12)).clamp(0.0, 1.0)

                        deltas, _u_eff, _, d_chk, d_rst, g_ok = self._guarded_vector_direction(
                            g_rows, g_eff, eps, frob_floor, guard_gamma,
                            step_scale=r_star, fast_mode=fast_mode, pre_guard_damp=pre_damp,
                        )
                        total_delta_checks += d_chk
                        if use_fast_cuda_tx and tmp_restarts_dev is not None and guard_gamma > 0.0:
                            tmp_restarts_dev.add_(d_rst.reshape(1))
                        elif guard_gamma > 0.0:
                            delta_restarts_tensors.append(d_rst)

                        p_old = p.detach()
                        p_f32 = p_old.float()
                        if wd != 0.0:
                            p_f32 = p_f32 * wd_mul
                        p_f32 = p_f32 - deltas.reshape_as(p_f32)
                        if box_bounds is not None:
                            lo_in, hi_in = vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p.dtype)
                            p_f32 = p_f32.clamp(lo_in, hi_in)
                        p_prop = p_f32.to(p.dtype)
                        mom_prop = mom_new_r.reshape_as(mom_old).contiguous()
                        ok_i = (
                            g_ok
                            & torch.isfinite(p_old).all()
                            & torch.isfinite(g_rows).all()
                            & torch.isfinite(mom_old).all()
                            & torch.isfinite(mom_prop).all()
                            & torch.isfinite(p_prop).all()
                        )
                        if row_rms_old is not None and new_row_rms is not None:
                            ok_i = ok_i & torch.isfinite(row_rms_old).all() & (row_rms_old >= 0.0).all() & torch.isfinite(new_row_rms).all()
                        _record_ok(ok_i)
                        staged.append((p, st_ex, next_step, p_prop, mom_prop, new_row_rms, None))

                    elif kind == "filter_dw":
                        c_out = int(p.size(0))
                        q_taps = int(p.numel() // c_out)
                        st_ex, mom_old, _, _, next_step = _get_read_only_state(p, tuple(p.shape))
                        frob_floor = math.sqrt(float(q_taps)) * rms_floor if rms_floor > 0.0 else 0.0
                        step_scale = (lr * float(group["dw_lr_scale"])) / math.sqrt(float(q_taps))

                        if (
                            self._rowwise_backend_fn is not None
                            and bad_flag_dev is not None
                            and (eps in _CUDA_SUPPORTED_EPS)
                            and p.is_cuda
                            and p.device == single_cuda_dev
                            and p.is_contiguous()
                            and (not p.is_conj())
                            and (not p.is_neg())
                            and p.dtype in (torch.float16, torch.float32)
                            and g_raw.dtype in (torch.float16, torch.float32)
                            and box_bounds is None
                        ):
                            g_clean = g_raw.detach().resolve_conj().resolve_neg().contiguous()
                            with torch.inference_mode(False):
                                p_prop = torch.empty_like(p)
                                mom_prop = torch.empty_like(mom_old)
                            rdev = tmp_restarts_dev if guard_gamma > 0.0 else None
                            self._rowwise_backend_fn(
                                p, p_prop, g_clean, mom_old, mom_prop,
                                c_out, q_taps, lr, wd, beta, eps,
                                step_scale, nesterov, frob_floor, guard_gamma, rdev, bad_flag_dev,
                            )
                            if guard_gamma > 0.0:
                                total_delta_checks += int(c_out)
                            staged.append((p, st_ex, next_step, p_prop, mom_prop, None, None))
                            continue

                        g_ch = g_raw.detach().resolve_conj().resolve_neg().float().reshape(c_out, q_taps)
                        mom_old_c = mom_old.reshape(c_out, q_taps)
                        g_scaled = g_ch * (1.0 - beta)
                        mom_new_c = mom_old_c * beta + g_scaled
                        g_eff = mom_new_c * beta + g_scaled if nesterov else mom_new_c

                        deltas, _u_eff, _, d_chk, d_rst, g_ok = self._guarded_vector_direction(
                            g_ch, g_eff, eps, frob_floor, guard_gamma,
                            step_scale=step_scale, fast_mode=fast_mode,
                        )
                        total_delta_checks += d_chk
                        if use_fast_cuda_tx and tmp_restarts_dev is not None and guard_gamma > 0.0:
                            tmp_restarts_dev.add_(d_rst.reshape(1))
                        elif guard_gamma > 0.0:
                            delta_restarts_tensors.append(d_rst)

                        p_old = p.detach()
                        p_f32 = p_old.float()
                        if wd != 0.0:
                            p_f32 = p_f32 * wd_mul
                        p_f32 = p_f32 - deltas.reshape_as(p_f32)
                        if box_bounds is not None:
                            lo_in, hi_in = vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p.dtype)
                            p_f32 = p_f32.clamp(lo_in, hi_in)
                        p_prop = p_f32.to(p.dtype)
                        mom_prop = mom_new_c.reshape_as(mom_old).contiguous()
                        ok_i = (
                            g_ok
                            & torch.isfinite(p_old).all()
                            & torch.isfinite(g_ch).all()
                            & torch.isfinite(mom_old).all()
                            & torch.isfinite(mom_prop).all()
                            & torch.isfinite(p_prop).all()
                        )
                        _record_ok(ok_i)
                        staged.append((p, st_ex, next_step, p_prop, mom_prop, None, None))

                    elif kind == "scalar_softsign":
                        want_sv = tuple(p.shape) if self.mode == "O8" else None
                        st_ex, mom_old, _, scalar_rms_old, next_step = _get_read_only_state(
                            p, tuple(p.shape), scalar_rms_shape=want_sv
                        )
                        step_scale = lr * float(group["scalar_lr_scale"])
                        ss_floor = float(group["scalar_softsign_floor"])
                        eff_bounds = (
                            vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p.dtype)
                            if box_bounds is not None
                            else None
                        )

                        if (
                            self._softsign_backend_fn is not None
                            and bad_flag_dev is not None
                            and scalar_rms_old is None
                            and p.is_cuda
                            and p.device == single_cuda_dev
                            and p.is_contiguous()
                            and (not p.is_conj())
                            and (not p.is_neg())
                            and p.dtype in (torch.float16, torch.float32)
                            and g_raw.dtype in (torch.float16, torch.float32)
                        ):
                            g_clean = g_raw.detach().resolve_conj().resolve_neg().contiguous()
                            with torch.inference_mode(False):
                                p_prop = torch.empty_like(p)
                                mom_prop = torch.empty_like(mom_old)
                            rdev = tmp_restarts_dev if guard_gamma > 0.0 else None
                            self._softsign_backend_fn(
                                p, p_prop, g_clean, mom_old, mom_prop,
                                lr, wd, beta, step_scale,
                                nesterov, ss_floor, guard_gamma, eff_bounds, rdev, bad_flag_dev,
                            )
                            if guard_gamma > 0.0:
                                total_delta_checks += int(p.numel())
                            staged.append((p, st_ex, next_step, p_prop, mom_prop, None, None))
                            continue

                        gf = g_raw.detach().resolve_conj().resolve_neg().float()
                        g_scaled = gf * (1.0 - beta)
                        mom_prop = (mom_old * beta + g_scaled).contiguous()
                        g_eff = mom_prop * beta + g_scaled if nesterov else mom_prop

                        new_scalar_rms = None
                        f32_max = float(torch.finfo(torch.float32).max)
                        s_d = float(step_scale)
                        if scalar_rms_old is not None:
                            new_scalar_rms, rms_hat = _scale_safe_rms_ema_update(scalar_rms_old, gf.abs().double(), beta2, next_step)
                            denom_d = rms_hat.double().clamp_min(max(ss_floor, eps, 1e-12))
                            u_cand_d = (g_eff.double() / denom_d).clamp(-1.0, 1.0)
                            u_cand_d = torch.where(torch.isfinite(g_eff.double()), u_cand_d, torch.full_like(u_cand_d, float("nan")))
                        else:
                            ge_d = g_eff.double()
                            u_cand_d = soft_sign_capped(ge_d, ss_floor)
                        delta_cand_f = (u_cand_d * s_d).clamp(-f32_max, f32_max).float()

                        if guard_gamma > 0.0:
                            total_delta_checks += int(gf.numel())
                            g_d = gf.double()
                            f64_min_sub = math.nextafter(0.0, 1.0)
                            ug_d = soft_sign_capped(g_d, ss_floor)
                            delta_g_d = ug_d * s_d
                            if s_d > 0.0:
                                lhs_ss_ub = (float(guard_gamma) * (g_d * delta_g_d).abs()) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * f64_min_sub
                                dc_d = delta_cand_f.double()
                                rhs_ss_lb = (g_d * dc_d) - 4.0 * _F64_UNIT * (g_d * dc_d).abs() - 4.0 * f64_min_sub
                                bad = torch.isfinite(g_d) & (g_d != 0.0) & (
                                    (~torch.isfinite(dc_d)) | (~torch.isfinite(rhs_ss_lb)) | (~torch.isfinite(lhs_ss_ub)) | (rhs_ss_lb < lhs_ss_ub)
                                )
                            else:
                                lhs_ss_ub = (float(guard_gamma) * (g_d * ug_d).abs()) * (1.0 + 16.0 * _F64_UNIT) + 4.0 * f64_min_sub
                                uc_f_d = u_cand_d.float().double()
                                rhs_ss_lb = (g_d * uc_f_d) - 4.0 * _F64_UNIT * (g_d * uc_f_d).abs() - 4.0 * f64_min_sub
                                bad = torch.isfinite(g_d) & (g_d != 0.0) & (
                                    (~torch.isfinite(uc_f_d)) | (~torch.isfinite(rhs_ss_lb)) | (~torch.isfinite(lhs_ss_ub)) | (rhs_ss_lb < lhs_ss_ub)
                                )
                            n_bad_t = bad.sum(dtype=torch.int64)
                            if use_fast_cuda_tx and tmp_restarts_dev is not None:
                                tmp_restarts_dev.add_(n_bad_t.reshape(1))
                            else:
                                delta_restarts_tensors.append(n_bad_t)
                            delta_g_f = delta_g_d.clamp(-f32_max, f32_max).float()
                            if s_d > 0.0:
                                dgf_d = delta_g_f.double()
                                rhs_fb_lb = (g_d * dgf_d) - 4.0 * _F64_UNIT * (g_d * dgf_d).abs() - 4.0 * f64_min_sub
                                fb_ok_ss = (~(torch.isfinite(g_d) & (g_d != 0.0))) | (
                                    torch.isfinite(dgf_d) & torch.isfinite(rhs_fb_lb) & torch.isfinite(lhs_ss_ub) & (rhs_fb_lb >= lhs_ss_ub)
                                )
                            else:
                                ugf_d = ug_d.float().double()
                                rhs_fb_lb = (g_d * ugf_d) - 4.0 * _F64_UNIT * (g_d * ugf_d).abs() - 4.0 * f64_min_sub
                                fb_ok_ss = (~(torch.isfinite(g_d) & (g_d != 0.0))) | (
                                    torch.isfinite(ugf_d) & torch.isfinite(rhs_fb_lb) & torch.isfinite(lhs_ss_ub) & (rhs_fb_lb >= lhs_ss_ub)
                                )
                            ss_guard_ok = ((~bad) | fb_ok_ss).all()
                            delta_eff_f = torch.where(bad, delta_g_f, delta_cand_f)
                        else:
                            ss_guard_ok = torch.ones((), device=gf.device, dtype=torch.bool)
                            delta_eff_f = delta_cand_f

                        p_old = p.detach()
                        p_f32 = p_old.float()
                        if wd != 0.0:
                            p_f32 = p_f32 * wd_mul
                        p_f32 = p_f32 - delta_eff_f
                        if eff_bounds is not None:
                            p_f32 = p_f32.clamp(eff_bounds[0], eff_bounds[1])
                        p_prop = p_f32.to(p.dtype)
                        # Check ORIGINAL `p_old` finiteness BEFORE box clamp (matches CUDA rejection of Inf param!)
                        ok_i = (
                            ss_guard_ok
                            & torch.isfinite(p_old).all()
                            & torch.isfinite(gf).all()
                            & torch.isfinite(mom_old).all()
                            & torch.isfinite(mom_prop).all()
                            & torch.isfinite(p_prop).all()
                        )
                        if scalar_rms_old is not None and new_scalar_rms is not None:
                            ok_i = ok_i & torch.isfinite(scalar_rms_old).all() & (scalar_rms_old >= 0.0).all() & torch.isfinite(new_scalar_rms).all()
                        _record_ok(ok_i)
                        staged.append((p, st_ex, next_step, p_prop, mom_prop, None, new_scalar_rms))

        # ---- Phase 2: Atomic All-or-Nothing Commit ----
        if use_fast_cuda_tx and bad_flag_dev is not None and tmp_restarts_dev is not None and nonfinite_skips_dev is not None and single_cuda_dev is not None:
            pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            active_states: list[dict] = []
            for p, st_ex, _ns, p_prop, mom_prop, rr_prop, sr_prop in staged:
                assert st_ex is not None
                if not isinstance(st_ex, _ATGParamState):
                    st_ex = _ATGParamState(self, st_ex)
                    self.state[p] = st_ex
                active_states.append(st_ex)
                pairs.append((p, p_prop))
                pairs.append((dict.__getitem__(st_ex, "momentum"), mom_prop))
                if rr_prop is not None and "row_rms" in st_ex:
                    pairs.append((dict.__getitem__(st_ex, "row_rms"), rr_prop))
                if sr_prop is not None and "scalar_rms" in st_ex:
                    pairs.append((dict.__getitem__(st_ex, "scalar_rms"), sr_prop))
            rdev_live = self._get_restart_dev(single_cuda_dev) if total_delta_checks > 0 else None
            self._commit_step_backend_fn(pairs, bad_flag_dev, tmp_restarts_dev, rdev_live, nonfinite_skips_dev)
            with torch.inference_mode(False):
                step_ok_i = (bad_flag_dev == 0).to(dtype=torch.int64).clone()
            self._pending_fast_steps.append(
                (active_states, int(total_delta_checks), int(total_delta_ns_exec), int(total_delta_off_cad), step_ok_i)
            )
            self._fast_tx_dirty = True
            if self._batched_dispatcher is not None:
                for p, *_ in staged:
                    self._batched_dispatcher._mark_external_step_override(p)
            return loss

        # Synchronized atomic commit (strict mode, CPU, Step 1 first allocation, or non-fast-tx)
        all_ok = True
        if bad_flag_dev is not None and int(bad_flag_dev.item()) != 0:
            all_ok = False
        if all_ok and ok_tensors:
            if len(ok_tensors) == 1:
                all_ok = bool(ok_tensors[0].item())
            else:
                all_ok = bool(torch.stack(ok_tensors).all().item())
        if not all_ok:
            self._nonfinite_skips_host += 1
            return loss

        promote_to_dispatcher = (
            fk67_ext is not None
            and fk67_mod is not None
            and any_batched_cuda_eligible
            and hybrid_fallback_only_rect
        )
        disp_prom = self._get_batched_dispatcher() if promote_to_dispatcher else None

        for p, st_ex, next_step, p_prop, mom_prop, rr_prop, sr_prop in staged:
            if st_ex is None:
                with torch.inference_mode(False):
                    mom_live = mom_prop.detach().clone().contiguous()
                    if disp_prom is not None and rr_prop is None and sr_prop is None:
                        new_st = fk67_mod._DispatcherParamState(disp_prom, p, {"step": int(next_step), "momentum": mom_live})
                    else:
                        new_st = _ATGParamState(self, step=int(next_step), momentum=mom_live)
                        if rr_prop is not None:
                            new_st["row_rms"] = rr_prop.detach().clone()
                        if sr_prop is not None:
                            new_st["scalar_rms"] = sr_prop.detach().clone()
                self.state[p] = new_st
            else:
                mom_live = dict.__getitem__(st_ex, "momentum")
                if (not mom_live.is_contiguous()) or mom_live.dtype != torch.float32 or mom_live.device != p.device:
                    with torch.inference_mode(False):
                        mom_live = mom_prop.detach().clone().contiguous()
                        dict.__setitem__(st_ex, "momentum", mom_live)
                else:
                    mom_live.copy_(mom_prop)
                if disp_prom is not None and rr_prop is None and sr_prop is None:
                    if (
                        (not isinstance(st_ex, fk67_mod._DispatcherParamState))
                        or object.__getattribute__(st_ex, "_owner_ref")() is not disp_prom
                    ):
                        self.state[p] = fk67_mod._DispatcherParamState(
                            disp_prom, p, {"step": int(next_step), "momentum": mom_live}
                        )
                    else:
                        dict.__setitem__(st_ex, "step", int(next_step))
                else:
                    if not isinstance(st_ex, _ATGParamState):
                        st_ex = _ATGParamState(self, st_ex)
                        self.state[p] = st_ex
                    dict.__setitem__(st_ex, "step", int(next_step))
                if rr_prop is not None:
                    rr_live = dict.__getitem__(st_ex, "row_rms")
                    if (not rr_live.is_contiguous()) or rr_live.dtype != torch.float32 or rr_live.device != p.device:
                        with torch.inference_mode(False):
                            dict.__setitem__(st_ex, "row_rms", rr_prop.detach().clone())
                    else:
                        rr_live.copy_(rr_prop)
                if sr_prop is not None:
                    sr_live = dict.__getitem__(st_ex, "scalar_rms")
                    if (not sr_live.is_contiguous()) or sr_live.dtype != torch.float32 or sr_live.device != p.device:
                        with torch.inference_mode(False):
                            dict.__setitem__(st_ex, "scalar_rms", sr_prop.detach().clone())
                    else:
                        sr_live.copy_(sr_prop)
            if disp_prom is not None and p.is_cuda:
                disp_prom._get_param_step_dev(p, init_val=int(next_step)).fill_(int(next_step))
                disp_prom._param_step_host_override.discard(id(p))
            elif self._batched_dispatcher is not None:
                self._batched_dispatcher._mark_external_step_override(p)
            p.copy_(p_prop)

        self._guard_checks_host += int(total_delta_checks)
        self._ns_steps_executed_host += int(total_delta_ns_exec)
        self._off_cadence_steps_host += int(total_delta_off_cad)
        if tmp_restarts_dev is not None:
            self.guard_restarts += int(tmp_restarts_dev.item())
        if delta_restarts_tensors:
            self.guard_restarts += int(torch.stack(delta_restarts_tensors).sum().item())
        return loss

    def _run_batched_rect_buckets(
        self,
        fb_items: list[tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, bool | None]],
        *,
        device: torch.device,
        sync_counter: list[int] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
        """Execute shape-bucketed, zero-padded, transpose-canonical batched `rect_matrix` O6 updates with 0 host syncs.

        Merges compatible `rect_matrix` tensors across exact transposes (`NS(M^T) = NS(M)^T`) and tight size tiers
        (exact zero-padding invariance: `NS([M, 0; 0, 0]) = [NS(M), 0; 0, 0]`, rank-1 vector fast-path, batched
        `[g_eff, g_mat]` Guarded O6, per-bucket finiteness checks, and fused `torch._foreach_copy_` staging).
        """
        if not fb_items:
            return [], [], 0

        # Group items into super-buckets
        super_buckets: dict[tuple, list[tuple]] = {}
        for grp, p, g, mom_live, p_stage, m_stage, step_dev, on_cad_key in fb_items:
            if p.numel() == 0:
                continue
            m_dim = int(p.size(0))
            n_dim = int(p.numel() // m_dim)
            lr = float(grp["lr"])
            wd = float(grp["weight_decay"])
            beta = float(grp["beta"])
            eps = float(grp["eps"])
            ns_steps = int(grp["ns_steps"])
            ns_order = str(grp["ns_order"])
            nesterov = bool(grp["nesterov"])
            rms_floor = float(grp.get("rms_floor", 0.0))
            guard_gamma = float(grp.get("guard_gamma", 0.0))
            box_bounds = grp.get("box_bounds")
            rect_block_size = grp.get("rect_block_size")
            bp_method = str(grp.get("block_polar_method", "svd"))
            ns_cad = int(grp.get("ns_cadence", 1))
            step_scale = lr * math.sqrt(float(m_dim) / float(n_dim)) * float(grp["rect_lr_scale"])
            frob_floor = math.sqrt(float(m_dim * n_dim)) * rms_floor if rms_floor > 0.0 else 0.0
            wd_mul = 1.0 - lr * wd if wd != 0.0 else 1.0
            box_lo, box_hi = (
                vis67.inward_box_bounds(box_bounds[0], box_bounds[1], p.dtype)
                if box_bounds is not None
                else (0.0, 0.0)
            )
            has_box = box_bounds is not None

            if rect_block_size is not None:
                transposed = False
                eff_m, eff_n = m_dim, n_dim
                size_tier: tuple = ("bp", m_dim, n_dim)
            else:
                # Exact canonical `(min(m, n), max(m, n))` bucketing (transpose-equivariant, ZERO zero-padding so
                # `s_min`, `s_max`, `d_elem`, Gram margins, and alignment guard restarts are 100% invariant; closes B2!).
                transposed = m_dim > n_dim
                eff_m, eff_n = (n_dim, m_dim) if transposed else (m_dim, n_dim)
                size_tier = ("exact", eff_m, eff_n)

            cad_sig = (on_cad_key, ns_cad if on_cad_key is None else 0)
            bkey = (
                eps, ns_steps, ns_order, nesterov, rect_block_size, bp_method,
                cad_sig, guard_gamma > 0.0, frob_floor > 0.0, step_scale > 0.0,
                p.dtype, has_box, size_tier,
            )
            super_buckets.setdefault(bkey, []).append((
                p, g, mom_live, p_stage, m_stage, step_dev,
                m_dim, n_dim, eff_m, eff_n, transposed,
                beta, wd != 0.0, wd_mul, step_scale, frob_floor, guard_gamma, box_lo, box_hi,
            ))

        fb_ok_list: list[torch.Tensor] = []
        fb_rst_list: list[torch.Tensor] = []
        stage_p_dst_by_dt: dict[torch.dtype, list[torch.Tensor]] = {}
        stage_p_src_by_dt: dict[torch.dtype, list[torch.Tensor]] = {}
        stage_m_dst: list[torch.Tensor] = []
        stage_m_src: list[torch.Tensor] = []

        def _scalar_or_vec(vals: list[float], dtype: torch.dtype) -> float | torch.Tensor:
            v0 = vals[0]
            if all(v == v0 for v in vals):
                return float(v0)
            return torch.tensor(vals, device=device, dtype=dtype)

        with _autocast_disabled(device):
            for bkey, items in super_buckets.items():
                (
                    eps, ns_steps, ns_order, nesterov, rect_block_size, bp_method,
                    cad_sig, has_guard, has_frob_floor, step_pos, p_dtype, has_box, _tier,
                ) = bkey
                on_cad_key, ns_cad = cad_sig
                k_cnt = len(items)

                # Pack exact-canonical-shape `[K, eff_m, eff_n]` tensors via direct `torch.stack` (0 padding!)
                g_views: list[torch.Tensor] = []
                m_views: list[torch.Tensor] = []
                p_views: list[torch.Tensor] = []
                for it in items:
                    p_i, g_i, mo_i = it[0], it[1], it[2]
                    md_i, nd_i, tr_i = it[6], it[7], it[10]
                    gv = g_i.detach().resolve_conj().resolve_neg().reshape(md_i, nd_i)
                    mv = mo_i.reshape(md_i, nd_i)
                    pv = p_i.detach().reshape(md_i, nd_i)
                    if tr_i:
                        gv = gv.transpose(0, 1)
                        mv = mv.transpose(0, 1)
                        pv = pv.transpose(0, 1)
                    g_views.append(gv if gv.dtype == torch.float32 else gv.float())
                    m_views.append(mv)
                    p_views.append(pv)

                g_mat = torch.stack(g_views, dim=0) if k_cnt > 1 else g_views[0].unsqueeze(0)
                mom_old_stk = torch.stack(m_views, dim=0) if k_cnt > 1 else m_views[0].unsqueeze(0)
                p_old_stk = torch.stack(p_views, dim=0) if k_cnt > 1 else p_views[0].unsqueeze(0)

                # Pack per-item scalar hyperparameters (compute `1.0 - beta` in Python FP64 BEFORE FP32 cast; closes B1!)
                beta_arg = _scalar_or_vec([it[11] for it in items], torch.float32)
                omb_arg = _scalar_or_vec([1.0 - it[11] for it in items], torch.float32)
                any_wd = any(it[12] for it in items)
                wd_mul_arg = _scalar_or_vec([it[13] for it in items], torch.float32) if any_wd else 1.0
                step_scale_arg = _scalar_or_vec([it[14] for it in items], torch.float64)
                frob_floor_arg = _scalar_or_vec([it[15] for it in items], torch.float64) if has_frob_floor else 0.0
                guard_gamma_arg = _scalar_or_vec([it[16] for it in items], torch.float64) if has_guard else 0.0

                if isinstance(beta_arg, torch.Tensor):
                    b3 = beta_arg[:, None, None]
                    omb3 = omb_arg[:, None, None] if isinstance(omb_arg, torch.Tensor) else omb_arg
                    g_scaled = g_mat * omb3
                    mom_new = mom_old_stk * b3 + g_scaled
                    g_eff = mom_new * b3 + g_scaled if nesterov else mom_new
                else:
                    g_scaled = g_mat * omb_arg
                    mom_new = mom_old_stk * beta_arg + g_scaled
                    g_eff = mom_new * beta_arg + g_scaled if nesterov else mom_new

                if on_cad_key is None:
                    step_devs_b = torch.cat([it[5] for it in items], dim=0)
                    on_cad_arg: bool | torch.Tensor = (step_devs_b % ns_cad) == 0
                else:
                    on_cad_arg = bool(on_cad_key)

                deltas, _u_eff, _d_chk, d_rst, g_ok = self._guarded_matrix_direction(
                    g_mat, g_eff, ns_steps, ns_order, eps, frob_floor_arg, guard_gamma_arg,
                    step_scale=step_scale_arg, fast_mode=True,
                    rect_block_size=rect_block_size, on_cadence=on_cad_arg,
                    block_polar_method=bp_method,
                    no_host_sync=True, sync_counter=sync_counter,
                    has_guard=has_guard, has_frob_floor=has_frob_floor, step_scale_positive=step_pos,
                )
                if has_guard:
                    fb_rst_list.append(d_rst.reshape(1))

                # Batched OUT-OF-PLACE weight decay + parameter update + optional box clamp + 1 combined finiteness check!
                # Out-of-place avoids aliasing live `p` when `same_shape and k_cnt == 1 and p_dtype == float32`!
                p_f32 = p_old_stk.float()
                if any_wd:
                    if isinstance(wd_mul_arg, torch.Tensor):
                        p_f32 = p_f32 * wd_mul_arg[:, None, None] - deltas
                    else:
                        p_f32 = p_f32 * wd_mul_arg - deltas
                else:
                    p_f32 = p_f32 - deltas
                if has_box:
                    lo_arg = _scalar_or_vec([it[17] for it in items], torch.float32)
                    hi_arg = _scalar_or_vec([it[18] for it in items], torch.float32)
                    if isinstance(lo_arg, torch.Tensor) or isinstance(hi_arg, torch.Tensor):
                        lo_t = lo_arg[:, None, None] if isinstance(lo_arg, torch.Tensor) else torch.tensor(lo_arg, device=device, dtype=torch.float32)
                        hi_t = hi_arg[:, None, None] if isinstance(hi_arg, torch.Tensor) else torch.tensor(hi_arg, device=device, dtype=torch.float32)
                        p_f32 = torch.clamp(p_f32, min=lo_t, max=hi_t)
                    else:
                        p_f32 = p_f32.clamp(lo_arg, hi_arg)
                p_prop_stk = p_f32 if p_dtype == torch.float32 else p_f32.to(p_dtype)

                # IEEE-754 exact finiteness collapse: since `0 <= beta < 1`, `mom_new = mom_old*beta + g*(1-beta)` is
                # nonfinite whenever `mom_old` or `g` is nonfinite (`0*Inf = NaN`, `Inf-Inf = NaN`); likewise
                # `p_prop_stk` preserves any nonfinite `p_old_stk` whenever `not has_box`!
                ok_b = g_ok & torch.isfinite(mom_new).all() & torch.isfinite(p_prop_stk).all()
                if has_box:
                    ok_b = ok_b & torch.isfinite(p_old_stk).all()
                fb_ok_list.append(ok_b)

                p_dst_list = stage_p_dst_by_dt.setdefault(p_dtype, [])
                p_src_list = stage_p_src_by_dt.setdefault(p_dtype, [])
                for idx, it in enumerate(items):
                    p_stage_i, m_stage_i = it[3], it[4]
                    md_i, nd_i, em_i, en_i, tr_i = it[6], it[7], it[8], it[9], it[10]
                    ps_v = p_prop_stk[idx, :em_i, :en_i]
                    ms_v = mom_new[idx, :em_i, :en_i]
                    if tr_i:
                        ps_v = ps_v.transpose(0, 1)
                        ms_v = ms_v.transpose(0, 1)
                    p_dst_list.append(p_stage_i.view(md_i, nd_i))
                    p_src_list.append(ps_v)
                    stage_m_dst.append(m_stage_i.view(md_i, nd_i))
                    stage_m_src.append(ms_v)

            # Flush ALL staged parameter & momentum copies across ALL buckets in 1-2 multi-tensor kernels!
            for p_dt, p_dst_l in stage_p_dst_by_dt.items():
                torch._foreach_copy_(p_dst_l, stage_p_src_by_dt[p_dt])
            if stage_m_dst:
                torch._foreach_copy_(stage_m_dst, stage_m_src)

        return fb_ok_list, fb_rst_list, len(super_buckets)

    def _step_hybrid_batched_cuda(
        self,
        fk67_mod,
        ext,
        disp,
        dev: torch.device,
        active_entries: list[tuple[dict, torch.Tensor, torch.Tensor]],
        loss,
    ):
        """Zero-sync hybrid two-phase atomic O6 CUDA step: batched SM 7.5 kernels + super-bucketed `rect_matrix`."""
        import weakref

        cdev = fk67_mod._canon_dev(dev)
        ctrs = disp._get_counters(cdev)
        slot = int(ctrs["slot"])
        d_chk_plan, cad_entries_plan, pre_steps_plan = self._prepare_disp_step_telemetry(active_entries)

        batched_records: list[dict[str, Any]] = []
        fallback_rect: list[tuple[dict, torch.Tensor, torch.Tensor]] = []
        large_fb_cad_params: list[torch.Tensor] = []
        for g_idx, (group, p, g) in enumerate(active_entries):
            st = self.state[p]
            pid = id(p)
            if pid in disp._param_step_host_override:
                disp._get_param_step_dev(p).fill_(int(dict.__getitem__(st, "step")))
                disp._param_step_host_override.discard(pid)
            if self._is_batched_cuda_eligible(group, p, g):
                mom_shape, _, _ = self._expected_state_layout("O6", str(group["kind"]), p)
                batched_records.append({
                    "g_idx": g_idx,
                    "p_idx": 0,
                    "group": fk67_mod._normalize_atg_group(group, g_idx),
                    "p": p,
                    "g_raw": g,
                    "st": st,
                    "mom_shape": mom_shape,
                    "dev": cdev,
                })
            else:
                fallback_rect.append((group, p, g))
                if int(group.get("ns_cadence", 1)) > 1 and int(p.numel()) > 8192:
                    large_fb_cad_params.append(p)

        host_syncs = 0
        large_fb_steps: dict[int, int] = {}
        if large_fb_cad_params:
            step_vals = torch.cat([disp._get_param_step_dev(p) for p in large_fb_cad_params], dim=0).tolist()
            for p_l, sv_l in zip(large_fb_cad_params, step_vals):
                large_fb_steps[id(p_l)] = int(sv_l)
            host_syncs = 1

        # Build batched bucket items + staging buffers for all eligible params
        (
            clos3_items, rowwise_items, softsign_items, blockpolar_items,
            commit_pairs, active_step_tensors, _recs,
        ) = disp._build_bucket_items_cuda(batched_records)

        # Collect auxiliary `rect_matrix` params & persistent stage buffers for super-bucketed Phase 1B
        fb_items: list[tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, bool | None]] = []
        for group, p, g in fallback_rect:
            st = self.state[p]
            mom_live = dict.__getitem__(st, "momentum")
            p_stage, m_stage = disp._get_or_alloc_stage(p, tuple(p.shape))
            step_dev = disp._get_param_step_dev(p)
            commit_pairs.append((p, p_stage))
            commit_pairs.append((mom_live, m_stage))
            active_step_tensors.append(step_dev)
            ns_cad = int(group.get("ns_cadence", 1))
            if ns_cad <= 1:
                on_cad_key: bool | None = True
            elif id(p) in large_fb_steps:
                on_cad_key = (large_fb_steps[id(p)] % ns_cad) == 0
            else:
                on_cad_key = None  # GPU-masked per-item cadence (0 host syncs!)
            fb_items.append((group, p, g, mom_live, p_stage, m_stage, step_dev, on_cad_key))

        # Immutable structural signature covering BOTH batched items AND auxiliary commit pairs (0 rebuilds in steady state!)
        struct_sig = (
            cdev,
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                int(it["step_dev"].data_ptr()),
                it["p"].dtype, it["k"], it["n_blk"],
                it["beta"], it["eps"], it["ns_steps"], it["is_quintic"],
                it["nesterov"], it["ns_cadence"], it["has_box"], it["box_lo"], it["box_hi"],
                it["frob_floor"], it["guard_gamma"],
            ) for it in clos3_items),
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                it["p"].dtype, it["n_rows"], it["d"],
                it["beta"], it["eps"], it["nesterov"], it["has_box"], it["box_lo"], it["box_hi"],
                it["frob_floor"], it["guard_gamma"],
            ) for it in rowwise_items),
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                it["p"].dtype, it["n_elem"],
                it["beta"], it["nesterov"], it["has_box"], it["box_lo"], it["box_hi"],
                it["ss_floor"], it["guard_gamma"],
            ) for it in softsign_items),
            tuple((
                int(it["p"].data_ptr()), int(it["p_prop"].data_ptr()),
                int(it["mom"].data_ptr()), int(it["mom_prop"].data_ptr()),
                int(it["u_scr"].data_ptr()), int(it["tile_nu"].data_ptr()),
                int(it["tile_op"].data_ptr()), int(it["tile_diag"].data_ptr()),
                int(it["step_dev"].data_ptr()),
                it["p"].dtype, it["m"], it["n"], it["block_size"],
                it["beta"], it["eps"], it["ns_steps"], it["is_quintic"],
                it["nesterov"], it["ns_cadence"], it["has_box"], it["box_lo"], it["box_hi"],
                it["frob_floor"], it["guard_gamma"],
            ) for it in blockpolar_items),
            tuple((id(dst), int(dst.data_ptr()), int(src.data_ptr()), dst.numel(), dst.dtype) for dst, src in commit_pairs),
            tuple(int(t.data_ptr()) for t in active_step_tensors),
        )
        rebuilt = 0
        if struct_sig != self._hybrid_struct_sig:
            self._hybrid_dev_cache = disp._build_structural_descriptors(
                cdev, clos3_items, rowwise_items, softsign_items, blockpolar_items,
                commit_pairs, active_step_tensors,
            )
            self._hybrid_struct_sig = struct_sig
            rebuilt = 1

        mut = self._hybrid_dev_cache["mut"]
        mut_sig_parts: list[tuple] = []
        for bname, items, skey in (
            ("clos3", clos3_items, "step_scale"),
            ("rowwise", rowwise_items, "r_star"),
            ("softsign", softsign_items, "step_scale"),
            ("blockpolar", blockpolar_items, "step_scale"),
        ):
            if not items:
                continue
            mut_sig_parts.append((
                bname,
                tuple(int(it["g"].data_ptr()) for it in items),
                tuple(float(it[skey]) for it in items),
                tuple(float(it["wd_mul"]) for it in items),
                tuple(1 if it["g"].dtype == torch.float16 else 0 for it in items),
                tuple(1 if it["apply_wd"] else 0 for it in items),
            ))
        mut_sig = tuple(mut_sig_parts)
        h2d_copies = 0
        if mut_sig != mut["last_vals"][slot]:
            chosen = None
            for entry in mut["pin_pool"]:
                ev = entry["event"]
                if ev is None or ev.query():
                    chosen = entry
                    break
            if chosen is None:
                chosen = mut["alloc_pin_entry"]()
                mut["pin_pool"].append(chosen)
            pv = chosen["views"]
            for bname, g_ptrs, scales, wdms, g16s, awds in mut_sig_parts:
                bv = pv[bname]
                for i, v in enumerate(g_ptrs):
                    bv["g"][i] = v
                for i, v in enumerate(scales):
                    bv["scale"][i] = v
                for i, v in enumerate(wdms):
                    bv["wdm"][i] = v
                for i, v in enumerate(g16s):
                    bv["g16"][i] = v
                for i, v in enumerate(awds):
                    bv["awd"][i] = v
            mut["dev_slabs"][slot].copy_(chosen["slab"], non_blocking=True)
            ev_rec = chosen["event"]
            if ev_rec is None:
                ev_rec = torch.cuda.Event(enable_timing=False)
                chosen["event"] = ev_rec
            ev_rec.record(torch.cuda.current_stream(cdev))
            mut["last_vals"][slot] = mut_sig
            h2d_copies = 1

        dv = mut["dev_views"][slot]
        launches = 0
        try:
            # Phase 1A: Batched SM 7.5 kernels for all eligible tensors (1-4 launches!)
            if clos3_items:
                d = self._hybrid_dev_cache["clos3"]
                mv = dv["clos3"]
                ext.batched_atg_clos3_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["cum"], d["ks"], d["p16"], mv["g16"], mv["awd"],
                    d["nss"], d["quin"], d["nest"], d["cad"], d["hbox"],
                    mv["wdm"], d["beta"], d["omb"], d["blo"], d["bhi"],
                    d["eps"], mv["scale"], d["ffl"], d["gg"],
                    d["step_ptrs"], ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"],
                    d["total"], slot,
                )
                launches += 1
            if rowwise_items:
                d = self._hybrid_dev_cache["rowwise"]
                mv = dv["rowwise"]
                ext.batched_atg_rowwise_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["cum"], d["ds"], d["p16"], mv["g16"], mv["awd"],
                    d["nest"], d["hbox"], mv["wdm"], d["beta"], d["omb"],
                    d["blo"], d["bhi"], d["eps"], mv["scale"], d["ffl"], d["gg"],
                    ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"], d["total"], slot,
                )
                launches += 1
            if softsign_items:
                d = self._hybrid_dev_cache["softsign"]
                mv = dv["softsign"]
                ext.batched_atg_softsign_box_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["cum"], d["p16"], mv["g16"], mv["awd"], d["nest"], d["hbox"],
                    mv["wdm"], d["beta"], d["omb"], d["blo"], d["bhi"],
                    mv["scale"], d["ssf"], d["gg"],
                    ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"], d["total"], slot,
                )
                launches += 1
            if blockpolar_items:
                d = self._hybrid_dev_cache["blockpolar"]
                mv = dv["blockpolar"]
                ext.batched_atg_blockpolar_o6_cuda(
                    d["p_in"], d["p_out"], mv["g"], d["m_in"], d["m_out"],
                    d["u_scr"], d["t_nu"], d["t_op"], d["t_diag"],
                    d["ms"], d["ns"], d["bsz"], d["p16"], mv["g16"], mv["awd"],
                    d["nss"], d["quin"], d["nest"], d["cad"], d["hbox"],
                    mv["wdm"], d["beta"], d["omb"], d["blo"], d["bhi"],
                    d["eps"], mv["scale"], d["ffl"], d["gg"],
                    d["step_ptrs"], ctrs["tmp_rst_pair"], ctrs["bad_flag_pair"], slot,
                )
                launches += 2  # Tile-parallel Stage A + Stage B/guard finalize

            # Phase 1B: Super-bucketed `rect_matrix` updates into persistent stage buffers (0 host syncs!)
            fb_sync_ctr = [0]
            fb_ok_list, fb_rst_list, n_fb_buckets = self._run_batched_rect_buckets(
                fb_items, device=cdev, sync_counter=fb_sync_ctr,
            )
            host_syncs += int(fb_sync_ctr[0])
            if fb_ok_list:
                all_fb_ok = fb_ok_list[0] if len(fb_ok_list) == 1 else torch.stack(fb_ok_list).all()
                ctrs["bad_flag_pair"][slot:slot + 1].add_((~all_fb_ok).to(dtype=torch.int32).reshape(1))
            if fb_rst_list:
                tot_fb_rst = fb_rst_list[0] if len(fb_rst_list) == 1 else torch.cat(fb_rst_list, dim=0).sum().reshape(1)
                ctrs["tmp_rst_pair"][slot:slot + 1].add_(tot_fb_rst)

            # Phase 2: Single atomic commit kernel across ALL batched + auxiliary params & device step counters!
            dc = self._hybrid_dev_cache["commit"]
            ext.batched_atg_commit_cuda(
                dc["dst"], dc["src"], dc["cum"], dc["fp16"],
                dc["active_step_ptrs"],
                ctrs["bad_flag_pair"], ctrs["tmp_rst_pair"], ctrs["live_restarts"],
                ctrs["nonfinite_skips"], ctrs["global_step"], dc["total"], slot,
                dc["dst_tensors"],
            )
            launches += 1
        except Exception:
            ctrs["bad_flag_pair"].zero_()
            ctrs["tmp_rst_pair"].zero_()
            raise

        ctrs["slot"] = slot ^ 1
        ahead = disp._dev_steps_ahead.setdefault(cdev, {})
        for _, p, _ in active_entries:
            st = self.state[p]
            ahead[id(p)] = (weakref.ref(p), weakref.ref(st))
        self._record_disp_step_telemetry(cdev, disp, d_chk_plan, cad_entries_plan, pre_steps_plan)
        self._last_step_telemetry = {
            "cuda_launches": launches,
            "h2d_async_copies": h2d_copies,
            "descriptor_rebuilds": rebuilt,
            "host_syncs": host_syncs,
            "backend": "cuda_hybrid_batched",
            "batched_params": len(batched_records),
            "fallback_rect_params": len(fallback_rect),
            "fallback_rect_buckets": n_fb_buckets,
        }
        return loss

    def state_dict(self) -> dict[str, Any]:
        self._flush_fast_step_counters()
        sd = super().state_dict()
        # Export plain Python dicts (never _ATGParamState with owner reference) so torch.save/pickle/deepcopy succeed (closes A6 #3!)
        sd["state"] = {
            pid: (dict(dict.items(st)) if isinstance(st, dict) else st)
            for pid, st in sd["state"].items()
        }
        sd["chord_atg_schema"] = {
            "version": _STATE_SCHEMA_VERSION,
            "mode": self.mode,
            "group_kinds": [str(g["kind"]) for g in self.param_groups],
        }
        return sd

    def load_state_dict(self, state_dict: dict) -> None:
        """Strictly validate schema version, mode, geometry inventory, and post-FP32-cast state BEFORE mutating live state (closes A6!)."""
        self._flush_fast_step_counters()
        if not isinstance(state_dict, dict):
            raise ValueError(f"load_state_dict expects dict, got {type(state_dict).__name__}")

        schema = state_dict.get("chord_atg_schema")
        if not isinstance(schema, dict):
            raise ValueError(
                "load_state_dict: missing or invalid required 'chord_atg_schema' metadata"
            )
        ver = schema.get("version")
        if isinstance(ver, bool) or (not isinstance(ver, int)) or ver != _STATE_SCHEMA_VERSION:
            raise ValueError(
                f"load_state_dict: unsupported chord_atg_schema version={ver!r} "
                f"(expected {_STATE_SCHEMA_VERSION})"
            )
        if schema.get("mode") != self.mode:
            raise ValueError(
                f"Cross-mode checkpoint load rejected: checkpoint mode={schema.get('mode')!r} "
                f"!= live optimizer mode={self.mode!r}"
            )
        saved_kinds = schema.get("group_kinds")
        live_kinds = [str(g["kind"]) for g in self.param_groups]
        if not isinstance(saved_kinds, (list, tuple)) or list(saved_kinds) != live_kinds:
            raise ValueError(
                f"Checkpoint group_kinds {saved_kinds!r} != live group_kinds {live_kinds!r}"
            )

        saved_groups = state_dict.get("param_groups")
        raw_state = state_dict.get("state")
        if (not isinstance(saved_groups, list)) or (not isinstance(raw_state, dict)):
            raise ValueError("load_state_dict: missing param_groups or state dict")
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"Checkpoint param_groups count {len(saved_groups)} != live {len(self.param_groups)}"
            )

        # Validate every group, unique parameter ID mapping, and every state tensor AFTER FP32 conversion!
        seen_pids: set[Any] = set()
        fp32_keys = ("momentum", "row_rms", "scalar_rms")
        staged_restore: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []
        for s_grp, live_grp in zip(saved_groups, self.param_groups):
            if not isinstance(s_grp, dict):
                raise ValueError("load_state_dict: param_group entry must be dict")
            missing_keys = _REQUIRED_GROUP_KEYS - set(s_grp.keys())
            if missing_keys:
                raise ValueError(
                    f"load_state_dict: param_group missing required keys {sorted(missing_keys)}"
                )
            # Validate s_grp directly (never mask missing/invalid keys with live defaults; closes A6 #3!)
            self._validate_group_config(s_grp, "load_state_dict")
            if str(s_grp["kind"]) != str(live_grp["kind"]):
                raise ValueError(
                    f"load_state_dict: group kind mismatch {s_grp['kind']!r} != {live_grp['kind']!r}"
                )
            # Enforce live hard-box safety invariants: checkpoints may tighten but NEVER drop or loosen live box_bounds (closes C7 #14!)
            live_bounds = live_grp.get("box_bounds")
            saved_bounds = s_grp.get("box_bounds")
            if live_bounds is not None:
                if saved_bounds is None:
                    raise ValueError(
                        f"load_state_dict: checkpoint attempts to drop live box_bounds={live_bounds!r}"
                    )
                s_lo, s_hi = float(saved_bounds[0]), float(saved_bounds[1])
                l_lo, l_hi = float(live_bounds[0]), float(live_bounds[1])
                if s_lo < l_lo or s_hi > l_hi:
                    raise ValueError(
                        f"load_state_dict: checkpoint box_bounds=({s_lo}, {s_hi}) loosens live box_bounds=({l_lo}, {l_hi})"
                    )
            s_pids = s_grp.get("params")
            l_ps = live_grp.get("params", [])
            if (not isinstance(s_pids, list)) or len(s_pids) != len(l_ps):
                raise ValueError("load_state_dict: parameter count mismatch inside group")
            for pid, p in zip(s_pids, l_ps):
                if pid in seen_pids:
                    raise ValueError(f"load_state_dict: duplicate parameter id {pid!r} in checkpoint")
                seen_pids.add(pid)
                # R8-1: Validate EVERY live parameter unconditionally (even when pid not in raw_state!)
                in_raw = pid in raw_state
                entry = raw_state[pid] if in_raw else None
                self._validate_param_and_state_entry(
                    self.mode, p, s_grp, entry, "load_state_dict", allow_none=(not in_raw)
                )
                if in_raw:
                    if isinstance(entry, dict) and len(entry) > 0:
                        kept: dict[str, torch.Tensor] = {}
                        with torch.inference_mode(False):
                            for k in fp32_keys:
                                if k in entry:
                                    v_f32 = entry[k].detach().to(device=p.device, dtype=torch.float32).contiguous().clone()
                                    if not bool(torch.isfinite(v_f32).all().item()):
                                        raise ValueError(
                                            f"load_state_dict: restored state[{k!r}] is nonfinite after FP32 conversion"
                                        )
                                    if k in ("row_rms", "scalar_rms") and not bool((v_f32 >= 0.0).all().item()):
                                        raise ValueError(
                                            f"load_state_dict: restored state[{k!r}] contains negative RMS values"
                                        )
                                    kept[k] = v_f32
                        staged_restore.append((p, kept))

        orphan_pids = set(raw_state.keys()) - seen_pids
        if orphan_pids:
            raise ValueError(f"load_state_dict: unmapped orphan state entries {sorted(orphan_pids)!r}")

        # Strip custom schema key before delegating to PyTorch Optimizer.load_state_dict
        clean_sd = {k: v for k, v in state_dict.items() if k != "chord_atg_schema"}

        def _post(opt_self):
            with torch.inference_mode(False):
                for p, kept in staged_restore:
                    st = opt_self.state.get(p)
                    if isinstance(st, dict):
                        wrapped = _ATGParamState(opt_self, st)
                        for k, v in kept.items():
                            wrapped[k] = v
                        opt_self.state[p] = wrapped

        h_post = self.register_load_state_dict_post_hook(_post)
        self._optimizer_load_state_dict_post_hooks.move_to_end(h_post.id, last=False)
        try:
            with torch.inference_mode(False):
                super().load_state_dict(clean_sd)
        finally:
            h_post.remove()
        self._sync_batched_dispatcher_after_load()

    def persistent_state_bytes(self) -> dict[str, Any]:
        """Exact persistent FP32 optimizer state breakdown verifying `4N` (`O6`) vs AdamW `8N`."""
        self._flush_fast_step_counters()
        total_params = 0
        alloc_params = 0
        total_bytes = 0
        by_kind: dict[str, dict[str, int]] = {}
        for group in self.param_groups:
            kind = str(group["kind"])
            rec = by_kind.setdefault(kind, {"params": 0, "state_bytes": 0})
            for p in group["params"]:
                n = int(p.numel())
                total_params += n
                rec["params"] += n
                st = self.state.get(p, {})
                b = sum(
                    t.numel() * t.element_size()
                    for t in st.values()
                    if isinstance(t, torch.Tensor)
                )
                if b > 0:
                    alloc_params += n
                total_bytes += b
                rec["state_bytes"] += b
        adamw_equiv = 8 * total_params
        adamw_alloc_equiv = 8 * alloc_params
        telem_bytes = sum(
            int(t.numel() * t.element_size())
            for t in (self._guard_restart_dev, self._step_bad_dev, self._tmp_restarts_dev, self._nonfinite_skips_dev)
            if t is not None
        )
        return {
            "mode": self.mode,
            "adamw_groups": 0,
            "total_params": int(total_params),
            "allocated_params": int(alloc_params),
            "total_persistent_bytes": int(total_bytes),
            "telemetry_counter_bytes": int(telem_bytes),
            "adamw_equiv_bytes": int(adamw_equiv),
            "bytes_per_allocated_param": (total_bytes / alloc_params) if alloc_params > 0 else 0.0,
            "savings_vs_adamw_pct": (
                100.0 * (1.0 - total_bytes / adamw_alloc_equiv) if adamw_alloc_equiv > 0 else 0.0
            ),
            "by_geometry": by_kind,
            "guard_checks": int(self._guard_checks_host),
            "guard_restarts": self.total_guard_restarts(),
            "nonfinite_skips": int(self._nonfinite_skips_host),
            "ns_steps_executed": int(self._ns_steps_executed_host),
            "off_cadence_steps": int(self._off_cadence_steps_host),
        }


def build_atg_param_groups(
    model: nn.Module,
    base_lr: float,
    base_wd: float = 0.01,
    use_mup: bool = True,
    rail_gain_cap: float = 0.04,
    log_tau_bounds: tuple[float, float] = (-4.0, 4.0),
    null_logit_bounds: tuple[float, float] = (-8.0, 8.0),
    norm_box_bound: float | None = 4.0,
) -> list[dict[str, Any]]:
    """Classify EVERY trainable parameter of `model` into one of the 4 ATG geometries (ZERO AdamW!).

    Uses strict module-and-parameter identity deduplication (`id(p)`), automatically detecting:
      - Tied `emb.weight` / `head.weight` -> `tied_vocab_row` (`tied_embedding_head_intersection`)
      - Square `ClosMonarchLinear` legs -> `clos3_block` (`mu_p_lr_mult` + `exact_k_factor_wd`)
      - Depthwise conv weights (`dw3_weight`, `dw5_weight`, `Conv1d`/`Conv2d` depthwise) -> `filter_dw`
      - `rail_norm.weight`, non-rail `RMSNorm`/`PerHeadRMSNorm` gains (`norm_box_bound`), `log_tau`,
        `null_logit` -> `scalar_softsign` with permanent box bounds (Lean Part V.4 FP16/Q30 SwiGLU safety!)
      - Lookup/positional tables (`pos_y`, `pos_x`, `pos_embed`, `summary_queries`, `null_key`) -> `pos_row`
      - All remaining 2D+ operators -> `rect_matrix`
      - All remaining 0D/1D norms/biases/scalars -> `scalar_softsign`.
    """
    if norm_box_bound is not None:
        if isinstance(norm_box_bound, bool) or (not isinstance(norm_box_bound, (int, float))):
            raise ValueError(f"norm_box_bound must be positive finite float or None, got {norm_box_bound!r}")
        nb_f = float(norm_box_bound)
        if (not math.isfinite(nb_f)) or nb_f <= 0.0:
            raise ValueError(f"norm_box_bound must be positive finite float or None, got {norm_box_bound!r}")
    else:
        nb_f = None
    assigned: set[int] = set()
    groups: list[dict[str, Any]] = []

    def _add_group(
        params: list[nn.Parameter],
        kind: str,
        *,
        lr_mult: float = 1.0,
        monarch_factors: int = 1,
        wd: float = 0.0,
        base_wd_val: float = 0.0,
        box_bounds: tuple[float, float] | None = None,
    ) -> None:
        if not params:
            return
        groups.append({
            "params": params,
            "kind": kind,
            "lr": float(base_lr) * float(lr_mult),
            "weight_decay": float(wd),
            "lr_mult": float(lr_mult),
            "monarch_factors": int(monarch_factors),
            "base_wd": float(base_wd_val),
            "use_mup": bool(use_mup),
            "box_bounds": box_bounds,
        })

    # 1. Geometry A: Square Clos-3 legs grouped by (factors, lr_mult)
    clos_buckets: dict[tuple[int, float], list] = {}
    for mod in model.modules():
        if isinstance(mod, v62.ClosMonarchLinear):
            lr_mult = float(mod.mu_p_lr_mult()) if use_mup else 1.0
            k = int(mod.factors)
            wd_leg = v65.exact_k_factor_wd(base_lr, base_wd, k, lr_mult) if (k > 1 and base_wd > 0.0) else base_wd
            for p in mod.parameters():
                if (not p.requires_grad) or (id(p) in assigned):
                    continue
                if p.ndim >= 2 and p.size(-1) == p.size(-2):
                    assigned.add(id(p))
                    key = (k, round(lr_mult, 12))
                    clos_buckets.setdefault(key, [lr_mult, wd_leg, []])[2].append(p)
    for (k, _), (lr_mult, wd_leg, ps) in sorted(clos_buckets.items()):
        _add_group(ps, "clos3_block", lr_mult=lr_mult, monarch_factors=k, wd=wd_leg, base_wd_val=base_wd)

    # 2. Geometry C: Detect Embeddings, LM Heads, and Tied Embedding+LM-Head Intersection
    emb_param_ids: set[int] = set()
    head_param_ids: set[int] = set()
    emb_params_map: dict[int, nn.Parameter] = {}
    head_params_map: dict[int, nn.Parameter] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            w = mod.weight
            if w.requires_grad and id(w) not in assigned:
                emb_param_ids.add(id(w))
                emb_params_map[id(w)] = w
        elif isinstance(mod, nn.Linear) and (name in ("head", "lm_head") or name.endswith(".head") or name.endswith(".lm_head")):
            w = mod.weight
            if w.requires_grad and id(w) not in assigned:
                head_param_ids.add(id(w))
                head_params_map[id(w)] = w

    tied_ids = emb_param_ids & head_param_ids
    tied_ps = [emb_params_map[pid] for pid in emb_params_map if pid in tied_ids]
    vocab_only_ps = [emb_params_map[pid] for pid in emb_params_map if pid not in tied_ids]
    head_only_ps = [head_params_map[pid] for pid in head_params_map if pid not in tied_ids]
    for p in (*tied_ps, *vocab_only_ps, *head_only_ps):
        assigned.add(id(p))
    # Tied / vocab / head tables use zero weight decay by default (preserving rare token norms)
    _add_group(tied_ps, "tied_vocab_row", wd=0.0, base_wd_val=0.0)
    _add_group(vocab_only_ps, "vocab_row", wd=0.0, base_wd_val=0.0)
    _add_group(head_only_ps, "head_row", wd=0.0, base_wd_val=0.0)

    # Positional / summary / null-key row tables (`pos_row`, WD=0)
    pos_row_names = ("pos_y", "pos_x", "pos_embed", "summary_queries", "null_key")
    pos_row_ps: list[nn.Parameter] = []
    for mod in model.modules():
        for attr in pos_row_names:
            val = getattr(mod, attr, None)
            if isinstance(val, nn.Parameter) and val.requires_grad and id(val) not in assigned and val.ndim >= 2:
                assigned.add(id(val))
                pos_row_ps.append(val)
    _add_group(pos_row_ps, "pos_row", wd=0.0, base_wd_val=0.0)

    # 3. Geometry D1: Depthwise conv filters (`filter_dw`)
    dw_ps: list[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)) and mod.groups == mod.in_channels == mod.out_channels:
            w = mod.weight
            if w.requires_grad and id(w) not in assigned:
                assigned.add(id(w))
                dw_ps.append(w)
        for attr in ("dw3_weight", "dw5_weight"):
            val = getattr(mod, attr, None)
            if isinstance(val, nn.Parameter) and val.requires_grad and id(val) not in assigned:
                assigned.add(id(val))
                dw_ps.append(val)
    _add_group(dw_ps, "filter_dw", wd=base_wd, base_wd_val=base_wd)

    # 4. Geometry D2 with Hard Box Projections: rail_norm, non-rail RMSNorm/PerHeadRMSNorm gains, log_tau, null_logit
    rail_norm_ps: list[nn.Parameter] = []
    norm_gain_ps: list[nn.Parameter] = []
    log_tau_ps: list[nn.Parameter] = []
    null_logit_ps: list[nn.Parameter] = []
    scalar_no_decay_ids: set[int] = set()

    _rms_norm_cls = (md.RMSNorm, v63.PerHeadRMSNorm) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())
    _all_norm_cls = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d) + _rms_norm_cls
    for name, mod in model.named_modules():
        if isinstance(mod, _all_norm_cls):
            is_rail_norm = (name == "rail_norm") or name.endswith(".rail_norm")
            is_rms_gain = isinstance(mod, _rms_norm_cls)
            for p in mod.parameters(recurse=False):
                if not p.requires_grad or id(p) in assigned:
                    continue
                if is_rail_norm:
                    assigned.add(id(p))
                    rail_norm_ps.append(p)
                elif nb_f is not None and is_rms_gain:
                    assigned.add(id(p))
                    norm_gain_ps.append(p)
                else:
                    scalar_no_decay_ids.add(id(p))
        for attr, bucket in (("log_tau", log_tau_ps), ("null_logit", null_logit_ps)):
            val = getattr(mod, attr, None)
            if isinstance(val, nn.Parameter) and val.requires_grad and id(val) not in assigned:
                assigned.add(id(val))
                bucket.append(val)
        for attr in ("bias_table", "gamma", "v0_logit"):
            val = getattr(mod, attr, None)
            if isinstance(val, nn.Parameter) and val.requires_grad and id(val) not in assigned:
                scalar_no_decay_ids.add(id(val))

    cap = abs(float(rail_gain_cap))
    _add_group(rail_norm_ps, "scalar_softsign", wd=0.0, base_wd_val=0.0, box_bounds=(-cap, cap))
    if nb_f is not None:
        _add_group(norm_gain_ps, "scalar_softsign", wd=0.0, base_wd_val=0.0, box_bounds=(-nb_f, nb_f))
    _add_group(log_tau_ps, "scalar_softsign", wd=0.0, base_wd_val=0.0, box_bounds=log_tau_bounds)
    _add_group(null_logit_ps, "scalar_softsign", wd=0.0, base_wd_val=0.0, box_bounds=null_logit_bounds)

    # 5. Remaining parameters: 2D+ matrices -> Geometry B (`rect_matrix`), 0D/1D & tagged scalars -> Geometry D2 (`scalar_softsign`)
    rect_ps: list[nn.Parameter] = []
    scalar_ps: list[nn.Parameter] = []
    for p in model.parameters():
        if (not p.requires_grad) or (id(p) in assigned):
            continue
        assigned.add(id(p))
        if p.ndim < 2 or id(p) in scalar_no_decay_ids:
            scalar_ps.append(p)
        else:
            rect_ps.append(p)

    _add_group(rect_ps, "rect_matrix", wd=base_wd, base_wd_val=base_wd)
    _add_group(scalar_ps, "scalar_softsign", wd=0.0, base_wd_val=0.0)

    # Exhaustive sanity invariant: EVERY trainable param covered exactly once, ZERO AdamW!
    expected_ids = {id(p) for p in model.parameters() if p.requires_grad}
    covered_ids = [id(p) for g in groups for p in g["params"]]
    assert len(covered_ids) == len(set(covered_ids)), "Duplicate parameter across ATG groups!"
    assert set(covered_ids) == expected_ids, "Missing trainable parameter in ATG groups!"
    assert all(g["kind"] in VALID_KINDS for g in groups)
    return groups


def update_atg_scheduled_lr_and_wd(optimizer: Optimizer, base_lr: float) -> None:
    """Update every ATG group's LR and exact k-factor WD along a cosine/warmup schedule."""
    for g in optimizer.param_groups:
        lr_mult = float(g.get("lr_mult", 1.0))
        k = int(g.get("monarch_factors", 1))
        base_wd = float(g.get("base_wd", 0.0))
        g["lr"] = float(base_lr) * lr_mult
        if base_wd > 0.0:
            g["weight_decay"] = (
                v65.exact_k_factor_wd(base_lr, base_wd, k, lr_mult) if k > 1 else float(base_wd)
            )
        else:
            g["weight_decay"] = 0.0


def _self_test() -> dict[str, Any]:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Verify rectangular NS transpose equivalence (`rectNS_cubic_transpose_equiv`) &
    #    both cubic & monotone-quintic singular-value [0, 1] invariance + monotone ascent!
    for order in ("cubic", "quintic"):
        tall = torch.randn(4, 24, 8, device=device)
        wide = tall.transpose(-1, -2).contiguous()
        u_tall, f_tall = rect_newton_schulz(tall, steps=5, order=order)
        u_wide, f_wide = rect_newton_schulz(wide, steps=5, order=order)
        tr_err = float((u_tall.transpose(-1, -2) - u_wide).abs().max().item())
        assert tr_err < 1e-5, f"{order} transpose mismatch: {tr_err}"
        sv_in = torch.linalg.svdvals(tall / f_tall[:, None, None])
        sv_out = torch.linalg.svdvals(u_tall)
        assert bool((sv_out >= sv_in - 1e-5).all().item()), f"{order} singular values decreased!"
        assert float(sv_out.max().item()) <= 1.0001, f"{order} singular value > 1: {sv_out.max()}"
        # Verify quintic converges strictly faster than cubic after 3 steps on well-conditioned matrix
    q_rect, _ = torch.linalg.qr(torch.randn(2, 16, 8, device=device))
    u_c3, _ = rect_newton_schulz(q_rect, steps=3, order="cubic")
    u_q3, _ = rect_newton_schulz(q_rect, steps=3, order="quintic")
    err_c3 = float((1.0 - torch.linalg.svdvals(u_c3)).abs().max().item())
    err_q3 = float((1.0 - torch.linalg.svdvals(u_q3)).abs().max().item())
    assert err_q3 < err_c3, f"Expected quintic error ({err_q3}) < cubic ({err_c3})"

    # Overflow/underflow + zero safety
    zero_r = torch.zeros(2, 12, 6, device=device)
    u_z, _ = rect_newton_schulz(zero_r, steps=5)
    assert float(u_z.abs().max().item()) == 0.0
    huge_r = torch.zeros(1, 12, 6, device=device)
    huge_r[0, 0, 0] = 1e38
    u_h, f_h = rect_newton_schulz(huge_r, steps=5)
    assert torch.isfinite(u_h).all() and abs(float(u_h[0, 0, 0].item()) - 1.0) < 1e-5

    # 2. Verify exact tied-embedding intersection (`tied_embedding_head_intersection`)
    d_tied = 256
    w_tied = nn.Parameter(torch.zeros(16, d_tied, device=device))
    opt_tied = ChordATGOptim(
        [{"params": [w_tied], "kind": "tied_vocab_row", "lr": 1e-3, "weight_decay": 0.0}],
        lr=1e-3,
        emb_lr_scale=2.0,       # b_in = 0.002 -> b_in * sqrt(256) = 0.032
        head_logit_scale=256.0, # b_out = 0.256 -> b_out / sqrt(256) = 0.016 (active cap!)
    )
    w_tied.grad = torch.randn_like(w_tied)
    opt_tied.step()
    row_norms = torch.linalg.vector_norm(w_tied.detach(), ord=2, dim=-1)
    r_expected = min(0.002 * math.sqrt(d_tied), 0.256 / math.sqrt(d_tied))
    assert float((row_norms - r_expected).abs().max().item()) < 1e-6, (row_norms.max().item(), r_expected)

    # 3. Verify internal alignment guard (`atgGuardedGroupStep`) rejects opposing momentum & restarts!
    w_g = nn.Parameter(torch.zeros(1, 1, 8, 8, device=device))
    opt_g = ChordATGOptim(
        [{"params": [w_g], "kind": "clos3_block", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2,
        beta=0.95,
        guard_gamma=0.5,
        rms_floor=0.0,
    )
    g_pos = torch.eye(8, device=device).reshape(1, 1, 8, 8)
    for _ in range(3):
        w_g.grad = g_pos.clone()
        opt_g.step()  # establishes strong positive momentum opposing future sign flip
    assert opt_g.guard_restarts == 0
    # Now reverse gradient completely -> momentum opposes current gradient -> guard MUST restart!
    w_before = w_g.detach().clone()
    w_g.grad = -g_pos.clone()
    opt_g.step()
    assert opt_g.guard_restarts == 1, f"Expected guard restart, got {opt_g.guard_restarts}"
    # Parameter MUST move in descent direction (-grad = +g_pos), so <w_after - w_before, g_pos> > 0!
    step_dot = float(((w_g.detach() - w_before) * g_pos).sum().item())
    assert step_dot > 0.0, f"Guarded step failed to descend! dot={step_dot}"

    # 4. Verify permanent hard box projection on `rail_norm` + exact 4N bytes in O6 mode
    import vision_chord_v67 as vis67  # noqa: E402
    stem = vis67.ChordVisionStemV67(
        in_channels=3, patch_size=4, max_grid=32, vis_dim=128, vis_depth=2,
        vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8, rail_gain_cap=0.04,
    ).to(device)
    groups = build_atg_param_groups(stem, base_lr=1e-2, base_wd=0.01, rail_gain_cap=0.04)
    opt_o6 = ChordATGOptim(groups, lr=1e-2, mode="O6", guard_gamma=0.1)
    imgs = torch.randn(2, 3, 64, 64, device=device)
    sums, fine, _ = stem(imgs)
    # Huge gradient pushing rail_norm outward: box projection MUST hold |rail_norm.weight| <= 0.04!
    loss = (sums.pow(2).mean() * 100.0) + fine.pow(2).mean()
    loss.backward()
    opt_o6.step()
    max_rn = float(stem.rail_norm.weight.abs().max().item())
    assert max_rn <= 0.04 + 1e-7, f"rail_norm escaped cap 0.04: {max_rn}"

    stats_o6 = opt_o6.persistent_state_bytes()
    assert stats_o6["adamw_groups"] == 0
    assert stats_o6["total_params"] == 172032
    assert stats_o6["total_persistent_bytes"] == 4 * 172032, stats_o6
    assert abs(stats_o6["bytes_per_allocated_param"] - 4.0) < 1e-12
    assert abs(stats_o6["savings_vs_adamw_pct"] - 50.0) < 1e-12

    # 5. Verify FP16 load_state_dict preserves FP32 momentum & GradScaler nonfinite skip invariance
    p16 = nn.Parameter(torch.zeros(8, 8, device=device, dtype=torch.float16))
    o16 = ChordATGOptim([{"params": [p16], "kind": "rect_matrix", "lr": 1e-3, "weight_decay": 0.0}], lr=1e-3)
    p16.grad = torch.full_like(p16, 2.0 ** -14)
    o16.step()
    o16.state[p16]["momentum"].fill_(2.0 ** -24)
    o16_reload = ChordATGOptim([{"params": [p16], "kind": "rect_matrix", "lr": 1e-3, "weight_decay": 0.0}], lr=1e-3)
    o16_reload.load_state_dict(o16.state_dict())
    assert o16_reload.state[p16]["momentum"].dtype == torch.float32
    assert float(o16_reload.state[p16]["momentum"].abs().max().item()) == 2.0 ** -24

    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    opt_o6.zero_grad(set_to_none=True)
    sums2, fine2, _ = stem(imgs)
    scaler.scale(sums2.pow(2).mean() + fine2.pow(2).mean()).backward()
    scaler.unscale_(opt_o6)
    scaler.step(opt_o6)
    scaler.update()

    # 6. Verify fast_mode=True zero-sync path matches strict path identically on guarded steps
    p_strict = nn.Parameter(torch.randn(2, 16, 8, device=device))
    p_fast = nn.Parameter(p_strict.detach().clone())
    o_strict = ChordATGOptim(
        [{"params": [p_strict], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.01}],
        lr=1e-2, beta=0.95, guard_gamma=0.5, rms_floor=1e-3,
    )
    o_fast = ChordATGOptim(
        [{"params": [p_fast], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.01}],
        lr=1e-2, beta=0.95, guard_gamma=0.5, rms_floor=1e-3,
    )
    o_fast._fast_train = True
    g_seq = torch.randn_like(p_strict)
    for s in range(4):
        g_cur = g_seq if s < 3 else -g_seq
        p_strict.grad = g_cur.clone()
        p_fast.grad = g_cur.clone()
        o_strict.step()
        o_fast.step()
    fast_diff = float((p_strict - p_fast).abs().max().item())
    assert fast_diff < 1e-6, f"fast_mode parity drift: {fast_diff}"
    assert o_fast.total_guard_restarts() == o_strict.total_guard_restarts() > 0

    # 7. Adversarial Astra A1, A3, A5, A6, A7, A8, C5, C7 regression checks!
    # A1: Zero-slack guard MUST reject opposing -1 candidate against small g=1e-8!
    p_a1 = nn.Parameter(torch.zeros(1, 1, device=device))
    o_a1 = ChordATGOptim(
        [{"params": [p_a1], "kind": "rect_matrix", "lr": 1.0, "weight_decay": 0.0}],
        lr=1.0, beta=0.9, nesterov=False, rms_floor=1e-9, guard_gamma=0.5, rect_lr_scale=1.0,
    )
    p_a1.grad = torch.tensor([[-1.0]], device=device)
    o_a1.step()  # establishes strong negative momentum (-0.1)
    p_a1.data.zero_()
    p_a1.grad = torch.tensor([[1e-8]], device=device)  # tiny positive grad opposing negative momentum!
    o_a1.step()
    assert o_a1.total_guard_restarts() == 1, "A1 failed: guard accepted ascent against g=1e-8!"
    assert float(p_a1.item()) < 0.0, f"A1 failed: parameter moved in ascent direction {p_a1.item()}"

    # A3: Nonfinite grad skips whole step without mutating momentum/param; 1e22 O7/O8 stays finite!
    p_nf = nn.Parameter(torch.ones(4, 4, device=device))
    p_nf_s = nn.Parameter(torch.ones(4, device=device))
    o_nf = ChordATGOptim(
        [
            {"params": [p_nf], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0},
            {"params": [p_nf_s], "kind": "scalar_softsign", "lr": 1e-2, "weight_decay": 0.0},
        ],
        lr=1e-2,
    )
    p_nf.grad = torch.ones_like(p_nf)
    p_nf_s.grad = torch.ones_like(p_nf_s)
    o_nf.step()
    snap_p, snap_m = p_nf.detach().clone(), o_nf.state[p_nf]["momentum"].clone()
    snap_ps, snap_ms = p_nf_s.detach().clone(), o_nf.state[p_nf_s]["momentum"].clone()
    p_nf.grad = torch.full_like(p_nf, float("nan"))
    p_nf_s.grad = torch.full_like(p_nf_s, float("inf"))
    o_nf.step()
    assert o_nf.nonfinite_skips == 1
    assert torch.equal(p_nf.detach(), snap_p) and torch.equal(o_nf.state[p_nf]["momentum"], snap_m)
    assert torch.equal(p_nf_s.detach(), snap_ps) and torch.equal(o_nf.state[p_nf_s]["momentum"], snap_ms)

    # A3 + A5: O7 row_rms & O8 scalar_rms survive 1e22 grads AND O7 pre-guard damping never violates guard!
    p_o7 = nn.Parameter(torch.zeros(2, 4, device=device))
    o_o7 = ChordATGOptim(
        [{"params": [p_o7], "kind": "vocab_row", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2, mode="O7", beta=0.9, nesterov=True, rms_floor=0.1, guard_gamma=0.5,
    )
    p_o7.grad = torch.full_like(p_o7, 1e22)
    o_o7.step()
    assert torch.isfinite(p_o7).all() and torch.isfinite(o_o7.state[p_o7]["row_rms"]).all()

    p_o8 = nn.Parameter(torch.zeros(4, device=device))
    o_o8 = ChordATGOptim(
        [{"params": [p_o8], "kind": "scalar_softsign", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2, mode="O8", beta=0.9, guard_gamma=0.5,
    )
    p_o8.grad = torch.full_like(p_o8, 1e22)
    o_o8.step()
    assert torch.isfinite(p_o8).all() and torch.isfinite(o_o8.state[p_o8]["scalar_rms"]).all()

    # A6: Cross-mode checkpoint load O6 -> O7 MUST raise ValueError!
    o_o6_chk = ChordATGOptim([{"params": [p_o7], "kind": "vocab_row", "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2, mode="O6")
    try:
        o_o6_chk.load_state_dict(o_o7.state_dict())
        raise AssertionError("A6 failed: O7 -> O6 cross-mode load should have raised ValueError")
    except ValueError:
        pass

    # A7: Exact 1e-12 boundary block parity between strict and fast Python!
    g_a7 = torch.full((1, 1, 8, 8), 3e-21, device=device, dtype=torch.float32)
    g_a7[0, 0, 0, 0] = 1e-12
    g_a7[0, 0, 0, 1] = 8.939578e-17
    u_a7_s, _ = rect_newton_schulz(g_a7, steps=5, eps=1e-12, exact_tiebreak=True)
    u_a7_f, _ = rect_newton_schulz(g_a7, steps=5, eps=1e-12, exact_tiebreak=False)
    assert float(u_a7_s.abs().max().item()) > 0.99
    if device.type == "cpu":
        assert torch.allclose(u_a7_s, u_a7_f, atol=1e-6)

    # A8: exact_k_factor_wd active even when use_mup=False!
    mod_clos = v62.ClosMonarchLinear(128, 128, factors=3).to(device)
    g_nomup = build_atg_param_groups(mod_clos, base_lr=1e-3, base_wd=0.01, use_mup=False)
    expected_wd3 = v65.exact_k_factor_wd(1e-3, 0.01, 3, 1.0)
    assert abs(g_nomup[0]["weight_decay"] - expected_wd3) < 1e-12

    # C7: FP16 box clamp strictly <= 0.04!
    p_box16 = nn.Parameter(torch.full((8,), 0.039, device=device, dtype=torch.float16))
    o_box16 = ChordATGOptim(
        [{"params": [p_box16], "kind": "scalar_softsign", "lr": 0.1, "weight_decay": 0.0, "box_bounds": (-0.04, 0.04)}],
        lr=0.1,
    )
    p_box16.grad = torch.full_like(p_box16, -1.0)
    o_box16.step()
    assert float(p_box16.abs().max().item()) <= 0.04, f"C7 FP16 box overshoot: {p_box16.abs().max().item()}"

    # 8. Round 3 Adversarial Regressions (Astra A1, A3, A6, A7, C5)!
    # A1 (Round 3): reject guard_gamma > MAX_GUARD_GAMMA (1.0), verify 0.50000001 vs 0.5 FP64 boundary,
    # and verify fallback on g=[1, 1] at MAX_GUARD_GAMMA satisfies BOTH ||u||_2 <= 1 and <g,u> >= gamma*||g||_2 in exact FP64!
    try:
        ChordATGOptim([{"params": [nn.Parameter(torch.zeros(1, 2, device=device))], "kind": "vocab_row"}], guard_gamma=1.0)
        raise AssertionError("A1 R3 failed: guard_gamma=1.0 should be rejected")
    except ValueError:
        pass
    # Exact 0.5 boundary conservatively restarts under R6-3 outward FP64 rounding enclosure, while 0.49999999 passes!
    for gamma_val, expect_rst in ((0.50000001, 1), (0.5, 1), (0.49999999, 0)):
        p_gb = nn.Parameter(torch.zeros(1, 1, device=device))
        o_gb = ChordATGOptim(
            [{"params": [p_gb], "kind": "vocab_row", "lr": 1.0, "weight_decay": 0.0}],
            lr=1.0, beta=0.5, nesterov=False, rms_floor=1.0, guard_gamma=gamma_val, emb_lr_scale=1.0,
        )
        p_gb.grad = torch.tensor([[1.0]], device=device)
        o_gb.step()
        assert o_gb.total_guard_restarts() == expect_rst, (gamma_val, o_gb.total_guard_restarts())
    p_fb2 = nn.Parameter(torch.zeros(1, 2, device=device))
    o_fb2 = ChordATGOptim(
        [{"params": [p_fb2], "kind": "vocab_row", "lr": 1.0, "weight_decay": 0.0}],
        lr=1.0, beta=0.9, nesterov=False, rms_floor=0.0, guard_gamma=MAX_GUARD_GAMMA, emb_lr_scale=1.0,
    )
    p_fb2.grad = torch.tensor([[-1.0, -1.0]], device=device)
    o_fb2.step()
    p_fb2.grad = torch.tensor([[-1.0, -1.0]], device=device)
    o_fb2.step()
    p_fb2.data.zero_()
    g_fb2 = torch.tensor([[1.0, 1.0]], device=device)
    p_fb2.grad = g_fb2.clone()
    o_fb2.step()
    assert o_fb2.total_guard_restarts() == 1
    u_fb2_d = (-p_fb2.detach().double()) / math.sqrt(2.0)
    g_fb2_d = g_fb2.double()
    u_norm_d = float(torch.linalg.vector_norm(u_fb2_d).item())
    g_norm_d = float(torch.linalg.vector_norm(g_fb2_d).item())
    dot_d = float((g_fb2_d * u_fb2_d).sum().item())
    assert u_norm_d <= 1.0, f"A1 R3 fallback norm exceeded 1: {u_norm_d}"
    assert dot_d >= MAX_GUARD_GAMMA * g_norm_d, f"A1 R3 fallback alignment violated: {dot_d} < {MAX_GUARD_GAMMA * g_norm_d}"

    # A3 (Round 3): Atomic two-phase rejection in BOTH strict AND fast_mode=True across Inf/NaN, FP16 overflow,
    # mutated wd=-1, Inf scalar param with box bounds, AND O7 row_rms on 4 entries of 3e38!
    for fm_flag in (False, True):
        # Case A: Step 1 FP16 overflow on param 2 must leave param 1 untouched, state unallocated, nonfinite_skips == 1
        p1 = nn.Parameter(torch.zeros(4, device=device, dtype=torch.float32))
        p2 = nn.Parameter(torch.full((4,), 65504.0, device=device, dtype=torch.float16))
        o_tx = ChordATGOptim(
            [
                {"params": [p1], "kind": "scalar_softsign", "lr": 32.0, "weight_decay": 0.0},
                {"params": [p2], "kind": "scalar_softsign", "lr": 32.0, "weight_decay": 0.0},
            ],
            lr=32.0,
        )
        o_tx._fast_train = fm_flag
        p1.grad = torch.ones_like(p1)
        p2.grad = torch.full_like(p2, -1.0)
        o_tx.step()
        assert torch.equal(p1.detach(), torch.zeros_like(p1)), f"A3 R3 (fast={fm_flag}) mutated p1 on FP16 overflow!"
        assert len(o_tx.state) == 0, f"A3 R3 (fast={fm_flag}) allocated state on rejected Step 1!"
        assert o_tx.nonfinite_skips == 1

        # Case B: Valid Step 1, then +Inf grad on param 2 -> zero mutation on param 1 & step stays 1
        p2.data.zero_()
        p1.grad = torch.ones_like(p1)
        p2.grad = torch.ones_like(p2)
        o_tx.step()
        snap_p1, snap_m1 = p1.detach().clone(), o_tx.state[p1]["momentum"].clone()
        p1.grad = torch.ones_like(p1)
        p2.grad = torch.full_like(p2, float("inf"))
        o_tx.step()
        assert torch.equal(p1.detach(), snap_p1) and torch.equal(o_tx.state[p1]["momentum"], snap_m1)
        assert o_tx.state[p1]["step"] == 1 and o_tx.nonfinite_skips == 2

        # Case C: Mutated wd = -1 rejected even in fast_mode=True!
        o_tx.param_groups[1]["weight_decay"] = -1.0
        p2.grad = torch.ones_like(p2)
        try:
            o_tx.step()
            raise AssertionError(f"A3 R3 (fast={fm_flag}): mutated wd=-1 should raise ValueError")
        except ValueError:
            pass
        o_tx.param_groups[1]["weight_decay"] = 0.0

        # Case D: Existing Inf scalar param with box bounds MUST be rejected, NOT silently clamped!
        p_inf_b = nn.Parameter(torch.tensor([float("inf")], device=device))
        o_inf_b = ChordATGOptim(
            [{"params": [p_inf_b], "kind": "scalar_softsign", "lr": 1e-2, "weight_decay": 0.0, "box_bounds": (-0.04, 0.04)}],
            lr=1e-2,
        )
        o_inf_b._fast_train = fm_flag
        p_inf_b.grad = torch.tensor([1.0], device=device)
        o_inf_b.step()
        assert math.isinf(float(p_inf_b.item())) and len(o_inf_b.state) == 0 and o_inf_b.nonfinite_skips == 1

    # A3 (Round 3) O7 row_rms divides FP64 frob by sqrt(D) BEFORE narrowing (4 entries of 3e38 -> ~6.70820e37)
    p_3e38 = nn.Parameter(torch.zeros(1, 4, device=device, dtype=torch.float32))
    o_3e38 = ChordATGOptim(
        [{"params": [p_3e38], "kind": "vocab_row", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2, mode="O7", beta2=0.95,
    )
    p_3e38.grad = torch.full((1, 4), 3.0e38, device=device, dtype=torch.float32)
    o_3e38.step()
    got_rms = float(o_3e38.state[p_3e38]["row_rms"].item())
    exp_rms = math.sqrt(1.0 - 0.95) * 3.0e38
    assert abs(got_rms - exp_rms) / exp_rms < 1e-5, f"A3 R3 O7 row_rms={got_rms} != {exp_rms}"

    # A6 (Round 3): Reject missing schema, version=999, Inf momentum, negative RMS, FP64 1e90->Inf without mutating live!
    base_sd = o_o7.state_dict()
    live_p_before = p_o7.detach().clone()
    live_m_before = o_o7.state[p_o7]["momentum"].clone()
    live_r_before = o_o7.state[p_o7]["row_rms"].clone()
    bad_sds = []
    sd_missing = {k: v for k, v in base_sd.items() if k != "chord_atg_schema"}
    bad_sds.append(("missing_schema", sd_missing))
    sd_ver = {**base_sd, "chord_atg_schema": {**base_sd["chord_atg_schema"], "version": 999}}
    bad_sds.append(("bad_version", sd_ver))
    pid0 = next(iter(base_sd["state"].keys()))
    sd_inf_m = {**base_sd, "state": {pid0: {**base_sd["state"][pid0], "momentum": torch.full_like(live_m_before, float("inf"))}}}
    bad_sds.append(("inf_momentum", sd_inf_m))
    sd_neg_r = {**base_sd, "state": {pid0: {**base_sd["state"][pid0], "row_rms": torch.full_like(live_r_before, -1.0)}}}
    bad_sds.append(("neg_row_rms", sd_neg_r))
    sd_f64_ov = {**base_sd, "state": {pid0: {**base_sd["state"][pid0], "momentum": torch.full_like(live_m_before, 1e90, dtype=torch.float64)}}}
    bad_sds.append(("f64_overflow", sd_f64_ov))
    for lbl, bsd in bad_sds:
        try:
            o_o7.load_state_dict(bsd)
            raise AssertionError(f"A6 R3 failed: {lbl} should have raised ValueError")
        except ValueError:
            pass
    assert torch.equal(p_o7.detach(), live_p_before)
    assert torch.equal(o_o7.state[p_o7]["momentum"], live_m_before)
    assert torch.equal(o_o7.state[p_o7]["row_rms"], live_r_before)

    # A7 (Round 3 + Round 4): Arbitrary epsilon exact Fraction parity (eps=1.0 AND eps=2^125 geometric series!)
    x_a7_gen = torch.tensor([[1.0, 1e-9]], device=device, dtype=torch.float32)
    _, _, _, _, _, _, act_s = _safe_frob_norm_full(x_a7_gen, eps=1.0, exact_tiebreak=True)
    _, _, _, _, _, _, act_f = _safe_frob_norm_full(x_a7_gen, eps=1.0, exact_tiebreak=False)
    assert bool(act_s[0].item()) is True and bool(act_f[0].item()) is True, "A7 R3 eps=1.0 failed!"
    eps_huge = float(2.0 ** 125)
    # Astra Round 3 22-entry geometric-series witness: sum(v^2) > (2^125)^2 ONLY when deep mantissa bits are exact!
    w_geo_vals = [float(2.0 ** 125 - 2.0 ** 101)] + [float(2.0 ** (113 - 11 * k)) for k in range(21)]
    x_geo = torch.tensor([w_geo_vals], device=device, dtype=torch.float32)
    _, _, _, _, _, _, act_geo = _safe_frob_norm_full(x_geo, eps=eps_huge, exact_tiebreak=False)
    exact_geo_sq = sum((Fraction(v) * Fraction(v) for v in w_geo_vals), Fraction(0))
    assert bool(act_geo[0].item()) == (exact_geo_sq > Fraction(eps_huge) * Fraction(eps_huge)), "A7 R4 eps=2^125 mismatch!"

    # C5 (Round 3): Reject momentum aliased to parameter storage BEFORE any mutation!
    p_alias = nn.Parameter(torch.ones(4, 4, device=device))
    o_alias = ChordATGOptim([{"params": [p_alias], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2)
    o_alias.state[p_alias] = {"step": 1, "momentum": p_alias.detach()}
    p_alias.grad = torch.ones_like(p_alias)
    try:
        o_alias.step()
        raise AssertionError("C5 R3 failed: momentum aliased to parameter should raise ValueError")
    except ValueError:
        pass
    assert torch.equal(p_alias.detach(), torch.ones(4, 4, device=device))

    # 9. Round 4 Adversarial Regressions (#1 A3, #2 A1, #3 A6, #4 A7, #13 C5, #14 C7, #15 D2)!
    import copy as _copy
    import io as _io

    # #2a (A1): Candidate h_cand_d=0.7 rounds down to 0.699999988 in FP32 -> guard MUST reject at gamma=0.7!
    p_r4_g7 = nn.Parameter(torch.zeros(1, 1, device=device))
    o_r4_g7 = ChordATGOptim(
        [{"params": [p_r4_g7], "kind": "vocab_row", "lr": 1.0, "weight_decay": 0.0}],
        lr=1.0, beta=0.3, nesterov=False, rms_floor=1.0, guard_gamma=0.7, emb_lr_scale=1.0,
    )
    p_r4_g7.grad = torch.tensor([[1.0]], device=device)  # mom = 0.7 -> float32(0.7) < 0.7 -> MUST restart!
    o_r4_g7.step()
    assert o_r4_g7.total_guard_restarts() == 1, f"A1 R4 rounded 0.7 candidate accepted! restarts={o_r4_g7.total_guard_restarts()}"

    # #2b (A1): FP64 trust * step_scale prevents underflow (g=1e-20, floor=1e30, lr=1e20 -> delta = 1e-30!)
    p_r4_u = nn.Parameter(torch.zeros(1, 1, device=device))
    o_r4_u = ChordATGOptim(
        [{"params": [p_r4_u], "kind": "vocab_row", "lr": 1e20, "weight_decay": 0.0}],
        lr=1e20, beta=0.0, nesterov=False, rms_floor=1e30, guard_gamma=0.5, emb_lr_scale=1.0, eps=0.0,
    )
    p_r4_u.grad = torch.tensor([[1e-20]], device=device)
    o_r4_u.step()
    got_u = abs(float(p_r4_u.item()))
    assert abs(got_u - 1e-30) / 1e-30 < 1e-5, f"A1 R4 FP64 trust*lr underflowed: got {got_u}"

    # #2c (A1): Matrix NS strictly satisfies FP64 opNormRect(U) <= 1.0 on rank-1 witness G=[[[1, 4], [0, 0]]]!
    g_rk1 = torch.tensor([[[1.0, 4.0], [0.0, 0.0]]], device=device, dtype=torch.float32)
    u_rk1, _ = rect_newton_schulz(g_rk1, steps=7, order="cubic", eps=0.0)
    sv_rk1_f64 = float(torch.linalg.svdvals(u_rk1[0].double()).max().item())
    assert sv_rk1_f64 <= 1.0, f"A1 R4 matrix NS opNorm exceeded 1.0 in FP64: {sv_rk1_f64}"
    # Also check alignment holds at MAX_GUARD_GAMMA on rank-1 G!
    p_rk1 = nn.Parameter(torch.zeros(2, 2, device=device))
    o_rk1 = ChordATGOptim(
        [{"params": [p_rk1], "kind": "rect_matrix", "lr": 1.0, "weight_decay": 0.0}],
        lr=1.0, beta=0.9, nesterov=False, guard_gamma=MAX_GUARD_GAMMA, rect_lr_scale=1.0,
    )
    for _ in range(2):
        p_rk1.grad = -g_rk1[0].clone()
        o_rk1.step()
    p_rk1.data.zero_()
    p_rk1.grad = g_rk1[0].clone()
    o_rk1.step()
    assert o_rk1.total_guard_restarts() == 1
    u_rk1_exec = (-p_rk1.detach().double())
    assert float(torch.linalg.svdvals(u_rk1_exec).max().item()) <= 1.0
    assert float((u_rk1_exec * g_rk1[0].double()).sum().item()) >= MAX_GUARD_GAMMA * float(torch.linalg.vector_norm(g_rk1[0].double()).item())

    # #3 (A6): torch.save / torch.load / copy.deepcopy work on state_dict(), AND deleted 'lr' is rejected!
    buf_sd = _io.BytesIO()
    sd_save = o_o7.state_dict()
    assert all(type(v) is dict for v in sd_save["state"].values()), "A6 R4 state_dict leaked _ATGParamState!"
    _ = _copy.deepcopy(sd_save)
    torch.save(sd_save, buf_sd)
    buf_sd.seek(0)
    sd_loaded = torch.load(buf_sd, weights_only=False)
    o_o7_re = ChordATGOptim(
        [{"params": [p_o7], "kind": "vocab_row", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2, mode="O7", beta=0.9, nesterov=True, rms_floor=0.1, guard_gamma=0.5,
    )
    o_o7_re.load_state_dict(sd_loaded)
    assert o_o7_re.state[p_o7]["step"] == o_o7.state[p_o7]["step"]
    sd_nolr = _copy.deepcopy(sd_save)
    del sd_nolr["param_groups"][0]["lr"]
    try:
        o_o7_re.load_state_dict(sd_nolr)
        raise AssertionError("A6 R4 failed: checkpoint missing 'lr' should raise ValueError!")
    except ValueError:
        pass

    # #14 (C7+A6): Checkpoint loosening live box_bounds (-0.04, 0.04) -> (-0.2, 0.2) or dropping MUST raise ValueError!
    p_bx = nn.Parameter(torch.zeros(4, device=device))
    o_bx = ChordATGOptim(
        [{"params": [p_bx], "kind": "scalar_softsign", "lr": 1e-2, "weight_decay": 0.0, "box_bounds": (-0.04, 0.04)}],
        lr=1e-2,
    )
    p_bx.grad = torch.ones_like(p_bx)
    o_bx.step()
    for bad_bounds in ((-0.2, 0.2), None):
        sd_bad_bx = o_bx.state_dict()
        sd_bad_bx["param_groups"][0]["box_bounds"] = bad_bounds
        try:
            o_bx.load_state_dict(sd_bad_bx)
            raise AssertionError(f"C7 R4 failed: box_bounds={bad_bounds} loosened live (-0.04, 0.04)!")
        except ValueError:
            pass

    # #13 (C5): Inactive param b (b.grad=None) whose state['momentum'] aliases active param a MUST raise ValueError!
    p_act = nn.Parameter(torch.ones(4, 4, device=device))
    p_inact = nn.Parameter(torch.zeros(4, 4, device=device))
    o_c5 = ChordATGOptim(
        [{"params": [p_act, p_inact], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2,
    )
    p_act.grad = torch.ones_like(p_act)
    p_inact.grad = torch.ones_like(p_inact)
    o_c5.step()
    # Corrupt inactive b's momentum to alias active param a
    dict.__setitem__(o_c5.state[p_inact], "momentum", p_act.detach())
    snap_a = p_act.detach().clone()
    p_act.grad = torch.ones_like(p_act)
    p_inact.grad = None
    try:
        o_c5.step()
        raise AssertionError("C5 R4 failed: inactive state aliasing active param should raise ValueError!")
    except ValueError:
        pass
    assert torch.equal(p_act.detach(), snap_a)

    # #15 (D2+D3): Steady-state step() MUST NOT trigger _flush_fast_step_counters via _ATGParamState.__getitem__!
    p_sync = nn.Parameter(torch.zeros(4, 4, device=device))
    o_sync = ChordATGOptim(
        [{"params": [p_sync], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2,
    )
    p_sync.grad = torch.ones_like(p_sync)
    o_sync.step()
    flush_calls = [0]
    orig_flush = o_sync._flush_fast_step_counters
    def _counted_flush():
        flush_calls[0] += 1
        return orig_flush()
    o_sync._flush_fast_step_counters = _counted_flush
    o_sync._nonfinite_skips_dev = torch.zeros(1, device=device, dtype=torch.int64)
    p_sync.grad = torch.ones_like(p_sync)
    o_sync.step()
    # Only the 1 top-level non-fast-tx guard call (which exits immediately since _fast_tx_dirty=False),
    # ZERO calls from _validate_param_and_state_entry or _get_read_only_state!
    assert flush_calls[0] <= 1, f"D2 R4 preflight triggered {flush_calls[0]} flushes on 1 param!"

    # #1 (A3): BF16 parameter cleanly steps without failing fast-tx dtype checks!
    p_bf16 = nn.Parameter(torch.zeros(4, 4, device=device, dtype=torch.bfloat16))
    o_bf16 = ChordATGOptim(
        [{"params": [p_bf16], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2,
    )
    o_bf16._fast_train = True
    for _ in range(2):
        p_bf16.grad = torch.ones_like(p_bf16)
        o_bf16.step()
    assert torch.isfinite(p_bf16).all() and o_bf16.state[p_bf16]["step"] == 2

    # 10. Round 5 Adversarial Regressions (#1 A3, #2 A1, #3 A1, #4 A6) + Part V (Blockwise Polar & Cadence-K)!
    # #1 (A3): Calling step() / buffer allocators inside inference_mode() MUST NOT create persistent inference buffers!
    p_inf_s = nn.Parameter(torch.zeros(4, 4, device=device))
    o_inf_s = ChordATGOptim(
        [{"params": [p_inf_s], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2, guard_gamma=0.5,
    )
    with torch.inference_mode():
        rbuf = o_inf_s._get_restart_dev(device)
        b_flag, t_rst, nf_sk = o_inf_s._get_fast_tx_buffers(device)
    assert not rbuf.is_inference() and not b_flag.is_inference() and not t_rst.is_inference() and not nf_sk.is_inference()

    # #2 (A1): 2-coord vocab_row witness (beta=0.3, rms_floor=0.99999997, guard_gamma=0.7) validates ACTUAL FP32 delta!
    p_r5_2c = nn.Parameter(torch.zeros(1, 2, device=device))
    o_r5_2c = ChordATGOptim(
        [{"params": [p_r5_2c], "kind": "vocab_row", "lr": 1.0, "weight_decay": 0.0}],
        lr=1.0, beta=0.3, nesterov=False, rms_floor=0.99999997, guard_gamma=0.7, emb_lr_scale=1.0, eps=0.0,
    )
    g_2c = torch.tensor([[1.0, 1.0]], device=device)
    p_r5_2c.grad = g_2c.clone()
    o_r5_2c.step()
    delta_2c = -p_r5_2c.detach().double()
    g_2c_d = g_2c.double()
    frob_2c = float(torch.linalg.vector_norm(g_2c_d).item())
    h_g_2c = min(1.0, frob_2c / (math.sqrt(2.0) * 0.99999997))
    exec_ratio = float((g_2c_d * delta_2c).sum().item()) / (math.sqrt(2.0) * h_g_2c * frob_2c)
    assert exec_ratio >= 0.7, f"A1 #2 executed 2-coord ratio {exec_ratio} < 0.7! restarts={o_r5_2c.total_guard_restarts()}"

    # #3 (A1): Measured FP64 inward norm guarantees opNorm <= 1.0 on G=ones(1,3000,2) AND ||u||_2 <= 1.0 on 256-dim vector!
    g_3000 = torch.ones(1, 3000, 2, device=device, dtype=torch.float32)
    u_3000, _ = rect_newton_schulz(g_3000, steps=7, order="cubic", eps=0.0)
    op_3000 = float(torch.linalg.svdvals(u_3000[0].double()).max().item())
    assert op_3000 <= 1.0, f"A1 #3 G=ones(1,3000,2) opNorm exceeded 1.0: {op_3000}"
    g_256 = torch.full((1, 256), 1e-3, device=device, dtype=torch.float32)
    g_256[0, 0] = 1.0
    p_256 = nn.Parameter(torch.zeros(1, 256, device=device))
    o_256 = ChordATGOptim(
        [{"params": [p_256], "kind": "vocab_row", "lr": 1.0 / math.sqrt(256.0), "weight_decay": 0.0}],
        lr=1.0 / math.sqrt(256.0), beta=0.0, nesterov=False, emb_lr_scale=1.0, eps=0.0,
    )
    p_256.grad = g_256.clone()
    o_256.step()
    u_256_norm = float(torch.linalg.vector_norm(p_256.detach().double()).item())
    assert u_256_norm <= 1.0, f"A1 #3 256-dim vector ||u||_2 exceeded 1.0: {u_256_norm}"

    # #4 (A6): Deleted base_wd / invalid monarch_factors / None or [] state entry rejected; _ATGParamState.__copy__ flushes!
    sd_r5 = o_o7.state_dict()
    for bad_key in ("lr_mult", "monarch_factors", "base_wd", "use_mup", "rect_block_size", "ns_cadence"):
        sd_del = _copy.deepcopy(sd_r5)
        del sd_del["param_groups"][0][bad_key]
        try:
            o_o7_re.load_state_dict(sd_del)
            raise AssertionError(f"A6 #4 failed to reject deleted group key {bad_key!r}!")
        except ValueError:
            pass
    for bad_st in (None, []):
        sd_bst = _copy.deepcopy(sd_r5)
        sd_bst["state"][pid0] = bad_st
        try:
            o_o7_re.load_state_dict(sd_bst)
            raise AssertionError(f"A6 #4 failed to reject non-dict state entry {bad_st!r}!")
        except ValueError:
            pass
    # Verify _ATGParamState.__copy__ / .copy() / __deepcopy__ / __reduce__ flush deferred fast-step counters (Adv 6!)
    p_fl = nn.Parameter(torch.zeros(4, 4, device=device))
    o_fl = ChordATGOptim([{"params": [p_fl], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2)
    p_fl.grad = torch.ones_like(p_fl)
    o_fl.step()
    o_fl._pending_fast_steps.append(([o_fl.state[p_fl]], 0, 1, 0, torch.ones(1, device=device, dtype=torch.int64)))
    cp_st = _copy.copy(o_fl.state[p_fl])
    assert cp_st["step"] == 2, f"A6 #4 _ATGParamState.__copy__ missed pending step flush: {cp_st['step']}"
    o_fl._pending_fast_steps.append(([o_fl.state[p_fl]], 0, 0, 1, torch.ones(1, device=device, dtype=torch.int64)))
    cp_st2 = o_fl.state[p_fl].copy()
    assert cp_st2["step"] == 3, f"Adv 6 _ATGParamState.copy() missed pending step flush: {cp_st2['step']}"
    st_fl = o_fl.persistent_state_bytes()
    assert st_fl["ns_steps_executed"] == 2 and st_fl["off_cadence_steps"] == 1, f"R6 #2 deferred cadence telemetry lost: {st_fl}"

    # ---- Round 6 Astra Regressions (#2, #3, #4, #5, #6) ----
    # #4 (A1): Guard restart MUST validate ACTUAL FP32 fallback delta (`n=50000, gamma=0.9999`) in strict & fast mode!
    for fm_4 in (False, True):
        p_r6_4 = nn.Parameter(torch.zeros(50000, 2, device=device))
        o_r6_4 = ChordATGOptim(
            [{"params": [p_r6_4], "kind": "rect_matrix"}],
            lr=0.01, beta=0.0, weight_decay=0.0, rect_lr_scale=1.0,
            rms_floor=0.1, guard_gamma=0.9999,
        )
        o_r6_4._fast_train = fm_4
        p_r6_4.grad = torch.zeros_like(p_r6_4)
        p_r6_4.grad[:, 0] = 1.0
        o_r6_4.step()
        delta_4 = (-p_r6_4.detach()).double()
        g4_d = p_r6_4.grad.detach().double()
        frob_4 = float(torch.linalg.vector_norm(g4_d).item())
        h_g_4 = min(1.0, frob_4 / (math.sqrt(100000.0) * 0.1))
        step_sc_4 = 0.01 * math.sqrt(50000.0 / 2.0)
        ratio_4 = float((g4_d * delta_4).sum().item()) / (step_sc_4 * h_g_4 * frob_4)
        assert ratio_4 >= 0.9999, f"R6 #4 (fast={fm_4}) alignment {ratio_4} < 0.9999!"
        assert float(torch.linalg.svdvals((delta_4 / (step_sc_4 * h_g_4))).max().item()) <= 1.0 + 1e-6

    # #5 (A1): Outward FP64 norm enclosure defeats rank-1 `G[0,:,0]=2^-27, G[0,0,0]=1` AND 8-coord `[1, 2^-27, ...]`!
    g_r6_5m = torch.zeros(1, 3000, 2, device=device, dtype=torch.float32)
    g_r6_5m[0, :, 0] = 2.0 ** -27
    g_r6_5m[0, 0, 0] = 1.0
    for ord_5 in ("cubic", "quintic"):
        u_r6_5m, _ = rect_newton_schulz(g_r6_5m, steps=7, order=ord_5, eps=0.0)
        op_5m = float(torch.linalg.svdvals(u_r6_5m[0].double()).max().item())
        assert op_5m <= 1.0, f"R6 #5 matrix ({ord_5}) opNorm exceeded 1.0: {op_5m!r}"
    g_r6_5v = torch.full((1, 8), 2.0 ** -27, device=device, dtype=torch.float32)
    g_r6_5v[0, 0] = 1.0
    u_r6_5v, _ = rect_frob_normalize(g_r6_5v, eps=0.0)
    exact_5v = math.hypot(*[float(v) for v in u_r6_5v[0].tolist()])
    assert exact_5v <= 1.0, f"R6 #5 vector exact math.hypot exceeded 1.0: {exact_5v!r}"

    # #6 (V.2): Exact nuclear-weighted blockwise polar attains exact optimum `1.4213022` AND `1.0 == ||E||_F` on rank-1 `E[0,0]=1`!
    e_r6_6a = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.01, 0.0, 0.0]], device=device, dtype=torch.float32)
    u_r6_6a, _ = rect_blockwise_nuclear_l2_polar(e_r6_6a, block_size=2, steps=7, eps=0.0)
    ip_6a = float((e_r6_6a.double() * u_r6_6a.double()).sum().item())
    opt_6a = math.hypot(1.01, 1.0)
    assert abs(ip_6a - opt_6a) < 1e-5, f"R6 #6 exact optimum mismatch: {ip_6a} vs {opt_6a}"
    assert float(torch.linalg.svdvals(u_r6_6a.double()).max().item()) <= 1.0
    e_r6_6b = torch.zeros(64, 64, device=device, dtype=torch.float32)
    e_r6_6b[0, 0] = 1.0
    u_r6_6b, _ = rect_blockwise_nuclear_l2_polar(e_r6_6b, block_size=32, eps=0.0)
    ip_6b = float((e_r6_6b.double() * u_r6_6b.double()).sum().item())
    assert ip_6b >= 1.0 and float(torch.linalg.svdvals(u_r6_6b.double()).max().item()) <= 1.0, f"R6 #6 rank-1 E[0,0]=1 failed: ip={ip_6b}"

    # #2: Deferred fast-tx cadence-4 uninterrupted vs per-step `state_dict()` parity + pending rejected/committed step flush!
    def _run_cad4_mock(flush_each: bool):
        p_c = nn.Parameter(torch.zeros(4, 4, device=device))
        o_c = ChordATGOptim(
            [{"params": [p_c], "kind": "rect_matrix", "lr": 1.0, "weight_decay": 0.0}],
            lr=1.0, beta=0.0, nesterov=False, rect_lr_scale=1.0, ns_cadence=4,
        )
        o_c._fast_train = True
        p_c.grad = torch.eye(4, device=device)
        o_c.step()  # Step 1 allocates state (NS step 1)
        for _ in range(8):
            p_c.grad = torch.eye(4, device=device)
            if flush_each:
                _ = o_c.state_dict()
            o_c.step()
        return p_c.detach().clone(), o_c.persistent_state_bytes()

    p_c_unint, st_c_unint = _run_cad4_mock(False)
    p_c_flush, st_c_flush = _run_cad4_mock(True)
    assert torch.equal(p_c_unint, p_c_flush), f"R6 #2 cadence-4 parity mismatch: {p_c_unint[0,0]} vs {p_c_flush[0,0]}"
    assert st_c_unint["ns_steps_executed"] == 3 and st_c_unint["off_cadence_steps"] == 6, st_c_unint
    # Explicitly simulate 3 pending committed fast steps + 1 rejected step -> next step MUST flush & run NS (step 5)!
    p_c_def = nn.Parameter(torch.zeros(4, 4, device=device))
    o_c_def = ChordATGOptim(
        [{"params": [p_c_def], "kind": "rect_matrix", "lr": 1.0, "weight_decay": 0.0}],
        lr=1.0, beta=0.0, nesterov=False, rect_lr_scale=1.0, ns_cadence=4,
    )
    o_c_def._fast_train = True
    p_c_def.grad = torch.eye(4, device=device)
    o_c_def.step()  # committed step 1 (NS)
    for ok_v in (1, 1, 1, 0):  # 3 off-cadence commits (steps 2,3,4) + 1 rejected nonfinite step
        o_c_def._pending_fast_steps.append(([o_c_def.state[p_c_def]], 0, 0, 1, torch.tensor([ok_v], device=device, dtype=torch.int64)))
    p_c_def.grad = torch.eye(4, device=device)
    o_c_def.step()  # MUST flush pending -> committed step is 4 -> next_step=5 -> on_cadence (NS)!
    st_c_def = o_c_def.persistent_state_bytes()
    assert o_c_def.state[p_c_def]["step"] == 5 and st_c_def["ns_steps_executed"] == 2 and st_c_def["off_cadence_steps"] == 3, st_c_def

    # #3: normal -> inference_mode -> normal 3-step sequence works cleanly!
    p_r6_3 = nn.Parameter(torch.zeros(4, 4, device=device))
    o_r6_3 = ChordATGOptim([{"params": [p_r6_3], "kind": "vocab_row", "lr": 1.0, "weight_decay": 0.0}], lr=1.0, beta=0.0, nesterov=False)
    o_r6_3._fast_train = True
    p_r6_3.grad = torch.ones_like(p_r6_3)
    o_r6_3.step()
    with torch.inference_mode():
        o_r6_3.step()
    o_r6_3.step()
    assert o_r6_3.state[p_r6_3]["step"] == 3, f"R6 #3 3-step inference sequence failed: {o_r6_3.state[p_r6_3]['step']}"

    # ---- Round 7 Astra Regressions (R6-3 alignment enclosure + R6-5 single-tile SVD + Advisory H) ----
    # R6-3a: Exact alignment enclosure MUST restart on `G=[[1,1,1],[1,2^-27,0],[0,0,0]], E[0,0]=1, gamma=0.5` across all 3 geometries!
    g_r7_3a = torch.tensor([[1.0, 1.0, 1.0], [1.0, 2.0 ** -27, 0.0], [0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
    e_r7_3a = torch.zeros_like(g_r7_3a)
    e_r7_3a[0, 0] = 1.0
    for kind_3a, shape_3a in (("rect_matrix", (3, 3)), ("vocab_row", (1, 9)), ("clos3_block", (1, 1, 8, 8))):
        for fm_3a in (False, True):
            p_3a = nn.Parameter(torch.zeros(*shape_3a, device=device))
            g_cur = torch.zeros(*shape_3a, device=device)
            e_cur = torch.zeros(*shape_3a, device=device)
            if kind_3a == "rect_matrix":
                g_cur.copy_(g_r7_3a); e_cur.copy_(e_r7_3a)
            elif kind_3a == "vocab_row":
                g_cur[0].copy_(g_r7_3a.reshape(-1)); e_cur[0].copy_(e_r7_3a.reshape(-1))
            else:
                g_cur[0, 0, :3, :3].copy_(g_r7_3a); e_cur[0, 0, :3, :3].copy_(e_r7_3a)
            o_3a = ChordATGOptim(
                [{"params": [p_3a], "kind": kind_3a, "lr": 1.0, "weight_decay": 0.0}],
                lr=1.0, beta=0.5, nesterov=False, rect_lr_scale=1.0, emb_lr_scale=1.0, polar_lr_scale=1.0,
                rms_floor=0.01, guard_gamma=0.5,
            )
            o_3a._fast_train = fm_3a
            p_3a.grad = 2.0 * (2.0 * e_cur - g_cur)
            o_3a.step()
            with torch.no_grad():
                p_3a.zero_()
            p_3a.grad = g_cur.clone()
            o_3a.step()
            assert o_3a.total_guard_restarts() >= 1, f"R6-3a ({kind_3a}, fast={fm_3a}) missed restart!"
    # R6-3b: Post-restart fallback enclosure MUST atomically reject `eps=2, lr=1.25*2^-149, gamma=0.8, G=[1,2^-27,...]`!
    for kind_3b, shape_3b in (("rect_matrix", (2, 2)), ("vocab_row", (1, 4)), ("clos3_block", (1, 1, 8, 8))):
        p_3b = nn.Parameter(torch.zeros(*shape_3b, device=device))
        g_3b = torch.zeros(*shape_3b, device=device)
        g_3b.view(-1)[0] = 1.0
        g_3b.view(-1)[1] = 2.0 ** -27
        lr_sub = 1.25 * (2.0 ** -149)
        scale_div = math.sqrt(float(shape_3b[-1])) if kind_3b in ("vocab_row", "clos3_block") else 1.0
        o_3b = ChordATGOptim(
            [{"params": [p_3b], "kind": kind_3b, "lr": lr_sub / scale_div, "weight_decay": 0.0, "eps": 2.0}],
            lr=lr_sub / scale_div, beta=0.0, nesterov=False, rect_lr_scale=1.0, emb_lr_scale=1.0, polar_lr_scale=1.0,
            rms_floor=0.0, guard_gamma=0.8, eps=2.0,
        )
        p_3b.grad = g_3b
        o_3b.step()
        assert o_3b.nonfinite_skips == 1 and float(p_3b.abs().max().item()) == 0.0, f"R6-3b ({kind_3b}) committed insufficient fallback!"

    # R6-5 + R7-3: Single-tile `method="svd"` (`m <= b_sz, n <= b_sz`, incl. b in (2, 32, 128) & 128x48 patch_embed!) MUST execute SVD!
    e_r7_5a = torch.diag(torch.tensor([1.0, 0.01], device=device, dtype=torch.float32))
    for b_r73 in (2, 32, 128):
        u_r7_5a, _ = rect_blockwise_nuclear_l2_polar(e_r7_5a, block_size=b_r73, method="svd", eps=0.0)
        obj_5a = float((e_r7_5a.double() * u_r7_5a.double()).sum().item())
        assert abs(obj_5a - 1.01) < 1e-6, f"R7-3 single-tile SVD (b={b_r73}) bypassed into NS: obj={obj_5a}"
    e_r73_pe = torch.randn(128, 48, device=device, dtype=torch.float32)
    u_r73_pe, _ = rect_blockwise_nuclear_l2_polar(e_r73_pe, block_size=128, method="svd", eps=0.0)
    op_r73_pe = float(torch.linalg.svdvals(u_r73_pe.double()).max().item())
    nuc_r73_pe = float(torch.linalg.svdvals(e_r73_pe.double()).sum().item())
    ip_r73_pe = float((e_r73_pe.double() * u_r73_pe.double()).sum().item())
    assert op_r73_pe <= 1.0 and abs(ip_r73_pe - nuc_r73_pe) / max(1.0, nuc_r73_pe) < 1e-5, (op_r73_pe, ip_r73_pe, nuc_r73_pe)
    # R7-2: FP64 parameters AND FP64 gradients MUST raise TypeError without mutating live params!
    p_f64_init = nn.Parameter(torch.full((2, 2), 1.0 + 2.0 ** -25, device=device, dtype=torch.float64))
    try:
        ChordATGOptim([{"params": [p_f64_init], "kind": "rect_matrix", "lr": 0.0}], lr=0.0)
        raise AssertionError("R7-2 failed to reject FP64 parameter in __init__!")
    except TypeError:
        pass
    p_f32_g64 = nn.Parameter(torch.ones(2, 2, device=device, dtype=torch.float32))
    p_f32_g64.grad_dtype = None
    o_g64 = ChordATGOptim([{"params": [p_f32_g64], "kind": "rect_matrix", "lr": 1e-2}], lr=1e-2)
    p_f32_g64.grad = torch.ones(2, 2, device=device, dtype=torch.float64)
    try:
        o_g64.step()
        raise AssertionError("R7-2 failed to reject FP64 gradient in step()!")
    except TypeError:
        pass
    assert torch.equal(p_f32_g64.detach(), torch.ones(2, 2, device=device, dtype=torch.float32))
    o_g64.param_groups[0]["params"][0] = p_f64_init
    p_f64_init.grad = torch.zeros_like(p_f64_init)
    try:
        o_g64.step()
        raise AssertionError("R7-2 failed to reject swapped-in FP64 param in step()!")
    except TypeError:
        pass
    assert float(p_f64_init[0, 0].item()) == (1.0 + 2.0 ** -25), "R7-2 mutated FP64 param!"
    # R8-1: Inactive swapped-in FP64 param (p.grad=None) in step() AND empty-state load_state_dict MUST raise TypeError atomically!
    p_r81_act = nn.Parameter(torch.ones(2, 2, device=device, dtype=torch.float32))
    p_r81_inact = nn.Parameter(torch.ones(2, 2, device=device, dtype=torch.float32))
    o_r81 = ChordATGOptim([{"params": [p_r81_act, p_r81_inact], "kind": "rect_matrix", "lr": 1e-2}], lr=1e-2)
    p_r81_act.grad = torch.ones(2, 2, device=device, dtype=torch.float32)
    o_r81.step()
    snap_r81_p = p_r81_act.detach().clone()
    snap_r81_m = o_r81.state[p_r81_act]["momentum"].detach().clone()
    empty_sd_r81 = ChordATGOptim(
        [{"params": [nn.Parameter(torch.ones(2, 2, device=device)), nn.Parameter(torch.ones(2, 2, device=device))], "kind": "rect_matrix", "lr": 9e-2}],
        lr=9e-2,
    ).state_dict()
    p_r81_f64 = nn.Parameter(torch.ones(2, 2, device=device, dtype=torch.float64))
    o_r81.param_groups[0]["params"][1] = p_r81_f64
    p_r81_f64.grad = None
    p_r81_act.grad = torch.ones(2, 2, device=device, dtype=torch.float32)
    try:
        o_r81.step()
        raise AssertionError("R8-1 failed to reject inactive FP64 param in step()!")
    except TypeError:
        pass
    assert torch.equal(p_r81_act.detach(), snap_r81_p), "R8-1 step() mutated active sibling param!"
    try:
        o_r81.load_state_dict(empty_sd_r81)
        raise AssertionError("R8-1 failed to reject empty-state load_state_dict on swapped-in FP64 param!")
    except TypeError:
        pass
    assert float(o_r81.param_groups[0]["lr"]) == 1e-2 and torch.equal(o_r81.state[p_r81_act]["momentum"], snap_r81_m), (
        "R8-1 load_state_dict mutated lr or momentum before rejecting FP64 param!"
    )
    e_r7_5b = torch.diag(torch.tensor([1.0e5, 1.0e-9], device=device, dtype=torch.float32))
    u_r7_5b, _ = rect_blockwise_nuclear_l2_polar(e_r7_5b, block_size=2, method="svd", eps=0.0)
    assert float(u_r7_5b[1, 1].item()) > 0.99, f"R6-5 relative cutoff dropped resolvable 1e-9 singular value: {u_r7_5b}"
    # Advisory H: NaN/Inf gradient to blockwise SVD MUST route cleanly to transactional `nonfinite_skips` (no _LinAlgError!)
    p_ah = nn.Parameter(torch.zeros(16, 16, device=device))
    o_ah = ChordATGOptim([{"params": [p_ah], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2, rect_block_size=8)
    p_ah.grad = torch.eye(16, device=device)
    o_ah.step()
    snap_ah = p_ah.detach().clone()
    p_ah.grad = torch.full_like(p_ah, float("nan"))
    o_ah.step()
    assert o_ah.nonfinite_skips == 1 and torch.equal(p_ah.detach(), snap_ah), "Advisory H NaN blockwise SVD failed to skip cleanly!"

    # Part V (§V.2): Nuclear-Weighted l2-of-Spectral Blockwise Polar (`opNorm <= 1.0`, `<E, U> >= ||E||_F`, exact √(PQ)x anisotropic gain!)
    e_blk_rand = torch.randn(2, 64, 64, device=device)
    u_blk, _ = rect_blockwise_nuclear_l2_polar(e_blk_rand, block_size=16, steps=7, eps=0.0)
    for bi in range(2):
        op_b = float(torch.linalg.svdvals(u_blk[bi].double()).max().item())
        assert op_b <= 1.0, f"Part V §V.2 blockwise polar opNorm > 1.0: {op_b}"
        ip_b = float((e_blk_rand[bi].double() * u_blk[bi].double()).sum().item())
        fn_b = float(torch.linalg.vector_norm(e_blk_rand[bi].double()).item())
        assert ip_b >= fn_b * (1.0 - 1e-5), f"Part V §V.2 Frobenius alignment violated: {ip_b} < {fn_b}"
    # Anisotropic 1-active-block witness (`4x4` grid -> exact `4x` gain over uniform `1/sqrt(16)`!)
    e_aniso = torch.zeros(1, 64, 64, device=device)
    e_aniso[0, :16, :16] = torch.eye(16, device=device)
    u_aniso, _ = rect_blockwise_nuclear_l2_polar(e_aniso, block_size=16, steps=7, eps=0.0)
    ip_aniso = float((e_aniso[0].double() * u_aniso[0].double()).sum().item())
    assert abs(ip_aniso - 16.0) < 1e-4, f"Part V §V.2 anisotropic witness expected 16.0, got {ip_aniso}"

    # Part V (§V.3): Cadence-K (`ns_cadence=4`) executes NS on steps 1, 5 and zero-NS on steps 2, 3, 4 + opposing guard fallback!
    p_cad = nn.Parameter(torch.zeros(32, 32, device=device))
    o_cad = ChordATGOptim(
        [{"params": [p_cad], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.0}],
        lr=1e-2, beta=0.95, guard_gamma=0.5, rect_block_size=16, ns_cadence=4,
    )
    g_cad = torch.randn(32, 32, device=device)
    for st_i in range(5):
        p_cad.grad = (-g_cad if st_i == 3 else g_cad).clone()
        o_cad.step()
    st_cad = o_cad.persistent_state_bytes()
    assert st_cad["ns_steps_executed"] == 2 and st_cad["off_cadence_steps"] == 3, st_cad
    assert o_cad.total_guard_restarts() >= 1, "Part V §V.3 off-cadence guard should restart on reversed gradient!"

    # Part V (§V.4): Box-bounded RMSNorm (`norm_box_bound=4.0`) prevents unbounded gain drift while preserving `rail_norm` cap!
    class _NormPair(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = md.RMSNorm(16)
            self.rail_norm = md.RMSNorm(16)
            with torch.no_grad():
                self.rail_norm.weight.fill_(0.02)

    np_mod = _NormPair().to(device)
    np_grps = build_atg_param_groups(np_mod, base_lr=0.5, base_wd=0.0, rail_gain_cap=0.04, norm_box_bound=4.0)
    np_opt = ChordATGOptim(np_grps, lr=0.5, weight_decay=0.0, mode="O6", fast_mode=True)
    assert np_opt.fast_mode is True
    for _ in range(30):
        np_mod.norm1.weight.grad = torch.full_like(np_mod.norm1.weight, -1.0)
        np_mod.rail_norm.weight.grad = torch.full_like(np_mod.rail_norm.weight, -1.0)
        np_opt.step()
    assert float(np_mod.norm1.weight.abs().max().item()) <= 4.0, "Part V §V.4 norm_box_bound=4.0 exceeded!"
    assert float(np_mod.rail_norm.weight.abs().max().item()) <= 0.04, "rail_norm cap 0.04 exceeded!"
    assert np_opt.persistent_state_bytes()["adamw_groups"] == 0

    # BlockPolar-NS (`block_polar_method="ns"`) fast_mode vs strict parity + invalid method rejection!
    p_bp_s = nn.Parameter(torch.randn(32, 32, device=device))
    p_bp_f = nn.Parameter(p_bp_s.detach().clone())
    o_bp_s = ChordATGOptim(
        [{"params": [p_bp_s], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.01}],
        lr=1e-2, mode="O6", rect_block_size=16, block_polar_method="ns", guard_gamma=0.1, ns_cadence=2, fast_mode=False,
    )
    o_bp_f = ChordATGOptim(
        [{"params": [p_bp_f], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.01}],
        lr=1e-2, mode="O6", rect_block_size=16, block_polar_method="ns", guard_gamma=0.1, ns_cadence=2, fast_mode=True,
    )
    for _ in range(4):
        g_bp = torch.randn(32, 32, device=device)
        p_bp_s.grad = g_bp.clone()
        p_bp_f.grad = g_bp.clone()
        o_bp_s.step()
        o_bp_f.step()
    bp_diff = float((p_bp_s.detach() - p_bp_f.detach()).abs().max().item())
    assert bp_diff < 1e-5, f"BlockPolar-NS fast_mode vs strict drift: {bp_diff}"
    assert o_bp_f.state[p_bp_f]["step"] == 4
    sd_bp = o_bp_f.state_dict()
    o_bp_f.load_state_dict(sd_bp)
    try:
        ChordATGOptim([p_bp_s], block_polar_method="invalid")
        raise AssertionError("Expected invalid block_polar_method rejection")
    except ValueError:
        pass
    try:
        build_atg_param_groups(np_mod, base_lr=1e-3, norm_box_bound=-1.0)
        raise AssertionError("Expected negative norm_box_bound rejection")
    except ValueError:
        pass

    # B1/B2/B4 regressions: exact Clos-3 atom-count cadence telemetry, zero-`.item()` device-only aux direction,
    # and read-only gradient storage overlap rejection (`a.grad = b.detach()`)!
    p_ov_a = nn.Parameter(torch.randn(8, device=device))
    p_ov_b = nn.Parameter(torch.randn(8, device=device))
    snap_ov_a, snap_ov_b = p_ov_a.detach().clone(), p_ov_b.detach().clone()
    o_ov = ChordATGOptim([{"params": [p_ov_a, p_ov_b], "kind": "scalar_softsign", "lr": 1e-2}], mode="O6")
    p_ov_a.grad = p_ov_b.detach()
    p_ov_b.grad = torch.ones_like(p_ov_b)
    try:
        o_ov.step()
        raise AssertionError("B4: failed to reject a.grad aliasing writable param b!")
    except ValueError:
        pass
    assert torch.equal(p_ov_a.detach(), snap_ov_a) and torch.equal(p_ov_b.detach(), snap_ov_b)

    # B2 nested profiler regression: verify LITERAL ZERO `aten::_local_scalar_dense` calls (including inside C++ ops!)
    # for `no_host_sync=True` + `method="ns"` across `[10,1,256]`, `[4,8,256]`, `[2,16,256]`, `[2,32,32]` (`guard_gamma` 0 & 0.1)
    # AND verify strict outward soundness (`opNorm(u_ns) <= 1.0` in exact FP64 SVD) + honest `sync_counter` on `method="svd"` & eps fallback!
    for shp_b2, rbs_b2, bpm_b2 in (
        ((10, 1, 256), None, "ns"),
        ((4, 8, 256), None, "ns"),
        ((2, 16, 256), None, "ns"),
        ((2, 32, 32), 16, "ns"),
    ):
        g_b2 = torch.randn(*shp_b2, device=device)
        ge_b2 = g_b2.clone()
        ge_b2[0] = -ge_b2[0]
        cad_t_b2 = torch.tensor([(i % 2 == 0) for i in range(shp_b2[0])], device=device, dtype=torch.bool)
        for gg_b2 in (0.0, 0.1):
            sc_b2 = [0]
            with torch.autograd.profiler.profile(use_device=None) as prof_b2:
                d_ns, u_ns, _, r_ns, ok_ns = o_bp_f._guarded_matrix_direction(
                    g_b2, ge_b2, 5, "cubic", 0.0, 1e-3, gg_b2,
                    step_scale=1e-2, fast_mode=True, rect_block_size=rbs_b2,
                    on_cadence=cad_t_b2, block_polar_method=bpm_b2,
                    no_host_sync=True, sync_counter=sc_b2,
                )
            local_scalar_cnt = sum(
                ev.count for ev in prof_b2.function_events if "local_scalar_dense" in ev.name
            )
            assert local_scalar_cnt == 0 and sc_b2[0] == 0, (
                f"B2 profiler caught {local_scalar_cnt} local_scalar_dense / sync_counter={sc_b2[0]} on {shp_b2} gg={gg_b2}!"
            )
            assert bool(ok_ns.item())
            # Exact FP64 SVD operator-norm verification: strictly <= 1.0 on every atom!
            exact_op = torch.linalg.matrix_norm(u_ns.double(), ord=2)
            assert float(exact_op.max().item()) <= 1.0, f"B2 async opnorm exceeded 1.0: {exact_op.max().item()}"
            if min(shp_b2[-2], shp_b2[-1]) == 1:
                d_ref, _, _, r_ref, _ = o_bp_f._guarded_matrix_direction(
                    g_b2, ge_b2, 5, "cubic", 0.0, 1e-3, gg_b2,
                    step_scale=1e-2, fast_mode=True, rect_block_size=rbs_b2,
                    on_cadence=cad_t_b2, block_polar_method=bpm_b2, no_host_sync=False,
                )
                assert float((d_ns - d_ref).abs().max().item()) == 0.0 and int(r_ns.item()) == int(r_ref.item())

    # Verify honest sync_counter > 0 when method="svd" runs torch.linalg.svd OR when eps ambiguity fallback triggers!
    sc_svd = [0]
    g_svd_b2 = torch.randn(2, 32, 32, device=device)
    o_bp_f._guarded_matrix_direction(
        g_svd_b2, g_svd_b2, 5, "cubic", 0.0, 0.0, 0.0,
        step_scale=1e-2, fast_mode=True, rect_block_size=16,
        on_cadence=True, block_polar_method="svd",
        no_host_sync=True, sync_counter=sc_svd,
    )
    assert sc_svd[0] >= 1, f"B2: expected honest sync_counter >= 1 for method='svd', got {sc_svd[0]}"
    sc_amb = [0]
    g_amb = torch.zeros(1, 8, device=device)
    g_amb[0, 0] = 1e-12  # hits exact ambiguity band [0.5e-12, 2e-12] -> 4 host ops (.item, nonzero, tolist, cpu)
    _safe_frob_norm_full(g_amb, eps=1e-12, exact_tiebreak=True, frob_active_backend_fn=None, sync_counter=sc_amb)
    assert sc_amb[0] == 4, f"B2: expected sync_counter == 4 on triggered eps ambiguity fallback, got {sc_amb[0]}"

    # B2 Round 4 tightness regression: zero-sync `method="ns", no_host_sync=True` MUST match `blockpolar_ns_cpu_ref`
    # AND synchronous `no_host_sync=False` to `< 1e-5` on `[32, 32]` (B=16) and `[128, 48]` (B=16) with 0 local_scalar_dense!
    fk67_st = _get_fast_kernels_mod()
    for shp_t, rbs_t in (((32, 32), 16), ((128, 48), 16), ((4, 8, 256), None)):
        m_t = torch.randn(*shp_t, device=device)
        with torch.autograd.profiler.profile(use_device=None) as prof_t:
            if rbs_t is not None:
                u_async, _ = rect_blockwise_nuclear_l2_polar(
                    m_t, block_size=rbs_t, steps=5, order="cubic", eps=0.0, method="ns", no_host_sync=True
                )
            else:
                u_async, _ = rect_newton_schulz(m_t, steps=5, order="cubic", eps=0.0, no_host_sync=True)
        lsc_t = sum(ev.count for ev in prof_t.function_events if "local_scalar_dense" in ev.name)
        assert lsc_t == 0, f"B2 R4: {lsc_t} local_scalar_dense on {shp_t}!"
        if rbs_t is not None:
            u_sync, _ = rect_blockwise_nuclear_l2_polar(
                m_t, block_size=rbs_t, steps=5, order="cubic", eps=0.0, method="ns", no_host_sync=False
            )
            assert float((u_async - u_sync).abs().max().item()) < 1e-5, f"B2 R4 async vs sync drift on {shp_t}"
            if fk67_st is not None:
                u_fk, _ = fk67_st.blockpolar_ns_cpu_ref(m_t.cpu(), rbs_t, steps=5, order="cubic", eps=0.0)
                assert float((u_async.cpu() - u_fk).abs().max().item()) < 1e-5, f"B2 R4 async vs fk67 drift on {shp_t}"
        else:
            u_sync, _ = rect_newton_schulz(m_t, steps=5, order="cubic", eps=0.0, no_host_sync=False)
            assert float((u_async - u_sync).abs().max().item()) < 1e-5, f"B2 R4 async vs sync NS drift on {shp_t}"

    p_b1_c = nn.Parameter(torch.randn(3, 8, 8, 8, device=device))  # 24 Clos-3 atoms!
    p_b1_r = nn.Parameter(torch.randn(8, 16, device=device))        # 1 rect_matrix atom!
    o_b1 = ChordATGOptim(
        [
            {"params": [p_b1_c], "kind": "clos3_block", "lr": 1e-2, "ns_cadence": 4},
            {"params": [p_b1_r], "kind": "rect_matrix", "lr": 1e-2, "ns_cadence": 4},
        ],
        mode="O6",
    )
    _, cad_b1, _ = o_b1._prepare_disp_step_telemetry(
        [(o_b1.param_groups[0], p_b1_c, torch.zeros_like(p_b1_c)), (o_b1.param_groups[1], p_b1_r, torch.zeros_like(p_b1_r))]
    )
    assert [(cad, atoms) for _, cad, atoms in cad_b1] == [(4, 24), (4, 1)], cad_b1

    # Iteration #2 regressions:
    # 1) Verify p._version & momentum._version strictly increment on EVERY `fast_mode=True` step
    #    (preventing stale mk4 weight-cache hits!), plus verify 13-arg `dst_tensors` contract in `_step_hybrid_batched_cuda`.
    p_ver = nn.Parameter(torch.randn(1, 2, 8, 8, device=device))
    p_ver_r = nn.Parameter(torch.randn(128, 48, device=device))
    o_ver = ChordATGOptim(
        [
            {"params": [p_ver], "kind": "clos3_block", "lr": 1e-2, "weight_decay": 0.01},
            {"params": [p_ver_r], "kind": "rect_matrix", "lr": 1e-2, "weight_decay": 0.01},
        ],
        mode="O6", fast_mode=True,
    )
    for st_i in range(3):
        v_p0, v_r0 = int(p_ver._version), int(p_ver_r._version)
        v_m0 = int(o_ver.state[p_ver]["momentum"]._version) if p_ver in o_ver.state else -1
        p_ver.grad = torch.randn_like(p_ver)
        p_ver_r.grad = torch.randn_like(p_ver_r)
        o_ver.step()
        assert int(p_ver._version) > v_p0 and int(p_ver_r._version) > v_r0, (
            f"fast_mode=True step {st_i + 1} failed to increment p._version!"
        )
        if v_m0 >= 0:
            assert int(o_ver.state[p_ver]["momentum"]._version) > v_m0, (
                f"fast_mode=True step {st_i + 1} failed to increment momentum._version!"
            )

    # 2) Verify 1-launch dual-probe FP32 Weyl-Cholesky certifier uses <= 1 `cholesky_ex` call per bucket
    #    (ZERO 28-step bisection!), 0 `local_scalar_dense`, 0.00e+00 diff on `[128, 48]`, and exact soundness!
    g_128_48 = torch.randn(1, 128, 48, device=device)
    with torch.autograd.profiler.profile(use_device=None) as prof_dp:
        u_128_async, _ = rect_newton_schulz(g_128_48, steps=7, order="cubic", eps=0.0, no_host_sync=True)
    chol_calls_dp = sum(ev.count for ev in prof_dp.function_events if "cholesky_ex" in ev.name)
    lsc_dp = sum(ev.count for ev in prof_dp.function_events if "local_scalar_dense" in ev.name)
    assert lsc_dp == 0, f"Dual-probe FP32 certifier triggered {lsc_dp} local_scalar_dense!"
    assert chol_calls_dp <= 1, f"Expected <= 1 cholesky_ex launch per bucket, got {chol_calls_dp}!"
    u_128_sync, _ = rect_newton_schulz(g_128_48, steps=7, order="cubic", eps=0.0, no_host_sync=False)
    assert float((u_128_async - u_128_sync).abs().max().item()) < 1e-5
    assert float(torch.linalg.matrix_norm(u_128_async.double(), ord=2).max().item()) <= 1.0

    # Iteration #3 regressions:
    # 1) 31-tensor ChordV67 `rect_matrix` super-bucketing (O6 + Guarded O6 + rms_floor + 4D Conv2d + mixed groups):
    #    Verify exact parity (`<= 2e-6`) vs strict per-tensor reference, 0 live-param mutation in Phase 1B,
    #    0 host syncs (`local_scalar_dense == 0`), atomic NaN/Inf isolation, and >= 8x op reduction vs per-tensor Guarded!
    r3_shapes = (
        [(1, 256)] * 10
        + [(8, 256)] * 4
        + [(16, 256)] * 4
        + [(256, 16)] * 4
        + [(256, 2)]
        + [(128, 3, 4, 4)]  # 4D patch_embed -> (128, 48)
        + [(256, 128)] * 2
        + [(256, 256)] * 4
        + [(256, 512)]
    )
    assert len(r3_shapes) == 31
    for gg_i3, rfl_i3 in ((0.0, 0.0), (0.1, 0.0), (0.1, 0.05)):
        torch.manual_seed(2027)
        ps_i3 = [nn.Parameter(torch.randn(sh, device=device) * 0.2) for sh in r3_shapes]
        o_i3 = ChordATGOptim(
            [{"params": ps_i3, "kind": "rect_matrix", "lr": 3e-3, "weight_decay": 0.01, "eps": 0.0}],
            lr=3e-3, mode="O6", ns_order="cubic", guard_gamma=gg_i3, rms_floor=rfl_i3, fast_mode=True,
        )
        grp_i3 = o_i3.param_groups[0]
        fb_i3 = []
        p_orig_i3 = []
        ref_p_i3 = []
        ref_m_i3 = []
        ref_rst_i3 = 0
        for p_i in ps_i3:
            g_i = torch.randn_like(p_i) * 0.25
            m_i = torch.randn_like(p_i, dtype=torch.float32) * 0.1
            fb_i3.append((grp_i3, p_i, g_i, m_i, torch.empty_like(p_i), torch.empty_like(m_i), None, True))
            p_orig_i3.append(p_i.detach().clone())
            md_i = int(p_i.size(0))
            nd_i = int(p_i.numel() // md_i)
            gm_i = g_i.float().reshape(1, md_i, nd_i)
            mo_i = m_i.reshape(1, md_i, nd_i)
            gs_i = gm_i * 0.1
            mn_i = mo_i * 0.9 + gs_i
            ge_i = mn_i * 0.9 + gs_i
            fl_i = math.sqrt(float(md_i * nd_i)) * rfl_i3 if rfl_i3 > 0.0 else 0.0
            sc_i = 3e-3 * math.sqrt(float(md_i) / float(nd_i)) * 4.0
            d_r, u_r, _, r_r, ok_r = o_i3._guarded_matrix_direction(
                gm_i, ge_i, 7, "cubic", 0.0, fl_i, gg_i3, step_scale=sc_i, fast_mode=False
            )
            assert bool(ok_r.item()) and float(torch.linalg.matrix_norm(u_r.double(), ord=2).max().item()) <= 1.0
            ref_rst_i3 += int(r_r.item())
            ref_p_i3.append((p_i.detach().float() * (1.0 - 3e-3 * 0.01) - d_r.reshape_as(p_i)).to(p_i.dtype))
            ref_m_i3.append(mn_i.reshape_as(m_i))

        # Warmup + profiled zero-sync check
        sc_i3 = [0]
        ok_i3, rst_i3, nb_i3 = o_i3._run_batched_rect_buckets(fb_i3, device=device, sync_counter=sc_i3)
        assert nb_i3 <= 8, f"Iter #3 expected <= 8 exact canonical buckets for 31 rect_matrix params, got {nb_i3}"
        assert sc_i3[0] == 0 and all(bool(x.item()) for x in ok_i3)
        # Live params MUST remain bit-identical after Phase 1B (exact two-phase atomicity!)
        for p_i, po_i in zip(ps_i3, p_orig_i3):
            assert torch.equal(p_i.detach(), po_i), "Iter #3 Phase 1B mutated live param in-place!"
        max_pd_i3 = max(float((it[4] - r).abs().max().item()) for it, r in zip(fb_i3, ref_p_i3))
        max_md_i3 = max(float((it[5] - r).abs().max().item()) for it, r in zip(fb_i3, ref_m_i3))
        got_rst_i3 = int(torch.cat(rst_i3, dim=0).sum().item()) if rst_i3 else 0
        assert max_pd_i3 <= 2e-6 and max_md_i3 <= 1e-7 and got_rst_i3 == ref_rst_i3, (
            f"Iter #3 parity fail gg={gg_i3} rfl={rfl_i3}: p_diff={max_pd_i3} m_diff={max_md_i3} rst={got_rst_i3}/{ref_rst_i3}"
        )
        if gg_i3 == 0.1 and rfl_i3 == 0.0:
            with torch.autograd.profiler.profile(use_device=None) as prof_i3:
                o_i3._run_batched_rect_buckets(fb_i3, device=device, sync_counter=sc_i3)
            lsc_i3 = sum(ev.count for ev in prof_i3.function_events if "local_scalar_dense" in ev.name)
            aten_i3 = sum(ev.count for ev in prof_i3.function_events if ev.name.startswith("aten::"))
            # Compare against naive per-tensor 31-param Guarded O6 baseline (which runs > 23,000 aten ops!)
            assert lsc_i3 == 0 and sc_i3[0] == 0, f"Iter #3 Guarded triggered {lsc_i3} host syncs!"
            assert aten_i3 < 8500, f"Iter #3 Guarded aten op count too high: {aten_i3} (expected < 8500 vs 23k+ baseline)!"

    # 2) Atomic nonfinite isolation inside a merged canonical transpose bucket ([16, 256] + [256, 16]!)
    p_nf1 = nn.Parameter(torch.randn(16, 256, device=device))
    p_nf2 = nn.Parameter(torch.randn(256, 16, device=device))
    o_nf = ChordATGOptim([{"params": [p_nf1, p_nf2], "kind": "rect_matrix", "lr": 1e-2, "eps": 0.0}], mode="O6", guard_gamma=0.1, fast_mode=True)
    g_nf1 = torch.randn_like(p_nf1)
    g_nf1[0, 0] = float("nan")
    ok_nf, _, nb_nf = o_nf._run_batched_rect_buckets([
        (o_nf.param_groups[0], p_nf1, g_nf1, torch.zeros_like(p_nf1), torch.empty_like(p_nf1), torch.empty_like(p_nf1), None, True),
        (o_nf.param_groups[0], p_nf2, torch.randn_like(p_nf2), torch.zeros_like(p_nf2), torch.empty_like(p_nf2), torch.empty_like(p_nf2), None, True),
    ], device=device)
    assert nb_nf == 1 and (not all(bool(x.item()) for x in ok_nf)), "Iter #3 canonical transpose bucket missed NaN grad!"

    # 3) Iter #3 B1: Mixed-beta FP64 `(1.0 - beta)` precision matches standalone scalar Python bit-identically!
    for b_test, g_val, m_val in ((0.9, 9.0 - 2.0**-20, -1.0), (1.0 - 2.0**-26, 1.0, 0.0)):
        p_b1a = nn.Parameter(torch.zeros(4, 8, device=device))
        p_b1b = nn.Parameter(torch.zeros(4, 8, device=device))
        o_b1_solo = ChordATGOptim([{"params": [p_b1a], "kind": "rect_matrix", "lr": 1e-2, "beta": b_test, "eps": 0.0}], mode="O6", guard_gamma=0.1, fast_mode=True)
        o_b1_mix = ChordATGOptim([
            {"params": [p_b1a], "kind": "rect_matrix", "lr": 1e-2, "beta": b_test, "eps": 0.0},
            {"params": [p_b1b], "kind": "rect_matrix", "lr": 1e-2, "beta": 0.5, "eps": 0.0},
        ], mode="O6", guard_gamma=0.1, fast_mode=True)
        g_b1a = torch.full_like(p_b1a, g_val)
        m_b1a = torch.full_like(p_b1a, m_val)
        ps_solo, ms_solo = torch.empty_like(p_b1a), torch.empty_like(m_b1a)
        ps_mix, ms_mix = torch.empty_like(p_b1a), torch.empty_like(m_b1a)
        o_b1_solo._run_batched_rect_buckets([(o_b1_solo.param_groups[0], p_b1a, g_b1a, m_b1a, ps_solo, ms_solo, None, True)], device=device)
        _, _, nb_b1m = o_b1_mix._run_batched_rect_buckets([
            (o_b1_mix.param_groups[0], p_b1a, g_b1a, m_b1a, ps_mix, ms_mix, None, True),
            (o_b1_mix.param_groups[1], p_b1b, torch.randn_like(p_b1b), torch.zeros_like(p_b1b), torch.empty_like(p_b1b), torch.empty_like(p_b1b), None, True),
        ], device=device)
        assert nb_b1m == 1 and torch.equal(ms_solo, ms_mix) and torch.equal(ps_solo, ps_mix), f"B1 mixed-beta drift at beta={b_test}"
        if b_test > 0.99:
            assert float(ms_mix.abs().max().item()) > 0.0, "B1: beta=1-2^-26 zeroed momentum!"

    # 4) Iter #3 B2: Zero neighbor-coupling invariance (`[2,2]` vs `+[16,16]`, `[8,256]` vs `+[16,256]`, `[128,48]` vs `+[128,256]`)
    for sh_a, sh_b in (((2, 2), (16, 16)), ((8, 256), (16, 256)), ((128, 48), (128, 256))):
        p_ba = nn.Parameter(torch.randn(sh_a, device=device) * 0.2)
        p_bb = nn.Parameter(torch.randn(sh_b, device=device) * 0.2)
        g_ba = torch.randn_like(p_ba)
        m_ba = torch.randn_like(p_ba)
        o_b2_s = ChordATGOptim([{"params": [p_ba], "kind": "rect_matrix", "lr": 1e-2, "eps": 0.0}], mode="O6", guard_gamma=0.1, fast_mode=True)
        o_b2_p = ChordATGOptim([{"params": [p_ba, p_bb], "kind": "rect_matrix", "lr": 1e-2, "eps": 0.0}], mode="O6", guard_gamma=0.1, fast_mode=True)
        ps1, ms1 = torch.empty_like(p_ba), torch.empty_like(m_ba)
        ps2, ms2 = torch.empty_like(p_ba), torch.empty_like(m_ba)
        o_b2_s._run_batched_rect_buckets([(o_b2_s.param_groups[0], p_ba, g_ba, m_ba, ps1, ms1, None, True)], device=device)
        _, _, nb_b2p = o_b2_p._run_batched_rect_buckets([
            (o_b2_p.param_groups[0], p_ba, g_ba, m_ba, ps2, ms2, None, True),
            (o_b2_p.param_groups[0], p_bb, torch.randn_like(p_bb), torch.randn_like(p_bb), torch.empty_like(p_bb), torch.empty_like(p_bb), None, True),
        ], device=device)
        assert nb_b2p == 2 and torch.equal(ps1, ps2) and torch.equal(ms1, ms2), f"B2 neighbor coupling on {sh_a} + {sh_b}!"

    # 5) Iter #3 B3: FakeTensorMode BEFORE and AFTER real execution NEVER poisons or crashes `_EYE_CACHE`/`_SCALAR_CACHE`!
    from torch._subclasses.fake_tensor import FakeTensorMode
    _EYE_CACHE.clear()
    _SCALAR_CACHE.clear()
    with FakeTensorMode():
        xf_b3 = torch.empty((2, 8, 8), device=device, dtype=torch.float32)
        uf_b3, _ = rect_newton_schulz(xf_b3, steps=3, order="cubic", eps=0.0, no_host_sync=True)
        assert uf_b3.shape == (2, 8, 8)
    assert len(_EYE_CACHE) == 0 and len(_SCALAR_CACHE) == 0, "B3: FakeTensorMode leaked entries into caches!"
    xr_b3 = torch.randn(2, 8, 8, device=device)
    ur_b3, _ = rect_newton_schulz(xr_b3, steps=3, order="cubic", eps=0.0, no_host_sync=True)
    assert torch.isfinite(ur_b3).all() and len(_EYE_CACHE) > 0 and len(_SCALAR_CACHE) > 0
    with FakeTensorMode():
        xf_b3_2 = torch.empty((2, 8, 8), device=device, dtype=torch.float32)
        uf_b3_2, _ = rect_newton_schulz(xf_b3_2, steps=3, order="cubic", eps=0.0, no_host_sync=True)
        assert uf_b3_2.shape == (2, 8, 8)

    return {
        "device": str(device),
        "rect_ns_cubic_3step_err": round(err_c3, 6),
        "rect_ns_quintic_3step_err": round(err_q3, 6),
        "tied_row_intersection_exact": True,
        "alignment_guard_restarts": opt_g.guard_restarts,
        "fast_mode_parity_err": fast_diff,
        "blockpolar_ns_fast_parity_err": round(bp_diff, 8),
        "norm_box_bound_verified": True,
        "astra_a1_a3_a5_a6_a7_a8_c5_c7_r3_passed": True,
        "round4_regressions_passed": True,
        "round5_regressions_passed": True,
        "part5_blockwise_aniso_ip": round(ip_aniso, 6),
        "part5_cadence4_ns_vs_off": [st_cad["ns_steps_executed"], st_cad["off_cadence_steps"]],
        "rail_norm_post_step_max": round(max_rn, 6),
        "o6_vision_stem_state": stats_o6,
        "fp16_load_state_dict_fp32_preserved": True,
        "status": "PASS",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChordATGOptim v6.7 self-test")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(_self_test(), indent=2))
