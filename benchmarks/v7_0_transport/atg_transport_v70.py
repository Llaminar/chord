# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lean-synced ATG Direct Operator-Transport Compiler & Certificate Suite (Chord v7.0).

Implements the constructive operator-transport algorithms, forward-only S2 calibration
sketch collector, O6 primal-dual healing diagnostics, and end-to-end master logit
certificates formally verified in ``Chord/ATGWeightTransportV70.lean``.

Core components:
  1. Forward-only S2 calibration sketch collector (``collect_s2_sketch``):
     zero teacher backpropagation; accumulates residual covariances ``Sigma_x``,
     cross-time lags ``1..3``, activation-aware and data-free downstream metrics
     ``G_j`` / ``G_j^(0)``, asymmetric Delta Gramians ``G_k`` / ``G_v``, Hankel
     temporal cut spectra, and SwiGLU gate operating statistics.
  2. Closed-form and certified ATG operator transforms:
     - Exact ``1 + w`` RMSNorm absorption, retained-width scaling
       ``lambda = sqrt((d_S * eps_S) / (d_T * eps_T))``, and doubly-weighted SVD.
     - Cross-ratio simultaneous diagonalization initializer, exact weighted Khatri-Rao
       least-squares solve for ``B2``, bounded-factor ALS, and Riemannian Cayley
       orthogonal gauge rotation ``Q in O(d_S)`` for Dense -> Clos-3 projection.
     - Asymmetric Delta key/value rank allocation, Hankel-cut budget allocation,
       exact pre->post-read lift, and exact ``conj3`` SiLU depthwise conv transplant.
     - Gauge-invariant SwiGLU neuron clustering & reduced-rank merging
       (``A_i = d_i u_i^T``) with certified 11/10-Lipschitz merge error bounds.
     - ViT -> normalized ``BiExpScan2D`` Kronecker least-squares projection +
       optimal rank-``S`` summary relay with Eckart-Young lower bounds.
  3. Certificate evaluator (``certify_transport_v70``) and O6 primal-dual local
     healing diagnostics (``certify_o6_primal_dual_healing``) verifying
     ``atg_master_transport_logit_certificate`` (Top-1, CE, TV, bidirectional
     Hoeffding ``KL <= D^2 / 8``).
  4. ``--self-test`` executing Stage 0 (FP64 algebraic witnesses & sharp lower bounds)
     and Stage 1 (128 -> 64 planted hybrid teacher zero-shot compilation comparing
     weight-only PCA, S2 PCA, and full S2 ATG transport).
"""

from __future__ import annotations

import argparse
import contextlib
import decimal
import gc
import importlib
import math
import weakref
import struct
import sys
import threading
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. Numeric Helpers & Exact Lean-Synced Primitives
# =============================================================================


def _validate_finite(tensor: torch.Tensor, name: str) -> None:
    """Fail closed if a tensor contains NaN or Inf values."""
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains non-finite values")


def _validate_finite_scalar(
    val: Union[int, float],
    name: str,
    *,
    min_val: Optional[float] = None,
    strict_min: bool = False,
    max_val: Optional[float] = None,
    strict_max: bool = False,
) -> float:
    """Validate that a scalar is finite (not bool) and lies within optional bounds."""
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a real number, got bool")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if (f <= min_val) if strict_min else (f < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {f}")
    if max_val is not None:
        if (f >= max_val) if strict_max else (f > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_val}, got {f}")
    return f


def _validate_int_scalar(
    val: int,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    """Validate that a parameter is an integer (not bool) within optional bounds."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def _nan_safe_max(a: float, b: float) -> float:
    """Fail-closed maximum: any NaN produces +inf."""
    if math.isnan(a) or math.isnan(b):
        return float("inf")
    return a if a >= b else b


def _dtype_unit_roundoff(dtype: torch.dtype) -> float:
    """Exact IEEE/BF16 unit roundoff u = eps / 2."""
    return 0.5 * float(torch.finfo(dtype).eps)


def _dtype_tiny(dtype: torch.dtype) -> float:
    """Smallest positive normal number of dtype."""
    return float(torch.finfo(dtype).tiny)


def _gamma_dtype(n: int, dtype: torch.dtype) -> float:
    """Higham rounding factor gamma_n = n*u / (1 - n*u); fails closed to +inf if n*u >= 0.5."""
    u = _dtype_unit_roundoff(dtype)
    nu = float(max(0, int(n))) * u
    if (not math.isfinite(nu)) or nu >= 0.5:
        return float("inf")
    return nu / (1.0 - nu)


def _has_ieee_subnormal_or_nonfinite(tensor: torch.Tensor) -> bool:
    """Flush-independent integer bit-view check for IEEE-754 subnormals, Inf, or NaN.

    Inspects raw bit patterns with ZERO floating-point instructions so stored subnormals
    (e.g. ``2^-127`` in FP32/BF16 or ``2^-1023`` in FP64) are detected even when
    ``torch.set_flush_denormal(True)`` is active.
    """
    if tensor.numel() == 0:
        return False
    dt = tensor.dtype
    t = tensor.detach().contiguous()
    if dt == torch.float64:
        bits = t.view(torch.int64)
        exp = (bits >> 52) & 0x7FF
        mant = bits & 0xFFFFFFFFFFFFF
        return bool((((exp == 0) & (mant != 0)) | (exp == 0x7FF)).any().item())
    if dt == torch.float32:
        bits = t.view(torch.int32)
        exp = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        return bool((((exp == 0) & (mant != 0)) | (exp == 0xFF)).any().item())
    if dt == torch.bfloat16:
        bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (bits >> 7) & 0xFF
        mant = bits & 0x7F
        return bool((((exp == 0) & (mant != 0)) | (exp == 0xFF)).any().item())
    if dt == torch.float16:
        bits = t.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (bits >> 10) & 0x1F
        mant = bits & 0x3FF
        return bool((((exp == 0) & (mant != 0)) | (exp == 0x1F)).any().item())
    return not bool(torch.isfinite(t).all().item())


def _scalar_is_ieee_subnormal_or_nonfinite(val: Any) -> bool:
    """Flush-independent raw-bit check for IEEE-754 subnormal, Inf, or NaN scalars (Python/NumPy/Tensor)."""
    if isinstance(val, bool):
        return True
    if isinstance(val, torch.Tensor):
        if val.numel() != 1:
            return True
        return _has_ieee_subnormal_or_nonfinite(val)
    if isinstance(val, np.ndarray):
        if val.size != 1:
            return True
        dt = val.dtype
        if dt == np.float64:
            bits = int(np.ascontiguousarray(val).view(np.uint64).reshape(-1)[0])
            exp = (bits >> 52) & 0x7FF
            mant = bits & 0xFFFFFFFFFFFFF
            return ((exp == 0) and (mant != 0)) or (exp == 0x7FF)
        if dt == np.float32:
            bits = int(np.ascontiguousarray(val).view(np.uint32).reshape(-1)[0])
            exp = (bits >> 23) & 0xFF
            mant = bits & 0x7FFFFF
            return ((exp == 0) and (mant != 0)) or (exp == 0xFF)
        if dt == np.float16:
            bits = int(np.ascontiguousarray(val).view(np.uint16).reshape(-1)[0])
            exp = (bits >> 10) & 0x1F
            mant = bits & 0x3FF
            return ((exp == 0) and (mant != 0)) or (exp == 0x1F)
        if np.issubdtype(dt, np.integer):
            return False
        return True
    if isinstance(val, np.floating):
        return _scalar_is_ieee_subnormal_or_nonfinite(np.asarray(val))
    if isinstance(val, (int, np.integer)):
        return False
    if isinstance(val, float):
        bits = struct.unpack("!Q", struct.pack("!d", val))[0]
        exp = (bits >> 52) & 0x7FF
        mant = bits & 0xFFFFFFFFFFFFF
        return ((exp == 0) and (mant != 0)) or (exp == 0x7FF)
    return True


CERT_PROJ_ENVELOPE_LO: float = 1.0e-70
CERT_PROJ_ENVELOPE_HI: float = 1.0e70


def _outside_safe_normal_envelope(
    tensor: torch.Tensor,
    *,
    lo: float = 1.0e-100,
    hi: float = 1.0e100,
) -> bool:
    """Return True if any entry is non-finite or any nonzero entry falls outside ``[lo, hi]``."""
    if tensor.numel() == 0:
        return False
    with _no_autocast_ctx():
        t64 = tensor.to(dtype=torch.float64) if tensor.dtype != torch.float64 else tensor
        if not bool(torch.isfinite(t64).all().item()):
            return True
        a = t64.abs()
        nz = a > 0.0
        if not bool(nz.any().item()):
            return False
        return bool((((a < lo) & nz) | (a > hi)).any().item())


def _cert_projection_envelope_invalid(
    uq_raw: torch.Tensor,
    uq64: torch.Tensor,
    lam_f: float,
) -> bool:
    """Shared fail-closed check for projection frame ``uq`` and scalar ``lam_width`` (B1)."""
    return (
        _has_ieee_subnormal_or_nonfinite(uq_raw)
        or _outside_safe_normal_envelope(uq64, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI)
        or (not math.isfinite(lam_f))
        or (lam_f < CERT_PROJ_ENVELOPE_LO)
        or (lam_f > CERT_PROJ_ENVELOPE_HI)
    )


def _no_autocast_ctx() -> contextlib.ExitStack:
    """Disable any active CPU/CUDA autocast so FP64/FP32 certification math is never downcast."""
    stack = contextlib.ExitStack()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        stack.enter_context(torch.amp.autocast("cpu", enabled=False))
        if torch.cuda.is_available():
            stack.enter_context(torch.amp.autocast("cuda", enabled=False))
    return stack


def _safe_vec_norm(
    x: torch.Tensor,
    dim: Union[int, Tuple[int, ...]] = -1,
    keepdim: bool = False,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Overflow- and underflow-safe Euclidean norm (exact in FP64, fast native FP32 when requested)."""
    if x.numel() == 0:
        return torch.linalg.vector_norm(x.to(dtype=dtype) if x.dtype != dtype else x, dim=dim, keepdim=keepdim)
    with _no_autocast_ctx():
        xd = x.to(dtype=dtype) if x.dtype != dtype else x
        amax = xd.abs().amax(dim=dim, keepdim=True)
        safe_scale = torch.where((amax > 0.0) & torch.isfinite(amax), amax, torch.ones_like(amax))
        scaled = xd / safe_scale
        nrm = torch.sqrt((scaled * scaled).sum(dim=dim, keepdim=True)) * amax
        nrm = torch.where(amax == 0.0, torch.zeros_like(nrm), nrm)
        if not keepdim:
            if isinstance(dim, int):
                nrm = nrm.squeeze(dim)
            else:
                for d in sorted((dd % xd.ndim for dd in dim), reverse=True):
                    nrm = nrm.squeeze(d)
        return nrm


def _safe_pair_product(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Scale-safe nonnegative product ``a * b`` immune to intermediate overflow/underflow."""
    with _no_autocast_ctx():
        ad = a.to(dtype=dtype) if a.dtype != dtype else a
        bd = b.to(dtype=dtype) if b.dtype != dtype else b
        fin = torch.isfinite(ad) & torch.isfinite(bd) & (ad >= 0.0) & (bd >= 0.0)
        both_pos = fin & (ad > 0.0) & (bd > 0.0)
        a_s = torch.where(both_pos, ad, torch.ones_like(ad))
        b_s = torch.where(both_pos, bd, torch.ones_like(bd))
        prod = torch.exp(torch.log(a_s) + torch.log(b_s))
        out = torch.where(both_pos, prod, torch.zeros_like(prod))
        return torch.where(fin, out, torch.full_like(out, float("inf")))


def _safe_triple_product(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Scale-safe nonnegative triple product ``a * b * c`` immune to intermediate overflow/underflow."""
    with _no_autocast_ctx():
        a64 = a.to(dtype=torch.float64) if a.dtype != torch.float64 else a
        b64 = b.to(dtype=torch.float64) if b.dtype != torch.float64 else b
        c64 = c.to(dtype=torch.float64) if c.dtype != torch.float64 else c
        fin = (
            torch.isfinite(a64)
            & torch.isfinite(b64)
            & torch.isfinite(c64)
            & (a64 >= 0.0)
            & (b64 >= 0.0)
            & (c64 >= 0.0)
        )
        all_pos = fin & (a64 > 0.0) & (b64 > 0.0) & (c64 > 0.0)
        a_s = torch.where(all_pos, a64, torch.ones_like(a64))
        b_s = torch.where(all_pos, b64, torch.ones_like(b64))
        c_s = torch.where(all_pos, c64, torch.ones_like(c64))
        prod = torch.exp(torch.log(a_s) + torch.log(b_s) + torch.log(c_s))
        out = torch.where(all_pos, prod, torch.zeros_like(prod))
        return torch.where(fin, out, torch.full_like(out, float("inf")))


def _safe_pos_prod_upper_tensor(*tensors: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Vectorized outward-enclosed, overflow/underflow-safe nonnegative FP64 product on ``tensors[0].device``.

    Immune to intermediate overflow/underflow (e.g. ``1e200 * 1e-200 * 1e-200 * 1e200 == 1.0``),
    bounds any positive subnormal underflow strictly from above by ``tiny64`` (never rounding
    positive error bounds down to ``0.0``), and fails closed to ``+inf`` on negative/nonfinite/overflow.
    """
    with _no_autocast_ctx():
        u64_l = _dtype_unit_roundoff(torch.float64)
        tiny64_l = _dtype_tiny(torch.float64)
        ts = [t.to(dtype=torch.float64) if t.dtype != torch.float64 else t for t in tensors]
        shape = torch.broadcast_shapes(*(t.shape for t in ts))
        dev = ts[0].device
        bad = torch.zeros(shape, dtype=torch.bool, device=dev)
        any_zero = torch.zeros(shape, dtype=torch.bool, device=dev)
        log_sum = torch.zeros(shape, dtype=torch.float64, device=dev)
        for t in ts:
            tb = t.expand(shape)
            bad |= (~torch.isfinite(tb)) | (tb < 0.0)
            is_z = tb == 0.0
            any_zero |= is_z
            safe_t = torch.where((~is_z) & (~bad), tb, torch.ones_like(tb))
            log_sum = log_sum + torch.log(safe_t)
        margin = 1.0 + float(16 * (len(ts) + 2)) * u64_l
        pos_mask = (~bad) & (~any_zero)
        overflow = pos_mask & (log_sum > 709.0)
        underflow = pos_mask & (log_sum < -708.0)
        safe_log = torch.where(pos_mask & (~overflow) & (~underflow), log_sum, torch.zeros_like(log_sum))
        prod = torch.exp(safe_log) * margin
        prod = torch.where(underflow, torch.full_like(prod, tiny64_l), prod)
        prod = torch.where(any_zero & (~bad), torch.zeros_like(prod), prod)
        prod = torch.where(bad | overflow, torch.full_like(prod, float("inf")), prod)
        has_inf = bool((bad | overflow | (~torch.isfinite(prod))).any().item())
        return prod, has_inf


def _safe_pos_prod_upper_scalar(*vals: float) -> float:
    """Outward-enclosed, overflow/underflow-safe nonnegative scalar product via exact frexp/ldexp.

    Never materializes intermediate products (so ``1e-200 * 1e-200 * 1e200`` stays ``1e-200``),
    fails closed to ``+inf`` on any negative/nonfinite input or FP64 overflow, and bounds any
    positive subnormal underflow strictly from above by ``tiny64`` (never rounding positive
    error terms down to ``0.0``).
    """
    for v in vals:
        if _scalar_is_ieee_subnormal_or_nonfinite(v):
            return float("inf")
        vf = float(v)
        if (not math.isfinite(vf)) or vf < 0.0:
            return float("inf")
    for v in vals:
        if float(v) == 0.0:
            return 0.0
    if not vals:
        return 1.0
    m = 1.0
    e = 0
    for v in vals:
        mv, ev = math.frexp(v)
        m, de = math.frexp(m * mv)
        e += ev + de
    u64 = _dtype_unit_roundoff(torch.float64)
    m, de = math.frexp(m * (1.0 + 4.0 * float(len(vals) + 1) * u64))
    e += de
    if e > 1024:
        return float("inf")
    if e < -1021:
        return _dtype_tiny(torch.float64)
    try:
        out = math.ldexp(m, e)
    except OverflowError:
        return float("inf")
    return out if math.isfinite(out) else float("inf")


def _checked_copy_(dst: torch.Tensor, src: torch.Tensor, name: str) -> None:
    """Transactionally verify exact shape, source finiteness, and post-cast finiteness before copying.

    Uses ``copy=True`` so aliased views (e.g., transposes or slices of ``dst``) never suffer
    in-place overlap corruption.
    """
    if tuple(src.shape) != tuple(dst.shape):
        raise ValueError(
            f"{name} shape mismatch: source {tuple(src.shape)} != destination {tuple(dst.shape)}"
        )
    _validate_finite(src, f"{name} (source)")
    casted = src.detach().to(device=dst.device, dtype=dst.dtype, copy=True)
    if not bool(torch.isfinite(casted).all().item()):
        raise ValueError(
            f"{name} overflows or becomes non-finite after cast to {dst.dtype}"
        )
    with torch.no_grad():
        dst.copy_(casted)


def _validate_orthonormal_frame(
    mat: torch.Tensor,
    expected_shape: Tuple[int, int],
    name: str,
    *,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Validate 2D exact shape, finiteness, and column orthonormality ``||M^T M - I||_F <= tol``."""
    m64 = _to_f64(mat)
    if m64.ndim != 2 or tuple(m64.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(m64.shape)}")
    _validate_finite(m64, name)
    k = expected_shape[1]
    eye = torch.eye(k, dtype=torch.float64, device=m64.device)
    orth_err = float(torch.linalg.norm(m64.transpose(0, 1) @ m64 - eye).item())
    if (not math.isfinite(orth_err)) or orth_err > tol:
        raise ValueError(
            f"{name} violates column orthonormality: ||M^T M - I||_F = {orth_err:.3e} > {tol:.3e}"
        )
    return m64


def _to_f64(tensor: torch.Tensor) -> torch.Tensor:
    """Return a detached float64 copy for high-precision algebraic routines."""
    return tensor.detach().to(dtype=torch.float64)


def _resolve_compute_device(
    compute_device: Optional[Union[torch.device, str]],
    fallback_device: torch.device,
) -> torch.device:
    """Resolve optional compiler compute_device ('auto'/None -> fallback_device)."""
    if compute_device is None:
        return fallback_device
    if isinstance(compute_device, str):
        s = compute_device.strip().lower()
        if s in ("", "auto"):
            return fallback_device
        dev = torch.device(s)
    elif isinstance(compute_device, torch.device):
        dev = compute_device
    else:
        raise ValueError(f"Unsupported compute_device: {compute_device!r}")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"Requested compute_device={compute_device!r} but CUDA is not available")
    return dev


def _resolve_solver_dtype(
    solver_dtype: Optional[Union[torch.dtype, str]],
    compute_device: torch.device,
) -> torch.dtype:
    """Resolve optional solver_dtype ('auto'/None -> float32 on CUDA, float64 on CPU)."""
    if solver_dtype is None:
        return torch.float32 if compute_device.type == "cuda" else torch.float64
    if isinstance(solver_dtype, str):
        s = solver_dtype.strip().lower()
        if s in ("", "auto"):
            return torch.float32 if compute_device.type == "cuda" else torch.float64
        if s in ("fp32", "float32", "f32", "torch.float32"):
            return torch.float32
        if s in ("fp64", "float64", "f64", "torch.float64"):
            return torch.float64
        raise ValueError(f"Unsupported solver_dtype: {solver_dtype!r} (expected auto, fp32, or fp64)")
    if solver_dtype in (torch.float32, torch.float64):
        return solver_dtype
    raise ValueError(f"Unsupported solver_dtype: {solver_dtype!r} (expected torch.float32 or torch.float64)")


def _to_solver(
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return detached tensor on target solver dtype & device."""
    t = tensor.detach()
    if device is not None and t.device != device:
        return t.to(device=device, dtype=dtype)
    if t.dtype != dtype:
        return t.to(dtype=dtype)
    return t


def _op_norm(mat: torch.Tensor, *, dtype: torch.dtype = torch.float64) -> float:
    """Overflow- and underflow-safe Euclidean spectral norm (0.0 on empty)."""
    if mat.numel() == 0:
        return 0.0
    with _no_autocast_ctx():
        md = _to_solver(mat, dtype=dtype)
        _validate_finite(md, "op_norm_input")
        amax = float(md.abs().max().item())
        if amax == 0.0:
            return 0.0
        return float(torch.linalg.svdvals(md / amax)[0].item()) * amax


def _nuclear_norm(mat: torch.Tensor) -> float:
    """Overflow- and underflow-safe exact nuclear norm (sum of singular values)."""
    if mat.numel() == 0:
        return 0.0
    with _no_autocast_ctx():
        m64 = _to_f64(mat)
        _validate_finite(m64, "nuclear_norm_input")
        amax = float(m64.abs().max().item())
        if amax == 0.0:
            return 0.0
        return float(torch.linalg.svdvals(m64 / amax).sum().item()) * amax


def _spd_sqrt_and_inv_sqrt(
    mat: torch.Tensor,
    ridge: float = 1e-8,
    *,
    exact: bool = False,
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric SPD matrix square root and inverse square root in ``dtype`` (default float64).

    When ``exact=True`` or ``ridge == 0.0``, operates in exact-contract mode:
    validates strict positive definiteness in FP64 via Cholesky + eigendecomposition
    (with NO ridge and NO eigenvalue floor, failing closed on singular/indefinite matrices
    such as ``[[1, 6], [6, 36]]`` even when ``dtype=torch.float32``).

    When ``ridge > 0.0`` and ``exact=False``, operates in regularized mode:
    adds ``ridge * I`` and floors eigenvalues at ``ridge``.
    Returns ``(M_sqrt, M_inv_sqrt, eigvals_eff, eigvecs)``.
    """
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    with _no_autocast_ctx():
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Expected square 2D matrix, got shape {tuple(mat.shape)}")
        n = mat.shape[0]
        if n == 0:
            empty = torch.empty((0, 0), dtype=dtype, device=mat.device)
            empty1 = torch.empty((0,), dtype=dtype, device=mat.device)
            return empty, empty, empty1, empty
        use_exact = exact or (r_val == 0.0)
        if use_exact:
            # Always validate & decompose exact SPD contracts in FP64 so FP32 rounding never accepts singular matrices (B5!)
            m64 = _to_f64(mat)
            _validate_finite(m64, "spd_input")
            sym64 = 0.5 * (m64 + m64.transpose(0, 1))
            diag64 = torch.diagonal(sym64)
            if bool(torch.equal(sym64, torch.diag(diag64))):
                # Exact diagonal fast path: preserves extreme SPD spectra like diag(1, 1e-100) with zero rounding!
                if not bool((diag64 > 0.0).all().item()):
                    raise ValueError(
                        f"Exact SPD square root requires strictly positive diagonal entries, got min={float(diag64.min().item())!r}"
                    )
                sqrt_vals = torch.sqrt(diag64)
                inv_sqrt_vals = 1.0 / sqrt_vals
                m_sqrt = torch.diag(sqrt_vals)
                m_inv_sqrt = torch.diag(inv_sqrt_vals)
                eigvals, order = torch.sort(diag64)
                eigvecs = torch.eye(n, dtype=torch.float64, device=m64.device)[:, order]
            else:
                _, chol_info = torch.linalg.cholesky_ex(sym64)
                if int(chol_info.item()) != 0:
                    raise ValueError(
                        f"Exact SPD square root requires a strictly positive definite matrix "
                        f"(FP64 Cholesky failed with info={int(chol_info.item())})"
                    )
                eigvals, eigvecs = torch.linalg.eigh(sym64)
                min_ev = float(eigvals[0].item())
                max_ev = float(eigvals[-1].item())
                if (not math.isfinite(min_ev)) or (not math.isfinite(max_ev)) or min_ev <= 0.0:
                    raise ValueError(
                        f"Exact SPD square root requires strictly positive eigenvalues, got min_eig={min_ev!r}"
                    )
                # Guard against spurious FP64 positive eigenvalues on singular matrices (e.g. [[2,6],[6,18]] (+) I_510, B5!)
                res_thr = float(max(n, 1)) * 2.220446049250313e-16 * max(max_ev, 1e-290)
                if min_ev <= res_thr:
                    if n <= 64:
                        # Exact rational Q Sylvester/Gaussian-elimination pivot check on unrounded 0.5*(M + M^T)
                        m_list = m64.detach().cpu().tolist()
                        frac_a: List[List[Fraction]] = [
                            [
                                (Fraction(float(m_list[i][j])) + Fraction(float(m_list[j][i]))) / 2
                                for j in range(n)
                            ]
                            for i in range(n)
                        ]
                        for k_p in range(n):
                            piv = frac_a[k_p][k_p]
                            if piv <= 0:
                                raise ValueError(
                                    f"Exact SPD square root rejected non-PD matrix in exact rational Q "
                                    f"(pivot[{k_p}]={float(piv):.3e}, min_eig_f64={min_ev:.3e})"
                                )
                            for i_r in range(k_p + 1, n):
                                aik = frac_a[i_r][k_p]
                                if aik == 0:
                                    continue
                                fac = aik / piv
                                row_i = frac_a[i_r]
                                row_k = frac_a[k_p]
                                for j_c in range(k_p + 1, n):
                                    row_i[j_c] -= fac * row_k[j_c]
                    else:
                        raise ValueError(
                            f"Exact SPD square root failed closed: min_eig={min_ev:.3e} <= FP64 rank-resolution "
                            f"threshold {res_thr:.3e} (n={n}, max_eig={max_ev:.3e})"
                        )
                sqrt_vals = torch.sqrt(eigvals)
                inv_sqrt_vals = 1.0 / sqrt_vals
                m_sqrt = (eigvecs * sqrt_vals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
                m_inv_sqrt = (eigvecs * inv_sqrt_vals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
            if dtype != torch.float64:
                return (
                    m_sqrt.to(dtype=dtype),
                    m_inv_sqrt.to(dtype=dtype),
                    eigvals.to(dtype=dtype),
                    eigvecs.to(dtype=dtype),
                )
            return m_sqrt, m_inv_sqrt, eigvals, eigvecs

        md = _to_solver(mat, dtype=dtype)
        _validate_finite(md, "spd_input")
        sym = 0.5 * (md + md.transpose(0, 1))
        sym = sym + r_val * torch.eye(n, dtype=dtype, device=md.device)
        eigvals, eigvecs = torch.linalg.eigh(sym)
        eigvals_eff = torch.clamp(eigvals, min=r_val)
        sqrt_vals = torch.sqrt(eigvals_eff)
        inv_sqrt_vals = 1.0 / sqrt_vals
        m_sqrt = (eigvecs * sqrt_vals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
        m_inv_sqrt = (eigvecs * inv_sqrt_vals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
        return m_sqrt, m_inv_sqrt, eigvals_eff, eigvecs


def choose_clos_ab(dim: int) -> Tuple[int, int]:
    """Choose ``(a, b)`` with ``a * b == dim`` and largest divisor ``a <= isqrt(dim)``."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    root = math.isqrt(dim)
    for a in range(root, 0, -1):
        if dim % a == 0:
            return a, dim // a
    return 1, dim


def clos_dense(
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
) -> torch.Tensor:
    """Materialize three-factor Clos-Monarch matrix matching Lean ``closDense``.

    Args:
        b1: ``[b, a_mid, a_in]`` input block matrices.
        b2: ``[a_mid, b, b]`` middle routing diagonals per slice.
        b3: ``[b, a_out, a_mid]`` output block matrices.

    Returns:
        Dense matrix ``[b * a_out, b * a_in]`` whose ``(i, j)`` block equals
        ``b3[i] @ diag(b2[:, i, j]) @ b1[j]``.
    """
    if b1.ndim != 3 or b2.ndim != 3 or b3.ndim != 3:
        raise ValueError(
            f"Expected 3D factors (b1, b2, b3), got shapes "
            f"{tuple(b1.shape)}, {tuple(b2.shape)}, {tuple(b3.shape)}"
        )
    b, a_mid, a_in = b1.shape
    a_mid2, b_out, b_in = b2.shape
    b3_b, a_out, a_mid3 = b3.shape
    if not (b == b_out == b_in == b3_b and a_mid == a_mid2 == a_mid3):
        raise ValueError(
            f"Incompatible Clos-3 shapes: b1={tuple(b1.shape)}, "
            f"b2={tuple(b2.shape)}, b3={tuple(b3.shape)}"
        )
    blocks = torch.einsum("ips,sij,jsq->ipjq", b3, b2, b1)
    return blocks.reshape(b * a_out, b * a_in)


def rms_norm_exact(
    x: torch.Tensor,
    eps: float = 1e-6,
    gain: Optional[torch.Tensor] = None,
    *,
    unit_offset: bool = False,
) -> torch.Tensor:
    """Overflow- and underflow-safe RMSNorm matching Lean ``rmsNorm`` / ``rmsNormGain`` and ``rms_norm_v70``.

    Preserves full FP64 precision when ``x.dtype == torch.float64``, promotes lower
    precision inputs (FP16/BF16) to FP32, disables active autocast, and rescales each
    row by ``s = max(row_max, sqrt(eps))`` so neither extreme large rows (``1e20`` in FP32,
    ``1e200`` in FP64) nor tiny rows (``2^-650`` in FP64) overflow or underflow.
    """
    eps_val = _validate_finite_scalar(eps, "eps", min_val=0.0, strict_min=True)
    if x.numel() == 0:
        return x.clone()
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with _no_autocast_ctx():
        xw = x.to(dtype=work_dtype)
        row_max = xw.detach().abs().amax(dim=-1, keepdim=True)
        sqrt_eps = math.sqrt(eps_val)
        sqrt_eps_t = torch.full_like(row_max, sqrt_eps)
        raw_scale = torch.maximum(row_max, sqrt_eps_t)
        scale = torch.where((raw_scale > 0.0) & torch.isfinite(raw_scale), raw_scale, torch.ones_like(raw_scale))
        x_scaled = xw / scale
        eps_ratio = sqrt_eps_t / scale
        eps_scaled = eps_ratio * eps_ratio
        msq = (x_scaled * x_scaled).mean(dim=-1, keepdim=True)
        out = x_scaled * torch.rsqrt(msq + eps_scaled)
        if gain is not None:
            g_w = gain.to(device=x.device, dtype=work_dtype)
            eff_gain = (1.0 + g_w) if unit_offset else g_w
            out = out * eff_gain
        return out.to(dtype=orig_dtype)


def silu_exact(x: torch.Tensor) -> torch.Tensor:
    """Exact SiLU ``x / (1 + exp(-x))`` matching Lean ``siluAct``."""
    return x * torch.sigmoid(x)


def conj3_silu_exact(z: torch.Tensor) -> torch.Tensor:
    """Exact ``conj3 tanh 1 0 (z/2) (z/2) 0 = (z/2) * (1 + tanh(z/2))``."""
    half = 0.5 * z
    return half * (1.0 + torch.tanh(half))


def delta_step_exact(
    a: torch.Tensor,
    beta: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s_prev: torch.Tensor,
) -> torch.Tensor:
    """Single-step Delta update ``S^+ = a * S (I - beta k k^T) + beta v k^T``."""
    sk = torch.matmul(s_prev, k.unsqueeze(-1)).squeeze(-1)
    outer_sk = sk.unsqueeze(-1) * k.unsqueeze(-2)
    outer_vk = v.unsqueeze(-1) * k.unsqueeze(-2)
    a_exp = a.unsqueeze(-1).unsqueeze(-1) if a.ndim < s_prev.ndim else a
    b_exp = beta.unsqueeze(-1).unsqueeze(-1) if beta.ndim < s_prev.ndim else beta
    return a_exp * (s_prev - b_exp * outer_sk) + b_exp * outer_vk


def delta_post_read_from_pre_read_exact(
    a: torch.Tensor,
    beta: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    s_pre: torch.Tensor,
) -> torch.Tensor:
    """Exact Lean ``delta_postRead_from_preRead`` identity.

    Computes ``S^+ q = a (S q) + beta (v - a (S k)) <k, q>`` without forming ``S^+``.
    """
    sq = torch.matmul(s_pre, q.unsqueeze(-1)).squeeze(-1)
    sk = torch.matmul(s_pre, k.unsqueeze(-1)).squeeze(-1)
    kq = (k * q).sum(dim=-1, keepdim=True)
    a_exp = a.unsqueeze(-1) if a.ndim < sq.ndim else a
    b_exp = beta.unsqueeze(-1) if beta.ndim < sq.ndim else beta
    return a_exp * sq + b_exp * (v - a_exp * sk) * kq


def transplant_silu_conv4_to_conj3(
    w_teacher: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Exact Lean ``segConjConv4_silu_exact`` transplant: ``w_a = w_b = w_T / 2, w_c = 0``."""
    _validate_finite(w_teacher, "conv_w_teacher")
    half = 0.5 * w_teacher.clone()
    zeros = torch.zeros_like(w_teacher)
    return half, half.clone(), zeros, 1.0, 0.0


def _import_macroblock_module() -> Any:
    """Import sibling ``chord_v70_macroblock`` cleanly without triggering -Werror ImportWarning."""
    if __package__:
        return importlib.import_module(f"{__package__}.chord_v70_macroblock")
    if "chord_v70_macroblock" in sys.modules:
        return sys.modules["chord_v70_macroblock"]
    here = str(Path(__file__).resolve().parent)
    added = False
    if here not in sys.path:
        sys.path.insert(0, here)
        added = True
    try:
        return importlib.import_module("chord_v70_macroblock")
    finally:
        if added and here in sys.path:
            sys.path.remove(here)


_V70_MEGAKERNEL_MOD: Any = False  # sentinel: False = not yet attempted, None = unavailable
_SOLVER_STATS_TLS = threading.local()


def _bump_solver_stat(key: str, delta: int = 1) -> None:
    """Increment active thread-local compiler telemetry counter (zero global retention, A3)."""
    stats = getattr(_SOLVER_STATS_TLS, "stats", None)
    if stats is not None:
        stats[key] = int(stats.get(key, 0)) + int(delta)


@contextlib.contextmanager
def _solver_stats_ctx() -> Any:
    """Thread-local context capturing observed Family A megakernel dispatches & FP64 fallback counts."""
    prev = getattr(_SOLVER_STATS_TLS, "stats", None)
    cur: Dict[str, int] = {"megakernel_dispatches": 0, "fp64_fallback_count": 0}
    _SOLVER_STATS_TLS.stats = cur
    try:
        yield cur
    finally:
        _SOLVER_STATS_TLS.stats = prev


def _try_import_v70_megakernel(use_megakernel: bool, device: torch.device) -> Any:
    """Return sibling ``cuda_v70_megakernel`` module when CUDA + ``use_megakernel`` are active, else ``None``."""
    global _V70_MEGAKERNEL_MOD
    if (not use_megakernel) or device.type != "cuda":
        return None
    if _V70_MEGAKERNEL_MOD is False:
        try:
            if __package__:
                mod = importlib.import_module(f"{__package__}.cuda_v70_megakernel")
            elif "cuda_v70_megakernel" in sys.modules:
                mod = sys.modules["cuda_v70_megakernel"]
            else:
                here = str(Path(__file__).resolve().parent)
                added = False
                if here not in sys.path:
                    sys.path.insert(0, here)
                    added = True
                try:
                    mod = importlib.import_module("cuda_v70_megakernel")
                finally:
                    if added and here in sys.path:
                        sys.path.remove(here)
            _V70_MEGAKERNEL_MOD = mod
        except ImportError:
            _V70_MEGAKERNEL_MOD = None
    mod = _V70_MEGAKERNEL_MOD
    if mod is None:
        return None
    avail_fn = getattr(mod, "megakernel_available", None) or getattr(mod, "is_v70_cuda_megakernel_available", None)
    if callable(avail_fn) and not bool(avail_fn()):
        return None
    return mod


# =============================================================================
# 1. Exact Gauge Absorption, Width Scaling & Doubly-Weighted SVD
# =============================================================================


def resolve_rmsnorm_gain(
    gain: Optional[torch.Tensor],
    dim: int,
    *,
    unit_offset: bool = True,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Resolve effective RMSNorm diagonal gain (handling Qwen ``1 + w``)."""
    if gain is None:
        return torch.ones(dim, dtype=dtype, device=device)
    g = gain.detach().to(dtype=dtype, device=device)
    _validate_finite(g, "rmsnorm_gain")
    return (1.0 + g) if unit_offset else g


def absorb_rmsnorm_gain(
    weight: torch.Tensor,
    norm_gain: Optional[torch.Tensor],
    *,
    unit_offset: bool = True,
) -> torch.Tensor:
    """Absorb input RMSNorm diagonal gain into right-hand side of ``weight``."""
    w64 = _to_f64(weight)
    _validate_finite(w64, "weight")
    if norm_gain is None:
        return w64
    eff = resolve_rmsnorm_gain(
        norm_gain, w64.shape[-1], unit_offset=unit_offset, dtype=torch.float64, device=w64.device
    )
    return w64 * eff.unsqueeze(0)


def retained_width_lambda(
    d_s: int,
    eps_s: float,
    d_t: int,
    eps_t: float,
) -> float:
    """Exact Lean ``rmsNorm_retained_width_transport`` residual scaling factor.

    ``lambda = sqrt((d_S * eps_S) / (d_T * eps_T))``.
    """
    ds_i = _validate_int_scalar(d_s, "d_s", min_val=1)
    dt_i = _validate_int_scalar(d_t, "d_t", min_val=1)
    es_f = _validate_finite_scalar(eps_s, "eps_s", min_val=0.0, strict_min=True)
    et_f = _validate_finite_scalar(eps_t, "eps_t", min_val=0.0, strict_min=True)
    return math.sqrt((float(ds_i) * es_f) / (float(dt_i) * et_f))


def project_branch_retained_width(
    w_in: torch.Tensor,
    w_out: torch.Tensor,
    norm_gain: Optional[torch.Tensor],
    uq: torch.Tensor,
    *,
    d_t: int,
    eps_t: float,
    d_s: int,
    eps_s: float,
    unit_offset: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Exact Lean ``rmsNorm_retained_branch_transport`` projection for ``B f(A Gamma N_T(x))``.

    Returns ``(A_S, B_S, lam)`` where:
      - ``A_S = sqrt(d_T / d_S) * A * diag(gamma) * UQ``
      - ``B_S = lam * (UQ)^T * B``
    """
    lam = retained_width_lambda(d_s, eps_s, d_t, eps_t)
    scale_in = math.sqrt(float(d_t) / float(d_s))
    a_abs = absorb_rmsnorm_gain(w_in, norm_gain, unit_offset=unit_offset)
    uq64 = _to_f64(uq)
    b64 = _to_f64(w_out)
    a_s = scale_in * (a_abs @ uq64)
    b_s = lam * (uq64.transpose(0, 1) @ b64)
    return a_s, b_s, lam


def doubly_weighted_svd_opt(
    w: torch.Tensor,
    g_left: Optional[torch.Tensor],
    sigma_right: Optional[torch.Tensor],
    rank: int,
    *,
    ridge: float = 0.0,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
) -> Tuple[torch.Tensor, float, float]:
    """Exact Lean ``downstream_doublyWeighted_opt_cert`` rank-``r`` approximation.

    Minimizes ``||G_left^{1/2} (W - C) Sigma_right^{1/2}||`` over ``rank(C) <= r``.

    With default ``ridge=0.0`` (exact contract), computes exact SPD square roots
    without ridge or eigenvalue flooring (failing closed if ``G_left`` or
    ``Sigma_right`` is not strictly positive definite). Pass ``ridge > 0.0`` for
    explicitly regularized PSD metrics ``G + ridge*I`` / ``Sigma + ridge*I``.

    Returns:
        ``(C_star, sigma_next, tail_frob_sq)`` where ``sigma_next`` equals the
        certified weighted spectral residual ``sigma_{r+1}(G^{1/2} W Sigma^{1/2})``
        in the effective metric.
    """
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    rank_i = _validate_int_scalar(rank, "rank", min_val=0)
    orig_dev = w.device
    work_dev = _resolve_compute_device(compute_device, orig_dev)
    work_dt = (
        torch.float64
        if (solver_dtype is None and compute_device is None)
        else _resolve_solver_dtype(solver_dtype, work_dev)
    )
    with _no_autocast_ctx():
        wd = _to_solver(w, dtype=work_dt, device=work_dev)
        _validate_finite(wd, "w")
        if wd.ndim != 2:
            raise ValueError(f"Expected 2D matrix w, got shape {tuple(wd.shape)}")
        m, n = wd.shape
        r = min(rank_i, m, n)
        use_exact = r_val == 0.0
        # Always build FP64 reference metric square roots when exact or FP32 (validates SPD + verifies inverse whitening, B5!)
        w64_ref = _to_f64(w).to(device=work_dev)
        _validate_finite(w64_ref, "w")
        if g_left is not None:
            g_in_dev = g_left.detach().to(device=work_dev)
            if tuple(g_in_dev.shape) != (m, m):
                raise ValueError(f"g_left shape {tuple(g_in_dev.shape)} != ({m}, {m})")
            if work_dt == torch.float64 or use_exact:
                g_sqrt_64, g_inv_64, _, _ = _spd_sqrt_and_inv_sqrt(g_in_dev, ridge=r_val, exact=use_exact, dtype=torch.float64)
                g_sqrt = g_sqrt_64.to(dtype=work_dt)
                g_inv = g_inv_64.to(dtype=work_dt)
            else:
                g_sqrt, g_inv, _, _ = _spd_sqrt_and_inv_sqrt(g_in_dev, ridge=r_val, exact=False, dtype=work_dt)
                g_sqrt_64 = g_sqrt.to(dtype=torch.float64)
                g_inv_64 = None
        else:
            g_sqrt_64 = torch.eye(m, dtype=torch.float64, device=work_dev)
            g_inv_64 = g_sqrt_64
            g_sqrt = torch.eye(m, dtype=work_dt, device=work_dev)
            g_inv = g_sqrt

        if sigma_right is not None:
            s_in_dev = sigma_right.detach().to(device=work_dev)
            if tuple(s_in_dev.shape) != (n, n):
                raise ValueError(f"sigma_right shape {tuple(s_in_dev.shape)} != ({n}, {n})")
            if work_dt == torch.float64 or use_exact:
                s_sqrt_64, s_inv_64, _, _ = _spd_sqrt_and_inv_sqrt(s_in_dev, ridge=r_val, exact=use_exact, dtype=torch.float64)
                s_sqrt = s_sqrt_64.to(dtype=work_dt)
                s_inv = s_inv_64.to(dtype=work_dt)
            else:
                s_sqrt, s_inv, _, _ = _spd_sqrt_and_inv_sqrt(s_in_dev, ridge=r_val, exact=False, dtype=work_dt)
                s_sqrt_64 = s_sqrt.to(dtype=torch.float64)
                s_inv_64 = None
        else:
            s_sqrt_64 = torch.eye(n, dtype=torch.float64, device=work_dev)
            s_inv_64 = s_sqrt_64
            s_sqrt = torch.eye(n, dtype=work_dt, device=work_dev)
            s_inv = s_sqrt

        def _check_weighted_res_f64(
            c_cand: torch.Tensor,
            sig_rep: float,
            frob_rep: float,
            s_max_v: float,
            tot_frob_v: float,
            gsq_chk: torch.Tensor,
            ssq_chk: torch.Tensor,
        ) -> Tuple[bool, float, float]:
            c64 = c_cand.to(dtype=torch.float64)
            if not bool(torch.isfinite(c64).all().item()):
                return False, float("inf"), float("inf")
            res_w = gsq_chk @ (w64_ref - c64) @ ssq_chk
            if not bool(torch.isfinite(res_w).all().item()):
                return False, float("inf"), float("inf")
            act_op = _op_norm(res_w, dtype=torch.float64)
            act_frob = float((res_w * res_w).sum(dtype=torch.float64).item())
            op_lim = (1.01 * sig_rep + 1e-12) if sig_rep > 0.0 else (1e-5 * s_max_v + 1e-12)
            frob_lim = (1.02 * frob_rep + 1e-24) if frob_rep > 0.0 else (1e-10 * tot_frob_v + 1e-24)
            ok = math.isfinite(act_op) and math.isfinite(act_frob) and (act_op <= op_lim) and (act_frob <= frob_lim)
            return ok, act_op, act_frob

        out_dt = torch.float64 if solver_dtype is None else work_dt
        need_f64_escalation = False
        c_star: Optional[torch.Tensor] = None
        sigma_next = 0.0
        tail_frob_sq = 0.0
        s_max_v = 0.0
        tot_frob_v = 0.0

        if (
            work_dt == torch.float32
            and (
                (not bool(torch.isfinite(g_sqrt).all().item()))
                or (not bool(torch.isfinite(g_inv).all().item()))
                or (not bool(torch.isfinite(s_sqrt).all().item()))
                or (not bool(torch.isfinite(s_inv).all().item()))
            )
        ):
            need_f64_escalation = True
        else:
            w_tilde = g_sqrt @ wd @ s_sqrt
            if work_dt == torch.float32 and not bool(torch.isfinite(w_tilde).all().item()):
                need_f64_escalation = True
            else:
                try:
                    u_svd, s_vals, vh_svd = torch.linalg.svd(w_tilde, full_matrices=False)
                except RuntimeError:
                    if work_dt == torch.float32:
                        need_f64_escalation = True
                        u_svd = s_vals = vh_svd = None
                    else:
                        raise
                if not need_f64_escalation:
                    assert u_svd is not None and s_vals is not None and vh_svd is not None
                    if r == 0:
                        c_tilde = torch.zeros_like(w_tilde)
                    else:
                        c_tilde = (u_svd[:, :r] * s_vals[:r].unsqueeze(0)) @ vh_svd[:r, :]
                    c_star = g_inv @ c_tilde @ s_inv
                    sigma_next = float(s_vals[r].item()) if r < s_vals.numel() else 0.0
                    tail_frob_sq = float((s_vals[r:].double() ** 2).sum().item()) if r < s_vals.numel() else 0.0
                    s_max_v = float(s_vals[0].item()) if s_vals.numel() > 0 else 0.0
                    tot_frob_v = float((s_vals.double() ** 2).sum().item()) if s_vals.numel() > 0 else 0.0

        if work_dt == torch.float32:
            # Verify reconstructed inverse-whitened error in FP64 against true FP64 metric square roots (B5!)
            if g_inv_64 is None and g_left is not None:
                g_sqrt_64, g_inv_64, _, _ = _spd_sqrt_and_inv_sqrt(
                    g_left.detach().to(device=work_dev), ridge=r_val, exact=False, dtype=torch.float64
                )
            if s_inv_64 is None and sigma_right is not None:
                s_sqrt_64, s_inv_64, _, _ = _spd_sqrt_and_inv_sqrt(
                    sigma_right.detach().to(device=work_dev), ridge=r_val, exact=False, dtype=torch.float64
                )
            if not need_f64_escalation:
                assert c_star is not None
                res_ok, _, _ = _check_weighted_res_f64(
                    c_star, sigma_next, tail_frob_sq, s_max_v, tot_frob_v, g_sqrt_64, s_sqrt_64
                )
                need_f64_escalation = not res_ok
            if need_f64_escalation:
                # Escalate inaccurate or overflowing FP32 inverse whitening to exact FP64 on the same device!
                _bump_solver_stat("fp64_fallback_count")
                assert g_inv_64 is not None and s_inv_64 is not None
                w_tilde_64 = g_sqrt_64 @ w64_ref @ s_sqrt_64
                u64_s, s64_v, vh64_s = torch.linalg.svd(w_tilde_64, full_matrices=False)
                if r == 0:
                    c_tilde_64 = torch.zeros_like(w_tilde_64)
                else:
                    c_tilde_64 = (u64_s[:, :r] * s64_v[:r].unsqueeze(0)) @ vh64_s[:r, :]
                c_star_64 = g_inv_64 @ c_tilde_64 @ s_inv_64
                sigma_next_64 = float(s64_v[r].item()) if r < s64_v.numel() else 0.0
                tail_frob_64 = float((s64_v[r:] ** 2).sum().item()) if r < s64_v.numel() else 0.0
                s_max_64 = float(s64_v[0].item()) if s64_v.numel() > 0 else 0.0
                tot_frob_64 = float((s64_v ** 2).sum().item()) if s64_v.numel() > 0 else 0.0
                c_cast = c_star_64.to(dtype=out_dt)
                cast_ok, _, _ = _check_weighted_res_f64(
                    c_cast, sigma_next_64, tail_frob_64, s_max_64, tot_frob_64, g_sqrt_64, s_sqrt_64
                )
                if cast_ok:
                    return c_cast.to(device=orig_dev), sigma_next_64, tail_frob_64
                # Keep FP64 when casting c_star to FP32 breaks the weighted residual bound!
                return c_star_64.to(device=orig_dev, dtype=torch.float64), sigma_next_64, tail_frob_64

        assert c_star is not None
        return c_star.to(device=orig_dev, dtype=out_dt), sigma_next, tail_frob_sq


# =============================================================================
# 2. Dense -> Clos-3 Projection & Clos-Aligned Orthogonal Gauge Rotation
# =============================================================================


def _balance_clos3_factors(
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    *,
    max_norm: Optional[float] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact gauge-preserving normalization of Clos-3 factors + batched spectral cap."""
    b1_out = b1.clone()
    b2_out = b2.clone()
    b3_out = b3.clone()
    # Normalize each column of B3[i] and each row of B1[j], absorbing scales into B2.
    # b3: [b, a_out, a_mid] -> column norms over a_out: [b, a_mid]
    c3 = torch.linalg.vector_norm(b3_out, dim=1)
    # b1: [b, a_mid, a_in] -> row norms over a_in: [b, a_mid]
    r1 = torch.linalg.vector_norm(b1_out, dim=2)
    c3_safe = torch.where(c3 > eps, c3, torch.ones_like(c3))
    r1_safe = torch.where(r1 > eps, r1, torch.ones_like(r1))
    b3_out = b3_out / c3_safe.unsqueeze(1)
    b1_out = b1_out / r1_safe.unsqueeze(2)
    # b2[s, i, j] *= c3_safe[i, s] * r1_safe[j, s]
    b2_out = b2_out * c3_safe.transpose(0, 1).unsqueeze(2) * r1_safe.transpose(0, 1).unsqueeze(1)

    if max_norm is not None and max_norm > 0.0:
        # Batched spectral-norm projection onto ||blk||_2 <= max_norm (avoids per-slice GPU launch overhead!)
        for factor in (b1_out, b2_out, b3_out):
            if factor.numel() == 0:
                continue
            sv_all = torch.linalg.svdvals(factor)
            if sv_all.shape[-1] == 0:
                continue
            over_mask = sv_all[:, 0] > max_norm
            if bool(over_mask.any().item()):
                over_idx = torch.nonzero(over_mask, as_tuple=False).reshape(-1)
                u_s, s_s, vh_s = torch.linalg.svd(factor[over_idx], full_matrices=False)
                s_c = torch.clamp(s_s, max=max_norm)
                factor[over_idx] = (u_s * s_c.unsqueeze(1)) @ vh_s
    return b1_out, b2_out, b3_out


def _solve_spd_cg_checked(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    *,
    x0: Optional[torch.Tensor] = None,
    diag_precond: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
    max_iters: int = 200,
    tol: float = 1e-12,
) -> Tuple[torch.Tensor, bool, float]:
    """Scale-invariant Preconditioned Conjugate Gradient for PSD/SPD systems ``(H + ridge I) x = rhs``.

    Uses exact RHS rescaling, unit-scaled ``matvec`` probes, log-space step sizes ``(alpha, beta)``,
    and scale-safe ``_safe_vec_norm`` residual checks so tiny/huge systems (e.g. ``H=1e-20, rhs=1e-200``)
    never falsely report convergence due to ``r * r`` underflow.
    Returns ``(x, converged, rel_residual)``.
    """
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    with _no_autocast_ctx():
        rhs64 = rhs.to(dtype=torch.float64) if rhs.dtype != torch.float64 else rhs
        if not bool(torch.isfinite(rhs64).all().item()):
            return torch.zeros_like(rhs64), False, float("inf")
        rhs_scale = float(rhs64.abs().max().item()) if rhs64.numel() > 0 else 0.0
        if rhs_scale == 0.0:
            return torch.zeros_like(rhs64), True, 0.0
        rhs_u = rhs64 / rhs_scale
        rhs_u_norm = float(_safe_vec_norm(rhs_u.reshape(-1)).item())
        rhs_norm = rhs_u_norm * rhs_scale

        def apply_a(v: torch.Tensor) -> torch.Tensor:
            return matvec(v) + r_val * v if r_val > 0.0 else matvec(v)

        def apply_a_scaled(v: torch.Tensor) -> torch.Tensor:
            v_s = float(v.abs().max().item()) if v.numel() > 0 else 0.0
            if v_s == 0.0:
                return torch.zeros_like(v)
            if not math.isfinite(v_s):
                return torch.full_like(v, float("nan"))
            return apply_a(v / v_s) * v_s

        m_inv: Optional[torch.Tensor] = None
        if diag_precond is not None:
            d64 = diag_precond.to(dtype=torch.float64, device=rhs64.device)
            if bool(torch.isfinite(d64).all().item()):
                d_eff = d64 + r_val
                pos_d = d_eff > 0.0
                if bool(pos_d.any().item()):
                    d_med = float(d_eff[pos_d].abs().max().item())
                    safe_d = torch.where(pos_d, d_eff / d_med, torch.ones_like(d_eff))
                    m_inv = (1.0 / safe_d) / d_med

        if x0 is not None:
            x0_64 = x0.to(dtype=torch.float64) if x0.dtype != torch.float64 else x0
            x_u = x0_64 / rhs_scale
            if not bool(torch.isfinite(x_u).all().item()):
                x_u = torch.zeros_like(rhs_u)
        else:
            x_u = torch.zeros_like(rhs_u)

        r = rhs_u - apply_a_scaled(x_u)
        r_norm = float(_safe_vec_norm(r.reshape(-1)).item())
        if not math.isfinite(r_norm):
            return torch.zeros_like(rhs64), False, float("inf")
        if r_norm <= tol * rhs_u_norm:
            x_out = x_u * rhs_scale
            if bool(torch.isfinite(x_out).all().item()):
                r_fin = rhs64 - apply_a_scaled(x_out)
                res_fin = float(_safe_vec_norm(r_fin.reshape(-1)).item())
                rel_fin = (res_fin / rhs_norm) if (math.isfinite(res_fin) and rhs_norm > 0.0) else float("inf")
                if math.isfinite(rel_fin) and rel_fin <= max(tol * 100.0, 1e-8):
                    return x_out, True, rel_fin

        z = (m_inv * r) if m_inv is not None else r
        p = z.clone()

        def _log_pos_dot(a_t: torch.Tensor, b_t: torch.Tensor) -> Optional[float]:
            a_s = float(a_t.abs().max().item()) if a_t.numel() > 0 else 0.0
            b_s = float(b_t.abs().max().item()) if b_t.numel() > 0 else 0.0
            if a_s <= 0.0 or b_s <= 0.0 or (not math.isfinite(a_s)) or (not math.isfinite(b_s)):
                return None
            unit_dot = float(((a_t / a_s) * (b_t / b_s)).sum().item())
            if (not math.isfinite(unit_dot)) or unit_dot <= 0.0:
                return None
            return math.log(a_s) + math.log(b_s) + math.log(unit_dot)

        log_rz_old = _log_pos_dot(r, z)
        if log_rz_old is not None:
            for _ in range(max(1, int(max_iters))):
                p_s = float(p.abs().max().item())
                if p_s <= 0.0 or not math.isfinite(p_s):
                    break
                p_unit = p / p_s
                ap_unit = apply_a(p_unit)
                if not bool(torch.isfinite(ap_unit).all().item()):
                    break
                ap_s = float(ap_unit.abs().max().item())
                if ap_s <= 0.0 or not math.isfinite(ap_s):
                    break
                pap_unit = float((p_unit * (ap_unit / ap_s)).sum().item())
                if (not math.isfinite(pap_unit)) or pap_unit <= 0.0:
                    break
                # p^T A p = p_s^2 * ap_s * pap_unit; step_scale = alpha * p_s
                log_step = log_rz_old - math.log(p_s) - math.log(ap_s) - math.log(pap_unit)
                if log_step > 700.0 or log_step < -700.0:
                    break
                step_scale = math.exp(log_step)
                x_next = x_u + step_scale * p_unit
                if not bool(torch.isfinite(x_next).all().item()):
                    break
                x_u = x_next
                r = r - step_scale * ap_unit
                r_norm = float(_safe_vec_norm(r.reshape(-1)).item())
                if (not math.isfinite(r_norm)) or (r_norm <= tol * rhs_u_norm):
                    break
                z = (m_inv * r) if m_inv is not None else r
                log_rz_new = _log_pos_dot(r, z)
                if log_rz_new is None:
                    break
                log_beta = log_rz_new - log_rz_old
                if log_beta > 700.0:
                    break
                beta = math.exp(log_beta) if log_beta > -740.0 else 0.0
                p = z + beta * p
                log_rz_old = log_rz_new

        x_out = x_u * rhs_scale
        if not bool(torch.isfinite(x_out).all().item()):
            return torch.zeros_like(rhs64), False, float("inf")
        r_final = rhs64 - apply_a_scaled(x_out)
        res_norm = float(_safe_vec_norm(r_final.reshape(-1)).item())
        rel_res = (res_norm / rhs_norm) if (math.isfinite(res_norm) and rhs_norm > 0.0) else float("inf")
        converged = math.isfinite(rel_res) and (rel_res <= max(tol * 100.0, 1e-8))
        return x_out, converged, rel_res


def _solve_spd_cg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    *,
    x0: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
    max_iters: int = 200,
    tol: float = 1e-12,
    require_converged: bool = False,
) -> torch.Tensor:
    """Matrix-free Conjugate Gradient for ``(H + ridge I) x = rhs`` with convergence checking."""
    x, converged, rel_res = _solve_spd_cg_checked(
        matvec, rhs, x0=x0, ridge=ridge, max_iters=max_iters, tol=tol
    )
    if require_converged and not converged:
        raise RuntimeError(f"Conjugate gradient failed to converge (rel_res={rel_res:.3e}, tol={tol:.3e})")
    return x


def _matrix_pos_cond(mat: torch.Tensor) -> float:
    """Scale-safe condition number ``s_max / s_min_pos`` across positive singular values."""
    with _no_autocast_ctx():
        if mat.numel() == 0:
            return 1.0
        m64 = mat.to(dtype=torch.float64) if mat.dtype != torch.float64 else mat
        amax = float(m64.abs().max().item())
        if not math.isfinite(amax):
            return float("inf")
        if amax == 0.0:
            return 1.0
        sv = torch.linalg.svdvals(m64 / amax)
        if sv.numel() == 0 or (not bool(torch.isfinite(sv).all().item())):
            return float("inf")
        s_max = float(sv[0].item())
        pos = sv[sv > 0.0]
        if pos.numel() == 0 or s_max == 0.0:
            return 1.0
        s_min_pos = float(pos[-1].item())
        return (s_max / s_min_pos) if s_min_pos > 0.0 else float("inf")


def _matrix_full_col_rank_cond(
    mat: torch.Tensor,
    expected_cols: int,
    *,
    solver_dtype: torch.dtype = torch.float64,
) -> float:
    """Outward-enclosed spectral condition upper bound requiring full column rank ``expected_cols`` (``inf`` if rank-deficient, B9)."""
    with _no_autocast_ctx():
        if mat.numel() == 0 or expected_cols <= 0:
            return 1.0
        md = _to_solver(mat, dtype=solver_dtype)
        if md.ndim != 2 or int(md.shape[1]) != expected_cols or int(md.shape[0]) < expected_cols:
            return float("inf")
        if not bool(torch.isfinite(md).all().item()):
            return float("inf")
        m_rows = int(md.shape[0])
        s_max = float(md.abs().max().item())
        if s_max == 0.0:
            return float("inf")
        if expected_cols == 1:
            return 1.0
        # Exact power-of-2 scaling (zero mantissa rounding on normal entries)
        _, s_exp = math.frexp(s_max)
        exp_lim = 120 if solver_dtype == torch.float32 else 1000
        if -exp_lim <= s_exp <= exp_lim:
            m_u = md * math.ldexp(1.0, -s_exp)
        else:
            h_exp = s_exp // 2
            m_u = (md * math.ldexp(1.0, -h_exp)) * math.ldexp(1.0, -(s_exp - h_exp))
        if bool(((md != 0.0) & (m_u == 0.0)).any().item()) or _has_ieee_subnormal_or_nonfinite(m_u):
            return float("inf")
        sv = torch.linalg.svdvals(m_u)
        if sv.numel() < expected_cols or (not bool(torch.isfinite(sv).all().item())):
            return float("inf")
        s0 = float(sv[0].item())
        sk = float(sv[expected_cols - 1].item())
        if sk <= 0.0 or s0 <= 0.0:
            return float("inf")
        eps_sv = _gamma_dtype(2 * max(m_rows, expected_cols) + 32, solver_dtype) * s0
        if (not math.isfinite(eps_sv)) or eps_sv < 0.0:
            return float("inf")
        s0_ub = math.nextafter(s0 + eps_sv, math.inf)
        sk_lb = math.nextafter(sk - eps_sv, -math.inf)
        if sk_lb <= 0.0 or (not math.isfinite(s0_ub)):
            return float("inf")
        out = math.nextafter(s0_ub / sk_lb, math.inf)
        return out if math.isfinite(out) else float("inf")


def _clos3_b2_combined_cond_upper(
    gl: torch.Tensor,
    sr: torch.Tensor,
    b1_s: torch.Tensor,
    b3_s: torch.Tensor,
    col_norms: torch.Tensor,
    *,
    ridge: float,
    solver_dtype: Optional[torch.dtype] = None,
) -> float:
    """Certified outward-enclosed global upper bound on ``cond(A_eq)`` for ``clos3_weighted_ls_b2`` (B9!)."""
    with _no_autocast_ctx():
        dt = b1_s.dtype if solver_dtype is None else solver_dtype
        u_dt = _dtype_unit_roundoff(dt)
        b, a_mid, a_in = b1_s.shape
        a_out = int(b3_s.shape[1])
        d_out = b * a_out
        d_in = b * a_in
        cond_g = _matrix_full_col_rank_cond(gl, d_out, solver_dtype=dt)
        cond_s = _matrix_full_col_rank_cond(sr.transpose(0, 1), d_in, solver_dtype=dt)

        cond_unreg = float("inf")
        if math.isfinite(cond_g) and math.isfinite(cond_s) and (not _has_ieee_subnormal_or_nonfinite(col_norms)):
            # Exact unweighted column norms and unit-column QR factors (ZERO Gram squaring!)
            b3_n = _safe_vec_norm(b3_s, dim=1, dtype=dt)  # [b, a_mid]
            b1_n = _safe_vec_norm(b1_s, dim=2, dtype=dt)  # [b, a_mid]
            cn_u = _safe_pair_product(
                b3_n.transpose(0, 1).unsqueeze(2),
                b1_n.transpose(0, 1).unsqueeze(1),
                dtype=dt,
            )  # [a_mid, b, b]

            b3_pos = b3_n > 0.0
            b1_pos = b1_n > 0.0
            b3_u = torch.where(
                b3_pos.unsqueeze(1),
                b3_s / torch.where(b3_pos, b3_n, torch.ones_like(b3_n)).unsqueeze(1),
                torch.zeros_like(b3_s),
            )  # [b, a_out, a_mid]
            b1_u = torch.where(
                b1_pos.unsqueeze(2),
                b1_s / torch.where(b1_pos, b1_n, torch.ones_like(b1_n)).unsqueeze(2),
                torch.zeros_like(b1_s),
            )  # [b, a_mid, a_in]
            _, r3 = torch.linalg.qr(b3_u, mode="reduced")  # [b, k3, a_mid]
            _, r1 = torch.linalg.qr(b1_u.transpose(1, 2), mode="reduced")  # [b, k1, a_mid]
            k3 = int(r3.shape[1])
            k1 = int(r1.shape[1])

            # Batched unsquared Khatri-Rao cores for ALL (i, j) blocks: [b, b, k3*k1, a_mid]
            kr_all = torch.einsum("ips,jqs->ijpqs", r3, r1).reshape(b, b, k3 * k1, a_mid)
            pos_w = col_norms > 0.0
            pos_u = cn_u > 0.0
            if (not bool(torch.equal(pos_w, pos_u))) or _has_ieee_subnormal_or_nonfinite(cn_u):
                cond_unreg = float("inf")
            else:
                kr_active = torch.where(pos_u.permute(1, 2, 0).unsqueeze(2), kr_all, torch.zeros_like(kr_all))
                n_nz_ij = pos_u.permute(1, 2, 0).sum(dim=-1)  # [b, b]
                sv_all = torch.linalg.svdvals(kr_active)  # [b, b, min(k3*k1, a_mid)]
                k_sv = int(sv_all.shape[-1])
                has_nz = n_nz_ij > 0
                if not bool(has_nz.any().item()):
                    cond_unreg = 1.0
                elif bool((n_nz_ij > k_sv).any().item()) or (not bool(torch.isfinite(sv_all).all().item())):
                    cond_unreg = float("inf")
                else:
                    s_max_u = float(sv_all[:, :, 0][has_nz].max().item())
                    last_idx = torch.clamp(n_nz_ij - 1, min=0)
                    s_min_ij = sv_all.gather(2, last_idx.unsqueeze(2)).squeeze(2)
                    s_min_u = float(s_min_ij[has_nz].min().item())
                    eps_u = _gamma_dtype(4 * (a_out + a_in + k3 * k1 + a_mid) + 64, dt) * max(s_max_u, 1.0)
                    if (not math.isfinite(eps_u)) or eps_u < 0.0 or s_min_u <= 0.0 or (not math.isfinite(s_min_u)):
                        cond_unreg = float("inf")
                    else:
                        s_max_ub = math.nextafter(s_max_u + eps_u, math.inf)
                        s_min_lb = math.nextafter(s_min_u - eps_u, -math.inf)
                        if s_min_lb <= 0.0 or (not math.isfinite(s_max_ub)):
                            cond_unreg = float("inf")
                        else:
                            cond_u_eq = math.nextafter(s_max_ub / s_min_lb, math.inf)
                            ratios = cn_u[pos_u] / col_norms[pos_u]
                            r_max = float(ratios.max().item())
                            r_min = float(ratios.min().item())
                            eps_r = _gamma_dtype(2 * (d_out + d_in) + 32, dt)
                            if (
                                r_min > 0.0
                                and math.isfinite(r_max)
                                and math.isfinite(eps_r)
                                and eps_r < 0.5
                            ):
                                r_max_ub = math.nextafter(r_max * (1.0 + eps_r), math.inf)
                                r_min_lb = math.nextafter(r_min * (1.0 - eps_r), -math.inf)
                                r_diag = (
                                    math.nextafter(r_max_ub / r_min_lb, math.inf)
                                    if (r_min_lb > 0.0 and math.isfinite(r_max_ub))
                                    else float("inf")
                                )
                            else:
                                r_diag = float("inf")
                            cond_unreg = _safe_pos_prod_upper_scalar(cond_g, cond_s, cond_u_eq, r_diag)

        if ridge > 0.0 and (not _has_ieee_subnormal_or_nonfinite(col_norms)):
            damp = math.sqrt(ridge)
            damp_lb = math.nextafter(damp, -math.inf)
            damp_ub = math.nextafter(damp, math.inf)
            d_raw = torch.hypot(col_norms, torch.full_like(col_norms, damp))
            d_max = float(d_raw.max().item()) if d_raw.numel() > 0 else 1.0
            d_min = float(d_raw.min().item()) if d_raw.numel() > 0 else 1.0
            s_max_a = float(_safe_vec_norm(col_norms.reshape(-1), dtype=dt).item())
            eps_cn = _gamma_dtype(2 * (d_out + d_in) + 32, dt)
            eps_frob = _gamma_dtype(int(col_norms.numel()) + 16, dt)
            if (
                damp_lb > 0.0
                and d_min > 0.0
                and math.isfinite(d_max)
                and math.isfinite(s_max_a)
                and math.isfinite(eps_cn)
                and math.isfinite(eps_frob)
                and (eps_cn + 4.0 * u_dt) < 0.5
            ):
                d_max_ub = math.nextafter(d_max * (1.0 + eps_cn + 4.0 * u_dt), math.inf)
                d_min_lb = math.nextafter(d_min * (1.0 - eps_cn - 4.0 * u_dt), -math.inf)
                s_max_a_ub = math.nextafter(s_max_a * (1.0 + eps_cn + eps_frob), math.inf)
                if d_min_lb > 0.0 and math.isfinite(d_max_ub) and math.isfinite(s_max_a_ub):
                    r_d = math.nextafter(d_max_ub / d_min_lb, math.inf)
                    r_s = math.nextafter(math.hypot(s_max_a_ub, damp_ub) * (1.0 + 4.0 * u_dt) / damp_lb, math.inf)
                    cond_ridge = _safe_pos_prod_upper_scalar(r_d, r_s)
                    return min(cond_unreg, cond_ridge)
        return cond_unreg


def _clos3_b3_combined_cond_upper(
    gl_eff: torch.Tensor,
    y_s: torch.Tensor,
    g_norms: torch.Tensor,
    ys_norms: torch.Tensor,
    col_norms: torch.Tensor,
    *,
    ridge: float,
    solver_dtype: Optional[torch.dtype] = None,
) -> float:
    """Certified outward-enclosed global upper bound on ``cond(A_eq)`` for ``_clos3_weighted_ls_b3`` (B9!)."""
    with _no_autocast_ctx():
        dt = y_s.dtype if solver_dtype is None else solver_dtype
        u_dt = _dtype_unit_roundoff(dt)
        b, a_mid, m_in = y_s.shape
        a_out = int(g_norms.shape[1])
        d_out = b * a_out
        cond_g = _matrix_full_col_rank_cond(gl_eff, d_out, solver_dtype=dt)

        cond_unreg = float("inf")
        if (
            math.isfinite(cond_g)
            and (not _has_ieee_subnormal_or_nonfinite(g_norms))
            and (not _has_ieee_subnormal_or_nonfinite(ys_norms))
            and (not _has_ieee_subnormal_or_nonfinite(col_norms))
        ):
            ys_pos = ys_norms > 0.0
            ys_u = torch.where(
                ys_pos.unsqueeze(2),
                y_s / torch.where(ys_pos, ys_norms, torch.ones_like(ys_norms)).unsqueeze(2),
                torch.zeros_like(y_s),
            )  # [b, a_mid, m_in]
            n_nz_i = ys_pos.sum(dim=-1)  # [b]
            sv_y = torch.linalg.svdvals(ys_u)  # [b, min(a_mid, m_in)]
            k_sv = int(sv_y.shape[-1])
            has_nz = n_nz_i > 0
            if not bool(has_nz.any().item()):
                cond_unreg = 1.0
            elif bool((n_nz_i > k_sv).any().item()) or (not bool(torch.isfinite(sv_y).all().item())):
                cond_unreg = float("inf")
            else:
                s_max_u = float(sv_y[:, 0][has_nz].max().item())
                last_idx = torch.clamp(n_nz_i - 1, min=0)
                s_min_u = float(sv_y.gather(1, last_idx.unsqueeze(1)).squeeze(1)[has_nz].min().item())
                pos_g = g_norms > 0.0
                eps_y = _gamma_dtype(4 * (a_mid + m_in) + 64, dt) * max(s_max_u, 1.0)
                if (
                    (not math.isfinite(eps_y))
                    or eps_y < 0.0
                    or s_min_u <= 0.0
                    or (not math.isfinite(s_min_u))
                    or (not bool(pos_g.all().item()))
                ):
                    cond_unreg = float("inf")
                else:
                    s_max_ub = math.nextafter(s_max_u + eps_y, math.inf)
                    s_min_lb = math.nextafter(s_min_u - eps_y, -math.inf)
                    if s_min_lb <= 0.0 or (not math.isfinite(s_max_ub)):
                        cond_unreg = float("inf")
                    else:
                        cond_u_b3 = math.nextafter(s_max_ub / s_min_lb, math.inf)
                        g_max = float(g_norms.max().item())
                        g_min = float(g_norms.min().item())
                        eps_g = _gamma_dtype(2 * (d_out + m_in) + 32, dt)
                        if (
                            g_min > 0.0
                            and math.isfinite(g_max)
                            and math.isfinite(eps_g)
                            and eps_g < 0.5
                        ):
                            g_max_ub = math.nextafter(g_max * (1.0 + eps_g), math.inf)
                            g_min_lb = math.nextafter(g_min * (1.0 - eps_g), -math.inf)
                            r_diag = (
                                math.nextafter(g_max_ub / g_min_lb, math.inf)
                                if (g_min_lb > 0.0 and math.isfinite(g_max_ub))
                                else float("inf")
                            )
                        else:
                            r_diag = float("inf")
                        cond_unreg = _safe_pos_prod_upper_scalar(cond_g, cond_u_b3, r_diag)

        if ridge > 0.0 and (not _has_ieee_subnormal_or_nonfinite(col_norms)):
            damp = math.sqrt(ridge)
            damp_lb = math.nextafter(damp, -math.inf)
            damp_ub = math.nextafter(damp, math.inf)
            d_raw = torch.hypot(col_norms, torch.full_like(col_norms, damp))
            d_max = float(d_raw.max().item()) if d_raw.numel() > 0 else 1.0
            d_min = float(d_raw.min().item()) if d_raw.numel() > 0 else 1.0
            s_max_a = float(_safe_vec_norm(col_norms.reshape(-1), dtype=dt).item())
            eps_cn = _gamma_dtype(2 * (d_out + m_in) + 32, dt)
            eps_frob = _gamma_dtype(int(col_norms.numel()) + 16, dt)
            if (
                damp_lb > 0.0
                and d_min > 0.0
                and math.isfinite(d_max)
                and math.isfinite(s_max_a)
                and math.isfinite(eps_cn)
                and math.isfinite(eps_frob)
                and (eps_cn + 4.0 * u_dt) < 0.5
            ):
                d_max_ub = math.nextafter(d_max * (1.0 + eps_cn + 4.0 * u_dt), math.inf)
                d_min_lb = math.nextafter(d_min * (1.0 - eps_cn - 4.0 * u_dt), -math.inf)
                s_max_a_ub = math.nextafter(s_max_a * (1.0 + eps_cn + eps_frob), math.inf)
                if d_min_lb > 0.0 and math.isfinite(d_max_ub) and math.isfinite(s_max_a_ub):
                    r_d = math.nextafter(d_max_ub / d_min_lb, math.inf)
                    r_s = math.nextafter(math.hypot(s_max_a_ub, damp_ub) * (1.0 + 4.0 * u_dt) / damp_lb, math.inf)
                    cond_ridge = _safe_pos_prod_upper_scalar(r_d, r_s)
                    return min(cond_unreg, cond_ridge)
        return cond_unreg


def _solve_design_lstsq_equilibrated(
    a_mat: torch.Tensor,
    y_mat: torch.Tensor,
    *,
    ridge: float = 0.0,
    solver_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Column-equilibrated rank-revealing least squares ``min_X ||A X - Y||_F^2 + ridge ||X||_F^2`` (B9!).

    On CPU FP64, uses LAPACK ``gelsd`` (rcond=1e-15). On CUDA or FP32, uses batched
    ``torch.linalg.svd`` (fully native on CUDA, where ``gelsd`` is unsupported!) with
    precision-matched rank/residual audits.
    """
    with _no_autocast_ctx():
        r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
        dt = a_mat.dtype if solver_dtype is None else solver_dtype
        is_fp32 = dt == torch.float32
        a_work = a_mat.to(dtype=dt) if a_mat.dtype != dt else a_mat
        y_work = y_mat.to(dtype=dt, device=a_work.device) if (y_mat.dtype != dt or y_mat.device != a_work.device) else y_mat
        if r_val > 0.0:
            n_col = a_work.shape[-1]
            n_rhs = y_work.shape[-1]
            batch_shape = a_work.shape[:-2]
            eye_n = torch.eye(n_col, dtype=dt, device=a_work.device).expand(*batch_shape, n_col, n_col)
            z_rhs = torch.zeros((*batch_shape, n_col, n_rhs), dtype=dt, device=y_work.device)
            a_eff = torch.cat([a_work, math.sqrt(r_val) * eye_n], dim=-2)
            y_eff = torch.cat([y_work, z_rhs], dim=-2)
        else:
            a_eff = a_work
            y_eff = y_work

        orig_batch = a_eff.shape[:-2]
        m_r, n_c = int(a_eff.shape[-2]), int(a_eff.shape[-1])
        n_rhs = int(y_eff.shape[-1])
        col_norms = _safe_vec_norm(a_eff, dim=-2, dtype=dt)  # [..., n_c]
        if not bool(torch.isfinite(col_norms).all().item()):
            raise RuntimeError("Direct least-squares encountered non-finite column norms")

        a_flat = a_eff.reshape(-1, m_r, n_c)
        y_flat = y_eff.reshape(-1, m_r, n_rhs)
        cn_flat = col_norms.reshape(-1, n_c)
        n_batch = int(a_flat.shape[0])

        pos_cn = cn_flat > 0.0
        safe_cn = torch.where(pos_cn, cn_flat, torch.ones_like(cn_flat))
        a_eq_b = torch.where(pos_cn.unsqueeze(1), a_flat / safe_cn.unsqueeze(1), torch.zeros_like(a_flat))

        rcond_eff = 1e-6 if is_fp32 else 1e-15
        rel_res_chk = 1e-4 if is_fp32 else 1e-8
        rel_res_cond_chk = 1e-3 if is_fp32 else 1e-6
        cond_cap = 1e5 if is_fp32 else 1e13
        g_tol_r = 1e-4 if is_fp32 else 1e-11
        g_tol_yx = 1e-5 if is_fp32 else 1e-12
        disc_tol = 1e-4 if is_fp32 else 1e-10

        use_svd_driver = a_eq_b.is_cuda or is_fp32
        if use_svd_driver:
            u_b, sv_b, vh_b = torch.linalg.svd(a_eq_b, full_matrices=False)
            k_sv_b = int(sv_b.shape[-1])
            s_max_b = sv_b[:, 0] if k_sv_b > 0 else torch.zeros(n_batch, dtype=dt, device=a_eff.device)
            keep_b = sv_b > (rcond_eff * s_max_b.unsqueeze(-1))
            inv_s_b = torch.where(keep_b, 1.0 / torch.where(keep_b, sv_b, torch.ones_like(sv_b)), torch.zeros_like(sv_b))
            sol_raw_b = vh_b.transpose(-2, -1) @ (inv_s_b.unsqueeze(-1) * (u_b.transpose(-2, -1) @ y_flat))
            sol_eq_b = torch.where(pos_cn.unsqueeze(-1), sol_raw_b, torch.zeros_like(sol_raw_b))
            rank_b = keep_b.sum(dim=-1)
        else:
            # Fast batched divide-and-conquer SVD least squares on CPU FP64 (gelsd, rcond=1e-15)
            ls_b = torch.linalg.lstsq(a_eq_b, y_flat, rcond=1e-15, driver="gelsd")
            sol_eq_b = torch.where(pos_cn.unsqueeze(-1), ls_b.solution, torch.zeros_like(ls_b.solution))
            rank_b = ls_b.rank.reshape(n_batch)
            sv_b = ls_b.singular_values.reshape(n_batch, -1)
            k_sv_b = int(sv_b.shape[-1])
            s_max_b = sv_b[:, 0] if k_sv_b > 0 else torch.zeros(n_batch, dtype=dt, device=a_eff.device)

        r_b = y_flat - (a_eq_b @ sol_eq_b)
        y_n_b = _safe_vec_norm(y_flat.reshape(n_batch, -1), dim=1, dtype=dt)
        r_n_b = _safe_vec_norm(r_b.reshape(n_batch, -1), dim=1, dtype=dt)
        x_n_b = _safe_vec_norm(sol_eq_b.reshape(n_batch, -1), dim=1, dtype=dt)
        g_b = a_eq_b.transpose(-2, -1) @ r_b
        g_inf_b = g_b.abs().amax(dim=(-2, -1)) if g_b.numel() > 0 else torch.zeros(n_batch, dtype=dt, device=a_eff.device)
        n_nz_b = pos_cn.sum(dim=1)
        max_rank_b = torch.clamp(n_nz_b, max=m_r)
        ret_idx_b = torch.clamp(rank_b - 1, min=0, max=max(0, k_sv_b - 1))
        s_min_ret_b = (
            sv_b.gather(1, ret_idx_b.unsqueeze(1)).squeeze(1)
            if k_sv_b > 0
            else torch.zeros(n_batch, dtype=dt, device=a_eff.device)
        )
        cond_ret_b = torch.where(
            (rank_b > 0) & (s_min_ret_b > 0.0),
            s_max_b / torch.where(s_min_ret_b > 0.0, s_min_ret_b, torch.ones_like(s_min_ret_b)),
            torch.full_like(s_max_b, float("inf")),
        )
        g_tol_b = torch.maximum(g_tol_r * r_n_b, g_tol_yx * (y_n_b + s_max_b * x_n_b))

        sol_fin_b = torch.isfinite(sol_eq_b).all(dim=(-2, -1))
        need_audit = (
            (~sol_fin_b)
            | (~torch.isfinite(y_n_b))
            | (~torch.isfinite(r_n_b))
            | (~torch.isfinite(g_inf_b))
            | (
                (n_nz_b > 0)
                & (y_n_b > 0.0)
                & (r_n_b > rel_res_chk * y_n_b)
                & ((rank_b < max_rank_b) | (g_inf_b > g_tol_b) | ((r_n_b > rel_res_cond_chk * y_n_b) & (cond_ret_b > cond_cap)))
            )
        )

        sol_flat = torch.where(pos_cn.unsqueeze(-1), sol_eq_b / safe_cn.unsqueeze(-1), torch.zeros_like(sol_eq_b))
        audit_idx = torch.nonzero(need_audit, as_tuple=False).reshape(-1).tolist()
        for bi in audit_idx:
            nz_idx = torch.nonzero(pos_cn[bi], as_tuple=False).reshape(-1)
            if nz_idx.numel() == 0:
                continue
            cn_sub = cn_flat[bi, nz_idx]
            a_sub = a_flat[bi][:, nz_idx] / cn_sub.unsqueeze(0)
            y_sub = y_flat[bi]
            if use_svd_driver:
                u_s, sv, vh_s = torch.linalg.svd(a_sub, full_matrices=False)
                k_sv = int(sv.numel())
                s_max_v = float(sv[0].item()) if k_sv > 0 else 0.0
                keep_s = sv > (rcond_eff * s_max_v)
                rank_i = int(keep_s.sum().item())
                inv_s = torch.where(keep_s, 1.0 / torch.where(keep_s, sv, torch.ones_like(sv)), torch.zeros_like(sv))
                sol_eq = vh_s.transpose(0, 1) @ (inv_s.unsqueeze(1) * (u_s.transpose(0, 1) @ y_sub))
            else:
                ls_res = torch.linalg.lstsq(a_sub, y_sub, rcond=1e-15, driver="gelsd")
                sol_eq = ls_res.solution
                sv = ls_res.singular_values
                rank_i = int(ls_res.rank.item())
                k_sv = int(sv.numel())
                s_max_v = float(sv[0].item()) if k_sv > 0 else 0.0
                u_s = None
            if not bool(torch.isfinite(sol_eq).all().item()):
                raise RuntimeError("Direct least-squares returned non-finite solution")

            y_n = float(_safe_vec_norm(y_sub.reshape(-1), dtype=dt).item())
            r_sub = y_sub - a_sub @ sol_eq
            r_n = float(_safe_vec_norm(r_sub.reshape(-1), dtype=dt).item())
            if not (math.isfinite(y_n) and math.isfinite(r_n)):
                raise RuntimeError("Direct least-squares residual is non-finite")

            if y_n > 0.0 and r_n > rel_res_chk * y_n:
                if rank_i < k_sv and (is_fp32 or float(sv[rank_i].item()) > 0.0):
                    if u_s is None:
                        u_s, _, _ = torch.linalg.svd(a_sub, full_matrices=False)
                    disc_proj = float(_safe_vec_norm((u_s[:, rank_i:].transpose(0, 1) @ r_sub).reshape(-1), dtype=dt).item())
                    if (not math.isfinite(disc_proj)) or disc_proj > disc_tol * r_n:
                        raise RuntimeError(
                            f"Direct least-squares truncated consequential positive singular direction "
                            f"(rank={rank_i}/{k_sv}, s_disc={float(sv[rank_i].item()):.3e}, "
                            f"disc_proj={disc_proj:.3e}, rel_res={r_n / y_n:.3e})"
                        )
                g_eq = a_sub.transpose(0, 1) @ r_sub
                g_inf = float(g_eq.abs().max().item()) if g_eq.numel() > 0 else 0.0
                x_n = float(_safe_vec_norm(sol_eq.reshape(-1), dtype=dt).item())
                s_min_ret = float(sv[rank_i - 1].item()) if rank_i > 0 else 0.0
                cond_ret = (s_max_v / s_min_ret) if s_min_ret > 0.0 else float("inf")
                g_tol = max(g_tol_r * r_n, g_tol_yx * (y_n + s_max_v * x_n))
                if (not math.isfinite(g_inf)) or g_inf > g_tol or (r_n > rel_res_cond_chk * y_n and cond_ret > cond_cap):
                    raise RuntimeError(
                        f"Direct least-squares residual unresolved "
                        f"(rel_res={r_n / y_n:.3e}, cond={cond_ret:.3e}, g_inf={g_inf:.3e})"
                    )

            sol_sub = sol_eq / cn_sub.unsqueeze(-1)
            if not bool(torch.isfinite(sol_sub).all().item()):
                raise RuntimeError("Direct least-squares unscaled solution overflowed")
            sol_flat[bi].zero_()
            sol_flat[bi, nz_idx] = sol_sub

        if not bool(torch.isfinite(sol_flat).all().item()):
            raise RuntimeError("Direct least-squares unscaled solution overflowed")
        return sol_flat.reshape(*orig_batch, n_c, n_rhs)


def _factor_from_weight_or_gram(
    factor: Optional[torch.Tensor],
    gram: Optional[torch.Tensor],
    dim: int,
    *,
    side: str,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> Optional[torch.Tensor]:
    """Resolve an unsquared weighting factor ``G_left`` (``M_g = G^T G``) or ``S_right`` (``M_s = S S^T``)."""
    with _no_autocast_ctx():
        if factor is not None:
            fd = _to_solver(factor, dtype=dtype, device=device)
            _validate_finite(fd, f"clos3_{side}_factor")
            eye = torch.eye(dim, dtype=dtype, device=device)
            if tuple(fd.shape) == (dim, dim) and bool(torch.equal(fd, eye)):
                return None
            return fd
        if gram is None:
            return None
        gd = _to_solver(gram, dtype=dtype, device=device)
        _validate_finite(gd, f"clos3_{side}_gram")
        eye = torch.eye(dim, dtype=dtype, device=device)
        if tuple(gd.shape) == (dim, dim) and bool(torch.equal(gd, eye)):
            return None
        g_sym = 0.5 * (gd + gd.transpose(0, 1))
        evals, evecs = torch.linalg.eigh(g_sym)
        ev_max = float(evals.abs().max().item()) if evals.numel() > 0 else 0.0
        psd_tol = 1e-5 if dtype == torch.float32 else 1e-9
        if ev_max > 0.0 and float(evals.min().item()) < -psd_tol * ev_max:
            raise ValueError(f"clos3_{side}_gram is not positive semidefinite (min_eig={float(evals.min().item()):.3e})")
        pos = evals > 0.0
        if not bool(pos.any().item()):
            return torch.zeros((1, dim), dtype=dtype, device=device) if side == "left" else torch.zeros((dim, 1), dtype=dtype, device=device)
        sqrt_ev = torch.sqrt(evals[pos])
        v_pos = evecs[:, pos]
        if side == "left":
            return sqrt_ev.unsqueeze(1) * v_pos.transpose(0, 1)
        return v_pos * sqrt_ev.unsqueeze(0)


def _solve_lsqr_equilibrated_checked(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rmatvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    col_norms: torch.Tensor,
    *,
    ridge: float = 0.0,
    max_iters: int = 1000,
    tol: Optional[float] = None,
    max_reorth: int = 512,
    operator_cond_upper: float = 1.0,
    solver_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, bool, float, float]:
    """Matrix-free column-equilibrated LSQR (Paige & Saunders 1982) with CGS2 reorthogonalization.

    Supports both exact FP64 (CPU/CUDA, Round 7 thresholds) and fast GPU FP32 (precision-scaled
    thresholds matching IEEE binary32 machine roundoff).
    """
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    with _no_autocast_ctx():
        dt = rhs.dtype if solver_dtype is None else solver_dtype
        is_fp32 = dt == torch.float32
        tol_eff = (1e-5 if is_fp32 else 1e-14) if tol is None else (max(float(tol), 1e-5) if is_fp32 else float(tol))
        rhs_s = rhs.to(dtype=dt) if rhs.dtype != dt else rhs
        cn_s = col_norms.to(dtype=dt, device=rhs_s.device)
        if (not bool(torch.isfinite(rhs_s).all().item())) or (not bool(torch.isfinite(cn_s).all().item())):
            return torch.zeros_like(cn_s), False, float("inf"), float("inf")

        y_scale = float(_safe_vec_norm(rhs_s.reshape(-1), dtype=dt).item())
        if not math.isfinite(y_scale):
            return torch.zeros_like(cn_s), False, float("inf"), float("inf")
        if y_scale == 0.0:
            return torch.zeros_like(cn_s), True, 0.0, 0.0

        damp = math.sqrt(r_val) if r_val > 0.0 else 0.0
        if damp > 0.0:
            d_raw = torch.hypot(cn_s, torch.full_like(cn_s, damp))
        else:
            d_raw = cn_s
        pos_mask = (d_raw > 0.0) & torch.isfinite(d_raw)
        n_nz = int(pos_mask.sum().item())
        if n_nz == 0:
            return torch.zeros_like(cn_s), True, 1.0, 0.0

        safe_d = torch.where(pos_mask, d_raw, torch.ones_like(d_raw))
        d_inv = torch.where(pos_mask, 1.0 / safe_d, torch.zeros_like(d_raw))
        n_vars = cn_s.numel()

        def _norm_aug(u1: torch.Tensor, u2: Optional[torch.Tensor]) -> float:
            n1 = float(_safe_vec_norm(u1.reshape(-1), dtype=dt).item())
            if u2 is None:
                return n1
            n2 = float(_safe_vec_norm(u2.reshape(-1), dtype=dt).item())
            if (not math.isfinite(n1)) or (not math.isfinite(n2)):
                return float("inf")
            return math.hypot(n1, n2)

        def apply_a_eq(z_vec: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            x_tmp = z_vec * d_inv
            xs = float(x_tmp.abs().max().item()) if x_tmp.numel() > 0 else 0.0
            if xs == 0.0:
                y1 = torch.zeros_like(rhs_s)
            elif not math.isfinite(xs):
                y1 = torch.full_like(rhs_s, float("nan"))
            else:
                y1 = matvec(x_tmp / xs) * xs
            y2 = (damp * x_tmp) if damp > 0.0 else None
            return y1, y2

        def apply_at_eq(u1: torch.Tensor, u2: Optional[torch.Tensor]) -> torch.Tensor:
            us = float(u1.abs().max().item()) if u1.numel() > 0 else 0.0
            if us == 0.0:
                g1 = torch.zeros_like(cn_s)
            elif not math.isfinite(us):
                g1 = torch.full_like(cn_s, float("nan"))
            else:
                g1 = rmatvec(u1 / us) * us
            if damp > 0.0 and u2 is not None:
                g1 = g1 + damp * u2
            return g1 * d_inv

        u1 = rhs_s / y_scale
        u2 = torch.zeros_like(cn_s) if damp > 0.0 else None
        beta = 1.0

        v = apply_at_eq(u1, u2)
        alpha = float(_safe_vec_norm(v.reshape(-1), dtype=dt).item())
        if not math.isfinite(alpha):
            return torch.zeros_like(cn_s), False, float("inf"), float("inf")

        z = torch.zeros_like(cn_s)
        anorm_sq = 0.0
        ddnorm_sq = 0.0
        acond_est = 1.0
        cond_prior = float(operator_cond_upper) if (math.isfinite(operator_cond_upper) and operator_cond_upper >= 1.0) else float("inf")
        cond_lim = 1e5 if is_fp32 else 1e11
        early_mul = 0.5 if is_fp32 else 0.1
        early_gap = 1e-3 if is_fp32 else 1e-8

        if alpha > 0.0:
            v = v / alpha
            w = v.clone()
            phi_bar = beta
            rho_bar = alpha

            reorth_cap = min(max_reorth, n_vars, max(1, int(max_iters)) + 1)
            v_mat = torch.empty((reorth_cap, n_vars), dtype=dt, device=rhs_s.device)
            v_mat[0].copy_(v.reshape(-1))
            n_reorth = 1

            for _ in range(max(1, int(max_iters))):
                au1, au2 = apply_a_eq(v)
                u1 = au1 - alpha * u1
                if damp > 0.0 and u2 is not None and au2 is not None:
                    u2 = au2 - alpha * u2
                beta = _norm_aug(u1, u2)
                if not math.isfinite(beta):
                    break
                if beta > 0.0:
                    u1 = u1 / beta
                    if damp > 0.0 and u2 is not None:
                        u2 = u2 / beta
                    v = apply_at_eq(u1, u2) - beta * v
                    # Two-pass Classical Gram-Schmidt (CGS2) reorthogonalization via BLAS matvec
                    if n_reorth > 0:
                        v_flat = v.reshape(-1)
                        vm = v_mat[:n_reorth]
                        for _pass in range(2):
                            coeffs = vm @ v_flat
                            v_flat = v_flat - (coeffs @ vm)
                        v = v_flat.reshape(v.shape)
                    alpha = float(_safe_vec_norm(v.reshape(-1), dtype=dt).item())
                    if not math.isfinite(alpha):
                        break
                    if alpha > 0.0:
                        v = v / alpha
                        if n_reorth < reorth_cap:
                            v_mat[n_reorth].copy_(v.reshape(-1))
                            n_reorth += 1
                else:
                    alpha = 0.0

                rho = math.hypot(rho_bar, beta)
                if rho == 0.0 or not math.isfinite(rho):
                    break
                c_rot = rho_bar / rho
                s_rot = beta / rho
                theta = s_rot * alpha
                rho_bar = -c_rot * alpha
                phi = c_rot * phi_bar
                phi_bar = s_rot * phi_bar

                step = phi / rho
                if not math.isfinite(step):
                    break
                w_n = float(_safe_vec_norm(w.reshape(-1), dtype=dt).item())
                anorm_sq += alpha * alpha + beta * beta
                if math.isfinite(w_n):
                    ddnorm_sq += (w_n / rho) ** 2
                    acond_est = math.sqrt(anorm_sq) * math.sqrt(ddnorm_sq) if (anorm_sq > 0.0 and ddnorm_sq > 0.0) else 1.0
                else:
                    acond_est = float("inf")
                z = z + step * w
                w = v - (theta / rho) * w

                r_est = abs(phi_bar)
                arn_est = abs(phi_bar * alpha * c_rot)
                if beta == 0.0 or alpha == 0.0:
                    break
                if r_est <= tol_eff:
                    break
                cond_now = max(cond_prior, acond_est)
                if r_est > 0.0 and arn_est <= tol_eff * r_est * early_mul and cond_now <= cond_lim:
                    x_chk = (z * y_scale) * d_inv
                    if bool(torch.isfinite(x_chk).all().item()):
                        xs_c = float(x_chk.abs().max().item())
                        ax_c = torch.zeros_like(rhs_s) if xs_c == 0.0 else (matvec(x_chk / xs_c) * xs_c)
                        r1_c = rhs_s - ax_c
                        r2_c = (-damp * x_chk) if damp > 0.0 else None
                        rn_c = _norm_aug(r1_c, r2_c)
                        g_c = apply_at_eq(r1_c, r2_c)
                        gi_c = float(g_c.abs().max().item()) if g_c.numel() > 0 else 0.0
                        if math.isfinite(rn_c) and math.isfinite(gi_c) and (
                            rn_c <= tol_eff * 10.0 * y_scale
                            or (rn_c > 0.0 and gi_c <= tol_eff * 10.0 * rn_c and cond_now * (gi_c / rn_c) <= early_gap)
                        ):
                            break

        x_out = (z * y_scale) * d_inv
        if not bool(torch.isfinite(x_out).all().item()):
            x_out = (z * d_inv) * y_scale
        if not bool(torch.isfinite(x_out).all().item()):
            return torch.zeros_like(cn_s), False, float("inf"), float("inf")

        # Direct verification against the ORIGINAL unsquared weighted operator (B9!)
        x_s = float(x_out.abs().max().item()) if x_out.numel() > 0 else 0.0
        ax = torch.zeros_like(rhs_s) if x_s == 0.0 else (matvec(x_out / x_s) * x_s)
        ax_norm = float(_safe_vec_norm(ax.reshape(-1), dtype=dt).item())
        r1_fin = rhs_s - ax
        r2_fin = (-damp * x_out) if damp > 0.0 else None
        res_norm = _norm_aug(r1_fin, r2_fin)
        rel_res = (res_norm / y_scale) if (math.isfinite(res_norm) and y_scale > 0.0) else float("inf")
        g_eq = apply_at_eq(r1_fin, r2_fin)
        g_eq_norm = float(_safe_vec_norm(g_eq.reshape(-1), dtype=dt).item())
        g_eq_inf = float(g_eq.abs().max().item()) if g_eq.numel() > 0 else 0.0
        rel_norm_res = (g_eq_inf / res_norm) if (math.isfinite(g_eq_inf) and res_norm > 0.0) else (0.0 if res_norm == 0.0 else float("inf"))

        cond_eff = max(cond_prior, acond_est)
        all_fin = math.isfinite(res_norm) and math.isfinite(ax_norm) and math.isfinite(g_eq_norm) and math.isfinite(g_eq_inf)
        g_scale = max(res_norm, 0.1 * (y_scale + ax_norm))
        if is_fp32:
            compat_ok = math.isfinite(rel_res) and (rel_res <= max(tol_eff * 1e2, 1e-3))
            incompat_ok = (
                res_norm > 0.0
                and math.isfinite(cond_eff)
                and cond_eff <= 1e5
                and g_eq_inf <= 2e-4 * g_scale
                and g_eq_norm <= 1e-3 * math.sqrt(float(max(1, n_nz))) * g_scale
                and (cond_eff * (g_eq_norm / y_scale)) <= 1e-2
            )
        else:
            compat_ok = math.isfinite(rel_res) and (rel_res <= max(tol_eff * 1e6, 1e-8))
            incompat_ok = (
                res_norm > 0.0
                and math.isfinite(cond_eff)
                and cond_eff <= 1e11
                and g_eq_inf <= 1e-12 * g_scale
                and g_eq_norm <= 1e-11 * math.sqrt(float(max(1, n_nz))) * g_scale
                and (cond_eff * (g_eq_norm / y_scale)) <= 1e-6
            )
        converged = all_fin and (compat_ok or incompat_ok)
        return x_out, converged, rel_res, rel_norm_res


def _solve_sym_normal_eq(
    h_mat: torch.Tensor,
    rhs_vec: torch.Tensor,
    *,
    ridge: float = 0.0,
) -> torch.Tensor:
    """Solve symmetric PSD normal equations ``(H + ridge I) x = b`` with diagonal equilibration.

    Symmetrically equilibrates by ``D = diag(sqrt(H_ii))`` before solving so mixed-scale
    systems (e.g. ``diag(1, 1e-16)``) remain well-conditioned, using exact unregularized
    rank-revealing ``gelsd`` when ``ridge == 0.0``.
    """
    with _no_autocast_ctx():
        n = h_mat.shape[-1]
        h_sym = 0.5 * (h_mat + h_mat.transpose(-1, -2))
        if ridge > 0.0:
            eye = torch.eye(n, dtype=torch.float64, device=h_mat.device)
            h_eff = h_sym + ridge * eye
        else:
            h_eff = h_sym
        diag_h = torch.diagonal(h_eff, dim1=-2, dim2=-1)
        pos_d = (diag_h > 0.0) & torch.isfinite(diag_h)
        d_scale = torch.sqrt(torch.where(pos_d, diag_h, torch.ones_like(diag_h)))
        h_eq = (h_eff / d_scale.unsqueeze(-1)) / d_scale.unsqueeze(-2)
        h_eq = 0.5 * (h_eq + h_eq.transpose(-1, -2))
        rhs_eq = rhs_vec / d_scale.unsqueeze(-1)
        if ridge > 0.0:
            try:
                z = torch.linalg.solve(h_eq, rhs_eq)
            except RuntimeError:
                z = torch.linalg.lstsq(h_eq, rhs_eq, driver="gelsd").solution
        else:
            z = torch.linalg.lstsq(h_eq, rhs_eq, driver="gelsd").solution
        return z / d_scale.unsqueeze(-1)


def _verify_clos3_b2_candidate_f64(
    w: torch.Tensor,
    b1: torch.Tensor,
    b3: torch.Tensor,
    sol_cand: torch.Tensor,
    g_left: Optional[torch.Tensor],
    s_right: Optional[torch.Tensor],
    ridge: float,
    device: torch.device,
    *,
    ref_res_64: Optional[float] = None,
    rel_res_reported: Optional[float] = None,
    op_cond_upper: Optional[float] = None,
) -> Tuple[bool, float, float]:
    """Verify a candidate Clos-3 ``B2`` solution in exact FP64 against the original unrounded inputs (B2!)."""
    with _no_autocast_ctx():
        sol64 = sol_cand.detach().to(device=device, dtype=torch.float64)
        if not bool(torch.isfinite(sol64).all().item()):
            return False, float("inf"), float("inf")
        w64 = _to_f64(w).to(device=device)
        b1_64 = _to_f64(b1).to(device=device)
        b3_64 = _to_f64(b3).to(device=device)
        b, a_mid, a_in = b1_64.shape
        a_out = b3_64.shape[1]
        d_out = b * a_out
        d_in = b * a_in
        gl_eff = _factor_from_weight_or_gram(g_left, None, d_out, side="left", device=device, dtype=torch.float64)
        sr_eff = _factor_from_weight_or_gram(s_right, None, d_in, side="right", device=device, dtype=torch.float64)
        if gl_eff is None and sr_eff is None:
            ax_64 = clos_dense(b1_64, sol64, b3_64)
            y_64 = w64
            r1_64 = y_64 - ax_64
            at_r1 = torch.einsum("ips,ipjq,jsq->sij", b3_64, r1_64.reshape(b, a_out, b, a_in), b1_64)
            l3_n = _safe_vec_norm(b3_64, dim=1, dtype=torch.float64)
            r1_n = _safe_vec_norm(b1_64, dim=2, dtype=torch.float64)
            cn_64 = _safe_pair_product(l3_n.transpose(0, 1).unsqueeze(2), r1_n.transpose(0, 1).unsqueeze(1), dtype=torch.float64)
        else:
            gl = gl_eff if gl_eff is not None else torch.eye(d_out, dtype=torch.float64, device=device)
            sr = sr_eff if sr_eff is not None else torch.eye(d_in, dtype=torch.float64, device=device)
            m_out = int(gl.shape[0])
            m_in = int(sr.shape[1])
            b3_g = torch.einsum("dip,ips->ids", gl.reshape(m_out, b, a_out), b3_64).contiguous()
            b1_s = torch.einsum("jsq,jqn->jsn", b1_64, sr.reshape(b, a_in, m_in)).contiguous()
            y_64 = (gl @ w64) @ sr
            b3_sdi = b3_g.permute(2, 1, 0).contiguous()
            b1_2d = b1_s.permute(1, 0, 2).contiguous().reshape(a_mid * b, m_in)
            ax_64 = torch.bmm(b3_sdi, sol64).transpose(0, 1).contiguous().reshape(m_out, a_mid * b) @ b1_2d
            r1_64 = y_64 - ax_64
            tmp_u = (r1_64 @ b1_2d.transpose(0, 1)).reshape(m_out, a_mid, b).transpose(0, 1).contiguous()
            at_r1 = torch.bmm(b3_sdi.transpose(1, 2), tmp_u)
            l3_n = _safe_vec_norm(b3_g, dim=1, dtype=torch.float64)
            r1_n = _safe_vec_norm(b1_s, dim=2, dtype=torch.float64)
            cn_64 = _safe_pair_product(l3_n.transpose(0, 1).unsqueeze(2), r1_n.transpose(0, 1).unsqueeze(1), dtype=torch.float64)

        damp = math.sqrt(ridge) if ridge > 0.0 else 0.0
        d_eq = torch.hypot(cn_64, torch.full_like(cn_64, damp)) if damp > 0.0 else cn_64
        pos_d = (d_eq > 0.0) & torch.isfinite(d_eq)
        n_nz = int(pos_d.sum().item())
        d_inv = torch.where(pos_d, 1.0 / torch.where(pos_d, d_eq, torch.ones_like(d_eq)), torch.zeros_like(d_eq))
        g_raw = (at_r1 - (ridge * sol64)) if ridge > 0.0 else at_r1
        g_eq = g_raw * d_inv

        y_n = float(_safe_vec_norm(y_64.reshape(-1), dtype=torch.float64).item())
        ax_n = float(_safe_vec_norm(ax_64.reshape(-1), dtype=torch.float64).item())
        r1_nv = float(_safe_vec_norm(r1_64.reshape(-1), dtype=torch.float64).item())
        x_nv = float(_safe_vec_norm(sol64.reshape(-1), dtype=torch.float64).item())
        res_64 = math.hypot(r1_nv, damp * x_nv) if damp > 0.0 else r1_nv
        rel_res_64 = (res_64 / y_n) if (math.isfinite(res_64) and y_n > 0.0) else (0.0 if res_64 == 0.0 else float("inf"))
        g_inf = float(g_eq.abs().max().item()) if g_eq.numel() > 0 else 0.0
        g_norm = float(_safe_vec_norm(g_eq.reshape(-1), dtype=torch.float64).item())
        g_scale = max(res_64, 0.1 * (y_n + ax_n))
        all_fin = (
            math.isfinite(y_n)
            and math.isfinite(ax_n)
            and math.isfinite(res_64)
            and math.isfinite(g_inf)
            and math.isfinite(g_norm)
        )
        if y_n == 0.0:
            return (all_fin and res_64 <= 1e-12), res_64, rel_res_64
        if ref_res_64 is not None:
            res_match = res_64 <= max(1.005 * ref_res_64, ref_res_64 + 1e-3 * y_n)
            ok = all_fin and res_match and ((rel_res_64 <= 1e-3) or (g_inf <= 2e-4 * g_scale))
            return ok, res_64, rel_res_64
        jump_ok = True
        if rel_res_reported is not None and math.isfinite(rel_res_reported):
            jump_ok = res_64 <= max(1.01 * rel_res_reported * y_n, rel_res_reported * y_n + 1e-3 * y_n)
        compat_ok = rel_res_64 <= 1e-3
        cond_ok = (
            True
            if op_cond_upper is None
            else (math.isfinite(op_cond_upper) and op_cond_upper <= 1e5 and (op_cond_upper * (g_norm / y_n)) <= 1e-2)
        )
        incompat_ok = (
            res_64 > 0.0
            and g_inf <= 2e-4 * g_scale
            and g_norm <= 1e-3 * math.sqrt(float(max(1, n_nz))) * g_scale
            and cond_ok
        )
        return (all_fin and jump_ok and (compat_ok or incompat_ok)), res_64, rel_res_64


def _verify_clos3_b3_candidate_f64(
    w_s_in: torch.Tensor,
    b1_in: torch.Tensor,
    b2_in: torch.Tensor,
    sol_cand: torch.Tensor,
    m_g: Optional[torch.Tensor],
    m_s: Optional[torch.Tensor],
    g_left: Optional[torch.Tensor],
    s_right: Optional[torch.Tensor],
    ridge: float,
    device: torch.device,
    *,
    ref_res_64: Optional[float] = None,
    rel_res_reported: Optional[float] = None,
    op_cond_upper: Optional[float] = None,
) -> Tuple[bool, float, float]:
    """Verify a candidate Clos-3 ``B3`` solution in exact FP64 against the original unrounded inputs (B2!)."""
    with _no_autocast_ctx():
        sol64 = sol_cand.detach().to(device=device, dtype=torch.float64)
        if not bool(torch.isfinite(sol64).all().item()):
            return False, float("inf"), float("inf")
        w64 = _to_f64(w_s_in).to(device=device)
        b1_64 = _to_f64(b1_in).to(device=device)
        b2_64 = _to_f64(b2_in).to(device=device)
        b, a_mid, _ = b1_64.shape
        d_out, d_in = w64.shape
        a_out = d_out // b
        gl_eff = _factor_from_weight_or_gram(g_left, m_g, d_out, side="left", device=device, dtype=torch.float64)
        sr_eff = _factor_from_weight_or_gram(s_right, m_s, d_in, side="right", device=device, dtype=torch.float64)
        y_mat = torch.einsum("sij,jsq->isjq", b2_64, b1_64).reshape(b, a_mid, d_in)
        y_s = (y_mat if sr_eff is None else torch.matmul(y_mat, sr_eff.unsqueeze(0))).contiguous()
        w_s = w64 if sr_eff is None else (w64 @ sr_eff)
        m_in = int(y_s.shape[2])

        if gl_eff is None:
            y_64 = w_s
            ax_64 = torch.bmm(sol64, y_s).reshape(d_out, m_in)
            r1_64 = y_64 - ax_64
            at_r1 = torch.bmm(r1_64.reshape(b, a_out, m_in), y_s.transpose(1, 2))
            cn_64 = _safe_vec_norm(y_s, dim=2, dtype=torch.float64).unsqueeze(1).expand(b, a_out, a_mid)
        else:
            m_out = int(gl_eff.shape[0])
            gl_idp = gl_eff.reshape(m_out, b, a_out).permute(1, 0, 2).contiguous()
            ys_2d = y_s.reshape(b * a_mid, m_in)
            y_64 = gl_eff @ w_s
            ax_64 = torch.bmm(gl_idp, sol64).transpose(0, 1).contiguous().reshape(m_out, b * a_mid) @ ys_2d
            r1_64 = y_64 - ax_64
            tmp_u = (r1_64 @ ys_2d.transpose(0, 1)).reshape(m_out, b, a_mid).transpose(0, 1).contiguous()
            at_r1 = torch.bmm(gl_idp.transpose(1, 2), tmp_u)
            g_n = _safe_vec_norm(gl_idp, dim=1, dtype=torch.float64)
            ys_n = _safe_vec_norm(y_s, dim=2, dtype=torch.float64)
            cn_64 = _safe_pair_product(g_n.unsqueeze(2), ys_n.unsqueeze(1), dtype=torch.float64)

        damp = math.sqrt(ridge) if ridge > 0.0 else 0.0
        d_eq = torch.hypot(cn_64, torch.full_like(cn_64, damp)) if damp > 0.0 else cn_64
        pos_d = (d_eq > 0.0) & torch.isfinite(d_eq)
        n_nz = int(pos_d.sum().item())
        d_inv = torch.where(pos_d, 1.0 / torch.where(pos_d, d_eq, torch.ones_like(d_eq)), torch.zeros_like(d_eq))
        g_raw = (at_r1 - (ridge * sol64)) if ridge > 0.0 else at_r1
        g_eq = g_raw * d_inv

        y_n = float(_safe_vec_norm(y_64.reshape(-1), dtype=torch.float64).item())
        ax_n = float(_safe_vec_norm(ax_64.reshape(-1), dtype=torch.float64).item())
        r1_nv = float(_safe_vec_norm(r1_64.reshape(-1), dtype=torch.float64).item())
        x_nv = float(_safe_vec_norm(sol64.reshape(-1), dtype=torch.float64).item())
        res_64 = math.hypot(r1_nv, damp * x_nv) if damp > 0.0 else r1_nv
        rel_res_64 = (res_64 / y_n) if (math.isfinite(res_64) and y_n > 0.0) else (0.0 if res_64 == 0.0 else float("inf"))
        g_inf = float(g_eq.abs().max().item()) if g_eq.numel() > 0 else 0.0
        g_norm = float(_safe_vec_norm(g_eq.reshape(-1), dtype=torch.float64).item())
        g_scale = max(res_64, 0.1 * (y_n + ax_n))
        all_fin = (
            math.isfinite(y_n)
            and math.isfinite(ax_n)
            and math.isfinite(res_64)
            and math.isfinite(g_inf)
            and math.isfinite(g_norm)
        )
        if y_n == 0.0:
            return (all_fin and res_64 <= 1e-12), res_64, rel_res_64
        if ref_res_64 is not None:
            res_match = res_64 <= max(1.005 * ref_res_64, ref_res_64 + 1e-3 * y_n)
            ok = all_fin and res_match and ((rel_res_64 <= 1e-3) or (g_inf <= 2e-4 * g_scale))
            return ok, res_64, rel_res_64
        jump_ok = True
        if rel_res_reported is not None and math.isfinite(rel_res_reported):
            jump_ok = res_64 <= max(1.01 * rel_res_reported * y_n, rel_res_reported * y_n + 1e-3 * y_n)
        compat_ok = rel_res_64 <= 1e-3
        cond_ok = (
            True
            if op_cond_upper is None
            else (math.isfinite(op_cond_upper) and op_cond_upper <= 1e5 and (op_cond_upper * (g_norm / y_n)) <= 1e-2)
        )
        incompat_ok = (
            res_64 > 0.0
            and g_inf <= 2e-4 * g_scale
            and g_norm <= 1e-3 * math.sqrt(float(max(1, n_nz))) * g_scale
            and cond_ok
        )
        return (all_fin and jump_ok and (compat_ok or incompat_ok)), res_64, rel_res_64


def clos3_weighted_ls_b2(
    w: torch.Tensor,
    b1: torch.Tensor,
    b3: torch.Tensor,
    *,
    g_left: Optional[torch.Tensor] = None,
    s_right: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
    direct_max_vars: int = 1024,
    solver_dtype: Optional[torch.dtype] = None,
    use_megakernel: bool = True,
) -> torch.Tensor:
    """Exact Lean ``clos3_weighted_leastSquares_optimal`` least-squares solve for ``B2``.

    Solves ``min_{B2} ||G_left (closDense(B1, B2, B3) - W) S_right||_F^2`` globally.
    Runs with autocast disabled (B6), dispatches Family A SM 7.5 megakernels or pre-reshaped
    cuBLAS/BLAS ``bmm + matmul``, verifies FP32 solutions in exact FP64 against the original
    factors, and escalates ill-conditioned direct or LSQR solves to same-device FP64 (keeping
    FP64 if casting back to FP32 degrades accuracy, B2/B3).
    """
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    dt = torch.float64 if solver_dtype is None else solver_dtype
    device = w.device

    def _retry_b2_f64() -> torch.Tensor:
        _bump_solver_stat("fp64_fallback_count")
        sol64 = clos3_weighted_ls_b2(
            w, b1, b3, g_left=g_left, s_right=s_right, ridge=r_val,
            direct_max_vars=direct_max_vars, solver_dtype=torch.float64, use_megakernel=use_megakernel,
        )
        _, ref_res, _ = _verify_clos3_b2_candidate_f64(w, b1, b3, sol64, g_left, s_right, r_val, device)
        sol_cast = sol64.to(dtype=torch.float32)
        cast_ok, _, _ = _verify_clos3_b2_candidate_f64(
            w, b1, b3, sol_cast, g_left, s_right, r_val, device, ref_res_64=ref_res
        )
        return sol_cast if cast_ok else sol64

    with _no_autocast_ctx():
        wd = _to_solver(w, dtype=dt, device=device)
        b1_d = _to_solver(b1, dtype=dt, device=device)
        b3_d = _to_solver(b3, dtype=dt, device=device)
        _validate_finite(wd, "w")
        _validate_finite(b1_d, "b1")
        _validate_finite(b3_d, "b3")
        b, a_mid, a_in = b1_d.shape
        a_out = b3_d.shape[1]

        if g_left is None and s_right is None:
            w_blk = wd.reshape(b, a_out, b, a_in)
            a_blk = torch.einsum("ips,jsq->ijpqs", b3_d, b1_d).reshape(b, b, a_out * a_in, a_mid)
            y_blk = w_blk.permute(0, 2, 1, 3).reshape(b, b, a_out * a_in, 1)
            try:
                sol = _solve_design_lstsq_equilibrated(a_blk, y_blk, ridge=r_val, solver_dtype=dt).squeeze(-1)
                sol_out = sol.permute(2, 0, 1).contiguous()
            except RuntimeError:
                if dt == torch.float32:
                    return _retry_b2_f64()
                raise
            if dt == torch.float32:
                ok_64, _, _ = _verify_clos3_b2_candidate_f64(w, b1, b3, sol_out, None, None, r_val, device)
                if not ok_64:
                    return _retry_b2_f64()
            return sol_out

        d_out = b * a_out
        d_in = b * a_in
        gl_eff = _factor_from_weight_or_gram(g_left, None, d_out, side="left", device=device, dtype=dt)
        sr_eff = _factor_from_weight_or_gram(s_right, None, d_in, side="right", device=device, dtype=dt)
        if gl_eff is None and sr_eff is None:
            w_blk = wd.reshape(b, a_out, b, a_in)
            a_blk = torch.einsum("ips,jsq->ijpqs", b3_d, b1_d).reshape(b, b, a_out * a_in, a_mid)
            y_blk = w_blk.permute(0, 2, 1, 3).reshape(b, b, a_out * a_in, 1)
            try:
                sol = _solve_design_lstsq_equilibrated(a_blk, y_blk, ridge=r_val, solver_dtype=dt).squeeze(-1)
                sol_out = sol.permute(2, 0, 1).contiguous()
            except RuntimeError:
                if dt == torch.float32:
                    return _retry_b2_f64()
                raise
            if dt == torch.float32:
                ok_64, _, _ = _verify_clos3_b2_candidate_f64(w, b1, b3, sol_out, g_left, s_right, r_val, device)
                if not ok_64:
                    return _retry_b2_f64()
            return sol_out

        gl = gl_eff if gl_eff is not None else torch.eye(d_out, dtype=dt, device=device)
        sr = sr_eff if sr_eff is not None else torch.eye(d_in, dtype=dt, device=device)
        m_out = int(gl.shape[0])
        m_in = int(sr.shape[1])

        # Unsquared weighted design factors: NEVER form G^T G or S S^T!
        gl_blk = gl.reshape(m_out, b, a_out)
        sr_blk = sr.reshape(b, a_in, m_in)
        b3_g = torch.einsum("dip,ips->ids", gl_blk, b3_d).contiguous()  # [b, m_out, a_mid]
        b1_s = torch.einsum("jsq,jqn->jsn", b1_d, sr_blk).contiguous()  # [b, a_mid, m_in]
        y_des_mat = (gl @ wd) @ sr  # [m_out, m_in]

        n_vars = a_mid * b * b
        design_rows = m_out * m_in + (n_vars if r_val > 0.0 else 0)
        if n_vars <= direct_max_vars and (design_rows * n_vars) <= 8_000_000:
            a_des = torch.einsum("ids,jsn->dnsij", b3_g, b1_s).reshape(m_out * m_in, n_vars)
            y_des = y_des_mat.reshape(m_out * m_in, 1)
            try:
                sol = _solve_design_lstsq_equilibrated(a_des, y_des, ridge=r_val, solver_dtype=dt).squeeze(-1)
                sol_out = sol.reshape(a_mid, b, b)
            except RuntimeError:
                if dt == torch.float32:
                    return _retry_b2_f64()
                raise
            if dt == torch.float32:
                ok_64, _, _ = _verify_clos3_b2_candidate_f64(w, b1, b3, sol_out, g_left, s_right, r_val, device)
                if not ok_64:
                    return _retry_b2_f64()
            return sol_out

        # Matrix-free column-equilibrated LSQR via Family A SM 7.5 megakernel (FP32/FP64 CUDA) or pre-reshaped bmm+matmul (B9!)
        mk = _try_import_v70_megakernel(use_megakernel and (dt in (torch.float32, torch.float64)), device)
        mk_mv = None if mk is None else getattr(mk, "v70_clos3_lsqr_matvec_cuda", None)
        mk_rmv = None if mk is None else getattr(mk, "v70_clos3_lsqr_rmatvec_cuda", None)
        if callable(mk_mv) and callable(mk_rmv):
            def matvec_b2(x_var: torch.Tensor) -> torch.Tensor:
                _bump_solver_stat("megakernel_dispatches")
                return mk_mv(b3_g, b1_s, x_var.contiguous())

            def rmatvec_b2(u_mat: torch.Tensor) -> torch.Tensor:
                _bump_solver_stat("megakernel_dispatches")
                return mk_rmv(b3_g, b1_s, u_mat.contiguous())
        else:
            b3_g_sdi = b3_g.permute(2, 1, 0).contiguous()  # [a_mid, m_out, b]
            b3_g_sid = b3_g_sdi.transpose(1, 2).contiguous()  # [a_mid, b, m_out]
            b1_s_2d = b1_s.permute(1, 0, 2).contiguous().reshape(a_mid * b, m_in)
            b1_s_2d_t = b1_s_2d.transpose(0, 1).contiguous()

            def matvec_b2(x_var: torch.Tensor) -> torch.Tensor:
                tmp_sdj = torch.bmm(b3_g_sdi, x_var)  # [a_mid, m_out, b]
                return tmp_sdj.transpose(0, 1).contiguous().reshape(m_out, a_mid * b) @ b1_s_2d

            def rmatvec_b2(u_mat: torch.Tensor) -> torch.Tensor:
                tmp_sdj = (u_mat @ b1_s_2d_t).reshape(m_out, a_mid, b).transpose(0, 1).contiguous()
                return torch.bmm(b3_g_sid, tmp_sdj)

        l3_norms = _safe_vec_norm(b3_g, dim=1, dtype=dt)  # [b, a_mid]
        r1_norms = _safe_vec_norm(b1_s, dim=2, dtype=dt)  # [b, a_mid]
        col_norms = _safe_pair_product(
            l3_norms.transpose(0, 1).unsqueeze(2),
            r1_norms.transpose(0, 1).unsqueeze(1),
            dtype=dt,
        )  # [a_mid, b, b]

        op_cond_b2 = _clos3_b2_combined_cond_upper(gl, sr, b1_d, b3_d, col_norms, ridge=r_val, solver_dtype=dt)

        sol_lsqr, conv, rel_res, rel_nres = _solve_lsqr_equilibrated_checked(
            matvec_b2,
            rmatvec_b2,
            y_des_mat,
            col_norms,
            ridge=r_val,
            max_iters=max(500, min(2 * n_vars, 3000)),
            operator_cond_upper=op_cond_b2,
            solver_dtype=dt,
        )
        if dt == torch.float32:
            if conv:
                ok_64, _, _ = _verify_clos3_b2_candidate_f64(
                    w, b1, b3, sol_lsqr, g_left, s_right, r_val, device,
                    rel_res_reported=rel_res, op_cond_upper=op_cond_b2,
                )
                if ok_64:
                    return sol_lsqr
            return _retry_b2_f64()
        if not conv:
            raise RuntimeError(
                f"clos3_weighted_ls_b2 LSQR failed to converge for n_vars={n_vars} "
                f"(rel_res={rel_res:.3e}, rel_normal_res={rel_nres:.3e})"
            )
        return sol_lsqr


def _clos3_weighted_ls_b3(
    w_s_in: torch.Tensor,
    b1_in: torch.Tensor,
    b2_in: torch.Tensor,
    *,
    m_g: Optional[torch.Tensor] = None,
    m_s: Optional[torch.Tensor] = None,
    g_left: Optional[torch.Tensor] = None,
    s_right: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
    direct_max_vars: int = 1024,
    solver_dtype: Optional[torch.dtype] = None,
    use_megakernel: bool = True,
) -> torch.Tensor:
    """Exact conditional weighted least-squares update for ``B3`` holding ``(B1, B2)`` fixed (zero condition squaring!)."""
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    dt = w_s_in.dtype if solver_dtype is None else solver_dtype
    device = w_s_in.device

    def _retry_b3_f64() -> torch.Tensor:
        _bump_solver_stat("fp64_fallback_count")
        sol64 = _clos3_weighted_ls_b3(
            w_s_in, b1_in, b2_in, m_g=m_g, m_s=m_s, g_left=g_left, s_right=s_right, ridge=r_val,
            direct_max_vars=direct_max_vars, solver_dtype=torch.float64, use_megakernel=use_megakernel,
        )
        _, ref_res, _ = _verify_clos3_b3_candidate_f64(
            w_s_in, b1_in, b2_in, sol64, m_g, m_s, g_left, s_right, r_val, device
        )
        sol_cast = sol64.to(dtype=torch.float32)
        cast_ok, _, _ = _verify_clos3_b3_candidate_f64(
            w_s_in, b1_in, b2_in, sol_cast, m_g, m_s, g_left, s_right, r_val, device, ref_res_64=ref_res
        )
        return sol_cast if cast_ok else sol64

    with _no_autocast_ctx():
        wd = _to_solver(w_s_in, dtype=dt, device=device)
        b1_d = _to_solver(b1_in, dtype=dt, device=device)
        b2_d = _to_solver(b2_in, dtype=dt, device=device)
        b, a_mid, a_in = b1_d.shape
        d_out, d_in = wd.shape
        a_out = d_out // b

        gl_eff = _factor_from_weight_or_gram(g_left, m_g, d_out, side="left", device=device, dtype=dt)
        sr_eff = _factor_from_weight_or_gram(s_right, m_s, d_in, side="right", device=device, dtype=dt)

        y_mat = torch.einsum("sij,jsq->isjq", b2_d, b1_d).reshape(b, a_mid, d_in)
        y_s = (y_mat if sr_eff is None else torch.matmul(y_mat, sr_eff.unsqueeze(0))).contiguous()  # [b, a_mid, m_in]
        w_s = wd if sr_eff is None else (wd @ sr_eff)  # [d_out, m_in]
        m_in = int(y_s.shape[2])

        if gl_eff is None:
            w_row = w_s.reshape(b, a_out, m_in)
            try:
                sol_t = _solve_design_lstsq_equilibrated(
                    y_s.transpose(1, 2), w_row.transpose(1, 2), ridge=r_val, solver_dtype=dt
                )  # [b, a_mid, a_out]
                sol_out = sol_t.transpose(1, 2).contiguous()
            except RuntimeError:
                if dt == torch.float32:
                    return _retry_b3_f64()
                raise
            if dt == torch.float32:
                ok_64, _, _ = _verify_clos3_b3_candidate_f64(
                    w_s_in, b1_in, b2_in, sol_out, m_g, m_s, g_left, s_right, r_val, device
                )
                if not ok_64:
                    return _retry_b3_f64()
            return sol_out

        m_out = int(gl_eff.shape[0])
        gl_blk = gl_eff.reshape(m_out, b, a_out).contiguous()
        t_des = gl_eff @ w_s  # [m_out, m_in]
        n_vars = b * a_out * a_mid
        design_rows = m_out * m_in + (n_vars if r_val > 0.0 else 0)
        if n_vars <= direct_max_vars and (design_rows * n_vars) <= 8_000_000:
            a_des = torch.einsum("dip,isn->dnips", gl_blk, y_s).reshape(m_out * m_in, n_vars)
            y_des = t_des.reshape(m_out * m_in, 1)
            try:
                sol = _solve_design_lstsq_equilibrated(a_des, y_des, ridge=r_val, solver_dtype=dt).squeeze(-1)
                sol_out = sol.reshape(b, a_out, a_mid)
            except RuntimeError:
                if dt == torch.float32:
                    return _retry_b3_f64()
                raise
            if dt == torch.float32:
                ok_64, _, _ = _verify_clos3_b3_candidate_f64(
                    w_s_in, b1_in, b2_in, sol_out, m_g, m_s, g_left, s_right, r_val, device
                )
                if not ok_64:
                    return _retry_b3_f64()
            return sol_out

        # Matrix-free column-equilibrated LSQR via Family A SM 7.5 megakernel (FP32/FP64 CUDA) or pre-reshaped bmm+matmul (B9!)
        mk = _try_import_v70_megakernel(use_megakernel and (dt in (torch.float32, torch.float64)), device)
        mk_mv = None if mk is None else getattr(mk, "v70_clos3_b3_lsqr_matvec_cuda", None)
        mk_rmv = None if mk is None else getattr(mk, "v70_clos3_b3_lsqr_rmatvec_cuda", None)
        if callable(mk_mv) and callable(mk_rmv):
            def matvec_b3(x_var: torch.Tensor) -> torch.Tensor:
                _bump_solver_stat("megakernel_dispatches")
                return mk_mv(gl_blk, y_s, x_var.contiguous())

            def rmatvec_b3(u_mat: torch.Tensor) -> torch.Tensor:
                _bump_solver_stat("megakernel_dispatches")
                return mk_rmv(gl_blk, y_s, u_mat.contiguous())
        else:
            gl_idp = gl_blk.permute(1, 0, 2).contiguous()  # [b, m_out, a_out]
            gl_ipd = gl_idp.transpose(1, 2).contiguous()  # [b, a_out, m_out]
            ys_2d = y_s.reshape(b * a_mid, m_in)
            ys_2d_t = ys_2d.transpose(0, 1).contiguous()

            def matvec_b3(x_var: torch.Tensor) -> torch.Tensor:
                tmp_ids = torch.bmm(gl_idp, x_var)  # [b, m_out, a_mid]
                return tmp_ids.transpose(0, 1).contiguous().reshape(m_out, b * a_mid) @ ys_2d

            def rmatvec_b3(u_mat: torch.Tensor) -> torch.Tensor:
                tmp_ids = (u_mat @ ys_2d_t).reshape(m_out, b, a_mid).transpose(0, 1).contiguous()
                return torch.bmm(gl_ipd, tmp_ids)

        g_norms = _safe_vec_norm(gl_blk, dim=0, dtype=dt)  # [b, a_out]
        ys_norms = _safe_vec_norm(y_s, dim=2, dtype=dt)  # [b, a_mid]
        col_norms = _safe_pair_product(g_norms.unsqueeze(2), ys_norms.unsqueeze(1), dtype=dt)  # [b, a_out, a_mid]

        op_cond_b3 = _clos3_b3_combined_cond_upper(gl_eff, y_s, g_norms, ys_norms, col_norms, ridge=r_val, solver_dtype=dt)

        sol_lsqr, conv, rel_res, rel_nres = _solve_lsqr_equilibrated_checked(
            matvec_b3,
            rmatvec_b3,
            t_des,
            col_norms,
            ridge=r_val,
            max_iters=max(500, min(2 * n_vars, 3000)),
            operator_cond_upper=op_cond_b3,
            solver_dtype=dt,
        )
        if dt == torch.float32:
            if conv:
                ok_64, _, _ = _verify_clos3_b3_candidate_f64(
                    w_s_in, b1_in, b2_in, sol_lsqr, m_g, m_s, g_left, s_right, r_val, device,
                    rel_res_reported=rel_res, op_cond_upper=op_cond_b3,
                )
                if ok_64:
                    return sol_lsqr
            return _retry_b3_f64()
        if not conv:
            raise RuntimeError(
                f"_clos3_weighted_ls_b3 LSQR failed to converge for n_vars={n_vars} "
                f"(rel_res={rel_res:.3e}, rel_normal_res={rel_nres:.3e})"
            )
        return sol_lsqr


def _clos3_weighted_ls_b1(
    w_in: torch.Tensor,
    b2_in: torch.Tensor,
    b3_in: torch.Tensor,
    *,
    m_g: Optional[torch.Tensor] = None,
    m_s: Optional[torch.Tensor] = None,
    g_left: Optional[torch.Tensor] = None,
    s_right: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
    direct_max_vars: int = 1024,
    solver_dtype: Optional[torch.dtype] = None,
    use_megakernel: bool = True,
) -> torch.Tensor:
    """Exact conditional weighted least-squares update for ``B1`` holding ``(B2, B3)`` fixed."""
    with _no_autocast_ctx():
        b3_t = b3_in.transpose(1, 2).contiguous()  # [b, a_mid, a_out]
        b2_t = b2_in.transpose(1, 2).contiguous()  # [a_mid, b, b]
        gl_t = None if s_right is None else s_right.transpose(0, 1).contiguous()
        sr_t = None if g_left is None else g_left.transpose(0, 1).contiguous()
        b1_t = _clos3_weighted_ls_b3(
            w_in.transpose(0, 1).contiguous(),
            b3_t,
            b2_t,
            m_g=m_s,
            m_s=m_g,
            g_left=gl_t,
            s_right=sr_t,
            ridge=ridge,
            direct_max_vars=direct_max_vars,
            solver_dtype=solver_dtype,
            use_megakernel=use_megakernel,
        )
        return b1_t.transpose(1, 2).contiguous()


def _clos3_svd_init(
    w_in: torch.Tensor,
    b: int,
    a_mid: int,
    *,
    solver_dtype: Optional[torch.dtype] = None,
    use_megakernel: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic batched block-SVD initializer supporting both square and rectangular Clos-3."""
    with _no_autocast_ctx():
        dt = w_in.dtype if solver_dtype is None else solver_dtype
        wd = _to_solver(w_in, dtype=dt)
        d_out, d_in = wd.shape
        a_out = d_out // b
        a_in = d_in // b
        device = wd.device
        w_row = wd.reshape(b, a_out, d_in)
        w_col = wd.reshape(d_out, b, a_in).permute(1, 0, 2).contiguous()

        b3 = torch.zeros((b, a_out, a_mid), dtype=dt, device=device)
        b1 = torch.zeros((b, a_mid, a_in), dtype=dt, device=device)

        u_all, _, _ = torch.linalg.svd(w_row, full_matrices=False)
        k3 = min(a_mid, int(u_all.shape[2]))
        b3[:, :, :k3] = u_all[:, :, :k3]
        if k3 < a_mid:
            for s in range(k3, a_mid):
                b3[:, s % a_out, s] = 1.0

        _, _, vh_all = torch.linalg.svd(w_col, full_matrices=False)
        k1 = min(a_mid, int(vh_all.shape[1]))
        b1[:, :k1, :] = vh_all[:, :k1, :]
        if k1 < a_mid:
            for s in range(k1, a_mid):
                b1[:, s, s % a_in] = 1.0

        init_ridge = 1e-6 if dt == torch.float32 else 1e-13
        b2 = clos3_weighted_ls_b2(wd, b1, b3, ridge=init_ridge, solver_dtype=dt, use_megakernel=use_megakernel)
        if b2.dtype != dt:
            b1 = b1.to(dtype=b2.dtype)
            b3 = b3.to(dtype=b2.dtype)
        return _balance_clos3_factors(b1, b2, b3)


def clos3_cross_ratio_init(
    w: torch.Tensor,
    a: int,
    b: int,
    *,
    a_mid: Optional[int] = None,
    pivot_tol: float = 1e-8,
    seed: int = 70,
    solver_dtype: Optional[torch.dtype] = None,
    use_megakernel: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Constructive initializer implementing Lean ``clos3_nonsingular_crossRatio_iff``."""
    with _no_autocast_ctx():
        return _clos3_cross_ratio_init_impl(
            w, a, b, a_mid=a_mid, pivot_tol=pivot_tol, seed=seed,
            solver_dtype=solver_dtype, use_megakernel=use_megakernel,
        )


def _clos3_cross_ratio_init_impl(
    w: torch.Tensor,
    a: int,
    b: int,
    *,
    a_mid: Optional[int] = None,
    pivot_tol: float = 1e-8,
    seed: int = 70,
    solver_dtype: Optional[torch.dtype] = None,
    use_megakernel: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    dt = torch.float64 if solver_dtype is None else solver_dtype
    wd = _to_solver(w, dtype=dt)
    _validate_finite(wd, "clos3_target_w")
    d_out, d_in = wd.shape
    if d_out % b != 0 or d_in % b != 0:
        raise ValueError(f"Shape {tuple(wd.shape)} is not divisible by b={b}")
    a_out = d_out // b
    a_in = d_in // b
    a_m = a if a_mid is None else int(a_mid)
    device = wd.device

    if b == 1:
        u_s, s_s, vh_s = torch.linalg.svd(wd, full_matrices=False)
        k = min(a_m, s_s.numel())
        b3 = torch.zeros((1, a_out, a_m), dtype=dt, device=device)
        b1 = torch.zeros((1, a_m, a_in), dtype=dt, device=device)
        b2 = torch.zeros((a_m, 1, 1), dtype=dt, device=device)
        b3[0, :, :k] = u_s[:, :k]
        b1[0, :k, :] = vh_s[:k, :]
        b2[:k, 0, 0] = s_s[:k]
        b1, b2, b3 = _balance_clos3_factors(b1, b2, b3)
        return b1, b2, b3, {"method": "svd_b1", "commutator_norm": 0.0}

    # Always compute SVD fallback candidate
    svd_b1, svd_b2, svd_b3 = _clos3_svd_init(wd, b, a_m, solver_dtype=dt, use_megakernel=use_megakernel)
    svd_err = float(torch.linalg.norm(wd - clos_dense(svd_b1, svd_b2, svd_b3)).item())

    if not (a_out == a_in == a_m == a):
        return svd_b1, svd_b2, svd_b3, {"method": "block_svd_rect", "init_frob_err": svd_err}

    w_blk = wd.reshape(b, a, b, a).permute(0, 2, 1, 3).contiguous()  # [b, b, a, a]
    # Batched smallest singular value across all b x b blocks (zero per-block GPU sync loop!)
    smin_grid = torch.linalg.svdvals(w_blk)[:, :, -1]

    row_mins = smin_grid.min(dim=1).values
    col_mins = smin_grid.min(dim=0).values
    score_grid = torch.minimum(row_mins.unsqueeze(1), col_mins.unsqueeze(0))
    flat_best = int(torch.argmax(score_grid).item())
    best_pivot = (flat_best // b, flat_best % b)
    best_score = float(score_grid[best_pivot[0], best_pivot[1]].item())

    w_scale = float(torch.linalg.norm(wd).item()) / max(1.0, float(b) * math.sqrt(float(a)))
    if best_score <= pivot_tol * max(1.0, w_scale):
        return svd_b1, svd_b2, svd_b3, {
            "method": "block_svd_singular_pivot",
            "pivot_smin": best_score,
            "init_frob_err": svd_err,
        }

    i0, j0 = best_pivot
    w_i0_j0 = w_blk[i0, j0]
    try:
        wi0_inv = [torch.linalg.inv(w_blk[i, j0]) for i in range(b)]
        w0j_inv = [torch.linalg.inv(w_blk[i0, j]) for j in range(b)]
    except RuntimeError:
        return svd_b1, svd_b2, svd_b3, {"method": "block_svd_inv_fail", "init_frob_err": svd_err}

    # Cross-ratio operators K_{i,j} = W_{i,j0}^{-1} W_{i,j} W_{i0,j}^{-1} W_{i0,j0}
    k_ops: List[torch.Tensor] = []
    k_grid: List[List[torch.Tensor]] = [[None] * b for _ in range(b)]  # type: ignore[list-item]
    for i in range(b):
        for j in range(b):
            k_ij = wi0_inv[i] @ w_blk[i, j] @ w0j_inv[j] @ w_i0_j0
            k_grid[i][j] = k_ij
            if i != i0 and j != j0:
                k_ops.append(k_ij)

    # Measure commutator defect max ||[K_p, K_q]||_F (capped O(b^2) when many blocks exist)
    comm_max = 0.0
    k_scale = max([1.0] + [float(torch.linalg.norm(op).item()) for op in k_ops])
    if len(k_ops) <= 32:
        for p_idx in range(len(k_ops)):
            for q_idx in range(p_idx + 1, len(k_ops)):
                comm = k_ops[p_idx] @ k_ops[q_idx] - k_ops[q_idx] @ k_ops[p_idx]
                comm_max = max(comm_max, float(torch.linalg.norm(comm).item()))
    else:
        for p_idx in range(len(k_ops)):
            comm = k_ops[p_idx] @ k_ops[0] - k_ops[0] @ k_ops[p_idx]
            comm_max = max(comm_max, float(torch.linalg.norm(comm).item()))

    # Form deterministic random linear combination to split repeated eigenvalues
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    weights = torch.randn(max(1, len(k_ops)), generator=gen, dtype=torch.float64)
    if k_ops:
        k_comb = torch.zeros((a, a), dtype=dt, device=device)
        for idx, k_op in enumerate(k_ops):
            k_comb = k_comb + float(weights[idx].item()) * k_op
    else:
        k_comb = torch.eye(a, dtype=dt, device=device)

    candidates: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
    # Candidate A: exact real eigenvectors of K_comb (exact whenever simultaneously real-diagonalizable!)
    try:
        eigvals, eigvecs = torch.linalg.eig(k_comb)
        max_imag = float(eigvals.imag.abs().max().item())
        max_real = max(1.0, float(eigvals.real.abs().max().item()))
        if max_imag <= (1e-4 if dt == torch.float32 else 1e-6) * max_real:
            v_real = eigvecs.real
            col_norms = torch.linalg.vector_norm(v_real, dim=0).clamp(min=1e-12)
            v_real = v_real / col_norms.unsqueeze(0)
            s_vals_v = torch.linalg.svdvals(v_real)
            if float(s_vals_v[-1].item()) > (1e-5 if dt == torch.float32 else 1e-9) * float(s_vals_v[0].item()):
                s_mat = torch.linalg.inv(v_real)
                candidates.append(("cross_ratio_eig", s_mat, v_real))
    except RuntimeError:
        pass

    # Candidate B: symmetric part eigenvectors (always real & orthogonal; approximate fallback!)
    _, q_sym = torch.linalg.eigh(0.5 * (k_comb + k_comb.transpose(0, 1)))
    candidates.append(("cross_ratio_sym", q_sym.transpose(0, 1), q_sym))

    w_frob = max(1.0, float(torch.linalg.norm(wd).item()))
    best_b1, best_b2, best_b3 = svd_b1, svd_b2, svd_b3
    best_err = svd_err
    best_method = "block_svd"
    best_sim_diag_err = float("inf")

    for cand_kind, s_mat, s_inv in candidates:
        b3_c = torch.stack([w_blk[i, j0] @ s_inv for i in range(b)], dim=0)
        b1_c = torch.stack([s_mat @ w0j_inv[j0] @ w_blk[i0, j] for j in range(b)], dim=0)
        b2_c = torch.zeros((a, b, b), dtype=dt, device=device)
        sim_diag_err = 0.0
        for i in range(b):
            for j in range(b):
                sim_ij = s_mat @ k_grid[i][j] @ s_inv
                diag_ij = torch.diagonal(sim_ij)
                b2_c[:, i, j] = diag_ij
                off_ij = sim_ij - torch.diag(diag_ij)
                op_norm_ij = max(1.0, float(torch.linalg.norm(sim_ij).item()))
                sim_diag_err = max(sim_diag_err, float(torch.linalg.norm(off_ij).item()) / op_norm_ij)
        b1_c, b2_c, b3_c = _balance_clos3_factors(b1_c, b2_c, b3_c)
        err_c = float(torch.linalg.norm(wd - clos_dense(b1_c, b2_c, b3_c)).item())
        if err_c < best_err:
            best_err = err_c
            best_b1, best_b2, best_b3 = b1_c, b2_c, b3_c
            best_sim_diag_err = sim_diag_err
            is_verified_exact = (
                cand_kind == "cross_ratio_eig"
                and err_c <= 1e-10 * w_frob
                and sim_diag_err <= 1e-10
                and comm_max <= 1e-9 * k_scale
            )
            if is_verified_exact:
                best_method = "cross_ratio_exact"
            elif cand_kind == "cross_ratio_eig":
                best_method = "cross_ratio_eig_approx"
            else:
                best_method = "cross_ratio_sym"

    return best_b1, best_b2, best_b3, {
        "method": best_method,
        "pivot": best_pivot,
        "pivot_smin": best_score,
        "commutator_norm": comm_max,
        "sim_diag_offdiag_rel": best_sim_diag_err,
        "init_frob_err": best_err,
    }


def _weighted_frob_loss(
    diff: torch.Tensor,
    g_left: Optional[torch.Tensor],
    s_right: Optional[torch.Tensor],
) -> float:
    """Compute ``||G_left @ diff @ S_right||_F^2`` natively in ``diff.dtype``."""
    d = diff
    if g_left is not None:
        d = g_left @ d
    if s_right is not None:
        d = d @ s_right
    return float((d * d).sum(dtype=torch.float64).item())


def _clos3_weighted_err_sq(
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    w_tgt: torch.Tensor,
    g_left: Optional[torch.Tensor],
    s_right: Optional[torch.Tensor],
    *,
    mk: Any = None,
) -> float:
    """Compute ``||G_left @ (closDense(b1, b2, b3) - w_tgt) @ S_right||_F^2``, using fused Family A megakernel on CUDA."""
    with _no_autocast_ctx():
        if mk is not None and w_tgt.is_cuda and w_tgt.dtype in (torch.float32, torch.float64):
            fn = getattr(mk, "v70_clos3_reconstruct_err_cuda", None)
            if callable(fn):
                gl_c = None if g_left is None else g_left.contiguous()
                sr_c = None if s_right is None else s_right.contiguous()
                _bump_solver_stat("megakernel_dispatches")
                out_v = fn(
                    b1.contiguous(), b2.contiguous(), b3.contiguous(), w_tgt.contiguous(), gl_c, sr_c, return_dense=False
                )
                return float(out_v.item()) if isinstance(out_v, torch.Tensor) else float(out_v)
        return _weighted_frob_loss(clos_dense(b1, b2, b3) - w_tgt, g_left, s_right)


def project_dense_to_clos3(
    w: torch.Tensor,
    a: int,
    b: int,
    *,
    a_mid: Optional[int] = None,
    g_left: Optional[torch.Tensor] = None,
    s_right: Optional[torch.Tensor] = None,
    init_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    max_norm: Optional[float] = None,
    n_iters: int = 20,
    ridge: float = 0.0,
    tol: float = 1e-12,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Bounded-factor alternating weighted least-squares projection ``Dense -> Clos-3``.

    Runs natively on ``compute_device`` in ``solver_dtype`` (default FP32 on CUDA, FP64 on CPU)
    with autocast disabled (B6), dispatches Family A SM 7.5 megakernels on CUDA, and escalates
    any ill-conditioned single layer to FP64 from the original unrounded inputs if FP32 cannot
    accurately solve or represent its factors (B2/B3).
    """
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    if max_norm is not None:
        _validate_finite_scalar(max_norm, "max_norm", min_val=0.0, strict_min=True)
    orig_dev = w.device
    work_dev = _resolve_compute_device(compute_device, orig_dev)
    work_dt = (
        torch.float64
        if (solver_dtype is None and compute_device is None)
        else _resolve_solver_dtype(solver_dtype, work_dev)
    )
    use_mk = (work_dev.type == "cuda") if use_megakernel is None else bool(use_megakernel)
    mk = _try_import_v70_megakernel(use_mk and (work_dt in (torch.float32, torch.float64)), work_dev)
    tol_eff = max(float(tol), 1e-5) if work_dt == torch.float32 else float(tol)

    def _escalate_layer_f64() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        _bump_solver_stat("fp64_fallback_count")
        f1, f2, f3, inf64 = project_dense_to_clos3(
            w, a, b, a_mid=a_mid, g_left=g_left, s_right=s_right, init_factors=init_factors,
            max_norm=max_norm, n_iters=n_iters, ridge=r_val, tol=tol,
            compute_device=work_dev, solver_dtype=torch.float64, use_megakernel=use_mk,
        )
        inf64["fp64_fallback"] = True
        return f1, f2, f3, inf64

    with _no_autocast_ctx():
        wd = _to_solver(w, dtype=work_dt, device=work_dev)
        _validate_finite(wd, "w")
        gld = None if g_left is None else _to_solver(g_left, dtype=work_dt, device=work_dev)
        srd = None if s_right is None else _to_solver(s_right, dtype=work_dt, device=work_dev)
        if gld is not None:
            _validate_finite(gld, "g_left")
        if srd is not None:
            _validate_finite(srd, "s_right")
        a_m = a if a_mid is None else int(a_mid)

        def _factors_within_cap(f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor) -> bool:
            if max_norm is None:
                return True
            for fac in (f1, f2, f3):
                if fac.numel() == 0:
                    continue
                sv = torch.linalg.svdvals(fac)
                if sv.shape[-1] > 0 and float(sv[:, 0].max().item()) > max_norm:
                    return False
            return True

        best_b1 = best_b2 = best_b3 = None
        best_loss = float("inf")
        if init_factors is not None:
            b1 = _to_solver(init_factors[0], dtype=work_dt, device=work_dev)
            b2 = _to_solver(init_factors[1], dtype=work_dt, device=work_dev)
            b3 = _to_solver(init_factors[2], dtype=work_dt, device=work_dev)
            init_info: Dict[str, Any] = {"method": "warm_start"}
            if _factors_within_cap(b1, b2, b3):
                best_b1, best_b2, best_b3 = b1.clone(), b2.clone(), b3.clone()
                best_loss = _clos3_weighted_err_sq(b1, b2, b3, wd, gld, srd, mk=mk)
        else:
            try:
                b1, b2, b3, init_info = clos3_cross_ratio_init(wd, a, b, a_mid=a_m, solver_dtype=work_dt, use_megakernel=use_mk)
            except RuntimeError:
                if work_dt == torch.float32:
                    return _escalate_layer_f64()
                raise
            if work_dt == torch.float32 and (b1.dtype != work_dt or b2.dtype != work_dt or b3.dtype != work_dt):
                return _escalate_layer_f64()

        b1, b2, b3 = _balance_clos3_factors(b1, b2, b3, max_norm=max_norm)
        cand_loss0 = _clos3_weighted_err_sq(b1, b2, b3, wd, gld, srd, mk=mk)
        if cand_loss0 < best_loss:
            best_loss = cand_loss0
            best_b1, best_b2, best_b3 = b1.clone(), b2.clone(), b3.clone()

        try:
            b2_ls = clos3_weighted_ls_b2(wd, b1, b3, g_left=gld, s_right=srd, ridge=r_val, solver_dtype=work_dt, use_megakernel=use_mk)
        except RuntimeError:
            if work_dt == torch.float32:
                return _escalate_layer_f64()
            raise
        if work_dt == torch.float32 and b2_ls.dtype != work_dt:
            return _escalate_layer_f64()

        b1_c, b2_c, b3_c = _balance_clos3_factors(b1, b2_ls, b3, max_norm=max_norm)
        cand_loss1 = _clos3_weighted_err_sq(b1_c, b2_c, b3_c, wd, gld, srd, mk=mk)
        if cand_loss1 < best_loss:
            best_loss = cand_loss1
            best_b1, best_b2, best_b3 = b1_c.clone(), b2_c.clone(), b3_c.clone()
            b1, b2, b3 = b1_c, b2_c, b3_c
        else:
            assert best_b1 is not None and best_b2 is not None and best_b3 is not None
            b1, b2, b3 = best_b1.clone(), best_b2.clone(), best_b3.clone()

        target_energy = max(1e-30, _weighted_frob_loss(wd, gld, srd))
        iters_run = 0
        for it in range(n_iters):
            iters_run = it + 1
            if best_loss <= tol_eff * tol_eff * target_energy:
                break
            prev_loss = best_loss
            try:
                b3 = _clos3_weighted_ls_b3(wd, b1, b2, g_left=gld, s_right=srd, ridge=r_val, solver_dtype=work_dt, use_megakernel=use_mk)
                if work_dt == torch.float32 and b3.dtype != work_dt:
                    return _escalate_layer_f64()
                b1 = _clos3_weighted_ls_b1(wd, b2, b3, g_left=gld, s_right=srd, ridge=r_val, solver_dtype=work_dt, use_megakernel=use_mk)
                if work_dt == torch.float32 and b1.dtype != work_dt:
                    return _escalate_layer_f64()
                b1, b2, b3 = _balance_clos3_factors(b1, b2, b3, max_norm=max_norm)
                b2 = clos3_weighted_ls_b2(wd, b1, b3, g_left=gld, s_right=srd, ridge=r_val, solver_dtype=work_dt, use_megakernel=use_mk)
                if work_dt == torch.float32 and b2.dtype != work_dt:
                    return _escalate_layer_f64()
            except RuntimeError:
                if work_dt == torch.float32:
                    return _escalate_layer_f64()
                raise
            b1, b2, b3 = _balance_clos3_factors(b1, b2, b3, max_norm=max_norm)

            cur_loss = _clos3_weighted_err_sq(b1, b2, b3, wd, gld, srd, mk=mk)
            if cur_loss < best_loss:
                best_loss = cur_loss
                best_b1, best_b2, best_b3 = b1.clone(), b2.clone(), b3.clone()
            else:
                b1, b2, b3 = best_b1.clone(), best_b2.clone(), best_b3.clone()
                break
            if prev_loss - best_loss <= tol_eff * max(1.0, prev_loss):
                break

        assert best_b1 is not None and best_b2 is not None and best_b3 is not None
        c_best = clos_dense(best_b1, best_b2, best_b3)
        diff = c_best - wd
        info = {
            "init_info": init_info,
            "iters": iters_run,
            "weighted_frob_sq": best_loss,
            "weighted_frob": math.sqrt(max(0.0, best_loss)),
            "unweighted_op_err": _op_norm(diff, dtype=work_dt),
            "unweighted_frob_err": float(torch.linalg.norm(diff).item()),
            "fp64_fallback": False,
        }
        out_dt = torch.float64 if (solver_dtype is None and compute_device is None) else work_dt
        return (
            best_b1.to(device=orig_dev, dtype=out_dt),
            best_b2.to(device=orig_dev, dtype=out_dt),
            best_b3.to(device=orig_dev, dtype=out_dt),
            info,
        )


@dataclass
class ClosGaugeOperatorSpec:
    """Operator participating in shared orthogonal gauge optimization ``Q in O(d_S)``."""

    w: torch.Tensor
    kind: str = "both"  # "both" (Q^T W Q), "right" (W Q), or "left" (Q^T W)
    g_left: Optional[torch.Tensor] = None
    s_right: Optional[torch.Tensor] = None
    weight: float = 1.0
    a_mid: Optional[int] = None
    op_key: Optional[Any] = None


def _apply_gauge_to_op(
    spec: ClosGaugeOperatorSpec,
    q_mat: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Transform ``(W, G_left, S_right)`` under orthogonal coordinate change ``x' = Q^T x``."""
    dt = q_mat.dtype
    dev = q_mat.device
    wd = _to_solver(spec.w, dtype=dt, device=dev)
    gl = None if spec.g_left is None else _to_solver(spec.g_left, dtype=dt, device=dev)
    sr = None if spec.s_right is None else _to_solver(spec.s_right, dtype=dt, device=dev)
    if spec.kind == "both":
        w_rot = q_mat.transpose(0, 1) @ wd @ q_mat
        gl_rot = None if gl is None else (gl @ q_mat)
        sr_rot = None if sr is None else (q_mat.transpose(0, 1) @ sr)
        return w_rot, gl_rot, sr_rot
    if spec.kind == "right":
        w_rot = wd @ q_mat
        sr_rot = None if sr is None else (q_mat.transpose(0, 1) @ sr)
        return w_rot, gl, sr_rot
    if spec.kind == "left":
        w_rot = q_mat.transpose(0, 1) @ wd
        gl_rot = None if gl is None else (gl @ q_mat)
        return w_rot, gl_rot, sr
    raise ValueError(f"Unknown gauge operator kind: {spec.kind!r}")


def _gauge_objective_and_grad(
    specs: Sequence[ClosGaugeOperatorSpec],
    c_list: Sequence[torch.Tensor],
    q_mat: torch.Tensor,
) -> Tuple[float, torch.Tensor]:
    """Exact joint weighted objective & Euclidean gradient w.r.t. ``Q in O(d_S)``."""
    d = q_mat.shape[0]
    device = q_mat.device
    dt = q_mat.dtype
    total_loss = 0.0
    grad_q = torch.zeros((d, d), dtype=dt, device=device)

    for spec, c_mat in zip(specs, c_list):
        wd = _to_solver(spec.w, dtype=dt, device=device)
        gl = None if spec.g_left is None else _to_solver(spec.g_left, dtype=dt, device=device)
        sr = None if spec.s_right is None else _to_solver(spec.s_right, dtype=dt, device=device)
        wt = float(spec.weight)

        if spec.kind == "both":
            qcqt = q_mat @ c_mat @ q_mat.transpose(0, 1)
            err = qcqt - wd
        elif spec.kind == "right":
            err = c_mat @ q_mat.transpose(0, 1) - wd
        elif spec.kind == "left":
            err = q_mat @ c_mat - wd
        else:
            raise ValueError(f"Unknown gauge operator kind: {spec.kind!r}")

        # Weighted residual R = M_G @ err @ M_S
        weighted = err if gl is None else (gl @ err)
        weighted = weighted if sr is None else (weighted @ sr)
        total_loss += wt * float((weighted * weighted).sum(dtype=torch.float64).item())

        r_mat = weighted if gl is None else (gl.transpose(0, 1) @ weighted)
        r_mat = r_mat if sr is None else (r_mat @ sr.transpose(0, 1))

        if spec.kind == "both":
            grad_q = grad_q + (2.0 * wt) * (
                r_mat @ q_mat @ c_mat.transpose(0, 1) + r_mat.transpose(0, 1) @ q_mat @ c_mat
            )
        elif spec.kind == "right":
            grad_q = grad_q + (2.0 * wt) * (r_mat.transpose(0, 1) @ c_mat)
        else:
            grad_q = grad_q + (2.0 * wt) * (r_mat @ c_mat.transpose(0, 1))

    return total_loss, grad_q


def _cayley_retract(q_mat: torch.Tensor, skew_a: torch.Tensor, step: float) -> torch.Tensor:
    """Exact orthogonal Cayley retraction ``Q (I + (eta/2) A)^{-1} (I - (eta/2) A)``."""
    d = q_mat.shape[0]
    eye = torch.eye(d, dtype=q_mat.dtype, device=q_mat.device)
    half_a = (0.5 * step) * skew_a
    cayley = torch.linalg.solve(eye + half_a, eye - half_a)
    q_new = q_mat @ cayley
    return q_new


def optimize_clos3_orthogonal_gauge(
    operators: Sequence[ClosGaugeOperatorSpec],
    a: int,
    b: int,
    *,
    n_outer: int = 8,
    n_als_iters: int = 12,
    n_cayley_steps: int = 10,
    n_random_restarts: int = 2,
    max_norm: Optional[float] = None,
    ridge: float = 1e-13,
    seed: int = 70,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Optimize shared residual orthogonal gauge ``Q in O(d_S)`` jointly with Clos-3 factors.

    Pre-stages all operators ONCE onto ``(compute_device, solver_dtype)`` with autocast disabled (B6)
    so all Cayley sweeps, ALS updates, and LSQR/megakernel matvecs run natively on GPU with zero
    CPU<->GPU ping-pong. Final ``best_q`` is polar-reorthogonalized in FP64 and returned with FP64
    factors on the caller's original device so downstream post-cast caps and deployment checks stay exact.
    """
    with _no_autocast_ctx():
        return _optimize_clos3_orthogonal_gauge_impl(
            operators,
            a,
            b,
            n_outer=n_outer,
            n_als_iters=n_als_iters,
            n_cayley_steps=n_cayley_steps,
            n_random_restarts=n_random_restarts,
            max_norm=max_norm,
            ridge=ridge,
            seed=seed,
            compute_device=compute_device,
            solver_dtype=solver_dtype,
            use_megakernel=use_megakernel,
        )


def _optimize_clos3_orthogonal_gauge_impl(
    operators: Sequence[ClosGaugeOperatorSpec],
    a: int,
    b: int,
    *,
    n_outer: int = 8,
    n_als_iters: int = 12,
    n_cayley_steps: int = 10,
    n_random_restarts: int = 2,
    max_norm: Optional[float] = None,
    ridge: float = 1e-13,
    seed: int = 70,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    if not operators:
        d = a * b
        return torch.eye(d, dtype=torch.float64), [], {"baseline_loss": 0.0, "final_loss": 0.0}

    d = a * b
    orig_device = operators[0].w.device
    work_dev = _resolve_compute_device(compute_device, orig_device)
    work_dt = (
        torch.float64
        if (solver_dtype is None and compute_device is None)
        else _resolve_solver_dtype(solver_dtype, work_dev)
    )
    use_mk = (work_dev.type == "cuda") if use_megakernel is None else bool(use_megakernel)
    is_fp32 = work_dt == torch.float32
    eye = torch.eye(d, dtype=work_dt, device=work_dev)

    # Pre-stage ALL gauge operators ONCE onto (work_dev, work_dt) — zero CPU<->GPU ping-pong!
    work_ops: List[ClosGaugeOperatorSpec] = [
        ClosGaugeOperatorSpec(
            w=_to_solver(spec.w, dtype=work_dt, device=work_dev),
            kind=spec.kind,
            g_left=None if spec.g_left is None else _to_solver(spec.g_left, dtype=work_dt, device=work_dev),
            s_right=None if spec.s_right is None else _to_solver(spec.s_right, dtype=work_dt, device=work_dev),
            weight=spec.weight,
            a_mid=spec.a_mid,
            op_key=spec.op_key,
        )
        for spec in operators
    ]

    def fit_all_for_q(
        q_cur: torch.Tensor,
        warm: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        als_steps: int = n_als_iters,
    ) -> Tuple[float, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], List[torch.Tensor]]:
        factors: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        c_mats: List[torch.Tensor] = []
        loss_sum = 0.0
        for idx, spec in enumerate(work_ops):
            w_rot, gl_rot, sr_rot = _apply_gauge_to_op(spec, q_cur)
            init_f = None if warm is None else warm[idx]
            b1, b2, b3, info = project_dense_to_clos3(
                w_rot,
                a,
                b,
                a_mid=spec.a_mid,
                g_left=gl_rot,
                s_right=sr_rot,
                init_factors=init_f,
                max_norm=max_norm,
                n_iters=als_steps,
                ridge=ridge,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
            )
            factors.append((b1, b2, b3))
            c_mats.append(clos_dense(b1, b2, b3).to(dtype=work_dt))
            loss_sum += float(spec.weight) * float(info["weighted_frob_sq"])
        return loss_sum, factors, c_mats

    # Build candidate orthogonal initializers on work_dev
    cand_qs: List[Tuple[str, torch.Tensor]] = [("identity_pca", eye)]

    sym_agg = torch.zeros((d, d), dtype=work_dt, device=work_dev)
    gram_agg = torch.zeros((d, d), dtype=work_dt, device=work_dev)
    has_sym = False
    for spec in work_ops:
        wd = spec.w
        wt = float(spec.weight)
        if spec.kind == "both":
            sym_agg = sym_agg + wt * 0.5 * (wd + wd.transpose(0, 1))
            gram_agg = gram_agg + wt * (wd.transpose(0, 1) @ wd)
            has_sym = True
        elif spec.kind == "right":
            gram_agg = gram_agg + wt * (wd.transpose(0, 1) @ wd)
        elif spec.kind == "left":
            gram_agg = gram_agg + wt * (wd @ wd.transpose(0, 1))

    if has_sym and float(torch.linalg.norm(sym_agg).item()) > 1e-12:
        _, q_sym = torch.linalg.eigh(sym_agg)
        cand_qs.append(("spectral_sym", q_sym))

    if float(torch.linalg.norm(gram_agg).item()) > 1e-12:
        _, q_gram = torch.linalg.eigh(0.5 * (gram_agg + gram_agg.transpose(0, 1)))
        cand_qs.append(("spectral_gram", q_gram))

    for idx, spec in enumerate(work_ops[:3]):
        if spec.kind == "both":
            wd = spec.w
            _, q_op = torch.linalg.eigh(0.5 * (wd + wd.transpose(0, 1)))
            cand_qs.append((f"op{idx}_eigh", q_op))

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    n_rand = n_random_restarts if d <= 96 else 0
    for r_idx in range(n_rand):
        z = torch.randn((d, d), generator=gen, dtype=work_dt).to(device=work_dev)
        q_rand, r_rand = torch.linalg.qr(z)
        signs = torch.sign(torch.diagonal(r_rand))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        cand_qs.append((f"haar_{r_idx}", q_rand * signs.unsqueeze(0)))

    # Score all initializers with strictly equalized ALS budgets so every candidate competes fairly!
    scored: List[Tuple[float, str, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], List[torch.Tensor]]] = []
    baseline_loss = 0.0
    for name, q_init in cand_qs:
        loss_i, facs_i, cmats_i = fit_all_for_q(q_init, warm=None, als_steps=n_als_iters)
        if name == "identity_pca":
            baseline_loss = loss_i
        scored.append((loss_i, name, q_init, facs_i, cmats_i))

    scored.sort(key=lambda item: item[0])
    best_loss, best_name, best_q, best_factors, _ = scored[0]
    best_q = best_q.clone()
    best_factors = [(f[0].clone(), f[1].clone(), f[2].clone()) for f in best_factors]
    n_refine = 0 if n_outer <= 0 else min(2, len(scored))

    loss_zero_tol = 1e-10 if is_fp32 else 1e-24
    grad_zero_tol = 1e-12 if is_fp32 else 1e-24
    outer_rel_tol = 1e-5 if is_fp32 else 1e-10

    for idx_cand in range(n_refine):
        cur_loss, cand_name, q_cur, facs_cur, cmats_cur = scored[idx_cand]
        q_cur = q_cur.clone()
        if cur_loss <= loss_zero_tol:
            if cur_loss < best_loss:
                best_loss, best_name, best_q, best_factors = cur_loss, cand_name, q_cur.clone(), [
                    (f[0].clone(), f[1].clone(), f[2].clone()) for f in facs_cur
                ]
            continue
        for _ in range(n_outer):
            prev_outer = cur_loss
            # Cayley-Riemannian descent steps holding C_l fixed
            for _ in range(n_cayley_steps):
                f_val, grad_q = _gauge_objective_and_grad(work_ops, cmats_cur, q_cur)
                skew = 0.5 * (q_cur.transpose(0, 1) @ grad_q - grad_q.transpose(0, 1) @ q_cur)
                grad_norm_sq = float((skew * skew).sum(dtype=torch.float64).item())
                if grad_norm_sq <= grad_zero_tol:
                    break
                step = min(1.0, 0.5 / math.sqrt(grad_norm_sq))
                accepted = False
                for _ls in range(10):
                    q_try = _cayley_retract(q_cur, skew, step)
                    f_try, _ = _gauge_objective_and_grad(work_ops, cmats_cur, q_try)
                    if f_try < f_val - 1e-4 * step * grad_norm_sq:
                        q_cur = q_try
                        cur_loss = f_try
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    break

            # Re-orthogonality safeguard via polar projection
            u_p, _, vh_p = torch.linalg.svd(q_cur, full_matrices=False)
            q_cur = u_p @ vh_p

            # Refit Clos-3 factors at updated Q (warm-started from current factors)
            new_loss, new_facs, new_cmats = fit_all_for_q(q_cur, warm=facs_cur, als_steps=n_als_iters)
            accept_slack = (1e-5 * max(1.0, cur_loss)) if is_fp32 else 1e-12
            if new_loss <= cur_loss + accept_slack:
                cur_loss, facs_cur, cmats_cur = new_loss, new_facs, new_cmats
            if cur_loss < best_loss:
                best_loss = cur_loss
                best_name = cand_name
                best_q = q_cur.clone()
                best_factors = [(f[0].clone(), f[1].clone(), f[2].clone()) for f in facs_cur]
            if prev_outer - cur_loss <= outer_rel_tol * max(1.0, prev_outer):
                break

    # Final FP64 polar re-orthogonalization so best_q ALWAYS satisfies ||Q^T Q - I||_F < 1e-14!
    best_q_64 = best_q.to(device=orig_device, dtype=torch.float64)
    u_pf, _, vh_pf = torch.linalg.svd(best_q_64, full_matrices=False)
    best_q_64 = u_pf @ vh_pf
    eye64 = torch.eye(d, dtype=torch.float64, device=orig_device)
    orth_err = float(torch.linalg.norm(best_q_64.transpose(0, 1) @ best_q_64 - eye64).item())
    best_factors_out = [
        (
            f[0].to(device=orig_device, dtype=torch.float64),
            f[1].to(device=orig_device, dtype=torch.float64),
            f[2].to(device=orig_device, dtype=torch.float64),
        )
        for f in best_factors
    ]
    info = {
        "best_init": best_name,
        "baseline_loss": baseline_loss,
        "identity_baseline_full_loss": baseline_loss,
        "final_loss": best_loss,
        "orthogonality_err": orth_err,
        "compute_device": str(work_dev),
        "solver_dtype": str(work_dt),
    }
    return best_q_64, best_factors_out, info


# =============================================================================
# 3. Asymmetric Delta Rank Allocation & Hankel-Cut Budget Allocator
# =============================================================================


def allocate_hankel_cut_budget(
    spectra: Sequence[torch.Tensor],
    total_budget: int,
    *,
    weights: Optional[Sequence[float]] = None,
    min_rank: int = 1,
    max_ranks: Optional[Sequence[int]] = None,
) -> Tuple[List[int], float]:
    """Exact global optimizer for separable temporal-cut budget allocation.

    Minimizes ``sum_j w_j * sum_{i >= r_j} sigma_i(H_j)^2`` subject to
    ``sum_j r_j <= total_budget`` and ``min_rank <= r_j <= max_ranks[j]``.
    Raises ``ValueError`` on infeasible minimums, negative weights/singular values,
    or mismatched shapes (never silently clamping constraints).
    """
    budget_i = _validate_int_scalar(total_budget, "total_budget", min_val=0)
    min_r_i = _validate_int_scalar(min_rank, "min_rank", min_val=0)
    n_blocks = len(spectra)
    if n_blocks == 0:
        return [], 0.0
    if weights is None:
        w_list = [1.0] * n_blocks
    else:
        if len(weights) != n_blocks:
            raise ValueError(f"weights length {len(weights)} != len(spectra) {n_blocks}")
        w_list = [_validate_finite_scalar(w, f"weights[{j}]", min_val=0.0) for j, w in enumerate(weights)]

    sv_sorted_list: List[torch.Tensor] = []
    for j, sv in enumerate(spectra):
        sv64 = _to_f64(sv)
        if sv64.ndim != 1:
            raise ValueError(f"spectra[{j}] must be 1D, got shape {tuple(sv64.shape)}")
        _validate_finite(sv64, f"spectra[{j}]")
        if sv64.numel() > 0 and float(sv64.min().item()) < 0.0:
            raise ValueError(f"spectra[{j}] contains negative singular values")
        sv_sorted_list.append(torch.sort(sv64, descending=True).values)

    if max_ranks is None:
        max_list = [int(s.numel()) for s in sv_sorted_list]
    else:
        if len(max_ranks) != n_blocks:
            raise ValueError(f"max_ranks length {len(max_ranks)} != len(spectra) {n_blocks}")
        max_list = []
        for j, (mr, sv_s) in enumerate(zip(max_ranks, sv_sorted_list)):
            mr_i = _validate_int_scalar(mr, f"max_ranks[{j}]", min_val=0, max_val=int(sv_s.numel()))
            max_list.append(mr_i)

    ranks: List[int] = []
    for j, m_cap in enumerate(max_list):
        if min_r_i > m_cap:
            raise ValueError(
                f"Infeasible min_rank={min_r_i} exceeds available max_ranks[{j}]={m_cap}"
            )
        ranks.append(min_r_i)

    if sum(ranks) > budget_i:
        raise ValueError(
            f"Minimum rank sum {sum(ranks)} exceeds total_budget={budget_i}"
        )

    # Exact global solution: greedily pick largest weighted squared singular values
    candidates: List[Tuple[float, int]] = []
    for j, sv_sorted in enumerate(sv_sorted_list):
        for idx in range(ranks[j], max_list[j]):
            gain = w_list[j] * float((sv_sorted[idx] ** 2).item())
            candidates.append((gain, j))

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    remaining = budget_i - sum(ranks)
    for _, j in candidates[:remaining]:
        ranks[j] += 1

    residual = 0.0
    for j, sv_sorted in enumerate(sv_sorted_list):
        if ranks[j] < sv_sorted.numel():
            residual += w_list[j] * float((sv_sorted[ranks[j]:] ** 2).sum().item())
    return ranks, residual


def allocate_asymmetric_delta_ranks(
    g_k_list: Sequence[torch.Tensor],
    g_v_list: Sequence[torch.Tensor],
    total_state_budget: int,
    *,
    min_r_k: int = 1,
    min_r_v: int = 1,
    uniform_within_layer: bool = True,
    key_weight: float = 1.0,
    val_weight: float = 1.0,
    score_mode: str = "eigenvalues",
    clos_divisible_by: Optional[int] = None,
    dp_max_states: int = 50000,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Asymmetric Delta key/value rank allocator with exact DP optimization over product budgets.

    Allocates ``(r_k[l], r_v[l])`` across layers minimizing
    ``sum_l (key_weight * tail_k(l, r_k[l]) + val_weight * tail_v(l, r_v[l]))``
    subject to ``sum_l H_v[l] * r_k[l] * r_v[l] <= total_state_budget``,
    ``min_r_k <= r_k[l] <= d_k[l]``, ``min_r_v <= r_v[l] <= d_v[l]``, and optional
    Clos-3 output divisibility ``(H_v[l] * r_v[l]) % clos_divisible_by == 0``.

    Args:
        g_k_list: per-layer key Gramians, each ``[n_k_heads, d_k, d_k]``.
        g_v_list: per-layer value Gramians, each ``[n_v_heads, d_v, d_v]``.
        total_state_budget: total scalar state slots ``sum_l n_v_heads_l * r_k[l] * r_v[l]``.
        score_mode: ``"eigenvalues"`` (eigenvalue tail energy) or ``"coord_diag"``
            (per-head coordinate-diagonal tail energy matching coordinate-equivariant transport).
        clos_divisible_by: optional Clos-3 block factor ``b`` constraining ``(H_v * r_v) % b == 0``.
    """
    if not uniform_within_layer:
        raise NotImplementedError(
            "uniform_within_layer=False is unsupported because ChordV70DeltaBank uses uniform "
            "per-layer head dimensions (r_k, r_v); pass uniform_within_layer=True"
        )
    if score_mode not in ("eigenvalues", "coord_diag"):
        raise ValueError(f"Unsupported score_mode={score_mode!r}; expected 'eigenvalues' or 'coord_diag'")
    budget_i = _validate_int_scalar(total_state_budget, "total_state_budget", min_val=0)
    min_rk_i = _validate_int_scalar(min_r_k, "min_r_k", min_val=1)
    min_rv_i = _validate_int_scalar(min_r_v, "min_r_v", min_val=1)
    kw = _validate_finite_scalar(key_weight, "key_weight", min_val=0.0)
    vw = _validate_finite_scalar(val_weight, "val_weight", min_val=0.0)
    if kw + vw <= 0.0:
        raise ValueError("key_weight + val_weight must be strictly positive")
    clos_b_i = None if clos_divisible_by is None else _validate_int_scalar(clos_divisible_by, "clos_divisible_by", min_val=1)

    n_layers = len(g_k_list)
    if n_layers == 0 or n_layers != len(g_v_list):
        raise ValueError("g_k_list and g_v_list must be non-empty and have matching lengths")

    # Exact power-of-2 + high-precision Decimal(80) Gramian score extraction & interval-certified DP (B11!)
    if _scalar_is_ieee_subnormal_or_nonfinite(key_weight) or _scalar_is_ieee_subnormal_or_nonfinite(val_weight):
        raise ValueError("key_weight and val_weight must be finite normal FP64 values or zero")

    u64_alloc = _dtype_unit_roundoff(torch.float64)

    def _exact_isqrt_frac_bracket(r_fr: Fraction, rel_bits: int) -> Tuple[Fraction, Fraction]:
        """Exact rational bracket ``(sq_lo, sq_hi)`` with ``sq_lo <= sqrt(r_fr) <= sq_hi`` (equal iff exact square, B11!)."""
        rn = math.isqrt(r_fr.numerator)
        rd = math.isqrt(r_fr.denominator)
        if rn * rn == r_fr.numerator and rd * rd == r_fr.denominator:
            sq_ex = Fraction(rn, rd)
            return sq_ex, sq_ex
        n_num = r_fr.numerator
        d_den = r_fr.denominator
        e_r = n_num.bit_length() - d_den.bit_length()
        e_half = e_r // 2
        s = rel_bits - e_half
        if s >= 0:
            val_int = (n_num << (2 * s)) // d_den
            q_int = math.isqrt(val_int)
            return Fraction(q_int, 1 << s), Fraction(q_int + 1, 1 << s)
        r_sh = -s
        val_int = n_num // (d_den << (2 * r_sh))
        q_int = math.isqrt(val_int)
        return Fraction(q_int << r_sh, 1), Fraction((q_int + 1) << r_sh, 1)

    def _exact_sym_inertia_frac(
        mat_fr: List[List[Fraction]],
        *,
        max_bits: int = 16384,
    ) -> Optional[Tuple[int, int, int]]:
        """Exact ``(n_pos, n_zero, n_neg)`` inertia of symmetric rational matrix via Sylvester congruence (B11!)."""
        n_m = len(mat_fr)
        a_m = [row[:] for row in mat_fr]
        n_pos_i = 0
        n_zero_i = 0
        n_neg_i = 0
        i_cur = 0
        while i_cur < n_m:
            piv = -1
            for k_p in range(i_cur, n_m):
                if a_m[k_p][k_p] != 0:
                    piv = k_p
                    break
            if piv != -1:
                if piv != i_cur:
                    a_m[i_cur], a_m[piv] = a_m[piv], a_m[i_cur]
                    for r_s in range(n_m):
                        a_m[r_s][i_cur], a_m[r_s][piv] = a_m[r_s][piv], a_m[r_s][i_cur]
                d_piv = a_m[i_cur][i_cur]
                if d_piv < 0:
                    return (n_pos_i, n_zero_i, n_neg_i + 1)
                if d_piv.numerator.bit_length() + d_piv.denominator.bit_length() > max_bits:
                    return None
                n_pos_i += 1
                for r_e in range(i_cur + 1, n_m):
                    f_e = a_m[r_e][i_cur]
                    if f_e != 0:
                        ratio_e = f_e / d_piv
                        if ratio_e.numerator.bit_length() + ratio_e.denominator.bit_length() > max_bits:
                            return None
                        for c_e in range(r_e, n_m):
                            nv_e = a_m[r_e][c_e] - ratio_e * a_m[i_cur][c_e]
                            if nv_e.numerator.bit_length() + nv_e.denominator.bit_length() > max_bits:
                                return None
                            a_m[r_e][c_e] = nv_e
                            a_m[c_e][r_e] = nv_e
                        a_m[r_e][i_cur] = Fraction(0)
                        a_m[i_cur][r_e] = Fraction(0)
                i_cur += 1
            else:
                for p_z in range(i_cur, n_m):
                    for q_z in range(p_z + 1, n_m):
                        if a_m[p_z][q_z] != 0:
                            # Nonzero off-diagonal with zero diagonal implies indefinite (one +, one -)
                            return (n_pos_i, n_zero_i, n_neg_i + 1)
                n_zero_i += n_m - i_cur
                break
        return (n_pos_i, n_zero_i, n_neg_i)

    def _sym_eigvals_decimal_exact(
        blk_f64: torch.Tensor,
        l_i: int,
        label: str,
        h_idx: int,
        *,
        prec: int = 80,
    ) -> Tuple[List[Fraction], List[Fraction]]:
        """Certified symmetric eigensolver: exact Fraction/isqrt for 2x2 + Decimal(prec) Jacobi + exact Fraction inertia (B11!)."""
        n_b = int(blk_f64.shape[0])
        c_scale = float(blk_f64.abs().max().item()) if blk_f64.numel() > 0 else 0.0
        if not math.isfinite(c_scale):
            raise ValueError(f"Layer {l_i} {label} Gramian head {h_idx} block is non-finite")
        if c_scale == 0.0:
            return [Fraction(0)] * n_b, [Fraction(0)] * n_b
        rows_f = blk_f64.detach().cpu().tolist()
        if n_b == 2:
            # Exact rational 2x2 symmetric eigen-analysis (ZERO rounded Decimal shortcuts, B11!)
            a00_f = Fraction(float(rows_f[0][0]))
            a01_f = (Fraction(float(rows_f[0][1])) + Fraction(float(rows_f[1][0]))) / 2
            a11_f = Fraction(float(rows_f[1][1]))
            tr_f = a00_f + a11_f
            det_f = a00_f * a11_f - a01_f * a01_f
            if det_f < 0 or tr_f < 0:
                raise ValueError(f"Layer {l_i} {label} Gramian head {h_idx} is not positive semidefinite")
            if det_f == 0:
                return [tr_f, Fraction(0)], [Fraction(0), Fraction(0)]
            diff_f = a00_f - a11_f
            disc_f = diff_f * diff_f + 4 * a01_f * a01_f
            if disc_f == 0:
                return [a00_f, a11_f], [Fraction(0), Fraction(0)]
            rel_bits = max(320, int(prec * 4))
            if diff_f != 0 and a01_f != 0:
                e_diff = abs(diff_f.numerator).bit_length() - diff_f.denominator.bit_length()
                e_a01 = abs(a01_f.numerator).bit_length() - a01_f.denominator.bit_length()
                rel_bits = max(rel_bits, min(4096, 2 * max(0, e_diff - e_a01) + 64))
            sq_lo, sq_hi = _exact_isqrt_frac_bracket(disc_f, rel_bits)
            if sq_lo == sq_hi:
                lam_hi_ex = (tr_f + sq_lo) / 2
                lam_lo_ex = det_f / lam_hi_ex
                return [lam_hi_ex, lam_lo_ex], [Fraction(0), Fraction(0)]
            lam_hi_lo = (tr_f + sq_lo) / 2
            lam_hi_hi = (tr_f + sq_hi) / 2
            lam_lo_lo = det_f / lam_hi_hi
            lam_lo_hi = det_f / lam_hi_lo
            v_hi = (lam_hi_lo + lam_hi_hi) / 2
            r_hi = (lam_hi_hi - lam_hi_lo) / 2
            v_lo = (lam_lo_lo + lam_lo_hi) / 2
            r_lo = (lam_lo_hi - lam_lo_lo) / 2
            return [v_hi, v_lo], [r_hi, r_lo]

        _, c_exp = math.frexp(c_scale)
        scale_f = Fraction(1 << c_exp) if c_exp >= 0 else Fraction(1, 1 << (-c_exp))
        scale_inv_f = Fraction(1, 1 << c_exp) if c_exp >= 0 else Fraction(1 << (-c_exp), 1)
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            d_inv = (decimal.Decimal(2) ** (-c_exp))
            half_d = decimal.Decimal("0.5")
            zero_d = decimal.Decimal(0)
            a_mat = [
                [
                    half_d * (decimal.Decimal.from_float(float(rows_f[i][j])) + decimal.Decimal.from_float(float(rows_f[j][i]))) * d_inv
                    for j in range(n_b)
                ]
                for i in range(n_b)
            ]

            # Classic cyclic symmetric Jacobi rotations in prec-digit Decimal (n_b in [3, 32])
            one_d = decimal.Decimal(1)
            two_d = decimal.Decimal(2)
            tol_off = decimal.Decimal(10) ** (-(prec - 10))
            for _sweep in range(60):
                max_off = zero_d
                max_diag = max((abs(a_mat[i][i]) for i in range(n_b)), default=one_d)
                if max_diag == zero_d:
                    max_diag = one_d
                for p in range(n_b - 1):
                    for q in range(p + 1, n_b):
                        apq = a_mat[p][q]
                        abs_apq = abs(apq)
                        if abs_apq > max_off:
                            max_off = abs_apq
                        if abs_apq <= tol_off * max_diag:
                            continue
                        app = a_mat[p][p]
                        aqq = a_mat[q][q]
                        tau = (aqq - app) / (two_d * apq)
                        if tau >= zero_d:
                            t = one_d / (tau + (one_d + tau * tau).sqrt())
                        else:
                            t = -one_d / (-tau + (one_d + tau * tau).sqrt())
                        c = one_d / (one_d + t * t).sqrt()
                        s = t * c
                        for r in range(n_b):
                            if r == p or r == q:
                                continue
                            arp = a_mat[r][p]
                            arq = a_mat[r][q]
                            nrp = c * arp - s * arq
                            nrq = s * arp + c * arq
                            a_mat[r][p] = a_mat[p][r] = nrp
                            a_mat[r][q] = a_mat[q][r] = nrq
                        a_mat[p][p] = app - t * apq
                        a_mat[q][q] = aqq + t * apq
                        a_mat[p][q] = a_mat[q][p] = zero_d
                if max_off <= tol_off * max_diag:
                    break
            max_diag = max((abs(a_mat[i][i]) for i in range(n_b)), default=one_d)
            if max_diag == zero_d:
                max_diag = one_d
            gersh_d = max(
                (sum((abs(a_mat[i][j]) for j in range(n_b) if j != i), zero_d) for i in range(n_b)),
                default=zero_d,
            )
            err_d = gersh_d + decimal.Decimal(16 * n_b) * (decimal.Decimal(10) ** (-(prec - 12))) * max_diag
            diags_sorted = sorted(a_mat[i][i] for i in range(n_b))
            min_d = diags_sorted[0]
            if min_d < -err_d:
                raise ValueError(f"Layer {l_i} {label} Gramian head {h_idx} is not positive semidefinite")
            if gersh_d > decimal.Decimal(10) ** (-(prec - 30)) * max_diag:
                raise ValueError(
                    f"Layer {l_i} {label} Gramian head {h_idx} high-precision eigensolver did not converge"
                )
            rad_f = Fraction(err_d) * scale_f
            vals_out: List[Fraction] = []
            rads_out: List[Fraction] = []
            if min_d <= err_d:
                # Near-zero eigenvalue present: NEVER assign zero tail/uncertainty without exact Fraction rank proof (B11!)
                a_exact_fr = [
                    [
                        (Fraction(float(rows_f[i][j])) + Fraction(float(rows_f[j][i]))) * scale_inv_f / 2
                        for j in range(n_b)
                    ]
                    for i in range(n_b)
                ]
                inertia = _exact_sym_inertia_frac(a_exact_fr)
                if inertia is None:
                    raise ValueError(
                        f"Layer {l_i} {label} Gramian head {h_idx} near-zero eigenvalue rank could not be proved exactly"
                    )
                _, n_zero_ex, n_neg_ex = inertia
                if n_neg_ex > 0:
                    raise ValueError(f"Layer {l_i} {label} Gramian head {h_idx} is not positive semidefinite")
                for idx_e, d_e in enumerate(diags_sorted):
                    if idx_e < n_zero_ex:
                        if abs(d_e) > err_d:
                            raise ValueError(
                                f"Layer {l_i} {label} Gramian head {h_idx} exact zero-rank check disagreed with Jacobi spectrum"
                            )
                        vals_out.append(Fraction(0))
                        rads_out.append(Fraction(0))
                    else:
                        # Strictly positive eigenvalue proved by exact Sylvester inertia!
                        if d_e <= err_d:
                            # Certified enclosure [0, (max(d_e, 0) + err_d) * scale_f] touching 0 -> triggers escalation/fail-closed
                            upper_f = (Fraction(d_e if d_e > zero_d else zero_d) + Fraction(err_d)) * scale_f
                            vals_out.append(upper_f / 2)
                            rads_out.append(upper_f / 2)
                        else:
                            vals_out.append(Fraction(d_e) * scale_f)
                            rads_out.append(rad_f)
            else:
                for d_e in diags_sorted:
                    vals_out.append(Fraction(d_e) * scale_f)
                    rads_out.append(rad_f)
            return vals_out, rads_out

    def _gram_head_tails_exact_frac(
        g_t: torch.Tensor,
        n_heads_g: int,
        dim_g: int,
        l_i: int,
        label: str,
        *,
        high_prec_digits: int = 0,
    ) -> Tuple[List[Fraction], List[Fraction], int]:
        if _has_ieee_subnormal_or_nonfinite(g_t):
            raise ValueError(f"Layer {l_i} {label} Gramian contains IEEE subnormal or non-finite values")
        g64 = _to_f64(g_t)
        _validate_finite(g64, f"g_{label}_list[{l_i}]")
        lo_acc: List[Fraction] = [Fraction(0)] * dim_g
        hi_acc: List[Fraction] = [Fraction(0)] * dim_g
        max_uncert_blk = 0
        for h in range(n_heads_g):
            gh = g64[h]
            h_scale = float(gh.abs().max().item()) if gh.numel() > 0 else 0.0
            if not math.isfinite(h_scale):
                raise ValueError(f"Layer {l_i} {label} Gramian head {h} is non-finite")
            if h_scale == 0.0:
                continue
            diag_h = torch.diagonal(gh)
            off_diag = gh - torch.diag(diag_h)
            is_diag = float(off_diag.abs().max().item()) == 0.0
            if score_mode == "coord_diag" or is_diag:
                if float(diag_h.min().item()) < -1e-9 * h_scale:
                    raise ValueError(f"Layer {l_i} {label} Gramian head {h} has negative diagonal")
                unsorted_vr = [(Fraction(max(0.0, float(x))), Fraction(0)) for x in diag_h.detach().cpu().tolist()]
            else:
                gh_sym = 0.5 * (gh + gh.transpose(0, 1))
                # Connected nonzero blocks + exact power-of-2 scaling + high-precision Decimal Jacobi (B11!)
                adj_cpu = (gh_sym.abs() > 0.0).detach().cpu().tolist()
                visited = [False] * dim_g
                unsorted_vr = []
                for start_i in range(dim_g):
                    if visited[start_i]:
                        continue
                    comp: List[int] = []
                    stack = [start_i]
                    visited[start_i] = True
                    while stack:
                        u_i = stack.pop()
                        comp.append(u_i)
                        row_u = adj_cpu[u_i]
                        for v_i in range(dim_g):
                            if row_u[v_i] and not visited[v_i]:
                                visited[v_i] = True
                                stack.append(v_i)
                    n_c = len(comp)
                    if n_c == 1:
                        c0 = comp[0]
                        d_val = float(gh_sym[c0, c0].item())
                        if d_val < -1e-9 * h_scale:
                            raise ValueError(f"Layer {l_i} {label} Gramian head {h} is not positive semidefinite")
                        unsorted_vr.append((Fraction(max(0.0, d_val)), Fraction(0)))
                    else:
                        idx_c = torch.tensor(comp, dtype=torch.long, device=gh_sym.device)
                        blk = gh_sym.index_select(0, idx_c).index_select(1, idx_c)
                        c_scale = float(blk.abs().max().item())
                        if not math.isfinite(c_scale):
                            raise ValueError(f"Layer {l_i} {label} Gramian head {h} block is non-finite")
                        if c_scale == 0.0:
                            unsorted_vr.extend([(Fraction(0), Fraction(0))] * n_c)
                            continue
                        hp_prec = max(80, high_prec_digits)
                        if n_c == 2 or (high_prec_digits > 0 and n_c <= 32):
                            vals_hp, rads_hp = _sym_eigvals_decimal_exact(blk, l_i, label, h, prec=hp_prec)
                            for vh, rh in zip(vals_hp, rads_hp):
                                unsorted_vr.append((vh, rh))
                                if rh > 0 and n_c > max_uncert_blk:
                                    max_uncert_blk = n_c
                        else:
                            # Exact power-of-2 scaling (ZERO rounding on every entry mantissa!)
                            _, c_exp = math.frexp(c_scale)
                            if -1000 <= c_exp <= 1000:
                                p2_inv = math.ldexp(1.0, -c_exp)
                                blk_u = blk * p2_inv
                            else:
                                # Extreme exponent near FP64 edge: split power-of-2 scale in two exact steps
                                h_exp = c_exp // 2
                                blk_u = (blk * math.ldexp(1.0, -h_exp)) * math.ldexp(1.0, -(c_exp - h_exp))
                            if bool(((blk != 0.0) & (blk_u == 0.0)).any().item()):
                                if n_c <= 32:
                                    vals_hp, rads_hp = _sym_eigvals_decimal_exact(blk, l_i, label, h, prec=hp_prec)
                                    for vh, rh in zip(vals_hp, rads_hp):
                                        unsorted_vr.append((vh, rh))
                                        if rh > 0 and n_c > max_uncert_blk:
                                            max_uncert_blk = n_c
                                    continue
                                raise ValueError(
                                    f"Layer {l_i} {label} Gramian head {h} coupled block dynamic range exceeds FP64 eigensolver precision"
                                )
                            ev_u = torch.linalg.eigvalsh(blk_u)
                            blk_u_frob = max(1.0, float(torch.linalg.norm(blk_u).item()))
                            weyl_f64 = float(64 * n_c) * blk_u_frob * u64_alloc
                            min_ev_u = float(ev_u.min().item())
                            if min_ev_u < -weyl_f64:
                                raise ValueError(f"Layer {l_i} {label} Gramian head {h} is not positive semidefinite")
                            if min_ev_u <= weyl_f64:
                                # Near-zero eigenvalue: resolve exact sign & positive rank via high-precision Jacobi + exact Fraction inertia!
                                if n_c <= 32:
                                    vals_hp, rads_hp = _sym_eigvals_decimal_exact(blk, l_i, label, h, prec=hp_prec)
                                    for vh, rh in zip(vals_hp, rads_hp):
                                        unsorted_vr.append((vh, rh))
                                        if rh > 0 and n_c > max_uncert_blk:
                                            max_uncert_blk = n_c
                                    continue
                                raise ValueError(
                                    f"Layer {l_i} {label} Gramian head {h} has unresolved near-zero eigenvalue in large coupled block (dim={n_c})"
                                )
                            scale_f = Fraction(1 << c_exp) if c_exp >= 0 else Fraction(1, 1 << (-c_exp))
                            weyl_rad_f = Fraction(64 * n_c * int(math.ceil(blk_u_frob)), 1 << 53) * scale_f
                            max_uncert_blk = max(max_uncert_blk, n_c)
                            for x in ev_u.detach().cpu().tolist():
                                unsorted_vr.append((scale_f * Fraction(max(0.0, float(x))), weyl_rad_f))
            # Exact monotone interval bounds on ordered tail & kept sums (handles cross-block eigenvalue crossings, B11!)
            lo_sorted = sorted((max(Fraction(0), v - r) for v, r in unsorted_vr), reverse=True)
            hi_sorted = sorted((v + r for v, r in unsorted_vr), reverse=True)
            for idx_d in range(dim_g):
                lo_acc[idx_d] += lo_sorted[idx_d]
                hi_acc[idx_d] += hi_sorted[idx_d]

        tail_lo = [Fraction(0)] * (dim_g + 1)
        tail_hi = [Fraction(0)] * (dim_g + 1)
        kept_lo = [Fraction(0)] * (dim_g + 1)
        kept_hi = [Fraction(0)] * (dim_g + 1)
        for r in range(dim_g):
            kept_lo[r + 1] = kept_lo[r] + lo_acc[r]
            kept_hi[r + 1] = kept_hi[r] + hi_acc[r]
        for r in range(dim_g - 1, -1, -1):
            tail_lo[r] = tail_lo[r + 1] + lo_acc[r]
            tail_hi[r] = tail_hi[r + 1] + hi_acc[r]

        tr_hi = tail_hi[0]
        tr_lo = tail_lo[0]
        if tr_hi == 0:
            return [Fraction(0)] * (dim_g + 1), [Fraction(0)] * (dim_g + 1), max_uncert_blk
        if tr_lo <= 0:
            raise ValueError(f"Layer {l_i} {label} Gramian eigenvalue uncertainty exceeds total trace")
        tail_mid: List[Fraction] = [Fraction(0)] * (dim_g + 1)
        tail_rad: List[Fraction] = [Fraction(0)] * (dim_g + 1)
        for r in range(dim_g + 1):
            norm_lo = Fraction(0) if tail_lo[r] == 0 else (tail_lo[r] / (tail_lo[r] + kept_hi[r]))
            norm_hi = Fraction(0) if tail_hi[r] == 0 else (tail_hi[r] / (tail_hi[r] + kept_lo[r]))
            tail_mid[r] = (norm_lo + norm_hi) / 2
            tail_rad[r] = (norm_hi - norm_lo) / 2
        return tail_mid, tail_rad, max_uncert_blk

    n_k_heads_list: List[int] = []
    n_v_heads: List[int] = []
    d_ks: List[int] = []
    d_vs: List[int] = []
    feas_rvs: List[List[int]] = []

    for l_idx, (gk, gv) in enumerate(zip(g_k_list, g_v_list)):
        gk64 = _to_f64(gk)
        gv64 = _to_f64(gv)
        _validate_finite(gk64, f"g_k_list[{l_idx}]")
        _validate_finite(gv64, f"g_v_list[{l_idx}]")
        if gk64.ndim != 3 or gk64.shape[1] != gk64.shape[2]:
            raise ValueError(f"g_k_list[{l_idx}] must be [H_k, d_k, d_k], got {tuple(gk64.shape)}")
        if gv64.ndim != 3 or gv64.shape[1] != gv64.shape[2]:
            raise ValueError(f"g_v_list[{l_idx}] must be [H_v, d_v, d_v], got {tuple(gv64.shape)}")
        hk, dk, _ = gk64.shape
        hv, dv, _ = gv64.shape
        if hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0:
            raise ValueError(f"Layer {l_idx} head counts and dims must be positive")
        if hv % hk != 0:
            raise ValueError(
                f"Layer {l_idx} n_v_heads ({hv}) must be divisible by n_k_heads ({hk})"
            )
        if min_rk_i > dk:
            raise ValueError(f"Layer {l_idx}: infeasible min_r_k={min_rk_i} > d_k={dk}")
        if min_rv_i > dv:
            raise ValueError(f"Layer {l_idx}: infeasible min_r_v={min_rv_i} > d_v={dv}")

        rv_choices = [
            rv for rv in range(min_rv_i, dv + 1)
            if (clos_b_i is None) or ((hv * rv) % clos_b_i == 0)
        ]
        if not rv_choices:
            raise ValueError(
                f"Layer {l_idx}: no feasible r_v in [{min_rv_i}, {dv}] satisfies "
                f"(H_v={hv} * r_v) % {clos_b_i} == 0"
            )

        n_k_heads_list.append(hk)
        n_v_heads.append(hv)
        d_ks.append(dk)
        d_vs.append(dv)
        feas_rvs.append(rv_choices)

    min_state = sum(hv * min_rk_i * rv_c[0] for hv, rv_c in zip(n_v_heads, feas_rvs))
    if min_state > budget_i:
        raise ValueError(
            f"Minimum feasible state cost {min_state} exceeds total_state_budget={budget_i}"
        )

    cost_gcd = n_v_heads[0]
    for hv in n_v_heads[1:]:
        cost_gcd = math.gcd(cost_gcd, hv)
    scaled_budget = budget_i // cost_gcd

    kw_f = Fraction(kw)
    vw_f = Fraction(vw)

    def _build_tails_and_solve(*, high_prec_digits: int) -> Tuple[List[int], List[int], str, List[List[Fraction]], List[List[Fraction]], bool, int]:
        k_tails_loc: List[List[Fraction]] = []
        k_tail_rads: List[List[Fraction]] = []
        v_tails_loc: List[List[Fraction]] = []
        v_tail_rads: List[List[Fraction]] = []
        max_ub = 0
        min_pos_term_loc: Optional[Fraction] = None
        max_pos_term_loc: Fraction = Fraction(0)
        for l_idx, (gk, gv) in enumerate(zip(g_k_list, g_v_list)):
            kt_f, ktr_f, ub_k = _gram_head_tails_exact_frac(gk, n_k_heads_list[l_idx], d_ks[l_idx], l_idx, "key", high_prec_digits=high_prec_digits)
            vt_f, vtr_f, ub_v = _gram_head_tails_exact_frac(gv, n_v_heads[l_idx], d_vs[l_idx], l_idx, "value", high_prec_digits=high_prec_digits)
            k_tails_loc.append(kt_f)
            k_tail_rads.append(ktr_f)
            v_tails_loc.append(vt_f)
            v_tail_rads.append(vtr_f)
            max_ub = max(max_ub, ub_k, ub_v)
            for acc_f in kt_f[:-1]:
                t_k = kw_f * acc_f
                if t_k > 0:
                    if min_pos_term_loc is None or t_k < min_pos_term_loc:
                        min_pos_term_loc = t_k
                    if t_k > max_pos_term_loc:
                        max_pos_term_loc = t_k
            for acc_f in vt_f[:-1]:
                t_v = vw_f * acc_f
                if t_v > 0:
                    if min_pos_term_loc is None or t_v < min_pos_term_loc:
                        min_pos_term_loc = t_v
                    if t_v > max_pos_term_loc:
                        max_pos_term_loc = t_v

        had_overlap = False

        def _check_overlap(m_a: Fraction, r_a: Fraction, m_b: Fraction, r_b: Fraction) -> None:
            nonlocal had_overlap
            # ZERO equal-midpoint exemption: overlapping uncertainty intervals MUST escalate or fail closed (B11!)
            if (r_a > 0 or r_b > 0) and abs(m_a - m_b) <= r_a + r_b:
                had_overlap = True

        # Exact Pareto options per layer with eigenvalue uncertainty interval tracking (B11!)
        layer_options_loc: List[List[Tuple[int, Fraction, Fraction, int, int]]] = []
        for l_idx in range(n_layers):
            hv_s = n_v_heads[l_idx] // cost_gcd
            best_by_cost_f: Dict[int, Tuple[Fraction, Fraction, int, int]] = {}
            for rk in range(min_rk_i, d_ks[l_idx] + 1):
                for rv in feas_rvs[l_idx]:
                    c_s = hv_s * rk * rv
                    if c_s > scaled_budget:
                        continue
                    obj_f = kw_f * k_tails_loc[l_idx][rk] + vw_f * v_tails_loc[l_idx][rv]
                    rad_f = kw_f * k_tail_rads[l_idx][rk] + vw_f * v_tail_rads[l_idx][rv]
                    prev_f = best_by_cost_f.get(c_s)
                    if prev_f is not None:
                        _check_overlap(obj_f, rad_f, prev_f[0], prev_f[1])
                    if prev_f is None or obj_f < prev_f[0] or (obj_f == prev_f[0] and (rk, rv) < (prev_f[2], prev_f[3])):
                        best_by_cost_f[c_s] = (obj_f, rad_f, rk, rv)
            pareto_f: List[Tuple[int, Fraction, Fraction, int, int]] = []
            best_so_far_f: Optional[Tuple[Fraction, Fraction]] = None
            for c_s in sorted(best_by_cost_f.keys()):
                obj_f, rad_f, rk, rv = best_by_cost_f[c_s]
                if best_so_far_f is not None:
                    _check_overlap(obj_f, rad_f, best_so_far_f[0], best_so_far_f[1])
                if best_so_far_f is None or obj_f < best_so_far_f[0]:
                    pareto_f.append((c_s, obj_f, rad_f, rk, rv))
                    best_so_far_f = (obj_f, rad_f)
            layer_options_loc.append(pareto_f)

        if scaled_budget <= dp_max_states:
            s_name = "exact_dp"
            dp_map: Dict[int, Tuple[Fraction, Fraction]] = {0: (Fraction(0), Fraction(0))}
            backptrs_f: List[Dict[int, Tuple[int, int, int]]] = []
            for l_idx in range(n_layers):
                opts_f = layer_options_loc[l_idx]
                new_dp_map: Dict[int, Tuple[Fraction, Fraction]] = {}
                bp_map: Dict[int, Tuple[int, int, int]] = {}
                for c_prev, (base_f, base_r) in dp_map.items():
                    for c_opt, obj_opt_f, rad_opt_f, rk, rv in opts_f:
                        c_tot = c_prev + c_opt
                        if c_tot > scaled_budget:
                            break
                        cand_f = base_f + obj_opt_f
                        cand_r = base_r + rad_opt_f
                        cur_pair = new_dp_map.get(c_tot)
                        if cur_pair is not None:
                            _check_overlap(cand_f, cand_r, cur_pair[0], cur_pair[1])
                        if cur_pair is None or cand_f < cur_pair[0] or (
                            cand_f == cur_pair[0]
                            and (rk, rv, c_prev) < (bp_map[c_tot][1], bp_map[c_tot][2], bp_map[c_tot][0])
                        ):
                            new_dp_map[c_tot] = (cand_f, cand_r)
                            bp_map[c_tot] = (c_prev, rk, rv)
                dp_map = new_dp_map
                backptrs_f.append(bp_map)

            if not dp_map:
                raise RuntimeError("No feasible Delta rank allocation found within total_state_budget")
            best_c_f = min(dp_map.keys(), key=lambda c_i: (dp_map[c_i][0], c_i))
            best_m, best_r = dp_map[best_c_f]
            for c_other, (om, orad) in dp_map.items():
                if c_other != best_c_f:
                    _check_overlap(best_m, best_r, om, orad)
            rk_out = [0] * n_layers
            rv_out = [0] * n_layers
            cur_c = best_c_f
            for l_idx in range(n_layers - 1, -1, -1):
                prev_c, rk, rv = backptrs_f[l_idx][cur_c]
                rk_out[l_idx] = rk
                rv_out[l_idx] = rv
                cur_c = prev_c
        else:
            w_scale = max(kw, vw)
            kw_n = (kw / w_scale) if w_scale > 0.0 else 0.0
            vw_n = (vw / w_scale) if w_scale > 0.0 else 0.0
            weight_vanished = (kw > 0.0 and kw_n == 0.0) or (vw > 0.0 and vw_n == 0.0)
            weight_ratio_extreme = (kw > 0.0 and vw > 0.0 and max(kw_f, vw_f) > Fraction(1 << 35) * min(kw_f, vw_f))
            term_ratio_extreme = (
                min_pos_term_loc is not None
                and max_pos_term_loc > Fraction(1 << 35) * min_pos_term_loc
            )
            if weight_vanished or weight_ratio_extreme or term_ratio_extreme:
                raise ValueError(
                    "Objective weight/tail dynamic range exceeds safe large-budget greedy envelope "
                    f"(key_weight={kw!r}, val_weight={vw!r}, scaled_budget={scaled_budget})"
                )
            s_name = "greedy_pareto"
            opt_idx = [0] * n_layers
            cur_cost = sum(layer_options_loc[l][0][0] for l in range(n_layers))
            while True:
                rem = scaled_budget - cur_cost
                best_ratio_f: Optional[Fraction] = None
                best_step: Optional[Tuple[int, int]] = None
                for l_idx in range(n_layers):
                    ci = opt_idx[l_idx]
                    c_cur, obj_cur_f, _, _, _ = layer_options_loc[l_idx][ci]
                    for ni in range(ci + 1, len(layer_options_loc[l_idx])):
                        c_nxt, obj_nxt_f, _, _, _ = layer_options_loc[l_idx][ni]
                        dc = c_nxt - c_cur
                        if dc > rem:
                            break
                        gain_f = obj_cur_f - obj_nxt_f
                        ratio_f = gain_f / Fraction(max(1, dc))
                        if best_ratio_f is None or ratio_f > best_ratio_f:
                            best_ratio_f = ratio_f
                            best_step = (l_idx, ni)
                if best_step is None or best_ratio_f is None or best_ratio_f <= 0:
                    break
                l_idx, ni = best_step
                cur_cost += layer_options_loc[l_idx][ni][0] - layer_options_loc[l_idx][opt_idx[l_idx]][0]
                opt_idx[l_idx] = ni
            rk_out = [layer_options_loc[l][opt_idx[l]][3] for l in range(n_layers)]
            rv_out = [layer_options_loc[l][opt_idx[l]][4] for l in range(n_layers)]
        return rk_out, rv_out, s_name, k_tails_loc, v_tails_loc, had_overlap, max_ub

    r_k, r_v, solver_name, k_tails_f, v_tails_f, had_overlap, max_ub = _build_tails_and_solve(high_prec_digits=0)
    if had_overlap and solver_name == "exact_dp":
        if max_ub <= 32:
            r_k, r_v, solver_name, k_tails_f, v_tails_f, had_overlap_hp, max_ub_hp = _build_tails_and_solve(high_prec_digits=80)
            if had_overlap_hp:
                if max_ub_hp <= 32:
                    r_k, r_v, solver_name, k_tails_f, v_tails_f, had_overlap_hp2, _ = _build_tails_and_solve(high_prec_digits=160)
                    if had_overlap_hp2:
                        raise ValueError("Ambiguous near-tied Gramian eigenvalue allocation cannot be certified exact")
                else:
                    raise ValueError(
                        f"Ambiguous near-tied Gramian eigenvalue allocation in large coupled block (dim={max_ub_hp}) cannot be certified exact"
                    )
        else:
            raise ValueError(
                f"Ambiguous near-tied Gramian eigenvalue allocation in large coupled block (dim={max_ub}) cannot be certified exact"
            )

    used = sum(hv * rk * rv for hv, rk, rv in zip(n_v_heads, r_k, r_v))
    k_tail_out = [float(k_tails_f[l][r_k[l]]) for l in range(n_layers)]
    v_tail_out = [float(v_tails_f[l][r_v[l]]) for l in range(n_layers)]
    total_obj_f = sum(
        (kw_f * k_tails_f[l][r_k[l]] + vw_f * v_tails_f[l][r_v[l]]) for l in range(n_layers)
    )
    try:
        total_obj = float(total_obj_f)
    except OverflowError:
        total_obj = float("inf")
    info = {
        "used_state": used,
        "budget": budget_i,
        "objective": total_obj,
        "key_tail_fraction": k_tail_out,
        "val_tail_fraction": v_tail_out,
        "uniform_within_layer": True,
        "score_mode": score_mode,
        "clos_divisible_by": clos_b_i,
        "solver": solver_name,
    }
    return r_k, r_v, info


def allocate_student_delta_config(
    teacher_cfg: Any,
    sketch: "S2CalibrationSketch",
    total_state_budget: int,
    *,
    base_student_cfg: Any,
    min_r_k: int = 1,
    min_r_v: int = 1,
    score_mode: str = "coord_diag",
    key_weight: float = 1.0,
    val_weight: float = 1.0,
) -> Tuple[Any, Dict[str, Any]]:
    """Allocate per-macro-block asymmetric Delta ``(r_k, r_v)`` into a ``ChordV70Config``.

    Respects per-macro sharing across ``delta_per_macro`` sublayers and Clos-3 block
    divisibility ``(H_v * r_v) % clos_b == 0`` when ``base_student_cfg.use_clos3`` is enabled.
    """
    from dataclasses import replace as dc_replace

    n_macros = int(teacher_cfg.n_macro_blocks)
    n_deltas = int(teacher_cfg.delta_per_macro)
    if len(sketch.macro_sketches) != n_macros:
        raise ValueError(
            f"Sketch has {len(sketch.macro_sketches)} macro blocks, expected {n_macros}"
        )
    budget_i = _validate_int_scalar(total_state_budget, "total_state_budget", min_val=1)
    # Every macro-block has n_deltas Delta banks sharing (r_k[m], r_v[m])
    per_macro_slot_budget = budget_i // n_deltas
    g_k_macro: List[torch.Tensor] = []
    g_v_macro: List[torch.Tensor] = []
    for m_idx in range(n_macros):
        d_sks = sketch.macro_sketches[m_idx].delta_sketches
        if len(d_sks) != n_deltas:
            raise ValueError(f"Macro {m_idx} sketch has {len(d_sks)} delta sublayers, expected {n_deltas}")
        g_k_macro.append(torch.stack([_to_f64(ds.g_k) for ds in d_sks], dim=0).mean(dim=0))
        g_v_macro.append(torch.stack([_to_f64(ds.g_v) for ds in d_sks], dim=0).mean(dim=0))

    clos_div = int(base_student_cfg.clos_b) if (
        bool(getattr(base_student_cfg, "use_clos3", False)) and getattr(base_student_cfg, "clos_b", None) is not None
    ) else None
    r_k_m, r_v_m, alloc_info = allocate_asymmetric_delta_ranks(
        g_k_macro,
        g_v_macro,
        per_macro_slot_budget,
        min_r_k=min_r_k,
        min_r_v=min_r_v,
        key_weight=key_weight,
        val_weight=val_weight,
        score_mode=score_mode,
        clos_divisible_by=clos_div,
    )
    alloc_info["total_model_delta_state_used"] = int(alloc_info["used_state"]) * n_deltas
    alloc_info["total_model_delta_state_budget"] = budget_i
    alloc_info["allocated_r_k"] = tuple(r_k_m)
    alloc_info["allocated_r_v"] = tuple(r_v_m)
    new_cfg = dc_replace(
        base_student_cfg,
        delta_head_k_dim=tuple(r_k_m),
        delta_head_v_dim=tuple(r_v_m),
    )
    return new_cfg, alloc_info


# =============================================================================
# 4. Gauge-Invariant SwiGLU Neuron Clustering & Reduced-Rank Merging
# =============================================================================


def swiglu_canonicalize_gauge(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    eps: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact scale-safe Lean ``swiglu_monomial_gauge_exact`` scaling so ``||d_i||_2 == ||u_i||_2``.

    Uses ``_safe_vec_norm`` and log-domain geometric scaling ``c = exp(0.5 * (log ||u|| - log ||d||))``
    so extreme reciprocal gauges (e.g. ``d = 1e-200, u = 1e100``) balance cleanly without underflow/overflow.
    """
    with _no_autocast_ctx():
        wg = _to_f64(w_gate)
        wu = _to_f64(w_up)
        wd = _to_f64(w_down)
        u_norms = _safe_vec_norm(wu, dim=1)  # [d_ff]
        d_norms = _safe_vec_norm(wd, dim=0)  # [d_ff]
        min_thr = max(0.0, float(eps))
        active = (
            (u_norms > min_thr)
            & (d_norms > min_thr)
            & torch.isfinite(u_norms)
            & torch.isfinite(d_norms)
        )
        u_s = torch.where(active, u_norms, torch.ones_like(u_norms))
        d_s = torch.where(active, d_norms, torch.ones_like(d_norms))
        log_c = 0.5 * (torch.log(u_s) - torch.log(d_s))
        c_raw = torch.exp(log_c)
        c = torch.where(active & torch.isfinite(c_raw) & (c_raw > 0.0), c_raw, torch.ones_like(u_norms))
        wd_cand = wd * c.unsqueeze(0)
        wu_cand = wu / c.unsqueeze(1)
        safe_row = torch.isfinite(wd_cand).all(dim=0) & torch.isfinite(wu_cand).all(dim=1)
        c_final = torch.where(safe_row, c, torch.ones_like(c))
        wd_bal = wd * c_final.unsqueeze(0)
        wu_bal = wu / c_final.unsqueeze(1)
        return wg, wu_bal, wd_bal


def _canonicalize_rank1_uv(u_vec: torch.Tensor, v_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically orient a rank-1 factor pair (u, v) using the first max-magnitude entry."""
    if u_vec.numel() > 0:
        u_abs = u_vec.abs()
        u_max = float(u_abs.max().item())
        if u_max > 0.0 and math.isfinite(u_max):
            # First index achieving max magnitude (tie-safe & permutation-deterministic!)
            hits = torch.nonzero(u_abs >= u_max * (1.0 - 1e-12), as_tuple=False).reshape(-1)
            idx_u = int(hits[0].item()) if hits.numel() > 0 else int(torch.argmax(u_abs).item())
            val_u = float(u_vec[idx_u].item())
            if val_u < 0.0:
                return -u_vec, -v_vec
            if val_u > 0.0:
                return u_vec, v_vec
    if v_vec.numel() > 0:
        v_abs = v_vec.abs()
        v_max = float(v_abs.max().item())
        if v_max > 0.0 and math.isfinite(v_max):
            hits = torch.nonzero(v_abs >= v_max * (1.0 - 1e-12), as_tuple=False).reshape(-1)
            idx_v = int(hits[0].item()) if hits.numel() > 0 else int(torch.argmax(v_abs).item())
            if float(v_vec[idx_v].item()) < 0.0:
                return -u_vec, -v_vec
    return u_vec, v_vec


def _swiglu_neuron_canonical_key(
    g_row: torch.Tensor,
    d_col: torch.Tensor,
    u_row: torch.Tensor,
    d_norm: float,
    u_norm: float,
) -> Tuple[
    Tuple[int, float],
    Tuple[int, float],
    Tuple[float, ...],
    Tuple[float, ...],
    Tuple[float, ...],
    Tuple[int, float, float],
    Tuple[int, float],
    Tuple[float, ...],
    Tuple[float, ...],
    Tuple[float, ...],
]:
    """Complete O(d_in + d_out) scale-safe gauge-invariant canonical sort key (B12b!).

    Includes rounded primary amplitude & gate signatures (for gauge-scaling noise tolerance)
    FOLLOWED BY exact unrounded 106-bit Dekker amplitude ``(exp, mant, rem)``, exact gate
    magnitude, and exact unrounded direction tuples so parallel factors with distinct amplitudes
    (e.g. ``1 - 2^-40`` vs ``1 + 2^-40``) ALWAYS induce a unique permutation-invariant total order.
    """
    dn = float(d_norm)
    un = float(u_norm)
    if dn > 0.0 and un > 0.0 and math.isfinite(dn) and math.isfinite(un):
        d_dir, u_dir = _canonicalize_rank1_uv(d_col / dn, u_row / un)
        md, ed = math.frexp(dn)
        mu, eu = math.frexp(un)
        p_du = md * mu
        c_sp = 134217729.0  # exact binary64 Dekker split on [0.5, 1.0)
        td = c_sp * md
        hd = td - (td - md)
        ld = md - hd
        tu = c_sp * mu
        hu = tu - (tu - mu)
        lu = mu - hu
        rem_du = (((hd * hu - p_du) + hd * lu) + ld * hu) + ld * lu
        mp, dp = math.frexp(p_du)
        e_ex = ed + eu + dp
        rem_ex = math.ldexp(rem_du, -dp)
        amp_exact = (-e_ex, -mp, -rem_ex)
        e_tot = e_ex
        mp_r = round(mp, 11)
        if mp_r >= 1.0:
            mp_r = 0.5
            e_tot += 1
        amp_key = (-e_tot, -mp_r)
    elif (not math.isfinite(dn)) or (not math.isfinite(un)):
        d_dir = torch.zeros_like(d_col)
        u_dir = torch.zeros_like(u_row)
        amp_key = (-10**9, 0.0)
        amp_exact = (-10**9, 0.0, 0.0)
    else:
        d_dir = torch.zeros_like(d_col)
        u_dir = torch.zeros_like(u_row)
        amp_key = (10**9, 0.0)
        amp_exact = (10**9, 0.0, 0.0)

    g_n = float(_safe_vec_norm(g_row).item())
    if g_n > 0.0 and math.isfinite(g_n):
        g_normed = g_row / g_n
        mg, eg = math.frexp(g_n)
        g_mag_exact = (-eg, -mg)
        mg_r = round(mg, 11)
        if mg_r >= 1.0:
            mg_r = 0.5
            eg += 1
        g_mag_key = (-eg, -mg_r)
    elif not math.isfinite(g_n):
        g_normed = torch.zeros_like(g_row)
        g_mag_key = (-10**9, 0.0)
        g_mag_exact = (-10**9, 0.0)
    else:
        g_normed = torch.zeros_like(g_row)
        g_mag_key = (10**9, 0.0)
        g_mag_exact = (10**9, 0.0)

    g_list = g_normed.detach().cpu().tolist()
    d_list = d_dir.detach().cpu().tolist()
    u_list = u_dir.detach().cpu().tolist()
    g_raw_exact = tuple(float(x) for x in g_row.detach().cpu().tolist())
    g_sig = tuple(round(float(x), 11) for x in g_list)
    d_sig = tuple(round(float(x), 11) for x in d_list)
    u_sig = tuple(round(float(x), 11) for x in u_list)
    d_exact = tuple(float(x) for x in d_list)
    u_exact = tuple(float(x) for x in u_list)
    return (amp_key, g_mag_key, g_sig, d_sig, u_sig, amp_exact, g_mag_exact, g_raw_exact, d_exact, u_exact)


def _swiglu_exact_rank1_frac_sig(
    d_col_orig: torch.Tensor,
    u_row_orig: torch.Tensor,
) -> Tuple[int, int, Fraction, Tuple[Fraction, ...], Tuple[Fraction, ...]]:
    """Exact O(d_out + d_in) gauge-invariant rational signature of original rank-1 operator ``d u^T`` (B12b!).

    Strictly invariant under exact monomial gauge scaling ``(d, u) -> (c d, c^-1 u)`` and 100% injective on
    rank-1 operators without materializing full ``d_out x d_in`` outer products.
    """
    d_vals = d_col_orig.detach().cpu().tolist()
    u_vals = u_row_orig.detach().cpu().tolist()
    r0 = -1
    for r_idx, v in enumerate(d_vals):
        fv = float(v)
        if not math.isfinite(fv):
            return (-2, -2, Fraction(0), (), ())
        if fv != 0.0 and r0 < 0:
            r0 = r_idx
    c0 = -1
    for c_idx, v in enumerate(u_vals):
        fv = float(v)
        if not math.isfinite(fv):
            return (-2, -2, Fraction(0), (), ())
        if fv != 0.0 and c0 < 0:
            c0 = c_idx
    if r0 < 0 or c0 < 0:
        return (-1, -1, Fraction(0), (), ())
    d_piv = Fraction(float(d_vals[r0]))
    u_piv = Fraction(float(u_vals[c0]))
    piv_prod = d_piv * u_piv
    d_rat = tuple(Fraction(float(v)) / d_piv for v in d_vals)
    u_rat = tuple(Fraction(float(v)) / u_piv for v in u_vals)
    return (r0, c0, piv_prod, d_rat, u_rat)


def _canonical_order_swiglu_neurons(
    g_vecs: torch.Tensor,
    d_vecs: torch.Tensor,
    u_vecs: torch.Tensor,
    d_norms: torch.Tensor,
    u_norms: torch.Tensor,
    d_orig_vecs: torch.Tensor,
    u_orig_vecs: torch.Tensor,
) -> List[int]:
    """Permutation-invariant canonical index order resolving any rounded-key collision via exact Fraction rank-1 signature (B12b!)."""
    m = int(g_vecs.shape[0])
    if m <= 1:
        return list(range(m))
    # Stage onto CPU ONCE so key construction never incurs per-neuron CUDA stream syncs!
    g_c = g_vecs.detach().cpu()
    d_c = d_vecs.detach().cpu()
    u_c = u_vecs.detach().cpu()
    dn_c = d_norms.detach().cpu().tolist()
    un_c = u_norms.detach().cpu().tolist()
    groups: Dict[Any, List[int]] = {}
    for i in range(m):
        key_i = _swiglu_neuron_canonical_key(g_c[i], d_c[:, i], u_c[i], float(dn_c[i]), float(un_c[i]))
        groups.setdefault(key_i, []).append(i)
    ordered: List[int] = []
    d_orig_c: Optional[torch.Tensor] = None
    u_orig_c: Optional[torch.Tensor] = None
    for key_k in sorted(groups.keys()):
        idxs = groups[key_k]
        if len(idxs) == 1:
            ordered.append(idxs[0])
        else:
            if d_orig_c is None or u_orig_c is None:
                d_orig_c = d_orig_vecs.detach().cpu()
                u_orig_c = u_orig_vecs.detach().cpu()
            # Resolve residual collision on original unrounded (d_orig, u_orig) via exact gauge-invariant Fraction signature!
            tie_items = [
                (
                    _swiglu_exact_rank1_frac_sig(d_orig_c[:, i], u_orig_c[i]),
                    tuple(Fraction(float(x)) for x in g_c[i].tolist()),
                    i,
                )
                for i in idxs
            ]
            tie_items.sort(key=lambda item: (item[0], item[1]))
            ordered.extend(item[2] for item in tie_items)
    return ordered


def _merge_swiglu_cluster(
    g_vecs: torch.Tensor,
    u_vecs: torch.Tensor,
    d_vecs: torch.Tensor,
    *,
    sigma_sqrt: Optional[torch.Tensor],
    sigma_inv: Optional[torch.Tensor],
    g_down_sqrt: Optional[torch.Tensor],
    g_down_inv: Optional[torch.Tensor],
    r_bound: float,
    g_orig_vecs: Optional[torch.Tensor] = None,
    u_orig_vecs: Optional[torch.Tensor] = None,
    d_orig_vecs: Optional[torch.Tensor] = None,
    u_eff_pre: Optional[torch.Tensor] = None,
    d_eff_pre: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Merge a cluster of SwiGLU neurons into a single neuron with outward-enclosed scale-safe Lean error bound.

    Preserves original singleton factors untouched (zero uncertified gauge-balancing drift, B12c!)
    and evaluates merged-cluster residuals against the original pre-rounding/pre-balancing
    ``(g_orig, u_orig, d_orig)`` factors in FP64 with Higham outward enclosure (B1/B12c).
    """
    with _no_autocast_ctx():
        g_ref = g_vecs if g_orig_vecs is None else g_orig_vecs
        u_ref = u_vecs if u_orig_vecs is None else u_orig_vecs
        d_ref = d_vecs if d_orig_vecs is None else d_orig_vecs
        m = g_vecs.shape[0]
        if m == 1:
            if (
                _has_ieee_subnormal_or_nonfinite(g_ref)
                or _has_ieee_subnormal_or_nonfinite(u_ref)
                or _has_ieee_subnormal_or_nonfinite(d_ref)
            ):
                return g_ref[0].clone(), u_ref[0].clone(), d_ref[:, 0].clone(), float("inf")
            return g_ref[0].clone(), u_ref[0].clone(), d_ref[:, 0].clone(), 0.0

        work_dt = g_vecs.dtype
        u64 = _dtype_unit_roundoff(torch.float64)
        raw_unsafe = (
            _has_ieee_subnormal_or_nonfinite(g_vecs)
            or _has_ieee_subnormal_or_nonfinite(u_vecs)
            or _has_ieee_subnormal_or_nonfinite(d_vecs)
            or _has_ieee_subnormal_or_nonfinite(g_ref)
            or _has_ieee_subnormal_or_nonfinite(u_ref)
            or _has_ieee_subnormal_or_nonfinite(d_ref)
        )

        # Scale-safe factor norms (never materialize d_norm * u_norm before multiplying by gate scale!)
        d_norms = _safe_vec_norm(d_vecs, dim=0)  # [m]
        u_norms = _safe_vec_norm(u_vecs, dim=1)  # [m]

        # Complete canonical gauge-invariant ordering across ALL coordinates + exact Fraction collision tie-break (B12b!)
        perm_list = _canonical_order_swiglu_neurons(g_ref, d_vecs, u_vecs, d_norms, u_norms, d_ref, u_ref)
        perm = torch.tensor(perm_list, dtype=torch.long, device=g_vecs.device)
        g_vecs = g_vecs[perm]
        u_vecs = u_vecs[perm]
        d_vecs = d_vecs[:, perm]
        g_ref = g_ref[perm]
        u_ref = u_ref[perm]
        d_ref = d_ref[:, perm]
        d_norms = d_norms[perm]
        u_norms = u_norms[perm]
        d_ref_norms = _safe_vec_norm(d_ref, dim=0)
        u_ref_norms = _safe_vec_norm(u_ref, dim=1)

        # Scale-safe log-domain optimal weighted gate centroid (computed in exact FP64 from g_ref when available, B1!)
        norms_finite = bool(
            torch.isfinite(d_norms).all().item()
            and torch.isfinite(u_norms).all().item()
            and torch.isfinite(d_ref_norms).all().item()
            and torch.isfinite(u_ref_norms).all().item()
        )
        pos_amp = (d_norms > 0.0) & (u_norms > 0.0) & torch.isfinite(d_norms) & torch.isfinite(u_norms)
        if norms_finite and bool(pos_amp.any().item()):
            log_amp = torch.where(
                pos_amp,
                torch.log(torch.where(pos_amp, d_norms, torch.ones_like(d_norms)))
                + torch.log(torch.where(pos_amp, u_norms, torch.ones_like(u_norms))),
                torch.full_like(d_norms, float("-inf")),
            )
            max_la = float(log_amp[pos_amp].max().item())
            w_rel = torch.where(pos_amp, torch.exp(log_amp - max_la), torch.zeros_like(d_norms))
            weights = w_rel / w_rel.sum()
        else:
            weights = torch.full((m,), 1.0 / m, dtype=torch.float64, device=g_vecs.device)
        g_ref_64 = g_ref.to(dtype=torch.float64) if g_ref.dtype != torch.float64 else g_ref
        if g_orig_vecs is not None:
            g_bar = (weights.unsqueeze(1) * g_ref_64).sum(dim=0)  # exact FP64 centroid (zero FP32 gate drift!)
        else:
            g_bar = (weights.to(dtype=work_dt).unsqueeze(1) * g_vecs).sum(dim=0)  # [d_in]

        # Sum amplitude A_C = sum_i d_i u_i^T = D_C @ U_C (reuses pre-multiplied d_eff/u_eff when provided!)
        if d_eff_pre is not None:
            d_eff = d_eff_pre[:, perm]
        else:
            d_eff = d_vecs if g_down_sqrt is None else (g_down_sqrt @ d_vecs)
        if u_eff_pre is not None:
            u_eff = u_eff_pre[perm]
        else:
            u_eff = u_vecs if sigma_sqrt is None else (u_vecs @ sigma_sqrt)
        d_scale = float(d_eff.abs().max().item())
        u_scale = float(u_eff.abs().max().item())
        root_unsafe = False

        if d_scale > 0.0 and u_scale > 0.0 and math.isfinite(d_scale) and math.isfinite(u_scale):
            d_scaled = d_eff / d_scale
            u_scaled = u_eff / u_scale
            qd, rd = torch.linalg.qr(d_scaled, mode="reduced")  # [d_out, k], [k, m]
            qu, ru = torch.linalg.qr(u_scaled.transpose(0, 1), mode="reduced")  # [d_in, k], [k, m]
            core = rd @ ru.transpose(0, 1)  # [k, k]
            uc, sc, vhc = torch.linalg.svd(core, full_matrices=False)
            s1_scaled = float(sc[0].item()) if sc.numel() > 0 else 0.0
            if s1_scaled > 0.0 and math.isfinite(s1_scaled):
                # Canonical tie-breaker when top singular value is degenerate (s_j ~= s_0)!
                r_tie = int((sc >= s1_scaled * (1.0 - (1e-5 if work_dt == torch.float32 else 1e-11))).sum().item())
                if r_tie > 1:
                    u_tie = qd @ uc[:, :r_tie]  # [d_out, r_tie]
                    v_tie = qu @ vhc[:r_tie, :].transpose(0, 1)  # [d_in, r_tie]
                    row_norms = _safe_vec_norm(u_tie, dim=1, dtype=work_dt)
                    max_rn = float(row_norms.max().item())
                    hits = torch.nonzero(row_norms > 1e-12 * max(1.0, max_rn), as_tuple=False).reshape(-1)
                    k_star = int(hits[0].item()) if hits.numel() > 0 else 0
                    c_vec = u_tie[k_star]  # U_tie^T e_{k*}
                    c_nrm = float(_safe_vec_norm(c_vec, dtype=work_dt).item())
                    c_unit = c_vec / c_nrm if c_nrm > 0.0 else torch.eye(r_tie, dtype=work_dt, device=g_vecs.device)[0]
                    d_dir = u_tie @ c_unit
                    u_dir = v_tie @ c_unit
                else:
                    d_dir = qd @ uc[:, 0]
                    u_dir = qu @ vhc[0, :]
                d_dir, u_dir = _canonicalize_rank1_uv(d_dir, u_dir)
                log_root = 0.5 * (math.log(s1_scaled) + math.log(d_scale) + math.log(u_scale))
                log_lim = 80.0 if work_dt == torch.float32 else 700.0
                if -log_lim < log_root < log_lim:
                    root_s1 = math.exp(log_root)
                    d_eff_hat = root_s1 * d_dir
                    u_eff_hat = root_s1 * u_dir
                    d_hat = d_eff_hat if g_down_inv is None else (g_down_inv @ d_eff_hat)
                    u_hat = u_eff_hat if sigma_inv is None else (sigma_inv @ u_eff_hat)
                    d_hat, u_hat = _canonicalize_rank1_uv(d_hat, u_hat)
                else:
                    root_unsafe = True
                    d_hat = torch.zeros(d_vecs.shape[0], dtype=work_dt, device=g_vecs.device)
                    u_hat = torch.zeros(u_vecs.shape[1], dtype=work_dt, device=g_vecs.device)
            else:
                d_hat = torch.zeros(d_vecs.shape[0], dtype=work_dt, device=g_vecs.device)
                u_hat = torch.zeros(u_vecs.shape[1], dtype=work_dt, device=g_vecs.device)
        else:
            if (not math.isfinite(d_scale)) or (not math.isfinite(u_scale)):
                root_unsafe = True
            d_hat = torch.zeros(d_vecs.shape[0], dtype=work_dt, device=g_vecs.device)
            u_hat = torch.zeros(u_vecs.shape[1], dtype=work_dt, device=g_vecs.device)

        if (
            raw_unsafe
            or root_unsafe
            or (not norms_finite)
            or _has_ieee_subnormal_or_nonfinite(g_bar)
            or _has_ieee_subnormal_or_nonfinite(u_hat)
            or _has_ieee_subnormal_or_nonfinite(d_hat)
        ):
            return g_bar, u_hat, d_hat, float("inf")

        # Outward-enclosed scale-safe Lean swiglu_cluster_merge_error bound in FP64 against ORIGINAL (g_ref, u_ref, d_ref) (B1/B12c!)
        g_bar_64 = g_bar.to(dtype=torch.float64) if g_bar.dtype != torch.float64 else g_bar
        u_ref_64 = u_ref.to(dtype=torch.float64) if u_ref.dtype != torch.float64 else u_ref
        d_ref_64 = d_ref.to(dtype=torch.float64) if d_ref.dtype != torch.float64 else d_ref
        u_hat_64 = u_hat.to(dtype=torch.float64) if u_hat.dtype != torch.float64 else u_hat
        d_hat_64 = d_hat.to(dtype=torch.float64) if d_hat.dtype != torch.float64 else d_hat

        gbar_norm = float(_safe_vec_norm(g_bar_64).item())
        g_vec_norms = _safe_vec_norm(g_ref_64, dim=1)
        gate_dists_raw = _safe_vec_norm(g_ref_64 - g_bar_64.unsqueeze(0), dim=1)
        gate_dists_up = (
            gate_dists_raw + 4.0 * u64 * (g_vec_norms + gbar_norm)
        ) * (1.0 + _gamma_dtype(g_ref_64.shape[1] + 4, torch.float64))

        d_ref_n_list = d_ref_norms.detach().cpu().tolist()
        u_ref_n_list = u_ref_norms.detach().cpu().tolist()
        gd_up_list = gate_dists_up.detach().cpu().tolist()
        gate_term = 0.0
        for i in range(m):
            ti = _safe_pos_prod_upper_scalar(
                1.1,
                float(d_ref_n_list[i]),
                float(u_ref_n_list[i]),
                float(gd_up_list[i]),
                r_bound,
                r_bound,
            )
            gate_term = (gate_term + ti) if (math.isfinite(gate_term) and math.isfinite(ti)) else float("inf")

        d_aug = torch.cat([d_ref_64, -d_hat_64.unsqueeze(1)], dim=1)
        u_aug = torch.cat([u_ref_64, u_hat_64.unsqueeze(0)], dim=0)
        da_s = float(d_aug.abs().max().item())
        ua_s = float(u_aug.abs().max().item())
        if da_s == 0.0 or ua_s == 0.0:
            amp_term = 0.0
        elif (not math.isfinite(da_s)) or (not math.isfinite(ua_s)):
            amp_term = float("inf")
        else:
            d_aug_u = d_aug / da_s
            u_aug_u = u_aug / ua_s
            _, rd_a = torch.linalg.qr(d_aug_u, mode="reduced")
            _, ru_a = torch.linalg.qr(u_aug_u.transpose(0, 1), mode="reduced")
            sv0 = float(torch.linalg.svdvals(rd_a @ ru_a.transpose(0, 1))[0].item())
            term_norms_u = float((_safe_vec_norm(d_aug_u, dim=0) * _safe_vec_norm(u_aug_u, dim=1)).sum().item())
            g_amp_fp = _gamma_dtype(m + min(int(d_ref_64.shape[0]), int(u_ref_64.shape[1])) + 8, torch.float64)
            sv0_upper = (sv0 + g_amp_fp * term_norms_u) if (math.isfinite(sv0) and math.isfinite(term_norms_u) and math.isfinite(g_amp_fp)) else float("inf")
            amp_term = _safe_pos_prod_upper_scalar(sv0_upper, da_s, ua_s, gbar_norm, r_bound, r_bound)

        cert_bound = (
            (gate_term + amp_term) * (1.0 + 16.0 * u64)
            if (math.isfinite(gate_term) and math.isfinite(amp_term))
            else float("inf")
        )
        return g_bar, u_hat, d_hat, cert_bound


def _lex_unit_sign(vec: torch.Tensor) -> int:
    """Deterministic lexicographic sign (+1 or -1) based on first nonzero coordinate."""
    v_abs = vec.abs()
    v_max = float(v_abs.max().item()) if vec.numel() > 0 else 0.0
    if v_max <= 0.0 or not math.isfinite(v_max):
        return 1
    hits = torch.nonzero(v_abs > 1e-12 * v_max, as_tuple=False).reshape(-1)
    idx = int(hits[0].item()) if hits.numel() > 0 else 0
    return 1 if float(vec[idx].item()) >= 0.0 else -1


def _exact_conflict_graph_k_color(
    gu_nodes: torch.Tensor,
    k_clusters: int,
    importance_nodes: torch.Tensor,
    *,
    mk: Any = None,
) -> Optional[List[List[int]]]:
    """Deterministic conflict-graph ``k``-coloring ensuring zero pairwise sign conflicts (``cos < -1e-6``)."""
    n = int(gu_nodes.shape[0])
    if n == 0 or k_clusters <= 0:
        return []
    if k_clusters >= n:
        return [[i] for i in range(n)]

    mk_gram = (
        None
        if (mk is None or (not gu_nodes.is_cuda) or gu_nodes.dtype not in (torch.float32, torch.float64))
        else getattr(mk, "v70_swiglu_conflict_gram_cuda", None)
    )
    if callable(mk_gram):
        _bump_solver_stat("megakernel_dispatches")
        _, conf_raw = mk_gram(gu_nodes.contiguous(), conflict_tol=-1e-6)
        conf = conf_raw.bool()
        conf.fill_diagonal_(False)
    else:
        cos_mat = gu_nodes @ gu_nodes.transpose(0, 1)
        conf = cos_mat < -1e-6
        conf.fill_diagonal_(False)
    conf_cpu = conf.detach().cpu()
    gu_cpu = gu_nodes.detach().cpu()
    adj: List[List[int]] = [torch.nonzero(conf_cpu[i], as_tuple=False).reshape(-1).tolist() for i in range(n)]

    if k_clusters == 2:
        color = [-1] * n
        comp_pairs: List[Tuple[List[int], List[int]]] = []
        neutral: List[int] = []
        for s in range(n):
            if color[s] != -1:
                continue
            if not adj[s]:
                neutral.append(s)
                color[s] = -2
                continue
            color[s] = 0
            q = [s]
            p0: List[int] = [s]
            p1: List[int] = []
            head = 0
            while head < len(q):
                u = q[head]
                head += 1
                cu = color[u]
                for v in adj[u]:
                    if color[v] == -1:
                        color[v] = 1 - cu
                        (p0 if color[v] == 0 else p1).append(v)
                        q.append(v)
                    elif color[v] == cu:
                        return None
            comp_pairs.append((p0, p1))

        if not comp_pairs:
            return None

        c0: List[int] = []
        c1: List[int] = []
        for p0, p1 in comp_pairs:
            if not c0 and not c1:
                c0.extend(p0)
                c1.extend(p1)
            else:
                m0 = gu_cpu[c0].mean(dim=0)
                m1 = gu_cpu[c1].mean(dim=0)
                s_keep = float((gu_cpu[p0] @ m0).sum().item() + (gu_cpu[p1] @ m1).sum().item())
                s_swap = float((gu_cpu[p1] @ m0).sum().item() + (gu_cpu[p0] @ m1).sum().item())
                if s_swap > s_keep + 1e-12:
                    c0.extend(p1)
                    c1.extend(p0)
                else:
                    c0.extend(p0)
                    c1.extend(p1)
        if neutral:
            m0 = gu_cpu[c0].mean(dim=0) if c0 else torch.zeros_like(gu_cpu[0])
            m1 = gu_cpu[c1].mean(dim=0) if c1 else torch.zeros_like(gu_cpu[0])
            for v in neutral:
                sc0 = float((gu_cpu[v] * m0).sum().item())
                sc1 = float((gu_cpu[v] * m1).sum().item())
                if sc1 > sc0 + 1e-12:
                    c1.append(v)
                else:
                    c0.append(v)
        if (not c0) or (not c1):
            return None
        return [sorted(c0), sorted(c1)]

    # General k >= 3: deterministic DSATUR coloring on conflict graph (in CPU memory -> 0 GPU kernel syncs)
    colors = [-1] * n
    sat_sets: List[set[int]] = [set() for _ in range(n)]
    deg = [len(adj[i]) for i in range(n)]
    color_members: List[List[int]] = [[] for _ in range(k_clusters)]
    uncolored = set(range(n))

    while uncolored:
        u = max(uncolored, key=lambda idx: (len(sat_sets[idx]), deg[idx], -idx))
        uncolored.remove(u)
        forbidden = sat_sets[u]
        avail_c = [c for c in range(k_clusters) if c not in forbidden]
        if not avail_c:
            return None
        best_c = avail_c[0]
        best_score = float("-inf")
        nonempty_avail = [c for c in avail_c if color_members[c]]
        if nonempty_avail and (len(uncolored) + sum(1 for cm in color_members if cm) >= k_clusters):
            for c in nonempty_avail:
                sc = float((gu_cpu[u] * gu_cpu[color_members[c]].mean(dim=0)).sum().item())
                if sc > best_score + 1e-12:
                    best_score = sc
                    best_c = c
        else:
            empty_avail = [c for c in avail_c if not color_members[c]]
            best_c = empty_avail[0] if empty_avail else avail_c[0]
        colors[u] = best_c
        color_members[best_c].append(u)
        for nb in adj[u]:
            if colors[nb] == -1:
                sat_sets[nb].add(best_c)

    out_c = [sorted(cm) for cm in color_members if cm]
    while len(out_c) < k_clusters:
        splittable = [idx for idx, cm in enumerate(out_c) if len(cm) > 1]
        if not splittable:
            break
        s_idx = max(splittable, key=lambda idx: (len(out_c[idx]), -out_c[idx][0]))
        cm = out_c[s_idx]
        half = len(cm) // 2
        out_c[s_idx] = cm[:half]
        out_c.append(cm[half:])
    return out_c if len(out_c) == k_clusters else None


def _deduplicate_swiglu_directions(
    g_unit: torch.Tensor,
    g_metric: torch.Tensor,
    importance: torch.Tensor,
    device: torch.device,
) -> Tuple[List[List[int]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collapse ONLY bit-identical normalized unit gate vectors into super-nodes (exact compatibility, B12a!)."""
    n_tot = int(g_unit.shape[0])
    gu_cpu = g_unit.detach().cpu()
    exact_map: Dict[Tuple[float, ...], int] = {}
    groups: List[List[int]] = []

    for i in range(n_tot):
        ekey = tuple(0.0 if float(x) == 0.0 else float(x) for x in gu_cpu[i].tolist())
        gid = exact_map.get(ekey)
        if gid is not None:
            groups[gid].append(i)
        else:
            gid = len(groups)
            exact_map[ekey] = gid
            groups.append([i])

    n_u = len(groups)
    gm_dt = g_metric.dtype
    imp_dt = importance.dtype
    first_idx = torch.tensor([g[0] for g in groups], dtype=torch.long, device=device)
    gu_u = g_unit[first_idx]
    gm_u = g_metric[first_idx].clone()
    imp_u = importance[first_idx].clone()
    for gid, mems in enumerate(groups):
        if len(mems) > 1:
            m_t = torch.tensor(mems, dtype=torch.long, device=device)
            imp_m = importance[m_t]
            if bool(torch.isfinite(imp_m).all().item()):
                imp_s = float(imp_m.sum().item())
                imp_u[gid] = imp_s if math.isfinite(imp_s) else float("inf")
                w_m = (
                    (imp_m / imp_s).to(dtype=gm_dt)
                    if (math.isfinite(imp_s) and imp_s > 0.0)
                    else torch.full((len(mems),), 1.0 / len(mems), dtype=gm_dt, device=device)
                )
            else:
                imp_u[gid] = float("inf")
                w_m = torch.full((len(mems),), 1.0 / len(mems), dtype=gm_dt, device=device)
            gm_u[gid] = (w_m.unsqueeze(1) * g_metric[m_t]).sum(dim=0)
    return groups, gu_u, gm_u, imp_u


def _cluster_has_sign_conflict_exact(gu_m: torch.Tensor, block_size: int = 512, *, mk: Any = None) -> bool:
    """Exact blocked member-level pairwise sign-conflict check ``min_{i,j} <g_i, g_j> < -1e-6`` (B12a!)."""
    m = int(gu_m.shape[0])
    if m <= 1:
        return False
    if m == 2:
        return float((gu_m[0] * gu_m[1]).sum().item()) < -1e-6
    mk_gram = (
        None
        if (mk is None or (not gu_m.is_cuda) or gu_m.dtype not in (torch.float32, torch.float64))
        else getattr(mk, "v70_swiglu_conflict_gram_cuda", None)
    )
    if callable(mk_gram) and m <= 2048:
        _bump_solver_stat("megakernel_dispatches")
        _, conf_raw = mk_gram(gu_m.contiguous(), conflict_tol=-1e-6)
        conf = conf_raw.bool()
        conf.fill_diagonal_(False)
        return bool(conf.any().item())
    gu_cpu = gu_m.detach().cpu()
    seen: set[Tuple[float, ...]] = set()
    uniq_idx: List[int] = []
    for i in range(m):
        ekey = tuple(0.0 if float(x) == 0.0 else float(x) for x in gu_cpu[i].tolist())
        if ekey not in seen:
            seen.add(ekey)
            uniq_idx.append(i)
    gu_u = gu_m[torch.tensor(uniq_idx, dtype=torch.long, device=gu_m.device)]
    mu = int(gu_u.shape[0])
    if mu <= 1:
        return False
    if callable(mk_gram) and mu <= 2048:
        _bump_solver_stat("megakernel_dispatches")
        _, conf_raw = mk_gram(gu_u.contiguous(), conflict_tol=-1e-6)
        conf = conf_raw.bool()
        conf.fill_diagonal_(False)
        return bool(conf.any().item())
    for i0 in range(0, mu, block_size):
        i1 = min(mu, i0 + block_size)
        gi = gu_u[i0:i1]
        for j0 in range(i0, mu, block_size):
            j1 = min(mu, j0 + block_size)
            gj = gu_u[j0:j1]
            if float((gi @ gj.transpose(0, 1)).min().item()) < -1e-6:
                return True
    return False


def _large_scale_bfs_bipartition(
    g_unit: torch.Tensor,
    importance: torch.Tensor,
) -> Optional[List[List[int]]]:
    """Matrix-free O(frontier * n * d) exact BFS wave 2-coloring for ``n > 1024`` and ``k = 2``."""
    n, d_in = int(g_unit.shape[0]), int(g_unit.shape[1])

    def _find_conflicting_pair(avail_mask: torch.Tensor) -> Optional[Tuple[int, int]]:
        avail_idx = torch.nonzero(avail_mask, as_tuple=False).reshape(-1)
        if avail_idx.numel() < 2:
            return None
        gu_a = g_unit[avail_idx]
        probes: List[int] = [int(avail_idx[0].item())]
        for d in range(min(d_in, 64)):
            col = gu_a[:, d]
            probes.append(int(avail_idx[int(torch.argmax(col).item())].item()))
            probes.append(int(avail_idx[int(torch.argmin(col).item())].item()))
        seen_p: set[int] = set()
        uniq_probes: List[int] = []
        for p in probes:
            if p not in seen_p:
                seen_p.add(p)
                uniq_probes.append(p)
        for p in uniq_probes:
            dots = gu_a @ g_unit[p]
            min_idx = int(torch.argmin(dots).item())
            if float(dots[min_idx].item()) < -1e-6:
                return p, int(avail_idx[min_idx].item())
        # Exact blocked matmul fallback guarantees 100% completeness in ANY dimension d_in (B12a!)
        n_av = int(gu_a.shape[0])
        blk_sz = 512
        for i0 in range(0, n_av, blk_sz):
            i1 = min(n_av, i0 + blk_sz)
            gi = gu_a[i0:i1]
            for j0 in range(i0, n_av, blk_sz):
                j1 = min(n_av, j0 + blk_sz)
                gj = gu_a[j0:j1]
                sub_g = gi @ gj.transpose(0, 1)
                if float(sub_g.min().item()) < -1e-6:
                    flat_min = int(torch.argmin(sub_g).item())
                    r_off = flat_min // (j1 - j0)
                    c_off = flat_min % (j1 - j0)
                    return int(avail_idx[i0 + r_off].item()), int(avail_idx[j0 + c_off].item())
        return None

    side = torch.full((n,), -1, dtype=torch.long, device=g_unit.device)
    gu_cpu = g_unit.detach().cpu()
    any_conflict = False

    while True:
        pair = _find_conflicting_pair(side == -1)
        if pair is None:
            break
        any_conflict = True
        u0, v0 = pair
        side[u0] = 0
        side[v0] = 1
        queue: List[int] = [u0, v0]
        expanded_keys: set[Tuple[float, ...]] = set()
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            ekey = tuple(0.0 if float(x) == 0.0 else float(x) for x in gu_cpu[cur].tolist())
            if ekey in expanded_keys:
                continue
            expanded_keys.add(ekey)
            vec_c = g_unit[cur]
            c_side = int(side[cur].item())
            nbr_mask = (g_unit @ vec_c) < -1e-6
            if bool((nbr_mask & (side == c_side)).any().item()):
                return None
            new_nbrs = torch.nonzero(nbr_mask & (side == -1), as_tuple=False).reshape(-1)
            if new_nbrs.numel() > 0:
                opp_side = 1 - c_side
                side[new_nbrs] = opp_side
                for nb_i in new_nbrs.tolist():
                    queue.append(nb_i)

    if not any_conflict:
        return None

    c0 = torch.nonzero(side == 0, as_tuple=False).reshape(-1).tolist()
    c1 = torch.nonzero(side == 1, as_tuple=False).reshape(-1).tolist()
    unassigned = torch.nonzero(side == -1, as_tuple=False).reshape(-1).tolist()
    if unassigned:
        m0 = g_unit[c0].mean(dim=0)
        m1 = g_unit[c1].mean(dim=0)
        for u in unassigned:
            vu = g_unit[u]
            ok0 = float((g_unit[c0] @ vu).min().item()) >= -1e-6
            ok1 = float((g_unit[c1] @ vu).min().item()) >= -1e-6
            if ok0 and not ok1:
                c0.append(u)
            elif ok1 and not ok0:
                c1.append(u)
            else:
                if float((vu * m1).sum().item()) > float((vu * m0).sum().item()) + 1e-12:
                    c1.append(u)
                else:
                    c0.append(u)
    if (not c0) or (not c1):
        return None
    return [sorted(c0), sorted(c1)]


def _cluster_swiglu_hemisphere(
    member_indices: List[int],
    k_clusters: int,
    g_metric: torch.Tensor,
    g_unit: torch.Tensor,
    importance: torch.Tensor,
    device: torch.device,
    *,
    mk: Any = None,
) -> List[List[int]]:
    """Cluster a subset of canonically ordered neurons into ``k_clusters`` with hard member-level sign compatibility."""
    n_sub = len(member_indices)
    if k_clusters <= 0 or n_sub == 0:
        return []
    if k_clusters >= n_sub:
        return [[i] for i in member_indices]
    if k_clusters == 1:
        return [list(member_indices)]

    work_dt = g_metric.dtype
    mk_gram = (
        None
        if (mk is None or device.type != "cuda" or work_dt not in (torch.float32, torch.float64))
        else getattr(mk, "v70_swiglu_conflict_gram_cuda", None)
    )

    if n_sub <= 1024:
        active = list(range(n_sub))
        clusters: Dict[int, List[int]] = {loc: [member_indices[loc]] for loc in range(n_sub)}
        idx_orig = torch.tensor(member_indices, dtype=torch.long, device=device)
        rep_g = g_metric[idx_orig].clone()
        gu_orig = g_unit[idx_orig]
        # Exact pairwise member-level sign compatibility matrix (via Family A megakernel on CUDA!)
        if callable(mk_gram):
            _bump_solver_stat("megakernel_dispatches")
            _, conf_raw = mk_gram(gu_orig.contiguous(), conflict_tol=-1e-6)
            conf_orig = conf_raw.bool()
            conf_orig.fill_diagonal_(False)
            pair_compat = ~conf_orig
        else:
            pair_compat = (gu_orig @ gu_orig.transpose(0, 1)) >= -1e-6
        imp_sub = importance[idx_orig]
        imp_max = float(imp_sub.max().item()) if bool(torch.isfinite(imp_sub).all().item()) else 0.0
        if imp_max > 0.0:
            rep_w = torch.clamp(imp_sub / imp_max, min=1e-30).to(dtype=work_dt).clone()
        else:
            rep_w = torch.ones(n_sub, dtype=work_dt, device=device)

        had_forced_conflict = False
        while len(active) > k_clusters:
            m_act = len(active)
            idx_t = torch.tensor(active, dtype=torch.long, device=device)
            g_act = rep_g[idx_t]
            w_act = rep_w[idx_t]
            compat_act = pair_compat[idx_t][:, idx_t]
            dist_mat = torch.cdist(g_act, g_act, p=2)
            w_pair = (w_act.unsqueeze(1) * w_act.unsqueeze(0)) / (w_act.unsqueeze(1) + w_act.unsqueeze(0))
            cost_mat = w_pair * dist_mat
            upper_mask = torch.triu(torch.ones((m_act, m_act), dtype=torch.bool, device=device), diagonal=1)
            valid_same_sign = compat_act & upper_mask
            if bool(valid_same_sign.any().item()):
                cost_eff = torch.where(valid_same_sign, cost_mat, torch.full_like(cost_mat, float("inf")))
            else:
                had_forced_conflict = True
                g_nrm = _safe_vec_norm(g_act, dim=1, keepdim=True, dtype=work_dt)
                g_act_u = torch.where(g_nrm > 0.0, g_act / torch.where(g_nrm > 0.0, g_nrm, torch.ones_like(g_nrm)), torch.zeros_like(g_act))
                cos_mat = g_act_u @ g_act_u.transpose(0, 1)
                pen_cost = cost_mat + torch.where(cos_mat < 0.0, 1e6 * (1.0 - cos_mat), torch.zeros_like(cos_mat))
                cost_eff = torch.where(upper_mask, pen_cost, torch.full_like(pen_cost, float("inf")))

            min_cost = float(cost_eff.min().item())
            tie_thr = min_cost + 1e-12 * max(1.0, abs(min_cost)) if math.isfinite(min_cost) else float("inf")
            hits = torch.nonzero(cost_eff <= tie_thr, as_tuple=False)
            if hits.numel() > 0:
                p_loc = int(hits[0, 0].item())
                q_loc = int(hits[0, 1].item())
            else:
                flat_min = int(torch.argmin(cost_eff).item())
                p_loc = flat_min // m_act
                q_loc = flat_min % m_act
                if p_loc > q_loc:
                    p_loc, q_loc = q_loc, p_loc
            cid_p = active[p_loc]
            cid_q = active[q_loc]

            wp = float(rep_w[cid_p].item())
            wq = float(rep_w[cid_q].item())
            rep_g[cid_p] = (wp * rep_g[cid_p] + wq * rep_g[cid_q]) / (wp + wq)
            rep_w[cid_p] = wp + wq
            merged_row = pair_compat[cid_p] & pair_compat[cid_q]
            pair_compat[cid_p] = merged_row
            pair_compat[:, cid_p] = merged_row
            clusters[cid_p].extend(clusters[cid_q])
            del clusters[cid_q]
            active.pop(q_loc)

        result = [clusters[cid] for cid in active]
        if had_forced_conflict:
            colored = _exact_conflict_graph_k_color(gu_orig, k_clusters, imp_sub, mk=mk)
            if colored is not None:
                return [[member_indices[loc] for loc in cm] for cm in colored]
        return result

    # Scalable O(n_sub * k_clusters) conflict-first DISTINCT-direction seeding + member-level sign-compatible assignment!
    idx_orig = torch.tensor(member_indices, dtype=torch.long, device=device)
    imp_sub = importance[idx_orig]
    gu_sub = g_unit[idx_orig]
    imp_fin = torch.where(torch.isfinite(imp_sub), imp_sub, torch.ones_like(imp_sub)).to(dtype=work_dt)

    # 1. Conflict-first distinct-direction seed selection natively on device (GPU!)
    chosen: List[int] = [int(torch.argmax(imp_fin).item())]
    chosen_mask = torch.zeros(n_sub, dtype=torch.bool, device=device)
    chosen_mask[chosen[0]] = True
    max_cos_to_seeds = gu_sub @ gu_sub[chosen[0]]
    min_cos_to_seeds = max_cos_to_seeds.clone()

    while len(chosen) < k_clusters:
        avail = ~chosen_mask
        hard_conflict = avail & (max_cos_to_seeds < -1e-6)
        if bool(hard_conflict.any().item()):
            cand_scores = torch.where(hard_conflict, imp_fin, torch.full_like(imp_fin, float("-inf")))
            nxt = int(torch.argmax(cand_scores).item())
        else:
            far_conflict = avail & (min_cos_to_seeds < -1e-6)
            if bool(far_conflict.any().item()):
                cand_scores = torch.where(far_conflict, -max_cos_to_seeds, torch.full_like(max_cos_to_seeds, float("-inf")))
                nxt = int(torch.argmax(cand_scores).item())
            else:
                distinct_tol = 1e-5 if work_dt == torch.float32 else 1e-12
                distinct_avail = avail & (max_cos_to_seeds < 1.0 - distinct_tol)
                if bool(distinct_avail.any().item()):
                    cand_scores = torch.where(distinct_avail, -max_cos_to_seeds, torch.full_like(max_cos_to_seeds, float("-inf")))
                    nxt = int(torch.argmax(cand_scores).item())
                else:
                    cand_scores = torch.where(avail, imp_fin, torch.full_like(imp_fin, float("-inf")))
                    nxt = int(torch.argmax(cand_scores).item())
        chosen.append(nxt)
        chosen_mask[nxt] = True
        new_cos = gu_sub @ gu_sub[nxt]
        max_cos_to_seeds = torch.maximum(max_cos_to_seeds, new_cos)
        min_cos_to_seeds = torch.minimum(min_cos_to_seeds, new_cos)

    seed_loc = torch.tensor(chosen, dtype=torch.long, device=device)
    centers = gu_sub[seed_loc]  # [k, d_in]
    if callable(mk_gram):
        _bump_solver_stat("megakernel_dispatches")
        sim, _ = mk_gram(gu_sub.contiguous(), centers.contiguous(), conflict_tol=-1e-6)
    else:
        sim = gu_sub @ centers.transpose(0, 1)  # [n_sub, k]

    # Stage sim & FP64 gu_sub ONCE to CPU for exact zero-sync member-level sign compatibility (B4!)
    sim_cpu = sim.detach().cpu()
    gu_cpu64 = gu_sub.detach().to(device="cpu", dtype=torch.float64)
    # Canonicalize -0.0 -> +0.0 so exact torch.equal deduplication matches _deduplicate_swiglu_directions
    gu_cpu64 = torch.where(gu_cpu64 == 0.0, torch.zeros_like(gu_cpu64), gu_cpu64)
    chosen_set = set(chosen)

    out_clusters: List[List[int]] = [[] for _ in range(k_clusters)]
    cluster_locs: List[List[int]] = [[] for _ in range(k_clusters)]
    dir_caches: List[List[torch.Tensor]] = [[] for _ in range(k_clusters)]
    for c_idx, loc_s in enumerate(chosen):
        out_clusters[c_idx].append(member_indices[loc_s])
        cluster_locs[c_idx].append(loc_s)
        dir_caches[c_idx].append(gu_cpu64[loc_s])

    def _vec_compat_with_cache(vec64: torch.Tensor, cache_list: List[torch.Tensor]) -> bool:
        for d_prev in cache_list:
            if float((vec64 * d_prev).sum().item()) < -1e-6:
                return False
        return True

    def _rebuild_cache(c_idx: int) -> None:
        new_cache: List[torch.Tensor] = []
        for l_m in cluster_locs[c_idx]:
            vm = gu_cpu64[l_m]
            if not any(bool(torch.equal(vm, dp)) for dp in new_cache):
                new_cache.append(vm)
        dir_caches[c_idx] = new_cache

    order_rem = torch.argsort(imp_fin.detach().cpu(), descending=True, stable=True).tolist()
    for loc_i in order_rem:
        if loc_i in chosen_set:
            continue
        vec_i = gu_cpu64[loc_i]
        sim_row = sim_cpu[loc_i]
        c_order = torch.argsort(sim_row, descending=True, stable=True).tolist()
        picked = -1
        for c_cand in c_order:
            s_val = float(sim_row[c_cand].item())
            if s_val < -1e-2:
                continue
            cache_c = dir_caches[c_cand]
            # Exact FP64 seed check near threshold so FP32 rounding never flips sign compatibility!
            if s_val < 1e-2 and float((vec_i * cache_c[0]).sum().item()) < -1e-6:
                continue
            if len(cache_c) == 1:
                picked = c_cand
                break
            compat = True
            for d_prev in cache_c[1:]:
                if float((vec_i * d_prev).sum().item()) < -1e-6:
                    compat = False
                    break
            if compat:
                picked = c_cand
                break

        if picked == -1:
            # 1-step conflict-free relocation repair for avoidable greedy conflicts (B4!)
            for c_cand in c_order:
                if float((vec_i * dir_caches[c_cand][0]).sum().item()) < -1e-6:
                    continue
                conf_pos = [
                    p_i
                    for p_i in range(1, len(cluster_locs[c_cand]))
                    if float((vec_i * gu_cpu64[cluster_locs[c_cand][p_i]]).sum().item()) < -1e-6
                ]
                if not conf_pos:
                    picked = c_cand
                    break
                if len(conf_pos) > 4:
                    continue
                moves: List[Tuple[int, int]] = []
                pending_added: Dict[int, List[torch.Tensor]] = {}
                can_move_all = True
                for p_i in conf_pos:
                    loc_m = cluster_locs[c_cand][p_i]
                    vm = gu_cpu64[loc_m]
                    sim_m = sim_cpu[loc_m]
                    dest_c = -1
                    for c_alt in torch.argsort(sim_m, descending=True, stable=True).tolist():
                        if c_alt == c_cand:
                            continue
                        if float(sim_m[c_alt].item()) < -1e-2:
                            continue
                        if _vec_compat_with_cache(vm, dir_caches[c_alt]) and _vec_compat_with_cache(
                            vm, pending_added.get(c_alt, [])
                        ):
                            dest_c = c_alt
                            break
                    if dest_c == -1:
                        can_move_all = False
                        break
                    moves.append((p_i, dest_c))
                    pending_added.setdefault(dest_c, []).append(vm)
                if can_move_all:
                    for p_i, dest_c in sorted(moves, key=lambda pair: pair[0], reverse=True):
                        loc_m = cluster_locs[c_cand].pop(p_i)
                        mem_m = out_clusters[c_cand].pop(p_i)
                        cluster_locs[dest_c].append(loc_m)
                        out_clusters[dest_c].append(mem_m)
                        vm = gu_cpu64[loc_m]
                        if not any(bool(torch.equal(vm, dp)) for dp in dir_caches[dest_c]):
                            dir_caches[dest_c].append(vm)
                    _rebuild_cache(c_cand)
                    picked = c_cand
                    break

        if picked == -1:
            # Truly unavoidable conflict: pick cluster maximizing minimum member cosine (least severe conflict)
            best_min_cos = float("-inf")
            picked = c_order[0]
            for c_cand in c_order:
                mc = min(float((vec_i * dp).sum().item()) for dp in dir_caches[c_cand])
                if mc > best_min_cos:
                    best_min_cos = mc
                    picked = c_cand

        out_clusters[picked].append(member_indices[loc_i])
        cluster_locs[picked].append(loc_i)
        # Exact torch.equal deduplication: NEVER drop distinct FP32/FP64 directions (B4!)
        if not any(bool(torch.equal(vec_i, d_prev)) for d_prev in dir_caches[picked]):
            dir_caches[picked].append(vec_i)
    return out_clusters


def _merge_swiglu_neurons_gpu_fast(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    target_i: int,
    *,
    sigma_x: Optional[torch.Tensor],
    g_down: Optional[torch.Tensor],
    r_bound: Optional[float],
    r_val: float,
    orig_dev: torch.device,
    work_dev: torch.device,
    work_dt: torch.dtype,
    mk: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """100% vectorized device-resident SwiGLU clustering, rank-1 merge, and exact FP64 certificate.

    Executes with ZERO ``.cpu()``, ZERO ``.tolist()``, ZERO ``Fraction``, and ZERO Python loops
    over ``d_ff`` or ``target_ffn``:
      1. Builds exact member-level pairwise sign-compatibility matrix ``<g_unit_i, g_unit_j> >= tol``
         directly on ``work_dev`` (dispatching Family A ``v70_swiglu_conflict_gram_cuda`` on CUDA).
      2. Runs parallel mutual-nearest-neighbor disjoint-pair Ward agglomerative clustering in
         ``O(log(d_ff / target_i))`` GPU rounds with exact symmetric compatibility intersection.
      3. Runs batched reduced QR + SVD rank-1 weighted merge and outward-enclosed FP64 Lean
         ``swiglu_cluster_merge_error`` certification grouped by cluster size (typically <= 8 sizes).
    """
    wg_orig_w = _to_f64(w_gate).to(device=work_dev)
    wu_orig_w = _to_f64(w_up).to(device=work_dev)
    wd_orig_w = _to_f64(w_down).to(device=work_dev)
    _validate_finite(wg_orig_w, "w_gate")
    _validate_finite(wu_orig_w, "w_up")
    _validate_finite(wd_orig_w, "w_down")

    wg64, wu64, wd64 = swiglu_canonicalize_gauge(wg_orig_w, wu_orig_w, wd_orig_w)
    _validate_finite(wg64, "w_gate")
    _validate_finite(wu64, "w_up")
    _validate_finite(wd64, "w_down")
    d_ff, d_in = int(wg64.shape[0]), int(wg64.shape[1])
    d_out = int(wd64.shape[0])
    r_b = math.sqrt(float(d_in)) if r_bound is None else _validate_finite_scalar(r_bound, "r_bound", min_val=0.0)

    def _finish_dev(t_g: torch.Tensor, t_u: torch.Tensor, t_d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if orig_dev == work_dev:
            return t_g, t_u, t_d
        return t_g.to(device=orig_dev), t_u.to(device=orig_dev), t_d.to(device=orig_dev)

    if target_i >= d_ff:
        if target_i == d_ff:
            g_r, u_r, d_r = _finish_dev(wg_orig_w, wu_orig_w, wd_orig_w)
            return g_r, u_r, d_r, {
                "total_merge_cert_bound": 0.0,
                "n_merged_clusters": 0,
                "max_cluster_size": 1,
                "sign_conflict_merges": 0,
                "gpu_fast_compile": True,
            }
        pad = target_i - d_ff
        wg_p = torch.cat([wg_orig_w, torch.zeros((pad, d_in), dtype=torch.float64, device=work_dev)], dim=0)
        wu_p = torch.cat([wu_orig_w, torch.zeros((pad, d_in), dtype=torch.float64, device=work_dev)], dim=0)
        wd_p = torch.cat([wd_orig_w, torch.zeros((d_out, pad), dtype=torch.float64, device=work_dev)], dim=1)
        g_r, u_r, d_r = _finish_dev(wg_p, wu_p, wd_p)
        return g_r, u_r, d_r, {
            "total_merge_cert_bound": 0.0,
            "n_merged_clusters": 0,
            "max_cluster_size": 1,
            "sign_conflict_merges": 0,
            "gpu_fast_compile": True,
        }

    wg = _to_solver(wg64, dtype=work_dt, device=work_dev)
    wu = _to_solver(wu64, dtype=work_dt, device=work_dev)
    wd = _to_solver(wd64, dtype=work_dt, device=work_dev)

    # Compute SPD metric square roots ONCE in exact FP64 on work_dev (<= 1 ms on GPU) so both
    # FP64 sign-compatibility truth and solver-dtype clustering share the exact same metric!
    sigma_sqrt_64 = sigma_inv_64 = g_down_sqrt_64 = g_down_inv_64 = None
    sigma_sqrt = sigma_inv = g_down_sqrt = g_down_inv = None
    if sigma_x is not None:
        sigma_sqrt_64, sigma_inv_64, _, _ = _spd_sqrt_and_inv_sqrt(
            sigma_x.detach().to(device=work_dev), ridge=r_val, exact=(r_val == 0.0), dtype=torch.float64
        )
        sigma_sqrt = sigma_sqrt_64.to(dtype=work_dt)
        sigma_inv = sigma_inv_64.to(dtype=work_dt)
    if g_down is not None:
        g_down_sqrt_64, g_down_inv_64, _, _ = _spd_sqrt_and_inv_sqrt(
            g_down.detach().to(device=work_dev), ridge=r_val, exact=(r_val == 0.0), dtype=torch.float64
        )
        g_down_sqrt = g_down_sqrt_64.to(dtype=work_dt)
        g_down_inv = g_down_inv_64.to(dtype=work_dt)

    # Exact FP64 regularized-metric gate directions for 100% FP64-exact sign-conflict prevention & reporting!
    g_metric_64 = wg64 if sigma_sqrt_64 is None else (wg64 @ sigma_sqrt_64)
    g_norms_64 = _safe_vec_norm(g_metric_64, dim=1, keepdim=True, dtype=torch.float64)
    g_unit_64 = torch.where(
        g_norms_64 > 0.0,
        g_metric_64 / torch.where(g_norms_64 > 0.0, g_norms_64, torch.ones_like(g_norms_64)),
        torch.zeros_like(g_metric_64),
    )

    g_metric = g_metric_64.to(dtype=work_dt)
    u_metric = wu if sigma_sqrt is None else (wu @ sigma_sqrt)
    d_metric = wd if g_down_sqrt is None else (g_down_sqrt @ wd)
    importance = _safe_triple_product(
        _safe_vec_norm(d_metric, dim=0),
        _safe_vec_norm(u_metric, dim=1),
        _safe_vec_norm(g_metric, dim=1),
    )
    g_unit = g_unit_64.to(dtype=work_dt)

    # Step 1: Parallel mutual-NN Ward agglomerative clustering with EXACT FP64 member-level sign compatibility
    if target_i == 1:
        cluster_of = torch.zeros(d_ff, dtype=torch.long, device=work_dev)
    else:
        exact_compat_tol = -1e-6
        # Dual-threshold FP32 screening + exact FP64 GPU boundary refinement:
        # Any pair outside |cos_32| < screen_margin is Higham-certified; all ambiguous band pairs
        # are resolved with exact FP64 dot products on work_dev (ZERO FP32 sign flips!).
        screen_margin = min(0.25, max(2e-3, 32.0 * float(d_in) * 5.9604645e-8))
        mk_gram = (
            None
            if (mk is None or work_dev.type != "cuda" or work_dt not in (torch.float32, torch.float64))
            else getattr(mk, "v70_swiglu_conflict_gram_cuda", None)
        )
        compat_orig = torch.empty((d_ff, d_ff), dtype=torch.bool, device=work_dev)
        if work_dt == torch.float64:
            if callable(mk_gram) and d_ff <= 4096:
                _bump_solver_stat("megakernel_dispatches")
                _, conf_raw = mk_gram(g_unit_64.contiguous(), conflict_tol=exact_compat_tol)
                compat_orig = ~conf_raw.bool()
            elif d_ff <= 4096:
                compat_orig = (g_unit_64 @ g_unit_64.transpose(0, 1)) >= exact_compat_tol
            else:
                for r0 in range(0, d_ff, 2048):
                    r1 = min(d_ff, r0 + 2048)
                    compat_orig[r0:r1] = (g_unit_64[r0:r1] @ g_unit_64.transpose(0, 1)) >= exact_compat_tol
        else:
            def _refine_block_fp64(gram_blk: torch.Tensor, r0_b: int) -> torch.Tensor:
                c_blk = gram_blk >= exact_compat_tol
                amb_mask = gram_blk.abs() < screen_margin
                if bool(amb_mask.any().item()):
                    r_amb, c_amb = torch.nonzero(amb_mask, as_tuple=True)
                    n_amb = int(r_amb.numel())
                    for a0 in range(0, n_amb, 65536):
                        a1 = min(n_amb, a0 + 65536)
                        ra = r_amb[a0:a1]
                        ca = c_amb[a0:a1]
                        dot64 = (g_unit_64[r0_b + ra] * g_unit_64[ca]).sum(dim=-1)
                        c_blk[ra, ca] = dot64 >= exact_compat_tol
                return c_blk

            if callable(mk_gram) and d_ff <= 4096:
                _bump_solver_stat("megakernel_dispatches")
                gram_raw, _ = mk_gram(g_unit.contiguous(), conflict_tol=exact_compat_tol)
                compat_orig = _refine_block_fp64(gram_raw, 0)
            elif d_ff <= 4096:
                compat_orig = _refine_block_fp64(g_unit @ g_unit.transpose(0, 1), 0)
            else:
                for r0 in range(0, d_ff, 2048):
                    r1 = min(d_ff, r0 + 2048)
                    compat_orig[r0:r1] = _refine_block_fp64(g_unit[r0:r1] @ g_unit.transpose(0, 1), r0)
        compat_orig.fill_diagonal_(True)
        compat_orig = compat_orig & compat_orig.transpose(0, 1)
        compat_act = compat_orig.clone()

        imp_fin = torch.where(torch.isfinite(importance), importance, torch.ones_like(importance))
        imp_max = imp_fin.max().clamp(min=1e-30)
        rep_w_init = torch.clamp(imp_fin / imp_max, min=1e-30).to(dtype=work_dt)
        rep_w = rep_w_init.clone()
        rep_g = g_metric.clone()
        cluster_of = torch.arange(d_ff, dtype=torch.long, device=work_dev)
        n_active = d_ff
        tried_bipartite = False

        def _row_nearest_neighbors(
            rg: torch.Tensor,
            rw: torch.Tensor,
            comp: torch.Tensor,
            *,
            use_penalty: bool,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            m_cur = int(rg.shape[0])
            if m_cur <= 4096:
                dist_m = torch.cdist(rg, rg, p=2)
                w_p = (rw.unsqueeze(1) * rw.unsqueeze(0)) / (rw.unsqueeze(1) + rw.unsqueeze(0))
                cost_m = w_p * dist_m
                eye_m = torch.eye(m_cur, dtype=torch.bool, device=work_dev)
                if not use_penalty:
                    cost_eff = torch.where(comp & (~eye_m), cost_m, torch.full_like(cost_m, float("inf")))
                else:
                    gn = _safe_vec_norm(rg, dim=1, keepdim=True, dtype=work_dt)
                    gu_a = torch.where(gn > 0.0, rg / torch.where(gn > 0.0, gn, torch.ones_like(gn)), torch.zeros_like(rg))
                    cos_m = gu_a @ gu_a.transpose(0, 1)
                    pen_m = cost_m + torch.where(cos_m < 0.0, 1e6 * (1.0 - cos_m), torch.zeros_like(cos_m))
                    cost_eff = torch.where(~eye_m, pen_m, torch.full_like(pen_m, float("inf")))
                nn_c, nn_i = cost_eff.min(dim=1)
                return nn_i, nn_c

            nn_i = torch.empty(m_cur, dtype=torch.long, device=work_dev)
            nn_c = torch.empty(m_cur, dtype=work_dt, device=work_dev)
            gu_all: Optional[torch.Tensor] = None
            if use_penalty:
                gn = _safe_vec_norm(rg, dim=1, keepdim=True, dtype=work_dt)
                gu_all = torch.where(gn > 0.0, rg / torch.where(gn > 0.0, gn, torch.ones_like(gn)), torch.zeros_like(rg))
            cols_ar = torch.arange(m_cur, dtype=torch.long, device=work_dev).unsqueeze(0)
            for r0 in range(0, m_cur, 2048):
                r1 = min(m_cur, r0 + 2048)
                dist_b = torch.cdist(rg[r0:r1], rg, p=2)
                w_p = (rw[r0:r1].unsqueeze(1) * rw.unsqueeze(0)) / (rw[r0:r1].unsqueeze(1) + rw.unsqueeze(0))
                cost_b = w_p * dist_b
                rows_ar = torch.arange(r0, r1, dtype=torch.long, device=work_dev).unsqueeze(1)
                not_diag = rows_ar != cols_ar
                if not use_penalty:
                    cost_eff = torch.where(comp[r0:r1] & not_diag, cost_b, torch.full_like(cost_b, float("inf")))
                else:
                    assert gu_all is not None
                    cos_b = gu_all[r0:r1] @ gu_all.transpose(0, 1)
                    pen_b = cost_b + torch.where(cos_b < 0.0, 1e6 * (1.0 - cos_b), torch.zeros_like(cos_b))
                    cost_eff = torch.where(not_diag, pen_b, torch.full_like(pen_b, float("inf")))
                bc, bi = cost_eff.min(dim=1)
                nn_c[r0:r1] = bc
                nn_i[r0:r1] = bi
            return nn_i, nn_c

        while n_active > target_i:
            need = n_active - target_i
            nn_idx, nn_cost = _row_nearest_neighbors(rep_g, rep_w, compat_act, use_penalty=False)
            finite_nn = torch.isfinite(nn_cost)
            if not bool(finite_nn.any().item()):
                # Greedy deadlock before target_i: attempt exact vectorized GPU bipartite 2-coloring
                # of the original conflict graph so 2-hemisphere configs (e.g. [0, 80, 110, 190 deg] -> 2)
                # partition into 2 conflict-free cliques without forcing cross-hemisphere conflicts!
                if (not tried_bipartite) and target_i >= 2:
                    tried_bipartite = True
                    conf_orig = ~compat_orig
                    conf_orig.fill_diagonal_(False)
                    color = torch.full((d_ff,), -1, dtype=torch.int8, device=work_dev)
                    is_bipartite = True
                    while bool((color == -1).any().item()):
                        seed_i = int(torch.argmax((color == -1).to(torch.int64)).item())
                        color[seed_i] = 0
                        frontier = torch.zeros(d_ff, dtype=torch.bool, device=work_dev)
                        frontier[seed_i] = True
                        cur_c = 0
                        while bool(frontier.any().item()):
                            nxt_c = 1 - cur_c
                            nbrs = conf_orig[frontier].any(dim=0)
                            if bool((nbrs & (color == cur_c)).any().item()):
                                is_bipartite = False
                                break
                            new_fr = nbrs & (color == -1)
                            color[new_fr] = nxt_c
                            frontier = new_fr
                            cur_c = nxt_c
                        if not is_bipartite:
                            break
                    if is_bipartite:
                        compat_act = compat_orig & (color.unsqueeze(0) == color.unsqueeze(1))
                        compat_act.fill_diagonal_(True)
                        rep_w = rep_w_init.clone()
                        rep_g = g_metric.clone()
                        cluster_of = torch.arange(d_ff, dtype=torch.long, device=work_dev)
                        n_active = d_ff
                        continue
                nn_idx, nn_cost = _row_nearest_neighbors(rep_g, rep_w, compat_act, use_penalty=True)
                finite_nn = torch.isfinite(nn_cost)

            arange_m = torch.arange(n_active, dtype=torch.long, device=work_dev)

            # Fast 1-round star-collapse for exact zero-gate / identical-gate duplicates with identical compatibility!
            zero_cost_cand = finite_nn & (nn_cost == 0.0) & (nn_idx < arange_m)
            if bool(zero_cost_cand.any().item()):
                zc_idx = torch.nonzero(zero_cost_cand, as_tuple=False).reshape(-1)
                zc_tgt = nn_idx[zc_idx]
                same_g = (rep_g[zc_idx] == rep_g[zc_tgt]).all(dim=1)
                same_c = (compat_act[zc_idx] == compat_act[zc_tgt]).all(dim=1)
                is_dup = torch.zeros(n_active, dtype=torch.bool, device=work_dev)
                is_dup[zc_idx[same_g & same_c]] = True
                # Keep only leaf duplicates whose target leader is NOT itself a duplicate child
                is_dup = is_dup & (~is_dup[nn_idx])
                dup_q = torch.nonzero(is_dup, as_tuple=False).reshape(-1)
                n_dup = int(dup_q.numel())
                if n_dup > 0:
                    if n_dup > need:
                        dup_q = dup_q[:need]
                        n_dup = need
                    dup_p = nn_idx[dup_q]
                    rep_w.scatter_add_(0, dup_p, rep_w[dup_q])
                    keep_mask = torch.ones(n_active, dtype=torch.bool, device=work_dev)
                    keep_mask[dup_q] = False
                    new_id = torch.full((n_active,), -1, dtype=torch.long, device=work_dev)
                    new_id[keep_mask] = torch.arange(n_active - n_dup, dtype=torch.long, device=work_dev)
                    remap = arange_m.clone()
                    remap[dup_q] = dup_p
                    remap = new_id[remap]
                    cluster_of = remap[cluster_of]
                    rep_g = rep_g[keep_mask]
                    rep_w = rep_w[keep_mask]
                    compat_act = compat_act[keep_mask][:, keep_mask]
                    n_active = int(rep_g.shape[0])
                    continue

            is_mutual = finite_nn & (nn_idx[nn_idx] == arange_m) & (arange_m < nn_idx)
            p_cand = torch.nonzero(is_mutual, as_tuple=False).reshape(-1)
            n_mut = int(p_cand.numel())

            if n_mut == 0:
                best_p = int(torch.argmin(nn_cost).item())
                best_q = int(nn_idx[best_p].item())
                if best_p == best_q:
                    best_q = 1 if best_p == 0 else 0
                if best_p > best_q:
                    best_p, best_q = best_q, best_p
                p_idx = torch.tensor([best_p], dtype=torch.long, device=work_dev)
                q_idx = torch.tensor([best_q], dtype=torch.long, device=work_dev)
            elif n_mut > need:
                sel = torch.topk(nn_cost[p_cand], k=need, largest=False).indices
                p_idx = p_cand[sel]
                q_idx = nn_idx[p_idx]
            else:
                p_idx = p_cand
                q_idx = nn_idx[p_idx]

            wp = rep_w[p_idx]
            wq = rep_w[q_idx]
            wsum = wp + wq
            rep_g[p_idx] = (wp.unsqueeze(1) * rep_g[p_idx] + wq.unsqueeze(1) * rep_g[q_idx]) / wsum.unsqueeze(1)
            rep_w[p_idx] = wsum

            # Exact symmetric member-level sign-compatibility intersection across simultaneous disjoint pairs
            compat_act[p_idx] = compat_act[p_idx] & compat_act[q_idx]
            compat_act[:, p_idx] = compat_act[:, p_idx] & compat_act[:, q_idx]

            n_merges = int(q_idx.numel())
            keep_mask = torch.ones(n_active, dtype=torch.bool, device=work_dev)
            keep_mask[q_idx] = False
            new_id = torch.full((n_active,), -1, dtype=torch.long, device=work_dev)
            new_id[keep_mask] = torch.arange(n_active - n_merges, dtype=torch.long, device=work_dev)
            remap = arange_m.clone()
            remap[q_idx] = p_idx
            remap = new_id[remap]
            cluster_of = remap[cluster_of]
            rep_g = rep_g[keep_mask]
            rep_w = rep_w[keep_mask]
            compat_act = compat_act[keep_mask][:, keep_mask]
            n_active = int(rep_g.shape[0])

    # Step 2: 100% batched vectorized cluster merge + outward-enclosed FP64 Lean certificate!
    u64 = _dtype_unit_roundoff(torch.float64)
    counts = torch.bincount(cluster_of, minlength=target_i)
    starts = torch.cumsum(counts, dim=0) - counts
    order_by_c = torch.argsort(cluster_of, stable=True)

    g_out_w = torch.empty((target_i, d_in), dtype=torch.float64, device=work_dev)
    u_out_w = torch.empty((target_i, d_in), dtype=torch.float64, device=work_dev)
    d_out_w = torch.empty((d_out, target_i), dtype=torch.float64, device=work_dev)

    total_cert = 0.0
    sign_conflicts = 0
    any_nonzero_merged = False

    # 2a. Singleton clusters (counts == 1): bit-exact original FP64 gather!
    single_c = torch.nonzero(counts == 1, as_tuple=False).reshape(-1)
    if int(single_c.numel()) > 0:
        single_orig = order_by_c[starts[single_c]]
        g_s = wg_orig_w[single_orig]
        u_s = wu_orig_w[single_orig]
        d_s = wd_orig_w[:, single_orig]
        if (
            _has_ieee_subnormal_or_nonfinite(g_s)
            or _has_ieee_subnormal_or_nonfinite(u_s)
            or _has_ieee_subnormal_or_nonfinite(d_s)
        ):
            total_cert = float("inf")
        g_out_w[single_c] = g_s
        u_out_w[single_c] = u_s
        d_out_w[:, single_c] = d_s

    # 2b. Multi-member clusters (counts >= 2): batched by distinct cluster size m_sz!
    multi_mask = counts >= 2
    n_merged = int(multi_mask.sum().item())
    max_cluster_size = int(counts.max().item()) if int(counts.numel()) > 0 else 1
    r_b_t = torch.tensor(float(r_b), dtype=torch.float64, device=work_dev)
    rb_bad = (not math.isfinite(r_b)) or r_b < 0.0 or _scalar_is_ieee_subnormal_or_nonfinite(r_b)
    c11_t = torch.tensor(1.1, dtype=torch.float64, device=work_dev)
    g_fp_dist = _gamma_dtype(d_in + 4, torch.float64)

    if n_merged > 0:
        uniq_sizes = torch.unique(counts[multi_mask])
        for s_i in range(int(uniq_sizes.numel())):
            m_sz = int(uniq_sizes[s_i].item())
            c_ids = torch.nonzero(counts == m_sz, as_tuple=False).reshape(-1)
            n_cm = int(c_ids.numel())
            offsets = torch.arange(m_sz, dtype=torch.long, device=work_dev).unsqueeze(0)
            idx_mat = order_by_c[starts[c_ids].unsqueeze(1) + offsets]  # [n_cm, m_sz]
            chunk_c = max(1, min(n_cm, 2048 // max(1, m_sz)))
            eye_m_sz = torch.eye(m_sz, dtype=torch.bool, device=work_dev).unsqueeze(0)
            g_amp_fp = _gamma_dtype(m_sz + min(d_out, d_in) + 8, torch.float64)

            for k0 in range(0, n_cm, chunk_c):
                k1 = min(n_cm, k0 + chunk_c)
                c_sub = c_ids[k0:k1]
                idx_sub = idx_mat[k0:k1]  # [B_c, m_sz]
                bc = int(c_sub.numel())

                # Exact FP64 batched member-level sign conflict check in regularized Sigma^{1/2} geometry
                gu_b = g_unit_64[idx_sub]  # [B_c, m_sz, d_in] FP64
                gram_b = torch.bmm(gu_b, gu_b.transpose(1, 2)).masked_fill(eye_m_sz, 1.0)
                sign_conflicts += int((gram_b.amin(dim=(-2, -1)) < -1e-6).sum().item())

                g_b = wg[idx_sub]
                u_b = wu[idx_sub]
                d_b = wd[:, idx_sub].permute(1, 0, 2).contiguous()  # [B_c, d_out, m_sz]
                g_ref_b = wg_orig_w[idx_sub]
                u_ref_b = wu_orig_w[idx_sub]
                d_ref_b = wd_orig_w[:, idx_sub].permute(1, 0, 2).contiguous()  # [B_c, d_out, m_sz]
                u_eff_b = u_metric[idx_sub]
                d_eff_b = d_metric[:, idx_sub].permute(1, 0, 2).contiguous()

                raw_unsafe = (
                    _has_ieee_subnormal_or_nonfinite(g_b)
                    or _has_ieee_subnormal_or_nonfinite(u_b)
                    or _has_ieee_subnormal_or_nonfinite(d_b)
                    or _has_ieee_subnormal_or_nonfinite(g_ref_b)
                    or _has_ieee_subnormal_or_nonfinite(u_ref_b)
                    or _has_ieee_subnormal_or_nonfinite(d_ref_b)
                )

                # Batched log-domain weighted gate centroid in exact FP64
                d_n_b = _safe_vec_norm(d_b, dim=1)  # [B_c, m_sz] FP64
                u_n_b = _safe_vec_norm(u_b, dim=2)  # [B_c, m_sz] FP64
                d_ref_n = _safe_vec_norm(d_ref_b, dim=1)
                u_ref_n = _safe_vec_norm(u_ref_b, dim=2)
                norms_finite = bool(
                    torch.isfinite(d_n_b).all().item()
                    and torch.isfinite(u_n_b).all().item()
                    and torch.isfinite(d_ref_n).all().item()
                    and torch.isfinite(u_ref_n).all().item()
                )
                pos_amp = (d_n_b > 0.0) & (u_n_b > 0.0) & torch.isfinite(d_n_b) & torch.isfinite(u_n_b)
                any_pos = pos_amp.any(dim=1)  # [B_c]
                log_amp = torch.where(
                    pos_amp,
                    torch.log(torch.where(pos_amp, d_n_b, torch.ones_like(d_n_b)))
                    + torch.log(torch.where(pos_amp, u_n_b, torch.ones_like(u_n_b))),
                    torch.full_like(d_n_b, float("-inf")),
                )
                max_la = torch.where(any_pos, log_amp.amax(dim=1), torch.zeros(bc, dtype=torch.float64, device=work_dev))
                w_rel = torch.where(pos_amp, torch.exp(log_amp - max_la.unsqueeze(1)), torch.zeros_like(d_n_b))
                w_sum = torch.where(any_pos, w_rel.sum(dim=1), torch.ones(bc, dtype=torch.float64, device=work_dev))
                unif_w = torch.full((bc, m_sz), 1.0 / float(m_sz), dtype=torch.float64, device=work_dev)
                weights = torch.where(any_pos.unsqueeze(1), w_rel / w_sum.unsqueeze(1), unif_w)
                g_bar_64 = (weights.unsqueeze(-1) * g_ref_b).sum(dim=1)  # [B_c, d_in] FP64

                # Batched scale-safe rank-1 SVD merge of sum_i d_eff_i u_eff_i^T
                d_sc = d_eff_b.abs().amax(dim=(1, 2))  # [B_c]
                u_sc = u_eff_b.abs().amax(dim=(1, 2))  # [B_c]
                valid_sc = (d_sc > 0.0) & (u_sc > 0.0) & torch.isfinite(d_sc) & torch.isfinite(u_sc)
                nonfin_sc = (~torch.isfinite(d_sc)) | (~torch.isfinite(u_sc))
                d_sc_s = torch.where(valid_sc, d_sc, torch.ones_like(d_sc))
                u_sc_s = torch.where(valid_sc, u_sc, torch.ones_like(u_sc))
                d_scaled = torch.where(valid_sc.view(-1, 1, 1), d_eff_b / d_sc_s.view(-1, 1, 1), torch.zeros_like(d_eff_b))
                u_scaled = torch.where(valid_sc.view(-1, 1, 1), u_eff_b / u_sc_s.view(-1, 1, 1), torch.zeros_like(u_eff_b))

                qd, rd = torch.linalg.qr(d_scaled, mode="reduced")
                qu, ru = torch.linalg.qr(u_scaled.transpose(1, 2), mode="reduced")
                core = torch.bmm(rd, ru.transpose(1, 2))
                uc, sc, vhc = torch.linalg.svd(core, full_matrices=False)
                s1_64 = sc[:, 0].to(dtype=torch.float64)
                d_dir = torch.bmm(qd, uc[:, :, 0:1]).squeeze(-1)  # [B_c, d_out]
                u_dir = torch.bmm(qu, vhc[:, 0:1, :].transpose(1, 2)).squeeze(-1)  # [B_c, d_in]

                log_root = 0.5 * (
                    torch.log(torch.clamp(s1_64, min=1e-300))
                    + torch.log(d_sc_s.to(dtype=torch.float64))
                    + torch.log(u_sc_s.to(dtype=torch.float64))
                )
                log_lim = 80.0 if work_dt == torch.float32 else 700.0
                pos_s1 = valid_sc & (s1_64 > 0.0) & torch.isfinite(s1_64)
                in_range = (log_root > -log_lim) & (log_root < log_lim)
                ok_root = pos_s1 & in_range
                root_unsafe = bool((nonfin_sc | (pos_s1 & (~in_range))).any().item())

                root_s1 = torch.where(
                    ok_root,
                    torch.exp(torch.clamp(log_root, min=-log_lim, max=log_lim)),
                    torch.zeros_like(s1_64),
                ).to(dtype=work_dt)
                d_eff_hat = root_s1.unsqueeze(1) * d_dir
                u_eff_hat = root_s1.unsqueeze(1) * u_dir
                d_hat = d_eff_hat if g_down_inv is None else (d_eff_hat @ g_down_inv.transpose(0, 1))
                u_hat = u_eff_hat if sigma_inv is None else (u_eff_hat @ sigma_inv.transpose(0, 1))
                d_hat_64 = d_hat.to(dtype=torch.float64)
                u_hat_64 = u_hat.to(dtype=torch.float64)

                g_out_w[c_sub] = g_bar_64
                u_out_w[c_sub] = u_hat_64
                d_out_w[:, c_sub] = d_hat_64.transpose(0, 1)

                orig_nz_b = bool(((u_ref_b.abs().amax(dim=(1, 2)) > 0.0) & (d_ref_b.abs().amax(dim=(1, 2)) > 0.0)).any().item())
                hat_nz_b = bool(((u_hat_64.abs().amax(dim=1) > 0.0) & (d_hat_64.abs().amax(dim=1) > 0.0)).any().item())
                if orig_nz_b or hat_nz_b:
                    any_nonzero_merged = True

                # Outward-enclosed batched FP64 Lean swiglu_cluster_merge_error certificate
                if (
                    raw_unsafe
                    or root_unsafe
                    or rb_bad
                    or (not norms_finite)
                    or (not math.isfinite(g_fp_dist))
                    or (not math.isfinite(g_amp_fp))
                    or _has_ieee_subnormal_or_nonfinite(g_bar_64)
                    or _has_ieee_subnormal_or_nonfinite(u_hat_64)
                    or _has_ieee_subnormal_or_nonfinite(d_hat_64)
                ):
                    total_cert = float("inf")
                    continue

                if not math.isfinite(total_cert):
                    continue

                gbar_norm = _safe_vec_norm(g_bar_64, dim=1)  # [B_c]
                g_vec_norms = _safe_vec_norm(g_ref_b, dim=2)  # [B_c, m_sz]
                gate_dists_raw = _safe_vec_norm(g_ref_b - g_bar_64.unsqueeze(1), dim=2)
                gate_dists_up = (
                    gate_dists_raw + 4.0 * u64 * (g_vec_norms + gbar_norm.unsqueeze(1))
                ) * (1.0 + g_fp_dist)
                gate_terms, gate_inf = _safe_pos_prod_upper_tensor(c11_t, d_ref_n, u_ref_n, gate_dists_up, r_b_t, r_b_t)
                if gate_inf or _has_ieee_subnormal_or_nonfinite(gate_terms):
                    total_cert = float("inf")
                    continue
                gate_term_vec = gate_terms.sum(dim=1) * (1.0 + float(m_sz + 4) * u64)

                # Batched exact amplitude discrepancy ||sum d_i u_i^T - d_hat u_hat^T||_2
                # with per-term geometric log-domain balancing so 10^±200 scales never underflow QR/SVD!
                d_aug = torch.cat([d_ref_b, -d_hat_64.unsqueeze(-1)], dim=-1)  # [B_c, d_out, m_sz+1]
                u_aug = torch.cat([u_ref_b, u_hat_64.unsqueeze(1)], dim=1)     # [B_c, m_sz+1, d_in]
                dn_aug = _safe_vec_norm(d_aug, dim=1)  # [B_c, m_sz+1]
                un_aug = _safe_vec_norm(u_aug, dim=2)  # [B_c, m_sz+1]
                if bool(((~torch.isfinite(dn_aug)) | (~torch.isfinite(un_aug))).any().item()):
                    total_cert = float("inf")
                    continue
                pos_term = (dn_aug > 0.0) & (un_aug > 0.0)
                nz_a = pos_term.any(dim=1)  # [B_c]
                log_du = torch.where(
                    pos_term,
                    torch.log(torch.where(pos_term, dn_aug, torch.ones_like(dn_aug)))
                    + torch.log(torch.where(pos_term, un_aug, torch.ones_like(un_aug))),
                    torch.full_like(dn_aug, float("-inf")),
                )
                log_max = torch.where(nz_a, log_du.amax(dim=1), torch.zeros(bc, dtype=torch.float64, device=work_dev))
                if bool((nz_a & (log_max.abs() > 2800.0)).any().item()):
                    total_cert = float("inf")
                    continue
                w_bal = torch.where(
                    pos_term,
                    torch.exp(0.5 * torch.clamp(log_du - log_max.unsqueeze(1), min=-1400.0, max=0.0)),
                    torch.zeros_like(dn_aug),
                )
                dn_safe_j = torch.where(pos_term, dn_aug, torch.ones_like(dn_aug))
                un_safe_j = torch.where(pos_term, un_aug, torch.ones_like(un_aug))
                d_aug_u = torch.where(
                    pos_term.unsqueeze(1),
                    (d_aug / dn_safe_j.unsqueeze(1)) * w_bal.unsqueeze(1),
                    torch.zeros_like(d_aug),
                )
                u_aug_u = torch.where(
                    pos_term.unsqueeze(2),
                    (u_aug / un_safe_j.unsqueeze(2)) * w_bal.unsqueeze(2),
                    torch.zeros_like(u_aug),
                )
                _, rd_a = torch.linalg.qr(d_aug_u, mode="reduced")
                _, ru_a = torch.linalg.qr(u_aug_u.transpose(1, 2), mode="reduced")
                sv0 = torch.linalg.svdvals(torch.bmm(rd_a, ru_a.transpose(1, 2)))[:, 0]
                term_norms_u = (_safe_vec_norm(d_aug_u, dim=1) * _safe_vec_norm(u_aug_u, dim=2)).sum(dim=1)
                sv0_upper = sv0 + g_amp_fp * term_norms_u
                qtr_sc = torch.exp(0.25 * torch.clamp(log_max, min=-2800.0, max=2800.0))
                amp_prod, amp_inf = _safe_pos_prod_upper_tensor(
                    torch.where(nz_a, sv0_upper, torch.zeros_like(sv0_upper)),
                    qtr_sc,
                    qtr_sc,
                    qtr_sc,
                    qtr_sc,
                    gbar_norm,
                    r_b_t,
                    r_b_t,
                )
                amp_term_vec = torch.where(nz_a, amp_prod, torch.zeros_like(amp_prod))
                if amp_inf or _has_ieee_subnormal_or_nonfinite(amp_term_vec):
                    total_cert = float("inf")
                    continue

                cert_vec = (gate_term_vec + amp_term_vec) * (1.0 + 16.0 * u64)
                if _has_ieee_subnormal_or_nonfinite(cert_vec):
                    total_cert = float("inf")
                    continue
                chunk_sum = float(cert_vec.sum(dtype=torch.float64).item()) * (1.0 + float(bc + 8) * u64)
                total_cert = (total_cert + chunk_sum) * (1.0 + 4.0 * u64) if math.isfinite(chunk_sum) else float("inf")

    # Step 3: Vectorized FP64 forward-evaluation accumulation rounding enclosure (ZERO .cpu()/.tolist()!)
    all_clean_fp64 = (
        (not _has_ieee_subnormal_or_nonfinite(wg_orig_w))
        and (not _has_ieee_subnormal_or_nonfinite(wu_orig_w))
        and (not _has_ieee_subnormal_or_nonfinite(wd_orig_w))
        and (not _has_ieee_subnormal_or_nonfinite(g_out_w))
        and (not _has_ieee_subnormal_or_nonfinite(u_out_w))
        and (not _has_ieee_subnormal_or_nonfinite(d_out_w))
    )
    if any_nonzero_merged and math.isfinite(total_cert):
        g_fp_orig = _gamma_dtype(d_ff + 2 * d_in + 8, torch.float64)
        g_fp_mrg = _gamma_dtype(target_i + 2 * d_in + 8, torch.float64)
        if (not all_clean_fp64) or rb_bad or (not math.isfinite(g_fp_orig)) or (not math.isfinite(g_fp_mrg)):
            total_cert = float("inf")
        else:
            dn_o = _safe_vec_norm(wd_orig_w, dim=0)
            un_o = _safe_vec_norm(wu_orig_w, dim=1)
            gn_o = _safe_vec_norm(wg_orig_w, dim=1)
            dn_m = _safe_vec_norm(d_out_w, dim=0)
            un_m = _safe_vec_norm(u_out_w, dim=1)
            gn_m = _safe_vec_norm(g_out_w, dim=1)
            t_o, inf_o = _safe_pos_prod_upper_tensor(dn_o, un_o, gn_o, r_b_t, r_b_t)
            t_m, inf_m = _safe_pos_prod_upper_tensor(dn_m, un_m, gn_m, r_b_t, r_b_t)
            if inf_o or inf_m or _has_ieee_subnormal_or_nonfinite(t_o) or _has_ieee_subnormal_or_nonfinite(t_m):
                total_cert = float("inf")
            else:
                s_o = float(t_o.sum(dtype=torch.float64).item())
                s_m = float(t_m.sum(dtype=torch.float64).item())
                fp_add = (g_fp_orig * s_o + g_fp_mrg * s_m) * (1.0 + 32.0 * u64)
                total_cert = (total_cert + fp_add) * (1.0 + 16.0 * u64) if math.isfinite(fp_add) else float("inf")

    g_res, u_res, d_res = _finish_dev(g_out_w, u_out_w, d_out_w)
    return g_res, u_res, d_res, {
        "total_merge_cert_bound": float(total_cert),
        "n_merged_clusters": int(n_merged),
        "max_cluster_size": int(max_cluster_size),
        "sign_conflict_merges": int(sign_conflicts),
        "gpu_fast_compile": True,
    }


def merge_swiglu_neurons_gauge_invariant(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    target_ffn_size: int,
    *,
    sigma_x: Optional[torch.Tensor] = None,
    g_down: Optional[torch.Tensor] = None,
    r_bound: Optional[float] = None,
    ridge: float = 1e-6,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
    gpu_fast_compile: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Gauge-invariant SwiGLU neuron clustering and reduced-rank merging.

    On CUDA (or when ``gpu_fast_compile=True``), executes 100% vectorized on ``compute_device``
    with ZERO ``.cpu()``, ZERO ``.tolist()``, and ZERO ``Fraction`` calls while enforcing hard
    member-level sign compatibility and outward-enclosed FP64 Lean ``swiglu_cluster_merge_error``
    bounds. On CPU (``gpu_fast_compile=False``/default), preserves the exact canonical-ordering
    Fraction tie-breaking baseline.
    """
    with _no_autocast_ctx():
        return _merge_swiglu_neurons_gauge_invariant_impl(
            w_gate, w_up, w_down, target_ffn_size,
            sigma_x=sigma_x, g_down=g_down, r_bound=r_bound, ridge=ridge,
            compute_device=compute_device, solver_dtype=solver_dtype,
            use_megakernel=use_megakernel, gpu_fast_compile=gpu_fast_compile,
        )


def _merge_swiglu_neurons_gauge_invariant_impl(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    target_ffn_size: int,
    *,
    sigma_x: Optional[torch.Tensor] = None,
    g_down: Optional[torch.Tensor] = None,
    r_bound: Optional[float] = None,
    ridge: float = 1e-6,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
    gpu_fast_compile: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    target_i = _validate_int_scalar(target_ffn_size, "target_ffn_size", min_val=1)
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    orig_dev = w_gate.device
    work_dev = _resolve_compute_device(compute_device, orig_dev)
    work_dt = (
        torch.float64
        if (solver_dtype is None and compute_device is None)
        else _resolve_solver_dtype(solver_dtype, work_dev)
    )
    use_mk = (work_dev.type == "cuda") if use_megakernel is None else bool(use_megakernel)
    mk = _try_import_v70_megakernel(use_mk and (work_dt in (torch.float32, torch.float64)), work_dev)
    use_gpu_fast = (work_dev.type == "cuda") if gpu_fast_compile is None else bool(gpu_fast_compile)
    if use_gpu_fast:
        return _merge_swiglu_neurons_gpu_fast(
            w_gate,
            w_up,
            w_down,
            target_i,
            sigma_x=sigma_x,
            g_down=g_down,
            r_bound=r_bound,
            r_val=r_val,
            orig_dev=orig_dev,
            work_dev=work_dev,
            work_dt=work_dt,
            mk=mk,
        )

    # Keep exact FP64 original inputs for B12b exact Fraction tie-breaking & B12c certificates!
    wg_orig = _to_f64(w_gate).to(device=orig_dev)
    wu_orig = _to_f64(w_up).to(device=orig_dev)
    wd_orig = _to_f64(w_down).to(device=orig_dev)
    _validate_finite(wg_orig, "w_gate")
    _validate_finite(wu_orig, "w_up")
    _validate_finite(wd_orig, "w_down")
    wg_in = wg_orig
    wu_in = wu_orig
    wd_in = wd_orig
    wg64, wu64, wd64 = swiglu_canonicalize_gauge(wg_orig, wu_orig, wd_orig)
    _validate_finite(wg64, "w_gate")
    _validate_finite(wu64, "w_up")
    _validate_finite(wd64, "w_down")
    d_ff, d_in = wg64.shape
    d_out = wd64.shape[0]
    r_b = math.sqrt(float(d_in)) if r_bound is None else _validate_finite_scalar(r_bound, "r_bound", min_val=0.0)

    if target_i >= d_ff:
        if target_i == d_ff:
            return wg_orig, wu_orig, wd_orig, {"total_merge_cert_bound": 0.0, "n_merged_clusters": 0, "max_cluster_size": 1, "sign_conflict_merges": 0}
        pad = target_i - d_ff
        wg_p = torch.cat([wg_orig, torch.zeros((pad, d_in), dtype=torch.float64, device=orig_dev)], dim=0)
        wu_p = torch.cat([wu_orig, torch.zeros((pad, d_in), dtype=torch.float64, device=orig_dev)], dim=0)
        wd_p = torch.cat([wd_orig, torch.zeros((d_out, pad), dtype=torch.float64, device=orig_dev)], dim=1)
        return wg_p, wu_p, wd_p, {"total_merge_cert_bound": 0.0, "n_merged_clusters": 0, "max_cluster_size": 1, "sign_conflict_merges": 0}

    # Step 0: Canonical gauge-invariant pre-ordering of ALL candidates BEFORE clustering (B12b!)
    d_n0 = _safe_vec_norm(wd64, dim=0)
    u_n0 = _safe_vec_norm(wu64, dim=1)
    pre_perm_list = _canonical_order_swiglu_neurons(wg64, wd64, wu64, d_n0, u_n0, wd_orig, wu_orig)
    pre_perm_orig = torch.tensor(pre_perm_list, dtype=torch.long, device=orig_dev)
    wg64 = wg64[pre_perm_orig]
    wu64 = wu64[pre_perm_orig]
    wd64 = wd64[:, pre_perm_orig]
    wg_orig = wg_orig[pre_perm_orig]
    wu_orig = wu_orig[pre_perm_orig]
    wd_orig = wd_orig[:, pre_perm_orig]

    # Move working matrices ONCE onto (work_dev, work_dt) for GPU metric/clustering/SVD acceleration!
    wg = _to_solver(wg64, dtype=work_dt, device=work_dev)
    wu = _to_solver(wu64, dtype=work_dt, device=work_dev)
    wd = _to_solver(wd64, dtype=work_dt, device=work_dev)
    wg_orig_w = _to_solver(wg_orig, dtype=torch.float64, device=work_dev)
    wu_orig_w = _to_solver(wu_orig, dtype=torch.float64, device=work_dev)
    wd_orig_w = _to_solver(wd_orig, dtype=torch.float64, device=work_dev)

    sigma_sqrt = sigma_inv = g_down_sqrt = g_down_inv = None
    if sigma_x is not None:
        sigma_sqrt, sigma_inv, _, _ = _spd_sqrt_and_inv_sqrt(
            sigma_x.detach().to(device=work_dev), ridge=r_val, exact=(r_val == 0.0), dtype=work_dt
        )
    if g_down is not None:
        g_down_sqrt, g_down_inv, _, _ = _spd_sqrt_and_inv_sqrt(
            g_down.detach().to(device=work_dev), ridge=r_val, exact=(r_val == 0.0), dtype=work_dt
        )

    # Signed gate fingerprints in Sigma^{1/2} geometry + scale-safe gauge-invariant importance score
    g_metric = wg if sigma_sqrt is None else (wg @ sigma_sqrt)
    u_metric = wu if sigma_sqrt is None else (wu @ sigma_sqrt)
    d_metric = wd if g_down_sqrt is None else (g_down_sqrt @ wd)
    importance = _safe_triple_product(
        _safe_vec_norm(d_metric, dim=0),
        _safe_vec_norm(u_metric, dim=1),
        _safe_vec_norm(g_metric, dim=1),
    )

    g_norms = _safe_vec_norm(g_metric, dim=1, keepdim=True, dtype=work_dt)
    g_unit = torch.where(
        g_norms > 0.0,
        g_metric / torch.where(g_norms > 0.0, g_norms, torch.ones_like(g_norms)),
        torch.zeros_like(g_metric),
    )

    # Step 1: Hard member-level sign-preserving clustering down to target_i on work_dev (B12a!)
    cluster_lists: List[List[int]]
    if target_i == 1:
        cluster_lists = [list(range(d_ff))]
    elif d_ff <= 1024:
        cluster_lists = _cluster_swiglu_hemisphere(list(range(d_ff)), target_i, g_metric, g_unit, importance, work_dev, mk=mk)
    else:
        dir_groups, gu_u, gm_u, imp_u = _deduplicate_swiglu_directions(g_unit, g_metric, importance, work_dev)
        n_u = len(dir_groups)
        if n_u <= 1024 and n_u >= target_i:
            u_clusters = _cluster_swiglu_hemisphere(list(range(n_u)), target_i, gm_u, gu_u, imp_u, work_dev, mk=mk)
            cluster_lists = []
            for uc in u_clusters:
                flat_mems: List[int] = []
                for gid in uc:
                    flat_mems.extend(dir_groups[gid])
                cluster_lists.append(flat_mems)
        elif n_u < target_i:
            cluster_lists = [list(g) for g in dir_groups]
            while len(cluster_lists) < target_i:
                splittable = [idx for idx, cm in enumerate(cluster_lists) if len(cm) > 1]
                if not splittable:
                    break
                s_idx = max(splittable, key=lambda idx: (len(cluster_lists[idx]), -cluster_lists[idx][0]))
                cm = cluster_lists[s_idx]
                half = len(cm) // 2
                cluster_lists[s_idx] = cm[:half]
                cluster_lists.append(cm[half:])
        else:
            u_clusters_opt: Optional[List[List[int]]] = None
            if target_i == 2:
                u_clusters_opt = _large_scale_bfs_bipartition(gu_u, imp_u)
            if u_clusters_opt is not None:
                u_clusters = u_clusters_opt
            else:
                u_clusters = _cluster_swiglu_hemisphere(list(range(n_u)), target_i, gm_u, gu_u, imp_u, work_dev, mk=mk)
            cluster_lists = []
            for uc in u_clusters:
                flat_mems = []
                for gid in uc:
                    flat_mems.extend(dir_groups[gid])
                cluster_lists.append(flat_mems)

    # Step 2: Merge each cluster reusing precomputed (d_metric, u_metric) — batch output transfer ONCE (A1)!
    merged_g_w: List[torch.Tensor] = []
    merged_u_w: List[torch.Tensor] = []
    merged_d_w: List[torch.Tensor] = []
    total_cert = 0.0
    n_merged = 0
    sign_conflicts = 0
    any_nonzero_merged = False

    for members in cluster_lists:
        if len(members) == 1:
            j0 = members[0]
            g_s0 = wg_orig_w[j0]
            u_s0 = wu_orig_w[j0]
            d_s0 = wd_orig_w[:, j0]
            if (
                _has_ieee_subnormal_or_nonfinite(g_s0)
                or _has_ieee_subnormal_or_nonfinite(u_s0)
                or _has_ieee_subnormal_or_nonfinite(d_s0)
            ):
                total_cert = float("inf")
            merged_g_w.append(g_s0)
            merged_u_w.append(u_s0)
            merged_d_w.append(d_s0)
            continue
        m_t = torch.tensor(members, dtype=torch.long, device=work_dev)
        n_merged += 1
        if _cluster_has_sign_conflict_exact(g_unit[m_t], mk=mk):
            sign_conflicts += 1
        g_bar, u_hat, d_hat, c_cert = _merge_swiglu_cluster(
            wg[m_t],
            wu[m_t],
            wd[:, m_t],
            sigma_sqrt=sigma_sqrt,
            sigma_inv=sigma_inv,
            g_down_sqrt=g_down_sqrt,
            g_down_inv=g_down_inv,
            r_bound=r_b,
            g_orig_vecs=wg_orig_w[m_t],
            u_orig_vecs=wu_orig_w[m_t],
            d_orig_vecs=wd_orig_w[:, m_t],
            u_eff_pre=u_metric[m_t],
            d_eff_pre=d_metric[:, m_t],
        )
        orig_nz = bool((wu_orig_w[m_t].abs().max().item() > 0.0) and (wd_orig_w[:, m_t].abs().max().item() > 0.0))
        hat_nz = bool((u_hat.abs().max().item() > 0.0) and (d_hat.abs().max().item() > 0.0))
        if orig_nz or hat_nz:
            any_nonzero_merged = True
        total_cert = (total_cert + c_cert) if (math.isfinite(total_cert) and math.isfinite(c_cert)) else float("inf")
        merged_g_w.append(g_bar.to(dtype=torch.float64))
        merged_u_w.append(u_hat.to(dtype=torch.float64))
        merged_d_w.append(d_hat.to(dtype=torch.float64))

    # Canonical output neuron ordering with ONE batched transfer to orig_dev (A1) & exact Fraction tie-break (B12b!)
    g_raw_out = torch.stack(merged_g_w, dim=0).to(device=orig_dev, dtype=torch.float64)
    u_raw_out = torch.stack(merged_u_w, dim=0).to(device=orig_dev, dtype=torch.float64)
    d_raw_out = torch.stack(merged_d_w, dim=1).to(device=orig_dev, dtype=torch.float64)
    out_perm_list = _canonical_order_swiglu_neurons(
        g_raw_out,
        d_raw_out,
        u_raw_out,
        _safe_vec_norm(d_raw_out, dim=0),
        _safe_vec_norm(u_raw_out, dim=1),
        d_raw_out,
        u_raw_out,
    )
    out_perm = torch.tensor(out_perm_list, dtype=torch.long, device=orig_dev)
    g_out = g_raw_out[out_perm]
    u_out = u_raw_out[out_perm]
    d_out_mat = d_raw_out[:, out_perm]

    # Enclose FP64 forward-evaluation accumulation rounding across BOTH original & merged sums (B12c!)
    active_in_idx = torch.nonzero(
        (wu_in != 0.0).any(dim=1) & (wd_in != 0.0).any(dim=0), as_tuple=False
    ).reshape(-1).tolist()
    active_out_idx = torch.nonzero(
        (u_out != 0.0).any(dim=1) & (d_out_mat != 0.0).any(dim=0), as_tuple=False
    ).reshape(-1).tolist()
    all_clean_fp64 = (
        (not _has_ieee_subnormal_or_nonfinite(wg_in))
        and (not _has_ieee_subnormal_or_nonfinite(wu_in))
        and (not _has_ieee_subnormal_or_nonfinite(wd_in))
        and (not _has_ieee_subnormal_or_nonfinite(g_out))
        and (not _has_ieee_subnormal_or_nonfinite(u_out))
        and (not _has_ieee_subnormal_or_nonfinite(d_out_mat))
    )
    exact_zero_accum = (
        (not any_nonzero_merged)
        and all_clean_fp64
        and (
            (len(active_in_idx) == 0 and len(active_out_idx) == 0)
            or (
                len(active_in_idx) == 1
                and len(active_out_idx) == 1
                and bool(torch.equal(wg_in[active_in_idx[0]], g_out[active_out_idx[0]]))
                and bool(torch.equal(wu_in[active_in_idx[0]], u_out[active_out_idx[0]]))
                and bool(torch.equal(wd_in[:, active_in_idx[0]], d_out_mat[:, active_out_idx[0]]))
            )
        )
    )
    if (not exact_zero_accum) and math.isfinite(total_cert):
        if not all_clean_fp64:
            total_cert = float("inf")
        else:
            def _swiglu_forward_sum_sc(g_m: torch.Tensor, u_m: torch.Tensor, d_m: torch.Tensor) -> Tuple[float, int]:
                gn_l = _safe_vec_norm(g_m, dim=1).detach().cpu().tolist()
                un_l = _safe_vec_norm(u_m, dim=1).detach().cpu().tolist()
                dn_l = _safe_vec_norm(d_m, dim=0).detach().cpu().tolist()
                acc_sc = (0.0, 0)
                for dn_v, un_v, gn_v in zip(dn_l, un_l, gn_l):
                    term_n = _safe_pos_prod_upper_scalar(float(dn_v), float(un_v), float(gn_v), r_b, r_b)
                    if not math.isfinite(term_n):
                        return (1.0, 2000)
                    if term_n > 0.0:
                        acc_sc = _sc_add_upper(acc_sc, math.frexp(term_n))
                return acc_sc

            g_fp_orig = _gamma_dtype(d_ff + 2 * d_in + 8, torch.float64)
            g_fp_mrg = _gamma_dtype(int(g_out.shape[0]) + 2 * d_in + 8, torch.float64)
            if (not math.isfinite(g_fp_orig)) or (not math.isfinite(g_fp_mrg)):
                total_cert = float("inf")
            else:
                orig_sc = _swiglu_forward_sum_sc(wg_in, wu_in, wd_in)
                mrg_sc = _swiglu_forward_sum_sc(g_out, u_out, d_out_mat)
                fp_orig_sc = _sc_mul_upper(math.frexp(g_fp_orig), orig_sc) if orig_sc[0] > 0.0 else (0.0, 0)
                fp_mrg_sc = _sc_mul_upper(math.frexp(g_fp_mrg), mrg_sc) if mrg_sc[0] > 0.0 else (0.0, 0)
                base_sc = math.frexp(total_cert) if total_cert > 0.0 else (0.0, 0)
                tot_sc = _sc_add_upper(base_sc, _sc_add_upper(fp_orig_sc, fp_mrg_sc))
                total_cert = _sc_to_float_upper(tot_sc)

    return g_out, u_out, d_out_mat, {
        "total_merge_cert_bound": total_cert,
        "n_merged_clusters": n_merged,
        "max_cluster_size": max(len(c) for c in cluster_lists),
        "sign_conflict_merges": sign_conflicts,
    }


# =============================================================================
# 5. ViT -> Normalized BiExpScan2D Kronecker LS + Rank-S Summary Relay
# =============================================================================


def build_norm_bi_line(n: int, rho: float, device: Optional[torch.device] = None) -> torch.Tensor:
    """Exact Lean ``normBiLine n rho``: row-normalized ``T_{ij} = rho^{|i-j|}``."""
    n_i = _validate_int_scalar(n, "n", min_val=1)
    rho_f = _validate_finite_scalar(rho, "rho", min_val=0.0)
    idx = torch.arange(n_i, dtype=torch.float64, device=device)
    dist = torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0))
    if rho_f == 0.0:
        mat = torch.eye(n_i, dtype=torch.float64, device=device)
    else:
        mat = torch.pow(torch.tensor(rho_f, dtype=torch.float64, device=device), dist)
    row_sums = mat.sum(dim=1, keepdim=True).clamp(min=1e-300)
    return mat / row_sums


def build_axial2d_flat(
    h: int,
    w: int,
    rho_y: float,
    rho_x: float,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact Lean ``axial2DFlat H W rho_y rho_x = normBiLine(H, rho_y) kron normBiLine(W, rho_x)``."""
    ay = build_norm_bi_line(h, rho_y, device=device)
    ax = build_norm_bi_line(w, rho_x, device=device)
    return torch.kron(ay, ax)


def fit_axial_biexp_and_summary_relay(
    a_samples: torch.Tensor,
    h: int,
    w: int,
    *,
    bands: Sequence[Tuple[float, float]] = (
        (0.0, 0.0),
        (0.5, 0.5),
        (0.875, 0.875),
        (0.9375, 0.9375),
    ),
    f_metric: Optional[torch.Tensor] = None,
    summary_rank: int = 4,
    sample_weights: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
) -> Dict[str, Any]:
    """Fit ``BiExpScan2D`` dictionary + optimal rank-``S`` summary relay.

    Directly implements Lean ``vit_content_variance_decomp``,
    ``frob_subspace_normal_eq_optimal``, and ``axial_scan_relay_transport_cert``.
    With default ``ridge=0.0`` (exact contract), solves the metric-weighted dictionary
    least-squares problem directly via rank-revealing SVD ``lstsq`` on the stacked
    design matrix ``[vec(K_i F)]`` (scale-invariant and immune to tiny ``F`` shrinkage)
    and reports both absolute and scale-relative normal-equation stationarity residuals.
    """
    r_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    s_rank_i = _validate_int_scalar(summary_rank, "summary_rank", min_val=0)
    a64 = _to_f64(a_samples)
    _validate_finite(a64, "a_samples")
    if a64.ndim == 2:
        a64 = a64.unsqueeze(0)
    if a64.ndim != 3 or a64.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D or 3D a_samples, got shape {tuple(a64.shape)}")
    n_samp, p_len, p_len2 = a64.shape
    if p_len != h * w or p_len2 != h * w:
        raise ValueError(f"Expected [{h * w}, {h * w}] attention matrices, got {tuple(a64.shape)}")
    device = a64.device

    if sample_weights is None:
        w_s = torch.ones(n_samp, dtype=torch.float64, device=device)
    else:
        w_s = _to_f64(sample_weights).to(device=device)
        _validate_finite(w_s, "sample_weights")
        if w_s.shape != (n_samp,) or bool((w_s < 0.0).any().item()) or float(w_s.sum().item()) <= 0.0:
            raise ValueError("sample_weights must have shape [N], nonnegative entries, and positive sum")
    w_tot = float(w_s.sum().item())

    if f_metric is None:
        f_mat = torch.eye(p_len, dtype=torch.float64, device=device)
    else:
        f_mat = _to_f64(f_metric).to(device=device)
        _validate_finite(f_mat, "f_metric")
        if f_mat.ndim != 2 or f_mat.shape[0] != p_len:
            raise ValueError(f"f_metric must have shape [{p_len}, D], got {tuple(f_mat.shape)}")

    # Weighted mean attention A_bar & irreducible content-dependent variance lower bound
    a_bar = (w_s.view(n_samp, 1, 1) * a64).sum(dim=0) / w_tot
    content_var_lb = 0.0
    for idx in range(n_samp):
        diff_f = (a64[idx] - a_bar) @ f_mat
        content_var_lb += float(w_s[idx].item()) * float((diff_f * diff_f).sum().item())

    # Build BiExpScan2D dictionary K_b and solve exact least-squares in metric F
    n_bands = len(bands)
    k_dict = [build_axial2d_flat(h, w, ry, rx, device=device) for ry, rx in bands]
    kf_list = [kb @ f_mat for kb in k_dict]
    abf = a_bar @ f_mat

    if n_bands == 0:
        c_star = torch.empty((0,), dtype=torch.float64, device=device)
    elif r_val == 0.0:
        # Exact rank-revealing lstsq directly on design matrix Phi = [vec(K_i F)] (avoids kappa^2!)
        phi = torch.stack([kf.reshape(-1) for kf in kf_list], dim=1)  # [P*D, n_bands]
        target_vec = abf.reshape(-1, 1)
        c_star = torch.linalg.lstsq(phi, target_vec, driver="gelsd").solution.squeeze(-1)
    else:
        gram = torch.zeros((n_bands, n_bands), dtype=torch.float64, device=device)
        rhs = torch.zeros(n_bands, dtype=torch.float64, device=device)
        for i in range(n_bands):
            rhs[i] = (kf_list[i] * abf).sum()
            for j in range(i, n_bands):
                val = (kf_list[i] * kf_list[j]).sum()
                gram[i, j] = val
                gram[j, i] = val
        c_star = _solve_sym_normal_eq(gram, rhs.unsqueeze(-1), ridge=r_val).squeeze(-1)

    k_scan = torch.zeros((p_len, p_len), dtype=torch.float64, device=device)
    for i in range(n_bands):
        k_scan = k_scan + c_star[i] * k_dict[i]

    # Verify both absolute and scale-relative normal-equation stationarity residuals
    res_f = (k_scan - a_bar) @ f_mat
    abf_norm = float(torch.linalg.norm(abf).item())
    normal_eq_res = 0.0
    normal_eq_rel_res = 0.0
    for i in range(n_bands):
        ip = abs(float((kf_list[i] * res_f).sum().item()))
        normal_eq_res = max(normal_eq_res, ip)
        kf_norm = float(torch.linalg.norm(kf_list[i]).item())
        denom = kf_norm * max(abf_norm, float(torch.linalg.norm(res_f).item()))
        if denom > 0.0:
            normal_eq_rel_res = max(normal_eq_rel_res, ip / denom)
    dict_residual_frob_sq = float((res_f * res_f).sum().item())

    # Optimal rank-S summary relay on residual R = A_bar - K_scan (fixed scan optimum!)
    r_mat = a_bar - k_scan
    u_r, s_r, vh_r = torch.linalg.svd(r_mat, full_matrices=False)
    s_eff = min(s_rank_i, int(s_r.numel()))
    if s_eff > 0:
        root_s = torch.sqrt(s_r[:s_eff])
        a_ps = u_r[:, :s_eff] * root_s.unsqueeze(0)
        a_sp = root_s.unsqueeze(1) * vh_r[:s_eff, :]
    else:
        a_ps = torch.zeros((p_len, 0), dtype=torch.float64, device=device)
        a_sp = torch.zeros((0, p_len), dtype=torch.float64, device=device)

    relay = a_ps @ a_sp
    total_err_mat = a_bar - (k_scan + relay)
    total_op_err = _op_norm(total_err_mat)
    eckart_young_lb = float(s_r[s_eff].item()) if s_eff < s_r.numel() else 0.0

    return {
        "a_bar": a_bar,
        "c_star": c_star,
        "k_scan": k_scan,
        "a_ps": a_ps,
        "a_sp": a_sp,
        "content_var_lb": content_var_lb,
        "dict_residual_frob_sq": dict_residual_frob_sq,
        "normal_eq_max_res": normal_eq_res,
        "normal_eq_rel_res": normal_eq_rel_res,
        "ridge_used": r_val,
        "total_op_err": total_op_err,
        "eckart_young_lb": eckart_young_lb,
    }


# =============================================================================
# 6. Forward-Only S2 Calibration Sketch Collector (0 Teacher Backprop!)
# =============================================================================


@dataclass
class DeltaSublayerSketch:
    """Forward-only S2 statistics for one teacher DeltaNet sublayer.

    ``sigma_x`` and ``ffn_sigma_x`` are collected in gain-free normalized coordinates
    (matching the exact student inputs after RMSNorm gain absorption).
    ``sigma_k``, ``sigma_q``, and ``g_k`` are collected in recurrence-effective
    L2-normalized coordinates (matching ``run_gated_delta_recurrence``).
    """

    sigma_x: torch.Tensor  # [d_T, d_T] gain-free post-input-norm covariance
    g_k: torch.Tensor  # [n_k_heads, d_k, d_k]
    g_v: torch.Tensor  # [n_v_heads, d_v, d_v]
    sigma_k: torch.Tensor  # [n_k_heads, d_k, d_k] recurrence-effective L2-normed k
    sigma_q: torch.Tensor  # [n_k_heads, d_k, d_k] recurrence-effective L2-normed q / sqrt(d_k)
    sigma_sts: torch.Tensor  # [n_k_heads, d_k, d_k]
    sigma_sst: torch.Tensor  # [n_v_heads, d_v, d_v]
    decay_mean: float
    beta_mean: float
    ffn_sigma_x: torch.Tensor  # [d_T, d_T] gain-free post-post_attn_norm covariance
    ffn_gate_quantiles: torch.Tensor  # [d_ff, 5]
    ffn_act_energy: torch.Tensor  # [d_ff]
    sigma_h_in: Optional[torch.Tensor] = None  # [d_T, d_T] pre-input-norm residual covariance
    sigma_h_mid: Optional[torch.Tensor] = None  # [d_T, d_T] pre-post_attn_norm residual covariance


@dataclass
class AttnSublayerSketch:
    """Forward-only S2 statistics for one teacher Gated Full-Attention sublayer."""

    sigma_x: torch.Tensor  # [d_T, d_T] gain-free post-input-norm covariance
    gate_quantiles: torch.Tensor  # [5]
    ffn_sigma_x: torch.Tensor  # [d_T, d_T] gain-free post-post_attn_norm covariance
    ffn_gate_quantiles: torch.Tensor  # [d_ff, 5]
    ffn_act_energy: torch.Tensor  # [d_ff]
    sigma_h_in: Optional[torch.Tensor] = None  # [d_T, d_T] pre-input-norm residual covariance
    sigma_h_mid: Optional[torch.Tensor] = None  # [d_T, d_T] pre-post_attn_norm residual covariance


@dataclass
class MacroBlockS2Sketch:
    """Forward-only S2 sketch for one 3:1 teacher macro-block."""

    macro_idx: int
    sigma_in: torch.Tensor  # [d_T, d_T]
    sigma_out: torch.Tensor  # [d_T, d_T]
    cross_out_in: torch.Tensor  # [d_T, d_T]
    cross_lags: Dict[int, torch.Tensor]  # lags 1..3 -> [d_T, d_T] (contiguous-segment safe!)
    g_downstream: torch.Tensor  # [d_T, d_T] activation-aware downstream metric
    g_downstream_surrogate: torch.Tensor  # [d_T, d_T] data-free surrogate G_j^(0)
    hankel_sv: torch.Tensor  # singular values of one-block-row lag matrix [L_1, L_2, L_3]
    delta_sketches: List[DeltaSublayerSketch]
    attn_sketch: AttnSublayerSketch

    @property
    def lag_matrix_sv(self) -> torch.Tensor:
        """Explicit alias for the singular values of the one-block-row temporal lag matrix ``[L_1, L_2, L_3]``."""
        return self.hankel_sv


@dataclass
class S2CalibrationSketch:
    """Complete forward-only S2 calibration sketch (zero teacher backprop)."""

    d_teacher: int
    n_tokens: int
    sigma_global: torch.Tensor  # [d_T, d_T]
    sigma_embed: torch.Tensor  # [d_T, d_T]
    sigma_final: torch.Tensor  # [d_T, d_T]
    g_logit_metric: torch.Tensor  # [d_T, d_T] centered LM-head sensitivity
    macro_sketches: List[MacroBlockS2Sketch]
    zero_backprop_verified: bool = False
    calibration_metadata: Dict[str, Any] = field(default_factory=dict)


def compute_centered_logit_metric(
    lm_head_weight: torch.Tensor,
    final_norm_gain: Optional[torch.Tensor] = None,
    *,
    unit_offset: bool = False,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """Compute shift-invariant LM-head metric ``Gamma_f W_head^T P_V W_head Gamma_f``.

    ``P_V = I - (1/V) 1 1^T`` projects out constant logit shifts invisible to softmax.
    Automatically chunks large vocabularies (``V > chunk_rows``, e.g. ``V = 248,320``)
    directly on ``lm_head_weight.device`` with bounded memory and GPU-native GEMMs!
    """
    with _no_autocast_ctx():
        n_vocab, d_t = int(lm_head_weight.shape[0]), int(lm_head_weight.shape[1])
        dev = lm_head_weight.device
        if n_vocab <= chunk_rows:
            w = absorb_rmsnorm_gain(lm_head_weight, final_norm_gain, unit_offset=unit_offset)
            w_centered = w - w.mean(dim=0, keepdim=True)
            return w_centered.transpose(0, 1) @ w_centered

        gain64: Optional[torch.Tensor] = None
        if final_norm_gain is not None:
            g_raw = _to_f64(final_norm_gain).to(device=dev)
            gain64 = (1.0 + g_raw) if unit_offset else g_raw

        # Pass 1: exact FP64 column mean over vocab chunks on dev (zero full-[V, d] allocation!)
        col_sum = torch.zeros(d_t, dtype=torch.float64, device=dev)
        for r0 in range(0, n_vocab, chunk_rows):
            r1 = min(n_vocab, r0 + chunk_rows)
            blk64 = _to_f64(lm_head_weight[r0:r1]).to(device=dev)
            if gain64 is not None:
                blk64 = blk64 * gain64.unsqueeze(0)
            col_sum += blk64.sum(dim=0, dtype=torch.float64)
        mu64 = col_sum / float(n_vocab)

        # Pass 2: exact FP64 centered Gram accumulation on dev (guaranteed PSD min_eig >= -1e-15; B1!)
        acc = torch.zeros((d_t, d_t), dtype=torch.float64, device=dev)
        for r0 in range(0, n_vocab, chunk_rows):
            r1 = min(n_vocab, r0 + chunk_rows)
            blk64 = _to_f64(lm_head_weight[r0:r1]).to(device=dev)
            if gain64 is not None:
                blk64 = blk64 * gain64.unsqueeze(0)
            blk_c = blk64 - mu64.unsqueeze(0)
            acc += blk_c.transpose(0, 1) @ blk_c
        return 0.5 * (acc + acc.transpose(0, 1))


def _compute_macro_block_gram(
    mb: Any,
    d_t: int,
    device: torch.device,
    matmul_dt: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Compute exact FP64 normalized consuming-projection Gramian ``sum A^T A / ||sum A^T A||_F`` on ``device``."""
    block_acc = torch.zeros((d_t, d_t), dtype=torch.float64, device=device)

    def _add_proj(proj: torch.Tensor, gain_m: torch.Tensor) -> None:
        nonlocal block_acc
        a_abs = proj.detach().to(device=device, dtype=torch.float64) * gain_m.unsqueeze(0)
        block_acc += a_abs.transpose(0, 1) @ a_abs

    for dw in mb.deltas:
        g_in = dw.input_norm_gain.detach().to(device=device, dtype=torch.float64)
        for proj in (dw.in_proj_qkv, dw.in_proj_z, dw.in_proj_a, dw.in_proj_b):
            _add_proj(proj, g_in)
        g_post = dw.post_attn_norm_gain.detach().to(device=device, dtype=torch.float64)
        for proj in (dw.gate_proj, dw.up_proj):
            _add_proj(proj, g_post)
    aw = mb.attn
    g_in = aw.input_norm_gain.detach().to(device=device, dtype=torch.float64)
    for proj in (aw.q_proj, aw.k_proj, aw.v_proj):
        _add_proj(proj, g_in)
    g_post = aw.post_attn_norm_gain.detach().to(device=device, dtype=torch.float64)
    for proj in (aw.gate_proj, aw.up_proj):
        _add_proj(proj, g_post)
    b_norm = max(float(torch.linalg.norm(block_acc).item()), 1e-12)
    return 0.5 * (block_acc + block_acc.transpose(0, 1)) / b_norm


def compute_data_free_downstream_metric(
    canonical_weights: Any,
    macro_idx: int,
    *,
    ridge: float = 1e-3,
    lm_head_weight_scale: float = 1.0,
) -> torch.Tensor:
    """Construct data-free downstream sensitivity surrogate ``G_j^(0) = lambda I + sum w_A A^T A``.

    Aggregates consuming projections from downstream macro-blocks and the centered LM head in exact FP64.
    Explicitly labeled as a surrogate ``G_j^(0)`` per Lean / Idea 2.
    """
    with _no_autocast_ctx():
        lm_raw = canonical_weights.lm_head
        d_t = int(lm_raw.shape[1])
        device = lm_raw.device
        g_mat = ridge * torch.eye(d_t, dtype=torch.float64, device=device)

        # Centered LM head sensitivity (canonical final_norm_gain already resolved; chunked FP64 on device!)
        g_lm = compute_centered_logit_metric(
            lm_raw, canonical_weights.final_norm_gain, unit_offset=False
        )
        g_lm_norm = max(float(torch.linalg.norm(g_lm).item()), 1e-12)
        g_mat = g_mat + lm_head_weight_scale * (g_lm / g_lm_norm)

        n_macros = len(canonical_weights.macro_blocks)
        for m_idx in range(macro_idx, n_macros):
            decay = 0.7 ** (m_idx - macro_idx)
            mb = canonical_weights.macro_blocks[m_idx]
            g_mat = g_mat + decay * _compute_macro_block_gram(mb, d_t, device, torch.float64)

        return 0.5 * (g_mat + g_mat.transpose(0, 1))


def _quantiles_5(vals: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Compute 5 operating-point quantiles [10%, 25%, 50%, 75%, 90%] in float64."""
    if vals.numel() == 0:
        return torch.zeros(5, dtype=torch.float64, device=vals.device)
    if vals.device.type == "cuda" and vals.dtype != torch.float64:
        q32 = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float32, device=vals.device)
        return torch.quantile(vals.to(dtype=torch.float32), q32, dim=dim).to(dtype=torch.float64).transpose(0, -1).contiguous()
    q = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float64, device=vals.device)
    return torch.quantile(_to_f64(vals), q, dim=dim).transpose(0, -1).contiguous()


def _get_model_cfg(model: nn.Module) -> Any:
    """Resolve model config attribute (`cfg` or `config`)."""
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        cfg = getattr(model, "config", None)
    if cfg is None:
        raise AttributeError(f"Model {type(model).__name__} exposes neither .cfg nor .config")
    return cfg


@torch.no_grad()
def collect_s2_sketch(
    teacher: nn.Module,
    calibration_batches: Iterable[Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    *,
    lambda_state: float = 0.25,
    mu_downstream: float = 0.25,
    ridge: float = 1e-4,
    device: Optional[torch.device] = None,
    max_quantile_samples: int = 4096,
    return_device: Optional[Union[torch.device, str]] = None,
    max_sketch_vram_mb: float = 1536.0,
) -> S2CalibrationSketch:
    """Collect forward-only S2 calibration sketch from ``QwenHybridTeacher``.

    Executes strictly inside ``torch.no_grad()`` and ``_no_autocast_ctx()`` (zero teacher
    backpropagation), accumulating ALL Gram matrices, cross-time lags ``1..3``, recurrence-
    effective Delta ``(k', q')`` / ``(S^T S, S S^T)`` moments, gain-free consuming-coordinate
    covariances, SwiGLU gate quantiles, and downstream metrics directly on ``device`` in exact
    FP64 (guaranteeing exact PSD ``min_eig >= -1e-15`` on CUDA, B1!).

    For standard ``QwenHybridTeacher`` / ``ChordV70Model`` teachers, streams macro-block-by-
    macro-block across the calibration frontier so only ONE macro-block's FP64 accumulators,
    traces, and gate sample buffers exist in VRAM at any time (skipping unused ``lm_head``
    ``[B, T, V]`` logits completely, B4!), fitting both ``0.8B`` and ``4B`` on 24 GiB L4.
    When total finalized sketch size fits within ``max_sketch_vram_mb`` (default 1.5 GiB, e.g.
    ``0.8B``) and ``return_device is None``, keeps the sketch resident on ``device`` (zero
    GPU->CPU->GPU bounce, B2!); for larger sketches (e.g. ``4B``), stores finalized per-macro
    summaries in host RAM purely as VRAM-bounded backing storage (0 CPU numerical ops!).
    """
    lam_st = _validate_finite_scalar(lambda_state, "lambda_state", min_val=0.0)
    mu_dn = _validate_finite_scalar(mu_downstream, "mu_downstream", min_val=0.0)
    ridge_val = _validate_finite_scalar(ridge, "ridge", min_val=0.0)
    max_q_samp = _validate_int_scalar(max_quantile_samples, "max_quantile_samples", min_val=1)
    max_vram_mb = _validate_finite_scalar(max_sketch_vram_mb, "max_sketch_vram_mb", min_val=0.0)

    mb_mod = _import_macroblock_module()
    cfg = _get_model_cfg(teacher)
    canonical = mb_mod.extract_qwen35_or_38_macroblocks(teacher.state_dict(), cfg)
    d_t = int(cfg.hidden_size)
    n_macros = int(cfg.n_macro_blocks)
    n_deltas = int(cfg.delta_per_macro)
    n_k_h = int(cfg.delta_num_k_heads)
    n_v_h = int(cfg.delta_num_v_heads)
    d_k = int(cfg.delta_head_k_dim)
    d_v = int(cfg.delta_head_v_dim)
    d_ff = int(cfg.ffn_size)
    eps_t = float(cfg.rms_norm_eps)
    gqa_ratio = n_v_h // n_k_h
    inv_sqrt_dk = 1.0 / math.sqrt(float(d_k))
    l2_norm_eps = 1.0e-6

    t_param = next(teacher.parameters())
    t_device = t_param.device if device is None else torch.device(device)
    acc_dev = t_device
    t_is_fp64 = t_param.dtype == torch.float64
    # Exact FP64 covariance/Gram accumulation on BOTH CUDA (Ozaki INT8 Tensor Core accelerated!) & CPU (B1!)
    matmul_dt = torch.float64
    sample_dt = (
        torch.float16
        if (acc_dev.type == "cuda" and not t_is_fp64 and (d_ff * max_q_samp > 4_000_000))
        else torch.float64
    )
    sample_elem_bytes = 2 if sample_dt == torch.float16 else 8

    # Decide where finalized sketch tensors live: keep on GPU when total finalized footprint fits budget (0.8B!),
    # or offload finalized compact per-macro summaries to host RAM backing storage for huge models (4B/9B, B4!).
    est_sketch_bytes = (
        (4 + n_macros * (8 + 4 * n_deltas + 4)) * d_t * d_t * 8
        + n_macros * (n_deltas * (4 * n_k_h * d_k * d_k + 2 * n_v_h * d_v * d_v) * 8)
    )
    if return_device is not None:
        sketch_store_dev = torch.device(return_device)
    else:
        max_vram_bytes = int(max_vram_mb * 1024.0 * 1024.0)
        sketch_store_dev = acc_dev if (acc_dev.type == "cuda" and est_sketch_bytes <= max_vram_bytes) else torch.device("cpu")

    one_macro_gate_bytes = (n_deltas + 1) * d_ff * max_q_samp * sample_elem_bytes
    sample_stage_dev = (
        acc_dev
        if (acc_dev.type != "cuda" or one_macro_gate_bytes <= 512 * 1024 * 1024)
        else torch.device("cpu")
    )

    was_training = teacher.training
    teacher.eval()
    pre_grad_snapshots: List[Tuple[bool, Optional[torch.Tensor]]] = [
        (p.grad is not None, p.grad.detach().clone() if p.grad is not None else None)
        for p in teacher.parameters()
    ]
    autograd_disabled_inside = not torch.is_grad_enabled()

    def _to_m(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(device=acc_dev, dtype=torch.float64)

    def _sym64(m: torch.Tensor) -> torch.Tensor:
        return 0.5 * (m + m.transpose(-1, -2))

    def _store(t: torch.Tensor) -> torch.Tensor:
        d = t.detach()
        return d if d.device == sketch_store_dev else d.to(device=sketch_store_dev)

    def _new_macro_acc() -> Dict[str, Any]:
        return {
            "in_sum": torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev),
            "out_sum": torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev),
            "cross_sum": torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev),
            "lags_sum": {lag: torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev) for lag in (1, 2, 3)},
            "lags_cnt": {lag: 0 for lag in (1, 2, 3)},
            "d_sig_x": [torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_sig_hin": [torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_sig_hmid": [torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_sig_k": [torch.zeros((n_k_h, d_k, d_k), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_sig_q": [torch.zeros((n_k_h, d_k, d_k), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_sig_sts": [torch.zeros((n_k_h, d_k, d_k), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_sig_sst": [torch.zeros((n_v_h, d_v, d_v), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_decay_sum": [torch.zeros((), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_beta_sum": [torch.zeros((), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_ffn_sig": [torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_ffn_act_e": [torch.zeros(d_ff, dtype=torch.float64, device=acc_dev) for _ in range(n_deltas)],
            "d_gate_samples": [[] for _ in range(n_deltas)],
            "d_gate_cnt": [0 for _ in range(n_deltas)],
            "a_sig_x": torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev),
            "a_sig_hin": torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev),
            "a_sig_hmid": torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev),
            "a_gate_samples": [],
            "a_gate_cnt": 0,
            "a_ffn_sig": torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev),
            "a_ffn_act_e": torch.zeros(d_ff, dtype=torch.float64, device=acc_dev),
            "a_ffn_gate_samples": [],
            "a_ffn_gate_cnt": 0,
        }

    def _accumulate_macro_trace(
        m_acc: Dict[str, Any],
        mb_w: Any,
        m_tr: Dict[str, Any],
        seg_dev: Optional[torch.Tensor],
        bsz: int,
        seq_len: int,
    ) -> None:
        n_tok = bsz * seq_len
        h_in = _to_m(m_tr.pop("h_in"))  # [B, T, d_T] FP64 on acc_dev
        h_out = _to_m(m_tr.pop("h_out"))
        h_in_2d = h_in.reshape(n_tok, d_t)
        h_out_2d = h_out.reshape(n_tok, d_t)
        m_acc["in_sum"] += h_in_2d.transpose(0, 1) @ h_in_2d
        m_acc["out_sum"] += h_out_2d.transpose(0, 1) @ h_out_2d
        m_acc["cross_sum"] += h_out_2d.transpose(0, 1) @ h_in_2d
        del h_out, h_in_2d, h_out_2d

        # Cross-time lags 1..3 respecting contiguous document segment boundaries ON acc_dev (FP64)
        for lag in (1, 2, 3):
            if seq_len > lag:
                cur = h_in[:, lag:, :]
                prev = h_in[:, :-lag, :]
                if seg_dev is not None:
                    same = (seg_dev[:, lag:] == seg_dev[:, :-lag]).reshape(-1)
                    cur_2d = cur.reshape(-1, d_t)[same]
                    prev_2d = prev.reshape(-1, d_t)[same]
                else:
                    cur_2d = cur.reshape(-1, d_t)
                    prev_2d = prev.reshape(-1, d_t)
                if cur_2d.shape[0] > 0:
                    m_acc["lags_sum"][lag] += cur_2d.transpose(0, 1) @ prev_2d
                    m_acc["lags_cnt"][lag] += int(cur_2d.shape[0])
        del h_in

        for d_idx, d_tr in enumerate(m_tr.pop("delta_traces")):
            dw = mb_w.deltas[d_idx]
            if "h_in" in d_tr:
                dh_in = _to_m(d_tr.pop("h_in")).reshape(n_tok, d_t)
                m_acc["d_sig_hin"][d_idx] += dh_in.transpose(0, 1) @ dh_in
                xn_gf = rms_norm_exact(dh_in, eps=eps_t)
                del dh_in
            else:
                g_in_d = _to_m(dw.input_norm_gain)
                xn_gained = _to_m(d_tr.pop("x_norm")).reshape(n_tok, d_t)
                safe_g = torch.where(g_in_d.abs() > 0.0, g_in_d, torch.ones_like(g_in_d))
                xn_gf = torch.where(g_in_d.abs().unsqueeze(0) > 0.0, xn_gained / safe_g.unsqueeze(0), torch.zeros_like(xn_gained))
                del xn_gained
            m_acc["d_sig_x"][d_idx] += xn_gf.transpose(0, 1) @ xn_gf
            del xn_gf

            if "h_mid" in d_tr:
                dh_mid = _to_m(d_tr.pop("h_mid")).reshape(n_tok, d_t)
                m_acc["d_sig_hmid"][d_idx] += dh_mid.transpose(0, 1) @ dh_mid
                fxn_gf = rms_norm_exact(dh_mid, eps=eps_t)
                del dh_mid
            else:
                g_post_d = _to_m(dw.post_attn_norm_gain)
                fxn_gained = _to_m(d_tr.pop("ffn_x_norm")).reshape(n_tok, d_t)
                safe_gp = torch.where(g_post_d.abs() > 0.0, g_post_d, torch.ones_like(g_post_d))
                fxn_gf = torch.where(g_post_d.abs().unsqueeze(0) > 0.0, fxn_gained / safe_gp.unsqueeze(0), torch.zeros_like(fxn_gained))
                del fxn_gained
            m_acc["d_ffn_sig"][d_idx] += fxn_gf.transpose(0, 1) @ fxn_gf
            del fxn_gf

            k_t = _to_m(d_tr.pop("k"))
            q_t = _to_m(d_tr.pop("q"))
            if k_t.shape[2] == n_v_h and n_v_h != n_k_h:
                k_t = k_t.reshape(bsz, seq_len, n_k_h, gqa_ratio, d_k)[:, :, :, 0, :]
                q_t = q_t.reshape(bsz, seq_len, n_k_h, gqa_ratio, d_k)[:, :, :, 0, :]
            k_eff = mb_mod._safe_l2_norm(k_t, l2_norm_eps)
            q_eff = mb_mod._safe_l2_norm(q_t, l2_norm_eps) * inv_sqrt_dk
            k_2d = k_eff.reshape(n_tok, n_k_h, d_k)
            q_2d = q_eff.reshape(n_tok, n_k_h, d_k)
            m_acc["d_sig_k"][d_idx] += torch.einsum("nhi,nhj->hij", k_2d, k_2d)
            m_acc["d_sig_q"][d_idx] += torch.einsum("nhi,nhj->hij", q_2d, q_2d)
            del k_t, q_t, k_eff, q_eff, k_2d, q_2d

            s_raw = d_tr.pop("S_states", None)
            if s_raw is None:
                s_raw = d_tr.pop("S_seq")
            s_seq = _to_m(s_raw).reshape(n_tok, n_v_h, d_v, d_k)
            del s_raw
            sst = torch.einsum("nhvi,nhui->hvu", s_seq, s_seq)
            sts_v = torch.einsum("nhvi,nhvj->hij", s_seq, s_seq)
            sts_k = sts_v.reshape(n_k_h, gqa_ratio, d_k, d_k).mean(dim=1)
            m_acc["d_sig_sst"][d_idx] += sst
            m_acc["d_sig_sts"][d_idx] += sts_k
            del s_seq, sst, sts_v, sts_k

            # Accumulate decay/beta means as 0-D FP64 GPU tensors (ZERO per-batch CPU sync, B2!)
            m_acc["d_decay_sum"][d_idx] += _to_m(d_tr.pop("a")).mean() * float(n_tok)
            m_acc["d_beta_sum"][d_idx] += _to_m(d_tr.pop("beta")).mean() * float(n_tok)

            gp = _to_m(d_tr.pop("ffn_gate_pre")).reshape(n_tok, d_ff)
            up = _to_m(d_tr.pop("ffn_up_pre")).reshape(n_tok, d_ff)
            act = silu_exact(gp) * up
            m_acc["d_ffn_act_e"][d_idx] += (act * act).sum(dim=0, dtype=torch.float64)
            rem_q = max_q_samp - m_acc["d_gate_cnt"][d_idx]
            if rem_q > 0:
                take = gp[:rem_q].to(device=sample_stage_dev, dtype=sample_dt).clone()
                m_acc["d_gate_samples"][d_idx].append(take)
                m_acc["d_gate_cnt"][d_idx] += int(take.shape[0])
            d_tr.clear()
            del gp, up, act

        a_tr = m_tr.pop("attn_trace")
        aw = mb_w.attn
        if "h_in" in a_tr:
            ah_in = _to_m(a_tr.pop("h_in")).reshape(n_tok, d_t)
            m_acc["a_sig_hin"] += ah_in.transpose(0, 1) @ ah_in
            axn_gf = rms_norm_exact(ah_in, eps=eps_t)
            del ah_in
        else:
            g_in_a = _to_m(aw.input_norm_gain)
            axn_g = _to_m(a_tr.pop("x_norm")).reshape(n_tok, d_t)
            safe_ga = torch.where(g_in_a.abs() > 0.0, g_in_a, torch.ones_like(g_in_a))
            axn_gf = torch.where(g_in_a.abs().unsqueeze(0) > 0.0, axn_g / safe_ga.unsqueeze(0), torch.zeros_like(axn_g))
            del axn_g
        m_acc["a_sig_x"] += axn_gf.transpose(0, 1) @ axn_gf
        del axn_gf

        if "h_mid" in a_tr:
            ah_mid = _to_m(a_tr.pop("h_mid")).reshape(n_tok, d_t)
            m_acc["a_sig_hmid"] += ah_mid.transpose(0, 1) @ ah_mid
            afxn_gf = rms_norm_exact(ah_mid, eps=eps_t)
            del ah_mid
        else:
            g_post_a = _to_m(aw.post_attn_norm_gain)
            afxn_g = _to_m(a_tr.pop("ffn_x_norm")).reshape(n_tok, d_t)
            safe_gpa = torch.where(g_post_a.abs() > 0.0, g_post_a, torch.ones_like(g_post_a))
            afxn_gf = torch.where(g_post_a.abs().unsqueeze(0) > 0.0, afxn_g / safe_gpa.unsqueeze(0), torch.zeros_like(afxn_g))
            del afxn_g
        m_acc["a_ffn_sig"] += afxn_gf.transpose(0, 1) @ afxn_gf
        del afxn_gf

        ag_val = a_tr.pop("gate", None)
        if ag_val is not None:
            rem_ag = max_q_samp - m_acc["a_gate_cnt"]
            if rem_ag > 0:
                g_flat = _to_m(ag_val).reshape(-1)[:rem_ag].to(device=sample_stage_dev).clone()
                m_acc["a_gate_samples"].append(g_flat)
                m_acc["a_gate_cnt"] += int(g_flat.numel())
            del ag_val
        agp = _to_m(a_tr.pop("ffn_gate_pre")).reshape(n_tok, d_ff)
        aup = _to_m(a_tr.pop("ffn_up_pre")).reshape(n_tok, d_ff)
        aact = silu_exact(agp) * aup
        m_acc["a_ffn_act_e"] += (aact * aact).sum(dim=0, dtype=torch.float64)
        rem_afg = max_q_samp - m_acc["a_ffn_gate_cnt"]
        if rem_afg > 0:
            take_a = agp[:rem_afg].to(device=sample_stage_dev, dtype=sample_dt).clone()
            m_acc["a_ffn_gate_samples"].append(take_a)
            m_acc["a_ffn_gate_cnt"] += int(take_a.shape[0])
        a_tr.clear()
        m_tr.clear()
        del agp, aup, aact

    def _finalize_macro_local(m_idx: int, m_acc: Dict[str, Any], inv_n: float) -> Dict[str, Any]:
        """Finalize all intra-macro FP64 moments, lag SVD, and gate quantiles ON acc_dev, then move to sketch_store_dev."""
        cross_lags_dev = {
            lag: (
                m_acc["lags_sum"][lag] / float(m_acc["lags_cnt"][lag])
                if m_acc["lags_cnt"][lag] > 0
                else torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev)
            )
            for lag in (1, 2, 3)
        }
        lag_mat = torch.cat([cross_lags_dev[1], cross_lags_dev[2], cross_lags_dev[3]], dim=1)
        _validate_finite(lag_mat, f"lag_mat[{m_idx}]")
        hankel_sv = _store(torch.linalg.svdvals(lag_mat))
        cross_lags = {lag: _store(cross_lags_dev[lag]) for lag in (1, 2, 3)}
        del cross_lags_dev, lag_mat

        d_locals: List[Dict[str, Any]] = []
        for d_idx in range(n_deltas):
            sig_k = _sym64(m_acc["d_sig_k"][d_idx] * inv_n)
            sig_q = _sym64(m_acc["d_sig_q"][d_idx] * inv_n)
            sig_sts = _sym64(m_acc["d_sig_sts"][d_idx] * inv_n)
            sig_sst = _sym64(m_acc["d_sig_sst"][d_idx] * inv_n)
            g_k = _sym64(sig_k + sig_q + lam_st * sig_sts)
            sig_x_d = _sym64(m_acc["d_sig_x"][d_idx] * inv_n)
            ffn_sig_d = _sym64(m_acc["d_ffn_sig"][d_idx] * inv_n)
            sig_hin_d = _sym64(m_acc["d_sig_hin"][d_idx] * inv_n)
            sig_hmid_d = _sym64(m_acc["d_sig_hmid"][d_idx] * inv_n)
            for t_chk, t_nm in ((g_k, "g_k"), (sig_x_d, "delta_sig_x"), (ffn_sig_d, "delta_ffn_sig")):
                _validate_finite(t_chk, f"macro[{m_idx}].delta[{d_idx}].{t_nm}")
            gp_cat = torch.cat(m_acc["d_gate_samples"][d_idx], dim=0).to(device=acc_dev)
            gp_q = _store(_quantiles_5(gp_cat, dim=0))
            m_acc["d_gate_samples"][d_idx].clear()
            del gp_cat
            d_locals.append(
                {
                    "sigma_x": _store(sig_x_d),
                    "g_k": _store(g_k),
                    "sigma_k": _store(sig_k),
                    "sigma_q": _store(sig_q),
                    "sigma_sts": _store(sig_sts),
                    "sigma_sst": _store(sig_sst),
                    "decay_mean": float(m_acc["d_decay_sum"][d_idx].item()) * inv_n,
                    "beta_mean": float(m_acc["d_beta_sum"][d_idx].item()) * inv_n,
                    "ffn_sigma_x": _store(ffn_sig_d),
                    "ffn_gate_quantiles": gp_q,
                    "ffn_act_energy": _store(m_acc["d_ffn_act_e"][d_idx] * inv_n),
                    "sigma_h_in": _store(sig_hin_d),
                    "sigma_h_mid": _store(sig_hmid_d),
                }
            )

        ag_cat = (
            torch.cat(m_acc["a_gate_samples"], dim=0).to(device=acc_dev)
            if m_acc["a_gate_samples"]
            else torch.zeros(1, dtype=torch.float64, device=acc_dev)
        )
        ag_q = _store(_quantiles_5(ag_cat, dim=0))
        m_acc["a_gate_samples"].clear()
        del ag_cat
        afg_cat = torch.cat(m_acc["a_ffn_gate_samples"], dim=0).to(device=acc_dev)
        afg_q = _store(_quantiles_5(afg_cat, dim=0))
        m_acc["a_ffn_gate_samples"].clear()
        del afg_cat
        a_sig_x = _sym64(m_acc["a_sig_x"] * inv_n)
        a_ffn_sig = _sym64(m_acc["a_ffn_sig"] * inv_n)
        _validate_finite(a_sig_x, f"macro[{m_idx}].attn_sig_x")
        _validate_finite(a_ffn_sig, f"macro[{m_idx}].attn_ffn_sig")
        a_sketch = AttnSublayerSketch(
            sigma_x=_store(a_sig_x),
            gate_quantiles=ag_q,
            ffn_sigma_x=_store(a_ffn_sig),
            ffn_gate_quantiles=afg_q,
            ffn_act_energy=_store(m_acc["a_ffn_act_e"] * inv_n),
            sigma_h_in=_store(_sym64(m_acc["a_sig_hin"] * inv_n)),
            sigma_h_mid=_store(_sym64(m_acc["a_sig_hmid"] * inv_n)),
        )
        return {
            "sigma_in": _store(_sym64(m_acc["in_sum"] * inv_n)),
            "sigma_out": _store(_sym64(m_acc["out_sum"] * inv_n)),
            "cross_out_in": _store(m_acc["cross_sum"] * inv_n),
            "cross_lags": cross_lags,
            "hankel_sv": hankel_sv,
            "d_locals": d_locals,
            "attn_sketch": a_sketch,
        }

    sigma_embed_sum = torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev)
    sigma_final_sum = torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev)
    total_tokens = 0
    can_stream_macros = (
        type(teacher) in (mb_mod.QwenHybridTeacher, mb_mod.ChordV70Model)
        and ("forward_with_traces" not in getattr(teacher, "__dict__", {}))
        and (not bool(getattr(teacher, "_disable_macro_streaming", False)))
    )

    try:
        with _no_autocast_ctx():
            macro_locals: List[Dict[str, Any]] = []
            if can_stream_macros:
                batch_items: List[Tuple[torch.Tensor, Optional[torch.Tensor], int, int]] = []
                for batch in calibration_batches:
                    if isinstance(batch, tuple):
                        input_ids, doc_ids = batch
                    else:
                        input_ids, doc_ids = batch, None
                    if input_ids.ndim != 2:
                        raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
                    if doc_ids is not None and tuple(doc_ids.shape) != tuple(input_ids.shape):
                        raise ValueError(
                            f"doc_ids shape {tuple(doc_ids.shape)} != input_ids shape {tuple(input_ids.shape)}"
                        )
                    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
                    if bsz * seq_len == 0:
                        continue
                    total_tokens += bsz * seq_len
                    ids_snap = input_ids.detach().clone()
                    doc_snap = None if doc_ids is None else doc_ids.detach().clone()
                    batch_items.append((ids_snap, doc_snap, bsz, seq_len))
                if total_tokens == 0:
                    raise ValueError("calibration_batches yielded zero tokens")
                inv_n = 1.0 / float(total_tokens)

                frontier_bytes = total_tokens * d_t * int(t_param.element_size())
                frontier_dev = acc_dev if (acc_dev.type != "cuda" or frontier_bytes <= 512 * 1024 * 1024) else torch.device("cpu")
                h_frontier: List[torch.Tensor] = []
                seg_cache: List[Optional[torch.Tensor]] = []

                # Stage 1: Embed frontier on GPU (zero logits alloc!)
                for input_ids, doc_ids, bsz, seq_len in batch_items:
                    ids_dev = input_ids.to(device=t_device)
                    h_emb_raw = teacher.embed_tokens(ids_dev)
                    h_emb = _to_m(h_emb_raw).reshape(bsz * seq_len, d_t)
                    _validate_finite(h_emb, "traces.h_embed")
                    sigma_embed_sum += h_emb.transpose(0, 1) @ h_emb
                    del h_emb, ids_dev
                    h_frontier.append(h_emb_raw.detach().to(device=frontier_dev))
                    if doc_ids is not None:
                        seg_b = mb_mod._compute_doc_segment_ids(doc_ids.to(device=t_device), (bsz, seq_len))
                        seg_cache.append(seg_b.to(device=frontier_dev))
                    else:
                        seg_cache.append(None)

                # Stage 2: Stream ONE macro-block at a time across all batches -> peak S2 VRAM = 1 macro-block (B4!)
                for m_idx in range(n_macros):
                    m_acc = _new_macro_acc()
                    mb_w = canonical.macro_blocks[m_idx]
                    blk_mod = teacher.macro_blocks[m_idx]
                    for b_i, (_, doc_ids, bsz, seq_len) in enumerate(batch_items):
                        h_cur = h_frontier[b_i].to(device=t_device)
                        doc_dev = None if doc_ids is None else doc_ids.to(device=t_device)
                        seg_dev = None if seg_cache[b_i] is None else seg_cache[b_i].to(device=acc_dev)
                        h_next, m_tr = blk_mod(h_cur, doc_ids=doc_dev, return_trace=True)
                        h_frontier[b_i] = h_next.detach().to(device=frontier_dev)
                        del h_cur, h_next, doc_dev
                        _accumulate_macro_trace(m_acc, mb_w, m_tr, seg_dev, bsz, seq_len)
                        del m_tr, seg_dev
                    macro_locals.append(_finalize_macro_local(m_idx, m_acc, inv_n))
                    del m_acc
                    if acc_dev.type == "cuda" and sketch_store_dev != acc_dev:
                        torch.cuda.empty_cache()

                # Stage 3: Final pre-norm residual covariance from completed frontier (skipping unused lm_head!)
                for b_i, (_, _, bsz, seq_len) in enumerate(batch_items):
                    h_fin = _to_m(h_frontier[b_i]).reshape(bsz * seq_len, d_t)
                    _validate_finite(h_fin, "traces.h_final_pre_norm")
                    sigma_final_sum += h_fin.transpose(0, 1) @ h_fin
                    del h_fin
                h_frontier.clear()
                seg_cache.clear()
            else:
                all_m_acc = [_new_macro_acc() for _ in range(n_macros)]
                traces: Any = None
                for batch in calibration_batches:
                    traces = None
                    if isinstance(batch, tuple):
                        input_ids, doc_ids = batch
                    else:
                        input_ids, doc_ids = batch, None
                    input_ids = input_ids.to(device=t_device)
                    if doc_ids is not None:
                        doc_ids = doc_ids.to(device=t_device)
                    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
                    n_tok = bsz * seq_len
                    if n_tok == 0:
                        continue
                    total_tokens += n_tok
                    traces = teacher.forward_with_traces(input_ids, doc_ids=doc_ids)
                    try:
                        h_emb = _to_m(traces.pop("h_embed")).reshape(n_tok, d_t)
                        h_fin_raw = traces.pop("h_final_pre_norm", None)
                        if h_fin_raw is None:
                            h_fin_raw = traces.pop("h_final")
                        h_fin = _to_m(h_fin_raw).reshape(n_tok, d_t)
                        del h_fin_raw
                        _validate_finite(h_emb, "traces.h_embed")
                        _validate_finite(h_fin, "traces.h_final_pre_norm")
                        sigma_embed_sum += h_emb.transpose(0, 1) @ h_emb
                        sigma_final_sum += h_fin.transpose(0, 1) @ h_fin
                        del h_emb, h_fin
                        seg_dev = (
                            None
                            if doc_ids is None
                            else mb_mod._compute_doc_segment_ids(doc_ids, (bsz, seq_len)).to(device=acc_dev)
                        )
                        macro_tr_list = traces.pop("macro_traces")
                        for m_idx, m_tr in enumerate(macro_tr_list):
                            _accumulate_macro_trace(all_m_acc[m_idx], canonical.macro_blocks[m_idx], m_tr, seg_dev, bsz, seq_len)
                        macro_tr_list.clear()
                    finally:
                        if isinstance(traces, dict):
                            traces.clear()
                        del traces
                        traces = None
                if total_tokens == 0:
                    raise ValueError("calibration_batches yielded zero tokens")
                inv_n = 1.0 / float(total_tokens)
                for m_idx in range(n_macros):
                    macro_locals.append(_finalize_macro_local(m_idx, all_m_acc[m_idx], inv_n))
                    all_m_acc[m_idx].clear()

            sigma_embed = _sym64(sigma_embed_sum * inv_n)
            sigma_final = _sym64(sigma_final_sum * inv_n)
            # Trace-equalized per-stage residual covariance (Sigma_balanced) on acc_dev!
            sigma_global = torch.zeros((d_t, d_t), dtype=torch.float64, device=acc_dev)
            n_active_stages = 0
            stage_sources: List[torch.Tensor] = (
                [macro_locals[m]["sigma_in"] for m in range(n_macros)] if n_macros > 0 else [sigma_embed]
            )
            stage_sources.append(sigma_final)
            for sig_src in stage_sources:
                sig_stage = sig_src if sig_src.device == acc_dev else sig_src.to(device=acc_dev)
                sig_sym = _sym64(sig_stage)
                tr_stage = float(torch.trace(sig_sym).item())
                if math.isfinite(tr_stage) and tr_stage > 0.0:
                    sigma_global = sigma_global + (sig_sym / tr_stage) * float(d_t)
                    n_active_stages += 1
            if n_active_stages > 0:
                sigma_global = sigma_global / float(n_active_stages)
            sigma_global = _sym64(sigma_global)
            _validate_finite(sigma_embed, "sigma_embed")
            _validate_finite(sigma_final, "sigma_final")
            _validate_finite(sigma_global, "sigma_global")

            # Compute centered LM-head metric ONCE in exact FP64 on acc_dev (chunked!) and reuse across surrogates!
            g_logit_metric = compute_centered_logit_metric(
                canonical.lm_head.to(device=acc_dev),
                canonical.final_norm_gain.to(device=acc_dev),
                unit_offset=False,
            )
            _validate_finite(g_logit_metric, "g_logit_metric")
            g_lm_normed = g_logit_metric / max(float(torch.linalg.norm(g_logit_metric).item()), 1e-12)

            # Precompute each macro-block's normalized FP64 Gram ONCE (O(n_macros), NOT O(n_macros^2)!)
            eye_t = torch.eye(d_t, dtype=torch.float64, device=acc_dev)
            block_grams = [
                _compute_macro_block_gram(canonical.macro_blocks[m_i], d_t, acc_dev, torch.float64)
                for m_i in range(n_macros)
            ]
            g_surrogates_store: List[torch.Tensor] = []
            for m_idx in range(n_macros):
                g_sur = ridge_val * eye_t + g_lm_normed
                for k_m in range(m_idx, n_macros):
                    g_sur = g_sur + (0.7 ** (k_m - m_idx)) * block_grams[k_m]
                g_surrogates_store.append(_store(_sym64(g_sur)))
            del block_grams

            g_down_store: List[Optional[torch.Tensor]] = [None] * n_macros
            g_cur = g_lm_normed
            used_activation_pullback = total_tokens >= 4 * d_t
            for m_idx in range(n_macros - 1, -1, -1):
                if used_activation_pullback:
                    sig_in_m = _sym64(macro_locals[m_idx]["sigma_in"].to(device=acc_dev))
                    cross_m = macro_locals[m_idx]["cross_out_in"].to(device=acc_dev)
                    delta_cross_m = cross_m - sig_in_m
                    sig_scale = max(float(torch.trace(sig_in_m).item()) / float(d_t), 1e-12)
                    reg_j = max(ridge_val, 1e-2 * sig_scale)
                    j_delta = torch.linalg.solve(
                        sig_in_m + reg_j * eye_t,
                        delta_cross_m.transpose(0, 1),
                    ).transpose(0, 1)
                    j_lin = eye_t + 0.25 * j_delta
                    g_pull = j_lin.transpose(0, 1) @ g_cur @ j_lin
                    del sig_in_m, cross_m, delta_cross_m, j_delta, j_lin
                else:
                    g_pull = g_cur
                pull_norm = float(torch.linalg.norm(g_pull).item())
                if pull_norm > 1e-12:
                    g_m = g_pull / pull_norm
                else:
                    g_sur_m = g_surrogates_store[m_idx].to(device=acc_dev)
                    g_m = g_sur_m / max(float(torch.linalg.norm(g_sur_m).item()), 1e-12)
                g_m = _sym64(g_m)
                _validate_finite(g_m, f"g_downstream[{m_idx}]")
                g_down_store[m_idx] = _store(g_m)
                g_cur = g_m

            macro_sketches: List[MacroBlockS2Sketch] = []
            for m_idx in range(n_macros):
                mb_w = canonical.macro_blocks[m_idx]
                loc = macro_locals[m_idx]
                g_down_stored = g_down_store[m_idx]
                assert g_down_stored is not None
                g_down_m = g_down_stored if g_down_stored.device == acc_dev else g_down_stored.to(device=acc_dev)
                d_sketches: List[DeltaSublayerSketch] = []
                for d_idx in range(n_deltas):
                    dl = loc["d_locals"][d_idx]
                    sig_sst_dev = dl["sigma_sst"] if dl["sigma_sst"].device == acc_dev else dl["sigma_sst"].to(device=acc_dev)
                    w_o_3d = _to_f64(mb_w.deltas[d_idx].out_proj).to(device=acc_dev).reshape(d_t, n_v_h, d_v)
                    down_all = torch.einsum("dhv,de,ehu->hvu", w_o_3d, g_down_m, w_o_3d)
                    g_v = _sym64(sig_sst_dev + mu_dn * down_all)
                    _validate_finite(g_v, f"macro[{m_idx}].delta[{d_idx}].g_v")
                    del w_o_3d, down_all
                    d_sketches.append(
                        DeltaSublayerSketch(
                            sigma_x=dl["sigma_x"],
                            g_k=dl["g_k"],
                            g_v=_store(g_v),
                            sigma_k=dl["sigma_k"],
                            sigma_q=dl["sigma_q"],
                            sigma_sts=dl["sigma_sts"],
                            sigma_sst=dl["sigma_sst"],
                            decay_mean=dl["decay_mean"],
                            beta_mean=dl["beta_mean"],
                            ffn_sigma_x=dl["ffn_sigma_x"],
                            ffn_gate_quantiles=dl["ffn_gate_quantiles"],
                            ffn_act_energy=dl["ffn_act_energy"],
                            sigma_h_in=dl["sigma_h_in"],
                            sigma_h_mid=dl["sigma_h_mid"],
                        )
                    )
                macro_sketches.append(
                    MacroBlockS2Sketch(
                        macro_idx=m_idx,
                        sigma_in=loc["sigma_in"],
                        sigma_out=loc["sigma_out"],
                        cross_out_in=loc["cross_out_in"],
                        cross_lags=loc["cross_lags"],
                        g_downstream=g_down_stored,
                        g_downstream_surrogate=g_surrogates_store[m_idx],
                        hankel_sv=loc["hankel_sv"],
                        delta_sketches=d_sketches,
                        attn_sketch=loc["attn_sketch"],
                    )
                )

            sigma_global_out = _store(sigma_global)
            sigma_embed_out = _store(sigma_embed)
            sigma_final_out = _store(sigma_final)
            g_logit_out = _store(g_logit_metric)
    finally:
        if was_training:
            teacher.train()
        if acc_dev.type == "cuda":
            torch.cuda.empty_cache()

    no_grads_after = all(p.grad is None for p in teacher.parameters())
    grads_unchanged = True
    for p, (had_g, snap) in zip(teacher.parameters(), pre_grad_snapshots):
        if not had_g:
            if p.grad is not None:
                grads_unchanged = False
                break
        else:
            if p.grad is None or snap is None or tuple(p.grad.shape) != tuple(snap.shape) or p.grad.dtype != snap.dtype:
                grads_unchanged = False
                break
            if not bool(torch.equal(p.grad, snap)):
                p_nan = torch.isnan(p.grad)
                s_nan = torch.isnan(snap)
                if not (
                    bool(torch.equal(p_nan, s_nan))
                    and bool(torch.equal(torch.where(p_nan, torch.zeros_like(p.grad), p.grad), torch.where(s_nan, torch.zeros_like(snap), snap)))
                ):
                    grads_unchanged = False
                    break
    zero_bp_ok = autograd_disabled_inside and grads_unchanged
    cal_meta = {
        "autograd_disabled": autograd_disabled_inside,
        "teacher_grads_present_after": not no_grads_after,
        "teacher_grads_unchanged": grads_unchanged,
        "used_activation_pullback": used_activation_pullback,
        "gain_free_consuming_sigma_x": True,
        "recurrence_effective_l2_qk": True,
        "contiguous_doc_segment_lags": True,
        "max_quantile_samples": max_q_samp,
        "lag_matrix_kind": "one_block_row_L1_L2_L3",
        "sketch_device": str(acc_dev),
        "sketch_storage_device": str(sketch_store_dev),
        "sketch_matmul_dtype": str(matmul_dt),
        "macro_streaming": bool(can_stream_macros),
    }

    return S2CalibrationSketch(
        d_teacher=d_t,
        n_tokens=total_tokens,
        sigma_global=sigma_global_out,
        sigma_embed=sigma_embed_out,
        sigma_final=sigma_final_out,
        g_logit_metric=g_logit_out,
        macro_sketches=macro_sketches,
        zero_backprop_verified=zero_bp_ok,
        calibration_metadata=cal_meta,
    )


# =============================================================================
# 7. Subspace Selection & End-to-End ATG Compiler (compile_atg_transport_v70)
# =============================================================================


def select_residual_subspace(
    canonical_weights: Any,
    d_s: int,
    *,
    sketch: Optional[S2CalibrationSketch] = None,
    mode: str = "s2_downstream",
    ridge: float = 1e-6,
    n_stiefel_steps: int = 25,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Select orthonormal residual subspace ``U in R^{d_T x d_S}`` (``U^T U = I``).

    Modes:
      - ``"weight_only_pca"``: data-free top-``d_S`` eigenvectors of stacked input-facing
        weight Gramian ``sum W^T W`` (blind to activation distribution ``Sigma`` and
        downstream logit metric ``G``).
      - ``"s2_pca"``: standard activation PCA (top-``d_S`` eigenvectors of
        ``sketch.sigma_global``), oblivious to downstream logit metric ``G``.
      - ``"s2_downstream"``: minimizes downstream-weighted projection loss
        ``J(U) = tr((I - U U^T) G (I - U U^T) Sigma)`` over the Stiefel manifold
        ``U^T U = I`` (initialized from generalized ``Sigma^{1/2} G Sigma^{1/2}``
        basis + monotone Stiefel retraction steps).
    """
    with _no_autocast_ctx():
        return _select_residual_subspace_impl(
            canonical_weights,
            d_s,
            sketch=sketch,
            mode=mode,
            ridge=ridge,
            n_stiefel_steps=n_stiefel_steps,
            compute_device=compute_device,
            solver_dtype=solver_dtype,
        )


def _select_residual_subspace_impl(
    canonical_weights: Any,
    d_s: int,
    *,
    sketch: Optional[S2CalibrationSketch] = None,
    mode: str = "s2_downstream",
    ridge: float = 1e-6,
    n_stiefel_steps: int = 25,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    keep_on_device: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    d_t = int(canonical_weights.embed_tokens.shape[1])
    if d_s <= 0 or d_s > d_t:
        raise ValueError(f"Expected 1 <= d_s <= d_t, got d_s={d_s}, d_t={d_t}")

    work_dev = _resolve_compute_device(compute_device, torch.device("cpu"))
    work_dt = _resolve_solver_dtype(solver_dtype, work_dev)

    if d_s == d_t:
        eye_dev = work_dev if keep_on_device else torch.device("cpu")
        return torch.eye(d_t, dtype=torch.float64, device=eye_dev), {"mode": mode, "captured_energy_ratio": 1.0}

    def _finalize_u_f64(u_w: torch.Tensor) -> torch.Tensor:
        u64 = _to_f64(u_w)
        if work_dt != torch.float64:
            u64, _ = torch.linalg.qr(u64, mode="reduced")
        return u64.contiguous() if keep_on_device else u64.cpu().contiguous()

    if mode == "weight_only_pca":
        gram = torch.zeros((d_t, d_t), dtype=work_dt, device=work_dev)

        def _accum_rows(mat: torch.Tensor) -> torch.Tensor:
            n_rows = int(mat.shape[0])
            denom = max(float(n_rows), 1.0)
            if n_rows <= 16384:
                blk = _to_solver(mat, dtype=work_dt, device=work_dev)
                return (blk.transpose(0, 1) @ blk) / denom
            acc = torch.zeros((d_t, d_t), dtype=work_dt, device=work_dev)
            for r0 in range(0, n_rows, 16384):
                blk = _to_solver(mat[r0 : r0 + 16384], dtype=work_dt, device=work_dev)
                acc = acc + (blk.transpose(0, 1) @ blk) / denom
            return acc

        gram = gram + _accum_rows(canonical_weights.embed_tokens)
        gram = gram + _accum_rows(canonical_weights.lm_head)
        for mb in canonical_weights.macro_blocks:
            for dw in mb.deltas:
                for p in (dw.in_proj_qkv, dw.in_proj_z, dw.gate_proj, dw.up_proj):
                    pw = _to_solver(p, dtype=work_dt, device=work_dev)
                    gram = gram + (pw.transpose(0, 1) @ pw) / max(float(pw.shape[0]), 1.0)
                for p in (dw.out_proj, dw.down_proj):
                    pw = _to_solver(p, dtype=work_dt, device=work_dev)
                    gram = gram + (pw @ pw.transpose(0, 1)) / max(float(pw.shape[1]), 1.0)
            aw = mb.attn
            for p in (aw.q_proj, aw.k_proj, aw.v_proj, aw.gate_proj, aw.up_proj):
                pw = _to_solver(p, dtype=work_dt, device=work_dev)
                gram = gram + (pw.transpose(0, 1) @ pw) / max(float(pw.shape[0]), 1.0)
            for p in (aw.o_proj, aw.down_proj):
                pw = _to_solver(p, dtype=work_dt, device=work_dev)
                gram = gram + (pw @ pw.transpose(0, 1)) / max(float(pw.shape[1]), 1.0)
        gram = 0.5 * (gram + gram.transpose(0, 1))
        eigvals, eigvecs = torch.linalg.eigh(gram)
        u_mat = _finalize_u_f64(torch.flip(eigvecs[:, -d_s:], dims=[1]))
        tot = float(torch.clamp(eigvals, min=0.0).sum(dtype=torch.float64).item())
        cap = float(torch.clamp(eigvals[-d_s:], min=0.0).sum(dtype=torch.float64).item())
        return u_mat, {"mode": mode, "captured_energy_ratio": cap / max(tot, 1e-12)}

    if sketch is None:
        raise ValueError(f"mode={mode!r} requires an S2CalibrationSketch")

    sig_w = _to_solver(sketch.sigma_global, dtype=work_dt, device=work_dev)
    sigma = 0.5 * (sig_w + sig_w.transpose(0, 1))
    eigvals_s, eigvecs_s = torch.linalg.eigh(sigma)
    u_pca = torch.flip(eigvecs_s[:, -d_s:], dims=[1]).contiguous()

    if mode == "s2_pca":
        tot = float(torch.clamp(eigvals_s, min=0.0).sum(dtype=torch.float64).item())
        cap = float(torch.clamp(eigvals_s[-d_s:], min=0.0).sum(dtype=torch.float64).item())
        return _finalize_u_f64(u_pca), {"mode": mode, "captured_energy_ratio": cap / max(tot, 1e-12)}

    if mode != "s2_downstream":
        raise ValueError(f"Unknown subspace selection mode: {mode!r}")

    # Downstream-weighted metric G = average of activation-pulled macro metrics + centered LM head
    g_lm_raw = _to_solver(sketch.g_logit_metric, dtype=work_dt, device=work_dev)
    g_lm_normed = g_lm_raw / max(float(torch.linalg.norm(g_lm_raw).item()), 1e-12)
    g_agg = g_lm_normed.clone()
    for m_sk in sketch.macro_sketches:
        gm = _to_solver(m_sk.g_downstream, dtype=work_dt, device=work_dev)
        g_agg = g_agg + gm / max(float(torch.linalg.norm(gm).item()), 1e-12)
    g_agg = 0.5 * (g_agg + g_agg.transpose(0, 1)) / float(1 + len(sketch.macro_sketches))

    eye_t = torch.eye(d_t, dtype=work_dt, device=work_dev)

    def proj_loss(u: torch.Tensor) -> float:
        p_orth = eye_t - u @ u.transpose(0, 1)
        return float(((p_orth @ g_agg @ p_orth) * sigma).sum(dtype=torch.float64).item())

    # Candidate 1: standard activation PCA basis
    best_u = u_pca
    best_loss = proj_loss(u_pca)

    # Candidate 2: exact downstream-metric PCA = top-d_S eigenvectors of G^{1/2} Sigma G^{1/2}
    # (projects out ker(G) activation nuisances without any G^{-1/2} nullspace amplification!)
    g_sqrt, _, _, _ = _spd_sqrt_and_inv_sqrt(g_agg, ridge=1e-12, dtype=work_dt)
    m_dual = g_sqrt @ sigma @ g_sqrt
    m_dual = 0.5 * (m_dual + m_dual.transpose(0, 1))
    _, v_dual = torch.linalg.eigh(m_dual)
    u_dual = torch.flip(v_dual[:, -d_s:], dims=[1]).contiguous()
    loss_dual = proj_loss(u_dual)
    if loss_dual < best_loss:
        best_u = u_dual
        best_loss = loss_dual

    # Candidate 3: pure centered LM-head downstream-metric PCA = top-d_S of G_lm^{1/2} Sigma G_lm^{1/2}
    glm_sqrt, _, _, _ = _spd_sqrt_and_inv_sqrt(g_lm_normed, ridge=1e-12, dtype=work_dt)
    m_lm = glm_sqrt @ sigma @ glm_sqrt
    m_lm = 0.5 * (m_lm + m_lm.transpose(0, 1))
    _, v_lm = torch.linalg.eigh(m_lm)
    u_lm = torch.flip(v_lm[:, -d_s:], dims=[1]).contiguous()
    loss_lm = proj_loss(u_lm)
    if loss_lm < best_loss:
        best_u = u_lm
        best_loss = loss_lm

    # Candidate 4: symmetric covariance-weighted metric = top-d_S eigenvectors of Sigma^{1/2} G Sigma^{1/2}
    s_sqrt, _, _, _ = _spd_sqrt_and_inv_sqrt(sigma, ridge=1e-12, dtype=work_dt)
    m_gen = s_sqrt @ g_agg @ s_sqrt
    m_gen = 0.5 * (m_gen + m_gen.transpose(0, 1))
    _, v_gen = torch.linalg.eigh(m_gen)
    u_gen = torch.flip(v_gen[:, -d_s:], dims=[1]).contiguous()
    loss_gen = proj_loss(u_gen)
    if loss_gen < best_loss:
        best_u = u_gen
        best_loss = loss_gen

    # Monotone Stiefel-manifold gradient refinement directly minimizing J(U)
    u_cur = best_u.clone()
    cur_loss = best_loss
    g_stop = 1e-6 if work_dt == torch.float32 else 1e-12
    armijo_c = 1e-5 if work_dt == torch.float32 else 1e-6
    for _ in range(n_stiefel_steps):
        # J(U) = tr(G Sigma) - 2 tr(U^T (Sigma G) U) + tr(U^T G U U^T Sigma U)
        # Euclidean grad: dJ/dU = -2 (G Sigma + Sigma G) U + 2 G U (U^T Sigma U) + 2 Sigma U (U^T G U)
        gu = g_agg @ u_cur
        su = sigma @ u_cur
        ut_gu = u_cur.transpose(0, 1) @ gu
        ut_su = u_cur.transpose(0, 1) @ su
        grad_e = -2.0 * (g_agg @ su + sigma @ gu) + 2.0 * (gu @ ut_su + su @ ut_gu)
        # Project onto Stiefel tangent space: grad_R = grad_e - U * sym(U^T grad_e)
        ut_g = u_cur.transpose(0, 1) @ grad_e
        grad_r = grad_e - u_cur @ (0.5 * (ut_g + ut_g.transpose(0, 1)))
        gnorm = float(torch.linalg.norm(grad_r).item())
        if gnorm <= g_stop:
            break
        step = min(0.5, 0.25 / gnorm)
        accepted = False
        for _ls in range(8):
            u_try, _ = torch.linalg.qr(u_cur - step * grad_r, mode="reduced")
            l_try = proj_loss(u_try)
            if l_try < cur_loss - armijo_c * step * (gnorm ** 2):
                u_cur = u_try
                cur_loss = l_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    total_weighted = float((g_agg * sigma).sum(dtype=torch.float64).item())
    return _finalize_u_f64(u_cur), {
        "mode": mode,
        "pca_downstream_loss": proj_loss(u_pca),
        "final_downstream_loss": cur_loss,
        "captured_energy_ratio": max(0.0, 1.0 - cur_loss / max(total_weighted, 1e-12)),
    }


@dataclass
class TransportConfig:
    """Configuration for ``compile_atg_transport_v70``."""

    mode: str = "s2_atg_full"  # "weight_only_pca" | "s2_pca" | "s2_atg_full"
    optimize_clos_gauge: bool = True
    clos_gauge_outer_iters: int = 6
    clos_als_iters: int = 12
    clos_max_norm: Optional[float] = 16.0
    clos_random_restarts: int = 2
    use_downstream_metric: bool = True
    use_asymmetric_delta_frames: bool = True
    use_gauge_invariant_swiglu_merge: bool = True
    use_off_subspace_rms_approx: bool = True
    allow_approx_rope_head_compression: bool = False
    delta_state_budget: Optional[int] = None
    ridge: float = 1e-5
    seed: int = 70
    compute_device: Optional[Union[torch.device, str]] = None
    solver_dtype: Optional[Union[torch.dtype, str]] = None
    use_megakernel: Optional[bool] = None
    gpu_fast_compile: Optional[bool] = None


@dataclass
class TransportResult:
    """Compiled Chord v7.0 student model + transport frames and diagnostics."""

    student: nn.Module
    mode: str
    u_subspace: torch.Tensor  # [d_T, d_S]
    q_gauge: torch.Tensor  # [d_S, d_S]
    uq: torch.Tensor  # [d_T, d_S] orthonormal U @ Q
    lam_width: float  # sqrt((d_S * eps_S) / (d_T * eps_T))
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _clos3_installed_dense_f64(
    module: nn.Module,
    *,
    compute_device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """Reconstruct a Clos-3 or Linear module's installed parameters in exact FP64 BEFORE contraction.

    Casting each installed factor ``(b1, b2, b3)`` to FP64 prior to calling ``clos_dense``
    avoids masking low-precision quantization error via low-precision contraction (B8/B10).
    Runs on ``compute_device`` (defaulting to the module's own device — GPU when on CUDA!).
    """
    with _no_autocast_ctx():
        if hasattr(module, "b1") and hasattr(module, "b2") and hasattr(module, "b3"):
            dev = _resolve_compute_device(compute_device, module.b1.device)
            return clos_dense(
                _to_f64(module.b1).to(device=dev),
                _to_f64(module.b2).to(device=dev),
                _to_f64(module.b3).to(device=dev),
            )
        if hasattr(module, "to_dense"):
            d_t = _to_f64(module.to_dense())
            return d_t.to(device=_resolve_compute_device(compute_device, d_t.device))
        w_t = _to_f64(module.weight)
        return w_t.to(device=_resolve_compute_device(compute_device, w_t.device))


def _batched_op_norms_tensor_f64(tensor3d: torch.Tensor) -> torch.Tensor:
    """Scale-safe batched exact FP64 spectral norms ``[B]`` on ``tensor3d.device`` (ZERO CPU bounce!)."""
    t64 = _to_f64(tensor3d)
    b_cnt = int(t64.shape[0])
    if t64.numel() == 0:
        return torch.zeros(b_cnt, dtype=torch.float64, device=t64.device)
    with _no_autocast_ctx():
        fin_blk = torch.isfinite(t64).all(dim=(-2, -1))
        amax = torch.where(fin_blk, t64.abs().amax(dim=(-2, -1)), torch.zeros(b_cnt, dtype=torch.float64, device=t64.device))
        pos = fin_blk & (amax > 0.0)
        out = torch.where(fin_blk, torch.zeros(b_cnt, dtype=torch.float64, device=t64.device), torch.full((b_cnt,), float("inf"), dtype=torch.float64, device=t64.device))
        if bool(pos.any().item()):
            pos_idx = torch.nonzero(pos, as_tuple=False).reshape(-1)
            sc = amax[pos_idx]
            sv = torch.linalg.svdvals(t64[pos_idx] / sc.unsqueeze(-1).unsqueeze(-1))[:, 0] * sc
            out[pos_idx] = sv
        return out


def _batched_op_norms_f64(tensor3d: torch.Tensor) -> List[float]:
    """Scale-safe batched exact FP64 spectral norms for a 3D factor tensor ``[B, R, C]``."""
    return [float(v) for v in _batched_op_norms_tensor_f64(tensor3d).detach().cpu().tolist()]


def _enforce_clos3_post_cast_cap(
    module: nn.Module,
    fb1: torch.Tensor,
    fb2: torch.Tensor,
    fb3: torch.Tensor,
    max_norm: float,
    name: str,
) -> None:
    """Install Clos-3 factors and verify EVERY installed block satisfies ``||blk||_2 <= max_norm`` in FP64.

    Runs 100% vectorized on ``module.b1.device`` (GPU when on CUDA, ZERO `.cpu()`/`.tolist()`!).
    If rounding to ``module.b1.dtype`` pushes any block's spectral norm above ``max_norm``
    (e.g. FP16 rounding ``0.7 -> 0.7001953125``), scales that block conservatively downward
    in FP64 and re-installs until post-cast spectral norm is strictly ``<= max_norm``.
    """
    setter = getattr(module, "set_factors", None) or getattr(module, "load_factors")
    cap_dev = module.b1.device
    f1 = fb1.detach().to(device=cap_dev, dtype=torch.float64, copy=True)
    f2 = fb2.detach().to(device=cap_dev, dtype=torch.float64, copy=True)
    f3 = fb3.detach().to(device=cap_dev, dtype=torch.float64, copy=True)
    dst_dtype = module.b1.dtype
    u_dst = _dtype_unit_roundoff(dst_dtype)
    setter(f1, f2, f3)
    for attempt in range(8):
        any_over = False
        margin = min(0.5, float(2 ** (attempt + 1)) * u_dst + 1e-14)
        for cur_f, mod_param in ((f1, module.b1), (f2, module.b2), (f3, module.b3)):
            sns = _batched_op_norms_tensor_f64(mod_param)
            over = (~torch.isfinite(sns)) | (sns > max_norm)
            if bool(over.any().item()):
                any_over = True
                safe_sn = torch.where(torch.isfinite(sns) & (sns > 0.0), sns, torch.ones_like(sns))
                shrink = torch.where(
                    over,
                    torch.where(torch.isfinite(sns) & (sns > 0.0), (max_norm / safe_sn) * (1.0 - margin), torch.zeros_like(sns)),
                    torch.ones_like(sns),
                )
                cur_f.mul_(shrink.unsqueeze(-1).unsqueeze(-1))
        if not any_over:
            return
        setter(f1, f2, f3)
    # Final strict post-cast verification (fail closed if cap cannot be satisfied in dst_dtype!)
    for pname, mod_param in (("b1", module.b1), ("b2", module.b2), ("b3", module.b3)):
        sns = _batched_op_norms_tensor_f64(mod_param)
        over = (~torch.isfinite(sns)) | (sns > max_norm)
        if bool(over.any().item()):
            bad_i = int(torch.nonzero(over, as_tuple=False).reshape(-1)[0].item())
            bad_sn = float(sns[bad_i].item())
            raise ValueError(
                f"{name}.{pname}[{bad_i}] post-cast spectral norm {bad_sn!r} exceeds cap max_norm={max_norm!r} "
                f"in dtype {dst_dtype}"
            )


def _componentwise_close(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    rtol: float = 1e-11,
    atol: float = 0.0,
    round_tol: Optional[torch.Tensor] = None,
) -> bool:
    """Strict componentwise closeness check with representable rounding intervals (ZERO default absolute floor, B4)."""
    if tuple(a.shape) != tuple(b.shape):
        return False
    if not (bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(b).all().item())):
        return False
    tol = atol + rtol * b.abs()
    if round_tol is not None:
        if not bool(torch.isfinite(round_tol).all().item()):
            return False
        tol = tol + round_tol
    return bool(((a - b).abs() <= tol).all().item())


def _set_linear_or_clos3(
    module: nn.Module,
    target_w: torch.Tensor,
    *,
    g_left: Optional[torch.Tensor] = None,
    s_right: Optional[torch.Tensor] = None,
    max_norm: Optional[float] = None,
    n_als_iters: int = 12,
    ridge: float = 0.0,
    precomputed_factors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
    name: str = "linear",
) -> Dict[str, float]:
    """Transactionally assign ``target_w`` into ``nn.Linear`` or ``Clos3LinearV70``.

    Verifies exact shapes, source finiteness, and post-cast finiteness before committing,
    and computes operator/Frobenius error diagnostics from the ACTUAL installed weights
    converted back to FP64 (so FP16/BF16/FP32 quantization error is reported honestly!).
    """
    work_dev = _resolve_compute_device(compute_device, torch.device("cpu"))
    if isinstance(module, nn.Linear):
        t64 = _to_f64(target_w).to(device=work_dev) if work_dev.type == "cuda" else _to_f64(target_w).cpu()
        _validate_finite(t64, f"{name}.target_w")
        _checked_copy_(module.weight, t64, f"{name}.weight")
        if module.bias is not None:
            with torch.no_grad():
                module.bias.zero_()
        installed = (
            module.weight.detach().to(device=work_dev, dtype=torch.float64)
            if work_dev.type == "cuda"
            else module.weight.detach().to(dtype=torch.float64).cpu()
        )
        diff_eval = installed - t64
        if diff_eval.numel() == 0 or float(diff_eval.abs().max().item()) == 0.0:
            return {"op_err": 0.0, "frob_err": 0.0}
        op_dt = _resolve_solver_dtype(solver_dtype, work_dev) if work_dev.type == "cuda" else torch.float64
        return {
            "op_err": _op_norm(diff_eval, dtype=op_dt),
            "frob_err": float(torch.linalg.norm(diff_eval).item()),
        }

    t64 = _to_f64(target_w).to(device=work_dev) if work_dev.type == "cuda" else _to_f64(target_w).cpu()
    _validate_finite(t64, f"{name}.target_w")

    # Duck-type Clos3LinearV70 (has b1, b2, b3 and set_factors / load_factors)
    if hasattr(module, "b1") and hasattr(module, "b2") and hasattr(module, "b3"):
        b_cnt, a_mid, a_in = module.b1.shape
        a_out = module.b3.shape[1]
        exp_shape = (b_cnt * a_out, b_cnt * a_in)
        if tuple(t64.shape) != exp_shape:
            raise ValueError(f"{name} Clos3 target shape {tuple(t64.shape)} != expected {exp_shape}")
        if precomputed_factors is not None:
            fb1, fb2, fb3 = (_to_f64(precomputed_factors[0]), _to_f64(precomputed_factors[1]), _to_f64(precomputed_factors[2]))
        else:
            fb1, fb2, fb3, _ = project_dense_to_clos3(
                t64,
                a_out,
                b_cnt,
                a_mid=a_mid,
                g_left=g_left,
                s_right=s_right,
                max_norm=max_norm,
                n_iters=n_als_iters,
                ridge=ridge,
                compute_device=work_dev,
                solver_dtype=solver_dtype,
                use_megakernel=use_megakernel,
            )
            fb1, fb2, fb3 = _to_f64(fb1), _to_f64(fb2), _to_f64(fb3)
        if max_norm is not None:
            _enforce_clos3_post_cast_cap(module, fb1, fb2, fb3, max_norm, name)
        else:
            setter = getattr(module, "set_factors", None) or getattr(module, "load_factors")
            setter(fb1, fb2, fb3)
        installed = _clos3_installed_dense_f64(module, compute_device=work_dev)
        diff_eval = installed - t64
        op_e = _op_norm(diff_eval, dtype=torch.float64)
        frob_e = float(_safe_vec_norm(diff_eval.reshape(-1), dtype=torch.float64).item())
        if (not math.isfinite(op_e)) or (not math.isfinite(frob_e)):
            raise ValueError(f"{name} installed Clos-3 operator error is non-finite")
        return {
            "op_err": op_e,
            "frob_err": frob_e,
        }

    raise TypeError(f"Unsupported linear module type: {type(module)!r}")


def _set_norm_unit_identity(norm_mod: nn.Module, *, absorbed: bool = True) -> None:
    """Set student RMSNorm to identity (after exact gain absorption)."""
    if not absorbed:
        return
    if hasattr(norm_mod, "weight") and norm_mod.weight is not None:
        unit_offset = bool(getattr(norm_mod, "unit_offset", False))
        with torch.no_grad():
            if unit_offset:
                norm_mod.weight.zero_()
            else:
                norm_mod.weight.fill_(1.0)


def _is_coord_selection_frame(frame: torch.Tensor) -> bool:
    """Return True iff every head frame ``F[h]`` is a finite normal-bit EXACT unsigned binary coordinate selector.

    Inspects raw IEEE-754 bits BEFORE any floating-point comparison (rejecting stored subnormals
    even under ``torch.set_flush_denormal(True)``), requires every entry to be strictly ``0.0``
    or ``1.0``, each column to have exact sum ``1``, and each row to have exact sum ``0`` or ``1``.
    """
    if frame.ndim != 3 or frame.numel() == 0:
        return False
    if _has_ieee_subnormal_or_nonfinite(frame):
        return False
    f64 = _to_f64(frame)
    if not bool(torch.isfinite(f64).all().item()):
        return False
    is_zero = f64 == 0.0
    is_one = f64 == 1.0
    if not bool((is_zero | is_one).all().item()):
        return False
    col_ones = is_one.sum(dim=1)
    if not bool((col_ones == 1).all().item()):
        return False
    row_ones = is_one.sum(dim=2)
    if not bool(((row_ones == 0) | (row_ones == 1)).all().item()):
        return False
    return True


def _select_head_frames(
    gram: Optional[torch.Tensor],
    n_heads: int,
    d_teacher: int,
    d_student: int,
    *,
    use_gram: bool,
    coord_equivariant: bool = True,
    compute_device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """Compute per-head orthonormal projection frames ``[n_heads, d_teacher, d_student]``.

    Runs 100% vectorized on ``compute_device`` (GPU when on CUDA, ZERO `.cpu()` / `.tolist()`!).
    When ``coord_equivariant=True`` (default for Qwen DeltaNet with elementwise
    ``SiLU(conv)`` and ``SiLU(z)`` gating), selects the top-``d_student`` coordinates
    ranked by ``diag(gram)`` so the resulting unsigned coordinate-selector frame ``F``
    (``F^T F = I``) commutes identically with depthwise conv and elementwise SiLU.
    """
    dev = _resolve_compute_device(compute_device, gram.device if gram is not None else torch.device("cpu"))
    if d_student <= 0 or d_student > d_teacher:
        raise ValueError(f"Expected 1 <= d_student <= d_teacher, got d_student={d_student}, d_teacher={d_teacher}")
    if d_student == d_teacher:
        return torch.eye(d_teacher, dtype=torch.float64, device=dev).unsqueeze(0).expand(n_heads, -1, -1).clone()
    if not use_gram or gram is None:
        return torch.eye(d_teacher, dtype=torch.float64, device=dev)[:, :d_student].unsqueeze(0).expand(n_heads, -1, -1).clone()
    g64 = _to_f64(gram).to(device=dev)
    _validate_finite(g64, "head_gram")
    if coord_equivariant:
        frames = torch.zeros((n_heads, d_teacher, d_student), dtype=torch.float64, device=dev)
        diag_scores = torch.diagonal(g64, dim1=-2, dim2=-1)  # [H, d_teacher]
        top_idx = torch.topk(diag_scores, k=d_student, dim=-1, largest=True).indices
        top_idx = torch.sort(top_idx, dim=-1).values  # [H, d_student]
        h_idx = torch.arange(n_heads, device=dev).unsqueeze(1)
        c_idx = torch.arange(d_student, device=dev).unsqueeze(0)
        frames[h_idx, top_idx, c_idx] = 1.0
        return frames
    gh = 0.5 * (g64 + g64.transpose(-2, -1))
    _, evecs = torch.linalg.eigh(gh)
    return torch.flip(evecs[:, :, -d_student:], dims=[-1]).contiguous()


def _project_conv1d_weight_through_frames(
    conv_w: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    *,
    d_k_t: int,
    d_v_t: int,
    conv_bias: Optional[torch.Tensor] = None,
    allow_linear_approx: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Project teacher depthwise conv taps ``[C_T, 1, K]`` into student ``[C_S, 1, K]``.

    ``C_T = 2 * n_k * d_k_t + n_v * d_v_t`` (Q, K, V concatenated).
    Exact nonlinear depthwise conv + SiLU commutation holds ONLY for unsigned
    coordinate-selection frames (``F_{i,c} in {0, 1}``). By default (``allow_linear_approx=False``),
    non-coordinate frames are rejected with ``ValueError``; pass ``allow_linear_approx=True``
    only when explicitly requesting the diagonal linear approximation ``diag(F^T diag(w) F)``.
    """
    d_k_t_i = _validate_int_scalar(d_k_t, "d_k_t", min_val=1)
    d_v_t_i = _validate_int_scalar(d_v_t, "d_v_t", min_val=1)
    if k_frames.ndim != 3 or v_frames.ndim != 3:
        raise ValueError(
            f"k_frames and v_frames must be 3D [H, d_teacher, r_student], got "
            f"{tuple(k_frames.shape)} and {tuple(v_frames.shape)}"
        )
    if _has_ieee_subnormal_or_nonfinite(k_frames):
        raise ValueError("k_frames contains IEEE subnormal or non-finite values")
    if _has_ieee_subnormal_or_nonfinite(v_frames):
        raise ValueError("v_frames contains IEEE subnormal or non-finite values")
    _validate_finite(k_frames, "k_frames")
    _validate_finite(v_frames, "v_frames")
    n_k_h, k_src_dim, r_k = k_frames.shape
    n_v_h, v_src_dim, r_v = v_frames.shape
    if k_src_dim != d_k_t_i:
        raise ValueError(f"k_frames source dim {k_src_dim} != declared teacher d_k_t={d_k_t_i}")
    if v_src_dim != d_v_t_i:
        raise ValueError(f"v_frames source dim {v_src_dim} != declared teacher d_v_t={d_v_t_i}")
    if n_k_h <= 0 or n_v_h <= 0 or r_k <= 0 or r_v <= 0:
        raise ValueError(f"Frame head counts and target ranks must be positive, got k={tuple(k_frames.shape)}, v={tuple(v_frames.shape)}")
    if not allow_linear_approx:
        if (not _is_coord_selection_frame(k_frames)) or (not _is_coord_selection_frame(v_frames)):
            raise ValueError(
                "Exact depthwise conv + SiLU transport requires finite exact binary unsigned "
                "coordinate-selection frames (entries strictly in {0, 1}, one 1 per column); "
                "pass allow_linear_approx=True for the approximate diagonal projection."
            )
    w64 = _to_f64(conv_w)
    _validate_finite(w64, "conv_w")
    if w64.ndim == 3:
        if w64.shape[1] != 1:
            raise ValueError(f"3D conv_w must have shape [C_T, 1, K], got {tuple(w64.shape)}")
        w64 = w64.squeeze(1)
    elif w64.ndim != 2:
        raise ValueError(f"conv_w must be 2D [C_T, K] or 3D [C_T, 1, K], got {tuple(w64.shape)}")
    q_dim_t = n_k_h * d_k_t_i
    k_dim_t = n_k_h * d_k_t_i
    v_dim_t = n_v_h * d_v_t_i
    if w64.shape[0] != q_dim_t + k_dim_t + v_dim_t:
        raise ValueError(
            f"conv1d_weight channels {w64.shape[0]} != 2*{q_dim_t}+{v_dim_t}"
        )
    k_len = w64.shape[1]
    wq = w64[:q_dim_t].reshape(n_k_h, d_k_t_i, k_len)
    wk = w64[q_dim_t : q_dim_t + k_dim_t].reshape(n_k_h, d_k_t_i, k_len)
    wv = w64[q_dim_t + k_dim_t :].reshape(n_v_h, d_v_t_i, k_len)

    kf64 = _to_f64(k_frames)
    vf64 = _to_f64(v_frames)
    kf2 = kf64 * kf64
    vf2 = vf64 * vf64
    wq_s = torch.einsum("hir,hit->hrt", kf2, wq).reshape(n_k_h * r_k, k_len)
    wk_s = torch.einsum("hir,hit->hrt", kf2, wk).reshape(n_k_h * r_k, k_len)
    wv_s = torch.einsum("hir,hit->hrt", vf2, wv).reshape(n_v_h * r_v, k_len)
    w_out = torch.cat([wq_s, wk_s, wv_s], dim=0).unsqueeze(1)  # [C_S, 1, K]

    b_out: Optional[torch.Tensor] = None
    if conv_bias is not None:
        b64 = _to_f64(conv_bias)
        _validate_finite(b64, "conv_bias")
        if b64.ndim != 1 or b64.shape[0] != q_dim_t + k_dim_t + v_dim_t:
            raise ValueError(f"conv_bias shape {tuple(b64.shape)} != ({q_dim_t + k_dim_t + v_dim_t},)")
        bq = b64[:q_dim_t].reshape(n_k_h, d_k_t_i)
        bk = b64[q_dim_t : q_dim_t + k_dim_t].reshape(n_k_h, d_k_t_i)
        bv = b64[q_dim_t + k_dim_t :].reshape(n_v_h, d_v_t_i)
        bq_s = torch.einsum("hir,hi->hr", kf64, bq).reshape(n_k_h * r_k)
        bk_s = torch.einsum("hir,hi->hr", kf64, bk).reshape(n_k_h * r_k)
        bv_s = torch.einsum("hir,hi->hr", vf64, bv).reshape(n_v_h * r_v)
        b_out = torch.cat([bq_s, bk_s, bv_s], dim=0)
    return w_out, b_out


def _select_attn_head_indices(
    aw: Any,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    t_head_dim: int,
    s_head_dim: int,
    t_rot_dim: int,
    s_rot_dim: int,
    compute_device: Optional[Union[torch.device, str]] = None,
) -> List[int]:
    """Select shared per-head coordinates preserving ``rotate_half`` pairing & pass-through layout.

    All tensor scoring runs on ``compute_device`` (GPU when on CUDA!).
    When ``s_rot_dim == t_rot_dim``, keeps ALL ``t_rot_dim`` rotary coordinates untouched
    (exact RoPE frequency preservation!) and selects the highest-energy unrotated pass-through
    coordinates from ``[t_rot_dim, t_head_dim)``. When ``s_rot_dim < t_rot_dim`` (only reached
    if ``allow_approx_rope_head_compression=True``), selects complete ``rotate_half`` pairs
    ``(i, i + t_rot_dim // 2)`` mapped cleanly to ``(j, j + s_rot_dim // 2)``.
    """
    if s_head_dim == t_head_dim:
        return list(range(t_head_dim))

    # Score every head coordinate c in 0..t_head_dim-1 by combined projection energy on compute_device
    dev = _resolve_compute_device(compute_device, aw.q_proj.device)
    d_t = int(aw.q_proj.shape[1])
    g_in = _to_f64(aw.input_norm_gain).to(device=dev)
    qg_4d = (_to_f64(aw.q_proj).to(device=dev) * g_in.unsqueeze(0)).reshape(num_q_heads, 2, t_head_dim, d_t)
    k_3d = (_to_f64(aw.k_proj).to(device=dev) * g_in.unsqueeze(0)).reshape(num_kv_heads, t_head_dim, d_t)
    v_3d = (_to_f64(aw.v_proj).to(device=dev) * g_in.unsqueeze(0)).reshape(num_kv_heads, t_head_dim, d_t)
    o_3d = _to_f64(aw.o_proj).to(device=dev).reshape(d_t, num_q_heads, t_head_dim)
    qn = _to_f64(aw.q_norm_gain).to(device=dev)
    kn = _to_f64(aw.k_norm_gain).to(device=dev)

    coord_scores = (
        (qg_4d[:, 0].pow(2).sum(dim=(0, 2))) * (qn.pow(2) + 1e-12)
        + qg_4d[:, 1].pow(2).sum(dim=(0, 2))
        + (k_3d.pow(2).sum(dim=(0, 2))) * (kn.pow(2) + 1e-12)
        + v_3d.pow(2).sum(dim=(0, 2))
        + o_3d.pow(2).sum(dim=(0, 1))
    )

    t_half = t_rot_dim // 2
    s_half = s_rot_dim // 2
    if s_rot_dim == t_rot_dim:
        rot_idx = list(range(t_rot_dim))
    else:
        pair_scores = coord_scores[:t_half] + coord_scores[t_half:t_rot_dim]
        top_pairs = torch.sort(torch.topk(pair_scores, k=s_half, largest=True).indices).values.tolist()
        rot_idx = [int(p) for p in top_pairs] + [int(p) + t_half for p in top_pairs]

    s_pass = s_head_dim - s_rot_dim
    if s_pass > 0:
        pass_scores = coord_scores[t_rot_dim:]
        top_pass = torch.sort(torch.topk(pass_scores, k=s_pass, largest=True).indices).values.tolist()
        pass_idx = [t_rot_dim + int(p) for p in top_pass]
    else:
        pass_idx = []
    return rot_idx + pass_idx


def _validate_sketch_for_teacher(
    sketch: S2CalibrationSketch,
    teacher_cfg: Any,
    *,
    compute_device: Optional[Union[torch.device, str]] = None,
) -> None:
    """Validate EVERY tensor and scalar in a supplied S2 sketch for exact shape and finiteness (B8/B2).

    Moves tensors to ``compute_device`` (GPU when on CUDA) BEFORE running finiteness reductions
    so no dense covariance/metric tensor is ever validated on CPU during a CUDA compile!
    """
    dev = None if compute_device is None else _resolve_compute_device(compute_device, torch.device("cpu"))
    d_t = int(teacher_cfg.hidden_size)
    n_macros = int(teacher_cfg.n_macro_blocks)
    n_deltas = int(teacher_cfg.delta_per_macro)
    n_k_h = int(teacher_cfg.delta_num_k_heads)
    n_v_h = int(teacher_cfg.delta_num_v_heads)
    d_k_t = int(teacher_cfg.delta_head_k_dim)
    d_v_t = int(teacher_cfg.delta_head_v_dim)
    d_ff_t = int(teacher_cfg.ffn_size)
    if int(sketch.d_teacher) != d_t:
        raise ValueError(f"Sketch d_teacher={sketch.d_teacher} != teacher hidden_size={d_t}")
    if int(sketch.n_tokens) <= 0:
        raise ValueError(f"Sketch n_tokens must be > 0, got {sketch.n_tokens}")
    if len(sketch.macro_sketches) != n_macros:
        raise ValueError(
            f"Sketch has {len(sketch.macro_sketches)} macro blocks != teacher n_macro_blocks={n_macros}"
        )

    def _chk(ten: torch.Tensor, exp_shape: Tuple[int, ...], nm: str) -> None:
        if tuple(ten.shape) != exp_shape:
            raise ValueError(f"{nm} shape {tuple(ten.shape)} != expected {exp_shape}")
        t_eval = ten if (dev is None or ten.device == dev) else ten.to(device=dev)
        _validate_finite(t_eval, nm)

    for t_mat, nm in (
        (sketch.sigma_global, "sketch.sigma_global"),
        (sketch.sigma_embed, "sketch.sigma_embed"),
        (sketch.sigma_final, "sketch.sigma_final"),
        (sketch.g_logit_metric, "sketch.g_logit_metric"),
    ):
        _chk(t_mat, (d_t, d_t), nm)

    for m_idx, m_sk in enumerate(sketch.macro_sketches):
        for t_mat, nm in (
            (m_sk.sigma_in, f"sketch.macro[{m_idx}].sigma_in"),
            (m_sk.sigma_out, f"sketch.macro[{m_idx}].sigma_out"),
            (m_sk.cross_out_in, f"sketch.macro[{m_idx}].cross_out_in"),
            (m_sk.g_downstream, f"sketch.macro[{m_idx}].g_downstream"),
            (m_sk.g_downstream_surrogate, f"sketch.macro[{m_idx}].g_downstream_surrogate"),
        ):
            _chk(t_mat, (d_t, d_t), nm)
        if set(m_sk.cross_lags.keys()) != {1, 2, 3}:
            raise ValueError(
                f"sketch.macro[{m_idx}].cross_lags keys {sorted(m_sk.cross_lags.keys())} != expected [1, 2, 3]"
            )
        for lag_k, lag_mat in m_sk.cross_lags.items():
            _chk(lag_mat, (d_t, d_t), f"sketch.macro[{m_idx}].cross_lags[{lag_k}]")
        _chk(m_sk.hankel_sv, (d_t,), f"sketch.macro[{m_idx}].hankel_sv")

        if len(m_sk.delta_sketches) != n_deltas:
            raise ValueError(
                f"sketch.macro[{m_idx}] has {len(m_sk.delta_sketches)} deltas != {n_deltas}"
            )
        for d_idx, d_sk in enumerate(m_sk.delta_sketches):
            pfx = f"sketch.macro[{m_idx}].delta[{d_idx}]"
            _chk(d_sk.sigma_x, (d_t, d_t), f"{pfx}.sigma_x")
            _chk(d_sk.ffn_sigma_x, (d_t, d_t), f"{pfx}.ffn_sigma_x")
            if d_sk.sigma_h_in is not None:
                _chk(d_sk.sigma_h_in, (d_t, d_t), f"{pfx}.sigma_h_in")
            if d_sk.sigma_h_mid is not None:
                _chk(d_sk.sigma_h_mid, (d_t, d_t), f"{pfx}.sigma_h_mid")
            _chk(d_sk.g_k, (n_k_h, d_k_t, d_k_t), f"{pfx}.g_k")
            _chk(d_sk.sigma_k, (n_k_h, d_k_t, d_k_t), f"{pfx}.sigma_k")
            _chk(d_sk.sigma_q, (n_k_h, d_k_t, d_k_t), f"{pfx}.sigma_q")
            _chk(d_sk.sigma_sts, (n_k_h, d_k_t, d_k_t), f"{pfx}.sigma_sts")
            _chk(d_sk.g_v, (n_v_h, d_v_t, d_v_t), f"{pfx}.g_v")
            _chk(d_sk.sigma_sst, (n_v_h, d_v_t, d_v_t), f"{pfx}.sigma_sst")
            _chk(d_sk.ffn_gate_quantiles, (d_ff_t, 5), f"{pfx}.ffn_gate_quantiles")
            _chk(d_sk.ffn_act_energy, (d_ff_t,), f"{pfx}.ffn_act_energy")
            _validate_finite_scalar(d_sk.decay_mean, f"{pfx}.decay_mean")
            _validate_finite_scalar(d_sk.beta_mean, f"{pfx}.beta_mean")

        a_pfx = f"sketch.macro[{m_idx}].attn"
        _chk(m_sk.attn_sketch.sigma_x, (d_t, d_t), f"{a_pfx}.sigma_x")
        _chk(m_sk.attn_sketch.ffn_sigma_x, (d_t, d_t), f"{a_pfx}.ffn_sigma_x")
        if m_sk.attn_sketch.sigma_h_in is not None:
            _chk(m_sk.attn_sketch.sigma_h_in, (d_t, d_t), f"{a_pfx}.sigma_h_in")
        if m_sk.attn_sketch.sigma_h_mid is not None:
            _chk(m_sk.attn_sketch.sigma_h_mid, (d_t, d_t), f"{a_pfx}.sigma_h_mid")
        _chk(m_sk.attn_sketch.gate_quantiles, (5,), f"{a_pfx}.gate_quantiles")
        _chk(m_sk.attn_sketch.ffn_gate_quantiles, (d_ff_t, 5), f"{a_pfx}.ffn_gate_quantiles")
        _chk(m_sk.attn_sketch.ffn_act_energy, (d_ff_t,), f"{a_pfx}.ffn_act_energy")


def _instantiate_student_on_device(
    mb_mod: Any,
    student_cfg: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    """Instantiate ``ChordV70Model`` directly on ``device`` in ``dtype`` (0 CPU alloc, 0 discarded tied LM head, B2!)."""
    if bool(getattr(student_cfg, "use_oscillatory_rope", False)):
        with torch.device(device):
            return mb_mod.ChordV70Model(student_cfg).to(dtype=dtype)
    with torch.device("meta"):
        student = mb_mod.ChordV70Model(student_cfg)
    tie_emb = bool(getattr(student_cfg, "tie_word_embeddings", False))
    if tie_emb:
        # Strip the aliased meta parameter before to_empty so zero discarded [V, d_S] storage is allocated!
        student.lm_head.weight = nn.Parameter(torch.empty(0, dtype=dtype, device="meta"), requires_grad=True)
    student = student.to(dtype=dtype)
    student = student.to_empty(device=device)
    if tie_emb:
        student.lm_head.weight = student.embed_tokens.weight
    # Zero-initialize every tensor natively on target device and restore exact deterministic defaults
    # for non-unit-offset RMSNorm (1.0) and SegConjConv4SiLU.m2 (1.0).
    with torch.no_grad():
        for p in student.parameters():
            p.zero_()
        for mod in student.modules():
            if hasattr(mod, "unit_offset") and getattr(mod, "weight", None) is not None:
                if not bool(getattr(mod, "unit_offset", False)):
                    mod.weight.fill_(1.0)
            if hasattr(mod, "m2") and isinstance(getattr(mod, "m2"), torch.Tensor):
                mod.m2.fill_(1.0)
    return student


def compile_atg_transport_v70(
    teacher: nn.Module,
    student_cfg: Any,
    *,
    sketch: Optional[S2CalibrationSketch] = None,
    transport_cfg: Optional[TransportConfig] = None,
    oracle_uq: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
    gpu_fast_compile: Optional[bool] = None,
) -> TransportResult:
    """Compile a ``QwenHybridTeacher`` zero-shot into a ``ChordV70Model``.

    Supports three cleanly comparable modes:
      - ``"weight_only_pca"`` (data-free weight-SVD subspace, no gauge optimization,
        naive uniform Delta truncation, naive FFN truncation).
      - ``"s2_pca"`` (S2 activation covariance PCA subspace, fixed ``Q = I``,
        unweighted Clos-3 / Delta / FFN projection).
      - ``"s2_atg_full"`` (full Lean-synced ATG compiler: downstream-metric subspace,
        exact ``1 + w`` RMSNorm absorption + retained-width ``lambda``, Clos-aligned
        orthogonal gauge ``Q*`` with retained & deployed optimal Clos-3 factors,
        asymmetric ``(G_k, G_v)`` Delta head projection + exact bilinear ``conj3``
        head-width scaling + pre->post-read lift, exact RoPE-preserving attention
        head projection, gauge-invariant sign-preserving SwiGLU neuron merging, and
        optional budget-driven Delta rank allocation via ``delta_state_budget``).
    """
    with _no_autocast_ctx(), _solver_stats_ctx() as solver_stats:
        return _compile_atg_transport_v70_impl(
            teacher,
            student_cfg,
            sketch=sketch,
            transport_cfg=transport_cfg,
            oracle_uq=oracle_uq,
            dtype=dtype,
            compute_device=compute_device,
            solver_dtype=solver_dtype,
            use_megakernel=use_megakernel,
            gpu_fast_compile=gpu_fast_compile,
            _solver_stats=solver_stats,
        )


def _compile_atg_transport_v70_impl(
    teacher: nn.Module,
    student_cfg: Any,
    *,
    sketch: Optional[S2CalibrationSketch] = None,
    transport_cfg: Optional[TransportConfig] = None,
    oracle_uq: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
    gpu_fast_compile: Optional[bool] = None,
    _solver_stats: Optional[Dict[str, int]] = None,
) -> TransportResult:
    mb_mod = _import_macroblock_module()
    t_cfg = TransportConfig() if transport_cfg is None else transport_cfg
    mode = t_cfg.mode
    if mode not in ("weight_only_pca", "s2_pca", "s2_atg_full"):
        raise ValueError(f"Unsupported transport mode: {mode!r}")

    ridge_cfg = _validate_finite_scalar(t_cfg.ridge, "transport_cfg.ridge", min_val=0.0)
    if t_cfg.clos_max_norm is not None:
        _validate_finite_scalar(t_cfg.clos_max_norm, "transport_cfg.clos_max_norm", min_val=0.0, strict_min=True)
    _validate_int_scalar(t_cfg.clos_als_iters, "transport_cfg.clos_als_iters", min_val=0)
    _validate_int_scalar(t_cfg.clos_gauge_outer_iters, "transport_cfg.clos_gauge_outer_iters", min_val=0)
    _validate_int_scalar(t_cfg.clos_random_restarts, "transport_cfg.clos_random_restarts", min_val=0)

    teacher_cfg = _get_model_cfg(teacher)
    canonical = mb_mod.extract_qwen35_or_38_macroblocks(teacher.state_dict(), teacher_cfg)
    d_t = int(teacher_cfg.hidden_size)
    d_s = int(student_cfg.hidden_size)
    if d_s <= 0 or d_s > d_t:
        raise ValueError(f"Expected 1 <= student hidden_size ({d_s}) <= teacher hidden_size ({d_t})")

    # Preflight architecture compatibility validation (fail closed before instantiating student!)
    if int(student_cfg.vocab_size) != int(teacher_cfg.vocab_size):
        raise ValueError(
            f"vocab_size mismatch: student={student_cfg.vocab_size} != teacher={teacher_cfg.vocab_size}"
        )
    if int(student_cfg.n_macro_blocks) != int(teacher_cfg.n_macro_blocks):
        raise ValueError(
            f"n_macro_blocks mismatch: student={student_cfg.n_macro_blocks} != teacher={teacher_cfg.n_macro_blocks}"
        )
    if int(student_cfg.delta_per_macro) != int(teacher_cfg.delta_per_macro):
        raise ValueError(
            f"delta_per_macro mismatch: student={student_cfg.delta_per_macro} != teacher={teacher_cfg.delta_per_macro}"
        )
    if int(student_cfg.conv_kernel_size) != int(teacher_cfg.conv_kernel_size):
        raise ValueError(
            f"conv_kernel_size mismatch: student={student_cfg.conv_kernel_size} != teacher={teacher_cfg.conv_kernel_size}"
        )
    if int(student_cfg.delta_num_k_heads) != int(teacher_cfg.delta_num_k_heads):
        raise ValueError(
            f"delta_num_k_heads mismatch: student={student_cfg.delta_num_k_heads} != teacher={teacher_cfg.delta_num_k_heads}"
        )
    if int(student_cfg.delta_num_v_heads) != int(teacher_cfg.delta_num_v_heads):
        raise ValueError(
            f"delta_num_v_heads mismatch: student={student_cfg.delta_num_v_heads} != teacher={teacher_cfg.delta_num_v_heads}"
        )
    if int(student_cfg.attn_num_q_heads) != int(teacher_cfg.attn_num_q_heads):
        raise ValueError(
            f"attn_num_q_heads mismatch: student={student_cfg.attn_num_q_heads} != teacher={teacher_cfg.attn_num_q_heads}"
        )
    if int(student_cfg.attn_num_kv_heads) != int(teacher_cfg.attn_num_kv_heads):
        raise ValueError(
            f"attn_num_kv_heads mismatch: student={student_cfg.attn_num_kv_heads} != teacher={teacher_cfg.attn_num_kv_heads}"
        )

    # Strict RoPE & attention head-dimension compatibility validation (B7!)
    t_rope_theta = _validate_finite_scalar(teacher_cfg.rope_theta, "teacher.rope_theta", min_val=0.0, strict_min=True)
    s_rope_theta = _validate_finite_scalar(student_cfg.rope_theta, "student.rope_theta", min_val=0.0, strict_min=True)
    t_head_dim = int(teacher_cfg.attn_head_dim)
    s_head_dim = int(student_cfg.attn_head_dim)
    t_rot_dim = int(teacher_cfg.rotary_dim)
    s_rot_dim = int(student_cfg.rotary_dim)
    if (t_rot_dim > 0 or s_rot_dim > 0) and s_rope_theta != t_rope_theta:
        raise ValueError(
            f"Incompatible rope_theta for exact RoPE frequency preservation: "
            f"student={s_rope_theta!r} != teacher={t_rope_theta!r}"
        )
    t_pass_dim = t_head_dim - t_rot_dim
    s_pass_dim = s_head_dim - s_rot_dim
    if s_head_dim > t_head_dim:
        raise ValueError(
            f"Cannot expand attention head_dim from teacher={t_head_dim} to student={s_head_dim}"
        )
    approx_rope_used = False
    if s_head_dim == t_head_dim:
        if s_rot_dim != t_rot_dim:
            raise ValueError(
                f"Incompatible attention rotary_dim (partial_rotary_factor): student={s_rot_dim} "
                f"({student_cfg.partial_rotary_factor}) != teacher={t_rot_dim} ({teacher_cfg.partial_rotary_factor})"
            )
    else:
        if s_rot_dim != t_rot_dim:
            if not t_cfg.allow_approx_rope_head_compression:
                raise ValueError(
                    f"Incompatible attention head/RoPE geometry: teacher (head_dim={t_head_dim}, "
                    f"rotary_dim={t_rot_dim}) -> student (head_dim={s_head_dim}, rotary_dim={s_rot_dim}) "
                    f"changes RoPE frequencies inv_freq = theta^(-2i/rotary_dim). Set "
                    f"student_cfg.partial_rotary_factor = {t_rot_dim}/{s_head_dim} for exact RoPE "
                    f"frequency preservation, or set transport_cfg.allow_approx_rope_head_compression=True."
                )
            if s_rot_dim > t_rot_dim or s_pass_dim > t_pass_dim:
                raise ValueError(
                    f"Approximate RoPE head compression requires s_rot_dim ({s_rot_dim}) <= t_rot_dim ({t_rot_dim}) "
                    f"and s_pass_dim ({s_pass_dim}) <= t_pass_dim ({t_pass_dim})"
                )
            approx_rope_used = True
        elif s_pass_dim > t_pass_dim:
            raise ValueError(
                f"Student pass-through dim {s_pass_dim} exceeds teacher pass-through dim {t_pass_dim}"
            )

    # Resolve target/compute devices BEFORE sketch validation & student instantiation so ZERO CPU
    # reductions or CPU parameter allocations occur on CUDA compile paths (B2!).
    target_dtype = next(teacher.parameters()).dtype if dtype is None else dtype
    target_device = next(teacher.parameters()).device
    raw_compute_dev = compute_device if compute_device is not None else t_cfg.compute_device
    work_dev = _resolve_compute_device(
        raw_compute_dev,
        target_device if target_device.type == "cuda" else torch.device("cpu"),
    )
    raw_solver_dt = solver_dtype if solver_dtype is not None else t_cfg.solver_dtype
    work_dt = _resolve_solver_dtype(raw_solver_dt, work_dev)
    raw_use_mk = use_megakernel if use_megakernel is not None else t_cfg.use_megakernel
    if raw_use_mk is not None and not isinstance(raw_use_mk, bool):
        raise TypeError(f"use_megakernel must be a bool or None, got {type(raw_use_mk).__name__}")
    use_mk = (work_dev.type == "cuda") if raw_use_mk is None else bool(raw_use_mk)
    mk_active = (work_dt in (torch.float32, torch.float64)) and (_try_import_v70_megakernel(use_mk, work_dev) is not None)
    raw_gpu_fast = gpu_fast_compile if gpu_fast_compile is not None else t_cfg.gpu_fast_compile
    if raw_gpu_fast is not None and not isinstance(raw_gpu_fast, bool):
        raise TypeError(f"gpu_fast_compile must be a bool or None, got {type(raw_gpu_fast).__name__}")
    use_gpu_fast = (work_dev.type == "cuda") if raw_gpu_fast is None else bool(raw_gpu_fast)

    if sketch is not None:
        _validate_sketch_for_teacher(sketch, teacher_cfg, compute_device=work_dev)

    # Optional budget-driven Delta rank allocation wired directly into compiler (B11!)
    delta_alloc_info: Optional[Dict[str, Any]] = None
    if t_cfg.delta_state_budget is not None:
        if sketch is None:
            raise ValueError("transport_cfg.delta_state_budget requires a calibration sketch")
        student_cfg, delta_alloc_info = allocate_student_delta_config(
            teacher_cfg,
            sketch,
            t_cfg.delta_state_budget,
            base_student_cfg=student_cfg,
            score_mode="coord_diag",
        )

    eps_t = _validate_finite_scalar(teacher_cfg.rms_norm_eps, "teacher.rms_norm_eps", min_val=0.0, strict_min=True)
    eps_s = _validate_finite_scalar(student_cfg.rms_norm_eps, "student.rms_norm_eps", min_val=0.0, strict_min=True)
    lam = retained_width_lambda(d_s, eps_s, d_t, eps_t)
    scale_in = math.sqrt(float(d_t) / float(d_s))

    # Validate Delta rank ranges before instantiating student
    n_macros = int(student_cfg.n_macro_blocks)
    n_deltas = int(student_cfg.delta_per_macro)
    n_k_h = int(teacher_cfg.delta_num_k_heads)
    n_v_h = int(teacher_cfg.delta_num_v_heads)
    d_k_t = int(teacher_cfg.delta_head_k_dim)
    d_v_t = int(teacher_cfg.delta_head_v_dim)
    n_q_h = int(teacher_cfg.attn_num_q_heads)
    n_kv_h = int(teacher_cfg.attn_num_kv_heads)

    def _resolve_layer_dim(val: Union[int, Sequence[int]], m_i: int, d_i: int) -> int:
        if isinstance(val, int):
            return val
        flat = m_i * n_deltas + d_i
        if len(val) == n_macros * n_deltas:
            return int(val[flat])
        return int(val[m_i])

    for m_idx in range(n_macros):
        for d_idx in range(n_deltas):
            rk_chk = _resolve_layer_dim(student_cfg.delta_head_k_dim, m_idx, d_idx)
            rv_chk = _resolve_layer_dim(student_cfg.delta_head_v_dim, m_idx, d_idx)
            if rk_chk <= 0 or rk_chk > d_k_t:
                raise ValueError(f"Macro {m_idx} delta {d_idx}: r_k={rk_chk} outside [1, {d_k_t}]")
            if rv_chk <= 0 or rv_chk > d_v_t:
                raise ValueError(f"Macro {m_idx} delta {d_idx}: r_v={rv_chk} outside [1, {d_v_t}]")

    student = _instantiate_student_on_device(mb_mod, student_cfg, target_device, target_dtype)

    # Step 1: Select orthonormal residual subspace U in R^{d_T x d_S} directly ON work_dev (0 GPU->CPU->GPU bounce!)
    if oracle_uq is not None:
        u_sub_w = _validate_orthonormal_frame(
            oracle_uq.to(device=work_dev) if work_dev.type == "cuda" else oracle_uq,
            (d_t, d_s),
            "oracle_uq",
        )
        sub_info: Dict[str, Any] = {"mode": "oracle_uq"}
    elif mode == "weight_only_pca":
        u_sub_w, sub_info = _select_residual_subspace_impl(
            canonical,
            d_s,
            sketch=None,
            mode="weight_only_pca",
            ridge=ridge_cfg,
            compute_device=work_dev,
            solver_dtype=work_dt,
            keep_on_device=True,
        )
    elif mode == "s2_pca":
        u_sub_w, sub_info = _select_residual_subspace_impl(
            canonical,
            d_s,
            sketch=sketch,
            mode="s2_pca",
            ridge=ridge_cfg,
            compute_device=work_dev,
            solver_dtype=work_dt,
            keep_on_device=True,
        )
    else:
        sub_mode = "s2_downstream" if (sketch is not None and t_cfg.use_downstream_metric) else "weight_only_pca"
        u_sub_w, sub_info = _select_residual_subspace_impl(
            canonical,
            d_s,
            sketch=sketch,
            mode=sub_mode,
            ridge=ridge_cfg,
            compute_device=work_dev,
            solver_dtype=work_dt,
            keep_on_device=True,
        )
    # Step 2: Determine per-layer Delta head frames (K_h, V_h) & per-macro Attention head indices
    use_asym = (mode == "s2_atg_full") and (sketch is not None) and t_cfg.use_asymmetric_delta_frames
    k_frames_all: List[List[torch.Tensor]] = []
    v_frames_all: List[List[torch.Tensor]] = []
    attn_head_idx_all: List[List[int]] = []
    for m_idx in range(n_macros):
        kf_m: List[torch.Tensor] = []
        vf_m: List[torch.Tensor] = []
        for d_idx in range(n_deltas):
            rk = _resolve_layer_dim(student_cfg.delta_head_k_dim, m_idx, d_idx)
            rv = _resolve_layer_dim(student_cfg.delta_head_v_dim, m_idx, d_idx)
            gk = sketch.macro_sketches[m_idx].delta_sketches[d_idx].g_k if use_asym else None
            gv = sketch.macro_sketches[m_idx].delta_sketches[d_idx].g_v if use_asym else None
            kf_m.append(_select_head_frames(gk, n_k_h, d_k_t, rk, use_gram=use_asym, compute_device=work_dev))
            vf_m.append(_select_head_frames(gv, n_v_h, d_v_t, rv, use_gram=use_asym, compute_device=work_dev))
        k_frames_all.append(kf_m)
        v_frames_all.append(vf_m)
        attn_head_idx_all.append(
            _select_attn_head_indices(
                canonical.macro_blocks[m_idx].attn,
                num_q_heads=n_q_h,
                num_kv_heads=n_kv_h,
                t_head_dim=t_head_dim,
                s_head_dim=s_head_dim,
                t_rot_dim=t_rot_dim,
                s_rot_dim=s_rot_dim,
                compute_device=work_dev,
            )
        )

    # Shared downstream metric square root helper used IDENTICALLY in Step 3 (gauge) & Step 5 (deployment)!
    def _make_downstream_g_sqrt(gm_t: torch.Tensor, basis_mat: torch.Tensor) -> torch.Tensor:
        gm_raw = gm_t if gm_t.device == work_dev else gm_t.to(device=work_dev)
        if _has_ieee_subnormal_or_nonfinite(gm_raw):
            raise ValueError("Downstream metric contains IEEE subnormal or non-finite values")
        gm64 = _to_f64(gm_raw)
        b_w = basis_mat if basis_mat.device == work_dev else basis_mat.to(device=work_dev)
        gm_scale = float(gm64.abs().max().item()) if gm64.numel() > 0 else 0.0
        if not math.isfinite(gm_scale):
            raise ValueError("Non-finite downstream metric in _make_downstream_g_sqrt")
        if gm_scale > 0.0:
            gm_u = gm64 / gm_scale
            tr_raw_u = float(torch.trace(gm_u).item())
            if (not math.isfinite(tr_raw_u)) or tr_raw_u < 0.0:
                raise ValueError(f"Invalid downstream metric trace (normalized tr={tr_raw_u!r})")
            min_eig_gm = float(torch.linalg.eigvalsh(0.5 * (gm_u + gm_u.transpose(0, 1))).min().item())
            if (not math.isfinite(min_eig_gm)) or min_eig_gm < -1e-8:
                raise ValueError(f"Downstream metric is not positive semidefinite (min_eig={min_eig_gm!r})")
            g_proj_u = b_w.transpose(0, 1) @ gm_u @ b_w
            tr_u = float(torch.trace(g_proj_u).item())
            if (not math.isfinite(tr_u)) or tr_u < 0.0:
                raise ValueError(f"Invalid projected downstream metric trace (normalized tr={tr_u!r})")
            g_proj = g_proj_u * gm_scale
            if not bool(torch.isfinite(g_proj).all().item()):
                raise ValueError("Overflow in projected downstream metric")
            tr_val = tr_u * gm_scale
            if (not math.isfinite(tr_val)) or tr_val < 0.0:
                raise ValueError("Overflow or negative value in projected downstream metric trace")
        else:
            g_proj = torch.zeros((b_w.shape[1], b_w.shape[1]), dtype=torch.float64, device=b_w.device)
            tr_val = 0.0
        g_floor = max(ridge_cfg, 1e-2 * tr_val / float(d_s))
        if not math.isfinite(g_floor):
            raise ValueError("Non-finite downstream metric ridge floor")
        g_sq, _, _, _ = _spd_sqrt_and_inv_sqrt(g_proj, ridge=g_floor, dtype=torch.float64)
        return g_sq

    # Step 3: Optimize shared residual orthogonal gauge Q in O(d_S) when Clos-3 is enabled
    q_gauge_w = torch.eye(d_s, dtype=torch.float64, device=work_dev)
    gauge_info: Dict[str, Any] = {"skipped": True}
    precomputed_clos_factors: Dict[Any, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    gauge_ops: List[ClosGaugeOperatorSpec] = []
    use_clos = bool(getattr(student_cfg, "use_clos3", False))
    clos_a = student_cfg.clos_a
    clos_b = student_cfg.clos_b
    if clos_a is None or clos_b is None:
        clos_a, clos_b = choose_clos_ab(d_s)
    clos_ls_ridge = min(ridge_cfg, 1e-12)

    if (
        oracle_uq is None
        and use_clos
        and mode == "s2_atg_full"
        and t_cfg.optimize_clos_gauge
    ):
        for m_idx in range(n_macros):
            mb_w = canonical.macro_blocks[m_idx]
            mb_s = student.macro_blocks[m_idx]
            g_down_u = None
            if sketch is not None and t_cfg.use_downstream_metric:
                g_down_u = _make_downstream_g_sqrt(sketch.macro_sketches[m_idx].g_downstream, u_sub_w)
            for d_idx in range(n_deltas):
                dw = mb_w.deltas[d_idx]
                ds_mod = mb_s.deltas[d_idx]
                ds_mix = getattr(ds_mod, "mixer", ds_mod)
                if hasattr(ds_mix.out_proj, "b1"):
                    v_fr_g = v_frames_all[m_idx][d_idx]
                    rv = v_fr_g.shape[2]
                    head_rms_scale = math.sqrt(float(d_v_t) / float(rv))
                    nw_t = _to_f64(dw.norm_weight).to(device=work_dev)
                    nw_per_head = nw_t.unsqueeze(0).expand(n_v_h, d_v_t) if nw_t.numel() == d_v_t else nw_t.reshape(n_v_h, d_v_t)
                    w_o_t = _to_f64(dw.out_proj).to(device=work_dev).reshape(d_t, n_v_h, d_v_t) * nw_per_head.unsqueeze(0)
                    w_o_u = (
                        lam
                        * head_rms_scale
                        * torch.einsum("ds,dhv,hvr->shr", u_sub_w, w_o_t, v_fr_g).reshape(d_s, n_v_h * rv)
                    )
                    if w_o_u.shape[0] == d_s and w_o_u.shape[1] % clos_b == 0:
                        gauge_ops.append(
                            ClosGaugeOperatorSpec(
                                w=w_o_u,
                                kind="left",
                                g_left=g_down_u,
                                s_right=None,
                                weight=1.0,
                                a_mid=int(ds_mix.out_proj.b1.shape[1]),
                                op_key=("delta_out", m_idx, d_idx),
                            )
                        )
            aw = mb_w.attn
            as_mod = mb_s.attn
            as_mix = getattr(as_mod, "mixer", as_mod)
            if hasattr(as_mix.o_proj, "b1"):
                idx_h = attn_head_idx_all[m_idx]
                wo_t_sel = _to_f64(aw.o_proj).to(device=work_dev).reshape(d_t, n_q_h, t_head_dim)[:, :, idx_h].reshape(d_t, n_q_h * s_head_dim)
                w_ao = lam * (u_sub_w.transpose(0, 1) @ wo_t_sel)
                if w_ao.shape[0] == d_s and w_ao.shape[1] % clos_b == 0:
                    gauge_ops.append(
                        ClosGaugeOperatorSpec(
                            w=w_ao,
                            kind="left",
                            g_left=g_down_u,
                            s_right=None,
                            weight=1.0,
                            a_mid=int(as_mix.o_proj.b1.shape[1]),
                            op_key=("attn_out", m_idx),
                        )
                    )
            if hasattr(mb_s, "res_clos") and hasattr(mb_s.res_clos, "b1"):
                w_eff = torch.zeros((d_s, d_s), dtype=torch.float64, device=work_dev)
                for d_idx in range(n_deltas):
                    dw = mb_w.deltas[d_idx]
                    g_in = _to_f64(dw.input_norm_gain).to(device=work_dev)
                    w_v = _to_f64(dw.in_proj_qkv).to(device=work_dev)[2 * n_k_h * d_k_t :] * g_in.unsqueeze(0)
                    w_o = _to_f64(dw.out_proj).to(device=work_dev)
                    w_eff = w_eff + (u_sub_w.transpose(0, 1) @ (w_o @ w_v) @ u_sub_w)
                gauge_ops.append(
                    ClosGaugeOperatorSpec(
                        w=w_eff, kind="both", g_left=g_down_u, s_right=None, weight=1.0, op_key=("res_clos", m_idx)
                    )
                )
            for sub_tag, sub_mod, sub_w, ffn_sig in (
                [(f"d{i}", mb_s.deltas[i], mb_w.deltas[i], None if sketch is None else sketch.macro_sketches[m_idx].delta_sketches[i].ffn_sigma_x) for i in range(n_deltas)]
                + [("attn", mb_s.attn, mb_w.attn, None if sketch is None else sketch.macro_sketches[m_idx].attn_sketch.ffn_sigma_x)]
            ):
                s_ffn_u = None
                if ffn_sig is not None:
                    ffn_sig_w = _to_f64(ffn_sig).to(device=work_dev)
                    s_ffn_u, _, _, _ = _spd_sqrt_and_inv_sqrt(
                        u_sub_w.transpose(0, 1) @ ffn_sig_w @ u_sub_w, ridge=ridge_cfg, dtype=torch.float64
                    )
                if hasattr(sub_mod, "mlp"):
                    for proj_name, w_t_mat in (
                        ("gate_proj", sub_w.gate_proj),
                        ("up_proj", sub_w.up_proj),
                    ):
                        p_mod = getattr(sub_mod.mlp, proj_name, None)
                        if p_mod is not None and hasattr(p_mod, "b1"):
                            w_p_u = scale_in * (
                                (_to_f64(w_t_mat).to(device=work_dev) * _to_f64(sub_w.post_attn_norm_gain).to(device=work_dev).unsqueeze(0))
                                @ u_sub_w
                            )
                            if w_p_u.shape[0] == int(p_mod.out_features) and w_p_u.shape[1] == d_s:
                                gauge_ops.append(
                                    ClosGaugeOperatorSpec(
                                        w=w_p_u,
                                        kind="right",
                                        g_left=None,
                                        s_right=s_ffn_u,
                                        weight=0.5,
                                        a_mid=int(p_mod.b1.shape[1]),
                                        op_key=("mlp", m_idx, sub_tag, proj_name),
                                    )
                                )
        if gauge_ops:
            q_gauge_w, gauge_factors, gauge_info = optimize_clos3_orthogonal_gauge(
                gauge_ops,
                clos_a,
                clos_b,
                n_outer=t_cfg.clos_gauge_outer_iters,
                n_als_iters=t_cfg.clos_als_iters,
                n_random_restarts=t_cfg.clos_random_restarts,
                max_norm=t_cfg.clos_max_norm,
                ridge=clos_ls_ridge,
                seed=t_cfg.seed,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
            )
            for spec, facs in zip(gauge_ops, gauge_factors):
                if spec.op_key is not None:
                    precomputed_clos_factors[spec.op_key] = facs

    uq_w64 = u_sub_w @ q_gauge_w  # [d_T, d_S], exact UQ^T UQ = I on work_dev
    uq_w64 = _validate_orthonormal_frame(uq_w64, (d_t, d_s), "uq")

    def _off_subspace_rms_scale(sigma_pre: Optional[torch.Tensor]) -> float:
        """Scale-safe empirical S2 off-subspace RMSNorm compensation factor in (0, 1] (B8!).

        Normalizes covariance by ``max(|Sigma|)`` BEFORE computing traces so large finite
        covariances (e.g. ``5e307 * I``) never overflow traces into ``NaN``, and explicitly
        fails closed (``ValueError``) on any negative or nonfinite total/projected trace,
        indefinite covariance, numerator, denominator, or ratio BEFORE applying clamps.
        """
        if (not t_cfg.use_off_subspace_rms_approx) or mode != "s2_atg_full" or sigma_pre is None:
            return 1.0
        sp_raw = sigma_pre if sigma_pre.device == work_dev else sigma_pre.to(device=work_dev)
        if _has_ieee_subnormal_or_nonfinite(sp_raw):
            raise ValueError("sigma_pre contains IEEE subnormal or non-finite values")
        sp = _to_f64(sp_raw)
        _validate_finite(sp, "sigma_pre")
        if sp.numel() == 0:
            return 1.0
        sp_scale = float(sp.abs().max().item())
        if not math.isfinite(sp_scale):
            raise ValueError(f"Non-finite covariance scale in _off_subspace_rms_scale: {sp_scale!r}")
        if sp_scale == 0.0:
            return 1.0
        sp_u = sp / sp_scale
        min_eig_sp = float(torch.linalg.eigvalsh(0.5 * (sp_u + sp_u.transpose(0, 1))).min().item())
        if (not math.isfinite(min_eig_sp)) or min_eig_sp < -1e-8:
            raise ValueError(
                f"Covariance matrix in _off_subspace_rms_scale is not positive semidefinite (min_eig={min_eig_sp!r})"
            )
        tr_tot_u = float(torch.trace(sp_u).item())
        tr_in_u = float(torch.trace(uq_w64.transpose(0, 1) @ sp_u @ uq_w64).item())
        if (not math.isfinite(tr_tot_u)) or (not math.isfinite(tr_in_u)):
            raise ValueError(
                f"Non-finite normalized covariance traces in _off_subspace_rms_scale: "
                f"tr_tot_u={tr_tot_u!r}, tr_in_u={tr_in_u!r}"
            )
        if tr_tot_u < 0.0 or tr_in_u < 0.0:
            raise ValueError(
                f"Negative covariance trace in _off_subspace_rms_scale: "
                f"tr_tot_u={tr_tot_u!r}, tr_in_u={tr_in_u!r}"
            )
        if tr_tot_u == 0.0:
            return 1.0
        eps_u = eps_t / sp_scale
        if not math.isfinite(eps_u):
            # eps_t strictly exceeds tiny covariance scale -> exact ratio 1.0
            return 1.0
        num_u = tr_in_u / float(d_t) + eps_u
        den_u = tr_tot_u / float(d_t) + eps_u
        if (not math.isfinite(num_u)) or (not math.isfinite(den_u)) or num_u <= 0.0 or den_u <= 0.0:
            raise ValueError(
                f"Invalid RMS compensation ratio terms: num_u={num_u!r}, den_u={den_u!r}"
            )
        ratio = num_u / den_u
        if (not math.isfinite(ratio)) or ratio < 0.0:
            raise ValueError(f"Non-finite or negative RMS compensation ratio: {ratio!r}")
        out_scale = math.sqrt(min(1.0, max(1e-6, ratio)))
        if not math.isfinite(out_scale):
            raise ValueError(f"Non-finite RMS compensation scale: {out_scale!r}")
        return out_scale

    # Step 4: Project embeddings & final LM head (with strict tied-student protection, B4!)
    absorbed_gains = bool(getattr(student_cfg, "absorbed_rms_gains", True))
    alpha_fin = _off_subspace_rms_scale(None if sketch is None else sketch.sigma_final)
    lm_scale = scale_in * alpha_fin

    is_tied_student = bool(getattr(student_cfg, "tie_word_embeddings", False)) or (
        student.lm_head.weight.data_ptr() == student.embed_tokens.weight.data_ptr()
    )
    is_exact_identity_uq = (d_s == d_t) and bool(
        torch.equal(uq_w64, torch.eye(d_t, dtype=torch.float64, device=uq_w64.device))
    )
    vocab_chunk_rows = 16384
    n_vocab_t = int(canonical.embed_tokens.shape[0])
    tied_resolution = "untied"

    if not is_tied_student:
        def _install_vocab_chunked(
            dst_param: torch.Tensor,
            src_mat: torch.Tensor,
            *,
            col_gain: Optional[torch.Tensor],
            scalar_scale: float,
            name_tag: str,
        ) -> None:
            """Stream vocab projection directly into ``dst_param`` on ``work_dev`` (0 host FP64 alloc, 0 matmul when UQ==I!)."""
            n_vocab = int(src_mat.shape[0])
            dst_dt = dst_param.dtype
            dst_dev = dst_param.device
            if tuple(dst_param.shape) != (n_vocab, d_s):
                raise ValueError(f"{name_tag} shape mismatch: dst={tuple(dst_param.shape)} vs expected={(n_vocab, d_s)}")
            gain_w: Optional[torch.Tensor] = None
            if col_gain is not None:
                gain_w = _to_f64(col_gain).to(device=work_dev) if work_dev.type == "cuda" else _to_f64(col_gain).cpu()
                _validate_finite(gain_w, f"{name_tag}.gain")

            # Fast path when UQ == I, no gain, and unit scale: zero matmul (and zero FP64 alloc when dtypes match!)
            unit_id_copy = is_exact_identity_uq and (gain_w is None) and (scalar_scale == 1.0)
            native_direct_copy = unit_id_copy and (src_mat.dtype == dst_dt)

            def _compute_chunk(r0: int, r1: int) -> torch.Tensor:
                if native_direct_copy:
                    blk_nat = src_mat[r0:r1].detach()
                    if blk_nat.device != work_dev:
                        blk_nat = blk_nat.to(device=work_dev)
                    _validate_finite(blk_nat, f"{name_tag}[{r0}:{r1}]")
                    return blk_nat
                blk = (
                    _to_f64(src_mat[r0:r1]).to(device=work_dev)
                    if work_dev.type == "cuda"
                    else _to_f64(src_mat[r0:r1]).cpu()
                )
                _validate_finite(blk, f"{name_tag}[{r0}:{r1}]")
                if unit_id_copy:
                    casted = blk.to(dtype=dst_dt)
                else:
                    if gain_w is not None:
                        blk = blk * gain_w.unsqueeze(0)
                    proj = (scalar_scale * blk) if is_exact_identity_uq else (scalar_scale * (blk @ uq_w64))
                    casted = proj.to(dtype=dst_dt)
                if not bool(torch.isfinite(casted).all().item()):
                    raise ValueError(f"{name_tag}[{r0}:{r1}] overflows or becomes non-finite after cast to {dst_dt}")
                return casted

            if n_vocab <= vocab_chunk_rows:
                casted_all = _compute_chunk(0, n_vocab)
                with torch.no_grad():
                    dst_param.copy_(casted_all.to(device=dst_dev, dtype=dst_dt))
                return

            # Transactional two-pass chunked streaming: verify ALL chunks finite BEFORE mutating dst_param!
            for r0 in range(0, n_vocab, vocab_chunk_rows):
                r1 = min(n_vocab, r0 + vocab_chunk_rows)
                _ = _compute_chunk(r0, r1)
            with torch.no_grad():
                for r0 in range(0, n_vocab, vocab_chunk_rows):
                    r1 = min(n_vocab, r0 + vocab_chunk_rows)
                    casted_c = _compute_chunk(r0, r1)
                    dst_param[r0:r1].copy_(casted_c.to(device=dst_dev, dtype=dst_dt))

        _install_vocab_chunked(
            student.embed_tokens.weight,
            canonical.embed_tokens,
            col_gain=None,
            scalar_scale=lam,
            name_tag="embed_tokens.weight",
        )
        _set_norm_unit_identity(student.final_norm, absorbed=absorbed_gains)
        _install_vocab_chunked(
            student.lm_head.weight,
            canonical.lm_head,
            col_gain=canonical.final_norm_gain,
            scalar_scale=lm_scale,
            name_tag="lm_head.weight",
        )
    else:
        u64_t = _dtype_unit_roundoff(torch.float64)
        emb_dtype = student.embed_tokens.weight.dtype
        u_emb = _dtype_unit_roundoff(emb_dtype)
        # Use chunked GPU-native tied path whenever V*d_T > 65,536 (prevents 30.5 GB CPU FP64 blowup!)
        # OR whenever gpu_fast_compile & exact identity U_Q == I!
        use_chunked_tied = (n_vocab_t * d_t > 65_536) or (use_gpu_fast and is_exact_identity_uq)
        handled_tied_fast = False

        if use_chunked_tied:
            # 100% vectorized GPU-native chunked tied verifier (ZERO .cpu(), ZERO .tolist(), ZERO Fraction!)
            fin_gain_w = _to_f64(canonical.final_norm_gain).to(device=work_dev)
            _validate_finite(fin_gain_w, "final_norm_gain")

            # Check per-column exactness in bounded 16K-row chunks ON work_dev (0 full-vocab FP64 allocation!)
            same_ptr_raw = canonical.lm_head.data_ptr() == canonical.embed_tokens.data_ptr() and (
                canonical.lm_head.dtype == canonical.embed_tokens.dtype
            )
            native_tied_id = (
                same_ptr_raw
                and is_exact_identity_uq
                and (lam == 1.0)
                and (emb_dtype == canonical.embed_tokens.dtype)
            )
            zero_emb_t = torch.ones(d_t, dtype=torch.bool, device=work_dev)
            zero_lm_raw_t = torch.ones(d_t, dtype=torch.bool, device=work_dev)
            eq_raw_t = torch.ones(d_t, dtype=torch.bool, device=work_dev)
            for r0 in range(0, n_vocab_t, vocab_chunk_rows):
                r1 = min(n_vocab_t, r0 + vocab_chunk_rows)
                if native_tied_id:
                    e_nat = canonical.embed_tokens[r0:r1].detach()
                    if e_nat.device != work_dev:
                        e_nat = e_nat.to(device=work_dev)
                    _validate_finite(e_nat, f"embed_tokens[{r0}:{r1}]")
                    z_col = (e_nat == 0).all(dim=0)
                    zero_emb_t &= z_col
                    zero_lm_raw_t &= z_col
                else:
                    e_c = _to_f64(canonical.embed_tokens[r0:r1]).to(device=work_dev)
                    _validate_finite(e_c, f"embed_tokens[{r0}:{r1}]")
                    zero_emb_t &= (e_c == 0.0).all(dim=0)
                    if same_ptr_raw:
                        zero_lm_raw_t &= (e_c == 0.0).all(dim=0)
                    else:
                        l_c = _to_f64(canonical.lm_head[r0:r1]).to(device=work_dev)
                        _validate_finite(l_c, f"lm_head[{r0}:{r1}]")
                        zero_lm_raw_t &= (l_c == 0.0).all(dim=0)
                        eq_raw_t &= (l_c == e_c).all(dim=0)

            zero_lm_t = (fin_gain_w == 0.0) | zero_lm_raw_t
            both_zero_col = zero_emb_t & zero_lm_t
            both_zero_all = bool(both_zero_col.all().item())
            reconcilable_col = eq_raw_t | both_zero_col | ((~zero_emb_t) & zero_lm_t)
            all_raw_eq_or_zero = bool(reconcilable_col.all().item())

            # For small synthetic vocabs where raw columns differ (e.g. non-unit scalar multiple tests),
            # fall back to the exact small-vocab Dekker/Fraction verifier below!
            if all_raw_eq_or_zero or (n_vocab_t * d_t > 65_536):
                beta_k = torch.where(zero_lm_t, torch.zeros_like(fin_gain_w), fin_gain_w)  # [d_T]
                if both_zero_all:
                    proj_betas_ok = True
                    has_any_active = torch.zeros(d_s, dtype=torch.bool, device=work_dev)
                    proj_beta_w = torch.ones(d_s, dtype=torch.float64, device=work_dev)
                elif is_exact_identity_uq:
                    proj_betas_ok = all_raw_eq_or_zero
                    has_any_active = ~both_zero_col
                    proj_beta_w = torch.where(has_any_active, beta_k, torch.ones_like(beta_k))
                else:
                    # Exact columnwise support uniformity test: every nonzero entry of U_Q[:, c_s]
                    # outside both-zero teacher coordinates must share an exact equal FP64 beta_k!
                    active_supp = (uq_w64 != 0.0) & (~both_zero_col.unsqueeze(1))  # [d_T, d_S]
                    bad_supp = active_supp & (~reconcilable_col.unsqueeze(1))
                    has_any_active = active_supp.any(dim=0)  # [d_S]
                    pos_inf = torch.full((d_t, d_s), float("inf"), dtype=torch.float64, device=work_dev)
                    neg_inf = torch.full((d_t, d_s), float("-inf"), dtype=torch.float64, device=work_dev)
                    bk_exp = beta_k.unsqueeze(1).expand(d_t, d_s)
                    b_min = torch.where(active_supp, bk_exp, pos_inf).amin(dim=0)
                    b_max = torch.where(active_supp, bk_exp, neg_inf).amax(dim=0)
                    proj_ok_vec = (~bad_supp.any(dim=0)) & ((~has_any_active) | (b_min == b_max))
                    proj_betas_ok = bool(proj_ok_vec.all().item())
                    proj_beta_w = torch.where(has_any_active, b_min, torch.ones_like(b_min))

                def _chunk_emb_lm(r0: int, r1: int) -> Tuple[torch.Tensor, torch.Tensor]:
                    e_raw = _to_f64(canonical.embed_tokens[r0:r1]).to(device=work_dev)
                    l_raw = e_raw if same_ptr_raw else _to_f64(canonical.lm_head[r0:r1]).to(device=work_dev)
                    if is_exact_identity_uq:
                        e_p = lam * e_raw
                        l_p = lm_scale * (l_raw * fin_gain_w.unsqueeze(0))
                    else:
                        e_p = lam * (e_raw @ uq_w64)
                        l_p = lm_scale * ((l_raw * fin_gain_w.unsqueeze(0)) @ uq_w64)
                    return e_p, l_p

                if both_zero_all:
                    exact_coinc_betas = True
                elif not proj_betas_ok:
                    exact_coinc_betas = False
                elif lm_scale == lam:
                    exact_coinc_betas = bool(((~has_any_active) | (proj_beta_w == 1.0)).all().item())
                else:
                    # Exact vectorized Dekker TwoProd coincidence check on work_dev (ZERO CPU/Fraction!)
                    split_64 = 134217729.0  # 2^27 + 1
                    ca = split_64 * proj_beta_w
                    ah = ca - (ca - proj_beta_w)
                    al = proj_beta_w - ah
                    cb = split_64 * lm_scale
                    if math.isfinite(cb):
                        bh = cb - (cb - lm_scale)
                        bl = lm_scale - bh
                        prod_lm = proj_beta_w * lm_scale
                        dek_err = ((ah * bh - prod_lm) + ah * bl + al * bh) + al * bl
                        dek_safe = torch.isfinite(ca) & torch.isfinite(prod_lm) & (prod_lm.abs() >= 1e-290)
                        exact_coinc_betas = bool(
                            ((~has_any_active) | (dek_safe & (prod_lm == lam) & (dek_err == 0.0))).all().item()
                        )
                    else:
                        exact_coinc_betas = False

                cast_coinc_ok = False
                if exact_coinc_betas:
                    cast_coinc_ok = True
                    for r0 in range(0, n_vocab_t, vocab_chunk_rows):
                        r1 = min(n_vocab_t, r0 + vocab_chunk_rows)
                        e_p, l_p = _chunk_emb_lm(r0, r1)
                        ec = e_p.to(dtype=emb_dtype)
                        lc = l_p.to(dtype=emb_dtype)
                        if not (
                            bool(torch.equal(ec, lc))
                            and (not _has_ieee_subnormal_or_nonfinite(ec))
                            and (not _has_ieee_subnormal_or_nonfinite(lc))
                            and bool((ec == 0.0).equal(e_p == 0.0))
                            and bool((lc == 0.0).equal(l_p == 0.0))
                        ):
                            cast_coinc_ok = False
                            break

                if exact_coinc_betas and cast_coinc_ok:
                    dst_emb = student.embed_tokens.weight
                    with torch.no_grad():
                        if native_tied_id:
                            for r0 in range(0, n_vocab_t, vocab_chunk_rows):
                                r1 = min(n_vocab_t, r0 + vocab_chunk_rows)
                                dst_emb[r0:r1].copy_(canonical.embed_tokens[r0:r1].detach().to(device=dst_emb.device, dtype=emb_dtype))
                        else:
                            for r0 in range(0, n_vocab_t, vocab_chunk_rows):
                                r1 = min(n_vocab_t, r0 + vocab_chunk_rows)
                                e_p, _ = _chunk_emb_lm(r0, r1)
                                dst_emb[r0:r1].copy_(e_p.to(device=dst_emb.device, dtype=emb_dtype))
                    _set_norm_unit_identity(student.final_norm, absorbed=absorbed_gains)
                    tied_resolution = "tied_exact_coincident"
                    handled_tied_fast = True
                elif (not absorbed_gains) and getattr(student.final_norm, "weight", None) is not None:
                    if not proj_betas_ok:
                        e_0, l_0 = _chunk_emb_lm(0, min(n_vocab_t, vocab_chunk_rows))
                        diff_0 = float((e_0 - l_0).abs().max().item())
                        raise ValueError(
                            f"Cannot compile exact tied student embeddings: target E_S and W_{{H,S}} cannot be "
                            f"reconciled componentwise by a diagonal final_norm gain (chunk0 residual {diff_0:.3e}); "
                            f"set student_cfg.tie_word_embeddings=False."
                        )
                    if lm_scale == lam:
                        raw_gamma = proj_beta_w
                    else:
                        prod_g = lm_scale * proj_beta_w
                        raw_gamma = torch.where(torch.isfinite(prod_g), prod_g / lam, (lm_scale / lam) * proj_beta_w)
                    gamma_s_c = torch.where(has_any_active, raw_gamma, torch.ones_like(proj_beta_w))
                    _validate_finite(gamma_s_c, "tied final_norm gamma_s")
                    fin_u_off = bool(getattr(student.final_norm, "unit_offset", False))
                    fin_dtype = student.final_norm.weight.dtype
                    u_fin = _dtype_unit_roundoff(fin_dtype)
                    fin_target = (gamma_s_c - 1.0) if fin_u_off else gamma_s_c
                    fin_cast = fin_target.to(dtype=fin_dtype)
                    if _has_ieee_subnormal_or_nonfinite(fin_cast):
                        raise ValueError(
                            "Installed tied final_norm weight contains IEEE subnormal or non-finite values; "
                            "set student_cfg.tie_word_embeddings=False."
                        )
                    fin_w_inst = _to_f64(fin_cast).to(device=work_dev)
                    eff_fin_inst = (1.0 + fin_w_inst) if fin_u_off else fin_w_inst
                    fin_tol = (
                        2.01 * u_fin * torch.maximum(gamma_s_c.abs(), torch.ones_like(gamma_s_c))
                        if fin_u_off
                        else 1.01 * u_fin * gamma_s_c.abs()
                    )
                    fin_cast_ok = (emb_dtype == torch.float64 and fin_dtype == torch.float64) or bool(
                        ((eff_fin_inst - gamma_s_c).abs() <= fin_tol).all().item()
                    )
                    if not fin_cast_ok:
                        raise ValueError(
                            "Installed tied final_norm weight diverges from target gamma_s outside representable "
                            "dtype rounding interval; set student_cfg.tie_word_embeddings=False."
                        )

                    # Transactional chunked preflight on work_dev (0 host RAM, exact B4 rounding verification!)
                    eff_tol_mul = 1.01 * u_emb + (2.01 if fin_u_off else 1.01) * u_fin + 3.0 * u_emb * u_fin
                    for r0 in range(0, n_vocab_t, vocab_chunk_rows):
                        r1 = min(n_vocab_t, r0 + vocab_chunk_rows)
                        e_p, l_p = _chunk_emb_lm(r0, r1)
                        recon_c = e_p * gamma_s_c.unsqueeze(0)
                        pre_ok_c = bool((recon_c == 0.0).equal(l_p == 0.0)) and bool(
                            ((recon_c - l_p).abs() <= 6.5 * u64_t * l_p.abs()).all().item()
                        )
                        if not pre_ok_c:
                            diff_g = float((recon_c - l_p).abs().max().item())
                            raise ValueError(
                                f"Cannot compile exact tied student embeddings: target E_S and W_{{H,S}} cannot be "
                                f"reconciled componentwise by a diagonal final_norm gain (max residual {diff_g:.3e}); "
                                f"set student_cfg.tie_word_embeddings=False."
                            )
                        emb_cast_c = e_p.to(dtype=emb_dtype)
                        if _has_ieee_subnormal_or_nonfinite(emb_cast_c):
                            raise ValueError(
                                "Installed tied embed_tokens weight contains IEEE subnormal or non-finite values; "
                                "set student_cfg.tie_word_embeddings=False."
                            )
                        emb_inst_c = emb_cast_c.to(dtype=torch.float64)
                        eff_head_c = emb_inst_c * eff_fin_inst.unsqueeze(0)
                        no_z_c = bool((emb_inst_c == 0.0).equal(e_p == 0.0)) and bool((eff_head_c == 0.0).equal(l_p == 0.0))
                        if emb_dtype == torch.float64 and fin_dtype == torch.float64:
                            post_ok_c = no_z_c and bool(((eff_head_c - l_p).abs() <= 6.5 * u64_t * l_p.abs()).all().item())
                        else:
                            emb_ok_c = bool(((emb_inst_c - e_p).abs() <= 1.01 * u_emb * e_p.abs()).all().item())
                            eff_ok_c = bool(((eff_head_c - l_p).abs() <= eff_tol_mul * l_p.abs()).all().item())
                            post_ok_c = no_z_c and emb_ok_c and eff_ok_c
                        if not post_ok_c:
                            raise ValueError(
                                "Installed tied effective head (embed_tokens * final_norm) diverges componentwise "
                                "from target W_{H,S} outside representable dtype rounding interval; "
                                "set student_cfg.tie_word_embeddings=False."
                            )

                    # Commit chunk-by-chunk directly into student.embed_tokens.weight & student.final_norm.weight!
                    dst_emb = student.embed_tokens.weight
                    with torch.no_grad():
                        if native_tied_id:
                            for r0 in range(0, n_vocab_t, vocab_chunk_rows):
                                r1 = min(n_vocab_t, r0 + vocab_chunk_rows)
                                dst_emb[r0:r1].copy_(canonical.embed_tokens[r0:r1].detach().to(device=dst_emb.device, dtype=emb_dtype))
                        else:
                            for r0 in range(0, n_vocab_t, vocab_chunk_rows):
                                r1 = min(n_vocab_t, r0 + vocab_chunk_rows)
                                e_p, _ = _chunk_emb_lm(r0, r1)
                                dst_emb[r0:r1].copy_(e_p.to(device=dst_emb.device, dtype=emb_dtype))
                    _checked_copy_(student.final_norm.weight, fin_target, "final_norm.weight (tied)")
                    tied_resolution = "tied_exact_via_final_norm_gain"
                    handled_tied_fast = True
                else:
                    e_0, l_0 = _chunk_emb_lm(0, min(n_vocab_t, vocab_chunk_rows))
                    diff_direct = float((e_0 - l_0).abs().max().item())
                    raise ValueError(
                        f"Cannot compile exact tied student embeddings when E_S != W_{{H,S}} componentwise "
                        f"(max diff {diff_direct:.3e}) and student final_norm has no free gain "
                        f"(absorbed_rms_gains={absorbed_gains}); set student_cfg.tie_word_embeddings=False "
                        f"or absorbed_rms_gains=False."
                    )

        if not handled_tied_fast:
            uq_cpu = uq_w64.cpu() if work_dev.type == "cuda" else uq_w64
            emb_t64 = _to_f64(canonical.embed_tokens).cpu()
            lm_raw64 = _to_f64(canonical.lm_head).cpu()
            fin_gain64 = _to_f64(canonical.final_norm_gain).cpu()
            emb_s = lam * (emb_t64 @ uq_cpu)
            lm_abs = lm_raw64 * fin_gain64.unsqueeze(0)
            lm_s = lm_scale * (lm_abs @ uq_cpu)

            # Scalable exact per-column proportionality verification (O(V * d_T) for small synthetic vocabs):
            # Proves proportionality strictly on UNROUNDED (lm_raw64, emb_t64, fin_gain64) in exact rational Q via
            # bit-exact equality or Dekker TwoProd (NEVER using rounded lm_abs as an independent proof, Tier 0(a)!),
            # then certifies per-column proportionality of (E_S, W_{H,S}) through exact support S_c = {k : U[k, c] != 0}!
            fin_gain_list = fin_gain64.tolist()
            zero_emb_cols = (emb_t64 == 0.0).all(dim=0).tolist()
            zero_raw_lm_cols = (lm_raw64 == 0.0).all(dim=0).tolist()
            zero_lm_cols = [(float(fin_gain_list[k_c]) == 0.0) or zero_raw_lm_cols[k_c] for k_c in range(d_t)]
            both_zero = all(zero_emb_cols) and all(zero_lm_cols)

            def _dekker_exact_scale(src_m: torch.Tensor, dst_m: torch.Tensor, sc_f: float) -> bool:
                if (
                    (not math.isfinite(sc_f))
                    or (not (1.0e-100 <= abs(sc_f) <= 1.0e100))
                    or _outside_safe_normal_envelope(src_m, lo=1.0e-100, hi=1.0e100)
                ):
                    return False
                c_sp_b4 = 134217729.0
                tx_b4 = c_sp_b4 * src_m
                hx_b4 = tx_b4 - (tx_b4 - src_m)
                lx_b4 = src_m - hx_b4
                tc_b4 = c_sp_b4 * sc_f
                hc_b4 = tc_b4 - (tc_b4 - sc_f)
                lc_b4 = sc_f - hc_b4
                p_b4 = src_m * sc_f
                rem_b4 = (((hx_b4 * hc_b4 - p_b4) + hx_b4 * lc_b4) + lx_b4 * hc_b4) + lx_b4 * lc_b4
                return bool(torch.equal(p_b4, dst_m)) and bool((rem_b4 == 0.0).all().item())

            def _exact_col_ratio(src_col: torch.Tensor, dst_col: torch.Tensor) -> Optional[Fraction]:
                nz_c = torch.nonzero(src_col != 0.0, as_tuple=False)
                if nz_c.numel() == 0:
                    return Fraction(0) if bool((dst_col == 0.0).all().item()) else None
                r0_c = int(nz_c[0, 0].item())
                s0_v = float(src_col[r0_c].item())
                d0_v = float(dst_col[r0_c].item())
                if d0_v == 0.0:
                    return Fraction(0) if bool((dst_col == 0.0).all().item()) else None
                cand_fr = Fraction(d0_v) / Fraction(s0_v)
                cand_f = float(cand_fr)
                if math.isfinite(cand_f) and Fraction(cand_f) == cand_fr and _dekker_exact_scale(src_col, dst_col, cand_f):
                    return cand_fr
                inv_fr = Fraction(s0_v) / Fraction(d0_v)
                inv_f = float(inv_fr)
                if math.isfinite(inv_f) and Fraction(inv_f) == inv_fr and _dekker_exact_scale(dst_col, src_col, inv_f):
                    return cand_fr
                return None

            # col_beta_exact[k]: "zero" if both E[:, k]==0 and (lm_raw[:, k]==0 or gain[k]==0), Fraction beta_k if exact, else None
            col_beta_exact: List[Union[None, str, Fraction]] = [None] * d_t
            if not both_zero:
                eq_raw_cols = (lm_raw64 == emb_t64).all(dim=0).tolist()
                for k_c in range(d_t):
                    if zero_emb_cols[k_c] and zero_lm_cols[k_c]:
                        col_beta_exact[k_c] = "zero"
                    elif zero_emb_cols[k_c]:
                        col_beta_exact[k_c] = None
                    elif zero_lm_cols[k_c]:
                        col_beta_exact[k_c] = Fraction(0)
                    elif eq_raw_cols[k_c]:
                        col_beta_exact[k_c] = Fraction(float(fin_gain_list[k_c]))
                    else:
                        r_raw = _exact_col_ratio(emb_t64[:, k_c], lm_raw64[:, k_c])
                        col_beta_exact[k_c] = (
                            None if r_raw is None else (r_raw * Fraction(float(fin_gain_list[k_c])))
                        )

            # Derive exact projected column ratios beta_c across U's support S_c = {k : U[k, c] != 0}
            proj_col_betas: Optional[List[Union[str, Fraction]]] = [] if not both_zero else ["zero"] * d_s
            if not both_zero:
                assert proj_col_betas is not None
                uq_nz = uq_cpu != 0.0
                for c_s in range(d_s):
                    supp_k = torch.nonzero(uq_nz[:, c_s], as_tuple=False).reshape(-1).tolist()
                    common_b_s: Union[None, str, Fraction] = "zero"
                    col_ok = True
                    for k_c in supp_k:
                        bk = col_beta_exact[k_c]
                        if bk is None:
                            col_ok = False
                            break
                        if bk == "zero":
                            continue
                        if common_b_s == "zero":
                            common_b_s = bk
                        elif common_b_s != bk:
                            col_ok = False
                            break
                    if not col_ok:
                        proj_col_betas = None
                        break
                    assert common_b_s is not None
                    proj_col_betas.append(common_b_s)

            # Independently cast intended embedding and head tensors to deployment dtype (ZERO rounded-product bypass, B4!)
            emb_cast_chk = emb_s.to(dtype=emb_dtype)
            lm_cast_chk = lm_s.to(dtype=emb_dtype)
            cast_exact_coinc = (
                bool(torch.equal(emb_cast_chk, lm_cast_chk))
                and (not _has_ieee_subnormal_or_nonfinite(emb_cast_chk))
                and (not _has_ieee_subnormal_or_nonfinite(lm_cast_chk))
                and bool((emb_cast_chk == 0.0).equal(emb_s == 0.0))
                and bool((lm_cast_chk == 0.0).equal(lm_s == 0.0))
            )
            if cast_exact_coinc:
                if both_zero or (
                    proj_col_betas is not None
                    and all(
                        (b_c == "zero") or (Fraction(lm_scale) * b_c == Fraction(lam))
                        for b_c in proj_col_betas
                    )
                ):
                    proj_exact_coinc = True
                elif emb_t64.shape[0] * d_t * d_s <= 65_536:
                    # Exact Fraction projection equality on UNROUNDED (emb_t64, lm_raw64, fin_gain64) across ALL dtypes!
                    uq_list = [[Fraction(float(uq_cpu[r, c].item())) for c in range(d_s)] for r in range(d_t)]
                    fin_gain_fr = [Fraction(float(fin_gain_list[k])) for k in range(d_t)]
                    lam_fr = Fraction(lam)
                    lm_sc_fr = Fraction(lm_scale)
                    proj_exact_coinc = True
                    for r_v in range(emb_t64.shape[0]):
                        d_row = [
                            lam_fr * Fraction(float(emb_t64[r_v, k].item()))
                            - lm_sc_fr * Fraction(float(lm_raw64[r_v, k].item())) * fin_gain_fr[k]
                            for k in range(d_t)
                        ]
                        if not any(d_row):
                            continue
                        for c_s in range(d_s):
                            if sum((d_row[k] * uq_list[k][c_s] for k in range(d_t)), Fraction(0)) != 0:
                                proj_exact_coinc = False
                                break
                        if not proj_exact_coinc:
                            break
                else:
                    # Above Fraction cutoff without exact per-column pre-projection identity: NEVER accept rounded equality!
                    proj_exact_coinc = False
            else:
                proj_exact_coinc = False

            if cast_exact_coinc and proj_exact_coinc:
                _checked_copy_(student.embed_tokens.weight, emb_s, "embed_tokens.weight (tied)")
                _set_norm_unit_identity(student.final_norm, absorbed=absorbed_gains)
                tied_resolution = "tied_exact_coincident"
            elif (not absorbed_gains) and getattr(student.final_norm, "weight", None) is not None:
                # Solve scale-safe exact diagonal final_norm gain: E_S @ diag(gamma_S) == W_{H,S}
                if proj_col_betas is not None and not both_zero:
                    lam_fr_g = Fraction(lam)
                    lm_sc_fr_g = Fraction(lm_scale)
                    gamma_s = torch.tensor(
                        [
                            1.0 if b_c == "zero" else float(lm_sc_fr_g * b_c / lam_fr_g)
                            for b_c in proj_col_betas
                        ],
                        dtype=torch.float64,
                    )
                else:
                    col_max = emb_s.abs().amax(dim=0)
                    pos_col = col_max > 0.0
                    safe_col = torch.where(pos_col, col_max, torch.ones_like(col_max))
                    emb_sc = emb_s / safe_col.unsqueeze(0)
                    denom_sc = (emb_sc * emb_sc).sum(dim=0)
                    safe_den = torch.where(pos_col & (denom_sc > 0.0), denom_sc, torch.ones_like(denom_sc))
                    gamma_s = torch.where(
                        pos_col & (denom_sc > 0.0),
                        ((emb_sc * lm_s).sum(dim=0) / safe_den) / safe_col,
                        torch.ones_like(denom_sc),
                    )
                _validate_finite(gamma_s, "tied final_norm gamma_s")
                recon_head = emb_s * gamma_s.unsqueeze(0)
                # Fail closed on exact proportionality across ALL dtypes (exact per-column check lifts 65,536 cutoff safely!)
                frac_prop_verified = both_zero or (proj_col_betas is not None)
                pre_zero_match = bool((recon_head == 0.0).equal(lm_s == 0.0))
                pre_tol_mul = 2.5 if frac_prop_verified else 1.5
                pre_exact_ok = pre_zero_match and bool(((recon_head - lm_s).abs() <= pre_tol_mul * u64_t * lm_s.abs()).all().item())
                if pre_exact_ok and (not frac_prop_verified):
                    if emb_t64.shape[0] * d_t * d_s <= 65_536:
                        uq_list = [[Fraction(float(uq_cpu[r, c].item())) for c in range(d_s)] for r in range(d_t)]
                        fin_gain_fr = [Fraction(float(fin_gain_list[k])) for k in range(d_t)]
                        lam_fr = Fraction(lam)
                        lm_sc_fr = Fraction(lm_scale)
                        e_mat_fr: List[List[Fraction]] = []
                        w_mat_fr: List[List[Fraction]] = []
                        for r_v in range(emb_t64.shape[0]):
                            e_row = [Fraction(float(emb_t64[r_v, k].item())) for k in range(d_t)]
                            w_row = [Fraction(float(lm_raw64[r_v, k].item())) * fin_gain_fr[k] for k in range(d_t)]
                            e_mat_fr.append([lam_fr * sum((e_row[k] * uq_list[k][c_s] for k in range(d_t)), Fraction(0)) for c_s in range(d_s)])
                            w_mat_fr.append([lm_sc_fr * sum((w_row[k] * uq_list[k][c_s] for k in range(d_t)), Fraction(0)) for c_s in range(d_s)])
                        # Exact column-wise proportionality: for every col c, e[r, c] * w_ref == w[r, c] * e_ref identically!
                        for c_s in range(d_s):
                            ref_pair: Optional[Tuple[Fraction, Fraction]] = None
                            for r_v in range(emb_t64.shape[0]):
                                ev_f = e_mat_fr[r_v][c_s]
                                wv_f = w_mat_fr[r_v][c_s]
                                if ev_f == 0:
                                    if wv_f != 0:
                                        pre_exact_ok = False
                                        break
                                else:
                                    if ref_pair is None:
                                        ref_pair = (ev_f, wv_f)
                                    else:
                                        if ev_f * ref_pair[1] != wv_f * ref_pair[0]:
                                            pre_exact_ok = False
                                            break
                            if not pre_exact_ok:
                                break
                        if pre_exact_ok:
                            frac_prop_verified = True
                    else:
                        # Above Fraction cutoff without exact per-column pre-projection proportionality: NEVER accept rounded equality!
                        pre_exact_ok = False
                if pre_exact_ok:
                    _checked_copy_(student.embed_tokens.weight, emb_s, "embed_tokens.weight (tied)")
                    fin_u_off = bool(getattr(student.final_norm, "unit_offset", False))
                    fin_target = (gamma_s - 1.0) if fin_u_off else gamma_s
                    _checked_copy_(student.final_norm.weight, fin_target, "final_norm.weight (tied)")
                    if (
                        _has_ieee_subnormal_or_nonfinite(student.embed_tokens.weight)
                        or _has_ieee_subnormal_or_nonfinite(student.final_norm.weight)
                    ):
                        raise ValueError(
                            "Installed tied embed_tokens or final_norm weights contain IEEE subnormal or "
                            "non-finite values; set student_cfg.tie_word_embeddings=False."
                        )
                    # Rigorously verify installed effective head against exact per-coordinate representable intervals (B4!)
                    emb_inst = _to_f64(student.embed_tokens.weight).cpu()
                    fin_w_inst = _to_f64(student.final_norm.weight).cpu()
                    eff_fin_inst = (1.0 + fin_w_inst) if fin_u_off else fin_w_inst
                    eff_head_inst = emb_inst * eff_fin_inst.unsqueeze(0)
                    fin_dtype = student.final_norm.weight.dtype
                    u_fin = _dtype_unit_roundoff(fin_dtype)
                    no_zero_loss = bool((emb_inst == 0.0).equal(emb_s == 0.0)) and bool((eff_head_inst == 0.0).equal(lm_s == 0.0))
                    if emb_dtype == torch.float64 and fin_dtype == torch.float64:
                        if frac_prop_verified:
                            post_ok = no_zero_loss and bool(((eff_head_inst - lm_s).abs() <= 2.5 * u64_t * lm_s.abs()).all().item())
                        else:
                            post_ok = no_zero_loss and bool(torch.equal(eff_head_inst, lm_s))
                    else:
                        emb_cast_ok = bool(((emb_inst - emb_s).abs() <= 1.01 * u_emb * emb_s.abs()).all().item())
                        fin_tol = (
                            2.01 * u_fin * torch.maximum(gamma_s.abs(), torch.ones_like(gamma_s))
                            if fin_u_off
                            else 1.01 * u_fin * gamma_s.abs()
                        )
                        fin_cast_ok = bool(((eff_fin_inst - gamma_s).abs() <= fin_tol).all().item())
                        eff_tol = (1.01 * u_emb + (2.01 if fin_u_off else 1.01) * u_fin + 3.0 * u_emb * u_fin) * lm_s.abs()
                        eff_ok = bool(((eff_head_inst - lm_s).abs() <= eff_tol).all().item())
                        post_ok = no_zero_loss and emb_cast_ok and fin_cast_ok and eff_ok
                    if not post_ok:
                        raise ValueError(
                            "Installed tied effective head (embed_tokens * final_norm) diverges componentwise "
                            "from target W_{H,S} outside representable dtype rounding interval; "
                            "set student_cfg.tie_word_embeddings=False."
                        )
                    tied_resolution = "tied_exact_via_final_norm_gain"
                else:
                    diff_gain = float((recon_head - lm_s).abs().max().item())
                    raise ValueError(
                        f"Cannot compile exact tied student embeddings: target E_S and W_{{H,S}} cannot be "
                        f"reconciled componentwise by a diagonal final_norm gain (max residual {diff_gain:.3e}); "
                        f"set student_cfg.tie_word_embeddings=False."
                    )
            else:
                diff_direct = float((emb_s - lm_s).abs().max().item())
                raise ValueError(
                    f"Cannot compile exact tied student embeddings when E_S != W_{{H,S}} componentwise "
                    f"(max diff {diff_direct:.3e}) and student final_norm has no free gain "
                    f"(absorbed_rms_gains={absorbed_gains}); set student_cfg.tie_word_embeddings=False "
                    f"or absorbed_rms_gains=False."
                )
    if student.lm_head.bias is not None:
        with torch.no_grad():
            student.lm_head.bias.zero_()

    # Step 5: Transplant every macro-block (3x DeltaNet + 1x Anchor-Paged Attn + SwiGLU FFNs)
    clos_op_errs: List[float] = []
    swiglu_merge_certs: List[float] = []
    swiglu_truncation_certs: List[float] = []
    swiglu_sign_conflicts: List[int] = []
    delta_proj_defects: List[float] = []
    deployed_gauge_modules: Dict[Any, nn.Module] = {}

    use_weighted_clos = (mode == "s2_atg_full") and (sketch is not None)
    use_swiglu_merge = (mode == "s2_atg_full") and t_cfg.use_gauge_invariant_swiglu_merge

    for m_idx in range(n_macros):
        mb_w = canonical.macro_blocks[m_idx]
        mb_s = student.macro_blocks[m_idx]
        m_sk = sketch.macro_sketches[m_idx] if sketch is not None else None

        g_down_uq = None
        if use_clos and use_weighted_clos and m_sk is not None and t_cfg.use_downstream_metric:
            g_down_uq = _make_downstream_g_sqrt(m_sk.g_downstream, uq_w64)

        # --- 5a. Three independent DeltaNet banks ---
        for d_idx in range(n_deltas):
            dw = mb_w.deltas[d_idx]
            ds_mod = mb_s.deltas[d_idx]
            ds_mix = getattr(ds_mod, "mixer", ds_mod)
            d_sk = m_sk.delta_sketches[d_idx] if m_sk is not None else None

            _set_norm_unit_identity(ds_mod.input_norm, absorbed=absorbed_gains)
            _set_norm_unit_identity(ds_mod.post_attn_norm, absorbed=absorbed_gains)

            k_fr = k_frames_all[m_idx][d_idx]  # [n_k_h, d_k_t, r_k]
            v_fr = v_frames_all[m_idx][d_idx]  # [n_v_h, d_v_t, r_v]
            rk = k_fr.shape[2]
            rv = v_fr.shape[2]
            proj_dev = work_dev if work_dev.type == "cuda" else torch.device("cpu")
            uq_p = uq_w64
            k_fr_p = k_fr.to(device=proj_dev) if k_fr.device != proj_dev else k_fr
            v_fr_p = v_fr.to(device=proj_dev) if v_fr.device != proj_dev else v_fr

            # Record recurrence-effective key-space projection defect energy (Lean delta_state_projection_defect)
            if d_sk is not None:
                def_e = 0.0
                eye_dk = torch.eye(d_k_t, dtype=torch.float64, device=proj_dev)
                sig_k_p = _to_f64(d_sk.sigma_k).to(device=proj_dev)
                for h in range(n_k_h):
                    p_perp = eye_dk - k_fr_p[h] @ k_fr_p[h].transpose(0, 1)
                    tr_h = float(torch.trace(p_perp @ sig_k_p[h] @ p_perp).item())
                    if not math.isfinite(tr_h):
                        raise ValueError(
                            f"Non-finite Delta key projection defect at macro[{m_idx}].delta[{d_idx}].head[{h}]"
                        )
                    def_e += tr_h
                if not math.isfinite(def_e):
                    raise ValueError(f"Non-finite Delta key projection defect at macro[{m_idx}].delta[{d_idx}]")
                delta_proj_defects.append(math.sqrt(max(0.0, def_e)))

            g_in = _to_f64(dw.input_norm_gain).to(device=proj_dev)
            alpha_d_in = _off_subspace_rms_scale(None if d_sk is None else d_sk.sigma_h_in)
            in_proj_scale = scale_in * alpha_d_in

            w_qkv_t = _to_f64(dw.in_proj_qkv).to(device=proj_dev) * g_in.unsqueeze(0)
            q_end = n_k_h * d_k_t
            k_end = 2 * n_k_h * d_k_t
            wq_t = w_qkv_t[:q_end].reshape(n_k_h, d_k_t, d_t)
            wk_t = w_qkv_t[q_end:k_end].reshape(n_k_h, d_k_t, d_t)
            wv_t = w_qkv_t[k_end:].reshape(n_v_h, d_v_t, d_t)

            wq_s = (
                in_proj_scale
                * torch.einsum("hir,hid,ds->hrs", k_fr_p, wq_t, uq_p).reshape(n_k_h * rk, d_s)
            )
            wk_s = (
                in_proj_scale
                * torch.einsum("hir,hid,ds->hrs", k_fr_p, wk_t, uq_p).reshape(n_k_h * rk, d_s)
            )
            wv_s = (
                in_proj_scale
                * torch.einsum("hir,hid,ds->hrs", v_fr_p, wv_t, uq_p).reshape(n_v_h * rv, d_s)
            )
            w_qkv_s = torch.cat([wq_s, wk_s, wv_s], dim=0)

            s_x_uq = None
            if use_clos and use_weighted_clos and d_sk is not None:
                sig_d_w = _to_f64(d_sk.sigma_x).to(device=proj_dev)
                s_x_uq, _, _, _ = _spd_sqrt_and_inv_sqrt(
                    uq_p.transpose(0, 1) @ sig_d_w @ uq_p, ridge=ridge_cfg, dtype=torch.float64
                )

            c_err = _set_linear_or_clos3(
                ds_mix.in_proj_qkv,
                w_qkv_s,
                s_right=s_x_uq,
                max_norm=t_cfg.clos_max_norm,
                n_als_iters=t_cfg.clos_als_iters,
                ridge=clos_ls_ridge,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
                name=f"macro[{m_idx}].delta[{d_idx}].in_proj_qkv",
            )
            clos_op_errs.append(c_err["op_err"])

            wz_t = (_to_f64(dw.in_proj_z).to(device=proj_dev) * g_in.unsqueeze(0)).reshape(n_v_h, d_v_t, d_t)
            wz_s = (
                in_proj_scale
                * torch.einsum("hir,hid,ds->hrs", v_fr_p, wz_t, uq_p).reshape(n_v_h * rv, d_s)
            )
            _set_linear_or_clos3(
                ds_mix.in_proj_z,
                wz_s,
                s_right=s_x_uq,
                max_norm=t_cfg.clos_max_norm,
                n_als_iters=t_cfg.clos_als_iters,
                ridge=clos_ls_ridge,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
                name=f"macro[{m_idx}].delta[{d_idx}].in_proj_z",
            )

            wa_s = in_proj_scale * ((_to_f64(dw.in_proj_a).to(device=proj_dev) * g_in.unsqueeze(0)) @ uq_p)
            wb_s = in_proj_scale * ((_to_f64(dw.in_proj_b).to(device=proj_dev) * g_in.unsqueeze(0)) @ uq_p)
            _set_linear_or_clos3(
                ds_mix.in_proj_a,
                wa_s,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
                name=f"macro[{m_idx}].delta[{d_idx}].in_proj_a",
            )
            _set_linear_or_clos3(
                ds_mix.in_proj_b,
                wb_s,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
                name=f"macro[{m_idx}].delta[{d_idx}].in_proj_b",
            )

            if hasattr(ds_mix, "A_log") and dw.A_log is not None:
                _checked_copy_(ds_mix.A_log, dw.A_log, f"macro[{m_idx}].delta[{d_idx}].A_log")
            if hasattr(ds_mix, "dt_bias") and dw.dt_bias is not None:
                _checked_copy_(ds_mix.dt_bias, dw.dt_bias, f"macro[{m_idx}].delta[{d_idx}].dt_bias")

            # Exact conj3 SiLU depthwise causal conv transplant (Lean segConjConv4_silu_exact)
            conv_s, conv_b_s = _project_conv1d_weight_through_frames(
                dw.conv1d_weight.to(device=proj_dev),
                k_fr_p,
                v_fr_p,
                d_k_t=d_k_t,
                d_v_t=d_v_t,
                conv_bias=None if getattr(dw, "conv1d_bias", None) is None else dw.conv1d_bias.to(device=proj_dev),
                allow_linear_approx=False,
            )
            conv_mod = getattr(ds_mix, "conv", None) or getattr(ds_mix, "conv1d", None)
            if conv_mod is not None and hasattr(conv_mod, "load_from_silu_conv1d"):
                conv_mod.load_from_silu_conv1d(conv_s, bias=conv_b_s)
                # Exact B6.3 head-width RMSNorm & query-temperature pre-norm compensation!
                # In SegConjConv4SiLU with m2=1, m3=0: y = 2 * conv(w_a, x) * sigmoid(2 * conv(w_b, x)).
                # Scaling ONLY w_a / b_a on V channels by alpha_v = sqrt((r_k * r_v * eps_s) / (d_k_t * d_v_t * eps_t))
                # scales v_S = alpha_v * SiLU(conv_T(x)) identically (ZERO nonlinear SiLU distortion!),
                # so delta_out_S = alpha_v * sqrt(d_k_t / r_k) * U_v^T delta_out_T = lam_v * U_v^T delta_out_T,
                # preserving RMSNormGated(delta_out_S, eps_s) == sqrt(r_v / d_v_t) * U_v^T RMSNormGated(delta_out_T, eps_t)
                # EXACTLY at finite eps for ALL (r_k, r_v) and surviving state_dict() save/load!
                alpha_v = math.sqrt((float(rk) * float(rv) * eps_s) / (float(d_k_t) * float(d_v_t) * eps_t))
                if abs(alpha_v - 1.0) > 1e-15 and hasattr(conv_mod, "w_a"):
                    v_off = 2 * n_k_h * rk
                    wa_scaled = _to_f64(conv_mod.w_a).to(device=proj_dev)
                    wa_scaled[v_off:] = wa_scaled[v_off:] * alpha_v
                    _checked_copy_(conv_mod.w_a, wa_scaled, f"macro[{m_idx}].delta[{d_idx}].conv.w_a")
                    if hasattr(conv_mod, "b_a") and conv_mod.b_a is not None:
                        ba_scaled = _to_f64(conv_mod.b_a).to(device=proj_dev)
                        ba_scaled[v_off:] = ba_scaled[v_off:] * alpha_v
                        _checked_copy_(conv_mod.b_a, ba_scaled, f"macro[{m_idx}].delta[{d_idx}].conv.b_a")

            # Per-head Delta output RMSNorm gain + retained-width scaling sqrt(d_v_t / r_v)
            head_rms_scale = math.sqrt(float(d_v_t) / float(rv))
            nw_t = _to_f64(dw.norm_weight).to(device=proj_dev)
            if nw_t.numel() == d_v_t:
                nw_per_head = nw_t.unsqueeze(0).expand(n_v_h, d_v_t)
            else:
                nw_per_head = nw_t.reshape(n_v_h, d_v_t)
            if hasattr(ds_mix, "norm") and hasattr(ds_mix.norm, "weight") and ds_mix.norm.weight is not None:
                _set_norm_unit_identity(ds_mix.norm, absorbed=True)
            elif hasattr(ds_mix, "o_norm") and hasattr(ds_mix.o_norm, "weight") and ds_mix.o_norm.weight is not None:
                _set_norm_unit_identity(ds_mix.o_norm, absorbed=True)

            w_o_t = _to_f64(dw.out_proj).to(device=proj_dev).reshape(d_t, n_v_h, d_v_t)
            w_o_eff = w_o_t * nw_per_head.unsqueeze(0)
            w_o_s = (
                lam
                * head_rms_scale
                * torch.einsum("ds,dhv,hvr->shr", uq_p, w_o_eff, v_fr_p).reshape(d_s, n_v_h * rv)
            )
            op_key_do = ("delta_out", m_idx, d_idx)
            c_err = _set_linear_or_clos3(
                ds_mix.out_proj,
                w_o_s,
                g_left=g_down_uq,
                max_norm=t_cfg.clos_max_norm,
                n_als_iters=t_cfg.clos_als_iters,
                ridge=clos_ls_ridge,
                precomputed_factors=precomputed_clos_factors.get(op_key_do),
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
                name=f"macro[{m_idx}].delta[{d_idx}].out_proj",
            )
            clos_op_errs.append(c_err["op_err"])
            if op_key_do in precomputed_clos_factors:
                deployed_gauge_modules[op_key_do] = ds_mix.out_proj

            # Post-Delta SwiGLU FFN transplant
            alpha_d_mid = _off_subspace_rms_scale(None if d_sk is None else d_sk.sigma_h_mid)
            _transplant_swiglu_mlp(
                ds_mod.mlp,
                dw.gate_proj,
                dw.up_proj,
                dw.down_proj,
                dw.post_attn_norm_gain,
                uq=uq_w64,
                scale_in=scale_in * alpha_d_mid,
                lam=lam,
                target_ffn=int(student_cfg.ffn_size),
                sigma_x=None if d_sk is None else d_sk.ffn_sigma_x,
                g_down=None if m_sk is None else m_sk.g_downstream,
                use_gauge_merge=use_swiglu_merge,
                use_weighted_clos=use_weighted_clos,
                clos_max_norm=t_cfg.clos_max_norm,
                clos_als_iters=t_cfg.clos_als_iters,
                ridge=ridge_cfg,
                clos_ls_ridge=clos_ls_ridge,
                clos_op_errs=clos_op_errs,
                merge_certs=swiglu_merge_certs,
                truncation_certs=swiglu_truncation_certs,
                sign_conflict_counts=swiglu_sign_conflicts,
                precomputed_map=precomputed_clos_factors,
                op_key_prefix=("mlp", m_idx, f"d{d_idx}"),
                deployed_gauge_modules=deployed_gauge_modules,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
                gpu_fast_compile=use_gpu_fast,
                name=f"macro[{m_idx}].delta[{d_idx}].mlp",
            )

        # --- 5b. Macro-block Gated Full Attention -> Positive-Null Anchor Paged Attention ---
        aw = mb_w.attn
        as_mod = mb_s.attn
        as_mix = getattr(as_mod, "mixer", as_mod)
        a_sk = m_sk.attn_sketch if m_sk is not None else None

        _set_norm_unit_identity(as_mod.input_norm, absorbed=absorbed_gains)
        _set_norm_unit_identity(as_mod.post_attn_norm, absorbed=absorbed_gains)

        proj_dev_a = work_dev if work_dev.type == "cuda" else torch.device("cpu")
        uq_pa = uq_w64
        g_in_a = _to_f64(aw.input_norm_gain).to(device=proj_dev_a)
        alpha_a_in = _off_subspace_rms_scale(None if a_sk is None else a_sk.sigma_h_in)
        attn_in_scale = scale_in * alpha_a_in
        s_ax_uq = None
        if use_clos and use_weighted_clos and a_sk is not None:
            sig_a_w = _to_f64(a_sk.sigma_x).to(device=proj_dev_a)
            s_ax_uq, _, _, _ = _spd_sqrt_and_inv_sqrt(
                uq_pa.transpose(0, 1) @ sig_a_w @ uq_pa, ridge=ridge_cfg, dtype=torch.float64
            )

        idx_h = attn_head_idx_all[m_idx]
        # Exact head-width QK-Norm & attention temperature transport (B7!):
        #   lam_h = sqrt((s_head_dim * eps_s) / (t_head_dim * eps_t)) scales Q-half & K (NOT sigmoid gate!)
        #   gain_h = (t_head_dim / s_head_dim)^{1/4} scales q_norm_gain & k_norm_gain so
        #   <q_S, k_S> / sqrt(s_head_dim) == <q_T[idx], k_T[idx]> / sqrt(t_head_dim) identically at finite eps!
        lam_h = math.sqrt((float(s_head_dim) * eps_s) / (float(t_head_dim) * eps_t))
        qk_gain_scale = (float(t_head_dim) / float(s_head_dim)) ** 0.25

        qg_t = (_to_f64(aw.q_proj).to(device=proj_dev_a) * g_in_a.unsqueeze(0)).reshape(n_q_h, 2, t_head_dim, d_t)
        qg_sel = qg_t[:, :, idx_h, :].clone()
        qg_sel[:, 0, :, :] = qg_sel[:, 0, :, :] * lam_h  # scale Q only; preserve sigmoid gate!
        wq_a_s = attn_in_scale * (qg_sel.reshape(2 * n_q_h * s_head_dim, d_t) @ uq_pa)

        k_t = (_to_f64(aw.k_proj).to(device=proj_dev_a) * g_in_a.unsqueeze(0)).reshape(n_kv_h, t_head_dim, d_t)
        wk_a_s = (attn_in_scale * lam_h) * (k_t[:, idx_h, :].reshape(n_kv_h * s_head_dim, d_t) @ uq_pa)

        v_t = (_to_f64(aw.v_proj).to(device=proj_dev_a) * g_in_a.unsqueeze(0)).reshape(n_kv_h, t_head_dim, d_t)
        wv_a_s = attn_in_scale * (v_t[:, idx_h, :].reshape(n_kv_h * s_head_dim, d_t) @ uq_pa)

        o_t = _to_f64(aw.o_proj).to(device=proj_dev_a).reshape(d_t, n_q_h, t_head_dim)[:, :, idx_h].reshape(d_t, n_q_h * s_head_dim)
        wo_a_s = lam * (uq_pa.transpose(0, 1) @ o_t)

        op_key_ao = ("attn_out", m_idx)
        for mod_p, tgt_p, gl_p, sr_p, p_fac, p_nm in (
            (as_mix.q_proj, wq_a_s, None, s_ax_uq, None, f"macro[{m_idx}].attn.q_proj"),
            (as_mix.k_proj, wk_a_s, None, s_ax_uq, None, f"macro[{m_idx}].attn.k_proj"),
            (as_mix.v_proj, wv_a_s, None, s_ax_uq, None, f"macro[{m_idx}].attn.v_proj"),
            (as_mix.o_proj, wo_a_s, g_down_uq, None, precomputed_clos_factors.get(op_key_ao), f"macro[{m_idx}].attn.o_proj"),
        ):
            c_err = _set_linear_or_clos3(
                mod_p,
                tgt_p,
                g_left=gl_p,
                s_right=sr_p,
                max_norm=t_cfg.clos_max_norm,
                n_als_iters=t_cfg.clos_als_iters,
                ridge=clos_ls_ridge,
                precomputed_factors=p_fac,
                compute_device=work_dev,
                solver_dtype=work_dt,
                use_megakernel=use_mk,
                name=p_nm,
            )
            clos_op_errs.append(c_err["op_err"])
        if op_key_ao in precomputed_clos_factors:
            deployed_gauge_modules[op_key_ao] = as_mix.o_proj

        # Copy & scale selected QK-Norm effective gains (with exact shape & finiteness validation!)
        for attr_s, gain_t in (("q_norm", aw.q_norm_gain), ("k_norm", aw.k_norm_gain)):
            nm = getattr(as_mix, attr_s, None)
            if nm is not None and hasattr(nm, "weight") and nm.weight is not None and gain_t is not None:
                g_eff = _to_f64(gain_t).to(device=proj_dev_a)[idx_h] * qk_gain_scale
                if bool(getattr(nm, "unit_offset", False)):
                    g_eff = g_eff - 1.0
                _checked_copy_(nm.weight, g_eff, f"macro[{m_idx}].attn.{attr_s}.weight")

        # Post-Attention SwiGLU FFN transplant
        alpha_a_mid = _off_subspace_rms_scale(None if a_sk is None else a_sk.sigma_h_mid)
        _transplant_swiglu_mlp(
            as_mod.mlp,
            aw.gate_proj,
            aw.up_proj,
            aw.down_proj,
            aw.post_attn_norm_gain,
            uq=uq_w64,
            scale_in=scale_in * alpha_a_mid,
            lam=lam,
            target_ffn=int(student_cfg.ffn_size),
            sigma_x=None if a_sk is None else a_sk.ffn_sigma_x,
            g_down=None if m_sk is None else m_sk.g_downstream,
            use_gauge_merge=use_swiglu_merge,
            use_weighted_clos=use_weighted_clos,
            clos_max_norm=t_cfg.clos_max_norm,
            clos_als_iters=t_cfg.clos_als_iters,
            ridge=ridge_cfg,
            clos_ls_ridge=clos_ls_ridge,
            clos_op_errs=clos_op_errs,
            merge_certs=swiglu_merge_certs,
            truncation_certs=swiglu_truncation_certs,
            sign_conflict_counts=swiglu_sign_conflicts,
            precomputed_map=precomputed_clos_factors,
            op_key_prefix=("mlp", m_idx, "attn"),
            deployed_gauge_modules=deployed_gauge_modules,
            compute_device=work_dev,
            solver_dtype=work_dt,
            use_megakernel=use_mk,
            gpu_fast_compile=use_gpu_fast,
            name=f"macro[{m_idx}].attn.mlp",
        )

    # Re-evaluate actual deployed weighted objective in exact FP64 BEFORE contraction (B8/B10!)
    if gauge_ops and not gauge_info.get("skipped", False):
        deployed_w_loss = 0.0
        for spec in gauge_ops:
            mod = deployed_gauge_modules.get(spec.op_key)
            if mod is None:
                continue
            c_inst = _clos3_installed_dense_f64(mod, compute_device=work_dev)
            w_rot, gl_rot, sr_rot = _apply_gauge_to_op(spec, q_gauge_w)
            term_loss = float(spec.weight) * _weighted_frob_loss(c_inst - w_rot, gl_rot, sr_rot)
            if not math.isfinite(term_loss):
                raise ValueError(f"Non-finite deployed gauge loss on operator {spec.op_key!r}")
            deployed_w_loss += term_loss
        if not math.isfinite(deployed_w_loss):
            raise ValueError("Non-finite total deployed gauge weighted loss")
        opt_loss = float(gauge_info["final_loss"])
        gauge_info["optimizer_weighted_loss"] = opt_loss
        gauge_info["deployed_weighted_loss"] = deployed_w_loss
        gauge_info["deployment_quantization_delta"] = abs(deployed_w_loss - opt_loss)

    # Complete post-compilation finiteness gate across EVERY student parameter & diagnostic (B8!)
    for p_name, param in student.named_parameters():
        if not bool(torch.isfinite(param).all().item()):
            raise ValueError(f"Compiled student parameter {p_name!r} contains non-finite values")
    for err_v in clos_op_errs:
        if not math.isfinite(err_v):
            raise ValueError(f"Non-finite compiled operator error diagnostic: {err_v!r}")
    for def_v in delta_proj_defects:
        if not math.isfinite(def_v):
            raise ValueError(f"Non-finite Delta projection defect diagnostic: {def_v!r}")
    if any(math.isnan(v) for v in swiglu_merge_certs) or any(math.isnan(v) for v in swiglu_truncation_certs):
        raise ValueError("NaN SwiGLU merge/truncation certificate diagnostic")
    uq_orth_err = float(
        _safe_vec_norm(
            (uq_w64.transpose(0, 1) @ uq_w64 - torch.eye(d_s, dtype=torch.float64, device=uq_w64.device)).reshape(-1)
        ).item()
    )
    if not math.isfinite(uq_orth_err):
        raise ValueError("Non-finite UQ orthogonality diagnostic")

    u_sub = u_sub_w.cpu() if work_dev.type == "cuda" else u_sub_w
    q_gauge = q_gauge_w.cpu() if work_dev.type == "cuda" else q_gauge_w
    uq = uq_w64.cpu() if work_dev.type == "cuda" else uq_w64
    del uq_w64
    del u_sub_w
    del q_gauge_w
    if work_dev.type == "cuda":
        torch.cuda.empty_cache()

    diagnostics = {
        "mode": mode,
        "subspace_info": sub_info,
        "gauge_info": gauge_info,
        "lam_width": lam,
        "tied_embedding_resolution": tied_resolution,
        "approx_rope_head_compression": approx_rope_used,
        "delta_rank_allocation": delta_alloc_info,
        "max_clos_op_err": max(clos_op_errs) if clos_op_errs else 0.0,
        "mean_clos_op_err": float(np.mean(clos_op_errs)) if clos_op_errs else 0.0,
        "total_swiglu_merge_cert": float(sum(swiglu_merge_certs)),
        "total_swiglu_truncation_cert": float(sum(swiglu_truncation_certs)),
        "total_swiglu_sign_conflict_merges": int(sum(swiglu_sign_conflicts)),
        "mean_delta_key_defect": float(np.mean(delta_proj_defects)) if delta_proj_defects else 0.0,
        "uq_orthogonality_err": uq_orth_err,
        "compute_device": str(work_dev),
        "solver_dtype": str(work_dt),
        "megakernel_active": bool(mk_active),
        "gpu_fast_compile": bool(use_gpu_fast),
        "megakernel_dispatches": int(0 if _solver_stats is None else _solver_stats.get("megakernel_dispatches", 0)),
        "fp64_fallback_count": int(0 if _solver_stats is None else _solver_stats.get("fp64_fallback_count", 0)),
    }
    return TransportResult(
        student=student,
        mode=mode,
        u_subspace=u_sub,
        q_gauge=q_gauge,
        uq=uq,
        lam_width=lam,
        diagnostics=diagnostics,
    )


def _transplant_swiglu_mlp(
    mlp_mod: nn.Module,
    gate_t: torch.Tensor,
    up_t: torch.Tensor,
    down_t: torch.Tensor,
    norm_gain_t: torch.Tensor,
    *,
    uq: torch.Tensor,
    scale_in: float,
    lam: float,
    target_ffn: int,
    sigma_x: Optional[torch.Tensor],
    g_down: Optional[torch.Tensor],
    use_gauge_merge: bool,
    use_weighted_clos: bool,
    clos_max_norm: Optional[float],
    clos_als_iters: int,
    ridge: float,
    clos_ls_ridge: float = 0.0,
    clos_op_errs: List[float],
    merge_certs: List[float],
    truncation_certs: Optional[List[float]] = None,
    sign_conflict_counts: Optional[List[int]] = None,
    precomputed_map: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    op_key_prefix: Optional[Tuple[Any, ...]] = None,
    deployed_gauge_modules: Optional[Dict[Any, nn.Module]] = None,
    compute_device: Optional[Union[torch.device, str]] = None,
    solver_dtype: Optional[Union[torch.dtype, str]] = None,
    use_megakernel: Optional[bool] = None,
    gpu_fast_compile: Optional[bool] = None,
    name: str = "mlp",
) -> None:
    """Project teacher SwiGLU into residual frame ``UQ`` and merge/truncate to ``target_ffn``."""
    work_dev = _resolve_compute_device(compute_device, torch.device("cpu"))
    use_gpu_fast = (work_dev.type == "cuda") if gpu_fast_compile is None else bool(gpu_fast_compile)
    if work_dev.type == "cuda":
        uq_w = uq if uq.device == work_dev else uq.to(device=work_dev)
        g_post_w = _to_f64(norm_gain_t).to(device=work_dev)
        wg_u = scale_in * ((_to_f64(gate_t).to(device=work_dev) * g_post_w.unsqueeze(0)) @ uq_w)
        wu_u = scale_in * ((_to_f64(up_t).to(device=work_dev) * g_post_w.unsqueeze(0)) @ uq_w)
        wd_u = lam * (uq_w.transpose(0, 1) @ _to_f64(down_t).to(device=work_dev))
        sigma_u = None if sigma_x is None else (uq_w.transpose(0, 1) @ _to_f64(sigma_x).to(device=work_dev) @ uq_w)
        g_down_u = None if g_down is None else (uq_w.transpose(0, 1) @ _to_f64(g_down).to(device=work_dev) @ uq_w)
        if not use_gpu_fast:
            wg_u = wg_u.cpu()
            wu_u = wu_u.cpu()
            wd_u = wd_u.cpu()
            sigma_u = None if sigma_u is None else sigma_u.cpu()
            g_down_u = None if g_down_u is None else g_down_u.cpu()
    else:
        g_post = _to_f64(norm_gain_t).cpu()
        wg_u = scale_in * ((_to_f64(gate_t).cpu() * g_post.unsqueeze(0)) @ uq)
        wu_u = scale_in * ((_to_f64(up_t).cpu() * g_post.unsqueeze(0)) @ uq)
        wd_u = lam * (uq.transpose(0, 1) @ _to_f64(down_t).cpu())
        sigma_u = None if sigma_x is None else (uq.transpose(0, 1) @ _to_f64(sigma_x).cpu() @ uq)
        g_down_u = None if g_down is None else (uq.transpose(0, 1) @ _to_f64(g_down).cpu() @ uq)

    d_ff_t = wg_u.shape[0]
    d_in_s = wg_u.shape[1]
    if target_ffn < d_ff_t:
        if use_gauge_merge:
            wg_s, wu_s, wd_s, m_info = merge_swiglu_neurons_gauge_invariant(
                wg_u,
                wu_u,
                wd_u,
                target_ffn,
                sigma_x=sigma_u,
                g_down=g_down_u,
                ridge=ridge,
                compute_device=work_dev,
                solver_dtype=solver_dtype,
                use_megakernel=use_megakernel,
                gpu_fast_compile=use_gpu_fast,
            )
            merge_certs.append(float(m_info["total_merge_cert_bound"]))
            if truncation_certs is not None:
                truncation_certs.append(0.0)
            if sign_conflict_counts is not None:
                sign_conflict_counts.append(int(m_info.get("sign_conflict_merges", 0)))
        else:
            # Naive top-norm neuron selection baseline (no merging) with scale-safe discarded-neuron upper bound!
            # Since |SiLU(z)| = |z| * sigmoid(z) <= |z| for all real z, each dropped neuron i satisfies
            # ||d_i * SiLU(g_i^T x) * (u_i^T x)||_2 <= ||d_i||_2 * ||g_i||_2 * ||u_i||_2 * R^2 for ||x||_2 <= R.
            d_n_u = _safe_vec_norm(wd_u, dim=0)
            u_n_u = _safe_vec_norm(wu_u, dim=1)
            g_n_u = _safe_vec_norm(wg_u, dim=1)
            scores = _safe_triple_product(d_n_u, u_n_u, g_n_u)
            finite_scores = torch.isfinite(scores)
            sort_scores = torch.where(finite_scores, scores, torch.full_like(scores, float("inf")))
            keep = torch.topk(sort_scores, k=target_ffn, largest=True).indices
            keep = torch.sort(keep).values
            keep_mask = torch.zeros(d_ff_t, dtype=torch.bool, device=scores.device)
            keep_mask[keep] = True
            if (
                _has_ieee_subnormal_or_nonfinite(wd_u)
                or _has_ieee_subnormal_or_nonfinite(wu_u)
                or _has_ieee_subnormal_or_nonfinite(wg_u)
            ):
                dropped_bound = float("inf")
            elif use_gpu_fast:
                drop_m = ~keep_mask
                dn_dr = d_n_u[drop_m]
                un_dr = u_n_u[drop_m]
                gn_dr = g_n_u[drop_m]
                terms_dr = float(d_in_s) * dn_dr * un_dr * gn_dr * (1.0 + 16.0 * _dtype_unit_roundoff(torch.float64))
                nz_dr = (dn_dr > 0.0) & (un_dr > 0.0) & (gn_dr > 0.0)
                if _has_ieee_subnormal_or_nonfinite(terms_dr) or bool((nz_dr & (terms_dr == 0.0)).any().item()):
                    dropped_bound = float("inf")
                else:
                    dropped_bound = float(terms_dr.sum(dtype=torch.float64).item()) * (
                        1.0 + float(int(drop_m.sum().item()) + 8) * _dtype_unit_roundoff(torch.float64)
                    )
            else:
                dropped_idx = torch.nonzero(~keep_mask, as_tuple=False).reshape(-1).tolist()
                dropped_bound = 0.0
                for di in dropped_idx:
                    term_i = _safe_pos_prod_upper_scalar(
                        float(d_in_s),
                        float(d_n_u[di].item()),
                        float(u_n_u[di].item()),
                        float(g_n_u[di].item()),
                    )
                    dropped_bound = (
                        dropped_bound + term_i
                        if (math.isfinite(dropped_bound) and math.isfinite(term_i))
                        else float("inf")
                    )
            wg_s = wg_u[keep]
            wu_s = wu_u[keep]
            wd_s = wd_u[:, keep]
            merge_certs.append(0.0)
            if truncation_certs is not None:
                truncation_certs.append(dropped_bound)
    elif target_ffn == d_ff_t:
        wg_s, wu_s, wd_s = wg_u, wu_u, wd_u
        merge_certs.append(0.0)
        if truncation_certs is not None:
            truncation_certs.append(0.0)
    else:
        wg_s, wu_s, wd_s, _ = merge_swiglu_neurons_gauge_invariant(
            wg_u,
            wu_u,
            wd_u,
            target_ffn,
            sigma_x=sigma_u,
            g_down=g_down_u,
            ridge=ridge,
            compute_device=work_dev,
            solver_dtype=solver_dtype,
            use_megakernel=use_megakernel,
            gpu_fast_compile=use_gpu_fast,
        )
        merge_certs.append(0.0)
        if truncation_certs is not None:
            truncation_certs.append(0.0)

    has_clos_mlp = any(
        hasattr(getattr(mlp_mod, nm, None), "b1") for nm in ("gate_proj", "up_proj", "down_proj")
    )
    s_sqrt_u = g_sqrt_u = None
    if has_clos_mlp and use_weighted_clos and sigma_u is not None:
        s_sqrt_u, _, _, _ = _spd_sqrt_and_inv_sqrt(
            sigma_u.to(device=work_dev) if work_dev.type == "cuda" else sigma_u,
            ridge=ridge,
            dtype=torch.float64,
        )
    if has_clos_mlp and use_weighted_clos and g_down_u is not None:
        g_sqrt_u, _, _, _ = _spd_sqrt_and_inv_sqrt(
            g_down_u.to(device=work_dev) if work_dev.type == "cuda" else g_down_u,
            ridge=ridge,
            dtype=torch.float64,
        )

    for proj_name, proj_mod, tgt, gl, sr in (
        ("gate_proj", mlp_mod.gate_proj, wg_s, None, s_sqrt_u),
        ("up_proj", mlp_mod.up_proj, wu_s, None, s_sqrt_u),
        ("down_proj", mlp_mod.down_proj, wd_s, g_sqrt_u, None),
    ):
        op_k = None if op_key_prefix is None else (*op_key_prefix, proj_name)
        p_fac = None if (precomputed_map is None or op_k is None) else precomputed_map.get(op_k)
        c_err = _set_linear_or_clos3(
            proj_mod,
            tgt,
            g_left=gl,
            s_right=sr,
            max_norm=clos_max_norm,
            n_als_iters=clos_als_iters,
            ridge=clos_ls_ridge,
            precomputed_factors=p_fac,
            compute_device=work_dev,
            solver_dtype=solver_dtype,
            use_megakernel=use_megakernel,
            name=f"{name}.{proj_name}",
        )
        clos_op_errs.append(c_err["op_err"])
        if deployed_gauge_modules is not None and op_k is not None and p_fac is not None:
            deployed_gauge_modules[op_k] = proj_mod


# =============================================================================
# 8. Certificate Evaluator & O6 Primal-Dual Local Healing Diagnostics
# =============================================================================


def _sc_from_checked(raw: Any, name: str) -> Tuple[float, int]:
    """Validate nonnegative finite normal scalar (rejecting raw IEEE subnormals) -> ``(mantissa, exp)``."""
    if _scalar_is_ieee_subnormal_or_nonfinite(raw):
        raise ValueError(f"{name} must be a finite normal scalar (no IEEE subnormals/Inf/NaN), got {raw!r}")
    xf = _validate_finite_scalar(raw, name, min_val=0.0)
    return (0.0, 0) if xf == 0.0 else math.frexp(xf)


def _sc_mul_upper(x: Tuple[float, int], y: Tuple[float, int]) -> Tuple[float, int]:
    """Exact directed-upward product of nonnegative ``(mantissa, exp)`` pairs via Dekker TwoProd (B13c)."""
    mx, ex = x
    my, ey = y
    if mx == 0.0 or my == 0.0:
        return (0.0, 0)
    p = mx * my
    c = 134217729.0  # 2^27 + 1 (exact binary64 split; mx, my in [0.5, 1.0) => zero underflow/overflow)
    tx = c * mx
    hx = tx - (tx - mx)
    lx = mx - hx
    ty = c * my
    hy = ty - (ty - my)
    ly = my - hy
    rem = (((hx * hy - p) + hx * ly) + lx * hy) + lx * ly
    if rem > 0.0:
        p = math.nextafter(p, float("inf"))
    m, de = math.frexp(p)
    return (m, ex + ey + de)


def _sc_add_upper(x: Tuple[float, int], y: Tuple[float, int]) -> Tuple[float, int]:
    """Exact directed-upward sum of nonnegative ``(mantissa, exp)`` pairs via Knuth TwoSum (B13c)."""
    mx, ex = x
    my, ey = y
    if mx == 0.0:
        return y
    if my == 0.0:
        return x
    if ex < ey:
        mx, ex, my, ey = my, ey, mx, ex
    diff = ex - ey
    if diff > 54:
        # Outwardly preserve strictly positive smaller summand by +1 ULP on leading mantissa
        m_up = math.nextafter(mx, float("inf"))
        m, de = math.frexp(m_up)
        return (m, ex + de)
    y_s = math.ldexp(my, -diff)
    s = mx + y_s
    bp = s - mx
    ap = s - bp
    err = (mx - ap) + (y_s - bp)
    if err > 0.0:
        s = math.nextafter(s, float("inf"))
    m, de = math.frexp(s)
    return (m, ex + de)


def _sc_to_float_upper(x: Tuple[float, int]) -> float:
    """Convert nonnegative ``(mantissa, exp)`` to FP64 upper bound, failing closed on overflow or subnormal."""
    m, e = x
    if m == 0.0:
        return 0.0
    if e > 1024 or e < -1021:
        return float("inf")
    try:
        out = math.ldexp(m, e)
    except OverflowError:
        return float("inf")
    return out if math.isfinite(out) else float("inf")


def unroll_transport_budget(
    l_layers: Sequence[float],
    b_layers: Sequence[float],
    e0: float,
) -> float:
    """Exact directed-upward Lean ``transportBudget L b e0 depth`` recurrence ``e_{n+1} = L_n e_n + b_n``.

    Rejects stored IEEE subnormals/negatives/nonfinites up front, preserves exact power-of-2 identities,
    rounds inexact steps strictly upward via Dekker TwoProd + Knuth TwoSum, and fails closed to ``+inf``
    on FP64 overflow or unrecoverable final subnormal underflow.
    """
    if len(l_layers) != len(b_layers):
        raise ValueError("l_layers and b_layers must have identical length")
    e_sc = _sc_from_checked(e0, "e0")
    steps = [
        (_sc_from_checked(l_n, f"l_layers[{idx}]"), _sc_from_checked(b_n, f"b_layers[{idx}]"))
        for idx, (l_n, b_n) in enumerate(zip(l_layers, b_layers))
    ]
    for lf_sc, bf_sc in steps:
        e_sc = _sc_add_upper(_sc_mul_upper(lf_sc, e_sc), bf_sc)
        if e_sc[0] > 0.0 and e_sc[1] > 1024:
            return float("inf")
    return _sc_to_float_upper(e_sc)


def unroll_two_rail_budget(
    a_mats: Sequence[Tuple[float, float, float, float]],
    b_vecs: Sequence[Tuple[float, float]],
    e0_u: float,
    e0_v: float,
) -> Tuple[float, float]:
    """Exact directed-upward Lean ``twoRailBudget`` 2x2 reversible-rail recurrence (B13c).

    Rejects stored IEEE subnormals/negatives/nonfinites up front, retains exponent-scaled
    ``(mantissa, exp)`` nonnegative values through the recurrence so recoverable positive
    products (e.g. ``2^-600 * 2^-600 * 2^600 * 2^600``) never collapse to ``0.0``, rounds
    every inexact multiply/add strictly upward via Dekker TwoProd + Knuth TwoSum, and fails
    closed to ``(inf, inf)`` on FP64 overflow or unrecoverable final subnormal underflow.
    """
    if len(a_mats) != len(b_vecs):
        raise ValueError("a_mats and b_vecs must have identical length")
    eu = _sc_from_checked(e0_u, "e0_u")
    ev = _sc_from_checked(e0_v, "e0_v")
    parsed_steps: List[Tuple[Tuple[float, int], ...]] = []
    for idx, ((a11, a12, a21, a22), (bu, bv)) in enumerate(zip(a_mats, b_vecs)):
        parsed_steps.append((
            _sc_from_checked(a11, f"a_mats[{idx}][0]"),
            _sc_from_checked(a12, f"a_mats[{idx}][1]"),
            _sc_from_checked(a21, f"a_mats[{idx}][2]"),
            _sc_from_checked(a22, f"a_mats[{idx}][3]"),
            _sc_from_checked(bu, f"b_vecs[{idx}][0]"),
            _sc_from_checked(bv, f"b_vecs[{idx}][1]"),
        ))

    for f11, f12, f21, f22, fbu, fbv in parsed_steps:
        t11 = _sc_mul_upper(f11, eu)
        t12 = _sc_mul_upper(f12, ev)
        t21 = _sc_mul_upper(f21, eu)
        t22 = _sc_mul_upper(f22, ev)
        eu_n = _sc_add_upper(_sc_add_upper(t11, t12), fbu)
        ev_n = _sc_add_upper(_sc_add_upper(t21, t22), fbv)
        # Fail closed on FP64 overflow (matching Lean/Round 2 contract: never combine inf * 0 -> NaN!)
        if (eu_n[0] > 0.0 and eu_n[1] > 1024) or (ev_n[0] > 0.0 and ev_n[1] > 1024):
            return float("inf"), float("inf")
        eu, ev = eu_n, ev_n

    out_u = _sc_to_float_upper(eu)
    out_v = _sc_to_float_upper(ev)
    if not (math.isfinite(out_u) and math.isfinite(out_v)):
        return float("inf"), float("inf")
    return out_u, out_v


def o6_three_leg_drift_bound(
    s1: float,
    s2: float,
    s3: float,
    d1: float,
    d2: float,
    d3: float,
) -> float:
    """Exact cancellation-free, directed-upward & underflow-safe Lean O6 3-leg operator drift bound."""
    fs1 = _sc_from_checked(s1, "s1")
    fs2 = _sc_from_checked(s2, "s2")
    fs3 = _sc_from_checked(s3, "s3")
    fd1 = _sc_from_checked(d1, "d1")
    fd2 = _sc_from_checked(d2, "d2")
    fd3 = _sc_from_checked(d3, "d3")
    acc = (0.0, 0)
    for a, b, c in (
        (fs1, fs2, fd3),
        (fs1, fd2, fs3),
        (fd1, fs2, fs3),
        (fs1, fd2, fd3),
        (fd1, fs2, fd3),
        (fd1, fd2, fs3),
        (fd1, fd2, fd3),
    ):
        term = _sc_mul_upper(_sc_mul_upper(a, b), c)
        acc = _sc_add_upper(acc, term)
    return _sc_to_float_upper(acc)


def eval_logit_oscillation_certs(
    z_teacher: torch.Tensor,
    z_student: torch.Tensor,
    y_target: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Exact Lean ``logit_oscillation_ce_tv_kl_cert`` evaluator in FP64 (fail-closed on nonfinite intermediates).

    Accepts logits of shape ``[..., V]`` and verifies all empirical quantities against
    their exact shift-invariant oscillation ``D = max_v(zS - zT) - min_v(zS - zT)`` bounds:
      - ``|CE(zS, y) - CE(zT, y)| <= D``
      - ``||pS - pT||_1 <= 2 tanh(D / 4)``
      - ``KL(pT || pS) <= D^2 / 8`` and ``KL(pS || pT) <= D^2 / 8``
    Uses shifted log-sum-exp difference ``(z_T - z_S) + (lse(z_S) - lse(z_T))`` and masked
    ``pt > 0`` KL terms so extreme identical logits like ``[1e308, -1e308]`` stay finite,
    and treats ANY nonfinite intermediate as a strict violation (fail closed).
    """
    with _no_autocast_ctx():
        raw_sub = _has_ieee_subnormal_or_nonfinite(z_teacher) or _has_ieee_subnormal_or_nonfinite(z_student)
        zt = _to_f64(z_teacher)
        zs = _to_f64(z_student)
        _validate_finite(zt, "z_teacher")
        _validate_finite(zs, "z_student")
        if zt.shape != zs.shape or zt.shape[-1] == 0:
            raise ValueError(f"Incompatible logit shapes: {tuple(zt.shape)} vs {tuple(zs.shape)}")

        u64 = _dtype_unit_roundoff(torch.float64)
        tiny64 = _dtype_tiny(torch.float64)

        # Exact Knuth TwoSum error-free transformations for (zs - zt) AND shifted (diff - s_ref)
        # so large offsets NEVER erase tiny oscillations AND final bounds round STRICTLY UPWARD (B13b)!
        def _two_sum(a_t: torch.Tensor, b_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            s_t = a_t + b_t
            b_p = s_t - a_t
            a_p = s_t - b_p
            e_t = (a_t - a_p) + (b_t - b_p)
            return s_t, e_t

        diff, diff_e = _two_sum(zs, -zt)
        # Outward-enclosed linf >= max_v |z_S[v] - z_T[v]|
        abs_diff = diff.abs()
        abs_diff_rem = torch.where(diff >= 0.0, diff_e, -diff_e)
        inf_full = torch.full_like(abs_diff, float("inf"))
        abs_diff_up = torch.where(
            abs_diff_rem > 0.0,
            torch.where(abs_diff > 0.0, torch.nextafter(abs_diff, inf_full), abs_diff_rem),
            abs_diff,
        )
        linf_raw = abs_diff_up.max(dim=-1).values
        linf = torch.where(linf_raw > 0.0, linf_raw * (1.0 + 16.0 * u64), linf_raw)

        # Shift by teacher-argmax difference WITH exact TwoSum so active-mode diffs preserve full 106-bit accuracy!
        ref_idx = zt.argmax(dim=-1, keepdim=True)
        s_ref = diff.gather(-1, ref_idx)
        d_hi, d_hi_e = _two_sum(diff, -s_ref)
        res_all, res_e = _two_sum(diff_e, d_hi_e)
        d_sum, d_err1 = _two_sum(d_hi, res_all)
        d_err = d_err1 + res_e
        diff_c = d_sum

        # Exact outward-rounded double-double max and min of (d_sum, d_err) for oscillation D = max - min
        max_hi = d_sum.max(dim=-1, keepdim=True).values
        min_hi = d_sum.min(dim=-1, keepdim=True).values
        near_max = d_sum >= (max_hi - 4.0 * u64 * max_hi.abs() - 4.0 * tiny64)
        near_min = d_sum <= (min_hi + 4.0 * u64 * min_hi.abs() + 4.0 * tiny64)
        top_off = torch.where(
            near_max, (d_sum - max_hi) + d_err, torch.full_like(d_sum, float("-inf"))
        ).max(dim=-1).values
        bot_off = torch.where(
            near_min, (d_sum - min_hi) + d_err, torch.full_like(d_sum, float("inf"))
        ).min(dim=-1).values
        hi_span, hi_span_e = _two_sum(max_hi.squeeze(-1), -min_hi.squeeze(-1))
        off_span, off_span_e = _two_sum(top_off, -bot_off)
        d_osc_raw, d_osc_e1 = _two_sum(hi_span, off_span)
        d_osc_rem = d_osc_e1 + hi_span_e + off_span_e
        inf_row_t = torch.full_like(d_osc_raw, float("inf"))
        zero_row_t = torch.zeros_like(d_osc_raw)
        two_row_t = torch.full_like(d_osc_raw, 2.0)
        d_osc_up = torch.where(
            d_osc_rem > 0.0,
            torch.where(d_osc_raw > 0.0, torch.nextafter(d_osc_raw, inf_row_t), d_osc_rem),
            d_osc_raw,
        ).clamp(min=0.0)
        d_osc = torch.where(d_osc_up > 0.0, d_osc_up * (1.0 + 8.0 * u64), zero_row_t)

        mt = zt.max(dim=-1, keepdim=True).values
        ms = zs.max(dim=-1, keepdim=True).values
        lse_t_rel = torch.log(torch.exp(zt - mt).sum(dim=-1, keepdim=True))
        lse_s_rel = torch.log(torch.exp(zs - ms).sum(dim=-1, keepdim=True))
        log_pt = (zt - mt) - lse_t_rel
        log_ps = (zs - ms) - lse_s_rel
        pt = torch.exp(log_pt)
        ps = torch.exp(log_ps)

        # Exact cancellation-free KL(p || q) = log(sum p_v exp(delta_v)) where delta_v = (z_q - z_p)_v - E_p[z_q - z_p].
        # Since E_p[delta] == 0, sum p_v (exp(delta_v) - 1) == sum p_v (exp(delta_v) - 1 - delta_v) >= 0,
        # avoiding O(u64 * log(V)) log-sum-exp subtraction cancellation at tiny oscillations (e.g. D = 1e-12)!
        def _kl_from_p_and_diff(
            p_dist: torch.Tensor, log_p: torch.Tensor, delta_raw: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mu_p = (p_dist * delta_raw).sum(dim=-1, keepdim=True)
            delta_p = delta_raw - mu_p
            max_abs_d = delta_p.abs().max(dim=-1).values
            # Branch 1 (|delta_p| <= 10): exact nonnegative Taylor/expm1 phi2(x) = exp(x) - 1 - x >= 0
            x_safe = delta_p.clamp(-10.0, 10.0)
            taylor_phi2 = (x_safe * x_safe) * (
                0.5 + x_safe * ((1.0 / 6.0) + x_safe * ((1.0 / 24.0) + x_safe * (1.0 / 120.0)))
            )
            phi2 = torch.where(delta_p.abs() <= 1.0e-3, taylor_phi2, torch.expm1(x_safe) - x_safe)
            kl_small = torch.log1p((p_dist * phi2).sum(dim=-1).clamp(min=0.0))
            # Branch 2 (large |delta_p| > 10): exact shifted log-sum-exp(log_p + delta_p) over ALL classes
            terms = log_p + delta_p
            m_t = terms.max(dim=-1, keepdim=True).values
            m_t_safe = torch.where(torch.isfinite(m_t), m_t, torch.zeros_like(m_t))
            kl_large = (m_t_safe.squeeze(-1) + torch.log(torch.exp(terms - m_t_safe).sum(dim=-1))).clamp(min=0.0)
            kl_out = torch.where(max_abs_d <= 10.0, kl_small, kl_large)
            return kl_out, delta_p, max_abs_d

        kl_t_to_s, delta_t, max_abs_dt = _kl_from_p_and_diff(pt, log_pt, diff_c)
        kl_s_to_t, _, _ = _kl_from_p_and_diff(ps, log_ps, -diff_c)

        # Outward-rounded kl_bound >= D^2 / 8 via exact frexp + vectorized Dekker TwoProd (B13b!)
        d_fin_pos = torch.isfinite(d_osc) & (d_osc > 0.0)
        d_safe = torch.where(d_fin_pos, d_osc, torch.ones_like(d_osc))
        m_d, e_d = torch.frexp(d_safe)
        c_sp_o = 134217729.0
        t_md = c_sp_o * m_d
        h_md = t_md - (t_md - m_d)
        l_md = m_d - h_md
        p_md = m_d * m_d
        rem_md = ((h_md * h_md - p_md) + 2.0 * h_md * l_md) + l_md * l_md
        p_md_up = torch.where(rem_md > 0.0, torch.nextafter(p_md, inf_row_t), p_md)
        exp_kl = 2 * e_d - 3
        kl_ovf = d_fin_pos & (exp_kl > 1024)
        kl_unf = d_fin_pos & (exp_kl < -1021)
        exp_kl_safe = torch.where(d_fin_pos & (~kl_ovf) & (~kl_unf), exp_kl, torch.zeros_like(exp_kl))
        kl_raw_up = torch.ldexp(p_md_up, exp_kl_safe)
        kl_bound = torch.where(
            ~torch.isfinite(d_osc) | kl_ovf | kl_unf,
            inf_row_t,
            torch.where(d_fin_pos, kl_raw_up * (1.0 + 16.0 * u64), zero_row_t),
        )

        # Exact identity: (-log p_S[v]) - (-log p_T[v]) == KL(p_T || p_S) - delta_t[v] (zero log-sum-exp cancellation!)
        ce_diff_signed = kl_t_to_s.unsqueeze(-1) - delta_t
        ce_diff_all = ce_diff_signed.abs()
        ce_diff_max = ce_diff_all.max(dim=-1).values

        # Exact cancellation-free TV: ps - pt == pt * expm1(delta_t - KL(p_T || p_S)) for small |delta_t|!
        tv_small = (pt * torch.expm1((delta_t - kl_t_to_s.unsqueeze(-1)).clamp(-10.0, 10.0)).abs()).sum(dim=-1)
        tv_large = (ps - pt).abs().sum(dim=-1)
        tv_l1 = torch.where(max_abs_dt <= 10.0, tv_small, tv_large)
        tv_bound_osc = torch.where(
            ~torch.isfinite(d_osc),
            inf_row_t,
            torch.where(d_osc > 0.0, torch.minimum(two_row_t, 2.0 * torch.tanh(0.25 * d_osc) * (1.0 + 16.0 * u64)), zero_row_t),
        )
        tv_bound_linf = torch.where(
            ~torch.isfinite(linf),
            inf_row_t,
            torch.where(linf > 0.0, torch.minimum(two_row_t, 2.0 * torch.tanh(0.5 * linf) * (1.0 + 16.0 * u64)), zero_row_t),
        )

        if y_target is not None:
            y_flat = y_target.reshape(-1)
            ce_diff_flat = ce_diff_all.reshape(-1, zt.shape[-1])
            ce_diff_target = ce_diff_flat[torch.arange(y_flat.numel(), device=zt.device), y_flat].reshape(zt.shape[:-1])
        else:
            ce_diff_target = ce_diff_max

        # Lower normal-envelope guard (|z| >= 1e-100 whenever nonzero) guarantees every nonzero
        # Knuth TwoSum intermediate (>= 2^-53 * 1e-100) and KL bound d_osc^2 / 8 (>= 1e-233) stays
        # strictly normal even under torch.set_flush_denormal(True) (B13b)!
        sub_or_tiny_row = (
            ((zt != 0.0) & (zt.abs() < 1.0e-100))
            | ((zs != 0.0) & (zs.abs() < 1.0e-100))
        ).any(dim=-1)
        inter_sub = (
            _has_ieee_subnormal_or_nonfinite(diff)
            or _has_ieee_subnormal_or_nonfinite(diff_e)
            or _has_ieee_subnormal_or_nonfinite(d_hi)
            or _has_ieee_subnormal_or_nonfinite(d_hi_e)
            or _has_ieee_subnormal_or_nonfinite(d_sum)
            or _has_ieee_subnormal_or_nonfinite(d_err)
            or _has_ieee_subnormal_or_nonfinite(d_osc)
            or _has_ieee_subnormal_or_nonfinite(kl_bound)
        )
        nonfinite_row = (
            sub_or_tiny_row
            | (~torch.isfinite(d_osc))
            | (~torch.isfinite(linf))
            | (~torch.isfinite(ce_diff_max))
            | (~torch.isfinite(tv_l1))
            | (~torch.isfinite(tv_bound_osc))
            | (~torch.isfinite(tv_bound_linf))
            | (~torch.isfinite(kl_t_to_s))
            | (~torch.isfinite(kl_s_to_t))
            | (~torch.isfinite(kl_bound))
            | (~torch.isfinite(diff).all(dim=-1))
            | (~torch.isfinite(diff_e).all(dim=-1))
            | (~torch.isfinite(diff_c).all(dim=-1))
            | (~torch.isfinite(d_err).all(dim=-1))
        )
        if raw_sub or inter_sub:
            nonfinite_row = torch.ones_like(nonfinite_row, dtype=torch.bool)
        # Strict ZERO-tolerance verification: all outward rounding allowances are inside the returned bounds (B13b!)
        bound_fail = (
            (d_osc > 2.0 * linf)
            | (ce_diff_max > d_osc)
            | (tv_l1 > tv_bound_osc)
            | (tv_l1 > tv_bound_linf)
            | (kl_t_to_s > kl_bound)
            | (kl_s_to_t > kl_bound)
        )
        violations = int((nonfinite_row | bound_fail).sum().item())
        inf_row = torch.full_like(d_osc, float("inf"))
        d_osc_out = torch.where(nonfinite_row, inf_row, d_osc)
        linf_out = torch.where(nonfinite_row, inf_row, linf)
        ce_diff_max_out = torch.where(nonfinite_row, inf_row, ce_diff_max)
        ce_diff_target_out = torch.where(nonfinite_row, inf_row, ce_diff_target)
        tv_bound_osc_out = torch.where(nonfinite_row, inf_row, tv_bound_osc)
        tv_bound_linf_out = torch.where(nonfinite_row, inf_row, tv_bound_linf)
        kl_bound_out = torch.where(nonfinite_row, inf_row, kl_bound)
        logit_rmse = (
            float("inf")
            if bool(nonfinite_row.any().item())
            else float(_safe_vec_norm(diff.reshape(-1)).item()) / math.sqrt(float(diff.numel()))
        )

        return {
            "oscillation_D_mean": float(d_osc_out.mean().item()),
            "oscillation_D_max": float(d_osc_out.max().item()),
            "logit_linf_mean": float(linf_out.mean().item()),
            "logit_linf_max": float(linf_out.max().item()),
            "logit_rmse": logit_rmse,
            "ce_diff_max": float(ce_diff_max_out.max().item()),
            "ce_diff_target_mean": float(ce_diff_target_out.mean().item()),
            "tv_l1_mean": float(tv_l1.mean().item()),
            "tv_l1_max": float(tv_l1.max().item()),
            "tv_bound_osc_max": float(tv_bound_osc_out.max().item()),
            "tv_bound_linf_max": float(tv_bound_linf_out.max().item()),
            "kl_T_to_S_mean": float(kl_t_to_s.mean().item()),
            "kl_T_to_S_max": float(kl_t_to_s.max().item()),
            "kl_S_to_T_mean": float(kl_s_to_t.mean().item()),
            "kl_S_to_T_max": float(kl_s_to_t.max().item()),
            "kl_bound_max": float(kl_bound_out.max().item()),
            "violations": violations,
        }


def eval_pulled_back_fusion_logit_cert(
    w_in_h: torch.Tensor,
    w_in_r: torch.Tensor,
    b_in: torch.Tensor,
    w_out: torch.Tensor,
    w_head_t: torch.Tensor,
    w_head_s: torch.Tensor,
    b_head_t: torch.Tensor,
    b_head_s: torch.Tensor,
    copy_t: torch.Tensor,
    copy_s: torch.Tensor,
    h_t: torch.Tensor,
    h_s: torch.Tensor,
    r_t: torch.Tensor,
    r_s: torch.Tensor,
    eps_h: float,
    eps_r: float,
    l_act: torch.Tensor,
    r_out_bound: float,
    sigma_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Dict[str, Any]:
    """Exact Lean ``pulledBack_fusion_full_logit_cert`` + ``atg_master_transport_logit_certificate``.

    Validates every theorem premise (finiteness, nonnegativity, ``||h_T - h_S||_2 <= eps_h``,
    ``||r_T - r_S||_2 <= eps_r``, ``||h_out_T||_2 <= r_out_bound``, and empirical coordinatewise
    Lipschitz ``|sigma(a_T) - sigma(a_S)| <= L_act * |a_T - a_S|``) and fails closed whenever
    any premise or intermediate value fails.
    """
    eps_h_f = _validate_finite_scalar(eps_h, "eps_h", min_val=0.0)
    eps_r_f = _validate_finite_scalar(eps_r, "eps_r", min_val=0.0)
    r_out_f = _validate_finite_scalar(r_out_bound, "r_out_bound", min_val=0.0)

    with _no_autocast_ctx():
        w_ih = _to_f64(w_in_h)
        w_ir = _to_f64(w_in_r)
        bi = _to_f64(b_in)
        wo = _to_f64(w_out)
        wht = _to_f64(w_head_t)
        whs = _to_f64(w_head_s)
        bht = _to_f64(b_head_t)
        bhs = _to_f64(b_head_s)
        ct = _to_f64(copy_t)
        cs = _to_f64(copy_s)
        ht = _to_f64(h_t)
        hs = _to_f64(h_s)
        rt = _to_f64(r_t)
        rs = _to_f64(r_s)
        l_vec = _to_f64(l_act)

        for ten, nm in (
            (w_ih, "w_in_h"), (w_ir, "w_in_r"), (bi, "b_in"), (wo, "w_out"),
            (wht, "w_head_t"), (whs, "w_head_s"), (bht, "b_head_t"), (bhs, "b_head_s"),
            (ct, "copy_t"), (cs, "copy_s"), (ht, "h_t"), (hs, "h_s"), (rt, "r_t"), (rs, "r_s"), (l_vec, "l_act"),
        ):
            _validate_finite(ten, nm)
        if bool((l_vec < 0.0).any().item()):
            raise ValueError("l_act entries must be nonnegative")

        a_t = w_ih @ ht + w_ir @ rt + bi
        a_s = w_ih @ hs + w_ir @ rs + bi
        sig_t = _to_f64(sigma_fn(a_t))
        sig_s = _to_f64(sigma_fn(a_s))
        h_out_t = ht + wo @ sig_t
        h_out_s = hs + wo @ sig_s
        z_t = wht @ h_out_t + bht + ct
        z_s = whs @ h_out_s + bhs + cs

        # Verify Lean hypotheses directly (fail closed if ANY supplied radius or Lipschitz premise fails!)
        u64 = _dtype_unit_roundoff(torch.float64)
        actual_h_dist = float(_safe_vec_norm(ht - hs).item())
        actual_r_dist = float(_safe_vec_norm(rt - rs).item())
        actual_h_out_norm = float(_safe_vec_norm(h_out_t).item())
        tol_h = 64.0 * u64 * max(eps_h_f, actual_h_dist)
        tol_r = 64.0 * u64 * max(eps_r_f, actual_r_dist)
        tol_o = 64.0 * u64 * max(r_out_f, actual_h_out_norm)
        lip_rhs = l_vec * (a_t - a_s).abs()
        lip_tol = 64.0 * u64 * torch.maximum((sig_t - sig_s).abs(), lip_rhs)
        lip_ok = bool(
            torch.isfinite(sig_t).all().item()
            and torch.isfinite(sig_s).all().item()
            and ((sig_t - sig_s).abs() <= lip_rhs + lip_tol).all().item()
        )
        finite_eval = bool(
            torch.isfinite(h_out_t).all().item()
            and torch.isfinite(h_out_s).all().item()
            and torch.isfinite(z_t).all().item()
            and torch.isfinite(z_s).all().item()
        )
        premise_violations = (
            int(not finite_eval)
            + int(actual_h_dist > eps_h_f + tol_h)
            + int(actual_r_dist > eps_r_f + tol_r)
            + int(actual_h_out_norm > r_out_f + tol_o)
            + int(not lip_ok)
        )
        premises_valid = premise_violations == 0

        row_norm_wih = _safe_vec_norm(w_ih, dim=1) if w_ih.numel() > 0 else torch.zeros_like(l_vec)
        row_norm_wir = _safe_vec_norm(w_ir, dim=1) if w_ir.numel() > 0 else torch.zeros_like(l_vec)
        op_wih = _op_norm(w_ih)
        op_wir = _op_norm(w_ir)

        u_rows = whs @ wo
        w_row_norms = _safe_vec_norm(whs, dim=1)
        u_l = u_rows * l_vec.unsqueeze(0)
        u_l_norm = _safe_vec_norm(u_l, dim=1)

        h_l1 = ((u_rows.abs() * l_vec.unsqueeze(0)) @ row_norm_wih) * eps_h_f
        h_l2 = u_l_norm * op_wih * eps_h_f
        r_l1 = ((u_rows.abs() * l_vec.unsqueeze(0)) @ row_norm_wir) * eps_r_f
        r_l2 = u_l_norm * op_wir * eps_r_f

        # Validated FP64 arithmetic rounding enclosure for fusion + head + bias + copy evaluation (B13b!)
        tiny64 = _dtype_tiny(torch.float64)
        d_h_dim = int(ht.numel())
        d_r_dim = int(rt.numel())
        d_f_dim = int(sig_t.numel())
        g_head = _gamma_dtype(d_h_dim + 6, torch.float64)
        g_hout = _gamma_dtype(d_f_dim + 4, torch.float64)
        g_pre = _gamma_dtype(d_h_dim + d_r_dim + 4, torch.float64)
        err_pre_t = g_pre * (w_ih.abs() @ ht.abs() + w_ir.abs() @ rt.abs() + bi.abs()) + float(d_h_dim + d_r_dim + 4) * tiny64
        err_pre_s = g_pre * (w_ih.abs() @ hs.abs() + w_ir.abs() @ rs.abs() + bi.abs()) + float(d_h_dim + d_r_dim + 4) * tiny64
        err_hout_t = (
            g_hout * (ht.abs() + wo.abs() @ sig_t.abs())
            + wo.abs() @ (l_vec * err_pre_t)
            + float(d_f_dim + 4) * tiny64
        )
        err_hout_s = (
            g_hout * (hs.abs() + wo.abs() @ sig_s.abs())
            + wo.abs() @ (l_vec * err_pre_s)
            + float(d_f_dim + 4) * tiny64
        )
        err_fp_t = (
            g_head * (wht.abs() @ h_out_t.abs() + bht.abs() + ct.abs())
            + wht.abs() @ err_hout_t
            + float(d_h_dim + 6) * tiny64
        )
        err_fp_s = (
            g_head * (whs.abs() @ h_out_s.abs() + bhs.abs() + cs.abs())
            + whs.abs() @ err_hout_s
            + float(d_h_dim + 6) * tiny64
        )

        head_diff_norms = _safe_vec_norm(wht - whs, dim=1)
        alg_single_bound = (
            w_row_norms * eps_h_f
            + torch.minimum(h_l1, h_l2)
            + torch.minimum(r_l1, r_l2)
            + head_diff_norms * r_out_f
            + (bht - bhs).abs()
            + (ct - cs).abs()
        )
        total_single_bound = (alg_single_bound + err_fp_t + err_fp_s) * (1.0 + 32.0 * u64) + 32.0 * tiny64
        if not premises_valid:
            total_single_bound = torch.full_like(total_single_bound, float("inf"))
            eps_logit = float("inf")
        else:
            eps_logit = float(total_single_bound.max().item()) if bool(torch.isfinite(total_single_bound).all().item()) else float("inf")

        v_star = int(torch.argmax(z_s).item()) if finite_eval else 0
        w_diff_s = whs[v_star].unsqueeze(0) - whs
        u_pair = w_diff_s @ wo
        u_pair_l = u_pair * l_vec.unsqueeze(0)
        u_pair_l_norm = _safe_vec_norm(u_pair_l, dim=1)
        head_diff_pair = (wht[v_star].unsqueeze(0) - wht) - w_diff_s

        alg_pair_err = (
            _safe_vec_norm(w_diff_s, dim=1) * eps_h_f
            + torch.minimum(
                ((u_pair.abs() * l_vec.unsqueeze(0)) @ row_norm_wih) * eps_h_f,
                u_pair_l_norm * op_wih * eps_h_f,
            )
            + torch.minimum(
                ((u_pair.abs() * l_vec.unsqueeze(0)) @ row_norm_wir) * eps_r_f,
                u_pair_l_norm * op_wir * eps_r_f,
            )
            + _safe_vec_norm(head_diff_pair, dim=1) * r_out_f
            + ((bht[v_star] - bht) - (bhs[v_star] - bhs)).abs()
            + ((ct[v_star] - ct) - (cs[v_star] - cs)).abs()
        )
        pair_fp = err_fp_t[v_star] + err_fp_t + err_fp_s[v_star] + err_fp_s
        pair_err = (alg_pair_err + pair_fp) * (1.0 + 32.0 * u64) + 32.0 * tiny64
        margins_s = z_s[v_star] - z_s
        margin_sub_err = 2.0 * u64 * (z_s[v_star].abs() + z_s.abs())
        non_star = torch.arange(z_s.numel(), device=z_s.device) != v_star
        actual_pair_err = ((z_s[v_star] - z_s) - (z_t[v_star] - z_t)).abs()
        pair_bound_valid = bool(
            premises_valid
            and finite_eval
            and torch.isfinite(pair_err).all().item()
            and (actual_pair_err <= pair_err).all().item()
        )
        top1_margin_certified = bool(
            pair_bound_valid
            and (pair_err[non_star] + margin_sub_err[non_star] < margins_s[non_star]).all().item()
        )
        teacher_top1_matches = bool(finite_eval and int(torch.argmax(z_t).item()) == v_star)

        if finite_eval:
            osc = eval_logit_oscillation_certs(z_t, z_s)
            actual_single_err = (z_s - z_t).abs()
            # ZERO hidden comparison tolerance: all FP64 rounding is strictly inside total_single_bound & pair_err!
            single_violations = int(((~torch.isfinite(total_single_bound)) | (actual_single_err > total_single_bound)).sum().item()) if premises_valid else 0
            linf_violations = int(((not math.isfinite(eps_logit)) or bool((actual_single_err > eps_logit).any().item()))) if premises_valid else 0
            pair_violations = int(((~torch.isfinite(pair_err)) | (actual_pair_err > pair_err)).sum().item()) if premises_valid else 0
            osc_v = int(osc["violations"])
        else:
            osc = {"violations": 1}
            single_violations = 1
            linf_violations = 1
            pair_violations = 1
            osc_v = 1
        top1_violation = int(top1_margin_certified and not teacher_top1_matches)

        return {
            "z_teacher": z_t,
            "z_student": z_s,
            "eps_logit": eps_logit,
            "total_single_bound": total_single_bound,
            "pair_err": pair_err,
            "v_star": v_star,
            "top1_margin_certified": top1_margin_certified,
            "teacher_top1_matches": teacher_top1_matches,
            "premises_valid": premises_valid,
            "oscillation_certs": osc,
            "violations": premise_violations + single_violations + linf_violations + pair_violations + osc_v + top1_violation,
        }


@dataclass
class HealingGroupSpec:
    """Parameter group for O6 primal-dual local healing certification."""

    name: str
    jacobian: torch.Tensor  # [m, n_g]
    budget: float  # b_g >= 0
    norm_type: str = "l2"  # "clos_block" | "spectral" | "l2" | "linf"
    block_shape: Optional[Tuple[int, int, int]] = None  # (P, B_out, B_in) for "clos_block" / (r, c) for "spectral"


@dataclass
class HealingDiagnostics:
    """Result of ``certify_o6_primal_dual_healing`` (Lean ``o6_primal_dual_healing_lower_cert``)."""

    current_residual_l2: float
    primal_upper_lin: float
    primal_upper_nl: float
    dual_lower_lin: float
    dual_lower_nl: float
    primal_dual_gap: float
    r2_remainder: float
    diagnosis: str  # "under_healed" | "capacity_ceiling" | "near_optimal" | "inconclusive"
    dual_y: torch.Tensor
    feasible_deltas: Dict[str, torch.Tensor]
    group_dual_penalties: Dict[str, float]


def _group_dual_norm_and_subgrad(
    g_vec: torch.Tensor,
    spec: HealingGroupSpec,
) -> Tuple[float, torch.Tensor]:
    """Compute exact scale-safe dual norm ``||g||_{g,*}`` and a subgradient ``s in d||g||_{g,*}``."""
    g64 = _to_f64(g_vec)
    _validate_finite(g64, f"healing_grad[{spec.name}]")
    if spec.norm_type == "l2":
        g_max = float(g64.abs().max().item()) if g64.numel() > 0 else 0.0
        if g_max == 0.0:
            return 0.0, torch.zeros_like(g64)
        g_s = g64 / g_max
        nrm_s = float(torch.linalg.vector_norm(g_s).item())
        return nrm_s * g_max, g_s / nrm_s

    if spec.norm_type == "linf":
        nrm = float(g64.abs().sum().item())
        subg = torch.sign(g64)
        return nrm, subg

    if spec.norm_type == "spectral":
        if spec.block_shape is None or len(spec.block_shape) < 2:
            raise ValueError(f"Group {spec.name!r} with norm_type='spectral' requires block_shape=(r, c)")
        r, c = spec.block_shape[0], spec.block_shape[1]
        mat = g64.reshape(r, c)
        m_max = float(mat.abs().max().item()) if mat.numel() > 0 else 0.0
        if m_max == 0.0:
            return 0.0, torch.zeros_like(g64)
        u_s, s_s, vh_s = torch.linalg.svd(mat / m_max, full_matrices=False)
        nrm = float(s_s.sum().item()) * m_max
        # Keep EVERY strictly positive singular value (no 1e-12 truncation!)
        mask = (s_s > 0.0).to(dtype=torch.float64)
        polar = (u_s * mask.unsqueeze(0)) @ vh_s
        return nrm, polar.reshape(-1)

    if spec.norm_type == "clos_block":
        if spec.block_shape is None or len(spec.block_shape) != 3:
            raise ValueError(
                f"Group {spec.name!r} with norm_type='clos_block' requires block_shape=(P, B_out, B_in)"
            )
        p_cnt, b_out, b_in = spec.block_shape
        blks = g64.reshape(p_cnt, b_out, b_in)
        nrm_sum = 0.0
        polar_blks = torch.zeros_like(blks)
        for p in range(p_cnt):
            bp = blks[p]
            b_max = float(bp.abs().max().item()) if bp.numel() > 0 else 0.0
            if b_max == 0.0:
                continue
            u_p, s_p, vh_p = torch.linalg.svd(bp / b_max, full_matrices=False)
            nrm_sum += float(s_p.sum().item()) * b_max
            mask = (s_p > 0.0).to(dtype=torch.float64)
            polar_blks[p] = (u_p * mask.unsqueeze(0)) @ vh_p
        return nrm_sum, polar_blks.reshape(-1)

    raise ValueError(f"Unknown healing group norm_type: {spec.norm_type!r}")


def _group_primal_norm(delta_vec: torch.Tensor, spec: HealingGroupSpec) -> float:
    """Exact scale-safe primal norm ``||Delta||_g`` for verifying trust-region feasibility ``<= b_g``."""
    with _no_autocast_ctx():
        d64 = _to_f64(delta_vec)
        if not bool(torch.isfinite(d64).all().item()):
            return float("inf")
        if spec.norm_type == "l2":
            return float(_safe_vec_norm(d64).item())
        if spec.norm_type == "linf":
            return float(d64.abs().max().item()) if d64.numel() > 0 else 0.0
        if spec.norm_type == "spectral":
            if spec.block_shape is None or len(spec.block_shape) < 2:
                raise ValueError(f"Group {spec.name!r} with norm_type='spectral' requires block_shape=(r, c)")
            return _op_norm(d64.reshape(spec.block_shape[0], spec.block_shape[1]))
        if spec.norm_type == "clos_block":
            if spec.block_shape is None or len(spec.block_shape) != 3:
                raise ValueError(
                    f"Group {spec.name!r} with norm_type='clos_block' requires block_shape=(P, B_out, B_in)"
                )
            p_cnt, b_out, b_in = spec.block_shape
            blks = d64.reshape(p_cnt, b_out, b_in)
            return max((_op_norm(blks[p]) for p in range(p_cnt)), default=0.0)
        raise ValueError(f"Unknown healing group norm_type: {spec.norm_type!r}")


def _group_primal_norm_upper(delta_vec: torch.Tensor, spec: HealingGroupSpec) -> float:
    """Outward-enclosed primal norm upper bound ``||Delta||_g`` guaranteeing exact rational ``<= b_g`` (B13a!)."""
    with _no_autocast_ctx():
        if _has_ieee_subnormal_or_nonfinite(delta_vec):
            return float("inf")
        d64 = _to_f64(delta_vec)
        if not bool(torch.isfinite(d64).all().item()):
            return float("inf")
        tiny64 = _dtype_tiny(torch.float64)
        if spec.norm_type == "l2":
            n_e = d64.numel()
            nrm = float(_safe_vec_norm(d64).item())
            if nrm == 0.0:
                return 0.0
            g_f = _gamma_dtype(n_e + 4, torch.float64)
            out = nrm * (1.0 + g_f) + float(n_e + 4) * tiny64
            return out if math.isfinite(out) else float("inf")
        if spec.norm_type == "linf":
            return float(d64.abs().max().item()) if d64.numel() > 0 else 0.0
        if spec.norm_type == "spectral":
            if spec.block_shape is None or len(spec.block_shape) < 2:
                raise ValueError(f"Group {spec.name!r} with norm_type='spectral' requires block_shape=(r, c)")
            r_b, c_b = spec.block_shape[0], spec.block_shape[1]
            op_n = _op_norm(d64.reshape(r_b, c_b))
            if op_n == 0.0:
                return 0.0
            g_f = _gamma_dtype(max(r_b, c_b) + 8, torch.float64)
            out = op_n * (1.0 + g_f) + float(max(r_b, c_b) + 8) * tiny64
            return out if math.isfinite(out) else float("inf")
        if spec.norm_type == "clos_block":
            if spec.block_shape is None or len(spec.block_shape) != 3:
                raise ValueError(
                    f"Group {spec.name!r} with norm_type='clos_block' requires block_shape=(P, B_out, B_in)"
                )
            p_cnt, b_out, b_in = spec.block_shape
            blks = d64.reshape(p_cnt, b_out, b_in)
            g_f = _gamma_dtype(max(b_out, b_in) + 8, torch.float64)
            best_up = 0.0
            for p in range(p_cnt):
                op_p = _op_norm(blks[p])
                if op_p > 0.0:
                    up_p = op_p * (1.0 + g_f) + float(max(b_out, b_in) + 8) * tiny64
                    best_up = max(best_up, up_p) if math.isfinite(up_p) else float("inf")
            return best_up
        raise ValueError(f"Unknown healing group norm_type: {spec.norm_type!r}")


def _group_primal_lmo(
    grad_vec: torch.Tensor,
    spec: HealingGroupSpec,
) -> torch.Tensor:
    """Linear minimization oracle ``argmin_{||Delta||_g <= b_g} <grad, Delta>`` (exact O6 polar!)."""
    _, polar_dir = _group_dual_norm_and_subgrad(grad_vec, spec)
    return -float(spec.budget) * polar_dir


def certify_o6_primal_dual_healing(
    residual_vec: torch.Tensor,
    groups: Sequence[HealingGroupSpec],
    *,
    r2_remainder: float = 0.0,
    n_dual_steps: int = 120,
    n_primal_fw_steps: int = 80,
) -> HealingDiagnostics:
    """Certify local healing lower & upper bounds via Lean ``o6_primal_dual_healing_lower_cert``.

    1. **Dual lower bound** (valid for ANY ``||y||_2 <= 1``):
       ``L_lin = sup_{||y||_2 <= 1} (<y, r> - sum_g b_g * ||J_g^T y||_{g,*})``
       and ``L_NL = max(0, L_lin - R_2)`` (assuming supplied ``r2_remainder >= 0`` bounds
       the nonlinear Taylor remainder throughout the trust region).
    2. **Primal upper bound** via exact O6 block-polar Frank-Wolfe inside ``||Delta_g||_g <= b_g``,
       yielding ``U_lin`` and nonlinear upper bound ``U_NL = U_lin + R_2``.
    3. **Diagnosis:** distinguishes ``"under_healed"`` (using verified nonlinear upper bound ``U_NL``),
       ``"capacity_ceiling"`` (using ``L_NL``), ``"near_optimal"`` (requiring tight nonlinear bracket),
       and ``"inconclusive"`` (when the primal-dual or remainder bracket remains wide).
    """
    if _scalar_is_ieee_subnormal_or_nonfinite(r2_remainder):
        raise ValueError(f"r2_remainder must be a finite normal scalar (no IEEE subnormals/Inf/NaN), got {r2_remainder!r}")
    r2_f = _validate_finite_scalar(r2_remainder, "r2_remainder", min_val=0.0)
    if _has_ieee_subnormal_or_nonfinite(residual_vec):
        raise ValueError("residual_vec contains IEEE subnormal or non-finite values")
    for g in groups:
        if _has_ieee_subnormal_or_nonfinite(g.jacobian):
            raise ValueError(f"group[{g.name}].jacobian contains IEEE subnormal or non-finite values")
        if _scalar_is_ieee_subnormal_or_nonfinite(g.budget):
            raise ValueError(
                f"group[{g.name}].budget must be a finite normal scalar (no IEEE subnormals/Inf/NaN), got {g.budget!r}"
            )
    r64 = _to_f64(residual_vec).reshape(-1)
    _validate_finite(r64, "residual_vec")
    r_max = float(r64.abs().max().item()) if r64.numel() > 0 else 0.0
    r_norm = (float(torch.linalg.vector_norm(r64 / r_max).item()) * r_max) if r_max > 0.0 else 0.0
    m = r64.numel()
    device = r64.device

    j_list = [_to_f64(g.jacobian).to(device=device) for g in groups]
    for g, j_mat in zip(groups, j_list):
        _validate_finite(j_mat, f"group[{g.name}].jacobian")
        if j_mat.ndim != 2 or j_mat.shape[0] != m:
            raise ValueError(f"Group {g.name!r} Jacobian shape {tuple(j_mat.shape)} mismatches m={m}")
        _validate_finite_scalar(g.budget, f"group[{g.name}].budget", min_val=0.0)

    if r_norm == 0.0:
        return HealingDiagnostics(
            current_residual_l2=0.0,
            primal_upper_lin=0.0,
            primal_upper_nl=r2_f,
            dual_lower_lin=0.0,
            dual_lower_nl=0.0,
            primal_dual_gap=0.0,
            r2_remainder=r2_f,
            diagnosis="near_optimal",
            dual_y=torch.zeros_like(r64),
            feasible_deltas={g.name: torch.zeros(j.shape[1], dtype=torch.float64, device=device) for g, j in zip(groups, j_list)},
            group_dual_penalties={g.name: 0.0 for g in groups},
        )

    # --- Step 1: Primal feasible upper bound via exact O6 Frank-Wolfe ---
    deltas = [torch.zeros(j.shape[1], dtype=torch.float64, device=device) for j in j_list]
    r_cur = r64.clone()
    with _no_autocast_ctx():
        if groups:
            for _ in range(n_primal_fw_steps):
                s_list = [_group_primal_lmo(j.transpose(0, 1) @ r_cur, g) for g, j in zip(groups, j_list)]
                d_r = torch.zeros_like(r_cur)
                for j_mat, s_g, del_g in zip(j_list, s_list, deltas):
                    d_r = d_r + j_mat @ (s_g - del_g)
                dr_max = float(d_r.abs().max().item()) if d_r.numel() > 0 else 0.0
                if dr_max == 0.0 or not math.isfinite(dr_max):
                    break
                dr_s = d_r / dr_max
                dr_s_norm_sq = float((dr_s * dr_s).sum().item())
                if dr_s_norm_sq <= 0.0 or not math.isfinite(dr_s_norm_sq):
                    break
                gamma = float(max(0.0, min(1.0, -((r_cur / dr_max) * dr_s).sum().item() / dr_s_norm_sq)))
                if gamma <= 1e-14:
                    break
                for idx in range(len(deltas)):
                    deltas[idx] = (1.0 - gamma) * deltas[idx] + gamma * s_list[idx]
                r_cur = r_cur + gamma * d_r

        u64 = _dtype_unit_roundoff(torch.float64)
        tiny64 = _dtype_tiny(torch.float64)

        # Enforce strict outward-enclosed primal feasibility ||deltas[idx]||_g <= b_g (exact rational safe, B13a!)
        for idx, g in enumerate(groups):
            b_g = float(g.budget)
            if b_g == 0.0:
                deltas[idx] = torch.zeros_like(deltas[idx])
                continue
            for _attempt in range(4):
                p_nrm_up = _group_primal_norm_upper(deltas[idx], g)
                if math.isfinite(p_nrm_up) and p_nrm_up <= b_g:
                    break
                if math.isfinite(p_nrm_up) and p_nrm_up > 0.0:
                    backoff = max(32.0 * u64, _gamma_dtype(deltas[idx].numel() + 8, torch.float64))
                    shrink = (b_g / p_nrm_up) * max(0.0, 1.0 - float(2 ** _attempt) * backoff)
                    deltas[idx] = deltas[idx] * shrink
                else:
                    deltas[idx] = torch.zeros_like(deltas[idx])
                    break
            if not (math.isfinite(_group_primal_norm_upper(deltas[idx], g)) and _group_primal_norm_upper(deltas[idx], g) <= b_g):
                deltas[idx] = torch.zeros_like(deltas[idx])

        # Independently reconstruct residual r + sum_g J_g Delta_g AND outward-enclose FP64 rounding!
        r_recon = r64.clone()
        abs_accum = r64.abs()
        err_vec = torch.zeros_like(r64)
        n_grp = len(groups)
        for j_mat, del_g in zip(j_list, deltas):
            jd = j_mat @ del_g
            r_recon = r_recon + jd
            abs_jd = j_mat.abs() @ del_g.abs()
            abs_accum = abs_accum + abs_jd
            n_col = int(j_mat.shape[1])
            g_mv = _gamma_dtype(n_col + 2, torch.float64)
            err_vec = err_vec + g_mv * abs_jd + float(n_col + 2) * tiny64
        g_sum = _gamma_dtype(n_grp + 2, torch.float64)
        err_vec = err_vec + g_sum * abs_accum + float(n_grp + 2) * tiny64

        r_recon_norm = float(_safe_vec_norm(r_recon).item())
        err_recon_norm = float(_safe_vec_norm(err_vec).item())
        g_m_norm = _gamma_dtype(m + 8, torch.float64)
        if not math.isfinite(g_m_norm):
            primal_upper = float("inf")
        else:
            primal_upper = (r_recon_norm + err_recon_norm) * (1.0 + g_m_norm) + float(m + 8) * tiny64
            if not math.isfinite(primal_upper):
                primal_upper = float("inf")
            # Zero-step feasible baseline ||r||_2 is always a valid upper bound (dimension-aware, B13a!)
            r_upper_0 = r_norm * (1.0 + g_m_norm) + float(m + 8) * tiny64
            if math.isfinite(r_upper_0) and r_upper_0 < primal_upper:
                primal_upper = r_upper_0
                deltas = [torch.zeros_like(d) for d in deltas]
                r_recon = r64.clone()

        # --- Step 2: Dual lower bound via projected subgradient ascent on ||y||_2 <= 1 ---
        def eval_dual(y_vec: torch.Tensor) -> Tuple[float, torch.Tensor, Dict[str, float]]:
            val = float((y_vec * r64).sum().item())
            subg = r64.clone()
            penalties: Dict[str, float] = {}
            for g, j_mat in zip(groups, j_list):
                jt_y = j_mat.transpose(0, 1) @ y_vec
                d_nrm, d_sub = _group_dual_norm_and_subgrad(jt_y, g)
                pen = float(g.budget) * d_nrm
                penalties[g.name] = pen
                val -= pen
                if g.budget > 0.0:
                    subg = subg - float(g.budget) * (j_mat @ d_sub)
            return val, subg, penalties

        init_ys = [(r64 / r_max) / float(torch.linalg.vector_norm(r64 / r_max).item())]
        rc_max = float(r_recon.abs().max().item()) if r_recon.numel() > 0 else 0.0
        if rc_max > 0.0 and math.isfinite(rc_max):
            init_ys.append((r_recon / rc_max) / float(torch.linalg.vector_norm(r_recon / rc_max).item()))

        best_dual = 0.0
        best_y = torch.zeros_like(r64)
        best_penalties: Dict[str, float] = {g.name: 0.0 for g in groups}

        for y0 in init_ys:
            y = y0.clone()
            for t in range(n_dual_steps):
                val, subg, pens = eval_dual(y)
                if val > best_dual:
                    best_dual = val
                    best_y = y.clone()
                    best_penalties = pens
                s_max = float(subg.abs().max().item()) if subg.numel() > 0 else 0.0
                if s_max == 0.0 or not math.isfinite(s_max):
                    break
                snorm = float(torch.linalg.vector_norm(subg / s_max).item()) * s_max
                lr = 0.5 / math.sqrt(float(t + 1))
                y = y + (lr / snorm) * subg
                ynorm = float(_safe_vec_norm(y).item())
                if ynorm > 1.0:
                    y = y / ynorm

        # Enforce strict outward-enclosed ||best_y||_2 <= 1 and Higham-enclosed J^T y dual lower bound (B13a!)
        g_ynrm = _gamma_dtype(m + 4, torch.float64)
        for _attempt in range(4):
            by_raw = float(_safe_vec_norm(best_y).item())
            by_up = by_raw * (1.0 + g_ynrm) + float(m + 4) * tiny64 if by_raw > 0.0 else 0.0
            if math.isfinite(by_up) and by_up <= 1.0:
                break
            if math.isfinite(by_up) and by_up > 0.0:
                best_y = best_y / (by_up * (1.0 + float(2 ** _attempt) * max(16.0 * u64, g_ynrm)))
            else:
                best_y = torch.zeros_like(best_y)
                break
        by_chk = float(_safe_vec_norm(best_y).item())
        if (
            _has_ieee_subnormal_or_nonfinite(best_y)
            or _has_ieee_subnormal_or_nonfinite(r64)
            or any(_has_ieee_subnormal_or_nonfinite(jm) for jm in j_list)
            or (by_chk > 0.0 and by_chk * (1.0 + g_ynrm) + float(m + 4) * tiny64 > 1.0)
        ):
            best_y = torch.zeros_like(best_y)
            best_penalties = {g.name: 0.0 for g in groups}
            best_dual = 0.0
        else:
            g_mv_m = _gamma_dtype(m + 2, torch.float64)
            dot_raw = float((best_y * r64).sum().item())
            dot_abs = float((best_y.abs() * r64.abs()).sum().item())
            dot_lower = dot_raw - (g_mv_m * dot_abs + float(m + 2) * tiny64)
            pen_total_upper = 0.0
            enclosed_penalties: Dict[str, float] = {}
            for g, j_mat in zip(groups, j_list):
                jt_y = j_mat.transpose(0, 1) @ best_y
                abs_jt_y = j_mat.abs().transpose(0, 1) @ best_y.abs()
                e_vec = g_mv_m * abs_jt_y + float(m + 2) * tiny64
                d_nrm_raw, _ = _group_dual_norm_and_subgrad(jt_y, g)
                n_c = jt_y.numel()
                if g.norm_type == "l2":
                    e_dual = float(_safe_vec_norm(e_vec).item())
                    g_dn = _gamma_dtype(n_c + 4, torch.float64)
                elif g.norm_type == "linf":
                    e_dual = float(e_vec.abs().sum().item())
                    g_dn = _gamma_dtype(n_c + 4, torch.float64)
                elif g.norm_type == "spectral":
                    assert g.block_shape is not None
                    r_b, c_b = g.block_shape[0], g.block_shape[1]
                    e_dual = math.sqrt(float(min(r_b, c_b))) * float(_safe_vec_norm(e_vec).item())
                    g_dn = _gamma_dtype(r_b * c_b + max(r_b, c_b) + 8, torch.float64)
                elif g.norm_type == "clos_block":
                    assert g.block_shape is not None
                    p_cnt, b_o, b_i = g.block_shape
                    e_blks = e_vec.reshape(p_cnt, b_o * b_i)
                    e_dual = math.sqrt(float(min(b_o, b_i))) * float(_safe_vec_norm(e_blks, dim=1).sum().item())
                    g_dn = _gamma_dtype(b_o * b_i + max(b_o, b_i) + 8, torch.float64)
                else:
                    raise ValueError(f"Unknown healing group norm_type: {g.norm_type!r}")
                d_nrm_upper = (
                    (d_nrm_raw + e_dual) * (1.0 + g_dn) + float(n_c + 8) * tiny64
                    if (math.isfinite(d_nrm_raw) and math.isfinite(e_dual) and math.isfinite(g_dn))
                    else float("inf")
                )
                pen_up = _safe_pos_prod_upper_scalar(float(g.budget), d_nrm_upper)
                enclosed_penalties[g.name] = pen_up
                pen_total_upper = (
                    pen_total_upper + pen_up
                    if (math.isfinite(pen_total_upper) and math.isfinite(pen_up))
                    else float("inf")
                )
            best_penalties = enclosed_penalties
            sum_guard = _gamma_dtype(n_grp + 8, torch.float64) * (abs(dot_lower) + pen_total_upper) + float(n_grp + 8) * tiny64
            if math.isfinite(dot_lower) and math.isfinite(pen_total_upper) and math.isfinite(sum_guard):
                best_dual = max(0.0, dot_lower - pen_total_upper - sum_guard)
            else:
                best_dual = 0.0

    dual_lower_lin = max(0.0, best_dual)
    dual_lower_nl = max(0.0, dual_lower_lin - r2_f)
    primal_upper_nl = primal_upper + r2_f
    gap = max(0.0, primal_upper - dual_lower_lin)

    # Actionable 4-way healing diagnosis with ALL 4 regimes mutually reachable (B13a!):
    #   1. under_healed: verified >15% nonlinear residual reduction attainable inside O6 budget
    #   2. capacity_ceiling: dual lower bound proves >85% of residual is strictly irreducible
    #   3. near_optimal: tight nonlinear bracket (<=25%) with <=15% attainable reduction & <=85% floor
    #   4. inconclusive: wide primal-dual or nonlinear remainder bracket
    rel_nl_improvement = (r_norm - primal_upper_nl) / r_norm
    rel_nl_floor = dual_lower_nl / r_norm
    rel_nl_bracket = (primal_upper_nl - dual_lower_nl) / r_norm
    if rel_nl_improvement > 0.15:
        diagnosis = "under_healed"
    elif rel_nl_floor > 0.85:
        diagnosis = "capacity_ceiling"
    elif rel_nl_bracket <= 0.25:
        diagnosis = "near_optimal"
    else:
        diagnosis = "inconclusive"

    return HealingDiagnostics(
        current_residual_l2=r_norm,
        primal_upper_lin=primal_upper,
        primal_upper_nl=primal_upper_nl,
        dual_lower_lin=dual_lower_lin,
        dual_lower_nl=dual_lower_nl,
        primal_dual_gap=gap,
        r2_remainder=r2_f,
        diagnosis=diagnosis,
        dual_y=best_y,
        feasible_deltas={g.name: del_g for g, del_g in zip(groups, deltas)},
        group_dual_penalties=best_penalties,
    )


def eval_mixed_secant_remote_cert(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    omega: torch.Tensor,
    page_members: Sequence[Sequence[int]],
    opened_pages: Sequence[int],
    omitted_pages: Sequence[int],
    *,
    u_null: float,
    tau: float,
    secant_rank: int = 2,
) -> Dict[str, Any]:
    """Exact FP64 Lean ``paged_mixed_secant_remote_cert`` evaluator with strict premise checks.

    Enforces positive priors ``omega > 0``, finite inputs, nonempty valid disjoint partition
    covering ``0..N-1``, valid disjoint ``opened_pages`` / ``omitted_pages`` indices, common
    exponential shift ``M`` preventing overflow, and exact ``expm1`` endpoint chord secant
    slope for every ``hi > lo`` (matching Lean ``secantSlope`` with zero midpoint substitution).
    """
    if _scalar_is_ieee_subnormal_or_nonfinite(u_null):
        raise ValueError(f"u_null must be a finite normal scalar (no IEEE subnormals/Inf/NaN), got {u_null!r}")
    if _scalar_is_ieee_subnormal_or_nonfinite(tau):
        raise ValueError(f"tau must be a finite normal scalar (no IEEE subnormals/Inf/NaN), got {tau!r}")
    u_null_f = _validate_finite_scalar(u_null, "u_null", min_val=0.0, strict_min=True)
    tau_f = _validate_finite_scalar(tau, "tau", min_val=0.0)
    rank_i = _validate_int_scalar(secant_rank, "secant_rank", min_val=0)

    q64 = _to_f64(q)
    k64 = _to_f64(k)
    v64 = _to_f64(v)
    om64 = _to_f64(omega)
    for ten, nm in ((q64, "q"), (k64, "k"), (v64, "v"), (om64, "omega")):
        _validate_finite(ten, nm)
    if q64.ndim != 1 or k64.ndim != 2 or v64.ndim != 2 or om64.ndim != 1:
        raise ValueError("Expected q:[d_k], k:[N, d_k], v:[N, d_v], omega:[N]")
    n_rec, d_k = k64.shape
    if n_rec == 0 or q64.shape[0] != d_k or v64.shape[0] != n_rec or om64.shape[0] != n_rec:
        raise ValueError("Incompatible shapes for (q, k, v, omega)")
    if bool((om64 <= 0.0).any().item()):
        raise ValueError("All prior weights omega must be strictly positive (> 0)")

    # Validate page_members is a nonempty exact disjoint partition covering 0..n_rec-1
    n_pages = len(page_members)
    if n_pages == 0:
        raise ValueError("page_members must be non-empty")
    seen_rec: set[int] = set()
    clean_pages: List[List[int]] = []
    for p_idx, mems in enumerate(page_members):
        if len(mems) == 0:
            raise ValueError(f"page_members[{p_idx}] must be non-empty")
        pg_list: List[int] = []
        for idx in mems:
            idx_i = _validate_int_scalar(idx, f"page_members[{p_idx}]", min_val=0, max_val=n_rec - 1)
            if idx_i in seen_rec:
                raise ValueError(f"Record index {idx_i} appears more than once across page_members")
            seen_rec.add(idx_i)
            pg_list.append(idx_i)
        clean_pages.append(pg_list)
    if len(seen_rec) != n_rec:
        missing = sorted(set(range(n_rec)) - seen_rec)
        raise ValueError(f"page_members does not cover all {n_rec} records (missing {missing[:8]})")

    open_set: set[int] = set()
    for p in opened_pages:
        open_set.add(_validate_int_scalar(p, "opened_pages entry", min_val=0, max_val=n_pages - 1))
    omit_set: set[int] = set()
    for p in omitted_pages:
        omit_set.add(_validate_int_scalar(p, "omitted_pages entry", min_val=0, max_val=n_pages - 1))
    if open_set & omit_set:
        raise ValueError("opened_pages and omitted_pages must be disjoint")

    def _secant_slope_logw_shifted(log_w: float, lo: float, hi: float, shift: float) -> float:
        if hi > lo:
            # W_p * (exp(hi - M) - exp(lo - M)) / (hi - lo) = exp((log_w + hi) - M) * (-expm1(lo - hi)) / (hi - lo)
            arg = (log_w + hi) - shift
            if arg < -745.0:
                return 0.0
            return math.exp(arg) * (-math.expm1(lo - hi)) / (hi - lo)
        arg = (log_w + lo) - shift
        return 0.0 if arg < -745.0 else math.exp(arg)

    def _secant_chord_logw_shifted(log_w: float, lo: float, hi: float, m: float, shift: float) -> float:
        arg_lo = (log_w + lo) - shift
        base = 0.0 if arg_lo < -745.0 else math.exp(arg_lo)
        if hi > lo:
            return base + _secant_slope_logw_shifted(log_w, lo, hi, shift) * (m - lo)
        return base

    with _no_autocast_ctx():
        u64 = _dtype_unit_roundoff(torch.float64)
        tiny64 = _dtype_tiny(torch.float64)

        def _fail_closed_secant(
            yd: Optional[torch.Tensor] = None,
            lk: float = 0.0,
            zk: float = 0.0,
            zsk: float = 0.0,
            ud: float = float("inf"),
        ) -> Dict[str, Any]:
            nan_v = torch.full((v64.shape[1],), float("nan"), dtype=torch.float64, device=v64.device)
            return {
                "y_dense": nan_v if yd is None else yd,
                "y_mixed": nan_v,
                "actual_l2": float("inf"),
                "eps_r": float("inf"),
                "L_keep": lk,
                "Z_keep": zk,
                "Z_sec_keep": zsk,
                "U_D": ud,
                "valid": False,
            }

        if (
            _has_ieee_subnormal_or_nonfinite(q)
            or _has_ieee_subnormal_or_nonfinite(k)
            or _has_ieee_subnormal_or_nonfinite(v)
            or _has_ieee_subnormal_or_nonfinite(omega)
            or _outside_safe_normal_envelope(q64, lo=1.0e-70, hi=1.0e70)
            or _outside_safe_normal_envelope(k64, lo=1.0e-70, hi=1.0e70)
            or (tau_f > 0.0 and (tau_f < 1.0e-70 or tau_f > 1.0e70))
        ):
            return _fail_closed_secant()

        v_scale = float(v64.abs().max().item()) if v64.numel() > 0 else 0.0
        if (not math.isfinite(v_scale)) or (v_scale > 0.0 and (v_scale < 1.0e-250 or v_scale > 1.0e250)):
            return _fail_closed_secant()
        v_u = (v64 / v_scale) if v_scale > 0.0 else v64

        scores_all = tau_f * (k64 @ q64)
        if not bool(torch.isfinite(scores_all).all().item()):
            return _fail_closed_secant()

        # Scale-safe frexp prior log-ratios BEFORE taking log so huge common priors
        # (e.g. omega = 2^800 * (1, 1 + 2^-44)) preserve all 53 mantissa bits (B13b)!
        m_om, e_om = torch.frexp(om64)
        j_om_max = int(torch.argmax(om64).item())
        m_om_max = float(m_om[j_om_max].item())
        e_om_max = int(e_om[j_om_max].item())
        de_om = e_om - e_om_max  # <= 0 everywhere
        near_one_om = (de_om == 0) | ((de_om == -1) & (m_om >= m_om_max))
        num_om = torch.where(de_om == 0, m_om - m_om_max, 0.5 * m_om - m_om_max)
        log_om_near = torch.log1p(torch.where(near_one_om, num_om / m_om_max, torch.zeros_like(m_om)))
        log_om_far = torch.log(m_om / m_om_max) + de_om.to(torch.float64) * math.log(2.0)
        log_om_rel = torch.where(near_one_om, log_om_near, log_om_far)
        delta_log_om = torch.where(
            near_one_om,
            4.0 * u64 * log_om_rel.abs(),
            4.0 * u64 * (log_om_rel.abs() + 1.0),
        )

        m_u, e_u = math.frexp(u_null_f)
        de_u = e_u - e_om_max
        if de_u == 0:
            log_u_rel_om = math.log1p((m_u - m_om_max) / m_om_max)
            delta_log_u = 4.0 * u64 * abs(log_u_rel_om)
        elif de_u == -1 and m_u >= m_om_max:
            log_u_rel_om = math.log1p((0.5 * m_u - m_om_max) / m_om_max)
            delta_log_u = 4.0 * u64 * abs(log_u_rel_om)
        elif de_u == 1 and m_u <= m_om_max:
            log_u_rel_om = math.log1p((2.0 * m_u - m_om_max) / m_om_max)
            delta_log_u = 4.0 * u64 * abs(log_u_rel_om)
        else:
            log_u_rel_om = math.log(m_u / m_om_max) + float(de_u) * math.log(2.0)
            delta_log_u = 4.0 * u64 * (abs(log_u_rel_om) + 1.0)

        # Subtract a common score reference k_ref BEFORE combining with log_om_rel so huge common
        # scores (e.g. k=(2^54, 2^54)) NEVER erase prior distinctions like log(2) (B13b)!
        j_ref = int(torch.argmax(scores_all).item())
        k_ref = k64[j_ref]
        s_ref = float(scores_all[j_ref].item())
        k_rel = k64 - k_ref.unsqueeze(0)
        scores_rel = tau_f * (k_rel @ q64)
        g_dk = _gamma_dtype(d_k + 3, torch.float64)
        q_abs = q64.abs()
        k_diff_err = torch.where(
            k64 == k_ref.unsqueeze(0),
            torch.zeros_like(k64),
            u64 * (k64.abs() + k_ref.abs().unsqueeze(0)),
        )
        delta_s_rel = tau_f * (g_dk * (k_rel.abs() @ q_abs) + (k_diff_err @ q_abs)) + float(d_k + 3) * tiny64
        delta_s_ref = tau_f * g_dk * float((k_ref.abs() @ q_abs).item()) + float(d_k + 3) * tiny64

        log_weights_rel = log_om_rel + scores_rel
        log_u_null_rel = log_u_rel_om - s_ref
        if not (
            bool(torch.isfinite(scores_rel).all().item())
            and bool(torch.isfinite(delta_s_rel).all().item())
            and bool(torch.isfinite(log_om_rel).all().item())
            and bool(torch.isfinite(delta_log_om).all().item())
            and bool(torch.isfinite(log_weights_rel).all().item())
            and math.isfinite(log_u_null_rel)
            and math.isfinite(delta_s_ref)
            and math.isfinite(delta_log_u)
        ):
            return _fail_closed_secant()

        q_norm = float(_safe_vec_norm(q64).item())
        m_v_u = float(_safe_vec_norm(v_u, dim=1).max().item())

        # Combine frexp-normalized log(omega / omega_max) + shifted relative scores BEFORE exp shift
        m_shift = max(log_u_null_rel, float(log_weights_rel.max().item()))
        page_pre: List[Dict[str, Any]] = []
        for p_idx, mems in enumerate(clean_pages):
            idx_t = torch.tensor(mems, dtype=torch.long, device=k64.device)
            om_p = om64[idx_t]
            j_p_max = int(torch.argmax(om_p).item())
            om_p_max = float(om_p[j_p_max].item())
            om_p_norm = om_p / om_p_max
            om_p_sum = float(om_p_norm.sum().item())
            log_w_p = float(log_om_rel[idx_t[j_p_max]].item()) + math.log(om_p_sum)
            pi_p = om_p_norm / om_p_sum  # full 53-bit normalized prior weights in (0, 1], sum == 1
            k_p_rel = k_rel[idx_t]
            v_p_u = v_u[idx_t]
            k_bar_rel = (pi_p.unsqueeze(1) * k_p_rel).sum(dim=0)
            v_bar_u = (pi_p.unsqueeze(1) * v_p_u).sum(dim=0)
            ball_r = float(_safe_vec_norm(k_p_rel - k_bar_rel.unsqueeze(0), dim=1).max().item())
            k_lo_rel = k_p_rel.min(dim=0).values
            k_hi_rel = k_p_rel.max(dim=0).values
            m_c = tau_f * float((q64 @ k_bar_rel).item())
            ball_delta = tau_f * q_norm * ball_r
            box_lo = tau_f * float((torch.where(q64 >= 0.0, q64 * k_lo_rel, q64 * k_hi_rel)).sum().item())
            box_hi = tau_f * float((torch.where(q64 >= 0.0, q64 * k_hi_rel, q64 * k_lo_rel)).sum().item())
            delta_p = max(
                float(delta_s_rel[idx_t].max().item()),
                tau_f * g_dk * float((q_abs @ k_bar_rel.abs()).item()) + float(d_k + 3) * tiny64,
            ) + float(delta_log_om[idx_t].max().item())
            s_lo = min(m_c, max(box_lo, m_c - ball_delta)) - delta_p
            s_hi = max(m_c, min(box_hi, m_c + ball_delta)) + delta_p
            m_shift = max(m_shift, log_w_p + s_hi)
            page_pre.append({
                "p_idx": p_idx,
                "idx_t": idx_t,
                "pi_p": pi_p,
                "log_w_p": log_w_p,
                "k_p_rel": k_p_rel,
                "v_p_u": v_p_u,
                "k_bar_rel": k_bar_rel,
                "v_bar_u": v_bar_u,
                "m_c": m_c,
                "s_lo": s_lo,
                "s_hi": s_hi,
            })

        if not math.isfinite(m_shift):
            return _fail_closed_secant()

        # Fail closed when score or log-prior rounding prevents reliable certification (B13b!)
        max_delta_s_rel = float((delta_s_rel + delta_log_om).max().item())
        u_null_active = (log_u_null_rel + delta_s_ref + delta_log_u) > (m_shift - 700.0)
        eff_score_uncert = max(max_delta_s_rel, (delta_s_ref + delta_log_u) if u_null_active else 0.0)
        if (not math.isfinite(eff_score_uncert)) or eff_score_uncert > 1.0e-7:
            return _fail_closed_secant()

        arg_null = log_u_null_rel - m_shift
        u_null_s = 0.0 if arg_null < -745.0 else math.exp(arg_null)
        weights_all_s = torch.exp(log_weights_rel - m_shift)
        z_dense_s = u_null_s + float(weights_all_s.sum().item())
        if (not math.isfinite(z_dense_s)) or z_dense_s < 1.0e-295:
            return _fail_closed_secant()
        y_dense_u = (weights_all_s.unsqueeze(1) * v_u).sum(dim=0) / z_dense_s
        y_dense = y_dense_u * v_scale

        z_keep_exact = u_null_s
        z_sec_keep = u_null_s
        l_keep = u_null_s
        num_mixed_u = torch.zeros(v64.shape[1], dtype=torch.float64, device=v64.device)
        e_sec_tail = 0.0
        e_spec_tail = 0.0
        u_d_omit = 0.0
        underflow_risk = False

        for pp in page_pre:
            p_idx = pp["p_idx"]
            log_w_p = pp["log_w_p"]
            u_sec_w = _secant_chord_logw_shifted(log_w_p, pp["s_lo"], pp["s_hi"], pp["m_c"], m_shift)
            b_slope_w = _secant_slope_logw_shifted(log_w_p, pp["s_lo"], pp["s_hi"], m_shift)

            if p_idx in omit_set:
                if u_sec_w == 0.0 and ((log_w_p + pp["s_hi"]) - m_shift) > -745.0:
                    underflow_risk = True
                u_d_omit += u_sec_w
                continue

            w_p_exact = weights_all_s[pp["idx_t"]]
            z_p_exact = float(w_p_exact.sum().item())
            z_keep_exact += z_p_exact

            if p_idx in open_set:
                z_sec_keep += z_p_exact
                l_keep += z_p_exact
                num_mixed_u = num_mixed_u + (w_p_exact.unsqueeze(1) * pp["v_p_u"]).sum(dim=0)
            else:
                cov_norm = (pp["pi_p"].unsqueeze(1) * pp["v_p_u"]).transpose(0, 1) @ (pp["k_p_rel"] - pp["k_bar_rel"].unsqueeze(0))
                cov_amax = float(cov_norm.abs().max().item()) if cov_norm.numel() > 0 else 0.0
                if cov_amax == 0.0 or not math.isfinite(cov_amax):
                    cov_lr_norm = torch.zeros_like(cov_norm)
                    eta_c_norm = 0.0 if cov_amax == 0.0 else float("inf")
                else:
                    u_c, s_c, vh_c = torch.linalg.svd(cov_norm / cov_amax, full_matrices=False)
                    r_eff = min(rank_i, int(s_c.numel()))
                    if r_eff > 0:
                        cov_lr_norm = ((u_c[:, :r_eff] * s_c[:r_eff].unsqueeze(0)) @ vh_c[:r_eff, :]) * cov_amax
                    else:
                        cov_lr_norm = torch.zeros_like(cov_norm)
                    eta_c_norm = _op_norm(cov_norm - cov_lr_norm)
                arg_mc = (log_w_p + pp["m_c"]) - m_shift
                exp_mc_w = 0.0 if arg_mc < -745.0 else math.exp(arg_mc)
                z_sec_keep += u_sec_w
                l_keep += exp_mc_w
                num_mixed_u = num_mixed_u + u_sec_w * pp["v_bar_u"] + tau_f * b_slope_w * (cov_lr_norm @ q64)
                e_sec_tail += max(0.0, u_sec_w - exp_mc_w)
                e_spec_tail += b_slope_w * eta_c_norm

        # Fail closed on subnormal / unrecoverable underflow in denominators!
        if (
            underflow_risk
            or (not math.isfinite(z_sec_keep))
            or z_sec_keep < 1.0e-295
            or (not math.isfinite(l_keep))
            or l_keep < 1.0e-295
        ):
            return _fail_closed_secant(yd=y_dense, lk=l_keep, zk=z_keep_exact, zsk=z_sec_keep, ud=u_d_omit)

        y_mixed_u = num_mixed_u / z_sec_keep
        y_mixed = y_mixed_u * v_scale
        score_fp_pad_u = 2.0 * m_v_u * math.expm1(2.0 * eff_score_uncert)
        eps_r_raw_u = (
            (2.0 * m_v_u * e_sec_tail + tau_f * q_norm * e_spec_tail) / z_sec_keep
            + 2.0 * m_v_u * u_d_omit / (l_keep + u_d_omit)
            + score_fp_pad_u
        )
        if v_scale == 0.0:
            eps_r = 64.0 * tiny64
        else:
            eps_r_u = eps_r_raw_u * (1.0 + 32.0 * u64) + 32.0 * u64 * m_v_u + 64.0 * tiny64
            eps_r = _safe_pos_prod_upper_scalar(eps_r_u, v_scale)
        actual_l2 = float(_safe_vec_norm(y_mixed - y_dense).item())
        all_fin = (
            bool(torch.isfinite(y_dense).all().item())
            and bool(torch.isfinite(y_mixed).all().item())
            and math.isfinite(eps_r)
            and math.isfinite(actual_l2)
            and math.isfinite(l_keep)
            and math.isfinite(z_keep_exact)
            and math.isfinite(z_sec_keep)
            and math.isfinite(u_d_omit)
        )
        tol_z = 64.0 * u64 * max(abs(l_keep), abs(z_keep_exact), abs(z_sec_keep), tiny64)
        valid = (
            all_fin
            and (0.0 < l_keep)
            and (l_keep <= z_keep_exact + tol_z)
            and (z_keep_exact <= z_sec_keep + tol_z)
            and (0.0 <= u_d_omit + tol_z)
            and (actual_l2 <= eps_r)
        )
        return {
            "y_dense": y_dense,
            "y_mixed": y_mixed,
            "actual_l2": actual_l2,
            "eps_r": eps_r if all_fin else float("inf"),
            "L_keep": l_keep,
            "Z_keep": z_keep_exact,
            "Z_sec_keep": z_sec_keep,
            "U_D": u_d_omit,
            "valid": valid,
        }


@dataclass
class MasterTransportCertificate:
    """A posteriori finite-precision transport certificate & independent local macro-block evaluator.

    Separates:
      1. **Verified a posteriori probe certificates** (with validated FP rounding & non-isometry
         enclosures inside ``eps_logit_max`` and ZERO hidden comparison tolerance):
         single-logit bounds, uniform ``eps_logit_max``, Top-1 margin preservation,
         exact oscillation CE/TV/KL bounds, and strict paged-retrieval ``all_certified`` +
         attention output perturbation bounds ``macro_retrieval_out_bounds``.
      2. **Independent local macro-block intertwining diagnostics**:
         ``macro_defects[m] = max ||F_{S,m}(P h_{T,m}) - P F_{T,m}(h_{T,m})||_2``, evaluated by
         running each student macro-block directly on the projected teacher input ``P h_{T,m}``.
      3. **Explicit obligation scope**: ``discharged_obligations`` vs ``unverified_obligations``
         (compositional Lipschitz unroll is discharged ONLY when externally verified Lipschitz
         constants ``verified_macro_lipschitz`` are supplied; O6 drift and integer rails are
         discharged by their dedicated certifiers).
    """

    e0_embed: float
    macro_defects: List[float]  # independent local intertwining defects ||F_S(P h_T) - P F_T(h_T)||_2
    macro_observed_errors: List[float]  # observed end-to-end trajectory discrepancies ||h_{S,m+1} - P h_{T,m+1}||_2
    macro_lipschitz: Optional[List[float]]  # externally verified Lipschitz constants if supplied, else None
    eps_h_unrolled: Optional[float]  # verified compositional budget ONLY when macro_lipschitz supplied
    compositional_budget_verified: bool
    actual_h_err_max: float
    actual_h_norm_err_max: float
    eps_r_max: float
    retrieval_all_certified: bool
    macro_retrieval_eps_r: List[float]
    macro_retrieval_out_bounds: List[float]
    eps_logit_max: float
    oscillation_certs: Dict[str, Any]
    top1_agreement: float
    top1_certified_fraction: float
    all_certificates_valid: bool
    total_violations: int
    discharged_obligations: List[str] = field(default_factory=list)
    unverified_obligations: List[str] = field(default_factory=list)


def _validate_retrieval_cert_dict(
    cert_d: Any,
    *,
    expected_mode: Optional[str],
    page_open_tol: Optional[float],
    expected_grid_shape: Optional[Tuple[int, int, int]] = None,
) -> Tuple[bool, float]:
    """Strictly validate a retrieval certificate dict against configured execution mode (B3).

    Enforces:
      - ``cert_d`` is a dict with explicit ``mode`` matching ``expected_mode`` (when configured).
      - Explicit ``all_certified`` boolean key strictly equal to ``True``.
      - Explicit ``eps_r_max`` finite nonnegative scalar.
      - For ``paged_secant`` (or whenever ``tol_satisfied`` is supplied): ``tol_satisfied`` strictly ``True``,
        and ``eps_r_max <= page_open_tol`` when configured.
      - For ``paged_secant`` (or whenever ``eps_r`` grid is supplied): EVERY grid element finite and ``>= 0.0``,
        matching ``expected_grid_shape`` when provided, and consistent with ``eps_r_max >= grid.max()``.
      - Any supplied ``eps_r_fp_max`` / ``eps_r_analytical_max`` finite and ``>= 0.0``.
    """
    if not isinstance(cert_d, dict):
        return False, float("inf")

    mode_m = cert_d.get("mode", None)
    if expected_mode in ("exact", "anchor_exact", "paged_secant"):
        if mode_m != expected_mode:
            return False, float("inf")
    elif mode_m is None:
        return False, float("inf")

    if "all_certified" not in cert_d or not isinstance(cert_d["all_certified"], (bool, np.bool_)):
        return False, float("inf")
    if not bool(cert_d["all_certified"]):
        return False, float("inf")

    if "eps_r_max" not in cert_d:
        return False, float("inf")
    eps_max_raw = cert_d["eps_r_max"]
    if isinstance(eps_max_raw, (bool, torch.Tensor)) or _scalar_is_ieee_subnormal_or_nonfinite(eps_max_raw):
        return False, float("inf")
    try:
        eps_r_val = float(eps_max_raw)
    except (TypeError, ValueError):
        return False, float("inf")
    if (not math.isfinite(eps_r_val)) or eps_r_val < 0.0:
        return False, float("inf")

    if ("tol_satisfied" in cert_d) or (mode_m == "paged_secant"):
        if "tol_satisfied" not in cert_d or not isinstance(cert_d["tol_satisfied"], (bool, np.bool_)):
            return False, float("inf")
        if not bool(cert_d["tol_satisfied"]):
            return False, float("inf")

    u64 = _dtype_unit_roundoff(torch.float64)
    tiny64 = _dtype_tiny(torch.float64)

    if ("eps_r" in cert_d) or (mode_m == "paged_secant"):
        if "eps_r" not in cert_d or cert_d["eps_r"] is None:
            return False, float("inf")
        grid_raw = cert_d["eps_r"]
        if not isinstance(grid_raw, torch.Tensor):
            return False, float("inf")
        if _has_ieee_subnormal_or_nonfinite(grid_raw):
            return False, float("inf")
        grid_t = _to_f64(grid_raw)
        if expected_grid_shape is not None and tuple(grid_t.shape) != expected_grid_shape:
            return False, float("inf")
        if grid_t.numel() > 0:
            ok_grid = torch.isfinite(grid_t).all() & (grid_t >= 0.0).all()
            if not bool(ok_grid.item()):
                return False, float("inf")
            g_max = float(grid_t.max().item())
            if eps_r_val + 64.0 * u64 * max(eps_r_val, g_max) + 64.0 * tiny64 < g_max:
                return False, float("inf")
            eps_r_val = max(eps_r_val, g_max)

    # Require eps_r_max to enclose BOTH auxiliary maxima (eps_r_fp_max AND eps_r_analytical_max, B3!)
    for aux_key in ("eps_r_fp_max", "eps_r_analytical_max"):
        if aux_key in cert_d and cert_d[aux_key] is not None:
            aux_raw = cert_d[aux_key]
            if isinstance(aux_raw, (bool, torch.Tensor)) or _scalar_is_ieee_subnormal_or_nonfinite(aux_raw):
                return False, float("inf")
            try:
                aux_v = float(aux_raw)
            except (TypeError, ValueError):
                return False, float("inf")
            if (not math.isfinite(aux_v)) or aux_v < 0.0:
                return False, float("inf")
            if eps_r_val + 64.0 * u64 * max(eps_r_val, aux_v) + 64.0 * tiny64 < aux_v:
                return False, float("inf")
            eps_r_val = max(eps_r_val, aux_v)

    # Validate final effective maximum against page_open_tol AFTER all upward corrections (B3!)
    if page_open_tol is not None:
        if _scalar_is_ieee_subnormal_or_nonfinite(page_open_tol):
            return False, float("inf")
        tol_f = float(page_open_tol)
        if (not math.isfinite(tol_f)) or tol_f < 0.0 or eps_r_val > tol_f:
            return False, float("inf")

    return True, eps_r_val


def _lm_head_fp_enclosure(
    h_post: torch.Tensor,
    w_raw: torch.Tensor,
    b_raw: torch.Tensor,
    exec_dtype: torch.dtype,
    dim_in: int,
    *,
    return_inf_on_invalid: bool = False,
) -> Optional[torch.Tensor]:
    """Exact finite-precision enclosure for ``fl_exec(fl_exec(W) @ fl_exec(h) + fl_exec(b)) - (W @ h + b)``.

    Explicitly bounds BOTH operand conversion errors ``|W_c - W| @ |h| + |W_c| @ |h_c - h| + |b_c - b|``
    (catching weight-amplified input subnormal flush under FP16/BF16 autocast!) AND Higham
    dot-product accumulation rounding ``gamma_{d+4}(exec_dtype) * (|W_c| @ |h_c| + |b_c|) + (d+4)*tiny``.
    Returns ``None`` (or an all-``+inf`` tensor with ZERO host syncs when ``return_inf_on_invalid=True``)
    if operands overflow ``exec_dtype`` or ``gamma`` fails closed.
    """
    g_exec = _gamma_dtype(dim_in + 4, exec_dtype)
    tiny_exec = _dtype_tiny(exec_dtype)
    if not math.isfinite(g_exec):
        if return_inf_on_invalid:
            return torch.full(
                (int(h_post.shape[0]), int(w_raw.shape[0])),
                float("inf"),
                dtype=torch.float64,
                device=h_post.device,
            )
        return None
    h_c_raw = h_post.to(dtype=exec_dtype)
    w_c_raw = w_raw.to(dtype=exec_dtype)
    b_c_raw = b_raw.to(dtype=exec_dtype)
    operands_fin = torch.isfinite(h_c_raw).all() & torch.isfinite(w_c_raw).all() & torch.isfinite(b_c_raw).all()
    h_c = h_c_raw.to(dtype=torch.float64)
    w_c = w_c_raw.to(dtype=torch.float64)
    b_c = b_c_raw.to(dtype=torch.float64)

    delta_h = (h_c - h_post).abs()
    delta_w = (w_c - w_raw).abs()
    delta_b = (b_c - b_raw).abs()
    abs_w_c = w_c.abs()
    abs_h_c = h_c.abs()

    conv_err = (
        h_post.abs() @ delta_w.transpose(0, 1)
        + delta_h @ abs_w_c.transpose(0, 1)
        + delta_b.unsqueeze(0)
    )
    accum_err = g_exec * (abs_h_c @ abs_w_c.transpose(0, 1) + b_c.abs().unsqueeze(0)) + float(dim_in + 4) * tiny_exec
    out = conv_err + accum_err
    all_ok = operands_fin & torch.isfinite(out).all()
    if return_inf_on_invalid:
        return torch.where(all_ok, out, torch.full_like(out, float("inf")))
    if not bool(all_ok.item()):
        return None
    return out


@torch.no_grad()
def certify_transport_v70(
    teacher: nn.Module,
    student: nn.Module,
    probe_batches: Iterable[Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    uq: torch.Tensor,
    lam_width: float,
    *,
    verified_macro_lipschitz: Optional[Sequence[float]] = None,
) -> MasterTransportCertificate:
    """Evaluate validated a posteriori transport certificates and independent local macro-block defects.

    Guarantees:
      - Fail-closed on non-finite frames, inputs, activations, logits, or failed retrieval certificates.
      - Includes rigorous dtype-aware FP rounding enclosures and exact non-isometry handling INSIDE
        the reported ``single_bounds``, ``pair_b``, and ``eps_logit_max`` with ZERO hidden tolerance.
      - Computes genuine independent local macro-block intertwining defects
        ``b_m = max ||F_{S,m}(P h_{T,m}) - P F_{T,m}(h_{T,m})||_2`` (never circularly inferred from
        observed end-to-end trajectories!).
      - Enforces ``all_certified=True`` and finite ``eps_r`` on every paged attention execution and
        propagates per-block retrieval output perturbation bounds ``||o_proj||_op * sqrt(H_q) * eps_r``.
    """
    if _scalar_is_ieee_subnormal_or_nonfinite(lam_width):
        raise ValueError(f"lam_width must be a finite normal positive scalar (no IEEE subnormals/Inf/NaN), got {lam_width!r}")
    lam_f = _validate_finite_scalar(lam_width, "lam_width", min_val=0.0, strict_min=True)
    mb_mod = _import_macroblock_module()
    t_device = next(teacher.parameters()).device
    s_device = next(student.parameters()).device
    s_dtype = next(student.parameters()).dtype
    was_t_train = teacher.training
    was_s_train = student.training
    teacher.eval()
    student.eval()

    t_cfg = _get_model_cfg(teacher)
    s_cfg = _get_model_cfg(student)
    canonical = mb_mod.extract_qwen35_or_38_macroblocks(teacher.state_dict(), t_cfg)
    d_t = int(t_cfg.hidden_size)
    d_s = int(s_cfg.hidden_size)
    n_macros = int(s_cfg.n_macro_blocks)
    if int(t_cfg.n_macro_blocks) != n_macros:
        raise ValueError(f"Macro-block count mismatch: teacher={t_cfg.n_macro_blocks} vs student={n_macros}")

    # Inspect raw projection frame bits literally BEFORE any FP64 conversion (B1 flush-denormal protection!)
    uq_raw_bad = _has_ieee_subnormal_or_nonfinite(uq)
    uq64 = _to_f64(uq).cpu()
    if uq64.ndim != 2 or tuple(uq64.shape) != (d_t, d_s):
        raise ValueError(f"uq must have shape ({d_t}, {d_s}), got {tuple(uq64.shape)}")
    _validate_finite(uq64, "uq")
    uq_env_bad = uq_raw_bad or _cert_projection_envelope_invalid(uq, uq64, lam_f)

    ver_lip_list: Optional[List[float]] = None
    if verified_macro_lipschitz is not None:
        if len(verified_macro_lipschitz) != n_macros:
            raise ValueError(
                f"verified_macro_lipschitz length {len(verified_macro_lipschitz)} != n_macros={n_macros}"
            )
        ver_lip_list = []
        for i, lv in enumerate(verified_macro_lipschitz):
            if _scalar_is_ieee_subnormal_or_nonfinite(lv):
                raise ValueError(
                    f"verified_macro_lipschitz[{i}] must be a finite normal nonnegative scalar "
                    f"(no IEEE subnormals/Inf/NaN), got {lv!r}"
                )
            ver_lip_list.append(_validate_finite_scalar(lv, f"verified_macro_lipschitz[{i}]", min_val=0.0))

    scale_in = math.sqrt(float(d_t) / float(d_s))
    u64 = _dtype_unit_roundoff(torch.float64)
    tiny64 = _dtype_tiny(torch.float64)

    # Exact LM-head decomposition WITHOUT assuming UQ^T UQ == I (B2!)
    with _no_autocast_ctx():
        w_head_s = _to_f64(student.lm_head.weight).cpu()  # [V, d_S]
        w_head_t_raw = _to_f64(teacher.lm_head.weight).cpu()  # [V, d_T]
        _validate_finite(w_head_s, "student.lm_head.weight")
        _validate_finite(w_head_t_raw, "teacher.lm_head.weight")
        v_size = int(w_head_s.shape[0])
        if tuple(w_head_t_raw.shape) != (v_size, d_t):
            raise ValueError(f"LM head shape mismatch: teacher={tuple(w_head_t_raw.shape)} vs student={tuple(w_head_s.shape)}")

        b_head_s = (
            _to_f64(student.lm_head.bias).cpu()
            if student.lm_head.bias is not None
            else torch.zeros(v_size, dtype=torch.float64)
        )
        b_head_t = (
            _to_f64(teacher.lm_head.bias).cpu()
            if teacher.lm_head.bias is not None
            else torch.zeros(v_size, dtype=torch.float64)
        )
        _validate_finite(b_head_s, "student.lm_head.bias")
        _validate_finite(b_head_t, "teacher.lm_head.bias")
        b_head_diff = b_head_t - b_head_s

        eff_fin_t = _to_f64(canonical.final_norm_gain).cpu()  # [d_T]
        w_head_t_abs = w_head_t_raw * eff_fin_t.unsqueeze(0)  # [V, d_T]
        w_head_t_proj = scale_in * (w_head_t_abs @ uq64)  # [V, d_S]
        w_head_t_rem = w_head_t_abs - (1.0 / scale_in) * (w_head_t_proj @ uq64.transpose(0, 1))  # [V, d_T]
        # Exact algebraic identity for ANY finite UQ (zero isometry assumption!):
        #   M_in @ ht_norm_in + W_head_T_rem @ ht_norm_perp == W_head_T_abs @ ht_norm
        m_in_mat = w_head_t_proj + scale_in * (w_head_t_rem @ uq64)  # [V, d_S]

        head_s_row_norms = _safe_vec_norm(w_head_s, dim=1)
        head_diff_row_norms = _safe_vec_norm(m_in_mat - w_head_s, dim=1)
        head_rem_row_norms = _safe_vec_norm(w_head_t_rem, dim=1)
        head_t_raw_row_norms = _safe_vec_norm(w_head_t_raw, dim=1)

        abs_w_head_t_raw = w_head_t_raw.abs()
        abs_w_head_s = w_head_s.abs()
        abs_w_head_t_abs = w_head_t_abs.abs()
        abs_m_in_plus_ws = m_in_mat.abs() + abs_w_head_s
        abs_w_head_t_rem = w_head_t_rem.abs()
        abs_b_head_t = b_head_t.abs()
        abs_b_head_s = b_head_s.abs()

        # Precompute student attention o_proj operator norms in exact FP64 BEFORE contraction (B3/B8/B10!)
        attn_o_proj_norms: List[float] = []
        n_q_h = int(s_cfg.attn_num_q_heads)
        for m_idx in range(n_macros):
            a_mix = getattr(student.macro_blocks[m_idx].attn, "mixer", student.macro_blocks[m_idx].attn)
            o_mod = a_mix.o_proj
            o_dense = _clos3_installed_dense_f64(o_mod)
            attn_o_proj_norms.append(_op_norm(o_dense))

    e0_max = 0.0
    macro_local_b_max = [0.0 for _ in range(n_macros)]
    macro_cast_err_max = [0.0 for _ in range(n_macros)]
    macro_obs_err_max = [0.0 for _ in range(n_macros)]
    macro_ret_eps_r = [0.0 for _ in range(n_macros)]
    macro_ret_out_bounds = [0.0 for _ in range(n_macros)]
    actual_h_depth_err_max = 0.0
    actual_h_norm_err_max = 0.0
    eps_r_max = 0.0
    retrieval_all_certified = True
    eps_logit_max = 0.0

    all_zt: List[torch.Tensor] = []
    all_zs: List[torch.Tensor] = []
    n_tok_total = 0
    n_top1_match = 0
    n_top1_cert = 0
    single_violations_total = 0
    pair_violations_total = 0
    top1_violations_total = 0
    retrieval_violations_total = 0
    total_violations = 0
    any_nonfinite_logits = False
    g_decomp_f64 = _gamma_dtype(2 * d_t + 2 * d_s + 16, torch.float64)
    g_proj_dt = _gamma_dtype(d_t + 2, torch.float64)
    g_ds_norm = _gamma_dtype(d_s + 4, torch.float64)
    abs_uq64 = uq64.abs()
    expected_attn_mode = getattr(s_cfg, "attn_mode", None)
    cfg_page_open_tol = getattr(s_cfg, "page_open_tol", None)

    def _project_with_fp64_enclosure(h_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute ``lam * (h @ UQ)`` plus Higham FP64 projection & scaling error norm per token (B1!)."""
        proj = lam_f * (h_2d @ uq64)
        if uq_env_bad or _outside_safe_normal_envelope(h_2d, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI):
            return proj, torch.full((h_2d.shape[0],), float("inf"), dtype=torch.float64, device=h_2d.device)
        abs_raw = h_2d.abs() @ abs_uq64
        abs_scaled = abs_raw * lam_f
        underflowed = (abs_raw > 0.0) & (abs_scaled == 0.0)
        err_comp = torch.where(
            underflowed,
            torch.full_like(abs_scaled, float("inf")),
            g_proj_dt * abs_scaled + float(d_t + 2) * tiny64,
        )
        eta_proj = _safe_vec_norm(err_comp, dim=1)
        return proj, eta_proj

    try:
        for batch in probe_batches:
            if isinstance(batch, tuple):
                input_ids, doc_ids = batch
            else:
                input_ids, doc_ids = batch, None
            t_in = input_ids.to(device=t_device)
            t_doc = None if doc_ids is None else doc_ids.to(device=t_device)
            s_in = input_ids.to(device=s_device)
            s_doc = None if doc_ids is None else doc_ids.to(device=s_device)
            bsz_b, seq_b = int(input_ids.shape[0]), int(input_ids.shape[1])
            exp_grid_shape = (bsz_b, seq_b, n_q_h)

            t_tr = teacher.forward_with_traces(t_in, doc_ids=t_doc)
            s_tr = student.forward_with_traces(s_in, doc_ids=s_doc)

            # Embedding intertwining defect e_0 with Higham FP64 projection enclosure (B1!)
            with _no_autocast_ctx():
                emb_sub_bad = (
                    uq_env_bad
                    or _has_ieee_subnormal_or_nonfinite(t_tr["h_embed"])
                    or _has_ieee_subnormal_or_nonfinite(s_tr["h_embed"])
                )
                ht0 = _to_f64(t_tr["h_embed"]).cpu().reshape(-1, d_t)
                hs0 = _to_f64(s_tr["h_embed"]).cpu().reshape(-1, d_s)
                if (
                    emb_sub_bad
                    or _outside_safe_normal_envelope(ht0, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI)
                    or _outside_safe_normal_envelope(hs0, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI)
                    or (not math.isfinite(g_proj_dt))
                    or (not math.isfinite(g_ds_norm))
                ):
                    e0_vec = torch.full((ht0.shape[0],), float("inf"), dtype=torch.float64)
                else:
                    ht0_proj, eta_proj_0 = _project_with_fp64_enclosure(ht0)
                    raw_e0 = _safe_vec_norm(hs0 - ht0_proj, dim=1)
                    sub_e0 = u64 * _safe_vec_norm(hs0.abs() + ht0_proj.abs(), dim=1)
                    e0_vec = (raw_e0 + eta_proj_0 + sub_e0) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                e0_max = _nan_safe_max(e0_max, float(e0_vec.max().item()))

            # Macro-block independent local intertwining defects & retrieval certification (B1 & B3!)
            e_last = e0_vec
            for m_idx in range(n_macros):
                ht_in_m = t_tr["macro_traces"][m_idx]["h_in"]
                ht_out_m = t_tr["macro_traces"][m_idx]["h_out"]
                hs_out_m = s_tr["macro_traces"][m_idx]["h_out"]

                with _no_autocast_ctx():
                    ht_in_64 = _to_f64(ht_in_m).cpu()
                    ht_out_2d = _to_f64(ht_out_m).cpu().reshape(-1, d_t)
                    hs_out_2d = _to_f64(hs_out_m).cpu().reshape(-1, d_s)
                    tr_sub_bad = (
                        uq_env_bad
                        or _has_ieee_subnormal_or_nonfinite(ht_in_m)
                        or _has_ieee_subnormal_or_nonfinite(ht_out_m)
                        or _has_ieee_subnormal_or_nonfinite(hs_out_m)
                        or _outside_safe_normal_envelope(ht_in_64, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI)
                        or _outside_safe_normal_envelope(ht_out_2d, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI)
                        or _outside_safe_normal_envelope(hs_out_2d, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI)
                        or (not math.isfinite(g_proj_dt))
                        or (not math.isfinite(g_ds_norm))
                    )
                    target_out, eta_proj_out = _project_with_fp64_enclosure(ht_out_2d)

                    # Outward-enclosed observed end-to-end discrepancy e_{m+1} (B1!)
                    if tr_sub_bad:
                        e_next = torch.full((ht_out_2d.shape[0],), float("inf"), dtype=torch.float64)
                    else:
                        raw_e_next = _safe_vec_norm(hs_out_2d - target_out, dim=1)
                        sub_e_next = u64 * _safe_vec_norm(hs_out_2d.abs() + target_out.abs(), dim=1)
                        e_next = (raw_e_next + eta_proj_out + sub_e_next) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                    macro_obs_err_max[m_idx] = _nan_safe_max(macro_obs_err_max[m_idx], float(e_next.max().item()))
                    e_last = e_next

                    # FP64 projected teacher input + Higham projection AND cast perturbation norm (B1!)
                    ht_in_proj_2d, eta_proj_in = _project_with_fp64_enclosure(ht_in_64.reshape(-1, d_t))
                    ht_in_proj_64 = ht_in_proj_2d.reshape(*ht_in_64.shape[:-1], d_s)
                    ht_in_proj_s = ht_in_proj_64.to(device=s_device, dtype=s_dtype)
                    if tr_sub_bad or _has_ieee_subnormal_or_nonfinite(ht_in_proj_s):
                        cast_err_vec = torch.full((ht_out_2d.shape[0],), float("inf"), dtype=torch.float64)
                    else:
                        cast_diff = (_to_f64(ht_in_proj_s).cpu() - ht_in_proj_64).reshape(-1, d_s)
                        cast_err_vec = (_safe_vec_norm(cast_diff, dim=1) + eta_proj_in) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                    macro_cast_err_max[m_idx] = _nan_safe_max(
                        macro_cast_err_max[m_idx], float(cast_err_vec.max().item())
                    )

                # Independent local macro-block evaluation WITH return_trace=True so its retrieval cert is inspected (B3!)
                local_res = student.macro_blocks[m_idx](ht_in_proj_s, doc_ids=s_doc, return_trace=True)
                if isinstance(local_res, tuple) and len(local_res) == 2:
                    hs_local_out, local_m_tr = local_res
                else:
                    hs_local_out, local_m_tr = local_res, None
                with _no_autocast_ctx():
                    hs_local_2d = _to_f64(hs_local_out).cpu().reshape(-1, d_s)
                    if (
                        tr_sub_bad
                        or _has_ieee_subnormal_or_nonfinite(hs_local_out)
                        or _outside_safe_normal_envelope(hs_local_2d, lo=CERT_PROJ_ENVELOPE_LO, hi=CERT_PROJ_ENVELOPE_HI)
                    ):
                        local_b_vec = torch.full((ht_out_2d.shape[0],), float("inf"), dtype=torch.float64)
                    else:
                        raw_local_b = _safe_vec_norm(hs_local_2d - target_out, dim=1)
                        sub_local_b = u64 * _safe_vec_norm(hs_local_2d.abs() + target_out.abs(), dim=1)
                        local_b_vec = (raw_local_b + eta_proj_out + sub_local_b) * (1.0 + g_ds_norm) + float(d_s + 4) * tiny64
                    macro_local_b_max[m_idx] = _nan_safe_max(macro_local_b_max[m_idx], float(local_b_vec.max().item()))

                # Strict retrieval certification on BOTH ordinary AND independent local macro executions (B3!)
                s_attn_tr = s_tr["macro_traces"][m_idx].get("attn_trace", None)
                cert_ord = s_attn_tr.get("cert", None) if isinstance(s_attn_tr, dict) else None
                local_attn_tr = local_m_tr.get("attn_trace", None) if isinstance(local_m_tr, dict) else None
                cert_loc = local_attn_tr.get("cert", None) if isinstance(local_attn_tr, dict) else None

                ok_ord, eps_ord = _validate_retrieval_cert_dict(
                    cert_ord,
                    expected_mode=expected_attn_mode,
                    page_open_tol=cfg_page_open_tol,
                    expected_grid_shape=exp_grid_shape,
                )
                ok_loc, eps_loc = _validate_retrieval_cert_dict(
                    cert_loc,
                    expected_mode=expected_attn_mode,
                    page_open_tol=cfg_page_open_tol,
                    expected_grid_shape=exp_grid_shape,
                )
                eps_r_val = _nan_safe_max(eps_ord, eps_loc) if (ok_ord and ok_loc) else float("inf")
                out_pert = (
                    attn_o_proj_norms[m_idx] * math.sqrt(float(n_q_h)) * eps_r_val
                    if (ok_ord and ok_loc and math.isfinite(eps_r_val) and math.isfinite(attn_o_proj_norms[m_idx]))
                    else float("inf")
                )
                if (not ok_ord) or (not ok_loc) or (not math.isfinite(eps_r_val)) or (not math.isfinite(out_pert)):
                    retrieval_all_certified = False
                    retrieval_violations_total += 1
                    total_violations += 1
                    eps_r_val = float("inf")
                    out_pert = float("inf")
                macro_ret_eps_r[m_idx] = _nan_safe_max(macro_ret_eps_r[m_idx], eps_r_val)
                eps_r_max = _nan_safe_max(eps_r_max, eps_r_val)
                macro_ret_out_bounds[m_idx] = _nan_safe_max(macro_ret_out_bounds[m_idx], out_pert)

            actual_h_depth_err_max = _nan_safe_max(actual_h_depth_err_max, float(e_last.max().item()))

            # Final hidden states & logits with validated FP + operand-conversion enclosures (B2!)
            with _no_autocast_ctx():
                zt_raw = t_tr["logits"]
                zs_raw = s_tr["logits"]
                t_dtype = zt_raw.dtype
                s_out_dtype = zs_raw.dtype

                # Flush-independent bit-view subnormal/nonfinite check BEFORE any .double() conversion!
                raw_head_tensors = [
                    zt_raw,
                    zs_raw,
                    teacher.lm_head.weight,
                    student.lm_head.weight,
                ]
                if "h_final_post_norm" in t_tr:
                    raw_head_tensors.append(t_tr["h_final_post_norm"])
                if "h_final_post_norm" in s_tr:
                    raw_head_tensors.append(s_tr["h_final_post_norm"])
                if teacher.lm_head.bias is not None:
                    raw_head_tensors.append(teacher.lm_head.bias)
                if student.lm_head.bias is not None:
                    raw_head_tensors.append(student.lm_head.bias)
                raw_subnormal_or_nonfinite = uq_env_bad or any(
                    _has_ieee_subnormal_or_nonfinite(rt) for rt in raw_head_tensors
                )

                ht_pre = _to_f64(t_tr.get("h_final_pre_norm", t_tr.get("h_final"))).cpu().reshape(-1, d_t)
                ht_norm = rms_norm_exact(ht_pre, eps=float(t_cfg.rms_norm_eps))  # overflow-safe FP64 N_T(h_T)
                if "h_final_post_norm" in t_tr:
                    ht_post_actual = _to_f64(t_tr["h_final_post_norm"]).cpu().reshape(-1, d_t)
                else:
                    ht_post_actual = ht_norm * eff_fin_t.unsqueeze(0)

                if "h_final_post_norm" in s_tr:
                    hs_post_actual = _to_f64(s_tr["h_final_post_norm"]).cpu().reshape(-1, d_s)
                else:
                    hs_pre = _to_f64(s_tr.get("h_final_pre_norm", s_tr.get("h_final"))).cpu().reshape(-1, d_s)
                    hs_post_actual = rms_norm_exact(hs_pre, eps=float(s_cfg.rms_norm_eps))

                zt = _to_f64(zt_raw).cpu().reshape(-1, v_size)
                zs = _to_f64(zs_raw).cpu().reshape(-1, v_size)
                all_zt.append(zt)
                all_zs.append(zs)

                batch_finite = bool(
                    (not raw_subnormal_or_nonfinite)
                    and torch.isfinite(ht_pre).all().item()
                    and torch.isfinite(ht_norm).all().item()
                    and torch.isfinite(ht_post_actual).all().item()
                    and torch.isfinite(hs_post_actual).all().item()
                    and torch.isfinite(zt).all().item()
                    and torch.isfinite(zs).all().item()
                )
                if not batch_finite:
                    any_nonfinite_logits = True
                    eps_logit_max = float("inf")
                    single_violations_total += int(zt.shape[0])
                    pair_violations_total += int(zt.shape[0])
                    total_violations += int(zt.shape[0])
                    n_tok_total += int(zt.shape[0])
                    continue

                ht_post_ideal = ht_norm * eff_fin_t.unsqueeze(0)
                delta_t_post = ht_post_actual - ht_post_ideal
                ht_norm_in = (1.0 / scale_in) * (ht_norm @ uq64)
                ht_norm_perp = ht_norm - (ht_norm @ uq64) @ uq64.transpose(0, 1)

                err_h_norm = _safe_vec_norm(hs_post_actual - ht_norm_in, dim=1)
                norm_ht_in = _safe_vec_norm(ht_norm_in, dim=1)
                norm_ht_perp = _safe_vec_norm(ht_norm_perp, dim=1)
                norm_delta_t_post = _safe_vec_norm(delta_t_post, dim=1)
                actual_h_norm_err_max = _nan_safe_max(actual_h_norm_err_max, float(err_h_norm.max().item()))

                # Validated Higham FP + operand-conversion enclosures for teacher & student LM heads (B2!)
                err_fp_t = _lm_head_fp_enclosure(ht_post_actual, w_head_t_raw, b_head_t, t_dtype, d_t)
                err_fp_s = _lm_head_fp_enclosure(hs_post_actual, w_head_s, b_head_s, s_out_dtype, d_s)
                if (err_fp_t is None) or (err_fp_s is None) or (not math.isfinite(g_decomp_f64)):
                    eps_logit_max = float("inf")
                    single_violations_total += int(zt.shape[0])
                    pair_violations_total += int(zt.shape[0])
                    total_violations += int(zt.shape[0])
                    n_tok_total += int(zt.shape[0])
                    continue

                abs_dot_s = hs_post_actual.abs() @ abs_w_head_s.transpose(0, 1)  # [N, V]
                err_decomp_f64 = g_decomp_f64 * (
                    ht_norm.abs() @ abs_w_head_t_abs.transpose(0, 1)
                    + ht_norm_in.abs() @ abs_m_in_plus_ws.transpose(0, 1)
                    + ht_norm_perp.abs() @ abs_w_head_t_rem.transpose(0, 1)
                    + abs_dot_s
                )

                single_alg = (
                    err_h_norm.unsqueeze(1) * head_s_row_norms.unsqueeze(0)
                    + norm_ht_in.unsqueeze(1) * head_diff_row_norms.unsqueeze(0)
                    + norm_ht_perp.unsqueeze(1) * head_rem_row_norms.unsqueeze(0)
                    + norm_delta_t_post.unsqueeze(1) * head_t_raw_row_norms.unsqueeze(0)
                    + b_head_diff.abs().unsqueeze(0)
                )
                single_bounds = (single_alg + err_fp_t + err_fp_s + err_decomp_f64) * (1.0 + 64.0 * u64) + 64.0 * tiny64

                # Strict ZERO-tolerance verification: all rounding & conversion error is inside single_bounds!
                actual_err = (zs - zt).abs()
                bad_single = (~torch.isfinite(single_bounds)) | (actual_err > single_bounds)
                n_bad_s = int(bad_single.sum().item())
                single_violations_total += n_bad_s
                total_violations += n_bad_s
                tok_eps_logit = single_bounds.max(dim=1).values
                eps_logit_max = _nan_safe_max(eps_logit_max, float(tok_eps_logit.max().item()))

                v_stars = torch.argmax(zs, dim=1)
                v_teachers = torch.argmax(zt, dim=1)
                n_tok_total += int(zt.shape[0])
                n_top1_match += int((v_stars == v_teachers).sum().item())

                for idx in range(zt.shape[0]):
                    vs = int(v_stars[idx].item())
                    w_diff_s = w_head_s[vs].unsqueeze(0) - w_head_s
                    w_diff_in = (m_in_mat[vs].unsqueeze(0) - m_in_mat) - w_diff_s
                    w_diff_rem = w_head_t_rem[vs].unsqueeze(0) - w_head_t_rem
                    w_diff_t_raw = w_head_t_raw[vs].unsqueeze(0) - w_head_t_raw
                    b_diff_pair = (b_head_diff[vs] - b_head_diff).abs()
                    pair_alg = (
                        float(err_h_norm[idx].item()) * _safe_vec_norm(w_diff_s, dim=1)
                        + float(norm_ht_in[idx].item()) * _safe_vec_norm(w_diff_in, dim=1)
                        + float(norm_ht_perp[idx].item()) * _safe_vec_norm(w_diff_rem, dim=1)
                        + float(norm_delta_t_post[idx].item()) * _safe_vec_norm(w_diff_t_raw, dim=1)
                        + b_diff_pair
                    )
                    pair_fp = (
                        err_fp_t[idx, vs] + err_fp_t[idx]
                        + err_fp_s[idx, vs] + err_fp_s[idx]
                        + err_decomp_f64[idx, vs] + err_decomp_f64[idx]
                    )
                    pair_b = (pair_alg + pair_fp) * (1.0 + 64.0 * u64) + 64.0 * tiny64
                    # Strict ZERO-tolerance verification of actual pairwise logit discrepancy <= pair_b (B2!)
                    margins_s = zs[idx, vs] - zs[idx]
                    margins_t = zt[idx, vs] - zt[idx]
                    actual_pair_err = (margins_s - margins_t).abs()
                    mask = torch.arange(v_size) != vs
                    bad_pair = (~torch.isfinite(pair_b[mask])) | (actual_pair_err[mask] > pair_b[mask])
                    n_bad_p = int(bad_pair.sum().item())
                    pair_violations_total += n_bad_p
                    total_violations += n_bad_p

                    margin_sub_err = 2.0 * u64 * (zs[idx, vs].abs() + zs[idx].abs())
                    cert_ok = bool(
                        n_bad_p == 0
                        and torch.isfinite(pair_b[mask]).all().item()
                        and (pair_b[mask] + margin_sub_err[mask] < margins_s[mask]).all().item()
                    )
                    if cert_ok:
                        n_top1_cert += 1
                        if int(v_teachers[idx].item()) != vs:
                            top1_violations_total += 1
                            total_violations += 1
    finally:
        if was_t_train:
            teacher.train()
        if was_s_train:
            student.train()

    if n_tok_total == 0:
        raise ValueError("probe_batches yielded zero tokens")

    if any_nonfinite_logits:
        osc_certs: Dict[str, Any] = {
            "oscillation_D_mean": float("inf"),
            "oscillation_D_max": float("inf"),
            "logit_linf_mean": float("inf"),
            "logit_linf_max": float("inf"),
            "logit_rmse": float("inf"),
            "ce_diff_max": float("inf"),
            "ce_diff_target_mean": float("inf"),
            "tv_l1_mean": float("inf"),
            "tv_l1_max": float("inf"),
            "tv_bound_osc_max": float("inf"),
            "kl_T_to_S_mean": float("inf"),
            "kl_T_to_S_max": float("inf"),
            "kl_S_to_T_mean": float("inf"),
            "kl_S_to_T_max": float("inf"),
            "kl_bound_max": float("inf"),
            "violations": 1,
        }
        total_violations += 1
    else:
        zt_all = torch.cat(all_zt, dim=0)
        zs_all = torch.cat(all_zs, dim=0)
        osc_certs = eval_logit_oscillation_certs(zt_all, zs_all)
        total_violations += int(osc_certs["violations"])

    local_diag_ok = (
        math.isfinite(e0_max)
        and all(math.isfinite(b) for b in macro_local_b_max)
        and all(math.isfinite(c) for c in macro_cast_err_max)
        and all(math.isfinite(e) for e in macro_obs_err_max)
        and math.isfinite(actual_h_depth_err_max)
        and math.isfinite(actual_h_norm_err_max)
    )
    if not local_diag_ok:
        total_violations += 1

    # Outward-enclosed compositional budget including projected-input cast perturbation L_m * cast_err_m (B1!)
    eps_h_unrolled: Optional[float] = None
    comp_verified = False
    if ver_lip_list is not None:
        lip_env_ok = all((lm == 0.0) or (CERT_PROJ_ENVELOPE_LO <= lm <= CERT_PROJ_ENVELOPE_HI) for lm in ver_lip_list)
        if local_diag_ok and lip_env_ok:
            e_bud = e0_max * (1.0 + 16.0 * u64) + 16.0 * tiny64
            step_ok = True
            for m_idx in range(n_macros):
                lm = ver_lip_list[m_idx]
                cast_term = _safe_pos_prod_upper_scalar(lm, macro_cast_err_max[m_idx])
                b_eff = macro_local_b_max[m_idx] + cast_term
                prev_term = _safe_pos_prod_upper_scalar(lm, e_bud)
                e_bud = (prev_term + b_eff) * (1.0 + 32.0 * u64) + 32.0 * tiny64
                if (not math.isfinite(e_bud)) or (macro_obs_err_max[m_idx] > e_bud):
                    step_ok = False
                    if not math.isfinite(e_bud):
                        e_bud = float("inf")
            eps_h_unrolled = e_bud
            # ZERO multiplicative acceptance slack: reported eps_h_unrolled itself must enclose observed error!
            if step_ok and math.isfinite(eps_h_unrolled) and actual_h_depth_err_max <= eps_h_unrolled:
                comp_verified = True
            else:
                total_violations += 1
        else:
            eps_h_unrolled = float("inf")
            total_violations += 1

    # Conditionally populate discharged_obligations ONLY from individually verified checks (B1/B2/B3!)
    single_ok = (not any_nonfinite_logits) and (single_violations_total == 0) and math.isfinite(eps_logit_max)
    pair_top1_ok = (not any_nonfinite_logits) and (pair_violations_total == 0) and (top1_violations_total == 0)
    osc_ok = (not any_nonfinite_logits) and (int(osc_certs["violations"]) == 0)
    retrieval_ok = (
        retrieval_all_certified
        and (retrieval_violations_total == 0)
        and math.isfinite(eps_r_max)
        and all(math.isfinite(v) for v in macro_ret_eps_r)
        and all(math.isfinite(v) for v in macro_ret_out_bounds)
    )

    discharged: List[str] = []
    unverified: List[str] = []
    for flag, obl_name in (
        (single_ok, "a_posteriori_single_logit_bounds_fp_enclosed"),
        (single_ok, "a_posteriori_uniform_eps_logit_fp_enclosed"),
        (pair_top1_ok, "a_posteriori_top1_margin_preservation"),
        (osc_ok, "a_posteriori_oscillation_ce_tv_kl"),
        (local_diag_ok, "independent_local_macro_intertwining_diagnostics"),
        (retrieval_ok, "paged_retrieval_all_certified_and_o_proj_bounds"),
        (comp_verified, "compositional_lipschitz_unroll"),
    ):
        if flag:
            discharged.append(obl_name)
        else:
            unverified.append(obl_name)
    unverified.extend([
        "o6_healing_drift_budget",
        "fp16_q30_box_safety_and_integer_rails",
    ])

    all_valid = (
        (total_violations == 0)
        and single_ok
        and pair_top1_ok
        and osc_ok
        and local_diag_ok
        and retrieval_ok
        and (ver_lip_list is None or comp_verified)
    )

    return MasterTransportCertificate(
        e0_embed=e0_max,
        macro_defects=macro_local_b_max,
        macro_observed_errors=macro_obs_err_max,
        macro_lipschitz=ver_lip_list,
        eps_h_unrolled=eps_h_unrolled,
        compositional_budget_verified=comp_verified,
        actual_h_err_max=actual_h_depth_err_max,
        actual_h_norm_err_max=actual_h_norm_err_max,
        eps_r_max=eps_r_max,
        retrieval_all_certified=retrieval_all_certified,
        macro_retrieval_eps_r=macro_ret_eps_r,
        macro_retrieval_out_bounds=macro_ret_out_bounds,
        eps_logit_max=eps_logit_max,
        oscillation_certs=osc_certs,
        top1_agreement=float(n_top1_match) / max(1, n_tok_total),
        top1_certified_fraction=float(n_top1_cert) / max(1, n_tok_total),
        all_certificates_valid=all_valid,
        total_violations=total_violations,
        discharged_obligations=discharged,
        unverified_obligations=unverified,
    )


# =============================================================================
# 9. Stage 0 (FP64 Algebraic Witnesses & Lower Bounds) & Stage 1 (128 -> 64)
# =============================================================================


def _assert_raises(exc_type: type, fn: Callable[[], Any], label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__} to be raised")


def _run_stage0_witnesses() -> Dict[str, Any]:
    """Run FP64 algebraic witnesses, sharp lower bounds & B1–B13 regression checks."""
    mb_mod = _import_macroblock_module()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260700)
    tol = 1e-12
    results: Dict[str, float] = {}

    # 1. rmsNorm_retained_width_transport, rmsNorm_retained_branch_transport & FP32 overflow immunity (B2)
    d_t, d_s, d_mid = 16, 8, 12
    eps_t, eps_s = 1e-6, 1e-5
    u_full, _ = torch.linalg.qr(torch.randn((d_t, d_s), generator=gen, dtype=torch.float64))
    q_orth, _ = torch.linalg.qr(torch.randn((d_s, d_s), generator=gen, dtype=torch.float64))
    uq = u_full @ q_orth
    y_vec = torch.randn(d_s, generator=gen, dtype=torch.float64)
    gamma_raw = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.2  # Qwen 1+w
    a_mat = torch.randn((d_mid, d_t), generator=gen, dtype=torch.float64)
    b_mat = torch.randn((d_t, d_mid), generator=gen, dtype=torch.float64)

    a_s, b_s, lam = project_branch_retained_width(
        a_mat, b_mat, gamma_raw, uq, d_t=d_t, eps_t=eps_t, d_s=d_s, eps_s=eps_s, unit_offset=True
    )
    lhs_width = rms_norm_exact(lam * y_vec, eps=eps_s)
    rhs_width = math.sqrt(d_s / d_t) * (uq.transpose(0, 1) @ rms_norm_exact(uq @ y_vec, eps=eps_t))
    err_width = float(torch.linalg.vector_norm(lhs_width - rhs_width).item())
    assert err_width < tol, f"rmsNorm_retained_width_transport failed: {err_width}"

    lhs_branch = b_s @ silu_exact(a_s @ rms_norm_exact(lam * y_vec, eps=eps_s))
    rhs_branch = lam * (
        uq.transpose(0, 1)
        @ (b_mat @ silu_exact(a_mat @ rms_norm_exact(uq @ y_vec, eps=eps_t, gain=gamma_raw, unit_offset=True)))
    )
    err_branch = float(torch.linalg.vector_norm(lhs_branch - rhs_branch).item())
    assert err_branch < tol, f"rmsNorm_retained_branch_transport failed: {err_branch}"
    # B2 overflow/underflow-safe RMSNorm & extreme-scale norm / aliased-copy checks
    big_fp32 = torch.tensor([[1.0e20, -2.0e20, 3.0e20, 0.0]], dtype=torch.float32)
    rn_big = rms_norm_exact(big_fp32, eps=1e-6)
    assert bool(torch.isfinite(rn_big).all().item()), f"rms_norm_exact overflowed on 1e20: {rn_big}"
    assert float((rn_big - mb_mod.rms_norm_v70(big_fp32, eps=1e-6)).abs().max().item()) < 1e-6
    tiny_scale = float(2.0 ** -650)
    huge_scale = float(2.0 ** 650)
    assert abs(float(_safe_vec_norm(torch.tensor([tiny_scale, 0.0], dtype=torch.float64)).item()) - tiny_scale) == 0.0
    assert abs(float(_safe_vec_norm(torch.tensor([huge_scale, 0.0], dtype=torch.float64)).item()) - huge_scale) == 0.0
    assert abs(_op_norm(torch.tensor([[tiny_scale]], dtype=torch.float64)) - tiny_scale) <= 1e-15 * tiny_scale
    assert abs(_nuclear_norm(torch.tensor([[huge_scale]], dtype=torch.float64)) - huge_scale) <= 1e-15 * huge_scale
    rn_tiny = rms_norm_exact(torch.tensor([[1.0e-100, 1.0e-100]], dtype=torch.float64), eps=1.0e-200)
    assert abs(float(rn_tiny[0, 0].item()) - (1.0 / math.sqrt(2.0))) < 1e-14
    rn_huge = rms_norm_exact(torch.tensor([[1.0e200, 1.0e200]], dtype=torch.float64), eps=1.0e-6)
    assert abs(float(rn_huge[0, 0].item()) - 1.0) < 1e-14
    alias_mat = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    _checked_copy_(alias_mat, alias_mat.t(), "alias_transpose_copy")
    assert torch.equal(alias_mat, torch.tensor([[1.0, 3.0], [2.0, 4.0]], dtype=torch.float64))
    results["rmsNorm_branch_err"] = max(err_width, err_branch)

    # 2. swiglu_monomial_gauge_exact (positive, negative gauges & neuron permutations)
    wg = torch.randn((10, 6), generator=gen, dtype=torch.float64)
    wu = torch.randn((10, 6), generator=gen, dtype=torch.float64)
    wd = torch.randn((6, 10), generator=gen, dtype=torch.float64)
    x_sw = torch.randn(6, generator=gen, dtype=torch.float64)
    wg_c, wu_c, wd_c = swiglu_canonicalize_gauge(wg, wu, wd)
    out_orig = wd @ (silu_exact(wg @ x_sw) * (wu @ x_sw))
    out_can = wd_c @ (silu_exact(wg_c @ x_sw) * (wu_c @ x_sw))
    err_sw_gauge = float(torch.linalg.vector_norm(out_orig - out_can).item())
    assert err_sw_gauge < tol, f"swiglu_monomial_gauge_exact failed: {err_sw_gauge}"
    # Negative reciprocal gauge + random permutation invariance
    c_neg = torch.tensor([(-1.0) ** i * (0.4 + 0.15 * i) for i in range(10)], dtype=torch.float64)
    perm_sw = torch.randperm(10, generator=gen)
    out_neg_perm = (wd[:, perm_sw] * c_neg[perm_sw].unsqueeze(0)) @ (
        silu_exact(wg[perm_sw] @ x_sw) * ((wu[perm_sw] / c_neg[perm_sw].unsqueeze(1)) @ x_sw)
    )
    assert float(torch.linalg.vector_norm(out_orig - out_neg_perm).item()) < tol
    results["swiglu_gauge_err"] = err_sw_gauge

    # 3. clos3_nonsingular_crossRatio_iff, B10 complex-eigenvalue non-exact check & Jordan limit
    a_c, b_c = 3, 3
    tb1 = torch.randn((b_c, a_c, a_c), generator=gen, dtype=torch.float64) + 2.0 * torch.eye(a_c, dtype=torch.float64)
    tb2 = torch.randn((a_c, b_c, b_c), generator=gen, dtype=torch.float64) + 1.5
    tb3 = torch.randn((b_c, a_c, a_c), generator=gen, dtype=torch.float64) + 2.0 * torch.eye(a_c, dtype=torch.float64)
    w_exact_clos = clos_dense(tb1, tb2, tb3)
    rb1, rb2, rb3, cr_info = clos3_cross_ratio_init(w_exact_clos, a_c, b_c)
    err_cr = float(torch.linalg.norm(w_exact_clos - clos_dense(rb1, rb2, rb3)).item())
    assert err_cr < 1e-11, f"clos3_nonsingular_crossRatio_iff recovery failed: {err_cr}"
    assert cr_info["method"] == "cross_ratio_exact" and cr_info["commutator_norm"] < 1e-11
    # B10 regression: W = [[I, I], [I, R(0.5)]] has complex eigenvalues -> MUST NOT be labeled cross_ratio_exact!
    th_rot = 0.5
    r_mat = torch.tensor([[math.cos(th_rot), -math.sin(th_rot)], [math.sin(th_rot), math.cos(th_rot)]], dtype=torch.float64)
    eye2 = torch.eye(2, dtype=torch.float64)
    w_rot = torch.cat([torch.cat([eye2, eye2], dim=1), torch.cat([eye2, r_mat], dim=1)], dim=0)
    _, _, _, cr_rot_info = clos3_cross_ratio_init(w_rot, 2, 2)
    assert cr_rot_info["method"] != "cross_ratio_exact", f"B10 regression: rotation mislabeled exact: {cr_rot_info}"
    results["clos3_cross_ratio_err"] = err_cr

    # Jordan limit witness: exact for eps != 0 with factor norm O(1/eps), defective at eps=0
    for eps_j in (1e-2, 1e-5):
        s_j = torch.tensor([[1.0, 1.0], [0.0, eps_j]], dtype=torch.float64)
        s_j_inv = torch.tensor([[1.0, -1.0 / eps_j], [0.0, 1.0 / eps_j]], dtype=torch.float64)
        jb1 = torch.stack([s_j_inv, s_j_inv], dim=0)
        jb3 = torch.stack([s_j, s_j], dim=0)
        jb2 = torch.ones((2, 2, 2), dtype=torch.float64)
        jb2[1, 1, 1] = 1.0 + eps_j
        w_j_eps = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0 + eps_j]],
            dtype=torch.float64,
        )
        assert float(torch.linalg.norm(w_j_eps - clos_dense(jb1, jb2, jb3)).item()) < 1e-11
        assert _op_norm(s_j_inv) > 1.0 / eps_j
    w_j_def = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    _, _, _, cr_def_info = clos3_cross_ratio_init(w_j_def, 2, 2)
    assert cr_def_info["method"] != "cross_ratio_exact"
    results["clos3_jordan_eps1e5_ok"] = 1.0

    # 4. clos3_cross_block_separation_sharp (4x4 Pauli target: 0.5411961001 vs 0.0) & genuine Cayley descent (A3)
    w_sep = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]],
        dtype=torch.float64,
    )
    opt_sep_exact = math.sqrt(1.0 - 1.0 / math.sqrt(2.0))  # 0.541196100146197...
    alpha = 1.0 / math.sqrt(2.0)
    c_val = math.sqrt((1.0 + alpha) / 2.0)
    s_val = math.sqrt((1.0 - alpha) / 2.0)
    b3_opt = torch.tensor(
        [[[c_val, -s_val], [-s_val, -c_val]], [[c_val, s_val], [-s_val, c_val]]],
        dtype=torch.float64,
    )
    b1_opt = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0]], [[alpha, -alpha], [-alpha, -alpha]]],
        dtype=torch.float64,
    )
    b2_opt = torch.tensor(
        [[[c_val, c_val], [c_val, -c_val]], [[c_val, c_val], [c_val, -c_val]]],
        dtype=torch.float64,
    )
    err_sep_witness = _op_norm(w_sep - clos_dense(b1_opt, b2_opt, b3_opt))
    assert abs(err_sep_witness - opt_sep_exact) < 1e-13

    for bits in range(16):
        signs = torch.tensor([1.0 if ((bits >> i) & 1) == 0 else -1.0 for i in range(4)], dtype=torch.float64)
        q_sign = torch.diag(signs)
        w_sign = q_sign.transpose(0, 1) @ w_sep @ q_sign
        b3_s = torch.stack([torch.diag(signs[2 * i : 2 * i + 2]) @ b3_opt[i] for i in range(2)], dim=0)
        b1_s = torch.stack([b1_opt[j] @ torch.diag(signs[2 * j : 2 * j + 2]) for j in range(2)], dim=0)
        assert abs(_op_norm(w_sign - clos_dense(b1_s, b2_opt, b3_s)) - opt_sep_exact) < 1e-13

    als_b1, als_b2, als_b3, _ = project_dense_to_clos3(w_sep, 2, 2, n_iters=30)
    err_sep_als = _op_norm(w_sep - clos_dense(als_b1, als_b2, als_b3))
    assert err_sep_als >= opt_sep_exact - 1e-12

    w_b1 = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    eb1, eb2, eb3, _ = clos3_cross_ratio_init(w_b1, 4, 1)
    assert float(torch.linalg.norm(w_b1 - clos_dense(eb1, eb2, eb3)).item()) < 1e-12

    q_opt, facs_opt, g_info = optimize_clos3_orthogonal_gauge(
        [ClosGaugeOperatorSpec(w=w_sep, kind="both")], 2, 2, n_outer=6
    )
    err_sep_gauge = _op_norm(q_opt.transpose(0, 1) @ w_sep @ q_opt - clos_dense(*facs_opt[0]))
    assert err_sep_gauge < 1e-12, f"Clos-aligned gauge Q* failed on closSepTarget: {err_sep_gauge}"
    assert g_info["orthogonality_err"] < 1e-13

    # A3: Verify iterative Cayley descent strictly beats n_outer=0 on multi-operator rotated target
    q_rot8, _ = torch.linalg.qr(torch.randn((8, 8), generator=gen, dtype=torch.float64))
    w_rot_ops = []
    for _ in range(3):
        f1 = torch.randn((2, 4, 4), generator=gen, dtype=torch.float64)
        f2 = torch.randn((4, 2, 2), generator=gen, dtype=torch.float64)
        f3 = torch.randn((2, 4, 4), generator=gen, dtype=torch.float64)
        w_rot_ops.append(ClosGaugeOperatorSpec(w=q_rot8 @ clos_dense(f1, f2, f3), kind="left"))
    _, _, info_0 = optimize_clos3_orthogonal_gauge(w_rot_ops, 4, 2, n_outer=0, n_als_iters=10, n_random_restarts=0)
    _, _, info_6 = optimize_clos3_orthogonal_gauge(w_rot_ops, 4, 2, n_outer=6, n_als_iters=10, n_random_restarts=0)
    assert info_6["final_loss"] < info_0["final_loss"] * 0.95, (
        f"Cayley refinement did not improve over n_outer=0: {info_6['final_loss']:.6f} vs {info_0['final_loss']:.6f}"
    )
    results["clos3_sep_pca_op"] = err_sep_witness
    results["clos3_sep_gauge_op"] = err_sep_gauge

    # 5. clos3_weighted_leastSquares_optimal (exact Pythagorean checks for B2, B3, B1 + CG parity + B9 regressions!)
    w_ls = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    g_ls = torch.randn((4, 4), generator=gen, dtype=torch.float64) + 2.0 * torch.eye(4, dtype=torch.float64)
    s_ls = torch.randn((4, 4), generator=gen, dtype=torch.float64) + 2.0 * torch.eye(4, dtype=torch.float64)
    lb1 = torch.randn((2, 2, 2), generator=gen, dtype=torch.float64)
    lb3 = torch.randn((2, 2, 2), generator=gen, dtype=torch.float64)
    b2_star = clos3_weighted_ls_b2(w_ls, lb1, lb3, g_left=g_ls, s_right=s_ls, ridge=0.0)
    b2_cg = clos3_weighted_ls_b2(w_ls, lb1, lb3, g_left=g_ls, s_right=s_ls, ridge=0.0, direct_max_vars=0)
    assert float(torch.linalg.norm(b2_star - b2_cg).item()) < 1e-9
    b2_pert = b2_star + 0.3 * torch.randn(b2_star.shape, generator=gen, dtype=torch.float64)
    l_pert = _weighted_frob_loss(clos_dense(lb1, b2_pert, lb3) - w_ls, g_ls, s_ls)
    l_star = _weighted_frob_loss(clos_dense(lb1, b2_star, lb3) - w_ls, g_ls, s_ls)
    l_diff = _weighted_frob_loss(clos_dense(lb1, b2_pert - b2_star, lb3), g_ls, s_ls)
    err_pyth_b2 = abs(l_pert - (l_star + l_diff))
    assert err_pyth_b2 < 1e-11, f"clos3_weighted_leastSquares_optimal failed: {err_pyth_b2}"

    mg_ls = g_ls.transpose(0, 1) @ g_ls
    ms_ls = s_ls @ s_ls.transpose(0, 1)
    b3_star = _clos3_weighted_ls_b3(w_ls, lb1, b2_star, m_g=mg_ls, m_s=ms_ls, ridge=0.0)
    b3_cg = _clos3_weighted_ls_b3(w_ls, lb1, b2_star, m_g=mg_ls, m_s=ms_ls, ridge=0.0, direct_max_vars=0)
    assert float(torch.linalg.norm(b3_star - b3_cg).item()) < 1e-9
    b3_pert = b3_star + 0.25 * torch.randn(b3_star.shape, generator=gen, dtype=torch.float64)
    assert abs(
        _weighted_frob_loss(clos_dense(lb1, b2_star, b3_pert) - w_ls, g_ls, s_ls)
        - (
            _weighted_frob_loss(clos_dense(lb1, b2_star, b3_star) - w_ls, g_ls, s_ls)
            + _weighted_frob_loss(clos_dense(lb1, b2_star, b3_pert - b3_star), g_ls, s_ls)
        )
    ) < 1e-11
    b1_star = _clos3_weighted_ls_b1(w_ls, b2_star, b3_star, m_g=mg_ls, m_s=ms_ls, ridge=0.0)
    b1_cg = _clos3_weighted_ls_b1(w_ls, b2_star, b3_star, m_g=mg_ls, m_s=ms_ls, ridge=0.0, direct_max_vars=0)
    assert float(torch.linalg.norm(b1_star - b1_cg).item()) < 1e-9
    b1_pert = b1_star + 0.25 * torch.randn(b1_star.shape, generator=gen, dtype=torch.float64)
    assert abs(
        _weighted_frob_loss(clos_dense(b1_pert, b2_star, b3_star) - w_ls, g_ls, s_ls)
        - (
            _weighted_frob_loss(clos_dense(b1_star, b2_star, b3_star) - w_ls, g_ls, s_ls)
            + _weighted_frob_loss(clos_dense(b1_pert - b1_star, b2_star, b3_star), g_ls, s_ls)
        )
    ) < 1e-11
    # B9 regressions: tiny-scale & mixed-scale unregularized B2 + tiny-scale CG (H=1e-20, b=1e-10 & b=1e-200)!
    b2_tiny = clos3_weighted_ls_b2(
        torch.ones((1, 1), dtype=torch.float64),
        torch.full((1, 1, 1), 1e-8, dtype=torch.float64),
        torch.ones((1, 1, 1), dtype=torch.float64),
        ridge=0.0,
    )
    assert abs(float(b2_tiny.item()) - 1.0e8) <= 1.0e-5, f"B9 tiny B2 failed: {b2_tiny.item()}"
    # Mixed-scale B1=diag(1, 1e-8), B3=I, W=I -> exact (1, 1e8) in BOTH unweighted and identity-weighted paths!
    b1_mix = torch.diag(torch.tensor([1.0, 1.0e-8], dtype=torch.float64)).unsqueeze(0)
    b3_mix = torch.eye(2, dtype=torch.float64).unsqueeze(0)
    w_mix = torch.eye(2, dtype=torch.float64)
    b2_mix_u = clos3_weighted_ls_b2(w_mix, b1_mix, b3_mix, ridge=0.0)
    b2_mix_w = clos3_weighted_ls_b2(
        w_mix, b1_mix, b3_mix, g_left=torch.eye(2, dtype=torch.float64), s_right=torch.eye(2, dtype=torch.float64), ridge=0.0
    )
    for tag_m, sol_m in (("unweighted", b2_mix_u), ("weighted", b2_mix_w)):
        assert abs(float(sol_m[0, 0, 0].item()) - 1.0) < 1e-12 and abs(float(sol_m[1, 0, 0].item()) - 1.0e8) < 1e-3, (
            f"B9 mixed-scale {tag_m} B2 failed: {sol_m.reshape(-1).tolist()}"
        )
    x_cg_tiny, cg_conv, cg_rel = _solve_spd_cg_checked(
        lambda v: 1.0e-20 * v, torch.tensor([1.0e-10], dtype=torch.float64), ridge=0.0
    )
    assert cg_conv and cg_rel < 1e-12 and abs(float(x_cg_tiny.item()) - 1.0e10) <= 1.0e-2, (
        f"B9 tiny CG failed: x={x_cg_tiny.item()}, conv={cg_conv}, rel={cg_rel}"
    )
    x_cg_200, cg_conv_200, cg_rel_200 = _solve_spd_cg_checked(
        lambda v: 1.0e-20 * v, torch.tensor([1.0e-200], dtype=torch.float64), ridge=0.0
    )
    assert cg_conv_200 and cg_rel_200 < 1e-12 and abs(float(x_cg_200.item()) - 1.0e-180) <= 1.0e-192, (
        f"B9 ultra-tiny CG (1e-200) failed: x={x_cg_200.item()}, conv={cg_conv_200}, rel={cg_rel_200}"
    )
    results["clos3_wls_pyth_err"] = err_pyth_b2

    # 6. downstream_doublyWeighted_opt_cert + B9 extreme-eigenvalue exact contract regression!
    w_dw = torch.randn((8, 10), generator=gen, dtype=torch.float64)
    g_dw = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    g_dw = g_dw.transpose(0, 1) @ g_dw + 0.5 * torch.eye(8, dtype=torch.float64)
    s_dw = torch.randn((10, 10), generator=gen, dtype=torch.float64)
    s_dw = s_dw.transpose(0, 1) @ s_dw + 0.5 * torch.eye(10, dtype=torch.float64)
    c_star, sig_next, _ = doubly_weighted_svd_opt(w_dw, g_dw, s_dw, rank=4, ridge=0.0)
    g_sq, _, _, _ = _spd_sqrt_and_inv_sqrt(g_dw, ridge=0.0, exact=True)
    s_sq, _, _, _ = _spd_sqrt_and_inv_sqrt(s_dw, ridge=0.0, exact=True)
    err_dw_op = abs(_op_norm(g_sq @ (w_dw - c_star) @ s_sq) - sig_next)
    assert err_dw_op < 1e-12
    # B9 regression: W = diag(1, 1e5), G = diag(1, 1e-14), Sigma = I, r = 1 -> exact residual 0.01!
    w_b9 = torch.diag(torch.tensor([1.0, 1.0e5], dtype=torch.float64))
    g_b9 = torch.diag(torch.tensor([1.0, 1.0e-14], dtype=torch.float64))
    c_b9, sig_b9, _ = doubly_weighted_svd_opt(w_b9, g_b9, torch.eye(2, dtype=torch.float64), rank=1, ridge=0.0)
    assert abs(sig_b9 - 0.01) < 1e-13, f"B9 weighted SVD exact contract failed: sig_next={sig_b9}"
    assert abs(float(c_b9[0, 0].item()) - 1.0) < 1e-13 and abs(float(c_b9[1, 1].item())) < 1e-13
    results["doubly_weighted_svd_err"] = err_dw_op

    # 7. delta_postRead_from_preRead, delta_postRead_docStart, delta_state_projection_defect & B6 isolated exactness!
    d_v_d, d_k_d, r_v_d, r_k_d = 6, 8, 4, 5
    a_d = torch.tensor(0.87, dtype=torch.float64)
    beta_d = torch.tensor(0.35, dtype=torch.float64)
    k_d = torch.randn(d_k_d, generator=gen, dtype=torch.float64)
    q_d = torch.randn(d_k_d, generator=gen, dtype=torch.float64)
    v_d = torch.randn(d_v_d, generator=gen, dtype=torch.float64)
    s_d = torch.randn((d_v_d, d_k_d), generator=gen, dtype=torch.float64)
    s_next = delta_step_exact(a_d, beta_d, k_d, v_d, s_d)
    r_post_direct = s_next @ q_d
    r_post_lifted = delta_post_read_from_pre_read_exact(a_d, beta_d, k_d, q_d, v_d, s_d)
    err_post = float(torch.linalg.vector_norm(r_post_direct - r_post_lifted).item())
    assert err_post < tol
    r_doc0 = delta_post_read_from_pre_read_exact(a_d, beta_d, k_d, q_d, v_d, torch.zeros_like(s_d))
    err_doc0 = float(torch.linalg.vector_norm(r_doc0 - beta_d * (k_d @ q_d) * v_d).item())
    assert err_doc0 < tol

    k_fr, _ = torch.linalg.qr(torch.randn((d_k_d, r_k_d), generator=gen, dtype=torch.float64))
    v_fr, _ = torch.linalg.qr(torch.randn((d_v_d, r_v_d), generator=gen, dtype=torch.float64))
    s_bar = v_fr.transpose(0, 1) @ s_d @ k_fr
    k_bar, q_bar, v_bar = k_fr.transpose(0, 1) @ k_d, k_fr.transpose(0, 1) @ q_d, v_fr.transpose(0, 1) @ v_d
    e_state = v_fr.transpose(0, 1) @ s_next @ k_fr - delta_step_exact(a_d, beta_d, k_bar, v_bar, s_bar)
    def_k = (torch.eye(d_k_d, dtype=torch.float64) - k_fr @ k_fr.transpose(0, 1)) @ k_d
    def_q = (torch.eye(d_k_d, dtype=torch.float64) - k_fr @ k_fr.transpose(0, 1)) @ q_d
    e_state_formula = -(a_d * beta_d) * ((v_fr.transpose(0, 1) @ s_d @ def_k).unsqueeze(1) * k_bar.unsqueeze(0))
    assert float(torch.linalg.norm(e_state - e_state_formula).item()) < tol
    assert _op_norm(e_state) <= abs(float((a_d * beta_d).item())) * _op_norm(s_d) * float(
        torch.linalg.vector_norm(def_k).item() * torch.linalg.vector_norm(k_bar).item()
    ) + tol
    assert abs(float((k_d @ k_d - k_bar @ k_bar - def_k @ def_k).item())) < tol
    read_def = v_fr.transpose(0, 1) @ (s_d @ q_d) - s_bar @ q_bar
    assert float(torch.linalg.vector_norm(read_def - v_fr.transpose(0, 1) @ s_d @ def_q).item()) < tol

    # B6.1 regressions: general, near-coordinate (1, 1e-13)^T, and NaN frames MUST be rejected in exact mode!
    rot_fr = torch.tensor([[[1.0 / math.sqrt(2.0)], [1.0 / math.sqrt(2.0)]]], dtype=torch.float64)
    near_fr = torch.tensor([[[1.0], [1.0e-13]]], dtype=torch.float64)
    nan_fr = torch.tensor([[[1.0], [float("nan")]]], dtype=torch.float64)
    assert (not _is_coord_selection_frame(near_fr)) and (not _is_coord_selection_frame(nan_fr))
    for lbl_fr, bad_fr in (("rot", rot_fr), ("near_1e-13", near_fr), ("nan", nan_fr)):
        _assert_raises(
            ValueError,
            lambda bf=bad_fr: _project_conv1d_weight_through_frames(
                torch.ones((6, 1, 4), dtype=torch.float64), bf, bf, d_k_t=2, d_v_t=2
            ),
            f"B6.1 {lbl_fr} frame conv rejection",
        )
    # B6.3 regression: Astra's isolated q=k=(1,0), v=(1e-3,0), a=beta=0.5 exact across ALL (2,2),(1,2),(2,1),(1,1)!
    ref_b6_out = None
    for rk_b6, rv_b6 in ((2, 2), (1, 2), (2, 1), (1, 1)):
        alpha_v_b6 = math.sqrt((float(rk_b6) * float(rv_b6)) / (2.0 * 2.0))
        q_b6 = torch.zeros((1, 1, 1, rk_b6), dtype=torch.float64)
        k_b6 = torch.zeros((1, 1, 1, rk_b6), dtype=torch.float64)
        v_b6 = torch.zeros((1, 1, 1, rv_b6), dtype=torch.float64)
        q_b6[0, 0, 0, 0] = 1.0
        k_b6[0, 0, 0, 0] = 1.0
        v_b6[0, 0, 0, 0] = 1.0e-3 * alpha_v_b6
        d_out_b6, _, _ = mb_mod.run_gated_delta_recurrence(
            q_b6, k_b6, v_b6,
            torch.full((1, 1, 1), 0.5, dtype=torch.float64),
            torch.full((1, 1, 1), 0.5, dtype=torch.float64),
        )
        norm_b6 = mb_mod.rms_norm_v70(d_out_b6, eps=1.0e-6) * math.sqrt(2.0 / float(rv_b6))
        val_b6 = float(norm_b6[0, 0, 0, 0].item())
        if ref_b6_out is None:
            ref_b6_out = val_b6
        else:
            assert abs(val_b6 - ref_b6_out) < 1e-13, f"B6.3 mismatch at ({rk_b6},{rv_b6}): {val_b6} vs {ref_b6_out}"
    results["delta_post_read_err"] = err_post

    # 8. siluAct_eq_conj3_exact & actual SegConjConv4SiLU transplant with reused doc IDs [0,1,0]
    z_grid = torch.linspace(-10.0, 10.0, 2001, dtype=torch.float64)
    err_conj3 = float((silu_exact(z_grid) - conj3_silu_exact(z_grid)).abs().max().item())
    assert err_conj3 < tol
    w_conv_t = torch.randn((3, 1, 4), generator=gen, dtype=torch.float64)
    x_seq_c = torch.randn((1, 9, 3), generator=gen, dtype=torch.float64)
    doc_reused = torch.tensor([[0, 0, 0, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    seg_conv = mb_mod.SegConjConv4SiLU(3, kernel_size=4).double()
    seg_conv.load_from_silu_conv1d(w_conv_t)
    y_seg = seg_conv(x_seq_c, doc_ids=doc_reused)
    y_ref = F.silu(mb_mod.doc_masked_causal_conv1d(x_seq_c, w_conv_t, doc_ids=doc_reused))
    max_conv_err = float((y_seg - y_ref).abs().max().item())
    assert max_conv_err < tol
    results["conj3_silu_conv_err"] = max(err_conj3, max_conv_err)

    # 9. ordinarySoftmax_anchor_and_cov_invariant
    n_rec, d_k_a, d_v_a = 12, 5, 4
    omega_a = torch.rand(n_rec, generator=gen, dtype=torch.float64) + 0.1
    s_scores = torch.randn(n_rec, generator=gen, dtype=torch.float64)
    k_rec = torch.randn((n_rec, d_k_a), generator=gen, dtype=torch.float64)
    v_rec = torch.randn((n_rec, d_v_a), generator=gen, dtype=torch.float64)
    i0 = 0
    weights_ord = omega_a * torch.exp(s_scores)
    y_ord = (weights_ord.unsqueeze(1) * v_rec).sum(dim=0) / weights_ord.sum()
    u_anchor = weights_ord[i0]
    v_shift = v_rec - v_rec[i0].unsqueeze(0)
    z_vis = u_anchor + weights_ord[1:].sum()
    y_vis = (weights_ord[1:].unsqueeze(1) * v_shift[1:]).sum(dim=0) / z_vis
    err_anchor = float(torch.linalg.vector_norm(y_ord - (v_rec[i0] + y_vis)).item())
    assert err_anchor < tol
    p_idx = slice(2, 8)
    w_p = omega_a[p_idx]
    k_bar_p = (w_p.unsqueeze(1) * k_rec[p_idx]).sum(dim=0) / w_p.sum()
    cov_orig = (w_p.unsqueeze(1) * v_rec[p_idx]).transpose(0, 1) @ (k_rec[p_idx] - k_bar_p.unsqueeze(0))
    cov_shift = (w_p.unsqueeze(1) * v_shift[p_idx]).transpose(0, 1) @ (k_rec[p_idx] - k_bar_p.unsqueeze(0))
    err_cov_inv = float(torch.linalg.norm(cov_orig - cov_shift).item())
    assert err_cov_inv < tol
    results["anchor_cov_inv_err"] = max(err_anchor, err_cov_inv)

    # 10. rope_dirichlet_centroid_and_rms & oscillatory_rope_scan_bibo
    m_rope, theta_r = 9, 0.37
    z_r = torch.tensor([1.3, -0.7], dtype=torch.float64)

    def rot2(ang: float, vec: torch.Tensor) -> torch.Tensor:
        c, s = math.cos(ang), math.sin(ang)
        return torch.tensor([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]], dtype=torch.float64)

    ks_r = torch.stack([rot2(j * theta_r, z_r) for j in range(m_rope)], dim=0)
    kbar_r = ks_r.mean(dim=0)
    d_dir = math.sin(m_rope * theta_r / 2.0) / (m_rope * math.sin(theta_r / 2.0))
    kbar_exact = d_dir * rot2(((m_rope - 1) / 2.0) * theta_r, z_r)
    assert float(torch.linalg.vector_norm(kbar_r - kbar_exact).item()) < tol
    rms_emp = float(((ks_r - kbar_r.unsqueeze(0)) ** 2).sum(dim=1).mean().item())
    rms_exact = (1.0 - d_dir ** 2) * float((z_r @ z_r).item())
    assert abs(rms_emp - rms_exact) < tol

    rho_osc, th_osc = 0.85, 0.42
    b_osc = torch.tensor([0.12, -0.09], dtype=torch.float64)
    v_osc = torch.randn(30, generator=gen, dtype=torch.float64).clamp(-1.0, 1.0)
    r_state = v_osc[0] * b_osc
    m_bound = float(v_osc.abs().max().item())
    b_norm = float(torch.linalg.vector_norm(b_osc).item())
    for t in range(1, 30):
        r_state = rho_osc * rot2(th_osc, r_state) + v_osc[t] * b_osc
        bibo_t = ((1.0 - rho_osc ** (t + 1)) / (1.0 - rho_osc)) * b_norm * m_bound
        assert float(torch.linalg.vector_norm(r_state).item()) <= bibo_t + tol
    results["rope_dirichlet_bibo_ok"] = 1.0

    # 11. Hard lower bounds (§5) + B12 SwiGLU regressions (1024+1 sign split, 1e-16/2e-16 centroid, I_2 perm determinism!)
    r_wo = 4
    b_rand_u = torch.randn((2 * r_wo, r_wo), generator=gen, dtype=torch.float64)
    b_rand_v = torch.randn((r_wo, 2 * r_wo), generator=gen, dtype=torch.float64)
    b_rank_r = b_rand_u @ b_rand_v
    diff_wo = torch.eye(2 * r_wo, dtype=torch.float64) - b_rank_r
    e1_wo = float((diff_wo[:, :r_wo] ** 2).sum().item()) / r_wo
    e2_wo = float((diff_wo[:, r_wo:] ** 2).sum().item()) / r_wo
    assert max(e1_wo, e2_wo) >= 0.5 - tol

    a1_d, a2_d, b1_d, b2_d = 0.9, 0.85, 0.6, 0.7
    k1_2 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    k45_2 = torch.tensor([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=torch.float64)
    t1_2 = a1_d * (torch.eye(2, dtype=torch.float64) - b1_d * torch.outer(k1_2, k1_2))
    t2_2 = a2_d * (torch.eye(2, dtype=torch.float64) - b2_d * torch.outer(k45_2, k45_2))
    m45 = t2_2 @ t1_2
    lb_nc = abs(a1_d * a2_d * b1_d * b2_d) / 4.0
    assert abs(float((m45[1, 0] - m45[0, 1]).item()) - 2.0 * lb_nc) < tol
    for _ in range(10):
        a_try = float(torch.rand(1, generator=gen).item())
        b_try = float(torch.rand(1, generator=gen).item())
        k_try = torch.randn(2, generator=gen, dtype=torch.float64)
        c_try = a_try * (torch.eye(2, dtype=torch.float64) - b_try * torch.outer(k_try, k_try))
        assert _op_norm(m45 - c_try) >= lb_nc - tol

    lam0, lam1, lam2 = 0.2, 0.55, 0.9
    d_comm = torch.diag(torch.tensor([lam0, lam1, lam2], dtype=torch.float64))
    lb_comm = min((lam1 - lam0) / 2.0, (lam2 - lam1) / 2.0)
    for _ in range(10):
        a_c3 = float(torch.rand(1, generator=gen).item())
        b_c3 = float(torch.rand(1, generator=gen).item())
        k_c3 = torch.randn(3, generator=gen, dtype=torch.float64)
        t_c3 = a_c3 * (torch.eye(3, dtype=torch.float64) - b_c3 * torch.outer(k_c3, k_c3))
        assert _op_norm(d_comm - t_c3) >= lb_comm - tol

    ev_lhs = (wd @ (silu_exact(wg @ x_sw) * (wu @ x_sw))) + (wd @ (silu_exact(wg @ (-x_sw)) * (wu @ (-x_sw))))
    ev_rhs = wd @ ((wg @ x_sw) * (wu @ x_sw))
    assert float(torch.linalg.vector_norm(ev_lhs - ev_rhs).item()) < tol

    def t_fn(xv: float) -> float:
        return xv + (xv * xv) / (1.0 + xv * xv)

    exact_even_lb = 143847.0 / 7389655.0
    pts_even = [1.0, -1.0, 0.5, -0.5]
    for xv in pts_even:
        rx = xv / math.sqrt(1.0 + xv * xv)
        two_n = xv + rx * (float(silu_exact(torch.tensor(rx, dtype=torch.float64)).item()) - float(silu_exact(torch.tensor(-rx, dtype=torch.float64)).item()))
        assert abs(two_n - t_fn(xv)) < tol
    wg_w = torch.randn((32, 1), generator=gen, dtype=torch.float64)
    wu_w = torch.randn((32, 1), generator=gen, dtype=torch.float64)
    wd_w = torch.randn((1, 32), generator=gen, dtype=torch.float64)
    max_even_err = 0.0
    for xv in pts_even:
        rx_t = torch.tensor([xv / math.sqrt(1.0 + xv * xv)], dtype=torch.float64)
        that_x = xv + float((wd_w @ (silu_exact(wg_w @ rx_t) * (wu_w @ rx_t))).item())
        max_even_err = max(max_even_err, abs(t_fn(t_fn(xv)) - that_x))
    assert max_even_err >= exact_even_lb - tol

    tanh_half = math.tanh(0.5)
    for xv in (1.0, -1.0, 0.7):
        xt = torch.tensor(xv, dtype=torch.float64)
        assert abs(float((xt * (silu_exact(xt) + silu_exact(-xt))).item()) - (xv * xv * math.tanh(0.5 * xv))) < tol
    for a_g, c_g in ((0.0, 0.0), (1.0, 1.0), (-1.5, 0.8), (2.0, -0.5)):
        e_p = abs(tanh_half - c_g * 1.0 * float(silu_exact(torch.tensor(a_g, dtype=torch.float64)).item()))
        e_m = abs(-tanh_half - c_g * (-1.0) * float(silu_exact(torch.tensor(-a_g, dtype=torch.float64)).item()))
        assert max(e_p, e_m) >= tanh_half - tol

    z_lip = torch.linspace(-20.0, 20.0, 40001, dtype=torch.float64)
    sig_z = torch.sigmoid(z_lip)
    silu_deriv = sig_z * (1.0 + z_lip * (1.0 - sig_z))
    assert float(silu_deriv.abs().max().item()) < 1.1
    wg_m, wu_m, wd_m, m_cert = merge_swiglu_neurons_gauge_invariant(wg, wu, wd, target_ffn_size=5, r_bound=2.0)
    x_test_m = torch.randn(6, generator=gen, dtype=torch.float64)
    x_test_m = 2.0 * x_test_m / torch.linalg.vector_norm(x_test_m)
    out_full_m = wd @ (silu_exact(wg @ x_test_m) * (wu @ x_test_m))
    out_merg_m = wd_m @ (silu_exact(wg_m @ x_test_m) * (wu_m @ x_test_m))
    actual_merge_err = float(torch.linalg.vector_norm(out_full_m - out_merg_m).item())
    assert actual_merge_err <= m_cert["total_merge_cert_bound"] + 1e-10
    z_g = torch.zeros((4, 3), dtype=torch.float64)
    z_u = torch.zeros((4, 3), dtype=torch.float64)
    z_d = torch.zeros((3, 4), dtype=torch.float64)
    zg_m, zu_m, zd_m, zm_cert = merge_swiglu_neurons_gauge_invariant(z_g, z_u, z_d, target_ffn_size=2)
    assert zm_cert["total_merge_cert_bound"] == 0.0 and float(zg_m.abs().max().item()) == 0.0

    # B12 regressions:
    # (1) 1024 positive + 1 weak negative scalar neurons -> target 2 MUST preserve [+1, -1]!
    wg_1025 = torch.cat([torch.ones((1024, 1), dtype=torch.float64), torch.full((1, 1), -1.0, dtype=torch.float64)], dim=0)
    wu_1025 = torch.cat([torch.ones((1024, 1), dtype=torch.float64), torch.full((1, 1), 0.1, dtype=torch.float64)], dim=0)
    wd_1025 = torch.cat([torch.ones((1, 1024), dtype=torch.float64), torch.full((1, 1), 0.1, dtype=torch.float64)], dim=1)
    g_1025, _, _, info_1025 = merge_swiglu_neurons_gauge_invariant(wg_1025, wu_1025, wd_1025, target_ffn_size=2)
    g_sorted_1025 = sorted(g_1025.reshape(-1).tolist())
    assert info_1025["sign_conflict_merges"] == 0 and abs(g_sorted_1025[0] + 1.0) < 1e-12 and abs(g_sorted_1025[1] - 1.0) < 1e-12, (
        f"B12 sign-preserving 1025->2 failed: {g_sorted_1025}, {info_1025}"
    )
    # (2) Small positive amplitudes 1e-16 and 2e-16 -> exact weighted centroid 5/3!
    g_tiny, _, _, _ = merge_swiglu_neurons_gauge_invariant(
        torch.tensor([[1.0], [2.0]], dtype=torch.float64),
        torch.tensor([[1.0e-8], [2.0e-8]], dtype=torch.float64),
        torch.tensor([[1.0e-8, 1.0e-8]], dtype=torch.float64),
        target_ffn_size=1,
    )
    assert abs(float(g_tiny.item()) - (5.0 / 3.0)) < 1e-12, f"B12 tiny centroid failed: {g_tiny.item()}"
    # (3) Permutation invariance on degenerate I_2 tie (both 2D and embedded in coords 17 & 18 of R^18)!
    wg_i2 = torch.ones((2, 2), dtype=torch.float64)
    wu_i2 = torch.eye(2, dtype=torch.float64)
    wd_i2 = torch.eye(2, dtype=torch.float64)
    _, u_a, d_a, _ = merge_swiglu_neurons_gauge_invariant(wg_i2, wu_i2, wd_i2, target_ffn_size=1)
    _, u_b, d_b, _ = merge_swiglu_neurons_gauge_invariant(wg_i2[[1, 0]], wu_i2[[1, 0]], wd_i2[:, [1, 0]], target_ffn_size=1)
    assert float(torch.linalg.norm(d_a @ u_a - d_b @ u_b).item()) < 1e-13, "B12 I_2 permutation determinism failed"
    wg_18 = torch.ones((2, 18), dtype=torch.float64)
    wu_18 = torch.zeros((2, 18), dtype=torch.float64)
    wd_18 = torch.zeros((18, 2), dtype=torch.float64)
    wu_18[0, 16] = 1.0
    wu_18[1, 17] = 1.0
    wd_18[16, 0] = 1.0
    wd_18[17, 1] = 1.0
    _, u18_a, d18_a, _ = merge_swiglu_neurons_gauge_invariant(wg_18, wu_18, wd_18, target_ffn_size=1)
    _, u18_b, d18_b, _ = merge_swiglu_neurons_gauge_invariant(wg_18[[1, 0]], wu_18[[1, 0]], wd_18[:, [1, 0]], target_ffn_size=1)
    assert float(torch.linalg.norm(d18_a @ u18_a - d18_b @ u18_b).item()) < 1e-13, "B12 18D coords 17-18 permutation invariance failed"
    # (4) Scalable d_ff > 1024 orthogonal opposite gates: 1023 e_1 + e_2 + (-e_2) -> target 2 MUST have 0 sign conflicts!
    wg_orth = torch.zeros((1025, 2), dtype=torch.float64)
    wg_orth[:1023, 0] = 1.0
    wg_orth[1023, 1] = 1.0
    wg_orth[1024, 1] = -1.0
    wu_orth = torch.ones((1025, 2), dtype=torch.float64)
    wd_orth = torch.ones((2, 1025), dtype=torch.float64)
    _, _, _, info_orth = merge_swiglu_neurons_gauge_invariant(wg_orth, wu_orth, wd_orth, target_ffn_size=2)
    assert info_orth["sign_conflict_merges"] == 0, f"B12 orthogonal opposite gates failed: {info_orth}"
    # (5) Extreme reciprocal scale canonicalization (down=1e-200, up=1e100, gate=1e100) preserves exact product!
    sc_ext = _safe_triple_product(
        _safe_vec_norm(torch.tensor([[1.0e-200], [0.0]], dtype=torch.float64), dim=0),
        _safe_vec_norm(torch.tensor([[1.0e100, 0.0]], dtype=torch.float64), dim=1),
        _safe_vec_norm(torch.tensor([[1.0e100, 0.0]], dtype=torch.float64), dim=1),
    )
    assert abs(float(sc_ext.item()) - 1.0) < 1e-12, f"B12 extreme scale triple product failed: {sc_ext.item()}"

    results["swiglu_even_lb_ok"] = 1.0
    results["swiglu_anti_tanh_half"] = tanh_half

    # 11e. logit_rank_lower_bound & cov_sandwich_weightedFrob_transfer
    v_lr, n_lr, ds_lr = 12, 10, 4
    z_t_lr = torch.randn((v_lr, n_lr), generator=gen, dtype=torch.float64)
    p_v_lr = torch.eye(v_lr, dtype=torch.float64) - torch.ones((v_lr, v_lr), dtype=torch.float64) / float(v_lr)
    p_n_lr = torch.eye(n_lr, dtype=torch.float64) - torch.ones((n_lr, n_lr), dtype=torch.float64) / float(n_lr)
    sv_zt = torch.linalg.svdvals(p_v_lr @ z_t_lr @ p_n_lr)
    z_s_lr = (
        torch.randn((v_lr, ds_lr), generator=gen, dtype=torch.float64)
        @ torch.randn((ds_lr, n_lr), generator=gen, dtype=torch.float64)
        + torch.randn((v_lr, 1), generator=gen, dtype=torch.float64)
    )
    assert _op_norm(p_v_lr @ (z_t_lr - z_s_lr) @ p_n_lr) >= float(sv_zt[ds_lr].item()) - tol
    sig_tr = torch.diag(torch.tensor([3.0, 2.0, 1.0, 0.5], dtype=torch.float64))
    eps_sw = 0.1
    sig_hat = (1.0 + 0.05) * sig_tr
    e_sw = torch.randn((3, 4), generator=gen, dtype=torch.float64)
    j_tr = float(torch.trace(e_sw @ sig_tr @ e_sw.transpose(0, 1)).item())
    j_hat = float(torch.trace(e_sw @ sig_hat @ e_sw.transpose(0, 1)).item())
    assert (1.0 - eps_sw) * j_tr - tol <= j_hat <= (1.0 + eps_sw) * j_tr + tol

    # 12. ViT -> BiExpScan2D + Summary Relay + B9 tiny-F exactness regression!
    h_v, w_v = 4, 4
    p_v = h_v * w_v
    a_samps = F.softmax(torch.randn((6, p_v, p_v), generator=gen, dtype=torch.float64), dim=-1)
    f_met = torch.randn((p_v, 5), generator=gen, dtype=torch.float64)
    vit_res = fit_axial_biexp_and_summary_relay(a_samps, h_v, w_v, f_metric=f_met, summary_rank=3, ridge=0.0)
    assert vit_res["normal_eq_max_res"] < 1e-10 and vit_res["normal_eq_rel_res"] < 1e-12
    assert abs(vit_res["total_op_err"] - vit_res["eckart_young_lb"]) < 1e-12
    lhs_var = sum(float((((a_samps[i] - vit_res["k_scan"]) @ f_met) ** 2).sum().item()) for i in range(6))
    rhs_var = vit_res["content_var_lb"] + 6.0 * vit_res["dict_residual_frob_sq"]
    assert abs(lhs_var - rhs_var) < 1e-10
    # B9 regression: scalar target=1, F=1e-7 -> exact c_star=1.0!
    vit_tiny = fit_axial_biexp_and_summary_relay(
        torch.ones((1, 1, 1), dtype=torch.float64), 1, 1,
        bands=((0.0, 0.0),), f_metric=torch.full((1, 1), 1.0e-7, dtype=torch.float64), summary_rank=0, ridge=0.0,
    )
    assert abs(float(vit_tiny["c_star"][0].item()) - 1.0) < 1e-12 and vit_tiny["normal_eq_rel_res"] < 1e-12
    results["vit_axial_relay_err"] = abs(vit_res["total_op_err"] - vit_res["eckart_young_lb"])

    # 13. Mixed secant + remote-omission retrieval cert + B13b missing-record rejection!
    q_ms = torch.randn(5, generator=gen, dtype=torch.float64)
    k_ms = torch.randn((16, 5), generator=gen, dtype=torch.float64) * 0.4
    v_ms = torch.randn((16, 4), generator=gen, dtype=torch.float64) * 0.5
    om_ms = torch.rand(16, generator=gen, dtype=torch.float64) + 0.2
    ms_res = eval_mixed_secant_remote_cert(
        q_ms, k_ms, v_ms, om_ms,
        page_members=[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
        opened_pages=[0],
        omitted_pages=[3],
        u_null=1.5,
        tau=0.7,
        secant_rank=2,
    )
    assert ms_res["valid"], f"paged_mixed_secant_remote_cert failed: {ms_res}"
    # B13b regression: missing record in page_members MUST raise ValueError!
    _assert_raises(
        ValueError,
        lambda: eval_mixed_secant_remote_cert(
            torch.ones(1, dtype=torch.float64),
            torch.zeros((2, 1), dtype=torch.float64),
            torch.tensor([[0.0], [1.0e-12]], dtype=torch.float64),
            torch.ones(2, dtype=torch.float64),
            page_members=[[0]],
            opened_pages=[0],
            omitted_pages=[],
            u_null=1.0,
            tau=1.0,
        ),
        "B13b missing record in page_members rejection",
    )
    # Extreme-scale mixed secant check (v ~ 1e-200) AND combined log(prior)+score shift check (scores=[0,-800], priors=[1e-100,1e300])!
    ms_tiny = eval_mixed_secant_remote_cert(
        q_ms, k_ms, v_ms * 1.0e-200, om_ms,
        page_members=[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
        opened_pages=[0],
        omitted_pages=[3],
        u_null=1.5,
        tau=0.7,
        secant_rank=2,
    )
    assert ms_tiny["valid"] and ms_tiny["eps_r"] < 1.0e-195, f"Tiny-scale mixed secant failed: {ms_tiny}"
    ms_prior = eval_mixed_secant_remote_cert(
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([[0.0], [-800.0]], dtype=torch.float64),
        torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        torch.tensor([1.0e-100, 1.0e300], dtype=torch.float64),
        page_members=[[0], [1]],
        opened_pages=[0],
        omitted_pages=[1],
        u_null=1.0e-200,
        tau=1.0,
        secant_rank=0,
    )
    assert ms_prior["valid"] and ms_prior["actual_l2"] > 0.99 and ms_prior["eps_r"] >= ms_prior["actual_l2"], (
        f"B13b mixed-secant log-prior shift failed: {ms_prior}"
    )
    results["mixed_secant_remote_ok"] = 1.0

    # 14. Pulled-back fusion cert, oscillation NaN guard, O6 3-leg drift, O6 primal-dual, twoRailBudget & Rank Allocators!
    d_h_f, d_r_f, d_f_f, v_f = 8, 6, 10, 12
    w_ih = torch.randn((d_f_f, d_h_f), generator=gen, dtype=torch.float64) * 0.2
    w_ir = torch.randn((d_f_f, d_r_f), generator=gen, dtype=torch.float64) * 0.2
    b_i = torch.randn(d_f_f, generator=gen, dtype=torch.float64) * 0.1
    w_o = torch.randn((d_h_f, d_f_f), generator=gen, dtype=torch.float64) * 0.2
    w_ht = torch.randn((v_f, d_h_f), generator=gen, dtype=torch.float64) * 0.5
    w_hs = w_ht + 0.01 * torch.randn((v_f, d_h_f), generator=gen, dtype=torch.float64)
    b_ht = torch.zeros(v_f, dtype=torch.float64)
    b_hs = torch.zeros(v_f, dtype=torch.float64)
    c_t = torch.zeros(v_f, dtype=torch.float64)
    c_s = torch.zeros(v_f, dtype=torch.float64)
    h_t_f = torch.randn(d_h_f, generator=gen, dtype=torch.float64)
    h_s_f = h_t_f + 0.02 * torch.randn(d_h_f, generator=gen, dtype=torch.float64)
    r_t_f = torch.randn(d_r_f, generator=gen, dtype=torch.float64)
    r_s_f = r_t_f + 0.02 * torch.randn(d_r_f, generator=gen, dtype=torch.float64)
    eps_h_f = float(torch.linalg.vector_norm(h_t_f - h_s_f).item())
    eps_r_f = float(torch.linalg.vector_norm(r_t_f - r_s_f).item())
    h_out_t_f = h_t_f + w_o @ torch.tanh(w_ih @ h_t_f + w_ir @ r_t_f + b_i)
    r_out_b = float(torch.linalg.vector_norm(h_out_t_f).item())
    pb_res = eval_pulled_back_fusion_logit_cert(
        w_ih, w_ir, b_i, w_o, w_ht, w_hs, b_ht, b_hs, c_t, c_s,
        h_t_f, h_s_f, r_t_f, r_s_f, eps_h_f, eps_r_f,
        torch.ones(d_f_f, dtype=torch.float64), r_out_b, torch.tanh,
    )
    assert pb_res["violations"] == 0 and pb_res["premises_valid"]
    # B13b regression: understated eps_h MUST fail closed!
    pb_bad = eval_pulled_back_fusion_logit_cert(
        w_ih, w_ir, b_i, w_o, w_ht, w_hs, b_ht, b_hs, c_t, c_s,
        h_t_f, h_s_f, r_t_f, r_s_f, 0.0, eps_r_f,
        torch.ones(d_f_f, dtype=torch.float64), r_out_b, torch.tanh,
    )
    assert (not pb_bad["premises_valid"]) and pb_bad["violations"] > 0 and math.isinf(pb_bad["eps_logit"])

    # B13b regression: common huge bias 1e16 + copy (1, 2) encloses FP64 rounding inside eps_logit (>= observed 2.0)!
    pb_bias = eval_pulled_back_fusion_logit_cert(
        torch.zeros((1, 1), dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        torch.zeros((2, 1), dtype=torch.float64),
        torch.zeros((2, 1), dtype=torch.float64),
        torch.tensor([1.0e16, 0.0], dtype=torch.float64),
        torch.tensor([1.0e16, 0.0], dtype=torch.float64),
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        torch.tensor([2.0, 0.0], dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        0.0,
        0.0,
        torch.ones(1, dtype=torch.float64),
        0.0,
        torch.tanh,
    )
    assert pb_bias["violations"] == 0 and pb_bias["eps_logit"] >= 2.0, f"B13b fusion bias enclosure failed: {pb_bias}"

    # B13b regressions: oscillation [1e308, -1e308], opposite extreme, AND independently centered [0,1e-12] vs [1e5,1e5]!
    z_ext = torch.tensor([[1.0e308, -1.0e308]], dtype=torch.float64)
    osc_eq = eval_logit_oscillation_certs(z_ext, z_ext)
    assert osc_eq["violations"] == 0 and math.isfinite(osc_eq["ce_diff_max"]) and math.isfinite(osc_eq["kl_T_to_S_max"])
    osc_opp = eval_logit_oscillation_certs(z_ext, -z_ext)
    assert osc_opp["violations"] > 0
    osc_shift = eval_logit_oscillation_certs(
        torch.tensor([[0.0, 1.0e-12]], dtype=torch.float64),
        torch.tensor([[1.0e5, 1.0e5]], dtype=torch.float64),
    )
    assert (
        osc_shift["violations"] == 0
        and abs(osc_shift["oscillation_D_max"] - 1.0e-12) < 1e-24
        and osc_shift["tv_l1_max"] <= osc_shift["tv_bound_osc_max"] + 1e-24
    ), f"B13b centered oscillation failed: {osc_shift}"

    # B13c regressions: cancellation- & underflow-free O6 3-leg drift + overflow-safe twoRailBudget!
    w1_o, w2_o, w3_o = [torch.randn((4, 4), generator=gen, dtype=torch.float64) for _ in range(3)]
    d1_o, d2_o, d3_o = [0.05 * torch.randn((4, 4), generator=gen, dtype=torch.float64) for _ in range(3)]
    actual_o6_drift = _op_norm((w1_o + d1_o) @ (w2_o + d2_o) @ (w3_o + d3_o) - w1_o @ w2_o @ w3_o)
    bound_o6_drift = o6_three_leg_drift_bound(
        _op_norm(w1_o), _op_norm(w2_o), _op_norm(w3_o), _op_norm(d1_o), _op_norm(d2_o), _op_norm(d3_o)
    )
    assert actual_o6_drift <= bound_o6_drift + tol
    assert o6_three_leg_drift_bound(1.0, 1.0, 1.0, 1.0e-17, 0.0, 0.0) == 1.0e-17
    drift_u = o6_three_leg_drift_bound(1.0e-200, 1.0e-200, 0.0, 0.0, 0.0, 1.0e200)
    assert abs(drift_u - 1.0e-200) <= 1.0e-214, f"B13c underflow drift failed: {drift_u}"
    _assert_raises(
        ValueError,
        lambda: unroll_two_rail_budget([(-1.0, 0.0, 0.0, 1.0)], [(0.0, 0.0)], 1.0, 1.0),
        "B13b negative twoRailBudget rejection",
    )
    eu_ovf, ev_ovf = unroll_two_rail_budget(
        [(1.0e200, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
        [(0.0, 0.0), (0.0, 0.0)],
        1.0e200,
        1.0,
    )
    assert math.isinf(eu_ovf) and math.isinf(ev_ovf), f"B13c twoRail overflow produced NaN/finite: {(eu_ovf, ev_ovf)}"

    # B13a regressions: O6 primal-dual negative r2 rejection, 1e-13 nuclear subgrad, tiny residual & nonlinear diagnosis!
    m_pd = 10
    p_blks, b_dim = 2, 2
    n_clos_g = p_blks * b_dim * b_dim
    j_clos = torch.randn((m_pd, n_clos_g), generator=gen, dtype=torch.float64)
    delta_true = 0.2 * torch.randn(n_clos_g, generator=gen, dtype=torch.float64)
    r_under = -(j_clos @ delta_true)
    diag_under = certify_o6_primal_dual_healing(
        r_under,
        [HealingGroupSpec("clos_leg", j_clos, budget=1.0, norm_type="clos_block", block_shape=(p_blks, b_dim, b_dim))],
    )
    assert diag_under.dual_lower_lin <= diag_under.primal_upper_lin + 1e-8
    assert diag_under.diagnosis == "under_healed"
    u_j, _, _ = torch.linalg.svd(j_clos, full_matrices=True)
    r_orth = u_j[:, -1] * 2.0
    diag_ceil = certify_o6_primal_dual_healing(
        r_orth + 0.05 * (j_clos @ delta_true),
        [HealingGroupSpec("clos_leg", j_clos, budget=0.01, norm_type="clos_block", block_shape=(p_blks, b_dim, b_dim))],
    )
    assert diag_ceil.dual_lower_lin <= diag_ceil.primal_upper_lin + 1e-8
    assert diag_ceil.dual_lower_lin > 0.0 and diag_ceil.diagnosis == "capacity_ceiling"
    diag_nl = certify_o6_primal_dual_healing(
        r_orth + 0.05 * (j_clos @ delta_true),
        [HealingGroupSpec("clos_leg", j_clos, budget=0.01, norm_type="clos_block", block_shape=(p_blks, b_dim, b_dim))],
        r2_remainder=0.1,
    )
    assert abs(diag_nl.dual_lower_nl - max(0.0, diag_nl.dual_lower_lin - 0.1)) < 1e-12
    # B13a: negative r2 rejected, 1e-13 nuclear subgrad == 1.0, tiny nonzero residual preserved!
    _assert_raises(
        ValueError,
        lambda: certify_o6_primal_dual_healing(torch.ones(1, dtype=torch.float64), [], r2_remainder=-1.0),
        "B13a negative r2_remainder rejection",
    )
    spec_sc = HealingGroupSpec("sc", torch.ones((1, 1), dtype=torch.float64), budget=1.0, norm_type="spectral", block_shape=(1, 1))
    nrm_sc, sub_sc = _group_dual_norm_and_subgrad(torch.tensor([1.0e-13], dtype=torch.float64), spec_sc)
    assert abs(nrm_sc - 1.0e-13) < 1e-25 and abs(float(sub_sc.item()) - 1.0) < 1e-12
    diag_tiny_r = certify_o6_primal_dual_healing(torch.tensor([1.0e-17], dtype=torch.float64), [])
    assert abs(diag_tiny_r.current_residual_l2 - 1.0e-17) < 1e-30
    diag_inc = certify_o6_primal_dual_healing(r_under, [HealingGroupSpec("clos_leg", j_clos, budget=1.0, norm_type="clos_block", block_shape=(p_blks, b_dim, b_dim))], r2_remainder=float(torch.linalg.vector_norm(r_under).item()))
    assert diag_inc.diagnosis == "inconclusive"
    # B13a Round 3 regressions: 2^54 / 3 outward-enclosed primal bound >= 1.0 AND reachable positive-residual near_optimal!
    r_54 = float(2 ** 54)
    j_54 = float(r_54 / 3.0)
    diag_54 = certify_o6_primal_dual_healing(
        torch.tensor([r_54], dtype=torch.float64),
        [HealingGroupSpec("sc54", torch.tensor([[j_54]], dtype=torch.float64), budget=3.0, norm_type="l2")],
    )
    assert diag_54.primal_upper_lin >= 1.0 and diag_54.dual_lower_lin <= 1.0, (
        f"B13a 2^54/3 outward enclosure failed: primal={diag_54.primal_upper_lin}, dual={diag_54.dual_lower_lin}"
    )
    diag_near = certify_o6_primal_dual_healing(
        torch.tensor([1.0], dtype=torch.float64),
        [HealingGroupSpec("near", torch.tensor([[1.0]], dtype=torch.float64), budget=0.10, norm_type="l2")],
        r2_remainder=0.08,
    )
    assert diag_near.diagnosis == "near_optimal", f"B13a near_optimal unreachable: {diag_near.diagnosis}"
    eu_tr, ev_tr = unroll_two_rail_budget([(1.0, 0.2, 0.3, 1.0), (1.0, 0.1, 0.2, 1.0)], [(0.1, 0.05), (0.05, 0.1)], 0.01, 0.02)
    assert eu_tr > 0.0 and ev_tr > 0.0
    results["o6_primal_dual_ok"] = 1.0

    # B11 regressions: Hankel & Asymmetric Delta exact DP + constraint rejections!
    sv_a = torch.tensor([10.0, 5.0, 1.0, 0.1], dtype=torch.float64)
    sv_b = torch.tensor([2.0, 0.5, 0.1, 0.05], dtype=torch.float64)
    h_ranks, _ = allocate_hankel_cut_budget([sv_a, sv_b], total_budget=4, min_rank=1)
    assert h_ranks == [3, 1], f"Unexpected Hankel ranks: {h_ranks}"
    _assert_raises(
        ValueError,
        lambda: allocate_hankel_cut_budget([torch.tensor([2.0, 1.0], dtype=torch.float64)], total_budget=5, min_rank=3),
        "B11 infeasible min_rank rejection in Hankel allocator",
    )
    _assert_raises(
        ValueError,
        lambda: allocate_hankel_cut_budget([sv_a], total_budget=2, weights=[-1.0]),
        "B11 negative weight rejection in Hankel allocator",
    )
    # B11 DP optimality regression: k=(26,25,19,17,13), v=(36,27,16,13,8), budget=9 -> exact (4,2) obj 0.50 (NOT greedy (1,5) 0.74!)
    gk_dp = torch.diag(torch.tensor([26.0, 25.0, 19.0, 17.0, 13.0], dtype=torch.float64)).unsqueeze(0)
    gv_dp = torch.diag(torch.tensor([36.0, 27.0, 16.0, 13.0, 8.0], dtype=torch.float64)).unsqueeze(0)
    rk_dp, rv_dp, dp_info = allocate_asymmetric_delta_ranks([gk_dp], [gv_dp], total_state_budget=9)
    assert (rk_dp[0], rv_dp[0]) == (4, 2) and abs(dp_info["objective"] - 0.50) < 1e-12, (
        f"B11 exact DP regression failed: got ({rk_dp[0]}, {rv_dp[0]}), obj={dp_info['objective']}"
    )
    # B11 Round 3 regression: weights * 1e-16 MUST return identical exact (4, 2) with objective 5e-17!
    rk_dp_s, rv_dp_s, dp_info_s = allocate_asymmetric_delta_ranks(
        [gk_dp], [gv_dp], total_state_budget=9, key_weight=1.0e-16, val_weight=1.0e-16
    )
    assert (rk_dp_s[0], rv_dp_s[0]) == (4, 2) and abs(dp_info_s["objective"] - 5.0e-17) < 1e-28, (
        f"B11 scaled-weight exact DP regression failed: got ({rk_dp_s[0]}, {rv_dp_s[0]}), obj={dp_info_s['objective']}"
    )
    _assert_raises(
        ValueError,
        lambda: allocate_asymmetric_delta_ranks(
            [torch.eye(4, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1)],
            [torch.eye(4, dtype=torch.float64).unsqueeze(0).repeat(3, 1, 1)],
            total_state_budget=32,
        ),
        "B11 non-divisible H_k=2, H_v=3 rejection",
    )
    _assert_raises(
        ValueError,
        lambda: allocate_asymmetric_delta_ranks([gk_dp], [gv_dp], total_state_budget=100, min_r_k=6),
        "B11 infeasible min_r_k > d_k rejection",
    )
    results["asym_delta_alloc_ok"] = 1.0

    # --- Round 4 Adversarial Regressions (B3, B6, B9, B11, B12, B13a/b/c) ---
    # R4-B3: Contradictory eps_r_analytical_max > eps_r_max AND post-correction tol overflow rejected!
    ok_r4_b3_a, _ = _validate_retrieval_cert_dict(
        {
            "mode": "paged_secant",
            "all_certified": True,
            "tol_satisfied": True,
            "eps_r_max": 0.0,
            "eps_r": torch.zeros((1, 1, 1), dtype=torch.float64),
            "eps_r_fp_max": 0.0,
            "eps_r_analytical_max": 5.0,
        },
        expected_mode="paged_secant",
        page_open_tol=1.0,
        expected_grid_shape=(1, 1, 1),
    )
    assert not ok_r4_b3_a, "R4-B3 contradictory eps_r_analytical_max=5.0 was accepted"
    ok_r4_b3_t, _ = _validate_retrieval_cert_dict(
        {
            "mode": "paged_secant",
            "all_certified": True,
            "tol_satisfied": True,
            "eps_r_max": 1.0,
            "eps_r": torch.tensor([[[1.0 + 2.0e-16]]], dtype=torch.float64),
        },
        expected_mode="paged_secant",
        page_open_tol=1.0,
        expected_grid_shape=(1, 1, 1),
    )
    assert not ok_r4_b3_t, "R4-B3 post-correction page_open_tol bypass was accepted"

    # R4-B6: Stored FP64 subnormal frame rejected under flush_denormal(True), AND shape broadcast rejected!
    sub_frame_f64 = torch.tensor([[[1.0], [float(2.0 ** -1023)]]], dtype=torch.float64)
    probe_f32 = torch.tensor([float(2.0 ** -127)], dtype=torch.float32)
    prior_ftz_s0 = float((probe_f32 + 0.0).item()) == 0.0
    torch.set_flush_denormal(True)
    try:
        assert not _is_coord_selection_frame(sub_frame_f64), "R4-B6 stored FP64 subnormal frame accepted under FTZ"
        _assert_raises(
            ValueError,
            lambda: _project_conv1d_weight_through_frames(
                torch.ones((6, 1, 3), dtype=torch.float64), sub_frame_f64, sub_frame_f64, d_k_t=2, d_v_t=2
            ),
            "R4-B6 stored FP64 subnormal frame conv projection rejection under FTZ",
        )
    finally:
        torch.set_flush_denormal(prior_ftz_s0)
    _assert_raises(
        ValueError,
        lambda: _project_conv1d_weight_through_frames(
            torch.ones((6, 1, 3), dtype=torch.float64),
            torch.ones((1, 1, 1), dtype=torch.float64),
            torch.ones((1, 1, 1), dtype=torch.float64),
            d_k_t=2,
            d_v_t=2,
        ),
        "R4-B6 frame source dim broadcast (1,1,1) vs d_k_t=2 rejection",
    )

    # R4-B9: Identity-weighted B3 (no condition squaring) + 4,225-var G_{0:2,0:2} weighted B2 exact LSQR!
    b1_r4 = torch.tensor([[[1.0, 0.0], [1.0, float(2.0 ** -27)]]], dtype=torch.float64)  # [1, 2, 2]
    b2_r4 = torch.ones((2, 1, 1), dtype=torch.float64)  # [2, 1, 1]
    w_r4_b3 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)  # [1, 2]
    b3_w_r4 = _clos3_weighted_ls_b3(
        w_r4_b3, b1_r4, b2_r4, m_g=torch.eye(1, dtype=torch.float64), m_s=torch.eye(2, dtype=torch.float64), ridge=0.0
    )
    res_b3_r4 = float(_safe_vec_norm((clos_dense(b1_r4, b2_r4, b3_w_r4) - w_r4_b3).reshape(-1)).item())
    assert res_b3_r4 < 1e-6, f"R4-B9 identity-weighted B3 squared conditioning: res={res_b3_r4}"

    b_65 = 65
    g_65 = torch.eye(b_65, dtype=torch.float64)
    g_65[0, 1] = 1.0
    g_65[1, 1] = float(2.0 ** -27)
    w_65 = torch.zeros((b_65, b_65), dtype=torch.float64)
    w_65[0, 0] = -float(2 ** 27)
    w_65[1, 0] = float(2 ** 27)
    b1_65 = torch.ones((b_65, 1, 1), dtype=torch.float64)
    b3_65 = torch.ones((b_65, 1, 1), dtype=torch.float64)
    b2_65 = clos3_weighted_ls_b2(w_65, b1_65, b3_65, g_left=g_65, s_right=None, ridge=0.0)
    res_65 = float(_safe_vec_norm((g_65 @ (clos_dense(b1_65, b2_65, b3_65) - w_65)).reshape(-1)).item())
    assert res_65 < 1e-8, f"R4-B9 4,225-var weighted B2 LSQR failed: weighted_res={res_65}"

    # R4-B11: Extreme weight ratio (2^600 vs 2^-600 AND 1.0 vs 1e-20) retains positive val_weight in exact DP!
    rk_r4_11, rv_r4_11, info_r4_11 = allocate_asymmetric_delta_ranks(
        [torch.eye(1, dtype=torch.float64).unsqueeze(0)],
        [torch.eye(2, dtype=torch.float64).unsqueeze(0)],
        total_state_budget=2,
        key_weight=float(2.0 ** 600),
        val_weight=float(2.0 ** -600),
    )
    assert (rk_r4_11[0], rv_r4_11[0]) == (1, 2) and info_r4_11["objective"] == 0.0 and info_r4_11["solver"] == "exact_dp", (
        f"R4-B11 extreme weight ratio failed: got ({rk_r4_11[0]}, {rv_r4_11[0]}), info={info_r4_11}"
    )
    rk_r4_11b, rv_r4_11b, info_r4_11b = allocate_asymmetric_delta_ranks(
        [torch.eye(2, dtype=torch.float64).unsqueeze(0), torch.eye(1, dtype=torch.float64).unsqueeze(0)],
        [torch.eye(1, dtype=torch.float64).unsqueeze(0).repeat(3, 1, 1), torch.eye(2, dtype=torch.float64).unsqueeze(0)],
        total_state_budget=5,
        key_weight=1.0,
        val_weight=1.0e-20,
    )
    assert (rk_r4_11b, rv_r4_11b) == ([1, 1], [1, 2]) and info_r4_11b["solver"] == "exact_dp", (
        f"R4-B11 1.0 vs 1e-20 absorption test failed: ({rk_r4_11b}, {rv_r4_11b})"
    )

    # R4-B12: (a) 1,025-neuron conflict-free split; (b) pre-clustering permutation invariance; (c) outward-enclosed merge cert!
    g_1025 = torch.cat([
        torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(1022, 1),
        torch.tensor([[1.0, 2.0], [1.0, -2.0], [0.0, -1.0]], dtype=torch.float64),
    ], dim=0)
    u_1025 = torch.ones((1025, 2), dtype=torch.float64)
    d_1025 = torch.ones((2, 1025), dtype=torch.float64)
    _, _, _, m_1025 = merge_swiglu_neurons_gauge_invariant(g_1025, u_1025, d_1025, target_ffn_size=2)
    assert m_1025["sign_conflict_merges"] == 0, f"R4-B12a 1,025-neuron conflict split failed: {m_1025}"

    # Also test perturbed unique 1,025 neurons (wider 0..1e-2 span ensuring all 1,025 directions reach BFS bipartition!)
    eps_pert = torch.linspace(0.0, 1.0e-2, 1022, dtype=torch.float64).unsqueeze(1)
    g_1025p = torch.cat([
        torch.cat([torch.ones((1022, 1), dtype=torch.float64), eps_pert], dim=1),
        torch.tensor([[1.0, 2.0], [1.0, -2.0], [0.0, -1.0]], dtype=torch.float64),
    ], dim=0)
    g_1025p_u = g_1025p / _safe_vec_norm(g_1025p, dim=1, keepdim=True)
    dedup_grps_p, _, _, _ = _deduplicate_swiglu_directions(
        g_1025p_u, g_1025p_u, torch.ones(1025, dtype=torch.float64), g_1025p.device
    )
    assert len(dedup_grps_p) == 1025, f"R4-B12a perturbed 1,025 test collapsed directions: {len(dedup_grps_p)}"
    _, _, _, m_1025p = merge_swiglu_neurons_gauge_invariant(g_1025p, u_1025, d_1025, target_ffn_size=2)
    assert m_1025p["sign_conflict_merges"] == 0, f"R4-B12a perturbed 1,025-neuron BFS split failed: {m_1025p}"

    g_i3 = torch.ones((3, 3), dtype=torch.float64)
    u_i3 = torch.eye(3, dtype=torch.float64)
    d_i3 = torch.eye(3, dtype=torch.float64)
    go_012, uo_012, do_012, _ = merge_swiglu_neurons_gauge_invariant(g_i3, u_i3, d_i3, target_ffn_size=2)
    perm_210 = torch.tensor([2, 1, 0], dtype=torch.long)
    go_210, uo_210, do_210, _ = merge_swiglu_neurons_gauge_invariant(g_i3[perm_210], u_i3[perm_210], d_i3[:, perm_210], target_ffn_size=2)
    amp_012 = do_012 @ uo_012
    amp_210 = do_210 @ uo_210
    assert float(_safe_vec_norm((amp_012 - amp_210).reshape(-1)).item()) < 1e-13, "R4-B12b I_3 permutation invariance failed"

    g_250 = torch.full((2, 1), float(2 ** 50), dtype=torch.float64)
    u_250 = torch.tensor([[1.0], [6.0]], dtype=torch.float64)
    d_250 = torch.tensor([[1.0, 6.0]], dtype=torch.float64)
    _, _, _, m_250 = merge_swiglu_neurons_gauge_invariant(g_250, u_250, d_250, target_ffn_size=1, r_bound=1.0)
    assert m_250["total_merge_cert_bound"] >= 8.0, f"R4-B12c g=2^50 cert underestimated 8.0: {m_250}"

    g_ext = torch.full((2, 2), 1.0e200, dtype=torch.float64)
    u_ext = torch.eye(2, dtype=torch.float64) * 1.0e-200
    d_ext = torch.eye(2, dtype=torch.float64) * 1.0e-200
    _, _, _, m_ext = merge_swiglu_neurons_gauge_invariant(g_ext, u_ext, d_ext, target_ffn_size=1, r_bound=math.sqrt(2.0))
    assert m_ext["total_merge_cert_bound"] >= 2.0e-200, f"R4-B12c u=d=1e-200,g=1e200 cert underflowed: {m_ext}"

    # R4-B13a: Strict exact-rational L2 primal feasibility AND A=2^60 dual J^T y cancellation enclosure!
    diag_l2_r4 = certify_o6_primal_dual_healing(
        torch.tensor([10.0], dtype=torch.float64),
        [HealingGroupSpec("l2_3", torch.ones((1, 3), dtype=torch.float64), budget=1.0, norm_type="l2")],
    )
    d_l2_rat = diag_l2_r4.feasible_deltas["l2_3"].detach().cpu().tolist()
    sq_norm_rat = sum(Fraction(v) * Fraction(v) for v in d_l2_rat)
    assert sq_norm_rat <= Fraction(1), f"R4-B13a exact rational primal norm^2 exceeded 1: {float(sq_norm_rat - 1):.3e}"

    a_60 = float(2 ** 60)
    j_a60 = torch.tensor([[a_60, 1.0, -a_60], [-a_60, a_60, 1.0], [1.0, -a_60, a_60]], dtype=torch.float64)
    diag_a60 = certify_o6_primal_dual_healing(
        torch.ones(3, dtype=torch.float64),
        [HealingGroupSpec("linf_a60", j_a60, budget=1.0, norm_type="linf")],
    )
    assert diag_a60.dual_lower_lin <= 0.0, f"R4-B13a A=2^60 dual lower exceeded true opt 0: {diag_a60.dual_lower_lin}"

    # R4-B13b: TwoSum oscillation [0, 1e-14, -500] vs [1000, 1000, 500] AND mixed-secant common score shift + cancellation!
    osc_r4 = eval_logit_oscillation_certs(
        torch.tensor([[0.0, 1.0e-14, -500.0]], dtype=torch.float64),
        torch.tensor([[1000.0, 1000.0, 500.0]], dtype=torch.float64),
    )
    assert osc_r4["violations"] == 0 and abs(osc_r4["oscillation_D_max"] - 1.0e-14) < 1e-26 and osc_r4["tv_l1_max"] >= 4.9e-15, (
        f"R4-B13b TwoSum oscillation failed: {osc_r4}"
    )
    sec_r4_shift = eval_mixed_secant_remote_cert(
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([[float(2 ** 54)], [float(2 ** 54)]], dtype=torch.float64),
        torch.tensor([[-1.0], [1.0]], dtype=torch.float64),
        torch.tensor([1.0, 2.0], dtype=torch.float64),
        [[0], [1]],
        [0],
        [1],
        u_null=1.0,
        tau=1.0,
    )
    assert (
        sec_r4_shift["valid"]
        and abs(sec_r4_shift["actual_l2"] - (4.0 / 3.0)) < 1e-12
        and sec_r4_shift["eps_r"] >= sec_r4_shift["actual_l2"]
    ), f"R4-B13b mixed-secant k=2^54 prior shift failed: {sec_r4_shift}"
    sec_r4_cancel = eval_mixed_secant_remote_cert(
        torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0], [1.0, float(2 ** 54), -float(2 ** 54)]], dtype=torch.float64),
        torch.tensor([[-1.0], [1.0]], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        [[0], [1]],
        [0],
        [1],
        u_null=1.0,
        tau=1.0,
    )
    assert (not sec_r4_cancel["valid"]) and math.isinf(sec_r4_cancel["eps_r"]), (
        f"R4-B13b 3D score cancellation failed to fail closed: {sec_r4_cancel}"
    )

    # R4-B13c: Exponent-scaled two-rail recurrence recovers exact (1, 1) across 2^-1200 intermediate!
    a_600 = float(2.0 ** 600)
    a_m600 = float(2.0 ** -600)
    eu_r4, ev_r4 = unroll_two_rail_budget(
        [(a_m600, 0.0, 0.0, 1.0), (a_600, 0.0, 0.0, 1.0), (a_600, 0.0, 0.0, 1.0)],
        [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        a_m600,
        1.0,
    )
    assert abs(eu_r4 - 1.0) <= 1e-15 and abs(ev_r4 - 1.0) <= 1e-15, f"R4-B13c rail underflow failed: {(eu_r4, ev_r4)}"

    # --- Round 5 Adversarial Regressions (B3, B9, B11, B12, B13a/b/c) ---
    # Construct stored IEEE subnormals BEFORE enabling flush-denormal!
    r5_sub_grid_np = np.full((1, 1, 1), 2.0 ** -127, dtype=np.float32)
    r5_sub_s32_np = np.float32(2.0 ** -127)
    r5_sub_f64_s = float(2.0 ** -1023)
    prior_ftz_r5 = float((probe_f32 + 0.0).item()) == 0.0

    # R5-B3: Stored np.float32 subnormal grid & scalar rejected under flush-denormal!
    torch.set_flush_denormal(True)
    try:
        ok_r5_b3_g, _ = _validate_retrieval_cert_dict(
            {"mode": "paged_secant", "all_certified": True, "tol_satisfied": True, "eps_r_max": 0.0, "eps_r": r5_sub_grid_np},
            expected_mode="paged_secant", page_open_tol=1.0, expected_grid_shape=(1, 1, 1),
        )
        assert not ok_r5_b3_g, "R5-B3 non-Tensor np.float32 subnormal grid accepted under FTZ"
        ok_r5_b3_s, _ = _validate_retrieval_cert_dict(
            {"mode": "paged_secant", "all_certified": True, "tol_satisfied": True, "eps_r_max": 0.0, "eps_r": torch.zeros((1, 1, 1), dtype=torch.float64), "eps_r_analytical_max": r5_sub_s32_np},
            expected_mode="paged_secant", page_open_tol=1.0, expected_grid_shape=(1, 1, 1),
        )
        assert not ok_r5_b3_s, "R5-B3 np.float32 subnormal analytical_max accepted under FTZ"
    finally:
        torch.set_flush_denormal(prior_ftz_r5)

    # R5-B9: 4-block 80x80 2^-40 weighted B2 solves; 2^-52 B3/B1 & 4,225-var 2^-50 LSQR raise RuntimeError!
    b1_r5_4 = torch.zeros((4, 2, 20), dtype=torch.float64)
    b1_r5_4[:, 0, 0] = 1.0
    b1_r5_4[:, 1, 0] = 1.0
    b1_r5_4[:, 1, 1] = float(2.0 ** -40)
    b3_r5_4 = torch.zeros((4, 20, 2), dtype=torch.float64)
    b3_r5_4[:, 0, 0] = 1.0
    b3_r5_4[:, 0, 1] = 1.0
    w_r5_4 = torch.zeros((80, 80), dtype=torch.float64)
    w_r5_4[0, 1] = 1.0
    g_r5_4 = torch.eye(80, dtype=torch.float64)
    g_r5_4[79, 79] = 2.0
    b2_r5_4 = clos3_weighted_ls_b2(w_r5_4, b1_r5_4, b3_r5_4, g_left=g_r5_4, s_right=None, ridge=0.0)
    res_r5_4 = float(_safe_vec_norm((g_r5_4 @ (clos_dense(b1_r5_4, b2_r5_4, b3_r5_4) - w_r5_4)).reshape(-1)).item())
    assert res_r5_4 < 1e-3, f"R5-B9 4-block 80x80 2^-40 B2 failed: res={res_r5_4}"

    b1_r5_52 = torch.tensor([[[1.0, 0.0], [1.0, float(2.0 ** -52)]]], dtype=torch.float64)
    b2_r5_52 = torch.ones((2, 1, 1), dtype=torch.float64)
    w_r5_52 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    _assert_raises(
        RuntimeError,
        lambda: _clos3_weighted_ls_b3(
            w_r5_52, b1_r5_52, b2_r5_52, m_g=torch.eye(1, dtype=torch.float64), m_s=torch.eye(2, dtype=torch.float64), ridge=0.0
        ),
        "R5-B9 2^-52 truncated B3 RuntimeError",
    )
    _assert_raises(
        RuntimeError,
        lambda: _clos3_weighted_ls_b1(
            w_r5_52.transpose(0, 1), b2_r5_52.transpose(1, 2), b1_r5_52.transpose(1, 2),
            m_g=torch.eye(2, dtype=torch.float64), m_s=torch.eye(1, dtype=torch.float64), ridge=0.0,
        ),
        "R5-B9 2^-52 truncated B1 RuntimeError",
    )
    g_65_50 = torch.eye(65, dtype=torch.float64)
    g_65_50[0, 1] = 1.0
    g_65_50[1, 1] = float(2.0 ** -50)
    w_65_50 = torch.zeros((65, 65), dtype=torch.float64)
    w_65_50[0, 0] = -float(2 ** 50)
    w_65_50[1, 0] = float(2 ** 50)
    w_65_50[2, 1] = 1.0
    _assert_raises(
        RuntimeError,
        lambda: clos3_weighted_ls_b2(
            w_65_50, torch.ones((65, 1, 1), dtype=torch.float64), torch.ones((65, 1, 1), dtype=torch.float64),
            g_left=g_65_50, s_right=None, ridge=0.0,
        ),
        "R5-B9 4,225-var 2^-50 LSQR false convergence rejection",
    )

    # R5-B11: 5e307*I_4, diag/block-diag(2^600, 2^-600), AND 4-layer 1+2^-52 vs 1 exact DP!
    for sm_11 in ("coord_diag", "eigenvalues"):
        rk_5e, rv_5e, inf_5e = allocate_asymmetric_delta_ranks(
            [torch.eye(1, dtype=torch.float64).unsqueeze(0)],
            [torch.eye(4, dtype=torch.float64).unsqueeze(0) * 5.0e307],
            total_state_budget=4, key_weight=float(2.0 ** -600), val_weight=float(2.0 ** 600), score_mode=sm_11,
        )
        assert (rk_5e[0], rv_5e[0]) == (1, 4) and inf_5e["objective"] == 0.0, f"R5-B11 5e307 {sm_11} failed: {(rk_5e, rv_5e, inf_5e)}"
        rk_dd, rv_dd, inf_dd = allocate_asymmetric_delta_ranks(
            [torch.eye(1, dtype=torch.float64).unsqueeze(0)],
            [torch.diag(torch.tensor([float(2.0 ** 600), float(2.0 ** -600)], dtype=torch.float64)).unsqueeze(0)],
            total_state_budget=2, score_mode=sm_11,
        )
        assert (rk_dd[0], rv_dd[0]) == (1, 2) and inf_dd["objective"] == 0.0, f"R5-B11 diag(2^600,2^-600) {sm_11} failed"
    gv_bdiag = torch.tensor(
        [[[float(2.0 ** 600), 0.0, 0.0], [0.0, float(2.0 ** -600), float(2.0 ** -601)], [0.0, float(2.0 ** -601), float(2.0 ** -600)]]],
        dtype=torch.float64,
    )
    rk_bd, rv_bd, inf_bd = allocate_asymmetric_delta_ranks(
        [torch.eye(1, dtype=torch.float64).unsqueeze(0)], [gv_bdiag], total_state_budget=3, score_mode="eigenvalues"
    )
    assert (rk_bd[0], rv_bd[0]) == (1, 3) and inf_bd["objective"] == 0.0, f"R5-B11 block-diag 2^600/2^-600 failed: {(rk_bd, rv_bd, inf_bd)}"
    rk_4l, rv_4l, _ = allocate_asymmetric_delta_ranks(
        [torch.eye(2, dtype=torch.float64).unsqueeze(0), torch.eye(2, dtype=torch.float64).unsqueeze(0),
         torch.eye(1, dtype=torch.float64).unsqueeze(0), torch.eye(2, dtype=torch.float64).unsqueeze(0)],
        [torch.eye(1, dtype=torch.float64).unsqueeze(0).repeat(3, 1, 1), torch.eye(1, dtype=torch.float64).unsqueeze(0).repeat(3, 1, 1),
         torch.eye(2, dtype=torch.float64).unsqueeze(0), torch.eye(1, dtype=torch.float64).unsqueeze(0)],
        total_state_budget=9, key_weight=1.0 + float(2.0 ** -52), val_weight=1.0,
    )
    assert (rk_4l, rv_4l) == ([1, 1, 1, 2], [1, 1, 1, 1]), f"R5-B11 4-layer 1+2^-52 DP absorption failed: {(rk_4l, rv_4l)}"

    # R5-B12: (a) 1022 e_1 + (1,1.25e-6)/(0,-1)/(-3,0), 1023 e_1, & d=65 conflict; (b) scalar perm; (c) singleton & u=(3,1,1) cert!
    g_r5_c1 = torch.cat([
        torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(1022, 1),
        torch.tensor([[1.0, 1.25e-6], [0.0, -1.0], [-3.0, 0.0]], dtype=torch.float64),
    ], dim=0)
    _, _, _, m_r5_c1 = merge_swiglu_neurons_gauge_invariant(g_r5_c1, u_1025, d_1025, target_ffn_size=2)
    assert m_r5_c1["sign_conflict_merges"] == 0, f"R5-B12a 1022 e_1 conflict split failed: {m_r5_c1}"
    g_r5_c2 = torch.cat([
        torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(1023, 1),
        torch.tensor([[1.0, 1.25e-6], [0.0, -1.0]], dtype=torch.float64),
    ], dim=0)
    _, _, _, m_r5_c2 = merge_swiglu_neurons_gauge_invariant(g_r5_c2, u_1025, d_1025, target_ffn_size=2)
    assert m_r5_c2["sign_conflict_merges"] == 0, f"R5-B12a 1023 e_1 conflict split failed: {m_r5_c2}"
    g_s3 = torch.tensor([[1.0], [2.0], [(7.0 + math.sqrt(73.0)) / 6.0]], dtype=torch.float64)
    u_s3 = torch.ones((3, 1), dtype=torch.float64)
    d_s3 = torch.ones((1, 3), dtype=torch.float64)
    gf_s3, uf_s3, df_s3, _ = merge_swiglu_neurons_gauge_invariant(g_s3, u_s3, d_s3, target_ffn_size=2)
    gr_s3, ur_s3, dr_s3, _ = merge_swiglu_neurons_gauge_invariant(g_s3.flip(0), u_s3.flip(0), d_s3.flip(1), target_ffn_size=2)
    x_s3 = torch.tensor([[1.5]], dtype=torch.float64)
    yf_s3 = (F.silu(x_s3 @ gf_s3.transpose(0, 1)) * (x_s3 @ uf_s3.transpose(0, 1))) @ df_s3.transpose(0, 1)
    yr_s3 = (F.silu(x_s3 @ gr_s3.transpose(0, 1)) * (x_s3 @ ur_s3.transpose(0, 1))) @ dr_s3.transpose(0, 1)
    assert float((yf_s3 - yr_s3).abs().max().item()) < 1e-13, f"R5-B12b scalar perm invariance failed: {yf_s3} vs {yr_s3}"
    x_u1 = torch.tensor([[1.0]], dtype=torch.float64)
    for g_case, u_case, d_case, lbl_case in (
        (
            torch.tensor([[float(2 ** 50)], [-1.0], [-1.0]], dtype=torch.float64),
            torch.tensor([[5.0], [0.0], [0.0]], dtype=torch.float64),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
            "singleton g=2^50 u=(5,0,0)",
        ),
        (
            torch.tensor([[float(2 ** 50)], [-1.0], [-1.0]], dtype=torch.float64),
            torch.tensor([[3.0], [1.0], [1.0]], dtype=torch.float64),
            torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64),
            "singleton g=2^50 u=(3,1,1)",
        ),
        (
            torch.tensor([[float(2 ** 50)], [-1.0], [-1.0]], dtype=torch.float64),
            torch.tensor([[4.0], [1.0], [1.0]], dtype=torch.float64),
            torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64),
            "singleton g=2^50 u=(4,1,1)",
        ),
    ):
        go_c, uo_c, do_c, info_c = merge_swiglu_neurons_gauge_invariant(g_case, u_case, d_case, target_ffn_size=2, r_bound=1.0)
        y_o_c = (F.silu(x_u1 @ g_case.transpose(0, 1)) * (x_u1 @ u_case.transpose(0, 1))) @ d_case.transpose(0, 1)
        y_m_c = (F.silu(x_u1 @ go_c.transpose(0, 1)) * (x_u1 @ uo_c.transpose(0, 1))) @ do_c.transpose(0, 1)
        err_c = float((y_o_c - y_m_c).abs().max().item())
        assert err_c <= info_c["total_merge_cert_bound"], (
            f"R5-B12c {lbl_case} underestimated error: err={err_c} > cert={info_c['total_merge_cert_bound']}"
        )

    # R5-B13a: 1,024-D (1, 2^-27, ...) dimension-aware norm upper AND stored subnormal budget rejection under FTZ!
    r_1024 = torch.full((1024,), float(2.0 ** -27), dtype=torch.float64)
    r_1024[0] = 1.0
    diag_1024 = certify_o6_primal_dual_healing(r_1024, [])
    assert Fraction(diag_1024.primal_upper_lin) ** 2 >= Fraction(1) + Fraction(1023, 2 ** 54), (
        f"R5-B13a 1,024-D norm upper underestimated: {diag_1024.primal_upper_lin!r}"
    )

    # R5-B13b & B13c: FTZ oscillation/secant/healing/rail protections + frexp omega=2^800 + directed-upward rail!
    torch.set_flush_denormal(True)
    try:
        _assert_raises(
            ValueError,
            lambda: certify_o6_primal_dual_healing(
                torch.tensor([1.0], dtype=torch.float64),
                [HealingGroupSpec("g_sub", torch.tensor([[float(2.0 ** 1023)]], dtype=torch.float64), budget=r5_sub_f64_s, norm_type="l2")],
            ),
            "R5-B13a stored subnormal healing budget rejection under FTZ",
        )
        osc_r5_ftz = eval_logit_oscillation_certs(
            torch.zeros((1, 2), dtype=torch.float64),
            torch.tensor([[float(2.0 ** -1022), float(2.0 ** -1022 + 2.0 ** -1023)]], dtype=torch.float64),
        )
        assert osc_r5_ftz["violations"] > 0 and math.isinf(osc_r5_ftz["oscillation_D_max"]), (
            f"R5-B13b oscillation FTZ subnormal diff failed to fail closed: {osc_r5_ftz}"
        )
        sec_r5_ftz = eval_mixed_secant_remote_cert(
            torch.tensor([float(2.0 ** -500)], dtype=torch.float64),
            torch.tensor([[0.0], [float(2.0 ** -523)]], dtype=torch.float64),
            torch.tensor([[-1.0], [1.0]], dtype=torch.float64),
            torch.tensor([1.0, 1.0], dtype=torch.float64),
            [[0], [1]], [0], [1], u_null=1.0, tau=float(2.0 ** 1023),
        )
        assert (not sec_r5_ftz["valid"]) and math.isinf(sec_r5_ftz["eps_r"]), (
            f"R5-B13b mixed-secant FTZ k*q flush failed to fail closed: {sec_r5_ftz}"
        )
        _assert_raises(
            ValueError,
            lambda: unroll_two_rail_budget([], [], r5_sub_f64_s, 1.0),
            "R5-B13c stored subnormal two-rail input rejection under FTZ",
        )
    finally:
        torch.set_flush_denormal(prior_ftz_r5)

    sec_r5_800 = eval_mixed_secant_remote_cert(
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([[0.0], [0.0]], dtype=torch.float64),
        torch.tensor([[-1.0], [1.0]], dtype=torch.float64),
        torch.tensor([float(2.0 ** 800), float(2.0 ** 800) * (1.0 + float(2.0 ** -44))], dtype=torch.float64),
        [[0], [1]], [0], [1], u_null=1.0, tau=1.0,
    )
    assert sec_r5_800["valid"] and sec_r5_800["eps_r"] >= 1.0 + float(2.0 ** -44) / (2.0 + float(2.0 ** -44)), (
        f"R5-B13b omega=2^800*(1,1+2^-44) failed: {sec_r5_800}"
    )
    eu_r5_53, ev_r5_53 = unroll_two_rail_budget(
        [(1.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0)],
        [(float(2.0 ** -53), 0.0), (float(2.0 ** -53), 0.0)],
        1.0,
        1.0,
    )
    assert eu_r5_53 >= 1.0 + float(2.0 ** -52) and ev_r5_53 == 1.0, (
        f"R5-B13c directed-upward two-rail addition failed: {(eu_r5_53, ev_r5_53)}"
    )

    # --- Round 6 Adversarial Regressions (B9, B11, B12b, B13b-oscillation) ---
    # R6-B9: 38-block 4,332-var combined-design LSQR near-dependence MUST raise RuntimeError!
    b1_r6_38 = torch.tensor([[1.0, 0.0], [1.0, float(2.0 ** -50)], [0.0, 1.0]], dtype=torch.float64).unsqueeze(0).repeat(38, 1, 1)
    b3_r6_38 = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64).unsqueeze(0).repeat(38, 1, 1)
    g_r6_38 = torch.eye(76, dtype=torch.float64)
    g_r6_38[-1, -1] = 2.0
    w_r6_38 = torch.zeros((76, 76), dtype=torch.float64)
    w_r6_38[0, 1] = 1.0
    w_r6_38[1, 1] = 1.0
    _assert_raises(
        RuntimeError,
        lambda: clos3_weighted_ls_b2(w_r6_38, b1_r6_38, b3_r6_38, g_left=g_r6_38, s_right=None, ridge=0.0),
        "R6-B9 38-block 4,332-var combined-design LSQR rejection",
    )

    # R6-B11: [[5,4],[4,5]] exact power-of-2 / Decimal(80) vs diag(9,1) AND [[1,5],[5,25+4e-15]] & 3x3 PD positive rank!
    rk_r6_54, rv_r6_54, inf_r6_54 = allocate_asymmetric_delta_ranks(
        [torch.diag(torch.tensor([9.0, 1.0], dtype=torch.float64)).unsqueeze(0)],
        [torch.tensor([[[5.0, 4.0], [4.0, 5.0]]], dtype=torch.float64)],
        total_state_budget=2, key_weight=1.0, val_weight=1.0 + float(2.0 ** -52), score_mode="eigenvalues",
    )
    assert (rk_r6_54[0], rv_r6_54[0]) == (1, 2) and abs(inf_r6_54["objective"] - 0.1) < 1e-15, (
        f"R6-B11 [[5,4],[4,5]] exact optimum reversed: {(rk_r6_54, rv_r6_54, inf_r6_54)}"
    )
    rk_r6_pd, rv_r6_pd, inf_r6_pd = allocate_asymmetric_delta_ranks(
        [torch.eye(1, dtype=torch.float64).unsqueeze(0)],
        [torch.tensor([[[1.0, 5.0], [5.0, 25.000000000000004]]], dtype=torch.float64)],
        total_state_budget=2, score_mode="eigenvalues",
    )
    assert (rk_r6_pd[0], rv_r6_pd[0]) == (1, 2) and inf_r6_pd["objective"] == 0.0, (
        f"R6-B11 [[1,5],[5,25+4e-15]] lost positive tail: {(rk_r6_pd, rv_r6_pd, inf_r6_pd)}"
    )
    rk_r6_3p, rv_r6_3p, inf_r6_3p = allocate_asymmetric_delta_ranks(
        [torch.eye(1, dtype=torch.float64).unsqueeze(0)],
        [torch.tensor([[[1.0, 5.0, 0.1], [5.0, 25.000000000000004, 0.5], [0.1, 0.5, 1.01]]], dtype=torch.float64)],
        total_state_budget=3, score_mode="eigenvalues",
    )
    assert (rk_r6_3p[0], rv_r6_3p[0]) == (1, 3) and inf_r6_3p["objective"] == 0.0, (
        f"R6-B11 3x3 coupled PD lost positive tail: {(rk_r6_3p, rv_r6_3p, inf_r6_3p)}"
    )

    # R6-B12b: Parallel factors with 1-2^-40 vs 1+2^-40 amplitude MUST be invariant across ALL 6 permutations!
    g_r6_12b = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    u_r6_12b = torch.tensor([[0.0, 1.0 + 1.0e-11], [1.0 - float(2.0 ** -40), 0.0], [1.0 + float(2.0 ** -40), 0.0]], dtype=torch.float64)
    d_r6_12b = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    ref_amp_r6 = None
    for perm_r6 in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        pt_r6 = torch.tensor(perm_r6, dtype=torch.long)
        _, uo_r6, do_r6, _ = merge_swiglu_neurons_gauge_invariant(g_r6_12b[pt_r6], u_r6_12b[pt_r6], d_r6_12b[:, pt_r6], target_ffn_size=2)
        amp_r6 = do_r6 @ uo_r6
        if ref_amp_r6 is None:
            ref_amp_r6 = amp_r6
        else:
            assert float((amp_r6 - ref_amp_r6).abs().max().item()) < 1e-14, (
                f"R6-B12b perm {perm_r6} diverged: {amp_r6} vs {ref_amp_r6}"
            )

    # R6-B13b: Normal-range outward-rounded oscillation z_T=(0,0), z_S=(7*2^-30, -43*2^-83) strictly >= exact & reported!
    osc_r6 = eval_logit_oscillation_certs(
        torch.zeros((1, 2), dtype=torch.float64),
        torch.tensor([[7.0 * (2.0 ** -30), -43.0 * (2.0 ** -83)]], dtype=torch.float64),
    )
    with decimal.localcontext() as ctx_r6:
        ctx_r6.prec = 100
        d_ex_r6 = decimal.Decimal(7) * (decimal.Decimal(2) ** -30) + decimal.Decimal(43) * (decimal.Decimal(2) ** -83)
        kl_ex_r6 = ((d_ex_r6 / 2).exp() + (-d_ex_r6 / 2).exp()).ln() - decimal.Decimal(2).ln()
        tv_ex_r6 = ((d_ex_r6 / 4).exp() - (-d_ex_r6 / 4).exp()) / ((d_ex_r6 / 4).exp() + (-d_ex_r6 / 4).exp()) * 2
        assert (
            osc_r6["violations"] == 0
            and decimal.Decimal.from_float(osc_r6["oscillation_D_max"]) >= d_ex_r6
            and decimal.Decimal.from_float(osc_r6["kl_bound_max"]) >= kl_ex_r6
            and decimal.Decimal.from_float(osc_r6["tv_bound_osc_max"]) >= tv_ex_r6
            and osc_r6["kl_T_to_S_max"] <= osc_r6["kl_bound_max"]
            and osc_r6["kl_S_to_T_max"] <= osc_r6["kl_bound_max"]
            and osc_r6["tv_l1_max"] <= osc_r6["tv_bound_osc_max"]
            and "tv_bound_linf_max" in osc_r6
            and osc_r6["tv_l1_max"] <= osc_r6["tv_bound_linf_max"]
        ), f"R6-B13b outward oscillation/KL/TV enclosure failed: {osc_r6}"

    # --- Round 7 Adversarial Regressions (B9, B11, B12b, B12c) ---
    # R7-B9: Integer B1=[[3,4],[4,5]], B3=(1,1), B2=(1,1), G=[[2]], S=I_2 exact cond = 32 + sqrt(1025)!
    exact_cond_r7 = 32.0 + math.sqrt(1025.0)
    gl_r7 = torch.tensor([[2.0]], dtype=torch.float64)
    sr_r7 = torch.eye(2, dtype=torch.float64)
    b1_r7 = torch.tensor([[[3.0, 4.0], [4.0, 5.0]]], dtype=torch.float64)
    b3_r7 = torch.tensor([[[1.0, 1.0]]], dtype=torch.float64)
    b2_r7 = torch.tensor([[[1.0]], [[1.0]]], dtype=torch.float64)
    b3g_r7 = torch.einsum("dc,ics->ids", gl_r7, b3_r7.reshape(1, 1, 2)).reshape(1, 1, 2)
    b1s_r7 = torch.einsum("jsq,qn->jsn", b1_r7, sr_r7)
    cn_b2_r7 = _safe_vec_norm(b3g_r7, dim=1).transpose(0, 1).unsqueeze(2) * _safe_vec_norm(b1s_r7, dim=2).transpose(0, 1).unsqueeze(1)
    ub_b2_r7 = _clos3_b2_combined_cond_upper(gl_r7, sr_r7, b1_r7, b3_r7, cn_b2_r7, ridge=0.0)
    assert ub_b2_r7 >= exact_cond_r7, f"R7-B9 B2 cond upper bound underestimated exact: {ub_b2_r7!r} < {exact_cond_r7!r}"
    ym_r7 = torch.einsum("sij,jsq->isjq", b2_r7, b1_r7).reshape(1, 2, 2)
    gn_r7 = _safe_vec_norm(gl_r7.reshape(1, 1, 1), dim=0)
    yn_r7 = _safe_vec_norm(ym_r7, dim=2)
    ub_b3_r7 = _clos3_b3_combined_cond_upper(gl_r7, ym_r7, gn_r7, yn_r7, gn_r7.unsqueeze(2) * yn_r7.unsqueeze(1), ridge=0.0)
    assert ub_b3_r7 >= exact_cond_r7, f"R7-B9 B3 cond upper bound underestimated exact: {ub_b3_r7!r} < {exact_cond_r7!r}"

    # R7-B11: (a) 2x2 [[9, 2^-140],[2^-140, 1]] exact Fraction discriminant; (b) 24-D cyclic tridiagonal gap 2e-93 & unresolvable reject; (c) 3x3 det=t^2 exact inertia!
    rk_r7_22, rv_r7_22, inf_r7_22 = allocate_asymmetric_delta_ranks(
        [torch.tensor([[[9.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)],
        [torch.tensor([[[9.0, float(2.0 ** -140)], [float(2.0 ** -140), 1.0]]], dtype=torch.float64)],
        total_state_budget=2, score_mode="eigenvalues",
    )
    assert (rk_r7_22[0], rv_r7_22[0]) == (2, 1) and inf_r7_22["solver"] == "exact_dp", (
        f"R7-B11 2x2 2^-140 discriminant misclassified: {(rk_r7_22, rv_r7_22, inf_r7_22)}"
    )
    n24_r7 = 24
    base24_r7 = torch.diag(torch.arange(48, 24, -1, dtype=torch.float64))
    eps24_r7 = float(2.0 ** -10)
    for i24 in range(n24_r7 - 1):
        base24_r7[i24, i24 + 1] = eps24_r7
        base24_r7[i24 + 1, i24] = eps24_r7
    gk24_r7 = base24_r7.clone()
    gk24_r7[0, n24_r7 - 1] = -eps24_r7
    gk24_r7[n24_r7 - 1, 0] = -eps24_r7
    gv24_r7 = base24_r7.clone()
    gv24_r7[0, n24_r7 - 1] = eps24_r7
    gv24_r7[n24_r7 - 1, 0] = eps24_r7
    rk_r7_24, rv_r7_24, inf_r7_24 = allocate_asymmetric_delta_ranks(
        [gk24_r7.unsqueeze(0)], [gv24_r7.unsqueeze(0)], total_state_budget=2, score_mode="eigenvalues",
    )
    assert (rk_r7_24[0], rv_r7_24[0]) == (2, 1) and inf_r7_24["solver"] == "exact_dp", (
        f"R7-B11 24-D cyclic tridiagonal failed: {(rk_r7_24, rv_r7_24, inf_r7_24)}"
    )
    base24_u = torch.diag(torch.arange(48, 24, -1, dtype=torch.float64))
    eps24_u = float(2.0 ** -20)
    for i24 in range(n24_r7 - 1):
        base24_u[i24, i24 + 1] = eps24_u
        base24_u[i24 + 1, i24] = eps24_u
    gk24_u = base24_u.clone(); gk24_u[0, n24_r7 - 1] = -eps24_u; gk24_u[n24_r7 - 1, 0] = -eps24_u
    gv24_u = base24_u.clone(); gv24_u[0, n24_r7 - 1] = eps24_u; gv24_u[n24_r7 - 1, 0] = eps24_u
    _assert_raises(
        ValueError,
        lambda: allocate_asymmetric_delta_ranks([gk24_u.unsqueeze(0)], [gv24_u.unsqueeze(0)], total_state_budget=2, score_mode="eigenvalues"),
        "R7-B11 unresolvable 24-D overlap rejection",
    )
    t130_r7 = float(2.0 ** -130)
    gk1_r7 = torch.tensor([[[1.0]]], dtype=torch.float64)
    gv_t130 = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 2.0, t130_r7], [0.0, t130_r7, 2.0 * t130_r7 * t130_r7]]], dtype=torch.float64)
    rk_t130, rv_t130, inf_t130 = allocate_asymmetric_delta_ranks([gk1_r7], [gv_t130], total_state_budget=3, score_mode="eigenvalues")
    assert (rk_t130[0], rv_t130[0]) == (1, 3) and inf_t130["objective"] == 0.0, (
        f"R7-B11 3x3 det=t^2 (t=2^-130) erased positive rank: {(rk_t130, rv_t130, inf_t130)}"
    )
    t500_r7 = float(2.0 ** -500)
    gv_t500 = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 2.0, t500_r7], [0.0, t500_r7, 2.0 * t500_r7 * t500_r7]]], dtype=torch.float64)
    _assert_raises(
        ValueError,
        lambda: allocate_asymmetric_delta_ranks([gk1_r7], [gv_t500], total_state_budget=3, score_mode="eigenvalues"),
        "R7-B11 3x3 unresolved positive eigenvalue (t=2^-500) fail-closed rejection",
    )
    gv_tind = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 2.0, t130_r7], [0.0, t130_r7, 0.5 * t130_r7 * t130_r7]]], dtype=torch.float64)
    _assert_raises(
        ValueError,
        lambda: allocate_asymmetric_delta_ranks([gk1_r7], [gv_tind], total_state_budget=3, score_mode="eigenvalues"),
        "R7-B11 3x3 tiny-negative-det indefinite Gramian rejection",
    )

    # R7-B12b: Rounded norm/direction collision U=[[-1,0.84],[0.84,1],[0.84+1e-16,1]] resolved via exact Fraction rank-1 signature!
    g_r7_12b = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    u_r7_12b = torch.tensor([[-1.0, 0.84], [0.84, 1.0], [0.8400000000000001, 1.0]], dtype=torch.float64)
    d_r7_12b = torch.tensor([[0.0, 1.3059862173851606, 1.3059862173851606], [1.3059862173982204, 0.0, 0.0]], dtype=torch.float64)
    ref_r7_12b = None
    for perm_r7 in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        pt_r7 = torch.tensor(perm_r7, dtype=torch.long)
        go_7, uo_7, do_7, _ = merge_swiglu_neurons_gauge_invariant(g_r7_12b[pt_r7], u_r7_12b[pt_r7], d_r7_12b[:, pt_r7], target_ffn_size=2)
        if ref_r7_12b is None:
            ref_r7_12b = (go_7, uo_7, do_7)
        else:
            assert torch.equal(go_7, ref_r7_12b[0]) and torch.equal(uo_7, ref_r7_12b[1]) and torch.equal(do_7, ref_r7_12b[2]), (
                f"R7-B12b perm {perm_r7} diverged on rounded-norm collision"
            )

    # R7-B12c: Zero-amplitude merge reordering active singletons (1,2,3,-1,-1) encloses FP64 accumulation rounding!
    g_r7_12c = torch.tensor([[1.0], [2.0], [3.0], [-1.0], [-1.0]], dtype=torch.float64)
    u_r7_12c = torch.tensor([[1.0], [1.0], [1.0], [0.0], [0.0]], dtype=torch.float64)
    d_r7_12c = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    go_7c, uo_7c, do_7c, inf_7c = merge_swiglu_neurons_gauge_invariant(g_r7_12c, u_r7_12c, d_r7_12c, target_ffn_size=4, r_bound=1.0)
    y_o_7c = (F.silu(x_u1 @ g_r7_12c.transpose(0, 1)) * (x_u1 @ u_r7_12c.transpose(0, 1))) @ d_r7_12c.transpose(0, 1)
    y_m_7c = (F.silu(x_u1 @ go_7c.transpose(0, 1)) * (x_u1 @ uo_7c.transpose(0, 1))) @ do_7c.transpose(0, 1)
    err_7c = max(
        float((y_o_7c - y_m_7c).abs().max().item()),
        abs(
            ((float(F.silu(torch.tensor(1.0, dtype=torch.float64)).item()) + float(F.silu(torch.tensor(2.0, dtype=torch.float64)).item())) + float(F.silu(torch.tensor(3.0, dtype=torch.float64)).item()))
            - ((float(F.silu(torch.tensor(3.0, dtype=torch.float64)).item()) + float(F.silu(torch.tensor(2.0, dtype=torch.float64)).item())) + float(F.silu(torch.tensor(1.0, dtype=torch.float64)).item()))
        ),
    )
    assert err_7c <= inf_7c["total_merge_cert_bound"] and inf_7c["total_merge_cert_bound"] > 0.0, (
        f"R7-B12c zero-amplitude merge singleton-reordering cert failed: err={err_7c} > cert={inf_7c['total_merge_cert_bound']}"
    )
    _, _, _, inf_7c_s1 = merge_swiglu_neurons_gauge_invariant(
        torch.tensor([[float(2 ** 50)], [-1.0], [-1.0]], dtype=torch.float64),
        torch.tensor([[5.0], [0.0], [0.0]], dtype=torch.float64),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
        target_ffn_size=2, r_bound=1.0,
    )
    assert inf_7c_s1["total_merge_cert_bound"] == 0.0, f"R7-B12c single-active exact zero cert lost: {inf_7c_s1}"

    # --- GPU/FP32 Acceleration, Large-N SwiGLU & Family A Megakernel Dispatch Witnesses ---
    if not torch.cuda.is_available():
        _assert_raises(
            ValueError,
            lambda: _resolve_compute_device("cuda", torch.device("cpu")),
            "compute_device='cuda' fail-closed when CUDA unavailable",
        )
    _assert_raises(
        ValueError,
        lambda: _resolve_solver_dtype("int8", torch.device("cpu")),
        "invalid solver_dtype='int8' fail-closed",
    )

    # FP32 doubly-weighted SVD parity vs FP64
    w_dw32 = torch.randn((16, 12), generator=gen, dtype=torch.float64)
    g_dw32 = torch.randn((16, 16), generator=gen, dtype=torch.float64)
    g_dw32 = g_dw32.transpose(0, 1) @ g_dw32 + 0.5 * torch.eye(16, dtype=torch.float64)
    s_dw32 = torch.randn((12, 12), generator=gen, dtype=torch.float64)
    s_dw32 = s_dw32.transpose(0, 1) @ s_dw32 + 0.5 * torch.eye(12, dtype=torch.float64)
    dw_64, _, _ = doubly_weighted_svd_opt(w_dw32, g_dw32, s_dw32, rank=6, ridge=1e-5, solver_dtype="fp64")
    dw_32, _, _ = doubly_weighted_svd_opt(w_dw32, g_dw32, s_dw32, rank=6, ridge=1e-5, solver_dtype="fp32")
    assert float((dw_64 - dw_32.double()).abs().max().item()) < 1e-4, "FP32 doubly_weighted_svd_opt diverged from FP64"

    # FP32 Clos-3 LSQR (direct_max_vars=0), direct SVD, B3/B1 LSQR, ALS & Cayley gauge parity vs FP64
    a_fp, b_fp = 4, 4
    d_fp = a_fp * b_fp
    b1_fp = torch.randn((b_fp, a_fp, a_fp), generator=gen, dtype=torch.float64) * 0.4 + 0.5 * torch.eye(a_fp, dtype=torch.float64)
    b2_fp = torch.randn((a_fp, b_fp, b_fp), generator=gen, dtype=torch.float64) * 0.4
    b3_fp = torch.randn((b_fp, a_fp, a_fp), generator=gen, dtype=torch.float64) * 0.4 + 0.5 * torch.eye(a_fp, dtype=torch.float64)
    w_fp_clos = clos_dense(b1_fp, b2_fp, b3_fp)
    gl_fp = torch.randn((d_fp, d_fp), generator=gen, dtype=torch.float64) * 0.2 + torch.eye(d_fp, dtype=torch.float64)
    sr_fp = torch.randn((d_fp, d_fp), generator=gen, dtype=torch.float64) * 0.2 + torch.eye(d_fp, dtype=torch.float64)

    b2_lsqr_32 = clos3_weighted_ls_b2(
        w_fp_clos, b1_fp, b3_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=False
    )
    b2_dir_32 = clos3_weighted_ls_b2(
        w_fp_clos, b1_fp, b3_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=4096, solver_dtype=torch.float32, use_megakernel=False
    )
    assert float((b2_lsqr_32 - b2_dir_32).abs().max().item()) < 5e-4, "FP32 Clos-3 B2 LSQR vs direct SVD diverged"
    assert float((b2_lsqr_32.double() - b2_fp).abs().max().item()) < 5e-3, "FP32 Clos-3 B2 LSQR recovery error too large"

    b3_lsqr_32 = _clos3_weighted_ls_b3(
        w_fp_clos, b1_fp, b2_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=False
    )
    assert float((b3_lsqr_32.double() - b3_fp).abs().max().item()) < 5e-3, "FP32 Clos-3 B3 LSQR recovery error too large"
    b1_lsqr_32 = _clos3_weighted_ls_b1(
        w_fp_clos, b2_fp, b3_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=False
    )
    assert float((b1_lsqr_32.double() - b1_fp).abs().max().item()) < 5e-3, "FP32 Clos-3 B1 LSQR recovery error too large"

    pb1_32, pb2_32, pb3_32, pinfo_32 = project_dense_to_clos3(
        w_fp_clos, a_fp, b_fp, g_left=gl_fp, s_right=sr_fp, max_norm=8.0, n_iters=6, ridge=1e-6, solver_dtype="fp32", use_megakernel=False
    )
    assert pb1_32.dtype == torch.float32 and pinfo_32["weighted_frob"] < 1e-2, f"FP32 project_dense_to_clos3 failed: {pinfo_32}"

    q_rot_fp, _ = torch.linalg.qr(torch.randn((d_fp, d_fp), generator=gen, dtype=torch.float64))
    q_opt_32, _, ginfo_32 = optimize_clos3_orthogonal_gauge(
        [ClosGaugeOperatorSpec(w=q_rot_fp @ w_fp_clos @ q_rot_fp.transpose(0, 1), kind="both")],
        a_fp, b_fp, n_outer=3, n_als_iters=6, n_random_restarts=1, ridge=1e-6, seed=70, solver_dtype="fp32", use_megakernel=False,
    )
    assert q_opt_32.dtype == torch.float64 and ginfo_32["orthogonality_err"] < 1e-13, (
        f"FP32 Cayley gauge FP64 polar re-orthogonalization failed: {ginfo_32}"
    )

    # Family A Megakernel LSQR dispatch contract witness (exact #491 tensor shapes & signatures!)
    mk_calls: Dict[str, int] = {"b2_mv": 0, "b2_rmv": 0, "b3_mv": 0, "b3_rmv": 0}

    class _MockFamilyAMegakernel:
        @staticmethod
        def v70_clos3_lsqr_matvec_cuda(b3_g: torch.Tensor, b1_s: torch.Tensor, x_var: torch.Tensor, *, col_scale: Any = None) -> torch.Tensor:
            assert b3_g.ndim == 3 and b1_s.ndim == 3 and x_var.ndim == 3 and b3_g.dtype in (torch.float32, torch.float64)
            assert b3_g.shape[0] == b1_s.shape[0] == x_var.shape[1] == x_var.shape[2] and b3_g.shape[2] == b1_s.shape[1] == x_var.shape[0]
            mk_calls["b2_mv"] += 1
            x_eff = x_var if col_scale is None else (x_var * col_scale)
            return torch.einsum("ids,sij,jsn->dn", b3_g, x_eff, b1_s)

        @staticmethod
        def v70_clos3_lsqr_rmatvec_cuda(b3_g: torch.Tensor, b1_s: torch.Tensor, u_mat: torch.Tensor, *, col_scale: Any = None) -> torch.Tensor:
            assert b3_g.ndim == 3 and b1_s.ndim == 3 and u_mat.ndim == 2 and u_mat.dtype in (torch.float32, torch.float64)
            mk_calls["b2_rmv"] += 1
            out = torch.einsum("ids,dn,jsn->sij", b3_g, u_mat, b1_s)
            return out if col_scale is None else (out * col_scale)

        @staticmethod
        def v70_clos3_b3_lsqr_matvec_cuda(gl_blk: torch.Tensor, y_s: torch.Tensor, x_var: torch.Tensor) -> torch.Tensor:
            assert gl_blk.ndim == 3 and y_s.ndim == 3 and x_var.ndim == 3 and gl_blk.dtype in (torch.float32, torch.float64)
            assert gl_blk.shape[1] == y_s.shape[0] == x_var.shape[0] and gl_blk.shape[2] == x_var.shape[1] and y_s.shape[1] == x_var.shape[2]
            mk_calls["b3_mv"] += 1
            return torch.einsum("dip,ips,isn->dn", gl_blk, x_var, y_s)

        @staticmethod
        def v70_clos3_b3_lsqr_rmatvec_cuda(gl_blk: torch.Tensor, y_s: torch.Tensor, u_mat: torch.Tensor) -> torch.Tensor:
            assert gl_blk.ndim == 3 and y_s.ndim == 3 and u_mat.ndim == 2 and u_mat.dtype in (torch.float32, torch.float64)
            mk_calls["b3_rmv"] += 1
            return torch.einsum("dip,dn,isn->ips", gl_blk, u_mat, y_s)

    orig_try_mk = globals()["_try_import_v70_megakernel"]
    try:
        globals()["_try_import_v70_megakernel"] = lambda use_mk_flag, dev: _MockFamilyAMegakernel if use_mk_flag else None
        b2_mk = clos3_weighted_ls_b2(
            w_fp_clos, b1_fp, b3_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=True
        )
        b3_mk = _clos3_weighted_ls_b3(
            w_fp_clos, b1_fp, b2_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=True
        )
        # Verify FP64 also dispatches cleanly to native f64 Family A kernels, and use_megakernel=False skips dispatch!
        calls_before_64 = dict(mk_calls)
        b2_mk64 = clos3_weighted_ls_b2(
            w_fp_clos, b1_fp, b3_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float64, use_megakernel=True
        )
        assert mk_calls["b2_mv"] > calls_before_64["b2_mv"] and b2_mk64.dtype == torch.float64
        calls_before_off = dict(mk_calls)
        _ = clos3_weighted_ls_b2(
            w_fp_clos, b1_fp, b3_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=False
        )
        assert mk_calls == calls_before_off, f"use_megakernel=False unexpectedly dispatched: {mk_calls}"
    finally:
        globals()["_try_import_v70_megakernel"] = orig_try_mk
    assert all(v > 0 for v in mk_calls.values()), f"Family A megakernel dispatch missed calls: {mk_calls}"
    assert float((b2_mk - b2_lsqr_32).abs().max().item()) < 5e-5, "Family A mock B2 LSQR diverged from PyTorch bmm path"
    assert float((b3_mk - b3_lsqr_32).abs().max().item()) < 5e-5, "Family A mock B3 LSQR diverged from PyTorch bmm path"

    # FP32 SwiGLU gauge-invariant merge on BOTH n_sub <= 1024 and n_sub > 1024 scalable path!
    wg_sm = torch.randn((24, 8), generator=gen, dtype=torch.float64) * 0.4
    wu_sm = torch.randn((24, 8), generator=gen, dtype=torch.float64) * 0.4
    wd_sm = torch.randn((8, 24), generator=gen, dtype=torch.float64) * 0.4
    gm_32, um_32, dm_32, info_sm32 = merge_swiglu_neurons_gauge_invariant(wg_sm, wu_sm, wd_sm, target_ffn_size=12, r_bound=1.0, solver_dtype="fp32")
    x_sm = F.normalize(torch.randn((16, 8), generator=gen, dtype=torch.float64), dim=-1)
    y_sm_o = (F.silu(x_sm @ wg_sm.transpose(0, 1)) * (x_sm @ wu_sm.transpose(0, 1))) @ wd_sm.transpose(0, 1)
    y_sm_m = (F.silu(x_sm @ gm_32.transpose(0, 1)) * (x_sm @ um_32.transpose(0, 1))) @ dm_32.transpose(0, 1)
    assert float(torch.linalg.norm(y_sm_o - y_sm_m, dim=-1).max().item()) <= info_sm32["total_merge_cert_bound"] + 1e-12

    wg_lg = torch.randn((1100, 6), generator=gen, dtype=torch.float64) * 0.2
    wu_lg = torch.randn((1100, 6), generator=gen, dtype=torch.float64) * 0.2
    wd_lg = torch.randn((6, 1100), generator=gen, dtype=torch.float64) * 0.2
    gm_lg, um_lg, dm_lg, info_lg = merge_swiglu_neurons_gauge_invariant(wg_lg, wu_lg, wd_lg, target_ffn_size=550, r_bound=1.0, solver_dtype="fp32")
    assert gm_lg.shape == (550, 6) and um_lg.shape == (550, 6) and dm_lg.shape == (6, 550)
    x_lg = F.normalize(torch.randn((8, 6), generator=gen, dtype=torch.float64), dim=-1)
    y_lg_o = (F.silu(x_lg @ wg_lg.transpose(0, 1)) * (x_lg @ wu_lg.transpose(0, 1))) @ wd_lg.transpose(0, 1)
    y_lg_m = (F.silu(x_lg @ gm_lg.transpose(0, 1)) * (x_lg @ um_lg.transpose(0, 1))) @ dm_lg.transpose(0, 1)
    assert float(torch.linalg.norm(y_lg_o - y_lg_m, dim=-1).max().item()) <= info_lg["total_merge_cert_bound"] + 1e-12, (
        f"Large-N (1100->550) FP32 SwiGLU cert violated: {info_lg}"
    )

    # --- Round 2 GPU/FP32 Astra (#504 B1-B7 + #517 Tier 0) Regression Suite ---
    # R2-B1: FP32 SwiGLU gate rounding must NOT underestimate merge cert on original FP64 gates!
    wg_b1_r2 = torch.tensor([[1.0e6, 0.0], [1.0e6 + 0.03125, 0.0]], dtype=torch.float64)
    wu_b1_r2 = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    wd_b1_r2 = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    gm_b1_r2, um_b1_r2, dm_b1_r2, inf_b1_r2 = merge_swiglu_neurons_gauge_invariant(
        wg_b1_r2, wu_b1_r2, wd_b1_r2, target_ffn_size=1, r_bound=1.0, solver_dtype="fp32"
    )
    x_b1_r2 = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
    y_b1_o = (F.silu(x_b1_r2 @ wg_b1_r2.transpose(0, 1)) * (x_b1_r2 @ wu_b1_r2.transpose(0, 1))) @ wd_b1_r2.transpose(0, 1)
    y_b1_m = (F.silu(x_b1_r2 @ gm_b1_r2.transpose(0, 1)) * (x_b1_r2 @ um_b1_r2.transpose(0, 1))) @ dm_b1_r2.transpose(0, 1)
    err_b1_r2 = float(torch.linalg.norm(y_b1_o - y_b1_m, dim=-1).max().item())
    assert inf_b1_r2["total_merge_cert_bound"] > 0.0 and err_b1_r2 <= inf_b1_r2["total_merge_cert_bound"], (
        f"R2-B1 FP32 gate rounding underestimated cert: err={err_b1_r2} > cert={inf_b1_r2['total_merge_cert_bound']}"
    )

    # R2-B2 & R2-B3: Ill-conditioned FP32 Clos-3 LSQR (operator rounding + cast blowup) & direct SVD rcond truncation escalate to FP64!
    b_r2, a_r2 = 2, 2
    d_r2 = b_r2 * a_r2
    # B2-i: Nearly collinear rows [1, 1], [1, 1 + 1e-7] with opposing O(1e7) coefficients:
    # FP32 rounds 1 + 1e-7 -> 1 + 1.192e-7 (~19% operator rounding illusion!) AND casting 1e7 + 0.375
    # back to FP32 destroys cancellation -> MUST escalate to FP64 AND retain torch.float64!
    b1_ill = torch.tensor(
        [[[1.0, 1.0], [1.0, 1.0 + 1.0e-7]], [[1.0, 0.0], [0.0, 1.0]]],
        dtype=torch.float64,
    )
    b3_ill = torch.tensor(
        [[[1.0, 1.0], [1.0, 1.0 + 1.0e-7]], [[1.0, 0.0], [0.0, 1.0]]],
        dtype=torch.float64,
    )
    b2_ill = torch.tensor(
        [[[1.0e7 + 0.375, 0.0], [0.0, 1.0]], [[-1.0e7, 0.0], [0.0, 1.0]]],
        dtype=torch.float64,
    )
    w_ill = clos_dense(b1_ill, b2_ill, b3_ill)
    gl_ill = torch.eye(d_r2, dtype=torch.float64) + 0.05 * torch.ones((d_r2, d_r2), dtype=torch.float64)
    sr_ill = torch.eye(d_r2, dtype=torch.float64) + 0.05 * torch.ones((d_r2, d_r2), dtype=torch.float64)
    with _solver_stats_ctx() as st_b2:
        b2_esc = clos3_weighted_ls_b2(
            w_ill, b1_ill, b3_ill, g_left=gl_ill, s_right=sr_ill, ridge=0.0,
            direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=False,
        )
        # Also test B3 LSQR escalation with nearly collinear weighted rows in gl_b3!
        gl_b3 = torch.tensor(
            [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0 + 1.0e-7, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        b3_ill_t = torch.tensor(
            [[[1.0e7 + 0.375, 0.0], [-1.0e7, 0.0]], [[1.0, 0.0], [0.0, 1.0]]],
            dtype=torch.float64,
        )
        b1_b3t = torch.eye(a_r2, dtype=torch.float64).unsqueeze(0).expand(b_r2, -1, -1).clone()
        b2_b3t = torch.eye(b_r2, dtype=torch.float64).unsqueeze(0).expand(a_r2, -1, -1).clone()
        w_b3t = clos_dense(b1_b3t, b2_b3t, b3_ill_t)
        b3_esc = _clos3_weighted_ls_b3(
            w_b3t, b1_b3t, b2_b3t, g_left=gl_b3, s_right=None, ridge=0.0,
            direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=False,
        )
    assert st_b2["fp64_fallback_count"] >= 2, f"R2-B2 failed to trigger FP64 escalation on both B2 & B3: {st_b2}"
    assert b2_esc.dtype == torch.float64 and b3_esc.dtype == torch.float64, (
        f"R2-B2 cast-blowup should retain torch.float64: b2={b2_esc.dtype}, b3={b3_esc.dtype}"
    )
    res_b2_esc = float(torch.linalg.norm(gl_ill @ (clos_dense(b1_ill, b2_esc, b3_ill) - w_ill) @ sr_ill).item())
    y_ill_n = float(torch.linalg.norm(gl_ill @ w_ill @ sr_ill).item())
    res_b3_esc = float(torch.linalg.norm(gl_b3 @ (clos_dense(b1_b3t, b2_b3t, b3_esc) - w_b3t)).item())
    y_b3_n = float(torch.linalg.norm(gl_b3 @ w_b3t).item())
    assert res_b2_esc <= 1e-6 * y_ill_n and res_b3_esc <= 1e-6 * y_b3_n, (
        f"R2-B2 FP64 escalated residual too large: b2={res_b2_esc / y_ill_n:.3e}, b3={res_b3_esc / y_b3_n:.3e}"
    )
    # Direct SVD path (R2-B3): b1_cb[0] & b3_cb[0] produce s_min ~= 5e-7 * s_max (< FP32 rcond=1e-6) -> triggers FP64 retry!
    b1_cb = torch.tensor(
        [[[1.0, 1.0], [1.0, 1.0 + 1.0e-6]], [[1.0, 0.0], [0.0, 1.0]]],
        dtype=torch.float64,
    )
    b3_cb = torch.tensor(
        [[[1.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]],
        dtype=torch.float64,
    )
    b2_cb_true = torch.tensor(
        [[[1.0e6, 0.0], [0.0, 1.0]], [[-1.0e6, 0.0], [0.0, 1.0]]],
        dtype=torch.float64,
    )
    w_cb = clos_dense(b1_cb, b2_cb_true, b3_cb)
    with _solver_stats_ctx() as st_b3:
        b2_dir_esc = clos3_weighted_ls_b2(
            w_cb, b1_cb, b3_cb, g_left=None, s_right=None, ridge=0.0,
            direct_max_vars=4096, solver_dtype=torch.float32, use_megakernel=False,
        )
    assert st_b3["fp64_fallback_count"] >= 1, f"R2-B3 direct SVD rcond=1e-6 truncation did not escalate to FP64: {st_b3}"
    res_b3_dir = float(torch.linalg.norm(clos_dense(b1_cb, b2_dir_esc.double(), b3_cb) - w_cb).item())
    assert res_b3_dir <= 1e-6 * float(torch.linalg.norm(w_cb).item()), (
        f"R2-B3 direct FP64 retry residual too large: {res_b3_dir:.3e}"
    )
    # Verify project_dense_to_clos3 cleanly detects FP64 escalation from init/ALS and sets info["fp64_fallback"]=True!
    pb1_cb, pb2_cb, pb3_cb, pinfo_cb = project_dense_to_clos3(
        w_ill, 2, 2, g_left=gl_ill, s_right=sr_ill, init_factors=(b1_ill, b2_ill * 0.5, b3_ill),
        n_iters=2, ridge=0.0, solver_dtype="fp32", use_megakernel=False,
    )
    assert pinfo_cb["fp64_fallback"] is True and pb2_cb.dtype == torch.float64, (
        f"R2-B2 project_dense_to_clos3 failed to escalate cast-blowup layer to FP64: {pinfo_cb}, dtype={pb2_cb.dtype}"
    )
    assert pinfo_cb["weighted_frob"] <= 1e-5 * y_ill_n, f"R2-B2 project_dense_to_clos3 residual too large: {pinfo_cb}"

    # R2-B4: Large-N (1040 > 1024) FP32 SwiGLU near-collinear directions (3e-4 sep) + relocation repair -> 0 sign conflicts!
    n_b4_r2 = 1040
    ang_b4 = torch.linspace(0.0, 0.3, n_b4_r2 // 2, dtype=torch.float64)
    g_pos_b4 = torch.stack([torch.cos(ang_b4), torch.sin(ang_b4), torch.full_like(ang_b4, 3.0e-4)], dim=1)
    g_neg_b4 = -g_pos_b4.clone()
    g_neg_b4[:, 2] = 3.0e-4
    wg_b4_r2 = torch.cat([g_pos_b4, g_neg_b4], dim=0)
    # Inject exact near-collinear FP32 pair (separated by 3e-4, cos ~= 1 - 4.5e-8)
    wg_b4_r2[0] = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    wg_b4_r2[1] = torch.tensor([math.cos(3.0e-4), math.sin(3.0e-4), 0.0], dtype=torch.float64)
    wu_b4_r2 = torch.ones((n_b4_r2, 3), dtype=torch.float64) * 0.1
    wd_b4_r2 = torch.ones((3, n_b4_r2), dtype=torch.float64) * 0.1
    gm_b4, um_b4, dm_b4, inf_b4 = merge_swiglu_neurons_gauge_invariant(
        wg_b4_r2, wu_b4_r2, wd_b4_r2, target_ffn_size=520, r_bound=1.0, solver_dtype="fp32"
    )
    assert inf_b4["sign_conflict_merges"] == 0, f"R2-B4 large-N FP32 SwiGLU produced sign conflicts: {inf_b4}"
    x_b4_r2 = F.normalize(torch.randn((8, 3), generator=gen, dtype=torch.float64), dim=-1)
    y_b4_o = (F.silu(x_b4_r2 @ wg_b4_r2.transpose(0, 1)) * (x_b4_r2 @ wu_b4_r2.transpose(0, 1))) @ wd_b4_r2.transpose(0, 1)
    y_b4_m = (F.silu(x_b4_r2 @ gm_b4.transpose(0, 1)) * (x_b4_r2 @ um_b4.transpose(0, 1))) @ dm_b4.transpose(0, 1)
    assert float(torch.linalg.norm(y_b4_o - y_b4_m, dim=-1).max().item()) <= inf_b4["total_merge_cert_bound"] + 1e-12

    # R2-B5: FP32 exact SPD contract rejects singular [[1,6],[6,36]] AND escalates ill-conditioned/overflowing inverse whitening to FP64!
    g_sing_r2 = torch.tensor([[1.0, 6.0], [6.0, 36.0]], dtype=torch.float64)
    w_2x2_r2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    _assert_raises(
        ValueError,
        lambda: doubly_weighted_svd_opt(w_2x2_r2, g_sing_r2, None, rank=1, ridge=0.0, solver_dtype="fp32"),
        "R2-B5 FP32 doubly_weighted_svd_opt singular [[1,6],[6,36]] rejection",
    )
    # R3-B5 (#527): Singular [[2,6],[6,18]] (+) I_510 (spurious min_eig=2.22e-16 in FP64 eigh) MUST be rejected!
    g_sing_512 = torch.eye(512, dtype=torch.float64)
    g_sing_512[:2, :2] = torch.tensor([[2.0, 6.0], [6.0, 18.0]], dtype=torch.float64)
    _assert_raises(
        ValueError,
        lambda: _spd_sqrt_and_inv_sqrt(g_sing_512, ridge=0.0, exact=True, dtype=torch.float32),
        "R3-B5 singular [[2,6],[6,18]] (+) I_510 fail-closed rejection (FP32)",
    )
    _assert_raises(
        ValueError,
        lambda: _spd_sqrt_and_inv_sqrt(g_sing_512, ridge=0.0, exact=True, dtype=torch.float64),
        "R3-B5 singular [[2,6],[6,18]] (+) I_510 fail-closed rejection (FP64)",
    )
    g_sing_2x2_b = torch.tensor([[2.0, 6.0], [6.0, 18.0]], dtype=torch.float64)
    _assert_raises(
        ValueError,
        lambda: _spd_sqrt_and_inv_sqrt(g_sing_2x2_b, ridge=0.0, exact=True, dtype=torch.float64),
        "R3-B5 singular [[2,6],[6,18]] exact Q pivot rejection",
    )
    _assert_raises(
        ValueError,
        lambda: merge_swiglu_neurons_gauge_invariant(
            torch.tensor([[1.0, 0.0], [1.0, 0.1]], dtype=torch.float64),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
            target_ffn_size=1,
            sigma_x=g_sing_r2,
            ridge=0.0,
            solver_dtype="fp32",
        ),
        "R2-B5 FP32 merge_swiglu_neurons_gauge_invariant singular sigma_x rejection",
    )
    for g_ev_r2 in (1.0e-14, 1.0e-100):
        g_ill_dw = torch.diag(torch.tensor([1.0, g_ev_r2], dtype=torch.float64))
        w_ill_dw = torch.tensor([[1.0, 0.5], [1.0, -0.5]], dtype=torch.float64)
        with _solver_stats_ctx() as st_b5:
            c_ill_dw, s_next_dw, _ = doubly_weighted_svd_opt(w_ill_dw, g_ill_dw, None, rank=1, ridge=0.0, solver_dtype="fp32")
        g_ill_sq = torch.diag(torch.tensor([1.0, math.sqrt(g_ev_r2)], dtype=torch.float64))
        act_dw_err = _op_norm(g_ill_sq @ (w_ill_dw - c_ill_dw.double()), dtype=torch.float64)
        assert st_b5["fp64_fallback_count"] >= 1 and act_dw_err <= s_next_dw + 1e-5, (
            f"R2-B5 ill-conditioned G=diag(1,{g_ev_r2}) FP64 fallback failed: err={act_dw_err}, s_next={s_next_dw}, stats={st_b5}"
        )

    # R2-B6: BF16 autocast immunity across ALL GPU/FP32 solvers + mock Family A megakernel!
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        dw_ac, _, _ = doubly_weighted_svd_opt(w_dw32, g_dw32, s_dw32, rank=6, ridge=1e-5, solver_dtype="fp32")
        assert dw_ac.dtype == torch.float32
        pb1_ac, _, _, pinfo_ac = project_dense_to_clos3(
            w_fp_clos, a_fp, b_fp, g_left=gl_fp, s_right=sr_fp, n_iters=3, ridge=1e-6, solver_dtype="fp32", use_megakernel=False
        )
        assert pb1_ac.dtype == torch.float32 and pinfo_ac["weighted_frob"] < 1e-1
        q_ac, _, ginfo_ac = optimize_clos3_orthogonal_gauge(
            [ClosGaugeOperatorSpec(w=w_fp_clos, kind="both")],
            a_fp, b_fp, n_outer=1, n_als_iters=3, n_random_restarts=0, ridge=1e-6, solver_dtype="fp32", use_megakernel=False,
        )
        assert q_ac.dtype == torch.float64 and ginfo_ac["orthogonality_err"] < 1e-13
        gm_ac, _, _, _ = merge_swiglu_neurons_gauge_invariant(wg_sm, wu_sm, wd_sm, target_ffn_size=12, r_bound=1.0, solver_dtype="fp32")
        assert gm_ac.dtype == torch.float64
        try:
            globals()["_try_import_v70_megakernel"] = lambda use_mk_flag, dev: _MockFamilyAMegakernel if use_mk_flag else None
            b2_ac_mk = clos3_weighted_ls_b2(
                w_fp_clos, b1_fp, b3_fp, g_left=gl_fp, s_right=sr_fp, ridge=1e-6, direct_max_vars=0, solver_dtype=torch.float32, use_megakernel=True
            )
            assert b2_ac_mk.dtype in (torch.float32, torch.float64)
        finally:
            globals()["_try_import_v70_megakernel"] = orig_try_mk

    # R2-Tier0-ALS (#517): Equalized ALS budget across identity_pca & spectral_gram (zero 6-vs-2 asymmetry!)
    seen_als_iters: List[int] = []
    orig_proj_clos = globals()["project_dense_to_clos3"]

    def _spy_proj_clos(*p_args: Any, **p_kwargs: Any) -> Any:
        seen_als_iters.append(int(p_kwargs.get("n_iters", -1)))
        return orig_proj_clos(*p_args, **p_kwargs)

    try:
        globals()["project_dense_to_clos3"] = _spy_proj_clos
        optimize_clos3_orthogonal_gauge(
            [ClosGaugeOperatorSpec(w=w_fp_clos, kind="left")],
            a_fp, b_fp, n_outer=0, n_als_iters=2, n_random_restarts=0, ridge=1e-6, solver_dtype="fp64",
        )
    finally:
        globals()["project_dense_to_clos3"] = orig_proj_clos
    assert seen_als_iters and set(seen_als_iters) == {2}, (
        f"R2-Tier0-ALS gauge initializer ALS budgets were not equalized to 2: {seen_als_iters}"
    )

    return results


def _build_planted_128_to_64_teacher(
    mb_mod: Any,
    *,
    noisy_nuisance: bool,
    seed: int = 7070,
) -> Tuple[nn.Module, Any, Any, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """Build a planted ``d_T=128 -> d_S=64`` hybrid teacher + calibration & probe batches.

    When ``noisy_nuisance=False``: exact retained 64-dim subspace embedded inside 128-dim
    with nontrivial random orthogonal gauge ``Q*``, ``1+w`` RMSNorm gains, Clos-3 residual
    maps, and exact duplicate SwiGLU neurons (verifies exact recovery control!).

    When ``noisy_nuisance=True``: adds three realistic, non-rigged sources of separation:
      1. Dead weight-heavy nuisance directions in ``U_perp`` (separating ``s2_pca`` over ``weight_only_pca``).
      2. High-variance activation nuisance directions orthogonal to ``lm_head`` (separating
         downstream-metric ``s2_atg_full`` over variance-blind ``s2_pca``).
      3. Nontrivial Clos-3-aligned orthogonal gauge ``Q*``, asymmetric Delta key/value spectra,
         and gauge-invariant mergeable SwiGLU clusters.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    vocab_size = 96
    d_t = 128
    d_s = 64
    n_macros = 2
    d_ff_s = 64
    d_ff_t = 128  # 2x student FFN -> exact duplicate/near-duplicate clusters!
    n_k_h, n_v_h = 2, 4
    d_k_t, d_v_t = 16, 16
    r_k_s, r_v_s = 12, 8  # Asymmetric student Delta ranks when noisy_nuisance=True!

    t_cfg = mb_mod.QwenHybridTeacherConfig(
        vocab_size=vocab_size,
        hidden_size=d_t,
        n_macro_blocks=n_macros,
        delta_per_macro=3,
        ffn_size=d_ff_t,
        delta_num_k_heads=n_k_h,
        delta_num_v_heads=n_v_h,
        delta_head_k_dim=d_k_t,
        delta_head_v_dim=d_v_t,
        conv_kernel_size=4,
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=16,
        partial_rotary_factor=0.25,
        rope_theta=1e4,
        rms_norm_eps=1e-6,
        rmsnorm_unit_offset=True,
        tie_word_embeddings=False,
    )
    s_cfg = mb_mod.ChordV70Config(
        vocab_size=vocab_size,
        hidden_size=d_s,
        n_macro_blocks=n_macros,
        delta_per_macro=3,
        ffn_size=d_ff_s,
        delta_num_k_heads=n_k_h,
        delta_num_v_heads=n_v_h,
        delta_head_k_dim=d_k_t if not noisy_nuisance else r_k_s,
        delta_head_v_dim=d_v_t if not noisy_nuisance else r_v_s,
        conv_kernel_size=4,
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=16,
        partial_rotary_factor=0.25,
        rope_theta=1e4,
        rms_norm_eps=1e-6,  # nontrivial retained-width lambda = sqrt(64/128) = 1/sqrt(2)!
        clos_b=8,
        use_clos3=True,
        attn_mode="anchor_exact",
        tie_word_embeddings=False,
        absorbed_rms_gains=True,
    )

    teacher = mb_mod.QwenHybridTeacher(t_cfg).to(dtype=torch.float64)

    # Random orthogonal full basis [U_sig (128x64), U_nuis (128x64)]
    q_big, _ = torch.linalg.qr(torch.randn((d_t, d_t), generator=gen, dtype=torch.float64))
    u_sig = q_big[:, :d_s]  # active signal subspace
    u_nuis = q_big[:, d_s:]  # orthogonal complement

    # Nontrivial orthogonal gauge Q* in O(d_S)
    q_star, _ = torch.linalg.qr(torch.randn((d_s, d_s), generator=gen, dtype=torch.float64))
    uq_true = u_sig @ q_star  # [d_T, d_S]

    lam = retained_width_lambda(d_s, s_cfg.rms_norm_eps, d_t, t_cfg.rms_norm_eps)
    inv_lam = 1.0 / lam
    inv_scale_in = math.sqrt(float(d_s) / float(d_t))

    # Planted asymmetric non-prefix coordinate subsets when noisy_nuisance=True
    # (exact SiLU(conv) & SiLU(z) equivariance; fools naive prefix truncation while
    # asymmetric (G_k, G_v) Gramian coordinate selection recovers the exact active channels!)
    k_plant = []
    v_plant = []
    for _ in range(n_macros * 3):
        kp_list = []
        for _h in range(n_k_h):
            perm_k = torch.sort(torch.randperm(d_k_t, generator=gen)[:r_k_s]).values
            mat_k = torch.zeros((d_k_t, r_k_s), dtype=torch.float64)
            for col, row in enumerate(perm_k.tolist()):
                mat_k[row, col] = 1.0
            kp_list.append(mat_k)
        vp_list = []
        for _h in range(n_v_h):
            perm_v = torch.sort(torch.randperm(d_v_t, generator=gen)[:r_v_s]).values
            mat_v = torch.zeros((d_v_t, r_v_s), dtype=torch.float64)
            for col, row in enumerate(perm_v.tolist()):
                mat_v[row, col] = 1.0
            vp_list.append(mat_v)
        k_plant.append(torch.stack(kp_list, dim=0))
        v_plant.append(torch.stack(vp_list, dim=0))

    def _random_clos_dense(d_out: int, d_in: int, b: int = 8) -> torch.Tensor:
        a_out = d_out // b
        a_in = d_in // b
        a_m = min(a_out, a_in)
        fb1 = torch.randn((b, a_m, a_in), generator=gen, dtype=torch.float64) * 0.25
        fb2 = torch.randn((a_m, b, b), generator=gen, dtype=torch.float64) * 0.25
        fb3 = torch.randn((b, a_out, a_m), generator=gen, dtype=torch.float64) * 0.25
        return clos_dense(fb1, fb2, fb3)

    with torch.no_grad():
        # Embeddings: live in U_sig * Q* (plus controlled activation nuisance if noisy_nuisance)
        emb_s = torch.randn((vocab_size, d_s), generator=gen, dtype=torch.float64) * 0.4
        emb_t = inv_lam * (emb_s @ uq_true.transpose(0, 1))
        if noisy_nuisance:
            # 16 high-variance activation nuisance directions orthogonal to lm_head!
            # (fools s2_pca into picking nuisance dims over low-variance signal dims!)
            nuis_act = torch.randn((vocab_size, 16), generator=gen, dtype=torch.float64) * 1.4
            emb_t = emb_t + nuis_act @ u_nuis[:, :16].transpose(0, 1)
        teacher.embed_tokens.weight.copy_(emb_t)

        # Final RMSNorm (1+w) & untied LM head (reads ONLY U_sig, zero on U_nuis!)
        fin_w = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.15
        teacher.final_norm.weight.copy_(fin_w)
        eff_fin = 1.0 + fin_w
        lm_s = torch.randn((vocab_size, d_s), generator=gen, dtype=torch.float64) * 0.5
        lm_t = (inv_scale_in * (lm_s @ uq_true.transpose(0, 1))) / eff_fin.unsqueeze(0)
        teacher.lm_head.weight.copy_(lm_t)

        flat_d = 0
        for m_idx in range(n_macros):
            t_mb = teacher.macro_blocks[m_idx]
            for d_idx in range(3):
                t_d = t_mb.deltas[d_idx]
                in_nw = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.12
                post_nw = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.12
                t_d.input_norm.weight.copy_(in_nw)
                t_d.post_attn_norm.weight.copy_(post_nw)
                eff_in = 1.0 + in_nw
                eff_post = 1.0 + post_nw

                rk_cur = d_k_t if not noisy_nuisance else r_k_s
                rv_cur = d_v_t if not noisy_nuisance else r_v_s
                kp = (
                    torch.eye(d_k_t, dtype=torch.float64).unsqueeze(0).expand(n_k_h, -1, -1)
                    if not noisy_nuisance
                    else k_plant[flat_d]
                )
                vp = (
                    torch.eye(d_v_t, dtype=torch.float64).unsqueeze(0).expand(n_v_h, -1, -1)
                    if not noisy_nuisance
                    else v_plant[flat_d]
                )

                # Plant Q, K, V, Z, A, B, O in active subspace + head frames
                t_dmix = t_d.mixer
                wq_s = torch.randn((n_k_h, rk_cur, d_s), generator=gen, dtype=torch.float64) * 0.25
                wk_s = torch.randn((n_k_h, rk_cur, d_s), generator=gen, dtype=torch.float64) * 0.25
                wv_s = torch.randn((n_v_h, rv_cur, d_s), generator=gen, dtype=torch.float64) * 0.25
                wz_s = torch.randn((n_v_h, rv_cur, d_s), generator=gen, dtype=torch.float64) * 0.25

                wq_t = torch.einsum("hir,hrs->his", kp, wq_s).reshape(n_k_h * d_k_t, d_s)
                wk_t = torch.einsum("hir,hrs->his", kp, wk_s).reshape(n_k_h * d_k_t, d_s)
                wv_t = torch.einsum("hir,hrs->his", vp, wv_s).reshape(n_v_h * d_v_t, d_s)
                wz_t = torch.einsum("hir,hrs->his", vp, wz_s).reshape(n_v_h * d_v_t, d_s)

                w_qkv_s_emb = torch.cat([wq_t, wk_t, wv_t], dim=0)
                w_qkv_raw = inv_scale_in * (w_qkv_s_emb @ uq_true.transpose(0, 1))
                if noisy_nuisance:
                    # Add dead high-norm weight nuisance in U_nuis[:, 16:48] (zero activation energy!)
                    # Divided by eff_in along with w_qkv_raw so U_nuis[:, :16] activations remain
                    # strictly orthogonal to U_nuis[:, 16:48] after input_norm gain!
                    w_qkv_raw = w_qkv_raw + (
                        torch.randn((w_qkv_raw.shape[0], 32), generator=gen, dtype=torch.float64) * 1.8
                        @ u_nuis[:, 16:48].transpose(0, 1)
                    )
                w_qkv_full = w_qkv_raw / eff_in.unsqueeze(0)
                t_dmix.in_proj_qkv.weight.copy_(w_qkv_full)
                t_dmix.in_proj_z.weight.copy_(
                    (inv_scale_in * (wz_t @ uq_true.transpose(0, 1))) / eff_in.unsqueeze(0)
                )
                wa_s = torch.randn((n_v_h, d_s), generator=gen, dtype=torch.float64) * 0.2
                wb_s = torch.randn((n_v_h, d_s), generator=gen, dtype=torch.float64) * 0.2
                t_dmix.in_proj_a.weight.copy_(
                    (inv_scale_in * (wa_s @ uq_true.transpose(0, 1))) / eff_in.unsqueeze(0)
                )
                t_dmix.in_proj_b.weight.copy_(
                    (inv_scale_in * (wb_s @ uq_true.transpose(0, 1))) / eff_in.unsqueeze(0)
                )

                conv_w = torch.randn((t_dmix.conv1d.weight.shape[0], 4), generator=gen, dtype=torch.float64) * 0.35
                if t_dmix.conv1d.weight.ndim == 3:
                    t_dmix.conv1d.weight.copy_(conv_w.unsqueeze(1))
                else:
                    t_dmix.conv1d.weight.copy_(conv_w)

                # Per-head norm weight = 1.0
                if hasattr(t_dmix, "norm") and hasattr(t_dmix.norm, "weight") and t_dmix.norm.weight is not None:
                    if getattr(t_dmix.norm, "unit_offset", False):
                        t_dmix.norm.weight.zero_()
                    else:
                        t_dmix.norm.weight.fill_(1.0)

                # Out proj: Clos-3 structured in Q* coordinates!
                wo_s_full = _random_clos_dense(d_s, n_v_h * rv_cur, b=8)
                wo_s_h = wo_s_full.reshape(d_s, n_v_h, rv_cur)
                head_unscale = math.sqrt(float(rv_cur) / float(d_v_t))
                wo_t = (
                    inv_lam
                    * head_unscale
                    * torch.einsum("ds,shr,hvr->dhv", uq_true, wo_s_h, vp).reshape(d_t, n_v_h * d_v_t)
                )
                t_dmix.out_proj.weight.copy_(wo_t)

                # Planted SwiGLU: duplicate/split each of d_ff_s neurons into 2 neurons (exact gauge-invariant pair!)
                wg_s = _random_clos_dense(d_ff_s, d_s, b=8) if (d_ff_s % 8 == 0) else torch.randn((d_ff_s, d_s), generator=gen, dtype=torch.float64) * 0.25
                wu_s = _random_clos_dense(d_ff_s, d_s, b=8) if (d_ff_s % 8 == 0) else torch.randn((d_ff_s, d_s), generator=gen, dtype=torch.float64) * 0.25
                wd_s = _random_clos_dense(d_s, d_ff_s, b=8) if (d_ff_s % 8 == 0) else torch.randn((d_s, d_ff_s), generator=gen, dtype=torch.float64) * 0.25

                # Split neuron i into (g_i, 0.6*u_i, d_i) + (g_i + eps_g, 0.4*u_i, d_i) with random monomial gauge c_i!
                g_noise = (
                    0.015 * torch.randn(wg_s.shape, generator=gen, dtype=torch.float64)
                    if noisy_nuisance
                    else torch.zeros_like(wg_s)
                )
                c_gauge = torch.exp(torch.randn(d_ff_s, generator=gen, dtype=torch.float64) * 0.5)
                wg_dup = torch.cat([wg_s, wg_s + g_noise], dim=0)
                wu_dup = torch.cat([0.6 * wu_s * c_gauge.unsqueeze(1), 0.4 * wu_s / c_gauge.unsqueeze(1)], dim=0)
                wd_dup = torch.cat([wd_s / c_gauge.unsqueeze(0), wd_s * c_gauge.unsqueeze(0)], dim=1)

                t_d.mlp.gate_proj.weight.copy_(
                    (inv_scale_in * (wg_dup @ uq_true.transpose(0, 1))) / eff_post.unsqueeze(0)
                )
                t_d.mlp.up_proj.weight.copy_(
                    (inv_scale_in * (wu_dup @ uq_true.transpose(0, 1))) / eff_post.unsqueeze(0)
                )
                t_d.mlp.down_proj.weight.copy_(inv_lam * (uq_true @ wd_dup))
                flat_d += 1

            # Planted Attention sublayer
            t_a = t_mb.attn
            t_amix = t_a.mixer
            in_nwa = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.12
            post_nwa = torch.randn(d_t, generator=gen, dtype=torch.float64) * 0.12
            t_a.input_norm.weight.copy_(in_nwa)
            t_a.post_attn_norm.weight.copy_(post_nwa)
            eff_ina = 1.0 + in_nwa
            eff_posta = 1.0 + post_nwa

            q_out_dim = t_amix.q_proj.weight.shape[0]
            k_out_dim = t_amix.k_proj.weight.shape[0]
            v_out_dim = t_amix.v_proj.weight.shape[0]
            o_in_dim = t_amix.o_proj.weight.shape[1]

            wq_as = _random_clos_dense(q_out_dim, d_s, b=8) if q_out_dim % 8 == 0 else torch.randn((q_out_dim, d_s), generator=gen, dtype=torch.float64) * 0.25
            wk_as = _random_clos_dense(k_out_dim, d_s, b=8) if k_out_dim % 8 == 0 else torch.randn((k_out_dim, d_s), generator=gen, dtype=torch.float64) * 0.25
            wv_as = _random_clos_dense(v_out_dim, d_s, b=8) if v_out_dim % 8 == 0 else torch.randn((v_out_dim, d_s), generator=gen, dtype=torch.float64) * 0.25
            wo_as = _random_clos_dense(d_s, o_in_dim, b=8) if o_in_dim % 8 == 0 else torch.randn((d_s, o_in_dim), generator=gen, dtype=torch.float64) * 0.25

            t_amix.q_proj.weight.copy_((inv_scale_in * (wq_as @ uq_true.transpose(0, 1))) / eff_ina.unsqueeze(0))
            t_amix.k_proj.weight.copy_((inv_scale_in * (wk_as @ uq_true.transpose(0, 1))) / eff_ina.unsqueeze(0))
            t_amix.v_proj.weight.copy_((inv_scale_in * (wv_as @ uq_true.transpose(0, 1))) / eff_ina.unsqueeze(0))
            t_amix.o_proj.weight.copy_(inv_lam * (uq_true @ wo_as))

            # Post-attn SwiGLU (also gauge-invariant mergeable pairs)
            wg_as = _random_clos_dense(d_ff_s, d_s, b=8)
            wu_as = _random_clos_dense(d_ff_s, d_s, b=8)
            wd_as = _random_clos_dense(d_s, d_ff_s, b=8)
            g_noise_a = (
                0.015 * torch.randn(wg_as.shape, generator=gen, dtype=torch.float64)
                if noisy_nuisance
                else torch.zeros_like(wg_as)
            )
            c_ga = torch.exp(torch.randn(d_ff_s, generator=gen, dtype=torch.float64) * 0.5)
            wg_adup = torch.cat([wg_as, wg_as + g_noise_a], dim=0)
            wu_adup = torch.cat([0.55 * wu_as * c_ga.unsqueeze(1), 0.45 * wu_as / c_ga.unsqueeze(1)], dim=0)
            wd_adup = torch.cat([wd_as / c_ga.unsqueeze(0), wd_as * c_ga.unsqueeze(0)], dim=1)
            t_a.mlp.gate_proj.weight.copy_((inv_scale_in * (wg_adup @ uq_true.transpose(0, 1))) / eff_posta.unsqueeze(0))
            t_a.mlp.up_proj.weight.copy_((inv_scale_in * (wu_adup @ uq_true.transpose(0, 1))) / eff_posta.unsqueeze(0))
            t_a.mlp.down_proj.weight.copy_(inv_lam * (uq_true @ wd_adup))

    # Build multi-document calibration and probe batches (24 batches x 32 tokens = 768 tokens)
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(24):
        toks = torch.randint(0, vocab_size, (2, 16), generator=gen)
        docs = torch.tensor(
            [[0] * 8 + [1] * 8, [0] * 10 + [1] * 6],
            dtype=torch.long,
        )
        batches.append((toks, docs))

    return teacher, t_cfg, s_cfg, uq_true, batches


def _run_stage1_planted_compilation() -> Dict[str, Any]:
    """Stage 1: Exact controls, controlled separation & B1–B13 end-to-end regressions."""
    from dataclasses import replace as dc_replace

    mb_mod = _import_macroblock_module()

    # --- Stage 1A: Separated Exact-Recovery Controls (A2: dense < 1e-10 AND Clos-3 < 1e-7!) ---
    t_exact, t_cfg_exact, s_cfg_exact, uq_exact, batches_exact = _build_planted_128_to_64_teacher(
        mb_mod, noisy_nuisance=False, seed=7071
    )
    sketch_exact = collect_s2_sketch(t_exact, batches_exact[:4])
    assert sketch_exact.zero_backprop_verified
    # 1A-i: Dense control (no Clos-3 fitting noise!) -> exact to < 1e-10!
    s_cfg_exact_dense = dc_replace(s_cfg_exact, use_clos3=False)
    res_dense = compile_atg_transport_v70(
        t_exact,
        s_cfg_exact_dense,
        sketch=sketch_exact,
        transport_cfg=TransportConfig(mode="s2_atg_full", ridge=0.0, use_off_subspace_rms_approx=False),
        oracle_uq=uq_exact,
        dtype=torch.float64,
    )
    cert_dense = certify_transport_v70(
        t_exact, res_dense.student, batches_exact[4:8], res_dense.uq, res_dense.lam_width
    )
    assert cert_dense.all_certificates_valid, f"Stage 1A-dense cert violations: {cert_dense.total_violations}"
    assert cert_dense.oscillation_certs["logit_linf_max"] < 1e-10, (
        f"Stage 1A-dense exact control failed: max_logit_err={cert_dense.oscillation_certs['logit_linf_max']}"
    )
    assert max(cert_dense.macro_defects) < 1e-11
    assert res_dense.diagnostics["total_swiglu_merge_cert"] < 1e-10
    # Independent per-cluster duplicate-amplitude reconstruction check across all 8 MLPs (512 duplicate pairs!)
    can_exact = mb_mod.extract_qwen35_or_38_macroblocks(t_exact.state_dict(), t_cfg_exact)
    scale_in_ex = math.sqrt(float(t_cfg_exact.hidden_size) / float(s_cfg_exact.hidden_size))
    lam_ex = res_dense.lam_width
    max_dup_amp_err = 0.0
    for m_i in range(t_cfg_exact.n_macro_blocks):
        t_sub_list = [(can_exact.macro_blocks[m_i].deltas[d_i], res_dense.student.macro_blocks[m_i].deltas[d_i].mlp) for d_i in range(t_cfg_exact.delta_per_macro)]
        t_sub_list.append((can_exact.macro_blocks[m_i].attn, res_dense.student.macro_blocks[m_i].attn.mlp))
        for tw_sub, sm_mlp in t_sub_list:
            gp = _to_f64(tw_sub.post_attn_norm_gain).cpu()
            wg_t_u = scale_in_ex * ((_to_f64(tw_sub.gate_proj).cpu() * gp.unsqueeze(0)) @ uq_exact)
            wu_t_u = scale_in_ex * ((_to_f64(tw_sub.up_proj).cpu() * gp.unsqueeze(0)) @ uq_exact)
            wd_t_u = lam_ex * (uq_exact.transpose(0, 1) @ _to_f64(tw_sub.down_proj).cpu())
            wg_s_i = _to_f64(sm_mlp.gate_proj.weight).cpu()
            wu_s_i = _to_f64(sm_mlp.up_proj.weight).cpu()
            wd_s_i = _to_f64(sm_mlp.down_proj.weight).cpu()
            n_pairs = wg_s_i.shape[0]
            wg_t_n = wg_t_u[:n_pairs] / _safe_vec_norm(wg_t_u[:n_pairs], dim=1, keepdim=True)
            wg_s_n = wg_s_i / _safe_vec_norm(wg_s_i, dim=1, keepdim=True)
            match_idx = torch.argmax(wg_t_n @ wg_s_n.transpose(0, 1), dim=1)
            for p_i in range(n_pairs):
                s_j = int(match_idx[p_i].item())
                a_t = torch.outer(wd_t_u[:, p_i], wu_t_u[p_i]) + torch.outer(wd_t_u[:, p_i + n_pairs], wu_t_u[p_i + n_pairs])
                a_s = torch.outer(wd_s_i[:, s_j], wu_s_i[s_j])
                max_dup_amp_err = max(max_dup_amp_err, _op_norm(a_s - a_t))
    assert max_dup_amp_err < 1e-13, f"Stage 1A-dense duplicate-amplitude error too large: {max_dup_amp_err:.3e}"
    assert cert_dense.top1_agreement == 1.0

    # 1A-ii: Clos-3 control -> exact to < 1e-7!
    res_exact = compile_atg_transport_v70(
        t_exact,
        s_cfg_exact,
        sketch=sketch_exact,
        transport_cfg=TransportConfig(mode="s2_atg_full", clos_als_iters=20, ridge=1e-10),
        oracle_uq=uq_exact,
        dtype=torch.float64,
    )
    cert_exact = certify_transport_v70(
        t_exact, res_exact.student, batches_exact[4:8], res_exact.uq, res_exact.lam_width
    )
    assert cert_exact.all_certificates_valid, f"Stage 1A-clos cert violations: {cert_exact.total_violations}"
    assert cert_exact.oscillation_certs["logit_linf_max"] < 1e-7, (
        f"Stage 1A-clos exact control failed: max_logit_err={cert_exact.oscillation_certs['logit_linf_max']}"
    )
    assert cert_exact.top1_agreement == 1.0

    # 1A-iii: B6 & B7 exact shrunk-Delta (r_k < d_k_t, r_v < d_v_t) + pass-through Attention (24 -> 16, rot_dim=4) control!
    gen_sub = torch.Generator(device="cpu")
    gen_sub.manual_seed(7079)
    t_sub_cfg = mb_mod.QwenHybridTeacherConfig(
        vocab_size=32, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=16,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=24,
        partial_rotary_factor=4.0 / 24.0, rope_theta=1e4, rms_norm_eps=1e-5, rmsnorm_unit_offset=True,
    )
    s_sub_cfg = mb_mod.ChordV70Config(
        vocab_size=32, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=16,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=6,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=16,
        partial_rotary_factor=4.0 / 16.0, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="anchor_exact", absorbed_rms_gains=True,
    )
    t_sub = mb_mod.QwenHybridTeacher(t_sub_cfg).double()
    with torch.no_grad():
        # Zero out tail coordinates [4:] on Delta Q/K, [6:] on Delta V/Z/O, and [16:] on Attention pass-through!
        dm = t_sub.macro_blocks[0].deltas[0].mixer
        qkv = dm.in_proj_qkv.weight
        qkv[:16].view(2, 8, 16)[:, 4:, :] = 0.0
        qkv[16:32].view(2, 8, 16)[:, 4:, :] = 0.0
        qkv[32:].view(2, 8, 16)[:, 6:, :] = 0.0
        dm.in_proj_z.weight.view(2, 8, 16)[:, 6:, :] = 0.0
        dm.out_proj.weight.view(16, 2, 8)[:, :, 6:] = 0.0
        am = t_sub.macro_blocks[0].attn.mixer
        am.q_proj.weight.view(2, 2, 24, 16)[:, :, 16:, :] = 0.0
        am.k_proj.weight.view(2, 24, 16)[:, 16:, :] = 0.0
        am.v_proj.weight.view(2, 24, 16)[:, 16:, :] = 0.0
        am.o_proj.weight.view(16, 2, 24)[:, :, 16:] = 0.0
        # Make active channels small so finite eps_s != eps_t is genuinely stressed!
        qkv.mul_(0.05)
        am.q_proj.weight.mul_(0.05)
        am.k_proj.weight.mul_(0.05)
    sub_batch = [(torch.randint(0, 32, (2, 10), generator=gen_sub), torch.tensor([[0]*5 + [1]*5, [0]*4 + [1]*6]))]
    res_sub = compile_atg_transport_v70(
        t_sub, s_sub_cfg, sketch=None,
        transport_cfg=TransportConfig(mode="weight_only_pca", use_off_subspace_rms_approx=False),
        oracle_uq=torch.eye(16, dtype=torch.float64), dtype=torch.float64,
    )
    cert_sub = certify_transport_v70(t_sub, res_sub.student, sub_batch, res_sub.uq, res_sub.lam_width)
    assert cert_sub.all_certificates_valid and cert_sub.oscillation_certs["logit_linf_max"] < 1e-11, (
        f"B6/B7 shrunk-head exact control failed: err={cert_sub.oscillation_certs['logit_linf_max']}"
    )
    # B7 regression: incompatible planted_128_teacher_config (rot_dim=8) -> default ChordV70Config (rot_dim=4) MUST raise ValueError!
    t_p128 = mb_mod.QwenHybridTeacher(mb_mod.planted_128_teacher_config()).double()
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(t_p128, mb_mod.ChordV70Config(), transport_cfg=TransportConfig(mode="weight_only_pca")),
        "B7 incompatible RoPE rotary_dim rejection",
    )

    # --- Stage 1B: Controlled Separation Experiment (equalized ALS=12, >= 4*d_T cal tokens, paired gauge ablation!) ---
    t_noisy, _, s_cfg_noisy, _, batches_noisy = _build_planted_128_to_64_teacher(
        mb_mod, noisy_nuisance=True, seed=7072
    )
    cal_batches = batches_noisy[:18]  # 18 * 32 = 576 >= 4 * 128 = 512 tokens (exercises activation pullback!)
    probe_batches = batches_noisy[18:22]  # 4 * 32 = 128 held-out probe tokens
    sketch_noisy = collect_s2_sketch(t_noisy, cal_batches)
    assert sketch_noisy.zero_backprop_verified
    assert sketch_noisy.calibration_metadata["used_activation_pullback"] is True
    assert all(p.grad is None for p in t_noisy.parameters()), "collect_s2_sketch must perform zero teacher backprop"

    eq_als = 12
    res_a = compile_atg_transport_v70(
        t_noisy, s_cfg_noisy, sketch=None,
        transport_cfg=TransportConfig(mode="weight_only_pca", clos_als_iters=eq_als),
        dtype=torch.float64,
    )
    res_b = compile_atg_transport_v70(
        t_noisy, s_cfg_noisy, sketch=sketch_noisy,
        transport_cfg=TransportConfig(mode="s2_pca", clos_als_iters=eq_als),
        dtype=torch.float64,
    )
    res_c0 = compile_atg_transport_v70(
        t_noisy, s_cfg_noisy, sketch=sketch_noisy,
        transport_cfg=TransportConfig(mode="s2_atg_full", optimize_clos_gauge=False, clos_als_iters=eq_als),
        dtype=torch.float64,
    )
    res_c = compile_atg_transport_v70(
        t_noisy, s_cfg_noisy, sketch=sketch_noisy,
        transport_cfg=TransportConfig(
            mode="s2_atg_full",
            optimize_clos_gauge=True,
            clos_gauge_outer_iters=6,
            clos_als_iters=eq_als,
            clos_random_restarts=1,
        ),
        dtype=torch.float64,
    )
    # B10 check: deployed gauge weighted loss must match optimizer's final_loss (no factor discard!)
    g_info_c = res_c.diagnostics["gauge_info"]
    assert abs(g_info_c["deployed_weighted_loss"] - g_info_c["final_loss"]) <= 1e-10 * max(1.0, g_info_c["final_loss"]), (
        f"B10 deployed vs optimizer gauge loss mismatch: {g_info_c}"
    )
    assert g_info_c["deployed_weighted_loss"] <= g_info_c["identity_baseline_full_loss"] + 1e-10
    # B12 check: naive deletion (res_a) reports strictly positive truncation cert (NOT 0.0!)
    assert res_a.diagnostics["total_swiglu_truncation_cert"] > 0.0

    cert_a = certify_transport_v70(t_noisy, res_a.student, probe_batches, res_a.uq, res_a.lam_width)
    cert_b = certify_transport_v70(t_noisy, res_b.student, probe_batches, res_b.uq, res_b.lam_width)
    cert_c0 = certify_transport_v70(t_noisy, res_c0.student, probe_batches, res_c0.uq, res_c0.lam_width)
    cert_c = certify_transport_v70(t_noisy, res_c.student, probe_batches, res_c.uq, res_c.lam_width)

    for label, cert in (("weight_only_pca", cert_a), ("s2_pca", cert_b), ("s2_atg_nogauge", cert_c0), ("s2_atg_full", cert_c)):
        assert cert.all_certificates_valid, f"{label} had {cert.total_violations} certificate violations!"

    rmse_a = cert_a.oscillation_certs["logit_rmse"]
    rmse_b = cert_b.oscillation_certs["logit_rmse"]
    rmse_c0 = cert_c0.oscillation_certs["logit_rmse"]
    rmse_c = cert_c.oscillation_certs["logit_rmse"]
    kl_a = cert_a.oscillation_certs["kl_T_to_S_mean"]
    kl_b = cert_b.oscillation_certs["kl_T_to_S_mean"]
    kl_c0 = cert_c0.oscillation_certs["kl_T_to_S_mean"]
    kl_c = cert_c.oscillation_certs["kl_T_to_S_mean"]

    assert rmse_c < rmse_c0 < rmse_b < rmse_a, (
        f"Expected logit RMSE ordering c < c0 < b < a, got c={rmse_c:.6f}, c0={rmse_c0:.6f}, b={rmse_b:.6f}, a={rmse_a:.6f}"
    )
    assert kl_c < kl_c0 < kl_b < kl_a, (
        f"Expected KL ordering c < c0 < b < a, got c={kl_c:.6f}, c0={kl_c0:.6f}, b={kl_b:.6f}, a={kl_a:.6f}"
    )

    # --- Stage 1C: Budget-driven Delta allocation (B11) + Paged-Secant FP32 (B3) + Adversarial Negative Regressions! ---
    s_cfg_secant = mb_mod.ChordV70Config(
        vocab_size=s_cfg_noisy.vocab_size,
        hidden_size=s_cfg_noisy.hidden_size,
        n_macro_blocks=s_cfg_noisy.n_macro_blocks,
        delta_per_macro=s_cfg_noisy.delta_per_macro,
        ffn_size=s_cfg_noisy.ffn_size,
        delta_num_k_heads=s_cfg_noisy.delta_num_k_heads,
        delta_num_v_heads=s_cfg_noisy.delta_num_v_heads,
        delta_head_k_dim=16,
        delta_head_v_dim=16,
        conv_kernel_size=4,
        attn_num_q_heads=s_cfg_noisy.attn_num_q_heads,
        attn_num_kv_heads=s_cfg_noisy.attn_num_kv_heads,
        attn_head_dim=s_cfg_noisy.attn_head_dim,
        partial_rotary_factor=s_cfg_noisy.partial_rotary_factor,
        rope_theta=s_cfg_noisy.rope_theta,
        rms_norm_eps=s_cfg_noisy.rms_norm_eps,
        clos_b=8,
        use_clos3=True,
        attn_mode="paged_secant",
        window_size=4,
        page_size=4,
        secant_rank=2,
        tie_word_embeddings=False,
        absorbed_rms_gains=True,
    )
    # Wire budget-driven allocation directly through TransportConfig.delta_state_budget!
    res_sec = compile_atg_transport_v70(
        t_noisy,
        s_cfg_secant,
        sketch=sketch_noisy,
        transport_cfg=TransportConfig(
            mode="s2_atg_full",
            optimize_clos_gauge=False,
            clos_als_iters=8,
            delta_state_budget=2304,  # 6 layers * 4 heads * ~96 slots/head
        ),
        dtype=torch.float32,
    )
    alloc_d = res_sec.diagnostics["delta_rank_allocation"]
    assert alloc_d is not None and alloc_d["total_model_delta_state_used"] <= 2304
    cert_sec = certify_transport_v70(t_noisy, res_sec.student, probe_batches[:2], res_sec.uq, res_sec.lam_width)
    assert cert_sec.all_certificates_valid, f"Stage 1C paged_secant FP32 cert violations: {cert_sec.total_violations}"
    assert cert_sec.retrieval_all_certified and math.isfinite(cert_sec.eps_r_max) and 0.0 < cert_sec.eps_r_max < 1e3

    # --- Adversarial Negative & Fail-Closed Regression Suite (B2, B3, B4, B5, B8) ---
    # 1. B2 exact counterexample: 1D FP64 teacher vs FP32 student, W_head=[9,0], embed=1 -> actual <= eps_logit_max (ZERO tol!)
    t1_cfg = mb_mod.QwenHybridTeacherConfig(
        vocab_size=2, hidden_size=1, n_macro_blocks=1, delta_per_macro=1, ffn_size=1,
        delta_num_k_heads=1, delta_num_v_heads=1, delta_head_k_dim=1, delta_head_v_dim=1,
        conv_kernel_size=1, attn_num_q_heads=1, attn_num_kv_heads=1, attn_head_dim=2,
        partial_rotary_factor=0.0, rope_theta=1e4, rms_norm_eps=1e-6, rmsnorm_unit_offset=False,
    )
    s1_cfg = mb_mod.ChordV70Config(
        vocab_size=2, hidden_size=1, n_macro_blocks=1, delta_per_macro=1, ffn_size=1,
        delta_num_k_heads=1, delta_num_v_heads=1, delta_head_k_dim=1, delta_head_v_dim=1,
        conv_kernel_size=1, attn_num_q_heads=1, attn_num_kv_heads=1, attn_head_dim=2,
        partial_rotary_factor=0.0, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="exact", absorbed_rms_gains=True,
    )
    t_b2 = mb_mod.QwenHybridTeacher(t1_cfg).double()
    with torch.no_grad():
        for p in t_b2.parameters():
            p.zero_()
        t_b2.embed_tokens.weight.fill_(1.0)
        t_b2.final_norm.weight.fill_(1.0)
        t_b2.lm_head.weight.copy_(torch.tensor([[9.0], [0.0]], dtype=torch.float64))
    res_b2 = compile_atg_transport_v70(
        t_b2, s1_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float32,
    )
    b2_in = [torch.tensor([[0]], dtype=torch.long)]
    cert_b2 = certify_transport_v70(t_b2, res_b2.student, b2_in, res_b2.uq, res_b2.lam_width)
    assert cert_b2.all_certificates_valid, f"B2 FP64/FP32 cert failed: {cert_b2}"
    assert cert_b2.oscillation_certs["logit_linf_max"] <= cert_b2.eps_logit_max, (
        f"B2 bound underestimated actual error: {cert_b2.oscillation_certs['logit_linf_max']} > {cert_b2.eps_logit_max}"
    )
    # Active CPU BF16 autocast immunity check on certify_transport_v70!
    t_b2_f32 = mb_mod.QwenHybridTeacher(t1_cfg).float()
    with torch.no_grad():
        t_b2_f32.load_state_dict({k: v.float() for k, v in t_b2.state_dict().items()})
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        cert_b2_amp = certify_transport_v70(t_b2_f32, res_b2.student, b2_in, res_b2.uq, res_b2.lam_width)
    assert cert_b2_amp.all_certificates_valid and cert_b2_amp.total_violations == 0, (
        f"BF16 autocast cert failed: {cert_b2_amp}"
    )

    # 2. B3 exact counterexample: paged_secant with huge v_proj (all_certified=False, eps_r=+inf) & zero o_proj MUST fail closed!
    s_b3_cfg = dc_replace(s1_cfg, attn_mode="paged_secant", window_size=1, page_size=1, secant_rank=0)
    res_b3 = compile_atg_transport_v70(
        t_b2, s_b3_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float64,
    )
    with torch.no_grad():
        res_b3.student.macro_blocks[0].attn.mixer.v_proj.weight.fill_(1.0e305)
        res_b3.student.macro_blocks[0].attn.mixer.o_proj.weight.zero_()
    cert_b3 = certify_transport_v70(
        t_b2, res_b3.student, [torch.tensor([[0, 0, 0]], dtype=torch.long)], res_b3.uq, res_b3.lam_width
    )
    assert (not cert_b3.all_certificates_valid) and (not cert_b3.retrieval_all_certified) and math.isinf(cert_b3.eps_r_max), (
        f"B3 failed retrieval cert was silently accepted: {cert_b3}"
    )

    # 3. B4 exact counterexample: incompatible tied student MUST fail closed; compatible tied student preserves embed_tokens!
    s_b4_bad = dc_replace(s1_cfg, tie_word_embeddings=True, absorbed_rms_gains=True)
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_b2, s_b4_bad, transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float64,
        ),
        "B4 incompatible tied student rejection",
    )
    # Compatible tied student (identical E_T == W_H_T, scaling absorbed via final_norm gain when absorbed_rms_gains=False!)
    t_b4_ok = mb_mod.QwenHybridTeacher(dc_replace(t1_cfg, tie_word_embeddings=True)).double()
    with torch.no_grad():
        for p in t_b4_ok.parameters():
            p.zero_()
        t_b4_ok.embed_tokens.weight.copy_(torch.tensor([[1.0], [2.0]], dtype=torch.float64))
        t_b4_ok.final_norm.weight.fill_(3.0)
    s_b4_ok = dc_replace(s1_cfg, tie_word_embeddings=True, absorbed_rms_gains=False)
    res_b4_ok = compile_atg_transport_v70(
        t_b4_ok, s_b4_ok, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float64,
    )
    assert res_b4_ok.diagnostics["tied_embedding_resolution"] == "tied_exact_via_final_norm_gain"
    assert float((res_b4_ok.student.embed_tokens.weight - torch.tensor([[1.0], [2.0]], dtype=torch.float64)).abs().max().item()) < 1e-12
    cert_b4_ok = certify_transport_v70(t_b4_ok, res_b4_ok.student, [torch.tensor([[0, 1]], dtype=torch.long)], res_b4_ok.uq, res_b4_ok.lam_width)
    assert cert_b4_ok.all_certificates_valid and cert_b4_ok.oscillation_certs["logit_linf_max"] < 1e-12

    # 4. B5 exact counterexample: reused doc IDs [1, 2, 1] and [7..7, 42, 42, 7..7] -> zero cross-doc lag leakage!
    sk_b5_121 = collect_s2_sketch(
        t_b2, [(torch.tensor([[0, 0, 0]], dtype=torch.long), torch.tensor([[1, 2, 1]], dtype=torch.long))]
    )
    for lag in (1, 2, 3):
        assert float(sk_b5_121.macro_sketches[0].cross_lags[lag].abs().max().item()) == 0.0, (
            f"B5 [1,2,1] lag-{lag} leaked across documents!"
        )
    toks_b5 = torch.tensor([[0] * 14], dtype=torch.long)
    docs_reused_b5 = torch.tensor([[7, 7, 7, 7, 7, 42, 42, 7, 7, 7, 7, 7, 7, 7]], dtype=torch.long)
    docs_unique_b5 = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 3]], dtype=torch.long)
    sk_reused = collect_s2_sketch(t_b2, [(toks_b5, docs_reused_b5)])
    sk_unique = collect_s2_sketch(t_b2, [(toks_b5, docs_unique_b5)])
    for lag in (1, 2, 3):
        diff_lag = float((sk_reused.macro_sketches[0].cross_lags[lag] - sk_unique.macro_sketches[0].cross_lags[lag]).abs().max().item())
        assert diff_lag < 1e-15, f"B5 reused vs unique doc_ids lag-{lag} diverged: {diff_lag}"

    # 5. B8 exact counterexamples: NaN uq rejected in certify_transport_v70; 1e6 LM head overflow to FP16 rejected!
    _assert_raises(
        ValueError,
        lambda: certify_transport_v70(t_b2, res_b2.student, b2_in, torch.full((1, 1), float("nan")), 1.0),
        "B8 NaN uq rejection in certify_transport_v70",
    )
    t_b8_big = mb_mod.QwenHybridTeacher(t1_cfg).double()
    with torch.no_grad():
        for p in t_b8_big.parameters():
            p.zero_()
        t_b8_big.embed_tokens.weight.fill_(1.0)
        t_b8_big.final_norm.weight.fill_(1.0)
        t_b8_big.lm_head.weight.fill_(1.0e6)
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_b8_big, s1_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float16,
        ),
        "B8 FP16 post-cast LM head overflow rejection",
    )

    # --- Round 3 Regression Suite (B1, B2-FP16-amp, B3-strict/local, B4-componentwise, B7-theta, B8-sketch/FP16-Clos, B10-cap, B12-trunc) ---
    # R3-B1: 1D FP64/FP32 with h_T = 1 + 2^-50, h_S = 2, L = [1.0] -> eps_h_unrolled >= observed strictly (ZERO slack)!
    t_r3_b1 = mb_mod.QwenHybridTeacher(t1_cfg).double()
    with torch.no_grad():
        for p in t_r3_b1.parameters():
            p.zero_()
        t_r3_b1.embed_tokens.weight.fill_(1.0 + 2.0 ** -50)
        t_r3_b1.final_norm.weight.fill_(1.0)
        t_r3_b1.lm_head.weight.copy_(torch.tensor([[1.0], [0.0]], dtype=torch.float64))
    res_r3_b1 = compile_atg_transport_v70(
        t_r3_b1, s1_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float32,
    )
    with torch.no_grad():
        res_r3_b1.student.embed_tokens.weight.fill_(2.0)
    cert_r3_b1 = certify_transport_v70(
        t_r3_b1, res_r3_b1.student, b2_in, res_r3_b1.uq, res_r3_b1.lam_width,
        verified_macro_lipschitz=[1.0],
    )
    assert cert_r3_b1.compositional_budget_verified and cert_r3_b1.eps_h_unrolled is not None
    assert cert_r3_b1.eps_h_unrolled >= cert_r3_b1.macro_observed_errors[0], (
        f"R3-B1 budget underestimated observed error: {cert_r3_b1.eps_h_unrolled} < {cert_r3_b1.macro_observed_errors[0]}"
    )

    # R3-B2: 3D FP64 teacher / FP32 student under CPU FP16 autocast with h ~= (1e-8, 1, 0), W = [+65504, -65504]!
    t3_cfg = dc_replace(t1_cfg, hidden_size=3, vocab_size=2)
    s3_cfg = dc_replace(s1_cfg, hidden_size=3, vocab_size=2)
    t_r3_b2 = mb_mod.QwenHybridTeacher(t3_cfg).double()
    with torch.no_grad():
        for p in t_r3_b2.parameters():
            p.zero_()
        t_r3_b2.embed_tokens.weight.copy_(torch.tensor([[1.0e-8, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64))
        t_r3_b2.final_norm.weight.fill_(1.0)
        t_r3_b2.lm_head.weight.copy_(torch.tensor([[65504.0, 0.001, 1.0], [-65504.0, 0.0, 1.0]], dtype=torch.float64))
    res_r3_b2 = compile_atg_transport_v70(
        t_r3_b2, s3_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.eye(3, dtype=torch.float64), dtype=torch.float32,
    )
    with torch.amp.autocast("cpu", dtype=torch.float16):
        cert_r3_b2 = certify_transport_v70(
            t_r3_b2, res_r3_b2.student, [torch.tensor([[0]], dtype=torch.long)], res_r3_b2.uq, res_r3_b2.lam_width
        )
    assert cert_r3_b2.all_certificates_valid and cert_r3_b2.total_violations == 0, (
        f"R3-B2 FP16 autocast pairwise enclosure failed: {cert_r3_b2}"
    )
    assert cert_r3_b2.top1_certified_fraction == 0.0, (
        f"R3-B2 FP16 autocast falsely certified unsafe margin: {cert_r3_b2.top1_certified_fraction}"
    )

    # R3-B3: Incomplete/inconsistent retrieval cert dict rejections!
    for bad_cd in (
        {"eps_r_max": 0.0},
        {"mode": "paged_secant", "eps_r_max": 0.0, "eps_r": torch.zeros((1, 1, 1)), "all_certified": True, "tol_satisfied": False},
        {"mode": "paged_secant", "eps_r_max": 0.0, "eps_r": torch.tensor([[[float("nan")]]]), "all_certified": True, "tol_satisfied": True},
        {"mode": "paged_secant", "eps_r_max": 0.0, "eps_r": torch.tensor([[[-1.0], [0.0]]]), "all_certified": True, "tol_satisfied": True},
    ):
        ok_cd, _ = _validate_retrieval_cert_dict(bad_cd, expected_mode="paged_secant", page_open_tol=None)
        assert not ok_cd, f"R3-B3 bad retrieval cert was accepted: {bad_cd}"
    # Also confirm failed cert clears retrieval obligation from discharged_obligations & local-only retrieval failure is caught!
    assert "paged_retrieval_all_certified_and_o_proj_bounds" not in cert_b3.discharged_obligations
    res_b3_loc = compile_atg_transport_v70(
        t_b2, s_b3_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float64,
    )
    with torch.no_grad():
        res_b3_loc.student.embed_tokens.weight.zero_()  # ordinary trajectory sees 0 (certified)
        res_b3_loc.student.macro_blocks[0].attn.mixer.v_proj.weight.fill_(1.0e305)  # local projected teacher fails!
        res_b3_loc.student.macro_blocks[0].attn.mixer.o_proj.weight.zero_()
    cert_b3_loc = certify_transport_v70(
        t_b2, res_b3_loc.student, [torch.tensor([[0, 0, 0]], dtype=torch.long)], res_b3_loc.uq, res_b3_loc.lam_width
    )
    assert (not cert_b3_loc.retrieval_all_certified) and (not cert_b3_loc.all_certificates_valid) and math.isinf(cert_b3_loc.eps_r_max), (
        f"R3-B3 local-only retrieval failure was missed: {cert_b3_loc}"
    )

    # R3-B4: Global scale masking counterexample E_S=[1e8, 1], W_{H,S}=[1e8, 9] MUST be rejected!
    t_r3_b4 = mb_mod.QwenHybridTeacher(t1_cfg).double()
    with torch.no_grad():
        for p in t_r3_b4.parameters():
            p.zero_()
        t_r3_b4.embed_tokens.weight.copy_(torch.tensor([[1.0e8], [1.0]], dtype=torch.float64))
        t_r3_b4.final_norm.weight.fill_(1.0)
        t_r3_b4.lm_head.weight.copy_(torch.tensor([[1.0e8], [9.0]], dtype=torch.float64))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r3_b4, dc_replace(s1_cfg, tie_word_embeddings=True, absorbed_rms_gains=True),
            transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float64,
        ),
        "R3-B4 componentwise tied mismatch [1e8,1] vs [1e8,9] rejection",
    )

    # R3-B7: Small rope_theta mismatch (1e-14 vs 1e-13) with active RoPE MUST be rejected!
    t_r3_b7_cfg = dc_replace(t1_cfg, attn_head_dim=4, partial_rotary_factor=1.0, rope_theta=1.0e-14)
    s_r3_b7_cfg = dc_replace(s1_cfg, attn_head_dim=4, partial_rotary_factor=1.0, rope_theta=1.0e-13)
    t_r3_b7 = mb_mod.QwenHybridTeacher(t_r3_b7_cfg).double()
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r3_b7, s_r3_b7_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float64,
        ),
        "R3-B7 rope_theta 1e-14 vs 1e-13 rejection",
    )

    # R3-B8: NaN in sketch.sigma_k / sigma_h_in rejected; FP16 Clos-3 reports true FP64 error & satisfies post-cast cap!
    sk_nan = collect_s2_sketch(t_b2, b2_in)
    sk_nan.macro_sketches[0].delta_sketches[0].sigma_k.fill_(float("nan"))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_b2, s1_cfg, sketch=sk_nan, transport_cfg=TransportConfig(mode="s2_atg_full"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64), dtype=torch.float64,
        ),
        "R3-B8 NaN sketch.sigma_k rejection",
    )
    clos_fp16 = mb_mod.Clos3LinearV70(1, 1, b=1).half()
    f11 = torch.full((1, 1, 1), 1.1, dtype=torch.float64)
    err_fp16_c = _set_linear_or_clos3(
        clos_fp16, torch.full((1, 1), 1.1 ** 3, dtype=torch.float64),
        precomputed_factors=(f11, f11, f11), name="r3_b8_fp16_clos",
    )
    assert err_fp16_c["op_err"] > 1.0e-4, f"R3-B8 FP16 Clos3 masked error: {err_fp16_c}"
    # R3-B10: FP16 Clos3 factor cap 0.7 strictly satisfied AFTER casting to FP16 + FP16 gauge deployed loss!
    clos_cap = mb_mod.Clos3LinearV70(1, 1, b=1).half()
    _set_linear_or_clos3(
        clos_cap, torch.full((1, 1), 1.0, dtype=torch.float64), max_norm=0.7, name="r3_b10_fp16_cap"
    )
    for p_cap in (clos_cap.b1, clos_cap.b2, clos_cap.b3):
        assert _op_norm(_to_f64(p_cap[0])) <= 0.7, f"R3-B10 post-cast FP16 norm exceeded 0.7: {_op_norm(_to_f64(p_cap[0]))}"
    t4_cfg = mb_mod.QwenHybridTeacherConfig(
        vocab_size=4, hidden_size=4, n_macro_blocks=1, delta_per_macro=1, ffn_size=4,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=2, delta_head_v_dim=2,
        conv_kernel_size=1, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=2,
        partial_rotary_factor=0.0, rope_theta=1e4, rms_norm_eps=1e-6, rmsnorm_unit_offset=False,
    )
    s4_cfg = mb_mod.ChordV70Config(
        vocab_size=4, hidden_size=4, n_macro_blocks=1, delta_per_macro=1, ffn_size=4,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=2, delta_head_v_dim=2,
        conv_kernel_size=1, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=2,
        partial_rotary_factor=0.0, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=True, clos_b=2, attn_mode="exact", absorbed_rms_gains=True,
    )
    t_r3_b10 = mb_mod.QwenHybridTeacher(t4_cfg).double()
    with torch.no_grad():
        for p in t_r3_b10.parameters():
            p.zero_()
        t_r3_b10.embed_tokens.weight.copy_(torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64)))
        t_r3_b10.final_norm.weight.fill_(1.0)
        t_r3_b10.lm_head.weight.copy_(torch.eye(4, dtype=torch.float64))
        t_r3_b10.macro_blocks[0].attn.mixer.o_proj.weight.copy_(
            torch.tensor([[2.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        )
    sk_r3_b10 = collect_s2_sketch(t_r3_b10, [torch.tensor([[0, 1, 2, 3]], dtype=torch.long)])
    res_r3_b10 = compile_atg_transport_v70(
        t_r3_b10, s4_cfg, sketch=sk_r3_b10,
        transport_cfg=TransportConfig(mode="s2_atg_full", optimize_clos_gauge=True, clos_gauge_outer_iters=1, clos_als_iters=6, clos_random_restarts=0),
        dtype=torch.float16,
    )
    gi_b10 = res_r3_b10.diagnostics["gauge_info"]
    assert gi_b10["deployed_weighted_loss"] > 0.0 and gi_b10["deployment_quantization_delta"] > 0.0, (
        f"R3-B10 FP16 gauge deployed loss masked quantization error: {gi_b10}"
    )

    # R3-B12: Naive SwiGLU truncation on extreme (down=1e-200, up=1e100, gate=1e100) reports honest >= 1.9 bound!
    t_b12_cfg = dc_replace(t1_cfg, hidden_size=2, ffn_size=2)
    s_b12_cfg = dc_replace(s1_cfg, hidden_size=2, ffn_size=1)
    t_b12 = mb_mod.QwenHybridTeacher(t_b12_cfg).double()
    with torch.no_grad():
        for p in t_b12.parameters():
            p.zero_()
        t_b12.final_norm.weight.fill_(1.0)
        t_b12.macro_blocks[0].deltas[0].post_attn_norm.weight.fill_(1.0)
        t_b12.macro_blocks[0].attn.post_attn_norm.weight.fill_(1.0)
        dm_mlp = t_b12.macro_blocks[0].deltas[0].mlp
        dm_mlp.down_proj.weight.copy_(torch.tensor([[1.0, 1.0e-200], [0.0, 0.0]], dtype=torch.float64))
        dm_mlp.up_proj.weight.copy_(torch.tensor([[10.0, 0.0], [1.0e100, 0.0]], dtype=torch.float64))
        dm_mlp.gate_proj.weight.copy_(torch.tensor([[10.0, 0.0], [1.0e100, 0.0]], dtype=torch.float64))
    res_b12_tr = compile_atg_transport_v70(
        t_b12, s_b12_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.eye(2, dtype=torch.float64), dtype=torch.float64,
    )
    assert res_b12_tr.diagnostics["total_swiglu_truncation_cert"] >= 1.9, (
        f"R3-B12 extreme truncation bound underflowed: {res_b12_tr.diagnostics['total_swiglu_truncation_cert']}"
    )
    # Flush-independent bit-view subnormal detection under torch.set_flush_denormal(True)!
    sub_f32 = torch.tensor([float(2.0 ** -127)], dtype=torch.float32)
    sub_f64 = torch.tensor([float(2.0 ** -1023)], dtype=torch.float64)
    prior_ftz = float((sub_f32 + 0.0).item()) == 0.0
    torch.set_flush_denormal(True)
    try:
        assert _has_ieee_subnormal_or_nonfinite(sub_f32) and _has_ieee_subnormal_or_nonfinite(sub_f64)
        assert not _has_ieee_subnormal_or_nonfinite(torch.tensor([0.0, 1.0], dtype=torch.float32))
    finally:
        torch.set_flush_denormal(prior_ftz)

    # --- Round 4 End-to-End Regressions (B1, B4, B8, A4 grad snapshot) ---
    # R4-B1: FP64 projection cancellation h_T=(2^54, 1, -2^54, 0) & (2^27, 2^-27, -2^27, 0) enclosed!
    t_r4_b1_cfg = dc_replace(t4_cfg, vocab_size=2, hidden_size=4)
    s_r4_b1_cfg = dc_replace(s1_cfg, vocab_size=2, hidden_size=1)
    for h_vec, true_disc in (
        ([float(2 ** 54), 1.0, -float(2 ** 54), 0.0], 0.25),
        ([float(2 ** 27), float(2.0 ** -27), -float(2 ** 27), 0.0], float(2.0 ** -29)),
    ):
        t_c = mb_mod.QwenHybridTeacher(t_r4_b1_cfg).double()
        s_c = mb_mod.ChordV70Model(s_r4_b1_cfg).double()
        with torch.no_grad():
            for p in t_c.parameters():
                p.zero_()
            for p in s_c.parameters():
                p.zero_()
            t_c.embed_tokens.weight[0].copy_(torch.tensor(h_vec, dtype=torch.float64))
            t_c.final_norm.weight.fill_(1.0)
            if s_c.final_norm.weight is not None:
                s_c.final_norm.weight.fill_(1.0)
        uq_c = torch.full((4, 1), 0.5, dtype=torch.float64)
        cert_r4_b1 = certify_transport_v70(
            t_c, s_c, [torch.tensor([[0]], dtype=torch.long)], uq_c, 0.5, verified_macro_lipschitz=[1.0]
        )
        assert cert_r4_b1.e0_embed >= true_disc and cert_r4_b1.eps_h_unrolled is not None and cert_r4_b1.eps_h_unrolled >= true_disc, (
            f"R4-B1 FP64 projection cancellation underestimated true_disc={true_disc}: "
            f"e0={cert_r4_b1.e0_embed}, eps_h={cert_r4_b1.eps_h_unrolled}"
        )

    # R4-B4: Small tied-head mismatch (2e-14, 1e-14) vs (2e-14, 9e-14) AND FP16 gain-recovery zeroing rejected!
    t_r4_b4a = mb_mod.QwenHybridTeacher(dc_replace(t1_cfg, vocab_size=2, hidden_size=1, tie_word_embeddings=False)).double()
    with torch.no_grad():
        for p in t_r4_b4a.parameters():
            p.zero_()
        t_r4_b4a.embed_tokens.weight.copy_(torch.tensor([[2.0e-14], [1.0e-14]], dtype=torch.float64))
        t_r4_b4a.final_norm.weight.fill_(1.0)
        t_r4_b4a.lm_head.weight.copy_(torch.tensor([[2.0e-14], [9.0e-14]], dtype=torch.float64))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r4_b4a,
            dc_replace(s1_cfg, vocab_size=2, hidden_size=1, tie_word_embeddings=True, absorbed_rms_gains=True),
            transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64),
            dtype=torch.float64,
        ),
        "R4-B4 small-magnitude tied mismatch (2e-14, 1e-14) vs (2e-14, 9e-14) rejection",
    )
    t_r4_b4b_cfg = dc_replace(t1_cfg, vocab_size=1, hidden_size=2, tie_word_embeddings=False)
    s_r4_b4b_cfg = dc_replace(s1_cfg, vocab_size=1, hidden_size=2, tie_word_embeddings=True, absorbed_rms_gains=False)
    t_r4_b4b = mb_mod.QwenHybridTeacher(t_r4_b4b_cfg).double()
    with torch.no_grad():
        for p in t_r4_b4b.parameters():
            p.zero_()
        t_r4_b4b.embed_tokens.weight.copy_(torch.tensor([[1.0e-4, 1.0e-8]], dtype=torch.float64))
        t_r4_b4b.final_norm.weight.fill_(1.0)
        t_r4_b4b.lm_head.weight.copy_(torch.tensor([[1.0, 1.0e-4]], dtype=torch.float64))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r4_b4b, s_r4_b4b_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.eye(2, dtype=torch.float64), dtype=torch.float16,
        ),
        "R4-B4 FP16 gain-recovery coordinate erasure (1e-4, 1e-8) -> (1, 1e-4) rejection",
    )

    # R4-B8: Large finite Sigma_final = 5e307 * I_4 preserves exact RMS scale 1.0 (installs I_4, NOT 0.001 I_4)!
    t_r4_b8 = mb_mod.QwenHybridTeacher(t4_cfg).double()
    with torch.no_grad():
        for p in t_r4_b8.parameters():
            p.zero_()
        t_r4_b8.embed_tokens.weight.copy_(torch.eye(4, dtype=torch.float64))
        t_r4_b8.final_norm.weight.fill_(1.0)
        t_r4_b8.lm_head.weight.copy_(torch.eye(4, dtype=torch.float64))
    sk_r4_b8 = collect_s2_sketch(t_r4_b8, [torch.tensor([[0, 1, 2, 3]], dtype=torch.long)])
    sk_r4_b8.sigma_final.copy_(torch.eye(4, dtype=torch.float64) * 5.0e307)
    res_r4_b8 = compile_atg_transport_v70(
        t_r4_b8,
        dc_replace(s4_cfg, use_clos3=False),
        sketch=sk_r4_b8,
        transport_cfg=TransportConfig(mode="s2_atg_full", use_off_subspace_rms_approx=True),
        oracle_uq=torch.eye(4, dtype=torch.float64),
        dtype=torch.float64,
    )
    err_lm_b8 = float((res_r4_b8.student.lm_head.weight.detach() - torch.eye(4, dtype=torch.float64)).abs().max().item())
    assert err_lm_b8 < 1e-12, f"R4-B8 5e307*I_4 RMS scale corrupted installed LM head: max_err={err_lm_b8}"

    # --- Round 5 End-to-End Regressions (B1, B4, B8) ---
    # R5-B1: Stored FP32 subnormal UQ=(1,2^-127,0,0) under FTZ + FP64 h_T=2^-600, UQ=2^-600, lam=2^600 fail closed!
    uq_r5_f32_sub = torch.tensor([[1.0], [float(2.0 ** -127)], [0.0], [0.0]], dtype=torch.float32)
    t_r5_b1 = mb_mod.QwenHybridTeacher(t_r4_b1_cfg).double()
    s_r5_b1 = mb_mod.ChordV70Model(s_r4_b1_cfg).double()
    with torch.no_grad():
        for p in t_r5_b1.parameters():
            p.zero_()
        for p in s_r5_b1.parameters():
            p.zero_()
        t_r5_b1.embed_tokens.weight[0].copy_(torch.tensor([0.0, float(2.0 ** 100), 0.0, 0.0], dtype=torch.float64))
        t_r5_b1.final_norm.weight.fill_(1.0)
    torch.set_flush_denormal(True)
    try:
        cert_r5_b1_sub = certify_transport_v70(
            t_r5_b1, s_r5_b1, [torch.tensor([[0]], dtype=torch.long)], uq_r5_f32_sub, 0.5, verified_macro_lipschitz=[1.0]
        )
        assert (
            (not cert_r5_b1_sub.all_certificates_valid)
            and (not cert_r5_b1_sub.compositional_budget_verified)
            and cert_r5_b1_sub.eps_h_unrolled is not None
            and math.isinf(cert_r5_b1_sub.eps_h_unrolled)
        ), f"R5-B1 FP32 subnormal UQ failed to fail closed under FTZ: {cert_r5_b1_sub}"
    finally:
        torch.set_flush_denormal(prior_ftz)
    with torch.no_grad():
        t_r5_b1.embed_tokens.weight[0].copy_(torch.tensor([0.0, float(2.0 ** -600), 0.0, 0.0], dtype=torch.float64))
    uq_r5_600 = torch.tensor([[1.0], [float(2.0 ** -600)], [0.0], [0.0]], dtype=torch.float64)
    cert_r5_b1_600 = certify_transport_v70(
        t_r5_b1, s_r5_b1, [torch.tensor([[0]], dtype=torch.long)], uq_r5_600, float(2.0 ** 600), verified_macro_lipschitz=[1.0]
    )
    assert (
        (not cert_r5_b1_600.all_certificates_valid)
        and (not cert_r5_b1_600.compositional_budget_verified)
        and cert_r5_b1_600.eps_h_unrolled is not None
        and math.isinf(cert_r5_b1_600.eps_h_unrolled)
    ), f"R5-B1 2^-600/2^600 projection underflow failed to fail closed: {cert_r5_b1_600}"

    # R5-B4: FP64 (1, 1-2^-50) vs (1, 1+2^-50), (1, 1-2^-52) vs (1, 1) gain-recovery, & 4D Hadamard (2^53,2^53) vs (2^53,2^53-8) rejected!
    t_r5_b4a = mb_mod.QwenHybridTeacher(dc_replace(t1_cfg, vocab_size=2, hidden_size=1, tie_word_embeddings=False)).double()
    with torch.no_grad():
        for p in t_r5_b4a.parameters():
            p.zero_()
        t_r5_b4a.embed_tokens.weight.copy_(torch.tensor([[1.0], [1.0 - float(2.0 ** -50)]], dtype=torch.float64))
        t_r5_b4a.final_norm.weight.fill_(1.0)
        t_r5_b4a.lm_head.weight.copy_(torch.tensor([[1.0], [1.0 + float(2.0 ** -50)]], dtype=torch.float64))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r5_b4a,
            dc_replace(s1_cfg, vocab_size=2, hidden_size=1, tie_word_embeddings=True, absorbed_rms_gains=True),
            transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64),
            dtype=torch.float64,
        ),
        "R5-B4 FP64 (1, 1-2^-50) vs (1, 1+2^-50) rejection",
    )
    with torch.no_grad():
        t_r5_b4a.embed_tokens.weight.copy_(torch.tensor([[1.0], [1.0 - float(2.0 ** -52)]], dtype=torch.float64))
        t_r5_b4a.lm_head.weight.copy_(torch.tensor([[1.0], [1.0]], dtype=torch.float64))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r5_b4a,
            dc_replace(s1_cfg, vocab_size=2, hidden_size=1, tie_word_embeddings=True, absorbed_rms_gains=False),
            transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.ones((1, 1), dtype=torch.float64),
            dtype=torch.float64,
        ),
        "R5-B4 FP64 non-proportional (1, 1-2^-52) vs (1, 1) gain-recovery rejection",
    )
    t_r5_b4b = mb_mod.QwenHybridTeacher(dc_replace(t4_cfg, vocab_size=2, hidden_size=4, tie_word_embeddings=False)).double()
    h4_r5 = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float64) * 0.5
    with torch.no_grad():
        for p in t_r5_b4b.parameters():
            p.zero_()
        t_r5_b4b.embed_tokens.weight.copy_(torch.tensor([[float(2 ** 53), float(2 ** 53), 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64))
        t_r5_b4b.final_norm.weight.fill_(1.0)
        t_r5_b4b.lm_head.weight.copy_(torch.tensor([[float(2 ** 53), float(2 ** 53) - 8.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r5_b4b,
            dc_replace(s4_cfg, vocab_size=2, hidden_size=4, use_clos3=False, tie_word_embeddings=True, absorbed_rms_gains=True),
            transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=h4_r5,
            dtype=torch.float64,
        ),
        "R5-B4 4D Hadamard (2^53, 2^53) vs (2^53, 2^53-8) rejection",
    )

    # R5-B8: Indefinite Sigma_final=diag(-1,1,1,1) with UQ=e_1 (matching head counts & clos_b=1!) AND g_downstream=-I_4 rejected!
    sk_r5_b8a = collect_s2_sketch(t_r4_b8, [torch.tensor([[0, 1, 2, 3]], dtype=torch.long)])
    sk_r5_b8a.sigma_final.copy_(torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0], dtype=torch.float64)))
    s_r5_b8a_cfg = dc_replace(s4_cfg, vocab_size=4, hidden_size=1, use_clos3=False, clos_b=1, tie_word_embeddings=False)
    try:
        compile_atg_transport_v70(
            t_r4_b8,
            s_r5_b8a_cfg,
            sketch=sk_r5_b8a,
            transport_cfg=TransportConfig(mode="s2_atg_full", use_off_subspace_rms_approx=True),
            oracle_uq=torch.tensor([[1.0], [0.0], [0.0], [0.0]], dtype=torch.float64),
            dtype=torch.float64,
        )
        raise AssertionError("R5-B8 indefinite Sigma_final=diag(-1,1,1,1) was accepted")
    except ValueError as exc_b8a:
        msg_b8a = str(exc_b8a).lower()
        assert ("positive semidefinite" in msg_b8a) or ("negative covariance" in msg_b8a), (
            f"R5-B8 Sigma_final rejected for wrong reason: {exc_b8a}"
        )
    sk_r5_b8b = collect_s2_sketch(t_r4_b8, [torch.tensor([[0, 1, 2, 3]], dtype=torch.long)])
    sk_r5_b8b.macro_sketches[0].g_downstream.copy_(-torch.eye(4, dtype=torch.float64))
    try:
        compile_atg_transport_v70(
            t_r4_b8,
            s4_cfg,
            sketch=sk_r5_b8b,
            transport_cfg=TransportConfig(mode="s2_atg_full"),
            oracle_uq=torch.eye(4, dtype=torch.float64),
            dtype=torch.float64,
        )
        raise AssertionError("R5-B8 negative g_downstream=-I_4 was accepted")
    except ValueError as exc_b8b:
        msg_b8b = str(exc_b8b).lower()
        assert ("downstream metric" in msg_b8b) or ("positive semidefinite" in msg_b8b), (
            f"R5-B8 g_downstream rejected for wrong reason: {exc_b8b}"
        )

    # --- Round 6 End-to-End Regressions (B4 large-vocab V=4,097 above Fraction cutoff) ---
    t_r6_4097_cfg = dc_replace(t4_cfg, vocab_size=4097, hidden_size=4, tie_word_embeddings=False)
    s_r6_4097_cfg = dc_replace(s4_cfg, vocab_size=4097, hidden_size=4, use_clos3=False, tie_word_embeddings=True, absorbed_rms_gains=False)
    t_r6_4097 = mb_mod.QwenHybridTeacher(t_r6_4097_cfg).double()
    with torch.no_grad():
        for p in t_r6_4097.parameters():
            p.zero_()
        t_r6_4097.embed_tokens.weight[0].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
        t_r6_4097.embed_tokens.weight[1].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
        t_r6_4097.embed_tokens.weight[2].copy_(torch.tensor([1.0 / 32.0, 1.0 / 8.0, 0.0, 0.0], dtype=torch.float64))
        t_r6_4097.final_norm.weight.fill_(1.0)
        t_r6_4097.lm_head.weight.copy_(3.0 * t_r6_4097.embed_tokens.weight)
    res_r6_4097_ok = compile_atg_transport_v70(
        t_r6_4097, s_r6_4097_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"), oracle_uq=h4_r5, dtype=torch.float64
    )
    assert res_r6_4097_ok.diagnostics["tied_embedding_resolution"] == "tied_exact_via_final_norm_gain"
    with torch.no_grad():
        t_r6_4097.lm_head.weight[1].copy_(torch.tensor([3.0, float(2.0 ** -52), float(2.0 ** -52), 0.0], dtype=torch.float64))
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_r6_4097, s_r6_4097_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"), oracle_uq=h4_r5, dtype=torch.float64
        ),
        "R6-B4 V=4,097 above Fraction cutoff non-proportional W_1=(3, 2^-52, 2^-52, 0) rejection",
    )

    # --- Round 7 End-to-End Regressions (B4 direct-coincidence rounded scaled-product bypass!) ---
    for v_r7, dt_r7, ds_r7 in ((4097, 8, 4), (8192, 4, 2), (8193, 4, 2)):
        t_r7_cfg = dc_replace(t4_cfg, vocab_size=v_r7, hidden_size=dt_r7, rms_norm_eps=1e-6, tie_word_embeddings=False)
        s_r7_cfg = dc_replace(
            s4_cfg, vocab_size=v_r7, hidden_size=ds_r7, rms_norm_eps=1e-6,
            use_clos3=False, clos_b=1, tie_word_embeddings=True, absorbed_rms_gains=False,
        )
        t_r7 = mb_mod.QwenHybridTeacher(t_r7_cfg).double()
        with torch.no_grad():
            for p in t_r7.parameters():
                p.zero_()
            t_r7.embed_tokens.weight[0, 0] = 3.0
            t_r7.embed_tokens.weight[1, 0] = 3.0
            t_r7.final_norm.weight.fill_(0.0 if t_r7_cfg.rmsnorm_unit_offset else 1.0)  # effective gain 1.0
            t_r7.lm_head.weight[0, 0] = 1.5
            t_r7.lm_head.weight[1, 0] = 1.5
        uq_r7 = torch.eye(dt_r7, ds_r7, dtype=torch.float64)
        res_r7_ok = compile_atg_transport_v70(
            t_r7, s_r7_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"), oracle_uq=uq_r7, dtype=torch.float64
        )
        assert res_r7_ok.diagnostics["tied_embedding_resolution"] == "tied_exact_coincident", (
            f"R7-B4 V={v_r7} exact direct coincidence unexpected resolution: {res_r7_ok.diagnostics}"
        )
        with torch.no_grad():
            t_r7.lm_head.weight[1, 0] = 1.5 + float(2.0 ** -52)
        _assert_raises(
            ValueError,
            lambda tr=t_r7, sc=s_r7_cfg, uq_=uq_r7: compile_atg_transport_v70(
                tr, sc, transport_cfg=TransportConfig(mode="weight_only_pca"), oracle_uq=uq_, dtype=torch.float64
            ),
            f"R7-B4 V={v_r7} d={dt_r7}->{ds_r7} direct-coincidence rounded-product bypass rejection",
        )

    # --- GPU/FP32 Compiler Contract & Parity Check (TransportConfig + kwargs + diagnostics) ---
    if not torch.cuda.is_available():
        _assert_raises(
            ValueError,
            lambda: compile_atg_transport_v70(
                t_noisy, s_cfg_noisy, sketch=sketch_noisy,
                transport_cfg=TransportConfig(mode="weight_only_pca", compute_device="cuda"),
            ),
            "compile_atg_transport_v70 compute_device='cuda' fail-closed when CUDA unavailable",
        )
    _assert_raises(
        TypeError,
        lambda: compile_atg_transport_v70(
            t_noisy, s_cfg_noisy, sketch=sketch_noisy,
            transport_cfg=TransportConfig(mode="weight_only_pca"),
            use_megakernel="yes",  # type: ignore[arg-type]
        ),
        "compile_atg_transport_v70 non-bool use_megakernel fail-closed",
    )
    res_c_fp32 = compile_atg_transport_v70(
        t_noisy,
        s_cfg_noisy,
        sketch=sketch_noisy,
        transport_cfg=TransportConfig(
            mode="s2_atg_full",
            optimize_clos_gauge=True,
            clos_gauge_outer_iters=4,
            clos_als_iters=10,
            clos_random_restarts=1,
            compute_device="cpu",
            solver_dtype="fp64",
            use_megakernel=True,
        ),
        solver_dtype="fp32",  # explicit kwarg overrides TransportConfig.solver_dtype
        use_megakernel=False,  # explicit kwarg overrides TransportConfig.use_megakernel
        dtype=torch.float32,
    )
    assert res_c_fp32.diagnostics["compute_device"] == "cpu"
    assert res_c_fp32.diagnostics["solver_dtype"] == "torch.float32"
    assert res_c_fp32.diagnostics["megakernel_active"] is False
    assert res_c_fp32.diagnostics["total_swiglu_sign_conflict_merges"] == 0
    assert "megakernel_dispatches" in res_c_fp32.diagnostics and "fp64_fallback_count" in res_c_fp32.diagnostics
    assert next(res_c_fp32.student.parameters()).device.type == "cpu"
    assert res_c_fp32.uq.device.type == "cpu" and res_c_fp32.uq.dtype == torch.float64
    cert_c_fp32 = certify_transport_v70(t_noisy, res_c_fp32.student, probe_batches, res_c_fp32.uq, res_c_fp32.lam_width)
    assert cert_c_fp32.all_certificates_valid and cert_c_fp32.total_violations == 0, (
        f"FP32 solver Stage 1B cert violations: {cert_c_fp32.total_violations}"
    )
    rmse_c_fp32 = cert_c_fp32.oscillation_certs["logit_rmse"]
    assert rmse_c_fp32 < rmse_b, (
        f"FP32 solver s2_atg_full failed to beat s2_pca: fp32_rmse={rmse_c_fp32:.4f} vs pca={rmse_b:.4f}"
    )

    # --- Round 2 End-to-End Regressions (L5450 S2 Trace Lifetime + #517 Tier 0 Sigma_balanced & Large-V Tied Identity) ---
    # R2-S2-Trace: Batch-0 traces & S_states MUST be freed BEFORE batch-1 forward_with_traces runs!
    trace_wrefs: List[Tuple[Any, Any]] = []
    orig_fwt = t_b2.forward_with_traces

    def _spy_fwt(inp: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        if trace_wrefs:
            gc.collect()
            he_ref, s_ref = trace_wrefs[-1]
            assert he_ref() is None and s_ref() is None, (
                f"R2-S2-Trace batch-0 trace still alive during batch-1 forward: h_embed={he_ref() is not None}, S={s_ref() is not None}"
            )
        out_tr = orig_fwt(inp, doc_ids=doc_ids)
        d0_tr = out_tr["macro_traces"][0]["delta_traces"][0]
        s_t = d0_tr.get("S_states", d0_tr.get("S_seq"))
        trace_wrefs.append((weakref.ref(out_tr["h_embed"]), weakref.ref(s_t)))
        return out_tr

    t_b2.forward_with_traces = _spy_fwt  # type: ignore[method-assign]
    try:
        _ = collect_s2_sketch(t_b2, [b2_in[0], b2_in[0]])
    finally:
        t_b2.forward_with_traces = orig_fwt  # type: ignore[method-assign]
    assert len(trace_wrefs) == 2

    # R2-Tier0-Sigma (#517): Trace-equalized sigma_global counts Sigma_embed ONCE (not twice!) & resists late-layer scale!
    t_sig_cfg = dc_replace(t4_cfg, n_macro_blocks=2, delta_per_macro=1)
    t_sig = mb_mod.QwenHybridTeacher(t_sig_cfg).double()
    with torch.no_grad():
        for p in t_sig.parameters():
            p.zero_()
        t_sig.embed_tokens.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64))
        t_sig.final_norm.weight.fill_(1.0)
        # Macro 0 outputs huge 100*e_1 so macro[1] input & h_final have 10,000x larger trace than h_embed!
        t_sig.macro_blocks[0].attn.input_norm.weight.fill_(1.0)
        t_sig.macro_blocks[0].attn.mixer.v_proj.weight.copy_(torch.eye(4, dtype=torch.float64))
        t_sig.macro_blocks[0].attn.mixer.o_proj.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.0], [100.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64))
        t_sig.macro_blocks[0].attn.mixer.q_proj.weight.copy_(torch.eye(8, 4, dtype=torch.float64))
    sk_bal = collect_s2_sketch(t_sig, [torch.tensor([[0]], dtype=torch.long)])
    assert abs(float(torch.trace(sk_bal.sigma_global).item()) - 4.0) < 1e-10, (
        f"R2-Tier0-Sigma trace(sigma_global) != d_t=4.0: {float(torch.trace(sk_bal.sigma_global).item())}"
    )
    # 3 distinct stages [h_embed (e_0), h_1 (e_0 + c*e_1 ~= e_1), h_final (~= e_1)] -> e_0 weight ~= 4/3 (NOT 1e-4 or 2/4)!
    e0_diag = float(sk_bal.sigma_global[0, 0].item())
    assert 1.2 < e0_diag < 1.5, (
        f"R2-Tier0-Sigma e_0 diagonal should be ~= 4/3 (equalized 3 stages, zero embed double-count), got {e0_diag}"
    )

    # R2-Tier0-Tied (#517): Exact tied full-width identity above V*d_T*d_S > 65,536 with NON-UNIFORM final_norm_gain!
    t_tid_cfg = dc_replace(t4_cfg, vocab_size=5000, hidden_size=4, tie_word_embeddings=True)
    s_tid_cfg = dc_replace(s4_cfg, vocab_size=5000, hidden_size=4, use_clos3=False, tie_word_embeddings=True, absorbed_rms_gains=False)
    t_tid = mb_mod.QwenHybridTeacher(t_tid_cfg).double()
    with torch.no_grad():
        t_tid.final_norm.weight.copy_(torch.tensor([0.7, 1.3, 0.9, 1.5], dtype=torch.float64))
    res_tid_ok = compile_atg_transport_v70(
        t_tid, s_tid_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.eye(4, dtype=torch.float64), dtype=torch.float64,
    )
    assert res_tid_ok.diagnostics["tied_embedding_resolution"] == "tied_exact_via_final_norm_gain", (
        f"R2-Tier0-Tied V=5000 d=4->4 non-uniform final_norm failed: {res_tid_ok.diagnostics}"
    )
    cert_tid_ok = certify_transport_v70(
        t_tid, res_tid_ok.student, [torch.tensor([[0, 1, 2, 3]], dtype=torch.long)], res_tid_ok.uq, res_tid_ok.lam_width
    )
    assert cert_tid_ok.all_certificates_valid and cert_tid_ok.oscillation_certs["logit_linf_max"] < 1e-12, (
        f"R2-Tier0-Tied V=5000 identity cert error: {cert_tid_ok.oscillation_certs}"
    )
    # Verify untied 1-ULP perturbation on V=5000 is STILL rejected fail-closed (zero B4 regression)!
    t_tid_bad = mb_mod.QwenHybridTeacher(dc_replace(t_tid_cfg, tie_word_embeddings=False)).double()
    with torch.no_grad():
        t_tid_bad.load_state_dict(t_tid.state_dict(), strict=False)
        t_tid_bad.lm_head.weight.copy_(t_tid.embed_tokens.weight)
        t_tid_bad.lm_head.weight[1, 1] += float(2.0 ** -50)
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_tid_bad, s_tid_cfg, transport_cfg=TransportConfig(mode="weight_only_pca"),
            oracle_uq=torch.eye(4, dtype=torch.float64), dtype=torch.float64,
        ),
        "R2-Tier0-Tied V=5000 1-ULP untied perturbation fail-closed rejection",
    )
    # R3-Tier0(a) (#527): W_0 = 3 e_1, W_1 = (3 + 2^-51) e_1, gain = 1/3 (both round to 1.0 in lm_abs!) MUST be rejected!
    t_r3_t0 = mb_mod.QwenHybridTeacher(dc_replace(t1_cfg, vocab_size=2, hidden_size=1, tie_word_embeddings=False)).double()
    with torch.no_grad():
        for p in t_r3_t0.parameters():
            p.zero_()
        t_r3_t0.embed_tokens.weight.copy_(torch.tensor([[1.0], [1.0]], dtype=torch.float64))
        t_r3_t0.final_norm.weight.fill_(1.0 / 3.0)
        t_r3_t0.lm_head.weight.copy_(torch.tensor([[3.0], [3.0 + float(2.0 ** -51)]], dtype=torch.float64))
    for abs_g in (True, False):
        _assert_raises(
            ValueError,
            lambda ag=abs_g: compile_atg_transport_v70(
                t_r3_t0,
                dc_replace(s1_cfg, vocab_size=2, hidden_size=1, tie_word_embeddings=True, absorbed_rms_gains=ag),
                transport_cfg=TransportConfig(mode="weight_only_pca"),
                oracle_uq=torch.ones((1, 1), dtype=torch.float64),
                dtype=torch.float64,
            ),
            f"R3-Tier0(a) rounded lm_abs bypass (3 vs 3+2^-51, gain=1/3, absorbed={abs_g}) rejection",
        )

    # --- #661 GPU-Fast-Compile Regressions (Zero .cpu()/.tolist()/Fraction in SwiGLU GPU path + S2 + Chunked Vocab) ---
    # R661-1a: Static AST + live runtime trap verifying ZERO .cpu(), .tolist(), or Fraction calls inside _merge_swiglu_neurons_gpu_fast!
    import ast as _ast
    import inspect as _inspect

    _gpu_fn_src = _inspect.getsource(_merge_swiglu_neurons_gpu_fast)
    _gpu_fn_ast = _ast.parse(_gpu_fn_src)
    for _node in _ast.walk(_gpu_fn_ast):
        if isinstance(_node, _ast.Attribute) and _node.attr in ("cpu", "tolist"):
            raise AssertionError(f"R661-1a static AST violation: .{_node.attr}() found inside _merge_swiglu_neurons_gpu_fast")
        if isinstance(_node, _ast.Name) and _node.id == "Fraction":
            raise AssertionError("R661-1a static AST violation: Fraction referenced inside _merge_swiglu_neurons_gpu_fast")

    gen_661 = torch.Generator(device="cpu").manual_seed(66101)
    wg_661 = torch.randn((96, 16), generator=gen_661, dtype=torch.float64) * 0.35
    wu_661 = torch.randn((96, 16), generator=gen_661, dtype=torch.float64) * 0.35
    wd_661 = torch.randn((16, 96), generator=gen_661, dtype=torch.float64) * 0.35
    # Inject explicit antipodal opposite-hemisphere neurons to stress hard sign-compatibility!
    wg_661[:16] = torch.tensor([1.0] + [0.0] * 15, dtype=torch.float64) + 0.02 * torch.randn((16, 16), generator=gen_661, dtype=torch.float64)
    wg_661[16:32] = -torch.tensor([1.0] + [0.0] * 15, dtype=torch.float64) + 0.02 * torch.randn((16, 16), generator=gen_661, dtype=torch.float64)
    a_sig_661 = torch.randn((16, 16), generator=gen_661, dtype=torch.float64)
    sig_661 = a_sig_661.T @ a_sig_661 + 0.5 * torch.eye(16, dtype=torch.float64)
    gd_661 = a_sig_661 @ a_sig_661.T + 0.5 * torch.eye(16, dtype=torch.float64)

    _orig_t_cpu = torch.Tensor.cpu
    _orig_t_tolist = torch.Tensor.tolist
    _trap_hits: List[str] = []

    def _trapped_cpu(self: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        _trap_hits.append("cpu")
        return _orig_t_cpu(self, *a, **kw)

    def _trapped_tolist(self: torch.Tensor) -> Any:
        _trap_hits.append("tolist")
        return _orig_t_tolist(self)

    torch.Tensor.cpu = _trapped_cpu  # type: ignore[method-assign]
    torch.Tensor.tolist = _trapped_tolist  # type: ignore[method-assign]
    try:
        wg_m661, wu_m661, wd_m661, info_m661 = merge_swiglu_neurons_gauge_invariant(
            wg_661, wu_661, wd_661, 48,
            sigma_x=sig_661, g_down=gd_661, r_bound=2.0, ridge=1e-5,
            compute_device="cpu", solver_dtype="fp32", gpu_fast_compile=True,
        )
        # Also test boundary target_ffn = 1, d_ff, and d_ff + 4 under the same zero-.cpu()/.tolist() trap!
        _, _, _, info_m1 = merge_swiglu_neurons_gauge_invariant(
            wg_661, wu_661, wd_661, 1, r_bound=2.0, compute_device="cpu", solver_dtype="fp32", gpu_fast_compile=True
        )
        wg_eq, wu_eq, wd_eq, info_meq = merge_swiglu_neurons_gauge_invariant(
            wg_661, wu_661, wd_661, 96, r_bound=2.0, compute_device="cpu", solver_dtype="fp32", gpu_fast_compile=True
        )
        _, _, _, info_mpad = merge_swiglu_neurons_gauge_invariant(
            wg_661, wu_661, wd_661, 100, r_bound=2.0, compute_device="cpu", solver_dtype="fp32", gpu_fast_compile=True
        )
    finally:
        torch.Tensor.cpu = _orig_t_cpu  # type: ignore[method-assign]
        torch.Tensor.tolist = _orig_t_tolist  # type: ignore[method-assign]

    assert not _trap_hits, f"R661-1a runtime trap caught forbidden CPU ops in gpu_fast_compile: {_trap_hits}"
    assert info_m661["gpu_fast_compile"] is True and info_m661["sign_conflict_merges"] == 0, (
        f"R661-1a sign conflicts in gpu_fast_compile: {info_m661}"
    )
    assert math.isfinite(info_m661["total_merge_cert_bound"]) and math.isfinite(info_m1["total_merge_cert_bound"])
    assert info_meq["total_merge_cert_bound"] == 0.0 and torch.equal(wg_eq, wg_661) and info_mpad["total_merge_cert_bound"] == 0.0
    # Verify exact outward-enclosed Lean certificate holds across 64 unit-ball probe vectors (||x|| <= 2.0)!
    x_probe_661 = torch.randn((64, 16), generator=gen_661, dtype=torch.float64)
    x_probe_661 = x_probe_661 / x_probe_661.norm(dim=1, keepdim=True).clamp(min=1e-12) * 2.0
    y_orig_661 = (silu_exact(x_probe_661 @ wg_661.T) * (x_probe_661 @ wu_661.T)) @ wd_661.T
    y_mrg_661 = (silu_exact(x_probe_661 @ wg_m661.T) * (x_probe_661 @ wu_m661.T)) @ wd_m661.T
    max_act_err_661 = float((y_orig_661 - y_mrg_661).norm(dim=1).max().item())
    assert max_act_err_661 <= info_m661["total_merge_cert_bound"], (
        f"R661-1a Lean SwiGLU merge cert violated: actual={max_act_err_661:.6e} > cert={info_m661['total_merge_cert_bound']:.6e}"
    )

    # R661-1b: End-to-end compile_atg_transport_v70(..., gpu_fast_compile=True) parity & 0 cert violations!
    res_c_gfast = compile_atg_transport_v70(
        t_noisy,
        s_cfg_noisy,
        sketch=sketch_noisy,
        transport_cfg=TransportConfig(
            mode="s2_atg_full",
            optimize_clos_gauge=True,
            clos_gauge_outer_iters=4,
            clos_als_iters=10,
            clos_random_restarts=1,
            gpu_fast_compile=True,
        ),
        solver_dtype="fp32",
        use_megakernel=False,
        dtype=torch.float32,
    )
    assert res_c_gfast.diagnostics["gpu_fast_compile"] is True
    assert res_c_gfast.diagnostics["total_swiglu_sign_conflict_merges"] == 0
    cert_c_gfast = certify_transport_v70(t_noisy, res_c_gfast.student, probe_batches, res_c_gfast.uq, res_c_gfast.lam_width)
    assert cert_c_gfast.all_certificates_valid and cert_c_gfast.total_violations == 0, (
        f"R661-1b gpu_fast_compile Stage 1B cert violations: {cert_c_gfast.total_violations}"
    )
    assert cert_c_gfast.oscillation_certs["logit_rmse"] < rmse_b, (
        f"R661-1b gpu_fast_compile failed to beat s2_pca: {cert_c_gfast.oscillation_certs['logit_rmse']:.4f} vs {rmse_b:.4f}"
    )

    # R661-2: Chunked compute_centered_logit_metric exactness (< 1e-11) & O(n_macros) sketch surrogate parity!
    w_clm_661 = torch.randn((1000, 32), generator=gen_661, dtype=torch.float64) * 0.25
    g_clm_661 = torch.randn((32,), generator=gen_661, dtype=torch.float64) + 1.0
    clm_chunked = compute_centered_logit_metric(w_clm_661, g_clm_661, unit_offset=False, chunk_rows=137)
    clm_full = compute_centered_logit_metric(w_clm_661, g_clm_661, unit_offset=False, chunk_rows=2000)
    clm_diff = float((clm_chunked - clm_full).abs().max().item())
    assert clm_diff < 1e-11, f"R661-2 chunked compute_centered_logit_metric diff={clm_diff:.3e}"
    assert "sketch_device" in sketch_noisy.calibration_metadata and "sketch_matmul_dtype" in sketch_noisy.calibration_metadata
    can_noisy = mb_mod.extract_qwen35_or_38_macroblocks(t_noisy.state_dict(), _get_model_cfg(t_noisy))
    for m_i_chk, m_sk_chk in enumerate(sketch_noisy.macro_sketches):
        sur_ref = compute_data_free_downstream_metric(can_noisy, m_i_chk, ridge=1e-4)
        sur_diff = float((m_sk_chk.g_downstream_surrogate - sur_ref).abs().max().item())
        assert sur_diff < 1e-11, f"R661-2 O(n_macros) surrogate mismatch at macro[{m_i_chk}]: {sur_diff:.3e}"

    # R661-3 & R666-1: Multi-chunk (V=20,000 > 16,384, V*d_T=80,000 > 65,536) tied & untied GPU-native fast-path,
    # non-identity tied projection, tail-chunk tamper rejection, AND live Zero-Unjustified-CPU trap!
    t_v20k_cfg = dc_replace(t4_cfg, vocab_size=20000, hidden_size=4, ffn_size=8, tie_word_embeddings=True)
    t_v20k = mb_mod.QwenHybridTeacher(t_v20k_cfg).double()
    with torch.no_grad():
        t_v20k.final_norm.weight.copy_(torch.tensor([0.7, 1.3, 0.9, 1.5], dtype=torch.float64))
    s_v20k_tied_cfg = dc_replace(
        s4_cfg,
        vocab_size=20000,
        hidden_size=4,
        ffn_size=6,
        use_clos3=False,
        tie_word_embeddings=True,
        absorbed_rms_gains=False,
    )
    # Live runtime trap: FULL compile_atg_transport_v70 with V=20k tied vocab + SwiGLU FFN merge
    # under gpu_fast_compile=True must execute ZERO .tolist() and ZERO Fraction() calls!
    orig_tolist_r666 = torch.Tensor.tolist
    orig_frac_r666 = globals()["Fraction"]
    r666_cpu_calls: List[str] = []

    def _trap_tolist_r666(self_t: torch.Tensor) -> Any:
        r666_cpu_calls.append(f"tolist:{tuple(self_t.shape)}")
        return orig_tolist_r666(self_t)

    def _trap_frac_r666(*f_args: Any, **f_kwargs: Any) -> Any:
        r666_cpu_calls.append("Fraction")
        return orig_frac_r666(*f_args, **f_kwargs)

    torch.Tensor.tolist = _trap_tolist_r666  # type: ignore[method-assign]
    globals()["Fraction"] = _trap_frac_r666
    try:
        res_v20k_tied = compile_atg_transport_v70(
            t_v20k, s_v20k_tied_cfg, transport_cfg=TransportConfig(mode="s2_atg_full", gpu_fast_compile=True),
            oracle_uq=torch.eye(4, dtype=torch.float64), dtype=torch.float64,
        )
    finally:
        torch.Tensor.tolist = orig_tolist_r666  # type: ignore[method-assign]
        globals()["Fraction"] = orig_frac_r666
    assert not r666_cpu_calls, f"R666-1 live trap caught unjustified host ops in V=20k tied+SwiGLU compile: {r666_cpu_calls}"
    assert res_v20k_tied.diagnostics["tied_embedding_resolution"] == "tied_exact_via_final_norm_gain"
    assert res_v20k_tied.student.lm_head.weight.data_ptr() == res_v20k_tied.student.embed_tokens.weight.data_ptr()
    # Static AST audit of GPU-native helper functions (ZERO .cpu(), ZERO .tolist(), ZERO Fraction())
    import ast as _ast666
    import inspect as _inspect666
    import textwrap as _textwrap666

    for _gpu_fn in (
        _clos3_installed_dense_f64,
        _batched_op_norms_tensor_f64,
        _enforce_clos3_post_cast_cap,
        _select_head_frames,
        _validate_retrieval_cert_dict,
        _lm_head_fp_enclosure,
    ):
        _fn_ast = _ast666.parse(_textwrap666.dedent(_inspect666.getsource(_gpu_fn)))
        for _nd in _ast666.walk(_fn_ast):
            if isinstance(_nd, _ast666.Attribute) and _nd.attr in ("cpu", "tolist"):
                raise AssertionError(f"R666-1 AST violation: .{_nd.attr}() found in {_gpu_fn.__name__}")
            if isinstance(_nd, _ast666.Name) and _nd.id == "Fraction":
                raise AssertionError(f"R666-1 AST violation: Fraction found in {_gpu_fn.__name__}")
    # Also verify V=20k exact tied identity (same FFN=8) achieves exact < 1e-12 logit error
    s_v20k_tied_id_cfg = dc_replace(s_v20k_tied_cfg, ffn_size=8)
    res_v20k_tied_id = compile_atg_transport_v70(
        t_v20k, s_v20k_tied_id_cfg, transport_cfg=TransportConfig(mode="weight_only_pca", gpu_fast_compile=True),
        oracle_uq=torch.eye(4, dtype=torch.float64), dtype=torch.float64,
    )
    cert_v20k_tied = certify_transport_v70(
        t_v20k, res_v20k_tied_id.student, [torch.tensor([[0, 16383, 16384, 19999]], dtype=torch.long)],
        res_v20k_tied_id.uq, res_v20k_tied_id.lam_width,
    )
    assert cert_v20k_tied.all_certificates_valid and cert_v20k_tied.oscillation_certs["logit_linf_max"] < 1e-12, (
        f"R661-3 V=20k tied identity fast-path cert err: {cert_v20k_tied.oscillation_certs}"
    )
    # Non-identity V=20k tied (d=4 -> d=2): coordinate slice with distinct gains succeeds,
    # while dense orthogonal mixing of distinct gains MUST fail closed!
    s_v20k_tied_d2_cfg = dc_replace(s_v20k_tied_id_cfg, hidden_size=2, rms_norm_eps=1e-6)
    res_v20k_tied_d2 = compile_atg_transport_v70(
        t_v20k, s_v20k_tied_d2_cfg, transport_cfg=TransportConfig(mode="weight_only_pca", gpu_fast_compile=True),
        oracle_uq=torch.eye(4, dtype=torch.float64)[:, :2], dtype=torch.float64,
    )
    assert res_v20k_tied_d2.diagnostics["tied_embedding_resolution"] == "tied_exact_via_final_norm_gain"
    uq_mix_2 = torch.tensor(
        [[math.sqrt(0.5), 0.0], [math.sqrt(0.5), 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float64
    )
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_v20k, s_v20k_tied_d2_cfg, transport_cfg=TransportConfig(mode="weight_only_pca", gpu_fast_compile=True),
            oracle_uq=uq_mix_2, dtype=torch.float64,
        ),
        "R661-3 V=20k non-identity tied distinct-gain mixing rejection",
    )
    # Untied multi-chunk identity (d=4->4)
    s_v20k_untied_cfg = dc_replace(
        s4_cfg, vocab_size=20000, hidden_size=4, ffn_size=8, use_clos3=False, tie_word_embeddings=False, absorbed_rms_gains=True
    )
    res_v20k_untied = compile_atg_transport_v70(
        t_v20k, s_v20k_untied_cfg, transport_cfg=TransportConfig(mode="weight_only_pca", gpu_fast_compile=True),
        oracle_uq=torch.eye(4, dtype=torch.float64), dtype=torch.float64,
    )
    cert_v20k_untied = certify_transport_v70(
        t_v20k, res_v20k_untied.student, [torch.tensor([[0, 16383, 16384, 19999]], dtype=torch.long)],
        res_v20k_untied.uq, res_v20k_untied.lam_width,
    )
    assert cert_v20k_untied.all_certificates_valid and cert_v20k_untied.oscillation_certs["logit_linf_max"] < 1e-12
    # Tail-chunk (row 19,999 > 16,384) 1-ULP untied tamper MUST fail closed on tied student!
    t_v20k_bad = mb_mod.QwenHybridTeacher(dc_replace(t_v20k_cfg, tie_word_embeddings=False)).double()
    with torch.no_grad():
        t_v20k_bad.load_state_dict(t_v20k.state_dict(), strict=False)
        t_v20k_bad.lm_head.weight.copy_(t_v20k.embed_tokens.weight)
        t_v20k_bad.lm_head.weight[19999, 2] += float(2.0 ** -48)
    _assert_raises(
        ValueError,
        lambda: compile_atg_transport_v70(
            t_v20k_bad, s_v20k_tied_id_cfg, transport_cfg=TransportConfig(mode="weight_only_pca", gpu_fast_compile=True),
            oracle_uq=torch.eye(4, dtype=torch.float64), dtype=torch.float64,
        ),
        "R661-3 V=20k tail-chunk (row 19999) tamper rejection",
    )

    # R666-B1: Exact FP64 covariance PSD check (no FP32 negative eigenvalues on rank-deficient 1024-wide matrices!)
    x_rd_1024 = torch.randn((128, 1024), generator=gen_661, dtype=torch.float32)
    g_rd_1024 = compute_centered_logit_metric(x_rd_1024, chunk_rows=64)
    g_rd_scale = float(g_rd_1024.abs().max().item())
    min_eig_rd = float(torch.linalg.eigvalsh(0.5 * (g_rd_1024 + g_rd_1024.T) / max(g_rd_scale, 1e-30)).min().item())
    assert min_eig_rd >= -1e-12, f"R666-B1 centered logit metric not FP64 PSD: min_eig={min_eig_rd:.3e}"
    assert sketch_noisy.calibration_metadata["sketch_matmul_dtype"] == "torch.float64"
    assert sketch_noisy.calibration_metadata["macro_streaming"] is True
    _cal0_ids = cal_batches[0][0] if isinstance(cal_batches[0], tuple) else cal_batches[0]
    sk_rd_small = collect_s2_sketch(t_noisy, [_cal0_ids[:, :8]])  # n_tok < d_t=128 -> rank-deficient!
    for _cov_t, _cov_nm in (
        (sk_rd_small.sigma_global, "sigma_global"),
        (sk_rd_small.sigma_embed, "sigma_embed"),
        (sk_rd_small.sigma_final, "sigma_final"),
        (sk_rd_small.macro_sketches[0].sigma_in, "macro[0].sigma_in"),
        (sk_rd_small.macro_sketches[0].delta_sketches[0].sigma_h_in, "delta[0].sigma_h_in"),
    ):
        assert _cov_t is not None
        _sc_c = float(_cov_t.abs().max().item())
        _me_c = float(torch.linalg.eigvalsh(0.5 * (_cov_t + _cov_t.T) / max(_sc_c, 1e-30)).min().item())
        assert _me_c >= -1e-12, f"R666-B1 rank-deficient {_cov_nm} min_eig={_me_c:.3e} < -1e-12"

    # R666-B2: Real SKETCH-DRIVEN compile_atg_transport_v70 live trap (ZERO .tolist(), ZERO Fraction()!)
    sk_v20k = collect_s2_sketch(t_v20k, [torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)])
    r666_sk_calls: List[str] = []

    def _trap_tolist_sk(self_t: torch.Tensor) -> Any:
        r666_sk_calls.append(f"tolist:{tuple(self_t.shape)}")
        return orig_tolist_r666(self_t)

    def _trap_frac_sk(*f_args: Any, **f_kwargs: Any) -> Any:
        r666_sk_calls.append("Fraction")
        return orig_frac_r666(*f_args, **f_kwargs)

    torch.Tensor.tolist = _trap_tolist_sk  # type: ignore[method-assign]
    globals()["Fraction"] = _trap_frac_sk
    try:
        res_v20k_sk = compile_atg_transport_v70(
            t_v20k,
            s_v20k_tied_cfg,
            sketch=sk_v20k,
            transport_cfg=TransportConfig(mode="s2_atg_full", gpu_fast_compile=True),
            dtype=torch.float64,
        )
    finally:
        torch.Tensor.tolist = orig_tolist_r666  # type: ignore[method-assign]
        globals()["Fraction"] = orig_frac_r666
    assert not r666_sk_calls, f"R666-B2 real sketch-driven compile caught host ops: {r666_sk_calls}"
    assert res_v20k_sk.student.lm_head.weight is res_v20k_sk.student.embed_tokens.weight
    # Verify _validate_sketch_for_teacher routes EVERY tensor (including hankel_sv!) through _chk (compute_device-first!)
    _vs_ast = _ast666.parse(_textwrap666.dedent(_inspect666.getsource(_validate_sketch_for_teacher)))
    _vf_calls_vs = [
        _nd for _nd in _ast666.walk(_vs_ast)
        if isinstance(_nd, _ast666.Call) and isinstance(_nd.func, _ast666.Name) and _nd.func.id == "_validate_finite"
    ]
    assert len(_vf_calls_vs) == 1, f"R666-B2 expected exactly 1 _validate_finite (inside _chk), found {len(_vf_calls_vs)}"

    # R666-B3a: Exact FP64-vs-FP32 boundary sign-conflict prevention (true FP64 cos = -2.0e-4 MUST NOT merge!)
    d_b3 = 1024
    g_b3 = torch.zeros((4, d_b3), dtype=torch.float64)
    g_b3[0, 0] = 1.0
    g_b3[1, 0] = -2.0e-4
    g_b3[1, 1] = math.sqrt(1.0 - (2.0e-4) ** 2)
    g_b3[2, 0] = 0.99
    g_b3[2, 2] = math.sqrt(1.0 - 0.99 ** 2)
    g_b3[3, 0] = -2.0e-4
    g_b3[3, 1] = 0.99 * math.sqrt(1.0 - (2.0e-4) ** 2)
    g_b3[3, 3] = math.sqrt(max(0.0, 1.0 - g_b3[3, 0] ** 2 - g_b3[3, 1] ** 2))
    q_b3, _ = torch.linalg.qr(torch.randn((d_b3, d_b3), generator=gen_661, dtype=torch.float64))
    g_b3_rot = g_b3 @ q_b3.T
    u_b3 = torch.randn((4, d_b3), generator=gen_661, dtype=torch.float64) * 0.1
    d_b3_m = torch.randn((8, 4), generator=gen_661, dtype=torch.float64) * 0.1
    gm_b3a, _, _, info_b3a = merge_swiglu_neurons_gauge_invariant(
        g_b3_rot, u_b3, d_b3_m, 2, r_bound=1.0, compute_device="cpu", solver_dtype="fp32", gpu_fast_compile=True
    )
    assert info_b3a["sign_conflict_merges"] == 0, f"R666-B3a FP64 boundary sign conflict leaked: {info_b3a}"
    gm_b3a_u = gm_b3a / _safe_vec_norm(gm_b3a, dim=1, keepdim=True).clamp(min=1e-12)
    cos_b3a_0 = gm_b3a_u @ g_b3_rot[0]
    cos_b3a_1 = gm_b3a_u @ g_b3_rot[1]
    assert int(cos_b3a_0.argmax().item()) != int(cos_b3a_1.argmax().item()), "R666-B3a merged -2e-4 pair together!"

    # R666-B3b: 4-angle hemisphere test [0, 80, 110, 190 deg] -> 2 MUST find conflict-free {0,80}+{110,190}!
    ang_deg = [0.0, 80.0, 110.0, 190.0]
    g_4a = torch.tensor(
        [[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in ang_deg], dtype=torch.float64
    )
    u_4a = torch.ones((4, 2), dtype=torch.float64) * 0.5
    d_4a = torch.ones((2, 4), dtype=torch.float64) * 0.5
    gm_4a, um_4a, dm_4a, info_4a = merge_swiglu_neurons_gauge_invariant(
        g_4a, u_4a, d_4a, 2, r_bound=1.0, compute_device="cpu", solver_dtype="fp32", gpu_fast_compile=True
    )
    assert info_4a["sign_conflict_merges"] == 0, f"R666-B3b [0,80,110,190]->2 forced conflict: {info_4a}"
    assert math.isfinite(info_4a["total_merge_cert_bound"])

    # R666-B3c: 1-round zero-gate collapse (64 zero-gate + 4 active -> 5) -> 0 conflicts, 0.0 cert!
    g_zg = torch.zeros((68, 8), dtype=torch.float64)
    g_zg[:4] = torch.eye(4, 8, dtype=torch.float64)
    u_zg = torch.randn((68, 8), generator=gen_661, dtype=torch.float64) * 0.2
    d_zg = torch.randn((8, 68), generator=gen_661, dtype=torch.float64) * 0.2
    _, _, _, info_zg = merge_swiglu_neurons_gauge_invariant(
        g_zg, u_zg, d_zg, 5, r_bound=1.0, compute_device="cpu", solver_dtype="fp32", gpu_fast_compile=True
    )
    assert (
        info_zg["sign_conflict_merges"] == 0
        and info_zg["n_merged_clusters"] == 1
        and info_zg["max_cluster_size"] == 64
        and info_zg["total_merge_cert_bound"] < 1e-12
    ), f"R666-B3c zero-gate collapse unexpected info: {info_zg}"

    # R666-B3d: Extreme-scale 10^+-200 outward-enclosed cert stays finite & bounds actual error!
    g_ex = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.999, 0.0447101778, 0.0, 0.0]], dtype=torch.float64)
    u_ex = torch.tensor([[1e-200, 0.0, 0.0, 0.0], [1e-200, 1e-201, 0.0, 0.0]], dtype=torch.float64)
    d_ex = torch.tensor([[1e200, 1e200], [0.0, 1e199]], dtype=torch.float64)
    gm_ex, um_ex, dm_ex, info_ex = merge_swiglu_neurons_gauge_invariant(
        g_ex, u_ex, d_ex, 1, r_bound=1.0, compute_device="cpu", solver_dtype="fp64", gpu_fast_compile=True
    )
    assert info_ex["sign_conflict_merges"] == 0
    assert math.isfinite(info_ex["total_merge_cert_bound"]) and 0.0 < info_ex["total_merge_cert_bound"] < 1e2, (
        f"R666-B3d extreme 10^+-200 cert failed: {info_ex}"
    )

    # R666-B4: Macro-block streaming vs legacy forward_with_traces parity (< 1e-12) + VRAM budget offload!
    sk_stream = collect_s2_sketch(t_noisy, cal_batches[:2])
    sk_offload = collect_s2_sketch(t_noisy, cal_batches[:2], max_sketch_vram_mb=0.0)
    t_noisy._disable_macro_streaming = True  # type: ignore[attr-defined]
    try:
        sk_legacy = collect_s2_sketch(t_noisy, cal_batches[:2])
    finally:
        delattr(t_noisy, "_disable_macro_streaming")
    assert sk_stream.calibration_metadata["macro_streaming"] is True
    assert sk_legacy.calibration_metadata["macro_streaming"] is False
    assert sk_offload.calibration_metadata["sketch_storage_device"] == "cpu"
    for sk_cmp, tag_cmp in ((sk_stream, "stream"), (sk_offload, "offload")):
        assert float((sk_cmp.sigma_global - sk_legacy.sigma_global).abs().max().item()) < 1e-12, f"R666-B4 {tag_cmp} sigma_global"
        assert float((sk_cmp.sigma_embed - sk_legacy.sigma_embed).abs().max().item()) < 1e-12, f"R666-B4 {tag_cmp} sigma_embed"
        assert float((sk_cmp.sigma_final - sk_legacy.sigma_final).abs().max().item()) < 1e-12, f"R666-B4 {tag_cmp} sigma_final"
        assert float((sk_cmp.g_logit_metric - sk_legacy.g_logit_metric).abs().max().item()) < 1e-12, f"R666-B4 {tag_cmp} g_logit"
        for m_i_b4 in range(len(sk_legacy.macro_sketches)):
            ms_c, ms_l = sk_cmp.macro_sketches[m_i_b4], sk_legacy.macro_sketches[m_i_b4]
            assert float((ms_c.g_downstream - ms_l.g_downstream).abs().max().item()) < 1e-12
            assert float((ms_c.hankel_sv - ms_l.hankel_sv).abs().max().item()) < 1e-12
            assert float((ms_c.delta_sketches[0].g_k - ms_l.delta_sketches[0].g_k).abs().max().item()) < 1e-12
            assert float((ms_c.delta_sketches[0].g_v - ms_l.delta_sketches[0].g_v).abs().max().item()) < 1e-12
            assert abs(ms_c.delta_sketches[0].decay_mean - ms_l.delta_sketches[0].decay_mean) < 1e-12

    # R666-B4b: Macro streaming MUST snapshot input_ids & doc_ids on ingress (immune to reused in-place iterator buffers!)
    def _reused_buf_iter(src_batches: Sequence[Any]) -> Iterable[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        b0 = src_batches[0]
        i0, d0 = b0 if isinstance(b0, tuple) else (b0, None)
        buf_i = torch.empty_like(i0)
        buf_d = None if d0 is None else torch.empty_like(d0)
        for item in src_batches:
            ii, dd = item if isinstance(item, tuple) else (item, None)
            buf_i.copy_(ii)
            if buf_d is not None and dd is not None:
                buf_d.copy_(dd)
                yield (buf_i, buf_d)
            else:
                yield (buf_i, None)

    sk_reused_stream = collect_s2_sketch(t_noisy, _reused_buf_iter(cal_batches[:2]))
    assert sk_reused_stream.calibration_metadata["macro_streaming"] is True
    assert float((sk_reused_stream.sigma_embed - sk_legacy.sigma_embed).abs().max().item()) < 1e-12, (
        "R666-B4b macro streaming aliased reused in-place input_ids buffer!"
    )
    assert float((sk_reused_stream.sigma_global - sk_legacy.sigma_global).abs().max().item()) < 1e-12, (
        "R666-B4b macro streaming aliased reused in-place doc_ids/input_ids buffer!"
    )
    sk_dup_last = collect_s2_sketch(t_noisy, [cal_batches[1], cal_batches[1]])
    assert float((sk_reused_stream.sigma_embed - sk_dup_last.sigma_embed).abs().max().item()) > 1e-6, (
        "R666-B4b reused buffer test is vacuous (batch 0 and batch 1 produced identical sigma_embed)"
    )

    return {
        "stage1a_dense_max_logit_err": cert_dense.oscillation_certs["logit_linf_max"],
        "stage1a_exact_max_logit_err": cert_exact.oscillation_certs["logit_linf_max"],
        "stage1a_exact_kl": cert_exact.oscillation_certs["kl_T_to_S_max"],
        "a_weight_only_rmse": rmse_a,
        "b_s2_pca_rmse": rmse_b,
        "c0_s2_atg_nogauge_rmse": rmse_c0,
        "c_s2_atg_full_rmse": rmse_c,
        "c_s2_atg_full_fp32_rmse": rmse_c_fp32,
        "c_s2_atg_full_fp32_fallbacks": res_c_fp32.diagnostics["fp64_fallback_count"],
        "a_weight_only_kl": kl_a,
        "b_s2_pca_kl": kl_b,
        "c0_s2_atg_nogauge_kl": kl_c0,
        "c_s2_atg_full_kl": kl_c,
        "c_top1_agreement": cert_c.top1_agreement,
        "stage1c_paged_secant_eps_r": cert_sec.eps_r_max,
        "total_cert_violations": (
            cert_dense.total_violations
            + cert_exact.total_violations
            + cert_sub.total_violations
            + cert_a.total_violations
            + cert_b.total_violations
            + cert_c0.total_violations
            + cert_c.total_violations
            + cert_c_fp32.total_violations
            + cert_c_gfast.total_violations
            + cert_sec.total_violations
            + cert_b2.total_violations
            + cert_b4_ok.total_violations
            + cert_v20k_tied.total_violations
            + cert_v20k_untied.total_violations
        ),
    }


def run_self_test(*, stage0_only: bool = False) -> None:
    """Execute Stage 0 (FP64 algebraic witnesses & regressions) and Stage 1 (128 -> 64 compilation)."""
    s0 = _run_stage0_witnesses()
    print(
        f"[PASS] Stage 0 FP64 algebraic witnesses, lower bounds & B1-B13 regressions: "
        f"rmsNorm_err={s0['rmsNorm_branch_err']:.2e}, "
        f"clos3_cr_err={s0['clos3_cross_ratio_err']:.2e}, "
        f"clos3_sep(PCA={s0['clos3_sep_pca_op']:.6f} vs Q*={s0['clos3_sep_gauge_op']:.2e}), "
        f"delta_post={s0['delta_post_read_err']:.2e}, "
        f"conj3_silu={s0['conj3_silu_conv_err']:.2e}, "
        f"anchor_cov={s0['anchor_cov_inv_err']:.2e}, "
        f"vit_relay={s0['vit_axial_relay_err']:.2e}"
    )
    if stage0_only:
        return

    s1 = _run_stage1_planted_compilation()
    print(
        f"[PASS] Stage 1A exact 128->64 controls: "
        f"dense_max_logit_err={s1['stage1a_dense_max_logit_err']:.2e}, "
        f"clos3_max_logit_err={s1['stage1a_exact_max_logit_err']:.2e}, "
        f"max_kl={s1['stage1a_exact_kl']:.2e}"
    )
    print(
        f"[PASS] Stage 1B controlled separation (equalized ALS, paired gauge ablation): "
        f"RMSE (a) weight_only={s1['a_weight_only_rmse']:.4f} > "
        f"(b) s2_pca={s1['b_s2_pca_rmse']:.4f} > "
        f"(c0) s2_atg_nogauge={s1['c0_s2_atg_nogauge_rmse']:.4f} > "
        f"(c1) s2_atg_full={s1['c_s2_atg_full_rmse']:.4f} "
        f"(fp32={s1['c_s2_atg_full_fp32_rmse']:.4f}, fp64_fb={s1['c_s2_atg_full_fp32_fallbacks']}) | "
        f"KL (a)={s1['a_weight_only_kl']:.4f} > (b)={s1['b_s2_pca_kl']:.4f} > "
        f"(c0)={s1['c0_s2_atg_nogauge_kl']:.4f} > (c1)={s1['c_s2_atg_full_kl']:.4f} | "
        f"top1(c1)={s1['c_top1_agreement']:.3f} | "
        f"paged_secant_eps_r={s1['stage1c_paged_secant_eps_r']:.4f} | "
        f"cert_violations={s1['total_cert_violations']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.0 ATG Weight-Transport Compiler")
    parser.add_argument("--self-test", action="store_true", help="Run Stage 0 + Stage 1 verification")
    parser.add_argument("--stage0-only", action="store_true", help="Run Stage 0 FP64 witnesses only")
    args = parser.parse_args()
    if args.self_test or args.stage0_only:
        run_self_test(stage0_only=args.stage0_only)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
