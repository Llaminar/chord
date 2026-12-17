# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 Iterative Multi-Hop Semantic Reasoning & End-to-End Output-Logit / Top-1 Certificates.

Cleanly composable with `ChordV67`, `ChordV66`, `SemanticEvidenceHeadV67`,
`Adaptive3TierVisualMemory`, and `semantic_paged_train_v67.py` (with zero changes to
existing `SemanticEvidenceHeadV67` weights), with explicit IEEE-754 floating-point
Higham rounding enclosures across FP64, FP32, FP16, and BF16:

  1. `IterativeMultiHopSemanticModule(nn.Module)`:
     - Wraps ANY `SemanticEvidenceHeadV67` / `SemanticEvidenceHeadV66` without mutating any
       existing head parameter or buffer to perform `1 .. max_hops` iterative semantic queries
       over the SAME evidence memory `(k_mem, v_mem)`:
         * Hop 1: `h_q^(1) = h`, `q^(1) = L2Norm(W_q h_q^(1))`, retrieve `r^(1)`.
         * Hop `s -> s+1`: `h_q^(s+1) = base + hop_out(act(hop_in([base, r^(s)])))`
           (where `base = h_q^(s)` when `anchored_query_state=False` and `base = h_q^(1)`
           when `anchored_query_state=True`), with zero-initialized `hop_out` so Step 0
           recovers BIT-EXACT single-hop behavior across FP16/BF16/FP32/FP64 inputs.
         * Note: `self.semantic_head` is registered as a child `nn.Module`; use
           `hop_parameters()` (or freeze `semantic_head`) if training only the hop refiner.
           Step-0 nonzero gradient on `hop_out` holds whenever the downstream fusion/readout
           Jacobian is non-degenerate (note a freshly zero-initialized `fusion_out` has zero
           terminal Jacobian until `fusion_out` becomes nonzero or `retrieve_multihop` is
           supervised directly).
         * Adaptive early stopping (`halt_tol`): adjacent-hop convergence stopping
           (`||r^(s) - r^(s-1)||_2 <= halt_tol`, or true stateful fixed-point stopping when
           `require_state_convergence=True`), retaining per-row frozen weights & certificates
           at the exact hop each query halted.
     - **Certified Multi-Hop Error Propagation — Global Closed-Form & ATG Query-Ball Propagation:**
         * `compute_multihop_error_cert(...)`: exact FP64 spectral-norm closed-form certificate
           with per-hop numerical rounding budgets and proven reverse-triangle / global query
           normalization floor validation.
         * `certify_query_ball_retrieval_head(...)` & `retrieve_multihop_ball_certified(...)`:
           propagates Hop `s+1`'s exact query-ball radius `rho_q` directly into page score
           radii `Delta_c = tau * (||q_tilde||_2 * R_c + rho_q * R_K)` with consistent
           `-tau * rho_q * R_K` `Z_lb` shift AND explicit scaled numerator-denominator
           floating-point identity residual `||A_hat - Z_hat * Y_hat||_2` (eliminating
           both exponential `(2 * tau * M_v * R_K)^H` blowup and FP64 saturation erasure!).
         * `compute_local_softmax_jacobian(...)`: exact FP64 diagnostic local softmax covariance
           Jacobian `J_y(q) = tau * Cov_{p(q)}(v, k)` (including rail-only memory).
     - `sample_two_hop_chain_batch(...)`: split-subspace (`S_1 perp S_2`) orthogonal 2-hop
       associative chain generator (`query in S_1 -> key1 in S_1 -> val1=key2 in S_2 -> answer`),
       with fresh default entropy and strict separation of diagnostic metadata from model inputs.

  2. `OutputLogitCertifier`:
     - Explicitly targets either actual `ChordV67.read` / `ChordV66.read` model-dtype execution
       (`target_mode="model"`, default — enclosing FP32/FP16/BF16/FP64 casts, matmuls, residual
       addition, LM head, and `DeepTerminalCopyReadoutV66` `scatter_add` bonus!) OR pure FP64
       surrogate evaluation (`target_mode="fp64"`).
     - Enforces `activation="silu"` on `SemanticEvidenceHeadV66`/`V67` (matching line 4467 of
       `models_chord_v66.py`), uses posteriori-certified FP64 SVD spectral norm upper bounds,
       Higham `gamma_k * |A| @ |B|` matrix-product enclosures on pulled-back `U_head = W_head @ W_out`
       and centered pullbacks, exact analytical local activation interval slopes `[s_min, s_max]`,
       and content-verified cache invalidation (catching `.data`, `.half()`, module replacement,
       and `torch.inference_mode()` parameters).
     - `retrieve_until_top1_certified(...)` & `retrieve_until_top1_certified_from_state(...)`:
       genuine lazy greedy tile-by-tile driver over bound `Adaptive3TierVisualMemory` indices
       (zero-order or certified low-rank rank-`r`), stopping as soon as `top1_cert_exact` fires
       (with full numerical roundoff budgets and canonical dense fallback).
"""
from __future__ import annotations

import argparse
import copy
import decimal
import hashlib
import inspect
import json
import math
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = REPO_ROOT / "benchmarks" / "v6_6_colab"
V67_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V65_DIR, V66_DIR, V67_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v66 as v66  # noqa: E402
import models_chord_v67 as m67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402


# ---------------- 1. IEEE-754 Higham Rounding, Activation Slopes & Log-Domain Utilities ----------------

_EPS64: float = 2.0 ** -53          # IEEE-754 binary64 unit roundoff u = 1.1102230246251565e-16
_TINY64: float = 2.0 ** -1022       # binary64 minimum positive normal (~2.225e-308)

# Conservative upper bounds on sup_{x in R} |f'(x)|:
#   - F.silu: exact sup |silu'(x)| = 1.0998393201288668 < 1.10  (SemanticEvidenceHeadV66.forward:4467)
#   - F.relu: exact sup |relu'(x)| = 1.0
#   - F.gelu: exact sup |gelu'(x)| = 1.1289041451851549 (tanh approx: 1.1289930687) < 1.13
ACTIVATION_LIPSCHITZ: dict[str, float] = {
    "silu": 1.10,
    "relu": 1.0,
    "gelu": 1.13,
}

# Exact unique positive roots of sigma''(x) = 0 in FP64:
_SILU_CRIT_X = 2.3993572805154675
_SILU_DERIV_POS_CRIT = 1.0998393201288668
_SILU_DERIV_NEG_CRIT = -0.09983932012886691
_GELU_CRIT_X = math.sqrt(2.0)
_GELU_DERIV_POS_CRIT = 1.1289041451851549
_GELU_DERIV_NEG_CRIT = -0.12890414518515478
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _unit_roundoff(dtype: torch.dtype) -> tuple[float, float]:
    """Return `(u, tiny)` = IEEE unit roundoff `eps / 2` and positive normal threshold for `dtype`."""
    if dtype == torch.float64:
        return _EPS64, _TINY64
    if dtype == torch.float32:
        return 2.0 ** -24, 2.0 ** -126
    if dtype == torch.float16:
        return 2.0 ** -11, 2.0 ** -14
    if dtype == torch.bfloat16:
        return 2.0 ** -8, 2.0 ** -126
    finfo = torch.finfo(dtype)
    return float(finfo.eps) * 0.5, float(finfo.tiny)


def _dtype_max_finite(dtype: torch.dtype) -> float:
    """Return largest finite representable magnitude for floating-point `dtype`."""
    if dtype == torch.float64:
        return 1.7976931348623157e308
    if dtype == torch.float32:
        return 3.4028234663852886e38
    if dtype == torch.float16:
        return 65504.0
    if dtype == torch.bfloat16:
        return 3.3895313892515355e38
    return float(torch.finfo(dtype).max)


def _gamma(n: int, u: float = _EPS64) -> float:
    """Unconditional exact Higham bound `(1 + u)^n - 1` strictly outward-rounded (fixes A3 + R3-B13!)."""
    if isinstance(n, bool):
        raise ValueError("n must be an integer, not bool")
    ni = max(1, int(n))
    uf = _validate_nonneg_float(u, "u")
    if uf <= 0.0:
        return 0.0
    # Outward-round log1p(u) AND the product n * log1p(u) BEFORE expm1 so exp amplification never underestimates!
    lp = math.log1p(uf)
    lp_up = math.nextafter(lp * (1.0 + 4.0 * _EPS64), float("inf"))
    log_val_up = math.nextafter((float(ni) * lp_up) * (1.0 + 4.0 * _EPS64), float("inf"))
    if log_val_up > 709.0:
        return float("inf")
    val = math.expm1(log_val_up)
    if not math.isfinite(val):
        return float("inf")
    return math.nextafter(val * (1.0 + 8.0 * _EPS64), float("inf"))


def _safe_mul_nonneg_tensors(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Outward-rounded elementwise product of nonnegative tensors with exact `0 * inf = 0` AND subnormal protection (A3 + R5-B6!)."""
    prod = a * b
    zero_mask = (a == 0.0) | (b == 0.0)
    sub_or_zero = (~zero_mask) & (prod < 1e-290)
    if bool(sub_or_zero.any().item()):
        inf_t = torch.full_like(prod, float("inf"))
        prod_floor = torch.where(prod == 0.0, torch.full_like(prod, math.nextafter(0.0, 1.0)), prod)
        prod_up = torch.nextafter(torch.nextafter(prod_floor, inf_t), inf_t)
        prod = torch.where(sub_or_zero, prod_up, prod)
    return torch.where(zero_mask, torch.zeros_like(prod), prod)


def _safe_matvec_nonneg(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Matrix-vector product of nonnegative FP64 tensors with exact `0 * inf = 0` semantics (A3!)."""
    if bool(torch.isfinite(mat).all().item()) and bool(torch.isfinite(vec).all().item()):
        return mat @ vec
    inf_v = ~torch.isfinite(vec)
    fin_v = torch.where(inf_v, torch.zeros_like(vec), vec)
    if bool(torch.isfinite(mat).all().item()):
        out_fin = mat @ fin_v
        hits_inf = (mat[:, inf_v] > 0.0).any(dim=-1)
        return torch.where(hits_inf, torch.full_like(out_fin, float("inf")), out_fin)
    # General fallback when mat also has nonfinite entries
    return _safe_mul_nonneg_tensors(mat, vec.unsqueeze(0)).sum(dim=-1)


def _up(x: float) -> float:
    """Conservatively nudge a finite positive float upward by 2 ULPs (outward safety)."""
    if (not math.isfinite(x)) or x <= 0.0:
        return x
    return math.nextafter(math.nextafter(x, float("inf")), float("inf"))


def _safe_vec_norm_fp64(
    x: torch.Tensor,
    dim: int | tuple[int, ...] | None = -1,
    keepdim: bool = False,
    *,
    upper: bool = False,
) -> torch.Tensor:
    """Prescaled FP64 Euclidean norm immune to BOTH `1e-170` underflow AND `1e+170` overflow (Part6-B2/B3 + R4-B9!).

    When `upper=True`, applies exact outward rounding (Higham relative factor + two IEEE-754
    `nextafter(..., +inf)` steps on every finite positive result) so even subnormal norms like
    `||(2^-1074, 2^-1074)||_2 = sqrt(2) * 2^-1074` are guaranteed `>= exact ||x||_2` (fixes R4-B9!).
    """
    x64 = x.detach().to(dtype=torch.float64)
    if x64.numel() == 0:
        return torch.linalg.vector_norm(x64, ord=2, dim=dim, keepdim=keepdim)
    if dim is None:
        m = x64.abs().amax()
        m_f = float(m.item())
        if m_f == 0.0:
            return torch.zeros((), device=x64.device, dtype=torch.float64)
        if not math.isfinite(m_f):
            return m
        xs = x64 / m
        n_s = torch.sqrt((xs * xs).sum())
        if upper:
            if int((x64 != 0.0).sum().item()) == 1:
                return m
            n_s = n_s * (1.0 + _gamma(int(x64.numel()) + 8, _EPS64))
            val = float((n_s * m).item())
            return torch.tensor(_up(val), device=x64.device, dtype=torch.float64)
        return n_s * m
    if isinstance(dim, tuple):
        d_red = 1
        for ax in dim:
            d_red *= int(x64.shape[ax])
    else:
        d_red = int(x64.shape[dim])
    m = x64.abs().amax(dim=dim, keepdim=True)
    fin_pos = (m > 0.0) & torch.isfinite(m)
    safe_m = torch.where(fin_pos, m, torch.ones_like(m))
    xs = x64 / safe_m
    sq = (xs * xs).sum(dim=dim, keepdim=True)
    n_s = torch.sqrt(torch.where(fin_pos, sq, torch.zeros_like(sq)))
    if upper:
        single_nz = (x64 != 0.0).sum(dim=dim, keepdim=True) == 1
        n_s = n_s * (1.0 + _gamma(d_red + 8, _EPS64))
        prod = n_s * m
        inf_t = torch.full_like(prod, float("inf"))
        prod_up = torch.nextafter(torch.nextafter(prod, inf_t), inf_t)
        prod_eff = torch.where(single_nz, m, prod_up)
        res = torch.where(m == 0.0, torch.zeros_like(prod), torch.where(torch.isfinite(m), prod_eff, m))
    else:
        res = torch.where(m == 0.0, torch.zeros_like(n_s), torch.where(torch.isfinite(m), n_s * m, m))
    if not keepdim:
        res = res.squeeze(dim)
    return res


def _safe_norm_scalar_fp64(x: torch.Tensor, *, upper: bool = False) -> float:
    """Prescaled scalar FP64 Euclidean norm of the entire tensor (zero underflow/overflow; optional outward rounding!)."""
    if x.numel() == 0:
        return 0.0
    return float(_safe_vec_norm_fp64(x, dim=None, upper=upper).item())


def _log_prod_up(factors: Sequence[float]) -> float:
    """Outward-rounded log of a product of nonnegative floats (`0 -> -inf`, `inf -> +inf`; fixes R4-B10!)."""
    acc = 0.0
    for f in factors:
        if math.isnan(f) or f < 0.0:
            return float("inf")
        if f == 0.0:
            return -math.inf
        if math.isinf(f):
            return float("inf")
        lf = math.log(f)
        acc = acc + lf
        acc = acc + 4.0 * _EPS64 * (abs(acc) + abs(lf) + 1.0)
    return acc


def _logaddexp_up(la: float, lb: float) -> float:
    """Outward-rounded `log(exp(la) + exp(lb))` without overflow or underflow (fixes R4-B10!)."""
    if math.isnan(la) or math.isnan(lb):
        return float("inf")
    if (math.isinf(la) and la > 0.0) or (math.isinf(lb) and lb > 0.0):
        return float("inf")
    if la == -math.inf:
        return lb
    if lb == -math.inf:
        return la
    hi = la if la >= lb else lb
    lo = lb if la >= lb else la
    diff = lo - hi  # <= 0
    if diff < -55.0:
        return hi + 8.0 * _EPS64 * (abs(hi) + 1.0)
    out = hi + math.log1p(math.exp(diff))
    return out + 8.0 * _EPS64 * (abs(out) + abs(hi) + 1.0)


def _exp_from_log_up(log_v: float) -> float:
    """Outward-rounded `exp(log_v)` that NEVER underflows or rounds down in normal OR subnormal range (fixes R3-B10 + R4-B10!)."""
    if log_v == -math.inf:
        return 0.0
    if math.isnan(log_v) or math.isinf(log_v) or log_v > 709.0:
        return float("inf")
    if log_v < -745.0:
        return math.nextafter(0.0, 1.0)
    raw = math.exp(log_v)
    if log_v < -708.0:
        return _up(max(math.nextafter(0.0, 1.0), raw))
    return _up(raw * (1.0 + 4.0 * _EPS64))


def _require_bool(val: Any, name: str) -> bool:
    """Strictly require an actual Python `bool` (rejects strings like `'False'` or ints; fixes R3-B14!)."""
    if type(val) is not bool:
        raise ValueError(f"{name} must be an actual Python bool, got {val!r} ({type(val).__name__})")
    return val


def _validate_nonneg_float(val: Any, name: str, *, allow_inf: bool = False) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be numeric, not bool")
    if isinstance(val, torch.Tensor):
        if val.dtype == torch.bool:
            raise ValueError(f"{name} must be numeric, not a boolean tensor")
        if val.numel() != 1:
            raise ValueError(f"{name} must be scalar, got tensor of shape {tuple(val.shape)}")
        val = val.detach().double().item()
    f = float(val)
    if math.isnan(f) or f < 0.0:
        raise ValueError(f"{name} must be non-negative and non-NaN, got {val!r}")
    if (not allow_inf) and math.isinf(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _validate_pos_float(val: Any, name: str) -> float:
    f = _validate_nonneg_float(val, name, allow_inf=False)
    if f <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val!r}")
    return f


def _hypot_up(vals: Sequence[float]) -> float:
    """Overflow- and underflow-free Euclidean norm upper bound `||vals||_2` (solves B13!)."""
    if not vals:
        return 0.0
    if any(math.isinf(v) for v in vals):
        return float("inf")
    h = math.hypot(*vals)
    if h == 0.0:
        return 0.0
    return _up(h * (1.0 + 4.0 * _EPS64))


def _mul_nonneg_safe(a: float, b: float) -> float:
    """Outward-rounded non-negative product with exact `0.0 * inf = 0.0` AND subnormal protection (fixes R3-B10 + R5-B6!)."""
    if a == 0.0 or b == 0.0:
        return 0.0
    if math.isinf(a) or math.isinf(b):
        return float("inf")
    prod = a * b
    if prod == 0.0:
        return math.nextafter(0.0, 1.0)
    if prod < 1e-290:
        return _up(prod)
    return prod


def _tensor_mul_nonneg_scalar(t: torch.Tensor, s: float) -> torch.Tensor:
    if s == 0.0:
        return torch.zeros_like(t)
    if math.isinf(s):
        return torch.where(t == 0.0, torch.zeros_like(t), torch.full_like(t, float("inf")))
    prod = t * s
    sub_or_zero = (t > 0.0) & (prod < 1e-290)
    if bool(sub_or_zero.any().item()):
        inf_t = torch.full_like(prod, float("inf"))
        prod_floor = torch.where(prod == 0.0, torch.full_like(prod, math.nextafter(0.0, 1.0)), prod)
        prod_up = torch.nextafter(torch.nextafter(prod_floor, inf_t), inf_t)
        prod = torch.where(sub_or_zero, prod_up, prod)
    return prod


def _scale_norms_by_log_factor(norms: torch.Tensor, log_factor: float) -> torch.Tensor:
    """Outward-rounded `norms * exp(log_factor)` immune to intermediate underflow before `R_head` amplification (fixes R3-B10!)."""
    if log_factor == -math.inf:
        return torch.zeros_like(norms)
    if math.isinf(log_factor):
        return torch.where(norms == 0.0, torch.zeros_like(norms), torch.full_like(norms, float("inf")))
    if -650.0 <= log_factor <= 650.0:
        sf = math.nextafter(math.exp(log_factor) * (1.0 + 8.0 * _EPS64), float("inf"))
        out = norms * sf
        # Check if any positive norm still underflowed/subnormal/overflowed when combined with sf
        nz = norms > 0.0
        bad = nz & ((out < 1e-290) | (~torch.isfinite(out)))
        if not bool(bad.any().item()):
            return out
    # General log-space path (exact & outward-rounded across entire normal + subnormal range!)
    nz = norms > 0.0
    safe_n = torch.where(nz, norms, torch.ones_like(norms))
    log_res = torch.log(safe_n) + log_factor
    log_res_up = log_res + 8.0 * _EPS64 * (log_res.abs() + 1.0)
    exp_raw = torch.exp(log_res_up.clamp(-745.0, 709.0)).clamp_min(math.nextafter(0.0, 1.0)) * (1.0 + 8.0 * _EPS64)
    inf_t = torch.full_like(norms, float("inf"))
    exp_up = torch.nextafter(torch.nextafter(exp_raw, inf_t), inf_t)
    out = torch.where(
        ~nz,
        torch.zeros_like(norms),
        torch.where(
            log_res_up > 709.0,
            inf_t,
            torch.where(
                log_res_up < -745.0,
                torch.full_like(norms, math.nextafter(0.0, 1.0)),
                exp_up,
            ),
        ),
    )
    return out


def get_activation_fn(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    key = str(name).strip().lower()
    if key == "silu":
        return F.silu
    if key == "relu":
        return F.relu
    if key == "gelu":
        return F.gelu
    raise ValueError(f"Unsupported activation {name!r}; expected one of {tuple(ACTIVATION_LIPSCHITZ.keys())}")


def get_activation_lipschitz(name: str) -> float:
    key = str(name).strip().lower()
    if key not in ACTIVATION_LIPSCHITZ:
        raise ValueError(f"Unsupported activation {name!r}; expected one of {tuple(ACTIVATION_LIPSCHITZ.keys())}")
    return float(ACTIVATION_LIPSCHITZ[key])


def _silu_deriv_fp64(x: torch.Tensor) -> torch.Tensor:
    """Exact FP64 `silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))` safe on `[-inf, +inf]`."""
    # Evaluate cleanly down to |x| <= 700 (exp(-700) ~ 1e-304 normal in FP64; exact 0 / 1 beyond +-745)
    xc = x.clamp(-700.0, 700.0)
    s = torch.sigmoid(xc)
    # Avoid catastrophic cancellation in `1 - sigmoid(x)` for large positive x via `sigmoid(-x)`
    one_m_s = torch.sigmoid(-xc)
    g = s * (1.0 + xc * one_m_s)
    g = torch.where(x <= -700.0, torch.zeros_like(g), g)
    g = torch.where(x >= 700.0, torch.ones_like(g), g)
    return g


def _gelu_deriv_fp64(x: torch.Tensor) -> torch.Tensor:
    """Exact FP64 `gelu'(x) = Phi(x) + x * phi(x)` safe on `[-inf, +inf]`."""
    xc = x.clamp(-40.0, 40.0)
    phi = torch.exp(-0.5 * xc * xc) * _INV_SQRT2PI
    cdf = 0.5 * (1.0 + torch.erf(xc * _INV_SQRT2))
    g = cdf + xc * phi
    g = torch.where(x <= -40.0, torch.zeros_like(g), g)
    g = torch.where(x >= 40.0, torch.ones_like(g), g)
    return g


def activation_interval_slopes_fp64(
    a_center: torch.Tensor,
    rho: torch.Tensor,
    activation: str,
    *,
    outward_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical FP64 slope enclosure `[s_min, s_max]` over `[a_center - rho, a_center + rho]`.

    Returns `(s_min, s_max, m_slope, rad_slope, L_slope)` where for EVERY `a in [a_center - rho, a_center + rho]`:
      - `(sigma(a) - sigma(a_center)) = s * (a - a_center)` for some `s in [s_min, s_max]`,
      - `s = m_slope + eta` with `|eta| <= rad_slope`, and `|s| <= L_slope <= act_lip`.
    """
    pad_user = _validate_nonneg_float(outward_eps, "outward_eps")
    act = str(activation).strip().lower()
    act_lip = get_activation_lipschitz(act)
    ac = a_center.double()
    rh = rho.double().clamp_min(0.0)
    lo = ac - rh
    hi = ac + rh
    is_pos_rad = rh > 0.0

    if act == "relu":
        s_min = torch.where(lo >= 0.0, torch.ones_like(ac), torch.zeros_like(ac))
        s_max = torch.where(hi <= 0.0, torch.zeros_like(ac), torch.ones_like(ac))
        at_zero_pt = (~is_pos_rad) & (ac == 0.0)
        s_min = torch.where(at_zero_pt, torch.zeros_like(s_min), s_min)
        s_max = torch.where(at_zero_pt, torch.ones_like(s_max), s_max)
        m_slope = 0.5 * (s_min + s_max)
        rad_slope = 0.5 * (s_max - s_min)
        l_slope = torch.maximum(s_min.abs(), s_max.abs())
        return s_min, s_max, m_slope, rad_slope, l_slope

    if act == "silu":
        g_lo = _silu_deriv_fp64(lo)
        g_hi = _silu_deriv_fp64(hi)
        crit_x, g_pos_c, g_neg_c = _SILU_CRIT_X, _SILU_DERIV_POS_CRIT, _SILU_DERIV_NEG_CRIT
    elif act == "gelu":
        g_lo = _gelu_deriv_fp64(lo)
        g_hi = _gelu_deriv_fp64(hi)
        crit_x, g_pos_c, g_neg_c = _GELU_CRIT_X, _GELU_DERIV_POS_CRIT, _GELU_DERIV_NEG_CRIT
    else:
        raise ValueError(f"Unsupported activation {activation!r}")

    s_min = torch.minimum(g_lo, g_hi)
    s_max = torch.maximum(g_lo, g_hi)
    has_neg_crit = (lo < -crit_x) & (-crit_x < hi)
    has_pos_crit = (lo < crit_x) & (crit_x < hi)
    s_min = torch.where(has_neg_crit, torch.minimum(s_min, torch.full_like(s_min, g_neg_c)), s_min)
    s_max = torch.where(has_neg_crit, torch.maximum(s_max, torch.full_like(s_max, g_neg_c)), s_max)
    s_min = torch.where(has_pos_crit, torch.minimum(s_min, torch.full_like(s_min, g_pos_c)), s_min)
    s_max = torch.where(has_pos_crit, torch.maximum(s_max, torch.full_like(s_max, g_pos_c)), s_max)

    # Always include at least 16 * _EPS64 FP64 derivative evaluation padding (even if outward_eps == 0)
    pad = max(pad_user, 16.0 * _EPS64)
    s_min = torch.where(is_pos_rad, s_min - pad, s_min)
    s_max = torch.where(is_pos_rad, s_max + pad, s_max)
    m_slope = 0.5 * (s_min + s_max)
    rad_slope = torch.where(is_pos_rad, 0.5 * (s_max - s_min) + 4.0 * _EPS64, torch.zeros_like(ac))
    l_slope = (torch.maximum(s_min.abs(), s_max.abs()) * (1.0 + pad)).clamp_max(act_lip)
    return s_min, s_max, m_slope, rad_slope, l_slope


def _autocast_disabled(device: torch.device):
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=False)


def _exact_spectral_norm_fp64(weight: torch.Tensor, outward_eps: float = 1e-12) -> float:
    """Posteriori-certified FP64 upper bound on `||W||_2` at EVERY matrix dimension (fixes B4 + A2 + R2-B16!).

    NEVER blindly trusts LAPACK singular values at ANY dimension: computes explicit SVD factors
    `U, S, Vh` and verifies actual factorization residual `||W - U diag(S) V^T||_F` and orthogonality
    defects `||U^T U - I||_F`, `||V V^T - I||_F` (with Higham matmul roundoff bounds) for ALL finite
    matrices, capped by elementary exact `min(||W||_F, sqrt(||W||_1 * ||W||_inf))`!
    """
    out_eps = _validate_nonneg_float(outward_eps, "outward_eps")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix for spectral norm, got shape {tuple(weight.shape)}")
    if weight.numel() == 0:
        return 0.0
    w64 = weight.detach().double()
    if not bool(torch.isfinite(w64).all().item()):
        raise ValueError("Weight matrix contains nonfinite values")

    m, n = w64.shape
    k = min(m, n)
    w_abs = w64.abs()
    w_max_t = w_abs.max()
    w_max = float(w_max_t.item())
    if w_max == 0.0:
        return 0.0
    # Divide by FP64 tensor (NOT Python float!) so subnormal `5e-324` never triggers CUDA `1/5e-324=inf` -> `NaN`!
    ws = w64 / w_max_t
    ws_abs = w_abs / w_max_t
    frob_s = _safe_norm_scalar_fp64(ws) * (1.0 + _gamma(m * n + 4, _EPS64))
    norm1_s = float(ws_abs.sum(dim=0).max().item()) * (1.0 + _gamma(m + 2, _EPS64))
    norminf_s = float(ws_abs.sum(dim=1).max().item()) * (1.0 + _gamma(n + 2, _EPS64))
    schur_s = math.sqrt(norm1_s * norminf_s) * (1.0 + 4.0 * _EPS64)
    elem_ub_s = min(frob_s, schur_s)

    # Posteriori-certified bound at ALL matrix sizes (zero unverified svdvals fallback; fixes R2-B16 + Adv #4!):
    # ||W||_2 <= ||U||_2 * max_i |S[i]| * ||Vh||_2 + ||W - U diag(S) Vh||_F
    u_mat, sv, vh_mat = torch.linalg.svd(ws, full_matrices=False)
    sv_ok = bool(torch.isfinite(sv).all().item()) and bool((sv >= 0.0).all().item())
    s0 = float(sv.abs().max().item()) if (sv.numel() > 0 and sv_ok) else float("nan")
    if not (sv_ok and math.isfinite(s0) and s0 >= 0.0 and bool(torch.isfinite(u_mat).all().item()) and bool(torch.isfinite(vh_mat).all().item())):
        cert_s = elem_ub_s
    else:
        eye_k = torch.eye(k, device=ws.device, dtype=torch.float64)
        utu_err = _safe_norm_scalar_fp64((u_mat.T @ u_mat) - eye_k)
        utu_fl = _gamma(m + 2, _EPS64) * _safe_norm_scalar_fp64(u_mat.abs().T @ u_mat.abs())
        u_norm_ub = math.sqrt(1.0 + utu_err + utu_fl) * (1.0 + 4.0 * _EPS64)

        vvt_err = _safe_norm_scalar_fp64((vh_mat @ vh_mat.T) - eye_k)
        vvt_fl = _gamma(n + 2, _EPS64) * _safe_norm_scalar_fp64(vh_mat.abs() @ vh_mat.abs().T)
        v_norm_ub = math.sqrt(1.0 + vvt_err + vvt_fl) * (1.0 + 4.0 * _EPS64)

        us_mat = u_mat * sv.unsqueeze(0)
        recon = us_mat @ vh_mat
        res_f = _safe_norm_scalar_fp64(ws - recon)
        res_fl = _gamma(k + 4, _EPS64) * _safe_norm_scalar_fp64(us_mat.abs() @ vh_mat.abs())
        res_ub = (res_f + res_fl) * (1.0 + _gamma(m * n + 4, _EPS64)) + _EPS64 * frob_s
        cert_s = u_norm_ub * s0 * v_norm_ub + res_ub

    ub = min(cert_s, elem_ub_s) * w_max
    if not math.isfinite(ub):
        return float("inf")
    return _up(ub * (1.0 + out_eps))


def _unpack_rail_log_z(rail_term: float | tuple[float, float] | None) -> float:
    """Unpack `rail_term` from `Adaptive3TierVisualMemory._validate_rail_and_query` (float or `(shift, coeff)`)."""
    if rail_term is None:
        return -math.inf
    if isinstance(rail_term, tuple):
        s_r, z_r = float(rail_term[0]), float(rail_term[1])
        if z_r <= 0.0:
            return -math.inf
        return s_r + math.log(z_r)
    return float(rail_term)


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a >= b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def _logsumexp_list(vals: list[float]) -> float:
    m = -math.inf
    for v in vals:
        if v > m:
            m = v
    if m == -math.inf:
        return -math.inf
    s = 0.0
    for v in vals:
        if v != -math.inf:
            s += math.exp(v - m)
    return m + math.log(s)


def _log_cosh(d: float) -> float:
    return d + math.log(0.5) + math.log1p(math.exp(-2.0 * d))


def _log_sinh(d: float) -> float:
    if d <= 0.0:
        return -math.inf
    if d < 20.0:
        return math.log(math.sinh(d))
    return d + math.log(0.5) + math.log1p(-math.exp(-2.0 * d))


def _log_cosh_minus_1(d: float) -> float:
    if d <= 0.0:
        return -math.inf
    return math.log(2.0) + 2.0 * _log_sinh(0.5 * d)


def _log_expm1(x: float) -> float:
    if x <= 0.0:
        return -math.inf
    if x < 20.0:
        return math.log(math.expm1(x))
    return x + math.log1p(-math.exp(-x))


def _log_exp_minus_cosh(d_c: float, d_q: float) -> float:
    t1 = (d_c + _log_expm1(d_q)) if d_q > 0.0 else -math.inf
    t2 = _log_sinh(d_c) if d_c > 0.0 else -math.inf
    return _logaddexp(t1, t2)


def _log_exp_minus_1_minus_x(d: float) -> float:
    if d <= 0.0:
        return -math.inf
    if d < 1e-4:
        series = 0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 + d * (1.0 / 120.0 + d / 720.0)))
        return 2.0 * math.log(d) + math.log(series * (1.0 + 1e-12))
    if d < 20.0:
        return math.log(math.expm1(d) - d)
    return d + math.log1p(-(1.0 + d) * math.exp(-d))


# ---- Compensated Jointly-Normalized Shifted `(s_hi, s_lo, c)` Arithmetic (fixes R2-B6!) ----
# Every positive real `X` is represented as `c * exp(s_hi + s_lo)` where:
#   - `c in [0.5, 1.0)` (or `0.0` for exact zero, `inf` for `+inf`), ALWAYS O(1)!
#   - `(s_hi, s_lo)` is a Knuth-TwoSum compensated double-double shift (106-bit exponent precision!)
# This cleanly handles:
#   1. `omega=[1e180, 1e-180], tau=746` (no raw shift drop independent of coeff!),
#   2. `_shifted_ratio(700, 1e-200, 0, 1e200)` (no coeff ratio underflow!),
#   3. `_shifted_shift_up((1e18, 1), 800)` (Knuth TwoSum keeps exact `+32` residual in `s_lo`!),
#   4. 2-tile `omega=[1e-250, 2e-250], tau=1e18` (zero `log(2)` absorption into `1e18`!).

# Exact 40-bit + 53-bit split of ln(2): `e2 * _LN2_HI` is BIT-EXACT for all `|e2| <= 8192` (< 2e-28 error!)
_LN2_HI: float = 0.6931471805592082
_LN2_LO: float = 7.371002565167799e-13
_DDZero: tuple[float, float, float] = (-math.inf, 0.0, 0.0)
_DDInf: tuple[float, float, float] = (float("inf"), 0.0, float("inf"))


def _two_sum(a: float, b: float) -> tuple[float, float]:
    """Knuth's Error-Free Transformation: `s + e == a + b` in exact real arithmetic."""
    s = a + b
    if not math.isfinite(s):
        return s, 0.0
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_add_scalar(s_hi: float, s_lo: float, delta: float, *, dir_mode: int = 0) -> tuple[float, float]:
    """Add `delta` to compensated `(s_hi, s_lo)` with optional directed rounding (`+1` up, `-1` down)."""
    if (not math.isfinite(s_hi)) or (not math.isfinite(delta)):
        return s_hi + delta, 0.0
    t_hi, t_lo = _two_sum(s_hi, delta)
    u_hi, u_lo = _two_sum(s_lo, t_lo)
    r_hi, r_lo = _two_sum(t_hi, u_hi)
    # Add second-order residual `u_lo` conservatively into `r_lo`
    rem = r_lo + u_lo
    if dir_mode > 0:
        rem_err = _EPS64 * (abs(r_lo) + abs(u_lo)) + _EPS64 * abs(rem)
        rem = math.nextafter(rem + rem_err, math.inf)
    elif dir_mode < 0:
        rem_err = _EPS64 * (abs(r_lo) + abs(u_lo)) + _EPS64 * abs(rem)
        rem = math.nextafter(rem - rem_err, -math.inf)
    r_hi2, r_lo2 = _two_sum(r_hi, rem)
    if dir_mode > 0 and (r_lo2 == 0.0 and rem != 0.0 and not math.isfinite(r_hi2)):
        return float("inf"), 0.0
    return r_hi2, r_lo2


def _dd_add_dd(a_hi: float, a_lo: float, b_hi: float, b_lo: float, *, dir_mode: int = 0) -> tuple[float, float]:
    r_hi, r_lo = _dd_add_scalar(a_hi, a_lo, b_hi, dir_mode=dir_mode)
    return _dd_add_scalar(r_hi, r_lo, b_lo, dir_mode=dir_mode)


def _dd_diff(a_hi: float, a_lo: float, b_hi: float, b_lo: float) -> float:
    """Accurate `(a_hi + a_lo) - (b_hi + b_lo)` retaining full 53-bit difference even near `1e18`."""
    if a_hi == b_hi:
        return a_lo - b_lo
    if (not math.isfinite(a_hi)) or (not math.isfinite(b_hi)):
        return a_hi - b_hi
    d_hi, d_lo = _two_sum(a_hi, -b_hi)
    return d_hi + (d_lo + (a_lo - b_lo))


def _dd_norm(val: tuple[float, float] | tuple[float, float, float]) -> tuple[float, float, float]:
    """Jointly normalize a 2-tuple `(s, c)` or 3-tuple `(s_hi, s_lo, c)` so `c in [0.5, 1.0)`!"""
    if len(val) == 2:
        s_hi, s_lo, c = float(val[0]), 0.0, float(val[1])
    else:
        s_hi, s_lo, c = float(val[0]), float(val[1]), float(val[2])
    if c <= 0.0 or s_hi == -math.inf:
        return _DDZero
    if math.isinf(s_hi) or math.isinf(c):
        return _DDInf
    m, e2 = math.frexp(c)  # c == m * 2^e2 with m in [0.5, 1.0)
    if e2 == 0:
        return s_hi, s_lo, m
    # Exact 106-bit addition of `e2 * ln(2)` using double-double `_LN2_HI + _LN2_LO`
    ef = float(e2)
    r_hi, r_lo = _dd_add_scalar(s_hi, s_lo, ef * _LN2_HI)
    r_hi, r_lo = _dd_add_scalar(r_hi, r_lo, ef * _LN2_LO)
    return r_hi, r_lo, m


def _dd_to_pair_up(val: tuple[float, float, float]) -> tuple[float, float]:
    """Convert normalized `(s_hi, s_lo, c)` to a sound upper-bounding 2-tuple `(s, c)`."""
    s_hi, s_lo, c = _dd_norm(val)
    if c <= 0.0 or s_hi == -math.inf:
        return -math.inf, 0.0
    if math.isinf(s_hi) or math.isinf(c):
        return float("inf"), float("inf")
    if -700.0 <= s_lo <= 700.0:
        c2 = c * math.exp(s_lo)
        if math.isfinite(c2) and c2 > 0.0:
            return s_hi, _up(c2)
    s_out, rem = _two_sum(s_hi, s_lo)
    if rem > 0.0 and math.isfinite(s_out):
        s_out = math.nextafter(s_out, math.inf)
    return s_out, c


def _dd_to_pair_dn(val: tuple[float, float, float]) -> tuple[float, float]:
    """Convert normalized `(s_hi, s_lo, c)` to a sound lower-bounding 2-tuple `(s, c)`."""
    s_hi, s_lo, c = _dd_norm(val)
    if c <= 0.0 or s_hi == -math.inf:
        return -math.inf, 0.0
    if math.isinf(s_hi) or math.isinf(c):
        return float("inf"), float("inf")
    if -700.0 <= s_lo <= 700.0:
        c2 = c * math.exp(s_lo)
        if math.isfinite(c2) and c2 > 0.0:
            return s_hi, math.nextafter(c2, 0.0)
    s_out, rem = _two_sum(s_hi, s_lo)
    if rem < 0.0 and math.isfinite(s_out):
        s_out = math.nextafter(s_out, -math.inf)
    return s_out, c


def _dd_cmp(a: tuple[float, float, float], b: tuple[float, float, float]) -> int:
    """Compare two normalized `_DDShift` values (`-1`, `0`, `+1`)."""
    ah, al, ac = a
    bh, bl, bc = b
    if ac <= 0.0 or ah == -math.inf:
        return 0 if (bc <= 0.0 or bh == -math.inf) else -1
    if bc <= 0.0 or bh == -math.inf:
        return 1
    if math.isinf(ah):
        return 0 if math.isinf(bh) else 1
    if math.isinf(bh):
        return -1
    diff = _dd_diff(ah, al, bh, bl)
    if diff > 1.0:
        return 1
    if diff < -1.0:
        return -1
    lv = diff + math.log(ac) - math.log(bc)
    return 1 if lv > 0.0 else (-1 if lv < 0.0 else 0)


def _dd_sum(terms: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Exact jointly-normalized compensated sum `sum_i c_i * exp(s_hi_i + s_lo_i)` (fixes R2-B6!)."""
    normed = [_dd_norm(t) for t in terms]
    best = _DDZero
    for t in normed:
        if _dd_cmp(t, best) > 0:
            best = t
    bh, bl, bc = best
    if bc <= 0.0 or bh == -math.inf:
        return _DDZero
    if math.isinf(bh) or math.isinf(bc):
        return _DDInf
    z_tot = 0.0
    for th, tl, tc in normed:
        if tc > 0.0:
            diff = _dd_diff(th, tl, bh, bl)
            if diff >= -745.0:
                z_tot += tc * math.exp(min(diff, 709.0))
    return _dd_norm((bh, bl, z_tot))


def _dd_max(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    an = _dd_norm(a)
    bn = _dd_norm(b)
    return an if _dd_cmp(an, bn) >= 0 else bn


def _dd_ratio(
    num: tuple[float, float, float],
    den: tuple[float, float, float],
    *,
    upper_bound: bool = False,
) -> float:
    """Exact ratio `num / den` on jointly-normalized `_DDShift` values (fixes R2-B6!)."""
    nh, nl, nc = _dd_norm(num)
    dh, dl, dc = _dd_norm(den)
    if nc <= 0.0 or nh == -math.inf:
        return 0.0
    if math.isinf(nh) or math.isinf(nc):
        return float("inf")
    if dc <= 0.0 or dh == -math.inf:
        return float("inf")
    if math.isinf(dh) or math.isinf(dc):
        return math.nextafter(0.0, 1.0) if upper_bound else 0.0
    diff = _dd_diff(nh, nl, dh, dl)
    # Since nc, dc in [0.5, 1.0), `nc / dc in (0.5, 2.0)` NEVER overflows or underflows!
    if upper_bound:
        # Outward-round `diff` BEFORE `exp` accounting for `_dd_diff` absolute rounding error (fixes R3-B13!)
        diff_err = 16.0 * _EPS64 * (abs(diff) + abs(nl) + abs(dl) + 1.0)
        diff_use = math.nextafter(diff + diff_err, float("inf"))
        ratio_c = math.nextafter((nc / dc) * (1.0 + 4.0 * _EPS64), float("inf"))
    else:
        diff_use = diff
        ratio_c = nc / dc
    if diff_use > 710.0:
        return float("inf")
    if diff_use < -746.0:
        return math.nextafter(0.0, 1.0) if upper_bound else 0.0
    if -700.0 <= diff_use <= 700.0:
        val = ratio_c * math.exp(diff_use)
    else:
        lv = diff_use + math.log(ratio_c)
        if upper_bound:
            lv = math.nextafter(lv + 8.0 * _EPS64 * (abs(lv) + 1.0), float("inf"))
        if lv > 709.0:
            return float("inf")
        if lv < -745.0:
            return math.nextafter(0.0, 1.0) if upper_bound else 0.0
        val = math.exp(lv)
    if not math.isfinite(val):
        return float("inf")
    if upper_bound:
        if val == 0.0:
            return math.nextafter(0.0, 1.0)
        return _up(val * (1.0 + 16.0 * _EPS64))
    return val


def _dd_scale_log(val: tuple[float, float, float], log_factor: float, *, dir_mode: int = 0) -> tuple[float, float, float]:
    """Multiply `_DDShift` by `exp(log_factor)` with exact 106-bit shift arithmetic."""
    s_hi, s_lo, c = _dd_norm(val)
    if c <= 0.0 or s_hi == -math.inf or log_factor == -math.inf:
        return _DDZero
    if math.isinf(s_hi) or math.isinf(c) or math.isinf(log_factor):
        return _DDInf
    r_hi, r_lo = _dd_add_scalar(s_hi, s_lo, log_factor, dir_mode=dir_mode)
    return _dd_norm((r_hi, r_lo, c))


def _dd_mul_pos(val: tuple[float, float, float], factor: float) -> tuple[float, float, float]:
    """Multiply `_DDShift` by nonnegative float `factor` without losing shift precision."""
    s_hi, s_lo, c = _dd_norm(val)
    if c <= 0.0 or factor <= 0.0 or s_hi == -math.inf:
        return _DDZero
    if math.isinf(s_hi) or math.isinf(c) or math.isinf(factor):
        return _DDInf
    m, e2 = math.frexp(factor)
    ef = float(e2)
    r_hi, r_lo = _dd_add_scalar(s_hi, s_lo, ef * _LN2_HI)
    r_hi, r_lo = _dd_add_scalar(r_hi, r_lo, ef * _LN2_LO)
    return _dd_norm((r_hi, r_lo, c * m))


def _dd_shift_down(val: tuple[float, float, float], delta: float) -> tuple[float, float, float]:
    """Sound lower bound on `val * exp(-delta)` via compensated directed rounding (fixes R2-B6!)."""
    s_hi, s_lo, c = _dd_norm(val)
    if c <= 0.0 or s_hi == -math.inf or math.isinf(delta):
        return _DDZero
    if delta <= 0.0:
        return s_hi, s_lo, c
    r_hi, r_lo = _dd_add_scalar(s_hi, s_lo, -delta, dir_mode=-1)
    return _dd_norm((r_hi, r_lo, c))


def _dd_shift_up(val: tuple[float, float, float], delta: float) -> tuple[float, float, float]:
    """Sound upper bound on `val * exp(+delta)` via compensated directed rounding (fixes R2-B6!)."""
    s_hi, s_lo, c = _dd_norm(val)
    if c <= 0.0 or s_hi == -math.inf:
        return _DDZero
    if math.isinf(delta):
        return _DDInf
    if delta <= 0.0:
        return s_hi, s_lo, c
    r_hi, r_lo = _dd_add_scalar(s_hi, s_lo, delta, dir_mode=+1)
    return _dd_norm((r_hi, r_lo, c))


def _dd_sinh_from_log_d(base: tuple[float, float, float], log_d: float) -> tuple[float, float, float]:
    """Sound upper bound on `base * sinh(exp(log_d))` as `_DDShift`."""
    bh, bl, bc = _dd_norm(base)
    if bc <= 0.0 or log_d == -math.inf or bh == -math.inf:
        return _DDZero
    if log_d > 709.0:
        return _DDInf
    if log_d < -700.0:
        return _dd_scale_log((bh, bl, bc * (1.0 + 1e-12)), log_d, dir_mode=+1)
    d = math.exp(log_d)
    if d <= 20.0:
        return _dd_mul_pos((bh, bl, bc), math.sinh(d) * (1.0 + 4.0 * _EPS64))
    return _dd_shift_up(_dd_mul_pos((bh, bl, bc), 0.5 * (1.0 + 4.0 * _EPS64)), d)


def _dd_cosh_from_log_d(base: tuple[float, float, float], log_d: float) -> tuple[float, float, float]:
    """Exact `_DDShift` for `base * cosh(exp(log_d))`."""
    bh, bl, bc = _dd_norm(base)
    if bc <= 0.0 or bh == -math.inf:
        return _DDZero
    if log_d == -math.inf or log_d < -20.0:
        return bh, bl, bc
    if log_d > 709.0:
        return _DDInf
    d = math.exp(log_d)
    if d <= 20.0:
        return _dd_mul_pos((bh, bl, bc), math.cosh(d))
    return _dd_shift_up(_dd_mul_pos((bh, bl, bc), 0.5 * (1.0 + math.exp(-2.0 * min(d, 700.0)))), d)


def _dd_cosh_minus_1_from_log_d(base: tuple[float, float, float], log_d: float) -> tuple[float, float, float]:
    """Sound upper bound on `base * (cosh(exp(log_d)) - 1)` as `_DDShift`."""
    bh, bl, bc = _dd_norm(base)
    if bc <= 0.0 or log_d == -math.inf or bh == -math.inf:
        return _DDZero
    if log_d > 709.0:
        return _DDInf
    if log_d < -350.0:
        return _dd_scale_log(_dd_mul_pos((bh, bl, bc), 0.5 * (1.0 + 1e-12)), 2.0 * log_d, dir_mode=+1)
    d = math.exp(log_d)
    if d <= 20.0:
        sh = math.sinh(0.5 * d)
        return _dd_mul_pos((bh, bl, bc), 2.0 * sh * sh * (1.0 + 8.0 * _EPS64))
    return _dd_shift_up(_dd_mul_pos((bh, bl, bc), 0.5 * (1.0 + 4.0 * _EPS64)), d)


def _dd_expm1_from_log_d(base: tuple[float, float, float], log_d: float) -> tuple[float, float, float]:
    """Sound upper bound on `base * expm1(exp(log_d))` as `_DDShift`."""
    bh, bl, bc = _dd_norm(base)
    if bc <= 0.0 or log_d == -math.inf or bh == -math.inf:
        return _DDZero
    if log_d > 709.0:
        return _DDInf
    if log_d < -700.0:
        return _dd_scale_log((bh, bl, bc * (1.0 + 1e-12)), log_d, dir_mode=+1)
    d = math.exp(log_d)
    if d <= 20.0:
        return _dd_mul_pos((bh, bl, bc), math.expm1(d) * (1.0 + 4.0 * _EPS64))
    return _dd_shift_up((bh, bl, bc * (1.0 + 4.0 * _EPS64)), d)


def _dd_exp_minus_cosh(base: tuple[float, float, float], log_dc: float, log_dq: float) -> tuple[float, float, float]:
    """Sound upper bound on `base * (exp(d_c + d_q) - cosh(d_c))` as `_DDShift`."""
    bh, bl, bc = _dd_norm(base)
    if bc <= 0.0 or bh == -math.inf:
        return _DDZero
    t_sinh = _dd_sinh_from_log_d((bh, bl, bc), log_dc)
    if log_dq == -math.inf:
        return t_sinh
    if log_dc != -math.inf and log_dc > 709.0:
        return _DDInf
    d_c_val = 0.0 if (log_dc == -math.inf or log_dc < -745.0) else math.exp(log_dc)
    t_expm1 = _dd_shift_up(_dd_expm1_from_log_d((bh, bl, bc), log_dq), d_c_val)
    return _dd_sum([t_expm1, t_sinh])


def _dd_exp_minus_1_minus_x(base: tuple[float, float, float], log_d: float) -> tuple[float, float, float]:
    """Sound upper bound on `base * (exp(d) - 1 - d)` as `_DDShift`."""
    bh, bl, bc = _dd_norm(base)
    if bc <= 0.0 or log_d == -math.inf or bh == -math.inf:
        return _DDZero
    if log_d > 709.0:
        return _DDInf
    if log_d < -10.0:
        return _dd_scale_log(_dd_mul_pos((bh, bl, bc), 0.5 * (1.0 + 1e-4)), 2.0 * log_d, dir_mode=+1)
    d = math.exp(log_d)
    if d < 1e-4:
        series = 0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 + d * (1.0 / 120.0 + d / 720.0)))
        return _dd_mul_pos((bh, bl, bc), d * d * series * (1.0 + 1e-12))
    if d <= 20.0:
        return _dd_mul_pos((bh, bl, bc), max(0.0, math.expm1(d) - d) * (1.0 + 4.0 * _EPS64))
    return _dd_shift_up((bh, bl, bc * (1.0 + 4.0 * _EPS64)), d)


# Backward-compatible jointly-normalized 2-tuple wrappers (fixing direct calls like R2-B6!)
def _shifted_sum(terms: list[tuple[float, float]]) -> tuple[float, float]:
    return _dd_to_pair_up(_dd_sum([_dd_norm(t) for t in terms]))


def _shifted_max(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return _dd_to_pair_up(_dd_max(_dd_norm(a), _dd_norm(b)))


def _shifted_ratio(
    s_num: float,
    c_num: float,
    s_den: float,
    c_den: float,
    *,
    upper_bound: bool = False,
) -> float:
    return _dd_ratio(_dd_norm((s_num, c_num)), _dd_norm((s_den, c_den)), upper_bound=upper_bound)


def _shifted_scale(pair: tuple[float, float], log_factor: float) -> tuple[float, float]:
    return _dd_to_pair_up(_dd_scale_log(_dd_norm(pair), log_factor, dir_mode=+1))


def _shifted_shift_down(pair: tuple[float, float], delta: float) -> tuple[float, float]:
    return _dd_to_pair_dn(_dd_shift_down(_dd_norm(pair), delta))


def _shifted_shift_up(pair: tuple[float, float], delta: float) -> tuple[float, float]:
    return _dd_to_pair_up(_dd_shift_up(_dd_norm(pair), delta))


def _safe_log_pos_prod(a: float, b: float) -> float:
    """Factorized `log(a * b) = log(a) + log(b)` immune to `1e-200 * 1e-200 == 0` underflow!"""
    if a <= 0.0 or b <= 0.0:
        return -math.inf
    if math.isinf(a) or math.isinf(b):
        return float("inf")
    return math.log(a) + math.log(b)


def _unpack_rail_term(rail_term: float | tuple[float, float] | None) -> tuple[float, float] | None:
    if rail_term is None:
        return None
    if isinstance(rail_term, tuple):
        s_r, z_r = float(rail_term[0]), float(rail_term[1])
        return None if (z_r <= 0.0 or s_r == -math.inf) else (s_r, z_r)
    val = float(rail_term)
    return None if val == -math.inf else (val, 1.0)


def _safe_l2_normalize_fp64(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Underflow-safe, overflow-safe, AND exact-Jacobian FP64 L2 normalization `x / max(||x||_2, eps)` (B7 + Part6-B2 + R5-B5 + R6-B5 + R7-B10 + R8-B3!)."""
    x64 = x.double()
    all_fin = torch.isfinite(x64).all(dim=-1, keepdim=True)
    x_clean = torch.where(all_fin, x64, torch.zeros_like(x64))
    m = x_clean.abs().amax(dim=-1, keepdim=True).detach()
    fin_pos = all_fin & (m > 0.0)
    scale = torch.where(fin_pos, m, torch.ones_like(m))
    xs = x_clean / scale
    sq = (xs * xs).sum(dim=-1, keepdim=True)
    # Guard sqrt(0) so backward at x == 0 produces finite derivatives without 0/0 NaN!
    is_zero = sq == 0.0
    norm_s = torch.where(is_zero, torch.zeros_like(sq), torch.sqrt(torch.where(is_zero, torch.ones_like(sq), sq)))
    # R5-B5 + R6-B5 + R7-B10 + R8-B3 CRITICAL FIX:
    # - Positive finite vectors: `xs * min(1 / norm_safe, scale / eps)` (exact radial Jacobian, overflow/subnormal-safe!).
    # - Exact finite zero vectors: `x_clean / eps_t` (value 0, exact Jacobian `I / eps`!).
    # - Nonfinite vectors: isolated to constant 0 (zero value & zero grad).
    eps_t = torch.full_like(scale, float(eps))
    ratio = torch.where(fin_pos, scale / eps_t, torch.zeros_like(scale))
    norm_safe = torch.where(fin_pos, norm_s, torch.ones_like(norm_s))
    factor = torch.minimum(norm_safe.reciprocal(), ratio)
    x_pos = xs * factor
    x_zero_lin = torch.where(fin_pos, torch.zeros_like(x_clean), x_clean) / eps_t
    x_norm = torch.where(fin_pos, x_pos, torch.where(all_fin, x_zero_lin, torch.zeros_like(x64)))
    pre_norm = (norm_s * scale).squeeze(-1)
    return x_norm, pre_norm


class _CheckedToDtypeFn(torch.autograd.Function):
    """Exact dtype cast in forward with finiteness validation on backward cast into `src_dtype`
    (first-order differentiable only via `once_differentiable`; fixes R10-3!).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, dst_dtype: torch.dtype) -> torch.Tensor:
        ctx.src_dtype = x.dtype
        return x.to(dst_dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None
        if not bool(torch.isfinite(grad_out).all().item()):
            raise ValueError("Backward received nonfinite gradient across dtype cast (R10-3!)")
        g_src = grad_out.to(ctx.src_dtype)
        if not bool(torch.isfinite(g_src).all().item()):
            raise ValueError("Backward gradient overflowed source tensor dtype derivative domain (R10-3!)")
        return g_src, None


class _CheckedGradBarrierFn(torch.autograd.Function):
    """Zero-overhead forward identity validating the final multi-hop accumulated gradient in its
    destination dtype (catches cross-hop sum overflow such as FP16 33k + 33k -> inf; fixes R10-3!).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is not None and (not bool(torch.isfinite(grad_out).all().item())):
            raise ValueError("Accumulated multi-hop backward gradient overflowed destination tensor dtype (R10-3!)")
        return grad_out


def _strided_abs_byte_span_local(t: torch.Tensor) -> tuple[tuple[str, int | None], int, int] | None:
    """Return exact `(device_key, start_byte, end_byte_excl)` for a non-empty tensor (R11-3!)."""
    if t.numel() == 0:
        return None
    elem_sz = int(t.element_size())
    base = int(t.data_ptr())
    min_rel = 0
    max_rel = 0
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            disp = (int(sz) - 1) * int(st)
            if disp < 0:
                min_rel += disp
            else:
                max_rel += disp
    start = base + min_rel * elem_sz
    end = base + (max_rel + 1) * elem_sz
    return ((t.device.type, t.device.index), start, end)


def _wrap_shared_grad_barriers(
    named_tensors: Sequence[tuple[str, torch.Tensor | None]],
) -> list[torch.Tensor | None]:
    """Wrap differentiable inputs/parameters in ONE shared `_CheckedGradBarrierFn` per unique `id(tensor)`
    and reject distinct differentiable tensors sharing/overlapping underlying memory storage (R11-3!).
    """
    if not torch.is_grad_enabled():
        return [t for _, t in named_tensors]

    # Collect unique-id differentiable tensors and check for overlapping storage across distinct objects!
    seen_ids: dict[int, tuple[str, torch.Tensor]] = {}
    spans_by_dev: dict[tuple[str, int | None], list[tuple[int, int, int, str]]] = {}
    for name, t in named_tensors:
        if t is None or (not t.requires_grad):
            continue
        tid = id(t)
        if tid in seen_ids:
            continue
        seen_ids[tid] = (name, t)
        sp = _strided_abs_byte_span_local(t)
        if sp is not None:
            dev_k, lo, hi = sp
            spans_by_dev.setdefault(dev_k, []).append((lo, hi, tid, name))

    for dev_spans in spans_by_dev.values():
        if len(dev_spans) <= 1:
            continue
        dev_spans.sort(key=lambda item: (item[0], item[1]))
        prev_lo, prev_hi, prev_tid, prev_name = dev_spans[0]
        for lo, hi, tid, name in dev_spans[1:]:
            if lo < prev_hi and tid != prev_tid:
                raise ValueError(
                    f"Differentiable tensors {prev_name!r} and {name!r} are distinct objects sharing "
                    "overlapping memory storage; pass the same tensor object or clone() to preserve "
                    "checked gradient accumulation (R11-3!)"
                )
            if hi > prev_hi:
                prev_lo, prev_hi, prev_tid, prev_name = lo, hi, tid, name

    barrier_by_id: dict[int, torch.Tensor] = {
        tid: _CheckedGradBarrierFn.apply(t) for tid, (_, t) in seen_ids.items()
    }
    return [
        barrier_by_id[id(t)] if (t is not None and t.requires_grad) else t
        for _, t in named_tensors
    ]


class _CheckedLinearFP64BwdFn(torch.autograd.Function):
    """Exact native-dtype or FP64 `F.linear` forward with FP64 backward accumulation and destination-dtype
    overflow checks (first-order differentiable only via `once_differentiable`; fixes R8-B4 + R9-B5 + R9-B7!).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        native_fwd: bool,
        out_f64: bool,
    ) -> torch.Tensor:
        if native_fwd:
            x_s = x.to(w.dtype)
            y_f32 = F.linear(x_s, w, b).float()
            y_out = y_f32.double() if out_f64 else y_f32
            ctx.save_for_backward(x_s, w)
        else:
            x_d = x.double()
            w_d = w.double()
            b_d = None if b is None else b.double()
            y_out = F.linear(x_d, w_d, b_d)
            ctx.save_for_backward(x_d, w_d)
        ctx.has_bias = b is not None
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        ctx.b_dtype = None if b is None else b.dtype
        return y_out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_s, w_s = ctx.saved_tensors
        go64 = grad_out.detach().double()
        w64 = w_s.detach().double()
        x64 = x_s.detach().double()
        w_ok = bool(torch.isfinite(w64).all().item())
        x_fin = torch.isfinite(x64).all(dim=-1, keepdim=True)
        go_fin = torch.isfinite(go64).all(dim=-1, keepdim=True)
        if w_ok and bool((x_fin & (~go_fin)).any().item()):
            raise ValueError("Linear projection backward received nonfinite upstream gradient on finite input")
        row_ok = x_fin & go_fin
        go_c = torch.where(row_ok, go64, torch.zeros_like(go64)) if w_ok else torch.zeros_like(go64)
        x_c = torch.where(row_ok, x64, torch.zeros_like(x64)) if w_ok else torch.zeros_like(x64)
        w_c = w64 if w_ok else torch.zeros_like(w64)
        gx = torch.matmul(go_c, w_c).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            go_2d = go_c.reshape(-1, go_c.size(-1))
            x_2d = x_c.reshape(-1, x_c.size(-1))
            gw = torch.matmul(go_2d.transpose(0, 1), x_2d).to(ctx.w_dtype)
        else:
            gw = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            gb = go_c.reshape(-1, go_c.size(-1)).sum(dim=0).to(ctx.b_dtype)
        else:
            gb = None
        for g_t in (gx, gw, gb):
            if g_t is not None and (not bool(torch.isfinite(g_t).all().item())):
                raise ValueError("Linear projection backward overflowed destination dtype derivative domain")
        return gx, gw, gb, None, None


class _PreservingL2NormalizeFn(torch.autograd.Function):
    """Bit-exact `v66._safe_l2_normalize(x, eps)` forward with exact FP64 scaled backward
    (first-order differentiable only via `once_differentiable`; fixes R8-B4 + R8-B5 + R9-B5 + R9-B7!).
    """

    @staticmethod
    def forward(ctx, x_in: torch.Tensor, eps: float, out_f64: bool) -> torch.Tensor:
        with torch.no_grad():
            x_f32 = x_in.detach().float()
            y_f32 = v66._safe_l2_normalize(x_f32, eps=eps)
            y_out = y_f32.double() if out_f64 else y_f32
        ctx.save_for_backward(x_f32)
        ctx.eps = float(eps)
        ctx.x_dtype = x_in.dtype
        return y_out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (x_f32,) = ctx.saved_tensors
        x64 = x_f32.double()
        g64 = grad_out.detach().double()
        eps = ctx.eps
        x_fin = torch.isfinite(x64).all(dim=-1, keepdim=True)
        g_fin = torch.isfinite(g64).all(dim=-1, keepdim=True)
        if bool((x_fin & (~g_fin)).any().item()):
            raise ValueError("Normalization backward received nonfinite upstream gradient on finite input")
        all_fin = x_fin & g_fin
        x_c = torch.where(all_fin, x64, torch.zeros_like(x64))
        g_c = torch.where(all_fin, g64, torch.zeros_like(g64))
        m = x_c.abs().amax(dim=-1, keepdim=True)
        pos = all_fin & (m > 0.0)
        scale = torch.where(pos, m, torch.ones_like(m))
        xs = x_c / scale
        norm_s = torch.sqrt((xs * xs).sum(dim=-1, keepdim=True).clamp_min(1.0))
        eps_t = torch.tensor(eps, device=x64.device, dtype=torch.float64)
        ratio = torch.where(pos, scale / eps_t, torch.zeros_like(scale))
        inv_ns = torch.where(pos, 1.0 / norm_s, torch.zeros_like(norm_s))
        on_sphere = pos & (ratio > inv_ns)
        q_unit = torch.where(pos, xs * inv_ns, torch.zeros_like(xs))
        g_over_ns = g_c * inv_ns
        proj = (q_unit * g_over_ns).sum(dim=-1, keepdim=True)
        gx_sphere = (g_over_ns - q_unit * proj) / scale
        gx_ball = g_c / eps_t
        gx64 = torch.where(on_sphere, gx_sphere, torch.where(all_fin, gx_ball, torch.zeros_like(x64)))
        if not bool(torch.isfinite(gx64).all().item()):
            raise ValueError("Normalization backward overflowed FP64 derivative domain")
        gx_out = gx64.to(ctx.x_dtype)
        if not bool(torch.isfinite(gx_out).all().item()):
            raise ValueError("Normalization backward overflowed destination dtype derivative domain")
        return gx_out, None, None


_DECIMAL80_BACKWARD_CALLS: int = 0


def _dense_backward_row_decimal80(
    q_row: torch.Tensor,         # [D] FP64
    k_mat: torch.Tensor,         # [M, D] FP64
    v_mat: torch.Tensor,         # [M, D] FP64
    vis_row: torch.Tensor,       # [M] bool
    do_row: torch.Tensor | None, # [D] FP64 or None
    dw_row: torch.Tensor | None, # [M] FP64 or None
    tau_val: float,
    null_val: float,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dtau: bool,
    need_dnull: bool,
) -> tuple[
    list[float] | None,
    list[tuple[int, list[float]]] | None,
    list[tuple[int, list[float]]] | None,
    float,
    float,
]:
    """Exact 80-digit (~266-bit) `Decimal` backward with identical-key grouping for an ill-conditioned row (fixes R11-2!)."""
    global _DECIMAL80_BACKWARD_CALLS
    _DECIMAL80_BACKWARD_CALLS += 1
    vis_idx = [int(i) for i in vis_row.nonzero(as_tuple=False).reshape(-1).tolist()]
    d_m = int(q_row.numel())
    if not vis_idx:
        return (
            ([0.0] * d_m if need_dq else None),
            ([] if need_dk else None),
            ([] if need_dv else None),
            0.0,
            0.0,
        )
    D_from = decimal.Decimal.from_float
    Zero = decimal.Decimal(0)
    NegCut = decimal.Decimal(-1000)
    with decimal.localcontext() as dctx:
        dctx.prec = 80
        q_l = [D_from(float(x)) for x in q_row.tolist()]
        k_raw_tuples = [tuple(float(x) for x in k_mat[m].tolist()) for m in vis_idx]
        k_vis_l = [[D_from(x) for x in kt] for kt in k_raw_tuples]
        v_vis_l = [[D_from(float(x)) for x in v_mat[m].tolist()] for m in vis_idx]
        do_l = [D_from(float(x)) for x in do_row.tolist()] if do_row is not None else None
        dw_l = [D_from(float(dw_row[m].item())) for m in vis_idx] if dw_row is not None else None
        tau_D = D_from(float(tau_val))
        null_D = D_from(float(null_val))

        s_raw_l = [sum((q_l[d] * kv[d] for d in range(d_m)), Zero) for kv in k_vis_l]
        s_scaled_l = [tau_D * sr for sr in s_raw_l]
        row_max_D = null_D
        for sc in s_scaled_l:
            if sc > row_max_D:
                row_max_D = sc

        e_l = [Zero if (sc - row_max_D) < NegCut else (sc - row_max_D).exp() for sc in s_scaled_l]
        e_null_D = Zero if (null_D - row_max_D) < NegCut else (null_D - row_max_D).exp()
        z_D = e_null_D + sum(e_l, Zero)
        if z_D == Zero:
            return (
                ([0.0] * d_m if need_dq else None),
                ([] if need_dk else None),
                ([] if need_dv else None),
                0.0,
                0.0,
            )

        g_l: list[decimal.Decimal] = []
        for idx_i, vv in enumerate(v_vis_l):
            gv = sum((do_l[d] * vv[d] for d in range(d_m)), Zero) if do_l is not None else Zero
            if dw_l is not None:
                gv = gv + dw_l[idx_i]
            g_l.append(gv)

        # Keep unnormalized `e_l` before dividing by `z_D` AND group identical keys so analytically
        # cancelling value sums produce literal exact `Decimal(0)` across ALL `n` (e.g. `n=6, 7, 11`)!
        dot_num_D = sum((e_l[i] * g_l[i] for i in range(len(vis_idx))), Zero)
        dot_w_D = Zero if dot_num_D == Zero else (dot_num_D / z_D)
        gs_num_l = [e_l[i] * (g_l[i] - dot_w_D) for i in range(len(vis_idx))]

        # Group identical keys by exact FP64 tuple for dq / dtau while preserving exact per-record dk / dv.
        key_groups: dict[tuple[float, ...], tuple[list[decimal.Decimal], decimal.Decimal, decimal.Decimal]] = {}
        if need_dq or need_dtau:
            for i, kt in enumerate(k_raw_tuples):
                if kt in key_groups:
                    kv_g, sr_g, gs_sum_g = key_groups[kt]
                    key_groups[kt] = (kv_g, sr_g, gs_sum_g + gs_num_l[i])
                else:
                    key_groups[kt] = (k_vis_l[i], s_raw_l[i], gs_num_l[i])

        dq_res: list[float] | None = None
        if need_dq:
            dq_res = []
            for d in range(d_m):
                num_d = sum((gs_sum_g * kv_g[d] for kv_g, _, gs_sum_g in key_groups.values() if gs_sum_g != Zero), Zero)
                dq_res.append(0.0 if num_d == Zero else float((tau_D * num_d) / z_D))
        dk_res: list[tuple[int, list[float]]] | None = None
        if need_dk:
            dk_res = [
                (
                    vis_idx[i],
                    [0.0 if gs_num_l[i] == Zero else float((tau_D * gs_num_l[i] * q_l[d]) / z_D) for d in range(d_m)],
                )
                for i in range(len(vis_idx))
            ]
        dv_res: list[tuple[int, list[float]]] | None = None
        if need_dv and do_l is not None:
            dv_res = [
                (vis_idx[i], [float((e_l[i] * do_l[d]) / z_D) for d in range(d_m)])
                for i in range(len(vis_idx))
            ]
        dtau_res = 0.0
        if need_dtau:
            dtau_num = sum((gs_sum_g * sr_g for _, sr_g, gs_sum_g in key_groups.values() if gs_sum_g != Zero), Zero)
            dtau_res = 0.0 if dtau_num == Zero else float(dtau_num / z_D)
        dnull_res = 0.0
        if need_dnull and e_null_D != Zero and dot_num_D != Zero:
            dnull_res = float(-(e_null_D * dot_num_D) / (z_D * z_D))
        return dq_res, dk_res, dv_res, dtau_res, dnull_res


class _StableDenseRetrievalFn(torch.autograd.Function):
    """Memory-bounded exact FP64 dense retrieval saving `(row_max, z)` separately, using centered
    key-offset covariance contractions for `dq`/`dtau`, and casting gradients directly from FP64 to
    original input dtypes with destination-overflow checks (first-order differentiable only via
    `once_differentiable`; fixes R8-B5 + R8-B7 + R9-B4 + R9-B5 + R9-B7!).
    """

    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,          # [B, Q, K, D] raw dtype
        k_mem: torch.Tensor,         # [B, M, K, D] raw dtype
        v_mem: torch.Tensor,         # [B, M, K, D] raw dtype
        log_tau: torch.Tensor,       # [K] raw dtype
        null_logit: torch.Tensor,    # [K] raw dtype
        vis_safe: torch.Tensor,      # [B, K, Q, M] bool
        rec_fin_bmk: torch.Tensor,   # [B, M, K] bool
        q_row_ok_bkq: torch.Tensor,  # [B, K, Q] bool
        need_weights: bool,
        fp32_io_parity: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, q_len, k_r, d_m = q_in.shape
        m_len = k_mem.size(1)
        if fp32_io_parity:
            lt_use = log_tau.detach().float()
            nl_use = null_logit.detach().float()
        else:
            lt_use = log_tau.detach().double()
            nl_use = null_logit.detach().double()
        tau_in_range = (lt_use > -4.0) & (lt_use < 4.0)
        tau_d = lt_use.clamp(-4.0, 4.0).exp().double().view(1, k_r, 1, 1)
        null_in_range = (nl_use > -10.0) & (nl_use < 10.0)
        null_l_d = nl_use.clamp(-10.0, 10.0).double().view(1, k_r, 1, 1)

        if fp32_io_parity:
            q_val = q_in.detach() if q_in.dtype == torch.float64 else q_in.detach().float().double()
            k_val = k_mem.detach().float().double()
            v_val = v_mem.detach().float().double()
        else:
            q_val = q_in.detach().double()
            k_val = k_mem.detach().double()
            v_val = v_mem.detach().double()

        zeros_1 = q_val.new_zeros((1,))
        rec_fin_bkm = rec_fin_bmk.permute(0, 2, 1)
        q_d = torch.where(q_row_ok_bkq.unsqueeze(-1), q_val.permute(0, 2, 1, 3), zeros_1)
        k_d = torch.where(rec_fin_bkm.unsqueeze(-1), k_val.permute(0, 2, 1, 3), zeros_1)
        v_d = torch.where(rec_fin_bkm.unsqueeze(-1), v_val.permute(0, 2, 1, 3), zeros_1)

        q_chunk = max(1, min(q_len, 2_000_000 // max(1, b * k_r * max(m_len, 1))))
        q_chunk = min(q_chunk, 256)

        out_d = torch.empty((b, k_r, q_len, d_m), dtype=torch.float64, device=q_d.device)
        row_max_d = torch.empty((b, k_r, q_len, 1), dtype=torch.float64, device=q_d.device)
        z_d = torch.empty((b, k_r, q_len, 1), dtype=torch.float64, device=q_d.device)
        w_out_d = (
            torch.empty((b, k_r, q_len, m_len), dtype=torch.float64, device=q_d.device)
            if need_weights
            else q_d.new_empty((0,), dtype=torch.float64)
        )
        kt_d = k_d.transpose(-1, -2)  # [B, K, D, M]
        neg_inf = -math.inf

        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            qc = q1 - q0
            q_sl = q_d[:, :, q0:q1, :]
            vis_q = vis_safe[:, :, q0:q1, :]
            s_raw = torch.matmul(q_sl, kt_d)
            s_raw_vis = torch.where(vis_q, s_raw, zeros_1)
            scores = (tau_d * s_raw_vis).masked_fill(~vis_q, neg_inf)
            row_max = torch.maximum(null_l_d.expand(b, k_r, qc, 1), scores.amax(dim=-1, keepdim=True))
            e_null = (null_l_d - row_max).exp()
            s_safe = torch.where(vis_q, scores - row_max, torch.full_like(scores, -1e9))
            e_m = torch.where(vis_q, s_safe.exp(), zeros_1)
            z = e_null + e_m.sum(dim=-1, keepdim=True)
            row_max_d[:, :, q0:q1, :] = row_max
            z_d[:, :, q0:q1, :] = z
            w_m = e_m / z
            out_d[:, :, q0:q1, :] = torch.matmul(w_m, v_d)
            if need_weights:
                w_out_d[:, :, q0:q1, :] = w_m

        ctx.save_for_backward(q_d, k_d, v_d, tau_d, null_l_d, vis_safe, row_max_d, z_d, tau_in_range, null_in_range)
        ctx.need_weights = bool(need_weights)
        ctx.q_chunk = int(q_chunk)
        ctx.q_dtype = q_in.dtype
        ctx.k_dtype = k_mem.dtype
        ctx.v_dtype = v_mem.dtype
        ctx.lt_dtype = log_tau.dtype
        ctx.nl_dtype = null_logit.dtype
        out_ret = out_d.to(torch.float32) if fp32_io_parity else out_d
        w_ret = w_out_d.to(torch.float32) if fp32_io_parity else w_out_d
        return out_ret, w_ret

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d_out, d_w):
        q_d, k_d, v_d, tau_d, null_l_d, vis_safe, row_max_d, z_d, tau_in_range, null_in_range = ctx.saved_tensors
        b, k_r, q_len, d_m = q_d.shape
        m_len = k_d.size(2)
        has_do = d_out is not None
        has_dw = ctx.need_weights and (d_w is not None) and (d_w.numel() > 0)
        if not has_do and not has_dw:
            return None, None, None, None, None, None, None, None, None, None

        do_64 = d_out.detach().double() if has_do else None
        dw_64 = d_w.detach().double() if has_dw else None
        if do_64 is not None and (not bool(torch.isfinite(do_64).all().item())):
            raise ValueError("Dense retrieval backward received nonfinite upstream output gradient")
        if dw_64 is not None and (not bool(torch.isfinite(dw_64).all().item())):
            raise ValueError("Dense retrieval backward received nonfinite upstream weight gradient")

        dq = torch.zeros_like(q_d) if ctx.needs_input_grad[0] else None
        dk = torch.zeros_like(k_d) if ctx.needs_input_grad[1] else None
        dv = torch.zeros_like(v_d) if ctx.needs_input_grad[2] else None
        dtau = torch.zeros_like(tau_d) if ctx.needs_input_grad[3] else None
        dnull = torch.zeros_like(null_l_d) if ctx.needs_input_grad[4] else None

        kt_d = k_d.transpose(-1, -2)
        vt_d = v_d.transpose(-1, -2)
        zeros_1 = q_d.new_zeros((1,))
        q_chunk = ctx.q_chunk
        q_sub_max = max(1, 1_000_000 // max(1, b * k_r * max(m_len, 1) * max(d_m, 1)))

        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            qc = q1 - q0
            q_sl = q_d[:, :, q0:q1, :]
            vis_q = vis_safe[:, :, q0:q1, :]
            rm_sl = row_max_d[:, :, q0:q1, :]
            z_sl = z_d[:, :, q0:q1, :]
            s_raw = torch.matmul(q_sl, kt_d)
            s_raw_vis = torch.where(vis_q, s_raw, zeros_1)
            s_safe = torch.where(vis_q, tau_d * s_raw_vis - rm_sl, torch.full_like(s_raw, -1e9))
            # R8-B7 FIX: Reconstruct exact weights via `exp(scores - row_max) / z` (NO `row_max + log(z)` absorption!)
            w_m = torch.where(vis_q, s_safe.exp() / z_sl, zeros_1)
            w_null = (null_l_d - rm_sl).exp() / z_sl

            grad_w = None
            do_sl = do_64[:, :, q0:q1, :] if do_64 is not None else None
            dw_sl = dw_64[:, :, q0:q1, :] if dw_64 is not None else None
            if do_sl is not None:
                grad_w = torch.matmul(do_sl, vt_d)
            if dw_sl is not None:
                grad_w = dw_sl if grad_w is None else (grad_w + dw_sl)
            assert grad_w is not None
            grad_w_vis = torch.where(vis_q, grad_w, zeros_1)
            # R9-B4 + R10-2 + R11-2 FIX: Double-centered visible-normalized covariance contraction with
            # automatic 80-digit Decimal fallback whenever FP64 rounding/cancellation could affect accuracy!
            has_vis = vis_q.any(dim=-1, keepdim=True)  # [B, K, qc, 1]
            peak_idx = w_m.masked_fill(~vis_q, -1.0).argmax(dim=-1)  # [B, K, qc]
            w_vis_sum = w_m.sum(dim=-1, keepdim=True)  # [B, K, qc, 1]
            has_w_vis = has_vis & (w_vis_sum > 0.0)
            w_vis_safe = torch.where(has_w_vis, w_vis_sum, torch.ones_like(w_vis_sum))

            g_peak = torch.gather(grad_w_vis, 3, peak_idx.unsqueeze(-1))
            g_peak = torch.where(has_w_vis, g_peak, zeros_1)  # [B, K, qc, 1]
            dg_peak = torch.where(vis_q, grad_w_vis - g_peak, zeros_1)  # [B, K, qc, M]
            dg_bar = (w_m * dg_peak).sum(dim=-1, keepdim=True) / w_vis_safe  # [B, K, qc, 1]
            dg_centered = torch.where(vis_q, dg_peak - dg_bar, zeros_1)  # [B, K, qc, M]
            bar_g = torch.where(has_w_vis, g_peak + dg_bar, zeros_1)  # [B, K, qc, 1]
            dot_w = w_vis_sum * bar_g  # [B, K, qc, 1]
            w_dg_c = torch.where(vis_q, w_m * dg_centered, zeros_1)  # [B, K, qc, M]
            grad_scores = torch.where(vis_q, w_dg_c + w_m * (w_null * bar_g), zeros_1)

            # Vectorized ill-conditioning detector (per query row [B, K, qc]):
            # Uses accurate pairwise-reduction error scale `O(log2(M)) * eps64` (never triggers on
            # well-conditioned `N=1024+` rows!) while escalating whenever genuine cancellation or
            # large key/value spread could degrade FP64 accuracy beyond 1e-10 rel / 1e-12 abs (R11-2!).
            u_sum = float(max(4, int(math.ceil(math.log2(max(2, m_len)))) + 4)) * _EPS64
            u_dot = float(max(2, d_m + 2)) * _EPS64
            s_abs_dot = torch.where(vis_q, torch.matmul(q_sl.abs(), kt_d.abs()), zeros_1)
            need_dec_qc = (
                (u_dot * s_abs_dot > 1e-10 * s_raw_vis.abs().clamp(min=1.0)).any(dim=-1)
            )
            g_l1_qc = (w_m * dg_peak.abs()).sum(dim=-1)  # [B, K, qc]
            need_dec_qc = need_dec_qc | (
                u_sum * g_l1_qc > 1e-10 * dot_w.squeeze(-1).abs().clamp(min=1e-2)
            )

            dq_qc_buf = q_sl.new_zeros(q_sl.shape) if dq is not None else None
            dtau_qc_buf = q_sl.new_zeros((b, k_r, qc, 1)) if dtau is not None else None
            if dq is not None or dtau is not None:
                k_peak = torch.gather(k_d, 2, peak_idx.unsqueeze(-1).expand(-1, -1, -1, d_m))
                k_peak = torch.where(has_w_vis, k_peak, zeros_1)  # [B, K, qc, D]
                q_sub = min(qc, q_sub_max)
                for s0 in range(0, qc, q_sub):
                    s1 = min(qc, s0 + q_sub)
                    vis_s = vis_q[:, :, s0:s1, :]
                    wm_s = w_m[:, :, s0:s1, :]
                    wvs_s = w_vis_safe[:, :, s0:s1, :]
                    kp_s = k_peak[:, :, s0:s1, :]
                    wdg_s = w_dg_c[:, :, s0:s1, :]
                    wn_dw_s = w_null[:, :, s0:s1, :] * dot_w[:, :, s0:s1, :]
                    g_l1_s = g_l1_qc[:, :, s0:s1].unsqueeze(-1)
                    dk_peak = torch.where(
                        vis_s.unsqueeze(-1),
                        k_d.unsqueeze(2) - kp_s.unsqueeze(3),
                        zeros_1,
                    )  # [B, K, qsc, M, D]
                    dk_bar = (wm_s.unsqueeze(-1) * dk_peak).sum(dim=3) / wvs_s  # [B, K, qsc, D]
                    dk_c = torch.where(vis_s.unsqueeze(-1), dk_peak - dk_bar.unsqueeze(3), zeros_1)
                    k_spread_s = dk_peak.abs().amax(dim=3) if m_len > 0 else kp_s.new_zeros(kp_s.shape)
                    if dq is not None:
                        assert dq_qc_buf is not None
                        k_vis_mean = kp_s + dk_bar
                        dq_c = (wdg_s.unsqueeze(-1) * dk_c).sum(dim=3) + wn_dw_s * k_vis_mean
                        dq_s_val = dq_c * tau_d
                        dq_qc_buf[:, :, s0:s1, :] = dq_s_val
                        dq_l1_s = (
                            (wdg_s.abs().unsqueeze(-1) * dk_c.abs()).sum(dim=3)
                            + wn_dw_s.abs() * k_vis_mean.abs()
                            + (g_l1_s / wvs_s) * k_spread_s
                        ) * tau_d
                        dq_bad_s = (
                            u_sum * dq_l1_s > 1e-10 * dq_s_val.abs().clamp(min=1e-2)
                        ).any(dim=-1) | (~torch.isfinite(dq_s_val).all(dim=-1))
                        need_dec_qc[:, :, s0:s1] = need_dec_qc[:, :, s0:s1] | dq_bad_s
                    if dtau is not None:
                        assert dtau_qc_buf is not None
                        q_s = q_sl[:, :, s0:s1, :]
                        ds_peak = torch.where(vis_s, (q_s.unsqueeze(3) * dk_peak).sum(dim=-1), zeros_1)
                        ds_bar = (wm_s * ds_peak).sum(dim=-1, keepdim=True) / wvs_s
                        ds_c = torch.where(vis_s, ds_peak - ds_bar, zeros_1)
                        s_vis_mean = (q_s * kp_s).sum(dim=-1, keepdim=True) + ds_bar
                        dtau_s_val = (wdg_s * ds_c).sum(dim=-1, keepdim=True) + wn_dw_s * s_vis_mean
                        dtau_qc_buf[:, :, s0:s1, :] = dtau_s_val
                        s_spread_s = (
                            ds_peak.abs().amax(dim=-1, keepdim=True)
                            if m_len > 0
                            else s_vis_mean.new_zeros(s_vis_mean.shape)
                        )
                        dtau_l1_s = (
                            (wdg_s.abs() * ds_c.abs()).sum(dim=-1, keepdim=True)
                            + wn_dw_s.abs() * s_vis_mean.abs()
                            + (g_l1_s / wvs_s) * s_spread_s
                        )
                        dtau_bad_s = (
                            (u_sum * dtau_l1_s > 1e-10 * dtau_s_val.abs().clamp(min=1e-2)).squeeze(-1)
                            | (~torch.isfinite(dtau_s_val).squeeze(-1))
                        )
                        need_dec_qc[:, :, s0:s1] = need_dec_qc[:, :, s0:s1] | dtau_bad_s

            need_dec_qc = need_dec_qc & has_vis.squeeze(-1)
            any_dec = bool(need_dec_qc.any().item())
            if not any_dec:
                if dv is not None and do_sl is not None:
                    dv.add_(torch.matmul(w_m.transpose(-1, -2), do_sl))
                if dnull is not None:
                    dnull.sub_((w_null * dot_w).sum(dim=(0, 2), keepdim=True))
                if dk is not None:
                    dk.add_(torch.matmul((grad_scores * tau_d).transpose(-1, -2), q_sl))
                if dq is not None and dq_qc_buf is not None:
                    dq[:, :, q0:q1, :] = dq_qc_buf
                if dtau is not None and dtau_qc_buf is not None:
                    dtau.add_(dtau_qc_buf.sum(dim=(0, 2), keepdim=True))
            else:
                fp64_keep = (~need_dec_qc).unsqueeze(-1)  # [B, K, qc, 1]
                if dv is not None and do_sl is not None:
                    w_m_keep = torch.where(fp64_keep, w_m, zeros_1)
                    dv.add_(torch.matmul(w_m_keep.transpose(-1, -2), do_sl))
                if dnull is not None:
                    dn_keep = torch.where(fp64_keep, w_null * dot_w, zeros_1)
                    dnull.sub_(dn_keep.sum(dim=(0, 2), keepdim=True))
                if dk is not None:
                    gs_keep = torch.where(fp64_keep, grad_scores * tau_d, zeros_1)
                    dk.add_(torch.matmul(gs_keep.transpose(-1, -2), q_sl))
                if dq is not None and dq_qc_buf is not None:
                    dq[:, :, q0:q1, :] = torch.where(fp64_keep, dq_qc_buf, zeros_1)
                if dtau is not None and dtau_qc_buf is not None:
                    dt_keep = torch.where(fp64_keep, dtau_qc_buf, zeros_1)
                    dtau.add_(dt_keep.sum(dim=(0, 2), keepdim=True))

                bad_coords = need_dec_qc.nonzero(as_tuple=False).tolist()
                for bi, ki, qi in bad_coords:
                    dq_r, dk_r, dv_r, dtau_r, dnull_r = _dense_backward_row_decimal80(
                        q_sl[bi, ki, qi],
                        k_d[bi, ki],
                        v_d[bi, ki],
                        vis_q[bi, ki, qi],
                        (do_sl[bi, ki, qi] if do_sl is not None else None),
                        (dw_sl[bi, ki, qi] if dw_sl is not None else None),
                        float(tau_d[0, ki, 0, 0].item()),
                        float(null_l_d[0, ki, 0, 0].item()),
                        need_dq=(dq is not None),
                        need_dk=(dk is not None),
                        need_dv=(dv is not None and do_sl is not None),
                        need_dtau=(dtau is not None),
                        need_dnull=(dnull is not None),
                    )
                    if dq is not None and dq_r is not None:
                        dq[bi, ki, q0 + qi, :] = torch.tensor(dq_r, device=dq.device, dtype=torch.float64)
                    if dk is not None and dk_r is not None:
                        for mi, vec in dk_r:
                            dk[bi, ki, mi, :].add_(torch.tensor(vec, device=dk.device, dtype=torch.float64))
                    if dv is not None and dv_r is not None:
                        for mi, vec in dv_r:
                            dv[bi, ki, mi, :].add_(torch.tensor(vec, device=dv.device, dtype=torch.float64))
                    if dtau is not None:
                        dtau[0, ki, 0, 0].add_(dtau_r)
                    if dnull is not None:
                        dnull[0, ki, 0, 0].add_(dnull_r)

        # R8-B5 + R9-B5 FIX: Validate BOTH FP64 derivatives AND direct casts into original input dtypes!
        dq_out = None
        if dq is not None:
            if not bool(torch.isfinite(dq).all().item()):
                raise ValueError("Dense retrieval backward overflowed FP64 derivative domain (dq)")
            dq_out = dq.permute(0, 2, 1, 3).to(ctx.q_dtype)
            if not bool(torch.isfinite(dq_out).all().item()):
                raise ValueError("Dense retrieval backward overflowed destination dtype derivative domain (dq)")
        dk_out = None
        if dk is not None:
            if not bool(torch.isfinite(dk).all().item()):
                raise ValueError("Dense retrieval backward overflowed FP64 derivative domain (dk)")
            dk_out = dk.permute(0, 2, 1, 3).to(ctx.k_dtype)
            if not bool(torch.isfinite(dk_out).all().item()):
                raise ValueError("Dense retrieval backward overflowed destination dtype derivative domain (dk)")
        dv_out = None
        if dv is not None:
            if not bool(torch.isfinite(dv).all().item()):
                raise ValueError("Dense retrieval backward overflowed FP64 derivative domain (dv)")
            dv_out = dv.permute(0, 2, 1, 3).to(ctx.v_dtype)
            if not bool(torch.isfinite(dv_out).all().item()):
                raise ValueError("Dense retrieval backward overflowed destination dtype derivative domain (dv)")
        dlt_out = None
        if dtau is not None:
            dlt_64 = torch.where(
                tau_in_range,
                (dtau * tau_d).reshape(k_r),
                torch.zeros(k_r, device=dtau.device, dtype=torch.float64),
            )
            if not bool(torch.isfinite(dlt_64).all().item()):
                raise ValueError("Dense retrieval backward overflowed FP64 derivative domain (log_tau)")
            dlt_out = dlt_64.to(ctx.lt_dtype)
            if not bool(torch.isfinite(dlt_out).all().item()):
                raise ValueError("Dense retrieval backward overflowed destination dtype derivative domain (log_tau)")
        dnl_out = None
        if dnull is not None:
            dnl_64 = torch.where(
                null_in_range,
                dnull.reshape(k_r),
                torch.zeros(k_r, device=dnull.device, dtype=torch.float64),
            )
            if not bool(torch.isfinite(dnl_64).all().item()):
                raise ValueError("Dense retrieval backward overflowed FP64 derivative domain (null_logit)")
            dnl_out = dnl_64.to(ctx.nl_dtype)
            if not bool(torch.isfinite(dnl_out).all().item()):
                raise ValueError("Dense retrieval backward overflowed destination dtype derivative domain (null_logit)")
        return dq_out, dk_out, dv_out, dlt_out, dnl_out, None, None, None, None, None


def _eval_exact_tile_terms_stable(
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    w_c: torch.Tensor,
    log_w_c: torch.Tensor,
    q64: torch.Tensor,
    tau_f: float,
) -> tuple[tuple[float, float, float], torch.Tensor]:
    """Strictly positive-denominator, cancellation-aware-numerator, prescaled-payload compensated
    `_DDShift` tile reduction `(dd_mass, a_unit)` — simultaneously resolves:
      - `Part6-B4` (`omega=[2e-16, 1], tau=40` -> exact `0.9592477570927606`),
      - `R2-B6` (`omega=[1e180, 1e-180], tau=746` & 2-tile `[1e-250, 2e-250], tau=1e18`),
      - `R2-B7` (`v=1e-250, w=1e-90, tau=0` -> exact `5e-251`),
      - `R2-B8` (`tau=1e-200, k=v=[1, -1]` -> exact `6.666666666666666e-201`)!
    """
    scores = tau_f * (k_c @ q64)  # [m_c]
    if not bool(torch.isfinite(scores).all().item()):
        return _DDInf, torch.full_like(v_c[0], float("nan"))
    s_peak = float(scores.max().item())
    ds = scores - s_peak          # <= 0.0, exact even at s_peak = 1e18!
    lw_peak = float(log_w_c.max().item())
    dlw = log_w_c - lw_peak       # <= 0.0, exact even for subnormal w_c = 5e-324!

    # Prescale payloads so `w * v` NEVER underflows even when `v = 1e-250, w = 1e-90` (R2-B7!)
    # Use tensor denominators so subnormal `5e-324` never triggers CUDA `tensor * (1/5e-324)` -> `NaN`!
    v_scale_t = v_c.abs().max() if v_c.numel() > 0 else torch.zeros((), device=v_c.device, dtype=torch.float64)
    v_scale = float(v_scale_t.item())
    v_s = (v_c / v_scale_t) if (v_scale > 0.0 and math.isfinite(v_scale)) else v_c

    ds_min = float(ds.min().item())
    w_peak_t = w_c.max()
    w_peak = float(w_peak_t.item())
    w_ratio = w_c / w_peak_t  # Direct prescaled ratio (0-ULP parity with `_prescaled_weighted_mean`; fixes R3-B9!)
    if ds_min >= -1e-4:
        # Tiny score spread (`tau=1e-200`, `tau=0`, nearly-equal large `omega=1e230`, etc.):
        # use exact `w_ratio = w_c / w_peak` directly (avoiding `log(1e230) - log(1e230)` cancellation!)
        # AND exact `expm1(ds)` in numerator so signed tiny differences are preserved (R2-B8 + R3-B9!)
        ew_pos = w_ratio * torch.exp(ds)      # strictly non-negative, peak == 1.0 -> ZERO cancellation!
        z_rel_t = ew_pos.sum()
        z_rel = float(z_rel_t.item())
        a_num_s = (w_ratio @ v_s) + ((w_ratio * torch.expm1(ds)) @ v_s)
        a_unit = (a_num_s / z_rel_t) * v_scale_t if (v_scale > 0.0 and math.isfinite(v_scale)) else torch.zeros_like(v_c[0])
        # Use exact `math.frexp(w_peak)` via `_dd_mul_pos` to avoid `math.log(1e-250)` 53-bit truncation!
        dd_mass = _dd_mul_pos(_dd_norm((s_peak, 0.0, z_rel)), w_peak)
        return dd_mass, a_unit

    # General / large score spread: preserve full 53-bit relative prior precision when `w_ratio >= 1e-100`,
    # and keep log-space accuracy when `w_ratio < 1e-100` (e.g. `omega=[1e180, 1e-180]`, `tau=746`)!
    dlw_eff = torch.where(w_ratio >= 1e-100, torch.log(w_ratio.clamp_min(1e-300)), dlw)
    comb = ds + dlw_eff
    c_max = float(comb.max().item())
    ew = torch.exp(comb - c_max)
    z_rel_t = ew.sum()
    z_rel = float(z_rel_t.item())
    a_unit = ((ew @ v_s) / z_rel_t) * v_scale_t if (v_scale > 0.0 and math.isfinite(v_scale)) else torch.zeros_like(v_c[0])
    dd_mass = _dd_scale_log(_dd_mul_pos(_dd_norm((s_peak, 0.0, z_rel)), w_peak), c_max)
    return dd_mass, a_unit


def _u_to_dd_term(u_f: float) -> tuple[float, float, float]:
    """Represent positive `u_f` as jointly-normalized `_DDShift` (exact even at `5e-324` & `1e300`!)."""
    return _dd_norm((0.0, 0.0, u_f))


@torch.no_grad()
def _prepare_query_and_rails_stable(
    index: dict[str, Any],
    q: torch.Tensor,
    tau: float,
    u: float,
    m_bound: float | None,
    rail_k: torch.Tensor | None,
    rail_v: torch.Tensor | None,
    rail_w: torch.Tensor | None,
    *,
    require_m_bound: bool = False,
) -> tuple[torch.Tensor, float, float, float, float, tuple[float, float, float] | None, torch.Tensor | None]:
    """Validate & prepare `(q64, q_norm, tau_f, u_f, m_f, rail_dd, rail_a_unit)` with strict bool checks
    (R2-B13), prescaled norms (Part6-B2), and cancellation-free rail reduction (Part6-B4 + R2-B8!).
    """
    tau_f = _validate_nonneg_float(tau, "tau")
    u_f = _validate_pos_float(u, "u")
    if require_m_bound and m_bound is None:
        raise ValueError("m_bound is required and cannot be None")
    if m_bound is not None:
        m_f = _validate_nonneg_float(m_bound, "m_bound")
    else:
        m_f = 0.0

    _ensure_index_cached_stats(index)
    _verify_bound_index_summaries(index)

    # R7-B2 FIX: Sync with vision_chord_v67.py R7 (9-tuple return + explicit require_m_bound); keep zero-scan
    # by letting lines 1182-1204 enforce m_bound against registered O(1) index["max_v_norm_safe"]!
    q64, *_ = vis67.Adaptive3TierVisualMemory._validate_rail_and_query(
        index, q, tau_f, u_f, None, 0.0, None, None, None, require_m_bound=False
    )
    q_norm = _safe_norm_scalar_fp64(q64)
    dk, dv = int(index["dk"]), int(index["dv"])

    if m_bound is not None:
        max_v_safe = float(index["max_v_norm_safe"])
        if max_v_safe > m_f:
            raise ValueError(
                f"Payload norm bound violated: max ||v_i||_2 = {max_v_safe} > m_bound = {m_f}"
            )

    rail_dd: tuple[float, float, float] | None = None
    rail_a_unit: torch.Tensor | None = None
    if rail_k is not None or rail_v is not None:
        if rail_k is None or rail_v is None:
            raise ValueError("rail_k and rail_v must both be provided when including rail memory")
        rk = rail_k.detach().double().contiguous().clone()
        rv = rail_v.detach().double().contiguous().clone()
        if rk.ndim != 2 or rv.ndim != 2 or rk.size(0) != rv.size(0) or rk.size(1) != dk or rv.size(1) != dv:
            raise ValueError("rail_k / rail_v shape mismatch with index")
        if (not bool(torch.isfinite(rk).all().item())) or (not bool(torch.isfinite(rv).all().item())):
            raise ValueError("rail_k or rail_v contains nonfinite values")
        nr = int(rk.size(0))
        if nr > 0:
            if rail_w is None:
                rw = torch.ones(nr, device=rk.device, dtype=torch.float64)
            else:
                rw = rail_w.detach().double().contiguous().clone()
                if rw.ndim != 1 or rw.size(0) != nr or (not bool(torch.isfinite(rw).all().item())) or (not bool((rw > 0.0).all().item())):
                    raise ValueError("rail_w must be finite and strictly positive")
            if m_bound is not None:
                rmax = float(_safe_vec_norm_fp64(rv, dim=-1).max().item())
                if rmax > m_f:
                    raise ValueError(f"Rail payload norm {rmax} exceeds m_bound {m_f}")
            rail_dd, rail_a_unit = _eval_exact_tile_terms_stable(rk, rv, rw, torch.log(rw), q64, tau_f)

    return q64, q_norm, tau_f, u_f, m_f, rail_dd, rail_a_unit


@torch.no_grad()
def _stable_dense_oracle_fp64(
    index: dict[str, Any],
    q: torch.Tensor,
    *,
    tau: float,
    u: float,
    rail_k: torch.Tensor | None = None,
    rail_v: torch.Tensor | None = None,
    rail_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compensated jointly-normalized, cancellation-free, subnormal-safe, `tau=1e18`/`tau=1e-200`-safe
    exact FP64 dense oracle (fixes Part6-B4 + R2-B6 + R2-B7 + R2-B8!).
    """
    q64, _, tau_f, u_f, _, rail_dd, rail_a_unit = _prepare_query_and_rails_stable(
        index, q, tau, u, None, rail_k, rail_v, rail_w, require_m_bound=False
    )
    dv = int(index["dv"])
    device = index["device"]
    u_dd = _u_to_dd_term(u_f)
    k_tiles = len(index["tiles"])
    if k_tiles == 0 and rail_dd is None:
        return torch.zeros(dv, device=device, dtype=torch.float64)

    tile_dds: list[tuple[float, float, float]] = []
    tile_a_units: list[torch.Tensor] = []
    for idx_c in range(k_tiles):
        _verify_bound_index_fine_tile(index, idx_c)
        dd_c, au_c = _eval_exact_tile_terms_stable(
            index["fine_k"][idx_c],
            index["fine_v"][idx_c],
            index["fine_w"][idx_c],
            index["fine_log_w"][idx_c],
            q64,
            tau_f,
        )
        tile_dds.append(dd_c)
        tile_a_units.append(au_c)

    all_terms = [u_dd] + ([rail_dd] if rail_dd is not None else []) + tile_dds
    dd_tot = _dd_sum(all_terms)
    y = torch.zeros(dv, device=device, dtype=torch.float64)
    if rail_dd is not None and rail_a_unit is not None:
        y = y + _dd_ratio(rail_dd, dd_tot) * rail_a_unit
    for dd_c, au in zip(tile_dds, tile_a_units):
        y = y + _dd_ratio(dd_c, dd_tot) * au
    return y


@torch.no_grad()
def _stable_dense_oracle_from_tensors_fp64(
    k_fine: torch.Tensor,          # [P, dk]
    v_fine: torch.Tensor,          # [P, dv]
    q: torch.Tensor,               # [dk]
    *,
    tau: float,
    u: float,
    tile_ids: torch.Tensor | None = None,
    omega: torch.Tensor | None = None,
    rail_k: torch.Tensor | None = None,
    rail_v: torch.Tensor | None = None,
    rail_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Direct live-tensor FP64 dense oracle (100% independent of any prebuilt index cache; fixes R9-B3!).

    When `tile_ids` is provided, reduces live tensors using the same canonical sorted tile partition
    as `_stable_dense_oracle_fp64` so all-open tile retrieval achieves exact 0.0 bitwise parity while
    reading exclusively from the live tensors (never touching `prebuilt_indices`).
    """
    q64 = q.detach().double().contiguous()
    kf64 = k_fine.detach().double().contiguous().to(device=q64.device)
    vf64 = v_fine.detach().double().contiguous().to(device=q64.device)
    dv = int(vf64.size(-1))
    device = q64.device
    tau_f = _validate_nonneg_float(tau, "tau")
    u_f = _validate_pos_float(u, "u")
    u_dd = _u_to_dd_term(u_f)

    terms: list[tuple[float, float, float]] = [u_dd]
    weighted_terms: list[tuple[tuple[float, float, float], torch.Tensor]] = []
    if rail_k is not None and rail_v is not None and rail_k.size(0) > 0:
        rk64 = rail_k.detach().double().contiguous().to(device=device)
        rv64 = rail_v.detach().double().contiguous().to(device=device)
        rw64 = (
            torch.ones(rk64.size(0), device=device, dtype=torch.float64)
            if rail_w is None
            else rail_w.detach().double().contiguous().to(device=device)
        )
        dd_r, au_r = _eval_exact_tile_terms_stable(rk64, rv64, rw64, torch.log(rw64), q64, tau_f)
        terms.append(dd_r)
        weighted_terms.append((dd_r, au_r))
    if kf64.size(0) > 0:
        wf = (
            torch.ones(kf64.size(0), device=device, dtype=torch.float64)
            if omega is None
            else omega.detach().double().contiguous().to(device=device)
        )
        lwf = torch.log(wf)
        if tile_ids is not None:
            tids_l = tile_ids.detach().long().to(device=device)
            for tid_val in torch.unique(tids_l, sorted=True).tolist():
                mask = tids_l == int(tid_val)
                dd_c, au_c = _eval_exact_tile_terms_stable(
                    kf64[mask], vf64[mask], wf[mask], lwf[mask], q64, tau_f
                )
                terms.append(dd_c)
                weighted_terms.append((dd_c, au_c))
        else:
            dd_f, au_f = _eval_exact_tile_terms_stable(kf64, vf64, wf, lwf, q64, tau_f)
            terms.append(dd_f)
            weighted_terms.append((dd_f, au_f))

    dd_tot = _dd_sum(terms)
    y = torch.zeros(dv, device=device, dtype=torch.float64)
    for dd_c, au_c in weighted_terms:
        y = y + _dd_ratio(dd_c, dd_tot) * au_c
    return y


class _ConcurrentDriftRetry(Exception):
    """Internal control-flow signal for transactional retry on concurrent parameter/memory mutation (R9-B2/R9-B3)."""


def _tensors_match_snapshots(
    live_ts: Sequence[torch.Tensor | None],
    snaps: Sequence[torch.Tensor | None],
) -> bool:
    if len(live_ts) != len(snaps):
        return False
    for lt, snap in zip(live_ts, snaps):
        if (lt is None) != (snap is None):
            return False
        if lt is not None and snap is not None:
            if lt.dtype != snap.dtype or lt.device != snap.device or lt.shape != snap.shape:
                return False
            if not torch.equal(lt.detach(), snap):
                return False
    return True


def _dense_retrieve_fp64(
    q_norm: torch.Tensor,         # [B, Q, K, d_m]
    k_mem: torch.Tensor,          # [B, M, K, d_m]
    v_mem: torch.Tensor,          # [B, M, K, d_m]
    vis_mask: torch.Tensor,       # [B, Q, M]
    log_tau: torch.Tensor,        # [K]
    null_logit: torch.Tensor,     # [K]
    *,
    need_weights: bool = False,
    mem_nonfin_bm: torch.Tensor | None = None,
    fp32_io_parity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable FP64 dense retrieval with separate `(row_max, z)` backward & derivative-domain checks (B7 + R7-B8 + R8-B5 + R8-B7!).

    When `fp32_io_parity=True`, mirrors `SemanticEvidenceHeadV66.retrieve_dense`'s exact FP32 input/output
    rounding (`k_mem.float()`, `v_mem.float()`, `out_d.to(torch.float32)`) while keeping FP64 backward
    and exact `(row_max, z)` weight reconstruction!
    """
    b, q_len, k_r, d_m = q_norm.shape
    m_len = k_mem.size(1)
    out_dt = torch.float32 if fp32_io_parity else torch.float64
    if b == 0 or q_len == 0 or m_len == 0:
        return (
            q_norm.new_zeros((b, q_len, k_r, d_m), dtype=out_dt),
            q_norm.new_zeros((b, k_r, q_len, m_len), dtype=out_dt),
            q_norm.new_zeros((b, k_r, q_len), dtype=torch.bool),
        )
    with torch.no_grad():
        lt_det = log_tau.detach().float() if fp32_io_parity else log_tau.detach().double()
        tau_det = lt_det.clamp(-4.0, 4.0).exp().double().view(1, k_r, 1, 1)
        if fp32_io_parity:
            q_det = q_norm.detach() if q_norm.dtype == torch.float64 else q_norm.detach().float().double()
            k_f32_det = k_mem.detach().float()
            v_f32_det = v_mem.detach().float()
            q_fin_bqk = torch.isfinite(q_det).all(dim=-1) & torch.isfinite(q_det.float()).all(dim=-1)
            rec_fin_bmk = torch.isfinite(k_f32_det).all(dim=-1) & torch.isfinite(v_f32_det).all(dim=-1)
            k_det = k_f32_det.double()
        else:
            q_det = q_norm.detach().double()
            k_det = k_mem.detach().double()
            v_det = v_mem.detach().double()
            q_fin_bqk = torch.isfinite(q_det).all(dim=-1)  # [B, Q, K]
            rec_fin_bmk = torch.isfinite(k_det).all(dim=-1) & torch.isfinite(v_det).all(dim=-1)  # [B, M, K]

        if mem_nonfin_bm is not None:
            rec_fin_bmk = rec_fin_bmk & (~mem_nonfin_bm.bool()).unsqueeze(-1)
        rec_fin_bkm = rec_fin_bmk.permute(0, 2, 1)  # [B, K, M]

        vis_b = vis_mask.bool()
        q_fin_bkq = q_fin_bqk.permute(0, 2, 1)  # [B, K, Q]
        q_bad_bkq = (vis_b.unsqueeze(1) & (~rec_fin_bkm).unsqueeze(2)).any(dim=-1) | (~q_fin_bkq)
        vis_eff = vis_b.unsqueeze(1) & rec_fin_bkm.unsqueeze(2)  # [B, K, Q, M]

        q_d_det = torch.where(q_fin_bkq.unsqueeze(-1), q_det.permute(0, 2, 1, 3), torch.zeros(1, device=q_det.device, dtype=torch.float64))
        k_d_det = torch.where(rec_fin_bkm.unsqueeze(-1), k_det.permute(0, 2, 1, 3), torch.zeros(1, device=k_det.device, dtype=torch.float64))

        # R7-B8 FIX: Check visible-score finiteness BEFORE row_max subtraction (preventing `inf - inf = NaN`!)
        s_raw_det = torch.matmul(q_d_det, k_d_det.transpose(-1, -2))
        s_scaled_det = tau_det * s_raw_det
        vis_score_bad = (vis_eff & (~torch.isfinite(s_scaled_det))).any(dim=-1)  # [B, K, Q]
        q_bad_bkq = q_bad_bkq | vis_score_bad
        row_score_ok = ~vis_score_bad  # [B, K, Q]
        q_row_ok_bkq = q_fin_bkq & row_score_ok
        vis_safe = vis_eff & row_score_ok.unsqueeze(-1)

        # R8-B5 FIX: Check derivative-domain finiteness (`tau * k` on active visible records) when grad is enabled!
        if torch.is_grad_enabled():
            vis_any_km = vis_safe.any(dim=2)  # [B, K, M]
            if bool(vis_any_km.any().item()):
                tau_k_fin = torch.isfinite(tau_det * k_d_det).all(dim=-1)  # [B, K, M]
                if bool((vis_any_km & (~tau_k_fin)).any().item()):
                    raise ValueError(
                        "Visible key * tau overflows FP64 derivative domain during differentiable dense retrieval (R8-B5!)"
                    )

    # R9-B5 FIX: Pass raw-dtype `(q_norm, k_mem, v_mem, log_tau, null_logit)` directly into `_StableDenseRetrievalFn`
    # so backward accumulates in FP64 all the way to original destination dtypes with post-cast finiteness checks!
    out_raw, w_raw = _StableDenseRetrievalFn.apply(
        q_norm, k_mem, v_mem, log_tau, null_logit, vis_safe, rec_fin_bmk, q_row_ok_bkq,
        bool(need_weights), bool(fp32_io_parity),
    )
    out_ok = row_score_ok & torch.isfinite(out_raw).all(dim=-1)
    if need_weights and w_raw.numel() > 0:
        out_ok = out_ok & torch.isfinite(w_raw).all(dim=-1)
    q_bad_bkq = q_bad_bkq | (~out_ok)
    out_clean = torch.where(out_ok.unsqueeze(-1), out_raw, torch.zeros_like(out_raw))
    out_d = out_clean.permute(0, 2, 1, 3)  # [B, Q, K, d_m]
    w_out = (
        torch.where(out_ok.unsqueeze(-1), w_raw, torch.zeros_like(w_raw))
        if (need_weights and w_raw.numel() > 0)
        else q_norm.new_empty((0,), dtype=out_dt)
    )
    return out_d, w_out, q_bad_bkq


def _new_tensor_checksum():
    return hashlib.sha256()


def _tensor_digest_fp64(t: torch.Tensor) -> bytes:
    """Fast deterministic tensor checksum of FP64 shape + contents."""
    h = _new_tensor_checksum()
    h.update(b"f64:" + repr(tuple(t.shape)).encode("ascii"))
    t_cpu = t.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if t_cpu.numel() > 0:
        h.update(t_cpu.view(torch.uint8).numpy().tobytes())
    return h.digest()


def _tensor_digest_int64(t: torch.Tensor) -> bytes:
    """Exact raw int64 tensor checksum (immune to FP64 2^53 truncation; fixes R2-B10!)."""
    h = _new_tensor_checksum()
    h.update(b"i64:" + repr(tuple(t.shape)).encode("ascii"))
    t_cpu = t.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if t_cpu.numel() > 0:
        h.update(t_cpu.view(torch.uint8).numpy().tobytes())
    return h.digest()


# Private immutable consistency registry for bound visual indices (fixes R2-B10 + Adv #6!).
# Stores private detached clones of Tier-0/Tier-1 summaries (O(K_tiles), zero fine-record access!)
# and per-tile tensor checksums of fine tensors verified lazily ONLY when each tile is opened,
# with automatic weakref.finalize cleanup when the index dict is garbage-collected!
_INDEX_CONSISTENCY_REGISTRY: dict[int, dict[str, Any]] = {}
_INDEX_CONSISTENCY_COUNTER: int = 0


class _IndexCacheGuard:
    """Weakref-finalized tag holder so `_INDEX_CONSISTENCY_REGISTRY` never leaks memory (Adv #6!)."""

    __slots__ = ("tag", "__weakref__")

    def __init__(self, tag: int):
        self.tag = tag


def _digest_fine_tile(k_c: torch.Tensor, v_c: torch.Tensor, w_c: torch.Tensor, lw_c: torch.Tensor) -> bytes:
    h = _new_tensor_checksum()
    h.update(_tensor_digest_fp64(k_c))
    h.update(_tensor_digest_fp64(v_c))
    h.update(_tensor_digest_fp64(w_c))
    h.update(_tensor_digest_fp64(lw_c))
    return h.digest()


def _register_index_consistency(idx: dict[str, Any], input_checksum: bytes) -> None:
    global _INDEX_CONSISTENCY_COUNTER
    _INDEX_CONSISTENCY_COUNTER += 1
    tag = _INDEX_CONSISTENCY_COUNTER
    root = idx.get("root")
    root_snap = None
    if root is not None:
        root_snap = {
            "kbar0_safe": root["kbar0_safe"].detach().clone(),
            "vmean0_safe": root["vmean0_safe"].detach().clone(),
            "r0_safe": float(root["r0_safe"]),
            "w0_dd": tuple(root["w0_dd"]),
        }
    tile_snaps = []
    fine_checksums = []
    for ci, td in enumerate(idx["tiles"]):
        tile_snaps.append({
            "tid": int(td["tid"]),
            "kbar_safe": td["kbar_safe"].detach().clone(),
            "kv8_safe": td["kv8_safe"].detach().clone(),
            "vmean_safe": td["vmean_safe"].detach().clone(),
            "kbar_norm": float(td["kbar_norm"]),
            "delta_c_safe": float(td["delta_c_safe"]),
            "w_dd": tuple(td["w_dd"]),
            "w_eff_sum": float(td["w_eff_sum"]),
            "use_cov_eff": bool(td["use_cov_eff"]),
            "cov_eff": None if td.get("cov_eff") is None else td["cov_eff"].detach().clone(),
            "cov_eff_log_scale": float(td.get("cov_eff_log_scale", 0.0)),
            "b_fac": None if td.get("b_fac") is None else td["b_fac"].detach().clone(),
            "a_fac": None if td.get("a_fac") is None else td["a_fac"].detach().clone(),
            "cov": None if td.get("cov") is None else td["cov"].detach().clone(),
            "vsum": td["vsum"].detach().clone(),
            "w_sum": float(td["w_sum"]),
            "eta_r_dd": tuple(td["eta_r_dd"]),
            "cov_spec_ub_dd": tuple(td["cov_spec_ub_dd"]),
        })
        fine_checksums.append(_digest_fine_tile(
            idx["fine_k"][ci], idx["fine_v"][ci], idx["fine_w"][ci], idx["fine_log_w"][ci]
        ))
    guard = _IndexCacheGuard(tag)
    weakref.finalize(guard, _INDEX_CONSISTENCY_REGISTRY.pop, tag, None)
    _INDEX_CONSISTENCY_REGISTRY[tag] = {
        "index_id": id(idx),
        "guard_ref": weakref.ref(guard),
        "input_checksum": input_checksum,
        "p_cnt": int(idx["p_cnt"]),
        "dk": int(idx["dk"]),
        "dv": int(idx["dv"]),
        "use_first_order": bool(idx["use_first_order"]),
        "low_rank": idx["low_rank"],
        "has_k_v8": bool(idx["has_k_v8"]),
        "r_k_max": float(idx["r_k_max"]),
        "max_v_norm_safe": float(idx["max_v_norm_safe"]),
        "fp32_exact_kv": bool(idx.get("fp32_exact_kv", False)),
        "unit_priors": bool(idx.get("unit_priors", False)),
        "root_snap": root_snap,
        "tile_snaps": tile_snaps,
        "fine_checksums": fine_checksums,
    }
    idx["_cache_consistency_tag"] = tag
    idx["_cache_consistency_guard"] = guard


def _verify_bound_index_summaries(idx: dict[str, Any]) -> bool:
    """Verify Tier-0/Tier-1 summaries of a bound index against immutable private clones (ZERO fine access; R2-B10 + R4-B6!).

    Returns `True` iff `idx` is a registered bound index, `False` for raw unbound indices.
    """
    tag = idx.get("_cache_consistency_tag")
    if tag is None:
        return False
    rec = _INDEX_CONSISTENCY_REGISTRY.get(tag)
    if rec is None or rec["index_id"] != id(idx) or idx.get("_cache_consistency_guard") is not rec["guard_ref"]():
        raise ValueError("Bound index cache consistency tag is invalid or mismatched")
    if (
        int(idx["p_cnt"]) != rec["p_cnt"]
        or int(idx["dk"]) != rec["dk"]
        or int(idx["dv"]) != rec["dv"]
        or bool(idx["use_first_order"]) != rec["use_first_order"]
        or idx["low_rank"] != rec["low_rank"]
        or bool(idx["has_k_v8"]) != rec["has_k_v8"]
        or float(idx["r_k_max"]) != rec["r_k_max"]
        or float(idx["max_v_norm_safe"]) != rec["max_v_norm_safe"]
        or bool(idx.get("fp32_exact_kv", False)) != rec["fp32_exact_kv"]
        or bool(idx.get("unit_priors", False)) != rec["unit_priors"]
        or idx.get("binding_digest") != rec["input_checksum"]
    ):
        raise ValueError("Bound index metadata was mutated after construction")
    rs = rec["root_snap"]
    root = idx.get("root")
    if (rs is None) != (root is None):
        raise ValueError("Bound index root was mutated after construction")
    if rs is not None and root is not None:
        if (
            (not torch.equal(root["kbar0_safe"], rs["kbar0_safe"]))
            or (not torch.equal(root["vmean0_safe"], rs["vmean0_safe"]))
            or float(root["r0_safe"]) != rs["r0_safe"]
            or tuple(root["w0_dd"]) != rs["w0_dd"]
        ):
            raise ValueError("Bound index Tier-0 root summary was mutated after construction")
    tiles = idx["tiles"]
    if len(tiles) != len(rec["tile_snaps"]):
        raise ValueError("Bound index tile count was mutated after construction")
    for td, ts in zip(tiles, rec["tile_snaps"]):
        if (
            int(td["tid"]) != ts["tid"]
            or (not torch.equal(td["kbar_safe"], ts["kbar_safe"]))
            or (not torch.equal(td["kv8_safe"], ts["kv8_safe"]))
            or (not torch.equal(td["vmean_safe"], ts["vmean_safe"]))
            or float(td["kbar_norm"]) != ts["kbar_norm"]
            or float(td["delta_c_safe"]) != ts["delta_c_safe"]
            or tuple(td["w_dd"]) != ts["w_dd"]
            or float(td["w_eff_sum"]) != ts["w_eff_sum"]
            or bool(td["use_cov_eff"]) != ts["use_cov_eff"]
            or float(td.get("cov_eff_log_scale", 0.0)) != ts["cov_eff_log_scale"]
            or tuple(td["eta_r_dd"]) != ts["eta_r_dd"]
            or tuple(td["cov_spec_ub_dd"]) != ts["cov_spec_ub_dd"]
            or float(td["w_sum"]) != ts["w_sum"]
            or (not torch.equal(td["vsum"], ts["vsum"]))
        ):
            raise ValueError(f"Bound index Tier-1 tile {ts['tid']} summary was mutated after construction")
        for tk in ("cov_eff", "b_fac", "a_fac", "cov"):
            tv = td.get(tk)
            sv = ts[tk]
            if (tv is None) != (sv is None):
                raise ValueError(f"Bound index tile {ts['tid']} factor {tk} was mutated after construction")
            if tv is not None and sv is not None and (not torch.equal(tv, sv)):
                raise ValueError(f"Bound index tile {ts['tid']} factor {tk} contents were mutated after construction")
    return True


def _verify_bound_index_fine_tile(idx: dict[str, Any], tile_pos: int) -> None:
    """Lazily verify ONLY opened tile `tile_pos` fine tensors against immutable tensor checksum (R2-B10!)."""
    tag = idx.get("_cache_consistency_tag")
    if tag is None:
        return
    rec = _INDEX_CONSISTENCY_REGISTRY.get(tag)
    if rec is None or rec["index_id"] != id(idx) or idx.get("_cache_consistency_guard") is not rec["guard_ref"]():
        raise ValueError("Bound index cache consistency tag is invalid or mismatched")
    dig = _digest_fine_tile(
        idx["fine_k"][tile_pos], idx["fine_v"][tile_pos], idx["fine_w"][tile_pos], idx["fine_log_w"][tile_pos]
    )
    if dig != rec["fine_checksums"][tile_pos]:
        raise ValueError(f"Bound index fine tile {tile_pos} was mutated after construction")


# ---------------- 2. Bound Lazy Index Builder, Local Jacobian & Direct Query-Ball Certificate ----------------

@torch.no_grad()
def _prescaled_weighted_mean(w_c: torch.Tensor, x_c: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Unconditionally weight- AND value-prescaled weighted mean `(mean, w_eff_sum, log_w_max)` (fixes R2-B7!)."""
    w_max_t = w_c.max()
    w_max = float(w_max_t.item())
    w_eff = w_c / w_max_t  # max == 1.0 ALWAYS, subnormal-safe IEEE tensor division on CUDA!
    w_eff_sum_t = w_eff.sum()
    w_eff_sum = float(w_eff_sum_t.item())
    w_prob = w_eff / w_eff_sum_t  # sum == 1.0
    x_scale_t = x_c.abs().max() if x_c.numel() > 0 else torch.zeros((), device=x_c.device, dtype=torch.float64)
    x_scale = float(x_scale_t.item())
    if x_scale > 0.0 and math.isfinite(x_scale):
        mean = (w_prob @ (x_c / x_scale_t)) * x_scale_t
    else:
        mean = torch.zeros_like(x_c[0])
    return mean, w_eff_sum, math.log(w_max)


@torch.no_grad()
def _populate_safe_index_stats(idx: dict[str, Any], *, force_recompute: bool = False) -> float:
    """Compute & cache unconditionally prescaled key/payload/tile/root stats on `idx` (B11 + Part6-B2 + R2-B7 + R3-B2!).

    When `force_recompute=True` (used for raw unbound indices on every call), rebuilds ALL
    summaries, `fine_log_w`, and `use_cov_eff` covariance stats from live `fine_k/v/w`, ignoring
    any stale or mutated cached summary fields on `idx` (fixes R3-B2!).
    """
    dk = int(idx["dk"])
    dv = int(idx["dv"])
    tiles = idx["tiles"]
    k_tiles = len(tiles)
    r_k_max = 0.0
    max_v_safe = 0.0

    if k_tiles > 0:
        if len(idx["fine_k"]) != k_tiles or len(idx["fine_v"]) != k_tiles or len(idx["fine_w"]) != k_tiles:
            raise ValueError("Index fine_k/fine_v/fine_w list lengths mismatch tiles count")
        for ci in range(k_tiles):
            k7_c = idx["fine_k"][ci]
            v_c = idx["fine_v"][ci]
            w_c = idx["fine_w"][ci]
            if k7_c.ndim != 2 or v_c.ndim != 2 or w_c.ndim != 1:
                raise ValueError(f"Tile {ci} fine tensors have invalid rank")
            if k7_c.size(0) == 0 or k7_c.size(0) != v_c.size(0) or k7_c.size(0) != w_c.size(0):
                raise ValueError(f"Tile {ci} fine tensors have empty or mismatched record count")
            if k7_c.size(1) != dk or v_c.size(1) != dv:
                raise ValueError(f"Tile {ci} fine tensors have dimension mismatch vs (dk={dk}, dv={dv})")
            if (
                (not bool(torch.isfinite(k7_c).all().item()))
                or (not bool(torch.isfinite(v_c).all().item()))
                or (not bool(torch.isfinite(w_c).all().item()))
                or bool((w_c <= 0.0).any().item())
            ):
                raise ValueError(f"Tile {ci} fine_k/fine_v/fine_w contains nonfinite or non-positive weights")
        k_all = torch.cat(idx["fine_k"], dim=0)
        v_all = torch.cat(idx["fine_v"], dim=0)
        w_all = torch.cat(idx["fine_w"], dim=0)
        idx["fp32_exact_kv"] = bool(
            torch.equal(k_all, k_all.float().double()) and torch.equal(v_all, v_all.float().double())
        )
        idx["unit_priors"] = bool(torch.equal(w_all, torch.ones_like(w_all)))
        # R8 Adv A2 FIX: Use outward-rounded vector norms unconditionally (exact 0-bump for single-nonzero vectors,
        # strict outward bound for multi-nonzero vectors like `[1., 2^-27]` so `m_bound=1.0` is never violated!).
        kn_vec = _safe_vec_norm_fp64(k_all, dim=-1, upper=True)
        vn_vec = _safe_vec_norm_fp64(v_all, dim=-1, upper=True)
        kn_all = float(kn_vec.max().item())
        vn_all = float(vn_vec.max().item())
        r_k_max = max(r_k_max, kn_all)
        max_v_safe = max(max_v_safe, vn_all)

        kbar0_safe, w_eff_tot, log_w_max_all = _prescaled_weighted_mean(w_all, k_all)
        vmean0_safe, _, _ = _prescaled_weighted_mean(w_all, v_all)
        r0_raw = float(_safe_vec_norm_fp64(k_all - kbar0_safe.unsqueeze(0), dim=-1).max().item())
        r0_err = _gamma(dk + 4, _EPS64) * (kn_all + _safe_norm_scalar_fp64(kbar0_safe))
        if force_recompute:
            r0_safe = _up(r0_raw + r0_err)
        else:
            r0_prev = float(idx["root"]["r0"])
            r0_safe = _up(max(r0_prev if (math.isfinite(r0_prev) and r0_prev >= 0.0) else 0.0, r0_raw + r0_err))
        idx["root"]["kbar0_safe"] = kbar0_safe
        idx["root"]["vmean0_safe"] = vmean0_safe
        idx["root"]["r0_safe"] = r0_safe
        idx["root"]["w0_dd"] = _dd_mul_pos(_dd_norm((0.0, 0.0, w_eff_tot)), float(w_all.max().item()))
    elif idx.get("root") is not None:
        idx["fp32_exact_kv"] = True
        idx["unit_priors"] = True
        idx["root"]["kbar0_safe"] = idx["root"]["kbar0"]
        idx["root"]["vmean0_safe"] = idx["root"]["vmean0"]
        idx["root"]["r0_safe"] = float(idx["root"]["r0"])
        idx["root"]["w0_dd"] = _DDZero

    for ci, td in enumerate(tiles):
        k7_c = idx["fine_k"][ci]
        v_c = idx["fine_v"][ci]
        w_c = idx["fine_w"][ci]
        # UNCONDITIONALLY prescale weights AND keys/values (fixes R2-B7: v=1e-250, w=1e-90!)
        kbar_safe, w_eff_sum, log_w_max_c = _prescaled_weighted_mean(w_c, k7_c)
        vmean_safe, _, _ = _prescaled_weighted_mean(w_c, v_c)
        w_max_t = w_c.max()
        w_eff_c = w_c / w_max_t

        kv8_safe = kbar_safe if (not idx["has_k_v8"]) else td["kv8"]
        dc_raw = float(_safe_vec_norm_fp64(k7_c - kv8_safe.unsqueeze(0), dim=-1).max().item())
        dc_err = _gamma(dk + 4, _EPS64) * (float(_safe_vec_norm_fp64(k7_c, dim=-1).max().item()) + _safe_norm_scalar_fp64(kv8_safe))
        if force_recompute:
            delta_c_safe = _up(dc_raw + dc_err)
        else:
            dc_prev = float(td["delta_c"])
            delta_c_safe = _up(max(dc_prev if (math.isfinite(dc_prev) and dc_prev >= 0.0) else 0.0, dc_raw + dc_err))

        td["kbar_safe"] = kbar_safe
        td["kv8_safe"] = kv8_safe
        td["vmean_safe"] = vmean_safe
        td["kbar_norm"] = _safe_norm_scalar_fp64(kbar_safe)
        td["delta_c_safe"] = delta_c_safe
        td["w_dd"] = _dd_mul_pos(_dd_norm((0.0, 0.0, w_eff_sum)), float(w_c.max().item()))
        td["w_eff_sum"] = w_eff_sum

        if idx["use_first_order"]:
            # Detect whether vision_chord_v67's unscaled vsum/cov suffered underflow or key-radius loss
            # (or force fresh prescaled recomputation on raw unbound indices to handle R3-B2 mutations!)
            v_scale_t = v_c.abs().max() if v_c.numel() > 0 else torch.zeros((), device=v_c.device, dtype=torch.float64)
            k_scale_t = k7_c.abs().max() if k7_c.numel() > 0 else torch.zeros((), device=k7_c.device, dtype=torch.float64)
            v_scale_c = float(v_scale_t.item())
            k_scale_c = float(k_scale_t.item())
            w_max_c = float(w_max_t.item())
            prod_risk = (
                force_recompute
                or (w_max_c < 1e-100 or w_max_c > 1e100)
                or (v_scale_c > 0.0 and (w_max_c * v_scale_c < 1e-280 or w_max_c * v_scale_c > 1e280))
                or (k_scale_c > 0.0 and (w_max_c * k_scale_c < 1e-280 or w_max_c * k_scale_c > 1e280))
                or (v_scale_c > 0.0 and k_scale_c > 0.0 and (w_max_c * v_scale_c * k_scale_c < 1e-280 or w_max_c * v_scale_c * k_scale_c > 1e280))
                or (delta_c_safe > float(td["delta_c"]) * (1.0 + 1e-9))
            )
            if prod_risk:
                dk_cent = k7_c - kbar_safe.unsqueeze(0)
                dk_scale_t = dk_cent.abs().max() if dk_cent.numel() > 0 else torch.zeros((), device=dk_cent.device, dtype=torch.float64)
                dk_scale = float(dk_scale_t.item())
                if v_scale_c > 0.0 and dk_scale > 0.0:
                    vs_c = v_c / v_scale_t
                    dks_c = dk_cent / dk_scale_t
                    cov_unit = (vs_c.T * w_eff_c.unsqueeze(0)) @ dks_c
                    cov_log_scale = math.log(v_scale_c) + math.log(dk_scale)
                    spec_u = _exact_spectral_norm_fp64(cov_unit, outward_eps=0.0)
                    td["cov_eff"] = cov_unit
                    td["cov_eff_log_scale"] = cov_log_scale
                    td["cov_spec_ub_dd"] = _dd_scale_log(_dd_norm((0.0, 0.0, spec_u)), log_w_max_c + cov_log_scale)
                    abs_vw = vs_c.abs().T * w_eff_c.unsqueeze(0)
                    w_eff_sum_t = torch.tensor(w_eff_sum, device=k7_c.device, dtype=torch.float64)
                    k_scale_safe_t = k_scale_t.clamp_min(_TINY64)
                    err_kbar = _gamma(int(w_c.numel()) + 2, _EPS64) * ((w_eff_c @ (k7_c.abs() / k_scale_safe_t)) / w_eff_sum_t) * (k_scale_c / dk_scale)
                    err_dk = _EPS64 * ((k7_c.abs() + kbar_safe.abs().unsqueeze(0)) / dk_scale_t) + err_kbar.unsqueeze(0)
                    e_cov = _gamma(int(w_c.numel()) + 2, _EPS64) * (abs_vw @ dks_c.abs()) + (abs_vw @ err_dk)
                    eta_u = _safe_norm_scalar_fp64(e_cov) * (1.0 + 1e-12)
                    td["eta_r_dd"] = _dd_scale_log(_dd_norm((0.0, 0.0, eta_u)), log_w_max_c + cov_log_scale)
                else:
                    td["cov_eff"] = torch.zeros((dv, dk), device=k7_c.device, dtype=torch.float64)
                    td["cov_eff_log_scale"] = 0.0
                    td["cov_spec_ub_dd"] = _DDZero
                    td["eta_r_dd"] = _DDZero
                td["use_cov_eff"] = True
            else:
                td["use_cov_eff"] = False
                td["cov_eff"] = None
                td["cov_eff_log_scale"] = 0.0
                td["eta_r_dd"] = _dd_norm((0.0, 0.0, float(td["eta_r"])))
                if td["cov"] is not None:
                    td["cov_spec_ub_dd"] = _dd_norm((0.0, 0.0, _exact_spectral_norm_fp64(td["cov"], outward_eps=0.0)))
                elif td["b_fac"] is not None and td["b_fac"].size(1) > 0:
                    ba = td["b_fac"] @ td["a_fac"].T
                    ba_spec = _exact_spectral_norm_fp64(ba, outward_eps=0.0)
                    td["cov_spec_ub_dd"] = _dd_norm((0.0, 0.0, _up(ba_spec + float(td["eta_r"]))))
                else:
                    td["cov_spec_ub_dd"] = _dd_norm((0.0, 0.0, float(td["eta_r"])))
        else:
            td["use_cov_eff"] = False
            td["cov_eff"] = None
            td["cov_eff_log_scale"] = 0.0
            td["eta_r_dd"] = _DDZero
            td["cov_spec_ub_dd"] = _DDZero

    idx["r_k_max"] = r_k_max
    idx["max_v_norm_safe"] = max_v_safe
    idx["_safe_stats_populated"] = True
    return r_k_max


@torch.no_grad()
def build_bound_visual_index(
    k_v7: torch.Tensor,
    v: torch.Tensor,
    tile_ids: torch.Tensor,
    *,
    omega: torch.Tensor | None = None,
    k_v8: torch.Tensor | None = None,
    use_first_order: bool = False,
    low_rank: int | None = None,
    m_bound: float | None = None,
) -> dict[str, Any]:
    """Build a consistency-checked, prescaled `Adaptive3TierVisualMemory` index (fixes B11 + Part6-B2 + R2-B7 + R2-B10!).

    Uses exact raw int64 `tile_ids` hashing (immune to 2^53 FP64 truncation), private immutable
    Tier-0/Tier-1 summary clones (O(K_tiles), zero fine-record scans during lazy querying!), and
    per-tile fine digests verified lazily ONLY when a tile is opened!
    """
    use_first_order = _require_bool(use_first_order, "use_first_order")
    if m_bound is not None:
        _validate_nonneg_float(m_bound, "m_bound")

    # R9-B3 CRITICAL FIX: Clone owned input snapshots ONCE at attempt entry, derive index, stats, AND
    # binding_digest strictly from those snapshots, and revalidate against live inputs before returning!
    live_inputs = (k_v7, v, tile_ids, omega, k_v8)
    for _attempt in range(4):
        k_snap = k_v7.detach().clone().contiguous()
        v_snap = v.detach().clone().contiguous()
        t_snap = tile_ids.detach().clone().contiguous()
        om_snap = None if omega is None else omega.detach().clone().contiguous()
        kv8_snap = None if k_v8 is None else k_v8.detach().clone().contiguous()
        snaps = (k_snap, v_snap, t_snap, om_snap, kv8_snap)

        idx = vis67.Adaptive3TierVisualMemory.build_index(
            k_snap, v_snap, t_snap,
            omega=om_snap, k_v8=kv8_snap,
            use_first_order=use_first_order, low_rank=low_rank,
            m_bound=m_bound,
        )
        _populate_safe_index_stats(idx)
        if m_bound is not None:
            m_f = _validate_nonneg_float(m_bound, "m_bound")
            if float(idx["max_v_norm_safe"]) > m_f:
                raise ValueError(
                    f"Payload norm bound violated: max ||v_i||_2 = {idx['max_v_norm_safe']} > m_bound = {m_f}"
                )

        # Binding checksum derived strictly from owned snapshots (raw int64 tile IDs; R2-B10 + R9-B3!)
        h = _new_tensor_checksum()
        h.update(_tensor_digest_fp64(k_snap))
        h.update(_tensor_digest_fp64(v_snap))
        h.update(_tensor_digest_int64(t_snap.long()))
        h.update(b"1" if om_snap is not None else b"0")
        if om_snap is not None:
            h.update(_tensor_digest_fp64(om_snap))
        h.update(b"1" if kv8_snap is not None else b"0")
        if kv8_snap is not None:
            h.update(_tensor_digest_fp64(kv8_snap))
        h.update(repr((bool(use_first_order), low_rank)).encode("ascii"))
        digest = h.digest()

        if _tensors_match_snapshots(live_inputs, snaps):
            idx["binding_digest"] = digest
            _register_index_consistency(idx, digest)
            return idx
    raise RuntimeError(
        "build_bound_visual_index(): input tensors changed concurrently on all 4 attempts; "
        "refusing to publish inconsistent bound index (R9-B3!)"
    )


def _ensure_index_cached_stats(index: dict[str, Any]) -> float:
    """Return cached prescaled `r_k_max` ONLY for registered bound indices; ALWAYS verify & rebuild raw unbound indices (fixes R3-B2!)."""
    if index.get("_cache_consistency_tag") is not None:
        _verify_bound_index_summaries(index)
        if index.get("_safe_stats_populated", False):
            return float(index["r_k_max"])
    # Raw unbound index:
    # (1) Verify vision_chord_v67's summary & per-tile fine integrity seals (rejects in-place fine_k/v/w mutation!)
    if hasattr(vis67, "_verify_index_summary_integrity"):
        vis67._verify_index_summary_integrity(index)
    if hasattr(vis67, "_verify_fine_tile_integrity"):
        tiles = index.get("tiles", [])
        if (
            len(index.get("fine_k", ())) != len(tiles)
            or len(index.get("fine_v", ())) != len(tiles)
            or len(index.get("fine_w", ())) != len(tiles)
            or len(index.get("fine_log_w", ())) != len(tiles)
        ):
            raise ValueError("Raw Adaptive3TierVisualMemory index fine-tile lists mismatch tiles count")
        for ci in range(len(tiles)):
            vis67._verify_fine_tile_integrity(
                index, ci, index["fine_k"][ci], index["fine_v"][ci], index["fine_w"][ci], index["fine_log_w"][ci]
            )
    # (2) NEVER trust `_safe_stats_populated` across calls on raw indices; rebuild all `*_safe` stats freshly!
    return _populate_safe_index_stats(index, force_recompute=True)


@torch.no_grad()
def compute_local_softmax_jacobian(
    q: torch.Tensor,        # [d_k]
    k_mem: torch.Tensor,    # [M, d_k]
    v_mem: torch.Tensor,    # [M, d_v]
    *,
    tau: float,
    u: float,
    omega: torch.Tensor | None = None,
    vis_mask: torch.Tensor | None = None,
    rail_k: torch.Tensor | None = None,
    rail_v: torch.Tensor | None = None,
    rail_w: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute diagnostic exact FP64 local softmax covariance Jacobian `J_y(q) = tau * Cov_{p(q)}(v, k)`.

    Includes the null slot `(k_null=0, v_null=0, weight=u)` AND optional visible rail memory
    `(rail_k, rail_v, rail_w)` identically to `visibleDenseRetrieval` (fixes A1!):
        `J_y(q) = tau * (sum_j p_j (v_j - Y) (k_j - k_bar)^T + p_null * Y k_bar^T) in R^{d_v x d_k}`.
    Diagnostic only (first-order tangent sensitivity; use `certify_query_ball_retrieval_head`
    for globally sound finite-radius certificates).
    """
    tau_f = _validate_nonneg_float(tau, "tau")
    u_f = _validate_pos_float(u, "u")
    q64 = q.detach().double()
    k64 = k_mem.detach().double()
    v64 = v_mem.detach().double()
    if q64.ndim != 1 or k64.ndim != 2 or v64.ndim != 2 or k64.size(0) != v64.size(0) or k64.size(1) != q64.size(0):
        raise ValueError("Shape mismatch in compute_local_softmax_jacobian")
    if (not bool(torch.isfinite(q64).all().item())) or (not bool(torch.isfinite(k64).all().item())) or (not bool(torch.isfinite(v64).all().item())):
        raise ValueError("Nonfinite input in compute_local_softmax_jacobian")

    dk = int(k64.size(1))
    dv = int(v64.size(1))
    if vis_mask is not None:
        mask = vis_mask.detach().bool()
        k64 = k64[mask]
        v64 = v64[mask]
        if omega is not None:
            omega = omega.detach().double()[mask]
    m_fine = int(k64.size(0))
    if omega is None:
        w_fine = torch.ones(m_fine, device=q64.device, dtype=torch.float64)
    else:
        w_fine = omega.detach().double()
        if w_fine.ndim != 1 or w_fine.size(0) != m_fine or (not bool(torch.isfinite(w_fine).all().item())) or (not bool((w_fine > 0.0).all().item())):
            raise ValueError("omega must be finite and strictly positive")

    if rail_k is not None or rail_v is not None:
        if rail_k is None or rail_v is None:
            raise ValueError("rail_k and rail_v must both be provided")
        rk64 = rail_k.detach().double().to(device=q64.device)
        rv64 = rail_v.detach().double().to(device=q64.device)
        if rk64.ndim != 2 or rv64.ndim != 2 or rk64.size(0) != rv64.size(0) or rk64.size(1) != dk or rv64.size(1) != dv:
            raise ValueError("rail_k / rail_v shape mismatch in compute_local_softmax_jacobian")
        if (not bool(torch.isfinite(rk64).all().item())) or (not bool(torch.isfinite(rv64).all().item())):
            raise ValueError("Nonfinite rail_k / rail_v in compute_local_softmax_jacobian")
        if rk64.size(0) > 0:
            if rail_w is None:
                rw64 = torch.ones(rk64.size(0), device=q64.device, dtype=torch.float64)
            else:
                rw64 = rail_w.detach().double().to(device=q64.device)
                if rw64.ndim != 1 or rw64.size(0) != rk64.size(0) or (not bool(torch.isfinite(rw64).all().item())) or (not bool((rw64 > 0.0).all().item())):
                    raise ValueError("rail_w must be finite and strictly positive")
            k64 = torch.cat((k64, rk64), dim=0) if m_fine > 0 else rk64
            v64 = torch.cat((v64, rv64), dim=0) if m_fine > 0 else rv64
            w_fine = torch.cat((w_fine, rw64), dim=0) if m_fine > 0 else rw64

    m_cnt = int(k64.size(0))
    if m_cnt == 0:
        j_zero = torch.zeros((dv, dk), device=q64.device, dtype=torch.float64)
        return {
            "jacobian": j_zero,
            "spectral_norm": 0.0,
            "max_weight": 0.0,
            "null_weight": 1.0,
            "global_L_y": 0.0,
            "contraction_vs_global": 0.0,
        }

    log_w = torch.log(w_fine)

    log_u = math.log(u_f)
    scores = log_w + tau_f * (k64 @ q64)
    row_max = max(log_u, float(scores.max().item()))
    e_null = math.exp(log_u - row_max)
    e_m = torch.exp(scores - row_max)
    z = e_null + float(e_m.sum().item())
    p = e_m / z
    p_null = e_null / z

    y_bar = p @ v64
    k_bar = p @ k64
    # Center before outer product to avoid catastrophic cancellation at strong saturation (A1!)
    dv_c = v64 - y_bar.unsqueeze(0)
    dk_c = k64 - k_bar.unsqueeze(0)
    vk_cov = (dv_c.T * p.unsqueeze(0)) @ dk_c + p_null * torch.outer(y_bar, k_bar)
    jac = tau_f * vk_cov
    spec = float(torch.linalg.svdvals(jac)[0].item()) if jac.numel() > 0 else 0.0
    m_v = float(_safe_vec_norm_fp64(v64, dim=-1).max().item())
    r_k = float(_safe_vec_norm_fp64(k64, dim=-1).max().item())
    log_ly = _safe_log_pos_prod(2.0 * tau_f, m_v) + (math.log(r_k) if r_k > 0.0 else -math.inf)
    global_ly = 0.0 if (log_ly == -math.inf or log_ly < -745.0) else (float("inf") if log_ly > 709.0 else math.exp(log_ly))
    return {
        "jacobian": jac,
        "spectral_norm": spec,
        "max_weight": float(p.max().item()),
        "null_weight": float(p_null),
        "global_L_y": global_ly,
        "contraction_vs_global": (spec / global_ly) if (global_ly > 0.0 and math.isfinite(global_ly)) else 0.0,
    }


def _fp64_retrieval_roundoff_budget(
    index: dict[str, Any],
    q_norm: float,
    tau_f: float,
    m_f: float,
    y_hat_norm: float,
    r_k_val: float,
    n_rail: int,
    *,
    has_closed_tiles: bool,
    fo_active: bool,
) -> float:
    """Explicit operation-dependent FP64 roundoff enclosure between approximate & dense_oracle paths (B3 + Part6-B2!)."""
    p_tot = int(index["p_cnt"])
    if p_tot == 0 and n_rail == 0:
        return 0.0
    k_t = len(index["tiles"])
    dk = int(index["dk"])
    dv = int(index["dv"])
    n_ops = max(p_tot + n_rail, k_t) + dk + dv + 32
    log_tq = _safe_log_pos_prod(tau_f, q_norm)
    log_tqr = (log_tq + math.log(r_k_val)) if (log_tq != -math.inf and r_k_val > 0.0) else -math.inf
    tqr_val = 0.0 if (log_tqr == -math.inf or log_tqr < -745.0) else (float("inf") if log_tqr > 709.0 else math.exp(log_tqr))
    score_scale = 1.0 + tqr_val
    base_scale = max(m_f, y_hat_norm)
    if base_scale == 0.0:
        return 0.0
    v67_floor = 64.0 * float(p_tot + dk + dv + k_t + n_rail + 1) * _EPS64 * base_scale
    eps_num = max(v67_floor, _gamma(n_ops, _EPS64) * (2.0 * base_scale) * score_scale)
    if has_closed_tiles and fo_active:
        tq_val = 0.0 if (log_tq == -math.inf or log_tq < -745.0) else (float("inf") if log_tq > 709.0 else math.exp(log_tq))
        eps_num += _gamma(n_ops + 32, _EPS64) * (1.0 + tq_val + tqr_val) * base_scale
    # R4-B11 + R5-B7 FIX: Absolute subnormal underflow allowance (covering per-tile rounding & summation)
    # so positive payload scales (e.g. 2^-1074 across 32 tiles) NEVER underbound FP64 dense accumulation!
    sub_floor = math.sqrt(float(max(1, dv))) * float(max(4, 2 * k_t + 2 * n_rail + 4)) * math.nextafter(0.0, 1.0)
    eps_num = max(eps_num, sub_floor)
    return _up(eps_num)


@torch.no_grad()
def certify_query_ball_retrieval_head(
    index: dict[str, Any],
    q_tilde: torch.Tensor,
    rho_q: float,
    *,
    tau: float,
    u: float,
    m_bound: float,
    opened_tiles: set[int] | None = None,
    all_open: bool = False,
    r_k: float | None = None,
    rail_k: torch.Tensor | None = None,
    rail_v: torch.Tensor | None = None,
    rail_w: torch.Tensor | None = None,
    outward_eps: float = 1e-12,
) -> dict[str, Any]:
    """ATG Direct Query-Ball-to-Score-Radius Retrieval Certificate for ONE head (100% sound in FP64; fixes B1/B2/B3/B11/B13 + R2-B6/B7/B8/B10/B13!).

    Uses Knuth-compensated jointly-normalized `_DDShift` arithmetic (immune to `tau=1e18` absorption,
    `omega=[1e180, 1e-180]`, `v=1e-250, w=1e-90`, and `tau=1e-200` underflow!), exact floating-point
    identity defect `||A_hat - Z_hat * Y_hat||_2`, exact `-tau * rho_q * R_K` shifted `Z_lb` via
    `_dd_shift_down`, fail-closed domain guards, and operation-dependent FP64 reduction budgets!
    """
    all_open = _require_bool(all_open, "all_open")
    rho_f = _validate_nonneg_float(rho_q, "rho_q", allow_inf=True)
    out_eps = _validate_nonneg_float(outward_eps, "outward_eps")
    q64, q_norm, tau_f, u_f, m_f, rail_dd, rail_a_unit = _prepare_query_and_rails_stable(
        index, q_tilde, tau, u, m_bound, rail_k, rail_v, rail_w, require_m_bound=True
    )
    dv = int(index["dv"])
    dk = int(index["dk"])
    device = index["device"]
    tiles = index["tiles"]
    k_tiles = len(tiles)
    fo_active = bool(index["use_first_order"])
    if all_open:
        open_set: set[int] = set(range(k_tiles))
    elif opened_tiles is None:
        open_set = set()
    else:
        open_set = set()
        for t_idx in opened_tiles:
            if isinstance(t_idx, bool) or (not isinstance(t_idx, int)) or t_idx < 0 or t_idx >= k_tiles:
                raise ValueError(f"opened_tiles entry must be an int in [0, {k_tiles}), got {t_idx!r}")
            open_set.add(t_idx)

    # Determine & validate R_K >= max ||k_i||_2 using prescaled norms (Part6-B2 + B11 + B13!)
    actual_rk = _ensure_index_cached_stats(index)
    n_rail = 0
    if rail_k is not None and rail_k.numel() > 0:
        n_rail = int(rail_k.size(0))
        kn_r = float(_safe_vec_norm_fp64(rail_k, dim=-1).max().item())
        if kn_r > actual_rk:
            actual_rk = kn_r
    if r_k is None:
        r_k_val = _up(actual_rk * (1.0 + out_eps)) if actual_rk > 0.0 else 0.0
    else:
        r_k_val = _validate_nonneg_float(r_k, "r_k")
        if actual_rk > r_k_val:
            raise ValueError(
                f"Key norm bound violated: max ||k_i||_2 = {actual_rk} > r_k = {r_k_val}"
            )

    # Factorized logs immune to `1e-170 * 1e-170` underflow AND `1e170 * 1e170` overflow (Part6-B2!)
    log_tau_q = _safe_log_pos_prod(tau_f, q_norm)
    log_tau_rho = _safe_log_pos_prod(tau_f, rho_f)
    log_dq_raw = (log_tau_rho + math.log(r_k_val)) if (log_tau_rho != -math.inf and r_k_val > 0.0) else -math.inf
    log_tqr = (log_tau_q + math.log(r_k_val)) if (log_tau_q != -math.inf and r_k_val > 0.0) else -math.inf
    tqr_val = 0.0 if (log_tqr == -math.inf or log_tqr < -745.0) else (float("inf") if log_tqr > 709.0 else math.exp(log_tqr))

    # Exact score shift: query ball `tau * rho_q * R_K` PLUS FP64 dot-product score roundoff `delta_s_fp64`
    delta_s_fp64 = _gamma(dk + 4, _EPS64) * tqr_val + 8.0 * _EPS64
    d_q_raw = 0.0 if (log_dq_raw == -math.inf or log_dq_raw < -745.0) else (float("inf") if log_dq_raw > 709.0 else math.exp(log_dq_raw))
    has_closed_pre = len(open_set) < k_tiles
    if math.isinf(d_q_raw) or math.isinf(delta_s_fp64):
        d_q = float("inf")
        log_dq = float("inf")
    elif rho_f > 0.0 or has_closed_pre:
        d_q = _up(d_q_raw + delta_s_fp64)
        log_dq = max(log_dq_raw, math.log(d_q)) if d_q > 0.0 else log_dq_raw
    else:
        d_q = 0.0
        log_dq = -math.inf

    u_dd: tuple[float, float, float] = _u_to_dd_term(u_f)

    # Step 1: Evaluate the ACTUAL output Y_hat(q_tilde) using cancellation-free `_DDShift` weights (Part6-B4 + R2-B6/B7/B8!)
    z_num_terms: list[tuple[float, float, float]] = [u_dd]
    if rail_dd is not None and rail_a_unit is not None:
        z_num_terms.append(rail_dd)

    opened_cache: dict[int, tuple[tuple[float, float, float], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    closed_cache: dict[int, dict[str, Any]] = {}
    domain_overflow = False

    for idx_c in range(k_tiles):
        if idx_c in open_set:
            _verify_bound_index_fine_tile(index, idx_c)
            k7_c = index["fine_k"][idx_c]
            v_c = index["fine_v"][idx_c]
            w_c = index["fine_w"][idx_c]
            log_w_c = index["fine_log_w"][idx_c]
            dd_c, au_ex = _eval_exact_tile_terms_stable(k7_c, v_c, w_c, log_w_c, q64, tau_f)
            if math.isinf(dd_c[0]) or (not bool(torch.isfinite(au_ex).all().item())):
                domain_overflow = True
            opened_cache[idx_c] = (dd_c, au_ex, w_c, log_w_c, v_c, k7_c)
            z_num_terms.append(dd_c)
        else:
            td = tiles[idx_c]
            kbar_c = td["kbar_safe"]
            kv8_c = td["kv8_safe"]
            vmean_c = td["vmean_safe"]
            mc_v7 = tau_f * float(torch.dot(q64, kbar_c).item())
            m_v8 = mc_v7 if (not index["has_k_v8"]) else tau_f * float(torch.dot(q64, kv8_c).item())
            if (not math.isfinite(mc_v7)) or (not math.isfinite(m_v8)):
                domain_overflow = True
            delta_c = float(td["delta_c_safe"])
            w_dd_c = td["w_dd"]
            log_dc = (log_tau_q + math.log(delta_c)) if (log_tau_q != -math.inf and delta_c > 0.0) else -math.inf
            dc_val = 0.0 if (log_dc == -math.inf or log_dc < -745.0) else (float("inf") if log_dc > 709.0 else math.exp(log_dc))
            z_jen_t = _dd_shift_up(w_dd_c, mc_v7) if mc_v7 >= 0.0 else _dd_shift_down(w_dd_c, -mc_v7)
            mv8_w_t = _dd_shift_up(w_dd_c, m_v8) if m_v8 >= 0.0 else _dd_shift_down(w_dd_c, -m_v8)
            z_cr_t = _DDZero if math.isinf(dc_val) else _dd_shift_down(mv8_w_t, dc_val)
            z_mid_t = _dd_cosh_from_log_d(mv8_w_t, log_dc)
            if fo_active:
                if td.get("use_cov_eff", False):
                    if tau_f == 0.0:
                        fo_vec = vmean_c
                    else:
                        c_q = td["cov_eff"] @ q64
                        c_q_scale_t = c_q.abs().max() if c_q.numel() > 0 else torch.zeros((), device=device, dtype=torch.float64)
                        c_q_scale = float(c_q_scale_t.item())
                        log_step = math.log(tau_f) + float(td.get("cov_eff_log_scale", 0.0)) - math.log(float(td["w_eff_sum"]))
                        if c_q_scale == 0.0:
                            fo_vec = vmean_c
                        elif (not math.isfinite(c_q_scale)) or (log_step + math.log(c_q_scale) > 700.0):
                            domain_overflow = True
                            fo_vec = torch.full((dv,), float("inf"), device=device, dtype=torch.float64)
                        elif log_step + math.log(c_q_scale) < -745.0:
                            v_m_scale = float(vmean_c.abs().max().item()) if vmean_c.numel() > 0 else 0.0
                            if v_m_scale < 1e-300:
                                domain_overflow = True
                                fo_vec = torch.full((dv,), float("inf"), device=device, dtype=torch.float64)
                            else:
                                fo_vec = vmean_c
                        else:
                            fo_vec = vmean_c + math.exp(log_step + math.log(c_q_scale)) * (c_q / c_q_scale_t)
                elif td["b_fac"] is not None:
                    c_q = (
                        td["b_fac"] @ (td["a_fac"].T @ q64)
                        if td["b_fac"].size(1) > 0
                        else torch.zeros(dv, device=device, dtype=torch.float64)
                    )
                    w_sum_t = torch.tensor(float(td["w_sum"]), device=device, dtype=torch.float64)
                    fo_vec = (td["vsum"] + tau_f * c_q) / w_sum_t
                else:
                    c_q = td["cov"] @ q64
                    w_sum_t = torch.tensor(float(td["w_sum"]), device=device, dtype=torch.float64)
                    fo_vec = (td["vsum"] + tau_f * c_q) / w_sum_t
                if not bool(torch.isfinite(fo_vec).all().item()):
                    domain_overflow = True
                z_num_terms.append(z_jen_t)
            else:
                fo_vec = None
                z_num_terms.append(z_mid_t)
            closed_cache[idx_c] = {
                "td": td,
                "mc_v7": mc_v7,
                "m_v8": m_v8,
                "mv8_w_t": mv8_w_t,
                "log_dc": log_dc,
                "dc_val": dc_val,
                "w_dd": w_dd_c,
                "vmean": vmean_c,
                "z_jen": z_jen_t,
                "z_cr": z_cr_t,
                "z_mid": z_mid_t,
                "fo_vec": fo_vec,
            }

    dd_num = _dd_sum(z_num_terms)
    s_num_hi, s_num_lo, c_num = dd_num
    y_hat = torch.zeros(dv, device=device, dtype=torch.float64)
    if (not domain_overflow) and (not math.isinf(s_num_hi)) and c_num > 0.0:
        if rail_dd is not None and rail_a_unit is not None:
            y_hat = y_hat + _dd_ratio(rail_dd, dd_num) * rail_a_unit
        for idx_c in range(k_tiles):
            if idx_c in opened_cache:
                dd_c, au_ex, _, _, _, _ = opened_cache[idx_c]
                y_hat = y_hat + _dd_ratio(dd_c, dd_num) * au_ex
            else:
                cc = closed_cache[idx_c]
                if fo_active:
                    y_hat = y_hat + _dd_ratio(cc["z_jen"], dd_num) * cc["fo_vec"]
                else:
                    y_hat = y_hat + _dd_ratio(cc["z_mid"], dd_num) * cc["vmean"]

    y_hat_fin = bool(torch.isfinite(y_hat).all().item())
    y_hat_norm = _safe_norm_scalar_fp64(y_hat) if y_hat_fin else float("inf")
    m_f_safe = m_f * (1.0 + _gamma(int(index["p_cnt"]) + n_rail + 16, _EPS64))
    # Fail-closed domain guard on overflow / nonfinite / convex-hull breach (#51 + R2-B6/B7/B8)
    if (
        domain_overflow
        or (not y_hat_fin)
        or (not math.isfinite(y_hat_norm))
        or (not math.isfinite(m_f_safe))
        or math.isinf(s_num_hi)
        or c_num <= 0.0
        or ((not fo_active) and y_hat_norm > m_f_safe * (1.0 + 1e-6) + 1e-12)
    ):
        return {
            "output": y_hat,
            "cert_ball_l2": float("inf"),
            "d_q": d_q,
            "r_k": r_k_val,
            "n_tiles_opened": len(opened_cache),
            "n_tiles_total": k_tiles,
        }

    v_minus_y_bound = _up((m_f_safe + y_hat_norm) * (1.0 + 4.0 * _EPS64))
    has_closed = len(closed_cache) > 0
    eps_num = _fp64_retrieval_roundoff_budget(
        index, q_norm, tau_f, m_f, y_hat_norm, r_k_val, n_rail,
        has_closed_tiles=has_closed, fo_active=fo_active,
    )
    analytic_cap = _up(v_minus_y_bound * (1.0 + out_eps))

    if math.isinf(d_q):
        # R5-B7 FIX: Cap analytic component first, then ADD numerical enclosure (incl. infinite-score-radius branch!)
        return {
            "output": y_hat,
            "cert_ball_l2": _up(analytic_cap + eps_num),
            "d_q": d_q,
            "r_k": r_k_val,
            "n_tiles_opened": len(opened_cache),
            "n_tiles_total": k_tiles,
        }

    # If rho_q == 0 and all tiles are open, y_hat is bit-identical to `_stable_dense_oracle_fp64` -> exact 0.0!
    if rho_f == 0.0 and not has_closed:
        return {
            "output": y_hat,
            "cert_ball_l2": 0.0,
            "d_q": 0.0,
            "r_k": r_k_val,
            "n_tiles_opened": len(opened_cache),
            "n_tiles_total": k_tiles,
        }

    # Step 2: Exact ball-shifted denominator lower bound `Z_lb <= Z_ex(q_exact)` via compensated `_DDShift`
    z_lb_jen_terms: list[tuple[float, float, float]] = [u_dd]
    z_lb_cr_terms: list[tuple[float, float, float]] = [u_dd]
    if rail_dd is not None and rail_a_unit is not None:
        rp_dn = _dd_shift_down(rail_dd, d_q)
        z_lb_jen_terms.append(rp_dn)
        z_lb_cr_terms.append(rp_dn)
    for idx_c in range(k_tiles):
        if idx_c in opened_cache:
            op_dn = _dd_shift_down(opened_cache[idx_c][0], d_q)
            z_lb_jen_terms.append(op_dn)
            z_lb_cr_terms.append(op_dn)
        else:
            cc = closed_cache[idx_c]
            td = cc["td"]
            kbar_norm = float(td["kbar_norm"])
            log_dq_kb = (log_tau_rho + math.log(kbar_norm)) if (log_tau_rho != -math.inf and kbar_norm > 0.0) else -math.inf
            dq_kb_raw = 0.0 if (log_dq_kb == -math.inf or log_dq_kb < -745.0) else (float("inf") if log_dq_kb > 709.0 else math.exp(log_dq_kb))
            dq_kbar = min(d_q, _up(dq_kb_raw + delta_s_fp64))
            z_lb_jen_terms.append(_dd_shift_down(cc["z_jen"], dq_kbar))
            z_lb_cr_terms.append(_dd_shift_down(cc["z_cr"], d_q))

    dd_zlb = (
        _dd_sum(z_lb_jen_terms)
        if fo_active
        else _dd_max(_dd_sum(z_lb_jen_terms), _dd_sum(z_lb_cr_terms))
    )
    dd_zlb = _dd_mul_pos(dd_zlb, 1.0 / (1.0 + _gamma(k_tiles + n_rail + 8, _EPS64)))

    # Step 3: Exact ball-shifted numerator error bound `E_ball >= ||Z_ex * (Y_ex - Y_hat)||_2`
    res_terms: list[tuple[float, float, float]] = []

    # ---- B1/B2 CRITICAL FIX: Explicit floating-point identity residual `||A_hat - Z_hat * Y_hat||_2`! ----
    r_id_vec = torch.zeros(dv, device=device, dtype=torch.float64)
    r_id_abs_sum = 0.0
    n_id_terms = 1  # null slot

    if y_hat_norm > 0.0:
        lu_diff = _dd_diff(u_dd[0], u_dd[1], s_num_hi, s_num_lo)
        if lu_diff < -700.0:
            res_terms.append(_dd_mul_pos(u_dd, y_hat_norm))
        elif lu_diff > 700.0:
            res_terms.append(_DDInf)
        else:
            u_s = u_dd[2] * math.exp(lu_diff)
            r_id_vec = r_id_vec - u_s * y_hat
            r_id_abs_sum += u_s * y_hat_norm

    if rail_dd is not None and rail_a_unit is not None:
        n_id_terms += 1
        lr_diff = _dd_diff(rail_dd[0], rail_dd[1], s_num_hi, s_num_lo)
        diff_r = rail_a_unit - y_hat
        diff_r_norm = _safe_norm_scalar_fp64(diff_r)
        if lr_diff < -700.0:
            if diff_r_norm > 0.0:
                res_terms.append(_dd_mul_pos(rail_dd, diff_r_norm))
        elif lr_diff > 700.0:
            res_terms.append(_DDInf)
        else:
            w_rs = rail_dd[2] * math.exp(lr_diff)
            r_id_vec = r_id_vec + w_rs * diff_r
            r_id_abs_sum += w_rs * (_safe_norm_scalar_fp64(rail_a_unit) + y_hat_norm)

    for idx_c in range(k_tiles):
        n_id_terms += 1
        if idx_c in opened_cache:
            dd_t, vec_t = opened_cache[idx_c][0], opened_cache[idx_c][1]
        else:
            cc = closed_cache[idx_c]
            if fo_active:
                dd_t = cc["z_jen"]
                vec_t = cc["fo_vec"]
            else:
                dd_t = cc["z_mid"]
                vec_t = cc["vmean"]
        lt_diff = _dd_diff(dd_t[0], dd_t[1], s_num_hi, s_num_lo)
        diff_t = vec_t - y_hat
        diff_t_norm = _safe_norm_scalar_fp64(diff_t)
        if lt_diff < -700.0:
            if diff_t_norm > 0.0:
                res_terms.append(_dd_mul_pos(dd_t, diff_t_norm))
        elif lt_diff > 700.0:
            res_terms.append(_DDInf)
        else:
            w_ts = dd_t[2] * math.exp(lt_diff)
            r_id_vec = r_id_vec + w_ts * diff_t
            r_id_abs_sum += w_ts * (_safe_norm_scalar_fp64(vec_t) + y_hat_norm)

    r_id_norm = _safe_norm_scalar_fp64(r_id_vec)
    r_id_fl_err = _gamma(n_id_terms + dv + 8, _EPS64) * r_id_abs_sum
    r_id_total = r_id_norm + r_id_fl_err
    if r_id_total > 0.0:
        res_terms.append(_dd_norm((s_num_hi, s_num_lo, r_id_total)))

    def _accumulate_exact_set_ball(
        k_set: torch.Tensor, v_set: torch.Tensor, w_set: torch.Tensor, log_w_set: torch.Tensor
    ) -> None:
        scores_e = tau_f * (k_set @ q64)
        if not bool(torch.isfinite(scores_e).all().item()):
            res_terms.append(_DDInf)
            return
        s_pk = float(scores_e.max().item())
        ds_e = scores_e - s_pk
        w_pk_t = w_set.max()
        w_pk = float(w_pk_t.item())
        lw_pk = float(log_w_set.max().item())
        w_rat_e = w_set / w_pk_t
        dlw_e = torch.where(w_rat_e >= 1e-100, torch.log(w_rat_e.clamp_min(1e-300)), log_w_set - lw_pk)
        comb_e = ds_e + dlw_e
        diff_n = _safe_vec_norm_fp64(v_set - y_hat.unsqueeze(0), dim=-1)
        diff_n = diff_n + _gamma(dv + 4, _EPS64) * (
            _safe_vec_norm_fp64(v_set, dim=-1) + y_hat_norm
        )
        # R3-B1 CRITICAL FIX: Filter to positive residuals FIRST and combine in log-space BEFORE exp,
        # so small-score nonzero-residual records (`exp(-800)`) NEVER underflow before `expm1(d_q)` inflation!
        pos_mask = diff_n > 0.0
        if not bool(pos_mask.any().item()):
            return
        comb_pos = comb_e[pos_mask]
        diff_pos = diff_n[pos_mask]
        if (not bool(torch.isfinite(comb_pos).all().item())) or (not bool(torch.isfinite(diff_pos).all().item())):
            res_terms.append(_DDInf)
            return
        log_terms = comb_pos + torch.log(diff_pos)
        lt_max = float(log_terms.max().item())
        rel_sum = float(torch.exp(log_terms - lt_max).sum().item()) * (1.0 + _gamma(int(diff_pos.numel()) + 4, _EPS64))
        if rel_sum > 0.0:
            base_dd = _dd_scale_log(
                _dd_mul_pos(_dd_norm((s_pk, 0.0, rel_sum)), w_pk),
                lt_max,
                dir_mode=+1,
            )
            res_terms.append(_dd_expm1_from_log_d(base_dd, log_dq))

    # 3a. Exact visible rail perturbation `expm1(d_q) * sum_r w_hat_r * ||v_r - Y_hat||_2`
    if rail_dd is not None and rail_a_unit is not None and log_dq != -math.inf and rail_k is not None and rail_v is not None and rail_k.size(0) > 0:
        rk64 = rail_k.detach().double()
        rv64 = rail_v.detach().double()
        rw64 = (
            torch.ones(rk64.size(0), device=device, dtype=torch.float64)
            if rail_w is None
            else rail_w.detach().double()
        )
        _accumulate_exact_set_ball(rk64, rv64, rw64, torch.log(rw64))

    # 3b. Exact opened tiles perturbation `expm1(d_q) * sum_{i in c} w_hat_i * ||v_i - Y_hat||_2`
    if log_dq != -math.inf:
        for idx_c, (_, _, w_c, log_w_c, v_c, k7_c) in opened_cache.items():
            _accumulate_exact_set_ball(k7_c, v_c, w_c, log_w_c)

    # 3c. Closed tiles (zero-order or first-order/low-rank)
    log_vmy = math.log(v_minus_y_bound) if v_minus_y_bound > 0.0 else -math.inf
    log_2m = math.log(2.0 * m_f) if m_f > 0.0 else -math.inf

    for idx_c, cc in closed_cache.items():
        td = cc["td"]
        log_dc = cc["log_dc"]
        z_jen_t = cc["z_jen"]
        mv8_w_t = cc["mv8_w_t"]

        if not fo_active:
            log_mag = min(log_2m, log_vmy) if (log_2m != -math.inf and log_vmy != -math.inf) else -math.inf
            if log_mag != -math.inf:
                gap_t = _dd_exp_minus_cosh(mv8_w_t, log_dc, log_dq)
                res_terms.append(_dd_scale_log(gap_t, log_mag, dir_mode=+1))
        else:
            mc_v7 = cc["mc_v7"]
            eta_dd = td["eta_r_dd"]
            eta_mc = _dd_shift_up(eta_dd, mc_v7) if mc_v7 >= 0.0 else _dd_shift_down(eta_dd, -mc_v7)
            if log_dq == -math.inf:
                if log_2m != -math.inf:
                    res_terms.append(_dd_scale_log(_dd_cosh_minus_1_from_log_d(z_jen_t, log_dc), log_2m, dir_mode=+1))
                if log_tau_q != -math.inf and eta_mc[2] > 0.0:
                    res_terms.append(_dd_scale_log(eta_mc, log_tau_q, dir_mode=+1))
            else:
                if log_tau_q != -math.inf and eta_mc[2] > 0.0:
                    res_terms.append(_dd_scale_log(eta_mc, log_tau_q, dir_mode=+1))

                if log_tau_rho != -math.inf:
                    cs_dd = td["cov_spec_ub_dd"]
                    dc_s_f = float(td["delta_c_safe"])
                    log_m_dc = _safe_log_pos_prod(m_f, dc_s_f)
                    cap_dd = _dd_scale_log(cc["w_dd"], log_m_dc, dir_mode=+1) if log_m_dc != -math.inf else _DDZero
                    if cap_dd[2] > 0.0 and cs_dd[2] > 0.0:
                        best_c_dd = cap_dd if _dd_cmp(cs_dd, cap_dd) >= 0 else cs_dd
                    else:
                        best_c_dd = _DDZero
                    if best_c_dd[2] > 0.0:
                        bc_mc = _dd_shift_up(best_c_dd, mc_v7) if mc_v7 >= 0.0 else _dd_shift_down(best_c_dd, -mc_v7)
                        res_terms.append(_dd_scale_log(bc_mc, log_tau_rho, dir_mode=+1))

                    kbar_norm = float(td["kbar_norm"])
                    vm_diff = _safe_norm_scalar_fp64(cc["vmean"] - y_hat) + _gamma(dv + 4, _EPS64) * (m_f + y_hat_norm)
                    log_kb_vm = _safe_log_pos_prod(kbar_norm, vm_diff)
                    if log_kb_vm != -math.inf:
                        res_terms.append(_dd_scale_log(_dd_scale_log(z_jen_t, log_kb_vm, dir_mode=+1), log_tau_rho, dir_mode=+1))

                log_dtot = _logaddexp(log_dc, log_dq)
                if log_vmy != -math.inf and log_dtot != -math.inf:
                    r2_t = _dd_exp_minus_1_minus_x(z_jen_t, log_dtot)
                    res_terms.append(_dd_scale_log(r2_t, log_vmy, dir_mode=+1))

    # R5-B7 FIX: Cap ONLY the analytic component against convex-hull diameter, then ADD `eps_num` afterward!
    if not res_terms:
        cert_ball = eps_num
    else:
        dd_res = _dd_sum(res_terms)
        raw_cert = _dd_ratio(dd_res, dd_zlb, upper_bound=True)
        raw_pad = float("inf") if math.isinf(raw_cert) else _up(raw_cert * (1.0 + out_eps))
        cert_ball = _up(min(raw_pad, analytic_cap) + eps_num)

    return {
        "output": y_hat,
        "cert_ball_l2": cert_ball,
        "d_q": d_q,
        "r_k": r_k_val,
        "n_tiles_opened": len(opened_cache),
        "n_tiles_total": k_tiles,
    }


# ---------------- 3. Iterative Multi-Hop Semantic Reasoning Module ----------------

class IterativeMultiHopSemanticModule(nn.Module):
    """Wraps ANY `SemanticEvidenceHeadV67` / `SemanticEvidenceHeadV66` for iterative multi-hop
    semantic retrieval over the SAME evidence memory `(k_mem, v_mem)` with ZERO changes to
    existing head weights!

    Note: `self.semantic_head` is registered as a child `nn.Module` (standard PyTorch module
    composition). Call `hop_parameters()` if you want an optimizer over ONLY the hop-refiner
    parameters without updating the wrapped `semantic_head`.
    """

    def __init__(
        self,
        semantic_head: v66.SemanticEvidenceHeadV66,
        max_hops: int = 2,
        hop_hidden_dim: int | None = None,
        activation: str = "silu",
        halt_tol: float | None = None,
        anchored_query_state: bool = False,
        require_state_convergence: bool = False,
    ):
        super().__init__()
        if not isinstance(semantic_head, v66.SemanticEvidenceHeadV66):
            raise TypeError(
                f"semantic_head must be a SemanticEvidenceHeadV66/V67 instance, got {type(semantic_head).__name__}"
            )
        if isinstance(max_hops, bool) or (not isinstance(max_hops, int)) or max_hops < 1:
            raise ValueError(f"max_hops must be an integer >= 1, got {max_hops!r}")
        if halt_tol is not None:
            _validate_nonneg_float(halt_tol, "halt_tol")
        _ = get_activation_fn(activation)

        anchored_query_state = _require_bool(anchored_query_state, "anchored_query_state")
        require_state_convergence = _require_bool(require_state_convergence, "require_state_convergence")
        # Wrap existing semantic_head untouched (zero parameter/buffer mutations!)
        self.semantic_head = semantic_head
        self.rail_dim = int(semantic_head.rail_dim)
        self.k_reads = int(semantic_head.k_reads)
        self.d_mem = int(semantic_head.d_mem)
        self.max_hops = int(max_hops)
        self.activation = str(activation).strip().lower()
        self.halt_tol = None if halt_tol is None else float(halt_tol)
        self.anchored_query_state = bool(anchored_query_state)
        self.require_state_convergence = bool(require_state_convergence)

        read_dim = self.k_reads * self.d_mem
        hid = max(self.rail_dim, read_dim) if hop_hidden_dim is None else int(hop_hidden_dim)
        if hid <= 0:
            raise ValueError(f"hop_hidden_dim must be positive, got {hid}")
        self.hop_hidden_dim = hid

        # Zero-init residual hop refinement MLP (`hop_out` = 0 -> exact Step-0 single-hop equivalence!)
        self.hop_in = nn.Linear(self.rail_dim + read_dim, hid, bias=True)
        self.hop_out = nn.Linear(hid, self.rail_dim, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.hop_out.weight)

        ref_p = semantic_head.wq.weight
        self.hop_in.to(device=ref_p.device, dtype=ref_p.dtype)
        self.hop_out.to(device=ref_p.device, dtype=ref_p.dtype)

    def hop_parameters(self) -> list[nn.Parameter]:
        """Return ONLY the hop-refiner parameters (`hop_in`, `hop_out`), excluding wrapped `semantic_head`."""
        return list(self.hop_in.parameters()) + list(self.hop_out.parameters())

    def refine_query_state(
        self,
        h_q: torch.Tensor,
        reads: torch.Tensor,
        *,
        h_init: torch.Tensor | None = None,
        fp64: bool = False,
        _param_overrides: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one residual query refinement step returning `(h_q_next, step_fin_mask)`.

        Always evaluates `hop_in`/`hop_out` in at least FP32 (or FP64 when `fp64=True` or
        `h_q.dtype == torch.float64`) so narrow FP16 inputs like `[40000, 40000]` NEVER overflow
        the refiner at Step 0 (fixes B8!), preserves exact `h_q.dtype` when `hop_out == 0`, and
        validates backward casts into narrow parameter/state dtypes via `_CheckedToDtypeFn` (fixes R10-3!).
        """
        fp64 = _require_bool(fp64, "fp64")
        with _autocast_disabled(h_q.device):
            if _param_overrides is not None:
                hin_w, hin_b, hout_w, hout_b = _param_overrides
            else:
                hin_w, hin_b = self.hop_in.weight, self.hop_in.bias
                hout_w, hout_b = self.hop_out.weight, self.hop_out.bias

            def _cast_chk(t: torch.Tensor, dst: torch.dtype) -> torch.Tensor:
                if torch.is_grad_enabled() and t.requires_grad:
                    return _CheckedToDtypeFn.apply(t, dst)
                return t.to(dst)

            base = h_init if (self.anchored_query_state and h_init is not None) else h_q
            r_flat = reads.reshape(*base.shape[:-1], self.k_reads * self.d_mem)
            act_fn = get_activation_fn(self.activation)

            use_64 = bool(fp64 or base.dtype == torch.float64 or hin_w.dtype == torch.float64)
            # Promote refiner MLP to FP64 when FP32 risks overflow (e.g., h = 2e38 with grad enabled; fixes R2-B15!)
            # while keeping the live autograd graph connected to `hop_in` and `hop_out`!
            promote_64 = use_64
            if not promote_64:
                max_mag = 0.0
                if base.numel() > 0:
                    max_mag = max(max_mag, float(base.detach().abs().amax().item()))
                if r_flat.numel() > 0:
                    max_mag = max(max_mag, float(r_flat.detach().abs().amax().item()))
                if (not math.isfinite(max_mag)) or max_mag > 1e18:
                    promote_64 = True

            work_dtype = torch.float64 if promote_64 else torch.float32
            base_w = _cast_chk(base, work_dtype)
            r_w = _cast_chk(r_flat, work_dtype)
            base_fin = torch.isfinite(base).all(dim=-1) & torch.isfinite(base_w).all(dim=-1)
            r_fin = torch.isfinite(r_flat).all(dim=-1) & torch.isfinite(r_w).all(dim=-1)

            # Fast overflow-safe zero-init check: if hop_out is identically zero and grad is disabled,
            # return exact `base` without touching `hop_in` (guarantees bit-exact Step-0 equivalence for ANY finite dtype!).
            out_is_zero = (
                (not torch.is_grad_enabled())
                and bool((hout_w == 0.0).all().item())
                and (hout_b is None or bool((hout_b == 0.0).all().item()))
            )
            if out_is_zero:
                step_fin = base_fin & r_fin
                out = base.double() if fp64 else base
                return torch.where(step_fin.unsqueeze(-1), out, torch.zeros_like(out)), step_fin

            cat_w = torch.cat((base_w, r_w), dim=-1)
            cat_fin = base_fin & r_fin & torch.isfinite(cat_w).all(dim=-1)
            cat_safe = torch.where(cat_fin.unsqueeze(-1), cat_w, torch.zeros_like(cat_w))
            pre = F.linear(
                cat_safe,
                _cast_chk(hin_w, work_dtype),
                None if hin_b is None else _cast_chk(hin_b, work_dtype),
            )
            # Dynamic FP64 fallback if FP32 `hop_in` overflowed on finite inputs (e.g. huge weights; R2-B15!)
            if work_dtype != torch.float64 and bool((cat_fin & (~torch.isfinite(pre).all(dim=-1))).any().item()):
                work_dtype = torch.float64
                base_w = _cast_chk(base, torch.float64)
                r_w = _cast_chk(r_flat, torch.float64)
                base_fin = torch.isfinite(base).all(dim=-1) & torch.isfinite(base_w).all(dim=-1)
                r_fin = torch.isfinite(r_flat).all(dim=-1) & torch.isfinite(r_w).all(dim=-1)
                cat_w = torch.cat((base_w, r_w), dim=-1)
                cat_fin = base_fin & r_fin & torch.isfinite(cat_w).all(dim=-1)
                cat_safe = torch.where(cat_fin.unsqueeze(-1), cat_w, torch.zeros_like(cat_w))
                pre = F.linear(
                    cat_safe,
                    _cast_chk(hin_w, torch.float64),
                    None if hin_b is None else _cast_chk(hin_b, torch.float64),
                )
            pre_fin = cat_fin & torch.isfinite(pre).all(dim=-1)
            pre_safe = torch.where(pre_fin.unsqueeze(-1), pre, torch.zeros_like(pre))
            mid = act_fn(pre_safe)
            mid_fin = pre_fin & torch.isfinite(mid).all(dim=-1)
            mid_safe = torch.where(mid_fin.unsqueeze(-1), mid, torch.zeros_like(mid))
            delta = F.linear(
                mid_safe,
                _cast_chk(hout_w, work_dtype),
                None if hout_b is None else _cast_chk(hout_b, work_dtype),
            )
            d_fin = mid_fin & torch.isfinite(delta).all(dim=-1)
            d_safe = torch.where(d_fin.unsqueeze(-1), delta, torch.zeros_like(delta))
            h_next_w = base_w + d_safe
            if fp64:
                out_fin = d_fin & torch.isfinite(h_next_w).all(dim=-1)
                return torch.where(out_fin.unsqueeze(-1), h_next_w, torch.zeros_like(h_next_w)), out_fin

            # Preserve original `base.dtype` cleanly (no spurious FP64 -> FP32 narrowing; fixes B8 + R2-B15 + R10-3!)
            h_next = _cast_chk(h_next_w, base.dtype) if h_next_w.dtype != base.dtype else h_next_w
            out_fin = d_fin & torch.isfinite(h_next_w).all(dim=-1) & torch.isfinite(h_next).all(dim=-1)
            return torch.where(out_fin.unsqueeze(-1), h_next, torch.zeros_like(h_next)), out_fin

    def _project_query_impl(
        self,
        h_q: torch.Tensor,
        *,
        eps: float = 1e-6,
        fp64: bool = False,
        keep_f64_grad: bool = False,
        _wq_override: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Internal query projection with end-to-end FP64 backward accumulation & hook/overflow guards (R4-B5 + R7-B9 + R8-B4/B5 + R9-B5/B6 + R10-3!)."""
        b, q_len, _ = h_q.shape
        wq = self.semantic_head.wq
        with _autocast_disabled(h_q.device):
            if torch.is_grad_enabled():
                # R9-B6 FIX: Reject hooks/overridden forward on `wq` during differentiable projection
                # rather than silently falling back to an overflowing native-dtype backward!
                _check_linear_standard_and_no_hooks(wq, "semantic_head.wq")
            wq_w = wq.weight if _wq_override is None else _wq_override[0]
            wq_b = wq.bias if _wq_override is None else _wq_override[1]
            if fp64:
                h_fin = torch.isfinite(h_q).all(dim=-1)
                h_safe = torch.where(h_fin.unsqueeze(-1), h_q, torch.zeros_like(h_q))
                if torch.is_grad_enabled():
                    # R9-B5 FIX: Preserve raw input/weight dtypes into `_CheckedLinearFP64BwdFn` so FP64->FP32/FP16
                    # gradient narrowing is checked post-cast (raising ValueError on overflow instead of silent inf)!
                    q_raw = _CheckedLinearFP64BwdFn.apply(h_safe, wq_w, wq_b, False, True)
                else:
                    q_raw = F.linear(
                        h_safe.double(),
                        wq_w.double(),
                        None if wq_b is None else wq_b.double(),
                    )
                q_fin = h_fin & torch.isfinite(q_raw).all(dim=-1)
                q_safe = torch.where(q_fin.unsqueeze(-1), q_raw, torch.zeros_like(q_raw))
                q_norm, q_pre_norm = _safe_l2_normalize_fp64(
                    q_safe.view(b, q_len, self.k_reads, self.d_mem), eps=eps
                )
                return q_norm, q_pre_norm.detach(), q_fin

            # R7-B9 FIX: Reject unsupported FP32 normalization epsilon BEFORE building the FP32 autograd graph!
            eps_f32 = _validate_pos_float(eps, "eps")
            eps_f32_min = 1e-11 * float(max(1, self.d_mem))
            if eps_f32 < eps_f32_min or eps_f32 > 1e30:
                raise ValueError(
                    f"Unsupported FP32 normalization q_eps={eps_f32!r}; must lie in [{eps_f32_min:.2e}, 1e30] "
                    f"for overflow-/underflow-free FP32 forward and backward (use fp64=True for extreme q_eps)"
                )
            w_dt = wq_w.dtype
            h_cast_det = h_q.detach().to(w_dt)
            h_fin = torch.isfinite(h_q).all(dim=-1) & torch.isfinite(h_cast_det).all(dim=-1)
            h_safe_orig = torch.where(h_fin.unsqueeze(-1), h_q, torch.zeros_like(h_q))
            if torch.is_grad_enabled():
                # R8-B4 + R8-B5 + R9-B6 FIX: Exact native-dtype forward, FP64 backward accumulation through wq + L2-norm!
                q_f32_box = _CheckedLinearFP64BwdFn.apply(h_safe_orig, wq_w, wq_b, True, True)
                q_fin = h_fin & torch.isfinite(q_f32_box).all(dim=-1)
                q_safe = torch.where(q_fin.unsqueeze(-1), q_f32_box, torch.zeros_like(q_f32_box))
                q_view = q_safe.view(b, q_len, self.k_reads, self.d_mem)
                q_norm = _PreservingL2NormalizeFn.apply(q_view, eps_f32, keep_f64_grad)
                q_pre_norm = _safe_vec_norm_fp64(q_view.detach().float(), dim=-1)
                return q_norm, q_pre_norm, q_fin

            h_cast = h_safe_orig.to(w_dt)
            q_raw = wq(h_cast)
            q_f32 = q_raw.float()
            q_fin = h_fin & torch.isfinite(q_raw).all(dim=-1) & torch.isfinite(q_f32).all(dim=-1)
            q_safe = torch.where(q_fin.unsqueeze(-1), q_f32, torch.zeros_like(q_f32))
            q_view = q_safe.view(b, q_len, self.k_reads, self.d_mem)
            q_norm = v66._safe_l2_normalize(q_view, eps=eps_f32)
            if keep_f64_grad:
                q_norm = q_norm.double()
            q_pre_norm = _safe_vec_norm_fp64(q_view, dim=-1)
            return q_norm, q_pre_norm, q_fin

    def project_query(
        self,
        h_q: torch.Tensor,
        *,
        eps: float = 1e-6,
        fp64: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project `h_q [B, Q, rail_dim]` through `semantic_head.wq` & L2-normalize per head (autocast-safe; R4-B5 + R7-B9 + R8-B4!)."""
        fp64 = _require_bool(fp64, "fp64")
        return self._project_query_impl(h_q, eps=eps, fp64=fp64, keep_f64_grad=False)

    def _dense_lipschitz_upper_bound(
        self,
        k_mem: torch.Tensor | None,
        v_mem: torch.Tensor | None,
        *,
        m_v: float | None = None,
        r_k: float | None = None,
        taus: Sequence[float] | torch.Tensor | None = None,
        outward_eps: float = 1e-12,
    ) -> tuple[float, list[float], float, float]:
        """Compute exact FP64 per-head `L_{y,k} = 2 * tau_k * M_v * R_K` and max `L_y` (validated; B13 + Part6-B2!)."""
        out_eps = _validate_nonneg_float(outward_eps, "outward_eps")
        if taus is None:
            tau_vec = self.semantic_head.log_tau.detach().float().clamp(-4.0, 4.0).exp().double().tolist()
        elif isinstance(taus, torch.Tensor):
            if taus.dtype == torch.bool:
                raise ValueError("taus tensor cannot have bool dtype")
            tau_vec = taus.detach().double().reshape(-1).tolist()
        else:
            tau_vec = [_validate_nonneg_float(t, "tau") for t in taus]
        if len(tau_vec) != self.k_reads:
            raise ValueError(f"Expected {self.k_reads} tau values, got {len(tau_vec)}")
        for t in tau_vec:
            _validate_nonneg_float(t, "tau")

        obs_rk: float | None = None
        if k_mem is not None and k_mem.numel() > 0:
            k64 = k_mem.detach().double()
            if not bool(torch.isfinite(k64).all().item()):
                # Reject nonfinite supplied memory independently of r_k (fixes R3-B14!)
                raise ValueError("k_mem contains nonfinite values")
            obs_rk = float(_safe_vec_norm_fp64(k64, dim=-1).max().item())
        if r_k is None:
            r_k_val = _up((obs_rk if obs_rk is not None else 1.0) * (1.0 + out_eps))
        else:
            r_k_val = _validate_nonneg_float(r_k, "r_k")
            if obs_rk is not None and obs_rk > r_k_val:
                raise ValueError(f"Key norm bound violated: max ||k_mem||_2 = {obs_rk} > r_k = {r_k_val}")

        obs_mv: float | None = None
        if v_mem is not None and v_mem.numel() > 0:
            v64 = v_mem.detach().double()
            if not bool(torch.isfinite(v64).all().item()):
                raise ValueError("v_mem contains nonfinite values")
            obs_mv = float(_safe_vec_norm_fp64(v64, dim=-1).max().item())
        if m_v is None:
            m_v_val = _up((obs_mv if obs_mv is not None else math.sqrt(float(self.d_mem))) * (1.0 + out_eps))
        else:
            m_v_val = _validate_nonneg_float(m_v, "m_v")
            if obs_mv is not None and obs_mv > m_v_val:
                raise ValueError(f"Value norm bound violated: max ||v_mem||_2 = {obs_mv} > m_v = {m_v_val}")

        l_y_per_head: list[float] = []
        for t in tau_vec:
            log_tmr = _log_prod_up([2.0, t, m_v_val, r_k_val])
            l_y_per_head.append(_exp_from_log_up(log_tmr))
        l_y_max = max(l_y_per_head, default=0.0)
        return l_y_max, l_y_per_head, m_v_val, r_k_val

    def retrieve_multihop(
        self,
        h_sel_q: torch.Tensor,          # [B, Q, rail_dim]
        k_mem: torch.Tensor,            # [B, M, K_read, d_mem]
        v_mem: torch.Tensor,            # [B, M, K_read, d_mem]
        vis_mask: torch.Tensor,         # [B, Q, M]
        *,
        mode: str = "dense",
        max_hops: int | None = None,
        halt_tol: float | None = None,
        use_default_halt_tol: bool = True,
        require_state_convergence: bool | None = None,
        page_size: int | None = None,
        open_pages: int | None = None,
        mem_nonfin_bm: torch.Tensor | None = None,
        retrieve_fn: Callable[..., Any] | None = None,
        cert_layout: str = "auto",
        return_aux: bool = False,
        record_hop_reads: bool = False,
        fp64: bool = False,
        q_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        """Execute `1 .. H` iterative semantic queries over the SAME `(k_mem, v_mem, vis_mask)`.

        Differentiable dense multi-hop retrieval supports first-order differentiation only
        (`once_differentiable` on custom FP64-accumulating backward functions; double backward is
        explicitly rejected rather than returning approximate Hessians). Fixes B7, B8, B9, R6-B6,
        R7-B5..B9, R8-B3..B7, and R9-B4..B7.
        """
        use_default_halt_tol = _require_bool(use_default_halt_tol, "use_default_halt_tol")
        return_aux = _require_bool(return_aux, "return_aux")
        record_hop_reads = _require_bool(record_hop_reads, "record_hop_reads")
        fp64 = _require_bool(fp64, "fp64")
        if cert_layout not in ("auto", "bkq", "bqk"):
            raise ValueError(f"cert_layout must be 'auto', 'bkq', or 'bqk', got {cert_layout!r}")
        if require_state_convergence is not None:
            require_state_convergence = _require_bool(require_state_convergence, "require_state_convergence")
        if retrieve_fn is None and mode not in ("dense", "paged"):
            raise ValueError(f"mode must be 'dense' or 'paged' when retrieve_fn is None, got {mode!r}")
        if retrieve_fn is None and mode == "paged":
            # R7-B5 FIX: Built-in paged retriever ALWAYS emits head-major [B, K, Q] certs -> reject 'bqk'!
            if cert_layout == "bqk":
                raise ValueError(
                    "Built-in mode='paged' emits canonical head-major [B, K, Q] certificates; "
                    "cert_layout='bqk' is incompatible (pass cert_layout='auto' or 'bkq')"
                )
            # R7-B6 FIX: Built-in paged retriever casts q/k/v to FP32 internally -> reject fp64=True!
            if fp64:
                raise ValueError(
                    "Built-in mode='paged' executes in FP32 and does not support fp64=True; "
                    "use mode='dense' for FP64 retrieval or fp64=False for paged FP32 retrieval"
                )
        if max_hops is None:
            h_cap = self.max_hops
        else:
            if isinstance(max_hops, bool) or (not isinstance(max_hops, int)) or max_hops < 1:
                raise ValueError(f"max_hops must be an integer >= 1, got {max_hops!r}")
            h_cap = max_hops
        eff_halt = (self.halt_tol if (halt_tol is None and use_default_halt_tol) else halt_tol)
        if eff_halt is not None:
            eff_halt = _validate_nonneg_float(eff_halt, "halt_tol")
        q_eps = _validate_pos_float(q_eps, "q_eps")
        req_state_conv = (
            self.require_state_convergence
            if require_state_convergence is None
            else bool(require_state_convergence)
        )

        b, q_len, _ = h_sel_q.shape
        m_len = k_mem.size(1)
        device = h_sel_q.device
        work_dtype = torch.float64 if fp64 else torch.float32
        if b == 0 or q_len == 0:
            empty_r = h_sel_q.new_zeros((b, q_len, self.k_reads, self.d_mem), dtype=work_dtype)
            empty_bad = h_sel_q.new_zeros((b, self.k_reads, q_len), dtype=torch.bool)
            return empty_r, empty_bad, ({} if return_aux else None)

        # ---- B7 FIX: Compute visible invalid-memory mask INDEPENDENTLY of retrieval backend! ----
        vis_b = vis_mask.bool()
        rec_fin_bmk = torch.isfinite(k_mem).all(dim=-1) & torch.isfinite(v_mem).all(dim=-1)  # [B, M, K]
        if mem_nonfin_bm is not None:
            rec_fin_bmk = rec_fin_bmk & (~mem_nonfin_bm.bool()).unsqueeze(-1)
        rec_fin_bkm = rec_fin_bmk.permute(0, 2, 1)  # [B, K, M]
        vis_mem_bad_bkq = (vis_b.unsqueeze(1) & (~rec_fin_bkm).unsqueeze(2)).any(dim=-1)  # [B, K, Q]
        k_mem_safe = torch.where(rec_fin_bmk.unsqueeze(-1), k_mem, torch.zeros_like(k_mem))
        v_mem_safe = torch.where(rec_fin_bmk.unsqueeze(-1), v_mem, torch.zeros_like(v_mem))

        # R7-B7 FIX: Validate built-in paged backend radius premises (unit-ball keys ||k||_2 <= 1,
        # SoftBall payloads ||v||_2 <= sqrt(d_mem)) on visible finite records BEFORE dispatch!
        if retrieve_fn is None and mode == "paged":
            vis_any_bm = vis_b.any(dim=1)  # [B, M]
            vis_rec_bmk = vis_any_bm.unsqueeze(-1) & rec_fin_bmk  # [B, M, K]
            if bool(vis_rec_bmk.any().item()):
                k_f32_chk = k_mem_safe.float()
                v_f32_chk = v_mem_safe.float()
                if (not bool(torch.isfinite(k_f32_chk[vis_rec_bmk]).all().item())) or (
                    not bool(torch.isfinite(v_f32_chk[vis_rec_bmk]).all().item())
                ):
                    raise ValueError(
                        "Visible memory overflows FP32 in mode='paged'; use mode='dense' for extreme-scale memory"
                    )
                k_vis_norms = _safe_vec_norm_fp64(k_f32_chk, dim=-1, upper=True)[vis_rec_bmk]
                v_vis_norms = _safe_vec_norm_fp64(v_f32_chk, dim=-1, upper=True)[vis_rec_bmk]
                # R9 Adv A2 FIX: Literal unit-ball key (||k||_2 <= 1.0) & SoftBall payload (||v||_2 <= sqrt(d_mem)) premises!
                k_lim = 1.0
                v_lim = 1.0 if self.d_mem == 1 else _up(math.sqrt(float(self.d_mem)) * (1.0 + 16.0 * _EPS64))
                max_kn = float(k_vis_norms.max().item())
                max_vn = float(v_vis_norms.max().item())
                if max_kn > k_lim:
                    raise ValueError(
                        f"Built-in mode='paged' requires unit-ball keys (||k||_2 <= 1.0), got max ||k||_2={max_kn}; "
                        "normalize keys or use mode='dense'"
                    )
                if max_vn > v_lim:
                    raise ValueError(
                        f"Built-in mode='paged' assumes SoftBall payloads (||v||_2 <= sqrt(d_mem)={math.sqrt(float(self.d_mem)):.6g}), "
                        f"got max ||v||_2={max_vn}; use mode='dense' for arbitrary external payloads"
                    )

        use_f64_q_grad = bool((not fp64) and (retrieve_fn is None) and (mode == "dense") and torch.is_grad_enabled())

        # R10-3 + R11-3 FIX: Wrap differentiable inputs & shared parameters in ONE shared
        # `_CheckedGradBarrierFn` per unique `id(tensor)` (so aliased `k_mem is v_mem` and multi-hop
        # sums accumulate BEFORE overflow validation!) and reject distinct overlapping-storage tensors!
        wq_is_std = bool(type(self.semantic_head.wq) is nn.Linear)
        (
            h_in_use,
            k_mem_use,
            v_mem_use,
            log_tau_use,
            null_logit_use,
            wq_w_b,
            wq_b_b,
            hin_w_b,
            hin_b_b,
            hout_w_b,
            hout_b_b,
        ) = _wrap_shared_grad_barriers(
            [
                ("h_sel_q", h_sel_q),
                ("k_mem", k_mem),
                ("v_mem", v_mem),
                ("semantic_head.log_tau", self.semantic_head.log_tau),
                ("semantic_head.null_logit", self.semantic_head.null_logit),
                ("semantic_head.wq.weight", self.semantic_head.wq.weight if wq_is_std else None),
                ("semantic_head.wq.bias", self.semantic_head.wq.bias if wq_is_std else None),
                ("hop_in.weight", self.hop_in.weight),
                ("hop_in.bias", self.hop_in.bias),
                ("hop_out.weight", self.hop_out.weight),
                ("hop_out.bias", self.hop_out.bias),
            ]
        )
        assert h_in_use is not None and k_mem_use is not None and v_mem_use is not None
        assert log_tau_use is not None and null_logit_use is not None
        wq_override: tuple[torch.Tensor, torch.Tensor | None] | None = None
        if torch.is_grad_enabled() and wq_is_std:
            assert wq_w_b is not None
            wq_override = (wq_w_b, wq_b_b)
        hop_param_overrides: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None] | None = None
        if torch.is_grad_enabled():
            assert hin_w_b is not None and hout_w_b is not None
            hop_param_overrides = (hin_w_b, hin_b_b, hout_w_b, hout_b_b)
        k_mem_safe_use = torch.where(rec_fin_bmk.unsqueeze(-1), k_mem_use, torch.zeros_like(k_mem_use))
        v_mem_safe_use = torch.where(rec_fin_bmk.unsqueeze(-1), v_mem_use, torch.zeros_like(v_mem_use))

        def _call_retriever(
            q_in: torch.Tensor, hop_idx: int
        ) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
            with _autocast_disabled(device):
                if retrieve_fn is not None:
                    res = retrieve_fn(q_in, k_mem_safe_use, v_mem_safe_use, vis_b, hop_idx)
                    if isinstance(res, tuple):
                        r_out, h_info = res[0], (res[1] if len(res) > 1 and isinstance(res[1], dict) else {})
                    else:
                        r_out, h_info = res, {}
                    r_work = r_out.to(work_dtype)
                    r_fin = torch.isfinite(r_work).all(dim=-1)
                    bad_bkq = (~r_fin).permute(0, 2, 1) | vis_mem_bad_bkq
                    r_safe = torch.where(r_fin.unsqueeze(-1), r_work, torch.zeros_like(r_work))
                    return r_safe, h_info, bad_bkq
                if mode == "dense":
                    if fp64:
                        r_out, w_mem, bad_bkq = _dense_retrieve_fp64(
                            q_in, k_mem_use, v_mem_use, vis_b,
                            log_tau_use, null_logit_use,
                            need_weights=bool(return_aux),
                            mem_nonfin_bm=mem_nonfin_bm,
                            fp32_io_parity=False,
                        )
                        bad_bkq = bad_bkq | vis_mem_bad_bkq
                        info = {"weights": w_mem} if return_aux else {}
                        return r_out, info, bad_bkq
                    # R8-B5 + R8-B7 FIX: Route FP32 dense retrieval through `_dense_retrieve_fp64(..., fp32_io_parity=True)`
                    # (0-ULP bit-exact FP32 forward parity + exact `(row_max, z)` FP64 backward!).
                    r_out, w_mem, bad_bkq = _dense_retrieve_fp64(
                        q_in, k_mem_use, v_mem_use, vis_b,
                        log_tau_use, null_logit_use,
                        need_weights=bool(return_aux),
                        mem_nonfin_bm=mem_nonfin_bm,
                        fp32_io_parity=True,
                    )
                    bad_bkq = bad_bkq | vis_mem_bad_bkq
                    info = {"weights": w_mem} if return_aux else {}
                    return r_out, info, bad_bkq
                r_out, cert_info, bad_bkq = self.semantic_head.retrieve_paged(
                    q_in.float(), k_mem_use.float(), v_mem_use.float(), vis_b,
                    page_size=page_size, open_pages=open_pages,
                    mem_nonfin_bm=mem_nonfin_bm,
                    return_bad_mask=True,
                    need_cert=bool(return_aux),
                )
                bad_bkq = bad_bkq | vis_mem_bad_bkq
                return r_out.to(work_dtype), {"cert": cert_info}, bad_bkq

        # ---- B9 + R2-B12 FIX: Numerically sound pre-halt check (includes subnormal tiny floor!) ----
        can_pre_halt = (eff_halt is not None) and (not torch.is_grad_enabled()) and (retrieve_fn is None)
        l_y_pre_halt = float("inf")
        eps_pre_halt_num = float("inf")
        if can_pre_halt and mode == "dense":
            l_y_pre_halt, _, m_v_ph, _ = self._dense_lipschitz_upper_bound(k_mem_safe, v_mem_safe)
            u_ret, tiny_ret = _unit_roundoff(torch.float64 if fp64 else torch.float32)
            eps_pre_halt_num = (
                0.0
                if m_v_ph == 0.0
                else (
                    _gamma(m_len + self.d_mem + 16, u_ret) * math.sqrt(float(self.k_reads)) * m_v_ph
                    + 2.0 * math.sqrt(float(self.k_reads * self.d_mem)) * tiny_ret
                )
            )

        # Preserve exact input dtype when fp64=False (B8!) and check FP64->input dtype cast in backward when fp64=True (R10-3!)
        if fp64:
            h_init = (
                _CheckedToDtypeFn.apply(h_in_use, torch.float64)
                if (torch.is_grad_enabled() and h_in_use.requires_grad and h_in_use.dtype != torch.float64)
                else h_in_use.double()
            )
        else:
            h_init = h_in_use
        h_q = h_init
        active_bq = torch.ones((b, q_len), device=device, dtype=torch.bool)
        hops_used = torch.ones((b, q_len), device=device, dtype=torch.int64)
        q_bad_bkq = torch.zeros((b, self.k_reads, q_len), device=device, dtype=torch.bool)

        q_cur, q_pre_norm_1, q_fin_1 = self._project_query_impl(
            h_q, eps=q_eps, fp64=fp64, keep_f64_grad=use_f64_q_grad, _wq_override=wq_override
        )
        q_bad_bkq = q_bad_bkq | (~q_fin_1).unsqueeze(1)
        reads_cur, hop1_info, bad_1 = _call_retriever(q_cur, 0)
        q_bad_bkq = q_bad_bkq | bad_1

        # Dynamic per-row frozen auxiliary state (B9 + R2-B12 + R6-B6 FIX: enforce explicit/unambiguous cert_layout!)
        eff_cert_layout = "bkq" if (retrieve_fn is None and cert_layout == "auto") else cert_layout

        def _row_mask_for_tensor(t: torch.Tensor, mask_bq: torch.Tensor, key_name: str = "") -> torch.Tensor | None:
            is_bkq = (t.ndim >= 3 and t.shape[0] == b and t.shape[1] == self.k_reads and t.shape[2] == q_len)
            is_bq = (t.ndim >= 2 and t.shape[0] == b and t.shape[1] == q_len)
            if eff_cert_layout == "bkq":
                if is_bkq:
                    return mask_bq.view(b, 1, q_len, *([1] * (t.ndim - 3)))
                if t.ndim == 2 and is_bq:
                    return mask_bq.view(b, q_len)
                return None
            if eff_cert_layout == "bqk":
                if is_bq:
                    return mask_bq.view(b, q_len, *([1] * (t.ndim - 2)))
                return None
            # eff_cert_layout == "auto" (custom retrieve_fn): reject ambiguous Q == K >= 2 shapes (fixes R6-B6!)
            if is_bkq and is_bq and q_len > 1:
                raise ValueError(
                    f"Ambiguous custom callback cert tensor {key_name!r} of shape {tuple(t.shape)} "
                    f"when Q == K == {q_len}; pass cert_layout='bkq' or cert_layout='bqk' explicitly"
                )
            if is_bkq:
                return mask_bq.view(b, 1, q_len, *([1] * (t.ndim - 3)))
            if is_bq:
                return mask_bq.view(b, q_len, *([1] * (t.ndim - 2)))
            return None

        def _is_num_scalar(v: Any) -> bool:
            return (
                (isinstance(v, (int, float)) and not isinstance(v, bool))
                or (isinstance(v, torch.Tensor) and v.ndim == 0 and v.dtype != torch.bool)
            )

        def _clone_aux_obj(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.detach().clone()
            if isinstance(obj, dict):
                return {k: _clone_aux_obj(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_clone_aux_obj(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_clone_aux_obj(v) for v in obj)
            return obj

        def _nonrow_cat(ct: Any) -> tuple[bool, bool, tuple[int, ...] | None]:
            return (_is_num_scalar(ct), isinstance(ct, torch.Tensor), tuple(ct.shape) if isinstance(ct, torch.Tensor) else None)

        def _snapshot_hop_info(info: dict[str, Any]) -> dict[str, Any]:
            """Deeply clone the ENTIRE callback info dict (dicts, lists, tuples & ALL tensors) at capture time (R5-B8 + R6 Adv!)."""
            return _clone_aux_obj(info)

        hop1_snap = _snapshot_hop_info(hop1_info) if return_aux else {}
        weights_frozen: torch.Tensor | None = None
        has_weights_hop1 = False
        has_cert_hop1 = False
        cert_all_keys_hop1: set[str] = set()
        cert_tensors_frozen: dict[str, torch.Tensor] = {}
        cert_nonrow_keys: set[str] = set()
        cert_nonrow_cat_hop1: dict[str, tuple[bool, bool, tuple[int, ...] | None]] = {}
        if return_aux:
            # R5-B8 FIX: Check 'weights' key presence independently of numel()!
            if "weights" in hop1_snap and isinstance(hop1_snap["weights"], torch.Tensor):
                weights_frozen = hop1_snap["weights"].clone()
                has_weights_hop1 = True
            if "cert" in hop1_snap and isinstance(hop1_snap["cert"], dict):
                has_cert_hop1 = True
                cert_all_keys_hop1 = set(hop1_snap["cert"].keys())
                for ck, ct in hop1_snap["cert"].items():
                    if isinstance(ct, torch.Tensor) and _row_mask_for_tensor(ct, active_bq, ck) is not None:
                        cert_tensors_frozen[ck] = ct.clone()
                    else:
                        cert_nonrow_keys.add(ck)
                        cert_nonrow_cat_hop1[ck] = _nonrow_cat(ct)

        hop_infos: list[dict[str, Any]] = [hop1_snap] if return_aux else []
        hop_deltas: list[float] = []
        q_pre_norm_mins: list[float] = [
            float(q_pre_norm_1.min().item()) if q_pre_norm_1.numel() > 0 else 0.0
        ]
        reads_history: list[torch.Tensor] = [reads_cur.detach().clone()] if (return_aux and record_hop_reads) else []
        hops_executed = 1

        for hop_idx in range(1, h_cap):
            h_q_next, step_fin = self.refine_query_state(
                h_q, reads_cur, h_init=h_init, fp64=fp64, _param_overrides=hop_param_overrides
            )
            q_next, q_pre_next, q_fin_next = self._project_query_impl(
                h_q_next, eps=q_eps, fp64=fp64, keep_f64_grad=use_f64_q_grad, _wq_override=wq_override
            )
            step_ok = step_fin & q_fin_next
            dh_norm = _safe_vec_norm_fp64(h_q_next.double() - h_q.double(), dim=-1)  # [B, Q]

            if can_pre_halt:
                dq_norm = _safe_vec_norm_fp64(
                    (q_next.double() - q_cur.double()).reshape(b, q_len, -1), dim=-1
                )
                # For stateful trajectories (anchored_query_state=False), require exact state invariance
                # (dh_norm == 0) before pre-halting so radial-only changes cannot skip later sign flips (B9)!
                if self.anchored_query_state:
                    exact_fixed = (dq_norm == 0.0)
                    lip_converged = (
                        exact_fixed
                        if (not math.isfinite(l_y_pre_halt) or not math.isfinite(eps_pre_halt_num))
                        else (exact_fixed | ((dq_norm * l_y_pre_halt + eps_pre_halt_num) <= eff_halt))
                    )
                else:
                    lip_converged = (dh_norm == 0.0) & (dq_norm == 0.0)
                pre_halted = active_bq & lip_converged & step_ok
                active_bq = active_bq & (~pre_halted)
                if not bool(active_bq.any().item()):
                    hop_deltas.append(0.0)
                    break

            q_bad_bkq = q_bad_bkq | (active_bq & (~step_ok)).unsqueeze(1)
            reads_next, hop_info_s, bad_s = _call_retriever(q_next, hop_idx)
            q_bad_bkq = q_bad_bkq | (bad_s & active_bq.unsqueeze(1))
            hops_executed = hop_idx + 1

            dr_norm = _safe_vec_norm_fp64(
                (reads_next.double() - reads_cur.double()).reshape(b, q_len, -1), dim=-1
            )
            hop_deltas.append(float(dr_norm[active_bq].max().item()) if bool(active_bq.any().item()) else 0.0)
            q_pre_norm_mins.append(
                float(q_pre_next[active_bq].min().item()) if bool(active_bq.any().item()) else 0.0
            )

            # Update ONLY active (non-halted) queries AND their frozen per-row aux tensors!
            act_h = active_bq.unsqueeze(-1)
            act_r = active_bq.unsqueeze(-1).unsqueeze(-1)
            h_q = torch.where(act_h, h_q_next, h_q)
            q_cur = torch.where(act_r, q_next, q_cur)
            reads_cur = torch.where(act_r, reads_next, reads_cur)
            hops_used = torch.where(active_bq, torch.full_like(hops_used, hop_idx + 1), hops_used)

            if return_aux:
                hop_snap_s = _snapshot_hop_info(hop_info_s)
                hop_infos.append(hop_snap_s)
                # R4-B7 + R5-B8 FIX: Enforce full consistent auxiliary schema across hops (size-independent weights + ALL cert keys & categories!)
                has_w_s = ("weights" in hop_snap_s and isinstance(hop_snap_s["weights"], torch.Tensor))
                if has_w_s != has_weights_hop1:
                    raise ValueError(
                        f"Custom retriever changed 'weights' auxiliary presence at hop {hop_idx + 1}: "
                        f"hop1={has_weights_hop1}, hop{hop_idx + 1}={has_w_s}"
                    )
                if has_weights_hop1 and weights_frozen is not None:
                    w_nxt = hop_snap_s["weights"]
                    if w_nxt.shape != weights_frozen.shape:
                        raise ValueError(
                            f"Custom retriever changed 'weights' shape at hop {hop_idx + 1}: "
                            f"{tuple(weights_frozen.shape)} -> {tuple(w_nxt.shape)}"
                        )
                    if weights_frozen.numel() > 0:
                        weights_frozen = torch.where(active_bq[:, None, :, None], w_nxt, weights_frozen)

                has_cert_s = ("cert" in hop_snap_s and isinstance(hop_snap_s["cert"], dict))
                if has_cert_s != has_cert_hop1:
                    raise ValueError(
                        f"Custom retriever changed 'cert' auxiliary presence at hop {hop_idx + 1}: "
                        f"hop1={has_cert_hop1}, hop{hop_idx + 1}={has_cert_s}"
                    )
                if has_cert_hop1:
                    cert_s = hop_snap_s["cert"]
                    if set(cert_s.keys()) != cert_all_keys_hop1:
                        raise ValueError(
                            f"Custom retriever changed cert auxiliary keys at hop {hop_idx + 1}: "
                            f"hop1={sorted(cert_all_keys_hop1)}, hop{hop_idx + 1}={sorted(cert_s.keys())}"
                        )
                    cur_row_keys = {
                        ck
                        for ck, ct in cert_s.items()
                        if isinstance(ct, torch.Tensor) and _row_mask_for_tensor(ct, active_bq, ck) is not None
                    }
                    if cur_row_keys != set(cert_tensors_frozen.keys()):
                        raise ValueError(
                            f"Custom retriever changed per-row cert auxiliary keys at hop {hop_idx + 1}: "
                            f"hop1={sorted(cert_tensors_frozen.keys())}, hop{hop_idx + 1}={sorted(cur_row_keys)}"
                        )
                    for ck in cert_nonrow_keys:
                        ct = cert_s[ck]
                        cat_s = _nonrow_cat(ct)
                        if cat_s != cert_nonrow_cat_hop1[ck]:
                            raise ValueError(
                                f"Custom retriever changed category/shape of cert key {ck!r} at hop {hop_idx + 1}: "
                                f"{cert_nonrow_cat_hop1[ck]} -> {cat_s}"
                            )
                    for ck, prev_t in list(cert_tensors_frozen.items()):
                        nxt_t = cert_s[ck]
                        if nxt_t.shape != prev_t.shape:
                            raise ValueError(
                                f"Custom retriever changed shape of cert tensor {ck!r} at hop {hop_idx + 1}: "
                                f"{tuple(prev_t.shape)} -> {tuple(nxt_t.shape)}"
                            )
                        m_ck = _row_mask_for_tensor(prev_t, active_bq, ck)
                        if m_ck is not None:
                            cert_tensors_frozen[ck] = torch.where(m_ck, nxt_t, prev_t)
                if record_hop_reads:
                    reads_history.append(reads_cur.detach().clone())

            if eff_halt is not None:
                converged = dr_norm <= eff_halt
                if req_state_conv and (not self.anchored_query_state):
                    # Exact fixed-point state invariance for stateful early stopping (fixes R2-B12!)
                    converged = converged & (dh_norm == 0.0)
                newly_halted = active_bq & converged
                active_bq = active_bq & (~newly_halted)
                if not bool(active_bq.any().item()):
                    break

        aux: dict[str, Any] | None = None
        if return_aux:
            aux = {
                "max_hops_configured": h_cap,
                "hops_executed": hops_executed,
                "hops_used": hops_used,
                "mean_hops_used": float(hops_used.float().mean().item()),
                "hop_deltas": hop_deltas,
                "q_pre_norm_min_per_hop": q_pre_norm_mins,
                "hop_infos": hop_infos,
                "final_h_q": h_q.detach(),
            }
            if record_hop_reads:
                aux["reads_per_hop"] = reads_history
            if weights_frozen is not None:
                # Restore V66 NaN aux semantics on invalid rows (B7!)
                if bool(q_bad_bkq.any().item()):
                    weights_frozen = torch.where(
                        q_bad_bkq.unsqueeze(-1), torch.full_like(weights_frozen, float("nan")), weights_frozen
                    )
                aux["weights"] = weights_frozen
            if has_cert_hop1:
                cert_merged = dict(hop_infos[-1].get("cert", {}))
                cert_merged.update(cert_tensors_frozen)
                recomputed_keys: set[str] = set()
                if "cert_l2_tensor" in cert_tensors_frozen:
                    c_l2 = cert_tensors_frozen["cert_l2_tensor"]
                    cert_merged["mean_cert_l2"] = float(c_l2.double().mean().item()) if c_l2.numel() > 0 else 0.0
                    cert_merged["max_cert_l2"] = float(c_l2.double().max().item()) if c_l2.numel() > 0 else 0.0
                    recomputed_keys.update({"mean_cert_l2", "max_cert_l2"})
                # R4-B7 FIX: Under mixed halting, conservatively aggregate scalar/non-row cert fields
                # across ALL hops that actually produced a final row (never copy only the last hop!)
                mixed_halting = bool((hops_used != hops_executed).any().item())
                if mixed_halting and cert_nonrow_keys:
                    used_hop_indices = sorted({int(hv) - 1 for hv in hops_used.reshape(-1).tolist()})
                    for ck in cert_nonrow_keys:
                        if ck in recomputed_keys:
                            continue
                        vals_ck = [hop_infos[hi]["cert"][ck] for hi in used_hop_indices]
                        if all(_is_num_scalar(v) for v in vals_ck):
                            fvals = [float(v.item()) if isinstance(v, torch.Tensor) else float(v) for v in vals_ck]
                            if any(math.isnan(fv) for fv in fvals):
                                cert_merged[ck] = float("nan")
                            else:
                                cert_merged[ck] = max(fvals)
                        elif all(
                            (torch.equal(v, vals_ck[0]) if isinstance(v, torch.Tensor) else (v == vals_ck[0]))
                            for v in vals_ck
                        ):
                            cert_merged[ck] = vals_ck[0]
                        else:
                            raise ValueError(
                                f"Non-numeric scalar cert key {ck!r} differs across mixed-halted hops {used_hop_indices}"
                            )
                aux["cert"] = cert_merged
        return reads_cur, q_bad_bkq, aux

    def forward(
        self,
        h_full: torch.Tensor,
        meta: v66.MultimodalBatchMeta,
        positions=None,
        mode: str = "dense",
        return_aux: bool = False,
        page_size: int | None = None,
        open_pages: int | None = None,
        *,
        max_hops: int | None = None,
        halt_tol: float | None = None,
        use_default_halt_tol: bool = True,
        require_state_convergence: bool | None = None,
        retrieve_fn: Callable[..., Any] | None = None,
        cert_layout: str = "auto",
        rail_nonfin: torch.Tensor | None = None,
        fp64: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        """Drop-in multi-hop replacement for `SemanticEvidenceHeadV67.forward`."""
        use_default_halt_tol = _require_bool(use_default_halt_tol, "use_default_halt_tol")
        return_aux = _require_bool(return_aux, "return_aux")
        fp64 = _require_bool(fp64, "fp64")
        if require_state_convergence is not None:
            require_state_convergence = _require_bool(require_state_convergence, "require_state_convergence")
        if retrieve_fn is None and mode not in ("dense", "paged"):
            raise ValueError(f"semantic mode must be 'dense' or 'paged', got {mode!r}")
        if meta.fine_mem is not None:
            v66._verify_fine_mem_seal(meta.fine_mem)

        b, n, _ = h_full.shape
        h_sel = v66._select_v66(h_full, positions)
        squeezed = h_sel.ndim == 2
        h_sel_q = h_sel.unsqueeze(1) if squeezed else h_sel
        if b == 0 or n == 0 or h_sel_q.size(1) == 0:
            return h_sel, ({} if return_aux else None)

        q_doc = v66._select_v66(meta.doc_id.to(torch.int64), positions)
        q_ev = v66._select_v66(meta.event_id.to(torch.int64), positions)
        if q_doc.ndim == 1:
            q_doc = q_doc.unsqueeze(1)
            q_ev = q_ev.unsqueeze(1)

        with _autocast_disabled(h_full.device):
            k_mem, v_mem, m_doc, m_ev, m_valid, n_fine, mem_nonfin = self.semantic_head._build_memory(
                h_full, meta, rail_nonfin=rail_nonfin, return_nonfin=True
            )
            h_sel_cast = h_sel_q.to(self.semantic_head.wq.weight.dtype)
            h_sel_fin = torch.isfinite(h_sel_q).all(dim=-1) & torch.isfinite(h_sel_cast).all(dim=-1)
            if rail_nonfin is not None:
                rn_sel = v66._select_v66(rail_nonfin.bool(), positions)
                if rn_sel.ndim == 1:
                    rn_sel = rn_sel.unsqueeze(1)
                h_sel_fin = h_sel_fin & (~rn_sel)
            h_sel_clean = torch.where(h_sel_fin.unsqueeze(-1), h_sel_q, torch.zeros_like(h_sel_q))

            vis_mask = (
                m_valid.unsqueeze(1)
                & (m_doc.unsqueeze(1) == q_doc.unsqueeze(2))
                & (m_ev.unsqueeze(1) <= q_ev.unsqueeze(2))
            )

            reads_clean, q_bad_bkq, aux = self.retrieve_multihop(
                h_sel_clean,
                k_mem,
                v_mem,
                vis_mask,
                mode=mode,
                max_hops=max_hops,
                halt_tol=halt_tol,
                use_default_halt_tol=use_default_halt_tol,
                require_state_convergence=require_state_convergence,
                page_size=page_size,
                open_pages=open_pages,
                mem_nonfin_bm=mem_nonfin,
                retrieve_fn=retrieve_fn,
                cert_layout=cert_layout,
                return_aux=return_aux,
                fp64=fp64,
            )
            q_bad_bkq = q_bad_bkq | (~h_sel_fin).unsqueeze(1)
            if return_aux and aux is not None:
                if "weights" in aux and isinstance(aux["weights"], torch.Tensor) and aux["weights"].numel() > 0:
                    if bool(q_bad_bkq.any().item()):
                        aux["weights"] = torch.where(
                            q_bad_bkq.unsqueeze(-1),
                            torch.full_like(aux["weights"], float("nan")),
                            aux["weights"],
                        )
                aux["n_fine"] = n_fine
                aux["vis_mask"] = vis_mask.detach().clone()

            q_bad_bq = q_bad_bkq.any(dim=1) | (~h_sel_fin)
            if fp64:
                def _to64(t: torch.Tensor) -> torch.Tensor:
                    if torch.is_grad_enabled() and t.requires_grad:
                        return _CheckedToDtypeFn.apply(t, torch.float64)
                    return t.double()

                h_c64 = _to64(h_sel_clean)
                fus_in_64 = torch.cat((h_c64, _to64(reads_clean).reshape(b, h_sel_q.size(1), -1)), dim=-1)
                fi_fin = torch.isfinite(fus_in_64).all(dim=-1)
                fi_safe = torch.where(fi_fin.unsqueeze(-1), fus_in_64, torch.zeros_like(fus_in_64))
                pre = F.linear(
                    fi_safe,
                    _to64(self.semantic_head.fusion_in.weight),
                    None if self.semantic_head.fusion_in.bias is None else _to64(self.semantic_head.fusion_in.bias),
                )
                pre_fin = fi_fin & torch.isfinite(pre).all(dim=-1)
                pre_safe = torch.where(pre_fin.unsqueeze(-1), pre, torch.zeros_like(pre))
                dh_mid = F.silu(pre_safe)
                dh_mid_fin = pre_fin & torch.isfinite(dh_mid).all(dim=-1)
                dh_mid_safe = torch.where(dh_mid_fin.unsqueeze(-1), dh_mid, torch.zeros_like(dh_mid))
                delta_h = F.linear(
                    dh_mid_safe,
                    _to64(self.semantic_head.fusion_out.weight),
                    None if self.semantic_head.fusion_out.bias is None else _to64(self.semantic_head.fusion_out.bias),
                )
                dh_fin = dh_mid_fin & torch.isfinite(delta_h).all(dim=-1)
                q_bad_bq = q_bad_bq | (~dh_fin)
                out_64 = h_c64 + torch.where(dh_fin.unsqueeze(-1), delta_h, torch.zeros_like(delta_h))
                out = out_64
                out_fin = torch.isfinite(out).all(dim=-1)
                q_bad_bq = q_bad_bq | (~out_fin)
            else:
                fus_raw = torch.cat((h_sel_clean.float(), reads_clean.float().reshape(b, h_sel_q.size(1), -1)), dim=-1)
                fus_in = fus_raw.to(self.semantic_head.fusion_in.weight.dtype)
                fus_in_fin = torch.isfinite(fus_raw).all(dim=-1) & torch.isfinite(fus_in).all(dim=-1)
                fus_in_safe = torch.where(fus_in_fin.unsqueeze(-1), fus_in, torch.zeros_like(fus_in))
                pre = self.semantic_head.fusion_in(fus_in_safe)
                pre_fin = torch.isfinite(pre).all(dim=-1) & torch.isfinite(pre.float()).all(dim=-1)
                pre_safe = torch.where(pre_fin.unsqueeze(-1), pre, torch.zeros_like(pre))
                dh_mid = F.silu(pre_safe)
                dh_mid_fin = pre_fin & torch.isfinite(dh_mid).all(dim=-1)
                dh_mid_safe = torch.where(dh_mid_fin.unsqueeze(-1), dh_mid, torch.zeros_like(dh_mid))
                delta_h_raw = self.semantic_head.fusion_out(dh_mid_safe)
                delta_h = delta_h_raw.float()
                dh_fin = torch.isfinite(delta_h_raw).all(dim=-1) & torch.isfinite(delta_h).all(dim=-1)
                q_bad_bq = q_bad_bq | (~(fus_in_fin & dh_mid_fin & dh_fin))
                delta_h_safe = torch.where(dh_fin.unsqueeze(-1), delta_h, torch.zeros_like(delta_h))
                out_f32 = h_sel_clean.float() + delta_h_safe
                out = out_f32.to(h_full.dtype)
                out_fin = torch.isfinite(out_f32).all(dim=-1) & torch.isfinite(out).all(dim=-1)
                q_bad_bq = q_bad_bq | (~out_fin)

            if bool(q_bad_bq.any().item()):
                out = torch.where(q_bad_bq.unsqueeze(-1), torch.full_like(out, float("nan")), out)
        if squeezed:
            out = out.squeeze(1)
        return out, aux

    def forward_model(
        self,
        model: v66.ChordV66,
        state: v66.ChordV66State,
        positions=None,
        semantic_mode: str | None = None,
        return_aux: bool = False,
        page_size: int | None = None,
        open_pages: int | None = None,
        *,
        max_hops: int | None = None,
        halt_tol: float | None = None,
        use_default_halt_tol: bool = True,
        require_state_convergence: bool | None = None,
        retrieve_fn: Callable[..., Any] | None = None,
        cert_layout: str = "auto",
        allow_unbound_rails: bool = False,
        fp64: bool = False,
    ):
        """End-to-end terminal readout on ANY `ChordV67` / `ChordV66` state using multi-hop reasoning."""
        return_aux = _require_bool(return_aux, "return_aux")
        use_default_halt_tol = _require_bool(use_default_halt_tol, "use_default_halt_tol")
        allow_unbound_rails = _require_bool(allow_unbound_rails, "allow_unbound_rails")
        fp64 = _require_bool(fp64, "fp64")
        if require_state_convergence is not None:
            require_state_convergence = _require_bool(require_state_convergence, "require_state_convergence")
        model._validate_state_rails(state.u, state.v, state.uq, state.vq, state.x0, require_x0=False)
        if model.terminal_readout is not None and state.meta.route is None:
            raise ValueError("Terminal copy readout enabled: state.meta.route cannot be stripped before read()")
        exec_snap, _, _ = v66._resolve_rail_exec_snapshot(
            (state.u, state.v, state.uq, state.vq),
            ("u", "v", "uq", "vq"),
            getattr(state, "_exec_snapshot", None),
            state.meta,
            model_id=id(model),
            expected_layer_pos=None,
            x0=state.x0,
            allow_unbound=allow_unbound_rails,
        )
        meta = model._ensure_valid_meta(
            state.meta,
            expected_bn=(state.u.size(0), state.u.size(1)),
            expected_device=state.u.device,
            require_route=bool(model.terminal_readout is not None),
            exec_snapshot=exec_snap,
        )
        rail_avg = (state.u + state.v) * 0.5
        rail_bad = ~torch.isfinite(rail_avg).all(dim=-1)
        has_rail_bad = bool(rail_bad.any().item())
        rail_avg_clean = (
            torch.where(rail_bad.unsqueeze(-1), torch.zeros_like(rail_avg), rail_avg)
            if has_rail_bad
            else rail_avg
        )
        h_full = model.norm_f(rail_avg_clean)
        smode = model.semantic_mode if semantic_mode is None else str(semantic_mode)
        h_fused, aux = self.forward(
            h_full,
            meta,
            positions=positions,
            mode=smode,
            return_aux=return_aux,
            page_size=page_size,
            open_pages=open_pages,
            max_hops=max_hops,
            halt_tol=halt_tol,
            use_default_halt_tol=use_default_halt_tol,
            require_state_convergence=require_state_convergence,
            retrieve_fn=retrieve_fn,
            cert_layout=cert_layout,
            rail_nonfin=(rail_bad if has_rail_bad else None),
            fp64=fp64,
        )
        h_bad = ~torch.isfinite(h_fused).all(dim=-1)
        if has_rail_bad:
            h_bad = h_bad | v66._select_v66(rail_bad, positions)
        has_h_bad = bool(h_bad.any().item())
        h_head_in = torch.where(h_bad.unsqueeze(-1), torch.zeros_like(h_fused), h_fused) if has_h_bad else h_fused
        if fp64:
            logits = F.linear(
                h_head_in.double(),
                model.head.weight.double(),
                None if model.head.bias is None else model.head.bias.double(),
            )
            if model.terminal_readout is not None and meta.route is not None:
                bonus_z = model.terminal_readout(
                    torch.zeros_like(logits, dtype=h_full.dtype), h_full, meta, positions=positions
                )
                logits = logits + bonus_z.double()
        else:
            logits = model.head(h_head_in)
            if model.terminal_readout is not None and meta.route is not None:
                logits = model.terminal_readout(logits, h_full, meta, positions=positions)
        if has_h_bad:
            logits = torch.where(h_bad.unsqueeze(-1), torch.full_like(logits, float("nan")), logits)
        return (logits, aux) if return_aux else logits

    @torch.no_grad()
    def _bound_hop_refiner_step_fp64(
        self,
        h_base: torch.Tensor,          # [rail_dim] FP64
        r_tilde: torch.Tensor,         # [K_read, d_mem] FP64
        delta_h_prev: float,
        eps_r_heads: Sequence[float],
        *,
        outward_eps: float = 1e-12,
    ) -> float:
        """Sound local-interval FP64 bound on `||h_tilde^(s+1) - h_exact^(s+1)||_2` (with FP64 roundoff & R3-B4 underflow guard!)."""
        out_eps = _validate_nonneg_float(outward_eps, "outward_eps")
        w_out = self.hop_out.weight.detach().double()
        w_in = self.hop_in.weight.detach().double()
        b_in = None if self.hop_in.bias is None else self.hop_in.bias.detach().double()
        w_in_h = w_in[:, : self.rail_dim]
        w_in_r = w_in[:, self.rail_dim :]

        sig_out = _exact_spectral_norm_fp64(w_out, outward_eps=out_eps)
        dh_in = 0.0 if self.anchored_query_state else delta_h_prev
        if sig_out == 0.0:
            return dh_in
        if dh_in == 0.0 and all(e == 0.0 for e in eps_r_heads):
            return 0.0

        # R3-B4 CRITICAL FIX: Fail closed (`+inf` -> full sphere query radius) whenever refiner weights
        # risk subnormal underflow or overflow (`< 1e-260` or `> 1e260`, e.g. W_in=2^-1074, W_out=1e308)!
        for w_chk in (w_in, w_out):
            w_nz = w_chk.abs()
            w_nz = w_nz[w_nz > 0.0]
            if w_nz.numel() > 0:
                if float(w_nz.min().item()) < 1e-260 or float(w_nz.max().item()) > 1e260:
                    return float("inf")
        if not _matprod_log_safe(w_out.abs(), w_in.abs()):
            return float("inf")

        eps_r_l2 = _hypot_up(list(eps_r_heads))
        h_b64 = h_base.double()
        r_f64 = r_tilde.double().reshape(-1)
        cat_t = torch.cat((h_b64, r_f64), dim=-1)
        a_tilde = F.linear(cat_t, w_in, b_in)
        if not bool(torch.isfinite(a_tilde).all().item()):
            return float("inf")

        # Include FP64 pre-activation evaluation roundoff PLUS componentwise absolute underflow `_TINY64` (R3-B4!)
        g_in = _gamma(self.rail_dim + self.k_reads * self.d_mem + 4, _EPS64)
        pre_fp_err = g_in * (
            _safe_matvec_nonneg(w_in_h.abs(), h_b64.abs())
            + _safe_matvec_nonneg(w_in_r.abs(), r_f64.abs())
            + (torch.zeros_like(a_tilde) if b_in is None else b_in.abs())
        ) + _TINY64
        h_row_norms = _safe_vec_norm_fp64(w_in_h, dim=-1, upper=True) * (1.0 + out_eps + 4.0 * _EPS64)
        r_row_norms = _safe_vec_norm_fp64(w_in_r, dim=-1, upper=True) * (1.0 + out_eps + 4.0 * _EPS64)
        rho_r_joint = _tensor_mul_nonneg_scalar(r_row_norms, eps_r_l2)
        rho_r_block = torch.zeros_like(a_tilde)
        for hi, eh in enumerate(eps_r_heads):
            rn_h = _safe_vec_norm_fp64(
                w_in_r[:, hi * self.d_mem : (hi + 1) * self.d_mem], dim=-1, upper=True
            ) * (1.0 + out_eps + 4.0 * _EPS64)
            rho_r_block = rho_r_block + _tensor_mul_nonneg_scalar(rn_h, eh)
        rho_j = _tensor_mul_nonneg_scalar(h_row_norms, dh_in) + torch.minimum(rho_r_joint, rho_r_block) + 2.0 * pre_fp_err

        _, _, _, _, l_j = activation_interval_slopes_fp64(
            a_tilde, rho_j, self.activation, outward_eps=out_eps
        )
        sig_in_h = _exact_spectral_norm_fp64(w_in_h, outward_eps=out_eps)
        sig_in_r = _exact_spectral_norm_fp64(w_in_r, outward_eps=out_eps)
        eps_pre_r_block = sum(
            _mul_nonneg_safe(
                _exact_spectral_norm_fp64(
                    w_in_r[:, hi * self.d_mem : (hi + 1) * self.d_mem], outward_eps=out_eps
                ),
                eh,
            )
            for hi, eh in enumerate(eps_r_heads)
        )
        pre_fp_norm = _safe_norm_scalar_fp64(pre_fp_err, upper=True)
        eps_pre = _mul_nonneg_safe(sig_in_h, dh_in) + min(_mul_nonneg_safe(sig_in_r, eps_r_l2), eps_pre_r_block) + 2.0 * pre_fp_norm

        w_out_scaled = w_out * l_j.unsqueeze(0)
        sig_out_loc = _exact_spectral_norm_fp64(w_out_scaled, outward_eps=out_eps)
        bound_spec = _mul_nonneg_safe(sig_out_loc, eps_pre)
        lr_vec = _safe_mul_nonneg_tensors(l_j, rho_j)
        if bool(torch.isfinite(lr_vec).all().item()):
            bound_elem = _mul_nonneg_safe(
                sig_out, _safe_norm_scalar_fp64(lr_vec, upper=True) * (1.0 + out_eps + 4.0 * _EPS64)
            )
        else:
            bound_elem = float("inf")
        delta_mlp = min(bound_spec, bound_elem)

        # Residual addition + activation/output FP64 roundoff enclosure (propagating GELU CDF cancellation
        # `16 * _EPS64 * (|a_tilde| + rho_j)` AND componentwise `_TINY64` through `|W_out|`; fixes R3-B4 + R4-B2!)
        mid_abs = get_activation_fn(self.activation)(a_tilde).abs()
        if self.activation == "gelu":
            # In F.gelu(x) = 0.5 * x * (1 + erf(x/sqrt(2))), `1 + erf` cancellation near negative tail
            # produces absolute jump up to O(_EPS64 * |x|), independent of |gelu(x)|!
            act_eval_err = 16.0 * _EPS64 * (a_tilde.abs() + rho_j) + _TINY64
        else:
            act_eval_err = 4.0 * _EPS64 * (mid_abs + lr_vec) + _TINY64
        out_act_err = _safe_norm_scalar_fp64(_safe_matvec_nonneg(w_out.abs(), act_eval_err), upper=True)
        out_abs_tiny = math.sqrt(float(self.rail_dim)) * _TINY64
        dh_fl = _gamma(self.hop_hidden_dim + 8, _EPS64) * _safe_norm_scalar_fp64(
            _safe_matvec_nonneg(w_out.abs(), mid_abs + act_eval_err), upper=True
        ) + out_act_err + out_abs_tiny + 2.0 * _EPS64 * _safe_norm_scalar_fp64(h_b64, upper=True)

        total = dh_in + delta_mlp + 2.0 * dh_fl
        return _up(total * (1.0 + out_eps)) if math.isfinite(total) else float("inf")

    @torch.no_grad()
    def retrieve_multihop_ball_certified(
        self,
        h_sel: torch.Tensor,                    # [rail_dim]
        indices: Sequence[dict[str, Any]],      # [K_read] Adaptive3TierVisualMemory indices
        *,
        max_hops: int | None = None,
        eps_tol: float = 0.05,
        taus: Sequence[float] | torch.Tensor | None = None,
        us: Sequence[float] | torch.Tensor | None = None,
        m_bound: float | None = None,
        rail_k: torch.Tensor | None = None,     # [N_rail, K_read, d_mem]
        rail_v: torch.Tensor | None = None,     # [N_rail, K_read, d_mem]
        rail_w: torch.Tensor | None = None,     # [N_rail]
        all_open_after_hop1: bool = False,
        compute_jacobians: bool = False,        # Opt-in diagnostic only (true lazy default; B11!)
        verify_against_dense: bool = False,
        q_eps: float = 1e-6,
        outward_eps: float = 1e-12,
    ) -> dict[str, Any]:
        """Execute `H`-hop retrieval with **ATG Direct Query-Ball-to-Score-Radius Propagation**!

        Fixes B1/B2 (exact identity residual in ball cert + verification contradiction invalidation),
        B6 (proven reverse-triangle floor instead of raw observed floor), B7 (rejects nonfinite
        trajectories & handles zero queries safely), B11 (true lazy without scanning fine records
        unless `compute_jacobians=True` or `verify_against_dense=True`), B13 (uniform validation +
        `math.hypot`), and A1 (rail-only Jacobian support).
        """
        all_open_after_hop1 = _require_bool(all_open_after_hop1, "all_open_after_hop1")
        compute_jacobians = _require_bool(compute_jacobians, "compute_jacobians")
        verify_against_dense = _require_bool(verify_against_dense, "verify_against_dense")
        out_eps = _validate_nonneg_float(outward_eps, "outward_eps")
        q_eps_f = _validate_pos_float(q_eps, "q_eps")
        eps_tol_f = _validate_nonneg_float(eps_tol, "eps_tol")
        if len(indices) != self.k_reads:
            raise ValueError(f"Expected {self.k_reads} indices, got {len(indices)}")
        if h_sel.ndim != 1 or h_sel.size(0) != self.rail_dim:
            raise ValueError(f"Expected h_sel shape [{self.rail_dim}], got {tuple(h_sel.shape)}")
        if not bool(torch.isfinite(h_sel).all().item()):
            raise ValueError("h_sel contains nonfinite values")
        if max_hops is None:
            h_steps = self.max_hops
        else:
            if isinstance(max_hops, bool) or (not isinstance(max_hops, int)) or max_hops < 1:
                raise ValueError(f"max_hops must be an integer >= 1, got {max_hops!r}")
            h_steps = max_hops

        if taus is None:
            tau_list = self.semantic_head.log_tau.detach().float().clamp(-4.0, 4.0).exp().double().tolist()
        elif isinstance(taus, torch.Tensor):
            if taus.dtype == torch.bool:
                raise ValueError("taus tensor cannot have bool dtype")
            tau_list = taus.detach().double().reshape(-1).tolist()
        else:
            tau_list = [_validate_nonneg_float(t, "tau") for t in taus]
        if us is None:
            # Exact V66 semantics: FP64 exp of clamped FP32 null_logit (B5!)
            u_list = self.semantic_head.null_logit.detach().float().clamp(-10.0, 10.0).double().exp().tolist()
        elif isinstance(us, torch.Tensor):
            if us.dtype == torch.bool:
                raise ValueError("us tensor cannot have bool dtype")
            u_list = us.detach().double().reshape(-1).tolist()
        else:
            u_list = [_validate_pos_float(x, "u") for x in us]
        if len(tau_list) != self.k_reads or len(u_list) != self.k_reads:
            raise ValueError(f"taus/us length must equal k_reads={self.k_reads}")
        for t in tau_list:
            _validate_nonneg_float(t, "tau")
        for ux in u_list:
            _validate_pos_float(ux, "u")

        r_k_max = max((_ensure_index_cached_stats(idx_h) for idx_h in indices), default=0.0)
        max_v_obs = max((float(idx["max_v_norm_safe"]) for idx in indices), default=0.0)
        if rail_v is not None and rail_v.numel() > 0:
            max_v_obs = max(max_v_obs, float(_safe_vec_norm_fp64(rail_v, dim=-1).max().item()))
        if m_bound is None:
            m_use = _up(max_v_obs * (1.0 + out_eps))
        else:
            m_use = _validate_nonneg_float(m_bound, "m_bound")
            if max_v_obs > m_use:
                raise ValueError(f"Payload norm bound violated: max ||v||_2 = {max_v_obs} > m_bound = {m_use}")

        rk_3d = rail_k.unsqueeze(1) if (rail_k is not None and rail_k.ndim == 2 and self.k_reads == 1) else rail_k
        rv_3d = rail_v.unsqueeze(1) if (rail_v is not None and rail_v.ndim == 2 and self.k_reads == 1) else rail_v

        wq64 = self.semantic_head.wq.weight.detach().double()
        sig_wq_heads = [
            _exact_spectral_norm_fp64(
                wq64[hi * self.d_mem : (hi + 1) * self.d_mem, :], outward_eps=out_eps
            )
            for hi in range(self.k_reads)
        ]

        if rk_3d is not None and rk_3d.numel() > 0:
            r_k_max = max(r_k_max, float(_safe_vec_norm_fp64(rk_3d, dim=-1).max().item()))
        r_k_ub = _up(r_k_max * (1.0 + out_eps)) if r_k_max > 0.0 else 0.0

        h_init = h_sel.detach().double()
        h_q = h_init
        delta_h = 0.0
        eps_ball_per_hop: list[float] = []
        eps_ball_per_hop_heads: list[list[float]] = []
        eps_intrinsic_per_hop_heads: list[list[float]] = []
        rho_q_per_hop_heads: list[list[float]] = []
        q_pre_norm_mins: list[float] = []
        h_norms_ub: list[float] = []
        local_jac_norms: list[list[float]] = []
        opened_per_hop: list[list[int]] = []
        records_read_total = 0

        r_cur: torch.Tensor | None = None
        for hop_idx in range(h_steps):
            h_norms_ub.append(_up(_safe_norm_scalar_fp64(h_q) + delta_h))
            q_norm_b, q_pre_b, q_fin_b = self.project_query(h_q.view(1, 1, self.rail_dim), eps=q_eps_f, fp64=True)
            if not bool(q_fin_b.all().item()):
                raise ValueError(f"Nonfinite query projection at hop {hop_idx + 1}")
            q_kd = q_norm_b[0, 0]
            q_pre_k = q_pre_b[0, 0]
            q_pre_min_val = float(q_pre_k.min().item())
            # Guard unrepresentable/overflowing pre-norm so compute_multihop_error_cert never fails on inf (R5-B5!)
            q_pre_norm_mins.append(q_pre_min_val if math.isfinite(q_pre_min_val) else 0.0)

            rho_heads: list[float] = []
            for hi in range(self.k_reads):
                if hop_idx == 0 or delta_h == 0.0:
                    rho_heads.append(0.0)
                else:
                    # R5-B5 + R7-B4 + #110 FIX: Include multidimensional subnormal underflow allowance AND apply
                    # hard coarse fail-closed envelope ([1e-20, 1e20], tau <= 1e4) -> full-sphere radius 2.0!
                    def _outside_safe_env(val_f: float, max_v: float = 1e20) -> bool:
                        return (not math.isfinite(val_f)) or (0.0 < val_f < 1e-20) or (val_f > max_v)

                    h_q_norm_ub = _safe_norm_scalar_fp64(h_q, upper=True)
                    u_fl = _mul_nonneg_safe(
                        _gamma(self.rail_dim + 4, _EPS64),
                        _mul_nonneg_safe(sig_wq_heads[hi], h_q_norm_ub),
                    )
                    abs_u_fl = math.sqrt(float(max(1, self.d_mem))) * float(self.rail_dim + 4) * math.nextafter(0.0, 1.0)
                    du_h = _mul_nonneg_safe(sig_wq_heads[hi], delta_h) + _mul_nonneg_safe(2.0, u_fl + abs_u_fl)
                    qp_hi = float(q_pre_k[hi].item())
                    if (
                        _outside_safe_env(sig_wq_heads[hi])
                        or _outside_safe_env(h_q_norm_ub)
                        or _outside_safe_env(qp_hi)
                        or _outside_safe_env(du_h)
                        or _outside_safe_env(q_eps_f)
                        or _outside_safe_env(tau_list[hi], max_v=1e4)
                        or _outside_safe_env(r_k_ub)
                        or _outside_safe_env(m_use)
                        or (not math.isfinite(qp_hi + du_h))
                        or (qp_hi + du_h) > 1e20
                    ):
                        rho_h = 2.0
                    else:
                        m_cert = qp_hi - du_h
                        m_eff = m_cert if m_cert >= q_eps_f else q_eps_f
                        q_div = du_h / m_eff
                        if du_h > 0.0 and q_div == 0.0:
                            q_div = math.nextafter(0.0, 1.0)
                        rho_h = min(2.0, _up(q_div))
                    rho_heads.append(rho_h)
            rho_q_per_hop_heads.append(rho_heads)

            ys_hop: list[torch.Tensor] = []
            ball_certs_hop: list[float] = []
            intr_certs_hop: list[float] = []
            jacs_hop: list[float] = []
            opened_hop: list[int] = []

            for hi in range(self.k_reads):
                rk_h = None if rk_3d is None else rk_3d[:, hi, :]
                rv_h = None if rv_3d is None else rv_3d[:, hi, :]
                idx_h = indices[hi]

                if all_open_after_hop1 and hop_idx >= 1:
                    open_set = set(range(len(idx_h["tiles"])))
                    intr_cert = 0.0
                    records_read_total += int(idx_h["p_cnt"])
                else:
                    stepper = _Lazy3TierHeadStepper(
                        idx_h, q_kd[hi], tau=tau_list[hi], u=u_list[hi], m_bound=m_use,
                        rail_k=rk_h, rail_v=rv_h, rail_w=rail_w,
                    )
                    _, c_cur = stepper.init_tier1()
                    while c_cur > eps_tol_f and stepper.unopened_order:
                        _, c_cur, _ = stepper.open_next_tile()
                    open_set = set(stepper.opened_exact.keys())
                    intr_cert = c_cur
                    records_read_total += stepper.records_read

                b_res = certify_query_ball_retrieval_head(
                    idx_h, q_kd[hi], rho_heads[hi],
                    tau=tau_list[hi], u=u_list[hi], m_bound=m_use,
                    opened_tiles=open_set,
                    r_k=r_k_ub,
                    rail_k=rk_h, rail_v=rv_h, rail_w=rail_w,
                    outward_eps=out_eps,
                )
                ys_hop.append(b_res["output"])
                ball_certs_hop.append(b_res["cert_ball_l2"])
                intr_certs_hop.append(intr_cert)
                opened_hop.append(len(open_set))

                if compute_jacobians:
                    # Opt-in diagnostic only (includes rail-only memory; fixes A1 + B11!)
                    k_parts, v_parts, w_parts = [], [], []
                    if idx_h["p_cnt"] > 0:
                        k_parts.append(torch.cat(idx_h["fine_k"], dim=0))
                        v_parts.append(torch.cat(idx_h["fine_v"], dim=0))
                        w_parts.append(torch.cat(idx_h["fine_w"], dim=0))
                    if rk_h is not None and rv_h is not None and rk_h.size(0) > 0:
                        k_parts.append(rk_h.detach().double())
                        v_parts.append(rv_h.detach().double())
                        rw_h = (
                            torch.ones(rk_h.size(0), device=rk_h.device, dtype=torch.float64)
                            if rail_w is None
                            else rail_w.detach().double()
                        )
                        w_parts.append(rw_h)
                    if k_parts:
                        j_info = compute_local_softmax_jacobian(
                            q_kd[hi],
                            torch.cat(k_parts, dim=0),
                            torch.cat(v_parts, dim=0),
                            tau=tau_list[hi],
                            u=u_list[hi],
                            omega=torch.cat(w_parts, dim=0),
                        )
                        jacs_hop.append(j_info["spectral_norm"])
                    else:
                        jacs_hop.append(0.0)

            r_cur = torch.stack(ys_hop, dim=0)
            e_ball_l2 = _hypot_up(ball_certs_hop)
            eps_ball_per_hop.append(e_ball_l2)
            eps_ball_per_hop_heads.append(ball_certs_hop)
            eps_intrinsic_per_hop_heads.append(intr_certs_hop)
            if compute_jacobians:
                local_jac_norms.append(jacs_hop)
            opened_per_hop.append(opened_hop)

            if hop_idx + 1 < h_steps:
                base_h = h_init if self.anchored_query_state else h_q
                delta_h = self._bound_hop_refiner_step_fp64(
                    base_h, r_cur, delta_h, ball_certs_hop, outward_eps=out_eps
                )
                h_q_next, step_fin = self.refine_query_state(
                    h_q.view(1, 1, self.rail_dim), r_cur.view(1, 1, self.k_reads, self.d_mem),
                    h_init=h_init.view(1, 1, self.rail_dim), fp64=True,
                )
                if not bool(step_fin.all().item()):
                    raise ValueError(f"Nonfinite hop query refinement at hop {hop_idx + 1}")
                h_q = h_q_next[0, 0]

        assert r_cur is not None

        # Use unconditionally sound dynamic reverse-triangle floor WITH tracked state norms & record count (B6/B7 + R2-B9 + R5-B1 + R6-B1!)
        # Both approximate and dense oracle trajectories share exact identical FP64 hop-1 query `q_kd`!
        n_rec_ball = max((int(idx["p_cnt"]) for idx in indices), default=0) + (
            int(rk_3d.size(0)) if rk_3d is not None else 0
        )
        naive_cert = self.compute_multihop_error_cert(
            eps_intrinsic_per_hop_heads,
            observed_q_pre_norms=q_pre_norm_mins,
            h_norms_per_hop=h_norms_ub,
            q_norm_floor=None,
            m_v=m_use,
            r_k=r_k_ub,
            taus=tau_list,
            n_records=n_rec_ball,
            q_eps=q_eps_f,
            outward_eps=out_eps,
            work_dtype=torch.float64,
            shared_initial_query=True,
        )

        out: dict[str, Any] = {
            "reads": r_cur,
            "num_hops": h_steps,
            "e_H_ball": eps_ball_per_hop[-1],
            "e_per_hop_ball": eps_ball_per_hop,
            "e_per_hop_ball_heads": eps_ball_per_hop_heads,
            "eps_intrinsic_per_hop_heads": eps_intrinsic_per_hop_heads,
            "rho_q_per_hop_heads": rho_q_per_hop_heads,
            "opened_tiles_per_hop": opened_per_hop,
            "n_records_read": records_read_total,
            "naive_global_cert": naive_cert,
            "e_H_naive_global": naive_cert["e_H_dynamic"],
            "ball_vs_naive_ratio": (
                eps_ball_per_hop[-1] / naive_cert["e_H_dynamic"]
                if naive_cert["e_H_dynamic"] > 0.0 and math.isfinite(naive_cert["e_H_dynamic"])
                else 0.0
            ),
        }
        if compute_jacobians:
            out["local_jacobian_norms_per_hop"] = local_jac_norms

        if verify_against_dense:
            h_ex = h_init
            r_ex: torch.Tensor | None = None
            for hop_idx in range(h_steps):
                q_ex_b, _, q_ex_fin = self.project_query(h_ex.view(1, 1, self.rail_dim), eps=q_eps_f, fp64=True)
                if not bool(q_ex_fin.all().item()):
                    raise ValueError(f"Nonfinite oracle query projection at hop {hop_idx + 1}")
                q_ex_kd = q_ex_b[0, 0]
                ys_ex = [
                    _stable_dense_oracle_fp64(
                        indices[hi], q_ex_kd[hi], tau=tau_list[hi], u=u_list[hi],
                        rail_k=(None if rk_3d is None else rk_3d[:, hi, :]),
                        rail_v=(None if rv_3d is None else rv_3d[:, hi, :]),
                        rail_w=rail_w,
                    )
                    for hi in range(self.k_reads)
                ]
                r_ex = torch.stack(ys_ex, dim=0)
                if hop_idx + 1 < h_steps:
                    h_ex_next, st_ex_fin = self.refine_query_state(
                        h_ex.view(1, 1, self.rail_dim), r_ex.view(1, 1, self.k_reads, self.d_mem),
                        h_init=h_init.view(1, 1, self.rail_dim), fp64=True,
                    )
                    if not bool(st_ex_fin.all().item()):
                        raise ValueError(f"Nonfinite oracle hop refinement at hop {hop_idx + 1}")
                    h_ex = h_ex_next[0, 0]
            assert r_ex is not None
            actual_l2 = _safe_norm_scalar_fp64(r_cur - r_ex)
            actual_heads = [
                _safe_norm_scalar_fp64(r_cur[hi] - r_ex[hi])
                for hi in range(self.k_reads)
            ]
            ball_ok = bool(
                actual_l2 <= eps_ball_per_hop[-1]
                and all(a <= c for a, c in zip(actual_heads, eps_ball_per_hop_heads[-1]))
            )
            naive_ok = bool(actual_l2 <= naive_cert["e_H_dynamic"])
            out.update({
                "reads_exact": r_ex,
                "actual_hop_err": actual_l2,
                "actual_hop_err_heads": actual_heads,
                "ball_cert_valid": ball_ok,
                "naive_cert_valid": naive_ok,
                "cert_contradicted_by_oracle": bool((not ball_ok) or (not naive_ok)),
            })

        return out

    @torch.no_grad()
    def compute_multihop_error_cert(
        self,
        eps_hops: Sequence[float] | Sequence[Sequence[float]] | torch.Tensor,
        *,
        q_norm_floor: float | None = None,
        observed_q_pre_norms: Sequence[float] | None = None,
        h_norm_bound: float | None = None,
        h_norms_per_hop: Sequence[float] | None = None,
        k_mem: torch.Tensor | None = None,
        v_mem: torch.Tensor | None = None,
        m_v: float | None = None,
        r_k: float | None = None,
        taus: Sequence[float] | torch.Tensor | None = None,
        n_records: int | None = None,
        q_eps: float = 1e-6,
        outward_eps: float = 1e-12,
        work_dtype: torch.dtype | None = None,
        state_dtype: torch.dtype | None = None,
        include_numerical_budget: bool = True,
        assume_exact_real: bool = False,
        shared_initial_query: bool = False,
    ) -> dict[str, Any]:
        """Compute exact FP64 cumulative H-hop Euclidean retrieval error certificate `e_H` (fixes B6 + B13 + R2-B9 + R3-B3 + R5-B1/B9!).

        - Tracks state-storage dtype (`state_dtype`), refiner arithmetic dtype, query-projection dtype,
          and retrieval-output dtype independently so mixed-dtype trajectories (e.g. FP32 weights + FP16 state)
          are soundly enclosed (fixes R3-B3!).
        - Includes hop-1 initial query projection/normalization + retrieval rounding unless
          `shared_initial_query=True` or `assume_exact_real=True` (fixes R5-B1!).
        - Fails closed (`e_H = inf`, `e_H_geometric_is_sound = False`, `numerical_bound_complete = False`)
          when `include_numerical_budget=True`, `assume_exact_real=False`, and required state norm
          bounds (`h_norm_bound`/`h_norms_per_hop`) OR state precision (`state_dtype`/`work_dtype`)
          are unspecified!
        """
        out_eps = _validate_nonneg_float(outward_eps, "outward_eps")
        q_eps_f = _validate_pos_float(q_eps, "q_eps")
        inc_b = _require_bool(include_numerical_budget, "include_numerical_budget")
        exact_b = _require_bool(assume_exact_real, "assume_exact_real")
        shared_q0 = _require_bool(shared_initial_query, "shared_initial_query")
        inc_num = inc_b and (not exact_b)

        if isinstance(eps_hops, torch.Tensor):
            if eps_hops.dtype == torch.bool:
                raise ValueError("eps_hops tensor cannot have bool dtype")
            eps_t = eps_hops.detach().double()
            if eps_t.ndim == 2:
                if eps_t.size(1) != self.k_reads:
                    raise ValueError(f"2D eps_hops must have shape [H, {self.k_reads}], got {tuple(eps_t.shape)}")
                eps_list = [_hypot_up([_validate_nonneg_float(v, "eps_hops", allow_inf=True) for v in row.tolist()]) for row in eps_t]
            elif eps_t.ndim == 1:
                eps_list = [_validate_nonneg_float(x, "eps_hops", allow_inf=True) for x in eps_t.tolist()]
            else:
                raise ValueError(f"eps_hops tensor must be 1D [H] or 2D [H, K_read], got {tuple(eps_t.shape)}")
        else:
            eps_list = []
            for item in eps_hops:
                if isinstance(item, torch.Tensor):
                    if item.dtype == torch.bool:
                        raise ValueError("eps_hops entry tensor cannot have bool dtype")
                    if item.ndim == 0:
                        eps_list.append(_validate_nonneg_float(item, "eps_hops", allow_inf=True))
                    else:
                        raw_row = item.detach().double().reshape(-1).tolist()
                        if len(raw_row) != self.k_reads:
                            raise ValueError(f"Per-head eps entry must have length {self.k_reads}, got {len(raw_row)}")
                        row_vals = [_validate_nonneg_float(v, "eps_hops", allow_inf=True) for v in raw_row]
                        eps_list.append(_hypot_up(row_vals))
                elif isinstance(item, (list, tuple)):
                    raw_row = list(item)
                    if len(raw_row) != self.k_reads:
                        raise ValueError(f"Per-head eps entry must have length {self.k_reads}, got {len(raw_row)}")
                    row_vals = [_validate_nonneg_float(v, "eps_hops", allow_inf=True) for v in raw_row]
                    eps_list.append(_hypot_up(row_vals))
                else:
                    eps_list.append(_validate_nonneg_float(item, "eps_hops", allow_inf=True))

        h_steps = len(eps_list)
        if h_steps == 0:
            raise ValueError("eps_hops must be non-empty")

        act_lip = get_activation_lipschitz(self.activation)
        w_out_64 = self.hop_out.weight.detach().double()
        b_out_64 = None if self.hop_out.bias is None else self.hop_out.bias.detach().double()
        w_in_64 = self.hop_in.weight.detach().double()
        b_in_64 = None if self.hop_in.bias is None else self.hop_in.bias.detach().double()
        w_in_h = w_in_64[:, : self.rail_dim]
        w_in_r = w_in_64[:, self.rail_dim :]
        wq_64 = self.semantic_head.wq.weight.detach().double()
        b_wq_64 = None if self.semantic_head.wq.bias is None else self.semantic_head.wq.bias.detach().double()

        sigma_hop_out = _exact_spectral_norm_fp64(w_out_64, outward_eps=out_eps)
        sigma_hop_in_h = _exact_spectral_norm_fp64(w_in_h, outward_eps=out_eps)
        sigma_hop_in_r = _exact_spectral_norm_fp64(w_in_r, outward_eps=out_eps)
        sigma_wq = _exact_spectral_norm_fp64(wq_64, outward_eps=out_eps)

        b_in_norm = 0.0 if b_in_64 is None else _safe_norm_scalar_fp64(b_in_64)
        b_out_norm = 0.0 if b_out_64 is None else _safe_norm_scalar_fp64(b_out_64)
        b_wq_norm = 0.0 if b_wq_64 is None else _safe_norm_scalar_fp64(b_wq_64)
        hop_out_is_zero = (sigma_hop_out == 0.0 and b_out_norm == 0.0)

        # R4-B10 FIX: Full log-factorized sensitivity arithmetic throughout the multi-hop recurrence
        # so positive products (e.g. `1e-170 * 1e-170 * 1e240 * 1e100`) NEVER underflow before amplification!
        log_l_hop_r = _log_prod_up([act_lip, sigma_hop_out, sigma_hop_in_r])
        log_l_hop_h = _log_prod_up([act_lip, sigma_hop_out, sigma_hop_in_h])
        l_hop_r = _exp_from_log_up(log_l_hop_r)
        l_hop_h = _exp_from_log_up(log_l_hop_h)
        log_a_h = -math.inf if self.anchored_query_state else _logaddexp_up(0.0, log_l_hop_h)
        a_h = 0.0 if self.anchored_query_state else _exp_from_log_up(log_a_h)

        # R5-B9 FIX: Materialize `taus` ONCE upfront so one-shot iterables (e.g. `iter([1.])`) are never exhausted!
        taus_mat: Sequence[float] | torch.Tensor | None = (
            taus if (taus is None or isinstance(taus, torch.Tensor)) else list(taus)
        )
        l_y, l_y_per_head, m_v_val, r_k_val = self._dense_lipschitz_upper_bound(
            k_mem, v_mem, m_v=m_v, r_k=r_k, taus=taus_mat, outward_eps=out_eps
        )
        if taus_mat is None:
            tau_vec_num = self.semantic_head.log_tau.detach().float().clamp(-4.0, 4.0).exp().double().tolist()
        elif isinstance(taus_mat, torch.Tensor):
            tau_vec_num = taus_mat.detach().double().reshape(-1).tolist()
        else:
            tau_vec_num = [float(t) for t in taus_mat]
        _tau_max = max(tau_vec_num, default=0.0)
        log_l_y = _log_prod_up([2.0, _tau_max, m_v_val, r_k_val])
        log_sigma_wq = _log_prod_up([sigma_wq])

        # R6-B1 + R7 Adv A1 FIX: Resolve & strictly validate canonical memory layouts `[B, M, K, d]`, `[M, K, d]`, or (if K==1) `[M, d]`!
        def _infer_mem_records(t: torch.Tensor, name: str) -> int:
            if t.ndim == 4:
                if int(t.size(2)) != self.k_reads or int(t.size(3)) != self.d_mem:
                    raise ValueError(
                        f"4D {name} must have shape [B, M, {self.k_reads}, {self.d_mem}], got {tuple(t.shape)}"
                    )
                return int(t.size(1))
            if t.ndim == 3:
                if int(t.size(1)) != self.k_reads or int(t.size(2)) != self.d_mem:
                    raise ValueError(
                        f"3D {name} must have canonical shape [M, {self.k_reads}, {self.d_mem}] "
                        f"(use 4D [B, M, K, d] for batched memory), got {tuple(t.shape)}"
                    )
                return int(t.size(0))
            if t.ndim == 2 and self.k_reads == 1 and int(t.size(1)) == self.d_mem:
                return int(t.size(0))
            raise ValueError(
                f"{name} must have canonical shape [B, M, {self.k_reads}, {self.d_mem}] or [M, {self.k_reads}, {self.d_mem}]"
                + (f" or [M, {self.d_mem}]" if self.k_reads == 1 else "")
                + f", got {tuple(t.shape)}"
            )

        obs_m_rec: int | None = None
        if k_mem is not None:
            obs_m_rec = _infer_mem_records(k_mem, "k_mem")
        if v_mem is not None:
            vm_rec = _infer_mem_records(v_mem, "v_mem")
            obs_m_rec = vm_rec if obs_m_rec is None else max(obs_m_rec, vm_rec)
        if n_records is not None:
            if isinstance(n_records, bool) or (not isinstance(n_records, int)) or n_records < 0:
                raise ValueError(f"n_records must be a non-negative integer, got {n_records!r}")
            if obs_m_rec is not None and n_records < obs_m_rec:
                raise ValueError(f"n_records={n_records} < supplied memory tensor length {obs_m_rec}")
            m_rec: int | None = int(n_records)
        else:
            m_rec = obs_m_rec

        # ---- R2-B9 + R3-B3 + R5-B1 + R6-B1/B2/B3 FIX: Independent dtypes, record-count reduction, multi-head cast & FP32 norm-underflow guard! ----
        state_dtype_known = (state_dtype is not None) or (work_dtype is not None)
        st_dt = (
            state_dtype
            if state_dtype is not None
            else (work_dtype if work_dtype is not None else self.semantic_head.wq.weight.dtype)
        )
        wq_dt = self.semantic_head.wq.weight.dtype
        ref_dt = (
            torch.float64
            if (work_dtype == torch.float64 or st_dt == torch.float64 or self.hop_in.weight.dtype == torch.float64)
            else torch.float32
        )
        ret_dt = torch.float64 if (work_dtype == torch.float64) else torch.float32
        eff_dtype = st_dt

        u_state, tiny_state = _unit_roundoff(st_dt)
        u_ref, tiny_ref = _unit_roundoff(ref_dt)
        u_wq_w, tiny_wq_w = _unit_roundoff(wq_dt)
        u_ret, tiny_ret = _unit_roundoff(ret_dt)
        u_calc = max(u_ref, _unit_roundoff(self.hop_in.weight.dtype)[0] if ref_dt != torch.float64 else _EPS64)
        tiny_calc = max(tiny_ref, tiny_state)

        numerical_bound_complete = True
        r_norm_ub = math.sqrt(float(self.k_reads)) * m_v_val
        if inc_num:
            # R7-B8 + R8-B6 FIX: Memory-cast & score-domain overflow checks MUST precede the `m_v_val == 0.0` shortcut!
            max_ret_lim = _dtype_max_finite(ret_dt)
            score_lim = 1e300 if ret_dt == torch.float64 else 1e35
            mem_cast_bad = (r_k_val > max_ret_lim) or (m_v_val > max_ret_lim)
            score_domain_bad = mem_cast_bad or any(
                (not math.isfinite(_mul_nonneg_safe(tau_k, r_k_val)))
                or (_mul_nonneg_safe(tau_k, r_k_val) > score_lim)
                for tau_k in tau_vec_num
            )
            if score_domain_bad:
                numerical_bound_complete = False
                eps_num_r = float("inf")
            elif m_v_val == 0.0:
                eps_num_r = 0.0
            elif m_rec is None:
                # R6-B1 FAIL-CLOSED: Without k_mem/v_mem or explicit n_records, memory reduction length M is unbounded!
                numerical_bound_complete = False
                eps_num_r = float("inf")
            elif m_rec == 0:
                eps_num_r = 0.0
            elif float(m_rec + 16) * _EPS64 >= 0.25:
                numerical_bound_complete = False
                eps_num_r = float("inf")
            else:
                # Per-head FP64 reduction + score roundoff AND multi-head Euclidean cast accumulation (R6-B1 + R6-B2!)
                eps_num_r_heads: list[float] = []
                g_red_fp64 = _gamma(4 * m_rec + self.d_mem + 32, _EPS64)
                g_score_fp64 = _gamma(self.d_mem + 16, _EPS64)
                g_v_cast = _gamma(self.d_mem + 16, u_ret) if ret_dt != torch.float64 else 0.0
                sqrt_dm = math.sqrt(float(max(1, self.d_mem)))
                sub_floor_k = sqrt_dm * float(max(4, 2 * m_rec + 8)) * math.nextafter(0.0, 1.0)
                for hi in range(self.k_reads):
                    tau_k = tau_vec_num[hi]
                    l_y_k = l_y_per_head[hi]
                    red_fp64_k = _mul_nonneg_safe(g_red_fp64, m_v_val)
                    ds64_k = _mul_nonneg_safe(_mul_nonneg_safe(tau_k, r_k_val), g_score_fp64) + 8.0 * _EPS64
                    score_fp64_k = (
                        2.0 * m_v_val
                        if (not math.isfinite(ds64_k) or ds64_k > 25.0)
                        else _up(2.0 * m_v_val * (-math.expm1(-2.0 * ds64_k)))
                    )
                    if ret_dt != torch.float64:
                        v_cast_k = _mul_nonneg_safe(g_v_cast, m_v_val)
                        score_cast_k = min(
                            2.0 * m_v_val,
                            _mul_nonneg_safe(4.0, _mul_nonneg_safe(l_y_k, u_ret))
                            + _mul_nonneg_safe(4.0 * _mul_nonneg_safe(tau_k, m_v_val), sqrt_dm * tiny_ret),
                        )
                        cast_k = _up(v_cast_k + score_cast_k + 2.0 * sqrt_dm * tiny_ret)
                    else:
                        cast_k = 0.0
                    eps_num_r_heads.append(_up(red_fp64_k + score_fp64_k + cast_k + sub_floor_k))
                eps_num_r = _hypot_up(eps_num_r_heads)
                if not math.isfinite(eps_num_r):
                    numerical_bound_complete = False
        else:
            eps_num_r = 0.0

        # Resolve per-hop upper bounds `H_bounds[s] >= max(||h_tilde^(s)||_2, ||h_exact^(s)||_2)`
        h_bounds: list[float] | None = None
        if h_norms_per_hop is not None:
            hb_list = [_validate_nonneg_float(x, "h_norms_per_hop", allow_inf=True) for x in list(h_norms_per_hop)]
            if len(hb_list) != h_steps:
                raise ValueError(f"h_norms_per_hop length {len(hb_list)} != num_hops {h_steps}")
            h_bounds = hb_list
        elif h_norm_bound is not None:
            h0_ub = _validate_nonneg_float(h_norm_bound, "h_norm_bound", allow_inf=True)
            h_bounds = [h0_ub]
            cur_h = h0_ub
            for _ in range(1, h_steps):
                base_h = h0_ub if self.anchored_query_state else cur_h
                a_s = _mul_nonneg_safe(sigma_hop_in_h, base_h) + _mul_nonneg_safe(sigma_hop_in_r, r_norm_ub) + b_in_norm
                d_s = _mul_nonneg_safe(sigma_hop_out, _mul_nonneg_safe(act_lip, a_s)) + b_out_norm
                cur_h = base_h + d_s
                h_bounds.append(cur_h)

        eps_num_h_per_hop: list[float] = [0.0] * h_steps
        eps_num_q_per_hop: list[float] = [0.0] * h_steps
        u_wq_op = max(u_wq_w, u_ret) if work_dtype != torch.float64 else _EPS64
        q_norm_round_err = (
            _gamma(self.d_mem + 8, max(u_wq_op, u_ret)) * math.sqrt(float(self.k_reads))
            if inc_num
            else 0.0
        )
        # R8-B1 FIX: Decouple subsequent-hop projection rounding (`need_later_q_num`) from refiner rounding
        # (`need_refiner_num`): sharing hop 0 NEVER exempts hop >= 1 reprojections even when `hop_out == 0`!
        need_hop0_q_num = bool(inc_num and (not shared_q0))
        need_later_q_num = bool(inc_num and h_steps >= 2)
        need_refiner_num = bool(inc_num and h_steps >= 2 and (not hop_out_is_zero))

        # R6-B3 FIX: FP32 `v66._safe_l2_normalize` clamps prescale at 1.0, so tiny `q_eps` allows
        # square-underflow (`x^2 -> 0` while `x > q_eps`, breaking the unit-ball & rounding premises even for shared_initial_query!).
        if inc_num and (work_dtype != torch.float64):
            if q_eps_f < 1e-11 * float(max(1, self.d_mem)) or q_eps_f > 1e30:
                numerical_bound_complete = False
                eps_num_q_per_hop = [float("inf")] * h_steps
                if need_refiner_num:
                    eps_num_h_per_hop = [float("inf")] * h_steps

        if numerical_bound_complete and (need_hop0_q_num or need_later_q_num or need_refiner_num):
            if (h_bounds is None) or (not state_dtype_known):
                # Fail closed: without ||h_q||_2 bound OR explicit state/work dtype, projection/state rounding is unbounded!
                numerical_bound_complete = False
                if need_refiner_num:
                    eps_num_h_per_hop = [float("inf")] * h_steps
                if need_hop0_q_num:
                    eps_num_q_per_hop = [float("inf")] * h_steps
                else:
                    eps_num_q_per_hop = [0.0] + [float("inf")] * (h_steps - 1)
            else:
                frob_in_h = _safe_norm_scalar_fp64(w_in_h, upper=True)
                frob_in_r = _safe_norm_scalar_fp64(w_in_r, upper=True)
                frob_out = _safe_norm_scalar_fp64(w_out_64, upper=True)
                frob_wq = _safe_norm_scalar_fp64(wq_64, upper=True)
                d_in = self.rail_dim + self.k_reads * self.d_mem
                sqrt_hid = math.sqrt(float(self.hop_hidden_dim))
                sqrt_rd = math.sqrt(float(self.rail_dim))
                sqrt_kd = math.sqrt(float(self.k_reads * self.d_mem))
                g_in = _gamma(d_in + 4, u_calc)
                g_out = _gamma(self.hop_hidden_dim + 4, u_calc)
                g_wq = _gamma(self.rail_dim + 4, u_wq_op)
                max_wq_in_lim = _dtype_max_finite(wq_dt) if work_dtype != torch.float64 else _dtype_max_finite(torch.float64)
                max_wq_lim = min(_dtype_max_finite(wq_dt), _dtype_max_finite(torch.float32)) if work_dtype != torch.float64 else _dtype_max_finite(torch.float64)
                max_ref_lim = _dtype_max_finite(ref_dt)
                max_st_lim = _dtype_max_finite(st_dt)

                def _wq_proj_err_for_h(h_ub: float) -> float:
                    # R8-B6 FIX: Verify state representability in `wq.weight.dtype` BEFORE applying projection cast error!
                    if h_ub > max_wq_in_lim:
                        return float("inf")
                    if (_mul_nonneg_safe(sigma_wq, h_ub) + b_wq_norm) > max_wq_lim:
                        return float("inf")
                    e_h_cast_wq = (
                        (_mul_nonneg_safe(u_wq_w, h_ub) + sqrt_rd * tiny_wq_w)
                        if (work_dtype != torch.float64 and wq_dt != st_dt)
                        else 0.0
                    )
                    e_wq = (
                        _mul_nonneg_safe(g_wq, _mul_nonneg_safe(frob_wq, h_ub) + b_wq_norm)
                        + _mul_nonneg_safe(sigma_wq, e_h_cast_wq)
                        + sqrt_kd * max(tiny_wq_w, tiny_ret)
                    )
                    return _up(2.0 * e_wq) if math.isfinite(e_wq) else float("inf")

                # R5-B1 FIX: Hop-1 initial query projection numerical enclosure!
                if need_hop0_q_num:
                    eps_num_q_per_hop[0] = _wq_proj_err_for_h(h_bounds[0])
                    if not math.isfinite(eps_num_q_per_hop[0]):
                        numerical_bound_complete = False

                if need_refiner_num:
                    for s_idx in range(h_steps - 1):
                        h_base_ub = h_bounds[0] if self.anchored_query_state else h_bounds[s_idx]
                        a_s = _mul_nonneg_safe(sigma_hop_in_h, h_base_ub) + _mul_nonneg_safe(sigma_hop_in_r, r_norm_ub) + b_in_norm
                        d_s = _mul_nonneg_safe(sigma_hop_out, _mul_nonneg_safe(act_lip, a_s)) + b_out_norm
                        e_pre = _mul_nonneg_safe(g_in, _mul_nonneg_safe(frob_in_h, h_base_ub) + _mul_nonneg_safe(frob_in_r, r_norm_ub) + b_in_norm) + sqrt_hid * tiny_calc
                        act_c = 16.0 if self.activation == "gelu" else 4.0
                        e_act = _mul_nonneg_safe(act_lip, e_pre) + _mul_nonneg_safe(act_c * u_calc * act_lip, a_s) + sqrt_hid * tiny_calc
                        e_out = (
                            _mul_nonneg_safe(sigma_hop_out, e_act)
                            + _mul_nonneg_safe(g_out, _mul_nonneg_safe(frob_out * act_lip, a_s) + b_out_norm)
                            + sqrt_rd * tiny_calc
                        )
                        # Include final cast back to `state_dtype` (`base.dtype` in `refine_query_state`; fixes R3-B3!)
                        e_add = _mul_nonneg_safe(2.0 * max(u_ref, u_state), h_base_ub + d_s) + sqrt_rd * max(tiny_ref, tiny_state)
                        if (
                            (h_base_ub > max_ref_lim)
                            or (r_norm_ub > max_ref_lim)
                            or (a_s > max_ref_lim)
                            or (d_s > max_ref_lim)
                            or ((h_base_ub + d_s) > min(max_ref_lim, max_st_lim))
                        ):
                            eps_num_h_per_hop[s_idx] = float("inf")
                        else:
                            eps_num_h_per_hop[s_idx] = _up(2.0 * (e_out + e_add)) if math.isfinite(e_out + e_add) else float("inf")
                        h_next_ub = max(h_bounds[s_idx + 1], h_base_ub + d_s)
                        eps_num_q_per_hop[s_idx + 1] = _wq_proj_err_for_h(h_next_ub)
                    if any((not math.isfinite(x)) for x in eps_num_h_per_hop[:-1]) or any((not math.isfinite(x)) for x in eps_num_q_per_hop[1:]):
                        numerical_bound_complete = False
                elif need_later_q_num:
                    # R8-B1 FIX: Even when hop_out == 0 (and even if shared_initial_query=True!), hops >= 1
                    # re-project the state independently in each trajectory's precision!
                    for s_idx in range(1, h_steps):
                        h_s_ub = h_bounds[0] if self.anchored_query_state else h_bounds[s_idx]
                        eps_num_q_per_hop[s_idx] = _wq_proj_err_for_h(h_s_ub)
                    if any((not math.isfinite(x)) for x in eps_num_q_per_hop[1:]):
                        numerical_bound_complete = False

        # R5-B1 FIX: Include retrieval numerical budget at EVERY hop (incl. hop 0!) whenever `inc_num`!
        eps_eff = [
            (_up(ev + eps_num_r) if inc_num else ev)
            for ev in eps_list
        ]

        q_diam = 2.0 * math.sqrt(float(self.k_reads))
        y_diam = _mul_nonneg_safe(2.0 * math.sqrt(float(self.k_reads)), m_v_val)
        log_q_norm_err = _log_prod_up([q_norm_round_err])

        # Validate & compute dynamic reverse-triangle trajectory when observed_q_pre_norms is supplied (log-factorized; R4-B10 + R5-B1!)
        obs: list[float] | None = None
        e_dyn_per_hop: list[float] | None = None
        m_cert_per_hop: list[float] | None = None
        if observed_q_pre_norms is not None:
            obs = [_validate_nonneg_float(x, "observed_q_pre_norms") for x in list(observed_q_pre_norms)]
            if len(obs) != h_steps:
                raise ValueError(f"observed_q_pre_norms length {len(obs)} != num_hops {h_steps}")
            log_delta_h = -math.inf
            e_dyn_per_hop = []
            m_cert_per_hop = []
            for s_idx in range(h_steps):
                # R7-B3 CRITICAL FIX: Incomplete numerical certification takes unconditional precedence
                # over `shared_initial_query=True`!
                if not numerical_bound_complete:
                    m_cert_per_hop.append(q_eps_f)
                    delta_r = float("inf")
                elif s_idx == 0 and (shared_q0 or (not inc_num)):
                    m_cert_per_hop.append(max(obs[0], q_eps_f))
                    delta_r = eps_eff[0]
                else:
                    log_du_h = (
                        -math.inf
                        if (s_idx == 0 or log_sigma_wq == -math.inf or log_delta_h == -math.inf)
                        else (log_sigma_wq + log_delta_h + 8.0 * _EPS64 * (abs(log_sigma_wq) + abs(log_delta_h) + 1.0))
                    )
                    log_du_num = _log_prod_up([eps_num_q_per_hop[s_idx]])
                    log_delta_u = _logaddexp_up(log_du_h, log_du_num)
                    delta_u = _exp_from_log_up(log_delta_u)
                    m_cert = obs[s_idx] - delta_u
                    m_use = m_cert if m_cert >= q_eps_f else q_eps_f
                    m_cert_per_hop.append(m_use)
                    if log_delta_u == -math.inf:
                        log_dq_proj = -math.inf
                    elif math.isinf(log_delta_u):
                        log_dq_proj = math.log(q_diam)
                    else:
                        log_dq_proj = log_delta_u - math.log(m_use)
                        log_dq_proj = log_dq_proj + 8.0 * _EPS64 * (abs(log_dq_proj) + abs(log_delta_u) + 1.0)
                    log_dq = min(math.log(q_diam), _logaddexp_up(log_dq_proj, log_q_norm_err))
                    if log_dq == -math.inf or log_l_y == -math.inf:
                        delta_y = 0.0
                    else:
                        log_dy_raw = log_l_y + log_dq + 8.0 * _EPS64 * (abs(log_l_y) + abs(log_dq) + 1.0)
                        delta_y = min(y_diam, _exp_from_log_up(log_dy_raw))
                    delta_r = eps_eff[s_idx] + delta_y
                delta_r_out = _up(delta_r * (1.0 + out_eps)) if (math.isfinite(delta_r) and delta_r > 0.0) else delta_r
                e_dyn_per_hop.append(delta_r_out)
                log_dh_prev = (
                    -math.inf
                    if (log_a_h == -math.inf or log_delta_h == -math.inf)
                    else (log_a_h + log_delta_h + 8.0 * _EPS64 * (abs(log_a_h) + abs(log_delta_h) + 1.0))
                )
                log_dr_out = _log_prod_up([delta_r_out])
                log_dh_r = (
                    -math.inf
                    if (log_l_hop_r == -math.inf or log_dr_out == -math.inf)
                    else (log_l_hop_r + log_dr_out + 8.0 * _EPS64 * (abs(log_l_hop_r) + abs(log_dr_out) + 1.0))
                )
                log_dh_num = _log_prod_up([eps_num_h_per_hop[s_idx]])
                log_delta_h = _logaddexp_up(_logaddexp_up(log_dh_prev, log_dh_r), log_dh_num)

        # Validate caller-supplied q_norm_floor against observed / certified trajectory floors (B6 Failure A + R5-B1!)
        cert_floor_slice = (
            m_cert_per_hop
            if (m_cert_per_hop is not None and need_hop0_q_num)
            else (m_cert_per_hop[1:] if (m_cert_per_hop is not None and h_steps >= 2) else None)
        )
        if q_norm_floor is None:
            if cert_floor_slice:
                q_floor_eff = min(cert_floor_slice)
                q_floor_assumed = False
            else:
                q_floor_eff = q_eps_f
                q_floor_assumed = False
        else:
            qf = _validate_pos_float(q_norm_floor, "q_norm_floor")
            q_floor_eff = max(qf, q_eps_f)
            if obs is not None:
                if min(obs) < qf:
                    raise ValueError(
                        f"q_norm_floor={qf} is contradicted by observed_q_pre_norms (min={min(obs)})"
                    )
                if cert_floor_slice and min(cert_floor_slice) < qf:
                    raise ValueError(
                        f"q_norm_floor={qf} is contradicted by certified reverse-triangle lower bound "
                        f"{min(cert_floor_slice)}"
                    )
                q_floor_assumed = False
            else:
                q_floor_assumed = q_floor_eff > q_eps_f

        log_qf = math.log(q_floor_eff)
        log_l_q = (
            -math.inf
            if log_sigma_wq == -math.inf
            else (
                float("inf")
                if math.isinf(log_sigma_wq)
                else (log_sigma_wq - log_qf + 8.0 * _EPS64 * (abs(log_sigma_wq) + abs(log_qf) + 1.0))
            )
        )
        l_q = _exp_from_log_up(log_l_q)
        log_l_phi = (
            -math.inf
            if (log_l_hop_r == -math.inf or log_l_q == -math.inf)
            else (
                float("inf")
                if (math.isinf(log_l_hop_r) or math.isinf(log_l_q))
                else (log_l_hop_r + log_l_q + 8.0 * _EPS64 * (abs(log_l_hop_r) + abs(log_l_q) + 1.0))
            )
        )
        l_phi = _exp_from_log_up(log_l_phi)
        log_gain = (
            -math.inf
            if (log_l_phi == -math.inf or log_l_y == -math.inf)
            else (
                float("inf")
                if (math.isinf(log_l_phi) or math.isinf(log_l_y))
                else (log_l_phi + log_l_y + 8.0 * _EPS64 * (abs(log_l_phi) + abs(log_l_y) + 1.0))
            )
        )
        gain = _exp_from_log_up(log_gain)
        log_rho = _logaddexp_up(log_a_h, log_gain)
        rho = _exp_from_log_up(log_rho)
        log_ly_lq = (
            -math.inf
            if (log_l_y == -math.inf or log_l_q == -math.inf)
            else (
                float("inf")
                if (math.isinf(log_l_y) or math.isinf(log_l_q))
                else (log_l_y + log_l_q + 8.0 * _EPS64 * (abs(log_l_y) + abs(log_l_q) + 1.0))
            )
        )

        def _log_pow_up(log_base: float, pwr: int) -> float:
            if pwr == 0:
                return 0.0
            if log_base == -math.inf:
                return -math.inf
            if math.isinf(log_base):
                return float("inf")
            lp = float(pwr) * log_base
            return lp + 8.0 * _EPS64 * (abs(lp) + 1.0)

        def _add_log_prod(la: float, lb: float) -> float:
            if la == -math.inf or lb == -math.inf:
                return -math.inf
            if math.isinf(la) or math.isinf(lb):
                return float("inf")
            s = la + lb
            return s + 8.0 * _EPS64 * (abs(s) + abs(la) + abs(lb) + 1.0)

        # Include hop-0 initial query projection + L2-normalization rounding into effective hop-0 retrieval error (R5-B1!)
        eps_hop_total = list(eps_eff)
        if need_hop0_q_num and numerical_bound_complete:
            log_dq0_proj = (
                -math.inf
                if eps_num_q_per_hop[0] == 0.0
                else (
                    float("inf")
                    if math.isinf(eps_num_q_per_hop[0])
                    else (_log_prod_up([eps_num_q_per_hop[0]]) - log_qf + 8.0 * _EPS64)
                )
            )
            log_dq0 = min(math.log(q_diam), _logaddexp_up(log_dq0_proj, log_q_norm_err))
            q0_ret_err = 0.0 if (log_dq0 == -math.inf or log_l_y == -math.inf) else min(y_diam, _exp_from_log_up(_add_log_prod(log_l_y, log_dq0)))
            eps_hop_total[0] = _up(eps_eff[0] + q0_ret_err)

        e_per_hop: list[float] = []
        for k_hop in range(1, h_steps + 1):
            if not numerical_bound_complete:
                ek = float("inf")
            elif k_hop == 1:
                ek = eps_hop_total[0]
            else:
                log_ek = _log_prod_up([eps_hop_total[k_hop - 1]])
                for s_idx in range(k_hop - 1):
                    pwr = k_hop - 2 - s_idx
                    log_ws = _log_pow_up(log_rho, pwr)
                    log_t1 = _add_log_prod(_add_log_prod(log_gain, log_ws), _log_prod_up([eps_hop_total[s_idx]]))
                    log_ek = _logaddexp_up(log_ek, log_t1)
                    if eps_num_h_per_hop[s_idx] > 0.0:
                        log_t2 = _add_log_prod(_add_log_prod(log_ly_lq, log_ws), _log_prod_up([eps_num_h_per_hop[s_idx]]))
                        log_ek = _logaddexp_up(log_ek, log_t2)
                    if eps_num_q_per_hop[s_idx + 1] > 0.0 or q_norm_round_err > 0.0:
                        log_dq_s = _logaddexp_up(
                            (
                                -math.inf
                                if eps_num_q_per_hop[s_idx + 1] == 0.0
                                else (_log_prod_up([eps_num_q_per_hop[s_idx + 1]]) - log_qf + 8.0 * _EPS64)
                            ),
                            log_q_norm_err,
                        )
                        log_qnum = _add_log_prod(log_l_y, min(math.log(q_diam), log_dq_s))
                        if pwr == 0:
                            log_ek = _logaddexp_up(log_ek, log_qnum)
                        else:
                            log_ws_prev = _log_pow_up(log_rho, pwr - 1)
                            log_t3 = _add_log_prod(_add_log_prod(log_gain, log_ws_prev), log_qnum)
                            log_ek = _logaddexp_up(log_ek, log_t3)
                ek = _exp_from_log_up(log_ek)
            if math.isfinite(ek) and ek > 0.0:
                ek = _up(ek * (1.0 + out_eps))
            e_per_hop.append(ek)

        if not numerical_bound_complete:
            e_geom = float("inf")
        else:
            log_eg = -math.inf
            for s_idx in range(h_steps):
                pwr = h_steps - 1 - s_idx
                log_wg = _log_pow_up(log_gain, pwr)
                log_eg = _logaddexp_up(log_eg, _add_log_prod(log_wg, _log_prod_up([eps_hop_total[s_idx]])))
                if s_idx < h_steps - 1:
                    pwr_h = h_steps - 2 - s_idx
                    log_wgh = _log_pow_up(log_gain, pwr_h)
                    if eps_num_h_per_hop[s_idx] > 0.0:
                        log_eg = _logaddexp_up(
                            log_eg, _add_log_prod(_add_log_prod(log_ly_lq, log_wgh), _log_prod_up([eps_num_h_per_hop[s_idx]]))
                        )
                    if eps_num_q_per_hop[s_idx + 1] > 0.0 or q_norm_round_err > 0.0:
                        log_dq_s = _logaddexp_up(
                            (
                                -math.inf
                                if eps_num_q_per_hop[s_idx + 1] == 0.0
                                else (_log_prod_up([eps_num_q_per_hop[s_idx + 1]]) - log_qf + 8.0 * _EPS64)
                            ),
                            log_q_norm_err,
                        )
                        log_qnum = _add_log_prod(log_l_y, min(math.log(q_diam), log_dq_s))
                        log_eg = _logaddexp_up(log_eg, _add_log_prod(log_qnum, log_wgh))
            e_geom = _exp_from_log_up(log_eg)
            if math.isfinite(e_geom) and e_geom > 0.0:
                e_geom = _up(e_geom * (1.0 + out_eps))

        # R7-B3 INVARIANT: Whenever numerical certification is incomplete, EVERY cumulative bound MUST be +inf!
        if not numerical_bound_complete:
            e_per_hop = [float("inf")] * h_steps
            e_geom = float("inf")
            if e_dyn_per_hop is not None:
                e_dyn_per_hop = [float("inf")] * h_steps

        result: dict[str, Any] = {
            "num_hops": h_steps,
            "anchored_query_state": self.anchored_query_state,
            "activation": self.activation,
            "act_lip": act_lip,
            "sigma_hop_out": sigma_hop_out,
            "sigma_hop_in_r": sigma_hop_in_r,
            "sigma_hop_in_h": sigma_hop_in_h,
            "sigma_wq": sigma_wq,
            "q_norm_floor": q_floor_eff,
            "q_norm_floor_assumed": q_floor_assumed,
            "work_dtype": str(eff_dtype),
            "numerical_bound_complete": numerical_bound_complete,
            "eps_num_r_per_hop": eps_num_r,
            "eps_num_h_per_hop": eps_num_h_per_hop,
            "eps_num_q_per_hop": eps_num_q_per_hop,
            "L_hop_r": l_hop_r,
            "L_hop_h": l_hop_h,
            "a_h": a_h,
            "L_phi": l_phi,
            "L_y": l_y,
            "L_y_per_head": l_y_per_head,
            "M_v": m_v_val,
            "R_K": r_k_val,
            "L_phi_times_L_y": gain,
            "rho": rho,
            "eps_hops": eps_list,
            "e_per_hop": e_per_hop,
            "e_H": e_per_hop[-1],
            "e_H_geometric": e_geom,
            "e_H_geometric_is_sound": bool((self.anchored_query_state or h_steps <= 2) and numerical_bound_complete),
        }

        if obs is not None and e_dyn_per_hop is not None and m_cert_per_hop is not None:
            result["observed_q_pre_norms"] = obs
            result["certified_q_norm_floor_per_hop"] = m_cert_per_hop
            result["e_per_hop_dynamic"] = e_dyn_per_hop
            result["e_H_dynamic"] = e_dyn_per_hop[-1]

        if not numerical_bound_complete:
            assert math.isinf(result["e_H"]) and math.isinf(result["e_H_geometric"])
            if "e_H_dynamic" in result:
                assert math.isinf(result["e_H_dynamic"])

        return result


def compute_multihop_error_cert(
    module: IterativeMultiHopSemanticModule,
    eps_hops: Sequence[float] | Sequence[Sequence[float]] | torch.Tensor,
    **kwargs,
) -> dict[str, Any]:
    """Module-level convenience wrapper around `IterativeMultiHopSemanticModule.compute_multihop_error_cert`."""
    return module.compute_multihop_error_cert(eps_hops, **kwargs)


# ---------------- 4. Compositional 2-Hop Associative Chain Benchmark Helper ----------------

class S1SubspaceOneHopWrapper(nn.Module):
    """Architectural S_1-subspace query projection wrapper for 1-hop baselines (fixes R2-B11!).

    Enforces `q^(1) in S_1 = R^{hop1_subspace_dim} x {0}` strictly BEFORE L2 normalization,
    making `q^(1) perp S_2` exact by construction for ANY `wq` weights, ANY `K_read`, and ANY
    downstream nonlinear decoder!
    """

    def __init__(self, semantic_head: v66.SemanticEvidenceHeadV66, hop1_subspace_dim: int):
        super().__init__()
        if not isinstance(semantic_head, v66.SemanticEvidenceHeadV66):
            raise TypeError(f"Expected SemanticEvidenceHeadV66/V67, got {type(semantic_head).__name__}")
        if isinstance(hop1_subspace_dim, bool) or (not isinstance(hop1_subspace_dim, int)) or hop1_subspace_dim <= 0 or hop1_subspace_dim > int(semantic_head.d_mem):
            raise ValueError(f"hop1_subspace_dim must be in [1, {semantic_head.d_mem}], got {hop1_subspace_dim!r}")
        self.semantic_head = semantic_head
        self.hop1_subspace_dim = int(hop1_subspace_dim)

    def retrieve_onehop(
        self,
        h_sel_q: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        vis_mask: torch.Tensor,
        *,
        q_eps: float = 1e-6,
    ) -> torch.Tensor:
        b, q_len, _ = h_sel_q.shape
        q_raw = self.semantic_head.wq(h_sel_q.to(self.semantic_head.wq.weight.dtype)).float()
        q_view = q_raw.view(b, q_len, self.semantic_head.k_reads, self.semantic_head.d_mem)
        # Architecturally project q^(1) onto S_1 = R^{d_sub} x {0} before L2-normalization!
        mask = torch.zeros(self.semantic_head.d_mem, device=q_view.device, dtype=q_view.dtype)
        mask[: self.hop1_subspace_dim] = 1.0
        q_s1 = v66._safe_l2_normalize(q_view * mask, eps=q_eps)
        reads, _, _ = self.semantic_head.retrieve_dense(
            q_s1, k_mem, v_mem, vis_mask, need_weights=False, return_bad_mask=True
        )
        return reads


def sample_two_hop_chain_batch(
    batch_size: int,
    *,
    n_chains: int = 8,
    n_classes: int = 8,
    d_mem: int = 32,
    rail_dim: int | None = None,
    n_distractors: int = 4,
    k_reads: int = 1,
    distinct_labels: bool = True,
    balanced_complete: bool = True,
    split_subspaces: bool = True,
    require_orthogonal: bool = True,
    return_diagnostics: bool = False,
    device: torch.device | str | None = None,
    seed: int | None = None,
    class_seed: int = 1337,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Generate clean split-subspace 2-hop compositional associative chains (fixes B12 + R2-B11!).

    Geometry (`split_subspaces=True, distinct_labels=True, balanced_complete=True`, default):
      - Splits `R^{d_mem} = S_1 (+) S_2` into orthogonal half-spaces `S_1 = R^{d_sub} x {0}`
        and `S_2 = {0} x R^{d_sub}` (`d_sub = d_mem // 2`, requiring `d_mem` even).
      - Hop-1 keys `k1_i` & distractor keys live ONLY in `S_1`; Hop-2 bridge keys `k2_i` live
        ONLY in `S_2` (exact orthonormal bases via batched QR!).
      - Hop-1 records store `(k1_i in S_1 -> k2_i in S_2)`; Hop-2 records store
        `(k2_i in S_2 -> proto_{y_i} in S_1)` with a COMPLETE bijection over all `n_classes`
        labels (`n_chains == n_classes` when `balanced_complete=True`), so `sum_j proto_{y_j}
        == sum_c proto_c` is an exact episode-independent constant!
      - **Qualified 1-hop vs 2-hop separation theorem (under generator assumptions; A4):**
          * Under the generator's balanced-complete Haar-random sampling, orthogonal split-subspace
            geometry, and `S_1`-subspace restriction on Hop-1 queries (`q^(1) in S_1 perp S_2`,
            enforced architecturally via `S1SubspaceOneHopWrapper`) — for ANY number of heads `K_read`
            and ANY downstream classifier operating strictly on the `S_1`-restricted 1-hop read — every
            Hop-2 key `k2_j in S_2` has exact dot product `0` with `q^(1)`, making the entire Hop-2
            contribution identically constant across episodes, while `k2_{i*}` is a fresh Haar-random
            vector independent of the label bijection -> `1 / n_classes` (`12.5%`) ceiling under these
            sampling and observation constraints!
          * Without `S_1` restriction, an unconstrained 1-hop query can probe `S_2` directly (not
            a genuine Hop-1-only lookup), which is why fair 1-hop comparisons use `S1SubspaceOneHopWrapper`.
          * A 2-hop `IterativeMultiHopSemanticModule` retrieves `r^(1) ~= k2_{i*} in S_2` in Hop 1,
            refines `q^(2)` into `S_2`, and retrieves `r^(2) ~= proto_{y_{i*}}` in Hop 2 -> ~100%!

    Uses fresh entropy whenever `seed is None and generator is None` (never repeats identical
    batches!), and omits answer-identifying `hop1_mem_idx`/`hop2_mem_idx` unless
    `return_diagnostics=True` so ground-truth indices are never inadvertently leaked to a model!
    """
    b = int(batch_size)
    c_cnt = int(n_chains)
    v_cnt = int(n_classes)
    dm = int(d_mem)
    rd = dm if rail_dim is None else int(rail_dim)
    dist_cnt = int(n_distractors)
    kr = int(k_reads)
    if b <= 0 or c_cnt < 2 or v_cnt < 2 or rd < dm or dist_cnt < 0 or kr < 1:
        raise ValueError(
            f"Invalid 2-hop batch config: B={b}, n_chains={c_cnt}, n_classes={v_cnt}, "
            f"d_mem={dm}, rail_dim={rd}, n_distractors={dist_cnt}, k_reads={kr}"
        )
    distinct_labels = _require_bool(distinct_labels, "distinct_labels")
    balanced_complete = _require_bool(balanced_complete, "balanced_complete")
    split_subspaces = _require_bool(split_subspaces, "split_subspaces")
    require_orthogonal = _require_bool(require_orthogonal, "require_orthogonal")
    return_diagnostics = _require_bool(return_diagnostics, "return_diagnostics")
    if distinct_labels and c_cnt > v_cnt:
        raise ValueError(
            f"distinct_labels=True requires n_chains ({c_cnt}) <= n_classes ({v_cnt})"
        )
    if balanced_complete:
        # Enforce balanced_complete unconditionally whenever requested (fixes R2-B11 + R3-B14!)
        if not distinct_labels:
            raise ValueError("balanced_complete=True requires distinct_labels=True")
        if c_cnt != v_cnt:
            raise ValueError(
                f"balanced_complete=True requires n_chains ({c_cnt}) == n_classes ({v_cnt}) "
                f"so sum_j proto_{{y_j}} is episode-independent"
            )

    if split_subspaces:
        if dm % 2 != 0:
            raise ValueError(f"split_subspaces=True requires even d_mem, got {dm}")
        d_sub = dm // 2
        if v_cnt > d_sub:
            raise ValueError(f"split_subspaces=True requires n_classes ({v_cnt}) <= d_mem//2 ({d_sub})")
        if require_orthogonal and ((c_cnt + dist_cnt) > d_sub or c_cnt > d_sub):
            raise ValueError(
                f"require_orthogonal=True with split_subspaces requires n_chains+n_distractors "
                f"({c_cnt + dist_cnt}) <= d_mem//2 ({d_sub})"
            )
    else:
        if dm < v_cnt:
            raise ValueError(f"d_mem ({dm}) must be >= n_classes ({v_cnt})")
        m_tot_chk = 2 * c_cnt + dist_cnt
        if require_orthogonal and m_tot_chk > dm:
            raise ValueError(
                f"require_orthogonal=True requires 2*n_chains+n_distractors ({m_tot_chk}) <= d_mem ({dm})"
            )

    dev = torch.device("cpu") if device is None else torch.device(device)
    g = generator
    if g is None and seed is not None:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
    # When BOTH generator is None and seed is None: `g = None` uses PyTorch's live global RNG (fresh episodes!)

    g_cls = torch.Generator(device="cpu").manual_seed(int(class_seed))
    def _haar_qr(mat_in: torch.Tensor) -> torch.Tensor:
        """Mezzadri (2007) Haar-distributed orthonormal columns via QR with `diag(sign(R))` correction (Adv B!)."""
        q_f, r_f = torch.linalg.qr(mat_in, mode="reduced")
        diag_r = torch.diagonal(r_f, dim1=-2, dim2=-1)
        signs = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
        return q_f * signs.unsqueeze(-2)

    if split_subspaces:
        d_sub = dm // 2
        proto_raw = torch.randn((d_sub, v_cnt), generator=g_cls, dtype=torch.float32)
        q_cls = _haar_qr(proto_raw)
        class_prototypes = torch.zeros((v_cnt, dm), dtype=torch.float32)
        class_prototypes[:, :d_sub] = q_cls.T.contiguous()  # Prototypes live cleanly in S_1
    else:
        proto_raw = torch.randn((dm, v_cnt), generator=g_cls, dtype=torch.float32)
        q_cls = _haar_qr(proto_raw)
        class_prototypes = q_cls.T.contiguous()

    m_tot = 2 * c_cnt + dist_cnt
    if split_subspaces:
        d_sub = dm // 2
        # Sample S_1 keys (k1 + distractors) and S_2 keys (k2) independently in orthogonal half-spaces!
        n_s1 = c_cnt + dist_cnt
        if n_s1 <= d_sub:
            m1 = torch.randn((b, d_sub, n_s1), generator=g, dtype=torch.float32)
            q1 = _haar_qr(m1)
            s1_sub = q1.transpose(-1, -2).contiguous()  # [B, n_s1, d_sub]
        else:
            s1_sub = F.normalize(torch.randn((b, n_s1, d_sub), generator=g, dtype=torch.float32), dim=-1)
        if c_cnt <= d_sub:
            m2 = torch.randn((b, d_sub, c_cnt), generator=g, dtype=torch.float32)
            q2 = _haar_qr(m2)
            s2_sub = q2.transpose(-1, -2).contiguous()  # [B, C, d_sub]
        else:
            s2_sub = F.normalize(torch.randn((b, c_cnt, d_sub), generator=g, dtype=torch.float32), dim=-1)

        k1 = torch.zeros((b, c_cnt, dm), dtype=torch.float32)
        k1[:, :, :d_sub] = s1_sub[:, :c_cnt, :]
        k_dist = torch.zeros((b, dist_cnt, dm), dtype=torch.float32)
        if dist_cnt > 0:
            k_dist[:, :, :d_sub] = s1_sub[:, c_cnt:, :]
        k2 = torch.zeros((b, c_cnt, dm), dtype=torch.float32)
        k2[:, :, d_sub:] = s2_sub
    else:
        if m_tot <= dm:
            mat = torch.randn((b, dm, m_tot), generator=g, dtype=torch.float32)
            q_mat = _haar_qr(mat)
            keys_b = q_mat.transpose(-1, -2).contiguous()
        else:
            keys_b = F.normalize(torch.randn((b, m_tot, dm), generator=g, dtype=torch.float32), dim=-1)
        k1 = keys_b[:, :c_cnt, :]
        k2 = keys_b[:, c_cnt : 2 * c_cnt, :]
        k_dist = keys_b[:, 2 * c_cnt :, :]

    if distinct_labels:
        lbl_scores = torch.rand((b, v_cnt), generator=g, dtype=torch.float32)
        chain_labels = torch.argsort(lbl_scores, dim=1)[:, :c_cnt]
    else:
        chain_labels = torch.randint(0, v_cnt, (b, c_cnt), generator=g, dtype=torch.int64)

    vals_2 = class_prototypes[chain_labels]
    if dist_cnt > 0:
        if split_subspaces:
            d_sub = dm // 2
            v_dist = torch.zeros((b, dist_cnt, dm), dtype=torch.float32)
            v_dist[:, :, d_sub:] = F.normalize(torch.randn((b, dist_cnt, d_sub), generator=g, dtype=torch.float32), dim=-1)
        else:
            v_dist = F.normalize(torch.randn((b, dist_cnt, dm), generator=g, dtype=torch.float32), dim=-1)
        rec_k = torch.cat((k1, k2, k_dist), dim=1)
        rec_v = torch.cat((k2, vals_2, v_dist), dim=1)
    else:
        rec_k = torch.cat((k1, k2), dim=1)
        rec_v = torch.cat((k2, vals_2), dim=1)

    perm_scores = torch.rand((b, m_tot), generator=g, dtype=torch.float32)
    perm = torch.argsort(perm_scores, dim=1)
    b_idx = torch.arange(b, dtype=torch.int64).unsqueeze(1)
    k_all = rec_k[b_idx, perm]
    v_all = rec_v[b_idx, perm]

    target_chains = torch.randint(0, c_cnt, (b,), generator=g, dtype=torch.int64)
    b_ar = torch.arange(b, dtype=torch.int64)
    targets = chain_labels[b_ar, target_chains]
    h_query = torch.zeros((b, 1, rd), dtype=torch.float32)
    h_query[:, 0, :dm] = k1[b_ar, target_chains]

    k_mem = k_all.unsqueeze(2).expand(b, m_tot, kr, dm).contiguous().to(dev)
    v_mem = v_all.unsqueeze(2).expand(b, m_tot, kr, dm).contiguous().to(dev)
    vis_mask = torch.ones((b, 1, m_tot), dtype=torch.bool, device=dev)

    batch: dict[str, Any] = {
        "h_query": h_query.to(dev),
        "k_mem": k_mem,
        "v_mem": v_mem,
        "vis_mask": vis_mask,
        "targets": targets.to(dev),
        "class_prototypes": class_prototypes.to(dev),
        "split_subspaces": bool(split_subspaces),
        "hop1_subspace_dim": (dm // 2) if split_subspaces else dm,
    }
    if return_diagnostics:
        inv_perm = torch.argsort(perm, dim=1)
        batch["diagnostics"] = {
            "target_chain_idx": target_chains.to(dev),
            "hop1_mem_idx": inv_perm[b_ar, target_chains].to(dev),
            "hop2_mem_idx": inv_perm[b_ar, c_cnt + target_chains].to(dev),
        }
    return batch


# ---------------- 5. Lazy Per-Head Stepper Mirroring Adaptive3TierVisualMemory ----------------

class _DDSortKey:
    """Exact total-order key for sorting `_DDShift` residuals even near `s = 1e18`."""

    __slots__ = ("val",)

    def __init__(self, val: tuple[float, float, float]):
        self.val = val

    def __lt__(self, other: "_DDSortKey") -> bool:
        return _dd_cmp(self.val, other.val) < 0

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _DDSortKey):
            return False
        return _dd_cmp(self.val, other.val) == 0


class _Lazy3TierHeadStepper:
    """Genuine lazy per-head tile stepper built directly on `Adaptive3TierVisualMemory.build_index`.

    Uses Knuth-compensated jointly-normalized `_DDShift` arithmetic and factorized `log(tau) + log(||q||)`
    matching `_stable_dense_oracle_fp64` identically across Tiers 0, 1, 2 (immune to `tau=1e18` absorption,
    `omega=[1e180, 1e-180]`, `v=1e-250, w=1e-90`, and `tau=1e-200` underflow!), with lazy per-tile consistency
    verification (`R2-B10`), fail-closed domain guards, explicit B3 FP64 roundoff budgets whenever any tile
    is closed, and exact `0.0` (bit-identical to `_stable_dense_oracle_fp64`) when all tiles are open!
    """

    def __init__(
        self,
        index: dict[str, Any],
        q: torch.Tensor,
        *,
        tau: float,
        u: float,
        m_bound: float,
        rail_k: torch.Tensor | None = None,
        rail_v: torch.Tensor | None = None,
        rail_w: torch.Tensor | None = None,
    ):
        q64, q_norm, tau_f, u_f, m_f, rail_dd, rail_a_unit = _prepare_query_and_rails_stable(
            index, q, tau, u, m_bound, rail_k, rail_v, rail_w, require_m_bound=True
        )
        self.index = index
        self.q64 = q64
        self.q_norm = q_norm
        self.tau_f = tau_f
        self.u_f = u_f
        self.m_f = m_f
        self.dv = int(index["dv"])
        self.device = index["device"]
        self.u_dd: tuple[float, float, float] = _u_to_dd_term(u_f)
        self.rail_dd: tuple[float, float, float] | None = rail_dd
        self.rail_a_unit = rail_a_unit
        self.n_rail = 0 if (rail_k is None) else int(rail_k.size(0))
        self.base_terms: list[tuple[float, float, float]] = (
            [self.u_dd, self.rail_dd] if (self.rail_dd is not None and rail_a_unit is not None) else [self.u_dd]
        )
        self.tiles = index["tiles"]
        self.k_tiles = len(self.tiles)
        self.fo_active = bool(index["use_first_order"])
        self.r_k_max = _ensure_index_cached_stats(index)
        if rail_k is not None and rail_k.numel() > 0:
            self.r_k_max = max(self.r_k_max, float(_safe_vec_norm_fp64(rail_k, dim=-1).max().item()))

        self.tile_q: list[dict[str, Any]] = []
        self.opened_exact: dict[int, tuple[tuple[float, float, float], torch.Tensor]] = {}
        self.unopened_order: list[int] = []
        self.records_read = 0
        self.cur_y: torch.Tensor = torch.zeros(self.dv, device=self.device, dtype=torch.float64)
        self.cur_cert: float = 0.0
        self.cur_cert_analytic: float = 0.0
        self.cur_denom_dd: tuple[float, float, float] = _dd_sum(self.base_terms)
        self._tier1_initialized = False

    def eval_tier0(self) -> tuple[torch.Tensor, float]:
        """Evaluate Tier 0 global summary with prescaled root moments & exact `acosh(2)` regime split."""
        if self.k_tiles == 0:
            dd_b = _dd_sum(self.base_terms)
            if self.rail_dd is not None and self.rail_a_unit is not None:
                y0 = _dd_ratio(self.rail_dd, dd_b) * self.rail_a_unit
            else:
                y0 = torch.zeros(self.dv, device=self.device, dtype=torch.float64)
            self.cur_y, self.cur_cert, self.cur_cert_analytic = y0, 0.0, 0.0
            return y0, 0.0

        log_tau_q = _safe_log_pos_prod(self.tau_f, self.q_norm)
        log_2m = math.log(2.0 * self.m_f) if self.m_f > 0.0 else -math.inf
        root = self.index["root"]
        kbar0 = root["kbar0_safe"]
        vmean0 = root["vmean0_safe"]
        mc0 = self.tau_f * float(torch.dot(self.q64, kbar0).item())
        r0 = float(root["r0_safe"])
        w0_dd = root["w0_dd"]
        if not math.isfinite(mc0):
            y0 = torch.zeros(self.dv, device=self.device, dtype=torch.float64)
            self.cur_y, self.cur_cert_analytic, self.cur_cert = y0, float("inf"), float("inf")
            return y0, float("inf")
        base0_t = _dd_shift_up(w0_dd, mc0) if mc0 >= 0.0 else _dd_shift_down(w0_dd, -mc0)
        log_d0 = (log_tau_q + math.log(r0)) if (log_tau_q != -math.inf and r0 > 0.0) else -math.inf
        d0_val = 0.0 if (log_d0 == -math.inf or log_d0 < -745.0) else (float("inf") if log_d0 > 709.0 else math.exp(log_d0))
        use_cosh0 = (not math.isinf(d0_val)) and (d0_val <= math.acosh(2.0))
        proxy_mul0 = math.cosh(d0_val) if use_cosh0 else 2.0
        proxy0_dd = _dd_mul_pos(base0_t, proxy_mul0)
        dd_z0_lb = _dd_sum(self.base_terms + [base0_t])

        if self.m_f == 0.0:
            cert0_analytic = 0.0
        else:
            if log_d0 == -math.inf:
                e0_dd = _DDZero
            elif use_cosh0:
                e0_dd = _dd_sinh_from_log_d(base0_t, log_d0)
            elif math.isinf(d0_val):
                e0_dd = _DDInf
            else:
                e0_dd = _dd_shift_up(
                    _dd_mul_pos(base0_t, max(0.0, 1.0 - 2.0 * math.exp(-min(d0_val, 700.0))) * (1.0 + 4.0 * _EPS64)),
                    d0_val,
                )
            num0_dd = _dd_scale_log(e0_dd, log_2m, dir_mode=+1)
            cert0_analytic = _dd_ratio(num0_dd, dd_z0_lb, upper_bound=True)

        dd_z0 = _dd_sum(self.base_terms + [proxy0_dd])
        y0 = torch.zeros(self.dv, device=self.device, dtype=torch.float64)
        if (not math.isinf(dd_z0[0])) and dd_z0[2] > 0.0:
            if self.rail_dd is not None and self.rail_a_unit is not None:
                y0 = y0 + _dd_ratio(self.rail_dd, dd_z0) * self.rail_a_unit
            y0 = y0 + _dd_ratio(proxy0_dd, dd_z0) * vmean0

        y0_fin = bool(torch.isfinite(y0).all().item())
        y0_norm = _safe_norm_scalar_fp64(y0) if y0_fin else float("inf")
        if (not y0_fin) or (not math.isfinite(y0_norm)) or math.isinf(dd_z0[0]) or dd_z0[2] <= 0.0 or y0_norm > self.m_f * (1.0 + 1e-6) + 1e-12:
            self.cur_y, self.cur_cert_analytic, self.cur_cert = y0, float("inf"), float("inf")
            return y0, float("inf")

        eps_num = _fp64_retrieval_roundoff_budget(
            self.index, self.q_norm, self.tau_f, self.m_f, y0_norm, self.r_k_max, self.n_rail,
            has_closed_tiles=True, fo_active=False,
        )
        cert0_safe = float("inf") if (math.isinf(cert0_analytic) or math.isinf(eps_num)) else _up(cert0_analytic + eps_num)
        self.cur_y = y0
        self.cur_cert_analytic = cert0_analytic
        self.cur_cert = cert0_safe
        return y0, cert0_safe

    def init_tier1(self) -> tuple[torch.Tensor, float]:
        if self.k_tiles == 0:
            return self.eval_tier0()
        if self._tier1_initialized:
            return self._eval_current()

        log_2m = math.log(2.0 * self.m_f) if self.m_f > 0.0 else -math.inf
        log_tau_q = _safe_log_pos_prod(self.tau_f, self.q_norm)
        tile_q = []
        for td in self.tiles:
            kbar_c = td["kbar_safe"]
            kv8_c = td["kv8_safe"]
            vmean_c = td["vmean_safe"]
            mc_v7 = self.tau_f * float(torch.dot(self.q64, kbar_c).item())
            m_v8 = mc_v7 if (not self.index["has_k_v8"]) else self.tau_f * float(torch.dot(self.q64, kv8_c).item())
            tile_overflow = (not math.isfinite(mc_v7)) or (not math.isfinite(m_v8))
            delta_c = float(td["delta_c_safe"])
            w_dd_c = td["w_dd"]
            log_dc = (log_tau_q + math.log(delta_c)) if (log_tau_q != -math.inf and delta_c > 0.0) else -math.inf
            dc_val = 0.0 if (log_dc == -math.inf or log_dc < -745.0) else (float("inf") if log_dc > 709.0 else math.exp(log_dc))

            z_jen_t = _DDInf if tile_overflow else (_dd_shift_up(w_dd_c, mc_v7) if mc_v7 >= 0.0 else _dd_shift_down(w_dd_c, -mc_v7))
            mv8_w_t = _DDInf if tile_overflow else (_dd_shift_up(w_dd_c, m_v8) if m_v8 >= 0.0 else _dd_shift_down(w_dd_c, -m_v8))
            z_cr_t = _DDZero if (tile_overflow or math.isinf(dc_val)) else _dd_shift_down(mv8_w_t, dc_val)
            z_mid_t = _DDInf if tile_overflow else _dd_cosh_from_log_d(mv8_w_t, log_dc)

            if self.fo_active:
                if td.get("use_cov_eff", False):
                    if self.tau_f == 0.0:
                        fo_vec = vmean_c
                    else:
                        c_q = td["cov_eff"] @ self.q64
                        c_q_scale_t = c_q.abs().max() if c_q.numel() > 0 else torch.zeros((), device=self.device, dtype=torch.float64)
                        c_q_scale = float(c_q_scale_t.item())
                        log_step = math.log(self.tau_f) + float(td.get("cov_eff_log_scale", 0.0)) - math.log(float(td["w_eff_sum"]))
                        if c_q_scale == 0.0:
                            fo_vec = vmean_c
                        elif (not math.isfinite(c_q_scale)) or (log_step + math.log(c_q_scale) > 700.0):
                            tile_overflow = True
                            fo_vec = torch.full((self.dv,), float("inf"), device=self.device, dtype=torch.float64)
                        elif log_step + math.log(c_q_scale) < -745.0:
                            v_m_scale = float(vmean_c.abs().max().item()) if vmean_c.numel() > 0 else 0.0
                            if v_m_scale < 1e-300:
                                tile_overflow = True
                                fo_vec = torch.full((self.dv,), float("inf"), device=self.device, dtype=torch.float64)
                            else:
                                fo_vec = vmean_c
                        else:
                            fo_vec = vmean_c + math.exp(log_step + math.log(c_q_scale)) * (c_q / c_q_scale_t)
                elif td["b_fac"] is not None:
                    c_q = (
                        td["b_fac"] @ (td["a_fac"].T @ self.q64)
                        if td["b_fac"].size(1) > 0
                        else torch.zeros(self.dv, device=self.device, dtype=torch.float64)
                    )
                    w_sum_t = torch.tensor(float(td["w_sum"]), device=self.device, dtype=torch.float64)
                    fo_vec = (td["vsum"] + self.tau_f * c_q) / w_sum_t
                else:
                    c_q = td["cov"] @ self.q64
                    w_sum_t = torch.tensor(float(td["w_sum"]), device=self.device, dtype=torch.float64)
                    fo_vec = (td["vsum"] + self.tau_f * c_q) / w_sum_t
                if not bool(torch.isfinite(fo_vec).all().item()):
                    tile_overflow = True
                if tile_overflow:
                    res_dd = _DDInf
                else:
                    tail_t = _dd_cosh_minus_1_from_log_d(z_jen_t, log_dc)
                    t_res = _dd_scale_log(tail_t, log_2m, dir_mode=+1)
                    eta_dd = td["eta_r_dd"]
                    if eta_dd[2] > 0.0 and log_tau_q != -math.inf:
                        eta_mc = _dd_shift_up(eta_dd, mc_v7) if mc_v7 >= 0.0 else _dd_shift_down(eta_dd, -mc_v7)
                        s_res = _dd_scale_log(eta_mc, log_tau_q, dir_mode=+1)
                    else:
                        s_res = _DDZero
                    res_dd = _dd_sum([t_res, s_res])
            else:
                res_dd = _DDInf if tile_overflow else _dd_scale_log(_dd_sinh_from_log_d(mv8_w_t, log_dc), log_2m, dir_mode=+1)
                fo_vec = None

            tile_q.append({
                "z_jen": z_jen_t,
                "z_cr": z_cr_t,
                "z_mid": z_mid_t,
                "res_dd": res_dd,
                "overflow": tile_overflow,
                "vmean": vmean_c,
                "fo_vec": fo_vec,
                "eta_r": float(td["eta_r"]),
            })

        self.tile_q = tile_q
        self.unopened_order = sorted(
            range(self.k_tiles),
            key=lambda i: _DDSortKey(tile_q[i]["res_dd"]),
            reverse=True,
        )
        self._tier1_initialized = True
        return self._eval_current()

    def _eval_current(self) -> tuple[torch.Tensor, float]:
        z_cr_terms = list(self.base_terms)
        z_jen_terms = list(self.base_terms)
        z_num_terms = list(self.base_terms)
        res_terms: list[tuple[float, float, float]] = []
        has_closed = False
        any_overflow = False
        for idx_c in range(self.k_tiles):
            if idx_c in self.opened_exact:
                dd_ex, au_ex = self.opened_exact[idx_c]
                if math.isinf(dd_ex[0]) or (not bool(torch.isfinite(au_ex).all().item())):
                    any_overflow = True
                z_cr_terms.append(dd_ex)
                z_jen_terms.append(dd_ex)
                z_num_terms.append(dd_ex)
            else:
                has_closed = True
                tq = self.tile_q[idx_c]
                if tq["overflow"]:
                    any_overflow = True
                z_cr_terms.append(tq["z_cr"])
                z_jen_terms.append(tq["z_jen"])
                z_num_terms.append(tq["z_jen"] if self.fo_active else tq["z_mid"])
                if tq["res_dd"][2] > 0.0 and tq["res_dd"][0] != -math.inf:
                    res_terms.append(tq["res_dd"])

        dd_num = _dd_sum(z_num_terms)
        if self.fo_active:
            dd_den = dd_num
        else:
            dd_den = _dd_max(_dd_sum(z_cr_terms), _dd_sum(z_jen_terms))
        self.cur_denom_dd = dd_den

        if not res_terms:
            cert_analytic = 0.0
        else:
            dd_res = _dd_sum(res_terms)
            cert_analytic = _dd_ratio(dd_res, dd_den, upper_bound=True)

        y_fp64 = torch.zeros(self.dv, device=self.device, dtype=torch.float64)
        if (not any_overflow) and (not math.isinf(dd_num[0])) and dd_num[2] > 0.0:
            if self.rail_dd is not None and self.rail_a_unit is not None:
                y_fp64 = y_fp64 + _dd_ratio(self.rail_dd, dd_num) * self.rail_a_unit
            for idx_c in range(self.k_tiles):
                if idx_c in self.opened_exact:
                    dd_ex, au_ex = self.opened_exact[idx_c]
                    y_fp64 = y_fp64 + _dd_ratio(dd_ex, dd_num) * au_ex
                else:
                    tq = self.tile_q[idx_c]
                    if self.fo_active:
                        y_fp64 = y_fp64 + _dd_ratio(tq["z_jen"], dd_num) * tq["fo_vec"]
                    else:
                        y_fp64 = y_fp64 + _dd_ratio(tq["z_mid"], dd_num) * tq["vmean"]

        y_fin = bool(torch.isfinite(y_fp64).all().item())
        y_norm = _safe_norm_scalar_fp64(y_fp64) if y_fin else float("inf")
        if (
            any_overflow
            or (not y_fin)
            or (not math.isfinite(y_norm))
            or math.isinf(dd_num[0])
            or dd_num[2] <= 0.0
            or ((not self.fo_active) and y_norm > self.m_f * (1.0 + 1e-6) + 1e-12)
        ):
            self.cur_y = y_fp64
            self.cur_cert_analytic = float("inf")
            self.cur_cert = float("inf")
            return y_fp64, float("inf")

        if not has_closed:
            # Bit-identical to `_stable_dense_oracle_fp64`!
            self.cur_y = y_fp64
            self.cur_cert_analytic = 0.0
            self.cur_cert = 0.0
            return y_fp64, 0.0

        eps_num = _fp64_retrieval_roundoff_budget(
            self.index, self.q_norm, self.tau_f, self.m_f, y_norm, self.r_k_max, self.n_rail,
            has_closed_tiles=True, fo_active=self.fo_active,
        )
        cert_safe = float("inf") if (math.isinf(cert_analytic) or math.isinf(eps_num)) else _up(cert_analytic + eps_num)
        self.cur_y = y_fp64
        self.cur_cert_analytic = cert_analytic
        self.cur_cert = cert_safe
        return y_fp64, cert_safe

    def next_tile_log_impact(self, head_lip: float) -> float | None:
        if not self.unopened_order:
            return None
        if head_lip <= 0.0:
            return None
        top_idx = self.unopened_order[0]
        rh, rl, rc = self.tile_q[top_idx]["res_dd"]
        if rc <= 0.0 or rh == -math.inf:
            return math.log(head_lip) - 700.0
        dh, dl, dc = self.cur_denom_dd
        if math.isinf(rh) or math.isinf(rc):
            return float("inf")
        if dc <= 0.0 or dh == -math.inf:
            return float("inf")
        return math.log(head_lip) + _dd_diff(rh, rl, dh, dl) + math.log(rc) - math.log(dc)

    def open_next_tile(self) -> tuple[torch.Tensor, float, int]:
        idx_c = self.unopened_order.pop(0)
        if idx_c not in self.opened_exact:
            _verify_bound_index_fine_tile(self.index, idx_c)
            k7_c = self.index["fine_k"][idx_c]
            v_c = self.index["fine_v"][idx_c]
            w_c = self.index["fine_w"][idx_c]
            log_w_c = self.index["fine_log_w"][idx_c]
            dd_c, au_c = _eval_exact_tile_terms_stable(k7_c, v_c, w_c, log_w_c, self.q64, self.tau_f)
            self.opened_exact[idx_c] = (dd_c, au_c)
            self.records_read += int(k7_c.size(0))
        y_fp64, cert_fp64 = self._eval_current()
        return y_fp64, cert_fp64, idx_c


# ---------------- 6. End-to-End Output-Logit & Top-1 Preservation Certifier ----------------

def _is_autocast_active(device: torch.device) -> bool:
    """Check whether PyTorch autocast is currently active on `device` (fixes R2-B1!)."""
    try:
        return bool(torch.is_autocast_enabled(device.type))
    except TypeError:
        return bool(torch.is_autocast_enabled())


def _matprod_log_safe(a_abs: torch.Tensor, b_abs: torch.Tensor) -> bool:
    """Return True iff all nonzero inputs & products `|a_ij| * |b_jk|` stay well inside normal FP64 range (fixes R2-B4 + R4-B9!)."""
    if a_abs.numel() == 0 or b_abs.numel() == 0:
        return True
    if (not bool(torch.isfinite(a_abs).all().item())) or (not bool(torch.isfinite(b_abs).all().item())):
        return False
    a_nz = a_abs[a_abs > 0.0]
    b_nz = b_abs[b_abs > 0.0]
    if a_nz.numel() == 0 or b_nz.numel() == 0:
        return True
    la_min = math.log(float(a_nz.min().item()))
    la_max = math.log(float(a_nz.max().item()))
    lb_min = math.log(float(b_nz.min().item()))
    lb_max = math.log(float(b_nz.max().item()))
    return (
        la_min >= -600.0
        and la_max <= 600.0
        and lb_min >= -600.0
        and lb_max <= 600.0
        and (la_min + lb_min >= -600.0)
        and (la_max + lb_max <= 600.0)
    )


def _list_to_validated_fp64_tensor(obj: Any, name: str, *, allow_inf: bool = True) -> torch.Tensor:
    """Convert nested Python list/tuple to FP64 tensor while rejecting bools/NaNs/negatives (fixes R2-B13!)."""
    def _rec(x: Any) -> Any:
        if isinstance(x, (list, tuple)):
            return [_rec(el) for el in x]
        return _validate_nonneg_float(x, name, allow_inf=allow_inf)
    cleaned = _rec(obj)
    return torch.tensor(cleaned, dtype=torch.float64)


def _check_readout_no_hooks(readout: nn.Module) -> None:
    """Reject any PyTorch forward/pre-forward hooks on `readout`, its submodules, or globally (fixes R3-B7 + R4-B3!)."""
    if (
        getattr(torch.nn.modules.module, "_global_forward_hooks", None)
        or getattr(torch.nn.modules.module, "_global_forward_pre_hooks", None)
    ):
        raise ValueError("Global PyTorch forward hooks are active; certified model execution is not permitted")
    for sub in readout.modules():
        if getattr(sub, "_forward_hooks", None) or getattr(sub, "_forward_pre_hooks", None):
            raise ValueError(
                f"Forward/pre-forward hooks on {type(sub).__name__} are not permitted in certified model execution"
            )


def _check_linear_standard_and_no_hooks(layer: nn.Module, name: str) -> None:
    """Require an un-subclassed, un-overridden, hook-free `nn.Linear` (fixes R4-B3!)."""
    if type(layer) is not nn.Linear:
        raise ValueError(f"Certified model layer {name} must be an exact nn.Linear, got {type(layer).__name__}")
    if "forward" in layer.__dict__:
        raise ValueError(f"Instance-overridden forward() on {name} is not permitted in certified model execution")
    _check_readout_no_hooks(layer)


class _BoundAdditiveTerminalReadout:
    """Sealed additive terminal readout bound to an un-overridden, hook-free `v66.DeepTerminalCopyReadoutV66` (fixes R2-B14 + R3-B7!)."""

    __slots__ = ("_readout", "_h_full", "_meta", "_positions", "_batch_idx", "_vocab")

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("Subclassing _BoundAdditiveTerminalReadout is not permitted")

    def __init__(
        self,
        readout: v66.DeepTerminalCopyReadoutV66,
        h_full: torch.Tensor,
        meta: v66.MultimodalBatchMeta,
        positions: int,
        batch_idx: int,
        vocab: int,
    ):
        if type(self) is not _BoundAdditiveTerminalReadout:
            raise TypeError("Subclassing _BoundAdditiveTerminalReadout is not permitted")
        if type(readout) is not v66.DeepTerminalCopyReadoutV66:
            raise TypeError(
                f"Certified additive readout requires exact un-subclassed DeepTerminalCopyReadoutV66, "
                f"got {type(readout).__name__}"
            )
        if "forward" in readout.__dict__:
            raise ValueError("Instance-overridden forward() on DeepTerminalCopyReadoutV66 is not permitted")
        _check_readout_no_hooks(readout)
        self._readout = readout
        self._h_full = h_full
        self._meta = meta
        self._positions = int(positions)
        self._batch_idx = int(batch_idx)
        self._vocab = int(vocab)

    def __call__(self, logits_1d: torch.Tensor) -> torch.Tensor:
        if type(self._readout) is not v66.DeepTerminalCopyReadoutV66 or "forward" in self._readout.__dict__:
            raise ValueError("DeepTerminalCopyReadoutV66 was mutated after wrapping")
        _check_readout_no_hooks(self._readout)
        buf = self._h_full.new_zeros((self._h_full.size(0), self._vocab), dtype=logits_1d.dtype)
        buf[self._batch_idx] = logits_1d
        # Call unbound class forward directly (avoiding any late-registered hook dispatch!)
        return v66.DeepTerminalCopyReadoutV66.forward(
            self._readout, buf, self._h_full, self._meta, positions=self._positions
        )[self._batch_idx]


def _validate_sealed_terminal_readout(fn: Any) -> None:
    """Require exact un-subclassed `_BoundAdditiveTerminalReadout` without hooks (fixes R2-B14 + R3-B7!)."""
    if fn is None:
        return
    if type(fn) is not _BoundAdditiveTerminalReadout:
        raise ValueError(
            "apply_terminal_readout must be an exact un-subclassed _BoundAdditiveTerminalReadout bound to "
            "DeepTerminalCopyReadoutV66 (arbitrary callables/subclasses violate additive soundness; "
            "pass lexical_bonus for additive offsets or use retrieve_until_top1_certified_from_state)"
        )
    _check_readout_no_hooks(fn._readout)


class OutputLogitCertifier:
    """End-to-End Output-Logit, Cross-Entropy, Softmax L1/TV, and Exact Top-1 Preservation Certifier.

    Fixes B3, B4, B5, B10, B11, B13, and A2–A5:
      - Explicit certification target:
          * `target_mode="model"` (default): certifies actual `ChordV67.read` / `ChordV66.read`
            execution in the model's exact weight/rail dtypes (`FP32`/`FP16`/`BF16`/`FP64`,
            including `DeepTerminalCopyReadoutV66` `scatter_add` bonus) with complete Higham
            forward-evaluation & cast rounding enclosures!
          * `target_mode="fp64"`: certifies exact FP64 surrogate execution (`eval_fused_logits_fp64`)
            with complete Higham FP64 matrix-product & residual-addition rounding enclosures!
      - Enforces `activation="silu"` when wrapping any `SemanticEvidenceHeadV66`/`V67` (which
        hardcodes `F.silu` at `models_chord_v66.py:4467`).
      - Posteriori-certified FP64 SVD spectral norm upper bounds (`_exact_spectral_norm_fp64`)
        and Higham `gamma_k * |A| @ |B|` matrix-product enclosures on `U_head = W_head @ W_out`
        and centered pullbacks (preventing catastrophic cancellation!).
      - Live parent-model resolution + independent cloned snapshots + `torch.equal` content
        verification (catching `.data`, `.half()`, module replacement, and inference-mode params!).
    """

    def __init__(
        self,
        model_or_head: Any,
        *,
        lm_head: nn.Linear | None = None,
        activation: str = "silu",
        target_mode: str = "model",
        outward_eps: float = 1e-12,
    ):
        if target_mode not in ("model", "fp64"):
            raise ValueError(f"target_mode must be 'model' or 'fp64', got {target_mode!r}")
        out_eps = _validate_nonneg_float(outward_eps, "outward_eps")

        if hasattr(model_or_head, "semantic_head") and hasattr(model_or_head, "head"):
            self._parent_model: Any = model_or_head
            self._explicit_lm_head: nn.Linear | None = lm_head
            sem_head = model_or_head.semantic_head
            head = model_or_head.head if lm_head is None else lm_head
        else:
            self._parent_model = None
            self._explicit_lm_head = lm_head
            sem_head = model_or_head
            head = lm_head

        if sem_head is None:
            raise ValueError("Model must have an enabled semantic_head")
        if head is None or not hasattr(head, "weight"):
            raise ValueError("Must supply a model with `.head` or an explicit `lm_head` with `.weight`")
        if not (hasattr(sem_head, "fusion_in") and hasattr(sem_head, "fusion_out")):
            raise ValueError("semantic_head must expose `fusion_in` and `fusion_out` linear layers")

        act_key = str(activation).strip().lower()
        _ = get_activation_fn(act_key)
        # B5 FIX: V66/V67 semantic heads ALWAYS execute F.silu — forbid mismatched activation!
        if isinstance(sem_head, v66.SemanticEvidenceHeadV66) and act_key != "silu":
            raise ValueError(
                f"SemanticEvidenceHeadV66/V67 always executes F.silu; activation={activation!r} is unsound"
            )

        self.semantic_head = sem_head
        self.lm_head = head
        self.activation = act_key
        self.act_lip = get_activation_lipschitz(act_key)
        self.act_fn = get_activation_fn(act_key)
        self.target_mode = str(target_mode)
        self.outward_eps = out_eps

        self.rail_dim = int(sem_head.rail_dim)
        self.k_reads = int(sem_head.k_reads)
        self.d_mem = int(sem_head.d_mem)
        self.fus_hid = int(sem_head.fusion_in.weight.size(0))

        # Raw cloned snapshots for single-source B10 + R8-B2 thread-safe cache validation
        self._cache_lock = threading.RLock()
        self._raw_snapshots: tuple[torch.Tensor | None, ...] = ()
        self._raw_module_ids: tuple[int, ...] = ()

        self.sigma_fusion_out: float = 0.0
        self.sigma_fusion_in_r: float = 0.0
        self.sigma_fusion_in_r_per_head: list[float] = []
        self.L_fus: float = 0.0
        self.L_fus_per_head: list[float] = []
        self._log_L_fus: float = -math.inf
        self._log_L_fus_per_head: list[float] = []
        self.R_head: float = 0.0
        self.vocab: int = 0

        self.w_in_h_fp64: torch.Tensor = torch.empty((0, 0), dtype=torch.float64)
        self.w_in_r_fp64: torch.Tensor = torch.empty((0, 0), dtype=torch.float64)
        self.b_in_fp64: torch.Tensor | None = None
        self.w_out_fp64: torch.Tensor = torch.empty((0, 0), dtype=torch.float64)
        self.b_out_fp64: torch.Tensor | None = None
        self.w_in_r_row_norms: torch.Tensor = torch.empty((0,), dtype=torch.float64)
        self.w_in_r_head_row_norms: torch.Tensor = torch.empty((0, 0), dtype=torch.float64)
        self.w_head_fp64: torch.Tensor = torch.empty((0, 0), dtype=torch.float64)
        self.w_head_row_norms: torch.Tensor = torch.empty((0,), dtype=torch.float64)
        self.head_bias_fp64: torch.Tensor | None = None
        self.u_head_fp64: torch.Tensor | None = None
        self.u_head_err_fp64: torch.Tensor | None = None
        self._u_head_safe: bool = True
        self.refresh()

    def _resolve_live_modules(self) -> tuple[Any, nn.Module]:
        if self._parent_model is not None:
            sem = getattr(self._parent_model, "semantic_head", None)
            hd = getattr(self._parent_model, "head", None) if self._explicit_lm_head is None else self._explicit_lm_head
            if sem is None or hd is None:
                raise ValueError("Parent model no longer has valid semantic_head or head")
            if isinstance(sem, v66.SemanticEvidenceHeadV66) and self.activation != "silu":
                raise ValueError("SemanticEvidenceHeadV66/V67 requires activation='silu'")
            return sem, hd
        return self.semantic_head, self.lm_head

    def _live_weight_tensors(self, sem: Any, hd: nn.Module) -> tuple[torch.Tensor | None, ...]:
        return (
            sem.fusion_in.weight,
            getattr(sem.fusion_in, "bias", None),
            sem.fusion_out.weight,
            getattr(sem.fusion_out, "bias", None),
            hd.weight,
            getattr(hd, "bias", None),
        )

    def _verify_model_execution_contract(self, model_override: nn.Module | None = None) -> None:
        """Verify hook-free, standard-forward execution contract for `target_mode='model'` (fixes R4-B3!)."""
        if self.target_mode != "model":
            return
        sem, hd = self._resolve_live_modules()
        if type(sem) not in (v66.SemanticEvidenceHeadV66, m67.SemanticEvidenceHeadV67):
            raise ValueError(
                f"Certified model semantic_head must be exact SemanticEvidenceHeadV66/V67, got {type(sem).__name__}"
            )
        if "forward" in sem.__dict__ or "retrieve_dense" in sem.__dict__ or "_build_memory" in sem.__dict__:
            raise ValueError("Instance-overridden forward/retrieve_dense/_build_memory on semantic_head is not permitted")
        _check_readout_no_hooks(sem)
        _check_linear_standard_and_no_hooks(sem.wq, "semantic_head.wq")
        _check_linear_standard_and_no_hooks(sem.fusion_in, "semantic_head.fusion_in")
        _check_linear_standard_and_no_hooks(sem.fusion_out, "semantic_head.fusion_out")
        _check_linear_standard_and_no_hooks(hd, "lm_head")
        parent = model_override if model_override is not None else self._parent_model
        if parent is not None:
            # R5-B3 FIX: Reject parent-model subclasses that may override `read()` / `forward()` / `states()`!
            if type(parent) not in (v66.ChordV66, m67.ChordV67):
                raise ValueError(
                    f"Certified parent model must be exact ChordV66 or ChordV67, got {type(parent).__name__}"
                )
            if "read" in parent.__dict__ or "forward" in parent.__dict__ or "states" in parent.__dict__:
                raise ValueError("Instance-overridden read()/forward()/states() on model is not permitted")
            _check_readout_no_hooks(parent)

    @staticmethod
    def _snapshots_match_live(
        live_ts: tuple[torch.Tensor | None, ...],
        snaps: tuple[torch.Tensor | None, ...],
    ) -> bool:
        if len(live_ts) != len(snaps):
            return False
        for lt, snap in zip(live_ts, snaps):
            if (lt is None) != (snap is None):
                return False
            if lt is not None and snap is not None:
                if lt.dtype != snap.dtype or lt.device != snap.device or lt.shape != snap.shape:
                    return False
                if not torch.equal(lt.detach(), snap):
                    return False
        return True

    @torch.no_grad()
    def _ensure_fresh(self) -> None:
        """Thread-safe content-verified cache check catching `.data`, `.half()`, module replacement, hooks & concurrent updates (B10 + R4-B3 + R8-B2!)."""
        with self._cache_lock:
            self._verify_model_execution_contract()
            sem, hd = self._resolve_live_modules()
            mod_ids = (id(sem), id(sem.fusion_in), id(sem.fusion_out), id(hd))
            if mod_ids != self._raw_module_ids:
                self.refresh()
                return
            live_ts = self._live_weight_tensors(sem, hd)
            if not self._snapshots_match_live(live_ts, self._raw_snapshots):
                self.refresh()

    @torch.no_grad()
    def refresh(self) -> None:
        """Transactionally recompute all derived FP64 bounds from a SINGLE entry snapshot of live params (R7-B1 + R8-B2!)."""
        with self._cache_lock:
            try:
                for _attempt in range(4):
                    self._verify_model_execution_contract()
                    sem, hd = self._resolve_live_modules()
                    rail_dim = int(sem.rail_dim)
                    k_reads = int(sem.k_reads)
                    d_mem = int(sem.d_mem)

                    # R8-B2 CRITICAL FIX: Snapshot ALL raw live parameters ONCE at transaction entry and derive
                    # EVERY cached tensor/bound/pullback strictly from `raw_snapshots` (never re-read live params!).
                    raw_module_ids = (id(sem), id(sem.fusion_in), id(sem.fusion_out), id(hd))
                    live_ts = self._live_weight_tensors(sem, hd)
                    raw_snapshots = tuple(
                        None if t is None else t.detach().clone().contiguous() for t in live_ts
                    )
                    w_in, b_in, w_out, b_out, w_hd, b_hd = raw_snapshots
                    assert w_in is not None and w_out is not None and w_hd is not None

                    expected_r_cols = k_reads * d_mem
                    if w_in.ndim != 2 or w_in.size(1) != rail_dim + expected_r_cols:
                        raise ValueError(
                            f"Expected fusion_in.weight columns = {rail_dim + expected_r_cols}, got {tuple(w_in.shape)}"
                        )
                    if w_out.ndim != 2 or w_out.size(0) != rail_dim or w_out.size(1) != w_in.size(0):
                        raise ValueError(
                            f"Incompatible fusion_out.weight shape {tuple(w_out.shape)} for rail_dim={rail_dim}, hid={w_in.size(0)}"
                        )
                    if w_hd.ndim != 2 or w_hd.size(1) != rail_dim:
                        raise ValueError(f"Expected head.weight shape [V, {rail_dim}], got {tuple(w_hd.shape)}")

                    fus_hid = int(w_in.size(0))
                    w_in_64 = w_in.to(dtype=torch.float64).clone().contiguous()
                    w_out_64 = w_out.to(dtype=torch.float64).clone().contiguous()
                    w_hd_64 = w_hd.to(dtype=torch.float64).clone().contiguous()
                    if (
                        (not bool(torch.isfinite(w_in_64).all().item()))
                        or (not bool(torch.isfinite(w_out_64).all().item()))
                        or (not bool(torch.isfinite(w_hd_64).all().item()))
                    ):
                        raise ValueError("fusion_in, fusion_out, or head weight contains nonfinite values")

                    w_in_h_fp64 = w_in_64[:, :rail_dim].clone().contiguous()
                    w_in_r_fp64 = w_in_64[:, rail_dim:].clone().contiguous()

                    b_in_fp64: torch.Tensor | None = None
                    if b_in is not None:
                        b_in_64 = b_in.to(dtype=torch.float64).clone().contiguous()
                        if not bool(torch.isfinite(b_in_64).all().item()):
                            raise ValueError("fusion_in.bias contains nonfinite values")
                        b_in_fp64 = b_in_64

                    b_out_fp64: torch.Tensor | None = None
                    if b_out is not None:
                        b_out_64 = b_out.to(dtype=torch.float64).clone().contiguous()
                        if not bool(torch.isfinite(b_out_64).all().item()):
                            raise ValueError("fusion_out.bias contains nonfinite values")
                        b_out_fp64 = b_out_64

                    head_bias_fp64: torch.Tensor | None = None
                    if b_hd is not None:
                        b64 = b_hd.to(dtype=torch.float64).clone().contiguous()
                        if not bool(torch.isfinite(b64).all().item()):
                            raise ValueError("LM head bias contains nonfinite values")
                        head_bias_fp64 = b64

                    sigma_fusion_out = _exact_spectral_norm_fp64(w_out_64, outward_eps=self.outward_eps)
                    sigma_fusion_in_r = _exact_spectral_norm_fp64(w_in_r_fp64, outward_eps=self.outward_eps)
                    sigma_fusion_in_r_per_head = [
                        _exact_spectral_norm_fp64(
                            w_in_r_fp64[:, hi * d_mem : (hi + 1) * d_mem],
                            outward_eps=self.outward_eps,
                        )
                        for hi in range(k_reads)
                    ]

                    def _factorized_l_fus_with_log(sig_r: float) -> tuple[float, float]:
                        lp = _safe_log_pos_prod(self.act_lip, sigma_fusion_out)
                        if lp == -math.inf or sig_r <= 0.0:
                            return 0.0, -math.inf
                        if math.isinf(lp) or math.isinf(sig_r):
                            return float("inf"), float("inf")
                        lt = lp + math.log(sig_r)
                        lt_up = lt + 8.0 * _EPS64 * (abs(lt) + 1.0)
                        if lt_up > 709.0:
                            return float("inf"), lt_up
                        if lt_up < -745.0:
                            return math.nextafter(0.0, 1.0), lt_up
                        return _up(math.exp(lt_up) * (1.0 + 4.0 * _EPS64)), lt_up

                    l_fus, log_l_fus = _factorized_l_fus_with_log(sigma_fusion_in_r)
                    lf_pairs = [_factorized_l_fus_with_log(s_h) for s_h in sigma_fusion_in_r_per_head]
                    l_fus_per_head = [p[0] for p in lf_pairs]
                    log_l_fus_per_head = [p[1] for p in lf_pairs]

                    row_pad = 1.0 + self.outward_eps + _gamma(k_reads * d_mem + 4, _EPS64)
                    w_in_r_row_norms = _safe_vec_norm_fp64(w_in_r_fp64, dim=-1, upper=True) * row_pad
                    head_pad = 1.0 + self.outward_eps + _gamma(d_mem + 4, _EPS64)
                    w_in_r_head_row_norms = torch.stack(
                        [
                            _safe_vec_norm_fp64(
                                w_in_r_fp64[:, hi * d_mem : (hi + 1) * d_mem], dim=-1, upper=True
                            ) * head_pad
                            for hi in range(k_reads)
                        ],
                        dim=-1,
                    )

                    vocab = int(w_hd_64.size(0))
                    if vocab > 0:
                        hd_pad = 1.0 + self.outward_eps + _gamma(rail_dim + 4, _EPS64)
                        rn = _safe_vec_norm_fp64(w_hd_64, dim=-1, upper=True)
                        w_head_row_norms = rn * hd_pad
                        r_max = float(rn.max().item())
                        r_head = _up(r_max * hd_pad) if r_max > 0.0 else 0.0
                        u_head_safe = _matprod_log_safe(w_hd_64.abs(), w_out_64.abs())
                        if u_head_safe and vocab * fus_hid <= 16_000_000:
                            u_mat = w_hd_64 @ w_out_64
                            u_err = _gamma(rail_dim + 4, _EPS64) * (w_hd_64.abs() @ w_out_64.abs())
                            if bool(torch.isfinite(u_mat).all().item()) and bool(torch.isfinite(u_err).all().item()):
                                u_head_fp64: torch.Tensor | None = u_mat
                                u_head_err_fp64: torch.Tensor | None = u_err
                            else:
                                u_head_safe = False
                                u_head_fp64 = None
                                u_head_err_fp64 = None
                        else:
                            u_head_fp64 = None
                            u_head_err_fp64 = None
                    else:
                        w_head_row_norms = torch.empty((0,), dtype=torch.float64, device=w_hd_64.device)
                        r_head = 0.0
                        u_head_safe = True
                        u_head_fp64 = None
                        u_head_err_fp64 = None

                    # Re-check if live params drifted concurrently while computing SVDs; retry if so!
                    cur_sem, cur_hd = self._resolve_live_modules()
                    cur_mod_ids = (id(cur_sem), id(cur_sem.fusion_in), id(cur_sem.fusion_out), id(cur_hd))
                    if cur_mod_ids == raw_module_ids and self._snapshots_match_live(
                        self._live_weight_tensors(cur_sem, cur_hd), raw_snapshots
                    ):
                        break
                else:
                    # R9-B1 CRITICAL FIX: NEVER fall through to publication after 4 failed live comparisons!
                    raise RuntimeError(
                        "OutputLogitCertifier.refresh(): live parameters changed concurrently on all 4 attempts; "
                        "refusing to publish unvalidated cache (R9-B1!)"
                    )
            except Exception:
                # R7-B1 FIX: Invalidate cache on ANY refresh exception so subsequent calls MUST rebuild cleanly!
                self._raw_module_ids = ()
                self._raw_snapshots = ()
                raise

            # Atomic commit of all validated replacement fields (internally consistent with `raw_snapshots`!)
            self.semantic_head = sem
            self.lm_head = hd
            self.rail_dim = rail_dim
            self.k_reads = k_reads
            self.d_mem = d_mem
            self.fus_hid = fus_hid
            self.w_in_h_fp64 = w_in_h_fp64
            self.w_in_r_fp64 = w_in_r_fp64
            self.w_out_fp64 = w_out_64
            self.w_head_fp64 = w_hd_64
            self.b_in_fp64 = b_in_fp64
            self.b_out_fp64 = b_out_fp64
            self.head_bias_fp64 = head_bias_fp64
            self.sigma_fusion_out = sigma_fusion_out
            self.sigma_fusion_in_r = sigma_fusion_in_r
            self.sigma_fusion_in_r_per_head = sigma_fusion_in_r_per_head
            self.L_fus = l_fus
            self._log_L_fus = log_l_fus
            self.L_fus_per_head = l_fus_per_head
            self._log_L_fus_per_head = log_l_fus_per_head
            self.w_in_r_row_norms = w_in_r_row_norms
            self.w_in_r_head_row_norms = w_in_r_head_row_norms
            self.vocab = vocab
            self.w_head_row_norms = w_head_row_norms
            self.R_head = r_head
            self._u_head_safe = u_head_safe
            self.u_head_fp64 = u_head_fp64
            self.u_head_err_fp64 = u_head_err_fp64
            self._raw_module_ids = raw_module_ids
            self._raw_snapshots = raw_snapshots

    def summary(self) -> dict[str, Any]:
        with self._cache_lock:
            self._ensure_fresh()
            return {
                "activation": self.activation,
                "target_mode": self.target_mode,
                "act_lip": self.act_lip,
                "sigma_fusion_out": self.sigma_fusion_out,
                "sigma_fusion_in_r": self.sigma_fusion_in_r,
                "sigma_fusion_in_r_per_head": list(self.sigma_fusion_in_r_per_head),
                "L_fus": self.L_fus,
                "L_fus_per_head": list(self.L_fus_per_head),
                "R_head": self.R_head,
                "vocab": self.vocab,
                "rail_dim": self.rail_dim,
                "fus_hid": self.fus_hid,
                "k_reads": self.k_reads,
                "d_mem": self.d_mem,
            }

    def _parse_eps_r(
        self,
        eps_r: float | Sequence[float] | torch.Tensor,
    ) -> tuple[float, list[float] | None, float, float, float]:
        """Parse scalar or per-head `[K_read]` error bound returning `(eps_r_l2, eps_heads, eps_pre, eps_h, log_eps_h)` (B13 + R3-B10!)."""
        def _log_mul_lf(log_lf: float, e_val: float) -> float:
            if log_lf == -math.inf or e_val <= 0.0:
                return -math.inf
            if math.isinf(log_lf) or math.isinf(e_val):
                return float("inf")
            lv = log_lf + math.log(e_val)
            return lv + 8.0 * _EPS64 * (abs(lv) + 1.0)

        def _exp_from_log_up(lv: float) -> float:
            if lv == -math.inf:
                return 0.0
            if lv > 709.0:
                return float("inf")
            if lv < -745.0:
                return math.nextafter(0.0, 1.0)
            return _up(math.exp(lv) * (1.0 + 4.0 * _EPS64))

        if isinstance(eps_r, torch.Tensor):
            if eps_r.dtype == torch.bool:
                raise ValueError("eps_r tensor cannot have bool dtype")
            t64 = eps_r.detach().double()
            if t64.ndim == 0:
                val = _validate_nonneg_float(t64.item(), "eps_r", allow_inf=True)
                eps_pre = _mul_nonneg_safe(self.sigma_fusion_in_r, val)
                log_eps_h = _log_mul_lf(self._log_L_fus, val)
                eps_h = _exp_from_log_up(log_eps_h)
                return val, None, eps_pre, eps_h, log_eps_h
            if t64.ndim == 1 and t64.numel() == self.k_reads:
                vals = [_validate_nonneg_float(x, "eps_r", allow_inf=True) for x in t64.tolist()]
            else:
                raise ValueError(
                    f"eps_r tensor must be scalar or 1D of length {self.k_reads}, got shape {tuple(t64.shape)}"
                )
        elif isinstance(eps_r, (list, tuple)):
            if len(eps_r) != self.k_reads:
                raise ValueError(f"Per-head eps_r must have length {self.k_reads}, got {len(eps_r)}")
            vals = [_validate_nonneg_float(x, f"eps_r[{i}]", allow_inf=True) for i, x in enumerate(eps_r)]
        else:
            val = _validate_nonneg_float(eps_r, "eps_r", allow_inf=True)
            eps_pre = _mul_nonneg_safe(self.sigma_fusion_in_r, val)
            log_eps_h = _log_mul_lf(self._log_L_fus, val)
            eps_h = _exp_from_log_up(log_eps_h)
            return val, None, eps_pre, eps_h, log_eps_h

        eps_r_l2 = _hypot_up(vals)
        eps_pre_joint = _mul_nonneg_safe(self.sigma_fusion_in_r, eps_r_l2)
        eps_pre_block_raw = sum(_mul_nonneg_safe(s, e) for s, e in zip(self.sigma_fusion_in_r_per_head, vals))
        eps_pre_block = (
            _up(eps_pre_block_raw * (1.0 + _gamma(self.k_reads + 4, _EPS64)))
            if (math.isfinite(eps_pre_block_raw) and eps_pre_block_raw > 0.0)
            else eps_pre_block_raw
        )
        eps_pre = min(eps_pre_joint, eps_pre_block)
        log_joint = _log_mul_lf(self._log_L_fus, eps_r_l2)
        log_terms_blk = [_log_mul_lf(ll, eh) for ll, eh in zip(self._log_L_fus_per_head, vals)]
        log_block = _logsumexp_list(log_terms_blk)
        if math.isfinite(log_block):
            log_block = log_block + 8.0 * _EPS64 * (abs(log_block) + 1.0)
        log_eps_h = min(log_joint, log_block)
        eps_h = _exp_from_log_up(log_eps_h)
        return eps_r_l2, vals, eps_pre, eps_h, log_eps_h

    def bound_hidden_error(
        self,
        eps_r: float | Sequence[float] | torch.Tensor,
    ) -> tuple[float, float]:
        with self._cache_lock:
            self._ensure_fresh()
            eps_r_l2, _, _, eps_h, _ = self._parse_eps_r(eps_r)
            return eps_r_l2, eps_h

    @torch.no_grad()
    def eval_fused_logits_fp64(
        self,
        h_sel: torch.Tensor,
        reads: torch.Tensor,
        *,
        lexical_bonus: torch.Tensor | None = None,
        return_pre_act: bool = False,
    ) -> tuple:
        """Evaluate exact FP64 surrogate fused hidden state & output logits."""
        return_pre_act = _require_bool(return_pre_act, "return_pre_act")
        with self._cache_lock:
            self._ensure_fresh()
            dev = self.w_head_fp64.device
            h64 = h_sel.detach().to(device=dev, dtype=torch.float64)
            if h64.size(-1) != self.rail_dim:
                raise ValueError(f"Expected h_sel last dim {self.rail_dim}, got {tuple(h64.shape)}")
            lead = h64.shape[:-1]
            r64 = reads.detach().to(device=dev, dtype=torch.float64).reshape(*lead, self.k_reads * self.d_mem)
            if (not bool(torch.isfinite(h64).all().item())) or (not bool(torch.isfinite(r64).all().item())):
                raise ValueError("h_sel or reads contains nonfinite values")

            pre = F.linear(h64, self.w_in_h_fp64, self.b_in_fp64) + F.linear(r64, self.w_in_r_fp64, None)
            delta_h = F.linear(self.act_fn(pre), self.w_out_fp64, self.b_out_fp64)
            h_fused = h64 + delta_h
            logits = F.linear(h_fused, self.w_head_fp64, self.head_bias_fp64)
            if lexical_bonus is not None:
                lb64 = lexical_bonus.detach().to(device=dev, dtype=torch.float64)
                if lb64.shape != logits.shape:
                    raise ValueError(f"lexical_bonus shape {tuple(lb64.shape)} != logits shape {tuple(logits.shape)}")
                if not bool(torch.isfinite(lb64).all().item()):
                    raise ValueError("lexical_bonus contains nonfinite values")
                logits = logits + lb64
            if return_pre_act:
                return logits, h_fused, pre
            return logits, h_fused

    @torch.no_grad()
    def _eval_fused_logits_model_dtype_from_snaps(
        self,
        h_sel: torch.Tensor,
        reads: torch.Tensor,
        raw_snaps: tuple[torch.Tensor | None, ...],
        *,
        h_out_dtype: torch.dtype | None = None,
        lexical_bonus: torch.Tensor | None = None,
        apply_terminal_readout: Callable[[torch.Tensor], torch.Tensor] | None = None,
        return_pre_act: bool = False,
    ) -> tuple:
        """Evaluate exact model-dtype fusion + LM head strictly from immutable `raw_snaps` (fixes R9-B2!)."""
        w_in, b_in, w_out, b_out, w_hd, b_hd = raw_snaps
        assert w_in is not None and w_out is not None and w_hd is not None
        dev = w_in.device
        if self.target_mode == "model" and _is_autocast_active(dev):
            raise ValueError(
                "OutputLogitCertifier(target_mode='model') cannot certify under an active torch.autocast context; "
                "disable autocast or use explicit model dtypes"
            )
        _validate_sealed_terminal_readout(apply_terminal_readout)
        h_in = h_sel.detach().to(device=dev)
        if h_in.size(-1) != self.rail_dim:
            raise ValueError(f"Expected h_sel last dim {self.rail_dim}, got {tuple(h_in.shape)}")
        lead = h_in.shape[:-1]
        out_dtype = h_in.dtype if h_out_dtype is None else h_out_dtype
        r_f32 = reads.detach().to(device=dev, dtype=torch.float32).reshape(*lead, self.k_reads * self.d_mem)
        if (not bool(torch.isfinite(h_in).all().item())) or (not bool(torch.isfinite(r_f32).all().item())):
            raise ValueError("h_sel or reads contains nonfinite values")

        with _autocast_disabled(dev):
            h_f32 = h_in.float()
            fus_raw = torch.cat((h_f32, r_f32), dim=-1)
            fus_in = fus_raw.to(w_in.dtype)
            if (not bool(torch.isfinite(fus_raw).all().item())) or (not bool(torch.isfinite(fus_in).all().item())):
                raise ValueError("Model-dtype fusion input cast produced nonfinite values (R4-B8!)")
            pre = F.linear(fus_in, w_in, b_in)
            if (not bool(torch.isfinite(pre).all().item())) or (not bool(torch.isfinite(pre.float()).all().item())):
                raise ValueError("Model-dtype fusion_in preactivation or pre.float() overflowed to nonfinite (R4-B8!)")
            dh_mid = self.act_fn(pre)
            if not bool(torch.isfinite(dh_mid).all().item()):
                raise ValueError("Model-dtype fusion activation produced nonfinite values (R4-B8!)")
            delta_h_raw = F.linear(dh_mid, w_out, b_out)
            delta_h = delta_h_raw.float()
            if (not bool(torch.isfinite(delta_h_raw).all().item())) or (not bool(torch.isfinite(delta_h).all().item())):
                raise ValueError("Model-dtype fusion_out or delta_h.float() produced nonfinite values (R4-B8!)")
            out_f32 = h_f32 + delta_h
            h_fused = out_f32.to(out_dtype)
            if (not bool(torch.isfinite(out_f32).all().item())) or (not bool(torch.isfinite(h_fused).all().item())):
                raise ValueError("Model-dtype residual addition or output cast produced nonfinite values (R4-B8!)")
            h_head_in = h_fused.to(w_hd.dtype)
            if not bool(torch.isfinite(h_head_in).all().item()):
                raise ValueError("Model-dtype LM head input cast produced nonfinite values (R4-B8!)")
            logits = F.linear(h_head_in, w_hd, b_hd)
            if not bool(torch.isfinite(logits).all().item()):
                raise ValueError("Model-dtype LM head produced nonfinite logits (R4-B8!)")
            if apply_terminal_readout is not None:
                logits = apply_terminal_readout(logits)
            elif lexical_bonus is not None:
                lb = lexical_bonus.detach().to(device=dev, dtype=logits.dtype)
                if lb.shape != logits.shape:
                    raise ValueError(f"lexical_bonus shape {tuple(lb.shape)} != logits shape {tuple(logits.shape)}")
                logits = logits + lb
            if not bool(torch.isfinite(logits).all().item()):
                raise ValueError("Model-dtype terminal logits contain nonfinite values (R4-B8!)")

        if return_pre_act:
            h64 = h_in.double()
            r64 = reads.detach().to(device=dev, dtype=torch.float64).reshape(*lead, self.k_reads * self.d_mem)
            pre_64 = F.linear(h64, self.w_in_h_fp64, self.b_in_fp64) + F.linear(r64, self.w_in_r_fp64, None)
            return logits, h_fused, pre_64
        return logits, h_fused

    @torch.no_grad()
    def eval_fused_logits_model_dtype(
        self,
        h_sel: torch.Tensor,
        reads: torch.Tensor,
        *,
        h_out_dtype: torch.dtype | None = None,
        lexical_bonus: torch.Tensor | None = None,
        apply_terminal_readout: Callable[[torch.Tensor], torch.Tensor] | None = None,
        return_pre_act: bool = False,
    ) -> tuple:
        """Reproduce actual `SemanticEvidenceHeadV66.forward` + `ChordV66.read` model-dtype execution (B5 + R2-B1 + R2-B14 + R4-B3/B8 + R9-B2!)."""
        return_pre_act = _require_bool(return_pre_act, "return_pre_act")
        with self._cache_lock:
            for _attempt in range(4):
                self._ensure_fresh()
                mod_ids = self._raw_module_ids
                snaps = self._raw_snapshots
                out = self._eval_fused_logits_model_dtype_from_snaps(
                    h_sel,
                    reads,
                    snaps,
                    h_out_dtype=h_out_dtype,
                    lexical_bonus=lexical_bonus,
                    apply_terminal_readout=apply_terminal_readout,
                    return_pre_act=return_pre_act,
                )
                cur_sem, cur_hd = self._resolve_live_modules()
                cur_ids = (id(cur_sem), id(cur_sem.fusion_in), id(cur_sem.fusion_out), id(cur_hd))
                if cur_ids == mod_ids and self._snapshots_match_live(self._live_weight_tensors(cur_sem, cur_hd), snaps):
                    return out
                self._raw_module_ids = ()
                self._raw_snapshots = ()
            raise RuntimeError(
                "OutputLogitCertifier.eval_fused_logits_model_dtype(): live parameters changed concurrently on all 4 attempts"
            )

    def _compute_neuron_rho(
        self,
        eps_r_l2: float,
        eps_heads: list[float] | None,
    ) -> torch.Tensor:
        rho_joint = _tensor_mul_nonneg_scalar(self.w_in_r_row_norms, eps_r_l2)
        if eps_heads is None:
            return rho_joint
        rho_block = torch.zeros_like(rho_joint)
        for hi, eh in enumerate(eps_heads):
            rho_block = rho_block + _tensor_mul_nonneg_scalar(self.w_in_r_head_row_norms[:, hi], eh)
        return torch.minimum(rho_joint, rho_block)

    def _compute_pre_act_roundoff(
        self,
        rho: torch.Tensor,               # [d_hid]
        eps_r_l2: float,
        *,
        h_sel_1d: torch.Tensor,
        r_approx_1d: torch.Tensor,
        eval_dtype: torch.dtype,
        _snap_dtypes: tuple[torch.dtype, torch.dtype, torch.dtype] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float, float, bool]:
        """Compute input-cast + `fusion_in` pre-activation roundoff BEFORE local slope evaluation (fixes R2-B2 + R2-B3!).

        Returns `(pre_err, pre_mag, h_abs, h_to_f32_err, r_abs, u_in_op, tiny_in, max_in, pre_domain_valid)` where
        componentwise input-cast errors (including FP16/BF16 subnormal/FTZ `tiny_cast` and overflow
        checks) are propagated THROUGH `|W_in|` BEFORE matmul!
        """
        dev = self.w_head_fp64.device
        u_eval, tiny_eval = _unit_roundoff(eval_dtype)
        h64 = h_sel_1d.detach().to(device=dev, dtype=torch.float64)
        r64 = r_approx_1d.detach().to(device=dev, dtype=torch.float64).reshape(-1)
        h_abs = h64.abs()
        r_abs = r64.abs()
        w_in_h_abs = self.w_in_h_fp64.abs()
        w_in_r_abs = self.w_in_r_fp64.abs()
        b_in_abs = torch.zeros(self.fus_hid, device=dev, dtype=torch.float64) if self.b_in_fp64 is None else self.b_in_fp64.abs()

        if self.target_mode == "model":
            if _snap_dtypes is not None:
                w_in_dt = _snap_dtypes[0]
            elif len(self._raw_snapshots) >= 5 and self._raw_snapshots[0] is not None:
                w_in_dt = self._raw_snapshots[0].dtype
            else:
                w_in_dt = self.semantic_head.fusion_in.weight.dtype
            u_in_w, tiny_in_w = _unit_roundoff(w_in_dt)
            max_in = _dtype_max_finite(w_in_dt)
            u_f32, tiny_f32 = _unit_roundoff(torch.float32)
            max_f32 = _dtype_max_finite(torch.float32)

            # Edge 1: h_sel -> float32 (exact for fp32/fp16/bf16, rounding+subnormal for fp64)
            if h_sel_1d.dtype in (torch.float32, torch.float16, torch.bfloat16):
                h_to_f32_err = torch.zeros_like(h_abs)
            else:
                h_to_f32_err = u_f32 * h_abs + tiny_f32
                if bool((h_abs > max_f32).any().item()):
                    h_to_f32_err = torch.where(h_abs > max_f32, torch.full_like(h_to_f32_err, float("inf")), h_to_f32_err)

            # Edge 2: float32 -> fusion_in.weight.dtype (componentwise BEFORE |W_in|; fixes R2-B2!)
            h_f32_mag = h_abs + h_to_f32_err
            r_mag = r_abs + (float("inf") if math.isinf(eps_r_l2) else eps_r_l2)
            r_to_f32_err = u_f32 * r_mag + tiny_f32
            if bool((r_mag > max_f32).any().item()):
                r_to_f32_err = torch.where(r_mag > max_f32, torch.full_like(r_to_f32_err, float("inf")), r_to_f32_err)
            r_f32_mag = r_mag + r_to_f32_err

            if w_in_dt in (torch.float32, torch.float64):
                h_to_win_err = torch.zeros_like(h_abs)
                r_to_win_err = torch.zeros_like(r_abs)
            else:
                h_to_win_err = u_in_w * h_f32_mag + tiny_in_w
                r_to_win_err = u_in_w * r_f32_mag + tiny_in_w
                if bool((h_f32_mag > max_in).any().item()):
                    h_to_win_err = torch.where(h_f32_mag > max_in, torch.full_like(h_to_win_err, float("inf")), h_to_win_err)
                if bool((r_f32_mag > max_in).any().item()):
                    r_to_win_err = torch.where(r_f32_mag > max_in, torch.full_like(r_to_win_err, float("inf")), r_to_win_err)

            h_cast_err = h_to_f32_err + h_to_win_err
            r_cast_err = r_to_f32_err + r_to_win_err
            u_in_op = max(u_in_w, u_eval)
            tiny_in = max(tiny_in_w, tiny_eval)
        else:
            h_to_f32_err = torch.zeros_like(h_abs)
            h_cast_err = torch.zeros_like(h_abs)
            r_cast_err = torch.zeros_like(r_abs)
            u_in_op = u_eval
            tiny_in = tiny_eval
            max_in = _dtype_max_finite(eval_dtype)

        # Propagate input cast errors THROUGH |W_in| (using 0 * inf = 0 safe matvec; fixes R2-B2!)
        pre_cast_err = _safe_matvec_nonneg(w_in_h_abs, h_cast_err) + _safe_matvec_nonneg(w_in_r_abs, r_cast_err)
        pre_mag = (
            _safe_matvec_nonneg(w_in_h_abs, h_abs + h_cast_err)
            + _safe_matvec_nonneg(w_in_r_abs, r_abs + r_cast_err)
            + b_in_abs
            + rho
        )
        d_in = self.rail_dim + self.k_reads * self.d_mem
        pre_err = pre_cast_err + _gamma(d_in + 8, u_in_op) * pre_mag + tiny_in
        pre_domain_valid = (
            bool(torch.isfinite(h_cast_err).all().item())
            and bool(torch.isfinite(r_cast_err).all().item())
            and bool(torch.isfinite(pre_err).all().item())
            and bool(torch.isfinite(pre_mag).all().item())
        )
        # R5-B4 + R6-B4 FIX: Track execution-domain overflow validity for ALL targets (incl. 'fp64'!)
        max_pre_lim = min(max_in, _dtype_max_finite(torch.float32)) if self.target_mode == "model" else max_in
        pre_ub = pre_mag + pre_err
        pre_over = (pre_ub > max_pre_lim) | (~torch.isfinite(pre_ub))
        if bool(pre_over.any().item()):
            pre_domain_valid = False
            pre_err = torch.where(pre_over, torch.full_like(pre_err, float("inf")), pre_err)
        return pre_err, pre_mag, h_abs, h_to_f32_err, r_abs, u_in_op, tiny_in, max_in, pre_domain_valid

    def _compute_forward_eval_roundoff(
        self,
        z_a: torch.Tensor,               # [V] FP64
        eps_h_fused: float,
        rho_total: torch.Tensor,         # [d_hid] = rho + pre_err (expanded!)
        pre_err: torch.Tensor,           # [d_hid]
        h_abs: torch.Tensor,             # [rail_dim]
        h_to_f32_err: torch.Tensor,      # [rail_dim]
        l_slope: torch.Tensor,           # [d_hid] computed OVER rho_total!
        u_in_op: float,
        tiny_in: float,
        max_in: float,
        pre_domain_valid: bool = True,
        *,
        h_sel_1d: torch.Tensor,
        r_approx_1d: torch.Tensor,
        pre_act_1d: torch.Tensor | None,
        lexical_bonus_1d: torch.Tensor | None,
        eval_dtype: torch.dtype,
        h_out_dtype: torch.dtype | None = None,
        _snap_dtypes: tuple[torch.dtype, torch.dtype, torch.dtype] | None = None,
    ) -> torch.Tensor:
        """Compute exact Higham forward-evaluation + cast roundoff enclosure `z_eval_err [V]` (B4 + B5 + R2-B2 + R2-B3!)."""
        dev = self.w_head_fp64.device
        u_eval, tiny_eval = _unit_roundoff(eval_dtype)
        eff_h_out_dt = h_out_dtype if h_out_dtype is not None else h_sel_1d.dtype
        u_h_out, tiny_h_out = _unit_roundoff(eff_h_out_dt)
        max_h_out = _dtype_max_finite(eff_h_out_dt)

        if self.target_mode == "model":
            if _snap_dtypes is not None:
                w_in_dt, w_out_dt, w_hd_dt = _snap_dtypes
            elif (
                len(self._raw_snapshots) >= 5
                and self._raw_snapshots[0] is not None
                and self._raw_snapshots[2] is not None
                and self._raw_snapshots[4] is not None
            ):
                w_in_dt = self._raw_snapshots[0].dtype
                w_out_dt = self._raw_snapshots[2].dtype
                w_hd_dt = self._raw_snapshots[4].dtype
            else:
                w_in_dt = self.semantic_head.fusion_in.weight.dtype
                w_out_dt = self.semantic_head.fusion_out.weight.dtype
                w_hd_dt = self.lm_head.weight.dtype
            u_out_w, tiny_out_w = _unit_roundoff(w_out_dt)
            u_hd_w, tiny_hd_w = _unit_roundoff(w_hd_dt)
            max_out = _dtype_max_finite(w_out_dt)
            max_hd = _dtype_max_finite(w_hd_dt)
            u_f32, tiny_f32 = _unit_roundoff(torch.float32)
            max_f32 = _dtype_max_finite(torch.float32)
            u_out = max(u_f32, u_out_w, u_eval)
            u_hd = max(u_hd_w, u_eval)
            u_res = max(u_f32, u_eval, u_h_out)
            # R4-B8B FIX + Adv C: Include conservative FP32 min-normal floor (`tiny_f32 = 2^-126`) for `delta_h_raw.float()`
            # and `h_in.float() + delta_h` regardless of `w_out_dt` / `eval_dtype`!
            tiny_out = max(tiny_f32, tiny_out_w, tiny_eval)
            tiny_hd = max(tiny_hd_w, tiny_eval)
            tiny_res = max(tiny_f32, tiny_out, tiny_h_out)
        else:
            w_in_dt = w_out_dt = w_hd_dt = eval_dtype
            u_out_w = u_hd_w = u_eval
            u_out = u_hd = u_res = u_eval
            tiny_out_w = tiny_hd_w = tiny_eval
            tiny_out = tiny_hd = tiny_res = tiny_eval
            max_out = max_hd = max_f32 = _dtype_max_finite(eval_dtype)

        h64 = h_sel_1d.detach().to(device=dev, dtype=torch.float64)
        r64 = r_approx_1d.detach().to(device=dev, dtype=torch.float64).reshape(-1)

        # 2. Activation evaluation roundoff (using `l_slope` certified over expanded `rho_total = rho + pre_err`!)
        if pre_act_1d is not None:
            a_t = pre_act_1d.detach().to(device=dev, dtype=torch.float64)
        else:
            a_t = F.linear(h64, self.w_in_h_fp64, self.b_in_fp64) + F.linear(r64, self.w_in_r_fp64, None)
        mid_mag = self.act_fn(a_t).abs() + _safe_mul_nonneg_tensors(l_slope, rho_total)
        mid_err = _safe_mul_nonneg_tensors(l_slope, pre_err) + (4.0 * u_in_op) * mid_mag + tiny_in
        if self.activation == "gelu":
            # Enclose GELU `1 + erf(x/sqrt(2))` CDF cancellation error scaling with |a| (R4-B2!)
            mid_err = mid_err + (16.0 * u_in_op) * (a_t.abs() + rho_total)
        # R5-B4 + R6-B4 FIX: Track execution-domain validity for ALL targets (incl. 'fp64'!) so zero
        # `fusion_out` (`0 * inf = 0`) can NEVER erase a possible dense-path overflow!
        domain_valid = bool(pre_domain_valid) and bool(torch.isfinite(pre_err).all().item())
        mid_ub = mid_mag + mid_err
        mid_over = (mid_ub > max_in) | (~torch.isfinite(mid_ub))
        if bool(mid_over.any().item()):
            domain_valid = False
            mid_err = torch.where(mid_over, torch.full_like(mid_err, float("inf")), mid_err)
        if self.target_mode == "model" and w_out_dt != w_in_dt:
            act_cast_err = u_out_w * (mid_mag + mid_err) + tiny_out_w
            if bool(((mid_mag + mid_err) > max_out).any().item()):
                domain_valid = False
                act_cast_err = torch.where((mid_mag + mid_err) > max_out, torch.full_like(act_cast_err, float("inf")), act_cast_err)
            mid_err = mid_err + act_cast_err
        if not bool(torch.isfinite(mid_err).all().item()):
            domain_valid = False

        # 3. fusion_out matmul roundoff + cast to float32
        w_out_abs = self.w_out_fp64.abs()
        b_out_abs = torch.zeros(self.rail_dim, device=dev, dtype=torch.float64) if self.b_out_fp64 is None else self.b_out_fp64.abs()
        dh_mag = _safe_matvec_nonneg(w_out_abs, mid_mag + mid_err) + b_out_abs
        dh_err = _gamma(self.fus_hid + 8, u_out) * dh_mag + _safe_matvec_nonneg(w_out_abs, mid_err) + tiny_out
        dh_ub = dh_mag + dh_err
        dh_lim = min(max_out, max_f32) if self.target_mode == "model" else max_out
        dh_over = (dh_ub > dh_lim) | (~torch.isfinite(dh_ub))
        if bool(dh_over.any().item()):
            domain_valid = False
            dh_err = torch.where(dh_over, torch.full_like(dh_err, float("inf")), dh_err)
        if not bool(torch.isfinite(dh_err).all().item()):
            domain_valid = False

        # 4. Residual addition `h + delta_h` + narrowing cast to `h_out_dtype` -> `lm_head.weight.dtype`
        hf_mag = h_abs + dh_mag + (float("inf") if math.isinf(eps_h_fused) else eps_h_fused)
        hf_err = dh_err + h_to_f32_err + (2.0 * u_res) * hf_mag + tiny_res
        hf_ub = hf_mag + hf_err
        hf_lim = min(max_h_out, max_f32) if self.target_mode == "model" else max_h_out
        hf_over = (hf_ub > hf_lim) | (~torch.isfinite(hf_ub))
        if bool(hf_over.any().item()):
            domain_valid = False
            hf_err = torch.where(hf_over, torch.full_like(hf_err, float("inf")), hf_err)
        if self.target_mode == "model" and w_hd_dt != eff_h_out_dt:
            hd_in_cast_err = u_hd_w * (hf_mag + hf_err) + tiny_hd_w
            if bool(((hf_mag + hf_err) > max_hd).any().item()):
                domain_valid = False
                hd_in_cast_err = torch.where((hf_mag + hf_err) > max_hd, torch.full_like(hd_in_cast_err, float("inf")), hd_in_cast_err)
            hf_err = hf_err + hd_in_cast_err
        if not bool(torch.isfinite(hf_err).all().item()):
            domain_valid = False

        # 5. LM head matmul + optional scatter_add lexical bonus roundoff
        w_hd_abs = self.w_head_fp64.abs()
        b_hd_abs = torch.zeros(self.vocab, device=dev, dtype=torch.float64) if self.head_bias_fp64 is None else self.head_bias_fp64.abs()
        z_mag = _safe_matvec_nonneg(w_hd_abs, hf_mag) + b_hd_abs
        z_err = _gamma(self.rail_dim + 8, u_hd) * z_mag + _safe_matvec_nonneg(w_hd_abs, hf_err) + tiny_hd
        z_ub = z_mag + z_err
        z_over = (z_ub > max_hd) | (~torch.isfinite(z_ub))
        if bool(z_over.any().item()):
            domain_valid = False
            z_err = torch.where(z_over, torch.full_like(z_err, float("inf")), z_err)
        if not domain_valid:
            return torch.full((self.vocab,), float("inf"), device=dev, dtype=torch.float64)
        if lexical_bonus_1d is not None:
            lb_abs = lexical_bonus_1d.detach().to(device=dev, dtype=torch.float64).abs()
            z_lb_ub = z_mag + z_err + lb_abs
            if bool(((z_lb_ub > max_hd) | (~torch.isfinite(z_lb_ub))).any().item()):
                return torch.full((self.vocab,), float("inf"), device=dev, dtype=torch.float64)
            z_err = z_err + _gamma(8, u_hd) * (z_a.abs() + lb_abs) + tiny_hd
        else:
            z_err = z_err + (4.0 * u_hd) * z_a.abs()
        return z_err * (1.0 + self.outward_eps)

    def _bound_pulled_back_rows(
        self,
        u_rows: torch.Tensor,            # [M, d_hid]
        u_rows_err: torch.Tensor,        # [M, d_hid] Higham |fl(W@W_out) - W@W_out| enclosure (B4!)
        w_norms: torch.Tensor,           # [M]
        eps_r_l2: float,
        eps_heads: list[float] | None,
        eps_pre: float,
        eps_h_fused: float,
        log_eps_h_fused: float,
        rho: torch.Tensor,               # [d_hid]
        m_slope: torch.Tensor | None,    # [d_hid] or None
        rad_slope: torch.Tensor | None,  # [d_hid] or None
        l_slope: torch.Tensor,           # [d_hid]
    ) -> torch.Tensor:
        """Return elementwise minimum of all 4 Higham-enclosed, underflow-safe perturbation upper bounds (B4 + Part6-B3 + R3-B10!)."""
        pad = 1.0 + self.outward_eps + _gamma(self.fus_hid + 8, _EPS64)
        b_global = _scale_norms_by_log_factor(w_norms, log_eps_h_fused)

        if (not bool(torch.isfinite(u_rows).all().item())) or (not bool(torch.isfinite(u_rows_err).all().item())):
            return b_global

        # Include Higham matmul rounding error `u_rows_err` into |u| so catastrophic cancellation NEVER underbounds!
        abs_u_ub = u_rows.abs() + u_rows_err

        # Bound 1: Pulled-back L1 interval bound `sum_j (|u_j| + u_err_j) * L_j * rho_j` (underflow-guarded; R2-B4!)
        lr_vec = _safe_mul_nonneg_tensors(l_slope, rho)
        if _matprod_log_safe(abs_u_ub, lr_vec):
            b_l1 = _safe_matvec_nonneg(abs_u_ub, lr_vec) * pad
        else:
            b_l1 = b_global

        # Bound 2: Pulled-back L2 bound `||(|u| + u_err) * L||_2 * eps_pre` (underflow-guarded; Part6-B3 + R2-B4 + R4-B9!)
        if _matprod_log_safe(abs_u_ub, l_slope):
            ul_norms = _safe_vec_norm_fp64(abs_u_ub * l_slope.unsqueeze(0), dim=-1, upper=True) * pad
            b_l2 = _tensor_mul_nonneg_scalar(ul_norms, eps_pre)
        else:
            b_l2 = b_global

        best = torch.minimum(b_global, torch.minimum(b_l1, b_l2))

        # Bound 3: Centered-slope + residual pullback WITH Higham matmul enclosure & underflow guard (R2-B4 + R4-B9!)
        if m_slope is not None and rad_slope is not None and _matprod_log_safe(abs_u_ub, m_slope.abs()):
            um = u_rows * m_slope.unsqueeze(0)
            w_in_r_abs = self.w_in_r_fp64.abs()
            if _matprod_log_safe(um.abs(), w_in_r_abs) and _matprod_log_safe(u_rows_err * m_slope.abs().unsqueeze(0), w_in_r_abs):
                g_mat = um @ self.w_in_r_fp64  # [M, K_read * d_mem]
                g_fl_err = _gamma(self.fus_hid + 4, _EPS64) * (um.abs() @ w_in_r_abs)
                g_u_err = (u_rows_err * m_slope.abs().unsqueeze(0)) @ w_in_r_abs
                g_tot_err_mat = g_fl_err + g_u_err

                if bool(torch.isfinite(g_mat).all().item()) and bool(torch.isfinite(g_tot_err_mat).all().item()):
                    g_norms = (
                        _safe_vec_norm_fp64(g_mat, dim=-1, upper=True)
                        + _safe_vec_norm_fp64(g_tot_err_mat, dim=-1, upper=True)
                    ) * pad
                    lin_term = _tensor_mul_nonneg_scalar(g_norms, eps_r_l2)
                    if eps_heads is not None:
                        lin_block = torch.zeros_like(lin_term)
                        for hi, eh in enumerate(eps_heads):
                            sl = slice(hi * self.d_mem, (hi + 1) * self.d_mem)
                            gh = (
                                _safe_vec_norm_fp64(g_mat[:, sl], dim=-1, upper=True)
                                + _safe_vec_norm_fp64(g_tot_err_mat[:, sl], dim=-1, upper=True)
                            ) * pad
                            lin_block = lin_block + _tensor_mul_nonneg_scalar(gh, eh)
                        lin_term = torch.minimum(lin_term, lin_block)

                    rr_vec = _safe_mul_nonneg_tensors(rad_slope, rho)
                    if _matprod_log_safe(abs_u_ub, rr_vec):
                        res_l1 = _safe_matvec_nonneg(abs_u_ub, rr_vec) * pad
                    else:
                        res_l1 = b_global
                    if _matprod_log_safe(abs_u_ub, rad_slope):
                        ur_norms = _safe_vec_norm_fp64(abs_u_ub * rad_slope.unsqueeze(0), dim=-1, upper=True) * pad
                        res_l2 = _tensor_mul_nonneg_scalar(ur_norms, eps_pre)
                    else:
                        res_l2 = b_global
                    b_centered = lin_term + torch.minimum(res_l1, res_l2)
                    best = torch.minimum(best, b_centered)

        return best

    def _get_u_head_and_err(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.u_head_fp64 is not None and self.u_head_err_fp64 is not None:
            return self.u_head_fp64, self.u_head_err_fp64
        u = self.w_head_fp64 @ self.w_out_fp64
        u_err = _gamma(self.rail_dim + 4, _EPS64) * (self.w_head_fp64.abs() @ self.w_out_fp64.abs())
        return u, u_err

    @torch.no_grad()
    def _certify_single_1d(
        self,
        z_approx_1d: torch.Tensor,
        eps_r_l2: float,
        eps_heads: list[float] | None,
        eps_pre: float,
        eps_h_fused: float,
        log_eps_h_fused: float,
        *,
        z_exact_1d: torch.Tensor | None = None,
        target_idx: int | None = None,
        h_sel_1d: torch.Tensor | None = None,
        r_approx_1d: torch.Tensor | None = None,
        pre_act_1d: torch.Tensor | None = None,
        lexical_bonus_1d: torch.Tensor | None = None,
        eval_dtype: torch.dtype | None = None,
        h_out_dtype: torch.dtype | None = None,
        eval_roundoff_bound_1d: torch.Tensor | None = None,
        assume_exact_real_eval: bool = False,
        use_pullback: bool = True,
        _snap_dtypes: tuple[torch.dtype, torch.dtype, torch.dtype] | None = None,
    ) -> dict[str, Any]:
        dev = self.w_head_fp64.device
        # Determine effective precision to enclose from frozen snapshot dtypes (never live module attributes; R11-1!)
        if eval_dtype is None:
            if self.target_mode == "model":
                if _snap_dtypes is not None:
                    eff_dtype = _snap_dtypes[2]
                elif len(self._raw_snapshots) >= 5 and self._raw_snapshots[4] is not None:
                    eff_dtype = self._raw_snapshots[4].dtype
                else:
                    eff_dtype = self.lm_head.weight.dtype
            else:
                eff_dtype = torch.float64
            if _unit_roundoff(z_approx_1d.dtype)[0] > _unit_roundoff(eff_dtype)[0]:
                eff_dtype = z_approx_1d.dtype
        else:
            eff_dtype = eval_dtype

        z_a = z_approx_1d.detach().to(device=dev, dtype=torch.float64)
        if z_a.ndim != 1 or z_a.size(0) != self.vocab:
            raise ValueError(f"Expected z_approx shape [{self.vocab}], got {tuple(z_a.shape)}")
        if not bool(torch.isfinite(z_a).all().item()):
            raise ValueError("z_approx contains nonfinite values")
        if self.vocab == 0:
            raise ValueError("Cannot certify logits with vocab == 0")

        rho = self._compute_neuron_rho(eps_r_l2, eps_heads)
        has_inputs = (h_sel_1d is not None) and (r_approx_1d is not None)

        # ---- R2-B2 + R2-B3 + R2-B5 + R3-B6 FIX: Compute pre_err FIRST & ALWAYS recompute exact FP64 a_center from (h_sel, r_approx)! ----
        pre_err: torch.Tensor | None = None
        h_abs: torch.Tensor | None = None
        h_to_f32_err: torch.Tensor | None = None
        u_in_op = 0.0
        tiny_in = 0.0
        max_in = float("inf")
        a_center_verified: torch.Tensor | None = None
        pre_domain_valid = True
        if has_inputs:
            assert h_sel_1d is not None and r_approx_1d is not None
            pre_err, _, h_abs, h_to_f32_err, _, u_in_op, tiny_in, max_in, pre_domain_valid = self._compute_pre_act_roundoff(
                rho, eps_r_l2, h_sel_1d=h_sel_1d, r_approx_1d=r_approx_1d, eval_dtype=eff_dtype,
                _snap_dtypes=_snap_dtypes,
            )
            rho_total = rho + pre_err
            numerical_enclosure_verified = bool(pre_domain_valid)
            # R3-B6 CRITICAL FIX: NEVER trust caller-supplied `pre_act_1d` unchecked; always recompute
            # exact FP64 preactivation from `(h_sel, r_approx)` (and reject invalid shape/nonfinite on caller `pre_act`)!
            if pre_act_1d is not None:
                pa_chk = pre_act_1d.detach().to(device=dev, dtype=torch.float64)
                if pa_chk.ndim != 1 or pa_chk.size(0) != self.fus_hid:
                    raise ValueError(f"Expected pre_act shape [{self.fus_hid}], got {tuple(pa_chk.shape)}")
                if not bool(torch.isfinite(pa_chk).all().item()):
                    raise ValueError("pre_act contains nonfinite values")
            h64_c = h_sel_1d.detach().to(device=dev, dtype=torch.float64)
            r64_c = r_approx_1d.detach().to(device=dev, dtype=torch.float64).reshape(-1)
            a_center_verified = F.linear(h64_c, self.w_in_h_fp64, self.b_in_fp64) + F.linear(r64_c, self.w_in_r_fp64, None)
            if not bool(torch.isfinite(a_center_verified).all().item()):
                a_center_verified = None
                numerical_enclosure_verified = False
        elif assume_exact_real_eval:
            rho_total = rho
            numerical_enclosure_verified = True
        elif eval_roundoff_bound_1d is not None:
            rho_total = rho
            numerical_enclosure_verified = True
        else:
            # Fail closed when (h_sel, r_approx) are omitted without explicit eval_roundoff_bound or assume_exact_real_eval (R2-B5!)
            rho_total = torch.full_like(rho, float("inf"))
            numerical_enclosure_verified = False

        # Only enable local activation intervals when `a_center_verified` was recomputed from `(h_sel, r_approx)` (fixes R3-B6!)
        has_local_pre = (a_center_verified is not None) and (pre_act_1d is not None or use_pullback) and numerical_enclosure_verified
        if has_local_pre:
            assert a_center_verified is not None
            # R2-B3 CRITICAL FIX: evaluate local activation slopes over EXPANDED `rho_total = rho + pre_err`!
            _, _, m_slope, rad_slope, l_slope = activation_interval_slopes_fp64(
                a_center_verified, rho_total, self.activation, outward_eps=self.outward_eps
            )
        else:
            m_slope = None
            rad_slope = None
            l_slope = torch.full((self.fus_hid,), self.act_lip, device=dev, dtype=torch.float64)

        # R3-B10-B FIX: Preserve `total_eval_err` directly (NEVER halve subnormal `eval_roundoff_bound`!)
        if has_inputs:
            assert h_sel_1d is not None and r_approx_1d is not None and pre_err is not None and h_abs is not None and h_to_f32_err is not None
            z_eval_err = self._compute_forward_eval_roundoff(
                z_a, eps_h_fused, rho_total, pre_err, h_abs, h_to_f32_err, l_slope, u_in_op, tiny_in, max_in,
                pre_domain_valid=pre_domain_valid,
                h_sel_1d=h_sel_1d, r_approx_1d=r_approx_1d, pre_act_1d=a_center_verified,
                lexical_bonus_1d=lexical_bonus_1d, eval_dtype=eff_dtype,
                h_out_dtype=h_out_dtype,
                _snap_dtypes=_snap_dtypes,
            )
            total_eval_err = 2.0 * z_eval_err
            if not bool(torch.isfinite(total_eval_err).all().item()):
                numerical_enclosure_verified = False
        elif assume_exact_real_eval:
            total_eval_err = torch.zeros(self.vocab, device=dev, dtype=torch.float64)
        elif eval_roundoff_bound_1d is not None:
            total_eval_err = eval_roundoff_bound_1d.detach().to(device=dev, dtype=torch.float64)
        else:
            total_eval_err = torch.full((self.vocab,), float("inf"), device=dev, dtype=torch.float64)

        max_2eval = float(total_eval_err.max().item())

        # ---- Global bounds via factorized log-scale (immune to `eps_h_fused` underflow before `R_head`; fixes R3-B10-A!) ----
        if self.R_head == 0.0 or log_eps_h_fused == -math.inf:
            r_head_eps_h = 0.0
        elif math.isinf(self.R_head) or math.isinf(log_eps_h_fused):
            r_head_eps_h = float("inf")
        else:
            log_rh = math.log(self.R_head) + log_eps_h_fused
            log_rh_up = log_rh + 8.0 * _EPS64 * (abs(log_rh) + 1.0)
            if log_rh_up > 709.0:
                r_head_eps_h = float("inf")
            elif log_rh_up < -745.0:
                r_head_eps_h = math.nextafter(0.0, 1.0)
            else:
                r_head_eps_h = _up(math.exp(log_rh_up) * (1.0 + 8.0 * _EPS64))

        eps_logit_linf_global = _up(r_head_eps_h + max_2eval)
        eps_ce_global = _mul_nonneg_safe(2.0, eps_logit_linf_global)
        eps_tv_global = (
            2.0
            if math.isinf(eps_logit_linf_global)
            else min(2.0, 2.0 * math.expm1(min(2.0 * eps_logit_linf_global, 50.0)))
        )

        # ---- ATG Pulled-Back + Local Activation Interval Slope Bounds (Higham-enclosed + R2-B4/R3-B10/R5-B6 underflow-safe!) ----
        can_pullback = bool(
            use_pullback
            and self.sigma_fusion_out > 0.0
            and self._u_head_safe
            and numerical_enclosure_verified
            and (eps_r_l2 == 0.0 or eps_r_l2 >= 1e-290)
            and (eps_pre == 0.0 or eps_pre >= 1e-290)
            and (log_eps_h_fused == -math.inf or (-600.0 <= log_eps_h_fused <= 600.0))
        )
        if can_pullback:
            u_head, u_head_err = self._get_u_head_and_err()
            token_pert = self._bound_pulled_back_rows(
                u_head, u_head_err, self.w_head_row_norms, eps_r_l2, eps_heads, eps_pre, eps_h_fused,
                log_eps_h_fused, rho, m_slope, rad_slope, l_slope,
            )
            token_total = token_pert + total_eval_err
            eps_logit_linf = min(eps_logit_linf_global, _up(float(token_total.max().item())))
        else:
            eps_logit_linf = eps_logit_linf_global

        eps_ce = _mul_nonneg_safe(2.0, eps_logit_linf)
        if math.isinf(eps_logit_linf):
            eps_tv = 2.0
            eps_l1_sharp = 2.0
        else:
            eps_tv = min(2.0, 2.0 * math.expm1(min(2.0 * eps_logit_linf, 50.0)))
            eps_l1_sharp = _up(2.0 * math.tanh(0.5 * eps_logit_linf))

        top1_idx = int(torch.argmax(z_a).item())
        other_mask: torch.Tensor | None = None
        pair_pen_global: torch.Tensor | None = None
        pair_pen_tight: torch.Tensor | None = None
        if self.vocab == 1:
            top1_margin = float("inf")
            top1_cert_coarse = bool(numerical_enclosure_verified)
            min_certified_gap_global = float("inf") if numerical_enclosure_verified else -float("inf")
            top1_cert_pairwise_global = bool(numerical_enclosure_verified)
            min_certified_gap = float("inf") if numerical_enclosure_verified else -float("inf")
            top1_cert_exact = bool(numerical_enclosure_verified)
            worst_comp_idx = -1
        else:
            other_mask = torch.ones(self.vocab, device=dev, dtype=torch.bool)
            other_mask[top1_idx] = False
            diffs = z_a[top1_idx] - z_a[other_mask]  # [V - 1], >= 0
            # Include FP64 subtraction rounding on `z_a[top1] - z_a[v]`!
            diff_round_err = _EPS64 * (z_a[top1_idx].abs() + z_a[other_mask].abs())
            pair_eval_err = (total_eval_err[top1_idx] + total_eval_err[other_mask]) + diff_round_err

            top1_margin = float(diffs.min().item())
            top1_cert_coarse = bool(
                numerical_enclosure_verified and (top1_margin > _mul_nonneg_safe(2.0, eps_logit_linf_global))
            )

            # Global pairwise gap with Higham pair evaluation rounding, outward subnormal norms & factorized log-scale (Part6-B3 + R3-B10 + R4-B9!)
            w_diff = self.w_head_fp64[top1_idx].unsqueeze(0) - self.w_head_fp64[other_mask]
            hd_pad = 1.0 + self.outward_eps + _gamma(self.rail_dim + 4, _EPS64)
            pair_norms = _safe_vec_norm_fp64(w_diff, dim=-1, upper=True) * hd_pad
            pair_pen_global = _scale_norms_by_log_factor(pair_norms, log_eps_h_fused) + pair_eval_err
            gaps_global = diffs - pair_pen_global
            min_certified_gap_global = float(gaps_global.min().item())
            top1_cert_pairwise_global = bool(numerical_enclosure_verified and (min_certified_gap_global > 0.0))

            # ATG Pulled-back + local-interval pairwise gap with Higham `U_diff` matmul error enclosure!
            if can_pullback:
                u_head, u_head_err = self._get_u_head_and_err()
                u_diff = u_head[top1_idx].unsqueeze(0) - u_head[other_mask]
                # Higham error on `u_head[top1] - u_head[v]`: sum of both row matmul errors + subtraction roundoff
                u_diff_err = (
                    u_head_err[top1_idx].unsqueeze(0)
                    + u_head_err[other_mask]
                    + _EPS64 * (u_head[top1_idx].abs().unsqueeze(0) + u_head[other_mask].abs())
                )
                pair_pen_tight = self._bound_pulled_back_rows(
                    u_diff, u_diff_err, pair_norms, eps_r_l2, eps_heads, eps_pre, eps_h_fused,
                    log_eps_h_fused, rho, m_slope, rad_slope, l_slope,
                ) + pair_eval_err
                pair_pen_tight = torch.minimum(pair_pen_tight, pair_pen_global)
            else:
                pair_pen_tight = pair_pen_global

            gaps_tight = diffs - pair_pen_tight
            min_pos = int(torch.argmin(gaps_tight).item())
            min_certified_gap = float(gaps_tight[min_pos].item())
            other_indices = torch.arange(self.vocab, device=dev)[other_mask]
            worst_comp_idx = int(other_indices[min_pos].item())
            top1_cert_exact = bool(numerical_enclosure_verified and (min_certified_gap > 0.0))

        tight_ratio = (
            eps_logit_linf / eps_logit_linf_global
            if (eps_logit_linf_global > 0.0 and math.isfinite(eps_logit_linf_global))
            else (1.0 if eps_logit_linf == eps_logit_linf_global else 0.0)
        )

        out: dict[str, Any] = {
            "target_mode": self.target_mode,
            "eval_dtype": str(eff_dtype),
            "numerical_enclosure_verified": numerical_enclosure_verified,
            "eps_r": eps_r_l2,
            "eps_h_fused": eps_h_fused,
            "eps_eval_roundoff_max": max_2eval,
            "eps_logit_linf": eps_logit_linf,
            "eps_logit_linf_global": eps_logit_linf_global,
            "eps_ce": eps_ce,
            "eps_ce_global": eps_ce_global,
            "eps_tv": eps_tv,
            "eps_tv_global": eps_tv_global,
            "eps_l1_sharp": eps_l1_sharp,
            "used_local_interval": has_local_pre,
            "used_pullback": can_pullback,
            "tight_vs_global_linf_ratio": tight_ratio,
            "L_fus": self.L_fus,
            "R_head": self.R_head,
            "top1_idx": top1_idx,
            "top1_margin": top1_margin,
            "top1_cert_coarse": top1_cert_coarse,
            "min_certified_gap_global": min_certified_gap_global,
            "top1_cert_pairwise_global": top1_cert_pairwise_global,
            "min_certified_gap": min_certified_gap,
            "worst_competitor_idx": worst_comp_idx,
            "top1_cert_exact": top1_cert_exact,
        }

        if z_exact_1d is not None:
            z_e = z_exact_1d.detach().to(device=dev, dtype=torch.float64)
            if z_e.shape != z_a.shape:
                raise ValueError(f"z_exact shape {tuple(z_e.shape)} != z_approx shape {tuple(z_a.shape)}")
            if not bool(torch.isfinite(z_e).all().item()):
                raise ValueError("z_exact contains nonfinite values")

            actual_linf = float((z_a - z_e).abs().max().item())
            log_p_a = F.log_softmax(z_a, dim=-1)
            log_p_e = F.log_softmax(z_e, dim=-1)
            ce_diffs = (log_p_a - log_p_e).abs()
            actual_max_ce_err = float(ce_diffs.max().item())
            if target_idx is not None:
                t_i = int(target_idx)
                if t_i < 0 or t_i >= self.vocab:
                    raise ValueError(f"target_idx {t_i} out of bounds for vocab {self.vocab}")
                actual_ce_err = float(ce_diffs[t_i].item())
            else:
                actual_ce_err = actual_max_ce_err

            p_a = log_p_a.exp()
            p_e = log_p_e.exp()
            actual_tv = float((p_a - p_e).abs().sum().item())
            actual_tv_half = 0.5 * actual_tv
            exact_top1_idx = int(torch.argmax(z_e).item())
            top1_matches_exact = bool(top1_idx == exact_top1_idx)

            # R3-B12 CRITICAL FIX: Verify STRICT unique winner `(z_e[top1] > z_e[other]).all()` (matching Lean `output_logit_top1_preserved`)
            # AND verify actual pairwise perturbations against BOTH `pair_pen_tight` and `pair_pen_global`!
            if self.vocab == 1 or other_mask is None or pair_pen_global is None or pair_pen_tight is None:
                strict_top1_preserved = True
                pairwise_pen_valid = True
            else:
                strict_top1_preserved = bool((z_e[top1_idx] > z_e[other_mask]).all().item())
                actual_pair_pert = ((z_a[top1_idx] - z_a[other_mask]) - (z_e[top1_idx] - z_e[other_mask])).abs()
                pairwise_pen_valid = bool(
                    (actual_pair_pert <= pair_pen_tight).all().item()
                    and (actual_pair_pert <= pair_pen_global).all().item()
                )

            linf_valid = bool(actual_linf <= eps_logit_linf and eps_logit_linf <= eps_logit_linf_global)
            ce_valid = bool(actual_ce_err <= eps_ce and actual_max_ce_err <= eps_ce)
            tv_valid = bool(actual_tv <= eps_tv)
            l1_sharp_valid = bool(actual_tv <= eps_l1_sharp)
            top1_cert_coarse_sound = bool((not top1_cert_coarse) or strict_top1_preserved)
            top1_cert_pairwise_global_sound = bool((not top1_cert_pairwise_global) or strict_top1_preserved)
            top1_cert_exact_sound = bool((not top1_cert_exact) or strict_top1_preserved)
            all_valid = bool(
                linf_valid
                and ce_valid
                and tv_valid
                and l1_sharp_valid
                and pairwise_pen_valid
                and top1_cert_coarse_sound
                and top1_cert_pairwise_global_sound
                and top1_cert_exact_sound
            )

            # B3 FIX: If optional oracle verification detects ANY contradiction, invalidate cert flags!
            if not all_valid:
                out["top1_cert_exact"] = False
                out["top1_cert_coarse"] = False
                out["top1_cert_pairwise_global"] = False

            out.update({
                "exact_top1_idx": exact_top1_idx,
                "actual_linf": actual_linf,
                "actual_ce_err": actual_ce_err,
                "actual_max_ce_err": actual_max_ce_err,
                "actual_tv": actual_tv,
                "actual_tv_half": actual_tv_half,
                "top1_matches_exact": top1_matches_exact,
                "strict_top1_preserved": strict_top1_preserved,
                "pairwise_pen_valid": pairwise_pen_valid,
                "linf_valid": linf_valid,
                "ce_valid": ce_valid,
                "tv_valid": tv_valid,
                "l1_sharp_valid": l1_sharp_valid,
                "top1_cert_coarse_sound": top1_cert_coarse_sound,
                "top1_cert_pairwise_global_sound": top1_cert_pairwise_global_sound,
                "top1_cert_exact_sound": top1_cert_exact_sound,
                "all_certs_valid": all_valid,
            })

        return out

    @staticmethod
    def paged_cert_to_query_major(cert_bkq: torch.Tensor) -> torch.Tensor:
        """Convert built-in paged head-major `[B, K_read, Q]` cert tensor to query-major `[B, Q, K_read]` (R8 Adv A1!)."""
        if cert_bkq.ndim != 3:
            raise ValueError(f"Expected 3D [B, K_read, Q] paged cert tensor, got shape {tuple(cert_bkq.shape)}")
        return cert_bkq.transpose(1, 2).contiguous()

    @torch.no_grad()
    def certify_logits(
        self,
        z_approx: torch.Tensor,
        eps_r: float | Sequence[float] | torch.Tensor,
        *,
        z_exact: torch.Tensor | None = None,
        target_idx: int | torch.Tensor | None = None,
        h_sel: torch.Tensor | None = None,
        r_approx: torch.Tensor | None = None,
        pre_act: torch.Tensor | None = None,
        lexical_bonus: torch.Tensor | None = None,
        eval_dtype: torch.dtype | None = None,
        h_out_dtype: torch.dtype | None = None,
        eval_roundoff_bound: float | torch.Tensor | None = None,
        assume_exact_real_eval: bool = False,
        eps_layout: str = "auto",
        use_pullback: bool = True,
    ) -> dict[str, Any]:
        """Compute exact Higham-enclosed FP64/model-dtype logit L_inf, CE, softmax L1/TV, and Top-1 certs.

        - Requires `(h_sel, r_approx)` (or explicit `eval_roundoff_bound` / `assume_exact_real_eval=True`)
          to verify finite-precision forward-evaluation roundoff; otherwise fails closed (`eps_logit_linf=inf`,
          `top1_cert_exact=False`, `numerical_enclosure_verified=False`; fixes R2-B5!).
        - For batched `z_approx [..., V]` where leading shape equals `(K_read,)`, pass
          `eps_layout="per_item"` or `eps_layout="per_head"` to disambiguate 1D `eps_r` (list or tensor)
          of length `K_read` (fixes A3 + R2-B13!).
        - Pass `eps_layout="bkq"` (or `OutputLogitCertifier.paged_cert_to_query_major(...)`) when
          supplying head-major `[B, K_read, Q]` paged certificates for `[B, Q, V]` logits (R8 Adv A1!).
        """
        with self._cache_lock:
            return self._certify_logits_unlocked(
                z_approx,
                eps_r,
                z_exact=z_exact,
                target_idx=target_idx,
                h_sel=h_sel,
                r_approx=r_approx,
                pre_act=pre_act,
                lexical_bonus=lexical_bonus,
                eval_dtype=eval_dtype,
                h_out_dtype=h_out_dtype,
                eval_roundoff_bound=eval_roundoff_bound,
                assume_exact_real_eval=assume_exact_real_eval,
                eps_layout=eps_layout,
                use_pullback=use_pullback,
            )

    def _certify_logits_unlocked(
        self,
        z_approx: torch.Tensor,
        eps_r: float | Sequence[float] | torch.Tensor,
        *,
        z_exact: torch.Tensor | None = None,
        target_idx: int | torch.Tensor | None = None,
        h_sel: torch.Tensor | None = None,
        r_approx: torch.Tensor | None = None,
        pre_act: torch.Tensor | None = None,
        lexical_bonus: torch.Tensor | None = None,
        eval_dtype: torch.dtype | None = None,
        h_out_dtype: torch.dtype | None = None,
        eval_roundoff_bound: float | torch.Tensor | None = None,
        assume_exact_real_eval: bool = False,
        eps_layout: str = "auto",
        use_pullback: bool = True,
        _skip_refresh: bool = False,
        _snap_dtypes: tuple[torch.dtype, torch.dtype, torch.dtype] | None = None,
    ) -> dict[str, Any]:
        if not _skip_refresh:
            self._ensure_fresh()
        dev = self.w_head_fp64.device
        assume_exact_real_eval = _require_bool(assume_exact_real_eval, "assume_exact_real_eval")
        use_pullback = _require_bool(use_pullback, "use_pullback")
        if eps_layout not in ("auto", "per_item", "per_head", "shared", "bkq"):
            raise ValueError(
                f"eps_layout must be 'auto', 'per_item', 'per_head', 'shared', or 'bkq', got {eps_layout!r}"
            )

        # Validate optional explicit eval_roundoff_bound
        erb_t: torch.Tensor | None = None
        if eval_roundoff_bound is not None:
            if isinstance(eval_roundoff_bound, torch.Tensor):
                if eval_roundoff_bound.dtype == torch.bool:
                    raise ValueError("eval_roundoff_bound tensor cannot have bool dtype")
                erb_64 = eval_roundoff_bound.detach().to(device=dev, dtype=torch.float64)
                if (not bool(torch.isfinite(erb_64).all().item())) or bool((erb_64 < 0.0).any().item()):
                    raise ValueError("eval_roundoff_bound must be finite and nonnegative")
                if erb_64.ndim == 0:
                    erb_t = torch.full(z_approx.shape, float(erb_64.item()), device=dev, dtype=torch.float64)
                elif erb_64.shape == z_approx.shape:
                    erb_t = erb_64
                elif erb_64.shape == z_approx.shape[:-1]:
                    erb_t = erb_64.unsqueeze(-1).expand_as(z_approx).contiguous()
                else:
                    raise ValueError(f"eval_roundoff_bound shape {tuple(erb_64.shape)} incompatible with z_approx {tuple(z_approx.shape)}")
            else:
                ev_b = _validate_nonneg_float(eval_roundoff_bound, "eval_roundoff_bound")
                erb_t = torch.full(z_approx.shape, ev_b, device=dev, dtype=torch.float64)

        if (h_sel is not None) != (r_approx is not None):
            raise ValueError("Provide both h_sel and r_approx together (or omit both)")

        if z_approx.ndim == 1:
            eps_r_l2, eps_heads, eps_pre, eps_h_fused, log_eps_h_fused = self._parse_eps_r(eps_r)
            if isinstance(target_idx, bool) or (isinstance(target_idx, torch.Tensor) and target_idx.dtype == torch.bool):
                raise ValueError("target_idx cannot be bool")
            t_scalar = int(target_idx.item()) if isinstance(target_idx, torch.Tensor) else target_idx
            return self._certify_single_1d(
                z_approx, eps_r_l2, eps_heads, eps_pre, eps_h_fused, log_eps_h_fused,
                z_exact_1d=z_exact, target_idx=t_scalar,
                h_sel_1d=h_sel, r_approx_1d=r_approx, pre_act_1d=pre_act,
                lexical_bonus_1d=lexical_bonus, eval_dtype=eval_dtype,
                h_out_dtype=h_out_dtype,
                eval_roundoff_bound_1d=erb_t,
                assume_exact_real_eval=assume_exact_real_eval,
                use_pullback=use_pullback,
                _snap_dtypes=_snap_dtypes,
            )

        if z_approx.ndim < 1 or z_approx.size(-1) != self.vocab:
            raise ValueError(f"Expected z_approx last dim {self.vocab}, got shape {tuple(z_approx.shape)}")
        lead = z_approx.shape[:-1]
        flat_a = z_approx.reshape(-1, self.vocab)
        n_rows = flat_a.size(0)
        flat_e = None
        if z_exact is not None:
            if z_exact.shape != z_approx.shape:
                raise ValueError(f"z_exact shape {tuple(z_exact.shape)} != z_approx shape {tuple(z_approx.shape)}")
            flat_e = z_exact.reshape(-1, self.vocab)
        flat_pre = None
        if pre_act is not None:
            if pre_act.shape != (*lead, self.fus_hid):
                raise ValueError(f"pre_act shape {tuple(pre_act.shape)} != {(*lead, self.fus_hid)}")
            flat_pre = pre_act.reshape(-1, self.fus_hid)
        flat_h = None if h_sel is None else h_sel.reshape(-1, self.rail_dim)
        flat_r = None if r_approx is None else r_approx.reshape(-1, self.k_reads * self.d_mem)
        flat_lb = None if lexical_bonus is None else lexical_bonus.reshape(-1, self.vocab)
        flat_erb = None if erb_t is None else erb_t.reshape(-1, self.vocab)

        # Normalize Python list/tuple `eps_r` into validated FP64 tensor BEFORE `eps_layout` dispatch (fixes A3 + R2-B13 + R3-B5!)
        eps_r_norm: Any = eps_r
        if isinstance(eps_r, (list, tuple)):
            eps_r_norm = _list_to_validated_fp64_tensor(eps_r, "eps_r", allow_inf=True)
        elif isinstance(eps_r, torch.Tensor):
            if eps_r.dtype == torch.bool:
                raise ValueError("eps_r tensor cannot have bool dtype")
            eps_r_norm = eps_r.detach().double()

        # R3-B5 CRITICAL FIX: Authoritative layout dispatch (NEVER fall through from `per_item` to per-head!)
        per_row_parsed: list[tuple[float, list[float] | None, float, float, float]] = []
        if eps_layout == "per_item":
            if not isinstance(eps_r_norm, torch.Tensor):
                raise ValueError(f"eps_layout='per_item' requires tensor/sequence of shape {lead} or ({n_rows},), got scalar")
            if eps_r_norm.shape == lead or (eps_r_norm.ndim == 1 and eps_r_norm.numel() == n_rows):
                per_row_parsed = [self._parse_eps_r(float(ev)) for ev in eps_r_norm.reshape(-1).tolist()]
            else:
                raise ValueError(
                    f"eps_layout='per_item' requires shape {lead} or 1D length {n_rows}, got shape {tuple(eps_r_norm.shape)}"
                )
        elif eps_layout == "per_head":
            if not isinstance(eps_r_norm, torch.Tensor):
                raise ValueError(f"eps_layout='per_head' requires shape ({self.k_reads},) or {(*lead, self.k_reads)}, got scalar")
            if eps_r_norm.shape == (self.k_reads,):
                parsed = self._parse_eps_r(eps_r_norm)
                per_row_parsed = [parsed] * n_rows
            elif eps_r_norm.shape == (*lead, self.k_reads):
                per_row_parsed = [self._parse_eps_r(row_e) for row_e in eps_r_norm.reshape(-1, self.k_reads)]
            else:
                raise ValueError(
                    f"eps_layout='per_head' requires shape ({self.k_reads},) or {(*lead, self.k_reads)}, got {tuple(eps_r_norm.shape)}"
                )
        elif eps_layout == "bkq":
            if (not isinstance(eps_r_norm, torch.Tensor)) or len(lead) != 2 or eps_r_norm.shape != (lead[0], self.k_reads, lead[1]):
                raise ValueError(
                    f"eps_layout='bkq' requires 2D lead (B, Q) and eps_r shape (B, {self.k_reads}, Q), "
                    f"got lead={lead}, eps_r={tuple(eps_r_norm.shape) if isinstance(eps_r_norm, torch.Tensor) else type(eps_r_norm).__name__}"
                )
            bqk_t = eps_r_norm.transpose(1, 2).contiguous()
            per_row_parsed = [self._parse_eps_r(row_e) for row_e in bqk_t.reshape(-1, self.k_reads)]
        elif eps_layout == "shared":
            if isinstance(eps_r_norm, torch.Tensor) and eps_r_norm.ndim not in (0, 1):
                raise ValueError(f"eps_layout='shared' requires scalar or 1D ({self.k_reads},), got {tuple(eps_r_norm.shape)}")
            parsed = self._parse_eps_r(eps_r_norm)
            per_row_parsed = [parsed] * n_rows
        else:
            # eps_layout == "auto"
            if isinstance(eps_r_norm, torch.Tensor) and eps_r_norm.ndim == 1 and eps_r_norm.numel() == self.k_reads and (lead == (self.k_reads,) or n_rows == self.k_reads):
                raise ValueError(
                    f"Ambiguous eps_r shape {tuple(eps_r_norm.shape)} matching both batch items ({n_rows}) and "
                    f"k_reads={self.k_reads}; pass eps_layout='per_item' or eps_layout='per_head'"
                )
            elif (
                isinstance(eps_r_norm, torch.Tensor)
                and len(lead) == 2
                and lead[1] == self.k_reads
                and self.k_reads >= 2
                and eps_r_norm.shape == (lead[0], lead[1], self.k_reads)
            ):
                # R9 Adv A1 FIX: Reject ambiguous 3D [B, Q, K] vs [B, K, Q] when Q == K >= 2 under eps_layout='auto'!
                raise ValueError(
                    f"Ambiguous 3D eps_r shape {tuple(eps_r_norm.shape)} when Q == k_reads == {self.k_reads} >= 2 "
                    "(could be query-major [B, Q, K] or paged head-major [B, K, Q]); "
                    "pass eps_layout='per_head' (for [B, Q, K]) or eps_layout='bkq' (for [B, K, Q])"
                )
            elif isinstance(eps_r_norm, torch.Tensor) and eps_r_norm.shape == lead:
                per_row_parsed = [self._parse_eps_r(float(ev)) for ev in eps_r_norm.reshape(-1).tolist()]
            elif isinstance(eps_r_norm, torch.Tensor) and eps_r_norm.shape == (*lead, self.k_reads):
                per_row_parsed = [self._parse_eps_r(row_e) for row_e in eps_r_norm.reshape(-1, self.k_reads)]
            else:
                parsed = self._parse_eps_r(eps_r_norm)
                per_row_parsed = [parsed] * n_rows

        flat_t: list[int | None] = [None] * n_rows
        if target_idx is not None:
            if isinstance(target_idx, bool):
                raise ValueError("target_idx cannot be bool")
            if isinstance(target_idx, torch.Tensor):
                if target_idx.dtype == torch.bool:
                    raise ValueError("target_idx tensor cannot have bool dtype")
                if target_idx.shape != lead:
                    raise ValueError(f"target_idx shape {tuple(target_idx.shape)} != lead shape {lead}")
                flat_t = [int(x) for x in target_idx.reshape(-1).tolist()]
            else:
                flat_t = [int(target_idx)] * n_rows

        items = [
            self._certify_single_1d(
                flat_a[i],
                per_row_parsed[i][0],
                per_row_parsed[i][1],
                per_row_parsed[i][2],
                per_row_parsed[i][3],
                per_row_parsed[i][4],
                z_exact_1d=(None if flat_e is None else flat_e[i]),
                target_idx=flat_t[i],
                h_sel_1d=(None if flat_h is None else flat_h[i]),
                r_approx_1d=(None if flat_r is None else flat_r[i]),
                pre_act_1d=(None if flat_pre is None else flat_pre[i]),
                lexical_bonus_1d=(None if flat_lb is None else flat_lb[i]),
                eval_dtype=eval_dtype,
                h_out_dtype=h_out_dtype,
                eval_roundoff_bound_1d=(None if flat_erb is None else flat_erb[i]),
                assume_exact_real_eval=assume_exact_real_eval,
                use_pullback=use_pullback,
                _snap_dtypes=_snap_dtypes,
            )
            for i in range(n_rows)
        ]
        n_den = max(1, n_rows)
        summary: dict[str, Any] = {
            "num_items": n_rows,
            "top1_idx": [it["top1_idx"] for it in items],
            "top1_cert_coarse_rate": sum(int(it["top1_cert_coarse"]) for it in items) / n_den,
            "top1_cert_exact_rate": sum(int(it["top1_cert_exact"]) for it in items) / n_den,
            "max_eps_logit_linf": max((it["eps_logit_linf"] for it in items), default=0.0),
            "per_item": items,
        }
        if flat_e is not None:
            summary["top1_match_rate"] = sum(int(it["top1_matches_exact"]) for it in items) / n_den
            summary["all_certs_valid"] = all(it["all_certs_valid"] for it in items)
        return summary

    def _validate_prebuilt_indices(
        self,
        prebuilt_indices: list[dict[str, Any]],
        *,
        k_v7_3d: torch.Tensor | None,
        v_3d: torch.Tensor | None,
        tile_ids: torch.Tensor | None,
        omega: torch.Tensor | None,
        k_v8: torch.Tensor | None,
        use_first_order: bool,
        low_rank: int | None,
    ) -> None:
        """Verify prebuilt index config, immutable summaries & live-tensor binding (fixes B11 + R2-B10!)."""
        if len(prebuilt_indices) != self.k_reads:
            raise ValueError(f"prebuilt_indices length {len(prebuilt_indices)} != k_reads {self.k_reads}")
        has_live = (k_v7_3d is not None) and (v_3d is not None) and (tile_ids is not None)
        if not has_live:
            # Prebuilt-only mode: forbid conflicting omega or k_v8 arguments (fixes R2-B10!)
            if omega is not None:
                raise ValueError(
                    "Cannot pass omega with prebuilt_indices without live (k_v7, v, tile_ids); "
                    "rebuild the prebuilt index with omega instead"
                )
            if k_v8 is not None:
                raise ValueError(
                    "Cannot pass k_v8 with prebuilt_indices without live (k_v7, v, tile_ids); "
                    "rebuild the prebuilt index with k_v8 instead"
                )
        for hi, idx_h in enumerate(prebuilt_indices):
            is_registered_bound = _verify_bound_index_summaries(idx_h)
            if int(idx_h["dk"]) != self.d_mem or int(idx_h["dv"]) != self.d_mem:
                raise ValueError(
                    f"prebuilt_indices[{hi}] dims ({idx_h['dk']}, {idx_h['dv']}) != d_mem {self.d_mem}"
                )
            if bool(idx_h["use_first_order"]) != bool(use_first_order):
                raise ValueError(
                    f"prebuilt_indices[{hi}] has use_first_order={idx_h['use_first_order']}, "
                    f"caller passed use_first_order={use_first_order}"
                )
            if idx_h["low_rank"] != low_rank:
                raise ValueError(
                    f"prebuilt_indices[{hi}] has low_rank={idx_h['low_rank']}, "
                    f"caller passed low_rank={low_rank}"
                )
            if has_live and bool(idx_h["has_k_v8"]) != (k_v8 is not None):
                raise ValueError(
                    f"prebuilt_indices[{hi}] has_k_v8={idx_h['has_k_v8']} mismatches k_v8 argument"
                )
            # If caller ALSO supplied live memory tensors, verify they match the index (catches B11 + R2-B10 + R4-B6!)
            if has_live:
                assert k_v7_3d is not None and v_3d is not None and tile_ids is not None
                if int(idx_h["p_cnt"]) != int(k_v7_3d.size(0)):
                    raise ValueError(
                        f"prebuilt_indices[{hi}] p_cnt={idx_h['p_cnt']} != live P={k_v7_3d.size(0)}"
                    )
                kv8_h = None if k_v8 is None else (k_v8 if (k_v8.ndim == 2 and self.k_reads == 1) else k_v8[:, hi, :])
                # R4-B6 FIX: Checksum shortcut is ONLY permitted for registered bound indices!
                if is_registered_bound and ("binding_digest" in idx_h):
                    h = _new_tensor_checksum()
                    h.update(_tensor_digest_fp64(k_v7_3d[:, hi, :]))
                    h.update(_tensor_digest_fp64(v_3d[:, hi, :]))
                    # Exact int64 tile_ids checksum (prevents 2^53 == 2^53+1 FP64 collision; fixes R2-B10!)
                    h.update(_tensor_digest_int64(tile_ids.long()))
                    h.update(b"1" if omega is not None else b"0")
                    if omega is not None:
                        h.update(_tensor_digest_fp64(omega))
                    h.update(b"1" if kv8_h is not None else b"0")
                    if kv8_h is not None:
                        h.update(_tensor_digest_fp64(kv8_h))
                    h.update(repr((bool(use_first_order), low_rank)).encode("ascii"))
                    if h.digest() != idx_h["binding_digest"]:
                        raise ValueError(
                            f"prebuilt_indices[{hi}] binding_digest mismatch: index is stale vs live memory tensors"
                        )
                else:
                    # Unbound raw Adaptive3TierVisualMemory index: ALWAYS verify fine_k, fine_v, fine_w, AND kv8 directly!
                    tids_l = tile_ids.detach().long()
                    matched_count = 0
                    seen_tids: set[int] = set()
                    for tile_pos, td in enumerate(idx_h["tiles"]):
                        tid_i = int(td["tid"])
                        if tid_i in seen_tids:
                            raise ValueError(f"prebuilt_indices[{hi}] duplicate tile id {tid_i}")
                        seen_tids.add(tid_i)
                        mask = (tids_l == tid_i)
                        matched_count += int(mask.sum().item())
                        if not torch.equal(k_v7_3d[mask, hi, :].detach().double(), idx_h["fine_k"][tile_pos]):
                            raise ValueError(f"prebuilt_indices[{hi}] fine_k mismatch on tile {tid_i}")
                        if not torch.equal(v_3d[mask, hi, :].detach().double(), idx_h["fine_v"][tile_pos]):
                            raise ValueError(f"prebuilt_indices[{hi}] fine_v mismatch on tile {tid_i}")
                        w_exp = (
                            torch.ones(int(mask.sum().item()), device=idx_h["fine_w"][tile_pos].device, dtype=torch.float64)
                            if omega is None
                            else omega[mask].detach().double().to(device=idx_h["fine_w"][tile_pos].device)
                        )
                        if not torch.equal(w_exp, idx_h["fine_w"][tile_pos]):
                            raise ValueError(f"prebuilt_indices[{hi}] fine_w mismatch on tile {tid_i}")
                        if kv8_h is not None:
                            if tid_i < 0 or tid_i >= kv8_h.size(0) or (not torch.equal(kv8_h[tid_i].detach().double().to(device=td["kv8"].device), td["kv8"])):
                                raise ValueError(f"prebuilt_indices[{hi}] kv8 mismatch on tile {tid_i}")
                    if matched_count != int(tids_l.numel()):
                        raise ValueError(f"prebuilt_indices[{hi}] tiles do not cover all live tile_ids")

    @torch.no_grad()
    def retrieve_until_top1_certified(
        self,
        h_sel: torch.Tensor,                      # [rail_dim]
        k_v7: torch.Tensor | None = None,         # [P, K_read, d_mem] (optional when prebuilt_indices provided!)
        v: torch.Tensor | None = None,            # [P, K_read, d_mem] (optional when prebuilt_indices provided!)
        tile_ids: torch.Tensor | None = None,     # [P] (optional when prebuilt_indices provided!)
        *,
        q: torch.Tensor | None = None,
        taus: Sequence[float] | torch.Tensor | None = None,
        us: Sequence[float] | torch.Tensor | None = None,
        m_bound: float | None = None,
        omega: torch.Tensor | None = None,
        k_v8: torch.Tensor | None = None,
        rail_k: torch.Tensor | None = None,
        rail_v: torch.Tensor | None = None,
        rail_w: torch.Tensor | None = None,
        lexical_bonus: torch.Tensor | None = None,
        apply_terminal_readout: Callable[[torch.Tensor], torch.Tensor] | None = None,
        allow_tier0: bool = True,
        use_first_order: bool = False,
        low_rank: int | None = None,
        use_local_pullback: bool = True,
        max_tiles_to_open: int | None = None,
        verify_against_dense: bool = False,
        prebuilt_indices: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Lazily drive `Adaptive3TierVisualMemory` via a greedy tile-opening policy, stopping as soon
        as `top1_cert_exact` fires (with full B3/B4/B5 numerical enclosures and B11 true lazy access!).

        Pass `prebuilt_indices` (from `build_bound_visual_index`) with `k_v7=None, v=None, tile_ids=None`
        for 100% zero-scan lazy querying (accessing ONLY opened tiles' fine records). If live
        `(k_v7, v, tile_ids)` are also passed alongside `prebuilt_indices`, their exact binding is
        verified and stale/mismatched indices are rejected with `ValueError`!

        Note on `q` override in `target_mode='model'`: when an explicit `q` tensor is supplied,
        retrieval and logit enclosures are certified conditional on that supplied `q` (omitting `q`
        projects `h_sel` through `semantic_head.wq`, and `retrieve_until_top1_certified_from_state`
        reconstructs the exact batched model query matching `ChordV66.read`).
        """
        with self._cache_lock:
            for _tx_attempt in range(4):
                try:
                    return self._retrieve_until_top1_certified_tx(
                        h_sel=h_sel,
                        k_v7=k_v7,
                        v=v,
                        tile_ids=tile_ids,
                        q=q,
                        taus=taus,
                        us=us,
                        m_bound=m_bound,
                        omega=omega,
                        k_v8=k_v8,
                        rail_k=rail_k,
                        rail_v=rail_v,
                        rail_w=rail_w,
                        lexical_bonus=lexical_bonus,
                        apply_terminal_readout=apply_terminal_readout,
                        allow_tier0=allow_tier0,
                        use_first_order=use_first_order,
                        low_rank=low_rank,
                        use_local_pullback=use_local_pullback,
                        max_tiles_to_open=max_tiles_to_open,
                        verify_against_dense=verify_against_dense,
                        prebuilt_indices=prebuilt_indices,
                    )
                except _ConcurrentDriftRetry:
                    self._raw_module_ids = ()
                    self._raw_snapshots = ()
                    continue
            raise RuntimeError(
                "OutputLogitCertifier.retrieve_until_top1_certified(): live model parameters or memory "
                "changed concurrently on all 4 attempts; refusing cross-generation certification (R9-B2/R9-B3!)"
            )

    def _retrieve_until_top1_certified_tx(
        self,
        h_sel: torch.Tensor,
        k_v7: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        tile_ids: torch.Tensor | None = None,
        *,
        q: torch.Tensor | None = None,
        taus: Sequence[float] | torch.Tensor | None = None,
        us: Sequence[float] | torch.Tensor | None = None,
        m_bound: float | None = None,
        omega: torch.Tensor | None = None,
        k_v8: torch.Tensor | None = None,
        rail_k: torch.Tensor | None = None,
        rail_v: torch.Tensor | None = None,
        rail_w: torch.Tensor | None = None,
        lexical_bonus: torch.Tensor | None = None,
        apply_terminal_readout: Callable[[torch.Tensor], torch.Tensor] | None = None,
        allow_tier0: bool = True,
        use_first_order: bool = False,
        low_rank: int | None = None,
        use_local_pullback: bool = True,
        max_tiles_to_open: int | None = None,
        verify_against_dense: bool = False,
        prebuilt_indices: list[dict[str, Any]] | None = None,
        _skip_outer_refresh: bool = False,
        _outer_ret_snaps: tuple[torch.Tensor, ...] | None = None,
    ) -> dict[str, Any]:
        if not _skip_outer_refresh:
            self._ensure_fresh()
        allow_tier0 = _require_bool(allow_tier0, "allow_tier0")
        use_first_order = _require_bool(use_first_order, "use_first_order")
        use_local_pullback = _require_bool(use_local_pullback, "use_local_pullback")
        verify_against_dense = _require_bool(verify_against_dense, "verify_against_dense")
        if h_sel.ndim != 1 or h_sel.size(0) != self.rail_dim:
            raise ValueError(f"Expected h_sel shape [{self.rail_dim}], got {tuple(h_sel.shape)}")
        if not bool(torch.isfinite(h_sel).all().item()):
            raise ValueError("h_sel contains nonfinite values")
        dev = h_sel.device
        if self.target_mode == "model" and _is_autocast_active(dev):
            raise ValueError(
                "OutputLogitCertifier(target_mode='model') cannot certify under an active torch.autocast context"
            )
        _validate_sealed_terminal_readout(apply_terminal_readout)
        if max_tiles_to_open is not None and (isinstance(max_tiles_to_open, bool) or (not isinstance(max_tiles_to_open, int))):
            raise ValueError(f"max_tiles_to_open must be an int or None, got {max_tiles_to_open!r}")

        # R9-B2 + R9-B3 + R11-1 CRITICAL FIX: Snapshot the ENTIRE model generation + live input tensors ONCE at
        # transaction entry; skip reading live retrieval parameters when `_outer_ret_snaps` is supplied!
        tx_mod_ids = self._raw_module_ids
        tx_raw_snaps = self._raw_snapshots
        assert tx_raw_snaps[0] is not None and tx_raw_snaps[2] is not None and tx_raw_snaps[4] is not None
        tx_snap_dtypes = (tx_raw_snaps[0].dtype, tx_raw_snaps[2].dtype, tx_raw_snaps[4].dtype)
        if _outer_ret_snaps is not None:
            tx_ret_snaps = _outer_ret_snaps
        else:
            tx_sem = self.semantic_head
            tx_ret_live = tuple(tx_sem.wq.parameters()) + (tx_sem.log_tau, tx_sem.null_logit)
            tx_ret_snaps = tuple(t.detach().clone().contiguous() for t in tx_ret_live)
        tx_log_tau_snap = tx_ret_snaps[-2]
        tx_null_logit_snap = tx_ret_snaps[-1]
        tx_in_live = (h_sel, q, k_v7, v, tile_ids, omega, k_v8, rail_k, rail_v, rail_w, lexical_bonus)
        tx_in_snaps = tuple(
            (t.detach().clone().contiguous() if isinstance(t, torch.Tensor) else None) for t in tx_in_live
        )
        (
            h_sel_s, q_s, k_v7_s, v_s, tile_ids_s, omega_s, k_v8_s, rail_k_s, rail_v_s, rail_w_s, lexical_bonus_s
        ) = tx_in_snaps
        assert h_sel_s is not None

        def _check_tx_consistent() -> None:
            cur_sem, cur_hd = self._resolve_live_modules()
            cur_ids = (id(cur_sem), id(cur_sem.fusion_in), id(cur_sem.fusion_out), id(cur_hd))
            if cur_ids != tx_mod_ids or (
                not self._snapshots_match_live(self._live_weight_tensors(cur_sem, cur_hd), tx_raw_snaps)
            ):
                raise _ConcurrentDriftRetry()
            cur_ret = tuple(cur_sem.wq.parameters()) + (cur_sem.log_tau, cur_sem.null_logit)
            if not _tensors_match_snapshots(cur_ret, tx_ret_snaps):
                raise _ConcurrentDriftRetry()
            if not _tensors_match_snapshots(
                tuple((t if isinstance(t, torch.Tensor) else None) for t in tx_in_live), tx_in_snaps
            ):
                raise _ConcurrentDriftRetry()

        # Normalize optional live tensors from owned entry snapshots
        has_live = (k_v7 is not None) or (v is not None) or (tile_ids is not None)
        k_v7_3d: torch.Tensor | None = None
        v_3d: torch.Tensor | None = None
        if has_live:
            if k_v7_s is None or v_s is None or tile_ids_s is None:
                raise ValueError("Provide all three of (k_v7, v, tile_ids) together, or omit all three with prebuilt_indices")
            k_v7_3d = k_v7_s.unsqueeze(1) if (k_v7_s.ndim == 2 and self.k_reads == 1) else k_v7_s
            v_3d = v_s.unsqueeze(1) if (v_s.ndim == 2 and self.k_reads == 1) else v_s
            if k_v7_3d.ndim != 3 or v_3d.ndim != 3:
                raise ValueError(
                    f"Expected k_v7 & v shape [P, {self.k_reads}, {self.d_mem}], got {tuple(k_v7_3d.shape)} & {tuple(v_3d.shape)}"
                )
            if k_v7_3d.shape != v_3d.shape or k_v7_3d.size(1) != self.k_reads or k_v7_3d.size(2) != self.d_mem:
                raise ValueError(
                    f"Shape mismatch: expected [P, {self.k_reads}, {self.d_mem}], got k={tuple(k_v7_3d.shape)}, v={tuple(v_3d.shape)}"
                )
            # R4-B1 FIX: In target_mode='model', canonicalize live (k_v7, v) through SemanticEvidenceHeadV66.retrieve_dense's
            # exact FP32 conversion BEFORE index build/validation so certified operator == actual model dense operator!
            if self.target_mode == "model":
                k_v7_3d = k_v7_3d.float()
                v_3d = v_3d.float()
                if (not bool(torch.isfinite(k_v7_3d).all().item())) or (not bool(torch.isfinite(v_3d).all().item())):
                    raise ValueError("Model-mode FP32 cast of (k_v7, v) produced nonfinite values (R4-B1!)")
        elif prebuilt_indices is None:
            raise ValueError("Must supply either (k_v7, v, tile_ids) or prebuilt_indices")

        rail_k_use = rail_k_s
        rail_v_use = rail_v_s
        if self.target_mode == "model":
            # R5-B2 FIX: SemanticEvidenceHeadV66.retrieve_dense has NO arbitrary per-record/rail priors -> require unit priors!
            if omega_s is not None:
                om64 = omega_s.detach().double()
                if (not bool(torch.isfinite(om64).all().item())) or (not bool(torch.equal(om64, torch.ones_like(om64)))):
                    raise ValueError(
                        "OutputLogitCertifier(target_mode='model') requires unit record priors (omega=None or all-1s) "
                        "matching SemanticEvidenceHeadV66.retrieve_dense; use target_mode='fp64' for weighted priors"
                    )
            if rail_w_s is not None:
                rw64 = rail_w_s.detach().double()
                if (not bool(torch.isfinite(rw64).all().item())) or (not bool(torch.equal(rw64, torch.ones_like(rw64)))):
                    raise ValueError(
                        "OutputLogitCertifier(target_mode='model') requires unit rail priors (rail_w=None or all-1s) "
                        "matching SemanticEvidenceHeadV66.retrieve_dense; use target_mode='fp64' for weighted priors"
                    )
            if rail_k_use is not None:
                rail_k_use = rail_k_use.float()
                if not bool(torch.isfinite(rail_k_use).all().item()):
                    raise ValueError("Model-mode FP32 cast of rail_k produced nonfinite values (R4-B1!)")
            if rail_v_use is not None:
                rail_v_use = rail_v_use.float()
                if not bool(torch.isfinite(rail_v_use).all().item()):
                    raise ValueError("Model-mode FP32 cast of rail_v produced nonfinite values (R4-B1!)")

        if q_s is None:
            tx_sem_q = self.semantic_head
            _check_linear_standard_and_no_hooks(tx_sem_q.wq, "semantic_head.wq")
            wq_w_s = tx_ret_snaps[0]
            wq_b_s = tx_ret_snaps[1] if (tx_sem_q.wq.bias is not None and len(tx_ret_snaps) >= 4) else None
            h_cast = h_sel_s.to(wq_w_s.dtype)
            if not bool(torch.isfinite(h_cast).all().item()):
                raise ValueError("Casting h_sel to semantic_head.wq.weight.dtype produced nonfinite values (R3-B8!)")
            q_raw = F.linear(h_cast, wq_w_s, wq_b_s).float().view(self.k_reads, self.d_mem)
            if not bool(torch.isfinite(q_raw).all().item()):
                raise ValueError("Semantic query projection semantic_head.wq(h_sel) produced nonfinite values (R3-B8!)")
            q_kd = v66._safe_l2_normalize(q_raw, eps=1e-6)
        else:
            q_kd = q_s.unsqueeze(0) if (q_s.ndim == 1 and self.k_reads == 1) else q_s
            if q_kd.shape != (self.k_reads, self.d_mem):
                raise ValueError(f"Expected q shape [{self.k_reads}, {self.d_mem}], got {tuple(q_kd.shape)}")
            if not bool(torch.isfinite(q_kd).all().item()):
                raise ValueError("q contains nonfinite values")
            if self.target_mode == "model":
                q_kd = q_kd.float()
                if not bool(torch.isfinite(q_kd).all().item()):
                    raise ValueError("Model-mode FP32 cast of q produced nonfinite values (R4-B1!)")

        if taus is None:
            tau_list = tx_log_tau_snap.float().clamp(-4.0, 4.0).exp().double().tolist()
        elif isinstance(taus, torch.Tensor):
            if taus.dtype == torch.bool:
                raise ValueError("taus tensor cannot have bool dtype")
            tau_list = [_validate_nonneg_float(x, "tau") for x in taus.detach().double().reshape(-1).tolist()]
        else:
            tau_list = [_validate_nonneg_float(t, "tau") for t in taus]

        if us is None:
            # Exact V66 semantics: FP64 exp of clamped FP32 null_logit (B5!)
            u_list = tx_null_logit_snap.float().clamp(-10.0, 10.0).double().exp().tolist()
        elif isinstance(us, torch.Tensor):
            if us.dtype == torch.bool:
                raise ValueError("us tensor cannot have bool dtype")
            u_list = [_validate_pos_float(x, "u") for x in us.detach().double().reshape(-1).tolist()]
        else:
            u_list = [_validate_pos_float(x, "u") for x in us]

        if len(tau_list) != self.k_reads or len(u_list) != self.k_reads:
            raise ValueError(f"taus/us length must equal k_reads={self.k_reads}")
        if self.target_mode == "model":
            model_taus = tx_log_tau_snap.float().clamp(-4.0, 4.0).exp().double().tolist()
            model_us = tx_null_logit_snap.float().clamp(-10.0, 10.0).double().exp().tolist()
            if any(t != mt for t, mt in zip(tau_list, model_taus)):
                raise ValueError(
                    f"OutputLogitCertifier(target_mode='model') requires taus matching semantic_head.log_tau "
                    f"({model_taus}), got {tau_list}; use target_mode='fp64' for custom temperatures"
                )
            if any(ux != mu for ux, mu in zip(u_list, model_us)):
                raise ValueError(
                    f"OutputLogitCertifier(target_mode='model') requires us matching semantic_head.null_logit "
                    f"({model_us}), got {u_list}; use target_mode='fp64' for custom null weights"
                )

        # Build or validate prebuilt indices WITHOUT rescanning fine payloads when prebuilt (B11 + Part6-B2!)
        if prebuilt_indices is not None:
            self._validate_prebuilt_indices(
                prebuilt_indices,
                k_v7_3d=k_v7_3d, v_3d=v_3d, tile_ids=tile_ids_s, omega=omega_s, k_v8=k_v8_s,
                use_first_order=use_first_order, low_rank=low_rank,
            )
            indices = prebuilt_indices
            for hi_p, idx_p in enumerate(indices):
                _ensure_index_cached_stats(idx_p)
                if self.target_mode == "model" and (not bool(idx_p.get("fp32_exact_kv", False))):
                    raise ValueError(
                        f"prebuilt_indices[{hi_p}] contains non-FP32-exact keys/values incompatible with "
                        "target_mode='model' (SemanticEvidenceHeadV66.retrieve_dense casts k,v to FP32; "
                        "build the index from .float() tensors or use target_mode='fp64')"
                    )
                if self.target_mode == "model" and (not bool(idx_p.get("unit_priors", False))):
                    raise ValueError(
                        f"prebuilt_indices[{hi_p}] contains non-unit record priors incompatible with "
                        "target_mode='model' (SemanticEvidenceHeadV66.retrieve_dense has no arbitrary priors; "
                        "use target_mode='fp64' for weighted priors)"
                    )
            max_v_obs = max((float(idx_p["max_v_norm_safe"]) for idx_p in indices), default=0.0)
            if rail_v_use is not None and rail_v_use.numel() > 0:
                max_v_obs = max(max_v_obs, float(_safe_vec_norm_fp64(rail_v_use, dim=-1).max().item()))
            if m_bound is None:
                m_use = _up(max_v_obs * (1.0 + self.outward_eps))
            else:
                m_use = _validate_nonneg_float(m_bound, "m_bound")
                if max_v_obs > m_use:
                    raise ValueError(f"Payload norm bound violated: max ||v||_2 = {max_v_obs} > m_bound = {m_use}")
        else:
            assert k_v7_3d is not None and v_3d is not None and tile_ids_s is not None
            max_v_obs = (
                float(_safe_vec_norm_fp64(v_3d, dim=-1).max().item())
                if v_3d.numel() > 0
                else 0.0
            )
            if rail_v_use is not None and rail_v_use.numel() > 0:
                max_v_obs = max(max_v_obs, float(_safe_vec_norm_fp64(rail_v_use, dim=-1).max().item()))
            m_use = _up(max_v_obs * (1.0 + self.outward_eps)) if m_bound is None else _validate_nonneg_float(m_bound, "m_bound")
            indices = []
            for hi in range(self.k_reads):
                kv8_h = None
                if k_v8_s is not None:
                    kv8_h = k_v8_s if (k_v8_s.ndim == 2 and self.k_reads == 1) else k_v8_s[:, hi, :]
                indices.append(
                    build_bound_visual_index(
                        k_v7_3d[:, hi, :], v_3d[:, hi, :], tile_ids_s,
                        omega=omega_s, k_v8=kv8_h,
                        use_first_order=use_first_order, low_rank=low_rank,
                        m_bound=m_use,
                    )
                )

        rk_3d = rail_k_use.unsqueeze(1) if (rail_k_use is not None and rail_k_use.ndim == 2 and self.k_reads == 1) else rail_k_use
        rv_3d = rail_v_use.unsqueeze(1) if (rail_v_use is not None and rail_v_use.ndim == 2 and self.k_reads == 1) else rail_v_use

        steppers: list[_Lazy3TierHeadStepper] = [
            _Lazy3TierHeadStepper(
                indices[hi],
                q_kd[hi],
                tau=tau_list[hi],
                u=u_list[hi],
                m_bound=m_use,
                rail_k=(None if rk_3d is None else rk_3d[:, hi, :]),
                rail_v=(None if rv_3d is None else rv_3d[:, hi, :]),
                rail_w=rail_w_s,
            )
            for hi in range(self.k_reads)
        ]

        total_tiles_all_heads = sum(st.k_tiles for st in steppers)
        total_records_all_heads = sum(int(idx["p_cnt"]) for idx in indices)
        assert tx_raw_snaps[4] is not None
        eff_eval_dtype = tx_raw_snaps[4].dtype if self.target_mode == "model" else torch.float64
        # Extra FP32 read cast error when target_mode == "model" (V66 retrieve_dense returns FP32 reads!)
        u_read_cast = (2.0 ** -24) if self.target_mode == "model" else 0.0

        def _eval_fp64_tx(r_st: torch.Tensor, *, ret_pre: bool = False) -> tuple:
            dev_64 = self.w_head_fp64.device
            h64 = h_sel_s.detach().to(device=dev_64, dtype=torch.float64)
            r64 = r_st.detach().to(device=dev_64, dtype=torch.float64).reshape(self.k_reads * self.d_mem)
            pre = F.linear(h64, self.w_in_h_fp64, self.b_in_fp64) + F.linear(r64, self.w_in_r_fp64, None)
            delta_h = F.linear(self.act_fn(pre), self.w_out_fp64, self.b_out_fp64)
            h_fus = h64 + delta_h
            z_out = F.linear(h_fus, self.w_head_fp64, self.head_bias_fp64)
            if lexical_bonus_s is not None:
                lb64 = lexical_bonus_s.detach().to(device=dev_64, dtype=torch.float64)
                if lb64.shape != z_out.shape:
                    raise ValueError(f"lexical_bonus shape {tuple(lb64.shape)} != logits shape {tuple(z_out.shape)}")
                if not bool(torch.isfinite(lb64).all().item()):
                    raise ValueError("lexical_bonus contains nonfinite values")
                z_out = z_out + lb64
            return (z_out, h_fus, pre) if ret_pre else (z_out, h_fus)

        def _assemble_and_certify(
            ys: list[torch.Tensor], certs: list[float]
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], list[float]]:
            r_stack = torch.stack(ys, dim=0)  # [K_read, d_mem] FP64
            # Account for FP64 -> FP32 read cast (BOTH approx & exact, including subnormals!) +
            # tile-vs-sequential logsumexp order in model mode (B5!)
            if self.target_mode == "model":
                sub_f32 = math.sqrt(float(self.d_mem)) * (2.0 ** -149)
                eff_certs = []
                for hi, c in enumerate(certs):
                    if math.isinf(c):
                        eff_certs.append(float("inf"))
                        continue
                    st_hi = steppers[hi]
                    ds64_hi = _mul_nonneg_safe(
                        _mul_nonneg_safe(4.0 * float(st_hi.tau_f), float(st_hi.q_norm)),
                        _mul_nonneg_safe(float(st_hi.r_k_max), _gamma(self.d_mem + 4, _EPS64)),
                    )
                    score_ord_err = (
                        2.0 * m_use
                        if (not math.isfinite(ds64_hi) or ds64_hi > 50.0)
                        else _up(2.0 * m_use * (-math.expm1(-ds64_hi)))
                    )
                    eff_certs.append(
                        _up(
                            c
                            + 2.0 * u_read_cast * max(m_use, _safe_norm_scalar_fp64(ys[hi]))
                            + sub_f32
                            + score_ord_err
                            + _gamma(int(indices[hi]["p_cnt"]) + st_hi.n_rail + 16, _EPS64) * m_use
                        )
                    )
                z_cur, h_fus_cur, pre_cur = self._eval_fused_logits_model_dtype_from_snaps(
                    h_sel_s, r_stack, tx_raw_snaps, h_out_dtype=h_sel_s.dtype,
                    lexical_bonus=lexical_bonus_s,
                    apply_terminal_readout=apply_terminal_readout,
                    return_pre_act=True,
                )
            else:
                eff_certs = list(certs)
                z_cur, h_fus_cur, pre_cur = _eval_fp64_tx(r_stack, ret_pre=True)

            # R9-B2 FIX: Certify against the EXACT SAME `tx_raw_snaps` generation (`_skip_refresh=True`),
            # then immediately verify live params/memory did not drift concurrently (discard + retry on drift)!
            c_dict = self._certify_logits_unlocked(
                z_cur,
                eff_certs,
                h_sel=h_sel_s,
                r_approx=r_stack,
                pre_act=(pre_cur if use_local_pullback else None),
                lexical_bonus=lexical_bonus_s,
                eval_dtype=eff_eval_dtype,
                h_out_dtype=(h_sel_s.dtype if self.target_mode == "model" else torch.float64),
                use_pullback=use_local_pullback,
                _skip_refresh=True,
                _snap_dtypes=tx_snap_dtypes,
            )
            _check_tx_consistent()
            return r_stack, z_cur, h_fus_cur, pre_cur, c_dict, eff_certs

        tier_used = 0
        if allow_tier0:
            ys_0, certs_0 = [], []
            for st in steppers:
                y0, c0 = st.eval_tier0()
                ys_0.append(y0)
                certs_0.append(c0)
            r_cur, z_cur, h_fus_cur, pre_cur, cert_cur, eps_eff_cur = _assemble_and_certify(ys_0, certs_0)
            eps_cur = certs_0
            if cert_cur["top1_cert_exact"] or total_tiles_all_heads == 0:
                tier_used = 0
            else:
                tier_used = 1
        else:
            tier_used = 1 if total_tiles_all_heads > 0 else 0
            if total_tiles_all_heads == 0:
                ys_0, certs_0 = [], []
                for st in steppers:
                    y0, c0 = st.eval_tier0()
                    ys_0.append(y0)
                    certs_0.append(c0)
                r_cur, z_cur, h_fus_cur, pre_cur, cert_cur, eps_eff_cur = _assemble_and_certify(ys_0, certs_0)
                eps_cur = certs_0

        if tier_used >= 1:
            ys_1, certs_1 = [], []
            for st in steppers:
                y1, c1 = st.init_tier1()
                ys_1.append(y1)
                certs_1.append(c1)
            r_cur, z_cur, h_fus_cur, pre_cur, cert_cur, eps_eff_cur = _assemble_and_certify(ys_1, certs_1)
            eps_cur = certs_1

            open_cap = total_tiles_all_heads if max_tiles_to_open is None else max(0, int(max_tiles_to_open))
            opened_so_far = 0
            if not cert_cur["top1_cert_exact"] and open_cap > 0:
                while (not cert_cur["top1_cert_exact"]) and opened_so_far < open_cap:
                    best_hi = -1
                    best_score = -math.inf
                    for hi, st in enumerate(steppers):
                        lip_hi = self.L_fus_per_head[hi]
                        if lip_hi <= 0.0:
                            lip_hi = self.sigma_fusion_in_r_per_head[hi] if self.sigma_fusion_in_r_per_head[hi] > 0.0 else 1.0
                        sc = st.next_tile_log_impact(lip_hi)
                        if sc is not None and (best_hi < 0 or sc > best_score):
                            best_score = sc
                            best_hi = hi
                    if best_hi < 0:
                        break
                    tier_used = 2
                    y_new, c_new, _ = steppers[best_hi].open_next_tile()
                    ys_1[best_hi] = y_new
                    certs_1[best_hi] = c_new
                    opened_so_far += 1
                    r_cur, z_cur, h_fus_cur, pre_cur, cert_cur, eps_eff_cur = _assemble_and_certify(ys_1, certs_1)
                    eps_cur = list(certs_1)

        opened_per_head = [len(st.opened_exact) for st in steppers]
        n_tiles_opened = sum(opened_per_head)
        n_records_read = sum(st.records_read for st in steppers)

        res: dict[str, Any] = {
            "target_mode": self.target_mode,
            "logits": z_cur.to(device=dev),
            "h_fused": h_fus_cur.to(device=dev),
            "reads": r_cur.to(device=dev),
            "top1_idx": cert_cur["top1_idx"],
            "top1_cert_exact": cert_cur["top1_cert_exact"],
            "top1_cert_coarse": cert_cur["top1_cert_coarse"],
            "min_certified_gap": cert_cur["min_certified_gap"],
            "cert": cert_cur,
            "tier": tier_used,
            "n_tiles_total": total_tiles_all_heads,
            "n_tiles_opened": n_tiles_opened,
            "open_fraction": (n_tiles_opened / total_tiles_all_heads) if total_tiles_all_heads > 0 else 0.0,
            "n_tiles_opened_per_head": opened_per_head,
            "n_records_read": n_records_read,
            "n_records_total": total_records_all_heads,
            "eps_per_head": list(eps_cur),
            "eps_eff_per_head": list(eps_eff_cur),
            "eps_r_l2": cert_cur["eps_r"],
            "use_first_order": bool(indices[0]["use_first_order"]) if indices else bool(use_first_order),
            "low_rank": indices[0]["low_rank"] if indices else low_rank,
            "use_local_pullback": bool(use_local_pullback),
        }

        if verify_against_dense:
            if has_live:
                # R9-B3 FIX: When live memory is supplied, independently evaluate the dense oracle directly
                # from the entry live-memory snapshots (100% independent of any prebuilt index cache)!
                assert k_v7_3d is not None and v_3d is not None
                y_ex_heads = [
                    _stable_dense_oracle_from_tensors_fp64(
                        k_v7_3d[:, hi, :],
                        v_3d[:, hi, :],
                        q_kd[hi],
                        tau=tau_list[hi],
                        u=u_list[hi],
                        tile_ids=tile_ids_s,
                        omega=omega_s,
                        rail_k=(None if rk_3d is None else rk_3d[:, hi, :]),
                        rail_v=(None if rv_3d is None else rv_3d[:, hi, :]),
                        rail_w=rail_w_s,
                    )
                    for hi in range(self.k_reads)
                ]
            else:
                y_ex_heads = [
                    _stable_dense_oracle_fp64(
                        indices[hi],
                        q_kd[hi],
                        tau=tau_list[hi],
                        u=u_list[hi],
                        rail_k=(None if rk_3d is None else rk_3d[:, hi, :]),
                        rail_v=(None if rv_3d is None else rv_3d[:, hi, :]),
                        rail_w=rail_w_s,
                    )
                    for hi in range(self.k_reads)
                ]
            r_exact = torch.stack(y_ex_heads, dim=0)
            if self.target_mode == "model":
                z_exact, _ = self._eval_fused_logits_model_dtype_from_snaps(
                    h_sel_s, r_exact, tx_raw_snaps, h_out_dtype=h_sel_s.dtype,
                    lexical_bonus=lexical_bonus_s,
                    apply_terminal_readout=apply_terminal_readout,
                )
            else:
                z_exact, _ = _eval_fp64_tx(r_exact, ret_pre=False)
            cert_verified = self._certify_logits_unlocked(
                z_cur,
                eps_eff_cur,
                z_exact=z_exact,
                h_sel=h_sel_s,
                r_approx=r_cur,
                pre_act=(pre_cur if use_local_pullback else None),
                lexical_bonus=lexical_bonus_s,
                eval_dtype=eff_eval_dtype,
                h_out_dtype=(h_sel_s.dtype if self.target_mode == "model" else torch.float64),
                use_pullback=use_local_pullback,
                _skip_refresh=True,
                _snap_dtypes=tx_snap_dtypes,
            )
            per_head_actual_l2 = [
                _safe_norm_scalar_fp64(r_cur[hi].double() - y_ex_heads[hi].double())
                for hi in range(self.k_reads)
            ]
            per_head_ok = [a <= c for a, c in zip(per_head_actual_l2, eps_cur)]
            logit_ok = bool(cert_verified["all_certs_valid"])
            ret_ok = bool(all(per_head_ok))
            all_ok = bool(logit_ok and ret_ok)
            # A2 FIX: Keep cert_verified["all_certs_valid"] consistent with top-level res["all_certs_valid"]!
            cert_verified["logit_certs_valid"] = logit_ok
            cert_verified["retrieval_certs_valid"] = ret_ok
            cert_verified["all_certs_valid"] = all_ok
            if not all_ok:
                # B3 FIX: Invalidate certification flags if dense oracle contradicts them!
                cert_verified["top1_cert_exact"] = False
                cert_verified["top1_cert_coarse"] = False
                cert_verified["top1_cert_pairwise_global"] = False
            res.update({
                "z_exact": z_exact.to(device=dev),
                "cert": cert_verified,
                "top1_cert_exact": cert_verified["top1_cert_exact"],
                "top1_cert_coarse": cert_verified["top1_cert_coarse"],
                "exact_top1_idx": cert_verified["exact_top1_idx"],
                "top1_matches_exact": cert_verified["top1_matches_exact"],
                "actual_linf": cert_verified["actual_linf"],
                "per_head_actual_l2": per_head_actual_l2,
                "per_head_cert_valid": per_head_ok,
                "logit_certs_valid": logit_ok,
                "retrieval_certs_valid": ret_ok,
                "all_certs_valid": all_ok,
            })

        _check_tx_consistent()
        return res

    @torch.no_grad()
    def retrieve_until_top1_certified_from_state(
        self,
        model: v66.ChordV66,
        h_full: torch.Tensor | None,
        meta: v66.MultimodalBatchMeta | None,
        query_pos: int,
        *,
        state: v66.ChordV66State | None = None,
        allow_unbound_rails: bool = False,
        batch_idx: int = 0,
        tile_size: int = 4,
        include_rail: bool = True,
        allow_tier0: bool = True,
        use_first_order: bool = False,
        low_rank: int | None = None,
        use_local_pullback: bool = True,
        k_v8: torch.Tensor | None = None,
        max_tiles_to_open: int | None = None,
        verify_against_dense: bool = False,
    ) -> dict[str, Any]:
        """One-call bridge running `retrieve_until_top1_certified` on a `ChordV67` / `ChordV66` state.

        Fixes B5 + R2-B1 + R2-B14:
          - Rejects active `torch.autocast` contexts in `target_mode='model'`.
          - Validates `state` rails/exec-snapshot (when `state` provided) and `meta` identically to `ChordV66.read`.
          - Uses the EXACT SAME batched `sem.wq(h_full[:, qp:qp+1, :])` projection as `ChordV66.read`
            (0-ULP query parity preventing GEMM vs GEMV sign flips!).
          - Forbids `include_rail=False` in `target_mode='model'` when visible rail memory exists,
            and checks `h_full.dtype == model.head.weight.dtype` matching `ChordV66.read`.
          - Wraps `model.terminal_readout` in sealed `_BoundAdditiveTerminalReadout`.
          - When `verify_against_dense=True` and `target_mode='model'`, verifies directly against
            actual batched `model.read(state, ...)` / batched `sem.forward(..., mode='dense')`!
        """
        with self._cache_lock:
            for _tx_attempt in range(4):
                try:
                    return self._retrieve_until_top1_certified_from_state_tx(
                        model=model,
                        h_full=h_full,
                        meta=meta,
                        query_pos=query_pos,
                        state=state,
                        allow_unbound_rails=allow_unbound_rails,
                        batch_idx=batch_idx,
                        tile_size=tile_size,
                        include_rail=include_rail,
                        allow_tier0=allow_tier0,
                        use_first_order=use_first_order,
                        low_rank=low_rank,
                        use_local_pullback=use_local_pullback,
                        k_v8=k_v8,
                        max_tiles_to_open=max_tiles_to_open,
                        verify_against_dense=verify_against_dense,
                    )
                except _ConcurrentDriftRetry:
                    self._raw_module_ids = ()
                    self._raw_snapshots = ()
                    continue
            raise RuntimeError(
                "OutputLogitCertifier.retrieve_until_top1_certified_from_state(): live model parameters "
                "changed concurrently on all 4 attempts; refusing cross-generation certification (R9-B2!)"
            )

    def _retrieve_until_top1_certified_from_state_tx(
        self,
        model: v66.ChordV66,
        h_full: torch.Tensor | None,
        meta: v66.MultimodalBatchMeta | None,
        query_pos: int,
        *,
        state: v66.ChordV66State | None = None,
        allow_unbound_rails: bool = False,
        batch_idx: int = 0,
        tile_size: int = 4,
        include_rail: bool = True,
        allow_tier0: bool = True,
        use_first_order: bool = False,
        low_rank: int | None = None,
        use_local_pullback: bool = True,
        k_v8: torch.Tensor | None = None,
        max_tiles_to_open: int | None = None,
        verify_against_dense: bool = False,
    ) -> dict[str, Any]:
        self._ensure_fresh()
        self._verify_model_execution_contract(model_override=model)
        allow_unbound_rails = _require_bool(allow_unbound_rails, "allow_unbound_rails")
        include_rail = _require_bool(include_rail, "include_rail")
        allow_tier0 = _require_bool(allow_tier0, "allow_tier0")
        use_first_order = _require_bool(use_first_order, "use_first_order")
        use_local_pullback = _require_bool(use_local_pullback, "use_local_pullback")
        verify_against_dense = _require_bool(verify_against_dense, "verify_against_dense")
        sem = model.semantic_head
        if sem is None:
            raise ValueError("model.semantic_head is None")
        if sem is not self.semantic_head or model.head is not self.lm_head:
            if model is self.model:
                raise _ConcurrentDriftRetry()
            raise ValueError(
                "Model passed to retrieve_until_top1_certified_from_state does not match the certified "
                "semantic_head / lm_head of this OutputLogitCertifier"
            )
        norm_f_live = getattr(model, "norm_f", None)
        tr_live = model.terminal_readout
        if norm_f_live is not None:
            _check_readout_no_hooks(norm_f_live)

        # R9-B2 + R10-1 + R11-1 CRITICAL FIX: Capture ONE completely detached, immutable snapshot of
        # all readout submodules (`sem_snap`, `head_snap`, `norm_f_snap`, `tr_snap`) and all live inputs
        # (`h_full`, `k_v8`, `state`, `meta`) ONCE at entry. Derive ALL snapshot arrays from those
        # frozen clones, verify consistency with live state & `self._raw_snapshots`, and execute EVERY
        # computation (norm_f, _build_memory, wq, terminal_readout, lazy retrieval, certification, and
        # dense verification) purely from the frozen snapshot (ZERO reads of live model modules after capture)!
        def _clone_module_snapshot(mod: nn.Module) -> nn.Module:
            memo: dict[int, Any] = {}
            for p in mod.parameters():
                memo[id(p)] = nn.Parameter(p.detach().clone().contiguous(), requires_grad=False)
            for b_t in mod.buffers():
                memo[id(b_t)] = b_t.detach().clone().contiguous()
            return copy.deepcopy(mod, memo)

        def _collect_meta_tensors(m_obj: Any) -> tuple[torch.Tensor, ...]:
            if m_obj is None:
                return ()
            out_ts: list[torch.Tensor] = []
            for attr in ("lexical_id", "is_lex", "modality", "doc_id", "event_id", "span_id", "route"):
                v_a = getattr(m_obj, attr, None)
                if isinstance(v_a, torch.Tensor):
                    out_ts.append(v_a)
            fm = getattr(m_obj, "fine_mem", None)
            if fm is not None:
                for attr in ("feats", "pos_yx", "doc_id", "event_id", "modality", "valid"):
                    v_a = getattr(fm, attr, None)
                    if isinstance(v_a, torch.Tensor):
                        out_ts.append(v_a)
            return tuple(out_ts)

        def _clone_meta_snapshot(m_obj: v66.MultimodalBatchMeta | None) -> v66.MultimodalBatchMeta | None:
            if m_obj is None:
                return None
            fm = m_obj.fine_mem
            fm_snap: v66.FineEvidenceMemory | None = None
            if fm is not None:
                fm_feats_c = fm.feats.detach().clone().contiguous()
                fm_doc_c = fm.doc_id.detach().clone().contiguous()
                fm_ev_c = fm.event_id.detach().clone().contiguous()
                fm_mod_c = fm.modality.detach().clone().contiguous()
                fm_val_c = fm.valid.detach().clone().contiguous()
                fm_pos_c = None if fm.pos_yx is None else fm.pos_yx.detach().clone().contiguous()
                fm_prov_c = (
                    None
                    if fm._origin_provenance is None
                    else tuple(t.detach().clone().contiguous() for t in fm._origin_provenance)
                )
                fm_snap = v66.FineEvidenceMemory(
                    feats=fm_feats_c,
                    doc_id=fm_doc_c,
                    event_id=fm_ev_c,
                    modality=fm_mod_c,
                    valid=fm_val_c,
                    pos_yx=fm_pos_c,
                    _origin_feats_id=fm._origin_feats_id,
                    _origin_digest=fm._origin_digest,
                    _origin_provenance=fm_prov_c,
                    _origin_seal=fm._origin_seal,
                    _origin_sealed=fm._origin_sealed,
                    _trusted_external=fm._trusted_external,
                )
            return v66.MultimodalBatchMeta(
                lexical_id=m_obj.lexical_id.detach().clone().contiguous(),
                is_lex=m_obj.is_lex.detach().clone().contiguous(),
                modality=m_obj.modality.detach().clone().contiguous(),
                doc_id=m_obj.doc_id.detach().clone().contiguous(),
                event_id=m_obj.event_id.detach().clone().contiguous(),
                span_id=m_obj.span_id.detach().clone().contiguous(),
                route=None if m_obj.route is None else m_obj.route.detach().clone().contiguous(),
                fine_mem=fm_snap,
                _verified_order=m_obj._verified_order,
                _verified_vocab=m_obj._verified_vocab,
                _verified_route=m_obj._verified_route,
                _verified_snapshot=m_obj._verified_snapshot,
            )

        state_mods_live = tuple(m for m in (sem, model.head, norm_f_live, tr_live) if m is not None)
        state_mod_ids = tuple(id(m) for m in state_mods_live)
        sem_snap: Any = _clone_module_snapshot(sem)
        head_snap: Any = _clone_module_snapshot(model.head)
        norm_f_snap: Any = None if norm_f_live is None else _clone_module_snapshot(norm_f_live)
        tr_snap: Any = None if tr_live is None else _clone_module_snapshot(tr_live)
        state_mods_snap = tuple(m for m in (sem_snap, head_snap, norm_f_snap, tr_snap) if m is not None)
        state_param_snaps = tuple(p.detach() for m in state_mods_snap for p in m.parameters())
        state_buf_snaps = tuple(b_t.detach() for m in state_mods_snap for b_t in m.buffers())
        tx_raw_mod_ids = self._raw_module_ids
        tx_raw_snaps = self._raw_snapshots

        # Ensure frozen (sem_snap, head_snap) agree bit-for-bit with cached `self._raw_snapshots`!
        if not self._snapshots_match_live(self._live_weight_tensors(sem_snap, head_snap), tx_raw_snaps):
            raise _ConcurrentDriftRetry()

        meta_in = state.meta if state is not None else meta
        meta_snap = _clone_meta_snapshot(meta_in)
        live_in_tensors: list[torch.Tensor | None] = [h_full, k_v8]
        snap_in_tensors: list[torch.Tensor | None] = [
            None if h_full is None else h_full.detach().clone().contiguous(),
            None if k_v8 is None else k_v8.detach().clone().contiguous(),
        ]
        if state is not None:
            live_in_tensors.extend([state.u, state.v, state.uq, state.vq, state.x0])
            snap_in_tensors.extend(
                [
                    None if t is None else t.detach().clone().contiguous()
                    for t in (state.u, state.v, state.uq, state.vq, state.x0)
                ]
            )
        live_meta_ts = _collect_meta_tensors(meta_in)
        snap_meta_ts = _collect_meta_tensors(meta_snap)
        if len(live_meta_ts) != len(snap_meta_ts):
            raise _ConcurrentDriftRetry()
        live_in_tensors.extend(live_meta_ts)
        snap_in_tensors.extend(snap_meta_ts)
        state_in_live = tuple(live_in_tensors)
        state_in_snaps = tuple(snap_in_tensors)

        h_full_in_s = state_in_snaps[0]
        k_v8_s = state_in_snaps[1]
        wq_w_s = sem_snap.wq.weight.detach()
        wq_b_s = None if sem_snap.wq.bias is None else sem_snap.wq.bias.detach()
        state_ret_snaps = tuple(
            t.detach()
            for t in (tuple(sem_snap.wq.parameters()) + (sem_snap.log_tau, sem_snap.null_logit))
        )

        def _check_state_tx_consistent() -> None:
            cur_sem, cur_hd = self._resolve_live_modules()
            cur_raw_ids = (id(cur_sem), id(cur_sem.fusion_in), id(cur_sem.fusion_out), id(cur_hd))
            if cur_raw_ids != tx_raw_mod_ids or (
                not self._snapshots_match_live(self._live_weight_tensors(cur_sem, cur_hd), tx_raw_snaps)
            ):
                raise _ConcurrentDriftRetry()
            cur_mods = tuple(
                m for m in (model.semantic_head, model.head, getattr(model, "norm_f", None), model.terminal_readout) if m is not None
            )
            if tuple(id(m) for m in cur_mods) != state_mod_ids:
                raise _ConcurrentDriftRetry()
            cur_params = tuple(p for m in cur_mods for p in m.parameters())
            if not _tensors_match_snapshots(cur_params, state_param_snaps):
                raise _ConcurrentDriftRetry()
            cur_bufs = tuple(b_t for m in cur_mods for b_t in m.buffers())
            if not _tensors_match_snapshots(cur_bufs, state_buf_snaps):
                raise _ConcurrentDriftRetry()
            if not _tensors_match_snapshots(
                tuple((t if isinstance(t, torch.Tensor) else None) for t in state_in_live), state_in_snaps
            ):
                raise _ConcurrentDriftRetry()

        # Verify entry snapshot itself agrees with live state & `_raw_snapshots` before running any ops!
        _check_state_tx_consistent()

        rail_bad: torch.Tensor | None = None
        if state is not None:
            u_s, v_s, uq_s, vq_s, x0_s = state_in_snaps[2:7]
            assert u_s is not None and v_s is not None and uq_s is not None and vq_s is not None
            assert meta_snap is not None
            model._validate_state_rails(u_s, v_s, uq_s, vq_s, x0_s, require_x0=False)
            if tr_snap is not None and meta_snap.route is None:
                raise ValueError("Terminal copy readout enabled: state.meta.route cannot be stripped before read()")
            exec_snap, _, _ = v66._resolve_rail_exec_snapshot(
                (state.u, state.v, state.uq, state.vq),
                ("u", "v", "uq", "vq"),
                getattr(state, "_exec_snapshot", None),
                meta_snap,
                model_id=id(model),
                expected_layer_pos=None,
                x0=state.x0,
                allow_unbound=allow_unbound_rails,
            )
            _check_state_tx_consistent()
            meta_snap = model._ensure_valid_meta(
                meta_snap,
                expected_bn=(u_s.size(0), u_s.size(1)),
                expected_device=u_s.device,
                require_route=bool(tr_snap is not None),
                exec_snapshot=exec_snap,
            )
            rail_avg = (u_s + v_s) * 0.5
            rail_bad = ~torch.isfinite(rail_avg).all(dim=-1)
            has_rail_bad = bool(rail_bad.any().item())
            rail_avg_clean = (
                torch.where(rail_bad.unsqueeze(-1), torch.zeros_like(rail_avg), rail_avg)
                if has_rail_bad
                else rail_avg
            )
            assert norm_f_snap is not None
            h_full_use = norm_f_snap(rail_avg_clean)
        else:
            if h_full_in_s is None or meta_snap is None:
                raise ValueError("Provide either (h_full, meta) or state")
            if tr_snap is not None and meta_snap.route is None:
                raise ValueError("Terminal copy readout enabled: meta.route cannot be stripped before readout")
            meta_snap = model._ensure_valid_meta(
                meta_snap,
                expected_bn=(h_full_in_s.size(0), h_full_in_s.size(1)),
                expected_device=h_full_in_s.device,
                require_route=bool(tr_snap is not None),
                exec_snapshot=None,
            )
            h_full_use = h_full_in_s

        if self.target_mode == "model" and _is_autocast_active(h_full_use.device):
            raise ValueError(
                "retrieve_until_top1_certified_from_state(target_mode='model') cannot certify under active torch.autocast"
            )
        assert tx_raw_snaps[4] is not None
        if self.target_mode == "model" and h_full_use.dtype != tx_raw_snaps[4].dtype:
            raise ValueError(
                f"ChordV66.read requires h_full.dtype ({h_full_use.dtype}) == model.head.weight.dtype "
                f"({tx_raw_snaps[4].dtype}) in target_mode='model'"
            )
        if meta_snap.fine_mem is not None:
            v66._verify_fine_mem_seal(meta_snap.fine_mem)

        has_rb = rail_bad is not None and bool(rail_bad.any().item())
        k_mem, v_mem, mem_doc, mem_ev, mem_valid, n_fine, mem_nonfin = sem_snap._build_memory(
            h_full_use, meta_snap, rail_nonfin=(rail_bad if has_rb else None), return_nonfin=True
        )
        if isinstance(batch_idx, bool) or (not isinstance(batch_idx, int)):
            raise ValueError(f"batch_idx must be an int, got {batch_idx!r}")
        if isinstance(query_pos, bool) or (not isinstance(query_pos, int)):
            raise ValueError(f"query_pos must be an int, got {query_pos!r}")
        bi = batch_idx
        if bi < 0 or bi >= h_full_use.size(0):
            raise ValueError(f"batch_idx {bi} out of range for batch size {h_full_use.size(0)}")
        n_seq = h_full_use.size(1)
        qp = query_pos + n_seq if query_pos < 0 else query_pos
        if qp < 0 or qp >= n_seq:
            raise ValueError(f"query_pos {query_pos} out of range for seq_len {n_seq}")

        q_doc = int(meta_snap.doc_id[bi, qp].item())
        q_ev = int(meta_snap.event_id[bi, qp].item())
        h_sel = h_full_use[bi, qp].detach().clone()
        if (not bool(torch.isfinite(h_sel).all().item())) or (has_rb and rail_bad is not None and bool(rail_bad[bi, qp].item())):
            raise ValueError("Query hidden state h_sel contains nonfinite values")

        # R2-B1 + R3-B8 + R10-1 + R11-1: Exact batched `wq` strictly from frozen `wq_w_s / wq_b_s` & `h_full_use`!
        with _autocast_disabled(h_full_use.device):
            h_sel_b = v66._select_v66(h_full_use, qp)  # [B, rail_dim]
            h_sel_q_b = h_sel_b.unsqueeze(1)           # [B, 1, rail_dim]
            h_sel_cast_b = h_sel_q_b.to(wq_w_s.dtype)
            h_sel_fin_b = torch.isfinite(h_sel_q_b).all(dim=-1) & torch.isfinite(h_sel_cast_b).all(dim=-1)
            if has_rb and rail_bad is not None:
                h_sel_fin_b = h_sel_fin_b & (~v66._select_v66(rail_bad, qp).unsqueeze(1))
            if not bool(h_sel_fin_b[bi, 0].item()):
                raise ValueError(
                    f"Query hidden state at batch_idx={bi}, query_pos={qp} becomes nonfinite when cast to "
                    f"semantic_head.wq.weight.dtype ({wq_w_s.dtype}); actual ChordV66.read returns NaN (R3-B8!)"
                )
            h_sel_clean_b = torch.where(h_sel_fin_b.unsqueeze(-1), h_sel_cast_b, torch.zeros_like(h_sel_cast_b))
            q_raw_b = F.linear(h_sel_clean_b, wq_w_s, wq_b_s).float()
            if not bool(torch.isfinite(q_raw_b[bi, 0]).all().item()):
                raise ValueError(
                    f"Raw query projection sem.wq(h) is nonfinite at batch_idx={bi}, query_pos={qp}; "
                    f"actual ChordV66.read returns NaN (R3-B8!)"
                )
            q_all_b = v66._safe_l2_normalize(q_raw_b.view(h_full_use.size(0), 1, self.k_reads, self.d_mem), eps=1e-6)
            q_kd_exact = q_all_b[bi, 0]

        vis_f = mem_valid[bi, :n_fine] & (mem_doc[bi, :n_fine] == q_doc) & (mem_ev[bi, :n_fine] <= q_ev)
        if bool((vis_f & mem_nonfin[bi, :n_fine]).any().item()):
            raise ValueError("Visible fine visual memory contains nonfinite entries")
        idx_f = vis_f.nonzero(as_tuple=False).squeeze(-1)
        all_tids, _ = vis67.partition_visual_tiles(n_fine, tile_size, h_full_use.device)
        tids_vis = all_tids[idx_f]
        k_v7 = k_mem[bi, idx_f]
        v_v7 = v_mem[bi, idx_f]

        rail_k = None
        rail_v = None
        if k_mem.size(1) > n_fine:
            vis_r = mem_valid[bi, n_fine:] & (mem_doc[bi, n_fine:] == q_doc) & (mem_ev[bi, n_fine:] <= q_ev)
            idx_r = vis_r.nonzero(as_tuple=False).squeeze(-1) + n_fine
            if (not include_rail) and self.target_mode == "model" and idx_r.numel() > 0:
                raise ValueError(
                    "include_rail=False is incompatible with target_mode='model' when visible rail memory "
                    "is present (ChordV66.read always attends to visible rail memory; fixes R2-B1!)"
                )
            if include_rail:
                if bool((vis_r & mem_nonfin[bi, n_fine:]).any().item()):
                    raise ValueError("Visible rail memory contains nonfinite entries")
                if idx_r.numel() > 0:
                    rail_k = k_mem[bi, idx_r]
                    rail_v = v_mem[bi, idx_r]

        # Exact sealed `DeepTerminalCopyReadoutV66` wrapper on frozen `tr_snap` & `meta_snap` (R2-B14 + R11-1!)
        apply_tr: _BoundAdditiveTerminalReadout | None = None
        lex_bonus: torch.Tensor | None = None
        if tr_snap is not None and meta_snap.route is not None:
            apply_tr = _BoundAdditiveTerminalReadout(
                tr_snap, h_full_use, meta_snap, qp, bi, model.vocab
            )
            zero_logits = h_full_use.new_zeros((h_full_use.size(0), model.vocab), dtype=tx_raw_snaps[4].dtype)
            lex_all = tr_snap(zero_logits, h_full_use, meta_snap, positions=qp)
            lex_bonus = lex_all[bi]

        # R10-1 + R11-1 CRITICAL FIX: Execute lazy retrieval strictly on locked snapshot generation
        # (`_skip_outer_refresh=True`, `_outer_ret_snaps=state_ret_snaps`) with ZERO live model reads!
        res = self._retrieve_until_top1_certified_tx(
            h_sel=h_sel,
            k_v7=k_v7,
            v=v_v7,
            tile_ids=tids_vis,
            q=q_kd_exact,
            k_v8=k_v8_s,
            rail_k=rail_k,
            rail_v=rail_v,
            lexical_bonus=lex_bonus,
            apply_terminal_readout=apply_tr,
            allow_tier0=allow_tier0,
            use_first_order=use_first_order,
            low_rank=low_rank,
            use_local_pullback=use_local_pullback,
            max_tiles_to_open=max_tiles_to_open,
            verify_against_dense=verify_against_dense,
            _skip_outer_refresh=True,
            _outer_ret_snaps=state_ret_snaps,
        )

        # R2-B1 + R11-1 CRITICAL FIX: When verify_against_dense=True in target_mode='model', verify
        # via `type(model).read` (when state is given) / batched `sem_snap` + `head_snap` + `tr_snap`
        # executed PURELY on the frozen snapshot proxy (zero reads of live model modules or state tensors!).
        if verify_against_dense and self.target_mode == "model":
            if state is not None:
                class _FrozenReadProxy:
                    pass

                read_proxy = _FrozenReadProxy()
                read_proxy.dim = model.dim
                read_proxy.vocab = model.vocab
                read_proxy.pointer = model.pointer
                read_proxy.suffix_orders = model.suffix_orders
                read_proxy.semantic_mode = model.semantic_mode
                read_proxy.norm_f = norm_f_snap
                read_proxy.semantic_head = sem_snap
                read_proxy.head = head_snap
                read_proxy.terminal_readout = tr_snap
                read_proxy._validate_state_rails = v66.ChordV66._validate_state_rails.__get__(read_proxy, _FrozenReadProxy)
                read_proxy._ensure_valid_meta = v66.ChordV66._ensure_valid_meta.__get__(read_proxy, _FrozenReadProxy)
                state_snap = v66.ChordV66State(
                    u=u_s, v=v_s, uq=uq_s, vq=vq_s, x0=x0_s, meta=meta_snap, _exec_snapshot=None
                )
                z_model_all = type(model).read(
                    read_proxy, state_snap, positions=qp, semantic_mode="dense", allow_unbound_rails=True
                )
                z_model_dense = z_model_all[bi]
            else:
                h_fus_d, _ = sem_snap(
                    h_full_use, meta_snap, positions=qp, mode="dense",
                    rail_nonfin=(rail_bad if has_rb else None),
                )
                h_bad_d = ~torch.isfinite(h_fus_d).all(dim=-1)
                if has_rb and rail_bad is not None:
                    h_bad_d = h_bad_d | v66._select_v66(rail_bad, qp)
                has_hb_d = bool(h_bad_d.any().item())
                h_head_in_d = torch.where(h_bad_d.unsqueeze(-1), torch.zeros_like(h_fus_d), h_fus_d) if has_hb_d else h_fus_d
                z_model_all = head_snap(h_head_in_d)
                if tr_snap is not None and meta_snap.route is not None:
                    z_model_all = tr_snap(z_model_all, h_full_use, meta_snap, positions=qp)
                if has_hb_d:
                    z_model_all = torch.where(h_bad_d.unsqueeze(-1), torch.full_like(z_model_all, float("nan")), z_model_all)
                z_model_dense = z_model_all[bi]

            z_m64 = z_model_dense.detach().to(device=self.w_head_fp64.device, dtype=torch.float64)
            z_c64 = res["logits"].detach().to(device=self.w_head_fp64.device, dtype=torch.float64)
            z_m_fin = bool(torch.isfinite(z_m64).all().item())
            model_linf = float((z_c64 - z_m64).abs().max().item()) if z_m_fin else float("inf")
            model_top1 = int(torch.argmax(z_m64).item()) if z_m_fin else -1
            model_matches = bool(z_m_fin and res["top1_idx"] == model_top1)
            cert_d = res["cert"]
            # R4-B4 CRITICAL FIX: Run the COMPLETE `certify_logits(..., z_exact=z_model_dense)` check
            # (incl. tight/global pairwise perturbations, CE, softmax TV, L1 sharp, and strict unique winner!)
            if z_m_fin:
                model_cert_check = self._certify_logits_unlocked(
                    res["logits"],
                    res["eps_eff_per_head"],
                    z_exact=z_model_dense,
                    h_sel=h_sel,
                    r_approx=res["reads"],
                    lexical_bonus=lex_bonus,
                    eval_dtype=tx_raw_snaps[4].dtype,
                    h_out_dtype=h_sel.dtype,
                    use_pullback=use_local_pullback,
                    _skip_refresh=True,
                    _snap_dtypes=(tx_raw_snaps[0].dtype, tx_raw_snaps[2].dtype, tx_raw_snaps[4].dtype),
                )
                model_strict_preserved = bool(model_cert_check["strict_top1_preserved"])
                model_ok = bool(model_cert_check["all_certs_valid"])
                res["model_read_pairwise_pen_valid"] = bool(model_cert_check["pairwise_pen_valid"])
                res["model_read_ce_valid"] = bool(model_cert_check["ce_valid"])
                res["model_read_tv_valid"] = bool(model_cert_check["tv_valid"])
            else:
                model_strict_preserved = False
                model_ok = False
                res["model_read_pairwise_pen_valid"] = False
                res["model_read_ce_valid"] = False
                res["model_read_tv_valid"] = False
            # Adv #6: Preserve internal oracle validity separately alongside aggregate `all_certs_valid`!
            internal_ok = bool(res["all_certs_valid"])
            res["internal_oracle_all_certs_valid"] = internal_ok
            res["z_model_dense"] = z_model_dense
            res["model_read_actual_linf"] = model_linf
            res["model_read_top1_idx"] = model_top1
            res["model_read_matches_exact"] = model_matches
            res["model_read_strict_top1_preserved"] = model_strict_preserved
            res["model_read_cert_valid"] = model_ok
            agg_ok = bool(internal_ok and model_ok)
            res["all_certs_valid"] = agg_ok
            cert_d["all_certs_valid"] = agg_ok
            if not agg_ok:
                res["top1_cert_exact"] = False
                cert_d["top1_cert_exact"] = False
                res["top1_cert_coarse"] = False
                cert_d["top1_cert_coarse"] = False
                cert_d["top1_cert_pairwise_global"] = False

        _check_state_tx_consistent()
        return res


# ---------------- 7. Comprehensive Self-Test & Astra B1–B13 Regression Suite ----------------

def _make_trained_scale_chord_v67(
    *,
    vocab: int,
    dim: int,
    k_reads: int,
    d_mem: int,
    fusion_out_std: float,
    seed: int,
    device: torch.device,
    enable_vision: bool = False,
    depth: int = 1,
) -> m67.ChordV67:
    torch.manual_seed(seed)
    model = m67.ChordV67(
        vocab=vocab,
        dim=dim,
        depth=depth,
        n_heads=4,
        max_len=128,
        tie_embeddings=True,
        window=16,
        chunk_size=16,
        enable_vision=enable_vision,
        img_channels=3,
        patch_size=4,
        max_grid=16,
        vis_dim=64,
        vis_depth=1,
        vis_heads=4,
        n_summary_tokens=4,
        enable_semantic_head=True,
        semantic_k_reads=k_reads,
        semantic_d_mem=d_mem,
        semantic_page_size=16,
        semantic_open_pages=4,
    ).to(device)
    with torch.no_grad():
        if fusion_out_std > 0.0:
            nn.init.normal_(model.semantic_head.fusion_out.weight, std=fusion_out_std)
        nn.init.normal_(model.head.weight, std=0.25)
    return model


def _run_astra_b1_b13_regressions(device: torch.device) -> dict[str, str]:
    """Explicit regression tests reproducing ALL 13 Astra Round-1 counterexamples (`B1`–`B13`)."""
    D = torch.float64
    V = vis67.Adaptive3TierVisualMemory
    results: dict[str, str] = {}

    # ---- B1: Saturated query-ball cert (tau=40, u=1, k=v=[1], q=1, rho_q=1 -> actual=0.5!) ----
    k1 = v1 = torch.tensor([[1.0]], device=device, dtype=D)
    idx1 = build_bound_visual_index(k1, v1, torch.tensor([0], device=device))
    res_b1 = certify_query_ball_retrieval_head(
        idx1, torch.tensor([1.0], device=device, dtype=D), 1.0,
        tau=40.0, u=1.0, m_bound=1.0, all_open=True,
    )
    ex_b1 = V.dense_oracle(idx1, torch.tensor([0.0], device=device, dtype=D), tau=40.0, u=1.0)
    err_b1 = float(torch.linalg.vector_norm(res_b1["output"] - ex_b1).item())
    assert err_b1 <= res_b1["cert_ball_l2"], f"B1 failed: actual={err_b1} > cert={res_b1['cert_ball_l2']}"
    # Also test tau=1000 extreme underflow of u_s = exp(-1000) == 0.0!
    res_b1_1000 = certify_query_ball_retrieval_head(
        idx1, torch.tensor([1.0], device=device, dtype=D), 1.0,
        tau=1000.0, u=1.0, m_bound=1.0, all_open=True,
    )
    ex_b1_1000 = V.dense_oracle(idx1, torch.tensor([0.0], device=device, dtype=D), tau=1000.0, u=1.0)
    assert float(torch.linalg.vector_norm(res_b1_1000["output"] - ex_b1_1000).item()) <= res_b1_1000["cert_ball_l2"]
    results["B1_saturated_query_ball"] = f"PASS (actual={err_b1:.4f} <= cert={res_b1['cert_ball_l2']:.6f})"

    # ---- B2: Full 2-hop ball propagation with tau=40, h=-7.5e-10 ----
    head_b2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_b2 = IterativeMultiHopSemanticModule(head_b2, max_hops=2, activation="silu")
    with torch.no_grad():
        head_b2.wq.weight.fill_(1.0)
        mh_b2.hop_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=D))
        mh_b2.hop_in.bias.fill_(-0.74626)
        mh_b2.hop_out.weight.fill_(1.0)
    k_b2 = torch.tensor([[1.0], [1.0], [0.0]], device=device, dtype=D)
    v_b2 = torch.ones_like(k_b2)
    idx_b2 = build_bound_visual_index(k_b2, v_b2, torch.tensor([0, 0, 0], device=device))
    out_b2 = mh_b2.retrieve_multihop_ball_certified(
        torch.tensor([-7.5e-10], device=device, dtype=D),
        [idx_b2], taus=[40.0], us=[1.0], verify_against_dense=True,
    )
    assert out_b2["ball_cert_valid"] and out_b2["naive_cert_valid"], f"B2 failed: {out_b2}"
    results["B2_multihop_ball_tau40"] = f"PASS (actual={out_b2['actual_hop_err']:.4f} <= ball={out_b2['e_H_ball']:.6f})"

    # ---- B3: Zero-radius tile & Rank-1 nonzero moment false top-1 counterexamples ----
    head_b3 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_b3 = nn.Linear(1, 2, bias=False).to(device=device, dtype=D)
    with torch.no_grad():
        head_b3.wq.weight.fill_(1.0)
        head_b3.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=D))
        head_b3.fusion_in.bias.fill_(0.4)
        head_b3.fusion_out.weight.fill_(1.0)
        lm_b3.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=D))
    cert_b3 = OutputLogitCertifier(head_b3, lm_head=lm_b3, activation="silu", target_mode="fp64")
    # Counterexample A: zero-radius tile, omega=[1, 3]
    for use_fo_3, lr_3, allow_t0_3 in ((False, None, True), (False, None, False), (True, 1, False)):
        r_b3a = cert_b3.retrieve_until_top1_certified(
            torch.tensor([2.0 ** -55], device=device, dtype=D),
            torch.tensor([[0.0], [0.0]], device=device, dtype=D),
            torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
            torch.tensor([0, 0], device=device),
            q=torch.tensor([1.0], device=device, dtype=D),
            omega=torch.tensor([1.0, 3.0], device=device, dtype=D),
            taus=[1.0], us=[1.0], allow_tier0=allow_t0_3,
            use_first_order=use_fo_3, low_rank=lr_3, verify_against_dense=True,
        )
        assert r_b3a["all_certs_valid"] and ((not r_b3a["top1_cert_exact"]) or r_b3a["top1_matches_exact"]), f"B3A failed: {r_b3a}"
    # Counterexample B: rank-1 nonzero moment k=[[0], [-1e-9]]
    with torch.no_grad():
        head_b3.fusion_in.bias.zero_()
    cert_b3.refresh()
    r_b3b = cert_b3.retrieve_until_top1_certified(
        torch.tensor([-1.6666666435150574e-10], device=device, dtype=D),
        torch.tensor([[0.0], [-1e-9]], device=device, dtype=D),
        torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
        q=torch.tensor([1.0], device=device, dtype=D),
        taus=[1.0], us=[1.0], allow_tier0=False,
        use_first_order=True, low_rank=1, verify_against_dense=True,
    )
    assert r_b3b["all_certs_valid"] and ((not r_b3b["top1_cert_exact"]) or r_b3b["top1_matches_exact"]), f"B3B failed: {r_b3b}"
    results["B3_fp64_retrieval_roundoff"] = "PASS (both zero-radius & rank-1 counterexamples resolved)"

    # ---- B4: Counterexample A (U_head cancellation) & Counterexample B (residual ULP jump) ----
    head_b4a = m67.SemanticEvidenceHeadV67(rail_dim=3, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_b4a = nn.Linear(3, 2, bias=False).to(device=device, dtype=D)
    with torch.no_grad():
        head_b4a.fusion_in.weight.zero_()
        head_b4a.fusion_in.weight[0, 3] = 1.0
        head_b4a.fusion_in.bias.zero_()
        head_b4a.fusion_out.weight.zero_()
        head_b4a.fusion_out.weight[:, 0] = torch.tensor([2.0 ** 55, 1.0, 2.0 ** 55], device=device, dtype=D)
        lm_b4a.weight.copy_(torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, -1.0]], device=device, dtype=D))
    cert_b4a = OutputLogitCertifier(head_b4a, lm_head=lm_b4a, activation="silu", target_mode="fp64")
    a_val = float(F.silu(torch.tensor(1.0, dtype=D)).item())
    h_b4a = torch.tensor([-(2.0 ** 55) * a_val, 0.0, -(2.0 ** 55) * a_val], device=device, dtype=D)
    lex_b4a = torch.tensor([0.125, 0.0], device=device, dtype=D)
    z_a4, _, pre_a4 = cert_b4a.eval_fused_logits_fp64(h_b4a, torch.tensor([[0.0]], device=device, dtype=D), lexical_bonus=lex_b4a, return_pre_act=True)
    z_e4, _ = cert_b4a.eval_fused_logits_fp64(h_b4a, torch.tensor([[1.0]], device=device, dtype=D), lexical_bonus=lex_b4a)
    c_b4a = cert_b4a.certify_logits(
        z_a4, 1.0, z_exact=z_e4, h_sel=h_b4a, r_approx=torch.tensor([[0.0]], device=device, dtype=D),
        pre_act=pre_a4, lexical_bonus=lex_b4a,
    )
    assert c_b4a["all_certs_valid"] and (not c_b4a["top1_cert_exact"]), f"B4A failed: {c_b4a}"

    # Counterexample B: residual addition ULP jump at h=[1, 1]
    head_b4b = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_b4b = nn.Linear(2, 2, bias=False).to(device=device, dtype=D)
    with torch.no_grad():
        head_b4b.fusion_in.weight.zero_()
        head_b4b.fusion_in.weight[0, 2] = 1.0
        head_b4b.fusion_in.bias.zero_()
        head_b4b.fusion_out.weight.zero_()
        head_b4b.fusion_out.weight[0, 0] = 1.0
        lm_b4b.weight.copy_(torch.tensor([[0.0, 0.0], [1.0, -1.0]], device=device, dtype=D))
    cert_b4b = OutputLogitCertifier(head_b4b, lm_head=lm_b4b, activation="silu", target_mode="fp64")
    h_b4b = torch.tensor([1.0, 1.0], device=device, dtype=D)
    lex_b4b = torch.tensor([1e-16, 0.0], device=device, dtype=D)
    ra_4b = torch.tensor([[1.01 * (2.0 ** -52)]], device=device, dtype=D)
    re_4b = torch.tensor([[0.99 * (2.0 ** -52)]], device=device, dtype=D)
    z_a4b, _, pre_a4b = cert_b4b.eval_fused_logits_fp64(h_b4b, ra_4b, lexical_bonus=lex_b4b, return_pre_act=True)
    z_e4b, _ = cert_b4b.eval_fused_logits_fp64(h_b4b, re_4b, lexical_bonus=lex_b4b)
    eps_4b = float(torch.linalg.vector_norm(ra_4b - re_4b).item())
    c_b4b = cert_b4b.certify_logits(z_a4b, eps_4b, z_exact=z_e4b, h_sel=h_b4b, r_approx=ra_4b, pre_act=pre_a4b, lexical_bonus=lex_b4b)
    assert c_b4b["all_certs_valid"] and (not c_b4b["top1_cert_exact"]) and (not c_b4b["top1_cert_coarse"]), f"B4B failed: {c_b4b}"
    results["B4_higham_logit_enclosures"] = "PASS (U_head cancellation & residual ULP jump resolved)"

    # ---- B5: Actual ChordV67.read parity (FP32, FP16, BF16), SiLU enforcement, meta.route check ----
    m_b5 = _make_trained_scale_chord_v67(vocab=4, dim=16, k_reads=1, d_mem=8, fusion_out_std=0.0, seed=555, device=device)
    # Activation mismatch must raise on V66/V67 head
    try:
        OutputLogitCertifier(m_b5, activation="relu")
        raise AssertionError("Should reject activation='relu' on V66/V67 head")
    except ValueError:
        pass
    # Nearly equal FP32 LM-head rows -> model.read ties to argmax=0!
    with torch.no_grad():
        m_b5.head.weight.zero_()
        m_b5.head.weight[0, 0] = 0.5
        m_b5.head.weight[1, 0] = 0.5
        m_b5.head.weight[1, 1] = 2.0 ** -28  # Below FP32 ULP when added to 0.5!
    cert_b5 = OutputLogitCertifier(m_b5, target_mode="model")
    ids_b5 = torch.tensor([[1, 2]], device=device)
    st_b5 = m_b5.states(ids_b5)
    z_model_b5 = m_b5.read(st_b5, positions=-1, semantic_mode="dense")[0]
    h_full_b5 = m_b5.norm_f((st_b5.u + st_b5.v) * 0.5)
    res_b5 = cert_b5.retrieve_until_top1_certified_from_state(
        m_b5, h_full_b5, st_b5.meta, query_pos=-1, verify_against_dense=True,
    )
    assert (not res_b5["top1_cert_exact"]) or (res_b5["top1_idx"] == int(torch.argmax(z_model_b5).item())), (
        f"B5 FP32 mismatch: cert={res_b5['top1_idx']}, model={int(torch.argmax(z_model_b5).item())}"
    )
    # FP16 & BF16 h=[1,1], w=[1,0] vs [1, 2^-13]
    for narrow_dt in (torch.float16, torch.bfloat16):
        h_nb = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=narrow_dt)
        lm_nb = nn.Linear(2, 2, bias=False).to(device=device, dtype=narrow_dt)
        with torch.no_grad():
            lm_nb.weight.copy_(torch.tensor([[1.0, 0.0], [1.0, 2.0 ** -13]], device=device, dtype=narrow_dt))
        c_nb = OutputLogitCertifier(h_nb, lm_head=lm_nb, target_mode="model")
        r_nb = c_nb.retrieve_until_top1_certified(
            torch.tensor([1.0, 1.0], device=device, dtype=narrow_dt),
            torch.tensor([[1.0, 0.0]], device=device, dtype=narrow_dt),
            torch.tensor([[1.0, 0.0]], device=device, dtype=narrow_dt),
            torch.tensor([0], device=device),
            verify_against_dense=True,
        )
        assert (not r_nb["top1_cert_exact"]) and r_nb["top1_idx"] == 0, f"B5 {narrow_dt} failed: {r_nb}"
    # Missing meta.route must raise when terminal_readout enabled
    if m_b5.terminal_readout is not None:
        import dataclasses
        meta_no_route = dataclasses.replace(st_b5.meta, route=None)
        try:
            cert_b5.retrieve_until_top1_certified_from_state(m_b5, h_full_b5, meta_no_route, query_pos=-1)
            raise AssertionError("Should reject stripped meta.route when terminal_readout is enabled")
        except ValueError:
            pass
    results["B5_actual_chord_model_parity"] = "PASS (FP32/FP16/BF16, SiLU guard, meta.route guard)"

    # ---- B6: Contradicted q_norm_floor rejected + FP32/FP64 ULP discontinuity enclosed ----
    head_b6 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device)
    mh_b6 = IterativeMultiHopSemanticModule(head_b6, max_hops=2, activation="relu")
    with torch.no_grad():
        head_b6.wq.weight.fill_(1.0)
        mh_b6.hop_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device))
        mh_b6.hop_in.bias.fill_(-0.5)
        mh_b6.hop_out.weight.fill_(2.0 ** -25)
    try:
        mh_b6.compute_multihop_error_cert([0.0002, 0.0], q_norm_floor=1.0, observed_q_pre_norms=[0.5, 0.0001])
        raise AssertionError("Should reject contradicted q_norm_floor=1.0")
    except ValueError:
        pass
    # FP32 ULP discontinuity (actual 5.96e-8 enclosed by e_H & e_H_dynamic when h_norm_bound & n_records provided!)
    c_b6_32 = mh_b6.compute_multihop_error_cert(
        [2.0 ** -24, 0.0], h_norm_bound=1.0, m_v=1.0, r_k=1.0, taus=[1.0], n_records=2, work_dtype=torch.float32
    )
    assert c_b6_32["e_H"] >= 5.960464477539063e-8, f"B6 FP32 ULP not enclosed: {c_b6_32['e_H']}"
    c_b6_64 = mh_b6.compute_multihop_error_cert(
        [2.0 ** -53, 0.0], h_norm_bound=1.0, m_v=1.0, r_k=1.0, taus=[1.0], n_records=2, work_dtype=torch.float64
    )
    assert c_b6_64["e_H"] >= 1.1102230246251565e-16, f"B6 FP64 ULP not enclosed: {c_b6_64['e_H']}"
    results["B6_floor_and_ulp_discontinuity"] = "PASS (contradicted floor rejected; FP32/FP64 ULP enclosed)"

    # ---- B7: Nonfinite propagation (fp64 + custom), invisible NaN isolation, zero-query grad, zero-query ball cert ----
    head_b7 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2, init_tau=1.0).to(device=device)
    mh_b7 = IterativeMultiHopSemanticModule(head_b7, max_hops=2, activation="silu")
    with torch.no_grad():
        head_b7.fusion_out.weight.fill_(0.1)
        mh_b7.hop_out.weight.fill_(0.1)
    # Invisible NaN payload must NOT poison FP64 dense retrieval!
    q_b7 = torch.tensor([[[[1.0, 0.0]]]], device=device, dtype=D)
    k_b7 = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]], device=device, dtype=D)
    v_b7 = torch.tensor([[[[1.0, 0.0]], [[float("nan"), 0.0]]]], device=device, dtype=D)
    vis_b7 = torch.tensor([[[True, False]]], device=device)
    r_b7_64, _, bad_b7 = _dense_retrieve_fp64(q_b7, k_b7, v_b7, vis_b7, head_b7.log_tau, head_b7.null_logit)
    assert (not bool(bad_b7.any().item())) and bool(torch.isfinite(r_b7_64).all().item()), f"B7 invisible NaN leaked: {r_b7_64}, {bad_b7}"
    # Visible NaN rail MUST propagate as NaN in BOTH fp64=True and custom retrieve_fn!
    ids_b7 = torch.tensor([[1, 2]], device=device)
    meta_b7 = v66.make_pure_text_meta(ids_b7, compute_route=False)
    h_b7 = torch.tensor([[[float("nan"), 0.0], [1.0, 0.0]]], device=device)
    out_b7_64, _ = mh_b7(h_b7, meta_b7, positions=-1, mode="dense", fp64=True)
    assert bool(torch.isnan(out_b7_64).all().item()), f"B7 fp64 accepted visible NaN: {out_b7_64}"
    out_b7_cust, _ = mh_b7(
        h_b7, meta_b7, positions=-1,
        retrieve_fn=lambda q, km, vm, vis, hi: head_b7.retrieve_dense(q, km, vm, vis, need_weights=False)[0],
    )
    assert bool(torch.isnan(out_b7_cust).all().item()), f"B7 custom retrieve_fn accepted visible NaN: {out_b7_cust}"
    # Zero-query batch row backward must NOT poison shared parameter grads!
    mh_b7.zero_grad(set_to_none=True)
    h_zq = torch.tensor([[[0.0, 0.0]], [[1.0, 0.5]]], device=device, dtype=D)
    k_zq = torch.ones((2, 2, 1, 2), device=device, dtype=D)
    v_zq = torch.ones((2, 2, 1, 2), device=device, dtype=D)
    vis_zq = torch.ones((2, 1, 2), device=device, dtype=torch.bool)
    r_zq, _, _ = mh_b7.retrieve_multihop(h_zq, k_zq, v_zq, vis_zq, mode="dense", max_hops=2, fp64=True)
    r_zq[1].pow(2).sum().backward()
    assert bool(torch.isfinite(head_b7.wq.weight.grad).all().item())
    assert bool(torch.isfinite(mh_b7.hop_out.weight.grad).all().item())
    # Exactly zero query in retrieve_multihop_ball_certified must succeed cleanly (no ValueError)!
    idx_zq = build_bound_visual_index(k_zq[0, :, 0, :], v_zq[0, :, 0, :], torch.tensor([0, 0], device=device))
    out_zq_ball = mh_b7.retrieve_multihop_ball_certified(
        torch.zeros(2, device=device, dtype=D), [idx_zq], verify_against_dense=True
    )
    assert out_zq_ball["ball_cert_valid"]
    results["B7_nonfinite_and_zero_query"] = "PASS (visible/invisible NaN, fp64/custom, zero-query grad & ball cert)"

    # ---- B8: FP64 input preservation & FP16 [40000, 40000] Step-0 equivalence ----
    head_b8_64 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=D)
    mh_b8_64 = IterativeMultiHopSemanticModule(head_b8_64, max_hops=2)
    with torch.no_grad():
        head_b8_64.wq.weight.copy_(torch.tensor([[1.0, -1.0], [0.0, 0.0]], device=device, dtype=D))
        head_b8_64.fusion_out.weight.fill_(0.5)
    meta_b8 = v66.make_pure_text_meta(torch.tensor([[1]], device=device), compute_route=False)
    h_b8_in = torch.tensor([[[1.0 + 2.0 ** -30, 1.0]]], device=device, dtype=D)
    with torch.no_grad():
        o_v66_64, _ = head_b8_64(h_b8_in, meta_b8, mode="dense")
        o_mh_64, _ = mh_b8_64(h_b8_in, meta_b8, mode="dense", fp64=False)
    assert torch.equal(o_v66_64, o_mh_64), f"B8 FP64 narrowing diff: {o_v66_64} vs {o_mh_64}"
    head_b8_16 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=torch.float16)
    mh_b8_16 = IterativeMultiHopSemanticModule(head_b8_16, max_hops=2)
    with torch.no_grad():
        mh_b8_16.hop_in.weight.fill_(1.0)
        h_b8_16 = torch.tensor([[[40000.0, 40000.0]]], device=device, dtype=torch.float16)
        o_v66_16, _ = head_b8_16(h_b8_16, meta_b8, mode="dense")
        o_mh_16, _ = mh_b8_16(h_b8_16, meta_b8, mode="dense")
    assert torch.equal(o_v66_16, o_mh_16), f"B8 FP16 Step-0 overflow: {o_v66_16} vs {o_mh_16}"
    results["B8_step0_fp64_fp16_parity"] = "PASS (exact bitwise parity for FP64 & FP16 40000)"

    # ---- B9: Numerical pre-halt guard, stateful fixed-point, & per-row frozen aux ----
    head_b9 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device)
    mh_b9 = IterativeMultiHopSemanticModule(head_b9, max_hops=3, activation="relu")
    with torch.no_grad():
        head_b9.wq.weight.fill_(1.0)
        mh_b9.hop_in.weight.zero_()
        mh_b9.hop_in.bias.fill_(1.0)
        mh_b9.hop_out.weight.fill_(1.0)  # Constant +1 state increment!
    k_b9 = torch.ones((1, 1, 1, 1), device=device)
    v_b9 = torch.ones((1, 1, 1, 1), device=device)
    vis_b9 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    with torch.no_grad():
        # Stateful with require_state_convergence=True must NOT stop at hop 1/2 for h=-1.5 (+1 -> -0.5 -> +0.5)!
        r_b9_st, _, aux_b9_st = mh_b9.retrieve_multihop(
            torch.tensor([[[-1.5]]], device=device), k_b9, v_b9, vis_b9,
            max_hops=3, halt_tol=0.0, require_state_convergence=True, return_aux=True,
        )
    assert aux_b9_st["hops_executed"] == 3 and float(r_b9_st.item()) > 0.7, f"B9 stateful halt failed: {r_b9_st}, {aux_b9_st}"
    # Mixed-batch per-row frozen aux: row 0 halts at hop 2, row 1 runs to hop 3 -> row 0 keeps hop-2 weights!
    with torch.no_grad():
        mh_b9.hop_in.weight.copy_(torch.tensor([[1.0, 0.0]], device=device))
        mh_b9.hop_in.bias.fill_(0.0)
        mh_b9.hop_out.weight.fill_(1.0)
        h_mix = torch.tensor([[[-2.0]], [[0.5]]], device=device)  # Row 0: relu(-2)=0 -> fixed! Row 1: grows!
        k_mix = torch.tensor([[[[1.0]], [[-1.0]]], [[[1.0]], [[-1.0]]]], device=device)
        v_mix = torch.tensor([[[[1.0]], [[0.0]]], [[[1.0]], [[0.0]]]], device=device)
        vis_mix = torch.ones((2, 1, 2), device=device, dtype=torch.bool)
        _, _, aux_mix = mh_b9.retrieve_multihop(
            h_mix, k_mix, v_mix, vis_mix, max_hops=3, halt_tol=1e-6, return_aux=True,
        )
        _, _, aux_h1 = mh_b9.retrieve_multihop(
            h_mix, k_mix, v_mix, vis_mix, max_hops=1, return_aux=True,
        )
    assert torch.equal(aux_mix["weights"][0], aux_h1["weights"][0]), "B9 mixed-batch aux overwritten!"
    results["B9_halt_tol_and_mixed_aux"] = "PASS (stateful fixed-point & per-row frozen aux)"

    # ---- B10: Weight cache invalidation (.data, .half, module replace, inference_mode) ----
    m_b10 = _make_trained_scale_chord_v67(vocab=8, dim=16, k_reads=1, d_mem=8, fusion_out_std=0.0, seed=1010, device=device)
    c_b10 = OutputLogitCertifier(m_b10)
    assert c_b10.L_fus == 0.0
    m_b10.semantic_head.fusion_out.weight.data.fill_(1.0)
    c_b10._ensure_fresh()
    assert c_b10.L_fus > 0.0, "B10 failed to detect .data mutation!"
    m_b10.half()
    c_b10._ensure_fresh()
    assert c_b10._raw_snapshots[0].dtype == torch.float16, "B10 failed to detect .half()!"
    new_hd = nn.Linear(16, 8, bias=False).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        new_hd.weight.fill_(2.0)
    m_b10.head = new_hd
    c_b10._ensure_fresh()
    assert c_b10.lm_head is new_hd, "B10 failed to detect model.head replacement!"
    with torch.inference_mode():
        h_im = m67.SemanticEvidenceHeadV67(rail_dim=8, fine_dim=8, k_reads=1, d_mem=4).to(device)
        lm_im = nn.Linear(8, 4, bias=False).to(device)
        c_im = OutputLogitCertifier(h_im, lm_head=lm_im)
        c_im_res = c_im.certify_logits(
            torch.zeros(4, device=device), 0.1,
            h_sel=torch.zeros(8, device=device), r_approx=torch.zeros((1, 4), device=device),
        )
        assert c_im_res["numerical_enclosure_verified"] and math.isfinite(c_im_res["eps_logit_linf"])
    results["B10_cache_invalidation"] = "PASS (.data, .half, head replace, inference_mode)"

    # ---- B11: Stale prebuilt index rejected + config mismatch rejected + Tier-0/1/2 parity with rails ----
    h_b11 = m67.SemanticEvidenceHeadV67(rail_dim=4, fine_dim=4, k_reads=1, d_mem=4).to(device=device, dtype=D)
    lm_b11 = nn.Linear(4, 4, bias=False).to(device=device, dtype=D)
    c_b11 = OutputLogitCertifier(h_b11, lm_head=lm_b11, target_mode="fp64")
    k_11 = torch.eye(4, device=device, dtype=D)
    v_11_pos = torch.ones((4, 4), device=device, dtype=D) * 0.5
    v_11_neg = -v_11_pos
    tids_11 = torch.tensor([0, 0, 1, 1], device=device)
    idx_11 = build_bound_visual_index(k_11, v_11_pos, tids_11, use_first_order=False)
    try:
        c_b11.retrieve_until_top1_certified(
            torch.ones(4, device=device, dtype=D), k_11, v_11_neg, tids_11,
            prebuilt_indices=[idx_11], use_first_order=False,
        )
        raise AssertionError("B11 failed to reject stale prebuilt index!")
    except ValueError:
        pass
    try:
        c_b11.retrieve_until_top1_certified(
            torch.ones(4, device=device, dtype=D),
            prebuilt_indices=[idx_11], use_first_order=True, low_rank=2,
        )
        raise AssertionError("B11 failed to reject config mismatch on prebuilt index!")
    except ValueError:
        pass
    # True zero-scan lazy call with prebuilt_indices ONLY (k_v7=v=tile_ids=None) — verified with _RaiseOnAccessList on registered bound index (Adv #5 + R3-B2!)
    class _RaiseOnAccessList(list):
        def __getitem__(self, item):
            raise AssertionError(f"Fine record list __getitem__({item!r}) accessed during zero-scan Tier-0/Tier-1 lazy query!")

        def __iter__(self):
            raise AssertionError("Fine record list __iter__ accessed during zero-scan Tier-0/Tier-1 lazy query!")

        def __len__(self):
            raise AssertionError("Fine record list __len__ accessed during zero-scan Tier-0/Tier-1 lazy query!")

    with torch.no_grad():
        lm_b11_sep = nn.Linear(4, 4, bias=False).to(device=device, dtype=D)
        lm_b11_sep.weight.zero_()
        lm_b11_sep.weight[0, 0] = 100.0
    c_b11_sep = OutputLogitCertifier(h_b11, lm_head=lm_b11_sep, target_mode="fp64")
    idx_11_trap = build_bound_visual_index(k_11, v_11_pos, tids_11, use_first_order=False)
    idx_11_trap["fine_k"] = _RaiseOnAccessList(idx_11_trap["fine_k"])
    idx_11_trap["fine_v"] = _RaiseOnAccessList(idx_11_trap["fine_v"])
    idx_11_trap["fine_w"] = _RaiseOnAccessList(idx_11_trap["fine_w"])
    idx_11_trap["fine_log_w"] = _RaiseOnAccessList(idx_11_trap["fine_log_w"])
    # Test BOTH forced Tier 0 (allow_tier0=True) AND forced Tier 1 (allow_tier0=False) with ZERO fine access!
    r_zscan_t0 = c_b11_sep.retrieve_until_top1_certified(
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=D),
        prebuilt_indices=[idx_11_trap], allow_tier0=True, verify_against_dense=False,
    )
    assert r_zscan_t0["top1_cert_exact"] and r_zscan_t0["n_tiles_opened"] == 0 and r_zscan_t0["n_records_read"] == 0
    r_zscan_t1 = c_b11_sep.retrieve_until_top1_certified(
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=D),
        prebuilt_indices=[idx_11_trap], allow_tier0=False, verify_against_dense=False,
    )
    assert r_zscan_t1["top1_cert_exact"] and r_zscan_t1["n_tiles_opened"] == 0 and r_zscan_t1["n_records_read"] == 0
    r_lazy_only = c_b11.retrieve_until_top1_certified(
        torch.ones(4, device=device, dtype=D), prebuilt_indices=[idx_11], verify_against_dense=True
    )
    assert r_lazy_only["all_certs_valid"]
    # Tier-0 analytical parity with rails vs Adaptive3TierVisualMemory & dense oracle
    rk_11 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=D)
    rv_11 = torch.tensor([[0.2, 0.1, 0.0, 0.0]], device=device, dtype=D)
    q_11 = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=D)
    q_ref_t0 = V.query(idx_11, q_11, tau=1.0, u=1.0, m_bound=2.0, eps_tol=1e9, allow_tier0=True, rail_k=rk_11, rail_v=rv_11)
    y_or_t0 = _stable_dense_oracle_fp64(idx_11, q_11, tau=1.0, u=1.0, rail_k=rk_11, rail_v=rv_11)
    st_t0 = _Lazy3TierHeadStepper(idx_11, q_11, tau=1.0, u=1.0, m_bound=2.0, rail_k=rk_11, rail_v=rv_11)
    y_t0, c_t0 = st_t0.eval_tier0()
    assert float(torch.linalg.vector_norm(y_t0 - q_ref_t0["output"]).item()) < 1e-14
    assert float(torch.linalg.vector_norm(y_t0 - y_or_t0).item()) <= c_t0
    assert abs(c_t0 - q_ref_t0["tier0_cert_l2"]) < 1e-10
    results["B11_bound_indices_lazy_tier0"] = "PASS (stale/config rejected, _RaiseOnAccessList zero-scan & Tier-0+rail parity)"

    # ---- B12: Fresh default RNG, distinct_labels & balanced_complete checks, no leaked hop2_mem_idx ----
    b12_a = sample_two_hop_chain_batch(8, n_chains=8, n_classes=8, d_mem=32)
    b12_b = sample_two_hop_chain_batch(8, n_chains=8, n_classes=8, d_mem=32)
    assert not torch.equal(b12_a["h_query"], b12_b["h_query"]), "B12 repeated identical batches without seed!"
    assert "hop2_mem_idx" not in b12_a and "diagnostics" not in b12_a, "B12 leaked hop2_mem_idx!"
    try:
        sample_two_hop_chain_batch(4, n_chains=10, n_classes=8, d_mem=32, distinct_labels=True)
        raise AssertionError("B12 should reject n_chains > n_classes when distinct_labels=True")
    except ValueError:
        pass
    try:
        sample_two_hop_chain_batch(4, n_chains=4, n_classes=8, d_mem=32, distinct_labels=True, balanced_complete=True)
        raise AssertionError("R2-B11 should reject n_chains != n_classes when balanced_complete=True")
    except ValueError:
        pass
    results["B12_two_hop_generator_guards"] = "PASS (fresh RNG, balanced_complete, split subspaces, no leaked indices)"

    # ---- B13: Underestimated r_k rejected, negative outward_eps rejected, 1e-200 underflow safe ----
    try:
        certify_query_ball_retrieval_head(
            idx1, torch.tensor([0.0], device=device, dtype=D), 1.0,
            tau=1.0, u=1.0, m_bound=1.0, all_open=True, r_k=0.0,
        )
        raise AssertionError("B13 should reject underestimated r_k=0.0")
    except ValueError:
        pass
    try:
        mh_b6.compute_multihop_error_cert([1.0], outward_eps=-1.0)
        raise AssertionError("B13 should reject outward_eps=-1.0")
    except ValueError:
        pass
    eps_u, h_u = c_b11.bound_hidden_error([1e-200])
    assert eps_u >= 1e-200 and eps_u > 0.0, f"B13 underflowed 1e-200 to {eps_u}"
    results["B13_input_validation_and_hypot"] = f"PASS (r_k/outward_eps guarded, hypot(1e-200)={eps_u:.3e})"

    # ---- Part6-B1: Mixed-precision FP16 hidden state + FP32 weights narrowing discontinuity ----
    head_p6b1 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=torch.float32)
    lm_p6b1 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        head_p6b1.wq.weight.fill_(1.0)
        head_p6b1.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=torch.float32))
        head_p6b1.fusion_in.bias.zero_()
        head_p6b1.fusion_out.weight.fill_(1.0)
        lm_p6b1.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float32))
        lm_p6b1.bias.copy_(torch.tensor([1.0 + 2.0 ** -11, 0.0], device=device, dtype=torch.float32))
    cert_p6b1 = OutputLogitCertifier(head_p6b1, lm_head=lm_p6b1, target_mode="model")
    # Run WITHOUT verify_against_dense first (lazy execution path!)
    res_p6b1_lazy = cert_p6b1.retrieve_until_top1_certified(
        torch.tensor([1.0], device=device, dtype=torch.float16),
        torch.tensor([[0.01], [-0.01]], device=device, dtype=torch.float32),
        torch.tensor([[0.003], [-0.00009]], device=device, dtype=torch.float32),
        torch.tensor([0, 0], device=device),
        q=torch.tensor([1.0], device=device, dtype=torch.float32),
        taus=[1.0], us=[1.0], allow_tier0=True, verify_against_dense=False,
    )
    res_p6b1_ver = cert_p6b1.retrieve_until_top1_certified(
        torch.tensor([1.0], device=device, dtype=torch.float16),
        torch.tensor([[0.01], [-0.01]], device=device, dtype=torch.float32),
        torch.tensor([[0.003], [-0.00009]], device=device, dtype=torch.float32),
        torch.tensor([0, 0], device=device),
        q=torch.tensor([1.0], device=device, dtype=torch.float32),
        taus=[1.0], us=[1.0], allow_tier0=True, verify_against_dense=True,
    )
    assert res_p6b1_ver["all_certs_valid"], f"Part6-B1 cert invalid: {res_p6b1_ver}"
    assert (not res_p6b1_lazy["top1_cert_exact"]) or (res_p6b1_lazy["top1_idx"] == res_p6b1_ver["exact_top1_idx"]), (
        f"Part6-B1 lazy false top1 cert: lazy={res_p6b1_lazy['top1_idx']}, exact={res_p6b1_ver['exact_top1_idx']}"
    )
    results["Part6_B1_mixed_prec_h_out"] = (
        f"PASS (lazy_cert={res_p6b1_lazy['top1_cert_exact']}, act_linf={res_p6b1_ver['actual_linf']:.6f} <= {res_p6b1_ver['cert']['eps_logit_linf']:.6f})"
    )

    # ---- Part6-B2: Underflow at q=(1e-170,0), tau=1e170 + dual tiny-key 2-hop + subnormal omega + tau=1e18/1e-200 ----
    k_p6b2 = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], device=device, dtype=D)
    v_p6b2 = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], device=device, dtype=D)
    idx_p6b2 = build_bound_visual_index(k_p6b2, v_p6b2, torch.tensor([0, 0], device=device))
    q_tiny = torch.tensor([1e-170, 0.0], device=device, dtype=D)
    r_p6b2 = certify_query_ball_retrieval_head(
        idx_p6b2, q_tiny, 0.0, tau=1e170, u=1.0, m_bound=1.0, opened_tiles=set(), r_k=1.0
    )
    y_ex_p6b2 = _stable_dense_oracle_fp64(idx_p6b2, q_tiny, tau=1e170, u=1.0)
    err_p6b2 = _safe_norm_scalar_fp64(r_p6b2["output"] - y_ex_p6b2)
    assert err_p6b2 <= r_p6b2["cert_ball_l2"], f"Part6-B2 tiny-q failed: {err_p6b2} > {r_p6b2['cert_ball_l2']}"

    # Dual tiny-key 2-hop
    k_tk = torch.tensor([[1e-170, 0.0], [-1e-170, 0.0]], device=device, dtype=D)
    idx_tk = build_bound_visual_index(k_tk, v_p6b2, torch.tensor([0, 0], device=device))
    head_tk = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2, init_tau=1.0).to(device=device, dtype=D)
    mh_tk = IterativeMultiHopSemanticModule(head_tk, max_hops=2, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        head_tk.wq.weight.copy_(torch.eye(2, device=device, dtype=D))
        mh_tk.hop_in.weight.zero_()
        mh_tk.hop_in.weight[0, 2] = 1.0
        mh_tk.hop_out.weight.zero_()
        mh_tk.hop_out.weight[0, 0] = 0.5
    out_tk = mh_tk.retrieve_multihop_ball_certified(
        torch.tensor([1.0, 0.0], device=device, dtype=D), [idx_tk],
        taus=[1e170], us=[1.0], eps_tol=1e9, verify_against_dense=True,
    )
    assert out_tk["ball_cert_valid"] and out_tk["naive_cert_valid"], f"Part6-B2 dual tiny-key 2-hop failed: {out_tk}"

    # Subnormal positive priors omega=5e-324 with tau=0
    idx_sub = build_bound_visual_index(
        torch.tensor([[0.0]], device=device, dtype=D),
        torch.tensor([[0.5]], device=device, dtype=D),
        torch.tensor([0], device=device),
        omega=torch.tensor([5e-324], device=device, dtype=D),
    )
    st_sub = _Lazy3TierHeadStepper(idx_sub, torch.tensor([1.0], device=device, dtype=D), tau=0.0, u=5e-324, m_bound=1.0)
    y_sub0, c_sub0 = st_sub.eval_tier0()
    y_sub1, c_sub1 = st_sub.init_tier1()
    assert abs(float(y_sub0.item()) - 0.25) < 1e-14 and abs(float(y_sub1.item()) - 0.25) < 1e-14, (
        f"Part6-B2 subnormal prior failed: y0={y_sub0.item()}, y1={y_sub1.item()}"
    )

    # Extreme tau=1e18 (2 tiles, no log(2) absorption) & tau=1e-200, q=1e-200 (no domain error)
    idx_1e18 = build_bound_visual_index(
        torch.tensor([[1.0], [1.0]], device=device, dtype=D),
        torch.tensor([[1.0], [1.0]], device=device, dtype=D),
        torch.tensor([0, 1], device=device),
    )
    st_1e18 = _Lazy3TierHeadStepper(idx_1e18, torch.tensor([1.0], device=device, dtype=D), tau=1e18, u=1.0, m_bound=1.0)
    y18_0, _ = st_1e18.eval_tier0()
    y18_1, _ = st_1e18.init_tier1()
    st_1e18.open_next_tile()
    y18_2, _, _ = st_1e18.open_next_tile()
    assert abs(float(y18_0.item()) - 1.0) < 1e-14 and abs(float(y18_1.item()) - 1.0) < 1e-14 and abs(float(y18_2.item()) - 1.0) < 1e-14
    st_1e200 = _Lazy3TierHeadStepper(idx_p6b2, torch.tensor([1e-200, 0.0], device=device, dtype=D), tau=1e-200, u=1.0, m_bound=1.0)
    _, c200_0 = st_1e200.eval_tier0()
    _, c200_1 = st_1e200.init_tier1()
    assert math.isfinite(c200_0) and c200_0 > 0.0 and math.isfinite(c200_1) and c200_1 > 0.0
    results["Part6_B2_extreme_scale_and_subnormal"] = "PASS (q=1e-170/tau=1e170, dual tiny-k 2-hop, omega=5e-324, tau=1e18 & 1e-200)"

    # ---- Part6-B3: FP64 row-norm underflow (W_in_r=1e-170, W_out=1e90, W_head=1e80) ----
    head_p6b3 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=2, init_tau=1.0).to(device=device, dtype=D)
    lm_p6b3 = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        head_p6b3.fusion_in.weight.zero_()
        head_p6b3.fusion_in.weight[0, 1] = 1e-170
        head_p6b3.fusion_in.bias.zero_()
        head_p6b3.fusion_out.weight.zero_()
        head_p6b3.fusion_out.weight[0, 0] = 1e90
        lm_p6b3.weight.copy_(torch.tensor([[0.0], [1e80]], device=device, dtype=D))
        lm_p6b3.bias.copy_(torch.tensor([0.25, 0.0], device=device, dtype=D))
    cert_p6b3 = OutputLogitCertifier(head_p6b3, lm_head=lm_p6b3, target_mode="fp64")
    h_p6b3 = torch.zeros(1, device=device, dtype=D)
    ra_p6b3 = torch.zeros((1, 2), device=device, dtype=D)
    re_p6b3 = torch.tensor([[1.0, 0.0]], device=device, dtype=D)
    za_p6b3, _, pre_p6b3 = cert_p6b3.eval_fused_logits_fp64(h_p6b3, ra_p6b3, return_pre_act=True)
    ze_p6b3, _ = cert_p6b3.eval_fused_logits_fp64(h_p6b3, re_p6b3)
    c_p6b3 = cert_p6b3.certify_logits(za_p6b3, 1.0, z_exact=ze_p6b3, h_sel=h_p6b3, r_approx=ra_p6b3, pre_act=pre_p6b3)
    assert c_p6b3["all_certs_valid"] and (not c_p6b3["top1_cert_exact"]) and c_p6b3["eps_logit_linf"] >= 0.5, (
        f"Part6-B3 row-norm underflow failed: {c_p6b3}"
    )
    results["Part6_B3_fp64_rownorm_underflow"] = f"PASS (actual={c_p6b3['actual_linf']:.4f} <= cert={c_p6b3['eps_logit_linf']:.4f}, top1_cert=False)"

    # ---- Part6-B4: Full-open dense_oracle cancellation k=(1,0), v=(1,0), omega=(2e-16,1), tau=40, u=1 ----
    idx_p6b4 = build_bound_visual_index(
        torch.tensor([[1.0], [0.0]], device=device, dtype=D),
        torch.tensor([[1.0], [0.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
        omega=torch.tensor([2e-16, 1.0], device=device, dtype=D),
    )
    y_true_p6b4 = (2e-16 * math.exp(40.0)) / (2.0 + 2e-16 * math.exp(40.0))
    y_or_p6b4 = _stable_dense_oracle_fp64(idx_p6b4, torch.tensor([1.0], device=device, dtype=D), tau=40.0, u=1.0)
    r_p6b4 = certify_query_ball_retrieval_head(
        idx_p6b4, torch.tensor([1.0], device=device, dtype=D), 0.0, tau=40.0, u=1.0, m_bound=1.0, all_open=True
    )
    assert abs(float(y_or_p6b4.item()) - y_true_p6b4) < 1e-14, f"Part6-B4 oracle inaccurate: {y_or_p6b4.item()} vs {y_true_p6b4}"
    assert _safe_norm_scalar_fp64(r_p6b4["output"] - y_or_p6b4) <= r_p6b4["cert_ball_l2"]
    # Also test 2-hop full-open on the exact same tile!
    out_p6b4_2h = mh_b2.retrieve_multihop_ball_certified(
        torch.tensor([1.0], device=device, dtype=D), [idx_p6b4],
        taus=[40.0], us=[1.0], eps_tol=0.0, all_open_after_hop1=True, verify_against_dense=True,
    )
    assert out_p6b4_2h["ball_cert_valid"] and out_p6b4_2h["naive_cert_valid"], f"Part6-B4 2-hop failed: {out_p6b4_2h}"
    results["Part6_B4_oracle_cancellation"] = f"PASS (stable_oracle={float(y_or_p6b4.item()):.12f}, exact={y_true_p6b4:.12f}, 2-hop valid)"

    # ---- Extra red-team regressions: B1 rail-only, A1 rail-only Jacobian, A3 eps_layout (tensor & list!), A3 pole-free _gamma ----
    idx_emp = build_bound_visual_index(
        torch.empty((0, 1), device=device, dtype=D),
        torch.empty((0, 1), device=device, dtype=D),
        torch.empty((0,), device=device, dtype=torch.long),
    )
    rk_e = torch.tensor([[1.0]], device=device, dtype=D)
    rv_e = torch.tensor([[1.0]], device=device, dtype=D)
    r_rail_sat = certify_query_ball_retrieval_head(
        idx_emp, torch.tensor([1.0], device=device, dtype=D), 1.0, tau=40.0, u=1.0, m_bound=1.0, rail_k=rk_e, rail_v=rv_e
    )
    y_rail_ex = _stable_dense_oracle_fp64(idx_emp, torch.tensor([0.0], device=device, dtype=D), tau=40.0, u=1.0, rail_k=rk_e, rail_v=rv_e)
    assert _safe_norm_scalar_fp64(r_rail_sat["output"] - y_rail_ex) <= r_rail_sat["cert_ball_l2"]
    jac_rail = compute_local_softmax_jacobian(
        torch.tensor([1.0], device=device, dtype=D),
        torch.empty((0, 1), device=device, dtype=D),
        torch.empty((0, 1), device=device, dtype=D),
        tau=1.0, u=1.0, rail_k=rk_e, rail_v=rv_e,
    )
    assert abs(jac_rail["spectral_norm"] - (math.exp(1.0) / ((1.0 + math.exp(1.0)) ** 2))) < 1e-14
    # Pole-free _gamma check at n * u >= 1 (A3!)
    g_pole = _gamma(1000, 2.0 ** -8)
    assert math.isfinite(g_pole) and g_pole > 10.0, f"Pole-free _gamma failed: {g_pole}"
    # A3 + R2-B13: eps_layout ambiguity check for BOTH tensor AND Python list
    h_a3 = m67.SemanticEvidenceHeadV67(rail_dim=4, fine_dim=4, k_reads=2, d_mem=2).to(device=device, dtype=D)
    lm_a3 = nn.Linear(4, 3, bias=False).to(device=device, dtype=D)
    c_a3 = OutputLogitCertifier(h_a3, lm_head=lm_a3, target_mode="fp64")
    z_a3 = torch.zeros((2, 3), device=device, dtype=D)
    for ambig_eps in (torch.tensor([0.1, 0.2], dtype=D), [0.1, 0.2]):
        try:
            c_a3.certify_logits(z_a3, ambig_eps, assume_exact_real_eval=True, eps_layout="auto")
            raise AssertionError(f"Should reject ambiguous eps_r={ambig_eps!r} under eps_layout='auto'")
        except ValueError:
            pass
        r_pi = c_a3.certify_logits(z_a3, ambig_eps, assume_exact_real_eval=True, eps_layout="per_item")
        assert abs(r_pi["per_item"][0]["eps_r"] - 0.1) < 1e-12 and abs(r_pi["per_item"][1]["eps_r"] - 0.2) < 1e-12
    results["A1_A3_and_rail_extras"] = "PASS (rail-only B1 & Jacobian, pole-free _gamma, tensor+list eps_layout)"

    return results


def _run_astra_r2_b1_b16_regressions(device: torch.device) -> dict[str, str]:
    """Permanent regression suite reproducing ALL 16 Astra Round-2 blockers (`R2-B1`–`R2-B16`) + `A2`/`A5`!"""
    D = torch.float64
    results: dict[str, str] = {}

    # ---- R2-B1: Exact 32-row batched ChordV67.read GEMM vs GEMV flip + autocast + include_rail=False ----
    m_r1 = _make_trained_scale_chord_v67(vocab=8, dim=16, k_reads=1, d_mem=8, fusion_out_std=0.0, seed=555, device=device)
    with torch.no_grad():
        m_r1.norm_f.weight[0] = 0.0
        st_r1 = m_r1.states(torch.tensor([[1]] * 32, device=device))
        h_r1 = m_r1.norm_f((st_r1.u + st_r1.v) * 0.5)
        x_r1 = h_r1[0, 0]
        a_r1 = m_r1.semantic_head
        m_r1.head = nn.Linear(16, 8, bias=False).to(device)
        m_r1.head.weight.zero_()
        m_r1.head.weight[0, 0] = -1.0
        m_r1.head.weight[1, 0] = 1.0
        a_r1.null_logit.zero_()
        a_r1.log_tau.fill_(4.0)
        a_r1.wq.weight.zero_()
        a_r1.wk_rail.weight.zero_()
        a_r1.wv_rail.weight.zero_()
        a_r1.wk_rail.weight[0] = x_r1
        a_r1.wv_rail.weight[0] = x_r1
        w_r1 = torch.ones_like(x_r1)
        w_r1[1] = 0.0
        w_r1[1] = -w_r1.dot(x_r1) / x_r1[1]
        a_r1.wq.weight[0] = w_r1
        a_r1.fusion_in.weight.zero_()
        a_r1.fusion_in.weight[0, 16] = 1.0
        a_r1.fusion_in.bias.zero_()
        a_r1.fusion_in.bias[0] = -0.25
        a_r1.fusion_out.weight.zero_()
        a_r1.fusion_out.weight[0, 0] = 1.0
    c_r1 = OutputLogitCertifier(m_r1, target_mode="model")
    # Test unverified lazy call FIRST (A5!), then compare against actual batched model.read!
    z_actual_r1 = m_r1.read(st_r1, positions=-1, semantic_mode="dense")[0]
    r1_lazy = c_r1.retrieve_until_top1_certified_from_state(
        m_r1, None, None, query_pos=-1, state=st_r1, batch_idx=0, verify_against_dense=False
    )
    assert r1_lazy["top1_idx"] == int(torch.argmax(z_actual_r1).item()), (
        f"R2-B1 GEMM/GEMV mismatch: lazy={r1_lazy['top1_idx']}, actual={int(torch.argmax(z_actual_r1).item())}"
    )
    r1_ver = c_r1.retrieve_until_top1_certified_from_state(
        m_r1, None, None, query_pos=-1, state=st_r1, batch_idx=0, verify_against_dense=True
    )
    assert r1_ver["all_certs_valid"] and r1_ver["model_read_cert_valid"]
    # Active autocast must be rejected in target_mode="model"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        try:
            c_r1.retrieve_until_top1_certified_from_state(m_r1, None, None, query_pos=-1, state=st_r1)
            raise AssertionError("R2-B1 should reject active autocast in target_mode='model'")
        except ValueError:
            pass
    # include_rail=False must be rejected when visible rail memory exists in target_mode="model"
    try:
        c_r1.retrieve_until_top1_certified_from_state(m_r1, None, None, query_pos=-1, state=st_r1, include_rail=False)
        raise AssertionError("R2-B1 should reject include_rail=False with visible rail memory in target_mode='model'")
    except ValueError:
        pass
    results["R2_B1_batched_chord_read_parity"] = (
        f"PASS (32-row GEMM/GEMV top1={r1_lazy['top1_idx']}==actual, model_linf={r1_ver['model_read_actual_linf']:.1e}, autocast/rail guards)"
    )

    # ---- R2-B2: Exact FP16 input-cast subnormal/FTZ propagated THROUGH |W_in| (wi=60000, x=2^-25) ----
    h_r2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=torch.float16)
    lm_r2 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        h_r2.wq.weight.fill_(1.0)
        h_r2.fusion_in.weight.copy_(torch.tensor([[0.0, 60000.0]], device=device, dtype=torch.float16))
        h_r2.fusion_in.bias.zero_()
        h_r2.fusion_out.weight.fill_(1.0)
        lm_r2.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float16))
        lm_r2.bias.copy_(torch.tensor([0.00085, 0.0], device=device, dtype=torch.float16))
    c_r2 = OutputLogitCertifier(h_r2, lm_head=lm_r2, target_mode="model")
    x_r2 = 2.0 ** -25
    r2_lazy = c_r2.retrieve_until_top1_certified(
        torch.tensor([0.0], device=device, dtype=torch.float16),
        torch.tensor([[0.0001], [-0.0001]], device=device, dtype=torch.float32),
        torch.tensor([[4.0 * x_r2], [-1.0001 * x_r2]], device=device, dtype=torch.float32),
        torch.tensor([0, 0], device=device),
        q=torch.tensor([1.0], device=device, dtype=torch.float32),
        taus=[1.0], us=[1.0], verify_against_dense=False,
    )
    r2_ver = c_r2.retrieve_until_top1_certified(
        torch.tensor([0.0], device=device, dtype=torch.float16),
        torch.tensor([[0.0001], [-0.0001]], device=device, dtype=torch.float32),
        torch.tensor([[4.0 * x_r2], [-1.0001 * x_r2]], device=device, dtype=torch.float32),
        torch.tensor([0, 0], device=device),
        q=torch.tensor([1.0], device=device, dtype=torch.float32),
        taus=[1.0], us=[1.0], verify_against_dense=True,
    )
    assert (not r2_lazy["top1_cert_exact"]) or (r2_lazy["top1_idx"] == r2_ver["exact_top1_idx"]), f"R2-B2 lazy false cert: {r2_lazy}"
    assert r2_ver["all_certs_valid"], f"R2-B2 cert invalid: {r2_ver}"
    results["R2_B2_fp16_subnormal_input_cast"] = f"PASS (lazy_cert={r2_lazy['top1_cert_exact']}, opened={r2_lazy['n_tiles_opened']}, valid=True)"

    # ---- R2-B3: Exact local SiLU slope over EXPANDED interval `rho + pre_err` (actual jump = 128.0!) ----
    h_r3 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=torch.float32)
    lm_r3 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        wi_val = 1.5 * (2.0 ** 30)
        h_r3.fusion_in.weight.copy_(torch.tensor([[0.0, wi_val]], device=device, dtype=torch.float32))
        h_r3.fusion_in.bias.copy_(torch.tensor([-(wi_val + 128.0)], device=device, dtype=torch.float32))
        h_r3.fusion_out.weight.fill_(1.0)
        lm_r3.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float32))
        lm_r3.bias.copy_(torch.tensor([1.0, 0.0], device=device, dtype=torch.float32))
    c_r3 = OutputLogitCertifier(h_r3, lm_head=lm_r3, target_mode="model")
    h0_r3 = torch.tensor([0.0], device=device, dtype=torch.float32)
    ra_r3 = torch.tensor([[1.0 + (2.0 ** -24) - 1e-10]], device=device, dtype=D)
    re_r3 = torch.tensor([[1.0 + (2.0 ** -24) + 1e-10]], device=device, dtype=D)
    za_r3, _, pre_64_3 = c_r3.eval_fused_logits_model_dtype(h0_r3, ra_r3, return_pre_act=True)
    ze_r3, _ = c_r3.eval_fused_logits_model_dtype(h0_r3, re_r3)
    cr3_unver = c_r3.certify_logits(za_r3, float((re_r3 - ra_r3).item()), h_sel=h0_r3, r_approx=ra_r3, pre_act=pre_64_3)
    cr3 = c_r3.certify_logits(za_r3, float((re_r3 - ra_r3).item()), z_exact=ze_r3, h_sel=h0_r3, r_approx=ra_r3, pre_act=pre_64_3)
    assert cr3["all_certs_valid"] and cr3["actual_linf"] >= 127.0 and (not cr3_unver["top1_cert_exact"]) and (not cr3_unver["top1_cert_coarse"]), f"R2-B3 failed: {cr3}"
    results["R2_B3_expanded_local_slope"] = f"PASS (actual={cr3['actual_linf']:.2f} <= cert={cr3['eps_logit_linf']:.2f}, top1_cert=False)"

    # ---- R2-B4: U_head = W_head @ W_out underflow at 1e-340 ----
    h_r4 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_r4 = nn.Linear(1, 2, bias=False).to(device=device, dtype=D)
    with torch.no_grad():
        h_r4.fusion_in.weight.copy_(torch.tensor([[0.0, 1e170]], device=device, dtype=D))
        h_r4.fusion_in.bias.zero_()
        h_r4.fusion_out.weight.fill_(1e-170)
        lm_r4.weight.copy_(torch.tensor([[0.0], [1e-170]], device=device, dtype=D))
    c_r4 = OutputLogitCertifier(h_r4, lm_head=lm_r4, target_mode="fp64")
    za_r4, _, pre_r4 = c_r4.eval_fused_logits_fp64(torch.zeros(1, dtype=D, device=device), torch.zeros((1, 1), dtype=D, device=device), return_pre_act=True)
    ze_r4, _ = c_r4.eval_fused_logits_fp64(torch.zeros(1, dtype=D, device=device), torch.ones((1, 1), dtype=D, device=device))
    cr4 = c_r4.certify_logits(za_r4, 1.0, z_exact=ze_r4, h_sel=torch.zeros(1, dtype=D, device=device), r_approx=torch.zeros((1, 1), dtype=D, device=device), pre_act=pre_r4)
    assert cr4["all_certs_valid"] and cr4["eps_logit_linf"] >= 1e-170 and (not cr4["top1_cert_exact"]), f"R2-B4 failed: {cr4}"
    results["R2_B4_u_head_underflow"] = f"PASS (actual={cr4['actual_linf']:.2e} <= cert={cr4['eps_logit_linf']:.2e})"

    # ---- R2-B5: Missing (h_sel, r_approx) fails closed instead of unsound heuristic ----
    h_r5 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=D)
    lm_r5 = nn.Linear(2, 2, bias=False).to(device=device, dtype=D)
    with torch.no_grad():
        lm_r5.weight.copy_(torch.tensor([[0.0, 0.0], [1.0, -1.0]], device=device, dtype=D))
    c_r5 = OutputLogitCertifier(h_r5, lm_head=lm_r5, target_mode="fp64")
    cr5_miss = c_r5.certify_logits(torch.tensor([1e-3, 0.0], device=device, dtype=D), 0.0)
    assert math.isinf(cr5_miss["eps_logit_linf"]) and (not cr5_miss["top1_cert_exact"]) and (not cr5_miss["numerical_enclosure_verified"])
    cr5_exp = c_r5.certify_logits(torch.tensor([1e-3, 0.0], device=device, dtype=D), 0.0, eval_roundoff_bound=1e-4)
    assert math.isfinite(cr5_exp["eps_logit_linf"]) and cr5_exp["top1_cert_exact"] and cr5_exp["numerical_enclosure_verified"]
    results["R2_B5_missing_inputs_fail_closed"] = "PASS (omitted inputs -> inf/False; explicit eval_roundoff_bound works)"

    # ---- R2-B6: Compensated jointly-normalized _DDShift (omega=1e±180 tau=746, ratio, shift_up@1e18, 2-tile tau=1e18) ----
    idx_r6a = build_bound_visual_index(
        torch.tensor([[0.0], [1.0]], device=device, dtype=D),
        torch.tensor([[0.0], [1.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
        omega=torch.tensor([1e180, 1e-180], device=device, dtype=D),
    )
    y_r6a = _stable_dense_oracle_fp64(idx_r6a, torch.tensor([1.0], device=device, dtype=D), tau=746.0, u=1.0)
    # Exact high-precision reference: 1e-180 * exp(746) / (1 + 1e180 + 1e-180 * exp(746)) ≈ 9.631268712358534e-37 (Adv #6!)
    expected_r6a = math.exp(746.0 - 360.0 * math.log(10.0))
    assert math.isfinite(float(y_r6a.item())) and abs(float(y_r6a.item()) - expected_r6a) <= 1e-12 * expected_r6a, (
        f"R2-B6 exact value mismatch: {float(y_r6a.item()):.16e} vs {expected_r6a:.16e}"
    )
    rat_r6 = _shifted_ratio(700.0, 1e-200, 0.0, 1e200)
    expected_rat_r6 = math.exp(700.0 - 400.0 * math.log(10.0))
    assert math.isfinite(rat_r6) and abs(rat_r6 - expected_rat_r6) <= 1e-12 * expected_rat_r6, f"R2-B6 ratio failed: {rat_r6} vs {expected_rat_r6}"
    base_r6 = _dd_norm((1e18, 0.0, 1.0))
    sh_r6 = _dd_shift_up(base_r6, 800.0)
    assert abs(_dd_diff(sh_r6[0], sh_r6[1], base_r6[0], base_r6[1]) - 800.0) < 1e-10
    sh_r6_799 = _dd_shift_up(base_r6, 799.0)
    assert abs(_dd_ratio(sh_r6, sh_r6_799) - math.e) < 1e-12
    idx_r6d = build_bound_visual_index(
        torch.tensor([[1.0], [1.0]], device=device, dtype=D),
        torch.tensor([[0.0], [1.0]], device=device, dtype=D),
        torch.tensor([0, 1], device=device),
        omega=torch.tensor([1e-250, 2e-250], device=device, dtype=D),
    )
    y_r6d = _stable_dense_oracle_fp64(idx_r6d, torch.tensor([1.0], device=device, dtype=D), tau=1e18, u=1.0)
    assert abs(float(y_r6d.item()) - (2.0 / 3.0)) < 1e-14, f"R2-B6 2-tile tau=1e18 failed: {y_r6d.item()}"
    st_r6d = _Lazy3TierHeadStepper(idx_r6d, torch.tensor([1.0], device=device, dtype=D), tau=1e18, u=1.0, m_bound=1.0)
    y_r6d_1, c_r6d_1 = st_r6d.init_tier1()
    assert _safe_norm_scalar_fp64(y_r6d_1 - y_r6d) <= c_r6d_1
    results["R2_B6_compensated_dd_shift"] = f"PASS (2-tile tau=1e18={float(y_r6d.item()):.12f}, +800 shift exact)"

    # ---- R2-B7: Subnormal product v=1e-250, w=1e-90, tau=0 ----
    idx_r7 = build_bound_visual_index(
        torch.tensor([[0.0]], device=device, dtype=D),
        torch.tensor([[1e-250]], device=device, dtype=D),
        torch.tensor([0], device=device),
        omega=torch.tensor([1e-90], device=device, dtype=D),
    )
    y_r7_or = _stable_dense_oracle_fp64(idx_r7, torch.tensor([1.0], device=device, dtype=D), tau=0.0, u=1e-90)
    assert abs(float(y_r7_or.item()) - 5e-251) <= 1e-264, f"R2-B7 oracle failed: {y_r7_or.item()}"
    st_r7 = _Lazy3TierHeadStepper(idx_r7, torch.tensor([1.0], device=device, dtype=D), tau=0.0, u=1e-90, m_bound=1e-250)
    y_r7_0, c_r7_0 = st_r7.eval_tier0()
    y_r7_1, c_r7_1 = st_r7.init_tier1()
    assert abs(float(y_r7_0.item()) - 5e-251) <= 1e-264 and abs(float(y_r7_1.item()) - 5e-251) <= 1e-264
    assert _safe_norm_scalar_fp64(y_r7_0 - y_r7_or) <= c_r7_0 and _safe_norm_scalar_fp64(y_r7_1 - y_r7_or) <= c_r7_1
    results["R2_B7_prescaled_v_w_subnormal"] = f"PASS (y={float(y_r7_or.item()):.3e})"

    # ---- R2-B8: Tiny tau=1e-200, k=v=[1, -1] exact expm1 numerator ----
    idx_r8 = build_bound_visual_index(
        torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
        torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
    )
    y_r8_or = _stable_dense_oracle_fp64(idx_r8, torch.tensor([1.0], device=device, dtype=D), tau=1e-200, u=1.0)
    expected_r8 = (2.0 / 3.0) * 1e-200
    assert abs(float(y_r8_or.item()) - expected_r8) <= 1e-214, f"R2-B8 oracle failed: {y_r8_or.item()} vs {expected_r8}"
    st_r8 = _Lazy3TierHeadStepper(idx_r8, torch.tensor([1.0], device=device, dtype=D), tau=1e-200, u=1.0, m_bound=1.0)
    y_r8_1, c_r8_1 = st_r8.init_tier1()
    assert _safe_norm_scalar_fp64(y_r8_1 - y_r8_or) <= c_r8_1
    results["R2_B8_tiny_tau_expm1"] = f"PASS (y={float(y_r8_or.item()):.6e} == exact {expected_r8:.6e})"

    # ---- R2-B9: Multi-hop scale-dependent numerical rounding (exact Astra bias=2^51, h=-2^51 2-hop trajectory!) ----
    h_r9 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_r9 = IterativeMultiHopSemanticModule(h_r9, max_hops=2, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_r9.wq.weight.fill_(1.0)
        mh_r9.hop_in.weight.copy_(torch.tensor([[0.0, 1.18]], device=device, dtype=D))
        mh_r9.hop_in.bias.fill_(2.0 ** 51)
        mh_r9.hop_out.weight.fill_(1.0)
    c_r9_miss = mh_r9.compute_multihop_error_cert([0.0, 0.0], m_v=1.0, r_k=1.0, taus=[1.0], work_dtype=D)
    assert math.isinf(c_r9_miss["e_H"]) and (not c_r9_miss["e_H_geometric_is_sound"]) and (not c_r9_miss["numerical_bound_complete"])
    idx_r9 = build_bound_visual_index(
        torch.tensor([[1.0], [0.98]], device=device, dtype=D),
        torch.tensor([[1.0], [0.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
    )
    out_r9 = mh_r9.retrieve_multihop_ball_certified(
        torch.tensor([-(2.0 ** 51)], device=device, dtype=D),
        [idx_r9], taus=[1.0], us=[1.0], all_open_after_hop1=True, verify_against_dense=True,
    )
    assert out_r9["ball_cert_valid"] and out_r9["naive_cert_valid"] and out_r9["actual_hop_err"] <= out_r9["naive_global_cert"]["e_H_geometric"]
    results["R2_B9_multihop_scale_num_err"] = (
        f"PASS (unbounded->inf, actual={out_r9['actual_hop_err']:.5f} <= ball={out_r9['e_H_ball']:.4f} <= dyn={out_r9['e_H_naive_global']:.4f})"
    )

    # ---- R2-B10: Stale-index paths (int64 2^53+1, raw omega/kv8, prebuilt-only conflict, post-build mutation) ----
    h_r10 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=D)
    lm_r10 = nn.Linear(2, 2, bias=False).to(device=device, dtype=D)
    c_r10 = OutputLogitCertifier(h_r10, lm_head=lm_r10, target_mode="fp64")
    k_10 = torch.eye(2, device=device, dtype=D)
    v_10 = torch.eye(2, device=device, dtype=D)
    t_53a = torch.tensor([2 ** 53, 2 ** 53], device=device, dtype=torch.int64)
    t_53b = torch.tensor([2 ** 53, (2 ** 53) + 1], device=device, dtype=torch.int64)
    idx_53 = build_bound_visual_index(k_10, v_10, t_53a)
    try:
        c_r10.retrieve_until_top1_certified(torch.ones(2, dtype=D, device=device), k_10, v_10, t_53b, prebuilt_indices=[idx_53])
        raise AssertionError("R2-B10 failed to reject 2^53 vs 2^53+1 tile_ids collision!")
    except ValueError:
        pass
    # Prebuilt-only mode rejecting omega
    try:
        c_r10.retrieve_until_top1_certified(
            torch.ones(2, dtype=D, device=device), prebuilt_indices=[idx_53], omega=torch.tensor([1.0, 2.0], dtype=D, device=device)
        )
        raise AssertionError("R2-B10 failed to reject omega in prebuilt-only mode!")
    except ValueError:
        pass
    # Raw unbound index rejecting mismatched omega
    idx_raw10 = vis67.Adaptive3TierVisualMemory.build_index(k_10, v_10, torch.tensor([0, 0], device=device), omega=torch.tensor([1.0, 1.0], dtype=D, device=device))
    try:
        c_r10.retrieve_until_top1_certified(
            torch.ones(2, dtype=D, device=device), k_10, v_10, torch.tensor([0, 0], device=device),
            omega=torch.tensor([1.0, 5.0], dtype=D, device=device), prebuilt_indices=[idx_raw10]
        )
        raise AssertionError("R2-B10 failed to reject mismatched omega on raw index!")
    except ValueError:
        pass
    # Mutated Tier-1 summary rejected
    idx_mut = build_bound_visual_index(k_10, v_10, torch.tensor([0, 1], device=device))
    idx_mut["tiles"][0]["vmean_safe"].fill_(999.0)
    try:
        c_r10.retrieve_until_top1_certified(torch.ones(2, dtype=D, device=device), prebuilt_indices=[idx_mut])
        raise AssertionError("R2-B10 failed to reject mutated Tier-1 summary!")
    except ValueError:
        pass
    # Mutated fine tile rejected lazily on open
    idx_fmut = build_bound_visual_index(k_10, v_10, torch.tensor([0, 1], device=device))
    idx_fmut["fine_v"][0].fill_(999.0)
    try:
        certify_query_ball_retrieval_head(idx_fmut, torch.tensor([1.0, 0.0], dtype=D, device=device), 0.0, tau=1.0, u=1.0, m_bound=2.0, opened_tiles={0})
        raise AssertionError("R2-B10 failed to reject mutated fine tile on open!")
    except ValueError:
        pass
    results["R2_B10_stale_and_mutated_indices"] = "PASS (int64 2^53+1, raw omega, prebuilt-only, Tier-1 & fine mutation)"

    # ---- R2-B12: Subnormal pre-halt + stateful dh==0 + custom aux without cert_l2_tensor ----
    h_r12 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device)
    mh_r12 = IterativeMultiHopSemanticModule(h_r12, max_hops=3, activation="relu").to(device=device)
    with torch.no_grad():
        h_r12.wq.weight.fill_(1.0)
        mh_r12.hop_in.weight.zero_()
        mh_r12.hop_in.bias.fill_(1.0)
        mh_r12.hop_out.weight.fill_(1e-4)  # Small nonzero dh=1e-4 <= halt_tol=1e-3, NOT exact fixed point!
    k12 = torch.ones((1, 1, 1, 1), device=device)
    v12 = torch.ones((1, 1, 1, 1), device=device)
    vis12 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    with torch.no_grad():
        _, _, aux_r12_st = mh_r12.retrieve_multihop(
            torch.tensor([[[-1.5e-4]]], device=device), k12, v12, vis12,
            max_hops=3, halt_tol=1e-3, require_state_convergence=True, return_aux=True,
        )
    assert aux_r12_st["hops_executed"] == 3, f"R2-B12 stateful stopped early with dh>0: {aux_r12_st}"
    # Custom retrieve_fn returning cert dict WITHOUT cert_l2_tensor must NOT raise KeyError & must freeze per-row!
    def _custom_ret_12(q, km, vm, vis, hop_i):
        bsz, ql, kr, dm = q.shape
        out_r = torch.zeros((bsz, ql, kr, dm), device=q.device, dtype=q.dtype)
        return out_r, {"cert": {"cert_l2_fp32_safe_tensor": torch.full((bsz, kr, ql), float(hop_i + 1), device=q.device)}}
    with torch.no_grad():
        _, _, aux_r12_c = mh_r12.retrieve_multihop(
            torch.zeros((2, 1, 1), device=device), k12.expand(2, 1, 1, 1), v12.expand(2, 1, 1, 1), vis12.expand(2, 1, 1),
            max_hops=2, halt_tol=0.0, retrieve_fn=_custom_ret_12, return_aux=True,
        )
    assert "cert" in aux_r12_c and "cert_l2_fp32_safe_tensor" in aux_r12_c["cert"]
    results["R2_B12_halt_and_custom_aux"] = "PASS (stateful dh==0, custom cert dict without KeyError)"

    # ---- R2-B13: Validation edge cases (m_bound=None, bools, OOB opened_tiles, mixed NaN+finite k_mem) ----
    idx_13 = build_bound_visual_index(torch.tensor([[1.0]], dtype=D, device=device), torch.tensor([[1.0]], dtype=D, device=device), torch.tensor([0], device=device))
    for bad_call in (
        lambda: certify_query_ball_retrieval_head(idx_13, torch.tensor([1.0], dtype=D, device=device), 0.0, tau=1.0, u=1.0, m_bound=None),  # type: ignore[arg-type]
        lambda: certify_query_ball_retrieval_head(idx_13, torch.tensor([1.0], dtype=D, device=device), 0.0, tau=True, u=1.0, m_bound=1.0),  # type: ignore[arg-type]
        lambda: certify_query_ball_retrieval_head(idx_13, torch.tensor([1.0], dtype=D, device=device), 0.0, tau=1.0, u=1.0, m_bound=1.0, opened_tiles={99}),
        lambda: certify_query_ball_retrieval_head(idx_13, torch.tensor([1.0], dtype=D, device=device), 0.0, tau=1.0, u=1.0, m_bound=1.0, opened_tiles={True}),  # type: ignore[arg-type]
        lambda: mh_r12.retrieve_multihop(torch.zeros((1, 1, 1), device=device), k12, v12, vis12, max_hops=True),  # type: ignore[arg-type]
        lambda: mh_r12.compute_multihop_error_cert(torch.tensor([True], device=device), m_v=1.0, r_k=1.0),
        lambda: mh_r12.compute_multihop_error_cert([0.0], k_mem=torch.tensor([[[[10.0]], [[float("nan")]]]], device=device), r_k=0.5),
    ):
        try:
            bad_call()
            raise AssertionError("R2-B13 failed to reject invalid input!")
        except ValueError:
            pass
    results["R2_B13_validation_guards"] = "PASS (m_bound=None, bools, OOB opened_tiles, mixed NaN k_mem)"

    # ---- R2-B14: Arbitrary apply_terminal_readout rejected ----
    try:
        c_r10.retrieve_until_top1_certified(
            torch.ones(2, dtype=D, device=device), k_10, v_10, torch.tensor([0, 0], device=device),
            apply_terminal_readout=lambda z: 100.0 * z,
        )
        raise AssertionError("R2-B14 failed to reject arbitrary apply_terminal_readout callable!")
    except ValueError:
        pass
    results["R2_B14_sealed_terminal_readout"] = "PASS (arbitrary callable rejected)"

    # ---- R2-B15: Step-0 grad-enabled FP32 h=[[[2e38, 2e38]]] parity ----
    h_r15 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=torch.float32)
    mh_r15 = IterativeMultiHopSemanticModule(h_r15, max_hops=2).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        mh_r15.hop_in.weight.fill_(1.0)
    meta_r15 = v66.make_pure_text_meta(torch.tensor([[1]], device=device), compute_route=False)
    h_in_15_ref = torch.tensor([[[2e38, 2e38]]], device=device, dtype=torch.float32, requires_grad=True)
    h_in_15_mh = torch.tensor([[[2e38, 2e38]]], device=device, dtype=torch.float32, requires_grad=True)
    with torch.enable_grad():
        o_v66_15, _ = h_r15(h_in_15_ref, meta_r15, mode="dense")
        o_mh_15, _ = mh_r15(h_in_15_mh, meta_r15, mode="dense")
        o_v66_15.sum().backward()
        o_mh_15.sum().backward()
    assert torch.equal(o_v66_15, o_mh_15) and bool(torch.isfinite(o_mh_15).all().item()), f"R2-B15 failed: {o_v66_15} vs {o_mh_15}"
    assert h_in_15_mh.grad is not None and h_in_15_ref.grad is not None
    assert bool(torch.isfinite(h_in_15_mh.grad).all().item()) and torch.allclose(h_in_15_mh.grad, h_in_15_ref.grad, atol=1e-6, rtol=1e-6)
    results["R2_B15_grad_step0_fp32_2e38"] = "PASS (exact bitwise forward + finite h_in.grad parity at 2e38)"

    # ---- R2-B16: Posteriori SVD verification ALWAYS runs at k > 384 (perturbed I_385 SVD test!) ----
    eye_385 = torch.eye(385, device=device, dtype=D)
    orig_svd = torch.linalg.svd
    try:
        def _perturbed_svd(x, full_matrices=False):
            u_m, s_m, vh_m = orig_svd(x, full_matrices=full_matrices)
            return u_m, s_m * 0.5, vh_m  # Simulated 2x understated singular values
        torch.linalg.svd = _perturbed_svd  # type: ignore[assignment]
        sn_385 = _exact_spectral_norm_fp64(eye_385, outward_eps=0.0)
    finally:
        torch.linalg.svd = orig_svd  # type: ignore[assignment]
    assert sn_385 >= 1.0, f"R2-B16 perturbed I_385 under-reported spectral norm: {sn_385}"
    results["R2_B16_posteriori_svd_all_dims"] = f"PASS (perturbed 0.5x SVD on I_385 caught -> bound={sn_385:.6f} >= 1.0)"

    # ---- A2: Consistent cert["all_certs_valid"] == res["all_certs_valid"] ----
    r_a2 = c_r10.retrieve_until_top1_certified(
        torch.ones(2, dtype=D, device=device), k_10, v_10, torch.tensor([0, 0], device=device), verify_against_dense=True
    )
    assert r_a2["cert"]["all_certs_valid"] == r_a2["all_certs_valid"]
    assert "logit_certs_valid" in r_a2["cert"] and "retrieval_certs_valid" in r_a2["cert"]
    results["A2_consistent_cert_validity"] = "PASS (logit_certs_valid & retrieval_certs_valid aligned)"

    return results


def _run_astra_r3_b1_b14_regressions(device: torch.device) -> dict[str, str]:
    """Permanent regression suite for ALL 14 Astra Round-3 blockers (R3-B1..R3-B14) + Advisories #4/#6.

    Every retrieval/certification regression tests the UNVERIFIED lazy path FIRST before any verified path!
    """
    import decimal
    import gc

    D = torch.float64
    results: dict[str, str] = {}

    # ---- R3-B1: Opened-tile & rail query-ball residual underflow at tau=400, rho_q=2 ----
    idx_3b1 = build_bound_visual_index(
        torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
        torch.tensor([[0.0], [1.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
    )
    a_3b1 = certify_query_ball_retrieval_head(
        idx_3b1, torch.tensor([1.0], device=device, dtype=D), 2.0,
        tau=400.0, u=1.0, m_bound=1.0, all_open=True,
    )
    e_3b1 = certify_query_ball_retrieval_head(
        idx_3b1, torch.tensor([-1.0], device=device, dtype=D), 0.0,
        tau=400.0, u=1.0, m_bound=1.0, all_open=True,
    )
    act_3b1 = _safe_norm_scalar_fp64(a_3b1["output"] - e_3b1["output"])
    assert act_3b1 > 0.99 and act_3b1 <= a_3b1["cert_ball_l2"], (
        f"R3-B1 opened-tile underflow: actual={act_3b1}, cert={a_3b1['cert_ball_l2']}"
    )
    # Same test on the rail-only path
    idx_3b1_empty = build_bound_visual_index(
        torch.zeros((0, 1), device=device, dtype=D),
        torch.zeros((0, 1), device=device, dtype=D),
        torch.zeros((0,), device=device, dtype=torch.long),
    )
    rk_3b1 = torch.tensor([[1.0], [-1.0]], device=device, dtype=D)
    rv_3b1 = torch.tensor([[0.0], [1.0]], device=device, dtype=D)
    a_3b1_r = certify_query_ball_retrieval_head(
        idx_3b1_empty, torch.tensor([1.0], device=device, dtype=D), 2.0,
        tau=400.0, u=1.0, m_bound=1.0, rail_k=rk_3b1, rail_v=rv_3b1,
    )
    e_3b1_r = certify_query_ball_retrieval_head(
        idx_3b1_empty, torch.tensor([-1.0], device=device, dtype=D), 0.0,
        tau=400.0, u=1.0, m_bound=1.0, rail_k=rk_3b1, rail_v=rv_3b1,
    )
    act_3b1_r = _safe_norm_scalar_fp64(a_3b1_r["output"] - e_3b1_r["output"])
    assert act_3b1_r > 0.99 and act_3b1_r <= a_3b1_r["cert_ball_l2"], (
        f"R3-B1 rail underflow: actual={act_3b1_r}, cert={a_3b1_r['cert_ball_l2']}"
    )
    results["R3_B1_ball_underflow_tau400"] = (
        f"PASS (opened actual={act_3b1:.4f} <= cert={a_3b1['cert_ball_l2']:.4f}; rail cert={a_3b1_r['cert_ball_l2']:.4f})"
    )

    # ---- R3-B2: Reused raw unbound index mutated between calls (both 0th-order and 1st-order!) ----
    h_3b2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_3b2 = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_3b2.wq.weight.fill_(1.0)
        h_3b2.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=D))
        h_3b2.fusion_in.bias.zero_()
        h_3b2.fusion_out.weight.fill_(1.0)
        lm_3b2.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=D))
        lm_3b2.bias.copy_(torch.tensor([0.25, 0.0], device=device, dtype=D))
    c_3b2 = OutputLogitCertifier(h_3b2, lm_head=lm_3b2, target_mode="fp64")
    for fo_flag in (False, True):
        raw_3b2 = vis67.Adaptive3TierVisualMemory.build_index(
            torch.tensor([[0.0], [0.1]], device=device, dtype=D),
            torch.tensor([[0.0], [0.0]], device=device, dtype=D),
            torch.tensor([0, 0], device=device),
            use_first_order=fo_flag,
        )
        # First call populates stats on raw index
        r_3b2_a = c_3b2.retrieve_until_top1_certified(
            torch.zeros(1, device=device, dtype=D),
            prebuilt_indices=[raw_3b2], taus=[1.0], us=[1.0],
            use_first_order=fo_flag, verify_against_dense=False,
        )
        assert r_3b2_a["top1_idx"] == 0 and r_3b2_a["top1_cert_exact"]
        # (a) Mutating *_safe cached summary on raw index is ignored & freshly rebuilt from live records
        raw_3b2["root"]["vmean0_safe"].fill_(999.0)
        raw_3b2["tiles"][0]["vmean_safe"].fill_(999.0)
        r_3b2_rebuild = c_3b2.retrieve_until_top1_certified(
            torch.zeros(1, device=device, dtype=D),
            prebuilt_indices=[raw_3b2], taus=[1.0], us=[1.0],
            use_first_order=fo_flag, verify_against_dense=False,
        )
        assert r_3b2_rebuild["top1_idx"] == 0 and r_3b2_rebuild["top1_cert_exact"], (
            f"R3-B2 (fo={fo_flag}) trusted mutated *_safe cache on raw index!"
        )
        # (b) Mutating raw index fine_v in place (Astra verbatim repro!) is IMMEDIATELY rejected with ValueError
        raw_3b2["fine_v"][0].fill_(1.0)
        try:
            c_3b2.retrieve_until_top1_certified(
                torch.zeros(1, device=device, dtype=D),
                torch.tensor([[0.0], [0.1]], device=device, dtype=D),
                raw_3b2["fine_v"][0],
                torch.tensor([0, 0], device=device),
                prebuilt_indices=[raw_3b2], taus=[1.0], us=[1.0],
                use_first_order=fo_flag, verify_against_dense=False,
            )
            raise AssertionError(f"R3-B2 (fo={fo_flag}) failed to reject mutated raw fine_v!")
        except ValueError:
            pass
    results["R3_B2_raw_index_mutation_rebuilt"] = "PASS (0th & 1st-order mutated *_safe rebuilt & mutated fine_v rejected)"

    # ---- R3-B3: Mixed-dtype compute_multihop_error_cert (FP32 weights + FP16 state) ----
    h_3b3 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=torch.float32)
    mh_3b3 = IterativeMultiHopSemanticModule(h_3b3, max_hops=2, activation="relu").to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_3b3.wq.weight.copy_(torch.tensor([[1e-3, -1e-3]], device=device, dtype=torch.float32))
        mh_3b3.hop_in.weight.zero_()
        mh_3b3.hop_in.bias.fill_(1.0)
        mh_3b3.hop_out.weight.zero_()
        mh_3b3.hop_out.weight[0, 0] = 1.0
        mh_3b3.hop_out.weight[1, 0] = 1.0
    # (a) Missing both state_dtype and work_dtype -> fail closed!
    c_3b3_miss = mh_3b3.compute_multihop_error_cert([0.0, 0.0], m_v=1.0, r_k=1.0, taus=[1.0], h_norm_bound=2.0)
    assert math.isinf(c_3b3_miss["e_H"]) and (not c_3b3_miss["numerical_bound_complete"]) and (not c_3b3_miss["e_H_geometric_is_sound"])
    # (b) Explicit state_dtype=torch.float16 -> sound finite bound >= actual FP16-vs-FP64 error!
    h_3b3_fp16 = torch.tensor([[[1.0, 1.0 + 2.0 ** -10]]], device=device, dtype=torch.float16)
    k_3b3 = torch.tensor([[[[1.0]], [[-1.0]]]], device=device, dtype=torch.float32)
    v_3b3 = torch.tensor([[[[1.0]], [[0.0]]]], device=device, dtype=torch.float32)
    vis_3b3 = torch.ones((1, 1, 2), device=device, dtype=torch.bool)
    with torch.no_grad():
        r_3b3_16, _, _ = mh_3b3.retrieve_multihop(h_3b3_fp16, k_3b3, v_3b3, vis_3b3, max_hops=2, fp64=False)
        r_3b3_64, _, _ = mh_3b3.retrieve_multihop(h_3b3_fp16.double(), k_3b3.double(), v_3b3.double(), vis_3b3, max_hops=2, fp64=True)
    act_3b3 = _safe_norm_scalar_fp64(r_3b3_16.double() - r_3b3_64)
    c_3b3_16 = mh_3b3.compute_multihop_error_cert(
        [0.0, 0.0], k_mem=k_3b3, v_mem=v_3b3, m_v=1.0, r_k=1.0, taus=[1.0],
        h_norm_bound=float(torch.linalg.vector_norm(h_3b3_fp16.double()).item()) + 4.0,
        state_dtype=torch.float16,
    )
    assert c_3b3_16["numerical_bound_complete"] and math.isfinite(c_3b3_16["e_H"])
    assert act_3b3 <= c_3b3_16["e_H"] and act_3b3 <= c_3b3_16["e_H_geometric"], (
        f"R3-B3 mixed-dtype bound violated: actual={act_3b3}, cert={c_3b3_16['e_H']}"
    )
    results["R3_B3_mixed_dtype_multihop_cert"] = f"PASS (omitted->inf; fp16 state actual={act_3b3:.4f} <= cert={c_3b3_16['e_H']:.4f})"

    # ---- R3-B4: Subnormal-times-overflow refiner (2^-1074 * 1e308) fails closed ----
    h_3b4 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_3b4 = IterativeMultiHopSemanticModule(h_3b4, max_hops=2, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_3b4.wq.weight.fill_(1e18)
        mh_3b4.hop_in.weight.copy_(torch.tensor([[0.0, 2.0 ** -1074]], device=device, dtype=D))
        mh_3b4.hop_in.bias.zero_()
        mh_3b4.hop_out.weight.fill_(1e308)
    idx_3b4 = build_bound_visual_index(
        torch.tensor([[-1.0], [-0.98]], device=device, dtype=D),
        torch.tensor([[1.0], [0.18]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
    )
    out_3b4_unv = mh_3b4.retrieve_multihop_ball_certified(
        torch.tensor([-1e-18], device=device, dtype=D),
        [idx_3b4], taus=[1.0], us=[1.0], all_open_after_hop1=True, verify_against_dense=False,
    )
    out_3b4_v = mh_3b4.retrieve_multihop_ball_certified(
        torch.tensor([-1e-18], device=device, dtype=D),
        [idx_3b4], taus=[1.0], us=[1.0], all_open_after_hop1=True, verify_against_dense=True,
    )
    assert out_3b4_v["actual_hop_err"] > 0.2 and out_3b4_v["actual_hop_err"] <= out_3b4_unv["e_H_ball"], (
        f"R3-B4 violated: actual={out_3b4_v['actual_hop_err']}, unv_cert={out_3b4_unv['e_H_ball']}"
    )
    assert out_3b4_v["ball_cert_valid"] and out_3b4_unv["e_H_ball"] == out_3b4_v["e_H_ball"]
    results["R3_B4_subnormal_overflow_refiner"] = (
        f"PASS (unverified sphere-wide cert={out_3b4_unv['e_H_ball']:.4f} >= actual={out_3b4_v['actual_hop_err']:.4f})"
    )

    # ---- R3-B5: Authoritative eps_layout='per_item' when leading=(2,1) and k_reads=2 ----
    h_3b5 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=2, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_3b5 = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_3b5.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=D))
        h_3b5.fusion_in.bias.zero_()
        h_3b5.fusion_out.weight.fill_(1.0)
        lm_3b5.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=D))
        lm_3b5.bias.copy_(torch.tensor([0.5, 0.0], device=device, dtype=D))
    c_3b5 = OutputLogitCertifier(h_3b5, lm_head=lm_3b5, target_mode="fp64")
    z_3b5 = torch.tensor([[[0.5, 0.0]], [[0.5, 0.0]]], device=device, dtype=D)
    res_3b5 = c_3b5.certify_logits(
        z_3b5, [1.0, 0.0],
        h_sel=torch.zeros((2, 1, 1), device=device, dtype=D),
        r_approx=torch.zeros((2, 1, 2, 1), device=device, dtype=D),
        eps_layout="per_item",
    )
    assert res_3b5["per_item"][0]["eps_logit_linf"] >= 0.731 and (not res_3b5["per_item"][0]["top1_cert_exact"])
    assert res_3b5["per_item"][1]["top1_cert_exact"]
    try:
        c_3b5.certify_logits(z_3b5, [1.0, 0.0, 0.0], assume_exact_real_eval=True, eps_layout="per_item")
        raise AssertionError("R3-B5 should reject mismatched per_item length!")
    except ValueError:
        pass
    results["R3_B5_authoritative_eps_layout"] = "PASS (per_item applied cleanly to shape [2,1,2] with k_reads=2)"

    # ---- R3-B6: Inconsistent pre_act cannot shrink local pullback slope ----
    c_3b6 = OutputLogitCertifier(h_3b2, lm_head=lm_3b2, target_mode="fp64")
    res_3b6_a = c_3b6.certify_logits(
        torch.tensor([0.5, 0.0], device=device, dtype=D), 1.0,
        h_sel=torch.zeros(1, device=device, dtype=D),
        r_approx=torch.zeros((1, 1), device=device, dtype=D),
        pre_act=torch.tensor([-40.0], device=device, dtype=D),
    )
    assert res_3b6_a["eps_logit_linf"] >= 0.731 and (not res_3b6_a["top1_cert_exact"]), (
        f"R3-B6 inconsistent pre_act shrunk bound to {res_3b6_a['eps_logit_linf']}"
    )
    res_3b6_b = c_3b6.certify_logits(
        torch.tensor([0.5, 0.0], device=device, dtype=D), 1.0,
        pre_act=torch.tensor([-40.0], device=device, dtype=D),
        assume_exact_real_eval=True,
    )
    assert res_3b6_b["eps_logit_linf"] >= 1.0998 and (not res_3b6_b["top1_cert_exact"])
    results["R3_B6_inconsistent_pre_act_rejected"] = (
        f"PASS (recomputed bound={res_3b6_a['eps_logit_linf']:.4f}, fallback={res_3b6_b['eps_logit_linf']:.4f})"
    )

    # ---- R3-B7: Subclassing & forward-hook restriction on _BoundAdditiveTerminalReadout ----
    model_3b7 = _make_trained_scale_chord_v67(
        vocab=8, dim=8, k_reads=1, d_mem=4, fusion_out_std=0.1, seed=307, device=device
    )
    model_3b7.terminal_readout = v66.DeepTerminalCopyReadoutV66(dim=8).to(device=device)
    c_3b7 = OutputLogitCertifier(model_3b7, target_mode="model")
    toks_3b7 = torch.randint(0, 8, (1, 4), device=device)
    st_3b7 = model_3b7.states(toks_3b7)
    try:
        class _CustomReadoutSubclass(_BoundAdditiveTerminalReadout):
            def __call__(self, z):
                return 100.0 * z
        raise AssertionError("R3-B7 failed to reject subclass of _BoundAdditiveTerminalReadout!")
    except (TypeError, ValueError):
        pass
    hook_h = model_3b7.terminal_readout.register_forward_hook(lambda m, inp, out: out * 100.0)
    try:
        try:
            c_3b7.retrieve_until_top1_certified_from_state(model_3b7, None, None, 3, state=st_3b7, verify_against_dense=False)
            raise AssertionError("R3-B7 failed to reject module forward hook on terminal_readout!")
        except ValueError:
            pass
    finally:
        hook_h.remove()
    ghook_h = nn.modules.module.register_module_forward_hook(lambda m, inp, out: out)
    try:
        try:
            c_3b7.retrieve_until_top1_certified_from_state(model_3b7, None, None, 3, state=st_3b7, verify_against_dense=False)
            raise AssertionError("R3-B7 failed to reject global forward hook!")
        except ValueError:
            pass
    finally:
        ghook_h.remove()
    results["R3_B7_sealed_readout_no_subclass_or_hooks"] = "PASS (subclass, module hook & global hook rejected)"

    # ---- R3-B8: Narrow sem.wq.half() overflow rejected instead of certifying against NaN ----
    model_3b8 = _make_trained_scale_chord_v67(
        vocab=4, dim=8, k_reads=1, d_mem=2, fusion_out_std=0.1, seed=308, device=device
    )
    with torch.no_grad():
        model_3b8.norm_f.weight.fill_(60000.0)
        model_3b8.semantic_head.wq.half()
        model_3b8.semantic_head.wq.weight.fill_(2.0)
    c_3b8 = OutputLogitCertifier(model_3b8, target_mode="model")
    toks_3b8 = torch.tensor([[0, 1, 2]], device=device)
    st_3b8 = model_3b8.states(toks_3b8)
    try:
        c_3b8.retrieve_until_top1_certified_from_state(model_3b8, None, None, 2, state=st_3b8, verify_against_dense=False)
        raise AssertionError("R3-B8 failed to reject overflowing sem.wq.half() in from_state!")
    except ValueError:
        pass
    try:
        c_3b8.retrieve_until_top1_certified(
            torch.full((8,), 60000.0, device=device, dtype=torch.float32),
            torch.ones((2, 1, 2), device=device, dtype=torch.float32),
            torch.ones((2, 1, 2), device=device, dtype=torch.float32),
            torch.tensor([0, 1], device=device),
            verify_against_dense=False,
        )
        raise AssertionError("R3-B8 failed to reject overflowing sem.wq.half() in direct call!")
    except ValueError:
        pass
    results["R3_B8_narrow_wq_overflow_rejected"] = "PASS (both from_state & direct call reject overflowing wq.half())"

    # ---- R3-B9: Nearly equal large priors 1e230 exact prescaled weights & zero false top-1 ----
    idx_3b9 = build_bound_visual_index(
        torch.tensor([[0.0], [0.0]], device=device, dtype=D),
        torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
        omega=torch.tensor([1.0000000000000193e230, 1.0000000000000201e230], device=device, dtype=D),
    )
    q_3b9 = torch.tensor([1.0], device=device, dtype=D)
    y_3b9_or = _stable_dense_oracle_fp64(idx_3b9, q_3b9, tau=1.0, u=1.0)
    st_3b9 = _Lazy3TierHeadStepper(idx_3b9, q_3b9, tau=1.0, u=1.0, m_bound=1.0)
    y_3b9_t0, c_3b9_t0 = st_3b9.eval_tier0()
    y_3b9_t1, c_3b9_t1 = st_3b9.init_tier1()
    assert _safe_norm_scalar_fp64(y_3b9_t0 - y_3b9_or) <= c_3b9_t0 and _safe_norm_scalar_fp64(y_3b9_t1 - y_3b9_or) <= c_3b9_t1
    assert abs(float(y_3b9_or.item()) - float(y_3b9_t0.item())) <= 1e-15
    h_3b9 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_3b9 = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_3b9.wq.weight.fill_(1.0)
        h_3b9.fusion_in.weight.copy_(torch.tensor([[0.0, 1e6]], device=device, dtype=D))
        h_3b9.fusion_in.bias.zero_()
        h_3b9.fusion_out.weight.fill_(1.0)
        lm_3b9.weight.copy_(torch.tensor([[0.0], [-1e6]], device=device, dtype=D))
        lm_3b9.bias.copy_(torch.tensor([0.025, 0.0], device=device, dtype=D))
    c_3b9 = OutputLogitCertifier(h_3b9, lm_head=lm_3b9, target_mode="fp64")
    r_3b9_unv = c_3b9.retrieve_until_top1_certified(
        torch.zeros(1, device=device, dtype=D), q=q_3b9,
        prebuilt_indices=[idx_3b9], taus=[1.0], us=[1.0], m_bound=1.0,
        verify_against_dense=False,
    )
    z_3b9_or, _ = c_3b9.eval_fused_logits_fp64(torch.zeros(1, device=device, dtype=D), y_3b9_or.unsqueeze(0))
    assert (not r_3b9_unv["top1_cert_exact"]) or (r_3b9_unv["top1_idx"] == int(z_3b9_or.argmax().item()))
    r_3b9_v = c_3b9.retrieve_until_top1_certified(
        torch.zeros(1, device=device, dtype=D), q=q_3b9,
        prebuilt_indices=[idx_3b9], taus=[1.0], us=[1.0], m_bound=1.0,
        verify_against_dense=True,
    )
    assert r_3b9_v["all_certs_valid"]
    results["R3_B9_tiny_spread_1e230_priors"] = f"PASS (oracle={float(y_3b9_or.item()):.3e}, diff={abs(float(y_3b9_or.item() - y_3b9_t0.item())):.2e})"

    # ---- R3-B10: Factorized scale underflow & 2^-1074 roundoff halving ----
    h_3b10 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_3b10 = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_3b10.fusion_in.weight.copy_(torch.tensor([[0.0, 1e-100]], device=device, dtype=D))
        h_3b10.fusion_in.bias.zero_()
        h_3b10.fusion_out.weight.fill_(1e-170)
        lm_3b10.weight.copy_(torch.tensor([[0.0], [1e200]], device=device, dtype=D))
        lm_3b10.bias.copy_(torch.tensor([1e-171, 0.0], device=device, dtype=D))
    c_3b10 = OutputLogitCertifier(h_3b10, lm_head=lm_3b10, target_mode="fp64")
    r_3b10_a = c_3b10.certify_logits(
        torch.tensor([1e-171, 0.0], device=device, dtype=D), 1e-100, assume_exact_real_eval=True,
    )
    assert r_3b10_a["eps_logit_linf"] >= 1e-170 and (not r_3b10_a["top1_cert_exact"]) and (not r_3b10_a["top1_cert_coarse"]), (
        f"R3-B10A underflowed: {r_3b10_a['eps_logit_linf']}"
    )
    s_min = math.nextafter(0.0, 1.0)
    r_3b10_b = c_3b10.certify_logits(
        torch.tensor([s_min, 0.0], device=device, dtype=D), 0.0, eval_roundoff_bound=s_min,
    )
    assert r_3b10_b["eps_logit_linf"] >= s_min and (not r_3b10_b["top1_cert_exact"]) and (not r_3b10_b["top1_cert_coarse"]), (
        f"R3-B10B halved subnormal roundoff: {r_3b10_b['eps_logit_linf']}"
    )
    results["R3_B10_scale_underflow_and_subnormal_roundoff"] = (
        f"PASS (factorized linf={r_3b10_a['eps_logit_linf']:.3e}, 2^-1074 linf={r_3b10_b['eps_logit_linf']:.3e})"
    )

    # ---- R3-B11: Custom retriever changing cert keys across hops rejected ----
    def _bad_changing_cert_ret(q, km, vm, vis, hop_i):
        bsz, ql, kr, dm = q.shape
        out_r = torch.zeros((bsz, ql, kr, dm), device=q.device, dtype=q.dtype)
        key = "key_a" if hop_i == 0 else "key_b"
        return out_r, {"cert": {key: torch.ones((bsz, kr, ql), device=q.device)}}
    try:
        with torch.no_grad():
            mh_3b3.retrieve_multihop(
                torch.zeros((1, 1, 2), device=device, dtype=torch.float32),
                k_3b3, v_3b3, vis_3b3, max_hops=2, halt_tol=0.0,
                retrieve_fn=_bad_changing_cert_ret, return_aux=True,
            )
        raise AssertionError("R3-B11 failed to reject changing cert keys across hops!")
    except ValueError:
        pass
    results["R3_B11_custom_cert_key_mismatch_rejected"] = "PASS (ValueError raised on hop-varying cert keys)"

    # ---- R3-B12: Strict unique winner check vs tied z_exact=[0, 0] ----
    r_3b12 = c_3b6.certify_logits(
        torch.tensor([0.1, 0.0], device=device, dtype=D), 0.0,
        z_exact=torch.tensor([0.0, 0.0], device=device, dtype=D),
        eval_roundoff_bound=0.0,
    )
    assert (not r_3b12["strict_top1_preserved"]) and (not r_3b12["all_certs_valid"]) and (not r_3b12["top1_cert_exact"])
    results["R3_B12_strict_unique_top1_vs_tie"] = "PASS (tied z_exact=[0,0] fails strict_top1_preserved & revokes cert)"

    # ---- R3-B13: Exact mathematical outward rounding of _gamma and _shifted_ratio ----
    n_g = 16384
    g_val = _gamma(n_g, 2.0 ** -8)
    p_g, q_g = g_val.as_integer_ratio()
    assert (p_g + q_g) * (256 ** n_g) >= q_g * (257 ** n_g), f"R3-B13 _gamma rounded down: {g_val:.17e}"
    sr_up = _shifted_ratio(700.0, 1e-200, 0.0, 1e200, upper_bound=True)
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        exact_sr = decimal.Decimal(700).exp() * decimal.Decimal("1e-400")
        assert decimal.Decimal(sr_up) >= exact_sr, f"R3-B13 _shifted_ratio rounded down: {sr_up:.17e} < {exact_sr}"
    results["R3_B13_outward_gamma_and_shifted_ratio"] = f"PASS (_gamma={g_val:.6e}, _shifted_ratio={sr_up:.6e})"

    # ---- R3-B14: Bool tensors, string 'False', NaN k_mem with r_k, balanced_complete guards ----
    nan_k = torch.tensor([[[[1.0]], [[float("nan")]]]], device=device, dtype=D)
    for bad_fn in (
        lambda: certify_query_ball_retrieval_head(idx_3b1, q_3b9, 0.0, tau=torch.tensor(True), u=1.0, m_bound=1.0),  # type: ignore[arg-type]
        lambda: certify_query_ball_retrieval_head(idx_3b1, q_3b9, 0.0, tau=1.0, u=torch.tensor(True), m_bound=1.0),  # type: ignore[arg-type]
        lambda: c_3b6.certify_logits(torch.tensor([1.0, 0.0], dtype=D, device=device), [torch.tensor(False)], assume_exact_real_eval=True),  # type: ignore[list-item]
        lambda: c_3b6.certify_logits(torch.tensor([1.0, 0.0], dtype=D, device=device), 0.0, assume_exact_real_eval="False"),  # type: ignore[arg-type]
        lambda: c_3b6.retrieve_until_top1_certified(torch.zeros(1, dtype=D, device=device), prebuilt_indices=[idx_3b1], allow_tier0="False"),  # type: ignore[arg-type]
        lambda: mh_3b4.compute_multihop_error_cert([0.0], k_mem=nan_k, r_k=10.0, m_v=1.0),
        lambda: sample_two_hop_chain_batch(4, n_chains=4, n_classes=4, d_mem=16, distinct_labels=False, balanced_complete=True),
        lambda: sample_two_hop_chain_batch(4, n_chains=4, n_classes=8, d_mem=16, distinct_labels=True, balanced_complete=True, split_subspaces=False),
    ):
        try:
            bad_fn()
            raise AssertionError("R3-B14 failed to reject invalid input!")
        except ValueError:
            pass
    results["R3_B14_bool_tensor_str_nan_balanced_guards"] = "PASS (bool tensors, 'False', NaN k_mem+r_k, balanced_complete)"

    # ---- Advisories #4 & #6: Unsorted SVD max, 50-hop overflow guard, registry GC cleanup ----
    diag_21 = torch.diag(torch.tensor([1.0, 2.0], device=device, dtype=D))
    orig_svd = torch.linalg.svd
    try:
        def _unsorted_svd(x, full_matrices=False):
            u_m, s_m, vh_m = orig_svd(x, full_matrices=full_matrices)
            # Consistently permute U columns, S entries, and Vh rows (A3!)
            return torch.flip(u_m, dims=[1]), torch.flip(s_m, dims=[0]), torch.flip(vh_m, dims=[0])
        torch.linalg.svd = _unsorted_svd  # type: ignore[assignment]
        sn_adv4 = _exact_spectral_norm_fp64(diag_21, outward_eps=0.0)
    finally:
        torch.linalg.svd = orig_svd  # type: ignore[assignment]
    assert sn_adv4 >= 2.0, f"Adv #4 failed on unsorted SVD: {sn_adv4}"
    # 50-hop large gain must return inf cleanly without OverflowError
    mh_adv6 = IterativeMultiHopSemanticModule(h_3b4, max_hops=50, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        mh_adv6.hop_in.weight.fill_(1e6)
        mh_adv6.hop_out.weight.fill_(1e6)
    c_adv6 = mh_adv6.compute_multihop_error_cert([1.0] * 50, m_v=1.0, r_k=1.0, taus=[1e6], assume_exact_real=True)
    assert math.isinf(c_adv6["e_H_geometric"])
    # Registry GC cleanup check
    gc.collect()
    reg_before = len(_INDEX_CONSISTENCY_REGISTRY)
    tmp_idx = build_bound_visual_index(
        torch.tensor([[1.0]], device=device, dtype=D),
        torch.tensor([[1.0]], device=device, dtype=D),
        torch.tensor([0], device=device),
    )
    assert len(_INDEX_CONSISTENCY_REGISTRY) == reg_before + 1
    del tmp_idx
    gc.collect()
    assert len(_INDEX_CONSISTENCY_REGISTRY) == reg_before, (
        f"Adv #6 registry leaked: {len(_INDEX_CONSISTENCY_REGISTRY)} != {reg_before}"
    )
    results["Adv4_Adv6_svd_overflow_gc"] = "PASS (unsorted SVD >= 2.0, 50-hop -> inf, registry GC freed)"

    return results


def _run_astra_r4_b1_b11_regressions(device: torch.device) -> dict[str, str]:
    """Permanent regression suite for ALL 11 Astra Round-4 blockers (R4-B1..R4-B11) + Advisories A1/A3.

    Tests UNVERIFIED execution FIRST before dense verification, checks actual model execution
    independently of the internal oracle, checks per-head retrieval bounds, and verifies all
    published static, dynamic, and geometric multi-hop bounds!
    """
    D = torch.float64
    results: dict[str, str] = {}

    # ---- R4-B1: Model-mode retrieval canonicalizes k,v,q to FP32 matching retrieve_dense ----
    h_4b1 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=torch.float32)
    lm_4b1 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_4b1.wq.weight.fill_(1.0)
        h_4b1.log_tau.fill_(4.0)
        h_4b1.null_logit.zero_()
        h_4b1.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=torch.float32))
        h_4b1.fusion_in.bias.zero_()
        h_4b1.fusion_out.weight.fill_(1.0)
        lm_4b1.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float32))
        lm_4b1.bias.copy_(torch.tensor([0.0001002, 0.0], device=device, dtype=torch.float32))
    c_4b1 = OutputLogitCertifier(h_4b1, lm_head=lm_4b1, target_mode="model")
    x_4b1 = torch.tensor([1e-4], device=device, dtype=torch.float32)
    k_4b1_64 = torch.tensor([[1.0], [1.0 - 2.9e-8]], device=device, dtype=D)
    v_4b1_64 = torch.tensor([[1.0], [-1.0]], device=device, dtype=D)
    tids_4b1 = torch.tensor([0, 1], device=device)
    # Unverified FIRST: must match actual model retrieve_dense winner (0), NOT FP64 winner (1)!
    out_4b1_unv = c_4b1.retrieve_until_top1_certified(x_4b1, k_4b1_64, v_4b1_64, tids_4b1, verify_against_dense=False)
    with torch.no_grad():
        q_act = v66._safe_l2_normalize(h_4b1.wq(x_4b1).float().view(1, 1, 1, 1), eps=1e-6)
        r_act, _ = h_4b1.retrieve_dense(
            q_act, k_4b1_64.view(1, 2, 1, 1), v_4b1_64.view(1, 2, 1, 1),
            torch.ones((1, 1, 2), device=device, dtype=torch.bool),
        )
        z_act_4b1, _ = c_4b1.eval_fused_logits_model_dtype(x_4b1, r_act[0, 0])
    act_winner_4b1 = int(torch.argmax(z_act_4b1).item())
    act_linf_4b1 = float((out_4b1_unv["logits"].double() - z_act_4b1.double()).abs().max().item())
    assert out_4b1_unv["top1_idx"] == act_winner_4b1 == 0, (
        f"R4-B1 model-mode winner mismatch: lazy={out_4b1_unv['top1_idx']}, actual={act_winner_4b1}"
    )
    assert act_linf_4b1 <= out_4b1_unv["cert"]["eps_logit_linf"]
    out_4b1_v = c_4b1.retrieve_until_top1_certified(x_4b1, k_4b1_64, v_4b1_64, tids_4b1, verify_against_dense=True)
    assert out_4b1_v["all_certs_valid"] and out_4b1_v["top1_idx"] == act_winner_4b1
    # Prebuilt non-FP32-exact index MUST be rejected in target_mode='model'!
    idx_4b1_64 = build_bound_visual_index(k_4b1_64, v_4b1_64, tids_4b1)
    try:
        c_4b1.retrieve_until_top1_certified(x_4b1, prebuilt_indices=[idx_4b1_64], verify_against_dense=False)
        raise AssertionError("R4-B1 failed to reject non-FP32-exact prebuilt index in target_mode='model'!")
    except ValueError:
        pass
    results["R4_B1_model_mode_fp32_kv_canonicalization"] = (
        f"PASS (winner={act_winner_4b1}, actual_linf={act_linf_4b1:.2e} <= cert={out_4b1_unv['cert']['eps_logit_linf']:.2e})"
    )

    # ---- R4-B2: Local GELU CDF cancellation near -8.7077 enclosed in query-ball propagation ----
    h_4b2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_4b2 = IterativeMultiHopSemanticModule(h_4b2, max_hops=2, activation="gelu").to(device=device, dtype=D)
    with torch.no_grad():
        h_4b2.wq.weight.fill_(1e5)
        mh_4b2.hop_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=D))
        mh_4b2.hop_in.bias.fill_(-8.70772325640079)
        mh_4b2.hop_out.weight.fill_(5e5)
    idx_4b2 = build_bound_visual_index(
        torch.tensor([[-1e-5], [1e-5]], device=device, dtype=D),
        torch.tensor([[0.0], [1.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
    )
    out_4b2_unv = mh_4b2.retrieve_multihop_ball_certified(
        torch.tensor([1e-10], device=device, dtype=D), [idx_4b2],
        taus=[1.0], us=[1.0], all_open_after_hop1=True, verify_against_dense=False,
    )
    out_4b2_v = mh_4b2.retrieve_multihop_ball_certified(
        torch.tensor([1e-10], device=device, dtype=D), [idx_4b2],
        taus=[1.0], us=[1.0], all_open_after_hop1=True, verify_against_dense=True,
    )
    assert out_4b2_v["ball_cert_valid"] and out_4b2_v["actual_hop_err"] <= out_4b2_unv["e_H_ball"], (
        f"R4-B2 GELU CDF cancellation violated: actual={out_4b2_v['actual_hop_err']:.3e} > cert={out_4b2_unv['e_H_ball']:.3e}"
    )
    results["R4_B2_gelu_cdf_cancellation_enclosed"] = (
        f"PASS (actual={out_4b2_v['actual_hop_err']:.3e} <= unv_cert={out_4b2_unv['e_H_ball']:.3e})"
    )

    # ---- R4-B3: Forward hooks on fusion_out / fusion_in / lm_head / model rejected in model mode ----
    h_4b3 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=torch.float32)
    lm_4b3 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_4b3.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=torch.float32))
        h_4b3.fusion_in.bias.zero_()
        h_4b3.fusion_out.weight.fill_(1.0)
        lm_4b3.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float32))
        lm_4b3.bias.copy_(torch.tensor([0.25, 0.0], device=device, dtype=torch.float32))
    c_4b3 = OutputLogitCertifier(h_4b3, lm_head=lm_4b3, target_mode="model")
    for mod_to_hook in (h_4b3.fusion_out, h_4b3.fusion_in, lm_4b3, h_4b3.wq):
        hk = mod_to_hook.register_forward_hook(lambda m, inp, out: out * 100.0)
        try:
            try:
                c_4b3.retrieve_until_top1_certified(
                    torch.zeros(1, device=device),
                    torch.tensor([[-0.01], [0.01]], device=device),
                    torch.tensor([[-1.0], [1.0]], device=device),
                    torch.tensor([0, 0], device=device),
                    q=torch.tensor([1.0], device=device),
                    verify_against_dense=False,
                )
                raise AssertionError(f"R4-B3 failed to reject hook on {type(mod_to_hook).__name__}!")
            except ValueError:
                pass
        finally:
            hk.remove()
    results["R4_B3_model_layer_hooks_rejected"] = "PASS (fusion_out/fusion_in/lm_head/wq hooks rejected upfront)"

    # ---- R4-B4: Full pairwise/CE/TV verification on z_model_dense in from_state ----
    m_4b4 = _make_trained_scale_chord_v67(
        vocab=4, dim=8, k_reads=1, d_mem=2, fusion_out_std=0.0, seed=555, device=device
    )
    with torch.no_grad():
        m_4b4.head = nn.Linear(8, 4, bias=True).to(device=device, dtype=torch.float32)
        m_4b4.head.weight.zero_()
        m_4b4.head.bias.copy_(torch.tensor([1.0, 0.0, -1.0, -1e5], device=device, dtype=torch.float32))
    st_4b4 = m_4b4.states(torch.tensor([[1]], device=device))
    c_4b4 = OutputLogitCertifier(m_4b4, target_mode="model")
    # (a) Hook on model.head is rejected upfront by R4-B3
    hk_4b4 = m_4b4.head.register_forward_hook(lambda mod_h, a, y: y)
    try:
        try:
            c_4b4.retrieve_until_top1_certified_from_state(m_4b4, None, None, 0, state=st_4b4, verify_against_dense=True)
            raise AssertionError("R4-B4/B3 failed to reject model.head hook!")
        except ValueError:
            pass
    finally:
        hk_4b4.remove()
    # (b) Verify complete pairwise check detects pairwise-only contradiction on z_model_dense directly!
    res_4b4_clean = c_4b4.retrieve_until_top1_certified_from_state(m_4b4, None, None, 0, state=st_4b4, verify_against_dense=True)
    assert res_4b4_clean["all_certs_valid"] and res_4b4_clean["model_read_pairwise_pen_valid"]
    z_pert_4b4 = res_4b4_clean["z_model_dense"].clone()
    z_pert_4b4[0] -= 0.1  # Violates tight pairwise gap (0 vs 1) while staying below global row-3 budget!
    h_full_4b4 = m_4b4.norm_f((st_4b4.u + st_4b4.v) * 0.5)
    chk_4b4 = c_4b4.certify_logits(
        res_4b4_clean["logits"], res_4b4_clean["eps_eff_per_head"],
        z_exact=z_pert_4b4, h_sel=h_full_4b4[0, 0], r_approx=res_4b4_clean["reads"],
        eval_dtype=m_4b4.head.weight.dtype, h_out_dtype=h_full_4b4.dtype,
    )
    assert (not chk_4b4["pairwise_pen_valid"]) and (not chk_4b4["all_certs_valid"]) and (not chk_4b4["top1_cert_exact"])
    results["R4_B4_full_model_read_pairwise_check"] = "PASS (model_read_pairwise_pen_valid checked & contradiction revokes cert)"

    # ---- R4-B5: Direct retrieve_multihop / project_query / refine_query_state disable active autocast ----
    h_4b5 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=torch.float32)
    mh_4b5 = IterativeMultiHopSemanticModule(h_4b5, max_hops=2, activation="relu").to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_4b5.wq.weight.copy_(torch.tensor([[1e-5, -1e-5]], device=device, dtype=torch.float32))
        mh_4b5.hop_in.weight.zero_()
        mh_4b5.hop_in.bias.fill_(1.0)
        mh_4b5.hop_out.weight.zero_()
        mh_4b5.hop_out.weight[:, 0] = torch.tensor([1.001, 1.0], device=device, dtype=torch.float32)
    x_4b5 = torch.ones((1, 1, 2), device=device, dtype=torch.float32)
    k_4b5 = torch.tensor([1.0, -1.0], device=device, dtype=torch.float32).reshape(1, 2, 1, 1)
    v_4b5 = k_4b5.clone()
    vis_4b5 = torch.ones((1, 1, 2), device=device, dtype=torch.bool)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            approx_4b5, _, _ = mh_4b5.retrieve_multihop(x_4b5, k_4b5, v_4b5, vis_4b5, return_aux=True)
        exact_4b5, _, _ = mh_4b5.retrieve_multihop(x_4b5.double(), k_4b5.double(), v_4b5.double(), vis_4b5, fp64=True)
    act_4b5 = _safe_norm_scalar_fp64(approx_4b5.double() - exact_4b5)
    c_4b5 = mh_4b5.compute_multihop_error_cert(
        [0.0, 0.0], k_mem=k_4b5, v_mem=v_4b5, m_v=1.0, r_k=1.0, taus=[1.0], h_norm_bound=2.0, state_dtype=torch.float32,
    )
    assert c_4b5["numerical_bound_complete"] and act_4b5 <= c_4b5["e_H"] and act_4b5 <= c_4b5["e_H_geometric"], (
        f"R4-B5 autocast leak: actual={act_4b5:.3e} > e_H={c_4b5['e_H']:.3e}"
    )
    results["R4_B5_multihop_autocast_disabled"] = f"PASS (actual={act_4b5:.3e} <= e_H={c_4b5['e_H']:.3e})"

    # ---- R4-B6: Raw index with copied binding_digest MUST still run live-record comparison ----
    h_4b6 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_4b6 = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_4b6.wq.weight.fill_(1.0)
        h_4b6.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=D))
        h_4b6.fusion_in.bias.zero_()
        h_4b6.fusion_out.weight.fill_(1.0)
        lm_4b6.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=D))
        lm_4b6.bias.copy_(torch.tensor([0.25, 0.0], device=device, dtype=D))
    c_4b6 = OutputLogitCertifier(h_4b6, lm_head=lm_4b6, target_mode="fp64")
    k_4b6 = torch.zeros((2, 1), device=device, dtype=D)
    v_4b6 = torch.ones((2, 1), device=device, dtype=D)
    ids_4b6 = torch.tensor([0, 0], device=device)
    raw_4b6 = vis67.Adaptive3TierVisualMemory.build_index(k_4b6, torch.zeros_like(v_4b6), ids_4b6)
    live_4b6 = build_bound_visual_index(k_4b6, v_4b6, ids_4b6)
    raw_4b6["binding_digest"] = live_4b6["binding_digest"]  # Copied checksum on unregistered raw index
    try:
        c_4b6.retrieve_until_top1_certified(
            torch.zeros(1, device=device, dtype=D), k_4b6, v_4b6, ids_4b6,
            prebuilt_indices=[raw_4b6], verify_against_dense=False,
        )
        raise AssertionError("R4-B6 failed to reject unregistered raw index with copied binding_digest!")
    except ValueError:
        pass
    results["R4_B6_raw_index_checksum_verified"] = "PASS (copied binding_digest on raw index rejected)"

    # ---- R4-B7: Scalar cert aggregation under mixed halting + dropped weights/changed scalar keys rejected ----
    h_4b7 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_4b7 = IterativeMultiHopSemanticModule(h_4b7, max_hops=3, activation="relu").to(device=device, dtype=D)
    def _ret_4b7(q, km, vm, vis, i):
        y = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]], device=q.device, dtype=D)[i].view_as(q)
        return y, {"cert": {"max_cert_l2": float(y.max().item())}}
    with torch.no_grad():
        _, _, aux_4b7 = mh_4b7.retrieve_multihop(
            torch.zeros((2, 1, 1), device=device, dtype=D),
            torch.zeros((2, 1, 1, 1), device=device, dtype=D),
            torch.zeros((2, 1, 1, 1), device=device, dtype=D),
            torch.ones((2, 1, 1), device=device, dtype=torch.bool),
            max_hops=3, halt_tol=0.0, retrieve_fn=_ret_4b7, return_aux=True, fp64=True,
        )
    assert aux_4b7["hops_used"].reshape(-1).tolist() == [2, 3]
    assert aux_4b7["cert"]["max_cert_l2"] == 1.0, f"R4-B7 stale scalar cert: {aux_4b7['cert']['max_cert_l2']}"
    # Dropped weights & changed scalar cert keys must raise ValueError!
    for bad_ret_fn in (
        lambda q, km, vm, vis, i: (torch.zeros_like(q), ({"weights": torch.ones((2, 1, 1, 1), device=q.device, dtype=D)} if i == 0 else {})),
        lambda q, km, vm, vis, i: (torch.zeros_like(q), {"cert": ({"s_a": 1.0} if i == 0 else {"s_b": 1.0})}),
    ):
        try:
            with torch.no_grad():
                mh_4b7.retrieve_multihop(
                    torch.zeros((2, 1, 1), device=device, dtype=D),
                    torch.zeros((2, 1, 1, 1), device=device, dtype=D),
                    torch.zeros((2, 1, 1, 1), device=device, dtype=D),
                    torch.ones((2, 1, 1), device=device, dtype=torch.bool),
                    max_hops=2, halt_tol=None, retrieve_fn=bad_ret_fn, return_aux=True, fp64=True,
                )
            raise AssertionError("R4-B7 failed to reject aux schema change across hops!")
        except ValueError:
            pass
    results["R4_B7_mixed_halting_scalar_and_schema"] = "PASS (mixed-halt max_cert_l2=1.0; dropped weights/scalar drift rejected)"

    # ---- R4-B8: (A) pre.float() finiteness check (bias=1e40) & (B) delta_h.float() 2^-149 underflow ----
    m_4b8a = _make_trained_scale_chord_v67(
        vocab=4, dim=8, k_reads=1, d_mem=2, fusion_out_std=0.0, seed=555, device=device
    )
    st_4b8a = m_4b8a.states(torch.tensor([[1]], device=device))
    with torch.no_grad():
        m_4b8a.semantic_head.fusion_in.double()
        m_4b8a.semantic_head.fusion_in.weight.zero_()
        m_4b8a.semantic_head.fusion_in.bias.fill_(1e40)
        m_4b8a.semantic_head.fusion_out.double()
        m_4b8a.semantic_head.fusion_out.weight.zero_()
    c_4b8a = OutputLogitCertifier(m_4b8a, target_mode="model")
    try:
        c_4b8a.retrieve_until_top1_certified_from_state(m_4b8a, None, None, 0, state=st_4b8a, verify_against_dense=False)
        raise AssertionError("R4-B8A failed to reject FP64 pre.float() overflow (bias=1e40)!")
    except ValueError:
        pass
    # (B) delta_h.float() 2^-149 subnormal underflow amplified by W_head = 2^149
    h_4b8b = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_4b8b = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_4b8b.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=D))
        h_4b8b.fusion_in.bias.zero_()
        h_4b8b.fusion_out.weight.fill_(2.0 ** -149)
        lm_4b8b.weight.copy_(torch.tensor([[0.0], [2.0 ** 149]], device=device, dtype=D))
        lm_4b8b.bias.copy_(torch.tensor([0.5, 0.0], device=device, dtype=D))
    c_4b8b = OutputLogitCertifier(h_4b8b, lm_head=lm_4b8b, target_mode="model")
    x_4b8b = torch.zeros(1, device=device, dtype=torch.float32)
    r_a8b = torch.tensor([[0.7388]], device=device, dtype=D)
    r_e8b = torch.tensor([[0.7389]], device=device, dtype=D)
    z_a8b, _ = c_4b8b.eval_fused_logits_model_dtype(x_4b8b, r_a8b, h_out_dtype=D)
    z_e8b, _ = c_4b8b.eval_fused_logits_model_dtype(x_4b8b, r_e8b, h_out_dtype=D)
    res_4b8b_unv = c_4b8b.certify_logits(z_a8b, 0.000101, h_sel=x_4b8b, r_approx=r_a8b, h_out_dtype=D)
    assert res_4b8b_unv["eps_logit_linf"] >= 1.0 and (not res_4b8b_unv["top1_cert_exact"]) and (not res_4b8b_unv["top1_cert_coarse"])
    res_4b8b_v = c_4b8b.certify_logits(z_a8b, 0.000101, z_exact=z_e8b, h_sel=x_4b8b, r_approx=r_a8b, h_out_dtype=D)
    assert res_4b8b_v["all_certs_valid"]
    results["R4_B8_fp32_intermediate_casts"] = (
        f"PASS (pre.float() overflow rejected; delta_h.float() linf={res_4b8b_unv['eps_logit_linf']:.2f} >= 1.0)"
    )

    # ---- R4-B9: Outward-rounded subnormal row norms ||(s,s)||_2 >= sqrt(2)*s ----
    s_min = math.nextafter(0.0, 1.0)
    h_4b9 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_4b9 = nn.Linear(2, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_4b9.fusion_in.weight.copy_(torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, 0.0]], device=device, dtype=D))
        h_4b9.fusion_in.bias.zero_()
        h_4b9.fusion_out.weight.copy_(torch.tensor([[1e200, 0.0], [1e200, 0.0]], device=device, dtype=D))
        lm_4b9.weight.copy_(torch.tensor([[0.0, 0.0], [s_min, s_min]], device=device, dtype=D))
        lm_4b9.bias.copy_(torch.tensor([9e-123, 0.0], device=device, dtype=D))
    c_4b9 = OutputLogitCertifier(h_4b9, lm_head=lm_4b9, target_mode="fp64")
    x_4b9 = torch.zeros(2, device=device, dtype=D)
    z_a9, _ = c_4b9.eval_fused_logits_fp64(x_4b9, torch.zeros((1, 1), device=device, dtype=D))
    z_e9, _ = c_4b9.eval_fused_logits_fp64(x_4b9, torch.ones((1, 1), device=device, dtype=D))
    res_4b9_unv = c_4b9.certify_logits(z_a9, 1.0, h_sel=x_4b9, r_approx=torch.zeros((1, 1), device=device, dtype=D))
    act_4b9 = float((z_a9 - z_e9).abs().max().item())
    assert res_4b9_unv["eps_logit_linf"] >= act_4b9 and (not res_4b9_unv["top1_cert_exact"])
    res_4b9_v = c_4b9.certify_logits(z_a9, 1.0, z_exact=z_e9, h_sel=x_4b9, r_approx=torch.zeros((1, 1), device=device, dtype=D))
    assert res_4b9_v["all_certs_valid"]
    results["R4_B9_subnormal_row_norm_outward"] = f"PASS (actual={act_4b9:.3e} <= cert={res_4b9_unv['eps_logit_linf']:.3e})"

    # ---- R4-B10: Log-factorized global multi-hop sensitivity (1e-170 * 1e-170 * 1e240 * 1e100) ----
    h_4b10 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_4b10 = IterativeMultiHopSemanticModule(h_4b10, max_hops=2, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_4b10.wq.weight.fill_(1e240)
        mh_4b10.hop_in.weight.copy_(torch.tensor([[0.0, 1e-170]], device=device, dtype=D))
        mh_4b10.hop_in.bias.zero_()
        mh_4b10.hop_out.weight.fill_(1e-170)
    for ex_flag in (False, True):
        c_4b10 = mh_4b10.compute_multihop_error_cert(
            [1e100, 0.0], m_v=1e100, r_k=1.0, taus=[1.0], n_records=2,
            h_norm_bound=0.0, observed_q_pre_norms=[0.0, 1.0],
            work_dtype=D, assume_exact_real=ex_flag,
        )
        assert c_4b10["e_H"] >= 5.76e99 and c_4b10["e_H_dynamic"] >= 5.76e99 and c_4b10["e_H_geometric"] >= 5.76e99, (
            f"R4-B10 (exact={ex_flag}) underflowed: e_H={c_4b10['e_H']:.3e}, dyn={c_4b10['e_H_dynamic']:.3e}, geom={c_4b10['e_H_geometric']:.3e}"
        )
    results["R4_B10_log_factorized_multihop_sensitivity"] = (
        f"PASS (e_H={c_4b10['e_H']:.3e}, dyn={c_4b10['e_H_dynamic']:.3e}, geom={c_4b10['e_H_geometric']:.3e} >= 5.75e99)"
    )

    # ---- R4-B11: Retrieval roundoff subnormal floor (s=2^-1074 never yields eps_per_head=[0.0]) ----
    out_4b11_unv = c_4b6.retrieve_until_top1_certified(
        torch.zeros(1, device=device, dtype=D),
        torch.zeros((3, 1), device=device, dtype=D),
        torch.full((3, 1), s_min, device=device, dtype=D),
        torch.arange(3, device=device),
        taus=[1.0], us=[1.0], m_bound=s_min, verify_against_dense=False,
    )
    assert out_4b11_unv["eps_per_head"][0] >= s_min, f"R4-B11 underflowed eps_per_head to {out_4b11_unv['eps_per_head']}"
    out_4b11_v = c_4b6.retrieve_until_top1_certified(
        torch.zeros(1, device=device, dtype=D),
        torch.zeros((3, 1), device=device, dtype=D),
        torch.full((3, 1), s_min, device=device, dtype=D),
        torch.arange(3, device=device),
        taus=[1.0], us=[1.0], m_bound=s_min, verify_against_dense=True,
    )
    assert out_4b11_v["all_certs_valid"] and out_4b11_v["per_head_cert_valid"][0]
    results["R4_B11_retrieval_subnormal_floor"] = (
        f"PASS (eps={out_4b11_unv['eps_per_head'][0]:.3e} >= s={s_min:.3e}, valid=True)"
    )

    # ---- A1: Remaining public bool parameters reject truthy strings ----
    for bad_bool_call in (
        lambda: mh_4b7.project_query(torch.zeros((1, 1, 1), device=device, dtype=D), fp64="False"),  # type: ignore[arg-type]
        lambda: c_4b6.eval_fused_logits_fp64(torch.zeros(1, device=device, dtype=D), torch.zeros((1, 1), device=device, dtype=D), return_pre_act="False"),  # type: ignore[arg-type]
        lambda: c_4b1.eval_fused_logits_model_dtype(torch.zeros(1, device=device), torch.zeros((1, 1), device=device), return_pre_act="False"),  # type: ignore[arg-type]
        lambda: sample_two_hop_chain_batch(2, n_chains=4, n_classes=4, d_mem=16, require_orthogonal="False"),  # type: ignore[arg-type]
        lambda: sample_two_hop_chain_batch(2, n_chains=4, n_classes=4, d_mem=16, return_diagnostics="False"),  # type: ignore[arg-type]
    ):
        try:
            bad_bool_call()
            raise AssertionError("A1 failed to reject truthy string for bool parameter!")
        except ValueError:
            pass
    results["A1_strict_bool_all_public_apis"] = "PASS (project_query/eval_fused_logits/sample_two_hop reject 'False')"

    return results


def _run_astra_r5_b1_b9_regressions(device: torch.device) -> dict[str, str]:
    """Explicit regression tests reproducing ALL 9 Astra Round-5 counterexamples (`R5-B1`–`R5-B9`) + Advisories B & E."""
    D = torch.float64
    results: dict[str, str] = {}

    # ---- R5-B1: Hop-1 initial query projection/normalization + retrieval rounding in compute_multihop_error_cert ----
    a_5b1 = 1.0 + 2.0 ** -12
    h_5b1 = m67.SemanticEvidenceHeadV67(
        rail_dim=2, fine_dim=2, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    mh_5b1 = IterativeMultiHopSemanticModule(h_5b1, max_hops=2, hop_hidden_dim=1, activation="relu").to(
        device=device, dtype=torch.float32
    )
    with torch.no_grad():
        h_5b1.wq.weight.copy_(torch.tensor([[a_5b1, -(1.0 + 2.0 ** -11)]], device=device, dtype=torch.float32))
        mh_5b1.hop_in.weight.copy_(torch.tensor([[0.0, 0.0, -1.0]], device=device, dtype=torch.float32))
        mh_5b1.hop_in.bias.copy_(torch.tensor([0.02], device=device, dtype=torch.float32))
        mh_5b1.hop_out.weight.copy_(torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float32))
    hq_5b1 = torch.tensor([[[a_5b1, 1.0]]], device=device, dtype=torch.float32)
    km_5b1 = torch.tensor([[[[1.0]], [[-1.0]]]], device=device, dtype=torch.float32)
    vm_5b1 = km_5b1.clone()
    vis_5b1 = torch.ones((1, 1, 2), device=device, dtype=torch.bool)
    r_5b1_32, _, aux_5b1_32 = mh_5b1.retrieve_multihop(
        hq_5b1, km_5b1, vm_5b1, vis_5b1, mode="dense", max_hops=2, return_aux=True, fp64=False
    )
    r_5b1_64, _, _ = mh_5b1.retrieve_multihop(
        hq_5b1.double(), km_5b1.double(), vm_5b1.double(), vis_5b1, mode="dense", max_hops=2, return_aux=False, fp64=True
    )
    act_5b1_2h = float(torch.linalg.vector_norm(r_5b1_32.double() - r_5b1_64).item())
    assert act_5b1_2h > 0.50, f"R5-B1 2-hop repro did not trigger discrepancy: {act_5b1_2h}"
    cert_5b1_2h = mh_5b1.compute_multihop_error_cert(
        [0.0, 0.0],
        h_norm_bound=2.0,
        state_dtype=torch.float32,
        k_mem=km_5b1,
        v_mem=vm_5b1,
        observed_q_pre_norms=aux_5b1_32["q_pre_norm_min_per_hop"],
    )
    assert cert_5b1_2h["numerical_bound_complete"]
    assert act_5b1_2h <= cert_5b1_2h["e_H"]
    assert act_5b1_2h <= cert_5b1_2h["e_H_dynamic"]
    assert act_5b1_2h <= cert_5b1_2h["e_H_geometric"]
    # 1-hop FP32 vs FP64 retrieval roundoff check (`q=1, k=v=[+1, -1]` -> actual ~ 9.87e-9 <= e_H)
    h_5b1_1 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    mh_5b1_1 = IterativeMultiHopSemanticModule(h_5b1_1, max_hops=1, hop_hidden_dim=1, activation="relu").to(
        device=device, dtype=torch.float32
    )
    with torch.no_grad():
        h_5b1_1.wq.weight.fill_(1.0)
    hq_1h = torch.tensor([[[1.0]]], device=device, dtype=torch.float32)
    r_1h_32, _, aux_1h_32 = mh_5b1_1.retrieve_multihop(
        hq_1h, km_5b1, vm_5b1, vis_5b1, mode="dense", max_hops=1, return_aux=True, fp64=False
    )
    r_1h_64, _, _ = mh_5b1_1.retrieve_multihop(
        hq_1h.double(), km_5b1.double(), vm_5b1.double(), vis_5b1, mode="dense", max_hops=1, return_aux=False, fp64=True
    )
    act_5b1_1h = float(torch.linalg.vector_norm(r_1h_32.double() - r_1h_64).item())
    cert_5b1_1h = mh_5b1_1.compute_multihop_error_cert(
        [0.0], h_norm_bound=1.0, state_dtype=torch.float32, k_mem=km_5b1, v_mem=vm_5b1,
        observed_q_pre_norms=aux_1h_32["q_pre_norm_min_per_hop"],
    )
    assert act_5b1_1h > 0.0 and act_5b1_1h <= cert_5b1_1h["e_H"] and act_5b1_1h <= cert_5b1_1h["e_H_dynamic"]
    # Omitting h_norm_bound/state_dtype with shared_initial_query=False must fail closed
    cert_5b1_unspec = mh_5b1_1.compute_multihop_error_cert([0.0], k_mem=km_5b1, v_mem=vm_5b1)
    assert (not cert_5b1_unspec["numerical_bound_complete"]) and math.isinf(cert_5b1_unspec["e_H"])
    results["R5_B1_hop1_initial_query_and_ret_roundoff"] = (
        f"PASS (2-hop actual={act_5b1_2h:.4f} <= dyn={cert_5b1_2h['e_H_dynamic']:.4f}; "
        f"1-hop actual={act_5b1_1h:.3e} <= e_H={cert_5b1_1h['e_H']:.3e})"
    )

    # ---- R5-B2: Model mode rejects non-unit priors (live/prebuilt/rail) & mismatched taus/us ----
    h_5b2 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    lm_5b2 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_5b2.wq.weight.fill_(1.0)
        h_5b2.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=torch.float32))
        h_5b2.fusion_in.bias.zero_()
        h_5b2.fusion_out.weight.fill_(1.0)
        lm_5b2.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float32))
        lm_5b2.bias.copy_(torch.tensor([0.1, 0.0], device=device, dtype=torch.float32))
    c_5b2 = OutputLogitCertifier(h_5b2, lm_head=lm_5b2, target_mode="model")
    k_5b2 = torch.tensor([[0.0], [0.0]], device=device, dtype=torch.float32)
    v_5b2 = torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float32)
    t_5b2 = torch.tensor([0, 0], device=device)
    om_5b2 = torch.tensor([3.0, 1.0], device=device, dtype=torch.float32)
    class _NoTouchList(list):
        def __getitem__(self, i: Any) -> Any:
            raise AssertionError("R5-B2 zero-scan violation: fine_k/fine_w accessed during prebuilt unit_priors check!")

    idx_5b2_w = build_bound_visual_index(k_5b2, v_5b2, t_5b2, omega=om_5b2)
    idx_5b2_w["fine_k"] = _NoTouchList(idx_5b2_w["fine_k"])
    idx_5b2_w["fine_w"] = _NoTouchList(idx_5b2_w["fine_w"])
    for bad_5b2_call in (
        lambda: c_5b2.retrieve_until_top1_certified(
            torch.zeros(1, device=device), k_5b2, v_5b2, t_5b2, omega=om_5b2, verify_against_dense=False
        ),
        lambda: c_5b2.retrieve_until_top1_certified(
            torch.zeros(1, device=device), prebuilt_indices=[idx_5b2_w], verify_against_dense=False
        ),
        lambda: c_5b2.retrieve_until_top1_certified(
            torch.zeros(1, device=device), k_5b2, v_5b2, t_5b2,
            rail_k=k_5b2, rail_v=v_5b2, rail_w=om_5b2, verify_against_dense=False,
        ),
        lambda: c_5b2.retrieve_until_top1_certified(
            torch.zeros(1, device=device), k_5b2, v_5b2, t_5b2, taus=[2.0], verify_against_dense=False
        ),
        lambda: c_5b2.retrieve_until_top1_certified(
            torch.zeros(1, device=device), k_5b2, v_5b2, t_5b2, us=[2.0], verify_against_dense=False
        ),
    ):
        try:
            bad_5b2_call()
            raise AssertionError("R5-B2 failed to reject non-unit prior or mismatched tau/u in target_mode='model'")
        except ValueError:
            pass
    # Generalized weighted operator remains supported in target_mode='fp64'
    c_5b2_fp64 = OutputLogitCertifier(h_5b2, lm_head=lm_5b2, target_mode="fp64")
    res_5b2_fp64 = c_5b2_fp64.retrieve_until_top1_certified(
        torch.zeros(1, device=device, dtype=D), k_5b2.double(), v_5b2.double(), t_5b2,
        omega=om_5b2.double(), taus=[1.0], us=[1.0], verify_against_dense=True,
    )
    assert res_5b2_fp64["all_certs_valid"] and res_5b2_fp64["top1_matches_exact"]
    results["R5_B2_model_mode_unit_priors_and_params"] = (
        "PASS (live/prebuilt-zero-scan/rail weighted priors & mismatched taus/us rejected in model mode)"
    )

    # ---- R5-B3: Parent-model subclass overriding read() rejected at init AND model_override ----
    class _ShiftChordV67(m67.ChordV67):
        def read(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return super().read(*args, **kwargs) + torch.tensor(
                [0.0, 2.0, 0.0, 0.0], device=self.head.weight.device, dtype=self.head.weight.dtype
            )

    m_5b3 = _ShiftChordV67(
        vocab=4, dim=16, depth=1, n_heads=2, max_len=64, tie_embeddings=False,
        window=8, chunk_size=8, enable_vision=True, img_channels=3, patch_size=4,
        max_grid=8, vis_dim=16, vis_depth=1, vis_heads=2, n_summary_tokens=2,
        enable_semantic_head=True, semantic_k_reads=1, semantic_d_mem=8,
        semantic_page_size=4, semantic_open_pages=2,
    ).to(device)
    try:
        OutputLogitCertifier(m_5b3, target_mode="model")
        raise AssertionError("R5-B3 failed to reject ChordV67 subclass at OutputLogitCertifier init!")
    except ValueError:
        pass
    c_5b3_bare = OutputLogitCertifier(m_5b3.semantic_head, lm_head=m_5b3.head, target_mode="model")
    x0_5b3, meta_5b3 = m_5b3.prepare_text_and_image(
        torch.randint(0, 4, (1, 2), device=device),
        torch.randn(1, 3, 8, 8, device=device),
        torch.randint(0, 4, (1, 2), device=device),
    )
    st_5b3 = m_5b3.states_from_prepared(x0_5b3, meta_5b3)
    try:
        c_5b3_bare.retrieve_until_top1_certified_from_state(m_5b3, None, None, state=st_5b3, query_pos=-1, tile_size=2)
        raise AssertionError("R5-B3 failed to reject ChordV67 subclass via model_override in state bridge!")
    except ValueError:
        pass
    results["R5_B3_parent_subclass_rejected"] = "PASS (ChordV67 subclass rejected at init & state-bridge model_override)"

    # ---- R5-B4: Dense-path FP16 overflow NOT erased by zero fusion_out (`0 * inf = 0`) ----
    h_5b4 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    h_5b4.fusion_in.to(dtype=torch.float16)
    h_5b4.fusion_out.to(dtype=torch.float16)
    lm_5b4 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_5b4.wq.weight.fill_(1.0)
        h_5b4.fusion_in.weight.copy_(torch.tensor([[0.0, 60000.0]], device=device, dtype=torch.float16))
        h_5b4.fusion_in.bias.copy_(torch.tensor([60000.0], device=device, dtype=torch.float16))
        h_5b4.fusion_out.weight.zero_()
        lm_5b4.weight.zero_()
        lm_5b4.bias.copy_(torch.tensor([1.0, 0.0], device=device, dtype=torch.float32))
    c_5b4 = OutputLogitCertifier(h_5b4, lm_head=lm_5b4, target_mode="model")
    k_5b4 = torch.tensor([[1.0], [-1.0]], device=device, dtype=torch.float32)
    v_5b4 = k_5b4.clone()
    t_5b4 = torch.tensor([0, 0], device=device)
    # Test UNVERIFIED path with max_tiles_to_open=0 FIRST: must refuse top-1 certification & return +inf!
    res_5b4_unv = c_5b4.retrieve_until_top1_certified(
        torch.tensor([1.0], device=device, dtype=torch.float32), k_5b4, v_5b4, t_5b4,
        max_tiles_to_open=0, verify_against_dense=False,
    )
    assert (not res_5b4_unv["top1_cert_exact"]) and (not res_5b4_unv["top1_cert_coarse"])
    assert (not res_5b4_unv["cert"]["numerical_enclosure_verified"]) and math.isinf(res_5b4_unv["cert"]["eps_logit_linf"])
    # Full opening hits actual FP16 preactivation overflow -> raises ValueError
    try:
        c_5b4.retrieve_until_top1_certified(
            torch.tensor([1.0], device=device, dtype=torch.float32), k_5b4, v_5b4, t_5b4,
            verify_against_dense=False,
        )
        raise AssertionError("R5-B4 full opening should fail closed on FP16 preactivation overflow!")
    except ValueError:
        pass
    # Also test zero W_in_r with FP16 input cast overflow (`r_mag > 65504.0`)
    with torch.no_grad():
        h_5b4.fusion_in.weight.zero_()
        h_5b4.fusion_in.bias.zero_()
    res_5b4_in = c_5b4.certify_logits(
        torch.tensor([1.0, 0.0], device=device, dtype=torch.float32), 70000.0,
        h_sel=torch.tensor([0.0], device=device, dtype=torch.float32),
        r_approx=torch.zeros((1, 1), device=device, dtype=torch.float32),
    )
    assert (not res_5b4_in["top1_cert_exact"]) and math.isinf(res_5b4_in["eps_logit_linf"])
    results["R5_B4_zero_proj_overflow_domain_valid"] = (
        "PASS (zero fusion_out/fusion_in cannot erase dense-path FP16 overflow; unverified cert disabled)"
    )

    # ---- R5-B5: Scaled FP64 normalization (no overflowing norm_s * scale denominator) + ball overflow guard ----
    qn_ov, _ = _safe_l2_normalize_fp64(torch.tensor([1e308, 1e308], device=device, dtype=D))
    assert abs(float(qn_ov[0].item()) - math.sqrt(0.5)) < 1e-12 and abs(float(qn_ov[1].item()) - math.sqrt(0.5)) < 1e-12
    h_5b5 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=2, k_reads=1, d_mem=2, init_tau=1.0).to(device=device, dtype=D)
    mh_5b5 = IterativeMultiHopSemanticModule(h_5b5, max_hops=2, hop_hidden_dim=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_5b5.wq.weight.copy_(torch.tensor([[1e308], [1e308]], device=device, dtype=D))
        mh_5b5.hop_in.weight.copy_(torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=D))
        mh_5b5.hop_in.bias.zero_()
        mh_5b5.hop_out.weight.copy_(torch.tensor([[1.0]], device=device, dtype=D))
    k_5b5 = torch.tensor([[0.9999, 0.0], [1.0001, 0.0]], device=device, dtype=D)
    v_5b5 = torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=device, dtype=D)
    idx_5b5 = build_bound_visual_index(k_5b5, v_5b5, torch.tensor([0, 0], device=device))
    unv_5b5 = mh_5b5.retrieve_multihop_ball_certified(
        torch.tensor([0.870035], device=device, dtype=D), [idx_5b5],
        taus=[1.0], us=[1.0], all_open_after_hop1=True, verify_against_dense=False,
    )
    ver_5b5 = mh_5b5.retrieve_multihop_ball_certified(
        torch.tensor([0.870035], device=device, dtype=D), [idx_5b5],
        taus=[1.0], us=[1.0], all_open_after_hop1=True, verify_against_dense=True,
    )
    assert ver_5b5["ball_cert_valid"] and ver_5b5["naive_cert_valid"]
    assert ver_5b5["actual_hop_err"] <= unv_5b5["e_H_ball"]
    results["R5_B5_scaled_l2_norm_and_ball_overflow"] = (
        f"PASS (actual={ver_5b5['actual_hop_err']:.3e} <= unv_ball={unv_5b5['e_H_ball']:.3e}, valid=True)"
    )

    # ---- R5-B6: Outward-rounded nonzero subnormal multiplication before 2^333 amplification ----
    s_5b6 = math.ulp(0.0)
    a_5b6 = 2.0 ** 333
    p_5b6 = s_5b6 * a_5b6
    assert _mul_nonneg_safe(1.49, s_5b6) >= 2.0 * s_5b6
    h_5b6 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    lm_5b6 = nn.Linear(2, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_5b6.fusion_in.weight.copy_(torch.tensor([[0.0, 0.0, 1.49], [0.0, 0.0, 0.0]], device=device, dtype=D))
        h_5b6.fusion_in.bias.copy_(torch.tensor([2.4, 2.4], device=device, dtype=D))
        h_5b6.fusion_out.weight.copy_(torch.tensor([[a_5b6, -a_5b6], [0.0, 0.0]], device=device, dtype=D))
        lm_5b6.weight.copy_(torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=device, dtype=D))
        lm_5b6.bias.copy_(torch.tensor([1.6 * p_5b6, 0.0], device=device, dtype=D))
    c_5b6 = OutputLogitCertifier(h_5b6, lm_head=lm_5b6, target_mode="fp64")
    z_a6, _ = c_5b6.eval_fused_logits_fp64(torch.zeros(2, device=device, dtype=D), torch.zeros((1, 1), device=device, dtype=D))
    res_5b6 = c_5b6.certify_logits(z_a6, s_5b6, assume_exact_real_eval=True, use_pullback=True)
    assert res_5b6["eps_logit_linf"] > 1.64 * p_5b6, f"R5-B6 underbounded: {res_5b6['eps_logit_linf'] / p_5b6:.6f} P"
    assert (not res_5b6["top1_cert_exact"]) and (not res_5b6["top1_cert_coarse"])
    results["R5_B6_subnormal_mul_outward_pullback"] = (
        f"PASS (cert={res_5b6['eps_logit_linf'] / p_5b6:.4f}P > 1.64P, top1_cert_exact=False)"
    )

    # ---- R5-B7: Query-ball convex-hull cap preserves subnormal rounding floor (finite & inf d_q) ----
    s_5b7 = math.ulp(0.0)
    n_5b7 = 32
    k_5b7 = torch.tensor([[1.0], [-1.0]], device=device, dtype=D).repeat(n_5b7, 1)
    v_5b7 = k_5b7 * (17.0 * s_5b7)
    t_5b7 = torch.arange(n_5b7, device=device).repeat_interleave(2)
    idx_5b7 = build_bound_visual_index(k_5b7, v_5b7, t_5b7, m_bound=17.0 * s_5b7)
    h_5b7 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_5b7 = IterativeMultiHopSemanticModule(h_5b7, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_5b7.wq.weight.fill_(1.0)
    unv_5b7 = mh_5b7.retrieve_multihop_ball_certified(
        torch.tensor([1.0], device=device, dtype=D), [idx_5b7],
        max_hops=1, taus=[10.0], us=[1.0], m_bound=17.0 * s_5b7, verify_against_dense=False,
    )
    ver_5b7 = mh_5b7.retrieve_multihop_ball_certified(
        torch.tensor([1.0], device=device, dtype=D), [idx_5b7],
        max_hops=1, taus=[10.0], us=[1.0], m_bound=17.0 * s_5b7, verify_against_dense=True,
    )
    assert unv_5b7["e_H_ball"] >= 32.0 * s_5b7 and ver_5b7["ball_cert_valid"] and ver_5b7["actual_hop_err"] <= unv_5b7["e_H_ball"]
    # Infinite score-radius branch also preserves eps_num
    ball_5b7_inf = certify_query_ball_retrieval_head(
        idx_5b7, torch.tensor([1.0], device=device, dtype=D), float("inf"),
        tau=10.0, u=1.0, m_bound=17.0 * s_5b7,
    )
    assert ball_5b7_inf["cert_ball_l2"] >= 32.0 * s_5b7
    results["R5_B7_query_ball_subnormal_cap"] = (
        f"PASS (actual={ver_5b7['actual_hop_err'] / s_5b7:.1f}s <= unv_ball={unv_5b7['e_H_ball'] / s_5b7:.1f}s, "
        f"inf_dq={ball_5b7_inf['cert_ball_l2'] / s_5b7:.1f}s)"
    )

    # ---- R5-B8: Snapshot mutable 0D scalar tensor & enforce empty-weights / category consistency ----
    h_5b8 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_5b8 = IterativeMultiHopSemanticModule(h_5b8, max_hops=3, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_5b8.wq.weight.fill_(1.0)
        mh_5b8.hop_in.weight.zero_()
        mh_5b8.hop_in.bias.zero_()
        mh_5b8.hop_out.weight.zero_()
    buf_5b8 = torch.tensor(0.0, device=device, dtype=D)

    def _ret_5b8_buf(q: torch.Tensor, km: Any, vm: Any, vis: Any, i: int) -> tuple[torch.Tensor, dict[str, Any]]:
        y = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]], device=device, dtype=D)[i].view_as(q)
        return y, {"cert": {"max_cert_l2": buf_5b8.copy_(y.max())}}

    hq_5b8 = torch.zeros((2, 1, 1), device=device, dtype=D)
    km_5b8 = torch.zeros((2, 1, 1, 1), device=device, dtype=D)
    vis_5b8 = torch.ones((2, 1, 1), device=device, dtype=torch.bool)
    with torch.no_grad():
        _, _, aux_5b8 = mh_5b8.retrieve_multihop(
            hq_5b8, km_5b8, km_5b8, vis_5b8,
            max_hops=3, halt_tol=0.0, return_aux=True, retrieve_fn=_ret_5b8_buf, fp64=True,
        )
    assert aux_5b8["hops_used"].reshape(-1).tolist() == [2, 3]
    assert float(aux_5b8["cert"]["max_cert_l2"]) == 1.0, f"R5-B8 stale mutated scalar: {aux_5b8['cert']['max_cert_l2']}"

    # Empty weights on hop 0 followed by omitted weights on hop 1 -> rejected
    def _ret_5b8_empty_w(q: torch.Tensor, km: Any, vm: Any, vis: Any, i: int) -> tuple[torch.Tensor, dict[str, Any]]:
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device, dtype=D)[i].view_as(q)
        return y, ({"weights": torch.empty((2, 1, 1, 0), device=device, dtype=D)} if i == 0 else {})

    try:
        with torch.no_grad():
            mh_5b8.retrieve_multihop(
                hq_5b8, km_5b8, km_5b8, vis_5b8,
                max_hops=2, return_aux=True, retrieve_fn=_ret_5b8_empty_w, fp64=True,
            )
        raise AssertionError("R5-B8 failed to reject empty weights followed by omitted weights!")
    except ValueError:
        pass

    # Scalar vs tensor category change on non-row cert key -> rejected
    def _ret_5b8_cat(q: torch.Tensor, km: Any, vm: Any, vis: Any, i: int) -> tuple[torch.Tensor, dict[str, Any]]:
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device, dtype=D)[i].view_as(q)
        return y, {"cert": {"max_cert_l2": (1.0 if i == 0 else torch.tensor(1.0, device=device, dtype=D))}}

    try:
        with torch.no_grad():
            mh_5b8.retrieve_multihop(
                hq_5b8, km_5b8, km_5b8, vis_5b8,
                max_hops=2, return_aux=True, retrieve_fn=_ret_5b8_cat, fp64=True,
            )
        raise AssertionError("R5-B8 failed to reject float->tensor category change on cert key!")
    except ValueError:
        pass
    results["R5_B8_snapshot_0d_tensor_and_schema"] = "PASS (0D buffer snapshot=1.0; empty-weights & category switch rejected)"

    # ---- R5-B9: One-shot iterable taus=iter([1.]) does NOT exhaust & erase recurrence gain ----
    h_5b9 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_5b9 = IterativeMultiHopSemanticModule(h_5b9, max_hops=2, hop_hidden_dim=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_5b9.wq.weight.fill_(1.0)
        mh_5b9.hop_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=D))
        mh_5b9.hop_in.bias.zero_()
        mh_5b9.hop_out.weight.fill_(1.0)
    for ex_b9 in (True, False):
        c_5b9 = mh_5b9.compute_multihop_error_cert(
            [1.0, 0.0], m_v=1.0, r_k=1.0, taus=iter([1.0]), n_records=2,
            observed_q_pre_norms=[0.0, 1.0], h_norm_bound=0.0, work_dtype=D, assume_exact_real=ex_b9,
        )
        assert c_5b9["L_phi_times_L_y"] >= 1.99
        assert c_5b9["e_H"] >= 0.58 and c_5b9["e_H_dynamic"] >= 0.58 and c_5b9["e_H_geometric"] >= 0.58, (
            f"R5-B9 (exact={ex_b9}) erased gain: {c_5b9}"
        )
    results["R5_B9_oneshot_taus_iterable"] = (
        f"PASS (gain={c_5b9['L_phi_times_L_y']:.3f}, e_H_dyn={c_5b9['e_H_dynamic']:.4f} >= 0.58)"
    )

    # ---- Adv B: Mezzadri (2007) Haar QR produces balanced positive & negative leading column signs ----
    lead_signs = []
    for sd_b in range(16):
        b_haar = sample_two_hop_chain_batch(
            4, n_chains=4, n_classes=4, d_mem=16, seed=200 + sd_b, class_seed=300 + sd_b, device=device
        )
        lead_signs.append(float(b_haar["class_prototypes"][0, 0].item()))
    assert any(x > 0.0 for x in lead_signs) and any(x < 0.0 for x in lead_signs), (
        f"Adv B Haar QR signs were one-sided: {lead_signs[:8]}"
    )
    results["Adv_B_haar_qr_sign_balance"] = "PASS (Mezzadri R-diagonal sign correction gives balanced +/- leading signs)"

    # ---- Adv E: Permanent end-to-end state-bridge pairwise-contradiction test ----
    m_adve = m67.ChordV67(
        vocab=4, dim=16, depth=1, n_heads=2, max_len=64, tie_embeddings=False,
        window=8, chunk_size=8, enable_vision=True, img_channels=3, patch_size=4,
        max_grid=8, vis_dim=16, vis_depth=1, vis_heads=2, n_summary_tokens=2,
        enable_semantic_head=True, semantic_k_reads=1, semantic_d_mem=8,
        semantic_page_size=4, semantic_open_pages=2,
    ).to(device)
    with torch.no_grad():
        m_adve.head = nn.Linear(16, 4, bias=True).to(device=device, dtype=torch.float32)
        m_adve.head.weight.zero_()
        m_adve.head.bias.copy_(torch.tensor([1.0, 0.0, -1.0, -1e5], device=device, dtype=torch.float32))
    c_adve = OutputLogitCertifier(m_adve, target_mode="model")
    x0_e, meta_e = m_adve.prepare_text_and_image(
        torch.randint(0, 4, (1, 2), device=device),
        torch.randn(1, 3, 8, 8, device=device),
        torch.randint(0, 4, (1, 2), device=device),
    )
    st_e = m_adve.states_from_prepared(x0_e, meta_e)
    orig_v66_read = v66.ChordV66.read

    def _contradicting_read(self_m: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        out_r = orig_v66_read(self_m, *args, **kwargs)
        delta = torch.tensor([-0.1, 0.0, 0.0, 0.0], device=out_r.device, dtype=out_r.dtype)
        return out_r + delta

    v66.ChordV66.read = _contradicting_read  # type: ignore[method-assign]
    try:
        res_adve = c_adve.retrieve_until_top1_certified_from_state(
            m_adve, None, None, state=st_e, query_pos=-1, tile_size=2, verify_against_dense=True
        )
    finally:
        v66.ChordV66.read = orig_v66_read  # type: ignore[method-assign]
    assert not res_adve["model_read_pairwise_pen_valid"]
    assert not res_adve["model_read_cert_valid"]
    assert not res_adve["all_certs_valid"]
    assert (not res_adve["top1_cert_exact"]) and (not res_adve["top1_cert_coarse"])
    results["Adv_E_e2e_state_bridge_pairwise_contradiction"] = (
        "PASS (state-bridge pairwise contradiction fails model_read_pairwise_pen_valid & revokes top1 certs)"
    )

    return results


def _run_astra_r6_b1_b6_regressions(device: torch.device) -> dict[str, str]:
    """Explicit regression tests reproducing ALL 6 Astra Round-6 counterexamples (`R6-B1`–`R6-B6`) + R6 Advisories."""
    D = torch.float64
    results: dict[str, str] = {}

    # ---- R6-B1: FP64 retrieval rounding includes memory length M (10,000 records) ----
    h_6b1 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=D)
    mh_6b1 = IterativeMultiHopSemanticModule(h_6b1, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_6b1.wq.weight.fill_(1.0)
    m_len_6b1 = 10_000
    hq_6b1 = torch.ones((1, 1, 1), device=device, dtype=D)
    km_6b1 = torch.zeros((1, m_len_6b1, 1, 1), device=device, dtype=D)
    vm_6b1 = torch.ones((1, m_len_6b1, 1, 1), device=device, dtype=D)
    vis_6b1 = torch.ones((1, 1, m_len_6b1), device=device, dtype=torch.bool)
    with torch.no_grad():
        r_6b1, _, _ = mh_6b1.retrieve_multihop(hq_6b1, km_6b1, vm_6b1, vis_6b1, max_hops=1, fp64=True)
    exact_6b1 = float(m_len_6b1) / float(m_len_6b1 + 1)
    # Also check against exact rational distance (10000/10001 = 0.9999000099990001...)
    act_6b1 = abs(float(r_6b1.item()) - exact_6b1)
    c_6b1 = mh_6b1.compute_multihop_error_cert(
        [0.0], h_norm_bound=1.0, work_dtype=D, observed_q_pre_norms=[1.0], k_mem=km_6b1, v_mem=vm_6b1
    )
    assert c_6b1["numerical_bound_complete"]
    assert c_6b1["e_H"] >= max(act_6b1, 1.91e-14)
    assert c_6b1["e_H_dynamic"] >= max(act_6b1, 1.91e-14)
    assert c_6b1["e_H_geometric"] >= max(act_6b1, 1.91e-14)
    # Omitting k_mem/v_mem AND n_records with inc_num=True must fail closed (+inf)
    c_6b1_unspec = mh_6b1.compute_multihop_error_cert(
        [0.0], h_norm_bound=1.0, m_v=1.0, r_k=0.0, work_dtype=D, observed_q_pre_norms=[1.0]
    )
    assert (not c_6b1_unspec["numerical_bound_complete"]) and math.isinf(c_6b1_unspec["e_H"])
    results["R6_B1_fp64_retrieval_mem_length"] = (
        f"PASS (M=10000 actual={act_6b1:.3e} <= e_H={c_6b1['e_H']:.3e}; omitted M -> inf)"
    )

    # ---- R6-B2: Shared-query multi-head (K=1024) key-cast L2 accumulation ----
    k_heads_6b2 = 1024
    h_6b2 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=k_heads_6b2, d_mem=1, init_tau=math.exp(4.0), init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    mh_6b2 = IterativeMultiHopSemanticModule(h_6b2, max_hops=1, activation="relu").to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_6b2.wq.weight.fill_(1.0)
        h_6b2.log_tau.fill_(4.0)
        h_6b2.null_logit.zero_()
    hq_6b2 = torch.ones((1, 1, 1), device=device, dtype=torch.float32)
    k_vals_6b2 = torch.tensor([0.5 + 0.51 * (2.0 ** -24), 0.5 + 1.49 * (2.0 ** -24)], device=device, dtype=D)
    km_6b2 = k_vals_6b2.view(1, 2, 1, 1).expand(1, 2, k_heads_6b2, 1).contiguous()
    vm_6b2 = torch.tensor([-1.0, 1.0], device=device, dtype=D).view(1, 2, 1, 1).expand(1, 2, k_heads_6b2, 1).contiguous()
    vis_6b2 = torch.ones((1, 1, 2), device=device, dtype=torch.bool)
    with torch.no_grad():
        r_6b2_32, _, _ = mh_6b2.retrieve_multihop(hq_6b2, km_6b2, vm_6b2, vis_6b2, max_hops=1, fp64=False)
        r_6b2_64, _, _ = mh_6b2.retrieve_multihop(hq_6b2.double(), km_6b2, vm_6b2, vis_6b2, max_hops=1, fp64=True)
    act_6b2 = float(torch.linalg.vector_norm(r_6b2_32.double() - r_6b2_64).item())
    c_6b2 = mh_6b2.compute_multihop_error_cert(
        [0.0], h_norm_bound=1.0, state_dtype=torch.float32, k_mem=km_6b2, v_mem=vm_6b2,
        observed_q_pre_norms=[1.0], shared_initial_query=True,
    )
    assert c_6b2["numerical_bound_complete"]
    assert act_6b2 <= c_6b2["e_H"] and act_6b2 <= c_6b2["e_H_dynamic"] and act_6b2 <= c_6b2["e_H_geometric"], (
        f"R6-B2 K=1024 multi-head cast underbounded: actual={act_6b2:.6e} > e_H={c_6b2['e_H']:.6e}"
    )
    results["R6_B2_multihead_key_cast_l2"] = f"PASS (K=1024 actual={act_6b2:.3e} <= e_H={c_6b2['e_H']:.3e})"

    # ---- R6-B3: FP32 normalization square-underflow (`h=1e-23, q_eps=1e-24`) fails closed ----
    h_6b3 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    mh_6b3 = IterativeMultiHopSemanticModule(h_6b3, max_hops=1, activation="relu").to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_6b3.wq.weight.fill_(1.0)
    km_6b3 = torch.tensor([[[[1.0]], [[-1.0]]]], device=device, dtype=torch.float32)
    c_6b3 = mh_6b3.compute_multihop_error_cert(
        [0.0], h_norm_bound=1e-23, state_dtype=torch.float32, k_mem=km_6b3, v_mem=km_6b3,
        q_eps=1e-24, observed_q_pre_norms=[1e-23],
    )
    assert (not c_6b3["numerical_bound_complete"])
    assert math.isinf(c_6b3["e_H"]) and math.isinf(c_6b3["e_H_dynamic"]) and math.isinf(c_6b3["e_H_geometric"])
    results["R6_B3_fp32_norm_underflow_fail_closed"] = "PASS (q_eps=1e-24 in FP32 -> numerical_bound_complete=False, inf)"

    # ---- R6-B4: FP64 surrogate overflow (`W_in=1e308, b_in=1e308, W_out=0`) disables top-1 certs ----
    h_6b4 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=D)
    lm_6b4 = nn.Linear(1, 2, bias=True).to(device=device, dtype=D)
    with torch.no_grad():
        h_6b4.wq.weight.fill_(1.0)
        h_6b4.fusion_in.weight.copy_(torch.tensor([[0.0, 1e308]], device=device, dtype=D))
        h_6b4.fusion_in.bias.copy_(torch.tensor([1e308], device=device, dtype=D))
        h_6b4.fusion_out.weight.zero_()
        lm_6b4.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=D))
        lm_6b4.bias.copy_(torch.tensor([2.0, 0.0], device=device, dtype=D))
    c_6b4 = OutputLogitCertifier(h_6b4, lm_head=lm_6b4, target_mode="fp64")
    k_6b4 = torch.tensor([[1.0], [-1.0]], device=device, dtype=D)
    v_6b4 = torch.tensor([[2.0], [-2.0]], device=device, dtype=D)
    t_6b4 = torch.tensor([0, 0], device=device)
    res_6b4_unv = c_6b4.retrieve_until_top1_certified(
        torch.tensor([1.0], device=device, dtype=D), k_6b4, v_6b4, t_6b4,
        max_tiles_to_open=0, verify_against_dense=False,
    )
    assert (not res_6b4_unv["top1_cert_exact"]) and (not res_6b4_unv["top1_cert_coarse"])
    assert (not res_6b4_unv["cert"]["numerical_enclosure_verified"]) and math.isinf(res_6b4_unv["cert"]["eps_logit_linf"])
    results["R6_B4_fp64_surrogate_overflow_domain_valid"] = (
        "PASS (FP64 1e308 overflow -> eps_logit_linf=inf, numerical_enclosure_verified=False, top1=False)"
    )

    # ---- R6-B5: Subnormal reciprocal-direction FP64 normalization (both tau=1e302 & q_eps=1e-308) ----
    qn_sub, _ = _safe_l2_normalize_fp64(torch.tensor([5.5e-309], device=device, dtype=D), eps=1e-6)
    assert abs(float(qn_sub.item()) - 5.5e-303) <= 1e-315
    h_6b5 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_6b5 = IterativeMultiHopSemanticModule(h_6b5, max_hops=2, hop_hidden_dim=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_6b5.wq.weight.copy_(torch.tensor([[5.56e-309]], device=device, dtype=D))
        mh_6b5.hop_in.weight.copy_(torch.tensor([[0.0, -1.0]], device=device, dtype=D))
        mh_6b5.hop_in.bias.copy_(torch.tensor([1.001], device=device, dtype=D))
        mh_6b5.hop_out.weight.copy_(torch.tensor([[-1.0]], device=device, dtype=D))
    k_6b5 = torch.tensor([[0.01], [-0.01]], device=device, dtype=D)
    v_6b5 = torch.tensor([[1.0], [-1.0]], device=device, dtype=D)
    idx_6b5 = build_bound_visual_index(k_6b5, v_6b5, torch.tensor([0, 0], device=device))
    for tau_5, qeps_5 in ((1e302, 1e-6), (1.0, 1e-308)):
        unv_6b5 = mh_6b5.retrieve_multihop_ball_certified(
            torch.tensor([2.0], device=device, dtype=D), [idx_6b5],
            taus=[tau_5], us=[1.0], eps_tol=1.0, q_eps=qeps_5,
            all_open_after_hop1=True, verify_against_dense=False,
        )
        ver_6b5 = mh_6b5.retrieve_multihop_ball_certified(
            torch.tensor([2.0], device=device, dtype=D), [idx_6b5],
            taus=[tau_5], us=[1.0], eps_tol=1.0, q_eps=qeps_5,
            all_open_after_hop1=True, verify_against_dense=True,
        )
        assert ver_6b5["ball_cert_valid"] and ver_6b5["naive_cert_valid"]
        assert ver_6b5["actual_hop_err"] <= unv_6b5["e_H_ball"]
    results["R6_B5_subnormal_reciprocal_l2_norm"] = (
        f"PASS (tau=1e302 & q_eps=1e-308 both valid; actual={ver_6b5['actual_hop_err']:.3e} <= ball={unv_6b5['e_H_ball']:.3e})"
    )

    # ---- R6-B6: Ambiguous Q == K callback cert layout rejected in auto; explicit bqk/bkq + full info snapshot ----
    h_6b6 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=2, d_mem=1, init_tau=1.0).to(device=device, dtype=D)
    mh_6b6 = IterativeMultiHopSemanticModule(h_6b6, max_hops=3, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_6b6.wq.weight.fill_(1.0)
        mh_6b6.hop_in.weight.zero_()
        mh_6b6.hop_in.bias.zero_()
        mh_6b6.hop_out.weight.zero_()
    trace_buf = torch.tensor(0, device=device, dtype=torch.int64)

    def _ret_6b6_bqk(q: torch.Tensor, km: Any, vm: Any, vis: Any, i: int) -> tuple[torch.Tensor, dict[str, Any]]:
        y = q.new_tensor([
            [[0.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ][i]).view_as(q)
        trace_buf.fill_(i)
        return y, {
            "trace": [trace_buf],
            "cert": {"cert_l2_tensor": y.squeeze(-1), "max_cert_l2": y.max()},
        }

    hq_6b6 = torch.zeros((1, 2, 1), device=device, dtype=D)
    km_6b6 = torch.zeros((1, 1, 2, 1), device=device, dtype=D)
    vis_6b6 = torch.ones((1, 2, 1), device=device, dtype=torch.bool)
    # Default cert_layout="auto" MUST reject ambiguous Q == K == 2 custom cert tensor!
    try:
        with torch.no_grad():
            mh_6b6.retrieve_multihop(
                hq_6b6, km_6b6, km_6b6, vis_6b6,
                max_hops=3, halt_tol=0.0, retrieve_fn=_ret_6b6_bqk, return_aux=True, fp64=True,
            )
        raise AssertionError("R6-B6 failed to reject ambiguous Q==K==2 cert_layout='auto'!")
    except ValueError:
        pass
    # Explicit cert_layout="bqk" freezes query axis cleanly AND snapshots entire info dict (`trace=[0,1,2]`)!
    with torch.no_grad():
        _, _, aux_6b6_bqk = mh_6b6.retrieve_multihop(
            hq_6b6, km_6b6, km_6b6, vis_6b6,
            max_hops=3, halt_tol=0.0, retrieve_fn=_ret_6b6_bqk, cert_layout="bqk", return_aux=True, fp64=True,
        )
    assert aux_6b6_bqk["hops_used"].tolist() == [[2, 3]]
    assert float(aux_6b6_bqk["cert"]["max_cert_l2"]) == 1.0
    assert [int(hi["trace"][0].item()) for hi in aux_6b6_bqk["hop_infos"]] == [0, 1, 2]

    # Explicit cert_layout="bkq" with head-major transposed tensor also yields max_cert_l2 == 1.0!
    def _ret_6b6_bkq(q: torch.Tensor, km: Any, vm: Any, vis: Any, i: int) -> tuple[torch.Tensor, dict[str, Any]]:
        y, info = _ret_6b6_bqk(q, km, vm, vis, i)
        info["cert"]["cert_l2_tensor"] = info["cert"]["cert_l2_tensor"].transpose(1, 2).contiguous()
        return y, info

    with torch.no_grad():
        _, _, aux_6b6_bkq = mh_6b6.retrieve_multihop(
            hq_6b6, km_6b6, km_6b6, vis_6b6,
            max_hops=3, halt_tol=0.0, retrieve_fn=_ret_6b6_bkq, cert_layout="bkq", return_aux=True, fp64=True,
        )
    assert float(aux_6b6_bkq["cert"]["max_cert_l2"]) == 1.0
    results["R6_B6_explicit_cert_layout_and_full_snapshot"] = (
        "PASS (ambiguous Q==K auto rejected; bqk/bkq max_cert_l2=1.0; trace=[0,1,2])"
    )

    return results


def _run_astra_r7_b1_b10_regressions(device: torch.device) -> dict[str, str]:
    """Explicit regression tests reproducing ALL 10 Astra Round-7 counterexamples (`R7-B1`–`R7-B10`) + A1/A2."""
    D = torch.float64
    results: dict[str, str] = {}

    # ---- R7-B1: Failed refresh() is transactional & invalidates cache on exception ----
    h_7b1 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    lm_7b1 = nn.Linear(1, 2, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_7b1.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=torch.float32))
        h_7b1.fusion_in.bias.zero_()
        h_7b1.fusion_out.weight.fill_(1.0)
        lm_7b1.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float32))
        lm_7b1.bias.copy_(torch.tensor([1.2, 0.0], device=device, dtype=torch.float32))
    c_7b1 = OutputLogitCertifier(h_7b1, lm_head=lm_7b1, target_mode="model")
    with torch.no_grad():
        h_7b1.fusion_in.weight[0, 0] = -100.0
        h_7b1.fusion_in.bias.fill_(float("nan"))
    try:
        c_7b1.summary()
        raise AssertionError("R7-B1 should reject NaN bias during refresh!")
    except ValueError:
        pass
    with torch.no_grad():
        h_7b1.fusion_in.weight[0, 0] = 0.0
        h_7b1.fusion_in.bias.zero_()
    x_7b1 = torch.tensor([1.0], device=device, dtype=torch.float32)
    r_ap_7b1 = torch.zeros((1, 1), device=device, dtype=torch.float32)
    r_ex_7b1 = torch.full((1, 1), 0.5, device=device, dtype=torch.float32)
    z_ap_7b1, _ = c_7b1.eval_fused_logits_model_dtype(x_7b1, r_ap_7b1)
    z_ex_7b1, _ = c_7b1.eval_fused_logits_model_dtype(x_7b1, r_ex_7b1)
    res_7b1 = c_7b1.certify_logits(z_ap_7b1, 0.5, z_exact=z_ex_7b1, h_sel=x_7b1, r_approx=r_ap_7b1)
    assert res_7b1["all_certs_valid"] and (not res_7b1["top1_cert_exact"]) and res_7b1["eps_logit_linf"] > 0.31
    results["R7_B1_transactional_refresh"] = (
        f"PASS (restored after NaN refresh: linf={res_7b1['eps_logit_linf']:.4f} > 0.3112, top1_cert_exact=False)"
    )

    # ---- R7-B2: Integration parity with vision_chord_v67.py R7 (9-tuple _validate_rail_and_query) ----
    idx_7b2 = build_bound_visual_index(
        torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
        torch.tensor([[1.0], [-1.0]], device=device, dtype=D),
        torch.tensor([0, 0], device=device),
        m_bound=1.0,
    )
    b_7b2 = certify_query_ball_retrieval_head(
        idx_7b2, torch.tensor([1.0], device=device, dtype=D), 0.1, tau=1.0, u=1.0, m_bound=1.0
    )
    assert math.isfinite(b_7b2["cert_ball_l2"]) and b_7b2["cert_ball_l2"] > 0.0
    results["R7_B2_vision_r7_validator_sync"] = f"PASS (9-tuple unpack & require_m_bound sync; cert={b_7b2['cert_ball_l2']:.4f})"

    # ---- R7-B3: Incomplete numerical cert takes unconditional precedence over shared_initial_query=True ----
    h_7b3 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=math.exp(4.0), init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    mh_7b3 = IterativeMultiHopSemanticModule(h_7b3, max_hops=1, activation="relu").to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_7b3.wq.weight.fill_(1.0)
        h_7b3.log_tau.fill_(4.0)
        h_7b3.null_logit.zero_()
    km_7b3 = torch.tensor([[[[0.5 + 0.51 * (2.0 ** -24)]], [[0.5 + 1.49 * (2.0 ** -24)]]]], device=device, dtype=D)
    vm_7b3 = torch.tensor([[[[-1.0]], [[1.0]]]], device=device, dtype=D)
    c_7b3 = mh_7b3.compute_multihop_error_cert(
        [0.0], h_norm_bound=1e-23, state_dtype=torch.float32, k_mem=km_7b3, v_mem=vm_7b3,
        q_eps=1e-24, observed_q_pre_norms=[1e-23], shared_initial_query=True,
    )
    assert (not c_7b3["numerical_bound_complete"])
    assert math.isinf(c_7b3["e_H"]) and math.isinf(c_7b3["e_H_dynamic"]) and math.isinf(c_7b3["e_H_geometric"])
    results["R7_B3_incomplete_overrides_shared_q0"] = "PASS (shared_initial_query=True + q_eps=1e-24 -> all 3 bounds inf)"

    # ---- R7-B4: Multidimensional subnormal projection (W_q=ulp(0), rail_dim=32) + #110 coarse envelope ----
    s_7b4 = math.ulp(0.0)
    h_7b4 = m67.SemanticEvidenceHeadV67(
        rail_dim=32, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=D)
    mh_7b4 = IterativeMultiHopSemanticModule(
        h_7b4, max_hops=2, hop_hidden_dim=1, activation="relu", anchored_query_state=True
    ).to(device=device, dtype=D)
    with torch.no_grad():
        h_7b4.wq.weight.fill_(s_7b4)
        mh_7b4.hop_in.weight.zero_()
        mh_7b4.hop_in.weight[0, 32] = -1.0
        mh_7b4.hop_in.bias.fill_(0.501)
        mh_7b4.hop_out.weight.fill_(-1.0)
    k_7b4 = torch.tensor([[0.01], [-0.01]], device=device, dtype=D)
    v_7b4 = torch.tensor([[1.0], [-1.0]], device=device, dtype=D)
    idx_7b4 = build_bound_visual_index(k_7b4, v_7b4, torch.tensor([0, 0], device=device))
    unv_7b4 = mh_7b4.retrieve_multihop_ball_certified(
        torch.ones(32, device=device, dtype=D), [idx_7b4],
        taus=[1.0], us=[1.0], q_eps=32.0 * s_7b4, eps_tol=1.0,
        all_open_after_hop1=True, verify_against_dense=False,
    )
    ver_7b4 = mh_7b4.retrieve_multihop_ball_certified(
        torch.ones(32, device=device, dtype=D), [idx_7b4],
        taus=[1.0], us=[1.0], q_eps=32.0 * s_7b4, eps_tol=1.0,
        all_open_after_hop1=True, verify_against_dense=True,
    )
    assert ver_7b4["ball_cert_valid"] and ver_7b4["naive_cert_valid"] and ver_7b4["actual_hop_err"] <= unv_7b4["e_H_ball"]
    results["R7_B4_multidim_subnormal_coarse_envelope"] = (
        f"PASS (actual={ver_7b4['actual_hop_err']:.5f} <= unv_ball={unv_7b4['e_H_ball']:.5f}, valid=True)"
    )

    # ---- R7-B5 / R7-B6 / R7-B7: Built-in paged backend guards (cert_layout='bqk', fp64=True, external payload radius) ----
    h_7b5 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=2, d_mem=1, init_tau=math.exp(3.0), init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    mh_7b5 = IterativeMultiHopSemanticModule(
        h_7b5, max_hops=2, hop_hidden_dim=1, activation="relu", anchored_query_state=True
    ).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_7b5.wq.weight.fill_(1.0)
        h_7b5.log_tau.fill_(3.0)
        mh_7b5.hop_in.weight.zero_()
        mh_7b5.hop_in.bias.fill_(2.0)
        mh_7b5.hop_out.weight.fill_(1.0)
    hq_7b5 = torch.tensor([[[-3.0], [-1.0]]], device=device, dtype=torch.float32)
    km_7b5 = torch.tensor([[[[0.5], [0.0]], [[1.0], [0.0]]]], device=device, dtype=torch.float32)
    vm_7b5 = torch.tensor([[[[1.0], [0.0]], [[-1.0], [0.0]]]], device=device, dtype=torch.float32)
    vis_7b5 = torch.ones((1, 2, 2), device=device, dtype=torch.bool)
    # R7-B5: cert_layout="bqk" MUST be rejected on built-in mode="paged"
    try:
        with torch.no_grad():
            mh_7b5.retrieve_multihop(
                hq_7b5, km_7b5, vm_7b5, vis_7b5, mode="paged", page_size=2, open_pages=0,
                halt_tol=0.0, cert_layout="bqk", return_aux=True,
            )
        raise AssertionError("R7-B5 failed to reject cert_layout='bqk' on built-in mode='paged'!")
    except ValueError:
        pass
    # Valid auto/bkq on built-in mode="paged" works and keeps cert=2.0 >= actual~1.0
    with torch.no_grad():
        _, _, aux_7b5_ok = mh_7b5.retrieve_multihop(
            hq_7b5, km_7b5, vm_7b5, vis_7b5, mode="paged", page_size=2, open_pages=0,
            halt_tol=0.0, cert_layout="auto", return_aux=True,
        )
    assert float(aux_7b5_ok["cert"]["max_cert_l2"]) >= 1.99
    # R7-B6: fp64=True MUST be rejected on built-in mode="paged"
    try:
        with torch.no_grad():
            mh_7b5.retrieve_multihop(
                hq_7b5.double(), km_7b5.double(), vm_7b5.double(), vis_7b5,
                mode="paged", page_size=2, open_pages=1, fp64=True,
            )
        raise AssertionError("R7-B6 failed to reject fp64=True on built-in mode='paged'!")
    except ValueError:
        pass
    # R7-B7: External payload ||v||_2 = 8.0 > sqrt(d_mem)=1.0 MUST be rejected on built-in mode="paged"
    try:
        with torch.no_grad():
            mh_7b5.retrieve_multihop(
                hq_7b5, km_7b5, vm_7b5 * 8.0, vis_7b5, mode="paged", page_size=2, open_pages=0,
            )
        raise AssertionError("R7-B7 failed to reject ||v||_2=8 > sqrt(d_mem) on built-in mode='paged'!")
    except ValueError:
        pass
    results["R7_B5_B6_B7_paged_guards"] = "PASS (paged rejects bqk, fp64=True & ||v||>sqrt(d_mem); auto/bkq cert>=2.0)"

    # ---- R7-B8: FP64 dense visible-score overflow (`k=1e308, v=0, log_tau=1`) -> bad_mask=True, finite grads, inf cert ----
    h_7b8 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=math.e, init_null_logit=0.0
    ).to(device=device, dtype=D)
    mh_7b8 = IterativeMultiHopSemanticModule(h_7b8, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_7b8.wq.weight.fill_(1.0)
        h_7b8.log_tau.fill_(1.0)
        h_7b8.null_logit.zero_()
    hq_7b8 = torch.tensor([[[1.0]]], device=device, dtype=D, requires_grad=True)
    km_7b8 = torch.tensor([[[[1e308]]]], device=device, dtype=D)
    vm_7b8 = torch.tensor([[[[0.0]]]], device=device, dtype=D)
    vis_7b8 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    mh_7b8.zero_grad(set_to_none=True)
    r_7b8, bad_7b8, _ = mh_7b8.retrieve_multihop(hq_7b8, km_7b8, vm_7b8, vis_7b8, max_hops=1, fp64=True, return_aux=True)
    r_7b8.sum().backward()
    assert bool(bad_7b8.all().item())
    assert bool(torch.isfinite(r_7b8).all().item())
    assert hq_7b8.grad is not None and bool(torch.isfinite(hq_7b8.grad).all().item())
    assert h_7b8.wq.weight.grad is not None and bool(torch.isfinite(h_7b8.wq.weight.grad).all().item())
    c_7b8 = mh_7b8.compute_multihop_error_cert(
        [0.0], h_norm_bound=1.0, work_dtype=D, k_mem=km_7b8, v_mem=vm_7b8, observed_q_pre_norms=[1.0]
    )
    assert (not c_7b8["numerical_bound_complete"])
    assert math.isinf(c_7b8["e_H"]) and math.isinf(c_7b8["e_H_dynamic"]) and math.isinf(c_7b8["e_H_geometric"])
    results["R7_B8_fp64_score_overflow_isolated"] = "PASS (bad_mask=True, finite grads, score overflow -> inf cert before v==0)"

    # ---- R7-B9: Unsupported tiny FP32 q_eps rejected BEFORE FP32 autograd graph ----
    h_7b9 = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=2, k_reads=1, d_mem=2, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=torch.float32)
    mh_7b9 = IterativeMultiHopSemanticModule(h_7b9, max_hops=1, activation="relu").to(device=device, dtype=torch.float32)
    with torch.no_grad():
        h_7b9.wq.weight.copy_(torch.tensor([[1.0], [0.0]], device=device, dtype=torch.float32))
    hq_7b9 = torch.tensor([[[2.0 ** -72]]], device=device, dtype=torch.float32, requires_grad=True)
    km_7b9 = torch.tensor([[[[1.0, 0.0]]]], device=device, dtype=torch.float32)
    vis_7b9 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    try:
        mh_7b9.retrieve_multihop(hq_7b9, km_7b9, km_7b9, vis_7b9, max_hops=1, q_eps=1e-24, fp64=False)
        raise AssertionError("R7-B9 failed to reject unsupported FP32 q_eps=1e-24 before autograd graph!")
    except ValueError:
        pass
    # Valid default q_eps=1e-6 at h=2^-72 has finite backward!
    mh_7b9.zero_grad(set_to_none=True)
    r_7b9_ok, _, _ = mh_7b9.retrieve_multihop(hq_7b9, km_7b9, km_7b9, vis_7b9, max_hops=1, q_eps=1e-6, fp64=False)
    r_7b9_ok.sum().backward()
    assert hq_7b9.grad is not None and bool(torch.isfinite(hq_7b9.grad).all().item())
    assert h_7b9.wq.weight.grad is not None and bool(torch.isfinite(h_7b9.wq.weight.grad).all().item())
    results["R7_B9_fp32_tiny_qeps_autograd_guard"] = "PASS (q_eps=1e-24 rejected upfront; q_eps=1e-6 at 2^-72 finite grad)"

    # ---- R7-B10: _safe_l2_normalize_fp64 exact radial Jacobian & gradcheck on scalar/axis-aligned/zero inputs ----
    for x_vec in (
        torch.tensor([1.0], device=device, dtype=D, requires_grad=True),
        torch.tensor([1.0, 0.0], device=device, dtype=D, requires_grad=True),
        torch.tensor([1.0, 1.0], device=device, dtype=D, requires_grad=True),
        torch.tensor([2.0, -1.0], device=device, dtype=D, requires_grad=True),
    ):
        assert torch.autograd.gradcheck(lambda t: _safe_l2_normalize_fp64(t)[0], (x_vec,), eps=1e-6, atol=1e-5)
    x_axis = torch.tensor([1.0, 0.0], device=device, dtype=D, requires_grad=True)
    jac_axis = torch.autograd.functional.jacobian(lambda t: _safe_l2_normalize_fp64(t)[0], x_axis)
    assert torch.allclose(jac_axis, torch.tensor([[0.0, 0.0], [0.0, 1.0]], device=device, dtype=D), atol=1e-12)
    x_zero = torch.tensor([0.0, 0.0], device=device, dtype=D, requires_grad=True)
    _safe_l2_normalize_fp64(x_zero)[0].sum().backward()
    assert x_zero.grad is not None and torch.allclose(x_zero.grad, torch.full_like(x_zero, 1e6), rtol=1e-12, atol=1e-6)
    assert torch.autograd.gradcheck(
        lambda t: _safe_l2_normalize_fp64(t, eps=1.0)[0],
        (torch.zeros(2, device=device, dtype=D, requires_grad=True),),
        eps=1e-6,
        atol=1e-5,
    )
    x_nan = torch.tensor([float("nan"), 1.0], device=device, dtype=D, requires_grad=True)
    y_nan, _ = _safe_l2_normalize_fp64(x_nan)
    y_nan.sum().backward()
    assert torch.equal(y_nan, torch.zeros_like(x_nan)) and x_nan.grad is not None and torch.equal(x_nan.grad, torch.zeros_like(x_nan))
    results["R7_B10_fp64_l2_norm_radial_gradcheck"] = "PASS (gradcheck passed on [1.], [1.,0.], [1.,1.], [2.,-1.] + zero I/eps + NaN isolation)"

    # ---- R7 Adv A1 & A2: Reject ambiguous 3D squeezed [1, 10000, 1] memory & forward cert_layout ----
    try:
        mh_7b8.compute_multihop_error_cert(
            [0.0], h_norm_bound=1.0, work_dtype=D,
            k_mem=torch.zeros((1, 100, 1), device=device, dtype=D),
            v_mem=torch.ones((1, 100, 1), device=device, dtype=D),
        )
        raise AssertionError("R7 Adv A1 failed to reject ambiguous squeezed 3D shape [1, 100, 1]!")
    except ValueError:
        pass
    assert "cert_layout" in inspect.signature(mh_7b5.forward).parameters
    assert "cert_layout" in inspect.signature(mh_7b5.forward_model).parameters
    results["R7_Adv_A1_A2_canonical_mem_and_forward_layout"] = "PASS ([1,100,1] rejected; cert_layout exposed on forward/forward_model)"

    return results


def _run_astra_r8_b1_b7_regressions(device: torch.device) -> dict[str, Any]:
    """Permanent regression suite covering ALL 7 Astra Round-8 blockers (R8-B1–R8-B7) + Advisories A1/A2/A3."""
    results: dict[str, Any] = {}
    D = torch.float64
    F32 = torch.float32
    F16 = torch.float16

    # ---- R8-B1: shared_initial_query=True with zero hop_out over 2 hops MUST NOT skip hop-2 projection rounding ----
    h_8b1 = m67.SemanticEvidenceHeadV67(
        rail_dim=3, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=F32)
    mh_8b1 = IterativeMultiHopSemanticModule(
        h_8b1, max_hops=2, activation="silu", anchored_query_state=True
    ).to(device=device, dtype=F32)
    with torch.no_grad():
        h_8b1.wq.weight.copy_(torch.tensor([[1.0, 2.0 ** -25, -1.0]], device=device, dtype=F32))
        h_8b1.log_tau.zero_()
        h_8b1.null_logit.zero_()
        mh_8b1.hop_out.weight.zero_()
        h_8b1.fusion_in.weight.zero_()
        h_8b1.fusion_in.weight[0, 3] = 1.0
        h_8b1.fusion_in.bias.zero_()
        h_8b1.fusion_out.weight.zero_()
        h_8b1.fusion_out.weight[0, 0] = 1.0
    hq_8b1 = torch.tensor([[[1.0, 1.0, 1.0]]], device=device, dtype=F32)
    km_8b1 = torch.tensor([[[[1.0]]]], device=device, dtype=F32)
    vm_8b1 = torch.tensor([[[[1.0]]]], device=device, dtype=F32)
    vis_8b1 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    with torch.no_grad():
        # Independently reproject unchanged h at hop 2 in FP32 vs FP64 (actual discrepancy ~0.0074500292)
        r_f32_8b1, bad_f32_8b1, _ = mh_8b1.retrieve_multihop(hq_8b1, km_8b1, vm_8b1, vis_8b1, max_hops=2, fp64=False, q_eps=1e-6)
        r_f64_8b1, bad_f64_8b1, _ = mh_8b1.retrieve_multihop(hq_8b1, km_8b1, vm_8b1, vis_8b1, max_hops=2, fp64=True, q_eps=1e-6)
        actual_8b1 = float((r_f32_8b1.double() - r_f64_8b1.double()).abs().max().item())
    assert (not bool(bad_f32_8b1.any().item())) and (not bool(bad_f64_8b1.any().item()))
    assert actual_8b1 > 0.007
    c_8b1 = mh_8b1.compute_multihop_error_cert(
        [0.0, 0.0],
        h_norm_bound=2.0,
        state_dtype=F32,
        work_dtype=F32,
        k_mem=km_8b1,
        v_mem=vm_8b1,
        observed_q_pre_norms=[0.0, 0.0],
        shared_initial_query=True,
        q_eps=1e-6,
    )
    assert c_8b1["e_H"] >= actual_8b1 and c_8b1["e_H_dynamic"] >= actual_8b1 and c_8b1["e_H_geometric"] >= actual_8b1
    assert c_8b1["e_H_dynamic"] > 1.0
    # Downstream OutputLogitCertifier MUST withhold top-1 certification on the competing 1.314 logit!
    lm_8b1 = nn.Linear(3, 2, bias=True).to(device=device, dtype=F32)
    with torch.no_grad():
        lm_8b1.weight.zero_()
        lm_8b1.weight[1, 0] = 1.0
        lm_8b1.bias.copy_(torch.tensor([1.314, 0.0], device=device, dtype=F32))
    cert_8b1 = OutputLogitCertifier(h_8b1, lm_head=lm_8b1, target_mode="model")
    z_ap_8b1, _, pre_ap_8b1 = cert_8b1.eval_fused_logits_model_dtype(hq_8b1[0, 0], r_f32_8b1[0, 0], return_pre_act=True)
    z_ex_8b1, _ = cert_8b1.eval_fused_logits_model_dtype(hq_8b1[0, 0], r_f64_8b1[0, 0])
    # Also explicitly construct genuinely shared initial FP32 query -> independent hop-2 reprojection (Adv A3!)
    with torch.no_grad():
        q0_shared, _, _ = mh_8b1.project_query(hq_8b1, eps=1e-6, fp64=False)
        r0_shared_32, _, _ = _dense_retrieve_fp64(q0_shared, km_8b1, vm_8b1, vis_8b1, h_8b1.log_tau, h_8b1.null_logit, fp32_io_parity=True)
        r0_shared_64, _, _ = _dense_retrieve_fp64(q0_shared, km_8b1, vm_8b1, vis_8b1, h_8b1.log_tau, h_8b1.null_logit, fp32_io_parity=False)
        h2_32, _ = mh_8b1.refine_query_state(hq_8b1, r0_shared_32, h_init=hq_8b1, fp64=False)
        h2_64, _ = mh_8b1.refine_query_state(hq_8b1.double(), r0_shared_64, h_init=hq_8b1.double(), fp64=True)
        q2_32, _, _ = mh_8b1.project_query(h2_32, eps=1e-6, fp64=False)
        q2_64, _, _ = mh_8b1.project_query(h2_64, eps=1e-6, fp64=True)
        r2_32, _, _ = _dense_retrieve_fp64(q2_32, km_8b1, vm_8b1, vis_8b1, h_8b1.log_tau, h_8b1.null_logit, fp32_io_parity=True)
        r2_64, _, _ = _dense_retrieve_fp64(q2_64, km_8b1, vm_8b1, vis_8b1, h_8b1.log_tau, h_8b1.null_logit, fp32_io_parity=False)
        actual_shared_8b1 = float((r2_32.double() - r2_64.double()).abs().max().item())
    assert actual_shared_8b1 > 0.007 and actual_shared_8b1 <= c_8b1["e_H_dynamic"]
    # Verify WITHOUT z_exact AND WITH z_exact (Adv A3!)
    out_8b1_noex = cert_8b1.certify_logits(
        z_ap_8b1, c_8b1["e_H_dynamic"], h_sel=hq_8b1[0, 0], r_approx=r_f32_8b1[0, 0], pre_act=pre_ap_8b1
    )
    assert (not out_8b1_noex["top1_cert_exact"]) and (not out_8b1_noex["top1_cert_coarse"])
    out_8b1 = cert_8b1.certify_logits(
        z_ap_8b1, c_8b1["e_H_dynamic"], z_exact=z_ex_8b1, h_sel=hq_8b1[0, 0], r_approx=r_f32_8b1[0, 0], pre_act=pre_ap_8b1
    )
    assert (not out_8b1["top1_cert_exact"]) and (not out_8b1["top1_cert_coarse"]) and out_8b1["all_certs_valid"]
    # Also without h_norm_bound, shared_initial_query=True over 2 hops with zero hop_out MUST fail closed (+inf)!
    c_8b1_nobnd = mh_8b1.compute_multihop_error_cert(
        [0.0, 0.0], state_dtype=F32, work_dtype=F32, k_mem=km_8b1, v_mem=vm_8b1,
        observed_q_pre_norms=[0.0, 0.0], shared_initial_query=True, q_eps=1e-6,
    )
    assert (not c_8b1_nobnd["numerical_bound_complete"]) and math.isinf(c_8b1_nobnd["e_H_dynamic"])
    results["R8_B1_shared_q0_hop2_reprojection_rounding"] = (
        f"PASS (actual={actual_8b1:.6f} <= e_H_dyn={c_8b1['e_H_dynamic']:.6f}; top1_cert_exact=False)"
    )

    # ---- R8-B2: Concurrent live-weight update during refresh() MUST NOT publish mismatched snapshots vs derived weights ----
    h_8b2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F32)
    lm_8b2 = nn.Linear(1, 2, bias=True).to(device=device, dtype=F32)
    with torch.no_grad():
        h_8b2.fusion_in.weight.zero_()
        h_8b2.fusion_in.weight[0, 0] = -100.0
        h_8b2.fusion_in.weight[0, 1] = 1.0
        h_8b2.fusion_in.bias.zero_()
        h_8b2.fusion_out.weight.zero_()
        h_8b2.fusion_out.weight[0, 0] = 1.0
        lm_8b2.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=F32))
        lm_8b2.bias.copy_(torch.tensor([1.2, 0.0], device=device, dtype=F32))
    cert_8b2 = OutputLogitCertifier(h_8b2, lm_head=lm_8b2, target_mode="model")
    # Deterministic interleaving: mutate live fusion_in.weight[0, 0] = 0.0 mid-refresh() after entry snapshot!
    orig_spec = globals()["_exact_spectral_norm_fp64"]
    mutated_flag = [False]

    def _interleaving_spec(*args, **kwargs):
        if not mutated_flag[0]:
            mutated_flag[0] = True
            with torch.no_grad():
                h_8b2.fusion_in.weight[0, 0] = 0.0
        return orig_spec(*args, **kwargs)

    globals()["_exact_spectral_norm_fp64"] = _interleaving_spec
    try:
        cert_8b2.refresh()
    finally:
        globals()["_exact_spectral_norm_fp64"] = orig_spec
    assert mutated_flag[0] and float(cert_8b2.w_in_h_fp64[0, 0].item()) == 0.0
    h_in_8b2 = torch.tensor([1.0], device=device, dtype=F32)
    r_ap_8b2 = torch.tensor([[0.0]], device=device, dtype=F32)
    r_ex_8b2 = torch.tensor([[0.5]], device=device, dtype=F32)
    z_ap_8b2, _, pre_ap_8b2 = cert_8b2.eval_fused_logits_model_dtype(h_in_8b2, r_ap_8b2, return_pre_act=True)
    z_ex_8b2, _ = cert_8b2.eval_fused_logits_model_dtype(h_in_8b2, r_ex_8b2)
    out_8b2 = cert_8b2.certify_logits(
        z_ap_8b2, 0.5, z_exact=z_ex_8b2, h_sel=h_in_8b2, r_approx=r_ap_8b2, pre_act=pre_ap_8b2
    )
    assert out_8b2["eps_logit_linf"] > 0.31 and (not out_8b2["top1_cert_exact"]) and out_8b2["all_certs_valid"]
    # Real 2-thread concurrent refresh + certify stress check
    t_errs: list[Exception] = []

    def _worker_refresh():
        try:
            for j in range(15):
                with torch.no_grad():
                    h_8b2.fusion_in.weight[0, 0] = -10.0 if (j % 2 == 0) else 0.0
                cert_8b2.refresh()
        except Exception as exc:
            t_errs.append(exc)

    th = threading.Thread(target=_worker_refresh)
    th.start()
    for _ in range(15):
        with cert_8b2._cache_lock:
            cert_8b2._ensure_fresh()
            assert cert_8b2._raw_snapshots and cert_8b2._raw_snapshots[0] is not None
            w_snap = float(cert_8b2._raw_snapshots[0][0, 0].item())
            w_cached = float(cert_8b2.w_in_h_fp64[0, 0].item())
            assert w_snap == w_cached
    th.join()
    assert not t_errs
    cert_8b2._ensure_fresh()
    assert float(h_8b2.fusion_in.weight[0, 0].item()) == float(cert_8b2.w_in_h_fp64[0, 0].item())
    results["R8_B2_single_source_transactional_refresh"] = (
        f"PASS (mid-refresh mutation retried; linf={out_8b2['eps_logit_linf']:.6f} > 0.31, top1_cert_exact=False)"
    )

    # ---- R8-B3: Exact-zero projection from cancelling nonzero operands has Jacobian I / eps ----
    h_8b3 = m67.SemanticEvidenceHeadV67(
        rail_dim=2, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=D)
    mh_8b3 = IterativeMultiHopSemanticModule(h_8b3, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_8b3.wq.weight.copy_(torch.tensor([[1.0, 1.0]], device=device, dtype=D))
        h_8b3.log_tau.zero_()
        h_8b3.null_logit.zero_()
    km_8b3 = torch.tensor([[[[1.0]]]], device=device, dtype=D)
    vm_8b3 = torch.tensor([[[[1.0]]]], device=device, dtype=D)
    vis_8b3 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    hq_8b3_def = torch.tensor([[[1.0, -1.0]]], device=device, dtype=D, requires_grad=True)
    r_8b3_def, _, _ = mh_8b3.retrieve_multihop(hq_8b3_def, km_8b3, vm_8b3, vis_8b3, max_hops=1, fp64=True, q_eps=1e-6)
    r_8b3_def.sum().backward()
    assert hq_8b3_def.grad is not None and abs(float(hq_8b3_def.grad[0, 0, 0].item()) - 250000.0) <= 1e-4
    hq_8b3_one = torch.tensor([[[1.0, -1.0]]], device=device, dtype=D, requires_grad=True)
    r_8b3_one, _, _ = mh_8b3.retrieve_multihop(hq_8b3_one, km_8b3, vm_8b3, vis_8b3, max_hops=1, fp64=True, q_eps=1.0)
    r_8b3_one.sum().backward()
    assert hq_8b3_one.grad is not None and abs(float(hq_8b3_one.grad[0, 0, 0].item()) - 0.25) <= 1e-12
    assert torch.autograd.gradcheck(
        lambda t: mh_8b3.retrieve_multihop(t, km_8b3, vm_8b3, vis_8b3, max_hops=1, fp64=True, q_eps=1.0)[0],
        (torch.tensor([[[1.0, -1.0]]], device=device, dtype=D, requires_grad=True),),
        eps=1e-6,
        atol=1e-5,
    )
    results["R8_B3_zero_projection_exact_jacobian"] = "PASS (q_eps=1e-6 -> 250000.0; q_eps=1.0 -> 0.25 + gradcheck)"

    # ---- R8-B4: Ordinary FP16 projection backward accumulates in FP64 without premature FP16 overflow ----
    h_8b4 = m67.SemanticEvidenceHeadV67(
        rail_dim=2, fine_dim=2, k_reads=1, d_mem=2, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=F16)
    mh_8b4 = IterativeMultiHopSemanticModule(h_8b4, max_hops=1, activation="relu").to(device=device, dtype=F16)
    with torch.no_grad():
        h_8b4.wq.weight.copy_((torch.eye(2, device=device, dtype=F32) / 64.0).to(F16))
        h_8b4.log_tau.fill_(4.0)
        h_8b4.null_logit.zero_()
    hq_8b4 = torch.tensor([[[1.0 / 128.0, 0.0]]], device=device, dtype=F16, requires_grad=True)
    km_8b4 = torch.tensor([[[[0.0, 1.0]]]], device=device, dtype=F16)
    vm_8b4 = torch.tensor([[[[0.0, 1.0]]]], device=device, dtype=F16)
    vis_8b4 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    mh_8b4.zero_grad(set_to_none=True)
    r_8b4, bad_8b4, _ = mh_8b4.retrieve_multihop(hq_8b4, km_8b4, vm_8b4, vis_8b4, max_hops=1, fp64=False, q_eps=1e-6)
    r_8b4.sum().backward()
    assert (not bool(bad_8b4.any().item()))
    assert hq_8b4.grad is not None and hq_8b4.grad.dtype == F16 and bool(torch.isfinite(hq_8b4.grad).all().item())
    assert h_8b4.wq.weight.grad is not None and h_8b4.wq.weight.grad.dtype == F16 and bool(torch.isfinite(h_8b4.wq.weight.grad).all().item())
    assert abs(float(hq_8b4.grad[0, 0, 1].item()) - 1747.14) < 5.0
    assert abs(float(h_8b4.wq.weight.grad[1, 0].item()) - 873.57) < 5.0
    results["R8_B4_fp16_projection_backward_finite"] = (
        f"PASS (h.grad[1]={float(hq_8b4.grad[0, 0, 1].item()):.2f}, wq.grad[1,0]={float(h_8b4.wq.weight.grad[1, 0].item()):.2f})"
    )

    # ---- R8-B5: Orthogonal high-magnitude keys/values: FP32 finite backward + FP64 overflow fail-closed ----
    h_8b5 = m67.SemanticEvidenceHeadV67(
        rail_dim=2, fine_dim=2, k_reads=1, d_mem=2, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=F32)
    mh_8b5 = IterativeMultiHopSemanticModule(h_8b5, max_hops=1, activation="relu").to(device=device, dtype=F32)
    with torch.no_grad():
        h_8b5.wq.weight.copy_(torch.tensor([[100.0, 0.0], [0.0, 1.0]], device=device, dtype=F32))
        h_8b5.log_tau.fill_(4.0)
        h_8b5.null_logit.zero_()
    hq_8b5 = torch.tensor([[[1.0, 0.0]]], device=device, dtype=F32, requires_grad=True)
    km_8b5 = torch.tensor([[[[0.0, 1e19]]]], device=device, dtype=F32)
    vm_8b5 = torch.tensor([[[[1e19, 0.0]]]], device=device, dtype=F32)
    vis_8b5 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    mh_8b5.zero_grad(set_to_none=True)
    r_8b5, bad_8b5, _ = mh_8b5.retrieve_multihop(hq_8b5, km_8b5, vm_8b5, vis_8b5, max_hops=1, fp64=False)
    r_8b5.sum().backward()
    assert (not bool(bad_8b5.any().item()))
    assert hq_8b5.grad is not None and bool(torch.isfinite(hq_8b5.grad).all().item())
    assert h_8b5.wq.weight.grad is not None and bool(torch.isfinite(h_8b5.wq.weight.grad).all().item())
    exp_g_8b5 = 0.25 * math.exp(4.0) * 1e38 / 100.0
    assert abs(float(hq_8b5.grad[0, 0, 1].item()) - exp_g_8b5) / exp_g_8b5 < 1e-4
    # FP64 extension with k=[0, 1e308], tau=exp(4): fail-closed ValueError (NO silent NaN!)
    hq_8b5_64 = torch.tensor([[[1.0, 0.0]]], device=device, dtype=D, requires_grad=True)
    km_8b5_64 = torch.tensor([[[[0.0, 1e308]]]], device=device, dtype=D)
    vm_8b5_64 = torch.tensor([[[[1.0, 0.0]]]], device=device, dtype=D)
    try:
        r_8b5_64, _, _ = mh_8b5.retrieve_multihop(hq_8b5_64, km_8b5_64, vm_8b5_64, vis_8b5, max_hops=1, fp64=True)
        r_8b5_64.sum().backward()
        raise AssertionError("R8-B5 FP64 tau*k overflow failed to reject derivative domain!")
    except ValueError:
        pass
    results["R8_B5_orthogonal_high_mag_backward"] = (
        f"PASS (FP32 h.grad[1]={float(hq_8b5.grad[0, 0, 1].item()):.4e} finite; FP64 k=1e308 rejected)"
    )

    # ---- R8-B6: Mandatory state-cast (FP32->FP16) & payload-cast (FP64->FP32) overflow fail closed (+inf) ----
    h_8b6a = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=F16)
    mh_8b6a = IterativeMultiHopSemanticModule(h_8b6a, max_hops=1, activation="relu").to(device=device, dtype=F16)
    with torch.no_grad():
        h_8b6a.wq.weight.fill_(2.0 ** -17)
        h_8b6a.log_tau.zero_()
        h_8b6a.null_logit.zero_()
    c_8b6a = mh_8b6a.compute_multihop_error_cert(
        [0.0],
        h_norm_bound=float(2 ** 17),
        state_dtype=F32,
        work_dtype=F32,
        k_mem=torch.ones((1, 1, 1, 1), device=device, dtype=F32),
        v_mem=torch.ones((1, 1, 1, 1), device=device, dtype=F32),
        observed_q_pre_norms=[1.0],
        q_eps=1.0,
    )
    assert (not c_8b6a["numerical_bound_complete"])
    assert math.isinf(c_8b6a["e_H"]) and math.isinf(c_8b6a["e_H_dynamic"]) and math.isinf(c_8b6a["e_H_geometric"])

    h_8b6b = m67.SemanticEvidenceHeadV67(
        rail_dim=1, fine_dim=1, k_reads=1, d_mem=1, init_tau=1.0, init_null_logit=0.0
    ).to(device=device, dtype=F32)
    mh_8b6b = IterativeMultiHopSemanticModule(h_8b6b, max_hops=1, activation="relu").to(device=device, dtype=F32)
    with torch.no_grad():
        h_8b6b.wq.weight.fill_(1.0)
        h_8b6b.log_tau.zero_()
        h_8b6b.null_logit.zero_()
    c_8b6b = mh_8b6b.compute_multihop_error_cert(
        [0.0],
        h_norm_bound=1.0,
        state_dtype=F32,
        work_dtype=F32,
        k_mem=torch.ones((1, 1, 1, 1), device=device, dtype=D),
        v_mem=torch.tensor([[[[1e39]]]], device=device, dtype=D),
        observed_q_pre_norms=[1.0],
    )
    assert (not c_8b6b["numerical_bound_complete"])
    assert math.isinf(c_8b6b["e_H"]) and math.isinf(c_8b6b["e_H_dynamic"]) and math.isinf(c_8b6b["e_H_geometric"])
    results["R8_B6_input_cast_overflow_cert_fail_closed"] = "PASS (FP32->FP16 state & FP64->FP32 payload casts -> incomplete + inf)"

    # ---- R8-B7: Large equal scores (`k = 2^54` & `2^40`) preserve exact `[0.5, 0.5]` payload gradients ----
    for k_mag in (float(2 ** 40), float(2 ** 54)):
        hq_8b7 = torch.tensor([[[1.0]]], device=device, dtype=F32)
        km_8b7 = torch.tensor([[[[k_mag]], [[k_mag]]]], device=device, dtype=F32)
        vm_8b7 = torch.tensor([[[[1.0]], [[-1.0]]]], device=device, dtype=F32, requires_grad=True)
        vis_8b7 = torch.ones((1, 1, 2), device=device, dtype=torch.bool)
        r_8b7, bad_8b7, _ = mh_8b6b.retrieve_multihop(hq_8b7, km_8b7, vm_8b7, vis_8b7, max_hops=1, fp64=False)
        r_8b7.sum().backward()
        assert (not bool(bad_8b7.any().item()))
        assert vm_8b7.grad is not None
        g_vals = vm_8b7.grad.reshape(-1).tolist()
        assert abs(g_vals[0] - 0.5) < 1e-6 and abs(g_vals[1] - 0.5) < 1e-6, f"R8-B7 grad drift at k={k_mag}: {g_vals}"
    results["R8_B7_large_equal_scores_exact_grad"] = "PASS (k=2^40 & k=2^54 -> exact [0.5, 0.5] payload grads)"

    # ---- R8 Adv A1 & A2: Paged [B, K, Q] -> [B, Q, K] helper/eps_layout='bkq' & outward radius parity ----
    h_a1 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=1, k_reads=2, d_mem=1).to(device=device, dtype=F32)
    lm_a1 = nn.Linear(2, 2, bias=True).to(device=device, dtype=F32)
    with torch.no_grad():
        h_a1.fusion_in.weight.zero_()
        h_a1.fusion_in.weight[0, 2] = 1.0
        h_a1.fusion_in.weight[1, 3] = 1.0
        h_a1.fusion_in.bias.zero_()
        h_a1.fusion_out.weight.zero_()
        h_a1.fusion_out.weight[0, 0] = 1.0
        h_a1.fusion_out.weight[1, 1] = 1.0
        lm_a1.weight.copy_(torch.eye(2, device=device, dtype=F32))
        lm_a1.bias.zero_()
    cert_a1 = OutputLogitCertifier(h_a1, lm_head=lm_a1, target_mode="model")
    z_a1 = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], device=device, dtype=F32)  # [B=1, Q=2, V=2]
    h_q_a1 = torch.zeros((1, 2, 2), device=device, dtype=F32)
    r_q_a1 = torch.zeros((1, 2, 2, 1), device=device, dtype=F32)
    cert_bkq = torch.tensor([[[1e-4, 2.0], [1e-6, 1e-6]]], device=device, dtype=D)  # [B=1, K=2, Q=2]
    res_bkq = cert_a1.certify_logits(z_a1, cert_bkq, h_sel=h_q_a1, r_approx=r_q_a1, eps_layout="bkq")
    res_tr = cert_a1.certify_logits(
        z_a1, OutputLogitCertifier.paged_cert_to_query_major(cert_bkq), h_sel=h_q_a1, r_approx=r_q_a1, eps_layout="per_head"
    )
    assert res_bkq["per_item"][0]["top1_cert_exact"] and (not res_bkq["per_item"][1]["top1_cert_exact"])
    assert res_bkq["per_item"][1]["eps_logit_linf"] == res_tr["per_item"][1]["eps_logit_linf"]

    # Adv A2: mode='paged' rejects 1 + 2^-21 & bound index rejects m_bound=1.0 on [1., 2^-27]
    h_a2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F32)
    mh_a2 = IterativeMultiHopSemanticModule(h_a2, max_hops=1, activation="relu").to(device=device, dtype=F32)
    try:
        mh_a2.retrieve_multihop(
            torch.ones((1, 1, 1), device=device, dtype=F32),
            torch.tensor([[[[1.0 + 2.0 ** -21]]]], device=device, dtype=F32),
            torch.ones((1, 1, 1, 1), device=device, dtype=F32),
            torch.ones((1, 1, 1), device=device, dtype=torch.bool),
            mode="paged",
            fp64=False,
        )
        raise AssertionError("R8 Adv A2 failed to reject 1 + 2^-21 key in mode='paged'!")
    except ValueError:
        pass
    k_a2_idx = torch.tensor([[1.0, 0.0]], device=device, dtype=D)
    v_a2_idx = torch.tensor([[1.0, 2.0 ** -27]], device=device, dtype=D)
    t_a2_idx = torch.zeros(1, device=device, dtype=torch.long)
    try:
        build_bound_visual_index(k_a2_idx, v_a2_idx, t_a2_idx, m_bound=1.0)
        raise AssertionError("R8 Adv A2 failed to reject m_bound=1.0 on [1., 2^-27]!")
    except ValueError:
        pass
    results["R8_Adv_A1_A2_bkq_layout_and_outward_radii"] = (
        "PASS (eps_layout='bkq' & paged_cert_to_query_major verified; 1+2^-21 & [1,2^-27] rejected)"
    )

    return results


def _run_astra_r9_b1_b7_regressions(device: torch.device) -> dict[str, Any]:
    """Permanent regression suite covering ALL 7 Astra Round-9 blockers (R9-B1–R9-B7) + Advisories A1/A2/A3."""
    results: dict[str, Any] = {}
    D = torch.float64
    F32 = torch.float32
    F16 = torch.float16

    # ---- R9-B1: Exhausted 4-attempt refresh() MUST raise RuntimeError & invalidate cache (NEVER publish torn pair) ----
    h_9b1 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F32)
    lm_9b1 = nn.Linear(1, 2, bias=True).to(device=device, dtype=F32)
    with torch.no_grad():
        h_9b1.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=F32))
        h_9b1.fusion_in.bias.zero_()
        h_9b1.fusion_out.weight.fill_(4.0)
        lm_9b1.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=F32))
        lm_9b1.bias.copy_(torch.tensor([1.2, 0.0], device=device, dtype=F32))
    cert_9b1 = OutputLogitCertifier(h_9b1, lm_head=lm_9b1, target_mode="model")
    orig_spec_9b1 = globals()["_exact_spectral_norm_fp64"]
    flip_calls = [0]

    def _always_drift_spec(*args, **kwargs):
        flip_calls[0] += 1
        with torch.no_grad():
            # Mutate live weights on EVERY refresh attempt so all 4 live comparisons fail!
            h_9b1.fusion_in.weight[0, 1] = 4.0 if (flip_calls[0] % 2 == 1) else 1.0
            h_9b1.fusion_out.weight[0, 0] = 0.125 if (flip_calls[0] % 2 == 1) else 4.0
        return orig_spec_9b1(*args, **kwargs)

    globals()["_exact_spectral_norm_fp64"] = _always_drift_spec
    try:
        try:
            cert_9b1.refresh()
            raise AssertionError("R9-B1 failed to raise RuntimeError when all 4 refresh attempts drifted!")
        except RuntimeError:
            pass
    finally:
        globals()["_exact_spectral_norm_fp64"] = orig_spec_9b1
    assert cert_9b1._raw_snapshots == () and cert_9b1._raw_module_ids == ()
    # Restore canonical live weights and verify certification WITHOUT z_exact rebuilds cleanly & withholds top-1!
    with torch.no_grad():
        h_9b1.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=F32))
        h_9b1.fusion_out.weight.fill_(4.0)
    x_9b1 = torch.tensor([1.0], device=device, dtype=F32)
    r_ap_9b1 = torch.zeros((1, 1), device=device, dtype=F32)
    z_ap_9b1, _, pre_9b1 = cert_9b1.eval_fused_logits_model_dtype(x_9b1, r_ap_9b1, return_pre_act=True)
    out_9b1 = cert_9b1.certify_logits(z_ap_9b1, 0.5, h_sel=x_9b1, r_approx=r_ap_9b1, pre_act=pre_9b1)
    assert out_9b1["eps_logit_linf"] > 1.2 and (not out_9b1["top1_cert_exact"]) and (not out_9b1["top1_cert_coarse"])
    results["R9_B1_refresh_retry_exhaustion_fails_closed"] = (
        f"PASS (4 drifts -> RuntimeError + invalidated; restored linf={out_9b1['eps_logit_linf']:.4f}, top1=False)"
    )

    # ---- R9-B2: Single concurrent update between lazy eval & certify_logits MUST discard & retry cleanly ----
    h_9b2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F32)
    lm_9b2 = nn.Linear(1, 2, bias=True).to(device=device, dtype=F32)
    with torch.no_grad():
        h_9b2.wq.weight.fill_(1.0)
        h_9b2.log_tau.zero_()
        h_9b2.null_logit.zero_()
        h_9b2.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=F32))
        h_9b2.fusion_in.bias.fill_(0.5)
        h_9b2.fusion_out.weight.fill_(1.0)
        lm_9b2.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=F32))
        lm_9b2.bias.copy_(torch.tensor([1.1, 0.0], device=device, dtype=F32))
    cert_9b2 = OutputLogitCertifier(h_9b2, lm_head=lm_9b2, target_mode="model")
    x_9b2 = torch.tensor([1.0], device=device, dtype=F32)
    k_9b2 = torch.tensor([[1.0], [-1.0]], device=device, dtype=F32)
    v_9b2 = torch.tensor([[0.0], [-2.0]], device=device, dtype=F32)
    t_9b2 = torch.zeros(2, device=device, dtype=torch.long)

    orig_cert_unlk = cert_9b2._certify_logits_unlocked
    did_mutate_9b2 = [False]

    def _mutate_between_eval_and_cert(*args, **kwargs):
        if not did_mutate_9b2[0]:
            did_mutate_9b2[0] = True
            with torch.no_grad():
                h_9b2.fusion_in.weight[0, 1] = 0.0
        return orig_cert_unlk(*args, **kwargs)

    cert_9b2._certify_logits_unlocked = _mutate_between_eval_and_cert  # type: ignore[method-assign]
    try:
        res_9b2 = cert_9b2.retrieve_until_top1_certified(x_9b2, k_9b2, v_9b2, t_9b2, allow_tier0=True)
    finally:
        cert_9b2._certify_logits_unlocked = orig_cert_unlk  # type: ignore[method-assign]
    assert did_mutate_9b2[0]
    assert res_9b2["top1_idx"] == 1 and float(res_9b2["logits"][1].item()) > 1.30
    results["R9_B2_single_gen_lazy_eval_and_cert"] = (
        f"PASS (mid-candidate weight update retried; top1={res_9b2['top1_idx']}==1, z[1]={float(res_9b2['logits'][1].item()):.6f})"
    )

    # ---- R9-B3: Concurrent payload update during build_bound_visual_index + live-memory verify_against_dense ----
    h_9b3 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F32)
    lm_9b3 = nn.Linear(1, 2, bias=True).to(device=device, dtype=F32)
    with torch.no_grad():
        h_9b3.wq.weight.fill_(1.0)
        h_9b3.log_tau.zero_()
        h_9b3.null_logit.zero_()
        h_9b3.fusion_in.weight.copy_(torch.tensor([[0.0, 1.0]], device=device, dtype=F32))
        h_9b3.fusion_in.bias.zero_()
        h_9b3.fusion_out.weight.fill_(1.0)
        lm_9b3.weight.copy_(torch.tensor([[0.0], [1.0]], device=device, dtype=F32))
        lm_9b3.bias.copy_(torch.tensor([1.2, 0.0], device=device, dtype=F32))
    cert_9b3 = OutputLogitCertifier(h_9b3, lm_head=lm_9b3, target_mode="model")
    k_9b3 = torch.zeros((1, 1), device=device, dtype=F32)
    v_9b3 = torch.zeros((1, 1), device=device, dtype=F32)
    t_9b3 = torch.zeros(1, device=device, dtype=torch.long)

    orig_pop_9b3 = globals()["_populate_safe_index_stats"]
    mutated_9b3 = [False]

    def _mutate_v_during_build(idx_arg):
        out_r = orig_pop_9b3(idx_arg)
        if not mutated_9b3[0]:
            mutated_9b3[0] = True
            v_9b3.fill_(1.0)
        return out_r

    globals()["_populate_safe_index_stats"] = _mutate_v_during_build
    try:
        idx_9b3 = build_bound_visual_index(k_9b3, v_9b3, t_9b3)
    finally:
        globals()["_populate_safe_index_stats"] = orig_pop_9b3
    assert mutated_9b3[0]
    res_9b3 = cert_9b3.retrieve_until_top1_certified(
        torch.tensor([1.0], device=device, dtype=F32),
        k_9b3, v_9b3, t_9b3,
        prebuilt_indices=[idx_9b3],
        verify_against_dense=True,
    )
    assert res_9b3["top1_idx"] == 1 and res_9b3["all_certs_valid"] and abs(float(res_9b3["reads"][0, 0].item()) - 0.5) < 1e-6
    results["R9_B3_transactional_bound_index_build"] = (
        f"PASS (mid-build v.fill_(1.) retried; top1={res_9b3['top1_idx']}==1, read={float(res_9b3['reads'][0,0].item()):.4f})"
    )

    # ---- R9-B4: Three equal large keys (`2^54` & `[2^44, 2^59]`) give exact 0 state/wq/log_tau grads + gradcheck ----
    h_9b4 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=D)
    mh_9b4 = IterativeMultiHopSemanticModule(h_9b4, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_9b4.wq.weight.fill_(1.0)
        h_9b4.log_tau.zero_()
        h_9b4.null_logit.zero_()
    k_9b4 = torch.full((1, 3, 1, 1), float(2 ** 54), device=device, dtype=D)
    v_9b4 = torch.tensor([[[[1.0]], [[0.0]], [[0.0]]]], device=device, dtype=D)
    vis_9b4 = torch.ones((1, 1, 3), device=device, dtype=torch.bool)
    for use_fp64 in (True, False):
        mh_9b4.zero_grad(set_to_none=True)
        hq_9b4 = torch.tensor([[[0.5]]], device=device, dtype=(D if use_fp64 else F32), requires_grad=True)
        r_9b4, bad_9b4, _ = mh_9b4.retrieve_multihop(
            hq_9b4, k_9b4.to(hq_9b4.dtype), v_9b4.to(hq_9b4.dtype), vis_9b4, max_hops=1, fp64=use_fp64, q_eps=1.0
        )
        r_9b4.sum().backward()
        assert (not bool(bad_9b4.any().item()))
        assert hq_9b4.grad is not None and abs(float(hq_9b4.grad.item())) < 1e-12
        assert h_9b4.wq.weight.grad is not None and abs(float(h_9b4.wq.weight.grad.item())) < 1e-12
        assert h_9b4.log_tau.grad is not None and abs(float(h_9b4.log_tau.grad.item())) < 1e-12
    assert torch.autograd.gradcheck(
        lambda t: mh_9b4.retrieve_multihop(t, k_9b4, v_9b4, vis_9b4, max_hops=1, fp64=True, q_eps=1.0)[0],
        (torch.tensor([[[0.5]]], device=device, dtype=D, requires_grad=True),),
        eps=1e-6, atol=1e-5,
    )
    # 2D variant: keys = [[2^44, 2^59]] * 3 -> exact [0., 0.] state grad (NOT 16.0!)
    h_9b4_2d = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=D)
    mh_9b4_2d = IterativeMultiHopSemanticModule(h_9b4_2d, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_9b4_2d.wq.weight.copy_(torch.eye(2, device=device, dtype=D))
        h_9b4_2d.log_tau.zero_()
        h_9b4_2d.null_logit.zero_()
    k_9b4_2d = torch.tensor([[[[float(2 ** 44), float(2 ** 59)]]] * 3], device=device, dtype=D)
    v_9b4_2d = torch.tensor([[[[1.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]]]], device=device, dtype=D)
    hq_9b4_2d = torch.tensor([[[0.5, 0.5]]], device=device, dtype=D, requires_grad=True)
    r_9b4_2d, _, _ = mh_9b4_2d.retrieve_multihop(hq_9b4_2d, k_9b4_2d, v_9b4_2d, vis_9b4, max_hops=1, fp64=True, q_eps=1.0)
    r_9b4_2d.sum().backward()
    assert hq_9b4_2d.grad is not None and float(hq_9b4_2d.grad.abs().max().item()) < 1e-12
    results["R9_B4_centered_equal_large_key_grad"] = "PASS (1D 2^54 FP32/FP64 + gradcheck + 2D [2^44,2^59] -> exact 0.0)"

    # ---- R9-B5: Destination-dtype checked FP64 backward across k/v/tau/null & fp64=True projection ----
    # (A) FP64 k in fp64=False preserves representable 1.365e39 without intermediate FP32 overflow!
    h_9b5a = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F32)
    mh_9b5a = IterativeMultiHopSemanticModule(h_9b5a, max_hops=1, activation="relu").to(device=device, dtype=F32)
    with torch.no_grad():
        h_9b5a.wq.weight.fill_(1.0)
        h_9b5a.log_tau.fill_(4.0)
        h_9b5a.null_logit.zero_()
    hq_9b5a = torch.tensor([[[1.0]]], device=device, dtype=F32)
    km_9b5a = torch.zeros((1, 1, 1, 1), device=device, dtype=D, requires_grad=True)
    vm_9b5a = torch.tensor([[[[1e19]]]], device=device, dtype=F32)
    vis_1 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    r_9b5a, bad_9b5a, _ = mh_9b5a.retrieve_multihop(hq_9b5a, km_9b5a, vm_9b5a, vis_1, max_hops=1, fp64=False)
    (r_9b5a.sum() * 1e19).backward()
    exp_9b5a = 0.25 * math.exp(4.0) * 1e38
    assert (not bool(bad_9b5a.any().item())) and km_9b5a.grad is not None and bool(torch.isfinite(km_9b5a.grad).all().item())
    assert abs(float(km_9b5a.grad.item()) - exp_9b5a) / exp_9b5a < 1e-4

    # (B) FP16 k overflow (111817 > 65504) raises ValueError (NOT silent inf!)
    h_9b5b = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F16)
    mh_9b5b = IterativeMultiHopSemanticModule(h_9b5b, max_hops=1, activation="relu").to(device=device, dtype=F16)
    with torch.no_grad():
        h_9b5b.wq.weight.fill_(1.0)
        h_9b5b.log_tau.fill_(4.0)
        h_9b5b.null_logit.zero_()
    hq_9b5b = torch.tensor([[[1.0]]], device=device, dtype=F16)
    km_9b5b = torch.zeros((1, 1, 1, 1), device=device, dtype=F16, requires_grad=True)
    vm_9b5b = torch.tensor([[[[8192.0]]]], device=device, dtype=F16)
    try:
        r_9b5b, _, _ = mh_9b5b.retrieve_multihop(hq_9b5b, km_9b5b, vm_9b5b, vis_1, max_hops=1, fp64=False)
        r_9b5b.sum().backward()
        raise AssertionError("R9-B5B failed to reject FP16 k.grad overflow (111817 > 65504)!")
    except ValueError:
        pass

    # (C) fp64=True with FP32 W_q=I & h.grad=1.365e39 (> 3.4e38) raises ValueError (NOT silent inf!)
    h_9b5c = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F32)
    mh_9b5c = IterativeMultiHopSemanticModule(h_9b5c, max_hops=1, activation="relu").to(device=device, dtype=F32)
    with torch.no_grad():
        h_9b5c.wq.weight.copy_(torch.eye(2, device=device, dtype=F32))
        h_9b5c.log_tau.fill_(4.0)
        h_9b5c.null_logit.zero_()
    hq_9b5c = torch.tensor([[[1.0, 0.0]]], device=device, dtype=F32, requires_grad=True)
    km_9b5c = torch.tensor([[[[0.0, 1e20]]]], device=device, dtype=F32)
    vm_9b5c = torch.tensor([[[[1e20, 0.0]]]], device=device, dtype=F32)
    try:
        r_9b5c, _, _ = mh_9b5c.retrieve_multihop(hq_9b5c, km_9b5c, vm_9b5c, vis_1, max_hops=1, fp64=True)
        r_9b5c.sum().backward()
        raise AssertionError("R9-B5C failed to reject FP32 h.grad overflow under fp64=True!")
    except ValueError:
        pass
    results["R9_B5_checked_dest_dtype_backward"] = (
        f"PASS (A: FP64 k.grad={float(km_9b5a.grad.item()):.4e}; B: FP16 k overflow rejected; C: fp64=True FP32 overflow rejected)"
    )

    # ---- R9-B6: Forward hook on semantic_head.wq rejected upfront during differentiable projection ----
    h_9b6 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F16)
    mh_9b6 = IterativeMultiHopSemanticModule(h_9b6, max_hops=1, activation="relu").to(device=device, dtype=F16)
    with torch.no_grad():
        h_9b6.wq.weight.copy_((torch.eye(2, device=device, dtype=F32) / 64.0).to(F16))
        h_9b6.log_tau.fill_(4.0)
        h_9b6.null_logit.zero_()
    hk_9b6 = h_9b6.wq.register_forward_hook(lambda mod, inp, out: None)
    try:
        try:
            mh_9b6.retrieve_multihop(
                torch.tensor([[[1.0 / 128.0, 0.0]]], device=device, dtype=F16, requires_grad=True),
                torch.tensor([[[[0.0, 1.0]]]], device=device, dtype=F16),
                torch.tensor([[[[0.0, 1.0]]]], device=device, dtype=F16),
                vis_1,
                max_hops=1,
                fp64=False,
            )
            raise AssertionError("R9-B6 failed to reject forward hook on semantic_head.wq!")
        except ValueError:
            pass
    finally:
        hk_9b6.remove()
    results["R9_B6_wq_forward_hook_rejected"] = "PASS (no-op forward hook on wq rejected upfront before backward)"

    # ---- R9-B7: once_differentiable enforces exact first-order gradcheck & explicit double-backward RuntimeError ----
    h_9b7 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=D)
    mh_9b7 = IterativeMultiHopSemanticModule(h_9b7, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_9b7.wq.weight.fill_(1.0)
        h_9b7.log_tau.zero_()
        h_9b7.null_logit.zero_()
    km_9b7 = torch.ones((1, 1, 1, 1), device=device, dtype=D)
    vm_9b7 = torch.ones((1, 1, 1, 1), device=device, dtype=D)
    assert torch.autograd.gradcheck(
        lambda t: mh_9b7.retrieve_multihop(t, km_9b7, vm_9b7, vis_1, max_hops=1, fp64=True, q_eps=1.0)[0],
        (torch.tensor([[[0.5]]], device=device, dtype=D, requires_grad=True),),
        eps=1e-6, atol=1e-5,
    )
    for use_fp64 in (True, False):
        x_9b7 = torch.tensor([[[0.5]]], device=device, dtype=(D if use_fp64 else F32), requires_grad=True)
        y_9b7 = mh_9b7.retrieve_multihop(
            x_9b7, km_9b7.to(x_9b7.dtype), vm_9b7.to(x_9b7.dtype), vis_1, max_hops=1, fp64=use_fp64, q_eps=1.0
        )[0].sum()
        (g1_9b7,) = torch.autograd.grad(y_9b7, (x_9b7,), create_graph=True)
        assert abs(float(g1_9b7.item()) - 0.2350037122) < 1e-5
        try:
            g1_9b7.backward()
            raise AssertionError(f"R9-B7 failed to reject double backward (fp64={use_fp64})!")
        except RuntimeError:
            pass
    results["R9_B7_once_differentiable_enforced"] = "PASS (1st-order gradcheck PASS; 2nd-order raises RuntimeError in FP64 & FP32)"

    # ---- R9 Adv A1 & A2: Reject ambiguous 3D Q==K>=2 auto layout & literal 1 + 2^-23 paged radii ----
    h_a1 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=1, k_reads=2, d_mem=1).to(device=device, dtype=F32)
    lm_a1 = nn.Linear(2, 2, bias=True).to(device=device, dtype=F32)
    with torch.no_grad():
        lm_a1.weight.copy_(torch.eye(2, device=device, dtype=F32))
        lm_a1.bias.zero_()
    cert_a1 = OutputLogitCertifier(h_a1, lm_head=lm_a1, target_mode="model")
    try:
        cert_a1.certify_logits(
            torch.zeros((1, 2, 2), device=device, dtype=F32),
            torch.zeros((1, 2, 2), device=device, dtype=D),
            h_sel=torch.zeros((1, 2, 2), device=device, dtype=F32),
            r_approx=torch.zeros((1, 2, 2, 1), device=device, dtype=F32),
            eps_layout="auto",
        )
        raise AssertionError("R9 Adv A1 failed to reject ambiguous 3D Q==K==2 eps_layout='auto'!")
    except ValueError:
        pass
    h_a2 = m67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=1).to(device=device, dtype=F32)
    mh_a2 = IterativeMultiHopSemanticModule(h_a2, max_hops=1, activation="relu").to(device=device, dtype=F32)
    for k_val, v_val in ((1.0 + 2.0 ** -23, 1.0), (1.0, 1.0 + 2.0 ** -23)):
        try:
            mh_a2.retrieve_multihop(
                torch.ones((1, 1, 1), device=device, dtype=F32),
                torch.tensor([[[[k_val]]]], device=device, dtype=F32),
                torch.tensor([[[[v_val]]]], device=device, dtype=F32),
                vis_1,
                mode="paged",
                fp64=False,
            )
            raise AssertionError(f"R9 Adv A2 failed to reject 1+2^-23 in mode='paged' (k={k_val}, v={v_val})!")
        except ValueError:
            pass
    results["R9_Adv_A1_A2_strict_3d_auto_and_paged_radii"] = (
        "PASS (ambiguous 3D Q==K auto rejected; scalar 1+2^-23 k & v rejected in mode='paged')"
    )

    return results


def _run_astra_r10_1_3_regressions(device: torch.device) -> dict[str, Any]:
    """Permanent regression suite covering ALL 3 Astra Round-10 blockers (`R10-1`–`R10-3`)."""
    results: dict[str, Any] = {}
    D, F32, F16 = torch.float64, torch.float32, torch.float16

    # ---- R10-1: Concurrent parameter flip / ABA flip / h_full flip inside retrieve_until_top1_certified_from_state ----
    m_10_1 = _make_trained_scale_chord_v67(
        vocab=2, dim=8, k_reads=1, d_mem=2, fusion_out_std=0.0, seed=10101, device=device, enable_vision=False, depth=1
    )
    sem_10 = m_10_1.semantic_head
    with torch.no_grad():
        sem_10.wq.weight.zero_()
        sem_10.wq.weight[0, 0] = 1.0
        sem_10.wk_rail.weight.zero_()
        sem_10.wk_rail.weight[0, 0] = 1.0
        sem_10.wv_rail.weight.zero_()
        sem_10.wv_rail.weight[0, 0] = 2.0
        sem_10.log_tau.fill_(2.0)
        sem_10.null_logit.zero_()
        sem_10.fusion_in.weight.zero_()
        sem_10.fusion_in.weight[0, 8] = 2.0
        sem_10.fusion_in.bias.fill_(-1.0)
        sem_10.fusion_out.weight.zero_()
        sem_10.fusion_out.weight[0, 0] = 2.0
        m_10_1.head.weight.zero_()
        m_10_1.head.weight[0, 0] = -1.0
        m_10_1.head.weight[1, 0] = 1.0
    cert_10_1 = OutputLogitCertifier(m_10_1, target_mode="model")
    meta_10 = v66.make_pure_text_meta(torch.tensor([[1, 1]], device=device), compute_route=True)
    hf_10 = torch.zeros((1, 2, 8), device=device, dtype=F32)
    hf_10[:, :, 0] = 1.0

    # (a) Concurrent fusion_in.bias & wq.weight flip between _select_v66 and partition_visual_tiles!
    orig_part = vis67.partition_visual_tiles
    flipped_10a = [False]

    def _flip_params_on_part(*args, **kwargs):
        if not flipped_10a[0]:
            flipped_10a[0] = True
            with torch.no_grad():
                sem_10.fusion_in.bias.fill_(1.0)
                sem_10.wq.weight[0, 0] = -1.0
        return orig_part(*args, **kwargs)

    vis67.partition_visual_tiles = _flip_params_on_part  # type: ignore[assignment]
    try:
        res_10a = cert_10_1.retrieve_until_top1_certified_from_state(
            m_10_1, hf_10, meta_10, query_pos=1, verify_against_dense=True
        )
    finally:
        vis67.partition_visual_tiles = orig_part  # type: ignore[assignment]
    assert flipped_10a[0] and res_10a["all_certs_valid"] and res_10a["model_read_matches_exact"]

    # (b) Concurrent h_full[0, 1, 0] flip between _select_v66 and partition_visual_tiles!
    hf_10b = hf_10.clone()
    flipped_10b = [False]

    def _flip_hf_on_part(*args, **kwargs):
        if not flipped_10b[0]:
            flipped_10b[0] = True
            with torch.no_grad():
                hf_10b[0, 1, 0] = -1.5
        return orig_part(*args, **kwargs)

    vis67.partition_visual_tiles = _flip_hf_on_part  # type: ignore[assignment]
    try:
        res_10b = cert_10_1.retrieve_until_top1_certified_from_state(
            m_10_1, hf_10b, meta_10, query_pos=1, verify_against_dense=True
        )
    finally:
        vis67.partition_visual_tiles = orig_part  # type: ignore[assignment]
    assert flipped_10b[0] and res_10b["all_certs_valid"] and res_10b["model_read_matches_exact"]

    # (c) Concurrent continuous drift across all 4 attempts -> must fail closed with RuntimeError!
    drift_cnt_10c = [0]

    def _flip_always_on_part(*args, **kwargs):
        drift_cnt_10c[0] += 1
        with torch.no_grad():
            sem_10.fusion_in.bias.add_(0.25)
        return orig_part(*args, **kwargs)

    vis67.partition_visual_tiles = _flip_always_on_part  # type: ignore[assignment]
    try:
        try:
            cert_10_1.retrieve_until_top1_certified_from_state(
                m_10_1, hf_10, meta_10, query_pos=1, verify_against_dense=True
            )
            raise AssertionError("R10-1c failed to raise RuntimeError on continuous drift across 4 attempts!")
        except RuntimeError:
            pass
    finally:
        vis67.partition_visual_tiles = orig_part  # type: ignore[assignment]
    assert drift_cnt_10c[0] == 4
    results["R10_1_state_driver_snapshot_isolation"] = (
        "PASS (concurrent param flip, h_full flip, & 4x continuous drift all isolated/fail-closed)"
    )

    # ---- R10-2: Mixed equal-score large keys (`n=6, 7`, `[[1024., 0.]] + [[1024., 2^54]]*(n-1)`) exact 0.0 + gradcheck ----
    h_10_2 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=D)
    mh_10_2 = IterativeMultiHopSemanticModule(h_10_2, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_10_2.wq.weight.copy_(torch.eye(2, device=device, dtype=D))
        h_10_2.log_tau.zero_()
        h_10_2.null_logit.zero_()
    for n_rec in (6, 7):
        k_rows = [[1024.0, 0.0]] + [[1024.0, float(2 ** 54)]] * (n_rec - 1)
        k_10_2 = torch.tensor(k_rows, device=device, dtype=D).view(1, n_rec, 1, 2)
        for v_val in (1.0, 3.0):
            v_10_2 = torch.tensor([[v_val, 0.0]] * n_rec, device=device, dtype=D).view(1, n_rec, 1, 2)
            vis_10_2 = torch.ones((1, 1, n_rec), device=device, dtype=torch.bool)
            hq_10_2 = torch.tensor([[[0.5, 0.0]]], device=device, dtype=D, requires_grad=True)
            r_10_2, _, _ = mh_10_2.retrieve_multihop(hq_10_2, k_10_2, v_10_2, vis_10_2, max_hops=1, fp64=True, q_eps=1.0)
            r_10_2.sum().backward()
            assert hq_10_2.grad is not None and float(hq_10_2.grad.abs().max().item()) < 1e-12
        assert torch.autograd.gradcheck(
            lambda t, _k=k_10_2, _n=n_rec: mh_10_2.retrieve_multihop(
                t, _k, torch.tensor([[1.0, 0.0]] * _n, device=device, dtype=D).view(1, _n, 1, 2),
                torch.ones((1, 1, _n), device=device, dtype=torch.bool), max_hops=1, fp64=True, q_eps=1.0
            )[0],
            (torch.tensor([[[0.5, 0.0]]], device=device, dtype=D, requires_grad=True),),
            eps=1e-6, atol=1e-5,
        )
    results["R10_2_double_centered_mixed_large_key_grad"] = (
        "PASS (n=6,7 mixed [1024,0]+[1024,2^54] -> exact 0.0 grad + gradcheck PASS)"
    )

    # ---- R10-3: Multi-hop & fp64=True destination-dtype gradient overflow fails closed (ValueError, NEVER silent inf) ----
    vis_1 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    # (a1) fp64=True, n=1 on FP16 h with overflow -> ValueError (matches fp64=False!)
    h_10_3a = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F16)
    mh_10_3a = IterativeMultiHopSemanticModule(h_10_3a, max_hops=1, activation="relu").to(device=device, dtype=F16)
    with torch.no_grad():
        h_10_3a.wq.weight.copy_(torch.eye(2, device=device, dtype=F16))
        h_10_3a.log_tau.fill_(4.0)
        h_10_3a.null_logit.zero_()
    try:
        r_3a, _, _ = mh_10_3a.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F16, requires_grad=True),
            torch.tensor([[[[0.0, 512.0]]]], device=device, dtype=F16),
            torch.tensor([[[[512.0, 0.0]]]], device=device, dtype=F16),
            vis_1, max_hops=1, fp64=True,
        )
        r_3a.sum().backward()
        raise AssertionError("R10-3a1 failed to reject FP16 h.grad overflow under fp64=True!")
    except ValueError:
        pass

    # (a2) 3-hop anchored=False FP16 hop_out.weight.grad overflow -> ValueError!
    h_10_3b = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F16)
    mh_10_3b = IterativeMultiHopSemanticModule(
        h_10_3b, max_hops=3, activation="relu", anchored_query_state=False
    ).to(device=device, dtype=F16)
    with torch.no_grad():
        h_10_3b.wq.weight.copy_(torch.eye(2, device=device, dtype=F16))
        h_10_3b.log_tau.fill_(4.0)
        h_10_3b.null_logit.zero_()
        mh_10_3b.hop_in.weight.zero_()
        mh_10_3b.hop_in.bias.fill_(1.0)
        mh_10_3b.hop_out.weight.zero_()
    try:
        r_3b, _, _ = mh_10_3b.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F16, requires_grad=True),
            torch.tensor([[[[0.0, 512.0]]]], device=device, dtype=F16),
            torch.tensor([[[[384.0, 0.0]]]], device=device, dtype=F16),
            vis_1, max_hops=3, fp64=False,
        )
        r_3b.sum().backward()
        raise AssertionError("R10-3a2 failed to reject 3-hop FP16 hop_out.weight.grad overflow!")
    except ValueError:
        pass

    # (a3) fp64=True, n=1 on FP32 h with overflow (k=2^65, v=2^65) -> ValueError!
    h_10_3a3 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F32)
    mh_10_3a3 = IterativeMultiHopSemanticModule(h_10_3a3, max_hops=1, activation="relu").to(device=device, dtype=F32)
    with torch.no_grad():
        h_10_3a3.wq.weight.copy_(torch.eye(2, device=device, dtype=F32))
        h_10_3a3.log_tau.fill_(4.0)
        h_10_3a3.null_logit.zero_()
    try:
        r_3a3, _, _ = mh_10_3a3.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F32, requires_grad=True),
            torch.tensor([[[[0.0, float(2.0 ** 65)]]]], device=device, dtype=F32),
            torch.tensor([[[[float(2.0 ** 65), 0.0]]]], device=device, dtype=F32),
            vis_1, max_hops=1, fp64=True,
        )
        r_3a3.sum().backward()
        raise AssertionError("R10-3a3 failed to reject FP32 h.grad overflow under fp64=True!")
    except ValueError:
        pass

    # (a4) 3-hop anchored=False FP32 hop_out.weight.grad overflow (k=2^65, v=3*2^63) -> ValueError!
    h_10_3a4 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F32)
    mh_10_3a4 = IterativeMultiHopSemanticModule(
        h_10_3a4, max_hops=3, activation="relu", anchored_query_state=False
    ).to(device=device, dtype=F32)
    with torch.no_grad():
        h_10_3a4.wq.weight.copy_(torch.eye(2, device=device, dtype=F32))
        h_10_3a4.log_tau.fill_(4.0)
        h_10_3a4.null_logit.zero_()
        mh_10_3a4.hop_in.weight.zero_()
        mh_10_3a4.hop_in.bias.fill_(1.0)
        mh_10_3a4.hop_out.weight.zero_()
    try:
        r_3a4, _, _ = mh_10_3a4.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F32, requires_grad=True),
            torch.tensor([[[[0.0, float(2.0 ** 65)]]]], device=device, dtype=F32),
            torch.tensor([[[[3.0 * float(2.0 ** 63), 0.0]]]], device=device, dtype=F32),
            vis_1, max_hops=3, fp64=False,
        )
        r_3a4.sum().backward()
        raise AssertionError("R10-3a4 failed to reject 3-hop FP32 hop_out.weight.grad overflow!")
    except ValueError:
        pass

    # (b) 2-hop FP16 shared v cross-hop accumulation (each hop finite < 65504, sum ~69127 -> FP16 inf) -> ValueError!
    h_10_3c = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F16)
    mh_10_3c = IterativeMultiHopSemanticModule(
        h_10_3c, max_hops=2, activation="relu", anchored_query_state=False
    ).to(device=device, dtype=F16)
    with torch.no_grad():
        h_10_3c.wq.weight.copy_(torch.eye(2, device=device, dtype=F16))
        h_10_3c.log_tau.fill_(1.0)
        h_10_3c.null_logit.zero_()
        mh_10_3c.hop_in.weight.zero_()
        mh_10_3c.hop_in.weight[0, 2] = 1.0
        mh_10_3c.hop_in.bias.zero_()
        mh_10_3c.hop_out.weight.zero_()
        mh_10_3c.hop_out.weight[1, 0] = 1.0
    v_10_3c = torch.tensor([[[[1.0, 0.0]]]], device=device, dtype=F16, requires_grad=True)
    k_10_3c = torch.tensor([[[[0.0, 2.0]]]], device=device, dtype=F16)
    try:
        r_3c, _, _ = mh_10_3c.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F16),
            k_10_3c,
            v_10_3c,
            vis_1, max_hops=2, fp64=False,
        )
        (r_3c.sum() * 65000.0).backward()
        raise AssertionError("R10-3b failed to reject 2-hop FP16 accumulated v.grad overflow!")
    except ValueError:
        pass
    results["R10_3_multihop_grad_accumulation_overflow"] = (
        "PASS (fp64=True FP16/FP32 h, 3-hop FP16/FP32 hop_out, & 2-hop FP16 shared v accumulation all raise ValueError)"
    )

    return results


def _run_astra_r11_1_3_regressions(device: torch.device) -> dict[str, Any]:
    """Permanent regression suite covering ALL 3 Astra Round-11 blockers (`R11-1`–`R11-3`)."""
    results: dict[str, Any] = {}
    D, F32, F16 = torch.float64, torch.float32, torch.float16

    # ---- R11-1: Full snapshot isolation under ABA norm_f + head swap during state execution ----
    m_11_1 = _make_trained_scale_chord_v67(
        vocab=3, dim=8, k_reads=1, d_mem=2, fusion_out_std=0.0, seed=11101, device=device, enable_vision=False, depth=1
    )
    sem_11 = m_11_1.semantic_head
    with torch.no_grad():
        sem_11.wq.weight.zero_()
        sem_11.wq.weight[0, 0] = 1.0
        sem_11.wk_rail.weight.zero_()
        sem_11.wk_rail.weight[0, 0] = 1.0
        sem_11.wv_rail.weight.zero_()
        sem_11.wv_rail.weight[0, 0] = 1.0
        sem_11.log_tau.fill_(2.0)
        sem_11.null_logit.zero_()
        sem_11.fusion_in.weight.zero_()
        sem_11.fusion_in.bias.zero_()
        sem_11.fusion_out.weight.zero_()
        m_11_1.head = nn.Linear(8, 3, bias=False).to(device)
        m_11_1.head.weight.zero_()
        m_11_1.head.weight[0, 0] = 2.0
        m_11_1.head.weight[1, 0] = -2.0
        m_11_1.head.weight[2, 0] = -2.0
        m_11_1.norm_f.weight.fill_(1.0)
    cert_11_1 = OutputLogitCertifier(m_11_1, target_mode="model")
    st_11 = m_11_1.states(torch.tensor([[0, 1]], device=device))
    z_a_ref = m_11_1.read(st_11, positions=1, semantic_mode="dense")[0]
    top1_a_ref = int(torch.argmax(z_a_ref).item())

    # Simulate an ABA flip of BOTH `model.head` and `model.norm_f.weight` inside `_ensure_valid_meta`
    # (right before `norm_f` runs) with restoration inside `partition_visual_tiles` (before post-check)!
    orig_ensure_meta = m_11_1._ensure_valid_meta
    orig_part_11 = vis67.partition_visual_tiles
    orig_head_ref = m_11_1.head
    alt_head = nn.Linear(8, 3, bias=False).to(device)
    with torch.no_grad():
        alt_head.weight.zero_()
        alt_head.weight[2, 0] = -4.0
    aba_stage = [0]

    def _aba_flip_before_norm(*args, **kwargs):
        out_m = orig_ensure_meta(*args, **kwargs)
        if aba_stage[0] == 0:
            aba_stage[0] = 1
            m_11_1.head = alt_head
            with torch.no_grad():
                m_11_1.norm_f.weight.neg_()
        return out_m

    def _aba_restore_on_part(*args, **kwargs):
        if aba_stage[0] == 1:
            aba_stage[0] = 2
            m_11_1.head = orig_head_ref
            with torch.no_grad():
                m_11_1.norm_f.weight.neg_()
        return orig_part_11(*args, **kwargs)

    m_11_1._ensure_valid_meta = _aba_flip_before_norm  # type: ignore[method-assign]
    vis67.partition_visual_tiles = _aba_restore_on_part  # type: ignore[assignment]
    try:
        res_11_1 = cert_11_1.retrieve_until_top1_certified_from_state(
            m_11_1, None, None, query_pos=1, state=st_11, verify_against_dense=True
        )
    finally:
        m_11_1._ensure_valid_meta = orig_ensure_meta  # type: ignore[method-assign]
        vis67.partition_visual_tiles = orig_part_11  # type: ignore[assignment]
        m_11_1.head = orig_head_ref
    assert aba_stage[0] == 2
    assert res_11_1["all_certs_valid"] and res_11_1["model_read_matches_exact"]
    assert int(res_11_1["top1_idx"]) == top1_a_ref
    assert float((res_11_1["logits"].double() - z_a_ref.double()).abs().max().item()) <= float(
        res_11_1["cert"]["eps_logit_linf"]
    ) + 1e-12
    results["R11_1_full_frozen_snapshot_aba_isolation"] = (
        f"PASS (ABA head+norm_f swap completely isolated; exact State-A winner={top1_a_ref} preserved)"
    )

    # ---- R11-2: Cancelling values with mixed large keys (`n=6, 7, 11`) + 5-input FP64 gradcheck ----
    h_11_2 = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=D)
    mh_11_2 = IterativeMultiHopSemanticModule(h_11_2, max_hops=1, activation="relu").to(device=device, dtype=D)
    with torch.no_grad():
        h_11_2.wq.weight.copy_(torch.eye(2, device=device, dtype=D))
        h_11_2.log_tau.zero_()
        h_11_2.null_logit.zero_()
    for n_rec in (6, 7, 11):
        k_rows = [[1024.0, 0.0]] + [[1024.0, float(2 ** 54)]] * (n_rec - 1)
        v_rows = [[float(x), 0.0] for x in ([0, 1, -3, 2] + [0] * (n_rec - 4))]
        k_11_2 = torch.tensor(k_rows, device=device, dtype=D).view(1, n_rec, 1, 2)
        v_11_2 = torch.tensor(v_rows, device=device, dtype=D).view(1, n_rec, 1, 2)
        vis_11_2 = torch.ones((1, 1, n_rec), device=device, dtype=torch.bool)
        hq_11_2 = torch.tensor([[[0.5, 0.0]]], device=device, dtype=D, requires_grad=True)
        h_11_2.log_tau.grad = None
        h_11_2.null_logit.grad = None
        r_11_2, _, _ = mh_11_2.retrieve_multihop(hq_11_2, k_11_2, v_11_2, vis_11_2, max_hops=1, fp64=True, q_eps=1.0)
        r_11_2.sum().backward()
        assert hq_11_2.grad is not None and bool((hq_11_2.grad == 0.0).all().item()), (
            f"R11-2 cancelling-value dq residual for n={n_rec}: {hq_11_2.grad}"
        )
        assert h_11_2.log_tau.grad is not None and bool((h_11_2.log_tau.grad == 0.0).all().item())

        # Full 5-input (h, k, v, log_tau, null_logit) FP64 gradcheck through retrieve_multihop!
        def _fn_r11_5(hq_i, k_i, v_i, lt_i, nl_i, _vis=vis_11_2):
            h_11_2._parameters["log_tau"] = lt_i
            h_11_2._parameters["null_logit"] = nl_i
            return mh_11_2.retrieve_multihop(hq_i, k_i, v_i, _vis, max_hops=1, fp64=True, q_eps=1.0)[0]

        orig_lt, orig_nl = h_11_2._parameters["log_tau"], h_11_2._parameters["null_logit"]
        try:
            assert torch.autograd.gradcheck(
                _fn_r11_5,
                (
                    torch.tensor([[[0.5, 0.0]]], device=device, dtype=D, requires_grad=True),
                    k_11_2.clone().detach().requires_grad_(True),
                    v_11_2.clone().detach().requires_grad_(True),
                    torch.tensor([0.0], device=device, dtype=D, requires_grad=True),
                    torch.tensor([0.0], device=device, dtype=D, requires_grad=True),
                ),
                eps=1e-6, atol=1e-5, rtol=1e-4,
            )
        finally:
            h_11_2._parameters["log_tau"] = orig_lt
            h_11_2._parameters["null_logit"] = orig_nl
    # Fast-path check: well-conditioned N=1024 positive row MUST trigger ZERO Decimal80 calls!
    dec_before_1024 = _DECIMAL80_BACKWARD_CALLS
    lin_1024 = torch.linspace(0.125, 0.625, 1024, device=device, dtype=D)
    kv_1024 = torch.stack([lin_1024, lin_1024], dim=-1).view(1, 1024, 1, 2)
    hq_1024 = torch.tensor([[[0.5, 0.5]]], device=device, dtype=D, requires_grad=True)
    r_1024, _, _ = mh_11_2.retrieve_multihop(
        hq_1024, kv_1024, kv_1024.clone(), torch.ones((1, 1, 1024), device=device, dtype=torch.bool),
        max_hops=1, fp64=True, q_eps=1.0,
    )
    r_1024.sum().backward()
    assert _DECIMAL80_BACKWARD_CALLS == dec_before_1024, (
        f"R11-2 well-conditioned N=1024 row escalated to Decimal80 "
        f"({_DECIMAL80_BACKWARD_CALLS - dec_before_1024} calls)!"
    )
    results["R11_2_decimal80_cancelling_covariance_grad"] = (
        "PASS (n=6,7,11 cancelling [0,1,-3,2]+2^54 -> literal 0.0 + 5-input gradcheck; N=1024 well-conditioned -> 0 Decimal80 calls)"
    )

    # ---- R11-3: Aliased `k_mem is v_mem` FP16 & FP32 accumulation overflow + overlapping-storage view rejection ----
    vis_1 = torch.ones((1, 1, 1), device=device, dtype=torch.bool)
    # (a) Tied FP16 `k_mem is v_mem` where dk[0]=49152 & dv[0]=49152 (each finite!) sum to 98304 -> FP16 inf!
    h_11_3a = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F16)
    mh_11_3a = IterativeMultiHopSemanticModule(h_11_3a, max_hops=1, activation="relu").to(device=device, dtype=F16)
    with torch.no_grad():
        h_11_3a.wq.weight.copy_(torch.eye(2, device=device, dtype=F16))
        h_11_3a.log_tau.zero_()
        h_11_3a.null_logit.fill_(2.0)
    x_11_f16 = torch.tensor([[[[2.0, 0.0]]]], device=device, dtype=F16, requires_grad=True)
    try:
        r_11_3a, _, _ = mh_11_3a.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F16),
            x_11_f16, x_11_f16, vis_1, max_hops=1, fp64=True,
        )
        (r_11_3a[0, 0, 0, 0] * 98304.0).backward()
        raise AssertionError("R11-3a failed to reject tied FP16 k_mem is v_mem overflow!")
    except ValueError:
        pass

    # (b) Tied FP32 `k_mem is v_mem` where dk[0]=2.55e38 & dv[0]=2.55e38 (each finite!) sum to 5.1e38 -> FP32 inf!
    h_11_3b = m67.SemanticEvidenceHeadV67(rail_dim=2, fine_dim=2, k_reads=1, d_mem=2).to(device=device, dtype=F32)
    mh_11_3b = IterativeMultiHopSemanticModule(h_11_3b, max_hops=1, activation="relu").to(device=device, dtype=F32)
    with torch.no_grad():
        h_11_3b.wq.weight.copy_(torch.eye(2, device=device, dtype=F32))
        h_11_3b.log_tau.zero_()
        h_11_3b.null_logit.fill_(2.0)
    x_11_f32 = torch.tensor([[[[2.0, 0.0]]]], device=device, dtype=F32, requires_grad=True)
    try:
        r_11_3b, _, _ = mh_11_3b.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F32),
            x_11_f32, x_11_f32, vis_1, max_hops=1, fp64=True,
        )
        (r_11_3b[0, 0, 0, 0] * 5.1e38).backward()
        raise AssertionError("R11-3b failed to reject tied FP32 k_mem is v_mem overflow!")
    except ValueError:
        pass

    # (c) Distinct differentiable views sharing overlapping memory storage -> rejected upfront with ValueError!
    x_11_v = torch.tensor([[[[0.0, 2.0]]]], device=device, dtype=F16, requires_grad=True)
    try:
        mh_11_3a.retrieve_multihop(
            torch.tensor([[[1.0, 0.0]]], device=device, dtype=F16),
            x_11_v, x_11_v.view(1, 1, 1, 2), vis_1, max_hops=1, fp64=True,
        )
        raise AssertionError("R11-3c failed to reject distinct overlapping-storage differentiable views!")
    except ValueError:
        pass
    results["R11_3_shared_barrier_and_storage_overlap"] = (
        "PASS (tied k_mem is v_mem FP16 & FP32 sum overflows raise ValueError; overlapping views rejected upfront)"
    )

    return results


def self_test() -> dict[str, Any]:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {"device": str(device)}

    # =========================================================================
    # TEST 0: Mandatory Astra Round-1..11 Regressions (B1–B13, R2–R11)
    # =========================================================================
    report["astra_b1_b13_regressions"] = _run_astra_b1_b13_regressions(device)
    report["astra_r2_b1_b16_regressions"] = _run_astra_r2_b1_b16_regressions(device)
    report["astra_r3_b1_b14_regressions"] = _run_astra_r3_b1_b14_regressions(device)
    report["astra_r4_b1_b11_regressions"] = _run_astra_r4_b1_b11_regressions(device)
    report["astra_r5_b1_b9_regressions"] = _run_astra_r5_b1_b9_regressions(device)
    report["astra_r6_b1_b6_regressions"] = _run_astra_r6_b1_b6_regressions(device)
    report["astra_r7_b1_b10_regressions"] = _run_astra_r7_b1_b10_regressions(device)
    report["astra_r8_b1_b7_regressions"] = _run_astra_r8_b1_b7_regressions(device)
    report["astra_r9_b1_b7_regressions"] = _run_astra_r9_b1_b7_regressions(device)
    report["astra_r10_1_3_regressions"] = _run_astra_r10_1_3_regressions(device)
    report["astra_r11_1_3_regressions"] = _run_astra_r11_1_3_regressions(device)

    for act_name in ("silu", "relu", "gelu"):
        act_fn = get_activation_fn(act_name)
        for center, rad in ((-6.0, 1.5), (-1.0, 2.0), (0.0, 0.2), (1.5, 1.2), (5.0, 1.0), (0.0, 5.0)):
            ac_t = torch.tensor([center], dtype=torch.float64)
            rh_t = torch.tensor([rad], dtype=torch.float64)
            s_min, s_max, m_s, r_s, l_s = activation_interval_slopes_fp64(ac_t, rh_t, act_name)
            pts = torch.linspace(center - rad, center + rad, 1001, dtype=torch.float64)
            diffs = pts - center
            nz = diffs.abs() > 1e-12
            secants = (act_fn(pts[nz]) - act_fn(ac_t)) / diffs[nz]
            assert float(secants.min().item()) >= float(s_min.item())
            assert float(secants.max().item()) <= float(s_max.item())
            assert float(secants.abs().max().item()) <= float(l_s.item())
            assert float((secants - m_s).abs().max().item()) <= float(r_s.item())
    report["interval_slope_verification"] = "PASS (silu, relu, gelu secants strictly enclosed)"

    # =========================================================================
    # TEST 1: OutputLogitCertifier — 50 random + trained-scale ChordV67 instances
    # =========================================================================
    n_instances = 50
    cert_checks = 0
    linf_ok = 0
    ce_ok = 0
    tv_ok = 0
    l1_sharp_ok = 0
    top1_exact_certified = 0
    top1_pairwise_global_certified = 0
    top1_coarse_certified = 0
    top1_exact_false_certs = 0
    top1_coarse_false_certs = 0
    tight_ratios: list[float] = []

    for inst_idx in range(n_instances):
        vocab = [16, 20, 32, 64][inst_idx % 4]
        dim = [64, 128, 256][inst_idx % 3]
        k_reads = [1, 2, 4][inst_idx % 3]
        d_mem = [16, 32, 64][inst_idx % 3]
        fus_std = 0.0 if inst_idx == 0 else [0.02, 0.08, 0.20, 0.40][inst_idx % 4]
        model = _make_trained_scale_chord_v67(
            vocab=vocab, dim=dim, k_reads=k_reads, d_mem=d_mem,
            fusion_out_std=fus_std, seed=1000 + inst_idx, device=device,
            enable_vision=False, depth=1,
        )
        certifier = OutputLogitCertifier(model, activation="silu", target_mode="model")
        assert certifier.act_lip == 1.10

        g = torch.Generator(device="cpu").manual_seed(5000 + inst_idx)
        h_sel = torch.randn((dim,), generator=g, dtype=torch.float32).to(device) * 0.8
        r_exact = torch.randn((k_reads, d_mem), generator=g, dtype=torch.float64).to(device) * 0.5
        lex_bonus = (
            torch.randn((vocab,), generator=g, dtype=torch.float32).to(device) * 0.3
            if (inst_idx % 2 == 0)
            else None
        )

        w_in_r = model.semantic_head.fusion_in.weight.detach().double()[:, dim:]
        _, _, vh_r = torch.linalg.svd(w_in_r, full_matrices=False)
        adv_dir = vh_r[0].reshape(k_reads, d_mem)

        for pert_kind, eps_mag in (("random_small", 0.02), ("random_med", 0.25), ("adv_sv1", 0.10)):
            if pert_kind == "adv_sv1":
                delta_r = adv_dir * eps_mag
            else:
                raw_d = torch.randn((k_reads, d_mem), generator=g, dtype=torch.float64).to(device)
                delta_r = raw_d / torch.linalg.vector_norm(raw_d).clamp_min(1e-12) * eps_mag
            r_approx = r_exact + delta_r
            eps_r_true = float(torch.linalg.vector_norm(r_approx - r_exact).item())

            # Test actual model-dtype forward (`eval_fused_logits_model_dtype`)!
            z_exact, _ = certifier.eval_fused_logits_model_dtype(h_sel, r_exact, lexical_bonus=lex_bonus)
            z_approx, _, pre_approx = certifier.eval_fused_logits_model_dtype(
                h_sel, r_approx, lexical_bonus=lex_bonus, return_pre_act=True
            )
            t_idx = int(torch.randint(0, vocab, (1,), generator=g).item())
            c_res = certifier.certify_logits(
                z_approx, eps_r_true, z_exact=z_exact, target_idx=t_idx,
                h_sel=h_sel, r_approx=r_approx, pre_act=pre_approx, lexical_bonus=lex_bonus,
            )

            cert_checks += 1
            assert c_res["all_certs_valid"], f"Inst {inst_idx} {pert_kind}: cert violated: {c_res}"
            assert c_res["eps_logit_linf"] <= c_res["eps_logit_linf_global"]
            assert c_res["min_certified_gap"] >= c_res["min_certified_gap_global"] - 1e-12
            if c_res["top1_cert_coarse"]:
                assert c_res["top1_cert_pairwise_global"] and c_res["top1_cert_exact"]
            if c_res["top1_cert_pairwise_global"]:
                assert c_res["top1_cert_exact"]

            linf_ok += int(c_res["linf_valid"])
            ce_ok += int(c_res["ce_valid"])
            tv_ok += int(c_res["tv_valid"])
            l1_sharp_ok += int(c_res["l1_sharp_valid"])
            top1_exact_certified += int(c_res["top1_cert_exact"])
            top1_pairwise_global_certified += int(c_res["top1_cert_pairwise_global"])
            top1_coarse_certified += int(c_res["top1_cert_coarse"])
            if c_res["top1_cert_exact"] and (not c_res["top1_matches_exact"]):
                top1_exact_false_certs += 1
            if c_res["top1_cert_coarse"] and (not c_res["top1_matches_exact"]):
                top1_coarse_false_certs += 1
            if fus_std > 0.0:
                tight_ratios.append(c_res["tight_vs_global_linf_ratio"])

    mean_tight_ratio = sum(tight_ratios) / max(1, len(tight_ratios))
    assert mean_tight_ratio < 0.35, f"Expected strong ATG pullback tightening (<0.35), got {mean_tight_ratio}"

    report["output_logit_certifier_50inst"] = {
        "n_models": n_instances,
        "n_cert_checks": cert_checks,
        "linf_valid_rate": linf_ok / cert_checks,
        "ce_valid_rate": ce_ok / cert_checks,
        "tv_valid_rate": tv_ok / cert_checks,
        "l1_sharp_valid_rate": l1_sharp_ok / cert_checks,
        "top1_coarse_certified": top1_coarse_certified,
        "top1_pairwise_global_certified": top1_pairwise_global_certified,
        "top1_pulled_back_exact_certified": top1_exact_certified,
        "mean_tight_vs_global_linf_ratio": round(mean_tight_ratio, 4),
        "mean_tightening_speedup_x": round(1.0 / max(mean_tight_ratio, 1e-12), 2),
        "top1_exact_false_certs": top1_exact_false_certs,
        "top1_coarse_false_certs": top1_coarse_false_certs,
    }
    assert top1_exact_false_certs == 0 and top1_coarse_false_certs == 0

    # =========================================================================
    # TEST 2: retrieve_until_top1_certified — Zero-order & Low-rank rank-4/8
    #         + Direct comparison against ACTUAL `ChordV67.read`!
    # =========================================================================
    m_ret = _make_trained_scale_chord_v67(
        vocab=20, dim=128, k_reads=4, d_mem=32, fusion_out_std=0.06, seed=2027, device=device,
        enable_vision=True, depth=1,
    )
    with torch.no_grad():
        m_ret.semantic_head.log_tau.fill_(math.log(4.0))
        m_ret.semantic_head.null_logit.zero_()
    cert_ret = OutputLogitCertifier(m_ret, target_mode="model")
    tids_256, k_tiles_16 = vis67.partition_visual_tiles(256, tile_size=4, device=device)
    assert k_tiles_16 == 16

    g_ret = torch.Generator(device="cpu").manual_seed(7777)
    centers_h = F.normalize(torch.randn((4, 16, 32), generator=g_ret), dim=-1).to(device)
    k_vis = F.normalize(
        centers_h[:, tids_256, :] + 0.03 * torch.randn((4, 256, 32), generator=g_ret).to(device), dim=-1
    ).permute(1, 0, 2).contiguous()
    v_vis = F.normalize(torch.randn((256, 4, 32), generator=g_ret).to(device), dim=-1) * 1.2
    m_b_ret = float(torch.linalg.vector_norm(v_vis.double(), ord=2, dim=-1).max().item()) * (1.0 + 1e-12)

    n_q_eval = 20
    eval_queries = []
    for qi in range(n_q_eval):
        h_q_in = torch.randn((128,), generator=g_ret).to(device) * (0.45 if qi < 14 else 0.12)
        q_custom = torch.stack(
            [
                F.normalize(
                    centers_h[hi, (qi + hi * 3) % 16] + 0.05 * torch.randn((32,), generator=g_ret).to(device),
                    dim=-1,
                )
                for hi in range(4)
            ],
            dim=0,
        )
        eval_queries.append((h_q_in, q_custom))

    ret_summary: dict[str, Any] = {}
    for mode_label, use_fo, lr_val, use_lp in (
        ("zero_order_global", False, None, False),
        ("zero_order_pullback", False, None, True),
        ("first_order_rank4_pullback", True, 4, True),
        ("first_order_rank8_pullback", True, 8, True),
    ):
        prebuilt = [
            build_bound_visual_index(
                k_vis[:, hi, :], v_vis[:, hi, :], tids_256,
                use_first_order=use_fo, low_rank=lr_val, m_bound=m_b_ret,
            )
            for hi in range(4)
        ]
        opened_counts = []
        exact_matches = 0
        certs_ok = 0
        certified_stops = 0
        tier_hist = {0: 0, 1: 0, 2: 0}
        for h_q_in, q_custom in eval_queries:
            # True zero-scan lazy invocation passing ONLY prebuilt_indices!
            res = cert_ret.retrieve_until_top1_certified(
                h_sel=h_q_in,
                q=q_custom,
                m_bound=m_b_ret,
                allow_tier0=True,
                use_first_order=use_fo,
                low_rank=lr_val,
                use_local_pullback=use_lp,
                verify_against_dense=True,
                prebuilt_indices=prebuilt,
            )
            assert res["all_certs_valid"], f"{mode_label} cert violated: {res}"
            assert res["top1_matches_exact"], f"{mode_label} argmax mismatch!"
            opened_counts.append(res["n_tiles_opened"])
            exact_matches += int(res["top1_matches_exact"])
            certs_ok += int(res["all_certs_valid"])
            certified_stops += int(res["top1_cert_exact"])
            tier_hist[res["tier"]] += 1

        mean_opened = sum(opened_counts) / n_q_eval
        assert mean_opened < 64.0, f"{mode_label} failed to save tiles: mean_opened={mean_opened}"
        assert exact_matches == n_q_eval and certs_ok == n_q_eval
        ret_summary[mode_label] = {
            "n_queries": n_q_eval,
            "n_tiles_total": 64,
            "mean_tiles_opened": round(mean_opened, 3),
            "tile_savings_pct": round(100.0 * (1.0 - mean_opened / 64.0), 2),
            "exact_argmax_match_rate": exact_matches / n_q_eval,
            "cert_valid_rate": certs_ok / n_q_eval,
            "certified_early_stop_rate": certified_stops / n_q_eval,
            "tier_histogram": {f"tier{k}": v_c for k, v_c in tier_hist.items()},
        }
    assert (
        ret_summary["zero_order_pullback"]["mean_tiles_opened"]
        <= ret_summary["zero_order_global"]["mean_tiles_opened"]
    )

    # End-to-end verification against ACTUAL `ChordV67.read(state, positions=-1, semantic_mode="dense")`!
    imgs_mm = torch.randn(1, 3, 32, 32, device=device)
    pre_mm = torch.randint(1, 20, (1, 3), device=device)
    suf_mm = torch.randint(1, 20, (1, 6), device=device)
    x0_mm, meta_mm = m_ret.prepare_text_and_image(pre_mm, imgs_mm, suf_mm)
    st_mm = m_ret.states_from_prepared(x0_mm, meta_mm)
    z_actual_model = m_ret.read(st_mm, positions=-1, semantic_mode="dense")[0]
    h_full_mm = m_ret.norm_f((st_mm.u + st_mm.v) * 0.5)
    res_mm = cert_ret.retrieve_until_top1_certified_from_state(
        m_ret, h_full_mm, meta_mm, query_pos=-1, tile_size=4,
        use_first_order=True, low_rank=4, verify_against_dense=True,
    )
    actual_model_argmax = int(torch.argmax(z_actual_model).item())
    actual_model_linf = float((res_mm["logits"].double() - z_actual_model.double()).abs().max().item())
    assert res_mm["all_certs_valid"] and res_mm["top1_matches_exact"]
    assert res_mm["top1_idx"] == actual_model_argmax, f"Mismatch vs actual ChordV67.read: {res_mm['top1_idx']} vs {actual_model_argmax}"
    assert actual_model_linf <= res_mm["cert"]["eps_logit_linf"], (
        f"Actual ChordV67.read linf {actual_model_linf} > cert {res_mm['cert']['eps_logit_linf']}"
    )
    ret_summary["chord_v67_actual_read_check"] = {
        "n_tiles_total": res_mm["n_tiles_total"],
        "n_tiles_opened": res_mm["n_tiles_opened"],
        "tier": res_mm["tier"],
        "top1_matches_actual_chord_read": res_mm["top1_idx"] == actual_model_argmax,
        "actual_read_linf": round(actual_model_linf, 9),
        "cert_logit_linf": round(res_mm["cert"]["eps_logit_linf"], 9),
        "all_certs_valid": res_mm["all_certs_valid"],
    }
    report["retrieve_until_top1_certified"] = ret_summary

    # =========================================================================
    # TEST 3: IterativeMultiHopSemanticModule — Step-0 equivalence, autograd,
    #         static & dynamic closed-form certs + query-ball cert + local Jacobian!
    # =========================================================================
    m_mh = _make_trained_scale_chord_v67(
        vocab=20, dim=64, k_reads=2, d_mem=16, fusion_out_std=0.05, seed=3030, device=device,
        enable_vision=True, depth=1,
    )
    orig_param_ids = {k: id(p) for k, p in m_mh.semantic_head.named_parameters()}
    orig_param_clones = {k: p.detach().clone() for k, p in m_mh.semantic_head.named_parameters()}

    mh_mod = IterativeMultiHopSemanticModule(m_mh.semantic_head, max_hops=3, activation="silu")
    for k, p in m_mh.semantic_head.named_parameters():
        assert id(p) == orig_param_ids[k] and torch.equal(p, orig_param_clones[k])

    imgs_3 = torch.randn(2, 3, 16, 16, device=device)
    pre_3 = torch.randint(1, 20, (2, 3), device=device)
    suf_3 = torch.randint(1, 20, (2, 5), device=device)
    x0_3, meta_3 = m_mh.prepare_text_and_image(pre_3, imgs_3, suf_3)
    st_3 = m_mh.states_from_prepared(x0_3, meta_3)
    h_full_3 = m_mh.norm_f((st_3.u + st_3.v) * 0.5)

    out_1hop, _ = m_mh.semantic_head(h_full_3, meta_3, positions=-1, mode="dense")
    out_mh_step0, _ = mh_mod(h_full_3, meta_3, positions=-1, mode="dense", return_aux=True, max_hops=3)
    step0_max_diff = float((out_mh_step0 - out_1hop).abs().max().item())
    assert step0_max_diff == 0.0

    with torch.no_grad():
        out_mh_halt0, aux_halt0 = mh_mod(
            h_full_3, meta_3, positions=-1, mode="dense", return_aux=True, max_hops=3, halt_tol=1e-4
        )
    assert aux_halt0["hops_executed"] == 1 and aux_halt0["mean_hops_used"] == 1.0
    assert float((out_mh_halt0 - out_1hop).abs().max().item()) == 0.0

    # Step-0 backward with non-zero fusion_out gives immediate finite nonzero grad on hop_out
    mh_mod.zero_grad(set_to_none=True)
    out_mh_step0.pow(2).mean().backward()
    assert mh_mod.hop_out.weight.grad is not None and torch.isfinite(mh_mod.hop_out.weight.grad).all()
    assert float(mh_mod.hop_out.weight.grad.abs().max().item()) > 0.0

    # Finite nonzero autograd across 2 & 3 hops
    with torch.no_grad():
        nn.init.normal_(mh_mod.hop_out.weight, std=0.08)
    grad_checks: dict[str, Any] = {}
    for h_cnt in (2, 3):
        mh_mod.zero_grad(set_to_none=True)
        m_mh.zero_grad(set_to_none=True)
        x0_g, meta_g = m_mh.prepare_text_and_image(pre_3, imgs_3, suf_3)
        st_g = m_mh.states_from_prepared(x0_g, meta_g)
        h_full_g = m_mh.norm_f((st_g.u + st_g.v) * 0.5)
        out_h, aux_h = mh_mod(h_full_g, meta_g, positions=-1, mode="dense", return_aux=True, max_hops=h_cnt)
        assert aux_h["hops_executed"] == h_cnt
        out_h.pow(2).mean().backward()
        for pname, p in [
            ("hop_in.weight", mh_mod.hop_in.weight),
            ("hop_in.bias", mh_mod.hop_in.bias),
            ("hop_out.weight", mh_mod.hop_out.weight),
            ("wq.weight", m_mh.semantic_head.wq.weight),
            ("wk_fine.weight", m_mh.semantic_head.wk_fine.weight),
            ("wv_fine.weight", m_mh.semantic_head.wv_fine.weight),
            ("fusion_in.weight", m_mh.semantic_head.fusion_in.weight),
            ("fusion_out.weight", m_mh.semantic_head.fusion_out.weight),
        ]:
            assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
        grad_checks[f"{h_cnt}_hops"] = {
            "hop_out_grad_max": round(float(mh_mod.hop_out.weight.grad.abs().max().item()), 6),
            "hop_in_grad_max": round(float(mh_mod.hop_in.weight.grad.abs().max().item()), 6),
            "all_finite_nonzero": True,
        }

    # Multi-hop Error Certificates: verify static e_H, dynamic e_H_dynamic, AND query-ball e_H_ball independently (A4!)
    mh_cert_trials = 0
    mh_static_valid = 0
    mh_dynamic_valid = 0
    mh_ball_valid = 0
    mh_e2e_logit_valid = 0
    ball_vs_naive_ratios: list[float] = []
    jac_vs_global_ratios: list[float] = []
    cert_m_mh = OutputLogitCertifier(m_mh, target_mode="fp64")
    tids_64, _ = vis67.partition_visual_tiles(64, tile_size=4, device=device)

    for anchored in (False, True):
        mh_c = IterativeMultiHopSemanticModule(
            m_mh.semantic_head, max_hops=3, activation="silu", anchored_query_state=anchored
        )
        with torch.no_grad():
            nn.init.normal_(mh_c.hop_out.weight, std=0.05)

        for n_hops_test in (2, 3):
            for trial in range(6):
                g_t = torch.Generator(device="cpu").manual_seed(8000 + trial * 17 + n_hops_test * 3 + int(anchored))
                h_t = torch.randn((64,), generator=g_t, dtype=torch.float64).to(device) * 0.9
                c_t = F.normalize(torch.randn((2, 4, 16), generator=g_t, dtype=torch.float64), dim=-1).to(device)
                k_t = F.normalize(
                    c_t[:, tids_64, :] + 0.03 * torch.randn((2, 64, 16), generator=g_t, dtype=torch.float64).to(device),
                    dim=-1,
                ).permute(1, 0, 2).contiguous()
                v_t = F.normalize(
                    torch.randn((64, 2, 16), generator=g_t, dtype=torch.float64).to(device), dim=-1
                ) * 1.2
                m_v_t = float(torch.linalg.vector_norm(v_t, ord=2, dim=-1).max().item()) * (1.0 + 1e-12)
                use_fo_t = (trial % 2 == 1)
                idxs_mh = [
                    build_bound_visual_index(
                        k_t[:, hi, :], v_t[:, hi, :], tids_64,
                        use_first_order=use_fo_t, low_rank=(4 if use_fo_t else None), m_bound=m_v_t,
                    )
                    for hi in range(2)
                ]

                b_out = mh_c.retrieve_multihop_ball_certified(
                    h_t, idxs_mh, max_hops=n_hops_test, eps_tol=0.04,
                    m_bound=m_v_t, compute_jacobians=True, verify_against_dense=True,
                )
                nc = b_out["naive_global_cert"]
                static_ok = bool(b_out["actual_hop_err"] <= nc["e_H"])
                assert static_ok, f"Static e_H violated: actual={b_out['actual_hop_err']} > e_H={nc['e_H']}"
                assert b_out["ball_cert_valid"], f"Ball cert violated: {b_out}"
                assert b_out["naive_cert_valid"], f"Dynamic global cert violated: {b_out}"
                if anchored or n_hops_test <= 2:
                    assert nc["e_H_geometric_is_sound"]
                else:
                    assert not nc["e_H_geometric_is_sound"]

                z_ex_mh, _ = cert_m_mh.eval_fused_logits_fp64(h_t, b_out["reads_exact"])
                z_ap_mh, _, pre_ap_mh = cert_m_mh.eval_fused_logits_fp64(
                    h_t, b_out["reads"], return_pre_act=True
                )
                c_e2e = cert_m_mh.certify_logits(
                    z_ap_mh, b_out["e_per_hop_ball_heads"][-1], z_exact=z_ex_mh,
                    h_sel=h_t, r_approx=b_out["reads"], pre_act=pre_ap_mh,
                )
                assert c_e2e["all_certs_valid"], f"E2E multihop ball->logit cert failed: {c_e2e}"

                mh_cert_trials += 1
                mh_static_valid += int(static_ok)
                mh_dynamic_valid += int(b_out["naive_cert_valid"])
                mh_ball_valid += int(b_out["ball_cert_valid"])
                mh_e2e_logit_valid += int(c_e2e["all_certs_valid"])
                if b_out["e_H_naive_global"] > 0.0 and math.isfinite(b_out["e_H_naive_global"]):
                    ball_vs_naive_ratios.append(b_out["ball_vs_naive_ratio"])
                g_ly = nc["L_y"]
                if g_ly > 0.0:
                    max_j = max(max(row) for row in b_out["local_jacobian_norms_per_hop"])
                    jac_vs_global_ratios.append(max_j / g_ly)

    # Dedicated confident-hop witness
    g_conf = torch.Generator(device="cpu").manual_seed(4242)
    k_conf = torch.eye(16, device=device, dtype=torch.float64)
    v_conf = F.normalize(torch.randn((16, 16), generator=g_conf, dtype=torch.float64).to(device), dim=-1) * 4.0
    q_conf = k_conf[0].clone()
    jac_conf = compute_local_softmax_jacobian(q_conf, k_conf, v_conf, tau=8.0, u=0.05)
    assert jac_conf["max_weight"] > 0.99 and jac_conf["contraction_vs_global"] < 0.05
    idx_conf = build_bound_visual_index(
        k_conf, v_conf, torch.arange(16, device=device) // 4, m_bound=4.0 * (1.0 + 1e-12)
    )
    rho_test = 0.02
    ball_conf = certify_query_ball_retrieval_head(
        idx_conf, q_conf, rho_test, tau=8.0, u=0.05, m_bound=4.0 * (1.0 + 1e-12), all_open=True
    )
    q_pert = F.normalize(q_conf + 0.015 * k_conf[1], dim=-1)
    y_ex_pert = vis67.Adaptive3TierVisualMemory.dense_oracle(idx_conf, q_pert, tau=8.0, u=0.05)
    actual_conf = float(torch.linalg.vector_norm(ball_conf["output"] - y_ex_pert).item())
    naive_conf = jac_conf["global_L_y"] * rho_test
    assert actual_conf <= ball_conf["cert_ball_l2"] < 0.1 * naive_conf

    mean_ball_ratio = sum(ball_vs_naive_ratios) / max(1, len(ball_vs_naive_ratios))
    assert mean_ball_ratio < 0.5

    # =========================================================================
    # TEST 4: Split-Subspace Compositional 2-Hop > 1-Hop Separation (`S_1 perp S_2`; R2-B11!)
    # =========================================================================
    def _train_chain_model(
        max_hops: int,
        seed: int,
        steps: int = 120,
        *,
        k_reads_tr: int = 1,
        nonlinear_clf: bool = False,
        s1_restrict_onehop: bool = True,
    ) -> float:
        torch.manual_seed(seed)
        dm = 32
        n_cls = 8
        head = m67.SemanticEvidenceHeadV67(
            rail_dim=dm, fine_dim=dm, k_reads=k_reads_tr, d_mem=dm, init_tau=4.0, init_null_logit=-2.0
        ).to(device)
        if k_reads_tr == 1:
            with torch.no_grad():
                head.wq.weight.copy_(torch.eye(dm, device=device))
        mh = IterativeMultiHopSemanticModule(head, max_hops=max_hops, hop_hidden_dim=64, activation="silu").to(device)
        s1_wrap = S1SubspaceOneHopWrapper(head, hop1_subspace_dim=dm // 2) if (max_hops == 1 and s1_restrict_onehop) else None
        proto_ref = sample_two_hop_chain_batch(
            batch_size=2, n_chains=n_cls, n_classes=n_cls, d_mem=dm,
            split_subspaces=True, balanced_complete=True, device=device, seed=seed,
        )["class_prototypes"]
        in_clf_dim = k_reads_tr * dm
        if nonlinear_clf:
            clf: nn.Module = nn.Sequential(
                nn.Linear(in_clf_dim, 64),
                nn.SiLU(),
                nn.Linear(64, n_cls),
            ).to(device)
        else:
            clf = nn.Linear(in_clf_dim, n_cls, bias=False).to(device)
            if k_reads_tr == 1:
                with torch.no_grad():
                    clf.weight.copy_(proto_ref * 4.0)
        # Train ALL relevant query/hop/classifier parameters including `head.wq` (R2-B11!)
        params = list(mh.hop_parameters()) + [head.wq.weight, head.log_tau, head.null_logit] + list(clf.parameters())
        opt = torch.optim.Adam(params, lr=2.5e-2)
        gen_tr = torch.Generator(device="cpu").manual_seed(10000 + seed)
        for _ in range(steps):
            batch = sample_two_hop_chain_batch(
                batch_size=64, n_chains=n_cls, n_classes=n_cls, d_mem=dm,
                n_distractors=4, k_reads=k_reads_tr, distinct_labels=True,
                balanced_complete=True, split_subspaces=True,
                device=device, generator=gen_tr,
            )
            if s1_wrap is not None:
                reads_out = s1_wrap.retrieve_onehop(
                    batch["h_query"], batch["k_mem"], batch["v_mem"], batch["vis_mask"]
                )
            else:
                reads_out, _, _ = mh.retrieve_multihop(
                    batch["h_query"], batch["k_mem"], batch["v_mem"], batch["vis_mask"],
                    mode="dense", max_hops=max_hops,
                )
            logits = clf(reads_out[:, 0].reshape(64, -1))
            loss = F.cross_entropy(logits, batch["targets"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            gen_ev = torch.Generator(device="cpu").manual_seed(99999)
            ev = sample_two_hop_chain_batch(
                batch_size=512, n_chains=n_cls, n_classes=n_cls, d_mem=dm,
                n_distractors=4, k_reads=k_reads_tr, distinct_labels=True,
                balanced_complete=True, split_subspaces=True,
                device=device, generator=gen_ev,
            )
            if s1_wrap is not None:
                r_ev = s1_wrap.retrieve_onehop(ev["h_query"], ev["k_mem"], ev["v_mem"], ev["vis_mask"])
            else:
                r_ev, _, _ = mh.retrieve_multihop(
                    ev["h_query"], ev["k_mem"], ev["v_mem"], ev["vis_mask"],
                    mode="dense", max_hops=max_hops,
                )
            preds = clf(r_ev[:, 0].reshape(512, -1)).argmax(dim=-1)
            return float((preds == ev["targets"]).float().mean().item())

    acc_1hop = _train_chain_model(max_hops=1, seed=42, steps=120, k_reads_tr=1, nonlinear_clf=False, s1_restrict_onehop=True)
    acc_1hop_mlp = _train_chain_model(max_hops=1, seed=43, steps=80, k_reads_tr=1, nonlinear_clf=True, s1_restrict_onehop=True)
    acc_1hop_multihead = _train_chain_model(max_hops=1, seed=44, steps=60, k_reads_tr=16, nonlinear_clf=True, s1_restrict_onehop=True)
    acc_2hop = _train_chain_model(max_hops=2, seed=42, steps=120, k_reads_tr=1, nonlinear_clf=False, s1_restrict_onehop=False)
    assert acc_2hop >= 0.98, f"2-hop model failed to solve split-subspace 2-hop chains: acc_2hop={acc_2hop}"
    assert acc_1hop <= 0.20, f"1-hop S_1 linear model beat chance: acc_1hop={acc_1hop}"
    assert acc_1hop_mlp <= 0.20, f"1-hop S_1 MLP model beat chance: acc_1hop_mlp={acc_1hop_mlp}"
    assert acc_1hop_multihead <= 0.20, f"1-hop S_1 16-head MLP beat chance: acc_1hop_multihead={acc_1hop_multihead}"

    report["iterative_multihop"] = {
        "zero_weight_mutation": True,
        "step0_exact_single_hop_max_diff": step0_max_diff,
        "step0_adaptive_halt_hops_executed": aux_halt0["hops_executed"],
        "autograd_checks": grad_checks,
        "cumulative_cert_trials": mh_cert_trials,
        "static_closed_cert_valid_rate": mh_static_valid / mh_cert_trials,
        "dynamic_global_cert_valid_rate": mh_dynamic_valid / mh_cert_trials,
        "query_ball_cert_valid_rate": mh_ball_valid / mh_cert_trials,
        "e2e_multihop_to_logit_cert_valid_rate": mh_e2e_logit_valid / mh_cert_trials,
        "mean_ball_vs_naive_cert_ratio": round(mean_ball_ratio, 4),
        "mean_ball_tightening_x": round(1.0 / max(mean_ball_ratio, 1e-12), 2),
        "mean_local_jac_vs_global_L_y_ratio": round(sum(jac_vs_global_ratios) / max(1, len(jac_vs_global_ratios)), 4),
        "confident_hop_witness": {
            "max_softmax_weight": round(jac_conf["max_weight"], 6),
            "local_jac_norm": round(jac_conf["spectral_norm"], 6),
            "global_L_y": round(jac_conf["global_L_y"], 4),
            "jac_contraction_ratio": round(jac_conf["contraction_vs_global"], 6),
            "actual_err": round(actual_conf, 6),
            "query_ball_cert": round(ball_conf["cert_ball_l2"], 6),
            "naive_global_cert": round(naive_conf, 6),
            "ball_vs_naive_tightening_x": round(naive_conf / max(ball_conf["cert_ball_l2"], 1e-12), 2),
        },
        "two_hop_benchmark": {
            "split_subspaces": True,
            "balanced_complete": True,
            "s1_subspace_enforced_1hop": True,
            "n_classes": 8,
            "chance_acc": 0.125,
            "acc_1hop_s1_linear": round(acc_1hop, 4),
            "acc_1hop_s1_mlp": round(acc_1hop_mlp, 4),
            "acc_1hop_s1_16head_mlp": round(acc_1hop_multihead, 4),
            "acc_2hop": round(acc_2hop, 4),
            "separation_delta": round(acc_2hop - max(acc_1hop, acc_1hop_mlp, acc_1hop_multihead), 4),
        },
    }
    report["status"] = "PASS"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chord v6.7 Iterative Multi-Hop Semantic Reasoning & End-to-End Logit Certificates self-test"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    out = self_test()
    print(json.dumps(out, indent=2, allow_nan=False))
