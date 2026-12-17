# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Differentiable Sub-Quadratic Causal Semantic Training for Chord v6.7 (`O(N^{3/2})` & `O(N log N)`).

Resolves the quadratic `O(N^2)` compute bottleneck of `SemanticEvidenceHeadV67` during full-sequence
(`Q = N`) autoregressive training while matching the exact-real contracts of Lean 4 Section VI.1
(`Chord/SemanticScalingAndCertsV67.lean`) with independent FP64 numerical error enclosures and
fail-closed certificates (`+inf` whenever arithmetic validity or underflow/overflow cannot be enclosed):

Visibility contracts (explicitly separated):
  - `causal_rail_mode="le"` (DEFAULT for standalone retrieval): strict autoregressive rail causality
    `Permits(q, m) & (j <= q_rail_pos)` for rail tokens, and `Permits(q, m)` for fine visual tokens.
  - `causal_rail_mode="lt"`: strictly past rail causality `Permits(q, m) & (j < q_rail_pos)` for rail
    tokens, and `Permits(q, m)` for fine visual tokens.
  - `causal_rail_mode="permits"` (DEFAULT for `semantic_head_retrieve_subquad`, matching V66/V67
    `SemanticEvidenceHeadV66.retrieve_dense` and Lean `Permits`): `valid & (doc == q_doc) & (ev <= q_ev)`.
    NOTE: `"permits"` intentionally allows bidirectional access within a completed event (e.g. a shared
    event ID); causal equivalence under `"permits"` requires a validated V66 schedule (singleton text
    events + contiguous documents), which `semantic_head_retrieve_subquad` enforces via
    `_validate_schedule_meta_subquad`. For strict positional causality on arbitrary event schedules,
    use `"le"` or `"lt"`.

Engines:
  1. `retrieve_paged_train_1level`: Vectorized 1-level causal paged training. With default auto-scaled
     `page_size = isqrt(N)` and `tile_size = None` (`fine_page_size ≈ isqrt(n_fine)`), under bounded
     document boundaries per query and monotone events, `O((N + M_f) * sqrt(N + M_f) * K_read * d_mem)`
     forward & backward compute and `O(N + M_f)` peak memory via shared-buffer chunked autograd.
  2. `retrieve_paged_train_tree`: Bottom-up `B`-ary causal summary tree using exact Lean
     `hierarchical_partition_conservation` + top-down vectorized causal beam routing. With bounded
     document boundaries and monotone events, `O((N + M_f) * B * k_beam * log_B(N + M_f) * K_read * d_mem)`
     = `O((N + M_f) log(N + M_f))` forward & backward compute and `O(N + M_f)` peak memory.
  3. `retrieve_paged_train_geometric_simplex` (Primary ATG Text+Vision Engine):
     Pairs a **true 2D Morton spatial quadtree** for coherent fine visual patches (`n_fine`) with
     **ATG Geometric Causal Prefix-Simplex / Cross-Polytope Partitioning on `S^{d-1}`** (`b_coarse`
     coarse cones, optional `b_fine` sub-cones, `O(N)`-memory parallel-axis centered prefix scans,
     100% zero-SVD low-rank moments on the rail path, `O(log n_blk)` causal event-threshold prefix lookup,
     and bounded cone opening `m_bucket=16` by default).

Complexity assumptions:
  - Sub-quadratic asymptotic bounds assume ALL of:
    (a) contiguous document IDs (no document ID reappears after ending, matching Lean `ValidSchedule`),
    (b) bounded document-boundary transitions per query,
    (c) non-decreasing (monotone) `event_id` within each document,
    (d) aligned autoregressive queries (`q_doc[t] == doc_id[n_fine + t]` in standalone `le`/`lt`),
    (e) `O(1)` opening parameters (`k_open`, `k_beam`, `m_bucket`), and
    (f) for 1-level retrieval, auto-scaled `tile_size=None` (or `M_f = O(sqrt(N))`).
    Schedules violating these preconditions (reappearing docs, non-monotone events, external queries
    targeting earlier docs, or unbounded `m_bucket=None`) fall back cleanly to exact evaluation for
    correctness and are reported in runtime `executed_ops` telemetry.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V66_DIR = REPO_ROOT / "benchmarks" / "v6_6_colab"
V67_DIR = Path(__file__).resolve().parent

_I64_MAX = int(torch.iinfo(torch.int64).max)  # 2**63 - 1 (full int64 domain, fixes R2-3!)
_I64_MIN = int(torch.iinfo(torch.int64).min)  # -2**63
_INF_BOX = 1e300
_LN2 = math.log(2.0)
_U64 = 2.0 ** -53  # IEEE-754 float64 unit roundoff (~1.110223e-16)
_SUB64 = 2.0 ** -1074  # Exact IEEE-754 float64 smallest positive subnormal (~4.940656e-324)
_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
_WORK_MEM_BUDGET = 2_097_152  # Hard <= 16 MiB FP64 working-tensor scalar cap
_PAIR_INDEX_BUDGET = 8_192    # Hard O(1) cap on [B, K, qc, n_pages] index grids

_V66_MOD_CACHE: Any = None


def _import_v66() -> Any:
    global _V66_MOD_CACHE
    if _V66_MOD_CACHE is not None:
        return _V66_MOD_CACHE
    v66_str = str(V66_DIR)
    if v66_str not in sys.path:
        sys.path.insert(0, v66_str)
    import models_chord_v66 as v66  # type: ignore
    _V66_MOD_CACHE = v66
    return v66


# ---------------- 1. Numerical Helpers, Strict Validation & Gap-Aware Truncated SVD ----------------

@contextlib.contextmanager
def _autocast_disabled(device: torch.device):
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        yield


def _safe_l2_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = True, *, upper: bool = False) -> torch.Tensor:
    """Overflow-safe & zero-grad-safe exact (or outward-certified `upper=True`) L2 norm (fixes R3-4, R3-13, subnormal norms!)."""
    has_nan = torch.isnan(x).any(dim=dim, keepdim=keepdim)
    has_inf = torch.isinf(x).any(dim=dim, keepdim=keepdim)
    x_fin = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    scale = x_fin.abs().amax(dim=dim, keepdim=True).detach()
    scale_safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    xs = x_fin / scale_safe
    sq = (xs * xs).sum(dim=dim, keepdim=keepdim)
    pos = sq > 0.0
    safe_sq = torch.where(pos, sq, torch.ones_like(sq))
    scale_out = scale_safe if keepdim else scale_safe.squeeze(dim)
    res = torch.where(pos, scale_out * safe_sq.sqrt(), torch.zeros_like(sq))
    if upper:
        d_sz = int(x.size(dim))
        has_multi_nz = (x_fin != 0.0).sum(dim=dim, keepdim=keepdim) > 1
        gt1 = pos & ((sq > 1.0) | has_multi_nz)
        res_hi = res * (1.0 + float(d_sz + 8) * _U64)
        res_next = torch.nextafter(res_hi, torch.full_like(res_hi, float("inf")))
        res = torch.where(gt1 & (scale_out < 1e-290), res_next, torch.where(gt1, res_hi, res))
    res = torch.where(has_inf, torch.full_like(res, float("inf")), res)
    return torch.where(has_nan, torch.full_like(res, float("nan")), res)


def _safe_hypot3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Overflow-free, underflow-free, NaN-propagating `sqrt(a^2 + b^2 + c^2)`."""
    has_nan = torch.isnan(a) | torch.isnan(b) | torch.isnan(c)
    has_inf = torch.isinf(a) | torch.isinf(b) | torch.isinf(c)
    af = torch.where(torch.isfinite(a), a, torch.zeros_like(a))
    bf = torch.where(torch.isfinite(b), b, torch.zeros_like(b))
    cf = torch.where(torch.isfinite(c), c, torch.zeros_like(c))
    scale = torch.maximum(torch.maximum(af.abs(), bf.abs()), cf.abs()).detach()
    pos = scale > 0.0
    s_safe = torch.where(pos, scale, torch.ones_like(scale))
    aa = af / s_safe
    bb = bf / s_safe
    cc = cf / s_safe
    sq = aa * aa + bb * bb + cc * cc
    sq_pos = sq > 0.0
    sq_safe = torch.where(sq_pos, sq, torch.ones_like(sq))
    res = torch.where(pos & sq_pos, s_safe * sq_safe.sqrt(), torch.zeros_like(sq))
    res = torch.where(has_inf, torch.full_like(res, float("inf")), res)
    return torch.where(has_nan, torch.full_like(res, float("nan")), res)


def _reduce_grad_to_shape(grad: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """Sum `grad` along broadcast dimensions to match `target_shape`."""
    if grad.shape == target_shape:
        return grad
    g = grad
    while g.ndim > len(target_shape):
        g = g.sum(dim=0)
    red_dims = [i for i, (gs, ts) in enumerate(zip(g.shape, target_shape)) if ts == 1 and gs != 1]
    if red_dims:
        g = g.sum(dim=red_dims, keepdim=True)
    return g


def _safe_mul3_grad(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Overflow/underflow-safe 3-way product `a * b * c` preventing spurious `(+inf) * 0 = NaN` (fixes R5-2!)."""
    ab = a * b
    fast_ok = (
        torch.isfinite(ab)
        & ((ab == 0.0) == ((a == 0.0) | (b == 0.0)))
        & (ab.abs() < 1e150)
    )
    if bool(fast_ok.all().item()):
        fin_c = torch.isfinite(c)
        return torch.where(fin_c & ((ab == 0.0) | (c == 0.0)), torch.zeros_like(ab * c), ab * c)
    any_nan = torch.isnan(a) | torch.isnan(b) | torch.isnan(c)
    any_inf = torch.isinf(a) | torch.isinf(b) | torch.isinf(c)
    fin_all = (~any_nan) & (~any_inf)
    nz = (a != 0.0) & (b != 0.0) & (c != 0.0)
    a_abs = torch.where(fin_all & nz, a.abs(), torch.ones_like(a)).clamp_min(_SUB64)
    b_abs = torch.where(fin_all & nz, b.abs(), torch.ones_like(b)).clamp_min(_SUB64)
    c_abs = torch.where(fin_all & nz, c.abs(), torch.ones_like(c)).clamp_min(_SUB64)
    log_mag = a_abs.log() + b_abs.log() + c_abs.log()
    sgn = torch.sign(a) * torch.sign(b) * torch.sign(c)
    val_log = torch.where(nz, sgn * torch.exp(log_mag.clamp_max(710.0)), torch.zeros_like(log_mag))
    val_fast = torch.where((ab == 0.0) | (c == 0.0), torch.zeros_like(log_mag), ab * c)
    val_fin = torch.where(fast_ok, val_fast, val_log)
    return torch.where(fin_all, val_fin, ab * c)


class _SafeScaledDotFn(torch.autograd.Function):
    """Scaled dot product `where(act, tau * <q, k>, 0)` immune to `(+inf) * 0 = NaN` in backward (fixes R5-2!)."""

    @staticmethod
    def forward(
        ctx,
        q_u: torch.Tensor,
        k_m: torch.Tensor,
        tau_b: torch.Tensor,
        act_mask: torch.Tensor,
        use_matmul: bool = False,
    ):
        dots_raw = torch.matmul(q_u, k_m.mT) if use_matmul else (q_u * k_m).sum(dim=-1)
        dots = torch.where(act_mask, dots_raw, torch.zeros_like(dots_raw))
        scores = torch.where(act_mask, tau_b * dots, torch.zeros_like(dots))
        ctx.save_for_backward(q_u, k_m, tau_b, dots, act_mask)
        ctx.use_matmul = bool(use_matmul)
        return scores

    @staticmethod
    def backward(ctx, g_s: torch.Tensor):
        q_u, k_m, tau_b, dots, act_mask = ctx.saved_tensors
        g_act = torch.where(act_mask, g_s, torch.zeros_like(g_s))
        grad_q = None
        grad_k = None
        grad_tau = None
        if ctx.use_matmul:
            gt = g_act * tau_b
            fast_ok = (
                torch.isfinite(gt)
                & ((gt == 0.0) == ((g_act == 0.0) | (tau_b == 0.0)))
                & (gt.abs() < 1e150)
                & torch.isfinite(k_m).all()
                & torch.isfinite(q_u).all()
            )
            if bool(fast_ok.all().item()):
                if ctx.needs_input_grad[0]:
                    grad_q = torch.matmul(gt, k_m)
                if ctx.needs_input_grad[1]:
                    grad_k = torch.matmul(gt.mT, q_u)
            else:
                n_q = int(q_u.size(-2))
                m_k = int(k_m.size(-2))
                d_m = int(q_u.size(-1))
                b_lead = int(g_act[..., 0, 0].numel())
                q_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b_lead * m_k * d_m))
                if ctx.needs_input_grad[0]:
                    grad_q = torch.zeros_like(q_u)
                if ctx.needs_input_grad[1]:
                    grad_k = torch.zeros_like(k_m)
                t_u = tau_b.unsqueeze(-1)
                for q0 in range(0, n_q, q_step):
                    q1 = min(n_q, q0 + q_step)
                    ga_sl = g_act[..., q0:q1, :].unsqueeze(-1)
                    if grad_q is not None:
                        grad_q[..., q0:q1, :] = _safe_mul3_grad(ga_sl, t_u, k_m.unsqueeze(-3)).sum(dim=-2)
                    if grad_k is not None:
                        grad_k.add_(_safe_mul3_grad(ga_sl, t_u, q_u[..., q0:q1, :].unsqueeze(-2)).sum(dim=-3))
        else:
            g_u = g_act.unsqueeze(-1)
            t_u = tau_b.unsqueeze(-1)
            if ctx.needs_input_grad[0]:
                grad_q = _reduce_grad_to_shape(_safe_mul3_grad(g_u, t_u, k_m), tuple(q_u.shape))
            if ctx.needs_input_grad[1]:
                grad_k = _reduce_grad_to_shape(_safe_mul3_grad(g_u, t_u, q_u), tuple(k_m.shape))
        if ctx.needs_input_grad[2]:
            fin_gd = torch.isfinite(g_act) & torch.isfinite(dots)
            g_tau_raw = torch.where(fin_gd & ((g_act == 0.0) | (dots == 0.0)), torch.zeros_like(dots), g_act * dots)
            grad_tau = _reduce_grad_to_shape(g_tau_raw, tuple(tau_b.shape))
        return grad_q, grad_k, grad_tau, None, None


def _safe_tensor_version(t: torch.Tensor) -> int | None:
    """Read `_version` safely even for tensors created under `torch.inference_mode()` (fixes A6!)."""
    if t.is_inference():
        return None
    return int(t._version)


def _digest_tensors(tensors: list[torch.Tensor | None], scalars: tuple[Any, ...] = ()) -> bytes:
    """Compute a fast 128-bit BLAKE2b digest sealing scalars + exact shapes, dtypes & bits (`<= 4 MiB` recursive slices -> R3-5, R4-4, Adv F!)."""
    h = hashlib.blake2b(digest_size=16)
    if scalars:
        h.update(b"S:")
        h.update(repr(scalars).encode("utf-8"))
        h.update(b";")
    max_elems = _WORK_MEM_BUDGET // 4

    def _hash_recursive(x: torch.Tensor) -> None:
        if x.numel() <= max_elems:
            arr = x.detach().contiguous().cpu()
            np_arr = arr.view(torch.int16).numpy() if arr.dtype == torch.bfloat16 else arr.numpy()
            h.update(memoryview(np_arr).cast("B"))
            return
        # Recursively split the largest dimension `> 1` so EVERY slice is strictly `<= 4 MiB` (fixes Adv F!)
        d_big = max(range(x.ndim), key=lambda i: x.size(i))
        n_big = x.size(d_big)
        if n_big <= 1:
            arr = x.detach().contiguous().cpu()
            np_arr = arr.view(torch.int16).numpy() if arr.dtype == torch.bfloat16 else arr.numpy()
            h.update(memoryview(np_arr).cast("B"))
            return
        stride_elems = max(1, x.numel() // n_big)
        step = max(1, max_elems // stride_elems)
        for s0 in range(0, n_big, step):
            _hash_recursive(x.narrow(d_big, s0, min(n_big - s0, step)))

    with torch.no_grad():
        for t in tensors:
            if t is None:
                h.update(b"N;")
                continue
            h.update(b"T:")
            h.update(str(tuple(t.shape)).encode("ascii"))
            h.update(str(t.dtype).encode("ascii"))
            h.update(b":")
            if t.numel() > 0:
                _hash_recursive(t)
            h.update(b";")
    return h.digest()


def _log_cosh_m1(d: torch.Tensor) -> torch.Tensor:
    """Overflow-free & cancellation-free `log(cosh(d) - 1)` for `d > 0` in FP64."""
    d_pos = d.clamp_min(1e-300)
    small = d_pos <= 50.0
    d_sm = torch.where(small, d_pos, torch.ones_like(d_pos))
    d_lg = torch.where(small, torch.full_like(d_pos, 50.0), d_pos)
    val_sm = _LN2 + 2.0 * torch.sinh(0.5 * d_sm).clamp_min(1e-300).log()
    val_lg = d_lg - _LN2 + 2.0 * torch.log1p(-torch.exp(-d_lg).clamp_max(1.0 - 1e-16))
    return torch.where(small, val_sm, val_lg)


def _canonical_tree_sum(val: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Deterministic binary-tree reduction along `dim`, bitwise invariant to trailing inactive lanes."""
    dim = dim % val.ndim
    n_len = val.size(dim)
    if n_len == 0:
        out_shape = list(val.shape)
        out_shape.pop(dim)
        return val.new_zeros(out_shape)
    cur = torch.where(mask, val, torch.zeros_like(val))
    cur_act = mask
    if dim != val.ndim - 1:
        cur = cur.movedim(dim, -1)
        cur_act = cur_act.movedim(dim, -1)
    while cur.size(-1) > 1:
        if cur.size(-1) % 2 == 1:
            cur = F.pad(cur, (0, 1), value=0.0)
            cur_act = F.pad(cur_act, (0, 1), value=False)
        v_l, v_r = cur.reshape(*cur.shape[:-1], -1, 2).unbind(-1)
        a_l, a_r = cur_act.reshape(*cur_act.shape[:-1], -1, 2).unbind(-1)
        cur = torch.where(a_l & a_r, v_l + v_r, torch.where(a_r, v_r, v_l))
        cur_act = a_l | a_r
    return cur.squeeze(-1)


def _canonical_tree_max(val: torch.Tensor, mask: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic binary-tree max along `dim`, bitwise invariant to trailing inactive lanes.

    Returns `(max_val, has_active)`; where `~has_active`, `max_val` is `0.0`.
    """
    dim = dim % val.ndim
    n_len = val.size(dim)
    if n_len == 0:
        out_shape = list(val.shape)
        out_shape.pop(dim)
        return val.new_zeros(out_shape), mask.new_zeros(out_shape, dtype=torch.bool)
    cur = torch.where(mask, val, torch.zeros_like(val))
    cur_act = mask
    if dim != val.ndim - 1:
        cur = cur.movedim(dim, -1)
        cur_act = cur_act.movedim(dim, -1)
    while cur.size(-1) > 1:
        if cur.size(-1) % 2 == 1:
            cur = F.pad(cur, (0, 1), value=0.0)
            cur_act = F.pad(cur_act, (0, 1), value=False)
        v_l, v_r = cur[..., 0::2], cur[..., 1::2]
        a_l, a_r = cur_act[..., 0::2], cur_act[..., 1::2]
        cur = torch.where(a_l & a_r, torch.maximum(v_l, v_r), torch.where(a_r, v_r, v_l))
        cur_act = a_l | a_r
    return cur.squeeze(-1), cur_act.squeeze(-1)


def _canonical_tree_logsumexp(val: torch.Tensor, mask: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic overflow-free binary-tree log-sum-exp along `dim`, padding-invariant."""
    dim = dim % val.ndim
    n_len = val.size(dim)
    if n_len == 0:
        out_shape = list(val.shape)
        out_shape.pop(dim)
        return val.new_zeros(out_shape), mask.new_zeros(out_shape, dtype=torch.bool)
    cur = torch.where(mask, val, torch.zeros_like(val))
    cur_act = mask
    if dim != val.ndim - 1:
        cur = cur.movedim(dim, -1)
        cur_act = cur_act.movedim(dim, -1)
    while cur.size(-1) > 1:
        if cur.size(-1) % 2 == 1:
            cur = F.pad(cur, (0, 1), value=0.0)
            cur_act = F.pad(cur_act, (0, 1), value=False)
        v_l, v_r = cur[..., 0::2], cur[..., 1::2]
        a_l, a_r = cur_act[..., 0::2], cur_act[..., 1::2]
        both = a_l & a_r
        hi = torch.maximum(v_l, v_r)
        lo = torch.minimum(v_l, v_r)
        diff = torch.where(both, lo - hi, torch.zeros_like(hi))
        merged = hi + torch.log1p(torch.exp(diff))
        cur = torch.where(both, merged, torch.where(a_r, v_r, v_l))
        cur_act = a_l | a_r
    return cur.squeeze(-1), cur_act.squeeze(-1)


class _ZeroGraphFn(torch.autograd.Function):
    """Graph-connected zero output with ZERO input value reads (immune to FP16 overflow/NaN & 0 slice_backward!)."""

    @staticmethod
    def forward(ctx, out_shape: tuple[int, ...], out_dtype: torch.dtype, out_device: torch.device, *inps: torch.Tensor):
        ctx.shapes = [(t.shape, t.dtype, t.device) for t in inps]
        return torch.zeros(out_shape, dtype=out_dtype, device=out_device)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grads = [
            torch.zeros(sh, dtype=dt, device=dv) if nd else None
            for (sh, dt, dv), nd in zip(ctx.shapes, ctx.needs_input_grad[3:])
        ]
        return (None, None, None, *grads)


def _attach_graph_zero_scalar(
    dtype: torch.dtype,
    device: torch.device,
    *tensors: Any,
) -> torch.Tensor | None:
    """Create a 0-D graph-connected `0.0` via `_ZeroGraphFn` (NEVER reads tensor values or slices!)."""
    if not torch.is_grad_enabled():
        return None
    req = [t for t in tensors if isinstance(t, torch.Tensor) and t.requires_grad and t.is_floating_point()]
    if not req:
        return None
    return _ZeroGraphFn.apply((), dtype, device, *req)


def _make_graph_zero(
    out_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *tensors: Any,
) -> torch.Tensor:
    """Create a zero tensor of `out_shape` connected to all `requires_grad` float inputs cleanly."""
    if not torch.is_grad_enabled():
        return torch.zeros(out_shape, dtype=dtype, device=device)
    req = [t for t in tensors if isinstance(t, torch.Tensor) and t.requires_grad and t.is_floating_point()]
    if not req:
        return torch.zeros(out_shape, dtype=dtype, device=device)
    return _ZeroGraphFn.apply(out_shape, dtype, device, *req)


class _CanonicalBroadcast2DFn(torch.autograd.Function):
    """Broadcast `x: [..., D]` to `[..., W, P, D]` with canonical binary-tree backward reduction (fixes R2-7(C)!).

    Forward is a zero-copy expanded view; backward reduces along `P` then `W` using `_canonical_tree_sum`
    with explicit active masks so `grad_x` is 100% bitwise invariant to trailing padding width `W`!
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, mask_inner: torch.Tensor, mask_outer: torch.Tensor):
        w, p = mask_inner.size(-2), mask_inner.size(-1)
        ctx.save_for_backward(mask_inner, mask_outer)
        return x.unsqueeze(-2).unsqueeze(-2).expand(*x.shape[:-1], w, p, x.size(-1))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mask_inner, mask_outer = ctx.saved_tensors
        g_in = _canonical_tree_sum(grad_out, mask_inner.unsqueeze(-1), dim=-2)
        g_x = _canonical_tree_sum(g_in, mask_outer.unsqueeze(-1), dim=-2)
        return g_x, None, None


class _CanonicalBroadcast1DFn(torch.autograd.Function):
    """Broadcast `x: [..., D]` to `[..., W, D]` with canonical binary-tree backward reduction along `W`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, mask_w: torch.Tensor):
        w = mask_w.size(-1)
        ctx.save_for_backward(mask_w)
        return x.unsqueeze(-2).expand(*x.shape[:-1], w, x.size(-1))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (mask_w,) = ctx.saved_tensors
        return _canonical_tree_sum(grad_out, mask_w.unsqueeze(-1), dim=-2), None


class _CanonicalScalarBroadcast2DFn(torch.autograd.Function):
    """Broadcast scalar-per-head `tau: [1, K, 1]` to `[B, K, qc, W, P]` with canonical backward sum."""

    @staticmethod
    def forward(ctx, tau: torch.Tensor, mask_inner: torch.Tensor, mask_outer: torch.Tensor):
        b, k_r, qc, w, p = mask_inner.shape
        ctx.save_for_backward(mask_inner, mask_outer)
        return tau.view(1, k_r, 1, 1, 1).expand(b, k_r, qc, w, p)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mask_inner, mask_outer = ctx.saved_tensors
        g_p = _canonical_tree_sum(grad_out, mask_inner, dim=-1)       # [B, K, qc, W]
        g_w = _canonical_tree_sum(g_p, mask_outer, dim=-1)            # [B, K, qc]
        g_tau = g_w.sum(dim=(0, 2)).view(1, mask_inner.size(1), 1)
        return g_tau, None, None


class _CanonicalScalarBroadcast1DFn(torch.autograd.Function):
    """Broadcast scalar-per-head `tau: [1, K, 1]` to `[B, K, qc, W]` with canonical backward sum."""

    @staticmethod
    def forward(ctx, tau: torch.Tensor, mask_w: torch.Tensor):
        b, k_r, qc, w = mask_w.shape
        ctx.save_for_backward(mask_w)
        return tau.view(1, k_r, 1, 1).expand(b, k_r, qc, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (mask_w,) = ctx.saved_tensors
        g_w = _canonical_tree_sum(grad_out, mask_w, dim=-1)           # [B, K, qc]
        return g_w.sum(dim=(0, 2)).view(1, mask_w.size(1), 1), None


def _deterministic_topk_mask(
    scores: torch.Tensor,   # [..., W] FP64
    ids: torch.Tensor,      # [..., W] int64 immutable unique candidate IDs
    active: torch.Tensor,   # [..., W] bool
    k_sel: int,
) -> torch.Tensor:
    """Deterministic lexicographic top-k selection by `(score DESC, node_id ASC)` (fixes R2-7(A)!).

    100% invariant to trailing inactive padding width `W` and candidate arrival order!
    """
    w = scores.size(-1)
    if k_sel <= 0 or w == 0 or not bool(active.any().item()):
        return torch.zeros_like(active)
    kk = min(int(k_sel), w)
    # Step 1: Canonical ascending order by immutable node ID (inactive trailing)
    id_key = torch.where(active, ids, torch.full_like(ids, _I64_MAX))
    id_ord = torch.argsort(id_key, dim=-1, stable=True)
    sc_by_id = scores.gather(-1, id_ord)
    act_by_id = active.gather(-1, id_ord)
    # Step 2: Stable descending sort by score -> ties break strictly by smaller immutable `node_id`!
    sc_clean = torch.where(act_by_id, sc_by_id, torch.full_like(sc_by_id, float("-inf")))
    sc_ord = torch.argsort(sc_clean, dim=-1, descending=True, stable=True)
    top_pos_in_id = sc_ord[..., :kk]
    top_orig_idx = id_ord.gather(-1, top_pos_in_id)
    top_valid = act_by_id.gather(-1, top_pos_in_id)
    out = torch.zeros_like(active)
    out.scatter_(-1, top_orig_idx, top_valid)
    return out


def _out_dtype_ulp(dtype: torch.dtype) -> float:
    if dtype == torch.float64:
        return _U64
    if dtype == torch.float32:
        return 2.0 ** -24
    if dtype == torch.float16:
        return 2.0 ** -11
    if dtype == torch.bfloat16:
        return 2.0 ** -8
    return float(torch.finfo(dtype).eps) * 0.5


def _out_dtype_subnormal(dtype: torch.dtype) -> float:
    if dtype == torch.float64:
        return _SUB64
    if dtype == torch.float32:
        return 2.0 ** -149
    if dtype == torch.float16:
        return 2.0 ** -24
    if dtype == torch.bfloat16:
        return 2.0 ** -133
    fi = torch.finfo(dtype)
    return float(fi.tiny) * float(fi.eps)


def _check_int_tensor(t: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype not in _INT_DTYPES:
        got = type(t).__name__ if not isinstance(t, torch.Tensor) else str(t.dtype)
        raise TypeError(f"{name} must be an integer tensor ({_INT_DTYPES}), got {got}")
    return t.to(torch.int64)


def _check_bool_tensor(t: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bool:
        got = type(t).__name__ if not isinstance(t, torch.Tensor) else str(t.dtype)
        raise TypeError(f"{name} must be a torch.bool tensor, got {got}")
    return t


def _canonicalize_head_param(
    val: torch.Tensor | float | int,
    k_r: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        if val.ndim == 0:
            t = val.to(device=device).expand(k_r)
        elif val.ndim == 1 and val.size(0) == k_r:
            t = val.to(device=device)
        else:
            raise ValueError(f"{name} must have shape [{k_r}] or scalar, got {tuple(val.shape)}")
        if not t.is_floating_point():
            t = t.to(torch.float64)
        return t
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return torch.full((k_r,), float(val), dtype=torch.float64, device=device)
    raise TypeError(f"{name} must be a float Tensor or scalar, got {type(val).__name__}")


def _validate_and_resolve(
    q: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    tau: torch.Tensor | float,
    u: torch.Tensor | float,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    valid: torch.Tensor | None,
    *,
    n_fine: int = 0,
    q_doc: torch.Tensor | None = None,
    q_ev: torch.Tensor | None = None,
    q_rail_pos: torch.Tensor | None = None,
    causal_rail_mode: str = "le",
    null_logit: torch.Tensor | float | None = None,
    m_bound: float | None = None,
    check_m_bound: bool = False,
) -> dict[str, Any]:
    """Validate all inputs with strict integral/bool metadata, finiteness, and zero-slack `m_bound`."""
    if q.ndim != 4 or k_mem.ndim != 4 or v_mem.ndim != 4:
        raise ValueError(f"Expected 4D [B, L, K, d] tensors, got q={tuple(q.shape)}, k={tuple(k_mem.shape)}, v={tuple(v_mem.shape)}")
    if not (q.is_floating_point() and k_mem.is_floating_point() and v_mem.is_floating_point()):
        raise TypeError("q, k_mem, v_mem must be floating-point tensors")
    b, q_len, k_r, d_m = q.shape
    bm, m_tot, km, dm = k_mem.shape
    if (bm, km, dm) != (b, k_r, d_m) or tuple(v_mem.shape) != (b, m_tot, k_r, d_m):
        raise ValueError(
            f"Incompatible tensor shapes: q={tuple(q.shape)}, k_mem={tuple(k_mem.shape)}, v_mem={tuple(v_mem.shape)}"
        )
    dev = q.device
    if k_mem.device != dev or v_mem.device != dev:
        raise ValueError(f"Device mismatch: q={dev}, k_mem={k_mem.device}, v_mem={v_mem.device}")
    n_fine_i = int(n_fine)
    if n_fine_i < 0 or n_fine_i > m_tot:
        raise ValueError(f"n_fine={n_fine_i} out of bounds [0, {m_tot}]")
    n_rail = m_tot - n_fine_i
    if causal_rail_mode not in ("permits", "le", "lt"):
        raise ValueError(f"causal_rail_mode must be 'permits', 'le', or 'lt'; got {causal_rail_mode!r}")

    doc_i = _check_int_tensor(doc_id, "doc_id")
    ev_i = _check_int_tensor(event_id, "event_id")
    if tuple(doc_i.shape) != (b, m_tot) or tuple(ev_i.shape) != (b, m_tot):
        raise ValueError(f"doc_id/event_id must have shape {(b, m_tot)}, got {tuple(doc_i.shape)}, {tuple(ev_i.shape)}")
    if doc_i.device != dev or ev_i.device != dev:
        raise ValueError("doc_id and event_id must be on the same device as q")
    if valid is None:
        mem_valid = torch.ones((b, m_tot), dtype=torch.bool, device=dev)
    else:
        mem_valid = _check_bool_tensor(valid, "valid")
        if tuple(mem_valid.shape) != (b, m_tot) or mem_valid.device != dev:
            raise ValueError(f"valid must have shape {(b, m_tot)} on {dev}, got {tuple(mem_valid.shape)} on {mem_valid.device}")

    tau_t = _canonicalize_head_param(tau, k_r, dev, "tau")
    if k_r > 0:
        tau_d = tau_t.detach().double()
        if not bool(torch.isfinite(tau_d).all().item()) or bool((tau_d < 0.0).any().item()):
            raise ValueError("tau must be finite and >= 0")

    null_t: torch.Tensor | None = None
    if null_logit is not None:
        null_t = _canonicalize_head_param(null_logit, k_r, dev, "null_logit")
        if k_r > 0 and not bool(torch.isfinite(null_t.detach().double()).all().item()):
            raise ValueError("null_logit must be finite")
        u_t = _canonicalize_head_param(u, k_r, dev, "u") if isinstance(u, torch.Tensor) else torch.ones((k_r,), dtype=torch.float64, device=dev)
    else:
        u_t = _canonicalize_head_param(u, k_r, dev, "u")
        if k_r > 0:
            u_d = u_t.detach().double()
            if not bool(torch.isfinite(u_d).all().item()) or bool((u_d <= 0.0).any().item()):
                raise ValueError("u must be finite and strictly > 0 when null_logit is None")

    # Resolve query metadata
    if q_doc is None:
        if q_len == n_rail:
            qd_i = doc_i[:, n_fine_i:]
        elif q_len == 0:
            qd_i = torch.zeros((b, 0), dtype=torch.int64, device=dev)
        else:
            raise ValueError(f"q_doc is required when Q={q_len} != n_rail={n_rail}")
    else:
        qd_i = _check_int_tensor(q_doc, "q_doc")
        if tuple(qd_i.shape) != (b, q_len) or qd_i.device != dev:
            raise ValueError(f"q_doc must have shape {(b, q_len)} on {dev}")

    if q_ev is None:
        if q_len == n_rail:
            qe_i = ev_i[:, n_fine_i:]
        elif q_len == 0:
            qe_i = torch.zeros((b, 0), dtype=torch.int64, device=dev)
        else:
            raise ValueError(f"q_ev is required when Q={q_len} != n_rail={n_rail}")
    else:
        qe_i = _check_int_tensor(q_ev, "q_ev")
        if tuple(qe_i.shape) != (b, q_len) or qe_i.device != dev:
            raise ValueError(f"q_ev must have shape {(b, q_len)} on {dev}")

    if q_rail_pos is None:
        if q_len == n_rail:
            qp_i = torch.arange(q_len, dtype=torch.int64, device=dev).unsqueeze(0).expand(b, q_len)
        elif causal_rail_mode == "permits" or n_rail == 0 or q_len == 0:
            qp_i = torch.full((b, q_len), max(0, n_rail), dtype=torch.int64, device=dev)
        else:
            raise ValueError(
                f"q_rail_pos is required for causal_rail_mode={causal_rail_mode!r} when Q={q_len} != n_rail={n_rail}"
            )
    else:
        qp_i = _check_int_tensor(q_rail_pos, "q_rail_pos")
        if qp_i.ndim == 1 and qp_i.size(0) == q_len:
            qp_i = qp_i.unsqueeze(0).expand(b, q_len)
        if tuple(qp_i.shape) != (b, q_len) or qp_i.device != dev:
            raise ValueError(f"q_rail_pos must have shape {(b, q_len)} or ({q_len},) on {dev}")

    # Strict finiteness checks on queries and VALID memory records (invalid records may hold NaN/Inf!)
    if q.numel() > 0 and not bool(torch.isfinite(q.detach()).all().item()):
        raise ValueError("q must be finite")
    has_any_valid = bool(mem_valid.any().item()) if mem_valid.numel() > 0 else False
    if has_any_valid and k_r > 0 and d_m > 0:
        mv_exp = mem_valid.unsqueeze(-1).unsqueeze(-1)
        if not bool(torch.where(mv_exp, torch.isfinite(k_mem.detach()), True).all().item()):
            raise ValueError("k_mem has non-finite values on valid memory entries")
        if not bool(torch.where(mv_exp, torch.isfinite(v_mem.detach()), True).all().item()):
            raise ValueError("v_mem has non-finite values on valid memory entries")

    # Strict ZERO-SLACK `m_bound` verification (fixes B6(C))
    m_bound_f: float | None = None
    if m_bound is not None:
        m_bound_f = float(m_bound)
        if not math.isfinite(m_bound_f) or m_bound_f < 0.0:
            raise ValueError(f"m_bound must be finite and >= 0, got {m_bound}")
        if check_m_bound and has_any_valid and k_r > 0 and d_m > 0:
            with torch.no_grad():
                v_clean = torch.where(mem_valid.unsqueeze(-1).unsqueeze(-1), v_mem.detach().double(), 0.0)
                v_n = _safe_l2_norm(v_clean, dim=-1, keepdim=False, upper=True)
                max_v_raw = float(v_n.max().item())
                # Outward-rounded upper bound on true ||v||_2 (zero slack!)
                max_v_hi = max_v_raw * (1.0 + (d_m + 4.0) * _U64) if max_v_raw > 0.0 else 0.0
                if max_v_raw > 0.0 and max_v_hi == max_v_raw:
                    max_v_hi = math.nextafter(max_v_raw, math.inf)
                if max_v_hi > m_bound_f:
                    raise ValueError(
                        f"m_bound={m_bound_f:.6e} is strictly violated by valid payload norm upper bound "
                        f"{max_v_hi:.6e} (raw max ||v||_2 = {max_v_raw:.6e})"
                    )

    # Privately owned immutable metadata snapshots (prevents caller post-forward mutation -> fixes R2-2!)
    return {
        "b": b, "q_len": q_len, "k_r": k_r, "d_m": d_m,
        "m_tot": m_tot, "n_fine": n_fine_i, "n_rail": n_rail,
        "doc_id": doc_i.detach().clone(),
        "event_id": ev_i.detach().clone(),
        "mem_valid": mem_valid.detach().clone(),
        "has_any_valid": has_any_valid,
        "q_doc": qd_i.detach().clone(),
        "q_ev": qe_i.detach().clone(),
        "q_rail_pos": qp_i.detach().clone(),
        "tau_t": tau_t, "u_t": u_t, "null_t": null_t,
        "m_bound": m_bound_f,
    }


# ---------------- 1b. Exact Gap-Aware Differentiable Truncated SVD (Fixes B9) ----------------

class _GapAwareTruncatedSVDFn(torch.autograd.Function):
    """Exact differentiable rank-`r` (`r < d`) truncated SVD `(B = C A, A = V_r(C))` with pair-local gap guard.

    - Forward computes `A = V_r(C)` (`[..., d, r]`, orthonormal columns) and `B = C @ A` (`[..., d, r]`).
    - Backward implements the exact Daleckii-Krein / Papadopoulo-Lourakis differential of `V_r(C)`
      plus the direct `B = C @ A` derivative, using a **pair-local relative gap criterion**
      `|s_i - s_j| / max(s_i, s_j) > 1e-12` (fixes R2-8(A): handles distinct small SVs like
      `diag(1, 1e-7, 5e-8)` accurately!). Degenerate pairs with relative gap `<= 1e-12` use zero
      rotation surrogate cotangent (100% finite and NaN-free on `C = 0` and `C = I`).
    """

    @staticmethod
    def forward(ctx, c_mat: torch.Tensor, rank: int):
        d = c_mat.size(-1)
        r = min(int(rank), d)
        c_scale = c_mat.abs().amax(dim=(-2, -1), keepdim=True).detach()
        nonzero = c_scale > 0.0
        c_scale_safe = torch.where(nonzero, c_scale, torch.ones_like(c_scale))
        cs = torch.where(nonzero, c_mat / c_scale_safe, torch.zeros_like(c_mat))
        u_mat, s_vec, vh_mat = torch.linalg.svd(cs, full_matrices=False)
        v_mat = vh_mat.mT
        a_mat = torch.where(nonzero, v_mat[..., :, :r], torch.zeros_like(v_mat[..., :, :r]))
        b_mat = torch.matmul(c_mat, a_mat)
        ctx.save_for_backward(c_mat, u_mat, s_vec, v_mat, a_mat, c_scale_safe, nonzero)
        ctx.rank = r
        return b_mat, a_mat

    @staticmethod
    def backward(ctx, g_b: torch.Tensor | None, g_a: torch.Tensor | None):
        c_mat, u_mat, s_vec, v_mat, a_mat, c_scale_safe, nonzero = ctx.saved_tensors
        r = ctx.rank
        d = c_mat.size(-1)
        if g_b is None and g_a is None:
            return None, None
        g_b_e = torch.zeros_like(a_mat) if g_b is None else g_b
        g_a_e = torch.zeros_like(a_mat) if g_a is None else g_a

        # Direct path through B = C @ A
        dc_direct = torch.matmul(g_b_e, a_mat.mT)
        # Total cotangent on A = V_r(C)
        gv_r = g_a_e + torch.matmul(c_mat.mT, g_b_e)

        s1 = s_vec[..., :r]  # [..., r]
        v1 = v_mat[..., :, :r]  # [..., d, r]

        # Pair-local relative gap helper: computes `s_num / (s_q^2 - s_p^2)` without s^2 underflow!
        def _pair_local_ratio(s_num: torch.Tensor, s_q: torch.Tensor, s_p: torch.Tensor, extra_mask: torch.Tensor | None = None) -> torch.Tensor:
            s_max = torch.maximum(s_q, s_p)
            diff = s_q - s_p
            s_max_safe = torch.where(s_max > 0.0, s_max, torch.ones_like(s_max))
            rel_gap = diff.abs() / s_max_safe
            ok = (s_max > 0.0) & (rel_gap > 1e-12)
            if extra_mask is not None:
                ok = ok & extra_mask
            # s_num / ((s_q - s_p) * (s_q + s_p)) = (s_num / s_max) / (diff * ((s_q + s_p) / s_max))
            sum_scaled = (s_q + s_p) / s_max_safe
            denom_scaled = torch.where(ok, diff * sum_scaled, torch.ones_like(diff))
            return torch.where(ok, (s_num / s_max_safe) / denom_scaled, torch.zeros_like(diff))

        # (1, 1) within-subspace block: [..., r, r]
        g11 = torch.matmul(v1.mT, gv_r)
        skew11 = g11 - g11.mT
        eye_r = torch.eye(r, dtype=torch.bool, device=c_mat.device)
        s_q11 = s1.unsqueeze(-2)  # [..., 1, r]
        s_p11 = s1.unsqueeze(-1)  # [..., r, 1]
        dm11 = skew11 * _pair_local_ratio(s_p11, s_q11, s_p11, ~eye_r)

        # Assemble dL/dM [..., d, d]
        if r < d:
            s2 = s_vec[..., r:]  # [..., d-r]
            v2 = v_mat[..., :, r:]  # [..., d, d-r]
            g21 = torch.matmul(v2.mT, gv_r)  # [..., d-r, r]
            s_q21 = s1.unsqueeze(-2)  # [..., 1, r]
            s_p21 = s2.unsqueeze(-1)  # [..., d-r, 1]
            dm21 = g21 * _pair_local_ratio(s_p21, s_q21, s_p21)
            dm12 = (g21 * _pair_local_ratio(s_q21, s_q21, s_p21)).mT
            dm22 = torch.zeros((*c_mat.shape[:-2], d - r, d - r), dtype=c_mat.dtype, device=c_mat.device)
            top = torch.cat((dm11, dm12), dim=-1)
            bot = torch.cat((dm21, dm22), dim=-1)
            dm = torch.cat((top, bot), dim=-2)
        else:
            dm = dm11

        dc_sub = torch.matmul(torch.matmul(u_mat, dm), v_mat.mT) / c_scale_safe
        dc_sub = torch.where(nonzero, dc_sub, torch.zeros_like(dc_sub))
        return dc_direct + dc_sub, None


def _zero_svd_gram_schmidt_basis(
    x: torch.Tensor,   # [M, n_vec, d] FP64 detached
    r_eff: int,
    *,
    allow_zero: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-SVD pivoted modified Gram-Schmidt orthonormal basis `Q: [M, d, r_eff]` + `(rank_ok, rank_cnt)` (R4-6(B), R5-5, R6-1)."""
    m_cnt, n_vec, d_m = x.shape
    dev = x.device
    with torch.no_grad():
        orig_mx = x.abs().amax(dim=(-2, -1))  # [M]
        eps_t = float(torch.finfo(x.dtype).eps)
        pivot_tol = (16.0 * float(max(1, d_m)) * eps_t) * orig_mx.unsqueeze(-1)  # [M, 1] (R6-1!)
        res = x.clone()
        cols: list[torch.Tensor] = []
        z_col = torch.zeros((m_cnt, d_m), dtype=x.dtype, device=dev)
        alive = torch.ones((m_cnt, 1), dtype=torch.bool, device=dev)
        rank_cnt = torch.zeros((m_cnt,), dtype=torch.int64, device=dev)
        for _ in range(r_eff):
            norms = _safe_l2_norm(res, dim=-1, keepdim=False)  # [M, n_vec]
            piv = norms.argmax(dim=-1)  # [M]
            v_piv = res.gather(1, piv.view(m_cnt, 1, 1).expand(m_cnt, 1, d_m)).squeeze(1)  # [M, d]
            vn = _safe_l2_norm(v_piv, dim=-1, keepdim=True)  # [M, 1]
            nz = alive & (vn > pivot_tol) & torch.isfinite(vn)
            if not bool(nz.any().item()):
                while len(cols) < r_eff:
                    cols.append(z_col)
                break
            q_col = torch.where(nz, v_piv / torch.where(nz, vn, torch.ones_like(vn)), torch.zeros_like(v_piv))
            # Re-orthogonalize against previous columns for FP64 precision
            for prev in cols:
                q_col = q_col - (q_col * prev).sum(dim=-1, keepdim=True) * prev
            vn2 = _safe_l2_norm(q_col, dim=-1, keepdim=True)
            nz2 = nz & (vn2 > 1e-12) & torch.isfinite(vn2)
            alive = nz2
            q_col = torch.where(nz2, q_col / torch.where(nz2, vn2, torch.ones_like(vn2)), torch.zeros_like(q_col))
            cols.append(q_col)
            rank_cnt = rank_cnt + nz2.squeeze(-1).to(torch.int64)
            # Project out `q_col` from `res`
            proj = (res * q_col.unsqueeze(1)).sum(dim=-1, keepdim=True)
            res = res - proj * q_col.unsqueeze(1)
        q_basis = torch.stack(cols, dim=-1)  # [M, d, r_eff]
        rem_mx = res.abs().amax(dim=(-2, -1))
        rem_tol = max(1e-11, 32.0 * float(max(1, d_m)) * eps_t)
        pos_ok = (orig_mx > 0.0) & torch.isfinite(orig_mx) & (rem_mx <= rem_tol * orig_mx)
        rank_ok = ((orig_mx == 0.0) | pos_ok) if allow_zero else pos_ok
    return q_basis, rank_ok, rank_cnt


def _factorize_cov_diff(
    c_mat: torch.Tensor,
    low_rank: int | None,
    *,
    c_build_err: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    dk_hint: torch.Tensor | None = None,
    v_hint: torch.Tensor | None = None,
    dk_hint_ok: torch.Tensor | None = None,
    v_hint_ok: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
    """Differentiable covariance factorization `(B, A, eta, svd_calls)` with conservative FP64 `eta`.

    - When `low_rank is None` OR `low_rank >= d_mem`: bypasses SVD completely (exact identity map -> R2-8(B)).
    - When `1 <= low_rank < d_mem`:
      1. Handles zero-covariance rank-deficient families (`rank(DK) <= r` or `rank(V) <= r`) via zero-SVD
         pivoted Gram-Schmidt basis so `C @ Q_k` / `C^T @ Q_v` keeps exact differentiable gradients at `C=0` (R4-6(B)!).
      2. Index-selects ONLY active entries needing SVD (`active_mask`) so mixed batches NEVER execute wasted SVDs
         and `svd_calls == 2 * N_act` matches `TorchDispatchMode` exactly (fixes Adv D!).
    """
    d_m = c_mat.size(-1)
    lead = c_mat.shape[:-2]
    dev = c_mat.device
    base_err = torch.zeros(lead, dtype=torch.float64, device=dev) if c_build_err is None else c_build_err
    if low_rank is not None:
        r_i = int(low_rank)
        if r_i <= 0:
            raise ValueError(f"low_rank must be >= 1 or None, got {r_i}")
        if r_i >= d_m:
            eta = base_err if active_mask is None else torch.where(active_mask, base_err, torch.zeros_like(base_err))
            return c_mat, None, eta, 0
    else:
        eta = base_err if active_mask is None else torch.where(active_mask, base_err, torch.zeros_like(base_err))
        return c_mat, None, eta, 0

    r_eff = int(low_rank)
    act_m = torch.ones(lead, dtype=torch.bool, device=dev) if active_mask is None else active_mask
    if not bool(act_m.any().item()):
        z_f = torch.zeros((*lead, d_m, r_eff), dtype=torch.float64, device=dev)
        return z_f, z_f.clone(), torch.zeros(lead, dtype=torch.float64, device=dev), 0

    # Check zero-covariance rank-deficient pages (`C == 0` with `rank(DK) <= r_eff` or `rank(V) <= r_eff` -> R4-6(B)!)
    b_out = torch.zeros((*lead, d_m, r_eff), dtype=torch.float64, device=dev)
    a_out = torch.zeros((*lead, d_m, r_eff), dtype=torch.float64, device=dev)
    eta_out = torch.zeros(lead, dtype=torch.float64, device=dev)
    handled = torch.zeros(lead, dtype=torch.bool, device=dev)

    if dk_hint is not None or v_hint is not None:
        with torch.no_grad():
            c_mx_all = c_mat.detach().abs().amax(dim=(-2, -1))
            c_zero = act_m & (c_mx_all == 0.0)
            if dk_hint is not None and v_hint is not None:
                c_tol_j = (
                    64.0 * float(max(1, d_m)) * _U64
                    * dk_hint.detach().abs().amax(dim=(-2, -1))
                    * v_hint.detach().abs().amax(dim=(-2, -1))
                )
                c_zero_j = act_m & (c_mx_all <= c_tol_j)
            else:
                c_zero_j = c_zero
        if bool((c_zero | c_zero_j).any().item()):
            if dk_hint is not None and v_hint is not None:
                # Joint zero-SVD exact differential factorization at `C ~= 0` (fixes R6-1!):
                # Whenever `r_k + r_v <= r_eff`, placing `Q_v` in cols `[0, r_v)` and `Q_k.flip(-1)` in
                # disjoint cols `[r_eff - r_k, r_eff)` yields `B = Q_v + ((I - P_v) C Q_k).flip(-1)`,
                # `A = C^T Q_v + Q_k.flip(-1)` -> `B A^T = P_v C + (I - P_v) C P_k = C` AND `d(B A^T) = dC`!
                cz_both = c_zero_j
                if dk_hint_ok is not None:
                    cz_both = cz_both & dk_hint_ok
                if v_hint_ok is not None:
                    cz_both = cz_both & v_hint_ok
                if bool(cz_both.any().item()):
                    dk_sub = dk_hint[cz_both].detach()
                    v_sub = v_hint[cz_both].detach()
                    q_k, k_ok, r_k = _zero_svd_gram_schmidt_basis(dk_sub, r_eff, allow_zero=True)
                    q_v, v_ok, r_v = _zero_svd_gram_schmidt_basis(v_sub, r_eff, allow_zero=True)
                    joint_ok = k_ok & v_ok & ((r_k + r_v) <= r_eff)
                    if bool(joint_ok.any().item()):
                        c_j = c_mat[cz_both][joint_ok]
                        qk_j = q_k[joint_ok]
                        qv_j = q_v[joint_ok]
                        a1 = torch.matmul(c_j.mT, qv_j)
                        c_qk = torch.matmul(c_j, qk_j)
                        b2 = c_qk - torch.matmul(qv_j, torch.matmul(qv_j.mT, c_qk))
                        b_j = qv_j + b2.flip(-1)
                        a_j = a1 + qk_j.flip(-1)
                        j_full_mask = torch.zeros(lead, dtype=torch.bool, device=dev)
                        j_full_mask[cz_both] = joint_ok
                        m_dr = j_full_mask.unsqueeze(-1).unsqueeze(-1).expand(*lead, d_m, r_eff)
                        b_out = b_out.masked_scatter(m_dr, b_j)
                        a_out = a_out.masked_scatter(m_dr, a_j)
                        with torch.no_grad():
                            res_j = c_j.detach() - torch.matmul(b_j.detach(), a_j.detach().mT)
                            res_j_fr = _safe_l2_norm(res_j.flatten(-2), dim=-1, keepdim=False, upper=True)
                            bf_j = _safe_l2_norm(b_j.detach().flatten(-2), dim=-1, keepdim=False, upper=True)
                            af_j = _safe_l2_norm(a_j.detach().flatten(-2), dim=-1, keepdim=False, upper=True)
                            cf_j = _safe_l2_norm(c_j.detach().flatten(-2), dim=-1, keepdim=False, upper=True)
                            mm_j = (float(r_eff) + 4.0) * _U64 * bf_j * af_j + 8.0 * _U64 * cf_j
                            eta_j = base_err[j_full_mask] + torch.where(
                                c_mx_all[j_full_mask] > 0.0,
                                res_j_fr * (1.0 + 32.0 * _U64) + mm_j,
                                torch.zeros_like(res_j_fr),
                            )
                        eta_out = eta_out.masked_scatter(j_full_mask, eta_j)
                        handled = handled | j_full_mask
            elif dk_hint is not None:
                c_z_idx = c_zero if dk_hint_ok is None else (c_zero & dk_hint_ok)
                if bool(c_z_idx.any().item()):
                    dk_sub = dk_hint[c_z_idx].detach()
                    q_k, k_ok, _ = _zero_svd_gram_schmidt_basis(dk_sub, r_eff)
                    if bool(k_ok.any().item()):
                        c_sub_z = c_mat[c_z_idx][k_ok]
                        qk_ok = q_k[k_ok]
                        bk_ok = torch.matmul(c_sub_z, qk_ok)
                        k_full_mask = torch.zeros(lead, dtype=torch.bool, device=dev)
                        k_full_mask[c_z_idx] = k_ok
                        m_dr = k_full_mask.unsqueeze(-1).unsqueeze(-1).expand(*lead, d_m, r_eff)
                        b_out = b_out.masked_scatter(m_dr, bk_ok)
                        a_out = a_out.masked_scatter(m_dr, qk_ok)
                        eta_out = torch.where(k_full_mask, base_err, eta_out)
                        handled = handled | k_full_mask
            elif v_hint is not None:
                c_z_idx = c_zero if v_hint_ok is None else (c_zero & v_hint_ok)
                if bool(c_z_idx.any().item()):
                    v_sub = v_hint[c_z_idx].detach()
                    q_v, v_ok, _ = _zero_svd_gram_schmidt_basis(v_sub, r_eff)
                    if bool(v_ok.any().item()):
                        c_sub_v = c_mat[c_z_idx][v_ok]
                        qv_ok = q_v[v_ok]
                        av_ok = torch.matmul(c_sub_v.mT, qv_ok)
                        v_full_mask = torch.zeros(lead, dtype=torch.bool, device=dev)
                        v_full_mask[c_z_idx] = v_ok
                        m_dr = v_full_mask.unsqueeze(-1).unsqueeze(-1).expand(*lead, d_m, r_eff)
                        b_out = b_out.masked_scatter(m_dr, qv_ok)
                        a_out = a_out.masked_scatter(m_dr, av_ok)
                        eta_out = torch.where(v_full_mask, base_err, eta_out)
                        handled = handled | v_full_mask

    svd_m = act_m & (~handled)
    if not bool(svd_m.any().item()):
        return b_out, a_out, eta_out, 0

    all_svd = bool(svd_m.all().item())
    c_sel = c_mat if all_svd else c_mat[svd_m]
    base_sel = base_err if all_svd else base_err[svd_m]
    b_sel, a_sel = _GapAwareTruncatedSVDFn.apply(c_sel, r_eff)
    # Count BOTH `torch.linalg.svd` (forward) AND `torch.linalg.svdvals` (residual check) ONLY on `c_sel` (Adv D!)
    n_svds = 2 * int(c_sel[..., 0, 0].numel())

    with torch.no_grad():
        res = c_sel.detach() - torch.matmul(b_sel.detach(), a_sel.detach().mT)
        r_scale = res.abs().amax(dim=(-2, -1), keepdim=True)
        r_nz = r_scale > 0.0
        r_sc_safe = torch.where(r_nz, r_scale, torch.ones_like(r_scale))
        res_s = torch.where(r_nz, res / r_sc_safe, torch.zeros_like(res))
        sv = torch.linalg.svdvals(res_s)[..., 0] * r_sc_safe.squeeze(-1).squeeze(-1)
        sv = torch.where(r_nz.squeeze(-1).squeeze(-1), sv, torch.zeros_like(sv))
        b_frob = _safe_l2_norm(b_sel.detach().flatten(-2), dim=-1, keepdim=False)
        a_frob = _safe_l2_norm(a_sel.detach().flatten(-2), dim=-1, keepdim=False)
        c_frob = _safe_l2_norm(c_sel.detach().flatten(-2), dim=-1, keepdim=False)
        mm_err = (float(r_eff) + 4.0) * _U64 * b_frob * a_frob + 8.0 * _U64 * c_frob
        eta_sel = sv * (1.0 + 32.0 * _U64) + mm_err + base_sel

    if all_svd:
        return b_sel, a_sel, eta_sel, n_svds
    m_dr = svd_m.unsqueeze(-1).unsqueeze(-1).expand(*lead, d_m, r_eff)
    b_out = b_out.masked_scatter(m_dr, b_sel)
    a_out = a_out.masked_scatter(m_dr, a_sel)
    eta_out = eta_out.masked_scatter(svd_m, eta_sel)
    return b_out, a_out, eta_out, n_svds


# ---------------- 2. Strictly Causal & Doc/Event-Safe Page & Morton Quadtree Builders ----------------

@dataclasses.dataclass
class PageRecordBlock:
    """Contiguous padded record pages `[B, K, n_pages, p_sz, d]` + metadata `[B, n_pages, p_sz]`."""
    k_blk: torch.Tensor        # [B, K, P, p_sz, d] FP64
    v_blk: torch.Tensor        # [B, K, P, p_sz, d] FP64
    doc_blk: torch.Tensor      # [B, P, p_sz] int64
    ev_blk: torch.Tensor       # [B, P, p_sz] int64
    pos_blk: torch.Tensor      # [B, P, p_sz] int64 (rail index for rail, -1 for fine)
    is_rail_blk: torch.Tensor  # [B, P, p_sz] bool (True for rail, False for fine)
    val_blk: torch.Tensor      # [B, P, p_sz] bool
    page_size: int
    n_pages: int


@dataclasses.dataclass
class CausalPageTable:
    """Differentiable leaf page summaries + immutable sealed source/provenance snapshots (B5, R3-5, R4-4, R4-5, R4-9)."""
    # Page summary tensors [B, K, P_tot, ...]
    w: torch.Tensor            # [B, K, P_tot] FP64
    k_bar: torch.Tensor        # [B, K, P_tot, d] FP64
    v_sum: torch.Tensor        # [B, K, P_tot, d] FP64
    r_ball: torch.Tensor       # [B, K, P_tot] FP64 (outward-certified!)
    k_lo: torch.Tensor         # [B, K, P_tot, d] FP64
    k_hi: torch.Tensor         # [B, K, P_tot, d] FP64
    v_norm_max: torch.Tensor   # [B, K, P_tot] FP64 (per-page local M_v!)
    k_norm_max: torch.Tensor   # [B, K, P_tot] FP64 (per-page local ||k||_max!)
    cov_b: torch.Tensor | None  # [B, K, P_tot, d, r_or_d] FP64 (None when partitioned across >1 shards -> R4-9!)
    cov_a: torch.Tensor | None  # [B, K, P_tot, d, r] FP64 or None
    cov_eta: torch.Tensor | None  # [B, K, P_tot] FP64
    c_build_err: torch.Tensor | None  # [B, K, P_tot] FP64
    # Per-page metadata [B, P_tot]
    has_valid: torch.Tensor
    doc_uniform: torch.Tensor
    struct_uniform: torch.Tensor
    doc_min: torch.Tensor
    doc_max: torch.Tensor
    ev_min: torch.Tensor
    ev_max: torch.Tensor
    pos_min: torch.Tensor
    pos_max: torch.Tensor
    struct_pos_min: torch.Tensor
    struct_pos_max: torch.Tensor
    is_fine_page: torch.Tensor
    # Record blocks
    fine_block: PageRecordBlock | None
    rail_block: PageRecordBlock | None
    n_fine_pages: int
    n_rail_pages: int
    n_pages: int
    fine_page_size: int
    rail_page_size: int
    # Config & telemetry
    use_first_order: bool
    low_rank: int | None
    m_tot: int
    n_fine: int
    n_rail: int
    svd_calls: int
    # Immutable source-binding snapshots + trainable tensor identity/version + seal (B5, R2-1, R3-5, R3-6, R4-4, R4-5!)
    _snap_k_valid: torch.Tensor
    _snap_v_valid: torch.Tensor
    _snap_doc: torch.Tensor
    _snap_ev: torch.Tensor
    _snap_valid: torch.Tensor
    _src_k_ref: torch.Tensor
    _src_v_ref: torch.Tensor
    _src_k_ver: int | None
    _src_v_ver: int | None
    _src_k_req_grad: bool
    _src_v_req_grad: bool
    _built_grad_enabled: bool
    _meta_digest: bytes
    _src_k_is_leaf: bool = True
    _src_v_is_leaf: bool = True
    _src_k_grad_fn: Any = None
    _src_v_grad_fn: Any = None
    cov_b_shards: tuple[torch.Tensor, ...] | None = None
    cov_a_shards: tuple[torch.Tensor, ...] | None = None
    cov_b_grid: tuple[int, int, int, int, int, tuple[int, ...]] | None = None
    _diff_provenance: tuple[tuple[str, int, int | None, bool, bool, Any], ...] = ()
    _raw_cov_shards: tuple[torch.Tensor, ...] | None = None
    _k_span_q_shards: tuple[torch.Tensor, ...] | None = None
    _k_span_ok: torch.Tensor | None = None
    _v_span_q_shards: tuple[torch.Tensor, ...] | None = None
    _v_span_ok: torch.Tensor | None = None


@dataclasses.dataclass
class TreeLevel:
    """Single level `l` of the bottom-up `B`-ary causal summary tree."""
    n_nodes: int
    w: torch.Tensor
    k_bar: torch.Tensor
    v_sum: torch.Tensor
    r_ball: torch.Tensor
    k_lo: torch.Tensor
    k_hi: torch.Tensor
    v_norm_max: torch.Tensor
    k_norm_max: torch.Tensor
    cov_b: torch.Tensor | None
    cov_a: torch.Tensor | None
    cov_eta: torch.Tensor | None
    has_valid: torch.Tensor
    doc_uniform: torch.Tensor
    struct_uniform: torch.Tensor
    doc_min: torch.Tensor
    doc_max: torch.Tensor
    ev_min: torch.Tensor
    ev_max: torch.Tensor
    pos_min: torch.Tensor
    pos_max: torch.Tensor
    struct_pos_min: torch.Tensor
    struct_pos_max: torch.Tensor
    is_fine_node: torch.Tensor
    has_fine_node: torch.Tensor
    child_start: torch.Tensor
    child_count: torch.Tensor
    cov_b_shards: tuple[torch.Tensor, ...] | None = None
    cov_a_shards: tuple[torch.Tensor, ...] | None = None
    cov_b_grid: tuple[int, int, int, int, int, tuple[int, ...]] | None = None


@dataclasses.dataclass
class CausalSummaryTree:
    """Bottom-up `B`-ary causal summary tree satisfying Lean `hierarchical_partition_conservation`."""
    pages: CausalPageTable
    levels: list[TreeLevel]
    branch_factor: int
    depth: int
    svd_calls: int
    _built_grad_enabled: bool
    _tree_digest: bytes
    _orig_pages_ref: CausalPageTable | None = None
    _orig_branch_factor: int = 0
    _orig_depth: int = 0
    _diff_provenance: tuple[tuple[str, int, int | None, bool, bool, Any], ...] = ()


def _compute_temporal_cov_grid(
    b: int,
    k_r: int,
    n_p: int,
    d_m: int,
    *,
    per_p_unit: int | None = None,
) -> tuple[int, int, int, tuple[int, ...], tuple[int, int, int, int, int, tuple[int, ...]]]:
    """Compute `(shard_p, b_step, k_step, p_offs, grid)` keeping EVERY temporal cov shard `<= 4 MiB` (R6-5(A/B)!).

    `(b_step, k_step)` depends ONLY on `(b, k_r, d_m)` so fine/rail segments and all tree levels share identical `(b, k)` tiling.
    `grid = (n_pt, n_bt, n_kt, b_step, k_step, p_offs)` with canonical shard index `(pt * n_bt + bt) * n_kt + kt`.
    """
    budget = _WORK_MEM_BUDGET // 4  # 524,288 float64 elems = 4.0 MiB
    dd = max(1, d_m * d_m)
    if b * k_r * dd <= budget:
        b_step = max(1, b)
        k_step = max(1, k_r)
    else:
        k_step = min(max(1, k_r), max(1, budget // dd))
        b_step = min(max(1, b), max(1, budget // max(1, k_step * dd)))
    unit = dd if per_p_unit is None else max(dd, int(per_p_unit))
    shard_p = max(1, budget // max(1, b_step * k_step * unit))
    if n_p <= 0:
        p_offs: tuple[int, ...] = (0,)
    else:
        p_offs = tuple(list(range(0, n_p, shard_p)) + [n_p])
    n_pt = max(0, len(p_offs) - 1)
    n_bt = (b + b_step - 1) // b_step
    n_kt = (k_r + k_step - 1) // k_step
    return shard_p, b_step, k_step, p_offs, (n_pt, n_bt, n_kt, b_step, k_step, p_offs)


class _SplitDim2NoSliceBwdFn(torch.autograd.Function):
    """Split `x` along `dim=2` into shards with ONE pre-allocated backward buffer (0 `slice_backward` -> fixes R4-8!)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lengths: tuple[int, ...]):
        ctx.lengths = lengths
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        outs = []
        off = 0
        for ln in lengths:
            outs.append(x.narrow(2, off, ln).clone())
            off += ln
        return tuple(outs)

    @staticmethod
    def backward(ctx, *g_outs):
        gx = torch.zeros(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device)
        off = 0
        for ln, g in zip(ctx.lengths, g_outs):
            if g is not None:
                gx.narrow(2, off, ln).copy_(g)
            off += ln
        return gx, None


class _SplitGrid3DNoSliceBwdFn(torch.autograd.Function):
    """Split `[B, K, P, ...]` along `(p_offs, b_step, k_step)` with ONE backward buffer (0 `slice_backward`, R6-5(A)!)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, p_offs: tuple[int, ...], b_step: int, k_step: int):
        b, k_r = x.size(0), x.size(1)
        ctx.p_offs = p_offs
        ctx.b_step = b_step
        ctx.k_step = k_step
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        outs = []
        for pt in range(len(p_offs) - 1):
            p0, p1 = p_offs[pt], p_offs[pt + 1]
            for b0 in range(0, b, b_step):
                b1 = min(b, b0 + b_step)
                for k0 in range(0, k_r, k_step):
                    k1 = min(k_r, k0 + k_step)
                    outs.append(x[b0:b1, k0:k1, p0:p1].clone())
        return tuple(outs)

    @staticmethod
    def backward(ctx, *g_outs):
        b, k_r = ctx.x_shape[0], ctx.x_shape[1]
        p_offs, b_step, k_step = ctx.p_offs, ctx.b_step, ctx.k_step
        gx = torch.zeros(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device)
        idx = 0
        for pt in range(len(p_offs) - 1):
            p0, p1 = p_offs[pt], p_offs[pt + 1]
            for b0 in range(0, b, b_step):
                b1 = min(b, b0 + b_step)
                for k0 in range(0, k_r, k_step):
                    k1 = min(k_r, k0 + k_step)
                    g = g_outs[idx]
                    if g is not None:
                        gx[b0:b1, k0:k1, p0:p1].copy_(g)
                    idx += 1
        return gx, None, None, None


class _BlockPageCovShardedFn(torch.autograd.Function):
    """Zero-`slice_backward`, `<= 4 MiB` 3D `(p, b, k)`-tiled streaming binary-tree page cov `C_p = V_p^T DK_p` (R4-8, R4-9, R6-5(A)!)."""

    @staticmethod
    def forward(
        ctx,
        v_u: torch.Tensor,
        dk: torch.Tensor,
        act_cov: torch.Tensor,
        p_offs: tuple[int, ...],
        b_step: int,
        k_step: int,
    ):
        b, k_r, n_pages, p_sz, d_m = v_u.shape
        micro_c = 32
        shards: list[torch.Tensor] = []
        with torch.no_grad():
            for pt in range(len(p_offs) - 1):
                p0, p1 = p_offs[pt], p_offs[pt + 1]
                for b0 in range(0, b, b_step):
                    b1 = min(b, b0 + b_step)
                    for k0 in range(0, k_r, k_step):
                        k1 = min(k_r, k0 + k_step)
                        vp = v_u[b0:b1, k0:k1, p0:p1]
                        dkp = dk[b0:b1, k0:k1, p0:p1]
                        if p_sz <= micro_c:
                            acc = torch.matmul(vp.mT, dkp)
                        else:
                            stack: list[torch.Tensor | None] = []
                            for t0 in range(0, p_sz, micro_c):
                                t1 = min(p_sz, t0 + micro_c)
                                cur = torch.matmul(vp[:, :, :, t0:t1].mT, dkp[:, :, :, t0:t1])
                                lvl = 0
                                while lvl < len(stack) and stack[lvl] is not None:
                                    cur = stack[lvl] + cur
                                    stack[lvl] = None
                                    lvl += 1
                                if lvl == len(stack):
                                    stack.append(cur)
                                else:
                                    stack[lvl] = cur
                            acc_opt: torch.Tensor | None = None
                            for item in stack:
                                if item is not None:
                                    acc_opt = item if acc_opt is None else (acc_opt + item)
                            assert acc_opt is not None
                            acc = acc_opt
                        acc = torch.where(act_cov[b0:b1, k0:k1, p0:p1, None, None], acc, torch.zeros_like(acc))
                        shards.append(acc)
        ctx.save_for_backward(v_u, dk, act_cov)
        ctx.p_offs = p_offs
        ctx.b_step = b_step
        ctx.k_step = k_step
        ctx.micro_c = micro_c
        return tuple(shards)

    @staticmethod
    def backward(ctx, *g_shards):
        v_u, dk, act_cov = ctx.saved_tensors
        p_offs, b_step, k_step, micro_c = ctx.p_offs, ctx.b_step, ctx.k_step, ctx.micro_c
        b, k_r, _, p_sz, _ = v_u.shape
        grad_v = torch.zeros_like(v_u) if ctx.needs_input_grad[0] else None
        grad_dk = torch.zeros_like(dk) if ctx.needs_input_grad[1] else None
        with torch.no_grad():
            sh_i = 0
            for pt in range(len(p_offs) - 1):
                p0, p1 = p_offs[pt], p_offs[pt + 1]
                for b0 in range(0, b, b_step):
                    b1 = min(b, b0 + b_step)
                    for k0 in range(0, k_r, k_step):
                        k1 = min(k_r, k0 + k_step)
                        g_sh = g_shards[sh_i]
                        sh_i += 1
                        if g_sh is None:
                            continue
                        g_m = torch.where(act_cov[b0:b1, k0:k1, p0:p1, None, None], g_sh, torch.zeros_like(g_sh))
                        for t0 in range(0, p_sz, micro_c):
                            t1 = min(p_sz, t0 + micro_c)
                            if grad_v is not None:
                                grad_v[b0:b1, k0:k1, p0:p1, t0:t1].copy_(torch.matmul(dk[b0:b1, k0:k1, p0:p1, t0:t1], g_m.mT))
                            if grad_dk is not None:
                                grad_dk[b0:b1, k0:k1, p0:p1, t0:t1].copy_(torch.matmul(v_u[b0:b1, k0:k1, p0:p1, t0:t1], g_m))
        return grad_v, grad_dk, None, None, None, None


class _TreeMergeCovShardedFn(torch.autograd.Function):
    """Zero-`slice_backward`, `<= 4 MiB` 3D `(p, b, k)`-tiled parent cov merge `C_par = sum C_ch + V_ch^T dK` (R4-8, R4-9, R6-5(A)!)."""

    @staticmethod
    def forward(
        ctx,
        vs_act: torch.Tensor,    # [B, K, n_par, bf, d]
        dk_par: torch.Tensor,    # [B, K, n_par, bf, d]
        ch_act: torch.Tensor,    # [B, 1, n_par, bf] bool
        act_cov_p: torch.Tensor, # [B, K, n_par] bool
        bf: int,
        n_ch: int,
        ch_grid: tuple[int, int, int, int, int, tuple[int, ...]],
        par_grid: tuple[int, int, int, int, int, tuple[int, ...]],
        *ch_cov_shards: torch.Tensor,
    ):
        b, k_r, n_par, _, d_m = vs_act.shape
        dev = vs_act.device
        ch_n_pt, n_bt, n_kt, b_step, k_step, ch_p_offs = ch_grid
        par_n_pt, _, _, _, _, par_p_offs = par_grid
        ch_act_flat = ch_act.reshape(b, 1, n_par * bf)

        par_shards: list[torch.Tensor | None] = [None] * (par_n_pt * n_bt * n_kt)
        with torch.no_grad():
            for bt in range(n_bt):
                b0 = bt * b_step
                b1 = min(b, b0 + b_step)
                for kt in range(n_kt):
                    k0 = kt * k_step
                    k1 = min(k_r, k0 + k_step)
                    ov_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, (b1 - b0) * (k1 - k0) * d_m * d_m))
                    ci_cur = 0
                    for par_pt in range(par_n_pt):
                        p0, p1 = par_p_offs[par_pt], par_p_offs[par_pt + 1]
                        acc = torch.matmul(vs_act[b0:b1, k0:k1, p0:p1].mT, dk_par[b0:b1, k0:k1, p0:p1])
                        c0 = p0 * bf
                        c1 = min(n_ch, p1 * bf)
                        while ci_cur < ch_n_pt and ch_p_offs[ci_cur + 1] <= c0:
                            ci_cur += 1
                        ci = ci_cur
                        while ci < ch_n_pt and ch_p_offs[ci] < c1:
                            sh_t = ch_cov_shards[(ci * n_bt + bt) * n_kt + kt]
                            sc0, sc1 = ch_p_offs[ci], ch_p_offs[ci + 1]
                            ov0 = max(c0, sc0)
                            ov1 = min(c1, sc1)
                            if ov0 < ov1:
                                for s0 in range(ov0, ov1, ov_step):
                                    s1 = min(ov1, s0 + ov_step)
                                    c_idx = torch.arange(s0, s1, dtype=torch.int64, device=dev)
                                    p_loc = (c_idx // bf) - p0
                                    m_ov = ch_act_flat[b0:b1, :, s0:s1]
                                    sh_sl = torch.where(
                                        m_ov[..., None, None],
                                        sh_t[:, :, s0 - sc0:s1 - sc0],
                                        torch.zeros((1,), dtype=torch.float64, device=dev),
                                    )
                                    acc.index_add_(2, p_loc, sh_sl)
                            ci += 1
                        acc = torch.where(act_cov_p[b0:b1, k0:k1, p0:p1, None, None], acc, torch.zeros_like(acc))
                        par_shards[(par_pt * n_bt + bt) * n_kt + kt] = acc

        ctx.save_for_backward(vs_act, dk_par, ch_act, act_cov_p)
        ctx.bf = bf
        ctx.n_ch = n_ch
        ctx.ch_grid = ch_grid
        ctx.par_grid = par_grid
        return tuple(par_shards)

    @staticmethod
    def backward(ctx, *g_par_shards):
        vs_act, dk_par, ch_act, act_cov_p = ctx.saved_tensors
        b, k_r, n_par, bf, d_m = vs_act.shape
        dev = vs_act.device
        n_ch = ctx.n_ch
        ch_n_pt, n_bt, n_kt, b_step, k_step, ch_p_offs = ctx.ch_grid
        par_n_pt, _, _, _, _, par_p_offs = ctx.par_grid
        ch_act_flat = ch_act.reshape(b, 1, n_par * bf)

        grad_vs = torch.zeros_like(vs_act) if ctx.needs_input_grad[0] else None
        grad_dk = torch.zeros_like(dk_par) if ctx.needs_input_grad[1] else None
        grad_ch: list[torch.Tensor | None] = [None] * (ch_n_pt * n_bt * n_kt)
        for ci in range(ch_n_pt):
            ln_c = ch_p_offs[ci + 1] - ch_p_offs[ci]
            for bt in range(n_bt):
                b0 = bt * b_step
                b1 = min(b, b0 + b_step)
                for kt in range(n_kt):
                    k0 = kt * k_step
                    k1 = min(k_r, k0 + k_step)
                    si_ch = (ci * n_bt + bt) * n_kt + kt
                    if ctx.needs_input_grad[8 + si_ch]:
                        grad_ch[si_ch] = torch.zeros((b1 - b0, k1 - k0, ln_c, d_m, d_m), dtype=torch.float64, device=dev)

        with torch.no_grad():
            for bt in range(n_bt):
                b0 = bt * b_step
                b1 = min(b, b0 + b_step)
                for kt in range(n_kt):
                    k0 = kt * k_step
                    k1 = min(k_r, k0 + k_step)
                    ov_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, (b1 - b0) * (k1 - k0) * d_m * d_m))
                    ci_cur = 0
                    for par_pt in range(par_n_pt):
                        g_sh = g_par_shards[(par_pt * n_bt + bt) * n_kt + kt]
                        if g_sh is None:
                            continue
                        p0, p1 = par_p_offs[par_pt], par_p_offs[par_pt + 1]
                        g_m = torch.where(act_cov_p[b0:b1, k0:k1, p0:p1, None, None], g_sh, torch.zeros_like(g_sh))
                        if grad_vs is not None:
                            grad_vs[b0:b1, k0:k1, p0:p1].copy_(torch.matmul(dk_par[b0:b1, k0:k1, p0:p1], g_m.mT))
                        if grad_dk is not None:
                            grad_dk[b0:b1, k0:k1, p0:p1].copy_(torch.matmul(vs_act[b0:b1, k0:k1, p0:p1], g_m))
                        c0 = p0 * bf
                        c1 = min(n_ch, p1 * bf)
                        while ci_cur < ch_n_pt and ch_p_offs[ci_cur + 1] <= c0:
                            ci_cur += 1
                        ci = ci_cur
                        while ci < ch_n_pt and ch_p_offs[ci] < c1:
                            g_ch_buf = grad_ch[(ci * n_bt + bt) * n_kt + kt]
                            if g_ch_buf is not None:
                                sc0, sc1 = ch_p_offs[ci], ch_p_offs[ci + 1]
                                ov0 = max(c0, sc0)
                                ov1 = min(c1, sc1)
                                if ov0 < ov1:
                                    for s0 in range(ov0, ov1, ov_step):
                                        s1 = min(ov1, s0 + ov_step)
                                        c_idx = torch.arange(s0, s1, dtype=torch.int64, device=dev)
                                        p_loc = (c_idx // bf) - p0
                                        m_ov = ch_act_flat[b0:b1, :, s0:s1]
                                        g_sel = g_m.index_select(2, p_loc)
                                        g_ch_buf[:, :, s0 - sc0:s1 - sc0].copy_(
                                            torch.where(m_ov[..., None, None], g_sel, torch.zeros_like(g_sel))
                                        )
                            ci += 1

        return (grad_vs, grad_dk, None, None, None, None, None, None, *grad_ch)


def _exact_tree_merge_low_rank_factors(
    w_g: torch.Tensor,         # [B, K, n_par, bf]
    vs_act: torch.Tensor,      # [B, K, n_par, bf, d]
    dk_par: torch.Tensor,      # [B, K, n_par, bf, d]
    ch_act: torch.Tensor,      # [B, 1, n_par, bf] bool
    ch_b: torch.Tensor,        # [B, K, n_par, bf, d, r_eff]
    ch_a: torch.Tensor,        # [B, K, n_par, bf, d, r_eff]
    r_eff: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-SVD parent factors `[B, K, n_par, d, r_eff]` when `W_par <= r_eff + 1` (fixes R4-6(A)!).

    Combines each active child's `w_c - 1` exact columns with `m - 1` parallel-axis shift columns
    `(V_i - (W_i / W_{m-1}) V_{m-1}) dk_i^T` -> `(sum(w_c - 1)) + (m - 1) = W_par - 1 <= r_eff` exact columns!
    """
    b, k_r, n_par, bf, d_m = vs_act.shape
    dev = vs_act.device
    perm = torch.argsort((~ch_act).to(torch.int8), dim=-1, stable=True)  # [B, 1, n_par, bf]
    perm_bk = perm.expand(b, k_r, n_par, bf)
    perm_d = perm_bk.unsqueeze(-1).expand(b, k_r, n_par, bf, d_m)
    perm_dr = perm_d.unsqueeze(-1).expand(b, k_r, n_par, bf, d_m, r_eff)

    w_s = w_g.gather(3, perm_bk)
    v_s = vs_act.gather(3, perm_d)
    dk_s = dk_par.gather(3, perm_d)
    cb_s = ch_b.gather(3, perm_dr)  # [B, K, n_par, bf, d, r_eff]
    ca_s = ch_a.gather(3, perm_dr)

    m_cnt = ch_act.to(torch.int64).sum(dim=-1)  # [B, 1, n_par]
    last_i = (m_cnt - 1).clamp(0, max(0, bf - 1)).expand(b, k_r, n_par)
    w_last = w_s.gather(3, last_i.unsqueeze(-1)).clamp_min(1.0)  # [B, K, n_par, 1]
    v_last = v_s.gather(3, last_i.unsqueeze(-1).unsqueeze(-1).expand(b, k_r, n_par, 1, d_m))

    # Build `m - 1` shift columns (split instead of slice -> 0 `slice_backward`, fixes Adv B!)
    k_sh = max(0, bf - 1)
    sh_idx = torch.arange(k_sh, dtype=torch.int64, device=dev).view(1, 1, 1, k_sh)
    sh_ok = sh_idx < (m_cnt - 1).unsqueeze(-1)  # [B, 1, n_par, k_sh]
    if k_sh < bf:
        w_sh = torch.split(w_s, [k_sh, bf - k_sh], dim=3)[0]
        v_sh = torch.split(v_s, [k_sh, bf - k_sh], dim=3)[0]
        dk_sh = torch.split(dk_s, [k_sh, bf - k_sh], dim=3)[0]
    else:
        w_sh, v_sh, dk_sh = w_s, v_s, dk_s
    w_ratio = (w_sh / w_last).unsqueeze(-1)
    b_sh = torch.where(sh_ok.unsqueeze(-1), v_sh - w_ratio * v_last, torch.zeros_like(v_sh))
    a_sh = torch.where(sh_ok.unsqueeze(-1), dk_sh, torch.zeros_like(dk_sh))

    # Flatten child internal columns `[B, K, n_par, bf * r_eff, d]` + shift columns `[B, K, n_par, k_sh, d]`
    w_ch_i = w_s.detach().to(torch.int64)  # [B, K, n_par, bf]
    r_grid = torch.arange(r_eff, dtype=torch.int64, device=dev).view(1, 1, 1, 1, r_eff)
    ch_col_ok = ch_act.gather(3, perm).unsqueeze(-1) & (r_grid < (w_ch_i - 1).clamp_min(0).unsqueeze(-1))  # [B, K, n_par, bf, r_eff]
    b_ch_flat = cb_s.transpose(-2, -1).reshape(b, k_r, n_par, bf * r_eff, d_m)
    a_ch_flat = ca_s.transpose(-2, -1).reshape(b, k_r, n_par, bf * r_eff, d_m)
    ch_ok_flat = ch_col_ok.reshape(b, k_r, n_par, bf * r_eff)

    b_all = torch.cat((b_ch_flat, b_sh), dim=-2)  # [B, K, n_par, bf*r_eff + k_sh, d]
    a_all = torch.cat((a_ch_flat, a_sh), dim=-2)
    ok_all = torch.cat((ch_ok_flat, sh_ok.expand(b, k_r, n_par, k_sh)), dim=-1)

    # Compact active columns into the first `r_eff` slots!
    c_perm = torch.argsort((~ok_all).to(torch.int8), dim=-1, stable=True)[..., :r_eff]
    c_ok = ok_all.gather(-1, c_perm)
    c_perm_d = c_perm.unsqueeze(-1).expand(b, k_r, n_par, r_eff, d_m)
    b_sel = torch.where(c_ok.unsqueeze(-1), b_all.gather(-2, c_perm_d), torch.zeros((1,), dtype=torch.float64, device=dev))
    a_sel = torch.where(c_ok.unsqueeze(-1), a_all.gather(-2, c_perm_d), torch.zeros((1,), dtype=torch.float64, device=dev))
    return b_sel.transpose(-2, -1), a_sel.transpose(-2, -1)


def _morton_2d_index(ty: int, tx: int) -> int:
    """Interleave bits of `(ty, tx)` for exact 2D Z-order / Morton spatial quadtree indexing."""
    m = 0
    bit = 0
    y, x = ty, tx
    while y > 0 or x > 0:
        m |= ((x & 1) << (2 * bit)) | ((y & 1) << (2 * bit + 1))
        x >>= 1
        y >>= 1
        bit += 1
    return m


def _spatial_tile_perm_2d(n_fine: int, tile_size: int, device: torch.device) -> torch.Tensor | None:
    """Order `n_fine` patches into `tile_size x tile_size` spatial tiles in 2D Morton Z-order (A4/A5).

    Guarantees an exact hierarchical 2D spatial quadtree across ALL levels whenever `n_fine == side^2`,
    `side % tile_size == 0`, and `n_ty = side // tile_size` is a power of 2 (including `tile_size = 1`!).
    Even non-power-of-2 grids receive 1st-level `2 x 2` spatial grouping; odd or non-square grids fall
    back to row-major tile order.
    """
    if n_fine <= 0 or tile_size < 1:
        return None
    side = int(math.isqrt(n_fine))
    if side * side != n_fine or (side % tile_size) != 0:
        return None
    n_ty = side // tile_size
    if n_ty <= 1 and tile_size == 1:
        return None
    tile_coords = [(ty, tx) for ty in range(n_ty) for tx in range(n_ty)]
    if n_ty >= 2 and (n_ty & (n_ty - 1)) == 0:
        tile_coords.sort(key=lambda yx: _morton_2d_index(yx[0], yx[1]))
    elif n_ty >= 2 and (n_ty % 2 == 0):
        tile_coords.sort(key=lambda yx: (yx[0] // 2, yx[1] // 2, yx[0] % 2, yx[1] % 2))
    perm_list: list[int] = []
    for ty, tx in tile_coords:
        y0 = ty * tile_size
        x0 = tx * tile_size
        for dy in range(tile_size):
            row_base = (y0 + dy) * side + x0
            for dx in range(tile_size):
                perm_list.append(row_base + dx)
    return torch.tensor(perm_list, dtype=torch.int64, device=device)


def _check_summary_overflow_safe(
    w_cnt: torch.Tensor,
    v_norm_max: torch.Tensor,
    k_norm_max: torch.Tensor,
    r_ball: torch.Tensor,
    use_first_order: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check in log-space whether `v_sum` and `cov_c` stay strictly inside safe FP64 range (fixes R2-9, R3-2, R3-3!).

    Aligns `cov_safe` strictly inside `_pa_combine`'s `pa_ok` envelope (`kn < 2e307`, `W*vn < e^680`,
    `W*vn*(kn+r) < e^680`) so NO parallel-axis combine can EVER skip a shift on a `cov_safe` summary!
    """
    with torch.no_grad():
        lw = w_cnt.detach().clamp_min(1.0).log()
        lvn = torch.where(v_norm_max > 0.0, v_norm_max.clamp_min(_SUB64).log(), torch.full_like(v_norm_max, -1000.0))
        vsum_safe = (
            torch.isfinite(v_norm_max)
            & torch.isfinite(k_norm_max)
            & (v_norm_max < 1e306)
            & ((lw + lvn) < 705.0)
        )
        if use_first_order:
            kr = k_norm_max + r_ball
            lkr = torch.where(kr > 0.0, kr.clamp_min(_SUB64).log(), torch.full_like(kr, -1000.0))
            cov_safe = (
                vsum_safe
                & (k_norm_max < 2e307)
                & (r_ball < 2e307)
                & torch.isfinite(kr)
                & ((lw + lvn) < 680.0)
                & ((lw + lvn + lkr) < 680.0)
            )
        else:
            cov_safe = vsum_safe
    return vsum_safe, cov_safe


def _auto_fine_tile_size(n_fine: int, tile_size: int | None) -> int:
    """Resolve `tile_size`; when `None` in 1-level mode, scale `t_sz^2 ≈ isqrt(n_fine)` -> `O(N^{3/2})` (fixes R3-10(B)!)."""
    if tile_size is not None:
        return max(1, int(tile_size))
    if n_fine <= 0:
        return 4
    root4 = float(n_fine) ** 0.25
    target_side = max(1, int(round(root4)))
    side = int(math.isqrt(n_fine))
    if side * side == n_fine and (side & (side - 1)) == 0:
        t_sz = 1
        while (t_sz * 2) <= side and float(t_sz * t_sz) < math.sqrt(float(n_fine)):
            t_sz *= 2
        return max(1, t_sz)
    return target_side


def _exact_low_rank_factors_for_small_w(
    v_u: torch.Tensor,          # [B, K, P, p_sz, d]
    dk: torch.Tensor,           # [B, K, P, p_sz, d]
    act_rec: torch.Tensor,      # [B, 1, P, p_sz] bool
    w_cnt: torch.Tensor,        # [B, K, P] FP64
    r_eff: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-SVD algebraic factors `B_exact, A_exact: [B, K, P, d, r_eff]` when `2 <= W <= r_eff + 1` (fixes R3-8!).

    Uses exact identity `sum_{i=0}^{W-1} v_i dk_i^T = sum_{i=0}^{W-2} (v_i - v_{W-1}) dk_i^T` since `sum dk_i = 0`.
    """
    b, k_r, n_p, p_sz, d_m = v_u.shape
    dev = v_u.device
    perm = torch.argsort((~act_rec).to(torch.int8), dim=-1, stable=True)  # [B, 1, P, p_sz]
    perm_d = perm.unsqueeze(-1).expand(b, k_r, n_p, p_sz, d_m)
    v_s = v_u.gather(3, perm_d)
    dk_s = dk.gather(3, perm_d)
    w_i = w_cnt.detach().to(torch.int64)  # [B, K, P]
    last_idx = (w_i - 1).clamp(0, max(0, p_sz - 1))  # [B, K, P]
    v_last = v_s.gather(3, last_idx.unsqueeze(-1).unsqueeze(-1).expand(b, k_r, n_p, 1, d_m))  # [B, K, P, 1, d]

    k_cols = min(r_eff, max(0, p_sz - 1))
    col_i = torch.arange(k_cols, dtype=torch.int64, device=dev).view(1, 1, 1, k_cols)
    col_ok = (col_i < (w_i - 1).unsqueeze(-1)).unsqueeze(-1)  # [B, K, P, k_cols, 1]
    if k_cols < p_sz:
        v_head = torch.split(v_s, [k_cols, p_sz - k_cols], dim=3)[0]
        dk_head = torch.split(dk_s, [k_cols, p_sz - k_cols], dim=3)[0]
    else:
        v_head = v_s
        dk_head = dk_s
    b_cols = torch.where(col_ok, v_head - v_last, torch.zeros_like(v_head))
    a_cols = torch.where(col_ok, dk_head, torch.zeros_like(dk_head))
    b_fac = b_cols.transpose(-2, -1)  # [B, K, P, d, k_cols]
    a_fac = a_cols.transpose(-2, -1)  # [B, K, P, d, k_cols]
    if k_cols < r_eff:
        pad_r = r_eff - k_cols
        b_fac = F.pad(b_fac, (0, pad_r), value=0.0)
        a_fac = F.pad(a_fac, (0, pad_r), value=0.0)
    return b_fac, a_fac


def _bounded_depth_sum(x: torch.Tensor, mask: torch.Tensor, dim: int, micro: int = 32) -> torch.Tensor:
    """Sum along `dim` with guaranteed `O(micro + log2(len))` rounding depth & zero `F.pad` blowup (R2-6, R5-7(B)!)."""
    dim = dim % x.ndim
    n_len = x.size(dim)
    x_m = torch.where(mask, x, 0.0)
    if n_len <= micro:
        return x_m.sum(dim=dim)
    sub_sums = [p.sum(dim=dim) for p in torch.split(x_m, micro, dim=dim)]
    sub_masks = [mp.any(dim=dim) for mp in torch.split(mask, micro, dim=dim)]
    return _canonical_tree_sum(torch.stack(sub_sums, dim=-1), torch.stack(sub_masks, dim=-1), dim=-1)


def _build_segment_pages(
    k_seg: torch.Tensor,       # [B, M_s, K, d] FP64
    v_seg: torch.Tensor,       # [B, M_s, K, d] FP64
    doc_seg: torch.Tensor,     # [B, M_s] int64
    ev_seg: torch.Tensor,      # [B, M_s] int64
    val_seg: torch.Tensor,     # [B, M_s] bool
    pos_seg: torch.Tensor,     # [B, M_s] int64
    *,
    is_rail_seg: bool,
    page_size: int,
    use_first_order: bool,
    low_rank: int | None,
    keep_raw_cov: bool,
) -> tuple[dict[str, Any], PageRecordBlock]:
    b, m_s, k_r, d_m = k_seg.shape
    dev = k_seg.device
    p_sz = max(1, int(page_size))
    n_pages = (m_s + p_sz - 1) // p_sz
    pad = n_pages * p_sz - m_s

    k_bk = k_seg.permute(0, 2, 1, 3)  # [B, K, M_s, d]
    v_bk = v_seg.permute(0, 2, 1, 3)
    if pad > 0:
        k_bk = F.pad(k_bk, (0, 0, 0, pad), value=0.0)
        v_bk = F.pad(v_bk, (0, 0, 0, pad), value=0.0)
        doc_p = F.pad(doc_seg, (0, pad), value=0)
        ev_p = F.pad(ev_seg, (0, pad), value=0)
        val_p = F.pad(val_seg, (0, pad), value=False)
        pos_p = F.pad(pos_seg, (0, pad), value=-1)
    else:
        # Always own private detached metadata copies even when `pad == 0` (fixes R2-1!)
        doc_p = doc_seg.detach().clone()
        ev_p = ev_seg.detach().clone()
        val_p = val_seg.detach().clone()
        pos_p = pos_seg.detach().clone()

    k_blk = k_bk.reshape(b, k_r, n_pages, p_sz, d_m)
    v_blk = v_bk.reshape(b, k_r, n_pages, p_sz, d_m)
    doc_blk = doc_p.reshape(b, n_pages, p_sz)
    ev_blk = ev_p.reshape(b, n_pages, p_sz)
    val_blk = val_p.reshape(b, n_pages, p_sz)
    pos_blk = pos_p.reshape(b, n_pages, p_sz)
    is_rail_blk = torch.full((b, n_pages, p_sz), bool(is_rail_seg), dtype=torch.bool, device=dev)

    # Immutable structural slot mask (True for real slots 0..m_s-1, False for page padding -> fixes R3-7(A)!)
    slot_ex = torch.ones((b, m_s), dtype=torch.bool, device=dev)
    if pad > 0:
        slot_ex = F.pad(slot_ex, (0, pad), value=False)
    slot_ex_blk = slot_ex.reshape(b, n_pages, p_sz)

    # Mask invalid records to exact 0.0 BEFORE any arithmetic (prevents NaN/Inf leak!)
    val_bk = val_blk.unsqueeze(1)  # [B, 1, P, p_sz]
    val_bke = val_bk.unsqueeze(-1)  # [B, 1, P, p_sz, 1]
    k_clean = torch.where(val_bke, k_blk, torch.zeros_like(k_blk))
    v_clean = torch.where(val_bke, v_blk, torch.zeros_like(v_blk))

    # Immutable structural doc/event/pos page endpoints over `slot_ex_blk` (independent of future `valid` -> R2-7(B) & R3-7(A)!)
    has_valid = val_blk.any(dim=-1)  # [B, P]
    doc_min = torch.where(slot_ex_blk, doc_blk, torch.full_like(doc_blk, _I64_MAX)).amin(dim=-1)
    doc_max = torch.where(slot_ex_blk, doc_blk, torch.full_like(doc_blk, _I64_MIN)).amax(dim=-1)
    struct_uniform_raw = slot_ex_blk.any(dim=-1) & (doc_min == doc_max)
    doc_uniform_raw = has_valid & struct_uniform_raw
    ev_min = torch.where(slot_ex_blk, ev_blk, torch.full_like(ev_blk, _I64_MAX)).amin(dim=-1)
    ev_max = torch.where(slot_ex_blk, ev_blk, torch.full_like(ev_blk, _I64_MIN)).amax(dim=-1)
    pos_min = torch.where(val_blk, pos_blk, torch.full_like(pos_blk, _I64_MAX)).amin(dim=-1)
    pos_max = torch.where(val_blk, pos_blk, torch.full_like(pos_blk, _I64_MIN)).amax(dim=-1)
    if is_rail_seg:
        p_idx_1d = torch.arange(n_pages, dtype=torch.int64, device=dev)
        sp_min = (p_idx_1d * p_sz).unsqueeze(0).expand(b, n_pages).clone()
        sp_max = ((p_idx_1d + 1) * p_sz - 1).clamp_max(max(0, m_s - 1)).unsqueeze(0).expand(b, n_pages).clone()
    else:
        sp_min = torch.full((b, n_pages), -1, dtype=torch.int64, device=dev)
        sp_max = torch.full((b, n_pages), -1, dtype=torch.int64, device=dev)

    w_cnt = val_bk.to(torch.float64).sum(dim=-1).expand(b, k_r, n_pages)  # [B, K, P]
    w_safe = w_cnt.clamp_min(1.0)

    with torch.no_grad():
        k_rec_norm = _safe_l2_norm(k_clean.detach(), dim=-1, keepdim=False, upper=True)
        v_rec_norm = _safe_l2_norm(v_clean.detach(), dim=-1, keepdim=False, upper=True)
        k_norm_max = torch.where(val_bk, k_rec_norm, torch.zeros_like(k_rec_norm)).amax(dim=-1)
        v_norm_max = torch.where(val_bk, v_rec_norm, torch.zeros_like(v_rec_norm)).amax(dim=-1)

    # Check summary overflow safety BEFORE matmul/sum (fixes R2-9, R3-2, R3-3!)
    vsum_safe, cov_safe = _check_summary_overflow_safe(
        w_cnt, v_norm_max, k_norm_max, k_norm_max, use_first_order,
    )
    safe_all_k = (cov_safe if use_first_order else vsum_safe).all(dim=1)
    struct_uniform = struct_uniform_raw & ((~has_valid) | safe_all_k)
    doc_uniform = doc_uniform_raw & safe_all_k

    # Only doc-uniform overflow-safe pages are summarizable
    sum_ok = doc_uniform.unsqueeze(1)  # [B, 1, P]
    sum_ok_e = sum_ok.unsqueeze(-1)    # [B, 1, P, 1]
    act_rec = val_bk & sum_ok.unsqueeze(-1)  # [B, 1, P, p_sz]
    act_rec_e = act_rec.unsqueeze(-1)        # [B, 1, P, p_sz, 1]

    # Prescaled bounded-depth overflow-proof centroid & value sum (fixes B13 & R2-6!)
    k_u = torch.where(act_rec_e, k_clean, torch.zeros_like(k_clean))
    v_u = torch.where(act_rec_e, v_clean, torch.zeros_like(v_clean))
    k_sc = k_u.abs().amax(dim=(-2, -1), keepdim=True).detach()
    k_sc_safe = torch.where(k_sc > 0.0, k_sc, torch.ones_like(k_sc))
    k_sum_scaled = _bounded_depth_sum(k_u / k_sc_safe, act_rec_e.expand_as(k_u), dim=-2)
    k_bar_raw = k_sc_safe.squeeze(-2) * (k_sum_scaled / w_safe.unsqueeze(-1))
    k_bar = torch.where(sum_ok_e, k_bar_raw, torch.zeros_like(k_bar_raw))
    v_sum = torch.where(sum_ok_e, _bounded_depth_sum(v_u, act_rec_e.expand_as(v_u), dim=-2), torch.zeros_like(k_bar_raw))

    # Per-page local outward-rounded radius with bounded-depth & subnormal floor (fixes B7 & R2-6!)
    seq_f = float(min(p_sz, 32)) + 1.0 + math.log2(max(2, p_sz))
    with torch.no_grad():
        dk_det = torch.where(act_rec_e, k_u.detach() - k_bar.detach().unsqueeze(-2), torch.zeros_like(k_u))
        r_raw = _safe_l2_norm(dk_det, dim=-1, keepdim=False, upper=True).amax(dim=-1)
        r_err = (2.0 * d_m + 16.0) * seq_f * _U64 * k_norm_max
        r_sub = torch.where(k_norm_max > 0.0, torch.full_like(k_norm_max, 4.0 * math.sqrt(float(d_m)) * _SUB64), torch.zeros_like(k_norm_max))
        r_out = r_raw * (1.0 + (d_m + 8.0) * _U64) + r_err + r_sub
        r_ball = torch.where(sum_ok & (w_cnt > 1.0), r_out, torch.zeros_like(r_out))

        k_lo_raw = torch.where(act_rec_e, k_u.detach(), torch.full_like(k_u, _INF_BOX)).amin(dim=-2)
        k_hi_raw = torch.where(act_rec_e, k_u.detach(), torch.full_like(k_u, -_INF_BOX)).amax(dim=-2)
        k_lo = torch.where(sum_ok_e, k_lo_raw, torch.zeros_like(k_lo_raw))
        k_hi = torch.where(sum_ok_e, k_hi_raw, torch.zeros_like(k_hi_raw))

    cov_b: torch.Tensor | None = None
    cov_a: torch.Tensor | None = None
    cov_b_shards: tuple[torch.Tensor, ...] | None = None
    cov_a_shards: tuple[torch.Tensor, ...] | None = None
    cov_b_grid: tuple[int, int, int, int, int, tuple[int, ...]] | None = None
    cov_eta: torch.Tensor | None = None
    c_build_err: torch.Tensor | None = None
    raw_cov_shards: tuple[torch.Tensor, ...] | None = None
    k_span_q_shards: tuple[torch.Tensor, ...] | None = None
    k_span_ok: torch.Tensor | None = None
    v_span_q_shards: tuple[torch.Tensor, ...] | None = None
    v_span_ok: torch.Tensor | None = None
    svd_calls = 0

    if use_first_order:
        dk = torch.where(act_rec_e, k_u - k_bar.unsqueeze(-2), torch.zeros_like(k_u))
        # Center values `v_u - v_bar` BEFORE covariance matmul: mathematically identical (`sum dk = 0`)
        # and eliminates `+v - v` cancellation on `dk` when values have a large common offset (R6-2)!
        v_bar_u = v_sum / w_safe.unsqueeze(-1)
        dv_cov = torch.where(act_rec_e, v_u - v_bar_u.unsqueeze(-2), torch.zeros_like(v_u))
        act_cov = sum_ok & (w_cnt > 1.0)
        # Zero-`slice_backward`, `<= 4 MiB` 3D `(p, b, k)`-tiled streaming binary-tree cov shards (R4-8, R4-9, R6-5(A)!)
        _, b_step_c, k_step_c, p_offs_c, cov_b_grid = _compute_temporal_cov_grid(b, k_r, n_pages, d_m)
        n_pt_c, n_bt_c, n_kt_c, _, _, _ = cov_b_grid
        raw_shards: tuple[torch.Tensor, ...] = _BlockPageCovShardedFn.apply(
            dv_cov, dk, act_cov, p_offs_c, b_step_c, k_step_c,
        )
        with torch.no_grad():
            # Dimension-aware multidimensional covariance underflow enclosure `4 * d^2 * W * m * (1 + vn + kn)` (R3-1!)
            cov_sub = torch.where(
                (v_norm_max > 0.0) & (k_norm_max > 0.0),
                4.0 * float(d_m * d_m) * w_cnt * _SUB64 * (1.0 + v_norm_max + k_norm_max),
                torch.zeros_like(w_cnt),
            )
            c_build_err = torch.where(
                act_cov,
                32.0 * (d_m + 4.0) * seq_f * _U64 * w_cnt * v_norm_max * k_norm_max + cov_sub,
                torch.zeros_like(w_cnt),
            )
        if keep_raw_cov:
            raw_cov_shards = raw_shards

        if low_rank is not None and int(low_rank) < d_m:
            r_eff = int(low_rank)
            if r_eff <= 0:
                raise ValueError(f"low_rank must be >= 1 or None, got {r_eff}")
            if len(raw_shards) == 1:
                v_sh_t: tuple[torch.Tensor, ...] = (v_u,)
                dk_sh_t: tuple[torch.Tensor, ...] = (dk,)
            elif n_bt_c == 1 and n_kt_c == 1:
                sh_lens = tuple(p_offs_c[pt + 1] - p_offs_c[pt] for pt in range(n_pt_c))
                v_sh_t = _SplitDim2NoSliceBwdFn.apply(v_u, sh_lens)
                dk_sh_t = _SplitDim2NoSliceBwdFn.apply(dk, sh_lens)
            else:
                v_sh_t = _SplitGrid3DNoSliceBwdFn.apply(v_u, p_offs_c, b_step_c, k_step_c)
                dk_sh_t = _SplitGrid3DNoSliceBwdFn.apply(dk, p_offs_c, b_step_c, k_step_c)
            # Centered detached keys/values for span hints; zero out `W <= 1` and constant-key/value pages so
            # 1-ULP `k_sc * (k / k_sc) - k` rounding noise NEVER creates spurious rank-1 basis vectors (fixes R6-1!)
            with torch.no_grad():
                v_bar_det = v_sum.detach() / w_safe.detach().unsqueeze(-1)
                dv_det = torch.where(act_rec_e, v_u.detach() - v_bar_det.unsqueeze(-2), torch.zeros_like(v_u))
                k_const_p = (k_hi == k_lo).all(dim=-1)
                v_lo_p = torch.where(act_rec_e, v_u.detach(), torch.full_like(v_u, _INF_BOX)).amin(dim=-2)
                v_hi_p = torch.where(act_rec_e, v_u.detach(), torch.full_like(v_u, -_INF_BOX)).amax(dim=-2)
                v_const_p = (v_hi_p == v_lo_p).all(dim=-1)
                dk_hint_det = torch.where((act_cov & (~k_const_p)).unsqueeze(-1).unsqueeze(-1), dk_det, torch.zeros_like(dk_det))
                dv_hint_det = torch.where((act_cov & (~v_const_p)).unsqueeze(-1).unsqueeze(-1), dv_det, torch.zeros_like(dv_det))
            b_sh_list: list[torch.Tensor] = []
            a_sh_list: list[torch.Tensor] = []
            cov_eta = torch.zeros((b, k_r, n_pages), dtype=torch.float64, device=dev)
            ks_sh_list: list[torch.Tensor] = []
            vs_sh_list: list[torch.Tensor] = []
            if keep_raw_cov:
                k_span_ok = torch.zeros((b, k_r, n_pages), dtype=torch.bool, device=dev)
                v_span_ok = torch.zeros((b, k_r, n_pages), dtype=torch.bool, device=dev)
            sh_idx = 0
            for pt in range(n_pt_c):
                p0, p1 = p_offs_c[pt], p_offs_c[pt + 1]
                ln = p1 - p0
                for bt in range(n_bt_c):
                    b0 = bt * b_step_c
                    b1 = min(b, b0 + b_step_c)
                    b_sub = b1 - b0
                    for kt in range(n_kt_c):
                        k0 = kt * k_step_c
                        k1 = min(k_r, k0 + k_step_c)
                        k_sub = k1 - k0
                        sh_c = raw_shards[sh_idx]
                        v_sl = v_sh_t[sh_idx]
                        dk_sl = dk_sh_t[sh_idx]
                        sh_idx += 1
                        act_sl = act_cov[b0:b1, k0:k1, p0:p1]
                        w_sl = w_cnt[b0:b1, k0:k1, p0:p1]
                        ar_sl = act_rec[b0:b1, :, p0:p1]
                        ce_sl = c_build_err[b0:b1, k0:k1, p0:p1]
                        dk_h_sl = dk_hint_det[b0:b1, k0:k1, p0:p1]
                        dv_sl = dv_hint_det[b0:b1, k0:k1, p0:p1]
                        ex_m = act_sl & (w_sl <= float(r_eff + 1))
                        svd_m = act_sl & (~ex_m)
                        if bool(ex_m.any().item()):
                            b_alg, a_alg = _exact_low_rank_factors_for_small_w(v_sl, dk_sl, ar_sl, w_sl, r_eff)
                            if bool(svd_m.any().item()):
                                b_svd, a_svd, eta_svd, n_sv = _factorize_cov_diff(
                                    sh_c, r_eff, c_build_err=ce_sl, active_mask=svd_m, dk_hint=dk_h_sl, v_hint=dv_sl,
                                )
                                m_ex = ex_m.unsqueeze(-1).unsqueeze(-1)
                                b_sh_list.append(torch.where(m_ex, b_alg, b_svd))
                                a_sh_list.append(torch.where(m_ex, a_alg, a_svd))
                                cov_eta[b0:b1, k0:k1, p0:p1] = torch.where(ex_m, ce_sl, eta_svd)
                                svd_calls += n_sv
                            else:
                                m_ex = ex_m.unsqueeze(-1).unsqueeze(-1)
                                b_sh_list.append(torch.where(m_ex, b_alg, torch.zeros_like(b_alg)))
                                a_sh_list.append(torch.where(m_ex, a_alg, torch.zeros_like(a_alg)))
                                cov_eta[b0:b1, k0:k1, p0:p1] = torch.where(ex_m, ce_sl, torch.zeros_like(ce_sl))
                        else:
                            b_svd, a_svd, eta_svd, n_sv = _factorize_cov_diff(
                                sh_c, r_eff, c_build_err=ce_sl, active_mask=act_sl, dk_hint=dk_h_sl, v_hint=dv_sl,
                            )
                            b_sh_list.append(b_svd)
                            assert a_svd is not None
                            a_sh_list.append(a_svd)
                            cov_eta[b0:b1, k0:k1, p0:p1] = eta_svd
                            svd_calls += n_sv
                        if keep_raw_cov:
                            with torch.no_grad():
                                dk_f = dk_h_sl.reshape(b_sub * k_sub * ln, p_sz, d_m)
                                dv_f = dv_sl.reshape(b_sub * k_sub * ln, p_sz, d_m)
                                qk_sh, okk_sh, _ = _zero_svd_gram_schmidt_basis(dk_f, r_eff, allow_zero=True)
                                qv_sh, okv_sh, _ = _zero_svd_gram_schmidt_basis(dv_f, r_eff, allow_zero=True)
                                ks_sh_list.append(qk_sh.reshape(b_sub, k_sub, ln, d_m, r_eff).transpose(-2, -1).contiguous())
                                assert k_span_ok is not None and v_span_ok is not None
                                k_span_ok[b0:b1, k0:k1, p0:p1] = okk_sh.reshape(b_sub, k_sub, ln)
                                vs_sh_list.append(qv_sh.reshape(b_sub, k_sub, ln, d_m, r_eff).transpose(-2, -1).contiguous())
                                v_span_ok[b0:b1, k0:k1, p0:p1] = okv_sh.reshape(b_sub, k_sub, ln)
            cov_b_shards = tuple(b_sh_list)
            cov_a_shards = tuple(a_sh_list)
            if keep_raw_cov:
                k_span_q_shards = tuple(ks_sh_list)
                v_span_q_shards = tuple(vs_sh_list)
        else:
            if low_rank is not None and int(low_rank) <= 0:
                raise ValueError(f"low_rank must be >= 1 or None, got {int(low_rank)}")
            cov_b_shards = raw_shards
            cov_a_shards = None
            cov_eta = torch.where(act_cov, c_build_err, torch.zeros_like(c_build_err))
            svd_calls = 0

        cov_b = cov_b_shards[0] if (cov_b_shards is not None and len(cov_b_shards) == 1) else None
        cov_a = cov_a_shards[0] if (cov_a_shards is not None and len(cov_a_shards) == 1) else None

    block = PageRecordBlock(
        k_blk=k_clean, v_blk=v_clean, doc_blk=doc_blk, ev_blk=ev_blk,
        pos_blk=pos_blk, is_rail_blk=is_rail_blk, val_blk=val_blk,
        page_size=p_sz, n_pages=n_pages,
    )
    summary = {
        "w": w_cnt, "k_bar": k_bar, "v_sum": v_sum, "r_ball": r_ball,
        "k_lo": k_lo, "k_hi": k_hi, "v_norm_max": v_norm_max, "k_norm_max": k_norm_max,
        "cov_b": cov_b, "cov_a": cov_a, "cov_b_shards": cov_b_shards, "cov_a_shards": cov_a_shards,
        "cov_b_grid": cov_b_grid,
        "cov_eta": cov_eta, "c_build_err": c_build_err,
        "raw_cov_shards": raw_cov_shards, "svd_calls": svd_calls,
        "k_span_q_shards": k_span_q_shards, "k_span_ok": k_span_ok,
        "v_span_q_shards": v_span_q_shards, "v_span_ok": v_span_ok,
        "has_valid": has_valid, "doc_uniform": doc_uniform, "struct_uniform": struct_uniform,
        "doc_min": doc_min, "doc_max": doc_max, "ev_min": ev_min, "ev_max": ev_max,
        "pos_min": pos_min, "pos_max": pos_max,
        "struct_pos_min": sp_min, "struct_pos_max": sp_max,
        "is_fine_page": torch.full((b, n_pages), not is_rail_seg, dtype=torch.bool, device=dev),
    }
    return summary, block


def _collect_page_provenance(pages: CausalPageTable) -> tuple[tuple[str, int, int | None, bool, bool, Any], ...]:
    """Capture construction-time `(name, id, version, requires_grad, is_leaf, grad_fn)` of EVERY diff tensor (R4-5, R5-4!)."""
    out: list[tuple[str, int, int | None, bool, bool, Any]] = []
    def _add(nm: str, t: torch.Tensor | None) -> None:
        if t is None:
            out.append((nm, 0, None, False, True, None))
        else:
            out.append((nm, id(t), _safe_tensor_version(t), bool(t.requires_grad), bool(t.is_leaf), t.grad_fn))
    _add("w", pages.w); _add("k_bar", pages.k_bar); _add("v_sum", pages.v_sum)
    _add("cov_b", pages.cov_b); _add("cov_a", pages.cov_a)
    if pages.cov_b_shards is not None:
        for i, s in enumerate(pages.cov_b_shards):
            _add(f"cov_b_sh[{i}]", s)
    if pages.cov_a_shards is not None:
        for i, s in enumerate(pages.cov_a_shards):
            _add(f"cov_a_sh[{i}]", s)
    for bnm, blk in (("fine", pages.fine_block), ("rail", pages.rail_block)):
        if blk is None:
            out.append((f"{bnm}_blk", 0, None, False, True, None))
        else:
            _add(f"{bnm}.k_blk", blk.k_blk)
            _add(f"{bnm}.v_blk", blk.v_blk)
    return tuple(out)


def _collect_tree_provenance(tree: CausalSummaryTree) -> tuple[tuple[str, int, int | None, bool, bool, Any], ...]:
    """Capture construction-time `(name, id, version, requires_grad, is_leaf, grad_fn)` of EVERY diff tensor (R4-5, R5-4!)."""
    out: list[tuple[str, int, int | None, bool, bool, Any]] = []
    def _add(nm: str, t: torch.Tensor | None) -> None:
        if t is None:
            out.append((nm, 0, None, False, True, None))
        else:
            out.append((nm, id(t), _safe_tensor_version(t), bool(t.requires_grad), bool(t.is_leaf), t.grad_fn))
    for li, lv in enumerate(tree.levels):
        _add(f"L{li}.w", lv.w); _add(f"L{li}.k_bar", lv.k_bar); _add(f"L{li}.v_sum", lv.v_sum)
        _add(f"L{li}.cov_b", lv.cov_b); _add(f"L{li}.cov_a", lv.cov_a)
        if lv.cov_b_shards is not None:
            for si, s in enumerate(lv.cov_b_shards):
                _add(f"L{li}.cov_b_sh[{si}]", s)
        if lv.cov_a_shards is not None:
            for si, s in enumerate(lv.cov_a_shards):
                _add(f"L{li}.cov_a_sh[{si}]", s)
    return tuple(out)


def _compute_page_table_digest(pages: CausalPageTable) -> bytes:
    """Seal EVERY public tensor AND scalar routing field in `CausalPageTable` against tampering (fixes R3-5 & R4-4!)."""
    ts: list[torch.Tensor | None] = [
        pages.w, pages.k_bar, pages.v_sum, pages.r_ball, pages.k_lo, pages.k_hi,
        pages.v_norm_max, pages.k_norm_max, pages.cov_b, pages.cov_a, pages.cov_eta,
        pages.has_valid, pages.doc_uniform, pages.struct_uniform,
        pages.doc_min, pages.doc_max, pages.ev_min, pages.ev_max,
        pages.pos_min, pages.pos_max, pages.struct_pos_min, pages.struct_pos_max, pages.is_fine_page,
    ]
    if pages.cov_b_shards is not None:
        ts.extend(pages.cov_b_shards)
    if pages.cov_a_shards is not None:
        ts.extend(pages.cov_a_shards)
    blk_scalars: list[Any] = []
    for blk in (pages.fine_block, pages.rail_block):
        if blk is not None:
            ts.extend([blk.k_blk, blk.v_blk, blk.doc_blk, blk.ev_blk, blk.pos_blk, blk.is_rail_blk, blk.val_blk])
            blk_scalars.append((int(blk.page_size), int(blk.n_pages)))
        else:
            blk_scalars.append(None)
    scalars = (
        int(pages.n_fine_pages), int(pages.n_rail_pages), int(pages.n_pages),
        int(pages.fine_page_size), int(pages.rail_page_size),
        bool(pages.use_first_order), pages.low_rank,
        int(pages.m_tot), int(pages.n_fine), int(pages.n_rail), int(pages.svd_calls),
        bool(pages._built_grad_enabled), bool(pages._src_k_req_grad), bool(pages._src_v_req_grad),
        0 if pages.cov_b_shards is None else len(pages.cov_b_shards),
        0 if pages.cov_a_shards is None else len(pages.cov_a_shards),
        pages.cov_b_grid,
        tuple(blk_scalars),
    )
    return _digest_tensors(ts, scalars=scalars)


def _compute_tree_digest(tree: CausalSummaryTree) -> bytes:
    """Seal EVERY `TreeLevel` tensor, scalar config, AND bound `pages` identity/digest (fixes R3-5 & R4-4!)."""
    ts: list[torch.Tensor | None] = []
    lvl_scalars: list[Any] = []
    for lv in tree.levels:
        ts.extend([
            lv.w, lv.k_bar, lv.v_sum, lv.r_ball, lv.k_lo, lv.k_hi,
            lv.v_norm_max, lv.k_norm_max, lv.cov_b, lv.cov_a, lv.cov_eta,
            lv.has_valid, lv.doc_uniform, lv.struct_uniform,
            lv.doc_min, lv.doc_max, lv.ev_min, lv.ev_max,
            lv.pos_min, lv.pos_max, lv.struct_pos_min, lv.struct_pos_max,
            lv.is_fine_node, lv.has_fine_node, lv.child_start, lv.child_count,
        ])
        if lv.cov_b_shards is not None:
            ts.extend(lv.cov_b_shards)
        if lv.cov_a_shards is not None:
            ts.extend(lv.cov_a_shards)
        lvl_scalars.append((
            int(lv.n_nodes),
            0 if lv.cov_b_shards is None else len(lv.cov_b_shards),
            0 if lv.cov_a_shards is None else len(lv.cov_a_shards),
            lv.cov_b_grid,
        ))
    scalars = (
        int(tree.branch_factor), int(tree.depth), int(tree.svd_calls),
        len(tree.levels), bool(tree._built_grad_enabled),
        id(tree.pages), tree.pages._meta_digest,
        tuple(lvl_scalars),
    )
    return _digest_tensors(ts, scalars=scalars)


def _clone_record_block_meta(blk: PageRecordBlock | None) -> PageRecordBlock | None:
    """Snapshot private immutable metadata copies of `blk` before forward/backward (fixes R3-5 post-fwd mutation!)."""
    if blk is None:
        return None
    return PageRecordBlock(
        k_blk=blk.k_blk,
        v_blk=blk.v_blk,
        doc_blk=blk.doc_blk.detach().clone(),
        ev_blk=blk.ev_blk.detach().clone(),
        pos_blk=blk.pos_blk.detach().clone(),
        is_rail_blk=blk.is_rail_blk.detach().clone(),
        val_blk=blk.val_blk.detach().clone(),
        page_size=blk.page_size,
        n_pages=blk.n_pages,
    )


def build_causal_pages_diff(
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    n_fine: int = 0,
    page_size: int | None = None,
    tile_size: int | None = None,
    use_first_order: bool = False,
    low_rank: int | None = None,
    _keep_raw_cov: bool = False,
) -> CausalPageTable:
    """Build strictly causal, document/event-safe differentiable leaf pages with immutable sealed snapshots."""
    if k_mem.ndim != 4 or v_mem.ndim != 4 or tuple(k_mem.shape) != tuple(v_mem.shape):
        raise ValueError(f"k_mem and v_mem must be matching 4D tensors, got {tuple(k_mem.shape)}, {tuple(v_mem.shape)}")
    b, m_tot, k_r, d_m = k_mem.shape
    dev = k_mem.device
    n_fine_i = int(n_fine)
    if n_fine_i < 0 or n_fine_i > m_tot:
        raise ValueError(f"n_fine={n_fine_i} out of bounds [0, {m_tot}]")
    n_rail = m_tot - n_fine_i
    doc_i = _check_int_tensor(doc_id, "doc_id")
    ev_i = _check_int_tensor(event_id, "event_id")
    val_b = torch.ones((b, m_tot), dtype=torch.bool, device=dev) if valid is None else _check_bool_tensor(valid, "valid")

    t_sz = _auto_fine_tile_size(n_fine_i, tile_size)
    fine_p_sz = t_sz * t_sz
    rail_p_sz = max(1, int(math.isqrt(max(1, n_rail)))) if page_size is None else max(1, int(page_size))
    built_grad = torch.is_grad_enabled()

    with _autocast_disabled(dev):
        k_d = k_mem.double()
        v_d = v_mem.double()
        # Immutable binding snapshots of valid-masked memory & metadata (fixes B5!)
        val_4d = val_b.unsqueeze(-1).unsqueeze(-1)
        snap_k = torch.where(val_4d, k_d.detach(), torch.zeros_like(k_d.detach())).clone()
        snap_v = torch.where(val_4d, v_d.detach(), torch.zeros_like(v_d.detach())).clone()
        snap_doc = doc_i.detach().clone()
        snap_ev = ev_i.detach().clone()
        snap_val = val_b.detach().clone()

        segs: list[dict[str, Any]] = []
        fine_block: PageRecordBlock | None = None
        rail_block: PageRecordBlock | None = None
        n_fine_pages = 0
        n_rail_pages = 0

        if n_fine_i > 0 and n_rail > 0:
            kf, kr = torch.split(k_d, [n_fine_i, n_rail], dim=1)
            vf, vr = torch.split(v_d, [n_fine_i, n_rail], dim=1)
        elif n_fine_i > 0:
            kf, kr = k_d, None
            vf, vr = v_d, None
        else:
            kf, kr = None, k_d
            vf, vr = None, v_d

        if n_fine_i > 0:
            assert kf is not None and vf is not None
            df = snap_doc[:, :n_fine_i]
            ef = snap_ev[:, :n_fine_i]
            vvf = snap_val[:, :n_fine_i]
            perm = _spatial_tile_perm_2d(n_fine_i, t_sz, dev)
            if perm is not None:
                kf = kf.index_select(1, perm)
                vf = vf.index_select(1, perm)
                df = df.index_select(1, perm)
                ef = ef.index_select(1, perm)
                vvf = vvf.index_select(1, perm)
            # Stable per-batch `(doc_id, event_id)` radix sort preserves exact 2D Morton Z-order within every
            # `(doc, event)` group AND guarantees every query's visible fine set `{doc == q_doc & ev <= q_ev}`
            # is a SINGLE contiguous interval intersecting `<= 2` fine pages (fixes R6-7!)
            if n_fine_i > 1:
                if bool((ef[:, 1:] < ef[:, :-1]).any().item()):
                    ord_e = torch.argsort(ef, dim=1, stable=True)
                    ord_e4 = ord_e.unsqueeze(-1).unsqueeze(-1).expand(b, n_fine_i, k_r, d_m)
                    kf = kf.gather(1, ord_e4)
                    vf = vf.gather(1, ord_e4)
                    df = df.gather(1, ord_e)
                    ef = ef.gather(1, ord_e)
                    vvf = vvf.gather(1, ord_e)
                if bool((df[:, 1:] < df[:, :-1]).any().item()):
                    ord_d = torch.argsort(df, dim=1, stable=True)
                    ord_d4 = ord_d.unsqueeze(-1).unsqueeze(-1).expand(b, n_fine_i, k_r, d_m)
                    kf = kf.gather(1, ord_d4)
                    vf = vf.gather(1, ord_d4)
                    df = df.gather(1, ord_d)
                    ef = ef.gather(1, ord_d)
                    vvf = vvf.gather(1, ord_d)
            pf_pos = torch.full((b, n_fine_i), -1, dtype=torch.int64, device=dev)
            f_sum, fine_block = _build_segment_pages(
                kf, vf, df, ef, vvf, pf_pos, is_rail_seg=False,
                page_size=fine_p_sz, use_first_order=use_first_order,
                low_rank=low_rank, keep_raw_cov=_keep_raw_cov,
            )
            n_fine_pages = fine_block.n_pages
            segs.append(f_sum)

        if n_rail > 0:
            assert kr is not None and vr is not None
            dr = snap_doc if n_fine_i == 0 else snap_doc[:, n_fine_i:]
            er = snap_ev if n_fine_i == 0 else snap_ev[:, n_fine_i:]
            vvr = snap_val if n_fine_i == 0 else snap_val[:, n_fine_i:]
            pr_pos = torch.arange(n_rail, dtype=torch.int64, device=dev).unsqueeze(0).expand(b, n_rail)
            r_sum, rail_block = _build_segment_pages(
                kr, vr, dr, er, vvr, pr_pos, is_rail_seg=True,
                page_size=rail_p_sz, use_first_order=use_first_order,
                low_rank=low_rank, keep_raw_cov=_keep_raw_cov,
            )
            n_rail_pages = rail_block.n_pages
            segs.append(r_sum)

        if not segs:
            z_bkp = torch.zeros((b, k_r, 0), dtype=torch.float64, device=dev)
            z_bkpd = torch.zeros((b, k_r, 0, d_m), dtype=torch.float64, device=dev)
            z_bi = torch.zeros((b, 0), dtype=torch.int64, device=dev)
            z_bb = torch.zeros((b, 0), dtype=torch.bool, device=dev)
            tbl_e = CausalPageTable(
                w=z_bkp, k_bar=z_bkpd, v_sum=z_bkpd, r_ball=z_bkp, k_lo=z_bkpd, k_hi=z_bkpd,
                v_norm_max=z_bkp, k_norm_max=z_bkp, cov_b=None, cov_a=None, cov_eta=None,
                c_build_err=None, has_valid=z_bb, doc_uniform=z_bb, struct_uniform=z_bb,
                doc_min=z_bi, doc_max=z_bi, ev_min=z_bi, ev_max=z_bi, pos_min=z_bi, pos_max=z_bi,
                struct_pos_min=z_bi, struct_pos_max=z_bi, is_fine_page=z_bb,
                fine_block=None, rail_block=None, n_fine_pages=0, n_rail_pages=0, n_pages=0,
                fine_page_size=fine_p_sz, rail_page_size=rail_p_sz,
                use_first_order=bool(use_first_order), low_rank=None if low_rank is None else int(low_rank),
                m_tot=m_tot, n_fine=n_fine_i, n_rail=n_rail, svd_calls=0,
                _snap_k_valid=snap_k, _snap_v_valid=snap_v, _snap_doc=snap_doc,
                _snap_ev=snap_ev, _snap_valid=snap_val,
                _src_k_ref=k_mem, _src_v_ref=v_mem,
                _src_k_ver=_safe_tensor_version(k_mem), _src_v_ver=_safe_tensor_version(v_mem),
                _src_k_req_grad=bool(k_mem.requires_grad), _src_v_req_grad=bool(v_mem.requires_grad),
                _built_grad_enabled=built_grad, _meta_digest=b"",
                _src_k_is_leaf=bool(k_mem.is_leaf), _src_v_is_leaf=bool(v_mem.is_leaf),
                _src_k_grad_fn=k_mem.grad_fn, _src_v_grad_fn=v_mem.grad_fn,
                cov_b_shards=None, cov_a_shards=None, cov_b_grid=None, _raw_cov_shards=None,
            )
            tbl_e._diff_provenance = _collect_page_provenance(tbl_e)
            tbl_e._meta_digest = _compute_page_table_digest(tbl_e)
            return tbl_e

        def _cat_k(key: str, dim: int) -> Any:
            vals = [s[key] for s in segs]
            if vals[0] is None:
                return None
            return vals[0] if len(vals) == 1 else torch.cat(vals, dim=dim)

        def _join_shards(key: str) -> tuple[torch.Tensor, ...] | None:
            if segs[0][key] is None:
                return None
            out_s: list[torch.Tensor] = []
            for s in segs:
                if s[key] is not None:
                    out_s.extend(s[key])
            return tuple(out_s) if out_s else None

        cb_shards = _join_shards("cov_b_shards")
        ca_shards = _join_shards("cov_a_shards")
        rc_shards = _join_shards("raw_cov_shards")
        ks_shards = _join_shards("k_span_q_shards")
        vs_shards = _join_shards("v_span_q_shards")
        cb_grid: tuple[int, int, int, int, int, tuple[int, ...]] | None = None
        if segs[0]["cov_b_grid"] is not None:
            if len(segs) == 1:
                cb_grid = segs[0]["cov_b_grid"]
            else:
                g0 = segs[0]["cov_b_grid"]
                g1 = segs[1]["cov_b_grid"]
                assert g0 is not None and g1 is not None
                n_pt0, n_bt0, n_kt0, bs0, ks0, po0 = g0
                n_pt1, _, _, _, _, po1 = g1
                po_all = po0 + tuple(po0[-1] + x for x in po1[1:])
                cb_grid = (n_pt0 + n_pt1, n_bt0, n_kt0, bs0, ks0, po_all)
        cb_mono = cb_shards[0] if (cb_shards is not None and len(cb_shards) == 1) else None
        ca_mono = ca_shards[0] if (ca_shards is not None and len(ca_shards) == 1) else None

        svd_tot = sum(int(s["svd_calls"]) for s in segs)
        tbl = CausalPageTable(
            w=_cat_k("w", 2), k_bar=_cat_k("k_bar", 2), v_sum=_cat_k("v_sum", 2),
            r_ball=_cat_k("r_ball", 2), k_lo=_cat_k("k_lo", 2), k_hi=_cat_k("k_hi", 2),
            v_norm_max=_cat_k("v_norm_max", 2), k_norm_max=_cat_k("k_norm_max", 2),
            cov_b=cb_mono, cov_a=ca_mono, cov_eta=_cat_k("cov_eta", 2),
            c_build_err=_cat_k("c_build_err", 2),
            has_valid=_cat_k("has_valid", 1), doc_uniform=_cat_k("doc_uniform", 1),
            struct_uniform=_cat_k("struct_uniform", 1),
            doc_min=_cat_k("doc_min", 1), doc_max=_cat_k("doc_max", 1),
            ev_min=_cat_k("ev_min", 1), ev_max=_cat_k("ev_max", 1),
            pos_min=_cat_k("pos_min", 1), pos_max=_cat_k("pos_max", 1),
            struct_pos_min=_cat_k("struct_pos_min", 1), struct_pos_max=_cat_k("struct_pos_max", 1),
            is_fine_page=_cat_k("is_fine_page", 1),
            fine_block=fine_block, rail_block=rail_block,
            n_fine_pages=n_fine_pages, n_rail_pages=n_rail_pages,
            n_pages=n_fine_pages + n_rail_pages,
            fine_page_size=fine_p_sz, rail_page_size=rail_p_sz,
            use_first_order=bool(use_first_order), low_rank=None if low_rank is None else int(low_rank),
            m_tot=m_tot, n_fine=n_fine_i, n_rail=n_rail, svd_calls=svd_tot,
            _snap_k_valid=snap_k, _snap_v_valid=snap_v, _snap_doc=snap_doc,
            _snap_ev=snap_ev, _snap_valid=snap_val,
            _src_k_ref=k_mem, _src_v_ref=v_mem,
            _src_k_ver=_safe_tensor_version(k_mem), _src_v_ver=_safe_tensor_version(v_mem),
            _src_k_req_grad=bool(k_mem.requires_grad), _src_v_req_grad=bool(v_mem.requires_grad),
            _built_grad_enabled=built_grad, _meta_digest=b"",
            _src_k_is_leaf=bool(k_mem.is_leaf), _src_v_is_leaf=bool(v_mem.is_leaf),
            _src_k_grad_fn=k_mem.grad_fn, _src_v_grad_fn=v_mem.grad_fn,
            cov_b_shards=cb_shards, cov_a_shards=ca_shards, cov_b_grid=cb_grid, _raw_cov_shards=rc_shards,
            _k_span_q_shards=ks_shards, _k_span_ok=_cat_k("k_span_ok", 2),
            _v_span_q_shards=vs_shards, _v_span_ok=_cat_k("v_span_ok", 2),
        )
        tbl._diff_provenance = _collect_page_provenance(tbl)
        tbl._meta_digest = _compute_page_table_digest(tbl)
        return tbl


def _verify_page_table_binding(
    pages: CausalPageTable,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    doc_i: torch.Tensor,
    ev_i: torch.Tensor,
    val_b: torch.Tensor,
    *,
    n_fine: int,
    use_first_order: bool,
    low_rank: int | None,
) -> None:
    """Verify prebuilt `CausalPageTable` matches current memory, scalars, seal & symmetric grad/provenance (B5, R3-5, R4-4, R4-5!)."""
    lr_i = None if low_rank is None else int(low_rank)
    if (
        pages.m_tot != k_mem.size(1)
        or pages.n_fine != n_fine
        or pages.use_first_order != bool(use_first_order)
        or pages.low_rank != lr_i
        or tuple(pages._snap_k_valid.shape) != tuple(k_mem.shape)
        or pages._snap_k_valid.device != k_mem.device
        or pages.n_fine_pages != (0 if pages.fine_block is None else pages.fine_block.n_pages)
        or pages.n_rail_pages != (0 if pages.rail_block is None else pages.rail_block.n_pages)
        or pages.n_pages != pages.n_fine_pages + pages.n_rail_pages
        or pages.w.size(2) != pages.n_pages
    ):
        raise ValueError("Prebuilt pages/tree shape, n_fine, segment counts, device, or first-order config does not match current call")
    # Seal verification catches ANY mutation of scalars, `rail_block.doc_blk`, summaries, shards, bounds (R3-5 & R4-4!)
    if _compute_page_table_digest(pages) != pages._meta_digest:
        raise ValueError("Prebuilt CausalPageTable contents, scalars, or block metadata were mutated after construction")
    # Exact differentiable field provenance catches detached/cloned replacement of `v_blk`/`k_blk`/`cov_b`/etc. (fixes R4-5(B)!)
    if _collect_page_provenance(pages) != pages._diff_provenance:
        raise ValueError("Prebuilt CausalPageTable differentiable tensor fields were replaced or detached after construction")
    # Symmetric gradient compatibility & source identity/version checks (fixes R2-1, R3-6, R4-5(A)!)
    if torch.is_grad_enabled():
        if bool(k_mem.requires_grad) != bool(pages._src_k_req_grad):
            raise ValueError("Prebuilt pages/tree k_mem requires_grad state does not match current call")
        if bool(v_mem.requires_grad) != bool(pages._src_v_req_grad):
            raise ValueError("Prebuilt pages/tree v_mem requires_grad state does not match current call")
        if k_mem.requires_grad:
            if (
                not pages._built_grad_enabled
                or (k_mem is not pages._src_k_ref)
                or (_safe_tensor_version(k_mem) != pages._src_k_ver)
                or (bool(k_mem.is_leaf) != pages._src_k_is_leaf)
                or (k_mem.grad_fn != pages._src_k_grad_fn)
                or (pages.n_pages > 0 and not pages.k_bar.requires_grad)
            ):
                raise ValueError("Prebuilt pages/tree is detached or incompatible with trainable k_mem")
        if v_mem.requires_grad:
            if (
                not pages._built_grad_enabled
                or (v_mem is not pages._src_v_ref)
                or (_safe_tensor_version(v_mem) != pages._src_v_ver)
                or (bool(v_mem.is_leaf) != pages._src_v_is_leaf)
                or (v_mem.grad_fn != pages._src_v_grad_fn)
                or (pages.n_pages > 0 and not pages.v_sum.requires_grad)
            ):
                raise ValueError("Prebuilt pages/tree is detached or incompatible with trainable v_mem")
    if (
        not torch.equal(pages._snap_doc, doc_i)
        or not torch.equal(pages._snap_ev, ev_i)
        or not torch.equal(pages._snap_valid, val_b)
    ):
        raise ValueError("Prebuilt pages/tree visibility metadata (doc_id/event_id/valid) does not match current call")
    val_4d = val_b.unsqueeze(-1).unsqueeze(-1)
    k_cur = torch.where(val_4d, k_mem.detach().double(), 0.0)
    v_cur = torch.where(val_4d, v_mem.detach().double(), 0.0)
    if not torch.equal(pages._snap_k_valid, k_cur) or not torch.equal(pages._snap_v_valid, v_cur):
        raise ValueError("Prebuilt pages/tree k_mem/v_mem contents do not match current call")


def _verify_tree_binding(
    tree: CausalSummaryTree,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    doc_i: torch.Tensor,
    ev_i: torch.Tensor,
    val_b: torch.Tensor,
    *,
    n_fine: int,
    use_first_order: bool,
    low_rank: int | None,
) -> None:
    """Verify prebuilt `CausalSummaryTree` bound pages, scalar config, levels, seal & provenance (R3-5, R3-6, R4-4, R4-5!)."""
    if (
        tree.pages is not tree._orig_pages_ref
        or int(tree.branch_factor) != int(tree._orig_branch_factor)
        or int(tree.depth) != int(tree._orig_depth)
        or len(tree.levels) != int(tree._orig_depth) + 1
    ):
        raise ValueError("Prebuilt CausalSummaryTree pages reference, branch_factor, or depth was mutated after construction")
    _verify_page_table_binding(
        tree.pages, k_mem, v_mem, doc_i, ev_i, val_b,
        n_fine=n_fine, use_first_order=use_first_order, low_rank=low_rank,
    )
    if _compute_tree_digest(tree) != tree._tree_digest:
        raise ValueError("Prebuilt CausalSummaryTree level summaries or metadata were mutated after construction")
    if _collect_tree_provenance(tree) != tree._diff_provenance:
        raise ValueError("Prebuilt CausalSummaryTree differentiable level fields were replaced or detached after construction")
    if torch.is_grad_enabled() and (k_mem.requires_grad or v_mem.requires_grad):
        if not tree._built_grad_enabled:
            raise ValueError("Prebuilt CausalSummaryTree was built under no_grad() and is detached from autograd")
        for lv in tree.levels:
            if lv.n_nodes > 0:
                if k_mem.requires_grad and not lv.k_bar.requires_grad:
                    raise ValueError("Prebuilt CausalSummaryTree level k_bar is detached from k_mem")
                if v_mem.requires_grad and not lv.v_sum.requires_grad:
                    raise ValueError("Prebuilt CausalSummaryTree level v_sum is detached from v_mem")


def build_causal_tree_diff(
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    n_fine: int = 0,
    page_size: int = 16,
    tile_size: int = 4,
    branch_factor: int = 4,
    use_first_order: bool = False,
    low_rank: int | None = None,
) -> CausalSummaryTree:
    """Build bottom-up `B`-ary causal summary tree using exact Lean `hierarchical_partition_conservation`."""
    bf = int(branch_factor)
    if bf < 2:
        raise ValueError(f"branch_factor must be >= 2, got {bf}")

    pages = build_causal_pages_diff(
        k_mem, v_mem, doc_id, event_id, valid,
        n_fine=n_fine, page_size=page_size, tile_size=tile_size,
        use_first_order=use_first_order, low_rank=low_rank,
        _keep_raw_cov=bool(use_first_order),
    )
    b, k_r, n_p = pages.w.shape
    d_m = k_mem.size(-1)
    dev = k_mem.device

    lvl0 = TreeLevel(
        n_nodes=n_p,
        w=pages.w, k_bar=pages.k_bar, v_sum=pages.v_sum, r_ball=pages.r_ball,
        k_lo=pages.k_lo, k_hi=pages.k_hi, v_norm_max=pages.v_norm_max, k_norm_max=pages.k_norm_max,
        cov_b=pages.cov_b, cov_a=pages.cov_a, cov_eta=pages.cov_eta,
        has_valid=pages.has_valid, doc_uniform=pages.doc_uniform, struct_uniform=pages.struct_uniform,
        doc_min=pages.doc_min, doc_max=pages.doc_max, ev_min=pages.ev_min, ev_max=pages.ev_max,
        pos_min=pages.pos_min, pos_max=pages.pos_max,
        struct_pos_min=pages.struct_pos_min, struct_pos_max=pages.struct_pos_max,
        is_fine_node=pages.is_fine_page, has_fine_node=pages.is_fine_page,
        child_start=torch.arange(n_p, dtype=torch.int64, device=dev),
        child_count=torch.ones(n_p, dtype=torch.int64, device=dev),
        cov_b_shards=pages.cov_b_shards, cov_a_shards=pages.cov_a_shards,
        cov_b_grid=pages.cov_b_grid,
    )
    levels: list[TreeLevel] = [lvl0]
    cur = lvl0
    cur_raw_cov_shards = pages._raw_cov_shards
    cur_cov_grid = pages.cov_b_grid
    cur_c_err = pages.c_build_err
    cur_k_span_q_shards = pages._k_span_q_shards
    cur_k_span_ok = pages._k_span_ok
    cur_v_span_q_shards = pages._v_span_q_shards
    cur_v_span_ok = pages._v_span_ok
    tot_svd = pages.svd_calls
    built_grad = torch.is_grad_enabled()
    low_rank_i = None if low_rank is None else int(low_rank)

    with _autocast_disabled(dev):
        while cur.n_nodes > 1:
            n_ch = cur.n_nodes
            n_par = (n_ch + bf - 1) // bf
            pad = n_par * bf - n_ch
            ch_exists = torch.arange(n_par * bf, device=dev) < n_ch
            ch_exists_g = ch_exists.reshape(1, n_par, bf)  # [1, n_par, bf]

            def _pad_grp(t: torch.Tensor, dim: int, val: Any) -> torch.Tensor:
                if pad > 0:
                    if t.dtype == torch.int64:
                        p_shape = list(t.shape)
                        p_shape[dim] = pad
                        t = torch.cat((t, torch.full(p_shape, val, dtype=torch.int64, device=t.device)), dim=dim)
                    else:
                        ndim = t.ndim
                        p_spec = [0] * (2 * ndim)
                        p_spec[2 * (ndim - 1 - dim) + 1] = pad
                        t = F.pad(t, tuple(p_spec), value=val)
                new_shape = list(t.shape)
                new_shape[dim:dim + 1] = [n_par, bf]
                return t.reshape(new_shape)

            w_g = _pad_grp(cur.w, 2, 0.0)            # [B, K, n_par, bf]
            kb_g = _pad_grp(cur.k_bar, 2, 0.0)       # [B, K, n_par, bf, d]
            vs_g = _pad_grp(cur.v_sum, 2, 0.0)       # [B, K, n_par, bf, d]
            rb_g = _pad_grp(cur.r_ball, 2, 0.0)      # [B, K, n_par, bf]
            klo_g = _pad_grp(cur.k_lo, 2, _INF_BOX)  # [B, K, n_par, bf, d]
            khi_g = _pad_grp(cur.k_hi, 2, -_INF_BOX)
            vn_g = _pad_grp(cur.v_norm_max, 2, 0.0)
            kn_g = _pad_grp(cur.k_norm_max, 2, 0.0)

            hv_g = _pad_grp(cur.has_valid, 1, False) & ch_exists_g
            su_g = _pad_grp(cur.struct_uniform, 1, True)
            dmin_g = _pad_grp(cur.doc_min, 1, _I64_MAX)
            dmax_g = _pad_grp(cur.doc_max, 1, _I64_MIN)
            emin_g = _pad_grp(cur.ev_min, 1, _I64_MAX)
            emax_g = _pad_grp(cur.ev_max, 1, _I64_MIN)
            pmin_g = _pad_grp(cur.pos_min, 1, _I64_MAX)
            pmax_g = _pad_grp(cur.pos_max, 1, _I64_MIN)
            spmin_g = _pad_grp(cur.struct_pos_min, 1, _I64_MAX)
            spmax_g = _pad_grp(cur.struct_pos_max, 1, _I64_MIN)
            if_g = _pad_grp(cur.is_fine_node, 1, False)
            hf_g = _pad_grp(cur.has_fine_node, 1, False)

            has_valid = hv_g.any(dim=-1)
            # Structural doc/event/seg boundaries over ALL existing children `ch_exists_g` (independent of `valid` -> R3-7(A)!)
            doc_min = torch.where(ch_exists_g, dmin_g, torch.full_like(dmin_g, _I64_MAX)).amin(dim=-1)
            doc_max = torch.where(ch_exists_g, dmax_g, torch.full_like(dmax_g, _I64_MIN)).amax(dim=-1)
            all_ch_su = torch.where(ch_exists_g, su_g, torch.ones_like(su_g)).all(dim=-1)
            all_ch_fine = torch.where(ch_exists_g, if_g, torch.ones_like(if_g)).all(dim=-1)
            all_ch_rail = torch.where(ch_exists_g, ~hf_g, torch.ones_like(hf_g)).all(dim=-1)
            same_seg = all_ch_fine | all_ch_rail
            is_fine_node = ch_exists_g.any(dim=-1) & all_ch_fine
            has_fine_node = (ch_exists_g & hf_g).any(dim=-1)
            struct_uniform_raw = ch_exists_g.any(dim=-1) & all_ch_su & same_seg & (doc_min == doc_max)
            doc_uniform_raw = has_valid & struct_uniform_raw

            ev_min = torch.where(ch_exists_g, emin_g, torch.full_like(emin_g, _I64_MAX)).amin(dim=-1)
            ev_max = torch.where(ch_exists_g, emax_g, torch.full_like(emax_g, _I64_MIN)).amax(dim=-1)
            pos_min = torch.where(hv_g, pmin_g, torch.full_like(pmin_g, _I64_MAX)).amin(dim=-1)
            pos_max = torch.where(hv_g, pmax_g, torch.full_like(pmax_g, _I64_MIN)).amax(dim=-1)
            rail_ch_ex = ch_exists_g & (~if_g)
            has_rail_ex = rail_ch_ex.any(dim=-1)
            struct_pos_min = torch.where(has_rail_ex, torch.where(rail_ch_ex, spmin_g, torch.full_like(spmin_g, _I64_MAX)).amin(dim=-1), torch.full_like(pos_min, -1))
            struct_pos_max = torch.where(has_rail_ex, torch.where(rail_ch_ex, spmax_g, torch.full_like(spmax_g, _I64_MIN)).amax(dim=-1), torch.full_like(pos_max, -1))

            w_par = torch.where(hv_g.unsqueeze(1), w_g, torch.zeros_like(w_g)).sum(dim=-1)  # [B, K, n_par]
            w_safe = w_par.clamp_min(1.0)
            with torch.no_grad():
                v_norm_max = torch.where(hv_g.unsqueeze(1), vn_g, torch.zeros_like(vn_g)).amax(dim=-1)
                k_norm_max = torch.where(hv_g.unsqueeze(1), kn_g, torch.zeros_like(kn_g)).amax(dim=-1)
            vsum_safe_p, cov_safe_p = _check_summary_overflow_safe(w_par, v_norm_max, k_norm_max, k_norm_max, use_first_order)
            safe_p_k = (cov_safe_p if use_first_order else vsum_safe_p).all(dim=1)
            struct_uniform = struct_uniform_raw & ((~has_valid) | safe_p_k)
            doc_uniform = doc_uniform_raw & safe_p_k

            sum_ok = doc_uniform.unsqueeze(1)  # [B, 1, n_par]
            sum_ok_e = sum_ok.unsqueeze(-1)
            ch_act = hv_g.unsqueeze(1) & sum_ok.unsqueeze(-1)  # [B, 1, n_par, bf]
            ch_act_e = ch_act.unsqueeze(-1)

            # Convex combination `sum (W_c / W_par) * kBar_c` — NEVER overflows finite keys (fixes B13!)
            w_frac = torch.where(ch_act, w_g / w_safe.unsqueeze(-1), torch.zeros_like(w_g))
            kb_par_raw = (w_frac.unsqueeze(-1) * torch.where(ch_act_e, kb_g, torch.zeros_like(kb_g))).sum(dim=-2)
            k_bar = torch.where(sum_ok_e, kb_par_raw, torch.zeros_like(kb_par_raw))
            v_sum = torch.where(sum_ok_e, torch.where(ch_act_e, vs_g, torch.zeros_like(vs_g)).sum(dim=-2), torch.zeros_like(kb_par_raw))

            with torch.no_grad():
                dk_ch = torch.where(ch_act_e, kb_g.detach() - k_bar.detach().unsqueeze(-2), torch.zeros_like(kb_g))
                r_cand = rb_g.detach() + _safe_l2_norm(dk_ch, dim=-1, keepdim=False)
                r_raw = torch.where(ch_act, r_cand, torch.zeros_like(r_cand)).amax(dim=-1)
                r_err = (2.0 * d_m + 16.0) * (1.0 + math.log2(max(2, bf))) * _U64 * k_norm_max
                r_sub = torch.where(k_norm_max > 0.0, torch.full_like(k_norm_max, 4.0 * math.sqrt(float(d_m)) * _SUB64), torch.zeros_like(k_norm_max))
                r_out = r_raw * (1.0 + (d_m + 8.0) * _U64) + r_err + r_sub
                r_ball = torch.where(sum_ok & (w_par > 1.0), r_out, torch.zeros_like(r_out))
                k_lo = torch.where(sum_ok_e, torch.where(ch_act_e, klo_g, torch.full_like(klo_g, _INF_BOX)).amin(dim=-2), torch.zeros_like(k_bar))
                k_hi = torch.where(sum_ok_e, torch.where(ch_act_e, khi_g, torch.full_like(khi_g, -_INF_BOX)).amax(dim=-2), torch.zeros_like(k_bar))

            cov_b = cov_a = cov_eta = None
            cov_b_shards = cov_a_shards = None
            par_cov_grid: tuple[int, int, int, int, int, tuple[int, ...]] | None = None
            next_raw_cov_shards = next_c_err = None
            next_k_span_q_shards: tuple[torch.Tensor, ...] | None = None
            next_k_span_ok: torch.Tensor | None = None
            next_v_span_q_shards: tuple[torch.Tensor, ...] | None = None
            next_v_span_ok: torch.Tensor | None = None
            if use_first_order and cur_raw_cov_shards is not None and cur_c_err is not None and cur_cov_grid is not None:
                ce_g = _pad_grp(cur_c_err, 2, 0.0)
                dk_par = torch.where(ch_act_e, kb_g - k_bar.unsqueeze(-2), torch.zeros_like(kb_g))
                vs_act = torch.where(ch_act_e, vs_g, torch.zeros_like(vs_g))
                v_bar_p = v_sum / w_safe.unsqueeze(-1)
                dv_par_cov = torch.where(ch_act_e, vs_act - w_g.unsqueeze(-1) * v_bar_p.unsqueeze(-2), torch.zeros_like(vs_act))
                act_cov_p = sum_ok & (w_par > 1.0)

                # Size parent shards using exact worst-case working unit (fixes R6-5(A) AND R6-5(B)!)
                per_par_u = (
                    max(d_m * d_m, bf * (low_rank_i + 2) * d_m)
                    if (low_rank_i is not None and low_rank_i < d_m)
                    else d_m * d_m
                )
                _, b_step_p, k_step_p, par_p_offs, par_cov_grid = _compute_temporal_cov_grid(
                    b, k_r, n_par, d_m, per_p_unit=per_par_u,
                )
                par_n_pt, n_bt_p, n_kt_p, _, _, _ = par_cov_grid
                ch_n_pt, _, _, _, _, ch_p_offs = cur_cov_grid

                # Zero-`slice_backward`, `<= 4 MiB` 3D `(p, b, k)`-tiled parent covariance merge (R4-8, R4-9, R6-5(A/B)!)
                par_raw_shards: tuple[torch.Tensor, ...] = _TreeMergeCovShardedFn.apply(
                    dv_par_cov, dk_par, ch_act, act_cov_p, bf, n_ch, cur_cov_grid, par_cov_grid, *cur_raw_cov_shards,
                )
                with torch.no_grad():
                    # Stream `c_ch_frob` from child `(pt, bt, kt)` shards (ZERO monolithic child cov allocation!)
                    c_ch_frob_flat = torch.zeros((b, k_r, n_par * bf), dtype=torch.float64, device=dev)
                    for ci in range(ch_n_pt):
                        sc0, sc1 = ch_p_offs[ci], ch_p_offs[ci + 1]
                        for bt in range(n_bt_p):
                            b0 = bt * b_step_p
                            b1 = min(b, b0 + b_step_p)
                            for kt in range(n_kt_p):
                                k0 = kt * k_step_p
                                k1 = min(k_r, k0 + k_step_p)
                                sh_t = cur_raw_cov_shards[(ci * n_bt_p + bt) * n_kt_p + kt]
                                c_ch_frob_flat[b0:b1, k0:k1, sc0:sc1] = _safe_l2_norm(
                                    sh_t.detach().flatten(-2), dim=-1, keepdim=False,
                                )
                    c_ch_frob = torch.where(ch_act, c_ch_frob_flat.reshape(b, k_r, n_par, bf), torch.zeros((1,), dtype=torch.float64, device=dev)).sum(dim=-1)
                    v_ch_n = _safe_l2_norm(vs_act.detach(), dim=-1, keepdim=False)
                    kb_ch_n = _safe_l2_norm(kb_g.detach(), dim=-1, keepdim=False)
                    kb_p_n = _safe_l2_norm(k_bar.detach(), dim=-1, keepdim=False).unsqueeze(-1)
                    shift_mag = (v_ch_n * (kb_ch_n + kb_p_n)).sum(dim=-1)
                    cov_sub_p = torch.where(
                        (v_norm_max > 0.0) & (k_norm_max > 0.0),
                        4.0 * float(d_m * d_m) * w_par * _SUB64 * (1.0 + v_norm_max + k_norm_max),
                        torch.zeros_like(w_par),
                    )
                    next_c_err = torch.where(
                        act_cov_p,
                        torch.where(ch_act, ce_g, torch.zeros_like(ce_g)).sum(dim=-1)
                        + 16.0 * (d_m + 4.0) * _U64 * (c_ch_frob + shift_mag + w_par * v_norm_max * k_norm_max)
                        + cov_sub_p,
                        torch.zeros_like(w_par),
                    )
                next_raw_cov_shards = par_raw_shards

                if low_rank_i is not None and low_rank_i < d_m:
                    r_eff = low_rank_i
                    n_act_ch = ch_act.to(torch.int64).sum(dim=-1)  # [B, 1, n_par]
                    single_ch_p = act_cov_p & (n_act_ch == 1)
                    small_w_p = act_cov_p & (~single_ch_p) & (w_par <= float(r_eff + 1))

                    # Prepare child exact factor shards aligned to parent `(pt, bt, kt)` shards for R4-6(A/B)!
                    cur_b_all = cur.cov_b_shards
                    cur_a_all = cur.cov_a_shards
                    cur_eta_g = _pad_grp(cur.cov_eta, 2, 0.0) if cur.cov_eta is not None else torch.zeros_like(ce_g)

                    par_lens = tuple(par_p_offs[pt + 1] - par_p_offs[pt] for pt in range(par_n_pt))
                    if len(par_raw_shards) == 1:
                        vs_sh_t: tuple[torch.Tensor, ...] = (vs_act,)
                        dk_sh_t: tuple[torch.Tensor, ...] = (dk_par,)
                        wg_sh_t: tuple[torch.Tensor, ...] = (w_g,)
                    elif n_bt_p == 1 and n_kt_p == 1:
                        vs_sh_t = _SplitDim2NoSliceBwdFn.apply(vs_act, par_lens)
                        dk_sh_t = _SplitDim2NoSliceBwdFn.apply(dk_par, par_lens)
                        wg_sh_t = _SplitDim2NoSliceBwdFn.apply(w_g, par_lens)
                    else:
                        vs_sh_t = _SplitGrid3DNoSliceBwdFn.apply(vs_act, par_p_offs, b_step_p, k_step_p)
                        dk_sh_t = _SplitGrid3DNoSliceBwdFn.apply(dk_par, par_p_offs, b_step_p, k_step_p)
                        wg_sh_t = _SplitGrid3DNoSliceBwdFn.apply(w_g, par_p_offs, b_step_p, k_step_p)

                    def _extract_ch_grp_for_par_shards(
                        ch_shards: tuple[torch.Tensor, ...] | None,
                    ) -> list[torch.Tensor] | None:
                        if ch_shards is None:
                            return None
                        d1, d2 = int(ch_shards[0].size(-2)), int(ch_shards[0].size(-1))
                        if len(ch_shards) == 1 and len(par_raw_shards) == 1:
                            return [_pad_grp(ch_shards[0], 2, 0.0)]
                        p_c_bounds = [0]
                        for ln in par_lens:
                            p_c_bounds.append(min(n_ch, p_c_bounds[-1] + ln * bf))
                        out_grps: list[torch.Tensor | None] = [None] * (par_n_pt * n_bt_p * n_kt_p)
                        for bt in range(n_bt_p):
                            b0 = bt * b_step_p
                            b1 = min(b, b0 + b_step_p)
                            b_sub = b1 - b0
                            for kt in range(n_kt_p):
                                k0 = kt * k_step_p
                                k1 = min(k_r, k0 + k_step_p)
                                k_sub = k1 - k0
                                p_buckets: list[list[torch.Tensor]] = [[] for _ in range(par_n_pt)]
                                pi_cur = 0
                                for ci in range(ch_n_pt):
                                    sh = ch_shards[(ci * n_bt_p + bt) * n_kt_p + kt]
                                    sc0, sc1 = ch_p_offs[ci], ch_p_offs[ci + 1]
                                    while pi_cur < par_n_pt and p_c_bounds[pi_cur + 1] <= sc0:
                                        pi_cur += 1
                                    cuts = [sc0]
                                    target_pis: list[int] = []
                                    pj = pi_cur
                                    while pj < par_n_pt and p_c_bounds[pj] < sc1:
                                        hi = min(sc1, p_c_bounds[pj + 1])
                                        if hi > cuts[-1]:
                                            cuts.append(hi)
                                            target_pis.append(pj)
                                        if p_c_bounds[pj + 1] <= sc1:
                                            pj += 1
                                        else:
                                            break
                                    sub_lens = tuple(cuts[j + 1] - cuts[j] for j in range(len(cuts) - 1))
                                    if len(sub_lens) == 1:
                                        pieces: tuple[torch.Tensor, ...] = (sh,)
                                    elif sh.requires_grad:
                                        pieces = _SplitDim2NoSliceBwdFn.apply(sh, sub_lens)
                                    else:
                                        pieces = torch.split(sh, sub_lens, dim=2)
                                    for pj_dst, piece in zip(target_pis, pieces):
                                        p_buckets[pj_dst].append(piece)
                                for pi, ln in enumerate(par_lens):
                                    c0, c1 = p_c_bounds[pi], p_c_bounds[pi + 1]
                                    p_pieces = p_buckets[pi]
                                    cat_c = p_pieces[0] if len(p_pieces) == 1 else torch.cat(p_pieces, dim=2)
                                    pad_c = ln * bf - (c1 - c0)
                                    if pad_c > 0:
                                        cat_c = F.pad(cat_c, (0, 0, 0, 0, 0, pad_c), value=0.0)
                                    out_grps[(pi * n_bt_p + bt) * n_kt_p + kt] = cat_c.reshape(b_sub, k_sub, ln, bf, d1, d2)
                        return [g for g in out_grps if g is not None]

                    ch_b_grps = _extract_ch_grp_for_par_shards(cur_b_all)
                    ch_a_grps = _extract_ch_grp_for_par_shards(cur_a_all)
                    ch_ks_grps = _extract_ch_grp_for_par_shards(cur_k_span_q_shards)
                    ch_vs_grps = _extract_ch_grp_for_par_shards(cur_v_span_q_shards)
                    with torch.no_grad():
                        v_bar_ch_det = vs_act.detach() / w_g.detach().clamp_min(1.0).unsqueeze(-1)
                        v_bar_p_det = v_sum.detach() / w_par.detach().clamp_min(1.0).unsqueeze(-1)
                        dv_par_raw = torch.where(ch_act_e, v_bar_ch_det - v_bar_p_det.unsqueeze(-2), torch.zeros_like(vs_act))
                        kb_ch_lo = torch.where(ch_act_e, kb_g.detach(), torch.full_like(kb_g, _INF_BOX)).amin(dim=-2)
                        kb_ch_hi = torch.where(ch_act_e, kb_g.detach(), torch.full_like(kb_g, -_INF_BOX)).amax(dim=-2)
                        vb_ch_lo = torch.where(ch_act_e, v_bar_ch_det, torch.full_like(v_bar_ch_det, _INF_BOX)).amin(dim=-2)
                        vb_ch_hi = torch.where(ch_act_e, v_bar_ch_det, torch.full_like(v_bar_ch_det, -_INF_BOX)).amax(dim=-2)
                        k_ch_const = (kb_ch_hi == kb_ch_lo).all(dim=-1)
                        v_ch_const = (vb_ch_hi == vb_ch_lo).all(dim=-1)
                        dk_par_hint_det = torch.where((act_cov_p & (~single_ch_p) & (~k_ch_const)).unsqueeze(-1).unsqueeze(-1), dk_par.detach(), torch.zeros_like(dk_par))
                        dv_par_det = torch.where((act_cov_p & (~single_ch_p) & (~v_ch_const)).unsqueeze(-1).unsqueeze(-1), dv_par_raw, torch.zeros_like(dv_par_raw))
                        if cur_k_span_ok is not None:
                            all_ch_k_ok = torch.where(ch_act, _pad_grp(cur_k_span_ok, 2, True), torch.ones((1,), dtype=torch.bool, device=dev)).all(dim=-1)
                        else:
                            all_ch_k_ok = torch.zeros((b, k_r, n_par), dtype=torch.bool, device=dev)
                        if cur_v_span_ok is not None:
                            all_ch_v_ok = torch.where(ch_act, _pad_grp(cur_v_span_ok, 2, True), torch.ones((1,), dtype=torch.bool, device=dev)).all(dim=-1)
                        else:
                            all_ch_v_ok = torch.zeros((b, k_r, n_par), dtype=torch.bool, device=dev)

                    b_sh_p: list[torch.Tensor] = []
                    a_sh_p: list[torch.Tensor] = []
                    cov_eta = torch.zeros((b, k_r, n_par), dtype=torch.float64, device=dev)
                    par_ks_list: list[torch.Tensor] = []
                    par_vs_list: list[torch.Tensor] = []
                    if n_par > 1:
                        next_k_span_ok = torch.zeros((b, k_r, n_par), dtype=torch.bool, device=dev)
                        next_v_span_ok = torch.zeros((b, k_r, n_par), dtype=torch.bool, device=dev)
                    sh_i = 0
                    for pt in range(par_n_pt):
                        p0, p1 = par_p_offs[pt], par_p_offs[pt + 1]
                        ln = p1 - p0
                        for bt in range(n_bt_p):
                            b0 = bt * b_step_p
                            b1 = min(b, b0 + b_step_p)
                            b_sub = b1 - b0
                            for kt in range(n_kt_p):
                                k0 = kt * k_step_p
                                k1 = min(k_r, k0 + k_step_p)
                                k_sub = k1 - k0
                                sh_c = par_raw_shards[sh_i]
                                vs_sl = vs_sh_t[sh_i]
                                dk_sl = dk_sh_t[sh_i]
                                wg_sl = wg_sh_t[sh_i]
                                cb_g_sl = None if ch_b_grps is None else ch_b_grps[sh_i]
                                ca_g_sl = None if ch_a_grps is None else ch_a_grps[sh_i]
                                cks_sl = None if ch_ks_grps is None else ch_ks_grps[sh_i]
                                cvs_sl = None if ch_vs_grps is None else ch_vs_grps[sh_i]
                                sh_i += 1
                                act_sl = act_cov_p[b0:b1, k0:k1, p0:p1]
                                ca_sl_m = ch_act[b0:b1, :, p0:p1]
                                sc_sl = single_ch_p[b0:b1, k0:k1, p0:p1]
                                sw_sl = small_w_p[b0:b1, k0:k1, p0:p1]
                                ce_sl = next_c_err[b0:b1, k0:k1, p0:p1]
                                eta_ch_sl = cur_eta_g[b0:b1, k0:k1, p0:p1]
                                k_ok_sl = all_ch_k_ok[b0:b1, k0:k1, p0:p1]
                                v_ok_sl = all_ch_v_ok[b0:b1, k0:k1, p0:p1]
                                dk_h_par_sl = dk_par_hint_det[b0:b1, k0:k1, p0:p1]
                                dv_sl = dv_par_det[b0:b1, k0:k1, p0:p1]

                                b_res = torch.zeros((b_sub, k_sub, ln, d_m, r_eff), dtype=torch.float64, device=dev)
                                a_res = torch.zeros((b_sub, k_sub, ln, d_m, r_eff), dtype=torch.float64, device=dev)
                                eta_res = torch.zeros((b_sub, k_sub, ln), dtype=torch.float64, device=dev)

                                # Case 1: Single nonempty child -> exact direct inheritance (fixes R4-6(A)!)
                                if cb_g_sl is not None and ca_g_sl is not None and bool(sc_sl.any().item()):
                                    c_only = ca_sl_m.to(torch.int64).argmax(dim=-1)  # [b_sub, 1, ln]
                                    c_idx_e = c_only.expand(b_sub, k_sub, ln).unsqueeze(-1)
                                    c_idx_dr = c_idx_e.unsqueeze(-1).unsqueeze(-1).expand(b_sub, k_sub, ln, 1, d_m, r_eff)
                                    b_inh = cb_g_sl.gather(3, c_idx_dr).squeeze(3)
                                    a_inh = ca_g_sl.gather(3, c_idx_dr).squeeze(3)
                                    eta_inh = eta_ch_sl.gather(3, c_idx_e).squeeze(3)
                                    m_sc = sc_sl.unsqueeze(-1).unsqueeze(-1)
                                    b_res = torch.where(m_sc, b_inh, b_res)
                                    a_res = torch.where(m_sc, a_inh, a_res)
                                    eta_res = torch.where(sc_sl, eta_inh, eta_res)

                                # Case 2: Multi-child parent with total `W_par <= r_eff + 1` -> exact algebraic merge (fixes R4-6(A)!)
                                if cb_g_sl is not None and ca_g_sl is not None and bool(sw_sl.any().item()):
                                    b_alg_p, a_alg_p = _exact_tree_merge_low_rank_factors(
                                        wg_sl, vs_sl, dk_sl, ca_sl_m, cb_g_sl, ca_g_sl, r_eff,
                                    )
                                    m_sw = sw_sl.unsqueeze(-1).unsqueeze(-1)
                                    b_res = torch.where(m_sw, b_alg_p, b_res)
                                    a_res = torch.where(m_sw, a_alg_p, a_res)
                                    eta_res = torch.where(sw_sl, ce_sl, eta_res)

                                # Build exact centered-key and centered-value span candidates (fixes R5-5 & R6-1 for internal nodes!)
                                with torch.no_grad():
                                    if cks_sl is not None:
                                        ck_flat = torch.where(ca_sl_m[..., None, None], cks_sl, 0.0).reshape(b_sub, k_sub, ln, bf * r_eff, d_m)
                                        dk_h = torch.cat((dk_h_par_sl, ck_flat), dim=-2)
                                    else:
                                        dk_h = dk_h_par_sl
                                    if cvs_sl is not None:
                                        cv_flat = torch.where(ca_sl_m[..., None, None], cvs_sl, 0.0).reshape(b_sub, k_sub, ln, bf * r_eff, d_m)
                                        dv_h = torch.cat((dv_sl, cv_flat), dim=-2)
                                    else:
                                        dv_h = dv_sl

                                # Case 3: Remaining active parents -> zero-SVD joint rank-deficient check (R6-1!) + active-only SVD (Adv D)!
                                svd_rem = act_sl & (~sc_sl) & (~sw_sl)
                                if bool(svd_rem.any().item()):
                                    b_svd_p, a_svd_p, eta_svd_p, n_sv = _factorize_cov_diff(
                                        sh_c, r_eff, c_build_err=ce_sl, active_mask=svd_rem,
                                        dk_hint=dk_h, v_hint=dv_h, dk_hint_ok=k_ok_sl, v_hint_ok=v_ok_sl,
                                    )
                                    m_rem = svd_rem.unsqueeze(-1).unsqueeze(-1)
                                    b_res = torch.where(m_rem, b_svd_p, b_res)
                                    assert a_svd_p is not None
                                    a_res = torch.where(m_rem, a_svd_p, a_res)
                                    eta_res = torch.where(svd_rem, eta_svd_p, eta_res)
                                    tot_svd += n_sv

                                if n_par > 1:
                                    with torch.no_grad():
                                        n_vk = dk_h.size(-2)
                                        qk_p, okk_p, _ = _zero_svd_gram_schmidt_basis(dk_h.reshape(b_sub * k_sub * ln, n_vk, d_m), r_eff, allow_zero=True)
                                        n_vv = dv_h.size(-2)
                                        qv_p, okv_p, _ = _zero_svd_gram_schmidt_basis(dv_h.reshape(b_sub * k_sub * ln, n_vv, d_m), r_eff, allow_zero=True)
                                        par_ks_list.append(qk_p.reshape(b_sub, k_sub, ln, d_m, r_eff).transpose(-2, -1).contiguous())
                                        assert next_k_span_ok is not None and next_v_span_ok is not None
                                        next_k_span_ok[b0:b1, k0:k1, p0:p1] = k_ok_sl & okk_p.reshape(b_sub, k_sub, ln)
                                        par_vs_list.append(qv_p.reshape(b_sub, k_sub, ln, d_m, r_eff).transpose(-2, -1).contiguous())
                                        next_v_span_ok[b0:b1, k0:k1, p0:p1] = v_ok_sl & okv_p.reshape(b_sub, k_sub, ln)

                                b_sh_p.append(b_res); a_sh_p.append(a_res)
                                cov_eta[b0:b1, k0:k1, p0:p1] = eta_res

                    cov_b_shards = tuple(b_sh_p)
                    cov_a_shards = tuple(a_sh_p)
                    if n_par > 1:
                        next_k_span_q_shards = tuple(par_ks_list)
                        next_v_span_q_shards = tuple(par_vs_list)
                else:
                    cov_b_shards = par_raw_shards
                    cov_a_shards = None
                    cov_eta = torch.where(act_cov_p, next_c_err, torch.zeros_like(next_c_err))

                cov_b = cov_b_shards[0] if (cov_b_shards is not None and len(cov_b_shards) == 1) else None
                cov_a = cov_a_shards[0] if (cov_a_shards is not None and len(cov_a_shards) == 1) else None

            c_starts = torch.arange(n_par, dtype=torch.int64, device=dev) * bf
            c_counts = (n_ch - c_starts).clamp(min=0, max=bf)
            nxt = TreeLevel(
                n_nodes=n_par, w=w_par, k_bar=k_bar, v_sum=v_sum, r_ball=r_ball,
                k_lo=k_lo, k_hi=k_hi, v_norm_max=v_norm_max, k_norm_max=k_norm_max,
                cov_b=cov_b, cov_a=cov_a, cov_eta=cov_eta,
                has_valid=has_valid, doc_uniform=doc_uniform, struct_uniform=struct_uniform,
                doc_min=doc_min, doc_max=doc_max, ev_min=ev_min, ev_max=ev_max,
                pos_min=pos_min, pos_max=pos_max,
                struct_pos_min=struct_pos_min, struct_pos_max=struct_pos_max,
                is_fine_node=is_fine_node, has_fine_node=has_fine_node,
                child_start=c_starts, child_count=c_counts,
                cov_b_shards=cov_b_shards, cov_a_shards=cov_a_shards,
                cov_b_grid=par_cov_grid,
            )
            levels.append(nxt)
            cur = nxt
            cur_raw_cov_shards = next_raw_cov_shards
            cur_cov_grid = par_cov_grid
            cur_c_err = next_c_err
            cur_k_span_q_shards = next_k_span_q_shards
            cur_k_span_ok = next_k_span_ok
            cur_v_span_q_shards = next_v_span_q_shards
            cur_v_span_ok = next_v_span_ok

    # Release raw_cov & span shards on pages to keep memory lean
    pages._raw_cov_shards = None
    pages._k_span_q_shards = None
    pages._k_span_ok = None
    pages._v_span_q_shards = None
    pages._v_span_ok = None
    depth_val = max(0, len(levels) - 1)
    tree_out = CausalSummaryTree(
        pages=pages, levels=levels, branch_factor=bf,
        depth=depth_val, svd_calls=tot_svd,
        _built_grad_enabled=built_grad, _tree_digest=b"",
        _orig_pages_ref=pages, _orig_branch_factor=bf, _orig_depth=depth_val,
    )
    tree_out._diff_provenance = _collect_tree_provenance(tree_out)
    tree_out._tree_digest = _compute_tree_digest(tree_out)
    return tree_out


# ---------------- 3. O(N)-Memory Segmented Prefix Scans (Fixes B8, B11 & B13) ----------------

def _segmented_scan_vec(x: torch.Tensor, run_id: torch.Tensor, op: str) -> torch.Tensor:
    """Vectorized Kogge-Stone segmented inclusive scan along dim 2 (`n_blk`), NO grad retention."""
    n_blk = x.size(2)
    if n_blk <= 1:
        return x
    rid = run_id.unsqueeze(1)  # [B, 1, n_blk]
    while rid.ndim < x.ndim:
        rid = rid.unsqueeze(-1)
    cur = x
    step = 1
    while step < n_blk:
        same = rid[:, :, step:] == rid[:, :, :-step]
        prev = cur[:, :, :-step]
        curr = cur[:, :, step:]
        if op == "add":
            merged = torch.where(same, curr + prev, curr)
        elif op == "min":
            merged = torch.where(same, torch.minimum(curr, prev), curr)
        elif op == "max":
            merged = torch.where(same, torch.maximum(curr, prev), curr)
        else:
            raise ValueError(op)
        cur = torch.cat((cur[:, :, :step], merged), dim=2)
        step <<= 1
    return cur


class _SegmentedAddScanFn(torch.autograd.Function):
    """`O(N)`-memory segmented inclusive sum scan along dim 2 (`run_id` `[B, n_blk]`).

    Saves ONLY `run_id` (`O(n_blk)` int64) — ZERO `O(N log N)` retained FP64 buffers (fixes B11!).
    Backward is a single reversed segmented sum scan (`O(N log N)` work, `O(N)` memory!).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, run_id: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(run_id)
        return _segmented_scan_vec(x, run_id, "add")

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (run_id,) = ctx.saved_tensors
        # Reverse inclusive sum over the same contiguous runs!
        g_rev = _segmented_scan_vec(grad_out.flip(2), run_id.flip(1), "add").flip(2)
        return g_rev, None


class _SegmentedMinMaxScanFn(torch.autograd.Function):
    """`O(N)`-memory segmented inclusive min/max scan along dim 2 (`run_id` `[B, n_blk]`).

    Saves ONLY a SINGLE `arg_idx` tensor (`O(N)` int64) instead of `log2(n_blk)` FP64 buffers (fixes B11!).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, run_id: torch.Tensor, is_max: bool) -> torch.Tensor:
        n_blk = x.size(2)
        idx = torch.arange(n_blk, dtype=torch.int64, device=x.device).view(1, 1, n_blk, *([1] * (x.ndim - 3))).expand_as(x)
        if n_blk <= 1:
            ctx.save_for_backward(idx)
            ctx.n_blk = n_blk
            return x.clone()
        rid = run_id.unsqueeze(1)
        while rid.ndim < x.ndim:
            rid = rid.unsqueeze(-1)
        cur_v = x
        cur_i = idx
        step = 1
        while step < n_blk:
            same = rid[:, :, step:] == rid[:, :, :-step]
            pv, cv = cur_v[:, :, :-step], cur_v[:, :, step:]
            pi, ci = cur_i[:, :, :-step], cur_i[:, :, step:]
            take_prev = same & ((pv > cv) if is_max else (pv < cv))
            cur_v = torch.cat((cur_v[:, :, :step], torch.where(take_prev, pv, cv)), dim=2)
            cur_i = torch.cat((cur_i[:, :, :step], torch.where(take_prev, pi, ci)), dim=2)
            step <<= 1
        ctx.save_for_backward(cur_i)
        ctx.n_blk = n_blk
        return cur_v

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (arg_idx,) = ctx.saved_tensors
        gx = torch.zeros_like(grad_out)
        gx.scatter_add_(2, arg_idx, grad_out)
        return gx, None, None


def _pa_combine(
    w_a: torch.Tensor, kb_a: torch.Tensor, v_a: torch.Tensor, b_a: torch.Tensor | None,
    w_b: torch.Tensor, kb_b: torch.Tensor, v_b: torch.Tensor, b_b: torch.Tensor | None,
    same: torch.Tensor,
    proj_p: torch.Tensor | None,
    cov_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Associative parallel-axis centered merge of disjoint state `A` followed by `B` (fixes B8 & B13!).

    - `w = w_a + w_b`
    - `kb = (w_a / w) * kb_a + (w_b / w) * kb_b` (convex combination -> NEVER overflows finite keys!)
    - `v = v_a + v_b`
    - `B = B_a + B_b + ((w_a / w) * v_b - (w_b / w) * v_a) @ (P^T (kb_b - kb_a))^T` (EXACT centered!)
    """
    a_act = same & (w_a > 0.0)
    b_act = w_b > 0.0
    both = a_act & b_act
    only_a = a_act & (~b_act)

    w_sum = w_a + w_b
    w_safe = torch.where(both, w_sum, torch.ones_like(w_sum))
    alpha = torch.where(both, w_b / w_safe, torch.zeros_like(w_sum))
    beta = torch.where(both, w_a / w_safe, torch.zeros_like(w_sum))

    w_out = torch.where(both, w_sum, torch.where(only_a, w_a, w_b))

    both_d = both.unsqueeze(-1)
    only_a_d = only_a.unsqueeze(-1)
    kb_merged = beta.unsqueeze(-1) * kb_a + alpha.unsqueeze(-1) * kb_b
    kb_out = torch.where(both_d, kb_merged, torch.where(only_a_d, kb_a, kb_b))
    v_out = torch.where(both_d, v_a + v_b, torch.where(only_a_d, v_a, v_b))

    if cov_mode == "none" or b_a is None or b_b is None:
        return w_out, kb_out, v_out, None

    # Guard parallel-axis shift against extreme FP64 overflow (`±1e308` keys/values) BEFORE matmul (fixes R2-9!)
    with torch.no_grad():
        kb_mx = torch.maximum(kb_a.detach().abs().amax(dim=-1), kb_b.detach().abs().amax(dim=-1))
        v_mx = torch.maximum(v_a.detach().abs().amax(dim=-1), v_b.detach().abs().amax(dim=-1))
        lkb = torch.where(kb_mx > 0.0, kb_mx.clamp_min(_SUB64).log(), torch.full_like(kb_mx, -1000.0))
        lv = torch.where(v_mx > 0.0, v_mx.clamp_min(_SUB64).log(), torch.full_like(v_mx, -1000.0))
        pa_ok = (kb_mx < 4e307) & (v_mx < 4e307) & ((lkb + lv) < 685.0)
    shift_ok_d = (both & pa_ok).unsqueeze(-1)
    dk = torch.where(shift_ok_d, kb_b - kb_a, torch.zeros_like(kb_b))  # [..., d]
    dv_w = torch.where(shift_ok_d, beta.unsqueeze(-1) * v_b - alpha.unsqueeze(-1) * v_a, torch.zeros_like(v_b))
    if cov_mode == "low_rank" and proj_p is not None:
        # proj_p: [1, 1, 1, C, d, r], dk: [B, K, S, C, d] -> dz: [B, K, S, C, r]
        dz = torch.matmul(dk.unsqueeze(-2), proj_p).squeeze(-2)
    else:
        dz = dk
    shift = torch.matmul(dv_w.unsqueeze(-1), dz.unsqueeze(-2))  # [..., d, r_or_d]
    both_m = both_d.unsqueeze(-1)
    only_a_m = only_a_d.unsqueeze(-1)
    b_out = torch.where(both_m, b_a + b_b + shift, torch.where(only_a_m, b_a, b_b))
    return w_out, kb_out, v_out, b_out


def _pa_scan_interval(
    w: torch.Tensor, kb: torch.Tensor, v: torch.Tensor, b_cov: torch.Tensor | None,
    run_id: torch.Tensor, proj_p: torch.Tensor | None, cov_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Kogge-Stone inclusive parallel-axis scan along dim 2 (`L` steps; `log2(L)` depth; zero `slice_backward`)."""
    n_len = w.size(2)
    if n_len <= 1:
        return w, kb, v, b_cov
    rid = run_id.unsqueeze(1).unsqueeze(-1)  # [B, 1, L, 1]
    cw, ckb, cv, cb = w, kb, v, b_cov
    step = 1
    while step < n_len:
        rem = n_len - step
        same = rid[:, :, step:] == rid[:, :, :-step]
        w_head, w_r = torch.split(cw, [step, rem], dim=2)
        w_l, _ = torch.split(cw, [rem, step], dim=2)
        kb_head, kb_r = torch.split(ckb, [step, rem], dim=2)
        kb_l, _ = torch.split(ckb, [rem, step], dim=2)
        v_head, v_r = torch.split(cv, [step, rem], dim=2)
        v_l, _ = torch.split(cv, [rem, step], dim=2)
        if cb is not None:
            b_head, b_r = torch.split(cb, [step, rem], dim=2)
            b_l, _ = torch.split(cb, [rem, step], dim=2)
        else:
            b_head = b_l = b_r = None
        mw, mkb, mv, mb = _pa_combine(w_l, kb_l, v_l, b_l, w_r, kb_r, v_r, b_r, same, proj_p, cov_mode)
        cw = torch.cat((w_head, mw), dim=2)
        ckb = torch.cat((kb_head, mkb), dim=2)
        cv = torch.cat((v_head, mv), dim=2)
        if cb is not None and mb is not None and b_head is not None:
            cb = torch.cat((b_head, mb), dim=2)
        step <<= 1
    return cw, ckb, cv, cb


class _ParallelAxisCenterScanFn(torch.autograd.Function):
    """`O(N)`-memory, `O(N log N)`-work, 2-level super-block parallel-axis centered scan (fixes B8, B11, B13!).

    Divides `n_blk` into `n_sb = ceil(n_blk / sb)` super-blocks of size `sb = ceil(sqrt(n_blk))`:
      - Forward saves ONLY the raw inputs + `n_sb` (`= O(sqrt(n_blk))`) super-block carry summaries
        -> strictly **`O(N)` memory** (ZERO `O(N log N)` retained scan buffers!).
      - Backward recomputes each super-block locally (`O(sb log sb)` memory = `O(sqrt(n_blk) log n_blk)` << `O(n_blk)`!),
        propagating reverse carries super-block-by-super-block in **strictly `O(N)` memory** and `O(N log N)` work!
    """

    @staticmethod
    def forward(
        ctx,
        w_in: torch.Tensor,
        kb_in: torch.Tensor,
        v_in: torch.Tensor,
        b_in: torch.Tensor,
        run_id: torch.Tensor,
        proj_p: torch.Tensor,
        cov_mode: str,
    ):
        n_blk = w_in.size(2)
        has_cov = cov_mode != "none"
        pp = proj_p if cov_mode == "low_rank" else None
        if n_blk <= 1:
            w_o, kb_o, v_o, b_o = w_in.clone(), kb_in.clone(), v_in.clone(), b_in.clone()
            non_diff: list[torch.Tensor] = []
            if not w_in.requires_grad:
                non_diff.append(w_o)
            if not (w_in.requires_grad or kb_in.requires_grad):
                non_diff.append(kb_o)
            if not v_in.requires_grad:
                non_diff.append(v_o)
            if (not has_cov) or (not b_in.requires_grad):
                non_diff.append(b_o)
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
            ctx.save_for_backward(w_in, kb_in, v_in, b_in, run_id, proj_p)
            ctx.cov_mode = cov_mode
            ctx.sb = 1
            ctx.n_blk = n_blk
            return w_o, kb_o, v_o, b_o

        sb = max(2, int(math.ceil(math.sqrt(float(n_blk)))))
        n_sb = (n_blk + sb - 1) // sb

        # Pass 1: local scan inside each super-block; save ONLY super-block end summaries [n_sb]
        end_w, end_kb, end_v, end_b, end_rid = [], [], [], [], []
        local_chunks = []
        with torch.no_grad():
            for s in range(n_sb):
                i0, i1 = s * sb, min(n_blk, (s + 1) * sb)
                lw, lkb, lv, lb = _pa_scan_interval(
                    w_in[:, :, i0:i1], kb_in[:, :, i0:i1], v_in[:, :, i0:i1],
                    b_in[:, :, i0:i1] if has_cov else None,
                    run_id[:, i0:i1], pp, cov_mode,
                )
                local_chunks.append((lw, lkb, lv, lb))
                end_w.append(lw[:, :, -1:])
                end_kb.append(lkb[:, :, -1:])
                end_v.append(lv[:, :, -1:])
                if has_cov and lb is not None:
                    end_b.append(lb[:, :, -1:])
                end_rid.append(run_id[:, i1 - 1:i1])

            # Pass 2: scan across the `n_sb` super-block summaries (`O(sqrt(n_blk))`!)
            ew = torch.cat(end_w, dim=2)
            ekb = torch.cat(end_kb, dim=2)
            ev = torch.cat(end_v, dim=2)
            eb = torch.cat(end_b, dim=2) if has_cov else None
            erid = torch.cat(end_rid, dim=1)
            cw_all, ckb_all, cv_all, cb_all = _pa_scan_interval(ew, ekb, ev, eb, erid, pp, cov_mode)

            # Pass 3: combine incoming carry `s - 1` into each super-block `s`
            out_w, out_kb, out_v, out_b = [], [], [], []
            for s in range(n_sb):
                lw, lkb, lv, lb = local_chunks[s]
                if s == 0:
                    out_w.append(lw)
                    out_kb.append(lkb)
                    out_v.append(lv)
                    if has_cov and lb is not None:
                        out_b.append(lb)
                else:
                    i0, i1 = s * sb, min(n_blk, (s + 1) * sb)
                    same_s = (run_id[:, i0:i1] == erid[:, s - 1:s]).unsqueeze(1).unsqueeze(-1)
                    mw, mkb, mv, mb = _pa_combine(
                        cw_all[:, :, s - 1:s], ckb_all[:, :, s - 1:s], cv_all[:, :, s - 1:s],
                        None if cb_all is None else cb_all[:, :, s - 1:s],
                        lw, lkb, lv, lb, same_s, pp, cov_mode,
                    )
                    out_w.append(mw)
                    out_kb.append(mkb)
                    out_v.append(mv)
                    if has_cov and mb is not None:
                        out_b.append(mb)

            w_out = torch.cat(out_w, dim=2)
            kb_out = torch.cat(out_kb, dim=2)
            v_out = torch.cat(out_v, dim=2)
            b_out = torch.cat(out_b, dim=2) if has_cov else b_in.clone()

        # Save ONLY O(N) inputs + O(sqrt(N)) carries!
        non_diff = []
        if not w_in.requires_grad:
            non_diff.append(w_out)
        if not (w_in.requires_grad or kb_in.requires_grad):
            non_diff.append(kb_out)
        if not v_in.requires_grad:
            non_diff.append(v_out)
        if (not has_cov) or not (w_in.requires_grad or kb_in.requires_grad or v_in.requires_grad or b_in.requires_grad):
            non_diff.append(b_out)
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)
        cb_save = cb_all if (has_cov and cb_all is not None) else b_in.new_zeros((1,))
        ctx.save_for_backward(w_in, kb_in, v_in, b_in, run_id, proj_p, cw_all, ckb_all, cv_all, cb_save, erid)
        ctx.cov_mode = cov_mode
        ctx.sb = sb
        ctx.n_blk = n_blk
        return w_out, kb_out, v_out, b_out

    @staticmethod
    def backward(ctx, gw_out, gkb_out, gv_out, gb_out):
        cov_mode = ctx.cov_mode
        has_cov = cov_mode != "none"
        n_blk = ctx.n_blk
        if n_blk <= 1:
            return gw_out, gkb_out, gv_out, (gb_out if has_cov else None), None, None, None

        w_in, kb_in, v_in, b_in, run_id, proj_p, cw_all, ckb_all, cv_all, cb_save, erid = ctx.saved_tensors
        sb = ctx.sb
        n_sb = (n_blk + sb - 1) // sb
        pp = proj_p if cov_mode == "low_rank" else None

        gw_in = torch.zeros_like(w_in) if ctx.needs_input_grad[0] else None
        gkb_in = torch.zeros_like(kb_in) if ctx.needs_input_grad[1] else None
        gv_in = torch.zeros_like(v_in) if ctx.needs_input_grad[2] else None
        gb_in = torch.zeros_like(b_in) if (has_cov and ctx.needs_input_grad[3]) else None

        # Incoming carry gradients propagating right-to-left across super-blocks [B, K, 1, C, ...]
        g_carry_w = torch.zeros_like(cw_all[:, :, :1])
        g_carry_kb = torch.zeros_like(ckb_all[:, :, :1])
        g_carry_v = torch.zeros_like(cv_all[:, :, :1])
        g_carry_b = torch.zeros_like(cb_save[:, :, :1]) if has_cov else None

        with torch.enable_grad():
            for s in range(n_sb - 1, -1, -1):
                i0, i1 = s * sb, min(n_blk, (s + 1) * sb)
                w_sl = w_in[:, :, i0:i1].detach().requires_grad_(True)
                kb_sl = kb_in[:, :, i0:i1].detach().requires_grad_(True)
                v_sl = v_in[:, :, i0:i1].detach().requires_grad_(True)
                b_sl = b_in[:, :, i0:i1].detach().requires_grad_(True) if has_cov else None
                rid_sl = run_id[:, i0:i1]

                lw, lkb, lv, lb = _pa_scan_interval(w_sl, kb_sl, v_sl, b_sl, rid_sl, pp, cov_mode)
                if s > 0:
                    c_w = cw_all[:, :, s - 1:s].detach().requires_grad_(True)
                    c_kb = ckb_all[:, :, s - 1:s].detach().requires_grad_(True)
                    c_v = cv_all[:, :, s - 1:s].detach().requires_grad_(True)
                    c_b = cb_save[:, :, s - 1:s].detach().requires_grad_(True) if has_cov else None
                    same_s = (rid_sl == erid[:, s - 1:s]).unsqueeze(1).unsqueeze(-1)
                    mw, mkb, mv, mb = _pa_combine(c_w, c_kb, c_v, c_b, lw, lkb, lv, lb, same_s, pp, cov_mode)
                else:
                    c_w = c_kb = c_v = c_b = None
                    mw, mkb, mv, mb = lw, lkb, lv, lb

                # Combine external output gradients on slice [i0:i1] + reverse carry gradient on last slot
                gw_s = (torch.zeros_like(mw) if gw_out is None else gw_out[:, :, i0:i1]).clone()
                gkb_s = (torch.zeros_like(mkb) if gkb_out is None else gkb_out[:, :, i0:i1]).clone()
                gv_s = (torch.zeros_like(mv) if gv_out is None else gv_out[:, :, i0:i1]).clone()
                gw_s[:, :, -1:] += g_carry_w
                gkb_s[:, :, -1:] += g_carry_kb
                gv_s[:, :, -1:] += g_carry_v

                outs = [mw, mkb, mv]
                g_outs = [gw_s, gkb_s, gv_s]
                inps = [w_sl, kb_sl, v_sl]
                if has_cov and mb is not None and b_sl is not None:
                    gb_s = (torch.zeros_like(mb) if gb_out is None else gb_out[:, :, i0:i1]).clone()
                    if g_carry_b is not None:
                        gb_s[:, :, -1:] += g_carry_b
                    outs.append(mb)
                    g_outs.append(gb_s)
                    inps.append(b_sl)
                if s > 0:
                    inps.extend([c_w, c_kb, c_v])
                    if has_cov and c_b is not None:
                        inps.append(c_b)

                grads = torch.autograd.grad(outs, inps, g_outs, allow_unused=True)
                with torch.no_grad():
                    idx_g = 0
                    if gw_in is not None and grads[idx_g] is not None:
                        gw_in[:, :, i0:i1].copy_(grads[idx_g])
                    idx_g += 1
                    if gkb_in is not None and grads[idx_g] is not None:
                        gkb_in[:, :, i0:i1].copy_(grads[idx_g])
                    idx_g += 1
                    if gv_in is not None and grads[idx_g] is not None:
                        gv_in[:, :, i0:i1].copy_(grads[idx_g])
                    idx_g += 1
                    if has_cov:
                        if gb_in is not None and grads[idx_g] is not None:
                            gb_in[:, :, i0:i1].copy_(grads[idx_g])
                        idx_g += 1

                    if s > 0:
                        g_carry_w = torch.zeros_like(c_w) if grads[idx_g] is None else grads[idx_g].detach()
                        g_carry_kb = torch.zeros_like(c_kb) if grads[idx_g + 1] is None else grads[idx_g + 1].detach()
                        g_carry_v = torch.zeros_like(c_v) if grads[idx_g + 2] is None else grads[idx_g + 2].detach()
                        if has_cov:
                            g_carry_b = torch.zeros_like(c_b) if grads[idx_g + 3] is None else grads[idx_g + 3].detach()

        return gw_in, gkb_in, gv_in, gb_in, None, None, None


class _ParallelAxisCenterScanShardedFn(torch.autograd.Function):
    """Sharded `<= 4 MiB` parallel-axis centered scan (`O(N log N)` work, `O(N)` memory, ZERO `slice_backward`, fixes R4-8 & R4-9!)."""

    @staticmethod
    def forward(
        ctx,
        w_in: torch.Tensor,
        kb_in: torch.Tensor,
        v_in: torch.Tensor,
        run_id: torch.Tensor,
        proj_p: torch.Tensor,
        cov_mode: str,
        sb: int,
        *b_in_shards: torch.Tensor,
    ):
        n_blk = w_in.size(2)
        n_sb = len(b_in_shards)
        pp = proj_p if cov_mode == "low_rank" else None
        if n_blk <= 1 or n_sb == 0:
            w_o, kb_o, v_o = w_in.clone(), kb_in.clone(), v_in.clone()
            b_os = tuple(b.clone() for b in b_in_shards)
            non_diff = []
            if not w_in.requires_grad:
                non_diff.append(w_o)
            if not (w_in.requires_grad or kb_in.requires_grad):
                non_diff.append(kb_o)
            if not v_in.requires_grad:
                non_diff.append(v_o)
            for b_i, b_o in zip(b_in_shards, b_os):
                if not b_i.requires_grad:
                    non_diff.append(b_o)
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
            ctx.save_for_backward(w_in, kb_in, v_in, run_id, proj_p, *b_in_shards)
            ctx.cov_mode = cov_mode
            ctx.sb = sb
            ctx.n_blk = n_blk
            ctx.n_sb = n_sb
            ctx.sh_offs = (0, n_blk) if n_sb == 1 else (0,)
            return (w_o, kb_o, v_o, *b_os)

        sh_offs = [0]
        for b_sh in b_in_shards:
            sh_offs.append(sh_offs[-1] + int(b_sh.size(2)))

        end_w, end_kb, end_v, end_b, end_rid = [], [], [], [], []
        local_chunks = []
        with torch.no_grad():
            for s in range(n_sb):
                i0, i1 = sh_offs[s], sh_offs[s + 1]
                lw, lkb, lv, lb = _pa_scan_interval(
                    w_in[:, :, i0:i1], kb_in[:, :, i0:i1], v_in[:, :, i0:i1],
                    b_in_shards[s], run_id[:, i0:i1], pp, cov_mode,
                )
                assert lb is not None
                local_chunks.append((lw, lkb, lv, lb))
                end_w.append(lw[:, :, -1:])
                end_kb.append(lkb[:, :, -1:])
                end_v.append(lv[:, :, -1:])
                end_b.append(lb[:, :, -1:])
                end_rid.append(run_id[:, i1 - 1:i1])

            # Pass 2: binary-counter prefix stack over 1-block endpoints (`<= 1 block` per tensor, `O(log n_sb)` depth!)
            stack: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            cw_list: list[torch.Tensor] = []
            ckb_list: list[torch.Tensor] = []
            cv_list: list[torch.Tensor] = []
            cb_list: list[torch.Tensor] = []
            erid = torch.cat(end_rid, dim=1)
            for s in range(n_sb):
                cur_lvl = 0
                cur_w, cur_kb, cur_v, cur_b, cur_rid = end_w[s], end_kb[s], end_v[s], end_b[s], end_rid[s]
                while stack and stack[-1][0] == cur_lvl:
                    _, pw, pkb, pv, pb, prid = stack.pop()
                    same_p = (cur_rid == prid).unsqueeze(1).unsqueeze(-1)
                    cur_w, cur_kb, cur_v, cur_b_o = _pa_combine(
                        pw, pkb, pv, pb, cur_w, cur_kb, cur_v, cur_b, same_p, pp, cov_mode,
                    )
                    assert cur_b_o is not None
                    cur_b = cur_b_o
                    cur_lvl += 1
                stack.append((cur_lvl, cur_w, cur_kb, cur_v, cur_b, cur_rid))
                fw, fkb, fv, fb, frid = stack[0][1], stack[0][2], stack[0][3], stack[0][4], stack[0][5]
                for idx_st in range(1, len(stack)):
                    _, nw, nkb, nv, nb, nrid = stack[idx_st]
                    same_f = (nrid == frid).unsqueeze(1).unsqueeze(-1)
                    fw, fkb, fv, fb_o = _pa_combine(
                        fw, fkb, fv, fb, nw, nkb, nv, nb, same_f, pp, cov_mode,
                    )
                    assert fb_o is not None
                    fb = fb_o
                    frid = nrid
                cw_list.append(fw)
                ckb_list.append(fkb)
                cv_list.append(fv)
                cb_list.append(fb)

            cw_all = torch.cat(cw_list, dim=2)
            ckb_all = torch.cat(ckb_list, dim=2)
            cv_all = torch.cat(cv_list, dim=2)

            w_out = torch.empty_like(w_in)
            kb_out = torch.empty_like(kb_in)
            v_out = torch.empty_like(v_in)
            b_out_shards: list[torch.Tensor] = []
            for s in range(n_sb):
                i0, i1 = sh_offs[s], sh_offs[s + 1]
                lw, lkb, lv, lb = local_chunks[s]
                if s == 0:
                    w_out[:, :, i0:i1].copy_(lw)
                    kb_out[:, :, i0:i1].copy_(lkb)
                    v_out[:, :, i0:i1].copy_(lv)
                    b_out_shards.append(lb)
                else:
                    same_s = (run_id[:, i0:i1] == erid[:, s - 1:s]).unsqueeze(1).unsqueeze(-1)
                    mw, mkb, mv, mb = _pa_combine(
                        cw_all[:, :, s - 1:s], ckb_all[:, :, s - 1:s], cv_all[:, :, s - 1:s],
                        cb_list[s - 1], lw, lkb, lv, lb, same_s, pp, cov_mode,
                    )
                    assert mb is not None
                    w_out[:, :, i0:i1].copy_(mw)
                    kb_out[:, :, i0:i1].copy_(mkb)
                    v_out[:, :, i0:i1].copy_(mv)
                    b_out_shards.append(mb)

        non_diff = []
        if not w_in.requires_grad:
            non_diff.append(w_out)
        if not (w_in.requires_grad or kb_in.requires_grad):
            non_diff.append(kb_out)
        if not v_in.requires_grad:
            non_diff.append(v_out)
        if not (w_in.requires_grad or kb_in.requires_grad or v_in.requires_grad or any(b.requires_grad for b in b_in_shards)):
            non_diff.extend(b_out_shards)
        if non_diff:
            ctx.mark_non_differentiable(*non_diff)
        ctx.save_for_backward(w_in, kb_in, v_in, run_id, proj_p, cw_all, ckb_all, cv_all, erid, *b_in_shards, *cb_list)
        ctx.cov_mode = cov_mode
        ctx.sb = sb
        ctx.n_blk = n_blk
        ctx.n_sb = n_sb
        ctx.sh_offs = tuple(sh_offs)
        return (w_out, kb_out, v_out, *b_out_shards)

    @staticmethod
    def backward(ctx, gw_out, gkb_out, gv_out, *gb_out_shards):
        cov_mode = ctx.cov_mode
        n_blk = ctx.n_blk
        n_sb = ctx.n_sb
        if n_blk <= 1 or n_sb == 0:
            return (gw_out, gkb_out, gv_out, None, None, None, None, *gb_out_shards)

        saved = ctx.saved_tensors
        w_in, kb_in, v_in, run_id, proj_p, cw_all, ckb_all, cv_all, erid = saved[:9]
        b_in_shards = saved[9:9 + n_sb]
        cb_list = saved[9 + n_sb:9 + 2 * n_sb]
        sh_offs = ctx.sh_offs
        pp = proj_p if cov_mode == "low_rank" else None

        gw_in = torch.zeros_like(w_in) if ctx.needs_input_grad[0] else None
        gkb_in = torch.zeros_like(kb_in) if ctx.needs_input_grad[1] else None
        gv_in = torch.zeros_like(v_in) if ctx.needs_input_grad[2] else None
        gb_in_shards: list[torch.Tensor | None] = [None] * n_sb

        g_carry_w = torch.zeros_like(cw_all[:, :, :1])
        g_carry_kb = torch.zeros_like(ckb_all[:, :, :1])
        g_carry_v = torch.zeros_like(cv_all[:, :, :1])
        g_carry_b = torch.zeros_like(cb_list[0])

        with torch.enable_grad():
            for s in range(n_sb - 1, -1, -1):
                i0, i1 = sh_offs[s], sh_offs[s + 1]
                w_sl = w_in[:, :, i0:i1].detach().requires_grad_(True)
                kb_sl = kb_in[:, :, i0:i1].detach().requires_grad_(True)
                v_sl = v_in[:, :, i0:i1].detach().requires_grad_(True)
                b_sl = b_in_shards[s].detach().requires_grad_(True)
                rid_sl = run_id[:, i0:i1]

                lw, lkb, lv, lb = _pa_scan_interval(w_sl, kb_sl, v_sl, b_sl, rid_sl, pp, cov_mode)
                assert lb is not None
                if s > 0:
                    c_w = cw_all[:, :, s - 1:s].detach().requires_grad_(True)
                    c_kb = ckb_all[:, :, s - 1:s].detach().requires_grad_(True)
                    c_v = cv_all[:, :, s - 1:s].detach().requires_grad_(True)
                    c_b = cb_list[s - 1].detach().requires_grad_(True)
                    same_s = (rid_sl == erid[:, s - 1:s]).unsqueeze(1).unsqueeze(-1)
                    mw, mkb, mv, mb = _pa_combine(c_w, c_kb, c_v, c_b, lw, lkb, lv, lb, same_s, pp, cov_mode)
                    assert mb is not None
                else:
                    c_w = c_kb = c_v = c_b = None
                    mw, mkb, mv, mb = lw, lkb, lv, lb

                gw_s = (torch.zeros_like(mw) if gw_out is None else gw_out[:, :, i0:i1]).clone()
                gkb_s = (torch.zeros_like(mkb) if gkb_out is None else gkb_out[:, :, i0:i1]).clone()
                gv_s = (torch.zeros_like(mv) if gv_out is None else gv_out[:, :, i0:i1]).clone()
                gb_s = (torch.zeros_like(mb) if gb_out_shards[s] is None else gb_out_shards[s]).clone()
                gw_s[:, :, -1:] += g_carry_w
                gkb_s[:, :, -1:] += g_carry_kb
                gv_s[:, :, -1:] += g_carry_v
                gb_s[:, :, -1:] += g_carry_b

                outs = [mw, mkb, mv, mb]
                g_outs = [gw_s, gkb_s, gv_s, gb_s]
                inps = [w_sl, kb_sl, v_sl, b_sl]
                if s > 0:
                    inps.extend([c_w, c_kb, c_v, c_b])

                grads = torch.autograd.grad(outs, inps, g_outs, allow_unused=True)
                with torch.no_grad():
                    if gw_in is not None and grads[0] is not None:
                        gw_in[:, :, i0:i1].copy_(grads[0])
                    if gkb_in is not None and grads[1] is not None:
                        gkb_in[:, :, i0:i1].copy_(grads[1])
                    if gv_in is not None and grads[2] is not None:
                        gv_in[:, :, i0:i1].copy_(grads[2])
                    if ctx.needs_input_grad[7 + s]:
                        gb_in_shards[s] = torch.zeros_like(b_sl) if grads[3] is None else grads[3].detach()
                    if s > 0:
                        g_carry_w = torch.zeros_like(c_w) if grads[4] is None else grads[4].detach()
                        g_carry_kb = torch.zeros_like(c_kb) if grads[5] is None else grads[5].detach()
                        g_carry_v = torch.zeros_like(c_v) if grads[6] is None else grads[6].detach()
                        g_carry_b = torch.zeros_like(c_b) if grads[7] is None else grads[7].detach()

        return (gw_in, gkb_in, gv_in, None, None, None, None, *gb_in_shards)


def _pa_scan_kperp_nograd(
    w_in: torch.Tensor,          # [B, K, n_blk, C]
    kb_in: torch.Tensor,         # [B, K, n_blk, C, d]
    skp_in: torch.Tensor,        # [B, K, n_blk, C] = sqrt(sum_i ||L(k_i - kBar)||^2)
    sv_in: torch.Tensor,         # [B, K, n_blk, C] = sqrt(sum_i ||v_i||^2)
    run_id: torch.Tensor,        # [B, n_blk]
    proj_p: torch.Tensor | None, # [1, 1, 1, C, d, r] or None (skip k_perp when full cov)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact overflow/underflow-free parallel-axis scan of `(s_kperp, s_v)` under `no_grad` (fixes B8!)."""
    n_blk = w_in.size(2)
    if n_blk <= 1:
        return skp_in, sv_in
    rid = run_id.unsqueeze(1).unsqueeze(-1)
    cw = w_in.detach()
    ckb = kb_in.detach()
    cskp = skp_in.detach()
    csv = sv_in.detach()
    step = 1
    while step < n_blk:
        same = rid[:, :, step:] == rid[:, :, :-step]
        wa, kba, skpa, sva = cw[:, :, :-step], ckb[:, :, :-step], cskp[:, :, :-step], csv[:, :, :-step]
        wb, kbb, skpb, svb = cw[:, :, step:], ckb[:, :, step:], cskp[:, :, step:], csv[:, :, step:]
        a_act = same & (wa > 0.0)
        b_act = wb > 0.0
        both = a_act & b_act
        only_a = a_act & (~b_act)

        w_sum = wa + wb
        w_safe = torch.where(both, w_sum, torch.ones_like(w_sum))
        alpha = torch.where(both, wb / w_safe, torch.zeros_like(w_sum))
        beta = torch.where(both, wa / w_safe, torch.zeros_like(w_sum))
        if proj_p is not None:
            dk = torch.where(both.unsqueeze(-1), kbb - kba, torch.zeros_like(kbb))
            # L(dk) = dk - P (P^T dk)
            dz = torch.matmul(dk.unsqueeze(-2), proj_p).squeeze(-2)
            dk_proj = torch.matmul(dz.unsqueeze(-2), proj_p.mT).squeeze(-2)
            dk_perp_n = _safe_l2_norm(dk - dk_proj, dim=-1, keepdim=False)
            shift_term = torch.sqrt((wa * alpha).clamp_min(0.0)) * dk_perp_n
            skp_m = _safe_hypot3(skpa, skpb, shift_term)
            mskp = torch.where(both, skp_m, torch.where(only_a, skpa, skpb))
            cskp = torch.cat((cskp[:, :, :step], mskp), dim=2)
        sv_m = torch.hypot(sva, svb)

        mw = torch.where(both, w_sum, torch.where(only_a, wa, wb))
        mkb = torch.where(both.unsqueeze(-1), beta.unsqueeze(-1) * kba + alpha.unsqueeze(-1) * kbb, torch.where(only_a.unsqueeze(-1), kba, kbb))
        msv = torch.where(both, sv_m, torch.where(only_a, sva, svb))

        cw = torch.cat((cw[:, :, :step], mw), dim=2)
        ckb = torch.cat((ckb[:, :, :step], mkb), dim=2)
        csv = torch.cat((csv[:, :, :step], msv), dim=2)
        step <<= 1
    return cskp, csv


# ---------------- 4. ATG Geometric Cone Partitioning & Strictly Causal Prefix Index ----------------

@dataclasses.dataclass
class GeometricConeSpec:
    """Deterministic spherical Voronoi cone anchors & fixed orthonormal low-rank bases on `S^{d-1}`."""
    d_mem: int
    b_coarse: int
    b_fine: int
    b_cells: int
    scheme: str
    coarse_anchors: torch.Tensor   # [B_1, d] FP64 unit vectors
    cell_anchors: torch.Tensor     # [B_cells, d] FP64 unit vectors
    cell_to_coarse: torch.Tensor   # [B_cells] int64
    sub_anchors: torch.Tensor | None  # [B_1, B_2, d] FP64 or None
    cell_bases: torch.Tensor | None    # [B_cells, d, d] FP64 orthonormal (None = implicit Householder from cell_anchors -> R6-5(C)!)
    coarse_bases: torch.Tensor | None  # [B_1, d, d] FP64 orthonormal (None = implicit Householder from coarse_anchors -> R6-5(C)!)


@dataclasses.dataclass
class CausalGeometricPrefixIndex:
    """`O(N)`-memory strictly causal geometric prefix summaries + per-doc/per-block causal ownership."""
    cones: GeometricConeSpec
    w_loc: int
    n_rail: int
    n_blk: int
    use_first_order: bool
    low_rank: int | None
    svd_calls: int
    # Strictly causal per-block metadata [B, n_blk] (ZERO future dependence!)
    blk_has_valid: torch.Tensor
    blk_uniform: torch.Tensor
    blk_mixed: torch.Tensor
    blk_doc_min: torch.Tensor
    blk_doc_max: torch.Tensor
    blk_ev_min: torch.Tensor
    blk_ev_max: torch.Tensor
    run_id: torch.Tensor
    eff_is_uniform: torch.Tensor         # [B, n_blk] bool (inherits across all-invalid blocks!)
    eff_doc: torch.Tensor                # [B, n_blk] int64 (last valid doc in 0..p)
    eff_has_valid: torch.Tensor          # [B, n_blk] bool (any valid in 0..p)
    eff_last_valid_blk: torch.Tensor     # [B, n_blk] int64
    u_start_blk: torch.Tensor            # [B, n_blk] int64 (start of active uniform run)
    m_start_blk: torch.Tensor            # [B, n_blk] int64 (-1 if no preceding mixed block for this doc)
    prefix_max_ev: torch.Tensor          # [B, n_blk] int64 (non-decreasing within clean uniform run!)
    prefix_valid_cnt: torch.Tensor       # [B, n_blk] int64 (monotone count of valid blocks in 0..p)
    # Per-document strictly causal cleanliness & global first-pos table
    doc_clean_up_to: torch.Tensor        # [B, n_blk] bool (active doc at p had 0 reappear & 0 ev-decrease in 0..p)
    doc_first_pos_keys: torch.Tensor     # [B, n_rail_or_1] int64 sorted doc IDs (padded with _I64_MAX)
    doc_first_pos_vals: torch.Tensor     # [B, n_rail_or_1] int64 min valid rail pos per doc
    doc_uniq_count: torch.Tensor         # [B] int64
    # Per-document whole-run metadata (for "permits" mode ONLY, isolated per-doc!)
    doc_permits_clean: torch.Tensor      # [B, n_rail_or_1] bool (this doc has 1 contiguous run & monotone ev)
    doc_run_m_start: torch.Tensor        # [B, n_rail_or_1] int64
    doc_run_u_start: torch.Tensor        # [B, n_rail_or_1] int64
    doc_run_u_end: torch.Tensor          # [B, n_rail_or_1] int64
    doc_run_m_end: torch.Tensor          # [B, n_rail_or_1] int64
    # Fine cone prefix summaries [B, K, n_blk, B_cells, ...]
    w_pre: torch.Tensor
    k_bar_pre: torch.Tensor
    v_sum_pre: torch.Tensor
    r_pre: torch.Tensor                  # outward-certified min(R_tri, R_box, R_cyl)!
    k_lo_pre: torch.Tensor
    k_hi_pre: torch.Tensor
    v_norm_max_pre: torch.Tensor
    k_norm_max_pre: torch.Tensor
    cov_b_pre: torch.Tensor | None
    cov_a_pre: torch.Tensor | None
    cov_eta_pre: torch.Tensor | None
    summary_valid_pre: torch.Tensor      # [B, K, n_blk, B_cells] bool (explicit arithmetic validity -> fixes R3-2!)
    # Optional 2-level coarse prefix summaries [B, K, n_blk, B_1, ...] (100% ZERO-SVD!)
    coarse_w_pre: torch.Tensor | None
    coarse_k_bar_pre: torch.Tensor | None
    coarse_v_sum_pre: torch.Tensor | None
    coarse_r_pre: torch.Tensor | None
    coarse_k_lo_pre: torch.Tensor | None
    coarse_k_hi_pre: torch.Tensor | None
    coarse_v_norm_max_pre: torch.Tensor | None
    coarse_k_norm_max_pre: torch.Tensor | None
    coarse_cov_b_pre: torch.Tensor | None
    coarse_cov_a_pre: torch.Tensor | None
    coarse_cov_eta_pre: torch.Tensor | None
    coarse_summary_valid_pre: torch.Tensor | None
    # Contiguous per-(b, k, cell) sorted rail indices for exact O(m_bucket) cone opening
    cum_w_global: torch.Tensor           # [B, K, n_blk, B_cells] int64
    cell_tok_offsets: torch.Tensor       # [B, K, B_cells + 1] int64
    sorted_rail_pos: torch.Tensor        # [B, K, n_rail_uni_max] int64
    # Raw padded rail block storage for exact local / boundary evaluation
    rail_block: PageRecordBlock | None
    # Sharded <= 4 MiB covariance storage + 4D (bt, batch_t, kt, ct) tile grid metadata (R4-9, R5-7(C), R6-5(A/C)!)
    cov_b_pre_shards: tuple[torch.Tensor, ...] | None = None
    coarse_cov_b_pre_shards: tuple[torch.Tensor, ...] | None = None
    cov_b_pre_grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]] | None = None
    coarse_cov_b_pre_grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]] | None = None


def _deterministic_orth_matrix(d: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    mat = torch.randn((d, d), generator=gen, dtype=torch.float64)
    q_mat, r_mat = torch.linalg.qr(mat)
    diag = torch.diagonal(r_mat)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q_mat * signs.unsqueeze(0)).to(device=device, dtype=dtype)


def _householder_basis_cols(anchors: torch.Tensor, r_cols: int) -> torch.Tensor:
    """Build first `r_cols` orthonormal columns `[M, d, r_cols]` of deterministic Householder basis (ZERO `[M, d, d]` temp, R6-5(C)!)."""
    m, d = anchors.shape
    dev = anchors.device
    rc = min(d, max(1, int(r_cols)))
    a_u = anchors / _safe_l2_norm(anchors, dim=-1, keepdim=True).clamp_min(1e-300)
    if d == 1:
        return a_u.unsqueeze(-1)[:, :, :rc]
    e0 = torch.zeros_like(a_u)
    e0[:, 0] = 1.0
    sign0 = torch.where(a_u[:, :1] >= 0.0, torch.ones((m, 1), dtype=torch.float64, device=dev), -torch.ones((m, 1), dtype=torch.float64, device=dev))
    u_vec = a_u + sign0 * e0
    u_sq = (u_vec * u_vec).sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-300)
    eye_rc = torch.eye(d, rc, dtype=torch.float64, device=dev).unsqueeze(0).expand(m, d, rc)
    h_cols = eye_rc - 2.0 * (u_vec.unsqueeze(-1) * u_vec[:, :rc].unsqueeze(1)) / u_sq
    col_signs = torch.ones((m, 1, rc), dtype=torch.float64, device=dev)
    col_signs[:, :, 0] = -sign0.squeeze(-1).unsqueeze(-1)
    return h_cols * col_signs


def _householder_apply_tangent(anchor_i: torch.Tensor, tang_dirs: torch.Tensor) -> torch.Tensor:
    """Apply implicit Householder basis `H(anchor_i)[:, 1:]` to `tang_dirs: [b2, d-1]` in `O(b2 * d)` (ZERO `[b1, d, d]` alloc!)."""
    a_u = anchor_i / _safe_l2_norm(anchor_i, dim=-1, keepdim=True).clamp_min(1e-300)
    sign0 = 1.0 if float(a_u[0].item()) >= 0.0 else -1.0
    u_vec = a_u.clone()
    u_vec[0] = u_vec[0] + sign0
    u_sq = (u_vec * u_vec).sum().clamp_min(1e-300)
    v_pad = F.pad(tang_dirs, (1, 0), value=0.0)  # [b2, d]
    dot = (v_pad * u_vec.unsqueeze(0)).sum(dim=-1, keepdim=True)
    return v_pad - (2.0 * dot / u_sq) * u_vec.unsqueeze(0)


def _get_cone_basis_cols(anchors: torch.Tensor, bases: torch.Tensor | None, r_cols: int) -> torch.Tensor:
    """Return `[M, d, r_cols]` orthonormal basis columns from explicit `bases` or implicit Householder on `anchors`."""
    if bases is not None:
        return bases[:, :, :r_cols]
    return _householder_basis_cols(anchors, r_cols)


def _complete_orthonormal_basis_from_anchors(anchors: torch.Tensor) -> torch.Tensor:
    """Build deterministic orthonormal `[M, d, d]` bases whose column 0 is each unit anchor `a`."""
    return _householder_basis_cols(anchors, anchors.size(-1))


def _regular_simplex_anchors(d: int, m: int, seed: int, device: torch.device) -> torch.Tensor:
    """Closed-form algebraic Helmert regular `d`-simplex vertices on `S^{d-1}` (ZERO `torch.linalg.svd`! fixes R2-12(B)!)."""
    if m <= 0:
        return torch.zeros((0, d), dtype=torch.float64, device=device)
    if d == 1:
        if m == 1:
            return torch.ones((1, 1), dtype=torch.float64, device=device)
        vals = [1.0 if (i % 2 == 0) else -1.0 for i in range(m)]
        return torch.tensor(vals, dtype=torch.float64, device=device).unsqueeze(-1)
    # Exact Helmert matrix `[d + 1, d]`: column j has +1/sqrt((j+1)(j+2)) on rows 0..j and -(j+1)/sqrt(...) on row j+1
    helmert = torch.zeros((d + 1, d), dtype=torch.float64, device=device)
    for j in range(d):
        denom = math.sqrt(float((j + 1) * (j + 2)))
        helmert[:j + 1, j] = 1.0 / denom
        helmert[j + 1, j] = -float(j + 1) / denom
    simp = helmert * math.sqrt(float(d + 1) / float(d))  # exact unit-norm regular d-simplex!
    parts: list[torch.Tensor] = []
    n_rem = m
    blk_idx = 0
    while n_rem > 0:
        k_cur = min(n_rem, d + 1)
        rot = _deterministic_orth_matrix(d, seed + 97 * blk_idx, device, torch.float64)
        parts.append(torch.matmul(simp[:k_cur], rot))
        n_rem -= k_cur
        blk_idx += 1
    out = torch.cat(parts, dim=0)
    return out / _safe_l2_norm(out, dim=-1, keepdim=True).clamp_min(1e-300)


def _cross_polytope_anchors(d: int, m: int, seed: int, device: torch.device) -> torch.Tensor:
    if m <= 0:
        return torch.zeros((0, d), dtype=torch.float64, device=device)
    parts: list[torch.Tensor] = []
    n_rem = m
    blk_idx = 0
    eye_d = torch.eye(d, dtype=torch.float64, device=device)
    cp = torch.cat((eye_d, -eye_d), dim=0)  # [2d, d]
    while n_rem > 0:
        k_cur = min(n_rem, 2 * d)
        rot = _deterministic_orth_matrix(d, seed + 131 * blk_idx, device, torch.float64)
        parts.append(torch.matmul(cp[:k_cur], rot))
        n_rem -= k_cur
        blk_idx += 1
    out = torch.cat(parts, dim=0)
    return out / _safe_l2_norm(out, dim=-1, keepdim=True).clamp_min(1e-300)


def validate_geometric_cone_spec(cones: GeometricConeSpec, d_mem: int, device: torch.device) -> None:
    """Validate complete `GeometricConeSpec` including `cell_to_coarse` & `sub_anchors` (fixes B7 & R2-4!)."""
    if cones.d_mem != d_mem:
        raise ValueError(f"cones.d_mem={cones.d_mem} != d_mem={d_mem}")
    if cones.b_coarse <= 0 or cones.b_fine <= 0 or cones.b_cells != cones.b_coarse * cones.b_fine:
        raise ValueError(f"Invalid cone counts: b_coarse={cones.b_coarse}, b_fine={cones.b_fine}, b_cells={cones.b_cells}")
    for name, t, exp_shape in (
        ("coarse_anchors", cones.coarse_anchors, (cones.b_coarse, d_mem)),
        ("cell_anchors", cones.cell_anchors, (cones.b_cells, d_mem)),
    ):
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
        if tuple(t.shape) != exp_shape or t.device != device:
            raise ValueError(f"{name} must have shape {exp_shape} on {device}, got {tuple(t.shape)} on {t.device}")
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"{name} must be finite")
    for name, t, exp_shape in (
        ("cell_bases", cones.cell_bases, (cones.b_cells, d_mem, d_mem)),
        ("coarse_bases", cones.coarse_bases, (cones.b_coarse, d_mem, d_mem)),
    ):
        if t is None:
            if cones.scheme not in ("cross_polytope", "simplex"):
                raise ValueError(f"{name} may only be None for implicit Householder schemes ('cross_polytope'/'simplex')")
            continue
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor or None")
        if tuple(t.shape) != exp_shape or t.device != device:
            raise ValueError(f"{name} must have shape {exp_shape} on {device}, got {tuple(t.shape)} on {t.device}")
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"{name} must be finite")
    # Strict `cell_to_coarse` parent-child consistency (fixes R2-4!)
    c2c = _check_int_tensor(cones.cell_to_coarse, "cones.cell_to_coarse")
    if tuple(c2c.shape) != (cones.b_cells,) or c2c.device != device:
        raise ValueError(f"cell_to_coarse must have shape {(cones.b_cells,)} on {device}")
    expected_c2c = torch.arange(cones.b_coarse, dtype=torch.int64, device=device).repeat_interleave(cones.b_fine)
    if not torch.equal(c2c, expected_c2c):
        raise ValueError("cell_to_coarse violates canonical parent-child partition mapping arange(b_coarse).repeat_interleave(b_fine)")
    # Strict `sub_anchors` consistency at ALL depths (fixes R2-4 & R3-4!)
    if cones.b_fine > 1 and cones.sub_anchors is None:
        raise ValueError("sub_anchors is required as a floating-point tensor when b_fine > 1")
    if cones.sub_anchors is not None:
        sa = cones.sub_anchors
        if not isinstance(sa, torch.Tensor) or not sa.is_floating_point():
            raise ValueError("sub_anchors must be a floating-point tensor")
        if tuple(sa.shape) != (cones.b_coarse, cones.b_fine, d_mem) or sa.device != device:
            raise ValueError(f"sub_anchors must have shape {(cones.b_coarse, cones.b_fine, d_mem)} on {device}")
        if not bool(torch.isfinite(sa).all().item()):
            raise ValueError("sub_anchors must be finite")
        sa_norms = _safe_l2_norm(sa.double(), dim=-1, keepdim=False)
        if not bool(torch.isfinite(sa_norms).all().item()) or float((sa_norms - 1.0).abs().max().item()) > 1e-12:
            raise ValueError("sub_anchors must have unit L2 norm")
        if not torch.equal(sa.double().reshape(cones.b_cells, d_mem), cones.cell_anchors.double()):
            raise ValueError("sub_anchors.reshape(b_cells, d_mem) must exactly match cell_anchors")
    # Strict unit-norm check on ALL anchors (fixes B7: a=0.5 rejected!)
    for name, anc in (("coarse_anchors", cones.coarse_anchors), ("cell_anchors", cones.cell_anchors)):
        norms = _safe_l2_norm(anc.double(), dim=-1, keepdim=False)
        if not bool(torch.isfinite(norms).all().item()):
            raise ValueError(f"{name} norms must be finite")
        max_dev = float((norms - 1.0).abs().max().item()) if norms.numel() > 0 else 0.0
        if max_dev > 1e-12:
            raise ValueError(f"{name} must have unit L2 norm (| ||a||_2 - 1 | <= 1e-12); got max deviation {max_dev:.3e}")
    # Strict orthonormality check on explicit bases — batched `<= 4 MiB` + entry bound BEFORE matmul (fixes R3-4 & R6-5(C)!)
    eye_d = torch.eye(d_mem, dtype=torch.float64, device=device)
    g_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, d_mem * d_mem))
    for name, bas in (("cell_bases", cones.cell_bases), ("coarse_bases", cones.coarse_bases)):
        if bas is None or bas.numel() == 0:
            continue
        m_b = bas.size(0)
        for c0 in range(0, m_b, g_step):
            bd = bas[c0:min(m_b, c0 + g_step)].double()
            if float(bd.abs().max().item()) > 1.5:
                raise ValueError(f"{name} entries exceed orthonormal bound 1.5 (max={float(bd.abs().max().item()):.3e})")
            gram = torch.matmul(bd.mT, bd) - eye_d
            if not bool(torch.isfinite(gram).all().item()):
                raise ValueError(f"{name} Gram matrix overflowed or is nonfinite")
            frob_t = _safe_l2_norm(gram.flatten(-2), dim=-1, keepdim=False)
            if not bool(torch.isfinite(frob_t).all().item()) or float(frob_t.max().item()) > 1e-12:
                raise ValueError(f"{name} must be orthonormal (||P^T P - I||_F <= 1e-12); got {float(frob_t.max().item()):.3e}")


def _clone_cone_spec(cones: GeometricConeSpec) -> GeometricConeSpec:
    # Derive `sub_anchors` from the single canonical `cell_anchors` clone (fixes R3-4!)
    cell_anc = cones.cell_anchors.detach().double().clone()
    sub_anc = None if cones.sub_anchors is None else cell_anc.reshape(cones.b_coarse, cones.b_fine, cones.d_mem).clone()
    return GeometricConeSpec(
        d_mem=cones.d_mem, b_coarse=cones.b_coarse, b_fine=cones.b_fine, b_cells=cones.b_cells,
        scheme=cones.scheme,
        coarse_anchors=cones.coarse_anchors.detach().double().clone(),
        cell_anchors=cell_anc,
        cell_to_coarse=cones.cell_to_coarse.detach().to(torch.int64).clone(),
        sub_anchors=sub_anc,
        cell_bases=None if cones.cell_bases is None else cones.cell_bases.detach().double().clone(),
        coarse_bases=None if cones.coarse_bases is None else cones.coarse_bases.detach().double().clone(),
    )


def build_geometric_cone_anchors(
    d_mem: int,
    *,
    b_coarse: int = 16,
    b_fine: int = 1,
    scheme: str = "cross_polytope",
    seed: int = 6701,
    device: torch.device | str = "cpu",
    materialize_bases: bool | None = None,
) -> GeometricConeSpec:
    """Build deterministic unit-norm spherical Voronoi cone anchors + optional explicit/implicit Householder bases."""
    dm = int(d_mem)
    b1 = int(b_coarse)
    b2 = int(b_fine)
    if dm <= 0 or b1 <= 0 or b2 <= 0:
        raise ValueError(f"d_mem, b_coarse, b_fine must be >= 1; got {(dm, b1, b2)}")
    if scheme not in ("cross_polytope", "simplex"):
        raise ValueError(f"scheme must be 'cross_polytope' or 'simplex', got {scheme!r}")
    dev = torch.device(device)
    gen_fn = _cross_polytope_anchors if scheme == "cross_polytope" else _regular_simplex_anchors
    coarse_anc = gen_fn(dm, b1, seed, dev)

    if b2 == 1:
        cell_anc = coarse_anc
        cell_to_coarse = torch.arange(b1, dtype=torch.int64, device=dev)
        sub_anc = None
    else:
        # Local tangent-perturbed sub-anchors via implicit `O(b2 * d)` Householder (ZERO `[b1, d, d]` temp -> R6-5(C)!)
        sub_list: list[torch.Tensor] = []
        for i in range(b1):
            if dm == 1:
                sub_i = coarse_anc[i:i + 1].expand(b2, 1)
            else:
                tang_dirs = gen_fn(dm - 1, b2, seed + 1009 * (i + 1), dev)  # [b2, d-1]
                tang_3d = _householder_apply_tangent(coarse_anc[i], tang_dirs)  # [b2, d] perp to coarse_anc[i]
                sub_i = coarse_anc[i:i + 1] + 0.55 * tang_3d
                sub_i = sub_i / _safe_l2_norm(sub_i, dim=-1, keepdim=True).clamp_min(1e-300)
            sub_list.append(sub_i)
        sub_anc = torch.stack(sub_list, dim=0)  # [B_1, B_2, d]
        cell_anc = sub_anc.reshape(b1 * b2, dm)
        cell_to_coarse = torch.arange(b1, dtype=torch.int64, device=dev).repeat_interleave(b2)

    do_mat = (b1 * b2 * dm * dm <= (_WORK_MEM_BUDGET // 4)) if materialize_bases is None else bool(materialize_bases)
    cell_bases = _complete_orthonormal_basis_from_anchors(cell_anc) if do_mat else None
    coarse_bases = _complete_orthonormal_basis_from_anchors(coarse_anc) if do_mat else None
    spec = GeometricConeSpec(
        d_mem=dm, b_coarse=b1, b_fine=b2, b_cells=b1 * b2, scheme=scheme,
        coarse_anchors=coarse_anc, cell_anchors=cell_anc,
        cell_to_coarse=cell_to_coarse, sub_anchors=sub_anc,
        cell_bases=cell_bases, coarse_bases=coarse_bases,
    )
    validate_geometric_cone_spec(spec, dm, dev)
    return spec


def _route_keys_to_cones(k_d: torch.Tensor, cones: GeometricConeSpec) -> torch.Tensor:
    """Deterministic spherical Voronoi cone assignment `argmax_c <k / ||k||, a_c>` (detached!)."""
    with torch.no_grad():
        k_n = k_d.detach() / _safe_l2_norm(k_d.detach(), dim=-1, keepdim=True).clamp_min(1e-300)
        if cones.b_fine == 1 or cones.sub_anchors is None:
            dots = torch.matmul(k_n, cones.cell_anchors.mT)
            return dots.argmax(dim=-1)
        c_dots = torch.matmul(k_n, cones.coarse_anchors.mT)
        c_idx = c_dots.argmax(dim=-1)  # [...,]
        sub_a = cones.sub_anchors[c_idx]  # [..., B_2, d]
        f_dots = (k_n.unsqueeze(-2) * sub_a).sum(dim=-1)
        f_idx = f_dots.argmax(dim=-1)
        return c_idx * cones.b_fine + f_idx


def _compute_strictly_causal_block_ownership(
    doc_r: torch.Tensor,     # [B, n_rail] int64
    ev_r: torch.Tensor,      # [B, n_rail] int64
    val_r: torch.Tensor,     # [B, n_rail] bool
    w_loc: int,
) -> dict[str, torch.Tensor]:
    """Strictly causal per-block & per-doc ownership metadata (`O(N log N)` vectorized, ZERO future leak!).

    Guarantees:
      - All-invalid blocks inherit `(run_id, eff_is_uniform, eff_doc, u_start_blk, m_start_blk, prefix_max_ev)`
        seamlessly from the preceding block (fixes B3!).
      - `doc_clean_up_to[b, p]` depends EXCLUSIVELY on tokens in blocks `0..p` of the active document at `p`
        (ZERO dependence on future tokens or future documents — fixes B4(A)!).
      - `doc_first_pos_vals` enables `O(log N)` strictly causal check of whether a custom `q_doc` appeared
        before `blk_cur`.
    """
    b, n_rail = doc_r.shape
    dev = doc_r.device
    n_blk = (n_rail + w_loc - 1) // w_loc if n_rail > 0 else 0
    pad = n_blk * w_loc - n_rail

    doc_p = F.pad(doc_r, (0, pad), value=0) if pad > 0 else doc_r.detach().clone()
    ev_p = F.pad(ev_r, (0, pad), value=0) if pad > 0 else ev_r.detach().clone()
    val_p = F.pad(val_r, (0, pad), value=False) if pad > 0 else val_r.detach().clone()
    slot_ex_p = F.pad(torch.ones((b, n_rail), dtype=torch.bool, device=dev), (0, pad), value=False) if pad > 0 else torch.ones((b, n_rail), dtype=torch.bool, device=dev)

    doc_blk = doc_p.reshape(b, n_blk, w_loc)
    ev_blk = ev_p.reshape(b, n_blk, w_loc)
    val_blk = val_p.reshape(b, n_blk, w_loc)
    slot_ex_blk = slot_ex_p.reshape(b, n_blk, w_loc)

    # Structural block doc/event ownership over ALL real rail slots `slot_ex_blk` (100% independent of `valid` -> fixes R3-7(A)!)
    # All-invalid blocks keep the same structural uniform run & act as identity (w=0) in `_ParallelAxisCenterScanFn` (preserves B3!).
    blk_has_valid = val_blk.any(dim=-1)  # [B, n_blk] (used ONLY to prune fallback exact blocks!)
    blk_has_slot = slot_ex_blk.any(dim=-1)  # [B, n_blk] (always True for n_rail > 0!)
    blk_doc_min = torch.where(slot_ex_blk, doc_blk, torch.full_like(doc_blk, _I64_MAX)).amin(dim=-1)
    blk_doc_max = torch.where(slot_ex_blk, doc_blk, torch.full_like(doc_blk, _I64_MIN)).amax(dim=-1)
    blk_ev_min = torch.where(slot_ex_blk, ev_blk, torch.full_like(ev_blk, _I64_MAX)).amin(dim=-1)
    blk_ev_max = torch.where(slot_ex_blk, ev_blk, torch.full_like(ev_blk, _I64_MIN)).amax(dim=-1)
    blk_uniform = blk_has_slot & (blk_doc_min == blk_doc_max)
    blk_mixed = blk_has_slot & (~blk_uniform)

    # Last real token's doc within each block (structural, depends ONLY on this block!)
    in_blk_idx = torch.arange(w_loc, dtype=torch.int64, device=dev).view(1, 1, w_loc).expand(b, n_blk, w_loc)
    last_in_blk = torch.where(slot_ex_blk, in_blk_idx, torch.full_like(in_blk_idx, -1)).amax(dim=-1).clamp_min(0)
    blk_last_doc = doc_blk.gather(2, last_in_blk.unsqueeze(-1)).squeeze(-1)

    blk_idx = torch.arange(n_blk, dtype=torch.int64, device=dev).unsqueeze(0).expand(b, n_blk)
    eff_last_valid_blk = blk_idx.clone()
    eff_has_valid = blk_has_slot.clone()
    eff_is_uniform = blk_uniform.clone()
    eff_doc = blk_last_doc.clone()
    prefix_valid_cnt = blk_has_slot.to(torch.int64).cumsum(dim=1)

    prev_vb = blk_idx - 1
    prev_vb_has = prev_vb >= 0
    prev_vb_safe = prev_vb.clamp_min(0)
    prev_vb_uni = prev_vb_has & blk_uniform.gather(1, prev_vb_safe)
    prev_vb_mixed = prev_vb_has & blk_mixed.gather(1, prev_vb_safe)
    prev_vb_last_doc = blk_last_doc.gather(1, prev_vb_safe)

    # Run segmentation: purely structural on doc boundaries (all-invalid blocks seamlessly share run_id -> B3 & R3-7(A)!)
    starts_new_run = torch.zeros((b, n_blk), dtype=torch.bool, device=dev)
    starts_new_run[:, 0] = True
    if n_blk > 1:
        u_continues = blk_uniform[:, 1:] & prev_vb_uni[:, 1:] & (blk_doc_min[:, 1:] == prev_vb_last_doc[:, 1:])
        starts_new_run[:, 1:] = ~u_continues
    run_id = starts_new_run.to(torch.int64).cumsum(dim=1) - 1  # [B, n_blk]

    u_run_starts = blk_uniform & starts_new_run
    u_start_blk = torch.where(u_run_starts, blk_idx, torch.full_like(blk_idx, -1))
    u_start_blk = torch.where(blk_mixed, torch.full_like(blk_idx, -1), u_start_blk)
    u_start_blk = _segmented_scan_vec(u_start_blk.unsqueeze(1), run_id, "max").squeeze(1)

    has_prec_mixed = u_run_starts & prev_vb_mixed & (prev_vb_last_doc == blk_doc_min)
    m_start_init = torch.where(has_prec_mixed, prev_vb, torch.full_like(prev_vb, -1))
    m_start_blk = _segmented_scan_vec(m_start_init.unsqueeze(1), run_id, "max").squeeze(1)

    ev_max_for_scan = torch.where(blk_uniform, blk_ev_max, torch.full_like(blk_ev_max, _I64_MIN))
    prefix_max_ev = _segmented_scan_vec(ev_max_for_scan.unsqueeze(1), run_id, "max").squeeze(1)

    doc_clean_up_to = torch.ones((b, n_blk), dtype=torch.bool, device=dev)
    max_uniq = max(1, n_rail)
    doc_first_pos_keys = torch.full((b, max_uniq), _I64_MAX, dtype=torch.int64, device=dev)
    doc_first_pos_vals = torch.full((b, max_uniq), _I64_MAX, dtype=torch.int64, device=dev)
    doc_uniq_count = torch.zeros((b,), dtype=torch.int64, device=dev)
    doc_permits_clean = torch.zeros((b, max_uniq), dtype=torch.bool, device=dev)
    doc_run_m_start = torch.full((b, max_uniq), -1, dtype=torch.int64, device=dev)
    doc_run_u_start = torch.full((b, max_uniq), -1, dtype=torch.int64, device=dev)
    doc_run_u_end = torch.full((b, max_uniq), -1, dtype=torch.int64, device=dev)
    doc_run_m_end = torch.full((b, max_uniq), -1, dtype=torch.int64, device=dev)

    all_pos = torch.arange(n_rail, dtype=torch.int64, device=dev)
    for bi in range(b):
        if n_rail == 0:
            continue
        v_doc = doc_r[bi]
        v_ev = ev_r[bi]
        m_v = n_rail

        # Stable sort ALL rail slots by doc_id (structural, 100% independent of `valid` -> fixes R3-7(A)!)
        order = torch.argsort(v_doc, stable=True)
        s_doc = v_doc[order]
        s_pos = all_pos[order]
        s_ev = v_ev[order]

        same_prev = torch.zeros((m_v,), dtype=torch.bool, device=dev)
        if m_v > 1:
            same_prev[1:] = s_doc[1:] == s_doc[:-1]
        is_first = ~same_prev

        s_prev_occ = torch.full((m_v,), -1, dtype=torch.int64, device=dev)
        s_prev_ev = torch.full((m_v,), _I64_MIN, dtype=torch.int64, device=dev)
        if m_v > 1:
            s_prev_occ[1:] = torch.where(same_prev[1:], s_pos[:-1], s_prev_occ[1:])
            s_prev_ev[1:] = torch.where(same_prev[1:], s_ev[:-1], s_prev_ev[1:])

        s_reappear = same_prev & (s_prev_occ != (s_pos - 1))
        s_ev_dec = same_prev & (s_ev < s_prev_ev)
        s_bad_tok = s_reappear | s_ev_dec

        doc_grp = is_first.to(torch.int64).cumsum(dim=0) - 1  # [m_v]
        s_bad_prefix = _segmented_scan_vec(
            s_bad_tok.to(torch.int64).view(1, 1, m_v), doc_grp.view(1, m_v), "max"
        ).view(m_v) > 0

        tok_doc_bad = torch.zeros((n_rail,), dtype=torch.bool, device=dev)
        tok_doc_bad[s_pos] = s_bad_prefix
        last_tok_in_blk = (blk_idx[bi] * w_loc + last_in_blk[bi]).clamp(0, n_rail - 1)
        doc_clean_up_to[bi] = ~tok_doc_bad[last_tok_in_blk]

        first_idx = torch.nonzero(is_first, as_tuple=False).squeeze(-1)  # [n_u]
        n_u = first_idx.numel()
        last_idx = torch.cat((first_idx[1:] - 1, torch.tensor([m_v - 1], dtype=torch.int64, device=dev)))
        u_docs = s_doc[first_idx]
        u_first_pos = s_pos[first_idx]
        u_last_pos = s_pos[last_idx]
        u_clean = ~s_bad_prefix[last_idx]

        doc_uniq_count[bi] = n_u
        doc_first_pos_keys[bi, :n_u] = u_docs
        doc_first_pos_vals[bi, :n_u] = u_first_pos
        doc_permits_clean[bi, :n_u] = u_clean

        f_blk = u_first_pos // w_loc
        l_blk = u_last_pos // w_loc
        f_is_mix = blk_mixed[bi, f_blk]
        l_is_mix = blk_mixed[bi, l_blk]
        m_s = torch.where(f_is_mix, f_blk, torch.full_like(f_blk, -1))
        m_e = torch.where(l_is_mix & (l_blk != f_blk), l_blk, torch.full_like(l_blk, -1))
        u_s_cand = torch.where(f_is_mix, f_blk + 1, f_blk)
        u_e_cand = torch.where(l_is_mix, l_blk - 1, l_blk)
        u_e_cl = u_e_cand.clamp(0, n_blk - 1)
        has_u_real = (u_s_cand <= u_e_cand) & blk_uniform[bi, u_e_cl] & (blk_last_doc[bi, u_e_cl] == u_docs)
        u_s_real = torch.where(has_u_real, u_start_blk[bi, u_e_cl], torch.full_like(u_s_cand, -1))
        u_e_real = torch.where(has_u_real, u_e_cand, torch.full_like(u_e_cand, -1))

        doc_run_m_start[bi, :n_u] = torch.where(u_clean, m_s, torch.full_like(m_s, -1))
        doc_run_u_start[bi, :n_u] = torch.where(u_clean, u_s_real, torch.full_like(u_s_real, -1))
        doc_run_u_end[bi, :n_u] = torch.where(u_clean, u_e_real, torch.full_like(u_e_real, -1))
        doc_run_m_end[bi, :n_u] = torch.where(u_clean, m_e, torch.full_like(m_e, -1))

    return {
        "n_blk": n_blk,
        "doc_blk": doc_blk, "ev_blk": ev_blk, "val_blk": val_blk,
        "blk_has_valid": blk_has_valid, "blk_uniform": blk_uniform, "blk_mixed": blk_mixed,
        "blk_doc_min": blk_doc_min, "blk_doc_max": blk_doc_max,
        "blk_ev_min": blk_ev_min, "blk_ev_max": blk_ev_max,
        "run_id": run_id, "eff_is_uniform": eff_is_uniform, "eff_doc": eff_doc,
        "eff_has_valid": eff_has_valid, "eff_last_valid_blk": eff_last_valid_blk,
        "u_start_blk": u_start_blk, "m_start_blk": m_start_blk,
        "prefix_max_ev": prefix_max_ev, "prefix_valid_cnt": prefix_valid_cnt,
        "doc_clean_up_to": doc_clean_up_to,
        "doc_first_pos_keys": doc_first_pos_keys, "doc_first_pos_vals": doc_first_pos_vals,
        "doc_uniq_count": doc_uniq_count,
        "doc_permits_clean": doc_permits_clean,
        "doc_run_m_start": doc_run_m_start, "doc_run_u_start": doc_run_u_start,
        "doc_run_u_end": doc_run_u_end, "doc_run_m_end": doc_run_m_end,
    }


def _scatter_single_micro(
    k_sl: torch.Tensor,          # [B, K, sl, m_len, d] FP64
    v_sl: torch.Tensor,          # [B, K, sl, m_len, d] FP64
    act_sl: torch.Tensor,        # [B, K, sl, m_len] bool
    cid_sl: torch.Tensor,        # [B, K, sl, m_len] int64 in [0..C-1]
    cs_sl: torch.Tensor | None,  # [B, K, sl, m_len] bool or None
    p_c: torch.Tensor | None,    # [C, d, r_eff] or None
    c_num: int,
    cov_mode: str,
    r_eff: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Scatter per-micro-block moments on ONE `<= 4 MiB` shard (ZERO `slice_backward`, overflow-guarded R2-9!)."""
    b, k_r, sl, m_len, d_m = k_sl.shape
    dev = k_sl.device
    act_f = act_sl.to(torch.float64)
    cid_d = cid_sl.unsqueeze(-1).expand(b, k_r, sl, m_len, d_m)

    w_b = torch.zeros((b, k_r, sl, c_num), dtype=torch.float64, device=dev)
    w_b.scatter_add_(3, cid_sl, act_f)

    v_b = torch.zeros((b, k_r, sl, c_num, d_m), dtype=torch.float64, device=dev)
    v_b.scatter_add_(3, cid_d, v_sl)

    w_b_safe = w_b.clamp_min(1.0)
    w_of_tok = w_b_safe.gather(3, cid_sl).unsqueeze(-1)
    kb_b = torch.zeros((b, k_r, sl, c_num, d_m), dtype=torch.float64, device=dev)
    kb_b.scatter_add_(3, cid_d, k_sl / w_of_tok)
    kb_b = torch.where((w_b > 0.0).unsqueeze(-1), kb_b, torch.zeros_like(kb_b))

    if cov_mode == "none":
        return w_b, kb_b, v_b, None

    kb_tok = kb_b.gather(3, cid_d)
    vb_tok = (v_b / w_b_safe.unsqueeze(-1)).gather(3, cid_d)
    gt1_tok = (w_b.detach() > 1.0).gather(3, cid_sl)
    c_mask = (act_sl if cs_sl is None else (act_sl & cs_sl)) & gt1_tok
    c_mask_e = c_mask.unsqueeze(-1)
    dk_tok = torch.where(c_mask_e, k_sl - kb_tok, torch.zeros_like(k_sl))
    v_cov = torch.where(c_mask_e, v_sl - vb_tok, torch.zeros_like(v_sl))
    r_dim = d_m if cov_mode == "full" else r_eff

    if c_num == 1:
        if cov_mode == "full":
            dz_all = dk_tok
        else:
            assert p_c is not None
            dz_all = torch.matmul(dk_tok, p_c[0])
        b_out = torch.matmul(v_cov.mT, dz_all).unsqueeze(3)
    else:
        m_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * sl * d_m * r_dim))
        if m_len <= m_step:
            if cov_mode == "full":
                c_sl = torch.matmul(v_cov.unsqueeze(-1), dk_tok.unsqueeze(-2))
            else:
                assert p_c is not None
                dz_sl = torch.matmul(dk_tok.unsqueeze(-2), p_c[cid_sl]).squeeze(-2)
                c_sl = torch.matmul(v_cov.unsqueeze(-1), dz_sl.unsqueeze(-2))
            ci_dr = cid_sl.unsqueeze(-1).unsqueeze(-1).expand(b, k_r, sl, m_len, d_m, r_dim)
            b_out = torch.zeros((b, k_r, sl, c_num, d_m, r_dim), dtype=torch.float64, device=dev)
            b_out.scatter_add_(3, ci_dr, c_sl)
        else:
            vc_parts = torch.split(v_cov, m_step, dim=3)
            dk_parts = torch.split(dk_tok, m_step, dim=3)
            ci_parts = torch.split(cid_sl, m_step, dim=3)
            b_out = torch.zeros((b, k_r, sl, c_num, d_m, r_dim), dtype=torch.float64, device=dev)
            for vc_m, dk_m, ci_m in zip(vc_parts, dk_parts, ci_parts):
                mc = vc_m.size(3)
                if cov_mode == "full":
                    c_m = torch.matmul(vc_m.unsqueeze(-1), dk_m.unsqueeze(-2))
                else:
                    assert p_c is not None
                    dz_m = torch.matmul(dk_m.unsqueeze(-2), p_c[ci_m]).squeeze(-2)
                    c_m = torch.matmul(vc_m.unsqueeze(-1), dz_m.unsqueeze(-2))
                ci_dr = ci_m.unsqueeze(-1).unsqueeze(-1).expand(b, k_r, sl, mc, d_m, r_dim)
                b_m = torch.zeros((b, k_r, sl, c_num, d_m, r_dim), dtype=torch.float64, device=dev)
                b_m.scatter_add_(3, ci_dr, c_m)
                b_out = b_out + b_m
    return w_b, kb_b, v_b, b_out


def _reduce_block_shard(
    k_sh: torch.Tensor,
    v_sh: torch.Tensor,
    act_sh: torch.Tensor,
    cid_sh: torch.Tensor,
    cs_sh: torch.Tensor | None,
    p_c: torch.Tensor | None,
    proj_p: torch.Tensor | None,
    c_num: int,
    cov_mode: str,
    r_eff: int,
    micro: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Bounded-depth (`<= 32 + log2(w_loc)`) streaming block moment reducer on ONE `<= 4 MiB` shard (ZERO `F.pad`, ZERO `slice_backward`)."""
    w_loc = k_sh.size(3)
    if w_loc <= micro:
        return _scatter_single_micro(k_sh, v_sh, act_sh, cid_sh, cs_sh, p_c, c_num, cov_mode, r_eff)
    k_parts = torch.split(k_sh, micro, dim=3)
    v_parts = torch.split(v_sh, micro, dim=3)
    a_parts = torch.split(act_sh, micro, dim=3)
    c_parts = torch.split(cid_sh, micro, dim=3)
    s_parts = [None] * len(k_parts) if cs_sh is None else torch.split(cs_sh, micro, dim=3)
    same_t = torch.ones((k_sh.size(0), k_sh.size(1), k_sh.size(2), c_num), dtype=torch.bool, device=k_sh.device)
    stack: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    for kp, vp, ap, cp, sp in zip(k_parts, v_parts, a_parts, c_parts, s_parts):
        cur_lvl = 0
        cw, ckb, cv, cb = _scatter_single_micro(kp, vp, ap, cp, sp, p_c, c_num, cov_mode, r_eff)
        while stack and stack[-1][0] == cur_lvl:
            _, pw, pkb, pv, pb = stack.pop()
            cw, ckb, cv, cb = _pa_combine(pw, pkb, pv, pb, cw, ckb, cv, cb, same_t, proj_p, cov_mode)
            cur_lvl += 1
        stack.append((cur_lvl, cw, ckb, cv, cb))
    fw, fkb, fv, fb = stack[0][1], stack[0][2], stack[0][3], stack[0][4]
    for idx_st in range(1, len(stack)):
        _, nw, nkb, nv, nb = stack[idx_st]
        fw, fkb, fv, fb = _pa_combine(fw, fkb, fv, fb, nw, nkb, nv, nb, same_t, proj_p, cov_mode)
    return fw, fkb, fv, fb


class _ScatterBlockMomentsShardedFn(torch.autograd.Function):
    """Sharded `<= 4 MiB` block-moment scatter tiled over 4D `(blk, b, k, c)` (`O(N)` mem, ZERO `slice_backward`, R4-8, R4-9, R5-7(C), R6-5(A/C)!)."""

    @staticmethod
    def forward(
        ctx,
        k_u: torch.Tensor,
        v_u: torch.Tensor,
        act_tok: torch.Tensor,
        cid_safe: torch.Tensor,
        c_safe_tok: torch.Tensor,
        anchors: torch.Tensor,
        bases_or_empty: torch.Tensor,
        proj_p: torch.Tensor,
        c_num: int,
        cov_mode: str,
        r_eff: int,
        sb: int,
        b_step: int = 0,
        k_step: int = 0,
        c_step: int = 0,
    ):
        b, k_r, n_blk, _, d_m = k_u.shape
        dev = k_u.device
        has_cov = cov_mode != "none"
        has_bases = bases_or_empty.numel() > 0
        bs_i = b if (b_step <= 0 or b_step >= b) else int(b_step)
        ks = k_r if (k_step <= 0 or k_step >= k_r) else int(k_step)
        cs = c_num if (c_step <= 0 or c_step >= c_num) else int(c_step)
        w_b = torch.empty((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
        kb_b = torch.empty((b, k_r, n_blk, c_num, d_m), dtype=torch.float64, device=dev)
        v_b = torch.empty((b, k_r, n_blk, c_num, d_m), dtype=torch.float64, device=dev)
        b_shards: list[torch.Tensor] = []
        sh_offs = [0]
        for i0 in range(0, n_blk, sb):
            sh_offs.append(min(n_blk, i0 + sb))
        n_bt = len(sh_offs) - 1
        with torch.no_grad():
            for bt in range(n_bt):
                i0, i1 = sh_offs[bt], sh_offs[bt + 1]
                for b0 in range(0, b, bs_i):
                    b1 = min(b, b0 + bs_i)
                    for k0 in range(0, k_r, ks):
                        k1 = min(k_r, k0 + ks)
                        k_b = k_u[b0:b1, k0:k1, i0:i1]
                        v_b_in = v_u[b0:b1, k0:k1, i0:i1]
                        act_b = act_tok[b0:b1, k0:k1, i0:i1]
                        cid_b = cid_safe[b0:b1, k0:k1, i0:i1]
                        cs_b = c_safe_tok[b0:b1, k0:k1, i0:i1] if has_cov else None
                        for c0 in range(0, c_num, cs):
                            c1 = min(c_num, c0 + cs)
                            c_sub = c1 - c0
                            if cov_mode == "low_rank":
                                if proj_p.ndim == 6:
                                    pp_c = proj_p[:, :, :, c0:c1]
                                    pc_sub = pp_c[0, 0, 0]
                                else:
                                    pc_sub = _get_cone_basis_cols(
                                        anchors[c0:c1],
                                        bases_or_empty[c0:c1] if has_bases else None,
                                        r_eff,
                                    )
                                    pp_c = pc_sub.view(1, 1, 1, c_sub, d_m, r_eff)
                            else:
                                pc_sub = None
                                pp_c = None
                            if cs == c_num:
                                ws, kbs, vs, bs = _reduce_block_shard(
                                    k_b, v_b_in, act_b, cid_b, cs_b,
                                    pc_sub, pp_c, c_num, cov_mode, r_eff,
                                )
                            else:
                                in_c = act_b & (cid_b >= c0) & (cid_b < c1)
                                loc_cid = torch.where(in_c, cid_b - c0, torch.zeros_like(cid_b))
                                in_ce = in_c.unsqueeze(-1)
                                k_c = torch.where(in_ce, k_b, torch.zeros_like(k_b))
                                v_c = torch.where(in_ce, v_b_in, torch.zeros_like(v_b_in))
                                cs_c = None if cs_b is None else (cs_b & in_c)
                                ws, kbs, vs, bs = _reduce_block_shard(
                                    k_c, v_c, in_c, loc_cid, cs_c,
                                    pc_sub, pp_c, c_sub, cov_mode, r_eff,
                                )
                            w_b[b0:b1, k0:k1, i0:i1, c0:c1].copy_(ws)
                            kb_b[b0:b1, k0:k1, i0:i1, c0:c1].copy_(kbs)
                            v_b[b0:b1, k0:k1, i0:i1, c0:c1].copy_(vs)
                            if has_cov:
                                assert bs is not None
                                b_shards.append(bs)
        non_diff: list[torch.Tensor] = [w_b]
        if not k_u.requires_grad:
            non_diff.append(kb_b)
        if not v_u.requires_grad:
            non_diff.append(v_b)
        if has_cov and not (k_u.requires_grad or v_u.requires_grad):
            non_diff.extend(b_shards)
        ctx.mark_non_differentiable(*non_diff)
        ctx.save_for_backward(k_u, v_u, act_tok, cid_safe, c_safe_tok, anchors, bases_or_empty, proj_p)
        ctx.c_num = c_num
        ctx.cov_mode = cov_mode
        ctx.r_eff = r_eff
        ctx.sh_offs = tuple(sh_offs)
        ctx.b_step = bs_i
        ctx.k_step = ks
        ctx.c_step = cs
        return (w_b, kb_b, v_b, *b_shards)

    @staticmethod
    def backward(ctx, gw_b, gkb_b, gv_b, *gb_shards):
        k_u, v_u, act_tok, cid_safe, c_safe_tok, anchors, bases_or_empty, proj_p = ctx.saved_tensors
        b, k_r, _, _, d_m = k_u.shape
        c_num = ctx.c_num
        cov_mode = ctx.cov_mode
        r_eff = ctx.r_eff
        sh_offs = ctx.sh_offs
        bs_i = ctx.b_step
        ks = ctx.k_step
        cs = ctx.c_step
        has_cov = cov_mode != "none"
        has_bases = bases_or_empty.numel() > 0
        need_k = ctx.needs_input_grad[0]
        need_v = ctx.needs_input_grad[1]
        grad_k = torch.zeros_like(k_u) if need_k else None
        grad_v = torch.zeros_like(v_u) if need_v else None
        if not (need_k or need_v):
            return (None,) * 15

        n_bt = len(sh_offs) - 1
        s_idx = 0
        with torch.enable_grad():
            for bt in range(n_bt):
                i0, i1 = sh_offs[bt], sh_offs[bt + 1]
                for b0 in range(0, b, bs_i):
                    b1 = min(b, b0 + bs_i)
                    for k0 in range(0, k_r, ks):
                        k1 = min(k_r, k0 + ks)
                        act_b = act_tok[b0:b1, k0:k1, i0:i1]
                        cid_b = cid_safe[b0:b1, k0:k1, i0:i1]
                        cs_b = c_safe_tok[b0:b1, k0:k1, i0:i1] if has_cov else None
                        for c0 in range(0, c_num, cs):
                            c1 = min(c_num, c0 + cs)
                            c_sub = c1 - c0
                            k_sl = k_u[b0:b1, k0:k1, i0:i1].detach().requires_grad_(need_k)
                            v_sl = v_u[b0:b1, k0:k1, i0:i1].detach().requires_grad_(need_v)
                            if cov_mode == "low_rank":
                                if proj_p.ndim == 6:
                                    pp_c = proj_p[:, :, :, c0:c1]
                                    pc_sub = pp_c[0, 0, 0]
                                else:
                                    pc_sub = _get_cone_basis_cols(
                                        anchors[c0:c1],
                                        bases_or_empty[c0:c1] if has_bases else None,
                                        r_eff,
                                    )
                                    pp_c = pc_sub.view(1, 1, 1, c_sub, d_m, r_eff)
                            else:
                                pc_sub = None
                                pp_c = None
                            if cs == c_num:
                                _, kbs, vs, bs = _reduce_block_shard(
                                    k_sl, v_sl, act_b, cid_b, cs_b,
                                    pc_sub, pp_c, c_num, cov_mode, r_eff,
                                )
                            else:
                                in_c = act_b & (cid_b >= c0) & (cid_b < c1)
                                loc_cid = torch.where(in_c, cid_b - c0, torch.zeros_like(cid_b))
                                in_ce = in_c.unsqueeze(-1)
                                k_c = torch.where(in_ce, k_sl, torch.zeros_like(k_sl))
                                v_c = torch.where(in_ce, v_sl, torch.zeros_like(v_sl))
                                cs_c = None if cs_b is None else (cs_b & in_c)
                                _, kbs, vs, bs = _reduce_block_shard(
                                    k_c, v_c, in_c, loc_cid, cs_c,
                                    pc_sub, pp_c, c_sub, cov_mode, r_eff,
                                )
                            outs = []
                            g_outs = []
                            if gkb_b is not None and kbs.requires_grad:
                                outs.append(kbs)
                                g_outs.append(gkb_b[b0:b1, k0:k1, i0:i1, c0:c1])
                            if gv_b is not None and vs.requires_grad:
                                outs.append(vs)
                                g_outs.append(gv_b[b0:b1, k0:k1, i0:i1, c0:c1])
                            if has_cov and bs is not None and bs.requires_grad and s_idx < len(gb_shards) and gb_shards[s_idx] is not None:
                                outs.append(bs)
                                g_outs.append(gb_shards[s_idx])
                            if has_cov:
                                s_idx += 1
                            if not outs:
                                continue
                            inps = []
                            if need_k:
                                inps.append(k_sl)
                            if need_v:
                                inps.append(v_sl)
                            grads = torch.autograd.grad(outs, inps, g_outs, allow_unused=True)
                            with torch.no_grad():
                                gi = 0
                                if need_k:
                                    if grads[gi] is not None:
                                        grad_k[b0:b1, k0:k1, i0:i1].add_(grads[gi])
                                    gi += 1
                                if need_v:
                                    if grads[gi] is not None:
                                        grad_v[b0:b1, k0:k1, i0:i1].add_(grads[gi])
        return (grad_k, grad_v, None, None, None, None, None, None, None, None, None, None, None, None, None)


def _build_cone_level_prefix(
    k_blk: torch.Tensor,         # [B, K, n_blk, w_loc, d] FP64 (masked clean)
    v_blk: torch.Tensor,         # [B, K, n_blk, w_loc, d] FP64 (masked clean)
    act_tok: torch.Tensor,       # [B, K, n_blk, w_loc] bool (valid & in uniform block)
    cell_id: torch.Tensor,       # [B, K, n_blk, w_loc] int64 in [0..C-1]
    anchors: torch.Tensor,       # [C, d] FP64 unit vectors
    bases: torch.Tensor | None,  # [C, d, d] FP64 orthonormal or None (implicit Householder -> R6-5(C)!)
    run_id: torch.Tensor,        # [B, n_blk] int64
    *,
    n_rail: int,
    use_first_order: bool,
    low_rank: int | None,
) -> dict[str, Any]:
    """Build `O(N)`-memory, `O(N log N)`-work parallel-axis geometric prefix summaries for `C` cones.

    - Bounded-depth (`micro <= 32`) binary-tree parallel-axis reduction inside huge blocks (fixes R2-6!).
    - Pre-matmul overflow-safe covariance guard (fixes R2-9: `[-1e308, 1e308]` never poisons backward!).
    - 100% ZERO-SVD for BOTH full and low-rank covariance, plus subnormal floors on `R_pre` & `eta_pre`!
    """
    b, k_r, n_blk, w_loc, d_m = k_blk.shape
    c_num = anchors.size(0)
    dev = k_blk.device

    act_e = act_tok.unsqueeze(-1)
    k_u = torch.where(act_e, k_blk, torch.zeros_like(k_blk))
    v_u = torch.where(act_e, v_blk, torch.zeros_like(v_blk))
    cid_safe = torch.where(act_tok, cell_id, torch.zeros_like(cell_id))
    cid_d = cid_safe.unsqueeze(-1).expand(b, k_r, n_blk, w_loc, d_m)

    # First compute detached per-block norms & overflow safety flags BEFORE any covariance matmul (fixes R2-9!)
    with torch.no_grad():
        ku_det = k_u.detach()
        vu_det = v_u.detach()
        k_rec_n = _safe_l2_norm(ku_det, dim=-1, keepdim=False, upper=True)
        v_rec_n = _safe_l2_norm(vu_det, dim=-1, keepdim=False, upper=True)
        kn_b = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
        vn_b = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
        kn_b.scatter_reduce_(3, cid_safe, torch.where(act_tok, k_rec_n, torch.zeros_like(k_rec_n)), reduce="amax", include_self=True)
        vn_b.scatter_reduce_(3, cid_safe, torch.where(act_tok, v_rec_n, torch.zeros_like(v_rec_n)), reduce="amax", include_self=True)
        w_b_det = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
        w_b_det.scatter_add_(3, cid_safe, act_tok.to(torch.float64))

        kn_pre = _segmented_scan_vec(kn_b, run_id, "max")
        vn_pre = _segmented_scan_vec(vn_b, run_id, "max")
        w_pre_det = _segmented_scan_vec(w_b_det, run_id, "add")
        vsum_safe_b, cov_safe_b = _check_summary_overflow_safe(w_pre_det, vn_pre, kn_pre, kn_pre, use_first_order)
        # Propagate safety strictly monotonically across run so unsafe blocks never corrupt prefix scan!
        vsum_safe_pre = _segmented_scan_vec(vsum_safe_b.to(torch.int64), run_id, "min") > 0
        cov_safe_pre = _segmented_scan_vec(cov_safe_b.to(torch.int64), run_id, "min") > 0
        # Per-token safety masks inside each block
        v_safe_tok = vsum_safe_pre.gather(3, cid_safe)
        c_safe_tok = cov_safe_pre.gather(3, cid_safe)

    v_u_safe = torch.where(v_safe_tok.unsqueeze(-1), v_u, torch.zeros_like(v_u))

    cov_mode = "none"
    r_eff = d_m
    proj_p = torch.zeros((1,), dtype=torch.float64, device=dev)
    p_c_all: torch.Tensor | None = None
    if use_first_order:
        if low_rank is None or int(low_rank) >= d_m:
            cov_mode = "full"
        else:
            r_eff = int(low_rank)
            cov_mode = "low_rank"
            if c_num * d_m * r_eff <= (_WORK_MEM_BUDGET // 4):
                p_c_all = _get_cone_basis_cols(anchors, bases, r_eff)
                proj_p = p_c_all.view(1, 1, 1, c_num, d_m, r_eff)

    # Sharded <= 4 MiB bounded-depth block scatter + parallel-axis prefix scan tiled over 4D (blk, b, k, c) (R4-8, R4-9, R5-7(C), R6-5(A/C)!)
    micro = 32
    r_dim = d_m if cov_mode == "full" else r_eff
    b_step = b
    k_step = k_r
    c_step = c_num
    budget_g = _WORK_MEM_BUDGET // 4
    if cov_mode == "none":
        sb_geo = max(2, int(math.ceil(math.sqrt(float(max(1, n_blk))))))
    else:
        dr = max(1, d_m * r_dim)
        if b * k_r * c_num * dr <= budget_g:
            per_blk_sc = b * k_r * (c_num if c_num == 1 else max(c_num, min(w_loc, micro))) * dr
            sb_cap = max(1, budget_g // max(1, per_blk_sc))
            sb_geo = min(max(2, int(math.ceil(math.sqrt(float(max(1, n_blk)))))), sb_cap)
        else:
            sb_geo = 1
            max_bkc = max(1, budget_g // dr)
            c_step = min(c_num, max_bkc)
            k_step = min(k_r, max(1, max_bkc // c_step))
            b_step = min(b, max(1, max_bkc // (c_step * k_step)))

    blk_offs_list = [0]
    for i0 in range(0, n_blk, sb_geo):
        blk_offs_list.append(min(n_blk, i0 + sb_geo))
    blk_offs_t = tuple(blk_offs_list)
    n_bt = len(blk_offs_t) - 1
    n_batch_t = (b + b_step - 1) // b_step
    n_kt = (k_r + k_step - 1) // k_step
    n_ct = (c_num + c_step - 1) // c_step

    bases_arg = torch.zeros((0,), dtype=torch.float64, device=dev) if bases is None else bases
    sc_out = _ScatterBlockMomentsShardedFn.apply(
        k_u, v_u_safe, act_tok, cid_safe, c_safe_tok, anchors, bases_arg, proj_p,
        c_num, cov_mode, r_eff, sb_geo, b_step, k_step, c_step,
    )
    w_b, kb_b, v_b = sc_out[0], sc_out[1], sc_out[2]
    b_in_shards = tuple(sc_out[3:])

    b_pre_shards: tuple[torch.Tensor, ...] | None = None
    cov_b_pre_grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]] | None = None
    if cov_mode == "none":
        b_dummy = torch.zeros((1,), dtype=torch.float64, device=dev)
        w_pre, kb_pre, v_pre, _ = _ParallelAxisCenterScanFn.apply(
            w_b, kb_b, v_b, b_dummy, run_id, proj_p, cov_mode
        )
    elif n_batch_t == 1 and n_kt == 1 and n_ct == 1:
        scan_out = _ParallelAxisCenterScanShardedFn.apply(
            w_b, kb_b, v_b, run_id, proj_p, cov_mode, sb_geo, *b_in_shards,
        )
        w_pre, kb_pre, v_pre = scan_out[0], scan_out[1], scan_out[2]
        b_pre_shards = tuple(scan_out[3:])
        cov_b_pre_grid = (n_bt, 1, 1, 1, b, k_r, c_num, blk_offs_t)
    else:
        # Tiled 4D (b, k, c) parallel-axis scans: ZERO `slice_backward` via `torch.split`, EVERY shard <= 4 MiB (R5-7(C), R6-5(A)!)
        b_lens = [min(b_step, b - bt_i * b_step) for bt_i in range(n_batch_t)]
        k_lens = [min(k_step, k_r - kt * k_step) for kt in range(n_kt)]
        c_lens = [min(c_step, c_num - ct * c_step) for ct in range(n_ct)]
        w_b_sp = torch.split(w_b, b_lens, dim=0)
        kb_b_sp = torch.split(kb_b, b_lens, dim=0)
        v_b_sp = torch.split(v_b, b_lens, dim=0)
        rid_b_sp = torch.split(run_id, b_lens, dim=0)
        b_out_flat: list[torch.Tensor | None] = [None] * (n_bt * n_batch_t * n_kt * n_ct)
        w_b_rows: list[torch.Tensor] = []
        kb_b_rows: list[torch.Tensor] = []
        v_b_rows: list[torch.Tensor] = []
        for batch_t in range(n_batch_t):
            w_k_sp = torch.split(w_b_sp[batch_t], k_lens, dim=1)
            kb_k_sp = torch.split(kb_b_sp[batch_t], k_lens, dim=1)
            v_k_sp = torch.split(v_b_sp[batch_t], k_lens, dim=1)
            rid_sub = rid_b_sp[batch_t]
            w_k_rows: list[torch.Tensor] = []
            kb_k_rows: list[torch.Tensor] = []
            v_k_rows: list[torch.Tensor] = []
            for kt in range(n_kt):
                w_kc_sp = torch.split(w_k_sp[kt], c_lens, dim=3)
                kb_kc_sp = torch.split(kb_k_sp[kt], c_lens, dim=3)
                v_kc_sp = torch.split(v_k_sp[kt], c_lens, dim=3)
                w_c_cols: list[torch.Tensor] = []
                kb_c_cols: list[torch.Tensor] = []
                v_c_cols: list[torch.Tensor] = []
                c0 = 0
                for ct in range(n_ct):
                    c1 = c0 + c_lens[ct]
                    tile_in = tuple(
                        b_in_shards[((bt * n_batch_t + batch_t) * n_kt + kt) * n_ct + ct]
                        for bt in range(n_bt)
                    )
                    if cov_mode != "low_rank":
                        pp_tile = proj_p
                    elif proj_p.ndim == 6:
                        pp_tile = proj_p[:, :, :, c0:c1]
                    else:
                        pp_tile = _get_cone_basis_cols(
                            anchors[c0:c1], None if bases is None else bases[c0:c1], r_eff,
                        ).view(1, 1, 1, c1 - c0, d_m, r_eff)
                    sc_tile = _ParallelAxisCenterScanShardedFn.apply(
                        w_kc_sp[ct], kb_kc_sp[ct], v_kc_sp[ct], rid_sub, pp_tile, cov_mode, sb_geo, *tile_in,
                    )
                    w_c_cols.append(sc_tile[0])
                    kb_c_cols.append(sc_tile[1])
                    v_c_cols.append(sc_tile[2])
                    for bt in range(n_bt):
                        b_out_flat[((bt * n_batch_t + batch_t) * n_kt + kt) * n_ct + ct] = sc_tile[3 + bt]
                    c0 = c1
                w_k_rows.append(w_c_cols[0] if n_ct == 1 else torch.cat(w_c_cols, dim=3))
                kb_k_rows.append(kb_c_cols[0] if n_ct == 1 else torch.cat(kb_c_cols, dim=3))
                v_k_rows.append(v_c_cols[0] if n_ct == 1 else torch.cat(v_c_cols, dim=3))
            w_b_rows.append(w_k_rows[0] if n_kt == 1 else torch.cat(w_k_rows, dim=1))
            kb_b_rows.append(kb_k_rows[0] if n_kt == 1 else torch.cat(kb_k_rows, dim=1))
            v_b_rows.append(v_k_rows[0] if n_kt == 1 else torch.cat(v_k_rows, dim=1))
        w_pre = w_b_rows[0] if n_batch_t == 1 else torch.cat(w_b_rows, dim=0)
        kb_pre = kb_b_rows[0] if n_batch_t == 1 else torch.cat(kb_b_rows, dim=0)
        v_pre = v_b_rows[0] if n_batch_t == 1 else torch.cat(v_b_rows, dim=0)
        b_pre_shards = tuple(t for t in b_out_flat if t is not None)
        cov_b_pre_grid = (n_bt, n_batch_t, n_kt, n_ct, b_step, k_step, c_step, blk_offs_t)

    # Detached `O(N)`-memory geometric bounds + outward-certified `R_tri, R_box, R_cyl` + conservative `eta`!
    with torch.no_grad():
        k_lo_b = torch.full((b, k_r, n_blk, c_num, d_m), _INF_BOX, dtype=torch.float64, device=dev)
        k_hi_b = torch.full((b, k_r, n_blk, c_num, d_m), -_INF_BOX, dtype=torch.float64, device=dev)
        k_lo_src = torch.where(act_e, ku_det, torch.full_like(ku_det, _INF_BOX))
        k_hi_src = torch.where(act_e, ku_det, torch.full_like(ku_det, -_INF_BOX))
        k_lo_b.scatter_reduce_(3, cid_d, k_lo_src, reduce="amin", include_self=True)
        k_hi_b.scatter_reduce_(3, cid_d, k_hi_src, reduce="amax", include_self=True)

        anc_tok = anchors[cid_safe]
        dist_anc = _safe_l2_norm(ku_det - anc_tok, dim=-1, keepdim=False)
        s_axial = (ku_det * anc_tok).sum(dim=-1)
        p_perp = ku_det - s_axial.unsqueeze(-1) * anc_tok
        r_perp_tok = _safe_l2_norm(p_perp, dim=-1, keepdim=False)

        r_anc_b = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
        a_min_b = torch.full((b, k_r, n_blk, c_num), _INF_BOX, dtype=torch.float64, device=dev)
        a_max_b = torch.full((b, k_r, n_blk, c_num), -_INF_BOX, dtype=torch.float64, device=dev)
        r_perp_b = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
        r_anc_b.scatter_reduce_(3, cid_safe, torch.where(act_tok, dist_anc, torch.zeros_like(dist_anc)), reduce="amax", include_self=True)
        a_min_b.scatter_reduce_(3, cid_safe, torch.where(act_tok, s_axial, torch.full_like(s_axial, _INF_BOX)), reduce="amin", include_self=True)
        a_max_b.scatter_reduce_(3, cid_safe, torch.where(act_tok, s_axial, torch.full_like(s_axial, -_INF_BOX)), reduce="amax", include_self=True)
        r_perp_b.scatter_reduce_(3, cid_safe, torch.where(act_tok, r_perp_tok, torch.zeros_like(r_perp_tok)), reduce="amax", include_self=True)

        k_lo_pre = _segmented_scan_vec(k_lo_b, run_id, "min")
        k_hi_pre = _segmented_scan_vec(k_hi_b, run_id, "max")
        r_anc_pre = _segmented_scan_vec(r_anc_b, run_id, "max")
        a_min_pre = _segmented_scan_vec(a_min_b, run_id, "min")
        a_max_pre = _segmented_scan_vec(a_max_b, run_id, "max")
        r_perp_pre = _segmented_scan_vec(r_perp_b, run_id, "max")

        has_c = w_pre.detach() > 0.0
        gt1 = w_pre.detach() > 1.0
        k_lo_pre = torch.where(has_c.unsqueeze(-1), k_lo_pre, torch.zeros_like(k_lo_pre))
        k_hi_pre = torch.where(has_c.unsqueeze(-1), k_hi_pre, torch.zeros_like(k_hi_pre))

        # Independently outward-certified R_tri, R_box, R_cyl BEFORE taking min (bounded depth + subnormal floor -> B7 & R2-6!)
        kb_det = kb_pre.detach()
        anc_v = anchors.view(1, 1, 1, c_num, d_m)
        eps_a = (_safe_l2_norm(anchors, dim=-1, keepdim=False) - 1.0).abs().view(1, 1, 1, c_num)
        depth_f = float(min(w_loc, micro)) + 6.0 + 2.0 * math.log2(max(2, n_rail))
        r_sub_geo = torch.where(kn_pre > 0.0, torch.full_like(kn_pre, 4.0 * math.sqrt(float(d_m)) * _SUB64), torch.zeros_like(kn_pre))

        r_tri_raw = r_anc_pre + _safe_l2_norm(kb_det - anc_v, dim=-1, keepdim=False)
        err_tri = (4.0 * d_m + 24.0) * depth_f * _U64 * (kn_pre + 1.0) + r_sub_geo
        r_tri_cert = r_tri_raw * (1.0 + 16.0 * _U64) + err_tri

        half_box = torch.maximum((kb_det - k_lo_pre).abs(), (k_hi_pre - kb_det).abs())
        r_box_raw = _safe_l2_norm(half_box, dim=-1, keepdim=False)
        err_box = (4.0 * d_m + 24.0) * depth_f * _U64 * kn_pre + r_sub_geo
        r_box_cert = r_box_raw * (1.0 + 16.0 * _U64) + err_box

        s_bar = (kb_det * anc_v).sum(dim=-1)
        p_bar_n = _safe_l2_norm(kb_det - s_bar.unsqueeze(-1) * anc_v, dim=-1, keepdim=False)
        axial_span = torch.maximum((s_bar - a_min_pre).clamp_min(0.0), (a_max_pre - s_bar).clamp_min(0.0))
        r_cyl_raw = torch.hypot(axial_span, r_perp_pre + p_bar_n)
        err_cyl = (6.0 * d_m + 32.0) * depth_f * _U64 * kn_pre + 4.0 * eps_a * kn_pre + r_sub_geo
        r_cyl_cert = r_cyl_raw * (1.0 + 16.0 * _U64) + err_cyl

        r_pre = torch.where(gt1, torch.minimum(torch.minimum(r_tri_cert, r_box_cert), r_cyl_cert), torch.zeros_like(r_cyl_cert))
        # Explicit arithmetic validity flag (NEVER rely solely on `r_pre=+inf` inside `min(delta_box, delta_ball)` -> fixes R3-2!)
        summary_valid_pre = (
            (~has_c)
            | (
                vsum_safe_pre
                & torch.isfinite(kb_det).all(dim=-1)
                & torch.isfinite(v_pre.detach()).all(dim=-1)
                & torch.isfinite(r_pre)
            )
        )
        r_pre = torch.where(summary_valid_pre, r_pre, torch.full_like(r_pre, float("inf")))

        # Conservative Cauchy-Schwarz + bounded-depth FP64 enclosure + dimension-aware subnormal floor (fixes B8, R3-1, R3-3, R4-9!)
        cov_b_out: torch.Tensor | None = None
        cov_a_out: torch.Tensor | None = None
        cov_eta_out: torch.Tensor | None = None
        if use_first_order:
            assert b_pre_shards is not None
            cov_b_out = b_pre_shards[0] if len(b_pre_shards) == 1 else None
            v_sc_b = vn_b.clamp_min(_SUB64)
            v_sc_tok = v_sc_b.gather(3, cid_safe)
            v_sq_scaled = torch.where(act_tok, (v_rec_n / v_sc_tok) ** 2, torch.zeros_like(v_rec_n))
            v_sq_sum = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
            v_sq_sum.scatter_add_(3, cid_safe, v_sq_scaled)
            sv_b = torch.where(w_b.detach() > 0.0, v_sc_b * (v_sq_sum.clamp_min(0.0) * (1.0 + float(w_loc + 4) * _U64)).sqrt(), torch.zeros_like(v_sq_sum))
            cov_sub_geo = torch.where(
                (vn_pre > 0.0) & (kn_pre > 0.0),
                4.0 * float(d_m * d_m) * w_pre.detach() * _SUB64 * (1.0 + vn_pre + kn_pre),
                torch.zeros_like(vn_pre),
            )

            if cov_mode == "full":
                sv_pre = _pa_scan_kperp_nograd(
                    w_b.detach(), kb_b.detach(), torch.zeros_like(sv_b), sv_b,
                    run_id, None,
                )[1]
                eta_fp64 = 32.0 * (d_m + 4.0) * depth_f * _U64 * sv_pre * w_pre.detach().clamp_min(0.0).sqrt() * kn_pre + cov_sub_geo
                cov_eta_out = torch.where(gt1, eta_fp64, torch.zeros_like(eta_fp64))
            else:
                cov_a_out = proj_p if p_c_all is not None else None
                kb_tok_d = kb_b.detach().gather(3, cid_d)
                dk_tok_d = torch.where(act_e, ku_det - kb_tok_d, torch.zeros_like(ku_det))
                if c_num == 1:
                    p0 = p_c_all[0] if p_c_all is not None else _get_cone_basis_cols(anchors, bases, r_eff)[0]
                    dz_d = torch.matmul(dk_tok_d, p0)
                    dk_p_d = torch.matmul(dz_d, p0.mT)
                    kp_n = _safe_l2_norm(dk_tok_d - dk_p_d, dim=-1, keepdim=False)
                    kp_sc_b = torch.where(act_tok, kp_n, torch.zeros_like(kp_n)).amax(dim=-1, keepdim=True)
                    kp_sc_safe = kp_sc_b.clamp_min(_SUB64)
                    kp_sq_tok = torch.where(act_tok, (kp_n / kp_sc_safe) ** 2, torch.zeros_like(kp_n))
                    kp_sq_sum = kp_sq_tok.sum(dim=-1, keepdim=True)
                    skp_b = torch.where(
                        w_b.detach() > 0.0,
                        kp_sc_safe * (kp_sq_sum.clamp_min(0.0) * (1.0 + float(w_loc + 4) * _U64)).sqrt(),
                        torch.zeros_like(kp_sq_sum),
                    )
                    skp_pre, sv_pre = _pa_scan_kperp_nograd(
                        w_b.detach(), kb_b.detach(), skp_b, sv_b, run_id, p0.view(1, 1, 1, 1, d_m, r_eff),
                    )
                elif p_c_all is not None:
                    p_c = p_c_all
                    # Chunked over blocks AND tokens so `p_t` stays strictly <= 4 MiB even for huge `w_loc` (fixes R4-9 & R5-7(D)!)
                    skp_b = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
                    blk_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * w_loc * d_m * r_eff))
                    for blk0 in range(0, n_blk, blk_step):
                        blk1 = min(n_blk, blk0 + blk_step)
                        dk_sl = dk_tok_d[:, :, blk0:blk1]
                        ci_sl = cid_safe[:, :, blk0:blk1]
                        ac_sl = act_tok[:, :, blk0:blk1]
                        tok_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * (blk1 - blk0) * d_m * r_eff))
                        if w_loc <= tok_step:
                            p_sl = p_c[ci_sl]
                            dz_sl = torch.matmul(dk_sl.unsqueeze(-2), p_sl).squeeze(-2)
                            dk_p_sl = torch.matmul(dz_sl.unsqueeze(-2), p_sl.mT).squeeze(-2)
                            kp_n_sl = _safe_l2_norm(dk_sl - dk_p_sl, dim=-1, keepdim=False)
                        else:
                            kp_n_sl = torch.empty((b, k_r, blk1 - blk0, w_loc), dtype=torch.float64, device=dev)
                            for t0 in range(0, w_loc, tok_step):
                                t1 = min(w_loc, t0 + tok_step)
                                dk_t = dk_sl[:, :, :, t0:t1]
                                p_t = p_c[ci_sl[:, :, :, t0:t1]]
                                dz_t = torch.matmul(dk_t.unsqueeze(-2), p_t).squeeze(-2)
                                dk_p_t = torch.matmul(dz_t.unsqueeze(-2), p_t.mT).squeeze(-2)
                                kp_n_sl[:, :, :, t0:t1] = _safe_l2_norm(dk_t - dk_p_t, dim=-1, keepdim=False)
                        kp_sc_sl = torch.zeros((b, k_r, blk1 - blk0, c_num), dtype=torch.float64, device=dev)
                        kp_sc_sl.scatter_reduce_(3, ci_sl, torch.where(ac_sl, kp_n_sl, torch.zeros_like(kp_n_sl)), reduce="amax", include_self=True)
                        kp_sc_safe = kp_sc_sl.clamp_min(_SUB64)
                        kp_sq_sl = torch.where(ac_sl, (kp_n_sl / kp_sc_safe.gather(3, ci_sl)) ** 2, torch.zeros_like(kp_n_sl))
                        kp_sq_sum = torch.zeros((b, k_r, blk1 - blk0, c_num), dtype=torch.float64, device=dev)
                        kp_sq_sum.scatter_add_(3, ci_sl, kp_sq_sl)
                        skp_b[:, :, blk0:blk1] = torch.where(
                            w_b.detach()[:, :, blk0:blk1] > 0.0,
                            kp_sc_safe * (kp_sq_sum.clamp_min(0.0) * (1.0 + float(w_loc + 4) * _U64)).sqrt(),
                            torch.zeros_like(kp_sq_sum),
                        )
                    skp_pre, sv_pre = _pa_scan_kperp_nograd(w_b.detach(), kb_b.detach(), skp_b, sv_b, run_id, cov_a_out)
                else:
                    # Huge `C * d * r > 4 MiB`: tile over `c_step` so implicit Householder columns stay <= 4 MiB (R6-5(C)!)
                    skp_pre = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
                    sv_pre = torch.zeros((b, k_r, n_blk, c_num), dtype=torch.float64, device=dev)
                    c_tile = max(1, (_WORK_MEM_BUDGET // 4) // max(1, d_m * r_eff))
                    for c0 in range(0, c_num, c_tile):
                        c1 = min(c_num, c0 + c_tile)
                        c_sub = c1 - c0
                        p_sub = _get_cone_basis_cols(anchors[c0:c1], None if bases is None else bases[c0:c1], r_eff)
                        skp_bc = torch.zeros((b, k_r, n_blk, c_sub), dtype=torch.float64, device=dev)
                        blk_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * w_loc * d_m * r_eff))
                        for blk0 in range(0, n_blk, blk_step):
                            blk1 = min(n_blk, blk0 + blk_step)
                            dk_sl = dk_tok_d[:, :, blk0:blk1]
                            ci_sl = cid_safe[:, :, blk0:blk1]
                            ac_sl = act_tok[:, :, blk0:blk1] & (ci_sl >= c0) & (ci_sl < c1)
                            loc_ci = torch.where(ac_sl, ci_sl - c0, torch.zeros_like(ci_sl))
                            tok_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * (blk1 - blk0) * d_m * r_eff))
                            kp_n_sl = torch.empty((b, k_r, blk1 - blk0, w_loc), dtype=torch.float64, device=dev)
                            for t0 in range(0, w_loc, tok_step):
                                t1 = min(w_loc, t0 + tok_step)
                                dk_t = dk_sl[:, :, :, t0:t1]
                                p_t = p_sub[loc_ci[:, :, :, t0:t1]]
                                dz_t = torch.matmul(dk_t.unsqueeze(-2), p_t).squeeze(-2)
                                dk_p_t = torch.matmul(dz_t.unsqueeze(-2), p_t.mT).squeeze(-2)
                                kp_n_sl[:, :, :, t0:t1] = _safe_l2_norm(dk_t - dk_p_t, dim=-1, keepdim=False)
                            kp_sc_sl = torch.zeros((b, k_r, blk1 - blk0, c_sub), dtype=torch.float64, device=dev)
                            kp_sc_sl.scatter_reduce_(3, loc_ci, torch.where(ac_sl, kp_n_sl, torch.zeros_like(kp_n_sl)), reduce="amax", include_self=True)
                            kp_sc_safe = kp_sc_sl.clamp_min(_SUB64)
                            kp_sq_sl = torch.where(ac_sl, (kp_n_sl / kp_sc_safe.gather(3, loc_ci)) ** 2, torch.zeros_like(kp_n_sl))
                            kp_sq_sum = torch.zeros((b, k_r, blk1 - blk0, c_sub), dtype=torch.float64, device=dev)
                            kp_sq_sum.scatter_add_(3, loc_ci, kp_sq_sl)
                            skp_bc[:, :, blk0:blk1] = torch.where(
                                w_b.detach()[:, :, blk0:blk1, c0:c1] > 0.0,
                                kp_sc_safe * (kp_sq_sum.clamp_min(0.0) * (1.0 + float(w_loc + 4) * _U64)).sqrt(),
                                torch.zeros_like(kp_sq_sum),
                            )
                        sk_c, sv_c = _pa_scan_kperp_nograd(
                            w_b.detach()[:, :, :, c0:c1], kb_b.detach()[:, :, :, c0:c1],
                            skp_bc, sv_b[:, :, :, c0:c1], run_id, p_sub.view(1, 1, 1, c_sub, d_m, r_eff),
                        )
                        skp_pre[:, :, :, c0:c1] = sk_c
                        sv_pre[:, :, :, c0:c1] = sv_c
                eta_math = sv_pre * skp_pre
                eta_fp64 = 32.0 * (d_m + 4.0) * depth_f * _U64 * sv_pre * w_pre.detach().clamp_min(0.0).sqrt() * kn_pre + cov_sub_geo
                cov_eta_out = torch.where(gt1, eta_math * (1.0 + 32.0 * _U64) + eta_fp64, torch.zeros_like(eta_math))
            # Check shard-by-shard finiteness across 4D (bt, batch_t, kt, ct) grid (NEVER concatenate shards -> R4-9, R5-7(C), R6-5(A)!)
            cov_fin_pre = torch.ones((b, k_r, n_blk, c_num), dtype=torch.bool, device=dev)
            for bt in range(n_bt):
                i0, i1 = blk_offs_t[bt], blk_offs_t[bt + 1]
                for batch_t in range(n_batch_t):
                    b0 = batch_t * b_step
                    b1 = min(b, b0 + b_step)
                    for kt in range(n_kt):
                        k0 = kt * k_step
                        k1 = min(k_r, k0 + k_step)
                        for ct in range(n_ct):
                            c0 = ct * c_step
                            c1 = min(c_num, c0 + c_step)
                            b_sh = b_pre_shards[((bt * n_batch_t + batch_t) * n_kt + kt) * n_ct + ct]
                            cov_fin_pre[b0:b1, k0:k1, i0:i1, c0:c1] = torch.isfinite(b_sh.detach()).all(dim=(-2, -1))
            cov_valid_pre = cov_safe_pre & cov_fin_pre & torch.isfinite(cov_eta_out)
            cov_eta_out = torch.where(cov_valid_pre | (~gt1), cov_eta_out, torch.full_like(cov_eta_out, float("inf")))
            summary_valid_pre = summary_valid_pre & (cov_valid_pre | (~gt1))

    return {
        "w_b": w_b.detach(),
        "w_pre": w_pre, "k_bar_pre": kb_pre, "v_sum_pre": v_pre, "r_pre": r_pre,
        "k_lo_pre": k_lo_pre, "k_hi_pre": k_hi_pre,
        "v_norm_max_pre": vn_pre, "k_norm_max_pre": kn_pre,
        "cov_b_pre": cov_b_out, "cov_b_pre_shards": b_pre_shards, "cov_b_pre_grid": cov_b_pre_grid,
        "cov_a_pre": cov_a_out, "cov_eta_pre": cov_eta_out,
        "summary_valid_pre": summary_valid_pre,
    }


def build_causal_geometric_prefix_diff(
    k_rail: torch.Tensor,         # [B, n_rail, K, d]
    v_rail: torch.Tensor,         # [B, n_rail, K, d]
    doc_rail: torch.Tensor,       # [B, n_rail] int64
    ev_rail: torch.Tensor,        # [B, n_rail] int64
    val_rail: torch.Tensor | None = None,  # [B, n_rail] bool
    *,
    w_loc: int = 16,
    b_coarse: int = 16,
    b_fine: int = 1,
    scheme: str = "cross_polytope",
    cones: GeometricConeSpec | None = None,
    use_first_order: bool = False,
    low_rank: int | None = None,
    _cones_prevalidated: bool = False,
) -> CausalGeometricPrefixIndex:
    """Build strictly causal `O(N)`-memory geometric prefix summaries (`O(N log N)` work, 100% ZERO-SVD).

    Cleanly handles `n_rail == 0` (fixes B13!), invalid-block gaps (fixes B3!), non-unit external cones
    (fixes B7!), parallel-axis cancellation-free moments (fixes B8!), and `O(N)` scan storage (fixes B11!).
    """
    if k_rail.ndim != 4 or v_rail.ndim != 4 or tuple(k_rail.shape) != tuple(v_rail.shape):
        raise ValueError(f"k_rail/v_rail must be matching 4D tensors, got {tuple(k_rail.shape)}, {tuple(v_rail.shape)}")
    b, n_rail, k_r, d_m = k_rail.shape
    dev = k_rail.device
    wl = max(1, int(w_loc))
    doc_i = _check_int_tensor(doc_rail, "doc_rail").detach().clone()
    ev_i = _check_int_tensor(ev_rail, "ev_rail").detach().clone()
    val_b = torch.ones((b, n_rail), dtype=torch.bool, device=dev) if val_rail is None else _check_bool_tensor(val_rail, "val_rail").detach().clone()

    if cones is None:
        cones = build_geometric_cone_anchors(
            d_m, b_coarse=b_coarse, b_fine=b_fine, scheme=scheme, device=dev, materialize_bases=False,
        )
    elif not _cones_prevalidated:
        validate_geometric_cone_spec(cones, d_m, dev)
        cones = _clone_cone_spec(cones)
    bc = cones.b_cells
    b1 = cones.b_coarse

    # Clean empty index for `n_rail == 0` (fixes B13!)
    if n_rail == 0 or b == 0 or k_r == 0:
        z_bn = torch.zeros((b, 0), dtype=torch.bool, device=dev)
        z_bi = torch.zeros((b, 0), dtype=torch.int64, device=dev)
        z_bk0c = torch.zeros((b, k_r, 0, bc), dtype=torch.float64, device=dev)
        z_bk0cd = torch.zeros((b, k_r, 0, bc, d_m), dtype=torch.float64, device=dev)
        return CausalGeometricPrefixIndex(
            cones=cones, w_loc=wl, n_rail=n_rail, n_blk=0,
            use_first_order=bool(use_first_order), low_rank=low_rank, svd_calls=0,
            blk_has_valid=z_bn, blk_uniform=z_bn, blk_mixed=z_bn,
            blk_doc_min=z_bi, blk_doc_max=z_bi, blk_ev_min=z_bi, blk_ev_max=z_bi,
            run_id=z_bi, eff_is_uniform=z_bn, eff_doc=z_bi, eff_has_valid=z_bn,
            eff_last_valid_blk=z_bi, u_start_blk=z_bi, m_start_blk=z_bi,
            prefix_max_ev=z_bi, prefix_valid_cnt=z_bi, doc_clean_up_to=z_bn,
            doc_first_pos_keys=torch.full((b, 1), _I64_MAX, dtype=torch.int64, device=dev),
            doc_first_pos_vals=torch.full((b, 1), _I64_MAX, dtype=torch.int64, device=dev),
            doc_uniq_count=torch.zeros((b,), dtype=torch.int64, device=dev),
            doc_permits_clean=torch.zeros((b, 1), dtype=torch.bool, device=dev),
            doc_run_m_start=torch.full((b, 1), -1, dtype=torch.int64, device=dev),
            doc_run_u_start=torch.full((b, 1), -1, dtype=torch.int64, device=dev),
            doc_run_u_end=torch.full((b, 1), -1, dtype=torch.int64, device=dev),
            doc_run_m_end=torch.full((b, 1), -1, dtype=torch.int64, device=dev),
            w_pre=z_bk0c, k_bar_pre=z_bk0cd, v_sum_pre=z_bk0cd, r_pre=z_bk0c,
            k_lo_pre=z_bk0cd, k_hi_pre=z_bk0cd, v_norm_max_pre=z_bk0c, k_norm_max_pre=z_bk0c,
            cov_b_pre=None, cov_a_pre=None, cov_eta_pre=None,
            summary_valid_pre=torch.ones((b, k_r, 0, bc), dtype=torch.bool, device=dev),
            coarse_w_pre=None, coarse_k_bar_pre=None, coarse_v_sum_pre=None, coarse_r_pre=None,
            coarse_k_lo_pre=None, coarse_k_hi_pre=None, coarse_v_norm_max_pre=None, coarse_k_norm_max_pre=None,
            coarse_cov_b_pre=None, coarse_cov_a_pre=None, coarse_cov_eta_pre=None,
            coarse_summary_valid_pre=None,
            cum_w_global=torch.zeros((b, k_r, 0, bc), dtype=torch.int64, device=dev),
            cell_tok_offsets=torch.zeros((b, k_r, bc + 1), dtype=torch.int64, device=dev),
            sorted_rail_pos=torch.zeros((b, k_r, 0), dtype=torch.int64, device=dev),
            rail_block=None,
        )

    with _autocast_disabled(dev):
        k_d = k_rail.double()
        v_d = v_rail.double()
        own = _compute_strictly_causal_block_ownership(doc_i, ev_i, val_b, wl)
        n_blk = own["n_blk"]
        pad = n_blk * wl - n_rail

        k_bk = k_d.permute(0, 2, 1, 3)  # [B, K, n_rail, d]
        v_bk = v_d.permute(0, 2, 1, 3)
        pos_r = torch.arange(n_rail, dtype=torch.int64, device=dev).unsqueeze(0).expand(b, n_rail)
        if pad > 0:
            k_bk = F.pad(k_bk, (0, 0, 0, pad), value=0.0)
            v_bk = F.pad(v_bk, (0, 0, 0, pad), value=0.0)
            pos_p = F.pad(pos_r, (0, pad), value=-1)
        else:
            pos_p = pos_r

        k_blk_raw = k_bk.reshape(b, k_r, n_blk, wl, d_m)
        v_blk_raw = v_bk.reshape(b, k_r, n_blk, wl, d_m)
        val_blk = own["val_blk"]
        val_bk = val_blk.unsqueeze(1)  # [B, 1, n_blk, wl]
        k_blk = torch.where(val_bk.unsqueeze(-1), k_blk_raw, torch.zeros_like(k_blk_raw))
        v_blk = torch.where(val_bk.unsqueeze(-1), v_blk_raw, torch.zeros_like(v_blk_raw))

        rail_block = PageRecordBlock(
            k_blk=k_blk, v_blk=v_blk,
            doc_blk=own["doc_blk"], ev_blk=own["ev_blk"],
            pos_blk=pos_p.reshape(b, n_blk, wl),
            is_rail_blk=torch.ones((b, n_blk, wl), dtype=torch.bool, device=dev),
            val_blk=val_blk, page_size=wl, n_pages=n_blk,
        )

        # Only valid tokens in doc-uniform blocks enter prefix summaries!
        act_uni = (val_blk & own["blk_uniform"].unsqueeze(-1)).unsqueeze(1).expand(b, k_r, n_blk, wl)
        cell_id = _route_keys_to_cones(k_blk, cones)  # [B, K, n_blk, wl]

        fine_res = _build_cone_level_prefix(
            k_blk, v_blk, act_uni, cell_id,
            cones.cell_anchors, cones.cell_bases, own["run_id"],
            n_rail=n_rail, use_first_order=use_first_order, low_rank=low_rank,
        )

        # Optional 2-level coarse prefix summaries (100% ZERO-SVD!)
        coarse_res: dict[str, Any] | None = None
        if cones.b_fine > 1:
            coarse_cid = cones.cell_to_coarse[cell_id]
            coarse_res = _build_cone_level_prefix(
                k_blk, v_blk, act_uni, coarse_cid,
                cones.coarse_anchors, cones.coarse_bases, own["run_id"],
                n_rail=n_rail, use_first_order=use_first_order, low_rank=low_rank,
            )

        # Build contiguous sorted token-position index per `(b, k, cell)` for exact `O(m_bucket)` cone opening!
        with torch.no_grad():
            w_b_i = fine_res["w_b"].to(torch.int64)  # [B, K, n_blk, bc]
            cum_w_global = w_b_i.cumsum(dim=2)       # [B, K, n_blk, bc]
            tot_per_cell = cum_w_global[:, :, -1, :] if n_blk > 0 else torch.zeros((b, k_r, bc), dtype=torch.int64, device=dev)
            cell_tok_offsets = torch.zeros((b, k_r, bc + 1), dtype=torch.int64, device=dev)
            cell_tok_offsets[:, :, 1:] = tot_per_cell.cumsum(dim=-1)

            # Sort active uniform tokens by `(cell_id, rail_pos)` using a single stable sort!
            flat_act = act_uni.reshape(b, k_r, n_blk * wl)[:, :, :n_rail]
            flat_cid = cell_id.reshape(b, k_r, n_blk * wl)[:, :, :n_rail]
            # Inactive tokens get key `bc` so they sort to the end!
            sort_key = torch.where(flat_act, flat_cid, torch.full_like(flat_cid, bc))
            # Stable argsort preserves ascending rail_pos within each cell!
            sorted_rail_pos = torch.argsort(sort_key, dim=-1, stable=True)  # [B, K, n_rail]

    return CausalGeometricPrefixIndex(
        cones=cones, w_loc=wl, n_rail=n_rail, n_blk=n_blk,
        use_first_order=bool(use_first_order), low_rank=low_rank, svd_calls=0,
        blk_has_valid=own["blk_has_valid"], blk_uniform=own["blk_uniform"], blk_mixed=own["blk_mixed"],
        blk_doc_min=own["blk_doc_min"], blk_doc_max=own["blk_doc_max"],
        blk_ev_min=own["blk_ev_min"], blk_ev_max=own["blk_ev_max"],
        run_id=own["run_id"], eff_is_uniform=own["eff_is_uniform"], eff_doc=own["eff_doc"],
        eff_has_valid=own["eff_has_valid"], eff_last_valid_blk=own["eff_last_valid_blk"],
        u_start_blk=own["u_start_blk"], m_start_blk=own["m_start_blk"],
        prefix_max_ev=own["prefix_max_ev"], prefix_valid_cnt=own["prefix_valid_cnt"],
        doc_clean_up_to=own["doc_clean_up_to"],
        doc_first_pos_keys=own["doc_first_pos_keys"], doc_first_pos_vals=own["doc_first_pos_vals"],
        doc_uniq_count=own["doc_uniq_count"], doc_permits_clean=own["doc_permits_clean"],
        doc_run_m_start=own["doc_run_m_start"], doc_run_u_start=own["doc_run_u_start"],
        doc_run_u_end=own["doc_run_u_end"], doc_run_m_end=own["doc_run_m_end"],
        w_pre=fine_res["w_pre"], k_bar_pre=fine_res["k_bar_pre"], v_sum_pre=fine_res["v_sum_pre"],
        r_pre=fine_res["r_pre"], k_lo_pre=fine_res["k_lo_pre"], k_hi_pre=fine_res["k_hi_pre"],
        v_norm_max_pre=fine_res["v_norm_max_pre"], k_norm_max_pre=fine_res["k_norm_max_pre"],
        cov_b_pre=fine_res["cov_b_pre"], cov_a_pre=fine_res["cov_a_pre"], cov_eta_pre=fine_res["cov_eta_pre"],
        summary_valid_pre=fine_res["summary_valid_pre"],
        coarse_w_pre=None if coarse_res is None else coarse_res["w_pre"],
        coarse_k_bar_pre=None if coarse_res is None else coarse_res["k_bar_pre"],
        coarse_v_sum_pre=None if coarse_res is None else coarse_res["v_sum_pre"],
        coarse_r_pre=None if coarse_res is None else coarse_res["r_pre"],
        coarse_k_lo_pre=None if coarse_res is None else coarse_res["k_lo_pre"],
        coarse_k_hi_pre=None if coarse_res is None else coarse_res["k_hi_pre"],
        coarse_v_norm_max_pre=None if coarse_res is None else coarse_res["v_norm_max_pre"],
        coarse_k_norm_max_pre=None if coarse_res is None else coarse_res["k_norm_max_pre"],
        coarse_cov_b_pre=None if coarse_res is None else coarse_res["cov_b_pre"],
        coarse_cov_a_pre=None if coarse_res is None else coarse_res["cov_a_pre"],
        coarse_cov_eta_pre=None if coarse_res is None else coarse_res["cov_eta_pre"],
        coarse_summary_valid_pre=None if coarse_res is None else coarse_res["summary_valid_pre"],
        cum_w_global=cum_w_global, cell_tok_offsets=cell_tok_offsets, sorted_rail_pos=sorted_rail_pos,
        rail_block=rail_block,
        cov_b_pre_shards=fine_res["cov_b_pre_shards"],
        coarse_cov_b_pre_shards=None if coarse_res is None else coarse_res["cov_b_pre_shards"],
        cov_b_pre_grid=fine_res["cov_b_pre_grid"],
        coarse_cov_b_pre_grid=None if coarse_res is None else coarse_res["cov_b_pre_grid"],
    )


# ---------------- 5. Unified Node Scoring, Canonical Exact Leaves, Assembly & Shared-Grad Chunking ----------------

def _classify_nodes(
    has_valid: torch.Tensor,     # [B, N_n] bool
    doc_uniform: torch.Tensor,   # [B, N_n] bool
    doc_min: torch.Tensor,       # [B, N_n] int64
    doc_max: torch.Tensor,       # [B, N_n] int64
    ev_min: torch.Tensor,        # [B, N_n] int64
    ev_max: torch.Tensor,        # [B, N_n] int64
    pos_min: torch.Tensor,       # [B, N_n] int64
    pos_max: torch.Tensor,       # [B, N_n] int64
    is_fine_node: torch.Tensor,  # [B, N_n] bool
    q_doc: torch.Tensor,         # [B, qc] int64
    q_ev: torch.Tensor,          # [B, qc] int64
    q_pos: torch.Tensor,         # [B, qc] int64
    causal_rail_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Classify candidate nodes `[B, qc, N_n]` into `(full_vis, partial_vis)` with strict causality.

    - Fine visual nodes (`is_fine_node == True`) ALWAYS follow `Permits` only (unaffected by `q_pos` -> fixes A5!).
    - Rail nodes (`is_fine_node == False`) enforce `pos_max <= q_pos` (`"le"`) or `pos_max < q_pos` (`"lt"`)
      for `full_vis`, and `pos_min <= q_pos` / `pos_min < q_pos` for `may_overlap`!
    - Mixed-doc or mixed-segment nodes (`~doc_uniform`) are NEVER `full_vis` (always exact if `may_overlap`).
    """
    hv = has_valid.unsqueeze(1)          # [B, 1, N_n]
    du = doc_uniform.unsqueeze(1)
    dmin = doc_min.unsqueeze(1)
    dmax = doc_max.unsqueeze(1)
    emin = ev_min.unsqueeze(1)
    emax = ev_max.unsqueeze(1)
    pmin = pos_min.unsqueeze(1)
    pmax = pos_max.unsqueeze(1)
    isf = is_fine_node.unsqueeze(1)

    qd = q_doc.unsqueeze(2)              # [B, qc, 1]
    qe = q_ev.unsqueeze(2)
    qp = q_pos.unsqueeze(2)

    doc_may = hv & (dmin <= qd) & (qd <= dmax)
    doc_all = hv & du & (dmin == qd)
    ev_may = emin <= qe
    ev_all = emax <= qe

    if causal_rail_mode == "permits":
        pos_may = torch.ones_like(hv)
        pos_all = torch.ones_like(hv)
    elif causal_rail_mode == "le":
        pos_may = isf | (pmin <= qp)
        pos_all = isf | (pmax <= qp)
    else:  # "lt"
        pos_may = isf | (pmin < qp)
        pos_all = isf | (pmax < qp)

    may_vis = doc_may & ev_may & pos_may
    full_vis = doc_all & ev_all & pos_all
    partial_vis = may_vis & (~full_vis)
    return full_vis, partial_vis


def _score_nodes_box_ball(
    q_d: torch.Tensor,          # [B, K, qc, d] FP64
    tau_d: torch.Tensor,        # [1, K, 1, 1] FP64
    k_bar: torch.Tensor,        # [B, K, qc, W, d] FP64 (compact gathered or broadcast)
    k_lo: torch.Tensor,         # [B, K, qc, W, d] FP64
    k_hi: torch.Tensor,         # [B, K, qc, W, d] FP64
    r_ball: torch.Tensor,       # [B, K, qc, W] FP64 (already outward-certified!)
    k_norm_max: torch.Tensor,   # [B, K, qc, W] FP64
    active: torch.Tensor,       # [B, K, qc, W] bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(s_c, s_hi, delta_eff, score_nonfin)` with pre-diff overflow guard (fixes R3-9!) & canonical bwd."""
    d_m = q_d.size(-1)
    act_e = active.unsqueeze(-1)
    # Pre-differentiable overflow guard: overflowing lanes NEVER enter differentiable `q * k_bar` / `tau * dot` (fixes R3-9!)
    with torch.no_grad():
        q_det = q_d.detach().unsqueeze(-2)
        tau_det = tau_d.detach()
        kb_det = torch.where(act_e, k_bar.detach(), 0.0)
        dot_det = (q_det * kb_det).sum(dim=-1)
        s_det_pre = tau_det * dot_det
        lane_bad = active & ((~torch.isfinite(dot_det)) | (~torch.isfinite(s_det_pre)) | (s_det_pre.abs() > 1e150))
        act_safe = active & (~lane_bad)
        act_safe_e = act_safe.unsqueeze(-1)

    if torch.is_grad_enabled() and (q_d.requires_grad or k_bar.requires_grad or tau_d.requires_grad):
        kb_m = torch.where(act_safe_e, k_bar, 0.0)
        if q_d.requires_grad:
            q_u = _CanonicalBroadcast1DFn.apply(q_d, act_safe)
        else:
            q_u = q_d.unsqueeze(-2)
        if tau_d.requires_grad:
            tau_b = _CanonicalScalarBroadcast1DFn.apply(tau_d.squeeze(-1), act_safe)
        else:
            tau_b = tau_d
        s_c = _SafeScaledDotFn.apply(q_u, kb_m, tau_b, act_safe, False)
    else:
        # Reuse detached QK scores in forward/no-grad -> strictly 1 QK pass (fixes R4-10(B)!)
        s_c = torch.where(act_safe, s_det_pre, torch.zeros_like(s_det_pre))

    with torch.no_grad():
        q_n = _safe_l2_norm(q_det, dim=-1, keepdim=False, upper=True)  # [B, K, qc, 1]
        klo_m = torch.where(act_e, k_lo.detach(), 0.0)
        khi_m = torch.where(act_e, k_hi.detach(), 0.0)
        q_pos = q_det.clamp_min(0.0)
        q_neg = q_det.clamp_max(0.0)
        dot_hi_box = (q_pos * khi_m + q_neg * klo_m).sum(dim=-1)
        dot_lo_box = (q_pos * klo_m + q_neg * khi_m).sum(dim=-1)
        # Outward FP64 rounding + subnormal dot-product underflow floor (fixes B7 & subnormal q/k norms!)
        kn_det = k_norm_max.detach()
        dot_sub = torch.where((q_n > 0.0) & (kn_det > 0.0), torch.full_like(kn_det, float(d_m + 2) * _SUB64), torch.zeros_like(kn_det))
        dot_err = (float(d_m) + 4.0) * _U64 * q_n * kn_det + dot_sub
        s_hi_box = tau_det * (dot_hi_box + dot_err)
        s_lo_box = tau_det * (dot_lo_box - dot_err)
        s_c_det = s_c.detach()
        s_sub = torch.where((tau_det > 0.0) & (q_n > 0.0) & (kn_det > 0.0), torch.full_like(kn_det, _SUB64), torch.zeros_like(kn_det))
        delta_box = torch.maximum((s_hi_box - s_c_det).clamp_min(0.0), (s_c_det - s_lo_box).clamp_min(0.0)) + 4.0 * _U64 * s_c_det.abs() + s_sub
        delta_ball = tau_det * (q_n * r_ball.detach() + dot_err) * (1.0 + 8.0 * _U64) + s_sub
        delta_eff = torch.where(act_safe, torch.minimum(delta_box, delta_ball), torch.zeros_like(delta_ball))
        s_hi = torch.where(act_safe, s_c_det + delta_eff, torch.where(lane_bad, torch.full_like(s_c_det, float("inf")), torch.full_like(s_c_det, -_INF_BOX)))
        score_nonfin = lane_bad | (active & ((~torch.isfinite(s_c_det)) | (~torch.isfinite(delta_eff))))

    return s_c, s_hi, delta_eff, score_nonfin


def _sort_active_ids_canonical(ids: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort active IDs ascending with inactive slots trailing at the end (guarantees B4(B) canonical order!)."""
    if ids.size(-1) <= 1:
        return ids, act
    key = torch.where(act, ids, torch.full_like(ids, _I64_MAX))
    sorted_key, order = torch.sort(key, dim=-1, stable=True)
    sorted_act = act.gather(-1, order)
    sorted_ids = torch.where(sorted_act, sorted_key, torch.zeros_like(sorted_key))
    return sorted_ids, sorted_act


def _eval_block_leaves_exact(
    q_d: torch.Tensor,           # [B, K, qc, d] FP64
    tau_d: torch.Tensor,         # [1, K, 1, 1] FP64
    k_loc: torch.Tensor,         # [B, K, qc, W_open, p_sz, d] FP64 (already compact gathered!)
    v_loc: torch.Tensor,         # [B, K, qc, W_open, p_sz, d] FP64
    doc_loc: torch.Tensor,       # [B, K_or_1, qc, W_open, p_sz] int64
    ev_loc: torch.Tensor,        # [B, K_or_1, qc, W_open, p_sz] int64
    pos_loc: torch.Tensor,       # [B, K_or_1, qc, W_open, p_sz] int64
    is_rail_loc: torch.Tensor,   # [B, K_or_1, qc, W_open, p_sz] bool
    val_loc: torch.Tensor,       # [B, K_or_1, qc, W_open, p_sz] bool
    leaf_act: torch.Tensor,      # [B, K, qc, W_open] bool (active sorted ascending, inactive trailing!)
    q_doc: torch.Tensor,         # [B, qc] int64
    q_ev: torch.Tensor,          # [B, qc] int64
    q_pos: torch.Tensor,         # [B, qc] int64
    causal_rail_mode: str,
) -> dict[str, torch.Tensor]:
    """Exact elementwise opened-leaf evaluator with 100% canonical padding-invariant tree reductions (B4(B)!).

    Returns `(shift, z_open, num_open, has_vis, v_norm_max, k_norm_max, score_nonfin, vis_count)`.
    Because active pages are sorted ascending with inactive pages trailing AND both inner (`p_sz`) and
    outer (`W_open`) reductions use `_canonical_tree_max` / `_canonical_tree_sum`, changing `W_open`
    padding width causes **EXACT 0.0 bitwise change** in outputs and gradients!
    """
    b, k_r, qc, w_o, p_sz, d_m = k_loc.shape
    dev = q_d.device
    if w_o == 0 or p_sz == 0:
        z0 = torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev)
        z0d = torch.zeros((b, k_r, qc, d_m), dtype=torch.float64, device=dev)
        f0 = torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
        return {
            "shift": z0, "z_open": z0, "num_open": z0d, "has_vis": f0,
            "v_norm_max": z0, "k_norm_max": z0, "score_nonfin": f0, "vis_cnt": z0,
            "c_ex": z0d, "num_open_c": z0d, "c_ok": f0,
        }

    qd = q_doc.view(b, 1, qc, 1, 1)
    qe = q_ev.view(b, 1, qc, 1, 1)
    qp = q_pos.view(b, 1, qc, 1, 1)

    vis = leaf_act.unsqueeze(-1) & val_loc & (doc_loc == qd) & (ev_loc <= qe)
    if causal_rail_mode == "le":
        vis = vis & ((~is_rail_loc) | (pos_loc <= qp))
    elif causal_rail_mode == "lt":
        vis = vis & ((~is_rail_loc) | (pos_loc < qp))

    # Pre-differentiable overflow detection: overflowing query rows NEVER enter differentiable dots/exp (fixes R3-9!)
    with torch.no_grad():
        vis_e0 = vis.unsqueeze(-1)
        k_det = torch.where(vis_e0, k_loc.detach(), torch.zeros_like(k_loc))
        v_det = torch.where(vis_e0, v_loc.detach(), torch.zeros_like(v_loc))
        dots_det = (q_d.detach().unsqueeze(-2).unsqueeze(-2) * k_det).sum(dim=-1)
        s_det_pre = tau_d.detach().unsqueeze(-1) * dots_det
        lane_bad = vis & ((~torch.isfinite(dots_det)) | (~torch.isfinite(s_det_pre)) | (s_det_pre.abs() > 1e150))
        score_nonfin = lane_bad.any(dim=(-2, -1))  # [B, K, qc]
        vis_safe = vis & (~score_nonfin.unsqueeze(-1).unsqueeze(-1))
        page_has = vis_safe.any(dim=-1)  # [B, K, qc, W_open]
        s_safe = torch.where(vis_safe, s_det_pre, torch.zeros_like(s_det_pre))
        page_max, _ = _canonical_tree_max(s_safe, vis_safe, dim=-1)
        shift, has_vis = _canonical_tree_max(page_max, page_has, dim=-1)
        vn_rec = _safe_l2_norm(v_det, dim=-1, keepdim=False, upper=True)
        kn_rec = _safe_l2_norm(k_det, dim=-1, keepdim=False, upper=True)
        v_norm_max = torch.where(vis_safe, vn_rec, torch.zeros_like(vn_rec)).amax(dim=(-2, -1))
        k_norm_max = torch.where(vis_safe, kn_rec, torch.zeros_like(kn_rec)).amax(dim=(-2, -1))
        vis_cnt = vis_safe.to(torch.float64).sum(dim=(-2, -1))
        # Canonical top-score slot for universal detached-shift normalization (fixes R6-2 for 1 OR K>=2 records!)
        s_flat = torch.where(
            vis_safe.reshape(b, k_r, qc, -1),
            s_safe.reshape(b, k_r, qc, -1),
            torch.full((b, k_r, qc, w_o * p_sz), float("-inf"), dtype=torch.float64, device=dev),
        )
        top_flat = s_flat.argmax(dim=-1)  # [B, K, qc]
        is_top_flat = torch.zeros((b, k_r, qc, w_o * p_sz), dtype=torch.bool, device=dev)
        is_top_flat.scatter_(-1, top_flat.unsqueeze(-1), has_vis.unsqueeze(-1))
        is_top = is_top_flat.reshape(b, k_r, qc, w_o, p_sz)

    # Mask invisible & unsafe-row keys/values to exact 0.0 BEFORE differentiable arithmetic (fixes B13 & R3-9!)
    vis_e = vis_safe.unsqueeze(-1)
    v_m = torch.where(vis_e, v_loc, torch.zeros_like(v_loc))

    if torch.is_grad_enabled() and (q_d.requires_grad or k_loc.requires_grad or tau_d.requires_grad):
        k_m = torch.where(vis_e, k_loc, torch.zeros_like(k_loc))
        # Canonical broadcast for `q_d` & `tau_d` ensures padding-invariant backward reductions (fixes R2-7(C)!)
        if q_d.requires_grad:
            q_u = _CanonicalBroadcast2DFn.apply(q_d, vis_safe, page_has)
        else:
            q_u = q_d.unsqueeze(-2).unsqueeze(-2)
        if tau_d.requires_grad:
            tau_b = _CanonicalScalarBroadcast2DFn.apply(tau_d.squeeze(-1), vis_safe, page_has)
        else:
            tau_b = tau_d.unsqueeze(-1)
        scores = _SafeScaledDotFn.apply(q_u, k_m, tau_b, vis_safe, False)
    else:
        # Reuse detached QK scores in forward/no-grad -> strictly 1 QK pass (fixes R4-10(B)!)
        scores = s_safe

    # Shifted weights: `exp(s - shift)` masked to 0 where `~vis_safe`
    sh_exp = shift.detach().unsqueeze(-1).unsqueeze(-1)
    w_e = torch.where(vis_safe, torch.exp(torch.where(vis_safe, scores - sh_exp, torch.zeros_like(scores))), torch.zeros_like(scores))

    # Canonical padding-invariant tree sum: inner `p_sz` FIRST, then outer `W_open`!
    z_page = _canonical_tree_sum(w_e, vis_safe, dim=-1)               # [B, K, qc, W_open]
    z_open = _canonical_tree_sum(z_page, page_has, dim=-1)       # [B, K, qc]

    wv_e = w_e.unsqueeze(-1) * v_m                               # [B, K, qc, W_open, p_sz, d]
    num_page = _canonical_tree_sum(wv_e, vis_e, dim=-2)          # [B, K, qc, W_open, d]
    num_open = _canonical_tree_sum(num_page, page_has.unsqueeze(-1), dim=-2)  # [B, K, qc, d]

    # Universal detached-shift residual `num_open_c = sum w_i (v_i - c_ex)` (zero-`gather`, permutation-invariant -> R6-2 & B10!)
    with torch.no_grad():
        w_e_det = w_e.detach()
        z_open_det = z_open.detach()
        num_open_det = num_open.detach()
        v_top_det = torch.where(is_top.unsqueeze(-1), v_det, torch.zeros_like(v_det)).sum(dim=(-3, -2))
        is_top_tie = vis_safe & (s_safe == shift.unsqueeze(-1).unsqueeze(-1))
        v_ne_top = (v_det != v_top_det.unsqueeze(-2).unsqueeze(-2)).any(dim=-1)
        tie_v_same = ~(is_top_tie & v_ne_top).any(dim=(-2, -1))
        all_v_same = ~(vis_safe & v_ne_top).any(dim=(-2, -1))
        z_top_det = torch.where(is_top_tie, w_e_det, torch.zeros_like(w_e_det)).sum(dim=(-2, -1))
        z_ntop_det = torch.where(vis_safe & (~is_top_tie), w_e_det, torch.zeros_like(w_e_det)).sum(dim=(-2, -1))
        use_vtop = all_v_same | (tie_v_same & (z_ntop_det < 0.25 * z_top_det))
        c_raw = torch.where(use_vtop.unsqueeze(-1), v_top_det, num_open_det / z_open_det.clamp_min(1e-300).unsqueeze(-1))
        c_cand = has_vis & (z_open_det > 0.0) & torch.isfinite(c_raw).all(dim=-1)
        c_ex = torch.where(c_cand.unsqueeze(-1), c_raw, torch.zeros_like(c_raw))
        if bool(c_cand.any().item()):
            dv_det = v_det - c_ex.unsqueeze(-2).unsqueeze(-2)
            c_bad = (
                vis_safe
                & (
                    (~torch.isfinite(dv_det).all(dim=-1))
                    | (~torch.isfinite(w_e_det.unsqueeze(-1) * dv_det).all(dim=-1))
                )
            ).any(dim=(-2, -1))
            c_ok = c_cand & (~c_bad)
            c_ex = torch.where(c_ok.unsqueeze(-1), c_ex, torch.zeros_like(c_ex))
        else:
            c_ok = c_cand

    if bool(c_ok.any().item()):
        vis_ce = vis_safe & c_ok.unsqueeze(-1).unsqueeze(-1)
        page_has_ce = vis_ce.any(dim=-1)
        vis_cee = vis_ce.unsqueeze(-1)
        dv_c = torch.where(vis_cee, v_m - c_ex.unsqueeze(-2).unsqueeze(-2), torch.zeros_like(v_m))
        num_c_page = _canonical_tree_sum(torch.where(vis_ce, w_e, torch.zeros_like(w_e)).unsqueeze(-1) * dv_c, vis_cee, dim=-2)
        num_open_c = _canonical_tree_sum(num_c_page, page_has_ce.unsqueeze(-1), dim=-2)
    else:
        num_open_c = torch.zeros_like(num_open)

    return {
        "shift": shift, "z_open": z_open, "num_open": num_open, "has_vis": has_vis,
        "v_norm_max": v_norm_max, "k_norm_max": k_norm_max, "score_nonfin": score_nonfin,
        "vis_cnt": vis_cnt,
        "c_ex": c_ex, "num_open_c": num_open_c, "c_ok": c_ok,
    }


def _merge_two_exact_parts(p1: dict[str, torch.Tensor], p2: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Associative log-domain merge of two exact opened-record evaluations (preserving detached shift `c_ex` for R6-2!)."""
    h1, h2 = p1["has_vis"], p2["has_vis"]
    both = h1 & h2
    has_vis = h1 | h2
    sh = torch.where(both, torch.maximum(p1["shift"], p2["shift"]), torch.where(h2, p2["shift"], p1["shift"]))
    sh_d = sh.detach()
    e1 = torch.where(h1, torch.exp(torch.where(h1, p1["shift"].detach() - sh_d, torch.zeros_like(sh_d))), torch.zeros_like(sh_d))
    e2 = torch.where(h2, torch.exp(torch.where(h2, p2["shift"].detach() - sh_d, torch.zeros_like(sh_d))), torch.zeros_like(sh_d))
    z1_s = p1["z_open"] * e1
    z2_s = p2["z_open"] * e2
    z = torch.where(both, z1_s + z2_s, torch.where(h2, p2["z_open"], p1["z_open"]))
    num = torch.where(
        both.unsqueeze(-1),
        p1["num_open"] * e1.unsqueeze(-1) + p2["num_open"] * e2.unsqueeze(-1),
        torch.where(h2.unsqueeze(-1), p2["num_open"], p1["num_open"]),
    )
    # Merge detached shift `(c_ex, num_open_c, c_ok)` with exact algebraic conservation `sum w_i (v_i - c_out)`!
    c1, c2 = p1["c_ex"], p2["c_ex"]
    ok1, ok2 = p1["c_ok"], p2["c_ok"]
    with torch.no_grad():
        z1_d, z2_d = z1_s.detach(), z2_s.detach()
        z_d = z.detach()
        c_eq = (c1 == c2).all(dim=-1)
        pick1_c = ok1 & ((z1_d >= 4.0 * z2_d) | (ok2 & c_eq))
        pick2_c = ok2 & (~pick1_c) & (z2_d >= 4.0 * z1_d)
        c_mean = torch.where((z_d > 0.0).unsqueeze(-1), num.detach() / z_d.clamp_min(1e-300).unsqueeze(-1), torch.zeros_like(num))
        c_both = torch.where(pick1_c.unsqueeze(-1), c1, torch.where(pick2_c.unsqueeze(-1), c2, c_mean))
        c_out = torch.where(both.unsqueeze(-1), c_both, torch.where(h2.unsqueeze(-1), c2, c1))
        dc1_d = c1 - c_out
        dc2_d = c2 - c_out
        both_c_ok = (
            ok1 & ok2
            & torch.isfinite(c_out).all(dim=-1)
            & torch.isfinite(dc1_d).all(dim=-1) & torch.isfinite(dc2_d).all(dim=-1)
            & torch.isfinite(z1_d.unsqueeze(-1) * dc1_d).all(dim=-1)
            & torch.isfinite(z2_d.unsqueeze(-1) * dc2_d).all(dim=-1)
        )
        c_ok = torch.where(both, both_c_ok, torch.where(h2, ok2, ok1))
        c_out = torch.where(c_ok.unsqueeze(-1), c_out, torch.zeros_like(c_out))
    nc_single = torch.where(h2.unsqueeze(-1), p2["num_open_c"], p1["num_open_c"])
    if bool((both & c_ok).any().item()):
        bme = (both & c_ok).unsqueeze(-1)
        c_m = torch.where(bme, c_out, torch.zeros_like(c_out))
        nc_both = (
            torch.where(bme, p1["num_open_c"], torch.zeros_like(num)) * e1.unsqueeze(-1)
            + torch.where(both & c_ok, z1_s, torch.zeros_like(z)).unsqueeze(-1) * torch.where(bme, c1 - c_m, torch.zeros_like(c1))
            + torch.where(bme, p2["num_open_c"], torch.zeros_like(num)) * e2.unsqueeze(-1)
            + torch.where(both & c_ok, z2_s, torch.zeros_like(z)).unsqueeze(-1) * torch.where(bme, c2 - c_m, torch.zeros_like(c2))
        )
        num_open_c = torch.where(bme, nc_both, nc_single)
    else:
        num_open_c = nc_single
    return {
        "shift": sh, "z_open": z, "num_open": num, "has_vis": has_vis,
        "v_norm_max": torch.maximum(p1["v_norm_max"], p2["v_norm_max"]),
        "k_norm_max": torch.maximum(p1["k_norm_max"], p2["k_norm_max"]),
        "score_nonfin": p1["score_nonfin"] | p2["score_nonfin"],
        "vis_cnt": p1["vis_cnt"] + p2["vis_cnt"],
        "c_ex": c_out, "num_open_c": num_open_c, "c_ok": c_ok,
    }


class _ContiguousShardView:
    """Zero-copy `O(1)` indexed view over a contiguous slice `src[start:start+length]` (fixes R6-4: 0 tuple repacking!)."""
    __slots__ = ("_src", "_start", "_len")

    def __init__(self, src: tuple[torch.Tensor, ...], start: int, length: int) -> None:
        self._src = src
        self._start = start
        self._len = length

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0:
            idx += self._len
        return self._src[self._start + idx]


def _safe_log_max_det(t: torch.Tensor) -> torch.Tensor:
    """Detached log of non-negative tensor: `0 -> -1000`, `inf/nan -> +1000` (for pre-matmul overflow checks)."""
    fin = torch.isfinite(t)
    pos = fin & (t > 0.0)
    return torch.where(
        pos,
        torch.where(pos, t, torch.ones_like(t)).log(),
        torch.where(fin, torch.full_like(t, -1000.0), torch.full_like(t, 1000.0)),
    )


def _gather_sharded_bk_tile(
    shards: Any,  # tuple[torch.Tensor, ...] or _ContiguousShardView
    ids: torch.Tensor,  # [b_sub, k_sub, qc, w] int64
    node_grid: tuple[int, int, int, int, int, tuple[int, ...]],
    offs_t: torch.Tensor | None,
    bt: int,
    kt: int,
    b_rel0: int,
    b_rel1: int,
    k_rel0: int,
    k_rel1: int,
) -> torch.Tensor:
    """Gather `[b_sub, k_sub, qc, w, *tail]` from ONE `(bt, kt)` temporal shard tile touching ONLY active `pt` shards (R4-9, R5-6, R6-4, R6-5(A)!)."""
    n_pt, n_bt, n_kt, _, _, p_offs = node_grid

    def _slice_sh(sh: torch.Tensor) -> torch.Tensor:
        if b_rel0 == 0 and b_rel1 == sh.size(0) and k_rel0 == 0 and k_rel1 == sh.size(1):
            return sh
        return sh[b_rel0:b_rel1, k_rel0:k_rel1]

    if n_pt == 1:
        return _gather_bk_nodes(_slice_sh(shards[(0 * n_bt + bt) * n_kt + kt]), ids)
    dev = ids.device
    if offs_t is None:
        offs_t = torch.tensor(p_offs, dtype=torch.int64, device=dev)
    owner = torch.searchsorted(offs_t[1:], ids.contiguous(), right=True).clamp(0, n_pt - 1)
    active_pt = torch.unique(owner).tolist()
    if len(active_pt) == 1:
        pt = int(active_pt[0])
        sh = _slice_sh(shards[(pt * n_bt + bt) * n_kt + kt])
        return _gather_bk_nodes(sh, ids - p_offs[pt])
    b_sub, k_sub, qc, w = ids.shape
    sh0 = shards[0]
    tail = sh0.shape[3:]
    out = torch.zeros((b_sub, k_sub, qc, w, *tail), dtype=sh0.dtype, device=dev)
    ones_tail = (1,) * len(tail)
    for pt_i in active_pt:
        pt = int(pt_i)
        in_sh = owner == pt
        loc_ids = torch.where(in_sh, ids - p_offs[pt], torch.zeros_like(ids))
        sh = _slice_sh(shards[(pt * n_bt + bt) * n_kt + kt])
        g_sh = _gather_bk_nodes(sh, loc_ids)
        out = torch.where(in_sh.view(b_sub, k_sub, qc, w, *ones_tail), g_sh, out)
    return out


def _gather_sharded_geo_tile(
    shards: Any,  # tuple[torch.Tensor, ...] or _ContiguousShardView
    blk_ids: torch.Tensor,  # [b_sub, k_sub, qc, w] int64
    cid_ids: torch.Tensor,  # [b_sub, k_sub, qc, w] int64
    c_tot: int,
    grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]],
    blk_offs_t: torch.Tensor | None,
    batch_t: int,
    kt: int,
    b_rel0: int,
    b_rel1: int,
    k_rel0: int,
    k_rel1: int,
) -> torch.Tensor:
    """Gather `[b_sub, k_sub, qc, w, *tail]` from ONE `(batch_t, kt)` 4D geo shard tile touching ONLY active `(bt, ct)` shards (R5-7(C), R6-4, R6-5(A)!)."""
    n_bt, n_batch_t, n_kt, n_ct, _, _, c_step, blk_offs_tuple = grid

    def _slice_sh(sh: torch.Tensor) -> torch.Tensor:
        if b_rel0 == 0 and b_rel1 == sh.size(0) and k_rel0 == 0 and k_rel1 == sh.size(1):
            return sh
        return sh[b_rel0:b_rel1, k_rel0:k_rel1]

    if n_bt == 1 and n_ct == 1:
        sh = _slice_sh(shards[((0 * n_batch_t + batch_t) * n_kt + kt) * n_ct + 0])
        return _gather_geo_prefix(sh, blk_ids, cid_ids, c_tot)

    b_sub, k_sub, qc, w = blk_ids.shape
    dev = blk_ids.device
    if blk_offs_t is None:
        blk_offs_t = torch.tensor(blk_offs_tuple, dtype=torch.int64, device=dev)
    bt_owner = torch.searchsorted(blk_offs_t[1:], blk_ids.contiguous(), right=True).clamp(0, n_bt - 1) if n_bt > 1 else torch.zeros_like(blk_ids)
    ct_owner = (cid_ids // c_step) if n_ct > 1 else torch.zeros_like(cid_ids)
    owner = bt_owner * n_ct + ct_owner
    active_o = torch.unique(owner).tolist()
    if len(active_o) == 1:
        oi = int(active_o[0])
        bt = oi // n_ct
        ct = oi % n_ct
        c0 = ct * c_step
        c_sub = min(c_step, c_tot - c0)
        sh = _slice_sh(shards[((bt * n_batch_t + batch_t) * n_kt + kt) * n_ct + ct])
        return _gather_geo_prefix(sh, blk_ids - blk_offs_tuple[bt], cid_ids - c0, c_sub)

    sh0 = shards[0]
    tail = sh0.shape[4:]
    ones_tail = (1,) * len(tail)
    out = torch.zeros((b_sub, k_sub, qc, w, *tail), dtype=sh0.dtype, device=dev)
    for oi_i in active_o:
        oi = int(oi_i)
        bt = oi // n_ct
        ct = oi % n_ct
        i0 = blk_offs_tuple[bt]
        c0 = ct * c_step
        c_sub = min(c_step, c_tot - c0)
        in_sh = owner == oi
        loc_blk = torch.where(in_sh, blk_ids - i0, torch.zeros_like(blk_ids))
        loc_cid = torch.where(in_sh, cid_ids - c0, torch.zeros_like(cid_ids))
        sh = _slice_sh(shards[((bt * n_batch_t + batch_t) * n_kt + kt) * n_ct + ct])
        g_sh = _gather_geo_prefix(sh, loc_blk, loc_cid, c_sub)
        out = torch.where(in_sh.view(b_sub, k_sub, qc, w, *ones_tail), g_sh, out)
    return out


def _gather_sharded_bk(
    shards: Any,
    ids: torch.Tensor,
    offs_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Backward-compatible wrapper delegating to `_gather_sharded_bk_tile`."""
    b, k_r = ids.size(0), ids.size(1)
    if offs_t is not None:
        p_offs = tuple(int(x) for x in offs_t.tolist())
    else:
        ol = [0]
        for i in range(len(shards)):
            ol.append(ol[-1] + int(shards[i].size(2)))
        p_offs = tuple(ol)
    grid = (len(p_offs) - 1, 1, 1, b, k_r, p_offs)
    return _gather_sharded_bk_tile(shards, ids, grid, offs_t, 0, 0, 0, b, 0, k_r)


def _gather_sharded_geo(
    shards: Any,
    blk_ids: torch.Tensor,
    cid_ids: torch.Tensor,
    c_tot: int,
    grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]] | None = None,
    blk_offs_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Backward-compatible wrapper delegating to `_gather_sharded_geo_tile`."""
    b, k_r = blk_ids.size(0), blk_ids.size(1)
    if grid is None:
        if blk_offs_t is not None:
            bo = tuple(int(x) for x in blk_offs_t.tolist())
        else:
            ol = [0]
            for i in range(len(shards)):
                ol.append(ol[-1] + int(shards[i].size(2)))
            bo = tuple(ol)
        grid = (len(bo) - 1, 1, 1, 1, b, k_r, c_tot, bo)
    return _gather_sharded_geo_tile(shards, blk_ids, cid_ids, c_tot, grid, blk_offs_t, 0, 0, 0, b, 0, k_r)


def _scatter_sharded_node_grads(
    grad_sp: list[torch.Tensor | None],
    sp_start: int,
    sp_len: int,
    node_grid: tuple[int, int, int, int, int, tuple[int, ...]],
    g_loc: torch.Tensor | None,
    node_ids: torch.Tensor,
    node_act: torch.Tensor,
    offs_t: torch.Tensor | None = None,
    bt: int = 0,
    kt: int = 0,
    b_rel: int = 0,
    k_rel: int = 0,
) -> None:
    if g_loc is None or sp_len <= 0:
        return
    n_pt, n_bt, n_kt, _, _, p_offs = node_grid
    b_i, k_i, q_i, w_i = torch.nonzero(node_act, as_tuple=True)
    if b_i.numel() == 0:
        return
    n_all = node_ids[b_i, k_i, q_i, w_i]
    g_all = g_loc[b_i, k_i, q_i, w_i]
    bi_dst = b_i if b_rel == 0 else (b_i + b_rel)
    ki_dst = k_i if k_rel == 0 else (k_i + k_rel)
    if n_pt == 1:
        gbuf = grad_sp[sp_start + bt * n_kt + kt]
        if gbuf is not None:
            gbuf.index_put_((bi_dst, ki_dst, n_all), g_all, accumulate=True)
        return
    if offs_t is None:
        offs_t = torch.tensor(p_offs, dtype=torch.int64, device=node_ids.device)
    owner = torch.searchsorted(offs_t[1:], n_all.contiguous(), right=True).clamp(0, n_pt - 1)
    for pt_i in torch.unique(owner).tolist():
        pt = int(pt_i)
        gbuf = grad_sp[sp_start + (pt * n_bt + bt) * n_kt + kt]
        if gbuf is None:
            continue
        m_s = owner == pt
        gbuf.index_put_((bi_dst[m_s], ki_dst[m_s], n_all[m_s] - p_offs[pt]), g_all[m_s], accumulate=True)


def _scatter_sharded_geo_grads(
    grad_sp: list[torch.Tensor | None],
    sp_start: int,
    sp_len: int,
    grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]],
    g_loc: torch.Tensor | None,
    blk_ids: torch.Tensor,
    cid_ids: torch.Tensor,
    node_act: torch.Tensor,
    blk_offs_t: torch.Tensor | None = None,
    batch_t: int = 0,
    kt: int = 0,
    b_rel: int = 0,
    k_rel: int = 0,
) -> None:
    if g_loc is None or sp_len <= 0:
        return
    b_i, k_i, q_i, w_i = torch.nonzero(node_act, as_tuple=True)
    if b_i.numel() == 0:
        return
    bl_all = blk_ids[b_i, k_i, q_i, w_i]
    ci_all = cid_ids[b_i, k_i, q_i, w_i]
    g_all = g_loc[b_i, k_i, q_i, w_i]
    bi_dst = b_i if b_rel == 0 else (b_i + b_rel)
    ki_dst = k_i if k_rel == 0 else (k_i + k_rel)
    n_bt, n_batch_t, n_kt, n_ct, _, _, c_step, blk_offs_tuple = grid
    if n_bt == 1 and n_ct == 1:
        gbuf = grad_sp[sp_start + ((0 * n_batch_t + batch_t) * n_kt + kt) * n_ct + 0]
        if gbuf is not None:
            gbuf.index_put_((bi_dst, ki_dst, bl_all, ci_all), g_all, accumulate=True)
        return
    if blk_offs_t is None:
        blk_offs_t = torch.tensor(blk_offs_tuple, dtype=torch.int64, device=blk_ids.device)
    bt_all = torch.searchsorted(blk_offs_t[1:], bl_all.contiguous(), right=True).clamp(0, n_bt - 1) if n_bt > 1 else torch.zeros_like(bl_all)
    ct_all = (ci_all // c_step) if n_ct > 1 else torch.zeros_like(ci_all)
    owner = bt_all * n_ct + ct_all
    for oi_i in torch.unique(owner).tolist():
        oi = int(oi_i)
        bt = oi // n_ct
        ct = oi % n_ct
        gbuf = grad_sp[sp_start + ((bt * n_batch_t + batch_t) * n_kt + kt) * n_ct + ct]
        if gbuf is None:
            continue
        m_s = owner == oi
        gbuf.index_put_(
            (bi_dst[m_s], ki_dst[m_s], bl_all[m_s] - blk_offs_tuple[bt], ci_all[m_s] - ct * c_step),
            g_all[m_s], accumulate=True,
        )


def _precompute_cov_shard_stats(
    shards: tuple[torch.Tensor, ...],
    need_frob: bool,
    *,
    node_grid: tuple[int, int, int, int, int, tuple[int, ...]] | None = None,
    geo_grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]] | None = None,
    b_tot: int = 0,
    k_tot: int = 0,
    c_tot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Precompute per-node `(abs_max, is_finite, frob_norm)` ONCE per shard (supports 3D temporal & 4D geo tiling!)."""
    with torch.no_grad():
        if geo_grid is not None and (geo_grid[1] > 1 or geo_grid[2] > 1 or geo_grid[3] > 1):
            n_bt, n_batch_t, n_kt, n_ct, b_step, k_step, c_step, blk_offs = geo_grid
            b_sz = b_tot if b_tot > 0 else sum(int(shards[(0 * n_batch_t + bt_i) * n_kt * n_ct].size(0)) for bt_i in range(n_batch_t))
            n_blk = blk_offs[-1]
            dev = shards[0].device
            mx = torch.empty((b_sz, k_tot, n_blk, c_tot), dtype=torch.float64, device=dev)
            fin = torch.empty((b_sz, k_tot, n_blk, c_tot), dtype=torch.bool, device=dev)
            fr = torch.empty((b_sz, k_tot, n_blk, c_tot), dtype=torch.float64, device=dev) if need_frob else None
            for bt in range(n_bt):
                i0, i1 = blk_offs[bt], blk_offs[bt + 1]
                for batch_t in range(n_batch_t):
                    b0 = batch_t * b_step
                    b1 = min(b_sz, b0 + b_step)
                    for kt in range(n_kt):
                        k0 = kt * k_step
                        k1 = min(k_tot, k0 + k_step)
                        for ct in range(n_ct):
                            c0 = ct * c_step
                            c1 = min(c_tot, c0 + c_step)
                            sd = shards[((bt * n_batch_t + batch_t) * n_kt + kt) * n_ct + ct].detach()
                            mx[b0:b1, k0:k1, i0:i1, c0:c1] = sd.abs().amax(dim=(-2, -1))
                            fin[b0:b1, k0:k1, i0:i1, c0:c1] = torch.isfinite(sd).all(dim=(-2, -1))
                            if fr is not None:
                                fr[b0:b1, k0:k1, i0:i1, c0:c1] = _safe_l2_norm(sd.flatten(-2), dim=-1, keepdim=False, upper=True)
            return mx, fin, fr
        if node_grid is not None and (node_grid[1] > 1 or node_grid[2] > 1):
            n_pt, n_bt, n_kt, b_step, k_step, p_offs = node_grid
            b_sz = b_tot if b_tot > 0 else sum(int(shards[bt * n_kt].size(0)) for bt in range(n_bt))
            k_sz = k_tot if k_tot > 0 else sum(int(shards[kt].size(1)) for kt in range(n_kt))
            n_nodes = p_offs[-1]
            dev = shards[0].device
            mx = torch.empty((b_sz, k_sz, n_nodes), dtype=torch.float64, device=dev)
            fin = torch.empty((b_sz, k_sz, n_nodes), dtype=torch.bool, device=dev)
            fr = torch.empty((b_sz, k_sz, n_nodes), dtype=torch.float64, device=dev) if need_frob else None
            for pt in range(n_pt):
                p0, p1 = p_offs[pt], p_offs[pt + 1]
                for bt in range(n_bt):
                    b0 = bt * b_step
                    b1 = min(b_sz, b0 + b_step)
                    for kt in range(n_kt):
                        k0 = kt * k_step
                        k1 = min(k_sz, k0 + k_step)
                        sd = shards[(pt * n_bt + bt) * n_kt + kt].detach()
                        mx[b0:b1, k0:k1, p0:p1] = sd.abs().amax(dim=(-2, -1))
                        fin[b0:b1, k0:k1, p0:p1] = torch.isfinite(sd).all(dim=(-2, -1))
                        if fr is not None:
                            fr[b0:b1, k0:k1, p0:p1] = _safe_l2_norm(sd.flatten(-2), dim=-1, keepdim=False, upper=True)
            return mx, fin, fr
        mx_l: list[torch.Tensor] = []
        fin_l: list[torch.Tensor] = []
        fr_l: list[torch.Tensor] = []
        for sh in shards:
            sd = sh.detach()
            mx_l.append(sd.abs().amax(dim=(-2, -1)))
            fin_l.append(torch.isfinite(sd).all(dim=(-2, -1)))
            if need_frob:
                fr_l.append(_safe_l2_norm(sd.flatten(-2), dim=-1, keepdim=False, upper=True))
        mx = mx_l[0] if len(mx_l) == 1 else torch.cat(mx_l, dim=2)
        fin = fin_l[0] if len(fin_l) == 1 else torch.cat(fin_l, dim=2)
        fr = (fr_l[0] if len(fr_l) == 1 else torch.cat(fr_l, dim=2)) if need_frob else None
    return mx, fin, fr


def _contract_node_cov_budgeted(
    q_per_node: torch.Tensor,                  # [B, K, qc, W, d] FP64 (already backed by canonical broadcast!)
    tau_d: torch.Tensor,                       # [1, K, 1, 1] FP64
    cov_b_shards: Any,                         # tuple or _ContiguousShardView of [b_sub, k_sub, ln_s, d, r_or_d]
    cov_a_shards: Any | None,                  # tuple or _ContiguousShardView or None
    s_ids: torch.Tensor,                       # [B, K, qc, W] int64
    s_act: torch.Tensor,                       # [B, K, qc, W] bool
    *,
    bwd_mode: bool = False,
    need_cb: bool = False,
    need_ca: bool = False,
    need_frob: bool = False,
    cb_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    ca_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    cb_sp_span: tuple[int, int] = (0, 0),
    ca_sp_span: tuple[int, int] = (0, 0),
    node_grid: tuple[int, int, int, int, int, tuple[int, ...]] | None = None,
    cb_offs_t: torch.Tensor | None = None,
    ca_offs_t: torch.Tensor | None = None,
    req_inps: list[torch.Tensor] | None = None,
    req_tags: list[tuple[str, Any]] | None = None,
    tag_kind: str = "node_sh",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Contract `B_p (A_p^T q)` in `<= 4 MiB` `(b, k, W)`-tiles with pre-matmul overflow guard & ZERO per-chunk host loops (R4-1, R4-3, R4-9, R6-4, R6-5(A)!)."""
    b, k_r, qc, w_tot, d_m = q_per_node.shape
    dev = q_per_node.device
    r_dim = cov_b_shards[0].size(-1)
    if w_tot == 0:
        z0 = torch.zeros((b, k_r, qc, 0), dtype=torch.float64, device=dev) if need_frob else None
        return (
            torch.zeros((b, k_r, qc, 0, d_m), dtype=torch.float64, device=dev),
            torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev),
            z0, z0,
        )
    if node_grid is None:
        sh_offs_b = [0]
        for si in range(len(cov_b_shards)):
            sh_offs_b.append(sh_offs_b[-1] + int(cov_b_shards[si].size(2)))
        node_grid = (len(cov_b_shards), 1, 1, b, k_r, tuple(sh_offs_b))
    n_pt, n_bt, n_kt, b_step, k_step, p_offs = node_grid
    if cb_offs_t is None and n_pt > 1:
        cb_offs_t = torch.tensor(p_offs, dtype=torch.int64, device=dev)
    if cov_a_shards is not None and ca_offs_t is None and n_pt > 1:
        ca_offs_t = cb_offs_t

    if cb_stats is None:
        cb_stats = _precompute_cov_shard_stats(cov_b_shards, need_frob, node_grid=node_grid, b_tot=b, k_tot=k_r)
    cb_mx_all, cb_fin_all, cb_fr_all = cb_stats
    if cov_a_shards is not None:
        if ca_stats is None:
            ca_stats = _precompute_cov_shard_stats(cov_a_shards, need_frob, node_grid=node_grid, b_tot=b, k_tot=k_r)
        ca_mx_all, ca_fin_all, ca_fr_all = ca_stats
    else:
        ca_mx_all = ca_fin_all = ca_fr_all = None

    budget_c = _WORK_MEM_BUDGET // 4
    l_d = math.log(float(max(1, d_m)))
    l_dr = l_d + math.log(float(max(1, r_dim)))
    tau_abs = tau_d.detach().abs()
    lt_all = _safe_log_max_det(tau_abs)
    tau_nonfin_all = ~torch.isfinite(tau_abs)

    # Split `q_per_node` along `(dim=0, dim=1)` matching `(b_step, k_step)` (and sub-tile if needed -> <= 4 MiB, 0 `slice_backward`!)
    b_tiles: list[tuple[int, int, int, int]] = []  # (bt, b0, b1, b_rel0)
    for bt in range(n_bt):
        gb0 = bt * b_step
        gb1 = min(b, gb0 + b_step)
        sub_b = max(1, min(gb1 - gb0, budget_c // max(1, qc * d_m * r_dim)))
        for b0 in range(gb0, gb1, sub_b):
            b1 = min(gb1, b0 + sub_b)
            b_tiles.append((bt, b0, b1, b0 - gb0))
    b_lens = [b1 - b0 for _, b0, b1, _ in b_tiles]
    q_b_sp = (q_per_node,) if len(b_tiles) == 1 else torch.split(q_per_node, b_lens, dim=0)

    fo_b_rows: list[torch.Tensor] = []
    inv_b_rows: list[torch.Tensor] = []
    bf_b_rows: list[torch.Tensor] = []
    af_b_rows: list[torch.Tensor] = []
    cb_st, cb_ln = cb_sp_span
    ca_st, ca_ln = ca_sp_span

    for b_ti, (bt, b0, b1, b_rel0) in enumerate(b_tiles):
        b_sub = b1 - b0
        b_rel1 = b_rel0 + b_sub
        k_tiles: list[tuple[int, int, int, int]] = []  # (kt, k0, k1, k_rel0)
        for kt in range(n_kt):
            gk0 = kt * k_step
            gk1 = min(k_r, gk0 + k_step)
            sub_k = max(1, min(gk1 - gk0, budget_c // max(1, b_sub * qc * d_m * r_dim)))
            for k0 in range(gk0, gk1, sub_k):
                k1 = min(gk1, k0 + sub_k)
                k_tiles.append((kt, k0, k1, k0 - gk0))
        k_lens = [k1 - k0 for _, k0, k1, _ in k_tiles]
        q_bk_sp = (q_b_sp[b_ti],) if len(k_tiles) == 1 else torch.split(q_b_sp[b_ti], k_lens, dim=1)

        fo_k_cols: list[torch.Tensor] = []
        inv_k_cols: list[torch.Tensor] = []
        bf_k_cols: list[torch.Tensor] = []
        af_k_cols: list[torch.Tensor] = []

        for k_ti, (kt, k0, k1, k_rel0) in enumerate(k_tiles):
            k_sub = k1 - k0
            k_rel1 = k_rel0 + k_sub
            w_step = max(1, budget_c // max(1, b_sub * k_sub * qc * d_m * r_dim))
            q_bk = q_bk_sp[k_ti]
            q_chunks = (q_bk,) if w_step >= w_tot else torch.split(q_bk, w_step, dim=-2)
            ids_bk = s_ids[b0:b1, k0:k1]
            act_bk = s_act[b0:b1, k0:k1]
            lt = lt_all[:, k0:k1]
            tau_nonfin = tau_nonfin_all[:, k0:k1]
            cb_mx_bk = cb_mx_all[b0:b1, k0:k1]
            cb_fin_bk = cb_fin_all[b0:b1, k0:k1]
            cb_fr_bk = None if cb_fr_all is None else cb_fr_all[b0:b1, k0:k1]
            ca_mx_bk = None if ca_mx_all is None else ca_mx_all[b0:b1, k0:k1]
            ca_fin_bk = None if ca_fin_all is None else ca_fin_all[b0:b1, k0:k1]
            ca_fr_bk = None if ca_fr_all is None else ca_fr_all[b0:b1, k0:k1]

            fo_parts: list[torch.Tensor] = []
            inv_parts: list[torch.Tensor] = []
            bf_parts: list[torch.Tensor] = []
            af_parts: list[torch.Tensor] = []
            for ch_i, w0 in enumerate(range(0, w_tot, w_step)):
                w1 = min(w_tot, w0 + w_step)
                ids_sl = ids_bk[..., w0:w1]
                act_sl = act_bk[..., w0:w1]
                q_sl = q_chunks[ch_i]
                if bwd_mode:
                    with torch.no_grad():
                        cb_sl = _gather_sharded_bk_tile(cov_b_shards, ids_sl, node_grid, cb_offs_t, bt, kt, b_rel0, b_rel1, k_rel0, k_rel1)
                    cb_sl = cb_sl.requires_grad_(need_cb)
                    if cov_a_shards is not None:
                        with torch.no_grad():
                            ca_sl = _gather_sharded_bk_tile(cov_a_shards, ids_sl, node_grid, ca_offs_t, bt, kt, b_rel0, b_rel1, k_rel0, k_rel1)
                        ca_sl = ca_sl.requires_grad_(need_ca)
                    else:
                        ca_sl = None
                else:
                    cb_sl = _gather_sharded_bk_tile(cov_b_shards, ids_sl, node_grid, cb_offs_t, bt, kt, b_rel0, b_rel1, k_rel0, k_rel1)
                    ca_sl = (
                        _gather_sharded_bk_tile(cov_a_shards, ids_sl, node_grid, ca_offs_t, bt, kt, b_rel0, b_rel1, k_rel0, k_rel1)
                        if cov_a_shards is not None
                        else None
                    )

                with torch.no_grad():
                    qd_sl = q_sl.detach()
                    q_mx = qd_sl.abs().amax(dim=-1)
                    cb_mx = _gather_bk_nodes(cb_mx_bk, ids_sl)
                    cb_fin = _gather_bk_nodes(cb_fin_bk, ids_sl)
                    lq = _safe_log_max_det(q_mx)
                    lb = _safe_log_max_det(cb_mx)
                    nonfin_sl = tau_nonfin | (~torch.isfinite(qd_sl).all(dim=-1)) | (~cb_fin)
                    need_mask_cb = bool((~cb_fin).any().item())
                    if ca_sl is not None and ca_mx_bk is not None and ca_fin_bk is not None:
                        ca_mx = _gather_bk_nodes(ca_mx_bk, ids_sl)
                        ca_fin = _gather_bk_nodes(ca_fin_bk, ids_sl)
                        la = _safe_log_max_det(ca_mx)
                        nonfin_sl = nonfin_sl | (~ca_fin)
                        need_mask_ca = bool((~ca_fin).any().item())
                        ov_s1 = (lq + la + l_d) > 695.0
                    else:
                        la = torch.zeros_like(lq)
                        need_mask_ca = False
                        ov_s1 = torch.zeros_like(act_sl)
                    ov_s2 = (lq + la + lb + l_dr) > 695.0
                    ov_s3 = (lq + la + lb + lt + l_dr) > 695.0
                    fo_inv_sl = act_sl & (nonfin_sl | ov_s1 | ov_s2 | ov_s3)
                    act_safe_sl = act_sl & (~fo_inv_sl)
                    any_inv = bool(fo_inv_sl.any().item())
                    if need_frob and cb_fr_bk is not None:
                        bf_sl = torch.where(act_safe_sl, _gather_bk_nodes(cb_fr_bk, ids_sl), torch.zeros_like(cb_mx))
                        if ca_fr_bk is not None:
                            af_sl = torch.where(act_safe_sl, _gather_bk_nodes(ca_fr_bk, ids_sl), torch.zeros_like(cb_mx))
                        else:
                            af_sl = torch.where(act_safe_sl, torch.ones_like(cb_mx), torch.zeros_like(cb_mx))
                        bf_parts.append(bf_sl)
                        af_parts.append(af_sl)

                if bwd_mode:
                    if need_cb and req_inps is not None and req_tags is not None:
                        req_inps.append(cb_sl)
                        req_tags.append((tag_kind, (cb_st, cb_ln, node_grid, ids_sl, act_safe_sl, cb_offs_t, bt, kt, b_rel0, k_rel0)))
                    if ca_sl is not None and need_ca and req_inps is not None and req_tags is not None:
                        req_inps.append(ca_sl)
                        req_tags.append((tag_kind, (ca_st, ca_ln, node_grid, ids_sl, act_safe_sl, ca_offs_t, bt, kt, b_rel0, k_rel0)))

                q_m = torch.where(act_safe_sl.unsqueeze(-1), q_sl, torch.zeros_like(q_sl))
                cb_m = torch.where(act_safe_sl.unsqueeze(-1).unsqueeze(-1), cb_sl, torch.zeros_like(cb_sl)) if (need_mask_cb or any_inv) else cb_sl
                if ca_sl is not None:
                    ca_m = torch.where(act_safe_sl.unsqueeze(-1).unsqueeze(-1), ca_sl, torch.zeros_like(ca_sl)) if (need_mask_ca or any_inv) else ca_sl
                    at_q = torch.matmul(q_m.unsqueeze(-2), ca_m).squeeze(-2)
                    fo_sl = torch.matmul(cb_m, at_q.unsqueeze(-1)).squeeze(-1)
                else:
                    fo_sl = torch.matmul(cb_m, q_m.unsqueeze(-1)).squeeze(-1)
                fo_parts.append(torch.where(act_safe_sl.unsqueeze(-1), fo_sl, torch.zeros_like(fo_sl)))
                inv_parts.append(fo_inv_sl)

            fo_k_cols.append(fo_parts[0] if len(fo_parts) == 1 else torch.cat(fo_parts, dim=-2))
            inv_k_cols.append(inv_parts[0] if len(inv_parts) == 1 else torch.cat(inv_parts, dim=-1))
            if bf_parts:
                bf_k_cols.append(bf_parts[0] if len(bf_parts) == 1 else torch.cat(bf_parts, dim=-1))
                af_k_cols.append(af_parts[0] if len(af_parts) == 1 else torch.cat(af_parts, dim=-1))

        fo_b_rows.append(fo_k_cols[0] if len(fo_k_cols) == 1 else torch.cat(fo_k_cols, dim=1))
        inv_b_rows.append(inv_k_cols[0] if len(inv_k_cols) == 1 else torch.cat(inv_k_cols, dim=1))
        if bf_k_cols:
            bf_b_rows.append(bf_k_cols[0] if len(bf_k_cols) == 1 else torch.cat(bf_k_cols, dim=1))
            af_b_rows.append(af_k_cols[0] if len(af_k_cols) == 1 else torch.cat(af_k_cols, dim=1))

    return (
        fo_b_rows[0] if len(fo_b_rows) == 1 else torch.cat(fo_b_rows, dim=0),
        inv_b_rows[0] if len(inv_b_rows) == 1 else torch.cat(inv_b_rows, dim=0),
        (bf_b_rows[0] if len(bf_b_rows) == 1 else torch.cat(bf_b_rows, dim=0)) if bf_b_rows else None,
        (af_b_rows[0] if len(af_b_rows) == 1 else torch.cat(af_b_rows, dim=0)) if af_b_rows else None,
    )


def _contract_geo_cov_budgeted(
    q_per_node: torch.Tensor,                  # [B, K, qc, W, d] FP64
    tau_d: torch.Tensor,                       # [1, K, 1, 1] FP64
    cov_b_shards: Any,                         # tuple or _ContiguousShardView of [b_sub, k_sub, ln_s, c_sub, d, r_or_d]
    bases_t: torch.Tensor | None,              # [C, d, r] FP64 (detached orthonormal P_c) or None
    s_blk: torch.Tensor,                       # [B, K, qc, W] int64
    s_cid: torch.Tensor,                       # [B, K, qc, W] int64
    s_act: torch.Tensor,                       # [B, K, qc, W] bool
    c_tot: int,
    *,
    bwd_mode: bool = False,
    need_cb: bool = False,
    need_frob: bool = False,
    cb_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    cb_sp_span: tuple[int, int] = (0, 0),
    cov_grid: tuple[int, int, int, int, int, int, int, tuple[int, ...]] | None = None,
    blk_offs_t: torch.Tensor | None = None,
    anchors_lr: torch.Tensor | None = None,    # [C, d] unit anchors when is_lr and bases_t is None (implicit Householder -> R6-5(C)!)
    r_eff_lr: int = 0,
    req_inps: list[torch.Tensor] | None = None,
    req_tags: list[tuple[str, Any]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Contract geometric cone `B_c (P_c^T q)` in `<= 4 MiB` `(b, k, W)`-tiles with ZERO per-chunk host loops (R4-1, R4-3, R4-9, R6-4, R6-5(A/C)!)."""
    b, k_r, qc, w_tot, d_m = q_per_node.shape
    dev = q_per_node.device
    r_dim = cov_b_shards[0].size(-1)
    if w_tot == 0:
        z0 = torch.zeros((b, k_r, qc, 0), dtype=torch.float64, device=dev) if need_frob else None
        return (
            torch.zeros((b, k_r, qc, 0, d_m), dtype=torch.float64, device=dev),
            torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev),
            z0, z0,
        )
    if cov_grid is None:
        sh_offs = [0]
        for si in range(len(cov_b_shards)):
            sh_offs.append(sh_offs[-1] + int(cov_b_shards[si].size(2)))
        cov_grid = (len(cov_b_shards), 1, 1, 1, b, k_r, c_tot, tuple(sh_offs))
    n_bt, n_batch_t, n_kt, n_ct, b_step, k_step, c_step, blk_offs_tuple = cov_grid
    if blk_offs_t is None and n_bt > 1:
        blk_offs_t = torch.tensor(blk_offs_tuple, dtype=torch.int64, device=dev)

    if cb_stats is None:
        cb_stats = _precompute_cov_shard_stats(cov_b_shards, need_frob, geo_grid=cov_grid, b_tot=b, k_tot=k_r, c_tot=c_tot)
    cb_mx_all, cb_fin_all, cb_fr_all = cb_stats

    budget_c = _WORK_MEM_BUDGET // 4
    is_lr_proj = (bases_t is not None) or (r_eff_lr > 0 and anchors_lr is not None)
    l_d = math.log(float(max(1, d_m)))
    l_dr = l_d + math.log(float(max(1, r_dim)))
    tau_abs = tau_d.detach().abs()
    lt_all = _safe_log_max_det(tau_abs)
    tau_nonfin_all = ~torch.isfinite(tau_abs)
    a_frob_const = math.sqrt(float(r_dim)) if is_lr_proj else 1.0

    b_tiles: list[tuple[int, int, int, int]] = []  # (batch_t, b0, b1, b_rel0)
    for batch_t in range(n_batch_t):
        gb0 = batch_t * b_step
        gb1 = min(b, gb0 + b_step)
        sub_b = max(1, min(gb1 - gb0, budget_c // max(1, qc * d_m * r_dim)))
        for b0 in range(gb0, gb1, sub_b):
            b1 = min(gb1, b0 + sub_b)
            b_tiles.append((batch_t, b0, b1, b0 - gb0))
    b_lens = [b1 - b0 for _, b0, b1, _ in b_tiles]
    q_b_sp = (q_per_node,) if len(b_tiles) == 1 else torch.split(q_per_node, b_lens, dim=0)

    fo_b_rows: list[torch.Tensor] = []
    inv_b_rows: list[torch.Tensor] = []
    bf_b_rows: list[torch.Tensor] = []
    af_b_rows: list[torch.Tensor] = []
    cb_st, cb_ln = cb_sp_span

    for b_ti, (batch_t, b0, b1, b_rel0) in enumerate(b_tiles):
        b_sub = b1 - b0
        b_rel1 = b_rel0 + b_sub
        k_tiles: list[tuple[int, int, int, int]] = []  # (kt, k0, k1, k_rel0)
        for kt in range(n_kt):
            gk0 = kt * k_step
            gk1 = min(k_r, gk0 + k_step)
            sub_k = max(1, min(gk1 - gk0, budget_c // max(1, b_sub * qc * d_m * r_dim)))
            for k0 in range(gk0, gk1, sub_k):
                k1 = min(gk1, k0 + sub_k)
                k_tiles.append((kt, k0, k1, k0 - gk0))
        k_lens = [k1 - k0 for _, k0, k1, _ in k_tiles]
        q_bk_sp = (q_b_sp[b_ti],) if len(k_tiles) == 1 else torch.split(q_b_sp[b_ti], k_lens, dim=1)

        fo_k_cols: list[torch.Tensor] = []
        inv_k_cols: list[torch.Tensor] = []
        bf_k_cols: list[torch.Tensor] = []
        af_k_cols: list[torch.Tensor] = []

        for k_ti, (kt, k0, k1, k_rel0) in enumerate(k_tiles):
            k_sub = k1 - k0
            k_rel1 = k_rel0 + k_sub
            w_step = max(1, budget_c // max(1, b_sub * k_sub * qc * d_m * r_dim))
            q_bk = q_bk_sp[k_ti]
            q_chunks = (q_bk,) if w_step >= w_tot else torch.split(q_bk, w_step, dim=-2)
            blk_bk = s_blk[b0:b1, k0:k1]
            cid_bk = s_cid[b0:b1, k0:k1]
            act_bk = s_act[b0:b1, k0:k1]
            lt = lt_all[:, k0:k1]
            tau_nonfin = tau_nonfin_all[:, k0:k1]
            cb_mx_bk = cb_mx_all[b0:b1, k0:k1]
            cb_fin_bk = cb_fin_all[b0:b1, k0:k1]
            cb_fr_bk = None if cb_fr_all is None else cb_fr_all[b0:b1, k0:k1]

            fo_parts: list[torch.Tensor] = []
            inv_parts: list[torch.Tensor] = []
            bf_parts: list[torch.Tensor] = []
            af_parts: list[torch.Tensor] = []
            for ch_i, w0 in enumerate(range(0, w_tot, w_step)):
                w1 = min(w_tot, w0 + w_step)
                blk_sl = blk_bk[..., w0:w1]
                cid_sl = cid_bk[..., w0:w1]
                act_sl = act_bk[..., w0:w1]
                q_sl = q_chunks[ch_i]
                if bwd_mode:
                    with torch.no_grad():
                        cb_sl = _gather_sharded_geo_tile(
                            cov_b_shards, blk_sl, cid_sl, c_tot, cov_grid, blk_offs_t,
                            batch_t, kt, b_rel0, b_rel1, k_rel0, k_rel1,
                        )
                    cb_sl = cb_sl.requires_grad_(need_cb)
                else:
                    cb_sl = _gather_sharded_geo_tile(
                        cov_b_shards, blk_sl, cid_sl, c_tot, cov_grid, blk_offs_t,
                        batch_t, kt, b_rel0, b_rel1, k_rel0, k_rel1,
                    )

                with torch.no_grad():
                    qd_sl = q_sl.detach()
                    q_mx = qd_sl.abs().amax(dim=-1)
                    cb_mx = _gather_geo_prefix(cb_mx_bk, blk_sl, cid_sl, c_tot)
                    cb_fin = _gather_geo_prefix(cb_fin_bk, blk_sl, cid_sl, c_tot)
                    lq = _safe_log_max_det(q_mx)
                    lb = _safe_log_max_det(cb_mx)
                    nonfin_sl = tau_nonfin | (~torch.isfinite(qd_sl).all(dim=-1)) | (~cb_fin)
                    need_mask_cb = bool((~cb_fin).any().item())
                    ov_s1 = (lq + l_d) > 695.0 if is_lr_proj else torch.zeros_like(act_sl)
                    ov_s2 = (lq + lb + l_dr) > 695.0
                    ov_s3 = (lq + lb + lt + l_dr) > 695.0
                    fo_inv_sl = act_sl & (nonfin_sl | ov_s1 | ov_s2 | ov_s3)
                    act_safe_sl = act_sl & (~fo_inv_sl)
                    any_inv = bool(fo_inv_sl.any().item())
                    if need_frob and cb_fr_bk is not None:
                        bf_sl = torch.where(act_safe_sl, _gather_geo_prefix(cb_fr_bk, blk_sl, cid_sl, c_tot), torch.zeros_like(cb_mx))
                        af_sl = torch.where(act_safe_sl, torch.full_like(cb_mx, a_frob_const), torch.zeros_like(cb_mx))
                        bf_parts.append(bf_sl)
                        af_parts.append(af_sl)

                if bwd_mode and need_cb and req_inps is not None and req_tags is not None:
                    req_inps.append(cb_sl)
                    req_tags.append(("geo_sh", (cb_st, cb_ln, cov_grid, blk_sl, cid_sl, act_safe_sl, blk_offs_t, batch_t, kt, b_rel0, k_rel0)))

                q_m = torch.where(act_safe_sl.unsqueeze(-1), q_sl, torch.zeros_like(q_sl))
                cb_m = torch.where(act_safe_sl.unsqueeze(-1).unsqueeze(-1), cb_sl, torch.zeros_like(cb_sl)) if (need_mask_cb or any_inv) else cb_sl
                if is_lr_proj:
                    if bases_t is not None:
                        p_sl = bases_t[cid_sl]
                    else:
                        assert anchors_lr is not None
                        p_sl = _householder_basis_cols(anchors_lr[cid_sl.reshape(-1)], r_eff_lr).reshape(*cid_sl.shape, d_m, r_eff_lr)
                    at_q = torch.matmul(q_m.unsqueeze(-2), p_sl).squeeze(-2)
                    fo_sl = torch.matmul(cb_m, at_q.unsqueeze(-1)).squeeze(-1)
                else:
                    fo_sl = torch.matmul(cb_m, q_m.unsqueeze(-1)).squeeze(-1)
                fo_parts.append(torch.where(act_safe_sl.unsqueeze(-1), fo_sl, torch.zeros_like(fo_sl)))
                inv_parts.append(fo_inv_sl)

            fo_k_cols.append(fo_parts[0] if len(fo_parts) == 1 else torch.cat(fo_parts, dim=-2))
            inv_k_cols.append(inv_parts[0] if len(inv_parts) == 1 else torch.cat(inv_parts, dim=-1))
            if bf_parts:
                bf_k_cols.append(bf_parts[0] if len(bf_parts) == 1 else torch.cat(bf_parts, dim=-1))
                af_k_cols.append(af_parts[0] if len(af_parts) == 1 else torch.cat(af_parts, dim=-1))

        fo_b_rows.append(fo_k_cols[0] if len(fo_k_cols) == 1 else torch.cat(fo_k_cols, dim=1))
        inv_b_rows.append(inv_k_cols[0] if len(inv_k_cols) == 1 else torch.cat(inv_k_cols, dim=1))
        if bf_k_cols:
            bf_b_rows.append(bf_k_cols[0] if len(bf_k_cols) == 1 else torch.cat(bf_k_cols, dim=1))
            af_b_rows.append(af_k_cols[0] if len(af_k_cols) == 1 else torch.cat(af_k_cols, dim=1))

    return (
        fo_b_rows[0] if len(fo_b_rows) == 1 else torch.cat(fo_b_rows, dim=0),
        inv_b_rows[0] if len(inv_b_rows) == 1 else torch.cat(inv_b_rows, dim=0),
        (bf_b_rows[0] if len(bf_b_rows) == 1 else torch.cat(bf_b_rows, dim=0)) if bf_b_rows else None,
        (af_b_rows[0] if len(af_b_rows) == 1 else torch.cat(af_b_rows, dim=0)) if af_b_rows else None,
    )


def _assemble_log_domain_output_and_cert(
    q_d: torch.Tensor,              # [B, K, qc, d] FP64
    tau_d: torch.Tensor,            # [1, K, 1, 1] FP64
    u_d: torch.Tensor,              # [1, K, 1] FP64
    null_l_d: torch.Tensor | None,  # [1, K, 1] FP64 or None
    exact_res: dict[str, torch.Tensor],
    # Summarized nodes (compact `[B, K, qc, W_sum, ...]` or empty `W_sum=0`)
    sum_act: torch.Tensor,          # [B, K, qc, W_sum] bool
    sum_w: torch.Tensor,            # [B, K, qc, W_sum] FP64
    sum_s_c: torch.Tensor,          # [B, K, qc, W_sum] FP64
    sum_delta: torch.Tensor,        # [B, K, qc, W_sum] FP64
    sum_v: torch.Tensor,            # [B, K, qc, W_sum, d] FP64
    sum_vn_max: torch.Tensor,       # [B, K, qc, W_sum] FP64
    sum_kn_max: torch.Tensor,       # [B, K, qc, W_sum] FP64
    sum_score_nonfin: torch.Tensor, # [B, K, qc, W_sum] bool
    sum_cov_b: torch.Tensor | None, # [B, K, qc, W_sum, d, r_or_d] or None
    sum_cov_a: torch.Tensor | None, # [B, K, qc, W_sum, d, r] or None
    sum_cov_eta: torch.Tensor | None,  # [B, K, qc, W_sum] or None
    *,
    use_first_order: bool,
    out_dtype: torch.dtype,
    m_bound: float | None,
    m_tot: int,
    need_cert: bool,
    sum_fo_vec: torch.Tensor | None = None,  # [B, K, qc, W_sum, d] pre-contracted `B_p (A_p^T q)` (R3-11!)
    sum_valid: torch.Tensor | None = None,   # [B, K, qc, W_sum] bool explicit arithmetic validity (R3-2!)
    sum_fo_b_frob: torch.Tensor | None = None,  # [B, K, qc, W_sum] detached ||B||_F (R4-1!)
    sum_fo_a_frob: torch.Tensor | None = None,  # [B, K, qc, W_sum] detached ||A||_F or 1.0 (R4-1!)
    sum_fo_r_dim: int = 1,
    sum_fo_has_a: bool = False,
    graph_inputs: tuple[Any, ...] = (),
    raise_on_unsafe: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Unified overflow-free FP64 log-domain output & zero-slack Lean error certificate assembler.

    Fixes:
      - B6(A/B/D), R2-5, R2-7(D): Exact log-domain shift, subnormal floors, unclipped exp upper bounds.
      - R3-2: Explicit `sum_valid` flag guarantees unsafe summaries NEVER yield finite certs!
      - R3-7(B): Stable left-compaction of all active summaries eliminates inter-level tree padding drift!
      - R3-9: Pre-differentiable row safety guard isolates overflowing rows so valid entries & `tau` get 0 NaN grads!
      - R3-11: Accepts pre-contracted `sum_fo_vec: [..., d]` so `[..., d, d]` is NEVER materialized here!
    """
    b, k_r, qc, d_m = q_d.shape
    dev = q_d.device
    w_s = sum_act.size(-1)
    s_act = sum_act & (sum_w.detach() > 0.0)

    # Stable left-compaction of ALL active summaries (eliminates inter-level padding -> fixes R3-7(B)!)
    if w_s > 0:
        max_act = int(s_act.sum(dim=-1).max().item())
        if max_act == 0:
            w_s = 0
        else:
            perm = torch.argsort((~s_act).to(torch.int8), dim=-1, stable=True)[..., :max_act]
            perm_d = perm.unsqueeze(-1).expand(b, k_r, qc, max_act, d_m)
            s_act = s_act.gather(-1, perm)
            sum_w = sum_w.gather(-1, perm)
            sum_s_c = sum_s_c.gather(-1, perm)
            sum_delta = sum_delta.gather(-1, perm)
            sum_v = sum_v.gather(-2, perm_d)
            sum_vn_max = sum_vn_max.gather(-1, perm)
            sum_kn_max = sum_kn_max.gather(-1, perm)
            sum_score_nonfin = sum_score_nonfin.gather(-1, perm)
            if sum_valid is not None:
                sum_valid = sum_valid.gather(-1, perm)
            if sum_cov_eta is not None:
                sum_cov_eta = sum_cov_eta.gather(-1, perm)
            if sum_fo_vec is not None:
                sum_fo_vec = sum_fo_vec.gather(-2, perm_d)
            if sum_fo_b_frob is not None:
                sum_fo_b_frob = sum_fo_b_frob.gather(-1, perm)
            if sum_fo_a_frob is not None:
                sum_fo_a_frob = sum_fo_a_frob.gather(-1, perm)
            if sum_cov_b is not None:
                r_b = sum_cov_b.size(-1)
                sum_cov_b = sum_cov_b.gather(-3, perm.unsqueeze(-1).unsqueeze(-1).expand(b, k_r, qc, max_act, d_m, r_b))
            if sum_cov_a is not None:
                r_a = sum_cov_a.size(-1)
                sum_cov_a = sum_cov_a.gather(-3, perm.unsqueeze(-1).unsqueeze(-1).expand(b, k_r, qc, max_act, d_m, r_a))
            w_s = max_act

    # Pre-differentiable row safety check (fixes R3-2, R3-9, R4-3: ZERO NaN grad leak from overflowing rows!)
    with torch.no_grad():
        any_sum_invalid = (s_act & (~sum_valid)).any(dim=-1) if (w_s > 0 and sum_valid is not None) else torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
        if w_s > 0 and use_first_order and sum_fo_vec is not None:
            fo_det = sum_fo_vec.detach()
            tau_fo_det = tau_d.detach().unsqueeze(-1)
            t_fo_prod = tau_fo_det * fo_det
            fo_row_bad = (
                s_act
                & (
                    (~torch.isfinite(fo_det).all(dim=-1))
                    | (~torch.isfinite(t_fo_prod).all(dim=-1))
                    | (~torch.isfinite(sum_v.detach() + t_fo_prod).all(dim=-1))
                )
            ).any(dim=-1)
        else:
            fo_row_bad = torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
        s_nonfin_any = (
            exact_res["score_nonfin"]
            | ((s_act & sum_score_nonfin).any(dim=-1) if w_s > 0 else torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev))
            | any_sum_invalid
            | fo_row_bad
        )
        if w_s > 0:
            s_c_det = sum_s_c.detach()
            s_c_fin = s_act & torch.isfinite(s_c_det)
            sum_max, has_sum = _canonical_tree_max(torch.where(s_c_fin, s_c_det, torch.zeros_like(s_c_det)), s_c_fin, dim=-1)
        else:
            sum_max = torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev)
            has_sum = torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)

        has_open = exact_res["has_vis"]
        sh_open = exact_res["shift"].detach()
        has_mem = has_open | has_sum
        sh_mem = torch.where(has_open & has_sum, torch.maximum(sh_open, sum_max), torch.where(has_sum, sum_max, sh_open))

        if null_l_d is not None:
            nl_val = null_l_d.detach().expand(b, k_r, qc)
            shift_y = torch.where(has_mem, torch.maximum(sh_mem, nl_val), nl_val)
        else:
            u_log_det = u_d.detach().log().expand(b, k_r, qc)
            shift_y = torch.where(has_mem, torch.maximum(sh_mem, u_log_det), torch.zeros_like(sh_mem))

        row_unsafe = s_nonfin_any | (~torch.isfinite(shift_y)) | (shift_y.abs() > 1e150)
        shift_y_safe = torch.where(row_unsafe, torch.zeros_like(shift_y), shift_y)
        has_open_safe = has_open & (~row_unsafe)
        s_act_safe = s_act & (~row_unsafe.unsqueeze(-1)) if w_s > 0 else s_act

    # Null weight in shifted domain: two-stage `(u_d * exp(h1)) * exp(h2)` avoids BOTH overflow AND log(u) grad underflow!
    if null_l_d is not None:
        u_y = torch.where(row_unsafe, torch.ones_like(shift_y_safe), torch.exp(torch.where(row_unsafe, torch.zeros_like(shift_y_safe), null_l_d - shift_y_safe)))
    else:
        neg_sh = -shift_y_safe
        h1 = neg_sh.clamp(-700.0, 700.0)
        h2 = neg_sh - h1
        u_y = torch.where(row_unsafe, torch.ones_like(shift_y_safe), (u_d * torch.exp(h1)) * torch.exp(h2))

    # Opened exact contribution rescaled to `shift_y_safe`
    scale_open = torch.where(has_open_safe, torch.exp(torch.where(has_open_safe, sh_open - shift_y_safe, torch.zeros_like(shift_y_safe))), torch.zeros_like(shift_y_safe))
    z_tot = u_y + exact_res["z_open"] * scale_open
    num_tot = exact_res["num_open"] * scale_open.unsqueeze(-1)

    # Summarized node contribution (differentiable & guarded against unsafe rows!)
    w_s_eff: torch.Tensor | None = None
    v_eff: torch.Tensor | None = None
    fo_term: torch.Tensor | None = None
    e_s: torch.Tensor | None = None
    z_sum = torch.zeros_like(z_tot)
    if w_s > 0:
        e_s = torch.where(s_act_safe, torch.exp(torch.where(s_act_safe, sum_s_c - shift_y_safe.unsqueeze(-1), torch.zeros_like(sum_s_c))), torch.zeros_like(sum_s_c))
        w_s_eff = torch.where(s_act_safe, sum_w * e_s, torch.zeros_like(sum_w))
        z_sum = _canonical_tree_sum(w_s_eff, s_act_safe, dim=-1)
        z_tot = z_tot + z_sum

        v_eff = torch.where(s_act_safe.unsqueeze(-1), sum_v, torch.zeros_like(sum_v))
        if use_first_order and (sum_fo_vec is not None or sum_cov_b is not None):
            if sum_fo_vec is not None:
                fo_vec = sum_fo_vec
            else:
                q_u = _CanonicalBroadcast1DFn.apply(q_d, s_act_safe) if (torch.is_grad_enabled() and q_d.requires_grad) else q_d.unsqueeze(-2)
                if sum_cov_a is not None:
                    at_q = torch.matmul(q_u.unsqueeze(-2), sum_cov_a).squeeze(-2)
                    fo_vec = torch.matmul(sum_cov_b, at_q.unsqueeze(-1)).squeeze(-1)
                else:
                    fo_vec = torch.matmul(sum_cov_b, q_u.unsqueeze(-1)).squeeze(-1)
            tau_fo = _CanonicalScalarBroadcast1DFn.apply(tau_d.squeeze(-1), s_act_safe).unsqueeze(-1) if (torch.is_grad_enabled() and tau_d.requires_grad) else tau_d.unsqueeze(-1)
            fo_m = torch.where(s_act_safe.unsqueeze(-1), fo_vec, torch.zeros_like(fo_vec))
            fo_term = tau_fo * fo_m
            v_eff = v_eff + fo_term

        num_sum = _canonical_tree_sum(e_s.unsqueeze(-1) * v_eff, s_act_safe.unsqueeze(-1), dim=-2)
        num_tot = num_tot + num_sum

    with torch.no_grad():
        div_bad = row_unsafe | (~torch.isfinite(z_tot.detach())) | (z_tot.detach() <= 0.0) | (~torch.isfinite(num_tot.detach()).all(dim=-1))
    z_div = torch.where(div_bad, torch.ones_like(z_tot), z_tot)
    num_div = torch.where(div_bad.unsqueeze(-1), torch.zeros_like(num_tot), num_tot)
    y_d = num_div / z_div.unsqueeze(-1)

    # Universal cancellation-free detached-shift normalization `y = c + num_c / z_tot` (fixes R6-2 for 1 OR K>=2 records!)
    # Fires ONLY in the record-dominated regime (`u_y < 0.25 * z_tot`), preserving null-dominated sub-scales untouched!
    with torch.no_grad():
        z_tot_d = z_tot.detach()
        u_y_d = u_y.detach()
        use_shift_cand = (~div_bad) & (u_y_d < 0.25 * z_tot_d) & (z_tot_d > 0.0)
        if bool(use_shift_cand.any().item()):
            ex_c_d = exact_res["c_ex"] if "c_ex" in exact_res else torch.zeros((b, k_r, qc, d_m), dtype=torch.float64, device=dev)
            ex_c_ok = (has_open_safe & exact_res["c_ok"]) if "c_ok" in exact_res else torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
            z_ex_d = exact_res["z_open"].detach() * scale_open
            has_sum_safe = s_act_safe.any(dim=-1) if w_s > 0 else torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
            if w_s > 0 and w_s_eff is not None and v_eff is not None:
                ws_d = w_s_eff.detach()
                sw_safe_d = torch.where(s_act_safe, sum_w.detach().clamp_min(1.0), torch.ones_like(sum_w))
                vb_s_d = v_eff.detach() / sw_safe_d.unsqueeze(-1)
                s_top_idx = torch.where(s_act_safe, sum_s_c.detach(), torch.full_like(sum_s_c, float("-inf"))).argmax(dim=-1)
                is_s_one = torch.zeros((b, k_r, qc, w_s), dtype=torch.bool, device=dev)
                is_s_one.scatter_(-1, s_top_idx.unsqueeze(-1), has_sum_safe.unsqueeze(-1))
                v_sum_top_d = torch.where(is_s_one.unsqueeze(-1), vb_s_d, torch.zeros_like(vb_s_d)).sum(dim=-2)
                is_s_tie = s_act_safe & (sum_s_c.detach() == sum_max.unsqueeze(-1))
                s_v_ne_top = (vb_s_d != v_sum_top_d.unsqueeze(-2)).any(dim=-1)
                s_tie_same = has_sum_safe & (~(is_s_tie & s_v_ne_top).any(dim=-1))
                s_all_same = has_sum_safe & (~(s_act_safe & s_v_ne_top).any(dim=-1))
                s_all_eq_ex = ex_c_ok & (~(s_act_safe & (vb_s_d != ex_c_d.unsqueeze(-2)).any(dim=-1)).any(dim=-1))
                z_s_top_d = torch.where(is_s_tie, ws_d, torch.zeros_like(ws_d)).sum(dim=-1)
            else:
                vb_s_d = None
                v_sum_top_d = torch.zeros((b, k_r, qc, d_m), dtype=torch.float64, device=dev)
                s_tie_same = torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
                s_all_same = torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
                s_all_eq_ex = ex_c_ok
                z_s_top_d = torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev)

            pick_ex_c = ex_c_ok & ((z_ex_d >= 4.0 * (z_tot_d - z_ex_d)) | (~has_sum_safe) | s_all_eq_ex)
            pick_s_c = (~pick_ex_c) & has_sum_safe & (
                (s_tie_same & (z_s_top_d >= 4.0 * (z_tot_d - z_s_top_d)))
                | ((~has_open_safe) & s_all_same)
            )
            c_mean = num_tot.detach() / z_tot_d.clamp_min(1e-300).unsqueeze(-1)
            c_all = torch.where(pick_ex_c.unsqueeze(-1), ex_c_d, torch.where(pick_s_c.unsqueeze(-1), v_sum_top_d, c_mean))
            c_all = torch.where(use_shift_cand.unsqueeze(-1), c_all, torch.zeros_like(c_all))
            ex_shift_bad = has_open_safe & (
                (~ex_c_ok)
                | (~torch.isfinite(ex_c_d - c_all).all(dim=-1))
                | (~torch.isfinite(z_ex_d.unsqueeze(-1) * (ex_c_d - c_all)).all(dim=-1))
            )
            if w_s > 0 and e_s is not None and v_eff is not None:
                sv_diff_d = sum_v.detach() - sum_w.detach().unsqueeze(-1) * c_all.unsqueeze(-2)
                if fo_term is not None:
                    sv_diff_d = sv_diff_d + fo_term.detach()
                sum_shift_bad = (
                    s_act_safe
                    & (
                        (~torch.isfinite(sv_diff_d).all(dim=-1))
                        | (~torch.isfinite(e_s.detach().unsqueeze(-1) * sv_diff_d).all(dim=-1))
                    )
                ).any(dim=-1)
            else:
                sum_shift_bad = torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
            use_shift = (
                use_shift_cand
                & torch.isfinite(c_all).all(dim=-1)
                & torch.isfinite(u_y_d.unsqueeze(-1) * c_all).all(dim=-1)
                & (~ex_shift_bad)
                & (~sum_shift_bad)
            )
        else:
            use_shift = use_shift_cand
            c_all = torch.zeros((b, k_r, qc, d_m), dtype=torch.float64, device=dev)

    if bool(use_shift.any().item()):
        us_e = use_shift.unsqueeze(-1)
        c_m = torch.where(us_e, c_all, torch.zeros_like(c_all))
        num_c_tot = (-torch.where(use_shift, u_y, torch.zeros_like(u_y))).unsqueeze(-1) * c_m
        ex_u = has_open_safe & use_shift
        if bool(ex_u.any().item()) and "num_open_c" in exact_res:
            ex_ue = ex_u.unsqueeze(-1)
            sc_m = torch.where(ex_u, scale_open, torch.zeros_like(scale_open))
            ex_c_m = torch.where(ex_ue, exact_res["c_ex"], torch.zeros_like(c_m))
            num_c_tot = (
                num_c_tot
                + torch.where(ex_ue, exact_res["num_open_c"], torch.zeros_like(c_m)) * sc_m.unsqueeze(-1)
                + (exact_res["z_open"] * sc_m).unsqueeze(-1) * (ex_c_m - c_m)
            )
        if w_s > 0 and e_s is not None:
            s_u = s_act_safe & use_shift.unsqueeze(-1)
            s_ue = s_u.unsqueeze(-1)
            # Subtract `sum_w * c_m` from `sum_v` FIRST before adding `fo_term` so constant `sum_v - W_p * c == 0` bit-exact!
            sv_c = torch.where(s_ue, sum_v - sum_w.unsqueeze(-1) * c_m.unsqueeze(-2), torch.zeros_like(sum_v))
            if fo_term is not None:
                sv_c = sv_c + torch.where(s_ue, fo_term, torch.zeros_like(fo_term))
            e_su = torch.where(s_u, e_s, torch.zeros_like(e_s))
            num_c_tot = num_c_tot + _canonical_tree_sum(e_su.unsqueeze(-1) * sv_c, s_ue, dim=-2)
        y_shift = c_m + num_c_tot / z_div.unsqueeze(-1)
        y_d = torch.where(us_e, y_shift, y_d)
    if graph_inputs:
        gz = _attach_graph_zero_scalar(torch.float64, dev, *graph_inputs)
        if gz is not None:
            y_d = y_d + gz
    y_out = y_d.to(out_dtype)  # [B, K, qc, d]
    if raise_on_unsafe:
        with torch.no_grad():
            any_bad_out = bool((div_bad | (~torch.isfinite(y_out.detach()).all(dim=-1))).any().item())
        if any_bad_out:
            raise ValueError(
                "Nonfinite or overflow-unsafe score/value/normalization encountered with return_cert=False "
                "(pass return_cert=True to fail-closed with cert_l2=+inf instead of raising)"
            )

    if not need_cert:
        return y_out, None, None

    # Exact FP64 Log-Domain Lean Certificate (`paged_euclidean_error_cert` / `paged_lowRankFirstOrder_retrieval_cert`)
    with torch.no_grad():
        out_fin = (~div_bad) & torch.isfinite(y_out).all(dim=-1) & torch.isfinite(y_d).all(dim=-1)

        # Per-query local `M_v` and `k_norm_max` (0.0 foreign-doc contamination -> fixes A5!)
        vn_sum_max = torch.where(s_act, sum_vn_max, torch.zeros_like(sum_vn_max)).amax(dim=-1) if w_s > 0 else torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev)
        kn_sum_max = torch.where(s_act, sum_kn_max, torch.zeros_like(sum_kn_max)).amax(dim=-1) if w_s > 0 else torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev)
        v_max_loc = torch.maximum(exact_res["v_norm_max"], vn_sum_max)
        k_max_loc = torch.maximum(exact_res["k_norm_max"], kn_sum_max)
        if m_bound is not None:
            m_val_q = torch.full((b, k_r, qc), float(m_bound), dtype=torch.float64, device=dev)
        else:
            m_val_q = v_max_loc * (1.0 + (float(d_m) + 4.0) * _U64)

        if null_l_d is not None:
            log_u = null_l_d.detach().expand(b, k_r, qc)
        else:
            log_u = u_d.detach().log().expand(b, k_r, qc)

        z_open_d = exact_res["z_open"].detach()
        open_pos = has_open_safe & (z_open_d > 0.0) & torch.isfinite(z_open_d)
        log_z_open = sh_open + torch.where(open_pos, z_open_d, torch.ones_like(z_open_d)).log()
        log_z_low = torch.where(
            open_pos,
            torch.maximum(log_u, log_z_open) + torch.log1p(torch.exp(-((log_u - log_z_open).abs()))),
            log_u,
        )

        if w_s > 0:
            s_c_det = sum_s_c.detach()
            d_det = sum_delta.detach()
            w_det = sum_w.detach().clamp_min(1.0)
            log_w_lo = w_det.log() + s_c_det - d_det
            log_sum_lo, has_slo = _canonical_tree_logsumexp(log_w_lo, s_act_safe, dim=-1)
            log_z_low = torch.where(
                has_slo,
                torch.maximum(log_z_low, log_sum_lo) + torch.log1p(torch.exp(-((log_z_low - log_sum_lo).abs()))),
                log_z_low,
            )

        def _exp_upper_no_clip(log_diff: torch.Tensor, active_m: torch.Tensor) -> torch.Tensor:
            """Exponentiate a certified upper bound WITHOUT downward clipping (`> 709 -> +inf`, fixes R2-5(A)!)."""
            too_big = active_m & ((~torch.isfinite(log_diff)) | (log_diff > 709.0))
            safe_ld = torch.where(active_m & (~too_big), log_diff, torch.zeros_like(log_diff))
            return torch.where(too_big, torch.full_like(log_diff, float("inf")), torch.where(active_m, torch.exp(safe_ld), torch.zeros_like(log_diff)))

        cert_real = torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev)
        if w_s > 0:
            s_c_det = sum_s_c.detach()
            d_det = sum_delta.detach().clamp_min(0.0)
            w_det = sum_w.detach().clamp_min(1.0)
            q_n = _safe_l2_norm(q_d.detach(), dim=-1, keepdim=False, upper=True)
            tau_q = tau_d.detach().squeeze(-1)

            if not use_first_order:
                pos_d = s_act_safe & (d_det > 0.0) & (m_val_q.unsqueeze(-1) > 0.0)
                d_s = torch.where(pos_d, d_det, torch.ones_like(d_det))
                small_d = d_s <= 50.0
                l_sinh_sm = torch.sinh(torch.where(small_d, d_s, torch.ones_like(d_s))).clamp_min(_SUB64).log()
                l_sinh_lg = d_s - _LN2 + torch.log1p(-torch.exp(-2.0 * torch.where(small_d, torch.full_like(d_s, 50.0), d_s)).clamp_max(1.0 - 1e-16))
                log_sinh = torch.where(small_d, l_sinh_sm, l_sinh_lg)
                log_term = math.log(2.0) + m_val_q.clamp_min(_SUB64).log().unsqueeze(-1) + w_det.log() + s_c_det + log_sinh
                log_err_num, has_err = _canonical_tree_logsumexp(log_term, pos_d, dim=-1)
                cert_real = _exp_upper_no_clip(log_err_num - log_z_low, has_err)
            else:
                pos_d = s_act_safe & (d_det > 0.0) & (m_val_q.unsqueeze(-1) > 0.0)
                log_cm1 = _log_cosh_m1(torch.where(pos_d, d_det, torch.ones_like(d_det)))
                log_t1 = math.log(2.0) + m_val_q.clamp_min(_SUB64).log().unsqueeze(-1) + w_det.log() + s_c_det + log_cm1
                log_e1, has_e1 = _canonical_tree_logsumexp(log_t1, pos_d, dim=-1)
                e1_val = _exp_upper_no_clip(log_e1 - log_z_low, has_e1)

                e2_val = torch.zeros_like(e1_val)
                if sum_cov_eta is not None:
                    eta_d = sum_cov_eta.detach().clamp_min(0.0)
                    eta_inf = (s_act_safe & (~torch.isfinite(eta_d))).any(dim=-1)
                    tq_n = (tau_q * q_n).unsqueeze(-1)
                    pos_eta = s_act_safe & torch.isfinite(eta_d) & (eta_d > 0.0) & (tq_n > 0.0)
                    log_t2 = s_c_det + tq_n.clamp_min(_SUB64).log() + eta_d.clamp_min(_SUB64).log()
                    log_e2, has_e2 = _canonical_tree_logsumexp(log_t2, pos_eta, dim=-1)
                    e2_val = _exp_upper_no_clip(log_e2 - log_z_low, has_e2)
                    e2_val = torch.where(eta_inf, torch.full_like(e2_val, float("inf")), e2_val)
                cert_real = e1_val + e2_val

        y_d_det = y_d.detach()
        y_out_d = y_out.detach().double()
        cast_err_actual = _safe_l2_norm(y_out_d - y_d_det, dim=-1, keepdim=False, upper=True) * (1.0 + 4.0 * (float(d_m) + 1.0) * _U64)
        u_out = _out_dtype_ulp(out_dtype)
        sub_out = _out_dtype_subnormal(out_dtype)
        sub_floor = torch.where(has_mem & (m_val_q > 0.0), torch.full_like(m_val_q, math.sqrt(float(d_m)) * sub_out), torch.zeros_like(m_val_q))
        dense_cast_err = sub_floor if out_dtype == torch.float64 else (math.sqrt(float(d_m)) * u_out * m_val_q + sub_floor)

        q_n_loc = _safe_l2_norm(q_d.detach(), dim=-1, keepdim=False, upper=True)
        y_n_loc = _safe_l2_norm(y_d_det, dim=-1, keepdim=False, upper=True)
        tau_loc = tau_d.detach().squeeze(-1)
        depth_m = 1.0 + math.log2(max(2, int(m_tot)))
        # Log-domain FP64 evaluation error (immune to `u64 * 1e-312 -> 0` underflow AND `0 * inf -> NaN` -> fixes R5-1!)
        c_eval_log = math.log(64.0 * (float(d_m) + 4.0) * depth_m * _U64)
        vy_sum = m_val_q + y_n_loc
        vy_pos = torch.isfinite(vy_sum) & (vy_sum > 0.0)
        log_vy = torch.where(vy_pos, vy_sum.clamp_min(_SUB64).log(), torch.full_like(vy_sum, -1000.0))
        tqk_pos = (
            torch.isfinite(tau_loc) & torch.isfinite(q_n_loc) & torch.isfinite(k_max_loc)
            & (tau_loc > 0.0) & (q_n_loc > 0.0) & (k_max_loc > 0.0)
        )
        log_tqk = torch.where(
            tqk_pos,
            tau_loc.clamp_min(_SUB64).log() + q_n_loc.clamp_min(_SUB64).log() + k_max_loc.clamp_min(_SUB64).log(),
            torch.full_like(vy_sum, -1000.0),
        )
        log_1ptqk = torch.where(
            tqk_pos,
            torch.logaddexp(torch.zeros_like(log_tqk), log_tqk),
            torch.zeros_like(log_tqk),
        )
        fp64_eval_err = _exp_upper_no_clip(c_eval_log + log_vy + log_1ptqk, vy_pos)
        if use_first_order and w_s > 0:
            fo_extra = 16.0 * (float(d_m) + 4.0) * _U64 * (m_val_q + y_n_loc) + torch.where(m_val_q > 0.0, torch.full_like(m_val_q, 4.0 * float(d_m) * _SUB64), torch.zeros_like(m_val_q))
            fp64_eval_err = fp64_eval_err + torch.where(has_sum, fo_extra, torch.zeros_like(fo_extra))
            # Propagated log-domain contraction underflow & relative FP64 error through B, A, tau, e_s & Z_low (fixes R4-1!)
            r_fo = max(1, int(sum_fo_r_dim if sum_fo_vec is not None else (sum_cov_b.size(-1) if sum_cov_b is not None else 1)))
            b_fr = sum_fo_b_frob if sum_fo_b_frob is not None else (
                _safe_l2_norm(sum_cov_b.detach().flatten(-2), dim=-1, keepdim=False) if sum_cov_b is not None else torch.ones_like(sum_w)
            )
            a_fr = sum_fo_a_frob if sum_fo_a_frob is not None else (
                _safe_l2_norm(sum_cov_a.detach().flatten(-2), dim=-1, keepdim=False) if sum_cov_a is not None else torch.ones_like(sum_w)
            )
            has_a_fo = bool(sum_fo_has_a or (sum_cov_a is not None))
            fo_nz = s_act_safe & (b_fr > 0.0) & (a_fr > 0.0) & (q_n_loc.unsqueeze(-1) > 0.0) & (tau_loc.unsqueeze(-1) > 0.0)
            log_tau_q = tau_loc.clamp_min(_SUB64).log().unsqueeze(-1)
            log_q_u = q_n_loc.clamp_min(_SUB64).log().unsqueeze(-1)
            log_b_fr = b_fr.clamp_min(_SUB64).log()
            log_a_fr = a_fr.clamp_min(_SUB64).log()
            s_c_det_fo = sum_s_c.detach()

            log_sub_a = math.log(4.0 * math.sqrt(float(d_m)) * float(r_fo + 2) * _SUB64) + log_tau_q + s_c_det_fo
            l_sa, h_sa = _canonical_tree_logsumexp(log_sub_a, fo_nz, dim=-1)
            fo_err_tot = _exp_upper_no_clip(l_sa - log_z_low, h_sa)
            if has_a_fo:
                log_sub_b = math.log(4.0 * math.sqrt(float(r_fo)) * float(d_m + 1) * _SUB64) + log_b_fr + log_tau_q + s_c_det_fo
                l_sb, h_sb = _canonical_tree_logsumexp(log_sub_b, fo_nz, dim=-1)
                fo_err_tot = fo_err_tot + _exp_upper_no_clip(l_sb - log_z_low, h_sb)
            log_rel_c = math.log(16.0 * float(d_m + r_fo + 4) * _U64) + log_b_fr + log_a_fr + log_q_u + log_tau_q + s_c_det_fo
            l_rc, h_rc = _canonical_tree_logsumexp(log_rel_c, fo_nz, dim=-1)
            fo_err_tot = fo_err_tot + _exp_upper_no_clip(l_rc - log_z_low, h_rc)
            log_es_fo = math.log(4.0 * _SUB64) + log_tau_q + log_b_fr + log_a_fr + log_q_u + shift_y_safe.unsqueeze(-1)
            l_es, h_es = _canonical_tree_logsumexp(log_es_fo, fo_nz, dim=-1)
            fo_err_tot = fo_err_tot + _exp_upper_no_clip(l_es - log_z_low, h_es)
            fp64_eval_err = fp64_eval_err + fo_err_tot

        # Accumulated weighted-value & shifted-weight underflow enclosure (fixes R4-2!)
        n_exact_q = exact_res["vis_cnt"]
        n_sum_nodes_q = s_act_safe.to(torch.float64).sum(dim=-1) if w_s > 0 else torch.zeros_like(n_exact_q)
        n_sum_recs_q = torch.where(s_act_safe, sum_w.detach(), torch.zeros_like(sum_w)).sum(dim=-1) if w_s > 0 else torch.zeros_like(n_exact_q)
        n_terms_q = n_exact_q + n_sum_nodes_q
        n_rec_q = n_exact_q + n_sum_recs_q
        has_pos_v = has_mem & (m_val_q > 0.0) & (n_rec_q > 0.0)
        log_wval_sub1 = math.log(4.0 * math.sqrt(float(d_m)) * _SUB64) + n_terms_q.clamp_min(1.0).log() + shift_y_safe
        log_wval_sub2 = math.log(8.0 * _SUB64) + n_rec_q.clamp_min(1.0).log() + m_val_q.clamp_min(_SUB64).log() + shift_y_safe
        wval_sub_err = _exp_upper_no_clip(log_wval_sub1 - log_z_low, has_pos_v) + _exp_upper_no_clip(log_wval_sub2 - log_z_low, has_pos_v)
        fp64_eval_err = fp64_eval_err + wval_sub_err

        # Hard coarse fail-closed certificate envelope (`[1e-20, 1e20]`, `tau <= 1e4` -> else `cert = +inf`, NEVER NaN -> R5-1 & #110!)
        def _in_mag_env(t: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
            return torch.isfinite(t) & ((t == 0.0) | ((t >= lo) & (t <= hi)))

        u_in_env = (
            torch.isfinite(null_l_d.detach()) & (null_l_d.detach().abs() <= 46.0)
            if null_l_d is not None
            else (torch.isfinite(u_d.detach()) & (u_d.detach() >= 1e-20) & (u_d.detach() <= 1e20))
        )
        in_coarse_env = (
            _in_mag_env(tau_loc, 1e-20, 1e4)
            & u_in_env
            & _in_mag_env(q_n_loc, 1e-20, 1e20)
            & _in_mag_env(k_max_loc, 1e-20, 1e20)
            & _in_mag_env(m_val_q, 1e-20, 1e20)
        )
        cert_safe = cert_real * (1.0 + 64.0 * _U64) + cast_err_actual + dense_cast_err + fp64_eval_err
        cert_ok = out_fin & in_coarse_env & torch.isfinite(cert_safe)
        cert_safe = torch.where(cert_ok, cert_safe, torch.full_like(cert_safe, float("inf")))
        cert_real_out = torch.where(cert_ok & torch.isfinite(cert_real), cert_real, torch.full_like(cert_real, float("inf")))

    return y_out, cert_safe, cert_real_out


class _ChunkedSharedGradFn(torch.autograd.Function):
    """Unified `O(1)`-buffer, zero-`slice_backward` chunked autograd wrapper for ALL 3 engines (fixes B10 & B11!).

    - Forward runs `plan["eval_chunk"](q0, q1, ...)` under `no_grad`, concatenating outputs and optional certs.
    - Backward allocates **EXACTLY ONE** zero gradient buffer per shared full-memory tensor (NOT `N / q_chunk`!),
      recomputes each chunk ONLY on compact gathered local tensors (`O(qc * W_local * d)`), runs
      `torch.autograd.grad` on those compact tensors, writes `grad_q[:, q0:q1].copy_(g_q)` directly
      (ZERO `slice_backward`!), and scatter-adds compact gradients directly into the single shared buffers!
    """

    @staticmethod
    def forward(ctx, plan: dict[str, Any], q: torch.Tensor, *shared_and_params: torch.Tensor):
        q_ranges: list[tuple[int, int]] = plan["q_ranges"]
        eval_chunk = plan["eval_chunk"]
        need_cert: bool = plan["need_cert"]

        y_parts: list[torch.Tensor] = []
        cs_parts: list[torch.Tensor] = []
        cr_parts: list[torch.Tensor] = []
        ops_acc: dict[str, int] = plan["ops_acc"]

        with torch.no_grad():
            for q0, q1 in q_ranges:
                y_c, cs_c, cr_c = eval_chunk(q0, q1, q[:, q0:q1], shared_and_params, need_cert, ops_acc)
                y_parts.append(y_c)
                if need_cert and cs_c is not None and cr_c is not None:
                    cs_parts.append(cs_c)
                    cr_parts.append(cr_c)

        y_out = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=1)
        if need_cert:
            plan["cert_safe"] = cs_parts[0] if len(cs_parts) == 1 else torch.cat(cs_parts, dim=2)
            plan["cert_real"] = cr_parts[0] if len(cr_parts) == 1 else torch.cat(cr_parts, dim=2)

        ctx.plan = plan
        ctx.saved_vers = [_safe_tensor_version(t) for t in (q, *shared_and_params)]
        ctx.save_for_backward(q, *shared_and_params)
        return y_out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        plan = ctx.plan
        saved = ctx.saved_tensors
        for t, sv in zip(saved, ctx.saved_vers):
            cur_v = _safe_tensor_version(t)
            if sv is not None and cur_v is not None and cur_v != sv:
                raise RuntimeError("Tensor saved for sub-quadratic semantic backward was mutated in-place after forward")
        q = saved[0]
        shared_and_params = saved[1:]
        q_ranges: list[tuple[int, int]] = plan["q_ranges"]
        compact_bwd_chunk = plan["compact_bwd_chunk"]

        needs = ctx.needs_input_grad[1:]  # skip `plan`
        need_q = needs[0]
        need_sp = needs[1:]

        # Allocate AT MOST ONE shared zero gradient buffer per input across ALL chunks (`O(1)` count!)
        grad_q = torch.zeros_like(q) if need_q else None
        grad_sp = [torch.zeros_like(t) if nd else None for t, nd in zip(shared_and_params, need_sp)]
        prepare_bwd = plan.get("prepare_bwd")
        if prepare_bwd is not None:
            prepare_bwd(need_sp)

        with torch.enable_grad():
            for q0, q1 in q_ranges:
                q_c = q[:, q0:q1].detach().requires_grad_(need_q)
                g_y_c = grad_out[:, q0:q1]
                compact_bwd_chunk(
                    q0, q1, q_c, g_y_c, shared_and_params, need_q, need_sp, grad_q, grad_sp
                )

        return (None, grad_q, *grad_sp)


def _compute_hard_q_chunk(
    q_len: int,
    q_chunk_size: int | None,
    b: int,
    k_r: int,
    d_m: int,
    cand_width: int,
    open_tok_width: int,
    *,
    pair_width: int = 0,
    use_first_order: bool = False,
    low_rank: int | None = None,
) -> int:
    """Enforce hard <= 16 MiB working-memory ceiling INCLUDING `d^2`/`d*r` moment tensors (fixes B11, R2-11, R6-4!)."""
    if q_len <= 0:
        return 1
    # 2x headroom guarantees every working tensor AND intermediate stays strictly <= _WORK_MEM_BUDGET (16 MiB).
    # Covariance contractions tile `(b_sub, k_sub, w_step)` internally `<= _WORK_MEM_BUDGET // 4` (4 MiB), so
    # `cand_width` scales `O(d_m)` (summary vectors), while a single `(1, 1, qc, 1, d_m, r_m)` cov tile caps `qc`!
    budget = _WORK_MEM_BUDGET // 2
    cap_cand = budget // max(1, b * k_r * max(1, cand_width) * max(1, d_m))
    cap_open = budget // max(1, b * k_r * max(1, open_tok_width) * max(1, d_m))
    if use_first_order:
        r_m = d_m if (low_rank is None or int(low_rank) >= d_m) else int(low_rank)
        cap_cov_q = (_WORK_MEM_BUDGET // 4) // max(1, d_m * max(1, r_m))
    else:
        cap_cov_q = q_len
    cap_pair = (_PAIR_INDEX_BUDGET // max(1, b * k_r * pair_width)) if pair_width > 0 else q_len
    hard_cap = max(1, min(q_len, cap_cand, cap_open, cap_cov_q, cap_pair, 256))
    if q_chunk_size is None:
        return hard_cap
    req = int(q_chunk_size)
    if req <= 0:
        raise ValueError(f"q_chunk_size must be >= 1 or None, got {req}")
    return max(1, min(req, hard_cap))


def _scatter_blk_grads(
    grad_buf: torch.Tensor | None,   # [B, K, P, p_sz, d]
    g_loc: torch.Tensor | None,      # [B, K, qc, W_open, p_sz, d]
    leaf_ids: torch.Tensor,          # [B, K, qc, W_open] int64
    leaf_act: torch.Tensor,          # [B, K, qc, W_open] bool
) -> None:
    if grad_buf is None or g_loc is None:
        return
    b_i, k_i, q_i, w_i = torch.nonzero(leaf_act, as_tuple=True)
    if b_i.numel() == 0:
        return
    p_i = leaf_ids[b_i, k_i, q_i, w_i]
    grad_buf.index_put_((b_i, k_i, p_i), g_loc[b_i, k_i, q_i, w_i], accumulate=True)


def _scatter_node_grads(
    grad_buf: torch.Tensor | None,   # [B, K, N_n, ...]
    g_loc: torch.Tensor | None,      # [B, K, qc, W_sum, ...]
    node_ids: torch.Tensor,          # [B, K, qc, W_sum] int64
    node_act: torch.Tensor,          # [B, K, qc, W_sum] bool
) -> None:
    if grad_buf is None or g_loc is None:
        return
    b_i, k_i, q_i, w_i = torch.nonzero(node_act, as_tuple=True)
    if b_i.numel() == 0:
        return
    n_i = node_ids[b_i, k_i, q_i, w_i]
    grad_buf.index_put_((b_i, k_i, n_i), g_loc[b_i, k_i, q_i, w_i], accumulate=True)


def _gather_bk_nodes(t: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Gather `t: [B, K, N_n, *tail]` at `ids: [B, K, qc, W]` -> `[B, K, qc, W, *tail]`."""
    b, k_r, qc, w = ids.shape
    tail = t.shape[3:]
    flat_ids = ids.reshape(b, k_r, qc * w)
    for _ in tail:
        flat_ids = flat_ids.unsqueeze(-1)
    flat_ids = flat_ids.expand(b, k_r, qc * w, *tail)
    return t.gather(2, flat_ids).reshape(b, k_r, qc, w, *tail)


def _gather_b_meta(t: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Gather `t: [B, N_n, *tail]` at `ids: [B, K, qc, W]` -> `[B, K, qc, W, *tail]`."""
    b, k_r, qc, w = ids.shape
    tail = t.shape[2:]
    t_exp = t.unsqueeze(1).expand(b, k_r, t.size(1), *tail)
    return _gather_bk_nodes(t_exp, ids)


def _eval_seg_block_budgeted(
    q_d: torch.Tensor,              # [B, K, qc, d]
    tau_d: torch.Tensor,            # [1, K, 1, 1]
    blk: PageRecordBlock,
    s_ids: torch.Tensor,            # [B, K, qc, W_open] int64 (already sorted ascending!)
    s_act: torch.Tensor,            # [B, K, qc, W_open] bool
    q_doc: torch.Tensor,
    q_ev: torch.Tensor,
    q_pos: torch.Tensor,
    causal_rail_mode: str,
    *,
    seg_name: str,
    compact_out: list[dict[str, Any]] | None = None,
    need_k: bool = False,
    need_v: bool = False,
    k_src: torch.Tensor | None = None,
    v_src: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Evaluate opened pages in `blk` with strict `<= 16 MiB` power-of-2 working-tensor slicing (fixes R2-11 & R2-12!).

    Returns `(exact_res, active_record_evals, padded_record_evals)`.
    Power-of-2 width slicing preserves exact canonical binary-tree reduction order (R2-7(C))!
    """
    b, k_r, qc, d_m = q_d.shape
    w_tot = s_ids.size(-1)
    p_sz = blk.page_size
    k_t = blk.k_blk if k_src is None else k_src
    v_t = blk.v_blk if v_src is None else v_src
    active_evals = int(s_act.sum().item()) * p_sz
    padded_evals = b * k_r * qc * w_tot * p_sz

    # Strict <= 16 MiB working-tensor ceiling (`_WORK_MEM_BUDGET // 2` per gather tensor)
    per_w = max(1, b * k_r * qc * p_sz * d_m)
    max_w_raw = max(1, (_WORK_MEM_BUDGET // 2) // per_w)
    # Round down to fixed power of 2 (independent of `w_tot`!) so slicing preserves exact canonical order (R2-7(C))!
    w_step = 1 << max(0, int(math.log2(max_w_raw)))

    res_acc: dict[str, torch.Tensor] | None = None
    for w0 in range(0, w_tot, w_step):
        w1 = min(w_tot, w0 + w_step)
        ids_sl = s_ids[..., w0:w1]
        act_sl = s_act[..., w0:w1]
        if compact_out is not None:
            k_loc = _gather_bk_nodes(k_t.detach(), ids_sl).requires_grad_(need_k)
            v_loc = _gather_bk_nodes(v_t.detach(), ids_sl).requires_grad_(need_v)
            compact_out.append({
                "seg": seg_name, "k_loc": k_loc, "v_loc": v_loc, "ids": ids_sl, "act": act_sl,
            })
        else:
            k_loc = _gather_bk_nodes(k_t, ids_sl)
            v_loc = _gather_bk_nodes(v_t, ids_sl)
        doc_loc = _gather_b_meta(blk.doc_blk, ids_sl)
        ev_loc = _gather_b_meta(blk.ev_blk, ids_sl)
        pos_loc = _gather_b_meta(blk.pos_blk, ids_sl)
        isr_loc = _gather_b_meta(blk.is_rail_blk, ids_sl)
        val_loc = _gather_b_meta(blk.val_blk, ids_sl)
        part = _eval_block_leaves_exact(
            q_d, tau_d, k_loc, v_loc, doc_loc, ev_loc, pos_loc, isr_loc, val_loc,
            act_sl, q_doc, q_ev, q_pos, causal_rail_mode,
        )
        res_acc = part if res_acc is None else _merge_two_exact_parts(res_acc, part)
    assert res_acc is not None
    return res_acc, active_evals, padded_evals


def _split_and_eval_unified_leaves(
    q_d: torch.Tensor,              # [B, K, qc, d]
    tau_d: torch.Tensor,            # [1, K, 1, 1]
    leaf_ids: torch.Tensor,         # [B, K, qc, W_open] int64 (in [0 .. n_fine_p + n_rail_p - 1])
    leaf_act: torch.Tensor,         # [B, K, qc, W_open] bool
    fine_blk: PageRecordBlock | None,
    rail_blk: PageRecordBlock | None,
    n_fine_p: int,
    q_doc: torch.Tensor,
    q_ev: torch.Tensor,
    q_pos: torch.Tensor,
    causal_rail_mode: str,
    *,
    compact_out: list[dict[str, Any]] | None = None,
    need_fk: bool = False,
    need_fv: bool = False,
    need_rk: bool = False,
    need_rv: bool = False,
    fk_src: torch.Tensor | None = None,
    fv_src: torch.Tensor | None = None,
    rk_src: torch.Tensor | None = None,
    rv_src: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Evaluate unified fine + rail opened leaf pages canonically (B4(B)) within <= 16 MiB cap (R2-11!)."""
    b, k_r, qc, d_m = q_d.shape
    dev = q_d.device
    empty_res = {
        "shift": torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev),
        "z_open": torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev),
        "num_open": torch.zeros((b, k_r, qc, d_m), dtype=torch.float64, device=dev),
        "has_vis": torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev),
        "v_norm_max": torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev),
        "k_norm_max": torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev),
        "score_nonfin": torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev),
        "vis_cnt": torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev),
    }
    if leaf_ids.size(-1) == 0 or not bool(leaf_act.any().item()):
        return empty_res, 0, 0

    parts: list[dict[str, torch.Tensor]] = []
    act_evals_tot = 0
    pad_evals_tot = 0

    for seg_is_fine, blk, offset, n_fk, n_fv, ks, vs in (
        (True, fine_blk, 0, need_fk, need_fv, fk_src, fv_src),
        (False, rail_blk, n_fine_p, need_rk, need_rv, rk_src, rv_src),
    ):
        if blk is None or blk.n_pages == 0:
            continue
        seg_mask = leaf_act & (leaf_ids < n_fine_p if seg_is_fine else leaf_ids >= n_fine_p)
        if not bool(seg_mask.any().item()):
            continue
        seg_ids = torch.where(seg_mask, leaf_ids - offset, torch.zeros_like(leaf_ids))
        s_ids, s_act = _sort_active_ids_canonical(seg_ids, seg_mask)
        max_w = int(s_act.sum(dim=-1).max().item())
        s_ids = s_ids[..., :max_w]
        s_act = s_act[..., :max_w]
        part, a_ev, p_ev = _eval_seg_block_budgeted(
            q_d, tau_d, blk, s_ids, s_act, q_doc, q_ev, q_pos, causal_rail_mode,
            seg_name="fine" if seg_is_fine else "rail",
            compact_out=compact_out, need_k=n_fk, need_v=n_fv,
            k_src=ks, v_src=vs,
        )
        act_evals_tot += a_ev
        pad_evals_tot += p_ev
        parts.append(part)

    if not parts:
        return empty_res, 0, 0
    if len(parts) == 1:
        return parts[0], act_evals_tot, pad_evals_tot
    return _merge_two_exact_parts(parts[0], parts[1]), act_evals_tot, pad_evals_tot


# ---------------- 6. Engine 1: Differentiable 1-Level Causal Paged Training (O(N^{3/2})) ----------------

def _detect_schedule_violation_rows(
    doc_i: torch.Tensor,
    ev_i: torch.Tensor,
    val_b: torch.Tensor,
    n_fine: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(rail_bad, fine_bad)` `[B]` bool masks for contiguous-doc / monotone-event violations (Adv D)."""
    b, m = doc_i.shape
    rail_bad = torch.zeros((b,), dtype=torch.bool, device=doc_i.device)
    fine_bad = torch.zeros((b,), dtype=torch.bool, device=doc_i.device)
    if b == 0 or m <= 1:
        return rail_bad, fine_bad

    def _scan_seg(s0: int, s1: int, target: torch.Tensor) -> None:
        if s1 - s0 <= 1:
            return
        for bi in range(b):
            idx = torch.nonzero(val_b[bi, s0:s1], as_tuple=False).squeeze(-1)
            if idx.numel() <= 1:
                continue
            ds = doc_i[bi, s0:s1][idx].tolist()
            es = ev_i[bi, s0:s1][idx].tolist()
            seen: set[int] = {ds[0]}
            prev_d, prev_e = ds[0], es[0]
            for d_v, e_v in zip(ds[1:], es[1:]):
                if d_v == prev_d:
                    if e_v < prev_e:
                        target[bi] = True
                        break
                else:
                    if d_v in seen:
                        target[bi] = True
                        break
                    seen.add(d_v)
                prev_d, prev_e = d_v, e_v

    if n_fine > 1:
        _scan_seg(0, n_fine, fine_bad)
    if m - n_fine > 1:
        _scan_seg(n_fine, m, rail_bad)
    return rail_bad, fine_bad


def _make_offs_tensor(shards: tuple[torch.Tensor, ...] | None, device: torch.device) -> torch.Tensor | None:
    if shards is None or len(shards) <= 1:
        return None
    offs = [0]
    for sh in shards:
        offs.append(offs[-1] + int(sh.size(2)))
    return torch.tensor(offs, dtype=torch.int64, device=device)


def retrieve_paged_train_1level(
    q: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    tau: torch.Tensor | float,
    u: torch.Tensor | float,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    n_fine: int = 0,
    q_doc: torch.Tensor | None = None,
    q_ev: torch.Tensor | None = None,
    q_rail_pos: torch.Tensor | None = None,
    causal_rail_mode: str = "le",
    null_logit: torch.Tensor | float | None = None,
    page_size: int | None = None,
    tile_size: int | None = None,
    k_open: int = 4,
    use_first_order: bool = False,
    low_rank: int | None = None,
    m_bound: float | None = None,
    q_chunk_size: int | None = None,
    pages: CausalPageTable | None = None,
    return_cert: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Engine 1: Differentiable 1-Level Causal Paged Training (`O(N^{3/2})` at `page_size = isqrt(N)`, `tile_size=None`).

    Default `causal_rail_mode="le"` guarantees strict autoregressive causality (`j <= t` + `Permits`).
    Uses `_ChunkedSharedGradFn` for `O(1)` shared gradient buffers, zero `slice_backward`, hard <= 16 MiB cap
    (including sharded covariance storage/gradients), immutable sealed cache validation & post-forward
    metadata snapshots, canonical opened-leaf reductions, and zero-slack Lean certificates.
    """
    # Canonicalize ALL scalar routing parameters at entry to immutable Python values (fixes R4-7!)
    k_open_i = int(k_open)
    n_fine_arg = int(n_fine)
    page_size_i = None if page_size is None else int(page_size)
    tile_size_i = None if tile_size is None else int(tile_size)
    use_fo_b = bool(use_first_order)
    low_rank_i = None if low_rank is None else int(low_rank)
    q_chunk_i = None if q_chunk_size is None else int(q_chunk_size)
    return_cert_b = bool(return_cert)
    causal_mode_s = str(causal_rail_mode)
    if k_open_i < 0:
        raise ValueError(f"k_open must be >= 0, got {k_open_i}")

    info = _validate_and_resolve(
        q, k_mem, v_mem, tau, u, doc_id, event_id, valid,
        n_fine=n_fine_arg, q_doc=q_doc, q_ev=q_ev, q_rail_pos=q_rail_pos,
        causal_rail_mode=causal_mode_s, null_logit=null_logit,
        m_bound=m_bound, check_m_bound=return_cert_b,
    )
    b, q_len, k_r, d_m = info["b"], info["q_len"], info["k_r"], info["d_m"]
    m_tot, n_fine_i = info["m_tot"], info["n_fine"]
    dev = q.device
    tau_t, u_t, null_t = info["tau_t"], info["u_t"], info["null_t"]

    # Validate prebuilt pages even on early exit so stale/mutated/detached caches are ALWAYS rejected (B5, R3-5, R4-4, R4-5!)
    built_fresh = pages is None
    if pages is not None:
        _verify_page_table_binding(
            pages, k_mem, v_mem, info["doc_id"], info["event_id"], info["mem_valid"],
            n_fine=n_fine_i, use_first_order=use_fo_b, low_rank=low_rank_i,
        )

    g_inps = (q, k_mem, v_mem, tau_t, null_t if null_t is not None else u_t)
    if b == 0 or q_len == 0 or k_r == 0 or d_m == 0 or m_tot == 0 or not info["has_any_valid"]:
        y_z = _make_graph_zero((b, q_len, k_r, d_m), q.dtype, dev, *g_inps)
        if not return_cert_b:
            return y_z
        z_c = torch.zeros((b, k_r, q_len), dtype=torch.float64, device=dev)
        cache_svd = 0 if pages is None else int(pages.svd_calls)
        return y_z, {
            "cert_l2": z_c, "cert_l2_exact_real": z_c,
            "mean_cert_l2": 0.0, "max_cert_l2": 0.0, "n_pages": 0, "mode": "paged_1level",
            "executed_ops": {
                "max_opened_width": 0, "exact_record_evals": 0, "active_exact_record_evals": 0,
                "padded_exact_record_evals": 0, "summary_node_evals": 0,
                "boundary_opened_pages": 0, "mandatory_local_opened_blocks": 0,
                "qk_passes": 0, "qk_passes_forward": 0, "qk_passes_bwd_recompute": 0,
                "qk_passes_scope": "exact_record_evaluator",
                "svd_calls": 0, "svd_calls_executed": 0, "cache_build_svd_calls": cache_svd,
                "fallback_queries": 0, "rail_fallback_queries": 0,
                "schedule_violation_queries": 0,
                "rail_schedule_violation_queries": 0, "fine_schedule_violation_queries": 0,
                "executed_exact_macs_active": 0, "executed_exact_macs_padded": 0,
                "executed_exact_macs_est": 0,
            },
        }

    with _autocast_disabled(dev):
        if pages is None:
            pages = build_causal_pages_diff(
                k_mem, v_mem, info["doc_id"], info["event_id"], info["mem_valid"],
                n_fine=n_fine_i, page_size=page_size_i, tile_size=tile_size_i,
                use_first_order=use_fo_b, low_rank=low_rank_i,
            )

        # Private immutable metadata snapshots so post-forward mutations of `pages.*` CANNOT affect backward (fixes R3-5 & R4-4!)
        fine_blk_snap = _clone_record_block_meta(pages.fine_block)
        rail_blk_snap = _clone_record_block_meta(pages.rail_block)
        p_has_valid = pages.has_valid.detach().clone()
        p_doc_uniform = pages.doc_uniform.detach().clone()
        p_doc_min = pages.doc_min.detach().clone()
        p_doc_max = pages.doc_max.detach().clone()
        p_ev_min = pages.ev_min.detach().clone()
        p_ev_max = pages.ev_max.detach().clone()
        p_sp_min = pages.struct_pos_min.detach().clone()
        p_sp_max = pages.struct_pos_max.detach().clone()
        p_is_fine = pages.is_fine_page.detach().clone()
        p_k_lo = pages.k_lo.detach().clone()
        p_k_hi = pages.k_hi.detach().clone()
        p_r_ball = pages.r_ball.detach().clone()
        p_vn = pages.v_norm_max.detach().clone()
        p_kn = pages.k_norm_max.detach().clone()
        p_cov_eta = None if pages.cov_eta is None else pages.cov_eta.detach().clone()
        n_fine_p = int(pages.n_fine_pages)
        n_p = int(pages.n_pages)
        rail_sv_rows, fine_sv_rows = _detect_schedule_violation_rows(pages._snap_doc, pages._snap_ev, pages._snap_valid, n_fine_i)
        sched_bad_rows = rail_sv_rows | fine_sv_rows

        max_p_sz = max(int(pages.fine_page_size) if n_fine_p > 0 else 1, int(pages.rail_page_size) if pages.n_rail_pages > 0 else 1)
        qc_eff = _compute_hard_q_chunk(
            q_len, q_chunk_i, b, k_r, d_m,
            cand_width=n_p, open_tok_width=min(n_p, k_open_i + 2) * max_p_sz, pair_width=n_p,
            use_first_order=use_fo_b, low_rank=low_rank_i,
        )
        q_ranges = [(q0, min(q_len, q0 + qc_eff)) for q0 in range(0, q_len, qc_eff)]

        def _route_chunk(q0: int, q1: int, q_c_d: torch.Tensor, tau_d: torch.Tensor, kbar_src: torch.Tensor):
            qd_c = info["q_doc"][:, q0:q1]
            qe_c = info["q_ev"][:, q0:q1]
            qp_c = info["q_rail_pos"][:, q0:q1]
            qc = q1 - q0

            # Use structural endpoints so future invalidation never changes routing (fixes R2-7(B) & R3-7(A)!)
            full_vis, part_vis = _classify_nodes(
                p_has_valid, p_doc_uniform, p_doc_min, p_doc_max,
                p_ev_min, p_ev_max, p_sp_min, p_sp_max,
                p_is_fine, qd_c, qe_c, qp_c, causal_mode_s,
            )
            full_bk = full_vis.unsqueeze(1).expand(b, k_r, qc, n_p)
            part_bk = part_vis.unsqueeze(1).expand(b, k_r, qc, n_p)

            # Detached routing scores for top-k_open selection among `full_vis` pages (budgeted <= 4 MiB -> R3-11!)
            with torch.no_grad():
                n_bnd = int(part_vis.sum().item())
                part_rail_cnt = (part_vis & (~p_is_fine.unsqueeze(1))).sum(dim=-1)
                part_fine_cnt = (part_vis & p_is_fine.unsqueeze(1)).sum(dim=-1)
                n_rfb_q = int((part_rail_cnt > 2).sum().item())
                n_fb_q = int(((part_rail_cnt > 2) | (part_fine_cnt > 2)).sum().item())
                n_sv_q = int(sched_bad_rows.sum().item()) * qc
                n_rsv_q = int(rail_sv_rows.sum().item()) * qc
                n_fsv_q = int(fine_sv_rows.sum().item()) * qc

                p_grid = torch.arange(n_p, dtype=torch.int64, device=dev).view(1, 1, 1, n_p).expand(b, k_r, qc, n_p)
                ko_eff = min(k_open_i, n_p)
                if ko_eff > 0 and bool(full_bk.any().item()):
                    kb_det = kbar_src.detach()
                    p_step = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * qc * d_m))
                    if p_step >= n_p:
                        kb_e = kb_det.unsqueeze(2).expand(b, k_r, qc, n_p, d_m)
                        klo_e = p_k_lo.unsqueeze(2).expand(b, k_r, qc, n_p, d_m)
                        khi_e = p_k_hi.unsqueeze(2).expand(b, k_r, qc, n_p, d_m)
                        rb_e = p_r_ball.unsqueeze(2).expand(b, k_r, qc, n_p)
                        kn_e = p_kn.unsqueeze(2).expand(b, k_r, qc, n_p)
                        _, s_hi, _, _ = _score_nodes_box_ball(q_c_d.detach(), tau_d.detach(), kb_e, klo_e, khi_e, rb_e, kn_e, full_bk)
                    else:
                        shi_parts = []
                        for p0 in range(0, n_p, p_step):
                            p1 = min(n_p, p0 + p_step)
                            ps = p1 - p0
                            kb_e = kb_det[:, :, p0:p1].unsqueeze(2).expand(b, k_r, qc, ps, d_m)
                            klo_e = p_k_lo[:, :, p0:p1].unsqueeze(2).expand(b, k_r, qc, ps, d_m)
                            khi_e = p_k_hi[:, :, p0:p1].unsqueeze(2).expand(b, k_r, qc, ps, d_m)
                            rb_e = p_r_ball[:, :, p0:p1].unsqueeze(2).expand(b, k_r, qc, ps)
                            kn_e = p_kn[:, :, p0:p1].unsqueeze(2).expand(b, k_r, qc, ps)
                            _, s_hi_sl, _, _ = _score_nodes_box_ball(
                                q_c_d.detach(), tau_d.detach(), kb_e, klo_e, khi_e, rb_e, kn_e, full_bk[..., p0:p1],
                            )
                            shi_parts.append(s_hi_sl)
                        s_hi = torch.cat(shi_parts, dim=-1)
                    open_full = _deterministic_topk_mask(s_hi, p_grid, full_bk, ko_eff)
                else:
                    open_full = torch.zeros_like(full_bk)

                open_mask = part_bk | open_full
                sum_mask = full_bk & (~open_full)

                # Compact sorted active opened-page IDs & summarized-page IDs (canonical order -> B4(B)!)
                open_ids, open_act = _sort_active_ids_canonical(p_grid, open_mask)
                w_open = int(open_act.sum(dim=-1).max().item()) if bool(open_act.any().item()) else 0
                open_ids = open_ids[..., :w_open]
                open_act = open_act[..., :w_open]

                sum_ids, sum_act = _sort_active_ids_canonical(p_grid, sum_mask)
                w_sum = int(sum_act.sum(dim=-1).max().item()) if bool(sum_act.any().item()) else 0
                sum_ids = sum_ids[..., :w_sum]
                sum_act = sum_act[..., :w_sum]

            return qd_c, qe_c, qp_c, open_ids, open_act, sum_ids, sum_act, n_bnd, n_fb_q, n_rfb_q, n_sv_q, n_rsv_q, n_fsv_q

        # Pack shared tensors into a deterministic tuple for `_ChunkedSharedGradFn` (cov unpacked as <= 4 MiB shards -> R4-9, R6-4, R6-5(A)!)
        t_list: list[torch.Tensor] = [tau_t, null_t if null_t is not None else u_t, pages.w, pages.k_bar, pages.v_sum]
        idx_map: dict[str, int] = {"tau": 0, "unull": 1, "w": 2, "kbar": 3, "vsum": 4}
        cov_b_span: tuple[int, int] = (0, 0)
        cov_a_span: tuple[int, int] = (0, 0)
        cov_b_grid = pages.cov_b_grid
        cov_b_stats = None
        cov_a_stats = None
        cov_b_offs_t: torch.Tensor | None = None
        cov_a_offs_t: torch.Tensor | None = None
        if use_fo_b and pages.cov_b_shards is not None:
            st = len(t_list); t_list.extend(pages.cov_b_shards)
            cov_b_span = (st, len(pages.cov_b_shards))
            cov_b_stats = _precompute_cov_shard_stats(
                pages.cov_b_shards, return_cert_b, node_grid=cov_b_grid, b_tot=b, k_tot=k_r,
            )
            cov_b_offs_t = (
                torch.tensor(cov_b_grid[5], dtype=torch.int64, device=dev)
                if (cov_b_grid is not None and cov_b_grid[0] > 1)
                else _make_offs_tensor(pages.cov_b_shards, dev)
            )
            if pages.cov_a_shards is not None:
                st_a = len(t_list); t_list.extend(pages.cov_a_shards)
                cov_a_span = (st_a, len(pages.cov_a_shards))
                cov_a_stats = _precompute_cov_shard_stats(
                    pages.cov_a_shards, return_cert_b, node_grid=cov_b_grid, b_tot=b, k_tot=k_r,
                )
                cov_a_offs_t = cov_b_offs_t
        need_cov_bwd = [False, False]

        def _prepare_bwd_1l(need_sp: tuple[bool, ...]) -> None:
            need_cov_bwd[0] = cov_b_span[1] > 0 and any(need_sp[cov_b_span[0]:cov_b_span[0] + cov_b_span[1]])
            need_cov_bwd[1] = cov_a_span[1] > 0 and any(need_sp[cov_a_span[0]:cov_a_span[0] + cov_a_span[1]])
        if pages.fine_block is not None:
            idx_map["fk"] = len(t_list); t_list.append(pages.fine_block.k_blk)
            idx_map["fv"] = len(t_list); t_list.append(pages.fine_block.v_blk)
        if pages.rail_block is not None:
            idx_map["rk"] = len(t_list); t_list.append(pages.rail_block.k_blk)
            idx_map["rv"] = len(t_list); t_list.append(pages.rail_block.v_blk)

        has_null = null_t is not None
        needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, *t_list))
        qk_diff_bwd = (
            q.requires_grad or tau_t.requires_grad or pages.k_bar.requires_grad
            or (pages.fine_block is not None and pages.fine_block.k_blk.requires_grad)
            or (pages.rail_block is not None and pages.rail_block.k_blk.requires_grad)
        )
        qk_bwd_passes = (2 if qk_diff_bwd else 1) if needs_grad else 0
        exec_svd = int(pages.svd_calls) if built_fresh else 0
        ops_acc = {
            "max_opened_width": 0, "exact_record_evals": 0, "active_exact_record_evals": 0,
            "padded_exact_record_evals": 0, "summary_node_evals": 0,
            "boundary_opened_pages": 0, "mandatory_local_opened_blocks": 0,
            "qk_passes": 1, "qk_passes_forward": 1, "qk_passes_bwd_recompute": qk_bwd_passes,
            "qk_passes_scope": "exact_record_evaluator",
            "svd_calls": exec_svd, "svd_calls_executed": exec_svd,
            "cache_build_svd_calls": int(pages.svd_calls),
            "fallback_queries": 0, "rail_fallback_queries": 0,
            "schedule_violation_queries": 0,
            "rail_schedule_violation_queries": 0, "fine_schedule_violation_queries": 0,
            "executed_exact_macs_active": 0, "executed_exact_macs_padded": 0,
            "executed_exact_macs_est": 0,
        }

        def _eval_chunk(q0: int, q1: int, q_c: torch.Tensor, sp: tuple[torch.Tensor, ...], need_c: bool, ops: dict[str, int]):
            q_c_d = q_c.double().permute(0, 2, 1, 3)  # [B, K, qc, d]
            tau_d = sp[0].double().view(1, k_r, 1, 1)
            unull_d = sp[1].double().view(1, k_r, 1)
            u_d_c = torch.ones_like(unull_d) if has_null else unull_d
            nl_d_c = unull_d if has_null else None

            qd_c, qe_c, qp_c, open_ids, open_act, sum_ids, sum_act, n_bnd, n_fb_q, n_rfb_q, n_sv_q, n_rsv_q, n_fsv_q = _route_chunk(q0, q1, q_c_d, tau_d, sp[3])
            exact_res, act_evals, pad_evals = _split_and_eval_unified_leaves(
                q_c_d, tau_d, open_ids, open_act, fine_blk_snap, rail_blk_snap,
                n_fine_p, qd_c, qe_c, qp_c, causal_mode_s,
                fk_src=sp[idx_map["fk"]] if "fk" in idx_map else None,
                fv_src=sp[idx_map["fv"]] if "fv" in idx_map else None,
                rk_src=sp[idx_map["rk"]] if "rk" in idx_map else None,
                rv_src=sp[idx_map["rv"]] if "rv" in idx_map else None,
            )
            w_s = sum_ids.size(-1)
            ops["max_opened_width"] = max(ops["max_opened_width"], int(open_ids.size(-1)))
            ops["exact_record_evals"] += act_evals
            ops["active_exact_record_evals"] += act_evals
            ops["padded_exact_record_evals"] += pad_evals
            ops["summary_node_evals"] += int(sum_act.sum().item()) if w_s > 0 else 0
            ops["boundary_opened_pages"] += n_bnd
            ops["fallback_queries"] += n_fb_q
            ops["rail_fallback_queries"] += n_rfb_q
            ops["schedule_violation_queries"] += n_sv_q
            ops["rail_schedule_violation_queries"] += n_rsv_q
            ops["fine_schedule_violation_queries"] += n_fsv_q
            ops["executed_exact_macs_active"] += 2 * act_evals * d_m
            ops["executed_exact_macs_padded"] += 2 * pad_evals * d_m
            ops["executed_exact_macs_est"] += 2 * pad_evals * d_m  # 1 QK + 1 AV pass in forward (R4-10(B)!)

            qc = q1 - q0
            sum_fo_vec: torch.Tensor | None = None
            sum_fo_bf: torch.Tensor | None = None
            sum_fo_af: torch.Tensor | None = None
            sum_valid: torch.Tensor | None = None
            fo_r_dim = 1
            fo_has_a = False
            if w_s > 0:
                sw = _gather_bk_nodes(sp[2], sum_ids)
                skb = _gather_bk_nodes(sp[3], sum_ids)
                svs = _gather_bk_nodes(sp[4], sum_ids)
                sklo = _gather_bk_nodes(p_k_lo, sum_ids)
                skhi = _gather_bk_nodes(p_k_hi, sum_ids)
                srb = _gather_bk_nodes(p_r_ball, sum_ids)
                svn = _gather_bk_nodes(p_vn, sum_ids)
                skn = _gather_bk_nodes(p_kn, sum_ids)
                s_c, _, s_delta, s_nf = _score_nodes_box_ball(q_c_d, tau_d, skb, sklo, skhi, srb, skn, sum_act)
                if use_fo_b and cov_b_span[1] > 0:
                    cb_sh = _ContiguousShardView(sp, cov_b_span[0], cov_b_span[1])
                    ca_sh = _ContiguousShardView(sp, cov_a_span[0], cov_a_span[1]) if cov_a_span[1] > 0 else None
                    fo_r_dim = int(cb_sh[0].size(-1))
                    fo_has_a = ca_sh is not None
                    q_fo = q_c_d.unsqueeze(-2).expand(b, k_r, qc, w_s, d_m)
                    sum_fo_vec, fo_inv, sum_fo_bf, sum_fo_af = _contract_node_cov_budgeted(
                        q_fo, tau_d, cb_sh, ca_sh, sum_ids, sum_act & (~s_nf), bwd_mode=False,
                        need_frob=need_c, cb_stats=cov_b_stats, ca_stats=cov_a_stats,
                        node_grid=cov_b_grid, cb_offs_t=cov_b_offs_t, ca_offs_t=cov_a_offs_t,
                    )
                    sum_valid = ~fo_inv
                seta = _gather_bk_nodes(p_cov_eta, sum_ids) if p_cov_eta is not None else None
            else:
                z0 = torch.zeros((b, k_r, qc, 0), dtype=torch.float64, device=dev)
                z0d = torch.zeros((b, k_r, qc, 0, d_m), dtype=torch.float64, device=dev)
                sw = s_c = s_delta = svn = skn = z0
                svs = z0d
                s_nf = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                seta = None

            y_bkqd, cs_c, cr_c = _assemble_log_domain_output_and_cert(
                q_c_d, tau_d, u_d_c, nl_d_c, exact_res,
                sum_act, sw, s_c, s_delta, svs, svn, skn, s_nf, None, None, seta,
                use_first_order=use_fo_b, out_dtype=q.dtype,
                m_bound=info["m_bound"], m_tot=m_tot, need_cert=need_c,
                sum_fo_vec=sum_fo_vec, sum_valid=sum_valid,
                sum_fo_b_frob=sum_fo_bf, sum_fo_a_frob=sum_fo_af,
                sum_fo_r_dim=fo_r_dim, sum_fo_has_a=fo_has_a,
                raise_on_unsafe=(not return_cert_b),
            )
            return y_bkqd.permute(0, 2, 1, 3), cs_c, cr_c

        def _compact_bwd_chunk(
            q0: int, q1: int, q_c: torch.Tensor, g_y_c: torch.Tensor,
            sp: tuple[torch.Tensor, ...], need_q: bool, need_sp: tuple[bool, ...],
            grad_q: torch.Tensor | None, grad_sp: list[torch.Tensor | None],
        ):
            qc = q1 - q0
            q_c_d = q_c.double().permute(0, 2, 1, 3)
            tau_c = sp[0].detach().requires_grad_(need_sp[0])
            unull_c = sp[1].detach().requires_grad_(need_sp[1])
            tau_d = tau_c.double().view(1, k_r, 1, 1)
            unull_d = unull_c.double().view(1, k_r, 1)
            u_d_c = torch.ones_like(unull_d) if has_null else unull_d
            nl_d_c = unull_d if has_null else None

            qd_c, qe_c, qp_c, open_ids, open_act, sum_ids, sum_act, _, _, _, _, _, _ = _route_chunk(q0, q1, q_c_d, tau_d, sp[3])
            leaf_compacts: list[dict[str, Any]] = []
            exact_res, _, _ = _split_and_eval_unified_leaves(
                q_c_d, tau_d, open_ids, open_act, fine_blk_snap, rail_blk_snap,
                n_fine_p, qd_c, qe_c, qp_c, causal_mode_s,
                compact_out=leaf_compacts,
                need_fk=need_sp[idx_map["fk"]] if "fk" in idx_map else False,
                need_fv=need_sp[idx_map["fv"]] if "fv" in idx_map else False,
                need_rk=need_sp[idx_map["rk"]] if "rk" in idx_map else False,
                need_rv=need_sp[idx_map["rv"]] if "rv" in idx_map else False,
                fk_src=sp[idx_map["fk"]] if "fk" in idx_map else None,
                fv_src=sp[idx_map["fv"]] if "fv" in idx_map else None,
                rk_src=sp[idx_map["rk"]] if "rk" in idx_map else None,
                rv_src=sp[idx_map["rv"]] if "rv" in idx_map else None,
            )

            req_inps: list[torch.Tensor] = []
            req_tags: list[tuple[str, Any]] = []
            if need_q:
                req_inps.append(q_c); req_tags.append(("q", None))
            if need_sp[0]:
                req_inps.append(tau_c); req_tags.append(("param", 0))
            if need_sp[1]:
                req_inps.append(unull_c); req_tags.append(("param", 1))

            w_s = sum_ids.size(-1)
            sum_fo_vec: torch.Tensor | None = None
            sum_valid: torch.Tensor | None = None
            if w_s > 0:
                sw = _gather_bk_nodes(sp[2].detach(), sum_ids).requires_grad_(need_sp[2])
                skb = _gather_bk_nodes(sp[3].detach(), sum_ids).requires_grad_(need_sp[3])
                svs = _gather_bk_nodes(sp[4].detach(), sum_ids).requires_grad_(need_sp[4])
                for tag_i, loc_t in ((2, sw), (3, skb), (4, svs)):
                    if need_sp[tag_i]:
                        req_inps.append(loc_t); req_tags.append(("node", (tag_i, sum_ids, sum_act)))
                sklo = _gather_bk_nodes(p_k_lo, sum_ids)
                skhi = _gather_bk_nodes(p_k_hi, sum_ids)
                srb = _gather_bk_nodes(p_r_ball, sum_ids)
                svn = _gather_bk_nodes(p_vn, sum_ids)
                skn = _gather_bk_nodes(p_kn, sum_ids)
                s_c, _, s_delta, s_nf = _score_nodes_box_ball(q_c_d, tau_d, skb, sklo, skhi, srb, skn, sum_act)
                if use_fo_b and cov_b_span[1] > 0:
                    s_act_fo = sum_act & (~s_nf)
                    q_fo = _CanonicalBroadcast1DFn.apply(q_c_d, s_act_fo) if (torch.is_grad_enabled() and q_c_d.requires_grad) else q_c_d.unsqueeze(-2).expand(b, k_r, qc, w_s, d_m)
                    cb_sh = _ContiguousShardView(sp, cov_b_span[0], cov_b_span[1])
                    ca_sh = _ContiguousShardView(sp, cov_a_span[0], cov_a_span[1]) if cov_a_span[1] > 0 else None
                    sum_fo_vec, fo_inv, _, _ = _contract_node_cov_budgeted(
                        q_fo, tau_d, cb_sh, ca_sh, sum_ids, s_act_fo,
                        bwd_mode=True, need_cb=need_cov_bwd[0], need_ca=need_cov_bwd[1],
                        need_frob=False, cb_stats=cov_b_stats, ca_stats=cov_a_stats,
                        cb_sp_span=cov_b_span, ca_sp_span=cov_a_span, node_grid=cov_b_grid,
                        cb_offs_t=cov_b_offs_t, ca_offs_t=cov_a_offs_t,
                        req_inps=req_inps, req_tags=req_tags, tag_kind="node_sh",
                    )
                    sum_valid = ~fo_inv
                seta = _gather_bk_nodes(p_cov_eta, sum_ids) if p_cov_eta is not None else None
            else:
                z0 = torch.zeros((b, k_r, qc, 0), dtype=torch.float64, device=dev)
                z0d = torch.zeros((b, k_r, qc, 0, d_m), dtype=torch.float64, device=dev)
                sw = s_c = s_delta = svn = skn = z0
                svs = z0d
                s_nf = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                seta = None

            y_bkqd, _, _ = _assemble_log_domain_output_and_cert(
                q_c_d, tau_d, u_d_c, nl_d_c, exact_res,
                sum_act, sw, s_c, s_delta, svs, svn, skn, s_nf, None, None, seta,
                use_first_order=use_fo_b, out_dtype=q.dtype,
                m_bound=info["m_bound"], m_tot=m_tot, need_cert=False,
                sum_fo_vec=sum_fo_vec, sum_valid=sum_valid,
            )
            y_c = y_bkqd.permute(0, 2, 1, 3)

            for lc in leaf_compacts:
                k_idx = idx_map["fk"] if lc["seg"] == "fine" else idx_map["rk"]
                v_idx = idx_map["fv"] if lc["seg"] == "fine" else idx_map["rv"]
                if need_sp[k_idx]:
                    req_inps.append(lc["k_loc"]); req_tags.append(("leaf", (k_idx, lc["ids"], lc["act"])))
                if need_sp[v_idx]:
                    req_inps.append(lc["v_loc"]); req_tags.append(("leaf", (v_idx, lc["ids"], lc["act"])))

            if not req_inps or not y_c.requires_grad:
                return
            grads = torch.autograd.grad(y_c, req_inps, g_y_c, allow_unused=True)
            with torch.no_grad():
                for g_t, (kind, meta_t) in zip(grads, req_tags):
                    if g_t is None:
                        continue
                    if kind == "q" and grad_q is not None:
                        grad_q[:, q0:q1].copy_(g_t)
                    elif kind == "param" and grad_sp[meta_t] is not None:
                        grad_sp[meta_t].add_(g_t)
                    elif kind == "node":
                        sp_i, n_ids, n_act = meta_t
                        _scatter_node_grads(grad_sp[sp_i], g_t, n_ids, n_act)
                    elif kind == "node_sh":
                        sp_st, sp_ln, n_grid, n_ids, n_act, o_t, bt, kt, b_rel, k_rel = meta_t
                        _scatter_sharded_node_grads(
                            grad_sp, sp_st, sp_ln, n_grid, g_t, n_ids, n_act,
                            offs_t=o_t, bt=bt, kt=kt, b_rel=b_rel, k_rel=k_rel,
                        )
                    elif kind == "leaf":
                        sp_i, l_ids, l_act = meta_t
                        _scatter_blk_grads(grad_sp[sp_i], g_t, l_ids, l_act)

        plan: dict[str, Any] = {
            "q_ranges": q_ranges, "eval_chunk": _eval_chunk, "compact_bwd_chunk": _compact_bwd_chunk,
            "prepare_bwd": _prepare_bwd_1l,
            "need_cert": return_cert_b, "ops_acc": ops_acc, "cert_safe": None, "cert_real": None,
        }
        if needs_grad:
            y_out = _ChunkedSharedGradFn.apply(plan, q, *t_list)
        else:
            y_parts, cs_parts, cr_parts = [], [], []
            with torch.no_grad():
                for q0, q1 in q_ranges:
                    y_c, cs_c, cr_c = _eval_chunk(q0, q1, q[:, q0:q1], tuple(t_list), return_cert_b, ops_acc)
                    y_parts.append(y_c)
                    if return_cert_b and cs_c is not None and cr_c is not None:
                        cs_parts.append(cs_c); cr_parts.append(cr_c)
            y_out = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=1)
            if return_cert_b:
                plan["cert_safe"] = cs_parts[0] if len(cs_parts) == 1 else torch.cat(cs_parts, dim=2)
                plan["cert_real"] = cr_parts[0] if len(cr_parts) == 1 else torch.cat(cr_parts, dim=2)

    if not return_cert_b:
        return y_out
    cs = plan["cert_safe"]
    cr = plan["cert_real"]
    return y_out, {
        "cert_l2": cs,
        "cert_l2_exact_real": cr,
        "mean_cert_l2": float(cs.mean().item()) if cs.numel() > 0 else 0.0,
        "max_cert_l2": float(cs.max().item()) if cs.numel() > 0 else 0.0,
        "n_pages": n_p,
        "page_size": int(pages.rail_page_size),
        "fine_page_size": int(pages.fine_page_size),
        "n_fine_pages": n_fine_p,
        "mode": "paged_1level",
        "executed_ops": ops_acc,
    }


# ---------------- 7. Engine 2: Differentiable Hierarchical B-ary Tree Training (O(N log N)) ----------------

def _run_tree_routing_and_eval(
    q: torch.Tensor,
    tree: CausalSummaryTree,
    tau_t: torch.Tensor,
    u_t: torch.Tensor,
    null_t: torch.Tensor | None,
    q_doc: torch.Tensor,
    q_ev: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    causal_rail_mode: str,
    k_beam: int,
    k_open: int,
    use_first_order: bool,
    low_rank: int | None,
    m_bound: float | None,
    m_tot: int,
    q_chunk_size: int | None,
    return_cert: bool,
    built_fresh: bool = True,
    extra_graph_inps: tuple[Any, ...] = (),
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Shared `O(N log N)` top-down tree beam engine used by BOTH Engine 2 AND Engine 3's fine 2D quadtree!"""
    b, q_len, k_r, d_m = q.shape
    dev = q.device
    # Use verified immutable canonical structure fields (fixes R4-4 & R4-7!)
    bf = int(tree._orig_branch_factor if tree._orig_branch_factor > 0 else tree.branch_factor)
    depth = int(tree._orig_depth if tree._orig_depth >= 0 else tree.depth)
    pages = tree._orig_pages_ref if tree._orig_pages_ref is not None else tree.pages
    has_null = null_t is not None
    n_fine_p = int(pages.n_fine_pages)
    k_beam_i = int(k_beam)
    k_open_i = int(k_open)
    use_fo_b = bool(use_first_order)
    low_rank_i = None if low_rank is None else int(low_rank)
    return_cert_b = bool(return_cert)
    causal_mode_s = str(causal_rail_mode)
    rail_sv_rows, fine_sv_rows = _detect_schedule_violation_rows(pages._snap_doc, pages._snap_ev, pages._snap_valid, int(pages.n_fine))
    sched_bad_rows = rail_sv_rows | fine_sv_rows

    # Private immutable metadata snapshots so post-forward mutations of `tree.*` CANNOT affect backward (fixes R3-5!)
    fine_blk_snap = _clone_record_block_meta(pages.fine_block)
    rail_blk_snap = _clone_record_block_meta(pages.rail_block)
    lv_snaps: list[dict[str, Any]] = []
    for lv in tree.levels:
        lv_snaps.append({
            "n_nodes": int(lv.n_nodes),
            "has_valid": lv.has_valid.detach().clone(),
            "doc_uniform": lv.doc_uniform.detach().clone(),
            "doc_min": lv.doc_min.detach().clone(),
            "doc_max": lv.doc_max.detach().clone(),
            "ev_min": lv.ev_min.detach().clone(),
            "ev_max": lv.ev_max.detach().clone(),
            "struct_pos_min": lv.struct_pos_min.detach().clone(),
            "struct_pos_max": lv.struct_pos_max.detach().clone(),
            "is_fine_node": lv.is_fine_node.detach().clone(),
            "has_fine_node": lv.has_fine_node.detach().clone(),
            "child_start": lv.child_start.detach().clone(),
            "child_count": lv.child_count.detach().clone(),
            "k_lo": lv.k_lo.detach().clone(),
            "k_hi": lv.k_hi.detach().clone(),
            "r_ball": lv.r_ball.detach().clone(),
            "v_norm_max": lv.v_norm_max.detach().clone(),
            "k_norm_max": lv.k_norm_max.detach().clone(),
            "cov_eta": None if lv.cov_eta is None else lv.cov_eta.detach().clone(),
        })

    max_cand = bf * (k_beam_i + 2)
    max_p_sz = max(int(pages.fine_page_size) if n_fine_p > 0 else 1, int(pages.rail_page_size) if pages.n_rail_pages > 0 else 1)
    qc_eff = _compute_hard_q_chunk(
        q_len, q_chunk_size, b, k_r, d_m,
        cand_width=max(max_cand * max(1, depth + 1), 1),
        open_tok_width=max(1, k_open_i + 2) * max_p_sz,
        use_first_order=use_fo_b, low_rank=low_rank_i,
    )
    q_ranges = [(q0, min(q_len, q0 + qc_eff)) for q0 in range(0, q_len, qc_eff)]

    # Pack shared tensors across all tree levels + leaf record blocks (cov unpacked as <= 4 MiB shards -> R4-9, R6-4, R6-5(A)!)
    t_list: list[torch.Tensor] = [tau_t, null_t if null_t is not None else u_t]
    lvl_idx: list[dict[str, Any]] = []
    for lv in tree.levels:
        m: dict[str, Any] = {"need_cb": False, "need_ca": False}
        m["w"] = len(t_list); t_list.append(lv.w)
        m["kbar"] = len(t_list); t_list.append(lv.k_bar)
        m["vsum"] = len(t_list); t_list.append(lv.v_sum)
        if use_fo_b and lv.cov_b_shards is not None:
            st = len(t_list); t_list.extend(lv.cov_b_shards)
            m["cov_b_span"] = (st, len(lv.cov_b_shards))
            m["cov_grid"] = lv.cov_b_grid
            m["cov_b_stats"] = _precompute_cov_shard_stats(
                lv.cov_b_shards, return_cert_b, node_grid=lv.cov_b_grid, b_tot=b, k_tot=k_r,
            )
            m["cov_b_offs_t"] = (
                torch.tensor(lv.cov_b_grid[5], dtype=torch.int64, device=dev)
                if (lv.cov_b_grid is not None and lv.cov_b_grid[0] > 1)
                else _make_offs_tensor(lv.cov_b_shards, dev)
            )
            if lv.cov_a_shards is not None:
                st_a = len(t_list); t_list.extend(lv.cov_a_shards)
                m["cov_a_span"] = (st_a, len(lv.cov_a_shards))
                m["cov_a_stats"] = _precompute_cov_shard_stats(
                    lv.cov_a_shards, return_cert_b, node_grid=lv.cov_b_grid, b_tot=b, k_tot=k_r,
                )
                m["cov_a_offs_t"] = m["cov_b_offs_t"]
        lvl_idx.append(m)

    def _prepare_bwd_tree(need_sp: tuple[bool, ...]) -> None:
        for lm in lvl_idx:
            if "cov_b_span" in lm:
                st, ln = lm["cov_b_span"]
                lm["need_cb"] = ln > 0 and any(need_sp[st:st + ln])
            if "cov_a_span" in lm:
                st_a, ln_a = lm["cov_a_span"]
                lm["need_ca"] = ln_a > 0 and any(need_sp[st_a:st_a + ln_a])
    blk_idx: dict[str, int] = {}
    if pages.fine_block is not None:
        blk_idx["fk"] = len(t_list); t_list.append(pages.fine_block.k_blk)
        blk_idx["fv"] = len(t_list); t_list.append(pages.fine_block.v_blk)
    if pages.rail_block is not None:
        blk_idx["rk"] = len(t_list); t_list.append(pages.rail_block.k_blk)
        blk_idx["rv"] = len(t_list); t_list.append(pages.rail_block.v_blk)

    def _route_tree_chunk(q0: int, q1: int, q_c_d: torch.Tensor, tau_d: torch.Tensor, sp: tuple[torch.Tensor, ...]):
        qd_c = q_doc[:, q0:q1]
        qe_c = q_ev[:, q0:q1]
        qp_c = q_pos[:, q0:q1]
        qc = q1 - q0

        sum_per_level: list[tuple[torch.Tensor, torch.Tensor]] = []  # (ids, act) per level l in 0..depth
        open_ids = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
        open_act = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
        n_bnd_leaf = 0
        n_fb_leaf = 0
        n_rfb_leaf = 0
        n_sv_leaf = int(sched_bad_rows.sum().item()) * qc
        n_rsv_leaf = int(rail_sv_rows.sum().item()) * qc
        n_fsv_leaf = int(fine_sv_rows.sum().item()) * qc
        with torch.no_grad():
            root_n = lv_snaps[depth]["n_nodes"]
            cand_ids = torch.arange(root_n, dtype=torch.int64, device=dev).view(1, 1, 1, root_n).expand(b, k_r, qc, root_n)
            cand_act = torch.ones_like(cand_ids, dtype=torch.bool)

            for l_idx in range(depth, -1, -1):
                lvs = lv_snaps[l_idx]
                lm = lvl_idx[l_idx]
                w_c = cand_ids.size(-1)
                if w_c == 0 or not bool(cand_act.any().item()):
                    z_id = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                    z_ac = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                    sum_per_level.append((z_id, z_ac))
                    cand_ids, cand_act = z_id, z_ac
                    continue

                # Gather private snapshotted metadata at candidate nodes `[B, K, qc, W_c]`
                hv = _gather_b_meta(lvs["has_valid"], cand_ids) & cand_act
                du = _gather_b_meta(lvs["doc_uniform"], cand_ids)
                dmin = _gather_b_meta(lvs["doc_min"], cand_ids)
                dmax = _gather_b_meta(lvs["doc_max"], cand_ids)
                emin = _gather_b_meta(lvs["ev_min"], cand_ids)
                emax = _gather_b_meta(lvs["ev_max"], cand_ids)
                pmin = _gather_b_meta(lvs["struct_pos_min"], cand_ids)
                pmax = _gather_b_meta(lvs["struct_pos_max"], cand_ids)
                isf = _gather_b_meta(lvs["is_fine_node"], cand_ids)
                hasf = _gather_b_meta(lvs["has_fine_node"], cand_ids)

                qd_e = qd_c.view(b, 1, qc, 1)
                qe_e = qe_c.view(b, 1, qc, 1)
                qp_e = qp_c.view(b, 1, qc, 1)

                doc_may = hv & (dmin <= qd_e) & (qd_e <= dmax)
                doc_all = hv & du & (dmin == qd_e)
                ev_may = emin <= qe_e
                ev_all = emax <= qe_e
                if causal_mode_s == "permits":
                    pos_may = torch.ones_like(hv)
                    pos_all = torch.ones_like(hv)
                elif causal_mode_s == "le":
                    pos_may = hasf | (pmin <= qp_e)
                    pos_all = isf | (pmax <= qp_e)
                else:
                    pos_may = hasf | (pmin < qp_e)
                    pos_all = isf | (pmax < qp_e)

                full_c = doc_all & ev_all & pos_all
                part_c = doc_may & ev_may & pos_may & (~full_c)
                if l_idx == 0:
                    part_leaf = part_c[:, 0]
                    isf_leaf = isf[:, 0]
                    n_bnd_leaf = int(part_leaf.sum().item())
                    part_rail_cnt = (part_leaf & (~isf_leaf)).sum(dim=-1)
                    part_fine_cnt = (part_leaf & isf_leaf).sum(dim=-1)
                    n_rfb_leaf = int((part_rail_cnt > 2).sum().item())
                    n_fb_leaf = int(((part_rail_cnt > 2) | (part_fine_cnt > 2)).sum().item())

                k_exp = k_open_i if l_idx == 0 else k_beam_i
                if k_exp > 0 and bool(full_c.any().item()):
                    kk = min(k_exp, w_c)
                    kb_src = sp[lm["kbar"]].detach()
                    per_c = max(1, b * k_r * qc * d_m)
                    c_step = max(1, (_WORK_MEM_BUDGET // 4) // per_c)
                    if c_step >= w_c:
                        kb_c = _gather_bk_nodes(kb_src, cand_ids)
                        klo_c = _gather_bk_nodes(lvs["k_lo"], cand_ids)
                        khi_c = _gather_bk_nodes(lvs["k_hi"], cand_ids)
                        rb_c = _gather_bk_nodes(lvs["r_ball"], cand_ids)
                        kn_c = _gather_bk_nodes(lvs["k_norm_max"], cand_ids)
                        _, s_hi, _, _ = _score_nodes_box_ball(q_c_d.detach(), tau_d.detach(), kb_c, klo_c, khi_c, rb_c, kn_c, full_c)
                    else:
                        shi_parts = []
                        for c0 in range(0, w_c, c_step):
                            c1 = min(w_c, c0 + c_step)
                            ci_sl = cand_ids[..., c0:c1]
                            fc_sl = full_c[..., c0:c1]
                            kb_c = _gather_bk_nodes(kb_src, ci_sl)
                            klo_c = _gather_bk_nodes(lvs["k_lo"], ci_sl)
                            khi_c = _gather_bk_nodes(lvs["k_hi"], ci_sl)
                            rb_c = _gather_bk_nodes(lvs["r_ball"], ci_sl)
                            kn_c = _gather_bk_nodes(lvs["k_norm_max"], ci_sl)
                            _, s_hi_sl, _, _ = _score_nodes_box_ball(q_c_d.detach(), tau_d.detach(), kb_c, klo_c, khi_c, rb_c, kn_c, fc_sl)
                            shi_parts.append(s_hi_sl)
                        s_hi = torch.cat(shi_parts, dim=-1)
                    exp_full = _deterministic_topk_mask(s_hi, cand_ids, full_c, kk)
                else:
                    exp_full = torch.zeros_like(full_c)

                sum_c = full_c & (~exp_full)
                exp_c = part_c | exp_full

                # Canonical sorted summarized IDs at this level
                s_ids, s_act = _sort_active_ids_canonical(cand_ids, sum_c)
                ws = int(s_act.sum(dim=-1).max().item()) if bool(s_act.any().item()) else 0
                sum_per_level.append((s_ids[..., :ws], s_act[..., :ws]))

                # Canonical sorted expanded IDs
                e_ids, e_act = _sort_active_ids_canonical(cand_ids, exp_c)
                we = int(e_act.sum(dim=-1).max().item()) if bool(e_act.any().item()) else 0
                e_ids = e_ids[..., :we]
                e_act = e_act[..., :we]

                if l_idx > 0:
                    if we == 0:
                        cand_ids = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                        cand_act = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                    else:
                        c_start = lvs["child_start"][e_ids]
                        c_cnt = lvs["child_count"][e_ids]
                        offs = torch.arange(bf, dtype=torch.int64, device=dev).view(1, 1, 1, 1, bf)
                        next_ids = (c_start.unsqueeze(-1) + offs).reshape(b, k_r, qc, we * bf)
                        next_act = (e_act.unsqueeze(-1) & (offs < c_cnt.unsqueeze(-1))).reshape(b, k_r, qc, we * bf)
                        next_ids = torch.where(next_act, next_ids, torch.zeros_like(next_ids))
                        cand_ids, cand_act = next_ids, next_act
                else:
                    open_ids, open_act = e_ids, e_act

        sum_per_level.reverse()  # Now indexed by `l_idx = 0 .. depth`!
        return qd_c, qe_c, qp_c, open_ids, open_act, sum_per_level, n_bnd_leaf, n_fb_leaf, n_rfb_leaf, n_sv_leaf, n_rsv_leaf, n_fsv_leaf

    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, *t_list))
    qk_diff_bwd = (
        q.requires_grad or tau_t.requires_grad
        or any(lv.k_bar.requires_grad for lv in tree.levels)
        or (pages.fine_block is not None and pages.fine_block.k_blk.requires_grad)
        or (pages.rail_block is not None and pages.rail_block.k_blk.requires_grad)
    )
    qk_bwd_passes = (2 if qk_diff_bwd else 1) if needs_grad else 0
    exec_svd = int(tree.svd_calls) if built_fresh else 0
    ops_acc = {
        "max_opened_width": 0, "exact_record_evals": 0, "active_exact_record_evals": 0,
        "padded_exact_record_evals": 0, "summary_node_evals": 0,
        "boundary_opened_pages": 0, "mandatory_local_opened_blocks": 0,
        "qk_passes": 1, "qk_passes_forward": 1, "qk_passes_bwd_recompute": qk_bwd_passes,
        "qk_passes_scope": "exact_record_evaluator",
        "svd_calls": exec_svd, "svd_calls_executed": exec_svd,
        "cache_build_svd_calls": int(tree.svd_calls),
        "fallback_queries": 0, "rail_fallback_queries": 0,
        "schedule_violation_queries": 0,
        "rail_schedule_violation_queries": 0, "fine_schedule_violation_queries": 0,
        "executed_exact_macs_active": 0, "executed_exact_macs_padded": 0,
        "executed_exact_macs_est": 0,
    }

    def _eval_or_bwd_tree_subchunk(
        q0_abs: int,
        q_c_sub: torch.Tensor,
        tau_c: torch.Tensor,
        unull_c: torch.Tensor,
        qd_s: torch.Tensor,
        qe_s: torch.Tensor,
        qp_s: torch.Tensor,
        open_ids_s: torch.Tensor,
        open_act_s: torch.Tensor,
        sum_lv_s: list[tuple[torch.Tensor, torch.Tensor]],
        sp: tuple[torch.Tensor, ...],
        need_c: bool,
        ops: dict[str, int] | None,
        *,
        bwd_mode: bool,
        g_y_sub: torch.Tensor | None = None,
        need_q: bool = False,
        need_sp: tuple[bool, ...] = (),
        grad_q: torch.Tensor | None = None,
        grad_sp: list[torch.Tensor | None] | None = None,
    ):
        qc_s = q_c_sub.size(1)
        q_c_d = q_c_sub.double().permute(0, 2, 1, 3)
        tau_d = tau_c.double().view(1, k_r, 1, 1)
        unull_d = unull_c.double().view(1, k_r, 1)
        u_d_c = torch.ones_like(unull_d) if has_null else unull_d
        nl_d_c = unull_d if has_null else None

        leaf_compacts: list[dict[str, Any]] = []
        exact_res, act_evals, pad_evals = _split_and_eval_unified_leaves(
            q_c_d, tau_d, open_ids_s, open_act_s, fine_blk_snap, rail_blk_snap,
            n_fine_p, qd_s, qe_s, qp_s, causal_mode_s,
            compact_out=leaf_compacts if bwd_mode else None,
            need_fk=(need_sp[blk_idx["fk"]] if (bwd_mode and "fk" in blk_idx) else False),
            need_fv=(need_sp[blk_idx["fv"]] if (bwd_mode and "fv" in blk_idx) else False),
            need_rk=(need_sp[blk_idx["rk"]] if (bwd_mode and "rk" in blk_idx) else False),
            need_rv=(need_sp[blk_idx["rv"]] if (bwd_mode and "rv" in blk_idx) else False),
            fk_src=sp[blk_idx["fk"]] if "fk" in blk_idx else None,
            fv_src=sp[blk_idx["fv"]] if "fv" in blk_idx else None,
            rk_src=sp[blk_idx["rk"]] if "rk" in blk_idx else None,
            rv_src=sp[blk_idx["rv"]] if "rv" in blk_idx else None,
        )
        if ops is not None:
            ops["max_opened_width"] = max(ops["max_opened_width"], int(open_ids_s.size(-1)))
            ops["exact_record_evals"] += act_evals
            ops["active_exact_record_evals"] += act_evals
            ops["padded_exact_record_evals"] += pad_evals
            ops["executed_exact_macs_active"] += 2 * act_evals * d_m
            ops["executed_exact_macs_padded"] += 2 * pad_evals * d_m
            ops["executed_exact_macs_est"] += 2 * pad_evals * d_m

        req_inps: list[torch.Tensor] = []
        req_tags: list[tuple[str, Any]] = []
        if bwd_mode:
            if need_q:
                req_inps.append(q_c_sub); req_tags.append(("q", None))
            if need_sp[0]:
                req_inps.append(tau_c); req_tags.append(("param", 0))
            if need_sp[1]:
                req_inps.append(unull_c); req_tags.append(("param", 1))
            for lc in leaf_compacts:
                k_i = blk_idx["fk"] if lc["seg"] == "fine" else blk_idx["rk"]
                v_i = blk_idx["fv"] if lc["seg"] == "fine" else blk_idx["rv"]
                if need_sp[k_i]:
                    req_inps.append(lc["k_loc"]); req_tags.append(("leaf", (k_i, lc["ids"], lc["act"])))
                if need_sp[v_i]:
                    req_inps.append(lc["v_loc"]); req_tags.append(("leaf", (v_i, lc["ids"], lc["act"])))

        # Gather ONLY O(d) tensors per level, compact ONCE, score ONCE, and contract cov <= 4 MiB (fixes R3-7(B) & R3-11!)
        sa_l, sw_l, skb_l, sv_l, sklo_l, skhi_l, srb_l, svn_l, skn_l, seta_l = [], [], [], [], [], [], [], [], [], []
        fo_groups: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
        off_cur = 0
        for l_idx, (s_ids, s_act) in enumerate(sum_lv_s):
            wl_s = s_ids.size(-1)
            if wl_s == 0:
                continue
            if ops is not None:
                ops["summary_node_evals"] += int(s_act.sum().item())
            lvs = lv_snaps[l_idx]
            lm = lvl_idx[l_idx]
            if bwd_mode:
                sw = _gather_bk_nodes(sp[lm["w"]].detach(), s_ids).requires_grad_(need_sp[lm["w"]])
                skb = _gather_bk_nodes(sp[lm["kbar"]].detach(), s_ids).requires_grad_(need_sp[lm["kbar"]])
                svs = _gather_bk_nodes(sp[lm["vsum"]].detach(), s_ids).requires_grad_(need_sp[lm["vsum"]])
                for key_nm, loc_t in (("w", sw), ("kbar", skb), ("vsum", svs)):
                    if need_sp[lm[key_nm]]:
                        req_inps.append(loc_t); req_tags.append(("node", (lm[key_nm], s_ids, s_act)))
            else:
                sw = _gather_bk_nodes(sp[lm["w"]], s_ids)
                skb = _gather_bk_nodes(sp[lm["kbar"]], s_ids)
                svs = _gather_bk_nodes(sp[lm["vsum"]], s_ids)
            sa_l.append(s_act); sw_l.append(sw); skb_l.append(skb); sv_l.append(svs)
            sklo_l.append(_gather_bk_nodes(lvs["k_lo"], s_ids))
            skhi_l.append(_gather_bk_nodes(lvs["k_hi"], s_ids))
            srb_l.append(_gather_bk_nodes(lvs["r_ball"], s_ids))
            svn_l.append(_gather_bk_nodes(lvs["v_norm_max"], s_ids))
            skn_l.append(_gather_bk_nodes(lvs["k_norm_max"], s_ids))
            if lvs["cov_eta"] is not None:
                seta_l.append(_gather_bk_nodes(lvs["cov_eta"], s_ids))
            fo_groups.append((l_idx, off_cur, wl_s, s_ids, s_act))
            off_cur += wl_s

        sum_fo_c: torch.Tensor | None = None
        sum_valid_c: torch.Tensor | None = None
        sum_fo_bf_c: torch.Tensor | None = None
        sum_fo_af_c: torch.Tensor | None = None
        fo_r_dim = 1
        fo_has_a = False
        if sa_l:
            sum_act_all = torch.cat(sa_l, dim=-1)
            sum_w_all = torch.cat(sw_l, dim=-1)
            s_act_nz = sum_act_all & (sum_w_all.detach() > 0.0)
            max_act = int(s_act_nz.sum(dim=-1).max().item())
        else:
            max_act = 0

        if max_act > 0:
            w_tot = off_cur
            perm = torch.argsort((~s_act_nz).to(torch.int8), dim=-1, stable=True)[..., :max_act]
            perm_d = perm.unsqueeze(-1).expand(b, k_r, qc_s, max_act, d_m)
            sum_act = s_act_nz.gather(-1, perm)
            sum_w = sum_w_all.gather(-1, perm)
            sum_kb = torch.cat(skb_l, dim=-2).gather(-2, perm_d)
            sum_v = torch.cat(sv_l, dim=-2).gather(-2, perm_d)
            sum_klo = torch.cat(sklo_l, dim=-2).gather(-2, perm_d)
            sum_khi = torch.cat(skhi_l, dim=-2).gather(-2, perm_d)
            sum_rb = torch.cat(srb_l, dim=-1).gather(-1, perm)
            sum_vn = torch.cat(svn_l, dim=-1).gather(-1, perm)
            sum_kn = torch.cat(skn_l, dim=-1).gather(-1, perm)
            sum_eta = torch.cat(seta_l, dim=-1).gather(-1, perm) if seta_l else None

            # Single compacted `_score_nodes_box_ball` -> canonical forward AND backward `dq`/`dtau` (fixes R3-7(B)!)
            sum_sc, _, sum_d, sum_nf = _score_nodes_box_ball(
                q_c_d, tau_d, sum_kb, sum_klo, sum_khi, sum_rb, sum_kn, sum_act,
            )

            if use_fo_b and any("cov_b_span" in lvl_idx[g[0]] for g in fo_groups):
                s_act_fo = sum_act & (~sum_nf)
                if torch.is_grad_enabled() and q_c_d.requires_grad:
                    q_comp_fo = _CanonicalBroadcast1DFn.apply(q_c_d, s_act_fo)
                else:
                    q_comp_fo = q_c_d.unsqueeze(-2).expand(b, k_r, qc_s, max_act, d_m)
                q_orig_fo = torch.zeros((b, k_r, qc_s, w_tot, d_m), dtype=torch.float64, device=dev)
                q_orig_fo = q_orig_fo.scatter(-2, perm_d, torch.where(s_act_fo.unsqueeze(-1), q_comp_fo, torch.zeros_like(q_comp_fo)))
                act_orig_fo = torch.zeros((b, k_r, qc_s, w_tot), dtype=torch.bool, device=dev)
                act_orig_fo = act_orig_fo.scatter(-1, perm, s_act_fo)
                q_g_list = torch.split(q_orig_fo, [g[2] for g in fo_groups], dim=-2)
                fo_parts: list[torch.Tensor] = []
                inv_parts: list[torch.Tensor] = []
                bf_parts: list[torch.Tensor] = []
                af_parts: list[torch.Tensor] = []
                want_frob = (not bwd_mode) and need_c
                for q_g, (l_idx, g_off, g_w, s_ids, _) in zip(q_g_list, fo_groups):
                    lm = lvl_idx[l_idx]
                    a_g = act_orig_fo[..., g_off:g_off + g_w]
                    if "cov_b_span" in lm:
                        cb_span = lm["cov_b_span"]
                        ca_span = lm.get("cov_a_span", (0, 0))
                        cb_sh = _ContiguousShardView(sp, cb_span[0], cb_span[1])
                        ca_sh = _ContiguousShardView(sp, ca_span[0], ca_span[1]) if ca_span[1] > 0 else None
                        fo_r_dim = max(fo_r_dim, int(cb_sh[0].size(-1)))
                        fo_has_a = fo_has_a or (ca_sh is not None)
                        fo_g, inv_g, bf_g, af_g = _contract_node_cov_budgeted(
                            q_g, tau_d, cb_sh, ca_sh, s_ids, a_g,
                            bwd_mode=bwd_mode,
                            need_cb=(lm["need_cb"] if bwd_mode else False),
                            need_ca=(lm["need_ca"] if bwd_mode else False),
                            need_frob=want_frob,
                            cb_stats=lm.get("cov_b_stats"), ca_stats=lm.get("cov_a_stats"),
                            cb_sp_span=cb_span, ca_sp_span=ca_span,
                            node_grid=lm.get("cov_grid"),
                            cb_offs_t=lm.get("cov_b_offs_t"), ca_offs_t=lm.get("cov_a_offs_t"),
                            req_inps=req_inps if bwd_mode else None,
                            req_tags=req_tags if bwd_mode else None,
                            tag_kind="node_sh",
                        )
                    else:
                        fo_g = torch.zeros((b, k_r, qc_s, g_w, d_m), dtype=torch.float64, device=dev)
                        inv_g = torch.zeros((b, k_r, qc_s, g_w), dtype=torch.bool, device=dev)
                        bf_g = torch.zeros((b, k_r, qc_s, g_w), dtype=torch.float64, device=dev) if want_frob else None
                        af_g = torch.ones((b, k_r, qc_s, g_w), dtype=torch.float64, device=dev) if want_frob else None
                    fo_parts.append(fo_g); inv_parts.append(inv_g)
                    if want_frob and bf_g is not None and af_g is not None:
                        bf_parts.append(bf_g); af_parts.append(af_g)
                fo_all = fo_parts[0] if len(fo_parts) == 1 else torch.cat(fo_parts, dim=-2)
                inv_all = inv_parts[0] if len(inv_parts) == 1 else torch.cat(inv_parts, dim=-1)
                sum_fo_c = fo_all.gather(-2, perm_d)
                sum_valid_c = ~inv_all.gather(-1, perm)
                if want_frob and bf_parts:
                    bf_all = bf_parts[0] if len(bf_parts) == 1 else torch.cat(bf_parts, dim=-1)
                    af_all = af_parts[0] if len(af_parts) == 1 else torch.cat(af_parts, dim=-1)
                    sum_fo_bf_c = bf_all.gather(-1, perm)
                    sum_fo_af_c = af_all.gather(-1, perm)
        else:
            z0 = torch.zeros((b, k_r, qc_s, 0), dtype=torch.float64, device=dev)
            sum_act = torch.zeros((b, k_r, qc_s, 0), dtype=torch.bool, device=dev)
            sum_w = sum_sc = sum_d = sum_vn = sum_kn = z0
            sum_v = torch.zeros((b, k_r, qc_s, 0, d_m), dtype=torch.float64, device=dev)
            sum_nf = sum_act
            sum_eta = None

        y_bkqd, cs_c, cr_c = _assemble_log_domain_output_and_cert(
            q_c_d, tau_d, u_d_c, nl_d_c, exact_res,
            sum_act, sum_w, sum_sc, sum_d, sum_v, sum_vn, sum_kn, sum_nf, None, None, sum_eta,
            use_first_order=use_fo_b, out_dtype=q.dtype,
            m_bound=m_bound, m_tot=m_tot, need_cert=need_c,
            sum_fo_vec=sum_fo_c, sum_valid=sum_valid_c,
            sum_fo_b_frob=sum_fo_bf_c, sum_fo_a_frob=sum_fo_af_c,
            sum_fo_r_dim=fo_r_dim, sum_fo_has_a=fo_has_a,
            raise_on_unsafe=(not bwd_mode) and (not return_cert_b),
        )
        y_sub = y_bkqd.permute(0, 2, 1, 3)

        if not bwd_mode:
            return y_sub, cs_c, cr_c

        if not req_inps or not y_sub.requires_grad or grad_sp is None or g_y_sub is None:
            return None, None, None
        grads = torch.autograd.grad(y_sub, req_inps, g_y_sub, allow_unused=True)
        with torch.no_grad():
            for g_t, (kind, meta_t) in zip(grads, req_tags):
                if g_t is None:
                    continue
                if kind == "q" and grad_q is not None:
                    grad_q[:, q0_abs:q0_abs + qc_s].copy_(g_t)
                elif kind == "param" and grad_sp[meta_t] is not None:
                    grad_sp[meta_t].add_(g_t)
                elif kind == "node":
                    sp_i, s_ids, s_act = meta_t
                    _scatter_node_grads(grad_sp[sp_i], g_t, s_ids, s_act)
                elif kind == "node_sh":
                    sp_st, sp_ln, n_grid, s_ids, s_act, o_t, bt, kt, b_rel, k_rel = meta_t
                    _scatter_sharded_node_grads(
                        grad_sp, sp_st, sp_ln, n_grid, g_t, s_ids, s_act,
                        offs_t=o_t, bt=bt, kt=kt, b_rel=b_rel, k_rel=k_rel,
                    )
                elif kind == "leaf":
                    sp_i, l_ids, l_act = meta_t
                    _scatter_blk_grads(grad_sp[sp_i], g_t, l_ids, l_act)
        return None, None, None

    def _eval_chunk(q0: int, q1: int, q_c: torch.Tensor, sp: tuple[torch.Tensor, ...], need_c: bool, ops: dict[str, int]):
        qc = q1 - q0
        q_c_d = q_c.double().permute(0, 2, 1, 3)
        tau_d = sp[0].double().view(1, k_r, 1, 1)
        qd_c, qe_c, qp_c, open_ids, open_act, sum_per_level, n_bnd, n_fb, n_rfb, n_sv, n_rsv, n_fsv = _route_tree_chunk(q0, q1, q_c_d, tau_d, sp)
        ops["boundary_opened_pages"] += n_bnd
        ops["fallback_queries"] += n_fb
        ops["rail_fallback_queries"] += n_rfb
        ops["schedule_violation_queries"] += n_sv
        ops["rail_schedule_violation_queries"] += n_rsv
        ops["fine_schedule_violation_queries"] += n_fsv

        w_sum_tot = sum(s_ids.size(-1) for s_ids, _ in sum_per_level)
        sub_qc = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * max(1, w_sum_tot) * d_m))
        if sub_qc >= qc:
            return _eval_or_bwd_tree_subchunk(
                q0, q_c, sp[0], sp[1], qd_c, qe_c, qp_c, open_ids, open_act, sum_per_level,
                sp, need_c, ops, bwd_mode=False,
            )
        y_ps, cs_ps, cr_ps = [], [], []
        for s0 in range(0, qc, sub_qc):
            s1 = min(qc, s0 + sub_qc)
            sl_sum = [(si[:, :, s0:s1], sa[:, :, s0:s1]) for si, sa in sum_per_level]
            ys, cs_s, cr_s = _eval_or_bwd_tree_subchunk(
                q0 + s0, q_c[:, s0:s1], sp[0], sp[1],
                qd_c[:, s0:s1], qe_c[:, s0:s1], qp_c[:, s0:s1],
                open_ids[:, :, s0:s1], open_act[:, :, s0:s1], sl_sum,
                sp, need_c, ops, bwd_mode=False,
            )
            y_ps.append(ys)
            if need_c and cs_s is not None and cr_s is not None:
                cs_ps.append(cs_s); cr_ps.append(cr_s)
        return (
            torch.cat(y_ps, dim=1),
            torch.cat(cs_ps, dim=2) if cs_ps else None,
            torch.cat(cr_ps, dim=2) if cr_ps else None,
        )

    def _compact_bwd_chunk(
        q0: int, q1: int, q_c: torch.Tensor, g_y_c: torch.Tensor,
        sp: tuple[torch.Tensor, ...], need_q: bool, need_sp: tuple[bool, ...],
        grad_q: torch.Tensor | None, grad_sp: list[torch.Tensor | None],
    ):
        qc = q1 - q0
        q_c_d = q_c.double().permute(0, 2, 1, 3)
        tau_d0 = sp[0].detach().double().view(1, k_r, 1, 1)
        qd_c, qe_c, qp_c, open_ids, open_act, sum_per_level, _, _, _, _, _, _ = _route_tree_chunk(q0, q1, q_c_d, tau_d0, sp)
        w_sum_tot = sum(s_ids.size(-1) for s_ids, _ in sum_per_level)
        sub_qc = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * max(1, w_sum_tot) * d_m))
        for s0 in range(0, qc, sub_qc):
            s1 = min(qc, s0 + sub_qc)
            q_sub = q_c[:, s0:s1].detach().requires_grad_(need_q) if sub_qc < qc else q_c
            tau_c = sp[0].detach().requires_grad_(need_sp[0])
            unull_c = sp[1].detach().requires_grad_(need_sp[1])
            sl_sum = [(si[:, :, s0:s1], sa[:, :, s0:s1]) for si, sa in sum_per_level] if sub_qc < qc else sum_per_level
            _eval_or_bwd_tree_subchunk(
                q0 + s0, q_sub, tau_c, unull_c,
                qd_c[:, s0:s1], qe_c[:, s0:s1], qp_c[:, s0:s1],
                open_ids[:, :, s0:s1], open_act[:, :, s0:s1], sl_sum,
                sp, False, None, bwd_mode=True, g_y_sub=g_y_c[:, s0:s1],
                need_q=need_q, need_sp=need_sp, grad_q=grad_q, grad_sp=grad_sp,
            )

    plan: dict[str, Any] = {
        "q_ranges": q_ranges, "eval_chunk": _eval_chunk, "compact_bwd_chunk": _compact_bwd_chunk,
        "prepare_bwd": _prepare_bwd_tree,
        "need_cert": return_cert_b, "ops_acc": ops_acc, "cert_safe": None, "cert_real": None,
    }
    if needs_grad:
        y_out = _ChunkedSharedGradFn.apply(plan, q, *t_list)
    else:
        y_parts, cs_parts, cr_parts = [], [], []
        with torch.no_grad():
            for q0, q1 in q_ranges:
                y_c, cs_c, cr_c = _eval_chunk(q0, q1, q[:, q0:q1], tuple(t_list), return_cert_b, ops_acc)
                y_parts.append(y_c)
                if return_cert_b and cs_c is not None and cr_c is not None:
                    cs_parts.append(cs_c); cr_parts.append(cr_c)
        y_out = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=1)
        if return_cert_b:
            plan["cert_safe"] = cs_parts[0] if len(cs_parts) == 1 else torch.cat(cs_parts, dim=2)
            plan["cert_real"] = cr_parts[0] if len(cr_parts) == 1 else torch.cat(cr_parts, dim=2)

    cs = plan["cert_safe"]
    cr = plan["cert_real"]
    aux = {
        "cert_l2": cs,
        "cert_l2_exact_real": cr,
        "mean_cert_l2": float(cs.mean().item()) if (cs is not None and cs.numel() > 0) else 0.0,
        "max_cert_l2": float(cs.max().item()) if (cs is not None and cs.numel() > 0) else 0.0,
        "n_pages": pages.n_pages,
        "depth": depth,
        "branch_factor": bf,
        "mode": "tree",
        "executed_ops": ops_acc,
    }
    return y_out, aux


def retrieve_paged_train_tree(
    q: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    tau: torch.Tensor | float,
    u: torch.Tensor | float,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    n_fine: int = 0,
    q_doc: torch.Tensor | None = None,
    q_ev: torch.Tensor | None = None,
    q_rail_pos: torch.Tensor | None = None,
    causal_rail_mode: str = "le",
    null_logit: torch.Tensor | float | None = None,
    page_size: int = 16,
    tile_size: int = 4,
    branch_factor: int = 4,
    k_beam: int = 2,
    k_open: int = 4,
    use_first_order: bool = False,
    low_rank: int | None = None,
    m_bound: float | None = None,
    q_chunk_size: int | None = None,
    tree: CausalSummaryTree | None = None,
    return_cert: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Engine 2: Differentiable Hierarchical `B`-ary Tree Training (`O(N log N)` compute, `O(N)` memory)."""
    # Canonicalize ALL scalar routing parameters at entry to immutable Python values (fixes R4-7!)
    k_open_i = int(k_open)
    k_beam_i = int(k_beam)
    bf = int(branch_factor)
    n_fine_arg = int(n_fine)
    page_size_i = int(page_size)
    tile_size_i = int(tile_size)
    use_fo_b = bool(use_first_order)
    low_rank_i = None if low_rank is None else int(low_rank)
    q_chunk_i = None if q_chunk_size is None else int(q_chunk_size)
    return_cert_b = bool(return_cert)
    causal_mode_s = str(causal_rail_mode)
    if k_open_i < 0 or k_beam_i < 0 or bf < 2:
        raise ValueError(f"Invalid tree params: k_open={k_open_i}, k_beam={k_beam_i}, branch_factor={bf}")

    info = _validate_and_resolve(
        q, k_mem, v_mem, tau, u, doc_id, event_id, valid,
        n_fine=n_fine_arg, q_doc=q_doc, q_ev=q_ev, q_rail_pos=q_rail_pos,
        causal_rail_mode=causal_mode_s, null_logit=null_logit,
        m_bound=m_bound, check_m_bound=return_cert_b,
    )
    b, q_len, k_r, d_m = info["b"], info["q_len"], info["k_r"], info["d_m"]
    m_tot, n_fine_i = info["m_tot"], info["n_fine"]
    dev = q.device
    tau_t, u_t, null_t = info["tau_t"], info["u_t"], info["null_t"]

    built_fresh = tree is None
    if tree is not None:
        _verify_tree_binding(
            tree, k_mem, v_mem, info["doc_id"], info["event_id"], info["mem_valid"],
            n_fine=n_fine_i, use_first_order=use_fo_b, low_rank=low_rank_i,
        )

    g_inps = (q, k_mem, v_mem, tau_t, null_t if null_t is not None else u_t)
    if b == 0 or q_len == 0 or k_r == 0 or d_m == 0 or m_tot == 0 or not info["has_any_valid"]:
        y_z = _make_graph_zero((b, q_len, k_r, d_m), q.dtype, dev, *g_inps)
        if not return_cert_b:
            return y_z
        z_c = torch.zeros((b, k_r, q_len), dtype=torch.float64, device=dev)
        cache_svd = 0 if tree is None else int(tree.svd_calls)
        return y_z, {
            "cert_l2": z_c, "cert_l2_exact_real": z_c,
            "mean_cert_l2": 0.0, "max_cert_l2": 0.0, "n_pages": 0, "depth": 0, "branch_factor": bf,
            "mode": "tree",
            "executed_ops": {
                "max_opened_width": 0, "exact_record_evals": 0, "active_exact_record_evals": 0,
                "padded_exact_record_evals": 0, "summary_node_evals": 0,
                "boundary_opened_pages": 0, "mandatory_local_opened_blocks": 0,
                "qk_passes": 0, "qk_passes_forward": 0, "qk_passes_bwd_recompute": 0,
                "qk_passes_scope": "exact_record_evaluator",
                "svd_calls": 0, "svd_calls_executed": 0, "cache_build_svd_calls": cache_svd,
                "fallback_queries": 0, "rail_fallback_queries": 0,
                "schedule_violation_queries": 0,
                "rail_schedule_violation_queries": 0, "fine_schedule_violation_queries": 0,
                "executed_exact_macs_active": 0, "executed_exact_macs_padded": 0,
                "executed_exact_macs_est": 0,
            },
        }

    with _autocast_disabled(dev):
        if tree is None:
            tree = build_causal_tree_diff(
                k_mem, v_mem, info["doc_id"], info["event_id"], info["mem_valid"],
                n_fine=n_fine_i, page_size=page_size_i, tile_size=tile_size_i,
                branch_factor=bf, use_first_order=use_fo_b, low_rank=low_rank_i,
            )
        y_out, aux = _run_tree_routing_and_eval(
            q, tree, tau_t, u_t, null_t, info["q_doc"], info["q_ev"], info["q_rail_pos"],
            causal_rail_mode=causal_mode_s, k_beam=k_beam_i, k_open=k_open_i,
            use_first_order=use_fo_b, low_rank=low_rank_i, m_bound=info["m_bound"], m_tot=m_tot,
            q_chunk_size=q_chunk_i, return_cert=return_cert_b, built_fresh=built_fresh,
            extra_graph_inps=(k_mem, v_mem),
        )
    return (y_out, aux) if return_cert_b else y_out


# ---------------- 8. Engine 3: ATG Geometric Causal Prefix-Simplex + 2D Visual Quadtree (O(N log N)) ----------------

def _bsearch_prefix_max_ev(
    prefix_max_ev: torch.Tensor,   # [B, n_blk] int64 (monotone within each clean uniform run!)
    lo_init: torch.Tensor,         # [B, qc] int64 (u_start >= 0)
    hi_init: torch.Tensor,         # [B, qc] int64 (p_end >= u_start)
    q_ev: torch.Tensor,            # [B, qc] int64
    active: torch.Tensor,          # [B, qc] bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized `O(log n_blk)` binary search for largest `p_safe in [lo..hi]` with `prefix_max_ev[p_safe] <= q_ev`.

    Returns `(p_safe, has_safe)`. Inspects ONLY blocks in `[lo_init .. hi_init]` (100% strictly causal!).
    """
    b, n_blk = prefix_max_ev.shape
    lo = lo_init.clamp(0, max(0, n_blk - 1))
    hi = hi_init.clamp(0, max(0, n_blk - 1))
    # First check if even `lo` satisfies `prefix_max_ev[lo] <= q_ev`
    lo_ev = prefix_max_ev.gather(1, lo)
    has_safe = active & (lo_init >= 0) & (lo_init <= hi_init) & (lo_ev <= q_ev)

    ans = lo.clone()
    cur_lo = lo.clone()
    cur_hi = hi.clone()
    n_steps = max(1, int(math.ceil(math.log2(max(2, n_blk + 1)))))
    for _ in range(n_steps):
        mid = (cur_lo + cur_hi + 1) // 2
        mid_ev = prefix_max_ev.gather(1, mid.clamp(0, max(0, n_blk - 1)))
        ok = (mid <= cur_hi) & (mid_ev <= q_ev)
        cur_lo = torch.where(ok, mid, cur_lo)
        cur_hi = torch.where(ok, cur_hi, (mid - 1).clamp_min(lo))
        ans = cur_lo
    return torch.where(has_safe, ans, torch.full_like(ans, -1)), has_safe


def _bsearch_first_valid_blk_after(
    prefix_valid_cnt: torch.Tensor,  # [B, n_blk] int64 (monotone!)
    lo_init: torch.Tensor,           # [B, qc] int64 (first block >= p_safe + 1)
    hi_init: torch.Tensor,           # [B, qc] int64 (p_end)
    base_cnt: torch.Tensor,          # [B, qc] int64 (prefix_valid_cnt[p_safe], or 0 if no p_safe)
    active: torch.Tensor,            # [B, qc] bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized `O(log n_blk)` binary search for FIRST valid block in `[lo..hi]` (`cnt > base_cnt`)."""
    b, n_blk = prefix_valid_cnt.shape
    lo = lo_init.clamp(0, max(0, n_blk - 1))
    hi = hi_init.clamp(0, max(0, n_blk - 1))
    hi_cnt = prefix_valid_cnt.gather(1, hi)
    has_v = active & (lo_init <= hi_init) & (lo_init < n_blk) & (hi_cnt > base_cnt)

    cur_lo = lo.clone()
    cur_hi = hi.clone()
    n_steps = max(1, int(math.ceil(math.log2(max(2, n_blk + 1)))))
    for _ in range(n_steps):
        mid = (cur_lo + cur_hi) // 2
        mc = prefix_valid_cnt.gather(1, mid.clamp(0, max(0, n_blk - 1)))
        has_left = mc > base_cnt
        cur_hi = torch.where(has_left, mid, cur_hi)
        cur_lo = torch.where(has_left, cur_lo, (mid + 1).clamp_max(hi))
    return torch.where(has_v, cur_lo, torch.full_like(cur_lo, -1)), has_v


def _bsearch_smallest_cut_blk(
    w_pre: torch.Tensor,       # [B, K, n_blk, bc] FP64 (monotone within run!)
    u_start: torch.Tensor,     # [B, K, qc, ko] int64
    p_safe: torch.Tensor,      # [B, K, qc, ko] int64
    cell_ids: torch.Tensor,    # [B, K, qc, ko] int64
    w_total: torch.Tensor,     # [B, K, qc, ko] int64 (total tokens in cone at p_safe)
    m_bucket: int,
    active: torch.Tensor,      # [B, K, qc, ko] bool (where w_total > m_bucket)
) -> torch.Tensor:
    """Vectorized `O(log n_blk)` binary search for SMALLEST `cut_blk in [u_start..p_safe]` with `w_total - w_pre[cut_blk] <= m_bucket`.

    Maximizes exact budget utilization (`<= m_bucket` most recent tokens opened exact, `[u_start..cut_blk]`
    summarized via `prefix[cut_blk]` — resolves A3 & guarantees strict disjointness!).
    """
    b, k_r, n_blk, bc = w_pre.shape
    qc, ko = u_start.shape[2], u_start.shape[3]
    target_min_w = (w_total - int(m_bucket)).clamp_min(0)
    cur_lo = u_start.clamp(0, max(0, n_blk - 1))
    cur_hi = p_safe.clamp(0, max(0, n_blk - 1))
    flat_c = cell_ids.reshape(b, k_r, qc * ko)
    n_steps = max(1, int(math.ceil(math.log2(max(2, n_blk + 1)))))

    # Helper to gather `w_pre[b, k, blk, cell]`
    w_flat = w_pre.reshape(b, k_r, n_blk * bc)
    for _ in range(n_steps):
        mid = (cur_lo + cur_hi) // 2
        lin = (mid.reshape(b, k_r, qc * ko).clamp(0, max(0, n_blk - 1)) * bc + flat_c)
        w_mid = w_flat.gather(2, lin).reshape(b, k_r, qc, ko).to(torch.int64)
        ok = w_mid >= target_min_w
        cur_hi = torch.where(ok, mid, cur_hi)
        cur_lo = torch.where(ok, cur_lo, (mid + 1).clamp_max(p_safe.clamp(0, max(0, n_blk - 1))))
    return torch.where(active, cur_lo, p_safe)


def _lookup_doc_table(
    keys: torch.Tensor,    # [B, M_u] int64 sorted in [:, :uniq_cnt[bi]]
    uniq_cnt: torch.Tensor,  # [B] int64
    q_doc: torch.Tensor,   # [B, qc] int64
) -> tuple[torch.Tensor, torch.Tensor]:
    """`O(log N)` per-batch searchsorted on valid slice `keys[bi, :n_u]` (valid for ALL 2^64 int64 doc IDs -> R2-3!)."""
    b, qc = q_doc.shape
    dev = q_doc.device
    idx_out = torch.zeros((b, qc), dtype=torch.int64, device=dev)
    found_out = torch.zeros((b, qc), dtype=torch.bool, device=dev)
    for bi in range(b):
        n_u = int(uniq_cnt[bi].item())
        if n_u <= 0:
            continue
        k_valid = keys[bi, :n_u].contiguous()
        q_row = q_doc[bi].contiguous()
        idx_b = torch.searchsorted(k_valid, q_row)
        in_b = idx_b < n_u
        idx_s = idx_b.clamp(0, n_u - 1)
        found_b = in_b & (k_valid[idx_s] == q_row)
        idx_out[bi] = idx_s
        found_out[bi] = found_b
    return idx_out, found_out


def _eval_opened_cone_tokens_exact(
    q_d: torch.Tensor,          # [B, K, qc, d] FP64
    tau_d: torch.Tensor,        # [1, K, 1, 1] FP64
    k_tok: torch.Tensor,        # [B, K, qc, W_c, L_max, d] FP64 (compact gathered!)
    v_tok: torch.Tensor,        # [B, K, qc, W_c, L_max, d] FP64
    tok_act: torch.Tensor,      # [B, K, qc, W_c, L_max] bool (sorted active cones ascending!)
) -> dict[str, torch.Tensor]:
    """Exact canonical opened-cone-token evaluator with pre-diff overflow guard (B4(B), R2-7(C), R3-9!)."""
    b, k_r, qc, w_c, l_max, d_m = k_tok.shape
    dev = q_d.device
    if w_c == 0 or l_max == 0 or not bool(tok_act.any().item()):
        z0 = torch.zeros((b, k_r, qc), dtype=torch.float64, device=dev)
        z0d = torch.zeros((b, k_r, qc, d_m), dtype=torch.float64, device=dev)
        f0 = torch.zeros((b, k_r, qc), dtype=torch.bool, device=dev)
        return {
            "shift": z0, "z_open": z0, "num_open": z0d,
            "has_vis": f0, "v_norm_max": z0, "k_norm_max": z0, "score_nonfin": f0, "vis_cnt": z0,
            "c_ex": z0d, "num_open_c": z0d, "c_ok": f0,
        }

    # Pre-differentiable overflow detection: overflowing rows NEVER enter differentiable dots/exp (fixes R3-9!)
    with torch.no_grad():
        act_e0 = tok_act.unsqueeze(-1)
        k_det = torch.where(act_e0, k_tok.detach(), torch.zeros_like(k_tok))
        v_det = torch.where(act_e0, v_tok.detach(), torch.zeros_like(v_tok))
        dots_det = (q_d.detach().unsqueeze(-2).unsqueeze(-2) * k_det).sum(dim=-1)
        s_det_pre = tau_d.detach().unsqueeze(-1) * dots_det
        lane_bad = tok_act & ((~torch.isfinite(dots_det)) | (~torch.isfinite(s_det_pre)) | (s_det_pre.abs() > 1e150))
        score_nonfin = lane_bad.any(dim=(-2, -1))
        tok_act_safe = tok_act & (~score_nonfin.unsqueeze(-1).unsqueeze(-1))
        c_has = tok_act_safe.any(dim=-1)  # [B, K, qc, W_c]
        s_safe = torch.where(tok_act_safe, s_det_pre, torch.zeros_like(s_det_pre))
        c_max, _ = _canonical_tree_max(s_safe, tok_act_safe, dim=-1)
        shift, has_vis = _canonical_tree_max(c_max, c_has, dim=-1)
        v_norm_max = torch.where(tok_act_safe, _safe_l2_norm(v_det, dim=-1, keepdim=False, upper=True), torch.zeros_like(s_det_pre)).amax(dim=(-2, -1))
        k_norm_max = torch.where(tok_act_safe, _safe_l2_norm(k_det, dim=-1, keepdim=False, upper=True), torch.zeros_like(s_det_pre)).amax(dim=(-2, -1))
        vis_cnt = tok_act_safe.to(torch.float64).sum(dim=(-2, -1))
        s_flat = torch.where(
            tok_act_safe.reshape(b, k_r, qc, -1),
            s_safe.reshape(b, k_r, qc, -1),
            torch.full((b, k_r, qc, w_c * l_max), float("-inf"), dtype=torch.float64, device=dev),
        )
        top_flat = s_flat.argmax(dim=-1)
        is_top_flat = torch.zeros((b, k_r, qc, w_c * l_max), dtype=torch.bool, device=dev)
        is_top_flat.scatter_(-1, top_flat.unsqueeze(-1), has_vis.unsqueeze(-1))
        is_top = is_top_flat.reshape(b, k_r, qc, w_c, l_max)

    act_e = tok_act_safe.unsqueeze(-1)
    v_m = torch.where(act_e, v_tok, torch.zeros_like(v_tok))
    if torch.is_grad_enabled() and (q_d.requires_grad or k_tok.requires_grad or tau_d.requires_grad):
        k_m = torch.where(act_e, k_tok, torch.zeros_like(k_tok))
        if q_d.requires_grad:
            q_u = _CanonicalBroadcast2DFn.apply(q_d, tok_act_safe, c_has)
        else:
            q_u = q_d.unsqueeze(-2).unsqueeze(-2)
        if tau_d.requires_grad:
            tau_b = _CanonicalScalarBroadcast2DFn.apply(tau_d.squeeze(-1), tok_act_safe, c_has)
        else:
            tau_b = tau_d.unsqueeze(-1)
        scores = _SafeScaledDotFn.apply(q_u, k_m, tau_b, tok_act_safe, False)
    else:
        # Reuse detached QK scores in forward/no-grad -> strictly 1 QK pass (fixes R4-10(B)!)
        scores = s_safe

    sh_e = shift.detach().unsqueeze(-1).unsqueeze(-1)
    w_e = torch.where(tok_act_safe, torch.exp(torch.where(tok_act_safe, scores - sh_e, torch.zeros_like(scores))), torch.zeros_like(scores))
    z_c = _canonical_tree_sum(w_e, tok_act_safe, dim=-1)
    z_open = _canonical_tree_sum(z_c, c_has, dim=-1)
    num_c = _canonical_tree_sum(w_e.unsqueeze(-1) * v_m, act_e, dim=-2)
    num_open = _canonical_tree_sum(num_c, c_has.unsqueeze(-1), dim=-2)

    with torch.no_grad():
        w_e_det = w_e.detach()
        z_open_det = z_open.detach()
        num_open_det = num_open.detach()
        v_top_det = torch.where(is_top.unsqueeze(-1), v_det, torch.zeros_like(v_det)).sum(dim=(-3, -2))
        is_top_tie = tok_act_safe & (s_safe == shift.unsqueeze(-1).unsqueeze(-1))
        v_ne_top = (v_det != v_top_det.unsqueeze(-2).unsqueeze(-2)).any(dim=-1)
        tie_v_same = ~(is_top_tie & v_ne_top).any(dim=(-2, -1))
        all_v_same = ~(tok_act_safe & v_ne_top).any(dim=(-2, -1))
        z_top_det = torch.where(is_top_tie, w_e_det, torch.zeros_like(w_e_det)).sum(dim=(-2, -1))
        z_ntop_det = torch.where(tok_act_safe & (~is_top_tie), w_e_det, torch.zeros_like(w_e_det)).sum(dim=(-2, -1))
        use_vtop = all_v_same | (tie_v_same & (z_ntop_det < 0.25 * z_top_det))
        c_raw = torch.where(use_vtop.unsqueeze(-1), v_top_det, num_open_det / z_open_det.clamp_min(1e-300).unsqueeze(-1))
        c_cand = has_vis & (z_open_det > 0.0) & torch.isfinite(c_raw).all(dim=-1)
        c_ex = torch.where(c_cand.unsqueeze(-1), c_raw, torch.zeros_like(c_raw))
        if bool(c_cand.any().item()):
            dv_det = v_det - c_ex.unsqueeze(-2).unsqueeze(-2)
            c_bad = (
                tok_act_safe
                & (
                    (~torch.isfinite(dv_det).all(dim=-1))
                    | (~torch.isfinite(w_e_det.unsqueeze(-1) * dv_det).all(dim=-1))
                )
            ).any(dim=(-2, -1))
            c_ok = c_cand & (~c_bad)
            c_ex = torch.where(c_ok.unsqueeze(-1), c_ex, torch.zeros_like(c_ex))
        else:
            c_ok = c_cand
    if bool(c_ok.any().item()):
        tok_ce = tok_act_safe & c_ok.unsqueeze(-1).unsqueeze(-1)
        c_has_ce = tok_ce.any(dim=-1)
        tok_cee = tok_ce.unsqueeze(-1)
        dv_c = torch.where(tok_cee, v_m - c_ex.unsqueeze(-2).unsqueeze(-2), torch.zeros_like(v_m))
        num_c_cone = _canonical_tree_sum(torch.where(tok_ce, w_e, torch.zeros_like(w_e)).unsqueeze(-1) * dv_c, tok_cee, dim=-2)
        num_open_c = _canonical_tree_sum(num_c_cone, c_has_ce.unsqueeze(-1), dim=-2)
    else:
        num_open_c = torch.zeros_like(num_open)
    return {
        "shift": shift, "z_open": z_open, "num_open": num_open, "has_vis": has_vis,
        "v_norm_max": v_norm_max, "k_norm_max": k_norm_max, "score_nonfin": score_nonfin,
        "vis_cnt": vis_cnt,
        "c_ex": c_ex, "num_open_c": num_open_c, "c_ok": c_ok,
    }


def _gather_geo_prefix(t: torch.Tensor, blk_ids: torch.Tensor, cell_ids: torch.Tensor, bc: int) -> torch.Tensor:
    """Gather `t: [B, K, n_blk, C, *tail]` at `blk_ids, cell_ids: [B, K, qc, W]` -> `[B, K, qc, W, *tail]`."""
    b, k_r, n_blk, c_n = t.shape[:4]
    tail = t.shape[4:]
    qc, w = blk_ids.shape[2], blk_ids.shape[3]
    flat_t = t.reshape(b, k_r, n_blk * c_n, *tail)
    lin = (blk_ids.clamp(0, max(0, n_blk - 1)) * bc + cell_ids.clamp(0, max(0, bc - 1))).reshape(b, k_r, qc * w)
    for _ in tail:
        lin = lin.unsqueeze(-1)
    lin = lin.expand(b, k_r, qc * w, *tail)
    return flat_t.gather(2, lin).reshape(b, k_r, qc, w, *tail)


def _scatter_geo_prefix_grads(
    grad_buf: torch.Tensor | None,   # [B, K, n_blk, C, *tail]
    g_loc: torch.Tensor | None,      # [B, K, qc, W, *tail]
    blk_ids: torch.Tensor,           # [B, K, qc, W] int64
    cell_ids: torch.Tensor,          # [B, K, qc, W] int64
    act: torch.Tensor,               # [B, K, qc, W] bool
) -> None:
    if grad_buf is None or g_loc is None:
        return
    b_i, k_i, q_i, w_i = torch.nonzero(act, as_tuple=True)
    if b_i.numel() == 0:
        return
    blk_i = blk_ids[b_i, k_i, q_i, w_i]
    c_i = cell_ids[b_i, k_i, q_i, w_i]
    grad_buf.index_put_((b_i, k_i, blk_i, c_i), g_loc[b_i, k_i, q_i, w_i], accumulate=True)


def retrieve_paged_train_geometric_simplex(
    q: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    tau: torch.Tensor | float,
    u: torch.Tensor | float,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    n_fine: int = 0,
    q_doc: torch.Tensor | None = None,
    q_ev: torch.Tensor | None = None,
    q_rail_pos: torch.Tensor | None = None,
    causal_rail_mode: str = "le",
    null_logit: torch.Tensor | float | None = None,
    w_loc: int = 16,
    b_coarse: int = 16,
    b_fine: int = 1,
    k_coarse: int = 4,
    k_open: int = 4,
    m_bucket: int | None = 16,
    scheme: str = "cross_polytope",
    tile_size: int = 4,
    fine_branch_factor: int = 4,
    fine_k_beam: int = 2,
    fine_k_open: int = 4,
    use_first_order: bool = False,
    low_rank: int | None = None,
    m_bound: float | None = None,
    q_chunk_size: int | None = None,
    cones: GeometricConeSpec | None = None,
    return_cert: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Engine 3 (Primary ATG Text+Vision Engine): **Geometric Causal Prefix-Simplex on `S^{d-1}`** + **2D Morton Quadtree**.

    Resolves EVERY Round 1 audit finding:
      - Default `causal_rail_mode="le"` (strict autoregressive causality) & bounded default `m_bucket=16`!
      - `O(log n_blk)` strictly causal event-threshold prefix binary search (fixes B2 — zero leaked incomplete events!).
      - Seamless all-invalid-block inheritance across prefix runs (fixes B3 — zero dropped visible records!).
      - Strictly causal per-doc cleanliness & local per-query fallback (fixes B4(A) — zero future metadata leak!).
      - Canonical padding-invariant tree reductions for all opened leaves/cones (fixes B4(B)!).
      - `O(N)`-memory parallel-axis centered scans, 100% ZERO-SVD low-rank (even 2-level!), outward-certified
        `min(R_tri, R_box, R_cyl)`, and shared-buffer `_ChunkedSharedGradFn` (`O(1)` grad buffers, 0 `slice_backward`)!
    """
    # Canonicalize EVERY scalar routing parameter at entry to immutable Python values (fixes A6 & R4-7!)
    k_open_i = int(k_open)
    k_coarse_i = int(k_coarse)
    wl = max(1, int(w_loc))
    b_coarse_i = int(b_coarse)
    b_fine_i = int(b_fine)
    tile_size_i = max(1, int(tile_size))
    fine_bf_i = int(fine_branch_factor)
    fine_k_beam_i = int(fine_k_beam)
    fine_k_open_i = int(fine_k_open)
    use_fo_b = bool(use_first_order)
    low_rank_i = None if low_rank is None else int(low_rank)
    q_chunk_i = None if q_chunk_size is None else int(q_chunk_size)
    return_cert_b = bool(return_cert)
    n_fine_arg = int(n_fine)
    causal_mode_s = str(causal_rail_mode)
    scheme_s = str(scheme)
    m_bucket_i: int | None = None if m_bucket is None else int(m_bucket)
    if k_open_i < 0 or k_coarse_i < 0 or fine_k_open_i < 0 or fine_k_beam_i < 0 or fine_bf_i < 2:
        raise ValueError(
            f"Invalid geometric routing params: k_open={k_open_i}, k_coarse={k_coarse_i}, "
            f"fine_k_open={fine_k_open_i}, fine_k_beam={fine_k_beam_i}, fine_branch_factor={fine_bf_i}"
        )
    if m_bucket_i is not None and m_bucket_i <= 0:
        raise ValueError(f"m_bucket must be >= 1 or None, got {m_bucket_i}")

    info = _validate_and_resolve(
        q, k_mem, v_mem, tau, u, doc_id, event_id, valid,
        n_fine=n_fine_arg, q_doc=q_doc, q_ev=q_ev, q_rail_pos=q_rail_pos,
        causal_rail_mode=causal_mode_s, null_logit=null_logit,
        m_bound=m_bound, check_m_bound=return_cert_b,
    )
    b, q_len, k_r, d_m = info["b"], info["q_len"], info["k_r"], info["d_m"]
    m_tot, n_fine_i, n_rail = info["m_tot"], info["n_fine"], info["n_rail"]
    dev = q.device
    tau_t, u_t, null_t = info["tau_t"], info["u_t"], info["null_t"]

    # Validate & snapshot-clone external cones ONCE (even on early exit -> fixes B7, R3-4, R6-6(C)!)
    cones_validated: GeometricConeSpec | None = None
    if cones is not None and d_m > 0:
        validate_geometric_cone_spec(cones, d_m, dev)
        cones_validated = _clone_cone_spec(cones)

    g_inps = (q, k_mem, v_mem, tau_t, null_t if null_t is not None else u_t)
    if b == 0 or q_len == 0 or k_r == 0 or d_m == 0 or m_tot == 0 or not info["has_any_valid"]:
        y_z = _make_graph_zero((b, q_len, k_r, d_m), q.dtype, dev, *g_inps)
        if not return_cert_b:
            return y_z
        z_c = torch.zeros((b, k_r, q_len), dtype=torch.float64, device=dev)
        bc_val = cones.b_cells if cones is not None else b_coarse_i * b_fine_i
        return y_z, {
            "cert_l2": z_c, "cert_l2_exact_real": z_c,
            "mean_cert_l2": 0.0, "max_cert_l2": 0.0, "mean_cone_radius": 0.0,
            "b_cells": bc_val, "mode": "geometric_simplex",
            "executed_ops": {
                "max_opened_width": 0, "exact_record_evals": 0, "active_exact_record_evals": 0,
                "padded_exact_record_evals": 0, "summary_node_evals": 0,
                "boundary_opened_pages": 0, "mandatory_local_opened_blocks": 0,
                "qk_passes": 0, "qk_passes_forward": 0, "qk_passes_bwd_recompute": 0,
                "qk_passes_scope": "exact_record_evaluator",
                "svd_calls": 0, "svd_calls_executed": 0, "cache_build_svd_calls": 0,
                "fallback_queries": 0, "rail_fallback_queries": 0,
                "schedule_violation_queries": 0,
                "rail_schedule_violation_queries": 0, "fine_schedule_violation_queries": 0,
                "executed_exact_macs_active": 0, "executed_exact_macs_padded": 0,
                "executed_exact_macs_est": 0,
            },
        }

    with _autocast_disabled(dev):
        # Zero-`slice_backward` split when both fine & rail exist (Adv F!)
        if n_fine_i > 0 and n_rail > 0:
            k_fine_in, k_rail_in = torch.split(k_mem, [n_fine_i, n_rail], dim=1)
            v_fine_in, v_rail_in = torch.split(v_mem, [n_fine_i, n_rail], dim=1)
        elif n_fine_i > 0:
            k_fine_in, k_rail_in = k_mem, None
            v_fine_in, v_rail_in = v_mem, None
        else:
            k_fine_in, k_rail_in = None, k_mem
            v_fine_in, v_rail_in = None, v_mem

        # 1. Build 2D Morton visual quadtree for `n_fine` patches (if any!)
        fine_tree: CausalSummaryTree | None = None
        if n_fine_i > 0:
            assert k_fine_in is not None and v_fine_in is not None
            fine_tree = build_causal_tree_diff(
                k_fine_in, v_fine_in,
                info["doc_id"][:, :n_fine_i], info["event_id"][:, :n_fine_i], info["mem_valid"][:, :n_fine_i],
                n_fine=n_fine_i, page_size=tile_size_i * tile_size_i, tile_size=tile_size_i,
                branch_factor=fine_bf_i, use_first_order=use_fo_b, low_rank=low_rank_i,
            )

        # If `n_rail == 0`, delegate cleanly to the 2D Morton fine quadtree!
        if n_rail == 0 and fine_tree is not None:
            y_out, aux = _run_tree_routing_and_eval(
                q, fine_tree, tau_t, u_t, null_t, info["q_doc"], info["q_ev"], info["q_rail_pos"],
                causal_rail_mode=causal_mode_s, k_beam=fine_k_beam_i, k_open=fine_k_open_i,
                use_first_order=use_fo_b, low_rank=low_rank_i, m_bound=info["m_bound"], m_tot=m_tot,
                q_chunk_size=q_chunk_i, return_cert=return_cert_b, built_fresh=True,
                extra_graph_inps=(k_mem, v_mem),
            )
            aux["mode"] = "geometric_simplex"
            aux["b_cells"] = cones.b_cells if cones is not None else b_coarse_i * b_fine_i
            aux["mean_cone_radius"] = 0.0
            return (y_out, aux) if return_cert_b else y_out

        # 2. Build strictly causal `O(N)`-memory geometric prefix index for rail tokens (`100% ZERO-SVD`)
        assert k_rail_in is not None and v_rail_in is not None
        d_rail_in = info["doc_id"] if n_fine_i == 0 else info["doc_id"][:, n_fine_i:]
        e_rail_in = info["event_id"] if n_fine_i == 0 else info["event_id"][:, n_fine_i:]
        v_rail_val = info["mem_valid"] if n_fine_i == 0 else info["mem_valid"][:, n_fine_i:]
        rail_sv_rows, fine_sv_rows = _detect_schedule_violation_rows(info["doc_id"], info["event_id"], info["mem_valid"], n_fine_i)
        sched_bad_rows = rail_sv_rows | fine_sv_rows
        geo = build_causal_geometric_prefix_diff(
            k_rail_in, v_rail_in, d_rail_in, e_rail_in, v_rail_val,
            w_loc=wl, b_coarse=b_coarse_i, b_fine=b_fine_i, scheme=scheme_s,
            cones=cones_validated if cones_validated is not None else cones,
            use_first_order=use_fo_b, low_rank=low_rank_i,
            _cones_prevalidated=(cones_validated is not None),
        )
        c_spec = geo.cones
        bc = c_spec.b_cells
        b1 = c_spec.b_coarse
        b2 = c_spec.b_fine
        n_blk = geo.n_blk
        rail_blk = geo.rail_block
        assert rail_blk is not None
        has_null = null_t is not None

        # Raw valid-masked rail tensors `[B, K, n_rail, d]` for direct cone-token gathering
        k_rail_raw = torch.where(v_rail_val.unsqueeze(1).unsqueeze(-1), k_rail_in.double().permute(0, 2, 1, 3), 0.0)
        v_rail_raw = torch.where(v_rail_val.unsqueeze(1).unsqueeze(-1), v_rail_in.double().permute(0, 2, 1, 3), 0.0)

        # Hard working-memory cap (`m_bucket=None` uses true worst-case `n_rail` -> fixes R3-11(C)!)
        mb_est = m_bucket_i if m_bucket_i is not None else n_rail
        open_tok_est = 3 * wl + min(bc, k_open_i) * mb_est + (fine_k_open_i + 2) * tile_size_i * tile_size_i
        cand_est = bc + b1 + (fine_bf_i * (fine_k_beam_i + 2) * max(1, fine_tree.depth + 1) if fine_tree is not None else 0)
        qc_eff = _compute_hard_q_chunk(
            q_len, q_chunk_i, b, k_r, d_m, cand_width=cand_est, open_tok_width=open_tok_est,
            use_first_order=use_fo_b, low_rank=low_rank_i,
        )
        q_ranges = [(q0, min(q_len, q0 + qc_eff)) for q0 in range(0, q_len, qc_eff)]

        # Pack shared differentiable tensors for `_ChunkedSharedGradFn` (cov unpacked as <= 4 MiB shards -> R4-9 Case 3!)
        t_list: list[torch.Tensor] = [
            tau_t, null_t if has_null else u_t,
            rail_blk.k_blk, rail_blk.v_blk, k_rail_raw, v_rail_raw,
            geo.w_pre, geo.k_bar_pre, geo.v_sum_pre,
        ]
        idx_map: dict[str, int] = {
            "tau": 0, "unull": 1, "rk_blk": 2, "rv_blk": 3, "k_rail": 4, "v_rail": 5,
            "w_pre": 6, "kb_pre": 7, "v_pre": 8,
        }
        cov_span_map: dict[str, tuple[int, int]] = {}
        cov_need_map: dict[str, bool] = {}
        cov_stats_map: dict[str, Any] = {}
        cov_grid_map: dict[str, Any] = {}
        cov_offs_map: dict[str, torch.Tensor | None] = {}
        if use_fo_b and geo.cov_b_pre_shards is not None:
            st = len(t_list); t_list.extend(geo.cov_b_pre_shards)
            cov_span_map["cb_pre"] = (st, len(geo.cov_b_pre_shards))
            cov_need_map["cb_pre"] = False
            cov_grid_map["cb_pre"] = geo.cov_b_pre_grid
            cov_stats_map["cb_pre"] = _precompute_cov_shard_stats(
                geo.cov_b_pre_shards, return_cert_b, geo_grid=geo.cov_b_pre_grid, b_tot=b, k_tot=k_r, c_tot=bc,
            )
            cov_offs_map["cb_pre"] = (
                torch.tensor(geo.cov_b_pre_grid[7], dtype=torch.int64, device=dev)
                if (geo.cov_b_pre_grid is not None and geo.cov_b_pre_grid[0] > 1)
                else None
            )
        if b2 > 1 and geo.coarse_w_pre is not None and geo.coarse_k_bar_pre is not None and geo.coarse_v_sum_pre is not None:
            idx_map["cw_pre"] = len(t_list); t_list.append(geo.coarse_w_pre)
            idx_map["ckb_pre"] = len(t_list); t_list.append(geo.coarse_k_bar_pre)
            idx_map["cv_pre"] = len(t_list); t_list.append(geo.coarse_v_sum_pre)
            if use_fo_b and geo.coarse_cov_b_pre_shards is not None:
                st = len(t_list); t_list.extend(geo.coarse_cov_b_pre_shards)
                cov_span_map["ccb_pre"] = (st, len(geo.coarse_cov_b_pre_shards))
                cov_need_map["ccb_pre"] = False
                cov_grid_map["ccb_pre"] = geo.coarse_cov_b_pre_grid
                cov_stats_map["ccb_pre"] = _precompute_cov_shard_stats(
                    geo.coarse_cov_b_pre_shards, return_cert_b, geo_grid=geo.coarse_cov_b_pre_grid, b_tot=b, k_tot=k_r, c_tot=b1,
                )
                cov_offs_map["ccb_pre"] = (
                    torch.tensor(geo.coarse_cov_b_pre_grid[7], dtype=torch.int64, device=dev)
                    if (geo.coarse_cov_b_pre_grid is not None and geo.coarse_cov_b_pre_grid[0] > 1)
                    else None
                )

        fine_lvl_idx: list[dict[str, Any]] = []
        if fine_tree is not None:
            for lv in fine_tree.levels:
                fm: dict[str, Any] = {"need_cb": False, "need_ca": False}
                fm["w"] = len(t_list); t_list.append(lv.w)
                fm["kbar"] = len(t_list); t_list.append(lv.k_bar)
                fm["vsum"] = len(t_list); t_list.append(lv.v_sum)
                if use_fo_b and lv.cov_b_shards is not None:
                    st = len(t_list); t_list.extend(lv.cov_b_shards)
                    fm["cov_b_span"] = (st, len(lv.cov_b_shards))
                    fm["cov_grid"] = lv.cov_b_grid
                    fm["cov_b_stats"] = _precompute_cov_shard_stats(
                        lv.cov_b_shards, return_cert_b, node_grid=lv.cov_b_grid, b_tot=b, k_tot=k_r,
                    )
                    fm["cov_b_offs_t"] = (
                        torch.tensor(lv.cov_b_grid[5], dtype=torch.int64, device=dev)
                        if (lv.cov_b_grid is not None and lv.cov_b_grid[0] > 1)
                        else _make_offs_tensor(lv.cov_b_shards, dev)
                    )
                    if lv.cov_a_shards is not None:
                        st_a = len(t_list); t_list.extend(lv.cov_a_shards)
                        fm["cov_a_span"] = (st_a, len(lv.cov_a_shards))
                        fm["cov_a_stats"] = _precompute_cov_shard_stats(
                            lv.cov_a_shards, return_cert_b, node_grid=lv.cov_b_grid, b_tot=b, k_tot=k_r,
                        )
                        fm["cov_a_offs_t"] = fm["cov_b_offs_t"]
                fine_lvl_idx.append(fm)
            if fine_tree.pages.fine_block is not None:
                idx_map["fk_blk"] = len(t_list); t_list.append(fine_tree.pages.fine_block.k_blk)
                idx_map["fv_blk"] = len(t_list); t_list.append(fine_tree.pages.fine_block.v_blk)

        def _prepare_bwd_geo(need_sp: tuple[bool, ...]) -> None:
            for k_c, (st, ln) in cov_span_map.items():
                cov_need_map[k_c] = ln > 0 and any(need_sp[st:st + ln])
            for fm in fine_lvl_idx:
                if "cov_b_span" in fm:
                    st, ln = fm["cov_b_span"]
                    fm["need_cb"] = ln > 0 and any(need_sp[st:st + ln])
                if "cov_a_span" in fm:
                    st_a, ln_a = fm["cov_a_span"]
                    fm["need_ca"] = ln_a > 0 and any(need_sp[st_a:st_a + ln_a])

        needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, *t_list))
        qk_diff_bwd = (
            q.requires_grad or tau_t.requires_grad or rail_blk.k_blk.requires_grad or k_rail_raw.requires_grad
            or geo.k_bar_pre.requires_grad
            or (fine_tree is not None and any(lv.k_bar.requires_grad for lv in fine_tree.levels))
            or (fine_tree is not None and fine_tree.pages.fine_block is not None and fine_tree.pages.fine_block.k_blk.requires_grad)
        )
        qk_bwd_passes = (2 if qk_diff_bwd else 1) if needs_grad else 0
        fine_svd_cnt = 0 if fine_tree is None else int(fine_tree.svd_calls)
        ops_acc = {
            "max_opened_width": 0, "exact_record_evals": 0, "active_exact_record_evals": 0,
            "padded_exact_record_evals": 0, "summary_node_evals": 0,
            "boundary_opened_pages": 0, "mandatory_local_opened_blocks": 0,
            "qk_passes": 1, "qk_passes_forward": 1, "qk_passes_bwd_recompute": qk_bwd_passes,
            "qk_passes_scope": "exact_record_evaluator",
            "svd_calls": fine_svd_cnt, "svd_calls_executed": fine_svd_cnt,
            "cache_build_svd_calls": fine_svd_cnt,
            "fallback_queries": 0, "rail_fallback_queries": 0,
            "schedule_violation_queries": 0,
            "rail_schedule_violation_queries": 0, "fine_schedule_violation_queries": 0,
            "executed_exact_macs_active": 0, "executed_exact_macs_padded": 0,
            "executed_exact_macs_est": 0,
        }

        def _plan_geo_chunk(q0: int, q1: int, q_c_d: torch.Tensor, tau_d: torch.Tensor):
            """Strictly causal `O(log n_blk)` prefix ownership + cone routing + optional fine quadtree routing."""
            qd_c = info["q_doc"][:, q0:q1]
            qe_c = info["q_ev"][:, q0:q1]
            qp_c = info["q_rail_pos"][:, q0:q1]
            qc = q1 - q0

            with torch.no_grad():
                n_bnd_rail = 0
                n_loc_rail = 0
                # 1. Determine strictly causal per-query rail partition (structural endpoints -> fixes R3-7(A)!)
                if causal_mode_s in ("le", "lt"):
                    rail_possible = (qp_c >= 0) if causal_mode_s == "le" else (qp_c > 0)
                    in_range = (qp_c >= 0) & (qp_c < n_rail)
                    blk_cur = (qp_c // wl).clamp(0, n_blk - 1)
                    has_cur_blk = rail_possible & in_range
                    p_blk = torch.where(in_range, blk_cur - 1, torch.full_like(blk_cur, n_blk - 1))
                    has_p_blk = rail_possible & (p_blk >= 0)
                    p_blk_s = p_blk.clamp(0, n_blk - 1)

                    eff_hv = has_p_blk & geo.eff_has_valid.gather(1, p_blk_s)
                    eff_doc = geo.eff_doc.gather(1, p_blk_s)
                    eff_uni = eff_hv & geo.eff_is_uniform.gather(1, p_blk_s)
                    eff_clean = geo.doc_clean_up_to.gather(1, p_blk_s)
                    eff_lvb = geo.eff_last_valid_blk.gather(1, p_blk_s)
                    eff_us = geo.u_start_blk.gather(1, p_blk_s)
                    eff_ms = geo.m_start_blk.gather(1, p_blk_s)

                    doc_matches_tail = eff_hv & (eff_doc == qd_c)
                    t_idx, t_found = _lookup_doc_table(geo.doc_first_pos_keys, geo.doc_uniq_count, qd_c)
                    first_pos_q = geo.doc_first_pos_vals.gather(1, t_idx)
                    appeared_before = eff_hv & (~doc_matches_tail) & t_found & (first_pos_q < (p_blk + 1) * wl)

                    fb_q = (doc_matches_tail & (~eff_clean)) | appeared_before
                    clean_tail = doc_matches_tail & eff_clean

                    use_uni_search = clean_tail & eff_uni
                    p_safe, has_prefix = _bsearch_prefix_max_ev(geo.prefix_max_ev, eff_us, p_blk_s, qe_c, use_uni_search)
                    u_start_q = torch.where(has_prefix, eff_us, torch.full_like(eff_us, -1))

                    # Structural event-boundary cut block (independent of future `valid` -> fixes R3-7(A)!)
                    need_bcut = use_uni_search & ((~has_prefix) | (p_safe < p_blk_s))
                    bcut_lo = torch.where(has_prefix, p_safe + 1, eff_us)
                    b_cut = bcut_lo.clamp(0, n_blk - 1)
                    has_bcut = need_bcut & (bcut_lo <= p_blk_s) & (bcut_lo < n_blk) & (geo.blk_ev_min.gather(1, b_cut) <= qe_c)

                    m_blk_cand = torch.where(eff_uni, eff_ms, eff_lvb)
                    has_mblk = clean_tail & (m_blk_cand >= 0)
                    has_mblk = has_mblk & (geo.blk_ev_min.gather(1, m_blk_cand.clamp(0, n_blk - 1)) <= qe_c)
                    n_bnd_rail = int((has_mblk.to(torch.int64) + has_bcut.to(torch.int64)).sum().item())
                    n_loc_rail = int((has_cur_blk & (~fb_q)).sum().item())

                    ex_b0 = torch.where(has_mblk, m_blk_cand, torch.full_like(m_blk_cand, -1))
                    ex_b1 = torch.where(has_bcut, b_cut, torch.full_like(b_cut, -1))
                    ex_b2 = torch.where(has_cur_blk & (~fb_q), blk_cur, torch.full_like(blk_cur, -1))
                    clean_ex_ids = torch.stack((ex_b0, ex_b1, ex_b2), dim=-1)  # [B, qc, 3]
                    clean_ex_act = clean_ex_ids >= 0
                else:
                    t_idx, t_found = _lookup_doc_table(geo.doc_first_pos_keys, geo.doc_uniq_count, qd_c)
                    d_clean = t_found & geo.doc_permits_clean.gather(1, t_idx)
                    fb_q = t_found & (~d_clean)

                    m_s = geo.doc_run_m_start.gather(1, t_idx)
                    u_s = geo.doc_run_u_start.gather(1, t_idx)
                    u_e = geo.doc_run_u_end.gather(1, t_idx)
                    m_e = geo.doc_run_m_end.gather(1, t_idx)

                    has_u = d_clean & (u_s >= 0) & (u_e >= u_s)
                    p_safe, has_prefix = _bsearch_prefix_max_ev(geo.prefix_max_ev, u_s, u_e, qe_c, has_u)
                    u_start_q = torch.where(has_prefix, u_s, torch.full_like(u_s, -1))

                    # Structural event-boundary cut block (independent of future `valid` -> fixes R3-7(A)!)
                    need_bcut = has_u & ((~has_prefix) | (p_safe < u_e))
                    bcut_lo = torch.where(has_prefix, p_safe + 1, u_s)
                    b_cut = bcut_lo.clamp(0, n_blk - 1)
                    has_bcut = need_bcut & (bcut_lo <= u_e) & (bcut_lo < n_blk) & (geo.blk_ev_min.gather(1, b_cut) <= qe_c)

                    has_ms = d_clean & (m_s >= 0) & (geo.blk_ev_min.gather(1, m_s.clamp(0, n_blk - 1)) <= qe_c)
                    has_me = d_clean & (m_e >= 0) & (geo.blk_ev_min.gather(1, m_e.clamp(0, n_blk - 1)) <= qe_c)
                    n_bnd_rail = int((has_ms.to(torch.int64) + has_bcut.to(torch.int64) + has_me.to(torch.int64)).sum().item())

                    ex_b0 = torch.where(has_ms, m_s, torch.full_like(m_s, -1))
                    ex_b1 = torch.where(has_bcut, b_cut, torch.full_like(b_cut, -1))
                    ex_b2 = torch.where(has_me, m_e, torch.full_like(m_e, -1))
                    clean_ex_ids = torch.stack((ex_b0, ex_b1, ex_b2), dim=-1)  # [B, qc, 3]
                    clean_ex_act = clean_ex_ids >= 0

                n_fb_rail = int(fb_q.sum().item())
                if n_fb_rail == 0:
                    rail_ex_ids_b, rail_ex_act_b = _sort_active_ids_canonical(clean_ex_ids, clean_ex_act)
                    w_rex = int(rail_ex_act_b.sum(dim=-1).max().item()) if bool(rail_ex_act_b.any().item()) else 0
                    rail_ex_ids = rail_ex_ids_b[:, :, :w_rex].unsqueeze(1).expand(b, k_r, qc, w_rex)
                    rail_ex_act = rail_ex_act_b[:, :, :w_rex].unsqueeze(1).expand(b, k_r, qc, w_rex)
                else:
                    blk_grid = torch.arange(n_blk, dtype=torch.int64, device=dev).view(1, 1, n_blk).expand(b, qc, n_blk)
                    blk_start_pos = blk_grid * wl
                    fb_blk_ok = (
                        fb_q.unsqueeze(-1)
                        & geo.blk_has_valid.unsqueeze(1)
                        & (geo.blk_doc_min.unsqueeze(1) <= qd_c.unsqueeze(-1))
                        & (qd_c.unsqueeze(-1) <= geo.blk_doc_max.unsqueeze(1))
                        & (geo.blk_ev_min.unsqueeze(1) <= qe_c.unsqueeze(-1))
                    )
                    if causal_mode_s == "le":
                        fb_blk_ok = fb_blk_ok & (blk_start_pos <= qp_c.unsqueeze(-1))
                    elif causal_mode_s == "lt":
                        fb_blk_ok = fb_blk_ok & (blk_start_pos < qp_c.unsqueeze(-1))
                    n_bnd_rail += int(fb_blk_ok.sum().item())
                    comb_ids = torch.cat((torch.where(fb_q.unsqueeze(-1), torch.zeros_like(clean_ex_ids), clean_ex_ids), blk_grid), dim=-1)
                    comb_act = torch.cat((clean_ex_act & (~fb_q.unsqueeze(-1)), fb_blk_ok), dim=-1)
                    rail_ex_ids_b, rail_ex_act_b = _sort_active_ids_canonical(comb_ids, comb_act)
                    w_rex = int(rail_ex_act_b.sum(dim=-1).max().item()) if bool(rail_ex_act_b.any().item()) else 0
                    rail_ex_ids = rail_ex_ids_b[:, :, :w_rex].unsqueeze(1).expand(b, k_r, qc, w_rex)
                    rail_ex_act = rail_ex_act_b[:, :, :w_rex].unsqueeze(1).expand(b, k_r, qc, w_rex)

                # 2. Geometric Cone Routing at `p_safe` (1-level `B_cells` OR 2-level coarse `B_1` -> fine `B_1 * B_2`)
                has_pre_bk = (has_prefix & (~fb_q)).unsqueeze(1).expand(b, k_r, qc)
                p_safe_bk = p_safe.clamp(0, n_blk - 1).unsqueeze(1).expand(b, k_r, qc)
                u_start_bk = u_start_q.clamp(0, n_blk - 1).unsqueeze(1).expand(b, k_r, qc)

                c_sum_blk = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                c_sum_cid = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                c_sum_act = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)

                f_sum_blk = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                f_sum_cid = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                f_sum_act = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)

                open_tok_pos = torch.zeros((b, k_r, qc, 0, 0), dtype=torch.int64, device=dev)
                open_tok_act = torch.zeros((b, k_r, qc, 0, 0), dtype=torch.bool, device=dev)

                if bool(has_pre_bk.any().item()):
                    if b2 > 1 and geo.coarse_w_pre is not None:
                        c_grid = torch.arange(b1, dtype=torch.int64, device=dev).view(1, 1, 1, b1).expand(b, k_r, qc, b1)
                        p_c_e = p_safe_bk.unsqueeze(-1).expand(b, k_r, qc, b1)
                        cw = _gather_geo_prefix(geo.coarse_w_pre.detach(), p_c_e, c_grid, b1)
                        c_act = has_pre_bk.unsqueeze(-1) & (cw > 0.0)
                        ckb = _gather_geo_prefix(geo.coarse_k_bar_pre.detach(), p_c_e, c_grid, b1)
                        cklo = _gather_geo_prefix(geo.coarse_k_lo_pre.detach(), p_c_e, c_grid, b1)
                        ckhi = _gather_geo_prefix(geo.coarse_k_hi_pre.detach(), p_c_e, c_grid, b1)
                        crb = _gather_geo_prefix(geo.coarse_r_pre.detach(), p_c_e, c_grid, b1)
                        ckn = _gather_geo_prefix(geo.coarse_k_norm_max_pre.detach(), p_c_e, c_grid, b1)
                        _, c_shi, _, _ = _score_nodes_box_ball(q_c_d.detach(), tau_d.detach(), ckb, cklo, ckhi, crb, ckn, c_act)

                        kc_eff = min(k_coarse_i, b1)
                        if kc_eff > 0 and bool(c_act.any().item()):
                            exp_c_mask = _deterministic_topk_mask(c_shi, c_grid, c_act, kc_eff)
                        else:
                            exp_c_mask = torch.zeros_like(c_act)

                        c_sum_cid, c_sum_act = _sort_active_ids_canonical(c_grid, c_act & (~exp_c_mask))
                        wc_s = int(c_sum_act.sum(dim=-1).max().item()) if bool(c_sum_act.any().item()) else 0
                        c_sum_cid = c_sum_cid[..., :wc_s]
                        c_sum_act = c_sum_act[..., :wc_s]
                        c_sum_blk = p_safe_bk.unsqueeze(-1).expand(b, k_r, qc, wc_s)

                        ec_ids, ec_act = _sort_active_ids_canonical(c_grid, exp_c_mask)
                        we_c = int(ec_act.sum(dim=-1).max().item()) if bool(ec_act.any().item()) else 0
                        if we_c > 0:
                            offs_f = torch.arange(b2, dtype=torch.int64, device=dev).view(1, 1, 1, 1, b2)
                            cand_f_cid = (ec_ids[..., :we_c].unsqueeze(-1) * b2 + offs_f).reshape(b, k_r, qc, we_c * b2)
                            cand_f_mask = ec_act[..., :we_c].unsqueeze(-1).expand(b, k_r, qc, we_c, b2).reshape(b, k_r, qc, we_c * b2)
                        else:
                            cand_f_cid = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                            cand_f_mask = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                    else:
                        cand_f_cid = torch.arange(bc, dtype=torch.int64, device=dev).view(1, 1, 1, bc).expand(b, k_r, qc, bc)
                        cand_f_mask = has_pre_bk.unsqueeze(-1).expand(b, k_r, qc, bc)

                    wf_c = cand_f_cid.size(-1)
                    if wf_c > 0 and bool(cand_f_mask.any().item()):
                        p_f_e = p_safe_bk.unsqueeze(-1).expand(b, k_r, qc, wf_c)
                        fw = _gather_geo_prefix(geo.w_pre.detach(), p_f_e, cand_f_cid, bc)
                        f_act = cand_f_mask & (fw > 0.0)
                        fkb = _gather_geo_prefix(geo.k_bar_pre.detach(), p_f_e, cand_f_cid, bc)
                        fklo = _gather_geo_prefix(geo.k_lo_pre.detach(), p_f_e, cand_f_cid, bc)
                        fkhi = _gather_geo_prefix(geo.k_hi_pre.detach(), p_f_e, cand_f_cid, bc)
                        frb = _gather_geo_prefix(geo.r_pre.detach(), p_f_e, cand_f_cid, bc)
                        fkn = _gather_geo_prefix(geo.k_norm_max_pre.detach(), p_f_e, cand_f_cid, bc)
                        _, f_shi, _, _ = _score_nodes_box_ball(q_c_d.detach(), tau_d.detach(), fkb, fklo, fkhi, frb, fkn, f_act)

                        ko_eff = min(k_open_i, wf_c)
                        if ko_eff > 0 and bool(f_act.any().item()):
                            open_f_mask = _deterministic_topk_mask(f_shi, cand_f_cid, f_act, ko_eff)
                        else:
                            open_f_mask = torch.zeros_like(f_act)

                        unopen_cid, unopen_act = _sort_active_ids_canonical(cand_f_cid, f_act & (~open_f_mask))
                        w_un = int(unopen_act.sum(dim=-1).max().item()) if bool(unopen_act.any().item()) else 0
                        unopen_cid = unopen_cid[..., :w_un]
                        unopen_act = unopen_act[..., :w_un]
                        unopen_blk = p_safe_bk.unsqueeze(-1).expand(b, k_r, qc, w_un)

                        op_cid, op_act = _sort_active_ids_canonical(cand_f_cid, open_f_mask)
                        w_op = int(op_act.sum(dim=-1).max().item()) if bool(op_act.any().item()) else 0
                        op_cid = op_cid[..., :w_op]
                        op_act = op_act[..., :w_op]

                        rem_cid = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                        rem_blk = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                        rem_act = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)

                        if w_op > 0:
                            p_op = p_safe_bk.unsqueeze(-1).expand(b, k_r, qc, w_op)
                            u_op = u_start_bk.unsqueeze(-1).expand(b, k_r, qc, w_op)
                            w_op_tot = _gather_geo_prefix(geo.w_pre.detach(), p_op, op_cid, bc).to(torch.int64)
                            cum_hi = _gather_geo_prefix(geo.cum_w_global, p_op, op_cid, bc)

                            if m_bucket_i is None:
                                need_rem = torch.zeros_like(op_act)
                                open_len = torch.where(op_act, w_op_tot, torch.zeros_like(w_op_tot))
                            else:
                                need_rem = op_act & (w_op_tot > m_bucket_i)
                                cut_blk = _bsearch_smallest_cut_blk(geo.w_pre.detach(), u_op, p_op, op_cid, w_op_tot, m_bucket_i, need_rem)
                                w_cut = _gather_geo_prefix(geo.w_pre.detach(), cut_blk, op_cid, bc).to(torch.int64)
                                open_len = torch.where(need_rem, w_op_tot - w_cut, torch.where(op_act, w_op_tot, torch.zeros_like(w_op_tot)))
                                rem_has = need_rem & (w_cut > 0)
                                rem_cid = op_cid
                                rem_blk = cut_blk
                                rem_act = rem_has

                            max_l = int(open_len.max().item()) if bool(op_act.any().item()) else 0
                            if max_l > 0:
                                cell_base = geo.cell_tok_offsets.gather(2, op_cid.reshape(b, k_r, qc * w_op)).reshape(b, k_r, qc, w_op)
                                slice_lo = cell_base + (cum_hi - open_len)
                                offs_l = torch.arange(max_l, dtype=torch.int64, device=dev).view(1, 1, 1, 1, max_l)
                                open_tok_act = op_act.unsqueeze(-1) & (offs_l < open_len.unsqueeze(-1))
                                gather_idx = torch.where(open_tok_act, slice_lo.unsqueeze(-1) + offs_l, torch.zeros_like(offs_l)).clamp(0, max(0, n_rail - 1))
                                open_tok_pos = geo.sorted_rail_pos.gather(2, gather_idx.reshape(b, k_r, qc * w_op * max_l)).reshape(b, k_r, qc, w_op, max_l)

                        f_sum_blk = torch.cat((unopen_blk, rem_blk), dim=-1)
                        f_sum_cid = torch.cat((unopen_cid, rem_cid), dim=-1)
                        f_sum_act = torch.cat((unopen_act, rem_act), dim=-1)

                # 3. Optional 2D Morton Fine Visual Quadtree routing (if `n_fine > 0`)
                fine_open_ids = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                fine_open_act = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                fine_sum_levels: list[tuple[torch.Tensor, torch.Tensor]] = []
                n_bnd_fine = 0
                fb_fine_q = torch.zeros((b, qc), dtype=torch.bool, device=dev)
                if fine_tree is not None:
                    f_lv_top = fine_tree.levels[fine_tree.depth]
                    cand_ids = torch.arange(f_lv_top.n_nodes, dtype=torch.int64, device=dev).view(1, 1, 1, f_lv_top.n_nodes).expand(b, k_r, qc, f_lv_top.n_nodes)
                    cand_act = torch.ones_like(cand_ids, dtype=torch.bool)
                    for l_idx in range(fine_tree.depth, -1, -1):
                        lv = fine_tree.levels[l_idx]
                        wc = cand_ids.size(-1)
                        if wc == 0 or not bool(cand_act.any().item()):
                            z_i = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                            z_a = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                            fine_sum_levels.append((z_i, z_a))
                            cand_ids, cand_act = z_i, z_a
                            continue
                        hv = _gather_b_meta(lv.has_valid, cand_ids) & cand_act
                        du = _gather_b_meta(lv.doc_uniform, cand_ids)
                        dmin = _gather_b_meta(lv.doc_min, cand_ids)
                        dmax = _gather_b_meta(lv.doc_max, cand_ids)
                        emin = _gather_b_meta(lv.ev_min, cand_ids)
                        emax = _gather_b_meta(lv.ev_max, cand_ids)
                        qd_e = qd_c.view(b, 1, qc, 1)
                        qe_e = qe_c.view(b, 1, qc, 1)
                        full_c = hv & du & (dmin == qd_e) & (emax <= qe_e)
                        part_c = hv & (dmin <= qd_e) & (qd_e <= dmax) & (emin <= qe_e) & (~full_c)
                        if l_idx == 0:
                            part_f0 = part_c[:, 0]
                            n_bnd_fine = int(part_f0.sum().item())
                            fb_fine_q = part_f0.sum(dim=-1) > 2

                        k_exp = fine_k_open_i if l_idx == 0 else fine_k_beam_i
                        if k_exp > 0 and bool(full_c.any().item()):
                            kk = min(k_exp, wc)
                            per_c = max(1, b * k_r * qc * d_m)
                            c_step = max(1, (_WORK_MEM_BUDGET // 4) // per_c)
                            if c_step >= wc:
                                kb_c = _gather_bk_nodes(lv.k_bar.detach(), cand_ids)
                                klo_c = _gather_bk_nodes(lv.k_lo.detach(), cand_ids)
                                khi_c = _gather_bk_nodes(lv.k_hi.detach(), cand_ids)
                                rb_c = _gather_bk_nodes(lv.r_ball.detach(), cand_ids)
                                kn_c = _gather_bk_nodes(lv.k_norm_max.detach(), cand_ids)
                                _, s_hi, _, _ = _score_nodes_box_ball(q_c_d.detach(), tau_d.detach(), kb_c, klo_c, khi_c, rb_c, kn_c, full_c)
                            else:
                                shi_parts = []
                                for c0 in range(0, wc, c_step):
                                    c1 = min(wc, c0 + c_step)
                                    ci_sl = cand_ids[..., c0:c1]
                                    fc_sl = full_c[..., c0:c1]
                                    kb_c = _gather_bk_nodes(lv.k_bar.detach(), ci_sl)
                                    klo_c = _gather_bk_nodes(lv.k_lo.detach(), ci_sl)
                                    khi_c = _gather_bk_nodes(lv.k_hi.detach(), ci_sl)
                                    rb_c = _gather_bk_nodes(lv.r_ball.detach(), ci_sl)
                                    kn_c = _gather_bk_nodes(lv.k_norm_max.detach(), ci_sl)
                                    _, s_hi_sl, _, _ = _score_nodes_box_ball(q_c_d.detach(), tau_d.detach(), kb_c, klo_c, khi_c, rb_c, kn_c, fc_sl)
                                    shi_parts.append(s_hi_sl)
                                s_hi = torch.cat(shi_parts, dim=-1)
                            exp_full = _deterministic_topk_mask(s_hi, cand_ids, full_c, kk)
                        else:
                            exp_full = torch.zeros_like(full_c)

                        s_ids, s_act = _sort_active_ids_canonical(cand_ids, full_c & (~exp_full))
                        ws = int(s_act.sum(dim=-1).max().item()) if bool(s_act.any().item()) else 0
                        fine_sum_levels.append((s_ids[..., :ws], s_act[..., :ws]))

                        e_ids, e_act = _sort_active_ids_canonical(cand_ids, part_c | exp_full)
                        we = int(e_act.sum(dim=-1).max().item()) if bool(e_act.any().item()) else 0
                        e_ids, e_act = e_ids[..., :we], e_act[..., :we]
                        if l_idx > 0:
                            if we == 0:
                                cand_ids = torch.zeros((b, k_r, qc, 0), dtype=torch.int64, device=dev)
                                cand_act = torch.zeros((b, k_r, qc, 0), dtype=torch.bool, device=dev)
                            else:
                                bf_f = fine_bf_i
                                c_st = lv.child_start[e_ids]
                                c_ct = lv.child_count[e_ids]
                                offs = torch.arange(bf_f, dtype=torch.int64, device=dev).view(1, 1, 1, 1, bf_f)
                                cand_ids = (c_st.unsqueeze(-1) + offs).reshape(b, k_r, qc, we * bf_f)
                                cand_act = (e_act.unsqueeze(-1) & (offs < c_ct.unsqueeze(-1))).reshape(b, k_r, qc, we * bf_f)
                                cand_ids = torch.where(cand_act, cand_ids, torch.zeros_like(cand_ids))
                        else:
                            fine_open_ids, fine_open_act = e_ids, e_act
                    fine_sum_levels.reverse()

            return {
                "qd_c": qd_c, "qe_c": qe_c, "qp_c": qp_c,
                "n_fb": int((fb_q | fb_fine_q).sum().item()),
                "n_rfb": n_fb_rail,
                "n_sv": int(sched_bad_rows.sum().item()) * qc,
                "n_rsv": int(rail_sv_rows.sum().item()) * qc,
                "n_fsv": int(fine_sv_rows.sum().item()) * qc,
                "n_bnd": n_bnd_rail + n_bnd_fine,
                "n_loc": n_loc_rail,
                "rail_ex_ids": rail_ex_ids, "rail_ex_act": rail_ex_act,
                "c_sum_blk": c_sum_blk, "c_sum_cid": c_sum_cid, "c_sum_act": c_sum_act,
                "f_sum_blk": f_sum_blk, "f_sum_cid": f_sum_cid, "f_sum_act": f_sum_act,
                "open_tok_pos": open_tok_pos, "open_tok_act": open_tok_act,
                "fine_open_ids": fine_open_ids, "fine_open_act": fine_open_act,
                "fine_sum_levels": fine_sum_levels,
            }

        def _eval_or_bwd_geo_subchunk(
            q0_abs: int, q_c_sub: torch.Tensor,
            tau_c: torch.Tensor, unull_c: torch.Tensor,
            qd_s: torch.Tensor, qe_s: torch.Tensor, qp_s: torch.Tensor,
            r_ids: torch.Tensor, r_act: torch.Tensor,
            ot_pos: torch.Tensor, ot_act: torch.Tensor,
            f_open_ids: torch.Tensor, f_open_act: torch.Tensor,
            f_sum_blk: torch.Tensor, f_sum_cid: torch.Tensor, f_sum_act: torch.Tensor,
            c_sum_blk: torch.Tensor, c_sum_cid: torch.Tensor, c_sum_act: torch.Tensor,
            fine_sum_lv: list[tuple[torch.Tensor, torch.Tensor]],
            sp: tuple[torch.Tensor, ...],
            need_c: bool, ops: dict[str, int] | None,
            *,
            bwd_mode: bool,
            g_y_sub: torch.Tensor | None = None,
            need_q: bool = False,
            need_sp: tuple[bool, ...] = (),
            grad_q: torch.Tensor | None = None,
            grad_sp: list[torch.Tensor | None] | None = None,
        ):
            qc_s = q_c_sub.size(1)
            q_c_d = q_c_sub.double().permute(0, 2, 1, 3)
            tau_d = tau_c.double().view(1, k_r, 1, 1)
            unull_d = unull_c.double().view(1, k_r, 1)
            u_d_c = torch.ones_like(unull_d) if has_null else unull_d
            nl_d_c = unull_d if has_null else None

            req_inps: list[torch.Tensor] = []
            req_tags: list[tuple[str, Any]] = []
            if bwd_mode:
                if need_q:
                    req_inps.append(q_c_sub); req_tags.append(("q", None))
                if need_sp[0]:
                    req_inps.append(tau_c); req_tags.append(("param", 0))
                if need_sp[1]:
                    req_inps.append(unull_c); req_tags.append(("param", 1))

            # Exact Part A: Local / boundary / fallback rail blocks (budgeted <= 16 MiB -> R2-11!)
            leaf_parts: list[dict[str, torch.Tensor]] = []
            leaf_compacts: list[dict[str, Any]] = []
            act_evals_tot = 0
            pad_evals_tot = 0
            if r_ids.size(-1) > 0 and bool(r_act.any().item()):
                r_part, a_r, p_r = _eval_seg_block_budgeted(
                    q_c_d, tau_d, rail_blk, r_ids, r_act, qd_s, qe_s, qp_s, causal_mode_s,
                    seg_name="rail",
                    compact_out=leaf_compacts if bwd_mode else None,
                    need_k=need_sp[2] if bwd_mode else False,
                    need_v=need_sp[3] if bwd_mode else False,
                    k_src=sp[2], v_src=sp[3],
                )
                act_evals_tot += a_r
                pad_evals_tot += p_r
                leaf_parts.append(r_part)

            # Exact Part B: Opened geometric cone tokens (BOTH `w_op` AND inner `l_m` sliced <= 4 MiB -> R3-11(C)!)
            if ot_pos.size(-1) > 0 and ot_pos.size(-2) > 0 and bool(ot_act.any().item()):
                w_op, l_m = ot_pos.size(-2), ot_pos.size(-1)
                act_evals_tot += int(ot_act.sum().item())
                pad_evals_tot += b * k_r * qc_s * w_op * l_m
                l_step = 1 << max(0, int(math.log2(max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * qc_s * d_m)))))
                if m_bucket_i is not None:
                    l_bound = min(l_step, m_bucket_i)
                    wop_step = 1 << max(0, int(math.log2(max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * qc_s * l_bound * d_m)))))
                else:
                    wop_step = 1
                cone_acc: dict[str, torch.Tensor] | None = None
                for w0 in range(0, w_op, wop_step):
                    w1 = min(w_op, w0 + wop_step)
                    ws = w1 - w0
                    for l0 in range(0, l_m, l_step):
                        l1 = min(l_m, l0 + l_step)
                        ls = l1 - l0
                        pos_sl = ot_pos[..., w0:w1, l0:l1]
                        act_sl = ot_act[..., w0:w1, l0:l1]
                        flat_p = pos_sl.reshape(b, k_r, qc_s * ws * ls).unsqueeze(-1).expand(b, k_r, qc_s * ws * ls, d_m)
                        if bwd_mode:
                            kt_loc = sp[4].detach().gather(2, flat_p).reshape(b, k_r, qc_s, ws, ls, d_m).requires_grad_(need_sp[4])
                            vt_loc = sp[5].detach().gather(2, flat_p).reshape(b, k_r, qc_s, ws, ls, d_m).requires_grad_(need_sp[5])
                            if need_sp[4]:
                                req_inps.append(kt_loc); req_tags.append(("tok", (4, pos_sl, act_sl)))
                            if need_sp[5]:
                                req_inps.append(vt_loc); req_tags.append(("tok", (5, pos_sl, act_sl)))
                        else:
                            kt_loc = sp[4].gather(2, flat_p).reshape(b, k_r, qc_s, ws, ls, d_m)
                            vt_loc = sp[5].gather(2, flat_p).reshape(b, k_r, qc_s, ws, ls, d_m)
                        c_part = _eval_opened_cone_tokens_exact(q_c_d, tau_d, kt_loc, vt_loc, act_sl)
                        cone_acc = c_part if cone_acc is None else _merge_two_exact_parts(cone_acc, c_part)
                assert cone_acc is not None
                leaf_parts.append(cone_acc)

            # Exact Part C: Opened 2D Morton fine visual leaves (budgeted <= 16 MiB -> R2-11!)
            if fine_tree is not None and fine_tree.pages.fine_block is not None:
                if f_open_ids.size(-1) > 0 and bool(f_open_act.any().item()):
                    fb_blk = fine_tree.pages.fine_block
                    fk_i, fv_i = idx_map["fk_blk"], idx_map["fv_blk"]
                    f_part, a_f, p_f = _eval_seg_block_budgeted(
                        q_c_d, tau_d, fb_blk, f_open_ids, f_open_act, qd_s, qe_s, qp_s, causal_mode_s,
                        seg_name="fine",
                        compact_out=leaf_compacts if bwd_mode else None,
                        need_k=need_sp[fk_i] if bwd_mode else False,
                        need_v=need_sp[fv_i] if bwd_mode else False,
                        k_src=sp[fk_i], v_src=sp[fv_i],
                    )
                    act_evals_tot += a_f
                    pad_evals_tot += p_f
                    leaf_parts.append(f_part)

            if bwd_mode:
                for lc in leaf_compacts:
                    k_i = idx_map["fk_blk"] if lc["seg"] == "fine" else 2
                    v_i = idx_map["fv_blk"] if lc["seg"] == "fine" else 3
                    if need_sp[k_i]:
                        req_inps.append(lc["k_loc"]); req_tags.append(("blk", (k_i, lc["ids"], lc["act"])))
                    if need_sp[v_i]:
                        req_inps.append(lc["v_loc"]); req_tags.append(("blk", (v_i, lc["ids"], lc["act"])))

            if not leaf_parts:
                z0 = torch.zeros((b, k_r, qc_s), dtype=torch.float64, device=dev)
                f0 = torch.zeros((b, k_r, qc_s), dtype=torch.bool, device=dev)
                exact_res = {
                    "shift": z0, "z_open": z0, "num_open": torch.zeros((b, k_r, qc_s, d_m), dtype=torch.float64, device=dev),
                    "has_vis": f0, "v_norm_max": z0, "k_norm_max": z0, "score_nonfin": f0, "vis_cnt": z0,
                }
            else:
                exact_res = leaf_parts[0]
                for lp in leaf_parts[1:]:
                    exact_res = _merge_two_exact_parts(exact_res, lp)

            # Gather ONLY O(d) summaries + explicit `sum_valid` (R3-2), compact ONCE (R3-7(B)), contract cov <= 4 MiB (R4-9!)
            sa_l, sw_l, skb_l, sv_l, sklo_l, skhi_l, srb_l, svn_l, skn_l, sval_l, seta_l = [], [], [], [], [], [], [], [], [], [], []
            cov_specs: list[tuple[str, int, int, Any]] = []
            off_cur = 0
            r_eff = min(low_rank_i, d_m) if (use_fo_b and low_rank_i is not None) else d_m
            is_lr = use_fo_b and (low_rank_i is not None) and (low_rank_i < d_m)

            def _append_geo_od(
                s_blk: torch.Tensor, s_cid: torch.Tensor, s_act: torch.Tensor, c_tot: int,
                w_i: int, kb_i: int, v_i: int, cb_key: str | None,
                klo_t: torch.Tensor, khi_t: torch.Tensor, rb_t: torch.Tensor,
                vn_t: torch.Tensor, kn_t: torch.Tensor, val_t: torch.Tensor, eta_t: torch.Tensor | None,
                bases_t: torch.Tensor | None, anchors_t: torch.Tensor, cov_a_pre_t: torch.Tensor | None,
            ):
                nonlocal off_cur
                w_g = s_cid.size(-1)
                if w_g == 0 or not bool(s_act.any().item()):
                    return
                if bwd_mode:
                    sw = _gather_geo_prefix(sp[w_i].detach(), s_blk, s_cid, c_tot).requires_grad_(need_sp[w_i])
                    skb = _gather_geo_prefix(sp[kb_i].detach(), s_blk, s_cid, c_tot).requires_grad_(need_sp[kb_i])
                    svs = _gather_geo_prefix(sp[v_i].detach(), s_blk, s_cid, c_tot).requires_grad_(need_sp[v_i])
                    for idx_g, lt in ((w_i, sw), (kb_i, skb), (v_i, svs)):
                        if need_sp[idx_g]:
                            req_inps.append(lt); req_tags.append(("geo", (idx_g, s_blk, s_cid, s_act)))
                else:
                    sw = _gather_geo_prefix(sp[w_i], s_blk, s_cid, c_tot)
                    skb = _gather_geo_prefix(sp[kb_i], s_blk, s_cid, c_tot)
                    svs = _gather_geo_prefix(sp[v_i], s_blk, s_cid, c_tot)
                sa_l.append(s_act); sw_l.append(sw); skb_l.append(skb); sv_l.append(svs)
                sklo_l.append(_gather_geo_prefix(klo_t.detach(), s_blk, s_cid, c_tot))
                skhi_l.append(_gather_geo_prefix(khi_t.detach(), s_blk, s_cid, c_tot))
                srb_l.append(_gather_geo_prefix(rb_t.detach(), s_blk, s_cid, c_tot))
                svn_l.append(_gather_geo_prefix(vn_t.detach(), s_blk, s_cid, c_tot))
                skn_l.append(_gather_geo_prefix(kn_t.detach(), s_blk, s_cid, c_tot))
                sval_l.append(_gather_geo_prefix(val_t.detach(), s_blk, s_cid, c_tot))
                if eta_t is not None:
                    seta_l.append(_gather_geo_prefix(eta_t.detach(), s_blk, s_cid, c_tot))
                cb_span = cov_span_map.get(cb_key, (0, 0)) if (use_fo_b and cb_key is not None) else (0, 0)
                cb_st = cov_stats_map.get(cb_key) if (use_fo_b and cb_key is not None) else None
                cb_gr = cov_grid_map.get(cb_key) if (use_fo_b and cb_key is not None) else None
                cb_ot = cov_offs_map.get(cb_key) if (use_fo_b and cb_key is not None) else None
                b_proj_lr: torch.Tensor | None = None
                anc_lr: torch.Tensor | None = None
                if is_lr:
                    if bases_t is not None:
                        b_proj_lr = bases_t[:, :, :r_eff]
                    elif cov_a_pre_t is not None:
                        b_proj_lr = cov_a_pre_t.reshape(c_tot, d_m, r_eff)
                    else:
                        anc_lr = anchors_t
                cov_specs.append(("geo", off_cur, w_g, (cb_key, cb_span, cb_st, cb_gr, cb_ot, b_proj_lr, anc_lr, r_eff if is_lr else 0, s_blk, s_cid, c_tot)))
                off_cur += w_g

            _append_geo_od(
                f_sum_blk, f_sum_cid, f_sum_act, bc,
                6, 7, 8, "cb_pre", geo.k_lo_pre, geo.k_hi_pre, geo.r_pre,
                geo.v_norm_max_pre, geo.k_norm_max_pre, geo.summary_valid_pre, geo.cov_eta_pre,
                c_spec.cell_bases, c_spec.cell_anchors, geo.cov_a_pre,
            )
            if b2 > 1 and "cw_pre" in idx_map and geo.coarse_k_lo_pre is not None and geo.coarse_summary_valid_pre is not None:
                _append_geo_od(
                    c_sum_blk, c_sum_cid, c_sum_act, b1,
                    idx_map["cw_pre"], idx_map["ckb_pre"], idx_map["cv_pre"],
                    "ccb_pre" if "ccb_pre" in cov_span_map else None,
                    geo.coarse_k_lo_pre, geo.coarse_k_hi_pre, geo.coarse_r_pre,
                    geo.coarse_v_norm_max_pre, geo.coarse_k_norm_max_pre, geo.coarse_summary_valid_pre,
                    geo.coarse_cov_eta_pre, c_spec.coarse_bases, c_spec.coarse_anchors, geo.coarse_cov_a_pre,
                )

            if fine_tree is not None:
                for l_idx, (s_ids, s_act) in enumerate(fine_sum_lv):
                    w_g = s_ids.size(-1)
                    if w_g == 0 or not bool(s_act.any().item()):
                        continue
                    lv = fine_tree.levels[l_idx]
                    fm = fine_lvl_idx[l_idx]
                    if bwd_mode:
                        sw = _gather_bk_nodes(sp[fm["w"]].detach(), s_ids).requires_grad_(need_sp[fm["w"]])
                        skb = _gather_bk_nodes(sp[fm["kbar"]].detach(), s_ids).requires_grad_(need_sp[fm["kbar"]])
                        svs = _gather_bk_nodes(sp[fm["vsum"]].detach(), s_ids).requires_grad_(need_sp[fm["vsum"]])
                        for knm, lt in (("w", sw), ("kbar", skb), ("vsum", svs)):
                            if need_sp[fm[knm]]:
                                req_inps.append(lt); req_tags.append(("fnode", (fm[knm], s_ids, s_act)))
                    else:
                        sw = _gather_bk_nodes(sp[fm["w"]], s_ids)
                        skb = _gather_bk_nodes(sp[fm["kbar"]], s_ids)
                        svs = _gather_bk_nodes(sp[fm["vsum"]], s_ids)
                    sa_l.append(s_act); sw_l.append(sw); skb_l.append(skb); sv_l.append(svs)
                    sklo_l.append(_gather_bk_nodes(lv.k_lo.detach(), s_ids))
                    skhi_l.append(_gather_bk_nodes(lv.k_hi.detach(), s_ids))
                    srb_l.append(_gather_bk_nodes(lv.r_ball.detach(), s_ids))
                    svn_l.append(_gather_bk_nodes(lv.v_norm_max.detach(), s_ids))
                    skn_l.append(_gather_bk_nodes(lv.k_norm_max.detach(), s_ids))
                    sval_l.append(torch.ones_like(s_act))
                    if lv.cov_eta is not None:
                        seta_l.append(_gather_bk_nodes(lv.cov_eta.detach(), s_ids))
                    cb_span = fm.get("cov_b_span", (0, 0)) if use_fo_b else (0, 0)
                    ca_span = fm.get("cov_a_span", (0, 0)) if use_fo_b else (0, 0)
                    cov_specs.append(("fnode", off_cur, w_g, (fm, cb_span, ca_span, fm.get("cov_grid"), fm.get("cov_b_stats"), fm.get("cov_a_stats"), fm.get("cov_b_offs_t"), fm.get("cov_a_offs_t"), s_ids)))
                    off_cur += w_g

            if ops is not None:
                ops["max_opened_width"] = max(ops["max_opened_width"], int(r_ids.size(-1) + ot_pos.size(-2)))
                ops["exact_record_evals"] += act_evals_tot
                ops["active_exact_record_evals"] += act_evals_tot
                ops["padded_exact_record_evals"] += pad_evals_tot
                ops["summary_node_evals"] += sum(int(x.sum().item()) for x in sa_l)
                ops["executed_exact_macs_active"] += 2 * act_evals_tot * d_m
                ops["executed_exact_macs_padded"] += 2 * pad_evals_tot * d_m
                ops["executed_exact_macs_est"] += 2 * pad_evals_tot * d_m

            sum_fo_c: torch.Tensor | None = None
            sum_val_c: torch.Tensor | None = None
            sum_fo_bf_c: torch.Tensor | None = None
            sum_fo_af_c: torch.Tensor | None = None
            fo_r_dim = r_eff
            fo_has_a = is_lr
            if sa_l:
                sum_act_all = torch.cat(sa_l, dim=-1)
                sum_w_all = torch.cat(sw_l, dim=-1)
                s_act_nz = sum_act_all & (sum_w_all.detach() > 0.0)
                max_act = int(s_act_nz.sum(dim=-1).max().item())
            else:
                max_act = 0

            if max_act > 0:
                w_tot = off_cur
                perm = torch.argsort((~s_act_nz).to(torch.int8), dim=-1, stable=True)[..., :max_act]
                perm_d = perm.unsqueeze(-1).expand(b, k_r, qc_s, max_act, d_m)
                sum_act = s_act_nz.gather(-1, perm)
                sum_w = sum_w_all.gather(-1, perm)
                sum_kb = torch.cat(skb_l, dim=-2).gather(-2, perm_d)
                sum_v = torch.cat(sv_l, dim=-2).gather(-2, perm_d)
                sum_klo = torch.cat(sklo_l, dim=-2).gather(-2, perm_d)
                sum_khi = torch.cat(skhi_l, dim=-2).gather(-2, perm_d)
                sum_rb = torch.cat(srb_l, dim=-1).gather(-1, perm)
                sum_vn = torch.cat(svn_l, dim=-1).gather(-1, perm)
                sum_kn = torch.cat(skn_l, dim=-1).gather(-1, perm)
                sum_val_c = torch.cat(sval_l, dim=-1).gather(-1, perm)
                sum_eta = torch.cat(seta_l, dim=-1).gather(-1, perm) if seta_l else None

                sum_sc, _, sum_d, sum_nf = _score_nodes_box_ball(
                    q_c_d, tau_d, sum_kb, sum_klo, sum_khi, sum_rb, sum_kn, sum_act,
                )

                if use_fo_b and any((sp_i[3][1][1] > 0) for sp_i in cov_specs):
                    s_act_fo = sum_act & (~sum_nf) & sum_val_c
                    if torch.is_grad_enabled() and q_c_d.requires_grad:
                        q_comp_fo = _CanonicalBroadcast1DFn.apply(q_c_d, s_act_fo)
                    else:
                        q_comp_fo = q_c_d.unsqueeze(-2).expand(b, k_r, qc_s, max_act, d_m)
                    q_orig_fo = torch.zeros((b, k_r, qc_s, w_tot, d_m), dtype=torch.float64, device=dev)
                    q_orig_fo = q_orig_fo.scatter(-2, perm_d, torch.where(s_act_fo.unsqueeze(-1), q_comp_fo, torch.zeros_like(q_comp_fo)))
                    act_orig_fo = torch.zeros((b, k_r, qc_s, w_tot), dtype=torch.bool, device=dev)
                    act_orig_fo = act_orig_fo.scatter(-1, perm, s_act_fo)
                    q_g_list = torch.split(q_orig_fo, [g[2] for g in cov_specs], dim=-2)
                    fo_parts: list[torch.Tensor] = []
                    inv_parts: list[torch.Tensor] = []
                    bf_parts: list[torch.Tensor] = []
                    af_parts: list[torch.Tensor] = []
                    want_frob = (not bwd_mode) and need_c
                    for q_g, (g_kind, g_off, g_w, g_meta) in zip(q_g_list, cov_specs):
                        a_g = act_orig_fo[..., g_off:g_off + g_w]
                        if g_kind == "geo":
                            cb_key, cb_span, cb_st, cb_gr, cb_ot, b_proj, anc_lr, r_lr, s_blk, s_cid, c_tot = g_meta
                            if cb_span[1] > 0:
                                cb_sh = _ContiguousShardView(sp, cb_span[0], cb_span[1])
                                fo_g, inv_g, bf_g, af_g = _contract_geo_cov_budgeted(
                                    q_g, tau_d, cb_sh, b_proj, s_blk, s_cid, a_g, c_tot,
                                    bwd_mode=bwd_mode,
                                    need_cb=(cov_need_map.get(cb_key, False) if (bwd_mode and cb_key is not None) else False),
                                    need_frob=want_frob, cb_stats=cb_st,
                                    cb_sp_span=cb_span,
                                    cov_grid=cb_gr, blk_offs_t=cb_ot,
                                    anchors_lr=anc_lr, r_eff_lr=r_lr,
                                    req_inps=req_inps if bwd_mode else None,
                                    req_tags=req_tags if bwd_mode else None,
                                )
                            else:
                                fo_g = torch.zeros((b, k_r, qc_s, g_w, d_m), dtype=torch.float64, device=dev)
                                inv_g = torch.zeros((b, k_r, qc_s, g_w), dtype=torch.bool, device=dev)
                                bf_g = torch.zeros((b, k_r, qc_s, g_w), dtype=torch.float64, device=dev) if want_frob else None
                                af_g = torch.ones((b, k_r, qc_s, g_w), dtype=torch.float64, device=dev) if want_frob else None
                        else:
                            fm, cb_span, ca_span, f_grid, cb_st, ca_st, cb_ot, ca_ot, s_ids = g_meta
                            if cb_span[1] > 0:
                                cb_sh = _ContiguousShardView(sp, cb_span[0], cb_span[1])
                                ca_sh = _ContiguousShardView(sp, ca_span[0], ca_span[1]) if ca_span[1] > 0 else None
                                fo_g, inv_g, bf_g, af_g = _contract_node_cov_budgeted(
                                    q_g, tau_d, cb_sh, ca_sh, s_ids, a_g,
                                    bwd_mode=bwd_mode,
                                    need_cb=(fm["need_cb"] if bwd_mode else False),
                                    need_ca=(fm["need_ca"] if bwd_mode else False),
                                    need_frob=want_frob, cb_stats=cb_st, ca_stats=ca_st,
                                    cb_sp_span=cb_span, ca_sp_span=ca_span, node_grid=f_grid,
                                    cb_offs_t=cb_ot, ca_offs_t=ca_ot,
                                    req_inps=req_inps if bwd_mode else None,
                                    req_tags=req_tags if bwd_mode else None,
                                    tag_kind="fnode_sh",
                                )
                            else:
                                fo_g = torch.zeros((b, k_r, qc_s, g_w, d_m), dtype=torch.float64, device=dev)
                                inv_g = torch.zeros((b, k_r, qc_s, g_w), dtype=torch.bool, device=dev)
                                bf_g = torch.zeros((b, k_r, qc_s, g_w), dtype=torch.float64, device=dev) if want_frob else None
                                af_g = torch.ones((b, k_r, qc_s, g_w), dtype=torch.float64, device=dev) if want_frob else None
                        fo_parts.append(fo_g); inv_parts.append(inv_g)
                        if want_frob and bf_g is not None and af_g is not None:
                            bf_parts.append(bf_g); af_parts.append(af_g)
                    fo_all = fo_parts[0] if len(fo_parts) == 1 else torch.cat(fo_parts, dim=-2)
                    inv_all = inv_parts[0] if len(inv_parts) == 1 else torch.cat(inv_parts, dim=-1)
                    sum_fo_c = fo_all.gather(-2, perm_d)
                    sum_val_c = sum_val_c & (~inv_all.gather(-1, perm))
                    if want_frob and bf_parts:
                        bf_all = bf_parts[0] if len(bf_parts) == 1 else torch.cat(bf_parts, dim=-1)
                        af_all = af_parts[0] if len(af_parts) == 1 else torch.cat(af_parts, dim=-1)
                        sum_fo_bf_c = bf_all.gather(-1, perm)
                        sum_fo_af_c = af_all.gather(-1, perm)
            else:
                z0 = torch.zeros((b, k_r, qc_s, 0), dtype=torch.float64, device=dev)
                sum_act = torch.zeros((b, k_r, qc_s, 0), dtype=torch.bool, device=dev)
                sum_w = sum_sc = sum_d = sum_vn = sum_kn = z0
                sum_v = torch.zeros((b, k_r, qc_s, 0, d_m), dtype=torch.float64, device=dev)
                sum_nf = sum_act
                sum_eta = None

            y_bkqd, cs_c, cr_c = _assemble_log_domain_output_and_cert(
                q_c_d, tau_d, u_d_c, nl_d_c, exact_res,
                sum_act, sum_w, sum_sc, sum_d, sum_v, sum_vn, sum_kn, sum_nf, None, None, sum_eta,
                use_first_order=use_fo_b, out_dtype=q.dtype,
                m_bound=info["m_bound"], m_tot=m_tot, need_cert=need_c,
                sum_fo_vec=sum_fo_c, sum_valid=sum_val_c,
                sum_fo_b_frob=sum_fo_bf_c, sum_fo_a_frob=sum_fo_af_c,
                sum_fo_r_dim=fo_r_dim, sum_fo_has_a=fo_has_a,
                raise_on_unsafe=(not bwd_mode) and (not return_cert_b),
            )
            y_sub = y_bkqd.permute(0, 2, 1, 3)

            if not bwd_mode:
                return y_sub, cs_c, cr_c

            if not req_inps or not y_sub.requires_grad or grad_sp is None or g_y_sub is None:
                return None, None, None
            grads = torch.autograd.grad(y_sub, req_inps, g_y_sub, allow_unused=True)
            with torch.no_grad():
                for g_t, (kind, meta_t) in zip(grads, req_tags):
                    if g_t is None:
                        continue
                    if kind == "q" and grad_q is not None:
                        grad_q[:, q0_abs:q0_abs + qc_s].copy_(g_t)
                    elif kind == "param" and grad_sp[meta_t] is not None:
                        grad_sp[meta_t].add_(g_t)
                    elif kind == "blk":
                        sp_i, b_ids, b_act = meta_t
                        _scatter_blk_grads(grad_sp[sp_i], g_t, b_ids, b_act)
                    elif kind == "tok":
                        sp_i, t_pos, t_act = meta_t
                        gb = grad_sp[sp_i]
                        if gb is not None:
                            bi, ki, qi, wi, li = torch.nonzero(t_act, as_tuple=True)
                            if bi.numel() > 0:
                                pi = t_pos[bi, ki, qi, wi, li]
                                gb.index_put_((bi, ki, pi), g_t[bi, ki, qi, wi, li], accumulate=True)
                    elif kind == "geo":
                        sp_i, s_blk, s_cid, s_act = meta_t
                        _scatter_geo_prefix_grads(grad_sp[sp_i], g_t, s_blk, s_cid, s_act)
                    elif kind == "geo_sh":
                        sp_st, sp_ln, c_grid, s_blk, s_cid, s_act, b_offs_t, batch_t, kt, b_rel, k_rel = meta_t
                        _scatter_sharded_geo_grads(
                            grad_sp, sp_st, sp_ln, c_grid, g_t, s_blk, s_cid, s_act,
                            blk_offs_t=b_offs_t, batch_t=batch_t, kt=kt, b_rel=b_rel, k_rel=k_rel,
                        )
                    elif kind == "fnode":
                        sp_i, s_ids, s_act = meta_t
                        _scatter_node_grads(grad_sp[sp_i], g_t, s_ids, s_act)
                    elif kind == "fnode_sh":
                        sp_st, sp_ln, n_grid, s_ids, s_act, o_t, bt, kt, b_rel, k_rel = meta_t
                        _scatter_sharded_node_grads(
                            grad_sp, sp_st, sp_ln, n_grid, g_t, s_ids, s_act,
                            offs_t=o_t, bt=bt, kt=kt, b_rel=b_rel, k_rel=k_rel,
                        )
            return None, None, None

        def _eval_or_bwd_geo_chunk(
            q0: int, q1: int, q_c: torch.Tensor, sp: tuple[torch.Tensor, ...],
            need_c: bool, ops: dict[str, int] | None,
            *,
            bwd_mode: bool = False,
            g_y_c: torch.Tensor | None = None,
            need_q: bool = False,
            need_sp: tuple[bool, ...] = (),
            grad_q: torch.Tensor | None = None,
            grad_sp: list[torch.Tensor | None] | None = None,
        ):
            qc = q1 - q0
            q_c_d0 = q_c.detach().double().permute(0, 2, 1, 3)
            tau_d0 = sp[0].detach().double().view(1, k_r, 1, 1)
            rt = _plan_geo_chunk(q0, q1, q_c_d0, tau_d0)
            if ops is not None:
                ops["fallback_queries"] += int(rt["n_fb"])
                ops["rail_fallback_queries"] += int(rt["n_rfb"])
                ops["schedule_violation_queries"] += int(rt["n_sv"])
                ops["rail_schedule_violation_queries"] += int(rt["n_rsv"])
                ops["fine_schedule_violation_queries"] += int(rt["n_fsv"])
                ops["boundary_opened_pages"] += int(rt["n_bnd"])
                ops["mandatory_local_opened_blocks"] += int(rt["n_loc"])

            w_sum_tot = (
                rt["f_sum_cid"].size(-1)
                + rt["c_sum_cid"].size(-1)
                + sum(si.size(-1) for si, _ in rt["fine_sum_levels"])
            )
            sub_qc = max(1, (_WORK_MEM_BUDGET // 4) // max(1, b * k_r * max(1, w_sum_tot) * d_m))
            if not bwd_mode and sub_qc >= qc:
                return _eval_or_bwd_geo_subchunk(
                    q0, q_c, sp[0], sp[1], rt["qd_c"], rt["qe_c"], rt["qp_c"],
                    rt["rail_ex_ids"], rt["rail_ex_act"],
                    rt["open_tok_pos"], rt["open_tok_act"],
                    rt["fine_open_ids"], rt["fine_open_act"],
                    rt["f_sum_blk"], rt["f_sum_cid"], rt["f_sum_act"],
                    rt["c_sum_blk"], rt["c_sum_cid"], rt["c_sum_act"],
                    rt["fine_sum_levels"], sp, need_c, ops, bwd_mode=False,
                )

            y_ps, cs_ps, cr_ps = [], [], []
            for s0 in range(0, qc, sub_qc):
                s1 = min(qc, s0 + sub_qc)
                q_sub = (q_c[:, s0:s1].detach().requires_grad_(need_q) if sub_qc < qc else q_c) if bwd_mode else q_c[:, s0:s1]
                tau_c = sp[0].detach().requires_grad_(need_sp[0]) if bwd_mode else sp[0]
                unull_c = sp[1].detach().requires_grad_(need_sp[1]) if bwd_mode else sp[1]
                sl_fsum = [(si[:, :, s0:s1], sa[:, :, s0:s1]) for si, sa in rt["fine_sum_levels"]] if sub_qc < qc else rt["fine_sum_levels"]
                ys, cs_s, cr_s = _eval_or_bwd_geo_subchunk(
                    q0 + s0, q_sub, tau_c, unull_c,
                    rt["qd_c"][:, s0:s1], rt["qe_c"][:, s0:s1], rt["qp_c"][:, s0:s1],
                    rt["rail_ex_ids"][:, :, s0:s1], rt["rail_ex_act"][:, :, s0:s1],
                    rt["open_tok_pos"][:, :, s0:s1], rt["open_tok_act"][:, :, s0:s1],
                    rt["fine_open_ids"][:, :, s0:s1], rt["fine_open_act"][:, :, s0:s1],
                    rt["f_sum_blk"][:, :, s0:s1], rt["f_sum_cid"][:, :, s0:s1], rt["f_sum_act"][:, :, s0:s1],
                    rt["c_sum_blk"][:, :, s0:s1], rt["c_sum_cid"][:, :, s0:s1], rt["c_sum_act"][:, :, s0:s1],
                    sl_fsum, sp, need_c, ops, bwd_mode=bwd_mode,
                    g_y_sub=(None if g_y_c is None else g_y_c[:, s0:s1]),
                    need_q=need_q, need_sp=need_sp, grad_q=grad_q, grad_sp=grad_sp,
                )
                if not bwd_mode and ys is not None:
                    y_ps.append(ys)
                    if need_c and cs_s is not None and cr_s is not None:
                        cs_ps.append(cs_s); cr_ps.append(cr_s)
            if bwd_mode:
                return None, None, None
            return (
                y_ps[0] if len(y_ps) == 1 else torch.cat(y_ps, dim=1),
                (cs_ps[0] if len(cs_ps) == 1 else torch.cat(cs_ps, dim=2)) if cs_ps else None,
                (cr_ps[0] if len(cr_ps) == 1 else torch.cat(cr_ps, dim=2)) if cr_ps else None,
            )

        def _eval_chunk(q0, q1, q_c, sp, need_c, ops):
            return _eval_or_bwd_geo_chunk(q0, q1, q_c, sp, need_c, ops, bwd_mode=False)

        def _compact_bwd_chunk(q0, q1, q_c, g_y_c, sp, need_q, need_sp, grad_q, grad_sp):
            _eval_or_bwd_geo_chunk(
                q0, q1, q_c, sp, False, None, bwd_mode=True,
                g_y_c=g_y_c, need_q=need_q, need_sp=need_sp, grad_q=grad_q, grad_sp=grad_sp,
            )

        plan: dict[str, Any] = {
            "q_ranges": q_ranges, "eval_chunk": _eval_chunk, "compact_bwd_chunk": _compact_bwd_chunk,
            "prepare_bwd": _prepare_bwd_geo,
            "need_cert": return_cert_b, "ops_acc": ops_acc, "cert_safe": None, "cert_real": None,
        }
        if needs_grad:
            y_out = _ChunkedSharedGradFn.apply(plan, q, *t_list)
        else:
            y_parts, cs_parts, cr_parts = [], [], []
            with torch.no_grad():
                for q0, q1 in q_ranges:
                    y_c, cs_c, cr_c = _eval_chunk(q0, q1, q[:, q0:q1], tuple(t_list), return_cert_b, ops_acc)
                    y_parts.append(y_c)
                    if return_cert_b and cs_c is not None and cr_c is not None:
                        cs_parts.append(cs_c); cr_parts.append(cr_c)
            y_out = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=1)
            if return_cert_b:
                plan["cert_safe"] = cs_parts[0] if len(cs_parts) == 1 else torch.cat(cs_parts, dim=2)
                plan["cert_real"] = cr_parts[0] if len(cr_parts) == 1 else torch.cat(cr_parts, dim=2)

    if not return_cert_b:
        return y_out
    cs = plan["cert_safe"]
    cr = plan["cert_real"]
    nonempty_r = geo.w_pre.detach() > 0.0
    mean_r = float(geo.r_pre.detach()[nonempty_r].mean().item()) if bool(nonempty_r.any().item()) else 0.0
    return y_out, {
        "cert_l2": cs,
        "cert_l2_exact_real": cr,
        "mean_cert_l2": float(cs.mean().item()) if cs.numel() > 0 else 0.0,
        "max_cert_l2": float(cs.max().item()) if cs.numel() > 0 else 0.0,
        "mean_cone_radius": mean_r,
        "b_cells": bc,
        "mode": "geometric_simplex",
        "executed_ops": ops_acc,
    }


# ---------------- 9. Exact Dense Reference & V66/V67 Drop-In Head Adapter (Fixes B1, B14, A5) ----------------

def retrieve_dense_reference(
    q: torch.Tensor,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    tau: torch.Tensor | float,
    u: torch.Tensor | float,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    n_fine: int = 0,
    q_doc: torch.Tensor | None = None,
    q_ev: torch.Tensor | None = None,
    q_rail_pos: torch.Tensor | None = None,
    causal_rail_mode: str = "le",
    null_logit: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Exact `O(N^2)` FP64 reference matching Lean `visibleDenseRetrieval` & consistent `is_rail` semantics."""
    info = _validate_and_resolve(
        q, k_mem, v_mem, tau, u, doc_id, event_id, valid,
        n_fine=n_fine, q_doc=q_doc, q_ev=q_ev, q_rail_pos=q_rail_pos,
        causal_rail_mode=causal_rail_mode, null_logit=null_logit,
    )
    b, q_len, k_r, d_m = info["b"], info["q_len"], info["k_r"], info["d_m"]
    m_tot, n_fine_i, n_rail = info["m_tot"], info["n_fine"], info["n_rail"]
    dev = q.device
    tau_t, u_t, null_t = info["tau_t"], info["u_t"], info["null_t"]

    g_inps = (q, k_mem, v_mem, tau_t, null_t if null_t is not None else u_t)
    if b == 0 or q_len == 0 or k_r == 0 or d_m == 0 or m_tot == 0 or not info["has_any_valid"]:
        return _make_graph_zero((b, q_len, k_r, d_m), q.dtype, dev, *g_inps)

    with _autocast_disabled(dev):
        mv = info["mem_valid"]
        vis = (
            mv.unsqueeze(1)
            & (info["doc_id"].unsqueeze(1) == info["q_doc"].unsqueeze(2))
            & (info["event_id"].unsqueeze(1) <= info["q_ev"].unsqueeze(2))
        )  # [B, Q, M]
        if causal_rail_mode != "permits" and n_rail > 0:
            is_rail = torch.zeros((1, 1, m_tot), dtype=torch.bool, device=dev)
            is_rail[:, :, n_fine_i:] = True
            m_pos = torch.zeros((1, 1, m_tot), dtype=torch.int64, device=dev)
            m_pos[:, :, n_fine_i:] = torch.arange(n_rail, dtype=torch.int64, device=dev)
            qp = info["q_rail_pos"].unsqueeze(2)
            pos_ok = (m_pos <= qp) if causal_rail_mode == "le" else (m_pos < qp)
            vis = vis & ((~is_rail) | pos_ok)

        q_d = q.double().permute(0, 2, 1, 3)  # [B, K, Q, d]
        k_d = torch.where(mv.unsqueeze(1).unsqueeze(-1), k_mem.double().permute(0, 2, 1, 3), 0.0)
        v_d = torch.where(mv.unsqueeze(1).unsqueeze(-1), v_mem.double().permute(0, 2, 1, 3), 0.0)
        tau_d = tau_t.double().view(1, k_r, 1, 1)
        vis_bk = vis.unsqueeze(1).expand(b, k_r, q_len, m_tot)

        # Pre-differentiable overflow isolation: overflowing query rows NEVER contaminate valid grads (Adv B!)
        with torch.no_grad():
            k_det = torch.where(vis_bk.unsqueeze(-1), k_d.detach().unsqueeze(2), 0.0)
            dots_det = (q_d.detach().unsqueeze(3) * k_det).sum(dim=-1)
            s_det_pre = tau_d.detach() * dots_det
            lane_bad = vis_bk & ((~torch.isfinite(dots_det)) | (~torch.isfinite(s_det_pre)) | (s_det_pre.abs() > 1e150))
            row_bad = lane_bad.any(dim=-1)
            vis_safe = vis_bk & (~row_bad.unsqueeze(-1))
            s_safe = torch.where(vis_safe, s_det_pre, torch.zeros_like(s_det_pre))
            s_max, has_vis = _canonical_tree_max(s_safe, vis_safe, dim=-1)
            if null_t is not None:
                nl_v = null_t.detach().double().view(1, k_r, 1).expand(b, k_r, q_len)
                shift = torch.where(has_vis, torch.maximum(s_max, nl_v), nl_v)
            else:
                # Use TRUE `log(u)` without upward clamp (fixes R2-5(C): tiny u=2^-1074 with large negative scores!)
                u_l = u_t.detach().double().log().view(1, k_r, 1).expand(b, k_r, q_len)
                shift = torch.where(has_vis, torch.maximum(s_max, u_l), torch.zeros_like(s_max))
            shift_safe = torch.where(row_bad | (~torch.isfinite(shift)) | (shift.abs() > 1e150), torch.zeros_like(shift), shift)
            row_bad = row_bad | (~torch.isfinite(shift)) | (shift.abs() > 1e150)
            vis_safe = vis_bk & (~row_bad.unsqueeze(-1))

        if torch.is_grad_enabled() and (q_d.requires_grad or k_d.requires_grad or tau_d.requires_grad):
            k_m = torch.where(vis_safe.unsqueeze(-1), k_d.unsqueeze(2), torch.zeros_like(k_d.unsqueeze(2)))
            scores = _SafeScaledDotFn.apply(q_d.unsqueeze(3), k_m, tau_d, vis_safe, False)
        else:
            scores = torch.where(vis_safe, s_det_pre, torch.zeros_like(s_det_pre))

        if null_t is not None:
            u_y = torch.where(row_bad, torch.ones_like(shift_safe), torch.exp(torch.where(row_bad, torch.zeros_like(shift_safe), null_t.double().view(1, k_r, 1) - shift_safe)))
        else:
            u_d = u_t.double().view(1, k_r, 1)
            neg_sh = -shift_safe
            h1 = neg_sh.clamp(-700.0, 700.0)
            h2 = neg_sh - h1
            u_y = torch.where(row_bad, torch.ones_like(shift_safe), (u_d * torch.exp(h1)) * torch.exp(h2))

        w_m = torch.where(vis_safe, torch.exp(torch.where(vis_safe, scores - shift_safe.unsqueeze(-1), torch.zeros_like(scores))), torch.zeros_like(scores))
        v_m = torch.where(vis_safe.unsqueeze(-1), v_d.unsqueeze(2), torch.zeros_like(v_d.unsqueeze(2)))
        z = u_y + _canonical_tree_sum(w_m, vis_safe, dim=-1)
        num = _canonical_tree_sum(w_m.unsqueeze(-1) * v_m, vis_safe.unsqueeze(-1), dim=-2)
        with torch.no_grad():
            div_bad = row_bad | (~torch.isfinite(z.detach())) | (z.detach() <= 0.0) | (~torch.isfinite(num.detach()).all(dim=-1))
        out_d = torch.where(div_bad.unsqueeze(-1), torch.zeros_like(num), num) / torch.where(div_bad, torch.ones_like(z), z).unsqueeze(-1)

        # Universal cancellation-free detached-shift normalization `y = c + (sum w_i (v_i - c) - u_y * c) / z` (fixes R6-2!)
        with torch.no_grad():
            z_det = z.detach()
            num_det = num.detach()
            wm_det = w_m.detach()
            vm_det = v_m.detach()
            use_shift_cand = has_vis & (~div_bad) & (u_y.detach() < 0.25 * z_det) & (z_det > 0.0)
            if bool(use_shift_cand.any().item()):
                top_i = torch.where(vis_safe, s_safe, torch.full_like(s_safe, float("-inf"))).argmax(dim=-1)
                is_top_one = torch.zeros_like(vis_safe)
                is_top_one.scatter_(-1, top_i.unsqueeze(-1), has_vis.unsqueeze(-1))
                v_top_det = torch.where(is_top_one.unsqueeze(-1), vm_det, torch.zeros_like(vm_det)).sum(dim=-2)
                is_top_tie = vis_safe & (s_safe == s_max.unsqueeze(-1))
                v_ne_top = (vm_det != v_top_det.unsqueeze(-2)).any(dim=-1)
                tie_v_same = ~(is_top_tie & v_ne_top).any(dim=-1)
                all_v_same = ~(vis_safe & v_ne_top).any(dim=-1)
                z_top_det = torch.where(is_top_tie, wm_det, torch.zeros_like(wm_det)).sum(dim=-1)
                z_ntop_det = torch.where(vis_safe & (~is_top_tie), wm_det, torch.zeros_like(wm_det)).sum(dim=-1)
                use_vtop = all_v_same | (tie_v_same & (z_ntop_det < 0.25 * z_top_det))
                c_raw = torch.where(use_vtop.unsqueeze(-1), v_top_det, num_det / z_det.clamp_min(1e-300).unsqueeze(-1))
                c_all = torch.where(use_shift_cand.unsqueeze(-1), c_raw, torch.zeros_like(c_raw))
                dv_det = vm_det - c_all.unsqueeze(-2)
                shift_bad = (
                    (~torch.isfinite(c_all).all(dim=-1))
                    | (~torch.isfinite(u_y.detach().unsqueeze(-1) * c_all).all(dim=-1))
                    | (
                        vis_safe
                        & (
                            (~torch.isfinite(dv_det).all(dim=-1))
                            | (~torch.isfinite(wm_det.unsqueeze(-1) * dv_det).all(dim=-1))
                        )
                    ).any(dim=-1)
                )
                use_shift = use_shift_cand & (~shift_bad)
            else:
                use_shift = use_shift_cand
                c_all = torch.zeros_like(num_det)
        if bool(use_shift.any().item()):
            us_e = use_shift.unsqueeze(-1)
            vs_u = vis_safe & us_e
            vs_ue = vs_u.unsqueeze(-1)
            c_m = torch.where(us_e, c_all, torch.zeros_like(c_all))
            w_u = torch.where(vs_u, w_m, torch.zeros_like(w_m))
            v_u = torch.where(vs_ue, v_m, torch.zeros_like(v_m))
            dv_u = torch.where(vs_ue, v_u - c_m.unsqueeze(-2), torch.zeros_like(v_m))
            u_m = torch.where(use_shift, u_y, torch.zeros_like(u_y))
            num_c = _canonical_tree_sum(w_u.unsqueeze(-1) * dv_u, vs_ue, dim=-2) - u_m.unsqueeze(-1) * c_m
            y_shift = c_m + num_c / torch.where(use_shift, z, torch.ones_like(z)).unsqueeze(-1)
            out_d = torch.where(us_e, y_shift, out_d)
        gz = _attach_graph_zero_scalar(torch.float64, dev, *g_inps)
        if gz is not None:
            out_d = out_d + gz
        out_f = out_d.to(q.dtype)
        with torch.no_grad():
            if bool((div_bad | (~torch.isfinite(out_f.detach()).all(dim=-1))).any().item()):
                raise ValueError("Nonfinite or overflow-unsafe score/value/normalization encountered in retrieve_dense_reference")
        return out_f.permute(0, 2, 1, 3)


def _validate_schedule_meta_subquad(meta: Any, v66: Any) -> None:
    """Strictly `O(B * (N + M_f))` `ValidSchedule` validator (ZERO `[B, M_f, N]` allocation -> R2-10(B) & R2-13(B)!).

    Enforces strict integral/bool dtypes BEFORE any int64 cast (fixes R2-13(B)) and checks ALL 7 V66
    structural + sealed fine-memory provenance invariants without materializing `[B, M_f, N]` grids!
    """
    all_ids = _check_int_tensor(meta.lexical_id, "meta.lexical_id")
    if all_ids.ndim != 2:
        raise ValueError(f"meta.lexical_id must be 2D [B, N], got shape {tuple(all_ids.shape)}")
    b, n = all_ids.shape
    dev0 = all_ids.device

    lex_b = _check_bool_tensor(meta.is_lex, "meta.is_lex")
    mod_i = _check_int_tensor(meta.modality, "meta.modality")
    doc_i = _check_int_tensor(meta.doc_id, "meta.doc_id")
    ev_i = _check_int_tensor(meta.event_id, "meta.event_id")
    sp_i = _check_int_tensor(meta.span_id, "meta.span_id")

    for name, t in (
        ("is_lex", lex_b), ("modality", mod_i), ("doc_id", doc_i), ("event_id", ev_i), ("span_id", sp_i),
    ):
        if tuple(t.shape) != (b, n):
            raise ValueError(f"meta.{name} shape {tuple(t.shape)} != {(b, n)}")
        if t.device != dev0:
            raise ValueError(f"meta.{name} device {t.device} != {dev0}")

    if n >= int(v66.MAX_SEQ_LEN):
        raise ValueError(f"Sequence length {n} exceeds 20-bit packing limit {v66.MAX_SEQ_LEN}")

    if b > 0 and n > 0:
        # 1. Exact modality <-> lexical eligibility alignment
        if bool((lex_b != (mod_i == v66.MODALITY_TEXT)).any().item()):
            raise ValueError("meta.is_lex must match (meta.modality == MODALITY_TEXT) at every position")
        # 2. Vocabulary range guard + safe zero filler on non-lexical positions
        max_v = int(v66.MAX_VOCAB)
        lo = int(all_ids.min().item())
        hi = int(all_ids.max().item())
        if lo < 0 or hi >= max_v:
            raise ValueError(f"meta.lexical_id entries must lie in [0, {max_v - 1}], got [{lo}, {hi}]")
        if bool((~lex_b).any().item()) and bool((all_ids[~lex_b] != 0).any().item()):
            raise ValueError("Non-lexical positions in meta.lexical_id must use safe filler 0")

    if n > 1 and b > 0:
        same_doc = doc_i[:, 1:] == doc_i[:, :-1]
        # 3. Contiguous document IDs
        if not bool((doc_i[:, 1:] >= doc_i[:, :-1]).all().item()):
            for row in doc_i.tolist():
                seen: set[int] = set()
                prev = row[0]
                seen.add(prev)
                for cur in row[1:]:
                    if cur != prev:
                        if cur in seen:
                            raise ValueError(f"Non-contiguous document IDs in meta.doc_id: {cur} reappeared")
                        seen.add(cur)
                        prev = cur
        # 4. Monotone nondecreasing event_id within a document
        if bool((same_doc & (ev_i[:, 1:] < ev_i[:, :-1])).any().item()):
            raise ValueError("meta.event_id is not monotone nondecreasing within a document")
        # 5. Text positions occupy singleton strictly increasing completed events
        text_cur = lex_b[:, 1:]
        text_prv = lex_b[:, :-1]
        if bool((same_doc & (text_cur | text_prv) & (ev_i[:, 1:] <= ev_i[:, :-1])).any().item()):
            raise ValueError("Text positions must occupy singleton completed events within a document")
        # 6. Shared-event non-text spans must share span_id and modality
        same_ev = same_doc & (ev_i[:, 1:] == ev_i[:, :-1])
        if bool((same_ev & ((sp_i[:, 1:] != sp_i[:, :-1]) | (mod_i[:, 1:] != mod_i[:, :-1]))).any().item()):
            raise ValueError("Positions sharing (doc_id, event_id) must share span_id and modality")

    # 7. External fine evidence memory: strict dtype + seal + O(B * (N + M_f)) provenance check!
    if meta.fine_mem is not None:
        fm = meta.fine_mem
        if fm.feats.ndim != 3 or fm.feats.size(0) != b:
            raise ValueError(f"fine_mem.feats shape {tuple(fm.feats.shape)} incompatible with batch {b}")
        if fm.feats.device != dev0:
            raise ValueError(f"fine_mem.feats device {fm.feats.device} != {dev0}")
        m_f = fm.feats.size(1)
        fm_doc = _check_int_tensor(fm.doc_id, "fine_mem.doc_id")
        fm_ev = _check_int_tensor(fm.event_id, "fine_mem.event_id")
        fm_mod = _check_int_tensor(fm.modality, "fine_mem.modality")
        fm_val = _check_bool_tensor(fm.valid, "fine_mem.valid")
        for name, t in (
            ("doc_id", fm_doc), ("event_id", fm_ev), ("modality", fm_mod), ("valid", fm_val),
        ):
            if tuple(t.shape) != (b, m_f):
                raise ValueError(f"fine_mem.{name} shape {tuple(t.shape)} != {(b, m_f)}")
            if t.device != dev0:
                raise ValueError(f"fine_mem.{name} device {t.device} != {dev0}")
        if fm.pos_yx is not None:
            if tuple(fm.pos_yx.shape) != (b, m_f, 2):
                raise ValueError(f"fine_mem.pos_yx shape {tuple(fm.pos_yx.shape)} != {(b, m_f, 2)}")
            if fm.pos_yx.device != dev0:
                raise ValueError(f"fine_mem.pos_yx device {fm.pos_yx.device} != {dev0}")
        v66._verify_fine_mem_seal(fm)
        if b > 0 and m_f > 0 and bool(fm_val.any().item()):
            if bool((fm_val & (fm_mod == v66.MODALITY_TEXT)).any().item()):
                raise ValueError("Valid fine_mem records cannot carry MODALITY_TEXT")
            non_text_mask = ~lex_b
            if not bool(non_text_mask.any().item()):
                raise ValueError("Valid fine_mem records require matching non-text media events in meta")
            # Linear-time per-batch `(doc, ev, mod)` hash-set check — ZERO `[B, M_f, N]` broadcast!
            for bi in range(b):
                fv_idx = torch.nonzero(fm_val[bi], as_tuple=False).squeeze(-1)
                if fv_idx.numel() == 0:
                    continue
                nt_idx = torch.nonzero(non_text_mask[bi], as_tuple=False).squeeze(-1)
                if nt_idx.numel() == 0:
                    raise ValueError("Valid fine_mem records require matching non-text media events in meta")
                valid_triples = set(
                    zip(
                        doc_i[bi, nt_idx].tolist(),
                        ev_i[bi, nt_idx].tolist(),
                        mod_i[bi, nt_idx].tolist(),
                    )
                )
                for d_v, e_v, m_v in zip(
                    fm_doc[bi, fv_idx].tolist(),
                    fm_ev[bi, fv_idx].tolist(),
                    fm_mod[bi, fv_idx].tolist(),
                ):
                    if (d_v, e_v, m_v) not in valid_triples:
                        raise ValueError(
                            "fine_mem contains valid record(s) whose (doc_id, event_id, modality) "
                            "do not match any non-text media event in meta"
                        )

    # 8. Route structural check (matching `check_route=False`)
    if meta.route is not None:
        if meta.route.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"meta.route must have integer dtype int64/int32, got {meta.route.dtype}")
        if meta.route.device != dev0:
            raise ValueError(f"meta.route device {meta.route.device} != {dev0}")
        if tuple(meta.route.shape) != (b, n, 2):
            raise ValueError(f"meta.route shape {tuple(meta.route.shape)} != {(b, n, 2)}")


def semantic_head_retrieve_subquad(
    head: Any,
    h_full: torch.Tensor,
    meta: Any,
    *,
    mode: str = "tree",
    causal_rail_mode: str = "permits",
    page_size: int | None = None,
    tile_size: int | None = None,
    k_open: int = 4,
    branch_factor: int = 4,
    k_beam: int = 2,
    use_first_order: bool = False,
    low_rank: int | None = None,
    m_bucket: int | None = 16,
    rail_nonfin: torch.Tensor | None = None,
    return_cert: bool = False,
):
    """Drop-in sub-quadratic retrieval adapter for `SemanticEvidenceHeadV66` / `SemanticEvidenceHeadV67` (fixes B14, R2-10, R2-13, A4, R3-10(B)!).

    Matches `SemanticEvidenceHeadV66.forward` & `retrieve_dense` EXACTLY:
      - Runs strictly `O(B * (N + M_f))` schedule & fine-memory seal validation (ZERO `[B, M_f, N]` grids!).
      - Enforces strict integral/bool metadata dtypes BEFORE casting (including `rail_nonfin` -> A4!).
      - Auto-scales fine tile size (`t_sz^2 ≈ isqrt(n_fine)`) for `mode="paged_1level"` when `tile_size=None` (R3-10(B)!).
      - Runs inside `v66._autocast_disabled(h_full.device)`.
      - Shares exact `head._build_memory(..., return_nonfin=True)` and exact `v66._safe_l2_normalize` query prep.
      - Uses outward-rounded FP32 SoftBall `m_bound` (R2-13(A)) and `O(B * (N + M_f))` nonfinite tracking.
      - Restores detached `NaN` (and sets `cert_l2 = inf`, recomputing BOTH `mean_cert_l2` and `max_cert_l2` -> R2-13(C)!).
    """
    v66 = _import_v66()
    _validate_schedule_meta_subquad(meta, v66)

    b, n, _ = h_full.shape
    dev = h_full.device
    # Strict bool/shape/device validation for `rail_nonfin` (fixes A4!)
    rn_b: torch.Tensor | None = None
    if rail_nonfin is not None:
        rn_b = _check_bool_tensor(rail_nonfin, "rail_nonfin")
        if tuple(rn_b.shape) != (b, n):
            raise ValueError(f"rail_nonfin shape {tuple(rn_b.shape)} != {(b, n)}")
        if rn_b.device != dev:
            raise ValueError(f"rail_nonfin device {rn_b.device} != {dev}")

    with v66._autocast_disabled(dev):
        k_mem, v_mem, m_doc, m_ev, m_valid, n_fine, mem_nonfin = head._build_memory(
            h_full, meta, rail_nonfin=rn_b, return_nonfin=True,
        )
        # Exact V66 query preparation sequence (lines 4409-4423 of `models_chord_v66.py`)!
        h_cast = h_full.to(head.wq.weight.dtype)
        h_fin = torch.isfinite(h_full).all(dim=-1) & torch.isfinite(h_cast).all(dim=-1)
        if rn_b is not None:
            h_fin = h_fin & (~rn_b)
        h_cast_clean = torch.where(h_fin.unsqueeze(-1), h_cast, torch.zeros_like(h_cast))
        q_proj_raw = head.wq(h_cast_clean)
        q_proj_f32 = q_proj_raw.float()
        q_proj_fin = torch.isfinite(q_proj_raw).all(dim=-1) & torch.isfinite(q_proj_f32).all(dim=-1)
        h_fin = h_fin & q_proj_fin
        q_proj_safe = torch.where(q_proj_fin.unsqueeze(-1), q_proj_f32, torch.zeros_like(q_proj_f32))
        q_norm = v66._safe_l2_normalize(q_proj_safe.view(b, n, head.k_reads, head.d_mem), eps=1e-6)

        tau = head.log_tau.float().clamp(-4.0, 4.0).exp()
        null_logit = head.null_logit.float().clamp(-10.0, 10.0)
        u = null_logit.exp()
        q_doc = meta.doc_id.to(torch.int64)
        q_ev = meta.event_id.to(torch.int64)

        # Exclude nonfinite memory slots cleanly while tracking affected query rows in O(B * (N + n_fine)) (fixes R2-10(B)!)
        m_valid_eff = m_valid & (~mem_nonfin)
        q_bad_bq = ~h_fin
        if bool(mem_nonfin.any().item()) and m_doc.size(1) > 0 and n > 0:
            hit_rows = torch.zeros((b, n), dtype=torch.bool, device=dev)
            for bi in range(b):
                if not bool(mem_nonfin[bi].any().item()):
                    continue
                fine_min_ev: dict[int, int] = {}
                if n_fine > 0:
                    nf_f = torch.nonzero(mem_nonfin[bi, :n_fine], as_tuple=False).squeeze(-1)
                    if nf_f.numel() > 0:
                        for d_v, e_v in zip(m_doc[bi, nf_f].tolist(), m_ev[bi, nf_f].tolist()):
                            prev = fine_min_ev.get(d_v)
                            if prev is None or e_v < prev:
                                fine_min_ev[d_v] = e_v
                qd_l = q_doc[bi].tolist()
                qe_l = q_ev[bi].tolist()
                bad_b = [False] * n
                if causal_rail_mode == "permits":
                    rail_min_ev: dict[int, int] = {}
                    nf_r = torch.nonzero(mem_nonfin[bi, n_fine:], as_tuple=False).squeeze(-1)
                    if nf_r.numel() > 0:
                        nf_r_abs = nf_r + n_fine
                        for d_v, e_v in zip(m_doc[bi, nf_r_abs].tolist(), m_ev[bi, nf_r_abs].tolist()):
                            prev = rail_min_ev.get(d_v)
                            if prev is None or e_v < prev:
                                rail_min_ev[d_v] = e_v
                    for t in range(n):
                        dv_t, ev_t = qd_l[t], qe_l[t]
                        fe = fine_min_ev.get(dv_t)
                        re = rail_min_ev.get(dv_t)
                        if (fe is not None and fe <= ev_t) or (re is not None and re <= ev_t):
                            bad_b[t] = True
                else:
                    md_r = m_doc[bi, n_fine:].tolist()
                    me_r = m_ev[bi, n_fine:].tolist()
                    mnf_r = mem_nonfin[bi, n_fine:].tolist()
                    n_r_len = len(mnf_r)
                    seen_min_ev: dict[int, int] = {}
                    for t in range(n):
                        if causal_rail_mode == "le" and t < n_r_len and mnf_r[t]:
                            dr_t, er_t = md_r[t], me_r[t]
                            prev = seen_min_ev.get(dr_t)
                            if prev is None or er_t < prev:
                                seen_min_ev[dr_t] = er_t
                        dv_t, ev_t = qd_l[t], qe_l[t]
                        fe = fine_min_ev.get(dv_t)
                        re = seen_min_ev.get(dv_t)
                        if (fe is not None and fe <= ev_t) or (re is not None and re <= ev_t):
                            bad_b[t] = True
                        if causal_rail_mode == "lt" and t < n_r_len and mnf_r[t]:
                            dr_t, er_t = md_r[t], me_r[t]
                            prev = seen_min_ev.get(dr_t)
                            if prev is None or er_t < prev:
                                seen_min_ev[dr_t] = er_t
                if any(bad_b):
                    hit_rows[bi] = torch.tensor(bad_b, dtype=torch.bool, device=dev)
            q_bad_bq = q_bad_bq | hit_rows

        # Outward-rounded FP32 SoftBall envelope (`sqrt(d_mem)` rounded up for FP32 `tanh` saturation -> R2-13(A)!)
        m_bd = math.sqrt(float(head.d_mem)) * (1.0 + 8.0 * float(torch.finfo(torch.float32).eps))
        common_kw = dict(
            n_fine=n_fine, q_doc=q_doc, q_ev=q_ev, causal_rail_mode=causal_rail_mode,
            null_logit=null_logit, use_first_order=use_first_order, low_rank=low_rank,
            m_bound=m_bd, return_cert=return_cert,
        )
        if mode == "paged_1level":
            res = retrieve_paged_train_1level(
                q_norm, k_mem, v_mem, tau, u, m_doc, m_ev, m_valid_eff,
                page_size=page_size, tile_size=tile_size, k_open=k_open, **common_kw,
            )
        elif mode == "tree":
            p_sz = head.page_size if page_size is None else int(page_size)
            t_sz = 4 if tile_size is None else int(tile_size)
            res = retrieve_paged_train_tree(
                q_norm, k_mem, v_mem, tau, u, m_doc, m_ev, m_valid_eff,
                page_size=p_sz, tile_size=t_sz, branch_factor=branch_factor,
                k_beam=k_beam, k_open=k_open, **common_kw,
            )
        elif mode == "geometric_simplex":
            wl = head.page_size if page_size is None else int(page_size)
            t_sz = 4 if tile_size is None else int(tile_size)
            res = retrieve_paged_train_geometric_simplex(
                q_norm, k_mem, v_mem, tau, u, m_doc, m_ev, m_valid_eff,
                w_loc=wl, b_coarse=max(4, int(branch_factor) * 4), b_fine=1,
                k_open=k_open, m_bucket=m_bucket, tile_size=t_sz,
                fine_branch_factor=branch_factor, fine_k_beam=k_beam, fine_k_open=k_open, **common_kw,
            )
        else:
            raise ValueError(f"mode must be 'paged_1level', 'tree', or 'geometric_simplex'; got {mode!r}")

        if bool(q_bad_bq.any().item()):
            bad_4d = q_bad_bq.unsqueeze(-1).unsqueeze(-1)
            bad_bkq = q_bad_bq.unsqueeze(1)
            if return_cert:
                reads, aux = res
                reads = torch.where(bad_4d, torch.full_like(reads, float("nan")), reads)
                aux["cert_l2"] = torch.where(bad_bkq, torch.full_like(aux["cert_l2"], float("inf")), aux["cert_l2"])
                aux["cert_l2_exact_real"] = torch.where(bad_bkq, torch.full_like(aux["cert_l2_exact_real"], float("inf")), aux["cert_l2_exact_real"])
                aux["mean_cert_l2"] = float(aux["cert_l2"].mean().item()) if aux["cert_l2"].numel() > 0 else 0.0
                aux["max_cert_l2"] = float(aux["cert_l2"].max().item()) if aux["cert_l2"].numel() > 0 else 0.0
                return reads, aux
            return torch.where(bad_4d, torch.full_like(res, float("nan")), res)
        return res


# ---------------- 10. Execution-Aligned Sub-Quadratic MAC Estimator (Fixes B12!) ----------------

def estimate_subquad_semantic_macs(
    seq_len: int,
    n_fine: int = 0,
    k_reads: int = 4,
    d_mem: int = 64,
    mode: str = "tree",
    page_size: int | None = None,
    k_open: int = 4,
    branch_factor: int = 4,
    k_beam: int = 2,
    *,
    tile_size: int | None = None,
    b_coarse: int = 16,
    b_fine: int = 1,
    k_coarse: int = 4,
    m_bucket: int = 16,
    use_first_order: bool = False,
    low_rank: int | None = None,
    max_fine_boundary_pages: int | None = None,
) -> dict[str, Any]:
    """Static analytical single-sequence forward MAC model (1 MAC = 2 FLOPs; matches Lean §VI.1 witnesses!).

    Separates:
      - `idealized_asymptotic_macs` (exact Lean §VI.1 formula under documented clean-schedule preconditions)
      - `modeled_reference_upper_bound_macs` (analytical upper bound for reference PyTorch execution; NOT measured
        runtime dispatch — inspect `aux["executed_ops"]` from an actual forward pass for measured counters -> R3-12(B)!)
      - Non-MAC ops (`metadata_ops`, `sort_ops`, `svd_calls`, `peak_working_scalars_per_query`)
      - Explicit `assumptions` listing ALL 6 sub-quadratic complexity preconditions (R3-10(A/B)!).
    """
    n = int(seq_len)
    pf = int(n_fine)
    kr = int(k_reads)
    dm = int(d_mem)
    if n < 0 or pf < 0 or kr <= 0 or dm <= 0:
        raise ValueError(f"Invalid dimensions: seq_len={n}, n_fine={pf}, k_reads={kr}, d_mem={dm}")
    if mode not in ("dense", "paged_1level", "tree", "geometric_simplex"):
        raise ValueError(f"mode must be 'dense', 'paged_1level', 'tree', or 'geometric_simplex'; got {mode!r}")

    kd = kr * dm
    m_tot = n + pf
    dense_full_macs = 2 * n * m_tot * kd
    dense_causal_macs = (n * (n + 1) + 2 * n * pf) * kd
    assumptions = {
        "contiguous_doc_ids": True,
        "bounded_doc_boundaries_per_query": True,
        "monotone_events_within_doc": True,
        "aligned_autoregressive_queries": True,
        "bounded_opening_params": True,
        "scaled_fine_tiles_for_1level": (mode != "paged_1level") or (tile_size is None) or (pf == 0),
        "monotone_clean_schedule": True,
        "note": (
            "Sub-quadratic bounds require contiguous documents, bounded doc boundaries per query, monotone events "
            "within each document, aligned autoregressive queries, O(1) opening params, and auto-scaled tile_size=None "
            "for 1-level fine memory. Violations trigger exact fallback; inspect runtime aux['executed_ops']."
        ),
    }
    scope_tag = "static_analytical_model_not_measured_runtime"
    use_lr_svd = use_first_order and (low_rank is not None) and (int(low_rank) < dm)

    if mode == "dense":
        return {
            "mode": "dense", "complexity_class": "O(N^2)", "estimator_scope": scope_tag,
            "seq_len": n, "n_fine": pf, "k_reads": kr, "d_mem": dm,
            "build_macs": 0, "summary_macs": 0, "exact_open_macs": int(dense_full_macs), "first_order_macs": 0,
            "idealized_asymptotic_macs": int(dense_full_macs),
            "modeled_reference_upper_bound_macs": int(dense_full_macs),
            "retrieval_macs": int(dense_full_macs), "retrieval_flops": int(2 * dense_full_macs),
            "dense_full_macs": int(dense_full_macs), "dense_causal_macs": int(dense_causal_macs),
            "speedup_vs_dense_full": 1.0,
            "speedup_vs_dense_causal": round(dense_causal_macs / max(1, dense_full_macs), 4),
            "metadata_ops": int(n * m_tot), "sort_ops": 0, "svd_calls": 0,
            "peak_working_scalars_per_query": int(m_tot * kr),
            "assumptions": assumptions,
        }

    t_sz = _auto_fine_tile_size(pf, tile_size) if mode == "paged_1level" else (4 if tile_size is None else max(1, int(tile_size)))
    m_fine = t_sz * t_sz
    ko = max(0, int(k_open))
    p_fine_pages = (pf + m_fine - 1) // m_fine if pf > 0 else 0
    # Fine pages are radix-sorted by `(doc_id, event_id)` inside Morton order -> every query's visible fine set is a
    # single contiguous interval intersecting `<= 2` fine pages (`O(1)` boundary pages -> fixes R6-7!)
    if p_fine_pages == 0:
        fine_bnd_ub = 0
    elif max_fine_boundary_pages is not None:
        fine_bnd_ub = min(p_fine_pages, max(0, int(max_fine_boundary_pages)))
    else:
        fine_bnd_ub = min(p_fine_pages, 2)

    if mode == "paged_1level":
        m_rail = max(1, int(math.isqrt(max(1, n)))) if page_size is None else max(1, int(page_size))
        p_rail_pages = (n + m_rail - 1) // m_rail if n > 0 else 0
        n_pages = p_fine_pages + p_rail_pages

        build_macs = 2 * m_tot * kd + (m_tot * kd * dm if use_first_order else 0)
        # Counts both `linalg.svd` and `linalg.svdvals` residual verification when `low_rank < d_mem` (R2-12!)
        svd_calls = (2 * n_pages * kr) if use_lr_svd else 0
        summary_macs = 6 * n * n_pages * kd
        k_exact_pages = min(n_pages, ko + 2)
        m_eff_open = m_rail if p_rail_pages > 0 else m_fine
        exact_open_ideal = 2 * n * k_exact_pages * m_eff_open * kd
        # Sound padded implementation upper bound accounting for padded FO build & low-rank residual/joint factor matmuls (R4-10, R5-8, R6-6(A)!)
        m_ub_open = max(m_rail if p_rail_pages > 0 else 0, m_fine if p_fine_pages > 0 else 0)
        tot_pad_slots = p_fine_pages * m_fine + p_rail_pages * m_rail
        build_macs_ub = 2 * tot_pad_slots * kd + (tot_pad_slots * kd * dm if use_first_order else 0)
        if use_lr_svd:
            build_macs_ub += 4 * n_pages * kr * dm * dm * int(low_rank)
        open_slots_ub = min(tot_pad_slots, min(n_pages, ko) * m_ub_open + min(p_rail_pages, 2) * m_rail + fine_bnd_ub * m_fine)
        exact_open_ub = 2 * n * open_slots_ub * kd

        fo_macs = 0
        fo_macs_ub = 0
        if use_first_order:
            n_unref = max(0, n_pages - k_exact_pages)
            fo_macs = (n * n_unref * kd * dm) if (not use_lr_svd) else (2 * n * n_unref * kr * int(low_rank) * dm)
            fo_macs_ub = (n * n_pages * kd * dm) if (not use_lr_svd) else (2 * n * n_pages * kr * int(low_rank) * dm)

        ideal_tot = build_macs + summary_macs + exact_open_ideal + fo_macs
        ub_tot = max(ideal_tot, build_macs_ub + summary_macs + exact_open_ub + fo_macs_ub)
        return {
            "mode": "paged_1level", "complexity_class": "O(N^{3/2})", "estimator_scope": scope_tag,
            "seq_len": n, "n_fine": pf, "k_reads": kr, "d_mem": dm,
            "page_size": m_rail, "fine_page_size": m_fine, "tile_size": t_sz, "n_pages": n_pages, "k_open": ko,
            "build_macs": int(build_macs), "summary_macs": int(summary_macs),
            "exact_open_macs": int(exact_open_ideal), "first_order_macs": int(fo_macs),
            "idealized_asymptotic_macs": int(ideal_tot), "modeled_reference_upper_bound_macs": int(ub_tot),
            "retrieval_macs": int(ideal_tot), "retrieval_flops": int(2 * ideal_tot),
            "dense_full_macs": int(dense_full_macs), "dense_causal_macs": int(dense_causal_macs),
            "speedup_vs_dense_full": round(dense_full_macs / max(1, ideal_tot), 3),
            "speedup_vs_dense_causal": round(dense_causal_macs / max(1, ideal_tot), 3),
            "metadata_ops": int(n * n_pages), "sort_ops": int(n * kr * n_pages), "svd_calls": int(svd_calls),
            "peak_working_scalars_per_query": int(max(n_pages, k_exact_pages * m_eff_open) * kr),
            "assumptions": assumptions,
        }

    if mode == "geometric_simplex":
        wl = 16 if page_size is None else max(1, int(page_size))
        b1 = max(1, int(b_coarse))
        b2 = max(1, int(b_fine))
        bc = b1 * b2
        kc = min(b1, max(0, int(k_coarse)))
        mb = max(1, int(m_bucket))
        n_blk = (n + wl - 1) // wl if n > 0 else 0
        # Exact integer ceil(log2(n_blk)) matching Lean Nat.clog 2 even for n_blk > 2^49 (fixes Adv G!)
        scan_steps = (n_blk - 1).bit_length() if n_blk > 1 else 0

        route_macs = n * (b1 + (b2 if b2 > 1 else 0)) * kd
        scan_cones = bc + (b1 if b2 > 1 else 0)
        scan_macs = n_blk * scan_steps * scan_cones * 3 * kd + 2 * n * kd
        fine_build = 2 * pf * kd + (3 * p_fine_pages * kd if p_fine_pages > 1 else 0)
        build_macs = route_macs + scan_macs + fine_build
        if use_first_order:
            r_eff = dm if (not use_lr_svd) else int(low_rank)
            build_macs += n * kr * r_eff * dm + n_blk * scan_steps * scan_cones * kr * r_eff * dm
        fine_bf = max(2, int(branch_factor))
        fine_tot_nodes = 0
        fine_internal_nodes = 0
        if p_fine_pages > 0:
            cur_fn = p_fine_pages
            fine_tot_nodes = cur_fn
            while cur_fn > 1:
                cur_fn = (cur_fn + fine_bf - 1) // fine_bf
                fine_tot_nodes += cur_fn
                fine_internal_nodes += cur_fn
        svd_calls = (2 * fine_tot_nodes * kr) if (pf > 0 and use_lr_svd) else 0

        scored_cones = (b1 + kc * b2) if b2 > 1 else b1
        fine_depth = 0 if p_fine_pages <= 1 else math.ceil(math.log(p_fine_pages, fine_bf))
        fine_visited = min(p_fine_pages, max(1, fine_bf * (int(k_beam) + 1) * max(1, fine_depth))) if p_fine_pages > 0 else 0
        summary_macs = 6 * n * (scored_cones + fine_visited) * kd

        exact_rail_toks = min(n, 3 * wl + min(bc, ko) * mb)
        exact_fine_toks = min(pf, min(p_fine_pages, ko + 1) * m_fine)
        exact_open_ideal = 2 * n * (exact_rail_toks + exact_fine_toks) * kd
        # Sound padded implementation upper bound (2-level geo build + c-tile repeats + anchor setup + fine LR -> R4-10, R5-8, R6-6(B/C)!)
        n_pad_rail = n_blk * wl
        pf_pad = p_fine_pages * m_fine
        # Include both anchor-generation MACs (`O(B d^2)`) AND single-pass Gram validation MACs (`(bc + b1) d^3`)
        # for supplied materialized-basis cone specs (fixes R6-6(C)!; Lean §VI.1 `idealized_asymptotic_macs` unchanged!).
        anchor_setup_macs = (b1 + (b1 * b2 if b2 > 1 else 0)) * dm * dm + (bc + b1) * dm * dm * dm
        route_macs_ub = n_pad_rail * (b1 + (b2 if b2 > 1 else 0)) * kd
        scan_macs_ub = n_blk * (scan_steps + 2) * scan_cones * 3 * kd + (2 if b2 > 1 else 1) * 2 * n_pad_rail * kd
        fine_build_ub = 2 * pf_pad * kd + (3 * fine_internal_nodes * fine_bf * kd if fine_internal_nodes > 0 else 0)
        build_macs_ub = route_macs_ub + scan_macs_ub + fine_build_ub
        if use_first_order:
            r_eff = dm if (not use_lr_svd) else int(low_rank)
            budget_g = _WORK_MEM_BUDGET // 4
            c_step_f = min(bc, max(1, budget_g // max(1, dm * r_eff)))
            n_ct_f = (bc + c_step_f - 1) // c_step_f
            c_step_c = min(b1, max(1, budget_g // max(1, dm * r_eff))) if b2 > 1 else 1
            n_ct_c = ((b1 + c_step_c - 1) // c_step_c) if b2 > 1 else 0
            rec_mul = 4 if use_lr_svd else 1
            scan_mul = 4 if use_lr_svd else 2
            micro_merges = n_blk * ((wl + 31) // 32) if wl > 32 else 0
            build_macs_ub += (
                (n_ct_f + n_ct_c) * rec_mul * n_pad_rail * kr * r_eff * dm
                + (n_blk * (scan_steps + 2) + micro_merges) * scan_mul * scan_cones * kr * r_eff * dm
            )
            if p_fine_pages > 0:
                build_macs_ub += pf_pad * kd * dm + fine_internal_nodes * fine_bf * kd * dm
                if use_lr_svd:
                    build_macs_ub += 4 * fine_tot_nodes * kr * dm * dm * int(low_rank)
        fine_visited_ub = min(fine_tot_nodes, max(1, fine_bf * (int(k_beam) + 1 + fine_bnd_ub) * max(1, fine_depth))) if p_fine_pages > 0 else 0
        summary_macs_ub = 6 * n * (scored_cones + fine_visited_ub) * kd
        exact_rail_toks_ub = min(n_blk, 3) * wl + min(bc, ko) * min(n, mb)
        exact_fine_toks_ub = min(p_fine_pages, ko + fine_bnd_ub) * m_fine
        exact_open_ub = 2 * n * (exact_rail_toks_ub + exact_fine_toks_ub) * kd

        fo_macs = 0
        fo_macs_ub = 0
        if use_first_order:
            fo_macs = (n * (scored_cones + fine_visited) * kd * dm) if (not use_lr_svd) else (2 * n * (scored_cones + fine_visited) * kr * int(low_rank) * dm)
            fo_macs_ub = (n * (scored_cones + fine_visited_ub) * kd * dm) if (not use_lr_svd) else (2 * n * (scored_cones + fine_visited_ub) * kr * int(low_rank) * dm)

        ideal_tot = build_macs + summary_macs + exact_open_ideal + fo_macs
        ub_tot = max(ideal_tot, anchor_setup_macs + build_macs_ub + summary_macs_ub + exact_open_ub + fo_macs_ub)
        return {
            "mode": "geometric_simplex", "complexity_class": "O(N log N)", "estimator_scope": scope_tag,
            "seq_len": n, "n_fine": pf, "k_reads": kr, "d_mem": dm,
            "w_loc": wl, "b_coarse": b1, "b_fine": b2, "b_cells": bc, "k_open": ko, "m_bucket": mb,
            "anchor_setup_macs": int(anchor_setup_macs),
            "build_macs": int(build_macs), "summary_macs": int(summary_macs),
            "exact_open_macs": int(exact_open_ideal), "first_order_macs": int(fo_macs),
            "idealized_asymptotic_macs": int(ideal_tot), "modeled_reference_upper_bound_macs": int(ub_tot),
            "retrieval_macs": int(ideal_tot), "retrieval_flops": int(2 * ideal_tot),
            "dense_full_macs": int(dense_full_macs), "dense_causal_macs": int(dense_causal_macs),
            "speedup_vs_dense_full": round(dense_full_macs / max(1, ideal_tot), 3),
            "speedup_vs_dense_causal": round(dense_causal_macs / max(1, ideal_tot), 3),
            "metadata_ops": int(n * max(1, scan_steps)), "sort_ops": int(n * kr * max(1, int(math.log2(max(2, n))))),
            "svd_calls": int(svd_calls),
            "peak_working_scalars_per_query": int(max(scored_cones + fine_visited, exact_rail_toks + exact_fine_toks) * kr),
            "assumptions": assumptions,
        }

    # mode == "tree" (`O(N log N)`)
    m_rail = 16 if page_size is None else max(1, int(page_size))
    bf = max(2, int(branch_factor))
    kb = max(0, int(k_beam))
    p_rail_pages = (n + m_rail - 1) // m_rail if n > 0 else 0
    n_pages = p_fine_pages + p_rail_pages

    level_sizes: list[int] = [n_pages]
    cur_n = n_pages
    while cur_n > 1:
        cur_n = (cur_n + bf - 1) // bf
        level_sizes.append(cur_n)
    depth = max(0, len(level_sizes) - 1)
    internal_nodes = sum(level_sizes[1:])
    tot_nodes = sum(level_sizes)

    build_macs = 2 * m_tot * kd + 3 * internal_nodes * bf * kd
    if use_first_order:
        build_macs += m_tot * kd * dm + internal_nodes * bf * kd * dm
    svd_calls = (2 * tot_nodes * kr) if use_lr_svd else 0

    visited_per_q = 0
    visited_per_q_ub = 0
    for l_idx in range(depth, -1, -1):
        cap = 1 if l_idx == depth else bf * (kb + 2)
        cap_ub = 1 if l_idx == depth else bf * (kb + 2 + fine_bnd_ub)
        visited_per_q += min(level_sizes[l_idx], cap)
        visited_per_q_ub += min(level_sizes[l_idx], cap_ub)

    summary_macs = 6 * n * visited_per_q * kd
    summary_macs_ub = 6 * n * visited_per_q_ub * kd
    k_exact_leaves = min(n_pages, ko + 2)
    m_eff_open = m_rail if p_rail_pages > 0 else m_fine
    exact_open_ideal = 2 * n * k_exact_leaves * m_eff_open * kd
    # Sound padded implementation upper bound accounting for padded FO build & 2D tile boundaries (R4-10(A), R5-8!)
    m_ub_open = max(m_rail if p_rail_pages > 0 else 0, m_fine if p_fine_pages > 0 else 0)
    tot_pad_slots = p_fine_pages * m_fine + p_rail_pages * m_rail
    build_macs_ub = 2 * tot_pad_slots * kd + 3 * internal_nodes * bf * kd
    if use_first_order:
        build_macs_ub += tot_pad_slots * kd * dm + internal_nodes * bf * kd * dm
        if use_lr_svd:
            build_macs_ub += 4 * tot_nodes * kr * dm * dm * int(low_rank)
    open_slots_ub = min(tot_pad_slots, min(n_pages, ko) * m_ub_open + min(p_rail_pages, 2) * m_rail + fine_bnd_ub * m_fine)
    exact_open_ub = 2 * n * open_slots_ub * kd

    fo_macs = 0
    fo_macs_ub = 0
    if use_first_order:
        fo_macs = (n * visited_per_q * kd * dm) if (not use_lr_svd) else (2 * n * visited_per_q * kr * int(low_rank) * dm)
        fo_macs_ub = (n * visited_per_q_ub * kd * dm) if (not use_lr_svd) else (2 * n * visited_per_q_ub * kr * int(low_rank) * dm)

    ideal_tot = build_macs + summary_macs + exact_open_ideal + fo_macs
    ub_tot = max(ideal_tot, build_macs_ub + summary_macs_ub + exact_open_ub + fo_macs_ub)
    return {
        "mode": "tree", "complexity_class": "O(N log N)", "estimator_scope": scope_tag,
        "seq_len": n, "n_fine": pf, "k_reads": kr, "d_mem": dm,
        "page_size": m_rail, "n_pages": n_pages, "depth": depth,
        "branch_factor": bf, "k_beam": kb, "k_open": ko,
        "visited_nodes_per_query": int(visited_per_q),
        "build_macs": int(build_macs), "summary_macs": int(summary_macs),
        "exact_open_macs": int(exact_open_ideal), "first_order_macs": int(fo_macs),
        "idealized_asymptotic_macs": int(ideal_tot), "modeled_reference_upper_bound_macs": int(ub_tot),
        "retrieval_macs": int(ideal_tot), "retrieval_flops": int(2 * ideal_tot),
        "dense_full_macs": int(dense_full_macs), "dense_causal_macs": int(dense_causal_macs),
        "speedup_vs_dense_full": round(dense_full_macs / max(1, ideal_tot), 3),
        "speedup_vs_dense_causal": round(dense_causal_macs / max(1, ideal_tot), 3),
        "metadata_ops": int(n * visited_per_q), "sort_ops": int(n * kr * visited_per_q), "svd_calls": int(svd_calls),
        "peak_working_scalars_per_query": int(max(visited_per_q, k_exact_leaves * m_eff_open) * kr),
        "assumptions": assumptions,
    }


def compare_subquad_scaling(
    seq_lens: tuple[int, ...] = (256, 4096, 32768, 131072),
    n_fine: int = 256,
    k_reads: int = 4,
    d_mem: int = 64,
    k_open: int = 4,
    branch_factor: int = 4,
    k_beam: int = 2,
    tree_page_size: int = 16,
) -> dict[str, Any]:
    """Generate `dense O(N^2)` vs `paged_1level O(N^{3/2})` vs `tree O(N log N)` vs `geometric_simplex O(N log N)` table."""
    rows: dict[str, Any] = {}
    for n in seq_lens:
        d_m = estimate_subquad_semantic_macs(n, n_fine, k_reads, d_mem, "dense")
        p1_m = estimate_subquad_semantic_macs(n, n_fine, k_reads, d_mem, "paged_1level", None, k_open)
        tr_m = estimate_subquad_semantic_macs(
            n, n_fine, k_reads, d_mem, "tree", tree_page_size, k_open, branch_factor, k_beam
        )
        geo_m = estimate_subquad_semantic_macs(
            n, n_fine, k_reads, d_mem, "geometric_simplex", 16, k_open, branch_factor, k_beam,
            b_coarse=16, b_fine=1, k_coarse=4, m_bucket=16,
        )
        rows[f"N={n}"] = {
            "dense_macs": d_m["retrieval_macs"],
            "dense_causal_macs": d_m["dense_causal_macs"],
            "paged_1level_macs": p1_m["retrieval_macs"],
            "paged_1level_page_size": p1_m["page_size"],
            "tree_macs": tr_m["retrieval_macs"],
            "tree_depth": tr_m["depth"],
            "geo_simplex_macs": geo_m["retrieval_macs"],
            "geo_simplex_modeled_upper_bound_macs": geo_m["modeled_reference_upper_bound_macs"],
            "paged_1level_vs_dense": p1_m["speedup_vs_dense_full"],
            "tree_vs_dense": tr_m["speedup_vs_dense_full"],
            "geo_simplex_vs_dense": geo_m["speedup_vs_dense_full"],
            "tree_vs_dense_causal": tr_m["speedup_vs_dense_causal"],
            "geo_simplex_vs_dense_causal": geo_m["speedup_vs_dense_causal"],
        }
    return rows


# ---------------- 11. Comprehensive Self-Test & Permanent Astra B1-B14 / A3-A5 Regression Suite ----------------

def _make_clustered_data(
    b: int, n_rail: int, k_r: int, d_m: int, *, n_fine: int = 0, seed: int = 42, dtype: torch.dtype = torch.float64,
):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    m_tot = n_fine + n_rail
    n_c = max(2, min(8, m_tot))
    centers = F.normalize(torch.randn((k_r, n_c, d_m), generator=gen, dtype=dtype), dim=-1)
    k_list, v_list = [], []
    for _ in range(b):
        c_ids = torch.randint(0, n_c, (m_tot,), generator=gen)
        k_b = torch.stack([centers[kk, c_ids] + 0.12 * torch.randn((m_tot, d_m), generator=gen, dtype=dtype) for kk in range(k_r)], dim=1)
        k_b = F.normalize(k_b, dim=-1)
        v_b = 0.6 * torch.randn((m_tot, k_r, d_m), generator=gen, dtype=dtype)
        k_list.append(k_b)
        v_list.append(v_b)
    k_mem = torch.stack(k_list, dim=0)
    v_mem = torch.stack(v_list, dim=0)
    q = F.normalize(torch.randn((b, max(1, n_rail), k_r, d_m), generator=gen, dtype=dtype), dim=-1)
    tau = torch.linspace(1.5, 3.0, k_r, dtype=dtype)
    u = torch.linspace(0.5, 1.5, k_r, dtype=dtype)
    doc_id = torch.zeros((b, m_tot), dtype=torch.int64)
    if n_rail >= 6:
        mid = n_fine + n_rail // 2 + 1  # deliberately mid-page doc boundary!
        doc_id[:, mid:] = 1
    ev_id = torch.arange(m_tot, dtype=torch.int64).unsqueeze(0).expand(b, m_tot).clone()
    if n_fine > 0:
        ev_id[:, :n_fine] = 0
        ev_id[:, n_fine:] = torch.arange(1, n_rail + 1, dtype=torch.int64)
    valid = torch.ones((b, m_tot), dtype=torch.bool)
    return q, k_mem, v_mem, tau, u, doc_id, ev_id, valid


def _assert_cert_zero_slack(
    y_sub: torch.Tensor,
    y_ref: torch.Tensor,
    cert: torch.Tensor,
    label: str,
    *,
    allow_nonfinite: bool = False,
) -> None:
    """Sound exact-arithmetic zero-slack certificate oracle (fixes A6 & R3-13!).

    Uses a conservative outward-rounded FP64 screen for fast interior rows and exact Python
    `fractions.Fraction` rational arithmetic (`sum (a_i - b_i)^2 <= c^2`) for ALL borderline,
    subnormal, or subtraction-overflowing rows so NO false finite certificate can EVER pass!
    """
    y_sub_d = y_sub.double()
    y_ref_d = y_ref.double()
    d_m = y_sub_d.size(-1)
    sub_fin = torch.isfinite(y_sub_d).all(dim=-1).permute(0, 2, 1)  # [B, K, Q]
    ref_fin = torch.isfinite(y_ref_d).all(dim=-1).permute(0, 2, 1)  # [B, K, Q]
    if not allow_nonfinite:
        if not bool(sub_fin.all().item()) or not bool(ref_fin.all().item()):
            raise AssertionError(f"[{label}] Nonfinite output encountered with allow_nonfinite=False!")
    if bool(torch.isnan(cert).any().item()):
        raise AssertionError(f"[{label}] Certificate contains NaN!")
    if bool((cert < 0.0).any().item()):
        raise AssertionError(f"[{label}] Certificate contains negative entry!")

    both_fin = sub_fin & ref_fin
    nonfin_bad = (~both_fin) & (~(torch.isinf(cert) & (cert > 0.0)))
    if bool(nonfin_bad.any().item()):
        raise AssertionError(f"[{label}] Nonfinite output paired with finite certificate!")

    diff_raw = y_sub_d - y_ref_d
    diff_fin = torch.isfinite(diff_raw).all(dim=-1).permute(0, 2, 1)  # [B, K, Q]
    diff_safe = torch.where((both_fin & diff_fin).permute(0, 2, 1).unsqueeze(-1), diff_raw, torch.zeros_like(y_sub_d))
    actual_lo = _safe_l2_norm(diff_safe, dim=-1, keepdim=False).permute(0, 2, 1)
    actual_hi = actual_lo * (1.0 + (float(d_m) + 8.0) * _U64) + 4.0 * math.sqrt(float(max(1, d_m))) * _SUB64
    cert_is_pos_inf = torch.isinf(cert) & (cert > 0.0)
    fast_ok = (~both_fin) | cert_is_pos_inf | (diff_fin & (actual_hi <= cert))
    if bool(fast_ok.all().item()):
        return

    # Verify every borderline / overflowing / failing row in EXACT rational arithmetic (`Fraction`)!
    b_i, k_i, q_i = torch.nonzero(~fast_ok, as_tuple=True)
    for bi, ki, qi in zip(b_i.tolist(), k_i.tolist(), q_i.tolist()):
        c_val = float(cert[bi, ki, qi].item())
        if math.isinf(c_val) and c_val > 0.0:
            continue
        sub_vec = y_sub_d[bi, qi, ki].tolist()
        ref_vec = y_ref_d[bi, qi, ki].tolist()
        err_sq = sum((Fraction(a) - Fraction(b)) ** 2 for a, b in zip(sub_vec, ref_vec))
        c_sq = Fraction(c_val) ** 2
        if err_sq > c_sq:
            err_str = f"{err_sq.numerator.bit_length() - err_sq.denominator.bit_length()} bits"
            raise AssertionError(
                f"[{label}] ZERO-SLACK cert violated at (b={bi}, k={ki}, q={qi})! "
                f"exact_err_sq (~2^{err_str}) > cert_sq (cert={c_val:.6e})"
            )


def self_test() -> dict[str, Any]:
    """Full CPU verification + permanent zero-slack regression suite for ALL Astra findings B1-B14 & A3-A5."""
    from torch.utils._python_dispatch import TorchDispatchMode

    report: dict[str, Any] = {}

    # ===== 1. Core Causality, Multi-Doc Isolation, Dense Parity & Zero-Slack Certs =====
    q, k_m, v_m, tau, u, doc_id, ev_id, valid = _make_clustered_data(2, 24, 2, 6, n_fine=16, seed=101)
    y_dense_le = retrieve_dense_reference(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, causal_rail_mode="le")
    y_dense_lt = retrieve_dense_reference(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, causal_rail_mode="lt")

    # 1a. Exact dense equivalence when all pages/cones opened
    y1_ex, c1_ex = retrieve_paged_train_1level(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, page_size=5, tile_size=2, k_open=64, return_cert=True)
    yt_ex, ct_ex = retrieve_paged_train_tree(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, page_size=5, tile_size=2, branch_factor=2, k_beam=32, k_open=64, return_cert=True)
    yg_ex, cg_ex = retrieve_paged_train_geometric_simplex(
        q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, w_loc=5, b_coarse=4, b_fine=1,
        k_open=4, m_bucket=None, tile_size=2, fine_branch_factor=2, fine_k_beam=32, fine_k_open=64, return_cert=True,
    )
    assert float((y1_ex - y_dense_le).abs().max().item()) < 1e-12
    assert float((yt_ex - y_dense_le).abs().max().item()) < 1e-12
    assert float((yg_ex - y_dense_le).abs().max().item()) < 1e-12
    _assert_cert_zero_slack(y1_ex, y_dense_le, c1_ex["cert_l2"], "1level-exact")
    _assert_cert_zero_slack(yt_ex, y_dense_le, ct_ex["cert_l2"], "tree-exact")
    _assert_cert_zero_slack(yg_ex, y_dense_le, cg_ex["cert_l2"], "geo-exact")

    # 1b. Sub-quadratic approximate + zero-order / full-FO / low-rank-FO + 2-level geo zero-slack certs
    for fo, lr in ((False, None), (True, None), (True, 2)):
        for mode_c, y_ref in (("le", y_dense_le), ("lt", y_dense_lt)):
            y1, c1 = retrieve_paged_train_1level(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, page_size=5, tile_size=2, k_open=1, use_first_order=fo, low_rank=lr, causal_rail_mode=mode_c, return_cert=True)
            yt, ct = retrieve_paged_train_tree(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, page_size=5, tile_size=2, branch_factor=2, k_beam=1, k_open=1, use_first_order=fo, low_rank=lr, causal_rail_mode=mode_c, return_cert=True)
            yg1, cg1 = retrieve_paged_train_geometric_simplex(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, w_loc=5, b_coarse=4, b_fine=1, k_open=1, m_bucket=4, tile_size=2, fine_k_beam=1, fine_k_open=1, use_first_order=fo, low_rank=lr, causal_rail_mode=mode_c, return_cert=True)
            yg2, cg2 = retrieve_paged_train_geometric_simplex(q, k_m, v_m, tau, u, doc_id, ev_id, valid, n_fine=16, w_loc=5, b_coarse=2, b_fine=2, k_coarse=1, k_open=1, m_bucket=4, tile_size=2, fine_k_beam=1, fine_k_open=1, use_first_order=fo, low_rank=lr, causal_rail_mode=mode_c, return_cert=True)
            _assert_cert_zero_slack(y1, y_ref, c1["cert_l2"], f"1level-fo={fo}-lr={lr}-{mode_c}")
            _assert_cert_zero_slack(yt, y_ref, ct["cert_l2"], f"tree-fo={fo}-lr={lr}-{mode_c}")
            _assert_cert_zero_slack(yg1, y_ref, cg1["cert_l2"], f"geo1-fo={fo}-lr={lr}-{mode_c}")
            _assert_cert_zero_slack(yg2, y_ref, cg2["cert_l2"], f"geo2-fo={fo}-lr={lr}-{mode_c}")
    report["core_certs_zero_slack"] = "100%"

    # 1c. Strict causal future perturbation check (exact 0.0 diff in output & grad at <= t!)
    t_cut = 10
    k_pert = k_m.clone(); v_pert = v_m.clone()
    k_pert[:, 16 + t_cut + 1:] = -k_pert[:, 16 + t_cut + 1:] * 2.5
    v_pert[:, 16 + t_cut + 1:] = v_pert[:, 16 + t_cut + 1:] + 3.7
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=4, k_open=1, q_chunk_size=6)),
        ("tree", retrieve_paged_train_tree, dict(page_size=4, branch_factor=2, k_beam=1, k_open=1, q_chunk_size=6)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=4, b_coarse=4, b_fine=1, k_open=1, m_bucket=4, q_chunk_size=6)),
    ):
        qa = q.clone().requires_grad_(True); ka = k_m.clone().requires_grad_(True); va = v_m.clone().requires_grad_(True)
        qb = q.clone().requires_grad_(True); kb = k_pert.clone().requires_grad_(True); vb = v_pert.clone().requires_grad_(True)
        ya = eng_fn(qa, ka, va, tau, u, doc_id, ev_id, valid, n_fine=16, **kw)
        yb = eng_fn(qb, kb, vb, tau, u, doc_id, ev_id, valid, n_fine=16, **kw)
        assert float((ya[:, :t_cut + 1] - yb[:, :t_cut + 1]).abs().max().item()) == 0.0, f"{eng_nm} future output leak!"
        ya[:, :t_cut + 1].sum().backward(); yb[:, :t_cut + 1].sum().backward()
        assert float((qa.grad[:, :t_cut + 1] - qb.grad[:, :t_cut + 1]).abs().max().item()) == 0.0
        assert float(ka.grad[:, 16 + t_cut + 1:].abs().max().item()) == 0.0
        assert float(va.grad[:, 16 + t_cut + 1:].abs().max().item()) == 0.0
    report["causality_exact_zero_leak"] = "PASS"

    # ===== 2. Permanent Regression B1: `permits` vs strict `le`/`lt` on shared/non-monotone events =====
    q_b1 = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_b1 = torch.zeros((1, 4, 1, 1), dtype=torch.float64)
    v_b1 = torch.tensor([[[[0.0]], [[0.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    d_b1 = torch.zeros((1, 4), dtype=torch.int64)
    for ev_arr, exp_perm in (([0, 0, 0, 1], 0.25), ([0, 1, 0, 3], 1.0 / 3.0)):
        e_b1 = torch.tensor([ev_arr], dtype=torch.int64)
        for eng_fn, kw in (
            (retrieve_paged_train_1level, dict(page_size=2, k_open=0, q_chunk_size=2)),
            (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, q_chunk_size=2)),
            (retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, q_chunk_size=2)),
        ):
            # Default ("le") & "lt": STRICTLY CAUSAL -> y_0 == 0, dv_2 == 0, dk_2 == 0!
            for cm in ("le", "lt"):
                kv = k_b1.clone().requires_grad_(True); vv = v_b1.clone().requires_grad_(True)
                y = eng_fn(q_b1, kv, vv, 1.0, 1.0, d_b1, e_b1, causal_rail_mode=cm, **kw)
                assert float(y[0, 0, 0, 0].item()) == 0.0
                y[0, 0, 0, 0].backward()
                assert float(vv.grad[0, 2, 0, 0].item()) == 0.0
                assert float(kv.grad[0, 2, 0, 0].item()) == 0.0
            # Explicit "permits": matches V66 completed-event bidirectional dense reference!
            yp = eng_fn(q_b1, k_b1, v_b1, 1.0, 1.0, d_b1, e_b1, causal_rail_mode="permits", **kw)
            assert abs(float(yp[0, 0, 0, 0].item()) - exp_perm) < 1e-12
    report["reg_B1"] = "PASS"

    # ===== 3. Permanent Regression B2: Geometric incomplete-event isolation + multi-block prefix retention =====
    q_b2 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    k_b2 = torch.zeros((1, 3, 1, 1), dtype=torch.float64)
    v_b2 = torch.tensor([[[[0.0]], [[1.0]], [[0.0]]]], dtype=torch.float64)
    d_b2 = torch.zeros((1, 3), dtype=torch.int64)
    e_b2 = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    qd_b2 = torch.zeros((1, 1), dtype=torch.int64)
    qe_b2 = torch.zeros((1, 1), dtype=torch.int64)
    qp_b2 = torch.tensor([[2]], dtype=torch.int64)
    for cm in ("permits", "le", "lt"):
        for fo, lr in ((False, None), (True, None), (True, 1)):
            kv = k_b2.clone().requires_grad_(True); vv = v_b2.clone().requires_grad_(True)
            y, aux = retrieve_paged_train_geometric_simplex(
                q_b2, kv, vv, 1.0, 1.0, d_b2, e_b2, q_doc=qd_b2, q_ev=qe_b2, q_rail_pos=qp_b2,
                causal_rail_mode=cm, w_loc=2, b_coarse=1, k_open=0, use_first_order=fo, low_rank=lr, return_cert=True,
            )
            assert float(y.item()) == 0.0, f"B2 leak cm={cm} fo={fo} lr={lr}: y={y.item()}"
            y.sum().backward()
            assert float(vv.grad[0, 1, 0, 0].item()) == 0.0, "B2 forbidden value grad!"
            assert float(kv.grad[0, 1, 0, 0].item()) == 0.0, "B2 forbidden key grad!"
            assert float(aux["cert_l2"].item()) >= 0.0
    # Multi-block test: older blocks [0..1] summarized while boundary block [2] opened exact!
    k_mb = torch.zeros((1, 12, 1, 1), dtype=torch.float64)
    v_mb = torch.tensor([1., 1., 1., 1., 1., 100., 100., 100., 100., 100., 100., 100.], dtype=torch.float64).view(1, 12, 1, 1)
    d_mb = torch.zeros((1, 12), dtype=torch.int64)
    e_mb = torch.tensor([[0, 0, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6]], dtype=torch.int64)
    y_mb, aux_mb = retrieve_paged_train_geometric_simplex(
        torch.ones((1, 1, 1, 1), dtype=torch.float64), k_mb, v_mb, 1.0, 1.0, d_mb, e_mb,
        q_doc=torch.zeros((1, 1), dtype=torch.int64), q_ev=torch.tensor([[2]]), q_rail_pos=torch.tensor([[11]]),
        w_loc=2, b_coarse=1, k_open=0, return_cert=True,
    )
    y_mb_ref = retrieve_dense_reference(
        torch.ones((1, 1, 1, 1), dtype=torch.float64), k_mb, v_mb, 1.0, 1.0, d_mb, e_mb,
        q_doc=torch.zeros((1, 1), dtype=torch.int64), q_ev=torch.tensor([[2]]), q_rail_pos=torch.tensor([[11]]),
    )
    assert abs(float(y_mb.item()) - float(y_mb_ref.item())) < 1e-12  # exact 5/6!
    _assert_cert_zero_slack(y_mb, y_mb_ref, aux_mb["cert_l2"], "B2-multiblock")
    report["reg_B2"] = "PASS"

    # ===== 4. Permanent Regression B3: Invalid-block gap with NaN/Inf =====
    q_b3 = torch.ones((1, 6, 1, 1), dtype=torch.float64)
    k_b3 = torch.tensor([0.0, 0.0, float("nan"), float("nan"), 0.0, 0.0], dtype=torch.float64).view(1, 6, 1, 1)
    v_b3 = torch.tensor([1.0, 1.0, float("inf"), float("nan"), 0.0, 0.0], dtype=torch.float64).view(1, 6, 1, 1)
    d_b3 = torch.tensor([[0, 0, 0, 0, 0, 1]], dtype=torch.int64)
    e_b3 = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int64)
    val_b3 = torch.tensor([[True, True, False, False, True, True]], dtype=torch.bool)
    for cm, exp_y4 in (("permits", 0.5), ("le", 0.5), ("lt", 2.0 / 3.0)):
        vv = v_b3.clone().requires_grad_(True)
        y_g, aux_g = retrieve_paged_train_geometric_simplex(
            q_b3, k_b3, vv, 1.0, 1.0, d_b3, e_b3, val_b3, causal_rail_mode=cm, w_loc=2, b_coarse=1, k_open=0, return_cert=True,
        )
        y_d = retrieve_dense_reference(q_b3, k_b3, v_b3, 1.0, 1.0, d_b3, e_b3, val_b3, causal_rail_mode=cm)
        assert abs(float(y_g[0, 4, 0, 0].item()) - exp_y4) < 1e-12
        _assert_cert_zero_slack(y_g, y_d, aux_g["cert_l2"], f"B3-{cm}")
        y_g[0, 4, 0, 0].backward()
        assert float(vv.grad[0, 0, 0, 0].item()) > 0.1 and float(vv.grad[0, 1, 0, 0].item()) > 0.1
        assert float(vv.grad[0, 2, 0, 0].item()) == 0.0 and float(vv.grad[0, 3, 0, 0].item()) == 0.0
    report["reg_B3"] = "PASS"

    # ===== 5. Permanent Regression B4(A) & B4(B): Strict Future Metadata & Padding-Width Bitwise Invariance =====
    # B4(A): Future-doc event flip
    q_4a = torch.ones((1, 5, 1, 1), dtype=torch.float64)
    k_4a = torch.tensor([-1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64).view(1, 5, 1, 1)
    v_4a = torch.tensor([-1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64).view(1, 5, 1, 1)
    d_4a = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.int64)
    e_4a_1 = torch.tensor([[0, 1, 2, 1, 1]], dtype=torch.int64)
    e_4a_2 = torch.tensor([[0, 1, 2, 1, 0]], dtype=torch.int64)
    for cm in ("permits", "le", "lt"):
        v1 = v_4a.clone().requires_grad_(True); v2 = v_4a.clone().requires_grad_(True)
        y1 = retrieve_paged_train_geometric_simplex(q_4a, k_4a, v1, 1.0, 1.0, d_4a, e_4a_1, causal_rail_mode=cm, w_loc=2, b_coarse=1, k_open=0, q_chunk_size=2)
        y2 = retrieve_paged_train_geometric_simplex(q_4a, k_4a, v2, 1.0, 1.0, d_4a, e_4a_2, causal_rail_mode=cm, w_loc=2, b_coarse=1, k_open=0, q_chunk_size=2)
        assert torch.equal(y1[:, :3], y2[:, :3]), f"B4(A) output changed under {cm}!"
        y1[0, 2, 0, 0].backward(); y2[0, 2, 0, 0].backward()
        assert torch.equal(v1.grad[:, :3], v2.grad[:, :3]), f"B4(A) grad changed under {cm}!"

    # B4(B): Chunk reduction width invariance with catastrophic cancellation `[2**54, 1, ..., -2**54]`
    q_4b = torch.ones((1, 21, 1, 1), dtype=torch.float64)
    k_4b = torch.zeros((1, 21, 1, 1), dtype=torch.float64)
    v_4b = torch.tensor([float(2**54), 1.0, 0.0, 0.0, 0.0, -float(2**54)] + [0.0] * 15, dtype=torch.float64).view(1, 21, 1, 1)
    e_4b = torch.arange(21, dtype=torch.int64).unsqueeze(0)
    d_4b_a = torch.zeros((1, 21), dtype=torch.int64)
    d_4b_b = torch.tensor([[0] * 8 + [1] * 13], dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=7, k_open=0)),
        ("tree", retrieve_paged_train_tree, dict(page_size=7, branch_factor=2, k_beam=0, k_open=0)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=7, b_coarse=1, k_open=0)),
    ):
        ka = k_4b.clone().requires_grad_(True); kb = k_4b.clone().requires_grad_(True)
        ya = eng_fn(q_4b, ka, v_4b, 1.0, 1.0, d_4b_a, e_4b, causal_rail_mode="le", **kw)
        yb = eng_fn(q_4b, kb, v_4b, 1.0, 1.0, d_4b_b, e_4b, causal_rail_mode="le", **kw)
        assert torch.equal(ya[0, 6], yb[0, 6]), f"B4(B) output bitwise diff on {eng_nm}!"
        ya[0, 6].sum().backward(); yb[0, 6].sum().backward()
        assert torch.equal(ka.grad[0, 2], kb.grad[0, 2]), f"B4(B) grad bitwise diff on {eng_nm}!"
    report["reg_B4"] = "PASS"

    # ===== 6. Permanent Regression B5: Stale Prebuilt Pages/Tree Rejected =====
    k_b5 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
    v_b5 = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 2, 1, 1)
    d_cached = torch.tensor([[1, 1]], dtype=torch.int64)
    d_cur = torch.tensor([[0, 1]], dtype=torch.int64)
    e_b5 = torch.zeros((1, 2), dtype=torch.int64)
    cached_p = build_causal_pages_diff(k_b5, v_b5, d_cached, e_b5, page_size=1)
    cached_t = build_causal_tree_diff(k_b5, v_b5, d_cached, e_b5, page_size=1, branch_factor=2)
    for fn, obj_kw in (
        (retrieve_paged_train_1level, dict(pages=cached_p)),
        (retrieve_paged_train_tree, dict(tree=cached_t)),
    ):
        raised = False
        try:
            fn(torch.ones((1, 2, 1, 1), dtype=torch.float64), k_b5, v_b5, 1.0, 1.0, d_cur, e_b5, causal_rail_mode="lt", **obj_kw)
        except ValueError:
            raised = True
        assert raised, "B5 failed to reject stale prebuilt pages/tree!"
    report["reg_B5"] = "PASS"

    # ===== 7. Permanent Regression B6(A/B/C/D): Subnormal, Overflow, Zero-Slack m_bound, Extreme tau/u =====
    # B6(A): FP16 2^-24 & FP32 2^-149 subnormal rounding cert
    for dt, val_m in ((torch.float16, 2.0 ** -24), (torch.float32, 2.0 ** -149)):
        qs = torch.ones((1, 1, 1, 1), dtype=dt)
        ks = torch.zeros((1, 1, 1, 1), dtype=dt)
        vs = torch.full((1, 1, 1, 1), val_m, dtype=dt)
        ds = torch.zeros((1, 1), dtype=torch.int64)
        exact_real = torch.full((1, 1, 1, 1), 0.5 * val_m, dtype=torch.float64)
        for eng_fn, kw in (
            (retrieve_paged_train_1level, dict(page_size=1, k_open=0)),
            (retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0)),
            (retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0)),
        ):
            ys, aux = eng_fn(qs, ks, vs, 1.0, 1.0, ds, ds, return_cert=True, **kw)
            _assert_cert_zero_slack(ys, exact_real, aux["cert_l2"], f"B6A-{dt}")

    # B6(B): FP16 40000 & FP32 2e38 first-order cast overflow -> cert == inf!
    for dt, amp in ((torch.float16, 40000.0), (torch.float32, 2e38)):
        qb = torch.ones((1, 3, 1, 1), dtype=dt)
        kb = torch.tensor([-1.0, 1.0, 0.0], dtype=dt).view(1, 3, 1, 1)
        vb = torch.tensor([-amp, amp, 0.0], dtype=dt).view(1, 3, 1, 1)
        db = torch.zeros((1, 3), dtype=torch.int64)
        eb = torch.arange(3, dtype=torch.int64).unsqueeze(0)
        for eng_fn, kw in (
            (retrieve_paged_train_1level, dict(page_size=2, k_open=0)),
            (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0)),
            (retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0)),
        ):
            yb, aux = eng_fn(qb, kb, vb, 3.0, 1.0, db, eb, causal_rail_mode="lt", use_first_order=True, return_cert=True, **kw)
            assert torch.isinf(yb[0, 2, 0, 0]) and torch.isinf(aux["cert_l2"][0, 0, 2]), f"B6B finite cert on overflow ({dt})!"

    # B6(C): Zero-slack m_bound=0 rejected when v = 5e-13!
    qb6c = torch.ones((1, 3, 1, 1), dtype=torch.float64)
    kb6c = torch.tensor([-1.0, 1.0, 0.0], dtype=torch.float64).view(1, 3, 1, 1)
    vb6c = torch.tensor([-5e-13, 5e-13, 0.0], dtype=torch.float64).view(1, 3, 1, 1)
    db6c = torch.zeros((1, 3), dtype=torch.int64)
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=2, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0)),
    ):
        raised = False
        try:
            eng_fn(qb6c, kb6c, vb6c, 1.0, 1.0, db6c, db6c, m_bound=0.0, return_cert=True, **kw)
        except ValueError:
            raised = True
        assert raised, "B6(C) accepted m_bound=0 with v=5e-13!"

    # B6(D): tau = 1e308 score overflow -> cert = inf; u = 2^-1074 -> exact du = -0.25!
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=1, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0)),
    ):
        y_ov, aux_ov = eng_fn(
            torch.full((1, 1, 1, 1), 2.0, dtype=torch.float64),
            torch.ones((1, 1, 1, 1), dtype=torch.float64),
            torch.ones((1, 1, 1, 1), dtype=torch.float64),
            1e308, 1.0, torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64),
            return_cert=True, **kw,
        )
        assert torch.isinf(aux_ov["cert_l2"][0, 0, 0]), "B6(D) finite cert on tau=1e308 overflow!"

        u_sub = torch.tensor([2.0 ** -1074], dtype=torch.float64, requires_grad=True)
        y_su = eng_fn(
            torch.ones((1, 1, 1, 1), dtype=torch.float64),
            torch.zeros((1, 1, 1, 1), dtype=torch.float64),
            torch.full((1, 1, 1, 1), 0.25, dtype=torch.float64),
            1.0, u_sub, torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64), **kw,
        )
        y_su.sum().backward()
        assert abs(float(u_sub.grad.item()) - (-0.25)) < 1e-12, f"B6(D) u=2^-1074 grad={u_sub.grad.item()}"
    report["reg_B6"] = "PASS"

    # ===== 8. Permanent Regression B7: Unvalidated non-unit anchor rejected + built-in FP64 outward radius =====
    bad_spec = GeometricConeSpec(
        d_mem=1, b_coarse=1, b_fine=1, b_cells=1, scheme="cross_polytope",
        coarse_anchors=torch.tensor([[0.5]], dtype=torch.float64),
        cell_anchors=torch.tensor([[0.5]], dtype=torch.float64),
        cell_to_coarse=torch.tensor([0], dtype=torch.int64), sub_anchors=None,
        cell_bases=torch.ones((1, 1, 1), dtype=torch.float64),
        coarse_bases=torch.ones((1, 1, 1), dtype=torch.float64),
    )
    raised_b7 = False
    try:
        build_causal_geometric_prefix_diff(
            torch.tensor([-1.0, 1.0], dtype=torch.float64).view(1, 2, 1, 1),
            torch.zeros((1, 2, 1, 1), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64),
            w_loc=2, cones=bad_spec,
        )
    except ValueError:
        raised_b7 = True
    assert raised_b7, "B7 failed to reject non-unit anchor a=0.5!"

    spec2 = build_geometric_cone_anchors(2, b_coarse=1)
    a2 = spec2.cell_anchors[0]
    keys_b7 = torch.stack((a2, a2 * (1.0 - 2.0 ** -49)), dim=0).view(1, 2, 1, 2)
    idx_b7 = build_causal_geometric_prefix_diff(
        keys_b7, torch.zeros_like(keys_b7),
        torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64),
        w_loc=2, cones=spec2,
    )
    kb_s = idx_b7.k_bar_pre[0, 0, 0, 0]
    true_max_d = float(_safe_l2_norm(keys_b7[0, :, 0, :] - kb_s, dim=-1, keepdim=False).max().item())
    assert float(idx_b7.r_pre[0, 0, 0, 0].item()) >= true_max_d, f"B7 r_pre={idx_b7.r_pre[0,0,0,0].item()} < true={true_max_d}"
    report["reg_B7"] = "PASS"

    # ===== 9. Permanent Regression B8: Parallel-axis centered covariance, conservative eta & 2-level zero-SVD =====
    kv_b8 = torch.tensor([1.0, 1.0 - 2.0 ** -30], dtype=torch.float64).view(1, 2, 1, 1)
    idx_b8 = build_causal_geometric_prefix_diff(
        kv_b8, kv_b8, torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64),
        w_loc=2, b_coarse=1, b_fine=1, use_first_order=True, low_rank=1,
    )
    assert abs(float(idx_b8.cov_b_pre[0, 0, 0, 0, 0, 0].item()) - (2.0 ** -61)) < 1e-34, "B8 parallel-axis covariance lost precision!"
    # Truncated d=2, r=1 case
    kv_b8_2 = torch.stack((a2, a2 * (1.0 - 2.0 ** -30)), dim=0).view(1, 2, 1, 2)
    idx_b8_2 = build_causal_geometric_prefix_diff(
        kv_b8_2, kv_b8_2, torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64),
        w_loc=2, cones=spec2, use_first_order=True, low_rank=1,
    )
    k_c_2 = kv_b8_2[0, :, 0, :]
    c_true_2 = (k_c_2.mT @ (k_c_2 - k_c_2.mean(dim=0, keepdim=True)))
    p_2 = spec2.cell_bases[0, :, :1]
    res_2 = float(torch.linalg.svdvals(c_true_2 - idx_b8_2.cov_b_pre[0, 0, 0, 0] @ p_2.mT)[0].item())
    assert float(idx_b8_2.cov_eta_pre[0, 0, 0, 0].item()) >= res_2, "B8 truncated eta < residual!"
    # SVD residual C = [[2, 1], [0, 0]], r=1
    c_svd = torch.tensor([[[2.0, 1.0], [0.0, 0.0]]], dtype=torch.float64)
    _, _, eta_svd, _ = _factorize_cov_diff(c_svd, 1)
    assert float(eta_svd[0].item()) >= 5.0751e-17, f"B8 SVD eta={eta_svd[0].item()} < 5.0751e-17!"
    # 2-level geometric low-rank MUST use ZERO SVDs!
    idx_2l = build_causal_geometric_prefix_diff(
        k_m[:, 16:], v_m[:, 16:], doc_id[:, 16:], ev_id[:, 16:], valid[:, 16:],
        w_loc=4, b_coarse=2, b_fine=2, use_first_order=True, low_rank=2,
    )
    assert idx_2l.svd_calls == 0, f"B8/B12 2-level geo used {idx_2l.svd_calls} SVDs!"
    report["reg_B8"] = "PASS"

    # ===== 10. Permanent Regression B9: Exact Gap-Aware Truncated SVD Derivatives =====
    c_b9 = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    b9_fac, a9_fac = _GapAwareTruncatedSVDFn.apply(c_b9, 1)
    (b9_fac @ a9_fac.mT)[0, 1].backward()
    assert abs(float(c_b9.grad[0, 1].item()) - (4.0 / 3.0)) < 1e-12, f"B9 dChat_01/dC_01 = {c_b9.grad[0,1].item()} != 4/3"
    # Degenerate C=0 and C=I: 100% finite, zero NaN!
    for c_deg in (torch.zeros((3, 3), dtype=torch.float64), torch.eye(3, dtype=torch.float64)):
        cd = c_deg.clone().requires_grad_(True)
        bf, af = _GapAwareTruncatedSVDFn.apply(cd, 2)
        (bf @ af.mT).sum().backward()
        assert torch.isfinite(cd.grad).all()
    # End-to-end page `[e1, -e1, e2, -e2]`, vals `[e1, -e1, 0.5 e2, -0.5 e2]`, q = e2, r=1 -> exact FD 0.4666667!
    k_e2e = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], dtype=torch.float64).view(1, 4, 1, 2)
    v_e2e = torch.tensor([[1., 0.], [-1., 0.], [0., 0.5], [0., -0.5]], dtype=torch.float64).view(1, 4, 1, 2)
    q_e2e = torch.tensor([[0., 1.]], dtype=torch.float64).view(1, 1, 1, 2)
    d_e2e = torch.zeros((1, 4), dtype=torch.int64)
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=4, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=4, branch_factor=2, k_beam=0, k_open=0)),
    ):
        kv = k_e2e.clone().requires_grad_(True)
        y_e = eng_fn(q_e2e, kv, v_e2e, 1.0, 1.0, d_e2e, d_e2e, q_doc=torch.zeros((1, 1), dtype=torch.int64),
                     q_ev=torch.zeros((1, 1), dtype=torch.int64), q_rail_pos=torch.tensor([[3]]),
                     use_first_order=True, low_rank=1, **kw)
        y_e[0, 0, 0, 0].backward()
        ag_g = float(kv.grad[0, 0, 0, 1].item())
        eps_fd = 1e-6
        kp = k_e2e.clone(); kp[0, 0, 0, 1] += eps_fd
        km = k_e2e.clone(); km[0, 0, 0, 1] -= eps_fd
        yp = eng_fn(q_e2e, kp, v_e2e, 1.0, 1.0, d_e2e, d_e2e, q_doc=torch.zeros((1, 1), dtype=torch.int64),
                    q_ev=torch.zeros((1, 1), dtype=torch.int64), q_rail_pos=torch.tensor([[3]]),
                    use_first_order=True, low_rank=1, **kw)[0, 0, 0, 0].item()
        ym = eng_fn(q_e2e, km, v_e2e, 1.0, 1.0, d_e2e, d_e2e, q_doc=torch.zeros((1, 1), dtype=torch.int64),
                    q_ev=torch.zeros((1, 1), dtype=torch.int64), q_rail_pos=torch.tensor([[3]]),
                    use_first_order=True, low_rank=1, **kw)[0, 0, 0, 0].item()
        fd_g = (yp - ym) / (2.0 * eps_fd)
        assert abs(ag_g - fd_g) < 1e-7, f"B9 end-to-end grad mismatch: autograd={ag_g} vs fd={fd_g}"
    report["reg_B9"] = "PASS"

    # ===== 11. Full Autograd Gradcheck across ALL 3 engines (zero-order & low-rank first-order) =====
    qg, kg, vg, taug, ug, dg, eg, valg = _make_clustered_data(1, 10, 2, 4, n_fine=4, seed=77)
    qg.requires_grad_(True); kg.requires_grad_(True); vg.requires_grad_(True)
    taug.requires_grad_(True); ug.requires_grad_(True)
    for eng_nm, fn in (
        ("1level_fo_lr", lambda qq, kk, vv, tt, uu: retrieve_paged_train_1level(qq, kk, vv, tt, uu, dg, eg, valg, n_fine=4, page_size=3, tile_size=2, k_open=1, q_chunk_size=4, use_first_order=True, low_rank=2)),
        ("tree_fo_lr", lambda qq, kk, vv, tt, uu: retrieve_paged_train_tree(qq, kk, vv, tt, uu, dg, eg, valg, n_fine=4, page_size=3, tile_size=2, branch_factor=2, k_beam=1, k_open=1, q_chunk_size=4, use_first_order=True, low_rank=2)),
        ("geo_fo_lr", lambda qq, kk, vv, tt, uu: retrieve_paged_train_geometric_simplex(qq, kk, vv, tt, uu, dg, eg, valg, n_fine=4, w_loc=3, b_coarse=2, b_fine=2, k_coarse=1, k_open=1, m_bucket=2, tile_size=2, fine_k_beam=1, fine_k_open=1, q_chunk_size=4, use_first_order=True, low_rank=2)),
    ):
        assert torch.autograd.gradcheck(fn, (qg, kg, vg, taug, ug), eps=1e-6, atol=1e-4, rtol=1e-3, fast_mode=True), f"gradcheck failed on {eng_nm}"
    report["gradcheck_all_engines_low_rank"] = "PASS"

    # ===== 12. Permanent Regression B10 & B11: Dispatch Instrumentation & O(N) Scan Memory =====
    class _BwdDispatchCounter(TorchDispatchMode):
        def __init__(self, n_len: int, d_len: int, p_sz: int = 8):
            self.n_len = n_len; self.d_len = d_len; self.p_sz = p_sz
            self.full_slice_bwd = 0; self.full_mem_zeros = 0; self.max_grid_elems = 0
            self._full_mem_shapes = {
                (1, n_len, 1, d_len), (1, 1, n_len, d_len), (1, 1, n_len // p_sz, p_sz, d_len),
            }
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            fname = str(func)
            if "slice_backward" in fname and isinstance(out, torch.Tensor) and out.numel() >= self.n_len * self.d_len:
                self.full_slice_bwd += 1
            if ("new_zeros" in fname or "zeros_like" in fname or "aten.zeros." in fname) and isinstance(out, torch.Tensor) and tuple(out.shape) in self._full_mem_shapes:
                self.full_mem_zeros += 1
            if isinstance(out, torch.Tensor) and out.ndim >= 3 and out.size(-1) >= 32 and out.size(-2) >= 32:
                self.max_grid_elems = max(self.max_grid_elems, int(out.numel()))
            return out

    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=8, k_open=1, q_chunk_size=8)),
        ("tree", retrieve_paged_train_tree, dict(page_size=8, branch_factor=2, k_beam=1, k_open=1, q_chunk_size=8)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=8, b_coarse=4, k_open=1, m_bucket=8, q_chunk_size=8)),
    ):
        nz_counts = []
        for n_sz in (64, 128, 256):
            qi, ki, vi, ti, ui, di, ei, vali = _make_clustered_data(1, n_sz, 1, 4, seed=55)
            qi.requires_grad_(True); ki.requires_grad_(True); vi.requires_grad_(True)
            yi = eng_fn(qi, ki, vi, ti, ui, di, ei, vali, **kw)
            cnt = _BwdDispatchCounter(n_sz, 4, 8)
            with cnt:
                yi.sum().backward()
            assert cnt.full_slice_bwd == 0, f"B10 {eng_nm} N={n_sz} had {cnt.full_slice_bwd} full slice_backward ops!"
            nz_counts.append(cnt.full_mem_zeros)
        # Constant O(1) full-memory zero allocations across N = 64, 128, 256 (3 for 1level/tree, 7 for sharded geo)!
        assert nz_counts[0] == nz_counts[1] == nz_counts[2] <= 7, f"B10 {eng_nm} full-mem zeros grew with N: {nz_counts}"

    # B11: O(1) saved buffers on `_SegmentedMinMaxScanFn` & `_ParallelAxisCenterScanFn` across n_blk = 64..512!
    for n_b in (64, 128, 256, 512):
        saved_mm: list[int] = []
        x_mm = torch.randn((1, 1, n_b, 2, 2), dtype=torch.float64, requires_grad=True)
        rid_mm = torch.zeros((1, n_b), dtype=torch.int64)
        def _pack_mm(t):
            if t.numel() >= n_b * 4:
                saved_mm.append(t.numel())
            return t
        with torch.autograd.graph.saved_tensors_hooks(_pack_mm, lambda t: t):
            _SegmentedMinMaxScanFn.apply(x_mm, rid_mm, True).sum().backward()
        assert len(saved_mm) == 1, f"B11 SegMinMax saved {len(saved_mm)} full buffers at n_blk={n_b}"

        saved_pa: list[int] = []
        w_pa = torch.ones((1, 1, n_b, 2), dtype=torch.float64, requires_grad=True)
        kb_pa = torch.randn((1, 1, n_b, 2, 2), dtype=torch.float64, requires_grad=True)
        v_pa = torch.randn((1, 1, n_b, 2, 2), dtype=torch.float64, requires_grad=True)
        b_pa = torch.zeros((1,), dtype=torch.float64)
        def _pack_pa(t):
            if t.numel() >= n_b * 2:
                saved_pa.append(t.numel())
            return t
        with torch.autograd.graph.saved_tensors_hooks(_pack_pa, lambda t: t):
            out_pa = _ParallelAxisCenterScanFn.apply(w_pa, kb_pa, v_pa, b_pa, rid_mm, b_pa, "none")
            (out_pa[0].sum() + out_pa[1].sum() + out_pa[2].sum()).backward()
        assert len(saved_pa) == 3, f"B11 ParallelAxis saved {len(saved_pa)} full buffers at n_blk={n_b} (expected constant 3!)"

    # B11: Hard memory cap resists caller `q_chunk_size=512` at N=512, page_size=4!
    q512, k512, v512, t512, u512, d512, e512, val512 = _make_clustered_data(1, 512, 1, 2, seed=99)
    cnt512 = _BwdDispatchCounter(512, 2)
    with cnt512:
        retrieve_paged_train_1level(q512, k512, v512, t512, u512, d512, e512, val512, page_size=4, k_open=1, q_chunk_size=512)
    assert cnt512.max_grid_elems <= 32768, f"B11 hard cap breached: max_grid_elems={cnt512.max_grid_elems}"
    report["reg_B10_B11"] = "PASS"

    # ===== 13. Permanent Regression B12: Execution-Aligned MACs & Telemetry =====
    d_alt = torch.tensor([[0, 1] * 8], dtype=torch.int64)
    e_alt = torch.zeros((1, 16), dtype=torch.int64)
    q_alt = torch.ones((1, 16, 1, 2), dtype=torch.float64)
    _, aux_alt = retrieve_paged_train_geometric_simplex(q_alt, q_alt, q_alt, 1.0, 1.0, d_alt, e_alt, w_loc=2, b_coarse=1, k_open=0, causal_rail_mode="permits", return_cert=True)
    assert aux_alt["executed_ops"]["fallback_queries"] == 16
    assert aux_alt["executed_ops"]["qk_passes"] == 1
    assert aux_alt["executed_ops"]["active_exact_record_evals"] == 256
    assert aux_alt["executed_ops"]["padded_exact_record_evals"] == 256
    assert aux_alt["executed_ops"]["executed_exact_macs_padded"] == 1024
    assert aux_alt["executed_ops"]["executed_exact_macs_est"] == 1024
    m_geo_def = estimate_subquad_semantic_macs(1024, 0, 4, 64, "geometric_simplex")
    assert (m_geo_def["w_loc"], m_geo_def["b_coarse"], m_geo_def["b_fine"], m_geo_def["m_bucket"]) == (16, 16, 1, 16)
    assert m_geo_def["svd_calls"] == 0 and m_geo_def["modeled_reference_upper_bound_macs"] >= m_geo_def["idealized_asymptotic_macs"]
    assert m_geo_def["estimator_scope"] == "static_analytical_model_not_measured_runtime"
    assert m_geo_def["assumptions"]["monotone_events_within_doc"] is True
    assert m_geo_def["assumptions"]["contiguous_doc_ids"] is True
    report["reg_B12"] = "PASS"

    # ===== 14. Permanent Regression B13: Empty-Set, FP16 Overflow, Scalar tau/u, N=0, u=NaN, 1e308 Keys =====
    # N=1, lt trainable Q/K/V backward
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=1)),
        (retrieve_paged_train_tree, dict(page_size=1, branch_factor=2)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1)),
    ):
        q1 = torch.ones((1, 1, 1, 2), dtype=torch.float64, requires_grad=True)
        k1 = torch.ones((1, 1, 1, 2), dtype=torch.float64, requires_grad=True)
        v1 = torch.ones((1, 1, 1, 2), dtype=torch.float64, requires_grad=True)
        y1 = eng_fn(q1, k1, v1, 1.0, 1.0, torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64), causal_rail_mode="lt", **kw)
        assert y1.requires_grad and float(y1.abs().max().item()) == 0.0
        y1.sum().backward()
        assert torch.isfinite(q1.grad).all() and torch.isfinite(k1.grad).all() and torch.isfinite(v1.grad).all()

        # All-invalid memory + FP16 [40000, 40000] queries + ignored u=NaN with valid null_logit + scalar tau
        q_fp16 = torch.full((1, 2, 1, 2), 40000.0, dtype=torch.float16, requires_grad=True)
        k_fp16 = torch.zeros((1, 2, 1, 2), dtype=torch.float16, requires_grad=True)
        v_fp16 = torch.zeros((1, 2, 1, 2), dtype=torch.float16, requires_grad=True)
        y_inv, aux_inv = eng_fn(
            q_fp16, k_fp16, v_fp16, 1.0, torch.tensor([float("nan")]),
            torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64),
            torch.zeros((1, 2), dtype=torch.bool), null_logit=0.0, return_cert=True, **kw,
        )
        assert torch.isfinite(y_inv).all() and float(y_inv.abs().max().item()) == 0.0
        y_inv.sum().backward()
        assert torch.isfinite(q_fp16.grad).all() and float(q_fp16.grad.abs().max().item()) == 0.0

    # N=0 geometric prefix builder
    empty_geo = build_causal_geometric_prefix_diff(
        torch.zeros((1, 0, 1, 2), dtype=torch.float64), torch.zeros((1, 0, 1, 2), dtype=torch.float64),
        torch.zeros((1, 0), dtype=torch.int64), torch.zeros((1, 0), dtype=torch.int64),
    )
    assert empty_geo.n_rail == 0 and empty_geo.n_blk == 0

    # Future finite keys [1e308, 1e308] zero-NaN backward in ALL 3 engines!
    q_big = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_big = torch.tensor([0.0, 0.0, 1e308, 1e308], dtype=torch.float64).view(1, 4, 1, 1)
    v_big = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    d_big = torch.zeros((1, 4), dtype=torch.int64)
    e_big = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=2, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0)),
    ):
        qb = q_big.clone().requires_grad_(True); kb = k_big.clone().requires_grad_(True); vb = v_big.clone().requires_grad_(True)
        yb, aux_b = eng_fn(qb, kb, vb, 1.0, 1.0, d_big, e_big, causal_rail_mode="le", return_cert=True, **kw)
        assert abs(float(yb[0, 1, 0, 0].item()) - (2.0 / 3.0)) < 1e-12
        assert torch.isfinite(aux_b["cert_l2"][0, 0, 1]) and torch.isinf(aux_b["cert_l2"][0, 0, 2])
        yb[0, 1, 0, 0].backward()
        assert torch.isfinite(qb.grad).all() and torch.isfinite(kb.grad).all() and torch.isfinite(vb.grad).all()
        assert float(kb.grad[0, 2:].abs().max().item()) == 0.0
    report["reg_B13"] = "PASS"

    # ===== 15. Permanent Regression B14: Exact V67 Head Adapter Zero-Slack Cert Parity =====
    v66 = _import_v66()
    v67_str = str(V67_DIR)
    if v67_str not in sys.path:
        sys.path.insert(0, v67_str)
    import models_chord_v67 as v67  # type: ignore

    head = v67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=2, page_size=1, open_pages=1)
    with torch.no_grad():
        head.wq.weight.copy_(torch.tensor([[0.5], [0.8]]))
        head.wk_rail.weight.copy_(torch.tensor([[0.8], [-0.5]]))
        head.wv_rail.weight.copy_(torch.tensor([[10.0], [0.0]]))
        head.log_tau.fill_(4.0)
        head.null_logit.fill_(0.0)
    h_b14 = torch.ones((1, 1, 1), dtype=torch.float32)
    meta_b14 = v66.MultimodalBatchMeta(
        lexical_id=torch.zeros((1, 1), dtype=torch.int64),
        is_lex=torch.ones((1, 1), dtype=torch.bool),
        modality=torch.zeros((1, 1), dtype=torch.int64),
        doc_id=torch.zeros((1, 1), dtype=torch.int64),
        event_id=torch.zeros((1, 1), dtype=torch.int64),
        span_id=torch.zeros((1, 1), dtype=torch.int64),
    )
    with v66._autocast_disabled(h_b14.device):
        km14, vm14, md14, me14, mv14, _, mnf14 = head._build_memory(h_b14, meta_b14, return_nonfin=True)
        q14 = v66._safe_l2_normalize(head.wq(h_b14).float().view(1, 1, 1, 2), eps=1e-6)
        vis14 = mv14.unsqueeze(1) & (md14.unsqueeze(1) == meta_b14.doc_id.unsqueeze(2)) & (me14.unsqueeze(1) <= meta_b14.event_id.unsqueeze(2))
        y_v67_dense, _ = head.retrieve_dense(q14, km14, vm14, vis14, need_weights=False, mem_nonfin_bm=mnf14)
    for m_nm in ("paged_1level", "tree", "geometric_simplex"):
        y_ad, aux_ad = semantic_head_retrieve_subquad(head, h_b14, meta_b14, mode=m_nm, page_size=1, k_open=4, return_cert=True)
        _assert_cert_zero_slack(y_ad, y_v67_dense, aux_ad["cert_l2"], f"B14-{m_nm}")
    report["reg_B14"] = "PASS"

    # ===== 16. Permanent Regressions A3, A4, A5 =====
    # A3: 4 tokens in 1 cone, w_loc=2, m_bucket=2 -> opens 2 recent tokens exact & summarizes 2 older!
    q_a3 = torch.ones((1, 5, 1, 1), dtype=torch.float64)
    k_a3 = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0], dtype=torch.float64).view(1, 5, 1, 1)
    v_a3 = torch.tensor([1.0, 2.0, 3.0, 4.0, 0.0], dtype=torch.float64).view(1, 5, 1, 1)
    d_a3 = torch.zeros((1, 5), dtype=torch.int64)
    e_a3 = torch.arange(5, dtype=torch.int64).unsqueeze(0)
    y_a3, aux_a3 = retrieve_paged_train_geometric_simplex(
        q_a3[:, 4:5], k_a3, v_a3, 1.0, 1.0, d_a3, e_a3,
        q_doc=d_a3[:, 4:5], q_ev=e_a3[:, 4:5], q_rail_pos=torch.tensor([[4]]),
        w_loc=2, b_coarse=1, k_open=1, m_bucket=2, return_cert=True,
    )
    # 2 tokens in blk 2 (padded w_loc=2) + 2 opened cone tokens in blk 1 = 4 exact record evals!
    assert aux_a3["executed_ops"]["exact_record_evals"] == 4, f"A3 expected 4 exact evals (2 local + 2 cone), got {aux_a3['executed_ops']}"
    y_a3_ref = retrieve_dense_reference(q_a3[:, 4:5], k_a3, v_a3, 1.0, 1.0, d_a3, e_a3, q_doc=d_a3[:, 4:5], q_ev=e_a3[:, 4:5], q_rail_pos=torch.tensor([[4]]))
    _assert_cert_zero_slack(y_a3, y_a3_ref, aux_a3["cert_l2"], "A3-m_bucket")

    # A4: True 2D Morton spatial quadtree on 4x4 tiles (8x8 patches, tile_size=2 -> 16 tiles)
    perm_4x4 = _spatial_tile_perm_2d(64, 2, torch.device("cpu"))
    assert perm_4x4 is not None
    # First 4 tiles (16 patches) MUST be exact top-left 4x4 pixel quadrant (y in 0..3, x in 0..3)!
    tl_patches = set(int(x) for x in perm_4x4[:16].tolist())
    expected_tl = {y * 8 + x for y in range(4) for x in range(4)}
    assert tl_patches == expected_tl, f"A4 Morton quadtree failed: {tl_patches} != {expected_tl}"

    # A5: Non-integral doc_id rejected; q_rail_pos=-1 consistent; foreign 1e6 payload zero cert impact!
    raised_a5 = False
    try:
        retrieve_paged_train_1level(
            torch.ones((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1)),
            1.0, 1.0, torch.tensor([[0.1, 0.9]]), torch.zeros((1, 2), dtype=torch.int64),
        )
    except TypeError:
        raised_a5 = True
    assert raised_a5, "A5 failed to reject float doc_id!"

    # Negative q_rail_pos=-1, lt, 1 fine + 1 rail -> ALL 4 return 0.5!
    qf1 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    kf1 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
    vf1 = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 2, 1, 1)
    df1 = torch.zeros((1, 2), dtype=torch.int64)
    for fn, kw in (
        (retrieve_dense_reference, {}),
        (retrieve_paged_train_1level, dict(page_size=1)),
        (retrieve_paged_train_tree, dict(page_size=1, branch_factor=2)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1)),
    ):
        y_neg = fn(qf1, kf1, vf1, 1.0, 1.0, df1, df1, n_fine=1, q_doc=torch.zeros((1, 1), dtype=torch.int64),
                   q_ev=torch.zeros((1, 1), dtype=torch.int64), q_rail_pos=torch.tensor([[-1]]), causal_rail_mode="lt", **kw)
        assert abs(float(y_neg.item()) - 0.5) < 1e-12, f"A5 negative q_rail_pos mismatch: {y_neg.item()}"

    # Invisible foreign-doc 1e6 payload causes 0.0 bitwise change in doc 0's cert!
    q_iso = torch.ones((1, 4, 1, 2), dtype=torch.float64)
    k_iso = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]], dtype=torch.float64).view(1, 4, 1, 2)
    v_iso_0 = torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]], dtype=torch.float64).view(1, 4, 1, 2)
    v_iso_big = torch.tensor([[1., 0.], [0., 1.], [1e6, 0.], [0., 1e6]], dtype=torch.float64).view(1, 4, 1, 2)
    d_iso = torch.tensor([[0, 0, 1, 1]], dtype=torch.int64)
    e_iso = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=2, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0)),
    ):
        _, c_a = eng_fn(q_iso, k_iso, v_iso_0, 1.0, 1.0, d_iso, e_iso, return_cert=True, **kw)
        _, c_b = eng_fn(q_iso, k_iso, v_iso_big, 1.0, 1.0, d_iso, e_iso, return_cert=True, **kw)
        assert torch.equal(c_a["cert_l2"][:, :, :2], c_b["cert_l2"][:, :, :2]), "A5 invisible 1e6 payload leaked into doc-0 cert!"
    report["reg_A3_A4_A5"] = "PASS"

    # ===== 16b. Permanent Round 2 Astra Regressions (R2-1 .. R2-13, A5, A6) =====
    # A6: Negative checks confirming `_assert_cert_zero_slack` NEVER masks NaN or Inf!
    for bad_sub, bad_ref, bad_c, allow_nf in (
        (torch.tensor([[[[float("nan")]]]]), torch.zeros((1, 1, 1, 1)), torch.zeros((1, 1, 1)), False),
        (torch.tensor([[[[float("inf")]]]]), torch.zeros((1, 1, 1, 1)), torch.zeros((1, 1, 1)), False),
        (torch.zeros((1, 1, 1, 1)), torch.tensor([[[[float("nan")]]]]), torch.zeros((1, 1, 1)), False),
        (torch.tensor([[[[float("nan")]]]]), torch.zeros((1, 1, 1, 1)), torch.zeros((1, 1, 1)), True),
        (torch.zeros((1, 1, 1, 1)), torch.zeros((1, 1, 1, 1)), torch.tensor([[[float("nan")]]]), False),
    ):
        caught_a6 = False
        try:
            _assert_cert_zero_slack(bad_sub, bad_ref, bad_c, "A6-neg", allow_nonfinite=allow_nf)
        except AssertionError:
            caught_a6 = True
        assert caught_a6, "A6 oracle failed to reject NaN/Inf!"

    # A5: Morton 2D order at `tile_size == 1` puts top-left 2x2 `{0, 1, 4, 5}` first!
    perm_t1 = _spatial_tile_perm_2d(16, 1, torch.device("cpu"))
    assert perm_t1 is not None and set(int(x) for x in perm_t1[:4].tolist()) == {0, 1, 4, 5}

    # R2-1: Prebuilt pages/tree reject mutated doc metadata AND independent equal-valued trainable tensor!
    k_r1 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
    v_r1_a = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 2, 1, 1).requires_grad_(True)
    d_r1 = torch.tensor([[0, 0]], dtype=torch.int64)
    e_r1 = torch.tensor([[0, 1]], dtype=torch.int64)
    p_r1 = build_causal_pages_diff(k_r1, v_r1_a, d_r1, e_r1, page_size=1)
    t_r1 = build_causal_tree_diff(k_r1, v_r1_a, d_r1, e_r1, page_size=1, branch_factor=2)
    d_r1[0, 0] = 1  # in-place mutation of caller's doc_id!
    for fn_r1, kw_r1 in (
        (retrieve_paged_train_1level, dict(pages=p_r1)),
        (retrieve_paged_train_tree, dict(tree=t_r1)),
    ):
        raised_mut = False
        try:
            fn_r1(torch.ones((1, 2, 1, 1), dtype=torch.float64), k_r1, v_r1_a, 1.0, 1.0, d_r1, e_r1, **kw_r1)
        except ValueError:
            raised_mut = True
        assert raised_mut, "R2-1 failed to reject in-place mutated doc_id on prebuilt pages/tree!"
        v_r1_b = v_r1_a.detach().clone().requires_grad_(True)  # independent tensor with identical values!
        raised_indep = False
        try:
            fn_r1(torch.ones((1, 2, 1, 1), dtype=torch.float64), k_r1, v_r1_b, 1.0, 1.0, torch.tensor([[0, 0]]), e_r1, **kw_r1)
        except ValueError:
            raised_indep = True
        assert raised_indep, "R2-1 failed to reject independent trainable v_mem on prebuilt pages/tree!"

    # R2-2: In-place mutation of doc_id BETWEEN forward and backward cannot leak grads in ANY engine!
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=1, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0)),
    ):
        d_r2 = torch.tensor([[1, 0]], dtype=torch.int64)
        e_r2 = torch.tensor([[0, 1]], dtype=torch.int64)
        v_r2 = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 2, 1, 1).requires_grad_(True)
        y_r2 = eng_fn(torch.ones((1, 2, 1, 1), dtype=torch.float64), torch.zeros((1, 2, 1, 1), dtype=torch.float64), v_r2, 1.0, 1.0, d_r2, e_r2, **kw)
        assert float(y_r2[0, 1, 0, 0].item()) == 0.0
        d_r2[0, 0] = 0  # mutate doc_id BEFORE backward!
        y_r2[0, 1, 0, 0].backward()
        assert float(v_r2.grad[0, 0, 0, 0].item()) == 0.0, "R2-2 doc mutation between fwd and bwd leaked gradient!"

    # R2-3: Full int64 doc_id range (`2**62`, `2**63 - 1`, `-2**63`) in geometric engine!
    for d_big_val in (1 << 62, (1 << 63) - 1, -(1 << 63)):
        d_r3 = torch.tensor([[d_big_val, d_big_val]], dtype=torch.int64)
        e_r3 = torch.tensor([[0, 1]], dtype=torch.int64)
        q_r3 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
        k_r3 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
        v_r3 = torch.tensor([1.0, 1.0], dtype=torch.float64).view(1, 2, 1, 1)
        for cm in ("permits", "le", "lt"):
            yg_r3 = retrieve_paged_train_geometric_simplex(q_r3, k_r3, v_r3, 1.0, 1.0, d_r3, e_r3, causal_rail_mode=cm, w_loc=1, b_coarse=1, k_open=0)
            yd_r3 = retrieve_dense_reference(q_r3, k_r3, v_r3, 1.0, 1.0, d_r3, e_r3, causal_rail_mode=cm)
            assert float((yg_r3 - yd_r3).abs().max().item()) < 1e-12, f"R2-3 failed for doc={d_big_val}, cm={cm}!"

    # R2-4: Tampered `cell_to_coarse` in GeometricConeSpec rejected!
    spec_r4 = build_geometric_cone_anchors(2, b_coarse=2, b_fine=2)
    spec_r4.cell_to_coarse.copy_(1 - spec_r4.cell_to_coarse)
    raised_r4 = False
    try:
        retrieve_paged_train_geometric_simplex(
            torch.ones((1, 2, 1, 2), dtype=torch.float64), torch.ones((1, 2, 1, 2), dtype=torch.float64),
            torch.ones((1, 2, 1, 2), dtype=torch.float64), 1.0, 1.0,
            torch.zeros((1, 2), dtype=torch.int64), torch.arange(2).unsqueeze(0),
            w_loc=1, b_coarse=2, b_fine=2, cones=spec_r4,
        )
    except ValueError:
        raised_r4 = True
    assert raised_r4, "R2-4 failed to reject tampered cell_to_coarse!"

    # R2-5(A/B/C): Overflowing cert exp -> +inf (never clipped!); FP64 subnormal 2^-1074 floor; tiny u=2^-1074 + k=-740!
    q_5a = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_5a = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    v_5a = torch.tensor([1.35e308, 0.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    v_5a_ov = torch.tensor([1e292, 0.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    v_5a_1 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    d_5a = torch.zeros((1, 4), dtype=torch.int64)
    e_5a = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    y_5a_ref = retrieve_dense_reference(q_5a, k_5a, v_5a, 40.0, 1.0, d_5a, e_5a)
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=2, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0)),
        (retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0)),
    ):
        y_5a, aux_5a = eng_fn(q_5a, k_5a, v_5a, 40.0, 1.0, d_5a, e_5a, return_cert=True, **kw)
        _assert_cert_zero_slack(y_5a, y_5a_ref, aux_5a["cert_l2"], "R2-5A-1.35e308")
        _, aux_5a_ov = eng_fn(q_5a, k_5a, v_5a_ov, 40.0, 1.0, d_5a, e_5a, return_cert=True, **kw)
        assert torch.isinf(aux_5a_ov["cert_l2"][0, 0, 3]), "R2-5(A) 1e292*exp(40) overflow produced finite cert!"
        _, aux_5a_720 = eng_fn(q_5a, k_5a, v_5a_1, 720.0, 1.0, d_5a, e_5a, return_cert=True, **kw)
        assert torch.isinf(aux_5a_720["cert_l2"][0, 0, 3]), "R2-5(A) clipped overflowing exp(720) cert to finite!"

        # R2-5(B): FP64 subnormal v = 2^-1074
        y_5b, aux_5b = eng_fn(
            torch.ones((1, 1, 1, 1), dtype=torch.float64), torch.zeros((1, 1, 1, 1), dtype=torch.float64),
            torch.full((1, 1, 1, 1), _SUB64, dtype=torch.float64), 1.0, 1.0,
            torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64), return_cert=True, **kw,
        )
        assert float(aux_5b["cert_l2"][0, 0, 0].item()) >= _SUB64, "R2-5(B) FP64 subnormal cert < 2^-1074!"

        # R2-5(C): k = -740, v = 1e-305, u = 2^-1074
        y_5c, aux_5c = eng_fn(
            torch.ones((1, 1, 1, 1), dtype=torch.float64), torch.full((1, 1, 1, 1), -740.0, dtype=torch.float64),
            torch.full((1, 1, 1, 1), 1e-305, dtype=torch.float64), 1.0, _SUB64,
            torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64), return_cert=True, **kw,
        )
        y_5c_ref = retrieve_dense_reference(
            torch.ones((1, 1, 1, 1), dtype=torch.float64), torch.full((1, 1, 1, 1), -740.0, dtype=torch.float64),
            torch.full((1, 1, 1, 1), 1e-305, dtype=torch.float64), 1.0, _SUB64,
            torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64),
        )
        assert abs(float(y_5c.item()) - 9.88342412e-306) < 1e-311, f"R2-5(C) y={y_5c.item()}"
        _assert_cert_zero_slack(y_5c, y_5c_ref, aux_5c["cert_l2"], "R2-5C")

    # R2-6(A/B/C): Huge-block bounded-depth rounding + subnormal radius/eta floors!
    n_r6 = 120000
    k_6a = torch.ones((1, n_r6, 1, 1), dtype=torch.float64)
    v_6a = torch.ones((1, n_r6, 1, 1), dtype=torch.float64)
    d_6a = torch.zeros((1, n_r6), dtype=torch.int64)
    e_6a = torch.zeros((1, n_r6), dtype=torch.int64)
    idx_6a = build_causal_geometric_prefix_diff(k_6a, v_6a, d_6a, e_6a, w_loc=n_r6, b_coarse=1, b_fine=1, use_first_order=True, low_rank=1)
    assert float(idx_6a.cov_eta_pre[0, 0, 0, 0].item()) >= abs(float(idx_6a.cov_b_pre[0, 0, 0, 0, 0, 0].item()))
    k_6b = k_6a.clone(); k_6b[0, -1, 0, 0] = 2.0
    idx_6b = build_causal_geometric_prefix_diff(k_6b, v_6a, d_6a, e_6a, w_loc=n_r6, b_coarse=1, b_fine=1)
    true_rad_6b = float((k_6b[0, :, 0, 0] - idx_6b.k_bar_pre[0, 0, 0, 0, 0]).abs().max().item())
    assert float(idx_6b.r_pre[0, 0, 0, 0].item()) >= true_rad_6b, f"R2-6(B) r_pre={idx_6b.r_pre[0,0,0,0].item()} < {true_rad_6b}"
    k_6c = torch.tensor([[_SUB64, 0.0], [0.0, _SUB64]], dtype=torch.float64).view(1, 2, 1, 2)
    p_6c = build_causal_pages_diff(k_6c, torch.zeros_like(k_6c), torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64), page_size=2)
    assert float(p_6c.r_ball[0, 0, 0].item()) >= math.sqrt(2.0) * _SUB64
    k_6c2 = torch.tensor([2.0 ** -540, -(2.0 ** -540)], dtype=torch.float64).view(1, 2, 1, 1)
    idx_6c2 = build_causal_geometric_prefix_diff(k_6c2, k_6c2, torch.zeros((1, 2), dtype=torch.int64), torch.zeros((1, 2), dtype=torch.int64), w_loc=2, b_coarse=1, b_fine=1, use_first_order=True, low_rank=1)
    assert Fraction(float(idx_6c2.cov_eta_pre[0, 0, 0, 0].item())) >= Fraction(1, 2 ** 1079) and float(idx_6c2.cov_eta_pre[0, 0, 0, 0].item()) > 0.0

    # R2-7(A/B/C/D): Deterministic tie-break, structural pos endpoints, canonical backward dq, per-query FO cert!
    # R2-7(A): Tied tree scores
    q_7a = torch.zeros((1, 8, 1, 1), dtype=torch.float64)
    k_7a = torch.zeros((1, 8, 1, 1), dtype=torch.float64)
    v_7a = torch.tensor([1., 2., 3., 4., 5., 6., 7., 8.], dtype=torch.float64).view(1, 8, 1, 1)
    e_7a = torch.arange(8, dtype=torch.int64).unsqueeze(0)
    da_7a = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int64)
    db_7a = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1]], dtype=torch.int64)
    yt_7a1 = retrieve_paged_train_tree(q_7a, k_7a, v_7a, 1.0, 1.0, da_7a, e_7a, page_size=2, branch_factor=2, k_beam=1, k_open=1)
    yt_7a2 = retrieve_paged_train_tree(q_7a, k_7a, v_7a, 1.0, 1.0, db_7a, e_7a, page_size=2, branch_factor=2, k_beam=1, k_open=1)
    assert torch.equal(yt_7a1[:, :6], yt_7a2[:, :6]), "R2-7(A) tied tree routing leaked future doc!"

    # R2-7(B): Future valid=[1,1,0,0] vs [1,1,1,1] at page_size=4, q=1
    q_7b = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_7b = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    v_7b = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    d_7b = torch.zeros((1, 4), dtype=torch.int64)
    e_7b = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    va_7b = torch.tensor([[True, True, False, False]], dtype=torch.bool)
    vb_7b = torch.tensor([[True, True, True, True]], dtype=torch.bool)
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=4, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=4, branch_factor=2, k_beam=0, k_open=0)),
    ):
        y7b_1 = eng_fn(q_7b, k_7b, v_7b, 1.0, 1.0, d_7b, e_7b, va_7b, **kw)
        y7b_2 = eng_fn(q_7b, k_7b, v_7b, 1.0, 1.0, d_7b, e_7b, vb_7b, **kw)
        assert torch.equal(y7b_1[0, 1], y7b_2[0, 1]), "R2-7(B) future valid flag changed query 1!"

    # R2-7(C): Canonical backward dq under padding width change with catastrophic cancellation!
    q_7c = torch.zeros((1, 21, 1, 1), dtype=torch.float64)
    k_7c = torch.ones((1, 21, 1, 1), dtype=torch.float64)
    v_7c = torch.tensor([float(2**54), 1.0, 0.0, 0.0, 0.0, -float(2**54)] + [0.0] * 15, dtype=torch.float64).view(1, 21, 1, 1)
    e_7c = torch.arange(21, dtype=torch.int64).unsqueeze(0)
    da_7c = torch.zeros((1, 21), dtype=torch.int64)
    db_7c = torch.tensor([[0] * 8 + [1] * 13], dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=7, k_open=0)),
        ("tree", retrieve_paged_train_tree, dict(page_size=7, branch_factor=2, k_beam=0, k_open=0)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=7, b_coarse=1, k_open=0)),
    ):
        qa_7c = q_7c.clone().requires_grad_(True); qb_7c = q_7c.clone().requires_grad_(True)
        ya_7c = eng_fn(qa_7c, k_7c, v_7c, 1.0, 1.0, da_7c, e_7c, **kw)
        yb_7c = eng_fn(qb_7c, k_7c, v_7c, 1.0, 1.0, db_7c, e_7c, **kw)
        ya_7c[0, 5].sum().backward(); yb_7c[0, 5].sum().backward()
        assert torch.equal(qa_7c.grad[0, 5], qb_7c.grad[0, 5]), f"R2-7(C) dq_5 bitwise diff on {eng_nm}!"

    # R2-7(D): Per-query `has_sum` for first-order extra margin (query 0 cert bitwise invariant to later docs!)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True)),
    ):
        _, c7d_1 = eng_fn(q_iso, k_iso, v_iso_0, 1.0, 1.0, torch.tensor([[0, 0, 1, 1]]), e_iso, return_cert=True, **kw)
        _, c7d_2 = eng_fn(q_iso, k_iso, v_iso_0, 1.0, 1.0, torch.tensor([[0, 0, 0, 0]]), e_iso, return_cert=True, **kw)
        assert torch.equal(c7d_1["cert_l2"][:, :, :2], c7d_2["cert_l2"][:, :, :2]), f"R2-7(D) cert leaked from later query on {eng_nm}!"

    # R2-8(A/B): Pair-local SVD gap + full-rank `low_rank >= d_mem` bypass!
    c_8a = torch.diag(torch.tensor([1.0, 1e-7, 5e-8], dtype=torch.float64)).requires_grad_(True)
    b8a, a8a = _GapAwareTruncatedSVDFn.apply(c_8a, 2)
    (b8a @ a8a.mT)[1, 2].backward()
    assert abs(float(c_8a.grad[1, 2].item()) - (4.0 / 3.0)) < 1e-10, f"R2-8(A) dChat_12/dC_12={c_8a.grad[1,2].item()}"
    k_8b = torch.tensor([-1.0, 1.0, 0.0], dtype=torch.float64).view(1, 3, 1, 1)
    q_8b = torch.ones((1, 3, 1, 1), dtype=torch.float64)
    d_8b = torch.zeros((1, 3), dtype=torch.int64)
    e_8b = torch.arange(3, dtype=torch.int64).unsqueeze(0)
    for eng_fn, kw in (
        (retrieve_paged_train_1level, dict(page_size=2, k_open=0)),
        (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0)),
    ):
        v_8b = torch.zeros((1, 3, 1, 1), dtype=torch.float64, requires_grad=True)
        y_8b = eng_fn(q_8b, k_8b, v_8b, 1.0, 1.0, d_8b, e_8b, causal_rail_mode="lt", use_first_order=True, low_rank=1, **kw)
        y_8b[0, 2, 0, 0].backward()
        assert abs(float(v_8b.grad[0, 0, 0, 0].item()) - 0.0) < 1e-12
        assert abs(float(v_8b.grad[0, 1, 0, 0].item()) - (2.0 / 3.0)) < 1e-12, f"R2-8(B) dv={v_8b.grad.flatten().tolist()}"

    # R2-9: Opposite extreme keys `[-1e308, 1e308]` with `use_first_order=True` -> ZERO NaN in backward!
    q_r9 = torch.ones((1, 5, 1, 1), dtype=torch.float64)
    k_r9 = torch.tensor([0.0, 0.0, -1e308, 1e308, 0.0], dtype=torch.float64).view(1, 5, 1, 1)
    v_r9 = torch.tensor([1.0, 1.0, -1.0, 1.0, 0.0], dtype=torch.float64).view(1, 5, 1, 1)
    d_r9 = torch.zeros((1, 5), dtype=torch.int64)
    e_r9 = torch.arange(5, dtype=torch.int64).unsqueeze(0)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True)),
    ):
        qr = q_r9.clone().requires_grad_(True); kr = k_r9.clone().requires_grad_(True); vr = v_r9.clone().requires_grad_(True)
        yr, aux_r9 = eng_fn(qr, kr, vr, 1.0, 1.0, d_r9, e_r9, return_cert=True, **kw)
        assert abs(float(yr[0, 1, 0, 0].item()) - (2.0 / 3.0)) < 1e-12
        assert torch.isinf(aux_r9["cert_l2"][0, 0, 4])
        yr[0, 1, 0, 0].backward()
        assert torch.isfinite(qr.grad).all() and torch.isfinite(kr.grad).all() and torch.isfinite(vr.grad).all(), f"R2-9 NaN grad on {eng_nm}!"

    # R2-10(B): `semantic_head_retrieve_subquad` allocates ZERO `[1, M_f, N]` quadratic tensor!
    class _QuadAndMemDispatch(TorchDispatchMode):
        def __init__(self, quad_n: int = 0):
            self.quad_n = quad_n
            self.quad_hits = 0
            self.max_fp64_elems = 0
            self.svd_ops = 0
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            fname = str(func)
            if "svd" in fname:
                self.svd_ops += 1
            if isinstance(out, torch.Tensor):
                if out.dtype == torch.float64:
                    self.max_fp64_elems = max(self.max_fp64_elems, int(out.numel()))
                if self.quad_n > 0 and out.ndim >= 2 and out.size(-1) >= self.quad_n and out.size(-2) >= self.quad_n:
                    self.quad_hits += 1
            return out

    n_10 = 64
    head_10 = v67.SemanticEvidenceHeadV67(rail_dim=4, fine_dim=4, k_reads=1, d_mem=4, page_size=8, open_pages=2)
    h_10 = torch.randn((1, n_10, 4), dtype=torch.float32)
    fm_feats = torch.randn((1, n_10, 4), dtype=torch.float32)
    fm_doc = torch.zeros((1, n_10), dtype=torch.int64)
    fm_ev = torch.zeros((1, n_10), dtype=torch.int64)
    fm_mod = torch.ones((1, n_10), dtype=torch.int64)
    fm_val = torch.ones((1, n_10), dtype=torch.bool)
    fm_10 = v66.FineEvidenceMemory(
        feats=fm_feats,
        doc_id=fm_doc,
        event_id=fm_ev,
        modality=fm_mod,
        valid=fm_val,
        _origin_feats_id=id(fm_feats),
        _origin_digest=v66._tensor_fingerprint(fm_feats),
        _origin_provenance=(fm_doc.detach().clone(), fm_ev.detach().clone(), fm_mod.detach().clone()),
        _origin_seal=v66._compute_fine_mem_seal(fm_feats, None, fm_doc, fm_ev, fm_mod, fm_val),
        _origin_sealed=True,
    )
    meta_10 = v66.MultimodalBatchMeta(
        lexical_id=torch.zeros((1, n_10), dtype=torch.int64),
        is_lex=torch.zeros((1, n_10), dtype=torch.bool),
        modality=torch.ones((1, n_10), dtype=torch.int64),
        doc_id=torch.zeros((1, n_10), dtype=torch.int64),
        event_id=torch.zeros((1, n_10), dtype=torch.int64),
        span_id=torch.zeros((1, n_10), dtype=torch.int64),
        fine_mem=fm_10,
    )
    mon_10 = _QuadAndMemDispatch(quad_n=n_10)
    with mon_10:
        semantic_head_retrieve_subquad(head_10, h_10, meta_10, mode="geometric_simplex", page_size=8, k_open=1, return_cert=True)
    assert mon_10.quad_hits == 0, f"R2-10(B) allocated {mon_10.quad_hits} quadratic [M_f, N] tensors!"

    # R2-11: Strict <= 16 MiB (2,097,152 FP64 scalars) working-tensor ceiling on BOTH Astra counterexamples!
    q_11a = torch.ones((1, 256, 1, 34), dtype=torch.float64)
    d_11a = torch.tensor([[0, 1] * 128], dtype=torch.int64)
    e_11a = torch.arange(256, dtype=torch.int64).unsqueeze(0)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=8, k_open=1, q_chunk_size=256)),
        ("tree", retrieve_paged_train_tree, dict(page_size=8, branch_factor=4, k_beam=2, k_open=1, q_chunk_size=256)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=8, b_coarse=4, k_open=1, q_chunk_size=256)),
    ):
        mon_11 = _QuadAndMemDispatch()
        with mon_11:
            eng_fn(q_11a, q_11a, q_11a, 1.0, 1.0, d_11a, e_11a, **kw)
        assert mon_11.max_fp64_elems <= _WORK_MEM_BUDGET, f"R2-11 {eng_nm} exceeded 16 MiB: {mon_11.max_fp64_elems}"
    q_11b = torch.ones((1, 128, 1, 24), dtype=torch.float64)
    d_11b = torch.zeros((1, 128), dtype=torch.int64)
    e_11b = torch.arange(128, dtype=torch.int64).unsqueeze(0)
    mon_11b = _QuadAndMemDispatch()
    with mon_11b:
        retrieve_paged_train_1level(q_11b, q_11b, q_11b, 1.0, 1.0, d_11b, e_11b, page_size=2, k_open=1, use_first_order=True, low_rank=None, q_chunk_size=128)
    assert mon_11b.max_fp64_elems <= _WORK_MEM_BUDGET, f"R2-11 FO 1level exceeded 16 MiB: {mon_11b.max_fp64_elems}"

    # R2-12(B): Actual SVD dispatch count == reported `svd_calls` across schemes & fine quadtree!
    q_12 = torch.ones((1, 4, 1, 2), dtype=torch.float64)
    d_12 = torch.zeros((1, 4), dtype=torch.int64)
    e_12 = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    for sch in ("cross_polytope", "simplex"):
        mon_s = _QuadAndMemDispatch()
        with mon_s:
            _, aux_s = retrieve_paged_train_geometric_simplex(
                q_12, q_12, q_12, 1.0, 1.0, d_12, e_12,
                w_loc=2, b_coarse=3, scheme=sch, use_first_order=True, low_rank=1, return_cert=True,
            )
        assert mon_s.svd_ops == 0 and aux_s["executed_ops"]["svd_calls"] == 0, f"R2-12 {sch} svd={mon_s.svd_ops}/{aux_s['executed_ops']['svd_calls']}"
    mon_sf = _QuadAndMemDispatch()
    k_sf = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.], [1., 1.], [1., 1.], [1., 1.], [1., 1.]], dtype=torch.float64).view(1, 8, 1, 2)
    v_sf = torch.tensor([[2., 0.], [0., 1.], [-2., 0.], [0., -1.], [1., 1.], [1., 1.], [1., 1.], [1., 1.]], dtype=torch.float64).view(1, 8, 1, 2)
    with mon_sf:
        _, aux_sf = retrieve_paged_train_geometric_simplex(
            q_12, k_sf, v_sf,
            1.0, 1.0, torch.zeros((1, 8), dtype=torch.int64), torch.zeros((1, 8), dtype=torch.int64),
            n_fine=4, w_loc=2, b_coarse=2, tile_size=2, use_first_order=True, low_rank=1, return_cert=True,
        )
    assert mon_sf.svd_ops == aux_sf["executed_ops"]["svd_calls"] == 2, f"R2-12 fine svd mismatch: {mon_sf.svd_ops} vs {aux_sf['executed_ops']['svd_calls']}"

    # R2-13(A/B/C): Outward FP32 SoftBall m_bound, strict dtype check, and mean_cert_l2 == inf on nonfinite!
    head_13 = v67.SemanticEvidenceHeadV67(rail_dim=1, fine_dim=1, k_reads=1, d_mem=2, page_size=1, open_pages=1)
    with torch.no_grad():
        head_13.wq.weight.copy_(torch.tensor([[0.5], [0.8]]))
        head_13.wk_rail.weight.copy_(torch.tensor([[0.8], [-0.5]]))
        head_13.wv_rail.weight.copy_(torch.tensor([[10000.0], [10000.0]]))  # saturates SoftBall!
        head_13.log_tau.fill_(2.0); head_13.null_logit.fill_(0.0)
    y_13a, aux_13a = semantic_head_retrieve_subquad(head_13, h_b14, meta_b14, mode="tree", page_size=1, k_open=4, return_cert=True)
    assert torch.isfinite(y_13a).all() and torch.isfinite(aux_13a["cert_l2"]).all()
    meta_13b = v66.MultimodalBatchMeta(
        lexical_id=torch.zeros((1, 2), dtype=torch.int64), is_lex=torch.ones((1, 2), dtype=torch.bool),
        modality=torch.zeros((1, 2), dtype=torch.int64), doc_id=torch.tensor([[0.1, 0.2]]),
        event_id=torch.tensor([[0, 1]], dtype=torch.int64), span_id=torch.tensor([[0, 1]], dtype=torch.int64),
    )
    raised_13b = False
    try:
        semantic_head_retrieve_subquad(head_13, torch.ones((1, 2, 1), dtype=torch.float32), meta_13b, mode="tree")
    except TypeError:
        raised_13b = True
    assert raised_13b, "R2-13(B) failed to reject float meta.doc_id!"
    h_13c = torch.tensor([[[float("nan")], [1.0]]], dtype=torch.float32)
    meta_13c = v66.MultimodalBatchMeta(
        lexical_id=torch.zeros((1, 2), dtype=torch.int64), is_lex=torch.ones((1, 2), dtype=torch.bool),
        modality=torch.zeros((1, 2), dtype=torch.int64), doc_id=torch.tensor([[0, 1]], dtype=torch.int64),
        event_id=torch.tensor([[0, 0]], dtype=torch.int64), span_id=torch.tensor([[0, 1]], dtype=torch.int64),
    )
    y_13c, aux_13c = semantic_head_retrieve_subquad(head_13, h_13c, meta_13c, mode="tree", page_size=1, k_open=4, return_cert=True)
    assert math.isinf(aux_13c["mean_cert_l2"]) and math.isinf(aux_13c["max_cert_l2"]), f"R2-13(C) mean={aux_13c['mean_cert_l2']}"
    report["reg_R2_1_to_13_A5_A6"] = "PASS"

    # ===== 16c. Permanent Round 3 Astra Regressions (R3-1 .. R3-13, A4, A6) =====
    # R3-13: Negative tests confirming `_assert_cert_zero_slack` rejects ALL 3 subtraction-overflow / subnormal / borderline cases!
    for bad_sub, bad_ref, bad_c, nm in (
        (torch.tensor([[[[1e308]]]], dtype=torch.float64), torch.tensor([[[[-1e308]]]], dtype=torch.float64), torch.zeros((1, 1, 1), dtype=torch.float64), "sub-overflow"),
        (torch.tensor([[[[_SUB64, _SUB64]]]], dtype=torch.float64), torch.zeros((1, 1, 1, 2), dtype=torch.float64), torch.full((1, 1, 1), _SUB64, dtype=torch.float64), "subnormal-sqrt2"),
        (torch.tensor([[[[1.0, 1e-8]]]], dtype=torch.float64), torch.zeros((1, 1, 1, 2), dtype=torch.float64), torch.ones((1, 1, 1), dtype=torch.float64), "borderline-1e-8"),
    ):
        caught_r313 = False
        try:
            _assert_cert_zero_slack(bad_sub, bad_ref, bad_c, f"R3-13-{nm}")
        except AssertionError:
            caught_r313 = True
        assert caught_r313, f"R3-13 oracle failed to reject {nm}!"

    # R3-1: Dimension-aware covariance underflow (`d=32` & `d=64`, `h=2^-538`, `x=0.01`, `use_first_order=True`) across ALL 3 engines!
    for d_u in (32, 64):
        h_u = 2.0 ** -538
        x_u = 0.01
        q_r31 = torch.full((1, 1, 1, d_u), x_u / (d_u * h_u), dtype=torch.float64)
        k_r31 = torch.cat((torch.full((1, 1, 1, d_u), h_u, dtype=torch.float64), torch.full((1, 1, 1, d_u), -h_u, dtype=torch.float64)), dim=1)
        v_r31 = k_r31.clone()
        d_r31 = torch.zeros((1, 2), dtype=torch.int64)
        e_r31 = torch.tensor([[0, 1]], dtype=torch.int64)
        qd_31 = torch.zeros((1, 1), dtype=torch.int64)
        qe_31 = torch.tensor([[2]], dtype=torch.int64)
        exact_err_31 = math.sqrt(float(d_u)) * h_u * (2.0 * math.sinh(x_u)) / (1.0 + 2.0 * math.cosh(x_u))
        y_ref_31 = retrieve_dense_reference(q_r31, k_r31, v_r31, 1.0, 1.0, d_r31, e_r31, q_doc=qd_31, q_ev=qe_31, q_rail_pos=qe_31)
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True, low_rank=None)),
            ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=None)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True, low_rank=None)),
        ):
            y_31, aux_31 = eng_fn(q_r31, k_r31, v_r31, 1.0, 1.0, d_r31, e_r31, q_doc=qd_31, q_ev=qe_31, q_rail_pos=qe_31, return_cert=True, **kw)
            assert float(aux_31["cert_l2"][0, 0, 0].item()) >= exact_err_31, f"R3-1 {eng_nm} d={d_u} cert {aux_31['cert_l2'].item()} < {exact_err_31}"
            _assert_cert_zero_slack(y_31, y_ref_31, aux_31["cert_l2"], f"R3-1-{eng_nm}-d{d_u}")

    # R3-2: Geometric overflow validity flag (`v=[1e300, 1e300]` exact + grad `1/3`; singleton `v=1e300` FO; `v=[1e308, 1e308]` cert=+inf!)
    q_r32 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    k_r32 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
    v_r32 = torch.full((1, 2, 1, 1), 1e300, dtype=torch.float64, requires_grad=True)
    d_r32 = torch.zeros((1, 2), dtype=torch.int64)
    e_r32 = torch.tensor([[0, 1]], dtype=torch.int64)
    qd_32 = torch.zeros((1, 1), dtype=torch.int64)
    qe_32 = torch.tensor([[2]], dtype=torch.int64)
    y_32, aux_32 = retrieve_paged_train_geometric_simplex(
        q_r32, k_r32, v_r32, 1.0, 1.0, d_r32, e_r32,
        q_doc=qd_32, q_ev=qe_32, q_rail_pos=qe_32, w_loc=2, b_coarse=1, k_open=0, use_first_order=False, return_cert=True,
    )
    y_32_ref = retrieve_dense_reference(q_r32, k_r32, v_r32.detach(), 1.0, 1.0, d_r32, e_r32, q_doc=qd_32, q_ev=qe_32, q_rail_pos=qe_32)
    _assert_cert_zero_slack(y_32, y_32_ref, aux_32["cert_l2"], "R3-2-1e300-zo")
    assert abs(float(y_32.item()) - (2.0e300 / 3.0)) < 1e288
    y_32.sum().backward()
    assert abs(float(v_r32.grad[0, 0, 0, 0].item()) - (1.0 / 3.0)) < 1e-12
    assert abs(float(v_r32.grad[0, 1, 0, 0].item()) - (1.0 / 3.0)) < 1e-12
    # Singleton v=1e300 with first-order enabled -> exact 5e299 + fail-closed cert=+inf (outside coarse envelope #110)!
    y_32s, aux_32s = retrieve_paged_train_geometric_simplex(
        q_r32, torch.zeros((1, 1, 1, 1), dtype=torch.float64), torch.full((1, 1, 1, 1), 1e300, dtype=torch.float64),
        1.0, 1.0, torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1), dtype=torch.int64),
        q_doc=qd_32, q_ev=qe_32, q_rail_pos=qe_32, w_loc=1, b_coarse=1, k_open=0, use_first_order=True, return_cert=True,
    )
    assert abs(float(y_32s.item()) - 5.0e299) < 1e287 and torch.isinf(aux_32s["cert_l2"]).all()
    # Two-record v=[1e308, 1e308] -> unsafe summary -> MUST return cert == +inf (zero false finite cert)!
    y_32ov, aux_32ov = retrieve_paged_train_geometric_simplex(
        q_r32, k_r32, torch.full((1, 2, 1, 1), 1e308, dtype=torch.float64), 1.0, 1.0, d_r32, e_r32,
        q_doc=qd_32, q_ev=qe_32, q_rail_pos=qe_32, w_loc=2, b_coarse=1, k_open=0, use_first_order=False, return_cert=True,
    )
    assert torch.isinf(aux_32ov["cert_l2"][0, 0, 0]), f"R3-2 1e308 produced finite cert {aux_32ov['cert_l2'].item()}!"

    # R3-3: Parallel-axis overflow guard invalidates `summary_valid_pre` & `eta` -> cert == +inf!
    q_r33 = torch.tensor([[[[2e-310]]]], dtype=torch.float64)
    k_r33 = torch.tensor([5e307, -5e307], dtype=torch.float64).view(1, 2, 1, 1)
    v_r33 = torch.tensor([1e-20, -1e-20], dtype=torch.float64).view(1, 2, 1, 1)
    _, aux_33 = retrieve_paged_train_geometric_simplex(
        q_r33, k_r33, v_r33, 1.0, 1.0, d_r32, e_r32,
        q_doc=qd_32, q_ev=qe_32, q_rail_pos=qe_32, w_loc=1, b_coarse=1, k_open=0, use_first_order=True, return_cert=True,
    )
    assert torch.isinf(aux_33["cert_l2"][0, 0, 0]), f"R3-3 skipped parallel-axis shift returned finite cert {aux_33['cert_l2'].item()}!"

    # R3-4: Invalid external cone bases (`1e155`), NaN `sub_anchors` at `b_fine=1`, mismatched `sub_anchors` ALL rejected!
    spec_4a = build_geometric_cone_anchors(2, b_coarse=1, b_fine=1)
    spec_4a.cell_bases.fill_(1e155)
    spec_4b = build_geometric_cone_anchors(2, b_coarse=1, b_fine=1)
    spec_4b.sub_anchors = torch.full((1, 1, 2), float("nan"), dtype=torch.float64)
    spec_4c = build_geometric_cone_anchors(2, b_coarse=2, b_fine=2)
    spec_4c.sub_anchors.add_(1e-12)
    for bad_spec, nm in ((spec_4a, "bases-1e155"), (spec_4b, "nan-sub-bf1"), (spec_4c, "mismatch-sub")):
        raised_r34 = False
        try:
            validate_geometric_cone_spec(bad_spec, 2, torch.device("cpu"))
        except ValueError:
            raised_r34 = True
        assert raised_r34, f"R3-4 failed to reject {nm}!"

    # R3-5: Mutating `pages.rail_block.doc_blk` or `tree.pages.rail_block.doc_blk` BEFORE fwd raises ValueError, AFTER fwd has 0 grad leak!
    for eng_nm in ("1level", "tree"):
        d_r35 = torch.tensor([[1, 0]], dtype=torch.int64)
        e_r35 = torch.tensor([[0, 1]], dtype=torch.int64)
        k_r35 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
        v_r35 = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 2, 1, 1).requires_grad_(True)
        q_r35 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
        if eng_nm == "1level":
            cache_35 = build_causal_pages_diff(k_r35, v_r35, d_r35, e_r35, page_size=1)
            y_35 = retrieve_paged_train_1level(q_r35, k_r35, v_r35, 1.0, 1.0, d_r35, e_r35, pages=cache_35, k_open=0)
            cache_35.rail_block.doc_blk[0, 0, 0] = 0  # mutate AFTER fwd, BEFORE bwd!
        else:
            cache_35 = build_causal_tree_diff(k_r35, v_r35, d_r35, e_r35, page_size=1, branch_factor=2)
            y_35 = retrieve_paged_train_tree(q_r35, k_r35, v_r35, 1.0, 1.0, d_r35, e_r35, tree=cache_35, k_beam=0, k_open=0)
            cache_35.pages.rail_block.doc_blk[0, 0, 0] = 0
        assert float(y_35[0, 1, 0, 0].item()) == 0.0
        y_35[0, 1, 0, 0].backward()
        assert float(v_r35.grad[0, 0, 0, 0].item()) == 0.0, f"R3-5 post-fwd block mutation leaked grad on {eng_nm}!"
        # Reusing the now-mutated cache BEFORE forward MUST raise ValueError!
        raised_r35 = False
        try:
            if eng_nm == "1level":
                retrieve_paged_train_1level(q_r35, k_r35, v_r35, 1.0, 1.0, d_r35, e_r35, pages=cache_35, k_open=0)
            else:
                retrieve_paged_train_tree(q_r35, k_r35, v_r35, 1.0, 1.0, d_r35, e_r35, tree=cache_35, k_beam=0, k_open=0)
        except ValueError:
            raised_r35 = True
        assert raised_r35, f"R3-5 failed to reject pre-mutated {eng_nm} cache!"

    # R3-6: Detached prebuilt cache (`requires_grad_(False)` -> build -> `requires_grad_(True)`, OR `no_grad()` build) MUST raise ValueError!
    for eng_nm in ("1level", "tree"):
        k_r36 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
        v_r36 = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 2, 1, 1)
        d_r36 = torch.zeros((1, 2), dtype=torch.int64)
        e_r36 = torch.tensor([[0, 1]], dtype=torch.int64)
        q_r36 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
        c_flip = build_causal_pages_diff(k_r36, v_r36, d_r36, e_r36, page_size=1) if eng_nm == "1level" else build_causal_tree_diff(k_r36, v_r36, d_r36, e_r36, page_size=1, branch_factor=2)
        v_r36.requires_grad_(True)
        raised_flip = False
        try:
            if eng_nm == "1level":
                retrieve_paged_train_1level(q_r36, k_r36, v_r36, 1.0, 1.0, d_r36, e_r36, pages=c_flip)
            else:
                retrieve_paged_train_tree(q_r36, k_r36, v_r36, 1.0, 1.0, d_r36, e_r36, tree=c_flip)
        except ValueError:
            raised_flip = True
        assert raised_flip, f"R3-6 failed to reject requires_grad flip on {eng_nm}!"
        with torch.no_grad():
            c_ng = build_causal_pages_diff(k_r36, v_r36, d_r36, e_r36, page_size=1) if eng_nm == "1level" else build_causal_tree_diff(k_r36, v_r36, d_r36, e_r36, page_size=1, branch_factor=2)
        raised_ng = False
        try:
            if eng_nm == "1level":
                retrieve_paged_train_1level(q_r36, k_r36, v_r36, 1.0, 1.0, d_r36, e_r36, pages=c_ng)
            else:
                retrieve_paged_train_tree(q_r36, k_r36, v_r36, 1.0, 1.0, d_r36, e_r36, tree=c_ng)
        except ValueError:
            raised_ng = True
        assert raised_ng, f"R3-6 failed to reject no_grad()-built {eng_nm} cache!"

    # R3-7(A): `permits` mode future `valid=[1,1,0,0]` vs `[1,1,1,1]` -> bitwise identical `y_1` & `dv` across ALL 3 engines + V67 adapter!
    q_7a3 = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_7a3 = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    v_7a3 = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=torch.float64).view(1, 4, 1, 1)
    d_7a3 = torch.zeros((1, 4), dtype=torch.int64)
    e_7a3 = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    va_7a3 = torch.tensor([[True, True, False, False]], dtype=torch.bool)
    vb_7a3 = torch.tensor([[True, True, True, True]], dtype=torch.bool)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=4, k_open=0, causal_rail_mode="permits")),
        ("tree", retrieve_paged_train_tree, dict(page_size=4, branch_factor=2, k_beam=0, k_open=0, causal_rail_mode="permits")),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, causal_rail_mode="permits")),
    ):
        v1 = v_7a3.clone().requires_grad_(True); v2 = v_7a3.clone().requires_grad_(True)
        y1 = eng_fn(q_7a3, k_7a3, v1, 1.0, 1.0, d_7a3, e_7a3, va_7a3, **kw)
        y2 = eng_fn(q_7a3, k_7a3, v2, 1.0, 1.0, d_7a3, e_7a3, vb_7a3, **kw)
        assert torch.equal(y1[0, 1], y2[0, 1]), f"R3-7(A) permits future valid changed y_1 on {eng_nm}!"
        y1[0, 1].sum().backward(); y2[0, 1].sum().backward()
        assert torch.equal(v1.grad[0, :2], v2.grad[0, :2]), f"R3-7(A) permits future valid changed dv on {eng_nm}!"

    # R3-7(B): Inter-level tree summary padding invariance (`N=16`, catastrophic cancellation, `y[12]` AND `dq[12]` bitwise identical!)
    q_7b3 = torch.zeros((1, 16, 1, 1), dtype=torch.float64)
    k_7b3 = torch.full((1, 16, 1, 1), 1e6, dtype=torch.float64)
    v_7b3 = torch.tensor([-1e6] + [0.0] * 7 + [1e6] + [0.0] * 3 + [1e-11] + [0.0] * 3, dtype=torch.float64).view(1, 16, 1, 1)
    da_7b3 = torch.zeros((1, 16), dtype=torch.int64)
    db_7b3 = torch.tensor([[0] * 13 + [1] * 3], dtype=torch.int64)
    e_7b3 = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    qa_7b3 = q_7b3.clone().requires_grad_(True); qb_7b3 = q_7b3.clone().requires_grad_(True)
    ya_7b3 = retrieve_paged_train_tree(qa_7b3, k_7b3, v_7b3, 1e6, 1.0, da_7b3, e_7b3, page_size=1, branch_factor=2, k_beam=0, k_open=0)
    yb_7b3 = retrieve_paged_train_tree(qb_7b3, k_7b3, v_7b3, 1e6, 1.0, db_7b3, e_7b3, page_size=1, branch_factor=2, k_beam=0, k_open=0)
    assert torch.equal(ya_7b3[0, 12], yb_7b3[0, 12]), f"R3-7(B) y[12] diff: {ya_7b3[0,12].item()} vs {yb_7b3[0,12].item()}"
    ya_7b3[0, 12].sum().backward(); yb_7b3[0, 12].sum().backward()
    assert torch.equal(qa_7b3.grad[0, 12], qb_7b3.grad[0, 12]), f"R3-7(B) dq[12] diff: {qa_7b3.grad[0,12].item()} vs {qb_7b3.grad[0,12].item()}"

    # R3-8: Two-record rank-1 exact derivative at `v=0` (`d_mem=2, low_rank=1` -> exact `dv = [0, 2/3]` on 1level, tree, geo fine quadtree!)
    q_r38 = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float64)
    k_r38 = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=torch.float64).view(1, 2, 1, 2)
    d_r38 = torch.zeros((1, 2), dtype=torch.int64)
    e_r38 = torch.zeros((1, 2), dtype=torch.int64)
    qd_38 = torch.zeros((1, 1), dtype=torch.int64)
    qe_38 = torch.tensor([[2]], dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True, low_rank=1)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=1)),
        ("geo-fine", retrieve_paged_train_geometric_simplex, dict(n_fine=2, w_loc=2, tile_size=2, b_coarse=1, fine_k_beam=0, fine_k_open=0, use_first_order=True, low_rank=1)),
    ):
        v_r38 = torch.zeros((1, 2, 1, 2), dtype=torch.float64, requires_grad=True)
        y_38 = eng_fn(q_r38, k_r38, v_r38, 1.0, 1.0, d_r38, e_r38, q_doc=qd_38, q_ev=qe_38, q_rail_pos=qe_38, **kw)
        y_38[0, 0, 0, 0].backward()
        assert abs(float(v_r38.grad[0, 0, 0, 0].item()) - 0.0) < 1e-12, f"R3-8 {eng_nm} dv0={v_r38.grad[0,0,0,0].item()}"
        assert abs(float(v_r38.grad[0, 1, 0, 0].item()) - (2.0 / 3.0)) < 1e-12, f"R3-8 {eng_nm} dv1={v_r38.grad[0,1,0,0].item()}"

    # R3-9: Overflowing future score (`k=[0, 1e308], tau=2.0 trainable`) -> ZERO NaN in `dk[0]` (=0.5) & `dtau` (=0.0) across ALL 3 engines!
    q_r39 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
    k_r39_0 = torch.tensor([0.0, 1e308], dtype=torch.float64).view(1, 2, 1, 1)
    v_r39_0 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
    d_r39 = torch.zeros((1, 2), dtype=torch.int64)
    e_r39 = torch.tensor([[0, 1]], dtype=torch.int64)
    for fo_flag in (False, True):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=1, use_first_order=fo_flag)),
            ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=1, k_open=1, use_first_order=fo_flag)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=1, use_first_order=fo_flag)),
        ):
            k_t9 = k_r39_0.clone().requires_grad_(True)
            tau_t9 = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
            y_9, aux_9 = eng_fn(q_r39, k_t9, v_r39_0, tau_t9, 1.0, d_r39, e_r39, causal_rail_mode="le", return_cert=True, **kw)
            assert abs(float(y_9[0, 0, 0, 0].item()) - 0.5) < 1e-12
            assert torch.isfinite(aux_9["cert_l2"][0, 0, 0]) and torch.isinf(aux_9["cert_l2"][0, 0, 1])
            y_9[0, 0, 0, 0].backward()
            assert torch.isfinite(k_t9.grad).all() and torch.isfinite(tau_t9.grad).all(), f"R3-9 NaN grad on {eng_nm} fo={fo_flag}!"
            assert abs(float(k_t9.grad[0, 0, 0, 0].item()) - 0.5) < 1e-12, f"R3-9 dk[0]={k_t9.grad[0,0,0,0].item()}"
            assert abs(float(tau_t9.grad[0].item()) - 0.0) < 1e-12, f"R3-9 dtau={tau_t9.grad[0].item()}"

    # R3-10(B/C): Auto-scaled 1-level fine tile size `O(N^{3/2})` & nonmonotone-event fallback telemetry on 1level & tree!
    for n_f10 in (256, 1024):
        _, aux_10b = retrieve_paged_train_1level(
            torch.ones((1, 4, 1, 2), dtype=torch.float64),
            torch.ones((1, n_f10 + 4, 1, 2), dtype=torch.float64),
            torch.ones((1, n_f10 + 4, 1, 2), dtype=torch.float64),
            1.0, 1.0, torch.zeros((1, n_f10 + 4), dtype=torch.int64), torch.zeros((1, n_f10 + 4), dtype=torch.int64),
            n_fine=n_f10, k_open=1, return_cert=True,
        )
        assert aux_10b["n_fine_pages"] <= math.isqrt(n_f10), f"R3-10(B) fine pages={aux_10b['n_fine_pages']} > sqrt({n_f10})"
    e_alt10 = torch.tensor([[0, 1] * 16], dtype=torch.int64)
    d_alt10 = torch.zeros((1, 32), dtype=torch.int64)
    q_alt10 = torch.ones((1, 32, 1, 2), dtype=torch.float64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0)),
    ):
        _, aux_10c = eng_fn(q_alt10, q_alt10, q_alt10, 1.0, 1.0, d_alt10, e_alt10, return_cert=True, **kw)
        assert aux_10c["executed_ops"]["fallback_queries"] > 0 and aux_10c["executed_ops"]["boundary_opened_pages"] > 0, (
            f"R3-10(C) {eng_nm} missed nonmonotone fallback telemetry: {aux_10c['executed_ops']}"
        )

    # R3-11(A/B/C): Strict <= 16 MiB (2,097,152 FP64 elems) on ALL 3 Astra R3-11 counterexamples (forward AND backward)!
    # R3-11(A): N=576, Q=1, d=64, page_size=w_loc=64, use_first_order=True
    q_11a3 = torch.ones((1, 1, 1, 64), dtype=torch.float64)
    k_11a3 = torch.ones((1, 576, 1, 64), dtype=torch.float64)
    v_11a3 = torch.ones((1, 576, 1, 64), dtype=torch.float64)
    d_11a3 = torch.zeros((1, 576), dtype=torch.int64)
    e_11a3 = torch.arange(576, dtype=torch.int64).unsqueeze(0)
    qd_11a3 = torch.zeros((1, 1), dtype=torch.int64)
    qe_11a3 = torch.tensor([[575]], dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=64, k_open=0, use_first_order=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=64, branch_factor=4, k_beam=0, k_open=0, use_first_order=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=64, b_coarse=1, k_open=0, use_first_order=True)),
    ):
        mon_a = _QuadAndMemDispatch()
        q_t = q_11a3.clone().requires_grad_(True); k_t = k_11a3.clone().requires_grad_(True); v_t = v_11a3.clone().requires_grad_(True)
        with mon_a:
            y_t = eng_fn(q_t, k_t, v_t, 1.0, 1.0, d_11a3, e_11a3, q_doc=qd_11a3, q_ev=qe_11a3, q_rail_pos=qe_11a3, **kw)
            y_t.sum().backward()
        assert mon_a.max_fp64_elems <= _WORK_MEM_BUDGET, f"R3-11(A) {eng_nm} exceeded 16 MiB: {mon_a.max_fp64_elems}"

    # R3-11(B): Prebuilt 1-level cache N=1152, Q=1, d=64, page_size=2, use_first_order=True (fwd + bwd <= 16 MiB!)
    k_11b3 = torch.ones((1, 1152, 1, 64), dtype=torch.float64)
    v_11b3 = torch.ones((1, 1152, 1, 64), dtype=torch.float64)
    d_11b3 = torch.zeros((1, 1152), dtype=torch.int64)
    e_11b3 = torch.arange(1152, dtype=torch.int64).unsqueeze(0)
    p_11b3 = build_causal_pages_diff(k_11b3, v_11b3, d_11b3, e_11b3, page_size=2, use_first_order=True)
    q_11b3 = torch.ones((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
    mon_b = _QuadAndMemDispatch()
    with mon_b:
        y_11b3 = retrieve_paged_train_1level(
            q_11b3, k_11b3, v_11b3, 1.0, 1.0, d_11b3, e_11b3,
            q_doc=torch.zeros((1, 1), dtype=torch.int64), q_ev=torch.tensor([[1151]]), q_rail_pos=torch.tensor([[1151]]),
            pages=p_11b3, k_open=0, use_first_order=True,
        )
        y_11b3.sum().backward()
    assert mon_b.max_fp64_elems <= _WORK_MEM_BUDGET, f"R3-11(B) 1level exceeded 16 MiB: {mon_b.max_fp64_elems}"

    # R3-11(C): Geo `m_bucket=None, N=640, Q=256, d=16` AND tree/geo fine-quadtree `1024 fine, tile=1, Q=128, d=12, ev=[0,0,0,1]*256, fo=True`!
    mon_c1 = _QuadAndMemDispatch()
    with mon_c1:
        q_c1 = torch.ones((1, 256, 1, 16), dtype=torch.float64, requires_grad=True)
        k_c1 = torch.ones((1, 640, 1, 16), dtype=torch.float64)
        v_c1 = torch.ones((1, 640, 1, 16), dtype=torch.float64)
        y_c1 = retrieve_paged_train_geometric_simplex(
            q_c1, k_c1, v_c1, 1.0, 1.0, torch.zeros((1, 640), dtype=torch.int64), torch.arange(640).unsqueeze(0),
            q_doc=torch.zeros((1, 256), dtype=torch.int64), q_ev=torch.full((1, 256), 639, dtype=torch.int64),
            q_rail_pos=torch.full((1, 256), 639, dtype=torch.int64),
            w_loc=16, b_coarse=1, k_open=1, m_bucket=None,
        )
        y_c1.sum().backward()
    assert mon_c1.max_fp64_elems <= _WORK_MEM_BUDGET, f"R3-11(C1) geo m_bucket=None exceeded 16 MiB: {mon_c1.max_fp64_elems}"

    q_c2 = torch.ones((1, 128, 1, 12), dtype=torch.float64)
    k_c2 = torch.ones((1, 1024 + 4, 1, 12), dtype=torch.float64)
    v_c2 = torch.ones((1, 1024 + 4, 1, 12), dtype=torch.float64)
    d_c2 = torch.zeros((1, 1024 + 4), dtype=torch.int64)
    e_c2 = torch.tensor([[0, 0, 0, 1] * 256 + [0, 1, 2, 3]], dtype=torch.int64)
    qd_c2 = torch.zeros((1, 128), dtype=torch.int64)
    qe_c2 = torch.zeros((1, 128), dtype=torch.int64)
    qp_c2 = torch.zeros((1, 128), dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("tree-fine", retrieve_paged_train_tree, dict(n_fine=1024, page_size=4, tile_size=1, branch_factor=4, k_beam=2, k_open=1, use_first_order=True)),
        ("geo-fine", retrieve_paged_train_geometric_simplex, dict(n_fine=1024, w_loc=4, tile_size=1, b_coarse=1, fine_branch_factor=4, fine_k_beam=2, fine_k_open=1, use_first_order=True)),
    ):
        mon_c2 = _QuadAndMemDispatch()
        with mon_c2:
            q_t = q_c2.clone().requires_grad_(True)
            y_t = eng_fn(q_t, k_c2, v_c2, 1.0, 1.0, d_c2, e_c2, q_doc=qd_c2, q_ev=qe_c2, q_rail_pos=qp_c2, **kw)
            y_t.sum().backward()
        assert mon_c2.max_fp64_elems <= _WORK_MEM_BUDGET, f"R3-11(C2) {eng_nm} exceeded 16 MiB: {mon_c2.max_fp64_elems}"

    # R3-12(A/B): Prebuilt cache reuse reports `svd_calls == 0` matching dispatch, while `cache_build_svd_calls > 0`!
    k_12r = torch.randn((1, 16, 1, 3), dtype=torch.float64)
    v_12r = torch.randn((1, 16, 1, 3), dtype=torch.float64)
    d_12r = torch.zeros((1, 16), dtype=torch.int64)
    e_12r = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    p_12r = build_causal_pages_diff(k_12r, v_12r, d_12r, e_12r, page_size=4, use_first_order=True, low_rank=1)
    t_12r = build_causal_tree_diff(k_12r, v_12r, d_12r, e_12r, page_size=4, branch_factor=2, use_first_order=True, low_rank=1)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(pages=p_12r, use_first_order=True, low_rank=1, return_cert=True)),
        ("tree", retrieve_paged_train_tree, dict(tree=t_12r, use_first_order=True, low_rank=1, return_cert=True)),
    ):
        mon_12r = _QuadAndMemDispatch()
        with mon_12r:
            _, aux_12r = eng_fn(k_12r, k_12r, v_12r, 1.0, 1.0, d_12r, e_12r, **kw)
        assert mon_12r.svd_ops == 0 and aux_12r["executed_ops"]["svd_calls"] == 0 and aux_12r["executed_ops"]["svd_calls_executed"] == 0
        assert aux_12r["executed_ops"]["cache_build_svd_calls"] > 0
    # Verify exact Lean §VI.1 MAC witnesses remain 100% preserved (A2)!
    for n_w, exp_dc, exp_p1, exp_tr, exp_geo in (
        (4096, 4_296_015_872, 1_210_056_704, 537_132_032, 379_584_512),
        (32768, 274_886_295_552, 27_397_193_728, 5_404_361_728, 3_112_173_568),
        (131072, 4_398_080_065_536, 218_909_114_368, 24_838_669_312, 12_650_020_864),
    ):
        assert estimate_subquad_semantic_macs(n_w, 0, 4, 64, "dense")["dense_causal_macs"] == exp_dc
        assert estimate_subquad_semantic_macs(n_w, 0, 4, 64, "paged_1level")["idealized_asymptotic_macs"] == exp_p1
        assert estimate_subquad_semantic_macs(n_w, 0, 4, 64, "tree")["idealized_asymptotic_macs"] == exp_tr
        assert estimate_subquad_semantic_macs(n_w, 0, 4, 64, "geometric_simplex")["idealized_asymptotic_macs"] == exp_geo

    # A4 / A6: `rail_nonfin` float/shape rejected; `inference_mode()` succeeds; mutable tensor `m_bucket` safe!
    for bad_rn, exc_t in (
        (torch.zeros((1, 2), dtype=torch.float32), TypeError),
        (torch.zeros((1, 3), dtype=torch.bool), ValueError),
    ):
        caught_a4 = False
        try:
            semantic_head_retrieve_subquad(head_13, torch.ones((1, 2, 1), dtype=torch.float32), meta_13c, mode="tree", rail_nonfin=bad_rn)
        except exc_t:
            caught_a4 = True
        assert caught_a4, f"A4 failed to reject bad rail_nonfin {bad_rn.dtype}/{tuple(bad_rn.shape)}!"
    with torch.inference_mode():
        qi_m = torch.ones((1, 4, 1, 2), dtype=torch.float64)
        ki_m = torch.ones((1, 4, 1, 2), dtype=torch.float64)
        vi_m = torch.ones((1, 4, 1, 2), dtype=torch.float64)
        di_m = torch.zeros((1, 4), dtype=torch.int64)
        ei_m = torch.arange(4, dtype=torch.int64).unsqueeze(0)
        for eng_fn, kw in (
            (retrieve_paged_train_1level, dict(page_size=2)),
            (retrieve_paged_train_tree, dict(page_size=2, branch_factor=2)),
            (retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1)),
        ):
            yi_m = eng_fn(qi_m, ki_m, vi_m, 1.0, 1.0, di_m, ei_m, **kw)
            assert torch.isfinite(yi_m).all()
    mb_mut = torch.tensor(2, dtype=torch.int64)
    v_mb1 = torch.arange(1.0, 6.0, dtype=torch.float64).view(1, 5, 1, 1).requires_grad_(True)
    v_mb2 = v_mb1.detach().clone().requires_grad_(True)
    y_mb1 = retrieve_paged_train_geometric_simplex(
        torch.ones((1, 5, 1, 1), dtype=torch.float64), torch.zeros((1, 5, 1, 1), dtype=torch.float64), v_mb1,
        1.0, 1.0, torch.zeros((1, 5), dtype=torch.int64), torch.arange(5).unsqueeze(0), w_loc=2, b_coarse=1, k_open=1, m_bucket=mb_mut,
    )
    mb_mut.fill_(4)  # mutate scalar tensor between forward and backward!
    y_mb1[0, 4].sum().backward()
    y_mb2 = retrieve_paged_train_geometric_simplex(
        torch.ones((1, 5, 1, 1), dtype=torch.float64), torch.zeros((1, 5, 1, 1), dtype=torch.float64), v_mb2,
        1.0, 1.0, torch.zeros((1, 5), dtype=torch.int64), torch.arange(5).unsqueeze(0), w_loc=2, b_coarse=1, k_open=1, m_bucket=2,
    )
    y_mb2[0, 4].sum().backward()
    assert torch.equal(v_mb1.grad, v_mb2.grad), "A6 mutated scalar tensor m_bucket affected backward!"
    report["reg_R3_1_to_13_A4_A6"] = "PASS"

    # ===== 16d. Permanent Round 4 Astra Regressions (R4-1 .. R4-10, Adv B/D/E/F/G) =====
    # R4-1: First-order contraction underflow (`q=1e-260, k=[1,-1], v=[1e-100,-1e-100], tau=1e258`) + mixed-coord + low-rank!
    q_r41 = torch.tensor([[[[1e-260]]]], dtype=torch.float64)
    k_r41 = torch.tensor([1.0, -1.0], dtype=torch.float64).view(1, 2, 1, 1)
    v_r41 = torch.tensor([1e-100, -1e-100], dtype=torch.float64).view(1, 2, 1, 1)
    d_r41 = torch.zeros((1, 2), dtype=torch.int64)
    e_r41 = torch.tensor([[0, 1]], dtype=torch.int64)
    qd_41 = torch.zeros((1, 1), dtype=torch.int64)
    qe_41 = torch.tensor([[2]], dtype=torch.int64)
    y_ref_41 = retrieve_dense_reference(q_r41, k_r41, v_r41, 1e258, 1.0, d_r41, e_r41, q_doc=qd_41, q_ev=qe_41, q_rail_pos=qe_41)
    exact_41 = 1e-100 * (2.0 * math.sinh(0.01)) / (1.0 + 2.0 * math.cosh(0.01))
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True, low_rank=None)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=None)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True, low_rank=None)),
    ):
        y_41, aux_41 = eng_fn(q_r41, k_r41, v_r41, 1e258, 1.0, d_r41, e_r41, q_doc=qd_41, q_ev=qe_41, q_rail_pos=qe_41, return_cert=True, **kw)
        assert float(aux_41["cert_l2"][0, 0, 0].item()) >= exact_41, f"R4-1 {eng_nm} cert={aux_41['cert_l2'].item()} < {exact_41}"
        _assert_cert_zero_slack(y_41, y_ref_41, aux_41["cert_l2"], f"R4-1-{eng_nm}")
    # Mixed-coordinate & low-rank R4-1 variants
    q_r41m = torch.tensor([[[[0.0, 1e-260]]]], dtype=torch.float64)
    k_r41m = torch.tensor([[0.0, 1.0], [0.0, -1.0]], dtype=torch.float64).view(1, 2, 1, 2)
    v_r41m = torch.tensor([[1e-100, 0.0], [-1e-100, 0.0]], dtype=torch.float64).view(1, 2, 1, 2)
    y_ref_41m = retrieve_dense_reference(q_r41m, k_r41m, v_r41m, 1e258, 1.0, d_r41, e_r41, q_doc=qd_41, q_ev=qe_41, q_rail_pos=qe_41)
    for lr_41 in (None, 1):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True, low_rank=lr_41)),
            ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=lr_41)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True, low_rank=lr_41)),
        ):
            y_41m, aux_41m = eng_fn(q_r41m, k_r41m, v_r41m, 1e258, 1.0, d_r41, e_r41, q_doc=qd_41, q_ev=qe_41, q_rail_pos=qe_41, return_cert=True, **kw)
            _assert_cert_zero_slack(y_41m, y_ref_41m, aux_41m["cert_l2"], f"R4-1m-{eng_nm}-lr{lr_41}")

    # R4-2: Accumulated weighted-value underflow (`64` terms `100 * m * exp(-6)`) verified against independent analytic oracle!
    m_sub = math.ulp(0.0)
    q_r42 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    k_r42 = torch.tensor([0.0] + [-6.0] * 64, dtype=torch.float64).view(1, 65, 1, 1)
    v_r42 = torch.tensor([0.0] + [100.0 * m_sub] * 64, dtype=torch.float64).view(1, 65, 1, 1)
    d_r42 = torch.zeros((1, 65), dtype=torch.int64)
    e_r42 = torch.arange(65, dtype=torch.int64).unsqueeze(0)
    qd_42 = torch.zeros((1, 1), dtype=torch.int64)
    qe_42 = torch.tensor([[65]], dtype=torch.int64)
    exact_42 = (6400.0 * math.exp(-6.0) / (2.0 + 64.0 * math.exp(-6.0))) * m_sub
    for fo_42 in (False, True):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=65, k_open=1, use_first_order=fo_42)),
            ("tree", retrieve_paged_train_tree, dict(page_size=65, branch_factor=2, k_beam=1, k_open=1, use_first_order=fo_42)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=65, b_coarse=1, k_open=1, m_bucket=None, use_first_order=fo_42)),
        ):
            y_42, aux_42 = eng_fn(q_r42, k_r42, v_r42, 1.0, 1.0, d_r42, e_r42, q_doc=qd_42, q_ev=qe_42, q_rail_pos=qe_42, return_cert=True, **kw)
            act_err_42 = abs(float(y_42.item()) - exact_42)
            cert_42 = float(aux_42["cert_l2"][0, 0, 0].item())
            assert cert_42 >= act_err_42, f"R4-2 {eng_nm} fo={fo_42}: cert={cert_42:.6e} < actual={act_err_42:.6e}"

    # R4-3: Overflowing first-order contraction (`q=[1,1,1e250], v=[1e100,-1e100,0], tau=1e-252`) -> exact finite `dk[0]` & `dtau`!
    q_r43 = torch.tensor([1.0, 1.0, 1e250], dtype=torch.float64).view(1, 3, 1, 1)
    k_r43_0 = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64).view(1, 3, 1, 1)
    v_r43_0 = torch.tensor([1e100, -1e100, 0.0], dtype=torch.float64).view(1, 3, 1, 1)
    d_r43 = torch.zeros((1, 3), dtype=torch.int64)
    e_r43 = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True)),
    ):
        k_43 = k_r43_0.clone().requires_grad_(True)
        tau_43 = torch.tensor([1e-252], dtype=torch.float64, requires_grad=True)
        y_43, aux_43 = eng_fn(q_r43, k_43, v_r43_0, tau_43, 1.0, d_r43, e_r43, return_cert=True, **kw)
        assert abs(float(y_43[0, 0, 0, 0].item()) - 5e99) < 1e88
        assert (~torch.isnan(aux_43["cert_l2"])).all() and torch.isinf(aux_43["cert_l2"][0, 0, 2])
        y_43[0, 0, 0, 0].backward()
        assert torch.isfinite(k_43.grad).all() and torch.isfinite(tau_43.grad).all(), f"R4-3 NaN grad on {eng_nm}!"
        assert abs(float(k_43.grad[0, 0, 0, 0].item()) - 2.5e-153) < 1e-162, f"R4-3 {eng_nm} dk0={k_43.grad[0,0,0,0].item()}"
        assert abs(float(tau_43.grad[0].item()) - 2.5e99) < 1e88, f"R4-3 {eng_nm} dtau={tau_43.grad[0].item()}"

    # Adv B + R5-3: Dense reference raises ValueError on overflowing future score `k=[0, 1e308]` (NO silent 0.0!)
    k_advb = k_r39_0.clone().requires_grad_(True)
    tau_advb = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    raised_advb = False
    try:
        retrieve_dense_reference(q_r39, k_advb, v_r39_0, tau_advb, 1.0, d_r39, e_r39, causal_rail_mode="le")
    except ValueError:
        raised_advb = True
    assert raised_advb, "Adv B/R5-3: retrieve_dense_reference silently returned on overflowing score!"

    # R4-4: Tree-pages substitution, `pages.n_fine_pages` mutation, and `tree.branch_factor` mutation ALL rejected!
    q_r44 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
    k_r44 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
    v_r44 = torch.tensor([1.0, 0.0], dtype=torch.float64).view(1, 2, 1, 1).requires_grad_(True)
    d_44a = torch.tensor([[0, 0]], dtype=torch.int64)
    d_44b = torch.tensor([[1, 0]], dtype=torch.int64)
    e_44 = torch.tensor([[0, 1]], dtype=torch.int64)
    tr_44 = build_causal_tree_diff(k_r44, v_r44, d_44a, e_44, page_size=2, branch_factor=2)
    tr_44.pages = build_causal_pages_diff(k_r44, v_r44, d_44b, e_44, page_size=2)
    raised_44a = False
    try:
        retrieve_paged_train_tree(q_r44, k_r44, v_r44, 1.0, 1.0, d_44b, e_44, tree=tr_44, k_beam=0, k_open=0)
    except ValueError:
        raised_44a = True
    assert raised_44a, "R4-4(a) accepted mismatched tree.pages swap!"

    pg_44b = build_causal_pages_diff(k_r44, v_r44.detach(), d_44a, e_44, page_size=1)
    pg_44b.n_fine_pages = 1
    raised_44b = False
    try:
        retrieve_paged_train_1level(q_r44, k_r44, v_r44.detach(), 1.0, 1.0, d_44a, e_44, pages=pg_44b, k_open=0)
    except ValueError:
        raised_44b = True
    assert raised_44b, "R4-4(b) accepted mutated pages.n_fine_pages!"

    k_44c = torch.zeros((1, 4, 1, 1), dtype=torch.float64)
    v_44c = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    d_44c = torch.zeros((1, 4), dtype=torch.int64)
    e_44c = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    tr_44c = build_causal_tree_diff(k_44c, v_44c, d_44c, e_44c, page_size=1, branch_factor=4)
    tr_44c.branch_factor = 2
    raised_44c = False
    try:
        retrieve_paged_train_tree(k_44c, k_44c, v_44c, 1.0, 1.0, d_44c, e_44c, tree=tr_44c, k_beam=0, k_open=0)
    except ValueError:
        raised_44c = True
    assert raised_44c, "R4-4(c) accepted mutated tree.branch_factor!"

    # R4-5: Symmetric grad compatibility (trainable cache + detached call) AND detached exact-record block replacement rejected!
    for eng_nm in ("1level", "tree"):
        v_45 = torch.tensor([1.0, 2.0], dtype=torch.float64).view(1, 2, 1, 1).requires_grad_(True)
        k_45 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
        q_45 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
        c_45a = build_causal_pages_diff(k_45, v_45, d_44a, e_44, page_size=2) if eng_nm == "1level" else build_causal_tree_diff(k_45, v_45, d_44a, e_44, page_size=2, branch_factor=2)
        raised_45a = False
        try:
            if eng_nm == "1level":
                retrieve_paged_train_1level(q_45, k_45, v_45.detach(), 1.0, 1.0, d_44a, e_44, q_doc=qd_41, q_ev=qe_41, q_rail_pos=qe_41, pages=c_45a, k_open=0)
            else:
                retrieve_paged_train_tree(q_45, k_45, v_45.detach(), 1.0, 1.0, d_44a, e_44, q_doc=qd_41, q_ev=qe_41, q_rail_pos=qe_41, tree=c_45a, k_beam=0, k_open=0)
        except ValueError:
            raised_45a = True
        assert raised_45a, f"R4-5(A) accepted detached v_mem with trainable {eng_nm} cache!"

        c_45b = build_causal_pages_diff(k_45, v_45, d_44b, e_44, page_size=2) if eng_nm == "1level" else build_causal_tree_diff(k_45, v_45, d_44b, e_44, page_size=2, branch_factor=2)
        pg_ref = c_45b if eng_nm == "1level" else c_45b.pages
        pg_ref.rail_block.v_blk = pg_ref.rail_block.v_blk.detach()
        raised_45b = False
        try:
            if eng_nm == "1level":
                retrieve_paged_train_1level(q_r44, k_45, v_45, 1.0, 1.0, d_44b, e_44, pages=c_45b, k_open=0)
            else:
                retrieve_paged_train_tree(q_r44, k_45, v_45, 1.0, 1.0, d_44b, e_44, tree=c_45b, k_beam=0, k_open=0)
        except ValueError:
            raised_45b = True
        assert raised_45b, f"R4-5(B) accepted detached rail_block.v_blk on {eng_nm}!"

    # R4-6(A/B) & Adv D: Internal single-child inheritance, 3 collinear keys at C=0, AND zero wasted SVDs in mixed batches!
    q_46 = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float64)
    k_46a = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64).view(1, 4, 1, 2)
    val_46a = torch.tensor([[True, True, False, False]], dtype=torch.bool)
    d_46a = torch.zeros((1, 4), dtype=torch.int64)
    e_46a = torch.zeros((1, 4), dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=1)),
        ("geo-fine", retrieve_paged_train_geometric_simplex, dict(n_fine=4, tile_size=1, w_loc=2, b_coarse=1, fine_branch_factor=2, fine_k_beam=0, fine_k_open=0, use_first_order=True, low_rank=1)),
    ):
        v_46a = torch.zeros((1, 4, 1, 2), dtype=torch.float64, requires_grad=True)
        y_46a = eng_fn(q_46, k_46a, v_46a, 1.0, 1.0, d_46a, e_46a, val_46a, q_doc=qd_41, q_ev=torch.tensor([[4]]), q_rail_pos=torch.tensor([[4]]), **kw)
        y_46a[0, 0, 0, 0].backward()
        assert abs(float(v_46a.grad[0, 0, 0, 0].item()) - 0.0) < 1e-12 and abs(float(v_46a.grad[0, 1, 0, 0].item()) - (2.0 / 3.0)) < 1e-12, (
            f"R4-6(A) {eng_nm} dv[:2,0]={v_46a.grad[0,:2,0,0].tolist()}"
        )
    # R4-6(B): 3 collinear keys at v=0 -> exact dv[:, 0] = [0.0, 0.5, 0.25]
    k_46b = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=torch.float64).view(1, 3, 1, 2)
    d_46b = torch.zeros((1, 3), dtype=torch.int64)
    e_46b = torch.zeros((1, 3), dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=3, k_open=0, use_first_order=True, low_rank=1)),
        ("tree", retrieve_paged_train_tree, dict(page_size=3, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=1)),
        ("geo-fine", retrieve_paged_train_geometric_simplex, dict(n_fine=3, tile_size=2, w_loc=3, b_coarse=1, fine_branch_factor=2, fine_k_beam=0, fine_k_open=0, use_first_order=True, low_rank=1)),
    ):
        v_46b = torch.zeros((1, 3, 1, 2), dtype=torch.float64, requires_grad=True)
        y_46b = eng_fn(q_46, k_46b, v_46b, 1.0, 1.0, d_46b, e_46b, q_doc=qd_41, q_ev=torch.tensor([[3]]), q_rail_pos=torch.tensor([[3]]), **kw)
        y_46b[0, 0, 0, 0].backward()
        got_46b = v_46b.grad[0, :, 0, 0].tolist()
        for g_v, e_v in zip(got_46b, (0.0, 0.5, 0.25)):
            assert abs(g_v - e_v) < 1e-12, f"R4-6(B) {eng_nm} dv={got_46b} != [0, 0.5, 0.25]"
    # Adv D: Mixed batch (page 0 W=2 exact, page 1 W=3 non-collinear) executes ONLY 2 SVDs (not 4)!
    k_advd = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], dtype=torch.float64).view(1, 6, 1, 3)
    v_advd = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.], [2., 0., 0.], [0., 1., 0.], [0., 0., 0.5]], dtype=torch.float64).view(1, 6, 1, 3)
    val_advd = torch.tensor([[True, True, False, True, True, True]], dtype=torch.bool)
    mon_advd = _QuadAndMemDispatch()
    with mon_advd:
        pg_advd = build_causal_pages_diff(k_advd, v_advd, torch.zeros((1, 6), dtype=torch.int64), torch.zeros((1, 6), dtype=torch.int64), val_advd, page_size=3, use_first_order=True, low_rank=1)
    assert mon_advd.svd_ops == 2 and pg_advd.svd_calls == 2, f"Adv D mixed batch executed {mon_advd.svd_ops} SVDs (expected 2)!"

    # R4-7: Mutable `fine_k_open` tensor mutated between forward & backward CANNOT alter backward gradients!
    fko_mut = torch.tensor(0, dtype=torch.int64)
    q_47 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    k_47 = torch.tensor([-1.0, 1.0, 0.0], dtype=torch.float64).view(1, 3, 1, 1)
    v_47a = torch.tensor([-1.0, 1.0, 0.0], dtype=torch.float64).view(1, 3, 1, 1).requires_grad_(True)
    v_47b = v_47a.detach().clone().requires_grad_(True)
    d_47 = torch.tensor([[0, 0, 1]], dtype=torch.int64)
    e_47 = torch.zeros((1, 3), dtype=torch.int64)
    y_47a = retrieve_paged_train_geometric_simplex(
        q_47, k_47, v_47a, 1.0, 1.0, d_47, e_47, n_fine=2, tile_size=2, b_coarse=1,
        q_doc=qd_41, q_ev=qd_41, q_rail_pos=qd_41, fine_k_beam=0, fine_k_open=fko_mut,
    )
    fko_mut.fill_(1)
    y_47a.sum().backward()
    y_47b = retrieve_paged_train_geometric_simplex(
        q_47, k_47, v_47b, 1.0, 1.0, d_47, e_47, n_fine=2, tile_size=2, b_coarse=1,
        q_doc=qd_41, q_ev=qd_41, q_rail_pos=qd_41, fine_k_beam=0, fine_k_open=0,
    )
    y_47b.sum().backward()
    assert torch.equal(v_47a.grad, v_47b.grad), f"R4-7 mutable fine_k_open changed bwd grad: {v_47a.grad.flatten().tolist()} vs {v_47b.grad.flatten().tolist()}"

    # R4-8 & R4-9 & Adv F: Dispatch tracker measuring BOTH `slice_backward` AND newly allocated storage bytes (not expanded views)!
    class _AllocAndSliceDispatch(TorchDispatchMode):
        def __init__(self):
            self.slice_bwd_calls = 0
            self.slice_bwd_elems = 0
            self.max_alloc_bytes = 0
            self.qk_mul_calls = 0
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            in_ptrs: set[int] = set()
            for a in args:
                if isinstance(a, torch.Tensor):
                    in_ptrs.add(int(a.untyped_storage().data_ptr()))
                elif isinstance(a, (list, tuple)):
                    for x in a:
                        if isinstance(x, torch.Tensor):
                            in_ptrs.add(int(x.untyped_storage().data_ptr()))
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor):
                fname = str(func)
                if "slice_backward" in fname:
                    self.slice_bwd_calls += 1
                    self.slice_bwd_elems += int(out.numel())
                elif fname == "aten.mul.Tensor" and out.ndim == 6 and out.dtype == torch.float64:
                    a0, a1 = args[0], args[1]
                    if isinstance(a0, torch.Tensor) and isinstance(a1, torch.Tensor) and a0.ndim == 6 and a1.ndim == 6 and a0.size(-2) == 1 and a1.size(-2) > 1:
                        self.qk_mul_calls += 1
                st = out.untyped_storage()
                if st.nbytes() > self.max_alloc_bytes and int(st.data_ptr()) not in in_ptrs:
                    self.max_alloc_bytes = int(st.nbytes())
            elif isinstance(out, (list, tuple)):
                for x in out:
                    if isinstance(x, torch.Tensor):
                        st = x.untyped_storage()
                        if st.nbytes() > self.max_alloc_bytes and int(st.data_ptr()) not in in_ptrs:
                            self.max_alloc_bytes = int(st.nbytes())
            return out

    # R4-8: ZERO `aten.slice_backward` across full-sequence `Q=N, d=64, fo=True` fwd+bwd on tree & geo!
    for n_48 in (256, 512):
        for eng_nm, eng_fn, kw in (
            ("tree", retrieve_paged_train_tree, dict(page_size=16, branch_factor=4, k_beam=0, k_open=0, use_first_order=True)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=16, b_coarse=2, k_open=0, use_first_order=True)),
        ):
            q_48 = torch.ones((1, n_48, 1, 64), dtype=torch.float64, requires_grad=True)
            k_48 = torch.ones((1, n_48, 1, 64), dtype=torch.float64, requires_grad=True)
            v_48 = torch.ones((1, n_48, 1, 64), dtype=torch.float64, requires_grad=True)
            d_48 = torch.zeros((1, n_48), dtype=torch.int64)
            e_48 = torch.arange(n_48, dtype=torch.int64).unsqueeze(0)
            mon_48 = _AllocAndSliceDispatch()
            with mon_48:
                y_48 = eng_fn(q_48, k_48, v_48, 1.0, 1.0, d_48, e_48, **kw)
                y_48.sum().backward()
            assert mon_48.slice_bwd_calls == 0 and mon_48.slice_bwd_elems == 0, (
                f"R4-8 {eng_nm} N={n_48} had {mon_48.slice_bwd_calls} slice_backward ({mon_48.slice_bwd_elems} elems)!"
            )

    # R4-9: ALL 6 Astra R4-9 ceiling repros strictly <= 16 MiB (16,777,216 bytes) fwd + bwd!
    max_bytes_16m = _WORK_MEM_BUDGET * 8
    # Case 1: Trainable K/V R3-11(B) cached 1-level (`N=1152, page_size=2, d=64`)
    mon_49_1 = _AllocAndSliceDispatch()
    with mon_49_1:
        k_49_1 = torch.ones((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
        v_49_1 = torch.ones((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
        q_49_1 = torch.ones((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
        d_49_1 = torch.zeros((1, 1152), dtype=torch.int64)
        e_49_1 = torch.arange(1152, dtype=torch.int64).unsqueeze(0)
        p_49_1 = build_causal_pages_diff(k_49_1, v_49_1, d_49_1, e_49_1, page_size=2, use_first_order=True)
        y_49_1 = retrieve_paged_train_1level(
            q_49_1, k_49_1, v_49_1, 1.0, 1.0, d_49_1, e_49_1,
            q_doc=qd_41, q_ev=torch.tensor([[1151]]), q_rail_pos=torch.tensor([[1151]]),
            pages=p_49_1, k_open=0, use_first_order=True,
        )
        y_49_1.sum().backward()
    assert mon_49_1.max_alloc_bytes <= max_bytes_16m, f"R4-9 Case 1 exceeded 16 MiB: {mon_49_1.max_alloc_bytes / (1024**2):.2f} MiB"

    # Case 2: Fresh 1-level & tree (`N=1152, page_size=2, d=64`)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=4, k_beam=0, k_open=0, use_first_order=True)),
    ):
        mon_49_2 = _AllocAndSliceDispatch()
        with mon_49_2:
            k_49 = torch.ones((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
            v_49 = torch.ones((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
            q_49 = torch.ones((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
            y_49 = eng_fn(q_49, k_49, v_49, 1.0, 1.0, d_49_1, e_49_1, q_doc=qd_41, q_ev=torch.tensor([[1151]]), q_rail_pos=torch.tensor([[1151]]), **kw)
            y_49.sum().backward()
        assert mon_49_2.max_alloc_bytes <= max_bytes_16m, f"R4-9 Case 2 ({eng_nm}) exceeded 16 MiB: {mon_49_2.max_alloc_bytes / (1024**2):.2f} MiB"

    # Case 3: Geometric (`N=576, w_loc=16, b_coarse=16, d=64`)
    mon_49_3 = _AllocAndSliceDispatch()
    with mon_49_3:
        k_49_3 = torch.ones((1, 576, 1, 64), dtype=torch.float64, requires_grad=True)
        v_49_3 = torch.ones((1, 576, 1, 64), dtype=torch.float64, requires_grad=True)
        q_49_3 = torch.ones((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
        d_49_3 = torch.zeros((1, 576), dtype=torch.int64)
        e_49_3 = torch.arange(576, dtype=torch.int64).unsqueeze(0)
        y_49_3 = retrieve_paged_train_geometric_simplex(
            q_49_3, k_49_3, v_49_3, 1.0, 1.0, d_49_3, e_49_3,
            q_doc=qd_41, q_ev=torch.tensor([[575]]), q_rail_pos=torch.tensor([[575]]),
            w_loc=16, b_coarse=16, k_open=0, use_first_order=True,
        )
        y_49_3.sum().backward()
    assert mon_49_3.max_alloc_bytes <= max_bytes_16m, f"R4-9 Case 3 exceeded 16 MiB: {mon_49_3.max_alloc_bytes / (1024**2):.2f} MiB"

    # Case 4: Geometric (`N=1152, w_loc=64, b_coarse=1, low_rank=32, d=64`)
    mon_49_4 = _AllocAndSliceDispatch()
    with mon_49_4:
        k_49_4 = torch.ones((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
        v_49_4 = torch.ones((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
        q_49_4 = torch.ones((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
        y_49_4 = retrieve_paged_train_geometric_simplex(
            q_49_4, k_49_4, v_49_4, 1.0, 1.0, d_49_1, e_49_1,
            q_doc=qd_41, q_ev=torch.tensor([[1151]]), q_rail_pos=torch.tensor([[1151]]),
            w_loc=64, b_coarse=1, k_open=0, use_first_order=True, low_rank=32,
        )
        y_49_4.sum().backward()
    assert mon_49_4.max_alloc_bytes <= max_bytes_16m, f"R4-9 Case 4 exceeded 16 MiB: {mon_49_4.max_alloc_bytes / (1024**2):.2f} MiB"

    # Case 5: Temporal `N=20480, page_size=160, d=64` (1-level & tree, fwd + bwd!)
    d_49_5 = torch.zeros((1, 20480), dtype=torch.int64)
    e_49_5 = torch.arange(20480, dtype=torch.int64).unsqueeze(0)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=160, k_open=0, use_first_order=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=160, branch_factor=4, k_beam=0, k_open=0, use_first_order=True)),
    ):
        mon_49_5 = _AllocAndSliceDispatch()
        with mon_49_5:
            k_49_5 = torch.ones((1, 20480, 1, 64), dtype=torch.float64, requires_grad=True)
            v_49_5 = torch.ones((1, 20480, 1, 64), dtype=torch.float64, requires_grad=True)
            q_49_5 = torch.ones((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
            y_49_5 = eng_fn(q_49_5, k_49_5, v_49_5, 1.0, 1.0, d_49_5, e_49_5, q_doc=qd_41, q_ev=torch.tensor([[20479]]), q_rail_pos=torch.tensor([[20479]]), **kw)
            y_49_5.sum().backward()
        assert mon_49_5.max_alloc_bytes <= max_bytes_16m, f"R4-9 Case 5 ({eng_nm}) exceeded 16 MiB: {mon_49_5.max_alloc_bytes / (1024**2):.2f} MiB"

    # Adv F: Recursive `_digest_tensors` keeps every slice strictly <= 4 MiB even on `[24,24,32,32,32]`!
    mon_advf = _AllocAndSliceDispatch()
    exp_advf = torch.ones((1, 1, 1, 1, 1), dtype=torch.float64).expand(24, 24, 32, 32, 32)
    with mon_advf:
        dig_f = _digest_tensors([exp_advf])
    assert len(dig_f) == 16 and mon_advf.max_alloc_bytes <= (_WORK_MEM_BUDGET // 4) * 8, (
        f"Adv F _digest_tensors exceeded 4 MiB: {mon_advf.max_alloc_bytes / (1024**2):.2f} MiB"
    )

    # R4-10(A/B), Adv E, Adv G: Sound UB MACs, single QK pass in forward, schedule-violation telemetry, & exact integer `bit_length`!
    q_10a = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_10a = torch.cat((torch.full((1, 64, 1, 1), 2.0, dtype=torch.float64), torch.ones((1, 4, 1, 1), dtype=torch.float64)), dim=1)
    v_10a = torch.ones((1, 68, 1, 1), dtype=torch.float64)
    d_10a = torch.zeros((1, 68), dtype=torch.int64)
    e_10a = torch.cat((torch.zeros((1, 64), dtype=torch.int64), torch.arange(4, dtype=torch.int64).unsqueeze(0)), dim=1)
    for eng_nm, eng_fn, kw, m_kw in (
        ("paged_1level", retrieve_paged_train_1level, dict(n_fine=64, page_size=2, tile_size=None, k_open=4, return_cert=True), dict(mode="paged_1level", page_size=2, tile_size=None, k_open=4)),
        ("tree", retrieve_paged_train_tree, dict(n_fine=64, page_size=2, tile_size=4, branch_factor=4, k_beam=2, k_open=4, return_cert=True), dict(mode="tree", page_size=2, tile_size=4, branch_factor=4, k_beam=2, k_open=4)),
    ):
        _, aux_10a = eng_fn(q_10a, k_10a, v_10a, 1.0, 1.0, d_10a, e_10a, **kw)
        est_10a = estimate_subquad_semantic_macs(4, 64, 1, 1, **m_kw)
        assert est_10a["modeled_reference_upper_bound_macs"] >= aux_10a["executed_ops"]["executed_exact_macs_padded"], (
            f"R4-10(A) {eng_nm}: UB={est_10a['modeled_reference_upper_bound_macs']} < padded={aux_10a['executed_ops']['executed_exact_macs_padded']}"
        )
    q_10g = torch.ones((1, 2, 1, 1), dtype=torch.float64)
    _, aux_10g = retrieve_paged_train_geometric_simplex(
        q_10g, q_10g, q_10g, 1.0, 1.0, torch.zeros((1, 2), dtype=torch.int64), torch.arange(2).unsqueeze(0),
        w_loc=16, b_coarse=1, k_open=0, return_cert=True,
    )
    est_10g = estimate_subquad_semantic_macs(2, 0, 1, 1, "geometric_simplex", page_size=16, b_coarse=1, k_open=0)
    assert est_10g["modeled_reference_upper_bound_macs"] >= aux_10g["executed_ops"]["executed_exact_macs_padded"], (
        f"R4-10(A) geo: UB={est_10g['modeled_reference_upper_bound_macs']} < padded={aux_10g['executed_ops']['executed_exact_macs_padded']}"
    )
    assert aux_10g["executed_ops"]["mandatory_local_opened_blocks"] == 2  # Adv E!
    # Adv E: alternating events with page_size=1 reports schedule_violation_queries > 0!
    _, aux_adve = retrieve_paged_train_1level(
        torch.ones((1, 8, 1, 1), dtype=torch.float64), torch.ones((1, 8, 1, 1), dtype=torch.float64),
        torch.ones((1, 8, 1, 1), dtype=torch.float64), 1.0, 1.0,
        torch.zeros((1, 8), dtype=torch.int64), torch.tensor([[0, 1] * 4], dtype=torch.int64),
        page_size=1, k_open=0, return_cert=True,
    )
    assert aux_adve["executed_ops"]["schedule_violation_queries"] == 8
    # R4-10(B): Single QK pass in forward (1 `mul` per exact block pass, NOT 2!) across all 3 engines!
    q_10b = torch.ones((1, 16, 1, 1), dtype=torch.float64, requires_grad=True)
    k_10b = torch.ones((1, 16, 1, 1), dtype=torch.float64, requires_grad=True)
    v_10b = torch.ones((1, 16, 1, 1), dtype=torch.float64, requires_grad=True)
    d_10b = torch.zeros((1, 16), dtype=torch.int64)
    e_10b = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, q_chunk_size=16, return_cert=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, q_chunk_size=16, return_cert=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, q_chunk_size=16, return_cert=True)),
    ):
        mon_10b = _AllocAndSliceDispatch()
        with mon_10b:
            _, aux_10b = eng_fn(q_10b, k_10b, v_10b, 1.0, 1.0, d_10b, e_10b, **kw)
        # Exact QK broadcast product (`q [...,1,d] * k [...,p_sz,d]`): strictly 1 QK pass in forward (NOT 2!)
        assert mon_10b.qk_mul_calls == 1 and aux_10b["executed_ops"]["qk_passes_forward"] == 1, (
            f"R4-10(B) {eng_nm} ran {mon_10b.qk_mul_calls} QK passes in forward (expected 1)!"
        )
    # Adv G: Exact integer `scan_steps == 50` for `n_blk = 2^49 + 1`!
    n_blk_big = (1 << 49) + 1
    est_advg = estimate_subquad_semantic_macs(16 * n_blk_big, 0, 1, 1, "geometric_simplex", page_size=16, b_coarse=1, b_fine=1)
    # build_macs = route(16*n_blk) + scan(n_blk * 50 * 1 * 3 + 2 * 16 * n_blk) = n_blk * (16 + 150 + 32) = 198 * n_blk
    assert est_advg["build_macs"] == 198 * n_blk_big, f"Adv G build_macs={est_advg['build_macs']} != {198 * n_blk_big}"
    # Proactive subnormal `q_n` & dot-product underflow regressions (`ModSwapped` + `1e-162` dot underflow!)
    q_msw = torch.tensor([[[[m_sub, m_sub]]]], dtype=torch.float64)
    k_msw = torch.tensor([[1e22, 1e22], [-1e22, -1e22]], dtype=torch.float64).view(1, 2, 1, 2)
    v_msw = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64).view(1, 2, 1, 2)
    s_msw = 1e300 * (2.0 * 1e22 * m_sub)
    exact_msw = (2.0 * math.cosh(s_msw)) / (1e5 + 2.0 * math.cosh(s_msw))
    for fo_sw in (False, True):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=fo_sw)),
            ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=fo_sw)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=fo_sw)),
        ):
            y_sw, aux_sw = eng_fn(q_msw, k_msw, v_msw, 1e300, 1e5, d_r41, e_r41, q_doc=qd_41, q_ev=qe_41, q_rail_pos=qe_41, return_cert=True, **kw)
            err_sw = abs(float(y_sw[0, 0, 0, 0].item()) - exact_msw)
            assert float(aux_sw["cert_l2"][0, 0, 0].item()) >= err_sw, f"Subnormal q_n {eng_nm} fo={fo_sw}: cert={aux_sw['cert_l2'].item()} < {err_sw}"

    report["reg_R4_1_to_10_Adv"] = "PASS"

    # ===== 16e. Permanent Round 5 Astra Regressions (R5-1 .. R5-8, Adv C/D/E/F) =====
    # R5-1(A): Subnormal `v=1e-312` with `k=[1e16, 1]` -> log-domain `E_eval` + fail-closed envelope (cert >= 4.621e-313, NEVER NaN!)
    q_51a = torch.tensor([[[[1.0, 1.0]]]], dtype=torch.float64)
    k_51a = torch.tensor([[1e16, 1.0], [1e16, 0.0]], dtype=torch.float64).view(1, 2, 1, 2)
    v_51a = torch.tensor([[1e-312, 0.0], [-1e-312, 0.0]], dtype=torch.float64).view(1, 2, 1, 2)
    d_51 = torch.zeros((1, 2), dtype=torch.int64)
    e_51 = torch.tensor([[0, 1]], dtype=torch.int64)
    qd_51 = torch.zeros((1, 1), dtype=torch.int64)
    qe_51 = torch.tensor([[2]], dtype=torch.int64)
    for fo_51 in (False, True):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=fo_51)),
            ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=fo_51)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=fo_51)),
        ):
            _, aux_51a = eng_fn(q_51a, k_51a, v_51a, 1.0, 1.0, d_51, e_51, q_doc=qd_51, q_ev=qe_51, q_rail_pos=qe_51, return_cert=True, **kw)
            c_51a = float(aux_51a["cert_l2"][0, 0, 0].item())
            assert (not math.isnan(c_51a)) and c_51a >= 4.621e-313, f"R5-1(A) {eng_nm} fo={fo_51}: cert={c_51a}"

    # R5-1(B): `0 * inf` NaN cert elimination on `q=[1e200,0], k=[0,1e200], v=[0,0], tau=1e150` -> cert == +inf (NOT NaN!)
    q_51b = torch.tensor([[[[1e200, 0.0]]]], dtype=torch.float64)
    k_51b = torch.tensor([[[[0.0, 1e200]]]], dtype=torch.float64)
    v_51b = torch.zeros((1, 1, 1, 2), dtype=torch.float64)
    d_51b = torch.zeros((1, 1), dtype=torch.int64)
    e_51b = torch.zeros((1, 1), dtype=torch.int64)
    for fo_51 in (False, True):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=1, k_open=0, use_first_order=fo_51)),
            ("tree", retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0, use_first_order=fo_51)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0, use_first_order=fo_51)),
        ):
            _, aux_51b = eng_fn(q_51b, k_51b, v_51b, 1e150, 1.0, d_51b, e_51b, return_cert=True, **kw)
            c_51b = float(aux_51b["cert_l2"][0, 0, 0].item())
            assert (not math.isnan(c_51b)) and math.isinf(c_51b) and c_51b > 0.0, f"R5-1(B) {eng_nm} fo={fo_51}: cert={c_51b}"

    # R5-1(C): Inside coarse envelope (`[1e-20, 1e20], tau<=1e4`), `k=[1e16, 1], v=1e-18` gives finite sound cert!
    v_51c = torch.tensor([[1e-18, 0.0], [-1e-18, 0.0]], dtype=torch.float64).view(1, 2, 1, 2)
    y_51c_ref = retrieve_dense_reference(q_51a, k_51a, v_51c, 1.0, 1.0, d_51, e_51, q_doc=qd_51, q_ev=qe_51, q_rail_pos=qe_51)
    y_51c, aux_51c = retrieve_paged_train_1level(
        q_51a, k_51a, v_51c, 1.0, 1.0, d_51, e_51, q_doc=qd_51, q_ev=qe_51, q_rail_pos=qe_51, page_size=2, k_open=0, return_cert=True,
    )
    assert torch.isfinite(aux_51c["cert_l2"]).all()
    _assert_cert_zero_slack(y_51c, y_51c_ref, aux_51c["cert_l2"], "R5-1(C)-inside-env")

    # R5-2: `q=0, k=0, v=1e100, tau=1e258, u=1` -> exact finite grads (`dq=0, dk=0, dv=0.5, dtau=0`) across ALL 3 engines + dense!
    for fo_52 in (False, True):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=1, k_open=0, use_first_order=fo_52, return_cert=True)),
            ("tree", retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0, use_first_order=fo_52, return_cert=True)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0, use_first_order=fo_52, return_cert=True)),
            ("dense", retrieve_dense_reference, dict()),
        ):
            if eng_nm == "dense" and fo_52:
                continue
            q52 = torch.zeros((1, 1, 1, 1), dtype=torch.float64, requires_grad=True)
            k52 = torch.zeros((1, 1, 1, 1), dtype=torch.float64, requires_grad=True)
            v52 = torch.full((1, 1, 1, 1), 1e100, dtype=torch.float64, requires_grad=True)
            t52 = torch.tensor([1e258], dtype=torch.float64, requires_grad=True)
            u52 = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
            res52 = eng_fn(q52, k52, v52, t52, u52, d_51b, e_51b, **kw)
            y52 = res52[0] if isinstance(res52, tuple) else res52
            assert abs(float(y52.item()) - 5e99) < 1e88
            y52.sum().backward()
            for gnm, gt in (("q", q52.grad), ("k", k52.grad), ("v", v52.grad), ("tau", t52.grad), ("u", u52.grad)):
                assert gt is not None and torch.isfinite(gt).all(), f"R5-2 {eng_nm} fo={fo_52} nonfinite grad {gnm}={gt}"
            assert float(q52.grad.item()) == 0.0 and float(k52.grad.item()) == 0.0 and float(t52.grad.item()) == 0.0
            assert abs(float(v52.grad.item()) - 0.5) < 1e-12

    # R5-3: `return_cert=False` MUST raise ValueError on guarded unsafe rows (all 3 engines + dense); `return_cert=True` -> cert=+inf!
    q53 = torch.tensor([[[[1e250]]]], dtype=torch.float64)
    k53 = torch.tensor([[[[1e100]]]], dtype=torch.float64)
    v53 = torch.ones((1, 1, 1, 1), dtype=torch.float64)
    for fo_53 in (False, True):
        for eng_nm, eng_fn, kw in (
            ("1level", retrieve_paged_train_1level, dict(page_size=1, k_open=0, use_first_order=fo_53)),
            ("tree", retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0, use_first_order=fo_53)),
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0, use_first_order=fo_53)),
            ("dense", retrieve_dense_reference, dict()),
        ):
            if eng_nm == "dense" and fo_53:
                continue
            raised_53 = False
            try:
                eng_fn(q53, k53, v53, 1e-300, 1.0, d_51b, e_51b, **kw)
            except ValueError:
                raised_53 = True
            assert raised_53, f"R5-3 {eng_nm} fo={fo_53} silently returned with return_cert=False!"
            if eng_nm != "dense":
                _, aux53 = eng_fn(q53, k53, v53, 1e-300, 1.0, d_51b, e_51b, return_cert=True, **kw)
                assert torch.isinf(aux53["cert_l2"]).all(), f"R5-3 {eng_nm} fo={fo_53} did not return cert=+inf!"

    # R5-4: In-place `detach_().requires_grad_()` on cached page/tree summary tensors MUST raise ValueError!
    q54 = torch.ones((1, 2, 1, 1), dtype=torch.float64)
    k54 = torch.zeros((1, 2, 1, 1), dtype=torch.float64)
    v54 = torch.tensor([1.0, 2.0], dtype=torch.float64).view(1, 2, 1, 1).requires_grad_(True)
    p54 = build_causal_pages_diff(k54, v54, d_51, e_51, page_size=2)
    p54.v_sum.detach_().requires_grad_()
    r54p = False
    try:
        retrieve_paged_train_1level(q54, k54, v54, 1.0, 1.0, d_51, e_51, pages=p54, k_open=0)
    except ValueError:
        r54p = True
    assert r54p, "R5-4: pages.v_sum.detach_().requires_grad_() bypassed provenance!"
    t54 = build_causal_tree_diff(k54, v54, d_51, e_51, page_size=2, branch_factor=2)
    t54.levels[0].v_sum.detach_().requires_grad_()
    r54t = False
    try:
        retrieve_paged_train_tree(q54, k54, v54, 1.0, 1.0, d_51, e_51, tree=t54, k_beam=0, k_open=0)
    except ValueError:
        r54t = True
    assert r54t, "R5-4: tree.levels[0].v_sum.detach_().requires_grad_() bypassed provenance!"

    # R5-5: Affine rank-1 values `v=[[-1,1],[1,1],[0,1]]` with `k=0, low_rank=1` -> exact `dk[:,0]=[-0.25,0.25,0]` & 0 SVDs!
    q55 = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float64)
    v55 = torch.tensor([[-1.0, 1.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64).view(1, 3, 1, 2)
    d55 = torch.zeros((1, 3), dtype=torch.int64)
    e55 = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    qd55 = torch.zeros((1, 1), dtype=torch.int64)
    qe55 = torch.tensor([[3]], dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=3, k_open=0, use_first_order=True, low_rank=1, return_cert=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=3, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=1, return_cert=True)),
        ("geo_fine", retrieve_paged_train_geometric_simplex, dict(n_fine=3, tile_size=2, fine_k_beam=0, fine_k_open=0, use_first_order=True, low_rank=1, return_cert=True)),
    ):
        k55 = torch.zeros((1, 3, 1, 2), dtype=torch.float64, requires_grad=True)
        y55, aux55 = eng_fn(q55, k55, v55, 1.0, 1.0, d55, e55, q_doc=qd55, q_ev=qe55, q_rail_pos=qe55, **kw)
        y55[0, 0, 0, 0].backward()
        assert aux55["executed_ops"]["svd_calls"] == 0, f"R5-5 {eng_nm} ran {aux55['executed_ops']['svd_calls']} SVDs!"
        got_dk = k55.grad[0, :, 0, 0].tolist()
        for gi, exp_g in enumerate((-0.25, 0.25, 0.0)):
            assert abs(got_dk[gi] - exp_g) < 1e-12, f"R5-5 {eng_nm} dk[{gi}]={got_dk[gi]} != {exp_g}"

    # R5-5 internal tree merge (`n=4, page_size=2, bf=2, low_rank=1`, centered values rank 1, `W_par=4 > r+1=2`, 0 SVDs!)
    v55m = torch.tensor([[-1.0, 1.0], [1.0, 1.0], [0.0, 1.0], [2.0, 1.0]], dtype=torch.float64).view(1, 4, 1, 2)
    d55m = torch.zeros((1, 4), dtype=torch.int64)
    e55m = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    qe55m = torch.tensor([[4]], dtype=torch.int64)
    k55m_ref = torch.zeros((1, 4, 1, 2), dtype=torch.float64, requires_grad=True)
    y55m_ref, _ = retrieve_paged_train_tree(
        q55, k55m_ref, v55m, 1.0, 1.0, d55m, e55m, q_doc=qd55, q_ev=qe55m, q_rail_pos=qe55m,
        page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=None, return_cert=True,
    )
    y55m_ref[0, 0, 0, 0].backward()
    k55m_lr = torch.zeros((1, 4, 1, 2), dtype=torch.float64, requires_grad=True)
    y55m_lr, aux55m_lr = retrieve_paged_train_tree(
        q55, k55m_lr, v55m, 1.0, 1.0, d55m, e55m, q_doc=qd55, q_ev=qe55m, q_rail_pos=qe55m,
        page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=1, return_cert=True,
    )
    y55m_lr[0, 0, 0, 0].backward()
    assert aux55m_lr["executed_ops"]["svd_calls"] == 0, f"R5-5 internal merge ran {aux55m_lr['executed_ops']['svd_calls']} SVDs!"
    assert float((k55m_lr.grad - k55m_ref.grad).abs().max().item()) < 1e-12, f"R5-5 internal merge dk mismatch!"

    # R5-6: Sub-quadratic shard access (`_gather_sharded_geo` touches ONLY participating shards, NOT O(N_shards)!) + Adv F zero `slice_backward`!
    sh_test_shards = tuple(torch.randn((1, 1, 4, 2, 4, 4), dtype=torch.float64) for _ in range(32))
    sh_offs_t = torch.arange(0, 32 * 4 + 1, 4, dtype=torch.int64)
    # Querying only blocks 10 and 11 (both in shard 2!) MUST touch ONLY 1 shard (`<= 1` call, NOT 32!)
    blk_ids_56 = torch.tensor([[[[10, 11]]]], dtype=torch.int64)
    cid_ids_56 = torch.tensor([[[[0, 1]]]], dtype=torch.int64)
    orig_ggp = _gather_geo_prefix
    ggp_calls = [0]
    def _counted_ggp(*a, **kw):
        ggp_calls[0] += 1
        return orig_ggp(*a, **kw)
    globals()["_gather_geo_prefix"] = _counted_ggp
    try:
        out_56 = _gather_sharded_geo(sh_test_shards, blk_ids_56, cid_ids_56, 2, blk_offs_t=sh_offs_t)
    finally:
        globals()["_gather_geo_prefix"] = orig_ggp
    assert ggp_calls[0] == 1, f"R5-6 _gather_sharded_geo touched {ggp_calls[0]} shards for single-shard query (expected 1)!"
    assert torch.allclose(out_56[0, 0, 0, 0], sh_test_shards[2][0, 0, 2, 0])
    assert torch.allclose(out_56[0, 0, 0, 1], sh_test_shards[2][0, 0, 3, 1])

    # Adv F: zero `aten.slice_backward` on rank-1 small-W AND mixed fine+rail across ALL 3 engines!
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(n_fine=16, page_size=4, tile_size=2, k_open=1, use_first_order=True, low_rank=1)),
        ("tree", retrieve_paged_train_tree, dict(n_fine=16, page_size=4, tile_size=2, branch_factor=2, k_beam=1, k_open=1, use_first_order=True, low_rank=1)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(n_fine=16, w_loc=4, b_coarse=2, tile_size=2, fine_k_beam=1, fine_k_open=1, k_open=1, use_first_order=True, low_rank=1)),
    ):
        qaf = torch.randn((1, 8, 1, 4), dtype=torch.float64, requires_grad=True)
        kaf = torch.randn((1, 24, 1, 4), dtype=torch.float64, requires_grad=True)
        vaf = torch.randn((1, 24, 1, 4), dtype=torch.float64, requires_grad=True)
        daf = torch.zeros((1, 24), dtype=torch.int64)
        eaf = torch.zeros((1, 24), dtype=torch.int64)
        mon_af = _AllocAndSliceDispatch()
        with mon_af:
            yaf = eng_fn(qaf, kaf, vaf, 1.0, 1.0, daf, eaf, **kw)
            yaf.sum().backward()
        assert mon_af.slice_bwd_calls == 0, f"Adv F {eng_nm} dispatched {mon_af.slice_bwd_calls} slice_backward ops!"

    # R5-7: ALL 3 new Astra memory repros strictly <= 16 MiB (`<= _WORK_MEM_BUDGET` FP64 elems) & 0 `slice_backward`!
    # R5-7(B): `N=17952, page_size=33, d=64, fo=True` (no `F.pad` doubling 33->64!)
    q57b = torch.randn((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
    k57b = torch.randn((1, 17952, 1, 64), dtype=torch.float64, requires_grad=True)
    v57b = torch.randn((1, 17952, 1, 64), dtype=torch.float64, requires_grad=True)
    d57b = torch.zeros((1, 17952), dtype=torch.int64)
    e57b = torch.arange(17952, dtype=torch.int64).unsqueeze(0)
    qd57b = torch.zeros((1, 1), dtype=torch.int64)
    qe57b = torch.tensor([[17951]], dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=33, k_open=0, use_first_order=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=33, branch_factor=4, k_beam=0, k_open=0, use_first_order=True)),
    ):
        q_t = q57b.detach().clone().requires_grad_(True)
        k_t = k57b.detach().clone().requires_grad_(True)
        v_t = v57b.detach().clone().requires_grad_(True)
        mon_57b = _AllocAndSliceDispatch()
        with mon_57b:
            y57b = eng_fn(q_t, k_t, v_t, 0.1, 1.0, d57b, e57b, q_doc=qd57b, q_ev=qe57b, q_rail_pos=qe57b, **kw)
            y57b.sum().backward()
        assert mon_57b.max_alloc_bytes <= 16 * 1024 * 1024 and mon_57b.slice_bwd_calls == 0, (
            f"R5-7(B) {eng_nm}: max={mon_57b.max_alloc_bytes / (1024 * 1024):.2f} MiB, slice_bwd={mon_57b.slice_bwd_calls}"
        )

    # R5-7(C): `K=4, N=w_loc=16, d=192, b_coarse=16, fo=True` (tiled `(blk, k, c)` geo cov shards <= 4 MiB!)
    q57c = torch.randn((1, 16, 4, 192), dtype=torch.float64, requires_grad=True)
    k57c = torch.randn((1, 16, 4, 192), dtype=torch.float64, requires_grad=True)
    v57c = torch.randn((1, 16, 4, 192), dtype=torch.float64, requires_grad=True)
    d57c = torch.zeros((1, 16), dtype=torch.int64)
    e57c = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    mon_57c = _AllocAndSliceDispatch()
    with mon_57c:
        y57c, aux57c = retrieve_paged_train_geometric_simplex(
            q57c, k57c, v57c, 0.1, 1.0, d57c, e57c, w_loc=16, b_coarse=16, k_open=0, use_first_order=True, return_cert=True,
        )
        y57c.sum().backward()
    assert mon_57c.max_alloc_bytes <= 16 * 1024 * 1024 and mon_57c.slice_bwd_calls == 0, (
        f"R5-7(C): max={mon_57c.max_alloc_bytes / (1024 * 1024):.2f} MiB, slice_bwd={mon_57c.slice_bwd_calls}"
    )
    # Also verify tiled geo cov matches exact gradients & zero-slack cert on `n_blk=2` (`N=32`)!
    q57c2 = torch.randn((1, 2, 4, 192), dtype=torch.float64, requires_grad=True)
    k57c2 = torch.randn((1, 32, 4, 192), dtype=torch.float64, requires_grad=True)
    v57c2 = torch.randn((1, 32, 4, 192), dtype=torch.float64, requires_grad=True)
    d57c2 = torch.zeros((1, 32), dtype=torch.int64)
    e57c2 = torch.arange(32, dtype=torch.int64).unsqueeze(0)
    qd57c2 = torch.zeros((1, 2), dtype=torch.int64)
    qe57c2 = torch.tensor([[30, 31]], dtype=torch.int64)
    y57c2_ref = retrieve_dense_reference(q57c2.detach(), k57c2.detach(), v57c2.detach(), 0.1, 1.0, d57c2, e57c2, q_doc=qd57c2, q_ev=qe57c2, q_rail_pos=qe57c2)
    mon_57c2 = _AllocAndSliceDispatch()
    with mon_57c2:
        y57c2, aux57c2 = retrieve_paged_train_geometric_simplex(
            q57c2, k57c2, v57c2, 0.1, 1.0, d57c2, e57c2, q_doc=qd57c2, q_ev=qe57c2, q_rail_pos=qe57c2,
            w_loc=16, b_coarse=16, k_open=0, use_first_order=True, return_cert=True,
        )
        y57c2.sum().backward()
    assert mon_57c2.max_alloc_bytes <= 16 * 1024 * 1024 and mon_57c2.slice_bwd_calls == 0
    _assert_cert_zero_slack(y57c2.detach(), y57c2_ref, aux57c2["cert_l2"], "R5-7(C)-nblk2-tiled")
    assert torch.isfinite(q57c2.grad).all() and torch.isfinite(k57c2.grad).all() and torch.isfinite(v57c2.grad).all()

    # R5-7(D): `N=w_loc=1152, d=64, b_coarse=2, low_rank=32, fo=True` (chunked `p_t` residual <= 4 MiB!)
    q57d = torch.randn((1, 2, 1, 64), dtype=torch.float64, requires_grad=True)
    k57d = torch.randn((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
    v57d = torch.randn((1, 1152, 1, 64), dtype=torch.float64, requires_grad=True)
    d57d = torch.zeros((1, 1152), dtype=torch.int64)
    e57d = torch.arange(1152, dtype=torch.int64).unsqueeze(0)
    qd57d = torch.zeros((1, 2), dtype=torch.int64)
    qe57d = torch.tensor([[1150, 1151]], dtype=torch.int64)
    mon_57d = _AllocAndSliceDispatch()
    with mon_57d:
        y57d, aux57d = retrieve_paged_train_geometric_simplex(
            q57d, k57d, v57d, 0.1, 1.0, d57d, e57d, q_doc=qd57d, q_ev=qe57d, q_rail_pos=qe57d,
            w_loc=1152, b_coarse=2, k_open=0, use_first_order=True, low_rank=32, return_cert=True,
        )
        y57d.sum().backward()
    assert mon_57d.max_alloc_bytes <= 16 * 1024 * 1024 and mon_57d.slice_bwd_calls == 0, (
        f"R5-7(D): max={mon_57d.max_alloc_bytes / (1024 * 1024):.2f} MiB, slice_bwd={mon_57d.slice_bwd_calls}"
    )

    # R5-8(B): Padded FO build UB >= 65,536 on `N=2, d=64, page_size=w_loc=16, b_coarse=1, k_open=0, fo=True`!
    for m_58 in ("paged_1level", "tree", "geometric_simplex"):
        est_58b = estimate_subquad_semantic_macs(2, 0, 1, 64, m_58, page_size=16, k_open=0, b_coarse=1, b_fine=1, use_first_order=True)
        assert est_58b["modeled_reference_upper_bound_macs"] >= 65_536, f"R5-8(B) {m_58}: UB={est_58b['modeled_reference_upper_bound_macs']} < 65536"

    # R5-8(C): Row-major doc boundary across 2D Morton fine tiles (`n_fine=1024, N=64, tile_size=8`) -> UB >= executed_exact_macs_padded!
    q58c = torch.ones((1, 64, 1, 2), dtype=torch.float64)
    k58c = torch.ones((1, 1088, 1, 2), dtype=torch.float64)
    v58c = torch.ones((1, 1088, 1, 2), dtype=torch.float64)
    d58c = torch.tensor([[0] * 32 + [1] * 1056], dtype=torch.int64)
    e58c = torch.zeros((1, 1088), dtype=torch.int64)
    for m_58, eng_fn, kw in (
        ("paged_1level", retrieve_paged_train_1level, dict(n_fine=1024, page_size=8, tile_size=8, k_open=0, return_cert=True)),
        ("tree", retrieve_paged_train_tree, dict(n_fine=1024, page_size=8, tile_size=8, branch_factor=4, k_beam=0, k_open=0, return_cert=True)),
        ("geometric_simplex", retrieve_paged_train_geometric_simplex, dict(n_fine=1024, w_loc=8, b_coarse=2, tile_size=8, fine_branch_factor=4, fine_k_beam=0, fine_k_open=0, k_open=0, return_cert=True)),
    ):
        _, aux_58c = eng_fn(q58c, k58c, v58c, 1.0, 1.0, d58c, e58c, **kw)
        est_58c = estimate_subquad_semantic_macs(64, 1024, 1, 2, m_58, page_size=8, tile_size=8, k_open=0, branch_factor=4, k_beam=0, b_coarse=2, b_fine=1)
        assert est_58c["modeled_reference_upper_bound_macs"] >= aux_58c["executed_ops"]["executed_exact_macs_padded"], (
            f"R5-8(C) {m_58}: UB={est_58c['modeled_reference_upper_bound_macs']} < padded={aux_58c['executed_ops']['executed_exact_macs_padded']}"
        )

    # Adv C: Dynamic `qk_passes_bwd_recompute` (1 for V-only trainable, 0 under no_grad, 2 when Q/K/tau trainable) + scope tag!
    q_ac = torch.ones((1, 4, 1, 2), dtype=torch.float64)
    k_ac = torch.ones((1, 4, 1, 2), dtype=torch.float64)
    v_ac = torch.ones((1, 4, 1, 2), dtype=torch.float64, requires_grad=True)
    d_ac = torch.zeros((1, 4), dtype=torch.int64)
    e_ac = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, return_cert=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, return_cert=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, return_cert=True)),
    ):
        _, aux_vonly = eng_fn(q_ac, k_ac, v_ac, 1.0, 1.0, d_ac, e_ac, **kw)
        assert aux_vonly["executed_ops"]["qk_passes_bwd_recompute"] == 1, f"Adv C {eng_nm} v-only got {aux_vonly['executed_ops']['qk_passes_bwd_recompute']}"
        assert aux_vonly["executed_ops"]["qk_passes_scope"] == "exact_record_evaluator"
        with torch.no_grad():
            _, aux_ng = eng_fn(q_ac, k_ac, v_ac, 1.0, 1.0, d_ac, e_ac, **kw)
        assert aux_ng["executed_ops"]["qk_passes_bwd_recompute"] == 0, f"Adv C {eng_nm} no_grad got {aux_ng['executed_ops']['qk_passes_bwd_recompute']}"

    # Adv D: Unified fine vs rail schedule_violation_queries across ALL 3 engines!
    q_ad = torch.ones((1, 4, 1, 2), dtype=torch.float64)
    k_ad = torch.ones((1, 20, 1, 2), dtype=torch.float64)
    v_ad = torch.ones((1, 20, 1, 2), dtype=torch.float64)
    d_ad = torch.zeros((1, 20), dtype=torch.int64)
    e_ad = torch.tensor([[0, 1] * 8 + [0, 1, 2, 3]], dtype=torch.int64)  # fine violates, rail clean!
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(n_fine=16, page_size=2, tile_size=2, k_open=0, return_cert=True)),
        ("tree", retrieve_paged_train_tree, dict(n_fine=16, page_size=2, tile_size=2, branch_factor=2, k_beam=0, k_open=0, return_cert=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(n_fine=16, w_loc=2, b_coarse=1, tile_size=2, k_open=0, return_cert=True)),
    ):
        _, aux_ad = eng_fn(q_ad, k_ad, v_ad, 1.0, 1.0, d_ad, e_ad, **kw)
        eo = aux_ad["executed_ops"]
        assert eo["fine_schedule_violation_queries"] == 4 and eo["rail_schedule_violation_queries"] == 0 and eo["schedule_violation_queries"] == 4, (
            f"Adv D {eng_nm} mismatch: {eo}"
        )

    # Adv E: `_safe_l2_norm([2**27 * m, m], upper=True) > 2**27 * m`!
    x_ae = torch.tensor([float(1 << 27) * m_sub, m_sub], dtype=torch.float64)
    assert float(_safe_l2_norm(x_ae, dim=-1, keepdim=False, upper=True).item()) > float(1 << 27) * m_sub, "Adv E unbalanced subnormal norm failed!"

    report["reg_R5_1_to_8_Adv"] = "PASS"

    # ===== 16f. Permanent Astra Round 6 Regressions (R6-1..R6-7 + Adv B!) =====
    # R6-1: Joint zero-cov differential (`C == 0`, `r_k + r_v <= r_eff`) preserves exact BOTH `dk` & `dv` with 0 SVDs!
    k61_base = torch.tensor([[[-1., 0., 0.]], [[1., 0., 0.]], [[-1., 0., 0.]], [[1., 0., 0.]]], dtype=torch.float64).unsqueeze(0)
    v61_base = torch.tensor([[[-1., 0., 0.]], [[-1., 0., 0.]], [[1., 0., 0.]], [[1., 0., 0.]]], dtype=torch.float64).unsqueeze(0)
    q61_k = torch.tensor([[[[0., 1., 0.]]]], dtype=torch.float64)
    q61_v = torch.tensor([[[[1., 0., 0.]]]], dtype=torch.float64)
    d61 = torch.zeros((1, 4), dtype=torch.int64)
    e61 = torch.zeros((1, 4), dtype=torch.int64)
    qd61 = torch.zeros((1, 1), dtype=torch.int64)
    qe61 = torch.zeros((1, 1), dtype=torch.int64)
    exp_dk61 = torch.tensor([-0.2, -0.2, 0.2, 0.2], dtype=torch.float64)
    for tag_61, eng_fn, kw in (
        ("1level_p4", retrieve_paged_train_1level, dict(page_size=4, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
        ("tree_p4", retrieve_paged_train_tree, dict(page_size=4, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
        ("tree_p2", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
        ("tree_p1", retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
        ("geo_fine_t2", retrieve_paged_train_geometric_simplex, dict(n_fine=4, tile_size=2, w_loc=2, b_coarse=1, fine_branch_factor=2, fine_k_beam=0, fine_k_open=0, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
        ("geo_fine_t1", retrieve_paged_train_geometric_simplex, dict(n_fine=4, tile_size=1, w_loc=2, b_coarse=1, fine_branch_factor=2, fine_k_beam=0, fine_k_open=0, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
    ):
        k_t = k61_base.clone().requires_grad_(True)
        v_t = v61_base.clone().requires_grad_(True)
        y_t, aux_t = eng_fn(q61_k, k_t, v_t, 1.0, 1.0, d61, e61, q_doc=qd61, q_ev=qe61, **kw)
        y_t[0, 0, 0, 0].backward()
        assert torch.allclose(k_t.grad[0, :, 0, 1], exp_dk61, atol=1e-12, rtol=1e-12), f"R6-1 {tag_61} dk[:,1]={k_t.grad[0, :, 0, 1].tolist()}"
        assert aux_t["executed_ops"]["svd_calls"] == 0, f"R6-1 {tag_61} ran {aux_t['executed_ops']['svd_calls']} SVDs!"
        # Also verify `dv` along `q=[1,0,0]` matches exact dense derivative!
        k_t2 = k61_base.clone().requires_grad_(True)
        v_t2 = v61_base.clone().requires_grad_(True)
        y_t2, _ = eng_fn(q61_v, k_t2, v_t2, 1.0, 1.0, d61, e61, q_doc=qd61, q_ev=qe61, **kw)
        y_t2[0, 0, 0, 0].backward()
        exp_dv61 = torch.tensor([0.0, 0.4, 0.0, 0.4], dtype=torch.float64)
        assert torch.allclose(v_t2.grad[0, :, 0, 0], exp_dv61, atol=1e-12, rtol=1e-12), f"R6-1 {tag_61} dv[:,0]={v_t2.grad[0, :, 0, 0].tolist()}"

    # R6-1 non-axis-aligned rank-1 `k=[[-1,-3,0],[1,3,0],...]` + non-axis-aligned `(2,1)` & `(1,2)` (`r_eff=3`), 0 SVDs!
    k61_na = torch.tensor([[[-1., -3., 0.]], [[1., 3., 0.]], [[-1., -3., 0.]], [[1., 3., 0.]]], dtype=torch.float64).unsqueeze(0)
    v61_na = torch.tensor([[[-2., 1., 0.]], [[-2., 1., 0.]], [[2., -1., 0.]], [[2., -1., 0.]]], dtype=torch.float64).unsqueeze(0)
    q61_na = torch.tensor([[[[0.3, -0.7, 0.5]]]], dtype=torch.float64)
    w61_na = torch.tensor([[[[0.4, -0.6, 0.9]]]], dtype=torch.float64)
    k_ref_na = k61_na.clone().requires_grad_(True)
    v_ref_na = v61_na.clone().requires_grad_(True)
    (retrieve_paged_train_1level(q61_na, k_ref_na, v_ref_na, 0.7, 1.0, d61, e61, q_doc=qd61, q_ev=qe61,
                                 page_size=4, k_open=0, use_first_order=True, low_rank=None, causal_rail_mode="permits") * w61_na).sum().backward()
    for tag_na, eng_fn, kw in (
        ("1level_na", retrieve_paged_train_1level, dict(page_size=4, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
        ("tree_p2_na", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
        ("geo_fine_na", retrieve_paged_train_geometric_simplex, dict(n_fine=4, tile_size=2, w_loc=2, b_coarse=1, fine_branch_factor=2, fine_k_beam=0, fine_k_open=0, k_open=0, use_first_order=True, low_rank=2, causal_rail_mode="permits", return_cert=True)),
    ):
        kt = k61_na.clone().requires_grad_(True)
        vt = v61_na.clone().requires_grad_(True)
        yt, aux = eng_fn(q61_na, kt, vt, 0.7, 1.0, d61, e61, q_doc=qd61, q_ev=qe61, **kw)
        (yt * w61_na).sum().backward()
        assert float((kt.grad - k_ref_na.grad).abs().max().item()) < 1e-12, f"R6-1 {tag_na} dk mismatch!"
        assert float((vt.grad - v_ref_na.grad).abs().max().item()) < 1e-12, f"R6-1 {tag_na} dv mismatch!"
        assert aux["executed_ops"]["svd_calls"] == 0, f"R6-1 {tag_na} ran {aux['executed_ops']['svd_calls']} SVDs!"
    # Non-axis-aligned rotated `(2,1)` & `(1,2)` with `r_eff=3` (`N=8, d=4`)
    rot61 = _deterministic_orth_matrix(4, 6107, torch.device("cpu"), torch.float64)
    k61_21 = torch.matmul(torch.tensor([
        [-1., -1., 0., 0.], [1., -1., 0., 0.], [-1., 1., 0., 0.], [1., 1., 0., 0.],
        [-1., -1., 0., 0.], [1., -1., 0., 0.], [-1., 1., 0., 0.], [1., 1., 0., 0.],
    ], dtype=torch.float64), rot61).view(1, 8, 1, 4)
    v61_21 = torch.matmul(torch.tensor([
        [-1., 0., 0., 0.], [-1., 0., 0., 0.], [-1., 0., 0., 0.], [-1., 0., 0., 0.],
        [ 1., 0., 0., 0.], [ 1., 0., 0., 0.], [ 1., 0., 0., 0.], [ 1., 0., 0., 0.],
    ], dtype=torch.float64), rot61).view(1, 8, 1, 4)
    q61_4 = torch.tensor([[[[0.3, -0.7, 0.5, 0.2]]]], dtype=torch.float64)
    w61_4 = torch.tensor([[[[0.4, -0.6, 0.9, -0.3]]]], dtype=torch.float64)
    d61_8 = torch.zeros((1, 8), dtype=torch.int64)
    e61_8 = torch.zeros((1, 8), dtype=torch.int64)
    for tag_m, km_in, vm_in in (("2_1", k61_21, v61_21), ("1_2", v61_21, k61_21)):
        kr = km_in.clone().requires_grad_(True)
        vr = vm_in.clone().requires_grad_(True)
        (retrieve_paged_train_1level(q61_4, kr, vr, 0.7, 1.0, d61_8, e61_8, q_doc=qd61, q_ev=qe61,
                                     page_size=8, k_open=0, use_first_order=True, low_rank=None, causal_rail_mode="permits") * w61_4).sum().backward()
        kt = km_in.clone().requires_grad_(True)
        vt = vm_in.clone().requires_grad_(True)
        yt, aux = retrieve_paged_train_tree(q61_4, kt, vt, 0.7, 1.0, d61_8, e61_8, q_doc=qd61, q_ev=qe61,
                                            page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=3, causal_rail_mode="permits", return_cert=True)
        (yt * w61_4).sum().backward()
        assert float((kt.grad - kr.grad).abs().max().item()) < 1e-12, f"R6-1 rotated {tag_m} dk mismatch!"
        assert float((vt.grad - vr.grad).abs().max().item()) < 1e-12, f"R6-1 rotated {tag_m} dv mismatch!"
        assert aux["executed_ops"]["svd_calls"] == 0, f"R6-1 rotated {tag_m} ran {aux['executed_ops']['svd_calls']} SVDs!"

    # R6-2: Cancellation-free normalization on `Z = 1 + 1e-18` across dense + ALL 3 engines (opened & summarized, ZO & FO)!
    exp_dq_62a = float((1 << 30) * (1 << 30)) * math.exp(-40.0) / ((1.0 + math.exp(-40.0)) ** 2)
    exp_dq_62b = 1e18 * 1e-17 * math.exp(-1.0) / ((1.0 + 1e-17 * math.exp(-1.0)) ** 2)
    d62 = torch.zeros((1, 1), dtype=torch.int64)
    e62 = torch.zeros((1, 1), dtype=torch.int64)
    for case_nm, qv, kv, vv, tv, uv, exp_g in (
        ("exp40", 40.0 / float(1 << 30), float(1 << 30), float(1 << 30), 1.0, 1.0, exp_dq_62a),
        ("v1e18_u1e-17", 1.0, 1.0, 1e18, 1.0, 1e-17, exp_dq_62b),
    ):
        for eng_nm, eng_fn, kw in (
            ("dense", retrieve_dense_reference, dict(causal_rail_mode="permits")),
            ("1level_open", retrieve_paged_train_1level, dict(page_size=1, k_open=1, causal_rail_mode="permits")),
            ("1level_sum_zo", retrieve_paged_train_1level, dict(page_size=1, k_open=0, causal_rail_mode="permits")),
            ("1level_sum_fo", retrieve_paged_train_1level, dict(page_size=1, k_open=0, use_first_order=True, causal_rail_mode="permits")),
            ("tree_sum_zo", retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0, causal_rail_mode="permits")),
            ("tree_sum_fo", retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, causal_rail_mode="permits")),
            ("geo_sum_zo", retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0, causal_rail_mode="permits")),
            ("geo_sum_fo", retrieve_paged_train_geometric_simplex, dict(w_loc=1, b_coarse=1, k_open=0, use_first_order=True, causal_rail_mode="permits")),
        ):
            q_t = torch.tensor([[[[qv]]]], dtype=torch.float64, requires_grad=True)
            k_t = torch.tensor([[[[kv]]]], dtype=torch.float64, requires_grad=True)
            v_t = torch.tensor([[[[vv]]]], dtype=torch.float64, requires_grad=True)
            t_t = torch.tensor([tv], dtype=torch.float64, requires_grad=True)
            y_t = eng_fn(q_t, k_t, v_t, t_t, uv, d62, e62, q_doc=d62, q_ev=e62, **kw)
            y_t.sum().backward()
            got_dq = float(q_t.grad.item())
            assert abs(got_dq - exp_g) <= 1e-11 * max(1.0, abs(exp_g)), f"R6-2 {case_nm} {eng_nm}: dq={got_dq} vs exp={exp_g}"
            if case_nm == "v1e18_u1e-17":
                assert abs(float(k_t.grad.item()) - exp_g) <= 1e-11 * exp_g
                assert abs(float(t_t.grad.item()) - exp_g) <= 1e-11 * exp_g
    # R6-2 multi-record tied constant `v=[1e18, 1e18], u=1e-17` (universal detached shift + centered cov!)
    d62_2 = torch.zeros((1, 2), dtype=torch.int64)
    e62_2 = torch.zeros((1, 2), dtype=torch.int64)
    exp_dk62_w2 = 1e18 * 1e-17 * math.exp(-1.0) / ((2.0 + 1e-17 * math.exp(-1.0)) ** 2)
    for eng_nm, eng_fn, kw in (
        ("dense", retrieve_dense_reference, dict(causal_rail_mode="permits")),
        ("1level_open", retrieve_paged_train_1level, dict(page_size=2, k_open=1, causal_rail_mode="permits")),
        ("1level_fo", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True, causal_rail_mode="permits")),
        ("tree_fo", retrieve_paged_train_tree, dict(page_size=1, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, causal_rail_mode="permits")),
        ("geo_fo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True, causal_rail_mode="permits")),
    ):
        q_t = torch.tensor([[[[1.0]]]], dtype=torch.float64, requires_grad=True)
        k_t = torch.tensor([[[[1.0]], [[1.0]]]], dtype=torch.float64, requires_grad=True)
        v_t = torch.tensor([[[[1e18]], [[1e18]]]], dtype=torch.float64, requires_grad=True)
        eng_fn(q_t, k_t, v_t, 1.0, 1e-17, d62_2, e62_2, q_doc=d62, q_ev=e62, **kw).sum().backward()
        for ii in (0, 1):
            assert abs(float(k_t.grad[0, ii, 0, 0].item()) - exp_dk62_w2) <= 1e-11 * exp_dk62_w2, f"R6-2 W=2 {eng_nm}[{ii}]"

    # R6-3: In-place graph disconnection `v.detach_().requires_grad_()` / `k.detach_().requires_grad_()` rejected!
    q63 = torch.randn((1, 4, 1, 4), dtype=torch.float64)
    k63_0 = torch.randn((1, 4, 1, 4), dtype=torch.float64, requires_grad=True)
    v63_0 = torch.randn((1, 4, 1, 4), dtype=torch.float64, requires_grad=True)
    d63 = torch.zeros((1, 4), dtype=torch.int64)
    e63 = torch.arange(4, dtype=torch.int64).unsqueeze(0)
    for which in ("v", "k"):
        k63 = k63_0 * 1.0
        v63 = v63_0 * 1.0
        pg63 = build_causal_pages_diff(k63, v63, d63, e63, page_size=2)
        tr63 = build_causal_tree_diff(k63, v63, d63, e63, page_size=2, branch_factor=2)
        if which == "v":
            v63.detach_().requires_grad_(True)
        else:
            k63.detach_().requires_grad_(True)
        for eng_nm, fn_call in (
            ("1level", lambda: retrieve_paged_train_1level(q63, k63, v63, 1.0, 1.0, d63, e63, page_size=2, pages=pg63)),
            ("tree", lambda: retrieve_paged_train_tree(q63, k63, v63, 1.0, 1.0, d63, e63, page_size=2, branch_factor=2, tree=tr63)),
        ):
            raised_63 = False
            try:
                fn_call()
            except ValueError:
                raised_63 = True
            assert raised_63, f"R6-3 {eng_nm} failed to reject in-place {which}.detach_().requires_grad_()!"

    # R6-4: Zero per-chunk shard repacking & O(N) shard accesses across N = 512, 1024, 2048!
    orig_sv_getitem = _ContiguousShardView.__getitem__
    sv_hits = [0]
    def _counted_sv_getitem(self, idx):
        sv_hits[0] += 1
        return orig_sv_getitem(self, idx)
    _ContiguousShardView.__getitem__ = _counted_sv_getitem  # type: ignore[assignment]
    try:
        for eng_nm, eng_fn, kw in (
            ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=4, b_coarse=1, k_open=0, use_first_order=True, q_chunk_size=16)),
            ("tree", retrieve_paged_train_tree, dict(page_size=4, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, q_chunk_size=16)),
        ):
            counts_64: list[int] = []
            for n64 in (512, 1024, 2048):
                q64 = torch.randn((1, n64, 1, 64), dtype=torch.float64, requires_grad=True)
                k64 = torch.randn((1, n64, 1, 64), dtype=torch.float64, requires_grad=True)
                v64 = torch.randn((1, n64, 1, 64), dtype=torch.float64, requires_grad=True)
                d64 = torch.zeros((1, n64), dtype=torch.int64)
                e64 = torch.arange(n64, dtype=torch.int64).unsqueeze(0)
                sv_hits[0] = 0
                y64 = eng_fn(q64, k64, v64, 0.1, 1.0, d64, e64, **kw)
                y64.sum().backward()
                counts_64.append(sv_hits[0])
            ratio_64 = counts_64[2] / max(1, counts_64[1])
            assert ratio_64 < 2.6, f"R6-4 {eng_nm} shard accesses grew super-linearly: {counts_64} (ratio={ratio_64:.2f})"
    finally:
        _ContiguousShardView.__getitem__ = orig_sv_getitem  # type: ignore[assignment]

    # R6-5: ALL 3 Astra memory repros strictly <= 16 MiB fwd+bwd & 0 `slice_backward`!
    # R6-5(A): `B=16, K=4, Q=1, N=2, d=192, page_size=w_loc=2, b_coarse=1, fo=True` across ALL 3 engines!
    q65a_0 = torch.randn((16, 1, 4, 192), dtype=torch.float64)
    k65a_0 = torch.randn((16, 2, 4, 192), dtype=torch.float64)
    v65a_0 = torch.randn((16, 2, 4, 192), dtype=torch.float64)
    d65a = torch.zeros((16, 2), dtype=torch.int64)
    e65a = torch.arange(2, dtype=torch.int64).unsqueeze(0).expand(16, 2)
    qd65a = torch.zeros((16, 1), dtype=torch.int64)
    qe65a = torch.ones((16, 1), dtype=torch.int64)
    for eng_nm, eng_fn, kw in (
        ("1level", retrieve_paged_train_1level, dict(page_size=2, k_open=0, use_first_order=True, causal_rail_mode="permits", return_cert=True)),
        ("tree", retrieve_paged_train_tree, dict(page_size=2, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, causal_rail_mode="permits", return_cert=True)),
        ("geo", retrieve_paged_train_geometric_simplex, dict(w_loc=2, b_coarse=1, k_open=0, use_first_order=True, causal_rail_mode="permits", return_cert=True)),
    ):
        qt = q65a_0.clone().requires_grad_(True)
        kt = k65a_0.clone().requires_grad_(True)
        vt = v65a_0.clone().requires_grad_(True)
        mon_65a = _AllocAndSliceDispatch()
        with mon_65a:
            y65a, aux65a = eng_fn(qt, kt, vt, 0.05, 1.0, d65a, e65a, q_doc=qd65a, q_ev=qe65a, **kw)
            y65a.sum().backward()
        assert mon_65a.max_alloc_bytes <= 16 * 1024 * 1024 and mon_65a.slice_bwd_calls == 0, (
            f"R6-5(A) {eng_nm}: max={mon_65a.max_alloc_bytes / (1024 * 1024):.2f} MiB, slice_bwd={mon_65a.slice_bwd_calls}"
        )
        assert torch.isfinite(qt.grad).all() and torch.isfinite(kt.grad).all() and torch.isfinite(vt.grad).all()

    # R6-5(B): `B=K=Q=1, N=1024, d=64, page_size=1, bf=8, low_rank=32, fo=True` (tree merge shard sizing!)
    q65b = torch.randn((1, 1, 1, 64), dtype=torch.float64, requires_grad=True)
    k65b = torch.randn((1, 1024, 1, 64), dtype=torch.float64, requires_grad=True)
    v65b = torch.randn((1, 1024, 1, 64), dtype=torch.float64, requires_grad=True)
    d65b = torch.zeros((1, 1024), dtype=torch.int64)
    e65b = torch.arange(1024, dtype=torch.int64).unsqueeze(0)
    mon_65b = _AllocAndSliceDispatch()
    with mon_65b:
        y65b = retrieve_paged_train_tree(
            q65b, k65b, v65b, 0.1, 1.0, d65b, e65b,
            q_doc=torch.zeros((1, 1), dtype=torch.int64), q_ev=torch.tensor([[1023]], dtype=torch.int64),
            q_rail_pos=torch.tensor([[1023]], dtype=torch.int64),
            page_size=1, branch_factor=8, k_beam=0, k_open=0, use_first_order=True, low_rank=32,
        )
        y65b.sum().backward()
    assert mon_65b.max_alloc_bytes <= 16 * 1024 * 1024 and mon_65b.slice_bwd_calls == 0, (
        f"R6-5(B): max={mon_65b.max_alloc_bytes / (1024 * 1024):.2f} MiB, slice_bwd={mon_65b.slice_bwd_calls}"
    )

    # R6-5(C): `B=K=Q=1, N=w_loc=16, d=192, b_coarse=64, fo=True` (implicit Householder bases -> 0 [64, 192, 192] alloc!)
    q65c = torch.randn((1, 1, 1, 192), dtype=torch.float64, requires_grad=True)
    k65c = torch.randn((1, 16, 1, 192), dtype=torch.float64, requires_grad=True)
    v65c = torch.randn((1, 16, 1, 192), dtype=torch.float64, requires_grad=True)
    d65c = torch.zeros((1, 16), dtype=torch.int64)
    e65c = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    mon_65c = _AllocAndSliceDispatch()
    with mon_65c:
        y65c = retrieve_paged_train_geometric_simplex(
            q65c, k65c, v65c, 0.05, 1.0, d65c, e65c,
            q_doc=torch.zeros((1, 1), dtype=torch.int64), q_ev=torch.tensor([[15]], dtype=torch.int64),
            q_rail_pos=torch.tensor([[15]], dtype=torch.int64),
            w_loc=16, b_coarse=64, k_open=0, use_first_order=True,
        )
        y65c.sum().backward()
    assert mon_65c.max_alloc_bytes <= 16 * 1024 * 1024 and mon_65c.slice_bwd_calls == 0, (
        f"R6-5(C): max={mon_65c.max_alloc_bytes / (1024 * 1024):.2f} MiB, slice_bwd={mon_65c.slice_bwd_calls}"
    )

    # R6-6: Actual `aten.mm`/`aten.bmm`/`aten.addmm` forward MACs <= `modeled_reference_upper_bound_macs` on ALL 3 configs!
    class _MMMacDispatch(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.macs = 0
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            fn = str(func)
            if "aten.mm." in fn:
                a, bm = args[0], args[1]
                self.macs += int(a.size(0)) * int(a.size(1)) * int(bm.size(1))
            elif "aten.bmm." in fn:
                a, bm = args[0], args[1]
                self.macs += int(a.size(0)) * int(a.size(1)) * int(a.size(2)) * int(bm.size(2))
            elif "aten.addmm." in fn:
                a, bm = args[1], args[2]
                self.macs += int(a.size(0)) * int(a.size(1)) * int(bm.size(1))
            return out

    for tag_66, n66, eng_fn, m_mode, run_kw, est_kw in (
        ("66A_1level", 3, retrieve_paged_train_1level, "paged_1level",
         dict(page_size=3, k_open=0, use_first_order=True, low_rank=1),
         dict(page_size=3, k_open=0, use_first_order=True, low_rank=1)),
        ("66A_tree", 3, retrieve_paged_train_tree, "tree",
         dict(page_size=3, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=1),
         dict(page_size=3, branch_factor=2, k_beam=0, k_open=0, use_first_order=True, low_rank=1)),
        ("66B_geo_2lvl", 2, retrieve_paged_train_geometric_simplex, "geometric_simplex",
         dict(w_loc=16, b_coarse=1, b_fine=2, k_open=0, use_first_order=True),
         dict(page_size=16, b_coarse=1, b_fine=2, k_open=0, use_first_order=True)),
        ("66C_geo_1lvl", 2, retrieve_paged_train_geometric_simplex, "geometric_simplex",
         dict(w_loc=16, b_coarse=1, b_fine=1, k_open=0, use_first_order=True),
         dict(page_size=16, b_coarse=1, b_fine=1, k_open=0, use_first_order=True)),
        ("66C_geo_1lvl_supplied", 2, retrieve_paged_train_geometric_simplex, "geometric_simplex",
         dict(w_loc=16, b_coarse=1, b_fine=1, k_open=0, use_first_order=True, cones=build_geometric_cone_anchors(64, b_coarse=1, b_fine=1)),
         dict(page_size=16, b_coarse=1, b_fine=1, k_open=0, use_first_order=True)),
        ("66C_geo_2lvl_supplied", 2, retrieve_paged_train_geometric_simplex, "geometric_simplex",
         dict(w_loc=16, b_coarse=1, b_fine=2, k_open=0, use_first_order=True, cones=build_geometric_cone_anchors(64, b_coarse=1, b_fine=2)),
         dict(page_size=16, b_coarse=1, b_fine=2, k_open=0, use_first_order=True)),
    ):
        q66 = torch.randn((1, n66, 1, 64), dtype=torch.float64)
        k66 = torch.randn((1, n66, 1, 64), dtype=torch.float64)
        v66 = torch.randn((1, n66, 1, 64), dtype=torch.float64)
        d66 = torch.zeros((1, n66), dtype=torch.int64)
        e66 = torch.arange(n66, dtype=torch.int64).unsqueeze(0)
        mc66 = _MMMacDispatch()
        with torch.no_grad(), mc66:
            eng_fn(q66, k66, v66, 0.1, 1.0, d66, e66, **run_kw)
        est66 = estimate_subquad_semantic_macs(n66, 0, 1, 64, m_mode, **est_kw)
        assert est66["modeled_reference_upper_bound_macs"] >= mc66.macs, (
            f"R6-6 {tag_66}: UB={est66['modeled_reference_upper_bound_macs']} < observed mm/bmm={mc66.macs}"
        )

    # R6-7: Morton + `(doc_id, event_id)` radix sort eliminates O(N^{3/2}) row-major fine boundary blowup (S=16, 32, 64)!
    for eng_nm, m_mode, eng_fn, kw_fn in (
        ("1level", "paged_1level", retrieve_paged_train_1level, lambda: dict(page_size=8, tile_size=8, k_open=0, return_cert=True)),
        ("tree", "tree", retrieve_paged_train_tree, lambda: dict(page_size=8, tile_size=8, branch_factor=4, k_beam=0, k_open=0, return_cert=True)),
        ("geo", "geometric_simplex", retrieve_paged_train_geometric_simplex, lambda: dict(w_loc=8, tile_size=8, b_coarse=2, fine_branch_factor=4, fine_k_beam=0, fine_k_open=0, k_open=0, return_cert=True)),
    ):
        pad_macs_s: list[int] = []
        for s_dim in (16, 32, 64):
            nf67 = s_dim * s_dim
            nr67 = s_dim * s_dim
            q67 = torch.ones((1, nr67, 1, 2), dtype=torch.float64)
            k67 = torch.ones((1, nf67 + nr67, 1, 2), dtype=torch.float64)
            v67 = torch.ones((1, nf67 + nr67, 1, 2), dtype=torch.float64)
            d67 = torch.tensor([[0] * s_dim + [1] * (nf67 + nr67 - s_dim)], dtype=torch.int64)
            e67 = torch.zeros((1, nf67 + nr67), dtype=torch.int64)
            with torch.no_grad():
                _, aux67 = eng_fn(q67, k67, v67, 1.0, 1.0, d67, e67, n_fine=nf67, **kw_fn())
            eo67 = aux67["executed_ops"]
            assert eo67["fallback_queries"] == 0 and eo67["schedule_violation_queries"] == 0, (
                f"R6-7 {eng_nm} S={s_dim}: fb={eo67['fallback_queries']}, sv={eo67['schedule_violation_queries']}"
            )
            est67 = estimate_subquad_semantic_macs(
                nr67, nf67, 1, 2, m_mode, page_size=8, tile_size=8, k_open=0, branch_factor=4, k_beam=0, b_coarse=2, b_fine=1,
            )
            assert est67["modeled_reference_upper_bound_macs"] >= eo67["executed_exact_macs_padded"], (
                f"R6-7 {eng_nm} S={s_dim}: UB={est67['modeled_reference_upper_bound_macs']} < pad={eo67['executed_exact_macs_padded']}"
            )
            pad_macs_s.append(int(eo67["executed_exact_macs_padded"]))
        # N quadruples from S=32 (1024) to S=64 (4096): O(N) fine boundary => ratio <= 4.5 (vs ~8.0 for O(N^{3/2})!)
        ratio_67 = pad_macs_s[2] / max(1, pad_macs_s[1])
        assert ratio_67 <= 4.5, f"R6-7 {eng_nm} padded MACs grew super-linearly across S=16,32,64: {pad_macs_s} (ratio={ratio_67:.2f})"

    # Adv B: Literal 0 `slice_backward` on `_exact_tree_merge_low_rank_factors`!
    for n_ab, bf_ab, lr_ab in ((128, 2, 1), (4, 4, 3)):
        q_ab = torch.randn((1, n_ab, 1, 8), dtype=torch.float64, requires_grad=True)
        k_ab = torch.randn((1, n_ab, 1, 8), dtype=torch.float64, requires_grad=True)
        v_ab = torch.randn((1, n_ab, 1, 8), dtype=torch.float64, requires_grad=True)
        d_ab = torch.zeros((1, n_ab), dtype=torch.int64)
        e_ab = torch.arange(n_ab, dtype=torch.int64).unsqueeze(0)
        mon_ab = _AllocAndSliceDispatch()
        with mon_ab:
            y_ab = retrieve_paged_train_tree(
                q_ab, k_ab, v_ab, 0.2, 1.0, d_ab, e_ab,
                page_size=1, branch_factor=bf_ab, k_beam=0, k_open=0, use_first_order=True, low_rank=lr_ab,
            )
            y_ab.sum().backward()
        assert mon_ab.slice_bwd_calls == 0, f"Adv B (N={n_ab}, bf={bf_ab}, lr={lr_ab}) had {mon_ab.slice_bwd_calls} slice_backward calls!"

    report["reg_R6_1_to_7_Adv"] = "PASS"

    # ===== 17. Scaling Crossover Verification =====
    scaling = compare_subquad_scaling()
    assert scaling["N=131072"]["paged_1level_vs_dense"] > 35.0
    assert scaling["N=131072"]["tree_vs_dense"] > 300.0
    assert scaling["N=131072"]["geo_simplex_vs_dense"] > 350.0
    report["scaling"] = scaling
    report["status"] = "ALL_PASS"
    return report


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chord v6.7 Sub-Quadratic Differentiable Semantic Training")
    parser.add_argument("--self-test", action="store_true", help="Run full verification + Astra regression suite")
    parser.add_argument("--scaling", action="store_true", help="Print MAC scaling table")
    args = parser.parse_args(argv)
    if args.self_test:
        res = self_test()
        print(json.dumps(res, indent=2))
        return 0
    if args.scaling:
        print(json.dumps(compare_subquad_scaling(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
