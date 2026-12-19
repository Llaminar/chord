# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — 100%-GPU ATG Tied-Vocabulary Compression & Joint Multi-Component DP.

Implements the strictly tied, zero-backprop vocabulary compression framework and
heterogeneous joint Bellman DP companion to ``Chord/VocabCompressionOptimalityV73.lean``:

  1. ``TiedHeadTailVocabV73``:
     - Strictly tied exact full-rank head ``E_head [V_head, d]`` plus shared
       low-rank tail ``E_tail = U_tail @ B_tail^T`` (single-tier rank ``r`` OR
       matched-cost nested two-tier ``(r_mid, r_far)`` sharing ``B_tail [d, r_mid]``).
     - Exact branch-free ``index_select`` + ``torch.where`` routing for BOTH
       ``embed(token_ids)`` and ``lm_head(h)`` (0 ``aten::nonzero``, 0 bool-mask
       ``index.Tensor``, 0 host syncs, 0 ``eigh``/``svd``, ``CUDAGraph``-ready).
     - Exact parameter count ``storage(d, h, t, r)``, forward/backward FLOPs,
       single-pass BF16 projection weight-read bytes (excluding optional bias &
       routing buffers), and chunked ``lm_head`` / online-softmax KL+NLL
       streaming avoiding ``[B*T, V]`` logits when ``vocab_chunk_size < V``.

  2. ``compile_tied_head_tail_vocab_v73`` & ``collect_vocab_metrics_streamed_v73``:
     - 100%-GPU streamed collection of the separable diagonal-Fisher output surrogate
       ``(H_out [d, d], p_out [V])`` and input-sensitivity metric ``(H_in [d, d], p_in [V])``
       avoiding ``O(V^2)`` matrices and avoiding ``[N, V]`` logit materialization when
       ``vocab_chunk_size < V`` (auxiliary memory includes input ``[V, d]`` weights,
       batch FP64 hidden copies, and ``O(tok_chunk * vocab_chunk + d^2 + V)`` buffers;
       plus ``eval_exact_output_fisher_quadratic_v73`` for exact softmax-variance
       ``diag(p_i) - p_i p_i^T`` evaluation).
     - Offline two-metric alternating solver using scale-invariant square-root GSVD on the
       combined support ``range(H_out + H_in)`` with subproblem active-metric gating and
       column-wise minimum-norm projection (0 per-token inversions, 0 ``(dr) x (dr)``
       Kronecker matrices, 0 Python `.item()` scalar reads in inner loops; note that
       offline compile-time ``torch.linalg.eigh`` synchronizes on CUDA per PyTorch docs
       and ``torch.linalg.svd`` should likewise be treated conservatively as offline
       non-CUDAGraph-safe, whereas runtime hot paths have 0 ``eigh``/``svd`` and 0 host syncs).
     - Residual-selected head-tail split globally optimal conditional on the fixed basis
       (Lean ``fixedHead`` + ``cutoff``; does not certify global ``jointHead`` across all
       head subsets without an external ``hbest`` certificate) + monotone 3-candidate
       tail refit retaining exact incumbent tuples + nested two-tier split (optimal
       conditional on the heuristic descending-energy column order) + scale-balanced
       FP16/BF16 export with finiteness & deployed-loss verification + computable
       ``weightedEY`` / ``cutoff`` diagnostics.
     - ``fit_terminal_gain_v73``: 0-inner-sync device-resident streamed damped-Newton/CG
       fit for the regularized affine-logit convex ``d``-dim terminal gain (aligned with
       Lean ``gainOptimalAffineRidge``; reports returned-gain vs candidate finite-iterate
       numerical stationarity separately from exact real stationarity) with deployed-dtype
       & held-out validation rollback guard + exact ``gainFold``.

  3. ``solve_joint_compression_dp_v73``:
     - 100%-GPU heterogeneous Bellman DP coupling vocabulary, per-layer SwiGLU FFN widths,
       and mixer options in a unified KL-distortion unit, with independent tamper-proof
       4-hypothesis ``jointBellman`` / ``jointBellmanApprox`` verification using exact
       error-free TwoSum real-valued slack bounds (distinguishing exact GCD-quantum
       optimality from automatic coarse-quantum feasible heuristics) and exact HF
       architectural ``Qwen3.5-0.8B`` (``752,393,024``) / ``Qwen3.5-4B`` (``4,205,751,296``)
       catalogs reproducing the exact Lean ``flagship`` ``601,856,832``
       (``core=485,137,216``, ``vocab=116,719,616``, ``-20.008%``, ``2.179x``
       single-pass BF16 projection weight-read ratio).
"""

from __future__ import annotations

import argparse
import contextlib
from fractions import Fraction
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. Strict Validation, Autocast Guards & Exact Cost Accounting
# =============================================================================


def _no_autocast_ctx() -> contextlib.AbstractContextManager[Any]:
    """Disable autocast cleanly on both CPU and CUDA for FP64/FP32 exact algebra."""
    stack = contextlib.ExitStack()
    stack.enter_context(torch.amp.autocast(device_type="cpu", enabled=False))
    if torch.cuda.is_available():
        stack.enter_context(torch.amp.autocast(device_type="cuda", enabled=False))
    return stack


def _validate_int(val: Any, name: str, *, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name}={val} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name}={val} must be <= {max_val}")
    return int(val)


def _validate_float(
    val: Any, name: str, *, min_val: Optional[float] = None, strict_min: bool = False
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real float (not bool), got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name}={fval!r} must be finite")
    if min_val is not None:
        if strict_min and not (fval > min_val):
            raise ValueError(f"{name}={fval} must be > {min_val}")
        if (not strict_min) and not (fval >= min_val):
            raise ValueError(f"{name}={fval} must be >= {min_val}")
    return fval


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}")
    return bool(val)


def _validate_finite_tensor(t: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains non-finite values")


def _validate_bijective_perm(perm: torch.Tensor, v_size: int, name: str = "perm") -> torch.Tensor:
    """Validate that `perm` is a 1-D int64 bijection on `[0, v_size)` using 0 `aten::nonzero`."""
    if perm.ndim != 1 or int(perm.shape[0]) != v_size:
        raise ValueError(f"{name} must have shape ({v_size},), got {tuple(perm.shape)}")
    if perm.dtype not in (torch.int64, torch.int32, torch.int16):
        raise TypeError(f"{name} must be an integer tensor, got {perm.dtype}")
    p64 = perm.detach().to(dtype=torch.int64)
    in_range = (p64 >= 0) & (p64 < v_size)
    p_safe = torch.where(in_range, p64, torch.zeros_like(p64))
    counts = torch.zeros((v_size,), dtype=torch.int64, device=p64.device)
    counts.scatter_add_(0, p_safe, torch.ones_like(p64))
    ok = in_range.all() & (counts == 1).all()
    if not bool(ok.item()):
        raise ValueError(f"{name} is not a valid bijection of 0..{v_size - 1}")
    return p64


def vocab_storage_params(
    d_model: int,
    v_head: int,
    v_mid: int,
    r_mid: int,
    v_far: int = 0,
    r_far: int = 0,
) -> int:
    """Exact parameter count of tied head-tail (1-tier or nested 2-tier) vocabulary.

    Matches Lean ``Chord.V73.Vocab.storage d h t r = h * d + t * r + d * r`` for single-tier
    (``v_far == 0``), and ``h * d + v_mid * r_mid + v_far * r_far + d * r_mid`` for nested 2-tier
    (when ``v_mid + v_far > 0`` and ``r_mid > 0``; if ``v_mid + v_far == 0`` or ``r_mid == 0``,
    the shared basis ``B_tail`` is empty and contributes ``0`` parameters).
    """
    d = _validate_int(d_model, "d_model", min_val=1)
    h = _validate_int(v_head, "v_head", min_val=0)
    vm = _validate_int(v_mid, "v_mid", min_val=0)
    rm = _validate_int(r_mid, "r_mid", min_val=0, max_val=d)
    vf = _validate_int(v_far, "v_far", min_val=0)
    rf = _validate_int(r_far, "r_far", min_val=0, max_val=rm)
    if vf == 0:
        rf = 0
    if vm + vf == 0 or rm == 0:
        return h * d
    return h * d + vm * rm + vf * rf + d * rm


def compute_matched_two_tier_split(
    v_tail: int,
    d_model: int,
    r_target: int,
    r_mid: int,
    r_far: int,
) -> Tuple[int, int, int]:
    """Compute ``(v_mid, v_far, param_delta)`` matching single-tier ``r_target`` storage & FLOPs.

    Solves ``v_mid * r_mid + (v_tail - v_mid) * r_far + d_model * r_mid <= (v_tail + d_model) * r_target``
    exactly when ``(r_mid - r_far)`` divides the RHS (e.g. ``0.8B`` ``v_tail=215552, d=1024, r_target=384,
    r_mid=512, r_far=256`` -> ``v_mid=107264, v_far=108288, param_delta=0``!).
    """
    vt = _validate_int(v_tail, "v_tail", min_val=1)
    d = _validate_int(d_model, "d_model", min_val=1)
    rt = _validate_int(r_target, "r_target", min_val=1, max_val=d)
    rm = _validate_int(r_mid, "r_mid", min_val=1, max_val=d)
    rf = _validate_int(r_far, "r_far", min_val=0, max_val=rm - 1)
    if not (rf < rt < rm):
        raise ValueError(f"Expected r_far ({rf}) < r_target ({rt}) < r_mid ({rm})")
    target_tail_params = (vt + d) * rt
    base_far_params = vt * rf + d * rm
    num = target_tail_params - base_far_params
    if num < 0:
        raise ValueError(
            f"Infeasible matched two-tier split: min two-tier tail params ({base_far_params}) > target ({target_tail_params})"
        )
    gap = rm - rf
    v_mid = num // gap
    if v_mid <= 0:
        raise ValueError(
            f"Infeasible matched two-tier split: solved v_mid={v_mid} <= 0 "
            f"(TiedHeadTailVocabV73 requires v_mid >= 1 when r_far ({rf}) < r_mid ({rm}))"
        )
    if v_mid > vt:
        raise ValueError(f"Infeasible matched two-tier split: solved v_mid={v_mid} > v_tail={vt}")
    v_far = vt - v_mid
    actual_tail_params = v_mid * rm + v_far * rf + d * rm
    return int(v_mid), int(v_far), int(actual_tail_params - target_tail_params)


def fold_scalar_gain_into_norm_weight(
    norm_weight: torch.Tensor,
    beta: Union[float, torch.Tensor],
    *,
    unit_offset: bool = False,
) -> torch.Tensor:
    """Exact Lean ``Chord.V73.Vocab.gainFold``: ``w_new = beta * (offset + w) - offset``.

    Accepts either a scalar ``beta: float`` or a per-channel gain vector ``beta: Tensor``
    matching ``norm_weight.shape`` (directly composable with ``fit_terminal_gain_v73``).
    Note: The exact algebraic identity holds over ``R``; when folding into low-precision
    (``BF16``/``FP16``) norm weights, re-evaluate folded KL via ``chunked_vocab_kl_and_nll``
    if strict folded non-increase is required beyond the explicit ``h * g`` rollback check.
    """
    _validate_finite_tensor(norm_weight, "norm_weight")
    off = 1.0 if _validate_bool(unit_offset, "unit_offset") else 0.0
    with _no_autocast_ctx():
        w64 = norm_weight.detach().to(dtype=torch.float64)
        if isinstance(beta, torch.Tensor):
            if tuple(beta.shape) != tuple(norm_weight.shape):
                raise ValueError(f"beta shape {tuple(beta.shape)} != norm_weight shape {tuple(norm_weight.shape)}")
            b64 = beta.detach().to(device=w64.device, dtype=torch.float64)
            _validate_finite_tensor(b64, "beta")
            out64 = b64 * (off + w64) - off
        else:
            b = _validate_float(beta, "beta")
            out64 = b * (off + w64) - off
        return out64.to(dtype=norm_weight.dtype)


# =============================================================================
# 1. Strictly Tied Head–Tail (+ Matched-Cost Nested Two-Tier) Module
# =============================================================================


class TiedHeadTailVocabV73(nn.Module):
    """Strictly tied, residual-selected Head–Tail vocabulary (1-tier or nested 2-tier).

    Maintains a single physical representation shared by ``embed(token_ids)`` and ``lm_head(h)``:
      - Exact full-rank rows: ``e_head [V_head, d]``
      - Shared nested tail basis: ``b_tail [d, r_mid]`` (leading ``r_far`` cols reused by far tail!)
      - Mid-tail codes: ``u_mid [V_mid, r_mid]`` (reconstructs ``u_mid @ b_tail^T``)
      - Far-tail codes: ``u_far [V_far, r_far]`` (reconstructs ``u_far @ b_tail[:, :r_far]^T``)

    All routing uses precomputed ``index_select`` + ``torch.where`` LUT buffers (0 ``aten::nonzero``,
    0 bool-mask ``index.Tensor``, 0 host syncs, 100% ``CUDAGraph``-capturable in forward & backward).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        v_head: int,
        r_mid: int,
        *,
        v_mid: Optional[int] = None,
        r_far: int = 0,
        perm: Optional[torch.Tensor] = None,
        bias: bool = False,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
        _validate_perm: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = _validate_int(vocab_size, "vocab_size", min_val=1)
        self.d_model = _validate_int(d_model, "d_model", min_val=1)
        self.v_head = _validate_int(v_head, "v_head", min_val=0, max_val=self.vocab_size)
        self.v_tail = self.vocab_size - self.v_head
        self.r_mid = _validate_int(r_mid, "r_mid", min_val=0, max_val=self.d_model)
        if v_mid is None:
            self.v_mid = self.v_tail
            self.v_far = 0
            self.r_far = 0
        else:
            self.v_mid = _validate_int(v_mid, "v_mid", min_val=0, max_val=self.v_tail)
            self.v_far = self.v_tail - self.v_mid
            self.r_far = _validate_int(r_far, "r_far", min_val=0, max_val=self.r_mid)
            if self.v_far == 0:
                self.r_far = 0
        if self.v_tail == 0:
            self.r_mid = 0
            self.r_far = 0
        if self.r_mid == 0:
            self.r_far = 0
        if self.v_mid == 0 and self.v_far > 0 and self.r_far < self.r_mid:
            raise ValueError(
                f"When v_mid=0 and v_far={self.v_far} > 0, r_far ({self.r_far}) must equal r_mid ({self.r_mid}); "
                "use single-tier (v_mid=None) instead"
            )

        dev = torch.device("cpu") if device is None else torch.device(device)
        dt = torch.float32 if dtype is None else dtype
        if not dt.is_floating_point:
            raise TypeError(f"dtype must be floating-point, got {dt}")

        # Parameters (exact zero-bloat shapes; empty 0-row parameters for unused tiers!)
        self.e_head = nn.Parameter(torch.empty((self.v_head, self.d_model), device=dev, dtype=dt))
        has_tail_basis = (self.v_tail > 0) and (self.r_mid > 0)
        self.b_tail = nn.Parameter(
            torch.empty((self.d_model if has_tail_basis else 0, self.r_mid if has_tail_basis else 0), device=dev, dtype=dt)
        )
        self.u_mid = nn.Parameter(
            torch.empty((self.v_mid if has_tail_basis else 0, self.r_mid if has_tail_basis else 0), device=dev, dtype=dt)
        )
        has_far = (self.v_far > 0) and (self.r_far > 0)
        self.u_far = nn.Parameter(
            torch.empty((self.v_far if has_far else 0, self.r_far if has_far else 0), device=dev, dtype=dt)
        )
        if _validate_bool(bias, "bias"):
            self.bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros((self.vocab_size,), device=dev, dtype=dt))
        else:
            self.register_parameter("bias", None)

        # Initialize parameters deterministically
        with torch.no_grad():
            if self.e_head.numel() > 0:
                nn.init.normal_(self.e_head, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            if self.b_tail.numel() > 0:
                nn.init.normal_(self.b_tail, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            if self.u_mid.numel() > 0:
                nn.init.normal_(self.u_mid, mean=0.0, std=1.0 / math.sqrt(max(1, self.r_mid)))
            if self.u_far.numel() > 0:
                nn.init.normal_(self.u_far, mean=0.0, std=1.0 / math.sqrt(max(1, self.r_far)))

        # Exact permutation & branch-free routing LUTs (always clone to own storage!)
        if perm is None:
            perm_t = torch.arange(self.vocab_size, device=dev, dtype=torch.int64)
        elif _validate_perm:
            perm_t = _validate_bijective_perm(perm.to(device=dev), self.vocab_size, "perm")
        else:
            perm_t = perm.detach().to(device=dev, dtype=torch.int64)
        self.register_buffer("perm", perm_t.clone())
        self.register_buffer("inv_perm", torch.empty((self.vocab_size,), device=dev, dtype=torch.int64))
        self.register_buffer("is_head_lut", torch.empty((self.vocab_size,), device=dev, dtype=torch.bool))
        self.register_buffer("is_mid_lut", torch.empty((self.vocab_size,), device=dev, dtype=torch.bool))
        self.register_buffer("head_slot_lut", torch.empty((self.vocab_size,), device=dev, dtype=torch.int64))
        self.register_buffer("mid_slot_lut", torch.empty((self.vocab_size,), device=dev, dtype=torch.int64))
        self.register_buffer("far_slot_lut", torch.empty((self.vocab_size,), device=dev, dtype=torch.int64))
        self.set_permutation(perm_t, validate=False)

    @torch.no_grad()
    def set_permutation(self, perm: torch.Tensor, *, validate: bool = True) -> None:
        """Install permutation ``perm[packed_slot] = orig_token_id`` and rebuild all LUT buffers on-device."""
        p64 = _validate_bijective_perm(perm, self.vocab_size, "perm") if validate else perm.detach().to(dtype=torch.int64)
        dev = self.perm.device
        p64 = p64.to(device=dev)
        self.perm.copy_(p64)
        slots = torch.arange(self.vocab_size, device=dev, dtype=torch.int64)
        inv = torch.empty_like(slots)
        inv.scatter_(0, p64, slots)
        self.inv_perm.copy_(inv)
        self.is_head_lut.copy_(inv < self.v_head)
        self.is_mid_lut.copy_((inv >= self.v_head) & (inv < self.v_head + self.v_mid))
        self.head_slot_lut.copy_(inv.clamp(min=0, max=max(0, self.v_head - 1)))
        self.mid_slot_lut.copy_((inv - self.v_head).clamp(min=0, max=max(0, self.v_mid - 1)))
        self.far_slot_lut.copy_((inv - self.v_head - self.v_mid).clamp(min=0, max=max(0, self.v_far - 1)))

    @property
    def is_two_tier(self) -> bool:
        return self.v_far > 0

    @property
    def param_dtype(self) -> torch.dtype:
        if self.e_head.numel() > 0:
            return self.e_head.dtype
        if self.b_tail.numel() > 0:
            return self.b_tail.dtype
        return self.e_head.dtype

    def count_parameters(self, *, include_bias: bool = False) -> int:
        """Exact tied vocabulary parameter count (matches Lean ``storage``)."""
        base = vocab_storage_params(self.d_model, self.v_head, self.v_mid, self.r_mid, self.v_far, self.r_far)
        if include_bias and self.bias is not None:
            base += int(self.bias.numel())
        return int(base)

    def dense_baseline_parameters(self) -> int:
        return int(self.vocab_size * self.d_model)

    def lm_head_flops(self, n_tokens: int = 1, *, include_backward: bool = False) -> int:
        """Exact MACs*2 FLOPs for ``lm_head`` projection (``2*n*p`` fwd, ``6*n*p`` fwd+bwd; Lean ``counts``)."""
        n = _validate_int(n_tokens, "n_tokens", min_val=0)
        mult = 6 if _validate_bool(include_backward, "include_backward") else 2
        return int(mult * n * self.count_parameters(include_bias=False))

    def decode_read_bytes(self, *, bytes_per_elem: int = 2) -> int:
        """Exact HBM weight read bytes per 1-token decode ``lm_head`` GEMV (``2*p`` in BF16; Lean ``counts``)."""
        bpe = _validate_int(bytes_per_elem, "bytes_per_elem", min_val=1)
        return int(bpe * self.count_parameters(include_bias=False))

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Strictly tied token embedding lookup (0 ``nonzero``, 0 bool-mask ``index.Tensor``, 0 host syncs)."""
        if token_ids.dtype not in (torch.int64, torch.int32, torch.int16):
            raise TypeError(f"token_ids must be an integer tensor, got {token_ids.dtype}")
        orig_shape = tuple(token_ids.shape)
        flat = token_ids.reshape(-1).to(dtype=torch.int64)
        n_tok = int(flat.numel())
        dev = self.e_head.device
        dt = self.param_dtype
        if n_tok == 0:
            return torch.empty(orig_shape + (self.d_model,), device=dev, dtype=dt)

        # Pure static index_select + F.embedding + F.linear + torch.where (100% CUDAGraph-capturable!)
        zeros_out = torch.zeros((n_tok, self.d_model), device=dev, dtype=dt)
        if self.v_head == self.vocab_size:
            slot_h = self.head_slot_lut.index_select(0, flat)
            return F.embedding(slot_h, self.e_head).reshape(orig_shape + (self.d_model,))

        if self.v_head > 0:
            slot_h = self.head_slot_lut.index_select(0, flat)
            x_h = F.embedding(slot_h, self.e_head)
        else:
            x_h = zeros_out

        if self.v_mid > 0 and self.r_mid > 0:
            slot_m = self.mid_slot_lut.index_select(0, flat)
            u_m = F.embedding(slot_m, self.u_mid)
            x_m = F.linear(u_m, self.b_tail)
        else:
            x_m = zeros_out

        if self.v_far > 0:
            if self.r_far > 0:
                slot_f = self.far_slot_lut.index_select(0, flat)
                u_f = F.embedding(slot_f, self.u_far)
                x_f = F.linear(u_f, self.b_tail[:, : self.r_far])
            else:
                x_f = zeros_out
            is_mid = self.is_mid_lut.index_select(0, flat).unsqueeze(-1)
            x_tail = torch.where(is_mid, x_m, x_f)
        else:
            x_tail = x_m

        if self.v_head == 0:
            out = x_tail
        else:
            is_head = self.is_head_lut.index_select(0, flat).unsqueeze(-1)
            out = torch.where(is_head, x_h, x_tail)
        return out.reshape(orig_shape + (self.d_model,))

    def lm_head_packed(self, h: torch.Tensor) -> torch.Tensor:
        """Compute logits ``[..., V]`` in packed ``[head | mid | far]`` slot order (0 permutation copy!)."""
        if h.ndim < 1 or int(h.shape[-1]) != self.d_model:
            raise ValueError(f"Expected h[..., {self.d_model}], got {tuple(h.shape)}")
        lead_shape = tuple(h.shape[:-1])
        h_2d = h.reshape(-1, self.d_model)
        m_tok = int(h_2d.shape[0])
        parts: List[torch.Tensor] = []

        if self.v_head > 0:
            parts.append(F.linear(h_2d, self.e_head))

        if self.v_tail > 0:
            if self.r_mid > 0:
                q_mid = F.linear(h_2d, self.b_tail.transpose(0, 1))  # [M, r_mid]
                if self.v_mid > 0:
                    parts.append(F.linear(q_mid, self.u_mid))
                if self.v_far > 0:
                    if self.r_far > 0:
                        parts.append(F.linear(q_mid[:, : self.r_far], self.u_far))
                    else:
                        z_dt = parts[0].dtype if parts else q_mid.dtype
                        parts.append(torch.zeros((m_tok, self.v_far), device=h.device, dtype=z_dt))
            else:
                z_dt = parts[0].dtype if parts else h.dtype
                parts.append(torch.zeros((m_tok, self.v_tail), device=h.device, dtype=z_dt))

        z_packed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if self.bias is not None:
            b_packed = self.bias.index_select(0, self.perm)
            z_packed = z_packed + b_packed.unsqueeze(0)
        return z_packed.reshape(lead_shape + (self.vocab_size,))

    def lm_head(self, h: torch.Tensor) -> torch.Tensor:
        """Compute full logits ``[..., V]`` in original token-ID order (strictly tied to ``embed``!)."""
        z_packed = self.lm_head_packed(h)
        return z_packed.index_select(-1, self.inv_perm)

    def forward(self, x: torch.Tensor, *, mode: str = "lm_head") -> torch.Tensor:
        if mode == "embed":
            return self.embed(x)
        if mode == "lm_head":
            return self.lm_head(x)
        if mode == "lm_head_packed":
            return self.lm_head_packed(x)
        raise ValueError(f"Unknown mode={mode!r}; expected 'embed', 'lm_head', or 'lm_head_packed'")

    def iter_lm_head_chunks(
        self,
        h: torch.Tensor,
        *,
        vocab_chunk_size: int = 16384,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Stream ``(orig_token_ids [c], logits_chunk [M, c])`` in packed order without ``[M, V]`` OOM.

        Computes shared bottleneck ``q_mid = h @ B_tail`` ONCE per call, then yields chunks of width
        ``<= vocab_chunk_size`` covering all ``V`` tokens disjointly.
        """
        v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
        if h.ndim < 1 or int(h.shape[-1]) != self.d_model:
            raise ValueError(f"Expected h[..., {self.d_model}], got {tuple(h.shape)}")
        h_2d = h.reshape(-1, self.d_model)
        m_tok = int(h_2d.shape[0])
        q_mid: Optional[torch.Tensor] = None
        if self.v_tail > 0 and self.r_mid > 0:
            q_mid = F.linear(h_2d, self.b_tail.transpose(0, 1))

        # 1. Head chunks
        for s0 in range(0, self.v_head, v_chunk):
            s1 = min(self.v_head, s0 + v_chunk)
            ids_c = self.perm[s0:s1]
            z_c = F.linear(h_2d, self.e_head[s0:s1])
            if self.bias is not None:
                z_c = z_c + self.bias.index_select(0, ids_c).unsqueeze(0)
            yield ids_c, z_c

        # 2. Mid-tail chunks
        mid_off = self.v_head
        zero_dt = q_mid.dtype if q_mid is not None else self.param_dtype
        for i0 in range(0, self.v_mid, v_chunk):
            i1 = min(self.v_mid, i0 + v_chunk)
            ids_c = self.perm[mid_off + i0 : mid_off + i1]
            if q_mid is not None:
                z_c = F.linear(q_mid, self.u_mid[i0:i1])
            else:
                z_c = torch.zeros((m_tok, i1 - i0), device=h.device, dtype=zero_dt)
            if self.bias is not None:
                z_c = z_c + self.bias.index_select(0, ids_c).unsqueeze(0)
            yield ids_c, z_c

        # 3. Far-tail chunks
        far_off = self.v_head + self.v_mid
        q_far = None if (q_mid is None or self.r_far == 0) else q_mid[:, : self.r_far]
        for i0 in range(0, self.v_far, v_chunk):
            i1 = min(self.v_far, i0 + v_chunk)
            ids_c = self.perm[far_off + i0 : far_off + i1]
            if q_far is not None:
                z_c = F.linear(q_far, self.u_far[i0:i1])
            else:
                z_c = torch.zeros((m_tok, i1 - i0), device=h.device, dtype=zero_dt)
            if self.bias is not None:
                z_c = z_c + self.bias.index_select(0, ids_c).unsqueeze(0)
            yield ids_c, z_c

    @torch.no_grad()
    def reconstruct_dense(self, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Reconstruct effective dense ``[V, d]`` matrix in original token order (for small-V verification)."""
        dt = self.param_dtype if dtype is None else dtype
        dev = self.e_head.device
        parts: List[torch.Tensor] = []
        if self.v_head > 0:
            parts.append(self.e_head.detach().to(dtype=dt))
        if self.v_tail > 0:
            if self.r_mid > 0:
                bt = self.b_tail.detach().to(dtype=dt)
                if self.v_mid > 0:
                    parts.append(self.u_mid.detach().to(dtype=dt) @ bt.transpose(0, 1))
                if self.v_far > 0:
                    if self.r_far > 0:
                        parts.append(self.u_far.detach().to(dtype=dt) @ bt[:, : self.r_far].transpose(0, 1))
                    else:
                        parts.append(torch.zeros((self.v_far, self.d_model), device=dev, dtype=dt))
            else:
                parts.append(torch.zeros((self.v_tail, self.d_model), device=dev, dtype=dt))
        e_packed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return e_packed.index_select(0, self.inv_perm)


@torch.no_grad()
def chunked_vocab_kl_and_nll(
    vocab_mod: TiedHeadTailVocabV73,
    h_teacher: torch.Tensor,
    w_teacher: torch.Tensor,
    h_student: torch.Tensor,
    *,
    b_teacher: Optional[torch.Tensor] = None,
    target_ids: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    mask: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 512,
    terminal_gain: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Exact online-softmax Forward KL ``KL(p_T(T) || p_S(T))`` & unscaled NLL in chunked memory.

    Memory footprint is ``O(tok_chunk * vocab_chunk + vocab_chunk * d_t)`` (never materializes
    ``[M, V]`` logits when ``vocab_chunk_size < V``). Handles mixed-precision teacher bias,
    optional boolean/numeric token ``mask``, ``ignore_index`` targets, positive ``temperature``,
    and exact original-token-ID tie breaking for ``top1_agreement`` (0 ``.cpu()``, 0 ``nonzero``,
    0 ``.item()``, 1 single batched ``.tolist()`` readout at exit!).
    """
    v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    t_chunk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    ign_idx = _validate_int(ignore_index, "ignore_index")
    temp = _validate_float(temperature, "temperature", min_val=0.0, strict_min=True)
    inv_temp = 1.0 / temp

    if w_teacher.ndim != 2:
        raise ValueError(f"w_teacher must be 2D [V, d_t], got {tuple(w_teacher.shape)}")
    d_t = int(w_teacher.shape[1])
    d_s = vocab_mod.d_model
    v_sz = vocab_mod.vocab_size
    if int(w_teacher.shape[0]) != v_sz:
        raise ValueError(f"w_teacher vocab {w_teacher.shape[0]} != {v_sz}")
    if h_teacher.ndim < 1 or int(h_teacher.shape[-1]) != d_t:
        raise ValueError(f"Expected h_teacher[..., {d_t}], got {tuple(h_teacher.shape)}")
    if h_student.ndim < 1 or int(h_student.shape[-1]) != d_s:
        raise ValueError(f"Expected h_student[..., {d_s}], got {tuple(h_student.shape)}")
    if b_teacher is not None and (b_teacher.ndim != 1 or int(b_teacher.shape[0]) != v_sz):
        raise ValueError(f"b_teacher must have shape ({v_sz},), got {tuple(b_teacher.shape)}")
    ht_2d = h_teacher.reshape(-1, d_t)
    hs_2d = h_student.reshape(-1, d_s)
    m_tot = int(ht_2d.shape[0])
    if int(hs_2d.shape[0]) != m_tot:
        raise ValueError(f"Token count mismatch: teacher={m_tot} vs student={hs_2d.shape[0]}")
    if m_tot == 0:
        raise ValueError("Empty token batch in chunked_vocab_kl_and_nll")

    dev = vocab_mod.e_head.device
    wt_dev = w_teacher.detach().to(device=dev)
    bt64_dev = None if b_teacher is None else b_teacher.detach().to(device=dev, dtype=torch.float64)

    fin_t = torch.full((), True, device=dev, dtype=torch.bool)
    tgt_ok = torch.full((), True, device=dev, dtype=torch.bool)
    gain_ok = torch.full((), True, device=dev, dtype=torch.bool)
    mask_ok = torch.full((), True, device=dev, dtype=torch.bool)

    if bt64_dev is not None:
        fin_t = fin_t & torch.isfinite(bt64_dev).all()

    g_dev: Optional[torch.Tensor] = None
    if terminal_gain is not None:
        if terminal_gain.ndim != 1 or int(terminal_gain.shape[0]) != d_s:
            raise ValueError(f"terminal_gain must have shape ({d_s},), got {tuple(terminal_gain.shape)}")
        g_raw = terminal_gain.detach().to(device=dev)
        gain_ok = torch.isfinite(g_raw).all()
        g_dev = g_raw.to(dtype=vocab_mod.param_dtype)
        gain_ok = gain_ok & torch.isfinite(g_dev).all()

    mask_flat: Optional[torch.Tensor] = None
    if mask is not None:
        m_t = mask.detach().reshape(-1).to(device=dev)
        if int(m_t.numel()) != m_tot:
            raise ValueError(f"mask numel {m_t.numel()} != {m_tot}")
        if m_t.dtype == torch.bool:
            mask_flat = m_t
        elif m_t.is_floating_point:
            mask_ok = torch.isfinite(m_t).all() & (m_t >= 0.0).all()
            mask_flat = m_t > 0.0
        else:
            mask_ok = (m_t >= 0).all()
            mask_flat = m_t > 0

    tgt_flat: Optional[torch.Tensor] = None
    tgt_valid_flat: Optional[torch.Tensor] = None
    if target_ids is not None:
        if target_ids.dtype not in (torch.int64, torch.int32, torch.int16):
            raise TypeError(f"target_ids must be an integer tensor, got {target_ids.dtype}")
        tgt_flat = target_ids.detach().reshape(-1).to(device=dev, dtype=torch.int64)
        if int(tgt_flat.numel()) != m_tot:
            raise ValueError(f"target_ids numel {tgt_flat.numel()} != {m_tot}")
        non_ign = tgt_flat != ign_idx
        tgt_valid_flat = non_ign if mask_flat is None else (non_ign & mask_flat)
        tgt_ok = (~tgt_valid_flat) | ((tgt_flat >= 0) & (tgt_flat < v_sz))
        tgt_ok = tgt_ok.all()

    kl_acc = torch.zeros((), device=dev, dtype=torch.float64)
    ce_acc = torch.zeros((), device=dev, dtype=torch.float64)
    nll_acc = torch.zeros((), device=dev, dtype=torch.float64)
    top1_acc = torch.zeros((), device=dev, dtype=torch.float64)
    tok_w_acc = torch.zeros((), device=dev, dtype=torch.float64)
    nll_w_acc = torch.zeros((), device=dev, dtype=torch.float64)
    zeros_0 = torch.zeros((), device=dev, dtype=torch.float64)
    sent_id = torch.full((1, 1), v_sz, device=dev, dtype=torch.int64)
    use_temp = abs(temp - 1.0) > 1e-15

    with _no_autocast_ctx():
        for t0 in range(0, m_tot, t_chunk):
            t1 = min(m_tot, t0 + t_chunk)
            m_c = t1 - t0
            ht_c = ht_2d[t0:t1].to(device=dev, dtype=wt_dev.dtype)
            hs_c = hs_2d[t0:t1].to(device=dev, dtype=vocab_mod.param_dtype)
            if g_dev is not None:
                hs_c = hs_c * g_dev.unsqueeze(0)
            m_w = (
                torch.ones((m_c,), device=dev, dtype=torch.float64)
                if mask_flat is None
                else mask_flat[t0:t1].to(dtype=torch.float64)
            )
            tgt_c = None if tgt_flat is None else tgt_flat[t0:t1]
            tgt_vc = None if tgt_valid_flat is None else tgt_valid_flat[t0:t1]
            tok_w_acc = tok_w_acc + m_w.sum(dtype=torch.float64)

            # Pass 1: exact online LSE (at temperature T and unscaled for NLL), exact smallest-ID argmax
            max_t = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
            sum_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            arg_t = torch.full((m_c,), v_sz, device=dev, dtype=torch.int64)
            max_s = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
            sum_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            arg_s = torch.full((m_c,), v_sz, device=dev, dtype=torch.int64)
            max_s_raw = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64) if (use_temp and tgt_c is not None) else None
            sum_s_raw = torch.zeros((m_c,), device=dev, dtype=torch.float64) if (use_temp and tgt_c is not None) else None
            tgt_z_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)

            for ids_c, zs_c in vocab_mod.iter_lm_head_chunks(hs_c, vocab_chunk_size=v_chunk):
                wt_c = wt_dev.index_select(0, ids_c)
                zt_lin = F.linear(ht_c, wt_c)
                zt64_raw = zt_lin.to(dtype=torch.float64)
                if bt64_dev is not None:
                    zt64_raw = zt64_raw + bt64_dev.index_select(0, ids_c).unsqueeze(0)
                zs64_raw = zs_c.to(dtype=torch.float64)
                fin_t = fin_t & torch.isfinite(zt64_raw).all() & torch.isfinite(zs64_raw).all()
                zt64 = zt64_raw * inv_temp if use_temp else zt64_raw
                zs64 = zs64_raw * inv_temp if use_temp else zs64_raw

                # Exact smallest original-token-ID tie breaking (matches dense argmax!)
                cm_t = zt64.amax(dim=-1)
                ca_t_id = torch.where(zt64 == cm_t.unsqueeze(-1), ids_c.unsqueeze(0), sent_id).amin(dim=-1)
                better_t = (cm_t > max_t) | ((cm_t == max_t) & (ca_t_id < arg_t))
                nm_t = torch.maximum(max_t, cm_t)
                arg_t = torch.where(better_t, ca_t_id, arg_t)
                sum_t = sum_t * torch.exp((max_t - nm_t).clamp(max=0.0)) + torch.exp(
                    (zt64 - nm_t.unsqueeze(-1)).clamp(max=0.0)
                ).sum(dim=-1)
                max_t = nm_t

                cm_s = zs64.amax(dim=-1)
                ca_s_id = torch.where(zs64 == cm_s.unsqueeze(-1), ids_c.unsqueeze(0), sent_id).amin(dim=-1)
                better_s = (cm_s > max_s) | ((cm_s == max_s) & (ca_s_id < arg_s))
                nm_s = torch.maximum(max_s, cm_s)
                arg_s = torch.where(better_s, ca_s_id, arg_s)
                sum_s = sum_s * torch.exp((max_s - nm_s).clamp(max=0.0)) + torch.exp(
                    (zs64 - nm_s.unsqueeze(-1)).clamp(max=0.0)
                ).sum(dim=-1)
                max_s = nm_s

                if max_s_raw is not None and sum_s_raw is not None:
                    cm_sr = zs64_raw.amax(dim=-1)
                    nm_sr = torch.maximum(max_s_raw, cm_sr)
                    sum_s_raw = sum_s_raw * torch.exp((max_s_raw - nm_sr).clamp(max=0.0)) + torch.exp(
                        (zs64_raw - nm_sr.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1)
                    max_s_raw = nm_sr

                if tgt_c is not None and tgt_vc is not None:
                    hit = (ids_c.unsqueeze(0) == tgt_c.unsqueeze(1)) & tgt_vc.unsqueeze(1)
                    tgt_z_s = tgt_z_s + torch.where(hit, zs64_raw, zeros_0).sum(dim=-1)

            lse_t = max_t + torch.log(sum_t.clamp_min(1e-300))
            lse_s = max_s + torch.log(sum_s.clamp_min(1e-300))
            top1_acc = top1_acc + (m_w * (arg_t == arg_s).to(dtype=torch.float64)).sum(dtype=torch.float64)
            if tgt_c is not None and tgt_vc is not None:
                lse_nll = (
                    (max_s_raw + torch.log(sum_s_raw.clamp_min(1e-300)))
                    if (max_s_raw is not None and sum_s_raw is not None)
                    else lse_s
                )
                tw_nll = tgt_vc.to(dtype=torch.float64)
                nll_acc = nll_acc + (tw_nll * (lse_nll - tgt_z_s)).sum(dtype=torch.float64)
                nll_w_acc = nll_w_acc + tw_nll.sum(dtype=torch.float64)

            # Pass 2: exact KL & CE from converged LSEs
            for ids_c, zs_c in vocab_mod.iter_lm_head_chunks(hs_c, vocab_chunk_size=v_chunk):
                wt_c = wt_dev.index_select(0, ids_c)
                zt64_raw = F.linear(ht_c, wt_c).to(dtype=torch.float64)
                if bt64_dev is not None:
                    zt64_raw = zt64_raw + bt64_dev.index_select(0, ids_c).unsqueeze(0)
                zs64_raw = zs_c.to(dtype=torch.float64)
                zt64 = zt64_raw * inv_temp if use_temp else zt64_raw
                zs64 = zs64_raw * inv_temp if use_temp else zs64_raw
                lp_t = zt64 - lse_t.unsqueeze(-1)
                lp_s = zs64 - lse_s.unsqueeze(-1)
                p_t = torch.exp(lp_t.clamp(max=0.0))
                kl_row = (p_t * (lp_t - lp_s)).sum(dim=-1, dtype=torch.float64)
                ce_row = -(p_t * lp_s).sum(dim=-1, dtype=torch.float64)
                kl_acc = kl_acc + (m_w * kl_row).sum(dtype=torch.float64)
                ce_acc = ce_acc + (m_w * ce_row).sum(dtype=torch.float64)

    # ONE single batched host readout (0 inner-loop syncs, 0 .item()!)
    vals = torch.stack(
        (
            fin_t.to(dtype=torch.float64),
            tgt_ok.to(dtype=torch.float64),
            gain_ok.to(dtype=torch.float64),
            mask_ok.to(dtype=torch.float64),
            kl_acc,
            ce_acc,
            nll_acc,
            top1_acc,
            tok_w_acc,
            nll_w_acc,
        )
    ).tolist()
    ok_fin, ok_tgt, ok_gain, ok_mask = vals[0] > 0.5, vals[1] > 0.5, vals[2] > 0.5, vals[3] > 0.5
    kl_v, ce_v, nll_v, t1_v, w_tot, w_nll = [float(x) for x in vals[4:]]
    if not ok_gain:
        raise ValueError("terminal_gain contains non-finite values (or overflows module dtype)")
    if not ok_mask:
        raise ValueError("mask contains negative or non-finite values")
    if not ok_tgt:
        raise ValueError(f"target_ids contains non-ignored token IDs outside [0, {v_sz})")
    if not (w_tot > 0.0):
        raise ValueError("No valid tokens selected in chunked_vocab_kl_and_nll")
    if not (ok_fin and math.isfinite(kl_v) and math.isfinite(ce_v)):
        raise ValueError("Non-finite logits encountered in chunked_vocab_kl_and_nll")
    out: Dict[str, float] = {
        "kl_T_to_S": float(max(0.0, kl_v / w_tot)),
        "ce_T_to_S": float(ce_v / w_tot),
        "top1_agreement": float(t1_v / w_tot),
        "n_tokens": float(w_tot),
    }
    if tgt_flat is not None:
        out["n_nll_tokens"] = float(w_nll)
        if w_nll > 0.0:
            if not math.isfinite(nll_v):
                raise ValueError("Non-finite NLL encountered in chunked_vocab_kl_and_nll")
            mean_nll = nll_v / w_nll
            out["nll"] = float(mean_nll)
            out["ppl"] = float(math.exp(min(mean_nll, 700.0)))
    return out


# =============================================================================
# 2. 100%-GPU Two-Metric Closed-Form Compiler & Terminal Gain Fit
# =============================================================================


@dataclass
class VocabMetricsV73:
    """Streamed GPU two-metric vocabulary calibration statistics (separable surrogate).

    ``(h_out, p_out)`` parameterizes the Kronecker-separable diagonal-Fisher surrogate
    ``sum_v (0.5 * p_out[v]) ||Delta_E[v]||_{h_out}^2``, which drops the negative-semidefinite
    ``-p_i p_i^T`` softmax covariance term (upper-bounding ``diag(p_i) - p_i p_i^T <= diag(p_i)``)
    and factors token/hidden moments to yield an exact closed-form Weighted Eckart–Young /
    generalized-Sylvester problem. Use ``eval_exact_output_fisher_quadratic_v73`` to evaluate
    the exact unfactored softmax-variance Fisher quadratic ``(1/2N) sum_i Var_{p_i}(Delta_E h_i)``.
    """

    h_out: torch.Tensor  # [d, d] FP64 PSD output hidden second moment (1/N) sum_i h_i h_i^T
    p_out: torch.Tensor  # [V] FP64 nonnegative mean output token probabilities (1/N) sum_i p_i
    h_in: Optional[torch.Tensor] = None  # [d, d] FP64 PSD input-embedding sensitivity metric
    p_in: Optional[torch.Tensor] = None  # [V] FP64 nonnegative input token frequencies
    n_tokens: int = 0


@dataclass
class VocabCompileResultV73:
    """Compiled ``TiedHeadTailVocabV73`` module + computable diagnostic bounds."""

    module: TiedHeadTailVocabV73
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@torch.no_grad()
def eval_exact_output_fisher_quadratic_v73(
    delta_embed: torch.Tensor,
    embed_weight: torch.Tensor,
    hidden_batches: Sequence[torch.Tensor],
    *,
    lm_head_bias: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 512,
    device: Optional[Union[torch.device, str]] = None,
) -> float:
    """Exact streamed output Fisher quadratic ``(1/2N) sum_i Var_{p_i}(delta_embed @ h_i)``.

    Includes the exact softmax-centering term ``diag(p_i) - p_i p_i^T`` (Lean ``pathIntegral``)
    while avoiding ``[M, V]`` logit materialization when ``vocab_chunk_size < V``
    (``O(tok_chunk * vocab_chunk)`` logit buffers, plus caller-provided ``[V, d]`` weights,
    full-shape finiteness checks, and per-batch hidden views; 0 inner ``.item()``, 1 exit ``.tolist()``).
    """
    v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    t_chunk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    if embed_weight.ndim != 2 or tuple(delta_embed.shape) != tuple(embed_weight.shape):
        raise ValueError(
            f"delta_embed {tuple(delta_embed.shape)} must match 2D embed_weight {tuple(embed_weight.shape)}"
        )
    v_sz, d_m = int(embed_weight.shape[0]), int(embed_weight.shape[1])
    if not hidden_batches:
        raise ValueError("hidden_batches must be non-empty")
    dev = embed_weight.device if device is None else torch.device(device)
    ew_dev = embed_weight.detach().to(device=dev)
    de_dev = delta_embed.detach().to(device=dev)
    bt64_dev = None
    if lm_head_bias is not None:
        if lm_head_bias.ndim != 1 or int(lm_head_bias.shape[0]) != v_sz:
            raise ValueError(f"lm_head_bias must have shape ({v_sz},), got {tuple(lm_head_bias.shape)}")
        bt64_dev = lm_head_bias.detach().to(device=dev, dtype=torch.float64)

    fin_t = torch.isfinite(ew_dev).all() & torch.isfinite(de_dev).all()
    if bt64_dev is not None:
        fin_t = fin_t & torch.isfinite(bt64_dev).all()
    var_acc = torch.zeros((), device=dev, dtype=torch.float64)
    n_tok = 0

    with _no_autocast_ctx():
        for h_b in hidden_batches:
            if h_b.ndim < 2 or int(h_b.shape[-1]) != d_m:
                raise ValueError(f"Expected hidden batch [..., {d_m}], got {tuple(h_b.shape)}")
            h_2d = h_b.detach().reshape(-1, d_m).to(device=dev)
            m_b = int(h_2d.shape[0])
            if m_b == 0:
                continue
            n_tok += m_b
            fin_t = fin_t & torch.isfinite(h_2d).all()
            for t0 in range(0, m_b, t_chunk):
                t1 = min(m_b, t0 + t_chunk)
                ht_c = h_2d[t0:t1].to(dtype=ew_dev.dtype)
                hd_c = h_2d[t0:t1].to(dtype=de_dev.dtype)
                m_c = t1 - t0
                max_z = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
                sum_z = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                for v0 in range(0, v_sz, v_chunk):
                    v1 = min(v_sz, v0 + v_chunk)
                    zc = F.linear(ht_c, ew_dev[v0:v1]).to(dtype=torch.float64)
                    if bt64_dev is not None:
                        zc = zc + bt64_dev[v0:v1].unsqueeze(0)
                    fin_t = fin_t & torch.isfinite(zc).all()
                    cm = zc.amax(dim=-1)
                    nm = torch.maximum(max_z, cm)
                    sum_z = sum_z * torch.exp((max_z - nm).clamp(max=0.0)) + torch.exp(
                        (zc - nm.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1)
                    max_z = nm
                lse = max_z + torch.log(sum_z.clamp_min(1e-300))
                mean_u = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                for v0 in range(0, v_sz, v_chunk):
                    v1 = min(v_sz, v0 + v_chunk)
                    zc = F.linear(ht_c, ew_dev[v0:v1]).to(dtype=torch.float64)
                    if bt64_dev is not None:
                        zc = zc + bt64_dev[v0:v1].unsqueeze(0)
                    uc = F.linear(hd_c, de_dev[v0:v1]).to(dtype=torch.float64)
                    p_c = torch.exp((zc - lse.unsqueeze(-1)).clamp(max=0.0))
                    mean_u = mean_u + (p_c * uc).sum(dim=-1, dtype=torch.float64)
                for v0 in range(0, v_sz, v_chunk):
                    v1 = min(v_sz, v0 + v_chunk)
                    zc = F.linear(ht_c, ew_dev[v0:v1]).to(dtype=torch.float64)
                    if bt64_dev is not None:
                        zc = zc + bt64_dev[v0:v1].unsqueeze(0)
                    uc = F.linear(hd_c, de_dev[v0:v1]).to(dtype=torch.float64)
                    p_c = torch.exp((zc - lse.unsqueeze(-1)).clamp(max=0.0))
                    diff_u = uc - mean_u.unsqueeze(-1)
                    var_acc = var_acc + (p_c * diff_u * diff_u).sum(dtype=torch.float64)

    if n_tok == 0:
        raise ValueError("hidden_batches contained 0 tokens")
    ok_f, v_sum = torch.stack((fin_t.to(dtype=torch.float64), var_acc)).tolist()
    if not (ok_f > 0.5 and math.isfinite(float(v_sum))):
        raise ValueError("Non-finite values in eval_exact_output_fisher_quadratic_v73")
    return float(max(0.0, 0.5 * float(v_sum) / float(n_tok)))


@torch.no_grad()
def collect_vocab_metrics_streamed_v73(
    embed_weight: torch.Tensor,
    hidden_batches: Sequence[torch.Tensor],
    *,
    input_id_batches: Optional[Sequence[torch.Tensor]] = None,
    input_grad_batches: Optional[Sequence[torch.Tensor]] = None,
    h_in_metric: Optional[torch.Tensor] = None,
    default_h_in_eye: bool = False,
    lm_head_bias: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 512,
    device: Optional[Union[torch.device, str]] = None,
) -> VocabMetricsV73:
    """Stream separable surrogate ``(H_out [d, d], p_out [V], H_in [d, d], p_in [V])`` 100% on GPU.

    - ``H_out = (1/N) sum_i h_i h_i^T`` (FP64 symmetric PSD hidden second moment).
    - ``p_out[v] = (1/N) sum_i softmax(E h_i + b)[v]`` accumulated via exact 2-pass online softmax
      avoiding ``[N, V]`` logit materialization when ``vocab_chunk_size < V`` (``O(tok_chunk * vocab_chunk
      + d^2 + V)`` accumulators, plus ``[V, d]`` input weights, full-shape finiteness checks, and
      per-batch FP64 hidden/gradient copies; 0 ``.cpu()``, 0 ``nonzero``, 0 ``.item()``, 1 exit ``.tolist()``).
    - ``p_in[v]`` accumulated via ``scatter_add_`` over ``input_id_batches`` (if supplied).
    - ``H_in`` is taken from ``h_in_metric`` (if given), streamed as ``(1/N) sum_i g_i g_i^T`` from
      ``input_grad_batches`` (if given), or set to ``I_d`` if ``default_h_in_eye=True`` and
      ``input_id_batches`` is supplied (otherwise ``None`` so output-only compilation is explicit).
    """
    v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    t_chunk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)
    use_eye_in = _validate_bool(default_h_in_eye, "default_h_in_eye")
    if embed_weight.ndim != 2:
        raise ValueError(f"embed_weight must be 2D [V, d], got {tuple(embed_weight.shape)}")
    v_sz, d_m = int(embed_weight.shape[0]), int(embed_weight.shape[1])
    if v_sz <= 0 or d_m <= 0:
        raise ValueError(f"Invalid embed_weight shape {(v_sz, d_m)}")
    if not hidden_batches:
        raise ValueError("hidden_batches must be non-empty")
    if h_in_metric is not None and input_grad_batches is not None:
        raise ValueError("Pass at most one of h_in_metric and input_grad_batches")

    dev = embed_weight.device if device is None else torch.device(device)
    ew_dev = embed_weight.detach().to(device=dev)
    fin_t = torch.isfinite(ew_dev).all()
    ids_ok = torch.full((), True, device=dev, dtype=torch.bool)
    b64_dev: Optional[torch.Tensor] = None
    if lm_head_bias is not None:
        if lm_head_bias.ndim != 1 or int(lm_head_bias.shape[0]) != v_sz:
            raise ValueError(f"lm_head_bias must have shape ({v_sz},), got {tuple(lm_head_bias.shape)}")
        b64_dev = lm_head_bias.detach().to(device=dev, dtype=torch.float64)
        fin_t = fin_t & torch.isfinite(b64_dev).all()

    h_out_acc = torch.zeros((d_m, d_m), device=dev, dtype=torch.float64)
    p_out_acc = torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    p_in_acc = None if input_id_batches is None else torch.zeros((v_sz,), device=dev, dtype=torch.float64)
    h_in_acc = None if input_grad_batches is None else torch.zeros((d_m, d_m), device=dev, dtype=torch.float64)
    n_tok = 0
    n_grad = 0

    with _no_autocast_ctx():
        for h_b in hidden_batches:
            if h_b.ndim < 2 or int(h_b.shape[-1]) != d_m:
                raise ValueError(f"Expected hidden batch [..., {d_m}], got {tuple(h_b.shape)}")
            h_2d = h_b.detach().reshape(-1, d_m).to(device=dev)
            m_b = int(h_2d.shape[0])
            if m_b == 0:
                continue
            n_tok += m_b
            fin_t = fin_t & torch.isfinite(h_2d).all()
            h64 = h_2d.to(dtype=torch.float64)
            h_out_acc = h_out_acc + (h64.transpose(0, 1) @ h64)

            for t0 in range(0, m_b, t_chunk):
                t1 = min(m_b, t0 + t_chunk)
                ht_c = h_2d[t0:t1].to(dtype=ew_dev.dtype)
                m_c = t1 - t0
                max_z = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
                sum_z = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                for v0 in range(0, v_sz, v_chunk):
                    v1 = min(v_sz, v0 + v_chunk)
                    zc = F.linear(ht_c, ew_dev[v0:v1]).to(dtype=torch.float64)
                    if b64_dev is not None:
                        zc = zc + b64_dev[v0:v1].unsqueeze(0)
                    fin_t = fin_t & torch.isfinite(zc).all()
                    cm = zc.amax(dim=-1)
                    nm = torch.maximum(max_z, cm)
                    sum_z = sum_z * torch.exp((max_z - nm).clamp(max=0.0)) + torch.exp(
                        (zc - nm.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1)
                    max_z = nm
                lse = max_z + torch.log(sum_z.clamp_min(1e-300))
                for v0 in range(0, v_sz, v_chunk):
                    v1 = min(v_sz, v0 + v_chunk)
                    zc = F.linear(ht_c, ew_dev[v0:v1]).to(dtype=torch.float64)
                    if b64_dev is not None:
                        zc = zc + b64_dev[v0:v1].unsqueeze(0)
                    p_c = torch.exp((zc - lse.unsqueeze(-1)).clamp(max=0.0))
                    p_out_acc[v0:v1] = p_out_acc[v0:v1] + p_c.sum(dim=0, dtype=torch.float64)

        if input_id_batches is not None and p_in_acc is not None:
            n_in = 0
            for ids_b in input_id_batches:
                if ids_b.dtype not in (torch.int64, torch.int32, torch.int16):
                    raise TypeError(f"input_id_batches must contain integer tensors, got {ids_b.dtype}")
                flat = ids_b.detach().reshape(-1).to(device=dev, dtype=torch.int64)
                m_i = int(flat.numel())
                if m_i == 0:
                    continue
                in_rng = (flat >= 0) & (flat < v_sz)
                ids_ok = ids_ok & in_rng.all()
                flat_safe = torch.where(in_rng, flat, torch.zeros_like(flat))
                n_in += m_i
                p_in_acc.scatter_add_(0, flat_safe, torch.ones((m_i,), device=dev, dtype=torch.float64))
            if n_in > 0:
                p_in_acc = p_in_acc / float(n_in)

        h_in_out: Optional[torch.Tensor] = None
        if h_in_metric is not None:
            if tuple(h_in_metric.shape) != (d_m, d_m):
                raise ValueError(f"h_in_metric shape {tuple(h_in_metric.shape)} != ({d_m}, {d_m})")
            hm = h_in_metric.detach().to(device=dev, dtype=torch.float64)
            fin_t = fin_t & torch.isfinite(hm).all()
            h_in_out = 0.5 * (hm + hm.transpose(0, 1))
        elif input_grad_batches is not None and h_in_acc is not None:
            for g_b in input_grad_batches:
                if g_b.ndim < 2 or int(g_b.shape[-1]) != d_m:
                    raise ValueError(f"Expected input_grad batch [..., {d_m}], got {tuple(g_b.shape)}")
                g_2d = g_b.detach().reshape(-1, d_m).to(device=dev)
                m_g = int(g_2d.shape[0])
                if m_g == 0:
                    continue
                n_grad += m_g
                fin_t = fin_t & torch.isfinite(g_2d).all()
                g64 = g_2d.to(dtype=torch.float64)
                h_in_acc = h_in_acc + (g64.transpose(0, 1) @ g64)
            if n_grad > 0:
                h_in_out = 0.5 * (h_in_acc + h_in_acc.transpose(0, 1)) / float(n_grad)
        elif use_eye_in and p_in_acc is not None:
            h_in_out = torch.eye(d_m, device=dev, dtype=torch.float64)

    if n_tok == 0:
        raise ValueError("hidden_batches contained 0 tokens")
    ok_fin_f, ok_ids_f = torch.stack((fin_t.to(dtype=torch.float64), ids_ok.to(dtype=torch.float64))).tolist()
    if ok_ids_f <= 0.5:
        raise ValueError(f"input_id_batches contains token IDs outside [0, {v_sz})")
    if ok_fin_f <= 0.5:
        raise ValueError("Non-finite weights, hidden states, gradients, or logits in collect_vocab_metrics_streamed_v73")

    h_out = 0.5 * (h_out_acc + h_out_acc.transpose(0, 1)) / float(n_tok)
    p_out = (p_out_acc / float(n_tok)).clamp_min(0.0)
    return VocabMetricsV73(h_out=h_out, p_out=p_out, h_in=h_in_out, p_in=p_in_acc, n_tokens=int(n_tok))


def _psd_sym_sqrt_and_inv_sqrt_f64(
    mat: torch.Tensor, *, ridge_rel: float = 1e-14
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline FP64 symmetric PSD eigendecomposition returning ``(sqrt, inv_sqrt, evals_psd, ok_psd)``.

    Preserves exact PSD null directions (0 artificial ridge) and returns a 0D device bool
    ``ok_psd`` (0 Python `.item()` extractions; note ``torch.linalg.eigh`` synchronizes on CUDA).
    """
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    ev_max = evals.amax().clamp_min(0.0)
    ev_min_raw = evals.amin()
    ok_psd = torch.isfinite(evals).all() & (ev_min_raw >= -1e-6 * ev_max.clamp_min(1.0))
    floor = (ridge_rel * ev_max).clamp_min(1e-300)
    keep = (ev_max > 0.0) & (evals > floor)
    ev_safe = torch.where(keep, evals, torch.ones_like(evals))
    s_vec = torch.where(keep, torch.sqrt(ev_safe), torch.zeros_like(evals))
    is_vec = torch.where(keep, torch.rsqrt(ev_safe), torch.zeros_like(evals))
    m_sqrt = (evecs * s_vec.unsqueeze(0)) @ evecs.transpose(0, 1)
    m_inv_sqrt = (evecs * is_vec.unsqueeze(0)) @ evecs.transpose(0, 1)
    evals_psd = torch.where(keep, evals, torch.zeros_like(evals))
    return m_sqrt, m_inv_sqrt, evals_psd, ok_psd


def _joint_diag_from_factors_f64(
    f_a: torch.Tensor,
    f_b: torch.Tensor,
    *,
    sv_rel: float = 1e-10,
    metric_rel: float = 1e-24,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Square-root GSVD joint-support simultaneous diagonalization of ``A = F_a^T F_a, B = F_b^T F_b``.

    Works directly on unsquared square-root factors ``[F_a; F_b]`` via thin SVD (avoiding
    condition-number squaring in ``B^T H B`` and guaranteeing ``0 <= lam_a, lam_b <= 1``
    to FP64 orthonormal precision ``~1e-15`` on every active direction; closes ``R2-B1`` & ``R2-B2``!).
    Snaps only FP64 orthogonal-space rounding noise ``<= metric_rel`` (default ``1e-24``, sitting
    cleanly between ``1e-14`` real signal and ``~1e-30`` squared FP64 rounding noise when factors
    are normalized; closes ``R3-B2``!) so near-null directions never amplify roundoff into
    ``ker(H_out)`` or ``ker(H_in)``.

    Returns ``(T, C_a, C_b, lam_a, lam_b, ok_valid)`` where ``C_a = F_a @ T``, ``C_b = F_b @ T``,
    ``C_a^T C_a = diag(lam_a)``, ``C_b^T C_b = diag(lam_b)`` (0 Python `.item()` extractions;
    offline ``eigh`` synchronizes on CUDA per PyTorch docs and ``svd`` is conservatively treated
    as offline non-CUDAGraph-safe).
    """
    p_a, m = int(f_a.shape[0]), int(f_a.shape[1])
    dev = f_a.device
    m_stack = torch.cat((f_a, f_b), dim=0)  # [p_a + q_b, m]
    u_st, s_st, vh_st = torch.linalg.svd(m_stack, full_matrices=False)
    s_max = s_st.amax().clamp_min(0.0)
    keep = (s_max > 0.0) & (s_st > (sv_rel * s_max).clamp_min(1e-300))
    s_safe = torch.where(keep, s_st, torch.ones_like(s_st))
    inv_s = torch.where(keep, 1.0 / s_safe, torch.zeros_like(s_st))

    u_a = u_st[:p_a, :]
    u_b = u_st[p_a:, :]
    u_a_act = torch.where(keep.unsqueeze(0), u_a, torch.zeros_like(u_a))
    u_b_act = torch.where(keep.unsqueeze(0), u_b, torch.zeros_like(u_b))

    k_b = u_b_act.transpose(0, 1) @ u_b_act
    k_b = 0.5 * (k_b + k_b.transpose(0, 1))
    # Strict spectral gap >= 2.0 separates null columns (-2.0) from active columns ([0, 1])!
    k_b_sep = k_b - 2.0 * torch.diag((~keep).to(dtype=torch.float64))
    k_b_sep = 0.5 * (k_b_sep + k_b_sep.transpose(0, 1))
    evals_b, q_b = torch.linalg.eigh(k_b_sep)
    active_col = evals_b > -1.0

    c_a_raw = torch.where(active_col.unsqueeze(0), u_a_act @ q_b, torch.zeros_like(u_a_act))
    c_b_raw = torch.where(active_col.unsqueeze(0), u_b_act @ q_b, torch.zeros_like(u_b_act))
    t_raw = (vh_st.transpose(0, 1) * inv_s.unsqueeze(0)) @ q_b
    t_mat = torch.where(active_col.unsqueeze(0), t_raw, torch.zeros((m, int(evals_b.shape[0])), device=dev, dtype=torch.float64))

    lam_a_raw = (c_a_raw * c_a_raw).sum(dim=0, dtype=torch.float64)
    lam_b_raw = (c_b_raw * c_b_raw).sum(dim=0, dtype=torch.float64)
    act_a = active_col & (lam_a_raw > metric_rel)
    act_b = active_col & (lam_b_raw > metric_rel)
    lam_a = torch.where(act_a, lam_a_raw, torch.zeros_like(lam_a_raw))
    lam_b = torch.where(act_b, lam_b_raw, torch.zeros_like(lam_b_raw))
    c_a = torch.where(act_a.unsqueeze(0), c_a_raw, torch.zeros_like(c_a_raw))
    c_b = torch.where(act_b.unsqueeze(0), c_b_raw, torch.zeros_like(c_b_raw))
    # Keep T non-zero only on columns that retain at least one active metric component
    col_live = act_a | act_b
    t_mat = torch.where(col_live.unsqueeze(0), t_mat, torch.zeros_like(t_mat))
    ok_valid = (
        torch.isfinite(s_st).all()
        & torch.isfinite(evals_b).all()
        & torch.isfinite(t_mat).all()
        & torch.isfinite(c_a).all()
        & torch.isfinite(c_b).all()
    )
    return t_mat, c_a, c_b, lam_a, lam_b, ok_valid


def _joint_simultaneous_diag_psd_pair_f64(
    a_psd: torch.Tensor,
    b_psd: torch.Tensor,
    *,
    ridge_rel: float = 1e-14,
    metric_rel: float = 1e-24,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Square-root GSVD joint-support simultaneous diagonalization of two PSD matrices ``(A, B)``."""
    f_a, _, _, ok_a = _psd_sym_sqrt_and_inv_sqrt_f64(a_psd, ridge_rel=ridge_rel)
    f_b, _, _, ok_b = _psd_sym_sqrt_and_inv_sqrt_f64(b_psd, ridge_rel=ridge_rel)
    t_mat, _, _, lam_a, lam_b, ok_pair = _joint_diag_from_factors_f64(
        f_a, f_b, sv_rel=1e-10, metric_rel=metric_rel
    )
    return t_mat, lam_a, lam_b, ok_a & ok_b & ok_pair


@torch.no_grad()
def _reconstructed_norm_stats_f64(
    u_codes: torch.Tensor,
    b_hat: torch.Tensor,
    *,
    row_chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact ``(||U B_hat^T||_F^2, max_i ||u_i B_hat^T||_2^2)`` in ``O(n r^2 + d r^2)`` (0 ``[n, d]`` allocs)."""
    n_rows, r = int(u_codes.shape[0]), int(u_codes.shape[1])
    dev = u_codes.device
    zero_s = torch.zeros((), device=dev, dtype=torch.float64)
    if n_rows == 0 or r == 0:
        return zero_s, zero_s
    b_gram = b_hat.transpose(0, 1) @ b_hat  # [r, r]
    frob_sq = zero_s.clone()
    max_row_sq = zero_s.clone()
    for i0 in range(0, n_rows, row_chunk):
        i1 = min(n_rows, i0 + row_chunk)
        uc = u_codes[i0:i1]
        row_sq = ((uc @ b_gram) * uc).sum(dim=-1, dtype=torch.float64).clamp_min(0.0)
        frob_sq = frob_sq + row_sq.sum(dtype=torch.float64)
        max_row_sq = torch.maximum(max_row_sq, row_sq.amax())
    return frob_sq, max_row_sq


@torch.no_grad()
def _reconstructed_frob_sq_f64(
    u_codes: torch.Tensor,
    b_hat: torch.Tensor,
    *,
    row_chunk: int = 16384,
) -> torch.Tensor:
    """Exact ``||U B_hat^T||_F^2 = trace((U^T U)(B_hat^T B_hat))`` in ``O(n r^2 + d r^2)`` (0 ``[n, d]`` allocs)."""
    return _reconstructed_norm_stats_f64(u_codes, b_hat, row_chunk=row_chunk)[0]


@torch.no_grad()
def _orthogonal_proj_candidate_f64(
    e_rows: torch.Tensor,
    alpha_w: torch.Tensor,
    beta_w: torch.Tensor,
    b_mat: torch.Tensor,
    h_out_sqrt: torch.Tensor,
    h_in_sqrt: torch.Tensor,
    *,
    row_chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Guaranteed non-expansive Pythagorean orthogonal projection onto ``col(b_mat)`` (closes ``R5-B3``!).

    Constructs an orthonormal column basis ``Q`` (``Q^T Q <= I_r``) via thin SVD of column-normalized
    ``b_mat`` and sets ``U_orth = E Q``. By Pythagoras, EVERY reconstructed row satisfies
    ``||u_i Q^T||_2 <= ||e_i||_2`` and ``||U Q^T||_F <= ||E||_F`` identically on ALL inputs,
    providing a mathematically guaranteed stable fallback whenever an unregularized weighted
    U-step amplifies weakly constrained or nullspace directions.
    """
    n_rows, d_m = int(e_rows.shape[0]), int(e_rows.shape[1])
    r = int(b_mat.shape[1])
    dev = e_rows.device
    ok_true = torch.full((), True, device=dev, dtype=torch.bool)
    if r == 0 or n_rows == 0:
        res_z = torch.empty((n_rows,), device=dev, dtype=torch.float64)
        for i0 in range(0, n_rows, row_chunk):
            i1 = min(n_rows, i0 + row_chunk)
            ec = e_rows[i0:i1].to(dtype=torch.float64)
            eo = ec @ h_out_sqrt
            ei = ec @ h_in_sqrt
            res_z[i0:i1] = alpha_w[i0:i1] * (eo * eo).sum(dim=-1) + beta_w[i0:i1] * (ei * ei).sum(dim=-1)
        return (
            torch.zeros((d_m, r), device=dev, dtype=torch.float64),
            torch.zeros((n_rows, r), device=dev, dtype=torch.float64),
            res_z,
            torch.zeros((r,), device=dev, dtype=torch.float64),
            torch.zeros((r,), device=dev, dtype=torch.float64),
            ok_true,
        )

    col_n = torch.linalg.vector_norm(b_mat, dim=0)
    col_ok = col_n > 0.0
    col_safe = torch.where(col_ok, col_n, torch.ones_like(col_n))
    b_norm = torch.where(col_ok.unsqueeze(0), b_mat / col_safe.unsqueeze(0), torch.zeros_like(b_mat))
    u_q, s_q, _ = torch.linalg.svd(b_norm, full_matrices=False)
    s_max = s_q.amax().clamp_min(0.0)
    keep = (s_max > 0.0) & (s_q > (1e-12 * s_max).clamp_min(1e-300))
    q_mat = torch.where(keep.unsqueeze(0), u_q, torch.zeros_like(u_q))  # [d, r], Q^T Q = diag(keep) <= I

    u_orth = torch.empty((n_rows, r), device=dev, dtype=torch.float64)
    residuals = torch.empty((n_rows,), device=dev, dtype=torch.float64)
    for i0 in range(0, n_rows, row_chunk):
        i1 = min(n_rows, i0 + row_chunk)
        ec = e_rows[i0:i1].to(dtype=torch.float64)
        uc = ec @ q_mat
        u_orth[i0:i1] = uc
        diff = ec - uc @ q_mat.transpose(0, 1)
        do = diff @ h_out_sqrt
        di = diff @ h_in_sqrt
        residuals[i0:i1] = (
            alpha_w[i0:i1] * (do * do).sum(dim=-1, dtype=torch.float64)
            + beta_w[i0:i1] * (di * di).sum(dim=-1, dtype=torch.float64)
        ).clamp_min(0.0)

    hq_out = h_out_sqrt @ q_mat
    hq_in = h_in_sqrt @ q_mat
    lam_out = (hq_out * hq_out).sum(dim=0, dtype=torch.float64)
    lam_in = (hq_in * hq_in).sum(dim=0, dtype=torch.float64)
    ok_q = torch.isfinite(s_q).all() & torch.isfinite(q_mat).all() & torch.isfinite(u_orth).all()
    return q_mat, u_orth, residuals, lam_out, lam_in, ok_q


@torch.no_grad()
def _two_metric_u_step_and_residuals_f64(
    e_rows: torch.Tensor,
    alpha_w: torch.Tensor,
    beta_w: torch.Tensor,
    b_mat: torch.Tensor,
    h_out: torch.Tensor,
    h_in: torch.Tensor,
    h_out_sqrt: torch.Tensor,
    h_in_sqrt: torch.Tensor,
    *,
    h_out_proj: Optional[torch.Tensor] = None,
    h_in_proj: Optional[torch.Tensor] = None,
    row_chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form two-metric U-step via scale-invariant square-root GSVD (0 per-token inversions!).

    Normalizes metric square-root factors internally before GSVD (guaranteeing exact invariance
    to ``(H_in * c, lambda_in / c)``; closes ``R3-B2``!), gates inactive metrics per subproblem
    with orthogonal range projection (retaining exact minimum-norm single-metric solutions with
    zero nullspace leakage; closes ``R3-B1``!), and normalizes non-zero basis columns so
    arbitrarily scaled basis columns (e.g. ``diag(1, 1e-8)``) never lose precision.
    """
    n_rows, d_m = int(e_rows.shape[0]), int(e_rows.shape[1])
    r = int(b_mat.shape[1])
    dev = e_rows.device
    ok_true = torch.full((), True, device=dev, dtype=torch.bool)
    if r == 0 or n_rows == 0:
        res_z = torch.empty((n_rows,), device=dev, dtype=torch.float64)
        for i0 in range(0, n_rows, row_chunk):
            i1 = min(n_rows, i0 + row_chunk)
            ec = e_rows[i0:i1].to(dtype=torch.float64)
            eo = ec @ h_out_sqrt
            ei = ec @ h_in_sqrt
            res_z[i0:i1] = alpha_w[i0:i1] * (eo * eo).sum(dim=-1) + beta_w[i0:i1] * (ei * ei).sum(dim=-1)
        return (
            torch.zeros((d_m, r), device=dev, dtype=torch.float64),
            torch.zeros((n_rows, r), device=dev, dtype=torch.float64),
            res_z,
            torch.zeros((r,), device=dev, dtype=torch.float64),
            torch.zeros((r,), device=dev, dtype=torch.float64),
            ok_true,
        )

    # Determine active metrics on THIS subproblem & normalize metric factor scales before GSVD (R3-B1 & R3-B2!)
    s_o = torch.linalg.matrix_norm(h_out_sqrt)
    s_i = torch.linalg.matrix_norm(h_in_sqrt)
    sub_act_out = (alpha_w.sum(dtype=torch.float64) > 0.0) & (s_o > 0.0)
    sub_act_in = (beta_w.sum(dtype=torch.float64) > 0.0) & (s_i > 0.0)
    sub_only_out = sub_act_out & (~sub_act_in)
    sub_only_in = sub_act_in & (~sub_act_out)
    sub_any = sub_act_out | sub_act_in

    b_eff = b_mat
    if h_out_proj is not None:
        b_eff = torch.where(sub_only_out, h_out_proj @ b_mat, b_eff)
    if h_in_proj is not None:
        b_eff = torch.where(sub_only_in, h_in_proj @ b_mat, b_eff)
    b_eff = torch.where(sub_any, b_eff, torch.zeros_like(b_mat))

    # Column-normalize b_eff first so column scaling cannot squash valid directions below sv_rel!
    col_n = torch.linalg.vector_norm(b_eff, dim=0)
    col_ok = col_n > 0.0
    col_safe = torch.where(col_ok, col_n, torch.ones_like(col_n))
    b_norm = torch.where(col_ok.unsqueeze(0), b_eff / col_safe.unsqueeze(0), torch.zeros_like(b_eff))

    ho_unit = torch.where(sub_act_out, h_out_sqrt / s_o.clamp_min(1e-300), torch.zeros_like(h_out_sqrt))
    hi_unit = torch.where(sub_act_in, h_in_sqrt / s_i.clamp_min(1e-300), torch.zeros_like(h_in_sqrt))
    f_out = ho_unit @ b_norm  # [d, r]
    f_in = hi_unit @ b_norm  # [d, r]
    t_b, c_out, c_in, lam_out_hat, lam_in_hat, ok_b = _joint_diag_from_factors_f64(
        f_out, f_in, sv_rel=1e-10, metric_rel=1e-24
    )
    b_hat = b_norm @ t_b  # [d, r]
    lam_out = torch.where(sub_act_out, lam_out_hat * (s_o * s_o), torch.zeros_like(lam_out_hat))
    lam_in = torch.where(sub_act_in, lam_in_hat * (s_i * s_i), torch.zeros_like(lam_in_hat))

    # Exact projections via orthonormal SVD factors C_out = (H_out^{1/2}/s_o) B_hat, C_in = (H_in^{1/2}/s_i) B_hat!
    hb_out = torch.where(sub_act_out, (h_out_sqrt @ c_out) * s_o, torch.zeros((d_m, r), device=dev, dtype=torch.float64))
    hb_in = torch.where(sub_act_in, (h_in_sqrt @ c_in) * s_i, torch.zeros((d_m, r), device=dev, dtype=torch.float64))
    u_opt = torch.empty((n_rows, r), device=dev, dtype=torch.float64)
    residuals = torch.empty((n_rows,), device=dev, dtype=torch.float64)

    for i0 in range(0, n_rows, row_chunk):
        i1 = min(n_rows, i0 + row_chunk)
        ec = e_rows[i0:i1].to(dtype=torch.float64)
        ac = alpha_w[i0:i1].unsqueeze(-1)  # [c, 1]
        bc = beta_w[i0:i1].unsqueeze(-1)  # [c, 1]
        rhs = ac * (ec @ hb_out) + bc * (ec @ hb_in)  # [c, r]
        denom_raw = ac * lam_out.unsqueeze(0) + bc * lam_in.unsqueeze(0)  # [c, r]
        uc = torch.where(denom_raw > 1e-300, rhs / denom_raw.clamp_min(1e-300), torch.zeros_like(rhs))
        u_opt[i0:i1] = uc
        diff = ec - uc @ b_hat.transpose(0, 1)
        do = diff @ h_out_sqrt
        di = diff @ h_in_sqrt
        residuals[i0:i1] = (
            alpha_w[i0:i1] * (do * do).sum(dim=-1, dtype=torch.float64)
            + beta_w[i0:i1] * (di * di).sum(dim=-1, dtype=torch.float64)
        ).clamp_min(0.0)

    return b_hat, u_opt, residuals, lam_out, lam_in, ok_b


@torch.no_grad()
def _two_metric_b_step_sylvester_f64(
    e_rows: torch.Tensor,
    u_codes: torch.Tensor,
    alpha_w: torch.Tensor,
    beta_w: torch.Tensor,
    h_out: torch.Tensor,
    h_in: torch.Tensor,
    c_mat: torch.Tensor,
    gamma_out: torch.Tensor,
    gamma_in: torch.Tensor,
    *,
    h_out_sqrt: Optional[torch.Tensor] = None,
    h_in_sqrt: Optional[torch.Tensor] = None,
    c_ho: Optional[torch.Tensor] = None,
    c_hi: Optional[torch.Tensor] = None,
    h_out_proj: Optional[torch.Tensor] = None,
    h_in_proj: Optional[torch.Tensor] = None,
    row_chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form two-metric B-step via scale-invariant column-wise minimum-norm Sylvester solve.

    Solves ``H_out B S_out + H_in B S_in = H_out P_out + H_in P_in`` on the joint supports
    ``range(H_out + H_in)`` and ``range(S_out + S_in)`` without forming any ``(dr) x (dr)``
    Kronecker matrix, trace-normalizing ``(S_out, S_in)`` before GSVD (scale-invariant to
    arbitrary weight ratios; ``R3-B2``), and solving purely single-metric code columns via
    exact orthogonal range projection (eliminating oblique nullspace amplification; ``R3-B1``).
    """
    n_rows, d_m = int(e_rows.shape[0]), int(e_rows.shape[1])
    r = int(u_codes.shape[1])
    dev = e_rows.device

    # Column-normalize u_codes before forming S_out, S_in so scaled columns (e.g. 1e-8) keep full precision!
    u_col_n = torch.linalg.vector_norm(u_codes, dim=0)
    u_col_ok = u_col_n > 0.0
    u_inv_n = torch.where(u_col_ok, 1.0 / torch.where(u_col_ok, u_col_n, torch.ones_like(u_col_n)), torch.zeros_like(u_col_n))

    s_out = torch.zeros((r, r), device=dev, dtype=torch.float64)
    s_in = torch.zeros((r, r), device=dev, dtype=torch.float64)
    p_out = torch.zeros((d_m, r), device=dev, dtype=torch.float64)
    p_in = torch.zeros((d_m, r), device=dev, dtype=torch.float64)

    for i0 in range(0, n_rows, row_chunk):
        i1 = min(n_rows, i0 + row_chunk)
        ec = e_rows[i0:i1].to(dtype=torch.float64)
        uc = u_codes[i0:i1] * u_inv_n.unsqueeze(0)
        ac = alpha_w[i0:i1].unsqueeze(-1)
        bc = beta_w[i0:i1].unsqueeze(-1)
        ua = uc * ac
        ub = uc * bc
        s_out = s_out + uc.transpose(0, 1) @ ua
        s_in = s_in + uc.transpose(0, 1) @ ub
        p_out = p_out + ec.transpose(0, 1) @ ua
        p_in = p_in + ec.transpose(0, 1) @ ub

    # Scale-invariant normalization of (S_out, S_in) before GSVD (closes R3-B2!)
    ma = torch.trace(s_out).clamp_min(0.0)
    mb = torch.trace(s_in).clamp_min(0.0)
    has_ma = ma > 0.0
    has_mb = mb > 0.0
    s_out_n = torch.where(has_ma, s_out / ma.clamp_min(1e-300), torch.zeros_like(s_out))
    s_in_n = torch.where(has_mb, s_in / mb.clamp_min(1e-300), torch.zeros_like(s_in))
    t_s, rho_out_hat, rho_in_hat, ok_s = _joint_simultaneous_diag_psd_pair_f64(
        s_out_n, s_in_n, ridge_rel=1e-14, metric_rel=1e-24
    )
    rho_out = torch.where(has_ma, rho_out_hat * ma, torch.zeros_like(rho_out_hat))
    rho_in = torch.where(has_mb, rho_in_hat * mb, torch.zeros_like(rho_in_hat))

    p_out_ts = p_out @ t_s
    p_in_ts = p_in @ t_s
    if h_out_sqrt is not None and c_ho is not None:
        lhs_out = c_ho.transpose(0, 1) @ (h_out_sqrt @ p_out_ts)
    else:
        lhs_out = c_mat.transpose(0, 1) @ (h_out @ p_out_ts)
    if h_in_sqrt is not None and c_hi is not None:
        lhs_in = c_hi.transpose(0, 1) @ (h_in_sqrt @ p_in_ts)
    else:
        lhs_in = c_mat.transpose(0, 1) @ (h_in @ p_in_ts)

    rhs_out = lhs_out * ((gamma_out > 0.0).unsqueeze(1) & (rho_out > 0.0).unsqueeze(0)).to(dtype=torch.float64)
    rhs_in = lhs_in * ((gamma_in > 0.0).unsqueeze(1) & (rho_in > 0.0).unsqueeze(0)).to(dtype=torch.float64)
    rhs_tilde = rhs_out + rhs_in
    denom = gamma_out.unsqueeze(1) * rho_out.unsqueeze(0) + gamma_in.unsqueeze(1) * rho_in.unsqueeze(0)
    b_tilde = torch.where(denom > 1e-300, rhs_tilde / denom.clamp_min(1e-300), torch.zeros_like(rhs_tilde))
    z_col = c_mat @ b_tilde

    # Exact minimum-norm orthogonal range projection on single-metric code columns (closes R3-B1!)
    if h_out_proj is not None:
        only_out_col = (rho_out > 0.0) & (rho_in <= 0.0)
        z_out_only = (h_out_proj @ p_out_ts) / rho_out.clamp_min(1e-300).unsqueeze(0)
        z_col = torch.where(only_out_col.unsqueeze(0), z_out_only, z_col)
    if h_in_proj is not None:
        only_in_col = (rho_in > 0.0) & (rho_out <= 0.0)
        z_in_only = (h_in_proj @ p_in_ts) / rho_in.clamp_min(1e-300).unsqueeze(0)
        z_col = torch.where(only_in_col.unsqueeze(0), z_in_only, z_col)

    b_n = z_col @ t_s.transpose(0, 1)
    b_out = b_n * u_inv_n.unsqueeze(0)
    return b_out, ok_s & torch.isfinite(b_out).all()


@torch.no_grad()
def _weighted_ey_init_basis_f64(
    e_rows: torch.Tensor,
    alpha_w: torch.Tensor,
    beta_w: torch.Tensor,
    h_out: torch.Tensor,
    h_in: torch.Tensor,
    r: int,
    *,
    row_chunk: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline streamed GPU Weighted Eckart–Young init (exact global optimum when single-metric; Lean ``weightedEY``)."""
    n_rows, d_m = int(e_rows.shape[0]), int(e_rows.shape[1])
    dev = e_rows.device
    zero_s = torch.zeros((), device=dev, dtype=torch.float64)
    ok_true = torch.full((), True, device=dev, dtype=torch.bool)
    if n_rows == 0:
        return torch.empty((d_m, r), device=dev, dtype=torch.float64), zero_s, ok_true

    sum_a = alpha_w.sum(dtype=torch.float64)
    sum_b = beta_w.sum(dtype=torch.float64)
    tr_out = torch.trace(h_out).clamp_min(0.0)
    tr_in = torch.trace(h_in).clamp_min(0.0)
    use_b = (sum_b > 0.0) & (tr_in > 0.0)
    s_ab = (sum_a + sum_b).clamp_min(1e-300)
    tr_sum = (tr_out + tr_in).clamp_min(1e-300)
    h_eff = torch.where(use_b, (sum_a / s_ab) * h_out + (sum_b / s_ab) * h_in, h_out)
    w_tok = torch.where(
        use_b,
        (tr_out / tr_sum) * alpha_w + (tr_in / tr_sum) * beta_w,
        alpha_w,
    )
    r_eff, r_eff_inv, _, ok_eff = _psd_sym_sqrt_and_inv_sqrt_f64(h_eff, ridge_rel=1e-14)
    gram = torch.zeros((d_m, d_m), device=dev, dtype=torch.float64)
    for i0 in range(0, n_rows, row_chunk):
        i1 = min(n_rows, i0 + row_chunk)
        ec = e_rows[i0:i1].to(dtype=torch.float64) @ r_eff  # [c, d]
        ew = ec * torch.sqrt(w_tok[i0:i1].clamp_min(0.0)).unsqueeze(-1)
        gram = gram + ew.transpose(0, 1) @ ew
    gram = 0.5 * (gram + gram.transpose(0, 1))
    if r == 0:
        # Exact rank-0 discarded spectrum sum == tr(gram) (closes N1!)
        return (
            torch.empty((d_m, 0), device=dev, dtype=torch.float64),
            torch.trace(gram).clamp_min(0.0),
            ok_eff & torch.isfinite(gram).all(),
        )
    evals, evecs = torch.linalg.eigh(gram)
    v_top = evecs[:, d_m - r :].flip(dims=(1,))  # [d, r]
    tail_ev_sum = evals[: d_m - r].clamp_min(0.0).sum(dtype=torch.float64) if r < d_m else zero_s
    b0 = r_eff_inv @ v_top
    return b0, tail_ev_sum, ok_eff & torch.isfinite(evals).all()


def _balance_tail_factors_f64(
    b_hat: torch.Tensor,
    u_mid: torch.Tensor,
    u_far: torch.Tensor,
    r_far: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gauge-invariant per-column geometric-mean scale balancing before FP16/BF16 export (closes ``B2``)."""
    rm = int(b_hat.shape[1])
    if rm == 0:
        return b_hat, u_mid, u_far
    max_b = b_hat.abs().amax(dim=0)
    max_u = torch.zeros((rm,), device=b_hat.device, dtype=torch.float64)
    if int(u_mid.shape[0]) > 0:
        max_u = torch.maximum(max_u, u_mid.abs().amax(dim=0))
    if int(u_far.shape[0]) > 0 and r_far > 0:
        max_u_far = u_far.abs().amax(dim=0)
        max_u = torch.cat((torch.maximum(max_u[:r_far], max_u_far), max_u[r_far:]), dim=0)
    active = (max_b > 0.0) & (max_u > 0.0)
    scale = torch.where(
        active,
        torch.sqrt(max_b.clamp_min(1e-300) / max_u.clamp_min(1e-300)),
        torch.ones_like(max_b),
    )
    b_bal = torch.where(active.unsqueeze(0), b_hat / scale.unsqueeze(0), torch.zeros_like(b_hat))
    u_mid_bal = (
        torch.where(active.unsqueeze(0), u_mid * scale.unsqueeze(0), torch.zeros_like(u_mid))
        if int(u_mid.shape[0]) > 0
        else u_mid
    )
    if int(u_far.shape[0]) > 0 and r_far > 0:
        u_far_bal = torch.where(active[:r_far].unsqueeze(0), u_far * scale[:r_far].unsqueeze(0), torch.zeros_like(u_far))
    else:
        u_far_bal = u_far
    return b_bal, u_mid_bal, u_far_bal


@torch.no_grad()
def _eval_deployed_tensors_two_metric_loss_f64(
    e_head_dt: Optional[torch.Tensor],
    b_tail_dt: Optional[torch.Tensor],
    u_mid_dt: Optional[torch.Tensor],
    u_far_dt: Optional[torch.Tensor],
    perm: torch.Tensor,
    v_head: int,
    v_mid: int,
    v_far: int,
    r_mid: int,
    r_far: int,
    e_dev: torch.Tensor,
    alpha_all: torch.Tensor,
    beta_all: torch.Tensor,
    h_out_sqrt: torch.Tensor,
    h_in_sqrt: torch.Tensor,
    *,
    row_chunk: int = 16384,
) -> torch.Tensor:
    """Exact chunked post-cast deployed two-metric loss directly from storage-dtype tensors (0 RNG, 0 syncs)."""
    dev = e_dev.device
    d_m = int(e_dev.shape[1])
    loss_acc = torch.zeros((), device=dev, dtype=torch.float64)

    # 1. Head rows
    if v_head > 0 and e_head_dt is not None:
        for s0 in range(0, v_head, row_chunk):
            s1 = min(v_head, s0 + row_chunk)
            ids_c = perm[s0:s1]
            diff = e_dev.index_select(0, ids_c).to(dtype=torch.float64) - e_head_dt[s0:s1].to(dtype=torch.float64)
            do = diff @ h_out_sqrt
            di = diff @ h_in_sqrt
            loss_acc = loss_acc + (
                alpha_all.index_select(0, ids_c) * (do * do).sum(dim=-1, dtype=torch.float64)
                + beta_all.index_select(0, ids_c) * (di * di).sum(dim=-1, dtype=torch.float64)
            ).sum(dtype=torch.float64)

    # 2. Mid-tail rows
    mid_off = v_head
    bt_dep = b_tail_dt if ((v_mid + v_far) > 0 and r_mid > 0 and b_tail_dt is not None) else None
    for i0 in range(0, v_mid, row_chunk):
        i1 = min(v_mid, i0 + row_chunk)
        ids_c = perm[mid_off + i0 : mid_off + i1]
        if bt_dep is not None and u_mid_dt is not None:
            rec = F.linear(u_mid_dt[i0:i1], bt_dep).to(dtype=torch.float64)
        else:
            rec = torch.zeros((i1 - i0, d_m), device=dev, dtype=torch.float64)
        diff = e_dev.index_select(0, ids_c).to(dtype=torch.float64) - rec
        do = diff @ h_out_sqrt
        di = diff @ h_in_sqrt
        loss_acc = loss_acc + (
            alpha_all.index_select(0, ids_c) * (do * do).sum(dim=-1, dtype=torch.float64)
            + beta_all.index_select(0, ids_c) * (di * di).sum(dim=-1, dtype=torch.float64)
        ).sum(dtype=torch.float64)

    # 3. Far-tail rows
    far_off = v_head + v_mid
    bt_far = None if (bt_dep is None or r_far == 0) else bt_dep[:, :r_far]
    for i0 in range(0, v_far, row_chunk):
        i1 = min(v_far, i0 + row_chunk)
        ids_c = perm[far_off + i0 : far_off + i1]
        if bt_far is not None and u_far_dt is not None:
            rec = F.linear(u_far_dt[i0:i1], bt_far).to(dtype=torch.float64)
        else:
            rec = torch.zeros((i1 - i0, d_m), device=dev, dtype=torch.float64)
        diff = e_dev.index_select(0, ids_c).to(dtype=torch.float64) - rec
        do = diff @ h_out_sqrt
        di = diff @ h_in_sqrt
        loss_acc = loss_acc + (
            alpha_all.index_select(0, ids_c) * (do * do).sum(dim=-1, dtype=torch.float64)
            + beta_all.index_select(0, ids_c) * (di * di).sum(dim=-1, dtype=torch.float64)
        ).sum(dtype=torch.float64)

    return loss_acc


@torch.no_grad()
def _eval_deployed_two_metric_loss_f64(
    mod: TiedHeadTailVocabV73,
    e_dev: torch.Tensor,
    alpha_all: torch.Tensor,
    beta_all: torch.Tensor,
    h_out_sqrt: torch.Tensor,
    h_in_sqrt: torch.Tensor,
    *,
    row_chunk: int = 16384,
) -> torch.Tensor:
    """Exact chunked post-cast deployed two-metric loss using ``mod``'s actual storage-dtype parameters."""
    return _eval_deployed_tensors_two_metric_loss_f64(
        mod.e_head.detach() if mod.v_head > 0 else None,
        mod.b_tail.detach() if (mod.v_tail > 0 and mod.r_mid > 0) else None,
        mod.u_mid.detach() if (mod.v_mid > 0 and mod.r_mid > 0) else None,
        mod.u_far.detach() if (mod.v_far > 0 and mod.r_far > 0) else None,
        mod.perm,
        mod.v_head,
        mod.v_mid,
        mod.v_far,
        mod.r_mid,
        mod.r_far,
        e_dev,
        alpha_all,
        beta_all,
        h_out_sqrt,
        h_in_sqrt,
        row_chunk=row_chunk,
    )


@torch.no_grad()
def compile_tied_head_tail_vocab_v73(
    embed_weight: torch.Tensor,
    metrics: VocabMetricsV73,
    *,
    v_head: int,
    r_mid: int,
    v_mid: Optional[int] = None,
    r_far: int = 0,
    lambda_in: float = 1.0,
    weight_floor_rel: float = 1e-8,
    als_iters: int = 3,
    row_chunk: int = 16384,
    lm_head_bias: Optional[torch.Tensor] = None,
    target_dtype: Optional[torch.dtype] = None,
) -> VocabCompileResultV73:
    """Offline 100%-GPU closed-form two-metric compiler for ``TiedHeadTailVocabV73``.

    Minimizes the separable two-metric quadratic objective
      ``sum_v alpha_v ||E_comp[v] - E[v]||_{H_out}^2 + beta_v ||E_comp[v] - E[v]||_{H_in}^2``
    with ``alpha_v = 0.5*p_out[v] + eps``, ``beta_v = 0.5*lambda_in*p_in[v]`` using square-root
    GSVD on the combined support ``range(H_out + H_in)`` (preserving informative ``H_in``
    directions in ``ker(H_out)`` while suppressing near-null numerical blowups):
      1. Global rank-``r_mid`` fit via Weighted Eckart–Young + joint-support Sylvester ALS.
      2. Residual-selected ``V_head`` exception split — globally optimal conditional on the fixed
         basis (Lean ``fixedHead`` + ``cutoff`` ``tau``; greedy sorting + tail refit does not
         certify global ``jointHead`` optimality across all head subsets without an ``hbest``
         certificate).
      3. Monotone 3-candidate tail refit comparing complete incumbent tuples
         ``(fixed_head_incumbent, warm_start_als, fresh_ey_als)`` with per-subproblem
         active-metric gating, strict original-embedding Frobenius/per-row stability
         ceilings (with guaranteed non-expansive Pythagorean orthogonal-projection
         fallback whenever an unregularized U-step exceeds stability ceilings), and
         strict lexicographic stability precedence across candidates.
      4. Optional matched-cost nested two-tier split using exact streamed far-minus-full
         marginal savings (exact optimal mid/far row selection conditional on the heuristic
         descending-energy basis column ordering for BOTH metric-diagonalized and orthogonal
         fallback bases).
      5. Gauge-invariant geometric-mean scale balancing and contiguous parameter-layout cast
         to ``target_dtype``, enforcing parameter finiteness, deployed reconstruction finiteness,
         strict original-embedding stability ceilings (with atomic device-side fallback to
         the stable same-head pre-ALS incumbent or guaranteed non-expansive Pythagorean
         orthogonal packed candidate via ``set_permutation``), and baseline embedding energy.

    Zero ``O(V^2)`` matrices, zero per-token inversions, zero ``.cpu()``, zero ``aten::nonzero``,
    and zero Python ``.item()`` scalar reads in inner loops (1 single batched ``.tolist()`` readout
    at exit; offline compile-time ``torch.linalg.eigh`` synchronizes on CUDA per PyTorch docs
    and ``torch.linalg.svd`` is conservatively treated as offline non-CUDAGraph-safe, whereas
    runtime hot paths ``embed``/``lm_head``/``lm_head_packed`` have 0 ``eigh``/``svd`` and 0 host
    syncs). Auxiliary compile memory includes ``[V, d]`` inputs and ``[V_tail, r_mid]`` codes.
    """
    if embed_weight.ndim != 2:
        raise ValueError(f"embed_weight must be 2D [V, d], got {tuple(embed_weight.shape)}")
    v_sz, d_m = int(embed_weight.shape[0]), int(embed_weight.shape[1])
    vh = _validate_int(v_head, "v_head", min_val=0, max_val=v_sz)
    vt = v_sz - vh
    rm = _validate_int(r_mid, "r_mid", min_val=0, max_val=d_m)
    if v_mid is None:
        vm, vf, rf = vt, 0, 0
    else:
        vm = _validate_int(v_mid, "v_mid", min_val=0, max_val=vt)
        vf = vt - vm
        rf = _validate_int(r_far, "r_far", min_val=0, max_val=rm)
        if vf == 0:
            rf = 0
    if vt == 0:
        rm, rf = 0, 0
    if rm == 0:
        rf = 0
    if vm == 0 and vf > 0 and rf < rm:
        raise ValueError(
            f"When v_mid=0 and v_far={vf} > 0, r_far ({rf}) must equal r_mid ({rm}); "
            "use single-tier (v_mid=None) instead"
        )
    lam_in = _validate_float(lambda_in, "lambda_in", min_val=0.0)
    w_floor_rel = _validate_float(weight_floor_rel, "weight_floor_rel", min_val=0.0)
    n_als = _validate_int(als_iters, "als_iters", min_val=0)
    r_chk = _validate_int(row_chunk, "row_chunk", min_val=1)

    if tuple(metrics.h_out.shape) != (d_m, d_m):
        raise ValueError(f"metrics.h_out shape {tuple(metrics.h_out.shape)} != ({d_m}, {d_m})")
    if tuple(metrics.p_out.shape) != (v_sz,):
        raise ValueError(f"metrics.p_out shape {tuple(metrics.p_out.shape)} != ({v_sz},)")
    if lm_head_bias is not None and (lm_head_bias.ndim != 1 or int(lm_head_bias.shape[0]) != v_sz):
        raise ValueError(f"lm_head_bias must have shape ({v_sz},), got {tuple(lm_head_bias.shape)}")
    use_in = (lam_in > 0.0) and (metrics.h_in is not None) and (metrics.p_in is not None)
    if use_in:
        assert metrics.h_in is not None and metrics.p_in is not None
        if tuple(metrics.h_in.shape) != (d_m, d_m) or tuple(metrics.p_in.shape) != (v_sz,):
            raise ValueError("metrics.h_in / metrics.p_in shape mismatch")

    dev = embed_weight.device
    out_dt = embed_weight.dtype if target_dtype is None else target_dtype
    if not out_dt.is_floating_point:
        raise TypeError(f"target_dtype must be floating-point, got {out_dt}")

    with _no_autocast_ctx():
        e_dev = embed_weight.detach().to(device=dev)
        b_in_dev = None if lm_head_bias is None else lm_head_bias.detach().to(device=dev)
        h_out_raw = metrics.h_out.detach().to(device=dev, dtype=torch.float64)
        p_out = metrics.p_out.detach().to(device=dev, dtype=torch.float64)

        inputs_ok = torch.isfinite(e_dev).all() & torch.isfinite(h_out_raw).all() & torch.isfinite(p_out).all()
        if b_in_dev is not None:
            inputs_ok = inputs_ok & torch.isfinite(b_in_dev).all()
        weights_nonneg = (p_out >= 0.0).all()

        if use_in:
            assert metrics.h_in is not None and metrics.p_in is not None
            h_in_raw = metrics.h_in.detach().to(device=dev, dtype=torch.float64)
            p_in = metrics.p_in.detach().to(device=dev, dtype=torch.float64)
            inputs_ok = inputs_ok & torch.isfinite(h_in_raw).all() & torch.isfinite(p_in).all()
            weights_nonneg = weights_nonneg & (p_in >= 0.0).all()
        else:
            h_in_raw = torch.zeros((d_m, d_m), device=dev, dtype=torch.float64)
            p_in = torch.zeros((v_sz,), device=dev, dtype=torch.float64)

        # Sanitize ALL inputs before eigh/svd so NaN embeddings/probs raise clean ValueError (closes N6!)
        e_safe = torch.where(inputs_ok, e_dev, torch.zeros_like(e_dev))
        h_out_safe = torch.where(inputs_ok, h_out_raw, torch.eye(d_m, device=dev, dtype=torch.float64))
        h_in_safe = torch.where(inputs_ok, h_in_raw, torch.zeros((d_m, d_m), device=dev, dtype=torch.float64))
        p_out_safe = torch.where(inputs_ok, p_out, torch.ones_like(p_out))
        p_in_safe = torch.where(inputs_ok, p_in, torch.zeros_like(p_in))

        h_out_sqrt_raw, h_out_inv_raw, ev_ho, ok_ho = _psd_sym_sqrt_and_inv_sqrt_f64(h_out_safe, ridge_rel=1e-14)
        s_out_sq = ev_ho.amax().clamp_min(0.0)
        s_out = torch.sqrt(s_out_sq)
        has_ho = s_out > 0.0
        h_out_sqrt = torch.where(has_ho, h_out_sqrt_raw / s_out.clamp_min(1e-300), torch.zeros_like(h_out_sqrt_raw))
        h_out_proj = h_out_sqrt_raw @ h_out_inv_raw
        h_out_proj = 0.5 * (h_out_proj + h_out_proj.transpose(0, 1))
        h_out = 0.5 * (h_out_sqrt @ h_out_sqrt + (h_out_sqrt @ h_out_sqrt).transpose(0, 1))
        if use_in:
            h_in_sqrt_raw, h_in_inv_raw, ev_hi, ok_hi = _psd_sym_sqrt_and_inv_sqrt_f64(h_in_safe, ridge_rel=1e-14)
            s_in_sq = ev_hi.amax().clamp_min(0.0)
            s_in = torch.sqrt(s_in_sq)
            has_hi = s_in > 0.0
            h_in_sqrt = torch.where(has_hi, h_in_sqrt_raw / s_in.clamp_min(1e-300), torch.zeros_like(h_in_sqrt_raw))
            h_in_proj = h_in_sqrt_raw @ h_in_inv_raw
            h_in_proj = 0.5 * (h_in_proj + h_in_proj.transpose(0, 1))
            h_in = 0.5 * (h_in_sqrt @ h_in_sqrt + (h_in_sqrt @ h_in_sqrt).transpose(0, 1))
            # Scale-invariant unit-spectral-norm GSVD (closes R3-B2!)
            c_mat, c_ho, c_hi, gamma_out, gamma_in, ok_pair = _joint_diag_from_factors_f64(
                h_out_sqrt, h_in_sqrt, sv_rel=1e-10, metric_rel=1e-24
            )
            psd_ok = ok_ho & ok_hi & ok_pair
        else:
            s_in_sq = torch.zeros((), device=dev, dtype=torch.float64)
            has_hi = torch.full((), False, device=dev, dtype=torch.bool)
            h_in_sqrt = torch.zeros((d_m, d_m), device=dev, dtype=torch.float64)
            h_in_proj = torch.zeros((d_m, d_m), device=dev, dtype=torch.float64)
            h_in = torch.zeros((d_m, d_m), device=dev, dtype=torch.float64)
            c_mat = torch.eye(d_m, device=dev, dtype=torch.float64)
            c_ho = h_out_sqrt
            c_hi = h_in_sqrt
            gamma_out = torch.ones((d_m,), device=dev, dtype=torch.float64)
            gamma_in = torch.zeros((d_m,), device=dev, dtype=torch.float64)
            psd_ok = ok_ho

        p_out_clean = p_out_safe.clamp_min(0.0)
        p_in_clean = p_in_safe.clamp_min(0.0)
        p_out_mean = p_out_clean.mean(dtype=torch.float64).clamp_min(1e-12)
        alpha_floor = w_floor_rel * p_out_mean
        # Absorb spectral scale squares s_out^2, s_in^2 into token weights (exact gauge invariance; R3-B2!)
        alpha_all = (0.5 * p_out_clean + alpha_floor) * s_out_sq
        beta_all = (0.5 * lam_in * p_in_clean) * s_in_sq

        total_energy_t = torch.zeros((), device=dev, dtype=torch.float64)
        total_orig_frob_sq = torch.zeros((), device=dev, dtype=torch.float64)
        total_orig_max_row_sq = torch.zeros((), device=dev, dtype=torch.float64)
        for i0 in range(0, v_sz, r_chk):
            i1 = min(v_sz, i0 + r_chk)
            ec = e_safe[i0:i1].to(dtype=torch.float64)
            row_e_sq = (ec * ec).sum(dim=-1, dtype=torch.float64)
            total_orig_frob_sq = total_orig_frob_sq + row_e_sq.sum(dtype=torch.float64)
            total_orig_max_row_sq = torch.maximum(total_orig_max_row_sq, row_e_sq.amax())
            eo = ec @ h_out_sqrt
            ei = ec @ h_in_sqrt
            total_energy_t = total_energy_t + (
                alpha_all[i0:i1] * (eo * eo).sum(dim=-1, dtype=torch.float64)
                + beta_all[i0:i1] * (ei * ei).sum(dim=-1, dtype=torch.float64)
            ).sum(dtype=torch.float64)

        zero_s = torch.zeros((), device=dev, dtype=torch.float64)

        # Special case: exact full-rank identity (v_head == v_sz)
        if vh == v_sz:
            perm_id = torch.arange(v_sz, device=dev, dtype=torch.int64)
            mod = TiedHeadTailVocabV73(
                v_sz,
                d_m,
                vh,
                0,
                perm=perm_id,
                bias=(b_in_dev is not None),
                device=dev,
                dtype=out_dt,
                _validate_perm=False,
            )
            mod.e_head.copy_(e_safe.to(dtype=out_dt))
            export_fin = torch.isfinite(mod.e_head).all()
            if b_in_dev is not None and mod.bias is not None:
                mod.bias.copy_(b_in_dev.to(dtype=out_dt))
                export_fin = export_fin & torch.isfinite(mod.bias).all()
            dep_loss_t = _eval_deployed_two_metric_loss_f64(
                mod, e_safe, alpha_all, beta_all, h_out_sqrt, h_in_sqrt, row_chunk=r_chk
            )
            hdr = torch.stack(
                (
                    inputs_ok.to(dtype=torch.float64),
                    weights_nonneg.to(dtype=torch.float64),
                    psd_ok.to(dtype=torch.float64),
                    export_fin.to(dtype=torch.float64),
                    total_energy_t,
                    dep_loss_t,
                )
            ).tolist()
            if hdr[0] <= 0.5:
                raise ValueError("Non-finite inputs in compile_tied_head_tail_vocab_v73")
            if hdr[1] <= 0.5:
                raise ValueError("metrics.p_out / metrics.p_in must be nonnegative")
            if hdr[2] <= 0.5:
                raise ValueError("Metric matrix is not PSD in compile_tied_head_tail_vocab_v73")
            tot_en_fh = float(hdr[4])
            dep_loss_fh = float(hdr[5])
            if hdr[3] <= 0.5 or not math.isfinite(dep_loss_fh):
                raise ValueError(f"Exported parameters overflowed target_dtype={out_dt}")
            if dep_loss_fh > tot_en_fh + 1e-4 * max(1.0, tot_en_fh):
                raise ValueError(
                    f"Deployed two-metric loss ({dep_loss_fh:.4e}) exceeded zero-reconstruction baseline "
                    f"energy ({tot_en_fh:.4e}) in target_dtype={out_dt}; aborting unstable low-precision export"
                )
            return VocabCompileResultV73(
                module=mod,
                diagnostics={
                    "vocab_size": v_sz,
                    "d_model": d_m,
                    "v_head": vh,
                    "v_mid": 0,
                    "v_far": 0,
                    "r_mid": 0,
                    "r_far": 0,
                    "two_metric_enabled": bool(use_in),
                    "two_metric_total_energy": float(hdr[4]),
                    "two_metric_loss_initial": 0.0,
                    "two_metric_loss_after_head_split": 0.0,
                    "two_metric_loss_tail_full_rank": 0.0,
                    "two_metric_loss_final": 0.0,
                    "two_metric_loss_deployed": float(hdr[5]),
                    "deployed_params_finite": True,
                    "fixed_basis_cutoff_tau": 0.0,
                    "weighted_ey_tail_bound": 0.0,
                    "tail_refit_winner": "identity",
                    "params": mod.count_parameters(),
                    "dense_params": mod.dense_baseline_parameters(),
                    "compression_ratio": 1.0,
                    "param_reduction_frac": 0.0,
                    "decode_read_bytes_bf16": int(mod.decode_read_bytes(bytes_per_elem=2)),
                    "dense_read_bytes_bf16": int(2 * mod.dense_baseline_parameters()),
                    "decode_read_speedup": 1.0,
                    "als_loss_trace": [0.0],
                },
            )

        # Helper: device-resident ALS with EXACT tuple incumbent tracking (R2-B3),
        # per-subproblem active-metric gating (R3-B1), and hard Frobenius + per-row
        # reconstruction stability bounds applied to ALL updates (closes R4-B1!).
        def _run_als_from_basis(
            e_sub: torch.Tensor,
            a_sub: torch.Tensor,
            b_sub: torch.Tensor,
            b_start: torch.Tensor,
            rank: int,
            iters: int,
            sub_energy: torch.Tensor,
            orig_frob_sq: torch.Tensor,
            orig_max_row_sq: torch.Tensor,
        ) -> Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            List[torch.Tensor],
            torch.Tensor,
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ]:
            sub_act_out = (a_sub.sum(dtype=torch.float64) > 0.0) & has_ho
            sub_act_in = (b_sub.sum(dtype=torch.float64) > 0.0) & has_hi
            sub_both = sub_act_out & sub_act_in

            # Hard original-embedding stability ceilings (NEVER self-raised by an unstable init; closes R5-B3!)
            frob_cap_sq = 4.0 * orig_frob_sq
            row_cap_sq = 16.0 * orig_max_row_sq

            b_hat_w, u_w, res_w, lo_w, li_w, ok_u = _two_metric_u_step_and_residuals_f64(
                e_sub,
                a_sub,
                b_sub,
                b_start,
                h_out,
                h_in,
                h_out_sqrt,
                h_in_sqrt,
                h_out_proj=h_out_proj,
                h_in_proj=h_in_proj,
                row_chunk=r_chk,
            )
            loss_w = res_w.sum(dtype=torch.float64)
            frob_w, row_w = _reconstructed_norm_stats_f64(u_w, b_hat_w, row_chunk=r_chk)
            stable_w = (
                ok_u
                & torch.isfinite(loss_w)
                & torch.isfinite(frob_w)
                & torch.isfinite(row_w)
                & torch.isfinite(b_hat_w).all()
                & torch.isfinite(u_w).all()
                & (frob_w <= frob_cap_sq)
                & (row_w <= row_cap_sq)
            )

            # Guaranteed non-expansive Pythagorean orthogonal projection onto col(b_start) (<= 1x norm ALWAYS; R5-B3!)
            b_hat_o, u_o, res_o, lo_o, li_o, ok_o = _orthogonal_proj_candidate_f64(
                e_sub, a_sub, b_sub, b_start, h_out_sqrt, h_in_sqrt, row_chunk=r_chk
            )
            loss_o = res_o.sum(dtype=torch.float64)
            frob_o, row_o = _reconstructed_norm_stats_f64(u_o, b_hat_o, row_chunk=r_chk)
            ok_o_fin = (
                ok_o
                & torch.isfinite(loss_o)
                & torch.isfinite(frob_o)
                & torch.isfinite(row_o)
                & torch.isfinite(b_hat_o).all()
                & torch.isfinite(u_o).all()
            )
            # Use exact weighted U-step whenever strictly within original-embedding ceilings;
            # fall back to Pythagorean orthogonal projection whenever initial U-step blows up!
            use_ortho_init = (~stable_w) & ok_o_fin
            b_hat = torch.where(use_ortho_init, b_hat_o, b_hat_w)
            u_cur = torch.where(use_ortho_init, u_o, u_w)
            res_cur = torch.where(use_ortho_init, res_o, res_w)
            lo_cur = torch.where(use_ortho_init, lo_o, lo_w)
            li_cur = torch.where(use_ortho_init, li_o, li_w)
            loss_cur = torch.where(use_ortho_init, loss_o, loss_w)
            frob_cur = torch.where(use_ortho_init, frob_o, frob_w)
            row_cur = torch.where(use_ortho_init, row_o, row_w)
            pre_als_inc = (b_hat, u_cur, res_cur, lo_cur, li_cur, loss_cur)
            ortho_inc = (b_hat_o, u_o, res_o, lo_o, li_o, loss_o, ok_o_fin)
            ok_init = stable_w | ok_o_fin
            trace_t: List[torch.Tensor] = [loss_cur]
            if rank == 0 or not use_in or iters == 0:
                return b_hat, u_cur, res_cur, lo_cur, li_cur, loss_cur, frob_cur, row_cur, trace_t, ok_init, pre_als_inc, ortho_inc
            for _ in range(iters):
                b_next, ok_s = _two_metric_b_step_sylvester_f64(
                    e_sub,
                    u_cur,
                    a_sub,
                    b_sub,
                    h_out,
                    h_in,
                    c_mat,
                    gamma_out,
                    gamma_in,
                    h_out_sqrt=h_out_sqrt,
                    h_in_sqrt=h_in_sqrt,
                    c_ho=c_ho,
                    c_hi=c_hi,
                    h_out_proj=h_out_proj,
                    h_in_proj=h_in_proj,
                    row_chunk=r_chk,
                )
                b_hat_n, u_n, res_n, lo_n, li_n, ok_un = _two_metric_u_step_and_residuals_f64(
                    e_sub,
                    a_sub,
                    b_sub,
                    b_next,
                    h_out,
                    h_in,
                    h_out_sqrt,
                    h_in_sqrt,
                    h_out_proj=h_out_proj,
                    h_in_proj=h_in_proj,
                    row_chunk=r_chk,
                )
                l_new = res_n.sum(dtype=torch.float64)
                frob_n, row_n = _reconstructed_norm_stats_f64(u_n, b_hat_n, row_chunk=r_chk)
                # Enforce strict original-embedding stability ceilings on ALL updates (R4-B1 & R5-B3!)
                stable_n = (frob_n <= frob_cap_sq) & (row_n <= row_cap_sq)
                tie_tol = 1e-12 * torch.maximum(loss_cur, sub_energy).clamp_min(1e-300)
                meaningful_drop = l_new < (loss_cur - tie_tol)
                safe_roundoff_drop = (l_new < loss_cur) & (frob_n <= frob_cur) & (row_n <= row_cur)
                accept = (
                    sub_both
                    & ok_s
                    & ok_un
                    & torch.isfinite(l_new)
                    & torch.isfinite(frob_n)
                    & torch.isfinite(row_n)
                    & torch.isfinite(b_hat_n).all()
                    & torch.isfinite(u_n).all()
                    & stable_n
                    & (meaningful_drop | safe_roundoff_drop)
                )
                b_hat = torch.where(accept, b_hat_n, b_hat)
                u_cur = torch.where(accept, u_n, u_cur)
                res_cur = torch.where(accept, res_n, res_cur)
                lo_cur = torch.where(accept, lo_n, lo_cur)
                li_cur = torch.where(accept, li_n, li_cur)
                loss_cur = torch.where(accept, l_new, loss_cur)
                frob_cur = torch.where(accept, frob_n, frob_cur)
                row_cur = torch.where(accept, row_n, row_cur)
                trace_t.append(loss_cur)
            return b_hat, u_cur, res_cur, lo_cur, li_cur, loss_cur, frob_cur, row_cur, trace_t, ok_init, pre_als_inc, ortho_inc

        # Step 1: Global initial rank-r_mid fit
        b0_glob, wey_glob_bound, ok_w0 = _weighted_ey_init_basis_f64(
            e_safe, alpha_all, beta_all, h_out, h_in, rm, row_chunk=r_chk
        )
        (
            b_init,
            u_init,
            res_all,
            lo_init,
            li_init,
            loss_initial_t,
            _,
            _,
            init_trace_t,
            ok_g,
            pre_als_glob,
            ortho_glob,
        ) = _run_als_from_basis(
            e_safe,
            alpha_all,
            beta_all,
            b0_glob,
            rm,
            n_als,
            total_energy_t,
            total_orig_frob_sq,
            total_orig_max_row_sq,
        )
        psd_ok = psd_ok & ok_w0 & ok_g

        # Step 2: Residual-selected Head-Tail split (globally optimal conditional on fixed basis; Lean fixedHead!)
        if vh == 0:
            # Preserve exact row order when v_head == 0 so loss_initial == loss_final bit-identically (NB3!)
            head_ids = torch.empty((0,), device=dev, dtype=torch.int64)
            tail_ids = torch.arange(v_sz, device=dev, dtype=torch.int64)
            tau_cutoff_t = res_all.amax()
            u_inc0 = u_init
            res_inc0 = res_all
            loss_after_fixed_head_t = loss_initial_t
        else:
            order_all = torch.argsort(res_all, descending=True, stable=True)
            head_ids = order_all[:vh]
            tail_ids = order_all[vh:]
            tau_cutoff_t = res_all.index_select(0, head_ids[-1:]).squeeze(0)
            u_inc0 = u_init.index_select(0, tail_ids)
            res_inc0 = res_all.index_select(0, tail_ids)
            loss_after_fixed_head_t = res_inc0.sum(dtype=torch.float64)

        # Step 3: Monotone 3-candidate tail refit with strict lexicographic stability precedence (R2-B3, R5-B2, R5-B3!)
        e_tail = e_safe.index_select(0, tail_ids)
        a_tail = alpha_all.index_select(0, tail_ids)
        b_tail_w = beta_all.index_select(0, tail_ids)
        if vh == 0:
            tail_orig_frob_sq = total_orig_frob_sq
            tail_orig_max_row_sq = total_orig_max_row_sq
            b_hat_t = b_init
            u_tail_opt = u_inc0
            res_tail = res_inc0
            lo_t, li_t = lo_init, li_init
            loss_tail_full_t = loss_after_fixed_head_t
            wey_tail_bound_t = wey_glob_bound
            tail_trace_t = init_trace_t
            winner_code_t = zero_s  # 0 = global_full
            pre_als_ey_tail = pre_als_glob
            ortho_tail_inc = ortho_glob
            ok_ey_inc = ok_w0 & ok_g
        else:
            # Exact tail baseline energy & original embedding norm bounds for R4-B1 / R5-B2 / R5-B3 stability checks
            tail_energy_t = torch.zeros((), device=dev, dtype=torch.float64)
            tail_orig_frob_sq = torch.zeros((), device=dev, dtype=torch.float64)
            tail_orig_max_row_sq = torch.zeros((), device=dev, dtype=torch.float64)
            for i0 in range(0, vt, r_chk):
                i1 = min(vt, i0 + r_chk)
                ec = e_tail[i0:i1].to(dtype=torch.float64)
                row_e_sq = (ec * ec).sum(dim=-1, dtype=torch.float64)
                tail_orig_frob_sq = tail_orig_frob_sq + row_e_sq.sum(dtype=torch.float64)
                tail_orig_max_row_sq = torch.maximum(tail_orig_max_row_sq, row_e_sq.amax())
                eo = ec @ h_out_sqrt
                ei = ec @ h_in_sqrt
                tail_energy_t = tail_energy_t + (
                    a_tail[i0:i1] * (eo * eo).sum(dim=-1, dtype=torch.float64)
                    + b_tail_w[i0:i1] * (ei * ei).sum(dim=-1, dtype=torch.float64)
                ).sum(dtype=torch.float64)

            tail_frob_cap = 4.0 * tail_orig_frob_sq
            tail_row_cap = 16.0 * tail_orig_max_row_sq

            def _candidate_beats_incumbent(
                ok_c: torch.Tensor,
                loss_c: torch.Tensor,
                frob_c: torch.Tensor,
                row_c: torch.Tensor,
                stable_c: torch.Tensor,
                loss_best: torch.Tensor,
                frob_best: torch.Tensor,
                row_best: torch.Tensor,
                stable_best: torch.Tensor,
            ) -> torch.Tensor:
                """Strict lexicographic stability precedence (closes R5-B2!):
                1. Stable candidate ALWAYS beats unstable incumbent.
                2. Unstable candidate NEVER beats stable incumbent.
                3. Both stable -> lower loss (or roundoff tie with smaller norm).
                4. Both unstable -> strictly smaller reconstruction norm.
                """
                cand_fin = ok_c & torch.isfinite(loss_c) & torch.isfinite(frob_c) & torch.isfinite(row_c)
                tie_t = 1e-12 * torch.maximum(loss_best, tail_energy_t).clamp_min(1e-300)
                stable_over_unstable = stable_c & (~stable_best)
                both_stable_better = (
                    stable_c
                    & stable_best
                    & ((loss_c < loss_best - tie_t) | ((loss_c <= loss_best) & (frob_c < frob_best)))
                )
                both_unstable_smaller = (~stable_c) & (~stable_best) & (frob_c < frob_best) & (row_c <= row_best)
                return cand_fin & (stable_over_unstable | both_stable_better | both_unstable_smaller)

            # Candidate 0: exact restricted fixed-head incumbent (b_init, u_init[tail_ids], res_all[tail_ids])
            b_hat_t, u_tail_opt, res_tail = b_init, u_inc0, res_inc0
            lo_t, li_t, loss_tail_full_t = lo_init, li_init, loss_after_fixed_head_t
            frob_best_t, row_best_t = _reconstructed_norm_stats_f64(u_inc0, b_init, row_chunk=r_chk)
            best_stable_t = (frob_best_t <= tail_frob_cap) & (row_best_t <= tail_row_cap)
            winner_code_t = torch.full_like(zero_s, 3.0)  # 3 = fixed_head_incumbent

            # Candidate 1: warm-start ALS from b_init
            b_a, u_a, res_a, lo_a, li_a, loss_a, frob_a, row_a, trace_a_t, ok_a, _, _ = _run_als_from_basis(
                e_tail,
                a_tail,
                b_tail_w,
                b_init,
                rm,
                n_als,
                tail_energy_t,
                tail_orig_frob_sq,
                tail_orig_max_row_sq,
            )
            stable_a = (frob_a <= tail_frob_cap) & (row_a <= tail_row_cap)
            take_a = _candidate_beats_incumbent(
                ok_a, loss_a, frob_a, row_a, stable_a, loss_tail_full_t, frob_best_t, row_best_t, best_stable_t
            )
            b_hat_t = torch.where(take_a, b_a, b_hat_t)
            u_tail_opt = torch.where(take_a, u_a, u_tail_opt)
            res_tail = torch.where(take_a, res_a, res_tail)
            lo_t = torch.where(take_a, lo_a, lo_t)
            li_t = torch.where(take_a, li_a, li_t)
            loss_tail_full_t = torch.where(take_a, loss_a, loss_tail_full_t)
            frob_best_t = torch.where(take_a, frob_a, frob_best_t)
            row_best_t = torch.where(take_a, row_a, row_best_t)
            best_stable_t = torch.where(take_a, stable_a, best_stable_t)
            winner_code_t = torch.where(take_a, torch.full_like(zero_s, 2.0), winner_code_t)

            # Candidate 2: fresh tail-only Weighted EY (+ ALS if both metrics active on tail!)
            b0_t, wey_tail_bound_t, ok_wt = _weighted_ey_init_basis_f64(
                e_tail, a_tail, b_tail_w, h_out, h_in, rm, row_chunk=r_chk
            )
            (
                b_b,
                u_b,
                res_b,
                lo_b,
                li_b,
                loss_b,
                frob_b,
                row_b,
                trace_b_t,
                ok_b,
                pre_als_ey_tail,
                ortho_tail_inc,
            ) = _run_als_from_basis(
                e_tail,
                a_tail,
                b_tail_w,
                b0_t,
                rm,
                n_als,
                tail_energy_t,
                tail_orig_frob_sq,
                tail_orig_max_row_sq,
            )
            ok_ey_inc = ok_wt & ok_b
            stable_b = (frob_b <= tail_frob_cap) & (row_b <= tail_row_cap)
            take_b = _candidate_beats_incumbent(
                ok_ey_inc, loss_b, frob_b, row_b, stable_b, loss_tail_full_t, frob_best_t, row_best_t, best_stable_t
            )
            b_hat_t = torch.where(take_b, b_b, b_hat_t)
            u_tail_opt = torch.where(take_b, u_b, u_tail_opt)
            res_tail = torch.where(take_b, res_b, res_tail)
            lo_t = torch.where(take_b, lo_b, lo_t)
            li_t = torch.where(take_b, li_b, li_t)
            loss_tail_full_t = torch.where(take_b, loss_b, loss_tail_full_t)
            winner_code_t = torch.where(take_b, torch.ones_like(zero_s), winner_code_t)

            # Exact monotone trace matching the winning candidate's own incumbent losses (R2-B3 & R5-NB1!)
            tail_trace_t = [
                torch.where(take_b, tb, torch.where(take_a, ta, loss_after_fixed_head_t))
                for ta, tb in zip(trace_a_t, trace_b_t)
            ]

        # Helper: Step 4 (single-tier / nested two-tier) + Step 5 (scale-balance & target_dtype export)!
        def _pack_tail_candidate(
            b_c: torch.Tensor,
            u_c: torch.Tensor,
            res_c: torch.Tensor,
            lo_c: torch.Tensor,
            li_c: torch.Tensor,
            loss_full_c: torch.Tensor,
        ) -> Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            if vf > 0 and rm > 0:
                col_energy = (
                    (a_tail.unsqueeze(-1) * lo_c.unsqueeze(0) + b_tail_w.unsqueeze(-1) * li_c.unsqueeze(0))
                    * (u_c * u_c)
                ).sum(dim=0, dtype=torch.float64)
                col_ord = torch.argsort(col_energy, descending=True, stable=True)
                b_ord = b_c.index_select(1, col_ord)
                u_ord = u_c.index_select(1, col_ord)
                lo_ord = lo_c.index_select(0, col_ord)
                li_ord = li_c.index_select(0, col_ord)

                if rf < rm:
                    # Exact streamed far-tier residual minus full-tier residual for ALL bases
                    # (exact optimal mid/far assignment conditional on ordered columns even for
                    # non-diagonalized orthogonal fallback bases; closes R6-B2!).
                    b_far_basis = b_ord[:, :rf]
                    u_far_all = u_ord[:, :rf]
                    res_far_all = torch.empty((vt,), device=dev, dtype=torch.float64)
                    for i0 in range(0, vt, r_chk):
                        i1 = min(vt, i0 + r_chk)
                        ec = e_tail[i0:i1].to(dtype=torch.float64)
                        diff = ec - (u_far_all[i0:i1] @ b_far_basis.transpose(0, 1)) if rf > 0 else ec
                        do = diff @ h_out_sqrt
                        di = diff @ h_in_sqrt
                        res_far_all[i0:i1] = (
                            a_tail[i0:i1] * (do * do).sum(dim=-1, dtype=torch.float64)
                            + b_tail_w[i0:i1] * (di * di).sum(dim=-1, dtype=torch.float64)
                        ).clamp_min(0.0)
                    marg_save = res_far_all - res_c
                else:
                    res_far_all = res_c
                    marg_save = torch.zeros((vt,), device=dev, dtype=torch.float64)
                tier_ord = torch.argsort(marg_save, descending=True, stable=True)
                mid_local = tier_ord[:vm]
                far_local = tier_ord[vm:]

                mid_ids_c = tail_ids.index_select(0, mid_local)
                far_ids_c = tail_ids.index_select(0, far_local)
                u_mid_c = u_ord.index_select(0, mid_local)
                u_far_c = u_ord.index_select(0, far_local)[:, :rf]
                if rf == rm:
                    # Equal-rank two-tier reconstructs identical rows: reuse exact full-rank incumbent loss (R4-NB2!)
                    loss_fin_c = loss_full_c
                else:
                    res_mid_c = res_c.index_select(0, mid_local)
                    res_far_c = res_far_all.index_select(0, far_local)
                    loss_fin_c = res_mid_c.sum(dtype=torch.float64) + res_far_c.sum(dtype=torch.float64)
                perm_c = torch.cat((head_ids, mid_ids_c, far_ids_c), dim=0)
            else:
                b_ord = b_c
                u_mid_c = u_c
                u_far_c = torch.empty((0, 0), device=dev, dtype=torch.float64)
                loss_fin_c = loss_full_c
                perm_c = torch.cat((head_ids, tail_ids), dim=0)

            if vt > 0 and rm > 0:
                b_bal, u_mid_bal, u_far_bal = _balance_tail_factors_f64(b_ord, u_mid_c, u_far_c, rf)
            else:
                b_bal, u_mid_bal, u_far_bal = b_ord, u_mid_c, u_far_c

            # Match exact contiguous row-major parameter storage layout before deployed evaluation (closes R6-B3!)
            b_dt = b_bal.to(dtype=out_dt).contiguous()
            u_mid_dt = u_mid_bal.to(dtype=out_dt).contiguous()
            u_far_dt = u_far_bal.to(dtype=out_dt).contiguous()
            cand_fin = torch.full((), True, device=dev, dtype=torch.bool)
            dep_frob_sq = zero_s.clone()
            dep_max_row_sq = zero_s.clone()
            if vt > 0 and rm > 0:
                cand_fin = cand_fin & torch.isfinite(b_dt).all()
                b_dt64 = b_dt.to(dtype=torch.float64)
                if vm > 0:
                    cand_fin = cand_fin & torch.isfinite(u_mid_dt).all()
                    for i0 in range(0, vm, r_chk):
                        i1 = min(vm, i0 + r_chk)
                        cand_fin = cand_fin & torch.isfinite(F.linear(u_mid_dt[i0:i1], b_dt)).all()
                    fm, rm_row = _reconstructed_norm_stats_f64(
                        u_mid_dt.to(dtype=torch.float64), b_dt64, row_chunk=r_chk
                    )
                    dep_frob_sq = dep_frob_sq + fm
                    dep_max_row_sq = torch.maximum(dep_max_row_sq, rm_row)
                if vf > 0 and rf > 0:
                    cand_fin = cand_fin & torch.isfinite(u_far_dt).all()
                    bt_f = b_dt[:, :rf]
                    for i0 in range(0, vf, r_chk):
                        i1 = min(vf, i0 + r_chk)
                        cand_fin = cand_fin & torch.isfinite(F.linear(u_far_dt[i0:i1], bt_f)).all()
                    ff, rf_row = _reconstructed_norm_stats_f64(
                        u_far_dt.to(dtype=torch.float64), b_dt64[:, :rf], row_chunk=r_chk
                    )
                    dep_frob_sq = dep_frob_sq + ff
                    dep_max_row_sq = torch.maximum(dep_max_row_sq, rf_row)
            return b_dt, u_mid_dt, u_far_dt, perm_c, loss_fin_c, cand_fin, dep_frob_sq, dep_max_row_sq

        (
            b_dt_p,
            u_mid_dt_p,
            u_far_dt_p,
            perm_final,
            loss_final_t,
            tail_fin_p,
            dep_frob_p,
            dep_row_p,
        ) = _pack_tail_candidate(b_hat_t, u_tail_opt, res_tail, lo_t, li_t, loss_tail_full_t)

        mod = TiedHeadTailVocabV73(
            v_sz,
            d_m,
            vh,
            rm,
            v_mid=vm,
            r_far=rf,
            perm=perm_final,
            bias=(b_in_dev is not None),
            device=dev,
            dtype=out_dt,
            _validate_perm=False,
        )
        head_bias_fin = torch.full((), True, device=dev, dtype=torch.bool)
        if vh > 0:
            mod.e_head.copy_(e_safe.index_select(0, head_ids).to(dtype=out_dt))
            head_bias_fin = head_bias_fin & torch.isfinite(mod.e_head).all()
        if vt > 0 and rm > 0:
            mod.b_tail.copy_(b_dt_p)
            if vm > 0:
                mod.u_mid.copy_(u_mid_dt_p)
            if vf > 0 and rf > 0:
                mod.u_far.copy_(u_far_dt_p)
        if b_in_dev is not None and mod.bias is not None:
            mod.bias.copy_(b_in_dev.to(dtype=out_dt))
            head_bias_fin = head_bias_fin & torch.isfinite(mod.bias).all()

        # Post-cast deployed two-metric loss + strict original-embedding stability enforcement across ALL branches (R6-B1/R6-B3!)
        dep_loss_t = _eval_deployed_two_metric_loss_f64(
            mod, e_safe, alpha_all, beta_all, h_out_sqrt, h_in_sqrt, row_chunk=r_chk
        )
        export_and_rec_fin = head_bias_fin & tail_fin_p & torch.isfinite(dep_loss_t)
        dep_tail_frob_cap = 4.0 * tail_orig_frob_sq
        dep_tail_row_cap = 16.0 * tail_orig_max_row_sq
        dep_frob_cur = dep_frob_p
        dep_row_cur = dep_row_p
        dep_stable_cur = (
            torch.full((), True, device=dev, dtype=torch.bool)
            if (vt == 0 or rm == 0)
            else ((dep_frob_cur <= dep_tail_frob_cap) & (dep_row_cur <= dep_tail_row_cap))
        )
        perm_cur = perm_final

        def _try_deployed_fallback(
            cand_ok_in: torch.Tensor,
            b_c: torch.Tensor,
            u_c: torch.Tensor,
            res_c: torch.Tensor,
            lo_c: torch.Tensor,
            li_c: torch.Tensor,
            loss_full_c: torch.Tensor,
            winner_code_val: float,
        ) -> None:
            nonlocal perm_cur, loss_tail_full_t, loss_final_t, dep_loss_t
            nonlocal export_and_rec_fin, dep_frob_cur, dep_row_cur, dep_stable_cur, winner_code_t, tail_trace_t
            (
                b_dt_c,
                u_mid_dt_c,
                u_far_dt_c,
                perm_c,
                loss_fin_c,
                tail_fin_c,
                dep_frob_c,
                dep_row_c,
            ) = _pack_tail_candidate(b_c, u_c, res_c, lo_c, li_c, loss_full_c)
            dep_loss_c = _eval_deployed_tensors_two_metric_loss_f64(
                mod.e_head.detach() if vh > 0 else None,
                b_dt_c,
                u_mid_dt_c if vm > 0 else None,
                u_far_dt_c if (vf > 0 and rf > 0) else None,
                perm_c,
                vh,
                vm,
                vf,
                rm,
                rf,
                e_safe,
                alpha_all,
                beta_all,
                h_out_sqrt,
                h_in_sqrt,
                row_chunk=r_chk,
            )
            c_ok = cand_ok_in & head_bias_fin & tail_fin_c & torch.isfinite(dep_loss_c)
            dep_stable_c = (dep_frob_c <= dep_tail_frob_cap) & (dep_row_c <= dep_tail_row_cap)
            # Strict lexicographic stability precedence (closes R6-B1!):
            # 1. Finite beats non-finite. 2. Stable ALWAYS beats unstable. 3. Unstable NEVER beats stable.
            # 4. Both stable -> strictly lower deployed loss. 5. Both unstable -> strictly smaller norm.
            use_c = c_ok & (
                (~export_and_rec_fin)
                | (dep_stable_c & (~dep_stable_cur))
                | (dep_stable_c & dep_stable_cur & (dep_loss_c < dep_loss_t))
                | ((~dep_stable_c) & (~dep_stable_cur) & (dep_frob_c < dep_frob_cur) & (dep_row_c <= dep_row_cur))
            )
            mod.b_tail.copy_(torch.where(use_c, b_dt_c, mod.b_tail))
            if vm > 0:
                mod.u_mid.copy_(torch.where(use_c, u_mid_dt_c, mod.u_mid))
            if vf > 0 and rf > 0:
                mod.u_far.copy_(torch.where(use_c, u_far_dt_c, mod.u_far))
            perm_cur = torch.where(use_c, perm_c, perm_cur)
            mod.set_permutation(perm_cur, validate=False)
            loss_tail_full_t = torch.where(use_c, loss_full_c, loss_tail_full_t)
            loss_final_t = torch.where(use_c, loss_fin_c, loss_final_t)
            dep_loss_t = torch.where(use_c, dep_loss_c, dep_loss_t)
            export_and_rec_fin = torch.where(use_c, c_ok, export_and_rec_fin)
            dep_frob_cur = torch.where(use_c, dep_frob_c, dep_frob_cur)
            dep_row_cur = torch.where(use_c, dep_row_c, dep_row_cur)
            dep_stable_cur = torch.where(use_c, dep_stable_c, dep_stable_cur)
            winner_code_t = torch.where(use_c, torch.full_like(zero_s, winner_code_val), winner_code_t)
            tail_trace_t = [torch.where(use_c, loss_full_c, tr_v) for tr_v in tail_trace_t]

        if use_in and n_als > 0 and vt > 0 and rm > 0:
            b_ey0, u_ey0, res_ey0, lo_ey0, li_ey0, loss_ey0 = pre_als_ey_tail
            _try_deployed_fallback(ok_ey_inc, b_ey0, u_ey0, res_ey0, lo_ey0, li_ey0, loss_ey0, 4.0)

        # Always consider guaranteed Pythagorean orthogonal packed candidate (immune to 2-tier truncation blowup; R6-B1!)
        if vt > 0 and rm > 0:
            b_o0, u_o0, res_o0, lo_o0, li_o0, loss_o0, ok_o0 = ortho_tail_inc
            _try_deployed_fallback(ok_o0, b_o0, u_o0, res_o0, lo_o0, li_o0, loss_o0, 5.0)

        # ONE single batched host readout for ALL validations & scalar diagnostics (0 Python .item() in loops!)
        packed_stats = torch.stack(
            [
                inputs_ok.to(dtype=torch.float64),
                weights_nonneg.to(dtype=torch.float64),
                psd_ok.to(dtype=torch.float64),
                export_and_rec_fin.to(dtype=torch.float64),
                dep_stable_cur.to(dtype=torch.float64),
                total_energy_t,
                loss_initial_t,
                loss_after_fixed_head_t,
                loss_tail_full_t,
                loss_final_t,
                dep_loss_t,
                tau_cutoff_t,
                wey_tail_bound_t,
                winner_code_t,
                *tail_trace_t,
            ]
        ).tolist()

        if packed_stats[0] <= 0.5:
            raise ValueError("Non-finite inputs in compile_tied_head_tail_vocab_v73")
        if packed_stats[1] <= 0.5:
            raise ValueError("metrics.p_out / metrics.p_in must be nonnegative")
        if packed_stats[2] <= 0.5:
            raise ValueError("Metric matrix is not PSD in compile_tied_head_tail_vocab_v73")
        tot_en_f = float(packed_stats[5])
        dep_loss_f = float(packed_stats[10])
        if packed_stats[3] <= 0.5 or not math.isfinite(dep_loss_f):
            raise ValueError(f"Exported parameters overflowed target_dtype={out_dt} (non-finite weights or reconstruction)")
        if packed_stats[4] <= 0.5:
            raise ValueError(
                f"Deployed packed reconstruction exceeded original-embedding stability ceilings in target_dtype={out_dt}"
            )
        if dep_loss_f > tot_en_f + 1e-4 * max(1.0, tot_en_f):
            raise ValueError(
                f"Deployed two-metric loss ({dep_loss_f:.4e}) exceeded zero-reconstruction baseline "
                f"energy ({tot_en_f:.4e}) in target_dtype={out_dt}; aborting unstable low-precision export"
            )

        winner_code = int(round(packed_stats[13]))
        winner_name = {
            0: "global_full",
            1: "fresh_ey",
            2: "warm_start",
            3: "fixed_head_incumbent",
            4: "fresh_ey_deployed_fallback",
            5: "ortho_deployed_fallback",
        }.get(winner_code, "fixed_head_incumbent")
        als_trace_vals = [float(x) for x in packed_stats[14:]]

        p_cnt = mod.count_parameters(include_bias=False)
        d_cnt = mod.dense_baseline_parameters()
        diag: Dict[str, Any] = {
            "vocab_size": v_sz,
            "d_model": d_m,
            "v_head": vh,
            "v_mid": vm,
            "v_far": vf,
            "r_mid": rm,
            "r_far": rf,
            "two_metric_enabled": bool(use_in),
            "two_metric_total_energy": tot_en_f,
            "two_metric_loss_initial": float(packed_stats[6]),
            "two_metric_loss_after_head_split": float(packed_stats[7]),
            "two_metric_loss_tail_full_rank": float(packed_stats[8]),
            "two_metric_loss_final": float(packed_stats[9]),
            "two_metric_loss_deployed": dep_loss_f,
            "deployed_params_finite": True,
            "fixed_basis_cutoff_tau": float(packed_stats[11]),
            "weighted_ey_tail_bound": float(packed_stats[12]) if not use_in else None,
            "tail_refit_winner": winner_name,
            "params": int(p_cnt),
            "dense_params": int(d_cnt),
            "compression_ratio": float(p_cnt / float(d_cnt)),
            "param_reduction_frac": float(1.0 - p_cnt / float(d_cnt)),
            "decode_read_bytes_bf16": int(mod.decode_read_bytes(bytes_per_elem=2)),
            "dense_read_bytes_bf16": int(2 * d_cnt),
            "decode_read_speedup": float(d_cnt / float(max(1, p_cnt))),
            "als_loss_trace": als_trace_vals,
        }
        return VocabCompileResultV73(module=mod, diagnostics=diag)


@torch.no_grad()
def fit_terminal_gain_v73(
    vocab_mod: TiedHeadTailVocabV73,
    h_teacher: torch.Tensor,
    w_teacher: torch.Tensor,
    y_student_pre_gain: torch.Tensor,
    *,
    b_teacher: Optional[torch.Tensor] = None,
    ridge: float = 1e-4,
    newton_iters: int = 4,
    cg_iters: int = 8,
    line_search_steps: int = 8,
    temperature: float = 1.0,
    mask: Optional[torch.Tensor] = None,
    val_h_teacher: Optional[torch.Tensor] = None,
    val_y_student_pre_gain: Optional[torch.Tensor] = None,
    val_mask: Optional[torch.Tensor] = None,
    enforce_deployed_nonincrease: bool = True,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """0-inner-sync streamed GPU damped-Newton fit for ``d``-dim terminal gain ``g*``.

    Minimizes the regularized affine-logit convex objective (aligned with Lean
    ``Chord.V73.Vocab.gainOptimalAffineRidge``; ``gainOptimal`` is the unregularized linear
    corollary):
      ``(1/W) sum_i m_i KL(softmax(z_T,i / T) || softmax((E_comp (y_i * g) + b_S) / T)) + 0.5*ridge*||g - 1||^2``
    without materializing ``[M, V]`` logits when ``vocab_chunk_size < V`` (auxiliary memory
    includes ``[M, d_s]``, ``[V, d_t]`` teacher weights, and FP64 factor copies). Runs the
    ENTIRE Newton + CG + Armijo backtracking loop device-resident with 0 inner-loop host syncs
    (0 ``.item()`` inside any loop!), then evaluates the candidate gain through actual
    deployed-dtype ``chunked_vocab_kl_and_nll`` (plus optional held-out validation data),
    rolling back cleanly to identity gain ``1`` whenever deployed or validation KL worsens
    (``B7``). Reports stationarity for BOTH the returned gain (``kkt_grad_linf``,
    ``numerical_stationarity_met``) and the pre-rollback candidate (``candidate_kkt_grad_linf``),
    distinct from exact real stationarity. Note: deployed rollback checks explicit ``y * g``
    arithmetic; if folding ``g*`` into a BF16/FP16 norm weight via ``fold_scalar_gain_into_norm_weight``,
    re-evaluate folded KL separately if strict folded non-increase is required.
    """
    rho = _validate_float(ridge, "ridge", min_val=0.0)
    n_it = _validate_int(newton_iters, "newton_iters", min_val=1)
    n_cg = _validate_int(cg_iters, "cg_iters", min_val=1)
    n_ls = _validate_int(line_search_steps, "line_search_steps", min_val=1)
    temp = _validate_float(temperature, "temperature", min_val=0.0, strict_min=True)
    inv_temp = 1.0 / temp
    use_temp = abs(temp - 1.0) > 1e-15
    enforce_dep = _validate_bool(enforce_deployed_nonincrease, "enforce_deployed_nonincrease")
    v_chunk = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    t_chunk = _validate_int(tok_chunk_size, "tok_chunk_size", min_val=1)

    if w_teacher.ndim != 2 or int(w_teacher.shape[0]) != vocab_mod.vocab_size:
        raise ValueError(
            f"w_teacher must have shape ({vocab_mod.vocab_size}, d_t), got {tuple(w_teacher.shape)}"
        )
    d_t = int(w_teacher.shape[1])
    d_s = vocab_mod.d_model
    if h_teacher.ndim < 1 or int(h_teacher.shape[-1]) != d_t:
        raise ValueError(f"Expected h_teacher[..., {d_t}], got {tuple(h_teacher.shape)}")
    if y_student_pre_gain.ndim < 1 or int(y_student_pre_gain.shape[-1]) != d_s:
        raise ValueError(f"Expected y_student_pre_gain[..., {d_s}], got {tuple(y_student_pre_gain.shape)}")
    if b_teacher is not None and (b_teacher.ndim != 1 or int(b_teacher.shape[0]) != vocab_mod.vocab_size):
        raise ValueError(
            f"b_teacher must have shape ({vocab_mod.vocab_size},), got {tuple(b_teacher.shape)}"
        )
    if (val_h_teacher is None) != (val_y_student_pre_gain is None):
        raise ValueError("Pass both val_h_teacher and val_y_student_pre_gain together (or neither)")

    dev = vocab_mod.e_head.device
    ht_2d = h_teacher.detach().reshape(-1, d_t).to(device=dev)
    ys_2d = y_student_pre_gain.detach().reshape(-1, d_s).to(device=dev)
    m_tot = int(ht_2d.shape[0])
    if int(ys_2d.shape[0]) != m_tot or m_tot == 0:
        raise ValueError("Invalid token counts in fit_terminal_gain_v73")
    wt_dev = w_teacher.detach().to(device=dev)
    bt64_dev = None if b_teacher is None else b_teacher.detach().to(device=dev, dtype=torch.float64)

    mask_ok = torch.full((), True, device=dev, dtype=torch.bool)
    if mask is not None:
        m_t = mask.detach().reshape(-1).to(device=dev)
        if int(m_t.numel()) != m_tot:
            raise ValueError(f"mask numel {m_t.numel()} != {m_tot}")
        if m_t.dtype == torch.bool:
            tok_w = m_t.to(dtype=torch.float64)
        elif m_t.is_floating_point:
            mask_ok = torch.isfinite(m_t).all() & (m_t >= 0.0).all()
            tok_w = (m_t > 0.0).to(dtype=torch.float64)
        else:
            mask_ok = (m_t >= 0).all()
            tok_w = (m_t > 0).to(dtype=torch.float64)
    else:
        tok_w = torch.ones((m_tot,), device=dev, dtype=torch.float64)

    e_h64 = vocab_mod.e_head.detach().to(dtype=torch.float64)
    b_t64 = vocab_mod.b_tail.detach().to(dtype=torch.float64)
    u_m64 = vocab_mod.u_mid.detach().to(dtype=torch.float64)
    u_f64 = vocab_mod.u_far.detach().to(dtype=torch.float64)
    bs64 = None if vocab_mod.bias is None else vocab_mod.bias.detach().to(device=dev, dtype=torch.float64)

    inputs_fin = (
        torch.isfinite(ht_2d).all()
        & torch.isfinite(ys_2d).all()
        & torch.isfinite(wt_dev).all()
        & torch.isfinite(e_h64).all()
        & torch.isfinite(b_t64).all()
        & torch.isfinite(u_m64).all()
        & torch.isfinite(u_f64).all()
    )
    if bt64_dev is not None:
        inputs_fin = inputs_fin & torch.isfinite(bt64_dev).all()
    if bs64 is not None:
        inputs_fin = inputs_fin & torch.isfinite(bs64).all()

    # Precompute E_comp^T p_T(h_i), teacher entropy, and <p_T, bias_s> once via chunked streaming
    et_pt = torch.zeros((m_tot, d_s), device=dev, dtype=torch.float64)
    ent_t_acc = torch.zeros((), device=dev, dtype=torch.float64)
    pt_bs_acc = torch.zeros((), device=dev, dtype=torch.float64)
    w_sum_t = tok_w.sum(dtype=torch.float64)
    inv_w = 1.0 / w_sum_t.clamp_min(1.0)
    z_fin = torch.full((), True, device=dev, dtype=torch.bool)

    with _no_autocast_ctx():
        for t0 in range(0, m_tot, t_chunk):
            t1 = min(m_tot, t0 + t_chunk)
            m_c = t1 - t0
            ht_c = ht_2d[t0:t1].to(dtype=wt_dev.dtype)
            tw_c = tok_w[t0:t1]
            max_t = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
            sum_t = torch.zeros((m_c,), device=dev, dtype=torch.float64)
            for v0 in range(0, vocab_mod.vocab_size, v_chunk):
                v1 = min(vocab_mod.vocab_size, v0 + v_chunk)
                zc = F.linear(ht_c, wt_dev[v0:v1]).to(dtype=torch.float64)
                if bt64_dev is not None:
                    zc = zc + bt64_dev[v0:v1].unsqueeze(0)
                if use_temp:
                    zc = zc * inv_temp
                z_fin = z_fin & torch.isfinite(zc).all()
                cm = zc.amax(dim=-1)
                nm = torch.maximum(max_t, cm)
                sum_t = sum_t * torch.exp((max_t - nm).clamp(max=0.0)) + torch.exp(
                    (zc - nm.unsqueeze(-1)).clamp(max=0.0)
                ).sum(dim=-1)
                max_t = nm
            lse_t = max_t + torch.log(sum_t.clamp_min(1e-300))

            for s0 in range(0, vocab_mod.v_head, v_chunk):
                s1 = min(vocab_mod.v_head, s0 + v_chunk)
                ids_c = vocab_mod.perm[s0:s1]
                zc = F.linear(ht_c, wt_dev.index_select(0, ids_c)).to(dtype=torch.float64)
                if bt64_dev is not None:
                    zc = zc + bt64_dev.index_select(0, ids_c).unsqueeze(0)
                if use_temp:
                    zc = zc * inv_temp
                lp_t = zc - lse_t.unsqueeze(-1)
                p_t = torch.exp(lp_t.clamp(max=0.0))
                ent_t_acc = ent_t_acc - (tw_c * (p_t * lp_t).sum(dim=-1, dtype=torch.float64)).sum(dtype=torch.float64)
                if bs64 is not None:
                    b_eff = bs64.index_select(0, ids_c) * inv_temp
                    pt_bs_acc = pt_bs_acc + (tw_c * (p_t * b_eff.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)).sum(
                        dtype=torch.float64
                    )
                et_pt[t0:t1] = et_pt[t0:t1] + p_t @ e_h64[s0:s1]

            if vocab_mod.v_tail > 0 and vocab_mod.r_mid > 0:
                pu_mid = torch.zeros((m_c, vocab_mod.r_mid), device=dev, dtype=torch.float64)
                mid_off = vocab_mod.v_head
                for i0 in range(0, vocab_mod.v_mid, v_chunk):
                    i1 = min(vocab_mod.v_mid, i0 + v_chunk)
                    ids_c = vocab_mod.perm[mid_off + i0 : mid_off + i1]
                    zc = F.linear(ht_c, wt_dev.index_select(0, ids_c)).to(dtype=torch.float64)
                    if bt64_dev is not None:
                        zc = zc + bt64_dev.index_select(0, ids_c).unsqueeze(0)
                    if use_temp:
                        zc = zc * inv_temp
                    lp_t = zc - lse_t.unsqueeze(-1)
                    p_t = torch.exp(lp_t.clamp(max=0.0))
                    ent_t_acc = ent_t_acc - (tw_c * (p_t * lp_t).sum(dim=-1, dtype=torch.float64)).sum(
                        dtype=torch.float64
                    )
                    if bs64 is not None:
                        b_eff = bs64.index_select(0, ids_c) * inv_temp
                        pt_bs_acc = pt_bs_acc + (tw_c * (p_t * b_eff.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)).sum(
                            dtype=torch.float64
                        )
                    pu_mid = pu_mid + p_t @ u_m64[i0:i1]
                far_off = vocab_mod.v_head + vocab_mod.v_mid
                if vocab_mod.v_far > 0 and vocab_mod.r_far > 0:
                    pu_far = torch.zeros((m_c, vocab_mod.r_far), device=dev, dtype=torch.float64)
                    for i0 in range(0, vocab_mod.v_far, v_chunk):
                        i1 = min(vocab_mod.v_far, i0 + v_chunk)
                        ids_c = vocab_mod.perm[far_off + i0 : far_off + i1]
                        zc = F.linear(ht_c, wt_dev.index_select(0, ids_c)).to(dtype=torch.float64)
                        if bt64_dev is not None:
                            zc = zc + bt64_dev.index_select(0, ids_c).unsqueeze(0)
                        if use_temp:
                            zc = zc * inv_temp
                        lp_t = zc - lse_t.unsqueeze(-1)
                        p_t = torch.exp(lp_t.clamp(max=0.0))
                        ent_t_acc = ent_t_acc - (tw_c * (p_t * lp_t).sum(dim=-1, dtype=torch.float64)).sum(
                            dtype=torch.float64
                        )
                        if bs64 is not None:
                            b_eff = bs64.index_select(0, ids_c) * inv_temp
                            pt_bs_acc = pt_bs_acc + (
                                tw_c * (p_t * b_eff.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)
                            ).sum(dtype=torch.float64)
                        pu_far = pu_far + p_t @ u_f64[i0:i1]
                    pu_mid[:, : vocab_mod.r_far] = pu_mid[:, : vocab_mod.r_far] + pu_far
                elif vocab_mod.v_far > 0:
                    for i0 in range(0, vocab_mod.v_far, v_chunk):
                        i1 = min(vocab_mod.v_far, i0 + v_chunk)
                        ids_c = vocab_mod.perm[far_off + i0 : far_off + i1]
                        zc = F.linear(ht_c, wt_dev.index_select(0, ids_c)).to(dtype=torch.float64)
                        if bt64_dev is not None:
                            zc = zc + bt64_dev.index_select(0, ids_c).unsqueeze(0)
                        if use_temp:
                            zc = zc * inv_temp
                        lp_t = zc - lse_t.unsqueeze(-1)
                        p_t = torch.exp(lp_t.clamp(max=0.0))
                        ent_t_acc = ent_t_acc - (tw_c * (p_t * lp_t).sum(dim=-1, dtype=torch.float64)).sum(
                            dtype=torch.float64
                        )
                        if bs64 is not None:
                            b_eff = bs64.index_select(0, ids_c) * inv_temp
                            pt_bs_acc = pt_bs_acc + (
                                tw_c * (p_t * b_eff.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)
                            ).sum(dtype=torch.float64)
                et_pt[t0:t1] = et_pt[t0:t1] + pu_mid @ b_t64.transpose(0, 1)
            elif vocab_mod.v_tail > 0:
                for s0 in range(vocab_mod.v_head, vocab_mod.vocab_size, v_chunk):
                    s1 = min(vocab_mod.vocab_size, s0 + v_chunk)
                    ids_c = vocab_mod.perm[s0:s1]
                    zc = F.linear(ht_c, wt_dev.index_select(0, ids_c)).to(dtype=torch.float64)
                    if bt64_dev is not None:
                        zc = zc + bt64_dev.index_select(0, ids_c).unsqueeze(0)
                    if use_temp:
                        zc = zc * inv_temp
                    lp_t = zc - lse_t.unsqueeze(-1)
                    p_t = torch.exp(lp_t.clamp(max=0.0))
                    ent_t_acc = ent_t_acc - (tw_c * (p_t * lp_t).sum(dim=-1, dtype=torch.float64)).sum(
                        dtype=torch.float64
                    )
                    if bs64 is not None:
                        b_eff = bs64.index_select(0, ids_c) * inv_temp
                        pt_bs_acc = pt_bs_acc + (tw_c * (p_t * b_eff.unsqueeze(0)).sum(dim=-1, dtype=torch.float64)).sum(
                            dtype=torch.float64
                        )

        ys64 = ys_2d.to(dtype=torch.float64) * inv_temp
        bs64_eff = None if bs64 is None else (bs64 * inv_temp)
        target_grad_term = ((tok_w.unsqueeze(-1) * ys64) * et_pt).sum(dim=0, dtype=torch.float64) * inv_w
        ent_t_mean_t = ent_t_acc * inv_w
        pt_bs_mean_t = pt_bs_acc * inv_w

        def _eval_obj_and_grad(
            g_vec: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
            """0-sync streamed FP64 ``(penalized_kl_t, raw_kl_t, grad [d], lse_s_chunks)``."""
            h_g = ys64 * g_vec.unsqueeze(0)
            ce_acc = torch.zeros((), device=dev, dtype=torch.float64)
            et_ps_y = torch.zeros((d_s,), device=dev, dtype=torch.float64)
            lse_list: List[torch.Tensor] = []

            for t0 in range(0, m_tot, t_chunk):
                t1 = min(m_tot, t0 + t_chunk)
                m_c = t1 - t0
                hc = h_g[t0:t1]
                yc = ys64[t0:t1]
                tw_c = tok_w[t0:t1]
                qm = (hc @ b_t64) if (vocab_mod.v_tail > 0 and vocab_mod.r_mid > 0) else None

                max_s = torch.full((m_c,), float("-inf"), device=dev, dtype=torch.float64)
                sum_s = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                for s0 in range(0, vocab_mod.v_head, v_chunk):
                    s1 = min(vocab_mod.v_head, s0 + v_chunk)
                    zc = hc @ e_h64[s0:s1].transpose(0, 1)
                    if bs64_eff is not None:
                        zc = zc + bs64_eff.index_select(0, vocab_mod.perm[s0:s1]).unsqueeze(0)
                    cm = zc.amax(dim=-1)
                    nm = torch.maximum(max_s, cm)
                    sum_s = sum_s * torch.exp((max_s - nm).clamp(max=0.0)) + torch.exp(
                        (zc - nm.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1)
                    max_s = nm
                mid_off = vocab_mod.v_head
                for i0 in range(0, vocab_mod.v_mid, v_chunk):
                    i1 = min(vocab_mod.v_mid, i0 + v_chunk)
                    zc = (
                        (qm @ u_m64[i0:i1].transpose(0, 1))
                        if qm is not None
                        else torch.zeros((m_c, i1 - i0), device=dev, dtype=torch.float64)
                    )
                    if bs64_eff is not None:
                        zc = zc + bs64_eff.index_select(0, vocab_mod.perm[mid_off + i0 : mid_off + i1]).unsqueeze(0)
                    cm = zc.amax(dim=-1)
                    nm = torch.maximum(max_s, cm)
                    sum_s = sum_s * torch.exp((max_s - nm).clamp(max=0.0)) + torch.exp(
                        (zc - nm.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1)
                    max_s = nm
                far_off = vocab_mod.v_head + vocab_mod.v_mid
                qf = None if (qm is None or vocab_mod.r_far == 0) else qm[:, : vocab_mod.r_far]
                for i0 in range(0, vocab_mod.v_far, v_chunk):
                    i1 = min(vocab_mod.v_far, i0 + v_chunk)
                    zc = (
                        (qf @ u_f64[i0:i1].transpose(0, 1))
                        if qf is not None
                        else torch.zeros((m_c, i1 - i0), device=dev, dtype=torch.float64)
                    )
                    if bs64_eff is not None:
                        zc = zc + bs64_eff.index_select(0, vocab_mod.perm[far_off + i0 : far_off + i1]).unsqueeze(0)
                    cm = zc.amax(dim=-1)
                    nm = torch.maximum(max_s, cm)
                    sum_s = sum_s * torch.exp((max_s - nm).clamp(max=0.0)) + torch.exp(
                        (zc - nm.unsqueeze(-1)).clamp(max=0.0)
                    ).sum(dim=-1)
                    max_s = nm

                lse_s = max_s + torch.log(sum_s.clamp_min(1e-300))
                lse_list.append(lse_s)
                ce_row = lse_s - (hc * et_pt[t0:t1]).sum(dim=-1, dtype=torch.float64)
                ce_acc = ce_acc + (tw_c * ce_row).sum(dtype=torch.float64)

                et_ps_c = torch.zeros((m_c, d_s), device=dev, dtype=torch.float64)
                for s0 in range(0, vocab_mod.v_head, v_chunk):
                    s1 = min(vocab_mod.v_head, s0 + v_chunk)
                    zc = hc @ e_h64[s0:s1].transpose(0, 1)
                    if bs64_eff is not None:
                        zc = zc + bs64_eff.index_select(0, vocab_mod.perm[s0:s1]).unsqueeze(0)
                    ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                    et_ps_c = et_ps_c + ps @ e_h64[s0:s1]
                if qm is not None:
                    pu_m = torch.zeros((m_c, vocab_mod.r_mid), device=dev, dtype=torch.float64)
                    for i0 in range(0, vocab_mod.v_mid, v_chunk):
                        i1 = min(vocab_mod.v_mid, i0 + v_chunk)
                        zc = qm @ u_m64[i0:i1].transpose(0, 1)
                        if bs64_eff is not None:
                            zc = zc + bs64_eff.index_select(0, vocab_mod.perm[mid_off + i0 : mid_off + i1]).unsqueeze(0)
                        ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                        pu_m = pu_m + ps @ u_m64[i0:i1]
                    if qf is not None:
                        pu_f = torch.zeros((m_c, vocab_mod.r_far), device=dev, dtype=torch.float64)
                        for i0 in range(0, vocab_mod.v_far, v_chunk):
                            i1 = min(vocab_mod.v_far, i0 + v_chunk)
                            zc = qf @ u_f64[i0:i1].transpose(0, 1)
                            if bs64_eff is not None:
                                zc = zc + bs64_eff.index_select(0, vocab_mod.perm[far_off + i0 : far_off + i1]).unsqueeze(0)
                            ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                            pu_f = pu_f + ps @ u_f64[i0:i1]
                        pu_m[:, : vocab_mod.r_far] = pu_m[:, : vocab_mod.r_far] + pu_f
                    et_ps_c = et_ps_c + pu_m @ b_t64.transpose(0, 1)
                et_ps_y = et_ps_y + ((tw_c.unsqueeze(-1) * yc) * et_ps_c).sum(dim=0, dtype=torch.float64)

            dg = g_vec - 1.0
            kl_raw = ce_acc * inv_w - pt_bs_mean_t - ent_t_mean_t
            # Never mask NaN as 0.0 (closes B7!): clamp only finite values!
            kl_est = torch.where(torch.isfinite(kl_raw), kl_raw.clamp_min(0.0), kl_raw)
            obj = kl_est + 0.5 * rho * (dg * dg).sum(dtype=torch.float64)
            grad = et_ps_y * inv_w - target_grad_term + rho * dg
            return obj, kl_est, grad, lse_list

        def _fisher_hvp(g_vec: torch.Tensor, lse_list: List[torch.Tensor], v_dir: torch.Tensor) -> torch.Tensor:
            """0-sync exact Hessian-vector product ``(1/W) sum_i m_i Cov_{p_S(y_i*g)}(E y_i) v_dir + rho * v_dir``."""
            h_g = ys64 * g_vec.unsqueeze(0)
            h_v = ys64 * v_dir.unsqueeze(0)
            hv_out = torch.zeros((d_s,), device=dev, dtype=torch.float64)

            for c_idx, t0 in enumerate(range(0, m_tot, t_chunk)):
                t1 = min(m_tot, t0 + t_chunk)
                m_c = t1 - t0
                hc = h_g[t0:t1]
                hvc = h_v[t0:t1]
                yc = ys64[t0:t1]
                tw_c = tok_w[t0:t1]
                lse_s = lse_list[c_idx]
                qm = (hc @ b_t64) if (vocab_mod.v_tail > 0 and vocab_mod.r_mid > 0) else None
                qvm = (hvc @ b_t64) if (vocab_mod.v_tail > 0 and vocab_mod.r_mid > 0) else None
                qf = None if (qm is None or vocab_mod.r_far == 0) else qm[:, : vocab_mod.r_far]
                qvf = None if (qvm is None or vocab_mod.r_far == 0) else qvm[:, : vocab_mod.r_far]

                mean_v = torch.zeros((m_c,), device=dev, dtype=torch.float64)
                for s0 in range(0, vocab_mod.v_head, v_chunk):
                    s1 = min(vocab_mod.v_head, s0 + v_chunk)
                    eh = e_h64[s0:s1].transpose(0, 1)
                    zc = hc @ eh
                    if bs64_eff is not None:
                        zc = zc + bs64_eff.index_select(0, vocab_mod.perm[s0:s1]).unsqueeze(0)
                    ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                    mean_v = mean_v + (ps * (hvc @ eh)).sum(dim=-1)
                mid_off = vocab_mod.v_head
                if qm is not None and qvm is not None:
                    for i0 in range(0, vocab_mod.v_mid, v_chunk):
                        i1 = min(vocab_mod.v_mid, i0 + v_chunk)
                        umt = u_m64[i0:i1].transpose(0, 1)
                        zc = qm @ umt
                        if bs64_eff is not None:
                            zc = zc + bs64_eff.index_select(0, vocab_mod.perm[mid_off + i0 : mid_off + i1]).unsqueeze(0)
                        ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                        mean_v = mean_v + (ps * (qvm @ umt)).sum(dim=-1)
                far_off = vocab_mod.v_head + vocab_mod.v_mid
                if qf is not None and qvf is not None:
                    for i0 in range(0, vocab_mod.v_far, v_chunk):
                        i1 = min(vocab_mod.v_far, i0 + v_chunk)
                        uft = u_f64[i0:i1].transpose(0, 1)
                        zc = qf @ uft
                        if bs64_eff is not None:
                            zc = zc + bs64_eff.index_select(0, vocab_mod.perm[far_off + i0 : far_off + i1]).unsqueeze(0)
                        ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                        mean_v = mean_v + (ps * (qvf @ uft)).sum(dim=-1)

                acc_c = torch.zeros((m_c, d_s), device=dev, dtype=torch.float64)
                for s0 in range(0, vocab_mod.v_head, v_chunk):
                    s1 = min(vocab_mod.v_head, s0 + v_chunk)
                    eh = e_h64[s0:s1]
                    zc = hc @ eh.transpose(0, 1)
                    if bs64_eff is not None:
                        zc = zc + bs64_eff.index_select(0, vocab_mod.perm[s0:s1]).unsqueeze(0)
                    ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                    w_v = ps * (hvc @ eh.transpose(0, 1) - mean_v.unsqueeze(-1))
                    acc_c = acc_c + w_v @ eh
                if qm is not None and qvm is not None:
                    pu_m = torch.zeros((m_c, vocab_mod.r_mid), device=dev, dtype=torch.float64)
                    for i0 in range(0, vocab_mod.v_mid, v_chunk):
                        i1 = min(vocab_mod.v_mid, i0 + v_chunk)
                        um = u_m64[i0:i1]
                        zc = qm @ um.transpose(0, 1)
                        if bs64_eff is not None:
                            zc = zc + bs64_eff.index_select(0, vocab_mod.perm[mid_off + i0 : mid_off + i1]).unsqueeze(0)
                        ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                        w_v = ps * (qvm @ um.transpose(0, 1) - mean_v.unsqueeze(-1))
                        pu_m = pu_m + w_v @ um
                    if qf is not None and qvf is not None:
                        pu_f = torch.zeros((m_c, vocab_mod.r_far), device=dev, dtype=torch.float64)
                        for i0 in range(0, vocab_mod.v_far, v_chunk):
                            i1 = min(vocab_mod.v_far, i0 + v_chunk)
                            uf = u_f64[i0:i1]
                            zc = qf @ uf.transpose(0, 1)
                            if bs64_eff is not None:
                                zc = zc + bs64_eff.index_select(0, vocab_mod.perm[far_off + i0 : far_off + i1]).unsqueeze(0)
                            ps = torch.exp((zc - lse_s.unsqueeze(-1)).clamp(max=0.0))
                            w_v = ps * (qvf @ uf.transpose(0, 1) - mean_v.unsqueeze(-1))
                            pu_f = pu_f + w_v @ uf
                        pu_m[:, : vocab_mod.r_far] = pu_m[:, : vocab_mod.r_far] + pu_f
                    acc_c = acc_c + pu_m @ b_t64.transpose(0, 1)
                hv_out = hv_out + ((tw_c.unsqueeze(-1) * yc) * acc_c).sum(dim=0, dtype=torch.float64)
            return hv_out * inv_w + (rho + 1e-8) * v_dir

        # 100% device-resident damped Newton + CG + Armijo backtracking (0 inner-loop host syncs!)
        g_cur = torch.ones((d_s,), device=dev, dtype=torch.float64)
        obj_cur, kl_cur, grad_cur, lse_cur = _eval_obj_and_grad(g_cur)
        obj_init, kl_init = obj_cur, kl_cur
        kkt_init_t = grad_cur.abs().amax()
        newton_active = inputs_fin & mask_ok & z_fin & (w_sum_t > 0.0) & torch.isfinite(obj_cur) & torch.isfinite(grad_cur).all()
        ones_0 = torch.ones((), device=dev, dtype=torch.float64)

        for _ in range(n_it):
            newton_go = newton_active & (grad_cur.abs().amax() >= 1e-10)
            step = torch.zeros_like(g_cur)
            r_cg = -grad_cur
            p_cg = r_cg.clone()
            rs_old = (r_cg * r_cg).sum(dtype=torch.float64)
            cg_active = newton_go & torch.isfinite(rs_old)
            for _ in range(n_cg):
                ap = _fisher_hvp(g_cur, lse_cur, p_cg)
                denom_cg = (p_cg * ap).sum(dtype=torch.float64)
                cg_go = cg_active & (rs_old > 1e-24) & torch.isfinite(denom_cg) & (denom_cg > 1e-30)
                denom_safe = torch.where(cg_go, denom_cg, ones_0)
                alpha_cg = torch.where(cg_go, rs_old / denom_safe, torch.zeros_like(rs_old))
                step = step + alpha_cg * p_cg
                r_cg_n = r_cg - alpha_cg * ap
                rs_new = (r_cg_n * r_cg_n).sum(dtype=torch.float64)
                beta_cg = torch.where(cg_go, rs_new / torch.where(cg_go, rs_old, ones_0), torch.zeros_like(rs_old))
                r_cg = torch.where(cg_go, r_cg_n, r_cg)
                p_cg = torch.where(cg_go, r_cg + beta_cg * p_cg, p_cg)
                rs_old = torch.where(cg_go, rs_new, rs_old)
                cg_active = cg_go

            dir_deriv = (grad_cur * step).sum(dtype=torch.float64)
            good_dir = torch.isfinite(dir_deriv) & (dir_deriv < 0.0) & torch.isfinite(step).all()
            step = torch.where(good_dir, step, -grad_cur)
            dir_deriv = torch.where(good_dir, dir_deriv, -(grad_cur * grad_cur).sum(dtype=torch.float64))

            eta = 1.0
            accepted_ls = torch.full((), False, device=dev, dtype=torch.bool)
            for _ in range(n_ls):
                g_cand = g_cur + eta * step
                obj_c, kl_c, grad_c, lse_c = _eval_obj_and_grad(g_cand)
                take = (
                    newton_go
                    & (~accepted_ls)
                    & torch.isfinite(obj_c)
                    & torch.isfinite(kl_c)
                    & torch.isfinite(grad_c).all()
                    & (obj_c <= obj_cur + 1e-4 * eta * dir_deriv)
                )
                g_cur = torch.where(take, g_cand, g_cur)
                obj_cur = torch.where(take, obj_c, obj_cur)
                kl_cur = torch.where(take, kl_c, kl_cur)
                grad_cur = torch.where(take, grad_c, grad_cur)
                lse_cur = [torch.where(take, lc, lo) for lc, lo in zip(lse_c, lse_cur)]
                accepted_ls = accepted_ls | take
                eta *= 0.5
            newton_active = newton_active & (~newton_go | accepted_ls)

        g_dep_fin = torch.isfinite(g_cur).all() & torch.isfinite(g_cur.to(dtype=vocab_mod.param_dtype)).all()
        kkt_cand_t = grad_cur.abs().amax()

        # ONE single batched host readout for optimization diagnostics & input validation!
        packed = torch.stack(
            (
                inputs_fin.to(dtype=torch.float64),
                mask_ok.to(dtype=torch.float64),
                z_fin.to(dtype=torch.float64),
                w_sum_t,
                g_dep_fin.to(dtype=torch.float64),
                kl_init,
                kl_cur,
                obj_init,
                obj_cur,
                kkt_init_t,
                kkt_cand_t,
                g_cur.amin(),
                g_cur.amax(),
                g_cur.mean(),
            )
        ).tolist()

    if packed[1] <= 0.5:
        raise ValueError("mask contains negative or non-finite values in fit_terminal_gain_v73")
    if packed[3] <= 0.0:
        raise ValueError("mask selected 0 valid tokens in fit_terminal_gain_v73")
    if packed[0] <= 0.5 or packed[2] <= 0.5 or not (math.isfinite(packed[5]) and math.isfinite(packed[7])):
        raise ValueError("Non-finite inputs, student weights, or logits in fit_terminal_gain_v73")

    g_cand_fin = (packed[4] > 0.5) and math.isfinite(packed[6]) and math.isfinite(packed[8]) and math.isfinite(packed[10])
    kl_before_f64 = float(packed[5])
    kl_after_f64 = float(packed[6])
    obj_before_f64 = float(packed[7])
    obj_after_f64 = float(packed[8])
    kkt_init = float(packed[9])
    kkt_cand = float(packed[10])

    # Evaluate ACTUAL deployed-dtype KL on calibration (and optional held-out validation) + rollback guard (B7!)
    g_ident = torch.ones((d_s,), device=dev, dtype=torch.float64)
    dep_before = chunked_vocab_kl_and_nll(
        vocab_mod,
        h_teacher,
        w_teacher,
        y_student_pre_gain,
        b_teacher=b_teacher,
        mask=mask,
        temperature=temp,
        vocab_chunk_size=v_chunk,
        tok_chunk_size=t_chunk,
        terminal_gain=g_ident,
    )["kl_T_to_S"]

    val_dep_before: Optional[float] = None
    val_dep_cand: Optional[float] = None
    if val_h_teacher is not None and val_y_student_pre_gain is not None:
        val_dep_before = chunked_vocab_kl_and_nll(
            vocab_mod,
            val_h_teacher,
            w_teacher,
            val_y_student_pre_gain,
            b_teacher=b_teacher,
            mask=val_mask,
            temperature=temp,
            vocab_chunk_size=v_chunk,
            tok_chunk_size=t_chunk,
            terminal_gain=g_ident,
        )["kl_T_to_S"]

    rolled_back = False
    rollback_reason: Optional[str] = None
    dep_cand = float("nan")
    if not g_cand_fin:
        rolled_back = True
        rollback_reason = "nonfinite_candidate_gain"
    else:
        try:
            dep_cand = chunked_vocab_kl_and_nll(
                vocab_mod,
                h_teacher,
                w_teacher,
                y_student_pre_gain,
                b_teacher=b_teacher,
                mask=mask,
                temperature=temp,
                vocab_chunk_size=v_chunk,
                tok_chunk_size=t_chunk,
                terminal_gain=g_cur,
            )["kl_T_to_S"]
            if val_h_teacher is not None and val_y_student_pre_gain is not None:
                val_dep_cand = chunked_vocab_kl_and_nll(
                    vocab_mod,
                    val_h_teacher,
                    w_teacher,
                    val_y_student_pre_gain,
                    b_teacher=b_teacher,
                    mask=val_mask,
                    temperature=temp,
                    vocab_chunk_size=v_chunk,
                    tok_chunk_size=t_chunk,
                    terminal_gain=g_cur,
                )["kl_T_to_S"]
        except ValueError:
            rolled_back = True
            rollback_reason = "deployed_eval_nonfinite"

        if (not rolled_back) and enforce_dep:
            if (not math.isfinite(dep_cand)) or (dep_cand > dep_before + 1e-12):
                rolled_back = True
                rollback_reason = "deployed_calib_kl_worsened"
            elif (val_dep_before is not None) and (
                val_dep_cand is None or (not math.isfinite(val_dep_cand)) or (val_dep_cand > val_dep_before + 1e-12)
            ):
                rolled_back = True
                rollback_reason = "deployed_val_kl_worsened"

    if rolled_back:
        g_out = g_ident
        dep_after = dep_before
        val_dep_after = val_dep_before
        kkt_returned = kkt_init
        g_min_f, g_max_f, g_mean_f = 1.0, 1.0, 1.0
    else:
        g_out = g_cur
        dep_after = dep_cand
        val_dep_after = val_dep_cand
        kkt_returned = kkt_cand
        g_min_f, g_max_f, g_mean_f = float(packed[11]), float(packed[12]), float(packed[13])

    diag_out: Dict[str, Any] = {
        "kl_before": kl_before_f64,
        "kl_after": kl_before_f64 if rolled_back else kl_after_f64,
        "obj_before": obj_before_f64,
        "obj_after": obj_before_f64 if rolled_back else obj_after_f64,
        "deployed_kl_before": float(dep_before),
        "deployed_kl_after": float(dep_after),
        "candidate_deployed_kl_after": float(dep_cand) if math.isfinite(dep_cand) else None,
        # Returned-gain stationarity reflects g_out (identity after rollback, candidate if accepted; closes R2-B7!)
        "kkt_grad_linf": kkt_returned,
        "numerical_stationarity_met": bool(math.isfinite(kkt_returned) and kkt_returned < 1e-6),
        "candidate_kkt_grad_linf": kkt_cand,
        "candidate_numerical_stationarity_met": bool(math.isfinite(kkt_cand) and kkt_cand < 1e-6),
        "rolled_back": bool(rolled_back),
        "rollback_reason": rollback_reason,
        "gain_min": g_min_f,
        "gain_max": g_max_f,
        "gain_mean": g_mean_f,
    }
    if val_dep_before is not None:
        diag_out["val_deployed_kl_before"] = float(val_dep_before)
        diag_out["val_deployed_kl_after"] = float(val_dep_after) if val_dep_after is not None else float(val_dep_before)
        diag_out["candidate_val_deployed_kl_after"] = (
            float(val_dep_cand) if (val_dep_cand is not None and math.isfinite(val_dep_cand)) else None
        )
    return g_out, diag_out


# =============================================================================
# 3. 100%-GPU Heterogeneous Joint Multi-Component Bellman DP
# =============================================================================


@dataclass(frozen=True)
class ComponentOptionV73:
    """Single discrete compression option for one model component (unified KL distortion unit)."""

    label: str
    params: int
    kl_distortion: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ComponentSpecV73:
    """Heterogeneous compressible subsystem (vocab, FFN layer, DeltaNet, or Attention)."""

    name: str
    options: Tuple[ComponentOptionV73, ...]


@dataclass
class JointDPResultV73:
    """Heterogeneous allocation + Lean ``jointBellman`` / ``jointBellmanApprox`` certificate.

    When ``exact_quantum=True`` and ``certificate_valid=True``, ``bellman_approx_slack`` is a
    mathematically sound real-valued upper bound ``N * (eps_bell + eps_tight) + eps_end`` on
    optimality gap over ``R`` (Lean ``jointBellmanApprox``). When ``exact_quantum=False``
    (automatic or user coarse quantization), the allocation is strictly budget-feasible
    (``total_params <= budget_params``) but optimality certification is withheld.
    """

    selected_indices: List[int]
    selected_options: Dict[str, ComponentOptionV73]
    total_params: int
    total_kl_distortion: float
    budget_params: int
    quantum: int
    exact_quantum: bool
    dp_table_shape: Tuple[int, int]
    certificate_valid: bool
    bellman_approx_slack: float = float("inf")
    _dp_table: Optional[torch.Tensor] = field(default=None, repr=False)
    _shifted_costs: Optional[List[List[int]]] = field(default=None, repr=False)
    _min_spend: int = 0


def _two_sum_f64(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Knuth's error-free transformation: exact real identity ``a + b == s + e`` over ``R``."""
    s = a + b
    bp = s - a
    ap = s - bp
    e = (a - ap) + (b - bp)
    return s, e


def _real_sub_sum_bounds_f64(
    lhs: torch.Tensor, prev: torch.Tensor, d: Union[float, torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sound real-valued upper bounds ``(one_sided_ub, abs_ub)`` on ``lhs - (prev + d)`` over ``R``.

    Under standard IEEE-754 binary64 arithmetic with gradual underflow (default FTZ=False),
    uses nested Knuth TwoSum + outward ``torch.nextafter`` to guarantee over ``R``:
      - ``one_sided_ub >= max(0, lhs - (prev + d))``
      - ``abs_ub >= |lhs - (prev + d)|``
    returning exact ``0.0`` whenever all error terms are exact zero, and failing closed to
    ``+inf`` (never ``NaN``) if any intermediate overflows binary64 (closes ``R2-B4`` & ``NB1``!).
    """
    d_t = d if isinstance(d, torch.Tensor) else torch.full_like(prev, float(d))
    zeros_0 = torch.zeros_like(prev)
    pos_inf = torch.full_like(prev, float("inf"))
    s, e = _two_sum_f64(prev, d_t)
    dh, dl = _two_sum_f64(lhs, -s)
    t, te = _two_sum_f64(dl, -e)
    r, re = _two_sum_f64(dh, t)
    inter_fin = (
        torch.isfinite(lhs)
        & torch.isfinite(prev)
        & torch.isfinite(d_t)
        & torch.isfinite(s)
        & torch.isfinite(e)
        & torch.isfinite(dh)
        & torch.isfinite(dl)
        & torch.isfinite(t)
        & torch.isfinite(te)
        & torch.isfinite(r)
        & torch.isfinite(re)
    )
    # Exact over R: lhs - (prev + d) == r + re + te (whenever all TwoSum intermediates remain finite)
    exact_zero_err = inter_fin & (re == 0.0) & (te == 0.0)
    up_tail = torch.where(exact_zero_err, zeros_0, torch.nextafter(re.abs() + te.abs(), pos_inf))
    one_raw = torch.where(
        exact_zero_err,
        r.clamp_min(0.0),
        torch.nextafter(r + up_tail, pos_inf).clamp_min(0.0),
    )
    abs_raw = torch.where(
        exact_zero_err,
        r.abs(),
        torch.nextafter(r.abs() + up_tail, pos_inf),
    )
    one_sided_ub = torch.where(inter_fin & torch.isfinite(one_raw), one_raw, pos_inf)
    abs_ub = torch.where(inter_fin & torch.isfinite(abs_raw), abs_raw, pos_inf)
    return one_sided_ub, abs_ub


@torch.no_grad()
def solve_joint_compression_dp_v73(
    components: Sequence[ComponentSpecV73],
    budget_params: int,
    *,
    quantum: Optional[int] = None,
    max_bins: int = 65536,
    device: Optional[Union[torch.device, str]] = None,
) -> JointDPResultV73:
    """100%-GPU heterogeneous Bellman DP (Lean ``jointBellman`` / ``jointBellmanApprox`` / ``frontier`` / ``price``).

    Minimizes ``sum_i D_i(a_i)`` subject to ``sum_i m_i(a_i) <= budget_params`` over arbitrary
    heterogeneous component families ``(vocab, FFN_0..L-1, Delta, Attn)`` in ``O(N * K_max * B_q)``
    vectorized tensor ops (0 inner Python loops over budget bins, 0 ``aten::nonzero``, 0 `.cpu()`).
    Uses the exact GCD quantum when ``rem_budget // gcd <= max_bins`` (producing a certified
    ``exact_quantum=True`` optimum with sound real-valued TwoSum ``bellman_approx_slack``);
    when ``rem_budget // gcd > max_bins`` and ``quantum is None``, automatically falls back to
    a feasibility-preserving coarse ceiling quantum (``exact_quantum=False, certificate_valid=False``).
    """
    n_comp = len(components)
    if n_comp == 0:
        raise ValueError("components must be non-empty")
    budget = _validate_int(budget_params, "budget_params", min_val=0)
    max_b = _validate_int(max_bins, "max_bins", min_val=1)
    dev = torch.device("cpu") if device is None else torch.device(device)

    min_costs: List[int] = []
    all_deltas: List[int] = []
    seen_comp_names = set()
    for c in components:
        if c.name in seen_comp_names:
            raise ValueError(f"Duplicate component name {c.name!r}")
        seen_comp_names.add(c.name)
        if not c.options:
            raise ValueError(f"Component {c.name!r} has no options")
        seen_labels = set()
        c_min = None
        for opt in c.options:
            p = _validate_int(opt.params, f"{c.name}.{opt.label}.params", min_val=0)
            _ = _validate_float(opt.kl_distortion, f"{c.name}.{opt.label}.kl_distortion", min_val=0.0)
            if opt.label in seen_labels:
                raise ValueError(f"Duplicate option label {opt.label!r} in component {c.name!r}")
            seen_labels.add(opt.label)
            c_min = p if c_min is None else min(c_min, p)
        assert c_min is not None
        min_costs.append(c_min)
        for opt in c.options:
            d_p = int(opt.params) - c_min
            if d_p > 0:
                all_deltas.append(d_p)

    min_spend = sum(min_costs)
    if budget < min_spend:
        raise ValueError(f"Infeasible budget_params={budget} < minimum spend {min_spend}")
    rem_budget = budget - min_spend

    # Determine exact GCD quantum when quantum is None; fail closed if exceeding max_bins without coarser quantum
    if quantum is None:
        g = 0
        for d_p in all_deltas:
            g = math.gcd(g, d_p)
        q = max(1, g)
        if rem_budget // q > max_b:
            q = max(1, (rem_budget + max_b - 1) // max_b)
    else:
        q = _validate_int(quantum, "quantum", min_val=1)

    b_q = rem_budget // q
    if b_q > max_b:
        raise ValueError(f"DP bins b_q={b_q} exceeds max_bins={max_b}; pass a larger quantum or max_bins")

    # Ceiling-quantized shifted costs guarantee exact feasibility (spend <= budget_params) even if q doesn't divide deltas
    shifted_costs: List[List[int]] = []
    for i, c in enumerate(components):
        mc = min_costs[i]
        shifted_costs.append([(int(opt.params) - mc + q - 1) // q for opt in c.options])

    n_bins = b_q + 1
    inf_val = float("inf")
    dp = torch.full((n_comp + 1, n_bins), inf_val, device=dev, dtype=torch.float64)
    back_opt = torch.full((n_comp, n_bins), -1, device=dev, dtype=torch.int64)
    back_bin = torch.full((n_comp, n_bins), -1, device=dev, dtype=torch.int64)
    dp[0, 0] = 0.0
    bin_idx = torch.arange(n_bins, device=dev, dtype=torch.int64)

    # Fully vectorized transitions across all n_bins simultaneously (0 Python loop over bins, 0 nonzero!)
    with _no_autocast_ctx():
        for i, c in enumerate(components):
            prev = dp[i]  # [n_bins]
            cur_best = torch.full((n_bins,), inf_val, device=dev, dtype=torch.float64)
            cur_opt = torch.full((n_bins,), -1, device=dev, dtype=torch.int64)
            cur_prev = torch.full((n_bins,), -1, device=dev, dtype=torch.int64)
            for j, opt in enumerate(c.options):
                cj = shifted_costs[i][j]
                if cj >= n_bins:
                    continue
                dj = float(opt.kl_distortion)
                # Candidate value at target bin b = prev[b - cj] + dj for b >= cj
                cand_slice = prev[: n_bins - cj] + dj
                tgt_slice = cur_best[cj:]
                better = cand_slice < tgt_slice
                cur_best[cj:] = torch.where(better, cand_slice, tgt_slice)
                cur_opt[cj:] = torch.where(better, torch.full_like(cur_opt[cj:], j), cur_opt[cj:])
                cur_prev[cj:] = torch.where(better, bin_idx[: n_bins - cj], cur_prev[cj:])
            dp[i + 1] = cur_best
            back_opt[i] = cur_opt
            back_bin[i] = cur_prev

        best_loss_t, best_b_t = dp[n_comp].min(dim=0)

        # Pure device-side backtracking (0 L-scaling .item() syncs; clamp guards all-overflow DP against IndexError; NB1!)
        sel_idx_dev = torch.empty((n_comp,), device=dev, dtype=torch.int64)
        cur_b_dev = best_b_t.reshape(())
        valid_path = torch.isfinite(best_loss_t)
        for i in range(n_comp - 1, -1, -1):
            safe_b = cur_b_dev.clamp(0, n_bins - 1)
            opt_i = back_opt[i].index_select(0, safe_b.unsqueeze(0)).squeeze(0)
            valid_path = valid_path & (cur_b_dev >= 0) & (cur_b_dev < n_bins) & (opt_i >= 0)
            sel_idx_dev[i] = opt_i
            cur_b_dev = back_bin[i].index_select(0, safe_b.unsqueeze(0)).squeeze(0)

    packed_dp = torch.cat(
        (best_loss_t.reshape(1), valid_path.to(dtype=torch.float64).reshape(1), sel_idx_dev.to(dtype=torch.float64))
    ).tolist()
    best_loss_f = float(packed_dp[0])
    if (not math.isfinite(best_loss_f)) or (float(packed_dp[1]) <= 0.5):
        raise ValueError(f"Infeasible or overflowed quantized DP budget={budget_params} (quantum={q})")
    sel_indices = [int(round(x)) for x in packed_dp[2:]]

    sel_opts: Dict[str, ComponentOptionV73] = {}
    tot_params = 0
    sel_d_list: List[float] = []
    for i, c in enumerate(components):
        opt = c.options[sel_indices[i]]
        sel_opts[c.name] = opt
        tot_params += int(opt.params)
        sel_d_list.append(float(opt.kl_distortion))
    try:
        tot_kl = float(math.fsum(sel_d_list))
    except OverflowError as exc:
        raise ValueError(f"Overflowed exact distortion sum for quantized DP budget={budget_params}") from exc
    if not math.isfinite(tot_kl):
        raise ValueError(f"Non-finite distortion sum for quantized DP budget={budget_params}")

    exact_quant = all((int(opt.params) - min_costs[i]) % q == 0 for i, c in enumerate(components) for opt in c.options)
    res = JointDPResultV73(
        selected_indices=sel_indices,
        selected_options=sel_opts,
        total_params=int(tot_params),
        total_kl_distortion=float(tot_kl),
        budget_params=int(budget),
        quantum=int(q),
        exact_quantum=bool(exact_quant),
        dp_table_shape=(n_comp + 1, n_bins),
        certificate_valid=False,
        bellman_approx_slack=float("inf"),
        _dp_table=dp,
        _shifted_costs=shifted_costs,
        _min_spend=int(min_spend),
    )
    ok_cert, approx_slack = _verify_joint_bellman_with_slack_v73(components, res, check_published_slack=False)
    res.bellman_approx_slack = float(approx_slack)
    res.certificate_valid = bool(ok_cert) and verify_joint_bellman_certificate_v73(components, res)
    return res


@torch.no_grad()
def _verify_joint_bellman_with_slack_v73(
    components: Sequence[ComponentSpecV73],
    dp_res: JointDPResultV73,
    *,
    check_published_slack: bool = True,
) -> Tuple[bool, float]:
    """Tamper-proof independent verifier for Lean ``jointBellman`` & ``jointBellmanApprox`` (closes ``R2-B4`` & ``NB1``).

    Reconstructs component minima, shifted costs, exact quantum, expected bin count, total spend,
    exact rational total distortion, and option identities strictly from ``components`` (never
    trusting cached fields on ``dp_res``!). Rejects ``NaN`` and ``-inf`` anywhere in the potential
    table, computes conservative real-valued TwoSum upper bounds ``(eps_bell, eps_tight, eps_end)``
    over ``R`` (assuming standard IEEE-754 binary64 gradual underflow, failing closed on any
    intermediate overflow or rational-to-float ``OverflowError``), combines
    ``N * (eps_bell + eps_tight) + eps_end`` using exact ``Fraction`` rounded upward, and
    (when ``check_published_slack=True``) verifies that ``dp_res.bellman_approx_slack``
    is finite, nonnegative, and ``>= recomputed_slack``.
    """
    inf_f = float("inf")
    n_comp = len(components)
    if n_comp == 0 or dp_res._dp_table is None:
        return False, inf_f
    if not isinstance(dp_res.budget_params, int) or isinstance(dp_res.budget_params, bool) or dp_res.budget_params < 0:
        return False, inf_f
    if not isinstance(dp_res.quantum, int) or isinstance(dp_res.quantum, bool) or dp_res.quantum < 1:
        return False, inf_f
    if not isinstance(dp_res.exact_quantum, bool) or not dp_res.exact_quantum:
        return False, inf_f
    if len(dp_res.selected_indices) != n_comp:
        return False, inf_f

    budget = int(dp_res.budget_params)
    q = int(dp_res.quantum)

    seen_names = set()
    min_costs: List[int] = []
    recomp_sc: List[List[int]] = []
    for c in components:
        if c.name in seen_names or not c.options:
            return False, inf_f
        seen_names.add(c.name)
        seen_lbls = set()
        c_min: Optional[int] = None
        for opt in c.options:
            if (
                isinstance(opt.params, bool)
                or not isinstance(opt.params, int)
                or opt.params < 0
                or isinstance(opt.kl_distortion, bool)
                or not isinstance(opt.kl_distortion, (int, float))
                or (not math.isfinite(float(opt.kl_distortion)))
                or float(opt.kl_distortion) < 0.0
                or opt.label in seen_lbls
            ):
                return False, inf_f
            seen_lbls.add(opt.label)
            c_min = opt.params if c_min is None else min(c_min, opt.params)
        assert c_min is not None
        min_costs.append(c_min)
        row_sc: List[int] = []
        for opt in c.options:
            delta = int(opt.params) - c_min
            if delta % q != 0:
                return False, inf_f
            row_sc.append(delta // q)
        recomp_sc.append(row_sc)

    min_spend = sum(min_costs)
    if budget < min_spend:
        return False, inf_f
    exp_n_bins = (budget - min_spend) // q + 1

    dp = dp_res._dp_table
    if not isinstance(dp, torch.Tensor) or dp.ndim != 2 or not dp.dtype.is_floating_point:
        return False, inf_f
    if tuple(int(s) for s in dp.shape) != (n_comp + 1, exp_n_bins):
        return False, inf_f
    if tuple(dp_res.dp_table_shape) != (n_comp + 1, exp_n_bins):
        return False, inf_f
    if dp_res._shifted_costs is not None and dp_res._shifted_costs != recomp_sc:
        return False, inf_f

    if set(dp_res.selected_options.keys()) != seen_names:
        return False, inf_f
    true_params = 0
    true_kl_frac = Fraction(0)
    sel_bins: List[int] = [0]
    for i, c in enumerate(components):
        j = dp_res.selected_indices[i]
        if isinstance(j, bool) or not isinstance(j, int) or j < 0 or j >= len(c.options):
            return False, inf_f
        opt = c.options[j]
        if dp_res.selected_options.get(c.name) != opt:
            return False, inf_f
        true_params += int(opt.params)
        true_kl_frac += Fraction(float(opt.kl_distortion))
        b_nxt = sel_bins[-1] + recomp_sc[i][j]
        if b_nxt >= exp_n_bins:
            return False, inf_f
        sel_bins.append(b_nxt)

    try:
        true_kl = float(true_kl_frac)
    except OverflowError:
        return False, inf_f
    if not math.isfinite(true_kl):
        return False, inf_f
    tol = 1e-11 * max(1.0, true_kl)
    if true_params > budget or dp_res.total_params != true_params:
        return False, inf_f
    if not math.isfinite(float(dp_res.total_kl_distortion)):
        return False, inf_f
    try:
        dist_diff = float(abs(Fraction(float(dp_res.total_kl_distortion)) - true_kl_frac))
    except OverflowError:
        return False, inf_f
    if (not math.isfinite(dist_diff)) or dist_diff > tol:
        return False, inf_f

    dp64 = dp.detach().to(dtype=torch.float64)
    dev = dp64.device
    bad_entries = torch.isnan(dp64).any() | torch.isneginf(dp64).any()
    zeros_0 = torch.zeros((), device=dev, dtype=torch.float64)

    # 1. hbell: exact real-valued TwoSum upper bound on max(0, P(i+1, b + c_ij) - (P(i, b) + D_ij))
    eps_bell_t = zeros_0.clone()
    bell_inf_viol = torch.full((), False, device=dev, dtype=torch.bool)
    for i, c in enumerate(components):
        prev = dp64[i]
        nxt = dp64[i + 1]
        for j, opt in enumerate(c.options):
            cj = recomp_sc[i][j]
            if cj >= exp_n_bins:
                continue
            lhs = nxt[cj:]
            prev_sl = prev[: exp_n_bins - cj]
            prev_fin = torch.isfinite(prev_sl)
            lhs_fin = torch.isfinite(lhs)
            bell_inf_viol = bell_inf_viol | (prev_fin & (~lhs_fin)).any()
            both_fin = prev_fin & lhs_fin
            lhs_s = torch.where(both_fin, lhs, torch.zeros_like(lhs))
            prev_s = torch.where(both_fin, prev_sl, torch.zeros_like(prev_sl))
            one_ub, _ = _real_sub_sum_bounds_f64(lhs_s, prev_s, float(opt.kl_distortion))
            gap = torch.where(both_fin, one_ub, zeros_0)
            eps_bell_t = torch.maximum(eps_bell_t, gap.amax())

    # 2. htight: exact real-valued TwoSum upper bound on |P(i+1, b_{i+1}) - (P(i, b_i) + D_i(a_i))|
    path_i = torch.arange(n_comp + 1, device=dev, dtype=torch.int64)
    path_b = torch.tensor(sel_bins, device=dev, dtype=torch.int64)
    p_path = dp64[path_i, path_b]  # [n_comp + 1]
    d_sel = torch.tensor(
        [float(components[i].options[dp_res.selected_indices[i]].kl_distortion) for i in range(n_comp)],
        device=dev,
        dtype=torch.float64,
    )
    path_fin = torch.isfinite(p_path).all()
    p_path_s = torch.where(torch.isfinite(p_path), p_path, torch.zeros_like(p_path))
    p00_err_t = p_path_s[0].abs()
    _, abs_tight_ub = _real_sub_sum_bounds_f64(p_path_s[1:], p_path_s[:-1], d_sel)
    eps_tight_t = abs_tight_ub.amax()

    # 3. hend: exact real-valued TwoSum upper bound on max(0, P(N, spend(N)) - min_b P(N, b))
    p_end_t = p_path_s[n_comp]
    p_min_raw = dp64[n_comp].amin()
    end_fin = torch.isfinite(p_min_raw)
    p_min_s = torch.where(end_fin, p_min_raw, zeros_0)
    eps_end_t, _ = _real_sub_sum_bounds_f64(p_end_t, p_min_s, 0.0)

    # ONE single batched host readout!
    chk = torch.stack(
        (
            bad_entries.to(dtype=torch.float64),
            bell_inf_viol.to(dtype=torch.float64),
            (path_fin & end_fin).to(dtype=torch.float64),
            p00_err_t,
            eps_bell_t,
            eps_tight_t,
            eps_end_t,
        )
    ).tolist()
    if chk[0] > 0.5 or chk[1] > 0.5 or chk[2] <= 0.5:
        return False, inf_f
    p00_err, eps_bell, eps_tight, eps_end = [float(x) for x in chk[3:]]
    if not all(math.isfinite(x) for x in (p00_err, eps_bell, eps_tight, eps_end)):
        return False, inf_f

    # Exact rational combination N * (eps_bell + eps_tight) + eps_end rounded UP over R (Lean jointBellmanApprox!)
    # Fail closed on OverflowError or non-finite binary64 conversion (NB1!)
    slack_frac = Fraction(n_comp) * (Fraction(eps_bell) + Fraction(eps_tight)) + Fraction(eps_end)
    try:
        approx_slack = float(slack_frac)
    except OverflowError:
        return False, inf_f
    if not math.isfinite(approx_slack):
        return False, inf_f
    if Fraction(approx_slack) < slack_frac:
        approx_slack = math.nextafter(approx_slack, float("inf"))
        if not math.isfinite(approx_slack):
            return False, inf_f

    ok = (p00_err <= tol) and (eps_bell <= tol) and (eps_tight <= tol) and (eps_end <= tol)
    if ok and check_published_slack:
        pub = dp_res.bellman_approx_slack
        if (
            isinstance(pub, bool)
            or not isinstance(pub, (int, float))
            or (not math.isfinite(float(pub)))
            or float(pub) < 0.0
            or Fraction(float(pub)) < slack_frac
        ):
            return False, approx_slack
    return bool(ok), approx_slack


def verify_joint_bellman_certificate_v73(
    components: Sequence[ComponentSpecV73],
    dp_res: JointDPResultV73,
) -> bool:
    """Explicitly & independently verify ALL 4 hypotheses of Lean ``jointBellman`` / ``jointBellmanApprox``."""
    ok, _ = _verify_joint_bellman_with_slack_v73(components, dp_res, check_published_slack=True)
    return bool(ok)


# =============================================================================
# 4. Reference Qwen3.5-0.8B & 4B Parameter Catalogs (Exact HF Shapes & Lean Flagship)
# =============================================================================


def build_qwen35_0p8b_reference_catalog() -> Tuple[int, List[ComponentSpecV73]]:
    """Exact ``Qwen/Qwen3.5-0.8B`` (``752,393,024`` tied text params) catalog matching Lean ``flagship``.

    Derived directly from published HF ``Qwen/Qwen3.5-0.8B`` text layer dimensions
    (``V=248,320, d=1024, L=24`` = 18 GatedDeltaNet + 6 Full-Attention, ``ffn=3584``):
      - Tied embedding/lm_head: ``248,320 * 1024 = 254,279,680`` (``33.80%``)
      - 24 SwiGLU FFNs (``3 * 1024 * 3584``): ``264,241,152`` (``35.12%``)
      - 18 Linear Attention (GatedDeltaNet): ``189,778,752`` (``25.22%``)
      - 6 Full Attention: ``44,043,264`` (``5.85%``)
      - Layer & final RMSNorms (``(2*24 + 1) * 1024``): ``50,176`` (``0.01%``)
      - Exact sum: ``752,393,024``!

    Note: Per-option ``kl_distortion`` values are illustrative scenario calibration tables for
    reproducing the exact discrete allocation hierarchy (not measured language-model KL). At the
    20% budget (``601,914,419``), the exact Bellman optimum selects ``H32768_r384`` (``116,719,616``
    vocab) + full mixers (``Delta_128``, ``AttnO_1024``) + ``9x3328 + 15x3456`` FFNs
    (``core=485,137,216``) = **``601,856,832``** total params (``-150,536,192``, ``-20.008%``),
    matching Lean ``Chord.V73.Vocab.flagship`` 1-to-1!
    """
    v_sz, d_m = 248320, 1024
    # Exact HF Qwen/Qwen3.5-0.8B text layer counts (0 magic subtraction!):
    # 18 GatedDeltaNet layers: qkv(6144) + z(2048) + out(2048) = 10*d*1024 linear + b/a/conv/dt/A/norm fixed
    delta_lin_full = 18 * (d_m * 6144 + d_m * 2048 + 2048 * d_m)  # 188,743,680
    delta_aux_fixed = 18 * (d_m * 16 + d_m * 16 + 6144 * 4 + 16 + 16 + 128)  # 1,035,072
    delta_layer_total = delta_lin_full + delta_aux_fixed  # 189,778,752
    # 6 Full-Attention layers: q_proj(4096) + k(512) + v(512) + qk_norm(512) + o_proj(2048*d)
    attn_o_full = 6 * (2048 * d_m)  # 12,582,912
    attn_qkv_norm_fixed = 6 * (d_m * 4096 + d_m * 512 + d_m * 512 + 256 + 256)  # 31,460,352
    attn_layer_total = attn_qkv_norm_fixed + attn_o_full  # 44,043,264
    norms_total = (2 * 24 + 1) * d_m  # 50,176
    ffn_full_total = 24 * 3 * d_m * 3584  # 264,241,152
    vocab_full_total = v_sz * d_m  # 254,279,680
    total_orig = vocab_full_total + ffn_full_total + delta_layer_total + attn_layer_total + norms_total
    assert total_orig == 752_393_024

    vocab_opts = (
        ComponentOptionV73("V_full", vocab_storage_params(d_m, v_sz, 0, 0), 0.0, {"v_head": v_sz, "r": 0}),
        ComponentOptionV73("H65536_r832", vocab_storage_params(d_m, 65536, v_sz - 65536, 832), 0.0025, {"v_head": 65536, "r": 832}),
        ComponentOptionV73("H65536_r640", vocab_storage_params(d_m, 65536, v_sz - 65536, 640), 0.0065, {"v_head": 65536, "r": 640}),
        ComponentOptionV73("H32768_r384", vocab_storage_params(d_m, 32768, v_sz - 32768, 384), 0.0220, {"v_head": 32768, "r": 384}),
        ComponentOptionV73("H24576_r256", vocab_storage_params(d_m, 24576, v_sz - 24576, 256), 0.0680, {"v_head": 24576, "r": 256}),
        ComponentOptionV73("H16384_r192", vocab_storage_params(d_m, 16384, v_sz - 16384, 192), 0.1350, {"v_head": 16384, "r": 192}),
    )
    delta_fixed_base = delta_aux_fixed + norms_total
    delta_opts = (
        ComponentOptionV73("Delta_128", delta_fixed_base + delta_lin_full, 0.0, {"delta_dim": 128}),
        ComponentOptionV73("Delta_112", delta_fixed_base + (delta_lin_full * 7) // 8, 0.065, {"delta_dim": 112}),
        ComponentOptionV73("Delta_96", delta_fixed_base + (delta_lin_full * 6) // 8, 0.145, {"delta_dim": 96}),
        ComponentOptionV73("Delta_64", delta_fixed_base + (delta_lin_full * 4) // 8, 0.360, {"delta_dim": 64}),
    )
    attn_opts = (
        ComponentOptionV73("AttnO_1024", attn_qkv_norm_fixed + attn_o_full, 0.0, {"attn_o": 1024}),
        ComponentOptionV73("AttnO_576", attn_qkv_norm_fixed + (attn_o_full * 9) // 16, 0.075, {"attn_o": 576}),
        ComponentOptionV73("AttnO_448", attn_qkv_norm_fixed + (attn_o_full * 7) // 16, 0.130, {"attn_o": 448}),
    )

    components: List[ComponentSpecV73] = [
        ComponentSpecV73("vocab", vocab_opts),
        ComponentSpecV73("delta_mixers", delta_opts),
        ComponentSpecV73("attn_mixers", attn_opts),
    ]
    ffn_widths = (1536, 2048, 2560, 2944, 3072, 3200, 3328, 3456, 3584)
    for ell in range(24):
        depth_w = 1.0 + 0.35 * ((2.0 * ell / 23.0 - 1.0) ** 2)
        opts_l = tuple(
            ComponentOptionV73(
                f"w{w}",
                3 * d_m * w,
                float(depth_w * 0.005 * ((3584 - w) / 512.0) ** 2),
                {"ffn_width": w},
            )
            for w in ffn_widths
        )
        components.append(ComponentSpecV73(f"ffn_{ell:02d}", opts_l))

    assert sum(max(o.params for o in c.options) for c in components) == total_orig
    return total_orig, components


def build_qwen35_4b_reference_catalog() -> Tuple[int, List[ComponentSpecV73]]:
    """Exact ``Qwen/Qwen3.5-4B`` (``4,205,751,296`` tied text params) catalog from HF layer shapes.

    Derived directly from published HF ``Qwen/Qwen3.5-4B`` text layer dimensions
    (``V=248,320, d=2560, L=32`` = 24 GatedDeltaNet + 8 Full-Attention, ``ffn=9216``):
      - Tied embedding/lm_head: ``248,320 * 2560 = 635,699,200`` (``15.11%``)
      - 32 SwiGLU FFNs (``3 * 2560 * 9216``): ``2,264,924,160`` (``53.85%``)
      - 24 Linear Attention (GatedDeltaNet): ``1,011,356,160`` (``24.05%``)
      - 8 Full Attention: ``293,605,376`` (``6.98%``)
      - Layer & final RMSNorms (``(2*32 + 1) * 2560``): ``166,400`` (``0.004%``)
      - Exact sum: ``4,205,751,296``!

    Note: The uncompressed baseline ``4,205,751,296`` is derived directly from HF text layer
    shapes; compressed mixer step options (multiples of ``16,777,216``) and per-option
    ``kl_distortion`` values are illustrative allocation scenarios (not measured LM KL).
    """
    v_sz, d_m = 248320, 2560
    vocab_full = v_sz * d_m  # 635,699,200
    ffn_full_w = 9216
    ffn_full_tot = 32 * 3 * d_m * ffn_full_w  # 2,264,924,160
    # 24 GatedDeltaNet layers: qkv(8192) + z(4096) + out(4096) + b/a(32+32) + conv(8192*4) + dt/A/norm
    delta_lin_full = 24 * (d_m * 8192 + d_m * 4096 + 4096 * d_m)  # 1,006,632,960
    delta_aux_fixed = 24 * (d_m * 32 + d_m * 32 + 8192 * 4 + 32 + 32 + 128)  # 4,723,200
    delta_full = delta_lin_full + delta_aux_fixed  # 1,011,356,160
    # 8 Full-Attention layers: q_proj(8192) + k(1024) + v(1024) + o_proj(4096*d) + qk_norm(512)
    attn_o_full = 8 * (4096 * d_m)  # 83,886,080
    attn_qkv_norm_fixed = 8 * (d_m * 8192 + d_m * 1024 + d_m * 1024 + 256 + 256)  # 209,719,296
    attn_full = attn_qkv_norm_fixed + attn_o_full  # 293,605,376
    norms_full = (2 * 32 + 1) * d_m  # 166,400
    core_rest = delta_full + attn_full + norms_full  # 1,305,127,936
    total_orig = vocab_full + ffn_full_tot + core_rest
    assert total_orig == 4_205_751_296

    mixer_cut_unit = 65_536 * 256  # 16,777,216 (exact GCD-compatible step)
    vocab_opts = (
        ComponentOptionV73("V_full", vocab_storage_params(d_m, v_sz, 0, 0), 0.0, {"v_head": v_sz, "r": 0}),
        ComponentOptionV73("H49152_r1792", vocab_storage_params(d_m, 49152, v_sz - 49152, 1792), 0.0020, {"v_head": 49152, "r": 1792}),
        ComponentOptionV73("H32768_r1280", vocab_storage_params(d_m, 32768, v_sz - 32768, 1280), 0.0080, {"v_head": 32768, "r": 1280}),
        ComponentOptionV73("H32768_r1024", vocab_storage_params(d_m, 32768, v_sz - 32768, 1024), 0.0180, {"v_head": 32768, "r": 1024}),
        ComponentOptionV73("H24576_r768", vocab_storage_params(d_m, 24576, v_sz - 24576, 768), 0.0420, {"v_head": 24576, "r": 768}),
        ComponentOptionV73("H16384_r512", vocab_storage_params(d_m, 16384, v_sz - 16384, 512), 0.0950, {"v_head": 16384, "r": 512}),
    )
    mixer_opts = (
        ComponentOptionV73("Mixers_full", core_rest, 0.0, {"scale": 1.0}),
        ComponentOptionV73("Mixers_m1", core_rest - 4 * mixer_cut_unit, 0.050, {"scale": 0.95}),
        ComponentOptionV73("Mixers_m2", core_rest - 12 * mixer_cut_unit, 0.145, {"scale": 0.85}),
        ComponentOptionV73("Mixers_m3", core_rest - 24 * mixer_cut_unit, 0.340, {"scale": 0.70}),
    )
    components: List[ComponentSpecV73] = [
        ComponentSpecV73("vocab", vocab_opts),
        ComponentSpecV73("mixers", mixer_opts),
    ]
    ffn_widths = (3072, 4096, 5120, 6144, 7168, 8192, 9216)
    for ell in range(32):
        depth_w = 1.0 + 0.30 * ((2.0 * ell / 31.0 - 1.0) ** 2)
        opts_l = tuple(
            ComponentOptionV73(
                f"w{w}",
                3 * d_m * w,
                float(depth_w * 0.010 * ((ffn_full_w - w) / 1024.0) ** 2),
                {"ffn_width": w},
            )
            for w in ffn_widths
        )
        components.append(ComponentSpecV73(f"ffn_{ell:02d}", opts_l))

    assert sum(max(o.params for o in c.options) for c in components) == total_orig
    return total_orig, components


# =============================================================================
# 5. Comprehensive Self-Test (Math Oracles, Tying, #666 Purity, Flagship DP)
# =============================================================================


def run_self_test() -> Dict[str, Any]:
    """Verify every theorem, numerical contract, and #666 purity invariant on CPU."""
    from torch.utils._python_dispatch import TorchDispatchMode

    gen = torch.Generator().manual_seed(7302026)

    # 1. Exact Lean `flagship` & `counts` + Matched-Cost Two-Tier (512, 256) == Rank-384!
    v_q, d_q = 248320, 1024
    p_flag = vocab_storage_params(d_q, 32768, v_q - 32768, 384)
    assert p_flag == 116_719_616, f"Flagship vocab params {p_flag} != 116719616"
    assert 2 * p_flag < 250_000_000
    speedup_flag = (v_q * d_q) / float(p_flag)
    assert abs(speedup_flag - 2.17855) < 1e-4, f"Unexpected speedup {speedup_flag}"

    vm_m, vf_m, p_delta = compute_matched_two_tier_split(v_q - 32768, d_q, 384, 512, 256)
    assert vm_m == 107_264 and vf_m == 108_288 and p_delta == 0, f"Matched 2-tier mismatch: {(vm_m, vf_m, p_delta)}"
    p_2tier = vocab_storage_params(d_q, 32768, vm_m, 512, vf_m, 256)
    assert p_2tier == p_flag, f"2-tier params {p_2tier} != single-tier {p_flag}"

    # Verify exact FLOPs & decode bytes match on instantiated small matched-cost modules
    vm_s, vf_s, pd_s = compute_matched_two_tier_split(96, 16, 6, 8, 4)
    assert pd_s == 0
    m_1t = TiedHeadTailVocabV73(128, 16, 32, 6, dtype=torch.float64)
    m_2t = TiedHeadTailVocabV73(128, 16, 32, 8, v_mid=vm_s, r_far=4, dtype=torch.float64)
    assert m_1t.count_parameters() == m_2t.count_parameters()
    assert m_1t.lm_head_flops(17) == m_2t.lm_head_flops(17)
    assert m_1t.lm_head_flops(17, include_backward=True) == m_2t.lm_head_flops(17, include_backward=True)
    assert m_1t.decode_read_bytes(bytes_per_elem=2) == m_2t.decode_read_bytes(bytes_per_elem=2)

    # 2. Identity exactness (V_head == V -> 0.0 error), strict embed/lm_head tying, & chunked KL/NLL parity!
    v_t, d_t = 96, 16
    e_raw = torch.randn((v_t, d_t), generator=gen, dtype=torch.float64) * 0.4
    b_raw = torch.randn((v_t,), generator=gen, dtype=torch.float64) * 0.1
    h_cal = [torch.randn((2, 12, d_t), generator=gen, dtype=torch.float64) for _ in range(2)]
    ids_cal = [torch.randint(0, v_t, (2, 12), generator=gen, dtype=torch.long) for _ in range(2)]
    met_s = collect_vocab_metrics_streamed_v73(
        e_raw, h_cal, input_id_batches=ids_cal, lm_head_bias=b_raw, vocab_chunk_size=23, tok_chunk_size=11
    )

    # Verify streamed H_out and p_out match exact dense formulas to < 1e-13!
    h_all_2d = torch.cat([x.reshape(-1, d_t) for x in h_cal], dim=0)
    h_out_ref = (h_all_2d.T @ h_all_2d) / float(h_all_2d.shape[0])
    p_out_ref = F.softmax(h_all_2d @ e_raw.T + b_raw.unsqueeze(0), dim=-1).mean(dim=0)
    stream_h_err = float((met_s.h_out - h_out_ref).abs().max().item())
    stream_p_err = float((met_s.p_out - p_out_ref).abs().max().item())
    assert stream_h_err < 1e-13 and stream_p_err < 1e-13, f"Streamed metrics err: {stream_h_err}, {stream_p_err}"

    res_id = compile_tied_head_tail_vocab_v73(e_raw, met_s, v_head=v_t, r_mid=0, lm_head_bias=b_raw)
    id_err = float((res_id.module.reconstruct_dense() - e_raw).abs().max().item())
    assert id_err == 0.0, f"Identity V_head == V error {id_err} != 0.0"

    # Strict embed <-> lm_head tying + chunked KL/NLL parity across 1-tier, 2-tier, V_head=0, r=0, and all dtypes!
    max_tie_err = 0.0
    max_chunk_kl_err = 0.0
    for vh_c, rm_c, vm_c, rf_c in (
        (v_t, 0, None, 0),
        (24, 6, None, 0),
        (24, 8, 36, 4),
        (0, 6, None, 0),
        (16, 0, None, 0),
    ):
        comp_c = compile_tied_head_tail_vocab_v73(
            e_raw, met_s, v_head=vh_c, r_mid=rm_c, v_mid=vm_c, r_far=rf_c, lm_head_bias=b_raw, als_iters=2
        )
        mod_c = comp_c.module
        e_rec = mod_c.reconstruct_dense()
        all_ids = torch.arange(v_t, dtype=torch.long)
        e_emb = mod_c.embed(all_ids)
        emb_err = float((e_emb - e_rec).abs().max().item())
        z_lm = mod_c.lm_head(h_all_2d)
        z_ref = h_all_2d @ e_emb.T + b_raw.unsqueeze(0)
        lm_err = float((z_lm - z_ref).abs().max().item())
        max_tie_err = max(max_tie_err, emb_err, lm_err)
        assert emb_err < 1e-13 and lm_err < 1e-12, f"Tying mismatch ({vh_c},{rm_c},{vm_c},{rf_c}): {emb_err}, {lm_err}"

        # Chunked KL/NLL vs dense logits
        tgt_ids = torch.randint(0, v_t, (h_all_2d.shape[0],), generator=gen, dtype=torch.long)
        chk_res = chunked_vocab_kl_and_nll(
            mod_c, h_all_2d, e_raw, h_all_2d, b_teacher=b_raw, target_ids=tgt_ids, vocab_chunk_size=19, tok_chunk_size=13
        )
        lp_t = F.log_softmax(h_all_2d @ e_raw.T + b_raw.unsqueeze(0), dim=-1)
        lp_s = F.log_softmax(z_lm, dim=-1)
        kl_ref = float((lp_t.exp() * (lp_t - lp_s)).sum(dim=-1).mean().item())
        nll_ref = float((-lp_s.gather(1, tgt_ids.unsqueeze(1)).squeeze(1)).mean().item())
        max_chunk_kl_err = max(max_chunk_kl_err, abs(chk_res["kl_T_to_S"] - kl_ref), abs(chk_res["nll"] - nll_ref))
        assert abs(chk_res["kl_T_to_S"] - kl_ref) < 1e-12 and abs(chk_res["nll"] - nll_ref) < 1e-12

    # 3. Autograd parity on BOTH embed() and lm_head() (strictly tied shared gradients!)
    mod_ag = compile_tied_head_tail_vocab_v73(e_raw, met_s, v_head=20, r_mid=8, v_mid=36, r_far=4).module
    h_ag = torch.randn((2, 7, d_t), generator=gen, dtype=torch.float64, requires_grad=True)
    ids_ag = torch.randint(0, v_t, (2, 7), generator=gen, dtype=torch.long)
    loss_ag = mod_ag.embed(ids_ag).pow(2).mean() + mod_ag.lm_head(h_ag).pow(2).mean()
    loss_ag.backward()
    for pname, p in mod_ag.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"Bad grad on {pname}"
    assert h_ag.grad is not None and bool(torch.isfinite(h_ag.grad).all().item())

    # 4. Two-Metric Weighted vs Euclidean SVD Separation Witness (KL_weighted < KL_euclid!)
    # Construct anisotropic hidden covariance H_out + Zipfian token frequencies + anisotropic H_in:
    # Dimensions 0..3 carry 100x higher output variance; tokens 0..15 carry 90% probability mass!
    v_sep, d_sep = 80, 12
    scales_h = torch.tensor([10.0, 9.0, 8.0, 7.0, 0.3, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2], dtype=torch.float64)
    h_sep = torch.randn((128, d_sep), generator=gen, dtype=torch.float64) * scales_h.unsqueeze(0)
    # Embedding has large noise on unimportant dims 4..11 and structured signal on important dims 0..3
    e_sep = torch.randn((v_sep, d_sep), generator=gen, dtype=torch.float64)
    e_sep[:, :4] *= 0.25
    e_sep[:, 4:] *= 3.0
    e_sep[:16, :4] *= 2.5
    met_sep = collect_vocab_metrics_streamed_v73(e_sep, [h_sep], vocab_chunk_size=29, tok_chunk_size=32)
    # Add genuinely distinct anisotropic input sensitivity H_in (highlighting dims 4..5!)
    h_in_sep = torch.diag(torch.tensor([1.0, 1.0, 1.0, 1.0, 20.0, 18.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float64))
    p_in_sep = torch.linspace(2.0, 0.1, v_sep, dtype=torch.float64)
    p_in_sep = p_in_sep / p_in_sep.sum()
    met_sep.h_in = h_in_sep
    met_sep.p_in = p_in_sep
    met_euclid = VocabMetricsV73(
        h_out=torch.eye(d_sep, dtype=torch.float64),
        p_out=torch.full((v_sep,), 1.0 / float(v_sep), dtype=torch.float64),
        n_tokens=128,
    )
    res_w_out = compile_tied_head_tail_vocab_v73(e_sep, met_sep, v_head=8, r_mid=4, lambda_in=0.0, als_iters=2)
    res_euc = compile_tied_head_tail_vocab_v73(e_sep, met_euclid, v_head=8, r_mid=4, lambda_in=0.0, als_iters=0)
    kl_w = chunked_vocab_kl_and_nll(res_w_out.module, h_sep, e_sep, h_sep, vocab_chunk_size=29)["kl_T_to_S"]
    kl_euc = chunked_vocab_kl_and_nll(res_euc.module, h_sep, e_sep, h_sep, vocab_chunk_size=29)["kl_T_to_S"]
    assert kl_w < 0.25 * kl_euc, f"Weighted EY failed to beat Euclidean SVD: kl_w={kl_w:.4e} vs kl_euc={kl_euc:.4e}"

    # Verify two-metric ALS strictly improves (or matches) exact coupled two-metric loss with non-zero H_in!
    res_2m_0 = compile_tied_head_tail_vocab_v73(e_sep, met_sep, v_head=8, r_mid=4, lambda_in=1.0, als_iters=0)
    res_2m_4 = compile_tied_head_tail_vocab_v73(e_sep, met_sep, v_head=8, r_mid=4, lambda_in=1.0, als_iters=4)
    assert res_2m_4.diagnostics["two_metric_loss_final"] <= res_2m_0.diagnostics["two_metric_loss_final"] + 1e-12
    assert res_2m_4.diagnostics["two_metric_loss_final"] < res_2m_4.diagnostics["two_metric_loss_initial"]

    # 5. Optimal Terminal d-dim Gain Fit (Lean gainOptimalAffineRidge) + Exact gainFold (incl. biased lm_head!)
    g_star, g_diag = fit_terminal_gain_v73(
        res_euc.module, h_sep, e_sep, h_sep, ridge=1e-4, newton_iters=6, cg_iters=12, vocab_chunk_size=29, tok_chunk_size=32
    )
    kl_after_g = chunked_vocab_kl_and_nll(
        res_euc.module, h_sep, e_sep, h_sep, terminal_gain=g_star, vocab_chunk_size=29
    )["kl_T_to_S"]
    assert kl_after_g < kl_euc and g_diag["kkt_grad_linf"] < 1e-6, (
        f"Terminal gain fit failed: {kl_euc:.4e} -> {kl_after_g:.4e}, kkt={g_diag['kkt_grad_linf']:.2e}"
    )
    # Verify biased lm_head obj_before == exact KL(p_T || p_S)!
    res_euc_b = compile_tied_head_tail_vocab_v73(
        e_sep, met_euclid, v_head=8, r_mid=4, lambda_in=0.0, als_iters=0, lm_head_bias=torch.randn((v_sep,), generator=gen, dtype=torch.float64) * 0.2
    )
    _, g_diag_b = fit_terminal_gain_v73(
        res_euc_b.module, h_sep, e_sep, h_sep, ridge=0.0, newton_iters=2, cg_iters=8, vocab_chunk_size=29, tok_chunk_size=32
    )
    kl_euc_b_ref = chunked_vocab_kl_and_nll(res_euc_b.module, h_sep, e_sep, h_sep, vocab_chunk_size=29)["kl_T_to_S"]
    assert abs(g_diag_b["obj_before"] - kl_euc_b_ref) < 1e-11, (
        f"Biased fit_terminal_gain obj_before {g_diag_b['obj_before']} != exact KL {kl_euc_b_ref}"
    )
    # Verify rank-deficient two-metric compile (rank 2 embedding compiled with r_mid=6) stays 100% finite!
    e_rd = torch.randn((v_sep, 2), generator=gen, dtype=torch.float64) @ torch.randn((2, d_sep), generator=gen, dtype=torch.float64)
    res_rd = compile_tied_head_tail_vocab_v73(e_rd, met_sep, v_head=8, r_mid=6, lambda_in=1.0, als_iters=2)
    assert float((res_rd.module.reconstruct_dense() - e_rd).abs().max().item()) < 1e-11

    # Verify rank-deficient H_out (N < d_sep) + rank-deficient H_in + weight_floor_rel=0.0 disjoint p_out/p_in!
    h_low_rank = torch.randn((4, d_sep), generator=gen, dtype=torch.float64)
    h_out_lr = (h_low_rank.T @ h_low_rank) / 4.0
    h_in_lr = torch.diag(torch.tensor([3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    p_out_disj = torch.zeros((v_sep,), dtype=torch.float64)
    p_out_disj[: v_sep // 2] = 1.0 / float(v_sep // 2)
    p_in_disj = torch.zeros((v_sep,), dtype=torch.float64)
    p_in_disj[v_sep // 2 :] = 1.0 / float(v_sep - v_sep // 2)
    met_disj = VocabMetricsV73(h_out=h_out_lr, p_out=p_out_disj, h_in=h_in_lr, p_in=p_in_disj, n_tokens=4)
    res_disj = compile_tied_head_tail_vocab_v73(
        e_sep, met_disj, v_head=6, r_mid=4, lambda_in=1.0, weight_floor_rel=0.0, als_iters=3
    )
    assert bool(torch.isfinite(res_disj.module.reconstruct_dense()).all().item())
    tr_disj = res_disj.diagnostics["als_loss_trace"]
    for idx_tr in range(1, len(tr_disj)):
        assert tr_disj[idx_tr] <= tr_disj[idx_tr - 1] + 1e-12, f"ALS non-monotone on rank-def disjoint: {tr_disj}"

    # Verify exact Lean weightedEY single-metric global optimality (v_head=0 matches exact weighted SVD tail energy!)
    res_wey = compile_tied_head_tail_vocab_v73(e_sep, met_sep, v_head=0, r_mid=4, lambda_in=0.0, weight_floor_rel=0.0, als_iters=0)
    h_out_s_ref, _, _, _ = _psd_sym_sqrt_and_inv_sqrt_f64(met_sep.h_out, ridge_rel=1e-14)
    a_wey = torch.sqrt(0.5 * met_sep.p_out).unsqueeze(-1) * (e_sep @ h_out_s_ref)
    sv_wey = torch.linalg.svdvals(a_wey)
    wey_exact_tail = float((sv_wey[4:] ** 2).sum().item())
    assert abs(res_wey.diagnostics["two_metric_loss_final"] - wey_exact_tail) < 1e-11, (
        f"weightedEY mismatch: {res_wey.diagnostics['two_metric_loss_final']} vs {wey_exact_tail}"
    )
    assert res_wey.diagnostics["weighted_ey_tail_bound"] is not None
    assert abs(res_wey.diagnostics["weighted_ey_tail_bound"] - wey_exact_tail) < 1e-11

    # B1 + R2-B1 exact regressions: rank-deficient H_out with informative H_in, B=diag(1,1e-8), & undersampled stress!
    eye2 = torch.eye(2, dtype=torch.float64)
    h_b1 = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    j_b1 = torch.diag(torch.tensor([0.5, 2.0], dtype=torch.float64))
    p_b1 = torch.tensor([0.5, 0.5], dtype=torch.float64)
    r_b1 = compile_tied_head_tail_vocab_v73(
        eye2, VocabMetricsV73(h_b1, p_b1, j_b1, p_b1), v_head=0, r_mid=2, weight_floor_rel=0.0
    )
    assert float((r_b1.module.reconstruct_dense() - eye2).abs().max().item()) < 1e-13
    assert r_b1.diagnostics["two_metric_loss_final"] < 1e-24
    c_b1, go_b1, gi_b1, ok_b1 = _joint_simultaneous_diag_psd_pair_f64(h_b1, j_b1)
    assert bool(ok_b1.item())
    b_step_b1, ok_bs1 = _two_metric_b_step_sylvester_f64(
        eye2, eye2, 0.5 * p_b1, 0.5 * p_b1, h_b1, j_b1, c_b1, go_b1, gi_b1
    )
    assert bool(ok_bs1.item()) and float((b_step_b1 - eye2).abs().max().item()) < 1e-13
    # R2-B1 scaled basis B = diag(1, 1e-8) with H=diag(1,0), J=diag(0,1): exact 0.0 loss (never discarded!)
    j_orth = torch.diag(torch.tensor([0.0, 1.0], dtype=torch.float64))
    b_scaled = torch.diag(torch.tensor([1.0, 1e-8], dtype=torch.float64))
    _, _, res_sc, _, _, ok_sc = _two_metric_u_step_and_residuals_f64(
        eye2, 0.5 * p_b1, 0.5 * p_b1, b_scaled, h_b1, j_orth, h_b1, j_orth
    )
    assert bool(ok_sc.item()) and float(res_sc.sum().item()) < 1e-24
    # N1: rank-0 weighted_ey_tail_bound reports exact discarded energy (0.5, not 0.0!)
    r_n1 = compile_tied_head_tail_vocab_v73(
        eye2, VocabMetricsV73(eye2, p_b1), v_head=0, r_mid=0, lambda_in=0.0, weight_floor_rel=0.0, als_iters=0
    )
    assert abs(float(r_n1.diagnostics["weighted_ey_tail_bound"]) - 0.5) < 1e-12

    # B2 + R2-B2 + R2-B3 exact regressions: FP16 sparse-input seed-7 (100% finite fresh logits, exact loss match!)
    r_b2_s = compile_tied_head_tail_vocab_v73(
        eye2, VocabMetricsV73(h_b1, p_b1, eye2, p_b1), v_head=0, r_mid=2, target_dtype=torch.float16
    )
    assert bool(torch.isfinite(r_b2_s.module.b_tail).all().item())
    assert float((r_b2_s.module.reconstruct_dense(dtype=torch.float64) - eye2).abs().max().item()) < 1e-3
    g7 = torch.Generator().manual_seed(7)
    e7 = torch.randn((1024, 128), generator=g7, dtype=torch.float64) * 0.02
    h7 = torch.randn((12, 128), generator=g7, dtype=torch.float64)
    ids7 = torch.randint(0, 1024, (12,), generator=g7, dtype=torch.long)
    grad7 = torch.randn((12, 128), generator=g7, dtype=torch.float64)
    met7 = collect_vocab_metrics_streamed_v73(
        e7, [h7], input_id_batches=[ids7], input_grad_batches=[grad7], vocab_chunk_size=256, tok_chunk_size=12
    )
    r7 = compile_tied_head_tail_vocab_v73(e7, met7, v_head=128, r_mid=48, target_dtype=torch.float16, als_iters=3)
    assert r7.diagnostics["deployed_params_finite"]
    assert r7.diagnostics["two_metric_loss_deployed"] < r7.diagnostics["two_metric_total_energy"]
    z7_fresh = r7.module.lm_head(torch.randn((64, 128), generator=g7, dtype=torch.float64).half())
    assert bool(torch.isfinite(z7_fresh).all().item()), "R2-B2 regression: non-finite fresh FP16 logits on seed-7"
    # R2-B1 undersampled default_h_in_eye=True (12 tokens, 3 seeds) must never falsely reject valid PSD metrics!
    for sd_b1 in (0, 1, 2):
        gs = torch.Generator().manual_seed(sd_b1)
        es = torch.randn((256, 64), generator=gs, dtype=torch.float64) * 0.02
        hs = torch.randn((12, 64), generator=gs, dtype=torch.float64)
        idss = torch.randint(0, 256, (12,), generator=gs, dtype=torch.long)
        ms = collect_vocab_metrics_streamed_v73(
            es, [hs], input_id_batches=[idss], default_h_in_eye=True, vocab_chunk_size=64, tok_chunk_size=12
        )
        rs = compile_tied_head_tail_vocab_v73(es, ms, v_head=32, r_mid=24, target_dtype=torch.float16, als_iters=3)
        assert rs.diagnostics["deployed_params_finite"] and bool(torch.isfinite(rs.module.lm_head(hs.half())).all().item())

    # R3-B1 verbatim 64-token seed=158 FP16 regression: inactive tail input metric MUST retain
    # minimum-norm Weighted EY without nullspace amplification (matching same-head deployed loss & fresh KL!)
    g158 = torch.Generator().manual_seed(158)
    e158 = torch.randn((1024, 128), generator=g158, dtype=torch.float64) * 0.02
    h158 = torch.randn((64, 128), generator=g158, dtype=torch.float64)
    ids158 = torch.randint(0, 1024, (64,), generator=g158, dtype=torch.long)
    grad158 = torch.randn((64, 128), generator=g158, dtype=torch.float64)
    met158 = collect_vocab_metrics_streamed_v73(
        e158, [h158], input_id_batches=[ids158], input_grad_batches=[grad158], vocab_chunk_size=256, tok_chunk_size=64
    )
    r158 = compile_tied_head_tail_vocab_v73(e158, met158, v_head=128, r_mid=48, target_dtype=torch.float16, als_iters=3)
    assert met158.p_in is not None and float(met158.p_in[r158.module.perm[128:]].sum().item()) == 0.0
    rec158 = r158.module.u_mid.detach().double() @ r158.module.b_tail.detach().double().T
    assert float(rec158.abs().max().item()) < 0.2, f"R3-B1 tail embedding amplified: {float(rec158.abs().max().item())}"
    fresh158 = torch.randn((128, 128), generator=g158, dtype=torch.float64)
    z158 = r158.module.lm_head(fresh158.half())
    assert bool(torch.isfinite(z158).all().item()) and float(z158.abs().max().item()) < 2.0
    kl158 = chunked_vocab_kl_and_nll(r158.module, fresh158.half(), e158.half(), fresh158.half(), vocab_chunk_size=256)[
        "kl_T_to_S"
    ]
    assert kl158 < 0.05 and r158.diagnostics["two_metric_loss_deployed"] < 0.0012, (
        f"R3-B1 regression: fresh_kl={kl158:.4f}, dep_loss={r158.diagnostics['two_metric_loss_deployed']:.6f}"
    )

    # R3-B2 exact scale-invariance & fixed-basis normal-equation witness (2^-42 / 2^42)!
    hi_s42 = (2.0**-42) * torch.ones((2, 2), dtype=torch.float64)
    pi_s42 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    r_s42 = compile_tied_head_tail_vocab_v73(
        eye2,
        VocabMetricsV73(eye2, p_b1, hi_s42, pi_s42),
        v_head=0,
        r_mid=1,
        lambda_in=float(2**42),
        weight_floor_rel=0.0,
    )
    r_s42_ref = compile_tied_head_tail_vocab_v73(
        eye2,
        VocabMetricsV73(eye2, p_b1, torch.ones((2, 2), dtype=torch.float64), pi_s42),
        v_head=0,
        r_mid=1,
        lambda_in=1.0,
        weight_floor_rel=0.0,
    )
    assert abs(r_s42.diagnostics["two_metric_loss_final"] - r_s42_ref.diagnostics["two_metric_loss_final"]) < 1e-14
    b_s42 = r_s42.module.b_tail.detach().double()
    u_s42 = r_s42.module.u_mid.detach().double()
    lhs_s42 = (0.25 * (b_s42.T @ eye2 @ b_s42) + 0.5 * float(2**42) * (b_s42.T @ hi_s42 @ b_s42)) @ u_s42[0]
    rhs_s42 = b_s42.T @ ((0.25 * eye2 + 0.5 * float(2**42) * hi_s42) @ eye2[0])
    assert float((lhs_s42 - rhs_s42).abs().max().item()) < 1e-14, "R3-B2 normal-equation residual violated"
    # NB3 + R4-NB2: v_head=0 preserves exact row order (0-ULP bit-identical loss_initial == loss_final),
    # including equal-rank two-tier (r_far == r_mid)!
    assert r_s42.diagnostics["two_metric_loss_initial"] == r_s42.diagnostics["two_metric_loss_final"]
    g16_nb = torch.Generator().manual_seed(16)
    e16_nb = torch.randn((67, 12), generator=g16_nb, dtype=torch.float64) * 0.02
    h16_nb = torch.randn((23, 12), generator=g16_nb, dtype=torch.float64)
    m16_nb = collect_vocab_metrics_streamed_v73(e16_nb, [h16_nb], vocab_chunk_size=32, tok_chunk_size=23)
    r16_nb = compile_tied_head_tail_vocab_v73(
        e16_nb, m16_nb, v_head=0, r_mid=4, v_mid=14, r_far=4, target_dtype=torch.float64
    )
    assert r16_nb.diagnostics["two_metric_loss_initial"] == r16_nb.diagnostics["two_metric_loss_final"]

    # R4-B1 verbatim regression (a): FP32 tied-embedding mean-CE seed=9 (weak nonzero tail input metric!)
    g9_r4 = torch.Generator().manual_seed(9)
    e9_r4 = torch.randn((1024, 128), generator=g9_r4, dtype=torch.float32) * 0.02
    sk9_r4 = torch.randn((64, 128), generator=g9_r4, dtype=torch.float32)
    ids9_r4 = torch.randint(0, 1024, (64,), generator=g9_r4, dtype=torch.long)
    x9_r4 = F.embedding(ids9_r4, e9_r4).detach().requires_grad_(True)
    h9_r4 = sk9_r4 + x9_r4
    lbl9_r4 = torch.randint(0, 1024, (64,), generator=g9_r4, dtype=torch.long)
    (grad9_r4,) = torch.autograd.grad(F.cross_entropy(h9_r4 @ e9_r4.T, lbl9_r4), x9_r4)
    met9_r4 = collect_vocab_metrics_streamed_v73(
        e9_r4, [h9_r4.detach()], input_id_batches=[ids9_r4], input_grad_batches=[grad9_r4], vocab_chunk_size=256, tok_chunk_size=64
    )
    r9_r4 = compile_tied_head_tail_vocab_v73(e9_r4, met9_r4, v_head=128, r_mid=48, target_dtype=torch.float16)
    r9_r4_0 = compile_tied_head_tail_vocab_v73(
        e9_r4, met9_r4, v_head=128, r_mid=48, als_iters=0, target_dtype=torch.float16
    )
    rec9_r4 = r9_r4.module.u_mid.detach().double() @ r9_r4.module.b_tail.detach().double().T
    fr9_r4 = torch.randn((128, 128), generator=g9_r4, dtype=torch.float32)
    z9_r4 = r9_r4.module.lm_head(fr9_r4.half()).detach()
    kl9_r4 = chunked_vocab_kl_and_nll(r9_r4.module, fr9_r4.half(), e9_r4.half(), fr9_r4.half(), vocab_chunk_size=256)[
        "kl_T_to_S"
    ]
    assert float(rec9_r4.abs().max().item()) < 0.2 and bool(torch.isfinite(z9_r4).all().item())
    assert float(z9_r4.abs().max().item()) < 2.0 and kl9_r4 < 0.05
    assert r9_r4.diagnostics["two_metric_loss_deployed"] <= r9_r4_0.diagnostics["two_metric_loss_deployed"] * 1.01

    # R4-B1 verbatim regression (b): seed=158 with grad /= 64 (weak nonzero tail input metric!)
    met158_s = collect_vocab_metrics_streamed_v73(
        e158, [h158], input_id_batches=[ids158], input_grad_batches=[grad158 / 64.0], vocab_chunk_size=256, tok_chunk_size=64
    )
    r158_s = compile_tied_head_tail_vocab_v73(e158, met158_s, v_head=128, r_mid=48, target_dtype=torch.float16)
    r158_s0 = compile_tied_head_tail_vocab_v73(
        e158, met158_s, v_head=128, r_mid=48, als_iters=0, target_dtype=torch.float16
    )
    rec158_s = r158_s.module.u_mid.detach().double() @ r158_s.module.b_tail.detach().double().T
    z158_s = r158_s.module.lm_head(fresh158.half()).detach()
    kl158_s = chunked_vocab_kl_and_nll(
        r158_s.module, fresh158.half(), e158.half(), fresh158.half(), vocab_chunk_size=256
    )["kl_T_to_S"]
    assert float(rec158_s.abs().max().item()) < 0.2 and bool(torch.isfinite(z158_s).all().item())
    assert float(z158_s.abs().max().item()) < 2.0 and kl158_s < 0.05
    assert r158_s.diagnostics["two_metric_loss_deployed"] <= r158_s0.diagnostics["two_metric_loss_deployed"] * 1.01

    # R5-B1 + R5-NB1 verbatim regression: 2-tier deployed fallback preserves EXACT embed == lm_head.T tying & trace!
    g_r5b1 = torch.Generator().manual_seed(1)
    e_r5b1 = torch.randn((256, 32), generator=g_r5b1, dtype=torch.float32) * 0.02
    h_r5b1 = torch.randn((128, 32), generator=g_r5b1, dtype=torch.float32)
    ids_r5b1 = torch.randint(0, 256, (128,), generator=g_r5b1, dtype=torch.long)
    grad_r5b1 = torch.randn((128, 32), generator=g_r5b1, dtype=torch.float32)
    m_r5b1 = collect_vocab_metrics_streamed_v73(
        e_r5b1, [h_r5b1], input_id_batches=[ids_r5b1], input_grad_batches=[grad_r5b1], vocab_chunk_size=128, tok_chunk_size=64
    )
    r_r5b1 = compile_tied_head_tail_vocab_v73(
        e_r5b1, m_r5b1, v_head=32, r_mid=12, v_mid=112, r_far=6, target_dtype=torch.float16
    )
    emb_r5b1 = r_r5b1.module.embed(torch.arange(256, dtype=torch.long)).detach()
    lm_r5b1 = r_r5b1.module.lm_head(torch.eye(32, dtype=torch.float16)).detach().T
    assert float((emb_r5b1 - lm_r5b1).abs().max().item()) < 1e-3, "R5-B1: 2-tier fallback broke strict tying"
    assert abs(r_r5b1.diagnostics["als_loss_trace"][-1] - r_r5b1.diagnostics["two_metric_loss_tail_full_rank"]) < 1e-14

    # R5-B2 verbatim regression: Step 3 strict lexicographic stability precedence (seed=0, N=56, g/64)!
    g_r5b2 = torch.Generator().manual_seed(0)
    e_r5b2 = torch.randn((1024, 128), generator=g_r5b2, dtype=torch.float32) * 0.02
    h_r5b2 = torch.randn((56, 128), generator=g_r5b2, dtype=torch.float32)
    ids_r5b2 = torch.randint(0, 1024, (56,), generator=g_r5b2, dtype=torch.long)
    grad_r5b2 = torch.randn((56, 128), generator=g_r5b2, dtype=torch.float32) / 64.0
    m_r5b2 = collect_vocab_metrics_streamed_v73(
        e_r5b2, [h_r5b2], input_id_batches=[ids_r5b2], input_grad_batches=[grad_r5b2], vocab_chunk_size=256, tok_chunk_size=56
    )
    fr_r5b2 = torch.randn((128, 128), generator=g_r5b2, dtype=torch.float32)
    r_r5b2 = compile_tied_head_tail_vocab_v73(e_r5b2, m_r5b2, v_head=128, r_mid=48, target_dtype=torch.float16)
    rec_r5b2 = r_r5b2.module.u_mid.detach().double() @ r_r5b2.module.b_tail.detach().double().T
    z_r5b2 = r_r5b2.module.lm_head(fr_r5b2.half()).detach()
    kl_r5b2 = chunked_vocab_kl_and_nll(
        r_r5b2.module, fr_r5b2.half(), e_r5b2.half(), fr_r5b2.half(), vocab_chunk_size=256
    )["kl_T_to_S"]
    assert float(rec_r5b2.abs().max().item()) < 0.2 and float(z_r5b2.abs().max().item()) < 2.0 and kl_r5b2 < 0.05

    # R5-B3 verbatim regressions: initial U-step blowup caught by Pythagorean orthogonal fallback!
    # (a) default_h_in_eye=True, N=48, v_head=0, r_mid=48
    g_r5b3 = torch.Generator().manual_seed(0)
    e_r5b3 = torch.randn((1024, 128), generator=g_r5b3, dtype=torch.float32) * 0.02
    h_r5b3 = torch.randn((48, 128), generator=g_r5b3, dtype=torch.float32)
    ids_r5b3 = torch.randint(0, 1024, (48,), generator=g_r5b3, dtype=torch.long)
    m_r5b3 = collect_vocab_metrics_streamed_v73(
        e_r5b3, [h_r5b3], input_id_batches=[ids_r5b3], default_h_in_eye=True, vocab_chunk_size=256, tok_chunk_size=48
    )
    fr_r5b3 = torch.randn((128, 128), generator=g_r5b3, dtype=torch.float32)
    r_r5b3 = compile_tied_head_tail_vocab_v73(e_r5b3, m_r5b3, v_head=0, r_mid=48, target_dtype=torch.float16)
    rec_r5b3 = r_r5b3.module.u_mid.detach().double() @ r_r5b3.module.b_tail.detach().double().T
    z_r5b3 = r_r5b3.module.lm_head(fr_r5b3.half()).detach()
    kl_r5b3 = chunked_vocab_kl_and_nll(
        r_r5b3.module, fr_r5b3.half(), e_r5b3.half(), fr_r5b3.half(), vocab_chunk_size=256
    )["kl_T_to_S"]
    assert float((rec_r5b3 * rec_r5b3).sum().item()) <= 4.2 * float((e_r5b3.double() * e_r5b3.double()).sum().item())
    assert float(z_r5b3.abs().max().item()) < 2.0 and kl_r5b3 < 0.05
    # (b) trace-balanced tied mean-CE seed=3, N=64, v_head=32, r_mid=64
    g_r5b3b = torch.Generator().manual_seed(3)
    e_r5b3b = torch.randn((1024, 128), generator=g_r5b3b, dtype=torch.float32) * 0.02
    sk_r5b3b = torch.randn((64, 128), generator=g_r5b3b, dtype=torch.float32)
    ids_r5b3b = torch.randint(0, 1024, (64,), generator=g_r5b3b, dtype=torch.long)
    x_r5b3b = F.embedding(ids_r5b3b, e_r5b3b).detach().requires_grad_(True)
    h_r5b3b = sk_r5b3b + x_r5b3b
    lbl_r5b3b = torch.randint(0, 1024, (64,), generator=g_r5b3b, dtype=torch.long)
    (grad_r5b3b,) = torch.autograd.grad(F.cross_entropy(h_r5b3b @ e_r5b3b.T, lbl_r5b3b), x_r5b3b)
    m_r5b3b = collect_vocab_metrics_streamed_v73(
        e_r5b3b, [h_r5b3b.detach()], input_id_batches=[ids_r5b3b], input_grad_batches=[grad_r5b3b], vocab_chunk_size=256, tok_chunk_size=64
    )
    assert m_r5b3b.h_in is not None
    lam_r5b3b = float(torch.trace(m_r5b3b.h_out).item() / torch.trace(m_r5b3b.h_in).item())
    fr_r5b3b = torch.randn((128, 128), generator=g_r5b3b, dtype=torch.float32)
    r_r5b3b = compile_tied_head_tail_vocab_v73(
        e_r5b3b, m_r5b3b, v_head=32, r_mid=64, lambda_in=lam_r5b3b, target_dtype=torch.float16
    )
    z_r5b3b = r_r5b3b.module.lm_head(fr_r5b3b.half()).detach()
    kl_r5b3b = chunked_vocab_kl_and_nll(
        r_r5b3b.module, fr_r5b3b.half(), e_r5b3b.half(), fr_r5b3b.half(), vocab_chunk_size=256
    )["kl_T_to_S"]
    assert float(z_r5b3b.abs().max().item()) < 2.0 and kl_r5b3b < 0.05

    # R6-B1 verbatim regression: 2-tier nonorthogonal truncation (seed=0, N=56, r_mid=112, v_mid=28, r_far=56)
    # MUST enforce original-embedding stability ceilings via Pythagorean orthogonal packed fallback!
    g_r6b1 = torch.Generator().manual_seed(0)
    e_r6b1 = torch.randn((1024, 128), generator=g_r6b1, dtype=torch.float32) * 0.02
    sk_r6b1 = torch.randn((56, 128), generator=g_r6b1, dtype=torch.float32)
    ids_r6b1 = torch.randint(0, 1024, (56,), generator=g_r6b1, dtype=torch.long)
    x_r6b1 = F.embedding(ids_r6b1, e_r6b1).detach().requires_grad_(True)
    h_r6b1 = sk_r6b1 + x_r6b1
    lbl_r6b1 = torch.randint(0, 1024, (56,), generator=g_r6b1, dtype=torch.long)
    (grad_r6b1,) = torch.autograd.grad(F.cross_entropy(h_r6b1 @ e_r6b1.T, lbl_r6b1), x_r6b1)
    m_r6b1 = collect_vocab_metrics_streamed_v73(
        e_r6b1, [h_r6b1.detach()], input_id_batches=[ids_r6b1], input_grad_batches=[grad_r6b1], vocab_chunk_size=256, tok_chunk_size=56
    )
    assert m_r6b1.h_in is not None
    lam_r6b1 = float(torch.trace(m_r6b1.h_out).item() / torch.trace(m_r6b1.h_in).item())
    fr_r6b1 = torch.randn((128, 128), generator=g_r6b1, dtype=torch.float32)
    for als_r6 in (3, 0):
        r_r6b1 = compile_tied_head_tail_vocab_v73(
            e_r6b1, m_r6b1, v_head=0, r_mid=112, v_mid=28, r_far=56, lambda_in=lam_r6b1, als_iters=als_r6, target_dtype=torch.float16
        )
        emb_r6b1 = r_r6b1.module.embed(torch.arange(1024, dtype=torch.long)).detach().double()
        assert float((emb_r6b1 * emb_r6b1).sum().item()) <= 4.0 * float((e_r6b1.double() * e_r6b1.double()).sum().item())
        assert float((emb_r6b1 * emb_r6b1).sum(-1).max().item()) <= 16.0 * float((e_r6b1.double() * e_r6b1.double()).sum(-1).max().item())
        z_r6b1 = r_r6b1.module.lm_head(fr_r6b1.half()).detach()
        kl_r6b1 = chunked_vocab_kl_and_nll(
            r_r6b1.module, fr_r6b1.half(), e_r6b1.half(), fr_r6b1.half(), vocab_chunk_size=256
        )["kl_T_to_S"]
        assert float(z_r6b1.abs().max().item()) < 2.0 and kl_r6b1 < 0.05

    # R6-B2 verbatim regression: exact 2-tier mid/far marginal optimality on orthogonal fallback (seed=0, N=48)!
    r_r6b2 = compile_tied_head_tail_vocab_v73(
        e_r5b3, m_r5b3, v_head=0, r_mid=48, v_mid=512, r_far=24, target_dtype=torch.float64
    )
    b_r6b2 = r_r6b2.module.b_tail.detach().double()
    q_r6b2 = b_r6b2 / b_r6b2.norm(dim=0).clamp_min(1e-300).unsqueeze(0)
    et_r6b2 = e_r5b3[r_r6b2.module.perm].double()
    u_r6b2_all = et_r6b2 @ q_r6b2
    ho_r6b2_s, _, _, _ = _psd_sym_sqrt_and_inv_sqrt_f64(m_r5b3.h_out.double())
    assert m_r5b3.h_in is not None and m_r5b3.p_in is not None
    hi_r6b2_s, _, _, _ = _psd_sym_sqrt_and_inv_sqrt_f64(m_r5b3.h_in.double())
    a_r6b2 = (0.5 * m_r5b3.p_out.double() + 1e-8 * m_r5b3.p_out.double().mean().clamp_min(1e-12))[r_r6b2.module.perm]
    b_w_r6b2 = (0.5 * m_r5b3.p_in.double())[r_r6b2.module.perm]
    df_r6b2 = et_r6b2 - u_r6b2_all @ q_r6b2.T
    dr_r6b2 = et_r6b2 - u_r6b2_all[:, :24] @ q_r6b2[:, :24].T
    res_f_r6b2 = a_r6b2 * (df_r6b2 @ ho_r6b2_s).pow(2).sum(-1) + b_w_r6b2 * (df_r6b2 @ hi_r6b2_s).pow(2).sum(-1)
    res_r_r6b2 = a_r6b2 * (dr_r6b2 @ ho_r6b2_s).pow(2).sum(-1) + b_w_r6b2 * (dr_r6b2 @ hi_r6b2_s).pow(2).sum(-1)
    del_r6b2 = res_r_r6b2 - res_f_r6b2
    assert float(del_r6b2[:512].min().item()) >= float(del_r6b2[512:].max().item()) - 1e-15

    # R6-B3 verbatim regression: exact reported == actual installed deployed loss (0.0 contiguous-layout drift!)
    g_r6b3 = torch.Generator().manual_seed(1)
    e_r6b3 = torch.randn((1024, 128), generator=g_r6b3, dtype=torch.float32) * 0.02
    h_r6b3 = torch.randn((24, 128), generator=g_r6b3, dtype=torch.float32)
    ids_r6b3 = torch.randint(0, 1024, (24,), generator=g_r6b3, dtype=torch.long)
    grad_r6b3 = torch.randn((24, 128), generator=g_r6b3, dtype=torch.float32)
    m_r6b3 = collect_vocab_metrics_streamed_v73(
        e_r6b3, [h_r6b3], input_id_batches=[ids_r6b3], input_grad_batches=[grad_r6b3], vocab_chunk_size=256, tok_chunk_size=24
    )
    r_r6b3 = compile_tied_head_tail_vocab_v73(e_r6b3, m_r6b3, v_head=128, r_mid=48, target_dtype=torch.float16)
    ho_r6b3_s, _, _, _ = _psd_sym_sqrt_and_inv_sqrt_f64(m_r6b3.h_out.double())
    assert m_r6b3.h_in is not None and m_r6b3.p_in is not None
    hi_r6b3_s, _, _, _ = _psd_sym_sqrt_and_inv_sqrt_f64(m_r6b3.h_in.double())
    a_r6b3 = 0.5 * m_r6b3.p_out.double() + 1e-8 * m_r6b3.p_out.double().mean().clamp_min(1e-12)
    b_w_r6b3 = 0.5 * m_r6b3.p_in.double()
    act_dep_r6b3 = float(_eval_deployed_two_metric_loss_f64(r_r6b3.module, e_r6b3.double(), a_r6b3, b_w_r6b3, ho_r6b3_s, hi_r6b3_s).item())
    assert abs(r_r6b3.diagnostics["two_metric_loss_deployed"] - act_dep_r6b3) < 1e-15

    # R6-NB2: empty-row orthogonal projection returns deterministic exact zeros
    q_r6nb2, _, _, _, _, ok_r6nb2 = _orthogonal_proj_candidate_f64(
        torch.empty((0, 4), dtype=torch.float64),
        torch.empty((0,), dtype=torch.float64),
        torch.empty((0,), dtype=torch.float64),
        torch.eye(4, 2, dtype=torch.float64),
        torch.eye(4, dtype=torch.float64),
        torch.eye(4, dtype=torch.float64),
    )
    assert bool(ok_r6nb2.item()) and bool(torch.equal(q_r6nb2, torch.zeros((4, 2), dtype=torch.float64)))

    # B3 exact regression (seed 121): tail refit NEVER increases exact two-metric objective!
    g121 = torch.Generator().manual_seed(121)
    e121 = torch.randn((24, 6), generator=g121, dtype=torch.float64) * 0.3
    x121 = torch.randn((6, 6), generator=g121, dtype=torch.float64)
    y121 = torch.randn((6, 6), generator=g121, dtype=torch.float64)
    m121 = VocabMetricsV73(
        (x121.T @ x121) / 6.0,
        (torch.randn((24,), generator=g121, dtype=torch.float64) * 2.0).softmax(0),
        (y121.T @ y121) / 6.0,
        (torch.randn((24,), generator=g121, dtype=torch.float64) * 2.0).softmax(0),
    )
    r121 = compile_tied_head_tail_vocab_v73(e121, m121, v_head=2, r_mid=2, als_iters=3)
    assert r121.diagnostics["two_metric_loss_final"] <= r121.diagnostics["two_metric_loss_after_head_split"] + 1e-12
    tr121 = r121.diagnostics["als_loss_trace"]
    for i_tr in range(1, len(tr121)):
        assert tr121[i_tr] <= tr121[i_tr - 1] + 1e-12

    # B6 exact output-Fisher quadratic witness (constant shift gives exact 0.0!) + input_grad_batches
    e_fsh = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    h_fsh = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    fsh_const = eval_exact_output_fisher_quadratic_v73(torch.ones_like(e_fsh), e_fsh, [h_fsh], vocab_chunk_size=1)
    assert fsh_const < 1e-15, f"Exact Fisher constant shift {fsh_const} != 0"
    met_ig = collect_vocab_metrics_streamed_v73(
        e_raw, h_cal, input_id_batches=ids_cal, input_grad_batches=h_cal, vocab_chunk_size=23, tok_chunk_size=11
    )
    assert met_ig.h_in is not None and float((met_ig.h_in - met_ig.h_out).abs().max().item()) < 1e-13

    # B7 + R2-B7 exact regressions: BF16 deployed-KL rollback, held-out val rollback, & returned-gain stationarity!
    m_b7 = TiedHeadTailVocabV73(128, 32, 128, 0, dtype=torch.bfloat16)
    h_b7 = torch.randn((16, 32), generator=gen, dtype=torch.float64).bfloat16()
    s_b7 = (h_b7.double() + 0.002 * torch.randn((16, 32), generator=gen, dtype=torch.float64)).bfloat16()
    g_b7, d_b7 = fit_terminal_gain_v73(m_b7, h_b7, m_b7.e_head, s_b7, vocab_chunk_size=32, tok_chunk_size=8)
    assert d_b7["deployed_kl_after"] <= d_b7["deployed_kl_before"] + 1e-12
    # Held-out val rollback test: calibration y_s is scaled 0.5x (wants g=2), validation y_s is exact 1.0x (wants g=1)!
    h_v7 = torch.randn((16, 32), generator=gen, dtype=torch.float64)
    m_v7 = TiedHeadTailVocabV73(64, 32, 64, 0, dtype=torch.float64)
    g_v7, d_v7 = fit_terminal_gain_v73(
        m_v7, h_v7, m_v7.e_head, 0.5 * h_v7, val_h_teacher=h_v7, val_y_student_pre_gain=h_v7, vocab_chunk_size=32
    )
    assert d_v7["rolled_back"] and d_v7["rollback_reason"] == "deployed_val_kl_worsened"
    assert float((g_v7 - 1.0).abs().max().item()) == 0.0
    # R2-B7: rolled-back identity gain MUST NOT report candidate's numerical_stationarity_met=True!
    assert (not d_v7["numerical_stationarity_met"]) and d_v7["kkt_grad_linf"] > 1e-3
    assert d_v7["candidate_kkt_grad_linf"] < d_v7["kkt_grad_linf"]

    # B8 exact regression: shared caller-owned perm cloning across all 4 dtypes!
    p_shared = torch.tensor([2, 0, 1], dtype=torch.int64)
    for dt_b8 in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        ma8 = TiedHeadTailVocabV73(3, 2, 3, 0, perm=p_shared, bias=True, dtype=dt_b8)
        mb8 = TiedHeadTailVocabV73(3, 2, 3, 0, perm=p_shared, dtype=dt_b8)
        with torch.no_grad():
            assert ma8.bias is not None
            ma8.bias.copy_(torch.tensor([0.0, 1.0, 2.0], dtype=dt_b8))
        h8 = torch.zeros((1, 2), dtype=dt_b8)
        z_before = ma8.lm_head(h8).clone()
        mb8.set_permutation(torch.arange(3, dtype=torch.int64))
        z_after = ma8.lm_head(h8)
        assert torch.equal(z_before, z_after), f"B8 perm aliasing corrupted sibling module in {dt_b8}"

    # N4 + N5 + N6 regressions: mask/ignore_index/temperature, mixed BF16 weight + FP32 bias, tie-break top1!
    mask_n4 = torch.tensor([True] * 24 + [False] * 24, dtype=torch.bool)
    tgt_n4 = torch.randint(0, v_t, (h_all_2d.shape[0],), generator=gen, dtype=torch.long)
    tgt_n4[:12] = -100
    res_n4 = chunked_vocab_kl_and_nll(
        res_id.module,
        h_all_2d,
        e_raw.bfloat16(),
        h_all_2d,
        b_teacher=b_raw.float(),
        target_ids=tgt_n4,
        ignore_index=-100,
        mask=mask_n4,
        temperature=2.0,
        vocab_chunk_size=19,
        tok_chunk_size=13,
    )
    assert res_n4["n_tokens"] == 24.0 and res_n4["n_nll_tokens"] == 12.0
    # All-ignored targets return cleanly with n_nll_tokens == 0.0 and no nll/NaN!
    res_all_ign = chunked_vocab_kl_and_nll(
        res_id.module, h_all_2d, e_raw, h_all_2d, target_ids=torch.full((h_all_2d.shape[0],), -100, dtype=torch.long)
    )
    assert res_all_ign["n_nll_tokens"] == 0.0 and "nll" not in res_all_ign
    # N6: permutation [1, 0] with tied student logits matches original-order argmax (token 0)!
    m_tie = TiedHeadTailVocabV73(2, 2, 2, 0, perm=torch.tensor([1, 0]), dtype=torch.float64)
    with torch.no_grad():
        m_tie.e_head.zero_()
    w_t_tie = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    h_tie = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    assert chunked_vocab_kl_and_nll(m_tie, h_tie, w_t_tie, h_tie, vocab_chunk_size=1)["top1_agreement"] == 1.0

    # Verify BF16 & FP16 compilation & inference
    for dt_low in (torch.float16, torch.bfloat16):
        res_lo = compile_tied_head_tail_vocab_v73(e_raw.to(dtype=dt_low), met_s, v_head=16, r_mid=8, v_mid=40, r_far=4, target_dtype=dt_low)
        assert res_lo.module.param_dtype == dt_low
        assert bool(torch.isfinite(res_lo.module.embed(torch.arange(v_t, dtype=torch.long))).all().item())
        assert bool(torch.isfinite(res_lo.module.lm_head(h_all_2d.to(dtype=dt_low))).all().item())
    w_norm_t = torch.randn((d_sep,), generator=gen, dtype=torch.float64)
    for u_off in (False, True):
        off_v = 1.0 if u_off else 0.0
        w_folded = fold_scalar_gain_into_norm_weight(w_norm_t, 1.37, unit_offset=u_off)
        lhs_f = res_euc.module.lm_head(h_sep * (off_v + w_folded).unsqueeze(0))
        rhs_f = 1.37 * res_euc.module.lm_head(h_sep * (off_v + w_norm_t).unsqueeze(0))
        assert float((lhs_f - rhs_f).abs().max().item()) < 1e-12
        # Vector d-dim terminal gain folding (exact composition with fit_terminal_gain_v73!)
        w_folded_v = fold_scalar_gain_into_norm_weight(w_norm_t, g_star, unit_offset=u_off)
        lhs_fv = res_euc.module.lm_head(h_sep * (off_v + w_folded_v).unsqueeze(0))
        rhs_fv = res_euc.module.lm_head((h_sep * (off_v + w_norm_t).unsqueeze(0)) * g_star.unsqueeze(0))
        assert float((lhs_fv - rhs_fv).abs().max().item()) < 1e-12

    # 6. Heterogeneous Joint Bellman DP across 5%, 10%, 20%, 30%, 40%, 50% on BOTH 0.8B and 4B!
    tot_08b, cat_08b = build_qwen35_0p8b_reference_catalog()
    assert tot_08b == 752_393_024
    prev_kl_08 = -1.0
    flagship_dp: Optional[JointDPResultV73] = None
    dp_table_08b: Dict[int, Dict[str, Any]] = {}
    for pct in (5, 10, 20, 30, 40, 50):
        bud = int((tot_08b * (100 - pct)) // 100)
        dp_r = solve_joint_compression_dp_v73(cat_08b, bud)
        assert dp_r.certificate_valid and verify_joint_bellman_certificate_v73(cat_08b, dp_r), (
            f"0.8B {pct}% DP Bellman certificate failed!"
        )
        assert dp_r.bellman_approx_slack <= 1e-10
        assert dp_r.total_params <= bud
        # Monotonic Pareto frontier (Lean frontier: tighter budget -> >= KL distortion!)
        if prev_kl_08 >= 0.0:
            assert dp_r.total_kl_distortion >= prev_kl_08 - 1e-12
        prev_kl_08 = dp_r.total_kl_distortion
        dp_table_08b[pct] = {
            "vocab": dp_r.selected_options["vocab"].label,
            "delta": dp_r.selected_options["delta_mixers"].label,
            "attn": dp_r.selected_options["attn_mixers"].label,
            "total_params": dp_r.total_params,
            "cut_pct": 100.0 * (1.0 - dp_r.total_params / float(tot_08b)),
            "kl_dist": dp_r.total_kl_distortion,
        }
        if pct == 20:
            flagship_dp = dp_r

    # Exact 1-to-1 match with updated Lean `Chord.V73.Vocab.flagship` (B9a / #871)!
    assert flagship_dp is not None
    assert flagship_dp.selected_options["vocab"].label == "H32768_r384", f"20% vocab mismatch: {dp_table_08b[20]}"
    assert flagship_dp.selected_options["vocab"].params == 116_719_616
    assert flagship_dp.selected_options["delta_mixers"].label == "Delta_128"
    assert flagship_dp.selected_options["attn_mixers"].label == "AttnO_1024"
    assert flagship_dp.total_params == 601_856_832, f"Expected exact flagship 601856832, got {flagship_dp.total_params}"
    assert flagship_dp.total_params - 116_719_616 == 485_137_216
    assert tot_08b - flagship_dp.total_params == 150_536_192
    assert 5 * flagship_dp.total_params <= 4 * tot_08b

    # B4 exact regressions: tamper-proof Bellman verifier rejects ALL 5 attacks!
    def _mk_b4_cat(a_cost: int) -> List[ComponentSpecV73]:
        return [ComponentSpecV73("x", (ComponentOptionV73("small", a_cost, 1.0), ComponentOptionV73("large", 20, 0.0)))]

    r_b4 = solve_joint_compression_dp_v73(_mk_b4_cat(10), 10)
    assert r_b4.certificate_valid and verify_joint_bellman_certificate_v73(_mk_b4_cat(10), r_b4)
    # 1. Changed component cost exceeding budget
    assert not verify_joint_bellman_certificate_v73(_mk_b4_cat(11), r_b4)
    # 2. Enlarged budget
    r_b4_bud = solve_joint_compression_dp_v73(_mk_b4_cat(10), 10)
    r_b4_bud.budget_params = 20
    assert not verify_joint_bellman_certificate_v73(_mk_b4_cat(10), r_b4_bud)
    # 3. Corrupted distortion
    r_b4_kl = solve_joint_compression_dp_v73(_mk_b4_cat(10), 10)
    r_b4_kl.total_kl_distortion = 0.0
    assert not verify_joint_bellman_certificate_v73(_mk_b4_cat(10), r_b4_kl)
    # 4. Cleared selected_options
    r_b4_opt = solve_joint_compression_dp_v73(_mk_b4_cat(10), 10)
    r_b4_opt.selected_options = {}
    assert not verify_joint_bellman_certificate_v73(_mk_b4_cat(10), r_b4_opt)
    # 5. Manipulated -inf potential
    r_b4_inf = solve_joint_compression_dp_v73(_mk_b4_cat(10), 10)
    assert r_b4_inf._dp_table is not None
    r_b4_inf._dp_table[0, 0] = float("-inf")
    assert not verify_joint_bellman_certificate_v73(_mk_b4_cat(10), r_b4_inf)
    # 6. R2-B4 Failure 1: Float64 2^-54 rounding witness MUST report sound real slack >= 2^-54 > 0!
    cat_rnd = [
        ComponentSpecV73("x", (ComponentOptionV73("one", 1, 1.0),)),
        ComponentSpecV73("y", (ComponentOptionV73("extra", 1, 2.0**-54), ComponentOptionV73("zero", 1, 0.0))),
    ]
    r_rnd = solve_joint_compression_dp_v73(cat_rnd, 2)
    assert r_rnd.certificate_valid and verify_joint_bellman_certificate_v73(cat_rnd, r_rnd)
    assert r_rnd.bellman_approx_slack >= 2.0**-54, f"R2-B4 Float64 rounding understated slack: {r_rnd.bellman_approx_slack}"
    # 7. R2-B4 Failure 2: Stale/fabricated published bellman_approx_slack MUST be rejected!
    cat_st = [ComponentSpecV73("x", (ComponentOptionV73("hi", 1, 1e-12), ComponentOptionV73("lo", 1, 0.0)))]
    r_st = solve_joint_compression_dp_v73(cat_st, 1)
    r_st.selected_indices = [0]
    r_st.selected_options = {"x": cat_st[0].options[0]}
    r_st.total_kl_distortion = 1e-12
    assert not verify_joint_bellman_certificate_v73(cat_st, r_st)
    r_st_neg = solve_joint_compression_dp_v73(_mk_b4_cat(10), 10)
    r_st_neg.bellman_approx_slack = -1.0
    assert not verify_joint_bellman_certificate_v73(_mk_b4_cat(10), r_st_neg)
    # 8. NB1: Extreme binary64 overflow (1e308 potential tampering -> False; all-overflow DP -> ValueError!)
    r_ov_tamper = solve_joint_compression_dp_v73(cat_rnd, 2)
    assert r_ov_tamper._dp_table is not None
    r_ov_tamper._dp_table[1, 0] = 1e308
    assert not verify_joint_bellman_certificate_v73(cat_rnd, r_ov_tamper)
    cat_all_ov = [
        ComponentSpecV73("a", (ComponentOptionV73("0", 1, 1e308),)),
        ComponentSpecV73("b", (ComponentOptionV73("0", 1, 1e308),)),
    ]
    ov_dp_raised = False
    try:
        solve_joint_compression_dp_v73(cat_all_ov, 2)
    except ValueError:
        ov_dp_raised = True
    assert ov_dp_raised, "NB1: all-overflow DP must raise ValueError (not IndexError)"
    # R4-NB1: sequential sum finite but exact math.fsum overflows -> clean ValueError (not OverflowError!)
    cat_fsum_ov = [
        ComponentSpecV73("a", (ComponentOptionV73("0", 1, sys.float_info.max),)),
        ComponentSpecV73("b", (ComponentOptionV73("0", 1, 2.0**969),)),
        ComponentSpecV73("c", (ComponentOptionV73("0", 1, 2.0**969),)),
    ]
    fsum_ov_raised = False
    try:
        solve_joint_compression_dp_v73(cat_fsum_ov, 3)
    except ValueError:
        fsum_ov_raised = True
    assert fsum_ov_raised, "R4-NB1: overflowing math.fsum must raise ValueError (not OverflowError)"

    # Verify exact_quantum=False honestly sets certificate_valid=False while preserving strict feasibility!
    dp_inexact = solve_joint_compression_dp_v73(cat_08b, (4 * tot_08b) // 5, quantum=1_000_000)
    assert (not dp_inexact.exact_quantum) and (not dp_inexact.certificate_valid)
    assert not verify_joint_bellman_certificate_v73(cat_08b, dp_inexact)
    assert dp_inexact.total_params <= (4 * tot_08b) // 5

    # Verify Lean `price` monotonicity: higher Lagrange price q > p -> lower or equal total spend!
    prev_spend_lag = tot_08b + 1
    for lam_p in (1e-10, 1e-9, 5e-9, 2e-8):
        spend_lag = sum(
            min(c.options, key=lambda o: o.kl_distortion + lam_p * float(o.params)).params for c in cat_08b
        )
        assert spend_lag <= prev_spend_lag
        prev_spend_lag = spend_lag

    # Verify exact HF 4B catalog (4,205,751,296) across all 6 cuts too! (B9b)
    tot_4b, cat_4b = build_qwen35_4b_reference_catalog()
    assert tot_4b == 4_205_751_296
    prev_kl_4b = -1.0
    for pct in (5, 10, 20, 30, 40, 50):
        bud4 = int((tot_4b * (100 - pct)) // 100)
        dp4 = solve_joint_compression_dp_v73(cat_4b, bud4)
        assert dp4.certificate_valid and verify_joint_bellman_certificate_v73(cat_4b, dp4)
        assert dp4.total_params <= bud4
        if prev_kl_4b >= 0.0:
            assert dp4.total_kl_distortion >= prev_kl_4b - 1e-12
        prev_kl_4b = dp4.total_kl_distortion

    # 7. #666 GPU Purity & No-Inner-Sync / No-O(V^2) / No-[M,V] Allocation Traps! (B5!)
    cpu_hits: List[str] = []
    nz_hits: List[str] = []
    bi_hits: List[str] = []
    sync_hits: List[str] = []
    big_allocs: List[Tuple[int, ...]] = []
    orig_cpu = torch.Tensor.cpu

    def _trap_cpu(self_t: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        cpu_hits.append(str(tuple(self_t.shape)))
        raise RuntimeError(f"#666 violation: .cpu() called on {tuple(self_t.shape)}")

    class _PuritySpy(TorchDispatchMode):
        def __init__(self, track_syncs: bool = True, forbid_v: Optional[int] = None) -> None:
            self.track_syncs = track_syncs
            self.forbid_v = forbid_v

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if func is torch.ops.aten.nonzero.default:
                nz_hits.append(str(tuple(args[0].shape)))
            if func is torch.ops.aten.index.Tensor and len(args) >= 2:
                for idx_t in args[1]:
                    if isinstance(idx_t, torch.Tensor) and idx_t.dtype == torch.bool:
                        bi_hits.append(str(tuple(args[0].shape)))
            if self.track_syncs and func is torch.ops.aten._local_scalar_dense.default:
                sync_hits.append("item")
            out_r = func(*args, **(kwargs or {}))
            if self.forbid_v is not None and isinstance(out_r, torch.Tensor) and out_r.ndim >= 2:
                sh = tuple(int(s) for s in out_r.shape)
                if sh[-1] == self.forbid_v and sh[-2] >= 20:
                    big_allocs.append(sh)
            return out_r

    mod_p = TiedHeadTailVocabV73(v_t, d_t, 24, 8, v_mid=36, r_far=4, dtype=torch.float32)
    h_p = torch.randn((2, 12, d_t), generator=gen, dtype=torch.float32, requires_grad=True)
    ids_p = torch.randint(0, v_t, (2, 12), generator=gen, dtype=torch.long)
    torch.Tensor.cpu = _trap_cpu  # type: ignore[method-assign]
    try:
        # Strict 0-sync / 0-nonzero / 0-cpu on CUDAGraph-critical embed(), lm_head(), lm_head_packed(), & backward!
        with _PuritySpy(track_syncs=True):
            _ = mod_p.embed(ids_p)
            _ = mod_p.lm_head_packed(h_p)
            z_p = mod_p.lm_head(h_p)
            (z_p.pow(2).mean() + mod_p.embed(ids_p).pow(2).mean()).backward()
        assert len(sync_hits) == 0, f"#666 CUDAGraph hot-path emitted host syncs: {len(sync_hits)}"

        # Strict 0-cpu / 0-nonzero / 0-.item() / 0-[M, V] allocation across ALL collector, TWO-METRIC compiler, KL, gain & DP!
        with _PuritySpy(track_syncs=True, forbid_v=v_t):
            met_p = collect_vocab_metrics_streamed_v73(
                e_raw.float(),
                [h_p.detach()],
                input_id_batches=[ids_p],
                input_grad_batches=[h_p.detach()],
                vocab_chunk_size=19,
                tok_chunk_size=11,
            )
            _ = compile_tied_head_tail_vocab_v73(e_raw.float(), met_p, v_head=24, r_mid=8, v_mid=36, r_far=4, als_iters=2)
            _ = chunked_vocab_kl_and_nll(mod_p, h_p.detach(), e_raw.float(), h_p.detach(), vocab_chunk_size=19, tok_chunk_size=11)
            _ = fit_terminal_gain_v73(
                mod_p, h_p.detach(), e_raw.float(), h_p.detach(), newton_iters=2, cg_iters=4, vocab_chunk_size=19, tok_chunk_size=11
            )
            _ = solve_joint_compression_dp_v73(cat_08b, (4 * tot_08b) // 5)
    finally:
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]

    assert len(cpu_hits) == 0, f"#666 .cpu() hits: {cpu_hits}"
    assert len(nz_hits) == 0, f"#666 aten::nonzero hits: {nz_hits}"
    assert len(bi_hits) == 0, f"#666 bool-mask index.Tensor hits: {bi_hits}"
    assert len(sync_hits) == 0, f"#666 inner-loop .item() sync hits: {sync_hits}"
    assert len(big_allocs) == 0, f"Materialized forbidden [M, V] tensor: {big_allocs}"

    # 8. Fail-closed validation checks & strict RFC-8259 JSON serialization
    mod_nan = TiedHeadTailVocabV73(16, 8, 16, 0, dtype=torch.float64)
    with torch.no_grad():
        mod_nan.e_head[0, 0] = float("nan")
    bad_calls: List[Callable[[], Any]] = [
        lambda: TiedHeadTailVocabV73(16, 8, 20, 4),
        lambda: TiedHeadTailVocabV73(16, 8, 4, 4, perm=torch.zeros(16, dtype=torch.long)),
        lambda: TiedHeadTailVocabV73(16, 8, True, 4),  # type: ignore[arg-type]
        lambda: TiedHeadTailVocabV73(16, 8, 4, 6, v_mid=0, r_far=4),
        lambda: compute_matched_two_tier_split(100, 16, 8, 8, 4),
        lambda: compute_matched_two_tier_split(1024, 1024, 384, 512, 256),  # N8: v_mid == 0 rejected
        lambda: solve_joint_compression_dp_v73(cat_08b, 100),
        lambda: solve_joint_compression_dp_v73([cat_08b[0], cat_08b[0]], tot_08b),
        lambda: compile_tied_head_tail_vocab_v73(e_raw, met_s, v_head=8, r_mid=6, v_mid=0, r_far=4),
        lambda: compile_tied_head_tail_vocab_v73(
            torch.full((v_t, d_t), 1e5, dtype=torch.float64), met_s, v_head=v_t, r_mid=0, target_dtype=torch.float16
        ),  # B2: FP16 overflow export rejected
        lambda: compile_tied_head_tail_vocab_v73(
            torch.tensor([[0.02, 0.02005] * 512], dtype=torch.float64),
            collect_vocab_metrics_streamed_v73(
                torch.tensor([[0.02, 0.02005] * 512], dtype=torch.float64),
                [torch.tensor([[1.0025, -1.0] * 512], dtype=torch.float64)],
            ),
            v_head=1,
            r_mid=0,
            target_dtype=torch.bfloat16,
        ),  # NB2: full-head BF16 cancellation guard unified with general branch
        lambda: compile_tied_head_tail_vocab_v73(
            torch.cat((torch.full((1, d_t), float("nan"), dtype=torch.float64), e_raw[1:]), dim=0),
            met_s,
            v_head=8,
            r_mid=4,
        ),  # N6: NaN embedding raises clean ValueError (not _LinAlgError!)
        lambda: chunked_vocab_kl_and_nll(mod_p, h_p.detach(), e_raw.float(), h_p.detach(), target_ids=torch.full((24,), -1, dtype=torch.long)),
        lambda: chunked_vocab_kl_and_nll(mod_p, h_p.detach(), e_raw.float(), h_p.detach(), temperature=0.0),
        lambda: chunked_vocab_kl_and_nll(mod_p, h_p.detach(), e_raw.float(), h_p.detach(), mask=torch.zeros((24,), dtype=torch.bool)),
        lambda: chunked_vocab_kl_and_nll(mod_p, h_p.detach(), e_raw.float(), h_p.detach(), terminal_gain=torch.ones((d_t + 1,))),
        lambda: fit_terminal_gain_v73(mod_p, h_p.detach(), e_raw[:10].float(), h_p.detach()),
        lambda: fit_terminal_gain_v73(mod_nan, torch.randn((4, 8), dtype=torch.float64), torch.randn((16, 8), dtype=torch.float64), torch.randn((4, 8), dtype=torch.float64)),
    ]
    for idx_b, fn_b in enumerate(bad_calls):
        raised = False
        try:
            fn_b()
        except (TypeError, ValueError):
            raised = True
        assert raised, f"Fail-closed check {idx_b} did not raise"

    summary = {
        "flagship_vocab_params": int(p_flag),
        "flagship_2tier_params": int(p_2tier),
        "flagship_decode_speedup": float(speedup_flag),
        "flagship_dp_total_params": int(flagship_dp.total_params),
        "flagship_dp_cut_pct": float(dp_table_08b[20]["cut_pct"]),
        "stream_metrics_err": float(max(stream_h_err, stream_p_err)),
        "identity_err": float(id_err),
        "max_tie_err": float(max_tie_err),
        "max_chunk_kl_err": float(max_chunk_kl_err),
        "sep_kl_weighted": float(kl_w),
        "sep_kl_euclid": float(kl_euc),
        "gain_kl_before": float(kl_euc),
        "gain_kl_after": float(kl_after_g),
        "gain_kkt": float(g_diag["kkt_grad_linf"]),
        "purity_traps": [len(cpu_hits), len(nz_hits), len(bi_hits), len(sync_hits), len(big_allocs)],
    }
    _ = json.dumps(summary, allow_nan=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.3 100%-GPU Tied-Vocabulary Compression & Joint DP")
    parser.add_argument("--self-test", action="store_true", help="Run full mathematical & #666 purity self-test")
    args = parser.parse_args()
    if args.self_test:
        s = run_self_test()
        print(
            f"[PASS] vocab_compression_v73 --self-test: "
            f"flagship={s['flagship_vocab_params']:,} ({s['flagship_decode_speedup']:.3f}x, 2tier_eq={s['flagship_2tier_params']==s['flagship_vocab_params']}), "
            f"dp_20pct={s['flagship_dp_total_params']:,} (-{s['flagship_dp_cut_pct']:.3f}%), "
            f"id_err={s['identity_err']:.1e}, tie_err={s['max_tie_err']:.2e}, chunk_kl_err={s['max_chunk_kl_err']:.2e}, "
            f"sep_KL(weighted={s['sep_kl_weighted']:.4f} < euclid={s['sep_kl_euclid']:.4f}), "
            f"gain_KL({s['gain_kl_before']:.4f}->{s['gain_kl_after']:.4f}, kkt={s['gain_kkt']:.2e}), "
            f"purity={s['purity_traps']}"
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
