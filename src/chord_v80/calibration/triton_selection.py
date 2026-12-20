# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Triton FP64 rank-1 Mahalanobis leverage-downdate & argmax megakernels with CUDAGraph capture."""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.triton_eigh import can_use_cuda_triton, replay_or_capture_cuda_graph

_HAS_TRITON = importlib.util.find_spec("triton") is not None
if _HAS_TRITON:
    import triton
    import triton.language as tl

_DOWNDATE_GRAPH_CACHE: dict[tuple[int, str], dict[str, Any]] = {}
_ARGMAX_GRAPH_CACHE: dict[tuple[int, float, float, str], dict[str, Any]] = {}


def clear_selection_graph_caches() -> None:
    """Release cached static CUDA graphs for D-optimal leverage downdate & argmax kernels."""
    _DOWNDATE_GRAPH_CACHE.clear()
    _ARGMAX_GRAPH_CACHE.clear()


@contextlib.contextmanager
def _triton_interpreter_scope() -> Iterator[None]:
    """Temporarily wrap ``triton.language`` JIT helpers for CPU ``InterpretedFunction`` execution."""
    from triton.runtime.interpreter import InterpretedFunction

    saved: dict[str, Any] = {}
    for name in dir(tl):
        obj = getattr(tl, name, None)
        if isinstance(obj, triton.runtime.JITFunction):
            saved[name] = obj
            setattr(tl, name, InterpretedFunction(obj.fn))
    try:
        yield
    finally:
        for name, obj in saved.items():
            setattr(tl, name, obj)


if _HAS_TRITON:

    @triton.jit
    def _triton_dopt_downdate_kernel(
        lev_ptr,
        proj_ptr,
        inv_denom_ptr,
        n_cand,
        BLOCK_N: tl.constexpr,
    ):
        """1-launch in-place FP64 rank-1 leverage downdate ``lev[i] = max(0, lev[i] - proj[i]^2 * inv_d)``."""
        pid = tl.program_id(0)
        inv_d = tl.load(inv_denom_ptr)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_cand
        lv = tl.load(lev_ptr + offs, mask=mask, other=0.0)
        pr = tl.load(proj_ptr + offs, mask=mask, other=0.0)
        lv_new = tl.maximum(lv - pr * pr * inv_d, 0.0)
        tl.store(lev_ptr + offs, lv_new, mask=mask)

    @triton.jit
    def _triton_dopt_downdate_argmax_kernel(
        lev_ptr,
        proj_ptr,
        avail_ptr,
        inv_denom_ptr,
        out_gain_ptr,
        out_idx_ptr,
        out_above_ptr,
        n_cand,
        alpha,
        delta,
        BLOCK_N: tl.constexpr,
    ):
        """1-launch fused rank-1 downdate + ``alpha * log1p(lev)`` + deterministic argmax + saturation probe."""
        pid = tl.program_id(0)
        inv_d = tl.load(inv_denom_ptr)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_cand

        lv = tl.load(lev_ptr + offs, mask=mask, other=0.0)
        pr = tl.load(proj_ptr + offs, mask=mask, other=0.0)
        av = tl.load(avail_ptr + offs, mask=mask, other=0)

        lv_new = tl.maximum(lv - pr * pr * inv_d, 0.0)
        tl.store(lev_ptr + offs, lv_new, mask=mask)

        is_av = mask & (av != 0)
        log1p_lv = tl.where(
            lv_new <= 1.0e-4,
            lv_new * (1.0 - lv_new * (0.5 - lv_new * (1.0 / 3.0 - lv_new * (0.25 - 0.2 * lv_new)))),
            tl.log(1.0 + lv_new),
        )
        gain = alpha * log1p_lv
        sc = tl.where(is_av, gain, -1.0e308)
        blk_best = tl.max(sc, axis=0)
        blk_idx = tl.min(tl.where(is_av & (sc == blk_best), offs, n_cand), axis=0)
        blk_above = tl.max(tl.where(is_av & (lv_new >= delta), 1, 0), axis=0)

        tl.store(out_gain_ptr + pid, blk_best)
        tl.store(out_idx_ptr + pid, blk_idx)
        tl.store(out_above_ptr + pid, blk_above)


@torch.no_grad()
def triton_dopt_downdate_f64(
    lev: Tensor,
    proj: Tensor,
    inv_denom: Tensor,
    *,
    use_cuda_graph: bool = True,
    use_interpreter: bool = False,
) -> Tensor:
    """In-place FP64 rank-1 leverage downdate via 1-launch Triton kernel (graph-captured on real CUDA)."""
    if lev.ndim != 1 or proj.shape != lev.shape:
        raise ValueError(f"Expected matching 1D lev/proj, got {tuple(lev.shape)} vs {tuple(proj.shape)}")
    if lev.dtype != torch.float64 or proj.dtype != torch.float64 or proj.device != lev.device:
        raise ValueError("lev and proj must be float64 on the same device")
    if int(inv_denom.numel()) != 1 or inv_denom.dtype != torch.float64 or inv_denom.device != lev.device:
        raise ValueError(
            f"inv_denom must be 1-elem float64 on {lev.device}, "
            f"got ({tuple(inv_denom.shape)}, {inv_denom.dtype}, {inv_denom.device})"
        )
    n_cand = int(lev.numel())
    if n_cand == 0:
        return lev
    lev_c = lev.contiguous()
    proj_c = proj.contiguous()
    inv_c = inv_denom.reshape(1).to(device=lev_c.device, dtype=torch.float64).contiguous()
    block_n = 1024
    n_blocks = (n_cand + block_n - 1) // block_n

    def _launch(lv_in: Tensor, pr_in: Tensor, id_in: Tensor) -> tuple[Tensor]:
        if use_interpreter:
            from triton.runtime.interpreter import InterpretedFunction

            with _triton_interpreter_scope():
                InterpretedFunction(_triton_dopt_downdate_kernel.fn)[(n_blocks,)](
                    lv_in, pr_in, id_in, n_cand=n_cand, BLOCK_N=block_n
                )
        else:
            _triton_dopt_downdate_kernel[(n_blocks,)](
                lv_in, pr_in, id_in, n_cand=n_cand, BLOCK_N=block_n
            )
        return (lv_in,)

    if use_cuda_graph and (not use_interpreter) and can_use_cuda_triton(lev_c):
        (out_lv,) = replay_or_capture_cuda_graph(
            _DOWNDATE_GRAPH_CACHE,
            (n_cand, str(lev_c.device)),
            _launch,
            (lev_c, proj_c, inv_c),
        )
        lev.copy_(out_lv)
        return lev

    _launch(lev_c, proj_c, inv_c)
    if lev_c.data_ptr() != lev.data_ptr():
        lev.copy_(lev_c)
    return lev


@torch.no_grad()
def triton_dopt_downdate_argmax_f64(
    lev: Tensor,
    proj: Tensor,
    avail_mask: Tensor,
    inv_denom: Tensor,
    *,
    alpha: float,
    delta: float,
    use_cuda_graph: bool = True,
    use_interpreter: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused rank-1 leverage downdate + ``alpha * log1p`` + deterministic argmax + saturation probe.

    Returns ``(best_gain, best_idx, any_above_delta)`` and updates ``lev`` in-place in 1 CUDA graph replay.
    """
    if lev.ndim != 1 or proj.shape != lev.shape or avail_mask.shape != lev.shape:
        raise ValueError(
            f"Expected matching 1D lev/proj/avail_mask, got {tuple(lev.shape)}, "
            f"{tuple(proj.shape)}, {tuple(avail_mask.shape)}"
        )
    if lev.dtype != torch.float64 or proj.dtype != torch.float64 or avail_mask.dtype != torch.bool:
        raise ValueError("lev and proj must be float64 and avail_mask must be bool")
    if proj.device != lev.device or avail_mask.device != lev.device or inv_denom.device != lev.device:
        raise ValueError("lev, proj, avail_mask, and inv_denom must reside on the same device")
    if int(inv_denom.numel()) != 1 or inv_denom.dtype != torch.float64:
        raise ValueError(f"inv_denom must be 1-element float64, got ({tuple(inv_denom.shape)}, {inv_denom.dtype})")
    n_cand = int(lev.numel())
    dev = lev.device
    if n_cand == 0:
        return (
            torch.full((), -torch.inf, device=dev, dtype=torch.float64),
            torch.zeros((), device=dev, dtype=torch.int64),
            torch.zeros((), device=dev, dtype=torch.bool),
        )
    lev_c = lev.contiguous()
    proj_c = proj.contiguous()
    avail_i32 = avail_mask.to(device=dev, dtype=torch.int32).contiguous()
    inv_c = inv_denom.reshape(1).to(device=dev, dtype=torch.float64).contiguous()
    alpha_f = float(alpha)
    delta_f = float(delta)
    block_n = 1024
    n_blocks = (n_cand + block_n - 1) // block_n

    def _launch(lv_in: Tensor, pr_in: Tensor, av_in: Tensor, id_in: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out_gain = torch.empty((n_blocks,), device=dev, dtype=torch.float64)
        out_idx = torch.empty((n_blocks,), device=dev, dtype=torch.int64)
        out_above = torch.empty((n_blocks,), device=dev, dtype=torch.int32)
        if use_interpreter:
            from triton.runtime.interpreter import InterpretedFunction

            with _triton_interpreter_scope():
                InterpretedFunction(_triton_dopt_downdate_argmax_kernel.fn)[(n_blocks,)](
                    lv_in, pr_in, av_in, id_in, out_gain, out_idx, out_above,
                    n_cand=n_cand, alpha=alpha_f, delta=delta_f, BLOCK_N=block_n,
                )
        else:
            _triton_dopt_downdate_argmax_kernel[(n_blocks,)](
                lv_in, pr_in, av_in, id_in, out_gain, out_idx, out_above,
                n_cand=n_cand, alpha=alpha_f, delta=delta_f, BLOCK_N=block_n,
            )
        blk_valid = out_idx < n_cand
        blk_sc = torch.where(blk_valid, out_gain, torch.full_like(out_gain, -torch.inf))
        best_gain = blk_sc.amax()
        has_any = blk_valid.any()
        best_idx = torch.where(
            has_any,
            torch.where(blk_valid & (blk_sc == best_gain), out_idx, torch.full_like(out_idx, n_cand)).amin(),
            torch.zeros((), device=dev, dtype=torch.int64),
        )
        any_above = (out_above > 0).any()
        return lv_in, best_gain, best_idx, any_above

    if use_cuda_graph and (not use_interpreter) and can_use_cuda_triton(lev_c):
        out_lv, best_g, best_i, any_ab = replay_or_capture_cuda_graph(
            _ARGMAX_GRAPH_CACHE,
            (n_cand, alpha_f, delta_f, str(dev)),
            _launch,
            (lev_c, proj_c, avail_i32, inv_c),
        )
        lev.copy_(out_lv)
        return best_g, best_i, any_ab

    _, best_g, best_i, any_ab = _launch(lev_c, proj_c, avail_i32, inv_c)
    if lev_c.data_ptr() != lev.data_ptr():
        lev.copy_(lev_c)
    return best_g, best_i, any_ab
