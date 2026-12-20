# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Resident Triton megakernels & CUDA-Graph stage cache for ``chord_v80.ooc_streaming`` (Rule 4)."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text
from chord_v80.ooc_streaming.ledger import _is_fake_mode_active

_TRITON_OOC_KERNEL_SRC = '''# Auto-materialized Triton megakernels for chord_v80.ooc_streaming
import triton
import triton.language as tl


@triton.jit
def _triton_chan_centered_var_tile_kernel(
    p_ptr,
    w_ptr,
    mu_ptr,
    out_var_ptr,
    m_tok,
    c_v,
    d_dim,
    stride_pm,
    stride_pv,
    stride_wv,
    stride_wd,
    stride_mm,
    stride_md,
    stride_om,
    stride_od,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Resident 1-launch BLOCK_M-tiled FP64 centered variance (reuses W across BLOCK_M tokens)."""
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    m_mask = m_offs < m_tok
    d_mask = d_offs < d_dim
    mu_val = tl.load(
        mu_ptr + m_offs[:, None] * stride_mm + d_offs[None, :] * stride_md,
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float64)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float64)
    v_idx = tl.arange(0, BLOCK_V)
    for v0 in range(0, c_v, BLOCK_V):
        v_offs = v0 + v_idx
        v_mask = v_offs < c_v
        p_tile = tl.load(
            p_ptr + m_offs[:, None] * stride_pm + v_offs[None, :] * stride_pv,
            mask=m_mask[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float64)
        w_blk = tl.load(
            w_ptr + v_offs[:, None] * stride_wv + d_offs[None, :] * stride_wd,
            mask=v_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float64)
        for vi in range(0, BLOCK_V):
            pv = tl.sum(tl.where(v_idx[None, :] == vi, p_tile, 0.0), axis=1)
            wv = tl.sum(tl.where(v_idx[:, None] == vi, w_blk, 0.0), axis=0)
            diff = wv[None, :] - mu_val
            acc += pv[:, None] * (diff * diff)
    tl.store(
        out_var_ptr + m_offs[:, None] * stride_om + d_offs[None, :] * stride_od,
        acc,
        mask=m_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _triton_kl_ooc29_pass1_kernel(
    zt_ptr,
    zs_ptr,
    mz_ptr,
    ms_ptr,
    sez_ptr,
    ses_ptr,
    sez_du_ptr,
    dmin_ptr,
    dmax_ptr,
    c_v,
    stride_zt_m,
    stride_zt_v,
    stride_zs_m,
    stride_zs_v,
    BLOCK_V: tl.constexpr,
):
    """Resident 1-launch Pass 1 KL/OOC29 tile reduction in FP64 registers (zero [M, C_v] HBM temps)."""
    pid_m = tl.program_id(0)
    mz = tl.full((), -float("inf"), dtype=tl.float64)
    ms = tl.full((), -float("inf"), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = v0 + tl.arange(0, BLOCK_V)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * stride_zt_m + vo * stride_zt_v, mask=vm, other=-float("inf")).to(tl.float64)
        zs = tl.load(zs_ptr + pid_m * stride_zs_m + vo * stride_zs_v, mask=vm, other=-float("inf")).to(tl.float64)
        mz = tl.maximum(mz, tl.max(zt, axis=0))
        ms = tl.maximum(ms, tl.max(zs, axis=0))
    sez = tl.zeros((), dtype=tl.float64)
    ses = tl.zeros((), dtype=tl.float64)
    sez_du = tl.zeros((), dtype=tl.float64)
    dmin = tl.full((), float("inf"), dtype=tl.float64)
    dmax = tl.full((), -float("inf"), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = v0 + tl.arange(0, BLOCK_V)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * stride_zt_m + vo * stride_zt_v, mask=vm, other=0.0).to(tl.float64)
        zs = tl.load(zs_ptr + pid_m * stride_zs_m + vo * stride_zs_v, mask=vm, other=0.0).to(tl.float64)
        zt_s = zt - mz
        zs_s = zs - ms
        ez = tl.where(vm, tl.exp(zt_s), 0.0)
        es = tl.where(vm, tl.exp(zs_s), 0.0)
        # Error-free Knuth paired_du_f64 (preserves 1e-18 B09 sub-ULP & +-1e308 overflow!)
        r_hi = zs - zt
        r_v = r_hi - zs
        r_lo = (zs - (r_hi - r_v)) - (zt + r_v)
        dm_hi = ms - mz
        dm_v = dm_hi - ms
        dm_lo = (ms - (dm_hi - dm_v)) - (mz + dm_v)
        p_hi = r_hi - dm_hi
        p_v = p_hi - r_hi
        p_lo = (r_hi - (p_hi - p_v)) - (dm_hi + p_v)
        paired = p_hi + (p_lo + (r_lo - dm_lo))
        du_sep = zs_s - zt_s
        use_p = (
            (paired == paired)
            & (tl.abs(paired) != float("inf"))
            & ((tl.abs(r_hi) + tl.abs(dm_hi)) < (tl.abs(zt_s) + tl.abs(zs_s)))
        )
        du = tl.where(use_p, paired, du_sep)
        sez += tl.sum(ez, axis=0)
        ses += tl.sum(es, axis=0)
        sez_du += tl.sum(ez * du, axis=0)
        dmin = tl.minimum(dmin, tl.min(tl.where(vm, du, float("inf")), axis=0))
        dmax = tl.maximum(dmax, tl.max(tl.where(vm, du, -float("inf")), axis=0))
    tl.store(mz_ptr + pid_m, mz)
    tl.store(ms_ptr + pid_m, ms)
    tl.store(sez_ptr + pid_m, sez)
    tl.store(ses_ptr + pid_m, ses)
    tl.store(sez_du_ptr + pid_m, sez_du)
    tl.store(dmin_ptr + pid_m, dmin)
    tl.store(dmax_ptr + pid_m, dmax)


@triton.jit
def _triton_kl_ooc29_pass2_kernel(
    zt_ptr,
    zs_ptr,
    mz_ptr,
    ms_ptr,
    sez_ptr,
    mean_du_ptr,
    out_var_ptr,
    out_expm1_ptr,
    c_v,
    stride_zt_m,
    stride_zt_v,
    stride_zs_m,
    stride_zs_v,
    BLOCK_V: tl.constexpr,
):
    """Resident 1-launch Pass 2 KL/OOC29 centered variance & expm1(dc)-dc in FP64 registers."""
    pid_m = tl.program_id(0)
    mz = tl.load(mz_ptr + pid_m).to(tl.float64)
    ms = tl.load(ms_ptr + pid_m).to(tl.float64)
    sez = tl.maximum(tl.load(sez_ptr + pid_m).to(tl.float64), 1e-300)
    mean_du = tl.load(mean_du_ptr + pid_m).to(tl.float64)
    inv_sez = 1.0 / sez
    var_acc = tl.zeros((), dtype=tl.float64)
    exp_acc = tl.zeros((), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = v0 + tl.arange(0, BLOCK_V)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * stride_zt_m + vo * stride_zt_v, mask=vm, other=0.0).to(tl.float64)
        zs = tl.load(zs_ptr + pid_m * stride_zs_m + vo * stride_zs_v, mask=vm, other=0.0).to(tl.float64)
        zt_s = zt - mz
        zs_s = zs - ms
        pz = tl.where(vm, tl.exp(zt_s) * inv_sez, 0.0)
        r_hi = zs - zt
        r_v = r_hi - zs
        r_lo = (zs - (r_hi - r_v)) - (zt + r_v)
        dm_hi = ms - mz
        dm_v = dm_hi - ms
        dm_lo = (ms - (dm_hi - dm_v)) - (mz + dm_v)
        p_hi = r_hi - dm_hi
        p_v = p_hi - r_hi
        p_lo = (r_hi - (p_hi - p_v)) - (dm_hi + p_v)
        paired = p_hi + (p_lo + (r_lo - dm_lo))
        du_sep = zs_s - zt_s
        use_p = (
            (paired == paired)
            & (tl.abs(paired) != float("inf"))
            & ((tl.abs(r_hi) + tl.abs(dm_hi)) < (tl.abs(zt_s) + tl.abs(zs_s)))
        )
        dc = tl.where(use_p, paired, du_sep) - mean_du
        pos = vm & (pz > 0.0)
        var_acc += tl.sum(tl.where(pos, pz * (dc * dc), 0.0), axis=0)
        small = tl.abs(dc) <= 1e-3
        dc2 = dc * dc
        taylor = dc2 * (0.5 + dc * (1.0 / 6.0 + dc * (1.0 / 24.0 + dc * (1.0 / 120.0 + dc / 720.0))))
        dc_c = tl.where(small | (dc < -500.0), 0.0, tl.minimum(tl.maximum(dc, -500.0), 500.0))
        exact = tl.where(dc < -500.0, -dc - 1.0, (tl.exp(dc_c) - 1.0) - dc_c)
        em1 = tl.where(small, taylor, exact)
        tail_uf = vm & (zt_s < -700.0) & ((zt_s + dc) > -745.0)
        exp_term = tl.where(
            tail_uf,
            tl.exp(tl.minimum(zt_s + dc, 500.0)) * inv_sez,
            tl.where(pos, pz * em1, 0.0),
        )
        exp_acc += tl.sum(exp_term, axis=0)
    tl.store(out_var_ptr + pid_m, var_acc)
    tl.store(out_expm1_ptr + pid_m, exp_acc)
'''

_TRITON_MOD_CACHE: dict[str, Any] = {}


def _load_triton_ooc_module() -> Any | None:
    """Lazily compile & load resident Triton OOC megakernels when Triton + CUDA are active."""
    if "mod" in _TRITON_MOD_CACHE:
        return _TRITON_MOD_CACHE["mod"]
    try:
        import triton  # noqa: F401
    except ImportError:
        _TRITON_MOD_CACHE["mod"] = None
        return None
    digest = hashlib.sha256(_TRITON_OOC_KERNEL_SRC.encode("utf-8")).hexdigest()[:16]
    kpath = Path(tempfile.gettempdir()) / f"chord_v80_triton_ooc_{digest}.py"
    if not kpath.is_file():
        atomic_write_text(kpath, _TRITON_OOC_KERNEL_SRC)
    spec = importlib.util.spec_from_file_location(f"_chord_triton_ooc_{digest}", kpath)
    if spec is None or spec.loader is None:
        _TRITON_MOD_CACHE["mod"] = None
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_MOD_CACHE["mod"] = mod
    return mod


def can_use_triton_ooc_cuda(device: torch.device) -> bool:
    """Return True iff real CUDA + Triton megakernels are active (False on CPU/FakeTensorMode)."""
    if device.type != "cuda" or _is_fake_mode_active() or not torch.cuda.is_available():
        return False
    return _load_triton_ooc_module() is not None


def _exact_centered_var_rows_v80(p_blk: Tensor, w_tile: Tensor, mu_blk: Tensor) -> Tensor:
    """Zero-cancellation centered variance ``sum_v p[m,v] * (W[v,d] - mu[m,d])^2`` (Triton or row-chunked)."""
    m_tok, c_v = int(p_blk.shape[0]), int(p_blk.shape[1])
    d_dim = int(w_tile.shape[1])
    mod = _load_triton_ooc_module() if can_use_triton_ooc_cuda(p_blk.device) else None
    if mod is not None:
        p_c = p_blk.contiguous()
        w_c = w_tile.contiguous()
        mu_c = mu_blk.contiguous()
        out_var = torch.empty((m_tok, d_dim), dtype=torch.float64, device=p_blk.device)
        block_m = 16
        block_d = 64
        grid = ((m_tok + block_m - 1) // block_m, (d_dim + block_d - 1) // block_d)
        mod._triton_chan_centered_var_tile_kernel[grid](
            p_c,
            w_c,
            mu_c,
            out_var,
            m_tok,
            c_v,
            d_dim,
            p_c.stride(0),
            p_c.stride(1),
            w_c.stride(0),
            w_c.stride(1),
            mu_c.stride(0),
            mu_c.stride(1),
            out_var.stride(0),
            out_var.stride(1),
            BLOCK_M=block_m,
            BLOCK_V=16,
            BLOCK_D=block_d,
        )
        return out_var.clamp_min(0.0)
    out = torch.empty((m_tok, d_dim), dtype=torch.float64, device=p_blk.device)
    r_step = max(1, min(m_tok, 4))
    for r0 in range(0, m_tok, r_step):
        r1 = min(m_tok, r0 + r_step)
        diff = w_tile.unsqueeze(0) - mu_blk[r0:r1].unsqueeze(1)
        out[r0:r1] = (p_blk[r0:r1].unsqueeze(-1) * diff.square()).sum(dim=1)
    return out.clamp_min(0.0)


def chan_mean_and_var_tile_v80(
    p_blk: Tensor,
    w_tile: Tensor,
    w_bar: Tensor,
    w_centered: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute cancellation-free ``(mu_blk, var_blk)`` with 0 ``[M,C_v,D]`` OOM spike (B05/B09)."""
    delta_mu = p_blk @ w_centered
    mu_shift = w_bar.unsqueeze(0) + delta_mu
    m_tok = int(p_blk.shape[0])
    second_mom = p_blk @ w_centered.square()
    dmu2 = delta_mu.square()
    var_gemm = (second_mom - dmu2).clamp_min(0.0)
    safe = (dmu2 <= 0.5 * second_mom) & torch.isfinite(var_gemm)
    if (m_tok < 8 and can_use_triton_ooc_cuda(p_blk.device)) or (
        not _is_fake_mode_active() and bool((~safe).any().item())
    ):
        mu_direct = p_blk @ w_tile
        mu_use = torch.where(safe, mu_shift, mu_direct)
        var_exact = _exact_centered_var_rows_v80(p_blk, w_tile, mu_use)
        return mu_use, torch.where(safe, var_gemm, var_exact)
    return mu_shift, var_gemm


def chan_centered_var_tile_v80(
    p_blk: Tensor,
    w_tile: Tensor,
    mu_blk: Tensor,
    w_bar: Tensor,
    w_centered: Tensor,
) -> Tensor:
    """Compute cancellation-free per-token diagonal variance with 0 ``[M,C_v,D]`` OOM spike (B05/B09)."""
    m_tok = int(p_blk.shape[0])
    if m_tok < 8 and can_use_triton_ooc_cuda(p_blk.device):
        return _exact_centered_var_rows_v80(p_blk, w_tile, mu_blk)
    delta_mu = mu_blk - w_bar.unsqueeze(0)
    second_mom = p_blk @ w_centered.square()
    dmu2 = delta_mu.square()
    var_gemm = (second_mom - dmu2).clamp_min(0.0)
    safe = (dmu2 <= 0.5 * second_mom) & torch.isfinite(var_gemm)
    if not _is_fake_mode_active() and bool((~safe).any().item()):
        var_exact = _exact_centered_var_rows_v80(p_blk, w_tile, mu_blk)
        return torch.where(safe, var_gemm, var_exact)
    return var_gemm


def make_triton_kl_tile_hooks_v80(
    device: torch.device,
) -> tuple[
    Callable[[Tensor, Tensor], tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] | None,
    Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]] | None,
]:
    """Return 1-launch resident Triton Pass 1 & Pass 2 KL/OOC29 tile hooks on CUDA (else ``(None, None)``)."""
    mod = _load_triton_ooc_module() if can_use_triton_ooc_cuda(device) else None
    if mod is None:
        return None, None

    def _p1(zt: Tensor, zs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        m_tok, c_v = int(zt.shape[0]), int(zt.shape[1])
        zt_c, zs_c = zt.contiguous(), zs.contiguous()
        mz = torch.empty((m_tok,), dtype=torch.float64, device=device)
        ms = torch.empty((m_tok,), dtype=torch.float64, device=device)
        sez = torch.empty((m_tok,), dtype=torch.float64, device=device)
        ses = torch.empty((m_tok,), dtype=torch.float64, device=device)
        sez_du = torch.empty((m_tok,), dtype=torch.float64, device=device)
        dmin = torch.empty((m_tok,), dtype=torch.float64, device=device)
        dmax = torch.empty((m_tok,), dtype=torch.float64, device=device)
        mod._triton_kl_ooc29_pass1_kernel[(m_tok,)](
            zt_c,
            zs_c,
            mz,
            ms,
            sez,
            ses,
            sez_du,
            dmin,
            dmax,
            c_v,
            zt_c.stride(0),
            zt_c.stride(1),
            zs_c.stride(0),
            zs_c.stride(1),
            BLOCK_V=256,
        )
        return mz, ms, sez, ses, sez_du, dmin, dmax

    def _p2(zt: Tensor, zs: Tensor, mz: Tensor, ms: Tensor, sez: Tensor, mean_du: Tensor) -> tuple[Tensor, Tensor]:
        m_tok, c_v = int(zt.shape[0]), int(zt.shape[1])
        zt_c, zs_c = zt.contiguous(), zs.contiguous()
        out_var = torch.empty((m_tok,), dtype=torch.float64, device=device)
        out_exp = torch.empty((m_tok,), dtype=torch.float64, device=device)
        mod._triton_kl_ooc29_pass2_kernel[(m_tok,)](
            zt_c,
            zs_c,
            mz.contiguous(),
            ms.contiguous(),
            sez.contiguous(),
            mean_du.contiguous(),
            out_var,
            out_exp,
            c_v,
            zt_c.stride(0),
            zt_c.stride(1),
            zs_c.stride(0),
            zs_c.stride(1),
            BLOCK_V=256,
        )
        return out_var, out_exp

    return _p1, _p2


class CUDAGraphStageCacheV80:
    """Bounded LRU ``torch.cuda.CUDAGraph`` capture & replay cache for static-shape OOC stages (Rule 4).

    On real CUDA, captures a fixed-shape callable once on static buffers and replays the entire
    stage in **1 host launch**. On CPU or ``FakeTensorMode``, executes directly with zero overhead.
    """

    def __init__(self, device: torch.device, *, max_entries: int = 8) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.device = device
        self.max_entries = max_entries
        self._enabled = device.type == "cuda" and (not _is_fake_mode_active()) and torch.cuda.is_available()
        self._entries: OrderedDict[tuple[Any, ...], tuple[Any, tuple[Tensor, ...], tuple[Tensor, ...]]] = OrderedDict()
        self.captures: int = 0
        self.replays: int = 0

    def run(
        self,
        key: tuple[Any, ...],
        inputs: tuple[Tensor, ...],
        fn: Callable[..., tuple[Tensor, ...]],
    ) -> tuple[Tensor, ...]:
        """Run ``fn(*inputs)``, capturing into a reusable ``CUDAGraph`` on CUDA or calling directly on CPU."""
        if not self._enabled or torch.cuda.is_current_stream_capturing():
            return fn(*inputs)
        stream_id = int(torch.cuda.current_stream(self.device).cuda_stream)
        full_key = (key, stream_id)
        entry = self._entries.get(full_key)
        if entry is not None:
            self._entries.move_to_end(full_key)
            graph, static_in, static_out = entry
            for dst, src in zip(static_in, inputs, strict=True):
                dst.copy_(src)
            graph.replay()
            self.replays += 1
            return tuple(o.clone() for o in static_out)

        static_in = tuple(x.detach().clone() for x in inputs)
        # Warmup on current stream before capture to materialize cuBLAS/Triton workspaces
        _ = fn(*static_in)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = fn(*static_in)
        self.captures += 1
        while len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
        self._entries[full_key] = (graph, static_in, static_out)
        graph.replay()
        self.replays += 1
        return tuple(o.clone() for o in static_out)

    def clear(self) -> None:
        self._entries.clear()


__all__ = [
    "CUDAGraphStageCacheV80",
    "can_use_triton_ooc_cuda",
    "chan_centered_var_tile_v80",
    "chan_mean_and_var_tile_v80",
    "make_triton_kl_tile_hooks_v80",
]
