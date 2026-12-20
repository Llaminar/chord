# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Auto-materialized 64-bit-indexed Triton megakernel source & loader for ``chord_v80.hub_compiler``."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from chord_v80.hub.json_strict import atomic_write_text

_TRITON_FISHER_COV_KERNEL_SRC = '''# Auto-materialized Triton megakernels for chord_v80.hub_compiler (64-bit, B07/B10)
import triton
import triton.language as tl


@triton.jit
def _triton_fisher_joint_pass1_kernel(
    zt_ptr,
    u_ptr,
    mz_ptr,
    ms_ptr,
    sez_ptr,
    ses_ptr,
    sez_u_ptr,
    umin_ptr,
    umax_ptr,
    c_v,
    stride_zt_m,
    stride_zt_v,
    stride_u_m,
    stride_u_v,
    BLOCK_V: tl.constexpr,
):
    """Fused Pass 1 tile reduction for teacher/joint LSE, anchored mean E_p[u'], and diameter R."""
    pid_m = tl.program_id(0).to(tl.int64)
    s_zt_m = tl.full((), stride_zt_m, dtype=tl.int64)
    s_zt_v = tl.full((), stride_zt_v, dtype=tl.int64)
    s_u_m = tl.full((), stride_u_m, dtype=tl.int64)
    s_u_v = tl.full((), stride_u_v, dtype=tl.int64)
    mz = tl.full((), -float("inf"), dtype=tl.float64)
    ms = tl.full((), -float("inf"), dtype=tl.float64)
    u_min = tl.full((), float("inf"), dtype=tl.float64)
    u_max = tl.full((), -float("inf"), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * s_zt_m + vo * s_zt_v, mask=vm, other=-float("inf")).to(tl.float64)
        up = tl.load(u_ptr + pid_m * s_u_m + vo * s_u_v, mask=vm, other=0.0).to(tl.float64)
        zs = tl.where(vm, zt + up, -float("inf"))
        mz = tl.maximum(mz, tl.max(zt, axis=0))
        ms = tl.maximum(ms, tl.max(zs, axis=0))
        u_min = tl.minimum(u_min, tl.min(tl.where(vm, up, float("inf")), axis=0))
        u_max = tl.maximum(u_max, tl.max(tl.where(vm, up, -float("inf")), axis=0))
    sez = tl.zeros((), dtype=tl.float64)
    ses = tl.zeros((), dtype=tl.float64)
    sez_u = tl.zeros((), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * s_zt_m + vo * s_zt_v, mask=vm, other=-float("inf")).to(tl.float64)
        up = tl.load(u_ptr + pid_m * s_u_m + vo * s_u_v, mask=vm, other=0.0).to(tl.float64)
        ez = tl.where(vm, tl.exp(zt - mz), 0.0)
        es = tl.where(vm, tl.exp((zt + up) - ms), 0.0)
        sez += tl.sum(ez, axis=0)
        ses += tl.sum(es, axis=0)
        sez_u += tl.sum(ez * up, axis=0)
    tl.store(mz_ptr + pid_m, mz)
    tl.store(ms_ptr + pid_m, ms)
    tl.store(sez_ptr + pid_m, sez)
    tl.store(ses_ptr + pid_m, ses)
    tl.store(sez_u_ptr + pid_m, sez_u)
    tl.store(umin_ptr + pid_m, u_min)
    tl.store(umax_ptr + pid_m, u_max)


@triton.jit
def _triton_fisher_comp_pass1_kernel(
    zt_ptr,
    a_ptr,
    mz_ptr,
    msk_ptr,
    sesk_ptr,
    sez_ak_ptr,
    c_v,
    stride_zt_m,
    stride_zt_v,
    stride_a_m,
    stride_a_k,
    stride_a_v,
    stride_out_m,
    stride_out_k,
    BLOCK_V: tl.constexpr,
):
    """Fused Pass 1 tile reduction per (token, component) with 64-bit stride arithmetic."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    s_zt_m = tl.full((), stride_zt_m, dtype=tl.int64)
    s_zt_v = tl.full((), stride_zt_v, dtype=tl.int64)
    s_a_m = tl.full((), stride_a_m, dtype=tl.int64)
    s_a_k = tl.full((), stride_a_k, dtype=tl.int64)
    s_a_v = tl.full((), stride_a_v, dtype=tl.int64)
    s_o_m = tl.full((), stride_out_m, dtype=tl.int64)
    s_o_k = tl.full((), stride_out_k, dtype=tl.int64)
    mz = tl.load(mz_ptr + pid_m).to(tl.float64)
    msk = tl.full((), -float("inf"), dtype=tl.float64)
    a_base = pid_m * s_a_m + pid_k * s_a_k
    for v0 in range(0, c_v, BLOCK_V):
        vo = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * s_zt_m + vo * s_zt_v, mask=vm, other=-float("inf")).to(tl.float64)
        ak = tl.load(a_ptr + a_base + vo * s_a_v, mask=vm, other=0.0).to(tl.float64)
        zsk = tl.where(vm, zt + ak, -float("inf"))
        msk = tl.maximum(msk, tl.max(zsk, axis=0))
    sesk = tl.zeros((), dtype=tl.float64)
    sez_ak = tl.zeros((), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * s_zt_m + vo * s_zt_v, mask=vm, other=-float("inf")).to(tl.float64)
        ak = tl.load(a_ptr + a_base + vo * s_a_v, mask=vm, other=0.0).to(tl.float64)
        ez = tl.where(vm, tl.exp(zt - mz), 0.0)
        esk = tl.where(vm, tl.exp((zt + ak) - msk), 0.0)
        sesk += tl.sum(esk, axis=0)
        sez_ak += tl.sum(ez * ak, axis=0)
    off = pid_m * s_o_m + pid_k * s_o_k
    tl.store(msk_ptr + off, msk)
    tl.store(sesk_ptr + off, sesk)
    tl.store(sez_ak_ptr + off, sez_ak)


@triton.jit
def _triton_fisher_joint_pass2_kernel(
    zt_ptr,
    u_ptr,
    res_ptr,
    lse_t_ptr,
    mu_u_ptr,
    mu_res_ptr,
    out_var_u_ptr,
    out_var_res_ptr,
    out_breg_u_ptr,
    c_v,
    stride_zt_m,
    stride_zt_v,
    stride_u_m,
    stride_u_v,
    stride_r_m,
    stride_r_v,
    BLOCK_V: tl.constexpr,
):
    """Fused Pass 2 centered Fisher variance Var_p(u), Var_p(t_res), and non-negative Bregman sum."""
    pid_m = tl.program_id(0).to(tl.int64)
    s_zt_m = tl.full((), stride_zt_m, dtype=tl.int64)
    s_zt_v = tl.full((), stride_zt_v, dtype=tl.int64)
    s_u_m = tl.full((), stride_u_m, dtype=tl.int64)
    s_u_v = tl.full((), stride_u_v, dtype=tl.int64)
    s_r_m = tl.full((), stride_r_m, dtype=tl.int64)
    s_r_v = tl.full((), stride_r_v, dtype=tl.int64)
    lse_t = tl.load(lse_t_ptr + pid_m).to(tl.float64)
    mu_u = tl.load(mu_u_ptr + pid_m).to(tl.float64)
    mu_r = tl.load(mu_res_ptr + pid_m).to(tl.float64)
    var_u = tl.zeros((), dtype=tl.float64)
    var_r = tl.zeros((), dtype=tl.float64)
    breg = tl.zeros((), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * s_zt_m + vo * s_zt_v, mask=vm, other=-float("inf")).to(tl.float64)
        up = tl.load(u_ptr + pid_m * s_u_m + vo * s_u_v, mask=vm, other=0.0).to(tl.float64)
        rp = tl.load(res_ptr + pid_m * s_r_m + vo * s_r_v, mask=vm, other=0.0).to(tl.float64)
        pz = tl.where(vm, tl.exp(zt - lse_t), 0.0)
        du = up - mu_u
        dr = rp - mu_r
        var_u += tl.sum(pz * (du * du), axis=0)
        var_r += tl.sum(pz * (dr * dr), axis=0)
        small = tl.abs(du) <= 1e-3
        du2 = du * du
        taylor = du2 * (0.5 + du * (1.0 / 6.0 + du * (1.0 / 24.0 + du * (1.0 / 120.0 + du / 720.0))))
        du_c = tl.where(small | (du < -500.0), 0.0, tl.minimum(tl.maximum(du, -500.0), 500.0))
        exact = tl.where(du < -500.0, -du - 1.0, (tl.exp(du_c) - 1.0) - du_c)
        em1 = tl.where(small, taylor, exact)
        breg += tl.sum(pz * em1, axis=0)
    tl.store(out_var_u_ptr + pid_m, var_u)
    tl.store(out_var_res_ptr + pid_m, var_r)
    tl.store(out_breg_u_ptr + pid_m, breg)


@triton.jit
def _triton_fisher_weight_emit_pass2_kernel(
    zt_ptr,
    a_ptr,
    lse_t_ptr,
    mu_a_ptr,
    w_out_ptr,
    breg_k_ptr,
    max_dc_k_ptr,
    c_v,
    stride_zt_m,
    stride_zt_v,
    stride_a_m,
    stride_a_k,
    stride_a_v,
    stride_mu_m,
    stride_mu_k,
    stride_w_m,
    stride_w_k,
    stride_w_v,
    BLOCK_V: tl.constexpr,
):
    """Fused Pass 2 emitter: W_tile[m,k,v] = sqrt(p)*(a'_k - mu_k) + Bregman sum + max_dc_k (B07)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    s_zt_m = tl.full((), stride_zt_m, dtype=tl.int64)
    s_zt_v = tl.full((), stride_zt_v, dtype=tl.int64)
    s_a_m = tl.full((), stride_a_m, dtype=tl.int64)
    s_a_k = tl.full((), stride_a_k, dtype=tl.int64)
    s_a_v = tl.full((), stride_a_v, dtype=tl.int64)
    s_mu_m = tl.full((), stride_mu_m, dtype=tl.int64)
    s_mu_k = tl.full((), stride_mu_k, dtype=tl.int64)
    s_w_m = tl.full((), stride_w_m, dtype=tl.int64)
    s_w_k = tl.full((), stride_w_k, dtype=tl.int64)
    s_w_v = tl.full((), stride_w_v, dtype=tl.int64)
    lse_t = tl.load(lse_t_ptr + pid_m).to(tl.float64)
    mu_off = pid_m * s_mu_m + pid_k * s_mu_k
    mu_k = tl.load(mu_a_ptr + mu_off).to(tl.float64)
    a_base = pid_m * s_a_m + pid_k * s_a_k
    w_base = pid_m * s_w_m + pid_k * s_w_k
    breg = tl.zeros((), dtype=tl.float64)
    max_dc = tl.full((), -float("inf"), dtype=tl.float64)
    for v0 in range(0, c_v, BLOCK_V):
        vo = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
        vm = vo < c_v
        zt = tl.load(zt_ptr + pid_m * s_zt_m + vo * s_zt_v, mask=vm, other=-float("inf")).to(tl.float64)
        ak = tl.load(a_ptr + a_base + vo * s_a_v, mask=vm, other=0.0).to(tl.float64)
        pz = tl.where(vm, tl.exp(zt - lse_t), 0.0)
        dc = ak - mu_k
        max_dc = tl.maximum(max_dc, tl.max(tl.where(vm, dc, -float("inf")), axis=0))
        w_val = tl.sqrt(tl.maximum(pz, 0.0)) * dc
        tl.store(w_out_ptr + w_base + vo * s_w_v, w_val, mask=vm)
        small = tl.abs(dc) <= 1e-3
        dc2 = dc * dc
        taylor = dc2 * (0.5 + dc * (1.0 / 6.0 + dc * (1.0 / 24.0 + dc * (1.0 / 120.0 + dc / 720.0))))
        dc_c = tl.where(small | (dc < -500.0), 0.0, tl.minimum(tl.maximum(dc, -500.0), 500.0))
        exact = tl.where(dc < -500.0, -dc - 1.0, (tl.exp(dc_c) - 1.0) - dc_c)
        em1 = tl.where(small, taylor, exact)
        breg += tl.sum(pz * em1, axis=0)
    tl.store(breg_k_ptr + mu_off, breg)
    tl.store(max_dc_k_ptr + mu_off, max_dc)
'''

_TRITON_MOD_CACHE: dict[str, Any] = {}


def is_fake_mode_active_v80() -> bool:
    """Detect whether PyTorch FakeTensorMode is active without triggering host syncs."""
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
    except Exception:
        return False


def load_triton_fisher_module_v80() -> Any | None:
    """Lazily materialize and load Triton Fisher-covariance megakernels."""
    if "mod" in _TRITON_MOD_CACHE:
        return _TRITON_MOD_CACHE["mod"]
    try:
        import triton  # noqa: F401
    except ImportError:
        _TRITON_MOD_CACHE["mod"] = None
        return None
    digest = hashlib.sha256(_TRITON_FISHER_COV_KERNEL_SRC.encode("utf-8")).hexdigest()[:16]
    kpath = Path(tempfile.gettempdir()) / f"chord_v80_triton_fisher_cov_{digest}.py"
    if not kpath.is_file():
        atomic_write_text(kpath, _TRITON_FISHER_COV_KERNEL_SRC)
    spec = importlib.util.spec_from_file_location(f"_chord_triton_fisher_cov_{digest}", kpath)
    if spec is None or spec.loader is None:
        _TRITON_MOD_CACHE["mod"] = None
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_MOD_CACHE["mod"] = mod
    return mod


def can_use_triton_fisher_cov(device: torch.device, *, allow_interpret: bool = True) -> bool:
    """Return True when Triton Fisher-covariance kernels are eligible (real CUDA or TRITON_INTERPRET=1)."""
    if is_fake_mode_active_v80():
        return False
    interpret = allow_interpret and os.environ.get("TRITON_INTERPRET", "0") == "1"
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        return load_triton_fisher_module_v80() is not None
    if interpret:
        return load_triton_fisher_module_v80() is not None
    return False


__all__ = [
    "_TRITON_FISHER_COV_KERNEL_SRC",
    "can_use_triton_fisher_cov",
    "is_fake_mode_active_v80",
    "load_triton_fisher_module_v80",
]
