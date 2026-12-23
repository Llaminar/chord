# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Bitwise Batch-Invariant Linear & RMSNorm Triton Kernels (0 split-K, 0 .f64, 0/0/0 spills)."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "TRITON_BI_KERNEL_SRC",
    "can_use_triton_bi_v80",
    "measure_batch_drift_bound_v80",
    "triton_bi_linear_v80",
    "triton_bi_rmsnorm_v80",
]

_TRITON_BI_MOD_CACHE: dict[tuple[str, bool], Any] = {}

TRITON_BI_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_bi_linear_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    """Fixed-BLOCK_K zero-split-K batch-invariant Linear: Y[m, n] = X[m, :] @ W[n, :].T + b[n]."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    m64, n64, k64 = z64 + M, z64 + N, z64 + K

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    k_ar = tl.arange(0, BLOCK_K).to(tl.int64)
    m_ok = m_offs < m64
    n_ok = n_offs < n64

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = (z64 + k0) + k_ar
        k_ok = k_offs < k64
        x_t = tl.load(X_ptr + m_offs[:, None] * k64 + k_offs[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        w_t = tl.load(W_ptr + n_offs[:, None] * k64 + k_offs[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0.0)
        if USE_IEEE:
            acc += tl.dot(x_t.to(tl.float32), tl.trans(w_t.to(tl.float32)), input_precision="ieee")
        else:
            acc += tl.dot(x_t, tl.trans(w_t.to(x_t.dtype)))

    if HAS_BIAS:
        b_v = tl.load(B_ptr + n_offs, mask=n_ok, other=0.0).to(tl.float32)
        acc = acc + b_v[None, :]

    y_ptrs = Y_ptr + m_offs[:, None] * n64 + n_offs[None, :]
    tl.store(y_ptrs, acc, mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _triton_bi_rmsnorm_kernel(
    X_ptr, W_ptr, Y_ptr,
    D, eps,
    BLOCK_D: tl.constexpr,
):
    """Fixed-BLOCK_D 1-warp batch-invariant RMSNorm (0 st.shared, 0 bar.sync, 0 .f64, 0.0 diff)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    row_idx = tl.program_id(0).to(tl.int64)
    d64 = z64 + D
    d_ar = tl.arange(0, BLOCK_D).to(tl.int64)
    row_base = row_idx * d64

    ss = tl.full((), 0.0, dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        d_offs = (z64 + d0) + d_ar
        d_ok = d_offs < d64
        x_v = tl.load(X_ptr + row_base + d_offs, mask=d_ok, other=0.0).to(tl.float32)
        ss = ss + tl.sum(x_v * x_v, axis=0)

    rstd = tl.rsqrt(ss / d64.to(tl.float32) + eps)
    for d0 in range(0, D, BLOCK_D):
        d_offs = (z64 + d0) + d_ar
        d_ok = d_offs < d64
        x_raw = tl.load(X_ptr + row_base + d_offs, mask=d_ok, other=0.0)
        w_raw = tl.load(W_ptr + d_offs, mask=d_ok, other=0.0)
        y_v = (x_raw.to(tl.float32) * rstd * w_raw.to(tl.float32)).to(x_raw.dtype)
        tl.store(Y_ptr + row_base + d_offs, y_v, mask=d_ok)
'''


def can_use_triton_bi_v80(x: Tensor, w: Tensor) -> bool:
    """Return True iff fixed-reduction batch-invariant Triton Linear/RMSNorm kernels are admissible."""
    if _is_fake_mode_active():
        return False
    allowed = (torch.bfloat16, torch.float16, torch.float32)
    if x.dtype not in allowed or w.dtype not in allowed:
        return False
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    is_real_cuda = x.is_cuda and (x.device.type == "cuda") and torch.cuda.is_available()
    if not (is_real_cuda or interpret):
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:
        return False
    return True


def _load_triton_bi_module_v80() -> Any | None:
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    try:
        import triton
    except Exception:
        return None
    tl_sum = getattr(getattr(getattr(triton, "language", None), "standard", None), "sum", None)
    if tl_sum is not None and (type(tl_sum).__name__ == "InterpretedFunction") != interpret:
        return None
    rt_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    if rt_knobs is not None:
        rt_knobs.interpret = interpret
    key = hashlib.sha256(TRITON_BI_KERNEL_SRC.encode("utf-8")).hexdigest()[:24]
    cached = _TRITON_BI_MOD_CACHE.get((key, interpret))
    if cached is not None:
        return cached
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"chord_v80_bi_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_BI_KERNEL_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    mod_name = f"_chord_v80_bi_{key}_{'interp' if interpret else 'jit'}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_BI_MOD_CACHE[(key, interpret)] = mod
    return mod


@torch.no_grad()
def triton_bi_linear_v80(
    x: Tensor, weight: Tensor, bias: Tensor | None = None, *, use_triton: bool = True
) -> Tensor:
    """Fixed-BLOCK_K batch-invariant Linear (0.0 diff across B=1 vs B>1 and Q_len=1 vs Q_len=gamma+1)."""
    if x.ndim < 1 or weight.ndim != 2:
        raise ValueError(f"Expected x.ndim >= 1 and 2D weight, got {x.ndim}D / {weight.ndim}D")
    orig_shape = x.shape
    k_dim = int(orig_shape[-1])
    n_dim, w_k = int(weight.size(0)), int(weight.size(1))
    if w_k != k_dim:
        raise ValueError(f"weight K={w_k} != x K={k_dim}")
    if bias is not None and (bias.ndim != 1 or int(bias.size(0)) != n_dim):
        raise ValueError(f"bias shape {tuple(bias.shape)} != ({n_dim},)")
    m_dim = math.prod(int(s) for s in orig_shape[:-1])
    if m_dim == 0 or n_dim == 0:
        return torch.empty((*orig_shape[:-1], n_dim), device=x.device, dtype=x.dtype)
    if k_dim == 0:
        out = torch.zeros((*orig_shape[:-1], n_dim), device=x.device, dtype=x.dtype)
        if bias is not None:
            out = out + bias.to(device=x.device, dtype=x.dtype)
        return out
    x_2d = x.reshape(m_dim, k_dim).contiguous()

    if use_triton and k_dim > 0 and can_use_triton_bi_v80(x_2d, weight):
        mod = _load_triton_bi_module_v80()
        if mod is not None:
            w_c = weight.contiguous()
            b_c = bias.contiguous() if bias is not None else w_c
            y_f32 = torch.empty((m_dim, n_dim), device=x_2d.device, dtype=torch.float32)
            bm, bn, bk = 16, 32, 32
            use_ieee = x_2d.dtype == torch.float32
            grid = ((m_dim + bm - 1) // bm, (n_dim + bn - 1) // bn)
            mod._triton_bi_linear_kernel[grid](
                x_2d, w_c, b_c, y_f32, m_dim, n_dim, k_dim,
                HAS_BIAS=(bias is not None), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                USE_IEEE=use_ieee,
                num_warps=4, num_stages=1 if use_ieee else 2, enable_fp_fusion=False, maxnreg=128,
            )
            return y_f32.to(x.dtype).reshape(*orig_shape[:-1], n_dim)

    acc = torch.zeros((m_dim, n_dim), device=x_2d.device, dtype=torch.float32)
    w_f = weight.to(dtype=x_2d.dtype).float()
    x_f = x_2d.float()
    for n0 in range(0, n_dim, 64):
        n1 = min(n_dim, n0 + 64)
        w_n = w_f[n0:n1]
        acc_n = torch.zeros((m_dim, n1 - n0), device=x_2d.device, dtype=torch.float32)
        for k0 in range(0, k_dim, 32):
            k1 = min(k_dim, k0 + 32)
            acc_n = acc_n + (x_f[:, None, k0:k1] * w_n[None, :, k0:k1]).sum(dim=-1)
        acc[:, n0:n1] = acc_n
    if bias is not None:
        acc = acc + bias.float().unsqueeze(0)
    return acc.to(x.dtype).reshape(*orig_shape[:-1], n_dim)


@torch.no_grad()
def triton_bi_rmsnorm_v80(
    x: Tensor, weight: Tensor, *, eps: float = 1.0e-6, use_triton: bool = True
) -> Tensor:
    """Fixed-BLOCK_D 1-warp batch-invariant RMSNorm (0 st.shared, 0.0 diff across B=1 vs B>1)."""
    if x.ndim < 1 or weight.ndim != 1:
        raise ValueError(f"Expected x.ndim >= 1 and 1D weight, got {x.ndim}D / {weight.ndim}D")
    orig_shape = x.shape
    d_dim = int(orig_shape[-1])
    if int(weight.size(0)) != d_dim:
        raise ValueError(f"weight D={int(weight.size(0))} != x D={d_dim}")
    if d_dim == 0:
        raise ValueError("RMSNorm requires last dimension D > 0")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite > 0, got {eps!r}")
    x_2d = x.reshape(-1, d_dim).contiguous()
    m_dim = int(x_2d.size(0))
    if m_dim == 0:
        return torch.empty_like(x)

    if use_triton and can_use_triton_bi_v80(x_2d, weight):
        mod = _load_triton_bi_module_v80()
        if mod is not None:
            w_c = weight.contiguous()
            y_out = torch.empty_like(x_2d)
            mod._triton_bi_rmsnorm_kernel[(m_dim,)](
                x_2d, w_c, y_out, d_dim, float(eps),
                BLOCK_D=128, num_warps=1, num_stages=1, enable_fp_fusion=False, maxnreg=128,
            )
            return y_out.reshape(orig_shape)

    ss = torch.zeros((m_dim,), device=x_2d.device, dtype=torch.float32)
    x_f = x_2d.float()
    for d0 in range(0, d_dim, 128):
        d1 = min(d_dim, d0 + 128)
        chunk = x_f[:, d0:d1]
        ss = ss + (chunk * chunk).sum(dim=-1)
    rstd = torch.rsqrt(ss / float(d_dim) + float(eps)).unsqueeze(-1)
    return (x_f * rstd * weight.float().unsqueeze(0)).to(x.dtype).reshape(orig_shape)


@torch.no_grad()
def measure_batch_drift_bound_v80(
    z_verify: Tensor, z_seq: Tensor, *, temperature: float = 1.0
) -> dict[str, float | bool]:
    """Diagnostic: measure ``||z_verify - z_seq||_inf``, sharp TV bound ``tanh(delta/(2T))``, & greedy margin."""
    if tuple(z_verify.shape) != tuple(z_seq.shape) or z_verify.numel() == 0:
        raise ValueError(f"z_verify/z_seq shape mismatch or empty: {tuple(z_verify.shape)} vs {tuple(z_seq.shape)}")
    t_val = float(temperature)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"temperature must be finite > 0, got {temperature!r}")
    zv, zs = z_verify.to(torch.float64), z_seq.to(torch.float64)
    delta_inf = float((zv - zs).abs().max().item())
    p_v = torch.softmax((zv - zv.amax(dim=-1, keepdim=True)) / t_val, dim=-1)
    p_s = torch.softmax((zs - zs.amax(dim=-1, keepdim=True)) / t_val, dim=-1)
    obs_tv = float((0.5 * (p_v - p_s).abs().sum(dim=-1)).max().item())
    # Overflow-safe delta / (2*T) avoiding 2*T overflow at T ~ 1e308 (P2-2).
    if math.isnan(delta_inf):
        tv_bound = float("nan")
    else:
        ratio = delta_inf / t_val
        tv_bound = math.tanh(0.5 * ratio) if not math.isinf(ratio) else 1.0
    top2 = torch.topk(zs, k=min(2, int(zs.size(-1))), dim=-1).values
    min_margin = float((top2[..., 0] - top2[..., 1]).min().item()) if int(zs.size(-1)) >= 2 else float("inf")
    greedy_match = bool(torch.equal(zv.argmax(dim=-1), zs.argmax(dim=-1)))
    return {
        "delta_inf": delta_inf,
        "observed_max_tv": obs_tv,
        "tanh_tv_bound": tv_bound,
        "bound_holds": bool(obs_tv <= tv_bound + 1.0e-12),
        "min_greedy_margin": min_margin,
        "margin_certifies_no_flip": bool(min_margin > 2.0 * delta_inf),
        "greedy_match": greedy_match,
    }
