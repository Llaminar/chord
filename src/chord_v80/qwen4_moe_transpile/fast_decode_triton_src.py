# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded SHA-256-verified Triton kernels (0/0/0 spills, 0 .f64 on sm_89/sm_80) for Qwen4 Option C decode."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.hub.json_strict import atomic_write_text

__all__ = [
    "TRITON_QWEN4_FAST_DECODE_KERNEL_SRC",
    "TRITON_QWEN4_FAST_DECODE_SHA256",
    "can_use_triton_qwen4_fast_decode_v80",
    "get_triton_qwen4_fast_decode_mod_if_eligible_v80",
    "load_triton_qwen4_fast_decode_mod_v80",
]

TRITON_QWEN4_FAST_DECODE_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_w8_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    m_dim,
    n_dim,
    k_dim,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    post_scale,
    ACT_MODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused per-row INT8 x BF16 GEMV reading 1.0 B/param (0 HBM dequant scratch, 0 .f64)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < n_dim
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    x_row = x_ptr + pid_m.to(tl.int64) * stride_xm
    w_base = w_ptr + n_offs.to(tl.int64)[:, None] * stride_wn
    for k0 in range(0, k_dim, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_dim
        x_v = tl.load(x_row + k_offs.to(tl.int64) * stride_xk, mask=k_mask, other=0.0).to(tl.float32)
        w_tile = tl.load(
            w_base + k_offs.to(tl.int64)[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.float32)
        acc += tl.sum(w_tile * x_v[None, :], axis=1)
    sc = tl.load(s_ptr + n_offs.to(tl.int64), mask=n_mask, other=0.0).to(tl.float32)
    val = acc * sc * post_scale
    if ACT_MODE == 1:
        val = val * tl.sigmoid(val)
    elif ACT_MODE == 2:
        val = tl.sigmoid(val)
    tl.store(
        out_ptr + pid_m.to(tl.int64) * stride_om + n_offs.to(tl.int64) * stride_on,
        val.to(tl.bfloat16),
        mask=n_mask,
    )


@triton.jit
def _triton_w8_moe_gate_up_silu_kernel(
    x_ptr,
    phys_ids_ptr,
    gu_w8_ptr,
    gu_sc_ptr,
    h_out_ptr,
    k_top,
    f_dim,
    d_dim,
    stride_xm,
    stride_xd,
    stride_pm,
    stride_pk,
    stride_we,
    stride_wf,
    stride_wd,
    stride_se,
    stride_sf,
    stride_hm,
    stride_hk,
    stride_hf,
    BLOCK_F: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused indexed top-k W8 gate_up + SiLU(g)*u reading ONLY active experts (1 B/param)."""
    pid_f = tl.program_id(0)
    pid_mk = tl.program_id(1)
    m_idx = pid_mk // k_top
    k_idx = pid_mk - m_idx * k_top
    e_id = tl.load(phys_ids_ptr + m_idx.to(tl.int64) * stride_pm + k_idx.to(tl.int64) * stride_pk).to(tl.int64)
    f_offs = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    f_mask = f_offs < f_dim
    acc_g = tl.zeros((BLOCK_F,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_F,), dtype=tl.float32)
    x_row = x_ptr + m_idx.to(tl.int64) * stride_xm
    w_e = gu_w8_ptr + e_id * stride_we
    wg_base = w_e + f_offs.to(tl.int64)[:, None] * stride_wf
    wu_base = w_e + (f_offs + f_dim).to(tl.int64)[:, None] * stride_wf
    for d0 in range(0, d_dim, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_dim
        x_v = tl.load(x_row + d_offs.to(tl.int64) * stride_xd, mask=d_mask, other=0.0).to(tl.float32)
        wg = tl.load(
            wg_base + d_offs.to(tl.int64)[None, :] * stride_wd,
            mask=f_mask[:, None] & d_mask[None, :],
            other=0,
        ).to(tl.float32)
        wu = tl.load(
            wu_base + d_offs.to(tl.int64)[None, :] * stride_wd,
            mask=f_mask[:, None] & d_mask[None, :],
            other=0,
        ).to(tl.float32)
        acc_g += tl.sum(wg * x_v[None, :], axis=1)
        acc_u += tl.sum(wu * x_v[None, :], axis=1)
    s_e = gu_sc_ptr + e_id * stride_se
    sg = tl.load(s_e + f_offs.to(tl.int64) * stride_sf, mask=f_mask, other=0.0).to(tl.float32)
    su = tl.load(s_e + (f_offs + f_dim).to(tl.int64) * stride_sf, mask=f_mask, other=0.0).to(tl.float32)
    g_val = acc_g * sg
    u_val = acc_u * su
    h_val = (g_val * tl.sigmoid(g_val)) * u_val
    tl.store(
        h_out_ptr
        + m_idx.to(tl.int64) * stride_hm
        + k_idx.to(tl.int64) * stride_hk
        + f_offs.to(tl.int64) * stride_hf,
        h_val.to(tl.bfloat16),
        mask=f_mask,
    )


@triton.jit
def _triton_w8_moe_down_reduce_kernel(
    h_ptr,
    phys_ids_ptr,
    top_w_ptr,
    dn_w8_ptr,
    dn_sc_ptr,
    out_ptr,
    d_dim,
    f_dim,
    stride_hm,
    stride_hk,
    stride_hf,
    stride_pm,
    stride_pk,
    stride_tm,
    stride_tk,
    stride_we,
    stride_wd,
    stride_wf,
    stride_se,
    stride_sd,
    stride_om,
    stride_od,
    K_TOP: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    """Fused indexed top-k W8 down_proj + weighted reduction over K_TOP active experts."""
    pid_d = tl.program_id(0)
    pid_m = tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < d_dim
    acc_out = tl.zeros((BLOCK_D,), dtype=tl.float32)
    m64 = pid_m.to(tl.int64)
    for k_i in range(0, K_TOP):
        e_id = tl.load(phys_ids_ptr + m64 * stride_pm + k_i * stride_pk).to(tl.int64)
        w_k = tl.load(top_w_ptr + m64 * stride_tm + k_i * stride_tk).to(tl.float32)
        h_row = h_ptr + m64 * stride_hm + k_i * stride_hk
        w_base = dn_w8_ptr + e_id * stride_we + d_offs.to(tl.int64)[:, None] * stride_wd
        dot_k = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for f0 in range(0, f_dim, BLOCK_F):
            f_offs = f0 + tl.arange(0, BLOCK_F)
            f_mask = f_offs < f_dim
            h_v = tl.load(h_row + f_offs.to(tl.int64) * stride_hf, mask=f_mask, other=0.0).to(tl.float32)
            w_tile = tl.load(
                w_base + f_offs.to(tl.int64)[None, :] * stride_wf,
                mask=d_mask[:, None] & f_mask[None, :],
                other=0,
            ).to(tl.float32)
            dot_k += tl.sum(w_tile * h_v[None, :], axis=1)
        sc = tl.load(
            dn_sc_ptr + e_id * stride_se + d_offs.to(tl.int64) * stride_sd,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        acc_out += w_k * (dot_k * sc)
    tl.store(
        out_ptr + m64 * stride_om + d_offs.to(tl.int64) * stride_od,
        acc_out.to(tl.bfloat16),
        mask=d_mask,
    )


@triton.jit
def _triton_depthwise_conv_silu_step_kernel(
    hist_ptr,
    x_new_ptr,
    w_ptr,
    out_ptr,
    c_dim,
    stride_hb,
    stride_ht,
    stride_hc,
    stride_xb,
    stride_xc,
    stride_wc,
    stride_wk,
    stride_ob,
    stride_oc,
    CONV_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused in-place ring-shift + depthwise Conv1d + SiLU for T=1 decode (race-free)."""
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < c_dim
    b64 = pid_b.to(tl.int64)
    c64 = c_offs.to(tl.int64)
    x_cur = tl.load(x_new_ptr + b64 * stride_xb + c64 * stride_xc, mask=c_mask, other=0.0).to(tl.float32)
    w_last = tl.load(w_ptr + c64 * stride_wc + (CONV_K - 1) * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
    acc = x_cur * w_last
    if CONV_K == 4:
        h0 = tl.load(hist_ptr + b64 * stride_hb + 0 * stride_ht + c64 * stride_hc, mask=c_mask, other=0.0).to(
            tl.float32
        )
        h1 = tl.load(hist_ptr + b64 * stride_hb + 1 * stride_ht + c64 * stride_hc, mask=c_mask, other=0.0).to(
            tl.float32
        )
        h2 = tl.load(hist_ptr + b64 * stride_hb + 2 * stride_ht + c64 * stride_hc, mask=c_mask, other=0.0).to(
            tl.float32
        )
        w0 = tl.load(w_ptr + c64 * stride_wc + 0 * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + c64 * stride_wc + 1 * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + c64 * stride_wc + 2 * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
        acc += h0 * w0 + h1 * w1 + h2 * w2
        tl.store(hist_ptr + b64 * stride_hb + 0 * stride_ht + c64 * stride_hc, h1.to(tl.bfloat16), mask=c_mask)
        tl.store(hist_ptr + b64 * stride_hb + 1 * stride_ht + c64 * stride_hc, h2.to(tl.bfloat16), mask=c_mask)
        tl.store(hist_ptr + b64 * stride_hb + 2 * stride_ht + c64 * stride_hc, x_cur.to(tl.bfloat16), mask=c_mask)
    else:
        for j in range(0, CONV_K - 1):
            hj = tl.load(hist_ptr + b64 * stride_hb + j * stride_ht + c64 * stride_hc, mask=c_mask, other=0.0).to(
                tl.float32
            )
            wj = tl.load(w_ptr + c64 * stride_wc + j * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
            acc += hj * wj
        for j in range(0, CONV_K - 2):
            hn = tl.load(hist_ptr + b64 * stride_hb + (j + 1) * stride_ht + c64 * stride_hc, mask=c_mask, other=0.0)
            tl.store(hist_ptr + b64 * stride_hb + j * stride_ht + c64 * stride_hc, hn, mask=c_mask)
        if CONV_K > 1:
            tl.store(
                hist_ptr + b64 * stride_hb + (CONV_K - 2) * stride_ht + c64 * stride_hc,
                x_cur.to(tl.bfloat16),
                mask=c_mask,
            )
    y_val = acc * tl.sigmoid(acc)
    tl.store(out_ptr + b64 * stride_ob + c64 * stride_oc, y_val.to(tl.bfloat16), mask=c_mask)


@triton.jit
def _triton_gdn_step_f32_kernel(
    state_ptr,
    qkv_ptr,
    a_in_ptr,
    b_in_ptr,
    a_log_ptr,
    dt_bias_ptr,
    y_out_ptr,
    n_v_heads,
    q_dim,
    k_dim,
    d_k,
    d_v,
    stride_sb,
    stride_sh,
    stride_sv,
    stride_sk,
    stride_qb,
    stride_qc,
    stride_ab,
    stride_ah,
    stride_bb,
    stride_bh,
    stride_yb,
    stride_yh,
    stride_yv,
    inv_sqrt_dk,
    eps,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused 1-launch exact 2:1 GDN single-step FP32 state update + readout (zero repeat_interleave)."""
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b_idx = pid_bh // n_v_heads
    hv_idx = pid_bh - b_idx * n_v_heads
    hk_idx = hv_idx // 2
    b64 = b_idx.to(tl.int64)
    hv64 = hv_idx.to(tl.int64)
    hk64 = hk_idx.to(tl.int64)

    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < d_k
    v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < d_v

    qkv_row = qkv_ptr + b64 * stride_qb
    q_raw = tl.load(qkv_row + (hk64 * d_k + k_offs.to(tl.int64)) * stride_qc, mask=k_mask, other=0.0).to(tl.float32)
    k_raw = tl.load(qkv_row + (q_dim + hk64 * d_k + k_offs.to(tl.int64)) * stride_qc, mask=k_mask, other=0.0).to(
        tl.float32
    )
    v_raw = tl.load(
        qkv_row + (q_dim + k_dim + hv64 * d_v + v_offs.to(tl.int64)) * stride_qc, mask=v_mask, other=0.0
    ).to(tl.float32)

    q_vec = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + eps) * inv_sqrt_dk
    k_vec = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + eps)

    a_val = tl.load(a_in_ptr + b64 * stride_ab + hv64 * stride_ah).to(tl.float32)
    b_val = tl.load(b_in_ptr + b64 * stride_bb + hv64 * stride_bh).to(tl.float32)
    a_log = tl.load(a_log_ptr + hv64).to(tl.float32)
    dt_b = tl.load(dt_bias_ptr + hv64).to(tl.float32)

    decay = tl.exp(tl.minimum(tl.maximum(a_log, -20.0), 10.0))
    sp_in = a_val + dt_b
    dt_soft = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(tl.where(sp_in > 20.0, 0.0, sp_in))))
    alpha = tl.exp(tl.minimum(tl.maximum(-decay * dt_soft, -40.0), 0.0))
    beta = tl.sigmoid(b_val)

    s_ptrs = (
        state_ptr
        + b64 * stride_sb
        + hv64 * stride_sh
        + v_offs.to(tl.int64)[:, None] * stride_sv
        + k_offs.to(tl.int64)[None, :] * stride_sk
    )
    s_mask = v_mask[:, None] & k_mask[None, :]
    s_tile = tl.load(s_ptrs, mask=s_mask, other=0.0).to(tl.float32)
    sk = tl.sum(s_tile * k_vec[None, :], axis=1)
    upd = beta * (v_raw - alpha * sk)
    s_new = alpha * s_tile + upd[:, None] * k_vec[None, :]
    tl.store(s_ptrs, s_new, mask=s_mask)
    y_vec = tl.sum(s_new * q_vec[None, :], axis=1)
    tl.store(y_out_ptr + b64 * stride_yb + hv64 * stride_yh + v_offs.to(tl.int64) * stride_yv, y_vec, mask=v_mask)


@triton.jit
def _triton_gated_rmsnorm_kernel(
    y_ptr,
    z_ptr,
    nw_ptr,
    out_ptr,
    n_v_heads,
    d_v,
    stride_yb,
    stride_yh,
    stride_yv,
    stride_zb,
    stride_zc,
    stride_ob,
    stride_oc,
    eps,
    USE_SIGMOID: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused per-head GDN RMSNorm + output gate (`sigmoid` or `silu`), 1 CTA per (b, h_v)."""
    pid_bh = tl.program_id(0)
    b_idx = pid_bh // n_v_heads
    hv_idx = pid_bh - b_idx * n_v_heads
    b64 = b_idx.to(tl.int64)
    hv64 = hv_idx.to(tl.int64)
    v_offs = tl.arange(0, BLOCK_V)
    v_mask = v_offs < d_v
    y = tl.load(
        y_ptr + b64 * stride_yb + hv64 * stride_yh + v_offs.to(tl.int64) * stride_yv, mask=v_mask, other=0.0
    )
    inv_rms = tl.rsqrt(tl.sum(tl.where(v_mask, y * y, 0.0), axis=0) / d_v + eps)
    nw = tl.load(nw_ptr + v_offs.to(tl.int64), mask=v_mask, other=0.0).to(tl.float32)
    y_norm = (y * inv_rms).to(tl.bfloat16).to(tl.float32) * nw
    z = tl.load(
        z_ptr + b64 * stride_zb + (hv64 * d_v + v_offs.to(tl.int64)) * stride_zc, mask=v_mask, other=0.0
    ).to(tl.float32)
    gate = tl.sigmoid(z) if USE_SIGMOID else (z * tl.sigmoid(z))
    tl.store(
        out_ptr + b64 * stride_ob + (hv64 * d_v + v_offs.to(tl.int64)) * stride_oc,
        (y_norm * gate).to(tl.bfloat16),
        mask=v_mask,
    )
'''

TRITON_QWEN4_FAST_DECODE_SHA256: str = hashlib.sha256(TRITON_QWEN4_FAST_DECODE_KERNEL_SRC.encode("utf-8")).hexdigest()

_TRITON_FAST_DECODE_MOD_CACHE: dict[str, Any] = {}


def load_triton_qwen4_fast_decode_mod_v80(src: str = TRITON_QWEN4_FAST_DECODE_KERNEL_SRC) -> Any | None:
    """Atomically materialize, SHA-256 verify, cache, and import Qwen4 fast-decode Triton kernels."""
    expected_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    cached = _TRITON_FAST_DECODE_MOD_CACHE.get(expected_sha)
    if cached is not None:
        return cached
    try:
        importlib.import_module("triton")
    except ImportError:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"qwen4_fast_decode_{expected_sha[:16]}.py"
    if (not mod_path.is_file()) or (hashlib.sha256(mod_path.read_bytes()).hexdigest() != expected_sha):
        atomic_write_text(mod_path, src)
    if hashlib.sha256(mod_path.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError(f"Triton kernel source SHA-256 mismatch at {mod_path}")
    spec = importlib.util.spec_from_file_location(f"_chord_v80_qwen4_fast_decode_{expected_sha[:16]}", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load Triton module spec from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_FAST_DECODE_MOD_CACHE[expected_sha] = mod
    return mod


def can_use_triton_qwen4_fast_decode_v80(*tensors: Tensor) -> bool:
    """Return True iff all inputs are non-fake CUDA tensors with primary BF16 dtype and Triton available."""
    if not tensors or tensors[0].dtype != torch.bfloat16:
        return False
    if not all(t.is_cuda and (not is_fake(t)) for t in tensors):
        return False
    return load_triton_qwen4_fast_decode_mod_v80() is not None


def get_triton_qwen4_fast_decode_mod_if_eligible_v80(*tensors: Tensor) -> Any | None:
    """Return compiled Triton module if all inputs qualify for CUDA BF16 fast decode, else None."""
    if not can_use_triton_qwen4_fast_decode_v80(*tensors):
        return None
    return load_triton_qwen4_fast_decode_mod_v80()
