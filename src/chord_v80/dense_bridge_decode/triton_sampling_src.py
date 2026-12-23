# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Embedded ``sm_89``/``sm_80`` pure-FP32 multi-CTA Triton sampling & verify kernels (0 .f64, 0/0/0 spills).

Uses deterministic pure-FP32 ``exp((x - max_x) / T)`` quantized to associative Q30 ``int64`` masses
(``2^-30`` resolution, strictly finer than FP32 ``2^-23``) with exact ``int64`` multi-CTA reductions
and Philox-4x32-10 RNG. Zero ``.f64`` instructions, zero Kulisch limbs, exact batch invariance.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.triton_sampling_pivot_src import TRITON_SAMPLING_PIVOT_KERNEL_SRC
from chord_v80.dense_bridge_decode.triton_sampling_verify_src import TRITON_SPEC_VERIFY_KERNEL_SRC
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = ["TRITON_SAMPLING_KERNEL_SRC", "can_use_triton_sampling_v80"]

_TRITON_SAMPLING_MOD_CACHE: dict[tuple[str, bool], Any] = {}

_SAMPLING_CORE_SRC: str = '''
import triton
import triton.language as tl

@triton.jit
def _is_fin_f32(x):
    return (x == x) & (tl.abs(x) != float("inf"))

@triton.jit
def _is_bad_logit_f32(x):
    return (x != x) | (x == float("inf"))

@triton.jit
def _safe_scaled_diff_f32(ok, x_f32, mx_f32, t_f32):
    """Overflow/warning-free pure-FP32 ``(x - mx) / t`` clamped to ``[-88.0, 0.0]`` (0 .f64)."""
    zero = tl.full((), 0.0, dtype=tl.float32)
    lo_c = tl.full((), -88.0, dtype=tl.float32)
    x_s = tl.where(ok, x_f32, mx_f32)
    d = x_s - mx_f32
    fin_d = _is_fin_f32(d)
    d_fb = tl.where(t_f32 >= 1.0, (x_s / t_f32) - (mx_f32 / t_f32), lo_c)
    q = tl.where(fin_d, tl.where(fin_d, d, zero) / t_f32, d_fb)
    return tl.where(ok, tl.maximum(tl.minimum(q, zero), lo_c), zero)

@triton.jit
def _safe_exp_scaled_f32(ok, x_f32, mx_f32, t_f32):
    return tl.where(ok, tl.exp(_safe_scaled_diff_f32(ok, x_f32, mx_f32, t_f32)), tl.full((), 0.0, dtype=tl.float32))

@triton.jit
def _w_to_q30_i64(w_f32):
    """Quantize weight ``w in [0, 1]`` to exact associative Q30 ``int64`` in ``[0, 2^30]``."""
    zero = tl.full((), 0.0, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    wc = tl.maximum(tl.minimum(w_f32, one), zero)
    return tl.floor(wc * tl.full((), 1073741824.0, dtype=tl.float32) + tl.full((), 0.5, dtype=tl.float32)).to(tl.int64)

@triton.jit
def _mul_q24_floor_i64(z_q, u_q):
    """Overflow-free exact ``floor(z_q * u_q / 2^24)`` for ``0 <= z_q < 2^60, 0 <= u_q < 2^24``."""
    m24 = tl.full((), 16777215, dtype=tl.int64)
    return (z_q >> 24) * u_q + (((z_q & m24) * u_q) >> 24)

@triton.jit
def _mul_q24_ceil_i64(z_q, p_q):
    """Overflow-free exact ``ceil(z_q * p_q / 2^24)`` for ``0 <= z_q < 2^60, 1 <= p_q <= 2^24``."""
    m24 = tl.full((), 16777215, dtype=tl.int64)
    return (z_q >> 24) * p_q + (((z_q & m24) * p_q + m24) >> 24)

@triton.jit
def _f32_to_ord64(x):
    zero = tl.full((), 0.0, dtype=tl.float32)
    u = tl.where(x == zero, zero, x).to(tl.float32).to(tl.int32, bitcast=True).to(tl.int64) & 4294967295
    return tl.where((u & 2147483648) != 0, 4294967295 - u, u | 2147483648)

@triton.jit
def _ord64_to_f32(o):
    u = tl.where(o >= 2147483648, o & 2147483647, 4294967295 - o)
    return tl.where(u >= 2147483648, u - 4294967296, u).to(tl.int32).to(tl.float32, bitcast=True)

@triton.jit
def _philox_mulhilo_i64(a, m_hi: tl.constexpr, m_lo: tl.constexpr):
    a_lo, a_hi = a & 65535, (a >> 16) & 65535
    p0, p1, p2 = a_lo * m_lo, a_lo * m_hi + a_hi * m_lo, a_hi * m_hi
    mid = (p0 >> 16) + (p1 & 65535)
    return (p2 + (p1 >> 16) + (mid >> 16)) & 4294967295, ((mid & 65535) << 16) | (p0 & 65535)

@triton.jit
def _philox4x32_10_o0(seed_lo, seed_hi, c0_in, c1_in, c2_in, c3_in):
    c0, c1, c2, c3 = c0_in & 4294967295, c1_in & 4294967295, c2_in & 4294967295, c3_in & 4294967295
    k0, k1 = seed_lo & 4294967295, seed_hi & 4294967295
    for _ in tl.static_range(10):
        hi0, lo0 = _philox_mulhilo_i64(c0, 53841, 8019)
        hi1, lo1 = _philox_mulhilo_i64(c2, 52638, 36183)
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0) & 4294967295, lo1, (hi0 ^ c3 ^ k1) & 4294967295, lo0
        k0, k1 = (k0 + 2654435769) & 4294967295, (k1 + 3144134277) & 4294967295
    return c0

@triton.jit
def _philox4x32_10_u24_q(seed_lo, seed_hi, c0_in, c1_in, c2_in, c3_in):
    return _philox4x32_10_o0(seed_lo, seed_hi, c0_in, c1_in, c2_in, c3_in) >> 8

@triton.jit
def _philox4x32_10_u01_f32(seed_lo, seed_hi, c0_in, c1_in, c2_in, c3_in, OPEN_UNIT: tl.constexpr):
    o0 = _philox4x32_10_o0(seed_lo, seed_hi, c0_in, c1_in, c2_in, c3_in)
    if OPEN_UNIT:
        half = tl.full((), 0.5, dtype=tl.float32)
        inv23 = tl.full((), 1.1920928955078125e-07, dtype=tl.float32)
        return ((o0 >> 9).to(tl.float32) + half) * inv23
    inv24 = tl.full((), 5.960464477539063e-08, dtype=tl.float32)
    return (o0 >> 8).to(tl.float32) * inv24

@triton.jit
def _triton_sample_stats_split_kernel(
    LOGITS_ptr, S_MAX_ptr, S_ARG_ptr, S_NFIN_ptr, S_HFIN_ptr, S_HBAD_ptr, S_MINO_ptr, S_MAXO_ptr,
    V, N_SPLITS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Multi-CTA split-V row stats (max, argmax, finite count, min/max ordinal, non-finite flag)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b, pid_s = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    v64 = z64 + V
    chunk = (v64 + (N_SPLITS - 1)) // N_SPLITS
    s_beg = pid_s * chunk
    s_end = tl.minimum(s_beg + chunk, v64)
    row_base = pid_b * v64
    v_ar = tl.arange(0, BLOCK_V).to(tl.int64)
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    zero = tl.full((), 0.0, dtype=tl.float32)
    big_v = v64 + 1

    has_bad, has_fin = False, False
    best_v, best_i = ninf, z64
    min_ord, max_ord, n_fin = tl.full((), 4294967295, dtype=tl.int64), z64, z64

    v0 = s_beg
    while v0 < s_end:
        offs = v0 + v_ar
        m_v = offs < s_end
        x = tl.load(LOGITS_ptr + row_base + offs, mask=m_v, other=ninf).to(tl.float32)
        has_bad = has_bad | (tl.sum(tl.where(m_v & _is_bad_logit_f32(x), 1, 0), axis=0) > 0)
        fin_m = m_v & _is_fin_f32(x)
        c_cnt = tl.sum(tl.where(fin_m, 1, 0), axis=0).to(tl.int64)
        n_fin = n_fin + c_cnt
        if c_cnt > 0:
            x_s = tl.where(fin_m, x, ninf)
            c_max = tl.max(x_s, axis=0)
            c_idx = tl.min(tl.where(fin_m & (x_s == c_max), offs, big_v), axis=0)
            take = tl.where(has_fin, (c_max > best_v) | ((c_max == best_v) & (c_idx < best_i)), True)
            best_v = tl.where(take, c_max, best_v)
            best_i = tl.where(take, c_idx, best_i)
            ox = _f32_to_ord64(tl.where(fin_m, x, zero))
            min_ord = tl.minimum(min_ord, tl.min(tl.where(fin_m, ox, 4294967295), axis=0))
            max_ord = tl.maximum(max_ord, tl.max(tl.where(fin_m, ox, z64), axis=0))
            has_fin = True
        v0 += BLOCK_V

    out_o = pid_b * N_SPLITS + pid_s
    tl.store(S_MAX_ptr + out_o, best_v)
    tl.store(S_ARG_ptr + out_o, best_i)
    tl.store(S_NFIN_ptr + out_o, n_fin)
    tl.store(S_HFIN_ptr + out_o, tl.where(has_fin, 1, 0).to(tl.int8))
    tl.store(S_HBAD_ptr + out_o, tl.where(has_bad, 1, 0).to(tl.int8))
    tl.store(S_MINO_ptr + out_o, min_ord)
    tl.store(S_MAXO_ptr + out_o, max_ord)

@triton.jit
def _triton_sample_stats_reduce_kernel(
    S_MAX_ptr, S_ARG_ptr, S_NFIN_ptr, S_HFIN_ptr, S_HBAD_ptr, S_MINO_ptr, S_MAXO_ptr,
    R_MAX_ptr, R_ARG_ptr, R_NFIN_ptr, R_HFIN_ptr, R_HBAD_ptr, R_MINO_ptr, R_MAXO_ptr,
    OUT_TOK_ptr, HAS_NONFIN_ptr, V,
    N_SPLITS: tl.constexpr, WRITE_GREEDY: tl.constexpr,
):
    """Single-warp canonical reduce of N_SPLITS partial stats (optionally writes greedy output)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b = tl.program_id(0).to(tl.int64)
    s_ar = tl.arange(0, N_SPLITS).to(tl.int64)
    base = pid_b * N_SPLITS
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    big_v = z64 + V + 1

    s_max = tl.load(S_MAX_ptr + base + s_ar).to(tl.float32)
    s_arg = tl.load(S_ARG_ptr + base + s_ar).to(tl.int64)
    s_nfin = tl.load(S_NFIN_ptr + base + s_ar).to(tl.int64)
    s_hfin = tl.load(S_HFIN_ptr + base + s_ar) != 0
    s_hbad = tl.load(S_HBAD_ptr + base + s_ar) != 0
    s_mino = tl.load(S_MINO_ptr + base + s_ar).to(tl.int64)
    s_maxo = tl.load(S_MAXO_ptr + base + s_ar).to(tl.int64)

    has_fin = tl.sum(tl.where(s_hfin, 1, 0), axis=0) > 0
    has_bad = tl.sum(tl.where(s_hbad, 1, 0), axis=0) > 0
    n_fin = tl.sum(s_nfin, axis=0)
    mx = tl.max(tl.where(s_hfin, s_max, ninf), axis=0)
    arg = tl.min(tl.where(s_hfin & (s_max == mx), s_arg, big_v), axis=0)
    mino = tl.min(tl.where(s_hfin, s_mino, tl.full((), 4294967295, dtype=tl.int64)), axis=0)
    maxo = tl.max(tl.where(s_hfin, s_maxo, z64), axis=0)

    tl.store(R_MAX_ptr + pid_b, tl.where(has_fin, mx, tl.full((), 0.0, dtype=tl.float32)))
    tl.store(R_ARG_ptr + pid_b, tl.where(has_fin, arg, z64))
    tl.store(R_NFIN_ptr + pid_b, n_fin)
    tl.store(R_HFIN_ptr + pid_b, tl.where(has_fin, 1, 0).to(tl.int8))
    no_fin = tl.where(has_fin, False, True)
    tl.store(R_HBAD_ptr + pid_b, tl.where(has_bad | no_fin, 1, 0).to(tl.int8))
    tl.store(R_MINO_ptr + pid_b, tl.where(has_fin, mino, z64))
    tl.store(R_MAXO_ptr + pid_b, tl.where(has_fin, maxo, z64))
    if WRITE_GREEDY:
        tl.store(OUT_TOK_ptr + pid_b, tl.where(has_fin, arg, z64))
        tl.store(HAS_NONFIN_ptr + pid_b, tl.where(has_bad | no_fin, 1, 0).to(tl.int8))

@triton.jit
def _triton_sample_gumbel_split_kernel(
    LOGITS_ptr, STEP_IDX_ptr, R_MAX_ptr, R_HFIN_ptr, S_BEST_ptr, S_ARG_ptr, S_HFIN_ptr,
    seed_lo, seed_hi, temp_f32, V, N_SPLITS: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """Multi-CTA pure-FP32 Gumbel-Max split pass (0 .f64)."""
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b, pid_s = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    v64 = z64 + V
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    out_o = pid_b * N_SPLITS + pid_s
    if tl.load(R_HFIN_ptr + pid_b) == 0:
        tl.store(S_BEST_ptr + out_o, ninf)
        tl.store(S_ARG_ptr + out_o, z64)
        tl.store(S_HFIN_ptr + out_o, tl.full((), 0, dtype=tl.int8))
        return
    max_x = tl.load(R_MAX_ptr + pid_b).to(tl.float32)
    step_v = tl.load(STEP_IDX_ptr + pid_b).to(tl.int64)
    c0, c1, c2 = step_v & 4294967295, (step_v >> 32) & 4294967295, pid_b & 4294967295
    sl64, sh64 = z64 + seed_lo, z64 + seed_hi
    chunk = (v64 + (N_SPLITS - 1)) // N_SPLITS
    s_beg = pid_s * chunk
    s_end = tl.minimum(s_beg + chunk, v64)
    row_base = pid_b * v64
    v_ar = tl.arange(0, BLOCK_V).to(tl.int64)
    big_v = v64 + 1
    best_s, best_i, has_best = ninf, z64, False
    t_f = tl.full((), 0.0, dtype=tl.float32) + temp_f32

    v0 = s_beg
    while v0 < s_end:
        offs = v0 + v_ar
        m_v = offs < s_end
        x = tl.load(LOGITS_ptr + row_base + offs, mask=m_v, other=ninf).to(tl.float32)
        fin_m = m_v & _is_fin_f32(x)
        c_has = tl.sum(tl.where(fin_m, 1, 0), axis=0) > 0
        if c_has:
            u_v = _philox4x32_10_u01_f32(sl64, sh64, c0, c1, c2, offs & 1073741823, True)
            g_v = -tl.log(-tl.log(u_v))
            s_v = tl.where(fin_m, _safe_scaled_diff_f32(fin_m, x, max_x, t_f) + g_v, ninf)
            c_max = tl.max(s_v, axis=0)
            c_idx = tl.min(tl.where(fin_m & (s_v == c_max), offs, big_v), axis=0)
            take = tl.where(has_best, (c_max > best_s) | ((c_max == best_s) & (c_idx < best_i)), True)
            best_s = tl.where(take, c_max, best_s)
            best_i = tl.where(take, c_idx, best_i)
            has_best = True
        v0 += BLOCK_V

    tl.store(S_BEST_ptr + out_o, best_s)
    tl.store(S_ARG_ptr + out_o, best_i)
    tl.store(S_HFIN_ptr + out_o, tl.where(has_best, 1, 0).to(tl.int8))

@triton.jit
def _triton_sample_gumbel_reduce_kernel(
    S_BEST_ptr, S_ARG_ptr, S_HFIN_ptr, R_HFIN_ptr, R_HBAD_ptr, OUT_TOK_ptr, HAS_NONFIN_ptr,
    V, N_SPLITS: tl.constexpr,
):
    z64 = tl.full((), 0, dtype=tl.int64)
    pid_b = tl.program_id(0).to(tl.int64)
    s_ar = tl.arange(0, N_SPLITS).to(tl.int64)
    base = pid_b * N_SPLITS
    ninf = tl.full((), -float("inf"), dtype=tl.float32)
    big_v = z64 + V + 1
    has_fin = tl.load(R_HFIN_ptr + pid_b) != 0
    has_nf = tl.load(R_HBAD_ptr + pid_b)
    s_best = tl.load(S_BEST_ptr + base + s_ar).to(tl.float32)
    s_arg = tl.load(S_ARG_ptr + base + s_ar).to(tl.int64)
    s_hf = tl.load(S_HFIN_ptr + base + s_ar) != 0
    mx = tl.max(tl.where(s_hf, s_best, ninf), axis=0)
    arg = tl.min(tl.where(s_hf & (s_best == mx), s_arg, big_v), axis=0)
    tl.store(OUT_TOK_ptr + pid_b, tl.where(has_fin, arg, z64))
    tl.store(HAS_NONFIN_ptr + pid_b, has_nf)
'''

TRITON_SAMPLING_KERNEL_SRC: str = _SAMPLING_CORE_SRC + TRITON_SAMPLING_PIVOT_KERNEL_SRC + TRITON_SPEC_VERIFY_KERNEL_SRC


def can_use_triton_sampling_v80(logits: Tensor) -> bool:
    """Return True iff the resident pure-FP32 Triton sampling kernels are admissible for ``logits``."""
    if _is_fake_mode_active() or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    if not ((logits.is_cuda and logits.device.type == "cuda" and torch.cuda.is_available()) or interpret):
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:
        return False
    return True


def _load_triton_sampling_module_v80() -> Any | None:
    """Materialize content-hashed ``TRITON_SAMPLING_KERNEL_SRC`` on disk with fail-closed mode guard."""
    interpret = os.environ.get("TRITON_INTERPRET", "0") == "1"
    try:
        import triton
    except Exception:
        return None
    tl_sum = getattr(getattr(getattr(triton, "language", None), "standard", None), "sum", None)
    if tl_sum is not None and (type(tl_sum).__name__ == "InterpretedFunction") != interpret:
        return None
    if (rt_knobs := getattr(getattr(triton, "knobs", None), "runtime", None)) is not None:
        rt_knobs.interpret = interpret
    key = hashlib.sha256(TRITON_SAMPLING_KERNEL_SRC.encode("utf-8")).hexdigest()[:24]
    if (cached := _TRITON_SAMPLING_MOD_CACHE.get((key, interpret))) is not None:
        return cached
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"chord_v80_sampling_{key}.py"
    if not mod_path.exists():
        tmp = cache_dir / f".tmp_{os.getpid()}_{key}.py"
        tmp.write_text(TRITON_SAMPLING_KERNEL_SRC, encoding="utf-8")
        os.replace(tmp, mod_path)
    spec = importlib.util.spec_from_file_location(
        f"_chord_v80_triton_sampling_{key}_{'interp' if interpret else 'jit'}", str(mod_path)
    )
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_SAMPLING_MOD_CACHE[(key, interpret)] = mod
    return mod
