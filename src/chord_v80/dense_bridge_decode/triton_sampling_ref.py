# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-PyTorch FP32 + associative Q30 int64 sampling reference, validators & workspace cache."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "_SampleWsV80",
    "_apply_minp_topp_q30_v80",
    "_byte_bounds_v80",
    "_cdf_sample_q30_2d_v80",
    "_check_float_meta",
    "_check_int_meta",
    "_check_philox_counters_v80",
    "_check_real_num",
    "_check_strict_int",
    "_clear_sample_ws_cache_v80",
    "_exact_small_topk_ordered_v80",
    "_fmt_val_v80",
    "_get_sample_ws_v80",
    "_mul_q24_ceil_pt_v80",
    "_mul_q24_floor_pt_v80",
    "_mulhilo_i64_v80",
    "_normalize_step_idx_v80",
    "_resolve_neg",
    "_row_stats_and_probs_f32_v80",
    "_safe_exp_scaled_f32_pt_v80",
    "_safe_scaled_diff_f32_pt_v80",
    "_tensors_overlap_v80",
    "_validate_out_buffers_v80",
    "_w_to_q30_pt_v80",
    "_write_sampling_outputs_v80",
]

_MASK16: int = 0xFFFF
_MASK24: int = 0xFFFFFF
_MASK32: int = 0xFFFFFFFF
_DOM_LIMIT: int = 1 << 30
_Q30_SCALE: float = 1073741824.0
_Q30_INV: float = 1.0 / 1073741824.0
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


@dataclass(frozen=True)
class _SampleWsV80:
    s_max: Tensor
    s_arg: Tensor
    s_nfin: Tensor
    s_hfin: Tensor
    s_hbad: Tensor
    s_mino: Tensor
    s_maxo: Tensor
    r_max: Tensor
    r_arg: Tensor
    r_nfin: Tensor
    r_hfin: Tensor
    r_hbad: Tensor
    r_mino: Tensor
    r_maxo: Tensor
    prefix: Tensor
    gt_acc: Tensor
    tgt_q: Tensor
    tau_k: Tensor
    eq_k: Tensor
    tau_p: Tensor
    eq_p: Tensor
    bin_buf: Tensor


_WS_LOCK = threading.Lock()
_WS_CACHE: dict[tuple[str, int, int, int, int], _SampleWsV80] = {}


def _alloc_sample_ws(dev: torch.device, b_sz: int, n_splits: int) -> _SampleWsV80:
    bs = (b_sz, n_splits)
    return _SampleWsV80(
        s_max=torch.empty(bs, device=dev, dtype=torch.float32),
        s_arg=torch.empty(bs, device=dev, dtype=torch.int64),
        s_nfin=torch.empty(bs, device=dev, dtype=torch.int64),
        s_hfin=torch.empty(bs, device=dev, dtype=torch.int8),
        s_hbad=torch.empty(bs, device=dev, dtype=torch.int8),
        s_mino=torch.empty(bs, device=dev, dtype=torch.int64),
        s_maxo=torch.empty(bs, device=dev, dtype=torch.int64),
        r_max=torch.empty((b_sz,), device=dev, dtype=torch.float32),
        r_arg=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        r_nfin=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        r_hfin=torch.empty((b_sz,), device=dev, dtype=torch.int8),
        r_hbad=torch.empty((b_sz,), device=dev, dtype=torch.int8),
        r_mino=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        r_maxo=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        prefix=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        gt_acc=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        tgt_q=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        tau_k=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        eq_k=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        tau_p=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        eq_p=torch.empty((b_sz,), device=dev, dtype=torch.int64),
        bin_buf=torch.zeros((b_sz, 256), device=dev, dtype=torch.int64),
    )


def _clear_sample_ws_cache_v80() -> None:
    with _WS_LOCK:
        if _WS_CACHE and (not _is_fake_mode_active()) and torch.cuda.is_available():
            for dev_idx in sorted({k[1] for k in _WS_CACHE if k[0] == "cuda" and k[1] >= 0}):
                torch.cuda.synchronize(dev_idx)
        _WS_CACHE.clear()


def _get_sample_ws_v80(dev: torch.device, b_sz: int, n_splits: int) -> _SampleWsV80:
    is_cuda = dev.type == "cuda" and (not _is_fake_mode_active()) and torch.cuda.is_available()
    if is_cuda and torch.cuda.is_current_stream_capturing():
        return _alloc_sample_ws(dev, b_sz, n_splits)
    sid = int(getattr(torch.cuda.current_stream(device=dev), "cuda_stream", 0)) if is_cuda else int(
        threading.get_ident()
    )
    dev_idx = int(dev.index) if dev.index is not None else (int(torch.cuda.current_device()) if is_cuda else -1)
    key = (dev.type, dev_idx, sid, int(b_sz), int(n_splits))
    with _WS_LOCK:
        cached = _WS_CACHE.get(key)
        if cached is not None:
            return cached
        ws = _alloc_sample_ws(dev, b_sz, n_splits)
        _WS_CACHE[key] = ws
        return ws


def _fmt_val_v80(val: object) -> str:
    """Bounded non-materializing error representation (NEVER calls ``repr()`` on tensors or arbitrary containers!)."""
    if isinstance(val, Tensor):
        return f"Tensor(shape={tuple(val.shape)}, dtype={val.dtype}, device={val.device}, layout={val.layout})"
    if isinstance(val, (bool, float)) or val is None:
        return repr(val)
    if isinstance(val, int):
        return f"int(bit_length={val.bit_length()})" if val.bit_length() > 128 else repr(val)
    if isinstance(val, str):
        return repr(val[:64] + "..." if len(val) > 64 else val)
    return f"{type(val).__name__}(len={len(val)})" if isinstance(val, (list, tuple, dict, set)) else type(val).__name__


def _check_real_num(val: object, name: str) -> float:
    if isinstance(val, bool) or (not isinstance(val, (int, float))):
        raise ValueError(f"{name} must be a finite non-bool number, got {_fmt_val_v80(val)}")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float64, got {_fmt_val_v80(val)}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {_fmt_val_v80(val)}")
    return fv


def _check_strict_int(val: object, name: str, *, min_val: int | None = None, max_lt: int | None = None) -> int:
    if isinstance(val, bool) or (not isinstance(val, int)):
        raise ValueError(f"{name} must be a strict int, got {_fmt_val_v80(val)}")
    if (min_val is not None and val < min_val) or (max_lt is not None and val >= max_lt):
        raise ValueError(f"{name} out of supported range, got {_fmt_val_v80(val)}")
    return val


def _check_int_meta(t: object, name: str, dev: torch.device) -> Tensor:
    if not isinstance(t, Tensor):
        raise ValueError(f"{name} must be a strided integer Tensor, got {_fmt_val_v80(t)}")
    if t.layout != torch.strided:
        raise ValueError(f"{name} must have strided layout, got {t.layout}")
    if t.dtype not in _INT_DTYPES:
        raise ValueError(f"{name} must have strict integer dtype (not bool/float), got {t.dtype}")
    if t.device != dev:
        raise ValueError(f"{name} device {t.device} != expected {dev} (zero silent host/device transfers)")
    return t


def _check_float_meta(t: object, name: str, dev: torch.device | None = None) -> Tensor:
    if not isinstance(t, Tensor):
        raise ValueError(f"{name} must be a strided floating-point Tensor, got {_fmt_val_v80(t)}")
    if t.layout != torch.strided:
        raise ValueError(f"{name} must have strided layout, got {t.layout}")
    if not t.is_floating_point():
        raise ValueError(f"{name} must have floating-point dtype, got {t.dtype}")
    if dev is not None and t.device != dev:
        raise ValueError(f"{name} device {t.device} != expected {dev}")
    return t


def _resolve_neg(t: Tensor) -> Tensor:
    return t.resolve_neg() if t.is_neg() else t


def _check_philox_counters_v80(*named: tuple[str, object]) -> tuple[Tensor, ...]:
    """Validate Philox counter tensors, broadcast shapes & numel bounds before any allocation/copy."""
    out: list[Tensor] = []
    dev: torch.device | None = None
    for name, obj in named:
        if not isinstance(obj, Tensor):
            raise ValueError(f"{name} must be a strided integer Tensor, got {_fmt_val_v80(obj)}")
        if obj.layout != torch.strided:
            raise ValueError(f"{name} must have strided layout, got {obj.layout}")
        if obj.dtype not in _INT_DTYPES:
            raise ValueError(f"{name} must have strict integer dtype, got {obj.dtype}")
        if obj.is_neg() or obj.is_conj():
            raise ValueError(f"{name} must not be a negated or conjugated view")
        if dev is None:
            dev = obj.device
        elif obj.device != dev:
            raise ValueError(f"{name} device {obj.device} != expected {dev}")
        nz_prod = math.prod(int(s) for s in obj.shape if int(s) != 0)
        if nz_prod >= _DOM_LIMIT or any(int(s) >= _DOM_LIMIT for s in obj.shape):
            raise ValueError(f"{name} logical shape {tuple(obj.shape)} exceeds Philox limit 2^30")
        out.append(obj)
    try:
        bshape = torch.broadcast_shapes(*(t.shape for t in out))
    except RuntimeError as exc:
        raise ValueError(
            f"Philox counter shapes are not broadcast-compatible: {[tuple(t.shape) for t in out]}"
        ) from exc
    if math.prod(int(s) for s in bshape if int(s) != 0) >= _DOM_LIMIT:
        raise ValueError(f"Philox broadcasted shape {tuple(bshape)} exceeds limit 2^30")
    return tuple(out)


def _normalize_step_idx_v80(step_idx: Tensor | int | None, b_sz: int, dev: torch.device) -> Tensor:
    if step_idx is None:
        return torch.zeros((b_sz,), device=dev, dtype=torch.int64)
    if isinstance(step_idx, int) and not isinstance(step_idx, bool):
        if step_idx < -(1 << 63) or step_idx > (1 << 63) - 1:
            raise ValueError(f"step_idx int out of signed int64 range, got {_fmt_val_v80(step_idx)}")
        return torch.full((b_sz,), int(step_idx), device=dev, dtype=torch.int64)
    if not isinstance(step_idx, Tensor):
        raise ValueError(f"step_idx must be None, int, or integer Tensor, got {_fmt_val_v80(step_idx)}")
    _check_int_meta(step_idx, "step_idx", dev)
    if step_idx.ndim == 0:
        return _resolve_neg(step_idx).to(torch.int64).reshape(1).expand(b_sz).contiguous()
    if step_idx.ndim != 1 or int(step_idx.size(0)) != b_sz:
        raise ValueError(f"step_idx must be scalar or shape ({b_sz},), got {tuple(step_idx.shape)}")
    return _resolve_neg(step_idx).to(torch.int64).contiguous()


def _write_sampling_outputs_v80(
    tok: Tensor, nf: Tensor, out_tokens: Tensor | None, out_nonfin: Tensor | None
) -> tuple[Tensor, Tensor]:
    if out_tokens is not None and tok is not out_tokens:
        out_tokens.copy_(tok)
    nf_b = nf.to(torch.bool)
    if out_nonfin is not None:
        out_nonfin.copy_(nf_b)
    return (tok if out_tokens is None else out_tokens), (nf_b if out_nonfin is None else out_nonfin)


def _validate_out_buffers_v80(
    logits: Tensor, step_idx: Tensor | int | None, out_tokens: Tensor | None, out_nonfin: Tensor | None
) -> None:
    b_sz, dev = int(logits.size(0)), logits.device
    step_orig = step_idx if isinstance(step_idx, Tensor) else None
    if step_orig is not None and step_orig.layout != torch.strided:
        raise ValueError(f"step_idx must have strided layout, got {step_orig.layout}")
    for name, ob, exp_dt in (("out_tokens", out_tokens, torch.int64), ("out_nonfin", out_nonfin, torch.bool)):
        if ob is None:
            continue
        if not isinstance(ob, Tensor):
            raise ValueError(f"{name} must be a strided Tensor, got {_fmt_val_v80(ob)}")
        if ob.layout != torch.strided:
            raise ValueError(f"{name} must have strided layout, got {ob.layout}")
        if ob.is_neg() or ob.is_conj():
            raise ValueError(f"{name} must not be a negated or conjugated view")
        if ob.is_inference() and (not torch.is_inference_mode_enabled()):
            raise ValueError(f"{name} is an inference-mode tensor and cannot be written outside inference_mode")
        if ob.shape != (b_sz,) or ob.dtype != exp_dt or ob.device != dev:
            raise ValueError(f"{name} must be shape ({b_sz},), {exp_dt}, device {dev}")
        if b_sz > 1 and int(ob.stride(0)) == 0:
            raise ValueError(f"{name} must not have zero stride (expanded view)")
        for oname, other in (("logits", logits), ("step_idx", step_orig)):
            if other is not None and _tensors_overlap_v80(ob, other):
                raise ValueError(f"{name} must not alias or overlap {oname}")
    if out_tokens is not None and out_nonfin is not None and _tensors_overlap_v80(out_tokens, out_nonfin):
        raise ValueError("out_tokens and out_nonfin must not alias or overlap")


def _safe_scaled_diff_f32_pt_v80(ok: Tensor, x_f32: Tensor, mx_f32: Tensor, t_f32: float) -> Tensor:
    """Overflow/warning-free pure-FP32 ``(x - mx) / t`` clamped to ``[-88.0, 0.0]``."""
    x_s = torch.where(ok, x_f32, mx_f32)
    z0 = torch.zeros_like(x_f32)
    d = x_s - mx_f32
    fin_d = torch.isfinite(d)
    d_fb = ((x_s / t_f32) - (mx_f32 / t_f32)) if t_f32 >= 1.0 else torch.full_like(x_f32, -88.0)
    q = torch.where(fin_d, torch.where(fin_d, d, z0) / t_f32, d_fb)
    return torch.where(ok, q.clamp(-88.0, 0.0), z0)


def _safe_exp_scaled_f32_pt_v80(ok: Tensor, x_f32: Tensor, mx_f32: Tensor, t_f32: float) -> Tensor:
    return torch.where(ok, torch.exp(_safe_scaled_diff_f32_pt_v80(ok, x_f32, mx_f32, t_f32)), torch.zeros_like(x_f32))


def _w_to_q30_pt_v80(w_f32: Tensor) -> Tensor:
    """Quantize FP32 weight ``w in [0, 1]`` to exact associative Q30 ``int64`` in ``[0, 2^30]``."""
    return torch.floor(w_f32.clamp(0.0, 1.0) * _Q30_SCALE + 0.5).to(torch.int64)


def _mul_q24_floor_pt_v80(z_q: Tensor, u_q: Tensor) -> Tensor:
    return (z_q >> 24) * u_q + (((z_q & _MASK24) * u_q) >> 24)


def _mul_q24_ceil_pt_v80(z_q: Tensor, p_q: int | Tensor) -> Tensor:
    return (z_q >> 24) * p_q + (((z_q & _MASK24) * p_q + _MASK24) >> 24)


def _exact_small_topk_ordered_v80(x_s: Tensor, fin_m: Tensor, k_eff: int) -> tuple[Tensor, Tensor]:
    """O(V) exact ``(val desc, idx asc)`` top-k via ``torch.topk`` + tiny ``[B, k_eff]`` sort."""
    kth_v = torch.topk(x_s, k=k_eff, dim=-1, largest=True, sorted=True).values[:, -1:]
    gt_m, eq_m = fin_m & (x_s > kth_v), fin_m & (x_s == kth_v)
    eq_rk = torch.cumsum(eq_m.to(torch.int64), dim=-1) - 1
    need_eq = k_eff - gt_m.to(torch.int64).sum(dim=-1, keepdim=True)
    in_tk_v = gt_m | (eq_m & (eq_rk < need_eq))
    cand_i = torch.topk(in_tk_v.to(torch.int64), k=k_eff, dim=-1, largest=True, sorted=False).indices
    cand_i, _ = torch.sort(cand_i, dim=-1, descending=False)
    vals, p_ord = torch.sort(torch.gather(x_s, 1, cand_i), dim=-1, descending=True, stable=True)
    return vals, torch.gather(cand_i, 1, p_ord)


def _cdf_sample_q30_2d_v80(w_q: Tensor, u_q: Tensor) -> Tensor:
    """Exact deterministic Q30 ``int64`` CDF inverse-transform sampling (0 .f64, matches Triton bit-for-bit)."""
    v_sz, dev = int(w_q.size(1)), w_q.device
    ranks = torch.arange(v_sz, device=dev, dtype=torch.int64).unsqueeze(0)
    pos = w_q > 0
    z_q = w_q.sum(dim=-1)
    thr_q = _mul_q24_floor_pt_v80(z_q, u_q).unsqueeze(1)
    cum_q = torch.cumsum(w_q, dim=-1)
    hit = pos & (cum_q > thr_q)
    big_v = torch.full_like(ranks, v_sz)
    first_hit = torch.where(hit, ranks, big_v).amin(dim=-1)
    last_pos = torch.where(pos, ranks, torch.zeros_like(ranks)).amax(dim=-1)
    return torch.where(first_hit < v_sz, first_hit, last_pos).clamp(0, v_sz - 1)


def _apply_minp_topp_q30_v80(
    vals: Tensor, in_tk: Tensor, has_fin: Tensor, min_p: float, top_p: float, t_f32: float
) -> tuple[Tensor, Tensor]:
    """Deterministic FP32 + exact Q30 ``int64`` min-p & top-p nucleus filter (matches Triton Radix-256!)."""
    b_sz, n_col, dev = int(vals.size(0)), int(vals.size(1)), vals.device
    ranks = torch.arange(n_col, device=dev, dtype=torch.int64).unsqueeze(0)
    z0 = torch.zeros((b_sz,), device=dev, dtype=torch.float32)
    max_v = torch.where(has_fin, vals[:, 0].to(torch.float32), z0)
    w_raw = _safe_exp_scaled_f32_pt_v80(in_tk, vals.to(torch.float32), max_v.unsqueeze(1), t_f32)
    keep_mp = in_tk & ((ranks == 0) | (w_raw >= float(min_p)))
    w_q = torch.where(keep_mp, _w_to_q30_pt_v80(w_raw), torch.zeros((b_sz, n_col), device=dev, dtype=torch.int64))
    if top_p < 1.0:
        top_p_q = max(1, min(1 << 24, int(round(float(top_p) * float(1 << 24)))))
        z_tot = w_q.sum(dim=-1)
        tgt_q = _mul_q24_ceil_pt_v80(z_tot, top_p_q).clamp_min(1).unsqueeze(1)
        pref_q = torch.cumsum(w_q, dim=-1) - w_q
        nuc_keep = keep_mp & ((ranks == 0) | (pref_q < tgt_q))
    else:
        nuc_keep = keep_mp
    return torch.where(nuc_keep, w_q, torch.zeros_like(w_q)), nuc_keep


def _row_stats_and_probs_f32_v80(
    logits_2d: Tensor, t_f32: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pure-FP32 + associative Q30 ``int64`` row normalizer (order-invariant, matches Triton bit-for-bit)."""
    x_orig = logits_2d
    bad = (torch.isnan(x_orig) | torch.isposinf(x_orig)).any(dim=-1)
    fin_m = torch.isfinite(x_orig)
    x = x_orig.to(torch.float32)
    fin_m = fin_m & torch.isfinite(x)
    has_fin = fin_m.any(dim=-1)
    x_s = torch.where(fin_m, x, torch.full_like(x, -math.inf))
    b_sz, dev = int(x.size(0)), x.device
    arg = torch.where(has_fin, torch.argmax(x_s, dim=-1), torch.zeros((b_sz,), device=dev, dtype=torch.int64))
    mx = torch.where(has_fin, x_s.amax(dim=-1), torch.zeros((b_sz,), device=dev, dtype=torch.float32))
    w = _safe_exp_scaled_f32_pt_v80(fin_m & has_fin.unsqueeze(1), x, mx.unsqueeze(1), float(t_f32))
    z_q = _w_to_q30_pt_v80(w).sum(dim=-1)
    z_f = (z_q.to(torch.float32) * _Q30_INV).clamp_min(1.0)
    probs = torch.where(has_fin.unsqueeze(1), w / z_f.unsqueeze(1), torch.zeros_like(w))
    return x, mx, z_f, probs, arg, has_fin, bad


def _byte_bounds_v80(t: Tensor, *, use_ptr: bool) -> tuple[int, int]:
    es = int(t.element_size())
    base = int(t.data_ptr()) if use_ptr else int(t.storage_offset()) * es
    sh_st = list(zip(t.shape, t.stride(), strict=True))
    lo = base + sum((int(s) - 1) * int(st) for s, st in sh_st if int(st) < 0) * es
    return lo, base + sum((int(s) - 1) * int(st) for s, st in sh_st if int(st) > 0) * es + es


def _tensors_overlap_v80(a: Tensor, b: Tensor) -> bool:
    """Detect byte-range overlap across shared OR distinct storage objects (allows disjoint interleaved 1D views)."""
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    fake = _is_fake_mode_active()
    if fake and (a.untyped_storage() is not b.untyped_storage()):
        return False
    a_lo, a_hi = _byte_bounds_v80(a, use_ptr=(not fake))
    b_lo, b_hi = _byte_bounds_v80(b, use_ptr=(not fake))
    if not ((a_lo < b_hi) and (b_lo < a_hi)):
        return False
    if a.ndim == 1 and b.ndim == 1 and int(a.stride(0)) > 0 and int(b.stride(0)) > 0:
        ea, eb = int(a.element_size()), int(b.element_size())
        g = math.gcd(int(a.stride(0)) * ea, int(b.stride(0)) * eb)
        r = (b_lo - a_lo) % g
        return not (r >= ea and (g - r) >= eb)
    return True


def _mulhilo_i64_v80(a: Tensor, m_hi: int, m_lo: int) -> tuple[Tensor, Tensor]:
    a_lo, a_hi = a & _MASK16, (a >> 16) & _MASK16
    p0, p1, p2 = a_lo * m_lo, a_lo * m_hi + a_hi * m_lo, a_hi * m_hi
    mid = (p0 >> 16) + (p1 & _MASK16)
    return (p2 + (p1 >> 16) + (mid >> 16)) & _MASK32, ((mid & _MASK16) << 16) | (p0 & _MASK16)
