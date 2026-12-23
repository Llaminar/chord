# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Subspan constant & layout-scoped interval abstract interpretation for LM provenance guards."""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from chord_v80.transpile_recipe.op_rules import (
    _BIN_ARITH_OPS,
    _CLAMP_OPS,
    _META_MUT_OPS,
    _SOFTMAX_OPS,
    _eval_tag_coverage_v80,
    _fill_kind_for_dt_v80,
    _is_fin_num,
    _is_lossless_val_cast_v80,
    _is_tag1_op_allowed_v80,
    _mul_iv_v80,
    _round_to_dtype_v80,
    _safe_ver_v80,
    _same_tensor_layout_v80,
)
from chord_v80.transpile_recipe.span_index import (
    _layout_contained_in_v80,
    _layouts_overlap_v80,
    _LayoutT,
    _tensor_layout_v80,
)

__all__ = ["_ConstTablesV80", "_IntervalTableV80", "_is_tag1_op_allowed_v80", "_next_clamp_interval_v80"]

_CONST_PROP_OPS: frozenset[str] = frozenset({
    "clone", "contiguous", "_to_copy", "to", "copy", "copy_", "mean", "sum",
    *_BIN_ARITH_OPS, "fill_", "neg", "neg_", "abs", "abs_", "relu", "relu_",
    "bitwise_not", "bitwise_not_", "logical_not", "logical_not_",
})
_INTERVAL_TRACK_OPS: frozenset[str] = frozenset({
    "clone", "contiguous", "_to_copy", "to", "copy", "copy_", "_foreach_copy_",
    "abs", "abs_", "relu", "relu_", "neg", "neg_", "sigmoid", "sigmoid_", "tanh", "tanh_",
    "silu", "silu_", "gelu", "exp", "exp_", "mean", "sum", *_BIN_ARITH_OPS, *_CLAMP_OPS, *_SOFTMAX_OPS,
    "ones", "ones_like", "new_ones", "zeros", "zeros_like", "new_zeros", "full", "full_like", "new_full",
    "fill_", "zero_", "_foreach_zero_", "scalar_tensor",
})
_ID_INTERVAL_OPS: frozenset[str] = frozenset({
    "clone", "contiguous", "copy_", "copy", "_to_copy", "to", "_foreach_copy_", "nan_to_num", "nan_to_num_", "mean",
})


def _sig_f64(x: float) -> float:
    return 0.0 if x < -700.0 else (1.0 if x > 700.0 else 1.0 / (1.0 + math.exp(-x)))


def _silu_f64(x: float) -> float:
    return 0.0 if x == float("-inf") else (float("inf") if x == float("inf") else x * _sig_f64(x))


def _gelu_f64(x: float) -> float:
    if x == float("-inf"):
        return 0.0
    return float("inf") if x == float("inf") else 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _scale_iv(lo: float, hi: float, c: float) -> tuple[float, float]:
    return (lo * c, hi * c) if c > 0.0 else (hi * c, lo * c)


def _next_clamp_interval_v80(
    op_name: str, arg_idx: int, args: tuple[Any, ...], kw: dict[str, Any], lo: float, hi: float, *,
    is_one_t: Callable[[Tensor], bool] | None = None, is_zero_t: Callable[[Tensor], bool] | None = None,
    get_interval: Callable[[Tensor], tuple[float, float]] | None = None,
) -> tuple[float, float, bool]:
    """Sound interval transfer ``[lo, hi] -> (nlo, nhi, non_degenerate)`` with exact ``alpha`` & activations."""
    inf = float("inf")
    if op_name in _ID_INTERVAL_OPS:
        nlo, nhi = lo, hi
    elif op_name in ("relu", "relu_"):
        nlo, nhi = max(lo, 0.0), max(hi, 0.0)
    elif op_name in ("abs", "abs_"):
        nlo, nhi = (0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi))), max(abs(lo), abs(hi))
    elif op_name in ("sigmoid", "sigmoid_"):
        nlo, nhi = _sig_f64(lo), _sig_f64(hi)
    elif op_name in ("tanh", "tanh_"):
        nlo, nhi = math.tanh(lo), math.tanh(hi)
    elif op_name in ("silu", "silu_"):
        sl, sh = _silu_f64(lo), _silu_f64(hi)
        xm = -1.2784645427610738
        nlo, nhi = min(sl, sh, _silu_f64(xm) if lo <= xm <= hi else inf), max(sl, sh)
    elif op_name == "gelu":
        gl, gh = _gelu_f64(lo), _gelu_f64(hi)
        xm = -0.7517915241
        nlo, nhi = min(gl, gh, _gelu_f64(xm) if lo <= xm <= hi else inf), max(gl, gh)
    elif op_name in ("exp", "exp_"):
        nlo = 0.0 if lo < -700.0 else (inf if lo > 700.0 else math.exp(lo))
        nhi = 0.0 if hi < -700.0 else (inf if hi > 700.0 else math.exp(hi))
    elif op_name in ("softmax", "_softmax"):
        nlo, nhi = 0.0, 1.0
    elif op_name in ("log_softmax", "_log_softmax"):
        nlo, nhi = -inf, 0.0
    elif op_name in ("neg", "neg_"):
        nlo, nhi = -hi, -lo
    elif op_name == "sum":
        nlo, nhi = (0.0 if lo >= 0.0 else -inf), (0.0 if hi <= 0.0 else inf)
    elif op_name in ("clamp_min", "clamp_min_") and len(args) >= 2 and _is_fin_num(args[1]):
        nlo, nhi = max(lo, float(args[1])), hi
    elif op_name in ("clamp_max", "clamp_max_") and len(args) >= 2 and _is_fin_num(args[1]):
        nlo, nhi = lo, min(hi, float(args[1]))
    elif op_name in ("clamp", "clamp_"):
        a_lo = kw.get("min", args[1] if len(args) > 1 else None)
        a_hi = kw.get("max", args[2] if len(args) > 2 else None)
        nlo = max(lo, float(a_lo)) if _is_fin_num(a_lo) else lo
        nhi = min(hi, float(a_hi)) if _is_fin_num(a_hi) else hi
    elif op_name in ("add", "add_", "sub", "sub_", "rsub") and len(args) >= 2 and arg_idx in (0, 1):
        alpha = float(kw.get("alpha", 1)) if _is_fin_num(kw.get("alpha", 1)) else 1.0
        other = args[1 - arg_idx]
        add_like = (op_name in ("add", "add_", "sub", "sub_") and arg_idx == 0) or (op_name == "rsub" and arg_idx == 1)
        c = alpha if op_name in ("add", "add_") else -alpha
        if _is_fin_num(other):
            ov = float(other)
            if add_like:
                nlo, nhi = lo + c * ov, hi + c * ov
            else:
                sl, sh = _scale_iv(lo, hi, c) if c != 0.0 else (0.0, 0.0)
                nlo, nhi = ov + sl, ov + sh
        elif isinstance(other, Tensor) and is_zero_t is not None and is_zero_t(other):
            nlo, nhi = (lo, hi) if add_like else (_scale_iv(lo, hi, c) if c != 0.0 else (0.0, 0.0))
        elif isinstance(other, Tensor) and get_interval is not None:
            olo, ohi = get_interval(other)
            if add_like:
                sl, sh = _scale_iv(olo, ohi, c) if c != 0.0 else (0.0, 0.0)
                nlo, nhi = lo + sl, hi + sh
            else:
                sl, sh = _scale_iv(lo, hi, c) if c != 0.0 else (0.0, 0.0)
                nlo, nhi = olo + sl, ohi + sh
        else:
            nlo, nhi = -inf, inf
    elif op_name in ("mul", "mul_") and len(args) >= 2 and arg_idx in (0, 1):
        other = args[1 - arg_idx]
        if _is_fin_num(other) and float(other) != 0.0:
            nlo, nhi = _scale_iv(lo, hi, float(other))
        elif isinstance(other, Tensor) and is_one_t is not None and is_one_t(other):
            nlo, nhi = lo, hi
        elif isinstance(other, Tensor) and get_interval is not None:
            nlo, nhi = _mul_iv_v80(lo, hi, *get_interval(other))
        else:
            nlo, nhi = -inf, inf
    elif op_name in ("div", "div_", "true_divide", "true_divide_") and arg_idx == 0 and len(args) >= 2:
        other = args[1]
        if _is_fin_num(other) and float(other) != 0.0:
            nlo, nhi = _scale_iv(lo, hi, 1.0 / float(other))
        elif isinstance(other, Tensor) and is_one_t is not None and is_one_t(other):
            nlo, nhi = lo, hi
        elif isinstance(other, Tensor) and get_interval is not None:
            olo, ohi = get_interval(other)
            if math.isfinite(olo) and math.isfinite(ohi) and (olo > 0.0 or ohi < 0.0):
                nlo, nhi = _mul_iv_v80(lo, hi, 1.0 / ohi, 1.0 / olo)
            else:
                nlo, nhi = -inf, inf
        else:
            nlo, nhi = -inf, inf
    else:
        nlo, nhi = -inf, inf
    return nlo, nhi, (not (math.isnan(nlo) or math.isnan(nhi))) and nlo < nhi


class _ConstTablesV80:
    """Subspan-exact zero/one/nonzero/const tracker with active weakref GC & external pinning (no host sync)."""

    def __init__(self, sess: dict[str, Any] | None = None) -> None:
        self._z: dict[str, list[tuple[_LayoutT, Any, int]]] = {}
        self._o: dict[str, list[tuple[_LayoutT, Any, int]]] = {}
        self._nz: dict[str, list[tuple[_LayoutT, Any, int]]] = {}
        self._c: dict[str, list[tuple[_LayoutT, Any, int]]] = {}
        self._pin, self._pin_ids = [], set()
        self._reg_sc: dict[str, list[list[Any]]] = sess.setdefault("_reg_sc", {}) if sess is not None else {}
        self._pending_ver: list[tuple[list[Any], Any]] = []

    def _wref_for(self, tbl: Any, dev: str, t: Tensor, is_fake: bool) -> Any:
        stor = t.untyped_storage()
        if (not is_fake) and (not stor.resizable()):
            sid = id(stor)
            if sid not in self._pin_ids:
                self._pin_ids.add(sid)
                self._pin.append(stor)
            return None

        def _evict(ref: Any, _d: str = dev, _t: Any = tbl) -> None:
            rem = [e for e in _t.get(_d, ()) if e[1] is not ref]
            if any(e[2] == 1 for e in rem):
                _t[_d] = rem
            else:
                _t.pop(_d, None)

        return weakref.ref(stor, _evict)

    def _add_info(self, tbl: Any, dev: str, lay: _LayoutT, t: Tensor, is_fake: bool) -> None:
        w0, w1, cur = lay[0], lay[1], tbl.get(dev)
        cur = [
            e for e in cur
            if (e[1] is None or e[1]() is not None)
            and not (w0 <= e[0][0] and e[0][1] <= w1 and _layout_contained_in_v80(e[0], lay))
        ] if cur else []
        cur.append((lay, self._wref_for(tbl, dev, t, is_fake), 1))
        tbl[dev] = cur

    def _sub_info(self, tbl: Any, dev: str, lay: _LayoutT, t: Tensor, is_fake: bool) -> None:
        cur = tbl.get(dev)
        if not cur:
            return
        w0, w1 = lay[0], lay[1]
        rem = [
            e for e in cur
            if (e[1] is None or e[1]() is not None)
            and not (w0 <= e[0][0] and e[0][1] <= w1 and _layout_contained_in_v80(e[0], lay))
        ]
        if any(e[2] == 1 for e in rem):
            if any(e[2] == 1 and w1 > e[0][0] and e[0][1] > w0 and _layouts_overlap_v80(lay, e[0]) for e in rem):
                rem.append((lay, self._wref_for(tbl, dev, t, is_fake), 10))
            tbl[dev] = rem
        else:
            tbl.pop(dev, None)

    @staticmethod
    def _has_info(tbl: dict[str, list[tuple[_LayoutT, Any, int]]], info: tuple[str, _LayoutT] | None) -> bool:
        if not tbl or info is None:
            return False
        cur = tbl.get(info[0])
        if not cur:
            return False
        lay = info[1]
        w0, w1 = lay[0], lay[1]
        ov = [
            e for e in cur
            if (e[1] is None or e[1]() is not None)
            and w1 > e[0][0] and e[0][1] > w0 and _layouts_overlap_v80(lay, e[0])
        ]
        return bool(ov) and _eval_tag_coverage_v80(lay, ov, (1,))[0]

    def _set_kind(self, kind: int, ts: Any, is_fake: bool) -> None:
        for t in ts:
            info = _tensor_layout_v80(t)
            if info is None:
                continue
            dev, lay = info
            for want, tbl in (
                (kind == 0, self._z), (kind == 1, self._o), (kind in (1, 2, 4), self._nz), (kind in (3, 4), self._c),
            ):
                (self._add_info if want else self._sub_info)(tbl, dev, lay, t, is_fake)

    def is_zero(self, t: Tensor) -> bool:
        return bool(self._z) and self._has_info(self._z, _tensor_layout_v80(t))

    def is_one(self, t: Tensor) -> bool:
        return bool(self._o) and self._has_info(self._o, _tensor_layout_v80(t))

    def is_nonzero(self, t: Tensor) -> bool:
        return bool(self._nz) and self._has_info(self._nz, _tensor_layout_v80(t))

    def is_const(self, t: Tensor) -> bool:
        if not (self._z or self._o or self._c):
            return False
        info = _tensor_layout_v80(t)
        return self._has_info(self._z, info) or self._has_info(self._o, info) or self._has_info(self._c, info)

    def _put_reg_sc(self, dev: str, lay: _LayoutT, t: Tensor, kind: int, lo: float, hi: float, is_fake: bool) -> Any:
        del is_fake
        stor = t.untyped_storage()
        sid, ver = id(stor), _safe_ver_v80(t)
        cur = [
            e for e in self._reg_sc.get(dev, ())
            if (e[6] is None or e[6]() is not None) and not (e[0] == lay and e[1] == sid)
        ]

        def _evict(ref: Any, _d: str = dev, _m: Any = self._reg_sc) -> None:
            rem = [e for e in _m.get(_d, ()) if e[6] is not ref]
            if rem:
                _m[_d] = rem
            else:
                _m.pop(_d, None)

        ent = [lay, sid, ver, kind, lo, hi, weakref.ref(stor, _evict)]
        cur.append(ent)
        self._reg_sc[dev] = cur
        return ent

    def finalize_reg_versions(self) -> None:
        for ent, twref in self._pending_ver:
            t_obj = twref()
            if t_obj is not None:
                ent[2] = _safe_ver_v80(t_obj)
        self._pending_ver.clear()

    def _sync_reg_sc(self, ts: tuple[Tensor, ...], is_fake: bool) -> None:
        for d in ts:
            info = _tensor_layout_v80(d)
            if info is None:
                continue
            dev, lay = info
            kind = (
                0 if self._has_info(self._z, info)
                else (1 if self._has_info(self._o, info)
                else (4 if (self._has_info(self._nz, info) and self._has_info(self._c, info))
                else (2 if self._has_info(self._nz, info) else -1)))
            )
            hit = False
            cur = self._reg_sc.get(dev)
            nv = -1 if d.is_inference() else int(d._version) + 1
            if cur:
                rem = []
                for e in cur:
                    if e[6] is not None and e[6]() is None:
                        continue
                    if _layouts_overlap_v80(lay, e[0]):
                        e[2], e[3] = nv, (kind if lay == e[0] else -1)
                        e[4] = e[5] = float("nan")
                        self._pending_ver.append((e, weakref.ref(d)))
                        hit = True
                    rem.append(e)
                if rem:
                    self._reg_sc[dev] = rem
                else:
                    self._reg_sc.pop(dev, None)
            if is_fake and (not hit) and kind >= 0 and (d.numel() == 1 or d.dtype == torch.bool):
                ent = self._put_reg_sc(dev, lay, d, kind, float("nan"), float("nan"), True)
                ent[2] = nv
                self._pending_ver.append((ent, weakref.ref(d)))

    def seed_registered_scalars(
        self, bb_tbl: Any, lm_tbl: Any, emb_tbl: Any, kv_tbl: Any, *, clamp_tbl: Any, is_fake: bool
    ) -> None:
        """Seed concrete registered scalars/bool masks once per session; fail closed on unbacked FakeTensors."""
        for t, _ in bb_tbl._tracked_objs.values():
            if t.numel() <= 0 or t.dtype.is_complex or (t.dtype != torch.bool and t.numel() != 1):
                continue
            if lm_tbl.overlaps_tensor(t) or emb_tbl.overlaps_tensor(t) or kv_tbl.overlaps_tensor(t):
                continue
            info = _tensor_layout_v80(t)
            if info is None:
                continue
            dev, lay = info
            sid, ver = id(t.untyped_storage()), _safe_ver_v80(t)
            cached = next(
                (
                    e for e in self._reg_sc.get(dev, ())
                    if (e[6] is None or e[6]() is not None) and e[0] == lay and e[1] == sid
                ),
                None,
            )
            if not is_fake:
                if t.device.type != "cpu" and cached is not None and cached[2] == ver:
                    kind, lo, hi = int(cached[3]), float(cached[4]), float(cached[5])
                elif t.dtype == torch.bool:
                    kind = 1 if bool(t.all().item()) else (0 if not bool(t.any().item()) else -1)
                    lo = hi = float("nan")
                    self._put_reg_sc(dev, lay, t, kind, lo, hi, False)
                else:
                    v = float(t.detach().reshape(()).item())
                    kind = -1 if not math.isfinite(v) else (0 if v == 0.0 else (1 if v == 1.0 else 4))
                    lo = hi = v
                    self._put_reg_sc(dev, lay, t, kind, lo, hi, False)
                if kind >= 0:
                    self._set_kind(kind, (t,), False)
                if t.dtype != torch.bool and kind >= 0 and math.isfinite(lo):
                    clamp_tbl.set(t, lo, hi, is_fake=False)
            elif cached is not None and cached[2] == ver and int(cached[3]) >= 0:
                self._set_kind(int(cached[3]), (t,), True)

    def update(
        self, op_name: str, args: tuple[Any, ...], kw: dict[str, Any],
        out_ts: list[Tensor], mut_ts: list[Tensor], kw_ts: list[Tensor], *, is_fake: bool = False,
    ) -> None:
        if op_name in _META_MUT_OPS:
            return
        a0, a1 = (args[0] if args else None), (args[1] if len(args) >= 2 else None)
        a2 = args[2] if len(args) >= 3 else None
        has = bool(self._z or self._o or self._nz or self._c)
        a0z = a1z = a0o = a1o = a0nz = a1nz = a0c = a1c = False
        if has and op_name in _CONST_PROP_OPS:
            i0 = _tensor_layout_v80(a0) if isinstance(a0, Tensor) else None
            i1 = _tensor_layout_v80(a1) if isinstance(a1, Tensor) else None
            a0z, a0o, a0nz = self._has_info(self._z, i0), self._has_info(self._o, i0), self._has_info(self._nz, i0)
            a0c = a0z or a0nz or self._has_info(self._c, i0)
            a1z, a1o, a1nz = self._has_info(self._z, i1), self._has_info(self._o, i1), self._has_info(self._nz, i1)
            a1c = a1z or a1nz or self._has_info(self._c, i1)
        s0_0 = (_is_fin_num(a0) and float(a0) == 0.0) or a0z
        s1_0 = (_is_fin_num(a1) and float(a1) == 0.0) or a1z
        s0_1 = (_is_fin_num(a0) and float(a0) == 1.0) or a0o
        s1_1 = (_is_fin_num(a1) and float(a1) == 1.0) or a1o
        alpha_raw = kw.get("alpha", 1)
        alpha = float(alpha_raw) if _is_fin_num(alpha_raw) else None
        same_t = isinstance(a0, Tensor) and isinstance(a1, Tensor) and _same_tensor_layout_v80(a0, a1)
        dsts = (*mut_ts, *kw_ts, *out_ts)
        dst_dt = dsts[0].dtype if dsts else None
        sz = so = snz = sc = False
        if op_name in ("clone", "contiguous", "_to_copy", "to"):
            ok_c = isinstance(a0, Tensor) and dst_dt is not None and _is_lossless_val_cast_v80(a0.dtype, dst_dt)
            sz, so, snz, sc = a0z, a0o, (a0nz and ok_c), a0c
        elif op_name in ("copy", "copy_"):
            ok_c = isinstance(a1, Tensor) and dst_dt is not None and _is_lossless_val_cast_v80(a1.dtype, dst_dt)
            sz, so, snz, sc = a1z, a1o, (a1nz and ok_c), a1c
        elif op_name in ("bitwise_not", "bitwise_not_", "logical_not", "logical_not_") and isinstance(a0, Tensor):
            if a0.dtype == torch.bool:
                sz, so, snz, sc = a0o, a0z, a0z, (a0z or a0o)
        elif op_name in ("mean", "sum", "neg", "neg_", "abs", "abs_", "relu", "relu_"):
            sz = a0z
            so = a0o if op_name in ("abs", "abs_", "relu", "relu_", "mean") else False
            snz = a0nz if op_name in ("abs", "abs_", "neg", "neg_", "mean") else False
        elif op_name in ("add", "add_", "sub", "sub_", "rsub") and alpha is not None:
            is_r, is_a = (op_name == "rsub"), (op_name in ("add", "add_"))
            ok0 = isinstance(a0, Tensor) and dst_dt is not None and _is_lossless_val_cast_v80(a0.dtype, dst_dt)
            ok1 = isinstance(a1, Tensor) and dst_dt is not None and _is_lossless_val_cast_v80(a1.dtype, dst_dt)
            b_v, s_v = (a1, a0) if is_r else (a0, a1)
            bz, bo, bnz, bc, bok = (s1_0, s1_1, a1nz, a1c, ok1) if is_r else (s0_0, s0_1, a0nz, a0c, ok0)
            sz_i, so_i, snz_i, sc_i, sok = (s0_0, s0_1, a0nz, a0c, ok0) if is_r else (s1_0, s1_1, a1nz, a1c, ok1)
            bk = _fill_kind_for_dt_v80(b_v, dst_dt) if (dst_dt is not None and _is_fin_num(b_v)) else -2
            sk = _fill_kind_for_dt_v80(
                (alpha if is_a else -alpha) * float(s_v), dst_dt
            ) if (dst_dt is not None and _is_fin_num(s_v)) else -2
            b0, b1 = (bk == 0 or bz), (bk == 1 or bo)
            e_s0 = (alpha == 0.0) or (sk == 0) or sz_i
            e_s1 = (sk == 1) or (so_i and ((alpha == 1.0) if is_a else (alpha == -1.0)))
            s_can_1 = (so_i and ((alpha == -1.0) if is_a else (alpha == 1.0))) or (
                _is_fin_num(s_v) and ((alpha if is_a else -alpha) * float(s_v) == -1.0)
            )
            b_nz = (bk in (1, 4)) or (bnz and bok)
            s_nz = (sk in (1, 4)) or (snz_i and sok and alpha != 0.0)
            sz = (b0 and e_s0) or (b1 and s_can_1) or (same_t and ((alpha == -1.0) if is_a else (alpha == 1.0)))
            so = (b1 and e_s0) or (b0 and e_s1)
            snz = (b_nz and e_s0) or (b0 and s_nz)
            sc = (bc and e_s0) or (b0 and (sc_i or _is_fin_num(s_v)))
        elif op_name in ("mul", "mul_", "div", "div_", "true_divide", "true_divide_"):
            ok0 = isinstance(a0, Tensor) and dst_dt is not None and _is_lossless_val_cast_v80(a0.dtype, dst_dt)
            ok1 = isinstance(a1, Tensor) and dst_dt is not None and _is_lossless_val_cast_v80(a1.dtype, dst_dt)
            k0 = _fill_kind_for_dt_v80(a0, dst_dt) if (dst_dt is not None and _is_fin_num(a0)) else -2
            k1 = _fill_kind_for_dt_v80(a1, dst_dt) if (dst_dt is not None and _is_fin_num(a1)) else -2
            z0, z1 = (k0 == 0 or a0z), (k1 == 0 or a1z)
            nz0, nz1 = (k0 in (1, 4) or (a0nz and ok0)), (k1 in (1, 4) or (a1nz and ok1))
            if op_name in ("mul", "mul_"):
                sz, so, snz = (z0 or z1), (s0_1 and s1_1), ((s0_1 and nz1) or (s1_1 and nz0))
                sc = (a0c and s1_1) or (a1c and s0_1)
            else:
                sz, so, snz, sc = (z0 and nz1), (s0_1 and s1_1), (nz0 and s1_1), (a0c and s1_1)
        if has:
            for d in ((*mut_ts, *kw_ts) if is_fake else dsts):
                info = _tensor_layout_v80(d)
                if info is not None and (
                    info[0] in self._z or info[0] in self._o or info[0] in self._nz or info[0] in self._c
                ):
                    for tbl in (self._z, self._o, self._nz, self._c):
                        self._sub_info(tbl, info[0], info[1], d, is_fake)
        if op_name in ("zeros", "zeros_like", "new_zeros") or sz:
            self._set_kind(0, dsts, is_fake)
        elif op_name in ("zero_", "_foreach_zero_"):
            self._set_kind(0, mut_ts, is_fake)
        elif op_name in ("ones", "ones_like", "new_ones") or so:
            self._set_kind(1, dsts, is_fake)
        elif op_name in ("full", "full_like", "new_full", "scalar_tensor", "fill_"):
            fval = a2 if op_name == "new_full" else (a0 if op_name == "scalar_tensor" else a1)
            for d in (mut_ts if op_name == "fill_" else dsts):
                if isinstance(fval, Tensor):
                    ok_f = _is_lossless_val_cast_v80(fval.dtype, d.dtype)
                    fk_d = 0 if a1z else (1 if a1o else (4 if (a1nz and ok_f) else (3 if a1c else -1)))
                else:
                    fk_d = _fill_kind_for_dt_v80(fval, d.dtype)
                    if fk_d < 0 and isinstance(fval, (int, float)):
                        fk_d = 3
                if fk_d >= 0:
                    self._set_kind(fk_d, (d,), is_fake)
        elif snz:
            self._set_kind(2, dsts, is_fake)
        elif (op_name == "lift_fresh_copy" and all(d.ndim == 0 for d in out_ts)) or sc:
            self._set_kind(3, dsts, is_fake)
        if mut_ts or kw_ts:
            self._sync_reg_sc((*mut_ts, *kw_ts), is_fake)


class _IntervalTableV80:
    """Layout-scoped value-range tracker with weakref eviction, ``_neg_view`` sign flip, & mutation invalidation."""

    def __init__(self) -> None:
        self._tbl: dict[str, list[tuple[_LayoutT, float, float, bool, Any]]] = {}

    def get(self, t: Tensor) -> tuple[float, float]:
        info = _tensor_layout_v80(t)
        if info is None:
            return float("-inf"), float("inf")
        cur = self._tbl.get(info[0])
        if not cur:
            return float("-inf"), float("inf")
        lay, neg_t = info[1], bool(t.is_neg())
        lo, hi = float("-inf"), float("inf")
        for e_lay, e_lo, e_hi, e_neg, wref in cur:
            if (wref is None or wref() is not None) and _layout_contained_in_v80(lay, e_lay):
                c_lo, c_hi = (-e_hi, -e_lo) if (neg_t != e_neg) else (e_lo, e_hi)
                lo, hi = max(lo, c_lo), min(hi, c_hi)
        return lo, hi

    def clear_overlapping(self, t: Tensor) -> None:
        if not self._tbl:
            return
        info = _tensor_layout_v80(t)
        if info is None:
            return
        dev, lay = info
        cur = self._tbl.get(dev)
        if not cur:
            return
        w0, w1 = lay[0], lay[1]
        rem = [
            e for e in cur
            if (e[4] is None or e[4]() is not None)
            and not (w1 > e[0][0] and e[0][1] > w0 and _layouts_overlap_v80(lay, e[0]))
        ]
        if rem:
            self._tbl[dev] = rem
        else:
            self._tbl.pop(dev, None)

    def set(self, t: Tensor, lo: float, hi: float, *, is_fake: bool = False) -> None:
        self.clear_overlapping(t)
        if math.isfinite(lo):
            lo = _round_to_dtype_v80(lo, t.dtype)
            if not math.isfinite(lo):
                return
        if math.isfinite(hi):
            hi = _round_to_dtype_v80(hi, t.dtype)
            if not math.isfinite(hi):
                return
        if lo == float("-inf") and hi == float("inf"):
            return
        info = _tensor_layout_v80(t)
        if info is None:
            return
        dev, lay = info
        stor = t.untyped_storage()

        def _evict(ref: Any, _d: str = dev, _m: Any = self._tbl) -> None:
            rem = [e for e in _m.get(_d, ()) if e[4] is not ref]
            if rem:
                _m[_d] = rem
            else:
                _m.pop(_d, None)

        wref = weakref.ref(stor, _evict) if (is_fake or stor.resizable()) else None
        self._tbl.setdefault(dev, []).append((lay, lo, hi, bool(t.is_neg()), wref))

    def update_untracked(
        self, op_name: str, args: tuple[Any, ...], kw: dict[str, Any],
        out_ts: list[Tensor], mut_ts: list[Tensor], kw_ts: list[Tensor], *,
        is_fake: bool = False, is_one_t: Callable[[Tensor], bool] | None = None,
        is_zero_t: Callable[[Tensor], bool] | None = None,
    ) -> None:
        if op_name in _META_MUT_OPS:
            return
        if op_name not in _INTERVAL_TRACK_OPS:
            for d in (*mut_ts, *kw_ts):
                self.clear_overlapping(d)
            return
        lo, hi = float("-inf"), float("inf")
        if op_name in ("ones", "ones_like", "new_ones"):
            lo, hi = 1.0, 1.0
        elif op_name in ("zeros", "zeros_like", "new_zeros", "zero_", "_foreach_zero_"):
            lo, hi = 0.0, 0.0
        elif op_name in ("full", "full_like", "fill_") and len(args) >= 2 and _is_fin_num(args[1]):
            lo = hi = float(args[1])
        elif op_name == "new_full" and len(args) >= 3 and _is_fin_num(args[2]):
            lo = hi = float(args[2])
        elif op_name == "scalar_tensor" and args and _is_fin_num(args[0]):
            lo = hi = float(args[0])
        elif args:
            a0, a1 = args[0], (args[1] if len(args) >= 2 else None)
            if op_name in ("copy", "copy_", "fill_") and isinstance(a1, Tensor):
                lo, hi = self.get(a1)
            elif isinstance(a0, Tensor):
                p_lo, p_hi = self.get(a0)
                lo, hi, _ = _next_clamp_interval_v80(
                    op_name, 0, args, kw, p_lo, p_hi,
                    is_one_t=is_one_t, is_zero_t=is_zero_t, get_interval=self.get,
                )
            elif isinstance(a1, Tensor) and op_name in _BIN_ARITH_OPS:
                p_lo, p_hi = self.get(a1)
                lo, hi, _ = _next_clamp_interval_v80(
                    op_name, 1, args, kw, p_lo, p_hi,
                    is_one_t=is_one_t, is_zero_t=is_zero_t, get_interval=self.get,
                )
        for d in (*mut_ts, *kw_ts, *out_ts):
            self.set(d, lo, hi, is_fake=is_fake)
