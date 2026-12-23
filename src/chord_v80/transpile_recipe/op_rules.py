# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""ATen operator classification, injective layouts, byte-coverage algebra, & pre-mutation guards."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from typing import Any, NoReturn

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.transpile_recipe.span_index import (
    _clipped_byte_segments_v80,
    _layout_contained_in_v80,
    _layouts_overlap_v80,
    _LayoutT,
    _normalize_strided_v80,
    _tensor_layout_v80,
)

__all__ = [
    "_ASSEMBLY_SELECT_OPS", "_BIN_ARITH_OPS", "_BIT_COPY_OPS", "_CAT_STACK_OPS", "_CLAMP_OPS",
    "_FULL_OVERWRITE_OPS", "_ID_COPY_OPS", "_INDEX_READ_OPS", "_LM_PROJ_OPS", "_META_MUT_OPS",
    "_NONFLOAT_META_OPS", "_NUM_CONVERT_OPS", "_OVERWRITE_OPS", "_PARTIAL_WRITE_OPS",
    "_RESIZE_RELOC_OPS", "_SCATTER_SLICE_OPS", "_SHAPE_ONLY_OPS", "_SOFTMAX_OPS", "_TAG1_PRESERVE_OPS",
    "_TAG_PRIO", "_VIEW_OPS", "_eval_lm_coverage_v80", "_eval_tag_coverage_v80",
    "_has_broadcast_stride_v80", "_is_fin_num", "_is_injective_layout_v80", "_is_lm_weight_role_v80",
    "_is_lossless_int_cast_v80", "_is_lossless_val_cast_v80", "_is_tag1_op_allowed_v80",
    "_is_zero_weighted_src_v80", "_fill_kind_for_dt_v80", "_layout_covered_by_union_v80",
    "_merge_intervals_v80", "_mul_iv_v80", "_op_meta_v80", "_raise_lm_cast_err", "_round_to_dtype_v80",
    "_safe_ver_v80", "_same_tensor_layout_v80", "_t_is_const_v80", "_validate_pre_mut_v80",
]

_VIEW_OPS: frozenset[str] = frozenset({
    "view", "_unsafe_view", "_reshape_alias", "reshape", "t", "transpose", "permute", "expand", "slice", "select",
    "squeeze", "unsqueeze", "as_strided", "alias", "detach", "split", "split_with_sizes", "chunk",
    "unsafe_split", "unsafe_split_with_sizes", "unsafe_chunk",
    "narrow", "unbind", "movedim", "moveaxis", "swapdims", "swapaxes", "broadcast_to", "flatten", "unflatten",
    "diagonal", "unfold", "_neg_view", "_conj", "conj", "view_as_complex", "view_as_real",
})
_INDEX_READ_OPS: frozenset[str] = frozenset({"index", "index_select", "gather", "embedding", "take"})
_OVERWRITE_OPS: frozenset[str] = frozenset({
    "copy_", "fill_", "zero_", "index_copy_", "index_fill_", "masked_fill_", "masked_scatter_",
    "_foreach_zero_", "_foreach_copy_",
    "uniform_", "normal_", "random_", "bernoulli_", "cauchy_", "exponential_", "geometric_", "log_normal_",
})
_FULL_OVERWRITE_OPS: frozenset[str] = frozenset({
    "copy_", "fill_", "zero_", "_foreach_zero_", "_foreach_copy_", "copy",
    "uniform_", "normal_", "random_", "bernoulli_", "cauchy_", "exponential_", "geometric_", "log_normal_",
})
_SCATTER_SLICE_OPS: frozenset[str] = frozenset({
    "slice_scatter", "select_scatter", "diagonal_scatter", "as_strided_scatter",
})
_CAT_STACK_OPS: frozenset[str] = frozenset({
    "cat", "concat", "concatenate", "stack", "hstack", "vstack", "dstack", "column_stack", "row_stack",
})
_PARTIAL_WRITE_OPS: frozenset[str] = frozenset({
    "index_copy_", "index_copy", "index_add_", "index_add", "index_fill_", "index_fill",
    "index_put_", "index_put", "_index_put_impl_", "put_", "put",
    "scatter_", "scatter", "scatter_add_", "scatter_add", "scatter_reduce_", "scatter_reduce",
    "masked_fill_", "masked_fill", "masked_scatter_", "masked_scatter", *_SCATTER_SLICE_OPS,
})
_ASSEMBLY_SELECT_OPS: frozenset[str] = frozenset({
    *_CAT_STACK_OPS, *_SCATTER_SLICE_OPS,
    "scatter", "scatter_", "scatter_add", "scatter_add_", "scatter_reduce", "scatter_reduce_",
    "masked_scatter", "masked_scatter_", "index_put", "index_put_", "_index_put_impl_",
    "index_copy", "index_copy_", "index_add", "index_add_", "put", "put_", "where",
})
_LM_PROJ_OPS: frozenset[str] = frozenset({
    "mm", "addmm", "addmm_", "bmm", "baddbmm", "baddbmm_", "mv", "addmv", "addmv_",
    "matmul", "linear", "_addmm_activation",
})
_BIN_ARITH_OPS: frozenset[str] = frozenset({
    "add", "add_", "sub", "sub_", "rsub", "mul", "mul_", "div", "div_", "true_divide", "true_divide_",
})
_CLAMP_OPS: frozenset[str] = frozenset({"clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_"})
_SOFTMAX_OPS: frozenset[str] = frozenset({"softmax", "_softmax", "log_softmax", "_log_softmax"})
_TAG1_PRESERVE_OPS: frozenset[str] = frozenset({
    "clone", "contiguous", "copy_", "copy", "_to_copy", "to", "_foreach_copy_", *_CAT_STACK_OPS,
    *_BIN_ARITH_OPS, *_CLAMP_OPS, *_SOFTMAX_OPS,
    "neg", "neg_", "abs", "abs_", "tanh", "tanh_", "sigmoid", "sigmoid_",
    "silu", "silu_", "gelu", "relu", "relu_", "nan_to_num", "nan_to_num_", "masked_fill", "masked_fill_", "where",
})
_BIT_COPY_OPS: frozenset[str] = frozenset({"clone", "contiguous", "copy_", "_foreach_copy_", "copy"})
_NUM_CONVERT_OPS: frozenset[str] = frozenset({"_to_copy", "to", "copy_", "_foreach_copy_", "copy"})
_SHAPE_ONLY_OPS: frozenset[str] = frozenset({
    "empty_like", "zeros_like", "ones_like", "full_like", "rand_like", "randn_like", "randint_like",
    "new_empty", "new_empty_strided", "new_zeros", "new_ones", "new_full",
})
_NONFLOAT_META_OPS: frozenset[str] = frozenset({
    "argmax", "argmin", "max", "min", "amax", "amin", "topk", "sort", "argsort", "kthvalue", "mode",
    "median", "nanmedian", "nonzero", "where", "eq", "ne", "lt", "le", "gt", "ge",
    "isnan", "isinf", "isfinite", "isposinf", "isneginf",
    "logical_and", "logical_or", "logical_not", "logical_xor", "all", "any",
    "searchsorted", "bucketize", "bincount", "histc",
    "_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention", "_scaled_dot_product_flash_attention_for_cpu",
    "_flash_attention_forward", "_efficient_attention_forward",
})
_RESIZE_RELOC_OPS: frozenset[str] = frozenset({"resize_", "resize_as_"})
_META_MUT_OPS: frozenset[str] = frozenset({
    "resize_", "resize_as_", "set_", "transpose_", "t_", "unsqueeze_", "squeeze_",
    "swapdims_", "swapaxes_", "movedim_", "moveaxis_", "as_strided_",
})
_ID_COPY_OPS: frozenset[str] = frozenset({"clone", "contiguous", "copy_", "_foreach_copy_", "copy", "_to_copy", "to"})
_SIGNED_INTS: frozenset[torch.dtype] = frozenset({torch.int8, torch.int16, torch.int32, torch.int64})
_OP_META_CACHE: dict[Any, tuple[str, bool, bool, bool, frozenset[int], frozenset[str], dict[str, int]]] = {}
_TAG_PRIO: dict[int, int] = {
    2: 12, 0: 11, 9: 10, 4: 9, 14: 8, 6: 7, 1: 6, 13: 5, 12: 4, 3: 4, 7: 3, 5: 2, 8: 1, 11: 1, 10: 0,
}


def _same_tensor_layout_v80(a: Tensor, b: Tensor) -> bool:
    la, lb = _tensor_layout_v80(a), _tensor_layout_v80(b)
    return la is not None and la == lb


def _merge_intervals_v80(raw: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not raw:
        return []
    raw.sort()
    merged: list[tuple[int, int]] = []
    c0, c1 = raw[0]
    for b0, b1 in raw[1:]:
        if b0 <= c1:
            c1 = max(c1, b1)
        else:
            merged.append((c0, c1))
            c0, c1 = b0, b1
    merged.append((c0, c1))
    return merged


def _layout_covered_by_union_v80(sub_lay: _LayoutT, sup_lays: list[_LayoutT]) -> bool:
    """Exact occupied-byte union coverage test for non-empty overlapping ``sup_lays``."""
    if any(_layout_contained_in_v80(sub_lay, s) for s in sup_lays):
        return True
    w0, w1 = sub_lay[0], sub_lay[1]
    segs_a = _clipped_byte_segments_v80(*_normalize_strided_v80(sub_lay), w0, w1)
    if segs_a is None:
        return False
    raw_b: list[tuple[int, int]] = []
    for s in sup_lays:
        if s[6]:
            raw_b.append((max(s[0], w0), min(s[1], w1)))
        else:
            sb = _clipped_byte_segments_v80(*_normalize_strided_v80(s), w0, w1)
            if sb is None:
                return False
            raw_b.extend((max(b0, w0), min(b1, w1)) for b0, b1 in sb)
    merged = _merge_intervals_v80(raw_b)
    j, nb = 0, len(merged)
    for a0, a1 in segs_a:
        while j < nb and merged[j][1] <= a0:
            j += 1
        if j >= nb or merged[j][0] > a0 or merged[j][1] < a1:
            return False
    return True


def _eval_tag_coverage_v80(
    sub_lay: _LayoutT, hits: list[tuple[Any, ...]], pos_tags: tuple[int, ...] = (1, 2)
) -> tuple[bool, bool]:
    """Return ``(full_covered, any_live_byte)`` for ``pos_tags`` with chronological tag-10 erasure subtraction."""
    ev = [(e[0], e[2]) for e in hits if e[2] in pos_tags or e[2] == 10]
    if not any(tag in pos_tags for _, tag in ev):
        return False, False
    if not any(tag == 10 for _, tag in ev):
        return _layout_covered_by_union_v80(sub_lay, [lay for lay, _ in ev]), True
    w0, w1 = sub_lay[0], sub_lay[1]
    segs_a = _clipped_byte_segments_v80(*_normalize_strided_v80(sub_lay), w0, w1)
    if segs_a is None:
        return False, True
    cov: list[tuple[int, int]] = []
    for lay, tag in ev:
        sb = (
            [(max(lay[0], w0), min(lay[1], w1))]
            if lay[6]
            else _clipped_byte_segments_v80(*_normalize_strided_v80(lay), w0, w1)
        )
        if sb is None:
            return False, True
        if tag in pos_tags:
            cov = _merge_intervals_v80(cov + [(max(b0, w0), min(b1, w1)) for b0, b1 in sb])
        else:
            nxt: list[tuple[int, int]] = []
            for c0, c1 in cov:
                rem = [(c0, c1)]
                for s0, s1 in sb:
                    rem = [
                        seg
                        for r0, r1 in rem
                        for seg in (
                            [(r0, r1)]
                            if (s1 <= r0 or s0 >= r1)
                            else ([(r0, s0)] if r0 < s0 else []) + ([(s1, r1)] if s1 < r1 else [])
                        )
                    ]
                nxt.extend(rem)
            cov = nxt
    j, nb = 0, len(cov)
    any_ov, all_cov = False, True
    for a0, a1 in segs_a:
        while j < nb and cov[j][1] <= a0:
            j += 1
        if j < nb and cov[j][0] < a1:
            any_ov = True
        if j >= nb or cov[j][0] > a0 or cov[j][1] < a1:
            all_cov = False
    return all_cov, any_ov


def _eval_lm_coverage_v80(sub_lay: _LayoutT, hits: list[tuple[Any, ...]]) -> tuple[bool, bool]:
    """Return ``(full_lm_covered, any_live_lm_byte)`` with chronological erasure subtraction (tag 10)."""
    return _eval_tag_coverage_v80(sub_lay, hits, (1, 2))


def _has_broadcast_stride_v80(t: Tensor) -> bool:
    return any(s > 1 and st == 0 for s, st in zip(t.shape, t.stride(), strict=True))


def _is_injective_layout_v80(t: Tensor) -> bool:
    """True iff every logical coordinate maps to a distinct physical element (no broadcast or stride overlap)."""
    if t.is_contiguous():
        return True
    dims = [(int(s), abs(int(st))) for s, st in zip(t.shape, t.stride(), strict=True) if s > 1]
    if any(st == 0 for _, st in dims):
        return False
    dims.sort(key=lambda p: p[1])
    reach = 0
    for s, st in dims:
        if st <= reach:
            return False
        reach += (s - 1) * st
    return True


def _is_lm_weight_role_v80(op_name: str, arg_idx: int) -> bool:
    if op_name in ("addmm", "addmm_", "baddbmm", "baddbmm_", "addmv", "addmv_", "_addmm_activation"):
        return arg_idx in (1, 2)
    if op_name == "linear":
        return arg_idx == 1
    return arg_idx in (0, 1)


def _raise_lm_cast_err(orig_dt: torch.dtype, cur_dt: torch.dtype, reason: str = "detected") -> NoReturn:
    raise ValueError(f"Dynamic lm_head weight/bias dtype cast ({orig_dt} -> {cur_dt}) {reason}; unsupported")


def _is_lossless_int_cast_v80(src_dt: torch.dtype, dst_dt: torch.dtype) -> bool:
    if dst_dt == src_dt:
        return dst_dt in _SIGNED_INTS or dst_dt == torch.uint8
    if dst_dt in _SIGNED_INTS and (src_dt in _SIGNED_INTS or src_dt == torch.uint8):
        return dst_dt.itemsize > src_dt.itemsize
    return False


def _t_is_const_v80(t: Tensor, target: int, known_fn: Callable[[Tensor], bool] | None) -> bool:
    if t.numel() <= 0:
        return False
    if known_fn is not None and known_fn(t):
        return True
    if (not _is_fake_mode_active()) and t.device.type == "cpu":
        return bool((t == target).all().item())
    return False


def _is_zero_weighted_src_v80(
    op_name: str, arg_idx: int, args: tuple[Any, ...], kw: dict[str, Any],
    is_zero_t: Callable[[Tensor], bool] | None = None, is_one_t: Callable[[Tensor], bool] | None = None,
) -> bool:
    """True when scalar, known-zero/one tensor, or annihilating semantics eliminate ``args[arg_idx]``."""
    if op_name in ("add", "add_", "sub", "sub_", "rsub"):
        alpha = kw.get("alpha", 1)
        if isinstance(alpha, (int, float)):
            if alpha == 0 and ((op_name == "rsub" and arg_idx == 0) or (op_name != "rsub" and arg_idx == 1)):
                return True
            if (
                len(args) >= 2 and isinstance(args[0], Tensor) and isinstance(args[1], Tensor)
                and _same_tensor_layout_v80(args[0], args[1])
                and (
                    (op_name in ("sub", "sub_", "rsub") and alpha == 1)
                    or (op_name in ("add", "add_") and alpha == -1)
                )
            ):
                return True
        return False
    if op_name in ("div", "div_", "true_divide", "true_divide_"):
        return (
            len(args) >= 2 and isinstance(args[0], Tensor) and isinstance(args[1], Tensor)
            and _same_tensor_layout_v80(args[0], args[1])
        )
    if op_name in ("clamp", "clamp_") and arg_idx == 0:
        lo = kw.get("min", args[1] if len(args) > 1 else None)
        hi = kw.get("max", args[2] if len(args) > 2 else None)
        if lo is not None and hi is not None:
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo >= hi:
                return True
            if isinstance(lo, Tensor) and isinstance(hi, Tensor) and _same_tensor_layout_v80(lo, hi):
                return True
        return False
    if op_name in ("addmm", "addmm_", "baddbmm", "baddbmm_", "addmv", "addmv_"):
        beta, alpha = kw.get("beta", 1), kw.get("alpha", 1)
        return (arg_idx == 0 and isinstance(beta, (int, float)) and beta == 0) or (
            arg_idx in (1, 2) and isinstance(alpha, (int, float)) and alpha == 0
        )
    if op_name in ("mul", "mul_"):
        for j, a in enumerate(args):
            if j == arg_idx:
                continue
            if (isinstance(a, (int, float)) and a == 0) or (isinstance(a, Tensor) and _t_is_const_v80(a, 0, is_zero_t)):
                return True
        return False
    if op_name in ("addcmul", "addcmul_", "addcdiv", "addcdiv_") and arg_idx >= 1:
        val = kw.get("value", 1)
        if isinstance(val, (int, float)) and val == 0:
            return True
        if op_name in ("addcmul", "addcmul_") and len(args) >= 3:
            other = args[2] if arg_idx == 1 else args[1]
            if isinstance(other, Tensor) and _t_is_const_v80(other, 0, is_zero_t):
                return True
        if op_name in ("addcdiv", "addcdiv_") and arg_idx == 2 and len(args) >= 2 and isinstance(args[1], Tensor):
            if _t_is_const_v80(args[1], 0, is_zero_t):
                return True
        return False
    if op_name in ("lerp", "lerp_") and len(args) > 2:
        w = args[2]
        if isinstance(w, (int, float)):
            return (arg_idx == 1 and w == 0) or (arg_idx == 0 and w == 1)
        if isinstance(w, Tensor):
            return (arg_idx == 1 and _t_is_const_v80(w, 0, is_zero_t)) or (
                arg_idx == 0 and _t_is_const_v80(w, 1, is_one_t)
            )
    if op_name == "where" and len(args) >= 3 and isinstance(args[0], Tensor):
        mk = args[0]
        if arg_idx == 1:
            return _t_is_const_v80(mk, 0, is_zero_t)
        if arg_idx == 2:
            return _t_is_const_v80(mk, 1, is_one_t)
    if op_name in ("masked_fill", "masked_fill_") and arg_idx == 0 and len(args) >= 2 and isinstance(args[1], Tensor):
        return _t_is_const_v80(args[1], 1, is_one_t)
    return False


def _validate_pre_mut_v80(
    taint: Any, op_name: str, args: tuple[Any, ...], kw: dict[str, Any],
    mut_idx: frozenset[int], mut_kw: frozenset[str], is_fake: bool,
) -> None:
    """Fail closed BEFORE ``func`` on writable protected/reinterpreted/foreach-aliased/bad-source ops."""
    cands: list[Tensor] = []
    d_list: list[Any] = []
    for idx in mut_idx:
        if idx < len(args):
            a = args[idx]
            if isinstance(a, Tensor):
                cands.append(a)
            elif isinstance(a, (list, tuple)):
                if not d_list:
                    d_list = list(a)
                cands.extend(x for x in a if isinstance(x, Tensor))
    for kname in mut_kw:
        kv = kw.get(kname)
        if isinstance(kv, Tensor):
            cands.append(kv)
        elif isinstance(kv, (list, tuple)):
            cands.extend(x for x in kv if isinstance(x, Tensor))
    if not cands:
        return
    for wt in cands:
        if wt.numel() <= 0:
            if op_name not in _META_MUT_OPS and taint.has_protected_storage(wt, is_fake):
                taint.fail_cast(wt.dtype, wt.dtype, "via empty resizing/reinterpreted writable alias")
            continue
        wbest, _, _ = taint.inspect_tensor(wt)
        if wbest is None:
            continue
        if wbest[1] == 2:
            taint.fail_cast(wbest[0], wt.dtype, "consumed during forward pass")
        if op_name not in _META_MUT_OPS and wbest[1] in (0, 1, 12) and wt.dtype != wbest[0]:
            taint.fail_cast(wbest[0], wt.dtype, "via in-place reinterpreted view")
    skip0 = op_name in _SHAPE_ONLY_OPS or op_name == "copy"
    src_ts: list[Tensor] = []
    s_lists: list[list[Any]] = []
    for idx, a in enumerate(args):
        if idx in mut_idx or (idx == 0 and skip0):
            continue
        if isinstance(a, Tensor):
            src_ts.append(a)
        elif isinstance(a, (list, tuple)):
            s_lists.append(list(a))
            src_ts.extend(x for x in a if isinstance(x, Tensor))
    for kname, kv in kw.items():
        if kname in mut_kw:
            continue
        if isinstance(kv, Tensor):
            src_ts.append(kv)
        elif isinstance(kv, (list, tuple)):
            src_ts.extend(x for x in kv if isinstance(x, Tensor))
    if op_name.startswith("_foreach_") and len(d_list) > 1:
        d_lays = [(t, _tensor_layout_v80(t)) for t in d_list if isinstance(t, Tensor)]

        def _is_prot(t: Tensor) -> bool:
            if t.numel() <= 0:
                return bool(taint.has_protected_storage(t, is_fake))
            b, h1, _ = taint.inspect_tensor(t)
            return bool(h1 or (b is not None and b[1] in (0, 1, 2, 12)))

        for i, (di, li) in enumerate(d_lays):
            if li is None:
                continue
            for j in range(i + 1, len(d_lays)):
                dj, lj = d_lays[j]
                if lj is not None and li[0] == lj[0] and _layouts_overlap_v80(li[1], lj[1]):
                    if _is_prot(di) or _is_prot(dj):
                        taint.fail("Dynamic lm_head weight/bias dtype/readout bypass: overlapping _foreach_ dsts")
            for sl in s_lists:
                for j, sj in enumerate(sl):
                    if j == i or not isinstance(sj, Tensor):
                        continue
                    lj = _tensor_layout_v80(sj)
                    if lj is not None and li[0] == lj[0] and _layouts_overlap_v80(li[1], lj[1]):
                        if _is_prot(di) or _is_prot(sj):
                            taint.fail("Dynamic lm_head weight/bias dtype/readout bypass: overlapping _foreach_ alias")
    for st in src_ts:
        if st.numel() <= 0:
            continue
        sbest, _, _ = taint.inspect_tensor(st)
        if sbest is None:
            continue
        if sbest[1] == 2:
            taint.fail_cast(sbest[0], st.dtype, "consumed during forward pass")
        if sbest[1] in (0, 1, 12) and st.dtype != sbest[0] and op_name not in _BIT_COPY_OPS:
            taint.fail_cast(sbest[0], st.dtype)
        if sbest[1] in (8, 11) and op_name in _NUM_CONVERT_OPS:
            if any(
                wt.numel() > 0 and (wt.dtype != st.dtype or (sbest[1] == 11 and wt.dtype.is_floating_point))
                for wt in cands
            ):
                taint.fail_cast(sbest[0], st.dtype, "meta reconstruction")
        if sbest[1] == 11 and st.dtype.is_floating_point:
            taint.fail_cast(sbest[0], st.dtype, "meta reconstruction")


def _op_meta_v80(func: Any) -> tuple[str, bool, bool, bool, frozenset[int], frozenset[str], dict[str, int]]:
    meta = _OP_META_CACHE.get(func)
    if meta is not None:
        return meta
    full_name = func._schema.name
    ns, op_name = full_name.split("::", 1) if "::" in full_name else ("", full_name)
    schema_args = func._schema.arguments
    mut_idx = frozenset(i for i, a in enumerate(schema_args) if a.alias_info is not None and a.alias_info.is_write)
    mut_kw = frozenset(a.name for a in schema_args if a.alias_info is not None and a.alias_info.is_write)
    kw_pos_map = {a.name: i for i, a in enumerate(schema_args)}
    is_view = (not mut_idx) and (not mut_kw) and (ns == "prim" or op_name in _VIEW_OPS)
    meta = (op_name, is_view, op_name in _INDEX_READ_OPS, op_name in ("_to_copy", "to"), mut_idx, mut_kw, kw_pos_map)
    _OP_META_CACHE[func] = meta
    return meta


def _is_fin_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and (not isinstance(v, bool)) and math.isfinite(float(v))


def _safe_ver_v80(t: Tensor) -> int:
    return -1 if t.is_inference() else int(t._version)


def _round_to_dtype_v80(v: float, dt: torch.dtype) -> float:
    """Pure-Python IEEE-754/BF16 target-dtype rounding (0 allocations, 0 host syncs)."""
    if not math.isfinite(v):
        return float("nan")
    if dt == torch.float64:
        return v
    if dt == torch.bool:
        return 1.0 if v != 0.0 else 0.0
    if not dt.is_floating_point:
        return float(int(v))
    try:
        if dt == torch.float16:
            return float(struct.unpack("!e", struct.pack("!e", v))[0])
        if dt == torch.float32:
            return float(struct.unpack("!f", struct.pack("!f", v))[0])
        if dt == torch.bfloat16:
            b = struct.unpack("!I", struct.pack("!f", v))[0]
            b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
            return float(struct.unpack("!f", struct.pack("!I", b))[0])
    except OverflowError:
        return float("inf")
    return v


def _fill_kind_for_dt_v80(v: Any, dt: torch.dtype) -> int:
    if isinstance(v, bool):
        return 1 if v else 0
    if not _is_fin_num(v):
        return -1
    rv = _round_to_dtype_v80(float(v), dt)
    return -1 if not math.isfinite(rv) else (0 if rv == 0.0 else (1 if rv == 1.0 else 4))


def _is_lossless_val_cast_v80(src_dt: torch.dtype, dst_dt: torch.dtype) -> bool:
    if src_dt == dst_dt:
        return True
    if src_dt in (torch.float16, torch.bfloat16) and dst_dt in (torch.float32, torch.float64):
        return True
    return src_dt == torch.float32 and dst_dt == torch.float64


def _mul_iv_v80(lo: float, hi: float, olo: float, ohi: float) -> tuple[float, float]:
    """Sound product of ``[lo, hi]`` with a finite strictly nonzero interval ``[olo, ohi]``."""
    inf = float("inf")
    if not (math.isfinite(olo) and math.isfinite(ohi) and (olo > 0.0 or ohi < 0.0)):
        return -inf, inf
    if ohi < 0.0:
        rl, rh = _mul_iv_v80(lo, hi, -ohi, -olo)
        return -rh, -rl
    if math.isfinite(lo) and math.isfinite(hi):
        ps = (lo * olo, lo * ohi, hi * olo, hi * ohi)
        return min(ps), max(ps)
    nlo = (lo * olo if lo >= 0.0 else lo * ohi) if math.isfinite(lo) else -inf
    nhi = (hi * ohi if hi >= 0.0 else hi * olo) if math.isfinite(hi) else inf
    return nlo, nhi


def _is_tag1_op_allowed_v80(
    op_name: str, arg_idx: int, t: Tensor, args: tuple[Any, ...], kw: dict[str, Any], n_readout_dep_args: int, *,
    is_zero_t: Callable[[Tensor], bool] | None = None, is_one_t: Callable[[Tensor], bool] | None = None,
    is_nz_t: Callable[[Tensor], bool] | None = None,
    get_interval: Callable[[Tensor], tuple[float, float]] | None = None,
) -> bool:
    """Strict allowlist + cancellation/finite-scalar/certified-scale/copy-broadcast/softmax guards for tag=1."""
    if op_name not in _TAG1_PRESERVE_OPS or (op_name in _PARTIAL_WRITE_OPS and arg_idx != 0):
        return False
    if op_name in ("copy_", "copy", "_foreach_copy_") and arg_idx == 1 and args:
        if isinstance(args[0], Tensor) and args[0].numel() != t.numel():
            return False
    if op_name in _BIN_ARITH_OPS:
        if n_readout_dep_args >= 2 or not _is_fin_num(kw.get("alpha", 1)):
            return False
        alpha = float(kw.get("alpha", 1))
        if op_name in ("add", "add_", "sub", "sub_", "rsub") and len(args) >= 2 and arg_idx in (0, 1):
            other = args[1 - arg_idx]
            if isinstance(other, (int, float)) and not _is_fin_num(other):
                return False
            if (op_name != "rsub" and arg_idx == 1 and alpha == 0.0) or (
                op_name == "rsub" and arg_idx == 0 and alpha == 0.0
            ):
                return False
        if op_name in ("div", "div_", "true_divide", "true_divide_", "mul", "mul_"):
            is_div = op_name in ("div", "div_", "true_divide", "true_divide_")
            if (is_div and arg_idx != 0) or len(args) < 2 or arg_idx not in (0, 1):
                return False
            other = args[1] if is_div else args[1 - arg_idx]
            if isinstance(other, (int, float)):
                return _is_fin_num(other) and float(other) != 0.0
            if not isinstance(other, Tensor) or other.dtype == torch.bool or other.numel() <= 0:
                return False
            if is_zero_t is not None and is_zero_t(other):
                return False
            if (is_one_t is not None and is_one_t(other)) or (is_nz_t is not None and is_nz_t(other)):
                return True
            if get_interval is not None:
                o_lo, o_hi = get_interval(other)
                if o_lo > 0.0 or o_hi < 0.0:
                    return True
            return False
    if op_name in _CLAMP_OPS:
        if op_name in ("clamp", "clamp_"):
            lo = kw.get("min", args[1] if len(args) > 1 else None)
            hi = kw.get("max", args[2] if len(args) > 2 else None)
            if (lo is not None and not _is_fin_num(lo)) or (hi is not None and not _is_fin_num(hi)):
                return False
            if lo is not None and hi is not None and float(lo) >= float(hi):
                return False
        elif len(args) < 2 or not _is_fin_num(args[1]):
            return False
    if op_name in _SOFTMAX_OPS:
        dim = kw.get("dim", args[1] if len(args) > 1 else -1)
        if isinstance(dim, int) and t.ndim > 0:
            d_n = dim + t.ndim if dim < 0 else dim
            if 0 <= d_n < t.ndim and (t.shape[d_n] <= 1 or t.stride()[d_n] == 0):
                return False
    return True
