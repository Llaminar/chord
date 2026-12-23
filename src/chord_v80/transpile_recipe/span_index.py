# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Virtual-address byte-interval index, exact strided overlap geometry, & module-DAG validators."""

from __future__ import annotations

import math
from bisect import bisect_left
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "_AddrSpanTableV80", "_assert_unique_target_paths_v80", "_clipped_byte_segments_v80",
    "_collect_step_storages_v80", "_indexed_mut_payload_bytes_v80", "_layout_contained_in_v80",
    "_layouts_overlap_v80", "_normalize_strided_v80", "_spans_overlap_v80", "_tensor_byte_span_v80",
    "_tensor_layout_v80", "_tensor_storage_key_v80", "_validate_and_measure_backbone_static_v80",
    "_walk_module_graph_checked_v80",
]

_LayoutT = tuple[int, int, int, tuple[int, ...], tuple[int, ...], int, bool]


def _tensor_storage_key_v80(t: Tensor) -> tuple[str, int]:
    """Stable storage identity key (FakeMode-safe without calling real data pointers on FakeTensors)."""
    stor = t.untyped_storage()
    if _is_fake_mode_active():
        return ("fake", id(stor))
    ptr = int(stor.data_ptr())
    return (str(t.device), ptr) if ptr != 0 else ("storage", id(stor))


def _tensor_byte_span_v80(t: Tensor) -> tuple[str, int, int] | None:
    """Return ``(device_str, lo_ptr, hi_ptr)`` occupied virtual-address byte interval (None in FakeMode)."""
    if _is_fake_mode_active() or t.numel() <= 0:
        return None
    ptr = int(t.data_ptr())
    if ptr == 0:
        return None
    eb = t.element_size()
    lo_off = sum((s - 1) * st for s, st in zip(t.shape, t.stride(), strict=True) if st < 0)
    hi_off = sum((s - 1) * st for s, st in zip(t.shape, t.stride(), strict=True) if st > 0) + 1
    return (str(t.device), ptr + lo_off * eb, ptr + hi_off * eb)


def _spans_overlap_v80(span: tuple[str, int, int] | None, existing: list[tuple[str, int, int]]) -> bool:
    if span is None:
        return False
    dev, lo, hi = span
    return any(ed == dev and lo < ehi and elo < hi for ed, elo, ehi in existing)


def _tensor_layout_v80(t: Tensor) -> tuple[str, _LayoutT] | None:
    """Return ``(dev_str, (lo, hi, ptr, shape, stride, elem_size, is_dense))`` for real & FakeTensors."""
    if t.numel() <= 0:
        return None
    eb = t.element_size()
    if _is_fake_mode_active() or t.device.type == "meta" or int(t.data_ptr()) == 0:
        dev = f"fake:{t.device}:{id(t.untyped_storage())}"
        ptr = int(t.storage_offset()) * eb
    else:
        ptr = int(t.data_ptr())
        dev = str(t.device)
    if t.is_contiguous():
        return dev, (ptr, ptr + t.numel() * eb, ptr, (), (), eb, True)
    shape = tuple(int(s) for s in t.shape)
    stride = tuple(int(st) for st in t.stride())
    lo_off = sum((s - 1) * st for s, st in zip(shape, stride, strict=True) if st < 0)
    hi_off = sum((s - 1) * st for s, st in zip(shape, stride, strict=True) if st > 0) + 1
    lo, hi = ptr + lo_off * eb, ptr + hi_off * eb
    pos_dims = sorted(
        ((s, abs(st)) for s, st in zip(shape, stride, strict=True) if s > 1 and st != 0),
        key=lambda p: p[1],
    )
    run = 1
    is_dense = True
    for s, ast in pos_dims:
        if ast > run:
            is_dense = False
            break
        run = (s - 1) * ast + run
    return dev, (lo, hi, ptr, shape, stride, eb, is_dense)


def _normalize_strided_v80(layout: _LayoutT) -> tuple[int, int, list[tuple[int, int]]]:
    """Normalize layout to ``(base_byte, block_bytes, outer_dims_desc)`` with all byte strides > 0."""
    lo, hi, ptr, shape, stride, eb, is_dense = layout
    if is_dense:
        return lo, hi - lo, []
    base = ptr
    pos_dims: list[tuple[int, int]] = []
    for s, st in zip(shape, stride, strict=True):
        if s <= 1 or st == 0:
            continue
        b_st = st * eb
        if b_st < 0:
            base += (s - 1) * b_st
            b_st = -b_st
        pos_dims.append((s, b_st))
    pos_dims.sort(key=lambda pair: pair[1])
    block = eb
    rem: list[tuple[int, int]] = []
    for s, b_st in pos_dims:
        if (not rem) and b_st <= block:
            block = (s - 1) * b_st + block
        else:
            rem.append((s, b_st))
    rem.sort(key=lambda pair: pair[1], reverse=True)
    return base, block, rem


def _clipped_byte_segments_v80(
    base: int, block: int, rem: list[tuple[int, int]], win_lo: int, win_hi: int
) -> list[tuple[int, int]] | None:
    """Compute exact sorted disjoint occupied byte intervals intersecting ``[win_lo, win_hi)``."""
    if not rem:
        return [(base, base + block)] if (base < win_hi and base + block > win_lo) else []
    n_rem = len(rem)
    suf_ext = [0] * n_rem
    acc = block
    for i in range(n_rem - 1, -1, -1):
        suf_ext[i] = acc
        acc += (rem[i][0] - 1) * rem[i][1]
    offs = [base]
    for i, (s, b_st) in enumerate(rem):
        ext = suf_ext[i]
        nxt: list[int] = []
        for o in offs:
            k0 = max(0, (win_lo - o - ext + b_st) // b_st)
            k1 = min(s - 1, (win_hi - 1 - o) // b_st)
            if k0 <= k1:
                if len(nxt) + (k1 - k0 + 1) > 65536:
                    return None
                nxt.extend(o + k * b_st for k in range(k0, k1 + 1))
        offs = nxt
        if not offs:
            return []
    offs.sort()
    merged: list[tuple[int, int]] = []
    c0, c1 = offs[0], offs[0] + block
    for o in offs[1:]:
        if o <= c1:
            if o + block > c1:
                c1 = o + block
        else:
            merged.append((c0, c1))
            c0, c1 = o, o + block
    merged.append((c0, c1))
    return merged


def _layouts_overlap_v80(lay_a: _LayoutT, lay_b: _LayoutT) -> bool:
    """Exact virtual-address element-byte overlap test (O(1) dense/periodic, window-clipped 2-pointer, fail-closed)."""
    if lay_a[0] >= lay_b[1] or lay_b[0] >= lay_a[1]:
        return False
    if lay_a[6] and lay_b[6]:
        return True
    win_lo = lay_a[0] if lay_a[0] > lay_b[0] else lay_b[0]
    win_hi = lay_a[1] if lay_a[1] < lay_b[1] else lay_b[1]
    base_a, blk_a, rem_a = _normalize_strided_v80(lay_a)
    base_b, blk_b, rem_b = _normalize_strided_v80(lay_b)
    # O(1) exact analytical check for same-stride 1D periodic layouts (any segment count!)
    if len(rem_a) == 1 and len(rem_b) == 1 and rem_a[0][1] == rem_b[0][1]:
        sa, stride_s = rem_a[0]
        sb = rem_b[0][0]
        ka0 = max(0, (win_lo - base_a - blk_a + stride_s) // stride_s)
        ka1 = min(sa - 1, (win_hi - 1 - base_a) // stride_s)
        kb0 = max(0, (win_lo - base_b - blk_b + stride_s) // stride_s)
        kb1 = min(sb - 1, (win_hi - 1 - base_b) // stride_s)
        if ka0 > ka1 or kb0 > kb1:
            return False
        m_lo, m_hi = ka0 - kb1, ka1 - kb0
        m_est = (base_b - base_a) // stride_s
        for cand in (m_est, m_est + 1):
            m = min(m_hi, max(m_lo, cand))
            diff = (base_a - base_b) + m * stride_s
            if diff < blk_b and -diff < blk_a:
                return True
        return False
    segs_a = _clipped_byte_segments_v80(base_a, blk_a, rem_a, win_lo, win_hi)
    segs_b = _clipped_byte_segments_v80(base_b, blk_b, rem_b, win_lo, win_hi)
    if segs_a is None or segs_b is None:
        raise ValueError(
            "Indeterminate strided memory overlap exceeds exact verification budget; refusing uncertified ledger"
        )
    i = j = 0
    na, nb = len(segs_a), len(segs_b)
    while i < na and j < nb:
        a0, a1 = segs_a[i]
        b0, b1 = segs_b[j]
        if a0 < b1 and b0 < a1:
            return True
        if a1 <= b1:
            i += 1
        else:
            j += 1
    return False


def _layout_contained_in_v80(sub_lay: _LayoutT, sup_lay: _LayoutT) -> bool:
    """Exact occupied-byte containment test: True iff every occupied byte of ``sub_lay`` lies in ``sup_lay``."""
    if sub_lay[0] < sup_lay[0] or sub_lay[1] > sup_lay[1]:
        return False
    if sup_lay[6]:
        return True
    base_a, blk_a, rem_a = _normalize_strided_v80(sub_lay)
    base_b, blk_b, rem_b = _normalize_strided_v80(sup_lay)
    segs_a = _clipped_byte_segments_v80(base_a, blk_a, rem_a, sub_lay[0], sub_lay[1])
    segs_b = _clipped_byte_segments_v80(base_b, blk_b, rem_b, sub_lay[0], sub_lay[1])
    if segs_a is None or segs_b is None:
        return False
    j = 0
    nb = len(segs_b)
    for a0, a1 in segs_a:
        while j < nb and segs_b[j][1] <= a0:
            j += 1
        if j >= nb or segs_b[j][0] > a0 or segs_b[j][1] < a1:
            return False
    return True


def _indexed_mut_payload_bytes_v80(
    op_name: str, dst: Tensor, args: tuple[Any, ...], is_overwrite: bool = True
) -> int:
    """Exact logical destination payload bytes touched by full or partial indexed in-place mutations."""
    eb = dst.element_size()
    full_b = dst.numel() * eb
    if op_name in ("index_copy_", "index_add_") and len(args) >= 4 and isinstance(args[3], Tensor):
        n_b = args[3].numel() * eb
        return min(full_b, n_b) if is_overwrite else n_b
    if op_name in ("scatter_", "scatter_add_", "scatter_reduce_") and len(args) >= 3 and isinstance(args[2], Tensor):
        n_b = args[2].numel() * eb
        return min(full_b, n_b) if is_overwrite else n_b
    if op_name == "put_" and len(args) >= 2 and isinstance(args[1], Tensor):
        n_b = args[1].numel() * eb
        return min(full_b, n_b) if is_overwrite else n_b
    if op_name == "index_fill_" and len(args) >= 3 and isinstance(args[1], int) and isinstance(args[2], Tensor):
        if dst.ndim == 0:
            return full_b if args[2].numel() > 0 else 0
        dim_sz = max(1, int(dst.shape[int(args[1])]))
        return min(full_b, args[2].numel() * (dst.numel() // dim_sz) * eb)
    if op_name in ("masked_fill_", "masked_scatter_") and len(args) >= 2 and isinstance(args[1], Tensor):
        mask = args[1]
        if _is_fake_mode_active() or dst.device.type != "cpu" or mask.device.type != "cpu":
            return full_b
        return int(mask.expand(dst.shape).count_nonzero().item()) * eb
    if op_name in ("index_put_", "_index_put_impl_") and len(args) >= 3 and isinstance(args[1], (list, tuple)):
        idx_list = args[1]
        idx_ts = [x for x in idx_list if isinstance(x, Tensor)]
        if idx_ts:
            bool_ts = [x for x in idx_ts if x.dtype == torch.bool]
            if bool_ts:
                if _is_fake_mode_active() or dst.device.type != "cpu" or any(x.device.type != "cpu" for x in bool_ts):
                    return full_b
                exp_idx: list[Tensor | None] = []
                for x in idx_list:
                    if isinstance(x, Tensor) and x.dtype == torch.bool:
                        if x.ndim == 0:
                            if len(idx_ts) == 1 and not bool(x.item()):
                                return 0
                            continue
                        exp_idx.extend(x.nonzero(as_tuple=True))
                    else:
                        exp_idx.append(x)
                idx_list = exp_idx
                idx_ts = [x for x in idx_list if isinstance(x, Tensor)]
            bshape = torch.broadcast_shapes(*(x.shape for x in idx_ts)) if idx_ts else ()
            unindexed = math.prod(
                int(s) for d, s in enumerate(dst.shape) if d >= len(idx_list) or idx_list[d] is None
            )
            n_b = math.prod(bshape) * unindexed * eb
            return min(full_b, n_b) if is_overwrite else n_b
    return full_b


class _AddrSpanTableV80:
    """Virtual-address interval index per device (independent of storage base!) with exact strided overlap."""

    def __init__(self) -> None:
        self._by_dev: dict[str, list[tuple[int, int, _LayoutT, Any]]] = {}
        self._sorted: dict[str, tuple[list[int], list[int], list[tuple[int, int, _LayoutT, Any]]]] = {}
        self._tracked_objs: dict[int, tuple[Any, Any]] = {}
        self.owner_module: nn.Module | None = None
        self.aux_cache_tbl: _AddrSpanTableV80 | None = None
        self.vocab_size: int | None = None

    def track_object(self, t: Tensor, payload: Any = True) -> None:
        """Track a registered Tensor object by identity so empty-to-nonempty storage resizes stay indexed."""
        self._tracked_objs[id(t)] = (t, payload)

    def sync_tracked_tensor(self, t: Tensor) -> tuple[Any, tuple[str, _LayoutT] | None] | None:
        """If ``t`` is a tracked registered tensor resized/reallocated, index it and return ``(payload, info)``."""
        if t.numel() <= 0:
            return None
        rec = self._tracked_objs.get(id(t))
        if rec is None or rec[0] is not t or self.contains_tensor(t):
            return None
        self.add(t, rec[1])
        return rec[1], _tensor_layout_v80(t)

    def add(self, t: Tensor, payload: Any = True) -> None:
        info = _tensor_layout_v80(t)
        if info is None:
            return
        dev, lay = info
        self._by_dev.setdefault(dev, []).append((lay[0], lay[1], lay, payload))
        self._sorted.pop(dev, None)

    def contains_tensor(self, t: Tensor, expected_payload: Any = None) -> bool:
        """Exact full-span containment test (and optional payload/dtype equality) for trusted step-ID tensors."""
        info = _tensor_layout_v80(t)
        if info is None:
            return False
        dev, lay = info
        idx = self._ensure_dev(dev)
        if idx is None:
            return False
        los, pref_hi, items = idx
        pos = bisect_left(los, lay[1])
        if pos == 0 or pref_hi[pos - 1] <= lay[0]:
            return False
        for k in range(pos - 1, -1, -1):
            if pref_hi[k] <= lay[0]:
                break
            entry = items[k]
            if (
                entry[1] >= lay[1]
                and entry[0] <= lay[0]
                and (expected_payload is None or entry[3] == expected_payload)
                and _layout_contained_in_v80(lay, entry[2])
            ):
                return True
        return False

    def _set_dev(self, dev: str, entries: list[tuple[int, int, _LayoutT, Any]]) -> None:
        if entries:
            self._by_dev[dev] = entries
        else:
            self._by_dev.pop(dev, None)
        self._sorted.pop(dev, None)

    def evict_overlapping(self, t: Tensor, *, split_dense: bool = False) -> None:
        """Remove or subtract ``t`` from indexed spans (``split_dense`` keeps untouched dense prefix/suffix)."""
        info = _tensor_layout_v80(t)
        if info is None or info[0] not in self._by_dev:
            return
        dev, lay = info
        w0, w1 = lay[0], lay[1]
        out: list[tuple[int, int, _LayoutT, Any]] = []
        changed = False
        for e in self._by_dev[dev]:
            if not (e[0] < w1 and w0 < e[1] and _layouts_overlap_v80(lay, e[2])):
                out.append(e)
                continue
            changed = True
            if split_dense and e[2][6] and lay[6]:
                eb = e[2][5]
                if e[0] < w0:
                    out.append((e[0], w0, (e[0], w0, e[0], (), (), eb, True), e[3]))
                if w1 < e[1]:
                    out.append((w1, e[1], (w1, e[1], w1, (), (), eb, True), e[3]))
        if changed:
            self._set_dev(dev, out)

    def has_range_overlap(self, dev: str, lo: int, hi: int) -> bool:
        return any(e[0] < hi and lo < e[1] for e in self._by_dev.get(dev, ()))

    def relocate_range(self, dev: str, pre_lo: int, pre_hi: int, delta: int, new_nb: int) -> None:
        """Shift surviving spans in ``[pre_lo, pre_hi)`` by ``delta`` and clip to ``new_nb``."""
        raw = self._by_dev.get(dev)
        if not raw:
            return
        post_lo, post_hi = pre_lo + delta, pre_lo + delta + new_nb
        out: list[tuple[int, int, _LayoutT, Any]] = []
        changed = False
        for e in raw:
            if e[0] >= pre_lo and e[1] <= pre_hi:
                changed = True
                n0, n1 = e[0] + delta, min(e[1] + delta, post_hi)
                if n0 < n1 and n0 >= post_lo:
                    el = e[2]
                    nl = (n0, n1, n0, (), (), el[5], True) if el[6] else (n0, n1, el[2] + delta, *el[3:])
                    out.append((n0, n1, nl, e[3]))
            else:
                out.append(e)
        if changed:
            self._set_dev(dev, out)

    def _ensure_dev(self, dev: str) -> tuple[list[int], list[int], list[tuple[int, int, _LayoutT, Any]]] | None:
        cached = self._sorted.get(dev)
        if cached is not None:
            return cached
        raw = self._by_dev.get(dev)
        if not raw:
            return None
        raw.sort(key=lambda item: item[0])
        los = [item[0] for item in raw]
        pref_hi: list[int] = []
        mhi = -1
        for item in raw:
            if item[1] > mhi:
                mhi = item[1]
            pref_hi.append(mhi)
        res = (los, pref_hi, raw)
        self._sorted[dev] = res
        return res

    def overlaps_layout(self, dev: str, lay: _LayoutT) -> bool:
        idx = self._ensure_dev(dev)
        if idx is None:
            return False
        los, pref_hi, items = idx
        pos = bisect_left(los, lay[1])
        if pos == 0 or pref_hi[pos - 1] <= lay[0]:
            return False
        for k in range(pos - 1, -1, -1):
            if pref_hi[k] <= lay[0]:
                break
            entry = items[k]
            if entry[1] > lay[0] and _layouts_overlap_v80(lay, entry[2]):
                return True
        return False

    def overlaps_tensor(self, t: Tensor) -> bool:
        info = _tensor_layout_v80(t)
        return info is not None and self.overlaps_layout(info[0], info[1])

    def iter_real_entries(self) -> list[tuple[str, _LayoutT, Any]]:
        return [(dev, item[2], item[3]) for dev, items in self._by_dev.items() for item in items]

    def dev_bounds(self) -> dict[str, tuple[int, int]]:
        bounds: dict[str, tuple[int, int]] = {}
        for dev in self._by_dev:
            idx = self._ensure_dev(dev)
            if idx is not None:
                bounds[dev] = (idx[0][0], idx[1][-1])
        return bounds


def _assert_unique_target_paths_v80(model: nn.Module, target_mod_ids: set[int]) -> None:
    """Count distinct root-to-target DAG paths in O(V+E) via Kahn topo-order (catches shared ancestors & cycles!)."""
    nodes: dict[int, nn.Module] = {id(model): model}
    adj: dict[int, list[int]] = {}
    indeg: dict[int, int] = {id(model): 0}
    bfs = [model]
    for mod in bfs:
        mid = id(mod)
        edges: list[int] = []
        for ch in mod._modules.values():
            if ch is not None:
                cid = id(ch)
                edges.append(cid)
                indeg[cid] = indeg.get(cid, 0) + 1
                if cid not in nodes:
                    nodes[cid] = ch
                    bfs.append(ch)
        adj[mid] = edges
    paths: dict[int, int] = {id(model): 1}
    ready = [nid for nid, deg in indeg.items() if deg == 0]
    processed = 0
    while ready:
        u = ready.pop()
        processed += 1
        pu = paths.get(u, 0)
        for v in adj.get(u, ()):
            paths[v] = min(2, paths.get(v, 0) + pu)
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    if processed < len(nodes):
        raise ValueError("Cyclic nn.Module graph detected in model; refusing unbounded traversal")
    for tid in target_mod_ids:
        if paths.get(tid, 0) > 1:
            raise ValueError(
                "Value-Hadamard target module reachable via multiple registration paths; refusing in-place rotation"
            )


def _walk_module_graph_checked_v80(roots: list[nn.Module], *, skip_ids: set[int] | None = None) -> int:
    """Traverse module DAG with full sibling/alias multiplicity while rejecting ancestor cycles."""
    total = 0
    skip = skip_ids if skip_ids is not None else set()
    ancestors: set[int] = set()
    stack: list[tuple[nn.Module, bool]] = [(r, False) for r in reversed(roots) if id(r) not in skip]
    while stack:
        mod, exiting = stack.pop()
        mid = id(mod)
        if exiting:
            ancestors.remove(mid)
            continue
        if mid in ancestors:
            raise ValueError("Cyclic nn.Module graph detected in model; refusing unbounded traversal")
        ancestors.add(mid)
        stack.append((mod, True))
        for t in (*mod._parameters.values(), *mod._buffers.values()):
            if t is not None:
                total += t.numel() * t.element_size()
        children = [ch for ch in mod._modules.values() if ch is not None and id(ch) not in skip]
        for ch in reversed(children):
            stack.append((ch, False))
    return total


def _validate_and_measure_backbone_static_v80(model: nn.Module, fallback: int) -> int:
    """Validate FULL model graph acyclicity (from root) & sum static non-embed/non-LM backbone bytes."""
    _walk_module_graph_checked_v80([model])
    inner = getattr(model, "model", model)
    m_layers = getattr(inner, "layers", None)
    if m_layers is None or len(m_layers) == 0:
        return fallback
    for idx, lyr in enumerate(m_layers):
        if not isinstance(lyr, nn.Module):
            raise ValueError(f"model.layers[{idx}] must be an nn.Module instance, got {type(lyr).__name__}")
    skip_ids: set[int] = set()
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module):
        skip_ids.add(id(lm_head))
    emb_mod = getattr(inner, "embed_tokens", None)
    if isinstance(emb_mod, nn.Module):
        skip_ids.add(id(emb_mod))
    total = _walk_module_graph_checked_v80([model], skip_ids=skip_ids)
    return total if total > 0 else fallback


def _collect_step_storages_v80(
    model: nn.Module,
    cache: Any,
) -> tuple[_AddrSpanTableV80, _AddrSpanTableV80, _AddrSpanTableV80, _AddrSpanTableV80, list[Any]]:
    """Collect virtual-address interval tables for backbone, KV buffers, embed_tokens, & primary lm_head."""
    bb_tbl = _AddrSpanTableV80()
    kv_tbl = _AddrSpanTableV80()
    emb_tbl = _AddrSpanTableV80()
    lm_tbl = _AddrSpanTableV80()
    keep_alive: list[Any] = []

    def _add(t: Any, tbl: _AddrSpanTableV80, payload: Any = True) -> None:
        if isinstance(t, Tensor):
            tbl.track_object(t, payload)
            if t.numel() > 0:
                keep_alive.append(t.untyped_storage())
                tbl.add(t, payload)

    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        if isinstance(lm_head, nn.Module):
            lm_tbl.owner_module = lm_head
        w_lm = getattr(lm_head, "weight", None)
        if isinstance(w_lm, Tensor):
            _add(w_lm, lm_tbl, (w_lm.dtype, 0))
            if w_lm.ndim >= 2:
                lm_tbl.vocab_size = int(w_lm.shape[0])
        b_lm = getattr(lm_head, "bias", None)
        if isinstance(b_lm, Tensor):
            _add(b_lm, lm_tbl, (b_lm.dtype, 12))

    inner = getattr(model, "model", model)
    emb_mod = getattr(inner, "embed_tokens", None)
    if emb_mod is not None:
        _add(getattr(emb_mod, "weight", None), emb_tbl)

    seen_mods: set[int] = set()
    stack: list[nn.Module] = [model]
    while stack:
        mod = stack.pop()
        mid = id(mod)
        if mid in seen_mods:
            continue
        seen_mods.add(mid)
        for t in (*mod._parameters.values(), *mod._buffers.values()):
            if isinstance(t, Tensor):
                _add(t, bb_tbl)
        for ch in mod._modules.values():
            if ch is not None:
                stack.append(ch)

    if cache is not None:
        c_layers = getattr(cache, "layers", None)
        if isinstance(c_layers, (list, tuple)):
            aux_kv = _AddrSpanTableV80()
            for cl in c_layers:
                for attr in ("k_buf", "v_buf", "keys", "values"):
                    _add(getattr(cl, attr, None), kv_tbl)
                for attr in ("counts", "k_min", "k_max", "k_mean", "v_sum", "radius", "is_exact_const", "c_cent_hi"):
                    _add(getattr(cl, attr, None), aux_kv)
            kv_tbl.aux_cache_tbl = aux_kv
        for attr in ("keys", "values", "key_cache", "value_cache", "k_cache", "v_cache"):
            seq = getattr(cache, attr, None)
            if isinstance(seq, (list, tuple)):
                for item in seq:
                    _add(item, kv_tbl)

    return bb_tbl, kv_tbl, emb_tbl, lm_tbl, keep_alive
