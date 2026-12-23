# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Persistent virtual-address LM provenance tracker with erasure, intervals, & storage relocation."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any, NoReturn

import torch
from torch import Tensor

from chord_v80.transpile_recipe.const_and_intervals import (
    _ConstTablesV80,
    _IntervalTableV80,
    _is_tag1_op_allowed_v80,
    _next_clamp_interval_v80,
)
from chord_v80.transpile_recipe.op_rules import (
    _BIT_COPY_OPS,
    _INDEX_READ_OPS,
    _LM_PROJ_OPS,
    _NONFLOAT_META_OPS,
    _TAG_PRIO,
    _eval_tag_coverage_v80,
    _has_broadcast_stride_v80,
    _is_injective_layout_v80,
    _is_lm_weight_role_v80,
    _is_lossless_int_cast_v80,
    _is_zero_weighted_src_v80,
    _layout_covered_by_union_v80,
    _validate_pre_mut_v80,
)
from chord_v80.transpile_recipe.span_index import (
    _AddrSpanTableV80,
    _layout_contained_in_v80,
    _layouts_overlap_v80,
    _LayoutT,
    _tensor_layout_v80,
)

__all__ = ["_TaintStateV80", "_is_lossless_int_cast_v80", "_is_zero_weighted_src_v80", "_layout_covered_by_union_v80"]

_EntryT = tuple[_LayoutT, torch.dtype, int, int, Any, torch.dtype, bool]
_PURE_COPY_OPS: frozenset[str] = frozenset({"clone", "contiguous", "copy_", "copy", "_foreach_copy_", "_to_copy", "to"})
_BIAS_ADD_OPS: frozenset[str] = frozenset({
    "add", "add_", "sub", "sub_", "rsub", "addmm", "addmm_", "baddbmm", "baddbmm_",
    "addmv", "addmv_", "linear", "_addmm_activation",
})


def _unpack_lm_payload(payload: Any) -> tuple[torch.dtype, int]:
    if isinstance(payload, tuple) and len(payload) == 2:
        return payload[0], int(payload[1])
    return payload, 0


class _TaintStateV80:
    """Session-persistent LM provenance store with weakref GC eviction for both real & FakeTensor storages."""

    def __init__(
        self,
        lm_tbl: _AddrSpanTableV80,
        session_lm_taint: dict[str, Any] | None,
        expand_bound: Callable[[str, int, int], None],
    ) -> None:
        self._lm_tbl = lm_tbl
        self._expand_bound = expand_bound
        self._sess: dict[str, Any] = session_lm_taint if session_lm_taint is not None else {}
        self.cur_gen: int = int(self._sess.get("_gen", 0)) + 1
        self._sess["_gen"] = self.cur_gen
        self._dyn_real: dict[str, list[_EntryT]] = self._sess.setdefault("_real", {})
        self._pin: list[Any] = self._sess.setdefault("_pin", [])
        self._pin_ids: set[int] = self._sess.setdefault("_pin_ids", set())
        self._const = _ConstTablesV80(self._sess)
        self._intervals = _IntervalTableV80()
        self._mf_annih: dict[tuple[str, _LayoutT], list[_LayoutT]] = {}
        for dev, lay, payload in lm_tbl.iter_real_entries():
            dt, ptag = _unpack_lm_payload(payload)
            self.seed_primary_layout(dev, lay, dt, tag=ptag)
        for dev, entries in self._dyn_real.items():
            for e in entries:
                if e[4] is None or e[4]() is not None:
                    self._expand_bound(dev, e[0][0], e[0][1])

    def fail(self, msg: str) -> NoReturn:
        self._sess["_failed"] = msg
        raise ValueError(msg)

    def fail_cast(self, orig_dt: torch.dtype, cur_dt: torch.dtype, reason: str = "detected") -> NoReturn:
        msg = f"Dynamic lm_head weight/bias dtype cast ({orig_dt} -> {cur_dt}) {reason}; unsupported"
        self.fail(msg)

    def check_failed(self) -> None:
        err = self._sess.get("_failed")
        if err is not None:
            raise ValueError(err)

    def get_clamp_bounds(self, t: Tensor) -> tuple[float, float]:
        return self._intervals.get(t)

    def set_clamp_bounds(self, t: Tensor, lo: float, hi: float, *, is_fake: bool = False) -> None:
        self._intervals.set(t, lo, hi, is_fake=is_fake)

    def clear_clamp_bounds(self, t: Tensor) -> None:
        self._intervals.clear_overlapping(t)

    def is_zero_tensor(self, t: Tensor) -> bool:
        return self._const.is_zero(t)

    def is_one_tensor(self, t: Tensor) -> bool:
        return self._const.is_one(t)

    def is_nonzero_tensor(self, t: Tensor) -> bool:
        return self._const.is_nonzero(t)

    def is_const_tensor(self, t: Tensor) -> bool:
        return self._const.is_const(t)

    def update_const_tables(
        self, op_name: str, args: tuple[Any, ...], kw: dict[str, Any], out_ts: list[Tensor],
        mut_pos_ts: list[Tensor], kw_out_ts: list[Tensor], *, is_fake: bool = False, update_intervals: bool = True,
    ) -> None:
        self._const.update(op_name, args, kw, out_ts, mut_pos_ts, kw_out_ts, is_fake=is_fake)
        if update_intervals:
            self._intervals.update_untracked(
                op_name, args, kw, out_ts, mut_pos_ts, kw_out_ts,
                is_fake=is_fake, is_one_t=self.is_one_tensor, is_zero_t=self.is_zero_tensor,
            )

    def validate_pre_mut(
        self, op_name: str, args: tuple[Any, ...], kw: dict[str, Any],
        mut_idx: frozenset[int], mut_kw: frozenset[str], is_fake: bool,
    ) -> None:
        _validate_pre_mut_v80(self, op_name, args, kw, mut_idx, mut_kw, is_fake)

    def has_protected_storage(self, t: Tensor, is_fake: bool) -> bool:
        """True if ``t``'s underlying storage overlaps any live tag 0/1/2/12 entry (even when ``t.numel() == 0``)."""
        stor = t.untyped_storage()
        if is_fake or t.device.type == "meta":
            es = self._dyn_real.get(f"fake:{t.device}:{id(stor)}")
            return bool(es) and any((e[4] is None or e[4]() is not None) and e[2] in (0, 1, 2, 12) for e in es)
        s_ptr, s_nb = int(stor.data_ptr()), int(stor.nbytes())
        if s_ptr == 0 or s_nb <= 0:
            return False
        s_hi, entries = s_ptr + s_nb, self._dyn_real.get(str(t.device))
        return bool(entries) and any(
            (e[4] is None or e[4]() is not None) and e[2] in (0, 1, 2, 12) and e[0][0] < s_hi and s_ptr < e[0][1]
            for e in entries
        )

    def seed_primary_layout(self, dev: str, lay: _LayoutT, dt: torch.dtype, *, tag: int = 0) -> None:
        cur = self._dyn_real.setdefault(dev, [])
        if not any(e[0] == lay and e[1] == dt and e[2] == tag and e[4] is None for e in cur):
            cur.append((lay, dt, tag, -1, None, dt, False))
        self._expand_bound(dev, lay[0], lay[1])

    def seed_primary_tensor(self, t: Tensor, payload: Any, info: tuple[str, _LayoutT] | None) -> None:
        orig_dt, ptag = _unpack_lm_payload(payload)
        if t.dtype != orig_dt:
            self.fail_cast(orig_dt, t.dtype, "via storage swap")
        if info is not None:
            self.seed_primary_layout(info[0], info[1], orig_dt, tag=ptag)

    def is_exact_only_tensor(self, t: Tensor) -> bool:
        info = _tensor_layout_v80(t)
        if info is None:
            return False
        entries = self._dyn_real.get(info[0])
        return bool(entries) and any(
            (e[4] is None or e[4]() is not None) and e[2] == 1 and e[3] == self.cur_gen and e[6]
            and _layouts_overlap_v80(info[1], e[0])
            for e in entries
        )

    def inspect(
        self, dev: str, lay: _LayoutT | None, t: Tensor
    ) -> tuple[tuple[torch.dtype, int, int] | None, bool, bool]:
        """Return ``(best_taint, has_any_live_tag1_overlap, has_bad_mix)`` across all live overlapping entries."""
        if lay is None:
            return None, False, False
        entries = self._dyn_real.get(dev)
        if not entries:
            return None, False, False
        hits = [e for e in entries if (e[4] is None or e[4]() is not None) and _layouts_overlap_v80(lay, e[0])]
        if not hits:
            return None, False, False
        is_fp = t.dtype.is_floating_point
        is_bc = _has_broadcast_stride_v80(t)
        is_inj = _is_injective_layout_v80(t)
        full_w0, _ = _eval_tag_coverage_v80(lay, hits, (0,))
        full_b12, _ = _eval_tag_coverage_v80(lay, hits, (12,))
        raw_lm_hits = [e for e in hits if e[2] == 10 or (e[2] in (1, 2) and e[3] == self.cur_gen)]
        _, any_raw_t1 = _eval_tag_coverage_v80(lay, raw_lm_hits, (1,))
        cur_lm_hits = [
            e for e in raw_lm_hits
            if e[2] == 10
            or (
                e[2] == 2
                or (
                    e[5] == e[1]
                    and (t.dtype != e[1] or (lay[2] - e[0][2]) % e[1].itemsize == 0)
                    and ((not e[6]) or ((not is_bc) and _layout_contained_in_v80(e[0], lay)))
                )
            )
        ]
        full_lm, _ = _eval_tag_coverage_v80(lay, cur_lm_hits, (1, 2))
        has_t1 = any_raw_t1
        has_bad = any(e[2] in (4, 6, 9, 14) or (e[2] in (8, 11) and is_fp) for e in hits)
        best: tuple[torch.dtype, int, int] | None = None
        best_p = -1
        for e_lay, odt, tag, gen, _, rep_dt, ex_only in hits:
            aligned = rep_dt == odt and (t.dtype != odt or (lay[2] - e_lay[2]) % odt.itemsize == 0)
            if tag == 0:
                if not aligned:
                    eff_tag = 4
                elif full_w0 and (is_inj or t.dtype != odt):
                    eff_tag = 0
                else:
                    eff_tag = 5
            elif tag == 12:
                eff_tag = 12 if (aligned and full_b12 and (is_inj or t.dtype != odt)) else 5
            elif tag == 1:
                ok_ex = (not ex_only) or ((not is_bc) and _layout_contained_in_v80(e_lay, lay))
                eff_tag = 1 if (gen == self.cur_gen and full_lm and aligned and ok_ex) else 13
            elif tag == 10:
                eff_tag = 5
            else:
                eff_tag = tag
            pr = _TAG_PRIO[eff_tag]
            if pr > best_p:
                best, best_p = (odt, eff_tag, gen), pr
        return best, has_t1, has_bad

    def inspect_tensor(self, t: Tensor) -> tuple[tuple[torch.dtype, int, int] | None, bool, bool]:
        info = _tensor_layout_v80(t)
        return self.inspect(info[0], info[1], t) if info is not None else (None, False, False)

    def lookup(self, dev: str, lay: _LayoutT | None, t: Tensor) -> tuple[torch.dtype, int, int] | None:
        return self.inspect(dev, lay, t)[0]

    def lookup_tensor(self, t: Tensor) -> tuple[torch.dtype, int, int] | None:
        return self.inspect_tensor(t)[0]

    def add(
        self, t: Tensor, orig_dt: torch.dtype, tag: int, gen: int, *, exact_only: bool = False
    ) -> None:
        info = _tensor_layout_v80(t)
        if info is None:
            return
        stor = t.untyped_storage()
        dev, lay = info
        dyn = self._dyn_real
        is_fk = dev.startswith("fake:")
        if (not is_fk) and (not stor.resizable()):
            sid = id(stor)
            if sid not in self._pin_ids:
                self._pin_ids.add(sid)
                self._pin.append(stor)
        rep_dt = t.dtype
        cur = [e for e in dyn.get(dev, ()) if e[4] is None or e[4]() is not None]
        if (not any(e[2] == 10 for e in cur)) and any(
            e[0] == lay and e[1] == orig_dt and e[2] == tag and e[3] == gen and e[5] == rep_dt and e[6] == exact_only
            for e in cur
        ):
            dyn[dev] = cur
            self._expand_bound(dev, lay[0], lay[1])
            return

        def _evict(ref: Any, _d: str = dev, _tbl: dict[str, list[_EntryT]] = dyn) -> None:
            rem = [e for e in _tbl.get(_d, ()) if e[4] is not ref]
            if rem:
                _tbl[_d] = rem
            else:
                _tbl.pop(_d, None)

        cur.append((lay, orig_dt, tag, gen, weakref.ref(stor, _evict), rep_dt, exact_only))
        dyn[dev] = cur
        self._expand_bound(dev, lay[0], lay[1])

    def try_record_partial_mf_ok(self, t: Tensor) -> bool:
        """Allow cumulative proper-subregion ``masked_fill_`` on tag=1 while rejecting 100% union coverage."""
        info = _tensor_layout_v80(t)
        if info is None:
            return False
        dev, lay = info
        for e in self._dyn_real.get(dev, ()):
            if (e[4] is not None and e[4]() is None) or e[2] != 1 or e[3] != self.cur_gen:
                continue
            key = (dev, e[0])
            if (e[6] and key not in self._mf_annih) or not _layout_contained_in_v80(lay, e[0]):
                continue
            if _layout_contained_in_v80(e[0], lay):
                continue
            cand = [*self._mf_annih.get(key, ()), lay]
            if _layout_covered_by_union_v80(e[0], cand):
                return False
            self._mf_annih[key] = cand
            return True
        return False

    def mark_tag1_exact_only(self, t: Tensor) -> None:
        """Upgrade all overlapping live current-gen tag=1 entries on ``t`` to ``exact_only=True`` in place."""
        info = _tensor_layout_v80(t)
        if info is None or info[0] not in self._dyn_real:
            return
        dev, lay = info
        self._dyn_real[dev] = [
            (e[0], e[1], e[2], e[3], e[4], e[5], True)
            if (e[2] == 1 and e[3] == self.cur_gen and (not e[6]) and _layouts_overlap_v80(lay, e[0]))
            else e
            for e in self._dyn_real[dev]
            if e[4] is None or e[4]() is not None
        ]

    def evict_nonperm(self, t: Tensor) -> None:
        """Evict non-permanent, non-erasure entries strictly contained in a full unconditional overwrite of ``t``."""
        info = _tensor_layout_v80(t)
        if info is None:
            return
        dev, lay = info
        raw = self._dyn_real.get(dev)
        if not raw:
            return
        kept = [
            e for e in raw
            if (e[4] is None or e[4]() is not None)
            and (e[3] < 0 or e[2] == 10 or not _layout_contained_in_v80(e[0], lay))
        ]
        if len(kept) != len(raw):
            if kept:
                self._dyn_real[dev] = kept
            else:
                self._dyn_real.pop(dev, None)

    def relocate_storage(self, dev: str, stor: Any, pre_ptr: int, post_ptr: int) -> None:
        raw = self._dyn_real.get(dev)
        if not raw:
            return
        delta, changed, updated = post_ptr - pre_ptr, False, []
        for lay, odt, tag, gen, wref, rep_dt, ex_only in raw:
            if wref is not None and wref() is stor:
                nlay: _LayoutT = (lay[0] + delta, lay[1] + delta, lay[2] + delta, lay[3], lay[4], lay[5], lay[6])
                updated.append((nlay, odt, tag, gen, wref, rep_dt, ex_only))
                self._expand_bound(dev, nlay[0], nlay[1])
                changed = True
            else:
                updated.append((lay, odt, tag, gen, wref, rep_dt, ex_only))
        if changed:
            self._dyn_real[dev] = updated

    def validate_output_logits(self, logits: Any, *, expected_shape: tuple[int, ...] | None = None) -> None:
        """Fail closed unless final logits carry complete current-gen ``lm_head`` provenance & geometry."""
        self.check_failed()
        if not self._lm_tbl.iter_real_entries():
            return
        if not isinstance(logits, Tensor):
            self.fail_cast(torch.float32, torch.float32, "readout bypass (non-tensor logits)")
        v_lm = self._lm_tbl.vocab_size
        if v_lm is not None and (logits.ndim < 1 or int(logits.shape[-1]) != v_lm):
            self.fail_cast(logits.dtype, logits.dtype, "readout bypass (incomplete vocabulary shape)")
        if expected_shape is not None and tuple(int(s) for s in logits.shape) != expected_shape:
            self.fail_cast(logits.dtype, logits.dtype, "readout bypass (output shape mismatch)")
        info = _tensor_layout_v80(logits)
        if info is None:
            self.fail_cast(logits.dtype, logits.dtype, "readout bypass (empty/unbacked logits)")
        if not _is_injective_layout_v80(logits):
            self.fail_cast(logits.dtype, logits.dtype, "readout bypass (non-injective/broadcast logits)")
        dev, lay = info
        entries = [
            e for e in self._dyn_real.get(dev, ())
            if (e[4] is None or e[4]() is not None) and _layouts_overlap_v80(lay, e[0])
        ]
        if not entries:
            self.fail_cast(logits.dtype, logits.dtype, "readout bypass (missing lm_head provenance)")
        valid_ev = [
            e for e in entries
            if e[2] == 10
            or (
                e[2] in (1, 2)
                and e[3] == self.cur_gen
                and e[5] == logits.dtype
                and ((e[2] == 1 and e[1] == logits.dtype) or (e[2] == 2 and e[5].is_floating_point))
                and ((lay[2] - e[0][2]) % e[5].itemsize == 0)
                and ((not e[6]) or _layout_contained_in_v80(e[0], lay))
            )
        ]
        full_lm, _ = _eval_tag_coverage_v80(lay, valid_ev, (1, 2))
        bad_tags = [e for e in entries if e[2] in (4, 6, 8, 9, 14)]
        if (not full_lm) or bad_tags:
            first = bad_tags[0] if bad_tags else entries[0]
            out_t = 5 if first[2] in (1, 2, 7, 10, 13) else first[2]
            self.fail_cast(first[1], logits.dtype, f"readout bypass (output tag={out_t})")

    def enforce_and_propagate(
        self, op_name: str, arg_idx: int, t: Tensor, taint: tuple[torch.dtype, int, int],
        is_num_conv: bool, is_tied_step_emb: bool, in_kv_state: bool, op_has_untainted_bb: bool,
        op_has_primary_lm: bool, in_lm_head: int, n_tainted_args: int, targets: list[Tensor], *,
        is_zero_wt: bool = False, args: tuple[Any, ...] = (), kw: dict[str, Any] | None = None,
        n_tag1_args: int = 0, n_readout_dep_args: int = 0, mark_exact_only: bool = False,
        arg0_in_kv_state: bool = False, is_fake: bool = False,
    ) -> None:
        orig_dt, tag, t_gen = taint
        cur_gen = self.cur_gen
        op_kw = kw or {}
        if is_tied_step_emb:
            for ot in targets:
                if ot.dtype != orig_dt:
                    self.fail_cast(orig_dt, ot.dtype)
                self.add(ot, orig_dt, 3, cur_gen)
            return
        if tag == 2:
            self.fail_cast(orig_dt, t.dtype, "consumed during forward pass")
        if tag == 12:
            if t.dtype != orig_dt:
                if op_name in _BIT_COPY_OPS and targets and all(ot.dtype == t.dtype for ot in targets):
                    for ot in targets:
                        self.add(ot, orig_dt, 4, cur_gen)
                    return
                self.fail_cast(orig_dt, t.dtype)
            if is_zero_wt or (op_name in _BIAS_ADD_OPS and (op_has_primary_lm or n_tag1_args >= 1)):
                return
            for ot in targets:
                if ot.dtype != orig_dt:
                    self.fail_cast(orig_dt, ot.dtype)
                out_t = 12 if (op_name in _PURE_COPY_OPS and ot.numel() == t.numel()) else 5
                self.add(ot, orig_dt, out_t, cur_gen)
            return
        if tag in (0, 1):
            if t.dtype != orig_dt:
                if op_name in _BIT_COPY_OPS and targets and all(ot.dtype == t.dtype for ot in targets):
                    for ot in targets:
                        self.add(ot, orig_dt, 4 if tag == 0 else 13, cur_gen)
                    return
                self.fail_cast(orig_dt, t.dtype)
            if is_zero_wt:
                return
            if tag == 0 and op_name in _LM_PROJ_OPS and not _is_lm_weight_role_v80(op_name, arg_idx):
                if op_has_primary_lm:
                    return
                for ot in targets:
                    self.add(ot, orig_dt, 5, cur_gen)
                return
            src_ex = (tag == 1) and (mark_exact_only or self.is_exact_only_tensor(t))
            lo_i, hi_i = self.get_clamp_bounds(t) if tag == 1 else (float("-inf"), float("inf"))
            nlo, nhi, rng_ok = _next_clamp_interval_v80(
                op_name, arg_idx, args, op_kw, lo_i, hi_i,
                is_one_t=self.is_one_tensor, is_zero_t=self.is_zero_tensor,
            ) if tag == 1 else (lo_i, hi_i, True)
            t1_ok = (tag == 1) and rng_ok and _is_tag1_op_allowed_v80(
                op_name, arg_idx, t, args, op_kw, n_readout_dep_args,
                is_zero_t=self.is_zero_tensor, is_one_t=self.is_one_tensor,
                is_nz_t=self.is_nonzero_tensor, get_interval=self.get_clamp_bounds,
            )
            for ot in targets:
                if ot.dtype == orig_dt:
                    if tag == 0:
                        t0_ok = op_name in _PURE_COPY_OPS and ot.numel() == t.numel()
                        out_tag = 1 if op_name in _LM_PROJ_OPS else (0 if t0_ok else 4)
                        out_g = cur_gen
                    else:
                        out_tag = 1 if t1_ok else 13
                        out_g = t_gen if t1_ok else cur_gen
                    self.add(ot, orig_dt, out_tag, out_g, exact_only=(out_tag == 1 and src_ex))
                    if out_tag == 1 and tag == 1:
                        self.set_clamp_bounds(ot, nlo, nhi, is_fake=is_fake)
                elif (
                    tag == 1 and is_num_conv and t1_ok
                    and ot.dtype.is_floating_point and ot.element_size() > orig_dt.itemsize
                ):
                    self.add(ot, orig_dt, 2, t_gen, exact_only=src_ex)
                elif (
                    tag == 1 and op_name in _NONFLOAT_META_OPS
                    and (not is_num_conv) and (not ot.dtype.is_floating_point) and (not ot.dtype.is_complex)
                ):
                    continue
                else:
                    self.fail_cast(orig_dt, ot.dtype)
            return
        if tag == 13:
            if is_zero_wt:
                return
            for ot in targets:
                if ot.dtype.is_floating_point or op_name in _BIT_COPY_OPS:
                    self.add(ot, orig_dt, 13, cur_gen)
            return
        cross_step = (t_gen < cur_gen) and (not in_kv_state)
        out_gen = t_gen if cross_step else cur_gen
        if tag == 14:
            dt_ok14 = t.dtype.is_floating_point and (
                t.element_size() >= orig_dt.itemsize
                or (t.dtype == torch.float32 and orig_dt == torch.float64)
            )
            if in_lm_head > 0 or op_has_primary_lm or cross_step or (not dt_ok14):
                self.fail_cast(orig_dt, t.dtype, "meta reconstruction")
            for ot in targets:
                if not ot.dtype.is_floating_point:
                    if op_name in _NONFLOAT_META_OPS and (not is_num_conv) and (not ot.dtype.is_complex):
                        self.add(ot, orig_dt, 11 if ot.dtype == torch.bool else 8, cur_gen)
                        continue
                    self.fail_cast(orig_dt, ot.dtype, "meta reconstruction")
                if ot.element_size() < orig_dt.itemsize and not (
                    ot.dtype == torch.float32 and orig_dt == torch.float64
                ):
                    self.fail_cast(orig_dt, ot.dtype, "meta reconstruction")
                if op_name in _LM_PROJ_OPS and op_has_untainted_bb and in_lm_head == 0 and not op_has_primary_lm:
                    self.add(ot, orig_dt, 5, cur_gen)
                else:
                    self.add(ot, orig_dt, 14, cur_gen)
            return
        if tag in (8, 11):
            conv_11 = is_num_conv and any(ot.dtype != t.dtype or ot.dtype.is_floating_point for ot in targets)
            meta_cross = (t_gen < cur_gen) and (t.dtype.is_floating_point or conv_11 or not in_kv_state)
            if meta_cross or (tag == 11 and (t.dtype.is_floating_point or conv_11)) or (
                op_name in _LM_PROJ_OPS and (in_lm_head > 0 or n_tainted_args >= 2 or not op_has_untainted_bb)
            ):
                self.fail_cast(orig_dt, t.dtype, "meta reconstruction")
            is_bool_cond = (op_name == "where" and arg_idx == 0) or (
                op_name in ("masked_fill", "masked_fill_", "masked_scatter", "masked_scatter_") and arg_idx == 1
            )
            for ot in targets:
                if is_bool_cond and (not t.dtype.is_floating_point) and in_lm_head == 0 and n_tainted_args >= 2:
                    continue
                if tag == 11 and (
                    (is_num_conv and ot.dtype != t.dtype) or (ot.dtype.is_floating_point and not is_bool_cond)
                ):
                    self.fail_cast(orig_dt, ot.dtype, "meta reconstruction")
                if (
                    (in_kv_state or arg0_in_kv_state or tag == 11)
                    and (not t.dtype.is_floating_point)
                    and (not (is_num_conv and ot.dtype != t.dtype))
                    and (not ot.dtype.is_floating_point)
                ):
                    self.add(ot, orig_dt, 11, cur_gen)
                elif (
                    (arg0_in_kv_state or n_tainted_args >= 2)
                    and op_name in _INDEX_READ_OPS
                    and arg_idx != 0
                    and in_lm_head == 0
                    and (not t.dtype.is_floating_point)
                    and ot.dtype.is_floating_point
                ):
                    self.add(ot, orig_dt, 14, cur_gen)
                else:
                    self.add(ot, orig_dt, 8, t_gen if (t_gen < cur_gen) else cur_gen)
            return
        if not t.dtype.is_floating_point:
            if op_name in _BIT_COPY_OPS and targets and all(ot.dtype == t.dtype for ot in targets):
                for ot in targets:
                    self.add(ot, orig_dt, tag, out_gen)
                return
            self.fail_cast(orig_dt, t.dtype)
        if t.dtype != orig_dt and t.element_size() < orig_dt.itemsize:
            if not (t.dtype == torch.float32 and orig_dt == torch.float64 and (not cross_step)):
                self.fail_cast(orig_dt, t.dtype)
        if cross_step and (tag in (7, 9) or (tag in (4, 6) and op_name in _LM_PROJ_OPS)):
            self.fail_cast(orig_dt, t.dtype, "consumed in projection")
        if op_name in _LM_PROJ_OPS and (
            (in_lm_head > 0 and (tag in (4, 6, 9) or (tag == 7 and t.dtype != orig_dt)))
            or (tag == 4 and (n_tainted_args >= 2 or not op_has_untainted_bb))
        ):
            self.fail_cast(orig_dt, t.dtype, "consumed in projection")
        if is_zero_wt:
            return
        if is_num_conv and (t.dtype != orig_dt or any(ot.dtype != orig_dt for ot in targets)):
            for ot in targets:
                if ot.dtype == orig_dt:
                    self.add(ot, orig_dt, 9 if tag in (4, 6, 9) else (7 if tag == 7 else 5), out_gen)
                elif tag != 4 and ot.dtype.is_floating_point and ot.element_size() > orig_dt.itemsize:
                    self.add(ot, orig_dt, 7 if tag in (3, 7) else 6, out_gen)
                elif tag != 4 and ot.dtype == torch.float32 and orig_dt == torch.float64 and (not cross_step):
                    self.add(ot, orig_dt, 9 if tag in (4, 6, 9) else (7 if tag in (3, 7) else 5), out_gen)
                else:
                    self.fail_cast(orig_dt, ot.dtype)
            return
        for ot in targets:
            if ot.dtype.is_floating_point:
                if ot.dtype == orig_dt:
                    is_bb_launder = (
                        op_name in _LM_PROJ_OPS and op_has_untainted_bb and n_tainted_args == 1 and in_lm_head == 0
                    )
                    nt = 5 if (is_bb_launder or (tag == 3 and op_name in _LM_PROJ_OPS)) else (9 if tag == 6 else tag)
                elif ot.element_size() > orig_dt.itemsize:
                    nt = 7 if tag in (3, 7) else 6
                elif ot.dtype == torch.float32 and orig_dt == torch.float64 and (not cross_step):
                    nt = 9 if tag in (4, 6, 9) else (7 if tag == 7 else 5)
                else:
                    self.fail_cast(orig_dt, ot.dtype)
                self.add(ot, orig_dt, nt, out_gen)
            elif op_name in _NONFLOAT_META_OPS and (not ot.dtype.is_complex):
                self.add(ot, orig_dt, 8, cur_gen)
            elif op_name in _BIT_COPY_OPS and ot.dtype == t.dtype:
                self.add(ot, orig_dt, tag, out_gen)
            else:
                self.fail_cast(orig_dt, ot.dtype)
