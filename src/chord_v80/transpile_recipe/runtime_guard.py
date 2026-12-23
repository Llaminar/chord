# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 3 runtime dispatch guard: fail-closed autocast/device/LM-taint validation & exact operand tracing."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.transpile_recipe.const_and_intervals import _is_tag1_op_allowed_v80, _next_clamp_interval_v80
from chord_v80.transpile_recipe.op_rules import (
    _ASSEMBLY_SELECT_OPS,
    _BIT_COPY_OPS,
    _CAT_STACK_OPS,
    _FULL_OVERWRITE_OPS,
    _ID_COPY_OPS,
    _LM_PROJ_OPS,
    _META_MUT_OPS,
    _NUM_CONVERT_OPS,
    _OVERWRITE_OPS,
    _RESIZE_RELOC_OPS,
    _SCATTER_SLICE_OPS,
    _SHAPE_ONLY_OPS,
    _TAG1_PRESERVE_OPS,
    _is_lm_weight_role_v80,
    _is_lossless_int_cast_v80,
    _is_zero_weighted_src_v80,
    _op_meta_v80,
    _same_tensor_layout_v80,
    _t_is_const_v80,
)
from chord_v80.transpile_recipe.span_index import (
    _AddrSpanTableV80,
    _assert_unique_target_paths_v80,
    _collect_step_storages_v80,
    _indexed_mut_payload_bytes_v80,
    _spans_overlap_v80,
    _tensor_byte_span_v80,
    _tensor_layout_v80,
    _tensor_storage_key_v80,
    _validate_and_measure_backbone_static_v80,
)
from chord_v80.transpile_recipe.taint_state import _TaintStateV80

__all__ = [
    "_AutocastFunctionGuardV80", "_ForwardOperandGuardV80", "_assert_no_outer_autocast_and_device_match_v80",
    "_assert_unique_target_paths_v80", "_collect_step_storages_v80", "_spans_overlap_v80",
    "_tensor_byte_span_v80", "_tensor_storage_key_v80", "_validate_and_measure_backbone_static_v80",
]

_AUTOCAST_DEVICES: frozenset[str] = frozenset({"cpu", "cuda", "xpu", "hpu", "mps", "mtia", "privateuseone"})


def _assert_no_outer_autocast_and_device_match_v80(model: nn.Module, *tensors: Tensor) -> None:
    """Fail closed on active outer autocast (CPU/CUDA/tensor devices) and input-vs-model device mismatches."""
    lm_head = getattr(model, "lm_head", None)
    lm_w = getattr(lm_head, "weight", None) if lm_head is not None else None
    all_ts = (*tensors, lm_w) if isinstance(lm_w, Tensor) else tensors
    for dev_type in {"cpu", "cuda", *(t.device.type for t in all_ts)}:
        if dev_type in _AUTOCAST_DEVICES and bool(torch.is_autocast_enabled(dev_type)):
            raise ValueError("Active torch.autocast is unsupported (materializes unpriced on-the-fly weight casts)")
    if isinstance(lm_w, Tensor):
        for t in tensors:
            if t.device != lm_w.device:
                raise ValueError(f"Device mismatch: input tensor on {t.device} != model lm_head on {lm_w.device}")


class _AutocastFunctionGuardV80(TorchFunctionMode):
    """Pre-dispatch guard catching scoped torch.autocast BEFORE C++ AutocastCPU/CUDA keys clear TLS."""

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        del types
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise ValueError(
                "Scoped torch.autocast detected during forward pass; unsupported (unpriced casts / breaks parity)"
            )
        return func(*args, **(kwargs or {}))


class _ForwardOperandGuardV80(TorchDispatchMode):
    """Virtual-address dispatch guard: separates static operand roles from persistent LM provenance."""

    def __init__(
        self, bb_tbl: _AddrSpanTableV80, kv_tbl: _AddrSpanTableV80, emb_tbl: _AddrSpanTableV80,
        lm_tbl: _AddrSpanTableV80, keep_alive: list[Any], *, session_lm_taint: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self._bb_tbl, self._kv_tbl, self._emb_tbl, self._lm_tbl = bb_tbl, kv_tbl, emb_tbl, lm_tbl
        self._keep_alive = keep_alive
        self._dev_bounds: dict[str, list[int]] = {}
        self._aux_kv_tbl: _AddrSpanTableV80 | None = kv_tbl.aux_cache_tbl
        for tbl in (bb_tbl, kv_tbl, emb_tbl, lm_tbl):
            for dev, (lo, hi) in tbl.dev_bounds().items():
                self._expand_bound(dev, lo, hi)
        self._taint = _TaintStateV80(lm_tbl, session_lm_taint, self._expand_bound)
        self._taint._const.seed_registered_scalars(
            bb_tbl, lm_tbl, emb_tbl, kv_tbl, clamp_tbl=self._taint._intervals, is_fake=_is_fake_mode_active()
        )
        self._step_id_tbl: _AddrSpanTableV80 | None = None
        self._step_id_keep: list[Any] = []
        self._step_id_stors: list[tuple[Any, str, Any, torch.dtype]] = []
        self._in_lm_head = 0
        self._lm_hooks: list[Any] = []
        self._fn_guard = _AutocastFunctionGuardV80()
        self.bb_read_bytes = self.kv_read_bytes = self.emb_read_bytes = self.lm_read_bytes = self.cast_bytes = 0

    def _expand_bound(self, dev: str, lo: int, hi: int) -> None:
        b = self._dev_bounds.get(dev)
        if b is None:
            self._dev_bounds[dev] = [lo, hi]
        else:
            b[0], b[1] = min(b[0], lo), max(b[1], hi)

    def _sync_if_resized(self, t: Tensor) -> None:
        for tbl in (self._bb_tbl, self._lm_tbl, self._emb_tbl, self._kv_tbl):
            synced = tbl.sync_tracked_tensor(t)
            if synced is None:
                continue
            payload, info = synced
            self._keep_alive.append(t.untyped_storage())
            if info is not None:
                self._expand_bound(info[0], info[1][0], info[1][1])
            if tbl is self._lm_tbl and isinstance(payload, (torch.dtype, tuple)):
                self._taint.seed_primary_tensor(t, payload, info)

    def _sync_all_tracked(self) -> None:
        for tbl in (self._lm_tbl, self._emb_tbl, self._bb_tbl, self._kv_tbl):
            for t_obj, _ in tbl._tracked_objs.values():
                self._sync_if_resized(t_obj)

    def set_step_input_ids(self, input_ids: Tensor) -> None:
        self._step_id_tbl = _AddrSpanTableV80()
        self._step_id_keep = [input_ids.untyped_storage()]
        self._step_id_stors = []
        self._step_id_tbl.add(input_ids, input_ids.dtype)
        info = _tensor_layout_v80(input_ids)
        if info is not None:
            self._step_id_stors.append((input_ids.untyped_storage(), info[0], info[1], input_ids.dtype))

    def _is_step_input_ids(self, t: Tensor) -> bool:
        return self._step_id_tbl is not None and self._step_id_tbl.contains_tensor(t, t.dtype)

    def _record_step_id(self, t: Tensor, src_dt: torch.dtype) -> None:
        tbl = self._step_id_tbl
        if tbl is not None and t.numel() > 0 and _is_lossless_int_cast_v80(src_dt, t.dtype):
            self._step_id_keep.append(t.untyped_storage())
            tbl.add(t, t.dtype)
            info = _tensor_layout_v80(t)
            if info is not None:
                self._step_id_stors.append((t.untyped_storage(), info[0], info[1], t.dtype))

    def _relocate_step_ids(
        self, dev: str, stor: Any, pre_ptr: int, post_ptr: int, pre_nb: int, post_nb: int
    ) -> None:
        tbl = self._step_id_tbl
        if tbl is None or not self._step_id_stors:
            return
        delta = post_ptr - pre_ptr
        tbl.relocate_range(dev, pre_ptr, pre_ptr + pre_nb, delta, post_nb)
        updated: list[tuple[Any, str, Any, torch.dtype]] = []
        for st, sdev, lay, dt in self._step_id_stors:
            if st is stor and sdev == dev:
                nlay = (lay[0] + delta, min(lay[1] + delta, post_ptr + post_nb), lay[2] + delta, *lay[3:])
                if tbl.has_range_overlap(dev, nlay[0], nlay[1]):
                    updated.append((st, sdev, nlay, dt))
            else:
                updated.append((st, sdev, lay, dt))
        self._step_id_stors = updated

    def _update_step_ids(
        self, op_name: str, args: tuple[Any, ...], out: Any, kw_out_ts: list[Tensor], mut_pos_ts: list[Tensor],
    ) -> None:
        tbl = self._step_id_tbl
        if tbl is None or op_name in _META_MUT_OPS:
            return
        to_add: list[tuple[Tensor, torch.dtype]] = []
        if op_name == "copy_" and len(args) >= 2 and isinstance(args[0], Tensor) and isinstance(args[1], Tensor):
            if self._is_step_input_ids(args[1]):
                to_add.append((args[0], args[1].dtype))
        elif op_name == "_foreach_copy_" and len(args) >= 2:
            if isinstance(args[0], (list, tuple)) and isinstance(args[1], (list, tuple)):
                for dst_t, src_t in zip(args[0], args[1], strict=False):
                    if isinstance(dst_t, Tensor) and isinstance(src_t, Tensor) and self._is_step_input_ids(src_t):
                        to_add.append((dst_t, src_t.dtype))
        elif op_name == "copy" and len(args) >= 2 and isinstance(args[1], Tensor):
            if self._is_step_input_ids(args[1]):
                for dst_t in kw_out_ts or ([out] if isinstance(out, Tensor) else []):
                    to_add.append((dst_t, args[1].dtype))
        elif op_name in _ID_COPY_OPS and args and isinstance(args[0], Tensor) and self._is_step_input_ids(args[0]):
            for dst_t in kw_out_ts or ([out] if isinstance(out, Tensor) else []):
                to_add.append((dst_t, args[0].dtype))
        for mt in (*mut_pos_ts, *kw_out_ts):
            tbl.evict_overlapping(mt, split_dense=True)
        if self._step_id_stors and (mut_pos_ts or kw_out_ts):
            self._step_id_stors = [r for r in self._step_id_stors if tbl.has_range_overlap(r[1], r[2][0], r[2][1])]
        for dst_t, src_dt in to_add:
            self._record_step_id(dst_t, src_dt)

    def _is_tied_step_emb_op(self, op_name: str, args: tuple[Any, ...]) -> bool:
        if op_name == "embedding" and len(args) >= 2 and isinstance(args[1], Tensor):
            return self._is_step_input_ids(args[1])
        if op_name == "index_select" and len(args) >= 3 and isinstance(args[0], Tensor) and isinstance(args[2], Tensor):
            if isinstance(args[1], int):
                nd = args[0].ndim
                dim_n = int(args[1]) + nd if int(args[1]) < 0 else int(args[1])
                return dim_n == 0 and self._is_step_input_ids(args[2])
        if op_name == "index" and len(args) >= 2 and isinstance(args[1], (list, tuple)) and args[1]:
            idx0 = args[1][0]
            return isinstance(idx0, Tensor) and all(x is None for x in args[1][1:]) and self._is_step_input_ids(idx0)
        return False

    def validate_output_logits(self, logits: Any, *, expected_shape: tuple[int, ...] | None = None) -> None:
        self._taint.validate_output_logits(logits, expected_shape=expected_shape)

    def __enter__(self) -> _ForwardOperandGuardV80:
        lm_mod = self._lm_tbl.owner_module
        if lm_mod is not None:
            self._lm_hooks.append(lm_mod.register_forward_pre_hook(self._on_lm_enter))
            self._lm_hooks.append(lm_mod.register_forward_hook(self._on_lm_exit))
        self._fn_guard.__enter__()
        super().__enter__()
        return self

    def _on_lm_enter(self, _mod: nn.Module, _inp: Any) -> None:
        self._in_lm_head += 1

    def _on_lm_exit(self, _mod: nn.Module, _inp: Any, _out: Any) -> None:
        self._in_lm_head = max(0, self._in_lm_head - 1)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            return super().__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._fn_guard.__exit__(exc_type, exc_val, exc_tb)
            for hdl in self._lm_hooks:
                hdl.remove()
            self._lm_hooks.clear()
            self._in_lm_head = 0
            self._taint._const.finalize_reg_versions()

    @staticmethod
    def _collect_targets(
        op_name: str, base_out: list[Tensor], kw_out_ts: list[Tensor],
        mut_pos_args: list[Tensor | list[Any]], src_pos: int, src_is_seq: bool, src_len: int,
    ) -> list[Tensor]:
        pair_fe = src_is_seq and op_name.startswith("_foreach_")
        if pair_fe:
            cand: list[Any] = []
            if len(base_out) == src_len and 0 <= src_pos < len(base_out):
                cand.append(base_out[src_pos])
            if len(kw_out_ts) == src_len and 0 <= src_pos < len(kw_out_ts):
                cand.append(kw_out_ts[src_pos])
        else:
            cand = [*base_out, *kw_out_ts]
        for m_arg in mut_pos_args:
            if isinstance(m_arg, Tensor):
                cand.append(m_arg)
            elif src_is_seq and len(m_arg) == src_len and 0 <= src_pos < len(m_arg):
                cand.append(m_arg[src_pos])
            else:
                cand.extend(m_arg)
        targets: list[Tensor] = []
        seen: set[int] = set()
        for t in cand:
            if isinstance(t, Tensor) and id(t) not in seen:
                seen.add(id(t))
                targets.append(t)
        return targets

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        del types
        self._taint.check_failed()
        kw = kwargs or {}
        is_fake = _is_fake_mode_active()
        op_name, is_view, is_index, is_cast, mut_idx, mut_kw, kw_pos_map = _op_meta_v80(func)
        if not is_view:
            self._taint.validate_pre_mut(op_name, args, kw, mut_idx, mut_kw, is_fake)
        reloc_pre: tuple[str, Any, int, int] | None = None
        if op_name in _RESIZE_RELOC_OPS and args and isinstance(args[0], Tensor) and (not is_fake):
            st0 = args[0].untyped_storage()
            p0 = int(st0.data_ptr())
            if p0 != 0:
                reloc_pre = (str(args[0].device), st0, p0, int(st0.nbytes()))
        out = func(*args, **kw)
        if is_view:
            return out
        if reloc_pre is not None:
            post_ptr = int(reloc_pre[1].data_ptr())
            if post_ptr != 0 and post_ptr != reloc_pre[2]:
                self._taint.relocate_storage(reloc_pre[0], reloc_pre[1], reloc_pre[2], post_ptr)
                self._relocate_step_ids(
                    reloc_pre[0], reloc_pre[1], reloc_pre[2], post_ptr, reloc_pre[3], int(reloc_pre[1].nbytes())
                )
        if (
            op_name in ("contiguous", "to") and isinstance(out, Tensor) and args and isinstance(args[0], Tensor)
            and out.dtype == args[0].dtype and _tensor_storage_key_v80(out) == _tensor_storage_key_v80(args[0])
            and _same_tensor_layout_v80(out, args[0])
        ):
            return out
        if op_name in _META_MUT_OPS:
            self._sync_all_tracked()
        kw_out_ts: list[Tensor] = []
        for kname in mut_kw:
            kv = kw.get(kname)
            kt_iter = (kv,) if isinstance(kv, Tensor) else (kv if isinstance(kv, (list, tuple)) else ())
            for kt in kt_iter:
                if isinstance(kt, Tensor) and kt.numel() > 0:
                    self._sync_if_resized(kt)
                    kw_out_ts.append(kt)
                    if (
                        self._bb_tbl.overlaps_tensor(kt)
                        or self._lm_tbl.overlaps_tensor(kt)
                        or self._emb_tbl.overlaps_tensor(kt)
                    ):
                        self.bb_read_bytes += kt.numel() * kt.element_size()
        is_overwrite = op_name in _OVERWRITE_OPS
        if op_name in ("index_put_", "_index_put_impl_", "put_"):
            acc = kw.get("accumulate", args[3] if len(args) > 3 else False)
            is_overwrite = not bool(acc)
        elif op_name == "scatter_":
            red = kw.get("reduce", args[4] if len(args) > 4 else None)
            is_overwrite = red is None
        skip_arg0 = op_name in _SHAPE_ONLY_OPS or op_name == "copy"
        mut_pos_args: list[Tensor | list[Any]] = []
        mut_pos_ts: list[Tensor] = []
        src_hits: list[
            tuple[int, int, bool, int, Tensor, bool, bool, bool, bool, bool, tuple[torch.dtype, int, int] | None, bool]
        ] = []
        op_has_untainted_bb = src_has_any_tag1 = src_has_full_tag1 = src_has_full_tag0 = arg0_in_kv_state = False
        has_bad_mix = mut_has_tag1 = has_non_logit_taint = False
        mut_rdep_cnt = 0
        src_pos_full_tag1: set[int] = set()
        src_pos_full_tag0: set[int] = set()
        mut_t1_dts: list[tuple[Tensor, torch.dtype, int, bool]] = []
        mut_t0_dts: list[tuple[Tensor, torch.dtype, int]] = []
        for kt in kw_out_ts:
            kt_best, kt_t1, kt_bad = self._taint.inspect_tensor(kt)
            if kt_best is not None:
                if kt_best[1] != 1 and not (kt_best[1] in (8, 11) and not kt.dtype.is_floating_point):
                    has_non_logit_taint = True
                if kt_t1:
                    mut_t1_dts.append((kt, kt_best[0], -1, kt_best[1] == 1))
                elif kt_best[1] == 0 and not self._lm_tbl.overlaps_tensor(kt):
                    mut_t0_dts.append((kt, kt_best[0], -1))
                if kt_best[1] == 13:
                    mut_rdep_cnt += 1
            mut_has_tag1 = mut_has_tag1 or kt_t1
            has_bad_mix = has_bad_mix or kt_bad
        bound_args: list[tuple[int, Any, bool]] = [(i, a, i in mut_idx) for i, a in enumerate(args)]
        for kname, kval in kw.items():
            if kname not in mut_kw:
                bound_args.append((kw_pos_map.get(kname, -1), kval, False))
        for idx, a, is_mut in bound_args:
            if idx == 0 and skip_arg0:
                continue
            if isinstance(a, Tensor):
                if is_mut:
                    mut_pos_args.append(a)
                    mut_pos_ts.append(a)
                t_iter: Any = (a,)
                a_is_seq, a_len = False, 1
            elif isinstance(a, (list, tuple)):
                flat = a if all(isinstance(x, Tensor) or x is None for x in a) else tree_flatten(a)[0]
                if is_mut:
                    mut_pos_args.append(list(flat))
                    mut_pos_ts.extend(x for x in flat if isinstance(x, Tensor))
                t_iter = flat
                a_is_seq, a_len = True, len(flat)
            else:
                continue
            for pos, t in enumerate(t_iter):
                if not isinstance(t, Tensor) or t.numel() <= 0:
                    continue
                if is_mut:
                    self._sync_if_resized(t)
                info = _tensor_layout_v80(t)
                if info is None:
                    continue
                dev, lay = info
                bnd = self._dev_bounds.get(dev)
                if bnd is None or lay[1] <= bnd[0] or lay[0] >= bnd[1]:
                    continue
                in_primary_lm = self._lm_tbl.overlaps_layout(dev, lay)
                in_emb = self._emb_tbl.overlaps_layout(dev, lay)
                in_bb = (not in_primary_lm) and (not in_emb) and self._bb_tbl.overlaps_layout(dev, lay)
                in_kv = self._kv_tbl.overlaps_layout(dev, lay)
                in_kv_state = in_kv or (
                    self._aux_kv_tbl is not None and self._aux_kv_tbl.overlaps_layout(dev, lay)
                )
                taint, t_has_t1, t_has_bad = self._taint.inspect(dev, lay, t)
                if idx == 0 and in_kv_state and not is_mut:
                    arg0_in_kv_state = True
                if not (in_bb or in_kv or in_emb or in_primary_lm or taint is not None):
                    continue
                if is_mut:
                    if op_name not in _META_MUT_OPS and (in_bb or in_primary_lm or in_emb):
                        nb = _indexed_mut_payload_bytes_v80(op_name, t, args, is_overwrite=is_overwrite)
                        self.bb_read_bytes += nb if is_overwrite else (2 * nb)
                    if taint is not None:
                        if taint[1] != 1 and not (taint[1] in (8, 11) and not t.dtype.is_floating_point):
                            has_non_logit_taint = True
                        m_pos = pos if a_is_seq else -1
                        if t_has_t1:
                            mut_t1_dts.append((t, taint[0], m_pos, taint[1] == 1))
                        elif taint[1] == 0 and not in_primary_lm:
                            mut_t0_dts.append((t, taint[0], m_pos))
                        if taint[1] == 13:
                            mut_rdep_cnt += 1
                    mut_has_tag1 = mut_has_tag1 or t_has_t1
                    has_bad_mix = has_bad_mix or t_has_bad
                    continue
                is_zw = _is_zero_weighted_src_v80(
                    op_name, idx, args, kw, self._taint.is_zero_tensor, self._taint.is_one_tensor
                )
                if in_bb and taint is None:
                    op_has_untainted_bb = True
                if taint is not None and taint[1] != 1 and not (taint[1] in (8, 11) and not t.dtype.is_floating_point):
                    has_non_logit_taint = True
                src_has_any_tag1 = src_has_any_tag1 or t_has_t1
                if (not is_zw) and taint is not None:
                    if taint[1] == 1:
                        src_has_full_tag1 = True
                        if a_is_seq:
                            src_pos_full_tag1.add(pos)
                    elif taint[1] == 0:
                        src_has_full_tag0 = True
                        if a_is_seq:
                            src_pos_full_tag0.add(pos)
                has_bad_mix = has_bad_mix or t_has_bad
                src_hits.append(
                    (idx, pos, a_is_seq, a_len, t, in_bb, in_kv, in_kv_state, in_emb, in_primary_lm, taint, is_zw)
                )
        if self._step_id_tbl is not None and (mut_pos_ts or kw_out_ts or op_name in _ID_COPY_OPS):
            self._update_step_ids(op_name, args, out, kw_out_ts, mut_pos_ts)
        is_mut_annih = bool(mut_pos_ts) and _is_zero_weighted_src_v80(
            op_name, 0, args, kw, self._taint.is_zero_tensor, self._taint.is_one_tensor
        )
        base_out = (
            [out] if isinstance(out, Tensor) else [x for x in tree_flatten(out)[0] if isinstance(x, Tensor)]
        )
        has_tag1 = src_has_any_tag1 or mut_has_tag1
        self._taint.update_const_tables(
            op_name, args, kw, base_out, mut_pos_ts, kw_out_ts, is_fake=is_fake, update_intervals=(not has_tag1)
        )
        if op_name in _META_MUT_OPS:
            return out
        if has_tag1 and has_bad_mix:
            self._taint.fail("Dynamic lm_head weight/bias dtype/readout bypass: mixing logits with cast/meta/widened")
        if has_tag1 and has_non_logit_taint and op_name in _ASSEMBLY_SELECT_OPS:
            self._taint.fail("Dynamic lm_head weight/bias dtype/readout bypass: assembling logits with non-logit")
        if has_tag1 and op_name in _CAT_STACK_OPS and args and isinstance(args[0], (list, tuple)):
            cat_ts = [x for x in args[0] if isinstance(x, Tensor) and x.numel() > 0]
            if any((lt := self._taint.inspect_tensor(x)[0]) is None or lt[1] != 1 for x in cat_ts):
                self._taint.fail("Dynamic lm_head weight/bias dtype/readout bypass: assembling incomplete logits")
        if has_tag1 and op_name in _SCATTER_SLICE_OPS and len(args) >= 2 and isinstance(args[1], Tensor):
            lt_sc = self._taint.inspect_tensor(args[1])[0]
            if lt_sc is None or lt_sc[1] != 1:
                self._taint.fail("Dynamic lm_head weight/bias dtype/readout bypass: assembling incomplete logits")
        where_const_br = False
        if has_tag1 and op_name == "where" and len(args) >= 3:
            for br in (args[1], args[2]):
                if isinstance(br, Tensor) and br.numel() > 0:
                    lt_br = self._taint.inspect_tensor(br)[0]
                    if lt_br is None or lt_br[1] != 1:
                        is_sc0d = br.ndim == 0 and br.numel() == 1 and lt_br is None
                        if (not is_sc0d) and (not self._taint.is_const_tensor(br)):
                            self._taint.fail("Dynamic lm_head weight/bias dtype/readout bypass: incomplete logits")
                        where_const_br = True
                elif isinstance(br, (int, float, bool)):
                    where_const_br = True
        mark_exact = (op_name == "masked_fill") or where_const_br
        n_tag1_args = sum(1 for _, _, _, f1 in mut_t1_dts if f1) + sum(
            1 for h in src_hits if h[10] is not None and h[10][1] == 1 and not h[11]
        )
        n_rdep_args = n_tag1_args + mut_rdep_cnt + sum(
            1 for h in src_hits if h[10] is not None and h[10][1] == 13 and not h[11]
        )
        is_mf_noop = (
            op_name == "masked_fill_" and len(args) >= 2 and isinstance(args[1], Tensor)
            and _t_is_const_v80(args[1], 0, self._taint.is_zero_tensor)
        )
        is_partial_mf_ok = (
            op_name == "masked_fill_" and (not is_mf_noop) and len(mut_pos_ts) == 1
            and self._taint.try_record_partial_mf_ok(mut_pos_ts[0])
        )
        is_full_ow = op_name in _FULL_OVERWRITE_OPS or (is_mut_annih and not is_partial_mf_ok)
        for kt in kw_out_ts:
            self._taint.evict_nonperm(kt)
        if is_full_ow:
            for mt in mut_pos_ts:
                self._taint.evict_nonperm(mt)
        is_fe = op_name.startswith("_foreach_")
        for mt, odt, m_pos, mt_full1 in mut_t1_dts:
            pos_t1 = (m_pos in src_pos_full_tag1) if (is_fe and m_pos >= 0) else src_has_full_tag1
            lo_m, hi_m = self._taint.get_clamp_bounds(mt)
            nlo_m, nhi_m, rng_m = _next_clamp_interval_v80(
                op_name, 0, args, kw, lo_m, hi_m,
                is_one_t=self._taint.is_one_tensor, is_zero_t=self._taint.is_zero_tensor,
            )
            mt_ok = (mt_full1 or is_partial_mf_ok or is_mf_noop) and rng_m and _is_tag1_op_allowed_v80(
                op_name, 0, mt, args, kw, n_rdep_args,
                is_zero_t=self._taint.is_zero_tensor, is_one_t=self._taint.is_one_tensor,
                is_nz_t=self._taint.is_nonzero_tensor, get_interval=self._taint.get_clamp_bounds,
            )
            if (not mt_ok) or ((not pos_t1) and (is_full_ow or kw_out_ts)):
                self._taint.clear_clamp_bounds(mt)
                if self._taint.inspect_tensor(mt)[1]:
                    self._taint.add(mt, odt, 10, self._taint.cur_gen)
                elif not src_hits:
                    self._taint.add(mt, odt, 13, self._taint.cur_gen)
            elif op_name in _TAG1_PRESERVE_OPS:
                self._taint.set_clamp_bounds(mt, nlo_m, nhi_m, is_fake=is_fake)
                if op_name == "masked_fill_" and not is_mf_noop:
                    self._taint.mark_tag1_exact_only(mt)
        for mt, odt, m_pos in mut_t0_dts:
            pos_t0 = (m_pos in src_pos_full_tag0) if (is_fe and m_pos >= 0) else src_has_full_tag0
            if (not pos_t0) and (is_full_ow or kw_out_ts or op_name not in _BIT_COPY_OPS):
                self._taint.add(mt, odt, 10, self._taint.cur_gen)
        if not src_hits:
            return out
        tainted_idxs = {h[0] for h in src_hits if h[10] is not None and (not h[11])}
        op_has_primary_lm = any(
            h[9] and (h[10] is None or h[10][1] == 0) and (not h[11]) and _is_lm_weight_role_v80(op_name, h[0])
            for h in src_hits
        )
        is_num_conv = op_name in _NUM_CONVERT_OPS
        out_b: int | None = None
        for idx, pos, a_is_seq, a_len, t, in_bb, in_kv, in_kv_state, in_emb, in_primary_lm, taint, is_zw in src_hits:
            use_sel_payload = is_index and idx == 0
            is_tied_step_emb = in_emb and idx == 0 and self._is_tied_step_emb_op(op_name, args)
            need_out = use_sel_payload or (in_bb and is_cast) or (taint is not None)
            if need_out and out_b is None:
                out_b = sum(x.numel() * x.element_size() for x in base_out)
            t_read_b = t.numel() * t.element_size()
            if (
                op_name in ("scatter_", "scatter_add_", "scatter_reduce_", "scatter", "scatter_add")
                or op_name == "scatter_reduce"
            ) and idx == 3 and len(args) >= 3 and isinstance(args[2], Tensor):
                t_read_b = min(t.numel(), args[2].numel()) * t.element_size()
            elif (
                op_name in ("masked_scatter_", "masked_scatter")
                and idx == 2
                and len(args) >= 2
                and isinstance(args[1], Tensor)
            ):
                if (not is_fake) and t.device.type == "cpu" and args[1].device.type == "cpu":
                    dst_sh = out.shape if isinstance(out, Tensor) else args[1].shape
                    n_true = int(args[1].expand(dst_sh).count_nonzero().item())
                    t_read_b = min(t.numel(), n_true) * t.element_size()
                elif isinstance(out, Tensor):
                    t_read_b = min(t.numel(), out.numel()) * t.element_size()
            if in_emb:
                if use_sel_payload:
                    self.emb_read_bytes += out_b or 0
                elif not (in_primary_lm and op_name in _LM_PROJ_OPS):
                    self.bb_read_bytes += t_read_b
            if in_bb:
                self.bb_read_bytes += (out_b or 0) if use_sel_payload else t_read_b
                if is_cast and base_out and base_out[0].dtype != t.dtype:
                    self.cast_bytes += 2 * (out_b or 0)
            if in_kv:
                self.kv_read_bytes += (out_b or 0) if use_sel_payload else t_read_b
            if in_primary_lm:
                is_bias_op = taint is not None and taint[1] == 12 and (
                    op_name in ("add", "add_", "sub", "sub_", "rsub") and (has_tag1 or op_has_primary_lm)
                )
                if op_name in _LM_PROJ_OPS or is_bias_op:
                    self.lm_read_bytes += t_read_b
                elif not in_emb:
                    self.bb_read_bytes += (out_b or 0) if use_sel_payload else t_read_b
            if taint is not None:
                if has_tag1 and taint[1] in (8, 11) and (not t.dtype.is_floating_point) and (not is_num_conv):
                    continue
                targets = self._collect_targets(op_name, base_out or [], kw_out_ts, mut_pos_args, pos, a_is_seq, a_len)
                self._taint.enforce_and_propagate(
                    op_name, idx, t, taint, is_num_conv, is_tied_step_emb, in_kv_state,
                    op_has_untainted_bb, op_has_primary_lm, self._in_lm_head, len(tainted_idxs), targets,
                    is_zero_wt=is_zw, args=args, kw=kw, n_tag1_args=n_tag1_args,
                    n_readout_dep_args=n_rdep_args, mark_exact_only=mark_exact,
                    arg0_in_kv_state=arg0_in_kv_state, is_fake=is_fake,
                )
        return out
