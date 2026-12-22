# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strict Fail-Closed Retrieval Metadata Validation & Stage 1D Compute-Ratio Accounting (F09 & F10)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

__all__ = [
    "_INT_DTYPES_V80",
    "_annotate_stage1d_ratios_v80",
    "_check_monitor_v80",
    "_extract_needle_mask_v80",
    "_extract_needle_positions_v80",
    "_nonempty_remote_page_counts_v80",
    "_normalize_needle_spec_v80",
    "_pad_and_stack_hlt_pool",
    "_safe_compute_ratio_v80",
]

_INT_DTYPES_V80 = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _strict_int_v80(val: Any, label: str) -> int:
    """Strictly require a Python int (rejecting bool, float, str, None; F10)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an int (not bool/float/str); got {val!r}")
    return val


def _mark_span_in_row(mask: Tensor, row_idx: int | None, start: int, end_excl: int, t_len: int) -> None:
    """Strictly validate ``0 <= start < end_excl <= t_len`` (ZERO silent clipping) and mark True (F10)."""
    if start < 0 or end_excl > t_len or start >= end_excl:
        raise ValueError(f"Needle span [{start}, {end_excl}) invalid or out-of-bounds for T={t_len} (F10 fail-closed)")
    if row_idx is None:
        mask[:, start:end_excl].fill_(True)
    else:
        mask[row_idx, start:end_excl].fill_(True)


def _extract_needle_mask_v80(
    meta: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    batch_size: int,
    t_len: int,
    device: torch.device,
    *,
    require_present: bool = False,
    require_hop2: bool = False,
) -> Tensor | None:
    """Strictly parse retrieval metadata into ``[B, T]`` bool mask (rejects bool/float/OOB/reversed/missing hop)."""
    b_sz, t_n = max(1, int(batch_size)), max(0, int(t_len))
    hop1_mask = torch.zeros((b_sz, t_n), device=device, dtype=torch.bool)
    hop2_mask = torch.zeros((b_sz, t_n), device=device, dtype=torch.bool)
    if meta is None or t_n == 0:
        if require_present:
            raise ValueError("Missing required retrieval needle metadata (F10 fail-closed)")
        return None

    need_hop2 = bool(require_hop2)

    def _populate(m: Mapping[str, Any], row: int | None) -> None:
        nonlocal need_hop2
        is_2h_row = str(m.get("probe_mode", "")) == "two_hop_associative"
        if is_2h_row:
            need_hop2 = True
        n_span = m.get("needle_span")
        if n_span is not None:
            if not isinstance(n_span, Sequence) or isinstance(n_span, (str, bytes)) or len(n_span) != 2:
                raise ValueError(f"needle_span must be a 2-element int sequence; got {n_span!r}")
            s_i, e_i = _strict_int_v80(n_span[0], "needle_span[0]"), _strict_int_v80(n_span[1], "needle_span[1]")
            _mark_span_in_row(hop1_mask, row, s_i, e_i, t_n)
        for st_k, end_k, tgt_m, req_end in (
            ("needle_start_pos", "needle_pos", hop1_mask, False),
            ("hop2_start_pos", "hop2_pos", hop2_mask, is_2h_row or bool(require_hop2)),
        ):
            st_v, end_v = m.get(st_k), m.get(end_k)
            if end_v is not None:
                end_i = _strict_int_v80(end_v, end_k)
                if st_v is not None:
                    st_i = _strict_int_v80(st_v, st_k)
                    if st_i > end_i:
                        raise ValueError(f"Reversed span: {st_k}={st_i} > {end_k}={end_i} (F10)")
                else:
                    st_i = end_i
                _mark_span_in_row(tgt_m, row, st_i, end_i + 1, t_n)
            elif st_v is not None:
                if req_end:
                    raise ValueError(f"Two-hop metadata has {st_k} without required {end_k} (F10 fail-closed)")
                st_i = _strict_int_v80(st_v, st_k)
                _mark_span_in_row(tgt_m, row, st_i, st_i + 1, t_n)

        for key in ("needle_positions", "needle_token_positions", "target_positions"):
            val = m.get(key)
            if val is None:
                continue
            if isinstance(val, Tensor):
                if val.dtype not in _INT_DTYPES_V80:
                    raise ValueError(f"{key} tensor must have integer dtype (not bool/float); got {val.dtype}")
                if val.ndim not in (1, 2):
                    raise ValueError(f"{key} tensor must be 1D or 2D; got ndim={val.ndim} (F10)")
                if val.ndim == 2:
                    if row is not None or int(val.size(0)) != b_sz:
                        raise ValueError(f"2D {key} batch dim {int(val.size(0))} != batch_size={b_sz} (F10)")
                    for bi in range(b_sz):
                        for idx in val[bi].tolist():
                            _mark_span_in_row(hop1_mask, bi, int(idx), int(idx) + 1, t_n)
                else:
                    for idx in val.tolist():
                        _mark_span_in_row(hop1_mask, row, int(idx), int(idx) + 1, t_n)
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                if len(val) == 0:
                    continue
                has_nested = any(isinstance(it, Sequence) and not isinstance(it, (str, bytes)) for it in val)
                if has_nested:
                    if row is not None or len(val) != b_sz:
                        raise ValueError(f"Nested {key} length {len(val)} != batch_size={b_sz} (F10)")
                    for bi, sub in enumerate(val):
                        if not isinstance(sub, Sequence) or isinstance(sub, (str, bytes)):
                            raise ValueError(f"Mixed nested/scalar entries in {key} (F10)")
                        for idx in sub:
                            i_v = _strict_int_v80(idx, f"{key}[{bi}]")
                            _mark_span_in_row(hop1_mask, bi, i_v, i_v + 1, t_n)
                else:
                    for idx in val:
                        i_v = _strict_int_v80(idx, key)
                        _mark_span_in_row(hop1_mask, row, i_v, i_v + 1, t_n)
            else:
                raise ValueError(f"{key} must be a sequence or integer Tensor; got {type(val).__name__}")

    if isinstance(meta, Mapping):
        _populate(meta, None)
    else:
        if len(meta) != b_sz:
            raise ValueError(f"Per-example metadata sequence length {len(meta)} != batch_size={b_sz} (F10)")
        for bi, item in enumerate(meta):
            _populate(item, bi)

    mask = hop1_mask | hop2_mask
    if require_present:
        if need_hop2:
            if not bool(hop1_mask.any(dim=-1).all().item()):
                raise ValueError("Two-hop retrieval metadata missing hop-1 needle positions for >=1 example (F10)")
            if not bool(hop2_mask.any(dim=-1).all().item()):
                raise ValueError("Two-hop retrieval metadata missing hop-2 positions for >=1 example (F10)")
        elif not bool(mask.any(dim=-1).all().item()):
            keys_str = sorted(meta.keys()) if isinstance(meta, Mapping) else type(meta).__name__
            raise ValueError(f"Retrieval metadata missing valid needle token indices for >=1 example (keys={keys_str})")
    elif not bool(mask.any().item()):
        return None
    return mask


def _extract_needle_positions_v80(meta: Mapping[str, Any] | None, t_len: int) -> Tensor | None:
    """Backwards-compatible 1D union of needle token indices extracted from metadata."""
    mask = _extract_needle_mask_v80(meta, 1, t_len, torch.device("cpu"), require_present=False)
    if mask is None:
        return None
    pos = [i for i, flag in enumerate(mask[0].tolist()) if flag]
    return torch.tensor(pos, dtype=torch.int64) if pos else None


def _normalize_needle_spec_v80(
    spec: Tensor,
    batch_size: int,
    t_len: int,
    device: torch.device,
    *,
    require_bool: bool = False,
) -> Tensor:
    """Strictly normalize 2D bool or 1D/2D integer needle spec into ``[B, T]`` bool mask (FakeCUDA-safe; F10)."""
    if t_len <= 0 or int(spec.numel()) == 0:
        raise ValueError("needle_spec must be non-empty on a non-empty sequence (F10 fail-closed)")
    if spec.dtype == torch.bool:
        if spec.ndim != 2 or tuple(spec.shape) != (batch_size, t_len):
            raise ValueError(
                f"Boolean needle_mask must have exact shape {(batch_size, t_len)}; got {tuple(spec.shape)} (F10)"
            )
        return spec.to(device=device, dtype=torch.bool)
    if require_bool:
        raise ValueError(f"needle_mask must be a 2D bool tensor of shape {(batch_size, t_len)}; got {spec.dtype}")
    if spec.dtype not in _INT_DTYPES_V80:
        raise ValueError(f"needle_spec must be 2D bool or integer dtype Tensor; got {spec.dtype}")
    if spec.ndim not in (1, 2):
        raise ValueError(f"Integer needle_spec must be 1D or 2D; got ndim={spec.ndim} (F10)")
    idx = spec.to(device=device, dtype=torch.int64)
    if not is_fake(idx):
        lo_i, hi_i = int(idx.min().item()), int(idx.max().item())
        if lo_i < 0 or hi_i >= t_len:
            raise ValueError(f"needle_spec index [{lo_i}, {hi_i}] out-of-bounds [0, {t_len - 1}] (F10 fail-closed)")
    idx_safe = idx.clamp(0, t_len - 1)
    if idx.ndim == 1:
        row = torch.zeros((t_len,), device=device, dtype=torch.bool)
        row.scatter_(0, idx_safe, True)
        return row.unsqueeze(0).expand(batch_size, t_len).clone()
    if int(idx.size(0)) != batch_size:
        raise ValueError(f"2D needle_spec batch dim {int(idx.size(0))} != batch_size={batch_size} (F10)")
    mask = torch.zeros((batch_size, t_len), device=device, dtype=torch.bool)
    mask.scatter_(1, idx_safe, True)
    return mask


def _safe_compute_ratio_v80(cur: float, ref: float) -> tuple[float | None, bool]:
    """Fail-closed compute ratio vs reference: ``(None, True)`` on ``0/0``, ``(None, False)`` on ``cur>0, ref=0``."""
    if ref > 1.0e-12:
        r = cur / ref
        return r, abs(r - 1.0) <= 0.05 + 1.0e-12
    if cur <= 1.0e-12:
        return None, True
    return None, False


def _annotate_stage1d_ratios_v80(strat_results: dict[str, Any], *, has_two_hop: bool) -> None:
    """Attach all 6 main/two-hop/grand-total open & register ratios and strict equal-compute parity (F09)."""
    ref = strat_results["uniform_P2"]
    r_main = float(ref["total_open_page_splits"])
    r_main_reg = float(ref.get("total_register_reads", 0.0))
    r_th = float(ref["two_hop_open_page_splits"])
    r_th_reg = float(ref.get("two_hop_register_reads", 0.0))
    r_grand = float(ref["grand_total_open_page_splits"])
    r_grand_reg = float(ref["grand_total_register_reads"])
    has_active_ref = (r_grand > 1.0e-12) or (r_grand_reg > 1.0e-12)
    for st_d in strat_results.values():
        m_rat, m_ok = _safe_compute_ratio_v80(float(st_d["total_open_page_splits"]), r_main)
        mr_rat, mr_ok = _safe_compute_ratio_v80(float(st_d.get("total_register_reads", 0.0)), r_main_reg)
        th_rat, th_ok = _safe_compute_ratio_v80(float(st_d["two_hop_open_page_splits"]), r_th)
        thr_rat, thr_ok = _safe_compute_ratio_v80(float(st_d.get("two_hop_register_reads", 0.0)), r_th_reg)
        g_rat, g_ok = _safe_compute_ratio_v80(float(st_d["grand_total_open_page_splits"]), r_grand)
        gr_rat, gr_ok = _safe_compute_ratio_v80(float(st_d["grand_total_register_reads"]), r_grand_reg)
        st_d["main_open_ratio_vs_uniform_p2"] = m_rat
        st_d["realized_open_ratio_vs_uniform_p2"] = m_rat
        st_d["main_register_ratio_vs_uniform_p2"] = mr_rat
        st_d["two_hop_open_ratio_vs_uniform_p2"] = th_rat if has_two_hop else None
        st_d["two_hop_register_ratio_vs_uniform_p2"] = thr_rat if has_two_hop else None
        st_d["grand_total_open_ratio_vs_uniform_p2"] = g_rat
        st_d["grand_total_register_ratio_vs_uniform_p2"] = gr_rat
        st_d["equal_compute_matched_within_5pct"] = bool(
            has_active_ref and m_ok and mr_ok and g_ok and gr_ok and (th_ok and thr_ok if has_two_hop else True)
        )


def _check_monitor_v80(monitor: Any, stage: str) -> None:
    """Fail-closed Rule 3 GPU watchdog check at every observatory stage boundary."""
    if monitor is not None and bool(getattr(monitor, "stop_and_fix_triggered", False)):
        alerts = list(getattr(monitor, "stop_and_fix_alerts", []))
        raise RuntimeError(f"Rule 3 GPU monitor triggered stop-and-fix at {stage}: {alerts}")


def _nonempty_remote_page_counts_v80(tree: Any, cover: Any, h_q: int) -> Tensor:
    """Count strictly non-empty (count > 0 after peeling) remote bulk pages per ``(b, h_q, q)`` (F08)."""
    b_cur, h_kv = int(tree.counts.size(0)), int(tree.counts.size(1))
    g_rep, dev, q_len = h_q // h_kv, tree.counts.device, int(cover.p_hi_q.numel())
    if tree.n_leaves_valid <= 0:
        return torch.zeros((b_cur * h_q * q_len,), device=dev, dtype=torch.float64)
    ne = (tree.counts[:, :, : tree.n_leaves_valid] > 0.0).to(torch.int64)
    cs = torch.cat((torch.zeros((b_cur, h_kv, 1), device=dev, dtype=torch.int64), torch.cumsum(ne, dim=-1)), dim=-1)
    ne_q = cs.index_select(2, cover.p_hi_q.clamp(0, tree.n_leaves_valid))
    if g_rep > 1:
        ne_q = ne_q.repeat_interleave(g_rep, dim=1)
    return ne_q.to(torch.float64).reshape(-1)


def _pad_and_stack_hlt_pool(pool: list[Tensor], dev: torch.device) -> tuple[Tensor, Tensor]:
    """Pad variable-width leaf score rows to ``F_max``; valid leaves have ``score >= 0`` (invalid sentinel ``< 0``)."""
    f_max = max(int(t.size(-1)) for t in pool)
    p_scores: list[Tensor] = []
    p_valid: list[Tensor] = []
    for t_s in pool:
        cur_f = int(t_s.size(-1))
        valid_cur = t_s >= 0.0
        sc_cur = t_s.clamp_min(0.0)
        if cur_f < f_max:
            pad_z = torch.zeros((int(t_s.size(0)), f_max - cur_f), device=dev, dtype=torch.float64)
            p_scores.append(torch.cat((sc_cur, pad_z), dim=-1))
            p_valid.append(torch.cat((valid_cur, torch.zeros_like(pad_z, dtype=torch.bool)), dim=-1))
        else:
            p_scores.append(sc_cur)
            p_valid.append(valid_cur)
    return torch.cat(p_scores, dim=0), torch.cat(p_valid, dim=0)
