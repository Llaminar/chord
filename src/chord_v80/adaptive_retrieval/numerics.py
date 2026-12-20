# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device rounding envelopes, QKV shape checks, document runs, and directional bank."""

from __future__ import annotations

import weakref
from typing import Any

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveDyadicConfigV80,
    AdaptiveTreeLayoutV80,
    _is_fake_mode_active,
    compute_adaptive_tree_layout_v80,
)


def _rounding_consts(work_dt: torch.dtype, d_k: int) -> tuple[float, float, float]:
    """Return `(c_dot, c_norm_mul, tiny_pad)` conservative outward rounding constants for `work_dt` (`B02`/`B03`)."""
    fi = torch.finfo(work_dt)
    eps = float(fi.eps)
    tiny = float(fi.tiny)
    # Higham dot-product gamma_n <= 2*(d_k + 4)*eps (valid for all d_k <= 65536 in FP32/FP64)
    c_dot = 4.0 * float(d_k + 4) * eps
    c_norm_mul = 1.0 + 8.0 * float(d_k + 4) * eps
    tiny_pad = 16.0 * tiny
    return c_dot, c_norm_mul, tiny_pad


def _validate_qkv_shapes(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    doc_ids: Tensor | None,
    cfg: AdaptiveDyadicConfigV80 | None = None,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, T, H, D] tensors for q, k, v; got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if not (q.is_floating_point() and k.is_floating_point() and v.is_floating_point()):
        raise ValueError(f"q, k, v must be floating-point tensors, got {q.dtype}, {k.dtype}, {v.dtype}")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    if int(k.size(0)) != bsz or int(v.size(0)) != bsz:
        raise ValueError("Batch size mismatch across q, k, v")
    if int(k.size(1)) != t_len or int(v.size(1)) != t_len:
        raise ValueError("Sequence length mismatch across q, k, v")
    h_kv = int(k.size(2))
    if int(v.size(2)) != h_kv:
        raise ValueError(f"k and v must share H_kv, got {h_kv} vs {int(v.size(2))}")
    if h_kv <= 0 or h_q <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")
    if int(k.size(3)) != d_k:
        raise ValueError(f"Head dim mismatch between q ({d_k}) and k ({int(k.size(3))})")
    d_v = int(v.size(3))
    if d_k <= 0 or d_v <= 0:
        raise ValueError(f"Head dims must be > 0, got d_k={d_k}, d_v={d_v}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"Device mismatch across q ({q.device}), k ({k.device}), v ({v.device})")
    if cfg is not None and cfg.envelope_mode == "box_ball_pair" and cfg.rotary_dim > 0:
        rot_eff = min(cfg.rotary_dim, d_k)
        if rot_eff % 2 != 0:
            raise ValueError(
                f"Effective rotary_dim=min(cfg.rotary_dim={cfg.rotary_dim}, d_k={d_k})={rot_eff} must be even for "
                "box_ball_pair!"
            )
    if doc_ids is not None:
        if doc_ids.ndim != 2 or tuple(doc_ids.shape) != (bsz, t_len):
            raise ValueError(f"doc_ids must have shape ({bsz}, {t_len}), got {tuple(doc_ids.shape)}")
        if doc_ids.device != q.device:
            raise ValueError(f"doc_ids device {doc_ids.device} != q device {q.device}")
        if doc_ids.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
            raise ValueError(f"doc_ids must be an integer tensor (not bool/float), got {doc_ids.dtype}")
    return bsz, t_len, h_q, h_kv, d_k, d_v


_DOC_RUN_PROVENANCE: dict[int, tuple[weakref.ref[Tensor], tuple[Any, ...]]] = {}


def _record_doc_run_provenance(seg_start: Tensor, payload: tuple[Any, ...]) -> None:
    """Register host-sync-free provenance for `seg_start` keyed by `id()` with automatic weakref cleanup (`R3-07`)."""
    tid = id(seg_start)

    def _cleanup(_ref: Any, key: int = tid) -> None:
        entry = _DOC_RUN_PROVENANCE.get(key)
        if entry is not None and entry[0] is _ref:
            _DOC_RUN_PROVENANCE.pop(key, None)

    _DOC_RUN_PROVENANCE[tid] = (weakref.ref(seg_start, _cleanup), payload)


def _lookup_doc_run_provenance(seg_start: Tensor) -> tuple[Any, ...] | None:
    """Look up live provenance for `seg_start` by exact object identity with ZERO tensor ops (`R3-07`)."""
    entry = _DOC_RUN_PROVENANCE.get(id(seg_start))
    if entry is None:
        return None
    ref_obj, payload = entry
    if ref_obj() is not seg_start:
        return None
    return payload


def _tensor_sig(t: Tensor) -> tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str]:
    """Host-sync-free tensor provenance signature `(ptr, shape, stride, offset, _version, is_inf, dev, dtype)`
    (`R3-02`, `R3-07`).
    """
    ver, is_inf = _tensor_version_safe(t)
    ptr = 0 if _is_fake_mode_active() else int(t.data_ptr())
    return (ptr, tuple(t.shape), tuple(t.stride()), int(t.storage_offset()), ver, is_inf, str(t.device), str(t.dtype))


def _tensor_matches_sig(
    t: Tensor,
    saved_sig: tuple[int, tuple[int, ...], tuple[int, ...], int, int, bool, str, str],
    saved_ref: weakref.ref[Tensor] | None,
) -> bool:
    """Verify `t` matches `saved_sig` with live-object liveness guard and ZERO CUDA host syncs (`R3-07`)."""
    if _tensor_sig(t) != saved_sig:
        return False
    orig = saved_ref() if saved_ref is not None else None
    if orig is None:
        return False
    if orig is t:
        return True
    if _is_fake_mode_active():
        return False
    return _tensor_sig(orig) == saved_sig


def compute_doc_runs_device_v80(
    bsz: int,
    t_len: int,
    device: torch.device,
    doc_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Pure-device `O(T)` contiguous document run boundaries `(seg_start, seg_end)` (`#666` pure)."""
    if t_len == 0:
        empty = torch.empty((bsz, 0), device=device, dtype=torch.int64)
        empty_e = torch.empty((bsz, 0), device=device, dtype=torch.int64)
        ss_sig = _tensor_sig(empty)
        se_sig = _tensor_sig(empty_e)
        if doc_ids is None:
            _record_doc_run_provenance(empty, ("single_doc", bsz, 0, ss_sig, weakref.ref(empty_e), se_sig))
        else:
            _record_doc_run_provenance(
                empty, ("doc_ids", _tensor_sig(doc_ids), weakref.ref(doc_ids), ss_sig, weakref.ref(empty_e), se_sig)
            )
        return empty, empty_e
    if doc_ids is None:
        seg_start = torch.zeros((bsz, t_len), device=device, dtype=torch.int64)
        seg_end = torch.full((bsz, t_len), t_len, device=device, dtype=torch.int64)
        _record_doc_run_provenance(
            seg_start,
            (
                "single_doc",
                bsz,
                t_len,
                _tensor_sig(seg_start),
                weakref.ref(seg_end),
                _tensor_sig(seg_end),
            ),
        )
        return seg_start, seg_end

    pos = torch.arange(t_len, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, t_len)
    if t_len == 1:
        seg_start = torch.zeros((bsz, 1), device=device, dtype=torch.int64)
        seg_end = torch.ones((bsz, 1), device=device, dtype=torch.int64)
        _record_doc_run_provenance(
            seg_start,
            (
                "doc_ids",
                _tensor_sig(doc_ids),
                weakref.ref(doc_ids),
                _tensor_sig(seg_start),
                weakref.ref(seg_end),
                _tensor_sig(seg_end),
            ),
        )
        return seg_start, seg_end

    is_start = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
    is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    start_vals = torch.where(is_start, pos, torch.zeros_like(pos))
    seg_start = torch.cummax(start_vals, dim=1).values

    is_end = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
    is_end[:, :-1] = doc_ids[:, :-1] != doc_ids[:, 1:]
    end_vals = torch.where(is_end, pos + 1, torch.full_like(pos, t_len))
    seg_end = torch.cummin(end_vals.flip(1), dim=1).values.flip(1)
    _record_doc_run_provenance(
        seg_start,
        (
            "doc_ids",
            _tensor_sig(doc_ids),
            weakref.ref(doc_ids),
            _tensor_sig(seg_start),
            weakref.ref(seg_end),
            _tensor_sig(seg_end),
        ),
    )
    return seg_start, seg_end


def _no_autocast_ctx(device: torch.device) -> Any:
    """Disable AMP autocast inside exact dot-product, norm, and envelope certification kernels (`R2-02`)."""
    dev_t = device.type if device.type in ("cuda", "cpu", "xpu", "mps") else "cpu"
    return torch.amp.autocast(device_type=dev_t, enabled=False)


def _tensor_version_safe(t: Tensor) -> tuple[int, bool]:
    """Read tensor `_version` safely, handling PyTorch inference-mode tensors without raising (`R2-08`)."""
    is_inf = bool(t.is_inference())
    return (-1 if is_inf else int(t._version)), is_inf


def _validate_layout_coverage_v80(layout: AdaptiveTreeLayoutV80, t_len: int, cfg: AdaptiveDyadicConfigV80) -> None:
    """Reject incompatible, under-sized, or overlapping layouts (`R2-01`, `R3-01`)."""
    expected = compute_adaptive_tree_layout_v80(t_len, cfg)
    if layout.seqlen < t_len:
        raise ValueError(f"Incompatible layout seqlen={layout.seqlen} < t_len={t_len} (`R2-01`)")
    if layout.n_levels < expected.n_levels:
        raise ValueError(
            f"Incompatible layout n_levels={layout.n_levels} < required {expected.n_levels} for t_len={t_len} (`R2-01`)"
        )
    if layout.total_slots < expected.total_slots:
        raise ValueError(
            f"Incompatible layout total_slots={layout.total_slots} < required {expected.total_slots} (`R2-01`)"
        )
    if (
        len(layout.level_widths) != layout.n_levels
        or len(layout.level_caps) != layout.n_levels
        or len(layout.level_offsets) != layout.n_levels
        or len(layout.level_quotas) != layout.n_levels
    ):
        raise ValueError("Malformed layout tuple lengths (`R2-01`)")
    # Validate EVERY level's canonical width, non-negative cap, contiguous non-overlapping offset,
    # and exact containment within `[0, layout.total_slots)` (`R3-01`)!
    running_off = 0
    for lvl in range(layout.n_levels):
        w_lvl = layout.level_widths[lvl]
        c_lvl = layout.level_caps[lvl]
        o_lvl = layout.level_offsets[lvl]
        q_lvl = layout.level_quotas[lvl]
        exp_w = cfg.page_size << lvl
        if w_lvl != exp_w:
            raise ValueError(f"Incompatible layout level_widths[{lvl}]={w_lvl} != {exp_w} (`R3-01`)")
        if c_lvl < 0:
            raise ValueError(f"Negative layout level_caps[{lvl}]={c_lvl} (`R3-01`)")
        if o_lvl != running_off:
            raise ValueError(
                f"Overlapping/non-canonical layout level_offsets[{lvl}]={o_lvl} != expected {running_off} (`R3-01`)"
            )
        if o_lvl + c_lvl > layout.total_slots:
            raise ValueError(
                f"Layout level {lvl} interval [{o_lvl}, {o_lvl + c_lvl}) exceeds total_slots={layout.total_slots} "
                "(`R3-01`)"
            )
        if lvl < expected.n_levels:
            if c_lvl < expected.level_caps[lvl]:
                raise ValueError(
                    f"Incompatible layout level_caps[{lvl}]={c_lvl} < required {expected.level_caps[lvl]} (`R2-01`)"
                )
            if q_lvl != expected.level_quotas[lvl]:
                raise ValueError(f"Incompatible layout level_quotas[{lvl}] (`R2-01`)")
        elif q_lvl < 0:
            raise ValueError(f"Negative layout level_quotas[{lvl}]={q_lvl} (`R3-01`)")
        running_off += c_lvl
    if running_off != layout.total_slots:
        raise ValueError(f"Layout total_slots={layout.total_slots} != sum(level_caps)={running_off} (`R3-01`)")


def _safe_l2_norm_ub(x: Tensor, dim: int = -1) -> Tensor:
    """Overflow/underflow-safe conservative UPPER BOUND on Euclidean norm `||x||_2` (`B02`, `R2-02`)."""
    with _no_autocast_ctx(x.device):
        xf = x.to(dtype=torch.float32) if x.dtype not in (torch.float32, torch.float64) else x
        d_dim = int(xf.size(dim))
        _, c_mul, tiny_pad = _rounding_consts(xf.dtype, max(1, d_dim))
        x_abs = xf.abs()
        m = x_abs.amax(dim=dim, keepdim=True)
        m_pos = (m > 0.0) & torch.isfinite(m)
        m_safe = torch.where(m_pos, m, torch.ones_like(m))
        scaled = torch.where(m_pos, xf / m_safe, torch.zeros_like(xf))
        nrm = m.squeeze(dim) * torch.sqrt((scaled * scaled).sum(dim=dim))
        # Outward rounding factor guarantees `nrm_ub >= exact ||x||_2`!
        nrm_ub = nrm * c_mul + tiny_pad
        all_fin = torch.isfinite(xf).all(dim=dim)
        inf_val = torch.full_like(nrm_ub, float("inf"))
        return torch.where(all_fin, torch.where(m.squeeze(dim) > 0.0, nrm_ub, torch.zeros_like(nrm_ub)), inf_val)


def _rotary_pair_norms_ub(x: Tensor, rotary_dim: int, rope_layout: str) -> Tensor:
    """Conservative UPPER BOUND on 2D rotary-pair Euclidean norms `[..., rotary_dim // 2]` (`B02`, `R2-02`)."""
    with _no_autocast_ctx(x.device):
        half = rotary_dim // 2
        xr = x[..., :rotary_dim]
        if xr.dtype not in (torch.float32, torch.float64):
            xr = xr.to(dtype=torch.float32)
        _, c_mul, tiny_pad = _rounding_consts(xr.dtype, 2)
        if rope_layout == "split_half":
            x0 = xr[..., :half]
            x1 = xr[..., half:rotary_dim]
        else:
            x0 = xr[..., 0:rotary_dim:2]
            x1 = xr[..., 1:rotary_dim:2]
        m = torch.maximum(x0.abs(), x1.abs())
        m_pos = (m > 0.0) & torch.isfinite(m)
        m_safe = torch.where(m_pos, m, torch.ones_like(m))
        s0 = torch.where(m_pos, x0 / m_safe, torch.zeros_like(x0))
        s1 = torch.where(m_pos, x1 / m_safe, torch.zeros_like(x1))
        nrm = m * torch.sqrt(s0 * s0 + s1 * s1)
        nrm_ub = nrm * c_mul + tiny_pad
        fin = torch.isfinite(x0) & torch.isfinite(x1)
        return torch.where(
            fin, torch.where(m > 0.0, nrm_ub, torch.zeros_like(nrm_ub)), torch.full_like(nrm_ub, float("inf"))
        )


def _build_default_dir_bank_device(
    h_kv: int,
    d_k: int,
    cfg: AdaptiveDyadicConfigV80,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Deterministic unit-norm directional bank `[H_kv, K_dir, D]` for fixed K9 / beam K9 arms (`#666` pure)."""
    k_dir = cfg.num_dir_inv + cfg.num_dir_full
    if k_dir == 0:
        return torch.empty((h_kv, 0, d_k), device=device, dtype=dtype)
    work_dt = torch.float64 if dtype == torch.float64 else torch.float32
    d_ar = torch.arange(d_k, device=device, dtype=work_dt)
    h_ar = torch.arange(h_kv, device=device, dtype=work_dt).view(h_kv, 1, 1)
    k_ar = torch.arange(k_dir, device=device, dtype=work_dt).view(1, k_dir, 1)
    phase = (k_ar + 1.0) * 1.618033988749895 + (h_ar + 1.0) * 0.7320508075688772
    raw = torch.cos(phase * (d_ar.view(1, 1, d_k) + 1.0) + 0.5 * k_ar)
    if cfg.num_dir_inv > 0 and cfg.rotary_dim > 0 and cfg.rotary_dim < d_k:
        inv_mask = (torch.arange(k_dir, device=device) < cfg.num_dir_inv).view(1, k_dir, 1)
        rot_mask = (torch.arange(d_k, device=device) < cfg.rotary_dim).view(1, 1, d_k)
        raw = torch.where(inv_mask & rot_mask, torch.zeros_like(raw), raw)
    nrm = _safe_l2_norm_ub(raw, dim=-1).unsqueeze(-1).clamp_min(1e-12)
    return (raw / nrm).to(dtype=dtype)
