# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Structural syntax-margin self-distillation anchoring (zero-[N,V] recomputing hinge loss, Astra §7.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.skill_discovery.stage1b.tiled_token_kd import _tile_bounds, _tile_logits_f64

SYNTAX_CLASS_NAMES_V80: tuple[str, ...] = (
    "other",
    "newline_indent",
    "delimiter",
    "keyword_def_ret",
    "eos",
)
_DELIM_BYTES: frozenset[int] = frozenset(b"()[]{}:,;")
_STRUCT_KEYWORDS: frozenset[bytes] = frozenset(
    (b"def", b"return", b"class", b"if", b"elif", b"else", b"for", b"while", b"try", b"except", b"with", b"yield")
)


def _classify_single_raw_bytes(raw: bytes | None, tid: int, eos_token_id: int | None) -> int:
    if eos_token_id is not None and tid == int(eos_token_id):
        return 4
    if not raw:
        return 0
    if b"\n" in raw or b"\r" in raw or b"\t" in raw or raw.startswith(b"  ") or raw == b" ":
        return 1
    if any(ch in _DELIM_BYTES for ch in raw):
        return 2
    if raw.strip() in _STRUCT_KEYWORDS:
        return 3
    return 0


def build_syntax_class_lut_v80(
    raw_bytes_map: Sequence[bytes | None] | Mapping[int, bytes | None],
    *,
    eos_token_id: int | None = None,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build 1D on-device syntax-class LUT once from host vocab metadata (ZERO GPU->CPU syncs!)."""
    if isinstance(raw_bytes_map, Mapping):
        max_id = max((int(k) for k in raw_bytes_map if int(k) >= 0), default=-1)
        if eos_token_id is not None:
            max_id = max(max_id, int(eos_token_id))
        lut_len = max(1, max_id + 1)
        lut = [
            _classify_single_raw_bytes(raw_bytes_map.get(tid, None), tid, eos_token_id)
            for tid in range(lut_len)
        ]
    else:
        lut_len = max(1, len(raw_bytes_map), (int(eos_token_id) + 1) if eos_token_id is not None else 0)
        n_seq = len(raw_bytes_map)
        lut = [
            _classify_single_raw_bytes(raw_bytes_map[tid] if tid < n_seq else None, tid, eos_token_id)
            for tid in range(lut_len)
        ]
    return torch.tensor(lut, dtype=torch.int64, device=device)


def classify_syntax_token_classes_v80(
    token_ids: Tensor,
    raw_bytes_map: Sequence[bytes | None] | Mapping[int, bytes | None] | None = None,
    *,
    eos_token_id: int | None = None,
    class_lut: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Vectorized on-device classification into 5 syntax classes (ZERO token_ids.tolist() host sync!)."""
    if class_lut is not None:
        lut_t = class_lut.to(device=token_ids.device, dtype=torch.int64)
    elif raw_bytes_map is not None:
        lut_t = build_syntax_class_lut_v80(raw_bytes_map, eos_token_id=eos_token_id, device=token_ids.device)
    else:
        raise ValueError("classify_syntax_token_classes_v80 requires raw_bytes_map or class_lut")
    n_lut = int(lut_t.shape[0])
    ids64 = token_ids.to(dtype=torch.int64)
    in_rng = (ids64 >= 0) & (ids64 < n_lut)
    safe_ids = ids64.clamp(0, max(0, n_lut - 1))
    cls_t = torch.where(in_rng, lut_t[safe_ids], torch.zeros_like(ids64))
    struct_mask = (cls_t > 0).to(dtype=torch.float32)
    return cls_t, struct_mask


@torch.no_grad()
def precompute_pristine_syntax_margins_v80(
    h_ref: Tensor,
    lm_weight: Tensor,
    structural_mask: Tensor,
    *,
    lm_bias: Tensor | None = None,
    margin_cap: float = 0.25,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
) -> dict[str, Tensor]:
    """Zero-[N,V] tiled extraction of pristine winner ``a_i``, margin ``m_i^R``, and hinge target ``tau_i``."""
    if h_ref.ndim != 2:
        raise ValueError(f"Expected 2D h_ref [M, D], got {tuple(h_ref.shape)}")
    n_rows, v_size = int(h_ref.shape[0]), int(lm_weight.shape[0])
    dev = h_ref.device
    r_ch, v_ch = _tile_bounds(n_rows, v_size, row_tile_size, vocab_tile_size)

    top1_val = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
    top1_id = torch.zeros((n_rows,), dtype=torch.int64, device=dev)
    top2_val = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
    for r0 in range(0, n_rows, r_ch):
        r1 = min(n_rows, r0 + r_ch)
        hr = h_ref[r0:r1]
        t1v = torch.full((r1 - r0,), float("-inf"), dtype=torch.float64, device=dev)
        t1i = torch.zeros((r1 - r0,), dtype=torch.int64, device=dev)
        t2v = torch.full((r1 - r0,), float("-inf"), dtype=torch.float64, device=dev)
        for v0 in range(0, v_size, v_ch):
            v1 = min(v_size, v0 + v_ch)
            z = _tile_logits_f64(hr, lm_weight[v0:v1], None if lm_bias is None else lm_bias[v0:v1])
            k_loc = min(2, v1 - v0)
            vals, idxs = torch.topk(z, k=k_loc, dim=-1)
            c1v = vals[:, 0]
            c1i = idxs[:, 0] + v0
            c2v = vals[:, 1] if k_loc == 2 else torch.full_like(c1v, float("-inf"))
            better = c1v > t1v
            new_t2 = torch.where(better, torch.maximum(t1v, c2v), torch.maximum(t2v, c1v))
            t1v = torch.where(better, c1v, t1v)
            t1i = torch.where(better, c1i, t1i)
            t2v = new_t2
        top1_val[r0:r1] = t1v
        top1_id[r0:r1] = t1i
        top2_val[r0:r1] = t2v

    margin = (top1_val - top2_val).clamp_min(0.0)
    tau = torch.minimum(
        torch.full_like(margin, float(margin_cap)),
        0.5 * margin,
    )
    m64 = structural_mask.reshape(-1).to(device=dev, dtype=torch.float64).clamp_min(0.0)
    return {
        "winner_ids": top1_id,
        "pristine_margin": margin,
        "hinge_targets": tau,
        "structural_mask": m64,
    }


class _RecomputingSyntaxMarginHingeFn(torch.autograd.Function):
    """Exact zero-[N,V] recomputing structural margin hinge loss ``mean [tau_i - m_i^theta]_+^2``."""

    @staticmethod
    def forward(
        ctx: Any,
        h_cur: Tensor,
        win_ids: Tensor,
        tau_targets: Tensor,
        struct_mask: Tensor,
        lm_weight: Tensor,
        lm_bias: Tensor | None,
        row_tile_size: int,
        vocab_tile_size: int,
    ) -> Tensor:
        n_rows, v_size = int(h_cur.shape[0]), int(lm_weight.shape[0])
        dev = h_cur.device
        r_ch, v_ch = _tile_bounds(n_rows, v_size, row_tile_size, vocab_tile_size)
        h_d = h_cur.detach()
        w_d = lm_weight.detach()
        b_d = None if lm_bias is None else lm_bias.detach()
        raw_wid = win_ids.detach().to(device=dev, dtype=torch.int64)
        valid_wid = (raw_wid >= 0) & (raw_wid < v_size)
        wid = raw_wid.clamp(0, max(0, v_size - 1))
        tau = tau_targets.detach().to(device=dev, dtype=torch.float64)
        m64 = struct_mask.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0) * valid_wid.to(torch.float64)

        z_win = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        z_alt = torch.full((n_rows,), float("-inf"), dtype=torch.float64, device=dev)
        alt_id = torch.zeros((n_rows,), dtype=torch.int64, device=dev)

        for r0 in range(0, n_rows, r_ch):
            r1 = min(n_rows, r0 + r_ch)
            hr = h_d[r0:r1]
            wr = wid[r0:r1]
            zw = torch.zeros((r1 - r0,), dtype=torch.float64, device=dev)
            za = torch.full((r1 - r0,), float("-inf"), dtype=torch.float64, device=dev)
            ai = torch.zeros((r1 - r0,), dtype=torch.int64, device=dev)
            for v0 in range(0, v_size, v_ch):
                v1 = min(v_size, v0 + v_ch)
                z = _tile_logits_f64(hr, w_d[v0:v1], None if b_d is None else b_d[v0:v1])
                in_tile = (wr >= v0) & (wr < v1)
                loc = (wr - v0).clamp(0, v1 - v0 - 1).unsqueeze(-1)
                zw = zw + torch.where(in_tile, z.gather(1, loc).squeeze(-1), torch.zeros_like(zw))
                cols = torch.arange(v0, v1, dtype=torch.int64, device=dev).unsqueeze(0)
                z_masked = torch.where(cols == wr.unsqueeze(-1), torch.full_like(z, float("-inf")), z)
                tv, ti = z_masked.max(dim=-1)
                better = tv > za
                za = torch.where(better, tv, za)
                ai = torch.where(better, ti + v0, ai)
            z_win[r0:r1] = zw
            z_alt[r0:r1] = za
            alt_id[r0:r1] = ai

        margin_cur = z_win - z_alt
        viol = (tau - margin_cur).clamp_min(0.0)
        m_sum = m64.sum()
        denom = torch.where(m_sum > 0.0, m_sum, torch.ones_like(m_sum))
        loss = torch.where(m_sum > 0.0, ((viol * viol) * m64).sum() / denom, torch.zeros_like(m_sum))
        ctx.save_for_backward(wid, alt_id, viol, m64, denom, w_d)
        ctx.h_dtype = h_cur.dtype
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        wid, alt_id, viol, m64, denom, w_d = ctx.saved_tensors
        # Exact subgradient: d([tau - (z_win - z_alt)]_+^2)/dh = 2 * viol * (W_alt - W_win)
        v_lim = max(0, int(w_d.shape[0]) - 1)
        safe_wid = wid.clamp(0, v_lim)
        safe_alt = alt_id.clamp(0, v_lim)
        w_win = w_d.index_select(0, safe_wid).to(torch.float64)
        w_alt = w_d.index_select(0, safe_alt).to(torch.float64)
        coeff = (2.0 * grad_out.to(torch.float64) * viol * m64 / denom).unsqueeze(-1)
        grad_h = coeff * (w_alt - w_win)
        return grad_h.to(dtype=ctx.h_dtype), None, None, None, None, None, None, None


def chunked_syntax_margin_hinge_loss_v80(
    h_cur: Tensor,
    win_ids: Tensor,
    tau_targets: Tensor,
    structural_mask: Tensor,
    lm_weight: Tensor,
    *,
    lm_bias: Tensor | None = None,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
) -> Tensor:
    """Zero-[N,V] differentiable structural syntax-margin anchoring loss (Astra §7.3)."""
    if h_cur.ndim != 2:
        raise ValueError(f"Expected 2D h_cur [M, D], got {tuple(h_cur.shape)}")
    return _RecomputingSyntaxMarginHingeFn.apply(
        h_cur, win_ids, tau_targets, structural_mask, lm_weight, lm_bias, int(row_tile_size), int(vocab_tile_size)
    )
