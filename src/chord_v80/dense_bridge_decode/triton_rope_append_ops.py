# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fused 1-Launch RoPE + Masked KV-Append & O(1) Logical-Crop / Scrub Rollback Dispatchers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.triton_rope_append_src import (
    _load_triton_rope_append_module_v80,
    can_use_triton_rope_append_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

if TYPE_CHECKING:
    from chord_v80.dense_bridge_decode.cache import IncrementalLayerTreeStateV80

__all__ = [
    "apply_rotary_half_fp32_v80",
    "triton_append_kv_masked_v80",
    "triton_fused_rope_append_kv_v80",
    "triton_rollback_kv_tree_v80",
]


@torch.no_grad()
def apply_rotary_half_fp32_v80(x: Tensor, cos: Tensor, sin: Tensor, *, out_dtype: torch.dtype | None = None) -> Tensor:
    """Exact FP32-intermediate (FP64 for FP64 inputs) half-split RoPE matching Fused R bit-for-bit."""
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    d_half = int(x.size(-1)) // 2
    x_w = x.to(dtype=work_dt)
    c_w = cos.to(device=x.device, dtype=work_dt)
    s_w = sin.to(device=x.device, dtype=work_dt)
    x0, x1 = x_w[..., :d_half], x_w[..., d_half:]
    c0, c1 = c_w[..., :d_half], c_w[..., d_half:]
    s0, s1 = s_w[..., :d_half], s_w[..., d_half:]
    out = torch.cat((x0 * c0 - x1 * s0, x1 * c1 + x0 * s1), dim=-1)
    return out.to(dtype=x.dtype if out_dtype is None else out_dtype)


def _check_append_capacity_v80(
    state: IncrementalLayerTreeStateV80, t_new: int, vm_b: Tensor | None
) -> None:
    """Fail-closed capacity check (zero GPU sync unless host_len + t_new exceeds max_seq_len)."""
    max_host = max(state.host_row_lens) if state.host_row_lens else 0
    if max_host + t_new <= state.max_seq_len:
        return
    if vm_b is None:
        raise ValueError(f"Append length {max_host + t_new} exceeds cache max_seq_len={state.max_seq_len}")
    if not _is_fake_mode_active():
        max_new = int((state.row_lens_t + vm_b.to(torch.int64).sum(dim=1)).max().item())
        if max_new > state.max_seq_len:
            raise ValueError(f"Masked append length {max_new} exceeds cache max_seq_len={state.max_seq_len}")


@torch.no_grad()
def triton_fused_rope_append_kv_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cos: Tensor,
    sin: Tensor,
    state: IncrementalLayerTreeStateV80,
    *,
    valid_mask: Tensor | None = None,
    block_t: int = 16,
) -> Tensor | None:
    """1-launch fused FP32-intermediate RoPE(Q, K) + masked/unmasked KV write into ``state.k_buf``/``v_buf``.

    Returns rotated ``q_rot [B, H_q, T_new, D]`` on success (caller commits tree metadata & ``row_lens_t``),
    or ``None`` if PyTorch fallback is needed. Never mutates ``state.row_lens_t`` directly so callers keep
    full transactional rollback guarantees.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D Q/K/V, got {q.ndim}D/{k.ndim}D/{v.ndim}D")
    b_sz, h_q, t_new, d_h = (int(q.size(s)) for s in range(4))
    exp_kv = (state.batch_size, state.num_kv_heads, t_new, state.head_dim)
    if b_sz != state.batch_size or d_h != state.head_dim:
        raise ValueError("Q shape mismatch with IncrementalLayerTreeStateV80")
    if tuple(k.shape) != exp_kv or tuple(v.shape) != exp_kv:
        raise ValueError(f"K/V shape mismatch: got {tuple(k.shape)}/{tuple(v.shape)}, expected {exp_kv}")
    dev = state.k_buf.device
    if q.device != dev or k.device != dev or v.device != dev or cos.device != dev or sin.device != dev:
        raise ValueError(
            f"Device mismatch: state={dev}, Q/K/V/cos/sin={(q.device, k.device, v.device, cos.device, sin.device)}"
        )
    vm_b: Tensor | None = None
    if valid_mask is not None:
        if valid_mask.ndim != 2 or tuple(valid_mask.shape) != (b_sz, t_new):
            raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != {(b_sz, t_new)}")
        vm_b = valid_mask.to(device=state.device, dtype=torch.bool)
    if t_new == 0:
        return torch.empty_like(q)
    _check_append_capacity_v80(state, t_new, vm_b)
    if (
        not can_use_triton_rope_append_v80(q, state.k_buf, head_dim=d_h)
        or not can_use_triton_rope_append_v80(k, state.k_buf, head_dim=d_h)
        or not can_use_triton_rope_append_v80(v, state.v_buf, head_dim=d_h)
    ):
        return None
    mod = _load_triton_rope_append_module_v80()
    if mod is None:
        return None

    if cos.ndim != sin.ndim or tuple(cos.shape) != tuple(sin.shape):
        return None

    def _norm_cs_4d(t: Tensor) -> Tensor | None:
        if t.ndim == 2:
            return t[None, None, :, :]
        if t.ndim == 3:
            return t[:, None, :, :]
        if t.ndim == 4 and int(t.size(1)) == 1:
            return t
        return None

    cos_4d = _norm_cs_4d(cos)
    sin_4d = _norm_cs_4d(sin)
    if cos_4d is None or sin_4d is None:
        return None
    b_cs = int(cos_4d.size(0))
    if (
        b_cs not in (1, b_sz)
        or int(cos_4d.size(1)) != 1
        or int(cos_4d.size(2)) != t_new
        or int(cos_4d.size(3)) != d_h
        or tuple(sin_4d.shape) != tuple(cos_4d.shape)
    ):
        return None
    shared_cs = b_cs == 1

    dev = state.device
    q_c = q.contiguous()
    # Keep k in original input dtype so rotation runs in FP32 BEFORE casting to state.kv_dtype (P1-9 parity!).
    k_c = k.contiguous()
    v_c = v.to(device=dev, dtype=state.kv_dtype).contiguous()
    cos_c = cos_4d.squeeze(1).to(device=dev, dtype=torch.float32).contiguous()
    sin_c = sin_4d.squeeze(1).to(device=dev, dtype=torch.float32).contiguous()
    q_out = torch.empty_like(q_c)

    has_vm = vm_b is not None
    if vm_b is not None:
        vm_i8 = vm_b.to(torch.int8).contiguous()
        rel_pos = (vm_b.to(torch.int64).cumsum(dim=1) - 1).contiguous()
    else:
        vm_i8 = state.row_lens_t
        rel_pos = state.row_lens_t

    bt = max(1, int(block_t))
    grid = (b_sz * (h_q + state.num_kv_heads), (t_new + bt - 1) // bt)
    mod._triton_fused_rope_append_kv_kernel[grid](
        q_c, k_c, v_c, cos_c, sin_c,
        q_out, state.k_buf, state.v_buf,
        state.row_lens_t, vm_i8, rel_pos,
        t_new, h_q, state.num_kv_heads, state.max_seq_len,
        HAS_VM=has_vm, SHARED_CS=shared_cs, BLOCK_T=bt, D_HALF=d_h // 2,
        num_warps=1, num_stages=1, enable_fp_fusion=False, maxnreg=128,
    )
    return q_out


@torch.no_grad()
def triton_append_kv_masked_v80(
    state: IncrementalLayerTreeStateV80,
    k_kv: Tensor,
    v_kv: Tensor,
    *,
    valid_mask: Tensor | None = None,
    block_t: int = 16,
) -> bool:
    """1-launch 2D-parallel masked/unmasked KV write into ``state.k_buf``/``v_buf`` (0 Python batch loop)."""
    if k_kv.ndim != 4 or v_kv.ndim != 4:
        raise ValueError(f"Expected 4D K/V, got {k_kv.ndim}D/{v_kv.ndim}D")
    t_new = int(k_kv.size(2))
    exp_kv = (state.batch_size, state.num_kv_heads, t_new, state.head_dim)
    if tuple(k_kv.shape) != exp_kv or tuple(v_kv.shape) != exp_kv:
        raise ValueError(f"K/V shape mismatch: got {tuple(k_kv.shape)}/{tuple(v_kv.shape)}, expected {exp_kv}")
    dev = state.k_buf.device
    if k_kv.device != dev or v_kv.device != dev:
        raise ValueError(f"Device mismatch: state={dev}, K/V={(k_kv.device, v_kv.device)}")
    vm_b: Tensor | None = None
    if valid_mask is not None:
        if valid_mask.ndim != 2 or tuple(valid_mask.shape) != (state.batch_size, t_new):
            raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != {(state.batch_size, t_new)}")
        vm_b = valid_mask.to(device=state.device, dtype=torch.bool)
    if t_new < 1:
        return True
    _check_append_capacity_v80(state, t_new, vm_b)
    if not can_use_triton_rope_append_v80(k_kv, state.k_buf, head_dim=state.head_dim):
        return False
    mod = _load_triton_rope_append_module_v80()
    if mod is None:
        return False
    dev = state.device
    k_c = k_kv.to(device=dev, dtype=state.kv_dtype).contiguous()
    v_c = v_kv.to(device=dev, dtype=state.kv_dtype).contiguous()
    has_vm = vm_b is not None
    if vm_b is not None:
        vm_i8 = vm_b.to(torch.int8).contiguous()
        rel_pos = (vm_b.to(torch.int64).cumsum(dim=1) - 1).contiguous()
    else:
        vm_i8 = state.row_lens_t
        rel_pos = state.row_lens_t
    bt = max(1, int(block_t))
    grid = (state.batch_size * state.num_kv_heads, (t_new + bt - 1) // bt)
    mod._triton_append_kv_masked_kernel[grid](
        k_c, v_c, state.k_buf, state.v_buf, state.row_lens_t, vm_i8, rel_pos,
        t_new, state.num_kv_heads, state.max_seq_len,
        HAS_VM=has_vm, BLOCK_T=bt, D_HEAD=state.head_dim,
        num_warps=1, num_stages=1, enable_fp_fusion=False, maxnreg=128,
    )
    return True


@torch.no_grad()
def triton_rollback_kv_tree_v80(
    state: IncrementalLayerTreeStateV80,
    target_lens: Tensor,
    *,
    zero_kv: bool = False,
    sync_host_lens: list[int] | None = None,
) -> bool:
    """Zero-replay crop rollback: ``O(1)`` logical crop (``zero_kv=False``) or ``O(Delta_T)`` scrub (``zero_kv=True``).

    Always keeps ``state.host_row_lens`` / ``state.host_row_leaves`` consistent with device state (pass
    ``sync_host_lens`` for zero-sync host metadata updates inside CUDA Graph / hot speculative decode).
    """
    if target_lens.ndim != 1 or int(target_lens.size(0)) != state.batch_size:
        raise ValueError(f"target_lens must be [B={state.batch_size}], got {tuple(target_lens.shape)}")
    if sync_host_lens is not None and len(sync_host_lens) != state.batch_size:
        raise ValueError(f"sync_host_lens length {len(sync_host_lens)} != batch_size {state.batch_size}")
    if (
        sync_host_lens is None
        and not _is_fake_mode_active()
        and state.device.type == "cuda"
        and torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("sync_host_lens must be provided during CUDA Graph capture")
    tgt_c = target_lens.to(device=state.device, dtype=torch.int64).contiguous()
    if can_use_triton_rope_append_v80(state.k_buf, state.k_buf, head_dim=state.head_dim):
        mod = _load_triton_rope_append_module_v80()
        if mod is not None:
            const_i8 = state.is_exact_const.view(torch.int8)
            c_hi = state.c_cent_hi if state.n_cross_nodes > 0 else state.dummy_cross_buf
            mod._triton_rollback_kv_tree_kernel[(state.batch_size,)](
                state.k_buf, state.v_buf,
                state.counts, state.k_min, state.k_max, state.k_mean, state.v_sum, state.radius, const_i8, c_hi,
                state.level_offsets_t, state.row_lens_t, state.row_leaves_t, tgt_c,
                state.sink_len, state.page_size, state.max_seq_len, state.num_kv_heads,
                state.num_levels, state.n_nodes, state.n_cross_nodes, state.cross_start_offset, state.min_cross_level,
                ZERO_KV=bool(zero_kv), D_HEAD=state.head_dim,
                num_warps=1, num_stages=1, enable_fp_fusion=False, maxnreg=128,
            )
            if sync_host_lens is not None:
                clamped = [max(0, min(int(t), ol)) for t, ol in zip(sync_host_lens, state.host_row_lens, strict=True)]
                state.host_row_lens = clamped
                state.host_row_leaves = [max(0, cl - state.sink_len) // state.page_size for cl in clamped]
            elif not _is_fake_mode_active():
                state.host_row_lens = [int(v) for v in state.row_lens_t.detach().to("cpu").tolist()]
                state.host_row_leaves = [int(v) for v in state.row_leaves_t.detach().to("cpu").tolist()]
            return True
    return False
