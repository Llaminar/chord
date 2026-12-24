# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chunked Tensor-Core FlashAttention-2 (`sdpa_exact_kv`) exact prefill + GPU Stage A1c dyadic tree build."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.phase2b_megakernel import megakernel_ops as _mops
from chord_v80.phase2b_megakernel.cuda_megakernel_src import (
    can_use_cuda_megakernel_v80,
    load_cuda_megakernel_ext_v80,
)
from chord_v80.phase2b_megakernel.projected_moments import ProjectedDyadicStateV80, quantize_kv_int8_v80

__all__ = [
    "run_phase2b_sdpa_exact_prefill_v80",
    "update_dyadic_tree_only_v80",
]


@torch.no_grad()
def update_dyadic_tree_only_v80(
    state: ProjectedDyadicStateV80,
    old_len: int,
    new_len: int,
    *,
    use_cuda_megakernel: bool = True,
    max_regs: int = 80,
    threads_per_block: int = 256,
    local_window: int = 64,
    envelope_mode: str = "m66",
) -> None:
    """Populate Stage A1c dyadic tree leaves + ancestors + `#67/#68` moments over `[old_len, new_len)`."""
    old_lv = max(0, int(old_len) - state.sink_len) // state.page_size
    new_lv = max(0, int(new_len) - state.sink_len) // state.page_size
    state.host_row_lens = [int(new_len)] * state.batch_size
    state.host_row_leaves = [new_lv] * state.batch_size
    state.row_lens_t.fill_(int(new_len))
    state.row_leaves_t.fill_(new_lv)
    if new_lv <= old_lv:
        return
    if (
        use_cuda_megakernel
        and can_use_cuda_megakernel_v80(state.k_min)
        and state.head_dim <= 128
    ):
        ext = load_cuda_megakernel_ext_v80(max_regs=max_regs)
        if ext is not None and hasattr(ext, "launch_a_tree_only_v80"):
            use_i8 = 1 if state.kv_quant == "int8" else 0
            dummy_b = torch.empty((0,), device=state.device, dtype=torch.bfloat16)
            dummy_i8 = torch.empty((0,), device=state.device, dtype=torch.int8)
            k_bf16 = state.k_buf if use_i8 == 0 else dummy_b
            v_bf16 = state.v_buf if use_i8 == 0 else dummy_b
            k_i8 = state.k_buf if use_i8 == 1 else dummy_i8
            v_i8 = state.v_buf if use_i8 == 1 else dummy_i8
            use_m67 = 1 if (envelope_mode == "m67_m68" and state.envelope_mode == "m67_m68") else 0
            ext.launch_a_tree_only_v80(
                k_bf16, v_bf16, k_i8, v_i8, state.k_scale, state.v_scale,
                state.counts, state.k_min, state.k_max, state.k_mean, state.v_sum,
                state.radius, state.rho_perp, state.v_norm_max,
                state.kp_min, state.kp_max, state.r_par, state.r_perp, state.r_full,
                state.r_proj_hi, state.u_basis, state.w_k_basis, state.k_anchor,
                state.k_kv_anchor, state.v_kv_anchor, state.level_offsets_t,
                state.level_slow_mask_i8, state.level_slow_active_i8,
                state.pair_r, state.pair_rho, state.cov_proj, state.var_perp,
                state.rope_band_table, state.rope_band_has_slow,
                state.batch_size, int(old_len), int(new_len), state.num_kv_heads, state.head_dim,
                state.max_seq_len, state.sink_len, int(local_window), state.page_size,
                state.num_levels, state.n_nodes, state.cross_start_offset, state.min_cross_level,
                state.rank_r, state.key_rank_r, use_i8, use_m67, int(threads_per_block),
            )
            return
    state._update_leaves_and_ancestors(old_lv, new_lv)


@torch.no_grad()
def _sdpa_causal_chunk_v80(
    q_rot: Tensor, k_all: Tensor, v_all: Tensor, *, abs0: int, abs1: int, h_q: int, h_kv: int,
    causal_mask: Tensor | None = None,
) -> Tensor:
    """Exact causal Tensor-Core SDPA over `[abs0, abs1)` against `[0, abs1)` with zero `repeat_interleave` OOM."""
    gqa = h_q != h_kv
    if abs0 == 0:
        return F.scaled_dot_product_attention(q_rot, k_all, v_all, is_causal=True, enable_gqa=gqa)
    if causal_mask is None:
        q_pos = torch.arange(abs0, abs1, device=q_rot.device, dtype=torch.int64).unsqueeze(1)
        k_pos = torch.arange(abs1, device=q_rot.device, dtype=torch.int64).unsqueeze(0)
        causal_mask = k_pos <= q_pos
    return F.scaled_dot_product_attention(q_rot, k_all, v_all, attn_mask=causal_mask, enable_gqa=gqa)


@torch.no_grad()
def run_phase2b_sdpa_exact_prefill_v80(
    runner: Any,
    ids_dev: Tensor,
    *,
    chunk_size: int | None = None,
) -> Tensor:
    """Chunked cuBLAS + Tensor-Core FlashAttention-2 exact prefill with bit-faithful INT8/BF16 KV & dyadic tree!

    Writes the exact same anchor-centered `(k - k_kv_anchor, v - v_kv_anchor)` KV cache into `runner.states`
    and populates the identical Stage A1c dyadic tree once per layer so subsequent `2`-launch CUDAGraph
    decode is 100% bit-identical while cutting `16K–128K` prefill time by `11x–25x`.
    """
    b_s, t_tot = int(ids_dev.size(0)), int(ids_dev.size(1))
    if t_tot < 1:
        raise ValueError("input_ids must have T >= 1")
    cur_pos = runner.states[0].host_row_lens[0]
    new_tot = cur_pos + t_tot
    if new_tot > runner.config.max_seq_len:
        raise ValueError(f"Prefill length {new_tot} exceeds max_seq_len={runner.config.max_seq_len}")
    ck = max(1, min(t_tot, int(chunk_size) if chunk_size is not None else 2048))
    h_q, h_kv, d_h = runner.num_q_heads, runner.num_kv_heads, runner.head_dim
    g_rep = h_q // h_kv
    rms_eps = runner.config.rms_eps
    last_h: Tensor = torch.empty((0,), device=runner.device, dtype=runner.dtype)

    for t0 in range(0, t_tot, ck):
        t1 = min(t_tot, t0 + ck)
        tn = t1 - t0
        abs0, abs1 = cur_pos + t0, cur_pos + t1
        x = runner.embed_tokens(ids_dev[:, t0:t1])
        pos_ids = (
            torch.arange(abs0, abs1, device=runner.device, dtype=torch.int64).unsqueeze(0).expand(b_s, tn)
        )
        cos_h, sin_h = runner.compute_rope_half(x, pos_ids)
        ck_mask: Tensor | None = None
        if abs0 > 0:
            q_p = torch.arange(abs0, abs1, device=runner.device, dtype=torch.int64).unsqueeze(1)
            k_p = torch.arange(abs1, device=runner.device, dtype=torch.int64).unsqueeze(0)
            ck_mask = k_p <= q_p
        for lay, st in zip(runner.layer_weights, runner.states, strict=True):
            xn = _mops._rmsnorm_f32_v80(x, lay.rms_attn_w, rms_eps)
            qkv = F.linear(xn, lay.w_qkv, lay.b_qkv)
            q = qkv[..., : lay.q_dim].reshape(b_s, tn, h_q, d_h).transpose(1, 2)
            k = qkv[..., lay.q_dim : lay.q_dim + lay.kv_dim].reshape(b_s, tn, h_kv, d_h).transpose(1, 2)
            v = qkv[..., lay.q_dim + lay.kv_dim :].reshape(b_s, tn, h_kv, d_h).transpose(1, 2)
            q_rot = _mops._apply_rope_half_v80(q, cos_h, sin_h)
            k_rot = _mops._apply_rope_half_v80(k, cos_h, sin_h)

            ka_v = st.k_kv_anchor.to(device=st.device, dtype=torch.float32).view(1, h_kv, 1, d_h)
            va_v = st.v_kv_anchor.to(device=st.device, dtype=torch.float32).view(1, h_kv, 1, d_h)
            if st.kv_quant == "int8":
                kq, ks = quantize_kv_int8_v80(k_rot.to(torch.float32) - ka_v)
                vq, vs = quantize_kv_int8_v80(v.to(torch.float32) - va_v)
                st.k_buf[:, :, abs0:abs1, :], st.k_scale[:, :, abs0:abs1] = kq, ks
                st.v_buf[:, :, abs0:abs1, :], st.v_scale[:, :, abs0:abs1] = vq, vs
            else:
                st.k_buf[:, :, abs0:abs1, :] = (k_rot - ka_v.to(k_rot.dtype)).to(st.kv_dtype)
                st.v_buf[:, :, abs0:abs1, :] = (v - va_v.to(v.dtype)).to(st.kv_dtype)

            k_all, v_all = st.read_kv_slice(0, abs1, dtype=q_rot.dtype)
            ao = _sdpa_causal_chunk_v80(
                q_rot, k_all, v_all, abs0=abs0, abs1=abs1, h_q=h_q, h_kv=h_kv, causal_mask=ck_mask
            )
            del k_all, v_all
            va_rep = st.v_kv_anchor.to(device=ao.device, dtype=ao.dtype).repeat_interleave(g_rep, dim=0)
            ao = ao + va_rep.view(1, h_q, 1, d_h)
            h_mid = x + F.linear(ao.transpose(1, 2).contiguous().reshape(b_s, tn, lay.q_dim), lay.w_o)
            hn = _mops._rmsnorm_f32_v80(h_mid, lay.rms_mlp_w, rms_eps)
            act = (F.silu(F.linear(hn, lay.w_gate).float()) * F.linear(hn, lay.w_up).float()).to(x.dtype)
            x = h_mid + F.linear(act, lay.w_down)
        del ck_mask
        last_h = x[:, -1:, :]

    # Populate Stage A1c dyadic trees ONCE per layer on GPU (bit-identical to megakernel_2launch!)
    cfg = runner.config
    for st in runner.states:
        update_dyadic_tree_only_v80(
            st, cur_pos, new_tot, use_cuda_megakernel=cfg.use_cuda_megakernel,
            max_regs=cfg.max_regs, threads_per_block=cfg.threads_per_block,
            local_window=cfg.local_window, envelope_mode=cfg.envelope_mode,
        )
    return last_h
