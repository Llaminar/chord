# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Phase 2B <= 2-Launch Per-Layer Runner, Full-Model CUDAGraph Capture, and Pure-PyTorch Parity Reference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.phase2b_megakernel.config import (
    Phase2BLayerWeightsV80,
    Phase2BMegakernelConfigV80,
    compute_rope_cos_sin_half_v80,
    extract_qwen2_layer_weights_v80,
    resolve_head_b_open_list_v80,
    resolve_head_b_open_v80,
)
from chord_v80.phase2b_megakernel.cuda_megakernel_src import (
    can_use_cuda_megakernel_v80,
    load_cuda_megakernel_ext_v80,
)
from chord_v80.phase2b_megakernel.projected_moments import (
    ProjectedDyadicStateV80,
    eval_lean_m63_closed_cell_v80,
)

__all__ = [
    "Phase2BGraphRunnerV80",
    "Phase2BLayerScratchV80",
    "Phase2BLayerWeightsV80",
    "compute_rope_cos_sin_half_v80",
    "extract_qwen2_layer_weights_v80",
    "run_phase2b_layer_pytorch_ref_v80",
    "run_phase2b_layer_v80",
]


@dataclass
class Phase2BLayerScratchV80:
    """Reusable L2-resident scratch buffers shared across all layers (zero per-step allocations!)."""

    x_norm_sc: Tensor   # [M, D_model]
    q_rot_sc: Tensor    # [M, Q_dim]
    attn_sc: Tensor     # [M, Q_dim]
    h_mid_sc: Tensor    # [M, D_model]
    act_sc: Tensor      # [M, D_ff]
    kv_tmp_sc: Tensor   # [2, M, KV_dim] float32 (L2-resident INT8 quantization staging)
    split_sc: Tensor    # [H_q, 48, D_head + 2] float32 (L2-resident Flash-Decoding Split-K scratch)
    fr_idx_sc: Tensor   # [2, 2048, 128] int32 (L2-resident per-warp top-down beam frontier ping-pong)
    fr_ub_sc: Tensor    # [2048, 128] float32 (L2-resident per-warp Box∩Ball upper bounds)
    dummy_b: Tensor     # [1]
    dummy_i32: Tensor   # [0] int32 (empty sentinel when uniform b_open is used)
    k_stage: Tensor | None = None
    v_stage: Tensor | None = None

    @classmethod
    def allocate(
        cls,
        *,
        max_m: int,
        d_model: int,
        q_dim: int,
        d_ff: int,
        device: torch.device,
        dtype: torch.dtype,
        kv_dim: int | None = None,
        num_q_heads: int = 28,
        head_dim: int = 128,
        use_int8: bool = True,
    ) -> Phase2BLayerScratchV80:
        kvd = int(q_dim if kv_dim is None else kv_dim)
        kv_tmp_shp = (2, max_m, kvd) if use_int8 else (1,)
        return cls(
            x_norm_sc=torch.empty((max_m, d_model), device=device, dtype=dtype),
            q_rot_sc=torch.empty((max_m, q_dim), device=device, dtype=dtype),
            attn_sc=torch.empty((max_m, q_dim), device=device, dtype=dtype),
            h_mid_sc=torch.empty((max_m, d_model), device=device, dtype=dtype),
            act_sc=torch.empty((max_m, d_ff), device=device, dtype=dtype),
            kv_tmp_sc=torch.empty(kv_tmp_shp, device=device, dtype=torch.float32),
            split_sc=torch.empty((int(num_q_heads), 48, int(head_dim) + 2), device=device, dtype=torch.float32),
            fr_idx_sc=torch.empty((2, 2048, 128), device=device, dtype=torch.int32),
            fr_ub_sc=torch.empty((2, 2048, 128), device=device, dtype=torch.float32),
            dummy_b=torch.zeros((1,), device=device, dtype=dtype),
            dummy_i32=torch.empty((0,), device=device, dtype=torch.int32),
        )


def _rmsnorm_f32_v80(x: Tensor, w: Tensor, eps: float) -> Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * inv_rms * w.to(torch.float32)).to(dtype=x.dtype)


def _apply_rope_half_v80(t: Tensor, cos_h: Tensor, sin_h: Tensor) -> Tensor:
    # t: [B, H, T, D], cos_h/sin_h: [B*T, D/2]
    b, h, tn, d = (int(t.size(i)) for i in range(4))
    hd = d // 2
    tf = t.to(torch.float32)
    c = cos_h.reshape(b, 1, tn, hd)
    s = sin_h.reshape(b, 1, tn, hd)
    t0, t1 = tf[..., :hd], tf[..., hd:]
    out = torch.cat((t0 * c - t1 * s, t1 * c + t0 * s), dim=-1)
    return out.to(dtype=t.dtype)


@torch.no_grad()
def run_phase2b_layer_pytorch_ref_v80(
    x_in: Tensor,                     # [B, T_new, D_model]
    weights: Phase2BLayerWeightsV80,
    state: ProjectedDyadicStateV80,
    cos_h: Tensor,                    # [B*T_new, D_head/2] float32
    sin_h: Tensor,                    # [B*T_new, D_head/2] float32
    config: Phase2BMegakernelConfigV80,
    *,
    head_b_open: Tensor | None = None,
) -> Tensor:
    """Exact pure-PyTorch GPU/FakeCUDA reference matching Launch A + Launch B mathematics."""
    b, tn, d_m = (int(x_in.size(i)) for i in range(3))
    h_q, h_kv, d_h = weights.num_q_heads, weights.num_kv_heads, weights.head_dim
    g_rep = h_q // h_kv
    q_dim, kv_dim = weights.q_dim, weights.kv_dim
    scale = 1.0 / math.sqrt(float(d_h))

    # Stage A1: RMSNorm + QKV + RoPE + KV/Tree Append
    x_norm = _rmsnorm_f32_v80(x_in, weights.rms_attn_w, config.rms_eps)
    qkv = F.linear(x_norm, weights.w_qkv, weights.b_qkv)
    q = qkv[..., :q_dim].reshape(b, tn, h_q, d_h).transpose(1, 2)
    k = qkv[..., q_dim : q_dim + kv_dim].reshape(b, tn, h_kv, d_h).transpose(1, 2)
    v = qkv[..., q_dim + kv_dim :].reshape(b, tn, h_kv, d_h).transpose(1, 2)
    q_rot = _apply_rope_half_v80(q, cos_h, sin_h)
    k_rot = _apply_rope_half_v80(k, cos_h, sin_h)
    old_len, new_len = state.append_tokens(k_rot, v)

    # Stage A2: Adaptive Attention (Exact T <= T_cross fast-path OR Sparse Dyadic + Projected R_g)
    use_exact = (not config.force_sparse) and (new_len <= config.t_cross)
    k_all, v_all = state.read_kv_slice(0, new_len, dtype=torch.float32)
    q_sc = q_rot.to(torch.float32) * scale

    if use_exact or new_len <= (config.sink_len + config.local_window + config.page_size):
        k_exp = k_all.repeat_interleave(g_rep, dim=1)
        v_exp = v_all.repeat_interleave(g_rep, dim=1)
        sc = torch.matmul(q_sc, k_exp.transpose(-1, -2))
        q_pos = torch.arange(old_len, new_len, device=x_in.device, dtype=torch.int64).unsqueeze(1)
        k_pos = torch.arange(new_len, device=x_in.device, dtype=torch.int64).unsqueeze(0)
        sc = sc.masked_fill(k_pos > q_pos, -float("inf"))
        probs = torch.softmax(sc, dim=-1)
        attn_out = torch.matmul(probs, v_exp)
    else:
        attn_out = _sparse_projected_attn_ref_v80(
            q_sc, k_all, v_all, state, old_len, new_len, config, g_rep, head_b_open=head_b_open
        )

    # Stage A3: O-Projection + Residual
    attn_flat = attn_out.to(x_in.dtype).transpose(1, 2).contiguous().reshape(b, tn, q_dim)
    h_mid = x_in + F.linear(attn_flat, weights.w_o)

    # Stage B1 + B2: RMSNorm + Fused SwiGLU + Down-Projection + Residual
    h_norm = _rmsnorm_f32_v80(h_mid, weights.rms_mlp_w, config.rms_eps)
    gate = F.linear(h_norm, weights.w_gate).to(torch.float32)
    up = F.linear(h_norm, weights.w_up).to(torch.float32)
    act = (F.silu(gate) * up).to(x_in.dtype)
    return h_mid + F.linear(act, weights.w_down)


def _sparse_projected_attn_ref_v80(
    q_sc: Tensor,
    k_all: Tensor,
    v_all: Tensor,
    state: ProjectedDyadicStateV80,
    old_len: int,
    new_len: int,
    config: Phase2BMegakernelConfigV80,
    g_rep: int,
    *,
    head_b_open: Tensor | None = None,
) -> Tensor:
    """Exact pure-tensor reference for Stage A2 Rule 6 per-head beam>=4 + Lean #63 closed cells (0 FakeCUDA traps)."""
    b, h_q, tn, d_h = (int(q_sc.size(i)) for i in range(4))
    dev = q_sc.device
    hbo = resolve_head_b_open_v80(h_q, config.b_open, head_b_open, device=dev).to(torch.int64)
    out = torch.zeros((b, h_q, tn, d_h), device=dev, dtype=torch.float32)
    z0 = torch.zeros((), device=dev, dtype=torch.float32)
    ninf0 = torch.full((), -float("inf"), device=dev, dtype=torch.float32)
    for ti in range(tn):
        q_pos = old_len + ti
        q_i = q_sc[:, :, ti, :]  # [B, H_q, D]
        rem_end = q_pos - config.local_window + 1
        n_rem_pg = max(0, (rem_end - config.sink_len) // config.page_size)
        loc_start = config.sink_len + n_rem_pg * config.page_size

        m_acc = torch.full((b, h_q), -float("inf"), device=dev, dtype=torch.float32)
        z_acc = torch.zeros((b, h_q), device=dev, dtype=torch.float32)
        y_acc = torch.zeros((b, h_q, d_h), device=dev, dtype=torch.float32)

        for t_lo, t_hi in ((0, min(config.sink_len, q_pos + 1)), (loc_start, q_pos + 1)):
            if t_hi <= t_lo:
                continue
            ks = k_all[:, :, t_lo:t_hi, :].repeat_interleave(g_rep, dim=1)
            vs = v_all[:, :, t_lo:t_hi, :].repeat_interleave(g_rep, dim=1)
            sc = torch.einsum("bhd,bhtd->bht", q_i, ks)
            m_b = sc.amax(dim=-1)
            m_new = torch.maximum(m_acc, m_b)
            a_old = torch.where(torch.isfinite(m_acc), torch.exp((m_acc - m_new).clamp_max(0.0)), 0.0)
            w_b = torch.exp((sc - m_new.unsqueeze(-1)).clamp_max(0.0))
            z_acc = z_acc * a_old + w_b.sum(dim=-1)
            y_acc = y_acc * a_old.unsqueeze(-1) + torch.einsum("bht,bhtd->bhd", w_b, vs)
            m_acc = m_new

        q_norm = torch.sqrt((q_i * q_i).sum(dim=-1).clamp_min(0.0))
        if n_rem_pg > 0:
            u_all = state.u_basis.to(torch.float32)
            p_offs = torch.arange(config.page_size, device=dev, dtype=torch.int64)
            for bi in range(b):
                for hqi in range(h_q):
                    hkvi, qv, qn_t, b_op_t = hqi // g_rep, q_i[bi, hqi], q_norm[bi, hqi], hbo[hqi]
                    cur_idx = torch.empty((0,), device=dev, dtype=torch.int64)
                    cur_val = torch.empty((0,), device=dev, dtype=torch.bool)
                    for lvl in range(state.num_levels - 1, -1, -1):
                        if ((n_rem_pg >> lvl) & 1) == 1 and int(cur_idx.size(0)) < 128:
                            cur_idx = torch.cat(
                                (cur_idx, torch.full((1,), (n_rem_pg >> lvl) - 1, device=dev, dtype=torch.int64))
                            )
                            cur_val = torch.cat((cur_val, torch.ones((1,), device=dev, dtype=torch.bool)))
                        cur_n = int(cur_idx.size(0))
                        if cur_n == 0:
                            continue
                        l_off = state.level_offsets[lvl]
                        nids = cur_idx + l_off
                        kmn = state.k_min[bi, hkvi].index_select(0, nids).to(torch.float32)
                        kmx = state.k_max[bi, hkvi].index_select(0, nids).to(torch.float32)
                        km = state.k_mean[bi, hkvi].index_select(0, nids).to(torch.float32)
                        rad = state.radius[bi, hkvi].index_select(0, nids).to(torch.float32)
                        q_exp = qv.unsqueeze(0).expand(cur_n, -1)
                        bar_x = (q_exp * km).sum(dim=-1)
                        abs_s = (q_exp.abs() * torch.maximum(kmn.abs(), kmx.abs())).sum(dim=-1)
                        dot_eps = (float(d_h + 2) * 1.1920929e-7) * abs_s
                        lo_x = (q_exp * torch.where(q_exp >= 0.0, kmn, kmx)).sum(dim=-1) - dot_eps
                        u_coords = q_exp * torch.where(q_exp >= 0.0, kmx, kmn)
                        hi_x = u_coords.sum(dim=-1) + dot_eps
                        ub = torch.where(cur_val, torch.minimum(hi_x - dot_eps, bar_x + qn_t * rad), ninf0)
                        order = torch.argsort(ub, descending=True, stable=True)
                        rank = torch.empty_like(order)
                        rank.scatter_(0, order, torch.arange(cur_n, device=dev, dtype=torch.int64))
                        k_lim_t = torch.where(
                            b_op_t <= 0,
                            torch.zeros((), device=dev, dtype=torch.int64),
                            b_op_t if lvl == 0 else (config.beam_width + ((b_op_t - 1) >> lvl)),
                        )
                        n_val_t = cur_val.to(torch.int64).sum()
                        k_sel_t = torch.minimum(n_val_t, k_lim_t)
                        has_slow_l = state.level_slow_active_bool[lvl]
                        use_low = has_slow_l & (k_sel_t >= 2) & (k_sel_t < n_val_t)
                        k_full_t = torch.where(use_low, k_sel_t - 1, k_sel_t)
                        is_full = cur_val & (rank < k_full_t)
                        slow_m_l = state.level_slow_mask_bool[lvl].unsqueeze(0)
                        u_low = torch.where(slow_m_l, u_coords, torch.zeros_like(u_coords)).sum(dim=-1)
                        u_low_rem = torch.where(cur_val & (~is_full), u_low, ninf0)
                        best_lo = torch.argsort(u_low_rem, descending=True, stable=True)[:1]
                        is_low = (
                            torch.zeros_like(cur_val).scatter(0, best_lo, use_low.unsqueeze(0))
                            & cur_val
                            & (~is_full)
                        )
                        is_sel = is_full | is_low
                        is_cl = cur_val & (~is_sel)

                        # 1. Close unselected valid nodes via Lean #63 (m_cert, beta_u, R_g, Pi_{M_u})
                        cnt_g = state.counts[bi, hkvi].index_select(0, nids).to(torch.float32)
                        vsm = state.v_sum[bi, hkvi].index_select(0, nids).to(torch.float32)
                        rho_g = state.rho_perp[bi, hkvi].index_select(0, nids).to(torch.float32)
                        vnm_g = state.v_norm_max[bi, hkvi].index_select(0, nids).to(torch.float32)
                        w_g = (hi_x - lo_x).clamp_min(0.0)
                        v_mean = vsm / cnt_g.clamp_min(1.0).unsqueeze(-1)
                        if l_off >= state.cross_start_offset and state.n_cross_nodes > 0:
                            r_g = state.r_proj_hi[bi, hkvi].index_select(0, nids - state.cross_start_offset).float()
                            u_g = u_all[hkvi].unsqueeze(0).expand(cur_n, -1, -1)
                            m_cert, y_cell, _ = eval_lean_m63_closed_cell_v80(
                                q_exp, r_g, u_g, v_mean, cnt_g, lo_x, bar_x, w_g, rad, rho_g, vnm_g,
                                proj_err_thresh=config.proj_err_thresh,
                            )
                        else:
                            m_cert = bar_x + torch.where(w_g <= 1.0, (w_g * w_g) * 0.0625, torch.zeros_like(w_g))
                            y_cell = v_mean
                        m_cl = torch.where(is_cl, m_cert, ninf0)
                        m_new = torch.maximum(m_acc[bi, hqi], m_cl.amax())
                        a_old = torch.where(
                            torch.isfinite(m_acc[bi, hqi]),
                            torch.exp((m_acc[bi, hqi] - m_new).clamp_max(0.0)),
                            z0,
                        )
                        w_pr = torch.where(is_cl, cnt_g * torch.exp((m_cl - m_new).clamp_max(0.0)), 0.0)
                        z_acc[bi, hqi] = z_acc[bi, hqi] * a_old + w_pr.sum()
                        y_acc[bi, hqi] = y_acc[bi, hqi] * a_old + torch.matmul(w_pr, y_cell)
                        m_acc[bi, hqi] = m_new

                        # 2. Descend selected internal nodes OR open exact leaf pages at lvl == 0
                        if lvl > 0:
                            top_pos = torch.argsort(is_sel.to(torch.int64), descending=True, stable=True)[
                                : min(cur_n, 64)
                            ]
                            t_idx = cur_idx.index_select(0, top_pos)
                            t_sel = is_sel.index_select(0, top_pos)
                            cur_idx = torch.stack((t_idx << 1, (t_idx << 1) + 1), dim=-1).reshape(-1)
                            cur_val = torch.stack((t_sel, t_sel), dim=-1).reshape(-1)
                        else:
                            t0_sel = config.sink_len + cur_idx.unsqueeze(-1) * config.page_size
                            tok_idx = (t0_sel + p_offs).reshape(-1)
                            tok_ok = is_sel.unsqueeze(-1).expand(-1, config.page_size).reshape(-1)
                            ks = k_all[bi, hkvi].index_select(0, tok_idx)
                            vs = v_all[bi, hkvi].index_select(0, tok_idx)
                            sc = torch.where(tok_ok, torch.matmul(ks, qv), ninf0)
                            m_new = torch.maximum(m_acc[bi, hqi], sc.amax())
                            a_old = torch.where(
                                torch.isfinite(m_acc[bi, hqi]),
                                torch.exp((m_acc[bi, hqi] - m_new).clamp_max(0.0)),
                                z0,
                            )
                            w_b = torch.where(tok_ok, torch.exp((sc - m_new).clamp_max(0.0)), 0.0)
                            z_acc[bi, hqi] = z_acc[bi, hqi] * a_old + w_b.sum()
                            y_acc[bi, hqi] = y_acc[bi, hqi] * a_old + torch.matmul(w_b, vs)
                            m_acc[bi, hqi] = m_new
                            cur_idx = torch.empty((0,), device=dev, dtype=torch.int64)
                            cur_val = torch.empty((0,), device=dev, dtype=torch.bool)

        out[:, :, ti, :] = y_acc / z_acc.clamp_min(1.0e-30).unsqueeze(-1)
    return out


@torch.no_grad()
def run_phase2b_layer_v80(
    x_in: Tensor,
    weights: Phase2BLayerWeightsV80,
    state: ProjectedDyadicStateV80,
    cos_h: Tensor,
    sin_h: Tensor,
    config: Phase2BMegakernelConfigV80,
    *,
    scratch: Phase2BLayerScratchV80 | None = None,
    x_out: Tensor | None = None,
    head_b_open: Tensor | None = None,
) -> Tensor:
    """Execute one full Transformer layer in EXACTLY <= 2 cooperative CUDA launches (or PyTorch ref)."""
    if x_in.ndim != 3:
        raise ValueError(f"x_in must be 3D [B, T_new, D_model], got {tuple(x_in.shape)}")
    b, tn, d_m = (int(x_in.size(i)) for i in range(3))
    if d_m != weights.d_model:
        raise ValueError(f"x_in D_model={d_m} != weights.d_model={weights.d_model}")
    if tn == 0:
        return x_in.clone() if x_out is None else x_out

    if config.use_cuda_megakernel and can_use_cuda_megakernel_v80(x_in) and weights.head_dim <= 128:
        ext = load_cuda_megakernel_ext_v80(max_regs=config.max_regs)
        if ext is not None:
            m_tot = b * tn
            use_i8 = 1 if state.kv_quant == "int8" else 0
            sc = (
                Phase2BLayerScratchV80.allocate(
                    max_m=m_tot, d_model=d_m, q_dim=weights.q_dim, d_ff=weights.d_ff,
                    device=x_in.device, dtype=x_in.dtype, kv_dim=weights.kv_dim,
                    num_q_heads=weights.num_q_heads, head_dim=weights.head_dim, use_int8=(use_i8 == 1),
                )
                if scratch is None
                else scratch
            )
            out_buf = torch.empty_like(x_in) if x_out is None else x_out
            k_bf16 = state.k_buf if use_i8 == 0 else sc.dummy_b
            v_bf16 = state.v_buf if use_i8 == 0 else sc.dummy_b
            k_i8 = state.k_buf if use_i8 == 1 else sc.dummy_b
            v_i8 = state.v_buf if use_i8 == 1 else sc.dummy_b
            b_qkv = weights.b_qkv if weights.b_qkv is not None else sc.dummy_b
            hbo_t = (
                sc.dummy_i32
                if head_b_open is None
                else resolve_head_b_open_v80(weights.num_q_heads, config.b_open, head_b_open, device=x_in.device)
            )
            ext.launch_a_attn_v80(
                x_in.contiguous(), weights.rms_attn_w, weights.w_qkv, b_qkv, weights.w_o,
                cos_h.contiguous(), sin_h.contiguous(),
                k_bf16, v_bf16, k_i8, v_i8, state.k_scale, state.v_scale,
                state.counts, state.k_min, state.k_max, state.k_mean, state.v_sum,
                state.radius, state.rho_perp, state.v_norm_max, state.r_proj_hi, state.u_basis,
                state.level_offsets_t, state.row_lens_t,
                sc.x_norm_sc, sc.q_rot_sc, sc.attn_sc, sc.h_mid_sc, sc.kv_tmp_sc, sc.split_sc,
                sc.fr_idx_sc, sc.fr_ub_sc, hbo_t, state.level_slow_mask_i8, state.level_slow_active_i8,
                b, tn, d_m, weights.num_q_heads, weights.num_kv_heads, weights.head_dim, state.max_seq_len,
                state.sink_len, config.local_window, state.page_size, state.num_levels, state.n_nodes,
                state.cross_start_offset, state.min_cross_level, state.rank_r,
                int(config.b_open), int(config.beam_width), config.t_cross,
                int(config.force_sparse), use_i8,
                int(weights.b_qkv is not None), float(config.rms_eps), 1.0 / math.sqrt(float(weights.head_dim)),
                float(config.proj_err_thresh), int(config.threads_per_block),
            )
            ext.launch_b_mlp_v80(
                sc.h_mid_sc, weights.rms_mlp_w, weights.w_gate, weights.w_up, weights.w_down,
                sc.x_norm_sc, sc.act_sc, out_buf,
                m_tot, d_m, weights.d_ff, float(config.rms_eps), int(config.threads_per_block),
            )
            state.host_row_lens = [ol + tn for ol in state.host_row_lens]
            state.host_row_leaves = [max(0, nl - state.sink_len) // state.page_size for nl in state.host_row_lens]
            return out_buf

    y_ref = run_phase2b_layer_pytorch_ref_v80(x_in, weights, state, cos_h, sin_h, config, head_b_open=head_b_open)
    if x_out is not None:
        x_out.copy_(y_ref)
        return x_out
    return y_ref


class Phase2BGraphRunnerV80:
    """Captures all L Transformer layers (2*L cooperative megakernel nodes) into ONE single CUDAGraph!"""

    def __init__(
        self,
        layers: list[Phase2BLayerWeightsV80],
        states: list[ProjectedDyadicStateV80],
        config: Phase2BMegakernelConfigV80,
        *,
        head_b_open: list[Tensor] | Tensor | None = None,
    ) -> None:
        if len(layers) == 0 or len(layers) != len(states):
            raise ValueError(f"layers ({len(layers)}) and states ({len(states)}) must be non-empty & equal length")
        config.validate()
        self.layers = layers
        self.states = states
        self.config = config
        self.head_b_open_per_layer: list[Tensor] = resolve_head_b_open_list_v80(
            [lay.num_q_heads for lay in layers],
            [st.device for st in states],
            config.b_open,
            head_b_open,
        )
        self._graph: Any | None = None
        self._static_x: Tensor | None = None
        self._static_cos: Tensor | None = None
        self._static_sin: Tensor | None = None
        self._static_out: Tensor | None = None
        self._ping: Tensor | None = None
        self._pong: Tensor | None = None
        self._scratch: Phase2BLayerScratchV80 | None = None
        self._captured_shape: tuple[int, int, int] | None = None

    @torch.no_grad()
    def set_head_b_open(self, layer_idx: int, budgets: Tensor | list[int] | tuple[int, ...]) -> None:
        """Update Rule 6 per-head budgets IN PLACE on GPU (0 recompiles, 0 CUDAGraph recaptures!)."""
        buf = self.head_b_open_per_layer[int(layer_idx)]
        buf.copy_(resolve_head_b_open_v80(int(buf.size(0)), self.config.b_open, budgets, device=buf.device))

    @torch.no_grad()
    def set_all_head_b_open(self, budgets_2d: Tensor | list[list[int]] | list[Tensor]) -> None:
        """Update Rule 6 per-head budgets for ALL layers IN PLACE on GPU (0 recaptures!)."""
        rows = resolve_head_b_open_list_v80(
            [lay.num_q_heads for lay in self.layers],
            [st.device for st in self.states],
            self.config.b_open,
            budgets_2d,
        )
        for buf, src in zip(self.head_b_open_per_layer, rows, strict=True):
            buf.copy_(src)

    @property
    def launches_per_layer(self) -> int:
        return 2

    @property
    def total_graph_nodes(self) -> int:
        return 2 * len(self.layers)

    def reset_graph(self) -> None:
        """Invalidate captured CUDAGraph (must call if state buffers are reallocated)."""
        self._graph = None
        self._captured_shape = None
        self._ping = None
        self._pong = None

    @torch.no_grad()
    def step(self, x_in: Tensor, cos_h: Tensor, sin_h: Tensor) -> Tensor:
        """Run all L layers in 1 single CUDAGraph replay (2*L cooperative kernel nodes, 0 host syncs!)."""
        b, tn, d_m = (int(x_in.size(i)) for i in range(3))
        shp = (b, tn, d_m)
        can_graph = (
            self.config.use_cuda_graph
            and self.config.use_cuda_megakernel
            and can_use_cuda_megakernel_v80(x_in)
            and (not _is_fake_mode_active())
        )
        if not can_graph:
            cur = x_in
            for lay, st, hbo in zip(self.layers, self.states, self.head_b_open_per_layer, strict=True):
                cur = run_phase2b_layer_v80(cur, lay, st, cos_h, sin_h, self.config, head_b_open=hbo)
            return cur

        if self._graph is None or self._captured_shape != shp:
            self._capture(x_in, cos_h, sin_h)

        if (
            self._static_x is None
            or self._static_cos is None
            or self._static_sin is None
            or self._static_out is None
            or self._graph is None
        ):
            raise RuntimeError("Phase2BGraphRunnerV80 capture failed to initialize static graph buffers")
        self._static_x.copy_(x_in)
        self._static_cos.copy_(cos_h)
        self._static_sin.copy_(sin_h)
        self._graph.replay()
        for st in self.states:
            st.host_row_lens = [ol + tn for ol in st.host_row_lens]
            st.host_row_leaves = [max(0, nl - st.sink_len) // st.page_size for nl in st.host_row_lens]
        return self._static_out

    def _capture(self, x_in: Tensor, cos_h: Tensor, sin_h: Tensor) -> None:
        b, tn, d_m = (int(x_in.size(i)) for i in range(3))
        lay0 = self.layers[0]
        self._scratch = Phase2BLayerScratchV80.allocate(
            max_m=b * tn, d_model=d_m, q_dim=lay0.q_dim, d_ff=lay0.d_ff,
            device=x_in.device, dtype=x_in.dtype, kv_dim=lay0.kv_dim,
            num_q_heads=lay0.num_q_heads, head_dim=lay0.head_dim,
            use_int8=(self.states[0].kv_quant == "int8"),
        )
        self._static_x = x_in.clone().contiguous()
        self._static_cos = cos_h.clone().contiguous()
        self._static_sin = sin_h.clone().contiguous()
        # Keep ping/pong pinned on self for the entire CUDAGraph lifetime (prevents caching-allocator reuse!)
        self._ping = torch.empty_like(self._static_x)
        self._pong = torch.empty_like(self._static_x)
        ping, pong = self._ping, self._pong

        # Save row_lens before warmup/capture so capture leaves KV lengths unchanged!
        saved_lens = [st.row_lens_t.clone() for st in self.states]
        saved_hlens = [list(st.host_row_lens) for st in self.states]
        saved_hlvs = [list(st.host_row_leaves) for st in self.states]

        def _restore() -> None:
            for st, sl, shl, shv in zip(self.states, saved_lens, saved_hlens, saved_hlvs, strict=True):
                st.row_lens_t.copy_(sl)
                st.host_row_lens = list(shl)
                st.host_row_leaves = list(shv)

        def _body() -> Tensor:
            cur = self._static_x
            if cur is None:
                raise RuntimeError("Phase2BGraphRunnerV80 missing static input buffer during capture")
            for idx, (lay, st, hbo) in enumerate(
                zip(self.layers, self.states, self.head_b_open_per_layer, strict=True)
            ):
                dst = ping if (idx % 2 == 0) else pong
                cur = run_phase2b_layer_v80(
                    cur, lay, st, self._static_cos, self._static_sin, self.config,
                    scratch=self._scratch, x_out=dst, head_b_open=hbo,
                )
            return cur

        # Warmup 2x on side stream before CUDAGraph capture
        s = torch.cuda.Stream(device=x_in.device)
        s.wait_stream(torch.cuda.current_stream(device=x_in.device))
        with torch.cuda.stream(s):
            _ = _body()
            _restore()
            _ = _body()
            _restore()
        torch.cuda.current_stream(device=x_in.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._static_out = _body()
        _restore()
        self._graph = g
        self._captured_shape = (b, tn, d_m)
