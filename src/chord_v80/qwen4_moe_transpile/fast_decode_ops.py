# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fused W8-Linear, Indexed W8-MoE, HC, GDN, and Static-Shape QSA Decode Ops for Qwen4 Option C."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.fast_decode_triton_src import get_triton_qwen4_fast_decode_mod_if_eligible_v80
from chord_v80.qwen4_moe_transpile.gdn_and_hc import (
    Qwen4GDNBlockV80,
    Qwen4HyperConnectionV80,
    Qwen4TerminalHCMixerV80,
    gdn_single_step_f32_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import Logical256AliasedMoEV80
from chord_v80.qwen4_moe_transpile.qsa_and_layers import (
    Qwen4QSASparseAttentionV80,
    W8LinearV80,
    _apply_rope_v80,
    _qwen4_rms_norm_v80,
)
from chord_v80.qwen4_moe_transpile.qsa_dyadic_box import qsa_indexer_score_v80
from chord_v80.qwen4_moe_transpile.selective_o6_healing import AdaptedLogicalMoEV80

__all__ = [
    "fast_gdn_decode_step_v80",
    "fast_hc_inject_v80",
    "fast_hc_read_v80",
    "fast_qsa_decode_step_v80",
    "fast_w8_linear_v80",
    "fast_w8_moe_forward_v80",
]


def _next_pow2_v80(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def fast_w8_linear_v80(
    x: Tensor,
    mod: nn.Module,
    *,
    post_scale: float = 1.0,
    act: str = "none",
) -> Tensor:
    """Fast fused W8Linear GEMV (Triton 1 B/param on CUDA BF16, exact fallback on CPU/FakeCUDA)."""
    act_map = {"none": 0, "silu": 1, "sigmoid": 2}
    if act not in act_map:
        raise ValueError(f"Unsupported act={act!r}")
    if isinstance(mod, W8LinearV80):
        kmod = get_triton_qwen4_fast_decode_mod_if_eligible_v80(x, mod.weight_w8)
        if kmod is not None:
            orig_shape = x.shape
            k_dim = int(orig_shape[-1])
            x2d = x.reshape(-1, k_dim).contiguous()
            m_dim = int(x2d.shape[0])
            n_dim = int(mod.weight_w8.shape[0])
            out = torch.empty((m_dim, n_dim), device=x.device, dtype=torch.bfloat16)
            block_n = 4 if n_dim <= 512 else 16
            grid = ((n_dim + block_n - 1) // block_n, m_dim)
            kmod._triton_w8_gemv_kernel[grid](
                x2d,
                mod.weight_w8,
                mod.weight_scales,
                out,
                m_dim,
                n_dim,
                k_dim,
                x2d.stride(0),
                x2d.stride(1),
                mod.weight_w8.stride(0),
                mod.weight_w8.stride(1),
                out.stride(0),
                out.stride(1),
                float(post_scale),
                ACT_MODE=act_map[act],
                BLOCK_N=block_n,
                BLOCK_K=128,
                num_warps=4,
            )
            return out.reshape(*orig_shape[:-1], n_dim)
    y = mod(x)
    if post_scale != 1.0:
        y = y * post_scale
    return F.silu(y) if act == "silu" else (torch.sigmoid(y) if act == "sigmoid" else y)


def fast_w8_moe_forward_v80(moe_mod: nn.Module, x: Tensor) -> Tensor:
    """Fast indexed top-k W8-MoE forward (0 unused-expert reads + 0 redundant adapter gate_up reads)."""
    if isinstance(moe_mod, AdaptedLogicalMoEV80):
        base = moe_mod.base_moe
        adapter = moe_mod.down_adapter
    elif isinstance(moe_mod, Logical256AliasedMoEV80):
        base = moe_mod
        adapter = None
    else:
        return cast(Tensor, moe_mod(x)[0])

    bsz, seq_len, d_model = x.shape
    n_tok = bsz * seq_len
    x2d = x.reshape(n_tok, d_model).contiguous()
    top_w, top_ids = torch.topk(
        F.softmax(base.router(x2d).to(torch.float32), dim=-1), k=base.top_k, dim=-1, sorted=True
    )
    if base.norm_topk_prob:
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    top_w_dt = top_w.to(x.dtype).contiguous()
    phys_ids = (
        base.alias_map.to(torch.int64).index_select(0, top_ids.reshape(-1)).reshape(n_tok, base.top_k).contiguous()
    )

    f_dim = base.f_dim
    kmod = get_triton_qwen4_fast_decode_mod_if_eligible_v80(x2d, base.gate_up_w8)
    if kmod is not None:
        h_act = torch.empty((n_tok, base.top_k, f_dim), device=x.device, dtype=torch.bfloat16)
        grid_gu = ((f_dim + 7) // 8, n_tok * base.top_k)
        kmod._triton_w8_moe_gate_up_silu_kernel[grid_gu](
            x2d,
            phys_ids,
            base.gate_up_w8,
            base.gate_up_scales,
            h_act,
            base.top_k,
            f_dim,
            d_model,
            x2d.stride(0),
            x2d.stride(1),
            phys_ids.stride(0),
            phys_ids.stride(1),
            base.gate_up_w8.stride(0),
            base.gate_up_w8.stride(1),
            base.gate_up_w8.stride(2),
            base.gate_up_scales.stride(0),
            base.gate_up_scales.stride(1),
            h_act.stride(0),
            h_act.stride(1),
            h_act.stride(2),
            BLOCK_F=8,
            BLOCK_D=128,
            num_warps=4,
        )
        routed = torch.empty((n_tok, d_model), device=x.device, dtype=torch.bfloat16)
        grid_dn = ((d_model + 7) // 8, n_tok)
        kmod._triton_w8_moe_down_reduce_kernel[grid_dn](
            h_act,
            phys_ids,
            top_w_dt,
            base.down_w8,
            base.down_scales,
            routed,
            d_model,
            f_dim,
            h_act.stride(0),
            h_act.stride(1),
            h_act.stride(2),
            phys_ids.stride(0),
            phys_ids.stride(1),
            top_w_dt.stride(0),
            top_w_dt.stride(1),
            base.down_w8.stride(0),
            base.down_w8.stride(1),
            base.down_w8.stride(2),
            base.down_scales.stride(0),
            base.down_scales.stride(1),
            routed.stride(0),
            routed.stride(1),
            K_TOP=base.top_k,
            BLOCK_D=8,
            BLOCK_F=128,
            num_warps=4,
        )
    else:
        flat_p = phys_ids.reshape(-1)
        gu_q = base.gate_up_w8.index_select(0, flat_p).reshape(n_tok, base.top_k, 2 * f_dim, d_model)
        gu_s = base.gate_up_scales.index_select(0, flat_p).reshape(n_tok, base.top_k, 2 * f_dim, 1)
        gu_w = (gu_q.to(torch.float32) * gu_s.to(torch.float32)).to(x.dtype)
        gu_out = torch.einsum("nd,nkfd->nkf", x2d, gu_w)
        g_k, u_k = gu_out.chunk(2, dim=-1)
        h_act = F.silu(g_k) * u_k
        dn_q = base.down_w8.index_select(0, flat_p).reshape(n_tok, base.top_k, d_model, f_dim)
        dn_s = base.down_scales.index_select(0, flat_p).reshape(n_tok, base.top_k, d_model, 1)
        dn_w = (dn_q.to(torch.float32) * dn_s.to(torch.float32)).to(x.dtype)
        out_k = torch.einsum("nkf,nkdf->nkd", h_act, dn_w)
        routed = (top_w_dt.unsqueeze(-1) * out_k).sum(dim=1)

    if adapter is not None:
        s_cnt = adapter.num_adapted_slots
        in_adapt = phys_ids < s_cnt
        safe_p = phys_ids.clamp(0, s_cnt - 1).reshape(-1)
        a_sel = adapter.a_proj.index_select(0, safe_p).reshape(n_tok, base.top_k, adapter.rank, f_dim).to(x.dtype)
        b_sel = adapter.b_proj.index_select(0, safe_p).reshape(n_tok, base.top_k, d_model, adapter.rank).to(x.dtype)
        low = torch.einsum("nkf,nkrf->nkr", h_act, a_sel)
        ad_k = torch.einsum("nkr,nkdr->nkd", low, b_sel)
        w_eff = torch.where(in_adapt, top_w_dt, torch.zeros_like(top_w_dt))
        routed = routed + (w_eff.unsqueeze(-1) * ad_k).sum(dim=1)

    sg, su = base.shared_gate_up(x2d).chunk(2, dim=-1)
    s_gate = torch.sigmoid(base.shared_gate(x2d).to(torch.float32)).to(x.dtype)
    shared = s_gate * base.shared_down(F.silu(sg) * su)
    return (routed + shared).reshape(bsz, seq_len, d_model)


def fast_hc_read_v80(hc: Qwen4TerminalHCMixerV80, rails: Tensor) -> tuple[Tensor, Tensor]:
    """Fused-W8 hyper-connection rail read returning ``(x_sub, x_bar)``."""
    bsz, seq_len, _, _ = rails.shape
    x32 = rails.to(torch.float32)
    inv_rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + hc.eps)
    w32 = (1.0 + hc.norm_weight.to(device=rails.device, dtype=torch.float32)).reshape(1, 1, hc.hc_count, hc.d_model)
    x_rails = (x32 * inv_rms * w32).to(rails.dtype)
    x_bar = x_rails.reshape(bsz, seq_len, hc.hc_dim)
    mix_h = fast_w8_linear_v80(x_bar, hc.mix_down, post_scale=1.0 / float(hc.hc_count), act="silu")
    gate_a = fast_w8_linear_v80(mix_h, hc.mix_up, act="sigmoid").reshape(bsz, seq_len, hc.hc_count, hc.d_model)
    return (gate_a * x_rails).mean(dim=2), x_bar


def fast_hc_inject_v80(hc: Qwen4HyperConnectionV80, rails: Tensor, x_bar: Tensor, sub_out: Tensor) -> Tensor:
    """Hyper-connection residual injection into multi-rail state."""
    p_gate = (2.0 * torch.sigmoid(hc.inject_proj(x_bar) * (1.0 / float(hc.hc_count)))).to(rails.dtype)
    return rails + p_gate.unsqueeze(-1) * sub_out.to(rails.dtype).unsqueeze(2)


def fast_gdn_decode_step_v80(
    gdn: Qwen4GDNBlockV80,
    x: Tensor,
    state_buf: Tensor,
    conv_buf: Tensor,
) -> Tensor:
    """In-place static-shape single-token GDN decode step (fused Conv1d + GDN + Gated RMSNorm on CUDA)."""
    bsz = int(x.shape[0])
    x2d = x[:, 0, :]
    qkv_new = gdn.in_proj_qkv(x2d).contiguous()
    z_raw = gdn.in_proj_z(x2d).contiguous()
    a_in = gdn.in_proj_a(x2d).contiguous()
    b_in = gdn.in_proj_b(x2d).contiguous()

    kmod = get_triton_qwen4_fast_decode_mod_if_eligible_v80(qkv_new, state_buf)
    if kmod is not None:
        qkv_conv = torch.empty_like(qkv_new)
        w_conv = gdn.conv1d.weight.squeeze(1).contiguous()
        grid_c = ((gdn.qkv_dim + 255) // 256, bsz)
        kmod._triton_depthwise_conv_silu_step_kernel[grid_c](
            conv_buf,
            qkv_new,
            w_conv,
            qkv_conv,
            gdn.qkv_dim,
            conv_buf.stride(0),
            conv_buf.stride(1),
            conv_buf.stride(2),
            qkv_new.stride(0),
            qkv_new.stride(1),
            w_conv.stride(0),
            w_conv.stride(1),
            qkv_conv.stride(0),
            qkv_conv.stride(1),
            CONV_K=gdn.conv_k,
            BLOCK_C=256,
            num_warps=4,
        )
        y_raw = torch.empty((bsz, gdn.n_v_heads, gdn.d_v), device=x.device, dtype=torch.float32)
        block_k = max(16, _next_pow2_v80(gdn.d_k))
        block_v = 16
        grid_gdn = (bsz * gdn.n_v_heads, (gdn.d_v + block_v - 1) // block_v)
        kmod._triton_gdn_step_f32_kernel[grid_gdn](
            state_buf,
            qkv_conv,
            a_in,
            b_in,
            gdn.A_log,
            gdn.dt_bias,
            y_raw,
            gdn.n_v_heads,
            gdn.q_dim,
            gdn.k_dim,
            gdn.d_k,
            gdn.d_v,
            state_buf.stride(0),
            state_buf.stride(1),
            state_buf.stride(2),
            state_buf.stride(3),
            qkv_conv.stride(0),
            qkv_conv.stride(1),
            a_in.stride(0),
            a_in.stride(1),
            b_in.stride(0),
            b_in.stride(1),
            y_raw.stride(0),
            y_raw.stride(1),
            y_raw.stride(2),
            1.0 / math.sqrt(float(gdn.d_k)),
            gdn.eps,
            BLOCK_V=block_v,
            BLOCK_K=block_k,
            num_warps=4,
        )
        gated = torch.empty((bsz, gdn.v_dim), device=x.device, dtype=torch.bfloat16)
        block_vn = max(16, _next_pow2_v80(gdn.d_v))
        kmod._triton_gated_rmsnorm_kernel[(bsz * gdn.n_v_heads,)](
            y_raw,
            z_raw,
            gdn.norm_weight,
            gated,
            gdn.n_v_heads,
            gdn.d_v,
            y_raw.stride(0),
            y_raw.stride(1),
            y_raw.stride(2),
            z_raw.stride(0),
            z_raw.stride(1),
            gated.stride(0),
            gated.stride(1),
            gdn.eps,
            USE_SIGMOID=(gdn.output_gate_type == "sigmoid"),
            BLOCK_V=block_vn,
            num_warps=4,
        )
        return gdn.out_proj(gated).unsqueeze(1)

    cat_qkv = torch.cat([conv_buf, qkv_new.unsqueeze(1)], dim=1)
    qkv_conv = F.silu(gdn.conv1d(cat_qkv.transpose(1, 2)).transpose(1, 2))[:, 0, :]
    if gdn.conv_k > 1:
        conv_buf.copy_(cat_qkv[:, -(gdn.conv_k - 1) :, :])
    q_r, k_r, v_r = torch.split(qkv_conv, [gdn.q_dim, gdn.k_dim, gdn.v_dim], dim=-1)
    q32 = q_r.reshape(bsz, gdn.n_k_heads, gdn.d_k).to(torch.float32)
    k32 = k_r.reshape(bsz, gdn.n_k_heads, gdn.d_k).to(torch.float32)
    q_v = q32 * torch.rsqrt(q32.square().sum(dim=-1, keepdim=True) + gdn.eps) * (1.0 / math.sqrt(float(gdn.d_k)))
    q_v = q_v.repeat_interleave(2, dim=1)
    k_v = (k32 * torch.rsqrt(k32.square().sum(dim=-1, keepdim=True) + gdn.eps)).repeat_interleave(2, dim=1)
    v_v = v_r.reshape(bsz, gdn.n_v_heads, gdn.d_v).to(torch.float32)
    dev = x.device
    decay = torch.exp(gdn.A_log.to(device=dev, dtype=torch.float32).clamp(-20.0, 10.0))
    dt_soft = F.softplus(a_in.to(torch.float32) + gdn.dt_bias.to(device=dev, dtype=torch.float32))
    alpha = torch.exp((-decay.view(1, gdn.n_v_heads) * dt_soft).clamp(-40.0, 0.0))
    beta = torch.sigmoid(b_in.to(torch.float32))
    next_s, yt = gdn_single_step_f32_v80(state_buf, q_v, k_v, v_v, alpha, beta)
    state_buf.copy_(next_s)
    inv_rms = torch.rsqrt(yt.square().mean(dim=-1, keepdim=True) + gdn.eps)
    y_norm = (yt * inv_rms).to(x.dtype) * gdn.norm_weight.to(device=dev, dtype=x.dtype).view(1, 1, gdn.d_v)
    z32 = z_raw.to(torch.float32).reshape(bsz, gdn.n_v_heads, gdn.d_v)
    z_gate = torch.sigmoid(z32) if gdn.output_gate_type == "sigmoid" else F.silu(z32)
    gated = (y_norm * z_gate).reshape(bsz, 1, gdn.v_dim).to(x.dtype)
    return gdn.out_proj(gated)


def fast_qsa_decode_step_v80(
    qsa: Qwen4QSASparseAttentionV80,
    x: Tensor,
    *,
    pos_buf: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    c_keys: Tensor,
    k_idx_tail: Tensor,
    g_ids_const: Tensor,
    g_off_const: Tensor,
    t_off_const: Tensor,
    rk_const: Tensor,
) -> Tensor:
    """100% static-shape, zero-.item(), CUDAGraph-safe QSA decode with exact Rule 6 per-head budgets."""
    bsz, _, _ = x.shape
    dev, dt = x.device, x.dtype
    c = qsa.compress_ratio
    max_ctx = int(k_cache.shape[2])
    max_groups = int(c_keys.shape[1])
    n_idx_h, d_idx = qsa.indexer.n_idx_heads, qsa.indexer.d_idx

    pos_1 = pos_buf.clamp(0, max_ctx - 1)
    cos_q, sin_q = qsa.rope.cos_sin(pos_1.view(1, 1), dtype=dt)

    k_new = _qwen4_rms_norm_v80(
        fast_w8_linear_v80(x, qsa.k_proj).reshape(bsz, 1, qsa.n_kv_heads, qsa.head_dim), qsa.k_norm, qsa.eps
    ).transpose(1, 2)
    v_new = fast_w8_linear_v80(x, qsa.v_proj).reshape(bsz, 1, qsa.n_kv_heads, qsa.head_dim).transpose(1, 2)
    k_new = _apply_rope_v80(k_new, cos_q, sin_q, unsqueeze_dim=1)
    kv_idx = pos_1.view(1, 1, 1, 1).expand(bsz, qsa.n_kv_heads, 1, qsa.head_dim)
    k_cache.scatter_(2, kv_idx, k_new)
    v_cache.scatter_(2, kv_idx, v_new)

    qk_idx = F.linear(x, qsa.indexer.index_qk_proj.weight.to(device=dev, dtype=dt))
    q_idx_raw, k_raw = torch.split(qk_idx, [n_idx_h * d_idx, d_idx], dim=-1)
    tail_slot = (pos_1 % c).view(1, 1, 1).expand(bsz, 1, d_idx)
    k_idx_tail.scatter_(1, tail_slot, k_raw)
    k_mean = k_idx_tail.to(torch.float32).mean(dim=1, keepdim=True).to(dt)
    k_normed = _qwen4_rms_norm_v80(k_mean, qsa.indexer.k_layernorm, qsa.eps)
    g_write = (pos_1 // c).clamp(0, max_groups - 1)
    cos_g, sin_g = qsa.rope.cos_sin((g_write * c).view(1, 1), dtype=dt)
    c_new = _apply_rope_v80(k_normed.unsqueeze(2), cos_g, sin_g, unsqueeze_dim=2).squeeze(2)
    c_keys.scatter_(1, g_write.view(1, 1, 1).expand(bsz, 1, d_idx), c_new)

    q_raw, o_gate = fast_w8_linear_v80(x, qsa.q_proj).reshape(bsz, 1, qsa.n_heads, 2 * qsa.head_dim).chunk(2, dim=-1)
    q_h = _apply_rope_v80(
        _qwen4_rms_norm_v80(q_raw, qsa.q_norm, qsa.eps).transpose(1, 2), cos_q, sin_q, unsqueeze_dim=1
    )

    q_cnt = pos_1 + 1
    comp_g = q_cnt // c
    tail_idx = comp_g.view(1, 1, 1) * c + t_off_const.view(1, 1, -1)
    tail_ok = tail_idx < q_cnt.view(1, 1, 1)

    k_take = min(max_groups, max(1, int(qsa.max_head_budget)))
    q_idx = _qwen4_rms_norm_v80(q_idx_raw.reshape(bsz, 1, n_idx_h, d_idx), qsa.indexer.q_layernorm, qsa.eps)
    q_idx = _apply_rope_v80(q_idx, cos_q, sin_q, unsqueeze_dim=2).to(torch.float32)
    g_ok = g_ids_const.view(1, 1, max_groups) < comp_g.view(1, 1, 1)
    sc = torch.where(g_ok, qsa_indexer_score_v80(q_idx, c_keys.to(torch.float32)), float("-inf"))
    s_val, s_idx = sc.sort(dim=-1, descending=True, stable=True)
    sel_sc, sel_g = s_val[..., :k_take], s_idx[..., :k_take]
    grp_ok = torch.isfinite(sel_sc)
    grp_tok = (sel_g.unsqueeze(-1) * c + g_off_const).reshape(bsz, 1, k_take * c)
    head_budgets = qsa.indexer.head_budget_schedule.to(device=dev, dtype=torch.int64)
    h_grp_ok = ((rk_const < head_budgets.view(1, qsa.n_heads, 1, 1)) & grp_ok.unsqueeze(1)).repeat_interleave(c, dim=-1)
    cand_idx = torch.cat([grp_tok, tail_idx.expand(bsz, 1, -1)], dim=-1)
    cand_ok = torch.cat([h_grp_ok, tail_ok.unsqueeze(1).expand(bsz, qsa.n_heads, 1, -1)], dim=-1)

    k_sel = int(cand_idx.shape[-1])
    safe_idx = cand_idx.clamp(0, max_ctx - 1)
    g_idx_kv = (
        safe_idx.expand(bsz, qsa.n_kv_heads, k_sel).unsqueeze(-1).expand(bsz, qsa.n_kv_heads, k_sel, qsa.head_dim)
    )
    k_g = k_cache.gather(2, g_idx_kv)
    v_g = v_cache.gather(2, g_idx_kv)

    q_c = q_h.reshape(bsz, qsa.n_kv_heads, qsa.kv_repeat, 1, qsa.head_dim)
    scale = 1.0 / math.sqrt(float(qsa.head_dim))
    logits = torch.einsum("bhgqd,bhkd->bhgqk", q_c.to(torch.float32), k_g.to(torch.float32)) * scale
    logits = logits.reshape(bsz, qsa.n_heads, 1, k_sel)
    logits = torch.where(cand_ok, logits, torch.full_like(logits, float("-inf")))
    probs = F.softmax(logits, dim=-1).to(dt).reshape(bsz, qsa.n_kv_heads, qsa.kv_repeat, 1, k_sel)
    ctx = torch.einsum("bhgqk,bhkd->bqhgd", probs, v_g).reshape(bsz, 1, qsa.n_heads, qsa.head_dim)
    gated = (ctx * torch.sigmoid(o_gate.to(torch.float32)).to(dt)).reshape(bsz, 1, qsa.n_heads * qsa.head_dim)
    return fast_w8_linear_v80(gated, qsa.o_proj)
